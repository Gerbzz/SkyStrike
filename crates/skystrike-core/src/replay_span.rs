//! Prompt-cache-preserving [`ReplaySpan`] hysteresis folding, byte-exact
//! append-only [`Replay`] buffer, [`HttpProjection`] keyed by
//! `(prompt_epoch, prefix_revision, privacy_epoch)`, and [`ProviderCacheConfig`].
//!
//! Prompt-cache invariants:
//! - Within an active `(prompt_epoch, prefix_revision, privacy_epoch)` epoch,
//!   the frozen prefix bytes and every committed turn in [`Replay`] are strictly
//!   append-only and never mutated in place — guaranteeing byte-identical prompt
//!   prefixes across consecutive turns.
//! - [`ReplaySpan::should_fold`] enforces high/low-watermark anti-thrashing
//!   hysteresis: ordinary turns never trigger a fold until crossing `high`, and
//!   elective folds are suppressed unless folding strictly shrinks the prompt
//!   below `high` by at least half the hysteresis band `(high - low) / 2`.
//! - [`ProviderCacheConfig`] emits provider-native cache controls
//!   (`cache_control: ephemeral`, `prompt_cache_key`, `cached_instruction_parts`,
//!   `id_slot`, `cache_prompt`, `keep_alive`) without mutating frozen prefixes.
//! - Privacy revocation immediately hides `snapshot()`, `committed()`, and
//!   `frozen_prefix_bytes()` and forces an epoch rebuild on the next boundary.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::authority::{StrikeError, serde_decimal};
use crate::context_privacy::{
    CapabilityRole, EpochSnapshot, PrivacyScope, REDACTED, SessionContext,
};
use crate::ledger::json_codec::{JsonValue, sha256_hex};
use crate::memory_store::contains_sensitive_memory;
use crate::region_guard::prohibited_identity_char;
use crate::types::AgentMode;

pub use crate::context_privacy::{
    MAX_CONTEXT_TOKENS, MAX_OBJECTIVE_BYTES, bounded_summary, estimate_tokens,
};

/// Absolute exact-replay high watermark ceiling (`131,072` tokens) for huge-context windows.
pub const EXACT_HIGH_TOKENS: usize = 131_072;

/// Target exact-replay low watermark ceiling (`98,304` tokens) after folding.
pub const EXACT_LOW_TOKENS: usize = 98_304;

/// Usage accounting scope used to decide whether budget exhaustion requires socket rotation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageScope {
    PerRequest,
    Live,
    Cumulative,
    #[default]
    Unknown,
}

/// High-level action selected by context/connection budget governance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetAction {
    Keep,
    LocalEviction,
    RebuildPrompt,
    DrainConnection,
}

impl BudgetAction {
    /// Classifies local history eviction (never invalidates HTTP prefix or rotates sockets).
    #[inline]
    pub const fn local(evicted: bool) -> Self {
        if evicted {
            Self::LocalEviction
        } else {
            Self::Keep
        }
    }

    /// Classifies per-request replay growth against `high_water`.
    #[inline]
    pub const fn per_request(replay_tokens: usize, high_water: usize) -> Self {
        if replay_tokens >= high_water {
            Self::RebuildPrompt
        } else {
            Self::Keep
        }
    }

    /// Classifies live realtime session occupancy against a hard session limit.
    #[inline]
    pub const fn live(scope: UsageScope, used: u64, limit: Option<u64>) -> Self {
        if matches!(scope, UsageScope::Live)
            && let Some(max) = limit
            && used >= max
        {
            Self::DrainConnection
        } else {
            Self::Keep
        }
    }

    /// Classifies connection lifetime / server GoAway signals.
    #[inline]
    pub const fn connection_lifetime(
        age: Duration,
        limit: Option<Duration>,
        go_away: bool,
    ) -> Self {
        if go_away {
            return Self::DrainConnection;
        }
        if let Some(max) = limit
            && age.as_nanos() >= max.as_nanos()
        {
            return Self::DrainConnection;
        }
        Self::Keep
    }

    /// Returns `true` only when the underlying live socket must be drained and rotated.
    #[inline]
    pub const fn requires_socket_rotation(self) -> bool {
        matches!(self, Self::DrainConnection)
    }
}

/// Model context-window capabilities supplied to [`ReplaySpan::plan`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextCapabilities {
    /// Total model context window in tokens (`None` preserves compatibility mode).
    pub window_tokens: Option<NonZeroU32>,
    /// Provider output-token cap (`None` means bounded only by the planned budget).
    pub max_output_tokens: Option<NonZeroU32>,
}

/// High/low-watermark hysteresis budget governing when an HTTP prompt epoch folds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySpan {
    /// Planned `max_tokens` output reservation (`None` when window is unknown).
    pub output: Option<u32>,
    /// Hard input token ceiling before mandatory folding.
    pub input: usize,
    /// High watermark triggering elective fold evaluation.
    pub high: usize,
    /// Low watermark targeted after folding to create a hysteresis buffer.
    pub low: usize,
    /// Maximum tokens allocated to the folded summary prefix.
    pub context: usize,
}

impl ReplaySpan {
    /// Plans output reservation, hard input ceiling, and high/low hysteresis
    /// watermarks for a model with `caps`, `thinking` budget, and `required`
    /// non-foldable prompt tokens.
    pub fn plan(
        caps: ContextCapabilities,
        thinking: u32,
        required: usize,
    ) -> Result<Self, StrikeError> {
        let cap = caps.max_output_tokens.map_or(u32::MAX, NonZeroU32::get);
        let Some(window) = caps.window_tokens else {
            // Compatibility mode: never invent an arbitrary context window.
            return Ok(Self {
                output: None,
                input: usize::MAX,
                high: usize::MAX,
                low: usize::MAX,
                context: MAX_CONTEXT_TOKENS,
            });
        };

        let w = window.get();
        let margin = w.div_ceil(32).max(256);
        let usable = w
            .checked_sub(margin)
            .ok_or_else(|| overflow_err(w, margin))?;
        let req_u32 = u32::try_from(required).map_err(|_| StrikeError::BudgetExceeded {
            metric: "context_required_overflow".into(),
            requested: required as u64,
            limit: u64::from(usable),
        })?;
        let space = usable
            .checked_sub(req_u32)
            .ok_or_else(|| StrikeError::BudgetExceeded {
                metric: "context_required_overflow".into(),
                requested: u64::from(req_u32),
                limit: u64::from(usable),
            })?;

        let desired_output = (w / 8)
            .clamp(1024, 4096)
            .checked_add(thinking)
            .ok_or_else(|| StrikeError::BudgetExceeded {
                metric: "context_required_overflow".into(),
                requested: u64::from(thinking),
                limit: u64::from(usable),
            })?;
        let output = desired_output.min(cap).min(space);
        if output <= thinking {
            return Err(StrikeError::BudgetExceeded {
                metric: "context_required_overflow".into(),
                requested: (required as u64).saturating_add(u64::from(thinking)),
                limit: u64::from(usable),
            });
        }

        let input = usable - output;
        let high = (w - w.div_ceil(4)).min(input);
        let low = high - high.div_ceil(4);
        Ok(Self {
            output: Some(output),
            input: input as usize,
            high: high as usize,
            low: low as usize,
            context: MAX_CONTEXT_TOKENS.min((w / 8) as usize),
        })
    }

    /// Constructs a [`ReplaySpan`] from explicit byte-denominated low/high watermarks.
    pub fn from_byte_watermarks(low_bytes: usize, high_bytes: usize) -> Result<Self, StrikeError> {
        if low_bytes >= high_bytes {
            return Err(StrikeError::ValidationFailed {
                field: "watermarks".into(),
                reason: "replay low watermark must be strictly below high watermark".into(),
            });
        }
        Ok(Self {
            output: None,
            input: usize::MAX,
            high: high_bytes.div_ceil(3),
            low: low_bytes / 3,
            context: MAX_CONTEXT_TOKENS,
        })
    }

    /// Returns `true` when raw high-watermark thresholds have been reached.
    #[inline]
    pub const fn fold(self, total: usize, exact: usize, force: bool) -> bool {
        force || total >= self.high || exact >= EXACT_HIGH_TOKENS
    }

    /// Anti-thrashing hysteresis fold decision:
    /// - Always honors explicit `force` recovery.
    /// - Never folds when folding cannot strictly reduce prompt tokens (`after >= total`).
    /// - Under mandatory ceiling pressure (`total > self.input` or `exact >= EXACT_HIGH_TOKENS`),
    ///   folds whenever anything can be reclaimed (`after < total`).
    /// - Under elective soft pressure (`self.high <= total <= self.input`), folds only
    ///   when reclaiming reaches `self.low` OR drops strictly below `self.high` by at least
    ///   half the hysteresis band `(self.high - self.low) / 2`.
    pub const fn should_fold(
        self,
        total: usize,
        exact: usize,
        current_summary: usize,
        next_summary: usize,
        force: bool,
    ) -> bool {
        if force {
            return true;
        }
        if !self.fold(total, exact, false) {
            return false;
        }
        let after = total
            .saturating_sub(exact)
            .saturating_sub(current_summary)
            .saturating_add(next_summary);
        if after >= total {
            return false;
        }
        if total > self.input || exact >= EXACT_HIGH_TOKENS {
            return true;
        }
        let min_reclaim = self.high.saturating_sub(self.low) / 2;
        after <= self.low || (after < self.high && total.saturating_sub(after) >= min_reclaim)
    }

    /// Target token budget for post-fold summary retention.
    #[inline]
    pub fn target(self, required: usize) -> usize {
        self.low.saturating_sub(required).min(EXACT_LOW_TOKENS)
    }

    /// Bounds `text` to the tail lines fitting inside `min(available, self.context)` tokens.
    #[inline]
    pub fn summary(self, text: &str, available: usize) -> &str {
        bounded_summary(text, available.min(self.context))
    }
}

fn overflow_err(window: u32, margin: u32) -> StrikeError {
    StrikeError::BudgetExceeded {
        metric: "context_required_overflow".into(),
        requested: u64::from(margin),
        limit: u64::from(window),
    }
}

// ============================================================================
// Byte-Exact Append-Only Replay Buffer
// ============================================================================

/// Monotonic prompt-epoch identifier for an [`HttpProjection`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct EpochId(#[serde(with = "serde_decimal")] pub u64);

impl EpochId {
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl fmt::Display for EpochId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Composite cache-identity tuple `(prompt_epoch, prefix_revision, privacy_epoch)`.
///
/// While this tuple remains unchanged, an [`HttpProjection`] guarantees a
/// byte-identical prompt prefix across consecutive turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProjectionKey {
    pub prompt_epoch: EpochId,
    #[serde(with = "serde_decimal")]
    pub prefix_revision: u64,
    #[serde(with = "serde_decimal")]
    pub privacy_epoch: u64,
}

/// Byte-exact, strictly append-only replay buffer holding one frozen prefix
/// followed by immutable provider-encoded turns in exact wire order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    frozen_prefix: Vec<u8>,
    frozen_prefix_tokens: usize,
    frozen_prefix_sha256: String,
    turns: Vec<Vec<u8>>,
    exact_bytes: usize,
    exact_tokens: usize,
}

impl Replay {
    /// Creates a new append-only replay buffer anchored to `frozen_prefix`.
    pub fn new(frozen_prefix: Vec<u8>) -> Self {
        let frozen_prefix_tokens = estimate_tokens(&frozen_prefix);
        let frozen_prefix_sha256 = sha256_hex(&frozen_prefix);
        Self {
            frozen_prefix,
            frozen_prefix_tokens,
            frozen_prefix_sha256,
            turns: Vec::new(),
            exact_bytes: 0,
            exact_tokens: 0,
        }
    }

    /// Appends one complete, settled turn verbatim without mutating any prior bytes.
    pub fn append(&mut self, turn_bytes: Vec<u8>) {
        if turn_bytes.is_empty() {
            return;
        }
        self.exact_bytes = self.exact_bytes.saturating_add(turn_bytes.len());
        self.exact_tokens = self
            .exact_tokens
            .saturating_add(estimate_tokens(&turn_bytes));
        self.turns.push(turn_bytes);
    }

    /// Immutable frozen prefix bytes for the active epoch.
    #[inline]
    pub fn frozen_prefix(&self) -> &[u8] {
        &self.frozen_prefix
    }

    /// SHA-256 hex digest of the immutable frozen prefix bytes.
    #[inline]
    pub fn frozen_prefix_sha256(&self) -> &str {
        &self.frozen_prefix_sha256
    }

    /// Committed turn slices in append order.
    #[inline]
    pub fn turns(&self) -> &[Vec<u8>] {
        &self.turns
    }

    /// Number of committed turns currently retained after the frozen prefix.
    #[inline]
    pub fn turn_count(&self) -> usize {
        self.turns.len()
    }

    /// Estimated tokens in the exact committed turns (excluding frozen prefix).
    #[inline]
    pub const fn exact_tokens(&self) -> usize {
        self.exact_tokens
    }

    /// Estimated tokens in the frozen prefix alone.
    #[inline]
    pub const fn frozen_prefix_tokens(&self) -> usize {
        self.frozen_prefix_tokens
    }

    /// Total estimated tokens across frozen prefix + exact turns.
    #[inline]
    pub const fn total_tokens(&self) -> usize {
        self.frozen_prefix_tokens.saturating_add(self.exact_tokens)
    }

    /// Total raw byte length across frozen prefix + exact turns.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.frozen_prefix.len().saturating_add(self.exact_bytes)
    }

    /// Concatenates `frozen_prefix` and every committed turn in exact byte order.
    ///
    /// Because [`Replay`] is strictly append-only within an epoch, the wire
    /// prefix assembled at turn `N` is guaranteed to be an exact byte-for-byte
    /// prefix of the wire prefix assembled at turn `N + 1`.
    pub fn assemble_wire_prefix(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_bytes());
        out.extend_from_slice(&self.frozen_prefix);
        for turn in &self.turns {
            out.extend_from_slice(turn);
        }
        out
    }

    /// Computes the SHA-256 hex digest of the first `prefix_len` bytes of the
    /// assembled wire buffer (or `None` if `prefix_len > self.total_bytes()`).
    pub fn wire_prefix_sha256(&self, prefix_len: usize) -> Option<String> {
        if prefix_len > self.total_bytes() {
            return None;
        }
        let assembled = self.assemble_wire_prefix();
        Some(sha256_hex(&assembled[..prefix_len]))
    }

    /// Resets the buffer for a newly installed prompt epoch with `new_frozen_prefix`.
    pub fn reset_with_prefix(&mut self, new_frozen_prefix: Vec<u8>) {
        self.frozen_prefix_tokens = estimate_tokens(&new_frozen_prefix);
        self.frozen_prefix_sha256 = sha256_hex(&new_frozen_prefix);
        self.frozen_prefix = new_frozen_prefix;
        self.turns.clear();
        self.exact_bytes = 0;
        self.exact_tokens = 0;
    }
}

// ============================================================================
// Provider Cache Configuration (Anthropic / OpenAI / Gemini / llama.cpp / Ollama)
// ============================================================================

/// Optional TTL qualifier for Anthropic `cache_control: {"type": "ephemeral"}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheControlTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

impl CacheControlTtl {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FiveMinutes => "5m",
            Self::OneHour => "1h",
        }
    }
}

/// Anthropic-compatible prompt cache control directive (`{"type": "ephemeral"}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheControl {
    #[serde(rename = "type")]
    pub kind: CacheControlKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<CacheControlTtl>,
}

/// Closed wire discriminator for [`CacheControl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheControlKind {
    Ephemeral,
}

impl CacheControl {
    /// Standard Anthropic ephemeral cache control (`{"type": "ephemeral"}`).
    pub const fn ephemeral() -> Self {
        Self {
            kind: CacheControlKind::Ephemeral,
            ttl: None,
        }
    }

    /// Ephemeral cache control with an explicit TTL (`5m` or `1h`).
    pub const fn ephemeral_with_ttl(ttl: CacheControlTtl) -> Self {
        Self {
            kind: CacheControlKind::Ephemeral,
            ttl: Some(ttl),
        }
    }

    /// Converts this directive into canonical [`JsonValue`].
    pub fn to_json_value(self) -> JsonValue {
        let mut map = BTreeMap::new();
        map.insert("type".to_owned(), JsonValue::String("ephemeral".to_owned()));
        if let Some(ttl) = self.ttl {
            map.insert("ttl".to_owned(), JsonValue::String(ttl.as_str().to_owned()));
        }
        JsonValue::Object(map)
    }
}

/// Provider wire family targeted by [`ProviderCacheConfig::apply_to_request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheProviderKind {
    Anthropic,
    OpenAi,
    OpenAiCompat,
    Gemini,
    LlamaCpp,
    Ollama,
}

/// Normalized cache hint derived from [`ProviderCacheConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheHint {
    AnthropicEphemeral { ttl: Option<CacheControlTtl> },
    OpenAiPromptCache { key: String },
    GeminiCachedInstructionParts,
    LocalSlot { id_slot: i32, cache_prompt: bool },
    OllamaKeepAlive { keep_alive: String },
}

/// Cross-provider prompt-caching settings preserving prefix locality across turns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderCacheConfig {
    /// Anthropic `cache_control: {"type": "ephemeral"}` marker placed on tools/system blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    /// OpenAI / OpenAI-compatible `prompt_cache_key` routing hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Splits stable system+memory instructions from rotating epoch history (`cached_instruction_parts`).
    pub cached_instruction_parts: bool,
    /// Local llama.cpp KV-cache slot pin (`id_slot`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_slot: Option<i32>,
    /// Local llama.cpp `cache_prompt` toggle (defaults to `true` when `id_slot` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,
    /// Ollama model/KV residency keep-alive string (e.g. `"15m"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
}

impl ProviderCacheConfig {
    /// Preset for Anthropic Messages API with `cache_control: ephemeral` and split instruction parts.
    pub fn anthropic_ephemeral() -> Self {
        Self {
            cache_control: Some(CacheControl::ephemeral()),
            cached_instruction_parts: true,
            ..Self::default()
        }
    }

    /// Preset for OpenAI Responses/Chat with `prompt_cache_key`.
    pub fn openai(prompt_cache_key: impl Into<String>) -> Self {
        Self {
            prompt_cache_key: Some(prompt_cache_key.into()),
            cached_instruction_parts: true,
            ..Self::default()
        }
    }

    /// Preset for Gemini HTTP prefix caching via split `cached_instruction_parts`.
    pub fn gemini() -> Self {
        Self {
            cached_instruction_parts: true,
            ..Self::default()
        }
    }

    /// Preset for local llama.cpp slot-pinned KV caching (`id_slot` + `cache_prompt: true`).
    pub fn local_slot(id_slot: i32) -> Self {
        Self {
            id_slot: Some(id_slot),
            cache_prompt: Some(true),
            cached_instruction_parts: true,
            ..Self::default()
        }
    }

    /// Validates cache settings against control characters, secret leaks, and invalid slot IDs.
    pub fn validate(&self) -> Result<(), StrikeError> {
        if let Some(key) = &self.prompt_cache_key
            && (key.trim().is_empty()
                || key.len() > 128
                || key.chars().any(prohibited_identity_char)
                || contains_sensitive_memory(key))
        {
            return Err(StrikeError::ValidationFailed {
                field: "prompt_cache_key".into(),
                reason: "prompt_cache_key must be 1..=128 clean non-secret characters".into(),
            });
        }
        if let Some(slot) = self.id_slot
            && slot < -1
        {
            return Err(StrikeError::ValidationFailed {
                field: "id_slot".into(),
                reason: "id_slot must be >= -1".into(),
            });
        }
        if let Some(ka) = &self.keep_alive
            && (ka.trim().is_empty() || ka.len() > 32 || ka.chars().any(prohibited_identity_char))
        {
            return Err(StrikeError::ValidationFailed {
                field: "keep_alive".into(),
                reason: "keep_alive must be a valid short duration string".into(),
            });
        }
        Ok(())
    }

    /// Returns all active provider cache hints configured in `self`.
    pub fn hints(&self) -> Vec<CacheHint> {
        let mut hints = Vec::new();
        if let Some(cc) = self.cache_control {
            hints.push(CacheHint::AnthropicEphemeral { ttl: cc.ttl });
        }
        if let Some(key) = &self.prompt_cache_key {
            hints.push(CacheHint::OpenAiPromptCache { key: key.clone() });
        }
        if self.cached_instruction_parts {
            hints.push(CacheHint::GeminiCachedInstructionParts);
        }
        if let Some(id_slot) = self.id_slot {
            hints.push(CacheHint::LocalSlot {
                id_slot,
                cache_prompt: self.cache_prompt.unwrap_or(true),
            });
        }
        if let Some(keep_alive) = &self.keep_alive {
            hints.push(CacheHint::OllamaKeepAlive {
                keep_alive: keep_alive.clone(),
            });
        }
        hints
    }

    /// Builds instruction parts using `snapshot.cached_instruction_parts(base)` when
    /// split caching is enabled, or a single combined system block otherwise.
    pub fn cached_instruction_parts_for(
        &self,
        base_instructions: &str,
        snapshot: &EpochSnapshot,
    ) -> Vec<String> {
        if self.cached_instruction_parts {
            snapshot.cached_instruction_parts(base_instructions)
        } else {
            let prefix = snapshot.reference_prefix();
            if prefix.is_empty() {
                vec![base_instructions.to_owned()]
            } else {
                vec![format!("{base_instructions}\n{prefix}")]
            }
        }
    }

    /// Applies provider-native cache annotations directly onto a JSON request object.
    pub fn apply_to_request(
        &self,
        provider: CacheProviderKind,
        body: &mut JsonValue,
        base_instructions: &str,
        snapshot: &EpochSnapshot,
    ) -> Result<(), StrikeError> {
        self.validate()?;
        let JsonValue::Object(obj) = body else {
            return Err(StrikeError::InvalidRequest {
                reason: "request body must be a JSON object".into(),
            });
        };

        match provider {
            CacheProviderKind::Anthropic => {
                let parts = self.cached_instruction_parts_for(base_instructions, snapshot);
                let mut system_blocks: Vec<JsonValue> = parts
                    .into_iter()
                    .map(|text| {
                        JsonValue::object([
                            ("type", JsonValue::String("text".to_owned())),
                            ("text", JsonValue::String(text)),
                        ])
                    })
                    .collect();
                if let Some(cc) = self.cache_control {
                    if let Some(JsonValue::Object(last_sys)) = system_blocks.last_mut() {
                        last_sys.insert("cache_control".to_owned(), cc.to_json_value());
                    }
                    if let Some(JsonValue::Array(tools)) = obj.get_mut("tools")
                        && let Some(JsonValue::Object(last_tool)) = tools.last_mut()
                    {
                        last_tool.insert("cache_control".to_owned(), cc.to_json_value());
                    }
                }
                obj.insert("system".to_owned(), JsonValue::Array(system_blocks));
            }
            CacheProviderKind::OpenAi | CacheProviderKind::OpenAiCompat => {
                if let Some(key) = &self.prompt_cache_key {
                    obj.insert(
                        "prompt_cache_key".to_owned(),
                        JsonValue::String(key.clone()),
                    );
                }
                if let Some(slot) = self.id_slot {
                    obj.insert("id_slot".to_owned(), JsonValue::Int(i64::from(slot)));
                }
                if let Some(enabled) = self.cache_prompt.or(self.id_slot.map(|_| true)) {
                    obj.insert("cache_prompt".to_owned(), JsonValue::Bool(enabled));
                }
            }
            CacheProviderKind::Gemini => {
                let parts: Vec<JsonValue> = self
                    .cached_instruction_parts_for(base_instructions, snapshot)
                    .into_iter()
                    .map(|text| JsonValue::object([("text", JsonValue::String(text))]))
                    .collect();
                obj.insert(
                    "systemInstruction".to_owned(),
                    JsonValue::object([("parts", JsonValue::Array(parts))]),
                );
            }
            CacheProviderKind::LlamaCpp => {
                if let Some(slot) = self.id_slot {
                    obj.insert("id_slot".to_owned(), JsonValue::Int(i64::from(slot)));
                }
                let cache_prompt = self.cache_prompt.unwrap_or(self.id_slot.is_some());
                obj.insert("cache_prompt".to_owned(), JsonValue::Bool(cache_prompt));
            }
            CacheProviderKind::Ollama => {
                if let Some(keep_alive) = &self.keep_alive {
                    obj.insert(
                        "keep_alive".to_owned(),
                        JsonValue::String(keep_alive.clone()),
                    );
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// HttpProjection: Cache-Preserving Epoch & Append-Only Turn Replay
// ============================================================================

/// Outcome returned by [`HttpProjection::append_turn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppendOutcome {
    /// Turn was appended byte-for-byte without busting the active prompt cache.
    Appended,
    /// Ignored empty turn without modifying projection state.
    EmptyIgnored,
    /// Rebuilt into a fresh epoch because high/low hysteresis fold triggered.
    RebuiltOnHighWater,
    /// Rebuilt into a fresh epoch because `prefix_revision` changed.
    RebuiltOnPrefixChange,
    /// Rebuilt into a fresh epoch because `privacy_epoch` or admission changed.
    RebuiltOnPrivacyChange,
}

/// Exchange-local HTTP prompt projection keyed by
/// `(prompt_epoch, prefix_revision, privacy_epoch)`.
///
/// Guarantees a byte-identical frozen prefix + append-only turn sequence across
/// consecutive turns until a mode change, `prefix_revision` bump, privacy
/// transition, or hysteresis high-watermark fold explicitly opens the next epoch.
pub struct HttpProjection {
    privacy: PrivacyScope,
    prompt_epoch: EpochId,
    prefix_revision: u64,
    privacy_epoch: u64,
    snapshot: EpochSnapshot,
    replay: Replay,
    span: ReplaySpan,
    base_instructions: String,
    cache_config: ProviderCacheConfig,
}

impl HttpProjection {
    /// Installs an initial [`HttpProjection`] from `context` using `span`,
    /// `base_instructions`, and `cache_config`.
    pub fn new(
        context: &SessionContext,
        mode: AgentMode,
        span: ReplaySpan,
        base_instructions: impl Into<String>,
        cache_config: ProviderCacheConfig,
    ) -> Result<Self, StrikeError> {
        cache_config.validate()?;
        let base_instructions = base_instructions.into();
        let snapshot = build_http_snapshot(context, mode, span);
        let frozen_prefix = encode_frozen_prefix(&base_instructions, &snapshot, &cache_config);
        Ok(Self {
            privacy: context.privacy().clone(),
            prompt_epoch: EpochId(1),
            prefix_revision: context.prefix_revision(),
            privacy_epoch: context.privacy_epoch(),
            snapshot,
            replay: Replay::new(frozen_prefix),
            span,
            base_instructions,
            cache_config,
        })
    }

    /// Convenience constructor from byte-denominated low/high watermarks.
    pub fn from_byte_watermarks(
        context: &SessionContext,
        mode: AgentMode,
        low_bytes: usize,
        high_bytes: usize,
    ) -> Result<Self, StrikeError> {
        let span = ReplaySpan::from_byte_watermarks(low_bytes, high_bytes)?;
        Self::new(context, mode, span, "", ProviderCacheConfig::default())
    }

    /// Returns the composite `(prompt_epoch, prefix_revision, privacy_epoch)` key.
    #[inline]
    pub const fn key(&self) -> ProjectionKey {
        ProjectionKey {
            prompt_epoch: self.prompt_epoch,
            prefix_revision: self.prefix_revision,
            privacy_epoch: self.privacy_epoch,
        }
    }

    /// Active monotonic prompt epoch.
    #[inline]
    pub const fn prompt_epoch(&self) -> EpochId {
        self.prompt_epoch
    }

    /// Installed prefix revision.
    #[inline]
    pub const fn prefix_revision(&self) -> u64 {
        self.prefix_revision
    }

    /// Installed privacy epoch.
    #[inline]
    pub const fn privacy_epoch(&self) -> u64 {
        self.privacy_epoch
    }

    /// Active [`ReplaySpan`] watermarks.
    #[inline]
    pub const fn span(&self) -> ReplaySpan {
        self.span
    }

    /// Configured [`ProviderCacheConfig`].
    #[inline]
    pub fn cache_config(&self) -> &ProviderCacheConfig {
        &self.cache_config
    }

    /// Installed epoch snapshot, or [`REDACTED`] immediately if privacy is revoked.
    #[inline]
    pub fn snapshot(&self) -> &EpochSnapshot {
        if self.privacy.is_current() {
            &self.snapshot
        } else {
            &REDACTED.snapshot
        }
    }

    /// Byte-exact committed turns in wire order, or empty slice if privacy is revoked.
    #[inline]
    pub fn committed(&self) -> &[Vec<u8>] {
        if self.privacy.is_current() {
            self.replay.turns()
        } else {
            &[]
        }
    }

    /// Access to the underlying append-only [`Replay`] buffer when privacy is active.
    #[inline]
    pub fn replay(&self) -> Option<&Replay> {
        self.privacy.is_current().then_some(&self.replay)
    }

    /// Exact frozen prefix bytes for the active epoch, or empty slice if revoked.
    #[inline]
    pub fn frozen_prefix_bytes(&self) -> &[u8] {
        if self.privacy.is_current() {
            self.replay.frozen_prefix()
        } else {
            &[]
        }
    }

    /// SHA-256 hex digest of the frozen prefix bytes, or `None` if privacy is revoked.
    #[inline]
    pub fn frozen_prefix_sha256(&self) -> Option<&str> {
        self.privacy
            .is_current()
            .then_some(self.replay.frozen_prefix_sha256())
    }

    /// Assembles the full byte-exact wire prefix (`frozen_prefix || turns...`),
    /// returning empty bytes if privacy is revoked.
    pub fn assemble_wire_prefix(&self) -> Vec<u8> {
        if self.privacy.is_current() {
            self.replay.assemble_wire_prefix()
        } else {
            Vec::new()
        }
    }

    /// Returns provider-ready `cached_instruction_parts` for the active epoch.
    pub fn cached_instruction_parts(&self) -> Vec<String> {
        if !self.privacy.is_current() {
            return Vec::new();
        }
        self.cache_config
            .cached_instruction_parts_for(&self.base_instructions, &self.snapshot)
    }

    /// Checks at a drained request boundary before appending a live tail.
    ///
    /// Rebuilds ONLY when `mode`, `prefix_revision`, or `privacy` changed —
    /// ordinary turn commits and local decider evictions keep the prefix warm.
    /// Returns `true` when an epoch rebuild occurred.
    pub fn prepare(&mut self, context: &SessionContext, mode: AgentMode) -> bool {
        if self.snapshot.mode != mode
            || self.prefix_revision != context.prefix_revision()
            || !self.privacy.matches(context.privacy())
        {
            self.rebuild(context, mode);
            true
        } else {
            false
        }
    }

    /// Appends one settled turn's wire bytes after the Owner commits the turn.
    ///
    /// Preserves the byte-identical prefix across consecutive turns until a
    /// privacy change, `prefix_revision` bump, or [`ReplaySpan::should_fold`]
    /// hysteresis fold opens a clean lower-watermark epoch.
    pub fn append_turn(&mut self, context: &SessionContext, turn_bytes: Vec<u8>) -> AppendOutcome {
        if !self.privacy.matches(context.privacy()) {
            self.rebuild(context, self.snapshot.mode);
            return AppendOutcome::RebuiltOnPrivacyChange;
        }
        if self.prefix_revision != context.prefix_revision() {
            self.rebuild(context, self.snapshot.mode);
            return AppendOutcome::RebuiltOnPrefixChange;
        }
        if turn_bytes.is_empty() {
            return AppendOutcome::EmptyIgnored;
        }

        let turn_tokens = estimate_tokens(&turn_bytes);
        let next_exact = self.replay.exact_tokens().saturating_add(turn_tokens);
        let next_total = self.replay.total_tokens().saturating_add(turn_tokens);

        if self.span.fold(next_total, next_exact, false) {
            let current_summary_tokens = estimate_tokens(self.snapshot.summary.as_bytes());
            let candidate_snapshot = build_http_snapshot(context, self.snapshot.mode, self.span);
            let next_summary_tokens = estimate_tokens(candidate_snapshot.summary.as_bytes());
            if self.span.should_fold(
                next_total,
                next_exact,
                current_summary_tokens,
                next_summary_tokens,
                false,
            ) {
                self.install_snapshot(context, candidate_snapshot);
                return AppendOutcome::RebuiltOnHighWater;
            }
        }

        self.replay.append(turn_bytes);
        AppendOutcome::Appended
    }

    /// Forces an explicit epoch rebuild to the lower watermark (e.g. error recovery).
    pub fn force_fold(&mut self, context: &SessionContext) {
        self.rebuild(context, self.snapshot.mode);
    }

    fn rebuild(&mut self, context: &SessionContext, mode: AgentMode) {
        let candidate = build_http_snapshot(context, mode, self.span);
        self.install_snapshot(context, candidate);
    }

    fn install_snapshot(&mut self, context: &SessionContext, snapshot: EpochSnapshot) {
        self.prompt_epoch = self.prompt_epoch.next();
        self.privacy = context.privacy().clone();
        self.prefix_revision = context.prefix_revision();
        self.privacy_epoch = context.privacy_epoch();
        let frozen_prefix =
            encode_frozen_prefix(&self.base_instructions, &snapshot, &self.cache_config);
        self.snapshot = snapshot;
        self.replay.reset_with_prefix(frozen_prefix);
    }
}

impl SessionContext {
    /// Creates an [`HttpProjection`] anchored to this context with byte watermarks.
    pub fn http_projection(
        &self,
        mode: AgentMode,
        low_bytes: usize,
        high_bytes: usize,
    ) -> Result<HttpProjection, StrikeError> {
        HttpProjection::from_byte_watermarks(self, mode, low_bytes, high_bytes)
    }
}

fn build_http_snapshot(
    context: &SessionContext,
    mode: AgentMode,
    span: ReplaySpan,
) -> EpochSnapshot {
    let mut snapshot = context
        .handover(CapabilityRole::Brain, mode)
        .brain_snapshot(span.context);
    snapshot.summary = span.summary(&snapshot.summary, span.target(0)).to_owned();
    snapshot
}

fn encode_frozen_prefix(
    base_instructions: &str,
    snapshot: &EpochSnapshot,
    cache_config: &ProviderCacheConfig,
) -> Vec<u8> {
    let parts = cache_config.cached_instruction_parts_for(base_instructions, snapshot);
    let mut out = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if !out.is_empty() && idx > 0 {
            out.push(b'\n');
        }
        out.extend_from_slice(part.as_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::SurfaceBindingRef;
    use crate::context_privacy::{AdmissionStamp, AnchorKind, ProtectionState};
    use crate::ledger::json_codec::to_canonical_json_string;
    use crate::memory_store::{MemoryProfileId, MemoryRevision, MemorySnapshot};

    #[test]
    fn replay_span_hysteresis_and_anti_thrashing_limits() {
        assert_eq!(bounded_summary("界\n", 32), "界\n");
        assert_eq!(bounded_summary("先\n界", 2), "界");

        // Unknown window preserves compatibility mode.
        let mut caps = ContextCapabilities::default();
        assert_eq!(
            ReplaySpan::plan(caps, 8192, usize::MAX).unwrap().output,
            None
        );

        // 8192 window: margin=256, usable=7936, output=1024, input=6912, high=6144, low=4608.
        caps.window_tokens = NonZeroU32::new(8192);
        let span = ReplaySpan::plan(caps, 0, 0).unwrap();
        assert_eq!(
            (span.output, span.input, span.high, span.low, span.context),
            (Some(1024), 6912, 6144, 4608, 1024)
        );
        assert_eq!(
            ReplaySpan::plan(caps, 1024, 6800).unwrap().output,
            Some(1136)
        );
        assert!(ReplaySpan::plan(caps, 1024, 6912).is_err());
        assert!(ReplaySpan::plan(caps, 8192, 0).is_err());

        // Anti-thrashing hysteresis checks (high=6144, low=4608, min_reclaim=768).
        // Cannot shrink -> suppress elective fold.
        assert!(!span.should_fold(6400, 0, 800, 800, false));
        assert!(!span.should_fold(6400, 0, 800, 900, false));
        // Small reclaim below high lacks hysteresis -> suppress.
        assert!(!span.should_fold(6400, 0, 800, 400, false));
        assert!(!span.should_fold(6200, 150, 0, 0, false));
        // Substantial reclaim dropping below high -> fold.
        assert!(span.should_fold(6900, 850, 0, 0, false));
        assert!(span.should_fold(6400, 0, 800, 0, false));
        // Mandatory input ceiling pressure folds whenever strictly shrinking.
        assert!(span.should_fold(7000, 100, 800, 800, false));
        assert!(!span.should_fold(7000, 0, 800, 800, false));
        // Explicit force always folds.
        assert!(span.should_fold(6400, 0, 800, 800, true));
    }

    #[test]
    fn http_projection_preserves_byte_identical_prefix_across_20_consecutive_turns() {
        let mut ctx = SessionContext::new();
        ctx.reload_memory(Some(MemorySnapshot {
            profile: MemoryProfileId::default(),
            revision: MemoryRevision(1),
            text: "Use pure Rust.".into(),
        }))
        .unwrap();
        ctx.commit_turn(1, "seed", "ready");

        let span = ReplaySpan::from_byte_watermarks(16_000, 64_000).unwrap();
        let cache = ProviderCacheConfig::anthropic_ephemeral();
        let mut proj =
            HttpProjection::new(&ctx, AgentMode::Drive, span, "You are SkyStrike.", cache).unwrap();

        let initial_key = proj.key();
        let initial_frozen_hash = proj.frozen_prefix_sha256().unwrap().to_owned();
        let initial_frozen_bytes = proj.frozen_prefix_bytes().to_vec();
        let mut prev_wire = proj.assemble_wire_prefix();

        for turn in 2..=21 {
            ctx.commit_turn(turn, &format!("step {turn}"), &format!("done {turn}"));
            assert!(
                !proj.prepare(&ctx, AgentMode::Drive),
                "ordinary turn {turn} must not rebuild prompt epoch"
            );
            let wire_turn = format!(r#"{{"turn":{turn},"ok":true}}"#).into_bytes();
            let outcome = proj.append_turn(&ctx, wire_turn);
            assert_eq!(outcome, AppendOutcome::Appended);
            assert_eq!(proj.key(), initial_key);
            assert_eq!(proj.frozen_prefix_sha256().unwrap(), initial_frozen_hash);
            assert_eq!(proj.frozen_prefix_bytes(), initial_frozen_bytes.as_slice());

            // Byte-exact append-only invariant: previous wire prefix is an exact prefix of current.
            let next_wire = proj.assemble_wire_prefix();
            assert!(
                next_wire.starts_with(&prev_wire),
                "turn {turn} mutated prior wire prefix bytes!"
            );
            prev_wire = next_wire;
        }
        assert_eq!(proj.committed().len(), 20);
    }

    #[test]
    fn http_projection_rebuilds_on_high_water_memory_mode_and_privacy_revocation() {
        let mut ctx = SessionContext::new();
        let stamp = AdmissionStamp {
            binding: SurfaceBindingRef {
                surface_id: 1,
                binding_generation: 1,
            },
            visibility_revision: 1,
            protection_revision: 1,
            focus_generation: 1,
        };
        assert!(ctx.update_admission(stamp, ProtectionState::Ordinary, 1));
        ctx.commit_turn(1, "seed", "");
        ctx.pin(AnchorKind::Constraint, "stay local").unwrap();

        let mut proj = ctx.http_projection(AgentMode::Drive, 18, 90).unwrap();
        let start_key = proj.key();
        assert_eq!(start_key.prompt_epoch, EpochId(1));

        // Append turns below high water: epoch stays identical.
        ctx.commit_turn(2, "find", "ok");
        assert_eq!(
            proj.append_turn(&ctx, b"turn-two-payload".to_vec()),
            AppendOutcome::Appended
        );
        assert_eq!(proj.key(), start_key);

        // Cross high water -> clean rebuild to next prompt_epoch.
        ctx.commit_turn(3, "latest", "");
        assert_eq!(
            proj.append_turn(&ctx, vec![b'x'; 96]),
            AppendOutcome::RebuiltOnHighWater
        );
        assert_eq!(proj.prompt_epoch(), EpochId(2));
        assert!(proj.committed().is_empty());

        // Reload memory bumps prefix_revision -> prepare rebuilds.
        ctx.reload_memory(Some(MemorySnapshot {
            profile: MemoryProfileId::default(),
            revision: MemoryRevision(2),
            text: "updated pref".into(),
        }))
        .unwrap();
        assert!(proj.prepare(&ctx, AgentMode::Drive));
        assert_eq!(proj.prompt_epoch(), EpochId(3));
        assert_eq!(proj.prefix_revision(), ctx.prefix_revision());

        // Mode change rebuilds.
        assert!(proj.prepare(&ctx, AgentMode::Guide));
        assert_eq!(proj.prompt_epoch(), EpochId(4));

        // Privacy revocation immediately hides snapshot/prefix/committed and bumps privacy_epoch.
        ctx.revoke_privacy(3);
        assert!(proj.snapshot().summary.is_empty());
        assert!(proj.committed().is_empty());
        assert!(proj.frozen_prefix_bytes().is_empty());
        assert!(proj.frozen_prefix_sha256().is_none());
        assert!(proj.prepare(&ctx, AgentMode::Guide));
        assert_eq!(proj.privacy_epoch(), ctx.privacy_epoch());
    }

    #[test]
    fn provider_cache_config_emits_anthropic_openai_gemini_and_local_slot_hints() {
        let snap = EpochSnapshot {
            mode: AgentMode::Drive,
            anchors: Default::default(),
            summary: "user: hi".into(),
            memory: Some(MemorySnapshot {
                profile: MemoryProfileId::default(),
                revision: MemoryRevision(1),
                text: "keep answers short".into(),
            }),
        };

        // Anthropic ephemeral cache_control on both system and last tool.
        let anth = ProviderCacheConfig::anthropic_ephemeral();
        let mut anth_body = JsonValue::object([(
            "tools",
            JsonValue::Array(vec![JsonValue::object([(
                "name",
                JsonValue::String("desktop_act".into()),
            )])]),
        )]);
        anth.apply_to_request(CacheProviderKind::Anthropic, &mut anth_body, "Base", &snap)
            .unwrap();
        let anth_json = to_canonical_json_string(&anth_body).unwrap();
        assert!(anth_json.contains(r#""cache_control":{"type":"ephemeral"}"#));

        // OpenAI prompt_cache_key.
        let oai = ProviderCacheConfig::openai("skystrike-brain-v1");
        let mut oai_body = JsonValue::object(Vec::<(&str, JsonValue)>::new());
        oai.apply_to_request(CacheProviderKind::OpenAi, &mut oai_body, "Base", &snap)
            .unwrap();
        assert_eq!(
            oai_body.get("prompt_cache_key").and_then(JsonValue::as_str),
            Some("skystrike-brain-v1")
        );

        // Gemini split cached_instruction_parts.
        let gem = ProviderCacheConfig::gemini();
        let mut gem_body = JsonValue::object(Vec::<(&str, JsonValue)>::new());
        gem.apply_to_request(CacheProviderKind::Gemini, &mut gem_body, "Base", &snap)
            .unwrap();
        let gem_json = to_canonical_json_string(&gem_body).unwrap();
        assert!(gem_json.contains("systemInstruction"));
        assert!(gem_json.contains("Session history"));

        // llama.cpp id_slot + cache_prompt.
        let local = ProviderCacheConfig::local_slot(3);
        let mut local_body = JsonValue::object(Vec::<(&str, JsonValue)>::new());
        local
            .apply_to_request(CacheProviderKind::LlamaCpp, &mut local_body, "Base", &snap)
            .unwrap();
        assert_eq!(local_body.get("id_slot"), Some(&JsonValue::Int(3)));
        assert_eq!(local_body.get("cache_prompt"), Some(&JsonValue::Bool(true)));

        // Reject secret-looking prompt_cache_key.
        let bad = ProviderCacheConfig::openai("sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789");
        assert!(bad.validate().is_err());
    }

    #[test]
    fn budget_action_socket_rotation_rules() {
        assert_eq!(BudgetAction::local(true), BudgetAction::LocalEviction);
        assert_eq!(BudgetAction::per_request(99, 100), BudgetAction::Keep);
        assert_eq!(
            BudgetAction::per_request(100, 100),
            BudgetAction::RebuildPrompt
        );
        assert!(!BudgetAction::RebuildPrompt.requires_socket_rotation());
        assert_eq!(
            BudgetAction::live(UsageScope::Live, 100, Some(100)),
            BudgetAction::DrainConnection
        );
        assert!(BudgetAction::DrainConnection.requires_socket_rotation());
        assert_eq!(
            BudgetAction::live(UsageScope::PerRequest, 999, Some(100)),
            BudgetAction::Keep
        );
        assert_eq!(
            BudgetAction::connection_lifetime(Duration::from_secs(1), None, true),
            BudgetAction::DrainConnection
        );
    }

    #[test]
    fn local_eviction_does_not_bust_http_prompt_cache_and_wire_digest_is_stable() {
        let mut ctx = SessionContext::new();
        let mut proj = ctx.http_projection(AgentMode::Drive, 2_000, 8_000).unwrap();
        let epoch_before = proj.prompt_epoch();

        // Trigger local legacy-summary eviction in SessionContext without touching prefix_revision.
        ctx.commit_turn(1, &"界".repeat(1_100), "");
        ctx.commit_turn(2, &"a".repeat(1_000), "");
        assert!(ctx.local_evictions > 0);
        assert!(!proj.prepare(&ctx, AgentMode::Drive));
        assert_eq!(proj.prompt_epoch(), epoch_before);

        // Append turns and confirm wire_prefix_sha256 at prior byte length is identical.
        proj.append_turn(&ctx, b"turn-A".to_vec());
        let len_after_a = proj.replay().unwrap().total_bytes();
        let digest_a = proj
            .replay()
            .unwrap()
            .wire_prefix_sha256(len_after_a)
            .unwrap();

        proj.append_turn(&ctx, b"turn-B".to_vec());
        let digest_a_from_b = proj
            .replay()
            .unwrap()
            .wire_prefix_sha256(len_after_a)
            .unwrap();
        assert_eq!(digest_a, digest_a_from_b);

        // Validate watermarks and cache hints edge cases.
        assert!(ReplaySpan::from_byte_watermarks(100, 100).is_err());
        let invalid_slot = ProviderCacheConfig {
            id_slot: Some(-2),
            ..ProviderCacheConfig::default()
        };
        assert!(invalid_slot.validate().is_err());

        let full_cfg = ProviderCacheConfig {
            cache_control: Some(CacheControl::ephemeral_with_ttl(CacheControlTtl::OneHour)),
            prompt_cache_key: Some("sess-k1".into()),
            cached_instruction_parts: true,
            id_slot: Some(2),
            cache_prompt: Some(true),
            keep_alive: Some("10m".into()),
        };
        assert!(full_cfg.validate().is_ok());
        assert_eq!(full_cfg.hints().len(), 5);
    }
}
