//! Exact integer nanodollar [`Tariff`] pricing, hard `max_session_micro_usd`
//! [`SessionMeter`], [`SpendReservation`], and RAII [`AttemptGuard`].
//!
//! Governance invariants:
//! - **Exact integer arithmetic:** All pricing uses nanodollars per token (`nUSD/tok`)
//!   in overflow-proof `u128` arithmetic, rounding up via `div_ceil(1_000)` to micro-USD
//!   (`µUSD = 1e-6 USD`) so spend ceilings always fail closed.
//! - **Per-account concurrency serialization:** When `max_session_micro_usd` is active,
//!   concurrent billable requests (`Tariff::Flat` or `Tariff::Modality`) sharing an
//!   account serialize on a per-account `tokio::sync::Mutex<()>` held inside
//!   [`AttemptGuard`]. The guard settles final or partial usage in `Drop` *before*
//!   releasing the account permit, preventing concurrent cap overshoots.
//! - **Fail-closed on unpriced cloud routes:** When a spend cap is configured, any
//!   route with `tariff == None` and non-local locality (`Cloud` or `Unknown`) is
//!   refused before dispatch. Verified [`Tariff::FreeLocal`] routes continue working
//!   even after the cloud budget is exhausted.
//! - **Honest cost reporting:** `Some(0)` is measured zero cost (`"$0.000000"`),
//!   `None` is unpriced/unknown (`"Unknown"`), and mixed totals format as
//!   `"$X.XXXXXX + Unknown"`. Missing usage reports on billable routes mark
//!   `has_unknown = true` instead of fabricating zero cost.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};
use tokio::time::timeout;

use crate::model_proxy::TokenUsage;
use crate::router::{ModelLocality, ProviderRoute};

// ============================================================================
// Modality-Aware Usage Counters & Wire Parsers
// ============================================================================

/// Modality-aware token and efficiency usage counters settled into [`SessionMeter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeterUsage {
    pub input_tokens: u64,
    pub text_input_tokens: u64,
    pub image_input_tokens: u64,
    pub audio_input_tokens: u64,
    pub cached_input_tokens: u64,
    pub cached_text_input_tokens: u64,
    pub cached_image_input_tokens: u64,
    pub cached_audio_input_tokens: u64,
    pub output_tokens: u64,
    pub text_output_tokens: u64,
    pub audio_output_tokens: u64,
    pub images_sent: u64,
    pub frames_skipped: u64,
    pub retries: u64,
    pub rotations: u64,
}

impl From<TokenUsage> for MeterUsage {
    fn from(u: TokenUsage) -> Self {
        Self {
            input_tokens: u.input_tokens,
            cached_input_tokens: u.cached_tokens,
            output_tokens: u.output_tokens,
            ..Self::default()
        }
    }
}

impl MeterUsage {
    /// Merges cumulative streaming usage snapshots monotonically via per-field max.
    pub fn merge_max(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.text_input_tokens = self.text_input_tokens.max(other.text_input_tokens);
        self.image_input_tokens = self.image_input_tokens.max(other.image_input_tokens);
        self.audio_input_tokens = self.audio_input_tokens.max(other.audio_input_tokens);
        self.cached_input_tokens = self.cached_input_tokens.max(other.cached_input_tokens);
        self.cached_text_input_tokens = self
            .cached_text_input_tokens
            .max(other.cached_text_input_tokens);
        self.cached_image_input_tokens = self
            .cached_image_input_tokens
            .max(other.cached_image_input_tokens);
        self.cached_audio_input_tokens = self
            .cached_audio_input_tokens
            .max(other.cached_audio_input_tokens);
        self.output_tokens = self.output_tokens.max(other.output_tokens);
        self.text_output_tokens = self.text_output_tokens.max(other.text_output_tokens);
        self.audio_output_tokens = self.audio_output_tokens.max(other.audio_output_tokens);
        self.images_sent = self.images_sent.max(other.images_sent);
        self.frames_skipped = self.frames_skipped.max(other.frames_skipped);
        self.retries = self.retries.max(other.retries);
        self.rotations = self.rotations.max(other.rotations);
    }

    /// Parses OpenAI Chat/Responses, Anthropic Messages, Gemini `usageMetadata`, or
    /// Ollama `eval_count`/`prompt_eval_count` usage objects from a JSON event/response.
    pub fn from_provider_event(event: &Value) -> Option<Self> {
        if let Some(meta) = event.get("usageMetadata").filter(|v| v.is_object()) {
            return Self::from_gemini_metadata(meta);
        }
        if event.get("eval_count").is_some() || event.get("prompt_eval_count").is_some() {
            return Some(Self {
                input_tokens: event["prompt_eval_count"].as_u64().unwrap_or(0),
                output_tokens: event["eval_count"].as_u64().unwrap_or(0),
                ..Self::default()
            });
        }
        if let Some(usage) = event
            .pointer("/message/usage")
            .or_else(|| event.pointer("/response/usage"))
            .or_else(|| event.get("usage"))
            .filter(|v| v.is_object())
        {
            if usage.get("cache_read_input_tokens").is_some()
                || usage.get("cache_creation_input_tokens").is_some()
            {
                return Self::from_anthropic_usage(usage);
            }
            return Self::from_openai_usage(usage);
        }
        None
    }

    /// Parses OpenAI Chat (`prompt_tokens`/`completion_tokens`) and Responses
    /// (`input_tokens`/`output_tokens` + modality details) usage JSON.
    pub fn from_openai_usage(usage: &Value) -> Option<Self> {
        let has_any = [
            "input_tokens",
            "prompt_tokens",
            "output_tokens",
            "completion_tokens",
        ]
        .iter()
        .any(|k| usage.get(*k).and_then(Value::as_u64).is_some());
        if !has_any {
            return None;
        }
        let input_tokens = usage["input_tokens"]
            .as_u64()
            .or_else(|| usage["prompt_tokens"].as_u64())
            .unwrap_or(0);
        let output_tokens = usage["output_tokens"]
            .as_u64()
            .or_else(|| usage["completion_tokens"].as_u64())
            .unwrap_or(0);
        let in_details = usage
            .get("input_tokens_details")
            .or_else(|| usage.get("prompt_tokens_details"));
        let out_details = usage
            .get("output_tokens_details")
            .or_else(|| usage.get("completion_tokens_details"));
        let cached_input_tokens = in_details
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let text_input_tokens = in_details
            .and_then(|d| d.get("text_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let image_input_tokens = in_details
            .and_then(|d| d.get("image_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let audio_input_tokens = in_details
            .and_then(|d| d.get("audio_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached_details = in_details.and_then(|d| d.get("cached_tokens_details"));
        let cached_text_input_tokens = cached_details
            .and_then(|d| d.get("text_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached_image_input_tokens = cached_details
            .and_then(|d| d.get("image_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached_audio_input_tokens = cached_details
            .and_then(|d| d.get("audio_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let text_output_tokens = out_details
            .and_then(|d| d.get("text_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let audio_output_tokens = out_details
            .and_then(|d| d.get("audio_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        Some(Self {
            input_tokens,
            text_input_tokens,
            image_input_tokens,
            audio_input_tokens,
            cached_input_tokens,
            cached_text_input_tokens,
            cached_image_input_tokens,
            cached_audio_input_tokens,
            output_tokens,
            text_output_tokens,
            audio_output_tokens,
            ..Self::default()
        })
    }

    /// Parses Anthropic Messages usage JSON (normalizing total input = uncached + cache_read + cache_creation).
    pub fn from_anthropic_usage(usage: &Value) -> Option<Self> {
        let base_in = usage["input_tokens"].as_u64();
        let cache_read = usage["cache_read_input_tokens"].as_u64();
        let cache_create = usage["cache_creation_input_tokens"].as_u64();
        let output = usage["output_tokens"].as_u64();
        if base_in.is_none() && cache_read.is_none() && cache_create.is_none() && output.is_none() {
            return None;
        }
        let total_in = base_in
            .unwrap_or(0)
            .saturating_add(cache_read.unwrap_or(0))
            .saturating_add(cache_create.unwrap_or(0));
        Some(Self {
            input_tokens: total_in,
            cached_input_tokens: cache_read.unwrap_or(0),
            output_tokens: output.unwrap_or(0),
            ..Self::default()
        })
    }

    /// Parses Gemini `usageMetadata` JSON including modality token details.
    pub fn from_gemini_metadata(meta: &Value) -> Option<Self> {
        let prompt = meta["promptTokenCount"].as_u64();
        let response = meta["responseTokenCount"].as_u64().or_else(|| {
            let candidates = meta["candidatesTokenCount"].as_u64();
            let thoughts = meta["thoughtsTokenCount"].as_u64();
            candidates.or(thoughts).map(|_| {
                candidates
                    .unwrap_or(0)
                    .saturating_add(thoughts.unwrap_or(0))
            })
        });
        if prompt.is_none() && response.is_none() {
            return None;
        }
        let sum_modality = |arr: Option<&Value>, kind: &str| -> u64 {
            arr.and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|item| {
                    matches!(
                        (kind, item["modality"].as_str()),
                        ("TEXT", Some("TEXT"))
                            | ("AUDIO", Some("AUDIO"))
                            | ("IMAGE", Some("IMAGE" | "VIDEO"))
                    )
                })
                .filter_map(|item| item["tokenCount"].as_u64())
                .fold(0u64, u64::saturating_add)
        };
        let prompt_details = meta.get("promptTokensDetails");
        let cache_details = meta.get("cacheTokensDetails");
        let out_details = meta
            .get("responseTokensDetails")
            .or_else(|| meta.get("candidatesTokensDetails"));

        Some(Self {
            input_tokens: prompt.unwrap_or(0),
            text_input_tokens: sum_modality(prompt_details, "TEXT"),
            image_input_tokens: sum_modality(prompt_details, "IMAGE"),
            audio_input_tokens: sum_modality(prompt_details, "AUDIO"),
            cached_input_tokens: meta["cachedContentTokenCount"].as_u64().unwrap_or(0),
            cached_text_input_tokens: sum_modality(cache_details, "TEXT"),
            cached_image_input_tokens: sum_modality(cache_details, "IMAGE"),
            cached_audio_input_tokens: sum_modality(cache_details, "AUDIO"),
            output_tokens: response.unwrap_or(0),
            text_output_tokens: sum_modality(out_details, "TEXT"),
            audio_output_tokens: sum_modality(out_details, "AUDIO"),
            ..Self::default()
        })
    }
}

// ============================================================================
// Nanodollar Tariff (`FreeLocal`, `Flat`, `Modality`)
// ============================================================================

/// Exact integer nanodollar-per-token tariff (`$1.00 / 1M tokens == 1_000 nUSD/token`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tariff {
    /// Verified zero-cost local inference (e.g., loopback Ollama / LM Studio / vLLM / ONNX).
    FreeLocal,
    /// Flat per-token nanodollar pricing for fresh input, cached input, and output tokens.
    Flat {
        fresh_in_nano: u64,
        cached_in_nano: u64,
        out_nano: u64,
    },
    /// Modality-differentiated nanodollar pricing for multimodal text/image/audio routes.
    Modality {
        text_in_nano: u64,
        image_in_nano: u64,
        audio_in_nano: u64,
        text_out_nano: u64,
        audio_out_nano: u64,
    },
}

impl Tariff {
    /// Constructs a [`Tariff::Flat`] from millidollars per 1M tokens
    /// (numerically identical to nanodollars per token: e.g. `$3.00 / 1M` = `3_000`).
    pub const fn flat_millidollars_per_million(fresh_in: u64, cached_in: u64, out: u64) -> Self {
        Self::Flat {
            fresh_in_nano: fresh_in,
            cached_in_nano: cached_in,
            out_nano: out,
        }
    }

    /// Returns `true` when this tariff can incur non-zero USD spend and therefore
    /// participates in per-account concurrency serialization under a spend cap.
    pub const fn is_billable(self) -> bool {
        !matches!(self, Self::FreeLocal)
    }

    /// Computes exact cost in micro-USD (`1e-6 USD`), rounding up on any non-zero
    /// nanodollar remainder so hard spend limits always fail closed.
    pub fn quote_micro_usd(self, usage: &MeterUsage) -> u64 {
        let audio_in = u128::from(usage.audio_input_tokens);
        let image = u128::from(usage.image_input_tokens);
        let audio_out = u128::from(usage.audio_output_tokens);
        let input = u128::from(usage.input_tokens)
            .max(u128::from(usage.text_input_tokens) + image + audio_in);
        let output =
            u128::from(usage.output_tokens).max(u128::from(usage.text_output_tokens) + audio_out);
        let cached = u128::from(usage.cached_input_tokens)
            .max(
                u128::from(usage.cached_text_input_tokens)
                    + u128::from(usage.cached_image_input_tokens)
                    + u128::from(usage.cached_audio_input_tokens),
            )
            .min(input);

        let nanos: u128 = match self {
            Self::FreeLocal => return 0,
            Self::Flat {
                fresh_in_nano,
                cached_in_nano,
                out_nano,
            } => (input - cached)
                .saturating_mul(u128::from(fresh_in_nano))
                .saturating_add(cached.saturating_mul(u128::from(cached_in_nano)))
                .saturating_add(output.saturating_mul(u128::from(out_nano))),
            Self::Modality {
                text_in_nano,
                image_in_nano,
                audio_in_nano,
                text_out_nano,
                audio_out_nano,
            } => {
                let text_in = input.saturating_sub(image.saturating_add(audio_in));
                let text_out = output.saturating_sub(audio_out);
                text_in
                    .saturating_mul(u128::from(text_in_nano))
                    .saturating_add(image.saturating_mul(u128::from(image_in_nano)))
                    .saturating_add(audio_in.saturating_mul(u128::from(audio_in_nano)))
                    .saturating_add(text_out.saturating_mul(u128::from(text_out_nano)))
                    .saturating_add(audio_out.saturating_mul(u128::from(audio_out_nano)))
            }
        };
        nanos.div_ceil(1_000).min(u128::from(u64::MAX)) as u64
    }
}

/// Resolves a built-in nanodollar [`Tariff`] for known local or flagship cloud models.
///
/// Unknown cloud models return `None` so capped sessions fail closed unless the
/// operator supplies an explicit tariff.
pub fn lookup_builtin_tariff(
    route: ProviderRoute,
    locality: ModelLocality,
    model: &str,
) -> Option<Tariff> {
    if route.is_local() && locality == ModelLocality::Local {
        return Some(Tariff::FreeLocal);
    }
    let id = model.trim().to_ascii_lowercase();
    let leaf = id.rsplit('/').next().unwrap_or(id.as_str());
    match leaf {
        "gpt-5.4" | "gpt-5.4-latest" => {
            Some(Tariff::flat_millidollars_per_million(2_500, 250, 15_000))
        }
        "gpt-5.4-mini" => Some(Tariff::flat_millidollars_per_million(400, 40, 1_600)),
        "claude-sonnet-5-6" | "claude-sonnet-5-5" => {
            Some(Tariff::flat_millidollars_per_million(3_000, 300, 15_000))
        }
        "claude-opus-5-6" => Some(Tariff::flat_millidollars_per_million(15_000, 1_500, 75_000)),
        "claude-haiku-5-5" => Some(Tariff::flat_millidollars_per_million(800, 80, 4_000)),
        "gemini-3.5-flash" | "gemini-3.8-flash" => Some(Tariff::Modality {
            text_in_nano: 300,
            image_in_nano: 300,
            audio_in_nano: 1_000,
            text_out_nano: 2_500,
            audio_out_nano: 2_500,
        }),
        "gemini-3.1-flash-lite" => Some(Tariff::flat_millidollars_per_million(100, 25, 400)),
        "deepseek-chat" | "deepseek-flash" => {
            Some(Tariff::flat_millidollars_per_million(270, 70, 1_100))
        }
        _ => None,
    }
}

// ============================================================================
// Honest Micro-USD Formatting (`Some(0)` vs `None` vs `+ Unknown`)
// ============================================================================

/// Formats one settled request cost honestly.
///
/// - `Some(0)` -> `"$0.000000"` (measured free local or zero billable spend)
/// - `Some(n)` -> `"$X.XXXXXX"`
/// - `None` -> `"Unknown"` (unpriced route or missing usage report)
pub fn format_single_cost(cost_micro_usd: Option<u64>) -> String {
    match cost_micro_usd {
        Some(micro) => format!("${}.{:06}", micro / 1_000_000, micro % 1_000_000),
        None => "Unknown".to_owned(),
    }
}

/// Formats cumulative session spend honestly.
///
/// - `(0, false)` -> `"$0.000000"`
/// - `(0, true)` -> `"Unknown"`
/// - `(1_500, false)` -> `"$0.001500"`
/// - `(1_500, true)` -> `"$0.001500 + Unknown"`
pub fn format_session_cost(known_micro_usd: u64, has_unknown: bool) -> String {
    if has_unknown && known_micro_usd == 0 {
        return "Unknown".to_owned();
    }
    let suffix = if has_unknown { " + Unknown" } else { "" };
    format!(
        "${}.{:06}{suffix}",
        known_micro_usd / 1_000_000,
        known_micro_usd % 1_000_000
    )
}

// ============================================================================
// Route Descriptors, Metering Errors & Usage Settlement Sink
// ============================================================================

/// Capability role billed against [`SessionMeter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeterRole {
    Speech,
    Brain,
    Decide,
    Motor,
    Verify,
    Guardrail,
}

impl MeterRole {
    /// Canonical lowercase role string matching `telemetry_ledger::UsageRecord::role`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Speech => "speech",
            Self::Brain => "brain",
            Self::Decide => "decide",
            Self::Motor => "motor",
            Self::Verify => "verify",
            Self::Guardrail => "guardrail",
        }
    }
}

/// Provenance of a settled usage event (allows deduplicating native vs relay accounting).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageOrigin {
    NativeBrain,
    RelayBrain,
    Auxiliary,
}

/// Resolved route metadata required for pre-dispatch admission and post-attempt settlement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeteredRoute {
    /// Shared billing account key used to serialize concurrent billable requests.
    pub account_id: String,
    pub provider: String,
    pub model: Option<String>,
    pub role: MeterRole,
    pub locality: ModelLocality,
    pub tariff: Option<Tariff>,
}

impl MeteredRoute {
    /// Convenience builder for a verified local free route.
    pub fn free_local(
        provider: impl Into<String>,
        model: impl Into<String>,
        role: MeterRole,
    ) -> Self {
        let provider = provider.into();
        Self {
            account_id: format!("local:{provider}"),
            provider,
            model: Some(model.into()),
            role,
            locality: ModelLocality::Local,
            tariff: Some(Tariff::FreeLocal),
        }
    }

    /// Convenience builder for a cloud route (priced or unpriced).
    pub fn cloud(
        account_id: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        role: MeterRole,
        tariff: Option<Tariff>,
    ) -> Self {
        Self {
            account_id: account_id.into(),
            provider: provider.into(),
            model: Some(model.into()),
            role,
            locality: ModelLocality::Cloud,
            tariff,
        }
    }

    /// Returns a copy of this route bound to another [`MeterRole`] on the same billing account.
    pub fn for_role(&self, role: MeterRole) -> Self {
        let mut cloned = self.clone();
        cloned.role = role;
        cloned
    }
}

/// Event delivered to a registered [`UsageEventSink`] whenever an attempt settles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageSettlementEvent {
    pub origin: UsageOrigin,
    pub role: MeterRole,
    pub account_id: String,
    pub provider: String,
    pub model: Option<String>,
    pub usage: MeterUsage,
    /// `Some(0)` for verified free local engines, `None` for unpriced routes.
    pub cost_micro_usd: Option<u64>,
}

/// Callback invoked outside internal mutex locks whenever usage settles.
pub type UsageEventSink = Arc<dyn Fn(UsageSettlementEvent) + Send + Sync>;

/// Errors returned when spend admission fails closed or times out.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MeterError {
    #[error("session spending limit reached ({spent_micro_usd} µUSD >= {limit_micro_usd} µUSD)")]
    SpendLimitReached {
        spent_micro_usd: u64,
        limit_micro_usd: u64,
    },
    #[error(
        "unpriced cloud route '{provider}' (model={model:?}) blocked by session spending limit"
    )]
    UnpricedCloudRouteBlocked {
        provider: String,
        model: Option<String>,
    },
    #[error(
        "unpriced route '{provider}' with unknown locality (model={model:?}) blocked by session spending limit"
    )]
    UnpricedUnknownLocalityBlocked {
        provider: String,
        model: Option<String>,
    },
    #[error("timed out waiting for per-account billing serialization lock")]
    LockTimeout,
}

// ============================================================================
// SessionMeter, SpendReservation & RAII AttemptGuard
// ============================================================================

#[derive(Default)]
struct MeterState {
    known_micro_usd: u64,
    has_unknown: bool,
    settled_attempts: u64,
    sink: Option<UsageEventSink>,
}

impl fmt::Debug for MeterState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeterState")
            .field("known_micro_usd", &self.known_micro_usd)
            .field("has_unknown", &self.has_unknown)
            .field("settled_attempts", &self.settled_attempts)
            .field("has_sink", &self.sink.is_some())
            .finish()
    }
}

/// Immutable receipt produced by [`SessionMeter::reserve`] documenting budget state
/// immediately prior to upstream dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpendReservation {
    pub account_id: String,
    pub known_before_micro_usd: u64,
    pub limit_micro_usd: Option<u64>,
}

/// Thread-safe session spend governor enforcing hard `max_session_micro_usd` caps,
/// per-account concurrent billable serialization, and honest unknown-cost tracking.
#[derive(Clone)]
pub struct SessionMeter {
    max_session_micro_usd: Option<u64>,
    state: Arc<StdMutex<MeterState>>,
    account_locks: Arc<StdMutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
}

impl fmt::Debug for SessionMeter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("SessionMeter")
            .field("max_session_micro_usd", &self.max_session_micro_usd)
            .field("known_micro_usd", &state.known_micro_usd)
            .field("has_unknown", &state.has_unknown)
            .field("settled_attempts", &state.settled_attempts)
            .finish()
    }
}

impl SessionMeter {
    /// Creates a new [`SessionMeter`] with an optional hard cap in micro-USD (`1e-6 USD`).
    pub fn new(max_session_micro_usd: Option<u64>) -> Self {
        Self {
            max_session_micro_usd,
            state: Arc::new(StdMutex::new(MeterState::default())),
            account_locks: Arc::new(StdMutex::new(HashMap::new())),
        }
    }

    /// Attaches a [`UsageEventSink`] in builder style.
    pub fn with_usage_sink(self, sink: UsageEventSink) -> Self {
        self.set_usage_sink(sink);
        self
    }

    /// Registers or replaces the [`UsageEventSink`] notified on settlement.
    pub fn set_usage_sink(&self, sink: UsageEventSink) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).sink = Some(sink);
    }

    /// Configured hard spend cap in micro-USD, if any.
    pub const fn max_session_micro_usd(&self) -> Option<u64> {
        self.max_session_micro_usd
    }

    /// Cumulative known spend in micro-USD.
    pub fn known_micro_usd(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .known_micro_usd
    }

    /// Returns `true` if any unpriced route or missing usage report occurred in this session.
    pub fn has_unknown(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_unknown
    }

    /// Number of settled attempts recorded on this meter.
    pub fn settled_attempts(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .settled_attempts
    }

    /// Returns `true` when a hard cap is configured and `known_micro_usd >= limit`.
    pub fn exceeded(&self) -> bool {
        let known = self.known_micro_usd();
        self.max_session_micro_usd
            .is_some_and(|limit| known >= limit)
    }

    /// Remaining known budget in micro-USD, if a hard cap is configured.
    pub fn remaining_micro_usd(&self) -> Option<u64> {
        let known = self.known_micro_usd();
        self.max_session_micro_usd
            .map(|limit| limit.saturating_sub(known))
    }

    /// Formats the session's current spend honestly (`$0.000000`, `Unknown`, or `$X.XXXXXX + Unknown`).
    pub fn format_cost(&self) -> String {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        format_session_cost(state.known_micro_usd, state.has_unknown)
    }

    /// Returns the shared async mutex governing concurrent billable dispatches on `account_id`.
    pub fn account_mutex(&self, account_id: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = self.account_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            locks
                .entry(account_id.to_owned())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    /// Evaluates hard budget admission rules synchronously before dispatch.
    ///
    /// - Blocks non-free routes once `known_micro_usd >= max_session_micro_usd`.
    /// - Fails closed on unpriced routes whose locality is `Cloud` or `Unknown` when a cap is set.
    /// - Allows verified [`Tariff::FreeLocal`] routes even after the cloud cap is reached.
    pub fn reserve(&self, route: &MeteredRoute) -> Result<SpendReservation, MeterError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(limit) = self.max_session_micro_usd {
            if route.tariff != Some(Tariff::FreeLocal) && state.known_micro_usd >= limit {
                return Err(MeterError::SpendLimitReached {
                    spent_micro_usd: state.known_micro_usd,
                    limit_micro_usd: limit,
                });
            }
            if route.tariff.is_none() {
                match route.locality {
                    ModelLocality::Local => {
                        state.has_unknown = true;
                    }
                    ModelLocality::Cloud => {
                        return Err(MeterError::UnpricedCloudRouteBlocked {
                            provider: route.provider.clone(),
                            model: route.model.clone(),
                        });
                    }
                    ModelLocality::Unknown => {
                        return Err(MeterError::UnpricedUnknownLocalityBlocked {
                            provider: route.provider.clone(),
                            model: route.model.clone(),
                        });
                    }
                }
            }
        } else if route.tariff.is_none() {
            state.has_unknown = true;
        }
        Ok(SpendReservation {
            account_id: route.account_id.clone(),
            known_before_micro_usd: state.known_micro_usd,
            limit_micro_usd: self.max_session_micro_usd,
        })
    }

    /// Begins a guarded upstream attempt, serializing concurrent billable requests
    /// sharing `route.account_id` whenever `max_session_micro_usd` is configured.
    ///
    /// Returns an RAII [`AttemptGuard`] that settles usage in `Drop` *before* releasing
    /// the per-account mutex.
    pub async fn begin_attempt(
        &self,
        route: MeteredRoute,
        origin: UsageOrigin,
    ) -> Result<AttemptGuard, MeterError> {
        let permit = if self.max_session_micro_usd.is_some()
            && route.tariff.is_some_and(Tariff::is_billable)
        {
            Some(self.account_mutex(&route.account_id).lock_owned().await)
        } else {
            None
        };
        let reservation = self.reserve(&route)?;
        let effective_origin = if route.role != MeterRole::Brain {
            UsageOrigin::Auxiliary
        } else {
            origin
        };
        Ok(AttemptGuard {
            meter: self.clone(),
            route,
            origin: effective_origin,
            reservation,
            accumulated: None,
            settled: false,
            _account_permit: permit,
        })
    }

    /// Timeout-bounded variant of [`Self::begin_attempt`].
    pub async fn begin_attempt_with_timeout(
        &self,
        route: MeteredRoute,
        origin: UsageOrigin,
        wait_limit: Duration,
    ) -> Result<AttemptGuard, MeterError> {
        let permit = if self.max_session_micro_usd.is_some()
            && route.tariff.is_some_and(Tariff::is_billable)
        {
            let lock = self.account_mutex(&route.account_id);
            let guard = timeout(wait_limit, lock.lock_owned())
                .await
                .map_err(|_| MeterError::LockTimeout)?;
            Some(guard)
        } else {
            None
        };
        let reservation = self.reserve(&route)?;
        let effective_origin = if route.role != MeterRole::Brain {
            UsageOrigin::Auxiliary
        } else {
            origin
        };
        Ok(AttemptGuard {
            meter: self.clone(),
            route,
            origin: effective_origin,
            reservation,
            accumulated: None,
            settled: false,
            _account_permit: permit,
        })
    }

    /// Settles measured usage for `route`, inferring `NativeBrain` vs `Auxiliary` from `route.role`.
    pub fn settle(&self, route: &MeteredRoute, usage: &MeterUsage) -> Option<u64> {
        let origin = if route.role == MeterRole::Brain {
            UsageOrigin::NativeBrain
        } else {
            UsageOrigin::Auxiliary
        };
        self.settle_with_origin(route, Some(usage), origin)
    }

    /// Settles usage with an explicit [`UsageOrigin`].
    ///
    /// When `usage` is `None`:
    /// - Billable or unpriced routes mark `has_unknown = true` and return `None`
    ///   without emitting fabricated zero token counts.
    /// - Verified [`Tariff::FreeLocal`] routes return `Some(0)` (zero USD spent)
    ///   without emitting fabricated token counts.
    pub fn settle_with_origin(
        &self,
        route: &MeteredRoute,
        usage: Option<&MeterUsage>,
        origin: UsageOrigin,
    ) -> Option<u64> {
        let Some(usage) = usage else {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.settled_attempts = state.settled_attempts.saturating_add(1);
            if route.tariff == Some(Tariff::FreeLocal) {
                return Some(0);
            }
            state.has_unknown = true;
            return None;
        };

        let (cost, sink) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.settled_attempts = state.settled_attempts.saturating_add(1);
            let cost = match route.tariff {
                Some(tariff) => {
                    let micro = tariff.quote_micro_usd(usage);
                    state.known_micro_usd = state.known_micro_usd.saturating_add(micro);
                    Some(micro)
                }
                None => {
                    state.has_unknown = true;
                    None
                }
            };
            (cost, state.sink.clone())
        };

        if let Some(sink) = sink {
            sink(UsageSettlementEvent {
                origin,
                role: route.role,
                account_id: route.account_id.clone(),
                provider: route.provider.clone(),
                model: route.model.clone(),
                usage: *usage,
                cost_micro_usd: cost,
            });
        }
        cost
    }

    /// Directly records externally measured micro-USD spend.
    pub fn record_micro_usd(&self, micro_usd: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.known_micro_usd = state.known_micro_usd.saturating_add(micro_usd);
    }

    /// Explicitly marks that unpriced usage occurred during this session.
    pub fn mark_unpriced(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_unknown = true;
    }
}

/// RAII attempt lifecycle guard acquired from [`SessionMeter::begin_attempt`].
///
/// Field ordering guarantees `Drop::drop` settles usage into [`SessionMeter`] *before*
/// `_account_permit` releases the per-account serialization mutex, even across task
/// cancellation, early returns, or panics.
pub struct AttemptGuard {
    meter: SessionMeter,
    route: MeteredRoute,
    origin: UsageOrigin,
    reservation: SpendReservation,
    accumulated: Option<MeterUsage>,
    settled: bool,
    // Must remain the final field so settlement always precedes lock release.
    _account_permit: Option<OwnedMutexGuard<()>>,
}

impl fmt::Debug for AttemptGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AttemptGuard")
            .field("route", &self.route)
            .field("origin", &self.origin)
            .field("reservation", &self.reservation)
            .field("has_accumulated_usage", &self.accumulated.is_some())
            .field("settled", &self.settled)
            .field("holds_account_permit", &self._account_permit.is_some())
            .finish()
    }
}

impl AttemptGuard {
    /// Returns the pre-dispatch [`SpendReservation`] snapshot.
    pub fn reservation(&self) -> &SpendReservation {
        &self.reservation
    }

    /// Returns the [`MeteredRoute`] governed by this attempt.
    pub fn route(&self) -> &MeteredRoute {
        &self.route
    }

    /// Returns `true` if this attempt currently holds a per-account serialization lock.
    pub fn holds_account_permit(&self) -> bool {
        self._account_permit.is_some()
    }

    /// Records or merges observed token usage monotonically via [`MeterUsage::merge_max`].
    pub fn observe_usage(&mut self, usage: MeterUsage) {
        match &mut self.accumulated {
            Some(existing) => existing.merge_max(usage),
            None => self.accumulated = Some(usage),
        }
    }

    /// Inspects a decoded provider JSON event/response and merges any reported usage.
    ///
    /// Returns `true` when usage fields were extracted from `event`.
    pub fn observe_json_event(&mut self, event: &Value) -> bool {
        if let Some(parsed) = MeterUsage::from_provider_event(event) {
            self.observe_usage(parsed);
            true
        } else {
            false
        }
    }

    /// Explicitly settles this attempt now, returning its quoted cost (`Some(0)` for
    /// free local, `Some(n)` for priced billable, `None` for unpriced/missing reports),
    /// then releases the per-account mutex.
    pub fn settle_now(mut self) -> Option<u64> {
        self.settled = true;
        self.meter
            .settle_with_origin(&self.route, self.accumulated.as_ref(), self.origin)
    }
}

impl Drop for AttemptGuard {
    fn drop(&mut self) {
        if !self.settled {
            self.settled = true;
            let _ =
                self.meter
                    .settle_with_origin(&self.route, self.accumulated.as_ref(), self.origin);
        }
    }
}

// ============================================================================
// Deterministic Unit & Concurrency Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[test]
    fn tariff_nanodollar_math_rounds_up_and_supports_free_flat_and_modality() {
        let usage = MeterUsage {
            input_tokens: 1_500,
            cached_input_tokens: 500,
            output_tokens: 200,
            ..Default::default()
        };

        assert_eq!(Tariff::FreeLocal.quote_micro_usd(&usage), 0);

        // Fresh: 1_000 * 3_000 = 3_000_000 nUSD
        // Cached: 500 * 300 = 150_000 nUSD
        // Output: 200 * 15_000 = 3_000_000 nUSD
        // Total: 6_150_000 nUSD -> 6_150 µUSD
        let flat = Tariff::flat_millidollars_per_million(3_000, 300, 15_000);
        assert_eq!(flat.quote_micro_usd(&usage), 6_150);

        // Fractional nanodollars round UP (1 token * 1 nUSD -> ceil(1/1000) = 1 µUSD).
        let tiny_usage = MeterUsage {
            input_tokens: 1,
            ..Default::default()
        };
        let tiny_tariff = Tariff::Flat {
            fresh_in_nano: 1,
            cached_in_nano: 1,
            out_nano: 1,
        };
        assert_eq!(tiny_tariff.quote_micro_usd(&tiny_usage), 1);

        // Modality pricing: 100 text in, 200 image in, 50 audio in, 40 text out, 10 audio out.
        let multimodal = MeterUsage {
            input_tokens: 350,
            text_input_tokens: 100,
            image_input_tokens: 200,
            audio_input_tokens: 50,
            output_tokens: 50,
            text_output_tokens: 40,
            audio_output_tokens: 10,
            ..Default::default()
        };
        let modality = Tariff::Modality {
            text_in_nano: 500,     // 100 * 500 = 50_000
            image_in_nano: 1_000,  // 200 * 1_000 = 200_000
            audio_in_nano: 2_000,  // 50 * 2_000 = 100_000
            text_out_nano: 4_000,  // 40 * 4_000 = 160_000
            audio_out_nano: 8_000, // 10 * 8_000 = 80_000
        };
        // Total = 590_000 nUSD = 590 µUSD.
        assert_eq!(modality.quote_micro_usd(&multimodal), 590);
    }

    #[test]
    fn honest_cost_formatting_distinguishes_some_zero_none_and_plus_unknown() {
        assert_eq!(format_single_cost(Some(0)), "$0.000000");
        assert_eq!(format_single_cost(Some(1_250)), "$0.001250");
        assert_eq!(format_single_cost(None), "Unknown");

        assert_eq!(format_session_cost(0, false), "$0.000000");
        assert_eq!(format_session_cost(0, true), "Unknown");
        assert_eq!(format_session_cost(7_500, false), "$0.007500");
        assert_eq!(format_session_cost(7_500, true), "$0.007500 + Unknown");
    }

    #[test]
    fn capped_meter_fails_closed_on_unpriced_cloud_and_unknown_locality_routes() {
        let meter = SessionMeter::new(Some(10_000));

        let unpriced_cloud = MeteredRoute::cloud(
            "acct-1",
            "openai",
            "custom-unpriced",
            MeterRole::Brain,
            None,
        );
        assert!(matches!(
            meter.reserve(&unpriced_cloud),
            Err(MeterError::UnpricedCloudRouteBlocked { .. })
        ));

        let unpriced_unknown = MeteredRoute {
            account_id: "acct-2".into(),
            provider: "custom-endpoint".into(),
            model: Some("mystery".into()),
            role: MeterRole::Brain,
            locality: ModelLocality::Unknown,
            tariff: None,
        };
        assert!(matches!(
            meter.reserve(&unpriced_unknown),
            Err(MeterError::UnpricedUnknownLocalityBlocked { .. })
        ));

        // Exhaust cap on a priced cloud route, then verify cloud blocks while FreeLocal still passes.
        let priced_cloud = MeteredRoute::cloud(
            "acct-1",
            "openai",
            "gpt-5.4",
            MeterRole::Brain,
            Some(Tariff::flat_millidollars_per_million(10_000, 1_000, 10_000)),
        );
        meter.reserve(&priced_cloud).unwrap();
        let cost = meter.settle(
            &priced_cloud,
            &MeterUsage {
                input_tokens: 1_000,
                ..Default::default()
            },
        );
        assert_eq!(cost, Some(10_000));
        assert!(meter.exceeded());
        assert!(matches!(
            meter.reserve(&priced_cloud),
            Err(MeterError::SpendLimitReached {
                spent_micro_usd: 10_000,
                limit_micro_usd: 10_000
            })
        ));

        let free_local = MeteredRoute::free_local("ollama", "qwen3-vl:2b", MeterRole::Motor);
        meter.reserve(&free_local).unwrap();
        assert_eq!(
            meter.settle(
                &free_local,
                &MeterUsage {
                    input_tokens: 5_000,
                    output_tokens: 200,
                    ..Default::default()
                }
            ),
            Some(0)
        );
        assert_eq!(meter.format_cost(), "$0.010000");
    }

    #[tokio::test]
    async fn concurrent_billable_requests_serialize_on_account_mutex_with_zero_overshoot() {
        let meter = SessionMeter::new(Some(5_000));
        let route = MeteredRoute::cloud(
            "shared-openai-account",
            "openai",
            "gpt-5.4",
            MeterRole::Brain,
            Some(Tariff::flat_millidollars_per_million(5_000, 500, 5_000)),
        );

        let acquired = Arc::new(Notify::new());
        let acquired_clone = Arc::clone(&acquired);
        let meter_a = meter.clone();
        let route_a = route.clone();

        let task_a = tokio::spawn(async move {
            let mut guard = meter_a
                .begin_attempt(route_a, UsageOrigin::NativeBrain)
                .await
                .unwrap();
            assert!(guard.holds_account_permit());
            acquired_clone.notify_one();
            tokio::time::sleep(Duration::from_millis(35)).await;
            // Observe 1_000 input tokens = 5_000 µUSD (reaches the exact cap) and drop to settle.
            guard.observe_usage(MeterUsage {
                input_tokens: 1_000,
                ..Default::default()
            });
            drop(guard);
        });

        acquired.notified().await;

        // Task B targets the same billing account (even under a different role!).
        // It must wait until Task A settles on Drop and then fail closed before dispatch.
        let route_b = route.for_role(MeterRole::Verify);
        let err = meter
            .begin_attempt(route_b, UsageOrigin::Auxiliary)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            MeterError::SpendLimitReached {
                spent_micro_usd: 5_000,
                limit_micro_usd: 5_000,
            }
        );

        task_a.await.unwrap();
        assert_eq!(meter.known_micro_usd(), 5_000);
        assert_eq!(meter.settled_attempts(), 1);
    }

    #[tokio::test]
    async fn attempt_guard_drop_settles_streamed_events_and_marks_missing_reports_unknown() {
        let events_seen = Arc::new(AtomicUsize::new(0));
        let events_clone = Arc::clone(&events_seen);
        let meter = SessionMeter::new(None).with_usage_sink(Arc::new(move |ev| {
            assert_eq!(ev.role, MeterRole::Brain);
            events_clone.fetch_add(1, Ordering::SeqCst);
        }));

        let route = MeteredRoute::cloud(
            "acct-stream",
            "anthropic",
            "claude-sonnet-5-6",
            MeterRole::Brain,
            Some(Tariff::flat_millidollars_per_million(3_000, 300, 15_000)),
        );

        // 1. Streaming Anthropic events observed across chunks settle cleanly on Drop.
        {
            let mut guard = meter
                .begin_attempt(route.clone(), UsageOrigin::NativeBrain)
                .await
                .unwrap();
            assert!(!guard.holds_account_permit()); // uncapped meter does not serialize
            assert!(guard.observe_json_event(&json!({
                "type": "message_start",
                "message": {
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 400,
                        "output_tokens": 1
                    }
                }
            })));
            assert!(guard.observe_json_event(&json!({
                "type": "message_delta",
                "usage": {
                    "output_tokens": 100
                }
            })));
        }
        // Fresh input = 100 * 3000 = 300_000 nUSD
        // Cached input = 400 * 300 = 120_000 nUSD
        // Output = 100 * 15000 = 1_500_000 nUSD
        // Total = 1_920_000 nUSD = 1_920 µUSD
        assert_eq!(meter.known_micro_usd(), 1_920);
        assert!(!meter.has_unknown());
        assert_eq!(events_seen.load(Ordering::SeqCst), 1);

        // 2. Cancelled/aborted billable attempt with NO usage report marks unknown instead of 0.
        {
            let _aborted_guard = meter
                .begin_attempt(route, UsageOrigin::NativeBrain)
                .await
                .unwrap();
        }
        assert!(meter.has_unknown());
        assert_eq!(meter.format_cost(), "$0.001920 + Unknown");
        // No fabricated usage event was emitted for the missing report.
        assert_eq!(events_seen.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn provider_json_parsers_decode_gemini_openai_and_ollama() {
        let gemini = json!({
            "usageMetadata": {
                "promptTokenCount": 500,
                "cachedContentTokenCount": 100,
                "candidatesTokenCount": 80,
                "thoughtsTokenCount": 20,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 300},
                    {"modality": "IMAGE", "tokenCount": 200}
                ],
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 80}
                ]
            }
        });
        let g = MeterUsage::from_provider_event(&gemini).unwrap();
        assert_eq!(g.input_tokens, 500);
        assert_eq!(g.text_input_tokens, 300);
        assert_eq!(g.image_input_tokens, 200);
        assert_eq!(g.cached_input_tokens, 100);
        assert_eq!(g.output_tokens, 100);

        let ollama = json!({"prompt_eval_count": 250, "eval_count": 64});
        let o = MeterUsage::from_provider_event(&ollama).unwrap();
        assert_eq!(o.input_tokens, 250);
        assert_eq!(o.output_tokens, 64);

        assert_eq!(
            lookup_builtin_tariff(ProviderRoute::Ollama, ModelLocality::Local, "qwen3-vl:2b"),
            Some(Tariff::FreeLocal)
        );
        assert_eq!(
            lookup_builtin_tariff(ProviderRoute::OpenAi, ModelLocality::Cloud, "unknown-v9"),
            None
        );

        // Overflow safety: extreme token counts saturate at u64::MAX without panicking.
        let huge = MeterUsage {
            input_tokens: u64::MAX,
            output_tokens: u64::MAX,
            ..Default::default()
        };
        let pricey = Tariff::Flat {
            fresh_in_nano: u64::MAX,
            cached_in_nano: u64::MAX,
            out_nano: u64::MAX,
        };
        assert_eq!(pricey.quote_micro_usd(&huge), u64::MAX);
    }

    #[tokio::test]
    async fn timeout_and_cross_account_concurrency_behave_independently() {
        let meter = SessionMeter::new(Some(50_000));
        let route_a = MeteredRoute::cloud(
            "acct-alpha",
            "openai",
            "gpt-5.4",
            MeterRole::Brain,
            Some(Tariff::flat_millidollars_per_million(1_000, 100, 1_000)),
        );
        let route_b = MeteredRoute::cloud(
            "acct-beta",
            "anthropic",
            "claude-sonnet-5-6",
            MeterRole::Brain,
            Some(Tariff::flat_millidollars_per_million(1_000, 100, 1_000)),
        );

        let guard_a = meter
            .begin_attempt(route_a.clone(), UsageOrigin::NativeBrain)
            .await
            .unwrap();

        // Same account times out while guard_a holds the per-account mutex.
        let err = meter
            .begin_attempt_with_timeout(
                route_a.clone(),
                UsageOrigin::NativeBrain,
                Duration::from_millis(20),
            )
            .await
            .unwrap_err();
        assert_eq!(err, MeterError::LockTimeout);

        // Different account acquires immediately without waiting on acct-alpha.
        let mut guard_b = meter
            .begin_attempt_with_timeout(
                route_b,
                UsageOrigin::NativeBrain,
                Duration::from_millis(50),
            )
            .await
            .unwrap();
        guard_b.observe_usage(MeterUsage {
            input_tokens: 1_000,
            ..Default::default()
        });
        assert_eq!(guard_b.settle_now(), Some(1_000));

        drop(guard_a);
    }
}
