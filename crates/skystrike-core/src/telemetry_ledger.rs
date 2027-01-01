//! Daily sharded JSONL telemetry ledger (`usage-YYYY-MM-DD.jsonl`,
//! `history-YYYY-MM-DD.jsonl`), zero-parse [`HistoryStamp`] poller,
//! `SeekFrom::End(-1)` tail-newline isolation, and 64-second [`TelemetryRing`]
//! rolling latency/throughput/error aggregator.
//!
//! Design invariants:
//! - **Zero PII on disk:** [`HistoryRecord`] carries only bounded normalized
//!   spatial coordinates (`[0.0, 1.0]`), session UUIDs ([`InstanceId`]),
//!   session-local display indices, and monotonic millisecond offsets — never
//!   window titles, prompt text, keystrokes, or pixel buffers.
//! - **Secret-prefix firewall:** [`UsageRecord`] rejects provider/model
//!   identifiers resembling API keys, bearer tokens, JWTs, PEM headers, or
//!   vault references (`sky1:`).
//! - **Crash-safe tail isolation:** Every append checks the final byte via
//!   `SeekFrom::End(-1)` and prepends `\n` if an interrupted writer left a
//!   partial trailing line, without truncating or rewriting earlier records.
//! - **Zero-parse change detection:** [`HistoryStamp`] polls only filesystem
//!   metadata (`symlink_metadata`) plus the current UTC day boundary so UI/CLI
//!   watchers avoid re-parsing JSONL shards unless files changed or midnight
//!   rolled over.
//! - **Pure Rust, zero `unsafe`, zero `serde_json` dependency:** Uses
//!   `skystrike-core`'s RFC 8259 / RFC 8785 [`json_codec`](crate::ledger::json_codec)
//!   and Howard Hinnant's exact civil-date conversion.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::ledger::json_codec::{from_json_str, to_canonical_json_string};
use crate::mcp_server::workflow::NormPoint;
use crate::session_events::InstanceId;

/// Milliseconds in one UTC calendar day (`86_400_000`).
pub const DAY_MS: u64 = 86_400_000;
/// Seconds in one UTC calendar day (`86_400`).
pub const DAY_SECS: u64 = 86_400;
/// Default rolling metric bucket window for [`TelemetryRing`] (`64 s`).
pub const TELEMETRY_WINDOW_SECS: u64 = 64;
/// Default per-provider summary window for [`TelemetryRing`] (`60 s`).
pub const PROVIDER_STAT_WINDOW_SECS: u64 = 60;
/// Default raw record retention horizon in [`TelemetryRing`] (`5 min`).
pub const RECORD_RETENTION_SECS: u64 = 300;
/// Default maximum raw records retained in [`TelemetryRing`].
pub const DEFAULT_MAX_RING_RECORDS: usize = 5_000;
/// Default maximum recent request rows surfaced in [`TelemetrySnapshot`].
pub const DEFAULT_RECENT_CAP: usize = 200;

/// Lowercase prefixes blocked from appearing in ledger `provider` or `model` fields.
const BLOCKED_SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "sk_",
    "rk-",
    "rk_",
    "pk_",
    "aiza",
    "akia",
    "asia",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xox",
    "bearer",
    "eyj",
    "ivbor",
    "api_key",
    "apikey",
    "secret",
    "token-",
    "sky1:",
    "-----begin",
];

// ============================================================================
// UTC Civil Date Helpers (Zero-Dependency Howard Hinnant Algorithm)
// ============================================================================

/// Converts a count of whole days since `1970-01-01` (UTC) into Gregorian `(year, month, day)`.
///
/// Uses Howard Hinnant's exact `civil_from_days` algorithm with March as month 0
/// so leap days land cleanly at the end of each 400-year era.
pub const fn civil_date_from_unix_day(day: u64) -> (u64, u32, u32) {
    let days = day.saturating_add(719_468);
    let era = days / 146_097;
    let doe = days % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dom = doy - (153 * mp + 2) / 5 + 1;
    let month = (mp + 2) % 12 + 1;
    let year = era * 400 + yoe + if month <= 2 { 1 } else { 0 };
    (year, month as u32, dom as u32)
}

/// Formats a Unix UTC day index as `YYYY-MM-DD`.
pub fn format_utc_date(day: u64) -> String {
    let (year, month, dom) = civil_date_from_unix_day(day);
    format!("{year:04}-{month:02}-{dom:02}")
}

/// Returns the UTC day index (`timestamp_ms / DAY_MS`) for a Unix millisecond timestamp.
#[inline]
pub const fn utc_day_from_timestamp_ms(timestamp_ms: u64) -> u64 {
    timestamp_ms / DAY_MS
}

/// Returns the current wall-clock Unix timestamp in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u128::from(u64::MAX)) as u64
}

fn system_time_to_utc_day(now: SystemTime) -> io::Result<u64> {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_secs();
    Ok(secs / DAY_SECS)
}

// ============================================================================
// Identifier Validation & Honest Micro-USD Formatting
// ============================================================================

/// Validates that a ledger `provider` or `model` identifier is short, ASCII-safe,
/// free of path traversal or URL schemes, and never starts with a secret prefix.
pub fn is_valid_ledger_identifier(value: &str) -> bool {
    if !(1..=96).contains(&value.len()) {
        return false;
    }
    let bytes = value.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(b))
    {
        return false;
    }
    if value.contains("..") || value.contains("//") || value.contains("://") || value.ends_with('/')
    {
        return false;
    }
    let lower = value.to_ascii_lowercase();
    !BLOCKED_SECRET_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// Sanitizes an arbitrary provider or model string into a safe ledger identifier.
///
/// Strings resembling API keys or credentials are unconditionally replaced with `"redacted"`.
pub fn sanitize_ledger_identifier(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return "unknown".to_owned();
    }
    let lower = trimmed.to_ascii_lowercase();
    if BLOCKED_SECRET_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || trimmed.contains("://")
    {
        return "redacted".to_owned();
    }
    let mut id = String::with_capacity(trimmed.len().min(96));
    if !trimmed.starts_with(|c: char| c.is_ascii_alphanumeric()) {
        id.push('x');
    }
    let mut prev_slash = false;
    let mut prev_dot = false;
    for ch in trimmed.chars() {
        if id.len() >= 96 {
            break;
        }
        let mapped = if ch.is_ascii_alphanumeric() || "-_.:/".contains(ch) {
            ch
        } else {
            '_'
        };
        if (mapped == '/' && prev_slash) || (mapped == '.' && prev_dot) {
            id.push('_');
            prev_slash = false;
            prev_dot = false;
        } else {
            id.push(mapped);
            prev_slash = mapped == '/';
            prev_dot = mapped == '.';
        }
    }
    while id.ends_with('/') {
        id.pop();
    }
    if id.is_empty() || !is_valid_ledger_identifier(&id) {
        "redacted".to_owned()
    } else {
        id
    }
}

/// Validates a canonical SkyStrike model/controller role label.
pub fn is_valid_usage_role(role: &str) -> bool {
    matches!(
        role,
        "brain"
            | "speech"
            | "decide"
            | "decider"
            | "motor"
            | "verify"
            | "ground"
            | "vision"
            | "asr"
            | "tts"
            | "guardrail"
            | "terminal"
            | "browser"
    )
}

/// Formats accumulated micro-USD spend honestly, never conflating unknown pricing with `$0`.
///
/// - `(0, false)` -> `"$0.000000"` (measured free local or zero billable spend)
/// - `(0, true)` -> `"Unknown"`
/// - `(1_250, false)` -> `"$0.001250"`
/// - `(1_250, true)` -> `"$0.001250 + Unknown"`
pub fn format_micro_usd(known_micro_usd: u64, has_unknown: bool) -> String {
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
// Usage Telemetry Records & Daily Summaries
// ============================================================================

/// One append-only token and micro-USD accounting row in `usage-YYYY-MM-DD.jsonl`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UsageRecord {
    pub timestamp_ms: u64,
    pub role: String,
    pub provider: String,
    pub model: String,
    pub input_tokens: u64,
    pub text_input_tokens: u64,
    pub image_input_tokens: u64,
    pub audio_input_tokens: u64,
    /// Subset of input tokens served from provider prompt cache.
    pub cached_tokens: u64,
    pub cached_text_input_tokens: u64,
    pub cached_image_input_tokens: u64,
    pub cached_audio_input_tokens: u64,
    pub output_tokens: u64,
    pub text_output_tokens: u64,
    pub audio_output_tokens: u64,
    pub images_sent: u64,
    pub frames_skipped: u64,
    pub decider_calls_saved: u64,
    pub bytes_avoided: u64,
    pub retries: u64,
    pub rotations: u64,
    /// `None` means the route had no known tariff. `Some(0)` means verified zero cost.
    pub micro_usd: Option<u64>,
}

impl UsageRecord {
    /// Ensures aggregate token counters are never smaller than the sum of their modality parts.
    pub fn with_totals(mut self) -> Self {
        self.input_tokens = self.input_tokens.max(
            self.text_input_tokens
                .saturating_add(self.image_input_tokens)
                .saturating_add(self.audio_input_tokens),
        );
        self.output_tokens = self.output_tokens.max(
            self.text_output_tokens
                .saturating_add(self.audio_output_tokens),
        );
        self.cached_tokens = self.cached_tokens.max(
            self.cached_text_input_tokens
                .saturating_add(self.cached_image_input_tokens)
                .saturating_add(self.cached_audio_input_tokens),
        );
        self
    }

    /// Returns `true` when role, provider, and model pass strict zero-secret validation.
    pub fn is_valid(&self) -> bool {
        is_valid_usage_role(&self.role)
            && is_valid_ledger_identifier(&self.provider)
            && is_valid_ledger_identifier(&self.model)
    }
}

/// Aggregated token and micro-USD summary for one `(role, provider, model)` route.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderUsageSummary {
    pub role: String,
    pub provider: String,
    pub model: String,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub bytes_avoided: u64,
    pub decider_calls_saved: u64,
    pub known_micro_usd: u64,
    pub has_unknown_pricing: bool,
}

impl ProviderUsageSummary {
    /// Honest human-readable cost string (`$0.000000`, `Unknown`, or `$X.XXXXXX + Unknown`).
    pub fn formatted_cost(&self) -> String {
        format_micro_usd(self.known_micro_usd, self.has_unknown_pricing)
    }
}

/// Aggregated multi-day token and micro-USD summary across all routes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageSummary {
    pub records: usize,
    pub input_tokens: u64,
    pub text_input_tokens: u64,
    pub image_input_tokens: u64,
    pub audio_input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub text_output_tokens: u64,
    pub audio_output_tokens: u64,
    pub images_sent: u64,
    pub frames_skipped: u64,
    pub decider_calls_saved: u64,
    pub bytes_avoided: u64,
    pub known_micro_usd: u64,
    pub has_unknown_pricing: bool,
    pub by_route: Vec<ProviderUsageSummary>,
}

impl UsageSummary {
    /// Aggregates a batch of [`UsageRecord`] rows into totals and per-route breakdowns.
    pub fn aggregate(records: Vec<UsageRecord>) -> Self {
        let mut totals = Self {
            records: records.len(),
            ..Self::default()
        };
        let mut routes: BTreeMap<(String, String, String), ProviderUsageSummary> = BTreeMap::new();
        for rec in records {
            let rec = rec.with_totals();
            totals.input_tokens = totals.input_tokens.saturating_add(rec.input_tokens);
            totals.text_input_tokens = totals
                .text_input_tokens
                .saturating_add(rec.text_input_tokens);
            totals.image_input_tokens = totals
                .image_input_tokens
                .saturating_add(rec.image_input_tokens);
            totals.audio_input_tokens = totals
                .audio_input_tokens
                .saturating_add(rec.audio_input_tokens);
            totals.cached_tokens = totals.cached_tokens.saturating_add(rec.cached_tokens);
            totals.output_tokens = totals.output_tokens.saturating_add(rec.output_tokens);
            totals.text_output_tokens = totals
                .text_output_tokens
                .saturating_add(rec.text_output_tokens);
            totals.audio_output_tokens = totals
                .audio_output_tokens
                .saturating_add(rec.audio_output_tokens);
            totals.images_sent = totals.images_sent.saturating_add(rec.images_sent);
            totals.frames_skipped = totals.frames_skipped.saturating_add(rec.frames_skipped);
            totals.decider_calls_saved = totals
                .decider_calls_saved
                .saturating_add(rec.decider_calls_saved);
            totals.bytes_avoided = totals.bytes_avoided.saturating_add(rec.bytes_avoided);

            let route = routes
                .entry((rec.role, rec.provider, rec.model))
                .or_insert_with_key(|(role, provider, model)| ProviderUsageSummary {
                    role: role.clone(),
                    provider: provider.clone(),
                    model: model.clone(),
                    ..Default::default()
                });
            route.input_tokens = route.input_tokens.saturating_add(rec.input_tokens);
            route.cached_tokens = route.cached_tokens.saturating_add(rec.cached_tokens);
            route.output_tokens = route.output_tokens.saturating_add(rec.output_tokens);
            route.bytes_avoided = route.bytes_avoided.saturating_add(rec.bytes_avoided);
            route.decider_calls_saved = route
                .decider_calls_saved
                .saturating_add(rec.decider_calls_saved);
            if let Some(cost) = rec.micro_usd {
                route.known_micro_usd = route.known_micro_usd.saturating_add(cost);
                totals.known_micro_usd = totals.known_micro_usd.saturating_add(cost);
            } else {
                route.has_unknown_pricing = true;
                totals.has_unknown_pricing = true;
            }
        }
        totals.by_route = routes.into_values().collect();
        totals
    }

    /// Honest human-readable cost string (`$0.000000`, `Unknown`, or `$X.XXXXXX + Unknown`).
    pub fn formatted_cost(&self) -> String {
        format_micro_usd(self.known_micro_usd, self.has_unknown_pricing)
    }
}

// ============================================================================
// Zero-PII Spatial History Records (`history-YYYY-MM-DD.jsonl`)
// ============================================================================

/// Wire schema version for [`HistoryStep`]. Unknown versions fail deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u8")]
pub struct HistoryVersion(u8);

impl HistoryVersion {
    /// Schema version 1.
    pub const V1: Self = Self(1);

    /// Returns the raw numeric schema version.
    pub const fn as_u8(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for HistoryVersion {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::V1),
            _ => Err("unsupported history version"),
        }
    }
}

/// Strictly bounded `[0.0, 1.0]` normalized 2D point. Rejects `NaN`, infinities,
/// and out-of-range axes at construction and deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "[f64; 2]")]
pub struct HistoryPoint([f64; 2]);

// Construction rejects NaN, so equality is strictly reflexive.
impl Eq for HistoryPoint {}

impl HistoryPoint {
    /// Constructs a validated normalized spatial point in `[0.0, 1.0]^2`.
    pub fn new(x: f64, y: f64) -> Result<Self, &'static str> {
        Self::try_from([x, y])
    }

    /// Normalized horizontal axis in `[0.0, 1.0]`.
    pub const fn x(self) -> f64 {
        self.0[0]
    }

    /// Normalized vertical axis in `[0.0, 1.0]`.
    pub const fn y(self) -> f64 {
        self.0[1]
    }
}

impl TryFrom<[f64; 2]> for HistoryPoint {
    type Error = &'static str;

    fn try_from(axes: [f64; 2]) -> Result<Self, Self::Error> {
        if axes
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            Ok(Self(axes))
        } else {
            Err("history coordinates must be finite values in [0.0, 1.0]")
        }
    }
}

impl From<HistoryPoint> for NormPoint {
    fn from(HistoryPoint([x, y]): HistoryPoint) -> Self {
        Self { x, y }
    }
}

impl TryFrom<NormPoint> for HistoryPoint {
    type Error = &'static str;

    fn try_from(point: NormPoint) -> Result<Self, Self::Error> {
        Self::try_from([point.x, point.y])
    }
}

/// Coarse action category logged in spatial history (never raw text or key names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryAction {
    Move,
    Click,
    Drag,
    Scroll,
    Key,
    Text,
    Wait,
    Inspect,
    Launch,
    Focus,
    Terminal,
    Browser,
}

/// Purely geometric descriptor for one history step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HistoryDescriptor {
    NonSpatial,
    Point(HistoryPoint),
    Vector {
        from: HistoryPoint,
        to: HistoryPoint,
    },
}

/// Outcome disposition recorded for one history step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryDisposition {
    Planned,
    Executed,
    Verified,
    AppliedUnverified,
    Blocked,
    Cancelled,
    Failed,
}

/// High-level session lifecycle state attached to a [`HistoryRecord`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistorySessionState {
    Idle,
    Ready,
    Listening,
    Running,
    Paused,
    Stopped,
    Faulted,
}

/// One zero-PII step inside [`HistoryRecord`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryStep {
    pub version: HistoryVersion,
    pub action: HistoryAction,
    pub descriptor: HistoryDescriptor,
    /// Session-local display index only; never OS monitor names or window titles.
    pub display_ref: u32,
    pub offset_ms: u64,
    pub disposition: HistoryDisposition,
    pub confirmed: bool,
    pub dry_run: bool,
}

/// Monotonically ordered sequence of [`HistoryStep`] entries enforced at construction
/// and deserialization.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<HistoryStep>")]
pub struct HistorySteps(Vec<HistoryStep>);

impl HistorySteps {
    /// Returns the immutable slice of steps.
    pub fn steps(&self) -> &[HistoryStep] {
        &self.0
    }

    /// Returns `true` if no steps were recorded.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns `true` if at least one step carries spatial point or vector geometry.
    pub fn has_spatial(&self) -> bool {
        self.0
            .iter()
            .any(|step| !matches!(step.descriptor, HistoryDescriptor::NonSpatial))
    }
}

impl TryFrom<Vec<HistoryStep>> for HistorySteps {
    type Error = &'static str;

    fn try_from(steps: Vec<HistoryStep>) -> Result<Self, Self::Error> {
        if steps.is_sorted_by_key(|step| step.offset_ms) {
            Ok(Self(steps))
        } else {
            Err("history step offsets must be monotonically non-decreasing")
        }
    }
}

/// Zero-PII metadata-only turn summary persisted in `history-YYYY-MM-DD.jsonl`.
///
/// Contains no free-form text, prompt content, window titles, keystrokes, or screenshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryRecord {
    pub timestamp_ms: u64,
    pub session_id: InstanceId,
    pub generation_id: u64,
    pub turn_id: u64,
    pub state: HistorySessionState,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "HistorySteps::is_empty")]
    pub steps: HistorySteps,
}

// ============================================================================
// TelemetryEvent, TelemetrySink, HistoryStamp & Daily Sharded JsonlLedger
// ============================================================================

/// Typed telemetry event accepted by [`TelemetrySink`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TelemetryEvent {
    Usage(UsageRecord),
    History(HistoryRecord),
}

/// Trait implemented by persistent or in-memory telemetry backends.
pub trait TelemetrySink: Send + Sync {
    /// Persists or buffers one typed [`TelemetryEvent`].
    fn record(&self, event: TelemetryEvent) -> io::Result<()>;
}

/// Metadata fingerprint of one daily history JSONL shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryFileStamp {
    pub name: String,
    pub len: u64,
    pub modified: SystemTime,
}

/// Zero-parse change-detection stamp across a sliding window of daily history shards.
///
/// Captures `today_utc_day` alongside `(filename, byte_len, mtime)` from `symlink_metadata`
/// so callers skip JSONL parsing when unchanged while still noticing midnight rollovers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryStamp {
    pub today_utc_day: u64,
    pub files: Vec<HistoryFileStamp>,
}

/// Daily sharded append-only JSONL ledger storing `usage-YYYY-MM-DD.jsonl` and
/// `history-YYYY-MM-DD.jsonl` shards with symlink rejection and `SeekFrom::End(-1)`
/// tail-newline isolation.
#[derive(Clone, Debug)]
pub struct JsonlLedger {
    base_dir: PathBuf,
    access: Arc<Mutex<()>>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStage {
    FrameCaptured,
    SketchPlanner,
    SketchSpeechIgnored,
    SketchRetry,
    SketchRepair,
    SketchVerified,
    WorkerStarted,
    WorkerReused,
    PromptWritten,
    FirstModelText,
    FirstPlannedPath,
    FirstStrokeSent,
    ReviewStarted,
    SpeechDetected,
    SpeechEnded,
    TranscriptReady,
    TranscriptEmpty,
    TranscriptEcho,
    TranscriptNoise,
    TranscriptDuplicate,
    TranscriptSuperseded,
    MicrophoneRetry,
    MicrophoneLost,
    MicrophoneClosed,
    TakeoverPaused,
    SpeechDiscarded,
    SpeechShortcut,
    ScrollStarted,
    ScrollStopped,
    ScrollBlocked,
    HudRestored,
    HudBlocked,
    TranscriptionFailed,
    InputRejected,
    Submitted,
    Planning,
    ModelReply,
    ModelFailed,
    InvalidPlan,
    UnknownAction,
    InvalidArguments,
    IncompleteBatch,
    NoRoute,
    ConsentRequired,
    TargetChanged,
    LayoutChanged,
    Redraw,
    Unconfirmed,
    ClickRecheck,
    ClickResumed,
    ClickNoAnchor,
    ClickNoSnapshot,
    ClickNoFrame,
    WindowWaiting,
    WindowVerified,
    WindowTimeout,
    LaunchUnproven,
    LaunchAmbiguous,
    ModelProse,
    ModelAsked,
    DoneDeferred,
    DoneReported,
    ConfirmationRequested,
    PolicyBlocked,
    Completed,
    Ended,
}
impl JsonlLedger {
    /// Opens or creates a daily sharded ledger rooted at an absolute `base_dir`.
    pub fn new(base_dir: PathBuf) -> io::Result<Self> {
        if !base_dir.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected absolute telemetry directory",
            ));
        }
        reject_symlink_ancestors(&base_dir)?;
        fs::create_dir_all(&base_dir)?;
        reject_symlink_ancestors(&base_dir)?;
        Ok(Self {
            base_dir,
            access: Arc::new(Mutex::new(())),
        })
    }

    /// Root directory containing daily JSONL shard files.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// Appends a validated [`UsageRecord`] to `usage-YYYY-MM-DD.jsonl`.
    pub fn record_usage(&self, record: UsageRecord) -> io::Result<()> {
        let normalized = record.with_totals();
        if !normalized.is_valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid telemetry usage role, provider, or model identifier",
            ));
        }
        self.append_row("usage", normalized.timestamp_ms, &normalized)
    }

    /// Appends a zero-PII [`HistoryRecord`] to `history-YYYY-MM-DD.jsonl`.
    pub fn record_history(&self, record: HistoryRecord) -> io::Result<()> {
        self.append_row("history", record.timestamp_ms, &record)
    }

    /// Operational breadcrumbs. Fixed vocabulary only. No request, window or model text.
    pub fn record_stage(&self, timestamp_ms: u64, turn: u64, stage: TurnStage) -> io::Result<()> {
        #[derive(Serialize)]
        struct Stage {
            timestamp_ms: u64,
            turn: u64,
            stage: TurnStage,
        }
        self.append_row(
            "stages",
            timestamp_ms,
            &Stage {
                timestamp_ms,
                turn,
                stage,
            },
        )
    }

    fn append_row(&self, kind: &str, timestamp_ms: u64, row: &impl Serialize) -> io::Result<()> {
        let day = format_utc_date(utc_day_from_timestamp_ms(timestamp_ms));
        if day.len() != 10 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid ledger UTC date",
            ));
        }
        let mut encoded = to_canonical_json_string(row)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?
            .into_bytes();
        encoded.push(b'\n');

        let _guard = self
            .access
            .lock()
            .map_err(|_| io::Error::other("telemetry ledger lock poisoned"))?;
        reject_symlink_ancestors(&self.base_dir)?;
        let path = self.base_dir.join(format!("{kind}-{day}.jsonl"));
        reject_symlink_io(&path)?;

        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(&path)?;

        // Isolate a torn/unterminated last line left by an interrupted writer
        // without truncating or rewriting any earlier committed bytes.
        if file.metadata()?.len() > 0 {
            file.seek(SeekFrom::End(-1))?;
            let mut tail = [0u8; 1];
            file.read_exact(&mut tail)?;
            if tail[0] != b'\n' {
                encoded.insert(0, b'\n');
            }
        }
        file.write_all(&encoded)?;
        file.flush()
    }

    /// Reads shards for the last `days` UTC calendar days (inclusive of `now`'s UTC day).
    ///
    /// Enumerates existing files in `base_dir` rather than probing every calendar date,
    /// so `days = usize::MAX` stays fast and bounded by actual files on disk.
    fn read_window<T: DeserializeOwned>(
        &self,
        kind: &str,
        days: usize,
        now: SystemTime,
        validate: impl Fn(&T, &str) -> bool,
    ) -> io::Result<Vec<T>> {
        if days == 0 {
            return Ok(Vec::new());
        }
        let today = system_time_to_utc_day(now)?;
        let span = (days - 1) as u64;
        let first = format_utc_date(today.saturating_sub(span));
        let last = format_utc_date(today);
        let prefix = format!("{kind}-");

        let _guard = self
            .access
            .lock()
            .map_err(|_| io::Error::other("telemetry ledger lock poisoned"))?;
        reject_symlink_ancestors(&self.base_dir)?;
        let mut paths: Vec<(String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&self.base_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(day) = name
                .to_str()
                .and_then(|s| s.strip_prefix(&prefix))
                .and_then(|s| s.strip_suffix(".jsonl"))
            else {
                continue;
            };
            if day.len() == 10
                && (first.as_str()..=last.as_str()).contains(&day)
                && entry.file_type()?.is_file()
            {
                paths.push((day.to_owned(), entry.path()));
            }
        }
        paths.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let mut rows = Vec::new();
        let mut skipped = 0usize;
        for (day, path) in paths {
            reject_symlink_io(&path)?;
            let file = OpenOptions::new().read(true).open(&path)?;
            let reader = BufReader::new(file);
            for line_res in reader.split(b'\n') {
                let raw = line_res?;
                let trimmed = trim_ascii_ws(&raw);
                if trimmed.is_empty() {
                    continue;
                }
                let parsed = std::str::from_utf8(trimmed)
                    .ok()
                    .and_then(|s| from_json_str::<T>(s).ok());
                match parsed {
                    Some(row) if validate(&row, &day) => rows.push(row),
                    _ => skipped += 1,
                }
            }
        }
        if skipped > 0 {
            tracing::warn!(
                target: "skystrike::telemetry",
                kind,
                skipped,
                "Skipped invalid or torn ledger records"
            );
        }
        Ok(rows)
    }

    /// Reads all valid [`UsageRecord`] rows within the last `days` UTC days.
    pub fn usage_records(&self, days: usize) -> io::Result<Vec<UsageRecord>> {
        self.usage_records_at(days, SystemTime::now())
    }

    /// Deterministic clock variant of [`Self::usage_records`].
    pub fn usage_records_at(&self, days: usize, now: SystemTime) -> io::Result<Vec<UsageRecord>> {
        let rows = self.read_window("usage", days, now, |rec: &UsageRecord, day| {
            rec.is_valid() && format_utc_date(utc_day_from_timestamp_ms(rec.timestamp_ms)) == day
        })?;
        Ok(rows.into_iter().map(UsageRecord::with_totals).collect())
    }

    /// Aggregates [`UsageSummary`] across the last `days` UTC days.
    pub fn usage_summary(&self, days: usize) -> io::Result<UsageSummary> {
        self.usage_summary_at(days, SystemTime::now())
    }

    /// Deterministic clock variant of [`Self::usage_summary`].
    pub fn usage_summary_at(&self, days: usize, now: SystemTime) -> io::Result<UsageSummary> {
        self.usage_records_at(days, now)
            .map(UsageSummary::aggregate)
    }

    /// Computes a zero-parse [`HistoryStamp`] across the trailing `days` UTC shards.
    ///
    /// Inspects only filesystem metadata (`symlink_metadata`), never opening or
    /// parsing JSONL contents, and always embeds `today_utc_day` so midnight
    /// rollovers invalidate cached views even before new writes occur.
    pub fn history_stamp(&self, days: usize, now: SystemTime) -> io::Result<HistoryStamp> {
        reject_symlink_ancestors(&self.base_dir)?;
        let today_utc_day = system_time_to_utc_day(now)?;
        let mut files = Vec::new();
        for offset in 0..days {
            let day = today_utc_day.saturating_sub(offset as u64);
            let name = format!("history-{}.jsonl", format_utc_date(day));
            match fs::symlink_metadata(self.base_dir.join(&name)) {
                Ok(meta) if meta.file_type().is_file() && !metadata_is_reparse_point(&meta) => {
                    files.push(HistoryFileStamp {
                        name,
                        len: meta.len(),
                        modified: meta.modified()?,
                    });
                }
                Ok(meta) if meta.file_type().is_symlink() || metadata_is_reparse_point(&meta) => {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "refusing symlink or reparse point telemetry path '{}'",
                            self.base_dir.join(&name).display()
                        ),
                    ));
                }
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
            if day == 0 {
                break;
            }
        }
        Ok(HistoryStamp {
            today_utc_day,
            files,
        })
    }

    /// Reads all valid [`HistoryRecord`] rows within the last `days` UTC days.
    pub fn history_records(&self, days: usize) -> io::Result<Vec<HistoryRecord>> {
        self.history_records_at(days, SystemTime::now())
    }

    /// Deterministic clock variant of [`Self::history_records`].
    pub fn history_records_at(
        &self,
        days: usize,
        now: SystemTime,
    ) -> io::Result<Vec<HistoryRecord>> {
        self.read_window("history", days, now, |rec: &HistoryRecord, day| {
            format_utc_date(utc_day_from_timestamp_ms(rec.timestamp_ms)) == day
        })
    }

    /// Finds the most recent non-empty [`HistorySteps`] recorded for `session_id`.
    pub fn find_history_steps(&self, session_id: InstanceId) -> io::Result<Option<HistorySteps>> {
        self.find_history_steps_at(session_id, None, SystemTime::now())
    }

    /// Finds non-empty [`HistorySteps`] for `session_id` optionally pinned to `timestamp_ms`.
    pub fn find_history_steps_at(
        &self,
        session_id: InstanceId,
        timestamp_ms: Option<u64>,
        now: SystemTime,
    ) -> io::Result<Option<HistorySteps>> {
        Ok(self
            .history_records_at(usize::MAX, now)?
            .into_iter()
            .filter(|rec| {
                rec.session_id == session_id
                    && timestamp_ms.is_none_or(|ts| ts == rec.timestamp_ms)
                    && !rec.steps.is_empty()
            })
            .max_by_key(|rec| rec.timestamp_ms)
            .map(|rec| rec.steps))
    }

    /// Returns `(session_id, timestamp_ms)` for the latest history record containing
    /// spatial (point or vector) step geometry within the last `days` UTC days.
    pub fn latest_spatial_trace(&self, days: usize) -> io::Result<Option<(InstanceId, u64)>> {
        self.latest_spatial_trace_at(days, SystemTime::now())
    }

    /// Deterministic clock variant of [`Self::latest_spatial_trace`].
    pub fn latest_spatial_trace_at(
        &self,
        days: usize,
        now: SystemTime,
    ) -> io::Result<Option<(InstanceId, u64)>> {
        Ok(self
            .history_records_at(days, now)?
            .into_iter()
            .filter(|rec| rec.steps.has_spatial())
            .max_by_key(|rec| rec.timestamp_ms)
            .map(|rec| (rec.session_id, rec.timestamp_ms)))
    }

    /// Returns the `session_id` of the latest spatial trace within the last `days` UTC days.
    pub fn latest_history_session(&self, days: usize) -> io::Result<Option<InstanceId>> {
        Ok(self.latest_spatial_trace(days)?.map(|(id, _)| id))
    }
}

impl TelemetrySink for JsonlLedger {
    fn record(&self, event: TelemetryEvent) -> io::Result<()> {
        match event {
            TelemetryEvent::Usage(rec) => self.record_usage(rec),
            TelemetryEvent::History(rec) => self.record_history(rec),
        }
    }
}

#[cfg(target_os = "macos")]
fn is_macos_sip_root_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var" | "/tmp" | "/etc"))
        && fs::read_link(path)
            .ok()
            .and_then(|t| t.to_str().map(|s| s.starts_with("private/")))
            .unwrap_or(false)
}

#[cfg(not(target_os = "macos"))]
fn is_macos_sip_root_symlink(_path: &Path) -> bool {
    false
}

fn reject_symlink_ancestors(path: &Path) -> io::Result<()> {
    let mut cur = PathBuf::new();
    for component in path.components() {
        cur.push(component.as_os_str());
        if matches!(
            component,
            std::path::Component::Prefix(_) | std::path::Component::RootDir
        ) || is_macos_sip_root_symlink(&cur)
        {
            continue;
        }
        reject_symlink_io(&cur)?;
    }
    Ok(())
}

fn reject_symlink_io(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || metadata_is_reparse_point(&meta) => {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing symlink or reparse point telemetry path '{}'",
                    path.display()
                ),
            ))
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(windows)]
fn metadata_is_reparse_point(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn metadata_is_reparse_point(_meta: &fs::Metadata) -> bool {
    false
}

fn trim_ascii_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

// ============================================================================
// 64-Second Rolling TelemetryRing (req/s, p50_ms, p95_ms, err%)
// ============================================================================

/// One captured inference or controller request fed into [`TelemetryRing`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryRequestRecord {
    pub timestamp_ms: u64,
    pub method: String,
    pub path: String,
    pub route_alias: String,
    pub model: String,
    pub provider: String,
    pub latency_ms: u64,
    /// HTTP status code (`>= 400` or `0` is counted as an error).
    pub status_code: u16,
}

impl TelemetryRequestRecord {
    /// Returns `true` when this request represents an error (`status_code == 0 || status_code >= 400`).
    #[inline]
    pub const fn is_error(&self) -> bool {
        self.status_code == 0 || self.status_code >= 400
    }
}

/// One 1-second rolling bucket sample produced by [`TelemetryRing::snapshot_at`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricBucketSample {
    pub bucket_epoch_s: u64,
    pub req_s: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub err_pct: f64,
    pub count: u64,
    pub errors: u64,
}

/// Aggregated throughput, latency percentiles, and error rate across a time window.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WindowAggregate {
    pub req_s: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub err_pct: f64,
    pub total_requests: u64,
    pub error_requests: u64,
}

/// Compact recent-request view suitable for live HUD/CLI telemetry tables.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentRequestView {
    pub timestamp_ms: u64,
    pub method: String,
    pub path: String,
    pub route_alias: String,
    pub model: String,
    pub latency_ms: u64,
    pub status: String,
}

/// Aggregated snapshot emitted by [`TelemetryRing`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub window_secs: u64,
    pub overall: WindowAggregate,
    pub buckets: Vec<MetricBucketSample>,
    pub route_buckets: BTreeMap<String, Vec<MetricBucketSample>>,
    pub provider_stats: BTreeMap<String, WindowAggregate>,
    pub recent: Vec<RecentRequestView>,
}

/// Bounded, thread-safe 64-second rolling telemetry ring computing `req/s`,
/// `p50_ms`, `p95_ms`, and `err%` across overall traffic, per-route aliases,
/// and per-provider 60-second windows.
#[derive(Debug)]
pub struct TelemetryRing {
    max_records: usize,
    recent_cap: usize,
    retention_ms: u64,
    window_secs: u64,
    provider_window_secs: u64,
    records: Mutex<VecDeque<TelemetryRequestRecord>>,
}

impl Default for TelemetryRing {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryRing {
    /// Creates a [`TelemetryRing`] with the standard 64 s bucket window, 60 s provider
    /// stats window, 5-minute retention, 5,000-record cap, and 200 recent rows.
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_MAX_RING_RECORDS,
            DEFAULT_RECENT_CAP,
            RECORD_RETENTION_SECS * 1_000,
            TELEMETRY_WINDOW_SECS,
            PROVIDER_STAT_WINDOW_SECS,
        )
    }

    /// Creates a [`TelemetryRing`] with explicit bounds (primarily for testing or constrained nodes).
    pub fn with_limits(
        max_records: usize,
        recent_cap: usize,
        retention_ms: u64,
        window_secs: u64,
        provider_window_secs: u64,
    ) -> Self {
        let cap = max_records.max(1);
        Self {
            max_records: cap,
            recent_cap: recent_cap.max(1),
            retention_ms: retention_ms.max(1_000),
            window_secs: window_secs.max(1),
            provider_window_secs: provider_window_secs.max(1),
            records: Mutex::new(VecDeque::with_capacity(cap.min(1024))),
        }
    }

    /// Pushes one request sample into the ring, evicting the oldest record if at capacity.
    pub fn record(&self, rec: TelemetryRequestRecord) {
        let mut guard = self.records.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= self.max_records {
            guard.pop_front();
        }
        guard.push_back(rec);
    }

    /// Number of retained records currently stored in the ring.
    pub fn len(&self) -> usize {
        self.records.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` when the ring holds zero records.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drops all retained records.
    pub fn clear(&self) {
        self.records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Computes a rolling snapshot anchored at the current wall-clock time.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.snapshot_at(now_unix_ms())
    }

    /// Computes a deterministic rolling snapshot anchored at `now_ms`.
    ///
    /// Evicts records strictly older than `retention_ms` and aggregates:
    /// - `overall` (`req/s`, `p50_ms`, `p95_ms`, `err%`) over the `window_secs` (64 s) window,
    /// - `buckets`: sorted 1-second buckets inside the 64 s window,
    /// - `route_buckets`: per-route 1-second buckets inside the 64 s window,
    /// - `provider_stats`: per-provider stats over the `provider_window_secs` (60 s) window,
    /// - `recent`: up to `recent_cap` most recent live records.
    pub fn snapshot_at(&self, now_ms: u64) -> TelemetrySnapshot {
        let retention_cutoff = now_ms.saturating_sub(self.retention_ms);
        let live: Vec<TelemetryRequestRecord> = {
            let mut guard = self.records.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|rec| rec.timestamp_ms > retention_cutoff);
            guard.iter().cloned().collect()
        };

        let metric_cutoff = now_ms.saturating_sub(self.window_secs.saturating_mul(1_000));
        let provider_cutoff =
            now_ms.saturating_sub(self.provider_window_secs.saturating_mul(1_000));

        let mut overall_all = BucketAcc::default();
        let mut overall_by_sec: BTreeMap<u64, BucketAcc> = BTreeMap::new();
        let mut per_route_by_sec: BTreeMap<String, BTreeMap<u64, BucketAcc>> = BTreeMap::new();
        let mut per_provider: BTreeMap<String, BucketAcc> = BTreeMap::new();
        let mut recent: Vec<RecentRequestView> =
            Vec::with_capacity(live.len().min(self.recent_cap));

        let recent_start = live.len().saturating_sub(self.recent_cap);
        for (idx, rec) in live.iter().enumerate() {
            if idx >= recent_start {
                recent.push(RecentRequestView {
                    timestamp_ms: rec.timestamp_ms,
                    method: rec.method.clone(),
                    path: rec.path.clone(),
                    route_alias: rec.route_alias.clone(),
                    model: rec.model.clone(),
                    latency_ms: rec.latency_ms,
                    status: if rec.is_error() {
                        "error".to_owned()
                    } else {
                        "ok".to_owned()
                    },
                });
            }
            if rec.timestamp_ms > metric_cutoff && rec.timestamp_ms <= now_ms {
                let sec = rec.timestamp_ms / 1_000;
                overall_all.add(rec.latency_ms, rec.is_error());
                overall_by_sec
                    .entry(sec)
                    .or_default()
                    .add(rec.latency_ms, rec.is_error());
                per_route_by_sec
                    .entry(rec.route_alias.clone())
                    .or_default()
                    .entry(sec)
                    .or_default()
                    .add(rec.latency_ms, rec.is_error());
            }
            if rec.timestamp_ms > provider_cutoff && rec.timestamp_ms <= now_ms {
                per_provider
                    .entry(rec.provider.clone())
                    .or_default()
                    .add(rec.latency_ms, rec.is_error());
            }
        }

        let overall = overall_all.into_window_aggregate(self.window_secs);
        let buckets = buckets_to_samples(overall_by_sec);
        let route_buckets = per_route_by_sec
            .into_iter()
            .map(|(alias, map)| (alias, buckets_to_samples(map)))
            .collect();
        let provider_stats = per_provider
            .into_iter()
            .map(|(provider, acc)| {
                (
                    provider,
                    acc.into_window_aggregate(self.provider_window_secs),
                )
            })
            .collect();

        TelemetrySnapshot {
            window_secs: self.window_secs,
            overall,
            buckets,
            route_buckets,
            provider_stats,
            recent,
        }
    }
}

#[derive(Default)]
struct BucketAcc {
    latencies_ms: Vec<u64>,
    errors: u64,
}

impl BucketAcc {
    fn add(&mut self, latency_ms: u64, is_error: bool) {
        self.latencies_ms.push(latency_ms);
        if is_error {
            self.errors = self.errors.saturating_add(1);
        }
    }

    fn err_pct(&self) -> f64 {
        if self.latencies_ms.is_empty() {
            0.0
        } else {
            (self.errors as f64) * 100.0 / (self.latencies_ms.len() as f64)
        }
    }

    fn p50_p95(&mut self) -> (f64, f64) {
        if self.latencies_ms.is_empty() {
            return (0.0, 0.0);
        }
        self.latencies_ms.sort_unstable();
        let n = self.latencies_ms.len();
        let p50_idx = (n * 50).div_ceil(100).saturating_sub(1);
        let p95_idx = (n * 95).div_ceil(100).saturating_sub(1);
        (
            self.latencies_ms[p50_idx] as f64,
            self.latencies_ms[p95_idx] as f64,
        )
    }

    fn into_window_aggregate(mut self, window_secs: u64) -> WindowAggregate {
        let total = self.latencies_ms.len() as u64;
        let err_pct = self.err_pct();
        let (p50_ms, p95_ms) = self.p50_p95();
        WindowAggregate {
            req_s: total as f64 / (window_secs.max(1) as f64),
            p50_ms,
            p95_ms,
            err_pct,
            total_requests: total,
            error_requests: self.errors,
        }
    }
}

fn buckets_to_samples(map: BTreeMap<u64, BucketAcc>) -> Vec<MetricBucketSample> {
    map.into_iter()
        .map(|(bucket_epoch_s, mut acc)| {
            let count = acc.latencies_ms.len() as u64;
            let err_pct = acc.err_pct();
            let (p50_ms, p95_ms) = acc.p50_p95();
            MetricBucketSample {
                bucket_epoch_s,
                req_s: count as f64,
                p50_ms,
                p95_ms,
                err_pct,
                count,
                errors: acc.errors,
            }
        })
        .collect()
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_ledger_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "skystrike_telemetry_ledger_{tag}_{}_{seq}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn fixed_time_for_day(day: u64, offset_secs: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(day * DAY_SECS + offset_secs)
    }

    fn sample_instance(byte: u8) -> InstanceId {
        InstanceId([byte; 16])
    }

    #[test]
    fn civil_date_matches_epoch_leap_years_and_2026() {
        assert_eq!(civil_date_from_unix_day(0), (1970, 1, 1));
        assert_eq!(format_utc_date(0), "1970-01-01");
        assert_eq!(civil_date_from_unix_day(11_016), (2000, 2, 29));
        assert_eq!(civil_date_from_unix_day(19_782), (2024, 2, 29));
        assert_eq!(civil_date_from_unix_day(20_809), (2026, 12, 22));
        assert_eq!(format_utc_date(20_816), "2026-12-29");
    }

    #[test]
    fn identifier_validation_allows_models_and_blocks_secrets() {
        assert!(is_valid_ledger_identifier("openai"));
        assert!(is_valid_ledger_identifier("google/gemini-4-neon"));
        assert!(is_valid_ledger_identifier("qwen3-vl:2b-instruct"));
        assert!(!is_valid_ledger_identifier(""));
        assert!(!is_valid_ledger_identifier("sk-proj-secret123"));
        assert!(!is_valid_ledger_identifier("ghp_1234567890"));
        assert!(!is_valid_ledger_identifier("sky1:ns:fam:hash:gen"));
        assert!(!is_valid_ledger_identifier("../escape"));
        assert!(!is_valid_ledger_identifier("https://user:pass@host"));

        assert_eq!(sanitize_ledger_identifier("sk-live-abc"), "redacted");
        assert_eq!(
            sanitize_ledger_identifier("google/gemini-4-neon"),
            "google/gemini-4-neon"
        );
    }

    #[test]
    fn honest_micro_usd_formatting_distinguishes_zero_unknown_and_mixed() {
        assert_eq!(format_micro_usd(0, false), "$0.000000");
        assert_eq!(format_micro_usd(0, true), "Unknown");
        assert_eq!(format_micro_usd(1_250, false), "$0.001250");
        assert_eq!(format_micro_usd(1_250, true), "$0.001250 + Unknown");
        assert_eq!(format_micro_usd(2_500_000, false), "$2.500000");
    }

    #[test]
    fn history_point_and_steps_enforce_bounds_and_monotonic_offsets() {
        assert!(HistoryPoint::new(0.0, 1.0).is_ok());
        assert!(HistoryPoint::new(0.5, 0.25).is_ok());
        assert!(HistoryPoint::new(-0.01, 0.5).is_err());
        assert!(HistoryPoint::new(0.5, 1.01).is_err());
        assert!(HistoryPoint::new(f64::NAN, 0.5).is_err());
        assert!(HistoryPoint::new(f64::INFINITY, 0.5).is_err());

        let step = |offset_ms: u64, descriptor: HistoryDescriptor| HistoryStep {
            version: HistoryVersion::V1,
            action: HistoryAction::Move,
            descriptor,
            display_ref: 0,
            offset_ms,
            disposition: HistoryDisposition::Verified,
            confirmed: true,
            dry_run: false,
        };
        let p = HistoryPoint::new(0.25, 0.75).unwrap();
        let valid = HistorySteps::try_from(vec![
            step(10, HistoryDescriptor::NonSpatial),
            step(25, HistoryDescriptor::Point(p)),
        ]);
        assert!(valid.is_ok());
        assert!(valid.unwrap().has_spatial());

        let out_of_order = HistorySteps::try_from(vec![
            step(50, HistoryDescriptor::Point(p)),
            step(49, HistoryDescriptor::Point(p)),
        ]);
        assert!(out_of_order.is_err());
    }

    #[test]
    fn jsonl_ledger_shards_by_utc_day_and_aggregates_honestly() {
        let dir = temp_ledger_dir("usage_shards");
        let ledger = JsonlLedger::new(dir.clone()).unwrap();

        let day1 = 20_815u64; // 2026-12-28
        let day2 = 20_816u64; // 2026-12-29

        ledger
            .record(TelemetryEvent::Usage(UsageRecord {
                timestamp_ms: day1 * DAY_MS + 1_000,
                role: "brain".into(),
                provider: "openai".into(),
                model: "gpt-5.4".into(),
                text_input_tokens: 400,
                image_input_tokens: 100,
                output_tokens: 50,
                micro_usd: Some(2_500),
                ..Default::default()
            }))
            .unwrap();
        ledger
            .record(TelemetryEvent::Usage(UsageRecord {
                timestamp_ms: day2 * DAY_MS + 2_000,
                role: "motor".into(),
                provider: "ollama".into(),
                model: "qwen3-vl:2b".into(),
                input_tokens: 300,
                output_tokens: 20,
                micro_usd: Some(0),
                ..Default::default()
            }))
            .unwrap();
        ledger
            .record(TelemetryEvent::Usage(UsageRecord {
                timestamp_ms: day2 * DAY_MS + 3_000,
                role: "verify".into(),
                provider: "custom-cloud".into(),
                model: "unpriced-v1".into(),
                input_tokens: 120,
                output_tokens: 10,
                micro_usd: None,
                ..Default::default()
            }))
            .unwrap();

        assert!(dir.join("usage-2026-12-28.jsonl").is_file());
        assert!(dir.join("usage-2026-12-29.jsonl").is_file());

        let now_day2 = fixed_time_for_day(day2, 60);
        let one_day = ledger.usage_summary_at(1, now_day2).unwrap();
        assert_eq!(one_day.records, 2);
        assert_eq!(one_day.known_micro_usd, 0);
        assert!(one_day.has_unknown_pricing);
        assert_eq!(one_day.formatted_cost(), "Unknown");

        let two_days = ledger.usage_summary_at(2, now_day2).unwrap();
        assert_eq!(two_days.records, 3);
        assert_eq!(two_days.input_tokens, 500 + 300 + 120);
        assert_eq!(two_days.known_micro_usd, 2_500);
        assert!(two_days.has_unknown_pricing);
        assert_eq!(two_days.formatted_cost(), "$0.002500 + Unknown");

        // Secret-bearing provider/model is rejected before touching disk.
        let secret_err = ledger.record_usage(UsageRecord {
            timestamp_ms: day2 * DAY_MS + 4_000,
            role: "brain".into(),
            provider: "sk-secret-token".into(),
            model: "gpt-5.4".into(),
            ..Default::default()
        });
        assert!(secret_err.is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn seek_end_tail_newline_isolation_preserves_subsequent_records_after_torn_write() {
        let dir = temp_ledger_dir("tail_isolation");
        let ledger = JsonlLedger::new(dir.clone()).unwrap();
        let day = 20_816u64;
        let ts = day * DAY_MS + 10_000;
        let shard = dir.join("usage-2026-12-29.jsonl");

        // Simulate an interrupted writer leaving a partial non-newline-terminated JSON line.
        fs::write(&shard, b"{\"timestamp_ms\":1798502410000,\"role\":\"bra").unwrap();

        // Next append must isolate the torn line with a leading '\n' via SeekFrom::End(-1).
        ledger
            .record_usage(UsageRecord {
                timestamp_ms: ts,
                role: "brain".into(),
                provider: "openai".into(),
                model: "gpt-5.4".into(),
                input_tokens: 99,
                output_tokens: 11,
                micro_usd: Some(420),
                ..Default::default()
            })
            .unwrap();

        let raw = fs::read_to_string(&shard).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(
            lines.len(),
            2,
            "torn prefix must stay on line 1 and new record on line 2"
        );
        assert_eq!(lines[0], "{\"timestamp_ms\":1798502410000,\"role\":\"bra");

        let rows = ledger
            .usage_records_at(1, fixed_time_for_day(day, 60))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].input_tokens, 99);
        assert_eq!(rows[0].micro_usd, Some(420));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_stamp_detects_appends_and_midnight_rollover_without_parsing() {
        let dir = temp_ledger_dir("history_stamp");
        let ledger = JsonlLedger::new(dir.clone()).unwrap();
        let day = 20_816u64;
        let now_day = fixed_time_for_day(day, 120);
        let next_day = fixed_time_for_day(day + 1, 5);

        let stamp_empty = ledger.history_stamp(2, now_day).unwrap();
        assert_eq!(stamp_empty.today_utc_day, day);
        assert!(stamp_empty.files.is_empty());

        // Midnight rollover invalidates the stamp even when no files exist yet.
        let stamp_next_midnight = ledger.history_stamp(2, next_day).unwrap();
        assert_ne!(stamp_empty, stamp_next_midnight);
        assert_eq!(stamp_next_midnight.today_utc_day, day + 1);

        // Recording a spatial history entry changes the stamp immediately.
        let sid = sample_instance(0xAB);
        let p = HistoryPoint::new(0.5, 0.5).unwrap();
        let steps = HistorySteps::try_from(vec![HistoryStep {
            version: HistoryVersion::V1,
            action: HistoryAction::Click,
            descriptor: HistoryDescriptor::Point(p),
            display_ref: 0,
            offset_ms: 15,
            disposition: HistoryDisposition::Verified,
            confirmed: true,
            dry_run: false,
        }])
        .unwrap();

        ledger
            .record(TelemetryEvent::History(HistoryRecord {
                timestamp_ms: day * DAY_MS + 5_000,
                session_id: sid,
                generation_id: 2,
                turn_id: 1,
                state: HistorySessionState::Ready,
                elapsed_ms: 42,
                steps: steps.clone(),
            }))
            .unwrap();

        let stamp_after = ledger.history_stamp(2, now_day).unwrap();
        assert_ne!(stamp_empty, stamp_after);
        assert_eq!(stamp_after.files.len(), 1);
        assert_eq!(stamp_after.files[0].name, "history-2026-12-29.jsonl");
        assert!(stamp_after.files[0].len > 0);

        // Verify zero-parse stability on repeated polls with no writes.
        let stamp_repeat = ledger.history_stamp(2, now_day).unwrap();
        assert_eq!(stamp_after, stamp_repeat);

        // Verify spatial query lookups.
        let found = ledger
            .find_history_steps_at(sid, None, now_day)
            .unwrap()
            .unwrap();
        assert_eq!(found, steps);
        let latest = ledger.latest_spatial_trace_at(2, now_day).unwrap();
        assert_eq!(latest, Some((sid, day * DAY_MS + 5_000)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_ring_computes_64s_req_s_p50_p95_err_pct_and_evicts_expired() {
        let ring = TelemetryRing::new();
        let now_ms = 1_798_502_500_000u64;

        // Record older than 5-minute retention (must be evicted).
        ring.record(TelemetryRequestRecord {
            timestamp_ms: now_ms - 301_000,
            method: "POST".into(),
            path: "/v1/responses".into(),
            route_alias: "brain".into(),
            model: "gpt-5.4".into(),
            provider: "openai".into(),
            latency_ms: 9_999,
            status_code: 500,
        });

        // Record inside retention (5m) but outside 64s metric window (appears in recent only).
        ring.record(TelemetryRequestRecord {
            timestamp_ms: now_ms - 100_000,
            method: "POST".into(),
            path: "/v1/responses".into(),
            route_alias: "brain".into(),
            model: "gpt-5.4".into(),
            provider: "openai".into(),
            latency_ms: 5_000,
            status_code: 200,
        });

        // 20 requests inside the 64s window with latencies 10, 20, ..., 200 ms (4 errors = 20%).
        for i in 1..=20u64 {
            let status = if i % 5 == 0 { 502 } else { 200 };
            let provider = if i <= 10 { "openai" } else { "anthropic" };
            let alias = if i <= 10 { "brain" } else { "verify" };
            ring.record(TelemetryRequestRecord {
                timestamp_ms: now_ms - (21 - i) * 1_000,
                method: "POST".into(),
                path: "/v1/responses".into(),
                route_alias: alias.into(),
                model: "test-model".into(),
                provider: provider.into(),
                latency_ms: i * 10,
                status_code: status,
            });
        }

        let snap = ring.snapshot_at(now_ms);
        assert_eq!(snap.window_secs, 64);
        assert_eq!(snap.overall.total_requests, 20);
        assert_eq!(snap.overall.error_requests, 4);
        assert!((snap.overall.req_s - (20.0 / 64.0)).abs() < 1e-9);
        // Nearest rank on [10..=200] (20 elements):
        // p50 -> rank = ceil(20*50/100) = 10 -> idx 9 -> 100 ms
        // p95 -> rank = ceil(20*95/100) = 19 -> idx 18 -> 190 ms
        assert_eq!(snap.overall.p50_ms, 100.0);
        assert_eq!(snap.overall.p95_ms, 190.0);
        assert!((snap.overall.err_pct - 20.0).abs() < 1e-9);

        // Recent includes the 100s-old record + 20 fresh records, excluding the 301s-old evicted row.
        assert_eq!(snap.recent.len(), 21);
        assert_eq!(ring.len(), 21);

        // Per-route and per-provider breakdowns are populated.
        assert_eq!(snap.buckets.len(), 20);
        assert_eq!(snap.route_buckets.get("brain").unwrap().len(), 10);
        assert_eq!(snap.route_buckets.get("verify").unwrap().len(), 10);
        let openai = snap.provider_stats.get("openai").unwrap();
        assert_eq!(openai.total_requests, 10);
        assert_eq!(openai.p50_ms, 50.0);
        assert_eq!(openai.p95_ms, 100.0);
        assert!((openai.err_pct - 20.0).abs() < 1e-9);
    }

    #[test]
    fn jsonl_ledger_rejects_relative_path() {
        let err = JsonlLedger::new(PathBuf::from("relative/telemetry")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn history_deserialization_skips_corrupt_unknown_fields_and_invalid_versions() {
        let dir = temp_ledger_dir("history_corrupt");
        let ledger = JsonlLedger::new(dir.clone()).unwrap();
        let day = 20_816u64;
        let ts = day * DAY_MS + 1_000;
        let shard = dir.join("history-2026-12-29.jsonl");
        let sid = sample_instance(0x11);

        // Write a valid record first, then inject corrupt lines (unknown PII field, version 2, out-of-bounds point).
        ledger
            .record_history(HistoryRecord {
                timestamp_ms: ts,
                session_id: sid,
                generation_id: 1,
                turn_id: 1,
                state: HistorySessionState::Ready,
                elapsed_ms: 10,
                steps: HistorySteps::default(),
            })
            .unwrap();

        let mut f = OpenOptions::new().append(true).open(&shard).unwrap();
        writeln!(
            f,
            "{{\"timestamp_ms\":{ts},\"session_id\":\"{sid}\",\"generation_id\":1,\"turn_id\":2,\"state\":\"ready\",\"elapsed_ms\":5,\"secret_prompt\":\"leak\"}}"
        )
        .unwrap();
        writeln!(
            f,
            "{{\"timestamp_ms\":{ts},\"session_id\":\"{sid}\",\"generation_id\":1,\"turn_id\":3,\"state\":\"ready\",\"elapsed_ms\":5,\"steps\":[{{\"version\":2,\"action\":\"move\",\"descriptor\":{{\"point\":[0.5,0.5]}},\"display_ref\":0,\"offset_ms\":1,\"disposition\":\"verified\",\"confirmed\":true,\"dry_run\":false}}]}}"
        )
        .unwrap();
        writeln!(
            f,
            "{{\"timestamp_ms\":{ts},\"session_id\":\"{sid}\",\"generation_id\":1,\"turn_id\":4,\"state\":\"ready\",\"elapsed_ms\":5,\"steps\":[{{\"version\":1,\"action\":\"move\",\"descriptor\":{{\"point\":[1.5,0.5]}},\"display_ref\":0,\"offset_ms\":1,\"disposition\":\"verified\",\"confirmed\":true,\"dry_run\":false}}]}}"
        )
        .unwrap();

        let rows = ledger
            .history_records_at(1, fixed_time_for_day(day, 60))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].turn_id, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn jsonl_ledger_rejects_windows_ntfs_directory_junctions() {
        let root = temp_ledger_dir("ntfs_junction");
        let real_dir = root.join("real");
        let junction_dir = root.join("junction");
        fs::create_dir_all(&real_dir).unwrap();

        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junction_dir.to_string_lossy(),
                &real_dir.to_string_lossy(),
            ])
            .status()
            .expect("spawn cmd mklink /J");
        assert!(status.success(), "mklink /J should create NTFS junction");

        // Creating a ledger rooted at a Windows NTFS junction OR nested beneath an NTFS junction
        // ancestor must fail closed with PermissionDenied without creating child directories.
        let new_err = JsonlLedger::new(junction_dir.clone()).unwrap_err();
        assert_eq!(new_err.kind(), io::ErrorKind::PermissionDenied);
        let nested_via_junction = junction_dir.join("nested").join("telemetry");
        let nested_err = JsonlLedger::new(nested_via_junction).unwrap_err();
        assert_eq!(nested_err.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            !real_dir.join("nested").exists(),
            "reject_symlink_ancestors must block create_dir_all before writing through a junction"
        );

        // Even if constructed earlier and swapped to a junction later, record_usage & record_history reject it.
        let ledger = JsonlLedger {
            base_dir: junction_dir.clone(),
            access: Arc::new(Mutex::new(())),
        };
        let err = ledger
            .record_usage(UsageRecord {
                timestamp_ms: 20_816u64 * DAY_MS + 1_000,
                role: "brain".into(),
                provider: "openai".into(),
                model: "gpt-5.4".into(),
                input_tokens: 100,
                output_tokens: 50,
                micro_usd: Some(1_000),
                ..UsageRecord::default()
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        let stamp_err = ledger.history_stamp(7, SystemTime::now()).unwrap_err();
        assert_eq!(stamp_err.kind(), io::ErrorKind::PermissionDenied);

        let _ = fs::remove_dir(&junction_dir);
        let _ = fs::remove_dir_all(&root);
    }
}
