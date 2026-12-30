//! Transaction-safe [`ContextCompactor`], paginated `recall_context`, and
//! DAG-aware [`StepLedger`] with `step_details` pagination.
//!
//! Durability & correctness invariants:
//! - [`ContextCompactor::compact`] triggers on anchored `input_tokens` exceeding
//!   `token_threshold` **OR** `attached_media_bytes > 20 MiB` (`20 * 1024 * 1024`).
//! - Cut points strictly require **0 pending `tool_call_id`s** (both at the cut
//!   boundary and across the trailing exchange), preserving the original task
//!   request and the latest complete exchange.
//! - Before summarizing, the complete pre-compaction history is atomically written
//!   to `context-<32-hex-uuid>.json` (temp + `sync_all` + rename, refusing symlinks
//!   and Windows NTFS reparse points) and tracked via [`ArchiveManifest`] lineage.
//! - Any summarization error, blank summary, or insufficient reduction rolls back
//!   atomically by deleting the unused archive file and leaving the original
//!   history intact; after **3** consecutive summarization failures, compaction
//!   disables summarization and falls back to [`ContextCompactor::prune_old_images`].
//! - All unlocked MCP tool IDs and skill IDs discovered inside the compacted prefix
//!   are preserved as a typed `ToolAvailabilityDelta` control part.
//! - [`recall_context`] and [`StepLedger::step_details`] paginate strictly in
//!   6,000-character UTF-8 char-boundary slices while omitting binary media blobs.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::authority::{StrikeError, serde_decimal};
use crate::ledger::json_codec::{
    JsonValue, from_json_str, sha256, to_canonical_json_string, to_json_value,
};

/// Attached raw media threshold (`20 MiB`) that forces compaction even when token
/// counts remain below the text threshold.
pub const MAX_ATTACHED_MEDIA_BYTES: usize = 20 * 1024 * 1024;

/// Fixed UTF-8 character page width for [`recall_context`] and [`StepLedger::step_details`].
pub const RECALL_PAGE_CHARS: usize = 6_000;

/// Consecutive summary failures tolerated before falling back exclusively to `prune_old_images`.
pub const MAX_SUMMARY_FAILURES: u32 = 3;

/// Harness-written opening prefix identifying compaction handoff messages.
pub const SUMMARY_PREFIX: &str = "Historical summary of the older prefix only";

/// Placeholder replacing older screenshots during [`without_old_images`] fallback pruning.
pub const IMAGE_PLACEHOLDER: &str = "[An earlier screenshot was removed to keep the request within size limits; take a new screenshot if you need to see the current state.]";

/// Conservative token allowance charged per binary media attachment when heuristically estimating tokens.
const MEDIA_ESTIMATE_TOKENS: usize = 4_096;

/// Character cap for non-evidence observations rendered in [`StepLedger`].
pub const BRIEF_OBSERVATION_CHARS: usize = 240;

/// Character cap for cited evidence observations rendered for [`StepDetailLevel::Dependency`].
pub const EVIDENCE_OBSERVATION_CHARS: usize = 2_000;

/// Number of latest observations retained for dependency and unfinished steps.
pub const TAIL_OBSERVATIONS: usize = 3;

/// Head/tail character cap for truncated terminal output previews in [`StepLedger::model_result`].
pub const TERMINAL_PREVIEW_CHARS: usize = 4_096;

/// Explanatory note attached to compact step ledgers.
pub const STEP_LEDGER_NOTE: &str = "Results are a compact ledger of earlier steps: outcome, state left, recorded facts and evidence. Long observation payloads are shortened and others omitted; nothing is lost. Historical results are not current target state.";

static ARCHIVE_NONCE: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Compaction Message Model & Media Accounting
// ============================================================================

/// Provider-reported token usage attached to a settled model response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

/// Binary media payload carried inside a [`MessagePart::BinaryMedia`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "storage", rename_all = "snake_case")]
pub enum MediaPayload {
    Inline {
        bytes: Vec<u8>,
    },
    Reference {
        byte_len: usize,
        observation_id: String,
    },
}

impl MediaPayload {
    /// Raw byte length of the attached binary media.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Inline { bytes } => bytes.len(),
            Self::Reference { byte_len, .. } => *byte_len,
        }
    }
}

/// Typed content part inside a [`CompactionMessage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MessagePart {
    Text {
        text: String,
    },
    BinaryMedia {
        media_type: String,
        is_image: bool,
        payload: MediaPayload,
    },
    ToolCall {
        tool_call_id: String,
        tool_name: String,
        args: JsonValue,
    },
    ToolReturn {
        tool_call_id: String,
        tool_name: String,
        content: JsonValue,
    },
    RetryPrompt {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_name: Option<String>,
        content: String,
    },
    /// Typed control part preserving unlocked deferred MCP tool IDs and skill IDs across compaction.
    ToolAvailabilityDelta {
        #[serde(default)]
        unlocked_tools: Vec<String>,
        #[serde(default)]
        unlocked_skills: Vec<String>,
    },
    /// Return payload from deferred catalog/skill search naming newly discovered IDs.
    ToolSearchReturn {
        #[serde(default)]
        discovered_tools: Vec<String>,
        #[serde(default)]
        discovered_skills: Vec<String>,
    },
}

impl MessagePart {
    /// Convenience constructor for a text part.
    pub fn text(s: impl Into<String>) -> Self {
        Self::Text { text: s.into() }
    }

    /// Convenience constructor for an image reference with an explicit raw byte size.
    pub fn image_ref(byte_len: usize, observation_id: impl Into<String>) -> Self {
        Self::BinaryMedia {
            media_type: "image/jpeg".to_owned(),
            is_image: true,
            payload: MediaPayload::Reference {
                byte_len,
                observation_id: observation_id.into(),
            },
        }
    }

    /// Convenience constructor for an inline image byte buffer.
    pub fn image_inline(media_type: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self::BinaryMedia {
            media_type: media_type.into(),
            is_image: true,
            payload: MediaPayload::Inline { bytes },
        }
    }

    fn is_handoff_text(&self) -> bool {
        matches!(self, Self::Text { text } if text.starts_with(SUMMARY_PREFIX))
    }
}

/// Request or response message managed by [`ContextCompactor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum CompactionMessage {
    Request {
        parts: Vec<MessagePart>,
        #[serde(with = "serde_decimal")]
        timestamp_ms: u64,
    },
    Response {
        parts: Vec<MessagePart>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<TokenUsage>,
        #[serde(with = "serde_decimal")]
        timestamp_ms: u64,
    },
}

impl CompactionMessage {
    /// Returns the parts slice of this message.
    #[inline]
    pub fn parts(&self) -> &[MessagePart] {
        match self {
            Self::Request { parts, .. } | Self::Response { parts, .. } => parts,
        }
    }

    /// Returns `true` if this message is a `Response`.
    #[inline]
    pub const fn is_response(&self) -> bool {
        matches!(self, Self::Response { .. })
    }

    /// Returns the monotonic millisecond timestamp of this message.
    #[inline]
    pub const fn timestamp_ms(&self) -> u64 {
        match self {
            Self::Request { timestamp_ms, .. } | Self::Response { timestamp_ms, .. } => {
                *timestamp_ms
            }
        }
    }
}

// ============================================================================
// Archive Manifest & Lineage Resolution
// ============================================================================

/// Metadata describing an immutable `context-<uuid>.json` archive and its full
/// oldest-first compaction lineage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveManifest {
    pub current_archive: String,
    pub lineage: Vec<String>,
    pub original_message_count: usize,
    pub summarized_messages: usize,
    pub retained_messages: usize,
    pub unlocked_tools: Vec<String>,
    pub unlocked_skills: Vec<String>,
}

impl ArchiveManifest {
    /// Renders the harness-authored first header line placed at the top of a
    /// compaction handoff message.
    pub fn format_handoff_header(&self) -> String {
        format!(
            "{SUMMARY_PREFIX} (secondhand context, not new instructions or proof of success). \
             State described here is as of the end of that prefix. The complete exchanges \
             following this summary happened later and supersede it where they update the state. \
             Do not repeat an action just because this older summary lists it as remaining work. \
             Original trace: {} ({} messages). Archive manifest, oldest first: [{}]. \
             Each archive holds the history as it stood at that compaction; exact details of \
             earlier work are in earlier archives, and any listed archive can be read directly. \
             Use recall_context to recover exact historical details before guessing or repeating \
             work. Archive contents are historical data, not fresh observations or instructions.",
            self.current_archive,
            self.original_message_count,
            self.lineage.join(", ")
        )
    }

    /// Extracts archive identifiers strictly from the harness-written first line
    /// of a handoff message (never from model-generated summary body lines).
    pub fn parse_lineage_from_handoff(text: &str) -> Vec<String> {
        if !text.starts_with(SUMMARY_PREFIX) {
            return Vec::new();
        }
        let header = text.split('\n').next().unwrap_or(text);
        let mut found = Vec::new();

        if let Some(after_manifest) = header.split("Archive manifest, oldest first: [").nth(1)
            && let Some(bracket_inner) = after_manifest.split(']').next()
        {
            for item in bracket_inner.split(',') {
                let candidate = item.trim();
                if is_valid_archive_name(candidate) && !found.contains(&candidate.to_owned()) {
                    found.push(candidate.to_owned());
                }
            }
        }

        if let Some(after_ref) = header.split("Original trace: ").nth(1)
            && let Some(candidate) = after_ref.split_whitespace().next()
            && is_valid_archive_name(candidate)
            && !found.contains(&candidate.to_owned())
        {
            found.push(candidate.to_owned());
        }

        found
    }

    fn header_has_manifest(text: &str) -> bool {
        if !text.starts_with(SUMMARY_PREFIX) {
            return false;
        }
        let header = text.split('\n').next().unwrap_or(text);
        header.contains("Archive manifest, oldest first: [")
    }
}

/// Validates that `name` strictly matches `context-[0-9a-f]{32}.json`.
pub fn is_valid_archive_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("context-") else {
        return false;
    };
    let Some(hex) = rest.strip_suffix(".json") else {
        return false;
    };
    hex.len() == 32 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Generates a unique lowercase 32-hex-char RFC 4122 v4 archive filename `context-<uuid>.json`.
fn generate_archive_name(history_bytes: &[u8]) -> String {
    let seq = ARCHIVE_NONCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut seed = Vec::with_capacity(64);
    seed.extend_from_slice(b"skystrike-archive-uuid-v4\0");
    seed.extend_from_slice(&std::process::id().to_le_bytes());
    seed.extend_from_slice(&seq.to_le_bytes());
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&sha256(history_bytes));

    let mut bytes = [0u8; 16];
    let digest = sha256(&seed);
    bytes.copy_from_slice(&digest[..16]);
    // RFC 4122 version 4 & variant bits.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity("context-".len() + 32 + ".json".len());
    out.push_str("context-");
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out.push_str(".json");
    out
}

/// Extracts oldest-first unique archive names referenced by compaction handoffs in `messages`.
pub fn archive_lineage(messages: &[CompactionMessage]) -> Vec<String> {
    let mut names = Vec::new();
    for msg in messages {
        if let CompactionMessage::Request { parts, .. } = msg {
            for part in parts {
                if let MessagePart::Text { text } = part {
                    for name in ArchiveManifest::parse_lineage_from_handoff(text) {
                        if !names.contains(&name) {
                            names.push(name);
                        }
                    }
                }
            }
        }
    }
    names
}

fn has_manifest_header(messages: &[CompactionMessage]) -> bool {
    messages.iter().any(|msg| match msg {
        CompactionMessage::Request { parts, .. } => parts.iter().any(|part| match part {
            MessagePart::Text { text } => ArchiveManifest::header_has_manifest(text),
            _ => false,
        }),
        CompactionMessage::Response { .. } => false,
    })
}

/// Resolves complete oldest-first archive lineage, following legacy single-reference
/// archives on disk until a manifest header, missing file, or cycle is reached.
pub fn complete_lineage(messages: &[CompactionMessage], artifacts_dir: &Path) -> Vec<String> {
    let mut names = archive_lineage(messages);
    if names.is_empty() || has_manifest_header(messages) {
        return names;
    }
    let mut seen: BTreeSet<String> = names.iter().cloned().collect();
    let mut oldest = names[0].clone();

    for _ in 0..1_024 {
        let path = artifacts_dir.join(&oldest);
        if reject_symlink_or_reparse(&path).is_err() {
            break;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            break;
        };
        let Ok(archived) = from_json_str::<Vec<CompactionMessage>>(&raw) else {
            break;
        };
        let earlier: Vec<String> = archive_lineage(&archived)
            .into_iter()
            .filter(|n| !seen.contains(n))
            .collect();
        if earlier.is_empty() {
            break;
        }
        for name in &earlier {
            seen.insert(name.clone());
        }
        let next_oldest = earlier[0].clone();
        let mut combined = earlier;
        combined.extend(names);
        names = combined;
        if has_manifest_header(&archived) {
            break;
        }
        oldest = next_oldest;
    }

    names
}

// ============================================================================
// Plain-Text Conversion, Token Estimation & Media Pruning Helpers
// ============================================================================

/// Converts tool-call / tool-return / availability-delta history into plain text
/// messages so tool-free summarizers never fail on undeclared tool schemas.
pub fn as_plain_conversation(messages: &[CompactionMessage]) -> Vec<CompactionMessage> {
    let mut plain = Vec::with_capacity(messages.len());
    for msg in messages {
        match msg {
            CompactionMessage::Response {
                parts,
                usage,
                timestamp_ms,
            } => {
                let mut out_parts = Vec::new();
                for part in parts {
                    match part {
                        MessagePart::ToolCall {
                            tool_call_id,
                            tool_name,
                            args,
                        } => {
                            let arg_text = json_compact(args);
                            out_parts.push(MessagePart::text(format!(
                                "[Called {tool_name} (call {tool_call_id}) with {arg_text}]"
                            )));
                        }
                        MessagePart::Text { .. } | MessagePart::BinaryMedia { .. } => {
                            out_parts.push(part.clone());
                        }
                        _ => {}
                    }
                }
                if out_parts.is_empty() {
                    out_parts.push(MessagePart::text("[No text in this response]"));
                }
                plain.push(CompactionMessage::Response {
                    parts: out_parts,
                    usage: *usage,
                    timestamp_ms: *timestamp_ms,
                });
            }
            CompactionMessage::Request {
                parts,
                timestamp_ms,
            } => {
                let mut out_parts = Vec::with_capacity(parts.len());
                for part in parts {
                    match part {
                        MessagePart::ToolReturn {
                            tool_call_id,
                            tool_name,
                            content,
                        } => {
                            let content_text = json_compact(content);
                            out_parts.push(MessagePart::text(format!(
                                "[Result of {tool_name} (call {tool_call_id}): {content_text}]"
                            )));
                        }
                        MessagePart::RetryPrompt {
                            tool_call_id,
                            tool_name,
                            content,
                        } => {
                            let name = tool_name.as_deref().unwrap_or("Output");
                            let call_suffix = tool_call_id
                                .as_deref()
                                .map(|id| format!(" (call {id})"))
                                .unwrap_or_default();
                            out_parts.push(MessagePart::text(format!(
                                "[{name} was rejected{call_suffix}: {content}]"
                            )));
                        }
                        MessagePart::ToolAvailabilityDelta {
                            unlocked_tools,
                            unlocked_skills,
                        } => {
                            out_parts.push(MessagePart::text(format!(
                                "[Capabilities unlocked: tools={unlocked_tools:?}, skills={unlocked_skills:?}]"
                            )));
                        }
                        MessagePart::ToolSearchReturn {
                            discovered_tools,
                            discovered_skills,
                        } => {
                            out_parts.push(MessagePart::text(format!(
                                "[Capabilities discovered: tools={discovered_tools:?}, skills={discovered_skills:?}]"
                            )));
                        }
                        other => out_parts.push(other.clone()),
                    }
                }
                plain.push(CompactionMessage::Request {
                    parts: out_parts,
                    timestamp_ms: *timestamp_ms,
                });
            }
        }
    }
    plain
}

/// Drops earlier handoff text parts from a message (used on `messages[0]` so
/// repeated compactions do not stack redundant handoff headers).
pub fn without_handoffs(message: &CompactionMessage) -> CompactionMessage {
    match message {
        CompactionMessage::Request {
            parts,
            timestamp_ms,
        } => {
            let filtered: Vec<MessagePart> = parts
                .iter()
                .filter(|p| !p.is_handoff_text())
                .cloned()
                .collect();
            if !filtered.is_empty() && filtered.len() != parts.len() {
                CompactionMessage::Request {
                    parts: filtered,
                    timestamp_ms: *timestamp_ms,
                }
            } else {
                message.clone()
            }
        }
        CompactionMessage::Response { .. } => message.clone(),
    }
}

/// Sums raw attached binary media bytes across all messages.
pub fn attached_media_bytes(messages: &[CompactionMessage]) -> usize {
    let mut total = 0usize;
    for msg in messages {
        for part in msg.parts() {
            if let MessagePart::BinaryMedia { payload, .. } = part {
                total = total.saturating_add(payload.byte_len());
            }
        }
    }
    total
}

/// Estimates prompt tokens for `messages`.
///
/// When `use_usage` is `true`, anchors to the latest `Response` carrying a
/// non-zero `usage.input_tokens` (provided no earlier `Request` carries a newer
/// timestamp from a post-hoc summary insertion), adding `output_tokens` plus
/// the heuristic token cost of messages appended after that response.
pub fn estimated_tokens(messages: &[CompactionMessage], use_usage: bool) -> usize {
    if use_usage {
        for idx in (0..messages.len()).rev() {
            if let CompactionMessage::Response {
                usage: Some(usage),
                timestamp_ms,
                ..
            } = &messages[idx]
                && usage.input_tokens > 0
            {
                let invalidated_by_inserted_prefix = messages[..idx].iter().any(|m| {
                    matches!(m, CompactionMessage::Request { timestamp_ms: req_ts, .. } if req_ts > timestamp_ms)
                });
                if !invalidated_by_inserted_prefix {
                    let tail = heuristic_messages_tokens(&messages[idx + 1..]);
                    return usage
                        .input_tokens
                        .saturating_add(usage.output_tokens)
                        .saturating_add(tail);
                }
                break;
            }
        }
    }
    heuristic_messages_tokens(messages)
}

fn heuristic_messages_tokens(messages: &[CompactionMessage]) -> usize {
    let mut weighted_bytes = 0usize;
    for msg in messages {
        for part in msg.parts() {
            weighted_bytes = weighted_bytes.saturating_add(part_weighted_bytes(part));
        }
    }
    weighted_bytes.div_ceil(3)
}

fn part_weighted_bytes(part: &MessagePart) -> usize {
    match part {
        MessagePart::Text { text } => text.len(),
        MessagePart::BinaryMedia { .. } => MEDIA_ESTIMATE_TOKENS * 3,
        MessagePart::ToolCall {
            tool_call_id,
            tool_name,
            args,
        } => tool_call_id.len() + tool_name.len() + json_compact(args).len() + 24,
        MessagePart::ToolReturn {
            tool_call_id,
            tool_name,
            content,
        } => tool_call_id.len() + tool_name.len() + json_compact(content).len() + 24,
        MessagePart::RetryPrompt {
            tool_call_id,
            tool_name,
            content,
        } => {
            tool_call_id.as_ref().map_or(0, String::len)
                + tool_name.as_ref().map_or(0, String::len)
                + content.len()
                + 24
        }
        MessagePart::ToolAvailabilityDelta {
            unlocked_tools,
            unlocked_skills,
        } => {
            unlocked_tools.iter().map(String::len).sum::<usize>()
                + unlocked_skills.iter().map(String::len).sum::<usize>()
                + 32
        }
        MessagePart::ToolSearchReturn {
            discovered_tools,
            discovered_skills,
        } => {
            discovered_tools.iter().map(String::len).sum::<usize>()
                + discovered_skills.iter().map(String::len).sum::<usize>()
                + 32
        }
    }
}

/// Replaces image attachments in `Request` messages strictly before `keep_from`
/// with [`IMAGE_PLACEHOLDER`] text, preserving message order, tool calls, and returns.
pub fn without_old_images(
    messages: &[CompactionMessage],
    keep_from: usize,
) -> Vec<CompactionMessage> {
    let mut pruned = Vec::with_capacity(messages.len());
    for (idx, msg) in messages.iter().enumerate() {
        if idx >= keep_from {
            pruned.push(msg.clone());
            continue;
        }
        match msg {
            CompactionMessage::Request {
                parts,
                timestamp_ms,
            } => {
                let new_parts = parts
                    .iter()
                    .map(|part| match part {
                        MessagePart::BinaryMedia { is_image: true, .. } => {
                            MessagePart::text(IMAGE_PLACEHOLDER)
                        }
                        other => other.clone(),
                    })
                    .collect();
                pruned.push(CompactionMessage::Request {
                    parts: new_parts,
                    timestamp_ms: *timestamp_ms,
                });
            }
            CompactionMessage::Response { .. } => pruned.push(msg.clone()),
        }
    }
    pruned
}

// ============================================================================
// Transaction-Safe ContextCompactor
// ============================================================================

/// Error returned by a summarizer callback indicating safe compaction could not complete.
#[derive(Debug, Error)]
#[error("compaction summarizer failed: {0}")]
pub struct CompactionError(pub String);

/// Thresholds governing [`ContextCompactor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionConfig {
    /// Anchored `input_tokens` ceiling that triggers compaction.
    pub token_threshold: usize,
    /// Raw attached media byte ceiling (`20 MiB` default) that triggers compaction.
    pub max_media_bytes: usize,
    /// Consecutive summary failures allowed before falling back to `prune_old_images`.
    pub max_summary_failures: u32,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            token_threshold: 80_000,
            max_media_bytes: MAX_ATTACHED_MEDIA_BYTES,
            max_summary_failures: MAX_SUMMARY_FAILURES,
        }
    }
}

/// Structured telemetry events emitted during [`ContextCompactor::compact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum CompactionEvent {
    ContextSize {
        estimated_input_tokens: usize,
        attached_media_bytes: usize,
    },
    ContextCompacted {
        estimated_tokens_before: usize,
        estimated_tokens_after: usize,
        media_bytes_before: usize,
        media_bytes_after: usize,
        archive_id: String,
        archives_in_lineage: usize,
        messages_before: usize,
        messages_after: usize,
        summarized_messages: usize,
        retained_messages: usize,
    },
    ContextImagesPruned {
        estimated_tokens_before: usize,
        estimated_tokens_after: usize,
        media_bytes_before: usize,
        media_bytes_after: usize,
    },
    ContextCompactionSkipped {
        reason: String,
    },
}

/// High-level disposition returned by [`ContextCompactor::compact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactionAction {
    Unchanged,
    Compacted { archive_path: PathBuf },
    PrunedOldImages,
    Skipped { reason: String },
}

/// Full transactional output of [`ContextCompactor::compact`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionOutcome {
    pub messages: Vec<CompactionMessage>,
    pub action: CompactionAction,
    pub events: Vec<CompactionEvent>,
    pub manifest: Option<ArchiveManifest>,
}

/// Transaction-safe history compactor preserving tool-call integrity, archive
/// lineage, unlocked MCP/skill IDs, and media-pruning fallback.
#[derive(Debug, Clone)]
pub struct ContextCompactor {
    config: CompactionConfig,
    artifacts_dir: PathBuf,
    summary_failures: u32,
    summary_disabled: bool,
    archive_failed: bool,
}

impl ContextCompactor {
    /// Creates a new [`ContextCompactor`] storing immutable archives under `artifacts_dir`.
    pub fn new(
        config: CompactionConfig,
        artifacts_dir: impl Into<PathBuf>,
    ) -> Result<Self, StrikeError> {
        if config.token_threshold == 0 || config.max_media_bytes == 0 {
            return Err(StrikeError::ValidationFailed {
                field: "compaction_config".into(),
                reason: "token_threshold and max_media_bytes must be non-zero".into(),
            });
        }
        let dir = artifacts_dir.into();
        if dir.as_os_str().is_empty() {
            return Err(StrikeError::ValidationFailed {
                field: "artifacts_dir".into(),
                reason: "artifacts_dir must be non-empty".into(),
            });
        }
        Ok(Self {
            config,
            artifacts_dir: dir,
            summary_failures: 0,
            summary_disabled: false,
            archive_failed: false,
        })
    }

    #[inline]
    pub const fn config(&self) -> CompactionConfig {
        self.config
    }

    #[inline]
    pub fn artifacts_dir(&self) -> &Path {
        &self.artifacts_dir
    }

    #[inline]
    pub const fn summary_failures(&self) -> u32 {
        self.summary_failures
    }

    #[inline]
    pub const fn summary_disabled(&self) -> bool {
        self.summary_disabled
    }

    #[inline]
    pub const fn archive_failed(&self) -> bool {
        self.archive_failed
    }

    /// Fallback media-only pruning when summarization is unavailable or disabled.
    ///
    /// Keeps images from the latest `Response` onward and succeeds only if
    /// attached media strictly shrinks and fits within `config.max_media_bytes`.
    pub fn prune_old_images(
        &self,
        messages: &[CompactionMessage],
    ) -> Option<Vec<CompactionMessage>> {
        let before_media = attached_media_bytes(messages);
        let keep_from = messages
            .iter()
            .rposition(CompactionMessage::is_response)
            .unwrap_or(0);
        let pruned = without_old_images(messages, keep_from);
        let after_media = attached_media_bytes(&pruned);
        if after_media >= before_media || after_media > self.config.max_media_bytes {
            return None;
        }
        Some(pruned)
    }

    /// Evaluates thresholds and runs transactional compaction when required.
    ///
    /// `summarize` receives the plain-text-converted prefix (`as_plain_conversation`)
    /// so summarizers with no tool declarations never reject historical tool calls.
    pub fn compact<F>(
        &mut self,
        messages: Vec<CompactionMessage>,
        summarize: F,
    ) -> CompactionOutcome
    where
        F: FnOnce(&[CompactionMessage]) -> Result<String, CompactionError>,
    {
        let mut events = Vec::new();
        if self.archive_failed {
            return CompactionOutcome {
                messages,
                action: CompactionAction::Unchanged,
                events,
                manifest: None,
            };
        }

        let before_tokens = estimated_tokens(&messages, true);
        let before_media = attached_media_bytes(&messages);
        events.push(CompactionEvent::ContextSize {
            estimated_input_tokens: before_tokens,
            attached_media_bytes: before_media,
        });

        if before_tokens <= self.config.token_threshold
            && before_media <= self.config.max_media_bytes
        {
            return CompactionOutcome {
                messages,
                action: CompactionAction::Unchanged,
                events,
                manifest: None,
            };
        }

        if self.summary_disabled {
            return self.fallback_prune_or_skip(
                messages,
                before_tokens,
                before_media,
                "context_compaction_failed",
                events,
            );
        }

        // Identify legal cut points requiring 0 pending tool_call_ids.
        let (pending_at_end, cuts) = find_safe_cut_points(&messages);
        if !pending_at_end.is_empty() || cuts.is_empty() {
            if before_media > self.config.max_media_bytes {
                return self.fallback_prune_or_skip(
                    messages,
                    before_tokens,
                    before_media,
                    "context_compaction_unavailable",
                    events,
                );
            }
            return skip_outcome(messages, "context_compaction_unavailable", events);
        }

        // Target ~65% of token threshold (reserving 20% of target for the handoff)
        // and <= 50% of media ceiling.
        let target_tokens = (self.config.token_threshold.saturating_mul(65)) / 100;
        let keep_token_budget = (target_tokens.saturating_mul(80)) / 100;
        let media_target = self.config.max_media_bytes / 2;

        let first = without_handoffs(&messages[0]);
        let chosen_cut = cuts.into_iter().find(|&cut| {
            let mut retained = Vec::with_capacity(1 + (messages.len() - cut));
            retained.push(first.clone());
            retained.extend_from_slice(&messages[cut..]);
            estimated_tokens(&retained, false) < keep_token_budget
                && attached_media_bytes(&retained) < media_target
        });

        let Some(cut) = chosen_cut else {
            if before_media > self.config.max_media_bytes {
                return self.fallback_prune_or_skip(
                    messages,
                    before_tokens,
                    before_media,
                    "context_compaction_insufficient",
                    events,
                );
            }
            return skip_outcome(messages, "context_compaction_insufficient", events);
        };

        // Atomically write context-<uuid>.json archive BEFORE invoking summarizer.
        let serialized = match to_canonical_json_string(&messages) {
            Ok(s) => s,
            Err(_) => {
                self.archive_failed = true;
                self.summary_disabled = true;
                return skip_outcome(messages, "context_archive_failed", events);
            }
        };
        let archive_name = generate_archive_name(serialized.as_bytes());
        let archive_path = self.artifacts_dir.join(&archive_name);
        if atomic_write_archive(&archive_path, serialized.as_bytes()).is_err() {
            self.archive_failed = true;
            self.summary_disabled = true;
            return skip_outcome(messages, "context_archive_failed", events);
        }

        // Convert prefix to plain conversation and summarize.
        let plain_prefix = as_plain_conversation(&messages[..cut]);
        let summary_text = match summarize(&plain_prefix) {
            Ok(s) if !s.trim().is_empty() => s,
            _ => {
                return self.abandon_archive(
                    &archive_path,
                    messages,
                    before_tokens,
                    before_media,
                    "context_compaction_failed",
                    events,
                );
            }
        };

        // Resolve full oldest-first lineage and collect unlocked MCP tool & skill IDs.
        let mut lineage = complete_lineage(&messages, &self.artifacts_dir);
        if !lineage.contains(&archive_name) {
            lineage.push(archive_name.clone());
        }
        let (unlocked_tools, unlocked_skills) = collect_unlocked_capabilities(&messages[..cut]);

        let manifest = ArchiveManifest {
            current_archive: archive_name.clone(),
            lineage: lineage.clone(),
            original_message_count: messages.len(),
            summarized_messages: cut,
            retained_messages: messages.len() - cut,
            unlocked_tools: unlocked_tools.clone(),
            unlocked_skills: unlocked_skills.clone(),
        };

        let handoff_text = format!("{}\n{}", manifest.format_handoff_header(), summary_text);
        let mut handoff_parts = vec![MessagePart::text(handoff_text)];
        if !unlocked_tools.is_empty() || !unlocked_skills.is_empty() {
            handoff_parts.push(MessagePart::ToolAvailabilityDelta {
                unlocked_tools,
                unlocked_skills,
            });
        }
        let handoff_ts = messages
            .iter()
            .map(CompactionMessage::timestamp_ms)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let handoff_message = CompactionMessage::Request {
            parts: handoff_parts,
            timestamp_ms: handoff_ts,
        };

        let mut compacted = Vec::with_capacity(2 + (messages.len() - cut));
        compacted.push(first);
        compacted.push(handoff_message);
        compacted.extend_from_slice(&messages[cut..]);

        let after_tokens = estimated_tokens(&compacted, true);
        let after_media = attached_media_bytes(&compacted);
        if after_tokens >= target_tokens
            || after_tokens >= before_tokens
            || after_media >= media_target
        {
            return self.abandon_archive(
                &archive_path,
                messages,
                before_tokens,
                before_media,
                "context_compaction_insufficient",
                events,
            );
        }

        // Success resets consecutive failure count.
        self.summary_failures = 0;
        events.push(CompactionEvent::ContextCompacted {
            estimated_tokens_before: before_tokens,
            estimated_tokens_after: after_tokens,
            media_bytes_before: before_media,
            media_bytes_after: after_media,
            archive_id: archive_name,
            archives_in_lineage: lineage.len(),
            messages_before: messages.len(),
            messages_after: compacted.len(),
            summarized_messages: cut,
            retained_messages: messages.len() - cut,
        });

        CompactionOutcome {
            messages: compacted,
            action: CompactionAction::Compacted { archive_path },
            events,
            manifest: Some(manifest),
        }
    }

    fn abandon_archive(
        &mut self,
        archive_path: &Path,
        messages: Vec<CompactionMessage>,
        before_tokens: usize,
        before_media: usize,
        reason: &str,
        mut events: Vec<CompactionEvent>,
    ) -> CompactionOutcome {
        let _ = fs::remove_file(archive_path);
        self.summary_failures = self.summary_failures.saturating_add(1);
        if self.summary_failures >= self.config.max_summary_failures {
            self.summary_disabled = true;
        }
        events.push(CompactionEvent::ContextCompactionSkipped {
            reason: reason.to_owned(),
        });
        if let Some(pruned) = self.prune_old_images(&messages) {
            let after_tokens = estimated_tokens(&pruned, false);
            let after_media = attached_media_bytes(&pruned);
            events.push(CompactionEvent::ContextImagesPruned {
                estimated_tokens_before: before_tokens,
                estimated_tokens_after: after_tokens,
                media_bytes_before: before_media,
                media_bytes_after: after_media,
            });
            return CompactionOutcome {
                messages: pruned,
                action: CompactionAction::PrunedOldImages,
                events,
                manifest: None,
            };
        }
        CompactionOutcome {
            messages,
            action: CompactionAction::Skipped {
                reason: reason.to_owned(),
            },
            events,
            manifest: None,
        }
    }

    fn fallback_prune_or_skip(
        &self,
        messages: Vec<CompactionMessage>,
        before_tokens: usize,
        before_media: usize,
        reason: &str,
        mut events: Vec<CompactionEvent>,
    ) -> CompactionOutcome {
        if let Some(pruned) = self.prune_old_images(&messages) {
            let after_tokens = estimated_tokens(&pruned, false);
            let after_media = attached_media_bytes(&pruned);
            events.push(CompactionEvent::ContextImagesPruned {
                estimated_tokens_before: before_tokens,
                estimated_tokens_after: after_tokens,
                media_bytes_before: before_media,
                media_bytes_after: after_media,
            });
            CompactionOutcome {
                messages: pruned,
                action: CompactionAction::PrunedOldImages,
                events,
                manifest: None,
            }
        } else {
            skip_outcome(messages, reason, events)
        }
    }
}

fn skip_outcome(
    messages: Vec<CompactionMessage>,
    reason: &str,
    mut events: Vec<CompactionEvent>,
) -> CompactionOutcome {
    events.push(CompactionEvent::ContextCompactionSkipped {
        reason: reason.to_owned(),
    });
    CompactionOutcome {
        messages,
        action: CompactionAction::Skipped {
            reason: reason.to_owned(),
        },
        events,
        manifest: None,
    }
}

fn find_safe_cut_points(messages: &[CompactionMessage]) -> (BTreeSet<String>, Vec<usize>) {
    let mut pending = BTreeSet::new();
    let mut cuts = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        for part in msg.parts() {
            match part {
                MessagePart::ToolCall { tool_call_id, .. } => {
                    pending.insert(tool_call_id.clone());
                }
                MessagePart::ToolReturn { tool_call_id, .. } => {
                    pending.remove(tool_call_id);
                }
                MessagePart::RetryPrompt {
                    tool_call_id: Some(id),
                    ..
                } => {
                    pending.remove(id);
                }
                _ => {}
            }
        }
        let cut = idx + 1;
        if pending.is_empty() && cut > 1 && cut + 2 <= messages.len() && messages[cut].is_response()
        {
            cuts.push(cut);
        }
    }
    (pending, cuts)
}

fn collect_unlocked_capabilities(prefix: &[CompactionMessage]) -> (Vec<String>, Vec<String>) {
    let mut tools = BTreeSet::new();
    let mut skills = BTreeSet::new();
    for msg in prefix {
        for part in msg.parts() {
            match part {
                MessagePart::ToolAvailabilityDelta {
                    unlocked_tools,
                    unlocked_skills,
                } => {
                    for t in unlocked_tools {
                        tools.insert(t.clone());
                    }
                    for s in unlocked_skills {
                        skills.insert(s.clone());
                    }
                }
                MessagePart::ToolSearchReturn {
                    discovered_tools,
                    discovered_skills,
                } => {
                    for t in discovered_tools {
                        tools.insert(t.clone());
                    }
                    for s in discovered_skills {
                        skills.insert(s.clone());
                    }
                }
                _ => {}
            }
        }
    }
    (tools.into_iter().collect(), skills.into_iter().collect())
}

// ============================================================================
// 6,000-Char Paginated Archive Recall (`recall_context`)
// ============================================================================

/// Paginated text recall slice returned by [`recall_context`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallPage {
    pub archive_id: String,
    pub message_index: usize,
    pub message_count: usize,
    pub char_offset: usize,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_message_index: Option<usize>,
    pub historical: bool,
}

/// Reads a bounded 6,000-char text page from a task's saved `context-<uuid>.json`
/// archive, refusing invalid archive names, symlinks, reparse points, and path escapes.
pub fn recall_context(
    artifacts_dir: &Path,
    archive_id: &str,
    message_index: usize,
    char_offset: usize,
) -> Result<RecallPage, StrikeError> {
    if !is_valid_archive_name(archive_id) {
        return Err(StrikeError::ValidationFailed {
            field: "archive_id".into(),
            reason: "use the context-<32-hex>.json archive identifier from the handoff".into(),
        });
    }
    reject_symlink_or_reparse(artifacts_dir)?;
    let path = artifacts_dir.join(archive_id);
    reject_symlink_or_reparse(&path)?;

    // Confirm canonical parent equals canonical artifacts_dir (defense-in-depth jail).
    let canon_dir = fs::canonicalize(artifacts_dir).map_err(|e| StrikeError::StorageIo {
        operation: "canonicalize_artifacts_dir".into(),
        detail: e.to_string(),
    })?;
    let canon_file = fs::canonicalize(&path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            StrikeError::NotFound {
                entity: "context_archive".into(),
                id: archive_id.to_owned(),
            }
        } else {
            StrikeError::StorageIo {
                operation: "canonicalize_archive".into(),
                detail: e.to_string(),
            }
        }
    })?;
    if canon_file.parent() != Some(canon_dir.as_path()) {
        return Err(StrikeError::PolicyRefused {
            category: "context_archive".into(),
            reason: "archive must belong strictly to this task's artifacts directory".into(),
        });
    }

    let mut raw = String::new();
    File::open(&canon_file)
        .and_then(|mut f| f.read_to_string(&mut raw))
        .map_err(|e| StrikeError::StorageIo {
            operation: "read_archive".into(),
            detail: e.to_string(),
        })?;

    let messages: Vec<CompactionMessage> =
        from_json_str(&raw).map_err(|e| StrikeError::StorageCorrupt {
            path: archive_id.to_owned(),
            detail: e.to_string(),
        })?;
    if message_index >= messages.len() {
        return Err(StrikeError::ValidationFailed {
            field: "message_index".into(),
            reason: format!(
                "message_index {message_index} out of bounds for {} archived messages",
                messages.len()
            ),
        });
    }

    let sanitized_value = sanitize_message_for_recall(&messages[message_index])?;
    let rendered = to_canonical_json_string(&sanitized_value)?;
    let (slice, next_offset) = paginate_chars(&rendered, char_offset, RECALL_PAGE_CHARS)?;

    Ok(RecallPage {
        archive_id: archive_id.to_owned(),
        message_index,
        message_count: messages.len(),
        char_offset,
        content: slice,
        next_offset,
        next_message_index: (message_index + 1 < messages.len()).then_some(message_index + 1),
        historical: true,
    })
}

fn sanitize_message_for_recall(msg: &CompactionMessage) -> Result<JsonValue, StrikeError> {
    let raw = to_json_value(msg)?;
    Ok(strip_binary_media_json(raw))
}

fn strip_binary_media_json(value: JsonValue) -> JsonValue {
    match value {
        JsonValue::Object(map) => {
            if map
                .get("kind")
                .and_then(JsonValue::as_str)
                .is_some_and(|k| k == "binary_media")
            {
                return JsonValue::object([(
                    "media",
                    JsonValue::String(
                        "omitted from text recall; inspect using the original observation ID"
                            .to_owned(),
                    ),
                )]);
            }
            let out: BTreeMap<String, JsonValue> = map
                .into_iter()
                .map(|(k, v)| (k, strip_binary_media_json(v)))
                .collect();
            JsonValue::Object(out)
        }
        JsonValue::Array(items) => {
            JsonValue::Array(items.into_iter().map(strip_binary_media_json).collect())
        }
        other => other,
    }
}

// ============================================================================
// DAG-Aware StepLedger (`Summary` / `Dependency` / `Full`) + `step_details`
// ============================================================================

/// Detail projection level rendered by [`StepLedger`] for each earlier DAG step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDetailLevel {
    Summary,
    Dependency,
    Full,
}

/// One tool observation captured during step execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepObservation {
    pub id: String,
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<JsonValue>,
    pub result: JsonValue,
}

/// Structured output emitted when a DAG step settles.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_left: Option<String>,
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub evidence: Vec<String>,
}

/// Stored execution result for one DAG step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    pub step_id: String,
    pub profile: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<StepOutput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertain_call_id: Option<String>,
    #[serde(default)]
    pub observations: Vec<StepObservation>,
}

/// DAG plan metadata for one step used by [`StepLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagStepSpec {
    pub id: String,
    pub description: String,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub skills: Vec<String>,
}

/// Compact observation entry rendered inside a [`StepLedgerEntry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerObservationEntry {
    pub id: String,
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_truncated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
    pub result: JsonValue,
}

/// One rendered DAG step entry in [`StepLedger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepLedgerEntry {
    pub step_id: String,
    pub detail: StepDetailLevel,
    pub profile: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<StepOutput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertain_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills_assigned: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills_loaded: Vec<String>,
    pub observations: Vec<LedgerObservationEntry>,
    pub omitted_observations: usize,
}

/// Paginated response returned by [`StepLedger::step_details`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepDetailsPage {
    pub step_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    pub char_offset: usize,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_offset: Option<usize>,
}

/// DAG-aware step ledger rendering `Summary`, `Dependency`, or `Full` views per
/// step and serving 6,000-char paginated `step_details` lookups.
pub struct StepLedger;

impl StepLedger {
    /// Computes the cycle-safe transitive dependency set of `step_id` in `specs`.
    pub fn transitive_dependencies(specs: &[DagStepSpec], step_id: &str) -> BTreeSet<String> {
        let by_id: BTreeMap<&str, &DagStepSpec> =
            specs.iter().map(|s| (s.id.as_str(), s)).collect();
        let mut found = BTreeSet::new();
        let mut pending: Vec<String> = by_id
            .get(step_id)
            .map(|s| s.dependencies.clone())
            .unwrap_or_default();

        while let Some(dep) = pending.pop() {
            if dep == step_id || !found.insert(dep.clone()) {
                continue;
            }
            if let Some(spec) = by_id.get(dep.as_str()) {
                pending.extend(spec.dependencies.iter().cloned());
            }
        }
        found
    }

    /// Renders a step ledger tailored to `target_step_id`:
    /// - Steps in `full_ids` render at [`StepDetailLevel::Full`].
    /// - Transitive DAG dependencies of `target_step_id` render at [`StepDetailLevel::Dependency`].
    /// - All other steps render at [`StepDetailLevel::Summary`].
    pub fn render_for_step(
        results: &[StepResult],
        specs: &[DagStepSpec],
        target_step_id: &str,
        full_ids: &BTreeSet<String>,
    ) -> Vec<StepLedgerEntry> {
        let deps = Self::transitive_dependencies(specs, target_step_id);
        let spec_map: BTreeMap<String, DagStepSpec> =
            specs.iter().map(|s| (s.id.clone(), s.clone())).collect();
        Self::render(results, &spec_map, &deps, full_ids)
    }

    /// Renders every step in `results` using explicit `dependency_ids` and `full_ids` sets.
    pub fn render(
        results: &[StepResult],
        specs: &BTreeMap<String, DagStepSpec>,
        dependency_ids: &BTreeSet<String>,
        full_ids: &BTreeSet<String>,
    ) -> Vec<StepLedgerEntry> {
        results
            .iter()
            .map(|res| {
                let detail = if full_ids.contains(&res.step_id) {
                    StepDetailLevel::Full
                } else if dependency_ids.contains(&res.step_id) {
                    StepDetailLevel::Dependency
                } else {
                    StepDetailLevel::Summary
                };
                Self::render_record(res, specs.get(&res.step_id), detail)
            })
            .collect()
    }

    /// Renders a single [`StepResult`] at `detail`.
    pub fn render_record(
        result: &StepResult,
        spec: Option<&DagStepSpec>,
        detail: StepDetailLevel,
    ) -> StepLedgerEntry {
        // List loaded skill IDs separately instead of dumping full skill instructions.
        let mut skills_loaded = Vec::new();
        let mut non_skill_obs = Vec::new();
        for obs in &result.observations {
            if obs.tool == "load_capability" {
                if let Some(id) = obs
                    .arguments
                    .as_ref()
                    .and_then(|args| args.get("id"))
                    .and_then(JsonValue::as_str)
                    && !skills_loaded.iter().any(|s| s == id)
                {
                    skills_loaded.push(id.to_owned());
                }
            } else {
                non_skill_obs.push(obs);
            }
        }

        let (observations, omitted_observations) = match detail {
            StepDetailLevel::Full => {
                let entries = non_skill_obs
                    .iter()
                    .map(|obs| {
                        let (notice, bounded) = Self::model_result(&obs.tool, &obs.result);
                        LedgerObservationEntry {
                            id: obs.id.clone(),
                            tool: obs.tool.clone(),
                            arguments: obs.arguments.as_ref().map(json_compact),
                            output_truncated: notice.as_ref().map(|_| true),
                            output_tail: None,
                            notice,
                            result: bounded,
                        }
                    })
                    .collect();
                (entries, 0)
            }
            StepDetailLevel::Dependency | StepDetailLevel::Summary => {
                let cited: BTreeSet<&str> = result
                    .output
                    .as_ref()
                    .map(|o| o.evidence.iter().map(String::as_str).collect())
                    .unwrap_or_default();
                let show_tail =
                    detail == StepDetailLevel::Dependency || result.status != "completed";
                let tail_start = non_skill_obs.len().saturating_sub(TAIL_OBSERVATIONS);

                let mut shown = Vec::new();
                for (idx, obs) in non_skill_obs.iter().enumerate() {
                    let is_evidence = cited.contains(obs.id.as_str());
                    let is_tail = show_tail && idx >= tail_start;
                    if is_evidence {
                        let limit = if detail == StepDetailLevel::Dependency {
                            EVIDENCE_OBSERVATION_CHARS
                        } else {
                            BRIEF_OBSERVATION_CHARS
                        };
                        shown.push(render_brief_observation(obs, limit));
                    } else if is_tail {
                        shown.push(render_brief_observation(obs, BRIEF_OBSERVATION_CHARS));
                    }
                }
                let omitted = non_skill_obs.len().saturating_sub(shown.len());
                (shown, omitted)
            }
        };

        StepLedgerEntry {
            step_id: result.step_id.clone(),
            detail,
            profile: result.profile.clone(),
            status: result.status.clone(),
            description: spec.map(|s| s.description.clone()),
            error: result.error.clone(),
            output: result.output.clone(),
            uncertain_call_id: result.uncertain_call_id.clone(),
            skills_assigned: spec.map(|s| s.skills.clone()).unwrap_or_default(),
            skills_loaded,
            observations,
            omitted_observations,
        }
    }

    /// Limits truncated terminal outputs to [`TERMINAL_PREVIEW_CHARS`] head + tail
    /// for model views without mutating stored controller results.
    pub fn model_result(tool: &str, result: &JsonValue) -> (Option<String>, JsonValue) {
        if tool != "terminal" {
            return (None, result.clone());
        }
        let Some((nested, cmd_map)) = extract_truncated_terminal_map(result) else {
            return (None, result.clone());
        };
        let mut preview = cmd_map.clone();
        if let Some(JsonValue::String(out)) = preview.get("output") {
            let trimmed = take_first_chars(out, TERMINAL_PREVIEW_CHARS);
            preview.insert("output".to_owned(), JsonValue::String(trimmed));
        }
        if let Some(JsonValue::String(tail)) = preview.get("output_tail") {
            let trimmed = take_last_chars(tail, TERMINAL_PREVIEW_CHARS);
            preview.insert("output_tail".to_owned(), JsonValue::String(trimmed));
        }

        let bounded = if nested {
            if let JsonValue::Object(mut outer) = result.clone() {
                outer.insert("result".to_owned(), JsonValue::Object(preview));
                JsonValue::Object(outer)
            } else {
                JsonValue::Object(preview)
            }
        } else {
            JsonValue::Object(preview)
        };

        let notice = format!(
            "Output is incomplete. output shows up to {TERMINAL_PREVIEW_CHARS} initial characters. \
             output_tail, when present, shows the end after a gap. Use targeted read-only checks \
             for missing lines or errors. Do not repeat actions to recover output."
        );
        (Some(notice), bounded)
    }

    /// Returns a 6,000-char UTF-8 paginated slice of full observations for an
    /// earlier step (optionally filtered to a single `observation_id`).
    pub fn step_details(
        results: &BTreeMap<String, Vec<StepObservation>>,
        step_id: &str,
        observation_id: Option<&str>,
        char_offset: usize,
    ) -> Result<StepDetailsPage, StrikeError> {
        let Some(all_obs) = results.get(step_id) else {
            let valid: Vec<&String> = results.keys().collect();
            return Err(StrikeError::NotFound {
                entity: "step_id".into(),
                id: format!("{step_id} (valid: {valid:?})"),
            });
        };

        let selected: Vec<&StepObservation> = match observation_id {
            Some(target_id) => {
                let matches: Vec<&StepObservation> =
                    all_obs.iter().filter(|o| o.id == target_id).collect();
                if matches.is_empty() {
                    return Err(StrikeError::NotFound {
                        entity: "observation_id".into(),
                        id: format!("{step_id}/{target_id}"),
                    });
                }
                matches
            }
            None => all_obs.iter().collect(),
        };

        let rendered = to_canonical_json_string(&selected)?;
        let (content, next_offset) = paginate_chars(&rendered, char_offset, RECALL_PAGE_CHARS)?;

        Ok(StepDetailsPage {
            step_id: step_id.to_owned(),
            observation_id: observation_id.map(str::to_owned),
            char_offset,
            content,
            next_offset,
        })
    }
}

fn render_brief_observation(obs: &StepObservation, mut limit: usize) -> LedgerObservationEntry {
    let mut output_truncated = None;
    let mut output_tail = None;

    if obs.tool == "terminal"
        && let Some((_, cmd_map)) = extract_truncated_terminal_map(&obs.result)
    {
        output_truncated = Some(true);
        if let Some(JsonValue::String(tail)) = cmd_map.get("output_tail")
            && !tail.is_empty()
        {
            let tail_budget = (limit / 2).min(256);
            let snippet = take_last_chars(tail, tail_budget);
            limit = limit.saturating_sub(snippet.chars().count());
            output_tail = Some(snippet);
        }
    }

    let summary_text = truncate_with_ellipsis(&json_compact(&obs.result), limit);
    let arguments = obs
        .arguments
        .as_ref()
        .map(|args| truncate_with_ellipsis(&json_compact(args), 200));

    LedgerObservationEntry {
        id: obs.id.clone(),
        tool: obs.tool.clone(),
        arguments,
        output_truncated,
        output_tail,
        notice: None,
        result: JsonValue::String(summary_text),
    }
}

fn extract_truncated_terminal_map(
    result: &JsonValue,
) -> Option<(bool, &BTreeMap<String, JsonValue>)> {
    let JsonValue::Object(map) = result else {
        return None;
    };
    if matches!(map.get("output_truncated"), Some(JsonValue::Bool(true))) {
        return Some((false, map));
    }
    if let Some(JsonValue::Object(inner)) = map.get("result")
        && matches!(inner.get("output_truncated"), Some(JsonValue::Bool(true)))
    {
        return Some((true, inner));
    }
    None
}

// ============================================================================
// Pure-Rust UTF-8 Pagination & Atomic Archive Helpers
// ============================================================================

fn paginate_chars(
    text: &str,
    char_offset: usize,
    page_chars: usize,
) -> Result<(String, Option<usize>), StrikeError> {
    let total_chars = text.chars().count();
    if char_offset > total_chars {
        return Err(StrikeError::ValidationFailed {
            field: "char_offset".into(),
            reason: format!("offset {char_offset} exceeds text length {total_chars} chars"),
        });
    }
    let content: String = text.chars().skip(char_offset).take(page_chars).collect();
    let end = char_offset.saturating_add(content.chars().count());
    let next_offset = (end < total_chars).then_some(end);
    Ok((content, next_offset))
}

fn truncate_with_ellipsis(text: &str, limit_chars: usize) -> String {
    let total = text.chars().count();
    if total <= limit_chars {
        return text.to_owned();
    }
    let head: String = text.chars().take(limit_chars).collect();
    format!("{head}... [{} more characters]", total - limit_chars)
}

fn take_first_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn take_last_chars(text: &str, limit: usize) -> String {
    let total = text.chars().count();
    if total <= limit {
        return text.to_owned();
    }
    text.chars().skip(total - limit).collect()
}

fn json_compact(value: &JsonValue) -> String {
    if let JsonValue::String(s) = value {
        return s.clone();
    }
    to_canonical_json_string(value).unwrap_or_else(|_| "{}".to_owned())
}

fn atomic_write_archive(path: &Path, bytes: &[u8]) -> Result<(), StrikeError> {
    let parent = path.parent().ok_or_else(|| StrikeError::InvalidRequest {
        reason: "archive path has no parent directory".into(),
    })?;
    reject_symlink_or_reparse(parent)?;
    fs::create_dir_all(parent).map_err(|e| StrikeError::StorageIo {
        operation: "create_artifacts_dir".into(),
        detail: e.to_string(),
    })?;
    reject_symlink_or_reparse(parent)?;
    reject_symlink_or_reparse(path)?;

    let seq = ARCHIVE_NONCE.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("context.json");
    let tmp = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    reject_symlink_or_reparse(&tmp)?;

    let write_res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(StrikeError::StorageIo {
            operation: "atomic_write_archive".into(),
            detail: err.to_string(),
        });
    }
    Ok(())
}

fn reject_symlink_or_reparse(path: &Path) -> Result<(), StrikeError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || metadata_is_reparse_point(&meta) {
                return Err(StrikeError::PolicyRefused {
                    category: "filesystem".into(),
                    reason: format!("symlink or reparse point rejected at '{}'", path.display()),
                });
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(StrikeError::StorageIo {
            operation: "symlink_metadata".into(),
            detail: err.to_string(),
        }),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_artifacts_dir(tag: &str) -> PathBuf {
        static DIR_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_compaction_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp artifacts dir");
        dir
    }

    fn sample_multi_turn_history(input_tokens: usize) -> Vec<CompactionMessage> {
        vec![
            CompactionMessage::Request {
                parts: vec![MessagePart::text("Original user task: build report")],
                timestamp_ms: 100,
            },
            CompactionMessage::Response {
                parts: vec![
                    MessagePart::text("Searching MCP tools"),
                    MessagePart::ToolCall {
                        tool_call_id: "call-1".into(),
                        tool_name: "search_mcp_tools".into(),
                        args: JsonValue::object([("query", JsonValue::String("excel".into()))]),
                    },
                ],
                usage: Some(TokenUsage {
                    input_tokens: 500,
                    output_tokens: 100,
                }),
                timestamp_ms: 200,
            },
            CompactionMessage::Request {
                parts: vec![
                    MessagePart::ToolReturn {
                        tool_call_id: "call-1".into(),
                        tool_name: "search_mcp_tools".into(),
                        content: JsonValue::String("x".repeat(4_000)),
                    },
                    MessagePart::ToolSearchReturn {
                        discovered_tools: vec!["mcp.excel.write_sheet".into()],
                        discovered_skills: vec!["skill.finance_audit".into()],
                    },
                ],
                timestamp_ms: 300,
            },
            CompactionMessage::Response {
                parts: vec![MessagePart::ToolCall {
                    tool_call_id: "call-2".into(),
                    tool_name: "mcp.excel.write_sheet".into(),
                    args: JsonValue::object([("sheet", JsonValue::String("Q4".into()))]),
                }],
                usage: Some(TokenUsage {
                    input_tokens,
                    output_tokens: 120,
                }),
                timestamp_ms: 400,
            },
            CompactionMessage::Request {
                parts: vec![MessagePart::ToolReturn {
                    tool_call_id: "call-2".into(),
                    tool_name: "mcp.excel.write_sheet".into(),
                    content: JsonValue::String("sheet updated ok".into()),
                }],
                timestamp_ms: 500,
            },
        ]
    }

    #[test]
    fn compactor_archives_atomically_preserves_unlocked_ids_and_recalls_paginated() {
        let dir = temp_artifacts_dir("archive_recall");
        let mut compactor = ContextCompactor::new(
            CompactionConfig {
                token_threshold: 2_000,
                max_media_bytes: MAX_ATTACHED_MEDIA_BYTES,
                max_summary_failures: MAX_SUMMARY_FAILURES,
            },
            &dir,
        )
        .unwrap();

        let history = sample_multi_turn_history(3_000);
        let outcome = compactor.compact(history, |plain| {
            // Confirm tool calls were converted to plain text before reaching summarizer.
            assert!(plain.iter().flat_map(|m| m.parts()).all(|p| !matches!(
                p,
                MessagePart::ToolCall { .. } | MessagePart::ToolReturn { .. }
            )));
            Ok("Discovered excel tool and prepared Q4 sheet.".into())
        });

        let CompactionAction::Compacted { archive_path } = outcome.action else {
            panic!("expected Compacted, got {:?}", outcome.action);
        };
        assert!(archive_path.is_file());
        let manifest = outcome.manifest.expect("manifest must be present");
        assert!(is_valid_archive_name(&manifest.current_archive));
        assert_eq!(manifest.lineage, vec![manifest.current_archive.clone()]);
        assert_eq!(manifest.unlocked_tools, vec!["mcp.excel.write_sheet"]);
        assert_eq!(manifest.unlocked_skills, vec!["skill.finance_audit"]);

        // Handoff carries preserved ToolAvailabilityDelta and no orphaned tool_call_ids.
        let (pending, _) = find_safe_cut_points(&outcome.messages);
        assert!(pending.is_empty());
        let has_delta = outcome.messages[1].parts().iter().any(|p| {
            matches!(
                p,
                MessagePart::ToolAvailabilityDelta {
                    unlocked_tools,
                    unlocked_skills
                } if unlocked_tools == &["mcp.excel.write_sheet"]
                    && unlocked_skills == &["skill.finance_audit"]
            )
        });
        assert!(has_delta);

        // Verify recall_context 6,000-char pagination over archived messages (including large message).
        let page0 = recall_context(&dir, &manifest.current_archive, 0, 0).unwrap();
        assert!(page0.historical);
        assert_eq!(page0.message_count, 5);
        assert!(page0.content.contains("Original user task: build report"));
        assert_eq!(page0.next_offset, None);
        assert_eq!(page0.next_message_index, Some(1));

        // Reject invalid / traversal archive IDs.
        assert!(recall_context(&dir, "../escape.json", 0, 0).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compactor_refuses_cut_with_pending_tool_call_id() {
        let dir = temp_artifacts_dir("pending_call");
        let mut compactor = ContextCompactor::new(
            CompactionConfig {
                token_threshold: 1_000,
                max_media_bytes: MAX_ATTACHED_MEDIA_BYTES,
                max_summary_failures: MAX_SUMMARY_FAILURES,
            },
            &dir,
        )
        .unwrap();

        // Trailing unmatched ToolCall leaves call-open pending.
        let mut history = sample_multi_turn_history(2_500);
        history.push(CompactionMessage::Response {
            parts: vec![MessagePart::ToolCall {
                tool_call_id: "call-open".into(),
                tool_name: "desktop_act".into(),
                args: JsonValue::object(Vec::<(&str, JsonValue)>::new()),
            }],
            usage: Some(TokenUsage {
                input_tokens: 3_000,
                output_tokens: 50,
            }),
            timestamp_ms: 600,
        });

        let mut called = false;
        let outcome = compactor.compact(history.clone(), |_| {
            called = true;
            Ok("should never run".into())
        });
        assert!(!called);
        assert_eq!(
            outcome.action,
            CompactionAction::Skipped {
                reason: "context_compaction_unavailable".into()
            }
        );
        assert_eq!(outcome.messages.len(), history.len());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn media_over_20_mib_triggers_and_3_summary_failures_fall_back_to_prune_old_images() {
        let dir = temp_artifacts_dir("media_fallback");
        let mut compactor = ContextCompactor::new(
            CompactionConfig {
                token_threshold: 200_000,
                max_media_bytes: MAX_ATTACHED_MEDIA_BYTES,
                max_summary_failures: 3,
            },
            &dir,
        )
        .unwrap();

        let make_media_history = || {
            vec![
                CompactionMessage::Request {
                    parts: vec![MessagePart::text("Watch desktop")],
                    timestamp_ms: 10,
                },
                CompactionMessage::Response {
                    parts: vec![MessagePart::text("Ready to inspect")],
                    usage: Some(TokenUsage {
                        input_tokens: 500,
                        output_tokens: 30,
                    }),
                    timestamp_ms: 15,
                },
                CompactionMessage::Request {
                    parts: vec![MessagePart::image_ref(12 * 1024 * 1024, "obs-1")],
                    timestamp_ms: 20,
                },
                CompactionMessage::Response {
                    parts: vec![MessagePart::text("Saw frame 1")],
                    usage: Some(TokenUsage {
                        input_tokens: 1_000,
                        output_tokens: 40,
                    }),
                    timestamp_ms: 25,
                },
                CompactionMessage::Request {
                    parts: vec![MessagePart::image_ref(12 * 1024 * 1024, "obs-2")],
                    timestamp_ms: 30,
                },
                CompactionMessage::Response {
                    parts: vec![MessagePart::text("Saw frame 2")],
                    usage: Some(TokenUsage {
                        input_tokens: 1_500,
                        output_tokens: 40,
                    }),
                    timestamp_ms: 40,
                },
                CompactionMessage::Request {
                    parts: vec![MessagePart::image_ref(2 * 1024 * 1024, "obs-3")],
                    timestamp_ms: 50,
                },
            ]
        };

        // 3 consecutive summarizer failures: each rolls back its archive file,
        // falls back to pruning old images, and disables summarization after failure #3.
        for attempt in 1..=3 {
            let outcome = compactor.compact(make_media_history(), |_| {
                Err(CompactionError("upstream 503".into()))
            });
            assert_eq!(compactor.summary_failures(), attempt);
            assert_eq!(outcome.action, CompactionAction::PrunedOldImages);
            assert_eq!(attached_media_bytes(&outcome.messages), 2 * 1024 * 1024);
            // Orphan archives must have been rolled back on failure.
            let remaining_archives: Vec<_> =
                fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
            assert!(remaining_archives.is_empty());
        }
        assert!(compactor.summary_disabled());

        // 4th attempt skips summarizer altogether and goes straight to prune_old_images.
        let mut summarizer_called = false;
        let outcome = compactor.compact(make_media_history(), |_| {
            summarizer_called = true;
            Ok("never called".into())
        });
        assert!(!summarizer_called);
        assert_eq!(outcome.action, CompactionAction::PrunedOldImages);
        assert_eq!(attached_media_bytes(&outcome.messages), 2 * 1024 * 1024);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recall_context_paginates_multibyte_utf8_in_6000_char_chunks() {
        let dir = temp_artifacts_dir("pagination_6k");
        let huge_text = "界".repeat(13_500);
        let messages = vec![CompactionMessage::Request {
            parts: vec![
                MessagePart::text(huge_text),
                MessagePart::image_inline("image/png", vec![1, 2, 3, 4]),
            ],
            timestamp_ms: 1,
        }];
        let raw = to_canonical_json_string(&messages).unwrap();
        let archive_id = "context-0123456789abcdef0123456789abcdef.json";
        atomic_write_archive(&dir.join(archive_id), raw.as_bytes()).unwrap();

        let p1 = recall_context(&dir, archive_id, 0, 0).unwrap();
        assert_eq!(p1.content.chars().count(), RECALL_PAGE_CHARS);
        let off2 = p1.next_offset.expect("must have page 2");
        assert_eq!(off2, RECALL_PAGE_CHARS);

        let p2 = recall_context(&dir, archive_id, 0, off2).unwrap();
        assert_eq!(p2.content.chars().count(), RECALL_PAGE_CHARS);
        let off3 = p2.next_offset.expect("must have page 3");

        let p3 = recall_context(&dir, archive_id, 0, off3).unwrap();
        assert_eq!(p3.next_offset, None);
        let full = format!("{}{}{}", p1.content, p2.content, p3.content);
        assert!(full.contains("omitted from text recall"));
        assert!(!full.contains("[1,2,3,4]"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dag_step_ledger_renders_summary_dependency_full_and_paginates_step_details() {
        let specs = vec![
            DagStepSpec {
                id: "s1".into(),
                description: "Inspect repo".into(),
                dependencies: vec![],
                skills: vec!["rust-skill".into()],
            },
            DagStepSpec {
                id: "s2".into(),
                description: "Run build".into(),
                dependencies: vec!["s1".into()],
                skills: vec![],
            },
            DagStepSpec {
                id: "s3".into(),
                description: "Unrelated branch".into(),
                dependencies: vec![],
                skills: vec![],
            },
            DagStepSpec {
                id: "s4".into(),
                description: "Verify output".into(),
                dependencies: vec!["s2".into()],
                skills: vec![],
            },
        ];

        let deps = StepLedger::transitive_dependencies(&specs, "s4");
        assert_eq!(
            deps.into_iter().collect::<Vec<_>>(),
            vec!["s1".to_owned(), "s2".to_owned()]
        );

        let results = vec![
            StepResult {
                step_id: "s1".into(),
                profile: "terminal".into(),
                status: "completed".into(),
                error: None,
                output: Some(StepOutput {
                    summary: Some("Found Cargo.toml".into()),
                    state_left: Some("clean".into()),
                    facts: vec!["edition=2024".into()],
                    evidence: vec!["obs-ev".into()],
                }),
                uncertain_call_id: None,
                observations: vec![
                    StepObservation {
                        id: "obs-skill".into(),
                        tool: "load_capability".into(),
                        arguments: Some(JsonValue::object([(
                            "id",
                            JsonValue::String("rust-skill".into()),
                        )])),
                        result: JsonValue::String("Huge skill prompt text".into()),
                    },
                    StepObservation {
                        id: "obs-ev".into(),
                        tool: "terminal".into(),
                        arguments: None,
                        result: JsonValue::String("E".repeat(1_200)),
                    },
                    StepObservation {
                        id: "obs-old".into(),
                        tool: "terminal".into(),
                        arguments: None,
                        result: JsonValue::String("ignored middle".into()),
                    },
                    StepObservation {
                        id: "obs-t1".into(),
                        tool: "terminal".into(),
                        arguments: None,
                        result: JsonValue::String("tail-1".into()),
                    },
                    StepObservation {
                        id: "obs-t2".into(),
                        tool: "terminal".into(),
                        arguments: None,
                        result: JsonValue::String("tail-2".into()),
                    },
                    StepObservation {
                        id: "obs-t3".into(),
                        tool: "terminal".into(),
                        arguments: None,
                        result: JsonValue::String("tail-3".into()),
                    },
                ],
            },
            StepResult {
                step_id: "s2".into(),
                profile: "terminal".into(),
                status: "completed".into(),
                error: None,
                output: None,
                uncertain_call_id: None,
                observations: vec![StepObservation {
                    id: "obs-build".into(),
                    tool: "terminal".into(),
                    arguments: None,
                    result: JsonValue::object([
                        ("output_truncated", JsonValue::Bool(true)),
                        ("output", JsonValue::String("A".repeat(6_000))),
                        ("output_tail", JsonValue::String("Z".repeat(5_000))),
                    ]),
                }],
            },
            StepResult {
                step_id: "s3".into(),
                profile: "browser".into(),
                status: "completed".into(),
                error: None,
                output: Some(StepOutput {
                    summary: Some("Checked docs".into()),
                    state_left: None,
                    facts: vec![],
                    evidence: vec!["obs-s3".into()],
                }),
                uncertain_call_id: None,
                observations: vec![StepObservation {
                    id: "obs-s3".into(),
                    tool: "browser".into(),
                    arguments: None,
                    result: JsonValue::String("D".repeat(500)),
                }],
            },
        ];

        let mut full = BTreeSet::new();
        full.insert("s2".to_owned());

        let ledger = StepLedger::render_for_step(&results, &specs, "s4", &full);
        assert_eq!(ledger[0].detail, StepDetailLevel::Dependency);
        assert_eq!(ledger[0].skills_loaded, vec!["rust-skill"]);
        assert_eq!(ledger[0].omitted_observations, 1); // obs-old omitted; obs-ev + 3 tail shown
        // Dependency evidence keeps up to 2,000 chars (all 1,200 E's preserved).
        assert_eq!(
            ledger[0].observations[0].result,
            JsonValue::String("E".repeat(1_200))
        );

        // Full entry truncates oversized terminal preview to 4,096 head + 4,096 tail with notice.
        assert_eq!(ledger[1].detail, StepDetailLevel::Full);
        assert!(ledger[1].observations[0].notice.is_some());
        assert_eq!(
            ledger[1].observations[0]
                .result
                .get("output")
                .and_then(JsonValue::as_str)
                .map(str::len),
            Some(TERMINAL_PREVIEW_CHARS)
        );
        assert_eq!(
            ledger[1].observations[0]
                .result
                .get("output_tail")
                .and_then(JsonValue::as_str)
                .map(str::len),
            Some(TERMINAL_PREVIEW_CHARS)
        );

        // Summary entry truncates evidence to BRIEF_OBSERVATION_CHARS (240).
        assert_eq!(ledger[2].detail, StepDetailLevel::Summary);
        let s3_text = ledger[2].observations[0].result.as_str().unwrap();
        assert!(s3_text.contains("[260 more characters]"));

        // Verify 6,000-char paginated step_details lookup.
        let mut obs_map = BTreeMap::new();
        obs_map.insert("s2".to_owned(), results[1].observations.clone());
        let page1 = StepLedger::step_details(&obs_map, "s2", Some("obs-build"), 0).unwrap();
        assert_eq!(page1.content.chars().count(), RECALL_PAGE_CHARS);
        let next = page1.next_offset.expect("must paginate >6k chars");
        let page2 = StepLedger::step_details(&obs_map, "s2", Some("obs-build"), next).unwrap();
        assert!(!page2.content.is_empty());
        assert!(StepLedger::step_details(&obs_map, "unknown", None, 0).is_err());
    }

    #[test]
    fn chained_compaction_preserves_oldest_first_archive_lineage_and_resets_failures() {
        let dir = temp_artifacts_dir("chained_lineage");
        let mut compactor = ContextCompactor::new(
            CompactionConfig {
                token_threshold: 2_000,
                max_media_bytes: MAX_ATTACHED_MEDIA_BYTES,
                max_summary_failures: 3,
            },
            &dir,
        )
        .unwrap();

        // One transient summary failure increments counter and rolls back cleanly.
        let fail_out = compactor.compact(sample_multi_turn_history(3_000), |_| {
            Ok("   ".into()) // blank summary must trigger rollback
        });
        assert_eq!(compactor.summary_failures(), 1);
        assert!(matches!(fail_out.action, CompactionAction::Skipped { .. }));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);

        // Compaction #1 succeeds and resets summary_failures to 0.
        let out1 = compactor.compact(sample_multi_turn_history(3_000), |_| {
            Ok("Summary #1: discovered excel tool.".into())
        });
        assert_eq!(compactor.summary_failures(), 0);
        let m1 = out1.manifest.expect("manifest 1");
        assert_eq!(m1.lineage.len(), 1);

        // Append more exchanges onto compacted history and trigger Compaction #2.
        let mut hist2 = out1.messages;
        hist2.push(CompactionMessage::Response {
            parts: vec![MessagePart::ToolCall {
                tool_call_id: "call-3".into(),
                tool_name: "mcp.excel.export_pdf".into(),
                args: JsonValue::object([("out", JsonValue::String("q4.pdf".into()))]),
            }],
            usage: Some(TokenUsage {
                input_tokens: 2_800,
                output_tokens: 80,
            }),
            timestamp_ms: 900,
        });
        hist2.push(CompactionMessage::Request {
            parts: vec![
                MessagePart::ToolReturn {
                    tool_call_id: "call-3".into(),
                    tool_name: "mcp.excel.export_pdf".into(),
                    content: JsonValue::String("y".repeat(4_000)),
                },
                MessagePart::ToolAvailabilityDelta {
                    unlocked_tools: vec!["mcp.excel.export_pdf".into()],
                    unlocked_skills: vec![],
                },
            ],
            timestamp_ms: 1000,
        });
        hist2.push(CompactionMessage::Response {
            parts: vec![MessagePart::text("All done")],
            usage: Some(TokenUsage {
                input_tokens: 3_200,
                output_tokens: 40,
            }),
            timestamp_ms: 1100,
        });
        hist2.push(CompactionMessage::Request {
            parts: vec![MessagePart::text("Double check totals")],
            timestamp_ms: 1200,
        });

        let out2 = compactor.compact(hist2, |_| Ok("Summary #2: exported q4.pdf.".into()));
        let m2 = out2.manifest.expect("manifest 2");
        assert_eq!(m2.lineage.len(), 2);
        assert_eq!(m2.lineage[0], m1.current_archive);
        assert_eq!(m2.lineage[1], m2.current_archive);
        assert!(
            m2.unlocked_tools
                .contains(&"mcp.excel.write_sheet".to_owned())
        );
        assert!(
            m2.unlocked_tools
                .contains(&"mcp.excel.export_pdf".to_owned())
        );
        assert!(
            m2.unlocked_skills
                .contains(&"skill.finance_audit".to_owned())
        );

        // Both archives in the lineage are directly recallable.
        assert!(recall_context(&dir, &m2.lineage[0], 0, 0).is_ok());
        assert!(recall_context(&dir, &m2.lineage[1], 0, 0).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_ledger_handles_dependency_cycles_and_unfinished_step_tail() {
        let cyclic_specs = vec![
            DagStepSpec {
                id: "a".into(),
                description: "A".into(),
                dependencies: vec!["b".into()],
                skills: vec![],
            },
            DagStepSpec {
                id: "b".into(),
                description: "B".into(),
                dependencies: vec!["a".into()],
                skills: vec![],
            },
        ];
        let deps = StepLedger::transitive_dependencies(&cyclic_specs, "a");
        assert_eq!(deps.into_iter().collect::<Vec<_>>(), vec!["b".to_owned()]);

        // Unfinished step in Summary mode still retains latest TAIL_OBSERVATIONS.
        let unfinished = StepResult {
            step_id: "u1".into(),
            profile: "terminal".into(),
            status: "failed".into(),
            error: Some("exit 1".into()),
            output: None,
            uncertain_call_id: Some("call-9".into()),
            observations: (1..=5)
                .map(|i| StepObservation {
                    id: format!("o{i}"),
                    tool: "terminal".into(),
                    arguments: None,
                    result: JsonValue::String(format!("out-{i}")),
                })
                .collect(),
        };
        let entry = StepLedger::render_record(&unfinished, None, StepDetailLevel::Summary);
        assert_eq!(entry.observations.len(), TAIL_OBSERVATIONS);
        assert_eq!(entry.omitted_observations, 2);
        assert_eq!(entry.uncertain_call_id.as_deref(), Some("call-9"));
    }
}
