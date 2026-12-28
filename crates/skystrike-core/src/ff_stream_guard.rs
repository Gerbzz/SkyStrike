//! Exact-once streaming delivery guard and partial-action firewall.
//!
//! Clean-room Rust rewrite of Freefall's `brain/stream_guard.py` paired with the
//! turn-level partial-action firewall from `brain/loop.py`.
//!
//! A planner's reply arrives as incremental text deltas, and the runtime executes
//! each complete DSL command line as soon as its terminating `\n` arrives.
//! Unreliable transports can deliver the same text twice: a replayed chunk,
//! out-of-order frames, a reconnect, or a retried turn that starts the reply over
//! from offset `0`. Without a guard, the parser would see `click 10 20` twice and
//! click twice.
//!
//! Providers that can see duplicates yield positioned [`StreamDelta`]s (text plus
//! its zero-based Unicode scalar offset in the reply and the `attempt` it belongs
//! to). [`StreamGuard`] reassembles them into the reply's text in order and
//! exactly once:
//!
//! - A chunk the guard already has (same offset, same text) is dropped and counted
//!   as a repeat.
//! - A chunk that arrives ahead of a gap waits in a bounded pending buffer
//!   ([`MAX_PENDING`]) until the gap is filled.
//! - A new attempt emits only the suffix beyond what was already passed on, after
//!   verifying prefix agreement with everything already emitted. A restart that
//!   disagrees with already-emitted text latches into [`DivergenceReason::RestartDiverged`]
//!   so the turn stops instead of running half of two different plans.
//! - Unpositioned [`StreamChunk::Plain`] chunks carry no offset metadata and pass
//!   through unchanged so deliberate repeats (e.g. two `scroll` lines) are preserved.
//!
//! [`GuardedLineStream`] composes [`StreamGuard`] with [`LineParser`] and adds
//! end-of-stream firewalls against incomplete gaps, empty replies, and output
//! token-limit truncation (`click 640 300` cut to `click 640 3`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::parser::{DslError, LineParser};
use crate::types::{ActionCommand, CoordinateSpace};

/// Maximum number of out-of-order chunks allowed to wait ahead of a gap.
/// Beyond this limit, the stream is treated as broken and latched diverged.
pub const MAX_PENDING: usize = 256;

/// Positioned text delta emitted by a streaming provider that may repeat,
/// reorder, or restart a reply.
///
/// Offsets are measured in Unicode scalar values (`char` count), matching
/// Python `str` indexing semantics and preventing UTF-8 boundary panics on
/// multi-byte characters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamDelta {
    /// Text payload of this delta.
    pub text: String,
    /// Zero-based Unicode scalar (`char`) offset in the reply for `attempt`.
    /// Signed so negative offsets are explicitly caught and rejected.
    pub offset: i64,
    /// Attempt number (`0` for the first attempt; incremented when a provider
    /// retries or restarts the reply from offset `0`).
    #[serde(default)]
    pub attempt: i64,
}

impl StreamDelta {
    /// Creates a delta on attempt `0` at the given Unicode scalar `offset`.
    pub fn new(text: impl Into<String>, offset: i64) -> Self {
        Self {
            text: text.into(),
            offset,
            attempt: 0,
        }
    }

    /// Creates a delta with an explicit `attempt` number.
    pub fn with_attempt(text: impl Into<String>, offset: i64, attempt: i64) -> Self {
        Self {
            text: text.into(),
            offset,
            attempt,
        }
    }

    /// Length of this delta's text in Unicode scalar values (`char`s).
    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }
}

/// A streamed chunk accepted by [`StreamGuard::feed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamChunk {
    /// Plain text without offset metadata; passed straight through without
    /// deduplication so intentional repeated commands are preserved.
    Plain(String),
    /// Positioned delta carrying `(offset, attempt)` metadata for exact-once
    /// ordered reassembly.
    Delta(StreamDelta),
}

impl From<String> for StreamChunk {
    fn from(value: String) -> Self {
        Self::Plain(value)
    }
}

impl From<&str> for StreamChunk {
    fn from(value: &str) -> Self {
        Self::Plain(value.to_owned())
    }
}

impl From<StreamDelta> for StreamChunk {
    fn from(value: StreamDelta) -> Self {
        Self::Delta(value)
    }
}

/// Reason a [`StreamGuard`] refused to trust the remainder of a streamed reply.
///
/// Once set, the guard permanently latches closed: every subsequent chunk
/// produces an empty string and any pending out-of-order buffer is discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(rename_all = "snake_case")]
pub enum DivergenceReason {
    /// A positioned delta carried a negative offset.
    #[error("a chunk with a negative offset")]
    NegativeOffset,
    /// Two chunks covering the same offset range disagreed on the text.
    #[error("the same part of the reply arrived with different text")]
    ConflictingText,
    /// More than [`MAX_PENDING`] chunks accumulated ahead of an unfilled gap.
    #[error("too many chunks out of order")]
    TooManyOutOfOrder,
    /// A restarted attempt diverged from text that had already been emitted.
    #[error("the model started its reply over with different lines")]
    RestartDiverged,
}

impl DivergenceReason {
    /// Canonical diagnostic string matching Freefall's `StreamGuard.diverged`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NegativeOffset => "a chunk with a negative offset",
            Self::ConflictingText => "the same part of the reply arrived with different text",
            Self::TooManyOutOfOrder => "too many chunks out of order",
            Self::RestartDiverged => "the model started its reply over with different lines",
        }
    }
}

/// Telemetry snapshot of a [`StreamGuard`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamGuardStats {
    pub attempt: i64,
    pub repeats: usize,
    pub reordered: usize,
    pub restarts: usize,
    pub missing: usize,
    pub diverged: Option<DivergenceReason>,
}

/// Reassembles streamed text chunks in order and exactly once, defending
/// against duplicate chunks, out-of-order delivery, stale attempt replays,
/// conflicting overlaps, and divergent retries.
#[derive(Debug, Clone)]
pub struct StreamGuard {
    /// Emitted reply text passed on to downstream consumers (UTF-8).
    text: String,
    /// Unicode scalar mirror of `text` for exact `O(1)` char-indexed checks.
    text_chars: Vec<char>,
    /// Current attempt number.
    attempt: i64,
    /// Current attempt's contiguous text starting from offset `0`.
    got: Vec<char>,
    /// Out-of-order chunks waiting ahead of a gap, keyed by non-negative offset.
    pending: BTreeMap<i64, Vec<char>>,
    /// Count of chunks dropped as already seen or stale from a replaced attempt.
    repeats: usize,
    /// Count of chunks buffered out of order ahead of a gap.
    reordered: usize,
    /// Count of attempt restarts observed after the initial attempt.
    restarts: usize,
    /// Non-`None` once the stream cannot be trusted.
    diverged: Option<DivergenceReason>,
    /// Maximum number of buffered pending chunks allowed ahead of a gap.
    max_pending: usize,
}

impl Default for StreamGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamGuard {
    /// Creates a new guard with the default [`MAX_PENDING`] out-of-order cap.
    pub fn new() -> Self {
        Self::with_max_pending(MAX_PENDING)
    }

    /// Creates a new guard with a custom pending-chunk cap.
    pub fn with_max_pending(max_pending: usize) -> Self {
        Self {
            text: String::new(),
            text_chars: Vec::new(),
            attempt: 0,
            got: Vec::new(),
            pending: BTreeMap::new(),
            repeats: 0,
            reordered: 0,
            restarts: 0,
            diverged: None,
            max_pending,
        }
    }

    /// The contiguous reply text emitted so far, as the downstream parser sees it.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Current attempt counter (`0` initially).
    pub fn attempt(&self) -> i64 {
        self.attempt
    }

    /// Number of chunks dropped because they were already seen or belonged to a
    /// replaced attempt.
    pub fn repeats(&self) -> usize {
        self.repeats
    }

    /// Number of chunks buffered while waiting for an earlier gap to fill.
    pub fn reordered(&self) -> usize {
        self.reordered
    }

    /// Number of higher-attempt restarts seen on this stream.
    pub fn restarts(&self) -> usize {
        self.restarts
    }

    /// Chunks still waiting ahead of an unfilled gap.
    pub fn missing(&self) -> usize {
        self.pending.len()
    }

    /// Why the stream cannot be trusted, or `None` if it is still consistent.
    pub fn diverged(&self) -> Option<DivergenceReason> {
        self.diverged
    }

    /// Human-readable divergence message, if latched.
    pub fn diverged_reason(&self) -> Option<&'static str> {
        self.diverged.map(DivergenceReason::as_str)
    }

    /// Returns `true` if the guard has latched into a diverged state.
    pub fn is_diverged(&self) -> bool {
        self.diverged.is_some()
    }

    /// Returns a snapshot of all counters and divergence state.
    pub fn stats(&self) -> StreamGuardStats {
        StreamGuardStats {
            attempt: self.attempt,
            repeats: self.repeats,
            reordered: self.reordered,
            restarts: self.restarts,
            missing: self.missing(),
            diverged: self.diverged,
        }
    }

    /// Feeds a plain or positioned chunk and returns only the newly trusted,
    /// contiguous text to pass on (empty string when the chunk adds nothing yet
    /// or the stream has diverged).
    pub fn feed(&mut self, chunk: impl Into<StreamChunk>) -> String {
        match chunk.into() {
            StreamChunk::Plain(text) => self.feed_plain(&text),
            StreamChunk::Delta(delta) => self.feed_delta(&delta.text, delta.offset, delta.attempt),
        }
    }

    /// Feeds an unpositioned plain text chunk.
    pub fn feed_plain(&mut self, text: &str) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        self.got.extend(text.chars());
        self.emit()
    }

    /// Feeds a positioned delta at Unicode scalar `offset` for `attempt`.
    pub fn feed_delta(&mut self, text: &str, offset: i64, attempt: i64) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        if attempt < self.attempt {
            // Late chunk from an attempt that has already been superseded.
            self.repeats += 1;
            return String::new();
        }
        if attempt > self.attempt {
            self.attempt = attempt;
            self.restarts += 1;
            self.got.clear();
            self.pending.clear();
        }
        if offset < 0 {
            return self.stop(DivergenceReason::NegativeOffset);
        }

        let s_chars: Vec<char> = text.chars().collect();
        let o_u128 = offset as u128;
        let end_u128 = o_u128 + (s_chars.len() as u128);
        let have_u128 = self.got.len() as u128;

        // Completely covered by what this attempt already has contiguously.
        if end_u128 <= have_u128 {
            let o = offset as usize;
            let end = end_u128 as usize;
            if self.got[o..end] != s_chars[..] {
                return self.stop(DivergenceReason::ConflictingText);
            }
            self.repeats += 1;
            return String::new();
        }

        // Arrived ahead of a gap: hold until earlier offsets fill in.
        if o_u128 > have_u128 {
            if let Some(existing) = self.pending.get(&offset) {
                if existing.as_slice() != s_chars.as_slice() {
                    return self.stop(DivergenceReason::ConflictingText);
                }
                self.repeats += 1;
                return String::new();
            }
            if self.pending.len() >= self.max_pending {
                return self.stop(DivergenceReason::TooManyOutOfOrder);
            }
            self.pending.insert(offset, s_chars);
            self.reordered += 1;
            return String::new();
        }

        // Adjacent (`offset == have`) or overlapping prefix extending past `have`.
        let o = offset as usize;
        let have = self.got.len();
        let overlap = have - o;
        if self.got[o..] != s_chars[..overlap] {
            return self.stop(DivergenceReason::ConflictingText);
        }
        self.got.extend_from_slice(&s_chars[overlap..]);
        self.drain();
        self.emit()
    }

    /// Drains any pending chunks whose offsets are now reachable (`offset <= got.len()`).
    fn drain(&mut self) {
        while let Some(&offset) = self.pending.keys().next() {
            let o_u128 = offset as u128;
            let have_u128 = self.got.len() as u128;
            if o_u128 > have_u128 {
                return;
            }
            let Some(s_chars) = self.pending.remove(&offset) else {
                return;
            };
            let o = offset as usize;
            let have = self.got.len();
            let end_u128 = o_u128 + (s_chars.len() as u128);
            if end_u128 <= have_u128 {
                let end = end_u128 as usize;
                if self.got[o..end] != s_chars[..] {
                    self.stop(DivergenceReason::ConflictingText);
                    return;
                }
                continue;
            }
            let overlap = have - o;
            if self.got[o..] != s_chars[..overlap] {
                self.stop(DivergenceReason::ConflictingText);
                return;
            }
            self.got.extend_from_slice(&s_chars[overlap..]);
        }
    }

    /// Emits the portion of this attempt beyond what already ran, after verifying
    /// prefix agreement with everything already emitted.
    fn emit(&mut self) -> String {
        if self.diverged.is_some() {
            return String::new();
        }
        let n = self.text_chars.len();
        if self.got.len() <= n {
            if self.text_chars[..self.got.len()] != self.got[..] {
                return self.stop(DivergenceReason::RestartDiverged);
            }
            return String::new();
        }
        if self.got[..n] != self.text_chars[..] {
            return self.stop(DivergenceReason::RestartDiverged);
        }
        let new_slice = &self.got[n..];
        let new_text: String = new_slice.iter().collect();
        self.text.push_str(&new_text);
        self.text_chars.extend_from_slice(new_slice);
        new_text
    }

    /// Latches the guard into a diverged state and discards pending chunks.
    fn stop(&mut self, why: DivergenceReason) -> String {
        self.diverged = Some(why);
        self.pending.clear();
        String::new()
    }
}

/// Output produced by feeding a single chunk into [`GuardedLineStream`].
#[derive(Debug, PartialEq, Eq)]
pub struct GuardedFeedOutcome {
    /// Newly trusted, contiguous text emitted by [`StreamGuard`].
    pub emitted_text: String,
    /// Complete `\n`-terminated DSL command results parsed from `emitted_text`.
    pub items: Vec<Result<ActionCommand, DslError>>,
    /// Set if the guard detected divergence on this (or an earlier) chunk.
    pub diverged: Option<DivergenceReason>,
}

/// End-of-stream firewall decision returned by [`GuardedLineStream::finish`].
#[derive(Debug, PartialEq, Eq)]
pub enum StreamEndOutcome {
    /// Stream ended cleanly; contains any trailing action parsed from an
    /// unterminated final line when the reply was not token-truncated.
    Completed {
        trailing: Vec<Result<ActionCommand, DslError>>,
    },
    /// Guard latched into divergence earlier in the turn; trailing partial text
    /// is discarded and never executed.
    Diverged { reason: DivergenceReason },
    /// One or more chunks remained stranded behind an unfilled gap; lines after
    /// the gap and any trailing buffer are discarded and never executed.
    IncompleteGap { missing: usize },
    /// Stream ended with no non-whitespace reply text.
    EmptyReply,
    /// Provider hit the output token limit (`max_tokens`) mid-line (e.g.
    /// `click 640 300` cut to `click 640 3`); the partial trailing line is
    /// dropped and never executed.
    TruncatedPartialLine { dropped_line: String },
}

/// Streaming DSL incremental parser guarded by [`StreamGuard`] with malformed-line
/// accounting and end-of-stream partial-action firewalls.
///
/// Mirrors the turn loop in Freefall's `brain/loop.py`:
/// 1. Every raw chunk passes through [`StreamGuard`] before reaching [`LineParser`].
/// 2. Only complete `\n`-terminated lines are parsed during streaming; partial
///    lines remain buffered and never execute early.
/// 3. Optional `stop_after_done` ignores trailing lines once a `done` command is
///    emitted.
/// 4. On [`Self::finish`], divergence, unfilled gaps, empty replies, and
///    token-limit truncated trailing lines are firewalled before flushing the
///    final line.
#[derive(Debug)]
pub struct GuardedLineStream {
    guard: StreamGuard,
    parser: LineParser,
    coords: CoordinateSpace,
    frame_size: (u32, u32),
    pending_tail: String,
    valid_count: usize,
    malformed_count: usize,
    stop_after_done: bool,
    done_seen: bool,
    finished: bool,
}

impl GuardedLineStream {
    /// Creates a guarded streaming DSL parser for the given coordinate space and
    /// frame dimensions.
    pub fn new(coords: CoordinateSpace, frame_width: u32, frame_height: u32) -> Self {
        let w = frame_width.max(1);
        let h = frame_height.max(1);
        Self {
            guard: StreamGuard::new(),
            parser: LineParser::new(coords, w, h),
            coords,
            frame_size: (w, h),
            pending_tail: String::new(),
            valid_count: 0,
            malformed_count: 0,
            stop_after_done: false,
            done_seen: false,
            finished: false,
        }
    }

    /// Configures a custom pending-chunk limit on the underlying [`StreamGuard`].
    pub fn with_max_pending(mut self, max_pending: usize) -> Self {
        self.guard = StreamGuard::with_max_pending(max_pending);
        self
    }

    /// When enabled, lines arriving after an `ActionCommand::Done` are ignored,
    /// matching Freefall's `done_queued` firewall in `brain/loop.py`.
    pub fn with_stop_after_done(mut self, enabled: bool) -> Self {
        self.stop_after_done = enabled;
        self
    }

    /// Immutable reference to the underlying [`StreamGuard`].
    pub fn guard(&self) -> &StreamGuard {
        &self.guard
    }

    /// Mutable reference to the underlying [`StreamGuard`].
    pub fn guard_mut(&mut self) -> &mut StreamGuard {
        &mut self.guard
    }

    /// Unterminated trailing partial line currently buffered awaiting `\n` or EOF.
    pub fn pending_partial_line(&self) -> &str {
        &self.pending_tail
    }

    /// Returns `true` if there is non-whitespace text buffered on an unterminated line.
    pub fn has_pending_partial_line(&self) -> bool {
        !self.pending_tail.trim().is_empty()
    }

    /// Number of valid [`ActionCommand`]s parsed so far.
    pub fn valid_count(&self) -> usize {
        self.valid_count
    }

    /// Number of malformed command lines (`Err(DslError)`) encountered so far.
    pub fn malformed_count(&self) -> usize {
        self.malformed_count
    }

    /// Returns `true` if an `ActionCommand::Done` has already been parsed.
    pub fn done_seen(&self) -> bool {
        self.done_seen
    }

    /// Feeds one raw chunk through [`StreamGuard`] and, if trusted text is
    /// emitted, incrementally into [`LineParser`].
    pub fn feed(&mut self, chunk: impl Into<StreamChunk>) -> GuardedFeedOutcome {
        if self.finished {
            return GuardedFeedOutcome {
                emitted_text: String::new(),
                items: Vec::new(),
                diverged: self.guard.diverged(),
            };
        }

        let emitted_text = self.guard.feed(chunk);
        if let Some(reason) = self.guard.diverged() {
            // Discard any buffered partial line so a diverged turn never flushes it.
            self.discard_pending_parser_buffer();
            return GuardedFeedOutcome {
                emitted_text: String::new(),
                items: Vec::new(),
                diverged: Some(reason),
            };
        }
        if emitted_text.is_empty() {
            return GuardedFeedOutcome {
                emitted_text,
                items: Vec::new(),
                diverged: None,
            };
        }

        self.update_pending_tail(&emitted_text);
        let parsed = self.parser.feed_chunk(&emitted_text);
        let items = self.filter_and_count(parsed);

        GuardedFeedOutcome {
            emitted_text,
            items,
            diverged: None,
        }
    }

    /// Closes the stream and applies Freefall's end-of-stream firewalls in exact
    /// precedence order:
    ///
    /// 1. Diverged stream -> [`StreamEndOutcome::Diverged`]
    /// 2. Unfilled offset gap -> [`StreamEndOutcome::IncompleteGap`]
    /// 3. Empty/whitespace-only reply -> [`StreamEndOutcome::EmptyReply`]
    /// 4. Token-limit truncation with open partial line -> [`StreamEndOutcome::TruncatedPartialLine`]
    /// 5. Clean EOF -> flushes trailing line via [`LineParser::finish`]
    pub fn finish(&mut self, truncated: bool) -> StreamEndOutcome {
        self.finished = true;

        if let Some(reason) = self.guard.diverged() {
            self.discard_pending_parser_buffer();
            return StreamEndOutcome::Diverged { reason };
        }
        if self.guard.missing() > 0 {
            self.discard_pending_parser_buffer();
            return StreamEndOutcome::IncompleteGap {
                missing: self.guard.missing(),
            };
        }
        if self.guard.text().trim().is_empty() {
            self.discard_pending_parser_buffer();
            return StreamEndOutcome::EmptyReply;
        }
        if truncated && !self.pending_tail.trim().is_empty() {
            let dropped_line = self.pending_tail.trim().to_owned();
            self.discard_pending_parser_buffer();
            return StreamEndOutcome::TruncatedPartialLine { dropped_line };
        }

        self.pending_tail.clear();
        let parsed = self.parser.finish();
        let trailing = self.filter_and_count(parsed);
        StreamEndOutcome::Completed { trailing }
    }

    fn update_pending_tail(&mut self, emitted: &str) {
        if let Some(last_nl) = emitted.rfind('\n') {
            self.pending_tail.clear();
            self.pending_tail.push_str(&emitted[last_nl + 1..]);
        } else {
            self.pending_tail.push_str(emitted);
        }
    }

    fn discard_pending_parser_buffer(&mut self) {
        self.pending_tail.clear();
        self.parser = LineParser::new(self.coords, self.frame_size.0, self.frame_size.1);
    }

    fn filter_and_count(
        &mut self,
        parsed: Vec<Result<ActionCommand, DslError>>,
    ) -> Vec<Result<ActionCommand, DslError>> {
        let mut out = Vec::with_capacity(parsed.len());
        for item in parsed {
            if self.stop_after_done && self.done_seen {
                continue;
            }
            match &item {
                Ok(cmd) => {
                    self.valid_count += 1;
                    if matches!(cmd, ActionCommand::Done { .. }) {
                        self.done_seen = true;
                    }
                }
                Err(_) => {
                    self.malformed_count += 1;
                }
            }
            out.push(item);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MouseButton;

    const PLAN: &str =
        "click 100 200\ntype \"cats\"\nclick 300 400\npress return\ndone \"searched\"\n";

    /// Minimal deterministic PRNG (SplitMix64) for offline fuzz/property tests
    /// mirroring `freefall.providers.fake.unreliable`.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }

        fn range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    /// Clean-room port of `freefall.providers.fake.unreliable`: splits `text`
    /// into `chunk`-char deltas, duplicates ~25% of them, swaps adjacent pairs,
    /// replays an early chunk near the end, and optionally restarts on attempt 1.
    fn unreliable(
        text: &str,
        chunk: usize,
        seed: u64,
        restart_after: Option<usize>,
    ) -> Vec<StreamDelta> {
        let mut rng = Rng::new(seed);
        let chars: Vec<char> = text.chars().collect();
        let mut parts = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + chunk).min(chars.len());
            let slice: String = chars[i..end].iter().collect();
            parts.push(StreamDelta::new(slice, i as i64));
            i = end;
        }
        let mut out = Vec::new();
        for p in &parts {
            out.push(p.clone());
            if rng.next_f64() < 0.25 {
                out.push(p.clone());
            }
        }
        let mut idx = 0;
        while idx + 1 < out.len() {
            if rng.next_f64() < 0.5 {
                out.swap(idx, idx + 1);
            }
            idx += 3;
        }
        if parts.len() > 2 {
            let early = parts[rng.range(parts.len() / 2)].clone();
            let pos = out.len() - 1;
            out.insert(pos, early);
        }
        if let Some(cut) = restart_after {
            out.truncate(cut);
            for p in &parts {
                out.push(StreamDelta::with_attempt(p.text.clone(), p.offset, 1));
            }
        }
        out
    }

    fn through<I, C>(chunks: I) -> (String, StreamGuard)
    where
        I: IntoIterator<Item = C>,
        C: Into<StreamChunk>,
    {
        let mut g = StreamGuard::new();
        let mut out = String::new();
        for c in chunks {
            out.push_str(&g.feed(c));
        }
        (out, g)
    }

    #[test]
    fn unreliable_delivery_comes_out_once_and_in_order() {
        for seed in 0..40u64 {
            let chunks = unreliable(PLAN, 4, seed, None);
            let raw_concat: String = chunks.iter().map(|c| c.text.as_str()).collect();
            assert_ne!(raw_concat, PLAN, "seed {seed} must actually repeat/reorder");
            let (text, g) = through(chunks);
            assert_eq!(text, PLAN, "seed {seed}");
            assert_eq!(g.text(), PLAN, "seed {seed}");
            assert_eq!(g.missing(), 0, "seed {seed}");
            assert_eq!(g.diverged(), None, "seed {seed}");
            assert!(g.repeats() + g.reordered() > 0, "seed {seed}");
        }
    }

    #[test]
    fn reply_started_over_runs_only_what_is_new() {
        for seed in 0..20u64 {
            let chunks = unreliable(PLAN, 4, seed, Some(6));
            let (text, g) = through(chunks);
            assert_eq!(text, PLAN, "seed {seed}");
            assert_eq!(g.restarts(), 1, "seed {seed}");
            assert_eq!(g.attempt(), 1, "seed {seed}");
            assert_eq!(g.missing(), 0, "seed {seed}");
            assert_eq!(g.diverged(), None, "seed {seed}");
        }
    }

    #[test]
    fn restart_with_different_lines_is_not_trusted() {
        let chunks = [
            StreamDelta::new("click 100 200\n", 0),
            StreamDelta::new("type ", 14),
            StreamDelta::with_attempt("click 999 999\n", 0, 1),
            StreamDelta::with_attempt("type \"never\"\n", 14, 1),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "click 100 200\ntype ");
        assert_eq!(g.diverged(), Some(DivergenceReason::RestartDiverged));
        assert_eq!(
            g.diverged_reason(),
            Some("the model started its reply over with different lines")
        );
    }

    #[test]
    fn restart_prefix_shorter_than_emitted_catches_mismatch_immediately() {
        let chunks = [
            StreamDelta::new("click 100 200\n", 0),
            StreamDelta::with_attempt("clX", 0, 1),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "click 100 200\n");
        assert_eq!(g.diverged(), Some(DivergenceReason::RestartDiverged));
    }

    #[test]
    fn same_offset_with_different_text_is_not_trusted() {
        let chunks = [
            StreamDelta::new("click 1 1\n", 0),
            StreamDelta::new("click 2 2\n", 0),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "click 1 1\n");
        assert_eq!(g.diverged(), Some(DivergenceReason::ConflictingText));
    }

    #[test]
    fn same_pending_offset_with_different_text_is_not_trusted() {
        let chunks = [
            StreamDelta::new("click 3 3\n", 20),
            StreamDelta::new("click 4 4\n", 20),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "");
        assert_eq!(g.diverged(), Some(DivergenceReason::ConflictingText));
        assert_eq!(g.missing(), 0, "stop clears pending buffer");
    }

    #[test]
    fn duplicate_pending_chunk_increments_repeats_even_at_max_pending() {
        let mut g = StreamGuard::with_max_pending(2);
        assert_eq!(g.feed(StreamDelta::new("a", 10)), "");
        assert_eq!(g.feed(StreamDelta::new("b", 20)), "");
        assert_eq!(g.missing(), 2);
        assert_eq!(g.reordered(), 2);
        // Repeat of an existing pending offset must be treated as repeat, not overflow.
        assert_eq!(g.feed(StreamDelta::new("a", 10)), "");
        assert_eq!(g.repeats(), 1);
        assert_eq!(g.diverged(), None);
        // A third distinct pending offset exceeds max_pending = 2.
        assert_eq!(g.feed(StreamDelta::new("c", 30)), "");
        assert_eq!(g.diverged(), Some(DivergenceReason::TooManyOutOfOrder));
        assert_eq!(g.missing(), 0);
    }

    #[test]
    fn gap_that_never_fills_holds_back_what_follows() {
        let chunks = [
            StreamDelta::new("click 1 1\n", 0),
            StreamDelta::new("click 3 3\n", 20),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "click 1 1\n");
        assert_eq!(g.missing(), 1);
        assert_eq!(g.reordered(), 1);
        assert_eq!(g.diverged(), None);
    }

    #[test]
    fn late_chunks_from_replaced_attempt_are_dropped() {
        let chunks = [
            StreamDelta::with_attempt("click 1 1\n", 0, 1),
            StreamDelta::with_attempt("click 1 1\n", 0, 0),
            StreamDelta::with_attempt("click 9 9\n", 0, -1),
        ];
        let (text, g) = through(chunks);
        assert_eq!(text, "click 1 1\n");
        assert_eq!(g.repeats(), 2);
        assert_eq!(g.restarts(), 1);
        assert_eq!(g.diverged(), None);
    }

    #[test]
    fn plain_text_passes_through_including_intended_repeats() {
        let (text, g) = through(["scroll 1 1 0 300\n", "scroll 1 1 0 300\n"]);
        assert_eq!(text, "scroll 1 1 0 300\nscroll 1 1 0 300\n");
        assert_eq!(g.repeats(), 0);
        assert_eq!(g.diverged(), None);
    }

    #[test]
    fn pending_chunks_are_bounded_at_max_pending() {
        let mut g = StreamGuard::new();
        for i in 0..300i64 {
            g.feed(StreamDelta::new("x", 10 + i));
        }
        assert_eq!(g.diverged(), Some(DivergenceReason::TooManyOutOfOrder));
        assert_eq!(g.diverged_reason(), Some("too many chunks out of order"));
        assert_eq!(g.missing(), 0);
    }

    #[test]
    fn negative_offset_diverges_immediately() {
        let mut g = StreamGuard::new();
        assert_eq!(g.feed(StreamDelta::new("click 1 1\n", 0)), "click 1 1\n");
        assert_eq!(g.feed(StreamDelta::new("bad", -1)), "");
        assert_eq!(g.diverged(), Some(DivergenceReason::NegativeOffset));
        assert_eq!(g.diverged_reason(), Some("a chunk with a negative offset"));
        // Guard stays latched on subsequent plain or delta chunks.
        assert_eq!(g.feed("click 2 2\n"), "");
        assert_eq!(g.feed(StreamDelta::new("click 2 2\n", 10)), "");
        assert_eq!(g.text(), "click 1 1\n");
    }

    #[test]
    fn partial_overlaps_merge_when_consistent_and_diverge_on_conflict() {
        // Consistent partial overlap in feed() and drain().
        let (text, g) = through([
            StreamDelta::new("def", 3),
            StreamDelta::new("efg", 4),
            StreamDelta::new("abcd", 0),
            StreamDelta::new("fgh", 5),
        ]);
        assert_eq!(text, "abcdefgh");
        assert_eq!(g.diverged(), None);

        // Conflicting partial overlap in feed().
        let (text, g) = through([StreamDelta::new("abcd", 0), StreamDelta::new("cXe", 2)]);
        assert_eq!(text, "abcd");
        assert_eq!(g.diverged(), Some(DivergenceReason::ConflictingText));

        // Conflicting pending overlap discovered during drain() must not emit
        // any of the conflicting wave.
        let (text, g) = through([
            StreamDelta::new("def", 3),
            StreamDelta::new("XXg", 4),
            StreamDelta::new("abc", 0),
        ]);
        assert_eq!(text, "");
        assert_eq!(g.diverged(), Some(DivergenceReason::ConflictingText));
    }

    #[test]
    fn pending_chunk_completely_covered_during_drain_checks_equality() {
        // Covered pending chunk agrees -> silently skipped during drain.
        let (text, g) = through([StreamDelta::new("cd", 2), StreamDelta::new("abcdef", 0)]);
        assert_eq!(text, "abcdef");
        assert_eq!(g.diverged(), None);
        assert_eq!(g.repeats(), 0); // already counted as reordered, matching Python
        assert_eq!(g.reordered(), 1);

        // Covered pending chunk disagrees -> diverges without emitting.
        let (text, g) = through([StreamDelta::new("XX", 2), StreamDelta::new("abcdef", 0)]);
        assert_eq!(text, "");
        assert_eq!(g.diverged(), Some(DivergenceReason::ConflictingText));
    }

    #[test]
    fn unicode_character_offsets_handle_multibyte_without_panicking() {
        // "say \"café 🚀 日本語\"\n"
        let full = "say \"café 🚀 日本語\"\n";
        let chars: Vec<char> = full.chars().collect();
        let c1: String = chars[0..8].iter().collect();
        let c2: String = chars[6..14].iter().collect(); // overlaps across 'é' and '🚀'
        let c3: String = chars[14..].iter().collect();

        // Deliver out of order with overlap across multi-byte boundaries.
        let (text, g) = through([
            StreamDelta::new(c3, 14),
            StreamDelta::new(c2, 6),
            StreamDelta::new(c1, 0),
        ]);
        assert_eq!(text, full);
        assert_eq!(g.missing(), 0);
        assert_eq!(g.diverged(), None);
    }

    #[test]
    fn huge_offset_and_empty_deltas_do_not_overflow_or_panic() {
        let mut g = StreamGuard::new();
        assert_eq!(g.feed(StreamDelta::new("", 0)), "");
        assert_eq!(g.repeats(), 1);
        assert_eq!(g.feed(StreamDelta::new("", 10)), "");
        assert_eq!(g.reordered(), 1);
        assert_eq!(g.feed(StreamDelta::new("abc", i64::MAX)), "");
        assert_eq!(g.missing(), 2);
        assert_eq!(g.diverged(), None);
    }

    #[test]
    fn guarded_line_stream_parses_complete_lines_and_tracks_malformed() {
        let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);

        let r1 = stream.feed(StreamDelta::new("click 10 20\nbogus_verb 1\ncli", 0));
        assert_eq!(r1.diverged, None);
        assert_eq!(r1.items.len(), 2);
        assert_eq!(
            r1.items[0],
            Ok(ActionCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 1,
            })
        );
        assert!(matches!(r1.items[1], Err(DslError::UnknownCommand(_))));
        assert_eq!(stream.pending_partial_line(), "cli");
        assert!(stream.has_pending_partial_line());
        assert_eq!(stream.valid_count(), 1);
        assert_eq!(stream.malformed_count(), 1);

        // Duplicate chunk is dropped before reaching LineParser.
        let dup = stream.feed(StreamDelta::new("click 10 20\n", 0));
        assert!(dup.emitted_text.is_empty());
        assert!(dup.items.is_empty());
        assert_eq!(stream.guard().repeats(), 1);

        let r2 = stream.feed(StreamDelta::new("ck 30 40", 28));
        assert!(r2.items.is_empty());
        assert_eq!(stream.pending_partial_line(), "click 30 40");

        let end = stream.finish(false);
        assert_eq!(
            end,
            StreamEndOutcome::Completed {
                trailing: vec![Ok(ActionCommand::Click {
                    x: 30,
                    y: 40,
                    button: MouseButton::Left,
                    count: 1,
                })],
            }
        );
        assert_eq!(stream.valid_count(), 2);
    }

    #[test]
    fn truncated_partial_line_firewall_blocks_cut_command() {
        // `click 640 300` cut at token limit to `click 640 3` is syntactically
        // valid but unintended; the firewall drops it on finish(truncated=true).
        let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
        let r1 = stream.feed("click 10 20\nclick 640 3");
        assert_eq!(r1.items.len(), 1);
        assert_eq!(stream.pending_partial_line(), "click 640 3");

        let end = stream.finish(true);
        assert_eq!(
            end,
            StreamEndOutcome::TruncatedPartialLine {
                dropped_line: "click 640 3".to_owned(),
            }
        );
        assert_eq!(stream.valid_count(), 1);

        // A second finish() or feed() cannot resurrect the dropped partial line.
        let r2 = stream.feed("\n");
        assert!(r2.items.is_empty());
    }

    #[test]
    fn truncated_flag_with_clean_newline_ending_completes_normally() {
        let mut stream = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
        let r1 = stream.feed("click 10 20\n   ");
        assert_eq!(r1.items.len(), 1);
        assert_eq!(
            stream.finish(true),
            StreamEndOutcome::Completed { trailing: vec![] }
        );
    }

    #[test]
    fn incomplete_gap_and_empty_reply_and_divergence_firewalls() {
        // Incomplete gap takes precedence over empty emitted text.
        let mut gap_only = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
        gap_only.feed(StreamDelta::new("click 99 99\n", 20));
        assert_eq!(
            gap_only.finish(false),
            StreamEndOutcome::IncompleteGap { missing: 1 }
        );

        // Empty / whitespace-only stream reports EmptyReply.
        let mut empty = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
        empty.feed("   \n  ");
        assert_eq!(empty.finish(false), StreamEndOutcome::EmptyReply);

        // Diverged restart discards buffered partial line and reports Diverged.
        let mut div = GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080);
        div.feed(StreamDelta::new("click 10 20\nclick 30 40", 0));
        let r = div.feed(StreamDelta::with_attempt("click 99 99\n", 0, 1));
        assert_eq!(r.diverged, Some(DivergenceReason::RestartDiverged));
        assert_eq!(div.pending_partial_line(), "");
        assert_eq!(
            div.finish(false),
            StreamEndOutcome::Diverged {
                reason: DivergenceReason::RestartDiverged,
            }
        );
    }

    #[test]
    fn stop_after_done_ignores_subsequent_commands() {
        let mut stream =
            GuardedLineStream::new(CoordinateSpace::Pixels, 1920, 1080).with_stop_after_done(true);
        let r = stream.feed("click 10 20\ndone \"all set\"\nclick 99 99\n");
        assert_eq!(r.items.len(), 2);
        assert!(matches!(r.items[1], Ok(ActionCommand::Done { .. })));
        assert!(stream.done_seen());
        let r2 = stream.feed("click 50 50\n");
        assert!(r2.items.is_empty());
        assert_eq!(stream.valid_count(), 2);
    }
}
