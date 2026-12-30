//! Bounded UTF-8 terminal output capture, incremental VT/ANSI stream filtering,
//! and UUID sentinel framing parser for persistent shell sessions.
//!
//! Design invariants:
//! - [`BoundedOutput`] retains at most [`DEFAULT_OUTPUT_LIMIT`] (`1 MiB`) of
//!   normalized UTF-8 bytes (`head.len() + tail.len() <= output_limit`) with a
//!   bounded [`DEFAULT_TAIL_LIMIT`] (`4 KiB`) tail ring buffer so late
//!   diagnostics survive massive command dumps.
//! - Multi-byte UTF-8 sequences split across arbitrary pipe reads are decoded
//!   incrementally (invalid bytes replaced with `U+FFFD` per RFC 3629 maximal
//!   subpart rules and counted in the byte budget), and truncation cuts snap
//!   cleanly to valid UTF-8 character boundaries without emitting invalid UTF-8.
//! - [`SentinelFramingParser`] scans streaming chunks with `marker.len() - 1`
//!   overlap so completion markers split across arbitrary byte boundaries are
//!   always detected while echoed trace lines (non-numeric exit tokens) pass
//!   through as regular output.
//! - [`build_powershell_envelope`] encodes PowerShell commands over ASCII-only
//!   Base64 transport and emits both `$LASTEXITCODE` / `$?` and
//!   `$PWD.ProviderPath` using split-literal markers immune to ConPTY line echo.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default combined UTF-8 byte ceiling for retained head + tail output (`1 MiB`).
pub const DEFAULT_OUTPUT_LIMIT: usize = 1024 * 1024;

/// Default maximum UTF-8 byte length retained in the trailing diagnostic window (`4 KiB`).
pub const DEFAULT_TAIL_LIMIT: usize = 4096;

/// Maximum buffered bytes allowed on a single sentinel completion line before `\n`.
pub const MAX_SENTINEL_LINE_BYTES: usize = 64 * 1024;

/// Prefix for command-start sentinels (used to skip ConPTY prompt/input echo).
pub const START_SENTINEL_PREFIX: &str = "___SKYSTRIKE_START_";

/// Prefix for command-completion sentinels.
pub const DONE_SENTINEL_PREFIX: &str = "___SKYSTRIKE_DONE_";

/// Suffix for command sentinels.
pub const SENTINEL_SUFFIX: &str = "___";

/// Errors returned while parsing framed terminal output streams.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TerminalOutputError {
    #[error("sentinel marker must be non-empty ASCII")]
    InvalidMarker,
    #[error("terminal completion line exceeded {limit} bytes without newline")]
    SentinelLineTooLong { limit: usize },
}

/// Generates a collision-free 32-hex-character UUID v4-formatted token using
/// pure-Rust entropy (monotonic counter + wall clock nanos + PID + SplitMix64).
pub fn generate_uuid_hex() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let stack_hint = (&seq as *const u64) as usize as u64;

    let hi_seed = (nanos as u64) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pid.rotate_left(17);
    let lo_seed = ((nanos >> 64) as u64)
        ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ stack_hint.rotate_right(13);

    let mut hi = splitmix64(hi_seed);
    let mut lo = splitmix64(lo_seed ^ hi.rotate_left(31));

    // Set RFC 4122 UUID v4 version (4) and variant (10xx) bits.
    hi = (hi & 0xFFFF_FFFF_FFFF_0FFF) | 0x0000_0000_0000_4000;
    lo = (lo & 0x3FFF_FFFF_FFFF_FFFF) | 0x8000_0000_0000_0000;

    format!("{hi:016x}{lo:016x}")
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates a unique ASCII completion sentinel marker (`___SKYSTRIKE_DONE_<uuid>___`).
pub fn generate_sentinel_marker() -> String {
    format!(
        "{DONE_SENTINEL_PREFIX}{}{SENTINEL_SUFFIX}",
        generate_uuid_hex()
    )
}

/// Generates a unique ASCII start sentinel marker (`___SKYSTRIKE_START_<uuid>___`).
pub fn generate_start_sentinel_marker() -> String {
    format!(
        "{START_SENTINEL_PREFIX}{}{SENTINEL_SUFFIX}",
        generate_uuid_hex()
    )
}

/// Pure-Rust standard RFC 4648 Base64 encoder (used for ASCII-only PowerShell transport).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

// ============================================================================
// Incremental UTF-8 Decoder
// ============================================================================

/// Byte-streaming UTF-8 decoder replacing invalid maximal subparts with
/// `U+FFFD` (`\xEF\xBF\xBD`) while preserving incomplete sequences across reads.
#[derive(Debug, Default, Clone)]
pub struct IncrementalUtf8Decoder {
    pending: [u8; 4],
    pending_len: usize,
}

impl IncrementalUtf8Decoder {
    const REPLACEMENT: &'static [u8] = "\u{FFFD}".as_bytes();

    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes `chunk` into `out`. When `is_final` is `true`, any trailing
    /// incomplete UTF-8 sequence is flushed as `U+FFFD`.
    pub fn decode(&mut self, chunk: &[u8], is_final: bool, out: &mut Vec<u8>) {
        // Fast path: empty pending buffer and purely valid UTF-8 chunk.
        if self.pending_len == 0 {
            if let Ok(valid) = std::str::from_utf8(chunk) {
                out.extend_from_slice(valid.as_bytes());
                return;
            }
            self.decode_slice(chunk, is_final, out);
            return;
        }

        if chunk.is_empty() {
            if is_final && self.pending_len > 0 {
                out.extend_from_slice(Self::REPLACEMENT);
                self.pending_len = 0;
            }
            return;
        }

        // Complete the pending multi-byte sequence (at most 3 pending bytes + up to 3 new bytes).
        let take = chunk.len().min(4 - self.pending_len);
        let mut combined = [0u8; 4];
        combined[..self.pending_len].copy_from_slice(&self.pending[..self.pending_len]);
        combined[self.pending_len..self.pending_len + take].copy_from_slice(&chunk[..take]);
        let combined_len = self.pending_len + take;
        self.pending_len = 0;

        match std::str::from_utf8(&combined[..combined_len]) {
            Ok(valid) => {
                out.extend_from_slice(valid.as_bytes());
                self.decode_slice(&chunk[take..], is_final, out);
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    out.extend_from_slice(&combined[..valid_up_to]);
                    // Re-process remainder of `combined` + `chunk[take..]` cleanly.
                    let rem_from_combined = combined_len - valid_up_to;
                    let mut scratch = Vec::with_capacity(rem_from_combined + chunk.len() - take);
                    scratch.extend_from_slice(&combined[valid_up_to..combined_len]);
                    scratch.extend_from_slice(&chunk[take..]);
                    self.decode_slice(&scratch, is_final, out);
                } else if let Some(bad_len) = err.error_len() {
                    out.extend_from_slice(Self::REPLACEMENT);
                    let rem_from_combined = combined_len - bad_len;
                    let mut scratch = Vec::with_capacity(rem_from_combined + chunk.len() - take);
                    scratch.extend_from_slice(&combined[bad_len..combined_len]);
                    scratch.extend_from_slice(&chunk[take..]);
                    self.decode_slice(&scratch, is_final, out);
                } else {
                    // Still incomplete (combined_len < 4 and chunk was exhausted).
                    if is_final {
                        out.extend_from_slice(Self::REPLACEMENT);
                    } else {
                        self.pending[..combined_len].copy_from_slice(&combined[..combined_len]);
                        self.pending_len = combined_len;
                    }
                }
            }
        }
    }

    fn decode_slice(&mut self, mut slice: &[u8], is_final: bool, out: &mut Vec<u8>) {
        while !slice.is_empty() {
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.extend_from_slice(valid.as_bytes());
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        out.extend_from_slice(&slice[..valid_up_to]);
                    }
                    let rest = &slice[valid_up_to..];
                    match err.error_len() {
                        Some(bad_len) => {
                            out.extend_from_slice(Self::REPLACEMENT);
                            slice = &rest[bad_len..];
                        }
                        None => {
                            if is_final {
                                out.extend_from_slice(Self::REPLACEMENT);
                            } else {
                                let len = rest.len().min(3);
                                self.pending[..len].copy_from_slice(&rest[..len]);
                                self.pending_len = len;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// BoundedOutput (1 MiB Head + 4 KiB Tail Ring Buffer)
// ============================================================================

/// Finalized UTF-8 output snapshot produced by [`BoundedOutput::finish`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedOutputSnapshot {
    /// Complete output (when `truncated == false`) or the retained head prefix.
    pub output: String,
    /// Trailing up to `tail_limit` UTF-8 bytes when truncated, separated from
    /// `output` by omitted bytes.
    pub output_tail: Option<String>,
    /// `true` iff any bytes were omitted to stay within `output_limit`.
    pub truncated: bool,
    /// Total normalized UTF-8 bytes observed prior to truncation.
    pub total_bytes_observed: u64,
}

/// Bounded streaming output accumulator retaining up to `output_limit` (`1 MiB`)
/// of combined UTF-8 head + `tail_limit` (`4 KiB`) tail bytes.
#[derive(Debug, Clone)]
pub struct BoundedOutput {
    output_limit: usize,
    tail_limit: usize,
    head: Vec<u8>,
    tail: Option<VecDeque<u8>>,
    trailing_cr: bool,
    decoder: IncrementalUtf8Decoder,
    total_bytes_observed: u64,
    scratch: Vec<u8>,
}

impl Default for BoundedOutput {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundedOutput {
    /// Creates a new accumulator with the default `1 MiB` total / `4 KiB` tail limits.
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_OUTPUT_LIMIT, DEFAULT_TAIL_LIMIT)
    }

    /// Creates a new accumulator with explicit `output_limit` and `tail_limit` byte caps.
    pub fn with_limits(output_limit: usize, tail_limit: usize) -> Self {
        Self {
            output_limit,
            tail_limit,
            head: Vec::new(),
            tail: None,
            trailing_cr: false,
            decoder: IncrementalUtf8Decoder::new(),
            total_bytes_observed: 0,
            scratch: Vec::new(),
        }
    }

    #[inline]
    pub fn output_limit(&self) -> usize {
        self.output_limit
    }

    #[inline]
    pub fn tail_limit(&self) -> usize {
        self.tail_limit
    }

    #[inline]
    pub fn head_len(&self) -> usize {
        self.head.len()
    }

    #[inline]
    pub fn tail_len(&self) -> usize {
        self.tail.as_ref().map_or(0, VecDeque::len)
    }

    #[inline]
    pub fn total_bytes_observed(&self) -> u64 {
        self.total_bytes_observed
    }

    #[inline]
    fn effective_tail_limit(&self) -> usize {
        self.tail_limit.min(self.output_limit / 2)
    }

    /// Feeds raw bytes from the terminal stream into the bounded accumulator.
    pub fn push_bytes(&mut self, chunk: &[u8]) {
        self.append_raw(chunk, false);
    }

    fn append_raw(&mut self, chunk: &[u8], is_final: bool) {
        self.scratch.clear();
        self.decoder.decode(chunk, is_final, &mut self.scratch);
        if self.scratch.is_empty() {
            return;
        }

        // Normalize CRLF and lone CR to LF across chunk boundaries.
        let mut normalized = Vec::with_capacity(self.scratch.len());
        let mut start = 0usize;
        if self.trailing_cr && self.scratch.first() == Some(&b'\n') {
            start = 1;
        }
        let slice = &self.scratch[start..];
        self.trailing_cr = slice.last() == Some(&b'\r');

        let mut i = 0usize;
        while i < slice.len() {
            if slice[i] == b'\r' {
                normalized.push(b'\n');
                if i + 1 < slice.len() && slice[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                normalized.push(slice[i]);
                i += 1;
            }
        }
        if normalized.is_empty() {
            return;
        }

        self.total_bytes_observed = self
            .total_bytes_observed
            .saturating_add(normalized.len() as u64);

        let tail_ring_cap = self.effective_tail_limit().saturating_add(1);
        let head_cap = self.output_limit.saturating_add(1);

        let mut rest = normalized.as_slice();
        if self.tail.is_none() {
            let room = head_cap.saturating_sub(self.head.len());
            let take = rest.len().min(room);
            self.head.extend_from_slice(&rest[..take]);
            if rest.len() <= room {
                return;
            }
            // Transition to truncated ring-buffer mode, seeding the tail from `head`.
            let seed_start = self.head.len().saturating_sub(tail_ring_cap);
            let mut ring = VecDeque::with_capacity(tail_ring_cap);
            ring.extend(&self.head[seed_start..]);
            self.tail = Some(ring);
            rest = &rest[take..];
        }

        if let Some(ring) = self.tail.as_mut() {
            if tail_ring_cap == 0 {
                return;
            }
            if rest.len() >= tail_ring_cap {
                ring.clear();
                ring.extend(&rest[rest.len() - tail_ring_cap..]);
            } else {
                let overflow = ring
                    .len()
                    .saturating_add(rest.len())
                    .saturating_sub(tail_ring_cap);
                for _ in 0..overflow {
                    ring.pop_front();
                }
                ring.extend(rest.iter().copied());
            }
        }
    }

    /// Finalizes decoding, strips a single trailing newline, and snaps both head
    /// and tail to exact UTF-8 character boundaries while strictly enforcing
    /// `output.len() + output_tail.len() <= output_limit`.
    pub fn finish(mut self) -> BoundedOutputSnapshot {
        self.append_raw(&[], true);

        // Strip at most one trailing LF (from the tail if truncated, otherwise from head).
        if let Some(ring) = self.tail.as_mut() {
            if ring.back() == Some(&b'\n') {
                ring.pop_back();
            }
        } else if self.head.last() == Some(&b'\n') {
            self.head.pop();
        }

        if self.tail.is_none() && self.head.len() <= self.output_limit {
            let output = String::from_utf8(self.head)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            return BoundedOutputSnapshot {
                output,
                output_tail: None,
                truncated: false,
                total_bytes_observed: self.total_bytes_observed,
            };
        }

        let eff_tail = self.effective_tail_limit();
        let end_bytes: Vec<u8> = match self.tail {
            Some(ring) => ring.into_iter().collect(),
            None => self.head.clone(),
        };
        let tail_start_raw = end_bytes.len().saturating_sub(eff_tail);
        let tail_str = snap_utf8_suffix(&end_bytes, tail_start_raw).to_owned();

        let max_head = self.output_limit.saturating_sub(tail_str.len());
        let head_str = snap_utf8_prefix(&self.head, max_head).to_owned();

        debug_assert!(head_str.len() + tail_str.len() <= self.output_limit);
        debug_assert!(tail_str.len() <= self.tail_limit);

        BoundedOutputSnapshot {
            output: head_str,
            output_tail: Some(tail_str),
            truncated: true,
            total_bytes_observed: self.total_bytes_observed,
        }
    }
}

/// Returns the largest valid UTF-8 prefix of `bytes` whose byte length is `<= max_len`.
///
/// Assumes `bytes` came from valid UTF-8 concatenation (possibly truncated mid-character
/// at the end) and falls back safely to `valid_up_to()` if any interior byte were ever invalid.
pub fn snap_utf8_prefix(bytes: &[u8], max_len: usize) -> &str {
    let mut end = bytes.len().min(max_len);
    if end == 0 {
        return "";
    }
    // Walk back across trailing continuation bytes (at most 3) to inspect the lead byte.
    let mut lead = end;
    while lead > 0 && end - lead < 4 {
        lead -= 1;
        if (bytes[lead] & 0xC0) != 0x80 {
            let needed = utf8_lead_width(bytes[lead]);
            if needed == 0 || lead + needed > end {
                end = lead;
            }
            break;
        }
    }
    match std::str::from_utf8(&bytes[..end]) {
        Ok(s) => s,
        Err(err) => std::str::from_utf8(&bytes[..err.valid_up_to()]).unwrap_or(""),
    }
}

/// Returns the largest valid UTF-8 suffix of `bytes[raw_start..]` by advancing
/// `raw_start` past any leading UTF-8 continuation bytes (`10xxxxxx`, equivalent
/// to `ceil_char_boundary`).
pub fn snap_utf8_suffix(bytes: &[u8], raw_start: usize) -> &str {
    let mut start = raw_start.min(bytes.len());
    while start < bytes.len() && (bytes[start] & 0xC0) == 0x80 {
        start += 1;
    }
    match std::str::from_utf8(&bytes[start..]) {
        Ok(s) => s,
        Err(err) => {
            // In the unlikely event an incomplete tail remains, drop it cleanly.
            std::str::from_utf8(&bytes[start..start + err.valid_up_to()]).unwrap_or("")
        }
    }
}

#[inline]
const fn utf8_lead_width(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if (b & 0xE0) == 0xC0 {
        2
    } else if (b & 0xF0) == 0xE0 {
        3
    } else if (b & 0xF8) == 0xF0 {
        4
    } else {
        0
    }
}

// ============================================================================
// Incremental VT / ANSI Stream Filter (ConPTY Output Hygiene)
// ============================================================================

/// Controls how [`VtStreamFilter`] handles ConPTY VT escape sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VtFilterMode {
    /// Strip ANSI/VT CSI, OSC, DCS, and 2-byte ESC sequences verbatim.
    #[default]
    StripOnly,
    /// Strip VT sequences and emit `\n` whenever a ConPTY cursor-position jump
    /// (`CSI row;col H/f`) advances to a higher row without a preceding newline.
    ConPtyLineAware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VtState {
    Ground,
    Escape,
    Csi,
    Osc,
    OscEsc,
    DcsOrString,
    DcsEsc,
    CharsetDesignate,
}

/// Streaming ANSI/VT100/ConPTY escape sequence stripper safe across arbitrary
/// chunk splits.
#[derive(Debug, Clone)]
pub struct VtStreamFilter {
    mode: VtFilterMode,
    state: VtState,
    csi_params: Vec<u8>,
    last_row: Option<u32>,
    last_emitted_newline: bool,
}

impl Default for VtStreamFilter {
    fn default() -> Self {
        Self::new(VtFilterMode::StripOnly)
    }
}

impl VtStreamFilter {
    pub fn new(mode: VtFilterMode) -> Self {
        Self {
            mode,
            state: VtState::Ground,
            csi_params: Vec::with_capacity(32),
            last_row: None,
            last_emitted_newline: true,
        }
    }

    /// Feeds raw bytes from ConPTY and appends cleaned bytes to `out`.
    pub fn filter(&mut self, input: &[u8], out: &mut Vec<u8>) {
        for &b in input {
            match self.state {
                VtState::Ground => match b {
                    0x1B => {
                        self.state = VtState::Escape;
                    }
                    b'\n' => {
                        out.push(b'\n');
                        self.last_emitted_newline = true;
                        if let Some(r) = self.last_row.as_mut() {
                            *r = r.saturating_add(1);
                        }
                    }
                    b'\r' => {
                        out.push(b'\r');
                    }
                    _ => {
                        out.push(b);
                        self.last_emitted_newline = false;
                    }
                },
                VtState::Escape => match b {
                    b'[' => {
                        self.csi_params.clear();
                        self.state = VtState::Csi;
                    }
                    b']' => {
                        self.state = VtState::Osc;
                    }
                    b'P' | b'^' | b'_' | b'X' => {
                        self.state = VtState::DcsOrString;
                    }
                    b'(' | b')' | b'*' | b'+' | b'-' | b'.' | b'/' => {
                        self.state = VtState::CharsetDesignate;
                    }
                    // Standard 2-byte ESC sequences (Fe/Fp/Fs).
                    0x30..=0x7E => {
                        self.state = VtState::Ground;
                    }
                    _ => {
                        self.state = VtState::Ground;
                    }
                },
                VtState::Csi => {
                    if (0x40..=0x7E).contains(&b) {
                        self.handle_csi_final(b, out);
                        self.csi_params.clear();
                        self.state = VtState::Ground;
                    } else if self.csi_params.len() < 64 {
                        self.csi_params.push(b);
                    }
                }
                VtState::Osc => match b {
                    0x07 => self.state = VtState::Ground,
                    0x1B => self.state = VtState::OscEsc,
                    _ => {}
                },
                VtState::OscEsc => {
                    if b == b'\\' {
                        self.state = VtState::Ground;
                    } else if b == 0x1B {
                        self.state = VtState::OscEsc;
                    } else {
                        self.state = VtState::Osc;
                    }
                }
                VtState::DcsOrString => {
                    if b == 0x1B {
                        self.state = VtState::DcsEsc;
                    }
                }
                VtState::DcsEsc => {
                    if b == b'\\' {
                        self.state = VtState::Ground;
                    } else if b == 0x1B {
                        self.state = VtState::DcsEsc;
                    } else {
                        self.state = VtState::DcsOrString;
                    }
                }
                VtState::CharsetDesignate => {
                    self.state = VtState::Ground;
                }
            }
        }
    }

    fn handle_csi_final(&mut self, final_byte: u8, out: &mut Vec<u8>) {
        if self.mode != VtFilterMode::ConPtyLineAware {
            return;
        }
        match final_byte {
            b'H' | b'f' => {
                // Parse CSI row;col H (defaults to 1;1).
                let params = std::str::from_utf8(&self.csi_params).unwrap_or("");
                let row: u32 = params
                    .split(';')
                    .next()
                    .and_then(|s| {
                        if s.is_empty() {
                            Some(1)
                        } else {
                            s.parse().ok()
                        }
                    })
                    .unwrap_or(1);
                if let Some(prev) = self.last_row
                    && row > prev
                    && !self.last_emitted_newline
                {
                    out.push(b'\n');
                    self.last_emitted_newline = true;
                }
                self.last_row = Some(row);
            }
            b'C' => {
                // CUF: Cursor Forward N columns. Windows ConPTY often optimizes
                // literal spaces into `\x1b[1C` / `\x1b[nC` sequences.
                let params = std::str::from_utf8(&self.csi_params).unwrap_or("");
                let count: usize = params
                    .split(';')
                    .next()
                    .and_then(|s| {
                        if s.is_empty() {
                            Some(1)
                        } else {
                            s.parse().ok()
                        }
                    })
                    .unwrap_or(1)
                    .min(256);
                for _ in 0..count {
                    out.push(b' ');
                }
                self.last_emitted_newline = false;
            }
            b'E' => {
                // CNL: Cursor Next Line.
                if !self.last_emitted_newline {
                    out.push(b'\n');
                    self.last_emitted_newline = true;
                }
                if let Some(r) = self.last_row.as_mut() {
                    *r = r.saturating_add(1);
                }
            }
            _ => {}
        }
    }
}

/// One-shot convenience helper stripping ANSI/VT escape sequences from `input`.
pub fn strip_ansi_vt(input: &str) -> String {
    let mut filter = VtStreamFilter::new(VtFilterMode::StripOnly);
    let mut out = Vec::with_capacity(input.len());
    filter.filter(input.as_bytes(), &mut out);
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

// ============================================================================
// UUID Sentinel Framing Parser & PowerShell Envelope Builder
// ============================================================================

/// Extracted completion metadata from a command's UUID sentinel line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentinelCompletion {
    pub exit_code: i32,
    /// Shell-reported current working directory (e.g., PowerShell `$PWD.ProviderPath`
    /// or POSIX `$PWD`), `None` if the marker omitted a directory payload.
    pub working_directory: Option<String>,
}

/// Streaming parser that extracts command completion (`exit_code`, `working_directory`)
/// using a UUID sentinel with exact `marker.len() - 1` cross-chunk overlap and
/// routes all preceding bytes into [`BoundedOutput`].
#[derive(Debug, Clone)]
pub struct SentinelFramingParser {
    start_marker: Option<Vec<u8>>,
    started: bool,
    done_marker: Vec<u8>,
    pending: Vec<u8>,
    output: BoundedOutput,
    vt_filter: Option<VtStreamFilter>,
    vt_scratch: Vec<u8>,
}

impl SentinelFramingParser {
    /// Creates a parser scanning from byte 0 until `done_marker` is observed.
    pub fn new(done_marker: impl Into<String>) -> Result<Self, TerminalOutputError> {
        let marker = done_marker.into();
        if marker.is_empty() || !marker.is_ascii() {
            return Err(TerminalOutputError::InvalidMarker);
        }
        Ok(Self {
            start_marker: None,
            started: true,
            done_marker: marker.into_bytes(),
            pending: Vec::new(),
            output: BoundedOutput::new(),
            vt_filter: None,
            vt_scratch: Vec::new(),
        })
    }

    /// Creates a bracketed parser that discards prompt/input-echo bytes until
    /// `start_marker` (followed by `\n`) is observed, then captures output until
    /// `done_marker`. Ideal for ConPTY sessions where the line discipline echoes input.
    pub fn with_start_marker(
        start_marker: impl Into<String>,
        done_marker: impl Into<String>,
    ) -> Result<Self, TerminalOutputError> {
        let start = start_marker.into();
        if start.is_empty() || !start.is_ascii() {
            return Err(TerminalOutputError::InvalidMarker);
        }
        let mut parser = Self::new(done_marker)?;
        parser.start_marker = Some(start.into_bytes());
        parser.started = false;
        Ok(parser)
    }

    /// Configures custom `output_limit` and `tail_limit` byte caps on the inner [`BoundedOutput`].
    pub fn with_limits(mut self, output_limit: usize, tail_limit: usize) -> Self {
        self.output = BoundedOutput::with_limits(output_limit, tail_limit);
        self
    }

    /// Enables incremental ANSI/VT sequence stripping prior to sentinel scanning.
    pub fn with_vt_filter(mut self, mode: VtFilterMode) -> Self {
        self.vt_filter = Some(VtStreamFilter::new(mode));
        self
    }

    /// Inspects the inner [`BoundedOutput`] state (e.g., byte budgets during streaming).
    pub fn output(&self) -> &BoundedOutput {
        &self.output
    }

    /// Feeds one raw chunk from the shell/ConPTY pipe.
    ///
    /// Returns `Ok(Some(completion))` as soon as a valid `<done_marker><int>[ <cwd>]\n`
    /// line arrives, or `Ok(None)` while more bytes are needed.
    pub fn feed(
        &mut self,
        chunk: &[u8],
    ) -> Result<Option<SentinelCompletion>, TerminalOutputError> {
        let cleaned = if let Some(filter) = self.vt_filter.as_mut() {
            self.vt_scratch.clear();
            filter.filter(chunk, &mut self.vt_scratch);
            self.vt_scratch.as_slice()
        } else {
            chunk
        };

        let mut data = if self.pending.is_empty() {
            cleaned.to_vec()
        } else {
            let mut merged = Vec::with_capacity(self.pending.len() + cleaned.len());
            merged.extend_from_slice(&self.pending);
            merged.extend_from_slice(cleaned);
            self.pending.clear();
            merged
        };

        // Phase 1 (optional): wait for `start_marker\n` to discard ConPTY prompt/input echo.
        if !self.started {
            let start_marker = self
                .start_marker
                .as_deref()
                .expect("start_marker present when !started");
            if let Some(pos) = find_subslice(&data, start_marker, 0) {
                let after = pos + start_marker.len();
                if let Some(nl) = find_byte(&data, b'\n', after) {
                    self.started = true;
                    data.drain(..=nl);
                } else {
                    if data.len().saturating_sub(after) > MAX_SENTINEL_LINE_BYTES {
                        return Err(TerminalOutputError::SentinelLineTooLong {
                            limit: MAX_SENTINEL_LINE_BYTES,
                        });
                    }
                    self.pending = data[pos..].to_vec();
                    return Ok(None);
                }
            } else {
                let keep = start_marker.len().saturating_sub(1);
                if data.len() > keep {
                    self.pending = data[data.len() - keep..].to_vec();
                } else {
                    self.pending = data;
                }
                return Ok(None);
            }
        }

        // Phase 2: scan for `done_marker` followed by `<exit_code>[ <cwd>]\n`.
        let mut search_from = 0usize;
        while let Some(start) = find_subslice(&data, &self.done_marker, search_from) {
            let after_marker = start + self.done_marker.len();
            let Some(newline) = find_byte(&data, b'\n', after_marker) else {
                if data.len().saturating_sub(after_marker) > MAX_SENTINEL_LINE_BYTES {
                    return Err(TerminalOutputError::SentinelLineTooLong {
                        limit: MAX_SENTINEL_LINE_BYTES,
                    });
                }
                self.output.push_bytes(&data[..start]);
                self.pending = data[start..].to_vec();
                return Ok(None);
            };

            let line = strip_trailing_cr(&data[after_marker..newline]);
            if let Some(completion) = parse_sentinel_payload(line) {
                self.output.push_bytes(&data[..start]);
                // Any bytes after `newline` belong to subsequent prompt redraws; discard them.
                return Ok(Some(completion));
            }

            // False positive (e.g., `set -x` trace echoing the marker template).
            // Continue searching after the marker and treat the trace as regular output.
            search_from = after_marker;
        }

        // Preserve exact `marker.len() - 1` overlap across chunk boundaries.
        let keep = self.done_marker.len().saturating_sub(1);
        if data.len() > keep {
            let split = data.len() - keep;
            self.output.push_bytes(&data[..split]);
            self.pending = data[split..].to_vec();
        } else {
            self.pending = data;
        }
        Ok(None)
    }

    /// Flushes any remaining pending bytes (only if already started) and finalizes
    /// the bounded output snapshot.
    pub fn finish(mut self) -> BoundedOutputSnapshot {
        if self.started && !self.pending.is_empty() {
            self.output.push_bytes(&self.pending);
            self.pending.clear();
        }
        self.output.finish()
    }
}

/// Parses `<exit_code>[ <working_directory>]` from the slice immediately following
/// the completion sentinel marker.
///
/// Rejects non-integer exit tokens (such as `$?` or `$__skystrikeCode` from shell traces).
pub fn parse_sentinel_payload(line: &[u8]) -> Option<SentinelCompletion> {
    let line = strip_trailing_cr(line);
    let (code_bytes, dir_bytes) = match find_byte(line, b' ', 0) {
        Some(sp) => (&line[..sp], Some(&line[sp + 1..])),
        None => (line, None),
    };
    let code_str = std::str::from_utf8(code_bytes).ok()?;
    if code_str.is_empty() {
        return None;
    }
    // Strict integer check (optional leading '-', followed by 1+ ASCII digits).
    let digits = code_str.strip_prefix('-').unwrap_or(code_str);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let exit_code = code_str.parse::<i32>().ok()?;
    let working_directory = dir_bytes.and_then(|b| {
        let trimmed = strip_trailing_cr(b);
        if trimmed.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(trimmed).into_owned())
        }
    });
    Some(SentinelCompletion {
        exit_code,
        working_directory,
    })
}

/// Encoded PowerShell command script plus its paired start/done UUID sentinels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerShellCommandEnvelope {
    /// ASCII-only PowerShell line safe to write to ConPTY or piped stdin.
    pub script: String,
    pub start_marker: String,
    pub done_marker: String,
}

/// Builds a PowerShell execution envelope that:
/// 1. Transports arbitrary Unicode commands via ASCII-only Base64 (`FromBase64String`),
///    immune to redirected console codepage mismatches.
/// 2. Splits marker literals inside PowerShell source (`'___SKYSTRIKE_' + 'DONE_...'`)
///    so ConPTY input echo can NEVER produce a false-positive sentinel match.
/// 3. Emits a start marker before execution, runs the command in the current
///    session scope (preserving `$PWD`, variables, and aliases), and emits
///    `<done_marker><exit_code> <$PWD.ProviderPath>` capturing both native
///    `$LASTEXITCODE` and PowerShell cmdlet `$?` / terminating exceptions.
pub fn build_powershell_envelope(command: &str) -> PowerShellCommandEnvelope {
    let token = generate_uuid_hex();
    build_powershell_envelope_with_token(command, &token)
}

/// Deterministic variant of [`build_powershell_envelope`] taking an explicit token.
pub fn build_powershell_envelope_with_token(
    command: &str,
    token: &str,
) -> PowerShellCommandEnvelope {
    let start_marker = format!("{START_SENTINEL_PREFIX}{token}{SENTINEL_SUFFIX}");
    let done_marker = format!("{DONE_SENTINEL_PREFIX}{token}{SENTINEL_SUFFIX}");

    let start_expr = format!("'___SKYSTRIKE_'+'START_{token}___'");
    let done_expr = format!("'___SKYSTRIKE_'+'DONE_{token}___'");

    let inner = format!("{command}\n$global:__skystrikeOk = $?\n");
    let encoded = base64_encode(inner.as_bytes());
    let script = format!(
        "$global:LASTEXITCODE=0; $global:__skystrikeOk=$true; \
         [Console]::Out.WriteLine({start_expr}); \
         try {{ Invoke-Expression ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded}'))) | Out-Default; \
         $__skystrikeCode = if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {{ [int]$LASTEXITCODE }} elseif ($global:__skystrikeOk) {{ 0 }} else {{ 1 }}; \
         [Console]::Out.WriteLine(({done_expr}) + $__skystrikeCode + ' ' + $PWD.ProviderPath) }} \
         catch {{ [Console]::Out.WriteLine($_); [Console]::Out.WriteLine(({done_expr}) + '1 ' + $PWD.ProviderPath) }}\r"
    );

    PowerShellCommandEnvelope {
        script,
        start_marker,
        done_marker,
    }
}

/// Builds a safe PowerShell `Set-Location -LiteralPath` command immune to wildcard
/// expansion (`[`, `]`, `*`, `?`) and embedded single quotes.
pub fn build_powershell_cd_command(dir: &str) -> String {
    let escaped = dir.replace('\'', "''");
    format!("Set-Location -LiteralPath '{escaped}'")
}

/// PowerShell `-NoExit -Command` startup bootstrap disabling `PSReadLine` VT
/// line-editor quirks, configuring UTF-8 input/output encodings, and silencing
/// interactive prompt/progress noise before command #1 arrives.
pub const POWERSHELL_UTF8_BOOTSTRAP: &str = "Remove-Module PSReadLine -ErrorAction SilentlyContinue; \
     $ProgressPreference='SilentlyContinue'; \
     [Console]::InputEncoding = [Console]::OutputEncoding = $OutputEncoding = New-Object System.Text.UTF8Encoding($false); \
     function prompt { '' }";

#[inline]
fn strip_trailing_cr(bytes: &[u8]) -> &[u8] {
    bytes.strip_suffix(b"\r").unwrap_or(bytes)
}

#[inline]
fn find_byte(haystack: &[u8], needle: u8, from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .iter()
        .position(|&b| b == needle)
        .map(|i| from + i)
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from >= haystack.len() || haystack.len() - from < needle.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| from + i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_output_clamps_5_mib_multibyte_utf8_to_1_mib_head_and_4_kib_tail() {
        // Construct > 5 MiB of 3-byte ('✓') and 4-byte ('🚀') UTF-8 plus ASCII diagnostics.
        let mut out = BoundedOutput::new();
        let prefix = "HEAD_START_✓🚀_";
        out.push_bytes(prefix.as_bytes());

        // Repeat a 7-byte multi-byte sequence ("✓🚀") ~750,000 times (> 5.2 MiB).
        let chunk = "✓🚀".repeat(1024); // 7,168 bytes
        for _ in 0..750 {
            out.push_bytes(chunk.as_bytes());
        }
        let diag = "✓FINAL_DIAGNOSTIC_OK🚀\r\n";
        out.push_bytes(diag.as_bytes());

        let snap = out.finish();
        assert!(snap.truncated);
        assert!(snap.total_bytes_observed > 5 * 1024 * 1024);
        let tail = snap.output_tail.expect("tail must be present");
        assert!(snap.output.starts_with(prefix));
        assert!(tail.ends_with("✓FINAL_DIAGNOSTIC_OK🚀"));
        assert!(tail.len() <= DEFAULT_TAIL_LIMIT);
        assert!(snap.output.len() + tail.len() <= DEFAULT_OUTPUT_LIMIT);
        // Both head and tail are guaranteed valid Rust `String`s (UTF-8),
        // and no replacement characters should be introduced for valid UTF-8 input.
        assert!(!snap.output.contains('\u{FFFD}'));
        assert!(!tail.contains('\u{FFFD}'));
    }

    #[test]
    fn bounded_output_handles_invalid_utf8_and_splits_across_single_byte_reads() {
        let cases: &[(&[u8], &str, Option<&str>)] = &[
            (
                b"\xe2\x82\xac\xff\x80\xe2\x82",
                "\u{20AC}\u{FFFD}\u{FFFD}\u{FFFD}",
                None,
            ),
            (b"\xffabcdefg\x80", "\u{FFFD}abcde", Some("g\u{FFFD}")),
            (
                &[&[0xFF][..], &[b'x'; 100], &[0x80, b'!']].concat(),
                "\u{FFFD}xxxxx",
                Some("\u{FFFD}!"),
            ),
        ];

        for (raw, expected_head, expected_tail) in cases {
            let mut parser = SentinelFramingParser::new("DONE")
                .unwrap()
                .with_limits(12, 4);
            let mut full = raw.to_vec();
            full.extend_from_slice(b"DONE0 /tmp\n");

            let mut completion = None;
            for &byte in &full {
                let res = parser.feed(&[byte]).unwrap();
                if res.is_some() {
                    completion = res;
                }
            }
            assert_eq!(
                completion,
                Some(SentinelCompletion {
                    exit_code: 0,
                    working_directory: Some("/tmp".into()),
                })
            );
            let snap = parser.finish();
            assert_eq!(snap.output, *expected_head);
            assert_eq!(snap.output_tail.as_deref(), *expected_tail);
            assert_eq!(snap.truncated, expected_tail.is_some());
        }
    }

    #[test]
    fn bounded_output_never_splits_multibyte_utf8_at_head_or_tail_cut() {
        for middle in ["", &"noise".repeat(2048)] {
            let raw = format!("123456✓{middle}✓FAIL\r\nDONE0\n");
            let bytes = raw.as_bytes();
            let mut parser = SentinelFramingParser::new("DONE")
                .unwrap()
                .with_limits(12, 5);
            let mut completion = None;
            for chunk in bytes.chunks(3) {
                assert!(parser.output().head_len() <= 13);
                assert!(parser.output().tail_len() <= 6);
                if let Some(c) = parser.feed(chunk).unwrap() {
                    completion = Some(c);
                }
            }
            assert_eq!(
                completion,
                Some(SentinelCompletion {
                    exit_code: 0,
                    working_directory: None,
                })
            );
            let snap = parser.finish();
            assert_eq!(snap.output, "123456");
            assert_eq!(snap.output_tail.as_deref(), Some("FAIL"));
            assert!(snap.truncated);
        }
    }

    #[test]
    fn bounded_output_small_limit_exact_boundary_cases() {
        let cases = [
            ("abc\n", "abc", None),
            ("abcd\n", "abcd", None),
            ("abcde\n", "ab", Some("de")),
            ("aé✓", "aé", Some("")),
            ("a\n\nbc\n", "a\n", Some("bc")),
        ];
        for (input, expected_head, expected_tail) in cases {
            let mut out = BoundedOutput::with_limits(4, 4096);
            out.push_bytes(input.as_bytes());
            let snap = out.finish();
            assert_eq!(snap.output, expected_head, "input={input:?}");
            assert_eq!(
                snap.output_tail.as_deref(),
                expected_tail,
                "input={input:?}"
            );
            assert_eq!(snap.truncated, expected_tail.is_some());
        }
    }

    #[test]
    fn sentinel_parser_handles_every_byte_split_and_unicode_cwd() {
        let raw = "café\r\n\r\n✓\rnext___DONE___7 C:\\Users\\café\\proj\r\n".as_bytes();
        for cut in 1..raw.len() {
            let mut parser = SentinelFramingParser::new("___DONE___").unwrap();
            assert_eq!(parser.feed(&raw[..cut]).unwrap(), None);
            assert_eq!(
                parser.feed(&raw[cut..]).unwrap(),
                Some(SentinelCompletion {
                    exit_code: 7,
                    working_directory: Some("C:\\Users\\café\\proj".into()),
                })
            );
            let snap = parser.finish();
            assert_eq!(snap.output, "café\n\n✓\nnext");
            assert!(!snap.truncated);
        }
    }

    #[test]
    fn sentinel_parser_ignores_shell_trace_echo_until_numeric_exit_arrives() {
        let trace = b"+ printf '%s%s %s\\n' ___DONE___ $? /tmp\n";
        let mut raw = trace.to_vec();
        raw.extend_from_slice(b"___DONE___0 C:\\Work\r\n");

        for cut in 0..raw.len() {
            let mut parser = SentinelFramingParser::new("___DONE___").unwrap();
            assert_eq!(parser.feed(&raw[..cut]).unwrap(), None);
            let completion = parser.feed(&raw[cut..]).unwrap();
            assert_eq!(
                completion,
                Some(SentinelCompletion {
                    exit_code: 0,
                    working_directory: Some("C:\\Work".into()),
                })
            );
            let snap = parser.finish();
            assert_eq!(snap.output, "+ printf '%s%s %s\\n' ___DONE___ $? /tmp");
        }
    }

    #[test]
    fn sentinel_parser_rejects_oversized_unterminated_completion_line() {
        let mut parser = SentinelFramingParser::new("___DONE___").unwrap();
        let mut payload = b"___DONE___0 ".to_vec();
        payload.resize(MAX_SENTINEL_LINE_BYTES + 128, b'A');
        let err = parser.feed(&payload).unwrap_err();
        assert_eq!(
            err,
            TerminalOutputError::SentinelLineTooLong {
                limit: MAX_SENTINEL_LINE_BYTES
            }
        );
    }

    #[test]
    fn bracketed_start_done_parser_strips_conpty_prompt_echo_and_vt_sequences() {
        let env = build_powershell_envelope_with_token("Write-Output 'hello'", "abc123");
        // Verify echoed script NEVER contains the contiguous raw start or done markers.
        assert!(!env.script.contains(&env.start_marker));
        assert!(!env.script.contains(&env.done_marker));

        let mut parser =
            SentinelFramingParser::with_start_marker(&env.start_marker, &env.done_marker)
                .unwrap()
                .with_vt_filter(VtFilterMode::ConPtyLineAware);

        // Simulate ConPTY echoing prompt, VT title/color sequences, and the command line itself.
        let simulated = format!(
            "\x1b]0;Windows PowerShell\x07\x1b[?25lPS C:\\> {}\x1b[1;32m{}\x1b[0m\r\nhello world\r\n{}0 C:\\Dev\\SkyStrike\r\nPS C:\\Dev\\SkyStrike> ",
            env.script, env.start_marker, env.done_marker
        );

        let mut completion = None;
        for chunk in simulated.as_bytes().chunks(7) {
            if let Some(c) = parser.feed(chunk).unwrap() {
                completion = Some(c);
                break;
            }
        }
        assert_eq!(
            completion,
            Some(SentinelCompletion {
                exit_code: 0,
                working_directory: Some("C:\\Dev\\SkyStrike".into()),
            })
        );
        let snap = parser.finish();
        assert_eq!(snap.output, "hello world");
    }

    #[test]
    fn powershell_cd_command_escapes_single_quotes_and_uses_literal_path() {
        assert_eq!(
            build_powershell_cd_command(r"C:\Users\Neil's Room\[proj]"),
            r"Set-Location -LiteralPath 'C:\Users\Neil''s Room\[proj]'"
        );
    }

    #[test]
    fn generate_uuid_hex_produces_unique_v4_hex_tokens() {
        let a = generate_uuid_hex();
        let b = generate_uuid_hex();
        assert_eq!(a.len(), 32);
        assert_eq!(b.len(), 32);
        assert_ne!(a, b);
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(&a[12..13], "4");
    }

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn strip_ansi_vt_removes_csi_osc_and_dcs_sequences() {
        let raw = "\x1b]0;Title\x07\x1b[31mred\x1b[0m \x1bPignored\x1b\\plain\x1b(B!";
        assert_eq!(strip_ansi_vt(raw), "red plain!");
    }
}
