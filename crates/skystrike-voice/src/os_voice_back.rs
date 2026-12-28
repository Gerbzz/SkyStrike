//! Low-latency pure-Rust spoken voice-back controller for SkyStrike (`os_voice_back`).
//!
//! Combines native Windows SAPI5 (`Win32::Media::Speech::ISpVoice` + `ISpStream`) and WinRT
//! OneCore (`Windows::Media::SpeechSynthesis::SpeechSynthesizer`) synthesis with:
//! - **Speech text sanitizer**: enforces `<= 2` crisp spoken sentences while stripping fenced
//!   code blocks, inline code syntax, Markdown formatting, HTML/autolink tags, URLs, Windows &
//!   POSIX file paths, and raw pixel coordinates.
//! - **`< 30 ms` instant barge-in interrupt**: lock-free generation invalidation, immediate
//!   oneshot waiter wake, Win32 manual-reset `SetEvent` SAPI5 `SPF_PURGEBEFORESPEAK` cancellation,
//!   WASAPI hardware buffer flush, and single-frame (`16–20 ms`) `PlaybackMatch` +
//!   `EarshotNeuralVad` + OpenSky impulsive-click-guarded live mic barge-in detection.
//! - **`320 ms` post-speech echo suppression window**: suppresses trailing loudspeaker/room
//!   reverberation tails and short 1–3 word trailing STT echo fragments for `320 ms` after
//!   playback ends while always passing high-priority spoken `"stop"` / `"yes"` barge-in tokens.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use crate::VoiceError;

use crate::echo::{PlaybackMatch, TranscriptEcho};
use crate::neural_vad::EarshotNeuralVad;
use crate::tts::TtsVoiceInfo;
use crate::wasapi::WasapiRenderStream;

use crate::tts::enumerate_tts_voices;
use crate::vad::chunk_rms_dbfs;
use crate::wasapi::resample_mono_i16;

/// Maximum number of crisp spoken sentences emitted by [`SpeechTextSanitizer`].
pub const MAX_SPOKEN_SENTENCES: usize = 2;

/// Default total character ceiling for a sanitized spoken reply (`<= 2` crisp sentences).
pub const DEFAULT_MAX_SPOKEN_CHARS: usize = 260;

/// Default per-sentence word ceiling before crisp clause/word truncation.
pub const DEFAULT_MAX_WORDS_PER_SENTENCE: usize = 28;

/// Strict real-time latency ceiling (`30 ms`) for instant barge-in interruption.
pub const BARGE_IN_DEADLINE_MS: u64 = 30;

/// Post-speech acoustic & transcript echo suppression window (`320 ms`).
pub const POST_SPEECH_ECHO_SUPPRESSION_MS: u64 = 320;

/// Post-speech echo suppression window in seconds (`0.320 s`).
pub const POST_SPEECH_ECHO_SUPPRESSION_SECS: f64 = 0.320;

/// Canonical reference PCM16 sample rate (`24 kHz`) shared with [`PlaybackMatch`].
pub const VOICE_BACK_SAMPLE_RATE_HZ: u32 = 24_000;

/// OpenSky baseline audible sample amplitude (`380` in PCM16 -> `380^2 = 144_400` power).
const AUDIBLE_AMP_I16: i32 = 380;
const AUDIBLE_POWER: f64 = (AUDIBLE_AMP_I16 as f64) * (AUDIBLE_AMP_I16 as f64);
const CLEAR_SPEECH_CAP_POWER: f64 = 4096.0 * 4096.0;

/// Internal sentinel token marking where a URL or file path was stripped so stranded
/// prepositions (`"Saved screenshot to <path>."` -> `"Saved screenshot."`) clean up naturally.
const STRIPPED_OBJECT_MARKER: &str = "\u{FFF9}STRIPPED\u{FFFB}";

// ============================================================================
// 1. Speech Text Sanitizer (<= 2 crisp sentences, strips markdown/URLs/paths)
// ============================================================================

/// Configuration for [`SpeechTextSanitizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechSanitizerConfig {
    pub max_sentences: usize,
    pub max_chars: usize,
    pub max_words_per_sentence: usize,
    pub strip_markdown: bool,
    pub strip_urls: bool,
    pub strip_paths: bool,
    pub strip_coordinates: bool,
}

impl Default for SpeechSanitizerConfig {
    fn default() -> Self {
        Self {
            max_sentences: MAX_SPOKEN_SENTENCES,
            max_chars: DEFAULT_MAX_SPOKEN_CHARS,
            max_words_per_sentence: DEFAULT_MAX_WORDS_PER_SENTENCE,
            strip_markdown: true,
            strip_urls: true,
            strip_paths: true,
            strip_coordinates: true,
        }
    }
}

/// Sanitized spoken reply alongside diagnostic counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizedSpeech {
    /// Final crisp spoken text (`<= 2` sentences, ready for WinRT / SAPI5 synthesis).
    pub text: String,
    /// Individual crisp sentences (`sentences.len() <= config.max_sentences`).
    pub sentences: Vec<String>,
    /// Number of spoken sentences kept.
    pub sentence_count: usize,
    /// Whether any Markdown formatting, code blocks, or HTML tags were stripped.
    pub stripped_markdown: bool,
    /// Count of URLs / autolinks stripped from the input.
    pub stripped_urls: usize,
    /// Count of Windows or POSIX file paths stripped from the input.
    pub stripped_paths: usize,
    /// Whether extra sentences or excessive words/characters were truncated.
    pub truncated: bool,
}

impl SanitizedSpeech {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

/// Pure-Rust speech text sanitizer turning verbose LLM / desktop status replies into
/// `<= 2` natural, crisp spoken sentences free of Markdown, URLs, and file paths.
#[derive(Debug, Clone, Default)]
pub struct SpeechTextSanitizer {
    config: SpeechSanitizerConfig,
}

impl SpeechTextSanitizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: SpeechSanitizerConfig) -> Self {
        Self {
            config: SpeechSanitizerConfig {
                max_sentences: config.max_sentences.max(1),
                max_chars: config.max_chars.max(24),
                max_words_per_sentence: config.max_words_per_sentence.max(4),
                ..config
            },
        }
    }

    pub fn config(&self) -> &SpeechSanitizerConfig {
        &self.config
    }

    /// Sanitizes `raw` into `<= max_sentences` crisp spoken sentences.
    pub fn sanitize(&self, raw: &str) -> SanitizedSpeech {
        let mut stats = SanitizeStats::default();
        if raw.trim().is_empty() {
            return SanitizedSpeech::default();
        }

        let normalized: std::borrow::Cow<'_, str> = if raw.contains('\r') {
            std::borrow::Cow::Owned(raw.replace("\r\n", "\n").replace('\r', "\n"))
        } else {
            std::borrow::Cow::Borrowed(raw)
        };

        // Pass 1: Strip fenced code blocks (` ```...``` ` and `~~~...~~~`) and HTML comments/tags.
        let after_blocks: std::borrow::Cow<'_, str> = if self.config.strip_markdown {
            let no_fences = strip_fenced_code_blocks(&normalized, &mut stats);
            std::borrow::Cow::Owned(strip_html_and_autolinks(
                &no_fences,
                self.config.strip_urls,
                self.config.strip_paths,
                &mut stats,
            ))
        } else {
            normalized
        };

        // Pass 2: Line-level Markdown headings, blockquotes, lists, rules, and UI status dots.
        let line_joined = normalize_markdown_lines(&after_blocks, &self.config, &mut stats);

        // Pass 3: Inline Markdown images, links, and inline backtick code spans.
        let after_inline = strip_inline_links_and_code(&line_joined, &self.config, &mut stats);

        // Pass 4: Strip quoted & unquoted URLs and Windows/POSIX file paths.
        let after_tokens = strip_urls_and_paths_in_text(&after_inline, &self.config, &mut stats);

        // Pass 5: Unwrap remaining Markdown emphasis (`**`, `*`, `__`, `_`, `~~`) & coordinates.
        let after_emphasis = if self.config.strip_markdown {
            unwrap_markdown_emphasis(&after_tokens, &mut stats)
        } else {
            after_tokens
        };

        let after_coords = if self.config.strip_coordinates {
            strip_coordinate_annotations(&after_emphasis)
        } else {
            after_emphasis
        };

        // Pass 6: Resolve stripped-object markers (cleaning stranded prepositions & empty brackets)
        // and normalize whitespace/punctuation.
        let cleaned = finalize_clean_prose(&after_coords);
        if cleaned.is_empty() {
            return SanitizedSpeech {
                stripped_markdown: stats.stripped_markdown,
                stripped_urls: stats.stripped_urls,
                stripped_paths: stats.stripped_paths,
                ..SanitizedSpeech::default()
            };
        }

        // Pass 7: Segment into crisp sentences and enforce `<= max_sentences` + word/char caps.
        let all_sentences = split_crisp_sentences(&cleaned);
        let mut truncated = all_sentences.len() > self.config.max_sentences;
        let mut kept = Vec::with_capacity(self.config.max_sentences);
        let mut total_chars = 0usize;

        for raw_sentence in all_sentences.into_iter().take(self.config.max_sentences) {
            let remaining_budget = self.config.max_chars.saturating_sub(total_chars);
            if remaining_budget < 8 {
                truncated = true;
                break;
            }
            let (crisp, was_cut) = clamp_sentence_budget(
                &raw_sentence,
                self.config.max_words_per_sentence,
                remaining_budget,
            );
            if was_cut {
                truncated = true;
            }
            if !crisp.is_empty() {
                if !kept.is_empty() {
                    total_chars += 1; // Separating space
                }
                total_chars += crisp.chars().count();
                kept.push(crisp);
            }
        }

        let text = kept.join(" ");
        let sentence_count = kept.len();
        SanitizedSpeech {
            text,
            sentences: kept,
            sentence_count,
            stripped_markdown: stats.stripped_markdown,
            stripped_urls: stats.stripped_urls,
            stripped_paths: stats.stripped_paths,
            truncated,
        }
    }
}

/// Sanitizes `raw` using the default SkyStrike voice-back rules (`<= 2` crisp sentences,
/// strips Markdown, URLs, file paths, and screen coordinates).
pub fn sanitize_speech_text(raw: &str) -> String {
    SpeechTextSanitizer::new().sanitize(raw).text
}

/// Sanitizes `raw` using default rules and returns full [`SanitizedSpeech`] diagnostics.
pub fn sanitize_speech_detailed(raw: &str) -> SanitizedSpeech {
    SpeechTextSanitizer::new().sanitize(raw)
}

#[derive(Debug, Default)]
struct SanitizeStats {
    stripped_markdown: bool,
    stripped_urls: usize,
    stripped_paths: usize,
}

fn strip_fenced_code_blocks(input: &str, stats: &mut SanitizeStats) -> String {
    let mut out = String::with_capacity(input.len());
    let mut active_fence: Option<(char, usize)> = None;

    for line in input.split('\n') {
        let trimmed = line.trim_start();
        if let Some((fence_ch, min_len)) = active_fence {
            let count = trimmed.chars().take_while(|&c| c == fence_ch).count();
            let rest = trimmed[count * fence_ch.len_utf8()..].trim();
            if count >= min_len && rest.is_empty() {
                active_fence = None;
            }
            continue;
        }

        let backticks = trimmed.chars().take_while(|&c| c == '`').count();
        let tildes = trimmed.chars().take_while(|&c| c == '~').count();
        if backticks >= 3 {
            // Single-line triple-backtick span vs multi-line fenced block:
            let after_open = &trimmed[backticks..];
            if let Some(close_idx) = after_open.find("```") {
                stats.stripped_markdown = true;
                let tail = &after_open[close_idx + 3..];
                let before_len = line.len() - trimmed.len();
                out.push_str(&line[..before_len]);
                out.push(' ');
                out.push_str(tail);
                out.push('\n');
            } else {
                stats.stripped_markdown = true;
                active_fence = Some(('`', backticks));
                out.push('\n');
            }
        } else if tildes >= 3 {
            stats.stripped_markdown = true;
            active_fence = Some(('~', tildes));
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn strip_html_and_autolinks(
    input: &str,
    strip_urls: bool,
    strip_paths: bool,
    stats: &mut SanitizeStats,
) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while i < input.len() {
        if bytes[i] == b'<' {
            let rest = &input[i..];
            if rest.starts_with("<!--") {
                stats.stripped_markdown = true;
                if let Some(end) = rest.find("-->") {
                    i += end + 3;
                } else {
                    break;
                }
                out.push(' ');
                continue;
            }

            if let Some(close) = rest[..rest.len().min(512)].find('>') {
                let inner = &rest[1..close];
                if !inner.contains('\n') && !inner.contains('<') {
                    let inner_trim = inner.trim();
                    if strip_urls && is_url_token(inner_trim) {
                        stats.stripped_markdown = true;
                        stats.stripped_urls += 1;
                        out.push(' ');
                        out.push_str(STRIPPED_OBJECT_MARKER);
                        out.push(' ');
                        i += close + 1;
                        continue;
                    }
                    if strip_paths && is_file_path_token(inner_trim) {
                        stats.stripped_markdown = true;
                        stats.stripped_paths += 1;
                        out.push(' ');
                        out.push_str(STRIPPED_OBJECT_MARKER);
                        out.push(' ');
                        i += close + 1;
                        continue;
                    }
                    if is_probable_html_tag(inner_trim) {
                        stats.stripped_markdown = true;
                        out.push(' ');
                        i += close + 1;
                        continue;
                    }
                }
            }
        }

        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_probable_html_tag(inner: &str) -> bool {
    if inner.is_empty() {
        return false;
    }
    let body = inner.strip_prefix('/').unwrap_or(inner);
    let body = body.strip_suffix('/').unwrap_or(body).trim();
    let Some(&first) = body.as_bytes().first() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let tag_len = body
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b':')
        .count();
    if tag_len == 0 || tag_len > 32 {
        return false;
    }
    let tag_name = &body[..tag_len];
    let remainder = &body[tag_len..];
    remainder.is_empty()
        || remainder.starts_with(char::is_whitespace)
            && (remainder.contains('=') || tag_name.eq_ignore_ascii_case("br"))
}

fn normalize_markdown_lines(
    input: &str,
    config: &SpeechSanitizerConfig,
    stats: &mut SanitizeStats,
) -> String {
    let mut segments: Vec<String> = Vec::new();

    for raw_line in input.split('\n') {
        let mut line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if config.strip_markdown {
            // Skip Markdown reference link definitions: `[id]: https://...`
            if is_markdown_ref_definition(line) {
                stats.stripped_markdown = true;
                if config.strip_urls
                    && line
                        .split_whitespace()
                        .skip(1)
                        .any(|tok| is_url_token(tok.trim_matches(|c| c == '<' || c == '>')))
                {
                    stats.stripped_urls += 1;
                }
                continue;
            }

            // Skip horizontal rules (`---`, `***`, `___`) and Markdown table delimiter rows.
            if is_horizontal_rule_or_table_sep(line) {
                stats.stripped_markdown = true;
                continue;
            }

            // Strip leading blockquote markers (`> `).
            while let Some(rest) = line.strip_prefix('>') {
                stats.stripped_markdown = true;
                line = rest.trim_start();
            }

            // Strip leading ATX headings (`# ` .. `###### `) and trailing `#` runs.
            let hashes = line.chars().take_while(|&c| c == '#').count();
            if (1..=6).contains(&hashes) {
                let after = &line[hashes..];
                if after.is_empty() || after.starts_with(char::is_whitespace) {
                    stats.stripped_markdown = true;
                    line = after.trim().trim_end_matches('#').trim();
                }
            }

            // Strip unordered list bullets (`- `, `* `, `+ `, `• `) and task checkboxes.
            if let Some(after_bullet) = strip_list_prefix(line) {
                stats.stripped_markdown = true;
                line = after_bullet;
            }

            // Strip Markdown table cell pipes (`| col1 | col2 |`).
            if line.contains('|') && (line.starts_with('|') || line.ends_with('|')) {
                stats.stripped_markdown = true;
                let cells: Vec<&str> = line
                    .trim_matches('|')
                    .split('|')
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .collect();
                let joined = cells.join(", ");
                if !joined.is_empty() {
                    segments.push(ensure_line_boundary_period(&joined));
                }
                continue;
            }
        }

        if line.is_empty() {
            continue;
        }

        // Convert UI middle-dot status separators ("Marked · Save") into crisp sentence breaks.
        let normalized_dots = line.replace(" · ", ". ").replace('·', " ");
        let trimmed = normalized_dots.trim();
        if !trimmed.is_empty() {
            segments.push(ensure_line_boundary_period(trimmed));
        }
    }

    segments.join(" ")
}

fn ensure_line_boundary_period(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let last = trimmed.chars().last().unwrap_or('.');
    if matches!(last, '.' | '!' | '?' | '。' | '！' | '？' | ':' | ';') {
        trimmed.to_string()
    } else {
        format!("{trimmed}.")
    }
}

fn is_markdown_ref_definition(line: &str) -> bool {
    let Some(rest) = line.strip_prefix('[') else {
        return false;
    };
    let Some(close_idx) = rest.find("]:") else {
        return false;
    };
    close_idx > 0
        && close_idx <= 64
        && !rest[..close_idx].contains('[')
        && rest[close_idx + 2..].starts_with(char::is_whitespace)
}

fn is_horizontal_rule_or_table_sep(line: &str) -> bool {
    let mut non_ws_count = 0usize;
    let mut all_dash = true;
    let mut all_star = true;
    let mut all_under = true;
    let mut all_table = true;
    let mut has_pipe = false;
    let mut has_dash = false;

    for c in line.chars() {
        if c.is_whitespace() {
            continue;
        }
        non_ws_count += 1;
        if c != '-' {
            all_dash = false;
        }
        if c != '*' {
            all_star = false;
        }
        if c != '_' {
            all_under = false;
        }
        match c {
            '|' => has_pipe = true,
            '-' => has_dash = true,
            ':' => {}
            _ => all_table = false,
        }
    }
    if non_ws_count >= 3 && (all_dash || all_star || all_under) {
        return true;
    }
    has_pipe && has_dash && all_table
}

fn strip_list_prefix(line: &str) -> Option<&str> {
    let mut rest = None;
    for prefix in ["- ", "* ", "+ ", "• ", "◦ ", "▪ "] {
        if let Some(after) = line.strip_prefix(prefix) {
            rest = Some(after.trim_start());
            break;
        }
    }
    if rest.is_none() {
        let digits = line.chars().take_while(|c| c.is_ascii_digit()).count();
        if (1..=4).contains(&digits) {
            let after_digits = &line[digits..];
            if let Some(after_sep) = after_digits
                .strip_prefix(". ")
                .or_else(|| after_digits.strip_prefix(") "))
            {
                rest = Some(after_sep.trim_start());
            }
        }
    }
    if let Some(mut candidate) = rest {
        for checkbox in ["[ ] ", "[x] ", "[X] "] {
            if let Some(after_box) = candidate.strip_prefix(checkbox) {
                candidate = after_box.trim_start();
                break;
            }
        }
        return Some(candidate);
    }
    None
}

fn strip_inline_links_and_code(
    input: &str,
    config: &SpeechSanitizerConfig,
    stats: &mut SanitizeStats,
) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while i < input.len() {
        // Inline code spans: `` `...` `` or `` ``...`` ``
        if config.strip_markdown && bytes[i] == b'`' {
            let tick_len = input[i..].chars().take_while(|&c| c == '`').count();
            let fence = &input[i..i + tick_len];
            let after_open = &input[i + tick_len..];
            if let Some(close_rel) = after_open.find(fence) {
                stats.stripped_markdown = true;
                let inner = after_open[..close_rel].trim();
                if config.strip_urls && is_url_token(inner) {
                    stats.stripped_urls += 1;
                    push_stripped_marker(&mut out);
                } else if config.strip_paths
                    && (is_file_path_token(inner) || is_windows_spaced_path(inner))
                {
                    stats.stripped_paths += 1;
                    push_stripped_marker(&mut out);
                } else if !is_code_or_cli_syntax(inner) {
                    out.push_str(inner);
                } else {
                    push_stripped_marker(&mut out);
                }
                i += tick_len + close_rel + tick_len;
                continue;
            }
        }

        // Markdown images: `![alt](target)`
        if config.strip_markdown
            && input[i..].starts_with("![")
            && let Some((_alt, target, consumed)) = parse_markdown_link(&input[i + 1..])
        {
            stats.stripped_markdown = true;
            account_link_target(target, config, stats);
            out.push(' ');
            i += 1 + consumed;
            continue;
        }

        // Markdown links: `[label](target)` or `[label][ref]`
        if config.strip_markdown && bytes[i] == b'[' {
            if let Some((label, target, consumed)) = parse_markdown_link(&input[i..]) {
                stats.stripped_markdown = true;
                account_link_target(target, config, stats);
                let clean_label = label.trim().trim_matches('`').trim();
                if (config.strip_urls && is_url_token(clean_label))
                    || (config.strip_paths
                        && (is_file_path_token(clean_label) || is_windows_spaced_path(clean_label)))
                {
                    push_stripped_marker(&mut out);
                } else if !clean_label.is_empty() {
                    out.push_str(clean_label);
                }
                i += consumed;
                continue;
            }
            if let Some((label, consumed)) = parse_markdown_ref_link(&input[i..]) {
                stats.stripped_markdown = true;
                out.push_str(label.trim());
                i += consumed;
                continue;
            }
        }

        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn push_stripped_marker(out: &mut String) {
    out.push(' ');
    out.push_str(STRIPPED_OBJECT_MARKER);
    out.push(' ');
}

fn account_link_target(target: &str, config: &SpeechSanitizerConfig, stats: &mut SanitizeStats) {
    let t = target
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c| c == '<' || c == '>' || c == '"' || c == '\'');
    if config.strip_urls && is_url_token(t) {
        stats.stripped_urls += 1;
    } else if config.strip_paths && is_file_path_token(t) {
        stats.stripped_paths += 1;
    }
}

fn parse_markdown_link(s: &str) -> Option<(&str, &str, usize)> {
    if !s.starts_with('[') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut close_bracket = None;
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\\' => idx += 1,
            b'[' => depth += 1,
            b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_bracket = Some(idx);
                    break;
                }
            }
            b'\n' => return None,
            _ => {}
        }
        idx += 1;
    }
    let close_b = close_bracket?;
    if bytes.get(close_b + 1).copied() != Some(b'(') {
        return None;
    }
    let mut paren_depth = 0usize;
    let mut j = close_b + 1;
    while j < bytes.len() {
        match bytes[j] {
            b'\\' => j += 1,
            b'(' => paren_depth += 1,
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                if paren_depth == 0 {
                    let label = &s[1..close_b];
                    let target = &s[close_b + 2..j];
                    return Some((label, target, j + 1));
                }
            }
            b'\n' => return None,
            _ => {}
        }
        j += 1;
    }
    None
}

fn parse_markdown_ref_link(s: &str) -> Option<(&str, usize)> {
    if !s.starts_with('[') {
        return None;
    }
    let close_b = s[1..].find(']').map(|k| k + 1)?;
    if s[1..close_b].contains('\n') {
        return None;
    }
    let after = &s[close_b + 1..];
    if !after.starts_with('[') {
        return None;
    }
    let close_ref = after[1..].find(']').map(|k| k + 1)?;
    if after[1..close_ref].contains('\n') {
        return None;
    }
    Some((&s[1..close_b], close_b + 1 + close_ref + 1))
}

fn is_code_or_cli_syntax(inner: &str) -> bool {
    if inner.is_empty() {
        return true;
    }
    if inner.starts_with('-') && inner.len() > 1 {
        return true;
    }
    if inner.contains("::")
        || inner.contains("->")
        || inner.contains("=>")
        || inner.contains('{')
        || inner.contains('}')
        || inner.contains(';')
        || inner.contains('=')
        || inner.contains('$')
        || inner.contains('_')
        || (inner.contains('(') && inner.contains(')'))
    {
        return true;
    }
    false
}

fn strip_urls_and_paths_in_text(
    input: &str,
    config: &SpeechSanitizerConfig,
    stats: &mut SanitizeStats,
) -> String {
    if !config.strip_urls && !config.strip_paths {
        return input.to_string();
    }

    // First strip double-quoted URLs or spaced file paths like `"C:\Program Files\App\app.exe"`.
    let unquoted_pass = strip_quoted_urls_and_paths(input, config, stats);

    let tokens: Vec<&str> = unquoted_pass.split_whitespace().collect();
    let mut out_tokens: Vec<String> = Vec::with_capacity(tokens.len());
    let mut idx = 0usize;

    while idx < tokens.len() {
        let tok = tokens[idx];
        if tok == STRIPPED_OBJECT_MARKER {
            out_tokens.push(tok.to_string());
            idx += 1;
            continue;
        }

        let (lead, core, trail) = peel_affix_punctuation(tok);

        // URL check (`https://...`, `file:///...`, `www....`, `mailto:...`).
        if config.strip_urls && is_url_token(core) {
            stats.stripped_urls += 1;
            // Note: `file://` URIs are URLs wrapping local paths; counted once cleanly.
            emit_stripped_with_affixes(&mut out_tokens, lead, trail);
            idx += 1;
            continue;
        }

        // Spaced Windows drive or UNC path check (`C:\Users\Neil's Room\.cargo\bin\rustfmt.exe`
        // or `C:\Program Files (x86)\Microsoft\Edge\msedge.exe`).
        if config.strip_paths && is_windows_root_start(core) {
            let mut end_idx = idx;
            let mut final_trail = trail;
            while end_idx + 1 < tokens.len() {
                let next_core = peel_affix_punctuation(tokens[end_idx + 1]).1;
                let next2_has_sep = end_idx + 2 < tokens.len()
                    && token_continues_windows_path(peel_affix_punctuation(tokens[end_idx + 2]).1);
                if token_continues_windows_path(next_core)
                    || (!is_english_stop_preposition(next_core) && next2_has_sep)
                {
                    end_idx += 1;
                    final_trail = peel_affix_punctuation(tokens[end_idx]).2;
                } else {
                    break;
                }
            }
            stats.stripped_paths += 1;
            emit_stripped_with_affixes(&mut out_tokens, lead, final_trail);
            idx = end_idx + 1;
            continue;
        }

        // Single-token Windows or POSIX file path check.
        if config.strip_paths && is_file_path_token(core) {
            stats.stripped_paths += 1;
            emit_stripped_with_affixes(&mut out_tokens, lead, trail);
            idx += 1;
            continue;
        }

        out_tokens.push(tok.to_string());
        idx += 1;
    }

    out_tokens.join(" ")
}

fn strip_quoted_urls_and_paths(
    input: &str,
    config: &SpeechSanitizerConfig,
    stats: &mut SanitizeStats,
) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while i < input.len() {
        if bytes[i] == b'"'
            && let Some(close_rel) = input[i + 1..].find('"')
            && close_rel <= 300
            && !input[i + 1..i + 1 + close_rel].contains('\n')
        {
            let inner = input[i + 1..i + 1 + close_rel].trim();
            if config.strip_urls && is_url_token(inner) {
                stats.stripped_urls += 1;
                push_stripped_marker(&mut out);
                i += close_rel + 2;
                continue;
            }
            if config.strip_paths && (is_file_path_token(inner) || is_windows_spaced_path(inner)) {
                stats.stripped_paths += 1;
                push_stripped_marker(&mut out);
                i += close_rel + 2;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn emit_stripped_with_affixes(out_tokens: &mut Vec<String>, lead: &str, trail: &str) {
    let mut piece = String::new();
    if !lead.is_empty() {
        piece.push_str(lead);
    }
    piece.push_str(STRIPPED_OBJECT_MARKER);
    if !trail.is_empty() {
        piece.push_str(trail);
    }
    out_tokens.push(piece);
}

fn peel_affix_punctuation(tok: &str) -> (&str, &str, &str) {
    let is_lead = |c: char| matches!(c, '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '<');
    let is_trail = |c: char| {
        matches!(
            c,
            '.' | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | ')'
                | ']'
                | '}'
                | '"'
                | '\''
                | '”'
                | '’'
                | '>'
                | '。'
                | '！'
                | '？'
        )
    };

    let mut start = 0usize;
    for ch in tok.chars() {
        if is_lead(ch) {
            start += ch.len_utf8();
        } else {
            break;
        }
    }

    let mut end = tok.len();
    // Preserve balanced parens inside Wikipedia-style URLs or `(x86)` paths!
    let open_parens = tok[start..].chars().filter(|&c| c == '(').count();
    let mut close_parens_total = tok[start..].chars().filter(|&c| c == ')').count();

    for ch in tok[start..].chars().rev() {
        if ch == ')' && close_parens_total <= open_parens {
            break;
        }
        if is_trail(ch) {
            if ch == ')' {
                close_parens_total = close_parens_total.saturating_sub(1);
            }
            end -= ch.len_utf8();
        } else {
            break;
        }
    }

    (&tok[..start], &tok[start..end], &tok[end..])
}

#[inline]
fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

fn is_url_token(s: &str) -> bool {
    if s.len() < 5 || s.contains(char::is_whitespace) {
        return false;
    }
    for scheme in [
        "https://", "http://", "file://", "ftp://", "ftps://", "ws://", "wss://", "mailto:",
    ] {
        if s.len() > scheme.len() && starts_with_ignore_ascii_case(s, scheme) {
            return true;
        }
    }
    s.len() > 6 && starts_with_ignore_ascii_case(s, "www.") && s[4..].contains('.')
}

fn is_windows_root_start(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
    {
        return true;
    }
    if s.starts_with("\\\\") && s.len() > 3 {
        return true;
    }
    if let Some(rest) = s.strip_prefix('%')
        && let Some(end_pct) = rest.find('%')
    {
        let after = &rest[1 + end_pct..];
        if after.starts_with('\\') || after.starts_with('/') {
            return true;
        }
    }
    false
}

fn token_continues_windows_path(s: &str) -> bool {
    if s.is_empty() || is_url_token(s) {
        return false;
    }
    s.contains('\\')
}

fn is_english_stop_preposition(s: &str) -> bool {
    const PREPS: &[&str] = &[
        "in", "on", "at", "to", "from", "into", "with", "and", "or", "then", "for",
    ];
    PREPS.iter().any(|p| s.eq_ignore_ascii_case(p))
}

fn is_windows_spaced_path(s: &str) -> bool {
    if is_windows_root_start(s) {
        return true;
    }
    if s.starts_with('/') && s.matches('/').count() >= 2 {
        return has_known_unix_root(s) || has_known_file_extension(s);
    }
    false
}

fn is_file_path_token(s: &str) -> bool {
    if s.len() < 2 || is_url_token(s) {
        return false;
    }
    if is_windows_root_start(s) {
        return true;
    }
    // Home or explicit relative directory prefixes (`~/...`, `./...`, `../...`, `.\...`, `..\...`).
    for prefix in ["~/", "~\\", "./", ".\\", "../", "..\\"] {
        if s.starts_with(prefix) && s.len() > prefix.len() {
            return true;
        }
    }
    // Backslash-separated path (`crates\skystrike-voice\src\lib.rs` or `bin\app.exe`).
    if s.contains('\\') {
        let mut count = 0usize;
        let mut all_valid = true;
        for p in s.split('\\').filter(|p| !p.is_empty()) {
            count += 1;
            if !p.chars().any(|c| c.is_alphanumeric() || c == '.') {
                all_valid = false;
                break;
            }
        }
        if count >= 2 && all_valid {
            return true;
        }
    }
    // Leading `/` Unix path (`/usr/local/bin`, `/etc/hosts`, `/tmp/out.wav`).
    if s.starts_with('/') && !s.starts_with("//") {
        let slash_count = s.matches('/').count();
        if has_known_unix_root(s) || slash_count >= 2 || has_known_file_extension(s) {
            return true;
        }
    }
    // Relative forward-slash path (`crates/skystrike-voice/src/os_voice_back.rs` or `src/lib.rs`),
    // carefully preserving normal prose ratios/pairs like `yes/no`, `Guide/Drive`, `24/7`, `on/off`.
    if s.contains('/') && !s.starts_with('/') && !s.ends_with('/') {
        let mut count = 0usize;
        let mut has_path_char = false;
        let mut last = "";
        for p in s.split('/') {
            if p.is_empty() {
                return false;
            }
            count += 1;
            if !has_path_char && (p.contains('-') || p.contains('_') || p.contains('.')) {
                has_path_char = true;
            }
            last = p;
        }
        if count >= 3 && (has_known_file_extension(s) || has_path_char) {
            return true;
        }
        if count >= 2 && has_known_file_extension(last) {
            return true;
        }
    }
    false
}

fn has_known_unix_root(s: &str) -> bool {
    for root in [
        "/usr/",
        "/etc/",
        "/var/",
        "/tmp/",
        "/opt/",
        "/home/",
        "/root/",
        "/bin/",
        "/sbin/",
        "/lib/",
        "/dev/",
        "/proc/",
        "/sys/",
        "/mnt/",
        "/Users/",
        "/Applications/",
        "/Library/",
        "/Volumes/",
    ] {
        if s.starts_with(root) {
            return true;
        }
    }
    false
}

fn has_known_file_extension(s: &str) -> bool {
    let last_seg = s.rsplit(['/', '\\']).next().unwrap_or(s);
    let Some((_, ext)) = last_seg.rsplit_once('.') else {
        return false;
    };
    if ext.is_empty() || ext.len() > 5 || !ext.is_ascii() {
        return false;
    }
    let mut lower = [0u8; 5];
    for (dst, &src) in lower.iter_mut().zip(ext.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    matches!(
        &lower[..ext.len()],
        b"rs"
            | b"toml"
            | b"lock"
            | b"js"
            | b"mjs"
            | b"cjs"
            | b"ts"
            | b"tsx"
            | b"jsx"
            | b"py"
            | b"swift"
            | b"go"
            | b"c"
            | b"cc"
            | b"cpp"
            | b"h"
            | b"hpp"
            | b"cs"
            | b"java"
            | b"json"
            | b"yaml"
            | b"yml"
            | b"xml"
            | b"html"
            | b"htm"
            | b"css"
            | b"md"
            | b"txt"
            | b"log"
            | b"csv"
            | b"pdf"
            | b"doc"
            | b"docx"
            | b"xls"
            | b"xlsx"
            | b"png"
            | b"jpg"
            | b"jpeg"
            | b"webp"
            | b"gif"
            | b"svg"
            | b"ico"
            | b"wav"
            | b"mp3"
            | b"ogg"
            | b"opus"
            | b"flac"
            | b"mp4"
            | b"webm"
            | b"exe"
            | b"dll"
            | b"msi"
            | b"sys"
            | b"onnx"
            | b"bin"
            | b"gguf"
            | b"ps1"
            | b"cmd"
            | b"bat"
            | b"sh"
            | b"zip"
            | b"tar"
            | b"gz"
            | b"xz"
    )
}

fn unwrap_markdown_emphasis(input: &str, stats: &mut SanitizeStats) -> String {
    let mut s = input.to_string();
    for marker in ["***", "**", "___", "__", "~~"] {
        if s.contains(marker) {
            stats.stripped_markdown = true;
            s = s.replace(marker, "");
        }
    }

    // Single `*emphasis*` and word-boundary `_emphasis_`:
    if s.contains('*') {
        s = strip_paired_single_delim(&s, '*', false, stats);
    }
    if s.contains('_') {
        s = strip_paired_single_delim(&s, '_', true, stats);
    }
    s
}

fn strip_paired_single_delim(
    input: &str,
    delim: char,
    require_word_boundary: bool,
    stats: &mut SanitizeStats,
) -> String {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut skip = vec![false; chars.len()];
    let mut open_idx: Option<usize> = None;

    for k in 0..chars.len() {
        if chars[k].1 != delim {
            continue;
        }
        let prev = if k > 0 { Some(chars[k - 1].1) } else { None };
        let next = if k + 1 < chars.len() {
            Some(chars[k + 1].1)
        } else {
            None
        };

        if let Some(open_k) = open_idx {
            let prev_is_nonspace = prev.is_some_and(|c| !c.is_whitespace());
            let boundary_ok = !require_word_boundary || next.is_none_or(|c| !c.is_alphanumeric());
            if k > open_k + 1 && prev_is_nonspace && boundary_ok {
                skip[open_k] = true;
                skip[k] = true;
                stats.stripped_markdown = true;
                open_idx = None;
                continue;
            }
        }

        let next_is_nonspace = next.is_some_and(|c| !c.is_whitespace() && c != delim);
        let boundary_ok = !require_word_boundary || prev.is_none_or(|c| !c.is_alphanumeric());
        if next_is_nonspace && boundary_ok {
            open_idx = Some(k);
        }
    }

    let mut out = String::with_capacity(input.len());
    for (k, &(_, ch)) in chars.iter().enumerate() {
        if !skip[k] {
            out.push(ch);
        }
    }
    out
}

/// Strips raw screen coordinates like `(x=420, y=310)`, `(420, 310)`, `[420, 310]`, or `x=420 y=310`
/// so spoken replies never read pixel coordinates aloud.
fn strip_coordinate_annotations(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while i < input.len() {
        if bytes[i] == b'(' || bytes[i] == b'[' {
            let close_ch = if bytes[i] == b'(' { ')' } else { ']' };
            if let Some(close_rel) = input[i + 1..].find(close_ch)
                && close_rel <= 40
            {
                let inner = input[i + 1..i + 1 + close_rel].trim();
                if is_coordinate_pair(inner) {
                    push_stripped_marker(&mut out);
                    i += close_rel + 2;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    // Also drop standalone `x=123` / `y=456` tokens.
    let mut final_out = String::with_capacity(out.len());
    for tok in out.split_whitespace() {
        if !final_out.is_empty() {
            final_out.push(' ');
        }
        let (lead, core, trail) = peel_affix_punctuation(tok);
        let is_xy = core.len() > 2
            && (starts_with_ignore_ascii_case(core, "x=")
                || starts_with_ignore_ascii_case(core, "y="))
            && core[2..]
                .trim_start_matches('-')
                .bytes()
                .all(|b| b.is_ascii_digit());
        if is_xy {
            final_out.push_str(lead);
            final_out.push_str(STRIPPED_OBJECT_MARKER);
            final_out.push_str(trail);
        } else {
            final_out.push_str(tok);
        }
    }
    final_out
}

fn is_coordinate_pair(inner: &str) -> bool {
    let mut count = 0usize;
    for part in inner
        .split([',', ';'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        count += 1;
        if count > 4 {
            return false;
        }
        let num = if starts_with_ignore_ascii_case(part, "x=")
            || starts_with_ignore_ascii_case(part, "y=")
            || starts_with_ignore_ascii_case(part, "w=")
            || starts_with_ignore_ascii_case(part, "h=")
            || starts_with_ignore_ascii_case(part, "x:")
            || starts_with_ignore_ascii_case(part, "y:")
        {
            &part[2..]
        } else {
            part
        }
        .trim();
        let digits = num.strip_prefix('-').unwrap_or(num);
        if digits.is_empty() || digits.len() > 5 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    count == 2 || count == 4
}

fn finalize_clean_prose(input: &str) -> String {
    const STRIPPED_WRAPPERS: &[&str] = &[
        concat!("(", "\u{FFF9}STRIPPED\u{FFFB}", ")"),
        concat!("[", "\u{FFF9}STRIPPED\u{FFFB}", "]"),
        concat!("(see ", "\u{FFF9}STRIPPED\u{FFFB}", ")"),
        concat!("(at ", "\u{FFF9}STRIPPED\u{FFFB}", ")"),
        concat!("(in ", "\u{FFF9}STRIPPED\u{FFFB}", ")"),
        concat!("(from ", "\u{FFF9}STRIPPED\u{FFFB}", ")"),
    ];
    const STRANDED_PREPS: &[&str] = &["to", "at", "in", "into", "from", "via", "under"];

    // Clean empty parentheses/brackets surrounding stripped markers first: `(MARKER)` -> `MARKER`.
    let mut stage = input.to_string();
    if stage.contains(STRIPPED_OBJECT_MARKER) {
        for wrapper in STRIPPED_WRAPPERS {
            if stage.contains(wrapper) {
                stage = stage.replace(wrapper, " ");
            }
        }
    }

    // Token walk: remove `STRIPPED_OBJECT_MARKER` and any immediately preceding preposition
    // (`to`, `at`, `in`, `into`, `from`, `via`, `under`) whose sole object was the stripped URL/path.
    let raw_tokens: Vec<&str> = stage.split_whitespace().collect();
    let mut words: Vec<String> = Vec::with_capacity(raw_tokens.len());

    for tok in raw_tokens {
        if tok.contains(STRIPPED_OBJECT_MARKER) {
            let after_marker = tok.replace(STRIPPED_OBJECT_MARKER, "");
            let trailing_punct: String = after_marker
                .chars()
                .filter(|c| matches!(*c, '.' | '!' | '?' | ',' | ';' | ':' | '。' | '！' | '？'))
                .collect();

            if let Some(prev) = words.last() {
                let prev_clean = prev.trim_matches(|c: char| !c.is_alphabetic());
                if STRANDED_PREPS
                    .iter()
                    .any(|p| prev_clean.eq_ignore_ascii_case(p))
                {
                    words.pop();
                }
            }

            if !trailing_punct.is_empty()
                && let Some(last) = words.last_mut()
                && !last.ends_with(['.', '!', '?', ',', ';', ':', '。', '！', '？'])
            {
                last.push_str(&trailing_punct);
            }
            continue;
        }
        words.push(tok.to_string());
    }

    let mut joined = words.join(" ");
    for empty in ["()", "( )", "[]", "[ ]", "\"\"", "“”"] {
        while joined.contains(empty) {
            joined = joined.replace(empty, " ");
        }
    }

    // Tighten spaces before punctuation and collapse duplicate punctuation.
    let mut clean = String::with_capacity(joined.len());
    let mut prev_space = false;
    for ch in joined.chars() {
        if ch.is_whitespace() {
            prev_space = true;
            continue;
        }
        let is_closing_punct = matches!(
            ch,
            '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '。' | '！' | '？'
        );
        if prev_space && !clean.is_empty() && !is_closing_punct {
            clean.push(' ');
        }
        prev_space = false;

        if matches!(ch, '.' | ',' | ';')
            && let Some(last) = clean.chars().last()
        {
            if matches!(last, '.' | '!' | '?' | '。' | '！' | '？') {
                continue;
            }
            if matches!(last, ',' | ';' | ':') && ch == '.' {
                clean.pop();
            } else if last == ',' && ch == ',' {
                continue;
            }
        }
        clean.push(ch);
    }

    // Replace trailing dangling `:` with `.` so speech doesn't end mid-colon.
    let trimmed = clean.trim();
    if let Some(without_colon) = trimmed.strip_suffix(':') {
        let base = without_colon.trim_end();
        if base.is_empty() {
            return String::new();
        }
        return format!("{base}.");
    }

    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return String::new();
    }
    trimmed.to_string()
}

/// Splits cleaned prose into crisp spoken sentences without splitting decimal numbers (`v0.4.0`,
/// `3.14`), times (`9.30`), initials, or standard abbreviations (`Dr.`, `Mr.`, `e.g.`, `vs.`).
pub fn split_crisp_sentences(cleaned: &str) -> Vec<String> {
    let text = cleaned.trim();
    if text.is_empty() {
        return Vec::new();
    }

    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut sentences = Vec::new();
    let mut start_byte = 0usize;
    let mut k = 0usize;

    while k < chars.len() {
        let (byte_pos, ch) = chars[k];
        let is_cjk_term = matches!(ch, '。' | '！' | '？');
        let is_ascii_term = matches!(ch, '.' | '!' | '?');

        if is_cjk_term || is_ascii_term {
            // Consume consecutive terminal punctuation (`?!`, `...`, `!!`).
            let mut end_k = k;
            while end_k + 1 < chars.len()
                && matches!(
                    chars[end_k + 1].1,
                    '.' | '!' | '?' | '。' | '！' | '？' | '”' | '"' | '\''
                )
            {
                // Do not consume `.` inside a decimal sequence like `0.4.0`.
                if chars[end_k + 1].1 == '.'
                    && end_k + 2 < chars.len()
                    && chars[end_k + 2].1.is_ascii_digit()
                {
                    break;
                }
                end_k += 1;
            }

            let at_end = end_k + 1 == chars.len();
            let followed_by_space = !at_end && chars[end_k + 1].1.is_whitespace();

            let is_decimal = ch == '.'
                && k > 0
                && k + 1 < chars.len()
                && chars[k - 1].1.is_ascii_digit()
                && chars[k + 1].1.is_ascii_digit();

            let is_abbrev = ch == '.'
                && !at_end
                && ends_with_non_terminal_abbreviation(&text[start_byte..=byte_pos]);

            if !is_decimal && !is_abbrev && (is_cjk_term || at_end || followed_by_space) {
                let end_byte = chars[end_k].0 + chars[end_k].1.len_utf8();
                push_cleaned_sentence(&mut sentences, &text[start_byte..end_byte]);
                k = end_k + 1;
                while k < chars.len() && chars[k].1.is_whitespace() {
                    k += 1;
                }
                start_byte = if k < chars.len() {
                    chars[k].0
                } else {
                    text.len()
                };
                continue;
            }
        }
        k += 1;
    }

    if start_byte < text.len() {
        push_cleaned_sentence(&mut sentences, &text[start_byte..]);
    }

    sentences
}

fn ends_with_non_terminal_abbreviation(prefix_with_dot: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.",
        "fig.", "no.", "approx.", "inc.", "ltd.", "co.",
    ];
    let word = prefix_with_dot
        .split_whitespace()
        .next_back()
        .unwrap_or("")
        .trim_start_matches(|c: char| !c.is_alphanumeric());
    if ABBREVS.iter().any(|a| word.eq_ignore_ascii_case(a)) {
        return true;
    }
    // Single uppercase initial (`A.`, `J.`).
    let bytes = word.as_bytes();
    bytes.len() == 2 && bytes[0].is_ascii_uppercase() && bytes[1] == b'.'
}

fn push_cleaned_sentence(out: &mut Vec<String>, raw_slice: &str) {
    let trimmed = raw_slice
        .trim()
        .trim_start_matches([',', ';', ':', '-'])
        .trim();
    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return;
    }
    let last = trimmed.chars().last().unwrap_or('.');
    if matches!(last, '.' | '!' | '?' | '。' | '！' | '？')
        || ((last == '"' || last == '”' || last == '\'')
            && trimmed
                .chars()
                .rev()
                .nth(1)
                .is_some_and(|c| matches!(c, '.' | '!' | '?')))
    {
        out.push(trimmed.to_string());
    } else {
        out.push(format!("{trimmed}."));
    }
}

fn clamp_sentence_budget(sentence: &str, max_words: usize, max_chars: usize) -> (String, bool) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let total_chars = sentence.chars().count();
    if words.len() <= max_words && total_chars <= max_chars {
        return (sentence.to_string(), false);
    }

    let mut acc = String::with_capacity(max_chars.min(sentence.len()));
    let mut acc_chars = 0usize;
    let char_cap = max_chars.saturating_sub(1); // Room for terminal `.`

    for (count_words, w) in words.into_iter().enumerate() {
        if count_words >= max_words {
            break;
        }
        let w_chars = w.chars().count();
        let needed = if acc_chars == 0 { w_chars } else { 1 + w_chars };
        if acc_chars + needed > char_cap {
            break;
        }
        if acc_chars > 0 {
            acc.push(' ');
        }
        acc.push_str(w);
        acc_chars += needed;
    }

    let trimmed = acc.trim_end_matches([',', ';', ':', '-', '—']).trim();
    if trimmed.is_empty() {
        return (String::new(), true);
    }
    let finished = if trimmed.ends_with(['.', '!', '?', '。', '！', '？']) {
        trimmed.to_string()
    } else {
        format!("{trimmed}.")
    };
    (finished, true)
}

// ============================================================================
// 2. Multilingual Instant Barge-In & Stop Phrase Detection
// ============================================================================

/// High-priority spoken interrupt & confirmation utterances that **always** bypass
/// `TranscriptEcho` and the `320 ms` post-speech echo suppression window.
const INSTANT_STOP_PHRASES: &[&str] = &[
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop speaking",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "wait",
    "hold on",
    "pause",
    "quiet",
    "silence",
    "mute",
    "shut up",
    "enough",
    "never mind",
    "nevermind",
    "freeze",
    // French / Spanish / Portuguese / German / Russian / Arabic / Hindi / CJK
    "arrete",
    "arrête",
    "arretez",
    "arrêtez",
    "annule",
    "annuler",
    "para",
    "pare",
    "parar",
    "detente",
    "detener",
    "basta",
    "cancela",
    "stopp",
    "abbrechen",
    "aufhören",
    "стоп",
    "остановись",
    "хватит",
    "отмена",
    "توقف",
    "قف",
    "إلغاء",
    "रुको",
    "बंद करो",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
];

const BARGE_IN_CONFIRM_WORDS: &[&str] = &[
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "no", "nope", "oui", "si", "sí", "ja",
    "نعم",
];

/// Returns `true` when `transcript` is an urgent spoken stop/interrupt command (e.g. `"stop"`,
/// `"please stop"`, `"wait"`, `"cancel"`, `"やめて"`, `"停止"`).
pub fn is_instant_barge_in_phrase(transcript: &str) -> bool {
    let normalized = normalize_utterance_for_stop(transcript);
    is_instant_stop_normalized(&normalized)
}

fn is_instant_stop_normalized(normalized: &str) -> bool {
    if normalized.is_empty() {
        return false;
    }
    let stripped = strip_polite_affixes(normalized);
    if INSTANT_STOP_PHRASES.contains(&stripped) {
        return true;
    }
    // Repeated urgent stop words: `"stop stop"`, `"wait wait"`.
    let mut words = stripped.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    let mut count = 1usize;
    for w in words {
        count += 1;
        if count > 3 || w != first {
            return false;
        }
    }
    (2..=3).contains(&count) && INSTANT_STOP_PHRASES.contains(&first)
}

fn classify_barge_in_priority(transcript: &str) -> Option<BargeInReason> {
    let normalized = normalize_utterance_for_stop(transcript);
    if is_instant_stop_normalized(&normalized) {
        return Some(BargeInReason::SpokenStopCommand);
    }
    let first = normalized.split_whitespace().next().unwrap_or("");
    if BARGE_IN_CONFIRM_WORDS.contains(&first) {
        return Some(BargeInReason::VoiceActivity);
    }
    None
}

fn normalize_utterance_for_stop(raw: &str) -> String {
    // Strip bracketed STT noise tags like `(cough)` or `[BLANK_AUDIO]` before matching.
    let mut out = String::with_capacity(raw.len());
    let mut close_expected: Option<char> = None;
    let mut pending_space = false;

    for ch in raw.chars() {
        if let Some(end_ch) = close_expected {
            if ch == end_ch {
                close_expected = None;
            }
            continue;
        }
        close_expected = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '*' => Some('*'),
            _ => None,
        };
        if close_expected.is_some() || matches!(ch, '♪' | '♫') {
            continue;
        }
        let mapped = if ch == '’' { '\'' } else { ch };
        if mapped.is_alphanumeric() || mapped == '\'' || mapped == '-' {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            for lower in mapped.to_lowercase() {
                out.push(lower);
            }
        } else {
            pending_space = true;
        }
    }
    out
}

fn strip_polite_affixes(mut s: &str) -> &str {
    const PREFIXES: &[&str] = &[
        "hey skystrike ",
        "skystrike ",
        "hey ",
        "ok ",
        "okay ",
        "please ",
        "por favor ",
        "bitte ",
    ];
    const SUFFIXES: &[&str] = &[" please", " skystrike", " now", " por favor", " bitte"];
    loop {
        let before = s;
        for p in PREFIXES {
            if let Some(rest) = s.strip_prefix(p) {
                s = rest.trim_start();
            }
        }
        for suf in SUFFIXES {
            if let Some(rest) = s.strip_suffix(suf) {
                s = rest.trim_end();
            }
        }
        if s == before {
            return s;
        }
    }
}

// ============================================================================
// 3. Windows SAPI5 + WinRT Speech Synthesis & PCM De-Click Trimming
// ============================================================================

/// Voice synthesis engine selection for [`VoiceBackController`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceBackBackend {
    /// Uses WinRT OneCore voices (`SpeechSynthesizer`) by default and automatically switches or
    /// falls back to Windows SAPI5 (`ISpVoice`) for SAPI5 registry voices.
    #[default]
    Auto,
    /// Native Windows WinRT `SpeechSynthesizer` (`SpeechAppendedSilence::Min`).
    WindowsWinRt,
    /// Native Win32 SAPI5 `ISpVoice` (`CLSID_SpVoice` + in-memory `ISpStream` PCM16).
    WindowsSapi,
}

/// Cancellable utterance token backed by an atomic flag and (on Windows) a Win32 manual-reset
/// event handle so `WaitForMultipleObjects` wakes SAPI5 synthesis in `< 0.1 ms` on barge-in.
pub struct UtteranceCancelToken {
    cancelled: AtomicBool,
    #[cfg(windows)]
    event: Option<std::os::windows::io::OwnedHandle>,
}

impl Default for UtteranceCancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl UtteranceCancelToken {
    pub fn new() -> Self {
        #[cfg(windows)]
        let event = {
            use std::os::windows::io::{FromRawHandle, OwnedHandle};
            use windows::Win32::System::Threading::CreateEventW;
            // SAFETY: CreateEventW with default security and unnamed manual-reset parameters
            // returns a fresh handle owned exclusively by this token.
            unsafe { CreateEventW(None, true, false, None) }
                .ok()
                .filter(|h| !h.is_invalid())
                .map(|h| unsafe { OwnedHandle::from_raw_handle(h.0) })
        };
        Self {
            cancelled: AtomicBool::new(false),
            #[cfg(windows)]
            event,
        }
    }

    /// Signals cancellation immediately across atomics and any waiting Win32 SAPI5 thread.
    pub fn signal(&self) {
        self.cancelled.store(true, Ordering::Release);
        #[cfg(windows)]
        if let Some(ev) = &self.event {
            use std::os::windows::io::AsRawHandle;
            use windows::Win32::Foundation::HANDLE;
            use windows::Win32::System::Threading::SetEvent;
            // SAFETY: `ev` is a live manual-reset event handle owned by `self`.
            let _ = unsafe { SetEvent(HANDLE(ev.as_raw_handle())) };
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[cfg(windows)]
    fn raw_handle(&self) -> Option<windows::Win32::Foundation::HANDLE> {
        use std::os::windows::io::AsRawHandle;
        self.event
            .as_ref()
            .map(|h| windows::Win32::Foundation::HANDLE(h.as_raw_handle()))
    }
}

/// Converts a SAPI5 hexadecimal LCID attribute (e.g. `"409"` or `"409;9"`) into a BCP-47 tag.
pub fn sapi_lcid_to_bcp47(lcid_hex: &str) -> String {
    let primary = lcid_hex
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    let Ok(code) = u32::from_str_radix(primary, 16) else {
        return "en-US".to_string();
    };
    match code & 0xFFFF {
        0x0409 => "en-US",
        0x0809 => "en-GB",
        0x0C09 => "en-AU",
        0x1009 => "en-CA",
        0x4009 => "en-IN",
        0x040C => "fr-FR",
        0x0C0C => "fr-CA",
        0x0407 => "de-DE",
        0x0C0A | 0x040A => "es-ES",
        0x080A => "es-MX",
        0x0416 => "pt-BR",
        0x0816 => "pt-PT",
        0x0410 => "it-IT",
        0x0411 => "ja-JP",
        0x0412 => "ko-KR",
        0x0804 => "zh-CN",
        0x0404 => "zh-TW",
        0x0C04 => "zh-HK",
        0x0419 => "ru-RU",
        0x0401 => "ar-SA",
        0x0439 => "hi-IN",
        0x0413 => "nl-NL",
        0x0415 => "pl-PL",
        0x041F => "tr-TR",
        _ => "en-US",
    }
    .to_string()
}

/// Maps a linear speaking rate multiplier (`0.5 ..= 2.0`, `1.0` = normal) onto SAPI5's
/// logarithmic `-10 ..= 10` `ISpVoice::SetRate` integer scale.
pub fn sapi_rate_from_multiplier(rate_multiplier: f32) -> i32 {
    let clamped = rate_multiplier.clamp(0.5, 2.0);
    // SAPI5 rate steps are roughly 3^(rate/10), so rate ~= 10 * ln(mult) / ln(3);
    // clamp cleanly onto [-10, 10] with exact 0 at 1.0x.
    if (clamped - 1.0).abs() < 0.02 {
        return 0;
    }
    let steps = (10.0 * (clamped as f64).ln() / 3.0_f64.ln()).round() as i32;
    steps.clamp(-10, 10)
}

/// Trims leading and trailing digital dead-air silence (`|s| <= 24`) down to a crisp `4 ms`
/// cushion and applies a `3 ms` linear de-click ramp on both edges so TTS starts with minimal
/// latency and speaker cones never click.
pub fn trim_and_declick_pcm16(samples: &[i16], sample_rate_hz: u32) -> Vec<i16> {
    if samples.is_empty() || sample_rate_hz == 0 {
        return Vec::new();
    }
    const SILENCE_GATE: i32 = 24;
    let first_voiced = samples
        .iter()
        .position(|&s| i32::from(s).abs() > SILENCE_GATE);
    let Some(first) = first_voiced else {
        return Vec::new();
    };
    let last = samples
        .iter()
        .rposition(|&s| i32::from(s).abs() > SILENCE_GATE)
        .unwrap_or(first);

    let pad = ((sample_rate_hz as usize) * 4) / 1000; // 4 ms natural breath pad
    let start = first.saturating_sub(pad);
    let end = (last + 1 + pad).min(samples.len());
    let mut trimmed = samples[start..end].to_vec();

    let ramp = (((sample_rate_hz as usize) * 3) / 1000)
        .max(1)
        .min(trimmed.len() / 2);
    for i in 0..ramp {
        let gain = (i as f32) / (ramp as f32);
        trimmed[i] = ((trimmed[i] as f32) * gain).round() as i16;
        let tail_idx = trimmed.len() - 1 - i;
        trimmed[tail_idx] = ((trimmed[tail_idx] as f32) * gain).round() as i16;
    }
    trimmed
}

#[cfg(windows)]
unsafe fn take_sapi_pwstr(pw: windows::core::PWSTR) -> Option<String> {
    use windows::Win32::System::Com::CoTaskMemFree;
    if pw.is_null() {
        return None;
    }
    // SAFETY: SAPI allocates returned PWSTR buffers on the COM task allocator.
    let text = unsafe { pw.to_string() }.ok();
    unsafe { CoTaskMemFree(Some(pw.0.cast())) };
    text.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Enumerates installed Win32 SAPI5 desktop voices (`HKLM\SOFTWARE\Microsoft\Speech\Voices`).
pub fn enumerate_sapi_voices() -> Vec<TtsVoiceInfo> {
    #[cfg(windows)]
    {
        use windows::Win32::Media::Speech::{ISpObjectTokenCategory, SpObjectTokenCategory};
        use windows::Win32::System::Com::CoCreateInstance;

        use windows::Win32::Media::Speech::SPCAT_VOICES;
        use windows::Win32::System::Com::CLSCTX_ALL;

        use windows::core::PCWSTR;

        use windows::core::w;

        let _com = crate::wasapi::audio_com_scope();
        // SAFETY: COM is initialized on this thread via `audio_com_scope`; all SAPI token strings
        // are freed via `CoTaskMemFree` inside `take_sapi_pwstr`.
        unsafe {
            let category: ISpObjectTokenCategory =
                match CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_ALL) {
                    Ok(cat) => cat,
                    Err(_) => return Vec::new(),
                };
            if category.SetId(SPCAT_VOICES, false).is_err() {
                return Vec::new();
            }
            let Ok(tokens) = category.EnumTokens(PCWSTR::null(), PCWSTR::null()) else {
                return Vec::new();
            };
            let mut count = 0u32;
            if tokens.GetCount(&mut count).is_err() || count == 0 {
                return Vec::new();
            }

            let mut out = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let Ok(token) = tokens.Item(idx) else {
                    continue;
                };
                let Some(id) = token.GetId().ok().and_then(|pw| take_sapi_pwstr(pw)) else {
                    continue;
                };
                let default_desc = token
                    .GetStringValue(PCWSTR::null())
                    .ok()
                    .and_then(|pw| take_sapi_pwstr(pw));

                let mut attr_name = None;
                let mut language = "en-US".to_string();
                if let Ok(attrs) = token.OpenKey(w!("Attributes")) {
                    attr_name = attrs
                        .GetStringValue(w!("Name"))
                        .ok()
                        .and_then(|pw| take_sapi_pwstr(pw));
                    if let Some(lcid) = attrs
                        .GetStringValue(w!("Language"))
                        .ok()
                        .and_then(|pw| take_sapi_pwstr(pw))
                    {
                        language = sapi_lcid_to_bcp47(&lcid);
                    }
                }

                let display_name = default_desc
                    .or(attr_name)
                    .unwrap_or_else(|| format!("SAPI Voice #{idx}"));
                out.push(TtsVoiceInfo {
                    id,
                    display_name,
                    language,
                });
            }
            out
        }
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Discovers all available Windows voices across both WinRT OneCore (`SpeechSynthesizer`) and
/// Win32 SAPI5 (`ISpVoice`), deduplicating overlapping voices by ID or display name.
pub fn discover_voice_back_voices() -> Vec<TtsVoiceInfo> {
    let mut combined = enumerate_tts_voices();
    for sapi_voice in enumerate_sapi_voices() {
        let already_listed = combined.iter().any(|v| {
            v.id.eq_ignore_ascii_case(&sapi_voice.id)
                || v.display_name
                    .eq_ignore_ascii_case(&sapi_voice.display_name)
        });
        if !already_listed {
            combined.push(sapi_voice);
        }
    }
    combined
}

/// Synthesizes `text` into `(sample_rate_hz, mono_pcm16)` using WinRT `SpeechSynthesizer` with
/// `SpeechAppendedSilence::Min` and speaking-rate / volume tuning.
pub fn synthesize_winrt_pcm16(
    text: &str,
    preferred_voice_id: Option<&str>,
    rate_multiplier: f32,
    volume: f32,
) -> Result<(u32, Vec<i16>), VoiceError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((VOICE_BACK_SAMPLE_RATE_HZ, Vec::new()));
    }

    #[cfg(windows)]
    {
        use crate::packetizer::decode_wav_pcm16;

        use windows::Media::SpeechSynthesis::{
            SpeechAppendedSilence, SpeechPunctuationSilence, SpeechSynthesizer,
        };
        use windows::Storage::Streams::DataReader;

        use windows::core::HSTRING;

        let _com = crate::wasapi::audio_com_scope();
        let synth = SpeechSynthesizer::new().map_err(|e| {
            VoiceError::AudioDevice(format!("WinRT SpeechSynthesizer::new failed: {e}"))
        })?;

        if let Some(wanted) = preferred_voice_id.filter(|id| !id.is_empty() && *id != "default") {
            let voices = SpeechSynthesizer::AllVoices()
                .map_err(|e| VoiceError::AudioDevice(format!("Cannot enumerate voices: {e}")))?;
            let matched = (0..voices.Size().unwrap_or_default())
                .filter_map(|i| voices.GetAt(i).ok())
                .find(|v| {
                    v.Id().is_ok_and(|id| id == wanted)
                        || v.DisplayName()
                            .is_ok_and(|name| name.to_string().eq_ignore_ascii_case(wanted))
                })
                .ok_or_else(|| {
                    VoiceError::AudioDevice(format!("WinRT voice '{wanted}' not found"))
                })?;
            synth
                .SetVoice(&matched)
                .map_err(|e| VoiceError::AudioDevice(format!("WinRT SetVoice failed: {e}")))?;
        }

        if let Ok(opts) = synth.Options() {
            let _ = opts.SetSpeakingRate(f64::from(rate_multiplier.clamp(0.5, 2.0)));
            let _ = opts.SetAudioVolume(f64::from(volume.clamp(0.0, 1.0)));
            let _ = opts.SetAppendedSilence(SpeechAppendedSilence::Min);
            let _ = opts.SetPunctuationSilence(SpeechPunctuationSilence::Min);
        }

        let htext = HSTRING::from(trimmed);
        let stream = synth
            .SynthesizeTextToStreamAsync(&htext)
            .map_err(|e| VoiceError::AudioDevice(format!("SynthesizeTextToStreamAsync: {e}")))?
            .join()
            .map_err(|e| {
                VoiceError::AudioDevice(format!("SynthesizeTextToStreamAsync join: {e}"))
            })?;

        let size = stream
            .Size()
            .map_err(|e| VoiceError::AudioDevice(format!("SpeechSynthesisStream::Size: {e}")))?
            as usize;
        if size == 0 {
            let _ = synth.Close();
            return Ok((VOICE_BACK_SAMPLE_RATE_HZ, Vec::new()));
        }

        let input = stream
            .GetInputStreamAt(0)
            .map_err(|e| VoiceError::AudioDevice(format!("GetInputStreamAt(0): {e}")))?;
        let reader = DataReader::CreateDataReader(&input)
            .map_err(|e| VoiceError::AudioDevice(format!("CreateDataReader: {e}")))?;
        reader
            .LoadAsync(size as u32)
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::LoadAsync: {e}")))?
            .join()
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::LoadAsync join: {e}")))?;

        let mut wav_bytes = vec![0u8; size];
        reader
            .ReadBytes(&mut wav_bytes)
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::ReadBytes: {e}")))?;
        let _ = synth.Close();

        decode_wav_pcm16(&wav_bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = (preferred_voice_id, rate_multiplier, volume);
        Ok((VOICE_BACK_SAMPLE_RATE_HZ, Vec::new()))
    }
}

/// Synthesizes `text` into `(24_000, mono_pcm16)` via native Win32 SAPI5 (`ISpVoice` + `ISpStream`)
/// with instant `SPF_PURGEBEFORESPEAK` cancellation via [`UtteranceCancelToken`].
pub fn synthesize_sapi_pcm16_cancellable(
    text: &str,
    preferred_voice_id: Option<&str>,
    rate_multiplier: f32,
    volume: f32,
    cancel: &UtteranceCancelToken,
) -> Result<(u32, Vec<i16>), VoiceError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((VOICE_BACK_SAMPLE_RATE_HZ, Vec::new()));
    }
    if cancel.is_cancelled() {
        return Err(VoiceError::AudioDevice(
            "SAPI synthesis cancelled before start".into(),
        ));
    }

    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HGLOBAL, WAIT_OBJECT_0};
        use windows::Win32::Media::Audio::WAVEFORMATEX;
        use windows::Win32::Media::Speech::{
            ISpObjectTokenCategory, ISpStream, ISpVoice, SpObjectTokenCategory, SpStream, SpVoice,
        };
        use windows::Win32::Media::Speech::{
            SPCAT_VOICES, SPF_ASYNC, SPF_IS_NOT_XML, SPF_PURGEBEFORESPEAK, SPRS_DONE,
            SPRS_IS_SPEAKING, SPVOICESTATUS,
        };
        use windows::Win32::System::Com::CoCreateInstance;
        use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
        use windows::Win32::System::Com::{CLSCTX_ALL, STREAM_SEEK_SET};
        use windows::Win32::System::Threading::WaitForMultipleObjects;

        use windows::core::{GUID, PCWSTR};

        // `SPDFID_WaveFormatEx`: {C31ADBAE-527F-4FF5-A230-F62BB61FF70C}
        const SPDFID_WAVEFORMATEX: GUID = GUID::from_u128(0xc31adbae_527f_4ff5_a230_f62bb61ff70c);
        const WAVE_FORMAT_PCM: u16 = 1;

        let _com = crate::wasapi::audio_com_scope();
        // SAFETY: All COM objects (`ISpVoice`, `ISpStream`, `IStream`) live exclusively on this
        // worker thread inside `_com`, and every raw pointer/handle obeys Microsoft SAPI5 ABI.
        unsafe {
            let voice: ISpVoice = CoCreateInstance(&SpVoice, None, CLSCTX_ALL).map_err(|e| {
                VoiceError::AudioDevice(format!("SAPI CoCreateInstance(SpVoice): {e}"))
            })?;

            let _ = voice.SetRate(sapi_rate_from_multiplier(rate_multiplier));
            let vol_pct = (volume.clamp(0.0, 1.0) * 100.0).round() as u16;
            let _ = voice.SetVolume(vol_pct);

            if let Some(wanted) = preferred_voice_id.filter(|id| !id.is_empty() && *id != "default")
            {
                let category: ISpObjectTokenCategory =
                    CoCreateInstance(&SpObjectTokenCategory, None, CLSCTX_ALL).map_err(|e| {
                        VoiceError::AudioDevice(format!("SAPI SpObjectTokenCategory: {e}"))
                    })?;
                category.SetId(SPCAT_VOICES, false).map_err(|e| {
                    VoiceError::AudioDevice(format!("SAPI SetId(SPCAT_VOICES): {e}"))
                })?;
                let tokens = category
                    .EnumTokens(PCWSTR::null(), PCWSTR::null())
                    .map_err(|e| VoiceError::AudioDevice(format!("SAPI EnumTokens: {e}")))?;
                let mut count = 0u32;
                let _ = tokens.GetCount(&mut count);

                let mut matched_token = None;
                for idx in 0..count {
                    if let Ok(tok) = tokens.Item(idx) {
                        let id_match = tok
                            .GetId()
                            .ok()
                            .and_then(|pw| take_sapi_pwstr(pw))
                            .is_some_and(|id| id.eq_ignore_ascii_case(wanted));
                        let name_match = !id_match
                            && tok
                                .GetStringValue(PCWSTR::null())
                                .ok()
                                .and_then(|pw| take_sapi_pwstr(pw))
                                .is_some_and(|name| name.eq_ignore_ascii_case(wanted));
                        if id_match || name_match {
                            matched_token = Some(tok);
                            break;
                        }
                    }
                }
                let token = matched_token.ok_or_else(|| {
                    VoiceError::AudioDevice(format!("SAPI voice '{wanted}' not found"))
                })?;
                voice
                    .SetVoice(&token)
                    .map_err(|e| VoiceError::AudioDevice(format!("SAPI SetVoice: {e}")))?;
            }

            let mem_stream = CreateStreamOnHGlobal(HGLOBAL(std::ptr::null_mut()), true)
                .map_err(|e| VoiceError::AudioDevice(format!("CreateStreamOnHGlobal: {e}")))?;
            let sp_stream: ISpStream = CoCreateInstance(&SpStream, None, CLSCTX_ALL)
                .map_err(|e| VoiceError::AudioDevice(format!("CoCreateInstance(SpStream): {e}")))?;

            let wfx = WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_PCM,
                nChannels: 1,
                nSamplesPerSec: VOICE_BACK_SAMPLE_RATE_HZ,
                nAvgBytesPerSec: VOICE_BACK_SAMPLE_RATE_HZ * 2,
                nBlockAlign: 2,
                wBitsPerSample: 16,
                cbSize: 0,
            };
            sp_stream
                .SetBaseStream(&mem_stream, &SPDFID_WAVEFORMATEX, &wfx)
                .map_err(|e| VoiceError::AudioDevice(format!("SAPI SetBaseStream: {e}")))?;
            voice
                .SetOutput(&sp_stream, false)
                .map_err(|e| VoiceError::AudioDevice(format!("SAPI SetOutput: {e}")))?;

            let mut wide: Vec<u16> = trimmed.encode_utf16().collect();
            wide.push(0);

            let async_flags = (SPF_ASYNC.0 | SPF_IS_NOT_XML.0) as u32;
            let purge_flags = (SPF_PURGEBEFORESPEAK.0 | SPF_ASYNC.0) as u32;
            voice
                .Speak(PCWSTR(wide.as_ptr()), async_flags, None)
                .map_err(|e| VoiceError::AudioDevice(format!("SAPI Speak: {e}")))?;

            let done_handle = voice.SpeakCompleteEvent();
            let cancel_handle = cancel.raw_handle();

            loop {
                if cancel.is_cancelled() {
                    let _ = voice.Speak(PCWSTR::null(), purge_flags, None);
                    let _ = sp_stream.Close();
                    return Err(VoiceError::AudioDevice(
                        "SAPI synthesis interrupted by barge-in".into(),
                    ));
                }

                let mut status = SPVOICESTATUS::default();
                if voice.GetStatus(&mut status, std::ptr::null_mut()).is_ok()
                    && (status.dwRunningState == (SPRS_DONE.0 as u32)
                        || (status.dwRunningState & (SPRS_IS_SPEAKING.0 as u32)) == 0
                            && status.ulCurrentStream == 0
                            && status.ulLastStreamQueued > 0)
                {
                    break;
                }

                if let Some(ch) = cancel_handle
                    && !done_handle.is_invalid()
                {
                    let handles = [ch, done_handle];
                    let wait = WaitForMultipleObjects(&handles, false, 15);
                    if wait == WAIT_OBJECT_0 {
                        let _ = voice.Speak(PCWSTR::null(), purge_flags, None);
                        let _ = sp_stream.Close();
                        return Err(VoiceError::AudioDevice(
                            "SAPI synthesis interrupted by barge-in".into(),
                        ));
                    }
                    if wait.0 == WAIT_OBJECT_0.0 + 1 {
                        break;
                    }
                    continue;
                }
                let _ = voice.WaitUntilDone(10);
            }

            let _ = sp_stream.Close();
            mem_stream
                .Seek(0, STREAM_SEEK_SET, None)
                .map_err(|e| VoiceError::AudioDevice(format!("SAPI stream Seek(0): {e}")))?;

            let mut pcm_bytes = Vec::new();
            let mut chunk = [0u8; 8192];
            loop {
                let mut read = 0u32;
                let hr = mem_stream.Read(
                    chunk.as_mut_ptr().cast(),
                    chunk.len() as u32,
                    Some(&mut read),
                );
                if hr.is_err() || read == 0 {
                    break;
                }
                pcm_bytes.extend_from_slice(&chunk[..read as usize]);
            }

            let samples: Vec<i16> = pcm_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| i16::from_le_bytes(*pair))
                .collect();
            Ok((VOICE_BACK_SAMPLE_RATE_HZ, samples))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (preferred_voice_id, rate_multiplier, volume);
        Ok((VOICE_BACK_SAMPLE_RATE_HZ, Vec::new()))
    }
}

/// Non-cancelled convenience wrapper around [`synthesize_sapi_pcm16_cancellable`].
pub fn synthesize_sapi_pcm16(
    text: &str,
    preferred_voice_id: Option<&str>,
    rate_multiplier: f32,
    volume: f32,
) -> Result<(u32, Vec<i16>), VoiceError> {
    let token = UtteranceCancelToken::new();
    synthesize_sapi_pcm16_cancellable(text, preferred_voice_id, rate_multiplier, volume, &token)
}

/// Synthesizes `text` using the requested [`VoiceBackBackend`] (`Auto` routes SAPI5 registry
/// token IDs directly to SAPI5 and falls back from WinRT OneCore to SAPI5 seamlessly).
pub fn synthesize_voice_back_pcm16(
    text: &str,
    backend: VoiceBackBackend,
    preferred_voice_id: Option<&str>,
    rate_multiplier: f32,
    volume: f32,
    cancel: &UtteranceCancelToken,
) -> Result<(u32, Vec<i16>), VoiceError> {
    if cancel.is_cancelled() {
        return Err(VoiceError::AudioDevice("Speech synthesis cancelled".into()));
    }
    let looks_like_sapi_registry_token = preferred_voice_id.is_some_and(|id| {
        let lower = id.to_ascii_lowercase();
        lower.contains("\\speech\\voices\\") && !lower.contains("speech_onecore")
    });

    match backend {
        VoiceBackBackend::WindowsSapi => synthesize_sapi_pcm16_cancellable(
            text,
            preferred_voice_id,
            rate_multiplier,
            volume,
            cancel,
        ),
        VoiceBackBackend::WindowsWinRt => {
            synthesize_winrt_pcm16(text, preferred_voice_id, rate_multiplier, volume)
        }
        VoiceBackBackend::Auto if looks_like_sapi_registry_token => {
            synthesize_sapi_pcm16_cancellable(
                text,
                preferred_voice_id,
                rate_multiplier,
                volume,
                cancel,
            )
        }
        VoiceBackBackend::Auto => {
            match synthesize_winrt_pcm16(text, preferred_voice_id, rate_multiplier, volume) {
                Ok((rate, pcm)) if !pcm.is_empty() => Ok((rate, pcm)),
                winrt_res => {
                    if cancel.is_cancelled() {
                        return Err(VoiceError::AudioDevice("Speech synthesis cancelled".into()));
                    }
                    match synthesize_sapi_pcm16_cancellable(
                        text,
                        preferred_voice_id,
                        rate_multiplier,
                        volume,
                        cancel,
                    ) {
                        Ok((rate, pcm)) if !pcm.is_empty() => Ok((rate, pcm)),
                        Err(_) if winrt_res.is_err() => winrt_res,
                        other => other,
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Pluggable Audio Sink & Synthesizer Traits (Production WASAPI + Virtual)
// ============================================================================

/// Pluggable audio output sink for [`VoiceBackController`], implemented by [`WasapiRenderStream`]
/// for live low-latency Windows audio and [`VirtualVoiceBackSink`] for deterministic tests.
pub trait VoiceBackAudioSink: Send + Sync + 'static {
    fn can_play(&self) -> bool;
    fn generation(&self) -> u64;
    fn enqueue_utterance(
        &self,
        sample_rate_hz: u32,
        pcm: &[i16],
        generation: u64,
    ) -> Option<std::sync::mpsc::Receiver<()>>;
    fn enqueue_realtime_chunk(&self, sample_rate_hz: u32, pcm: &[i16], generation: u64);
    fn flush_immediate(&self);
    fn queued_samples(&self) -> usize;
}

impl VoiceBackAudioSink for WasapiRenderStream {
    fn can_play(&self) -> bool {
        WasapiRenderStream::can_play(self)
    }

    fn generation(&self) -> u64 {
        WasapiRenderStream::generation(self)
    }

    fn enqueue_utterance(
        &self,
        sample_rate_hz: u32,
        pcm: &[i16],
        generation: u64,
    ) -> Option<std::sync::mpsc::Receiver<()>> {
        WasapiRenderStream::enqueue_reply(self, sample_rate_hz, pcm, generation)
    }

    fn enqueue_realtime_chunk(&self, sample_rate_hz: u32, pcm: &[i16], generation: u64) {
        WasapiRenderStream::enqueue_realtime(self, sample_rate_hz, pcm, generation);
    }

    fn flush_immediate(&self) {
        WasapiRenderStream::flush_immediate(self);
    }

    fn queued_samples(&self) -> usize {
        WasapiRenderStream::queued_samples(self)
    }
}

/// Pluggable speech synthesis strategy for [`VoiceBackController`].
pub trait VoiceBackSynthesizer: Send + Sync + 'static {
    fn synthesize_sentence(
        &self,
        sentence: &str,
        backend: VoiceBackBackend,
        voice_id: Option<&str>,
        rate_multiplier: f32,
        volume: f32,
        cancel: &UtteranceCancelToken,
    ) -> Result<(u32, Vec<i16>), VoiceError>;
}

/// Production Windows native synthesizer supporting WinRT OneCore and Win32 SAPI5.
#[derive(Debug, Default)]
pub struct WindowsNativeVoiceSynthesizer;

impl VoiceBackSynthesizer for WindowsNativeVoiceSynthesizer {
    fn synthesize_sentence(
        &self,
        sentence: &str,
        backend: VoiceBackBackend,
        voice_id: Option<&str>,
        rate_multiplier: f32,
        volume: f32,
        cancel: &UtteranceCancelToken,
    ) -> Result<(u32, Vec<i16>), VoiceError> {
        synthesize_voice_back_pcm16(sentence, backend, voice_id, rate_multiplier, volume, cancel)
    }
}

#[derive(Default)]
struct VirtualQueueInner {
    samples: VecDeque<i16>,
    completions: VecDeque<std::sync::mpsc::Sender<()>>,
}

/// Deterministic in-memory audio sink synchronized with [`PlaybackMatch`] for headless hardware
/// and exact `< 30 ms` barge-in / `320 ms` post-speech echo window verification.
pub struct VirtualVoiceBackSink {
    playable: AtomicBool,
    generation: AtomicU64,
    inner: Mutex<VirtualQueueInner>,
    playback_match: Arc<Mutex<PlaybackMatch>>,
    epoch: Instant,
}

impl VirtualVoiceBackSink {
    pub fn new(playback_match: Arc<Mutex<PlaybackMatch>>, playable: bool) -> Self {
        Self {
            playable: AtomicBool::new(playable),
            generation: AtomicU64::new(0),
            inner: Mutex::new(VirtualQueueInner::default()),
            playback_match,
            epoch: Instant::now(),
        }
    }

    pub fn set_playable(&self, playable: bool) {
        self.playable.store(playable, Ordering::Release);
    }

    /// Simulates the hardware speaker finishing playback of all currently buffered samples.
    pub fn simulate_hardware_drain(&self) {
        if let Ok(mut q) = self.inner.lock() {
            q.samples.clear();
            while let Some(tx) = q.completions.pop_front() {
                let _ = tx.send(());
            }
        }
    }
}

impl VoiceBackAudioSink for VirtualVoiceBackSink {
    fn can_play(&self) -> bool {
        self.playable.load(Ordering::Acquire)
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn enqueue_utterance(
        &self,
        sample_rate_hz: u32,
        pcm: &[i16],
        generation: u64,
    ) -> Option<std::sync::mpsc::Receiver<()>> {
        if !self.can_play() || pcm.is_empty() || sample_rate_hz == 0 {
            return None;
        }
        let pcm_24k = resample_mono_i16(pcm, sample_rate_hz, VOICE_BACK_SAMPLE_RATE_HZ);
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut q = self.inner.lock().ok()?;
            if self.generation() != generation {
                return None;
            }
            q.samples.extend(pcm_24k.iter().copied());
            q.completions.push_back(tx);
        }
        if let Ok(mut pm) = self.playback_match.lock()
            && self.generation() == generation
        {
            pm.append_playback(&pcm_24k, self.epoch.elapsed().as_secs_f64());
        }
        Some(rx)
    }

    fn enqueue_realtime_chunk(&self, sample_rate_hz: u32, pcm: &[i16], generation: u64) {
        if pcm.is_empty() || sample_rate_hz == 0 {
            return;
        }
        let pcm_24k = resample_mono_i16(pcm, sample_rate_hz, VOICE_BACK_SAMPLE_RATE_HZ);
        if let Ok(mut q) = self.inner.lock() {
            if self.generation() != generation {
                return;
            }
            q.samples.extend(pcm_24k.iter().copied());
        }
        if let Ok(mut pm) = self.playback_match.lock()
            && self.generation() == generation
        {
            pm.append_playback(&pcm_24k, self.epoch.elapsed().as_secs_f64());
        }
    }

    fn flush_immediate(&self) {
        if let Ok(mut q) = self.inner.lock() {
            q.samples.clear();
            q.completions.clear();
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        if let Ok(mut pm) = self.playback_match.lock() {
            pm.clear();
        }
    }

    fn queued_samples(&self) -> usize {
        self.inner.lock().map(|q| q.samples.len()).unwrap_or(0)
    }
}

// ============================================================================
// 5. OpenSky Adaptive Room-Floor + Neural VAD <30ms Barge-In Detector
// ============================================================================

/// Clean-room port of OpenSky's `Room` (`app/speech.js`) rolling 3-second quiet-percentile
/// floor tracker with impulsive keyboard/mouse click peak limiting.
#[derive(Debug, Clone)]
struct RoomFloorTracker {
    levels: VecDeque<f64>,
    scratch: Vec<f64>,
    floor: f64,
    limit: f64,
}

impl Default for RoomFloorTracker {
    fn default() -> Self {
        Self {
            levels: VecDeque::with_capacity(152),
            scratch: Vec::with_capacity(152),
            floor: 0.0,
            limit: AUDIBLE_POWER,
        }
    }
}

impl RoomFloorTracker {
    fn update_quiet(&mut self, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        let level = mean_power(samples, f64::INFINITY);
        self.levels.push_back(level);
        if self.levels.len() > 150 {
            self.levels.pop_front();
        }
        if self.levels.len() >= 20 {
            self.scratch.clear();
            self.scratch.extend(self.levels.iter().copied());
            let idx = (self.scratch.len() * 7) / 150;
            let (_, nth, _) = self.scratch.select_nth_unstable_by(idx, f64::total_cmp);
            self.floor = *nth;
            // OpenSky formula: 3x room amplitude (9x power), capped so clear speech always breaks through.
            self.limit = AUDIBLE_POWER
                .max((self.floor * 9.0).min(CLEAR_SPEECH_CAP_POWER.max(self.floor * (1.7 * 1.7))));
        }
    }

    /// Evaluates whether `samples` carries sustained voiced energy above the room floor,
    /// capping transient click spikes (`limit * 16.0`) and rejecting `< 2 ms` key taps.
    fn exceeds_barge_in_energy(&self, samples: &[i16], min_dbfs: f32) -> bool {
        if samples.is_empty() {
            return false;
        }
        let capped_power = mean_power(samples, self.limit * 16.0);
        if capped_power <= self.limit {
            return false;
        }
        let (_rms, db) = chunk_rms_dbfs(samples);
        if db < min_dbfs {
            return false;
        }
        // Impulsive click rejection: require >= 20% of samples in the frame to exceed audible floor.
        let active_count = samples
            .iter()
            .filter(|&&s| i32::from(s).abs() >= AUDIBLE_AMP_I16)
            .count();
        (active_count * 5) >= samples.len()
    }
}

fn mean_power(samples: &[i16], ceiling: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|&s| {
            let sq = (s as f64) * (s as f64);
            sq.min(ceiling)
        })
        .sum();
    sum / (samples.len() as f64)
}

struct LiveBargeInDetector {
    room: RoomFloorTracker,
    earshot: EarshotNeuralVad,
}

impl LiveBargeInDetector {
    fn new(vad_threshold: f32) -> Self {
        Self {
            room: RoomFloorTracker::default(),
            earshot: EarshotNeuralVad::new(vad_threshold),
        }
    }

    /// Evaluates a single `16 kHz` echo-cancelled residual chunk (`>= 256` samples = `16 ms`)
    /// with zero multi-chunk buffering delay (`< 0.3 ms` DSP execution).
    fn detect_voice_barge_in(&mut self, residual_16k: &[i16], min_dbfs: f32) -> bool {
        if !self.room.exceeds_barge_in_energy(residual_16k, min_dbfs) {
            return false;
        }
        let frame_len = self.earshot.frame_samples(); // 256 samples = 16 ms @ 16 kHz
        if residual_16k.len() < frame_len {
            // Short frame (<16 ms): require 6 dB stronger sustained energy when neural frame incomplete.
            return self
                .room
                .exceeds_barge_in_energy(residual_16k, min_dbfs + 6.0);
        }
        let (lead_voiced, _) = self.earshot.predict_frame(&residual_16k[..frame_len]);
        if lead_voiced {
            return true;
        }
        if residual_16k.len() > frame_len {
            let tail_start = residual_16k.len() - frame_len;
            let (tail_voiced, _) = self.earshot.predict_frame(&residual_16k[tail_start..]);
            if tail_voiced {
                return true;
            }
        }
        // High-SNR close-talk fallback (`>= min_dbfs + 14 dB` sustained vowel energy) so pure
        // synthetic or shouted `"STOP!"` tones never miss barge-in even if Earshot pitch-models dip.
        self.room
            .exceeds_barge_in_energy(residual_16k, (min_dbfs + 14.0).min(-18.0))
    }
}

// ============================================================================
// 6. Voice-Back Controller State Machine (<30ms Barge-In + 320ms Echo Window)
// ============================================================================

/// Runtime configuration for [`VoiceBackController`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceBackConfig {
    pub sanitizer: SpeechSanitizerConfig,
    pub backend: VoiceBackBackend,
    pub speaking_rate: f32,
    pub volume: f32,
    /// Post-speech echo suppression window duration (`320 ms` default).
    pub post_speech_echo_window_ms: u64,
    /// Neural VAD probability threshold (`0.0 ..= 1.0`) for single-frame `< 30 ms` barge-in.
    pub barge_in_vad_threshold: f32,
    /// Minimum residual dBFS required to trigger acoustic mic barge-in during TTS playback.
    pub barge_in_min_dbfs: f32,
}

impl Default for VoiceBackConfig {
    fn default() -> Self {
        Self {
            sanitizer: SpeechSanitizerConfig::default(),
            backend: VoiceBackBackend::Auto,
            speaking_rate: 1.0,
            volume: 1.0,
            post_speech_echo_window_ms: POST_SPEECH_ECHO_SUPPRESSION_MS,
            barge_in_vad_threshold: 0.45,
            barge_in_min_dbfs: -34.0,
        }
    }
}

/// Current operational phase of [`VoiceBackController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceBackPhase {
    /// Quiet and outside the `320 ms` post-speech echo suppression window.
    Idle,
    /// Synthesizing or actively playing sanitized spoken audio.
    Speaking,
    /// Inside the `320 ms` post-speech echo suppression window after playback ended/stopped.
    PostSpeechEchoSuppression,
    /// Spoken output is muted.
    Muted,
}

/// Cause of an instant `< 30 ms` barge-in interruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BargeInReason {
    /// Live user speech detected over TTS playback (`< 30 ms` single-frame residual + VAD).
    VoiceActivity,
    /// Spoken `"stop"` / `"cancel"` / `"wait"` command detected.
    SpokenStopCommand,
    /// User pressed Push-to-Talk hotkey.
    PushToTalk,
    /// User pressed `Esc` / `Esc×2` or invoked explicit `stop_speaking()`.
    EscapeAbort,
    /// Physical mouse/keyboard user takeover detected.
    PhysicalTakeover,
    /// A newer assistant reply superseded the previous utterance.
    SupersededByNewReply,
    /// Voice-back was muted during active speech.
    Muted,
}

/// Measured receipt returned by [`VoiceBackController::barge_in`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BargeInReceipt {
    /// `true` if an active or synthesizing utterance was interrupted.
    pub interrupted: bool,
    /// Utterance generation before the interrupt.
    pub interrupted_generation: u64,
    /// Active controller generation after the interrupt.
    pub new_generation: u64,
    /// Trigger reason.
    pub reason: BargeInReason,
    /// Synchronous flush & cancellation latency in milliseconds (`< 30.0 ms` target).
    pub latency_ms: f64,
    /// `true` when `latency_ms < 30.0`.
    pub within_30ms_budget: bool,
    /// Monotonic timestamp (`now_secs()`) until which the `320 ms` post-speech echo window holds.
    pub echo_suppression_until_s: f64,
}

/// Outcome of filtering a live microphone PCM16 chunk through [`VoiceBackController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MicGateDecision {
    /// Clean user audio (outside TTS/echo window, or user speech following a barge-in).
    Passthrough,
    /// Pure loudspeaker playback echo zeroed during active TTS (`>= 98%` `PlaybackMatch` fit).
    SuppressedPlaybackEcho,
    /// Trailing room-reverb tail zeroed inside the `320 ms` post-speech echo suppression window.
    SuppressedPostSpeechWindow { remaining_ms: u64 },
    /// Overlaid human speech detected during TTS -> triggered `< 30 ms` instant barge-in!
    TriggeredBargeIn {
        latency_ms: f64,
        new_generation: u64,
    },
}

/// Outcome of filtering an STT transcript through [`VoiceBackController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptGateDecision {
    /// Genuine user request; forward to planner / execution.
    AllowUser,
    /// High-priority stop or confirmation barge-in token; always passes and interrupts TTS if active.
    AllowBargeInPriority,
    /// Dropped because it matched SkyStrike's recent TTS words (`TranscriptEcho` 10 s stem-LCS).
    SuppressedSelfEcho,
    /// Dropped because it arrived inside the `320 ms` post-speech echo suppression window and
    /// matched a short trailing echo fragment of the just-spoken reply.
    SuppressedPostSpeechWindow { remaining_ms: u64 },
}

/// Snapshot of voice-back telemetry for HUD / diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceBackTelemetry {
    pub phase: VoiceBackPhase,
    pub generation: u64,
    pub muted: bool,
    pub backend: VoiceBackBackend,
    pub selected_voice_id: Option<String>,
    pub remaining_echo_suppression_ms: u64,
    pub last_spoken_text: Option<String>,
    pub last_barge_in: Option<BargeInReceipt>,
    pub total_utterances_spoken: u64,
    pub total_barge_ins: u64,
    pub total_echo_chunks_suppressed: u64,
    pub total_echo_transcripts_suppressed: u64,
}

type CompletionSender = Arc<Mutex<Option<oneshot::Sender<Result<SanitizedSpeech, VoiceError>>>>>;

struct ActiveUtteranceSlot {
    utterance_gen: u64,
    audio_enqueued: Arc<AtomicBool>,
    sanitized_text: String,
    cancel: Arc<UtteranceCancelToken>,
    completion_tx: CompletionSender,
}

struct ControllerState {
    backend: VoiceBackBackend,
    selected_voice_id: Option<String>,
    speaking_rate: f32,
    volume: f32,
    post_speech_window_s: f64,
    barge_in_min_dbfs: f32,
    ptt_active: bool,

    active: Option<ActiveUtteranceSlot>,
    realtime_speaking: bool,
    speech_ended_at_s: Option<f64>,
    echo_suppression_until_s: f64,
    last_end_was_user_barge_in: bool,

    last_spoken_text: Option<String>,
    last_spoken_stems: Vec<String>,
    last_barge_in: Option<BargeInReceipt>,

    total_utterances_spoken: u64,
    total_barge_ins: u64,
    total_echo_chunks_suppressed: u64,
    total_echo_transcripts_suppressed: u64,
}

/// Low-latency pure-Rust spoken voice-back controller integrating speech sanitization (`<= 2`
/// crisp sentences), `< 30 ms` instant barge-in interruption, and a `320 ms` post-speech echo
/// suppression window.
pub struct VoiceBackController {
    sanitizer: SpeechTextSanitizer,
    sink: Arc<dyn VoiceBackAudioSink>,
    synthesizer: Arc<dyn VoiceBackSynthesizer>,
    playback_match: Arc<Mutex<PlaybackMatch>>,
    transcript_echo: Arc<Mutex<TranscriptEcho>>,
    muted: Arc<AtomicBool>,
    controller_gen: Arc<AtomicU64>,
    state: Arc<Mutex<ControllerState>>,
    detector: Mutex<LiveBargeInDetector>,
    epoch: Instant,
}

impl VoiceBackController {
    /// Creates a production [`VoiceBackController`] wired to [`WasapiRenderStream`],
    /// [`PlaybackMatch`], and [`TranscriptEcho`].
    pub fn new(
        render: Arc<WasapiRenderStream>,
        playback_match: Arc<Mutex<PlaybackMatch>>,
        transcript_echo: Arc<Mutex<TranscriptEcho>>,
    ) -> Self {
        Self::with_custom_pipeline(
            VoiceBackConfig::default(),
            render,
            Arc::new(WindowsNativeVoiceSynthesizer),
            playback_match,
            transcript_echo,
        )
    }

    /// Creates a [`VoiceBackController`] with custom configuration, audio sink, and synthesizer.
    pub fn with_custom_pipeline(
        config: VoiceBackConfig,
        sink: Arc<dyn VoiceBackAudioSink>,
        synthesizer: Arc<dyn VoiceBackSynthesizer>,
        playback_match: Arc<Mutex<PlaybackMatch>>,
        transcript_echo: Arc<Mutex<TranscriptEcho>>,
    ) -> Self {
        let post_window_s = (config.post_speech_echo_window_ms as f64) / 1000.0;
        let state = ControllerState {
            backend: config.backend,
            selected_voice_id: None,
            speaking_rate: config.speaking_rate.clamp(0.5, 2.0),
            volume: config.volume.clamp(0.0, 1.0),
            post_speech_window_s: post_window_s.max(0.0),
            barge_in_min_dbfs: config.barge_in_min_dbfs,
            ptt_active: false,
            active: None,
            realtime_speaking: false,
            speech_ended_at_s: None,
            echo_suppression_until_s: 0.0,
            last_end_was_user_barge_in: false,
            last_spoken_text: None,
            last_spoken_stems: Vec::new(),
            last_barge_in: None,
            total_utterances_spoken: 0,
            total_barge_ins: 0,
            total_echo_chunks_suppressed: 0,
            total_echo_transcripts_suppressed: 0,
        };
        Self {
            sanitizer: SpeechTextSanitizer::with_config(config.sanitizer),
            sink,
            synthesizer,
            playback_match,
            transcript_echo,
            muted: Arc::new(AtomicBool::new(false)),
            controller_gen: Arc::new(AtomicU64::new(0)),
            state: Arc::new(Mutex::new(state)),
            detector: Mutex::new(LiveBargeInDetector::new(config.barge_in_vad_threshold)),
            epoch: Instant::now(),
        }
    }

    pub fn sanitizer(&self) -> &SpeechTextSanitizer {
        &self.sanitizer
    }

    /// Sanitizes `raw_text` using this controller's [`SpeechTextSanitizer`] without speaking it.
    pub fn prepare_speech(&self, raw_text: &str) -> SanitizedSpeech {
        self.sanitizer.sanitize(raw_text)
    }

    pub fn now_secs(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    pub fn generation(&self) -> u64 {
        self.controller_gen.load(Ordering::Acquire)
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Acquire)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Release);
        if muted {
            let _ = self.barge_in(BargeInReason::Muted);
        }
    }

    pub fn selected_voice_id(&self) -> Option<String> {
        self.lock_state().selected_voice_id.clone()
    }

    pub fn set_voice_id(&self, voice_id: Option<String>) {
        self.lock_state().selected_voice_id = voice_id.filter(|v| !v.trim().is_empty());
    }

    pub fn backend(&self) -> VoiceBackBackend {
        self.lock_state().backend
    }

    pub fn set_backend(&self, backend: VoiceBackBackend) {
        self.lock_state().backend = backend;
    }

    pub fn speaking_rate(&self) -> f32 {
        self.lock_state().speaking_rate
    }

    pub fn set_speaking_rate(&self, rate_multiplier: f32) {
        self.lock_state().speaking_rate = rate_multiplier.clamp(0.5, 2.0);
    }

    pub fn volume(&self) -> f32 {
        self.lock_state().volume
    }

    pub fn set_volume(&self, volume: f32) {
        self.lock_state().volume = volume.clamp(0.0, 1.0);
    }

    /// Marks Push-to-Talk held state; pressing PTT (`active == true`) while speaking immediately
    /// triggers a `< 30 ms` [`BargeInReason::PushToTalk`] interrupt.
    pub fn set_ptt_active(&self, active: bool) {
        let should_barge = {
            let mut st = self.lock_state();
            st.ptt_active = active;
            active && (st.active.is_some() || st.realtime_speaking)
        };
        if should_barge {
            let _ = self.barge_in(BargeInReason::PushToTalk);
        }
    }

    pub fn is_speaking(&self) -> bool {
        let st = self.lock_state();
        st.active.is_some() || st.realtime_speaking
    }

    pub fn in_post_speech_echo_window(&self) -> bool {
        self.in_post_speech_echo_window_at(self.now_secs())
    }

    /// Returns `true` when `now_s` falls strictly within the `320 ms` post-speech echo window
    /// `[speech_ended_at_s, speech_ended_at_s + 0.320)`.
    pub fn in_post_speech_echo_window_at(&self, now_s: f64) -> bool {
        let st = self.lock_state();
        if st.active.is_some() || st.realtime_speaking {
            return false;
        }
        st.speech_ended_at_s
            .is_some_and(|start| now_s >= start && now_s < st.echo_suppression_until_s)
    }

    pub fn is_echo_suppression_active(&self) -> bool {
        self.is_echo_suppression_active_at(self.now_secs())
    }

    /// Returns `true` while actively speaking **or** during the `320 ms` post-speech echo window.
    pub fn is_echo_suppression_active_at(&self, now_s: f64) -> bool {
        let st = self.lock_state();
        if st.active.is_some() || st.realtime_speaking {
            return true;
        }
        st.speech_ended_at_s
            .is_some_and(|start| now_s >= start && now_s < st.echo_suppression_until_s)
    }

    pub fn remaining_echo_suppression_ms(&self) -> u64 {
        self.remaining_echo_suppression_ms_at(self.now_secs())
    }

    pub fn remaining_echo_suppression_ms_at(&self, now_s: f64) -> u64 {
        let st = self.lock_state();
        let Some(start) = st.speech_ended_at_s else {
            return 0;
        };
        if st.active.is_some()
            || st.realtime_speaking
            || now_s < start
            || now_s >= st.echo_suppression_until_s
        {
            return 0;
        }
        let remaining_ms = (st.echo_suppression_until_s - now_s) * 1000.0;
        (remaining_ms - 1e-6).ceil().max(1.0) as u64
    }

    pub fn phase(&self) -> VoiceBackPhase {
        self.phase_at(self.now_secs())
    }

    pub fn phase_at(&self, now_s: f64) -> VoiceBackPhase {
        if self.is_muted() {
            return VoiceBackPhase::Muted;
        }
        let st = self.lock_state();
        if st.active.is_some() || st.realtime_speaking {
            VoiceBackPhase::Speaking
        } else if st
            .speech_ended_at_s
            .is_some_and(|start| now_s >= start && now_s < st.echo_suppression_until_s)
        {
            VoiceBackPhase::PostSpeechEchoSuppression
        } else {
            VoiceBackPhase::Idle
        }
    }

    pub fn last_spoken_text(&self) -> Option<String> {
        self.lock_state().last_spoken_text.clone()
    }

    pub fn last_barge_in(&self) -> Option<BargeInReceipt> {
        self.lock_state().last_barge_in.clone()
    }

    pub fn playback_match(&self) -> Arc<Mutex<PlaybackMatch>> {
        Arc::clone(&self.playback_match)
    }

    pub fn transcript_echo(&self) -> Arc<Mutex<TranscriptEcho>> {
        Arc::clone(&self.transcript_echo)
    }

    pub fn telemetry(&self) -> VoiceBackTelemetry {
        let now_s = self.now_secs();
        let muted = self.is_muted();
        let st = self.lock_state();
        let speaking = st.active.is_some() || st.realtime_speaking;
        let in_window = !speaking
            && st
                .speech_ended_at_s
                .is_some_and(|start| now_s >= start && now_s < st.echo_suppression_until_s);
        let phase = if muted {
            VoiceBackPhase::Muted
        } else if speaking {
            VoiceBackPhase::Speaking
        } else if in_window {
            VoiceBackPhase::PostSpeechEchoSuppression
        } else {
            VoiceBackPhase::Idle
        };
        let remaining = if in_window {
            let remaining_ms = (st.echo_suppression_until_s - now_s) * 1000.0;
            (remaining_ms - 1e-6).ceil().max(1.0) as u64
        } else {
            0
        };
        VoiceBackTelemetry {
            phase,
            generation: self.generation(),
            muted,
            backend: st.backend,
            selected_voice_id: st.selected_voice_id.clone(),
            remaining_echo_suppression_ms: remaining,
            last_spoken_text: st.last_spoken_text.clone(),
            last_barge_in: st.last_barge_in.clone(),
            total_utterances_spoken: st.total_utterances_spoken,
            total_barge_ins: st.total_barge_ins,
            total_echo_chunks_suppressed: st.total_echo_chunks_suppressed,
            total_echo_transcripts_suppressed: st.total_echo_transcripts_suppressed,
        }
    }

    /// Streams raw realtime model PCM16 audio directly to the speaker sink with automatic
    /// [`PlaybackMatch`] echo tracking.
    pub fn push_realtime_pcm16(&self, sample_rate_hz: u32, samples: &[i16]) {
        if self.is_muted() || samples.is_empty() || sample_rate_hz == 0 {
            return;
        }
        let sink_gen = self.sink.generation();
        self.lock_state().realtime_speaking = true;
        self.sink
            .enqueue_realtime_chunk(sample_rate_hz, samples, sink_gen);
    }

    /// Marks the end of a streamed realtime voice turn and opens the `320 ms` post-speech
    /// echo suppression window.
    pub fn finish_realtime_turn(&self) {
        self.finish_realtime_turn_at(self.now_secs());
    }

    pub fn finish_realtime_turn_at(&self, now_s: f64) {
        let mut st = self.lock_state();
        if st.realtime_speaking {
            st.realtime_speaking = false;
            st.speech_ended_at_s = Some(now_s);
            st.echo_suppression_until_s = now_s + st.post_speech_window_s;
            st.last_end_was_user_barge_in = false;
        }
    }

    /// Sanitizes `raw_text` (`<= 2` crisp sentences, no Markdown/URLs/paths) and speaks it
    /// asynchronously in the background. Returns the [`SanitizedSpeech`] queued, or `None` if
    /// muted, headless, or empty after sanitization.
    pub fn speak_async(&self, raw_text: impl AsRef<str>) -> Option<SanitizedSpeech> {
        let (sanitized, _rx) = self.start_sanitized_reply(raw_text.as_ref()).ok()?;
        Some(sanitized)
    }

    /// Sanitizes `raw_text` (`<= 2` crisp sentences, no Markdown/URLs/paths), pipelines synthesis
    /// sentence-by-sentence into the audio sink, awaits actual speaker hardware drain, and
    /// automatically opens the `320 ms` post-speech echo suppression window on completion.
    pub fn speak_and_wait(
        &self,
        raw_text: impl AsRef<str>,
    ) -> impl Future<Output = Result<SanitizedSpeech, VoiceError>> + Send + 'static {
        let state = match self.start_sanitized_reply(raw_text.as_ref()) {
            Ok((_preview, rx)) => Ok(rx),
            Err(e) => Err(Some(e)),
        };
        SpeakCompletionFuture { state }
    }

    fn start_sanitized_reply(
        &self,
        raw_text: &str,
    ) -> Result<
        (
            SanitizedSpeech,
            oneshot::Receiver<Result<SanitizedSpeech, VoiceError>>,
        ),
        VoiceError,
    > {
        if self.is_muted() {
            return Err(VoiceError::AudioDevice("Spoken replies are muted".into()));
        }
        if !self.sink.can_play() {
            return Err(VoiceError::AudioDevice("No active speaker endpoint".into()));
        }

        let sanitized = self.sanitizer.sanitize(raw_text);
        if sanitized.is_empty() {
            return Err(VoiceError::AudioDevice(
                "Empty spoken reply after sanitization".into(),
            ));
        }

        // Supersede any in-flight utterance cleanly before capturing the fresh sink generation.
        if self.is_speaking() {
            let _ = self.barge_in(BargeInReason::SupersededByNewReply);
        }

        let utterance_gen = self.controller_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let sink_gen = self.sink.generation();
        let cancel = Arc::new(UtteranceCancelToken::new());
        let audio_enqueued = Arc::new(AtomicBool::new(false));
        let (tx, rx) = oneshot::channel();
        let completion_tx = Arc::new(Mutex::new(Some(tx)));

        let (backend, voice_id, rate, volume) = {
            let mut st = self.lock_state();
            st.active = Some(ActiveUtteranceSlot {
                utterance_gen,
                audio_enqueued: Arc::clone(&audio_enqueued),
                sanitized_text: sanitized.text.clone(),
                cancel: Arc::clone(&cancel),
                completion_tx: Arc::clone(&completion_tx),
            });
            (
                st.backend,
                st.selected_voice_id.clone(),
                st.speaking_rate,
                st.volume,
            )
        };

        let sink = Arc::clone(&self.sink);
        let synthesizer = Arc::clone(&self.synthesizer);
        let muted = Arc::clone(&self.muted);
        let controller_gen = Arc::clone(&self.controller_gen);
        let state = Arc::clone(&self.state);
        let transcript_echo = Arc::clone(&self.transcript_echo);
        let epoch = self.epoch;
        let worker_sanitized = sanitized.clone();

        let spawn_res = std::thread::Builder::new()
            .name("skystrike-voice-back".into())
            .spawn(move || {
                let interrupted_err =
                    || VoiceError::AudioDevice("Speech playback interrupted".into());

                let run = || -> Result<SanitizedSpeech, VoiceError> {
                    let mut last_receipt = None;
                    for (idx, sentence) in worker_sanitized.sentences.iter().enumerate() {
                        if cancel.is_cancelled()
                            || muted.load(Ordering::Acquire)
                            || controller_gen.load(Ordering::Acquire) != utterance_gen
                            || sink.generation() != sink_gen
                        {
                            return Err(interrupted_err());
                        }

                        let (pcm_rate, raw_pcm) = synthesizer.synthesize_sentence(
                            sentence,
                            backend,
                            voice_id.as_deref(),
                            rate,
                            volume,
                            &cancel,
                        )?;
                        let clean_pcm = trim_and_declick_pcm16(&raw_pcm, pcm_rate);
                        if pcm_rate == 0 || clean_pcm.is_empty() {
                            return Err(VoiceError::AudioDevice(
                                "Speech synthesis returned no audio".into(),
                            ));
                        }

                        if cancel.is_cancelled()
                            || muted.load(Ordering::Acquire)
                            || controller_gen.load(Ordering::Acquire) != utterance_gen
                            || sink.generation() != sink_gen
                        {
                            return Err(interrupted_err());
                        }

                        let played_rx = sink
                            .enqueue_utterance(pcm_rate, &clean_pcm, sink_gen)
                            .ok_or_else(interrupted_err)?;

                        if idx == 0 {
                            audio_enqueued.store(true, Ordering::Release);
                            let now_s = epoch.elapsed().as_secs_f64();
                            if let Ok(mut te) = transcript_echo.lock() {
                                te.record_tts(&worker_sanitized.text, now_s);
                            }
                            if let Ok(mut st) = state.lock()
                                && st
                                    .active
                                    .as_ref()
                                    .is_some_and(|a| a.utterance_gen == utterance_gen)
                            {
                                st.last_spoken_text = Some(worker_sanitized.text.clone());
                                st.last_spoken_stems =
                                    echo_stems_for_window(&worker_sanitized.text);
                            }
                        }
                        last_receipt = Some(played_rx);
                    }

                    let Some(final_rx) = last_receipt else {
                        return Err(interrupted_err());
                    };
                    // Blocks on hardware padding drain; instant `flush_immediate()` disconnects
                    // the sender so this thread exits in <1 ms on barge-in.
                    final_rx.recv().map_err(|_| interrupted_err())?;

                    if cancel.is_cancelled()
                        || muted.load(Ordering::Acquire)
                        || controller_gen.load(Ordering::Acquire) != utterance_gen
                        || sink.generation() != sink_gen
                    {
                        return Err(interrupted_err());
                    }

                    let end_s = epoch.elapsed().as_secs_f64();
                    if let Ok(mut te) = transcript_echo.lock() {
                        te.record_tts(&worker_sanitized.text, end_s);
                    }
                    let mut still_current = false;
                    if let Ok(mut st) = state.lock()
                        && st
                            .active
                            .as_ref()
                            .is_some_and(|a| a.utterance_gen == utterance_gen)
                    {
                        st.active = None;
                        st.speech_ended_at_s = Some(end_s);
                        st.echo_suppression_until_s = end_s + st.post_speech_window_s;
                        st.last_end_was_user_barge_in = false;
                        st.last_spoken_text = Some(worker_sanitized.text.clone());
                        st.last_spoken_stems = echo_stems_for_window(&worker_sanitized.text);
                        st.total_utterances_spoken += 1;
                        still_current = true;
                    }
                    if still_current {
                        Ok(worker_sanitized)
                    } else {
                        Err(interrupted_err())
                    }
                };

                let outcome = run();
                if outcome.is_err()
                    && let Ok(mut st) = state.lock()
                    && st
                        .active
                        .as_ref()
                        .is_some_and(|a| a.utterance_gen == utterance_gen)
                {
                    st.active = None;
                }
                if let Ok(mut guard) = completion_tx.lock()
                    && let Some(sender) = guard.take()
                {
                    let _ = sender.send(outcome);
                }
            });

        if let Err(e) = spawn_res {
            let mut st = self.lock_state();
            if st
                .active
                .as_ref()
                .is_some_and(|a| a.utterance_gen == utterance_gen)
            {
                st.active = None;
            }
            return Err(VoiceError::AudioDevice(format!(
                "Cannot spawn voice-back worker: {e}"
            )));
        }

        Ok((sanitized, rx))
    }

    /// Immediately interrupts all active or synthesizing speech in `< 30 ms` (typically `< 1 ms`),
    /// flushing the speaker sink, waking any SAPI5 synthesis thread via Win32 event, resolving
    /// awaiting futures, and opening the `320 ms` post-speech echo suppression window.
    pub fn barge_in(&self, reason: BargeInReason) -> BargeInReceipt {
        self.barge_in_at(reason, self.now_secs())
    }

    /// Clock-injected variant of [`Self::barge_in`] for deterministic timing tests.
    pub fn barge_in_at(&self, reason: BargeInReason, now_s: f64) -> BargeInReceipt {
        let t0 = Instant::now();
        let prev_gen = self.controller_gen.load(Ordering::Acquire);
        let new_gen = self.controller_gen.fetch_add(1, Ordering::AcqRel) + 1;

        let (had_active, slot_opt, echo_until) = {
            let mut st = self.lock_state();
            let slot = st.active.take();
            let was_realtime = st.realtime_speaking;
            st.realtime_speaking = false;
            let interrupted = slot.is_some() || was_realtime;
            let user_barge = matches!(
                reason,
                BargeInReason::VoiceActivity
                    | BargeInReason::SpokenStopCommand
                    | BargeInReason::PushToTalk
            );
            let had_played_audio = was_realtime
                || slot
                    .as_ref()
                    .is_some_and(|s| s.audio_enqueued.load(Ordering::Acquire));

            if interrupted {
                st.total_barge_ins += 1;
                if had_played_audio {
                    st.speech_ended_at_s = Some(now_s);
                    st.echo_suppression_until_s = now_s + st.post_speech_window_s;
                    st.last_end_was_user_barge_in = user_barge;
                }
            }
            (interrupted, slot, st.echo_suppression_until_s)
        };

        // Outside `state` lock: signal Win32 cancel event, flush speaker hardware, record played
        // echo, and notify any awaiting caller immediately without waiting on worker thread join!
        let mut played_text_to_note = None;
        let mut pending_waiter = None;
        if let Some(slot) = slot_opt {
            slot.cancel.signal();
            if slot.audio_enqueued.load(Ordering::Acquire) {
                played_text_to_note = Some(slot.sanitized_text);
            }
            if let Ok(mut tx_guard) = slot.completion_tx.lock() {
                pending_waiter = tx_guard.take();
            }
        }

        self.sink.flush_immediate();

        if let Some(played_text) = played_text_to_note
            && let Ok(mut te) = self.transcript_echo.lock()
        {
            te.record_tts(&played_text, now_s);
        }

        if let Some(tx) = pending_waiter {
            let _ = tx.send(Err(VoiceError::AudioDevice(format!(
                "Speech playback interrupted ({reason:?})"
            ))));
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let receipt = BargeInReceipt {
            interrupted: had_active,
            interrupted_generation: prev_gen,
            new_generation: new_gen,
            reason,
            latency_ms,
            within_30ms_budget: latency_ms < (BARGE_IN_DEADLINE_MS as f64),
            echo_suppression_until_s: echo_until,
        };

        self.lock_state().last_barge_in = Some(receipt.clone());
        receipt
    }

    /// Immediately stops speaking (`Esc` / stop alias around [`Self::barge_in`]).
    pub fn stop_speaking(&self) -> BargeInReceipt {
        self.barge_in(BargeInReason::EscapeAbort)
    }

    /// Processes an incoming `16 kHz` mono PCM16 microphone chunk (typically `20 ms` = `320`
    /// samples):
    /// 1. Subtracts pure loudspeaker echo via [`PlaybackMatch`].
    /// 2. While speaking, triggers `< 30 ms` instant barge-in if overlaid human voice is detected.
    /// 3. Inside the `320 ms` post-speech echo suppression window after natural completion,
    ///    suppresses room-reverb tails unless overridden by PTT or strong close-talk barge-in.
    pub fn process_mic_chunk_16k(&self, pcm_16k: &mut [i16]) -> MicGateDecision {
        self.process_mic_chunk_16k_at(pcm_16k, self.now_secs())
    }

    /// Clock-injected variant of [`Self::process_mic_chunk_16k`].
    pub fn process_mic_chunk_16k_at(&self, pcm_16k: &mut [i16], now_s: f64) -> MicGateDecision {
        if pcm_16k.is_empty() {
            return MicGateDecision::Passthrough;
        }

        let (is_speaking, in_post_window, remaining_ms, ptt_active, user_barged, min_dbfs) = {
            let st = self.lock_state();
            let speaking = st.active.is_some() || st.realtime_speaking;
            let in_window = !speaking
                && st
                    .speech_ended_at_s
                    .is_some_and(|start| now_s >= start && now_s < st.echo_suppression_until_s);
            let rem = if in_window {
                ((st.echo_suppression_until_s - now_s) * 1000.0)
                    .ceil()
                    .max(1.0) as u64
            } else {
                0
            };
            (
                speaking,
                in_window,
                rem,
                st.ptt_active,
                st.last_end_was_user_barge_in,
                st.barge_in_min_dbfs,
            )
        };

        // Run `PlaybackMatch` (`24 kHz`) whenever speaking or inside the post-speech window.
        if is_speaking || in_post_window {
            let mut mirror_24k = resample_mono_i16(pcm_16k, 16_000, VOICE_BACK_SAMPLE_RATE_HZ);
            let cancelled_by_match = !mirror_24k.is_empty()
                && self
                    .playback_match
                    .lock()
                    .is_ok_and(|mut pm| pm.filter_mic_chunk(&mut mirror_24k, now_s));
            if cancelled_by_match {
                pcm_16k.fill(0);
                self.lock_state().total_echo_chunks_suppressed += 1;
                return if is_speaking {
                    MicGateDecision::SuppressedPlaybackEcho
                } else {
                    MicGateDecision::SuppressedPostSpeechWindow { remaining_ms }
                };
            }
        }

        if is_speaking {
            if ptt_active {
                let receipt = self.barge_in_at(BargeInReason::PushToTalk, now_s);
                return MicGateDecision::TriggeredBargeIn {
                    latency_ms: receipt.latency_ms,
                    new_generation: receipt.new_generation,
                };
            }
            let voice_barge = self
                .detector
                .lock()
                .map(|mut det| det.detect_voice_barge_in(pcm_16k, min_dbfs))
                .unwrap_or(false);
            if voice_barge {
                let receipt = self.barge_in_at(BargeInReason::VoiceActivity, now_s);
                return MicGateDecision::TriggeredBargeIn {
                    latency_ms: receipt.latency_ms,
                    new_generation: receipt.new_generation,
                };
            }
            return MicGateDecision::Passthrough;
        }

        if in_post_window {
            // Preserve the user's ongoing voice right after they barged in or while holding PTT.
            if ptt_active || user_barged {
                return MicGateDecision::Passthrough;
            }
            // During the 320 ms post-speech reverb decay window after natural TTS completion,
            // suppress diffuse room reverberation unless a strong close-talk voice overrides it.
            let strong_override = self
                .detector
                .lock()
                .map(|mut det| det.detect_voice_barge_in(pcm_16k, (min_dbfs + 10.0).min(-20.0)))
                .unwrap_or(false);
            if strong_override {
                self.lock_state().last_end_was_user_barge_in = true;
                return MicGateDecision::Passthrough;
            }
            pcm_16k.fill(0);
            self.lock_state().total_echo_chunks_suppressed += 1;
            return MicGateDecision::SuppressedPostSpeechWindow { remaining_ms };
        }

        // Idle listening: adaptively update the OpenSky room floor estimate.
        if let Ok(mut det) = self.detector.lock() {
            det.room.update_quiet(pcm_16k);
        }
        MicGateDecision::Passthrough
    }

    /// Processes a `24 kHz` mono PCM16 microphone chunk (resampling to `16 kHz` only for neural
    /// barge-in classification when needed).
    pub fn process_mic_chunk_24k_at(&self, pcm_24k: &mut [i16], now_s: f64) -> MicGateDecision {
        if pcm_24k.is_empty() {
            return MicGateDecision::Passthrough;
        }
        let mut pcm_16k = resample_mono_i16(pcm_24k, VOICE_BACK_SAMPLE_RATE_HZ, 16_000);
        let decision = self.process_mic_chunk_16k_at(&mut pcm_16k, now_s);
        if matches!(
            decision,
            MicGateDecision::SuppressedPlaybackEcho
                | MicGateDecision::SuppressedPostSpeechWindow { .. }
        ) {
            pcm_24k.fill(0);
        }
        decision
    }

    /// Evaluates a recognized STT transcript against urgent barge-in stop/confirmation phrases,
    /// `TranscriptEcho` (`10 s` stem-LCS), and the `320 ms` post-speech echo suppression window.
    pub fn filter_transcript(&self, transcript: &str) -> TranscriptGateDecision {
        self.filter_transcript_at(transcript, self.now_secs())
    }

    /// Clock-injected variant of [`Self::filter_transcript`].
    pub fn filter_transcript_at(&self, transcript: &str, now_s: f64) -> TranscriptGateDecision {
        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return TranscriptGateDecision::AllowUser;
        }

        // Priority Rule 1: Explicit `"stop"` / `"cancel"` / `"wait"` / `"yes"` / `"no"` ALWAYS
        // passes through, and interrupts active TTS in <30 ms if currently speaking!
        if let Some(reason) = classify_barge_in_priority(trimmed) {
            if self.is_speaking() {
                let _ = self.barge_in_at(reason, now_s);
            }
            return TranscriptGateDecision::AllowBargeInPriority;
        }

        // Rule 2: Full 10-second `TranscriptEcho` stem-LCS check (>= 4 words, >= 80% coverage).
        let is_full_echo = self
            .transcript_echo
            .lock()
            .is_ok_and(|mut te| te.is_self_echo(trimmed, now_s));
        if is_full_echo {
            self.lock_state().total_echo_transcripts_suppressed += 1;
            return TranscriptGateDecision::SuppressedSelfEcho;
        }

        // Rule 3: Inside the `320 ms` post-speech echo suppression window, catch 1–3 word
        // trailing echo fragments (e.g. `"export button"` right after `"I clicked the export button."`)
        // that fall under `TranscriptEcho`'s 4-word general floor.
        let remaining_ms = self.remaining_echo_suppression_ms_at(now_s);
        if remaining_ms > 0 {
            let heard_stems = echo_stems_for_window(trimmed);
            if !heard_stems.is_empty() {
                let matches_recent_tail = {
                    let st = self.lock_state();
                    !st.ptt_active
                        && !st.last_spoken_stems.is_empty()
                        && is_ordered_stem_subsequence(&heard_stems, &st.last_spoken_stems)
                };
                if matches_recent_tail {
                    self.lock_state().total_echo_transcripts_suppressed += 1;
                    return TranscriptGateDecision::SuppressedPostSpeechWindow { remaining_ms };
                }
            }
        }

        // Genuine user transcript while TTS is still speaking triggers barge-in immediately.
        if self.is_speaking() {
            let _ = self.barge_in_at(BargeInReason::VoiceActivity, now_s);
        }
        TranscriptGateDecision::AllowUser
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ControllerState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct SpeakCompletionFuture {
    state: Result<oneshot::Receiver<Result<SanitizedSpeech, VoiceError>>, Option<VoiceError>>,
}

impl Future for SpeakCompletionFuture {
    type Output = Result<SanitizedSpeech, VoiceError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        match &mut self.state {
            Ok(rx) => match std::pin::Pin::new(rx).poll(cx) {
                std::task::Poll::Ready(Ok(res)) => std::task::Poll::Ready(res),
                std::task::Poll::Ready(Err(_)) => std::task::Poll::Ready(Err(
                    VoiceError::AudioDevice("Speech worker stopped".into()),
                )),
                std::task::Poll::Pending => std::task::Poll::Pending,
            },
            Err(err_slot) => std::task::Poll::Ready(Err(err_slot.take().unwrap_or_else(|| {
                VoiceError::AudioDevice("Speech future polled after completion".into())
            }))),
        }
    }
}

fn echo_stems_for_window(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .take(128)
        .map(simple_window_stem)
        .collect()
}

fn simple_window_stem(w: &str) -> String {
    let mut s = w.to_ascii_lowercase();
    if s.ends_with("'s") {
        s.truncate(s.len() - 2);
    }
    if !s.is_ascii() || s.len() <= 3 {
        return s;
    }
    for (suffix, keep) in [
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ed", ""),
        ("s", ""),
    ] {
        if s.ends_with(suffix) && s.len() - suffix.len() >= 3 && !s.ends_with("ss") {
            s.truncate(s.len() - suffix.len());
            s.push_str(keep);
            break;
        }
    }
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

fn is_ordered_stem_subsequence(needle: &[String], haystack: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let mut matched = 0usize;
    for item in haystack {
        if item == &needle[matched] {
            matched += 1;
            if matched == needle.len() {
                return true;
            }
        }
    }
    false
}

// ============================================================================
// 7. Unit & Concurrency Verification Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    struct SyntheticToneSynthesizer {
        delay_ms: u64,
    }

    impl VoiceBackSynthesizer for SyntheticToneSynthesizer {
        fn synthesize_sentence(
            &self,
            sentence: &str,
            _backend: VoiceBackBackend,
            _voice_id: Option<&str>,
            _rate_multiplier: f32,
            _volume: f32,
            cancel: &UtteranceCancelToken,
        ) -> Result<(u32, Vec<i16>), VoiceError> {
            let slice_ms = 5u64;
            let mut waited = 0u64;
            while waited < self.delay_ms {
                if cancel.is_cancelled() {
                    return Err(VoiceError::AudioDevice(
                        "Synthetic synthesis cancelled".into(),
                    ));
                }
                let step = slice_ms.min(self.delay_ms - waited);
                std::thread::sleep(Duration::from_millis(step));
                waited += step;
            }
            if cancel.is_cancelled() {
                return Err(VoiceError::AudioDevice(
                    "Synthetic synthesis cancelled".into(),
                ));
            }
            let len = (sentence.len().max(12) * 120).min(9_600);
            let pcm: Vec<i16> = (0..len)
                .map(|i| (((i as f64) * 0.17).sin() * 11_000.0) as i16)
                .collect();
            Ok((VOICE_BACK_SAMPLE_RATE_HZ, pcm))
        }
    }

    fn build_virtual_controller(
        synth_delay_ms: u64,
    ) -> (Arc<VoiceBackController>, Arc<VirtualVoiceBackSink>) {
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let te = Arc::new(Mutex::new(TranscriptEcho::new()));
        let sink = Arc::new(VirtualVoiceBackSink::new(Arc::clone(&pm), true));
        let synth = Arc::new(SyntheticToneSynthesizer {
            delay_ms: synth_delay_ms,
        });
        let ctrl = Arc::new(VoiceBackController::with_custom_pipeline(
            VoiceBackConfig::default(),
            sink.clone(),
            synth,
            pm,
            te,
        ));
        (ctrl, sink)
    }

    #[test]
    fn sanitizer_enforces_at_most_two_crisp_sentences_and_preserves_versions_and_titles() {
        let raw = "Dr. Smith released SkyStrike v0.4.0 at 9.30 today! \
                   It cuts latency below 3.5 ms (e.g. Chrome and Notepad). \
                   This third sentence should never be spoken aloud. \
                   And this fourth sentence is also dropped.";
        let out = sanitize_speech_detailed(raw);
        assert_eq!(out.sentence_count, 2);
        assert!(out.truncated);
        assert_eq!(
            out.sentences[0],
            "Dr. Smith released SkyStrike v0.4.0 at 9.30 today!"
        );
        assert_eq!(
            out.sentences[1],
            "It cuts latency below 3.5 ms (e.g. Chrome and Notepad)."
        );
        assert!(!out.text.contains("third sentence"));
        assert!(!out.text.contains("fourth sentence"));
    }

    #[test]
    fn sanitizer_strips_markdown_code_blocks_links_html_and_coordinates() {
        let raw = "## Build Complete\n\
                   - [x] Opened **Google Chrome** at (x=420, y=310) and checked [Release Notes](https://github.com/skystrike/releases) with `<30ms` response!\n\
                   ```rust\n\
                   fn secret_code() { println!(\"never speak this\"); }\n\
                   ```\n\
                   - Ran `cargo build --release` in `std::sync::Arc` and clicked `Save As`.\n\
                   - Extra trailing bullet.";
        let out = sanitize_speech_detailed(raw);
        assert!(out.stripped_markdown);
        assert_eq!(out.stripped_urls, 1);
        assert!(out.truncated);
        assert_eq!(out.sentence_count, 2);
        assert_eq!(
            out.text,
            "Build Complete. Opened Google Chrome and checked Release Notes with <30ms response!"
        );
        assert!(!out.text.contains("secret_code"));
        assert!(!out.text.contains("https://"));
        assert!(!out.text.contains("420"));
        assert!(out.text.contains("<30ms"));

        // Verify human UI label inside backticks (`Save As`) unwraps while CLI flags strip:
        let inline = sanitize_speech_text("Clicked `Save As` after running `--release`.");
        assert_eq!(inline, "Clicked Save As after running.");
    }

    #[test]
    fn sanitizer_strips_windows_and_unix_paths_and_urls_while_preserving_yes_no_slashes() {
        let raw = "Saved screenshot to C:\\Users\\Neil's Room\\.cargo\\bin\\rustfmt.exe and \
                   loaded config from /etc/skystrike/settings.toml. \
                   Answer yes/no in Guide/Drive mode (see https://docs.skystrike.ai/voice?x=1) \
                   or check crates/skystrike-voice/src/os_voice_back.rs.";
        let out = sanitize_speech_detailed(raw);
        assert_eq!(out.sentence_count, 2);
        assert!(out.stripped_paths >= 3);
        assert_eq!(out.stripped_urls, 1);
        assert!(!out.text.contains("C:\\"));
        assert!(!out.text.contains("rustfmt"));
        assert!(!out.text.contains("/etc/"));
        assert!(!out.text.contains("os_voice_back.rs"));
        assert!(!out.text.contains("https://"));
        assert!(out.text.contains("yes/no"));
        assert!(out.text.contains("Guide/Drive"));
        assert_eq!(out.sentences[0], "Saved screenshot and loaded config.");
        assert_eq!(
            out.sentences[1],
            "Answer yes/no in Guide/Drive mode or check."
        );
    }

    #[test]
    fn sanitizer_truncates_runaway_unpunctuated_text_and_handles_code_only_input() {
        let empty_code =
            "```python\nimport os\nprint(os.getcwd())\n```\nhttps://example.com C:\\temp\\a.log";
        let res = sanitize_speech_detailed(empty_code);
        assert!(res.is_empty());
        assert_eq!(res.sentence_count, 0);

        let long_runon = (0..60)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let clamped = sanitize_speech_detailed(&long_runon);
        assert_eq!(clamped.sentence_count, 1);
        assert!(clamped.truncated);
        assert!(clamped.text.ends_with('.'));
        assert!(clamped.text.split_whitespace().count() <= DEFAULT_MAX_WORDS_PER_SENTENCE);
    }

    fn test_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio current-thread runtime")
    }

    #[test]
    fn instant_barge_in_interrupts_slow_synthesis_and_playback_well_under_30ms() {
        let rt = test_runtime();
        // 1) Barge-in mid-synthesis (synthesizer would take 240 ms if not interrupted instantly).
        let (ctrl, sink) = build_virtual_controller(240);
        let waiter = ctrl.speak_and_wait("Opening Chrome right now. Navigating to your dashboard.");
        std::thread::sleep(Duration::from_millis(10));
        assert!(ctrl.is_speaking());

        let t0 = Instant::now();
        let receipt = ctrl.barge_in(BargeInReason::VoiceActivity);
        let await_res = rt.block_on(waiter);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(receipt.interrupted);
        assert!(
            receipt.within_30ms_budget,
            "barge-in took {} ms",
            receipt.latency_ms
        );
        assert!(receipt.latency_ms < 30.0);
        assert!(
            wall_ms < 30.0,
            "speak_and_wait future must resolve in <30ms on barge-in, took {wall_ms:.2} ms"
        );
        assert!(await_res.is_err());
        assert_eq!(sink.queued_samples(), 0);

        // 2) Barge-in during active queued speaker playback.
        let (ctrl2, sink2) = build_virtual_controller(0);
        let waiter2 =
            ctrl2.speak_and_wait("First sentence plays fast. Second sentence queues behind.");
        let deadline = Instant::now() + Duration::from_secs(1);
        while sink2.queued_samples() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(sink2.queued_samples() > 0);

        let receipt2 = ctrl2.barge_in(BargeInReason::EscapeAbort);
        assert!(receipt2.interrupted);
        assert!(receipt2.within_30ms_budget);
        assert!(receipt2.latency_ms < 30.0);
        assert_eq!(sink2.queued_samples(), 0);
        assert!(rt.block_on(waiter2).is_err());
    }

    #[test]
    fn post_speech_echo_suppression_enforces_exact_320ms_window_and_allows_stop() {
        let rt = test_runtime();
        let (ctrl, sink) = build_virtual_controller(0);
        let fut = ctrl.speak_and_wait("I clicked the export button. Your report is ready.");

        let deadline = Instant::now() + Duration::from_secs(1);
        while sink.queued_samples() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        // Drain virtual hardware so playback finishes naturally.
        sink.simulate_hardware_drain();
        let spoken = rt.block_on(fut).expect("playback should succeed");
        assert_eq!(spoken.sentence_count, 2);

        let end_s = ctrl
            .lock_state()
            .speech_ended_at_s
            .expect("speech_ended_at_s recorded");

        // Boundary checks across [0 ms, 160 ms, 319 ms, 320 ms, 321 ms]:
        assert!(ctrl.in_post_speech_echo_window_at(end_s + 0.000));
        assert_eq!(
            ctrl.phase_at(end_s + 0.000),
            VoiceBackPhase::PostSpeechEchoSuppression
        );
        assert_eq!(ctrl.remaining_echo_suppression_ms_at(end_s + 0.000), 320);

        assert!(ctrl.in_post_speech_echo_window_at(end_s + 0.160));
        assert_eq!(ctrl.remaining_echo_suppression_ms_at(end_s + 0.160), 160);

        assert!(ctrl.in_post_speech_echo_window_at(end_s + 0.319));
        assert_eq!(ctrl.remaining_echo_suppression_ms_at(end_s + 0.319), 1);

        // At exactly +320 ms (end_s + 0.320), the 320 ms window has expired!
        let exact_end = ctrl.lock_state().echo_suppression_until_s;
        assert!((exact_end - (end_s + 0.320)).abs() < 1e-9);
        assert!(!ctrl.in_post_speech_echo_window_at(exact_end));
        assert_eq!(ctrl.remaining_echo_suppression_ms_at(exact_end), 0);
        assert_eq!(ctrl.phase_at(exact_end), VoiceBackPhase::Idle);

        // Inside the 320 ms window:
        // a) Room-reverb mic chunk (-38 dBFS) is zeroed:
        let mut reverb_mic = vec![420i16; 320];
        let mic_dec = ctrl.process_mic_chunk_16k_at(&mut reverb_mic, end_s + 0.120);
        assert!(matches!(
            mic_dec,
            MicGateDecision::SuppressedPostSpeechWindow { .. }
        ));
        assert!(reverb_mic.iter().all(|&s| s == 0));

        // b) Short 2-word trailing echo transcript ("export button") is suppressed inside 320 ms:
        assert!(matches!(
            ctrl.filter_transcript_at("export button", end_s + 0.180),
            TranscriptGateDecision::SuppressedPostSpeechWindow { .. }
        ));

        // c) Full self-echo (>= 6 words for a >= 6-word reply) is suppressed:
        assert_eq!(
            ctrl.filter_transcript_at(
                "clicked the export button your report is ready",
                end_s + 0.200
            ),
            TranscriptGateDecision::SuppressedSelfEcho
        );

        // d) Urgent spoken `"stop"` and `"yes"` ALWAYS pass right through even at +50 ms!
        assert_eq!(
            ctrl.filter_transcript_at("please stop", end_s + 0.050),
            TranscriptGateDecision::AllowBargeInPriority
        );
        assert_eq!(
            ctrl.filter_transcript_at("yes open it", end_s + 0.080),
            TranscriptGateDecision::AllowBargeInPriority
        );

        // After 320 ms (+325 ms): short non-echo user command & mic audio pass freely!
        let mut user_mic = vec![420i16; 320];
        assert_eq!(
            ctrl.process_mic_chunk_16k_at(&mut user_mic, exact_end + 0.005),
            MicGateDecision::Passthrough
        );
        assert!(user_mic.iter().any(|&s| s != 0));
        assert_eq!(
            ctrl.filter_transcript_at("export button", exact_end + 0.005),
            TranscriptGateDecision::AllowUser
        );
    }

    #[test]
    fn live_mic_cancels_pure_playback_echo_rejects_key_clicks_and_barges_in_on_human_speech() {
        let (ctrl, sink) = build_virtual_controller(0);
        let now_s = ctrl.now_secs();

        // Stream deterministic 24 kHz playback reference into the controller.
        let playback_24k: Vec<i16> = (0..7200)
            .map(|i| (((i as f64) * 0.13).sin() * 12_000.0) as i16)
            .collect();
        ctrl.push_realtime_pcm16(VOICE_BACK_SAMPLE_RATE_HZ, &playback_24k);
        assert!(ctrl.is_speaking());
        assert!(sink.queued_samples() > 0);

        // 1) Pure attenuated loudspeaker echo (24 kHz) -> cancelled, NO false barge-in!
        let mut pure_echo_24k: Vec<i16> = playback_24k[480..960]
            .iter()
            .map(|&s| ((s as f32) * 0.55) as i16)
            .collect();
        let echo_dec = ctrl.process_mic_chunk_24k_at(&mut pure_echo_24k, now_s + 0.03);
        assert_eq!(echo_dec, MicGateDecision::SuppressedPlaybackEcho);
        assert!(pure_echo_24k.iter().all(|&s| s == 0));
        assert!(ctrl.is_speaking());

        // 2) Single sharp mechanical keyboard click (4 samples spike in a 320-sample 20 ms frame) -> rejected!
        let mut key_click_16k = vec![0i16; 320];
        key_click_16k[10] = 24_000;
        key_click_16k[11] = -22_000;
        key_click_16k[12] = 15_000;
        let click_dec = ctrl.process_mic_chunk_16k_at(&mut key_click_16k, now_s + 0.04);
        assert_eq!(click_dec, MicGateDecision::Passthrough);
        assert!(
            ctrl.is_speaking(),
            "transient key click must not trigger false barge-in"
        );

        // 3) Sustained human-level voiced speech frame (20 ms @ 16 kHz) -> triggers <30ms barge-in!
        let mut voice_16k: Vec<i16> = (0..320)
            .map(|i| {
                let f0 = ((i as f64) * 2.0 * std::f64::consts::PI * 185.0 / 16_000.0).sin();
                let f1 = ((i as f64) * 2.0 * std::f64::consts::PI * 740.0 / 16_000.0).sin() * 0.6;
                ((f0 + f1) * 7_500.0) as i16
            })
            .collect();
        let barge_dec = ctrl.process_mic_chunk_16k_at(&mut voice_16k, now_s + 0.06);
        match barge_dec {
            MicGateDecision::TriggeredBargeIn { latency_ms, .. } => {
                assert!(
                    latency_ms < 30.0,
                    "live mic barge-in exceeded 30 ms: {latency_ms}"
                );
            }
            other => panic!("expected TriggeredBargeIn, got {other:?}"),
        }
        assert!(!ctrl.is_speaking());
        assert_eq!(sink.queued_samples(), 0);
        // User's barge-in audio is preserved (NOT zeroed) even inside the subsequent 320 ms window!
        assert!(voice_16k.iter().any(|&s| s != 0));
        let mut followup_voice = voice_16k.clone();
        assert_eq!(
            ctrl.process_mic_chunk_16k_at(&mut followup_voice, now_s + 0.14),
            MicGateDecision::Passthrough
        );
    }

    #[test]
    fn muted_and_headless_controllers_never_update_echo_and_concurrent_ops_never_deadlock() {
        let rt = test_runtime();
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let te = Arc::new(Mutex::new(TranscriptEcho::new()));
        let headless_render = Arc::new(WasapiRenderStream::open_headless(Arc::clone(&pm)));
        let headless_ctrl = VoiceBackController::new(headless_render, pm, te);
        let headless_res = rt.block_on(headless_ctrl.speak_and_wait("Headless check."));
        assert!(headless_res.is_err());
        assert_eq!(headless_ctrl.last_spoken_text(), None);

        let (ctrl, _sink) = build_virtual_controller(15);
        ctrl.set_muted(true);
        let muted_res = ctrl.speak_async("Muted sentence should never play.");
        assert!(muted_res.is_none());
        assert_eq!(ctrl.last_spoken_text(), None);
        assert!(!ctrl.in_post_speech_echo_window());
        ctrl.set_muted(false);

        // Multi-threaded stress: concurrent speak_async + barge_in + mic chunks + transcript filter.
        let mut handles = Vec::new();
        for tid in 0..4 {
            let c = Arc::clone(&ctrl);
            handles.push(std::thread::spawn(move || {
                for step in 0..25 {
                    match (tid + step) % 4 {
                        0 => {
                            let _ = c.speak_async(
                                "Opening **Notepad** at C:\\Windows\\notepad.exe. Ready now!",
                            );
                        }
                        1 => {
                            let r = c.barge_in(BargeInReason::PushToTalk);
                            assert!(r.within_30ms_budget);
                        }
                        2 => {
                            let mut chunk = vec![300i16; 320];
                            let _ = c.process_mic_chunk_16k(&mut chunk);
                        }
                        _ => {
                            let _ = c.filter_transcript("stop");
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked or deadlocked");
        }
    }

    #[test]
    fn windows_sapi_helpers_multilingual_stop_phrases_and_pcm_declick_work() {
        assert_eq!(sapi_lcid_to_bcp47("409"), "en-US");
        assert_eq!(sapi_lcid_to_bcp47("0809;9"), "en-GB");
        assert_eq!(sapi_lcid_to_bcp47("411"), "ja-JP");
        assert_eq!(sapi_lcid_to_bcp47("804"), "zh-CN");

        assert_eq!(sapi_rate_from_multiplier(1.0), 0);
        assert!(sapi_rate_from_multiplier(1.5) > 0);
        assert!(sapi_rate_from_multiplier(0.6) < 0);

        for stop in [
            "Stop!",
            "Please stop.",
            "(coughs) stop now",
            "Hey SkyStrike, cancel",
            "arrête",
            "detener",
            "stopp",
            "停止",
            "やめて",
        ] {
            assert!(
                is_instant_barge_in_phrase(stop),
                "failed to recognize stop phrase: {stop}"
            );
        }
        assert!(!is_instant_barge_in_phrase(
            "stop the background timer in Chrome"
        ));

        // PCM dead-air trim + 3 ms de-click envelope:
        let mut padded = vec![0i16; 2_400]; // 100 ms leading dead air
        padded.extend(vec![10_000i16; 1_200]); // 50 ms tone
        padded.extend(vec![0i16; 4_800]); // 200 ms trailing dead air
        let clean = trim_and_declick_pcm16(&padded, 24_000);
        assert!(clean.len() < 1_600);
        assert_eq!(clean[0], 0);
        assert_eq!(clean[clean.len() - 1], 0);
        assert!(clean[clean.len() / 2] > 9_000);

        let voices = discover_voice_back_voices();
        assert!(voices.iter().all(|v| !v.id.is_empty()));
    }
}
