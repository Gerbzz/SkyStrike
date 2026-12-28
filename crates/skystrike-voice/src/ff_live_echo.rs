//! Pure-Rust clean-room port of Freefall's `freefall/src/freefall/live/echo.py`.
//!
//! Conservative echo matching for Live voice sessions across two layers:
//!
//! - [`PlaybackMatch`]: matches incoming 20–40 ms (`960–1920` byte, `24 kHz` mono PCM16 LE) mic
//!   packets against a bounded 12 s (`576 KB`) reference buffer of outgoing playback audio using
//!   a 3 kHz decimated delay search followed by a sample-exact least-squares residual check. A
//!   packet is zeroed only when at most 2% of its energy remains after removing the best-scaled
//!   playback echo (about 17 dB down), so a soft barge-in such as `"stop"` still passes through.
//! - [`TranscriptEcho`]: judges final user transcripts against recently noted assistant replies
//!   (up to 8 replies within a 10 s window by default), returning [`Verdict::Echo`],
//!   [`Verdict::Tail`], or [`Verdict::User`]. Handles stem-based LCS matching (tense, plural,
//!   possessive, double-consonant, final-`e`, and person-pronoun folding), CJK per-character
//!   tokenization, multilingual stop-word protection, leading confirmation answers, `"or"` option
//!   selection, cut-off question tails (gated on `played`), and split-utterance continuation via
//!   `heard_to`.
//!
//! This module is intentionally self-contained (zero external crates) and complements the
//! lower-level [`crate::echo`] primitives with full `echo.py` behavioral parity.

use std::collections::HashSet;
use std::fmt;
use std::sync::LazyLock;

/// Expected PCM16 sample rate in Hz for Live playback echo matching.
pub const SAMPLE_RATE_HZ: usize = 24_000;

/// Decimation stride (`24 kHz / 8 = 3 kHz`) for fast coarse delay search.
pub const DECIMATION_STRIDE: usize = 8;

/// Maximum allowance in seconds for client delivery, output buffering, and room echo.
pub const PLAYBACK_LAG_S: f64 = 0.4;

/// Maximum residual energy fraction after subtracting best-scaled playback (`<= 2%`, ~17 dB down).
pub const RESIDUAL_ENERGY_LIMIT: f64 = 0.02;

/// Maximum playback history retained in seconds.
pub const MAX_REFERENCE_SECONDS: usize = 12;

/// Maximum playback history retained in `i16` samples (`12 s * 24 kHz = 288,000`).
pub const MAX_REFERENCE_SAMPLES: usize = MAX_REFERENCE_SECONDS * SAMPLE_RATE_HZ;

/// Maximum playback history retained in bytes (`576 KB`).
pub const MAX_REFERENCE_BYTES: usize = MAX_REFERENCE_SAMPLES * 2;

/// Minimum mic packet size in bytes (`20 ms` at `24 kHz` mono PCM16).
pub const MIN_PACKET_BYTES: usize = 960;

/// Maximum mic packet size in bytes (`40 ms` at `24 kHz` mono PCM16).
pub const MAX_PACKET_BYTES: usize = 1_920;

/// Minimum mic packet size in samples (`480` samples).
pub const MIN_PACKET_SAMPLES: usize = MIN_PACKET_BYTES / 2;

/// Maximum mic packet size in samples (`960` samples).
pub const MAX_PACKET_SAMPLES: usize = MAX_PACKET_BYTES / 2;

/// Default expiry window in seconds for remembered assistant transcripts.
pub const DEFAULT_ECHO_WINDOW_S: f64 = 10.0;

/// Target minimum matched words for echo rejection (or the full reply length when shorter).
pub const ECHO_MIN_WORDS: usize = 6;

/// Hard minimum word count required for an [`Verdict::Echo`] verdict.
pub const ECHO_FLOOR_WORDS: usize = 4;

/// Minimum word count for a held question [`Verdict::Tail`] when all heard words match.
pub const TAIL_FLOOR_WORDS: usize = 2;

/// Minimum fraction of heard transcript stems that must align with a remembered reply.
pub const ECHO_COVER: f64 = 0.8;

/// Maximum number of recent replies retained by [`TranscriptEcho`].
pub const ECHO_KEEP: usize = 8;

/// Maximum number of tokens kept per transcript or reply.
pub const ECHO_MAX_WORDS: usize = 400;

const COARSE_MIN_SCORE_SQ: f64 = 0.76 * 0.76;
const DELAY_LOCK_SCORE_SQ: f64 = 0.85 * 0.85;
const ALIGNED_DELAY_BONUS: f64 = 1.08;
const ALIGNED_DELAY_TOLERANCE_SAMPLES: isize = (SAMPLE_RATE_HZ / 40) as isize;
const FINE_THRESHOLD_ALIGNED: f64 = 0.92;
const FINE_THRESHOLD_UNALIGNED: f64 = 0.98;

fn decode_pcm16_le(pcm: &[u8]) -> Vec<i16> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| i16::from_le_bytes(*chunk))
        .collect()
}

fn downsample(samples: &[i16]) -> Vec<i64> {
    samples
        .as_chunks::<DECIMATION_STRIDE>()
        .0
        .iter()
        .map(|block| block.iter().map(|&s| i64::from(s)).sum())
        .collect()
}

#[inline]
fn dot_i64(a: &[i64], b: &[i64]) -> i128 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

#[inline]
fn dot_i16(a: &[i16], b: &[i16]) -> i128 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

/// Match mic chunks against recent PCM16 playback without muting barge-in.
///
/// Audio can arrive faster than it plays. Tracks the expected playout end while keeping a bounded
/// 12 s reference for the queued reply plus acoustic delay. Never retains the user's mic audio.
#[derive(Debug, Default)]
pub struct PlaybackMatch {
    reference: Vec<i16>,
    end: f64,
    delay: Option<isize>,
}

impl PlaybackMatch {
    /// Creates an empty [`PlaybackMatch`] with no buffered playback reference.
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops the buffered reference, resets the expected playout end, and clears the delay lock.
    pub fn clear(&mut self) {
        self.reference.clear();
        self.end = 0.0;
        self.delay = None;
    }

    /// Returns the last locked acoustic delay estimate in samples, if any.
    pub fn delay(&self) -> Option<isize> {
        self.delay
    }

    /// Returns the expected playout end timestamp in seconds.
    pub fn end(&self) -> f64 {
        self.end
    }

    /// Returns the number of buffered playback reference samples.
    pub fn reference_len(&self) -> usize {
        self.reference.len()
    }

    /// Returns the number of buffered playback reference bytes.
    pub fn reference_bytes_len(&self) -> usize {
        self.reference.len() * 2
    }

    /// Returns `true` when no playback reference audio is buffered.
    pub fn is_empty(&self) -> bool {
        self.reference.is_empty()
    }

    /// Appends outgoing `24 kHz` mono PCM16 LE playback bytes timestamped at `now` seconds.
    ///
    /// Empty or odd-length buffers are ignored without modifying state.
    pub fn append(&mut self, pcm: &[u8], now: f64) {
        if pcm.is_empty() || pcm.len() % 2 != 0 {
            return;
        }
        let samples = decode_pcm16_le(pcm);
        self.append_samples(&samples, now);
    }

    /// Appends outgoing `24 kHz` mono PCM16 playback samples timestamped at `now` seconds.
    pub fn append_samples(&mut self, samples: &[i16], now: f64) {
        if samples.is_empty() {
            return;
        }
        if now > self.end + PLAYBACK_LAG_S {
            self.clear();
        }
        self.end = self.end.max(now) + (samples.len() as f64) / (SAMPLE_RATE_HZ as f64);
        self.reference.extend_from_slice(samples);
        if self.reference.len() > MAX_REFERENCE_SAMPLES {
            let excess = self.reference.len() - MAX_REFERENCE_SAMPLES;
            self.reference.drain(..excess);
        }
    }

    /// Filters a `20–40 ms` (`960–1920` byte) PCM16 LE mic packet timestamped at `now` seconds.
    ///
    /// Returns an all-zero buffer of the same length when the packet is nearly pure echo, or a
    /// copy of `pcm` otherwise. Short tails, oversized packets, and odd-length packets pass
    /// through unchanged.
    pub fn filter(&mut self, pcm: &[u8], now: f64) -> Vec<u8> {
        if now > self.end + PLAYBACK_LAG_S {
            self.clear();
        }
        if self.reference.is_empty()
            || !(MIN_PACKET_BYTES..=MAX_PACKET_BYTES).contains(&pcm.len())
            || pcm.len() % 2 != 0
        {
            return pcm.to_vec();
        }
        let samples = decode_pcm16_le(pcm);
        if self.match_echo(&samples, now) {
            vec![0u8; pcm.len()]
        } else {
            pcm.to_vec()
        }
    }

    /// Filters a `20–40 ms` (`480–960` sample) PCM16 mic chunk in place.
    ///
    /// Zeroes `pcm` and returns `true` only when it is nearly pure echo; otherwise leaves `pcm`
    /// untouched and returns `false`.
    pub fn filter_samples(&mut self, pcm: &mut [i16], now: f64) -> bool {
        if now > self.end + PLAYBACK_LAG_S {
            self.clear();
        }
        if self.reference.is_empty()
            || !(MIN_PACKET_SAMPLES..=MAX_PACKET_SAMPLES).contains(&pcm.len())
        {
            return false;
        }
        if self.match_echo(pcm, now) {
            pcm.fill(0);
            true
        } else {
            false
        }
    }

    fn match_echo(&mut self, mic: &[i16], now: f64) -> bool {
        let ahead_samples =
            ((self.end - now).max(0.0) * (SAMPLE_RATE_HZ as f64)).round_ties_even() as usize;
        if self.reference.len() < ahead_samples + mic.len() {
            return false;
        }
        let end = self.reference.len() - ahead_samples;
        let lag_samples = ((PLAYBACK_LAG_S * (SAMPLE_RATE_HZ as f64)) as usize) + mic.len();
        let start = end.saturating_sub(lag_samples);

        let mic_dec = downsample(mic);
        let power = dot_i64(&mic_dec, &mic_dec);
        if power == 0 {
            return false;
        }

        let ref_dec = downsample(&self.reference[start..end]);
        let n = mic_dec.len();
        if ref_dec.len() < n {
            return false;
        }

        // Predict where this packet would land with zero device latency.
        let expected = ((now - self.end) * (SAMPLE_RATE_HZ as f64)).round_ties_even() as isize
            + (self.reference.len() as isize - mic.len() as isize);

        let mut energy = dot_i64(&ref_dec[..n], &ref_dec[..n]);
        let mut best = COARSE_MIN_SCORE_SQ;
        let mut offset: Option<usize> = None;

        for i in 0..=(ref_dec.len() - n) {
            if i > 0 {
                let add = i128::from(ref_dec[i + n - 1]);
                let sub = i128::from(ref_dec[i - 1]);
                energy += add * add - sub * sub;
            }
            if energy > power {
                let cross = dot_i64(&mic_dec, &ref_dec[i..i + n]);
                let mut score =
                    ((cross as f64) * (cross as f64)) / ((power as f64) * (energy as f64));
                let candidate = start + i * DECIMATION_STRIDE;
                if let Some(prev_delay) = self.delay
                    && (expected - candidate as isize - prev_delay).abs()
                        < ALIGNED_DELAY_TOLERANCE_SAMPLES
                {
                    score *= ALIGNED_DELAY_BONUS;
                }
                if score > best {
                    best = score;
                    offset = Some(candidate);
                }
            }
        }

        let Some(offset) = offset else {
            self.delay = None;
            return false;
        };

        // A similar pitch alone isn't enough. Check the original samples,
        // relaxing the match only for consecutive chunks at the same delay.
        let delay = expected - offset as isize;
        let aligned = self
            .delay
            .is_some_and(|prev| (delay - prev).abs() < ALIGNED_DELAY_TOLERANCE_SAMPLES);
        self.delay = if best >= DELAY_LOCK_SCORE_SQ {
            Some(delay)
        } else {
            None
        };
        let threshold = if aligned {
            FINE_THRESHOLD_ALIGNED
        } else {
            FINE_THRESHOLD_UNALIGNED
        };
        let threshold_sq = threshold * threshold;

        let target = dot_i16(mic, mic);
        if target == 0 {
            return false;
        }
        let first = offset.saturating_sub(DECIMATION_STRIDE / 2);
        let last = offset + DECIMATION_STRIDE / 2;
        let ref_end = (last + mic.len()).min(self.reference.len());
        if ref_end < first + mic.len() {
            return false;
        }
        let reference = &self.reference[first..ref_end];

        for i in 0..=(reference.len() - mic.len()) {
            let part = &reference[i..i + mic.len()];
            let strength = dot_i16(part, part);
            if strength <= target {
                continue;
            }
            let cross = dot_i16(mic, part);
            let fit = (cross as f64) * (cross as f64);
            let target_f = target as f64;
            let strength_f = strength as f64;
            // Correlated is not enough: a soft "stop" under a loud echo still
            // correlates. Zero the packet only when nearly nothing is left
            // once the echo (the best-scaled playback) is taken out of it.
            let residual = target_f - fit / strength_f;
            if fit >= threshold_sq * strength_f * target_f
                && residual <= RESIDUAL_ENERGY_LIMIT * target_f
            {
                return true;
            }
        }
        false
    }
}

/// Non-speech annotation words dropped inside bracketed tags (matching `audio/utterance.py`).
const TAG_WORDS: &[&str] = &[
    "blank",
    "audio",
    "silence",
    "silent",
    "pause",
    "noise",
    "noises",
    "music",
    "laughs",
    "laughing",
    "laughter",
    "cough",
    "coughs",
    "coughing",
    "sigh",
    "sighs",
    "sighing",
    "applause",
    "clapping",
    "claps",
    "beep",
    "beeps",
    "static",
    "gunshot",
    "gunshots",
    "rustling",
    "shuffling",
    "unintelligible",
    "inaudible",
    "indistinct",
    "mumbling",
    "humming",
    "singing",
    "breathing",
    "typing",
    "ringing",
    "barking",
    // Fullwidth CJK engine tags.
    "音楽",
    "雑音",
    "拍手",
    "無音",
    "咳",
    "笑い",
];

static TAG_WORD_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| TAG_WORDS.iter().copied().collect());

/// Stop-word phrases from `audio/utterance.py` prior to normalization.
const RAW_STOP_WORDS: &[&str] = &[
    // English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    // French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    // Spanish, Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    // German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    // Arabic (with and without the article and hamza forms)
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    // Hindi, Chinese, Japanese, Korean, Russian
    "रुको",
    "बंद करो",
    "रुक जाओ",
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
    "стоп",
    "остановись",
    "хватит",
    "отмена",
];

static STOP_WORDS: LazyLock<HashSet<String>> =
    LazyLock::new(|| RAW_STOP_WORDS.iter().map(|w| normalize(w)).collect());

static CJK_STOP_WORDS: LazyLock<Vec<String>> = LazyLock::new(|| {
    STOP_WORDS
        .iter()
        .filter(|w| w.chars().count() > 1 && w.chars().all(is_no_space_script))
        .cloned()
        .collect()
});

/// Words a user often opens with when answering an offer; an assistant reply rarely does.
const ANSWER_WORDS: &[&str] = &[
    "yes", "yeah", "yep", "ok", "okay", "sure", "please", "no", "nope", "oui", "si", "sí", "ja",
    "نعم",
];

static ANSWER_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ANSWER_WORDS.iter().copied().collect());

/// Scripts written without spaces: one token per character.
fn is_no_space_script(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
    )
}

fn replace_tags(text: &str, mut replacer: impl FnMut(&str) -> &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut iter = text.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        let closing = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '*' => Some('*'),
            '（' => Some('）'),
            '［' => Some('］'),
            '【' => Some('】'),
            _ => None,
        };

        if let Some(close) = closing {
            let after_open = start + ch.len_utf8();
            if let Some(rel_end) = text[after_open..].find(close) {
                let end = after_open + rel_end + close.len_utf8();
                out.push_str(replacer(&text[start..end]));
                while let Some(&(idx, _)) = iter.peek() {
                    if idx < end {
                        iter.next();
                    } else {
                        break;
                    }
                }
                continue;
            }
            out.push(ch);
            continue;
        }

        if ch == '♪' || ch == '♫' {
            let mut end = start + ch.len_utf8();
            while let Some(&(idx, next_ch)) = iter.peek() {
                if next_ch == '♪' || next_ch == '♫' {
                    end = idx + next_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            out.push_str(replacer(&text[start..end]));
            continue;
        }

        out.push(ch);
    }

    out
}

fn drop_tag(tag: &str) -> &str {
    let mut has_word = false;
    let mut has_tag_word = false;
    let has_digit = tag.chars().any(char::is_numeric);

    for word in tag.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        has_word = true;
        if TAG_WORD_SET.contains(word.to_lowercase().as_str()) {
            has_tag_word = true;
        }
    }

    if !has_word || (!has_digit && has_tag_word) {
        " "
    } else {
        tag
    }
}

fn clean_transcript(text: &str) -> String {
    let stripped = replace_tags(text, |_| " ");
    if !stripped.chars().any(char::is_alphanumeric) {
        return String::new();
    }
    let filtered = replace_tags(text, drop_tag);
    filtered.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0591}'..='\u{05BD}'
            | '\u{05BF}'
            | '\u{05C1}'..='\u{05C2}'
            | '\u{05C4}'..='\u{05C5}'
            | '\u{05C7}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06DC}'
            | '\u{06DF}'..='\u{06E4}'
            | '\u{06E7}'..='\u{06E8}'
            | '\u{06EA}'..='\u{06ED}'
            | '\u{0900}'..='\u{0902}'
            | '\u{093A}'
            | '\u{093C}'
            | '\u{0941}'..='\u{0948}'
            | '\u{094D}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn fold_base_char(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        'ё' => 'е',
        'й' => 'и',
        'آ' | 'أ' | 'إ' => 'ا',
        'ؤ' => 'و',
        'ئ' => 'ي',
        other => other,
    }
}

fn is_punctuation(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    matches!(
        ch,
        '\u{00A1}'
            | '\u{00AB}'
            | '\u{00B7}'
            | '\u{00BB}'
            | '\u{00BF}'
            | '\u{060C}'
            | '\u{061B}'
            | '\u{061F}'
            | '\u{066A}'
            | '\u{06D4}'
            | '\u{0964}'
            | '\u{0965}'
            | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{205E}'
            | '\u{3001}'..='\u{3003}'
            | '\u{3008}'..='\u{3011}'
            | '\u{3014}'..='\u{301F}'
            | '\u{3030}'
            | '\u{30FB}'
            | '\u{FE50}'..='\u{FE6B}'
            | '\u{FF01}'..='\u{FF03}'
            | '\u{FF05}'..='\u{FF0A}'
            | '\u{FF0C}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF1B}'
            | '\u{FF1F}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF3D}'
            | '\u{FF3F}'
            | '\u{FF5B}'
            | '\u{FF5D}'
            | '\u{FF5F}'..='\u{FF65}'
    )
}

fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for raw in text.replace('’', "'").to_lowercase().chars() {
        if is_combining_mark(raw) {
            continue;
        }
        let ch = fold_base_char(raw);
        if ch != '\'' && ch != '-' && is_punctuation(ch) {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c| c == ' ' || c == '\'' || c == '-')
        .to_string()
}

fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if tokens.len() >= ECHO_MAX_WORDS {
            break;
        }
        if ch.is_whitespace() {
            continue;
        }
        if is_no_space_script(ch) {
            tokens.push(ch.to_string());
            continue;
        }
        let start = idx;
        let mut end = idx + ch.len_utf8();
        while let Some(&(next_idx, next_ch)) = chars.peek() {
            if next_ch.is_whitespace() || is_no_space_script(next_ch) {
                break;
            }
            end = next_idx + next_ch.len_utf8();
            chars.next();
        }
        tokens.push(text[start..end].to_string());
    }
    tokens
}

fn words(text: &str) -> Vec<String> {
    let cleaned = clean_transcript(text);
    let normalized = normalize(&cleaned);
    tokenize(&normalized)
}

/// Counts words in a transcript the same way [`TranscriptEcho`] does: noise tags removed,
/// punctuation normalized, scripts written without spaces counted one character per word, and
/// capped at [`ECHO_MAX_WORDS`].
pub fn word_count(text: &str) -> usize {
    words(text).len()
}

fn is_ascii_consonant(byte: u8) -> bool {
    byte.is_ascii_lowercase() && !matches!(byte, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Normalizes person pronouns and strips English tense, plural, possessive, doubled-consonant,
/// and final-`e` endings so STT paraphrases like `"Scroll ... and click"` match `"I scrolled ...
/// and clicked"`.
fn stem(word: &str) -> String {
    match word {
        "i" | "you" | "we" | "me" | "us" => return "_p".to_string(),
        "my" | "your" | "our" => return "_pp".to_string(),
        _ => {}
    }
    let base = word.strip_suffix("'s").unwrap_or(word);
    if !base.is_ascii() || base.len() <= 3 {
        return base.to_string();
    }
    let mut s = base.to_string();
    for (suffix, keep) in [
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ed", ""),
        ("s", ""),
    ] {
        if s.ends_with(suffix) && s.len() - suffix.len() >= 3 && !s.ends_with("ss") {
            let cut = s.len() - suffix.len();
            s.truncate(cut);
            s.push_str(keep);
            break;
        }
    }
    // stopped -> stopp -> stop
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
        let last = bytes[bytes.len() - 1];
        if is_ascii_consonant(last) {
            s.pop();
        }
    }
    // A final e goes on both sides: saved/save -> sav, files/file -> fil.
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

fn says_stop(words: &[String]) -> bool {
    if words.iter().any(|w| STOP_WORDS.contains(w)) {
        return true;
    }
    if words
        .windows(2)
        .any(|pair| STOP_WORDS.contains(&format!("{} {}", pair[0], pair[1])))
    {
        return true;
    }
    let joined: String = words.iter().map(String::as_str).collect();
    CJK_STOP_WORDS.iter().any(|w| joined.contains(w.as_str()))
}

/// Returns the indices in `b` of a longest common subsequence of `a` and `b`.
fn common_subsequence(a: &[String], b: &[String]) -> Vec<usize> {
    let rows = a.len() + 1;
    let cols = b.len() + 1;
    let mut dp = vec![0u16; rows * cols];

    for (i, x) in a.iter().enumerate() {
        let prev_row = i * cols;
        let cur_row = (i + 1) * cols;
        for (j, y) in b.iter().enumerate() {
            dp[cur_row + j + 1] = if x == y {
                dp[prev_row + j] + 1
            } else {
                dp[prev_row + j + 1].max(dp[cur_row + j])
            };
        }
    }

    let mut i = a.len();
    let mut j = b.len();
    let mut hits = Vec::new();
    while i > 0 && j > 0 {
        if a[i - 1] == b[j - 1] {
            hits.push(j - 1);
            i -= 1;
            j -= 1;
        } else if dp[(i - 1) * cols + j] >= dp[i * cols + j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    hits.reverse();
    hits
}

/// Splits `text` into sentences matching Python's `re.compile(r".+?(?:[.?!]+(?=\s|$)|[。？！]+|$)", re.S)`.
///
/// Periods inside filenames (`"report.pdf"`) or times (`"9.30"`) do not split sentences because
/// they are not followed by whitespace or end-of-string.
fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut iter = text.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if idx == start {
            // `.+?` requires at least one character before any terminator run.
            continue;
        }
        if matches!(ch, '.' | '?' | '!') {
            let mut end = idx + ch.len_utf8();
            while let Some(&(next_idx, next_ch)) = iter.peek() {
                if matches!(next_ch, '.' | '?' | '!') {
                    end = next_idx + next_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            let at_boundary = match iter.peek() {
                None => true,
                Some(&(_, next_ch)) => next_ch.is_whitespace(),
            };
            if at_boundary {
                out.push(&text[start..end]);
                start = end;
            }
        } else if matches!(ch, '。' | '？' | '！') {
            let mut end = idx + ch.len_utf8();
            while let Some(&(next_idx, next_ch)) = iter.peek() {
                if matches!(next_ch, '。' | '？' | '！') {
                    end = next_idx + next_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            out.push(&text[start..end]);
            start = end;
        }
    }

    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnswerKind {
    Or,
    Tail,
}

#[derive(Debug)]
struct Said {
    played: bool,
    stems: Vec<String>,
    sentences: Vec<(usize, usize, bool)>, // (start, end, asks)
    heard_to: Option<usize>,
}

impl Said {
    fn new(text: &str, played: bool) -> Self {
        let mut stems = Vec::new();
        let mut sentences = Vec::new();
        for part in split_sentences(text) {
            if stems.len() >= ECHO_MAX_WORDS {
                break;
            }
            let remaining = ECHO_MAX_WORDS - stems.len();
            let part_stems: Vec<String> = words(part)
                .into_iter()
                .take(remaining)
                .map(|w| stem(&w))
                .collect();
            if !part_stems.is_empty() {
                let trimmed = part.trim_end();
                let asks = trimmed.ends_with('?') || trimmed.ends_with('？');
                let start = stems.len();
                let end = start + part_stems.len();
                sentences.push((start, end, asks));
                stems.extend(part_stems);
            }
        }
        Self {
            played,
            stems,
            sentences,
            heard_to: None,
        }
    }

    fn sentence(&self, idx: usize) -> (usize, usize, bool) {
        self.sentences
            .iter()
            .copied()
            .find(|&(start, end, _)| start <= idx && idx < end)
            .expect("hit index must fall inside a recorded sentence")
    }

    fn leads(&self, hits: &[usize]) -> bool {
        let taken: HashSet<usize> = hits.iter().copied().collect();
        let touched: HashSet<(usize, usize, bool)> =
            hits.iter().map(|&h| self.sentence(h)).collect();
        touched
            .into_iter()
            .any(|(start, _, _)| taken.contains(&start) || taken.contains(&(start + 1)))
    }

    /// Returns `true` when word `i` is an `"or"` left out together with at least one adjacent
    /// word (a whole side of a choice dropped, not merely `"or"` lost in STT).
    fn skips_option(&self, i: usize, taken: &HashSet<usize>) -> bool {
        if self.stems[i] != "or" || taken.contains(&i) {
            return false;
        }
        let mut lo = i;
        while lo > 0 && !taken.contains(&(lo - 1)) {
            lo -= 1;
        }
        let mut hi = i;
        while hi + 1 < self.stems.len() && !taken.contains(&(hi + 1)) {
            hi += 1;
        }
        hi > lo
    }

    fn hear(&mut self, hits: &[usize]) -> Option<AnswerKind> {
        let answer = self.answered(hits);
        if !hits.is_empty() && self.leads(hits) {
            self.heard_to = hits.last().copied();
        }
        answer
    }

    fn answered(&self, hits: &[usize]) -> Option<AnswerKind> {
        if hits.is_empty() || !self.sentences.iter().any(|&(_, _, asks)| asks) {
            return None;
        }
        if self.leads(hits) {
            return None;
        }
        if self.heard_to.is_some_and(|h| hits[0] > h) {
            return None;
        }
        let taken: HashSet<usize> = hits.iter().copied().collect();
        let first = hits[0];
        let last = *hits.last().expect("hits is non-empty");
        if (first..last).any(|i| self.skips_option(i, &taken)) {
            return Some(AnswerKind::Or);
        }
        if hits.iter().all(|&h| self.sentence(h).2) {
            return Some(AnswerKind::Tail);
        }
        None
    }
}

/// Classification of a final user transcript returned by [`TranscriptEcho::verdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// The assistant's own recent words coming back: do not show as user speech; refuse tool calls.
    Echo,
    /// Words that are all from a question the assistant just played, with its opening cut off:
    /// show as user speech, but keep tool calls refused until confirmed.
    Tail,
    /// Genuine user speech (including stop words, leading confirmations, and `"or"` choices).
    User,
}

impl Verdict {
    /// Returns the lowercase wire label used in Freefall (`"echo"`, `"tail"`, or `"user"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Echo => "echo",
            Self::Tail => "tail",
            Self::User => "user",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Drops a user transcript that is the assistant's own recent words.
///
/// [`Self::note`] records what the assistant said or showed; [`Self::verdict`] classifies a final
/// user transcript. An utterance containing a stop word is always [`Verdict::User`], so a spoken
/// `"stop"` always reaches the agent. Pure and clock-injected.
#[derive(Debug)]
pub struct TranscriptEcho {
    window: f64,
    recent: Vec<(f64, Said)>,
}

impl Default for TranscriptEcho {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscriptEcho {
    /// Creates a [`TranscriptEcho`] with the default [`DEFAULT_ECHO_WINDOW_S`] window (`10.0 s`).
    pub fn new() -> Self {
        Self::with_window(DEFAULT_ECHO_WINDOW_S)
    }

    /// Creates a [`TranscriptEcho`] with a custom expiry window in seconds.
    pub fn with_window(window: f64) -> Self {
        Self {
            window,
            recent: Vec::new(),
        }
    }

    /// Returns the configured expiry window in seconds.
    pub fn window(&self) -> f64 {
        self.window
    }

    /// Returns the number of currently remembered replies (prior to pruning on the next verdict).
    pub fn len(&self) -> usize {
        self.recent.len()
    }

    /// Returns `true` when no replies are currently remembered.
    pub fn is_empty(&self) -> bool {
        self.recent.is_empty()
    }

    /// Clears all remembered replies.
    pub fn clear(&mut self) {
        self.recent.clear();
    }

    /// Remembers `text` as the assistant's own words at timestamp `now` seconds.
    ///
    /// `played` indicates whether audio was actually sent to the client (and could therefore come
    /// back through the microphone). Replies shorter than [`ECHO_FLOOR_WORDS`] stems are ignored.
    pub fn note(&mut self, text: &str, now: f64, played: bool) {
        let said = Said::new(text, played);
        if said.stems.len() >= ECHO_FLOOR_WORDS {
            self.recent.push((now, said));
            if self.recent.len() > ECHO_KEEP {
                let excess = self.recent.len() - ECHO_KEEP;
                self.recent.drain(..excess);
            }
        }
    }

    /// Convenience wrapper for [`Self::note`] assuming `played = true` (conservative default).
    pub fn note_played(&mut self, text: &str, now: f64) {
        self.note(text, now, true);
    }

    /// Classifies a final user transcript at timestamp `now` seconds.
    pub fn verdict(&mut self, text: &str, now: f64) -> Verdict {
        self.recent.retain(|(t, _)| now - *t <= self.window);
        let words = words(text);
        // The stop check reads the words as heard: "stopped" is not a stop.
        if words.is_empty() || says_stop(&words) {
            return Verdict::User;
        }
        let heard: Vec<String> = words.iter().map(|w| stem(w)).collect();
        let mut verdict = Verdict::User;

        for (_, reply) in &mut self.recent {
            if ANSWER_SET.contains(words[0].as_str()) && reply.stems[0] != stem(&words[0]) {
                continue; // an answer to this reply, not the reply
            }
            let need = reply.stems.len().clamp(ECHO_FLOOR_WORDS, ECHO_MIN_WORDS);
            let hits = common_subsequence(&heard, &reply.stems);
            // Every reply hears it, also a short "Should I delete": the rest
            // of that question may come next.
            let answer = reply.hear(&hits);
            if (hits.len() as f64) < ECHO_COVER * (heard.len() as f64) {
                continue;
            }
            if answer.is_none() && words.len() >= ECHO_FLOOR_WORDS && hits.len() >= need {
                verdict = Verdict::Echo;
            } else if answer == Some(AnswerKind::Tail)
                && reply.played
                && verdict == Verdict::User
                && (words.len() >= ECHO_FLOOR_WORDS
                    || (TAIL_FLOOR_WORDS <= words.len() && words.len() == hits.len()))
            {
                // A tail is held under the echo floor and size too, from 2 words
                // that are all the question's: "delete them" is a whole echo of
                // "Should I delete them?" cut at the front.
                verdict = Verdict::Tail;
            }
        }

        verdict
    }

    /// Returns `true` when [`Self::verdict`] classifies `text` as [`Verdict::Echo`].
    pub fn is_echo(&mut self, text: &str, now: f64) -> bool {
        self.verdict(text, now) == Verdict::Echo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm16_le(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn playback_match_drops_pure_echo_and_keeps_soft_barge_in() {
        let wave: Vec<i16> = (0..4800)
            .map(|i| {
                let fi = i as f64;
                (12_000.0 * (fi * 0.06 + fi * fi * 0.000_018).sin() + 3_600.0 * (fi * 0.19).sin())
                    as i16
            })
            .collect();

        let mut matcher = PlaybackMatch::new();
        matcher.append(&pcm16_le(&wave[..2400]), 10.0);
        matcher.append(&pcm16_le(&wave[2400..]), 10.0);

        let echo: Vec<i16> = wave[1967..2927]
            .iter()
            .enumerate()
            .map(|(i, &x)| x / 5 + (i % 23) as i16)
            .collect();
        let echo_bytes = pcm16_le(&echo);
        assert_eq!(
            matcher.filter(&echo_bytes, 10.21),
            vec![0u8; echo_bytes.len()]
        );

        // User voice 6 dB and 10 dB below the echo must pass through intact.
        let voice: Vec<f64> = (0..echo.len())
            .map(|i| ((i as f64) * 0.087).sin())
            .collect();
        let echo_power: f64 = echo
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / echo.len() as f64;
        let voice_power: f64 = voice.iter().map(|&v| v * v).sum::<f64>() / voice.len() as f64;

        for below_db in [6.0_f64, 10.0_f64] {
            let gain = (echo_power * 10.0_f64.powf(-below_db / 10.0) / voice_power).sqrt();
            let mixed: Vec<i16> = echo
                .iter()
                .zip(&voice)
                .map(|(&e, &v)| e + (gain * v) as i16)
                .collect();
            let mixed_bytes = pcm16_le(&mixed);
            assert_eq!(
                matcher.filter(&mixed_bytes, 10.21),
                mixed_bytes,
                "soft barge-in {below_db} dB below echo must not be muted"
            );
        }
    }

    #[test]
    fn playback_match_window_expires_and_bounds_reference() {
        let mut matcher = PlaybackMatch::new();
        let chunk: Vec<u8> = [0x00, 0x40, 0x00, 0x20].repeat(480);
        let echo: Vec<u8> = [0x00, 0x10, 0x00, 0x08].repeat(480);

        matcher.append(&chunk, 2.0);
        assert_eq!(matcher.filter(&echo, 2.1), vec![0u8; echo.len()]);
        assert_eq!(matcher.filter(&echo, 3.0), echo);
        assert!(matcher.is_empty());
        assert_eq!(matcher.filter(&echo[..8], 3.0), echo[..8]);

        // Odd-length and empty buffers are ignored without clearing active playback.
        matcher.append(&chunk, 5.0);
        let end_before = matcher.end();
        matcher.append(&[], 100.0);
        matcher.append(&[1, 2, 3], 100.0);
        assert_eq!(matcher.end(), end_before);
        assert!(!matcher.is_empty());

        // Reference is capped at 12 s (576 KB).
        let one_sec = vec![100i16; SAMPLE_RATE_HZ];
        for sec in 0..15 {
            matcher.append_samples(&one_sec, 10.0 + sec as f64);
        }
        assert_eq!(matcher.reference_len(), MAX_REFERENCE_SAMPLES);
        assert_eq!(matcher.reference_bytes_len(), MAX_REFERENCE_BYTES);
    }

    #[test]
    fn playback_match_sample_api_matches_byte_api() {
        let playback: Vec<i16> = (0..4800)
            .map(|i| (((i as f64) * 0.13).sin() * 12_000.0) as i16)
            .collect();
        let mut matcher = PlaybackMatch::new();
        matcher.append_samples(&playback, 1.0);

        let mut pure_echo: Vec<i16> = playback[480..1200]
            .iter()
            .map(|&s| ((s as f32) * 0.6) as i16)
            .collect();
        assert!(matcher.filter_samples(&mut pure_echo, 1.05));
        assert!(pure_echo.iter().all(|&s| s == 0));

        // Out-of-range length passes through.
        let mut too_short = vec![100i16; 100];
        assert!(!matcher.filter_samples(&mut too_short, 1.05));
        assert!(too_short.iter().all(|&s| s == 100));
    }

    #[test]
    fn stem_and_word_count_handle_english_inflections_and_cjk() {
        assert_eq!(stem("I"), "I");
        assert_eq!(stem("i"), "_p");
        assert_eq!(stem("you"), "_p");
        assert_eq!(stem("your"), "_pp");
        assert_eq!(stem("our"), "_pp");
        assert_eq!(stem("stopped"), "stop");
        assert_eq!(stem("scrolled"), stem("scroll"));
        assert_eq!(stem("clicked"), stem("click"));
        assert_eq!(stem("saved"), stem("save"));
        assert_eq!(stem("files"), stem("file"));
        assert_eq!(stem("files's"), "fil");
        assert_eq!(stem("copies"), "copy");
        assert_eq!(stem("copied"), "copy");
        assert_eq!(stem("tries"), "tri");
        assert_eq!(stem("tried"), "tri");
        assert_eq!(stem("glass"), "glas");
        assert_eq!(stem("all"), "all");

        assert_eq!(word_count("[BLANK_AUDIO] hello world"), 2);
        assert_eq!(word_count("你好世界"), 4);
        assert_eq!(word_count("打开Downloads文件夹"), 6);
        assert_eq!(word_count("hello ".repeat(500).as_str()), ECHO_MAX_WORDS);
    }

    #[test]
    fn split_sentences_preserves_filenames_and_times() {
        assert_eq!(
            split_sentences("Opened report.pdf at 9.30. Delete it?"),
            vec!["Opened report.pdf at 9.30.", " Delete it?"]
        );
        assert_eq!(
            split_sentences("Wait... really? Yes!"),
            vec!["Wait...", " really?", " Yes!"]
        );
        assert_eq!(split_sentences("你好。再见？"), vec!["你好。", "再见？"]);
        assert_eq!(split_sentences("a.b.c"), vec!["a.b.c"]);
    }

    #[test]
    fn transcript_echo_rejects_paraphrased_echo_and_passes_stops() {
        let mut echo = TranscriptEcho::new();
        echo.note_played(
            "I scrolled down and clicked the export button on your screen.",
            10.0,
        );
        assert_eq!(
            echo.verdict("Scroll down and click the export button on my screen", 11.0),
            Verdict::Echo
        );
        assert!(echo.is_echo("Scroll down and click the export button", 11.1));

        // Any stop word passes through immediately (English, bigram, CJK).
        assert_eq!(echo.verdict("stop scrolling down now", 11.2), Verdict::User);
        assert_eq!(
            echo.verdict("never mind the export button", 11.2),
            Verdict::User
        );
        assert_eq!(echo.verdict("请停止导出文件", 11.2), Verdict::User);

        // "stopped" is not a stop word.
        echo.note_played("I stopped the download and cleared the queue.", 20.0);
        assert_eq!(
            echo.verdict("I stopped the download and cleared the queue", 21.0),
            Verdict::Echo
        );

        // Replies expire after the configured window.
        assert_eq!(
            echo.verdict("I stopped the download and cleared the queue", 31.0),
            Verdict::User
        );
    }

    #[test]
    fn transcript_echo_handles_answers_or_choices_and_question_tails() {
        let mut echo = TranscriptEcho::new();
        echo.note_played(
            "Should I open the Downloads folder and sort it by date?",
            1.0,
        );

        // Leading confirmation word marks it as the user's answer.
        assert_eq!(
            echo.verdict("Yes, open the Downloads folder and sort it by date", 2.0),
            Verdict::User
        );
        assert_eq!(
            echo.verdict("Sí, open the Downloads folder and sort it by date", 2.1),
            Verdict::User
        );

        // Tail of a played question is held as Verdict::Tail (not Echo, not User).
        assert_eq!(
            echo.verdict("open the Downloads folder and sort it by date", 2.2),
            Verdict::Tail
        );

        // Unplayed question tail is allowed through as Verdict::User.
        let mut unplayed = TranscriptEcho::new();
        unplayed.note(
            "Should I open the Downloads folder and sort it by date?",
            1.0,
            false,
        );
        assert_eq!(
            unplayed.verdict("open the Downloads folder and sort it by date", 2.0),
            Verdict::User
        );

        // Short 2-word tail of a played question is held when all its words match.
        let mut short_q = TranscriptEcho::new();
        short_q.note_played("Should I delete them?", 1.0);
        assert_eq!(short_q.verdict("delete them", 2.0), Verdict::Tail);

        // Choosing one side of an "or" question passes as Verdict::User.
        let mut choice = TranscriptEcho::new();
        choice.note_played(
            "Should I reply to Anna or to Ben about the meeting on Friday?",
            1.0,
        );
        assert_eq!(
            choice.verdict("reply to Ben about the meeting on Friday", 2.0),
            Verdict::User
        );
    }

    #[test]
    fn transcript_echo_tracks_split_utterance_continuation() {
        let mut echo = TranscriptEcho::new();
        echo.note_played(
            "Should I delete the old invoices from last year right now?",
            1.0,
        );
        // First half heard from the start records heard_to even though too short for echo.
        assert_eq!(echo.verdict("Should I delete", 2.0), Verdict::User);
        // Second half continuing after heard_to is classified as Echo rather than Tail.
        assert_eq!(
            echo.verdict("the old invoices from last year right now", 2.5),
            Verdict::Echo
        );
    }

    #[test]
    fn transcript_echo_bounds_recent_replies_and_ignores_short_notes() {
        let mut echo = TranscriptEcho::new();
        echo.note_played("too short", 1.0);
        assert!(echo.is_empty());

        let replies = [
            "alpha beta gamma delta epsilon zeta",
            "one two three four five six",
            "red orange yellow green blue violet",
            "north south east west up down",
            "monday tuesday wednesday thursday friday saturday",
            "spring summer autumn winter solstice equinox",
            "piano violin cello flute trumpet drum",
            "apple banana cherry date elderberry fig",
            "copper silver gold iron zinc nickel",
        ];
        for (i, text) in replies.iter().enumerate() {
            echo.note_played(text, 1.0 + i as f64 * 0.1);
        }
        assert_eq!(echo.len(), ECHO_KEEP);
        assert_eq!(echo.verdict(replies[0], 3.0), Verdict::User);
        assert_eq!(echo.verdict(replies[1], 3.0), Verdict::Echo);
        assert_eq!(echo.verdict(replies[replies.len() - 1], 3.0), Verdict::Echo);
    }
}
