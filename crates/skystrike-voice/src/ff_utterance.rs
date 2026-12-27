//! Pure-Rust port of Freefall's `audio/utterance.py`.
//!
//! Pre-planning checks for a push-to-talk or VAD-bounded recording:
//!
//! - [`heard_speech`] / [`heard_speech_i16`]: `false` for digital or near silence, so nothing is
//!   transcribed (or sent to a cloud speech service) without a single loud enough 30 ms window.
//! - [`clean_transcript`]: drops non-speech bracketed annotations written by speech-to-text
//!   engines (`"[BLANK_AUDIO]"`, `"(coughing)"`, `"[gunshot]"`, `"♪"`, fullwidth CJK tags) while
//!   preserving dictated bracketed content and any group containing a digit.
//! - [`is_stop`]: `true` when the whole utterance is a stop word (across English, French, Spanish,
//!   Portuguese, German, Arabic, Hindi, Chinese, Japanese, Korean, and Russian), optionally wrapped
//!   in polite phrases or repeated 2–3 times.
//!
//! Stop words match whole utterances only, so `"stop the timer"` remains a normal task.

use std::collections::HashSet;
use std::sync::LazyLock;

/// Quieter than this in every 30 ms window: digital or near silence.
///
/// Far below speech from any microphone (about -40 to -15 dBFS), so a quiet speaker still gets
/// through; a noisy room does too and is left to the transcript check.
pub const SILENCE_DBFS: f64 = -55.0;

/// Window duration in seconds used by [`heard_speech`] and [`heard_speech_i16`].
pub const SILENCE_WINDOW_S: f64 = 0.03;

/// Floor value returned by [`rms_dbfs`] and [`rms_dbfs_i16`] for empty or zero-energy buffers.
const SILENCE_FLOOR_DBFS: f64 = -120.0;

/// Non-speech annotation words dropped when found inside a bracketed tag (without digits).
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

/// Stop-word phrases prior to [`normalize_for_stop`] normalization.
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

static STOP_WORDS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    RAW_STOP_WORDS
        .iter()
        .map(|w| normalize_for_stop(w))
        .collect()
});

/// Polite words/phrases allowed before or after a stop word (already normalized).
const POLITE_PHRASES: &[&str] = &[
    "hey",
    "ok",
    "okay",
    "please",
    "freefall",
    "s'il te plait",
    "por favor",
    "bitte",
    "من فضلك",
];

/// Computes the RMS level in dBFS for little-endian signed 16-bit PCM bytes.
///
/// Mirrors Freefall's `audio.vad.rms_dbfs`: a trailing odd byte is ignored, and empty or
/// zero-energy buffers return `-120.0`.
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return SILENCE_FLOOR_DBFS;
    }
    let mut acc = 0.0f64;
    for chunk in pcm[..sample_count * 2].as_chunks::<2>().0 {
        let s = f64::from(i16::from_le_bytes(*chunk));
        acc += s * s;
    }
    let mean = acc / sample_count as f64;
    if mean <= 0.0 {
        return SILENCE_FLOOR_DBFS;
    }
    20.0 * (mean.sqrt() / 32768.0).log10()
}

/// Computes the RMS level in dBFS for signed 16-bit PCM samples.
pub fn rms_dbfs_i16(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return SILENCE_FLOOR_DBFS;
    }
    let acc: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    let mean = acc / samples.len() as f64;
    if mean <= 0.0 {
        return SILENCE_FLOOR_DBFS;
    }
    20.0 * (mean.sqrt() / 32768.0).log10()
}

/// Returns `true` if any 30 ms window of little-endian PCM16 audio exceeds [`SILENCE_DBFS`].
pub fn heard_speech(pcm: &[u8], rate: u32) -> bool {
    let step = ((f64::from(rate) * SILENCE_WINDOW_S) as usize)
        .saturating_mul(2)
        .max(2);
    pcm.chunks(step).any(|chunk| rms_dbfs(chunk) > SILENCE_DBFS)
}

/// Returns `true` if any 30 ms window of PCM16 samples exceeds [`SILENCE_DBFS`].
pub fn heard_speech_i16(samples: &[i16], rate: u32) -> bool {
    let step = ((f64::from(rate) * SILENCE_WINDOW_S) as usize).max(1);
    samples
        .chunks(step)
        .any(|chunk| rms_dbfs_i16(chunk) > SILENCE_DBFS)
}

/// Replaces bracketed tags matching Freefall's `_TAGS` (or `_ASCII_TAGS` when `include_fullwidth`
/// is `false`) using `replacer`.
fn replace_tags(
    text: &str,
    include_fullwidth: bool,
    mut replacer: impl FnMut(&str) -> &str,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut iter = text.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        let closing = match ch {
            '[' => Some(']'),
            '(' => Some(')'),
            '*' => Some('*'),
            '（' if include_fullwidth => Some('）'),
            '［' if include_fullwidth => Some('］'),
            '【' if include_fullwidth => Some('】'),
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

/// Returns the replacement for a matched bracketed group: `" "` if it is a non-speech annotation,
/// otherwise the group itself.
fn drop_tag(tag: &str) -> &str {
    let mut has_word = false;
    let mut has_tag_word = false;
    let mut has_digit = false;

    for ch in tag.chars() {
        if ch.is_numeric() {
            has_digit = true;
            break;
        }
    }

    for word in tag.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        has_word = true;
        if TAG_WORD_SET.contains(word.to_lowercase().as_str()) {
            has_tag_word = true;
        }
    }

    if !has_word {
        " "
    } else if has_digit {
        tag
    } else if has_tag_word {
        " "
    } else {
        tag
    }
}

fn has_letter_or_number(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns only the spoken words, or `""` when the transcript contains nothing but noise tags.
///
/// Whether there is speech at all is decided with every bracketed group removed: `"(chuckles)"`,
/// `"[SOUND]"`, or `"(2)"` alone is not a request. Only when spoken words exist outside the groups
/// are dictated non-annotation groups (and any group with digits) kept alongside them.
pub fn clean_transcript(text: &str) -> String {
    let stripped = replace_tags(text, true, |_| " ");
    if !has_letter_or_number(&stripped) {
        return String::new();
    }
    let filtered = replace_tags(text, true, drop_tag);
    collapse_whitespace(&filtered)
}

fn ascii_clean(text: &str) -> String {
    let stripped = replace_tags(text, false, |_| " ");
    if !has_letter_or_number(&stripped) {
        return String::new();
    }
    collapse_whitespace(&stripped)
}

/// Returns `true` for Unicode combining non-spacing marks (`Mn`) dropped by Freefall's `_norm`.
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

/// Folds common precomposed lowercase characters to their NFD base character (with combining marks
/// stripped), matching `unicodedata.normalize("NFD", ...)` followed by dropping category `Mn`.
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
        // Cyrillic NFD decompositions (ё -> е + U+0308, й -> и + U+0306).
        'ё' => 'е',
        'й' => 'и',
        // Arabic hamza forms on alef, waw, and yeh.
        'آ' | 'أ' | 'إ' => 'ا',
        'ؤ' => 'و',
        'ئ' => 'ي',
        other => other,
    }
}

/// Returns `true` for ASCII and common Unicode punctuation characters (category `P`).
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

/// Normalizes text for stop-word matching: lowercase, curly apostrophes normalized to `'`,
/// diacritics and combining marks removed, punctuation (except `'` and `-`) replaced with spaces,
/// whitespace collapsed, and leading/trailing spaces, `'`, and `-` trimmed.
pub fn normalize_for_stop(text: &str) -> String {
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
    collapse_whitespace(&out)
        .trim_matches(|c| c == ' ' || c == '\'' || c == '-')
        .to_string()
}

fn strip_polite_affixes(mut s: &str) -> &str {
    loop {
        let mut stripped = false;
        for &phrase in POLITE_PHRASES {
            if let Some(rest) = s.strip_prefix(phrase)
                && let Some(after_space) = rest.strip_prefix(' ')
            {
                s = after_space;
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }

    loop {
        let mut stripped = false;
        for &phrase in POLITE_PHRASES {
            if let Some(rest) = s.strip_suffix(phrase)
                && let Some(before_space) = rest.strip_suffix(' ')
            {
                s = before_space;
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }

    s.trim()
}

fn is_stop_words(cleaned: &str) -> bool {
    let norm = normalize_for_stop(cleaned);
    let s = strip_polite_affixes(&norm);
    if STOP_WORDS.contains(s) {
        return true;
    }
    // "stop, stop" / "arrête arrête arrête"
    let parts: Vec<&str> = s.split_whitespace().collect();
    matches!(parts.len(), 2 | 3)
        && parts.iter().all(|&p| p == parts[0])
        && STOP_WORDS.contains(parts[0])
}

/// Returns `true` when the whole utterance is a stop word.
///
/// Every bracketed group is removed before matching, dictated or not, so `"(clears throat) Stop."`
/// and `"stop (2)"` both stop a running task. The text is also checked with only ASCII brackets
/// removed, so a fullwidth `"（停止）"` or `"【停止】"` still stops.
pub fn is_stop(text: &str) -> bool {
    let full_stripped = replace_tags(text, true, |_| " ");
    let cleaned_full = if has_letter_or_number(&full_stripped) {
        replace_tags(&clean_transcript(text), true, |_| " ")
    } else {
        String::new()
    };
    is_stop_words(&cleaned_full) || is_stop_words(&ascii_clean(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm16_le(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn rms_dbfs_handles_empty_silence_odd_bytes_and_full_scale() {
        assert_eq!(rms_dbfs(&[]), -120.0);
        assert_eq!(rms_dbfs(&[0xFF]), -120.0);
        assert_eq!(rms_dbfs(&pcm16_le(&[0, 0, 0, 0])), -120.0);
        assert_eq!(rms_dbfs_i16(&[]), -120.0);
        assert_eq!(rms_dbfs_i16(&[0; 16]), -120.0);

        let full_scale = vec![i16::MAX; 160];
        let db = rms_dbfs(&pcm16_le(&full_scale));
        assert!(db > -0.01 && db <= 0.0, "expected ~0 dBFS, got {db}");
        assert!((db - rms_dbfs_i16(&full_scale)).abs() < 1e-12);

        // Trailing odd byte is ignored identically to Python's array("h").frombytes slice.
        let mut with_odd = pcm16_le(&full_scale);
        with_odd.push(0xAB);
        assert_eq!(rms_dbfs(&with_odd), db);
    }

    #[test]
    fn heard_speech_distinguishes_silence_from_short_burst() {
        let rate = 16_000;
        let quiet = vec![0i16; 16_000];
        assert!(!heard_speech(&pcm16_le(&quiet), rate));
        assert!(!heard_speech_i16(&quiet, rate));
        assert!(!heard_speech(&[], rate));
        assert!(!heard_speech_i16(&[], rate));

        // Amplitude ~100 is about -50.3 dBFS (> -55 dBFS threshold).
        let mut burst = vec![0i16; 16_000];
        for s in &mut burst[4800..5280] {
            *s = 120;
        }
        assert!(heard_speech(&pcm16_le(&burst), rate));
        assert!(heard_speech_i16(&burst, rate));

        // Very faint noise (~20 amplitude ≈ -64.3 dBFS) stays below SILENCE_DBFS.
        let faint = vec![20i16; 16_000];
        assert!(!heard_speech(&pcm16_le(&faint), rate));
        assert!(!heard_speech_i16(&faint, rate));

        // rate == 0 does not divide by zero or panic.
        assert!(heard_speech(&pcm16_le(&[500, 500]), 0));
    }

    #[test]
    fn clean_transcript_drops_noise_tags_only_and_keeps_dictated_or_numeric_groups() {
        assert_eq!(clean_transcript(""), "");
        assert_eq!(clean_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(clean_transcript("[ Silence ]"), "");
        assert_eq!(clean_transcript("(coughing)"), "");
        assert_eq!(clean_transcript("(chuckles)"), "");
        assert_eq!(clean_transcript("[SOUND]"), "");
        assert_eq!(clean_transcript("(2)"), "");
        assert_eq!(clean_transcript("♪ ♫"), "");
        assert_eq!(clean_transcript("（音楽）"), "");
        assert_eq!(clean_transcript("［雑音］ 【拍手】"), "");

        assert_eq!(clean_transcript("translate (hello)"), "translate (hello)");
        assert_eq!(
            clean_transcript("search for (2024) revenue"),
            "search for (2024) revenue"
        );
        assert_eq!(
            clean_transcript("wait (pause 2) seconds"),
            "wait (pause 2) seconds"
        );
        assert_eq!(
            clean_transcript("open notes (coughing) now"),
            "open notes now"
        );
        assert_eq!(clean_transcript("play song [BLANK_AUDIO]"), "play song");
        assert_eq!(clean_transcript("hello *laughs* world"), "hello world");
        assert_eq!(clean_transcript("hello [] world"), "hello world");
        assert_eq!(clean_transcript("hello ♪ world ♫"), "hello world");
        assert_eq!(clean_transcript("hello （拍手） world"), "hello world");
        assert_eq!(clean_transcript("hello ［雑音］ world"), "hello world");
        assert_eq!(clean_transcript("hello 【無音】 world"), "hello world");
        assert_eq!(clean_transcript("hello （２） world"), "hello （２） world");
        assert_eq!(
            clean_transcript("hello [unclosed bracket"),
            "hello [unclosed bracket"
        );
        assert_eq!(clean_transcript("*unclosed star"), "*unclosed star");
        assert_eq!(clean_transcript("foo [bar (cough) baz"), "foo [bar baz");
    }

    #[test]
    fn normalize_for_stop_handles_case_accents_arabic_devanagari_and_punctuation() {
        assert_eq!(normalize_for_stop("  Stop!  "), "stop");
        assert_eq!(
            normalize_for_stop("s’il te plaît, arrête!"),
            "s'il te plait arrete"
        );
        assert_eq!(normalize_for_stop("arrête-toi!"), "arrete-toi");
        assert_eq!(normalize_for_stop("-stop-"), "stop");
        assert_eq!(normalize_for_stop("aufhören"), "aufhoren");
        assert_eq!(normalize_for_stop("hör auf"), "hor auf");
        assert_eq!(normalize_for_stop("تَوَقَّفْ!"), "توقف");
        assert_eq!(normalize_for_stop("أوقف"), normalize_for_stop("اوقف"));
        assert_eq!(normalize_for_stop("إلغاء"), normalize_for_stop("الغاء"));
        assert_eq!(normalize_for_stop("रुको।"), "रको");
        assert_eq!(normalize_for_stop("stop’s"), "stop's");
        assert_eq!(normalize_for_stop("I\u{0307}t"), "it");
    }

    #[test]
    fn is_stop_matches_multilingual_whole_utterances_and_rejects_tasks() {
        // English & polite wrappers
        assert!(is_stop("stop"));
        assert!(is_stop("Stop."));
        assert!(is_stop("hey, stop!"));
        assert!(is_stop("ok freefall please stop now"));
        assert!(is_stop("cancel that please"));
        assert!(is_stop("never mind"));
        assert!(is_stop("nevermind"));
        assert!(is_stop("abort"));
        assert!(is_stop("halt"));
        assert!(is_stop("freeze"));

        // Repetitions (2 and 3 allowed, 4 rejected)
        assert!(is_stop("stop, stop"));
        assert!(is_stop("stop, stop, stop"));
        assert!(!is_stop("stop stop stop stop"));
        assert!(is_stop("arrête arrête"));

        // Bracketed tags and fullwidth stops
        assert!(is_stop("(clears throat) Stop."));
        assert!(is_stop("stop (2)"));
        assert!(is_stop("（停止）"));
        assert!(is_stop("【停止】"));
        assert!(is_stop("（音楽） 停止"));

        // Multilingual
        assert!(is_stop("arrête"));
        assert!(is_stop("arrête-toi"));
        assert!(is_stop("s'il te plaît, arrête"));
        assert!(is_stop("arrête ça"));
        assert!(is_stop("por favor para"));
        assert!(is_stop("bitte aufhören"));
        assert!(is_stop("hör auf"));
        assert!(is_stop("تَوَقَّفْ"));
        assert!(is_stop("من فضلك توقف"));
        assert!(is_stop("أوقف"));
        assert!(is_stop("रुको"));
        assert!(is_stop("बंद करो"));
        assert!(is_stop("停下"));
        assert!(is_stop("止めて"));
        assert!(is_stop("ストップ"));
        assert!(is_stop("멈춰"));
        assert!(is_stop("стоп"));
        assert!(is_stop("остановись"));

        // Non-stops
        assert!(!is_stop(""));
        assert!(!is_stop("[BLANK_AUDIO]"));
        assert!(!is_stop("please"));
        assert!(!is_stop("hey please"));
        assert!(!is_stop("stop the timer"));
        assert!(!is_stop("cancel my 3pm meeting"));
        assert!(!is_stop("stop’s"));
        assert!(!is_stop("open firefox"));
    }
}
