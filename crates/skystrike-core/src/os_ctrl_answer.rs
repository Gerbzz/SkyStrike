//! Spoken confirmation listener for modal approval questions
//! (clean-room port of `opensky/app/controls/answer.js`).
//!
//! Listens to 20 ms mono PCM16 microphone blocks while a confirmation prompt is
//! open, waits for an initial quiet period so speech from before the question
//! cannot answer it, segments a short reply with a 360 ms pause threshold, and
//! evaluates transcripts so `"Allow"` only matches as the whole sentence while
//! refusals and multilingual stop phrases are intentionally easy to trigger.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Default audio sample rate in Hz when none is specified (`24 kHz`).
pub const DEFAULT_SAMPLE_RATE: u32 = 24_000;

/// Number of consecutive quiet 20 ms blocks required before listening begins
/// (`8 * 20 ms = 160 ms`) so prior speech cannot answer a newly opened prompt.
pub const INITIAL_QUIET_BLOCKS: usize = 8;

/// Number of consecutive quiet 20 ms blocks that end a short approval reply
/// (`18 * 20 ms = 360 ms`).
pub const ANSWER_PAUSE_BLOCKS: usize = 18;

/// Number of consecutive loud 20 ms blocks required to open a speech clip.
pub const ONSET_BLOCKS: usize = 4;

/// Number of 20 ms blocks retained as pre-speech context.
pub const PREFIX_BLOCKS: usize = 14;

/// Cooldown blocks after an overlong clip overflows (`60 * 20 ms = 1200 ms`).
pub const THINKING_BLOCKS: usize = 60;

/// Maximum clip duration in 20 ms blocks (`6000 * 20 ms = 120 s`).
pub const LONGEST_BLOCKS: usize = 6_000;

/// Fixed floor for audible mean-squared PCM16 sample power (`380^2`).
pub const AUDIBLE_POWER_THRESHOLD: f64 = 380.0 * 380.0;

/// Built-in normalized English refusal phrases that always evaluate to `Some(false)`.
pub const REFUSALS: &[&str] = &["no", "cancel", "stop", "dont", "no thanks", "dont do it"];

/// Multilingual whole-utterance stop phrases normalized via [`stop_text`]
/// (matching `opensky/app/phrases.json` + `opensky/app/languages.js`).
const STOP_PHRASES: &[&str] = &[
    "apstājies",
    "arrête",
    "arrêtez",
    "atura't",
    "beidz",
    "berhenti",
    "daina",
    "dakata",
    "dayan",
    "detente",
    "dur",
    "duro nbẹ",
    "dúró",
    "dừng lại",
    "ferma",
    "fermati",
    "hagyd abba",
    "halt",
    "hinto",
    "hou op",
    "jooji",
    "joogso",
    "kwụsị",
    "lopeta",
    "lõpeta",
    "mijanona",
    "misa",
    "nehaj",
    "nustok",
    "oprește-te",
    "para",
    "pare",
    "peatu",
    "prestani",
    "prestaň",
    "przestań",
    "přestaň",
    "simama",
    "stani",
    "stok",
    "stop",
    "stop listening",
    "stopp",
    "sustok",
    "tigil",
    "to'xta",
    "to‘xta",
    "toʻxta",
    "tsaya",
    "ustavi se",
    "yima",
    "zastav",
    "zatrzymaj się",
    "állj",
    "állj meg",
    "σταμάτα",
    "σταματήστε",
    "στοπ",
    "зупинись",
    "остановись",
    "престани",
    "спри",
    "стани",
    "стоп",
    "тоқта",
    "עצור",
    "תעצור",
    "תפסיק",
    "ایست",
    "بس کن",
    "توقف",
    "رک جاؤ",
    "رکو",
    "थांब",
    "थांबा",
    "रुक जाओ",
    "रुकिए",
    "रुको",
    "रोकिनुहोस्",
    "रोक्नुहोस्",
    "स्टॉप",
    "থামুন",
    "থামো",
    "শোনা বন্ধ করুন",
    "শোনা বন্ধ করো",
    "স্টপ",
    "ਰੁਕ ਜਾਓ",
    "ਰੁਕੋ",
    "અટકો",
    "થોભો",
    "நில்",
    "நிறுத்து",
    "நிறுத்துங்கள்",
    "ఆగండి",
    "ఆగు",
    "ఆపండి",
    "ఆపు",
    "ನಿಲ್ಲಿಸಿ",
    "ನಿಲ್ಲಿಸು",
    "നിർത്തുക",
    "നിർത്തൂ",
    "หยุด",
    "ቁም",
    "ቁሚ",
    "ストップ",
    "止まって",
    "止めて",
    "停",
    "停低",
    "停止",
    "停止聆听",
    "停止聆聽",
    "듣기 중지",
    "중지",
];

/// Affirmative and negative button labels for a confirmation prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnswerWords {
    /// Label that grants approval (e.g. `"Allow"` or a localized equivalent).
    pub yes: String,
    /// Label that denies approval (e.g. `"Don’t send"`, `"Cancel"`).
    pub no: String,
}

impl AnswerWords {
    /// Creates a new pair of affirmative and negative prompt labels.
    pub fn new(yes: impl Into<String>, no: impl Into<String>) -> Self {
        Self {
            yes: yes.into(),
            no: no.into(),
        }
    }
}

impl Default for AnswerWords {
    fn default() -> Self {
        Self::new("Allow", "Cancel")
    }
}

/// Measured energy and visual meter level for a PCM16 audio block.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioMeasurement {
    /// Mean squared PCM16 sample amplitude.
    pub mean: f64,
    /// Normalized visual meter level in `[0.0, 1.0]`.
    pub level: f64,
}

/// Cloneable cancellation token mirroring `AbortSignal`, triggered by [`Answer::close`].
#[derive(Debug, Clone)]
pub struct AbortSignal {
    aborted: Arc<AtomicBool>,
}

impl AbortSignal {
    fn new() -> Self {
        Self {
            aborted: Arc::new(AtomicBool::new(false)),
        }
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
    }

    /// Returns `true` once [`Answer::close`] has been called.
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }
}

/// A completed speech utterance ready for local transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerClip {
    /// Monotonically increasing clip sequence number within this [`Answer`] instance.
    pub id: u64,
    /// Sample rate in Hz of the captured mono PCM16 audio.
    pub sample_rate: u32,
    /// Raw little-endian mono PCM16 samples concatenated across the utterance.
    pub pcm16_le: Vec<u8>,
}

impl AnswerClip {
    /// Encodes the clip as a standard 44-byte header RIFF/WAVE mono PCM16 file.
    pub fn to_wav(&self) -> Vec<u8> {
        encode_wav(&self.pcm16_le, self.sample_rate)
    }

    /// Encodes the clip as a `data:audio/wav;base64,...` data URI.
    pub fn to_wav_data_uri(&self) -> String {
        encode_wav_data_uri(&self.pcm16_le, self.sample_rate)
    }
}

/// Result of feeding one audio chunk into [`Answer::push_audio`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioStep {
    /// `true` if the listener was open and the chunk had the exact 20 ms byte length.
    pub accepted: bool,
    /// Visual meter level in `[0.0, 1.0]` computed for an accepted block.
    pub level: Option<f64>,
    /// Emitted utterance clip when a pause or maximum length ends speech.
    pub clip: Option<AnswerClip>,
}

impl AudioStep {
    const fn ignored() -> Self {
        Self {
            accepted: false,
            level: None,
            clip: None,
        }
    }
}

fn non_word_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[^\p{L}\p{M}\p{N}]+").expect("valid static non-word regex-automata pattern")
    })
}

fn stop_phrase_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| STOP_PHRASES.iter().copied().collect())
}

/// Maps fullwidth ASCII forms (`U+FF01..=U+FF5E`) and ideographic space (`U+3000`)
/// to their compatibility ASCII equivalents.
fn compat_ascii_char(c: char) -> char {
    match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32((c as u32) - 0xFEE0).unwrap_or(c),
        '\u{3000}' => ' ',
        _ => c,
    }
}

/// Normalizes text for approval/refusal matching: compatibility-folds fullwidth ASCII,
/// lowercases, strips straight/curly apostrophes, replaces non-letter/mark/number runs
/// with a single space, and trims outer whitespace.
pub fn bare(text: &str) -> String {
    let folded: String = text
        .chars()
        .map(compat_ascii_char)
        .filter(|&c| c != '\'' && c != '’')
        .collect::<String>()
        .to_lowercase();

    let re = non_word_regex();
    let mut out = String::with_capacity(folded.len());
    let mut last = 0;
    for m in re.find_iter(&folded) {
        out.push_str(&folded[last..m.start()]);
        out.push(' ');
        last = m.end();
    }
    out.push_str(&folded[last..]);
    out.trim().to_owned()
}

/// Strips trailing sentence punctuation matching `opensky/app/languages.js`.
fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(['。', '.', '!', '！', '?', '？', '؟', '۔', '।', '።'])
}

/// Normalizes a candidate stop utterance matching `stopText` in `opensky/app/languages.js`.
fn stop_text(text: &str) -> String {
    let lowered = text.to_lowercase().replace('’', "'");
    let stripped = lowered.trim_start();
    let stripped = stripped.strip_prefix('¡').unwrap_or(stripped);
    let mut collapsed = String::with_capacity(stripped.len());
    let mut in_ws = false;
    for ch in stripped.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            collapsed.push(ch);
            in_ws = false;
        }
    }
    let trimmed_end = collapsed.trim_end();
    without_trailing_punctuation(trimmed_end).trim().to_owned()
}

/// Returns `true` if `text` is a whole-utterance spoken stop command in any supported language.
pub fn spoken_stop(text: &str) -> bool {
    let normalized = stop_text(text);
    !normalized.is_empty() && stop_phrase_set().contains(normalized.as_str())
}

/// Evaluates a speech transcript against the prompt's affirmative/negative labels.
///
/// `"Allow"` (or `words.yes`) only returns `Some(true)` when it is the entire normalized
/// utterance. Refusals (`words.no`, [`REFUSALS`], or any multilingual [`spoken_stop`])
/// return `Some(false)`. Unrelated or empty speech returns `None`.
pub fn spoken_answer(text: &str, words: &AnswerWords) -> Option<bool> {
    let said = bare(text);
    if said.is_empty() {
        return None;
    }
    let no = bare(&words.no);
    if said == no || REFUSALS.contains(&said.as_str()) || spoken_stop(text) {
        return Some(false);
    }
    let yes = bare(&words.yes);
    if said == yes || said == "allow" {
        Some(true)
    } else {
        None
    }
}

/// Measures mean squared power and normalized visual meter level (`[0.0, 1.0]`)
/// for a little-endian mono PCM16 byte slice.
pub fn measure_audio(pcm16_le: &[u8]) -> AudioMeasurement {
    let count = pcm16_le.len() / 2;
    let mut power = 0.0_f64;
    for chunk in pcm16_le.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        power += sample * sample;
    }
    let mean = if count > 0 { power / count as f64 } else { 0.0 };
    // Speech sits between about -50 and -15 dB. Map that range to [0, 1].
    let db = 10.0 * (mean / 1_073_741_824.0 + 1e-9).log10();
    let level = ((db + 52.0) / 36.0).clamp(0.0, 1.0);
    AudioMeasurement { mean, level }
}

/// Convenience helper returning only the normalized visual meter level in `[0.0, 1.0]`.
pub fn loudness(pcm16_le: &[u8]) -> f64 {
    measure_audio(pcm16_le).level
}

/// Wraps raw mono PCM16 little-endian audio in a 44-byte RIFF/WAVE container.
pub fn encode_wav(pcm16_le: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = u32::try_from(pcm16_le.len()).unwrap_or(u32::MAX - 36);
    let riff_len = data_len.saturating_add(36);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + pcm16_le.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // Block align
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm16_le);
    out
}

/// Encodes raw mono PCM16 audio as a `data:audio/wav;base64,...` URI.
pub fn encode_wav_data_uri(pcm16_le: &[u8], sample_rate: u32) -> String {
    let wav = encode_wav(pcm16_le, sample_rate);
    let mut uri = String::with_capacity(22 + wav.len().div_ceil(3) * 4);
    uri.push_str("data:audio/wav;base64,");
    encode_base64_into(&wav, &mut uri);
    uri
}

fn encode_base64_into(input: &[u8], out: &mut String) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let n = (*a as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = ((*a as u32) << 16) | ((*b as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
}

fn block_power(pcm16_le: &[u8]) -> f64 {
    let count = pcm16_le.len() / 2;
    if count == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for chunk in pcm16_le.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        sum += sample * sample;
    }
    sum / count as f64
}

/// Adaptive room-noise floor tracker matching `Room` in `opensky/app/speech.js`.
#[derive(Debug, Clone)]
struct RoomFloor {
    levels: VecDeque<f64>,
    floor: f64,
    limit: f64,
}

impl RoomFloor {
    fn new() -> Self {
        Self {
            levels: VecDeque::with_capacity(151),
            floor: 0.0,
            limit: AUDIBLE_POWER_THRESHOLD,
        }
    }

    fn is_loud(&mut self, data: &[u8]) -> bool {
        let level = block_power(data);
        self.levels.push_back(level);
        if self.levels.len() > 150 {
            self.levels.pop_front();
            let mut sorted: Vec<f64> = self.levels.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            self.floor = sorted[7];
            let speech_cap = (4096.0_f64 * 4096.0_f64).max(self.floor * 1.7 * 1.7);
            self.limit = AUDIBLE_POWER_THRESHOLD.max((self.floor * 9.0).min(speech_cap));
        }
        level > self.limit
    }
}

/// Utterance segmenter configured for short approval answers (`pause_blocks = 18`).
#[derive(Debug, Clone)]
struct SpeechSegmenter {
    room: RoomFloor,
    rate: u32,
    pause_blocks: usize,
    parts: Vec<Vec<u8>>,
    active: bool,
    loud: usize,
    quiet: usize,
    sound: usize,
    limit: f64,
    overflow: bool,
}

impl SpeechSegmenter {
    fn new(rate: u32, pause_blocks: usize) -> Self {
        let mut seg = Self {
            room: RoomFloor::new(),
            rate,
            pause_blocks,
            parts: Vec::new(),
            active: false,
            loud: 0,
            quiet: 0,
            sound: 0,
            limit: AUDIBLE_POWER_THRESHOLD,
            overflow: false,
        };
        seg.reset();
        seg
    }

    fn clear(&mut self) {
        self.parts.clear();
        self.active = false;
        self.loud = 0;
        self.quiet = 0;
        self.sound = 0;
    }

    fn reset(&mut self) {
        self.clear();
        self.overflow = false;
    }

    fn settle(&mut self) {
        self.limit = self.room.limit;
        let threshold = self.room.floor * 4.0;
        let clear: Vec<bool> = self
            .parts
            .iter()
            .map(|part| block_power(part) > threshold)
            .collect();
        let first = clear.windows(2).position(|w| w[0] && w[1]);
        let start = match first {
            Some(idx) => idx.saturating_sub(PREFIX_BLOCKS),
            None => self.parts.len().saturating_sub(PREFIX_BLOCKS),
        };
        if start > 0 {
            self.parts.drain(..start);
        }
        self.sound = if first.is_some() {
            clear.into_iter().filter(|&b| b).count()
        } else {
            0
        };
    }

    fn push(&mut self, data: &[u8]) -> Option<Vec<u8>> {
        let expected = (self.rate as usize) / 25;
        if expected == 0 || data.len() != expected {
            return None;
        }
        let loud = self.room.is_loud(data);
        self.parts.push(data.to_vec());

        if self.overflow {
            if self.parts.len() > PREFIX_BLOCKS {
                let drop_count = self.parts.len() - PREFIX_BLOCKS;
                self.parts.drain(..drop_count);
            }
            self.quiet = if loud { 0 } else { self.quiet + 1 };
            if self.quiet < THINKING_BLOCKS {
                return None;
            }
            self.overflow = false;
            self.quiet = 0;
            return None;
        }

        if !self.active {
            if self.parts.len() > PREFIX_BLOCKS {
                self.parts.remove(0);
            }
            self.loud = if loud { self.loud + 1 } else { 0 };
            if self.loud >= ONSET_BLOCKS {
                self.active = true;
                self.sound = ONSET_BLOCKS;
                self.limit = self.room.limit;
            }
            return None;
        }

        if self.room.limit > 2.0 * self.limit {
            self.settle();
        }
        self.loud = if loud { self.loud + 1 } else { 0 };
        if loud {
            self.sound += 1;
        }
        let limit_blocks = self.pause_blocks;
        let talking = loud
            && (self.quiet < self.pause_blocks
                || self.loud >= ONSET_BLOCKS
                || self.quiet >= limit_blocks.saturating_sub(ONSET_BLOCKS));
        self.quiet = if talking { 0 } else { self.quiet + 1 };

        let paused = !loud && self.quiet >= limit_blocks;
        if paused || self.parts.len() >= LONGEST_BLOCKS {
            let total_bytes: usize = self.parts.iter().map(Vec::len).sum();
            let mut pcm = Vec::with_capacity(total_bytes);
            for part in &self.parts {
                pcm.extend_from_slice(part);
            }
            self.clear();
            self.overflow = !paused;
            Some(pcm)
        } else {
            None
        }
    }
}

/// Spoken confirmation listener for an open approval prompt.
///
/// Mirrors `Answer` in `opensky/app/controls/answer.js`:
/// - Rejects any audio chunk whose byte length is not `sample_rate / 25` (20 ms mono PCM16).
/// - Emits a normalized meter level on every accepted block while open.
/// - Requires [`INITIAL_QUIET_BLOCKS`] consecutive quiet blocks (`mean < 380^2`) before
///   forwarding audio to the speech segmenter, so earlier speech cannot answer the prompt.
/// - Uses a 360 ms (`18` blocks) end-of-speech pause to emit clips quickly.
/// - Discards all subsequent audio and late transcripts once [`Answer::close`] is called.
#[derive(Debug)]
pub struct Answer {
    signal: AbortSignal,
    words: AnswerWords,
    quiet: usize,
    speech: SpeechSegmenter,
    next_clip_id: u64,
}

impl Answer {
    /// Creates a new confirmation listener for `sample_rate` Hz mono PCM16 audio.
    ///
    /// A `sample_rate` of `0` falls back to [`DEFAULT_SAMPLE_RATE`] (`24_000` Hz).
    pub fn new(sample_rate: u32, words: AnswerWords) -> Self {
        let rate = if sample_rate == 0 {
            DEFAULT_SAMPLE_RATE
        } else {
            sample_rate
        };
        Self {
            signal: AbortSignal::new(),
            words,
            quiet: 0,
            speech: SpeechSegmenter::new(rate, ANSWER_PAUSE_BLOCKS),
            next_clip_id: 1,
        }
    }

    /// Returns a cloneable cancellation signal that becomes aborted on [`Answer::close`].
    pub fn abort_signal(&self) -> AbortSignal {
        self.signal.clone()
    }

    /// Returns `true` if [`Answer::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.signal.is_aborted()
    }

    /// Returns the configured audio sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.speech.rate
    }

    /// Returns the exact byte length required for each 20 ms mono PCM16 block (`rate / 25`).
    pub fn expected_block_bytes(&self) -> usize {
        (self.speech.rate as usize) / 25
    }

    /// Returns the configured affirmative and negative prompt labels.
    pub fn words(&self) -> &AnswerWords {
        &self.words
    }

    /// Returns how many consecutive initial quiet blocks have been observed (`0..=8`).
    pub fn quiet_blocks(&self) -> usize {
        self.quiet
    }

    /// Returns `true` once the initial quiet guard has passed and the listener is still open.
    pub fn is_listening(&self) -> bool {
        !self.is_closed() && self.quiet >= INITIAL_QUIET_BLOCKS
    }

    /// Processes one raw little-endian mono PCM16 block.
    ///
    /// Returns [`AudioStep::ignored`] if the listener is closed or `bytes.len()` does not
    /// equal [`Answer::expected_block_bytes`].
    pub fn push_audio(&mut self, bytes: &[u8]) -> AudioStep {
        if self.is_closed() {
            return AudioStep::ignored();
        }
        let expected = self.expected_block_bytes();
        if expected == 0 || bytes.len() != expected {
            return AudioStep::ignored();
        }

        let AudioMeasurement { mean, level } = measure_audio(bytes);
        if self.is_closed() {
            return AudioStep {
                accepted: true,
                level: Some(level),
                clip: None,
            };
        }

        if self.quiet < INITIAL_QUIET_BLOCKS {
            self.quiet = if mean < AUDIBLE_POWER_THRESHOLD {
                self.quiet + 1
            } else {
                0
            };
            return AudioStep {
                accepted: true,
                level: Some(level),
                clip: None,
            };
        }

        let clip = self.speech.push(bytes).map(|pcm16_le| {
            let id = self.next_clip_id;
            self.next_clip_id += 1;
            AnswerClip {
                id,
                sample_rate: self.speech.rate,
                pcm16_le,
            }
        });

        AudioStep {
            accepted: true,
            level: Some(level),
            clip,
        }
    }

    /// Evaluates a transcript produced for a captured clip.
    ///
    /// Always returns `None` if [`Answer::close`] has already been called, ensuring late
    /// transcripts are discarded.
    pub fn resolve_transcript(&self, text: &str) -> Option<bool> {
        if self.is_closed() {
            return None;
        }
        spoken_answer(text, &self.words)
    }

    /// Convenience helper combining [`Answer::push_audio`] with synchronous meter,
    /// transcription, and answer callbacks.
    pub fn push_audio_with<L, T, A>(
        &mut self,
        bytes: &[u8],
        mut on_level: L,
        mut transcribe: T,
        mut on_answer: A,
    ) where
        L: FnMut(f64),
        T: FnMut(&AnswerClip, &AbortSignal) -> Option<String>,
        A: FnMut(bool),
    {
        let step = self.push_audio(bytes);
        if let Some(level) = step.level {
            on_level(level);
        }
        if let Some(clip) = step.clip
            && let Some(text) = transcribe(&clip, &self.signal)
            && let Some(decision) = self.resolve_transcript(&text)
        {
            on_answer(decision);
        }
    }

    /// Closes the listener, aborts its [`AbortSignal`], and discards any buffered audio.
    pub fn close(&mut self) {
        self.signal.abort();
        self.speech.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm_block(sample_count: usize, value: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(sample_count * 2);
        let bytes = value.to_le_bytes();
        for _ in 0..sample_count {
            out.extend_from_slice(&bytes);
        }
        out
    }

    fn block_16k(value: i16) -> Vec<u8> {
        pcm_block(320, value)
    }

    #[test]
    fn only_whole_allow_allows_and_no_is_easy() {
        let words = AnswerWords::new("Allow", "Don’t send");
        for text in ["Allow", "allow.", " ALLOW! ", "ＡＬＬＯＷ！"] {
            assert_eq!(spoken_answer(text, &words), Some(true), "text={text}");
        }
        for text in [
            "Don’t send",
            "dont send",
            "No",
            "Cancel",
            "Stop.",
            "¡Para!",
            "停止",
            "Стоп",
            "Arrêtez!",
            "No thanks",
            "Don't do it.",
        ] {
            assert_eq!(spoken_answer(text, &words), Some(false), "text={text}");
        }
        for text in [
            "",
            "   ",
            "allow it to run",
            "I would not allow that",
            "don't allow",
            "yes",
            "a loud",
        ] {
            assert_ne!(spoken_answer(text, &words), Some(true), "text={text}");
        }
        assert_eq!(
            spoken_answer("허용", &AnswerWords::new("허용", "취소")),
            Some(true)
        );
        assert_eq!(
            spoken_answer("취소", &AnswerWords::new("허용", "취소")),
            Some(false)
        );
    }

    #[test]
    fn speech_from_before_question_is_never_an_answer() {
        fn say(
            heard: &mut Answer,
            clips: &mut usize,
            answers: &mut Vec<bool>,
            loud: usize,
            quiet: usize,
        ) {
            for _ in 0..loud {
                heard.push_audio_with(
                    &block_16k(6000),
                    |_| {},
                    |_, _| {
                        *clips += 1;
                        Some("Allow".to_owned())
                    },
                    |yes| answers.push(yes),
                );
            }
            for _ in 0..quiet {
                heard.push_audio_with(
                    &block_16k(0),
                    |_| {},
                    |_, _| {
                        *clips += 1;
                        Some("Allow".to_owned())
                    },
                    |yes| answers.push(yes),
                );
            }
        }

        let mut answers = Vec::new();
        let mut clips = 0usize;
        let mut heard = Answer::new(16_000, AnswerWords::new("Allow", "Cancel"));

        // Still finishing the earlier sentence.
        say(&mut heard, &mut clips, &mut answers, 30, 8);
        assert_eq!(clips, 0);
        assert!(heard.is_listening());

        // New answer after the quiet guard passes.
        say(&mut heard, &mut clips, &mut answers, 12, 30);
        assert_eq!(clips, 1);
        assert_eq!(answers, vec![true]);

        // After closing, further speech is ignored.
        heard.close();
        say(&mut heard, &mut clips, &mut answers, 12, 30);
        assert_eq!(clips, 1);
        assert_eq!(answers, vec![true]);
    }

    #[test]
    fn meter_levels_and_broken_blocks_handled_identically() {
        let mut levels = Vec::new();
        let mut answers = Vec::new();
        let mut heard = Answer::new(16_000, AnswerWords::new("Allow", "Cancel"));

        for _ in 0..4 {
            let step = heard.push_audio(&block_16k(0));
            assert!(step.accepted);
            levels.push(step.level.unwrap());
        }

        // Broken block lengths must neither move the meter nor restart the quiet period.
        for size in [0usize, 1, 639, 642] {
            let broken = vec![127u8; size];
            let step = heard.push_audio(&broken);
            assert!(!step.accepted);
            assert!(step.level.is_none());
            assert!(step.clip.is_none());
        }

        for _ in 0..4 {
            let step = heard.push_audio(&block_16k(0));
            assert!(step.accepted);
            levels.push(step.level.unwrap());
        }
        assert_eq!(levels, vec![0.0; 8]);
        assert_eq!(heard.quiet_blocks(), 8);

        let mid_block = block_16k(1500);
        let step = heard.push_audio(&mid_block);
        levels.push(step.level.unwrap());
        for _ in 0..3 {
            let step = heard.push_audio(&block_16k(6000));
            levels.push(step.level.unwrap());
            assert!(step.clip.is_none());
        }
        assert_eq!(levels[8], loudness(&mid_block));
        assert_eq!(&levels[9..12], &[1.0, 1.0, 1.0]);
        assert!(answers.is_empty());

        for _ in 0..18 {
            heard.push_audio_with(
                &block_16k(0),
                |_| {},
                |_, _| Some("Cancel".to_owned()),
                |yes| answers.push(yes),
            );
        }
        assert_eq!(answers, vec![false]);
        heard.close();
    }

    #[test]
    fn short_chunks_cannot_stand_in_for_quiet_period() {
        let mut clips = 0usize;
        let mut heard = Answer::new(16_000, AnswerWords::new("Allow", "Cancel"));

        for _ in 0..8 {
            let step = heard.push_audio(&[0u8; 2]);
            assert!(!step.accepted);
        }
        assert_eq!(heard.quiet_blocks(), 0);

        for _ in 0..5 {
            if heard.push_audio(&block_16k(6000)).clip.is_some() {
                clips += 1;
            }
        }
        for _ in 0..18 {
            if heard.push_audio(&block_16k(0)).clip.is_some() {
                clips += 1;
            }
        }
        assert_eq!(clips, 0);
        heard.close();
    }

    #[test]
    fn closing_stops_meter_aborts_signal_and_discards_late_allow() {
        let mut levels = Vec::new();
        let mut heard = Answer::new(16_000, AnswerWords::new("Allow", "Cancel"));
        let signal = heard.abort_signal();
        assert!(!signal.is_aborted());

        let mut captured_clip = None;
        for _ in 0..8 {
            let step = heard.push_audio(&block_16k(0));
            levels.push(step.level.unwrap());
        }
        for _ in 0..4 {
            let step = heard.push_audio(&block_16k(6000));
            levels.push(step.level.unwrap());
        }
        for _ in 0..18 {
            let step = heard.push_audio(&block_16k(0));
            levels.push(step.level.unwrap());
            if let Some(clip) = step.clip {
                captured_clip = Some(clip);
            }
        }

        assert!(captured_clip.is_some());
        heard.close();
        assert!(signal.is_aborted());

        let after_close = heard.push_audio(&block_16k(6000));
        assert!(!after_close.accepted);
        assert_eq!(levels.len(), 30);

        // Late "Allow" transcript must be discarded after close().
        assert_eq!(heard.resolve_transcript("Allow"), None);
    }

    #[test]
    fn wav_encoding_and_data_uri_headers_are_valid() {
        let pcm = block_16k(1000);
        let wav = encode_wav(&pcm, 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + pcm.len());
        let rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
        assert_eq!(rate, 16_000);

        let uri = encode_wav_data_uri(&pcm, 16_000);
        assert!(uri.starts_with("data:audio/wav;base64,UklGR"));
    }
}
