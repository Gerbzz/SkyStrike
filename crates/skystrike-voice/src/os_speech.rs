//! Clean-room pure-Rust port of OpenSky's `speech.js` (`os_speech`):
//!
//! - **Adaptive Room-Noise Floor ([`RoomNoiseFloor`])**: Tracks a rolling 3.0-second (`150` × 20 ms)
//!   power window, taking the 8th quietest block (`sorted[7]`, ~5th percentile) as the true room
//!   floor between speech syllables. Scales the voice threshold to `3×` room amplitude while
//!   clamping to clear speech (`4096²`, or `1.7×` room amplitude in extreme noise) so a spoken
//!   `"Stop"` is always heard and a loud fan/headset still settles and ends its clip. Caps
//!   transient sample peaks (`limit × 4²`) prior to speech onset to reject 1 ms keyboard/mouse
//!   impacts, and settles mid-clip (`settle()`) to trim pre-speech room hum while preserving soft
//!   opening words (`> 2×` room amplitude) plus `280 ms` (`14` blocks) of pre-roll.
//! - **Early Partial Previews**: Emits live provisional transcripts every `300 ms` (`15` blocks)
//!   while `is_quick()` holds (`took < 300 ms` and startup warm-up `< 300 ms`), accelerating to
//!   `160 ms` (`8` blocks) when ongoing desktop work is held (`is_undecided() && is_quick()`).
//!   Backs off (`skip_previews = true`) for the rest of an utterance as soon as a preview misses a
//!   quiet gap.
//! - **Cough & Brief-Noise Rejection**: Skips STT inference completely when settled room audio has
//!   zero clear speech blocks (`sound == 0`), tags clips with `< 15` loud blocks (`< 300 ms`) as
//!   `brief = true`, and routes empty transcripts through [`classify_no_transcript`] /
//!   [`dispatch_no_transcript`] so coughs, throat clears, and door clicks clear provisional preview
//!   text silently instead of surfacing an error banner.
//! - **Pause-for-Thought Joining**: Fires speculative local STT `120 ms` into silence
//!   (`quiet == pause_blocks - 7 == 6`). Fast-ends at `260 ms` (`13` blocks) **only** when the
//!   recognized text is a complete standalone command ([`is_complete_command`]); otherwise gives
//!   the speaker a full `1,200 ms` (`60` blocks) thinking pause to finish sentences like
//!   `"Open the sample document … budget final"`. Ignores 1–3 block mid-pause coughs/clicks
//!   (marking any early transcript `stale` without resetting or ending the pause), grants a full
//!   pause extension on any voice onset in the final `80 ms` (`limit - 4`), bounds speculative work
//!   past `3 s` (`150` blocks) and `30 s` (`1,500` blocks), and protects `120 s` (`6,000`-block)
//!   long dictations via `overflow` continuation gating.
//! - **Instant Spoken `"Stop"` Priority**: Holds next desktop actions via [`OsSpeech::is_unclear`]
//!   and [`OsSpeech::wait_until_clear`] within `80 ms` (`4` blocks) of sound onset during active
//!   work without prematurely aborting on door slams or loud typing; interrupts immediately on the
//!   first recognized partial (`160 ms`) or short-pause (`120 ms`) words, fail-safely interrupts if
//!   local STT errors on an unknown clip during active work, and provides full 58-locale exact
//!   [`is_spoken_stop`] priority matching.

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::watch;

/// Default PCM16 mono sample rate (`24,000 Hz`) matching OpenSky's `Speech` default.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;
/// Fixed frame duration (`20 ms`) expected by [`OsSpeech::push_bytes`] and [`OsSpeech::push_samples`].
pub const BLOCK_DURATION_MS: u32 = 20;
/// Minimum audible RMS amplitude (`380` in signed 16-bit PCM units).
pub const AUDIBLE_AMPLITUDE: f64 = 380.0;
/// Minimum mean-square sample power (`380² = 144,400.0`) considered audible in a quiet room.
pub const AUDIBLE_POWER: f64 = AUDIBLE_AMPLITUDE * AUDIBLE_AMPLITUDE;
/// Clear-speech power ceiling (`4096² = 16,777,216.0`) ensuring spoken `"Stop"` remains reachable
/// over moderately loud rooms (`1700–2300` amplitude).
pub const CLEAR_SPEECH_CEILING_POWER: f64 = 4096.0 * 4096.0;
/// Rolling room-noise observation window (`150` blocks = `3.0 s`).
pub const ROOM_WINDOW_BLOCKS: usize = 150;
/// Sorted index (`7`, i.e. 8th quietest of 150 blocks) representing the true room floor in speech gaps.
pub const ROOM_FLOOR_RANK: usize = 7;
/// Pre-onset rolling audio buffer length (`14` blocks = `280 ms`).
pub const PREROLL_BLOCKS: usize = 14;
/// Pause-for-thought hangover (`60` blocks = `1,200 ms`) allowing mid-sentence hesitation.
pub const THINKING_BLOCKS: usize = 60;
/// Fast pause threshold (`13` blocks = `260 ms`) when local transcription is active.
pub const SHORT_PAUSE_BLOCKS: usize = 13;
/// Lead blocks (`7`) before `pause_blocks` at which speculative early local STT fires (`13 - 7 = 6` = `120 ms`).
pub const EARLY_HEAR_LEAD_BLOCKS: usize = 7;
/// Consecutive loud blocks (`4` = `80 ms`) required to trigger speech onset or mid-pause continuation.
pub const ONSET_BLOCKS: usize = 4;
/// Normal talking blocks (`15` = `300 ms`) between live partial previews.
pub const PREVIEW_BLOCKS: usize = 15;
/// Accelerated talking blocks (`8` = `160 ms`) before partial preview when ongoing work is `undecided` and `quick`.
pub const UNDECIDED_QUICK_PREVIEW_BLOCKS: usize = 8;
/// Minimum buffered blocks (`12` = `240 ms`) required before launching any partial preview.
pub const MIN_PARTIAL_BLOCKS: usize = 12;
/// Maximum buffered blocks (`150` = `3.0 s`) eligible for routine partial previews and `quiet == 6` early guesses.
pub const MAX_EARLY_BLOCKS: usize = 150;
/// Maximum buffered blocks (`1,500` = `30.0 s`) eligible for `quiet >= 13` pause guesses before waiting for full end.
pub const GUESS_BLOCKS: usize = 1_500;
/// Hard maximum clip length (`6,000` blocks = `120.0 s`) before forced submission and `overflow` continuation gating.
pub const LONGEST_BLOCKS: usize = 6_000;
/// Loud-block threshold (`15` blocks = `300 ms`) below which a wordless sound is treated as a brief cough/click.
pub const BRIEF_BLOCKS: usize = 15;
/// Inference latency (`600.0 ms`) above which early speculative guesses per utterance are capped to `1` instead of `2`.
pub const SLOW_TRANSCRIPTION_MS: f64 = 600.0;
/// Maximum local inference latency (`300.0 ms` = `PREVIEW_BLOCKS * 20 ms`) permitted for live mid-speech previews.
pub const PREVIEW_INTERVAL_MS: f64 = (PREVIEW_BLOCKS as f64) * (BLOCK_DURATION_MS as f64);

/// Default fallback message when local STT hears `>= 15` loud blocks with no recognizable words
/// and no custom `missed` handler is installed.
pub const DEFAULT_UNRECOGNIZED_MESSAGE: &str =
    "Whisper didn\u{2019}t recognize a command. Try again or type it.";
/// Standard UI prompt for a non-brief missed voice utterance (`missed(false)` in OpenSky `main.js`).
pub const DEFAULT_MISSED_SPEECH_PROMPT: &str = "Didn\u{2019}t catch that. Try again?";

/// Exact byte length of one `20 ms` mono PCM16 little-endian block (`sample_rate_hz / 25`).
#[inline]
pub const fn block_byte_len(sample_rate_hz: u32) -> usize {
    (sample_rate_hz as usize) / 25
}

/// Exact sample count of one `20 ms` mono PCM16 block (`sample_rate_hz / 50`).
#[inline]
pub const fn block_sample_len(sample_rate_hz: u32) -> usize {
    (sample_rate_hz as usize) / 50
}

/// Converts signed 16-bit PCM samples into little-endian bytes.
pub fn pcm16_samples_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Converts little-endian PCM16 bytes into signed 16-bit samples (ignoring a trailing odd byte if any).
pub fn pcm16_le_bytes_to_samples(pcm_le_bytes: &[u8]) -> Vec<i16> {
    let mut out = Vec::with_capacity(pcm_le_bytes.len() / 2);
    for pair in pcm_le_bytes.as_chunks::<2>().0 {
        out.push(i16::from_le_bytes(*pair));
    }
    out
}

/// Wraps raw little-endian mono PCM16 bytes in a standard 44-byte RIFF/WAVE header.
pub fn encode_wav_bytes(pcm_le_bytes: &[u8], sample_rate_hz: u32) -> Vec<u8> {
    let aligned_len = pcm_le_bytes.len() & !1;
    let data_len = aligned_len as u32;
    let mut wav = Vec::with_capacity(44 + aligned_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&data_len.saturating_add(36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    wav.extend_from_slice(&1u16.to_le_bytes()); // Mono channels = 1
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.saturating_mul(2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // Block align = 2 bytes
    wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample = 16
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm_le_bytes[..aligned_len]);
    wav
}

/// Wraps mono `i16` samples in a standard 44-byte RIFF/WAVE byte buffer.
pub fn encode_wav_samples(samples: &[i16], sample_rate_hz: u32) -> Vec<u8> {
    let aligned_len = samples.len() * 2;
    let data_len = aligned_len as u32;
    let mut wav = Vec::with_capacity(44 + aligned_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&data_len.saturating_add(36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    wav.extend_from_slice(&1u16.to_le_bytes()); // Mono channels = 1
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.saturating_mul(2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // Block align = 2 bytes
    wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample = 16
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// Encodes raw little-endian mono PCM16 bytes as `"data:audio/wav;base64,..."`, matching
/// OpenSky's `wave(data, rate = 24000)`.
pub fn encode_wav_data_url(pcm_le_bytes: &[u8], sample_rate_hz: u32) -> String {
    let wav = encode_wav_bytes(pcm_le_bytes, sample_rate_hz);
    let mut out = String::with_capacity(22 + (wav.len() * 4).div_ceil(3));
    out.push_str("data:audio/wav;base64,");
    BASE64_STANDARD.encode_string(&wav, &mut out);
    out
}

/// Decodes a `"data:audio/wav;base64,..."` URI back into raw WAV bytes (44-byte header + PCM16 data).
pub fn decode_wav_data_url(data_url: &str) -> Option<Vec<u8>> {
    let b64 = data_url.strip_prefix("data:audio/wav;base64,")?;
    BASE64_STANDARD.decode(b64).ok()
}

/// Packaged mono PCM16 utterance carrying raw PCM bytes, 44-byte WAV container, and base64 data URL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WavAudio {
    pub sample_rate_hz: u32,
    pub pcm_bytes: Vec<u8>,
    pub wav_bytes: Vec<u8>,
    pub data_url: String,
}

impl WavAudio {
    /// Constructs a [`WavAudio`] bundle from raw little-endian mono PCM16 bytes.
    pub fn from_pcm_bytes(pcm_bytes: Vec<u8>, sample_rate_hz: u32) -> Self {
        let aligned_len = pcm_bytes.len() & !1;
        let mut pcm_bytes = pcm_bytes;
        pcm_bytes.truncate(aligned_len);
        let wav_bytes = encode_wav_bytes(&pcm_bytes, sample_rate_hz);
        let mut data_url = String::with_capacity(22 + (wav_bytes.len() * 4).div_ceil(3));
        data_url.push_str("data:audio/wav;base64,");
        BASE64_STANDARD.encode_string(&wav_bytes, &mut data_url);
        Self {
            sample_rate_hz,
            pcm_bytes,
            wav_bytes,
            data_url,
        }
    }

    /// Constructs a [`WavAudio`] bundle from mono PCM16 samples.
    pub fn from_samples(samples: &[i16], sample_rate_hz: u32) -> Self {
        Self::from_pcm_bytes(pcm16_samples_to_le_bytes(samples), sample_rate_hz)
    }

    /// Decodes the raw PCM16 payload into `i16` samples.
    pub fn samples(&self) -> Vec<i16> {
        pcm16_le_bytes_to_samples(&self.pcm_bytes)
    }

    /// Total mono PCM16 sample count.
    #[inline]
    pub fn sample_count(&self) -> usize {
        self.pcm_bytes.len() / 2
    }

    /// Utterance duration in milliseconds.
    #[inline]
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate_hz == 0 {
            return 0;
        }
        ((self.sample_count() as u64) * 1_000) / (self.sample_rate_hz as u64)
    }
}

/// Computes mean-square power of little-endian mono PCM16 bytes, capping each sample's squared
/// energy at `ceiling` (`f64::INFINITY` for uncapped power), matching OpenSky's `power(data, ceiling)`.
pub fn power_bytes(pcm_le_bytes: &[u8], ceiling: f64) -> f64 {
    let sample_count = pcm_le_bytes.len() / 2;
    if sample_count == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    if ceiling.is_infinite() && ceiling.is_sign_positive() {
        for pair in pcm_le_bytes.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(*pair) as f64;
            sum += sample * sample;
        }
    } else {
        for pair in pcm_le_bytes.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(*pair) as f64;
            sum += (sample * sample).min(ceiling);
        }
    }
    sum / (sample_count as f64)
}

/// Computes mean-square power of mono PCM16 `i16` samples with per-sample squared ceiling.
pub fn power_samples(samples: &[i16], ceiling: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    if ceiling.is_infinite() && ceiling.is_sign_positive() {
        for &s in samples {
            let sample = s as f64;
            sum += sample * sample;
        }
    } else {
        for &s in samples {
            let sample = s as f64;
            sum += (sample * sample).min(ceiling);
        }
    }
    sum / (samples.len() as f64)
}

/// Returns `true` when uncapped mean-square power exceeds [`AUDIBLE_POWER`] (`380²`),
/// matching OpenSky's `isLoud(data)`.
#[inline]
pub fn is_loud_bytes(pcm_le_bytes: &[u8]) -> bool {
    power_bytes(pcm_le_bytes, f64::INFINITY) > AUDIBLE_POWER
}

/// Returns `true` when uncapped mean-square power of `samples` exceeds [`AUDIBLE_POWER`] (`380²`).
#[inline]
pub fn is_loud_samples(samples: &[i16]) -> bool {
    power_samples(samples, f64::INFINITY) > AUDIBLE_POWER
}

/// Returns `true` if startup warm-up inference latency allows live mid-speech previews at
/// `interval_ms`, matching OpenSky's `canPreviewSpeech(intervalMs)`.
#[inline]
pub fn can_preview_speech(warmup_inference_ms: Option<f64>, interval_ms: f64) -> bool {
    warmup_inference_ms.unwrap_or(0.0) < interval_ms
}

/// Adaptive 3-second (`150`-block) room-noise floor tracker matching OpenSky's `class Room`.
///
/// Speech always contains inter-word and consonant gaps, so once more than `150` blocks (`3.0 s`)
/// have been observed, the 8th quietest block (`sorted[7]`) tracks the ambient room itself even
/// while someone is speaking.
#[derive(Debug, Clone)]
pub struct RoomNoiseFloor {
    levels: VecDeque<f64>,
    floor: f64,
    limit: f64,
    settled: bool,
}

impl Default for RoomNoiseFloor {
    fn default() -> Self {
        Self::new()
    }
}

impl RoomNoiseFloor {
    /// Creates a new [`RoomNoiseFloor`] starting at `floor = 0.0` and `limit = 380²`.
    pub fn new() -> Self {
        Self {
            levels: VecDeque::with_capacity(ROOM_WINDOW_BLOCKS + 1),
            floor: 0.0,
            limit: AUDIBLE_POWER,
            settled: false,
        }
    }

    /// Current estimated ambient room mean-square power (`sorted[7]` of the last `150` blocks).
    #[inline]
    pub fn floor(&self) -> f64 {
        self.floor
    }

    /// Current adaptive voice-detection power threshold.
    #[inline]
    pub fn limit(&self) -> f64 {
        self.limit
    }

    /// Number of blocks currently buffered in the rolling `150`-block window.
    #[inline]
    pub fn observed_blocks(&self) -> usize {
        self.levels.len()
    }

    /// Returns `true` once more than `150` blocks (`3.0 s`) have been observed and `floor` has settled.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Resets the room tracker back to its initial uncalibrated state.
    pub fn reset(&mut self) {
        self.levels.clear();
        self.floor = 0.0;
        self.limit = AUDIBLE_POWER;
        self.settled = false;
    }

    /// Evaluates a `20 ms` little-endian PCM16 block, updating the rolling room floor and returning
    /// whether the block exceeds the adaptive voice limit.
    ///
    /// When `limit_peaks` is `true` (used while waiting for speech onset with local STT enabled),
    /// individual sample peaks are capped at `limit * 4²` so a single 1 ms keyboard key hit cannot
    /// trigger false speech onset.
    pub fn loud_bytes(&mut self, pcm_le_bytes: &[u8], limit_peaks: bool) -> bool {
        let level = power_bytes(pcm_le_bytes, f64::INFINITY);
        self.update_floor(level);
        let limit = self.limit;
        if level <= limit {
            return false;
        }
        let effective = if limit_peaks {
            power_bytes(pcm_le_bytes, limit * 16.0)
        } else {
            level
        };
        effective > limit
    }

    /// Evaluates a `20 ms` mono `i16` sample block against the adaptive room floor.
    pub fn loud_samples(&mut self, samples: &[i16], limit_peaks: bool) -> bool {
        let level = power_samples(samples, f64::INFINITY);
        self.update_floor(level);
        let limit = self.limit;
        if level <= limit {
            return false;
        }
        let effective = if limit_peaks {
            power_samples(samples, limit * 16.0)
        } else {
            level
        };
        effective > limit
    }

    fn update_floor(&mut self, level: f64) {
        self.levels.push_back(level);
        if self.levels.len() > ROOM_WINDOW_BLOCKS {
            self.levels.pop_front();
            let mut buf = [0.0_f64; ROOM_WINDOW_BLOCKS];
            let (front, back) = self.levels.as_slices();
            buf[..front.len()].copy_from_slice(front);
            buf[front.len()..front.len() + back.len()].copy_from_slice(back);
            buf.select_nth_unstable_by(ROOM_FLOOR_RANK, f64::total_cmp);
            self.floor = buf[ROOM_FLOOR_RANK];
            // Three times room amplitude (9x power), capped at clear speech (4096^2) so a spoken
            // "Stop" is always heard, unless the room itself approaches/exceeds clear speech in
            // which case 1.7x room amplitude (2.89x power) ensures requests can still end.
            let three_x = self.floor * 9.0;
            let clear_or_margin = CLEAR_SPEECH_CEILING_POWER.max(self.floor * (1.7_f64 * 1.7_f64));
            self.limit = AUDIBLE_POWER.max(three_x.min(clear_or_margin));
            self.settled = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Instant Spoken "Stop" Priority, Complete-Command Classifier & Cough Filter
// ---------------------------------------------------------------------------

/// Complete 58-locale OpenSky spoken-stop vocabulary (`phrases.json` -> `stop`), pre-normalized
/// via [`normalize_stop_phrase`]. Matches **only** the whole stop utterance in any language so
/// `"Stop"` / `"Stop listening."` / `"¡Para!"` / `"停止"` trigger instant stop without intercepting
/// `"Stop the music"` or `"বন্ধ করো"` ("close it").
const SPOKEN_STOP_PHRASES: &[&str] = &[
    // af / da / en / nl / ro
    "stop",
    "stop listening",
    "hou op",
    // am
    "ቁም",
    "ቁሚ",
    // ar
    "توقف",
    // az / tr
    "dayan",
    "dur",
    // bg / ru / uk
    "спри",
    "стоп",
    "остановись",
    "зупинись",
    // bn
    "থামো",
    "থামুন",
    "স্টপ",
    "শোনা বন্ধ করো",
    "শোনা বন্ধ করুন",
    // ca / es / pt / pt-BR
    "para",
    "atura't",
    "detente",
    "pare",
    // cs / sk
    "zastav",
    "přestaň",
    "prestaň",
    // de / nb / sv
    "stopp",
    "halt",
    // el
    "σταμάτα",
    "σταματήστε",
    "στοπ",
    // et
    "peatu",
    "lõpeta",
    // fa
    "ایست",
    "بس کن",
    // fi
    "lopeta",
    // fil
    "hinto",
    "tigil",
    // fr
    "arrête",
    "arrêtez",
    // gu
    "થોભો",
    "અટકો",
    // ha
    "tsaya",
    "dakata",
    "daina",
    // he
    "עצור",
    "תעצור",
    "תפסיק",
    // hi
    "रुको",
    "रुकिए",
    "रुक जाओ",
    "स्टॉप",
    // hr / sr-Latn
    "stani",
    "prestani",
    // hu
    "állj",
    "állj meg",
    "hagyd abba",
    // id / ms
    "berhenti",
    // ig
    "kwụsị",
    // it
    "fermati",
    "ferma",
    // ja
    "ストップ",
    "止まって",
    "止めて",
    // kk
    "тоқта",
    // kn
    "ನಿಲ್ಲಿಸಿ",
    "ನಿಲ್ಲಿಸು",
    // ko
    "중지",
    "듣기 중지",
    // lt
    "sustok",
    "stok",
    "nustok",
    // lv
    "apstājies",
    "beidz",
    // mg
    "mijanona",
    // ml
    "നിർത്തുക",
    "നിർത്തൂ",
    // mr
    "थांबा",
    "थांब",
    // ne
    "रोक्नुहोस्",
    "रोकिनुहोस्",
    // pa
    "ਰੁਕੋ",
    "ਰੁਕ ਜਾਓ",
    // pl
    "zatrzymaj się",
    "przestań",
    // ro
    "oprește-te",
    // sl
    "ustavi se",
    "nehaj",
    // so
    "jooji",
    "joogso",
    // sr
    "стани",
    "престани",
    // sw
    "simama",
    // ta
    "நிறுத்து",
    "நிறுத்துங்கள்",
    "நில்",
    // te
    "ఆపు",
    "ఆపండి",
    "ఆగు",
    "ఆగండి",
    // th
    "หยุด",
    // ur
    "رکو",
    "رک جاؤ",
    // uz
    "to'xta",
    // vi
    "dừng lại",
    // xh / zu
    "yima",
    "misa",
    // yo
    "dúró",
    "duro nbẹ",
    // yue / zh / zh-Hant
    "停",
    "停低",
    "停止",
    "停止聆听",
    "停止聆聽",
];

#[inline]
fn is_trailing_sentence_punct(c: char) -> bool {
    matches!(
        c,
        '。' | '.' | '!' | '！' | '?' | '？' | '؟' | '۔' | '।' | '።'
    )
}

/// Strips trailing sentence punctuation across Latin, CJK, Arabic, Devanagari, and Ethiopic scripts,
/// matching OpenSky's `withoutTrailingPunctuation`.
pub fn strip_trailing_sentence_punctuation(text: &str) -> &str {
    text.trim_end_matches(is_trailing_sentence_punct)
}

/// Normalizes a transcript candidate for exact spoken-stop lookup, matching OpenSky's `stopText`:
/// collapses whitespace runs, normalizes curly/modifier apostrophes (`’`, `‘`, `ʻ` -> `'`),
/// strips leading `¡`, strips trailing sentence punctuation, and Unicode-lowercases.
pub fn normalize_stop_phrase(text: &str) -> String {
    let trimmed_start = text.trim_start().trim_start_matches('¡').trim_start();
    let mut collapsed = String::with_capacity(trimmed_start.len());
    let mut prev_space = false;
    for ch in trimmed_start.chars() {
        if ch.is_whitespace() {
            if !prev_space && !collapsed.is_empty() {
                collapsed.push(' ');
            }
            prev_space = true;
        } else {
            prev_space = false;
            let mapped = match ch {
                '\u{2019}' | '\u{2018}' | '\u{02BB}' => '\'',
                _ => ch,
            };
            for lc in mapped.to_lowercase() {
                collapsed.push(lc);
            }
        }
    }
    let trimmed = collapsed.trim_end();
    let new_len = strip_trailing_sentence_punctuation(trimmed)
        .trim_end()
        .len();
    collapsed.truncate(new_len);
    collapsed
}

fn spoken_stop_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| SPOKEN_STOP_PHRASES.iter().copied().collect())
}

/// Returns `true` when `text` is an exact whole spoken `"Stop"` command in any of OpenSky's 58
/// supported languages (`"Stop"`, `"Stop listening."`, `"¡Para!"`, `"Arrêtez"`, `"停止"`, `"ストップ"`,
/// `"중지"`, `"Стоп"`, `"توقف"`, etc.). Never fuzzy-matches multi-word requests like
/// `"Stop the music"`.
pub fn is_spoken_stop(text: &str) -> bool {
    let normalized = normalize_stop_phrase(text);
    if normalized.is_empty() {
        return false;
    }
    spoken_stop_set().contains(normalized.as_str())
}

const KNOWN_OPEN_TARGETS: &[&str] = &[
    // Built-in folders
    "desktop",
    "downloads",
    "documents",
    "pictures",
    "videos",
    // Built-in cross-platform & Windows apps + aliases
    "calendar",
    "mail",
    "calculator",
    "notes",
    "files",
    "finder",
    "file explorer",
    "explorer",
    "browser",
    "safari",
    "web browser",
    "default browser",
    "settings",
    "system settings",
    "system preferences",
    "music",
    "apple music",
    "camera",
    "photo booth",
    "spotify",
    "chrome",
    "google chrome",
    "edge",
    "microsoft edge",
    "firefox",
    "slack",
    "discord",
    "teams",
    "microsoft teams",
    "word",
    "microsoft word",
    "excel",
    "microsoft excel",
    "powerpoint",
    "onenote",
    "outlook",
    "vscode",
    "vs code",
    "visual studio code",
    "terminal",
    "windows terminal",
    "powershell",
    "command prompt",
    "task manager",
    "control panel",
    "paint",
    "snipping tool",
    "photos",
    "clock",
    "weather",
    "store",
    "microsoft store",
    "textedit",
    "notepad",
];

const BUILTIN_COMPLETE_PHRASES: &[&str] = &[
    // Scroll & follow-ups
    "scroll down",
    "scroll up",
    "scroll down more",
    "scroll up more",
    "scroll down again",
    "scroll up again",
    "scroll down a little",
    "scroll down a little bit",
    "scroll down a little more",
    "scroll down a little bit more",
    "scroll down a bit",
    "scroll down a bit more",
    "scroll up a little",
    "scroll up a little bit",
    "scroll up a little more",
    "scroll up a little bit more",
    "scroll up a bit",
    "scroll up a bit more",
    "a little more",
    "a bit more",
    "scroll a little more",
    // Navigation & tab shortcuts (non-prefix presses)
    "new tab",
    "open a new tab",
    "open new tab",
    "next tab",
    "previous tab",
    "last tab",
    "reopen closed tab",
    "reopen the last tab",
    "go to next tab",
    "go to the next tab",
    "switch to next tab",
    "switch to the next tab",
    "go to previous tab",
    "go to the previous tab",
    "switch to previous tab",
    "switch to the previous tab",
    "go to last tab",
    "go to the last tab",
    "switch to last tab",
    "switch to the last tab",
    "address bar",
    "select the address bar",
    "focus the address bar",
    "find on page",
    "find on this page",
    "zoom in",
    "zoom out",
    "reset zoom",
    "actual size",
    "page down",
    "page up",
    "select all",
    "copy selection",
    "copy the selection",
    "copy selected text",
    "bold the selection",
    "bold selected text",
    "italicize the selection",
    "italicize selected text",
    "underline the selection",
    "underline selected text",
    "go back",
    "go forward",
    "switch apps",
    "scroll to the top",
    "scroll to the bottom",
    "start of line",
    "end of line",
    "select to the start of the line",
    "select to the end of the line",
    "select previous word",
    "select next word",
    // Screenshot / copy_region
    "screenshot",
    "take a screenshot",
    "copy a screenshot",
    // Number overlay toggles
    "show numbers",
    "hide numbers",
    // Arrow keys spoken naturally
    "press left arrow",
    "press right arrow",
    "press up arrow",
    "press down arrow",
    "press left arrow key",
    "press right arrow key",
    "press up arrow key",
    "press down arrow key",
    "press the left arrow",
    "press the right arrow",
    "press the up arrow",
    "press the down arrow",
    "press the left arrow key",
    "press the right arrow key",
    "press the up arrow key",
    "press the down arrow key",
    // Multilingual scroll / app quick commands (Chinese, Spanish, French, German, Japanese, Korean, etc.)
    "向下滚动",
    "往下滚动",
    "往下滚",
    "下滑",
    "往下滑",
    "向下滾動",
    "往下滾動",
    "向下捲動",
    "往下捲動",
    "向上滚动",
    "往上滚动",
    "往上滚",
    "上滑",
    "往上滑",
    "向上滾動",
    "往上滾動",
    "向上捲動",
    "往上捲動",
    "再滚动一点",
    "再滾動一點",
    "再捲動一點",
    "打开计算器",
    "打開計算器",
    "打開計算機",
    "開啟計算機",
    "打开浏览器",
    "打開瀏覽器",
    "開啟瀏覽器",
    "按向左键",
    "按向右键",
    "按向上键",
    "按向下键",
    "按下向左键",
    "按下向右键",
    "按下向上键",
    "按下向下键",
    "按向左鍵",
    "按向右鍵",
    "按向上鍵",
    "按向下鍵",
    "按下向左鍵",
    "按下向右鍵",
    "按下向上鍵",
    "按下向下鍵",
    "desplázate hacia abajo",
    "desplazate hacia abajo",
    "desplásate hacia abajo",
    "desplázate abajo",
    "desplaza hacia abajo",
    "baja la página",
    "desplázate hacia arriba",
    "desplazate hacia arriba",
    "desplásate hacia arriba",
    "desplázate arriba",
    "desplaza hacia arriba",
    "sube la página",
    "abre la calculadora",
    "abre el navegador",
    "défile vers le bas",
    "fais défiler vers le bas",
    "faites défiler vers le bas",
    "défile vers le haut",
    "fais défiler vers le haut",
    "faites défiler vers le haut",
    "ouvre la calculatrice",
    "ouvre le navigateur",
    "scrolle nach unten",
    "scroll nach unten",
    "nach unten scrollen",
    "scrolle nach oben",
    "scroll nach oben",
    "nach oben scrollen",
    "öffne den taschenrechner",
    "rechner öffnen",
    "öffne den browser",
    "browser öffnen",
    "下にスクロール",
    "下にスクロールして",
    "下へスクロールして",
    "上にスクロール",
    "上にスクロールして",
    "上へスクロールして",
    "電卓を開いて",
    "電卓を開く",
    "電卓を開いてください",
    "ブラウザを開いて",
    "ブラウザーを開いて",
    "아래로 스크롤",
    "아래로 스크롤해 줘",
    "아래로 스크롤해줘",
    "위로 스크롤",
    "위로 스크롤해 줘",
    "위로 스크롤해줘",
    "계산기 열어 줘",
    "계산기 열어줘",
    "계산기를 열어줘",
    "브라우저 열어 줘",
    "브라우저 열어줘",
];

fn known_open_targets_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| KNOWN_OPEN_TARGETS.iter().copied().collect())
}

fn builtin_complete_phrases_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| BUILTIN_COMPLETE_PHRASES.iter().copied().collect())
}

fn strip_polite_command_affixes(mut s: &str) -> &str {
    for prefix in [
        "hey, opensky, ",
        "hey, opensky ",
        "hey opensky, ",
        "hey opensky ",
        "hey, open sky, ",
        "hey, open sky ",
        "hey open sky, ",
        "hey open sky ",
        "opensky, ",
        "opensky. ",
        "opensky! ",
        "opensky ",
        "open sky, ",
        "open sky. ",
        "open sky! ",
        "open sky ",
        "hey, skystrike, ",
        "hey, skystrike ",
        "hey skystrike, ",
        "hey skystrike ",
        "skystrike, ",
        "skystrike. ",
        "skystrike! ",
        "skystrike ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
            break;
        }
    }
    for prefix in [
        "please, can you ",
        "please can you ",
        "please, could you ",
        "please could you ",
        "can you ",
        "could you ",
        "please, ",
        "please ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
            break;
        }
    }
    if let Some(rest) = s.strip_suffix(", please") {
        s = rest.trim_end();
    } else if let Some(rest) = s.strip_suffix(" please") {
        s = rest.trim_end();
    }
    s
}

/// Pure-Rust port of OpenSky's `complete(text, shortcuts, language)` (`complete.js`).
///
/// Decides **only** whether `text` is already a complete standalone local command that can execute
/// after the short `260 ms` (`13`-block) pause rather than waiting the full `1,200 ms` (`60`-block)
/// pause-for-thought window. Open-ended prefixes (`"Click"`, `"Type hello"`, `"Press enter"`,
/// `"Open the sample document"`, `"Scroll down to the map"`, `"Stop"`) return `false` so the
/// speaker is never cut off mid-thought.
pub fn is_complete_command(text: &str) -> bool {
    let norm = normalize_stop_phrase(text);
    if norm.is_empty() {
        return false;
    }

    // Chinese Chrome open (`打开 Chrome` / `打開 Google Chrome`)
    for prefix in ["打开", "打開", "开启", "開啟"] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let target = rest.trim();
            if target == "chrome" || target == "google chrome" {
                return true;
            }
        }
    }

    let spoken = strip_polite_command_affixes(&norm);
    if spoken.is_empty() {
        return false;
    }

    if builtin_complete_phrases_set().contains(spoken) {
        return true;
    }

    // Tab 1..=9 navigation (`tab 3`, `go to tab 2`, `switch to tab 9`)
    let tab_rest = spoken
        .strip_prefix("go to ")
        .or_else(|| spoken.strip_prefix("switch to "))
        .unwrap_or(spoken);
    if let Some(digit) = tab_rest.strip_prefix("tab ")
        && digit.len() == 1
        && digit.as_bytes()[0].is_ascii_digit()
        && digit != "0"
    {
        return true;
    }

    // Explicit numeric scroll (`scroll down 400`, `scroll up 1200`)
    if let Some(rest) = spoken
        .strip_prefix("scroll down ")
        .or_else(|| spoken.strip_prefix("scroll up "))
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }

    // Navigation key chords via `press ...` (only exact navigation chords, never typing keys like `press a` or `press enter`)
    if let Some(chord_raw) = spoken.strip_prefix("press ") {
        let mut canonical = String::with_capacity(chord_raw.len());
        let mut prev_ws = true;
        for ch in chord_raw.chars() {
            if ch == '-' || ch.is_whitespace() {
                if !prev_ws {
                    canonical.push(' ');
                    prev_ws = true;
                }
            } else {
                canonical.push(ch);
                prev_ws = false;
            }
        }
        if canonical.ends_with(' ') {
            canonical.pop();
        }
        let nav_press = matches!(
            canonical.as_str(),
            "pageup"
                | "page up"
                | "pgup"
                | "pagedown"
                | "page down"
                | "pgdn"
                | "left"
                | "right"
                | "up"
                | "down"
                | "arrowleft"
                | "arrowright"
                | "arrowup"
                | "arrowdown"
                | "ctrl+tab"
                | "ctrl tab"
                | "control+tab"
                | "control tab"
                | "ctrl+shift+tab"
                | "ctrl shift tab"
                | "primary+t"
                | "primary t"
                | "ctrl+t"
                | "ctrl t"
                | "cmd+t"
                | "cmd t"
                | "primary+f"
                | "primary f"
                | "ctrl+f"
                | "ctrl f"
                | "primary+l"
                | "primary l"
                | "ctrl+l"
                | "ctrl l"
                | "primary+="
                | "ctrl+="
                | "primary+-"
                | "ctrl+-"
                | "primary+0"
                | "ctrl+0"
        );
        if nav_press {
            return true;
        }
    }

    // Open known app or folder (`open chrome`, `open up safari`, `open the calculator app`, `open my pictures folder`)
    if let Some(mut open_rest) = spoken.strip_prefix("open ") {
        if let Some(r) = open_rest.strip_prefix("up ") {
            open_rest = r;
        }
        if let Some(r) = open_rest
            .strip_prefix("my ")
            .or_else(|| open_rest.strip_prefix("the "))
        {
            open_rest = r;
        }
        let mut kind: Option<&str> = None;
        if let Some(r) = open_rest.strip_suffix(" app") {
            open_rest = r;
            kind = Some("app");
        } else if let Some(r) = open_rest.strip_suffix(" folder") {
            open_rest = r;
            kind = Some("folder");
        }
        let target = open_rest.trim().trim_end_matches(".app");
        let is_folder = matches!(
            target,
            "desktop" | "downloads" | "documents" | "pictures" | "videos"
        );
        if is_folder && kind != Some("app") {
            return true;
        }
        if !is_folder && kind != Some("folder") && known_open_targets_set().contains(target) {
            return true;
        }
    }

    false
}

/// Cleans and filters raw Whisper server output, stripping multi-line whitespace, non-command
/// trailing punctuation, echoed vocabulary hints, and common silence hallucinations
/// (`"[BLANK_AUDIO]"`, `"(coughing)"`, `"♪"`, `"you"`, `"thank you"`, `"thanks for watching"`),
/// matching OpenSky's `local-services.js` transcript sanitizer.
pub fn filter_whisper_hallucination(raw_text: &str, prompt_hint: Option<&str>) -> String {
    let mut collapsed = String::with_capacity(raw_text.len());
    let mut prev_ws = false;
    for ch in raw_text.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                collapsed.push(' ');
            }
            prev_ws = true;
        } else {
            prev_ws = false;
            collapsed.push(ch);
        }
    }
    let line = collapsed.trim();
    if line.is_empty() {
        return String::new();
    }

    // Preserve literal trailing `.` in shortcut commands like `press ctrl+.` / `press primary+.`
    let preserve_literal_dot = (line.ends_with("+.") || line.ends_with(" ."))
        && line.to_ascii_lowercase().trim_start().contains("press ");

    let cleaned_candidate = line.trim_end_matches(['.', '!', '?', '。']).trim_end();

    // Preserve trailing punctuation in `run workflow <name> with .` argument syntax
    let preserve_workflow_with = cleaned_candidate.len() >= 5
        && cleaned_candidate
            .as_bytes()
            .get(cleaned_candidate.len() - 5..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(b" with"))
        && {
            let lower_cand = cleaned_candidate.to_ascii_lowercase();
            strip_polite_command_affixes(&lower_cand).starts_with("run workflow ")
        };

    let trimmed = if preserve_literal_dot || preserve_workflow_with {
        line
    } else {
        cleaned_candidate
    };

    if trimmed.is_empty() {
        return String::new();
    }

    if let Some(hint) = prompt_hint {
        let normalized_hint = hint.trim().trim_end_matches(['.', '。']);
        if !normalized_hint.is_empty() && trimmed == normalized_hint {
            return String::new();
        }
    }

    let bracketed = (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || trimmed.starts_with('♪');
    if bracketed {
        return String::new();
    }

    if trimmed.eq_ignore_ascii_case("you")
        || trimmed.eq_ignore_ascii_case("thank you")
        || trimmed.eq_ignore_ascii_case("thanks for watching")
    {
        return String::new();
    }

    let final_len = trimmed.len();
    collapsed.truncate(final_len);
    collapsed
}

/// Outcome produced when a completed audio utterance yields an empty transcript (`""`),
/// matching OpenSky's `noTranscript(client, pending)` + `missed(brief)` cough-rejection behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoTranscriptOutcome {
    /// Utterance contained fewer than [`BRIEF_BLOCKS`] (`< 300 ms`) of loud sound (e.g. a cough,
    /// throat clear, door latch, or settled room hum). Provisional partial text is cleared to `""`
    /// and the UI returns silently to idle with **no** error message.
    BriefNoiseIgnored,
    /// Utterance contained `>= 300 ms` of loud audio without recognizable words. Provisional
    /// partial text is cleared to `""` and `message` is surfaced to the user.
    MissedSpeech { message: String },
}

/// Classifies an empty transcript using `pending`'s `brief` flag (`sound_blocks < 15`),
/// matching OpenSky's `noTranscript` and `main.js` `missed: (brief) => ...`.
pub fn classify_no_transcript(
    pending: Option<&PendingTranscript>,
    use_short_missed_prompt: bool,
) -> NoTranscriptOutcome {
    let brief = pending.is_some_and(PendingTranscript::is_brief);
    if brief && use_short_missed_prompt {
        NoTranscriptOutcome::BriefNoiseIgnored
    } else if use_short_missed_prompt {
        NoTranscriptOutcome::MissedSpeech {
            message: DEFAULT_MISSED_SPEECH_PROMPT.to_string(),
        }
    } else {
        NoTranscriptOutcome::MissedSpeech {
            message: DEFAULT_UNRECOGNIZED_MESSAGE.to_string(),
        }
    }
}

/// Dispatches OpenSky's `noTranscript(client, pending)` protocol: always clears provisional
/// partial text first (`on_partial("")`), invokes `on_missed(brief)` if provided, or falls back
/// to `on_done(DEFAULT_UNRECOGNIZED_MESSAGE)`.
pub fn dispatch_no_transcript<FPartial, FMissed, FDone>(
    pending: Option<&PendingTranscript>,
    mut on_partial: Option<FPartial>,
    on_missed: Option<FMissed>,
    mut on_done: FDone,
) where
    FPartial: FnMut(&str),
    FMissed: FnOnce(bool),
    FDone: FnMut(&str),
{
    if let Some(ref mut partial) = on_partial {
        partial("");
    }
    let brief = pending.is_some_and(PendingTranscript::is_brief);
    if let Some(missed) = on_missed {
        missed(brief);
    } else {
        on_done(DEFAULT_UNRECOGNIZED_MESSAGE);
    }
}

// ---------------------------------------------------------------------------
// Cancellation, Errors & Pending Transcript Handles
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct AbortInner {
    id: u64,
    aborted: AtomicBool,
    reason: Mutex<Option<String>>,
    tx: watch::Sender<bool>,
    rx: watch::Receiver<bool>,
}

static NEXT_ABORT_ID: AtomicU64 = AtomicU64::new(1);

/// Cooperative cancellation controller paired with [`SpeechAbortSignal`] (pure-Rust equivalent of
/// `AbortController` in `speech.js`).
#[derive(Debug, Clone)]
pub struct SpeechAbortController {
    inner: Arc<AbortInner>,
}

impl Default for SpeechAbortController {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeechAbortController {
    /// Creates a new un-aborted controller.
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            inner: Arc::new(AbortInner {
                id: NEXT_ABORT_ID.fetch_add(1, Ordering::Relaxed),
                aborted: AtomicBool::new(false),
                reason: Mutex::new(None),
                tx,
                rx,
            }),
        }
    }

    /// Returns a cloneable [`SpeechAbortSignal`] observing this controller.
    pub fn signal(&self) -> SpeechAbortSignal {
        SpeechAbortSignal {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Cancels this controller with the default `"AbortError"` reason.
    pub fn abort(&self) {
        self.abort_with_reason("AbortError");
    }

    /// Cancels this controller with a specific reason string, waking all async waiters immediately.
    pub fn abort_with_reason(&self, reason: impl Into<String>) {
        if !self.inner.aborted.swap(true, Ordering::SeqCst) {
            if let Ok(mut slot) = self.inner.reason.lock() {
                *slot = Some(reason.into());
            }
            let _ = self.inner.tx.send(true);
        }
    }

    /// Returns `true` if `abort` has been called.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.inner.aborted.load(Ordering::Acquire)
    }
}

/// Read-only cancellation token created by [`SpeechAbortController::signal`].
#[derive(Debug, Clone)]
pub struct SpeechAbortSignal {
    inner: Arc<AbortInner>,
}

impl SpeechAbortSignal {
    /// Creates an already-aborted signal (`AbortSignal.abort()`).
    pub fn aborted_now() -> Self {
        let controller = SpeechAbortController::new();
        controller.abort();
        controller.signal()
    }

    /// Lock-free check returning `true` when this signal has been aborted.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.inner.aborted.load(Ordering::Acquire)
    }

    /// Returns `true` if `self` and `other` belong to the exact same [`SpeechAbortController`].
    #[inline]
    pub fn same_as(&self, other: &Self) -> bool {
        self.inner.id == other.inner.id
    }

    /// Returns the abort reason string if aborted.
    pub fn reason(&self) -> Option<String> {
        self.inner
            .reason
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Returns `Err(SpeechTranscriptError::Aborted)` if this signal has been aborted.
    pub fn throw_if_aborted(&self) -> Result<(), SpeechTranscriptError> {
        if self.is_aborted() {
            let reason = self.reason().unwrap_or_else(|| "AbortError".to_string());
            Err(SpeechTranscriptError::Aborted(reason))
        } else {
            Ok(())
        }
    }

    /// Resolves as soon as this signal is aborted (immediately if already aborted).
    pub async fn aborted(&self) {
        if self.is_aborted() {
            return;
        }
        let mut rx = self.inner.rx.clone();
        while !*rx.borrow_and_update() && !self.is_aborted() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }
}

/// Errors returned by local speech recognition and [`OsSpeech::transcript`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SpeechTranscriptError {
    /// Request was cancelled by Stop, turn replacement, or mid-pause speech resumption.
    #[error("transcription aborted: {0}")]
    Aborted(String),
    /// Request hit its Whisper inference deadline (`TimeoutError`). Never retried on the same clip.
    #[error("{0}")]
    Timeout(String),
    /// Transient or fatal recognizer failure (eligible for one final-clip retry if `last == false`).
    #[error("{0}")]
    Failed(String),
}

impl SpeechTranscriptError {
    /// Returns `true` if this error represents a Whisper deadline timeout (`TimeoutError`).
    #[inline]
    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout(_))
    }

    /// Returns `true` if this error represents cancellation (`AbortError`).
    #[inline]
    pub fn is_aborted(&self) -> bool {
        matches!(self, Self::Aborted(_))
    }
}

#[derive(Debug)]
struct PendingInner {
    id: u64,
    controller: SpeechAbortController,
    last: bool,
    brief: AtomicBool,
    settled: AtomicBool,
    outcome: Mutex<Option<Result<String, SpeechTranscriptError>>>,
    settled_tx: watch::Sender<bool>,
    settled_rx: watch::Receiver<bool>,
}

/// Handle to an in-flight or settled speculative local transcription started during a speech pause
/// (`hear(last)` in OpenSky's `speech.js`).
#[derive(Debug, Clone)]
pub struct PendingTranscript {
    inner: Arc<PendingInner>,
}

impl PendingTranscript {
    /// Creates a new unsettled [`PendingTranscript`] handle.
    pub fn new(id: u64, last: bool) -> Self {
        let (settled_tx, settled_rx) = watch::channel(false);
        Self {
            inner: Arc::new(PendingInner {
                id,
                controller: SpeechAbortController::new(),
                last,
                brief: AtomicBool::new(false),
                settled: AtomicBool::new(false),
                outcome: Mutex::new(None),
                settled_tx,
                settled_rx,
            }),
        }
    }

    /// Creates an already-settled [`PendingTranscript`] (useful for unit tests and replay fixtures).
    pub fn settled_with(
        controller: SpeechAbortController,
        last: bool,
        brief: bool,
        result: Result<String, SpeechTranscriptError>,
    ) -> Self {
        let (settled_tx, settled_rx) = watch::channel(true);
        Self {
            inner: Arc::new(PendingInner {
                id: NEXT_ABORT_ID.fetch_add(1, Ordering::Relaxed),
                controller,
                last,
                brief: AtomicBool::new(brief),
                settled: AtomicBool::new(true),
                outcome: Mutex::new(Some(result)),
                settled_tx,
                settled_rx,
            }),
        }
    }

    /// Unique monotonically increasing request identifier.
    #[inline]
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// Cancellation controller owned by this voice trial.
    #[inline]
    pub fn controller(&self) -> &SpeechAbortController {
        &self.inner.controller
    }

    /// Cancellation signal owned by this voice trial.
    #[inline]
    pub fn signal(&self) -> SpeechAbortSignal {
        self.inner.controller.signal()
    }

    /// Whether this trial was launched at or after the `260 ms` pause (`true`) vs the `120 ms`
    /// speculative pre-pause lead (`false`).
    #[inline]
    pub fn is_last(&self) -> bool {
        self.inner.last
    }

    /// Returns `true` when the completed clip had fewer than [`BRIEF_BLOCKS`] (`< 300 ms`) of loud sound.
    #[inline]
    pub fn is_brief(&self) -> bool {
        self.inner.brief.load(Ordering::Acquire)
    }

    pub(crate) fn set_brief(&self, brief: bool) {
        self.inner.brief.store(brief, Ordering::Release);
    }

    /// Returns `true` once the underlying local STT call has completed.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.inner.settled.load(Ordering::Acquire)
    }

    /// Non-blocking snapshot of the settled transcript or error, if finished.
    pub fn settled_outcome(&self) -> Option<Result<String, SpeechTranscriptError>> {
        self.inner.outcome.lock().ok().and_then(|g| g.clone())
    }

    /// Settled transcript text, if recognition succeeded.
    pub fn text(&self) -> Option<String> {
        self.inner
            .outcome
            .lock()
            .ok()
            .and_then(|g| match g.as_ref() {
                Some(Ok(t)) => Some(t.clone()),
                _ => None,
            })
    }

    /// Settled error, if recognition failed.
    pub fn error(&self) -> Option<SpeechTranscriptError> {
        self.inner
            .outcome
            .lock()
            .ok()
            .and_then(|g| match g.as_ref() {
                Some(Err(e)) => Some(e.clone()),
                _ => None,
            })
    }

    pub(crate) fn resolve(&self, result: Result<String, SpeechTranscriptError>) {
        if let Ok(mut guard) = self.inner.outcome.lock()
            && guard.is_none()
        {
            *guard = Some(result);
            self.inner.settled.store(true, Ordering::Release);
            let _ = self.inner.settled_tx.send(true);
        }
    }

    /// Awaits completion of this speculative local transcription.
    pub async fn wait_result(&self) -> Result<String, SpeechTranscriptError> {
        if let Some(res) = self.settled_outcome() {
            return res;
        }
        let mut rx = self.inner.settled_rx.clone();
        while !*rx.borrow_and_update() && !self.is_settled() {
            if rx.changed().await.is_err() {
                break;
            }
        }
        self.settled_outcome().unwrap_or_else(|| {
            Err(SpeechTranscriptError::Aborted(
                "pending transcript channel closed".to_string(),
            ))
        })
    }
}

/// Live mid-utterance partial preview payload emitted via `on_partial`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialPreview {
    /// Trimmed provisional transcript text.
    pub text: String,
    /// `true` when `text` matches [`is_spoken_stop`] across OpenSky's 58 languages.
    pub is_spoken_stop: bool,
}

/// Finalized utterance delivered to `on_submit` when a spoken turn ends.
#[derive(Debug, Clone)]
pub struct SubmittedUtterance {
    /// Encoded WAV container, raw PCM16 bytes, and `"data:audio/wav;base64,..."` URI.
    pub audio: WavAudio,
    /// In-flight or settled local transcription trial handed off to the submitted turn.
    pub pending: Option<PendingTranscript>,
    /// Number of loud `20 ms` blocks counted in the utterance after room settling.
    pub sound_blocks: usize,
    /// `true` when `sound_blocks < BRIEF_BLOCKS` (`< 300 ms`, e.g. cough or brief click).
    pub brief: bool,
    /// `true` when `pending` has already settled with an exact [`is_spoken_stop`] phrase.
    pub spoken_stop_detected: bool,
}

// ---------------------------------------------------------------------------
// OsSpeech: Pure-Rust OpenSky Speech State Machine & Async STT Coordinator
// ---------------------------------------------------------------------------

/// Boxed async local speech recognizer (`(WavAudio, SpeechAbortSignal) -> Result<String, SpeechTranscriptError>`).
pub type AsyncRecognizerFn = Arc<
    dyn Fn(
            WavAudio,
            SpeechAbortSignal,
        ) -> Pin<Box<dyn Future<Output = Result<String, SpeechTranscriptError>> + Send>>
        + Send
        + Sync,
>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartMode {
    None,
    Onset,
    Interject,
}

#[derive(Debug, Clone)]
struct PendingSlot {
    handle: PendingTranscript,
    stale: bool,
}

#[derive(Debug, Clone)]
struct PartialSlot {
    id: u64,
    controller: SpeechAbortController,
}

#[derive(Debug, Clone)]
struct LateClip {
    audio: WavAudio,
    pending: PendingTranscript,
    wordless: bool,
}

struct SpeechState {
    room: RoomNoiseFloor,
    sample_rate_hz: u32,
    pause_blocks: usize,
    has_local_recognizer: bool,
    partial_enabled: bool,
    took_ms: Option<f64>,
    took_override_ms: Option<f64>,
    warmup_inference_ms: Option<f64>,

    // Per-clip state (`clipState` in OpenSky `speech.js`)
    parts: VecDeque<Vec<u8>>,
    active: bool,
    loud: usize,
    quiet: usize,
    attempts: usize,
    partial_blocks: usize,
    sound: usize,
    limit: f64,
    overflow: bool,
    pending: Option<PendingSlot>,
    partial_request: Option<PartialSlot>,
    held: bool,
    wordless: bool,
    late: Vec<LateClip>,
    skip_previews: bool,

    active_start_mode: StartMode,
    next_request_id: u64,
}

impl SpeechState {
    fn new(sample_rate_hz: u32) -> Self {
        let rate = sample_rate_hz.max(8_000);
        Self {
            room: RoomNoiseFloor::new(),
            sample_rate_hz: rate,
            pause_blocks: THINKING_BLOCKS,
            has_local_recognizer: false,
            partial_enabled: false,
            took_ms: None,
            took_override_ms: None,
            warmup_inference_ms: None,
            parts: VecDeque::with_capacity(64),
            active: false,
            loud: 0,
            quiet: 0,
            attempts: 0,
            partial_blocks: 0,
            sound: 0,
            limit: AUDIBLE_POWER,
            overflow: false,
            pending: None,
            partial_request: None,
            held: false,
            wordless: false,
            late: Vec::new(),
            skip_previews: false,
            active_start_mode: StartMode::None,
            next_request_id: 1,
        }
    }

    #[inline]
    fn effective_took_ms(&self) -> Option<f64> {
        self.took_override_ms.or(self.took_ms)
    }

    #[inline]
    fn is_quick(&self) -> bool {
        let fast_recent = !self
            .effective_took_ms()
            .is_some_and(|ms| ms >= PREVIEW_INTERVAL_MS);
        fast_recent && can_preview_speech(self.warmup_inference_ms, PREVIEW_INTERVAL_MS)
    }

    #[inline]
    fn is_undecided(&self) -> bool {
        self.held && !self.wordless
    }

    #[inline]
    fn is_unclear(&self) -> bool {
        self.is_undecided() || self.late.iter().any(|clip| !clip.wordless)
    }

    fn discard_transcript(&mut self) {
        if let Some(slot) = self.pending.take() {
            slot.handle.controller().abort();
        }
    }

    fn discard_partial(&mut self) {
        let Some(slot) = self.partial_request.take() else {
            return;
        };
        // Cancelling the response doesn't guarantee the local server stopped working;
        // reserve the remainder of this utterance for the final transcript.
        self.skip_previews = true;
        slot.controller.abort();
    }

    fn clear(&mut self) {
        self.discard_transcript();
        self.discard_partial();
        self.held = false;
        self.wordless = false;
        self.partial_blocks = 0;
        self.sound = 0;
        self.skip_previews = false;
        self.attempts = 0;
        self.parts.clear();
        self.loud = 0;
        self.quiet = 0;
        self.active = false;
    }

    fn reset_external(&mut self) {
        match self.active_start_mode {
            StartMode::Interject => {
                // In `speech.js`, `interject()` snapshots and restores all 15 `clipState` fields
                // across `this.start()`, detaching `pending`, `partialRequest`, and `late` first
                // so a client calling `speech.reset()` inside `on_start` preserves the interrupting
                // clip, its `overflow` flag, and any remaining `late` clips intact.
            }
            StartMode::Onset => {
                // At normal onset (`!held`), `this.start()` runs before `prefix`, `active`,
                // `partialBlocks`, `sound`, and `limit` are installed. A `speech.reset()` inside
                // `on_start` aborts any leftover `late` clips and clears `overflow` and `loud`
                // without wiping the newly started onset clip.
                for clip in self.late.drain(..) {
                    clip.pending.controller().abort();
                }
                self.overflow = false;
                self.loud = 0;
            }
            StartMode::None => {
                self.clear();
                for clip in self.late.drain(..) {
                    clip.pending.controller().abort();
                }
                self.overflow = false;
            }
        }
    }

    fn concat_parts_wav(&self) -> WavAudio {
        let total_bytes: usize = self.parts.iter().map(Vec::len).sum();
        let mut buf = Vec::with_capacity(total_bytes);
        for chunk in &self.parts {
            buf.extend_from_slice(chunk);
        }
        WavAudio::from_pcm_bytes(buf, self.sample_rate_hz)
    }

    /// Trims room-noise blocks recorded before the 3-second floor calibrated, keeping from 14
    /// blocks (`280 ms`) prior to the first pair of consecutive blocks above `2×` room amplitude
    /// (`power > room.floor * 4.0`).
    fn settle(&mut self) {
        self.limit = self.room.limit();
        let clear_threshold = self.room.floor() * 4.0;
        let mut first: Option<usize> = None;
        let mut prev_clear = false;
        let mut sound_count = 0usize;
        for (idx, chunk) in self.parts.iter().enumerate() {
            let is_clear = power_bytes(chunk, f64::INFINITY) > clear_threshold;
            if is_clear {
                sound_count += 1;
                if prev_clear && first.is_none() {
                    first = Some(idx - 1);
                }
            }
            prev_clear = is_clear;
        }
        let keep_from = match first {
            Some(idx) => idx.saturating_sub(PREROLL_BLOCKS),
            None => self.parts.len().saturating_sub(PREROLL_BLOCKS),
        };
        self.parts.drain(..keep_from);
        self.sound = if first.is_some() { sound_count } else { 0 };
    }
}

enum CallbackAction {
    OnsetStart,
    InterjectStart,
    Partial(PartialPreview),
    SpokenStopPriority(String),
    Prepare,
    Submit(SubmittedUtterance),
    SpawnPartialRead {
        id: u64,
        signal: SpeechAbortSignal,
        audio: WavAudio,
        has_sound: bool,
    },
    SpawnPendingRead {
        pending: PendingTranscript,
        audio: WavAudio,
        has_sound: bool,
    },
}

type SpokenStopCallback = Arc<dyn Fn(&str) + Send + Sync>;
type CompleteCallback = Arc<dyn Fn(&str) -> bool + Send + Sync>;

struct Callbacks {
    on_start: Option<Arc<dyn Fn() + Send + Sync>>,
    on_submit: Option<Arc<dyn Fn(SubmittedUtterance) + Send + Sync>>,
    on_prepare: Option<Arc<dyn Fn() + Send + Sync>>,
    on_working: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    on_partial: Option<Arc<dyn Fn(PartialPreview) + Send + Sync>>,
    on_complete: CompleteCallback,
    on_spoken_stop: Option<SpokenStopCallback>,
    recognizer: Option<AsyncRecognizerFn>,
}

impl Default for Callbacks {
    fn default() -> Self {
        Self {
            on_start: None,
            on_submit: None,
            on_prepare: None,
            on_working: None,
            on_partial: None,
            on_complete: Arc::new(|_| false),
            on_spoken_stop: None,
            recognizer: None,
        }
    }
}

struct OsSpeechInner {
    state: Mutex<SpeechState>,
    callbacks: Mutex<Callbacks>,
    runtime_handle: Mutex<Option<tokio::runtime::Handle>>,
    unclear_tx: watch::Sender<bool>,
    unclear_rx: watch::Receiver<bool>,
}

/// Pure-Rust port of OpenSky's `class Speech` (`speech.js`).
///
/// Cloneable (`Arc`-backed) and thread-safe: audio capture threads (such as Win32 WASAPI) can push
/// `20 ms` mono PCM16 frames directly via [`OsSpeech::push_bytes`] or [`OsSpeech::push_samples`],
/// while UI and action-executor tasks inspect [`OsSpeech::is_unclear`], await
/// [`OsSpeech::wait_until_clear`], or resolve transcriptions via [`OsSpeech::transcript`].
#[derive(Clone)]
pub struct OsSpeech {
    inner: Arc<OsSpeechInner>,
}

impl std::fmt::Debug for OsSpeech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("OsSpeech");
        if let Ok(guard) = self.inner.state.lock() {
            s.field("sample_rate_hz", &guard.sample_rate_hz)
                .field("active", &guard.active)
                .field("pause_blocks", &guard.pause_blocks)
                .field("held", &guard.held)
                .field("wordless", &guard.wordless)
                .field("overflow", &guard.overflow)
                .field("room_floor", &guard.room.floor())
                .field("room_limit", &guard.room.limit());
        }
        s.finish()
    }
}

impl Default for OsSpeech {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE_HZ)
    }
}

impl OsSpeech {
    /// Creates a new [`OsSpeech`] processor for `20 ms` mono PCM16 blocks at `sample_rate_hz`
    /// (e.g. `16_000` or `24_000` Hz). Without local transcription attached, `pause_blocks`
    /// defaults to [`THINKING_BLOCKS`] (`60` = `1,200 ms`).
    pub fn new(sample_rate_hz: u32) -> Self {
        let (unclear_tx, unclear_rx) = watch::channel(false);
        let handle = tokio::runtime::Handle::try_current().ok();
        Self {
            inner: Arc::new(OsSpeechInner {
                state: Mutex::new(SpeechState::new(sample_rate_hz)),
                callbacks: Mutex::new(Callbacks::default()),
                runtime_handle: Mutex::new(handle),
                unclear_tx,
                unclear_rx,
            }),
        }
    }

    /// Creates a fully wired [`OsSpeech`] matching OpenSky's `new Speech(start, submit, prepare, rate, working)`.
    pub fn with_callbacks<FStart, FSubmit>(
        sample_rate_hz: u32,
        on_start: FStart,
        on_submit: FSubmit,
        on_prepare: Option<Arc<dyn Fn() + Send + Sync>>,
        on_working: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    ) -> Self
    where
        FStart: Fn() + Send + Sync + 'static,
        FSubmit: Fn(SubmittedUtterance) + Send + Sync + 'static,
    {
        let speech = Self::new(sample_rate_hz);
        speech.set_on_start(on_start);
        speech.set_on_submit(on_submit);
        if let Ok(mut cb) = speech.inner.callbacks.lock() {
            cb.on_prepare = on_prepare;
            cb.on_working = on_working;
        }
        speech
    }

    /// Stores an explicit Tokio runtime handle so non-Tokio native threads (e.g. WASAPI capture)
    /// can trigger background local STT tasks during [`OsSpeech::push_bytes`].
    pub fn set_runtime_handle(&self, handle: tokio::runtime::Handle) {
        if let Ok(mut slot) = self.inner.runtime_handle.lock() {
            *slot = Some(handle);
        }
    }

    /// Registers the `start` callback invoked when a new spoken turn takes over (immediately at
    /// 4-block onset when idle, or via `interject()` once spoken words are confirmed during active work).
    /// Calling `speech.reset()` re-entrantly from inside `on_start` is 100% safe and deadlock-free.
    pub fn set_on_start<F>(&self, on_start: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.on_start = Some(Arc::new(on_start));
        }
    }

    /// Registers the `submit` callback invoked when an utterance finishes.
    pub fn set_on_submit<F>(&self, on_submit: F)
    where
        F: Fn(SubmittedUtterance) + Send + Sync + 'static,
    {
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.on_submit = Some(Arc::new(on_submit));
        }
    }

    /// Registers the optional `prepare` callback (invoked before `submit` only when local
    /// transcription is **not** configured, keeping Stop UI reachable during local STT).
    pub fn set_on_prepare<F>(&self, on_prepare: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.on_prepare = Some(Arc::new(on_prepare));
        }
    }

    /// Registers the `working` predicate telling [`OsSpeech`] whether an earlier desktop task is
    /// still running (enabling pre-step hold-up and word-gated interruption).
    pub fn set_on_working<F>(&self, on_working: F)
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.on_working = Some(Arc::new(on_working));
        }
    }

    /// Registers an instant spoken-Stop priority callback fired immediately whenever a recognized
    /// utterance (or an interrupting read during active work) matches [`is_spoken_stop`].
    pub fn set_on_spoken_stop<F>(&self, on_spoken_stop: F)
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.on_spoken_stop = Some(Arc::new(on_spoken_stop));
        }
    }

    /// Configures local transcription (`pause_blocks = 13` = `260 ms`), live partial previews,
    /// and the `complete` command predicate, matching OpenSky's
    /// `speech.useLocalTranscription(recognize, onPartial, complete)`.
    pub fn use_local_transcription<R, Fut>(
        &self,
        recognize: R,
        on_partial: Option<Arc<dyn Fn(PartialPreview) + Send + Sync>>,
        on_complete: Option<CompleteCallback>,
    ) where
        R: Fn(WavAudio, SpeechAbortSignal) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String, SpeechTranscriptError>> + Send + 'static,
    {
        if let Ok(handle) = tokio::runtime::Handle::try_current()
            && let Ok(mut slot) = self.inner.runtime_handle.lock()
            && slot.is_none()
        {
            *slot = Some(handle);
        }
        let has_partial = on_partial.is_some();
        if let Ok(mut cb) = self.inner.callbacks.lock() {
            cb.recognizer = Some(Arc::new(move |audio, sig| Box::pin(recognize(audio, sig))));
            cb.on_partial = on_partial;
            cb.on_complete = on_complete.unwrap_or_else(|| Arc::new(|_| false));
        }
        if let Ok(mut st) = self.inner.state.lock() {
            st.pause_blocks = SHORT_PAUSE_BLOCKS;
            st.has_local_recognizer = true;
            st.partial_enabled = has_partial;
        }
    }

    /// Convenience helper attaching local transcription with [`is_complete_command`] as the
    /// built-in fast-endpoint command classifier.
    pub fn use_local_transcription_with_builtin_complete<R, Fut, FPartial>(
        &self,
        recognize: R,
        on_partial: Option<FPartial>,
    ) where
        R: Fn(WavAudio, SpeechAbortSignal) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String, SpeechTranscriptError>> + Send + 'static,
        FPartial: Fn(&str) + Send + Sync + 'static,
    {
        let partial_cb: Option<Arc<dyn Fn(PartialPreview) + Send + Sync>> =
            on_partial.map(|f| -> Arc<dyn Fn(PartialPreview) + Send + Sync> {
                Arc::new(move |p: PartialPreview| f(&p.text))
            });
        self.use_local_transcription(recognize, partial_cb, Some(Arc::new(is_complete_command)));
    }

    /// Enables or disables mid-utterance partial preview requests (`speech.onPartial = null` toggle).
    pub fn set_partial_enabled(&self, enabled: bool) {
        if let Ok(mut st) = self.inner.state.lock() {
            let has_cb = self
                .inner
                .callbacks
                .lock()
                .ok()
                .is_some_and(|cb| cb.on_partial.is_some());
            st.partial_enabled = enabled && has_cb;
        }
    }

    /// Configured PCM16 sample rate in Hz.
    pub fn sample_rate_hz(&self) -> u32 {
        self.inner
            .state
            .lock()
            .map(|st| st.sample_rate_hz)
            .unwrap_or(DEFAULT_SAMPLE_RATE_HZ)
    }

    /// Current short-pause block count (`13` with local STT, `60` without).
    pub fn pause_blocks(&self) -> usize {
        self.inner
            .state
            .lock()
            .map(|st| st.pause_blocks)
            .unwrap_or(THINKING_BLOCKS)
    }

    /// Current estimated ambient room mean-square power.
    pub fn room_floor(&self) -> f64 {
        self.inner
            .state
            .lock()
            .map(|st| st.room.floor())
            .unwrap_or(0.0)
    }

    /// Current adaptive voice power threshold.
    pub fn room_limit(&self) -> f64 {
        self.inner
            .state
            .lock()
            .map(|st| st.room.limit())
            .unwrap_or(AUDIBLE_POWER)
    }

    /// Returns `true` while an active spoken clip is currently being buffered.
    pub fn is_active(&self) -> bool {
        self.inner.state.lock().is_ok_and(|st| st.active)
    }

    /// Returns `true` while post-120s overflow speech is waiting for a 60-block pause.
    pub fn is_overflow(&self) -> bool {
        self.inner.state.lock().is_ok_and(|st| st.overflow)
    }

    /// Returns `true` when local STT is fast enough (`< 300 ms`) to transcribe words mid-speech.
    pub fn is_quick(&self) -> bool {
        self.inner.state.lock().is_ok_and(|st| st.is_quick())
    }

    /// Last measured local STT inference duration in milliseconds (`speech.took`).
    pub fn last_inference_ms(&self) -> Option<f64> {
        self.inner
            .state
            .lock()
            .ok()
            .and_then(|st| st.effective_took_ms())
    }

    /// Pins a fixed inference duration override in milliseconds (or clears it with `None`).
    pub fn set_took_override_ms(&self, ms: Option<f64>) {
        if let Ok(mut st) = self.inner.state.lock() {
            st.took_override_ms = ms;
        }
    }

    /// Updates the packaged server warm-up inference estimate used by [`can_preview_speech`].
    pub fn set_warmup_inference_ms(&self, ms: Option<f64>) {
        if let Ok(mut st) = self.inner.state.lock() {
            st.warmup_inference_ms = ms;
        }
    }

    /// Returns `true` when sound started during ongoing work and local STT has not yet determined
    /// whether it contains words (`held && !wordless`).
    pub fn is_undecided(&self) -> bool {
        self.inner.state.lock().is_ok_and(|st| st.is_undecided())
    }

    /// Returns `true` when a sound heard during ongoing work could still turn out to be `"Stop"` or
    /// a new spoken instruction (`undecided || late.any(!wordless)`), matching `speech.unclear`.
    ///
    /// Desktop executors should hold the next step while `is_unclear()` is `true`.
    pub fn is_unclear(&self) -> bool {
        self.inner.state.lock().is_ok_and(|st| st.is_unclear())
    }

    /// Suspends before executing the next desktop action while [`OsSpeech::is_unclear`] is `true`,
    /// waking in microseconds as soon as local STT either clears the sound as wordless noise or
    /// aborts `signal` with a spoken `"Stop"` / new instruction (zero-polling port of OpenSky
    /// `main.js` `soundsClear(signal)`).
    pub async fn wait_until_clear(
        &self,
        signal: &SpeechAbortSignal,
    ) -> Result<(), SpeechTranscriptError> {
        signal.throw_if_aborted()?;
        if !self.is_unclear() {
            return Ok(());
        }
        let mut rx = self.inner.unclear_rx.clone();
        loop {
            signal.throw_if_aborted()?;
            if !*rx.borrow_and_update() && !self.is_unclear() {
                return Ok(());
            }
            tokio::select! {
                biased;
                () = signal.aborted() => {
                    return signal.throw_if_aborted();
                }
                changed = rx.changed() => {
                    if changed.is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Aborts active speculative/partial transcripts and `late` clips, resets active clip buffers,
    /// and clears `overflow`, matching `speech.reset()`. Safe to call re-entrantly from `on_start`.
    pub fn reset(&self) {
        if let Ok(mut st) = self.inner.state.lock() {
            st.reset_external();
            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }
    }

    /// Clears the current active utterance without clearing `overflow` or `late` clips (`speech.clear()`).
    pub fn clear(&self) {
        if let Ok(mut st) = self.inner.state.lock()
            && st.active_start_mode == StartMode::None
        {
            st.clear();
            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }
    }

    /// Resolves the final transcript for a submitted clip, reusing an already-started `pending`
    /// local request when available, propagating `signal` cancellation, reporting `Timeout` once
    /// without retry, and retrying transient early failures at most once on the completed clip
    /// (exact port of `speech.transcript(audio, signal, pending)`).
    pub async fn transcript(
        &self,
        audio: &WavAudio,
        signal: &SpeechAbortSignal,
        pending: Option<&PendingTranscript>,
    ) -> Result<String, SpeechTranscriptError> {
        if signal.is_aborted() {
            if let Some(p) = pending {
                if let Some(reason) = signal.reason() {
                    p.controller().abort_with_reason(reason);
                } else {
                    p.controller().abort();
                }
            }
            return signal.throw_if_aborted().map(|()| String::new());
        }

        if let Some(p) = pending {
            let p_sig = p.signal();
            let res = if signal.same_as(&p_sig) {
                tokio::select! {
                    biased;
                    () = signal.aborted() => {
                        return signal.throw_if_aborted().map(|()| String::new());
                    }
                    r = p.wait_result() => r,
                }
            } else {
                tokio::select! {
                    biased;
                    () = signal.aborted() => {
                        if let Some(reason) = signal.reason() {
                            p.controller().abort_with_reason(reason);
                        } else {
                            p.controller().abort();
                        }
                        return signal.throw_if_aborted().map(|()| String::new());
                    }
                    r = p.wait_result() => r,
                }
            };

            signal.throw_if_aborted()?;

            match res {
                Err(err) => {
                    if p.is_last() || err.is_timeout() {
                        return Err(err);
                    }
                }
                Ok(text) => {
                    if !text.is_empty() || p.is_last() {
                        return Ok(text);
                    }
                }
            }
        }

        let recognizer = self
            .inner
            .callbacks
            .lock()
            .ok()
            .and_then(|cb| cb.recognizer.clone())
            .ok_or_else(|| {
                SpeechTranscriptError::Failed("local speech recognizer is not configured".into())
            })?;

        let text = tokio::select! {
            biased;
            () = signal.aborted() => {
                return signal.throw_if_aborted().map(|()| String::new());
            }
            r = recognizer(audio.clone(), signal.clone()) => r?,
        };
        signal.throw_if_aborted()?;
        Ok(text.trim().to_string())
    }

    /// Feeds one `20 ms` mono PCM16 sample slice (`sample_rate_hz / 50` samples).
    /// Blocks with any other sample count are ignored, matching `speech.push`.
    pub fn push_samples(&self, samples: &[i16]) {
        let expected_samples = block_sample_len(self.sample_rate_hz());
        if samples.len() != expected_samples {
            return;
        }
        let bytes = pcm16_samples_to_le_bytes(samples);
        self.push_bytes(&bytes);
    }

    /// Feeds one `20 ms` mono little-endian PCM16 byte slice (`sample_rate_hz / 25` bytes),
    /// advancing the room-noise tracker, speech onset/hangover state machine, speculative local
    /// previews, pause-for-thought joining, and spoken-Stop priority holds.
    pub fn push_bytes(&self, bytes: &[u8]) {
        let (is_working_cb, complete_cb) = match self.inner.callbacks.lock() {
            Ok(cb) => (cb.on_working.clone(), Some(cb.on_complete.clone())),
            Err(_) => (None, None),
        };

        let mut actions = Vec::new();
        {
            let Ok(mut st) = self.inner.state.lock() else {
                return;
            };
            if bytes.len() != block_byte_len(st.sample_rate_hz) {
                return;
            }
            let limit_peaks = !st.active && st.has_local_recognizer;
            let loud = st.room.loud_bytes(bytes, limit_peaks);
            st.parts.push_back(bytes.to_vec());

            if st.overflow {
                while st.parts.len() > PREROLL_BLOCKS {
                    st.parts.pop_front();
                }
                st.quiet = if loud { 0 } else { st.quiet + 1 };
                if st.quiet < THINKING_BLOCKS {
                    let _ = self.inner.unclear_tx.send(st.is_unclear());
                    return;
                }
                st.overflow = false;
                st.quiet = 0;
            } else if !st.active {
                while st.parts.len() > PREROLL_BLOCKS {
                    st.parts.pop_front();
                }
                st.loud = if loud { st.loud + 1 } else { 0 };
                if st.loud >= ONSET_BLOCKS {
                    let working_now = is_working_cb.as_ref().is_some_and(|f| f());
                    st.held = st.has_local_recognizer && (working_now || !st.late.is_empty());
                    st.wordless = false;
                    st.active = true;
                    st.partial_blocks = 0;
                    st.sound = ONSET_BLOCKS;
                    st.limit = st.room.limit();
                    st.quiet = 0;
                    st.attempts = 0;
                    st.skip_previews = false;
                    if !st.held {
                        actions.push(CallbackAction::OnsetStart);
                    }
                }
            } else {
                if st.room.limit() > 2.0 * st.limit {
                    st.settle();
                }
                st.loud = if loud { st.loud + 1 } else { 0 };
                if loud {
                    st.sound += 1;
                }
                let limit = if st.has_local_recognizer {
                    THINKING_BLOCKS
                } else {
                    st.pause_blocks
                };
                // Ignore brief 1-3 block noises in the middle of a thinking pause. Near the end of
                // the pause there isn't time to separate a noise from a word onset, so extend the
                // full pause again.
                let talking = loud
                    && (st.quiet < st.pause_blocks
                        || st.loud >= ONSET_BLOCKS
                        || st.quiet >= limit.saturating_sub(ONSET_BLOCKS));
                if talking {
                    st.discard_transcript();
                } else if loud && let Some(ref mut pending_slot) = st.pending {
                    pending_slot.stale = true;
                }
                if !loud && !st.is_undecided() {
                    st.discard_partial();
                }
                if talking && st.partial_request.is_none() {
                    st.partial_blocks += 1;
                    let enough = if st.is_undecided() && st.is_quick() {
                        UNDECIDED_QUICK_PREVIEW_BLOCKS
                    } else {
                        PREVIEW_BLOCKS
                    };
                    if st.partial_blocks >= enough {
                        st.partial_blocks = 0;
                        Self::start_partial_locked(&mut st, &mut actions);
                    }
                }
                st.quiet = if talking { 0 } else { st.quiet + 1 };

                let early_quiet = st.pause_blocks.saturating_sub(EARLY_HEAR_LEAD_BLOCKS);
                let max_attempts = if st
                    .effective_took_ms()
                    .is_some_and(|ms| ms > SLOW_TRANSCRIPTION_MS)
                {
                    1
                } else {
                    2
                };
                if st.has_local_recognizer
                    && st.quiet == early_quiet
                    && st.parts.len() <= MAX_EARLY_BLOCKS
                    && st.attempts < max_attempts
                {
                    st.attempts += 1;
                    Self::hear_locked(&mut st, false, &mut actions);
                }

                let paused = !loud && st.quiet >= limit;
                if paused || st.parts.len() >= LONGEST_BLOCKS {
                    Self::end_locked(&mut st, &mut actions);
                    st.overflow = !paused;
                } else if st.has_local_recognizer {
                    if let Some(ref cb) = complete_cb {
                        Self::decide_locked(&mut st, cb.as_ref(), &mut actions);
                    } else {
                        Self::decide_locked(&mut st, &|_| false, &mut actions);
                    }
                }
            }

            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }

        self.run_actions(actions);
    }

    fn start_partial_locked(st: &mut SpeechState, actions: &mut Vec<CallbackAction>) {
        if !st.partial_enabled || st.parts.len() < MIN_PARTIAL_BLOCKS {
            return;
        }
        if !st.is_undecided()
            && (st.skip_previews || st.parts.len() > MAX_EARLY_BLOCKS || !st.is_quick())
        {
            return;
        }
        let id = st.next_request_id;
        st.next_request_id += 1;
        let controller = SpeechAbortController::new();
        let signal = controller.signal();
        let has_sound = st.sound > 0;
        let audio = if has_sound {
            st.concat_parts_wav()
        } else {
            WavAudio::from_pcm_bytes(Vec::new(), st.sample_rate_hz)
        };
        st.partial_request = Some(PartialSlot { id, controller });
        actions.push(CallbackAction::SpawnPartialRead {
            id,
            signal,
            audio,
            has_sound,
        });
    }

    fn hear_locked(st: &mut SpeechState, last: bool, actions: &mut Vec<CallbackAction>) {
        let id = st.next_request_id;
        st.next_request_id += 1;
        let pending = PendingTranscript::new(id, last);
        let has_sound = st.sound > 0;
        let audio = if has_sound {
            st.concat_parts_wav()
        } else {
            WavAudio::from_pcm_bytes(Vec::new(), st.sample_rate_hz)
        };
        st.pending = Some(PendingSlot {
            handle: pending.clone(),
            stale: false,
        });
        actions.push(CallbackAction::SpawnPendingRead {
            pending,
            audio,
            has_sound,
        });
    }

    fn heard_locked(st: &mut SpeechState, text: Option<&str>, actions: &mut Vec<CallbackAction>) {
        if !st.held {
            return;
        }
        let non_empty = text.is_some_and(|t| !t.is_empty());
        st.wordless = !non_empty;
        let Some(words) = text.filter(|t| !t.is_empty()) else {
            return;
        };
        st.held = false;
        actions.push(CallbackAction::InterjectStart);
        if is_spoken_stop(words) {
            actions.push(CallbackAction::SpokenStopPriority(words.to_string()));
        }
    }

    fn arrive_locked(st: &mut SpeechState, pending_id: u64, actions: &mut Vec<CallbackAction>) {
        let Some(pos) = st.late.iter().position(|c| c.pending.id() == pending_id) else {
            return;
        };
        let clip = st.late.remove(pos);
        let text = clip.pending.text();
        let has_words = text.as_deref().is_some_and(|t| !t.is_empty());
        let has_error = clip.pending.error().is_some();
        if !has_words && !has_error {
            return;
        }
        actions.push(CallbackAction::InterjectStart);
        let spoken_stop_detected = text.as_deref().is_some_and(is_spoken_stop);
        if let Some(ref words) = text
            && spoken_stop_detected
        {
            actions.push(CallbackAction::SpokenStopPriority(words.clone()));
        }
        let brief = clip.pending.is_brief();
        actions.push(CallbackAction::Submit(SubmittedUtterance {
            audio: clip.audio,
            pending: Some(clip.pending),
            sound_blocks: if brief { 0 } else { BRIEF_BLOCKS },
            brief,
            spoken_stop_detected,
        }));
    }

    fn decide_locked(
        st: &mut SpeechState,
        complete: &dyn Fn(&str) -> bool,
        actions: &mut Vec<CallbackAction>,
    ) {
        if st.quiet < st.pause_blocks || st.loud > 0 {
            return;
        }
        let Some(ref slot) = st.pending else {
            if st.parts.len() <= GUESS_BLOCKS {
                Self::hear_locked(st, true, actions);
            }
            return;
        };
        if !slot.handle.is_settled() || slot.stale {
            return;
        }
        let last = slot.handle.is_last();
        let outcome = slot.handle.settled_outcome();
        match outcome {
            Some(Ok(ref text)) if !text.is_empty() => {
                if complete(text) {
                    Self::end_locked(st, actions);
                }
            }
            Some(Err(ref err)) if last || err.is_timeout() => {
                Self::end_locked(st, actions);
            }
            Some(_) if last => {
                Self::end_locked(st, actions);
            }
            _ => {
                Self::hear_locked(st, true, actions);
            }
        }
    }

    fn end_locked(st: &mut SpeechState, actions: &mut Vec<CallbackAction>) {
        if st.pending.as_ref().is_some_and(|s| s.stale) {
            st.discard_transcript();
        }
        let held = st.held;
        let wordless = st.wordless;
        if held && st.pending.is_none() {
            Self::hear_locked(st, true, actions);
        }
        let pending = st.pending.take().map(|s| s.handle);
        let audio = st.concat_parts_wav();
        let sound_blocks = st.sound;
        let brief = sound_blocks < BRIEF_BLOCKS;
        if let Some(ref p) = pending {
            p.set_brief(brief);
        }
        st.clear();

        if held {
            if let Some(p) = pending {
                let already_settled = p.is_settled();
                let pid = p.id();
                st.late.push(LateClip {
                    audio,
                    pending: p,
                    wordless,
                });
                if already_settled {
                    Self::arrive_locked(st, pid, actions);
                }
            }
            return;
        }

        if !st.has_local_recognizer {
            actions.push(CallbackAction::Prepare);
        }
        let pending_text = pending.as_ref().and_then(PendingTranscript::text);
        let spoken_stop_detected = pending_text.as_deref().is_some_and(is_spoken_stop);
        if let Some(words) = pending_text
            && spoken_stop_detected
        {
            actions.push(CallbackAction::SpokenStopPriority(words));
        }
        actions.push(CallbackAction::Submit(SubmittedUtterance {
            audio,
            pending,
            sound_blocks,
            brief,
            spoken_stop_detected,
        }));
    }

    fn on_partial_settled(
        &self,
        id: u64,
        result: Result<String, SpeechTranscriptError>,
        elapsed_ms: Option<f64>,
    ) {
        let mut actions = Vec::new();
        {
            let Ok(mut st) = self.inner.state.lock() else {
                return;
            };
            if let Some(ms) = elapsed_ms {
                st.took_ms = Some(ms);
            }
            let matches_current = st.partial_request.as_ref().is_some_and(|r| r.id == id);
            if !matches_current {
                return;
            }
            st.partial_request = None;
            if let Ok(text) = result {
                Self::heard_locked(&mut st, Some(&text), &mut actions);
                if !text.is_empty() {
                    let stop_match = is_spoken_stop(&text);
                    actions.push(CallbackAction::Partial(PartialPreview {
                        text,
                        is_spoken_stop: stop_match,
                    }));
                }
            }
            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }
        self.run_actions(actions);
    }

    fn on_pending_settled(
        &self,
        pending: &PendingTranscript,
        result: Result<String, SpeechTranscriptError>,
        elapsed_ms: Option<f64>,
    ) {
        pending.resolve(result.clone());

        let complete_cb = self
            .inner
            .callbacks
            .lock()
            .ok()
            .map(|cb| cb.on_complete.clone())
            .unwrap_or_else(|| Arc::new(|_| false));

        let mut actions = Vec::new();
        {
            let Ok(mut st) = self.inner.state.lock() else {
                return;
            };
            if let Some(ms) = elapsed_ms {
                st.took_ms = Some(ms);
            }
            let is_current = st
                .pending
                .as_ref()
                .is_some_and(|slot| slot.handle.id() == pending.id());
            if is_current {
                let text_opt = result.as_ref().ok().map(String::as_str);
                Self::heard_locked(&mut st, text_opt, &mut actions);
                Self::decide_locked(&mut st, complete_cb.as_ref(), &mut actions);
            }
            if st.late.iter().any(|c| c.pending.id() == pending.id()) {
                Self::arrive_locked(&mut st, pending.id(), &mut actions);
            }
            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }
        self.run_actions(actions);
    }

    fn run_actions(&self, actions: Vec<CallbackAction>) {
        if actions.is_empty() {
            return;
        }
        for action in actions {
            match action {
                CallbackAction::OnsetStart => {
                    self.invoke_start_with_mode(StartMode::Onset);
                }
                CallbackAction::InterjectStart => {
                    self.invoke_start_with_mode(StartMode::Interject);
                }
                CallbackAction::Partial(preview) => {
                    let cb = self
                        .inner
                        .callbacks
                        .lock()
                        .ok()
                        .and_then(|c| c.on_partial.clone());
                    if let Some(f) = cb {
                        f(preview);
                    }
                }
                CallbackAction::SpokenStopPriority(words) => {
                    let cb = self
                        .inner
                        .callbacks
                        .lock()
                        .ok()
                        .and_then(|c| c.on_spoken_stop.clone());
                    if let Some(f) = cb {
                        f(&words);
                    }
                }
                CallbackAction::Prepare => {
                    let cb = self
                        .inner
                        .callbacks
                        .lock()
                        .ok()
                        .and_then(|c| c.on_prepare.clone());
                    if let Some(f) = cb {
                        f();
                    }
                }
                CallbackAction::Submit(utterance) => {
                    let cb = self
                        .inner
                        .callbacks
                        .lock()
                        .ok()
                        .and_then(|c| c.on_submit.clone());
                    if let Some(f) = cb {
                        f(utterance);
                    }
                }
                CallbackAction::SpawnPartialRead {
                    id,
                    signal,
                    audio,
                    has_sound,
                } => {
                    self.spawn_partial_task(id, signal, audio, has_sound);
                }
                CallbackAction::SpawnPendingRead {
                    pending,
                    audio,
                    has_sound,
                } => {
                    self.spawn_pending_task(pending, audio, has_sound);
                }
            }
        }
    }

    fn invoke_start_with_mode(&self, mode: StartMode) {
        if let Ok(mut st) = self.inner.state.lock() {
            st.active_start_mode = mode;
        }
        let cb = self
            .inner
            .callbacks
            .lock()
            .ok()
            .and_then(|c| c.on_start.clone());
        if let Some(f) = cb {
            f();
        }
        if let Ok(mut st) = self.inner.state.lock() {
            st.active_start_mode = StartMode::None;
            let _ = self.inner.unclear_tx.send(st.is_unclear());
        }
    }

    fn spawn_future<F>(&self, fut: F)
    where
        F: Future<Output = ()> + Send + 'static,
    {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(fut);
            return;
        }
        let stored = self
            .inner
            .runtime_handle
            .lock()
            .ok()
            .and_then(|slot| slot.clone());
        if let Some(handle) = stored {
            handle.spawn(fut);
            return;
        }
        std::thread::spawn(move || {
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                rt.block_on(fut);
            }
        });
    }

    fn spawn_partial_task(
        &self,
        id: u64,
        signal: SpeechAbortSignal,
        audio: WavAudio,
        has_sound: bool,
    ) {
        let speech = self.clone();
        let recognizer = self
            .inner
            .callbacks
            .lock()
            .ok()
            .and_then(|cb| cb.recognizer.clone());

        self.spawn_future(async move {
            if !has_sound {
                speech.on_partial_settled(id, Ok(String::new()), None);
                return;
            }
            let Some(recognize) = recognizer else {
                speech.on_partial_settled(
                    id,
                    Err(SpeechTranscriptError::Failed(
                        "local speech recognizer is not configured".into(),
                    )),
                    None,
                );
                return;
            };
            let started = Instant::now();
            let outcome = recognize(audio, signal.clone()).await;
            if signal.is_aborted() {
                speech.on_partial_settled(
                    id,
                    Err(SpeechTranscriptError::Aborted(
                        signal.reason().unwrap_or_else(|| "AbortError".into()),
                    )),
                    None,
                );
                return;
            }
            match outcome {
                Ok(raw) => {
                    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
                    speech.on_partial_settled(id, Ok(raw.trim().to_string()), Some(elapsed));
                }
                Err(err) => {
                    speech.on_partial_settled(id, Err(err), None);
                }
            }
        });
    }

    fn spawn_pending_task(&self, pending: PendingTranscript, audio: WavAudio, has_sound: bool) {
        let speech = self.clone();
        let recognizer = self
            .inner
            .callbacks
            .lock()
            .ok()
            .and_then(|cb| cb.recognizer.clone());

        self.spawn_future(async move {
            let signal = pending.signal();
            if !has_sound {
                speech.on_pending_settled(&pending, Ok(String::new()), None);
                return;
            }
            let Some(recognize) = recognizer else {
                speech.on_pending_settled(
                    &pending,
                    Err(SpeechTranscriptError::Failed(
                        "local speech recognizer is not configured".into(),
                    )),
                    None,
                );
                return;
            };
            let started = Instant::now();
            let outcome = recognize(audio, signal.clone()).await;
            if signal.is_aborted() {
                speech.on_pending_settled(
                    &pending,
                    Err(SpeechTranscriptError::Aborted(
                        signal.reason().unwrap_or_else(|| "AbortError".into()),
                    )),
                    None,
                );
                return;
            }
            match outcome {
                Ok(raw) => {
                    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
                    speech.on_pending_settled(&pending, Ok(raw.trim().to_string()), Some(elapsed));
                }
                Err(err) => {
                    speech.on_pending_settled(&pending, Err(err), None);
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & Behavioral Tests (Porting OpenSky's Speech Test Suite)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::oneshot;

    fn solid_block(rate_hz: u32, amplitude: i16) -> Vec<u8> {
        let samples = vec![amplitude; block_sample_len(rate_hz)];
        pcm16_samples_to_le_bytes(&samples)
    }

    fn alternating_block(rate_hz: u32, amplitude: i16) -> Vec<u8> {
        let count = block_sample_len(rate_hz);
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            samples.push(if i % 2 == 0 { -amplitude } else { amplitude });
        }
        pcm16_samples_to_le_bytes(&samples)
    }

    async fn settle_tasks() {
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn wav_encoding_and_power_math_match_opensky_wave_and_isloud() {
        let samples = [0i16, 400, -400, 1200];
        let pcm = pcm16_samples_to_le_bytes(&samples);
        let url = encode_wav_data_url(&pcm, 16_000);
        assert!(url.starts_with("data:audio/wav;base64,"));

        let decoded = decode_wav_data_url(&url).expect("valid wav data url");
        assert_eq!(decoded.len(), 44 + pcm.len());
        assert_eq!(&decoded[0..4], b"RIFF");
        assert_eq!(&decoded[8..16], b"WAVEfmt ");
        assert_eq!(
            u32::from_le_bytes([decoded[24], decoded[25], decoded[26], decoded[27]]),
            16_000
        );
        assert_eq!(&decoded[36..40], b"data");
        assert_eq!(&decoded[44..], pcm.as_slice());

        let quiet = solid_block(16_000, 380);
        let loud = solid_block(16_000, 381);
        assert!(!is_loud_bytes(&quiet));
        assert!(is_loud_bytes(&loud));
        assert_eq!(power_bytes(&[], f64::INFINITY), 0.0);
    }

    #[tokio::test]
    async fn short_1ms_impacts_leave_pending_task_alone_while_real_speech_interrupts() {
        let (tx, rx) = oneshot::channel::<String>();
        let rx_slot = Arc::new(Mutex::new(Some(rx)));
        let signals: Arc<Mutex<Vec<SpeechAbortSignal>>> = Arc::new(Mutex::new(Vec::new()));
        let submitted: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let speech = OsSpeech::new(16_000);
        let current_turn: Arc<Mutex<Option<SpeechAbortController>>> = Arc::new(Mutex::new(None));
        let s_start_turn = current_turn.clone();
        let s_reset2 = speech.clone();
        speech.set_on_start(move || {
            if let Some(prev) = s_start_turn.lock().unwrap().take() {
                prev.abort();
            }
            s_reset2.reset();
        });

        let s_sub = speech.clone();
        let sub_list = submitted.clone();
        let turn_slot = current_turn.clone();
        speech.set_on_submit(move |utt| {
            let controller = utt
                .pending
                .as_ref()
                .map(|p| p.controller().clone())
                .unwrap_or_default();
            let sig = controller.signal();
            *turn_slot.lock().unwrap() = Some(controller);
            let s = s_sub.clone();
            let out = sub_list.clone();
            tokio::spawn(async move {
                if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await
                    && !sig.is_aborted()
                    && !text.is_empty()
                {
                    out.lock().unwrap().push(text);
                }
            });
        });

        let sig_list = signals.clone();
        speech.use_local_transcription_with_builtin_complete(
            move |_audio, sig| {
                sig_list.lock().unwrap().push(sig.clone());
                let rx_opt = rx_slot.lock().unwrap().take();
                async move {
                    if let Some(waiter) = rx_opt {
                        tokio::select! {
                            () = sig.aborted() => Err(SpeechTranscriptError::Aborted("aborted".into())),
                            res = waiter => Ok(res.unwrap_or_default()),
                        }
                    } else {
                        Ok("Stop listening.".into())
                    }
                }
            },
            None::<fn(&str)>,
        );

        // Speak 10 loud blocks + 60 quiet blocks -> submits turn 1 waiting on `rx`.
        for _ in 0..10 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        for _ in 0..60 {
            speech.push_bytes(&solid_block(16_000, 0));
        }
        settle_tasks().await;
        assert_eq!(signals.lock().unwrap().len(), 1);
        assert!(!signals.lock().unwrap()[0].is_aborted());

        // A loud 1 ms peak (16 samples at +-30,000 in a 320-sample 20 ms block):
        // uncapped `is_loud_bytes` is true, but peak-capped pre-onset `RoomNoiseFloor` rejects it!
        let mut impact_samples = vec![0i16; 320];
        for (i, slot) in impact_samples.iter_mut().take(16).enumerate() {
            *slot = if i % 2 == 1 { 30_000 } else { -30_000 };
        }
        let impact = pcm16_samples_to_le_bytes(&impact_samples);
        assert!(is_loud_bytes(&impact));
        for _ in 0..8 {
            speech.push_bytes(&impact);
        }
        assert!(!signals.lock().unwrap()[0].is_aborted());

        // Four consecutive blocks of sustained speech interrupt immediately on onset (80 ms)!
        for _ in 0..4 {
            speech.push_bytes(&solid_block(16_000, 4_500));
        }
        assert!(signals.lock().unwrap()[0].is_aborted());
        let _ = tx.send("Scroll down.".into());
        settle_tasks().await;
        assert!(submitted.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn preview_missing_a_pause_sets_skip_previews_and_never_queues_ahead_of_final() {
        let (tx, rx) = oneshot::channel::<String>();
        let rx_slot = Arc::new(Mutex::new(Some(rx)));
        let call_count = Arc::new(AtomicUsize::new(0));
        let signals: Arc<Mutex<Vec<SpeechAbortSignal>>> = Arc::new(Mutex::new(Vec::new()));
        let previews: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let finals: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let speech = OsSpeech::new(16_000);
        let s_sub = speech.clone();
        let finals_clone = finals.clone();
        let previews_on_submit = previews.clone();
        speech.set_on_submit(move |utt| {
            let s = s_sub.clone();
            let f = finals_clone.clone();
            let p = previews_on_submit.clone();
            let sig = SpeechAbortController::new().signal();
            tokio::spawn(async move {
                if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                    let clean = filter_whisper_hallucination(&text, None);
                    p.lock().unwrap().push(clean.clone());
                    f.lock().unwrap().push(clean);
                }
            });
        });

        let sigs = signals.clone();
        let calls = call_count.clone();
        let prev_cb = previews.clone();
        speech.use_local_transcription_with_builtin_complete(
            move |_audio, sig| {
                let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
                sigs.lock().unwrap().push(sig);
                let rx_opt = if n == 1 {
                    rx_slot.lock().unwrap().take()
                } else {
                    None
                };
                async move {
                    if let Some(waiter) = rx_opt {
                        Ok(waiter.await.unwrap_or_default())
                    } else {
                        Ok("Scroll down.".into())
                    }
                }
            },
            Some(move |text: &str| {
                prev_cb
                    .lock()
                    .unwrap()
                    .push(filter_whisper_hallucination(text, None));
            }),
        );

        // 20 loud blocks -> triggers partial preview #1 (4 onset + 15 talking = block 19)
        for _ in 0..20 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        settle_tasks().await;
        assert_eq!(signals.lock().unwrap().len(), 1);

        // 2 quiet blocks -> aborts partial #1 and sets `skip_previews = true`
        for _ in 0..2 {
            speech.push_bytes(&solid_block(16_000, 0));
        }
        assert!(signals.lock().unwrap()[0].is_aborted());

        // 20 loud, 2 quiet, 20 loud -> no additional partial previews queued!
        for _ in 0..20 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        for _ in 0..2 {
            speech.push_bytes(&solid_block(16_000, 0));
        }
        for _ in 0..20 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        settle_tasks().await;
        assert_eq!(signals.lock().unwrap().len(), 1);

        // 13 quiet blocks -> early hear at quiet=6 resolves "Scroll down.", ends at quiet=13.
        for i in 0..13 {
            speech.push_bytes(&solid_block(16_000, 0));
            if i == 6 {
                settle_tasks().await;
            }
        }
        // Late resolution of aborted preview #1 ("Scroll up.") must be ignored.
        let _ = tx.send("Scroll up.".into());
        settle_tasks().await;

        assert_eq!(signals.lock().unwrap().len(), 2);
        assert_eq!(*previews.lock().unwrap(), vec!["Scroll down".to_string()]);
        assert_eq!(*finals.lock().unwrap(), vec!["Scroll down".to_string()]);
    }

    #[tokio::test]
    async fn joins_request_across_pause_for_thought_and_ignores_mid_pause_noise() {
        // Part 1: 700 ms (35 blocks) thinking pause joins "Open the sample document" + "budget final"
        let calls = Arc::new(AtomicUsize::new(0));
        let signals: Arc<Mutex<Vec<SpeechAbortSignal>>> = Arc::new(Mutex::new(Vec::new()));
        let heard: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let speech = OsSpeech::new(16_000);
        let s_sub = speech.clone();
        let heard_sub = heard.clone();
        speech.set_on_submit(move |utt| {
            let s = s_sub.clone();
            let h = heard_sub.clone();
            let sig = SpeechAbortController::new().signal();
            tokio::spawn(async move {
                if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                    h.lock().unwrap().push(text);
                }
            });
        });

        let c_ref = calls.clone();
        let s_ref = signals.clone();
        speech.use_local_transcription_with_builtin_complete(
            move |_audio, sig| {
                let n = c_ref.fetch_add(1, Ordering::SeqCst) + 1;
                s_ref.lock().unwrap().push(sig);
                async move {
                    if n == 1 {
                        Ok("Open the sample document".into())
                    } else {
                        Ok("Open the sample document budget final".into())
                    }
                }
            },
            None::<fn(&str)>,
        );

        for _ in 0..10 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        // 35 quiet blocks (700 ms) -> early STT hears incomplete prefix, waits for speaker!
        for i in 0..35 {
            speech.push_bytes(&solid_block(16_000, 0));
            if i == 6 {
                settle_tasks().await;
            }
        }
        settle_tasks().await;
        assert_eq!(signals.lock().unwrap().len(), 1);
        assert!(heard.lock().unwrap().is_empty());

        // Speaker resumes with "budget final" -> aborts early transcript #1!
        for _ in 0..20 {
            speech.push_bytes(&solid_block(16_000, 5_000));
        }
        assert!(signals.lock().unwrap()[0].is_aborted());

        for _ in 0..59 {
            speech.push_bytes(&solid_block(16_000, 0));
        }
        settle_tasks().await;
        assert!(heard.lock().unwrap().is_empty());

        // 60th quiet block (1,200 ms) finalizes the joined sentence!
        speech.push_bytes(&solid_block(16_000, 0));
        settle_tasks().await;
        assert_eq!(
            *heard.lock().unwrap(),
            vec!["Open the sample document budget final".to_string()]
        );

        // Part 2: A 2-block noise in the middle of a pause neither ends nor prolongs the 60-block pause,
        // and marks the early transcript stale so the full clip is re-read at block 60.
        let calls2 = Arc::new(AtomicUsize::new(0));
        let heard2: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let speech2 = OsSpeech::new(16_000);
        let s2_sub = speech2.clone();
        let h2_sub = heard2.clone();
        speech2.set_on_submit(move |utt| {
            let s = s2_sub.clone();
            let h = h2_sub.clone();
            let sig = SpeechAbortController::new().signal();
            tokio::spawn(async move {
                if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                    h.lock().unwrap().push(text);
                }
            });
        });
        let c2 = calls2.clone();
        speech2.use_local_transcription_with_builtin_complete(
            move |_audio, _sig| {
                let n = c2.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    Ok(if n == 1 {
                        "Scroll".into()
                    } else {
                        "Scroll up".into()
                    })
                }
            },
            None::<fn(&str)>,
        );

        for _ in 0..10 {
            speech2.push_bytes(&solid_block(16_000, 5_000));
        }
        for i in 0..30 {
            speech2.push_bytes(&solid_block(16_000, 0));
            if i == 6 {
                settle_tasks().await;
            }
        }
        // 2-block mid-pause noise (quiet becomes 31, 32)
        for _ in 0..2 {
            speech2.push_bytes(&solid_block(16_000, 5_000));
        }
        // 27 more quiet blocks -> quiet = 59 (not ended yet!)
        for _ in 0..27 {
            speech2.push_bytes(&solid_block(16_000, 0));
        }
        settle_tasks().await;
        assert!(heard2.lock().unwrap().is_empty());

        // 1 more quiet block -> quiet = 60 -> ends right on schedule and re-reads "Scroll up"!
        speech2.push_bytes(&solid_block(16_000, 0));
        settle_tasks().await;
        assert_eq!(*heard2.lock().unwrap(), vec!["Scroll up".to_string()]);
        assert_eq!(calls2.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn short_voice_onset_at_end_of_pause_continues_across_consonant_gap() {
        for onset in [1usize, 2, 3] {
            let calls = Arc::new(AtomicUsize::new(0));
            let signals: Arc<Mutex<Vec<SpeechAbortSignal>>> = Arc::new(Mutex::new(Vec::new()));
            let heard: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

            let speech = OsSpeech::new(16_000);
            let s_sub = speech.clone();
            let h_sub = heard.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let h = h_sub.clone();
                let sig = SpeechAbortController::new().signal();
                tokio::spawn(async move {
                    if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                        h.lock().unwrap().push(text);
                    }
                });
            });

            let c_ref = calls.clone();
            let s_ref = signals.clone();
            speech.use_local_transcription_with_builtin_complete(
                move |_audio, sig| {
                    let n = c_ref.fetch_add(1, Ordering::SeqCst) + 1;
                    s_ref.lock().unwrap().push(sig);
                    async move {
                        Ok(if n == 1 {
                            "Type the words".into()
                        } else {
                            "Type the words sample text".into()
                        })
                    }
                },
                None::<fn(&str)>,
            );

            for _ in 0..10 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for i in 0..(60 - onset) {
                speech.push_bytes(&solid_block(16_000, 0));
                if i == 6 {
                    settle_tasks().await;
                }
            }
            for _ in 0..onset {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            // 1 quiet block right after the short onset must NOT end the request!
            speech.push_bytes(&solid_block(16_000, 0));
            settle_tasks().await;
            assert!(heard.lock().unwrap().is_empty());

            for _ in 0..10 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for _ in 0..60 {
                speech.push_bytes(&solid_block(16_000, 0));
            }
            settle_tasks().await;
            assert!(signals.lock().unwrap()[0].is_aborted());
            assert_eq!(
                *heard.lock().unwrap(),
                vec!["Type the words sample text".to_string()]
            );
        }
    }

    #[tokio::test]
    async fn cough_rejection_marks_short_wordless_sounds_brief_and_clears_partials() {
        for (loud_blocks, expected_brief) in [(8usize, true), (20usize, false)] {
            let outcomes: Arc<Mutex<Vec<(bool, NoTranscriptOutcome)>>> =
                Arc::new(Mutex::new(Vec::new()));
            let partials: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

            let speech = OsSpeech::new(16_000);
            let s_sub = speech.clone();
            let out_ref = outcomes.clone();
            let part_ref = partials.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let out = out_ref.clone();
                let p_log = part_ref.clone();
                let sig = SpeechAbortController::new().signal();
                tokio::spawn(async move {
                    let text = s
                        .transcript(&utt.audio, &sig, utt.pending.as_ref())
                        .await
                        .unwrap();
                    assert!(text.is_empty());
                    let mut missed_brief = false;
                    dispatch_no_transcript(
                        utt.pending.as_ref(),
                        Some(|p: &str| p_log.lock().unwrap().push(p.to_string())),
                        Some(|b: bool| missed_brief = b),
                        |_msg: &str| {},
                    );
                    let classified = classify_no_transcript(utt.pending.as_ref(), true);
                    out.lock().unwrap().push((missed_brief, classified));
                });
            });

            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async { Ok(String::new()) },
                None::<fn(&str)>,
            );

            for _ in 0..loud_blocks {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for i in 0..60 {
                speech.push_bytes(&solid_block(16_000, 0));
                if i == 6 || i == 13 {
                    settle_tasks().await;
                }
            }
            settle_tasks().await;

            let recorded = outcomes.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].0, expected_brief);
            if expected_brief {
                assert_eq!(recorded[0].1, NoTranscriptOutcome::BriefNoiseIgnored);
            } else {
                assert_eq!(
                    recorded[0].1,
                    NoTranscriptOutcome::MissedSpeech {
                        message: DEFAULT_MISSED_SPEECH_PROMPT.to_string()
                    }
                );
            }
            assert_eq!(*partials.lock().unwrap(), vec![String::new()]);
        }
    }

    #[tokio::test]
    async fn adaptive_room_noise_floor_settles_hears_stop_in_loud_rooms_and_keeps_soft_first_word()
    {
        // 1. Steady loud rooms (up to clear-speech amplitude 4500) never trigger Whisper once settled,
        //    yet a spoken "Stop" over them is always heard and cleanly ends!
        for (room_amp, voice_amp) in [
            (900i16, 5_400i16),
            (1_700, 4_300),
            (2_300, 4_300),
            (4_500, 8_000),
        ] {
            let reads = Arc::new(AtomicUsize::new(0));
            let clips = Arc::new(AtomicUsize::new(0));

            let speech = OsSpeech::new(16_000);
            let clips_sub = clips.clone();
            speech.set_on_submit(move |_utt| {
                clips_sub.fetch_add(1, Ordering::SeqCst);
            });
            let reads_ref = reads.clone();
            speech.use_local_transcription_with_builtin_complete(
                move |_audio, _sig| {
                    reads_ref.fetch_add(1, Ordering::SeqCst);
                    async { Ok("Stop listening.".into()) }
                },
                None::<fn(&str)>,
            );

            for _ in 0..260 {
                speech.push_bytes(&alternating_block(16_000, room_amp));
            }
            settle_tasks().await;
            let before_clips = clips.load(Ordering::SeqCst);
            // Zero Whisper calls for pure room noise!
            assert_eq!(reads.load(Ordering::SeqCst), 0, "room={room_amp}");

            // Speak "Stop" over the loud room
            for _ in 0..15 {
                speech.push_bytes(&alternating_block(16_000, voice_amp));
            }
            for i in 0..75 {
                speech.push_bytes(&alternating_block(16_000, room_amp));
                if i == 6 || i == 13 {
                    settle_tasks().await;
                }
            }
            settle_tasks().await;
            assert_eq!(reads.load(Ordering::SeqCst), 1, "room={room_amp}");
            assert_eq!(
                clips.load(Ordering::SeqCst),
                before_clips + 1,
                "room={room_amp}"
            );

            // 300 more blocks of room noise never start another request
            for _ in 0..300 {
                speech.push_bytes(&alternating_block(16_000, room_amp));
            }
            settle_tasks().await;
            assert_eq!(reads.load(Ordering::SeqCst), 1, "room={room_amp}");
            assert_eq!(
                clips.load(Ordering::SeqCst),
                before_clips + 1,
                "room={room_amp}"
            );
        }

        // 2. Soft first word (`2100` < `3 * 850 = 2550`, > `2 * 850 = 1700`) spoken before the
        //    room floor settles stays in the clip, and when the room later goes quiet (`0`),
        //    a soft `580` voice is still captured!
        let read_payloads: Arc<Mutex<Vec<Vec<i16>>>> = Arc::new(Mutex::new(Vec::new()));
        let clips2 = Arc::new(AtomicUsize::new(0));
        let speech2 = OsSpeech::new(16_000);
        let c2 = clips2.clone();
        speech2.set_on_submit(move |_utt| {
            c2.fetch_add(1, Ordering::SeqCst);
        });
        let rp = read_payloads.clone();
        speech2.use_local_transcription_with_builtin_complete(
            move |audio, _sig| {
                rp.lock().unwrap().push(audio.samples());
                async { Ok("Stop listening.".into()) }
            },
            None::<fn(&str)>,
        );

        for _ in 0..60 {
            speech2.push_bytes(&alternating_block(16_000, 850));
        }
        for _ in 0..12 {
            speech2.push_bytes(&alternating_block(16_000, 2_100));
        }
        for _ in 0..6 {
            for _ in 0..3 {
                speech2.push_bytes(&alternating_block(16_000, 850));
            }
            for _ in 0..12 {
                speech2.push_bytes(&alternating_block(16_000, 5_100));
            }
        }
        for i in 0..70 {
            speech2.push_bytes(&alternating_block(16_000, 850));
            if i == 6 || i == 13 {
                settle_tasks().await;
            }
        }
        settle_tasks().await;
        assert_eq!(clips2.load(Ordering::SeqCst), 1);
        {
            let payloads = read_payloads.lock().unwrap();
            let first_samples = &payloads[0];
            assert_eq!(
                first_samples.iter().filter(|&&x| x.abs() == 2_100).count(),
                12 * 320
            );
            assert_eq!(
                first_samples.iter().filter(|&&x| x.abs() == 5_100).count(),
                72 * 320
            );
        }

        // Room drops to silence -> floor follows it down -> quiet 580 voice triggers clip 2!
        for _ in 0..70 {
            speech2.push_bytes(&alternating_block(16_000, 0));
        }
        for _ in 0..15 {
            speech2.push_bytes(&alternating_block(16_000, 580));
        }
        for i in 0..65 {
            speech2.push_bytes(&alternating_block(16_000, 0));
            if i == 6 || i == 13 {
                settle_tasks().await;
            }
        }
        settle_tasks().await;
        assert_eq!(clips2.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn active_work_ignores_noise_holds_unclear_and_gives_instant_spoken_stop_priority() {
        // 1. Wordless noises never interrupt active work and leave `is_unclear() == false`.
        {
            let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_reset = speech.clone();
            let ev_start = events.clone();
            speech.set_on_start(move || {
                s_reset.reset();
                ev_start.lock().unwrap().push("start".into());
            });
            speech.set_on_working(|| true);
            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async { Ok(String::new()) },
                Some(|_text: &str| {}),
            );

            for _ in 0..3 {
                for _ in 0..20 {
                    speech.push_bytes(&solid_block(16_000, 5_000));
                    settle_tasks().await;
                }
                for _ in 0..70 {
                    speech.push_bytes(&solid_block(16_000, 0));
                    settle_tasks().await;
                }
            }
            assert!(events.lock().unwrap().is_empty());
            assert!(!speech.is_unclear());
        }

        // 2. Spoken words interrupt active work immediately on the 8-block (160 ms) accelerated
        //    partial preview ("start" before "partial ..."), and `wait_until_clear` wakes immediately!
        {
            let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_reset = speech.clone();
            let ev_start = events.clone();
            speech.set_on_start(move || {
                s_reset.reset();
                ev_start.lock().unwrap().push("start".into());
            });
            let s_sub = speech.clone();
            let ev_sub = events.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let ev = ev_sub.clone();
                let sig = utt
                    .pending
                    .as_ref()
                    .map(PendingTranscript::signal)
                    .unwrap_or_else(SpeechAbortSignal::aborted_now);
                tokio::spawn(async move {
                    if let Ok(text) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                        ev.lock().unwrap().push(format!("submit {text}"));
                    }
                });
            });
            speech.set_on_working(|| true);
            let ev_part = events.clone();
            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async { Ok("make it blue instead".into()) },
                Some(move |text: &str| {
                    ev_part.lock().unwrap().push(format!("partial {text}"));
                }),
            );

            // 4 loud blocks -> onset while working -> `held = true`, `is_unclear() = true`, no "start" yet!
            for _ in 0..4 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            assert!(speech.is_unclear());
            assert!(events.lock().unwrap().is_empty());

            // Spawn `wait_until_clear` to verify zero-polling reactive wakeup
            let s_wait = speech.clone();
            let wait_sig = SpeechAbortController::new().signal();
            let waiter = tokio::spawn(async move { s_wait.wait_until_clear(&wait_sig).await });

            // 8 more loud blocks (160 ms) -> accelerated partial preview recognizes words and interjects!
            for _ in 0..8 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            settle_tasks().await;
            waiter.await.unwrap().unwrap();
            assert!(!speech.is_unclear());
            assert_eq!(
                *events.lock().unwrap(),
                vec![
                    "start".to_string(),
                    "partial make it blue instead".to_string()
                ]
            );

            for _ in 0..20 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for _ in 0..70 {
                speech.push_bytes(&solid_block(16_000, 0));
            }
            settle_tasks().await;
            let final_events = events.lock().unwrap();
            assert_eq!(
                final_events
                    .iter()
                    .filter(|e| e.as_str() == "start")
                    .count(),
                1
            );
            assert_eq!(
                final_events.last().map(String::as_str),
                Some("submit make it blue instead")
            );
        }

        // 3. A crisp "Stop." too short for a partial preview (9 blocks) still interrupts at
        //    `quiet == 6` (`120 ms`) before the `260 ms` pause ends, AND fires `on_spoken_stop`!
        {
            let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let stop_hits: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_reset = speech.clone();
            let ev_start = events.clone();
            speech.set_on_start(move || {
                s_reset.reset();
                ev_start.lock().unwrap().push("start".into());
            });
            let stops_ref = stop_hits.clone();
            speech.set_on_spoken_stop(move |phrase| {
                stops_ref.lock().unwrap().push(phrase.to_string());
            });
            speech.set_on_working(|| true);
            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async { Ok("Stop.".into()) },
                Some(|_text: &str| {}),
            );

            for _ in 0..9 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for _ in 0..5 {
                speech.push_bytes(&solid_block(16_000, 0));
            }
            settle_tasks().await;
            assert!(events.lock().unwrap().is_empty());

            // 6th quiet block (120 ms) fires `hear(false)` -> recognizes "Stop." -> interjects immediately!
            speech.push_bytes(&solid_block(16_000, 0));
            settle_tasks().await;
            assert_eq!(*events.lock().unwrap(), vec!["start".to_string()]);
            assert_eq!(*stop_hits.lock().unwrap(), vec!["Stop.".to_string()]);
        }

        // 4. A sound that local STT failed to transcribe during active work fail-safely interrupts
        //    the running task (because the user could have said "Stop") and reports the error!
        {
            let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_reset = speech.clone();
            let ev_start = events.clone();
            speech.set_on_start(move || {
                s_reset.reset();
                ev_start.lock().unwrap().push("start".into());
            });
            let s_sub = speech.clone();
            let ev_sub = events.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let ev = ev_sub.clone();
                let sig = utt.pending.as_ref().unwrap().signal();
                tokio::spawn(async move {
                    let msg = match s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                        Ok(t) => t,
                        Err(e) => e.to_string(),
                    };
                    ev.lock().unwrap().push(format!("submit {msg}"));
                });
            });
            speech.set_on_working(|| true);
            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async {
                    Err(SpeechTranscriptError::Failed(
                        "Voice stopped unexpectedly. Try again.".into(),
                    ))
                },
                Some(|_text: &str| {}),
            );

            for _ in 0..20 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for _ in 0..70 {
                speech.push_bytes(&solid_block(16_000, 0));
                settle_tasks().await;
            }
            settle_tasks().await;
            assert_eq!(
                *events.lock().unwrap(),
                vec![
                    "start".to_string(),
                    "submit Voice stopped unexpectedly. Try again.".to_string()
                ]
            );
            assert!(!speech.is_unclear());
        }
    }

    #[tokio::test]
    async fn timeout_never_retries_transient_early_error_retries_once_and_aborted_caller_rejects() {
        // 1. Aborted caller signal aborts pending and rejects immediately without running recognizer.
        {
            let speech = OsSpeech::new(16_000);
            speech.use_local_transcription_with_builtin_complete(
                |_audio, _sig| async {
                    panic!("unexpected recognizer invocation for aborted caller");
                },
                None::<fn(&str)>,
            );
            let aborted_sig = SpeechAbortSignal::aborted_now();
            let dummy_audio = WavAudio::from_samples(&[0i16; 320], 16_000);
            let pending_ctrl = SpeechAbortController::new();
            let pending = PendingTranscript::settled_with(
                pending_ctrl.clone(),
                true,
                false,
                Ok("Scroll down".into()),
            );

            let err1 = speech.transcript(&dummy_audio, &aborted_sig, None).await;
            assert!(matches!(err1, Err(SpeechTranscriptError::Aborted(_))));

            let err2 = speech
                .transcript(&dummy_audio, &aborted_sig, Some(&pending))
                .await;
            assert!(matches!(err2, Err(SpeechTranscriptError::Aborted(_))));
            assert!(pending_ctrl.is_aborted());
        }

        // 2. Early TimeoutError is reported once without retrying.
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_sub = speech.clone();
            let err_ref = errors.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let errs = err_ref.clone();
                let sig = SpeechAbortController::new().signal();
                tokio::spawn(async move {
                    if let Err(e) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                        errs.lock().unwrap().push(e.to_string());
                    }
                });
            });
            let c_ref = calls.clone();
            speech.use_local_transcription_with_builtin_complete(
                move |_audio, _sig| {
                    c_ref.fetch_add(1, Ordering::SeqCst);
                    async { Err(SpeechTranscriptError::Timeout("deadline".into())) }
                },
                None::<fn(&str)>,
            );

            for _ in 0..10 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for i in 0..13 {
                speech.push_bytes(&solid_block(16_000, 0));
                if i == 6 {
                    settle_tasks().await;
                }
            }
            settle_tasks().await;
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(*errors.lock().unwrap(), vec!["deadline".to_string()]);
        }

        // 3. Transient early failure (`last == false`) retries once at `quiet == 13` (`last == true`).
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let finals: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let speech = OsSpeech::new(16_000);
            let s_sub = speech.clone();
            let fin_ref = finals.clone();
            speech.set_on_submit(move |utt| {
                let s = s_sub.clone();
                let f = fin_ref.clone();
                let sig = SpeechAbortController::new().signal();
                tokio::spawn(async move {
                    if let Ok(t) = s.transcript(&utt.audio, &sig, utt.pending.as_ref()).await {
                        f.lock().unwrap().push(t);
                    }
                });
            });
            let c_ref = calls.clone();
            speech.use_local_transcription_with_builtin_complete(
                move |_audio, _sig| {
                    let n = c_ref.fetch_add(1, Ordering::SeqCst) + 1;
                    async move {
                        if n == 1 {
                            Err(SpeechTranscriptError::Failed("transient".into()))
                        } else {
                            Ok("Scroll down.".into())
                        }
                    }
                },
                None::<fn(&str)>,
            );

            for _ in 0..10 {
                speech.push_bytes(&solid_block(16_000, 5_000));
            }
            for i in 0..13 {
                speech.push_bytes(&solid_block(16_000, 0));
                if i == 6 {
                    settle_tasks().await;
                }
            }
            settle_tasks().await;
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert_eq!(*finals.lock().unwrap(), vec!["Scroll down.".to_string()]);
        }
    }

    #[tokio::test]
    async fn long_speech_stays_one_request_and_120s_overflow_never_cancels_first_half() {
        // 40 seconds of continuous speech with short gaps stays 1 request with no extra reads past 30s
        let starts = Arc::new(AtomicUsize::new(0));
        let reads = Arc::new(AtomicUsize::new(0));
        let durations_sec: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));

        let speech = OsSpeech::new(16_000);
        let st_cnt = starts.clone();
        speech.set_on_start(move || {
            st_cnt.fetch_add(1, Ordering::SeqCst);
        });
        let dur_ref = durations_sec.clone();
        speech.set_on_submit(move |utt| {
            dur_ref
                .lock()
                .unwrap()
                .push((utt.audio.duration_ms() + 500) / 1_000);
        });
        let rd_cnt = reads.clone();
        speech.use_local_transcription(
            move |_audio, _sig| {
                rd_cnt.fetch_add(1, Ordering::SeqCst);
                async { Ok("words".into()) }
            },
            None,
            None,
        );

        let say = |sp: &OsSpeech, seconds: usize, loud: bool| {
            let loud_blk = solid_block(16_000, 5_000);
            let quiet_blk = solid_block(16_000, 0);
            for i in 0..(seconds * 50) {
                let blk = if loud && (i % 32 < 16) {
                    &loud_blk
                } else {
                    &quiet_blk
                };
                sp.push_bytes(blk);
            }
        };

        say(&speech, 32, true);
        settle_tasks().await;
        let early_reads = reads.load(Ordering::SeqCst);
        say(&speech, 8, true);
        settle_tasks().await;
        assert!(durations_sec.lock().unwrap().is_empty());
        assert_eq!(reads.load(Ordering::SeqCst), early_reads);

        say(&speech, 2, false);
        settle_tasks().await;
        assert_eq!(*durations_sec.lock().unwrap(), vec![41]);
        assert_eq!(starts.load(Ordering::SeqCst), 1);

        // 150 seconds of continuous speech submits at 120s (`LONGEST_BLOCKS = 6000`) and enters
        // `overflow` so seconds 120..150 never cancel the submitted 120s request; after a 2s pause
        // (or after `reset()`), new words count immediately!
        let starts2 = Arc::new(AtomicUsize::new(0));
        let clips2: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        let speech2 = OsSpeech::new(16_000);
        let st2 = starts2.clone();
        speech2.set_on_start(move || {
            st2.fetch_add(1, Ordering::SeqCst);
        });
        let cl2 = clips2.clone();
        speech2.set_on_submit(move |utt| {
            cl2.lock()
                .unwrap()
                .push((utt.audio.duration_ms() + 500) / 1_000);
        });

        say(&speech2, 150, true);
        assert_eq!(*clips2.lock().unwrap(), vec![120]);
        assert_eq!(starts2.load(Ordering::SeqCst), 1);
        assert!(speech2.is_overflow());

        // Explicit Stop (`reset()`) clears overflow immediately so the next words count at once!
        speech2.reset();
        assert!(!speech2.is_overflow());
        say(&speech2, 3, true);
        say(&speech2, 2, false);
        assert_eq!(starts2.load(Ordering::SeqCst), 2);
        assert_eq!(clips2.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn late_first_half_preserves_overflow_across_interject_reset() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let resolvers: Arc<Mutex<Vec<oneshot::Sender<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let speech = OsSpeech::new(16_000);
        let s_reset = speech.clone();
        let ev_start = events.clone();
        speech.set_on_start(move || {
            ev_start.lock().unwrap().push("start".into());
            // Re-entrant reset inside `on_start`, just like every OpenSky connection on interrupt!
            s_reset.reset();
        });
        let ev_sub = events.clone();
        speech.set_on_submit(move |_utt| {
            ev_sub.lock().unwrap().push("sent".into());
        });
        speech.set_on_working(|| true);

        let res_queue = resolvers.clone();
        speech.use_local_transcription(
            move |_audio, _sig| {
                let (tx, rx) = oneshot::channel();
                res_queue.lock().unwrap().push(tx);
                async move { Ok(rx.await.unwrap_or_default()) }
            },
            None,
            None,
        );

        let loud_blk = solid_block(16_000, 5_000);
        let quiet_blk = solid_block(16_000, 0);
        for i in 0..(121 * 50) {
            speech.push_bytes(if i % 32 < 16 { &loud_blk } else { &quiet_blk });
        }
        settle_tasks().await;
        assert!(events.lock().unwrap().is_empty());
        assert!(speech.is_overflow());

        // Resolve the 120s late first half -> `arrive` runs `interject()` -> `on_start` calls `reset()`,
        // yet `overflow` MUST remain `true` so the remaining 5s of continuous speech cannot cancel it!
        let first_tx = resolvers
            .lock()
            .unwrap()
            .pop()
            .expect("late first half resolver");
        let _ = first_tx.send("words".into());
        settle_tasks().await;
        assert_eq!(
            *events.lock().unwrap(),
            vec!["start".to_string(), "sent".to_string()]
        );
        assert!(speech.is_overflow());

        for i in 0..(5 * 50) {
            speech.push_bytes(if i % 32 < 16 { &loud_blk } else { &quiet_blk });
        }
        for tx in resolvers.lock().unwrap().drain(..) {
            let _ = tx.send("words".into());
        }
        settle_tasks().await;
        assert_eq!(
            *events.lock().unwrap(),
            vec!["start".to_string(), "sent".to_string()]
        );
    }

    #[test]
    fn multilingual_spoken_stop_complete_commands_and_whisper_hallucination_filters() {
        // Multilingual exact spoken stop priority across scripts & punctuation
        for stop_cmd in [
            "Stop",
            "Stop.",
            "Stop!",
            "  stop listening? ",
            "¡Para!",
            "Detente.",
            "Arrêtez!",
            "Atura’t",
            "Atura't",
            "Toʻxta",
            "To‘xta",
            "停止。",
            "停止聆听！",
            "停止聆聽",
            "ストップ。",
            "止まって",
            "중지",
            "듣기 중지",
            "Стоп!",
            "Остановись.",
            "توقف؟",
            "रुको।",
            "ቁም።",
        ] {
            assert!(is_spoken_stop(stop_cmd), "expected spoken stop: {stop_cmd}");
        }

        // Non-stop or multi-word requests containing "stop" must NEVER false-trigger bare stop!
        for non_stop in [
            "",
            "   ",
            "Stop the music",
            "Stop scrolling down",
            "Don't stop",
            "Please stop the video",
            "বন্ধ করো", // Bengali "close it" (deliberately excluded in OpenSky phrases.json)
        ] {
            assert!(
                !is_spoken_stop(non_stop),
                "must not match bare spoken stop: {non_stop}"
            );
        }

        // Complete standalone commands vs open-ended prefixes needing pause-for-thought
        for complete_cmd in [
            "Scroll down",
            "a little more",
            "Open Chrome",
            "Hey Opensky, please open my pictures folder.",
            "New tab",
            "go back",
            "Take a screenshot",
            "Press the left arrow key",
            "Show numbers",
            "向下滚动。",
            "打开 Chrome。",
            "Desplázate hacia abajo.",
        ] {
            assert!(
                is_complete_command(complete_cmd),
                "expected complete command: {complete_cmd}"
            );
        }

        for incomplete_cmd in [
            "Click",
            "Double click",
            "Click 3",
            "Type hello",
            "Label the",
            "Press a",
            "Press enter",
            "Press delete",
            "Press next",
            "Record 10",
            "Open the sample document",
            "Scroll down to the map",
            "What does this",
            "Stop",
            "Stop the music",
            "",
        ] {
            assert!(
                !is_complete_command(incomplete_cmd),
                "expected pause-for-thought wait: {incomplete_cmd}"
            );
        }

        // Whisper hallucination & echoed-prompt sanitizer
        let hint = Some("Chrome, Gmail, tab, window.");
        assert_eq!(filter_whisper_hallucination("[BLANK_AUDIO]", hint), "");
        assert_eq!(filter_whisper_hallucination("(coughing)", hint), "");
        assert_eq!(filter_whisper_hallucination("♪ upbeat music ♪", hint), "");
        assert_eq!(filter_whisper_hallucination("Thank you.", hint), "");
        assert_eq!(
            filter_whisper_hallucination("Thanks for watching!", hint),
            ""
        );
        assert_eq!(
            filter_whisper_hallucination("Chrome, Gmail, tab, window.", hint),
            ""
        );
        assert_eq!(
            filter_whisper_hallucination("  Scroll\n  down. ", hint),
            "Scroll down"
        );
        assert_eq!(
            filter_whisper_hallucination("press primary+.", hint),
            "press primary+."
        );
    }
}
