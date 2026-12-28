//! Pure-Rust clean-room port of Freefall's audio/VAD edge cases, silence/onset
//! detection, early-transcription tail guards, voiced-span boundaries, PCM16
//! resampling, and microphone stall watchdog.
//!
//! Sources ported:
//! - `freefall/src/freefall/audio/vad.py` (`EnergyVAD`, `VADEvent`, `rms_dbfs`)
//! - `freefall/src/freefall/audio/early.py` (`EarlyTranscriber` window/tail guard)
//! - `freefall/src/freefall/audio/utterance.py` (`heard_speech`, `SILENCE_DBFS`)
//! - `freefall/src/freefall/audio/sources.py` (`resample`)
//! - `freefall/src/freefall/bench_live.py` (`voiced_span`)
//! - `freefall/app/Sources/FreefallClient/Audio.swift` (`MicrophoneAudioWatch`)
//! - Edge-case tests from `test_vad_empty_frame.py`, `test_vad_noise_escape.py`,
//!   `test_bench_voiced_boundaries.py`, `test_audio_resample.py`,
//!   `test_audio_cli.py`, `test_early_stt.py`, `test_early_tail.py`,
//!   `test_voice_snapshots.py`, `test_voice_e2e.py`, and
//!   `ListeningAudioWatchTests.swift`.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;

/// dBFS floor returned for empty or zero-energy PCM16 buffers.
pub const MIN_DBFS: f64 = -120.0;

/// Digital or near-silence threshold for push-to-talk `heard_speech` checks (dBFS).
pub const SILENCE_DBFS: f64 = -55.0;

/// Window duration in seconds used by [`heard_speech`].
pub const SILENCE_WINDOW_S: f64 = 0.03;

/// Window duration in milliseconds used by [`EarlyWindowGuard`].
pub const EARLY_WINDOW_MS: u32 = 30;

/// Default margin above the adaptive noise floor required for speech (dB).
pub const DEFAULT_MARGIN_DB: f64 = 12.0;

/// Default absolute floor for energy-based speech detection (dBFS).
pub const DEFAULT_MIN_DB: f64 = -45.0;

/// Default contiguous speech required to open an utterance (ms).
pub const DEFAULT_START_MS: u32 = 90;

/// Default silence hangover required to close an utterance (ms).
pub const DEFAULT_HANGOVER_MS: u32 = 500;

/// Default steady-noise duration that force-closes an utterance (ms; `0` disables).
pub const DEFAULT_NOISE_ESCAPE_MS: u32 = 750;

/// Default minimum drop below peak speech loudness for noise escape (dB).
pub const DEFAULT_NOISE_ESCAPE_DB: f64 = 10.0;

/// Default maximum level spread within a steady-noise run (dB).
pub const DEFAULT_NOISE_STEADY_DB: f64 = 6.0;

/// Default maximum utterance duration before force-close (seconds).
pub const DEFAULT_MAX_UTTERANCE_S: f64 = 20.0;

/// Default initial adaptive room noise floor estimate (dBFS).
pub const DEFAULT_NOISE_DB: f64 = -60.0;

/// Default number of pre-roll chunks retained before speech onset.
pub const PREROLL_CHUNKS: usize = 10;

/// Default quiet pause before starting an early transcription (ms).
pub const DEFAULT_EARLY_PAUSE_MS: u32 = 250;

/// Default post-pause margin above noise floor treated as continuing sound (dB).
pub const DEFAULT_EARLY_AFTER_MARGIN_DB: f64 = 6.0;

/// Default absolute floor above which post-pause audio invalidates an early run (dBFS).
pub const DEFAULT_EARLY_AFTER_MIN_DB: f64 = SILENCE_DBFS + 3.0;

/// Default 20 ms RMS threshold for [`voiced_span`] (dBFS).
pub const DEFAULT_VOICED_SPAN_THRESHOLD_DB: f64 = -40.0;

/// Default microphone stall timeout for [`MicAudioWatch`] (seconds).
pub const DEFAULT_MIC_WATCH_TIMEOUT_S: f64 = 2.0;

/// Errors returned by PCM16 resampling, voiced-span measurement, and mode parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioEdgeError {
    /// Sample rate must be strictly positive.
    InvalidSampleRate,
    /// PCM16 byte slice has an odd length (incomplete final sample).
    IncompletePcm16 { len: usize },
    /// Unrecognized `stt_early` mode string.
    InvalidEarlyMode(String),
}

impl fmt::Display for AudioEdgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate => f.write_str("sample rate must be positive"),
            Self::IncompletePcm16 { len } => {
                write!(
                    f,
                    "PCM16 audio must contain whole samples (got {len} bytes)"
                )
            }
            Self::InvalidEarlyMode(raw) => {
                write!(f, "stt_early must be auto, on or off (got {raw:?})")
            }
        }
    }
}

impl Error for AudioEdgeError {}

/// Computes the RMS level in dBFS of little-endian signed 16-bit PCM bytes.
///
/// Mirrors Freefall's `vad.rms_dbfs`: any trailing odd byte is ignored, empty
/// or all-zero buffers return [`MIN_DBFS`] (`-120.0`), and full-scale signals
/// approach `0.0 dBFS`.
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let pair_count = pcm.len() / 2;
    if pair_count == 0 {
        return MIN_DBFS;
    }
    let mut acc = 0.0f64;
    for chunk in pcm[..pair_count * 2].as_chunks::<2>().0 {
        let sample = f64::from(i16::from_le_bytes(*chunk));
        acc += sample * sample;
    }
    let mean = acc / (pair_count as f64);
    if mean <= 0.0 {
        return MIN_DBFS;
    }
    20.0 * (mean.sqrt() / 32_768.0).log10()
}

/// Computes the RMS level in dBFS of signed 16-bit PCM samples.
///
/// Empty or all-zero slices return [`MIN_DBFS`] (`-120.0`).
pub fn rms_dbfs_i16(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return MIN_DBFS;
    }
    let mut acc = 0.0f64;
    for &s in samples {
        let x = f64::from(s);
        acc += x * x;
    }
    let mean = acc / (samples.len() as f64);
    if mean <= 0.0 {
        return MIN_DBFS;
    }
    20.0 * (mean.sqrt() / 32_768.0).log10()
}

/// Returns `true` if any 30 ms window in `pcm` exceeds [`SILENCE_DBFS`].
///
/// Mirrors Freefall's `utterance.heard_speech`: digital silence and empty
/// buffers return `false`, while loud transients (coughs, words) return `true`.
pub fn heard_speech(pcm: &[u8], rate: u32) -> bool {
    if pcm.is_empty() || rate == 0 {
        return false;
    }
    let window_samples = ((f64::from(rate) * SILENCE_WINDOW_S) as usize).max(1);
    let step = window_samples.saturating_mul(2);
    pcm.chunks(step).any(|chunk| rms_dbfs(chunk) > SILENCE_DBFS)
}

/// Returns `(first_voiced_s, last_voiced_s)` using 20 ms RMS frames.
///
/// Mirrors Freefall's `bench_live.voiced_span`, including short final frames
/// and sub-window inputs (`(1000, 21)`, `(20, 1)`). If no frame exceeds
/// `threshold_db`, returns `(0.0, total_samples / rate)`.
pub fn voiced_span(pcm: &[u8], rate: u32, threshold_db: f64) -> Result<(f64, f64), AudioEdgeError> {
    if rate == 0 {
        return Err(AudioEdgeError::InvalidSampleRate);
    }
    if !pcm.len().is_multiple_of(2) {
        return Err(AudioEdgeError::IncompletePcm16 { len: pcm.len() });
    }
    let total_samples = pcm.len() / 2;
    let rate_f = f64::from(rate);
    if total_samples == 0 {
        return Ok((0.0, 0.0));
    }

    let step = (rate as usize / 50).max(1);
    let mut first: Option<usize> = None;
    let mut end: usize = 0;
    for (frame_idx, seg) in pcm.as_chunks::<2>().0.chunks(step).enumerate() {
        let mut acc = 0.0f64;
        for pair in seg {
            let x = f64::from(i16::from_le_bytes(*pair));
            acc += x * x;
        }
        let rms = (acc / (seg.len() as f64)).sqrt() / 32_768.0;
        if rms > 0.0 && 20.0 * rms.log10() > threshold_db {
            let start_sample = frame_idx * step;
            if first.is_none() {
                first = Some(start_sample);
            }
            end = start_sample + seg.len();
        }
    }

    match first {
        None => Ok((0.0, (total_samples as f64) / rate_f)),
        Some(start_sample) => Ok(((start_sample as f64) / rate_f, (end as f64) / rate_f)),
    }
}

/// Linear mono PCM16 resampler preserving Freefall's exact integer-step and
/// 3:2 (`24 kHz -> 16 kHz`) half-sample rounding behavior.
///
/// Rejects zero sample rates and odd-length PCM16 buffers.
pub fn resample_pcm16(pcm: &[u8], src: u32, dst: u32) -> Result<Vec<u8>, AudioEdgeError> {
    if src == 0 || dst == 0 {
        return Err(AudioEdgeError::InvalidSampleRate);
    }
    if src == dst {
        return Ok(pcm.to_vec());
    }
    if !pcm.len().is_multiple_of(2) {
        return Err(AudioEdgeError::IncompletePcm16 { len: pcm.len() });
    }

    let sample_count = pcm.len() / 2;
    let pairs = pcm.as_chunks::<2>().0;
    let out_len = ((sample_count as u128) * (dst as u128) / (src as u128)) as usize;
    let mut bytes = Vec::with_capacity(out_len * 2);

    if src > dst && src.is_multiple_of(dst) {
        let step = (src / dst) as usize;
        for idx in 0..out_len {
            bytes.extend_from_slice(&pairs[idx * step]);
        }
    } else if 2 * (src as u64) == 3 * (dst as u64) {
        // Exact 3:2 downsample (e.g. 24 kHz -> 16 kHz): each triple yields its
        // first sample and the midpoint of the other two, truncated toward zero.
        let mut i = 0usize;
        let mut j = 0usize;
        while i < out_len && j + 1 < sample_count {
            bytes.extend_from_slice(&pairs[j]);
            if i + 1 < out_len && j + 2 < sample_count {
                let s1 = i32::from(i16::from_le_bytes(pairs[j + 1]));
                let s2 = i32::from(i16::from_le_bytes(pairs[j + 2]));
                let mid = ((s1 + s2) / 2) as i16;
                bytes.extend_from_slice(&mid.to_le_bytes());
            }
            i += 2;
            j += 3;
        }
        bytes.resize(out_len * 2, 0);
    } else {
        let src_f = f64::from(src);
        let dst_f = f64::from(dst);
        for i in 0..out_len {
            let pos = (i as f64) * src_f / dst_f;
            let j = pos as usize;
            let frac = pos - (j as f64);
            let a = pairs.get(j).copied().map_or(0, i16::from_le_bytes);
            let b = pairs.get(j + 1).copied().map_or(a, i16::from_le_bytes);
            let interp = f64::from(a) + (f64::from(b) - f64::from(a)) * frac;
            let s = interp.clamp(-32_768.0, 32_767.0) as i16;
            bytes.extend_from_slice(&s.to_le_bytes());
        }
    }

    Ok(bytes)
}

/// Kind of event emitted by [`EnergyVad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEventKind {
    Start,
    Speech,
    End,
}

/// Event emitted by [`EnergyVad::feed`] / [`EnergyVad::flush`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadEvent {
    pub kind: VadEventKind,
    /// Whole utterance so far (`Speech`) or final utterance (`End`); empty for `Start`.
    pub pcm: Vec<u8>,
    /// Seconds elapsed since stream start.
    pub t: f64,
}

/// Configuration for [`EnergyVad`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyVadConfig {
    pub rate: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub start_ms: u32,
    pub hangover_ms: u32,
    pub noise_escape_ms: u32,
    pub noise_escape_db: f64,
    pub noise_steady_db: f64,
    pub max_utterance_s: f64,
    pub initial_noise_db: f64,
    pub preroll_chunks: usize,
}

impl Default for EnergyVadConfig {
    fn default() -> Self {
        Self {
            rate: 16_000,
            margin_db: DEFAULT_MARGIN_DB,
            min_db: DEFAULT_MIN_DB,
            start_ms: DEFAULT_START_MS,
            hangover_ms: DEFAULT_HANGOVER_MS,
            noise_escape_ms: DEFAULT_NOISE_ESCAPE_MS,
            noise_escape_db: DEFAULT_NOISE_ESCAPE_DB,
            noise_steady_db: DEFAULT_NOISE_STEADY_DB,
            max_utterance_s: DEFAULT_MAX_UTTERANCE_S,
            initial_noise_db: DEFAULT_NOISE_DB,
            preroll_chunks: PREROLL_CHUNKS,
        }
    }
}

/// Pure-Rust port of Freefall's `audio/vad.py::EnergyVAD`.
///
/// Counts PCM16 samples directly so fractional milliseconds survive across
/// arbitrarily sized chunks without rounding drift.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    cfg: EnergyVadConfig,
    noise_db: f64,
    voiced_samples: u64,
    silent_samples: u64,
    steady_samples: u64,
    steady_lo: f64,
    steady_hi: f64,
    peak_db: f64,
    active: bool,
    buf: Vec<u8>,
    pre: VecDeque<Vec<u8>>,
    total_samples: u64,
}

impl EnergyVad {
    /// Creates an [`EnergyVad`] with default Freefall parameters at `rate` Hz.
    pub fn new(rate: u32) -> Self {
        Self::from_config(EnergyVadConfig {
            rate: rate.max(1),
            ..Default::default()
        })
    }

    /// Creates an [`EnergyVad`] from an explicit [`EnergyVadConfig`].
    pub fn from_config(mut cfg: EnergyVadConfig) -> Self {
        cfg.rate = cfg.rate.max(1);
        let noise_db = cfg.initial_noise_db;
        let cap = cfg.preroll_chunks.max(1);
        Self {
            cfg,
            noise_db,
            voiced_samples: 0,
            silent_samples: 0,
            steady_samples: 0,
            steady_lo: 0.0,
            steady_hi: 0.0,
            peak_db: MIN_DBFS,
            active: false,
            buf: Vec::new(),
            pre: VecDeque::with_capacity(cap),
            total_samples: 0,
        }
    }

    /// Current adaptive noise floor estimate in dBFS.
    pub fn noise_db(&self) -> f64 {
        self.noise_db
    }

    /// Whether an utterance is currently open.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Total whole PCM16 samples observed since creation.
    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Current stream timestamp in seconds.
    pub fn current_time_s(&self) -> f64 {
        (self.total_samples as f64) / f64::from(self.cfg.rate)
    }

    /// Returns the open utterance bytes (including pre-roll), or `&[]` between utterances.
    pub fn utterance(&self) -> &[u8] {
        if self.active { &self.buf } else { &[] }
    }

    /// Feeds one PCM16LE chunk and emits `Start`, `Speech`, and `End` events.
    pub fn feed(&mut self, pcm: &[u8]) -> Vec<VadEvent> {
        self.feed_with_options(pcm, true)
    }

    /// Feeds one PCM16LE chunk. Callers can pass `emit_speech = false` to skip
    /// cloning the growing utterance buffer between partial transcriptions.
    pub fn feed_with_options(&mut self, pcm: &[u8], emit_speech: bool) -> Vec<VadEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let samples = (pcm.len() / 2) as u64;
        self.total_samples = self.total_samples.saturating_add(samples);
        let db = rms_dbfs(pcm);
        let threshold = self.cfg.min_db.max(self.noise_db + self.cfg.margin_db);
        let voiced = db > threshold;

        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        let mut out = Vec::new();
        if !self.active {
            self.push_preroll(pcm);
            if voiced {
                self.voiced_samples = self.voiced_samples.saturating_add(samples);
                self.peak_db = self.peak_db.max(db);
            } else {
                self.voiced_samples = 0;
                self.peak_db = MIN_DBFS;
            }
            if Self::meets_ms(self.voiced_samples, self.cfg.start_ms, self.cfg.rate) {
                self.active = true;
                self.silent_samples = 0;
                self.steady_samples = 0;
                self.buf.clear();
                let total_pre: usize = self.pre.iter().map(Vec::len).sum();
                self.buf.reserve(total_pre);
                for chunk in &self.pre {
                    self.buf.extend_from_slice(chunk);
                }
                out.push(VadEvent {
                    kind: VadEventKind::Start,
                    pcm: Vec::new(),
                    t: self.current_time_s(),
                });
            }
            return out;
        }

        self.buf.extend_from_slice(pcm);
        if voiced {
            self.peak_db = self.peak_db.max(db);
            self.silent_samples = 0;
        } else {
            self.silent_samples = self.silent_samples.saturating_add(samples);
        }
        self.update_steady(db, voiced, samples);

        if emit_speech {
            out.push(VadEvent {
                kind: VadEventKind::Speech,
                pcm: self.buf.clone(),
                t: self.current_time_s(),
            });
        }

        let escaped = self.cfg.noise_escape_ms > 0
            && Self::meets_ms(self.steady_samples, self.cfg.noise_escape_ms, self.cfg.rate);
        if escaped {
            // Steady sound below speech becomes the new room floor.
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        let hangover_hit = Self::meets_ms(self.silent_samples, self.cfg.hangover_ms, self.cfg.rate);
        let max_len_hit =
            ((self.buf.len() / 2) as f64) / f64::from(self.cfg.rate) >= self.cfg.max_utterance_s;

        if hangover_hit || escaped || max_len_hit {
            let final_pcm = std::mem::take(&mut self.buf);
            out.push(VadEvent {
                kind: VadEventKind::End,
                pcm: final_pcm,
                t: self.current_time_s(),
            });
            self.active = false;
            self.voiced_samples = 0;
            self.peak_db = MIN_DBFS;
            self.pre.clear();
        }

        out
    }

    /// Closes an active utterance with an `End` event stamped at the current stream time.
    pub fn flush(&mut self) -> Vec<VadEvent> {
        if self.active && !self.buf.is_empty() {
            self.active = false;
            let pcm = std::mem::take(&mut self.buf);
            return vec![VadEvent {
                kind: VadEventKind::End,
                pcm,
                t: self.current_time_s(),
            }];
        }
        Vec::new()
    }

    fn push_preroll(&mut self, pcm: &[u8]) {
        if self.cfg.preroll_chunks == 0 {
            return;
        }
        let mut recycled = None;
        while self.pre.len() >= self.cfg.preroll_chunks {
            recycled = self.pre.pop_front();
        }
        let buf = match recycled {
            Some(mut b) => {
                b.clear();
                b.extend_from_slice(pcm);
                b
            }
            None => pcm.to_vec(),
        };
        self.pre.push_back(buf);
    }

    fn update_steady(&mut self, db: f64, voiced: bool, samples: u64) {
        // Silence neither extends nor breaks the steady-noise run; hangover handles silence.
        if !voiced {
            return;
        }
        if db > self.peak_db - self.cfg.noise_escape_db {
            self.steady_samples = 0;
            return;
        }
        let lo = self.steady_lo.min(db);
        let hi = self.steady_hi.max(db);
        if self.steady_samples > 0 && hi - lo <= self.cfg.noise_steady_db {
            self.steady_lo = lo;
            self.steady_hi = hi;
            self.steady_samples = self.steady_samples.saturating_add(samples);
        } else {
            self.steady_lo = db;
            self.steady_hi = db;
            self.steady_samples = samples;
        }
    }

    #[inline]
    fn meets_ms(samples: u64, ms: u32, rate: u32) -> bool {
        (samples as u128) * 1_000 >= (ms as u128) * (rate as u128)
    }
}

/// Early-transcription policy matching Freefall's `stt_early` config setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyMode {
    Auto,
    On,
    Off,
}

/// Parses and normalizes an `stt_early` setting string.
pub fn parse_early_mode(value: &str) -> Result<EarlyMode, AudioEdgeError> {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        Ok(EarlyMode::Auto)
    } else if trimmed.eq_ignore_ascii_case("on") {
        Ok(EarlyMode::On)
    } else if trimmed.eq_ignore_ascii_case("off") {
        Ok(EarlyMode::Off)
    } else {
        Err(AudioEdgeError::InvalidEarlyMode(value.to_owned()))
    }
}

/// Returns whether early transcription should run for the given mode and STT locality.
pub fn early_enabled(mode: EarlyMode, voice_stays_local: bool) -> bool {
    match mode {
        EarlyMode::Off => false,
        EarlyMode::On => true,
        EarlyMode::Auto => voice_stays_local,
    }
}

/// Classification of a 30 ms window inside [`EarlyWindowGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyLevel {
    Voice,
    Sound,
    Quiet,
}

/// Counters tracking early-transcription attempts, reuses, and discards.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EarlyStats {
    pub started: usize,
    pub used: usize,
    pub discarded: usize,
}

/// Action reported by [`EarlyWindowGuard::feed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EarlyWindowAction {
    None,
    /// Quiet pause reached: caller should start early STT on `pcm`.
    StartSnapshot {
        pcm: Vec<u8>,
    },
    /// Continuing voice or soft post-pause sound invalidated the pending early run.
    DiscardPending,
}

/// Configuration for [`EarlyWindowGuard`].
#[derive(Debug, Clone, PartialEq)]
pub struct EarlyGuardConfig {
    pub rate: u32,
    pub pause_ms: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub after_margin_db: f64,
    pub after_min_db: f64,
    pub initial_noise_db: f64,
}

impl Default for EarlyGuardConfig {
    fn default() -> Self {
        Self {
            rate: 24_000,
            pause_ms: DEFAULT_EARLY_PAUSE_MS,
            margin_db: DEFAULT_MARGIN_DB,
            min_db: DEFAULT_MIN_DB,
            after_margin_db: DEFAULT_EARLY_AFTER_MARGIN_DB,
            after_min_db: DEFAULT_EARLY_AFTER_MIN_DB,
            initial_noise_db: DEFAULT_NOISE_DB,
        }
    }
}

/// Pure-Rust state machine mirroring Freefall's `audio/early.py::EarlyTranscriber`.
///
/// Tracks whole 30 ms windows during capture, carries incomplete trailing bytes
/// in `rest`, caps `noise_db` after a snapshot so gradually rising words cannot
/// disguise themselves as pauses, and validates the leftover partial window on
/// [`EarlyWindowGuard::finish`].
#[derive(Debug, Clone)]
pub struct EarlyWindowGuard {
    cfg: EarlyGuardConfig,
    pub stats: EarlyStats,
    noise_db: f64,
    heard: bool,
    silent_samples: u64,
    snap_noise_db: Option<f64>,
    valid: bool,
    task_running: bool,
    rest: Vec<u8>,
}

impl EarlyWindowGuard {
    /// Creates an [`EarlyWindowGuard`] at `rate` Hz with Freefall defaults.
    pub fn new(rate: u32) -> Self {
        Self::from_config(EarlyGuardConfig {
            rate: rate.max(1),
            ..Default::default()
        })
    }

    /// Creates an [`EarlyWindowGuard`] from an explicit [`EarlyGuardConfig`].
    pub fn from_config(mut cfg: EarlyGuardConfig) -> Self {
        cfg.rate = cfg.rate.max(1);
        let noise_db = cfg.initial_noise_db;
        Self {
            cfg,
            stats: EarlyStats::default(),
            noise_db,
            heard: false,
            silent_samples: 0,
            snap_noise_db: None,
            valid: false,
            task_running: false,
            rest: Vec::new(),
        }
    }

    /// Current room noise floor estimate in dBFS.
    pub fn noise_db(&self) -> f64 {
        self.noise_db
    }

    /// Whether a snapshot is currently valid (only quiet audio seen since start).
    pub fn has_valid_snapshot(&self) -> bool {
        self.valid
    }

    /// Unexamined trailing bytes shorter than one 30 ms window.
    pub fn residual(&self) -> &[u8] {
        &self.rest
    }

    /// Marks the currently running background early STT task as finished.
    pub fn mark_task_done(&mut self) {
        self.task_running = false;
    }

    /// Processes a new audio chunk against the recording accumulated so far.
    ///
    /// Pass `has_event_loop = false` to mirror Freefall's sync no-loop guard
    /// (no early snapshot is started).
    pub fn feed(
        &mut self,
        chunk: &[u8],
        audio_so_far: &[u8],
        has_event_loop: bool,
    ) -> EarlyWindowAction {
        let step = self.window_bytes();
        let mut discarded_now = false;
        if self.rest.is_empty() {
            let whole = chunk.len() - (chunk.len() % step);
            for window in chunk[..whole].chunks_exact(step) {
                if self.process_window(window, step) {
                    discarded_now = true;
                }
            }
            if whole < chunk.len() {
                self.rest.extend_from_slice(&chunk[whole..]);
            }
        } else {
            let mut data = std::mem::take(&mut self.rest);
            data.extend_from_slice(chunk);
            let whole = data.len() - (data.len() % step);
            for window in data[..whole].chunks_exact(step) {
                if self.process_window(window, step) {
                    discarded_now = true;
                }
            }
            if whole == data.len() {
                data.clear();
            } else {
                data.drain(..whole);
            }
            self.rest = data;
        }

        let pause_met = (self.silent_samples as u128) * 1_000
            >= (self.cfg.pause_ms as u128) * (self.cfg.rate as u128);
        if self.heard && pause_met && !self.valid && !self.task_running && has_event_loop {
            self.snap_noise_db = Some(self.noise_db);
            self.valid = true;
            self.task_running = true;
            self.stats.started += 1;
            // Bytes already inside the snapshot's own partial window are covered
            // by the snapshot and must not be re-judged as new speech later.
            self.rest.clear();
            return EarlyWindowAction::StartSnapshot {
                pcm: audio_so_far.to_vec(),
            };
        }

        if discarded_now {
            EarlyWindowAction::DiscardPending
        } else {
            EarlyWindowAction::None
        }
    }

    /// Evaluates whether `early_transcript` covers the entire recording.
    ///
    /// Returns `None` when no snapshot exists, when speech resumed after the
    /// snapshot, when the trailing incomplete window carries non-quiet audio,
    /// or when the transcript is `None`/blank.
    pub fn finish(&mut self, early_transcript: Option<&str>) -> Option<String> {
        let had_task = self.stats.started > 0 && self.snap_noise_db.is_some();
        let valid = self.valid;
        self.valid = false;
        self.task_running = false;
        self.snap_noise_db = None;

        if !had_task || !valid {
            return None;
        }
        if !self.rest.is_empty() {
            let tail = std::mem::take(&mut self.rest);
            let level = self.classify_window(&tail);
            self.rest = tail;
            if level != EarlyLevel::Quiet {
                self.stats.discarded += 1;
                return None;
            }
        }
        let text = early_transcript?;
        if text.trim().is_empty() {
            return None;
        }
        self.stats.used += 1;
        Some(text.to_owned())
    }

    /// Discards any pending snapshot state (for example after Esc/cancel).
    pub fn cancel(&mut self) {
        self.valid = false;
        self.task_running = false;
        self.snap_noise_db = None;
    }

    fn window_bytes(&self) -> usize {
        let samples = ((self.cfg.rate as u64) * u64::from(EARLY_WINDOW_MS) / 1_000) as usize;
        (samples * 2).max(2)
    }

    fn process_window(&mut self, window: &[u8], step: usize) -> bool {
        let level = self.classify_window(window);
        if level == EarlyLevel::Quiet || (level == EarlyLevel::Sound && !self.heard) {
            self.silent_samples = self.silent_samples.saturating_add((step / 2) as u64);
            return false;
        }
        if level == EarlyLevel::Voice {
            self.heard = true;
        }
        self.silent_samples = 0;
        if self.valid {
            self.valid = false;
            self.stats.discarded += 1;
            return true;
        }
        false
    }

    fn classify_window(&mut self, window: &[u8]) -> EarlyLevel {
        let db = rms_dbfs(window);
        if db > self.cfg.min_db.max(self.noise_db + self.cfg.margin_db) {
            return EarlyLevel::Voice;
        }
        let sound = db
            > self
                .cfg
                .after_min_db
                .max(self.noise_db + self.cfg.after_margin_db);
        if !self.heard || !sound {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
            if let Some(cap) = self.snap_noise_db {
                // Keep the cap even after a discard so a word rising slowly
                // cannot lift the floor into another false pause.
                self.noise_db = self.noise_db.min(cap);
            }
        }
        if sound {
            EarlyLevel::Sound
        } else {
            EarlyLevel::Quiet
        }
    }
}

/// Pure-Rust port of Freefall's `MicrophoneAudioWatch` (`Audio.swift`).
///
/// Tracks capture stall timeouts and emits one warning per stall, recovering
/// on the first PCM callback (including silent PCM) while ignoring late
/// callbacks from stopped or superseded capture runs.
#[derive(Debug, Clone, PartialEq)]
pub struct MicAudioWatch {
    timeout_s: f64,
    started_at: Option<f64>,
    last_pcm: Option<f64>,
    warned: bool,
    run_id: u64,
}

impl Default for MicAudioWatch {
    fn default() -> Self {
        Self::new(DEFAULT_MIC_WATCH_TIMEOUT_S)
    }
}

impl MicAudioWatch {
    /// Creates a watchdog with the specified stall timeout in seconds.
    pub fn new(timeout_s: f64) -> Self {
        Self {
            timeout_s: timeout_s.max(0.0),
            started_at: None,
            last_pcm: None,
            warned: false,
            run_id: 0,
        }
    }

    /// Configured stall timeout in seconds.
    pub fn timeout_s(&self) -> f64 {
        self.timeout_s
    }

    /// Whether capture watching is currently active.
    pub fn is_active(&self) -> bool {
        self.started_at.is_some()
    }

    /// Starts watching a new capture run and returns its monotonic run ID.
    pub fn start(&mut self, now_s: f64) -> u64 {
        self.run_id = self.run_id.wrapping_add(1);
        self.started_at = Some(now_s);
        self.last_pcm = None;
        self.warned = false;
        self.run_id
    }

    /// Stops watching and resets stall state.
    pub fn stop(&mut self) {
        self.started_at = None;
        self.last_pcm = None;
        self.warned = false;
    }

    /// Records a PCM callback on the active run. Returns `true` once when this
    /// clears a stall that had already triggered a warning.
    pub fn pcm(&mut self, now_s: f64) -> bool {
        if self.started_at.is_none() {
            return false;
        }
        self.last_pcm = Some(now_s);
        let recovered = self.warned;
        self.warned = false;
        recovered
    }

    /// Records a PCM callback tagged with `run_id`, ignoring stale callbacks
    /// from earlier capture sessions.
    pub fn pcm_for_run(&mut self, run_id: u64, now_s: f64) -> bool {
        if run_id != self.run_id {
            return false;
        }
        self.pcm(now_s)
    }

    /// Elapsed seconds of the current warned stall, or `None` when not warned.
    pub fn stalled_for(&self, now_s: f64) -> Option<f64> {
        if !self.warned {
            return None;
        }
        let start = self.started_at?;
        Some(now_s - self.last_pcm.unwrap_or(start))
    }

    /// Returns `true` once per stall when no PCM arrived for `timeout_s`.
    pub fn check(&mut self, now_s: f64) -> bool {
        let Some(start) = self.started_at else {
            return false;
        };
        if self.warned {
            return false;
        }
        if now_s - self.last_pcm.unwrap_or(start) >= self.timeout_s {
            self.warned = true;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const RATE_16K: u32 = 16_000;
    const RATE_24K: u32 = 24_000;

    fn silence(rate: u32, seconds: f64) -> Vec<u8> {
        vec![0u8; (f64::from(rate) * seconds) as usize * 2]
    }

    fn tone_amp(rate: u32, seconds: f64, amp: f64, freq_hz: f64) -> Vec<u8> {
        let n = (f64::from(rate) * seconds) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (amp * (2.0 * PI * freq_hz * (i as f64) / f64::from(rate)).sin()) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn tone_dbfs(rate: u32, seconds: f64, dbfs: f64, freq_hz: f64) -> Vec<u8> {
        let amp = 32_768.0 * 10.0f64.powf(dbfs / 20.0) * 2.0f64.sqrt();
        tone_amp(rate, seconds, amp, freq_hz)
    }

    fn square_voiced(rate: u32, ms: u32) -> Vec<u8> {
        let pairs = (rate as usize) * (ms as usize) / 1_000 / 2;
        let mut out = Vec::with_capacity(pairs * 4);
        for _ in 0..pairs {
            out.extend_from_slice(&[0x00, 0x10, 0x00, 0xF0]);
        }
        out
    }

    fn quiet_ms(rate: u32, ms: u32) -> Vec<u8> {
        vec![0u8; (rate as usize) * (ms as usize) / 1_000 * 2]
    }

    fn syllables(rate: u32, seconds: f64, amp: f64, freq_hz: f64) -> Vec<u8> {
        let n = (f64::from(rate) * seconds) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = (i as f64) / f64::from(rate);
            let env = 0.15 + 0.85 * (PI * 4.0 * t).sin().abs();
            let v = (amp * env * (2.0 * PI * freq_hz * t).sin()) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deterministic Gaussian generator (xorshift64 + Box-Muller) for offline noise tests.
    struct DetRng {
        state: u64,
        spare: Option<f64>,
    }

    impl DetRng {
        fn new(seed: u64) -> Self {
            Self {
                state: seed.max(1) ^ 0x9E37_79B9_7F4A_7C15,
                spare: None,
            }
        }

        fn next_u01(&mut self) -> f64 {
            let mut x = self.state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.state = x;
            ((x >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
        }

        fn next_gauss(&mut self) -> f64 {
            if let Some(s) = self.spare.take() {
                return s;
            }
            let u1 = self.next_u01();
            let u2 = self.next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * PI * u2;
            self.spare = Some(r * theta.sin());
            r * theta.cos()
        }
    }

    fn lowpassed_fan(rate: u32, seconds: f64, level: f64, seed: u64) -> Vec<u8> {
        let mut rng = DetRng::new(seed);
        let n = (f64::from(rate) * seconds) as usize;
        let mut lp = 0.0f64;
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            lp = 0.9 * lp + 0.1 * rng.next_gauss();
            let s = (lp * level * 4.4).clamp(-32_768.0, 32_767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn boundaries(pcm: &[u8], vad: &mut EnergyVad, chunk_ms: usize) -> Vec<(VadEventKind, f64)> {
        let step = (vad.cfg.rate as usize) * chunk_ms / 1_000 * 2;
        let mut out = Vec::new();
        for chunk in pcm.chunks(step) {
            for ev in vad.feed(chunk) {
                if ev.kind != VadEventKind::Speech {
                    out.push((ev.kind, (ev.t * 1_000.0).round() / 1_000.0));
                }
            }
        }
        out
    }

    fn feed_all_early(guard: &mut EarlyWindowGuard, rate: u32, chunks: &[Vec<u8>]) -> Vec<u8> {
        let piece_len = (rate as usize) * 2 / 50; // 20 ms chunks
        let mut audio = Vec::new();
        for c in chunks {
            for piece in c.chunks(piece_len) {
                audio.extend_from_slice(piece);
                let _ = guard.feed(piece, &audio, true);
            }
        }
        audio
    }

    // ---- test_vad_empty_frame.py ----

    #[test]
    fn empty_frame_does_not_reset_speech_onset_or_repeat_partial() {
        let mut vad = EnergyVad::from_config(EnergyVadConfig {
            rate: 1_000,
            start_ms: 20,
            ..Default::default()
        });
        let pcm: Vec<u8> = [0x00u8, 0x20].repeat(10);

        assert!(vad.feed(&pcm).is_empty());
        assert!(vad.feed(&[]).is_empty());
        let start = vad.feed(&pcm);
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].kind, VadEventKind::Start);
        assert!((start[0].t - 0.02).abs() < 1e-12);
        assert!(vad.feed(&[]).is_empty());

        let end = vad.flush();
        assert_eq!(end.len(), 1);
        assert_eq!(end[0].kind, VadEventKind::End);
        let mut expected = pcm.clone();
        expected.extend_from_slice(&pcm);
        assert_eq!(end[0].pcm, expected);
    }

    // ---- test_audio_cli.py ----

    #[test]
    fn vad_finds_one_utterance() {
        let mut vad = EnergyVad::new(RATE_16K);
        let mut pcm = silence(RATE_16K, 0.5);
        pcm.extend_from_slice(&tone_amp(RATE_16K, 1.0, 8_000.0, 220.0));
        pcm.extend_from_slice(&silence(RATE_16K, 1.0));

        let step = (RATE_16K as usize) * 30 / 1_000 * 2;
        let mut events = Vec::new();
        for chunk in pcm.chunks(step) {
            events.extend(vad.feed(chunk));
        }
        let kinds: Vec<_> = events
            .iter()
            .filter(|e| e.kind != VadEventKind::Speech)
            .map(|e| e.kind)
            .collect();
        assert_eq!(kinds, vec![VadEventKind::Start, VadEventKind::End]);
        let end = events
            .iter()
            .find(|e| e.kind == VadEventKind::End)
            .expect("end event");
        let dur_s = ((end.pcm.len() / 2) as f64) / f64::from(RATE_16K);
        assert!(dur_s > 0.9 && dur_s < 2.0, "unexpected duration {dur_s}");
    }

    #[test]
    fn vad_wav_hangover_uses_actual_samples() {
        let rate = 22_050u32;
        let chunk_samples = (rate as usize) * 30 / 1_000; // 661 samples (< 30 ms)
        let mut pcm = [0x00u8, 0x20].repeat(4 * chunk_samples);
        pcm.extend_from_slice(&vec![0u8; 2 * 17 * chunk_samples]);

        let mut vad = EnergyVad::new(rate);
        let mut events = Vec::new();
        for chunk in pcm.chunks(chunk_samples * 2) {
            for ev in vad.feed(chunk) {
                if ev.kind != VadEventKind::Speech {
                    events.push((ev.kind, ev.t));
                }
            }
        }
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].0, VadEventKind::Start);
        assert!((events[0].1 - (4 * chunk_samples) as f64 / f64::from(rate)).abs() < 1e-12);
        assert_eq!(events[1].0, VadEventKind::End);
        assert!((events[1].1 - (21 * chunk_samples) as f64 / f64::from(rate)).abs() < 1e-12);
    }

    #[test]
    fn vad_counts_partial_milliseconds_at_thresholds() {
        let rate = 44_100u32;
        let mut vad = EnergyVad::new(rate);
        let one_voiced = [0x00u8, 0x20];

        assert!(vad.feed(&one_voiced.repeat(3_968)).is_empty()); // 1 sample short of 90 ms
        let start = vad.feed(&one_voiced);
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].kind, VadEventKind::Start);
        assert!((start[0].t - 0.09).abs() < 1e-12);

        let speech = vad.feed(&vec![0u8; 2 * 22_049]); // 1 sample short of 500 ms
        assert_eq!(speech.len(), 1);
        assert_eq!(speech[0].kind, VadEventKind::Speech);

        let end = vad.feed(&[0u8, 0u8]);
        assert_eq!(end.len(), 2);
        assert_eq!(end[0].kind, VadEventKind::Speech);
        assert_eq!(end[1].kind, VadEventKind::End);
        assert!((end[0].t - 0.59).abs() < 1e-12);
        assert!((end[1].t - 0.59).abs() < 1e-12);
    }

    #[test]
    fn vad_flush_timestamp_includes_idle_samples() {
        let mut vad = EnergyVad::new(RATE_16K);
        let idle = vec![0u8; 2 * 17];
        for _ in 0..1_000 {
            assert!(vad.feed(&idle).is_empty());
        }
        let start = vad.feed(&tone_amp(RATE_16K, 0.09, 8_000.0, 220.0));
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].kind, VadEventKind::Start);
        let end = vad.flush();
        assert_eq!(end.len(), 1);
        assert!((end[0].t - (17_000.0 + 1_440.0) / f64::from(RATE_16K)).abs() < 1e-12);
    }

    #[test]
    fn vad_odd_trailing_byte_and_max_utterance_cap() {
        assert!((rms_dbfs(&[0x00, 0x20, 0x7F]) - rms_dbfs(&[0x00, 0x20])).abs() < 1e-12);
        assert_eq!(rms_dbfs(&[]), MIN_DBFS);
        assert_eq!(rms_dbfs(&[0x00, 0x00, 0x00, 0x00]), MIN_DBFS);

        let mut vad = EnergyVad::from_config(EnergyVadConfig {
            rate: RATE_16K,
            max_utterance_s: 0.5,
            ..Default::default()
        });
        let tone = tone_amp(RATE_16K, 0.1, 8_000.0, 220.0);
        let mut ends = 0usize;
        for _ in 0..8 {
            for ev in vad.feed(&tone) {
                if ev.kind == VadEventKind::End {
                    ends += 1;
                }
            }
        }
        assert_eq!(ends, 1);
    }

    // ---- test_voice_snapshots.py ----

    #[test]
    fn direct_vad_callers_receive_immutable_speech_snapshots() {
        let mut vad = EnergyVad::new(RATE_16K);
        let speech: Vec<u8> = [0x00u8, 0x20].repeat(1_600);
        let sil = vec![0u8; RATE_16K as usize]; // 0.5 s

        let s1 = vad.feed(&speech);
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].kind, VadEventKind::Start);

        let s2 = vad.feed(&speech);
        assert_eq!(s2.len(), 1);
        assert_eq!(s2[0].kind, VadEventKind::Speech);
        let mut two_speech = speech.clone();
        two_speech.extend_from_slice(&speech);
        assert_eq!(s2[0].pcm, two_speech);

        let s3 = vad.feed(&sil);
        assert_eq!(s3.len(), 2);
        assert_eq!(s3[0].kind, VadEventKind::Speech);
        assert_eq!(s3[1].kind, VadEventKind::End);
        let mut full = two_speech.clone();
        full.extend_from_slice(&sil);
        assert_eq!(s3[0].pcm, full);
        assert_eq!(s3[1].pcm, full);
        // Earlier snapshot remained unchanged.
        assert_eq!(s2[0].pcm, two_speech);
    }

    #[test]
    fn emit_speech_false_skips_snapshots_while_preserving_boundaries() {
        let mut vad = EnergyVad::new(RATE_16K);
        let speech: Vec<u8> = [0x00u8, 0x20].repeat(1_600);
        let sil = vec![0u8; RATE_16K as usize];

        assert_eq!(
            vad.feed_with_options(&speech, false)[0].kind,
            VadEventKind::Start
        );
        assert!(vad.feed_with_options(&speech, false).is_empty());
        assert_eq!(vad.utterance().len(), speech.len() * 2);

        let end = vad.feed_with_options(&sil, false);
        assert_eq!(end.len(), 1);
        assert_eq!(end[0].kind, VadEventKind::End);
        assert_eq!(end[0].pcm.len(), speech.len() * 2 + sil.len());
        assert!(vad.utterance().is_empty());
    }

    // ---- test_vad_noise_escape.py ----

    #[test]
    fn fan_after_speech_ends_utterance_and_becomes_new_floor() {
        let mut pcm = silence(RATE_16K, 0.3);
        pcm.extend_from_slice(&tone_amp(RATE_16K, 1.0, 8_000.0, 220.0));
        pcm.extend_from_slice(&lowpassed_fan(RATE_16K, 4.0, 600.0, 3));

        let mut vad = EnergyVad::new(RATE_16K);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        let end = events[1].1;
        assert!(
            (2.0..=2.2).contains(&end),
            "expected escape around 2.05 s, got {events:?}"
        );

        // Fan is now the room floor: a second utterance over it starts and ends cleanly.
        let mut pcm2 = pcm.clone();
        pcm2.extend_from_slice(&tone_amp(RATE_16K, 1.0, 8_000.0, 220.0));
        pcm2.extend_from_slice(&lowpassed_fan(RATE_16K, 2.0, 600.0, 4));
        let mut vad2 = EnergyVad::new(RATE_16K);
        let events2 = boundaries(&pcm2, &mut vad2, 40);
        assert_eq!(
            events2.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![
                VadEventKind::Start,
                VadEventKind::End,
                VadEventKind::Start,
                VadEventKind::End
            ],
            "{events2:?}"
        );

        // Disabling noise escape holds the utterance open while the fan runs.
        let mut no_escape = EnergyVad::from_config(EnergyVadConfig {
            rate: RATE_16K,
            noise_escape_ms: 0,
            ..Default::default()
        });
        let held = boundaries(&pcm, &mut no_escape, 40);
        assert_eq!(
            held.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start]
        );
    }

    #[test]
    fn silence_still_ends_after_hangover() {
        let mut pcm = silence(RATE_16K, 0.3);
        pcm.extend_from_slice(&tone_amp(RATE_16K, 1.0, 8_000.0, 220.0));
        pcm.extend_from_slice(&silence(RATE_16K, 1.5));

        let mut vad = EnergyVad::new(RATE_16K);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        assert!((1.78..=1.86).contains(&events[1].1), "{events:?}");
    }

    #[test]
    fn softer_speech_syllables_are_not_taken_for_noise() {
        let mut pcm = silence(RATE_16K, 0.3);
        pcm.extend_from_slice(&tone_amp(RATE_16K, 0.5, 8_000.0, 220.0));
        pcm.extend_from_slice(&syllables(RATE_16K, 1.5, 1_600.0, 220.0));
        pcm.extend_from_slice(&silence(RATE_16K, 1.0));

        let mut vad = EnergyVad::new(RATE_16K);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        assert!(events[1].1 >= 0.3 + 0.5 + 1.5 + 0.48, "{events:?}");
    }

    #[test]
    fn speech_loud_steady_vowel_never_escapes() {
        let mut pcm = silence(RATE_16K, 0.3);
        pcm.extend_from_slice(&tone_amp(RATE_16K, 2.0, 8_000.0, 220.0));
        pcm.extend_from_slice(&silence(RATE_16K, 1.0));

        let mut vad = EnergyVad::new(RATE_16K);
        let events = boundaries(&pcm, &mut vad, 40);
        assert_eq!(
            events.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![VadEventKind::Start, VadEventKind::End]
        );
        assert!(events[1].1 >= 2.3 + 0.48, "{events:?}");
    }

    #[test]
    fn multi_pause_speech_with_room_noise_not_cut_before_last_word() {
        let mut rng = DetRng::new(1);
        let mut clean = silence(RATE_16K, 0.2);
        clean.extend_from_slice(&syllables(RATE_16K, 0.6, 7_000.0, 200.0));
        clean.extend_from_slice(&silence(RATE_16K, 0.25));
        clean.extend_from_slice(&syllables(RATE_16K, 0.7, 5_500.0, 240.0));
        clean.extend_from_slice(&silence(RATE_16K, 0.30));
        clean.extend_from_slice(&syllables(RATE_16K, 0.45, 3_500.0, 190.0));

        let step = (RATE_16K as usize) / 50 * 2;
        let last_voiced_s = clean
            .chunks(step)
            .enumerate()
            .filter(|(_, c)| rms_dbfs(c) > -40.0)
            .map(|(idx, _)| (idx * (RATE_16K as usize / 50)) as f64 / f64::from(RATE_16K))
            .next_back()
            .expect("voiced frame");

        let mut padded = clean.clone();
        padded.extend_from_slice(&silence(RATE_16K, 1.5));
        let mut noisy = Vec::with_capacity(padded.len());
        for pair in padded.as_chunks::<2>().0 {
            let x = i32::from(i16::from_le_bytes(*pair));
            let g = (rng.next_gauss() * 30.0) as i32;
            let s = (x + g).clamp(-32_768, 32_767) as i16;
            noisy.extend_from_slice(&s.to_le_bytes());
        }

        let mut vad = EnergyVad::new(RATE_16K);
        let events = boundaries(&noisy, &mut vad, 40);
        let ends: Vec<f64> = events
            .iter()
            .filter(|e| e.0 == VadEventKind::End)
            .map(|e| e.1)
            .collect();
        assert_eq!(ends.len(), 1, "{events:?}");
        assert!(ends[0] > last_voiced_s, "{events:?} vs {last_voiced_s}");
    }

    // ---- test_bench_voiced_boundaries.py ----

    #[test]
    fn voiced_span_ends_at_last_sample_of_short_frame() {
        for (rate, samples) in [(1_000u32, 21usize), (20u32, 1usize)] {
            let mut pcm = Vec::with_capacity(samples * 2);
            for _ in 0..samples {
                pcm.extend_from_slice(&16_000i16.to_le_bytes());
            }
            let (first, last) = voiced_span(&pcm, rate, DEFAULT_VOICED_SPAN_THRESHOLD_DB).unwrap();
            assert!((first - 0.0).abs() < 1e-12);
            assert!((last - (samples as f64) / f64::from(rate)).abs() < 1e-12);
        }

        let sil = silence(1_000, 0.25);
        assert_eq!(
            voiced_span(&sil, 1_000, DEFAULT_VOICED_SPAN_THRESHOLD_DB).unwrap(),
            (0.0, 0.25)
        );
    }

    // ---- test_audio_resample.py ----

    #[test]
    fn downsample_pcm16_prefixes_match_freefall_exactly() {
        let src_samples: [i16; 12] = [-32768, -4, -1, 32767, 3, 4, -9, -32768, 32767, 8, 5, -2];
        let cases: &[(u32, u32, &[i16])] = &[
            (48_000, 16_000, &[-32768, 32767, -9, 8]),
            (48_000, 24_000, &[-32768, -1, 3, -9, 32767, 5]),
            (24_000, 16_000, &[-32768, -2, 32767, 3, -9, 0, 8, 1]),
        ];

        for &(src, dst, expected) in cases {
            for size in 0..=src_samples.len() {
                let mut pcm = Vec::with_capacity(size * 2);
                for &s in &src_samples[..size] {
                    pcm.extend_from_slice(&s.to_le_bytes());
                }
                let out_len = size * (dst as usize) / (src as usize);
                let mut expected_bytes = Vec::with_capacity(out_len * 2);
                for &s in &expected[..out_len] {
                    expected_bytes.extend_from_slice(&s.to_le_bytes());
                }
                assert_eq!(
                    resample_pcm16(&pcm, src, dst).unwrap(),
                    expected_bytes,
                    "mismatch for {src}->{dst} prefix size={size}"
                );
            }
        }
    }

    #[test]
    fn downsample_rejects_incomplete_pcm16_and_zero_rates() {
        for src in [24_000u32, 48_000u32] {
            assert_eq!(
                resample_pcm16(&[0x01, 0x00, 0x02], src, 16_000),
                Err(AudioEdgeError::IncompletePcm16 { len: 3 })
            );
        }
        assert_eq!(
            resample_pcm16(&[0, 0], 0, 16_000),
            Err(AudioEdgeError::InvalidSampleRate)
        );
        assert_eq!(
            resample_pcm16(&[0, 0], 16_000, 0),
            Err(AudioEdgeError::InvalidSampleRate)
        );
        // Same rate is a lossless passthrough; linear upsampling keeps expected length.
        let tone = tone_amp(RATE_16K, 0.2, 8_000.0, 220.0);
        assert_eq!(resample_pcm16(&tone, RATE_16K, RATE_16K).unwrap(), tone);
        let up = resample_pcm16(&tone, RATE_16K, RATE_24K).unwrap();
        assert!(((up.len() / 2) as isize - (0.2 * f64::from(RATE_24K)) as isize).abs() <= 2);
    }

    // ---- test_early_stt.py & test_early_tail.py ----

    #[test]
    fn early_pause_then_release_uses_transcript() {
        let mut guard = EarlyWindowGuard::new(RATE_24K);
        let speech = square_voiced(RATE_24K, 600);
        let audio = feed_all_early(
            &mut guard,
            RATE_24K,
            &[speech.clone(), quiet_ms(RATE_24K, 400)],
        );
        assert_eq!(guard.stats.started, 1);
        assert!(guard.has_valid_snapshot());
        assert!(audio.len() > speech.len());
        assert_eq!(
            guard.finish(Some("search for jev")).as_deref(),
            Some("search for jev")
        );
        assert_eq!(guard.stats.used, 1);
    }

    #[test]
    fn early_speaking_again_discards_pending_snapshot() {
        let mut guard = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(
            &mut guard,
            RATE_24K,
            &[
                square_voiced(RATE_24K, 600),
                quiet_ms(RATE_24K, 300),
                square_voiced(RATE_24K, 400),
            ],
        );
        assert_eq!(guard.stats.started, 1);
        assert_eq!(guard.stats.discarded, 1);
        assert_eq!(guard.finish(Some("search for jev")), None);
    }

    #[test]
    fn early_soft_last_word_over_fan_drops_steady_and_rising() {
        let patterns: &[&[f64]] = &[
            &[-40.0, -40.0, -40.0, -40.0, -40.0, -40.0],
            &[-45.0, -44.0, -43.0, -42.0, -41.0, -40.0],
        ];
        for levels in patterns {
            let mut guard = EarlyWindowGuard::new(RATE_24K);
            let mut last_word = Vec::new();
            for &db in *levels {
                last_word.extend_from_slice(&tone_dbfs(RATE_24K, 0.1, db, 200.0));
            }
            let audio = feed_all_early(
                &mut guard,
                RATE_24K,
                &[
                    tone_dbfs(RATE_24K, 1.0, -48.0, 120.0),
                    tone_dbfs(RATE_24K, 0.8, -30.0, 200.0),
                    tone_dbfs(RATE_24K, 0.5, -48.0, 120.0),
                    last_word,
                    tone_dbfs(RATE_24K, 0.4, -48.0, 120.0),
                ],
            );
            assert_eq!(audio.len(), 158_400);
            assert!(guard.stats.started >= 1);
            assert!(guard.stats.discarded >= 1);
            assert_eq!(guard.finish(Some("search for jev")), None);
        }
    }

    #[test]
    fn early_fan_alone_keeps_transcript_and_quiet_room_soft_word_drops() {
        let mut fan_guard = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(
            &mut fan_guard,
            RATE_24K,
            &[
                tone_dbfs(RATE_24K, 1.0, -48.0, 120.0),
                tone_dbfs(RATE_24K, 0.8, -30.0, 200.0),
                tone_dbfs(RATE_24K, 0.9, -48.0, 120.0),
            ],
        );
        assert_eq!(fan_guard.stats.started, 1);
        assert_eq!(
            fan_guard.finish(Some("search for jev")).as_deref(),
            Some("search for jev")
        );

        let mut quiet_guard = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(
            &mut quiet_guard,
            RATE_24K,
            &[
                quiet_ms(RATE_24K, 300),
                tone_dbfs(RATE_24K, 0.8, -30.0, 200.0),
                quiet_ms(RATE_24K, 400),
                tone_dbfs(RATE_24K, 0.5, -50.0, 200.0),
                quiet_ms(RATE_24K, 300),
            ],
        );
        assert_eq!(quiet_guard.finish(Some("search for jev")), None);
    }

    #[test]
    fn early_second_pause_silence_only_and_no_event_loop() {
        let mut guard = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(
            &mut guard,
            RATE_24K,
            &[square_voiced(RATE_24K, 500), quiet_ms(RATE_24K, 300)],
        );
        assert_eq!(guard.stats.started, 1);
        guard.mark_task_done();
        feed_all_early(
            &mut guard,
            RATE_24K,
            &[square_voiced(RATE_24K, 400), quiet_ms(RATE_24K, 300)],
        );
        assert_eq!(guard.stats.started, 2);
        assert_eq!(
            guard.finish(Some("search for jev")).as_deref(),
            Some("search for jev")
        );

        let mut sil_guard = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(&mut sil_guard, RATE_24K, &[quiet_ms(RATE_24K, 2_000)]);
        assert_eq!(sil_guard.stats.started, 0);
        assert_eq!(sil_guard.finish(Some("never")), None);

        let mut no_loop = EarlyWindowGuard::new(RATE_24K);
        let mut audio = square_voiced(RATE_24K, 500);
        assert_eq!(no_loop.feed(&audio, &audio, false), EarlyWindowAction::None);
        let q = quiet_ms(RATE_24K, 300);
        audio.extend_from_slice(&q);
        assert_eq!(no_loop.feed(&q, &audio, false), EarlyWindowAction::None);
        assert_eq!(no_loop.stats.started, 0);
    }

    #[test]
    fn early_partial_window_tail_edge_cases() {
        // 1) Short final word (10 ms quiet + 15 ms voiced) after 43,200-byte snapshot drops it.
        let mut guard = EarlyWindowGuard::new(RATE_24K);
        let mut audio = Vec::new();
        let s = square_voiced(RATE_24K, 600);
        audio.extend_from_slice(&s);
        assert_eq!(guard.feed(&s, &audio, true), EarlyWindowAction::None);
        let q300 = quiet_ms(RATE_24K, 300);
        audio.extend_from_slice(&q300);
        match guard.feed(&q300, &audio, true) {
            EarlyWindowAction::StartSnapshot { pcm } => assert_eq!(pcm.len(), 43_200),
            other => panic!("expected StartSnapshot, got {other:?}"),
        }
        for tail in [quiet_ms(RATE_24K, 10), square_voiced(RATE_24K, 15)] {
            audio.extend_from_slice(&tail);
            let _ = guard.feed(&tail, &audio, true);
        }
        assert_eq!(audio.len(), 44_400);
        assert_eq!(guard.finish(Some("search for jev")), None);
        assert_eq!(guard.stats.used, 0);
        assert_eq!(guard.stats.discarded, 1);

        // 2) Below-floor tail (10 ms of +/-104 + 20 ms silence) keeps transcript whole or split.
        let mut blip = [0x68u8, 0x00, 0x98, 0xFF].repeat(120);
        blip.extend_from_slice(&quiet_ms(RATE_24K, 20));
        for pieces in [
            vec![blip.clone()],
            vec![blip[..480].to_vec(), blip[480..].to_vec()],
        ] {
            let mut g = EarlyWindowGuard::new(RATE_24K);
            let mut buf = Vec::new();
            for c in [square_voiced(RATE_24K, 600), quiet_ms(RATE_24K, 300)] {
                buf.extend_from_slice(&c);
                let _ = g.feed(&c, &buf, true);
            }
            for p in pieces {
                buf.extend_from_slice(&p);
                let _ = g.feed(&p, &buf, true);
            }
            assert_eq!(
                g.finish(Some("search for jev")).as_deref(),
                Some("search for jev")
            );
        }

        // 3) Quiet residual (10 ms) after snapshot reuses it.
        let mut qg = EarlyWindowGuard::new(RATE_24K);
        let mut qb = Vec::new();
        for c in [
            square_voiced(RATE_24K, 600),
            quiet_ms(RATE_24K, 300),
            quiet_ms(RATE_24K, 10),
        ] {
            qb.extend_from_slice(&c);
            let _ = qg.feed(&c, &qb, true);
        }
        assert_eq!(
            qg.finish(Some("search for jev")).as_deref(),
            Some("search for jev")
        );
        assert_eq!(qg.stats.used, 1);

        // 4) Sound already inside snapshot's own partial window is NOT new speech.
        let mut own = EarlyWindowGuard::new(RATE_24K);
        let mut ob = Vec::new();
        let sv = square_voiced(RATE_24K, 600);
        ob.extend_from_slice(&sv);
        let _ = own.feed(&sv, &ob, true);
        let mut mixed = quiet_ms(RATE_24K, 310);
        mixed.extend_from_slice(&square_voiced(RATE_24K, 15));
        ob.extend_from_slice(&mixed);
        match own.feed(&mixed, &ob, true) {
            EarlyWindowAction::StartSnapshot { pcm } => assert_eq!(pcm.len(), 44_400),
            other => panic!("expected StartSnapshot, got {other:?}"),
        }
        let q10 = quiet_ms(RATE_24K, 10);
        ob.extend_from_slice(&q10);
        let _ = own.feed(&q10, &ob, true);
        assert_eq!(
            own.finish(Some("search for jev")).as_deref(),
            Some("search for jev")
        );
        assert_eq!(own.stats.discarded, 0);

        // 5) Blank early transcript falls back cleanly to full recording.
        let mut blank = EarlyWindowGuard::new(RATE_24K);
        let mut bb = Vec::new();
        for c in [
            square_voiced(RATE_24K, 600),
            quiet_ms(RATE_24K, 300),
            quiet_ms(RATE_24K, 10),
        ] {
            bb.extend_from_slice(&c);
            let _ = blank.feed(&c, &bb, true);
        }
        assert_eq!(blank.finish(Some("   ")), None);
        assert_eq!(blank.stats.used, 0);

        // 6) test_early_tail.py: short voiced tails [4, 5, 10, 14, 16] ms & soft 10 ms @ -40 dBFS.
        for ms in [4u32, 5, 10, 14, 16, 20] {
            let mut tg = EarlyWindowGuard::new(RATE_24K);
            feed_all_early(
                &mut tg,
                RATE_24K,
                &[
                    square_voiced(RATE_24K, 600),
                    quiet_ms(RATE_24K, 400),
                    square_voiced(RATE_24K, ms),
                ],
            );
            assert_eq!(tg.finish(Some("search for jev")), None, "tail {ms} ms");
        }
        let mut soft_tail = EarlyWindowGuard::new(RATE_24K);
        feed_all_early(
            &mut soft_tail,
            RATE_24K,
            &[
                square_voiced(RATE_24K, 600),
                quiet_ms(RATE_24K, 400),
                tone_dbfs(RATE_24K, 0.01, -40.0, 200.0),
            ],
        );
        assert_eq!(soft_tail.finish(Some("search for jev")), None);
    }

    #[test]
    fn early_mode_parsing_and_local_gating() {
        assert_eq!(parse_early_mode("auto").unwrap(), EarlyMode::Auto);
        assert_eq!(parse_early_mode(" ON ").unwrap(), EarlyMode::On);
        assert_eq!(parse_early_mode("off").unwrap(), EarlyMode::Off);
        assert_eq!(
            parse_early_mode("sometimes"),
            Err(AudioEdgeError::InvalidEarlyMode("sometimes".into()))
        );

        assert!(!early_enabled(EarlyMode::Auto, false));
        assert!(early_enabled(EarlyMode::Auto, true));
        assert!(early_enabled(EarlyMode::On, false));
        assert!(!early_enabled(EarlyMode::Off, true));
    }

    // ---- utterance.py silence gate ----

    #[test]
    fn heard_speech_rejects_silence_and_empty_accepts_loud_audio() {
        assert!(!heard_speech(&[], RATE_24K));
        assert!(!heard_speech(&silence(RATE_24K, 1.0), RATE_24K));
        assert!(heard_speech(
            &tone_dbfs(RATE_24K, 0.05, -30.0, 200.0),
            RATE_24K
        ));
        // Brief loud transient (cough/click) passes heard_speech so transcript check handles it.
        let mut click = silence(RATE_24K, 0.5);
        click.extend_from_slice(&tone_dbfs(RATE_24K, 0.03, -12.0, 800.0));
        assert!(heard_speech(&click, RATE_24K));
    }

    // ---- ListeningAudioWatchTests.swift ----

    #[test]
    fn mic_watch_warns_once_recovers_and_warns_again_on_new_stall() {
        let mut watch = MicAudioWatch::new(2.0);
        let run = watch.start(10.0);
        assert!(watch.is_active());
        assert!(!watch.check(11.9));
        assert_eq!(watch.stalled_for(11.9), None);

        assert!(watch.check(12.0));
        assert!(!watch.check(15.0)); // one warning per stall
        assert_eq!(watch.stalled_for(15.0), Some(5.0));

        assert!(watch.pcm(16.0)); // ends warned stall once
        assert_eq!(watch.stalled_for(16.0), None);
        assert!(!watch.pcm(16.1)); // normal audio after recovery

        assert!(!watch.check(17.9));
        assert!(watch.check(18.1)); // new stall warns again once

        // Stopping silences checks and invalidates late callbacks from previous run.
        watch.stop();
        assert!(!watch.is_active());
        assert!(!watch.check(30.0));
        assert!(!watch.pcm(30.1));

        let run2 = watch.start(40.0);
        assert_ne!(run, run2);
        assert!(!watch.pcm_for_run(run, 40.5)); // stale run ignored
        assert!(watch.check(42.0)); // still stalls at 40 + 2
        assert!(watch.pcm_for_run(run2, 42.5)); // current run recovers
    }
}
