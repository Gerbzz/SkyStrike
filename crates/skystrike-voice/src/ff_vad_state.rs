//! Freefall's hybrid energy + Silero VAD state machine in pure Rust.
//!
//! Direct port of Freefall's `freefall/src/freefall/audio/vad.py` (`EnergyVAD`,
//! `VADEvent`, `rms_dbfs`), extended with optional Silero speech-probability
//! hysteresis matching `skystrike-voice`'s neural VAD semantics.
//!
//! Key behaviors preserved from `vad.py`:
//! - Adaptive room noise floor updated only when unvoiced and inactive
//!   (`0.95 * noise_db + 0.05 * db`).
//! - Exact PCM16 sample counting (`samples * 1000 >= ms * rate`) so fractional
//!   milliseconds survive across arbitrarily sized chunks without rounding drift.
//! - Pre-roll ring buffer (default 10 chunks) prepended to the utterance buffer
//!   on speech onset.
//! - Hangover close (`500 ms` default) so short mid-sentence pauses do not clip
//!   following words.
//! - Steady-noise escape (`750 ms` default): once post-speech sound stays at
//!   least `noise_escape_db` below the utterance peak and within
//!   `noise_steady_db` for `noise_escape_ms`, the utterance closes and the
//!   adaptive noise floor jumps to at least the top of that steady band.
//! - Maximum utterance duration cap (`20.0 s` default).
//! - Optional Silero probability gating with hysteresis (`0.45` onset, `0.30`
//!   offset) and fail-safe discard on non-finite (`NaN`/`inf`) inference scores
//!   so broken neural inference never fabricates a completed utterance.

use std::collections::VecDeque;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Floor value returned by [`rms_dbfs`] for empty or all-zero PCM16 buffers.
pub const MIN_DBFS: f64 = -120.0;

/// Default PCM sample rate in Hz (`16 kHz`).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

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

/// Default minimum drop below peak utterance loudness for steady-noise escape (dB).
pub const DEFAULT_NOISE_ESCAPE_DB: f64 = 10.0;

/// Default maximum level spread within a steady-noise run (dB).
pub const DEFAULT_NOISE_STEADY_DB: f64 = 6.0;

/// Default maximum utterance duration before force-close (seconds).
pub const DEFAULT_MAX_UTTERANCE_S: f64 = 20.0;

/// Default initial adaptive noise floor estimate (dBFS).
pub const DEFAULT_NOISE_DB: f64 = -60.0;

/// Default number of pre-roll chunks retained before speech onset.
pub const DEFAULT_PREROLL_CHUNKS: usize = 10;

/// Default Silero speech probability threshold to enter speech.
pub const DEFAULT_SILERO_SPEECH_THRESHOLD: f32 = 0.45;

/// Default Silero speech probability threshold to remain in speech (`0.45 * 2/3`).
pub const DEFAULT_SILERO_SILENCE_THRESHOLD: f32 = 0.30;

/// Errors returned by [`EnergyVadConfig::validate`] and [`SileroGateConfig::validate`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VadConfigError {
    #[error("sample rate must be > 0")]
    ZeroSampleRate,
    #[error("max_utterance_s must be finite and > 0")]
    InvalidMaxUtterance,
    #[error("dB parameters must be finite and non-negative where required")]
    InvalidDbParameter,
    #[error("Silero thresholds must be finite and within [0.0, 1.0] with silence <= speech")]
    InvalidSileroThresholds,
}

/// Computes the RMS level in dBFS of little-endian signed 16-bit PCM bytes.
///
/// Mirrors Freefall's `vad.rms_dbfs(pcm)`: any trailing odd byte is ignored,
/// empty or all-zero buffers return [`MIN_DBFS`] (`-120.0`), and full-scale
/// audio approaches `0.0 dBFS`.
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let pair_count = pcm.len() / 2;
    if pair_count == 0 {
        return MIN_DBFS;
    }
    let mut acc = 0.0f64;
    for chunk in pcm[..pair_count * 2].as_chunks::<2>().0 {
        let sample = i16::from_le_bytes(*chunk);
        let x = f64::from(sample);
        acc += x * x;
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
    for &sample in samples {
        let x = f64::from(sample);
        acc += x * x;
    }
    let mean = acc / (samples.len() as f64);
    if mean <= 0.0 {
        return MIN_DBFS;
    }
    20.0 * (mean.sqrt() / 32_768.0).log10()
}

/// Normalized `[0.0, 1.0]` VU meter level mapped linearly from `-60..0 dBFS`.
pub fn dbfs_to_vu_level(db: f64) -> f32 {
    if !db.is_finite() {
        return 0.0;
    }
    ((db + 60.0) / 60.0).clamp(0.0, 1.0) as f32
}

fn samples_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    bytes
}

/// Kind of event emitted by [`EnergyVad`] and [`HybridVadState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VadEventKind {
    /// Utterance opened after `start_ms` of voiced audio.
    Start,
    /// Snapshot of the growing utterance (pre-roll included).
    Speech,
    /// Utterance closed by hangover, steady-noise escape, max duration, or flush.
    End,
}

impl VadEventKind {
    /// Lowercase string name matching Freefall's `VADEvent.kind`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Speech => "speech",
            Self::End => "end",
        }
    }
}

impl fmt::Display for VadEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Event emitted by the VAD state machine, mirroring Freefall's `VADEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadEvent {
    /// Event kind (`start`, `speech`, or `end`).
    pub kind: VadEventKind,
    /// Little-endian PCM16 bytes: empty for `Start`, utterance-so-far for `Speech`,
    /// or final utterance for `End`.
    pub pcm: Vec<u8>,
    /// Elapsed stream time in seconds (`total_samples / rate`).
    pub t: f64,
}

impl VadEvent {
    /// Creates a `Start` event at stream timestamp `t`.
    pub fn start(t: f64) -> Self {
        Self {
            kind: VadEventKind::Start,
            pcm: Vec::new(),
            t,
        }
    }

    /// Creates a `Speech` snapshot event at stream timestamp `t`.
    pub fn speech(pcm: Vec<u8>, t: f64) -> Self {
        Self {
            kind: VadEventKind::Speech,
            pcm,
            t,
        }
    }

    /// Creates an `End` event at stream timestamp `t`.
    pub fn end(pcm: Vec<u8>, t: f64) -> Self {
        Self {
            kind: VadEventKind::End,
            pcm,
            t,
        }
    }
}

/// Current high-level phase of the VAD state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VadState {
    /// Waiting for voiced audio; adapting noise floor on unvoiced frames.
    Idle,
    /// Accumulating contiguous voiced audio toward `start_ms`.
    Onset,
    /// Inside an open utterance, tracking hangover, steady noise, and max duration.
    Active,
}

/// Reason why the most recent utterance closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VadEndReason {
    /// Unvoiced silence reached `hangover_ms`.
    Hangover,
    /// Steady lower-level noise persisted for `noise_escape_ms`.
    NoiseEscape,
    /// Utterance buffer reached `max_utterance_s`.
    MaxDuration,
    /// Caller explicitly flushed an open utterance.
    Flushed,
}

/// Configuration for [`EnergyVad`], defaulting to Freefall's exact parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnergyVadConfig {
    /// Sample rate in Hz (default `16_000`).
    pub rate: u32,
    /// Decibels above the adaptive noise floor required to count as voiced (default `12.0`).
    pub margin_db: f64,
    /// Absolute minimum dBFS required to count as voiced (default `-45.0`).
    pub min_db: f64,
    /// Contiguous voiced duration required to open an utterance (default `90 ms`).
    pub start_ms: u32,
    /// Unvoiced duration required to close an utterance (default `500 ms`).
    pub hangover_ms: u32,
    /// Steady lower-level noise duration that closes an utterance (default `750 ms`; `0` off).
    pub noise_escape_ms: u32,
    /// Minimum drop below peak utterance dBFS for noise-escape tracking (default `10.0`).
    pub noise_escape_db: f64,
    /// Maximum spread (max - min dBFS) inside a steady-noise run (default `6.0`).
    pub noise_steady_db: f64,
    /// Maximum utterance duration in seconds before forced close (default `20.0`).
    pub max_utterance_s: f64,
    /// Initial adaptive room noise floor estimate in dBFS (default `-60.0`).
    pub noise_db: f64,
    /// Maximum number of pre-roll chunks retained prior to speech onset (default `10`).
    pub preroll_chunks: usize,
}

impl Default for EnergyVadConfig {
    fn default() -> Self {
        Self {
            rate: DEFAULT_SAMPLE_RATE_HZ,
            margin_db: DEFAULT_MARGIN_DB,
            min_db: DEFAULT_MIN_DB,
            start_ms: DEFAULT_START_MS,
            hangover_ms: DEFAULT_HANGOVER_MS,
            noise_escape_ms: DEFAULT_NOISE_ESCAPE_MS,
            noise_escape_db: DEFAULT_NOISE_ESCAPE_DB,
            noise_steady_db: DEFAULT_NOISE_STEADY_DB,
            max_utterance_s: DEFAULT_MAX_UTTERANCE_S,
            noise_db: DEFAULT_NOISE_DB,
            preroll_chunks: DEFAULT_PREROLL_CHUNKS,
        }
    }
}

impl EnergyVadConfig {
    /// Creates a config with Freefall's defaults at the given sample rate.
    pub fn with_rate(rate: u32) -> Self {
        Self {
            rate,
            ..Self::default()
        }
    }

    /// Validates that rate, durations, and dB parameters are well-formed.
    pub fn validate(&self) -> Result<(), VadConfigError> {
        if self.rate == 0 {
            return Err(VadConfigError::ZeroSampleRate);
        }
        if !self.max_utterance_s.is_finite() || self.max_utterance_s <= 0.0 {
            return Err(VadConfigError::InvalidMaxUtterance);
        }
        if !self.margin_db.is_finite()
            || self.margin_db < 0.0
            || !self.min_db.is_finite()
            || !self.noise_escape_db.is_finite()
            || self.noise_escape_db < 0.0
            || !self.noise_steady_db.is_finite()
            || self.noise_steady_db < 0.0
            || !self.noise_db.is_finite()
        {
            return Err(VadConfigError::InvalidDbParameter);
        }
        Ok(())
    }
}

/// Adaptive energy VAD with pre-roll, hangover, and steady-noise escape.
///
/// Mirrors Freefall's `EnergyVAD` state machine line-for-line.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    config: EnergyVadConfig,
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
    last_db: f64,
    last_end_reason: Option<VadEndReason>,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::from_config(EnergyVadConfig::default())
    }
}

impl EnergyVad {
    /// Creates a new `EnergyVad` with default Freefall parameters at `rate` Hz.
    ///
    /// A zero sample rate is clamped to `1` to prevent division by zero.
    pub fn new(rate: u32) -> Self {
        Self::from_config(EnergyVadConfig::with_rate(rate))
    }

    /// Creates a new `EnergyVad` from an explicit [`EnergyVadConfig`].
    ///
    /// A zero sample rate is clamped to `1` to prevent division by zero.
    pub fn from_config(mut config: EnergyVadConfig) -> Self {
        config.rate = config.rate.max(1);
        let noise_db = config.noise_db;
        let cap = config.preroll_chunks;
        Self {
            config,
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
            last_db: MIN_DBFS,
            last_end_reason: None,
        }
    }

    /// Validates `config` before constructing an [`EnergyVad`].
    pub fn try_from_config(config: EnergyVadConfig) -> Result<Self, VadConfigError> {
        config.validate()?;
        Ok(Self::from_config(config))
    }

    /// Current configuration.
    pub fn config(&self) -> &EnergyVadConfig {
        &self.config
    }

    /// Current adaptive noise floor estimate in dBFS.
    pub fn noise_db(&self) -> f64 {
        self.noise_db
    }

    /// Overrides the adaptive noise floor estimate (e.g. from pre-calibration).
    pub fn set_noise_db(&mut self, noise_db: f64) {
        if noise_db.is_finite() {
            self.noise_db = noise_db;
        }
    }

    /// Current energy speech threshold: `max(min_db, noise_db + margin_db)`.
    pub fn effective_threshold_db(&self) -> f64 {
        self.config
            .min_db
            .max(self.noise_db + self.config.margin_db)
    }

    /// Peak chunk dBFS observed during the current onset or active utterance.
    pub fn peak_db(&self) -> f64 {
        self.peak_db
    }

    /// RMS dBFS of the most recently processed chunk.
    pub fn last_db(&self) -> f64 {
        self.last_db
    }

    /// Normalized `[0.0, 1.0]` VU level of the most recently processed chunk.
    pub fn last_vu_level(&self) -> f32 {
        dbfs_to_vu_level(self.last_db)
    }

    /// Whether an utterance is currently open.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// High-level state machine phase (`Idle`, `Onset`, or `Active`).
    pub fn state(&self) -> VadState {
        if self.active {
            VadState::Active
        } else if self.voiced_samples > 0 {
            VadState::Onset
        } else {
            VadState::Idle
        }
    }

    /// Total PCM16 samples processed since creation or [`Self::reset`].
    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Stream timestamp in seconds (`total_samples / rate`).
    pub fn current_time_s(&self) -> f64 {
        (self.total_samples as f64) / (self.config.rate as f64)
    }

    /// Reason the most recent utterance ended, if any.
    pub fn last_end_reason(&self) -> Option<VadEndReason> {
        self.last_end_reason
    }

    /// The open utterance so far (pre-roll included), or empty between utterances.
    pub fn utterance(&self) -> &[u8] {
        if self.active { &self.buf } else { &[] }
    }

    /// Processes one little-endian PCM16 byte chunk with energy-only gating.
    ///
    /// Set `emit_speech = false` to skip copying growing `Speech` snapshots
    /// between partial transcriptions while still processing every sample.
    pub fn feed(&mut self, pcm: &[u8], emit_speech: bool) -> Vec<VadEvent> {
        let db = rms_dbfs(pcm);
        let voiced = db > self.effective_threshold_db();
        self.step(pcm, db, voiced, true, emit_speech)
    }

    /// Processes one signed 16-bit PCM sample chunk with energy-only gating.
    pub fn feed_i16(&mut self, samples: &[i16], emit_speech: bool) -> Vec<VadEvent> {
        if samples.is_empty() {
            return Vec::new();
        }
        let bytes = samples_to_le_bytes(samples);
        self.feed(&bytes, emit_speech)
    }

    /// Closes an open, non-empty utterance immediately.
    pub fn flush(&mut self) -> Option<VadEvent> {
        if self.active && !self.buf.is_empty() {
            let pcm = std::mem::take(&mut self.buf);
            self.active = false;
            self.voiced_samples = 0;
            self.silent_samples = 0;
            self.steady_samples = 0;
            self.steady_lo = 0.0;
            self.steady_hi = 0.0;
            self.peak_db = MIN_DBFS;
            self.pre.clear();
            self.last_end_reason = Some(VadEndReason::Flushed);
            return Some(VadEvent::end(pcm, self.current_time_s()));
        }
        None
    }

    /// Discards any in-progress onset or utterance while keeping stream clock
    /// and learned adaptive noise floor intact.
    pub fn abort_utterance(&mut self) {
        self.active = false;
        self.voiced_samples = 0;
        self.silent_samples = 0;
        self.steady_samples = 0;
        self.steady_lo = 0.0;
        self.steady_hi = 0.0;
        self.peak_db = MIN_DBFS;
        self.buf.clear();
        self.pre.clear();
    }

    /// Resets the state machine back to initial defaults, including `noise_db`
    /// and the sample counter.
    pub fn reset(&mut self) {
        self.noise_db = self.config.noise_db;
        self.total_samples = 0;
        self.last_db = MIN_DBFS;
        self.last_end_reason = None;
        self.abort_utterance();
    }

    fn step(
        &mut self,
        pcm: &[u8],
        db: f64,
        voiced: bool,
        track_steady: bool,
        emit_speech: bool,
    ) -> Vec<VadEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let samples = (pcm.len() / 2) as u64;
        self.total_samples = self.total_samples.saturating_add(samples);
        self.last_db = db;

        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        let mut out = Vec::new();
        let rate = self.config.rate as u64;

        if !self.active {
            if self.config.preroll_chunks > 0 {
                while self.pre.len() >= self.config.preroll_chunks {
                    self.pre.pop_front();
                }
                self.pre.push_back(pcm.to_vec());
            }
            if voiced {
                self.voiced_samples = self.voiced_samples.saturating_add(samples);
                self.peak_db = self.peak_db.max(db);
            } else {
                self.voiced_samples = 0;
                self.peak_db = MIN_DBFS;
            }
            if self.voiced_samples.saturating_mul(1000)
                >= (self.config.start_ms as u64).saturating_mul(rate)
            {
                self.active = true;
                self.silent_samples = 0;
                self.steady_samples = 0;
                let total_pre: usize = self.pre.iter().map(Vec::len).sum();
                self.buf.clear();
                self.buf.reserve(total_pre);
                for chunk in &self.pre {
                    self.buf.extend_from_slice(chunk);
                }
                out.push(VadEvent::start(self.current_time_s()));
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

        if track_steady {
            self.update_steady(db, voiced, samples);
        } else {
            self.steady_samples = 0;
        }

        let t = self.current_time_s();
        if emit_speech {
            out.push(VadEvent::speech(self.buf.clone(), t));
        }

        let escaped = track_steady
            && self.config.noise_escape_ms > 0
            && self.steady_samples.saturating_mul(1000)
                >= (self.config.noise_escape_ms as u64).saturating_mul(rate);
        if escaped {
            // That steady sound is the room now: the next request has to rise
            // above it, and the noise alone opens nothing.
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        let hangover = self.silent_samples.saturating_mul(1000)
            >= (self.config.hangover_ms as u64).saturating_mul(rate);
        let max_duration = ((self.buf.len() / 2) as f64) / (self.config.rate as f64)
            >= self.config.max_utterance_s;

        if hangover || escaped || max_duration {
            self.last_end_reason = Some(if hangover {
                VadEndReason::Hangover
            } else if escaped {
                VadEndReason::NoiseEscape
            } else {
                VadEndReason::MaxDuration
            });
            let pcm_out = std::mem::take(&mut self.buf);
            self.abort_utterance();
            out.push(VadEvent::end(pcm_out, t));
        }

        out
    }

    /// Tracks a run of quiet, steady voiced sound for noise escape.
    ///
    /// Silence neither extends nor breaks the run: hangover handles silence.
    fn update_steady(&mut self, db: f64, voiced: bool, samples: u64) {
        if !voiced {
            return;
        }
        if db > self.peak_db - self.config.noise_escape_db {
            self.steady_samples = 0;
            return;
        }
        let lo = self.steady_lo.min(db);
        let hi = self.steady_hi.max(db);
        if self.steady_samples > 0 && (hi - lo) <= self.config.noise_steady_db {
            self.steady_lo = lo;
            self.steady_hi = hi;
            self.steady_samples = self.steady_samples.saturating_add(samples);
        } else {
            self.steady_lo = db;
            self.steady_hi = db;
            self.steady_samples = samples;
        }
    }
}

/// Strategy for fusing energy gating with an optional Silero speech probability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridDecisionMode {
    /// Ignore Silero scores and run pure Freefall `EnergyVAD`.
    EnergyOnly,
    /// When a Silero probability is supplied, Silero hysteresis decides
    /// voiced/unvoiced in both directions; falls back to energy when `None`.
    #[default]
    SileroPrimary,
    /// When a Silero probability is supplied, voiced requires both energy above
    /// threshold and Silero hysteresis to agree.
    EnergyAndSilero,
    /// When a Silero probability is supplied, voiced fires if either energy
    /// above threshold or Silero hysteresis triggers.
    EnergyOrSilero,
}

/// Silero hysteresis and fusion configuration for [`HybridVadState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SileroGateConfig {
    /// Probability required to trigger speech when not active (default `0.45`).
    pub speech_threshold: f32,
    /// Probability above which speech stays open while active (default `0.30`).
    pub silence_threshold: f32,
    /// How energy and Silero decisions are combined (default `SileroPrimary`).
    pub mode: HybridDecisionMode,
    /// Whether energy-based steady-noise escape stays enabled while Silero
    /// probabilities are actively driving frames (default `false`).
    pub noise_escape_with_silero: bool,
}

impl Default for SileroGateConfig {
    fn default() -> Self {
        Self {
            speech_threshold: DEFAULT_SILERO_SPEECH_THRESHOLD,
            silence_threshold: DEFAULT_SILERO_SILENCE_THRESHOLD,
            mode: HybridDecisionMode::SileroPrimary,
            noise_escape_with_silero: false,
        }
    }
}

impl SileroGateConfig {
    /// Creates a Silero config deriving `silence_threshold = speech_threshold * 2/3`,
    /// matching `skystrike-voice`'s `HybridVoiceDetector::attach_silero`.
    pub fn with_speech_threshold(speech_threshold: f32) -> Self {
        let clamped = speech_threshold.clamp(0.01, 1.0);
        Self {
            speech_threshold: clamped,
            silence_threshold: clamped * (2.0 / 3.0),
            ..Self::default()
        }
    }

    /// Validates that both thresholds are finite, in `[0.0, 1.0]`, and ordered.
    pub fn validate(&self) -> Result<(), VadConfigError> {
        if !self.speech_threshold.is_finite()
            || !self.silence_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.speech_threshold)
            || !(0.0..=1.0).contains(&self.silence_threshold)
            || self.silence_threshold > self.speech_threshold
        {
            return Err(VadConfigError::InvalidSileroThresholds);
        }
        Ok(())
    }
}

/// Hybrid energy + Silero VAD state machine.
///
/// Wraps [`EnergyVad`] with Silero probability hysteresis, configurable fusion
/// modes ([`HybridDecisionMode`]), VU meter telemetry, and fail-safe discard on
/// non-finite (`NaN`/`inf`) Silero inference scores.
#[derive(Debug, Clone)]
pub struct HybridVadState {
    energy: EnergyVad,
    silero: SileroGateConfig,
    last_neural_prob: f32,
    inference_failed: bool,
}

impl Default for HybridVadState {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE_HZ)
    }
}

impl HybridVadState {
    /// Creates a new hybrid VAD state machine with Freefall + Silero defaults.
    pub fn new(rate: u32) -> Self {
        Self::from_configs(
            EnergyVadConfig::with_rate(rate),
            SileroGateConfig::default(),
        )
    }

    /// Creates a new hybrid VAD state machine from explicit configs.
    pub fn from_configs(energy_cfg: EnergyVadConfig, silero_cfg: SileroGateConfig) -> Self {
        Self {
            energy: EnergyVad::from_config(energy_cfg),
            silero: silero_cfg,
            last_neural_prob: 0.0,
            inference_failed: false,
        }
    }

    /// Validates both configs before constructing a [`HybridVadState`].
    pub fn try_from_configs(
        energy_cfg: EnergyVadConfig,
        silero_cfg: SileroGateConfig,
    ) -> Result<Self, VadConfigError> {
        energy_cfg.validate()?;
        silero_cfg.validate()?;
        Ok(Self::from_configs(energy_cfg, silero_cfg))
    }

    /// Inner [`EnergyVad`] reference.
    pub fn energy(&self) -> &EnergyVad {
        &self.energy
    }

    /// Current Silero fusion configuration.
    pub fn silero_config(&self) -> &SileroGateConfig {
        &self.silero
    }

    /// Updates the fusion mode without clearing state.
    pub fn set_mode(&mut self, mode: HybridDecisionMode) {
        self.silero.mode = mode;
    }

    /// Updates Silero onset/offset hysteresis thresholds.
    pub fn set_silero_thresholds(
        &mut self,
        speech_threshold: f32,
        silence_threshold: f32,
    ) -> Result<(), VadConfigError> {
        let candidate = SileroGateConfig {
            speech_threshold,
            silence_threshold,
            ..self.silero
        };
        candidate.validate()?;
        self.silero = candidate;
        Ok(())
    }

    /// Clamped `[0.0, 1.0]` probability from the last valid Silero frame.
    pub fn last_neural_prob(&self) -> f32 {
        self.last_neural_prob
    }

    /// Whether the most recent Silero frame reported a non-finite failure.
    pub fn inference_failed(&self) -> bool {
        self.inference_failed
    }

    /// Current adaptive room noise floor in dBFS.
    pub fn noise_db(&self) -> f64 {
        self.energy.noise_db()
    }

    /// Overrides the adaptive room noise floor in dBFS.
    pub fn set_noise_db(&mut self, noise_db: f64) {
        self.energy.set_noise_db(noise_db);
    }

    /// RMS dBFS of the last processed chunk.
    pub fn last_db(&self) -> f64 {
        self.energy.last_db()
    }

    /// Normalized `[0.0, 1.0]` VU meter level of the last processed chunk.
    pub fn last_vu_level(&self) -> f32 {
        self.energy.last_vu_level()
    }

    /// Whether an utterance is currently open.
    pub fn is_active(&self) -> bool {
        self.energy.is_active()
    }

    /// Current state machine phase.
    pub fn state(&self) -> VadState {
        self.energy.state()
    }

    /// Stream timestamp in seconds.
    pub fn current_time_s(&self) -> f64 {
        self.energy.current_time_s()
    }

    /// Reason the most recent utterance closed, if any.
    pub fn last_end_reason(&self) -> Option<VadEndReason> {
        self.energy.last_end_reason()
    }

    /// Open utterance bytes (pre-roll included), or empty when inactive.
    pub fn utterance(&self) -> &[u8] {
        self.energy.utterance()
    }

    /// Feeds PCM16 bytes using energy-only gating (no Silero score available).
    pub fn feed(&mut self, pcm: &[u8], emit_speech: bool) -> Vec<VadEvent> {
        self.feed_with_silero(pcm, None, emit_speech)
    }

    /// Feeds signed PCM16 samples using energy-only gating.
    pub fn feed_i16(&mut self, samples: &[i16], emit_speech: bool) -> Vec<VadEvent> {
        self.feed_i16_with_silero(samples, None, emit_speech)
    }

    /// Feeds signed PCM16 samples with an optional Silero speech probability.
    pub fn feed_i16_with_silero(
        &mut self,
        samples: &[i16],
        silero_prob: Option<f32>,
        emit_speech: bool,
    ) -> Vec<VadEvent> {
        if samples.is_empty() {
            return Vec::new();
        }
        let bytes = samples_to_le_bytes(samples);
        self.feed_with_silero(&bytes, silero_prob, emit_speech)
    }

    /// Feeds little-endian PCM16 bytes with an optional Silero speech probability.
    ///
    /// If `silero_prob` is `Some(p)` where `p` is non-finite (`NaN`/`±inf`) and
    /// the mode consumes Silero scores, the incomplete utterance is discarded
    /// without emitting `End` so broken inference never fabricates silence.
    pub fn feed_with_silero(
        &mut self,
        pcm: &[u8],
        silero_prob: Option<f32>,
        emit_speech: bool,
    ) -> Vec<VadEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }

        let db = rms_dbfs(pcm);
        let energy_voiced = db > self.energy.effective_threshold_db();

        let (voiced, track_steady) = match (self.silero.mode, silero_prob) {
            (HybridDecisionMode::EnergyOnly, _) | (_, None) => (energy_voiced, true),
            (mode, Some(prob)) => {
                if !prob.is_finite() {
                    let samples = (pcm.len() / 2) as u64;
                    self.energy.total_samples = self.energy.total_samples.saturating_add(samples);
                    self.energy.last_db = db;
                    self.inference_failed = true;
                    self.last_neural_prob = 0.0;
                    self.energy.abort_utterance();
                    return Vec::new();
                }
                self.inference_failed = false;
                let clamped = prob.clamp(0.0, 1.0);
                self.last_neural_prob = clamped;
                let silero_voiced = if self.energy.is_active() {
                    clamped > self.silero.silence_threshold
                } else {
                    clamped >= self.silero.speech_threshold
                };
                let fused = match mode {
                    HybridDecisionMode::SileroPrimary => silero_voiced,
                    HybridDecisionMode::EnergyAndSilero => energy_voiced && silero_voiced,
                    HybridDecisionMode::EnergyOrSilero => energy_voiced || silero_voiced,
                    HybridDecisionMode::EnergyOnly => energy_voiced,
                };
                (fused, self.silero.noise_escape_with_silero)
            }
        };

        self.energy.step(pcm, db, voiced, track_steady, emit_speech)
    }

    /// Closes an open, non-empty utterance immediately.
    pub fn flush(&mut self) -> Option<VadEvent> {
        self.energy.flush()
    }

    /// Resets both the energy state machine and Silero tracking telemetry.
    pub fn reset(&mut self) {
        self.energy.reset();
        self.last_neural_prob = 0.0;
        self.inference_failed = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_pcm_bytes(sample: i16, count: usize) -> Vec<u8> {
        samples_to_le_bytes(&vec![sample; count])
    }

    fn ms_samples(rate: u32, ms: u32) -> usize {
        ((rate as u64) * (ms as u64) / 1000) as usize
    }

    #[test]
    fn rms_dbfs_handles_empty_silence_odd_byte_and_full_scale() {
        assert_eq!(rms_dbfs(&[]), MIN_DBFS);
        assert_eq!(rms_dbfs(&[0x7f]), MIN_DBFS);
        assert_eq!(rms_dbfs(&[0u8; 64]), MIN_DBFS);
        assert_eq!(rms_dbfs_i16(&[]), MIN_DBFS);
        assert_eq!(rms_dbfs_i16(&[0; 32]), MIN_DBFS);

        // Full-scale negative rail must not overflow and equals 0.0 dBFS.
        let full = rms_dbfs_i16(&[i16::MIN; 16]);
        assert!((full - 0.0).abs() < 1e-9, "expected 0 dBFS, got {full}");

        // Trailing odd byte is ignored so result matches even-length buffer.
        let even = constant_pcm_bytes(8_000, 100);
        let mut odd = even.clone();
        odd.push(0xfe);
        assert!((rms_dbfs(&even) - rms_dbfs(&odd)).abs() < 1e-12);

        // Half-scale (~ -6.02 dBFS).
        let half = rms_dbfs_i16(&[16_384; 100]);
        assert!((half + 6.020_599_9).abs() < 1e-3, "got {half}");
    }

    #[test]
    fn config_validation_rejects_bad_parameters() {
        assert_eq!(
            EnergyVadConfig {
                rate: 0,
                ..Default::default()
            }
            .validate(),
            Err(VadConfigError::ZeroSampleRate)
        );
        assert_eq!(
            EnergyVadConfig {
                max_utterance_s: 0.0,
                ..Default::default()
            }
            .validate(),
            Err(VadConfigError::InvalidMaxUtterance)
        );
        assert_eq!(
            EnergyVadConfig {
                margin_db: -1.0,
                ..Default::default()
            }
            .validate(),
            Err(VadConfigError::InvalidDbParameter)
        );
        assert_eq!(
            SileroGateConfig {
                speech_threshold: 0.3,
                silence_threshold: 0.5,
                ..Default::default()
            }
            .validate(),
            Err(VadConfigError::InvalidSileroThresholds)
        );
        assert_eq!(
            SileroGateConfig {
                speech_threshold: f32::NAN,
                silence_threshold: 0.2,
                ..Default::default()
            }
            .validate(),
            Err(VadConfigError::InvalidSileroThresholds)
        );
    }

    #[test]
    fn energy_vad_onset_preroll_hangover_and_emit_speech_flag() {
        let mut vad = EnergyVad::new(16_000);
        let quiet = constant_pcm_bytes(10, ms_samples(16_000, 30));
        let loud = constant_pcm_bytes(8_000, ms_samples(16_000, 30));

        // 12 quiet chunks (only last 10 retained in pre-roll).
        for _ in 0..12 {
            assert!(vad.feed(&quiet, true).is_empty());
        }
        assert_eq!(vad.state(), VadState::Idle);
        // Noise floor adapts downward from -60 dBFS toward quiet chunk level (~ -70 dBFS).
        assert!(vad.noise_db() < -60.0);

        // 2 loud chunks = 60 ms -> Onset, not yet active (start_ms = 90 ms).
        assert!(vad.feed(&loud, true).is_empty());
        assert_eq!(vad.state(), VadState::Onset);
        assert!(vad.feed(&loud, true).is_empty());
        assert_eq!(vad.state(), VadState::Onset);

        // 3rd loud chunk = 90 ms -> Start with 10-chunk pre-roll (7 quiet + 3 loud).
        let start_ev = vad.feed(&loud, true);
        assert_eq!(start_ev.len(), 1);
        assert_eq!(start_ev[0].kind, VadEventKind::Start);
        assert!(start_ev[0].pcm.is_empty());
        assert_eq!(vad.state(), VadState::Active);
        assert_eq!(vad.utterance().len(), 10 * loud.len());

        // emit_speech = false skips growing snapshot.
        assert!(vad.feed(&loud, false).is_empty());

        // emit_speech = true emits Speech snapshot matching utterance().
        let snap = vad.feed(&loud, true);
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].kind, VadEventKind::Speech);
        assert_eq!(snap[0].pcm.as_slice(), vad.utterance());

        // 16 quiet chunks = 480 ms -> still open (hangover_ms = 500 ms).
        for _ in 0..16 {
            let ev = vad.feed(&quiet, false);
            assert!(ev.is_empty());
            assert!(vad.is_active());
        }

        // 17th quiet chunk = 510 ms -> closes with Hangover.
        let end_ev = vad.feed(&quiet, false);
        assert_eq!(end_ev.len(), 1);
        assert_eq!(end_ev[0].kind, VadEventKind::End);
        assert!(!end_ev[0].pcm.is_empty());
        assert!(!vad.is_active());
        assert_eq!(vad.state(), VadState::Idle);
        assert_eq!(vad.last_end_reason(), Some(VadEndReason::Hangover));
    }

    #[test]
    fn fractional_ms_chunks_accumulate_without_rounding_drift() {
        // 100 samples at 16 kHz = 6.25 ms. 90 ms = 1440 samples -> 15 chunks (1500 samples).
        let mut vad = EnergyVad::new(16_000);
        let chunk = constant_pcm_bytes(9_000, 100);
        for i in 1..=14 {
            assert!(
                vad.feed(&chunk, false).is_empty(),
                "should not open at chunk {i} ({} samples)",
                i * 100
            );
        }
        let start = vad.feed(&chunk, false);
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].kind, VadEventKind::Start);
    }

    #[test]
    fn steady_noise_escape_closes_utterance_and_raises_noise_floor() {
        let mut vad = EnergyVad::new(16_000);
        let speech = constant_pcm_bytes(16_000, ms_samples(16_000, 30)); // ~ -6.2 dBFS
        // Fan hum > 10 dB below peak (~ -26.2 dBFS), well above -45 dBFS min_db.
        let fan = constant_pcm_bytes(1_600, ms_samples(16_000, 30));
        let fan_db = rms_dbfs(&fan);

        // Open utterance with 120 ms of loud speech.
        for _ in 0..4 {
            let _ = vad.feed(&speech, false);
        }
        assert!(vad.is_active());

        // Steady fan for 720 ms (24 * 30 ms) stays open.
        for _ in 0..24 {
            assert!(vad.feed(&fan, false).is_empty());
        }
        assert!(vad.is_active());

        // 25th fan chunk (750 ms) triggers steady-noise escape and raises noise_db.
        let end_ev = vad.feed(&fan, false);
        assert_eq!(end_ev.len(), 1);
        assert_eq!(end_ev[0].kind, VadEventKind::End);
        assert!(!vad.is_active());
        assert_eq!(vad.last_end_reason(), Some(VadEndReason::NoiseEscape));
        assert!(
            vad.noise_db() >= fan_db - 1e-6,
            "expected noise_db ({}) >= fan_db ({fan_db})",
            vad.noise_db()
        );

        // The same fan alone can no longer reopen the utterance.
        for _ in 0..20 {
            assert!(vad.feed(&fan, false).is_empty());
        }
        assert!(!vad.is_active());
    }

    #[test]
    fn noise_escape_can_be_disabled_and_max_duration_closes_utterance() {
        let cfg = EnergyVadConfig {
            noise_escape_ms: 0,
            max_utterance_s: 0.6,
            ..Default::default()
        };
        let mut vad = EnergyVad::try_from_config(cfg).unwrap();
        let speech = constant_pcm_bytes(16_000, ms_samples(16_000, 30));
        let fan = constant_pcm_bytes(1_600, ms_samples(16_000, 30));

        for _ in 0..3 {
            let _ = vad.feed(&speech, false);
        }
        assert!(vad.is_active());

        let mut end_seen = false;
        for _ in 0..30 {
            let ev = vad.feed(&fan, false);
            if ev.iter().any(|e| e.kind == VadEventKind::End) {
                end_seen = true;
                break;
            }
        }
        assert!(end_seen);
        assert_eq!(vad.last_end_reason(), Some(VadEndReason::MaxDuration));
    }

    #[test]
    fn flush_emits_end_only_when_active_and_non_empty() {
        let mut vad = EnergyVad::new(16_000);
        assert!(vad.flush().is_none());

        let speech = constant_pcm_bytes(10_000, ms_samples(16_000, 30));
        for _ in 0..4 {
            let _ = vad.feed(&speech, false);
        }
        assert!(vad.is_active());

        let flushed = vad.flush().expect("active utterance should flush");
        assert_eq!(flushed.kind, VadEventKind::End);
        assert!(!flushed.pcm.is_empty());
        assert!(!vad.is_active());
        assert_eq!(vad.last_end_reason(), Some(VadEndReason::Flushed));
        assert!(vad.flush().is_none());
    }

    #[test]
    fn silero_primary_overrides_energy_with_hysteresis_and_handles_nan() {
        let mut hybrid = HybridVadState::new(16_000);
        let loud = vec![20_000i16; ms_samples(16_000, 30)];
        let soft = vec![1i16; ms_samples(16_000, 30)];

        // Loud non-speech rejected by Silero (< 0.45).
        for _ in 0..10 {
            assert!(
                hybrid
                    .feed_i16_with_silero(&loud, Some(0.40), false)
                    .is_empty()
            );
        }
        assert!(!hybrid.is_active());

        // Soft speech accepted by Silero (>= 0.45): 3 * 30 ms = 90 ms.
        assert!(
            hybrid
                .feed_i16_with_silero(&soft, Some(0.90), false)
                .is_empty()
        );
        assert!(
            hybrid
                .feed_i16_with_silero(&soft, Some(0.90), false)
                .is_empty()
        );
        let start = hybrid.feed_i16_with_silero(&soft, Some(0.90), false);
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].kind, VadEventKind::Start);
        assert!(hybrid.is_active());

        // Hysteresis keeps utterance open while prob > 0.30.
        for _ in 0..25 {
            assert!(
                hybrid
                    .feed_i16_with_silero(&soft, Some(0.35), false)
                    .is_empty()
            );
        }
        assert!(hybrid.is_active());

        // Non-finite inference score discards incomplete utterance without emitting End.
        let failed = hybrid.feed_i16_with_silero(&loud, Some(f32::NAN), false);
        assert!(failed.is_empty());
        assert!(hybrid.inference_failed());
        assert!(!hybrid.is_active());
        assert_eq!(hybrid.last_neural_prob(), 0.0);

        // Next valid frame recovers cleanly and starts from Idle.
        let recovery = hybrid.feed_i16_with_silero(&soft, Some(0.95), false);
        assert!(recovery.is_empty());
        assert!(!hybrid.inference_failed());
        assert_eq!(hybrid.state(), VadState::Onset);

        // Complete onset + 510 ms of Silero silence over loud audio -> closes with End.
        let _ = hybrid.feed_i16_with_silero(&soft, Some(0.95), false);
        let start2 = hybrid.feed_i16_with_silero(&soft, Some(0.95), false);
        assert_eq!(start2[0].kind, VadEventKind::Start);

        let mut ended = false;
        for _ in 0..17 {
            let ev = hybrid.feed_i16_with_silero(&loud, Some(0.30), false);
            if ev.iter().any(|e| e.kind == VadEventKind::End) {
                ended = true;
            }
        }
        assert!(ended);
        assert!(!hybrid.is_active());
        assert_eq!(hybrid.last_end_reason(), Some(VadEndReason::Hangover));
    }

    #[test]
    fn hybrid_and_and_or_fusion_modes_behave_as_configured() {
        let loud = vec![12_000i16; ms_samples(16_000, 30)];
        let soft = vec![5i16; ms_samples(16_000, 30)];

        // EnergyAndSilero rejects loud non-speech and soft neural false positives.
        let mut and_vad = HybridVadState::from_configs(
            EnergyVadConfig::default(),
            SileroGateConfig {
                mode: HybridDecisionMode::EnergyAndSilero,
                ..Default::default()
            },
        );
        for _ in 0..5 {
            assert!(
                and_vad
                    .feed_i16_with_silero(&loud, Some(0.10), false)
                    .is_empty()
            );
            assert!(
                and_vad
                    .feed_i16_with_silero(&soft, Some(0.99), false)
                    .is_empty()
            );
        }
        assert!(!and_vad.is_active());
        for _ in 0..3 {
            let _ = and_vad.feed_i16_with_silero(&loud, Some(0.90), false);
        }
        assert!(and_vad.is_active());

        // EnergyOrSilero opens on loud audio even when Silero is low.
        let mut or_vad = HybridVadState::from_configs(
            EnergyVadConfig::default(),
            SileroGateConfig {
                mode: HybridDecisionMode::EnergyOrSilero,
                ..Default::default()
            },
        );
        for _ in 0..3 {
            let _ = or_vad.feed_i16_with_silero(&loud, Some(0.05), false);
        }
        assert!(or_vad.is_active());
    }

    #[test]
    fn reset_restores_initial_state_and_vu_tracks_level() {
        let mut hybrid = HybridVadState::new(16_000);
        let speech = vec![10_000i16; ms_samples(16_000, 30)];
        let _ = hybrid.feed_i16_with_silero(&speech, Some(0.85), false);
        assert!(hybrid.last_vu_level() > 0.7);
        assert!(hybrid.last_neural_prob() > 0.8);

        hybrid.reset();
        assert!(!hybrid.is_active());
        assert_eq!(hybrid.state(), VadState::Idle);
        assert_eq!(hybrid.last_neural_prob(), 0.0);
        assert_eq!(hybrid.last_db(), MIN_DBFS);
        assert_eq!(hybrid.last_vu_level(), 0.0);
        assert_eq!(hybrid.noise_db(), DEFAULT_NOISE_DB);
        assert_eq!(hybrid.current_time_s(), 0.0);
    }
}
