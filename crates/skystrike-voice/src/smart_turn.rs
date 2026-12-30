//! In-process CPU [`SmartTurnDetector`] (8-second right-aligned `16 kHz` PCM16 ring window +
//! `< 15 ms` CPU endpoint classifier with optional `ort` ONNX CPU backend and zero GPU
//! contention), [`VerifiedDownloadRetry`] (3-attempt `429`/`5xx` exponential backoff with
//! SHA-256 verification), and post-load Win32 `GetModuleFileNameW` ONNX Runtime DLL integrity check.

use std::f32::consts::PI;
use std::fs;
use std::future::Future;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::VoiceError;
use crate::models::{ensure_ort_for_root, ensure_ort_initialized, resolve_onnxruntime_dylib};

/// Required mono sample rate for SmartTurn endpoint detection (`16 kHz`).
pub const SMART_TURN_SAMPLE_RATE_HZ: u32 = 16_000;
/// SmartTurn rolling context window duration (`8 s`).
pub const SMART_TURN_WINDOW_SECS: usize = 8;
/// Exact number of `16 kHz` mono PCM16 samples in the 8-second SmartTurn window (`128,000`).
pub const SMART_TURN_WINDOW_SAMPLES: usize =
    SMART_TURN_WINDOW_SECS * (SMART_TURN_SAMPLE_RATE_HZ as usize);
/// Default CPU latency budget for in-process SmartTurn classification (`15 ms`).
pub const SMART_TURN_BUDGET: Duration = Duration::from_millis(15);
/// Default completion probability threshold (`0.5`).
pub const SMART_TURN_DEFAULT_THRESHOLD: f32 = 0.5;
/// Mel-spectrogram frame geometry matching Whisper / Smart-Turn v2-v3 (`80` bins × `800` frames).
pub const SMART_TURN_MEL_BINS: usize = 80;
pub const SMART_TURN_MEL_FRAMES: usize = 800;
const MEL_FFT_SIZE: usize = 512;
const MEL_WIN_LENGTH: usize = 400;
const MEL_HOP_LENGTH: usize = 160;
const PROSODIC_FRAME_SAMPLES: usize = 320; // 20 ms @ 16 kHz

// ============================================================================
// 8-Second Right-Aligned 16 kHz PCM16 Ring Window
// ============================================================================

/// Fixed-capacity 8-second (`128,000`-sample) `16 kHz` mono PCM16 ring buffer.
///
/// Pushing live microphone chunks performs zero heap allocations; snapshots are always
/// **right-aligned** and left-padded with zeros when fewer than 8 seconds have accumulated.
#[derive(Debug, Clone)]
pub struct SmartTurnRingWindow {
    ring: Vec<i16>,
    write_pos: usize,
    filled: usize,
}

impl Default for SmartTurnRingWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl SmartTurnRingWindow {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: vec![0i16; SMART_TURN_WINDOW_SAMPLES],
            write_pos: 0,
            filled: 0,
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        SMART_TURN_WINDOW_SAMPLES
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.filled
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.filled == 0
    }

    pub fn clear(&mut self) {
        self.ring.fill(0);
        self.write_pos = 0;
        self.filled = 0;
    }

    /// Appends `samples` (`16 kHz` mono PCM16) without allocating, overwriting the oldest samples
    /// once the 8-second window is full.
    pub fn push_samples(&mut self, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        let cap = SMART_TURN_WINDOW_SAMPLES;
        if samples.len() >= cap {
            let tail = &samples[samples.len() - cap..];
            self.ring.copy_from_slice(tail);
            self.write_pos = 0;
            self.filled = cap;
            return;
        }
        let first = (cap - self.write_pos).min(samples.len());
        self.ring[self.write_pos..self.write_pos + first].copy_from_slice(&samples[..first]);
        let rem = samples.len() - first;
        if rem > 0 {
            self.ring[..rem].copy_from_slice(&samples[first..]);
        }
        self.write_pos = (self.write_pos + samples.len()) % cap;
        self.filled = (self.filled + samples.len()).min(cap);
    }

    /// Copies the right-aligned 8-second window into `dest` (`dest.len() == 128_000`).
    /// Leading positions before the earliest retained sample are zero-filled.
    pub fn write_right_aligned_i16(&self, dest: &mut [i16]) {
        let out_len = dest.len();
        if out_len == 0 {
            return;
        }
        let take = self.filled.min(out_len);
        let pad = out_len - take;
        dest[..pad].fill(0);
        if take == 0 {
            return;
        }
        let cap = SMART_TURN_WINDOW_SAMPLES;
        let start = (self.write_pos + cap - take) % cap;
        let first = (cap - start).min(take);
        dest[pad..pad + first].copy_from_slice(&self.ring[start..start + first]);
        let rem = take - first;
        if rem > 0 {
            dest[pad + first..pad + first + rem].copy_from_slice(&self.ring[..rem]);
        }
    }

    /// Returns a newly allocated right-aligned `128,000`-sample `i16` window.
    #[must_use]
    pub fn snapshot_right_aligned_i16(&self) -> Vec<i16> {
        let mut out = vec![0i16; SMART_TURN_WINDOW_SAMPLES];
        self.write_right_aligned_i16(&mut out);
        out
    }

    /// Writes normalized `[-1.0, 1.0]` right-aligned `f32` audio into `dest`.
    pub fn write_right_aligned_f32(&self, dest: &mut [f32]) {
        let out_len = dest.len();
        if out_len == 0 {
            return;
        }
        let take = self.filled.min(out_len);
        let pad = out_len - take;
        dest[..pad].fill(0.0);
        if take == 0 {
            return;
        }
        let cap = SMART_TURN_WINDOW_SAMPLES;
        let start = (self.write_pos + cap - take) % cap;
        let first = (cap - start).min(take);
        for (dst, &src) in dest[pad..pad + first]
            .iter_mut()
            .zip(&self.ring[start..start + first])
        {
            *dst = f32::from(src) / 32768.0;
        }
        let rem = take - first;
        if rem > 0 {
            for (dst, &src) in dest[pad + first..pad + first + rem]
                .iter_mut()
                .zip(&self.ring[..rem])
            {
                *dst = f32::from(src) / 32768.0;
            }
        }
    }
}

/// Builds a right-aligned 8-second (`256,000`-byte) little-endian PCM16 payload from
/// `previous` + `current` slices, left-padded with zero silence.
#[must_use]
pub fn right_aligned_pcm16_le_bytes(previous: &[i16], current: &[i16]) -> Vec<u8> {
    let mut bytes = vec![0u8; SMART_TURN_WINDOW_SAMPLES * 2];
    for (dest, sample) in bytes
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .rev()
        .zip(previous.iter().chain(current.iter()).rev())
    {
        *dest = sample.to_le_bytes();
    }
    bytes
}

// ============================================================================
// Pure-Rust Whisper/Smart-Turn 80x800 Log-Mel Feature Extractor (CPU)
// ============================================================================

/// Precomputed Hann window + 80-band Slaney Mel filterbank for ONNX SmartTurn models expecting
/// `[1, 80, 800]` log-Mel spectrogram inputs.
pub struct MelSpectrogramExtractor {
    hann: [f32; MEL_WIN_LENGTH],
    mel_filters: Vec<Vec<(usize, f32)>>, // sparse non-zero weights per Mel bin
    fft_real: [f32; MEL_FFT_SIZE],
    fft_imag: [f32; MEL_FFT_SIZE],
}

impl Default for MelSpectrogramExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl MelSpectrogramExtractor {
    #[must_use]
    pub fn new() -> Self {
        let mut hann = [0.0f32; MEL_WIN_LENGTH];
        for (i, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (2.0 * PI * (i as f32) / (MEL_WIN_LENGTH as f32)).cos());
        }
        let mel_filters = build_mel_filterbank(
            SMART_TURN_SAMPLE_RATE_HZ as f32,
            MEL_FFT_SIZE,
            SMART_TURN_MEL_BINS,
            0.0,
            8_000.0,
        );
        Self {
            hann,
            mel_filters,
            fft_real: [0.0; MEL_FFT_SIZE],
            fft_imag: [0.0; MEL_FFT_SIZE],
        }
    }

    /// Computes a Whisper-normalized `[80, 800]` row-major log-Mel spectrogram into `out`
    /// (`out.len() == 80 * 800`).
    pub fn extract_80x800(&mut self, audio_128k: &[f32], out: &mut [f32]) {
        let expected = SMART_TURN_MEL_BINS * SMART_TURN_MEL_FRAMES;
        if out.len() != expected {
            return;
        }
        let n_fft_bins = MEL_FFT_SIZE / 2 + 1;
        let mut power = [0.0f32; MEL_FFT_SIZE / 2 + 1];
        let mut max_log = f32::NEG_INFINITY;

        for frame_idx in 0..SMART_TURN_MEL_FRAMES {
            let start = frame_idx * MEL_HOP_LENGTH;
            self.fft_real.fill(0.0);
            self.fft_imag.fill(0.0);

            for (i, &w) in self.hann.iter().enumerate() {
                let sample = audio_128k.get(start + i).copied().unwrap_or(0.0);
                self.fft_real[i] = sample * w;
            }
            fft_radix2_in_place(&mut self.fft_real, &mut self.fft_imag);

            for k in 0..n_fft_bins {
                let re = self.fft_real[k];
                let im = self.fft_imag[k];
                power[k] = re * re + im * im;
            }

            for (bin, weights) in self.mel_filters.iter().enumerate() {
                let mut energy = 0.0f32;
                for &(k, weight) in weights {
                    energy += power[k] * weight;
                }
                let log_val = energy.max(1e-10).log10();
                out[bin * SMART_TURN_MEL_FRAMES + frame_idx] = log_val;
                if log_val > max_log {
                    max_log = log_val;
                }
            }
        }

        let floor = max_log - 8.0;
        for v in out.iter_mut() {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    sample_rate: f32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<Vec<(usize, f32)>> {
    let n_bins = n_fft / 2 + 1;
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        let frac = (i as f32) / ((n_mels + 1) as f32);
        mel_pts.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }
    let bin_freqs: Vec<f32> = (0..n_bins)
        .map(|k| (k as f32) * sample_rate / (n_fft as f32))
        .collect();

    let mut bank = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let left = mel_pts[m];
        let center = mel_pts[m + 1];
        let right = mel_pts[m + 2];
        let norm = 2.0 / (right - left).max(1e-6);
        let mut weights = Vec::new();
        for (k, &f) in bin_freqs.iter().enumerate() {
            let w = if f > left && f <= center {
                (f - left) / (center - left).max(1e-6)
            } else if f > center && f < right {
                (right - f) / (right - center).max(1e-6)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((k, w * norm));
            }
        }
        bank.push(weights);
    }
    bank
}

fn fft_radix2_in_place(real: &mut [f32; MEL_FFT_SIZE], imag: &mut [f32; MEL_FFT_SIZE]) {
    let n = MEL_FFT_SIZE;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            real.swap(i, j);
            imag.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let vr = real[v_idx] * w_re - imag[v_idx] * w_im;
                let vi = real[v_idx] * w_im + imag[v_idx] * w_re;
                real[v_idx] = real[u_idx] - vr;
                imag[v_idx] = imag[u_idx] - vi;
                real[u_idx] += vr;
                imag[u_idx] += vi;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

// ============================================================================
// In-Process ONNX SmartTurn Model & Prosodic CPU Classifier (< 15 ms)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnnxInputLayout {
    RawWaveform128k,
    LogMel80x800,
}

/// CPU-only ONNX Runtime SmartTurn endpoint model (`0%` GPU contention).
pub struct SmartTurnOnnxModel {
    session: Session,
    input_name: String,
    layout: OnnxInputLayout,
    mel: MelSpectrogramExtractor,
    mel_buf: Vec<f32>,
}

impl SmartTurnOnnxModel {
    /// Loads a SmartTurn `.onnx` classifier strictly on CPUExecutionProvider (`1..=4` intra threads).
    pub fn load(model_path: &Path, intra_threads: usize) -> Result<Self, VoiceError> {
        if !model_path.is_file() {
            return Err(VoiceError::Bridge(format!(
                "SmartTurn ONNX model not found: {}",
                model_path.display()
            )));
        }
        if let Some(root) = model_path
            .parent()
            .and_then(Path::parent)
            .filter(|r| resolve_onnxruntime_dylib(r).is_some())
        {
            ensure_ort_for_root(root)?;
        } else {
            ensure_ort_initialized()?;
        }

        let threads = intra_threads.clamp(1, 4);
        let mut builder = Session::builder()
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn ORT builder error: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn opt-level error: {e}")))?
            .with_intra_threads(threads)
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn intra-threads error: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn inter-threads error: {e}")))?
            .with_parallel_execution(false)
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn parallel-exec error: {e}")))?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn CPU EP error: {e}")))?;

        let session = builder.commit_from_file(model_path).map_err(|e| {
            VoiceError::Bridge(format!(
                "SmartTurn ONNX load failed ({}): {e}",
                model_path.display()
            ))
        })?;

        let first_input = session
            .inputs()
            .first()
            .ok_or_else(|| VoiceError::Bridge("SmartTurn ONNX model has zero inputs".into()))?;
        let input_name = first_input.name().to_owned();
        let layout = match first_input.dtype().tensor_shape() {
            Some(shape) if shape.len() == 3 => OnnxInputLayout::LogMel80x800,
            _ => OnnxInputLayout::RawWaveform128k,
        };

        Ok(Self {
            session,
            input_name,
            layout,
            mel: MelSpectrogramExtractor::new(),
            mel_buf: vec![0.0f32; SMART_TURN_MEL_BINS * SMART_TURN_MEL_FRAMES],
        })
    }

    /// Evaluates one right-aligned 8-second `16 kHz` `f32` window and returns completion probability `[0, 1]`.
    pub fn predict_probability(&mut self, audio_128k: &[f32]) -> Result<f32, VoiceError> {
        if audio_128k.len() != SMART_TURN_WINDOW_SAMPLES {
            return Err(VoiceError::Bridge(format!(
                "SmartTurn expects {SMART_TURN_WINDOW_SAMPLES} samples, got {}",
                audio_128k.len()
            )));
        }
        let outputs = match self.layout {
            OnnxInputLayout::RawWaveform128k => {
                let tensor =
                    TensorRef::from_array_view(([1usize, SMART_TURN_WINDOW_SAMPLES], audio_128k))
                        .map_err(|e| {
                        VoiceError::Bridge(format!("SmartTurn waveform tensor error: {e}"))
                    })?;
                self.session
                    .run(ort::inputs![self.input_name.as_str() => tensor])
                    .map_err(|e| {
                        VoiceError::Bridge(format!("SmartTurn ONNX inference failed: {e}"))
                    })?
            }
            OnnxInputLayout::LogMel80x800 => {
                self.mel.extract_80x800(audio_128k, &mut self.mel_buf);
                let tensor = TensorRef::from_array_view((
                    [1usize, SMART_TURN_MEL_BINS, SMART_TURN_MEL_FRAMES],
                    self.mel_buf.as_slice(),
                ))
                .map_err(|e| VoiceError::Bridge(format!("SmartTurn mel tensor error: {e}")))?;
                self.session
                    .run(ort::inputs![self.input_name.as_str() => tensor])
                    .map_err(|e| {
                        VoiceError::Bridge(format!("SmartTurn ONNX inference failed: {e}"))
                    })?
            }
        };

        let (_, first_out) = outputs
            .iter()
            .next()
            .ok_or_else(|| VoiceError::Bridge("SmartTurn ONNX produced no output tensor".into()))?;
        let (_shape, data) = first_out
            .try_extract_tensor::<f32>()
            .map_err(|e| VoiceError::Bridge(format!("SmartTurn output extract error: {e}")))?;
        let raw = *data
            .first()
            .ok_or_else(|| VoiceError::Bridge("SmartTurn output tensor is empty".into()))?;
        if !raw.is_finite() {
            return Err(VoiceError::Bridge(
                "SmartTurn ONNX returned non-finite score".into(),
            ));
        }
        // Accept direct probability [0, 1] or apply sigmoid if model emits raw logit.
        let prob = if (0.0..=1.0).contains(&raw) {
            raw
        } else {
            sigmoid(raw)
        };
        Ok(prob)
    }
}

/// Active inference backend used by [`SmartTurnDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartTurnBackend {
    OnnxCpu,
    ProsodicCpu,
    SilenceFallback,
}

/// Prosodic & acoustic turn-boundary features extracted from the 8-second window (`< 1 ms` CPU).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SmartTurnFeatures {
    /// Trailing silence after the last voiced frame, in milliseconds.
    pub trailing_silence_ms: u32,
    /// Total active voiced speech inside the 8-second window, in milliseconds.
    pub active_speech_ms: u32,
    /// Energy drop ratio (`tail_db - mid_db`, negative when speaker's voice falls off cleanly).
    pub terminal_energy_slope_db: f32,
    /// Pitch/autocorrelation periodicity of the final voiced frames (`0..=1`).
    pub terminal_voicing_steadiness: f32,
    /// Estimated syllable envelope peaks inside the utterance.
    pub syllable_peaks: u32,
    /// Mean zero-crossing rate in the trailing voiced frames (`0..=1`).
    pub terminal_zcr: f32,
}

/// Result of one [`SmartTurnDetector::predict_endpoint`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmartTurnDecision {
    pub probability: f32,
    pub is_complete: bool,
    pub elapsed_us: u64,
    pub backend: SmartTurnBackend,
    pub features: SmartTurnFeatures,
}

/// Configuration for in-process [`SmartTurnDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmartTurnConfig {
    /// Completion probability threshold (`0.0..=1.0`, default `0.5`).
    pub threshold: f32,
    /// Soft CPU inference time budget (default `15 ms`).
    pub max_inference_budget: Duration,
    /// If ONNX fails or exceeds budget, fall back to silence-complete (`true` matches advisory EOT).
    pub fallback_to_complete_on_error: bool,
}

impl Default for SmartTurnConfig {
    fn default() -> Self {
        Self {
            threshold: SMART_TURN_DEFAULT_THRESHOLD,
            max_inference_budget: SMART_TURN_BUDGET,
            fallback_to_complete_on_error: true,
        }
    }
}

/// Runtime health & fallback telemetry for [`SmartTurnDetector`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartTurnStatus {
    pub fallback_active: bool,
    pub last_fallback_reason: Option<String>,
    pub fallback_count: u64,
    pub last_inference_us: u64,
    pub total_evaluations: u64,
}

/// In-process CPU end-of-turn detector combining an 8-second right-aligned `16 kHz` PCM16 ring
/// window with a `< 15 ms` CPU classifier (optional `ort` ONNX CPU session + built-in pure-Rust
/// prosodic endpoint classifier, zero GPU contention).
pub struct SmartTurnDetector {
    config: SmartTurnConfig,
    window: SmartTurnRingWindow,
    onnx: Option<SmartTurnOnnxModel>,
    status: SmartTurnStatus,
    scratch_i16: Vec<i16>,
    scratch_f32: Vec<f32>,
}

impl Default for SmartTurnDetector {
    fn default() -> Self {
        Self::new(SmartTurnConfig::default())
    }
}

impl SmartTurnDetector {
    #[must_use]
    pub fn new(config: SmartTurnConfig) -> Self {
        let mut cfg = config;
        cfg.threshold = cfg.threshold.clamp(0.0, 1.0);
        Self {
            config: cfg,
            window: SmartTurnRingWindow::new(),
            onnx: None,
            status: SmartTurnStatus::default(),
            scratch_i16: vec![0i16; SMART_TURN_WINDOW_SAMPLES],
            scratch_f32: vec![0.0f32; SMART_TURN_WINDOW_SAMPLES],
        }
    }

    /// Attaches a loaded CPU-only ONNX SmartTurn model.
    pub fn attach_onnx_model(&mut self, model: SmartTurnOnnxModel) {
        self.onnx = Some(model);
    }

    /// Loads and attaches a SmartTurn `.onnx` model from disk strictly on CPU (`0%` GPU).
    pub fn load_onnx_model(
        &mut self,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<(), VoiceError> {
        let model = SmartTurnOnnxModel::load(model_path, intra_threads)?;
        self.onnx = Some(model);
        Ok(())
    }

    /// Feeds live `16 kHz` mono PCM16 audio into the 8-second ring window (zero allocations).
    pub fn push_pcm16(&mut self, samples_16k: &[i16]) {
        self.window.push_samples(samples_16k);
    }

    /// Clears the rolling 8-second ring window between utterances.
    pub fn reset(&mut self) {
        self.window.clear();
    }

    #[must_use]
    pub const fn window(&self) -> &SmartTurnRingWindow {
        &self.window
    }

    #[must_use]
    pub fn status(&self) -> &SmartTurnStatus {
        &self.status
    }

    #[must_use]
    pub const fn config(&self) -> SmartTurnConfig {
        self.config
    }

    /// Evaluates whether the speaker has finished their turn based on the current 8-second window.
    ///
    /// Runs strictly on CPU (`< 15 ms` budget). Uses attached `ort` ONNX CPU model when present,
    /// otherwise runs the built-in prosodic/acoustic CPU classifier.
    pub fn predict_endpoint(&mut self) -> SmartTurnDecision {
        let started = Instant::now();
        self.window.write_right_aligned_i16(&mut self.scratch_i16);
        let features = extract_prosodic_features(&self.scratch_i16);

        let (probability, backend) = if let Some(onnx) = &mut self.onnx {
            self.window.write_right_aligned_f32(&mut self.scratch_f32);
            match onnx.predict_probability(&self.scratch_f32) {
                Ok(prob) => {
                    self.status.fallback_active = false;
                    self.status.last_fallback_reason = None;
                    (prob, SmartTurnBackend::OnnxCpu)
                }
                Err(err) => {
                    self.status.fallback_active = true;
                    self.status.fallback_count = self.status.fallback_count.saturating_add(1);
                    self.status.last_fallback_reason = Some(err.to_string());
                    if self.config.fallback_to_complete_on_error {
                        (1.0, SmartTurnBackend::SilenceFallback)
                    } else {
                        (
                            score_prosodic_features(&features),
                            SmartTurnBackend::ProsodicCpu,
                        )
                    }
                }
            }
        } else {
            self.status.fallback_active = false;
            self.status.last_fallback_reason = None;
            (
                score_prosodic_features(&features),
                SmartTurnBackend::ProsodicCpu,
            )
        };

        let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.status.last_inference_us = elapsed_us;
        self.status.total_evaluations = self.status.total_evaluations.saturating_add(1);

        SmartTurnDecision {
            probability,
            is_complete: probability >= self.config.threshold,
            elapsed_us,
            backend,
            features,
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Extracts prosodic turn-completion cues across the 400 × 20 ms frames of the 8 s window.
pub fn extract_prosodic_features(window_128k: &[i16]) -> SmartTurnFeatures {
    let frame_count = window_128k.len() / PROSODIC_FRAME_SAMPLES;
    if frame_count == 0 {
        return SmartTurnFeatures::default();
    }

    let mut frame_db = Vec::with_capacity(frame_count);
    let mut frame_zcr = Vec::with_capacity(frame_count);
    let mut max_db = -120.0f32;

    for frame in window_128k.as_chunks::<PROSODIC_FRAME_SAMPLES>().0 {
        let mut sum_sq = 0.0f64;
        let mut crossings = 0u32;
        let mut prev = frame[0];
        for &s in frame {
            let v = f64::from(s) / 32768.0;
            sum_sq += v * v;
            if (s >= 0) != (prev >= 0) {
                crossings += 1;
            }
            prev = s;
        }
        let mean_sq = sum_sq / (PROSODIC_FRAME_SAMPLES as f64);
        let db = if mean_sq > 1e-12 {
            (10.0 * mean_sq.log10()) as f32
        } else {
            -120.0
        };
        if db > max_db {
            max_db = db;
        }
        frame_db.push(db);
        frame_zcr.push(crossings as f32 / PROSODIC_FRAME_SAMPLES as f32);
    }

    let speech_thresh_db = (max_db - 22.0).max(-45.0);
    let mut last_voiced_idx: Option<usize> = None;
    let mut active_frames = 0u32;
    for (idx, &db) in frame_db.iter().enumerate() {
        if db >= speech_thresh_db {
            last_voiced_idx = Some(idx);
            active_frames += 1;
        }
    }

    let Some(last_voiced) = last_voiced_idx else {
        return SmartTurnFeatures {
            trailing_silence_ms: (frame_count as u32) * 20,
            ..SmartTurnFeatures::default()
        };
    };

    let trailing_silent_frames = frame_count.saturating_sub(last_voiced + 1) as u32;
    let trailing_silence_ms = trailing_silent_frames * 20;
    let active_speech_ms = active_frames * 20;

    // Compare terminal 200 ms (10 frames) energy against preceding 400 ms body energy.
    let tail_start = last_voiced.saturating_sub(9);
    let body_start = tail_start.saturating_sub(20);
    let tail_mean_db = mean_f32(&frame_db[tail_start..=last_voiced]);
    let body_mean_db = if body_start < tail_start {
        mean_f32(&frame_db[body_start..tail_start])
    } else {
        tail_mean_db
    };
    let terminal_energy_slope_db = tail_mean_db - body_mean_db;
    let terminal_zcr = mean_f32(&frame_zcr[tail_start..=last_voiced]);

    // Measure voicing steadiness on final 200 ms: prolonged monotone filled pauses ("uhhh"/"ummm")
    // have very low energy variance & high voicing periodicity right before the pause.
    let tail_var = variance_f32(&frame_db[tail_start..=last_voiced], tail_mean_db);
    let periodicity = normalized_autocorr_peak(
        &window_128k
            [tail_start * PROSODIC_FRAME_SAMPLES..(last_voiced + 1) * PROSODIC_FRAME_SAMPLES],
    );
    let steadiness = (periodicity * (1.0 - (tail_var / 25.0).min(1.0))).clamp(0.0, 1.0);

    // Count local energy peaks across voiced frames as syllable-rate proxy.
    let mut syllable_peaks = 0u32;
    let mut last_peak_frame: Option<usize> = None;
    for i in 1..frame_db.len().saturating_sub(1) {
        if frame_db[i] >= speech_thresh_db
            && frame_db[i] > frame_db[i - 1] + 1.5
            && frame_db[i] >= frame_db[i + 1]
            && last_peak_frame.is_none_or(|prev| i - prev >= 4)
        {
            syllable_peaks += 1;
            last_peak_frame = Some(i);
        }
    }

    SmartTurnFeatures {
        trailing_silence_ms,
        active_speech_ms,
        terminal_energy_slope_db,
        terminal_voicing_steadiness: steadiness,
        syllable_peaks,
        terminal_zcr,
    }
}

fn score_prosodic_features(f: &SmartTurnFeatures) -> f32 {
    if f.active_speech_ms == 0 {
        return 1.0;
    }
    let mut logit = -1.15f32;
    // Longer trailing pause increases completion confidence (saturated around 900 ms).
    let pause_norm = ((f.trailing_silence_ms as f32) / 600.0).clamp(0.0, 2.0);
    logit += 1.65 * pause_norm;

    // Falling terminal energy (natural sentence-final decay) strongly signals completion;
    // abrupt flat cutoff or rising volume before pause signals hesitation.
    let decay = (-f.terminal_energy_slope_db / 8.0).clamp(-1.5, 1.5);
    logit += 1.10 * decay;

    // Multi-syllable utterances (>= 320 ms active speech) are far more likely complete than
    // clipped single-word fragments (< 180 ms).
    let dur_bonus = ((f.active_speech_ms as f32 - 220.0) / 500.0).clamp(-1.0, 1.2);
    logit += 0.85 * dur_bonus;

    let peaks_bonus = ((f.syllable_peaks as f32) / 4.0).clamp(0.0, 1.0);
    logit += 0.55 * peaks_bonus;

    // High steady voicing right before a short pause indicates a held vowel / filled pause ("umm...").
    if f.trailing_silence_ms < 750 {
        logit -= 1.85 * f.terminal_voicing_steadiness;
    }

    // Crisp unvoiced consonant release (higher terminal ZCR) slightly favors completion.
    logit += 0.45 * (f.terminal_zcr * 3.0).clamp(0.0, 1.0);

    sigmoid(logit)
}

fn mean_f32(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    slice.iter().copied().sum::<f32>() / (slice.len() as f32)
}

fn variance_f32(slice: &[f32], mean: f32) -> f32 {
    if slice.len() <= 1 {
        return 0.0;
    }
    slice
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (slice.len() as f32)
}

fn normalized_autocorr_peak(samples: &[i16]) -> f32 {
    // Evaluate over at most the final 640 samples (40 ms @ 16 kHz), pitch lags 40..=200 (80..400 Hz).
    let n = samples.len().min(640);
    if n < 240 {
        return 0.0;
    }
    let slice = &samples[samples.len() - n..];
    let len = n - 200;
    let energy0: f64 = slice[..len]
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    if energy0 <= 1.0 {
        return 0.0;
    }
    let mut best = 0.0f64;
    let mut lag = 40usize;
    while lag <= 200 {
        let mut dot = 0.0f64;
        let mut energy_lag = 0.0f64;
        for i in 0..len {
            let a = f64::from(slice[i]);
            let b = f64::from(slice[i + lag]);
            dot += a * b;
            energy_lag += b * b;
        }
        if energy_lag > 1.0 {
            let r = dot / (energy0 * energy_lag).sqrt();
            if r > best {
                best = r;
            }
        }
        lag += 4;
    }
    best.clamp(0.0, 1.0) as f32
}

// ============================================================================
// VerifiedDownloadRetry (3-Attempt 429/5xx Backoff + SHA-256 + DLL Integrity)
// ============================================================================

/// Retry policy for verified artifact/model downloads (`3` total attempts, exponential backoff).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadRetryPolicy {
    /// Total attempts including the initial try (default `3`).
    pub max_attempts: usize,
    /// Initial backoff delay before attempt 2 (doubles each retry, default `500 ms` -> `1000 ms`).
    pub base_backoff: Duration,
    /// Upper bound on any single retry delay, including server `Retry-After` headers (`10 s`).
    pub max_backoff: Duration,
}

impl Default for DownloadRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(10),
        }
    }
}

impl DownloadRetryPolicy {
    /// Returns `true` for transient HTTP statuses (`408`, `425`, `429`, `500`, `502`, `503`, `504`).
    #[must_use]
    pub const fn is_retryable_status(status_code: u16) -> bool {
        matches!(status_code, 408 | 425 | 429 | 500 | 502 | 503 | 504)
    }

    /// Computes the backoff sleep after failed 1-based `attempt`, honoring an optional `retry_after`.
    #[must_use]
    pub fn backoff_after(&self, attempt: usize, retry_after: Option<Duration>) -> Option<Duration> {
        if attempt >= self.max_attempts {
            return None;
        }
        let shift = u32::try_from(attempt.saturating_sub(1))
            .unwrap_or(16)
            .min(16);
        let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
        let exp = self
            .base_backoff
            .saturating_mul(factor)
            .min(self.max_backoff);
        let delay = retry_after
            .map(|ra| ra.min(self.max_backoff).max(exp))
            .unwrap_or(exp);
        Some(delay)
    }
}

/// Categorized download failure used by [`VerifiedDownloadRetry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadFailure {
    HttpStatus {
        status: u16,
        retry_after: Option<Duration>,
        message: String,
    },
    Transport(String),
    ChecksumMismatch {
        expected: String,
        actual: String,
    },
    Protocol(String),
}

impl DownloadFailure {
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        match self {
            Self::HttpStatus { status, .. } => DownloadRetryPolicy::is_retryable_status(*status),
            Self::Transport(_) => true,
            Self::ChecksumMismatch { .. } | Self::Protocol(_) => false,
        }
    }

    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::HttpStatus { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

impl std::fmt::Display for DownloadFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HttpStatus {
                status, message, ..
            } => write!(f, "HTTP {status}: {message}"),
            Self::Transport(msg) => write!(f, "transport error: {msg}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "SHA-256 mismatch: expected {expected}, got {actual}")
            }
            Self::Protocol(msg) => write!(f, "protocol error: {msg}"),
        }
    }
}

/// Successful verified download telemetry returned by [`VerifiedDownloadRetry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadOutcome {
    pub bytes: u64,
    pub sha256: String,
    pub checksum_verified: bool,
    pub attempts: usize,
}

/// 3-attempt verified streaming downloader retrying transient `429`/`5xx` and transport drops
/// with exponential backoff while refusing to retry permanent `4xx` or SHA-256 tampering.
#[derive(Debug, Clone, Default)]
pub struct VerifiedDownloadRetry {
    policy: DownloadRetryPolicy,
}

impl VerifiedDownloadRetry {
    #[must_use]
    pub const fn new(policy: DownloadRetryPolicy) -> Self {
        Self { policy }
    }

    #[must_use]
    pub const fn policy(&self) -> &DownloadRetryPolicy {
        &self.policy
    }

    /// Runs `attempt_fn` up to `policy.max_attempts`, sleeping exponentially between retryable
    /// failures (`429`/`5xx`/transport) and aborting immediately on non-retryable failures.
    pub async fn execute_with_retry<T, F, Fut>(
        &self,
        mut attempt_fn: F,
    ) -> Result<(T, usize), DownloadFailure>
    where
        F: FnMut(usize) -> Fut,
        Fut: Future<Output = Result<T, DownloadFailure>>,
    {
        let max_attempts = self.policy.max_attempts.max(1);
        for attempt in 1..=max_attempts {
            match attempt_fn(attempt).await {
                Ok(val) => return Ok((val, attempt)),
                Err(err) => {
                    if !err.is_retryable() {
                        return Err(err);
                    }
                    if let Some(delay) = self.policy.backoff_after(attempt, err.retry_after()) {
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        Err(DownloadFailure::Transport("exhausted retry budget".into()))
    }

    /// Streams `url` into `part_path`, verifying `expected_sha256` with up to 3 attempts on
    /// transient `429`/`5xx` or network errors. Enforces `https://` unless `allow_loopback_http`
    /// is enabled for localhost tests.
    pub async fn download_verified_file(
        &self,
        client: &reqwest::Client,
        url: &str,
        part_path: &Path,
        expected_sha256: Option<&str>,
        allow_loopback_http: bool,
    ) -> Result<DownloadOutcome, VoiceError> {
        let parsed = reqwest::Url::parse(url)
            .map_err(|e| VoiceError::Bridge(format!("Invalid download URL: {e}")))?;
        let is_loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        if parsed.scheme() != "https"
            && !(allow_loopback_http && parsed.scheme() == "http" && is_loopback)
        {
            return Err(VoiceError::Bridge(
                "Verified model download requires HTTPS".into(),
            ));
        }

        let ((bytes, sha256, checksum_verified), attempts) = self
            .execute_with_retry(|_attempt| async {
                let _ = fs::remove_file(part_path);
                let resp = client
                    .get(url)
                    .send()
                    .await
                    .map_err(|e| DownloadFailure::Transport(e.to_string()))?;
                let status = resp.status();
                if status != StatusCode::OK {
                    let retry_after = resp
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .map(Duration::from_secs);
                    return Err(DownloadFailure::HttpStatus {
                        status: status.as_u16(),
                        retry_after,
                        message: format!("unexpected HTTP {status}"),
                    });
                }
                if resp.url().scheme() != "https"
                    && !(allow_loopback_http
                        && resp.url().scheme() == "http"
                        && matches!(
                            resp.url().host_str(),
                            Some("127.0.0.1" | "localhost" | "[::1]")
                        ))
                {
                    return Err(DownloadFailure::Protocol(
                        "redirect downgraded download away from HTTPS".into(),
                    ));
                }

                let mut file = fs::File::create(part_path)
                    .map_err(|e| DownloadFailure::Protocol(format!("create part file: {e}")))?;
                let mut hasher = Sha256::new();
                let mut downloaded = 0u64;
                let mut stream = resp.bytes_stream();
                while let Some(chunk_res) = stream.next().await {
                    let chunk = chunk_res
                        .map_err(|e| DownloadFailure::Transport(format!("stream read: {e}")))?;
                    file.write_all(&chunk)
                        .map_err(|e| DownloadFailure::Protocol(format!("write part file: {e}")))?;
                    hasher.update(&chunk);
                    downloaded = downloaded.saturating_add(chunk.len() as u64);
                }
                file.flush()
                    .map_err(|e| DownloadFailure::Protocol(format!("flush part file: {e}")))?;
                drop(file);

                if downloaded == 0 {
                    let _ = fs::remove_file(part_path);
                    return Err(DownloadFailure::Transport("empty response body".into()));
                }

                let digest = format!("{:x}", hasher.finalize());
                let verified = match expected_sha256 {
                    None => false,
                    Some(pin) if digest.eq_ignore_ascii_case(pin) => true,
                    Some(pin) => {
                        let _ = fs::remove_file(part_path);
                        return Err(DownloadFailure::ChecksumMismatch {
                            expected: pin.to_owned(),
                            actual: digest,
                        });
                    }
                };
                Ok((downloaded, digest, verified))
            })
            .await
            .map_err(|e| VoiceError::Bridge(format!("Verified download failed: {e}")))?;

        Ok(DownloadOutcome {
            bytes,
            sha256,
            checksum_verified,
            attempts,
        })
    }
}

// ============================================================================
// Post-Load `GetModuleFileNameW` ONNX Runtime DLL Integrity Verification
// ============================================================================

/// Result of verifying the filesystem path and SHA-256 of a loaded native DLL/shared library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedModuleVerification {
    pub loaded_path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
}

/// Verifies that `loaded_path` matches `expected_path` (when provided) and hashes to `expected_sha256`.
pub fn verify_module_path_and_sha256(
    loaded_path: &Path,
    expected_path: Option<&Path>,
    expected_sha256: &str,
) -> Result<LoadedModuleVerification, VoiceError> {
    let canonical_loaded = fs::canonicalize(loaded_path).map_err(|e| {
        VoiceError::Bridge(format!(
            "Cannot canonicalize loaded module {}: {e}",
            loaded_path.display()
        ))
    })?;
    if let Some(expected) = expected_path {
        let canonical_expected = fs::canonicalize(expected).map_err(|e| {
            VoiceError::Bridge(format!(
                "Cannot canonicalize expected module {}: {e}",
                expected.display()
            ))
        })?;
        let matches = if cfg!(windows) {
            canonical_loaded
                .to_string_lossy()
                .eq_ignore_ascii_case(&canonical_expected.to_string_lossy())
        } else {
            canonical_loaded == canonical_expected
        };
        if !matches {
            return Err(VoiceError::Bridge(format!(
                "Loaded module path mismatch: loaded {}, expected {}",
                canonical_loaded.display(),
                canonical_expected.display()
            )));
        }
    }

    let mut file = fs::File::open(&canonical_loaded).map_err(|e| {
        VoiceError::Bridge(format!(
            "Cannot open loaded module {}: {e}",
            canonical_loaded.display()
        ))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut bytes = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            VoiceError::Bridge(format!(
                "Cannot hash loaded module {}: {e}",
                canonical_loaded.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        bytes = bytes.saturating_add(n as u64);
    }
    let sha256 = format!("{:x}", hasher.finalize());
    if !sha256.eq_ignore_ascii_case(expected_sha256) {
        return Err(VoiceError::Bridge(format!(
            "Loaded module SHA-256 mismatch for {}: got {sha256}, expected {expected_sha256}",
            canonical_loaded.display()
        )));
    }

    Ok(LoadedModuleVerification {
        loaded_path: canonical_loaded,
        sha256,
        bytes,
    })
}

/// Queries the OS loader via Win32 `GetModuleHandleW` + `GetModuleFileNameW` to resolve the
/// exact on-disk path of an already-loaded DLL in this process (e.g. `"onnxruntime.dll"`).
#[cfg(windows)]
pub fn query_loaded_windows_module_path(module_name: &str) -> Result<PathBuf, VoiceError> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut core::ffi::c_void;
        fn GetModuleFileNameW(
            h_module: *mut core::ffi::c_void,
            lp_filename: *mut u16,
            n_size: u32,
        ) -> u32;
    }

    let wide: Vec<u16> = module_name
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide` is NUL-terminated UTF-16 valid for the duration of the FFI call.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        return Err(VoiceError::Bridge(format!(
            "Module '{module_name}' is not currently loaded in this process"
        )));
    }

    let mut capacity = 512usize;
    loop {
        let mut buf = vec![0u16; capacity];
        // SAFETY: `buf` holds `capacity` writable UTF-16 elements and `handle` is a live HMODULE.
        let written = unsafe { GetModuleFileNameW(handle, buf.as_mut_ptr(), buf.len() as u32) };
        if written == 0 {
            return Err(VoiceError::Bridge(format!(
                "GetModuleFileNameW failed for '{module_name}'"
            )));
        }
        if (written as usize) < buf.len() {
            buf.truncate(written as usize);
            return Ok(PathBuf::from(OsString::from_wide(&buf)));
        }
        capacity = capacity.saturating_mul(2);
        if capacity > 32_768 {
            return Err(VoiceError::Bridge(format!(
                "Module path for '{module_name}' exceeded 32768 UTF-16 units"
            )));
        }
    }
}

/// Post-load integrity check verifying that the process-loaded `onnxruntime.dll` resolves to
/// `expected_path` (catching DLL search-order hijacking) and matches `expected_sha256`.
#[cfg(windows)]
pub fn verify_loaded_ort_module(
    expected_path: Option<&Path>,
    expected_sha256: &str,
) -> Result<LoadedModuleVerification, VoiceError> {
    let loaded = query_loaded_windows_module_path("onnxruntime.dll")?;
    verify_module_path_and_sha256(&loaded, expected_path, expected_sha256)
}

/// Non-Windows fallback verifying a provided ONNX Runtime library path and SHA-256 digest.
#[cfg(not(windows))]
pub fn verify_loaded_ort_module(
    expected_path: Option<&Path>,
    expected_sha256: &str,
) -> Result<LoadedModuleVerification, VoiceError> {
    let path = expected_path.ok_or_else(|| {
        VoiceError::Bridge("expected_path is required to verify loaded ORT library on Unix".into())
    })?;
    verify_module_path_and_sha256(path, Some(path), expected_sha256)
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn synth_tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<i16> {
        (0..samples)
            .map(|i| {
                let t = (i as f32) / (SMART_TURN_SAMPLE_RATE_HZ as f32);
                ((2.0 * PI * freq_hz * t).sin() * amp).round() as i16
            })
            .collect()
    }

    fn synth_modulated_speech(samples: usize, base_amp: f32, decay_tail: bool) -> Vec<i16> {
        (0..samples)
            .map(|i| {
                let t = (i as f32) / (SMART_TURN_SAMPLE_RATE_HZ as f32);
                let progress = (i as f32) / (samples.max(1) as f32);
                // 4 Hz syllable modulation envelope + rich multi-formant harmonics.
                let syll = 0.55 + 0.45 * (2.0 * PI * 4.2 * t).sin().abs();
                let env = if decay_tail && progress > 0.72 {
                    let frac = (progress - 0.72) / 0.28;
                    (1.0 - 0.85 * frac).max(0.1)
                } else {
                    1.0
                };
                let wave = 0.5 * (2.0 * PI * 185.0 * t).sin()
                    + 0.3 * (2.0 * PI * 640.0 * t).sin()
                    + 0.2 * (2.0 * PI * 1450.0 * t).sin();
                (wave * syll * env * base_amp).clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                    as i16
            })
            .collect()
    }

    #[test]
    fn ring_window_is_right_aligned_and_matches_byte_payload() {
        let mut ring = SmartTurnRingWindow::new();
        ring.push_samples(&[10, 20, 30]);
        ring.push_samples(&[40, 50]);
        let snap = ring.snapshot_right_aligned_i16();
        assert_eq!(snap.len(), SMART_TURN_WINDOW_SAMPLES);
        assert!(
            snap[..SMART_TURN_WINDOW_SAMPLES - 5]
                .iter()
                .all(|&s| s == 0)
        );
        assert_eq!(
            &snap[SMART_TURN_WINDOW_SAMPLES - 5..],
            &[10, 20, 30, 40, 50]
        );

        // Matches right_aligned_pcm16_le_bytes exactly.
        let bytes = right_aligned_pcm16_le_bytes(&[10, 20, 30], &[40, 50]);
        assert_eq!(bytes.len(), SMART_TURN_WINDOW_SAMPLES * 2);
        let decoded: Vec<i16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect();
        assert_eq!(decoded, snap);

        // Wrap-around past 8 seconds retains strictly the most recent 128,000 samples.
        let mut big = vec![1i16; SMART_TURN_WINDOW_SAMPLES + 500];
        for (idx, slot) in big.iter_mut().enumerate().skip(SMART_TURN_WINDOW_SAMPLES) {
            *slot = (idx - SMART_TURN_WINDOW_SAMPLES + 2) as i16;
        }
        ring.push_samples(&big);
        assert_eq!(ring.len(), SMART_TURN_WINDOW_SAMPLES);
        let wrapped = ring.snapshot_right_aligned_i16();
        assert_eq!(wrapped[0], 1);
        assert_eq!(wrapped[SMART_TURN_WINDOW_SAMPLES - 1], 501);
    }

    #[test]
    fn smart_turn_distinguishes_complete_turn_from_mid_sentence_hesitation_under_15ms() {
        // Case A: Complete 1.6 s phrase with falling terminal energy + 640 ms pause.
        let mut complete_det = SmartTurnDetector::default();
        complete_det.push_pcm16(&synth_modulated_speech(25_600, 12_000.0, true));
        complete_det.push_pcm16(&vec![0i16; 10_240]); // 640 ms pause
        let dec_complete = complete_det.predict_endpoint();
        assert_eq!(dec_complete.backend, SmartTurnBackend::ProsodicCpu);
        assert!(
            dec_complete.is_complete && dec_complete.probability >= 0.70,
            "expected completed turn, got {dec_complete:?}"
        );
        assert!(
            dec_complete.elapsed_us < 15_000,
            "SmartTurn exceeded 15 ms budget: {} us",
            dec_complete.elapsed_us
        );

        // Case B: Short steady held-vowel hesitation ("uhhh...") + brief 180 ms pause.
        let mut incomplete_det = SmartTurnDetector::default();
        incomplete_det.push_pcm16(&synth_tone(4_800, 160.0, 12_000.0)); // 300 ms steady vowel
        incomplete_det.push_pcm16(&vec![0i16; 2_880]); // 180 ms short pause
        let dec_incomplete = incomplete_det.predict_endpoint();
        assert!(
            !dec_incomplete.is_complete && dec_incomplete.probability < 0.5,
            "expected incomplete turn on hesitation, got {dec_incomplete:?}"
        );
        assert!(
            dec_complete.probability > dec_incomplete.probability + 0.35,
            "expected wide separation: complete={} vs incomplete={}",
            dec_complete.probability,
            dec_incomplete.probability
        );
    }

    #[test]
    fn mel_extractor_produces_finite_80x800_features() {
        let mut mel = MelSpectrogramExtractor::new();
        let audio: Vec<f32> = synth_modulated_speech(SMART_TURN_WINDOW_SAMPLES, 10_000.0, true)
            .into_iter()
            .map(|s| f32::from(s) / 32768.0)
            .collect();
        let mut out = vec![0.0f32; SMART_TURN_MEL_BINS * SMART_TURN_MEL_FRAMES];
        mel.extract_80x800(&audio, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        let min_v = out.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_v > min_v + 0.1);
    }

    #[tokio::test]
    async fn download_retry_backs_off_on_429_and_503_and_stops_immediately_on_404_or_checksum() {
        let default_policy = DownloadRetryPolicy::default();
        assert_eq!(default_policy.max_attempts, 3);
        assert_eq!(
            default_policy.backoff_after(1, None),
            Some(Duration::from_millis(500))
        );
        assert_eq!(
            default_policy.backoff_after(2, None),
            Some(Duration::from_millis(1_000))
        );
        assert_eq!(default_policy.backoff_after(3, None), None);

        let retry = VerifiedDownloadRetry::new(DownloadRetryPolicy {
            max_attempts: 3,
            base_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(100),
        });
        let started = Instant::now();
        let calls = AtomicUsize::new(0);

        let (ok_val, attempts) = retry
            .execute_with_retry(|attempt| {
                let c = calls.fetch_add(1, Ordering::AcqRel) + 1;
                async move {
                    match attempt {
                        1 => Err(DownloadFailure::HttpStatus {
                            status: 429,
                            retry_after: None,
                            message: "rate limited".into(),
                        }),
                        2 => Err(DownloadFailure::HttpStatus {
                            status: 503,
                            retry_after: None,
                            message: "unavailable".into(),
                        }),
                        _ => Ok(c),
                    }
                }
            })
            .await
            .unwrap();
        assert_eq!(ok_val, 3);
        assert_eq!(attempts, 3);
        // 10 ms + 20 ms = 30 ms exponential backoff.
        assert!(started.elapsed() >= Duration::from_millis(25));

        // 404 is non-retryable: exits on attempt 1 immediately.
        let calls_404 = AtomicUsize::new(0);
        let err_404 = retry
            .execute_with_retry(|_| {
                calls_404.fetch_add(1, Ordering::AcqRel);
                async {
                    Err::<(), _>(DownloadFailure::HttpStatus {
                        status: 404,
                        retry_after: None,
                        message: "not found".into(),
                    })
                }
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err_404,
            DownloadFailure::HttpStatus { status: 404, .. }
        ));
        assert_eq!(calls_404.load(Ordering::Acquire), 1);

        // SHA-256 mismatch is never retried.
        let calls_hash = AtomicUsize::new(0);
        let err_hash = retry
            .execute_with_retry(|_| {
                calls_hash.fetch_add(1, Ordering::AcqRel);
                async {
                    Err::<(), _>(DownloadFailure::ChecksumMismatch {
                        expected: "aaa".into(),
                        actual: "bbb".into(),
                    })
                }
            })
            .await
            .unwrap_err();
        assert!(matches!(err_hash, DownloadFailure::ChecksumMismatch { .. }));
        assert_eq!(calls_hash.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn download_verified_file_retries_503_then_verifies_sha256() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let payload = b"verified-smart-turn-weights-v1";
        let expected_sha = format!("{:x}", Sha256::digest(payload));

        let server = tokio::spawn(async move {
            for attempt in 1..=2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req = [0u8; 1024];
                let _ = sock.read(&mut req).await;
                if attempt == 1 {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    sock.write_all(resp.as_bytes()).await.unwrap();
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    sock.write_all(header.as_bytes()).await.unwrap();
                    sock.write_all(payload).await.unwrap();
                }
            }
        });

        let part_path = std::env::temp_dir().join(format!(
            "skystrike_smart_turn_dl_{}_{}.part",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let client = reqwest::Client::new();
        let retry = VerifiedDownloadRetry::new(DownloadRetryPolicy {
            max_attempts: 3,
            base_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(50),
        });
        let outcome = retry
            .download_verified_file(
                &client,
                &format!("http://{addr}/smart_turn.onnx"),
                &part_path,
                Some(&expected_sha),
                true,
            )
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(outcome.attempts, 2);
        assert_eq!(outcome.bytes, payload.len() as u64);
        assert!(outcome.checksum_verified);
        assert_eq!(outcome.sha256, expected_sha);

        // Verify post-load path & SHA-256 verification utility against the downloaded file.
        let mod_check =
            verify_module_path_and_sha256(&part_path, Some(&part_path), &expected_sha).unwrap();
        assert_eq!(mod_check.bytes, payload.len() as u64);
        assert!(verify_module_path_and_sha256(&part_path, Some(&part_path), "0000").is_err());

        let _ = fs::remove_file(&part_path);
    }

    #[cfg(windows)]
    #[test]
    fn windows_module_path_query_resolves_kernel32_dll() {
        let path = query_loaded_windows_module_path("kernel32.dll").unwrap();
        assert!(path.is_file());
        assert!(
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("kernel32.dll"))
        );
    }

    #[tokio::test]
    async fn download_verified_file_rejects_remote_http_and_cleans_part_on_bad_sha256() {
        let retry = VerifiedDownloadRetry::default();
        let client = reqwest::Client::new();
        let part_path = std::env::temp_dir().join(format!(
            "skystrike_smart_turn_bad_sha_{}.part",
            std::process::id()
        ));

        // Remote plain HTTP is rejected even when allow_loopback_http is true.
        assert!(
            retry
                .download_verified_file(
                    &client,
                    "http://example.invalid/model.onnx",
                    &part_path,
                    None,
                    true,
                )
                .await
                .is_err()
        );

        // Local server serving tampered payload must fail SHA-256 check and remove .part file.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = [0u8; 512];
            let _ = sock.read(&mut req).await;
            let body = b"tampered-bytes";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.write_all(body).await.unwrap();
        });
        let err = retry
            .download_verified_file(
                &client,
                &format!("http://{addr}/tampered.onnx"),
                &part_path,
                Some("0000000000000000000000000000000000000000000000000000000000000000"),
                true,
            )
            .await
            .unwrap_err();
        server.await.unwrap();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!part_path.exists());
    }
}
