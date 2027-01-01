//! Handy-powered multi-engine local Speech-to-Text (`transcribe-rs` ONNX Parakeet V3 INT8,
//! Moonshine Base, and Whisper GGML / whisperfile fallback) with dynamic `onnxruntime.dll`
//! discovery and DirectML / CUDA / CPU hardware execution toggles.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use transcribe_rs::onnx::Quantization;
use transcribe_rs::onnx::moonshine::{MoonshineModel, MoonshineParams, MoonshineVariant};
use transcribe_rs::onnx::parakeet::{ParakeetModel, ParakeetParams};

use crate::VoiceError;
use crate::fast_parakeet::FastParakeetV3;
use crate::models::{
    AcceleratorMode, ModelInstallStatus, SpeechEngineKind, VoiceModelId, default_models_root,
    inspect_model_status, model_dir, model_spec, resolve_onnxruntime_dylib,
};
use crate::packetizer::encode_wav_pcm16;

// transcribe-rs reads a process-wide accelerator preference for each session.
static ENGINE_LOAD: Mutex<()> = Mutex::new(());
static DML_PLACEMENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The recognizer uses the existing public engine enum.
pub type SpeechEngine = SpeechEngineKind;

/// Runtime configuration for SkyStrike's multi-engine local recognizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechEngineConfig {
    pub engine: SpeechEngineKind,
    pub accelerator: AcceleratorMode,
    pub models_root: PathBuf,
    pub whisper_endpoint: String,
    pub whisperfile_binary: Option<PathBuf>,
    pub language: Option<String>,
    pub use_silero_vad: bool,
}

impl Default for SpeechEngineConfig {
    fn default() -> Self {
        Self {
            engine: SpeechEngineKind::ParakeetV3,
            accelerator: AcceleratorMode::Auto,
            models_root: default_models_root(),
            whisper_endpoint: "http://127.0.0.1:8788/v1/audio/transcriptions".to_string(),
            whisperfile_binary: None,
            language: None,
            use_silero_vad: true,
        }
    }
}

/// Completed STT utterance alongside engine identity and inference timing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionOutput {
    pub text: String,
    pub engine_used: SpeechEngineKind,
    pub stt_ms: f64,
    pub accelerator_label: String,
}

/// Converts normalized `[-1.0, 1.0]` IEEE-f32 samples for ONNX / `transcribe-rs` models from PCM16.
pub fn pcm16_to_f32(samples: &[i16]) -> Vec<f32> {
    const INV_SCALE: f32 = 1.0 / 32768.0;
    samples.iter().map(|&s| (s as f32) * INV_SCALE).collect()
}

/// Conditions `16 kHz` mono PCM16 speech audio for local ONNX ASR models without
/// phase distortion or destructive amplitude cropping:
/// 1. Lightweight DC-offset mean removal (zero phase shift, preserves full sample length
///    and quiet word onsets/endings).
/// 2. Gentle bounded gain boost (up to `0.55` peak, max `4×` gain) strictly when
///    `0.008 < peak < 0.18` so quiet headset microphones gain clean SNR without amplifying
///    room noise or altering normal-level speech.
pub fn prepare_stt_audio(samples_16k: &[i16]) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }
    const INV_SCALE: f32 = 1.0 / 32768.0;

    // 1. Lightweight DC-offset mean removal (zero phase distortion).
    let mean = ((samples_16k.iter().map(|&s| i64::from(s)).sum::<i64>() as f64)
        / (samples_16k.len() as f64)) as f32
        * INV_SCALE;

    let mut out = Vec::with_capacity(samples_16k.len());
    let mut peak = 0.0_f32;
    for &s in samples_16k {
        let centered = ((s as f32) * INV_SCALE - mean).clamp(-1.0, 1.0);
        peak = peak.max(centered.abs());
        out.push(centered);
    }

    // 2. Gentle bounded quiet-mic gain boost ONLY when 0.008 < peak < 0.18
    //    (boosting up to 0.55 peak, max 4.0x gain) without cropping quiet edges.
    if peak > 0.008 && peak < 0.18 {
        let gain = (0.55 / peak).min(4.0);
        for s in &mut out {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
    out
}

/// Give a segmented Parakeet command consistent acoustic context even when
/// Silero changes its onset or offset by several frames. Only near-silent
/// outer edges can be removed. Never trim a gap inside a command or boost
/// background noise. Pad in memory rather than waiting on the microphone.
fn command_window(samples: &[i16]) -> std::borrow::Cow<'_, [i16]> {
    use std::borrow::Cow;
    const CONTEXT: usize = 16 * 280;
    let peak = samples
        .iter()
        .map(|s| s.unsigned_abs())
        .max()
        .unwrap_or_default();
    if peak < 256 {
        return Cow::Borrowed(samples);
    }
    // Under continuous fan/hiss noise the first and last samples can both
    // exceed a fixed gate. Estimate only from a quiet, steady 80 ms lead.
    // A loud or short lead (push-to-talk, no pre-roll) is not room tone.
    let mut threshold = peak / 512;
    if let Some(lead) = samples.get(..16 * 80) {
        let levels = lead
            .as_chunks::<320>()
            .0
            .iter()
            .map(|f| f.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0));
        let high = levels.clone().max().unwrap_or(0);
        let low = levels.min().unwrap_or(0);
        if high <= peak / 16 && low >= high / 2 {
            threshold = threshold.max((high + high / 4).min(peak / 32));
        }
    }
    let audible = |s: &i16| s.unsigned_abs() > threshold;
    let Some(start) = samples.iter().position(audible) else {
        return Cow::Borrowed(samples);
    };
    let end = samples.iter().rposition(audible).unwrap_or(start);
    let left = start.saturating_sub(CONTEXT);
    let right = (end + CONTEXT).min(samples.len());
    if start >= CONTEXT && end + CONTEXT <= samples.len() {
        return Cow::Borrowed(&samples[left..right]);
    }
    let mut aligned = Vec::with_capacity(2 * CONTEXT + end - start);
    aligned.resize(CONTEXT.saturating_sub(start), 0);
    aligned.extend_from_slice(&samples[left..right]);
    aligned.resize(2 * CONTEXT + end - start, 0);
    Cow::Owned(aligned)
}

/// Shorten long internal near-silences only in Parakeet's inference buffer.
/// Leave at least 100 ms on each side of a join and keep every sample
/// above -54 dB relative to peak. Never change endpoint or stop timing.
fn command_audio(samples: &[i16]) -> std::borrow::Cow<'_, [i16]> {
    const MIN_GAP: usize = 16 * 500;
    const KEEP: usize = 16 * 100;
    let window = command_window(samples);
    if window.len() < MIN_GAP {
        return window;
    }
    let floor = window.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) / 512;
    let mut previous = None;
    let mut from = 0;
    let mut out = Vec::new();
    for (i, sample) in window.iter().enumerate() {
        if sample.unsigned_abs() <= floor {
            continue;
        }
        if let Some(end) = previous
            && i - end >= MIN_GAP
        {
            out.extend_from_slice(&window[from..end + KEEP]);
            from = i - KEEP;
        }
        previous = Some(i + 1);
    }
    if from == 0 {
        return window;
    }
    out.extend_from_slice(&window[from..]);
    std::borrow::Cow::Owned(out)
}

// Only a quiet, changing speech envelope merits extra gain. Require multiple
// 20 ms voiced frames, quiet context, and variation inside the active region.
// Ignore clicks, DC, constant tones, steady hiss and severely quantized input.
fn quiet_command_gain(samples: &[i16]) -> Option<i16> {
    if !(4800..=96000).contains(&samples.len()) {
        return None;
    }
    let peak = samples.iter().map(|s| s.unsigned_abs()).max()?;
    if !(32..=2048).contains(&peak) {
        return None;
    }
    let mut strong = 0;
    let mut quiet = 0;
    let mut voiced = 0;
    let mut medium = 0;
    let scale = f64::from(peak).powi(2);
    for chunk in samples.as_chunks::<320>().0 {
        let power = chunk.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / (320. * scale);
        if power < 0.0004 {
            quiet += 1;
        }
        if (0.001..0.008).contains(&power) {
            medium += 1;
        }
        if power >= 0.01 {
            strong += 1;
            let crossings = chunk
                .windows(2)
                .filter(|w| (w[0] < 0) != (w[1] < 0))
                .count();
            if (3..=72).contains(&crossings) {
                voiced += 1;
            }
        }
    }
    (quiet >= 4 && strong >= 6 && medium >= 3 && voiced >= 5 && voiced * 2 >= strong)
        .then_some((8192 / peak).min(16) as i16)
}

fn amplify_command(samples: &[i16], gain: i16) -> Vec<i16> {
    samples.iter().map(|x| x.saturating_mul(gain)).collect()
}

/// Guards against autoregressive decoder repetition loops (e.g. Moonshine repeating
/// `"open open open open open..."` on trailing noise/silence).
pub fn collapse_decoder_repetition(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 4 {
        return text.trim().to_string();
    }
    let mut out: Vec<&str> = Vec::with_capacity(words.len());
    let mut run_word = "";
    let mut run_len = 0usize;
    for &w in &words {
        let norm = w.trim_matches(|c: char| !c.is_alphanumeric());
        if !norm.is_empty() && norm.eq_ignore_ascii_case(run_word) {
            run_len += 1;
            if run_len <= 2 {
                out.push(w);
            }
        } else {
            run_word = norm;
            run_len = 1;
            out.push(w);
        }
    }
    // If a single word repeated >= 4 times at the tail, collapse down to one occurrence
    // instead of keeping a stuttered pair ("open open").
    if run_len >= 4 && out.len() >= 2 {
        out.pop();
    }
    out.join(" ")
}

/// Backwards-compatible CLI entry point. A missing download can be retried.
pub fn ensure_ort_initialized(
    models_root: &Path,
    accelerator: AcceleratorMode,
) -> Result<Option<PathBuf>, VoiceError> {
    if resolve_onnxruntime_dylib(models_root).is_none() {
        return Ok(None);
    }
    let path = crate::models::ensure_ort_for_root(models_root)?;
    let _lock = ENGINE_LOAD
        .lock()
        .map_err(|_| VoiceError::Bridge("Engine lock poisoned".into()))?;
    transcribe_rs::set_ort_accelerator(preferred_accelerator(accelerator, &path));
    Ok(Some(path))
}

fn resolve_engine_accelerator(
    engine: SpeechEngineKind,
    requested: AcceleratorMode,
) -> AcceleratorMode {
    match engine {
        // DirectML (`DmlExecutionProvider`) with `ort 2.0.0-rc.12` corrupts Moonshine's
        // merged KV-cache decoder (`decoder_model_merged.onnx`) into gibberish and infinite
        // repetition loops, so Moonshine ALWAYS runs on CPU.
        SpeechEngineKind::Moonshine => AcceleratorMode::CpuOnly,
        // Parakeet V3 INT8 suffers multi-second per-step DirectML PCIe/GPU-contention stalls
        // in Auto mode while CPU is fast and uses 0% GPU; explicit DirectML still works when
        // requested directly by users or tests.
        SpeechEngineKind::ParakeetV3 => match requested {
            AcceleratorMode::Auto => AcceleratorMode::CpuOnly,
            other => other,
        },
        SpeechEngineKind::Whisper => requested,
    }
}

fn preferred_accelerator(requested: AcceleratorMode, path: &Path) -> transcribe_rs::OrtAccelerator {
    use transcribe_rs::OrtAccelerator;
    // transcribe-rs 0.3.12 omits DirectML in Auto and this build does not
    // enable transcribe-rs/ort-cuda, even when the ort crate has CUDA support.
    // Auto resolves to CPU to avoid DirectML GPU stalls/contention; explicit
    // DirectMl requests still select DirectML when `DirectML.dll` is present.
    let has_dml = cfg!(windows)
        && (path.with_file_name("DirectML.dll").is_file()
            || std::env::current_exe().is_ok_and(|p| p.with_file_name("DirectML.dll").is_file())
            || std::env::var_os("SystemRoot")
                .is_some_and(|p| PathBuf::from(p).join("System32/DirectML.dll").is_file()));
    match requested {
        AcceleratorMode::DirectMl if has_dml => OrtAccelerator::DirectMl,
        _ => OrtAccelerator::CpuOnly,
    }
}

// ORT can accept the DirectML option yet silently assign every node to CPU.
// Observe the actual graph placement during the serialized model load.
pub(crate) fn record_ort_placement(location: &str, message: &str) {
    if location.contains("VerifyEachNodeIsAssignedToAnEp")
        && message.contains("DmlExecutionProvider")
    {
        DML_PLACEMENT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn load_onnx<T>(
    root: &Path,
    requested: AcceleratorMode,
    load: impl Fn() -> Result<T, VoiceError>,
) -> Result<(T, &'static str), VoiceError> {
    let runtime = crate::models::ensure_ort_for_root(root)?;
    let _lock = ENGINE_LOAD
        .lock()
        .map_err(|_| VoiceError::Bridge("Engine lock poisoned".into()))?;
    let preferred = preferred_accelerator(requested, &runtime);
    let previous = transcribe_rs::get_ort_accelerator();
    let result = load_with_fallback(preferred, |accelerator| {
        transcribe_rs::set_ort_accelerator(accelerator);
        DML_PLACEMENT.store(false, std::sync::atomic::Ordering::Relaxed);
        let model = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&load))
            .map_err(|_| VoiceError::Bridge("ONNX model initialization panicked".into()))??;
        if accelerator == transcribe_rs::OrtAccelerator::DirectMl
            && !DML_PLACEMENT.load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(VoiceError::Bridge(
                "No DirectML node placement reported".into(),
            ));
        }
        Ok(model)
    });
    transcribe_rs::set_ort_accelerator(previous);
    result
}

fn load_with_fallback<T>(
    preferred: transcribe_rs::OrtAccelerator,
    mut load: impl FnMut(transcribe_rs::OrtAccelerator) -> Result<T, VoiceError>,
) -> Result<(T, &'static str), VoiceError> {
    use transcribe_rs::OrtAccelerator;
    if preferred == OrtAccelerator::DirectMl {
        match load(preferred) {
            Ok(model) => return Ok((model, "DirectML GPU")),
            Err(err) => tracing::warn!("DirectML unavailable, retrying with CPU: {err}"),
        }
    }
    load(OrtAccelerator::CpuOnly).map(|model| (model, "CPU"))
}

/// Unified multi-engine speech recognizer trait implemented by Parakeet V3, Moonshine, and Whisper.
pub trait SkyStrikeSpeechEngine: Send {
    fn kind(&self) -> SpeechEngineKind;
    fn actual_accelerator_label(&self) -> &'static str {
        "Unknown"
    }
    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        language: Option<&str>,
    ) -> Result<String, VoiceError>;
}

fn try_load_directml_onnx<T>(
    root: &Path,
    load: impl Fn() -> Result<T, VoiceError>,
) -> Result<Option<T>, VoiceError> {
    let runtime = crate::models::ensure_ort_for_root(root)?;
    if preferred_accelerator(AcceleratorMode::DirectMl, &runtime)
        != transcribe_rs::OrtAccelerator::DirectMl
    {
        return Ok(None);
    }
    let _lock = ENGINE_LOAD
        .lock()
        .map_err(|_| VoiceError::Bridge("Engine lock poisoned".into()))?;
    let previous = transcribe_rs::get_ort_accelerator();
    transcribe_rs::set_ort_accelerator(transcribe_rs::OrtAccelerator::DirectMl);
    DML_PLACEMENT.store(false, std::sync::atomic::Ordering::Relaxed);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&load))
        .map_err(|_| VoiceError::Bridge("ONNX model initialization panicked".into()))
        .and_then(|res| res)
        .and_then(|model| {
            if !DML_PLACEMENT.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(VoiceError::Bridge(
                    "No DirectML node placement reported".into(),
                ));
            }
            Ok(model)
        });
    transcribe_rs::set_ort_accelerator(previous);
    match result {
        Ok(model) => Ok(Some(model)),
        Err(err) => {
            tracing::warn!("DirectML unavailable, retrying with FastParakeetV3 CPU: {err}");
            Ok(None)
        }
    }
}

enum ParakeetBackend {
    FastCpu(Box<FastParakeetV3>),
    DirectMl(Box<ParakeetModel>),
}

/// NVIDIA Parakeet TDT 0.6B v3 INT8 local ONNX engine.
pub struct ParakeetV3Engine {
    model: ParakeetBackend,
    accelerator: &'static str,
}

impl ParakeetV3Engine {
    pub fn load(models_root: &Path, accelerator: AcceleratorMode) -> Result<Self, VoiceError> {
        crate::models::verify_cached_model(models_root, VoiceModelId::ParakeetV3Int8)?;
        let dir = model_dir(models_root, VoiceModelId::ParakeetV3Int8);
        // Resolve `Auto` to `CpuOnly` for fast, consistent latency with 0% GPU contention
        // against games; explicit `DirectMl` still honors DirectML with CPU fallback.
        let effective_accelerator =
            resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, accelerator);

        if effective_accelerator == AcceleratorMode::DirectMl
            && let Some(model) = try_load_directml_onnx(models_root, || {
                let mut model = ParakeetModel::load(&dir, &Quantization::Int8).map_err(|e| {
                    VoiceError::Bridge(format!(
                        "Parakeet V3 load failed from {}: {e}",
                        dir.display()
                    ))
                })?;
                // DirectML can fail during the first graph execution. Run silence
                // before committing a switch so those failures also retry on CPU.
                model
                    .transcribe_with(&[0.; 16_000], &ParakeetParams::default())
                    .map_err(|e| VoiceError::Bridge(format!("Parakeet warmup failed: {e}")))?;
                Ok(model)
            })?
        {
            return Ok(Self {
                model: ParakeetBackend::DirectMl(Box::new(model)),
                accelerator: "DirectML GPU",
            });
        }

        crate::models::ensure_ort_for_root(models_root)?;
        let fast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut model = FastParakeetV3::load(&dir)?;
            model
                .transcribe_samples(&[0.0; 16_000])
                .map_err(|e| VoiceError::Bridge(format!("Parakeet warmup failed: {e}")))?;
            Ok::<_, VoiceError>(model)
        }))
        .map_err(|_| VoiceError::Bridge("ONNX model initialization panicked".into()))??;

        Ok(Self {
            model: ParakeetBackend::FastCpu(Box::new(fast)),
            accelerator: "CPU",
        })
    }
}

impl SkyStrikeSpeechEngine for ParakeetV3Engine {
    fn actual_accelerator_label(&self) -> &'static str {
        self.accelerator
    }

    fn kind(&self) -> SpeechEngineKind {
        SpeechEngineKind::ParakeetV3
    }

    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        _language: Option<&str>,
    ) -> Result<String, VoiceError> {
        let audio = prepare_stt_audio(samples_16k);
        match &mut self.model {
            ParakeetBackend::FastCpu(model) => model.transcribe_samples(&audio),
            ParakeetBackend::DirectMl(model) => {
                let params = ParakeetParams {
                    timestamp_granularity: None,
                    ..Default::default()
                };
                let out = model
                    .transcribe_with(&audio, &params)
                    .map_err(|e| VoiceError::Bridge(format!("Parakeet V3 inference error: {e}")))?;
                Ok(out.text.trim().to_string())
            }
        }
    }
}

fn moonshine_max_tokens(sample_count: usize) -> usize {
    let duration_secs = (sample_count as f32) / 16_000.0;
    (duration_secs * 10.0).ceil().clamp(24.0, 256.0) as usize
}

/// UsefulSensors Moonshine Base ONNX edge engine (`encoder_model.onnx` + `decoder_model_merged.onnx`).
pub struct MoonshineEngine {
    model: MoonshineModel,
    accelerator: &'static str,
}

impl MoonshineEngine {
    pub fn load(models_root: &Path, accelerator: AcceleratorMode) -> Result<Self, VoiceError> {
        crate::models::verify_cached_model(models_root, VoiceModelId::MoonshineBase)?;
        let dir = model_dir(models_root, VoiceModelId::MoonshineBase);
        // `DmlExecutionProvider` with `ort 2.0.0-rc.12` corrupts Moonshine's merged KV-cache
        // decoder (`decoder_model_merged.onnx`) into gibberish and infinite repeat loops, so
        // ALWAYS force `AcceleratorMode::CpuOnly` regardless of the requested mode.
        let effective_accelerator =
            resolve_engine_accelerator(SpeechEngineKind::Moonshine, accelerator);
        let (model, accelerator) = load_onnx(models_root, effective_accelerator, || {
            let mut model = MoonshineModel::load(&dir, MoonshineVariant::Base, &Quantization::FP32)
                .map_err(|e| {
                    VoiceError::Bridge(format!(
                        "Moonshine Base load failed from {}: {e}",
                        dir.display()
                    ))
                })?;
            model
                .transcribe_with(
                    &[0.; 16_000],
                    &MoonshineParams {
                        language: None,
                        max_length: Some(4),
                    },
                )
                .map_err(|e| VoiceError::Bridge(format!("Moonshine warmup failed: {e}")))?;
            Ok(model)
        })?;
        Ok(Self { model, accelerator })
    }
}

impl SkyStrikeSpeechEngine for MoonshineEngine {
    fn actual_accelerator_label(&self) -> &'static str {
        self.accelerator
    }

    fn kind(&self) -> SpeechEngineKind {
        SpeechEngineKind::Moonshine
    }

    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        language: Option<&str>,
    ) -> Result<String, VoiceError> {
        let audio = prepare_stt_audio(samples_16k);
        // Moonshine's autoregressive decoder can enter infinite repetition loops
        // ("open open open...") if max_length is unconstrained; cap at ~10 tok/s.
        let max_tokens = moonshine_max_tokens(audio.len());
        let params = MoonshineParams {
            language: language.map(str::to_string),
            max_length: Some(max_tokens),
        };
        let out = self
            .model
            .transcribe_with(&audio, &params)
            .map_err(|e| VoiceError::Bridge(format!("Moonshine inference error: {e}")))?;
        Ok(collapse_decoder_repetition(&out.text))
    }
}

/// OpenAI Whisper multilingual fallback backed by an optional `whisperfile` sidecar server
/// (`ggml-small.bin`) or local OpenAI-compatible HTTP Whisper bridge
/// (`http://127.0.0.1:8788/v1/audio/transcriptions`).
pub struct WhisperFallbackEngine {
    sidecar: Option<Child>,
    http_endpoint: String,
}

impl WhisperFallbackEngine {
    pub fn load(config: &SpeechEngineConfig) -> Result<Self, VoiceError> {
        let whisper_dir = model_dir(&config.models_root, VoiceModelId::WhisperSmall);
        let spec = model_spec(VoiceModelId::WhisperSmall);
        let model_path = whisper_dir.join(spec.required_files[0]);

        let mut sidecar = None;
        let mut endpoint = config.whisper_endpoint.clone();

        if let Some(bin) = &config.whisperfile_binary {
            if !bin.is_file() || !model_path.is_file() {
                return Err(VoiceError::Bridge(
                    "Whisper sidecar or model file is missing".into(),
                ));
            }
            crate::models::verify_cached_model(&config.models_root, VoiceModelId::WhisperSmall)?;
            let gpu_flag = match config.accelerator {
                AcceleratorMode::CpuOnly => "disable",
                AcceleratorMode::Auto | AcceleratorMode::DirectMl | AcceleratorMode::Cuda => "auto",
            };
            let port = std::net::TcpListener::bind(("127.0.0.1", 0))
                .and_then(|s| s.local_addr())
                .map_err(|e| VoiceError::Bridge(e.to_string()))?
                .port();
            let mut command = Command::new(bin);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x08000000); // CREATE_NO_WINDOW
            }
            let child = command
                .arg("-m")
                .arg(&model_path)
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(port.to_string())
                .arg("--gpu")
                .arg(gpu_flag)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| VoiceError::Bridge(format!("Failed to launch whisperfile: {e}")))?;
            sidecar = Some(child);
            endpoint = format!("http://127.0.0.1:{port}/inference");
        }

        let mut engine = Self {
            sidecar,
            http_endpoint: endpoint,
        };
        let url = reqwest::Url::parse(&engine.http_endpoint).map_err(|_| {
            VoiceError::Bridge("Whisper requires a configured local server endpoint".into())
        })?;
        if !matches!(url.scheme(), "http" | "https")
            || !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
        {
            return Err(VoiceError::Bridge(
                "Whisper requires a configured local server endpoint".into(),
            ));
        }
        // A spawned process may take time to load the model. Check for early
        // exit and require a real transcript response to synthetic silence.
        if let Some(child) = engine.sidecar.as_mut() {
            let deadline = Instant::now() + Duration::from_secs(10);
            let port = url
                .port_or_known_default()
                .ok_or_else(|| VoiceError::Bridge("Invalid Whisper port".into()))?;
            let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            loop {
                if child
                    .try_wait()
                    .map_err(|e| VoiceError::Bridge(e.to_string()))?
                    .is_some()
                    || Instant::now() >= deadline
                {
                    return Err(VoiceError::Bridge("Whisper sidecar failed to start".into()));
                }
                if std::net::TcpStream::connect_timeout(&address, Duration::from_millis(100))
                    .is_ok()
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        engine.request(&[0; 16000], None, Duration::from_secs(10))?;
        Ok(engine)
    }

    fn request(
        &self,
        samples: &[i16],
        language: Option<&str>,
        timeout: Duration,
    ) -> Result<String, VoiceError> {
        let wav = encode_wav_pcm16(samples, 16_000);
        let endpoint = self.http_endpoint.clone();
        let lang = language.map(String::from);
        let server = self.sidecar.is_none();
        // The entire runtime lifetime (including Drop) stays off the caller's
        // Tokio thread. Never block_on a nested runtime inside the live session.
        std::thread::Builder::new()
            .name("skystrike-whisper".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| VoiceError::Bridge(e.to_string()))?;
                rt.block_on(async move {
                    let client = reqwest::Client::builder()
                        .timeout(timeout)
                        .no_proxy()
                        .redirect(reqwest::redirect::Policy::none())
                        .build()
                        .map_err(|e| VoiceError::Bridge(e.to_string()))?;
                    let file = reqwest::multipart::Part::bytes(wav)
                        .file_name("audio.wav")
                        .mime_str("audio/wav")
                        .map_err(|e| VoiceError::Bridge(e.to_string()))?;
                    let mut form = reqwest::multipart::Form::new()
                        .part("file", file)
                        .text("response_format", "json");
                    if server {
                        form = form.text("model", "whisper-1");
                    }
                    if let Some(lang) = lang {
                        form = form.text("language", lang);
                    }
                    let mut response =
                        client
                            .post(endpoint)
                            .multipart(form)
                            .send()
                            .await
                            .map_err(|e| {
                                VoiceError::Bridge(format!(
                                    "Local Whisper server unavailable: {}",
                                    e.without_url()
                                ))
                            })?;
                    if !response.status().is_success() {
                        return Err(VoiceError::Bridge(format!(
                            "Whisper server returned HTTP {}",
                            response.status()
                        )));
                    }
                    let mut bytes = Vec::new();
                    while let Some(chunk) = response
                        .chunk()
                        .await
                        .map_err(|e| VoiceError::Bridge(e.without_url().to_string()))?
                    {
                        if bytes.len() + chunk.len() > 1024 * 1024 {
                            return Err(VoiceError::Bridge("Whisper response too large".into()));
                        }
                        bytes.extend_from_slice(&chunk);
                    }
                    let json: serde_json::Value = serde_json::from_slice(&bytes)
                        .map_err(|_| VoiceError::Bridge("Invalid Whisper response".into()))?;
                    if !json["error"].is_null() {
                        return Err(VoiceError::Bridge("Whisper transcription failed".into()));
                    }
                    json["text"]
                        .as_str()
                        .map(|s| s.trim().to_string())
                        .ok_or_else(|| VoiceError::Bridge("Missing Whisper transcript".into()))
                })
            })
            .map_err(|e| VoiceError::Bridge(e.to_string()))?
            .join()
            .map_err(|_| VoiceError::Bridge("Whisper worker stopped".into()))?
    }
}

impl Drop for WhisperFallbackEngine {
    fn drop(&mut self) {
        if let Some(mut child) = self.sidecar.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl SkyStrikeSpeechEngine for WhisperFallbackEngine {
    fn kind(&self) -> SpeechEngineKind {
        SpeechEngineKind::Whisper
    }

    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        language: Option<&str>,
    ) -> Result<String, VoiceError> {
        self.request(samples_16k, language, Duration::from_secs(30))
    }

    fn actual_accelerator_label(&self) -> &'static str {
        "Local server"
    }
}

/// Stateful Handy-compatible multi-engine recognizer caching the active loaded model.
pub struct LocalMultiEngineRecognizer {
    config: SpeechEngineConfig,
    loaded: Option<(SpeechEngineKind, Box<dyn SkyStrikeSpeechEngine>)>,
    pub last_transcribe_ms: Option<u32>,
}

impl LocalMultiEngineRecognizer {
    pub fn new(config: SpeechEngineConfig) -> Self {
        Self {
            config,
            loaded: None,
            last_transcribe_ms: None,
        }
    }

    pub fn config(&self) -> &SpeechEngineConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: SpeechEngineConfig) {
        if let Err(err) = self.try_set_config(config) {
            tracing::warn!("Speech configuration unchanged: {err}");
        }
    }

    /// Keep the working configuration and cached recognizer alive until a
    /// replacement has loaded successfully, including a Whisper endpoint probe.
    pub fn try_set_config(&mut self, config: SpeechEngineConfig) -> Result<(), VoiceError> {
        let effective_acc_old =
            resolve_engine_accelerator(self.config.engine, self.config.accelerator);
        let effective_acc_new = resolve_engine_accelerator(config.engine, config.accelerator);
        let whisper_changed = config.engine == SpeechEngineKind::Whisper
            && (self.config.whisper_endpoint != config.whisper_endpoint
                || self.config.whisperfile_binary != config.whisperfile_binary);
        let engine_changed = self.config.engine != config.engine
            || self.config.models_root != config.models_root
            || effective_acc_old != effective_acc_new
            || whisper_changed;
        if engine_changed || self.loaded.is_none() {
            let mut replacement = Self::new(config);
            // Automatic startup can use a cached Moonshine fallback. An
            // explicit change from a working engine must load the requested one.
            if self.loaded.is_some()
                && self.config.engine != replacement.config.engine
                && replacement.resolve_ready_engine()? != replacement.config.engine
            {
                return Err(VoiceError::Bridge(format!(
                    "{} is not installed. The active recognizer is unchanged.",
                    replacement.config.engine.display_name()
                )));
            }
            replacement.warmup_active_engine()?;
            *self = replacement;
        } else if self.loaded_engine_kind() != Some(config.engine)
            && self.resolve_ready_engine().ok() == Some(config.engine)
        {
            // A previously missing preferred model may now be installed.
            self.warmup_active_engine()?;
            self.config = config;
        } else {
            self.config = config;
        }
        Ok(())
    }

    /// Before warmup this returns the selected engine. Use loaded_engine_kind
    /// to distinguish an unloaded recognizer from a ready one.
    pub fn actual_engine(&self) -> SpeechEngine {
        self.loaded_engine_kind().unwrap_or(self.config.engine)
    }

    pub fn actual_accelerator_label(&self) -> &'static str {
        self.loaded.as_ref().map_or("Not loaded", |(_, engine)| {
            engine.actual_accelerator_label()
        })
    }

    pub fn loaded_engine_kind(&self) -> Option<SpeechEngineKind> {
        self.loaded.as_ref().map(|(kind, _)| *kind)
    }

    /// Resolves which local engine will actually handle speech given installed model files,
    /// falling back from Parakeet V3 -> Moonshine Base when only the lighter model is cached.
    pub fn resolve_ready_engine(&self) -> Result<SpeechEngineKind, VoiceError> {
        let preferred = self.config.engine;
        let preferred_status = inspect_model_status(&self.config.models_root, preferred.model_id());
        if preferred_status.is_ready() || preferred == SpeechEngineKind::Whisper {
            return Ok(preferred);
        }

        if preferred == SpeechEngineKind::ParakeetV3
            && inspect_model_status(&self.config.models_root, VoiceModelId::MoonshineBase)
                .is_ready()
        {
            return Ok(SpeechEngineKind::Moonshine);
        }

        Err(VoiceError::Bridge(format!(
            "{} voice model is not downloaded yet (status: {})",
            model_spec(preferred.model_id()).title,
            match preferred_status {
                ModelInstallStatus::Missing => "Downloading or missing",
                ModelInstallStatus::Partial { .. } => "Incomplete",
                ModelInstallStatus::Corrupt { ref reason } => reason.as_str(),
                ModelInstallStatus::Ready { .. } => "Ready",
            }
        )))
    }

    /// Hot-loads the active speech model in-process as soon as ONNX Runtime and weights arrive.
    pub fn warmup_active_engine(&mut self) -> Result<SpeechEngineKind, VoiceError> {
        let target_kind = self.resolve_ready_engine()?;
        let need_reload = self.loaded.as_ref().is_none_or(|(k, _)| *k != target_kind);
        if need_reload {
            let engine: Box<dyn SkyStrikeSpeechEngine> = match target_kind {
                SpeechEngineKind::ParakeetV3 => Box::new(ParakeetV3Engine::load(
                    &self.config.models_root,
                    self.config.accelerator,
                )?),
                SpeechEngineKind::Moonshine => Box::new(MoonshineEngine::load(
                    &self.config.models_root,
                    self.config.accelerator,
                )?),
                SpeechEngineKind::Whisper => Box::new(WhisperFallbackEngine::load(&self.config)?),
            };
            self.loaded = Some((target_kind, engine));
            self.last_transcribe_ms = None;
        }
        Ok(target_kind)
    }

    /// Loads (or reuses) the selected speech engine and transcribes `16 kHz` mono PCM16 audio.
    pub fn transcribe_command(
        &mut self,
        samples: &[i16],
    ) -> Result<TranscriptionOutput, VoiceError> {
        if self.actual_engine() != SpeechEngineKind::ParakeetV3 {
            return self.transcribe_16k_pcm16(samples);
        }
        // Very quiet commands otherwise miss both the gain and edge alignment
        // thresholds. Do not change the original VAD timing or shared PCM.
        let boosted = if samples.iter().all(|s| s.unsigned_abs() <= 256) {
            quiet_command_gain(samples).map(|gain| amplify_command(samples, gain))
        } else {
            None
        };
        let window = command_audio(boosted.as_deref().unwrap_or(samples));
        let mut output = self.transcribe_16k_pcm16(&window)?;
        if output.text.trim().is_empty()
            && output.engine_used == SpeechEngineKind::ParakeetV3
            && let Some(gain) = quiet_command_gain(samples)
        {
            // One local retry, using the original margins and all internal gaps.
            // Never retry errors, replace recognized text or change engines.
            let retry = amplify_command(samples, gain);
            if *window != retry {
                let alternate = self.transcribe_16k_pcm16(&retry)?;
                output.stt_ms += alternate.stt_ms;
                self.last_transcribe_ms = Some(output.stt_ms as u32);
                if alternate.text.split_whitespace().count() >= 2
                    || alternate
                        .text
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .eq_ignore_ascii_case("stop")
                {
                    output.text = alternate.text;
                }
            }
        }
        Ok(output)
    }

    pub fn transcribe_16k_pcm16(
        &mut self,
        samples_16k: &[i16],
    ) -> Result<TranscriptionOutput, VoiceError> {
        if samples_16k.is_empty() {
            return Ok(TranscriptionOutput {
                text: String::new(),
                engine_used: self.actual_engine(),
                stt_ms: 0.0,
                accelerator_label: self.actual_accelerator_label().to_string(),
            });
        }

        let target_kind = match self.loaded_engine_kind() {
            Some(kind) => kind,
            None => self.warmup_active_engine()?,
        };

        let start = Instant::now();
        let lang = self.config.language.as_deref();
        let text = match self.loaded.as_mut() {
            Some((_, engine)) => engine.transcribe_pcm16(samples_16k, lang)?,
            None => return Err(VoiceError::Bridge("Speech engine failed to cache".into())),
        };

        let elapsed = start.elapsed();
        self.last_transcribe_ms = Some(elapsed.as_millis().min(u32::MAX as u128) as u32);
        Ok(TranscriptionOutput {
            text,
            engine_used: target_kind,
            stt_ms: elapsed.as_secs_f64() * 1000.0,
            accelerator_label: self.actual_accelerator_label().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_command_retries_once_only_after_blank_on_modulated_voice() {
        struct Mock(Vec<&'static str>);
        impl SkyStrikeSpeechEngine for Mock {
            fn kind(&self) -> SpeechEngineKind {
                SpeechEngineKind::ParakeetV3
            }
            fn transcribe_pcm16(
                &mut self,
                _: &[i16],
                _: Option<&str>,
            ) -> Result<String, VoiceError> {
                Ok(self.0.remove(0).to_owned())
            }
        }
        let run = |pcm: &[i16], texts| {
            let mut r = LocalMultiEngineRecognizer::new(SpeechEngineConfig::default());
            r.loaded = Some((SpeechEngineKind::ParakeetV3, Box::new(Mock(texts))));
            r.transcribe_command(pcm).unwrap().text
        };
        let wave = |levels: &[i16]| -> Vec<i16> {
            (0..16_000)
                .map(|k| {
                    (f32::from(levels[(k / 320) % levels.len()]) * (k as f32 * 0.09).sin()) as i16
                })
                .collect()
        };
        let voice = wave(&[0, 50, 1000, 400, 0]);
        assert_eq!(run(&voice, vec!["", "scroll up"]), "scroll up");
        assert_eq!(run(&voice, vec!["", "click"]), "");
        assert_eq!(run(&voice, vec!["", ""]), "");
        assert_eq!(run(&voice, vec!["keep going"]), "keep going");
        let mut click = vec![0; 16_000];
        click[7500] = 500;
        let hiss: Vec<i16> = (0_u32..16000)
            .map(|i| ((i.wrapping_mul(2654435761) >> 23) as i16) - 256)
            .collect();
        for pcm in [
            wave(&[0]),
            wave(&[100]),
            wave(&[0, 0, 4, 9]),
            hiss,
            click,
            vec![124; 16_000],
        ] {
            assert_eq!(quiet_command_gain(&pcm), None);
            assert_eq!(run(&pcm, vec![""]), "");
        }
    }

    #[test]
    #[cfg(windows)]
    #[ignore = "requires cached Parakeet V3 and offline Windows synthesis"]
    fn quiet_command_synthetic() {
        let root = PathBuf::from(std::env::var_os("SKYSTRIKE_SPEECH_TEST_MODELS").unwrap());
        ensure_ort_initialized(&root, AcceleratorMode::Auto).unwrap();
        let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
            models_root: root,
            ..Default::default()
        });
        for phrase in [
            "Open Paint and draw a dog.",
            "Scroll down.",
            "Don't stop drawing.",
        ] {
            let (rate, speech) = crate::tts::synthesize_text_to_pcm16(phrase, None).unwrap();
            let speech = crate::wasapi::resample_mono_i16(&speech, rate, 16000);
            let peak = speech.iter().map(|x| x.unsigned_abs()).max().unwrap();
            for level in [1000, 200, 80, 40] {
                let mut pcm = vec![0_i16; 8000];
                pcm.extend(
                    speech
                        .iter()
                        .map(|x| (i32::from(*x) * level / i32::from(peak)) as i16),
                );
                pcm.extend(vec![0_i16; 5400]);
                let first = rec.transcribe_16k_pcm16(&command_audio(&pcm)).unwrap();
                let stereo: Vec<_> = pcm.iter().flat_map(|&x| [x, -x]).collect();
                assert!(stereo.as_chunks::<2>().0.iter().all(|s| s[0] + s[1] == 0));
                let recovered = crate::wasapi::downmix_i16_to_mono_i16(&stereo, 2);
                assert_eq!(recovered, pcm);
                let again = rec.transcribe_command(&recovered).unwrap();
                assert_eq!(again.engine_used, SpeechEngineKind::ParakeetV3);
                let normal = |s: &str| {
                    s.chars()
                        .filter(|c| c.is_alphanumeric())
                        .flat_map(char::to_lowercase)
                        .collect::<String>()
                };
                assert_eq!(normal(&again.text), normal(phrase), "level {level}");
                eprintln!(
                    "synthetic {phrase} peak {level}: {:?} adjusted {:?} gain {:?}",
                    first.text,
                    again.text,
                    quiet_command_gain(&pcm)
                );
            }
        }
    }

    #[test]
    fn stable_low_noise_is_not_mistaken_for_voice_at_both_edges() {
        let noise = |frames: usize| {
            (0..frames)
                .map(|i| if i % 2 == 0 { 82 } else { -82 })
                .collect::<Vec<i16>>()
        };
        let speak = |n| [noise(n), vec![8_000; 3200], noise(n)].concat();
        assert_eq!(command_window(&speak(8400)), command_window(&speak(5000)));
        let mut initial = speak(8400);
        initial[0] = 1500;
        assert!(command_window(&initial).contains(&1500));
    }

    #[test]
    fn command_audio_only_shortens_near_silence_between_words() {
        let before = vec![12_000; 450];
        let after = vec![-90; 320];
        let sample = |silence: usize, level: i16| {
            [before.clone(), vec![level; silence], after.clone()].concat()
        };
        let gap = sample(16 * 830, 0);
        let short = sample(16 * 200, 0);
        assert_eq!(command_audio(&gap), command_window(&short));
        let quiet = sample(16 * 830, 30);
        assert_eq!(command_audio(&quiet), command_window(&quiet));
        let brief = sample(16 * 420, 0);
        assert_eq!(command_audio(&brief), command_window(&brief));
        assert_eq!(command_audio(&[0; 16_000]).len(), 16_000);
    }

    #[test]
    fn command_window_retains_quiet_syllables_and_internal_pauses() {
        let body = [
            vec![65; 670],
            vec![18000; 1600],
            vec![0; 12000],
            vec![-600; 310],
        ]
        .concat();
        let expected = command_window(&body);
        assert!(expected.windows(body.len()).any(|w| w == body));
        for lead in [20, 300, 3000, 8900] {
            let samples = [vec![0; lead], body.clone(), vec![0; 9120]].concat();
            assert_eq!(command_window(&samples), expected);
        }
        assert_eq!(command_window(&[0; 90]).len(), 90);
        assert!(command_window(&[]).is_empty());
    }

    #[test]
    fn directml_tries_first_then_records_the_real_fallback() {
        use transcribe_rs::OrtAccelerator::*;
        let mut attempts = vec![];
        let (actual, label) = load_with_fallback(DirectMl, |mode| {
            attempts.push(mode);
            if mode == DirectMl {
                Err(VoiceError::Bridge("no GPU".into()))
            } else {
                Ok(mode)
            }
        })
        .unwrap();
        assert_eq!(attempts, [DirectMl, CpuOnly]);
        assert_eq!(actual, CpuOnly);
        assert_eq!(label, "CPU");
        assert_eq!(load_with_fallback(DirectMl, Ok).unwrap().1, "DirectML GPU");
        assert_eq!(load_with_fallback(CpuOnly, Ok).unwrap().1, "CPU");
    }

    #[test]
    fn try_set_config_skips_reload_when_effective_accelerator_or_unused_whisper_fields_change() {
        struct StubParakeet;
        impl SkyStrikeSpeechEngine for StubParakeet {
            fn kind(&self) -> SpeechEngineKind {
                SpeechEngineKind::ParakeetV3
            }
            fn actual_accelerator_label(&self) -> &'static str {
                "CPU"
            }
            fn transcribe_pcm16(
                &mut self,
                _: &[i16],
                _: Option<&str>,
            ) -> Result<String, VoiceError> {
                Ok("ok".into())
            }
        }
        let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
            engine: SpeechEngineKind::ParakeetV3,
            accelerator: AcceleratorMode::Auto,
            ..Default::default()
        });
        rec.loaded = Some((SpeechEngineKind::ParakeetV3, Box::new(StubParakeet)));
        rec.last_transcribe_ms = Some(42);

        // Auto -> CpuOnly resolves to CpuOnly for ParakeetV3, and Whisper fields are ignored.
        let mut next = rec.config().clone();
        next.accelerator = AcceleratorMode::CpuOnly;
        next.whisper_endpoint = "http://127.0.0.1:9999/v1/audio/transcriptions".into();
        next.whisperfile_binary = Some(PathBuf::from("whisperfile.exe"));
        rec.try_set_config(next).unwrap();
        assert_eq!(rec.loaded_engine_kind(), Some(SpeechEngineKind::ParakeetV3));
        assert_eq!(rec.last_transcribe_ms, Some(42));
        assert_eq!(rec.config().accelerator, AcceleratorMode::CpuOnly);
        assert_eq!(
            rec.config().whisper_endpoint,
            "http://127.0.0.1:9999/v1/audio/transcriptions"
        );

        // Moonshine always resolves to CpuOnly regardless of requested accelerator.
        let mut moon = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
            engine: SpeechEngineKind::Moonshine,
            accelerator: AcceleratorMode::Auto,
            ..Default::default()
        });
        moon.loaded = Some((SpeechEngineKind::Moonshine, Box::new(StubParakeet)));
        moon.last_transcribe_ms = Some(19);
        let mut moon_next = moon.config().clone();
        moon_next.accelerator = AcceleratorMode::DirectMl;
        moon.try_set_config(moon_next).unwrap();
        assert_eq!(moon.last_transcribe_ms, Some(19));
        assert_eq!(moon.config().accelerator, AcceleratorMode::DirectMl);
    }

    #[test]
    fn rejected_switch_keeps_loaded_fallback_and_timing() {
        struct Working;
        impl SkyStrikeSpeechEngine for Working {
            fn kind(&self) -> SpeechEngineKind {
                SpeechEngineKind::Moonshine
            }
            fn actual_accelerator_label(&self) -> &'static str {
                "CPU"
            }
            fn transcribe_pcm16(
                &mut self,
                _: &[i16],
                _: Option<&str>,
            ) -> Result<String, VoiceError> {
                Ok("hello".into())
            }
        }
        let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig::default());
        rec.loaded = Some((SpeechEngineKind::Moonshine, Box::new(Working)));
        let result = rec.transcribe_16k_pcm16(&[1, 2]).unwrap();
        assert_eq!(result.engine_used, SpeechEngineKind::Moonshine);
        assert_eq!(result.accelerator_label, "CPU");
        assert!(rec.last_transcribe_ms.is_some());
        let mut invalid = rec.config().clone();
        invalid.engine = SpeechEngineKind::Whisper;
        invalid.whisper_endpoint.clear();
        assert!(rec.try_set_config(invalid).is_err());
        assert_eq!(rec.config().engine, SpeechEngineKind::ParakeetV3);
        assert_eq!(rec.actual_engine(), SpeechEngineKind::Moonshine);
        assert_eq!(rec.transcribe_16k_pcm16(&[1]).unwrap().text, "hello");
    }

    #[tokio::test]
    async fn invalid_whisper_settings_are_never_reported_as_ready() {
        for endpoint in [
            "",
            "http://example.org/whisper",
            "http://user@localhost/v1",
            "file:///test",
        ] {
            let config = SpeechEngineConfig {
                engine: SpeechEngineKind::Whisper,
                whisper_endpoint: endpoint.into(),
                ..Default::default()
            };
            let mut rec = LocalMultiEngineRecognizer::new(config.clone());
            assert!(rec.try_set_config(config).is_err());
            assert!(rec.loaded_engine_kind().is_none());
            assert_eq!(rec.actual_accelerator_label(), "Not loaded");
            assert_eq!(rec.last_transcribe_ms, None);
        }
    }

    #[tokio::test]
    async fn whisper_can_load_transcribe_and_drop_in_a_tokio_session() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let config = SpeechEngineConfig {
            engine: SpeechEngineKind::Whisper,
            whisper_endpoint: format!(
                "http://{}/v1/audio/transcriptions",
                listener.local_addr().unwrap()
            ),
            ..Default::default()
        };
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                loop {
                    let mut buf = [0; 8192];
                    let n = socket.read(&mut buf).unwrap();
                    assert!(n > 0);
                    request.extend_from_slice(&buf[..n]);
                    if request.ends_with(b"--\r\n") {
                        break;
                    }
                }
                let reply = r#"{"text":"hi"}"#;
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
        });
        let mut engine = WhisperFallbackEngine::load(&config).unwrap();
        assert_eq!(engine.transcribe_pcm16(&[1, 2], None).unwrap(), "hi");
        drop(engine);
        server.join().unwrap();
    }

    #[test]
    #[ignore = "requires cached ONNX Runtime, Silero and Parakeet models"]
    fn installed_voice_smoke() {
        let root = default_models_root();
        let vad = model_dir(&root, VoiceModelId::SileroVadV4).join("silero_vad_v4.onnx");
        let mut silero = crate::neural_vad::SileroNeuralVad::load(&vad, 0.45).unwrap();
        assert!(silero.speech_probability(&[0; 480]).unwrap() < 0.45);
        assert_eq!(
            crate::models::ensure_ort_initialized().unwrap(),
            crate::models::ensure_ort_initialized().unwrap()
        );
        let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig::default());
        let result = rec.transcribe_16k_pcm16(&[0; 16000]).unwrap();
        assert_eq!(result.engine_used, SpeechEngineKind::ParakeetV3);
        assert!(matches!(
            result.accelerator_label.as_str(),
            "DirectML GPU" | "CPU"
        ));
        eprintln!("Cached voice test: {result:?}");
        #[cfg(windows)]
        {
            let (rate, speech) =
                crate::tts::synthesize_text_to_pcm16("Scroll down.", None).unwrap();
            let pcm = crate::wasapi::resample_mono_i16(&speech, rate, 16_000);
            assert!(!pcm.is_empty());
            let mut detector = crate::neural_vad::HybridVoiceDetector::new(16_000);
            detector.attach_silero(silero);
            let mut audio = vec![0; 3200];
            audio.extend_from_slice(&pcm);
            audio.extend_from_slice(&[0; 16_000]);
            let events: Vec<_> = audio
                .chunks(320)
                .flat_map(|chunk| detector.feed(chunk))
                .collect();
            assert!(events.contains(&crate::vad::VadSignal::SpeechStart));
            assert!(
                events
                    .iter()
                    .any(|signal| matches!(signal, crate::vad::VadSignal::SpeechEnd { .. }))
            );
            let spoken = rec.transcribe_16k_pcm16(&pcm).unwrap();
            eprintln!("Synthesized test: {spoken:?}");
            assert!(spoken.text.to_lowercase().contains("scroll down"));
            assert_eq!(spoken.accelerator_label, result.accelerator_label);
            let mut cpu = rec.config().clone();
            cpu.accelerator = AcceleratorMode::CpuOnly;
            rec.try_set_config(cpu).unwrap();
            assert_eq!(rec.actual_accelerator_label(), "CPU");
            assert_eq!(rec.last_transcribe_ms, None);
            let cpu_result = rec.transcribe_16k_pcm16(&pcm).unwrap();
            eprintln!("CPU test: {cpu_result:?}");
            assert!(cpu_result.text.to_lowercase().contains("scroll down"));
        }
    }

    #[test]
    fn prepare_stt_audio_preserves_length_removes_dc_and_boosts_only_quiet_speech() {
        assert!(prepare_stt_audio(&[]).is_empty());

        // 1. Quiet word onset + normal speech + quiet word ending + trailing silence:
        //    must preserve 100% of samples (zero destructive cropping) and leave
        //    normal-level speech amplitude untouched.
        let mut normal = Vec::with_capacity(40_000);
        // Quiet onset (~0.025 peak) simulating soft leading syllable ("It").
        for i in 0..4_800 {
            normal.push(((i as f32 * 0.25).sin() * 820.0) as i16);
        }
        // Normal speech body (~0.35 peak >= 0.18, zero gain boost expected).
        for i in 0..8_000 {
            normal.push(((i as f32 * 0.25).sin() * 11_469.0) as i16);
        }
        // Quiet ending (~0.025 peak) simulating soft trailing consonant ("-cord", "app").
        for i in 0..3_200 {
            normal.push(((i as f32 * 0.25).sin() * 820.0) as i16);
        }
        normal.extend(vec![0i16; 24_000]); // trailing silence preserved intact
        let prepared_normal = prepare_stt_audio(&normal);
        assert_eq!(
            prepared_normal.len(),
            normal.len(),
            "prepare_stt_audio must preserve full sample length without cropping quiet tails"
        );
        let normal_peak = prepared_normal.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            (normal_peak - 0.35).abs() < 0.015,
            "normal speech should remain unboosted, peak={normal_peak}"
        );
        let tail_peak = prepared_normal[12_800..16_000]
            .iter()
            .fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            tail_peak > 0.02,
            "quiet trailing syllable must remain intact, tail_peak={tail_peak}"
        );

        // 2. DC offset removal with zero phase shift on normal speech.
        let dc_offset: i16 = 3_277; // ~+0.10 DC bias
        let zero_dc: Vec<i16> = (0..8_000)
            .map(|i| ((i as f32 * std::f32::consts::TAU / 64.0).sin() * 8_192.0) as i16)
            .collect();
        let biased: Vec<i16> = zero_dc.iter().map(|&s| s + dc_offset).collect();
        let cleaned = prepare_stt_audio(&biased);
        assert_eq!(cleaned.len(), biased.len());
        let cleaned_mean = cleaned.iter().sum::<f32>() / (cleaned.len() as f32);
        assert!(
            cleaned_mean.abs() < 1e-4,
            "DC offset should be removed, mean={cleaned_mean}"
        );
        let reference = pcm16_to_f32(&zero_dc);
        let max_phase_err = cleaned
            .iter()
            .zip(&reference)
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_phase_err < 1e-3,
            "DC removal must not introduce phase distortion, max_err={max_phase_err}"
        );

        // 3. Very quiet speech (0.008 < peak < 0.18) gets bounded boost:
        //    (a) 0.08 peak hits 4.0x cap -> ~0.32 peak
        let very_quiet: Vec<i16> = (0..8_000)
            .map(|i| ((i as f32 * 0.25).sin() * 2_621.0) as i16)
            .collect();
        let boosted_capped = prepare_stt_audio(&very_quiet);
        assert_eq!(boosted_capped.len(), very_quiet.len());
        let capped_peak = boosted_capped.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            (capped_peak - 0.32).abs() < 0.015,
            "expected 4.0x capped boost (~0.32), peak={capped_peak}"
        );

        //    (b) 0.15 peak boosts cleanly to 0.55 target peak (< 4.0x gain)
        let mod_quiet: Vec<i16> = (0..8_000)
            .map(|i| ((i as f32 * 0.25).sin() * 4_915.0) as i16)
            .collect();
        let boosted_target = prepare_stt_audio(&mod_quiet);
        assert_eq!(boosted_target.len(), mod_quiet.len());
        let target_peak = boosted_target.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            (target_peak - 0.55).abs() < 0.01,
            "expected 0.55 target peak boost, peak={target_peak}"
        );

        // 4. Low room-noise floor (peak <= 0.008) is NOT boosted.
        let noise_floor: Vec<i16> = (0..4_000)
            .map(|i| ((i as f32 * 0.25).sin() * 131.0) as i16)
            .collect();
        let prepared_noise = prepare_stt_audio(&noise_floor);
        let noise_peak = prepared_noise.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(
            noise_peak < 0.006,
            "room silence must not be amplified, noise_peak={noise_peak}"
        );
    }

    #[test]
    fn collapse_decoder_repetition_and_moonshine_max_tokens_work() {
        assert_eq!(
            collapse_decoder_repetition("open open open open open open open open"),
            "open"
        );
        assert_eq!(
            collapse_decoder_repetition("click the button button button button button"),
            "click the button"
        );
        assert_eq!(
            collapse_decoder_repetition("open google chrome"),
            "open google chrome"
        );
        assert_eq!(
            collapse_decoder_repetition("Message blue on Discord."),
            "Message blue on Discord."
        );
        assert_eq!(
            collapse_decoder_repetition("It just said the target changed"),
            "It just said the target changed"
        );
        assert_eq!(
            collapse_decoder_repetition("very very good morning everyone"),
            "very very good morning everyone"
        );

        assert_eq!(moonshine_max_tokens(0), 24);
        assert_eq!(moonshine_max_tokens(16_000), 24);
        assert_eq!(moonshine_max_tokens(16_000 * 5), 50);
        assert_eq!(moonshine_max_tokens(16_000 * 60), 256);
    }

    #[test]
    fn accelerator_routing_prefers_cpu_for_moonshine_and_auto_parakeet() {
        use transcribe_rs::OrtAccelerator;

        // Moonshine ALWAYS forces CPU regardless of requested mode.
        for mode in AcceleratorMode::ALL {
            assert_eq!(
                resolve_engine_accelerator(SpeechEngineKind::Moonshine, *mode),
                AcceleratorMode::CpuOnly,
                "Moonshine must always force CpuOnly (requested {mode:?})"
            );
        }

        // Parakeet V3 resolves Auto -> CpuOnly while preserving explicit DirectML.
        assert_eq!(
            resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, AcceleratorMode::Auto),
            AcceleratorMode::CpuOnly
        );
        assert_eq!(
            resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, AcceleratorMode::CpuOnly),
            AcceleratorMode::CpuOnly
        );
        assert_eq!(
            resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, AcceleratorMode::DirectMl),
            AcceleratorMode::DirectMl
        );
        assert_eq!(
            resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, AcceleratorMode::Cuda),
            AcceleratorMode::Cuda
        );

        // preferred_accelerator resolves Auto/CpuOnly/Cuda to CpuOnly.
        let dummy_ort = Path::new("onnxruntime.dll");
        assert_eq!(
            preferred_accelerator(AcceleratorMode::Auto, dummy_ort),
            OrtAccelerator::CpuOnly
        );
        assert_eq!(
            preferred_accelerator(AcceleratorMode::CpuOnly, dummy_ort),
            OrtAccelerator::CpuOnly
        );
        assert_eq!(
            preferred_accelerator(AcceleratorMode::Cuda, dummy_ort),
            OrtAccelerator::CpuOnly
        );

        #[cfg(windows)]
        {
            let temp_dir = std::env::temp_dir().join(format!(
                "skystrike_dml_routing_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&temp_dir).unwrap();
            std::fs::write(temp_dir.join("DirectML.dll"), b"").unwrap();
            let fake_ort = temp_dir.join("onnxruntime.dll");

            assert_eq!(
                preferred_accelerator(AcceleratorMode::DirectMl, &fake_ort),
                OrtAccelerator::DirectMl
            );
            assert_eq!(
                preferred_accelerator(
                    resolve_engine_accelerator(
                        SpeechEngineKind::ParakeetV3,
                        AcceleratorMode::DirectMl,
                    ),
                    &fake_ort,
                ),
                OrtAccelerator::DirectMl
            );
            assert_eq!(
                preferred_accelerator(
                    resolve_engine_accelerator(SpeechEngineKind::ParakeetV3, AcceleratorMode::Auto),
                    &fake_ort,
                ),
                OrtAccelerator::CpuOnly
            );
            assert_eq!(
                preferred_accelerator(
                    resolve_engine_accelerator(
                        SpeechEngineKind::Moonshine,
                        AcceleratorMode::DirectMl,
                    ),
                    &fake_ort,
                ),
                OrtAccelerator::CpuOnly
            );

            let _ = std::fs::remove_dir_all(&temp_dir);
        }
    }

    #[test]
    fn pcm16_conversion_and_missing_model_diagnostics_work() {
        let f = pcm16_to_f32(&[0, 16384, -32768]);
        assert!((f[0] - 0.0).abs() < 1e-6);
        assert!((f[1] - 0.5).abs() < 1e-4);
        assert!((f[2] + 1.0).abs() < 1e-4);

        let empty_root = std::env::temp_dir().join(format!(
            "skystrike_engine_missing_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let mut rec = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
            models_root: empty_root,
            ..SpeechEngineConfig::default()
        });
        let err = rec.transcribe_16k_pcm16(&[1000, -1000, 500]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Parakeet V3"), "unexpected diagnostic: {msg}");
    }
}
