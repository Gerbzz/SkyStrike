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
use transcribe_rs::onnx::parakeet::{ParakeetModel, ParakeetParams, TimestampGranularity};

use crate::VoiceError;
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

/// Conditions `16 kHz` mono PCM16 speech audio for local ONNX ASR models:
/// 1. First-order ~80 Hz high-pass filter removing DC offset and PC fan/desk rumble.
/// 2. Trims excessive leading/trailing silence (such as the `1,450 ms` VAD hangover) down to
///    `220 ms` padding so encoder-decoder models like Moonshine don't spiral on dead air.
/// 3. Gentle bounded peak normalization (max `4×` boost) for quiet headset microphones without
///    amplifying pure room silence.
pub fn prepare_stt_audio(samples_16k: &[i16]) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }
    let raw = pcm16_to_f32(samples_16k);
    // 1. ~80 Hz first-order high-pass filter @ 16 kHz (alpha = 0.969).
    const HP_ALPHA: f32 = 0.969;
    let mut hp = Vec::with_capacity(raw.len());
    let mut prev_x = 0.0_f32;
    let mut prev_y = 0.0_f32;
    let mut peak = 0.0_f32;
    for &x in &raw {
        let y = HP_ALPHA * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        let a = y.abs();
        if a > peak {
            peak = a;
        }
        hp.push(y);
    }

    // 2. Trim excessive leading/trailing silence beyond 220 ms (3,520 samples @ 16 kHz)
    //    when real speech is present, keeping at least 0.5 s for short commands.
    let pad = 3_520usize;
    let frame = 320usize; // 20 ms
    let trimmed: &[f32] = if hp.len() > pad * 2 + frame && peak > 0.015 {
        let energy_thresh = (peak * 0.08).max(0.008);
        let mut first_active = None;
        let mut last_active = None;
        for (idx, chunk) in hp.chunks(frame).enumerate() {
            let rms = (chunk.iter().map(|&s| s * s).sum::<f32>() / (chunk.len() as f32)).sqrt();
            if rms >= energy_thresh {
                if first_active.is_none() {
                    first_active = Some(idx * frame);
                }
                last_active = Some((idx + 1) * frame);
            }
        }
        if let (Some(start), Some(end)) = (first_active, last_active) {
            let s = start.saturating_sub(pad);
            let e = (end + pad).min(hp.len());
            if e > s { &hp[s..e] } else { &hp }
        } else {
            &hp
        }
    } else {
        &hp
    };

    // 3. Gentle bounded gain normalization for quiet headset microphones (peak 0.02..0.55 -> 0.72).
    let trimmed_peak = trimmed.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    if trimmed_peak > 0.02 && trimmed_peak < 0.55 {
        let gain = (0.72 / trimmed_peak).min(4.0);
        trimmed
            .iter()
            .map(|&s| (s * gain).clamp(-1.0, 1.0))
            .collect()
    } else {
        trimmed.to_vec()
    }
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

fn preferred_accelerator(requested: AcceleratorMode, path: &Path) -> transcribe_rs::OrtAccelerator {
    use transcribe_rs::OrtAccelerator;
    // transcribe-rs 0.3.12 omits DirectML in Auto and this build does not
    // enable transcribe-rs/ort-cuda, even when the ort crate has CUDA support.
    let has_dml = cfg!(windows)
        && (path.with_file_name("DirectML.dll").is_file()
            || std::env::current_exe().is_ok_and(|p| p.with_file_name("DirectML.dll").is_file())
            || std::env::var_os("SystemRoot")
                .is_some_and(|p| PathBuf::from(p).join("System32/DirectML.dll").is_file()));
    match requested {
        AcceleratorMode::Auto | AcceleratorMode::DirectMl if has_dml => OrtAccelerator::DirectMl,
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

/// NVIDIA Parakeet TDT 0.6B v3 INT8 local ONNX engine.
pub struct ParakeetV3Engine {
    model: ParakeetModel,
    accelerator: &'static str,
}

impl ParakeetV3Engine {
    pub fn load(models_root: &Path, accelerator: AcceleratorMode) -> Result<Self, VoiceError> {
        crate::models::verify_cached_model(models_root, VoiceModelId::ParakeetV3Int8)?;
        let dir = model_dir(models_root, VoiceModelId::ParakeetV3Int8);
        let (model, accelerator) = load_onnx(models_root, accelerator, || {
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
        })?;
        Ok(Self { model, accelerator })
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
        let params = ParakeetParams {
            timestamp_granularity: Some(TimestampGranularity::Word),
            ..Default::default()
        };
        let out = self
            .model
            .transcribe_with(&audio, &params)
            .map_err(|e| VoiceError::Bridge(format!("Parakeet V3 inference error: {e}")))?;
        Ok(out.text.trim().to_string())
    }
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
        let (model, accelerator) = load_onnx(models_root, accelerator, || {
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
        // ("open open open...") if max_length is unconstrained; cap at ~8 tok/s.
        let duration_secs = (audio.len() as f32) / 16_000.0;
        let max_tokens = (duration_secs * 8.0).ceil().clamp(16.0, 224.0) as usize;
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
        let engine_changed = self.config.engine != config.engine
            || self.config.models_root != config.models_root
            || self.config.accelerator != config.accelerator
            || self.config.whisper_endpoint != config.whisper_endpoint
            || self.config.whisperfile_binary != config.whisperfile_binary;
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
    fn prepare_stt_audio_trims_hangover_silence_and_collapses_decoder_loops() {
        // 0.5 s speech + 1.5 s trailing hangover silence -> trimmed well below 2.0 s.
        let mut pcm = vec![0i16; 4_800]; // 300 ms leading silence
        for i in 0..8_000 {
            let s = ((i as f32 * 0.25).sin() * 4_000.0) as i16;
            pcm.push(s);
        }
        pcm.extend(vec![0i16; 24_000]); // 1,500 ms trailing hangover silence
        let prepared = prepare_stt_audio(&pcm);
        assert!(
            prepared.len() < 18_000,
            "expected trailing hangover silence to be trimmed, len={}",
            prepared.len()
        );
        let peak = prepared.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(peak > 0.4, "expected quiet mic boost, peak={peak}");

        assert_eq!(
            collapse_decoder_repetition("open open open open open open open open"),
            "open"
        );
        assert_eq!(
            collapse_decoder_repetition("open google chrome"),
            "open google chrome"
        );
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
