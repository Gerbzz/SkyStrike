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
use crate::local_bridge::LocalSpeechBridge;
use crate::models::{
    AcceleratorMode, ModelInstallStatus, SpeechEngineKind, VoiceModelId, default_models_root,
    inspect_model_status, model_dir, model_spec, resolve_onnxruntime_dylib,
};
use crate::packetizer::encode_wav_pcm16;

static ORT_INITIALIZED_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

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

/// Dynamically loads `onnxruntime.dll` (via `ort`'s `load-dynamic`) and configures `transcribe-rs`'s
/// active hardware accelerator (`Auto` / `DirectML` / `CUDA` / `CPU`).
///
/// Safe to re-invoke after `onnxruntime.dll` finishes downloading in the background: it only caches
/// a successful load, never caching an absent library permanently.
pub fn ensure_ort_initialized(
    models_root: &Path,
    accelerator: AcceleratorMode,
) -> Result<Option<PathBuf>, VoiceError> {
    transcribe_rs::set_ort_accelerator(accelerator.to_ort_accelerator());

    let mut guard = ORT_INITIALIZED_PATH
        .lock()
        .map_err(|_| VoiceError::Bridge("ONNX Runtime initialization lock poisoned".into()))?;
    if let Some(existing) = guard.as_ref() {
        return Ok(Some(existing.clone()));
    }

    let Some(dylib_path) = resolve_onnxruntime_dylib(models_root) else {
        return Ok(None);
    };

    match ort::init_from(&dylib_path) {
        Ok(builder) => {
            let _ = builder.commit();
            *guard = Some(dylib_path.clone());
            Ok(Some(dylib_path))
        }
        Err(err) => Err(VoiceError::Bridge(format!(
            "Failed loading ONNX Runtime {}: {err}",
            dylib_path.display()
        ))),
    }
}

/// Unified multi-engine speech recognizer trait implemented by Parakeet V3, Moonshine, and Whisper.
pub trait SkyStrikeSpeechEngine: Send {
    fn kind(&self) -> SpeechEngineKind;
    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        language: Option<&str>,
    ) -> Result<String, VoiceError>;
}

/// NVIDIA Parakeet TDT 0.6B v3 INT8 local ONNX engine (`~20x` real-time CPU, `<50 ms` DirectML/CUDA).
pub struct ParakeetV3Engine {
    model: ParakeetModel,
}

impl ParakeetV3Engine {
    pub fn load(models_root: &Path, accelerator: AcceleratorMode) -> Result<Self, VoiceError> {
        ensure_ort_initialized(models_root, accelerator)?;
        let dir = model_dir(models_root, VoiceModelId::ParakeetV3Int8);
        let model = ParakeetModel::load(&dir, &Quantization::Int8).map_err(|e| {
            VoiceError::Bridge(format!(
                "Parakeet V3 load failed from {}: {e}",
                dir.display()
            ))
        })?;
        Ok(Self { model })
    }
}

impl SkyStrikeSpeechEngine for ParakeetV3Engine {
    fn kind(&self) -> SpeechEngineKind {
        SpeechEngineKind::ParakeetV3
    }

    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        _language: Option<&str>,
    ) -> Result<String, VoiceError> {
        let audio = pcm16_to_f32(samples_16k);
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
}

impl MoonshineEngine {
    pub fn load(models_root: &Path, accelerator: AcceleratorMode) -> Result<Self, VoiceError> {
        ensure_ort_initialized(models_root, accelerator)?;
        let dir = model_dir(models_root, VoiceModelId::MoonshineBase);
        let model = MoonshineModel::load(&dir, MoonshineVariant::Base, &Quantization::FP32)
            .map_err(|e| {
                VoiceError::Bridge(format!(
                    "Moonshine Base load failed from {}: {e}",
                    dir.display()
                ))
            })?;
        Ok(Self { model })
    }
}

impl SkyStrikeSpeechEngine for MoonshineEngine {
    fn kind(&self) -> SpeechEngineKind {
        SpeechEngineKind::Moonshine
    }

    fn transcribe_pcm16(
        &mut self,
        samples_16k: &[i16],
        language: Option<&str>,
    ) -> Result<String, VoiceError> {
        let audio = pcm16_to_f32(samples_16k);
        let params = MoonshineParams {
            language: language.map(str::to_string),
            max_length: None,
        };
        let out = self
            .model
            .transcribe_with(&audio, &params)
            .map_err(|e| VoiceError::Bridge(format!("Moonshine inference error: {e}")))?;
        Ok(out.text.trim().to_string())
    }
}

/// OpenAI Whisper multilingual fallback backed by an optional `whisperfile` sidecar server
/// (`ggml-small.bin`) or local OpenAI-compatible HTTP Whisper bridge
/// (`http://127.0.0.1:8788/v1/audio/transcriptions`).
pub struct WhisperFallbackEngine {
    sidecar: Option<Child>,
    http_endpoint: String,
    http: reqwest::Client,
    rt: Option<tokio::runtime::Runtime>,
}

impl WhisperFallbackEngine {
    pub fn load(config: &SpeechEngineConfig) -> Result<Self, VoiceError> {
        let whisper_dir = model_dir(&config.models_root, VoiceModelId::WhisperSmall);
        let spec = model_spec(VoiceModelId::WhisperSmall);
        let model_path = whisper_dir.join(spec.required_files[0]);

        let mut sidecar = None;
        let mut endpoint = config.whisper_endpoint.clone();

        if let Some(bin) = &config.whisperfile_binary
            && bin.is_file()
            && model_path.is_file()
        {
            let gpu_flag = match config.accelerator {
                AcceleratorMode::CpuOnly => "none",
                AcceleratorMode::Auto | AcceleratorMode::DirectMl | AcceleratorMode::Cuda => "auto",
            };
            let port = 8799u16;
            let child = Command::new(bin)
                .arg("-m")
                .arg(&model_path)
                .arg("--port")
                .arg(port.to_string())
                .arg("--gpu")
                .arg(gpu_flag)
                .arg("--nobrowser")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| VoiceError::Bridge(format!("Failed to launch whisperfile: {e}")))?;
            std::thread::sleep(Duration::from_millis(350));
            sidecar = Some(child);
            endpoint = format!("http://127.0.0.1:{port}/inference");
        }

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| VoiceError::Bridge(format!("Whisper HTTP client build failed: {e}")))?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok();

        Ok(Self {
            sidecar,
            http_endpoint: endpoint,
            http,
            rt,
        })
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
        let Some(rt) = &self.rt else {
            return Err(VoiceError::Bridge(
                "Whisper runtime unavailable (no Tokio worker)".into(),
            ));
        };

        if self.sidecar.is_some() {
            let wav = encode_wav_pcm16(samples_16k, 16_000);
            let url = self.http_endpoint.clone();
            let client = self.http.clone();
            let lang = language.map(str::to_string);
            return rt.block_on(async move {
                let part = reqwest::multipart::Part::bytes(wav)
                    .file_name("audio.wav")
                    .mime_str("audio/wav")
                    .map_err(|e| VoiceError::Bridge(e.to_string()))?;
                let mut form = reqwest::multipart::Form::new()
                    .part("file", part)
                    .text("response_format", "json");
                if let Some(l) = lang {
                    form = form.text("language", l);
                }
                let resp = client
                    .post(&url)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| VoiceError::Bridge(format!("whisperfile request failed: {e}")))?;
                let val: serde_json::Value = resp
                    .json()
                    .await
                    .map_err(|e| VoiceError::Bridge(format!("whisperfile JSON error: {e}")))?;
                Ok(val
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string())
            });
        }

        let bridge = LocalSpeechBridge::new(self.http_endpoint.clone(), None);
        let endpoint = self.http_endpoint.clone();
        let pcm = samples_16k.to_vec();
        let lang = language.map(str::to_string);
        rt.block_on(async move { bridge.transcribe_http(&pcm, 16_000, lang.as_deref()).await })
            .map_err(|e| {
                VoiceError::Bridge(format!(
                    "Whisper HTTP endpoint ({endpoint}) unavailable and whisperfile binary not configured: {e}"
                ))
            })
    }
}

/// Stateful Handy-compatible multi-engine recognizer caching the active loaded model.
pub struct LocalMultiEngineRecognizer {
    config: SpeechEngineConfig,
    loaded: Option<(SpeechEngineKind, Box<dyn SkyStrikeSpeechEngine>)>,
}

impl LocalMultiEngineRecognizer {
    pub fn new(config: SpeechEngineConfig) -> Self {
        Self {
            config,
            loaded: None,
        }
    }

    pub fn config(&self) -> &SpeechEngineConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: SpeechEngineConfig) {
        let engine_changed = self.config.engine != config.engine
            || self.config.models_root != config.models_root
            || self.config.accelerator != config.accelerator
            || self.config.whisperfile_binary != config.whisperfile_binary;
        self.config = config;
        if engine_changed {
            self.loaded = None;
            transcribe_rs::set_ort_accelerator(self.config.accelerator.to_ort_accelerator());
        }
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
                engine_used: self.config.engine,
                stt_ms: 0.0,
                accelerator_label: self.config.accelerator.label().to_string(),
            });
        }

        let target_kind = self.warmup_active_engine()?;

        let start = Instant::now();
        let lang = self.config.language.as_deref();
        let text = match self.loaded.as_mut() {
            Some((_, engine)) => engine.transcribe_pcm16(samples_16k, lang)?,
            None => return Err(VoiceError::Bridge("Speech engine failed to cache".into())),
        };

        Ok(TranscriptionOutput {
            text,
            engine_used: target_kind,
            stt_ms: start.elapsed().as_secs_f64() * 1000.0,
            accelerator_label: self.config.accelerator.label().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
