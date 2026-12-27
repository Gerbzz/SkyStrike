//! Handy-compatible model registry, `%LOCALAPPDATA%\PWDS\SkyStrike\models\` status cache,
//! ONNX Runtime (`load-dynamic`) discovery, and verified streaming `.tar.gz`/file downloader.

use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use flate2::read::GzDecoder;
use futures_util::StreamExt;
use lzma_rust2::Lzma2Reader;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use skyproto::transport::HttpKeepAlivePool;
use tar::Archive;

use crate::VoiceError;

/// Local speech engine family (matching Handy & `transcribe-rs` multi-engine architecture).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechEngineKind {
    /// NVIDIA Parakeet TDT 0.6B v3 INT8 (`~20x` real-time CPU, `<50 ms` DirectML/CUDA).
    #[default]
    ParakeetV3,
    /// UsefulSensors Moonshine Base ONNX (lightweight low-footprint edge fallback).
    Moonshine,
    /// OpenAI Whisper GGML via local `whisperfile` / Whisper HTTP server (100+ languages).
    Whisper,
}

impl SpeechEngineKind {
    pub const ALL: &'static [Self] = &[Self::ParakeetV3, Self::Moonshine, Self::Whisper];

    pub const fn id(self) -> &'static str {
        match self {
            Self::ParakeetV3 => "parakeet-v3",
            Self::Moonshine => "moonshine",
            Self::Whisper => "whisper",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ParakeetV3 => "Parakeet V3 (Recommended — ~20x RT)",
            Self::Moonshine => "Moonshine Base (Edge Fallback)",
            Self::Whisper => "Whisper (100+ Languages)",
        }
    }

    pub const fn model_id(self) -> VoiceModelId {
        match self {
            Self::ParakeetV3 => VoiceModelId::ParakeetV3Int8,
            Self::Moonshine => VoiceModelId::MoonshineBase,
            Self::Whisper => VoiceModelId::WhisperSmall,
        }
    }

    pub const fn language_summary(self) -> &'static str {
        match self {
            Self::ParakeetV3 => "25 European languages (auto-punctuated, timestamps)",
            Self::Moonshine => "English fast edge transcription",
            Self::Whisper => "100+ multilingual languages via local Whisper/whisperfile",
        }
    }
}

/// Hardware execution provider mode for ONNX Runtime & local inference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorMode {
    #[default]
    Auto,
    DirectMl,
    Cuda,
    CpuOnly,
}

impl AcceleratorMode {
    pub const ALL: &'static [Self] = &[Self::Auto, Self::DirectMl, Self::Cuda, Self::CpuOnly];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::DirectMl => "DirectML (GPU)",
            Self::Cuda => "CUDA (RTX)",
            Self::CpuOnly => "CPU Only",
        }
    }

    pub fn to_ort_accelerator(self) -> transcribe_rs::OrtAccelerator {
        match self {
            Self::Auto => transcribe_rs::OrtAccelerator::Auto,
            Self::DirectMl => transcribe_rs::OrtAccelerator::DirectMl,
            Self::Cuda => transcribe_rs::OrtAccelerator::Cuda,
            Self::CpuOnly => transcribe_rs::OrtAccelerator::CpuOnly,
        }
    }
}

/// Downloadable speech, VAD, and TTS model artifact identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceModelId {
    ParakeetV3Int8,
    MoonshineBase,
    SileroVadV4,
    WhisperSmall,
    KokoroV1Onnx,
}

impl VoiceModelId {
    pub const ALL: &'static [Self] = &[
        Self::ParakeetV3Int8,
        Self::MoonshineBase,
        Self::SileroVadV4,
        Self::WhisperSmall,
        Self::KokoroV1Onnx,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactKind {
    TarGzDirectory,
    SingleFile,
}

/// Static specification of a downloadable local speech or VAD model.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: VoiceModelId,
    pub slug: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub license: &'static str,
    pub subdir: &'static str,
    pub primary_url: &'static str,
    pub artifact_kind: ArtifactKind,
    pub approx_size_mb: u64,
    pub required_files: &'static [&'static str],
    pub expected_sha256: Option<&'static str>,
}

/// Returns the catalog specification for `id`.
pub const fn model_spec(id: VoiceModelId) -> ModelSpec {
    match id {
        VoiceModelId::ParakeetV3Int8 => ModelSpec {
            id,
            slug: "parakeet-tdt-0.6b-v3-int8",
            title: "NVIDIA Parakeet V3 (INT8)",
            description: "Default Handy/transcribe-rs ONNX TDT model (~20x RT CPU, <50ms DirectML/CUDA)",
            license: "CC-BY-4.0",
            subdir: "parakeet-tdt-0.6b-v3-int8",
            primary_url: "https://blob.handy.computer/parakeet-v3-int8.tar.gz",
            artifact_kind: ArtifactKind::TarGzDirectory,
            approx_size_mb: 660,
            required_files: &[
                "encoder-model.int8.onnx",
                "decoder_joint-model.int8.onnx",
                "nemo128.onnx",
                "vocab.txt",
            ],
            expected_sha256: None,
        },
        VoiceModelId::MoonshineBase => ModelSpec {
            id,
            slug: "moonshine-base",
            title: "Moonshine Base (ONNX)",
            description: "Compact lightweight edge fallback model for constrained hardware",
            license: "MIT",
            subdir: "moonshine-base",
            primary_url: "https://blob.handy.computer/moonshine-base.tar.gz",
            artifact_kind: ArtifactKind::TarGzDirectory,
            approx_size_mb: 240,
            required_files: &[
                "encoder_model.onnx",
                "decoder_model_merged.onnx",
                "tokenizer.json",
            ],
            expected_sha256: None,
        },
        VoiceModelId::SileroVadV4 => ModelSpec {
            id,
            slug: "silero-vad-v4",
            title: "Silero VAD v4 (ONNX)",
            description: "Neural LSTM voice activity detector (30ms frames @ 16kHz)",
            license: "MIT",
            subdir: "vad",
            primary_url: "https://blob.handy.computer/silero_vad_v4.onnx",
            artifact_kind: ArtifactKind::SingleFile,
            approx_size_mb: 2,
            required_files: &["silero_vad_v4.onnx"],
            expected_sha256: None,
        },
        VoiceModelId::WhisperSmall => ModelSpec {
            id,
            slug: "whisper-small",
            title: "Whisper Small (GGML, 100+ Languages)",
            description: "Multilingual Whisper fallback model for 100+ extra languages",
            license: "MIT",
            subdir: "whisper",
            primary_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
            artifact_kind: ArtifactKind::SingleFile,
            approx_size_mb: 466,
            required_files: &["ggml-small.bin"],
            expected_sha256: None,
        },
        VoiceModelId::KokoroV1Onnx => ModelSpec {
            id,
            slug: "kokoro-v1-onnx",
            title: "Kokoro-82M TTS (ONNX)",
            description: "Optional local neural TTS model supplementing Windows built-in voices",
            license: "Apache-2.0",
            subdir: "tts",
            primary_url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            artifact_kind: ArtifactKind::SingleFile,
            approx_size_mb: 310,
            required_files: &["kokoro-v1.0.onnx"],
            expected_sha256: None,
        },
    }
}

/// Installation status of a cached speech or VAD model on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelInstallStatus {
    Ready { total_bytes: u64 },
    Partial { downloaded_bytes: u64 },
    Missing,
}

impl ModelInstallStatus {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }
}

/// Combined catalog entry + live disk status for HUD and CLI reporting.
#[derive(Debug, Clone)]
pub struct ModelCatalogEntry {
    pub spec: ModelSpec,
    pub path: PathBuf,
    pub status: ModelInstallStatus,
}

/// Progress snapshot emitted during an in-app model download.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: VoiceModelId,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percentage: f32,
    pub bytes_per_sec: f64,
    pub stage: String,
}

/// Progress snapshot emitted while provisioning ONNX Runtime (`onnxruntime.dll`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeDownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub percentage: f32,
    pub bytes_per_sec: f64,
    pub stage: String,
}

/// Pinned ONNX Runtime version aligned with `ort-sys = 2.0.0-rc.12`.
pub const ORT_RUNTIME_VERSION: &str = "1.24.2";

#[cfg(target_os = "windows")]
pub const ORT_RUNTIME_URL: &str =
    "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.24.2/x86_64-pc-windows-msvc.tar.lzma2";
#[cfg(target_os = "windows")]
pub const ORT_RUNTIME_SHA256: &str =
    "b685bfc8d336e0ba95c066a7a982c03aa6dedd528a492eb99ca4ccb7f3af9e7a";

#[cfg(target_os = "linux")]
pub const ORT_RUNTIME_URL: &str =
    "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.24.2/x86_64-unknown-linux-gnu.tar.lzma2";
#[cfg(target_os = "linux")]
pub const ORT_RUNTIME_SHA256: &str =
    "acc1cba79c337594ead1d88ca72516147aa60054c84217b53399a31caa5ba671";

#[cfg(target_os = "macos")]
pub const ORT_RUNTIME_URL: &str =
    "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.24.2/aarch64-apple-darwin.tar.lzma2";
#[cfg(target_os = "macos")]
pub const ORT_RUNTIME_SHA256: &str =
    "612739f75438dc0a075461e1fb454226b4a1eb175e60a7271ba966bbbb972cd4";

/// Resolves SkyStrike's canonical model cache directory (`%LOCALAPPDATA%\PWDS\SkyStrike\models`).
pub fn default_models_root() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local)
            .join("PWDS")
            .join("SkyStrike")
            .join("models");
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg)
            .join("pwds")
            .join("skystrike")
            .join("models");
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        #[cfg(windows)]
        {
            return PathBuf::from(home)
                .join("AppData")
                .join("Local")
                .join("PWDS")
                .join("SkyStrike")
                .join("models");
        }
        #[cfg(not(windows))]
        {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("pwds")
                .join("skystrike")
                .join("models");
        }
    }
    PathBuf::from("models")
}

/// Returns the target directory for `id` inside `models_root`.
pub fn model_dir(models_root: &Path, id: VoiceModelId) -> PathBuf {
    models_root.join(model_spec(id).subdir)
}

/// Inspects on-disk presence and completeness for `id` inside `models_root`.
pub fn inspect_model_status(models_root: &Path, id: VoiceModelId) -> ModelInstallStatus {
    let spec = model_spec(id);
    let dir = models_root.join(spec.subdir);
    let part_file = models_root.join(format!("{}.part", spec.slug));

    let all_present = spec.required_files.iter().all(|rel| {
        let p = dir.join(rel);
        p.is_file() && fs::metadata(&p).is_ok_and(|m| m.len() > 0)
    });

    if all_present {
        let total_bytes = spec
            .required_files
            .iter()
            .filter_map(|rel| fs::metadata(dir.join(rel)).ok().map(|m| m.len()))
            .sum();
        return ModelInstallStatus::Ready { total_bytes };
    }

    if let Ok(meta) = fs::metadata(&part_file)
        && meta.len() > 0
    {
        return ModelInstallStatus::Partial {
            downloaded_bytes: meta.len(),
        };
    }

    ModelInstallStatus::Missing
}

/// Returns status entries for every model in the SkyStrike voice catalog.
pub fn inspect_catalog(models_root: &Path) -> Vec<ModelCatalogEntry> {
    VoiceModelId::ALL
        .iter()
        .map(|&id| {
            let spec = model_spec(id);
            let path = model_dir(models_root, id);
            let status = inspect_model_status(models_root, id);
            ModelCatalogEntry { spec, path, status }
        })
        .collect()
}

/// Resolves SkyStrike's canonical native runtime directory (`%LOCALAPPDATA%\PWDS\SkyStrike\runtime`).
pub fn default_runtime_dir(models_root: &Path) -> PathBuf {
    if models_root
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("models"))
        && let Some(parent) = models_root.parent()
    {
        return parent.join("runtime");
    }
    models_root.join("runtime")
}

/// Locates `onnxruntime.dll` (or platform equivalent) for `ort` `load-dynamic`.
pub fn resolve_onnxruntime_dylib(models_root: &Path) -> Option<PathBuf> {
    let dylib_name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };

    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH") {
        let candidate = PathBuf::from(env_path);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let beside = parent.join(dylib_name);
        if beside.is_file() {
            return Some(beside);
        }
    }
    [
        default_runtime_dir(models_root).join(dylib_name),
        models_root.join("runtime").join(dylib_name),
        models_root.join("ort").join(dylib_name),
        models_root.join(dylib_name),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

/// Removes cached files for `id` from `models_root`.
pub fn delete_model_dir(models_root: &Path, id: VoiceModelId) -> Result<(), VoiceError> {
    let spec = model_spec(id);
    let dir = models_root.join(spec.subdir);
    let part = models_root.join(format!("{}.part", spec.slug));
    if part.exists() {
        let _ = fs::remove_file(&part);
    }
    match spec.artifact_kind {
        ArtifactKind::TarGzDirectory => {
            if dir.exists() {
                fs::remove_dir_all(&dir)
                    .map_err(|e| VoiceError::Bridge(format!("Failed to delete model dir: {e}")))?;
            }
        }
        ArtifactKind::SingleFile => {
            for rel in spec.required_files {
                let p = dir.join(rel);
                if p.exists() {
                    fs::remove_file(&p)
                        .map_err(|e| VoiceError::Bridge(format!("Failed to delete file: {e}")))?;
                }
            }
        }
    }
    Ok(())
}

/// Shared verified HTTPS streaming downloader writing to `part_path` and checking `expected_sha256`.
async fn stream_verified_file<F>(
    url: &str,
    part_path: &Path,
    fallback_total_bytes: u64,
    expected_sha256: Option<&str>,
    label: &str,
    on_progress: &F,
) -> Result<(u64, f64), VoiceError>
where
    F: Fn(u64, u64, f32, f64, &str) + Send + Sync,
{
    let pool = HttpKeepAlivePool::new();
    let client = pool
        .client_for(url)
        .await
        .map_err(|e| VoiceError::Bridge(e.to_string()))?;

    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| VoiceError::Bridge(format!("{label} request failed: {e}")))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(VoiceError::Bridge(format!(
            "{label} HTTP {status} from {url}"
        )));
    }

    let total_bytes = resp.content_length().unwrap_or(fallback_total_bytes);
    let mut file = fs::File::create(part_path)
        .map_err(|e| VoiceError::Bridge(format!("Create temp file failed: {e}")))?;
    let mut hasher = Sha256::new();
    let mut downloaded = 0u64;
    let started = Instant::now();
    let mut last_emit = Instant::now();

    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk =
            chunk_res.map_err(|e| VoiceError::Bridge(format!("{label} stream error: {e}")))?;
        file.write_all(&chunk)
            .map_err(|e| VoiceError::Bridge(format!("Write temp file failed: {e}")))?;
        hasher.update(&chunk);
        downloaded += chunk.len() as u64;

        if last_emit.elapsed().as_millis() >= 100 {
            let elapsed_s = started.elapsed().as_secs_f64().max(0.001);
            let pct = if total_bytes > 0 {
                ((downloaded as f64 / total_bytes as f64) * 100.0).min(99.9) as f32
            } else {
                0.0
            };
            on_progress(
                downloaded,
                total_bytes,
                pct,
                downloaded as f64 / elapsed_s,
                "Downloading",
            );
            last_emit = Instant::now();
        }
    }
    file.flush()
        .map_err(|e| VoiceError::Bridge(format!("Flush temp file failed: {e}")))?;
    drop(file);

    let digest_hex = format!("{:x}", hasher.finalize());
    if let Some(expected) = expected_sha256
        && !digest_hex.eq_ignore_ascii_case(expected)
    {
        let _ = fs::remove_file(part_path);
        return Err(VoiceError::Bridge(format!(
            "SHA-256 mismatch for {label}: got {digest_hex}, expected {expected}"
        )));
    }

    let final_rate = downloaded as f64 / started.elapsed().as_secs_f64().max(0.001);
    Ok((downloaded.max(total_bytes), final_rate))
}

/// Downloads and verifies ONNX Runtime (`onnxruntime.dll`) into `%LOCALAPPDATA%\PWDS\SkyStrike\runtime\` when missing.
pub async fn download_onnxruntime_to<F>(
    models_root: &Path,
    on_progress: F,
) -> Result<PathBuf, VoiceError>
where
    F: Fn(RuntimeDownloadProgress) + Send + Sync,
{
    if let Some(existing) = resolve_onnxruntime_dylib(models_root) {
        return Ok(existing);
    }

    fs::create_dir_all(models_root)
        .map_err(|e| VoiceError::Bridge(format!("Cannot create models root: {e}")))?;
    let runtime_dir = default_runtime_dir(models_root);
    let part_path = models_root.join("ort-runtime.part");

    let (total_bytes, final_rate) = stream_verified_file(
        ORT_RUNTIME_URL,
        &part_path,
        29_445_945,
        Some(ORT_RUNTIME_SHA256),
        "onnxruntime",
        &|downloaded_bytes, total_bytes, percentage, bytes_per_sec, stage| {
            on_progress(RuntimeDownloadProgress {
                downloaded_bytes,
                total_bytes,
                percentage,
                bytes_per_sec,
                stage: stage.to_string(),
            });
        },
    )
    .await?;

    on_progress(RuntimeDownloadProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: 99.5,
        bytes_per_sec: final_rate,
        stage: "Installing".into(),
    });

    extract_tar_lzma2_dlls(&part_path, &runtime_dir)?;
    let _ = fs::remove_file(&part_path);

    let dylib = resolve_onnxruntime_dylib(models_root).ok_or_else(|| {
        VoiceError::Bridge("ONNX Runtime archive extracted without onnxruntime library".into())
    })?;

    on_progress(RuntimeDownloadProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: 100.0,
        bytes_per_sec: final_rate,
        stage: "Ready".into(),
    });

    Ok(dylib)
}

/// Extracts shared runtime libraries (`.dll` / `.so` / `.dylib`) from a `.tar.lzma2` archive
/// flat into `dest_dir`, rejecting path traversal entries.
pub fn extract_tar_lzma2_dlls(
    archive_path: &Path,
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, VoiceError> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| VoiceError::Bridge(format!("Create ORT dir failed: {e}")))?;

    let file = fs::File::open(archive_path)
        .map_err(|e| VoiceError::Bridge(format!("Open ORT archive failed: {e}")))?;
    let buf_reader = std::io::BufReader::new(file);
    let lzma = Lzma2Reader::new(buf_reader, 1 << 26, None);
    let mut ar = Archive::new(lzma);
    let mut extracted = Vec::new();

    for entry_res in ar
        .entries()
        .map_err(|e| VoiceError::Bridge(format!("ORT tar entries failed: {e}")))?
    {
        let mut entry =
            entry_res.map_err(|e| VoiceError::Bridge(format!("ORT tar entry failed: {e}")))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let rel = entry
            .path()
            .map_err(|e| VoiceError::Bridge(format!("Invalid ORT tar path: {e}")))?
            .into_owned();
        for c in rel.components() {
            if matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(VoiceError::Bridge(format!(
                    "Unsafe path traversal entry in ORT archive: {}",
                    rel.display()
                )));
            }
        }
        let Some(file_name) = rel.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_shared_lib = if cfg!(windows) {
            file_name.to_ascii_lowercase().ends_with(".dll")
        } else if cfg!(target_os = "macos") {
            file_name.ends_with(".dylib")
        } else {
            file_name.ends_with(".so") || file_name.contains(".so.")
        };
        if !is_shared_lib {
            continue;
        }

        let out_path = dest_dir.join(file_name);
        let mut out_file = fs::File::create(&out_path)
            .map_err(|e| VoiceError::Bridge(format!("Create ORT library failed: {e}")))?;
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| VoiceError::Bridge(format!("Read ORT payload failed: {e}")))?;
        out_file
            .write_all(&buf)
            .map_err(|e| VoiceError::Bridge(format!("Write ORT library failed: {e}")))?;
        extracted.push(out_path);
    }

    if extracted.is_empty() {
        return Err(VoiceError::Bridge(
            "No ONNX Runtime shared libraries found in archive".into(),
        ));
    }
    Ok(extracted)
}

/// Downloads and unpacks/verifies model `id` into `models_root` with progress updates.
pub async fn download_model_to<F>(
    models_root: &Path,
    id: VoiceModelId,
    on_progress: F,
) -> Result<PathBuf, VoiceError>
where
    F: Fn(DownloadProgress) + Send + Sync,
{
    let spec = model_spec(id);
    fs::create_dir_all(models_root)
        .map_err(|e| VoiceError::Bridge(format!("Cannot create models root: {e}")))?;
    let target_dir = models_root.join(spec.subdir);
    fs::create_dir_all(&target_dir)
        .map_err(|e| VoiceError::Bridge(format!("Cannot create model dir: {e}")))?;

    let part_path = models_root.join(format!("{}.part", spec.slug));
    let (total_bytes, final_rate) = stream_verified_file(
        spec.primary_url,
        &part_path,
        spec.approx_size_mb * 1024 * 1024,
        spec.expected_sha256,
        spec.slug,
        &|downloaded_bytes, total_bytes, percentage, bytes_per_sec, stage| {
            on_progress(DownloadProgress {
                model_id: id,
                downloaded_bytes,
                total_bytes,
                percentage,
                bytes_per_sec,
                stage: stage.to_string(),
            });
        },
    )
    .await?;

    on_progress(DownloadProgress {
        model_id: id,
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: 99.5,
        bytes_per_sec: final_rate,
        stage: "Installing".into(),
    });

    match spec.artifact_kind {
        ArtifactKind::TarGzDirectory => {
            extract_tar_gz_safe(&part_path, &target_dir)?;
            let _ = fs::remove_file(&part_path);
        }
        ArtifactKind::SingleFile => {
            let file_name = spec.required_files.first().copied().unwrap_or("model.bin");
            let dest = target_dir.join(file_name);
            if dest.exists() {
                let _ = fs::remove_file(&dest);
            }
            fs::rename(&part_path, &dest)
                .map_err(|e| VoiceError::Bridge(format!("Install file failed: {e}")))?;
        }
    }

    if !inspect_model_status(models_root, id).is_ready() {
        return Err(VoiceError::Bridge(format!(
            "Installed {} but required model files were missing in {}",
            spec.slug,
            target_dir.display()
        )));
    }

    on_progress(DownloadProgress {
        model_id: id,
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: 100.0,
        bytes_per_sec: final_rate,
        stage: "Ready".into(),
    });

    Ok(target_dir)
}

/// Safely extracts a `.tar.gz` archive into `dest_dir`, rejecting path traversal (`..` / absolute)
/// and stripping a redundant single top-level wrapper folder when present.
pub fn extract_tar_gz_safe(archive_path: &Path, dest_dir: &Path) -> Result<(), VoiceError> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| VoiceError::Bridge(format!("Create extract dir failed: {e}")))?;

    // Pass 1: inspect entries to verify safety and detect single top-level wrapper directory.
    let f1 = fs::File::open(archive_path)
        .map_err(|e| VoiceError::Bridge(format!("Open archive failed: {e}")))?;
    let mut ar1 = Archive::new(GzDecoder::new(f1));
    let mut top_dirs = std::collections::HashSet::new();
    let mut has_root_files = false;

    for entry_res in ar1
        .entries()
        .map_err(|e| VoiceError::Bridge(format!("Tar entries failed: {e}")))?
    {
        let entry = entry_res.map_err(|e| VoiceError::Bridge(format!("Tar entry failed: {e}")))?;
        let rel = entry
            .path()
            .map_err(|e| VoiceError::Bridge(format!("Invalid tar path: {e}")))?;
        let mut comps = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(seg) => comps.push(seg.to_os_string()),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(VoiceError::Bridge(format!(
                        "Unsafe path traversal entry in archive: {}",
                        rel.display()
                    )));
                }
            }
        }
        if comps.len() > 1 {
            top_dirs.insert(comps[0].clone());
        } else if comps.len() == 1 && entry.header().entry_type().is_file() {
            has_root_files = true;
        }
    }

    let strip_wrapper = !has_root_files && top_dirs.len() == 1;

    // Pass 2: extract cleanly into `dest_dir`.
    let f2 = fs::File::open(archive_path)
        .map_err(|e| VoiceError::Bridge(format!("Re-open archive failed: {e}")))?;
    let mut ar2 = Archive::new(GzDecoder::new(f2));
    for entry_res in ar2
        .entries()
        .map_err(|e| VoiceError::Bridge(format!("Tar entries failed: {e}")))?
    {
        let mut entry =
            entry_res.map_err(|e| VoiceError::Bridge(format!("Tar entry failed: {e}")))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let rel = entry
            .path()
            .map_err(|e| VoiceError::Bridge(format!("Invalid tar path: {e}")))?
            .into_owned();
        let mut clean_parts: Vec<PathBuf> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(PathBuf::from(s)),
                _ => None,
            })
            .collect();
        if strip_wrapper && clean_parts.len() > 1 {
            clean_parts.remove(0);
        }
        if clean_parts.is_empty() {
            continue;
        }
        let mut out_path = dest_dir.to_path_buf();
        for part in clean_parts {
            out_path.push(part);
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| VoiceError::Bridge(format!("Create parent dir failed: {e}")))?;
        }
        let mut out_file = fs::File::create(&out_path)
            .map_err(|e| VoiceError::Bridge(format!("Create extracted file failed: {e}")))?;
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| VoiceError::Bridge(format!("Read archive payload failed: {e}")))?;
        out_file
            .write_all(&buf)
            .map_err(|e| VoiceError::Bridge(format!("Write extracted file failed: {e}")))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_inspects_missing_and_ready_models_and_extracts_tar_gz() {
        let temp_root = std::env::temp_dir().join(format!(
            "skystrike_models_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&temp_root).unwrap();

        assert_eq!(
            inspect_model_status(&temp_root, VoiceModelId::ParakeetV3Int8),
            ModelInstallStatus::Missing
        );

        // Build synthetic Parakeet tar.gz archive with wrapper dir.
        let tar_path = temp_root.join("parakeet.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(
                fs::File::create(&tar_path).unwrap(),
                flate2::Compression::default(),
            );
            let mut builder = tar::Builder::new(gz);
            for file in model_spec(VoiceModelId::ParakeetV3Int8).required_files {
                let data = b"onnx-stub-payload";
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(data.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                builder
                    .append_data(&mut hdr, format!("parakeet-v3-int8/{file}"), &data[..])
                    .unwrap();
            }
            let gz = builder.into_inner().unwrap();
            gz.finish().unwrap();
        }

        let target = model_dir(&temp_root, VoiceModelId::ParakeetV3Int8);
        extract_tar_gz_safe(&tar_path, &target).unwrap();

        match inspect_model_status(&temp_root, VoiceModelId::ParakeetV3Int8) {
            ModelInstallStatus::Ready { total_bytes } => assert!(total_bytes > 0),
            other => panic!("Expected Ready, got {other:?}"),
        }

        let catalog = inspect_catalog(&temp_root);
        assert_eq!(catalog.len(), 5);
        assert!(catalog[0].status.is_ready());

        delete_model_dir(&temp_root, VoiceModelId::ParakeetV3Int8).unwrap();
        assert_eq!(
            inspect_model_status(&temp_root, VoiceModelId::ParakeetV3Int8),
            ModelInstallStatus::Missing
        );

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn extracts_onnxruntime_dll_from_tar_lzma2_archive() {
        use lzma_rust2::{Lzma2Options, Lzma2Writer};

        let temp_root = std::env::temp_dir().join(format!(
            "skystrike_ort_extract_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&temp_root).unwrap();

        let archive_path = temp_root.join("ort.tar.lzma2");
        {
            let file = fs::File::create(&archive_path).unwrap();
            let lzma_writer = Lzma2Writer::new(file, Lzma2Options::default());
            let mut builder = tar::Builder::new(lzma_writer);
            let lib_name = if cfg!(windows) {
                "lib/onnxruntime.dll"
            } else if cfg!(target_os = "macos") {
                "lib/libonnxruntime.dylib"
            } else {
                "lib/libonnxruntime.so"
            };
            let payload = b"ort-stub-dll";
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(payload.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            builder
                .append_data(&mut hdr, lib_name, &payload[..])
                .unwrap();
            let lzma_writer = builder.into_inner().unwrap();
            lzma_writer.finish().unwrap();
        }

        let models_root = temp_root.join("models");
        let runtime_dir = default_runtime_dir(&models_root);
        let extracted = extract_tar_lzma2_dlls(&archive_path, &runtime_dir).unwrap();
        assert_eq!(extracted.len(), 1);
        assert!(resolve_onnxruntime_dylib(&models_root).is_some());

        let _ = fs::remove_dir_all(&temp_root);
    }
}
