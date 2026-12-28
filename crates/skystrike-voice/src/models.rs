//! Handy-compatible model registry, `%LOCALAPPDATA%\PWDS\SkyStrike\models\` status cache,
//! ONNX Runtime (`load-dynamic`) discovery, and verified streaming `.tar.gz`/file downloader.

use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use flate2::read::{DeflateDecoder, GzDecoder};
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
    /// NVIDIA Parakeet TDT 0.6B v3 INT8.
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
            Self::ParakeetV3 => "Parakeet V3 (Recommended)",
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
    /// SkyStrike currently synthesizes via native Windows voices only.
    pub const fn is_wired_for_tts(self) -> bool {
        false
    }

    /// Compressed transfer sizes (Content-Length), distinct from disk footprint.
    pub const fn download_bytes(self) -> u64 {
        match self {
            Self::ParakeetV3Int8 => 478_517_071,
            Self::MoonshineBase => 57_901_034,
            Self::SileroVadV4 => 1_807_522,
            Self::WhisperSmall => 487_601_967,
            Self::KokoroV1Onnx => 325_532_387,
        }
    }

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
            description: "Local multilingual recognition with DirectML or CPU inference",
            license: "CC-BY-4.0",
            subdir: "parakeet-tdt-0.6b-v3-int8",
            primary_url: "https://blob.handy.computer/parakeet-v3-int8.tar.gz",
            artifact_kind: ArtifactKind::TarGzDirectory,
            approx_size_mb: 479,
            required_files: &[
                "encoder-model.int8.onnx",
                "decoder_joint-model.int8.onnx",
                "nemo128.onnx",
                "vocab.txt",
            ],
            // Handy v0.9.2 src-tauri/src/managers/model.rs (compressed archive).
            expected_sha256: Some(
                "43d37191602727524a7d8c6da0eef11c4ba24320f5b4730f1a2497befc2efa77",
            ),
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
            approx_size_mb: 58,
            required_files: &[
                "encoder_model.onnx",
                "decoder_model_merged.onnx",
                "tokenizer.json",
            ],
            expected_sha256: Some(
                "04bf6ab012cfceebd4ac7cf88c1b31d027bbdd3cd704649b692e2e935236b7e8",
            ),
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
            // Matched against both the Handy download and the installed v4 file.
            expected_sha256: Some(
                "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28",
            ),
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
            approx_size_mb: 488,
            required_files: &["ggml-small.bin"],
            // ggerganov/whisper.cpp, ggml-small.bin LFS SHA-256.
            expected_sha256: Some(
                "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
            ),
        },
        VoiceModelId::KokoroV1Onnx => ModelSpec {
            id,
            slug: "kokoro-v1-onnx",
            title: "Kokoro-82M TTS (ONNX)",
            description: "Unavailable. SkyStrike uses Windows voices for speech.",
            license: "Apache-2.0",
            subdir: "tts",
            primary_url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            artifact_kind: ArtifactKind::SingleFile,
            approx_size_mb: 326,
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
    Corrupt { reason: String },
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
    /// Overall setup percentage. Use downloaded_bytes / total_bytes for this file alone.
    pub percentage: f32,
    /// True only after comparing the downloaded artifact to a pinned digest.
    #[serde(default)]
    pub checksum_verified: bool,
    pub bytes_per_sec: f64,
    pub stage: String,
}

/// Progress snapshot emitted while provisioning ONNX Runtime (`onnxruntime.dll`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeDownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    /// Overall setup percentage, including the runtime's installation step.
    pub percentage: f32,
    #[serde(default)]
    pub checksum_verified: bool,
    pub bytes_per_sec: f64,
    pub stage: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceSetupStage {
    Checking,
    DownloadingRuntime,
    DownloadingVad,
    DownloadingModel,
    LoadingEngine,
    Ready,
}

impl VoiceSetupStage {
    /// Convert a stage-local percentage into overall setup progress. Only a
    /// successfully loaded engine should transition to Ready.
    pub fn percentage(self, stage_percent: f32) -> f32 {
        let (start, end) = match self {
            Self::Checking => return 2.0,
            Self::DownloadingRuntime => (5.0, 25.0),
            Self::DownloadingVad => (25.0, 35.0),
            Self::DownloadingModel => (35.0, 92.0),
            Self::LoadingEngine => (92.0, 100.0),
            Self::Ready => return 100.0,
        };
        let percent = if stage_percent.is_finite() {
            stage_percent.clamp(0.0, 100.0)
        } else {
            0.0
        };
        start + (end - start) * (percent / 100.0)
    }
}

const ORT_DOWNLOAD_BYTES: u64 = 12_411_398;

/// Estimated network bytes still needed for a runtime + Silero + speech setup.
/// The downloader restarts partial files, so they count as full transfers.
pub fn required_runtime_and_model_bytes(models_root: &Path, engine: SpeechEngineKind) -> u64 {
    missing_setup_bytes(
        models_root,
        engine,
        resolve_onnxruntime_dylib(models_root).is_some(),
    )
}

fn missing_setup_bytes(
    models_root: &Path,
    engine: SpeechEngineKind,
    runtime_installed: bool,
) -> u64 {
    setup_download_bytes(engine, runtime_installed, |id| {
        inspect_model_status(models_root, id).is_ready()
    })
}

/// Reuse an integrity-checked catalog when estimating several engine options.
pub fn setup_download_bytes(
    engine: SpeechEngineKind,
    runtime_installed: bool,
    installed: impl Fn(VoiceModelId) -> bool,
) -> u64 {
    let runtime = if runtime_installed {
        0
    } else {
        ORT_DOWNLOAD_BYTES
    };
    runtime
        + [VoiceModelId::SileroVadV4, engine.model_id()]
            .into_iter()
            .filter(|&id| !installed(id))
            .map(VoiceModelId::download_bytes)
            .sum::<u64>()
}

/// Pinned ONNX Runtime version aligned with `ort-sys = 2.0.0-rc.12`.
pub const ORT_RUNTIME_VERSION: &str = "1.24.2";

#[cfg(target_os = "windows")]
pub const ORT_RUNTIME_URL: &str = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.2/microsoft.ml.onnxruntime.directml.1.24.2.nupkg";
#[cfg(target_os = "windows")]
pub const ORT_RUNTIME_SHA256: &str =
    "c9b8adb96dfb5578097bea42a7d9b7ff8f300fb3c3a6f3052fe5b702628ab681";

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
        let local = PathBuf::from(local);
        let canonical = local.join("PWDS/SkyStrike/models");
        let alternate = local.join("SkyStrike/models");
        return if !canonical.is_dir() && alternate.is_dir() {
            alternate
        } else {
            canonical
        };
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

const MANIFEST: &str = "install-manifest.json";

// SHA-256 of the regular files consumed by the engines, extracted only after
// matching the compressed package SHA-256 in model_spec / ORT_RUNTIME_SHA256.
// These also authenticate installations made before manifests were introduced.
type FilePin = (&'static str, &'static str);
const PARAKEET_FILES: &[FilePin] = &[
    (
        "encoder-model.int8.onnx",
        "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
    ),
    (
        "decoder_joint-model.int8.onnx",
        "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
    ),
    (
        "nemo128.onnx",
        "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f",
    ),
    (
        "vocab.txt",
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    ),
];
const MOONSHINE_FILES: &[FilePin] = &[
    (
        "encoder_model.onnx",
        "e6645050b45f5281214fd2788f3d6226cc94149a55c9d503f8b880acb99826a6",
    ),
    (
        "decoder_model_merged.onnx",
        "29bd47951f72e593e0d09aecb81905d20b7892d4574bf23d16e79c0cb2a91e82",
    ),
    (
        "tokenizer.json",
        "ad3a2ceb0e84e4da57451d86fa337f8116dcff5f5d106434f8aa0b0de89718b9",
    ),
];
#[cfg(windows)]
const RUNTIME_FILES: &[FilePin] = &[
    (
        "onnxruntime.dll",
        "a2323bc49544645b911743052f1edce594e17df1e3423b71468c7386bc902f80",
    ),
    (
        "onnxruntime_providers_shared.dll",
        "8b33b30ac866c938aa3d946d4f92fc2ba70fff06ef45d5ce22e483f19ba2c896",
    ),
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileDigest {
    bytes: u64,
    sha256: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstallManifest {
    artifact: String,
    source_sha256: Option<String>,
    files: std::collections::BTreeMap<String, FileDigest>,
}

fn integrity_error(message: impl std::fmt::Display) -> VoiceError {
    VoiceError::Bridge(format!(
        "Cache integrity check failed ({message}). Reinstall this artifact."
    ))
}

fn digest_file(path: &Path) -> Result<FileDigest, VoiceError> {
    // Startup always hashes the contents. Avoid repeatedly hashing hundreds
    // of MB on subsequent catalogue, setup and engine queries in this process.
    type Stamp = (u64, std::time::SystemTime, Option<std::time::SystemTime>);
    type Cache = std::collections::HashMap<PathBuf, (Stamp, FileDigest)>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    let stamp = || -> Result<Stamp, VoiceError> {
        let meta = fs::symlink_metadata(path).map_err(integrity_error)?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(integrity_error("empty or invalid file"));
        }
        Ok((
            meta.len(),
            meta.modified().map_err(integrity_error)?,
            meta.created().ok(),
        ))
    };
    let before = stamp()?;
    if before.0 >= 1024 * 1024
        && let Ok(cache) = cache.lock()
        && let Some((saved, digest)) = cache.get(path)
        && *saved == before
    {
        return Ok(digest.clone());
    }
    let mut reader = fs::File::open(path).map_err(integrity_error)?;
    let mut hash = Sha256::new();
    let bytes = std::io::copy(&mut reader, &mut hash).map_err(integrity_error)?;
    if before != stamp()? || bytes != before.0 {
        return Err(integrity_error("file changed while hashing"));
    }
    let digest = FileDigest {
        bytes,
        sha256: format!("{:x}", hash.finalize()),
    };
    if bytes >= 1024 * 1024
        && let Ok(mut cache) = cache.lock()
    {
        cache.insert(path.to_path_buf(), (before, digest.clone()));
    }
    Ok(digest)
}

fn installation<'a>(
    dir: &Path,
    artifact: &str,
    pin: Option<&str>,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<InstallManifest, VoiceError> {
    let mut files = std::collections::BTreeMap::new();
    for name in names {
        if name.is_empty()
            || name.contains(['/', '\\', ':'])
            || name == "."
            || name == ".."
            || name == MANIFEST
        {
            return Err(integrity_error("invalid filename"));
        }
        let digest = digest_file(&dir.join(name))?;
        if files.insert(name.to_owned(), digest).is_some() {
            return Err(integrity_error("duplicate filename"));
        }
    }
    if files.is_empty() {
        return Err(integrity_error("empty file list"));
    }
    Ok(InstallManifest {
        artifact: artifact.into(),
        source_sha256: pin.map(str::to_owned),
        files,
    })
}

fn write_manifest(dir: &Path, manifest: &InstallManifest) -> Result<(), VoiceError> {
    let bytes = serde_json::to_vec_pretty(manifest).map_err(integrity_error)?;
    install_file(&dir.join(MANIFEST), &mut bytes.as_slice())
}

fn read_manifest(dir: &Path) -> Result<InstallManifest, VoiceError> {
    let path = dir.join(MANIFEST);
    let meta = fs::symlink_metadata(&path).map_err(integrity_error)?;
    if !meta.is_file() || meta.len() > 64 * 1024 {
        return Err(integrity_error("invalid manifest"));
    }
    let data = fs::read(path).map_err(integrity_error)?;
    serde_json::from_slice(&data).map_err(integrity_error)
}

fn check_files(actual: &InstallManifest, pins: &[FilePin]) -> Result<(), VoiceError> {
    if actual.files.len() != pins.len() {
        return Err(integrity_error("unexpected file list"));
    }
    for &(name, expected) in pins {
        let file = actual
            .files
            .get(name)
            .ok_or_else(|| integrity_error(name))?;
        check_digest(&file.sha256, Some(expected), name).map_err(integrity_error)?;
    }
    Ok(())
}

fn model_installation(dir: &Path, spec: &ModelSpec) -> Result<InstallManifest, VoiceError> {
    let manifest = installation(
        dir,
        spec.slug,
        spec.expected_sha256,
        spec.required_files.iter().copied(),
    )?;
    match spec.id {
        VoiceModelId::ParakeetV3Int8 => check_files(&manifest, PARAKEET_FILES)?,
        VoiceModelId::MoonshineBase => check_files(&manifest, MOONSHINE_FILES)?,
        _ => {
            let digest = &manifest.files[spec.required_files[0]];
            check_digest(&digest.sha256, spec.expected_sha256, spec.slug)
                .map_err(integrity_error)?;
        }
    }
    Ok(manifest)
}

// Never rewrite a damaged manifest or adopt unsigned weights on first use.
fn check_record(dir: &Path, actual: &InstallManifest, pinned: bool) -> Result<(), VoiceError> {
    if pinned && !dir.join(MANIFEST).try_exists().map_err(integrity_error)? {
        return Ok(());
    }
    if read_manifest(dir)? != *actual {
        return Err(integrity_error(&actual.artifact));
    }
    Ok(())
}

pub(crate) fn verify_cached_model(root: &Path, id: VoiceModelId) -> Result<u64, VoiceError> {
    let spec = model_spec(id);
    let dir = model_dir(root, id);
    let actual = model_installation(&dir, &spec)?;
    check_record(&dir, &actual, spec.expected_sha256.is_some())?;
    Ok(actual.files.values().map(|f| f.bytes).sum())
}

fn record_runtime(dir: &Path, extracted: &[PathBuf]) -> Result<(), VoiceError> {
    let names = extracted
        .iter()
        .map(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| integrity_error("invalid library name"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    write_manifest(
        dir,
        &installation(dir, "onnxruntime", Some(ORT_RUNTIME_SHA256), names)?,
    )
}

fn verified_runtime(file: &Path) -> bool {
    let Some(dir) = file.parent() else {
        return false;
    };
    let Some(name) = file.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    #[cfg(windows)]
    {
        name.eq_ignore_ascii_case("onnxruntime.dll")
            && installation(
                dir,
                "onnxruntime",
                Some(ORT_RUNTIME_SHA256),
                RUNTIME_FILES.iter().map(|&(file, _)| file),
            )
            .and_then(|actual| {
                check_files(&actual, RUNTIME_FILES)?;
                check_record(dir, &actual, true)
            })
            .is_ok()
    }
    #[cfg(not(windows))]
    {
        let Ok(m) = read_manifest(dir) else {
            return false;
        };
        m.files.contains_key(name)
            && installation(
                dir,
                "onnxruntime",
                Some(ORT_RUNTIME_SHA256),
                m.files.keys().map(String::as_str),
            )
            .is_ok_and(|actual| actual == m)
    }
}

/// Inspects on-disk presence and completeness for `id` inside `models_root`.
pub fn inspect_model_status(models_root: &Path, id: VoiceModelId) -> ModelInstallStatus {
    let spec = model_spec(id);
    let dir = models_root.join(spec.subdir);
    let part_file = models_root.join(format!("{}.part", spec.slug));

    let installed = dir.join(MANIFEST).exists()
        || spec
            .required_files
            .iter()
            .any(|name| dir.join(name).exists());
    if installed {
        return match verify_cached_model(models_root, id) {
            Ok(total_bytes) => ModelInstallStatus::Ready { total_bytes },
            Err(error) => ModelInstallStatus::Corrupt {
                reason: error.to_string(),
            },
        };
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
    fn usable(file: &Path) -> bool {
        fs::metadata(file).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
    }
    let dylib_name = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };

    // ORT_DYLIB_PATH is also set by our own initializer. A cached runtime
    // must not bypass its manifest merely because that variable is now set.
    let trusted_external = |file: &Path| {
        if !usable(file) {
            return false;
        }
        let managed = file.starts_with(models_root)
            || file.starts_with(default_runtime_dir(models_root))
            || file.parent().is_some_and(|dir| dir.join(MANIFEST).exists());
        !managed || verified_runtime(file)
    };
    if let Some(env_path) = std::env::var_os("ORT_DYLIB_PATH") {
        let candidate = PathBuf::from(env_path);
        if trusted_external(&candidate) {
            return Some(candidate);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let beside = parent.join(dylib_name);
        if trusted_external(&beside) {
            return Some(beside);
        }
    }
    let mut candidates = vec![
        default_runtime_dir(models_root).join(dylib_name),
        models_root.join("runtime").join(dylib_name),
        models_root.join(dylib_name),
    ];
    let mut ort_roots = vec![models_root.join("ort")];
    if models_root == default_models_root()
        && let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())
    {
        ort_roots.push(PathBuf::from(local).join("SkyStrike/models/ort"));
    }
    for root in ort_roots {
        candidates.push(root.join(dylib_name));
        candidates.push(root.join(ORT_RUNTIME_VERSION).join(dylib_name));
        candidates.push(root.join("runtimes/win-x64/native").join(dylib_name));
        candidates.push(
            root.join(ORT_RUNTIME_VERSION)
                .join("runtimes/win-x64/native")
                .join(dylib_name),
        );
    }
    candidates
        .into_iter()
        .find(|candidate| usable(candidate) && verified_runtime(candidate))
}

/// Initialize before any VAD or recognizer can trigger implicit ORT discovery.
pub fn ensure_ort_initialized() -> Result<PathBuf, VoiceError> {
    ensure_ort_for_root(&default_models_root())
}

pub(crate) fn ensure_ort_for_root(root: &Path) -> Result<PathBuf, VoiceError> {
    static LOADED: OnceLock<PathBuf> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(path) = LOADED.get() {
        return Ok(path.clone());
    }
    let _guard = INIT
        .lock()
        .map_err(|_| VoiceError::Bridge("ORT initialization lock failed".into()))?;
    if let Some(path) = LOADED.get() {
        return Ok(path.clone());
    }
    // Cache only success. Missing DLLs must be retryable after setup finishes.
    let path = resolve_onnxruntime_dylib(root).ok_or_else(|| {
        VoiceError::Bridge("ONNX Runtime is missing. Finish voice setup first.".into())
    })?;
    let path = std::path::absolute(path).map_err(|e| VoiceError::Bridge(e.to_string()))?;
    let result = std::panic::catch_unwind(|| -> ort::Result<()> {
        let builder = ort::init_from(&path)?.with_logger(std::sync::Arc::new(
            |level, _, _, location, message| {
                crate::engine::record_ort_placement(location, message);
                if matches!(
                    level,
                    ort::logging::LogLevel::Warning
                        | ort::logging::LogLevel::Error
                        | ort::logging::LogLevel::Fatal
                ) {
                    tracing::warn!("ONNX Runtime: {message}");
                }
            },
        ));
        let _ = builder.commit();
        ort::environment::Environment::current()?;
        Ok(())
    })
    .map_err(|_| VoiceError::Bridge("ONNX Runtime initialization panicked".into()))?;
    result.map_err(|e| {
        VoiceError::Bridge(format!("Cannot load ONNX Runtime {}: {e}", path.display()))
    })?;
    // Publish only a working runtime path. init_from above uses the explicit
    // path even when a prior environment variable points to a missing file.
    // SAFETY: concurrent process environment updates are supported on Windows.
    #[cfg(windows)]
    unsafe {
        std::env::set_var("ORT_DYLIB_PATH", &path);
    }
    Ok(LOADED.get_or_init(|| path).clone())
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
            for rel in spec.required_files.iter().copied().chain([MANIFEST]) {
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
) -> Result<(u64, f64, bool), VoiceError>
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
    if status != reqwest::StatusCode::OK || resp.url().scheme() != "https" {
        return Err(VoiceError::Bridge(format!(
            "{label} HTTP {status} from {url}"
        )));
    }

    let total_bytes = resp.content_length().unwrap_or(fallback_total_bytes);
    on_progress(0, total_bytes, 0.0, 0.0, "Downloading");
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
                ((downloaded as f64 / total_bytes as f64) * 100.0).min(99.0) as f32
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

    if downloaded == 0 {
        let _ = fs::remove_file(part_path);
        return Err(VoiceError::Bridge(format!("Empty download for {label}")));
    }
    let checksum_verified =
        check_digest(&format!("{:x}", hasher.finalize()), expected_sha256, label).inspect_err(
            |_| {
                let _ = fs::remove_file(part_path);
            },
        )?;
    let final_rate = downloaded as f64 / started.elapsed().as_secs_f64().max(0.001);
    Ok((downloaded, final_rate, checksum_verified))
}

fn check_digest(digest: &str, expected: Option<&str>, label: &str) -> Result<bool, VoiceError> {
    match expected {
        None => Ok(false),
        Some(pin) if digest.eq_ignore_ascii_case(pin) => Ok(true),
        Some(pin) => Err(VoiceError::Bridge(format!(
            "SHA-256 mismatch for {label}: got {digest}, expected {pin}"
        ))),
    }
}

/// Downloads and verifies ONNX Runtime (`onnxruntime.dll`) into `%LOCALAPPDATA%\PWDS\SkyStrike\runtime\` when missing.
pub async fn download_onnxruntime_to<F>(
    models_root: &Path,
    on_progress: F,
) -> Result<PathBuf, VoiceError>
where
    F: Fn(RuntimeDownloadProgress) + Send + Sync,
{
    ensure_runtime(models_root, on_progress, resolve_onnxruntime_dylib).await
}

async fn ensure_runtime(
    models_root: &Path,
    on_progress: impl Fn(RuntimeDownloadProgress) + Send + Sync,
    resolve: impl Fn(&Path) -> Option<PathBuf>,
) -> Result<PathBuf, VoiceError> {
    on_progress(RuntimeDownloadProgress {
        downloaded_bytes: 0,
        total_bytes: 0,
        percentage: VoiceSetupStage::Checking.percentage(0.0),
        checksum_verified: false,
        bytes_per_sec: 0.0,
        stage: "Checking".into(),
    });
    if let Some(existing) = resolve(models_root) {
        on_progress(RuntimeDownloadProgress {
            downloaded_bytes: 0,
            total_bytes: 0,
            percentage: VoiceSetupStage::DownloadingRuntime.percentage(100.0),
            checksum_verified: false,
            bytes_per_sec: 0.0,
            stage: "Cached".into(),
        });
        return Ok(existing);
    }

    fs::create_dir_all(models_root)
        .map_err(|e| VoiceError::Bridge(format!("Cannot create models root: {e}")))?;
    let runtime_dir = default_runtime_dir(models_root);
    let part_path = models_root.join("ort-runtime.part");

    let stage_progress = VoiceSetupStage::DownloadingRuntime;
    let (total_bytes, final_rate, checksum_verified) = stream_verified_file(
        ORT_RUNTIME_URL,
        &part_path,
        ORT_DOWNLOAD_BYTES,
        Some(ORT_RUNTIME_SHA256),
        "onnxruntime",
        &|downloaded_bytes, total_bytes, percentage, bytes_per_sec, stage| {
            on_progress(RuntimeDownloadProgress {
                downloaded_bytes,
                total_bytes,
                percentage: stage_progress.percentage(percentage),
                checksum_verified: false,
                bytes_per_sec,
                stage: stage.to_string(),
            });
        },
    )
    .await?;

    on_progress(RuntimeDownloadProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: stage_progress.percentage(99.5),
        checksum_verified,
        bytes_per_sec: final_rate,
        stage: "Installing".into(),
    });

    let libraries = if cfg!(windows) {
        extract_zip_win_x64_dlls(&part_path, &runtime_dir)?
    } else {
        extract_tar_lzma2_dlls(&part_path, &runtime_dir)?
    };
    record_runtime(&runtime_dir, &libraries)?;
    let _ = fs::remove_file(&part_path);

    let dylib = resolve(models_root).ok_or_else(|| {
        VoiceError::Bridge("ONNX Runtime archive extracted without onnxruntime library".into())
    })?;

    on_progress(RuntimeDownloadProgress {
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: stage_progress.percentage(100.0),
        checksum_verified,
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
            file_name
                .as_bytes()
                .last_chunk::<4>()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(b".dll"))
        } else if cfg!(target_os = "macos") {
            file_name.ends_with(".dylib")
        } else {
            file_name.ends_with(".so") || file_name.contains(".so.")
        };
        if !is_shared_lib {
            continue;
        }

        let out_path = dest_dir.join(file_name);
        install_file(&out_path, &mut entry)?;
        extracted.push(out_path);
    }

    if extracted.is_empty() {
        return Err(VoiceError::Bridge(
            "No ONNX Runtime shared libraries found in archive".into(),
        ));
    }
    Ok(extracted)
}

/// Extracts Windows x64 `.dll` libraries (`runtimes/win-x64/native/*.dll`) from a standard
/// ZIP / NuGet `.nupkg` archive flat into `dest_dir`, rejecting path traversal entries.
pub fn extract_zip_win_x64_dlls(
    archive_path: &Path,
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, VoiceError> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| VoiceError::Bridge(format!("Create ORT dir failed: {e}")))?;

    let bytes = fs::read(archive_path)
        .map_err(|e| VoiceError::Bridge(format!("Read ORT zip failed: {e}")))?;
    if bytes.len() < 22 {
        return Err(VoiceError::Bridge("ORT zip archive truncated".into()));
    }

    // Locate End of Central Directory (PK\x05\x06) scanning backwards up to 64 KiB + 22 bytes.
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if bytes[pos..pos + 4] == [0x50, 0x4B, 0x05, 0x06] {
            let comment_len = u16::from_le_bytes([bytes[pos + 20], bytes[pos + 21]]) as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| VoiceError::Bridge("Invalid ORT zip EOCD header".into()))?;
    let total_entries = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let mut cursor = cd_offset;
    let mut extracted = Vec::new();
    for _ in 0..total_entries {
        if cursor + 46 > bytes.len() || bytes[cursor..cursor + 4] != [0x50, 0x4B, 0x01, 0x02] {
            return Err(VoiceError::Bridge(
                "Corrupt ORT zip central directory entry".into(),
            ));
        }
        let method = u16::from_le_bytes([bytes[cursor + 10], bytes[cursor + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[cursor + 20],
            bytes[cursor + 21],
            bytes[cursor + 22],
            bytes[cursor + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[cursor + 28], bytes[cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[cursor + 30], bytes[cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[cursor + 32], bytes[cursor + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[cursor + 42],
            bytes[cursor + 43],
            bytes[cursor + 44],
            bytes[cursor + 45],
        ]) as usize;

        let name_end = cursor + 46 + name_len;
        if name_end > bytes.len() {
            return Err(VoiceError::Bridge("Truncated ORT zip entry name".into()));
        }
        let entry_name = std::str::from_utf8(&bytes[cursor + 46..name_end])
            .map_err(|e| VoiceError::Bridge(format!("Invalid UTF-8 ORT zip entry name: {e}")))?;
        cursor = name_end + extra_len + comment_len;

        let normalized: std::borrow::Cow<'_, str> = if entry_name.contains('\\') {
            std::borrow::Cow::Owned(entry_name.replace('\\', "/"))
        } else {
            std::borrow::Cow::Borrowed(entry_name)
        };
        let rel = Path::new(normalized.as_ref());
        for c in rel.components() {
            if matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(VoiceError::Bridge(format!(
                    "Unsafe path traversal entry in ORT zip: {entry_name}"
                )));
            }
        }

        const WIN_X64_PREFIX: &[u8] = b"runtimes/win-x64/native/";
        let norm_bytes = normalized.as_bytes();
        let is_win_x64_dll = norm_bytes
            .get(..WIN_X64_PREFIX.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(WIN_X64_PREFIX))
            && norm_bytes
                .last_chunk::<4>()
                .is_some_and(|tail| tail.eq_ignore_ascii_case(b".dll"));
        if !is_win_x64_dll {
            continue;
        }
        let Some(file_name) = rel.file_name().and_then(|n| n.to_str()) else {
            continue;
        };

        if local_off + 30 > bytes.len()
            || bytes[local_off..local_off + 4] != [0x50, 0x4B, 0x03, 0x04]
        {
            return Err(VoiceError::Bridge(
                "Corrupt ORT zip local file header".into(),
            ));
        }
        let l_name_len =
            u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > bytes.len() {
            return Err(VoiceError::Bridge(
                "Truncated ORT zip compressed payload".into(),
            ));
        }
        let raw_payload = &bytes[data_start..data_end];
        let out_path = dest_dir.join(file_name);
        match method {
            0 => {
                let mut src = raw_payload;
                install_file(&out_path, &mut src)?;
            }
            8 => {
                let mut decoder = DeflateDecoder::new(raw_payload);
                install_file(&out_path, &mut decoder)?;
            }
            other => {
                return Err(VoiceError::Bridge(format!(
                    "Unsupported ORT zip compression method {other} for {file_name}"
                )));
            }
        }
        extracted.push(out_path);
    }

    if extracted.is_empty() {
        return Err(VoiceError::Bridge(
            "No win-x64 ONNX Runtime DLLs found in NuGet zip archive".into(),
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
    let stage_progress = if id == VoiceModelId::SileroVadV4 {
        VoiceSetupStage::DownloadingVad
    } else {
        VoiceSetupStage::DownloadingModel
    };
    let (total_bytes, final_rate, checksum_verified) = stream_verified_file(
        spec.primary_url,
        &part_path,
        id.download_bytes(),
        spec.expected_sha256,
        spec.slug,
        &|downloaded_bytes, total_bytes, percentage, bytes_per_sec, stage| {
            on_progress(DownloadProgress {
                model_id: id,
                downloaded_bytes,
                total_bytes,
                percentage: stage_progress.percentage(percentage),
                checksum_verified: false,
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
        percentage: stage_progress.percentage(99.5),
        checksum_verified,
        bytes_per_sec: final_rate,
        stage: "Installing".into(),
    });

    match spec.artifact_kind {
        ArtifactKind::TarGzDirectory => {
            let installed = extract_model_files(&part_path, &target_dir)?;
            if !spec
                .required_files
                .iter()
                .all(|file| installed.contains(&target_dir.join(file)))
            {
                return Err(integrity_error("incomplete model archive"));
            }
            let _ = fs::remove_file(&part_path);
        }
        ArtifactKind::SingleFile => {
            let file_name = spec.required_files.first().copied().unwrap_or("model.bin");
            let dest = target_dir.join(file_name);
            fs::rename(&part_path, &dest)
                .map_err(|e| VoiceError::Bridge(format!("Install file failed: {e}")))?;
        }
    }

    let manifest = model_installation(&target_dir, &spec)?;
    write_manifest(&target_dir, &manifest)?;
    verify_cached_model(models_root, id)?;

    on_progress(DownloadProgress {
        model_id: id,
        downloaded_bytes: total_bytes,
        total_bytes,
        percentage: stage_progress.percentage(100.0),
        checksum_verified,
        bytes_per_sec: final_rate,
        stage: "Ready".into(),
    });

    Ok(target_dir)
}

/// Safely extracts a `.tar.gz` archive into `dest_dir`, rejecting path traversal (`..` / absolute)
/// and stripping a redundant single top-level wrapper folder when present.
pub fn extract_tar_gz_safe(archive_path: &Path, dest_dir: &Path) -> Result<(), VoiceError> {
    extract_model_files(archive_path, dest_dir).map(|_| ())
}

fn extract_model_files(archive_path: &Path, dest_dir: &Path) -> Result<Vec<PathBuf>, VoiceError> {
    let mut installed = Vec::new();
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
        let mut first_comp = None;
        let mut comp_count = 0usize;
        for c in rel.components() {
            match c {
                Component::Normal(seg) => {
                    if first_comp.is_none() {
                        first_comp = Some(seg);
                    }
                    comp_count += 1;
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(VoiceError::Bridge(format!(
                        "Unsafe path traversal entry in archive: {}",
                        rel.display()
                    )));
                }
            }
        }
        if comp_count > 1 {
            if let Some(top) = first_comp
                && !top_dirs.contains(top)
            {
                top_dirs.insert(top.to_os_string());
            }
        } else if comp_count == 1 && entry.header().entry_type().is_file() {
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
        let out_path = {
            let rel = entry
                .path()
                .map_err(|e| VoiceError::Bridge(format!("Invalid tar path: {e}")))?;
            let mut parts = rel.components().filter_map(|c| match c {
                Component::Normal(s) => Some(s),
                _ => None,
            });
            let Some(first) = parts.next() else {
                continue;
            };
            let mut out_path = dest_dir.to_path_buf();
            if strip_wrapper {
                if let Some(second) = parts.next() {
                    out_path.push(second);
                } else {
                    out_path.push(first);
                }
            } else {
                out_path.push(first);
            }
            for part in parts {
                out_path.push(part);
            }
            out_path
        };
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| VoiceError::Bridge(format!("Create parent dir failed: {e}")))?;
        }
        install_file(&out_path, &mut entry)?;
        installed.push(out_path);
    }

    Ok(installed)
}

/// Never expose a partial DLL or model under its final name. A failed
/// extraction leaves the previous file readable and bounds memory use even
/// for the Parakeet encoder (over 650 MB uncompressed).
fn install_file(path: &Path, source: &mut impl Read) -> Result<(), VoiceError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "install-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&tmp)
        .map_err(|e| VoiceError::Bridge(format!("Cannot stage {}: {e}", path.display())))?;
    let copied = std::io::copy(source, &mut file).and_then(|_| file.flush());
    drop(file);
    copied.and_then(|_| fs::rename(&tmp, path)).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        VoiceError::Bridge(format!("Cannot install {}: {e}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cached_runtime_emits_checking_then_cached_without_claiming_a_hash() {
        let events = Mutex::new(Vec::new());
        let path = ensure_runtime(
            Path::new("models"),
            |e| events.lock().unwrap().push(e),
            |_| Some(PathBuf::from("cached-runtime")),
        )
        .await
        .unwrap();
        assert_eq!(path, Path::new("cached-runtime"));
        let events = events.into_inner().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!((&*events[0].stage, events[0].percentage), ("Checking", 2.0));
        assert_eq!((&*events[1].stage, events[1].percentage), ("Cached", 25.0));
        assert!(
            events
                .iter()
                .all(|p| p.downloaded_bytes == 0 && !p.checksum_verified)
        );
    }

    #[test]
    fn interrupted_install_does_not_publish_incomplete_weights() {
        struct Interrupted;
        impl Read for Interrupted {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("truncated"))
            }
        }
        let root = std::env::temp_dir().join(format!("skystrike-weights-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("encoder.onnx");
        fs::write(&path, b"working").unwrap();
        let mut truncated = b"part".as_slice().chain(Interrupted);
        assert!(install_file(&path, &mut truncated).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"working");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        install_file(&path, &mut b"complete".as_slice()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn setup_progress_is_monotonic_and_checking_is_never_nearly_done() {
        use VoiceSetupStage::*;
        for (stage, low, high) in [
            (Checking, 2., 2.),
            (DownloadingRuntime, 5., 25.),
            (DownloadingVad, 25., 35.),
            (DownloadingModel, 35., 92.),
            (LoadingEngine, 92., 100.),
            (Ready, 100., 100.),
        ] {
            assert_eq!(stage.percentage(f32::NAN), low);
            assert_eq!(stage.percentage(-1.), low);
            assert_eq!(stage.percentage(50.), (low + high) / 2.);
            assert_eq!(stage.percentage(150.), high);
        }
    }

    #[test]
    fn checksum_status_requires_comparison_and_unwired_tts_stays_hidden() {
        let digest = format!("{:x}", Sha256::digest(b"test"));
        assert!(!check_digest(&digest, None, "test").unwrap());
        assert!(check_digest(&digest, Some(&digest.to_ascii_uppercase()), "test").unwrap());
        assert!(check_digest(&digest, Some("wrong"), "test").is_err());
        for &id in VoiceModelId::ALL {
            if id != VoiceModelId::KokoroV1Onnx {
                let pin = model_spec(id).expected_sha256.unwrap();
                assert_eq!(pin.len(), 64);
                assert!(pin.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
        assert!(!VoiceModelId::KokoroV1Onnx.is_wired_for_tts());
        let previous: RuntimeDownloadProgress = serde_json::from_str(
            r#"{"downloaded_bytes":1,"total_bytes":1,"percentage":100,"bytes_per_sec":0,"stage":"Ready"}"#).unwrap();
        assert!(!previous.checksum_verified);
    }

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

        // Runtime availability is process-wide and another test may initialize
        // ORT concurrently. Exercise both states with an explicit snapshot.
        let engine = SpeechEngineKind::ParakeetV3;
        let speech_bytes = VoiceModelId::ParakeetV3Int8.download_bytes();
        let vad_bytes = VoiceModelId::SileroVadV4.download_bytes();
        assert_eq!(
            missing_setup_bytes(&temp_root, engine, false),
            speech_bytes + vad_bytes + ORT_DOWNLOAD_BYTES
        );
        assert_eq!(
            missing_setup_bytes(&temp_root, engine, true),
            speech_bytes + vad_bytes
        );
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
        assert!(matches!(
            inspect_model_status(&temp_root, VoiceModelId::ParakeetV3Int8),
            ModelInstallStatus::Corrupt { .. }
        ));
        let spec = model_spec(VoiceModelId::ParakeetV3Int8);
        let record = installation(
            &target,
            spec.slug,
            spec.expected_sha256,
            spec.required_files.iter().copied(),
        )
        .unwrap();
        write_manifest(&target, &record).unwrap();
        check_record(&target, &record, false).unwrap();
        // An internally consistent manifest cannot bless fake extracted files.
        assert!(model_installation(&target, &spec).is_err());

        let catalog = inspect_catalog(&temp_root);
        assert_eq!(catalog.len(), 5);
        assert!(matches!(
            catalog[0].status,
            ModelInstallStatus::Corrupt { .. }
        ));
        assert_eq!(
            missing_setup_bytes(&temp_root, engine, false),
            speech_bytes + vad_bytes + ORT_DOWNLOAD_BYTES
        );
        assert_eq!(
            missing_setup_bytes(&temp_root, engine, true),
            speech_bytes + vad_bytes
        );
        let runtime_path = temp_root.join(format!(
            "{}onnxruntime{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ));
        fs::write(&runtime_path, b"stub for discovery only").unwrap();
        record_runtime(&temp_root, std::slice::from_ref(&runtime_path)).unwrap();
        assert_eq!(verified_runtime(&runtime_path), !cfg!(windows));

        // Same-length tampering cannot pass a size-only check.
        let file = target.join(spec.required_files[0]);
        let mut modified = fs::read(&file).unwrap();
        modified[0] ^= 1;
        fs::write(&file, &modified).unwrap();
        assert!(matches!(
            inspect_model_status(&temp_root, spec.id),
            ModelInstallStatus::Corrupt { .. }
        ));
        fs::write(target.join(MANIFEST), b"{}").unwrap();
        assert!(!inspect_model_status(&temp_root, spec.id).is_ready());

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
        assert!(!verified_runtime(&extracted[0]));
        record_runtime(&runtime_dir, &extracted).unwrap();
        assert_eq!(verified_runtime(&extracted[0]), !cfg!(windows));
        fs::write(&extracted[0], b"corrupt").unwrap();
        assert!(!verified_runtime(&extracted[0]));

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn extracts_win_x64_onnxruntime_dll_from_nupkg_zip() {
        let temp_root = std::env::temp_dir().join(format!(
            "skystrike_ort_zip_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&temp_root).unwrap();

        // Build a minimal stored-entry ZIP containing runtimes/win-x64/native/onnxruntime.dll.
        let name = b"runtimes/win-x64/native/onnxruntime.dll";
        let data = b"MZ-stub-directml-ort";
        let mut zip = Vec::new();
        // Local file header
        zip.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        zip.extend_from_slice(&0u16.to_le_bytes()); // time
        zip.extend_from_slice(&0u16.to_le_bytes()); // date
        zip.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused here)
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(name);
        zip.extend_from_slice(data);
        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        zip.extend_from_slice(name);
        let cd_size = zip.len() as u32 - cd_offset;
        // EOCD
        zip.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let zip_path = temp_root.join("ort.nupkg");
        fs::write(&zip_path, &zip).unwrap();
        let runtime_dir = temp_root.join("runtime");
        let extracted = extract_zip_win_x64_dlls(&zip_path, &runtime_dir).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_eq!(fs::read(runtime_dir.join("onnxruntime.dll")).unwrap(), data);

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn archive_pins_cover_every_required_file() {
        for (id, pins) in [
            (VoiceModelId::ParakeetV3Int8, PARAKEET_FILES),
            (VoiceModelId::MoonshineBase, MOONSHINE_FILES),
        ] {
            let spec = model_spec(id);
            assert_eq!(pins.len(), spec.required_files.len());
            for &(name, hash) in pins {
                assert!(spec.required_files.contains(&name));
                assert_eq!(hash.len(), 64);
                assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn recorded_artifacts_require_manifest_size_and_contents_even_with_stale_part() {
        let root = std::env::temp_dir().join(format!("skystrike-recorded-{}", std::process::id()));
        let spec = model_spec(VoiceModelId::KokoroV1Onnx);
        let dir = root.join(spec.subdir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(spec.required_files[0]);
        fs::write(&path, b"weights").unwrap();
        assert!(!inspect_model_status(&root, spec.id).is_ready());
        let record = model_installation(&dir, &spec).unwrap();
        write_manifest(&dir, &record).unwrap();
        assert_eq!(
            inspect_model_status(&root, spec.id),
            ModelInstallStatus::Ready { total_bytes: 7 }
        );
        fs::write(root.join(format!("{}.part", spec.slug)), b"stale").unwrap();
        for data in ["WEIGHTS", "short"] {
            fs::write(&path, data).unwrap();
            assert!(matches!(
                inspect_model_status(&root, spec.id),
                ModelInstallStatus::Corrupt { .. }
            ));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn single_file_pins_override_self_consistent_but_wrong_manifest() {
        let root = std::env::temp_dir().join(format!("skystrike-voice-pin-{}", std::process::id()));
        let spec = model_spec(VoiceModelId::SileroVadV4);
        let dir = root.join(spec.subdir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(spec.required_files[0]), b"unverified").unwrap();
        assert!(verify_cached_model(&root, spec.id).is_err());
        let fake = installation(
            &dir,
            spec.slug,
            spec.expected_sha256,
            spec.required_files.iter().copied(),
        )
        .unwrap();
        write_manifest(&dir, &fake).unwrap();
        assert!(matches!(
            inspect_model_status(&root, spec.id),
            ModelInstallStatus::Corrupt { .. }
        ));
        delete_model_dir(&root, spec.id).unwrap();
        assert!(!dir.join(MANIFEST).exists());
        fs::remove_dir_all(root).unwrap();
    }
}
