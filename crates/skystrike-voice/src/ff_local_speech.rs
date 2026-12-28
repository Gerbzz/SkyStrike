//! Pure-Rust port of Freefall's `audio/local_speech.py`.
//!
//! Speech-to-text on this computer: a small catalog of open models pinned to
//! verified Hugging Face revisions and SHA-256 digests, run locally on the CPU.
//!
//! Specs: `parakeet:v3`, `canary:180m-flash`, `whisper:small`, `whisper:turbo`.
//! Each model file is copied from a verified local cache (or downloaded once
//! from its pinned revision, falling back to listed older revisions when an
//! upstream repo rewrites history) and appears under its final name only after
//! its exact byte count and SHA-256 match.
//!
//! After installation, nothing leaves the machine to transcribe.

use std::env;
use std::error::Error;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::{Stream, StreamExt};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::VoiceError;

/// Sample rate expected by all local STT models in this catalog (16 kHz).
pub const RATE: u32 = 16_000;

/// Maximum intra-op thread count (`more is slower for Parakeet on the machines measured`).
pub const THREADS: usize = 4;

/// Streaming read/write chunk size (1 MiB).
pub const CHUNK: usize = 1 << 20;

/// Minimum utterance length in 16 kHz samples (100 ms); shorter audio returns `""`.
pub const MIN_UTTERANCE_SAMPLES: usize = (RATE / 10) as usize;

/// Default model specification.
pub const DEFAULT: &str = "parakeet:v3";

/// Vendor name for the loopback Whisper server (`stt.LocalWhisper`).
pub const LOCAL_VENDOR: &str = "whisper-local";

/// Base URL used to resolve pinned model artifacts.
pub const HUGGINGFACE_BASE: &str = "https://huggingface.co";

/// Message returned when the host runtime is unsupported.
pub const UNSUPPORTED: &str = "On-device speech needs a supported local runtime; this build cannot run on-device speech models.";

/// Message returned when the local speech inference runtime is missing.
pub const NO_RUNTIME: &str = "On-device speech runtime (ONNX Runtime) is not installed on this computer. Install the local speech runtime, then try again.";

/// Default HTTP request timeout for model downloads.
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

/// Unique counter for temporary `.part` files so overlapping installs never collide.
static PART_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Error returned when a local speech model cannot be installed, removed, or run.
///
/// `message` is the concise line shown to the user (the overlay fits 40 chars
/// when shortened). `detail` holds the full reason for logs and defaults to
/// `message`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalSpeechError {
    pub message: String,
    pub detail: String,
}

impl LocalSpeechError {
    /// Creates an error where `detail` matches `message`.
    pub fn new(message: impl Into<String>) -> Self {
        let message = message.into();
        let detail = message.clone();
        Self { message, detail }
    }

    /// Creates an error with a separate short user-facing `message` and full `detail`.
    pub fn with_detail(message: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for LocalSpeechError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for LocalSpeechError {}

impl From<LocalSpeechError> for VoiceError {
    fn from(err: LocalSpeechError) -> Self {
        Self::Bridge(err.detail)
    }
}

/// Pinned file entry inside a [`LocalModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LocalModelFile {
    /// Filename stored inside the local model directory.
    pub saved_name: &'static str,
    /// Path relative to the Hugging Face repository root.
    pub remote_path: &'static str,
    /// Exact expected byte size.
    pub size: u64,
    /// Exact expected lowercase SHA-256 hex digest (64 characters).
    pub sha256: &'static str,
}

/// Metadata and pinned artifact manifest for a local on-device speech model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LocalModel {
    /// Catalog spec identifier (e.g. `"parakeet:v3"`).
    pub spec: &'static str,
    /// Subdirectory name under [`models_root`].
    pub folder: &'static str,
    /// Hugging Face repository (`owner/repo`).
    pub repo: &'static str,
    /// Primary pinned 40-character commit SHA.
    pub revision: &'static str,
    /// Exact file manifest required for this model.
    pub files: &'static [LocalModelFile],
    /// Backend model architecture kind (e.g. `"nemo-conformer-tdt"`).
    pub kind: &'static str,
    /// Quantization / file variant suffix (e.g. `"int8"`, `"mix"`, `"quantized"`).
    pub variant: &'static str,
    /// Languages that must be passed explicitly; empty means auto-detect.
    pub languages: &'static [&'static str],
    /// Older revisions that also serve some of these exact files, tried in
    /// order when `revision` answers 404 or different bytes: hashes, not the
    /// revision, decide what is installed.
    pub older: &'static [&'static str],
}

impl LocalModel {
    /// Total byte size across all files in this model manifest.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Primary revision followed by any fallback older revisions.
    pub fn revisions(&self) -> impl Iterator<Item = &'static str> {
        std::iter::once(self.revision).chain(self.older.iter().copied())
    }

    /// Full Hugging Face resolve URL for a given revision and remote path.
    pub fn download_url(&self, revision: &str, remote_path: &str) -> String {
        format!(
            "{HUGGINGFACE_BASE}/{}/resolve/{revision}/{remote_path}",
            self.repo
        )
    }
}

const PARAKEET_V3_FILES: &[LocalModelFile] = &[
    LocalModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        size: 131,
        sha256: "7bca5613d27a6afbd685bc7fed04a216e75370c5e62db1d14dbd97bbdc8b29cd",
    },
    LocalModelFile {
        saved_name: "vocab.txt",
        remote_path: "vocab.txt",
        size: 93_939,
        sha256: "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    },
    LocalModelFile {
        saved_name: "decoder_joint-model.int8.onnx",
        remote_path: "decoder_joint-model.int8.onnx",
        size: 18_202_004,
        sha256: "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
    },
    LocalModelFile {
        saved_name: "encoder-model.int8.onnx",
        remote_path: "encoder-model.int8.onnx",
        size: 652_183_999,
        sha256: "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
    },
];

const CANARY_180M_FLASH_FILES: &[LocalModelFile] = &[
    LocalModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        size: 193,
        sha256: "9aaa81c1b2c812b338e9ad4fbe008ce5e8f0dea54adcf7730b5409af0e494734",
    },
    LocalModelFile {
        saved_name: "vocab.txt",
        remote_path: "vocab.txt",
        size: 53_555,
        sha256: "2dae6fc7815f9640645e0c765522b278ee0cef49b482d91f6913e334628d3e77",
    },
    LocalModelFile {
        saved_name: "decoder-model.mix.onnx",
        remote_path: "decoder-model.int8.onnx",
        size: 85_230_868,
        sha256: "ee46ef52e0c998483814808e6fac5e7bb004e1356aadd478b237fb15798fc5bd",
    },
    LocalModelFile {
        saved_name: "encoder-model.mix.onnx",
        remote_path: "encoder-model.onnx",
        size: 497_185_209,
        sha256: "26bb3b5d51019dc52ab2896204e39544b1df38612c36a9f653db44380fa37bff",
    },
];

const WHISPER_SMALL_FILES: &[LocalModelFile] = &[
    LocalModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        size: 2_227,
        sha256: "457854d452f17661e197d74aee12b8e74fb75ba30ebfaa7426d0d61ea1e08a18",
    },
    LocalModelFile {
        saved_name: "vocab.json",
        remote_path: "vocab.json",
        size: 1_036_584,
        sha256: "50d6a919f0a0601d56a04eb583c780d18553aa388254ba3158eb6a00f13e2c1a",
    },
    LocalModelFile {
        saved_name: "added_tokens.json",
        remote_path: "added_tokens.json",
        size: 34_604,
        sha256: "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1",
    },
    LocalModelFile {
        saved_name: "encoder_model_quantized.onnx",
        remote_path: "onnx/encoder_model_quantized.onnx",
        size: 92_326_160,
        sha256: "a43a83f3c5361cd591cfa7c36f14b43cf7cb22f47a415cc14a8d557be800fa92",
    },
    LocalModelFile {
        saved_name: "decoder_model_merged_quantized.onnx",
        remote_path: "onnx/decoder_model_merged_quantized.onnx",
        size: 156_750_845,
        sha256: "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9",
    },
];

const WHISPER_TURBO_FILES: &[LocalModelFile] = &[
    LocalModelFile {
        saved_name: "config.json",
        remote_path: "config.json",
        size: 1_332,
        sha256: "35cd83669f75bc2867f3b3a4461850392d5e308cd6ea951c3700539883c28df1",
    },
    LocalModelFile {
        saved_name: "vocab.json",
        remote_path: "vocab.json",
        size: 1_036_558,
        sha256: "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387",
    },
    LocalModelFile {
        saved_name: "added_tokens.json",
        remote_path: "added_tokens.json",
        size: 34_648,
        sha256: "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0",
    },
    LocalModelFile {
        saved_name: "encoder_model_quantized.onnx",
        remote_path: "onnx/encoder_model_quantized.onnx",
        size: 644_822_195,
        sha256: "d2f853dc3254fdc0079f55dd4433ea716ac98ec5574d3b475f288f2a77cebba9",
    },
    LocalModelFile {
        saved_name: "decoder_model_merged_quantized.onnx",
        remote_path: "onnx/decoder_model_merged_quantized.onnx",
        size: 439_936_716,
        sha256: "61481bd3be3a445d5a4b9070e8f8b2c6cc4fbbbbdc9f0e7ed048a132b8b84e0d",
    },
];

/// Pinned catalog of supported local speech-to-text models.
///
/// Matches Freefall's `local_speech.MODELS` byte-for-byte, excluding upstream
/// revisions that were removed (`36f28a2` for Parakeet and `a9b578f` for Canary).
pub const MODELS: &[LocalModel] = &[
    LocalModel {
        spec: "parakeet:v3",
        folder: "parakeet-tdt-0.6b-v3-int8",
        repo: "istupakov/parakeet-tdt-0.6b-v3-onnx",
        revision: "676e7dfc730a954fba4463b3c03611ab513fa273",
        files: PARAKEET_V3_FILES,
        kind: "nemo-conformer-tdt",
        variant: "int8",
        languages: &[],
        older: &[
            "52f237ef8ceb35228717b31a9f689eec2b5d704b", // config.json and vocab.txt
            "30888a17aa193ffcca9f8c9348bc03cee370bcc5", // vocab.txt and both weights
        ],
    },
    // The int8 encoder invents text on CPUs without VNNI (Intel Macs), so this
    // pairs the full-precision encoder with the int8 decoder from a5a8427.
    LocalModel {
        spec: "canary:180m-flash",
        folder: "canary-180m-flash-mix",
        repo: "istupakov/canary-180m-flash-onnx",
        revision: "a5a8427ca53ed2a2f3e7ef61b7bb5fe9c77b50cb",
        files: CANARY_180M_FLASH_FILES,
        kind: "nemo-conformer-aed",
        variant: "mix",
        languages: &["en", "de", "es", "fr"],
        older: &[],
    },
    LocalModel {
        spec: "whisper:small",
        folder: "whisper-small-quantized",
        repo: "onnx-community/whisper-small",
        revision: "36050c46d777d46dc4b5f43f6d90574fc38f8732",
        files: WHISPER_SMALL_FILES,
        kind: "whisper",
        variant: "quantized",
        languages: &[],
        older: &[],
    },
    LocalModel {
        spec: "whisper:turbo",
        folder: "whisper-large-v3-turbo-quantized",
        repo: "onnx-community/whisper-large-v3-turbo",
        revision: "360ebcde2559d60bb474678be3c1de9ef347d01a",
        files: WHISPER_TURBO_FILES,
        kind: "whisper",
        variant: "quantized",
        languages: &[],
        older: &[],
    },
];

/// Splits a `"vendor:model"` spec string into `(vendor_lowercased, model_trimmed)`.
///
/// Mirrors Freefall's `config.split_spec`.
pub fn split_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        Some((vendor, rest)) => (vendor.trim().to_ascii_lowercase(), rest.trim().to_owned()),
        None => (spec.trim().to_ascii_lowercase(), String::new()),
    }
}

/// Looks up a catalog model by its spec identifier (e.g. `"parakeet:v3"`).
pub fn find_model(spec: &str) -> Option<&'static LocalModel> {
    MODELS.iter().find(|m| m.spec == spec)
}

/// Returns `true` when `spec` refers to a model in [`MODELS`].
pub fn is_local(spec: &str) -> bool {
    find_model(spec).is_some()
}

/// Returns `true` when speech-to-text stays on this machine (loopback Whisper
/// server or a local model managed by this module).
///
/// Live mode, which streams the microphone to its model, is refused when this
/// returns `true`.
pub fn voice_stays_local(stt_spec: &str) -> bool {
    split_spec(stt_spec).0 == LOCAL_VENDOR || is_local(stt_spec)
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        return home_dir();
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        return home_dir().join(rest);
    }
    PathBuf::from(raw)
}

/// Root folder holding downloaded local speech models.
///
/// Checks `FREEFALL_MODELS_DIR` first (with `~` expansion), then uses
/// `~/Library/Application Support/Freefall/models` on macOS or
/// `~/.freefall/models` elsewhere.
pub fn models_root() -> PathBuf {
    if let Some(root) = env::var("FREEFALL_MODELS_DIR")
        .ok()
        .filter(|s| !s.is_empty())
    {
        return expand_tilde(&root);
    }
    if cfg!(target_os = "macos") {
        home_dir()
            .join("Library")
            .join("Application Support")
            .join("Freefall")
            .join("models")
    } else {
        home_dir().join(".freefall").join("models")
    }
}

/// Directory for `model` under an explicit `root`.
pub fn model_dir_in(root: &Path, model: &LocalModel) -> PathBuf {
    root.join(model.folder)
}

/// Directory for catalog spec `spec` under [`models_root`].
pub fn model_dir(spec: &str) -> Result<PathBuf, LocalSpeechError> {
    let model = find_model(spec)
        .ok_or_else(|| LocalSpeechError::new(format!("Unknown local speech model: {spec}")))?;
    Ok(model_dir_in(&models_root(), model))
}

/// Model folders of another app that may hold the same verified files (Handy).
pub fn other_copies() -> Vec<PathBuf> {
    if cfg!(target_os = "macos") {
        vec![
            home_dir()
                .join("Library")
                .join("Application Support")
                .join("com.pais.handy")
                .join("models"),
        ]
    } else {
        Vec::new()
    }
}

/// Always `true` in the native Rust runtime (no Python 3.12/3.13 wheel gate).
pub const fn runtime_supported() -> bool {
    true
}

/// Returns `true` when an ONNX Runtime shared library is discoverable on disk.
pub fn runtime_available() -> bool {
    crate::models::resolve_onnxruntime_dylib(&models_root()).is_some()
        || crate::models::resolve_onnxruntime_dylib(&crate::models::default_models_root()).is_some()
}

/// Returns `true` when all files for `model` exist under `root` as regular files
/// with the exact expected byte sizes.
///
/// Checks sizes only: SHA-256 digests are verified when files are written.
pub fn installed_in(root: &Path, model: &LocalModel) -> bool {
    let folder = model_dir_in(root, model);
    for file in model.files {
        // Single metadata lookup avoids racing separate type and size checks.
        match fs::metadata(folder.join(file.saved_name)) {
            Ok(meta) if meta.is_file() && meta.len() == file.size => {}
            _ => return false,
        }
    }
    true
}

/// Returns `true` when all files for catalog spec `spec` are installed under [`models_root`].
pub fn installed(spec: &str) -> bool {
    find_model(spec).is_some_and(|model| installed_in(&models_root(), model))
}

/// Explains why `spec` cannot run right now using explicit environment checks,
/// or returns `None` when ready.
pub fn problem_with(spec: &str, supported: bool, runtime_ok: bool, root: &Path) -> Option<String> {
    if !supported {
        return Some(UNSUPPORTED.to_owned());
    }
    if !runtime_ok {
        return Some(NO_RUNTIME.to_owned());
    }
    let Some(model) = find_model(spec) else {
        return Some(format!("Unknown speech model {spec}."));
    };
    if !installed_in(root, model) {
        let fix = format!(
            "Download it in Settings > Voice, or run: freefall speech-model install {spec}"
        );
        return Some(format!("The speech model {spec} is not downloaded. {fix}"));
    }
    None
}

/// Explains why `spec` cannot run right now on this machine, or returns `None`.
pub fn problem(spec: &str) -> Option<String> {
    problem_with(
        spec,
        runtime_supported(),
        runtime_available(),
        &models_root(),
    )
}

/// Returns a ready local model spec other than `exclude` using explicit checks.
pub fn downloaded_with(
    exclude: &str,
    supported: bool,
    runtime_ok: bool,
    root: &Path,
) -> Option<&'static str> {
    MODELS.iter().find_map(|model| {
        if model.spec != exclude && problem_with(model.spec, supported, runtime_ok, root).is_none()
        {
            Some(model.spec)
        } else {
            None
        }
    })
}

/// Returns a speech model on this computer that can run now, other than `exclude`:
/// push-to-talk's fallback when the configured speech-to-text cannot work.
pub fn downloaded(exclude: &str) -> Option<&'static str> {
    downloaded_with(
        exclude,
        runtime_supported(),
        runtime_available(),
        &models_root(),
    )
}

/// Validates `SSL_CERT_FILE` (or else `SSL_CERT_DIR`) without building an HTTP client.
///
/// Mirrors Python's `local_speech.ca_problem`: if the first set variable points
/// to an existing file/directory, returns `None` immediately without checking
/// the second variable.
pub fn ca_problem_from(ssl_cert_file: Option<&str>, ssl_cert_dir: Option<&str>) -> Option<String> {
    if let Some(path) = ssl_cert_file.filter(|s| !s.is_empty()) {
        if Path::new(path).is_file() {
            return None;
        }
        return Some(format!(
            "SSL_CERT_FILE names {path}, which does not exist. Point SSL_CERT_FILE at your CA certificates or unset it, then try again."
        ));
    }
    if let Some(path) = ssl_cert_dir.filter(|s| !s.is_empty()) {
        if Path::new(path).is_dir() {
            return None;
        }
        return Some(format!(
            "SSL_CERT_DIR names {path}, which does not exist. Point SSL_CERT_DIR at your CA certificates or unset it, then try again."
        ));
    }
    None
}

/// Checks the process `SSL_CERT_FILE` and `SSL_CERT_DIR` environment variables.
pub fn ca_problem() -> Option<String> {
    let cert_file = env::var("SSL_CERT_FILE").ok();
    let cert_dir = env::var("SSL_CERT_DIR").ok();
    ca_problem_from(cert_file.as_deref(), cert_dir.as_deref())
}

/// Transport error returned by [`SyncHttpClient`] or [`AsyncHttpClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpTransportError {
    pub kind: String,
    pub detail: String,
}

impl HttpTransportError {
    pub fn new(kind: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            detail: detail.into(),
        }
    }

    fn into_download_error(self) -> LocalSpeechError {
        LocalSpeechError::with_detail(
            format!(
                "Download failed ({}). Check your connection and try again.",
                self.kind
            ),
            format!("Download failed ({}): {}", self.kind, self.detail),
        )
    }
}

/// Outcome of a single streaming GET request (synchronous transport).
pub enum SyncFetchOutcome<'a> {
    /// HTTP 2xx with a streaming body reader.
    Ok(Box<dyn Read + 'a>),
    /// HTTP 404 (triggers fallback to older pinned revisions).
    NotFound,
}

/// Pluggable synchronous HTTP transport used by [`install_sync_with_client`].
pub trait SyncHttpClient {
    fn get_stream<'a>(&'a mut self, url: &str) -> Result<SyncFetchOutcome<'a>, HttpTransportError>;
}

/// Boxed asynchronous byte stream yielding downloaded chunks.
pub type AsyncByteStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, HttpTransportError>> + Send>>;

/// Outcome of a single streaming GET request (asynchronous transport).
pub enum AsyncFetchOutcome {
    /// HTTP 2xx with an asynchronous chunk stream.
    Ok(AsyncByteStream),
    /// HTTP 404 (triggers fallback to older pinned revisions).
    NotFound,
}

/// Boxed future returned by [`AsyncHttpClient::get_stream`].
pub type AsyncFetchFuture<'a> =
    Pin<Box<dyn Future<Output = Result<AsyncFetchOutcome, HttpTransportError>> + Send + 'a>>;

/// Pluggable asynchronous HTTP transport used by [`install_async_with_client`].
pub trait AsyncHttpClient: Send {
    fn get_stream<'a>(&'a mut self, url: &'a str) -> AsyncFetchFuture<'a>;
}

/// Default `reqwest`-backed streaming HTTP client.
///
/// Built lazily only when a file actually needs to be downloaded from the
/// network, so local-copy installs never inspect CA settings or open sockets.
pub struct ReqwestModelClient {
    client: reqwest::Client,
}

impl ReqwestModelClient {
    /// Builds a redirect-following client with a 30 s timeout, checking
    /// `SSL_CERT_FILE` / `SSL_CERT_DIR` first.
    pub fn build() -> Result<Self, LocalSpeechError> {
        if let Some(why) = ca_problem() {
            return Err(LocalSpeechError::new(why));
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::default())
            .timeout(HTTP_TIMEOUT)
            .build()
            .map_err(map_client_build_error)?;
        Ok(Self { client })
    }
}

fn map_client_build_error(err: reqwest::Error) -> LocalSpeechError {
    let detail = err.to_string();
    let lower = detail.to_ascii_lowercase();
    if lower.contains("cert")
        || lower.contains("tls")
        || lower.contains("ssl")
        || lower.contains("ca ")
    {
        LocalSpeechError::with_detail(
            "Cannot load the CA certificates for the download (ReqwestTlsError). Check SSL_CERT_FILE and SSL_CERT_DIR, then try again.",
            detail,
        )
    } else {
        LocalSpeechError::with_detail(
            "Cannot start the download (ClientBuildError). Check your proxy settings, then try again.",
            detail,
        )
    }
}

impl AsyncHttpClient for ReqwestModelClient {
    fn get_stream<'a>(&'a mut self, url: &'a str) -> AsyncFetchFuture<'a> {
        Box::pin(async move {
            let resp = self
                .client
                .get(url)
                .send()
                .await
                .map_err(|err| HttpTransportError::new("RequestError", err.to_string()))?;
            let status = resp.status();
            if status == reqwest::StatusCode::NOT_FOUND {
                return Ok(AsyncFetchOutcome::NotFound);
            }
            if !status.is_success() {
                return Err(HttpTransportError::new(
                    "HTTPStatusError",
                    format!("HTTP {status} for {url}"),
                ));
            }
            let stream = resp.bytes_stream().map(|item| match item {
                Ok(bytes) => Ok(bytes.to_vec()),
                Err(err) => Err(HttpTransportError::new("StreamError", err.to_string())),
            });
            Ok(AsyncFetchOutcome::Ok(Box::pin(stream)))
        })
    }
}

/// RAII guard for a `.part` staging file: deletes it on drop unless disarmed
/// after a successful atomic rename.
struct PartFileGuard {
    path: PathBuf,
    armed: bool,
}

impl PartFileGuard {
    fn create(folder: &Path, target_name: &str) -> Result<(Self, File), LocalSpeechError> {
        for _ in 0..64 {
            let seq = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0);
            let part_name = format!("{target_name}.{}.{nanos}.{seq}.part", std::process::id());
            let path = folder.join(part_name);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok((Self { path, armed: true }, file));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(save_io_error(err)),
            }
        }
        Err(LocalSpeechError::new(
            "Cannot save the speech model: failed to create unique temporary file",
        ))
    }

    fn commit(mut self, file: File, target: &Path) -> Result<(), LocalSpeechError> {
        drop(file);
        fs::rename(&self.path, target).map_err(save_io_error)?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn save_io_error(err: io::Error) -> LocalSpeechError {
    LocalSpeechError::new(format!("Cannot save the speech model: {err}"))
}

fn report_progress(progress: &mut impl FnMut(f64), done: u64, got: u64, total: u64) {
    let frac = if total == 0 {
        1.0
    } else {
        ((done.saturating_add(got)) as f64 / total as f64).min(1.0)
    };
    progress(frac);
}

fn sha256_matches_hex(digest: &[u8], expected_hex: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let expected = expected_hex.as_bytes();
    if expected.len() != digest.len() * 2 {
        return false;
    }
    for (i, &byte) in digest.iter().enumerate() {
        if expected[i * 2] != HEX[(byte >> 4) as usize]
            || expected[i * 2 + 1] != HEX[(byte & 0x0f) as usize]
        {
            return false;
        }
    }
    true
}

fn save_sync_reader(
    mut reader: impl Read,
    folder: &Path,
    target: &Path,
    file_spec: &LocalModelFile,
    done: u64,
    total: u64,
    progress: &mut impl FnMut(f64),
) -> Result<bool, LocalSpeechError> {
    let (guard, mut out) = PartFileGuard::create(folder, file_spec.saved_name)?;
    let mut hasher = Sha256::new();
    let mut got: u64 = 0;
    let mut buf = vec![0u8; CHUNK];

    loop {
        let read = reader.read(&mut buf).map_err(save_io_error)?;
        if read == 0 {
            break;
        }
        got = got.saturating_add(read as u64);
        if got > file_spec.size {
            return Ok(false);
        }
        out.write_all(&buf[..read]).map_err(save_io_error)?;
        hasher.update(&buf[..read]);
        report_progress(progress, done, got, total);
    }

    if got != file_spec.size {
        return Ok(false);
    }
    if !sha256_matches_hex(&hasher.finalize(), file_spec.sha256) {
        return Ok(false);
    }
    guard.commit(out, target)?;
    Ok(true)
}

async fn save_async_stream(
    mut stream: AsyncByteStream,
    folder: &Path,
    target: &Path,
    file_spec: &LocalModelFile,
    done: u64,
    total: u64,
    progress: &mut impl FnMut(f64),
) -> Result<bool, LocalSpeechError> {
    let (guard, mut out) = PartFileGuard::create(folder, file_spec.saved_name)?;
    let mut hasher = Sha256::new();
    let mut got: u64 = 0;

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(HttpTransportError::into_download_error)?;
        got = got.saturating_add(chunk.len() as u64);
        if got > file_spec.size {
            return Ok(false);
        }
        out.write_all(&chunk).map_err(save_io_error)?;
        hasher.update(&chunk);
        report_progress(progress, done, got, total);
    }

    if got != file_spec.size {
        return Ok(false);
    }
    if !sha256_matches_hex(&hasher.finalize(), file_spec.sha256) {
        return Ok(false);
    }
    guard.commit(out, target)?;
    Ok(true)
}

fn ensure_model_folder(root: &Path, model: &LocalModel) -> Result<PathBuf, LocalSpeechError> {
    let folder = model_dir_in(root, model);
    fs::create_dir_all(&folder).map_err(|err| {
        LocalSpeechError::new(format!("Cannot create the speech model folder: {err}"))
    })?;
    Ok(folder)
}

fn try_local_sources(
    folder: &Path,
    target: &Path,
    model: &LocalModel,
    file_spec: &LocalModelFile,
    copies: &[PathBuf],
    progress_span: (u64, u64),
    progress: &mut impl FnMut(f64),
) -> Result<bool, LocalSpeechError> {
    let (done, total) = progress_span;
    let candidates = std::iter::once(std::borrow::Cow::Borrowed(target)).chain(
        copies
            .iter()
            .map(|d| std::borrow::Cow::Owned(d.join(model.folder).join(file_spec.remote_path))),
    );
    for path in candidates {
        let Ok(meta) = fs::metadata(path.as_ref()) else {
            continue;
        };
        if !meta.is_file() || meta.len() != file_spec.size {
            continue;
        }
        let Ok(file) = File::open(path.as_ref()) else {
            continue;
        };
        if save_sync_reader(file, folder, target, file_spec, done, total, progress)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn missing_file_error(
    spec: &str,
    name: &str,
    gone: usize,
    revisions_count: usize,
) -> LocalSpeechError {
    if gone == revisions_count {
        LocalSpeechError::new(format!(
            "The file {name} of {spec} is no longer where this version of SkyStrike downloads it from (the model's publisher moved it). Update SkyStrike, or pick another speech model."
        ))
    } else {
        LocalSpeechError::new(format!(
            "The downloaded file {name} is not the expected one. Try again."
        ))
    }
}

/// Installs `model` into `root` using only verified local copies (never builds
/// an HTTP client or touches the network).
///
/// Fails with [`LocalSpeechError`] if any file cannot be satisfied locally.
pub fn install_local_only(
    root: &Path,
    model: &LocalModel,
    copies: Option<&[PathBuf]>,
    mut progress: impl FnMut(f64),
) -> Result<PathBuf, LocalSpeechError> {
    let owned_default;
    let copy_dirs: &[PathBuf] = match copies {
        Some(c) => c,
        None => {
            owned_default = other_copies();
            &owned_default
        }
    };
    let folder = ensure_model_folder(root, model)?;
    let total = model.total_bytes();
    let mut done: u64 = 0;

    for file_spec in model.files {
        let target = folder.join(file_spec.saved_name);
        let ok = try_local_sources(
            &folder,
            &target,
            model,
            file_spec,
            copy_dirs,
            (done, total),
            &mut progress,
        )?;
        if !ok {
            return Err(LocalSpeechError::new(format!(
                "The file {} of {} is not available locally.",
                file_spec.saved_name, model.spec
            )));
        }
        done = done.saturating_add(file_spec.size);
    }
    Ok(folder)
}

/// Installs `model` into `root` synchronously, trying verified local copies
/// first and calling `client_factory` lazily only if a file must be fetched.
///
/// Matches Freefall's `install(..., copies=..., http=...)` semantics, including
/// revision fallback on HTTP 404 or mismatched bytes and atomic `.part` swap.
pub fn install_sync_with_client<C: SyncHttpClient>(
    root: &Path,
    model: &LocalModel,
    copies: Option<&[PathBuf]>,
    mut client: Option<&mut C>,
    mut client_factory: impl FnMut() -> Result<C, LocalSpeechError>,
    mut progress: impl FnMut(f64),
) -> Result<PathBuf, LocalSpeechError> {
    let owned_default;
    let copy_dirs: &[PathBuf] = match copies {
        Some(c) => c,
        None => {
            owned_default = other_copies();
            &owned_default
        }
    };
    let folder = ensure_model_folder(root, model)?;
    let total = model.total_bytes();
    let mut done: u64 = 0;
    let mut owned_client: Option<C> = None;

    for file_spec in model.files {
        let target = folder.join(file_spec.saved_name);
        let mut ok = try_local_sources(
            &folder,
            &target,
            model,
            file_spec,
            copy_dirs,
            (done, total),
            &mut progress,
        )?;
        let mut gone = 0usize;
        let revisions_count = 1 + model.older.len();

        if !ok {
            let active: &mut C = match client.as_deref_mut() {
                Some(external) => external,
                None => {
                    if owned_client.is_none() {
                        owned_client = Some(client_factory()?);
                    }
                    owned_client.as_mut().expect("owned client initialized")
                }
            };
            for revision in model.revisions() {
                let url = model.download_url(revision, file_spec.remote_path);
                match active
                    .get_stream(&url)
                    .map_err(HttpTransportError::into_download_error)?
                {
                    SyncFetchOutcome::NotFound => {
                        gone += 1;
                        continue;
                    }
                    SyncFetchOutcome::Ok(reader) => {
                        if save_sync_reader(
                            reader,
                            &folder,
                            &target,
                            file_spec,
                            done,
                            total,
                            &mut progress,
                        )? {
                            ok = true;
                            break;
                        }
                    }
                }
            }
        }

        if !ok {
            return Err(missing_file_error(
                model.spec,
                file_spec.saved_name,
                gone,
                revisions_count,
            ));
        }
        done = done.saturating_add(file_spec.size);
    }

    Ok(folder)
}

/// Installs `model` into `root` asynchronously, trying verified local copies
/// first and calling `client_factory` lazily only if a file must be fetched.
pub async fn install_async_with_client<C: AsyncHttpClient>(
    root: &Path,
    model: &LocalModel,
    copies: Option<&[PathBuf]>,
    mut client: Option<&mut C>,
    mut client_factory: impl FnMut() -> Result<C, LocalSpeechError>,
    mut progress: impl FnMut(f64),
) -> Result<PathBuf, LocalSpeechError> {
    let owned_default;
    let copy_dirs: &[PathBuf] = match copies {
        Some(c) => c,
        None => {
            owned_default = other_copies();
            &owned_default
        }
    };
    let folder = ensure_model_folder(root, model)?;
    let total = model.total_bytes();
    let mut done: u64 = 0;
    let mut owned_client: Option<C> = None;

    for file_spec in model.files {
        let target = folder.join(file_spec.saved_name);
        let mut ok = try_local_sources(
            &folder,
            &target,
            model,
            file_spec,
            copy_dirs,
            (done, total),
            &mut progress,
        )?;
        let mut gone = 0usize;
        let revisions_count = 1 + model.older.len();

        if !ok {
            let active: &mut C = match client.as_deref_mut() {
                Some(external) => external,
                None => {
                    if owned_client.is_none() {
                        owned_client = Some(client_factory()?);
                    }
                    owned_client.as_mut().expect("owned client initialized")
                }
            };
            for revision in model.revisions() {
                let url = model.download_url(revision, file_spec.remote_path);
                match active
                    .get_stream(&url)
                    .await
                    .map_err(HttpTransportError::into_download_error)?
                {
                    AsyncFetchOutcome::NotFound => {
                        gone += 1;
                        continue;
                    }
                    AsyncFetchOutcome::Ok(stream) => {
                        if save_async_stream(
                            stream,
                            &folder,
                            &target,
                            file_spec,
                            done,
                            total,
                            &mut progress,
                        )
                        .await?
                        {
                            ok = true;
                            break;
                        }
                    }
                }
            }
        }

        if !ok {
            return Err(missing_file_error(
                model.spec,
                file_spec.saved_name,
                gone,
                revisions_count,
            ));
        }
        done = done.saturating_add(file_spec.size);
    }

    Ok(folder)
}

/// Copies or downloads catalog model `spec` into [`models_root`].
///
/// A file appears under its final name only after its exact size and SHA-256
/// match, so an interrupted or corrupted download never looks installed.
pub async fn install(
    spec: &str,
    copies: Option<&[PathBuf]>,
    progress: impl FnMut(f64),
) -> Result<PathBuf, LocalSpeechError> {
    let model = find_model(spec)
        .ok_or_else(|| LocalSpeechError::new(format!("Unknown local speech model: {spec}")))?;
    let root = models_root();
    install_async_with_client::<ReqwestModelClient>(
        &root,
        model,
        copies,
        None,
        ReqwestModelClient::build,
        progress,
    )
    .await
}

/// Removes `model`'s directory under `root`, ignoring a missing folder.
pub fn remove_in(root: &Path, model: &LocalModel) -> Result<(), LocalSpeechError> {
    let folder = model_dir_in(root, model);
    match fs::remove_dir_all(&folder) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound && !folder.exists() => Ok(()),
        Err(err) => Err(LocalSpeechError::new(format!(
            "Cannot remove the speech model: {err}"
        ))),
    }
}

/// Removes catalog model `spec` from [`models_root`].
pub fn remove(spec: &str) -> Result<(), LocalSpeechError> {
    let model = find_model(spec)
        .ok_or_else(|| LocalSpeechError::new(format!("Unknown local speech model: {spec}")))?;
    remove_in(&models_root(), model)
}

/// Normalizes a locale tag (e.g. `"it_IT.UTF-8"`, `"fr-FR@euro"`) to its
/// lowercase primary language subtag (`"it"`, `"fr"`).
pub fn normalize_language_tag(tag: &str) -> String {
    tag.split(['.', '@', '_', '-'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// Picks the first candidate language supported by the model, else `supported[0]`.
///
/// Returns `None` only when `supported` is empty.
pub fn language_from<'a>(supported: &'a [&'a str], candidates: &[&str]) -> Option<&'a str> {
    if supported.is_empty() {
        return None;
    }
    for tag in candidates {
        let primary = tag.split(['.', '@', '_', '-']).next().unwrap_or("");
        if let Some(&matched) = supported.iter().find(|&&lang| {
            lang.len() == primary.len()
                && primary
                    .bytes()
                    .map(|b| b.to_ascii_lowercase())
                    .eq(lang.bytes())
        }) {
            return Some(matched);
        }
    }
    Some(supported[0])
}

/// Picks the user's first preferred language that `supported` includes, else
/// `supported[0]`.
///
/// Checks `FREEFALL_SPEECH_LANGUAGE`, then the first non-empty of `LC_ALL`,
/// `LC_MESSAGES`, and `LANG`.
pub fn language<'a>(supported: &'a [&'a str]) -> Option<&'a str> {
    let explicit = env::var("FREEFALL_SPEECH_LANGUAGE").unwrap_or_default();
    let posix = env::var("LC_ALL")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| env::var("LC_MESSAGES").ok().filter(|s| !s.is_empty()))
        .or_else(|| env::var("LANG").ok().filter(|s| !s.is_empty()))
        .unwrap_or_default();
    language_from(supported, &[explicit.as_str(), posix.as_str()])
}

/// Returns the recommended ONNX Runtime intra-op thread count (`min(THREADS, cpus)`).
pub fn recommended_threads() -> usize {
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    THREADS.min(cpus.max(1))
}

/// Converts little-endian PCM16 bytes to normalized `f32` samples in `[-1.0, 1.0]`
/// and linearly resamples to [`RATE`] (16 kHz) when `rate != RATE`.
///
/// Trailing odd bytes are dropped, matching Freefall's `pcm[: len(pcm) // 2 * 2]`
/// and `np.interp` semantics.
pub fn pcm16_to_f32_resampled(pcm: &[u8], rate: u32) -> Vec<f32> {
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }
    let chunks = pcm[..sample_count * 2].as_chunks::<2>().0;
    if rate == RATE || rate == 0 {
        return chunks
            .iter()
            .map(|pair| i16::from_le_bytes(*pair) as f32 / 32_768.0)
            .collect();
    }
    let rate_f = rate as f64;
    let out_len = (sample_count as f64 * RATE as f64 / rate_f) as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let last = sample_count - 1;
    let last_f = last as f64;
    let sample_at =
        |idx: usize| -> f64 { (i16::from_le_bytes(chunks[idx]) as f32 / 32_768.0) as f64 };
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * rate_f / RATE as f64;
        let sample = if pos <= 0.0 {
            sample_at(0) as f32
        } else if pos >= last_f {
            sample_at(last) as f32
        } else {
            let lo = pos.floor() as usize;
            let frac = pos - lo as f64;
            (sample_at(lo) * (1.0 - frac) + sample_at(lo + 1) * frac) as f32
        };
        out.push(sample);
    }
    out
}

/// Returns `true` when `samples` is shorter than 100 ms at [`RATE`].
pub fn is_too_short(samples: &[f32]) -> bool {
    samples.len() < MIN_UTTERANCE_SAMPLES
}

/// Inference backend for a loaded local speech model.
pub trait LocalAsrBackend: Send {
    /// Recognizes normalized 16 kHz mono `f32` audio samples.
    ///
    /// `language` is `Some(code)` only for models with an explicit language list.
    fn recognize(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> Result<String, LocalSpeechError>;
}

/// Factory that loads a [`LocalAsrBackend`] from an installed model directory.
pub trait ModelLoader: Send + Sync {
    fn load(
        &self,
        model: &'static LocalModel,
        dir: &Path,
        intra_op_threads: usize,
    ) -> Result<Box<dyn LocalAsrBackend>, LocalSpeechError>;
}

/// Loaded local speech model wrapping a backend and its default language.
pub struct Model {
    pub spec: String,
    pub model: &'static LocalModel,
    pub default_language: Option<String>,
    pub intra_op_threads: usize,
    backend: Box<dyn LocalAsrBackend>,
}

impl Model {
    /// Creates a [`Model`] for `spec`, resolving its default language and thread cap.
    pub fn load(
        spec: &str,
        dir: &Path,
        loader: &dyn ModelLoader,
    ) -> Result<Self, LocalSpeechError> {
        let model = find_model(spec)
            .ok_or_else(|| LocalSpeechError::new(format!("Unknown local speech model: {spec}")))?;
        let intra_op_threads = recommended_threads();
        let default_language = language(model.languages).map(str::to_owned);
        let backend = loader.load(model, dir, intra_op_threads)?;
        Ok(Self {
            spec: spec.to_owned(),
            model,
            default_language,
            intra_op_threads,
            backend,
        })
    }

    /// Resolves the language passed for one utterance without mutating the shared model.
    pub fn effective_language<'a>(&'a self, language_hint: &'a str) -> Option<&'a str> {
        if self.model.languages.contains(&language_hint) {
            Some(language_hint)
        } else {
            self.default_language.as_deref()
        }
    }

    /// Converts/resamples `pcm`, drops utterances shorter than 100 ms, and
    /// returns trimmed recognized text.
    pub fn transcribe(
        &mut self,
        pcm: &[u8],
        rate: u32,
        language_hint: &str,
    ) -> Result<String, LocalSpeechError> {
        let wave = pcm16_to_f32_resampled(pcm, rate);
        if is_too_short(&wave) {
            return Ok(String::new());
        }
        let lang = if self.model.languages.contains(&language_hint) {
            Some(language_hint)
        } else {
            self.default_language.as_deref()
        };
        let text = self.backend.recognize(&wave, RATE, lang)?;
        let trimmed = text.trim();
        if trimmed.len() == text.len() {
            Ok(text)
        } else {
            Ok(trimmed.to_owned())
        }
    }
}

/// Thread-safe single-slot local model cache (`one load, and one utterance at a time`).
///
/// Mirrors Freefall's module-level `_model` and `_lock`, freeing the previous
/// model before loading a different spec.
pub struct LocalSpeechRuntime<L: ModelLoader> {
    loader: Arc<L>,
    slot: Arc<Mutex<Option<Model>>>,
}

impl<L: ModelLoader> Clone for LocalSpeechRuntime<L> {
    fn clone(&self) -> Self {
        Self {
            loader: Arc::clone(&self.loader),
            slot: Arc::clone(&self.slot),
        }
    }
}

impl<L: ModelLoader + 'static> LocalSpeechRuntime<L> {
    pub fn new(loader: L) -> Self {
        Self {
            loader: Arc::new(loader),
            slot: Arc::new(Mutex::new(None)),
        }
    }

    /// Ensures `spec` is loaded (using explicit readiness checks and `root`),
    /// then transcribes `pcm` if `Some`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with(
        &self,
        spec: &str,
        pcm: Option<&[u8]>,
        rate: u32,
        language_hint: &str,
        supported: bool,
        runtime_ok: bool,
        root: &Path,
    ) -> Result<String, LocalSpeechError> {
        let mut guard = self
            .slot
            .lock()
            .map_err(|_| LocalSpeechError::new("Local speech model lock poisoned"))?;
        let needs_load = guard.as_ref().is_none_or(|m| m.spec != spec);
        if needs_load {
            if let Some(why) = problem_with(spec, supported, runtime_ok, root) {
                return Err(LocalSpeechError::new(why));
            }
            let model = find_model(spec).ok_or_else(|| {
                LocalSpeechError::new(format!("Unknown local speech model: {spec}"))
            })?;
            // Free the previously loaded model before allocating the next one.
            *guard = None;
            let loaded = Model::load(spec, &model_dir_in(root, model), self.loader.as_ref())?;
            *guard = Some(loaded);
        }
        match pcm {
            Some(bytes) => {
                guard
                    .as_mut()
                    .expect("model loaded")
                    .transcribe(bytes, rate, language_hint)
            }
            None => Ok(String::new()),
        }
    }

    /// Ensures `spec` is loaded using host environment checks, then transcribes `pcm` if `Some`.
    pub fn run(
        &self,
        spec: &str,
        pcm: Option<&[u8]>,
        rate: u32,
        language_hint: &str,
    ) -> Result<String, LocalSpeechError> {
        self.run_with(
            spec,
            pcm,
            rate,
            language_hint,
            runtime_supported(),
            runtime_available(),
            &models_root(),
        )
    }

    /// Loads `spec` in a background thread named `"speech-model"` when ready.
    pub fn preload(&self, spec: &str) {
        if problem(spec).is_none() {
            let runtime = self.clone();
            let spec_owned = spec.to_owned();
            let _ = thread::Builder::new()
                .name("speech-model".to_owned())
                .spawn(move || {
                    let _ = runtime.run(&spec_owned, None, RATE, "");
                });
        }
    }
}

/// Async transcription handle wrapping a [`LocalSpeechRuntime`].
///
/// Mirrors Freefall's `LocalTranscription`, recording wall-clock inference
/// latency in `last_ms`.
pub struct LocalTranscription<L: ModelLoader + 'static> {
    pub name: String,
    pub language_hint: String,
    pub last_ms: f64,
    runtime: LocalSpeechRuntime<L>,
}

impl<L: ModelLoader + 'static> LocalTranscription<L> {
    pub fn new(
        spec: impl Into<String>,
        language_hint: impl Into<String>,
        runtime: LocalSpeechRuntime<L>,
    ) -> Self {
        Self {
            name: spec.into(),
            language_hint: language_hint.into(),
            last_ms: 0.0,
            runtime,
        }
    }

    /// Loads the model on a blocking worker thread so the first request does not wait.
    pub async fn warm(&self) -> Result<(), LocalSpeechError> {
        let runtime = self.runtime.clone();
        let name = self.name.clone();
        tokio::task::spawn_blocking(move || runtime.run(&name, None, RATE, ""))
            .await
            .map_err(|err| LocalSpeechError::new(format!("Speech model worker failed: {err}")))??;
        Ok(())
    }

    /// Transcribes `pcm` at `rate` Hz on a blocking worker thread and updates `last_ms`.
    pub async fn transcribe(&mut self, pcm: &[u8], rate: u32) -> Result<String, LocalSpeechError> {
        let runtime = self.runtime.clone();
        let name = self.name.clone();
        let hint = self.language_hint.clone();
        let bytes = pcm.to_vec();
        let t0 = Instant::now();
        let text =
            tokio::task::spawn_blocking(move || runtime.run(&name, Some(&bytes), rate, &hint))
                .await
                .map_err(|err| {
                    LocalSpeechError::new(format!("Speech model worker failed: {err}"))
                })??;
        self.last_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::io::Cursor;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "skystrike_ff_local_speech_{label}_{}_{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn sha256_hex(data: &[u8]) -> String {
        format!("{:x}", Sha256::digest(data))
    }

    fn leak_str(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    fn synthetic_model(
        older: &'static [&'static str],
    ) -> (&'static LocalModel, HashMap<String, Vec<u8>>) {
        let a_data = vec![b'a'; 5_000];
        let b_data = vec![b'b'; 10];
        let a_sha = leak_str(sha256_hex(&a_data));
        let b_sha = leak_str(sha256_hex(&b_data));
        let files: &'static [LocalModelFile] = Box::leak(Box::new([
            LocalModelFile {
                saved_name: "a.onnx",
                remote_path: "onnx/a.onnx",
                size: a_data.len() as u64,
                sha256: a_sha,
            },
            LocalModelFile {
                saved_name: "vocab.txt",
                remote_path: "vocab.txt",
                size: b_data.len() as u64,
                sha256: b_sha,
            },
        ]));
        let model: &'static LocalModel = Box::leak(Box::new(LocalModel {
            spec: "whisper:small",
            folder: "tiny",
            repo: "org/tiny",
            revision: "abc123",
            files,
            kind: "whisper",
            variant: "int8",
            languages: &[],
            older,
        }));
        let mut data = HashMap::new();
        data.insert("a.onnx".to_owned(), a_data);
        data.insert("vocab.txt".to_owned(), b_data);
        (model, data)
    }

    struct MapHttpClient {
        by_rev: HashMap<String, HashMap<String, Vec<u8>>>,
        default_data: Option<HashMap<String, Vec<u8>>>,
        seen_urls: Vec<String>,
        seen_revs: Vec<String>,
        force_error: Option<HttpTransportError>,
    }

    impl MapHttpClient {
        fn flat(data: HashMap<String, Vec<u8>>) -> Self {
            Self {
                by_rev: HashMap::new(),
                default_data: Some(data),
                seen_urls: Vec::new(),
                seen_revs: Vec::new(),
                force_error: None,
            }
        }

        fn by_revision(by_rev: HashMap<String, HashMap<String, Vec<u8>>>) -> Self {
            Self {
                by_rev,
                default_data: None,
                seen_urls: Vec::new(),
                seen_revs: Vec::new(),
                force_error: None,
            }
        }

        fn failing(kind: &str, detail: &str) -> Self {
            Self {
                by_rev: HashMap::new(),
                default_data: None,
                seen_urls: Vec::new(),
                seen_revs: Vec::new(),
                force_error: Some(HttpTransportError::new(kind, detail)),
            }
        }
    }

    impl SyncHttpClient for MapHttpClient {
        fn get_stream<'a>(
            &'a mut self,
            url: &str,
        ) -> Result<SyncFetchOutcome<'a>, HttpTransportError> {
            self.seen_urls.push(url.to_owned());
            if let Some(err) = self.force_error.clone() {
                return Err(err);
            }
            let (_, after_resolve) = url.split_once("/resolve/").expect("resolve url");
            let (rev, path) = after_resolve.split_once('/').expect("rev and path");
            self.seen_revs.push(rev.to_owned());
            let key = path.rsplit('/').next().unwrap_or(path);
            let table = if let Some(ref flat) = self.default_data {
                Some(flat)
            } else {
                self.by_rev.get(rev)
            };
            match table.and_then(|t| t.get(key)) {
                Some(bytes) => Ok(SyncFetchOutcome::Ok(Box::new(Cursor::new(bytes.clone())))),
                None => Ok(SyncFetchOutcome::NotFound),
            }
        }
    }

    fn no_client() -> Result<MapHttpClient, LocalSpeechError> {
        panic!("an HTTP client was built for a local install");
    }

    #[test]
    fn catalog_is_pinned_unique_and_excludes_removed_revisions() {
        let gone: HashSet<&str> = [
            "36f28a2de19134f6ff12d6fe9da639041b92ae7f",
            "a9b578f6113a23995e1e75224ead44db1582e74b",
        ]
        .into_iter()
        .collect();
        let mut folders = HashSet::new();
        for model in MODELS {
            assert!(is_local(model.spec));
            assert!(folders.insert(model.folder));
            for rev in model.revisions() {
                assert_eq!(rev.len(), 40, "revision length for {}", model.spec);
                assert!(!gone.contains(rev), "removed revision in {}", model.spec);
            }
            assert!(!model.files.is_empty());
            for file in model.files {
                assert!(file.size > 0);
                assert_eq!(file.sha256.len(), 64);
                assert!(file.sha256.chars().all(|c| c.is_ascii_hexdigit()));
                assert_eq!(file.sha256, file.sha256.to_ascii_lowercase());
            }
        }
        assert_eq!(folders.len(), MODELS.len());
        assert!(is_local(DEFAULT));
        assert!(!is_local("openai:whisper-1"));
        assert!(voice_stays_local("parakeet:v3"));
        assert!(voice_stays_local("whisper-local:base"));
        assert!(voice_stays_local(" Whisper-Local : tiny "));
        assert!(!voice_stays_local("deepgram:nova-3"));
    }

    #[test]
    fn install_downloads_pinned_revision_reports_progress_and_removes() {
        let tmp = TempDir::new("install_pinned");
        let (model, data) = synthetic_model(&[]);
        assert!(!installed_in(&tmp.path, model));

        let mut client = MapHttpClient::flat(data.clone());
        let mut steps = Vec::new();
        let folder = install_sync_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut client),
            no_client,
            |p| steps.push(p),
        )
        .expect("install succeeds");

        assert!(installed_in(&tmp.path, model));
        assert_eq!(fs::read(folder.join("a.onnx")).unwrap(), data["a.onnx"]);
        assert_eq!(
            fs::read(folder.join("vocab.txt")).unwrap(),
            data["vocab.txt"]
        );
        assert!(
            client
                .seen_urls
                .iter()
                .all(|u| u.starts_with("https://huggingface.co/org/tiny/resolve/abc123/"))
        );
        assert!(steps.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(steps.last().copied(), Some(1.0));

        remove_in(&tmp.path, model).expect("remove succeeds");
        assert!(!installed_in(&tmp.path, model));
        // Removing an already-absent folder is a no-op.
        remove_in(&tmp.path, model).expect("second remove succeeds");
    }

    #[test]
    fn wrong_missing_or_failed_download_never_looks_installed() {
        let tmp = TempDir::new("bad_dl");
        let (model, mut data) = synthetic_model(&[]);

        // Corrupted bytes (right size, wrong hash).
        data.insert("a.onnx".to_owned(), vec![b'x'; 5_000]);
        let mut bad_bytes = MapHttpClient::flat(data.clone());
        let err = install_sync_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut bad_bytes),
            no_client,
            |_| {},
        )
        .unwrap_err();
        assert!(err.message.contains("not the expected"), "{err}");

        // 404 on every revision.
        let mut only_a = HashMap::new();
        only_a.insert("a.onnx".to_owned(), vec![b'a'; 5_000]);
        let mut missing = MapHttpClient::flat(only_a);
        let err = install_sync_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut missing),
            no_client,
            |_| {},
        )
        .unwrap_err();
        assert!(err.message.contains("no longer"), "{err}");
        assert!(err.message.contains("another speech model"), "{err}");
        assert!(!err.message.contains("connection"), "{err}");

        // Transient HTTP 503.
        let mut down = MapHttpClient::failing("HTTPStatusError", "HTTP 503");
        let err = install_sync_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut down),
            no_client,
            |_| {},
        )
        .unwrap_err();
        assert!(err.message.contains("Download failed"), "{err}");
        assert!(err.message.contains("Check your connection"), "{err}");

        assert!(!installed_in(&tmp.path, model));
        let parts: Vec<_> = fs::read_dir(model_dir_in(&tmp.path, model))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == "part"))
            .collect();
        assert!(parts.is_empty(), "leftover .part files: {parts:?}");
    }

    #[test]
    fn revision_fallback_tries_older_revisions_in_order() {
        let tmp = TempDir::new("fallback");
        let (model, data) = synthetic_model(&["old1", "old2"]);
        let mut old1 = HashMap::new();
        old1.insert("vocab.txt".to_owned(), data["vocab.txt"].clone());
        old1.insert("a.onnx".to_owned(), vec![b'x'; 5_000]); // wrong hash
        let mut served = HashMap::new();
        served.insert("old1".to_owned(), old1);
        served.insert("old2".to_owned(), data.clone());

        let mut client = MapHttpClient::by_revision(served);
        install_sync_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut client),
            no_client,
            |_| {},
        )
        .expect("fallback succeeds");

        assert!(installed_in(&tmp.path, model));
        assert_eq!(
            fs::read(model_dir_in(&tmp.path, model).join("a.onnx")).unwrap(),
            data["a.onnx"]
        );
        assert_eq!(
            client.seen_revs,
            vec!["abc123", "old1", "old2", "abc123", "old1"]
        );
    }

    #[test]
    fn local_copies_are_reused_and_never_build_http_client() {
        let tmp = TempDir::new("local_copy");
        let other = TempDir::new("other_copy");
        let (model, data) = synthetic_model(&[]);

        fs::create_dir_all(other.path.join("tiny/onnx")).unwrap();
        fs::write(other.path.join("tiny/onnx/a.onnx"), &data["a.onnx"]).unwrap();
        // Right size, wrong bytes for vocab.txt -> must fall back to network.
        fs::write(other.path.join("tiny/vocab.txt"), vec![b'z'; 10]).unwrap();

        let mut client = MapHttpClient::flat(data.clone());
        install_sync_with_client(
            &tmp.path,
            model,
            Some(std::slice::from_ref(&other.path)),
            Some(&mut client),
            no_client,
            |_| {},
        )
        .expect("mixed copy + download succeeds");
        assert_eq!(client.seen_urls.len(), 1);
        assert!(client.seen_urls[0].ends_with("/vocab.txt"));

        // Now both files exist locally -> install_local_only builds no client.
        install_local_only(&tmp.path, model, Some(&[]), |_| {})
            .expect("second install reads only local files");
        assert!(installed_in(&tmp.path, model));

        // Full copy in other dir succeeds via lazy client_factory never being called.
        let tmp2 = TempDir::new("local_copy_full");
        fs::write(other.path.join("tiny/vocab.txt"), &data["vocab.txt"]).unwrap();
        install_sync_with_client::<MapHttpClient>(
            &tmp2.path,
            model,
            Some(std::slice::from_ref(&other.path)),
            None,
            no_client,
            |_| {},
        )
        .expect("local copy never constructs client");
        assert!(installed_in(&tmp2.path, model));
    }

    #[test]
    fn ca_problem_names_missing_var_and_path_without_newlines() {
        let tmp = TempDir::new("ca");
        let missing = tmp.path.join("missing.pem");
        let missing_s = missing.to_string_lossy();

        let file_err = ca_problem_from(Some(&missing_s), None).unwrap();
        assert!(file_err.contains("SSL_CERT_FILE"));
        assert!(file_err.contains(missing_s.as_ref()));
        assert!(!file_err.contains('\n'));

        let dir_err = ca_problem_from(None, Some(&missing_s)).unwrap();
        assert!(dir_err.contains("SSL_CERT_DIR"));
        assert!(dir_err.contains(missing_s.as_ref()));
        assert!(!dir_err.contains('\n'));

        // Valid SSL_CERT_FILE short-circuits SSL_CERT_DIR even if SSL_CERT_DIR is missing.
        let valid_file = tmp.path.join("ca.pem");
        fs::write(&valid_file, b"cert").unwrap();
        assert_eq!(ca_problem_from(valid_file.to_str(), Some(&missing_s)), None);
        assert_eq!(ca_problem_from(None, tmp.path.to_str()), None);
        assert_eq!(ca_problem_from(None, None), None);
    }

    #[test]
    fn language_selection_and_locale_normalization() {
        assert_eq!(
            language_from(&["en", "de", "es", "fr"], &["fr-FR"]),
            Some("fr")
        );
        assert_eq!(
            language_from(&["en", "fr", "it"], &["", "it_IT.UTF-8"]),
            Some("it")
        );
        assert_eq!(
            language_from(&["en", "fr", "it"], &["", "fr.UTF-8"]),
            Some("fr")
        );
        assert_eq!(
            language_from(&["en", "fr", "it"], &["ja_JP@euro"]),
            Some("en")
        );
        assert_eq!(language_from(&[], &["en-US"]), None);
        assert_eq!(normalize_language_tag("zh_CN.UTF-8@hans"), "zh");
    }

    #[test]
    fn pcm16_conversion_resampling_and_short_utterance_guard() {
        // Odd trailing byte is ignored.
        let mut pcm = Vec::new();
        for s in [0i16, 16_384, -16_384] {
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        pcm.push(0xFF);
        let f = pcm16_to_f32_resampled(&pcm, RATE);
        assert_eq!(f.len(), 3);
        assert!((f[0] - 0.0).abs() < 1e-6);
        assert!((f[1] - 0.5).abs() < 1e-6);
        assert!((f[2] + 0.5).abs() < 1e-6);

        // Resampling 8 kHz -> 16 kHz doubles length with linear interpolation.
        let resampled = pcm16_to_f32_resampled(&pcm, 8_000);
        assert_eq!(resampled.len(), 6);
        assert!((resampled[1] - 0.25).abs() < 1e-5);
        assert!(is_too_short(&resampled));
    }

    struct StubBackend {
        last_lang: Arc<Mutex<Option<String>>>,
        response: String,
    }

    impl LocalAsrBackend for StubBackend {
        fn recognize(
            &mut self,
            samples: &[f32],
            sample_rate: u32,
            language: Option<&str>,
        ) -> Result<String, LocalSpeechError> {
            assert_eq!(sample_rate, RATE);
            assert!(samples.len() >= MIN_UTTERANCE_SAMPLES);
            *self.last_lang.lock().unwrap() = language.map(str::to_owned);
            Ok(self.response.clone())
        }
    }

    struct StubLoader {
        last_lang: Arc<Mutex<Option<String>>>,
        loads: Arc<AtomicU64>,
    }

    impl ModelLoader for StubLoader {
        fn load(
            &self,
            model: &'static LocalModel,
            _dir: &Path,
            intra_op_threads: usize,
        ) -> Result<Box<dyn LocalAsrBackend>, LocalSpeechError> {
            assert!((1..=THREADS).contains(&intra_op_threads));
            self.loads.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(StubBackend {
                last_lang: Arc::clone(&self.last_lang),
                response: format!("  {} ok  ", model.spec),
            }))
        }
    }

    #[test]
    fn runtime_checks_missing_runtime_and_overrides_language_per_utterance() {
        let tmp = TempDir::new("runtime");
        let last_lang = Arc::new(Mutex::new(None));
        let loads = Arc::new(AtomicU64::new(0));
        let runtime = LocalSpeechRuntime::new(StubLoader {
            last_lang: Arc::clone(&last_lang),
            loads: Arc::clone(&loads),
        });

        // Missing runtime returns clear explanation without loading.
        let err = runtime
            .run_with(
                "canary:180m-flash",
                Some(&[]),
                RATE,
                "",
                true,
                false,
                &tmp.path,
            )
            .unwrap_err();
        assert!(err.message.contains("ONNX Runtime"), "{err}");
        assert_eq!(loads.load(Ordering::Relaxed), 0);

        // Create size-matching placeholder files so installed_in returns true.
        let canary = find_model("canary:180m-flash").unwrap();
        let dir = model_dir_in(&tmp.path, canary);
        fs::create_dir_all(&dir).unwrap();
        for file in canary.files {
            File::create(dir.join(file.saved_name))
                .unwrap()
                .set_len(file.size)
                .unwrap();
        }
        assert!(installed_in(&tmp.path, canary));

        // Audio >= 100 ms (2,000 samples).
        let pcm = vec![0u8; 4_000];
        let text = runtime
            .run_with(
                "canary:180m-flash",
                Some(&pcm),
                RATE,
                "fr",
                true,
                true,
                &tmp.path,
            )
            .expect("transcribe succeeds");
        assert_eq!(text, "canary:180m-flash ok");
        assert_eq!(last_lang.lock().unwrap().as_deref(), Some("fr"));
        assert_eq!(loads.load(Ordering::Relaxed), 1);

        // Unsupported hint falls back to model default without reloading.
        let _ = runtime
            .run_with(
                "canary:180m-flash",
                Some(&pcm),
                RATE,
                "jp",
                true,
                true,
                &tmp.path,
            )
            .expect("transcribe succeeds");
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert_ne!(last_lang.lock().unwrap().as_deref(), Some("jp"));

        // Too-short audio returns empty string without invoking backend.
        let short = runtime
            .run_with(
                "canary:180m-flash",
                Some(&[0u8; 100]),
                RATE,
                "de",
                true,
                true,
                &tmp.path,
            )
            .unwrap();
        assert!(short.is_empty());
    }

    #[tokio::test]
    async fn local_transcription_records_timing_and_install_async_works() {
        let tmp = TempDir::new("async_install");
        let (model, data) = synthetic_model(&[]);
        struct AsyncMapClient(HashMap<String, Vec<u8>>);
        impl AsyncHttpClient for AsyncMapClient {
            fn get_stream<'a>(&'a mut self, url: &'a str) -> AsyncFetchFuture<'a> {
                let key = url.rsplit('/').next().unwrap_or(url).to_owned();
                let payload = self.0.get(&key).cloned();
                Box::pin(async move {
                    match payload {
                        Some(bytes) => {
                            let s = futures_util::stream::once(async move {
                                Ok::<_, HttpTransportError>(bytes)
                            });
                            Ok(AsyncFetchOutcome::Ok(Box::pin(s)))
                        }
                        None => Ok(AsyncFetchOutcome::NotFound),
                    }
                })
            }
        }
        let mut client = AsyncMapClient(data);
        let folder = install_async_with_client(
            &tmp.path,
            model,
            Some(&[]),
            Some(&mut client),
            || panic!("must not build new client"),
            |_| {},
        )
        .await
        .expect("async install succeeds");
        assert!(installed_in(&tmp.path, model));
        assert!(folder.join("a.onnx").is_file());

        // Exercise LocalTranscription handle deterministically with an unknown spec.
        let runtime = LocalSpeechRuntime::new(StubLoader {
            last_lang: Arc::new(Mutex::new(None)),
            loads: Arc::new(AtomicU64::new(0)),
        });
        let mut tx = LocalTranscription::new("nonexistent:model", "", runtime);
        assert_eq!(tx.name, "nonexistent:model");
        assert_eq!(tx.last_ms, 0.0);
        // warm() and transcribe() propagate readiness errors without panicking or mutating last_ms.
        assert!(tx.warm().await.is_err());
        assert!(tx.transcribe(&[0u8; 4_000], RATE).await.is_err());
        assert_eq!(tx.last_ms, 0.0);
    }
}
