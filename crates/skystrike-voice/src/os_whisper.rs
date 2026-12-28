//! Clean-room pure-Rust port of OpenSky's packaged Whisper server manager (`opensky/app/whisper.js`).
//!
//! Manages the lifecycle of a local `whisper-server` child process bound strictly to loopback
//! (`127.0.0.1`) behind an unguessable 128-bit random request path:
//! - Lazy start on first use with concurrent `start()` deduplication.
//! - Automatic restart on a subsequent `start()` if the process exits unexpectedly.
//! - Windows-on-ARM translation detection: prefers `whisper-server-arm64.exe` when present under
//!   emulation so native code runs instead of translated x64.
//! - `0xC000_001D` (`STATUS_ILLEGAL_INSTRUCTION`) fallback: waits up to `500 ms` for a crashing
//!   child's exit code after a connection failure and permanently switches to the compatible build.
//! - Timeout short-circuit: never wastes `3 × timeout` retrying after a full startup timeout.
//! - Relative `--model` path so Windows accounts with characters outside the ANSI code page work.
//! - Loopback redirect rejection (`redirect::Policy::none()` + error on 3xx).
//! - Warm-up silence transcription (`1.0 s` @ `16 kHz` mono PCM16 WAV) measuring `inference_ms`
//!   before reporting the server ready.
//! - Stdin pipe kept open (closed on `close()`) and `CREATE_NO_WINDOW` on Windows.

use std::collections::hash_map::RandomState;
use std::future::Future;
use std::hash::{BuildHasher, Hasher};
use std::io::Read as _;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::{Notify, watch};

use crate::packetizer::encode_wav_pcm16;

/// Boxed `Send` future returned by async trait methods without requiring `async-trait`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Default quantized Whisper GGML model filename expected alongside `whisper-server`.
pub const WHISPER_MODEL: &str = "ggml-base-q5_1.bin";

/// Expected SHA-256 hex digest of [`WHISPER_MODEL`].
pub const WHISPER_MODEL_DIGEST: &str =
    "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898";

/// License filename shipped with the packaged Whisper distribution.
pub const WHISPER_LICENSE_FILE: &str = "LICENSE";

/// Windows `STATUS_ILLEGAL_INSTRUCTION` exit code (`0xC000_001D`).
pub const ILLEGAL_INSTRUCTION_EXIT_CODE: u32 = 0xC000_001D;

/// Default startup readiness + warm-up timeout (`60 s`).
pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(60);

/// Default interval between `/health` polls (`50 ms`).
pub const DEFAULT_HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Default grace window waiting for a crashing child's exit code after a request error (`500 ms`).
pub const DEFAULT_EXIT_GRACE_WINDOW: Duration = Duration::from_millis(500);

/// Default maximum launch attempts per `start()` call (`3`).
pub const DEFAULT_MAX_LAUNCH_ATTEMPTS: usize = 3;

/// Sample rate used for the startup silence warm-up WAV (`16 kHz`).
pub const WARMUP_SAMPLE_RATE_HZ: u32 = 16_000;

/// Raw PCM16 byte length of the startup silence clip (`32,000` bytes = `1.0 s` @ `16 kHz` mono).
pub const WARMUP_SILENCE_BYTES: usize = 32_000;

/// Sample count of the startup silence clip (`16,000` `i16` samples).
pub const WARMUP_SILENCE_SAMPLES: usize = WARMUP_SILENCE_BYTES / 2;

/// Windows `CREATE_NO_WINDOW` process creation flag matching Node's `windowsHide: true`.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Monotonic counter mixed into generated loopback secret request paths.
static PATH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Monotonic child generation counter used to distinguish active vs. stale processes.
static CHILD_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors produced by [`PackagedServer`] / [`WhisperServer`].
#[derive(Debug, Error)]
pub enum WhisperServerError {
    #[error("Whisper server is closing.")]
    Closing,
    #[error("The server stopped.")]
    Stopped,
    #[error("Whisper server timed out after {timeout:?}.")]
    Timeout { timeout: Duration },
    #[error("{program} exited with {code:?}.")]
    Exited { program: String, code: Option<i32> },
    #[error("failed to spawn {program}: {source}")]
    Spawn {
        program: String,
        #[source]
        source: std::io::Error,
    },
    #[error("Whisper returned {status} during {context}.")]
    HttpStatus { status: u16, context: &'static str },
    #[error("Whisper HTTP request failed: {0}")]
    Request(String),
    #[error("failed to allocate loopback port: {0}")]
    Port(#[from] std::io::Error),
    #[error("I/O error accessing {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl WhisperServerError {
    /// Returns `true` if this error represents a startup or warm-up timeout.
    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout { .. })
    }

    /// Returns the process exit code as an unsigned 32-bit value, if the process exited with one.
    pub fn exit_code(&self) -> Option<u32> {
        match self {
            Self::Exited {
                code: Some(code), ..
            } => Some(*code as u32),
            _ => None,
        }
    }

    /// Returns `true` when the child exited with [`ILLEGAL_INSTRUCTION_EXIT_CODE`] (`0xC000_001D`).
    pub fn is_illegal_instruction(&self) -> bool {
        self.exit_code() == Some(ILLEGAL_INSTRUCTION_EXIT_CODE)
    }
}

/// Returns the Node-style platform identifier for the current build target (`"win32"`, `"darwin"`,
/// `"linux"`, or `std::env::consts::OS`).
pub fn current_platform() -> &'static str {
    if cfg!(windows) {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else {
        std::env::consts::OS
    }
}

/// Returns the Node-style CPU architecture identifier for the current build target (`"x64"`,
/// `"arm64"`, or `std::env::consts::ARCH`).
pub fn current_arch() -> &'static str {
    if cfg!(target_arch = "x86_64") {
        "x64"
    } else if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        std::env::consts::ARCH
    }
}

/// Returns the ordered list of packaged `whisper-server` executable names for `platform` / `arch`.
///
/// On x64 Windows this includes the compatible fallback build (`whisper-server-compat.exe`) for
/// CPUs lacking AVX/FMA instructions.
pub fn programs(platform: &str, arch: &str) -> Vec<&'static str> {
    if platform != "win32" {
        return vec!["whisper-server"];
    }
    if arch == "arm64" {
        vec!["whisper-server.exe"]
    } else {
        vec!["whisper-server.exe", "whisper-server-compat.exe"]
    }
}

/// Rewrites a Windows executable name to its native ARM64 counterpart shipped in an x64 package.
///
/// Only replaces a trailing `.exe` suffix (matching `program.replace(/\.exe$/, "-arm64.exe")`).
pub fn for_arm(program: &str) -> String {
    match program.strip_suffix(".exe") {
        Some(stem) => format!("{stem}-arm64.exe"),
        None => program.to_string(),
    }
}

/// Returns all packaged filenames required inside the Whisper server directory for `platform`/`arch`.
pub fn files(platform: &str, arch: &str) -> Vec<&'static str> {
    let mut list = programs(platform, arch);
    list.push(WHISPER_MODEL);
    list.push(WHISPER_LICENSE_FILE);
    list
}

/// Allocates an ephemeral free TCP port on `127.0.0.1` by binding port `0` and immediately closing.
pub fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

/// Generates an unguessable loopback request path (`"/"` followed by 32 lowercase hex characters,
/// i.e. 128 bits of entropy) so unrelated web pages cannot hit the local Whisper server port.
pub fn generate_request_path() -> String {
    let mut hasher = Sha256::new();
    let seq = PATH_COUNTER.fetch_add(1, Ordering::Relaxed);
    hasher.update(seq.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());

    let stack_marker = &seq as *const u64 as usize;
    hasher.update(stack_marker.to_le_bytes());

    if let Ok(since_epoch) = SystemTime::now().duration_since(UNIX_EPOCH) {
        hasher.update(since_epoch.as_nanos().to_le_bytes());
    }
    hasher.update(format!("{:?}", Instant::now()).as_bytes());

    // Mix OS-CSPRNG-seeded `RandomState` hashes (zero unsafe, zero extra crates).
    for salt in 0u64..4 {
        let state = RandomState::new();
        let mut s = state.build_hasher();
        s.write_u64(salt);
        s.write_u64(seq);
        hasher.update(s.finish().to_le_bytes());
    }

    let digest = hasher.finalize();
    let mut hex = [0u8; 32];
    encode_hex_lower(&digest[..16], &mut hex);
    let mut path = String::with_capacity(33);
    path.push('/');
    if let Ok(hex_str) = std::str::from_utf8(&hex) {
        path.push_str(hex_str);
    }
    path
}

fn encode_hex_lower<const N: usize>(bytes: &[u8], out: &mut [u8; N]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    debug_assert_eq!(N, bytes.len() * 2);
    for (i, &byte) in bytes.iter().enumerate() {
        out[i * 2] = HEX[(byte >> 4) as usize];
        out[i * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
}

/// Builds the CLI arguments passed to `whisper-server`.
///
/// Always passes a relative `--model` path because `whisper-server` can fail to open absolute paths
/// containing characters outside the active Windows code page.
pub fn build_whisper_args(port: u16, request_path: &str) -> Vec<String> {
    vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--request-path".to_string(),
        request_path.to_string(),
        "--model".to_string(),
        WHISPER_MODEL.to_string(),
    ]
}

/// Builds a `1.0 s`, `16 kHz`, mono PCM16 silence WAV buffer used for warm-up inference.
pub fn build_warmup_silence_wav() -> Vec<u8> {
    static WARMUP_WAV: OnceLock<Vec<u8>> = OnceLock::new();
    WARMUP_WAV
        .get_or_init(|| {
            let samples = vec![0i16; WARMUP_SILENCE_SAMPLES];
            encode_wav_pcm16(&samples, WARMUP_SAMPLE_RATE_HZ)
        })
        .clone()
}

/// Computes the lowercase hex SHA-256 digest of `path` and checks it against `expected_hex`.
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<bool, WhisperServerError> {
    let mut file = std::fs::File::open(path).map_err(|source| WhisperServerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|source| WhisperServerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let digest = hasher.finalize();
    let mut actual = [0u8; 64];
    encode_hex_lower(&digest, &mut actual);
    Ok(actual.eq_ignore_ascii_case(expected_hex.as_bytes()))
}

/// Verifies [`WHISPER_MODEL`] inside `dir` against [`WHISPER_MODEL_DIGEST`].
pub fn verify_model_digest(dir: &Path) -> Result<bool, WhisperServerError> {
    verify_file_sha256(&dir.join(WHISPER_MODEL), WHISPER_MODEL_DIGEST)
}

/// Minimal HTTP response returned by [`HttpClient`].
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Returns `true` for 2xx HTTP status codes.
    pub fn is_ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// Parses the response body as JSON.
    pub fn json<T: serde::de::DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }
}

/// Per-request options mirroring OpenSky's `{ redirect: "error", signal }`.
#[derive(Debug, Clone)]
pub struct HttpRequestOptions {
    pub timeout: Duration,
    pub follow_redirects: bool,
}

impl HttpRequestOptions {
    /// Creates options enforcing `redirect: "error"` semantics with the given remaining timeout.
    pub fn no_redirect(timeout: Duration) -> Self {
        Self {
            timeout,
            follow_redirects: false,
        }
    }
}

/// Abstraction over HTTP calls to the local `whisper-server` (for production `reqwest` and tests).
pub trait HttpClient: Send + Sync {
    /// Sends an HTTP `GET` request.
    fn get<'a>(
        &'a self,
        url: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>>;

    /// Sends a `multipart/form-data` `POST` uploading an `audio/wav` file and `response_format`.
    fn post_wav_form<'a>(
        &'a self,
        url: &'a str,
        filename: &'a str,
        wav_bytes: Vec<u8>,
        response_format: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>>;
}

/// Production [`HttpClient`] backed by `reqwest` with redirects disabled.
#[derive(Debug, Clone)]
pub struct ReqwestHttpClient {
    client: reqwest::Client,
}

impl Default for ReqwestHttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ReqwestHttpClient {
    /// Builds a `reqwest` client configured not to follow redirects.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client }
    }
}

impl HttpClient for ReqwestHttpClient {
    fn get<'a>(
        &'a self,
        url: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>> {
        Box::pin(async move {
            let response = self
                .client
                .get(url)
                .timeout(options.timeout)
                .send()
                .await
                .map_err(|err| map_reqwest_error(err, options.timeout))?;

            if !options.follow_redirects && response.status().is_redirection() {
                return Err(WhisperServerError::Request(format!(
                    "unexpected redirect ({})",
                    response.status().as_u16()
                )));
            }

            let status = response.status().as_u16();
            let body = response
                .bytes()
                .await
                .map_err(|err| map_reqwest_error(err, options.timeout))?
                .to_vec();
            Ok(HttpResponse { status, body })
        })
    }

    fn post_wav_form<'a>(
        &'a self,
        url: &'a str,
        filename: &'a str,
        wav_bytes: Vec<u8>,
        response_format: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>> {
        Box::pin(async move {
            let file_part = Part::bytes(wav_bytes)
                .file_name(filename.to_string())
                .mime_str("audio/wav")
                .map_err(|err| WhisperServerError::Request(err.to_string()))?;
            let form = Form::new()
                .part("file", file_part)
                .text("response_format", response_format.to_string());

            let response = self
                .client
                .post(url)
                .timeout(options.timeout)
                .multipart(form)
                .send()
                .await
                .map_err(|err| map_reqwest_error(err, options.timeout))?;

            if !options.follow_redirects && response.status().is_redirection() {
                return Err(WhisperServerError::Request(format!(
                    "unexpected redirect ({})",
                    response.status().as_u16()
                )));
            }

            let status = response.status().as_u16();
            let body = response
                .bytes()
                .await
                .map_err(|err| map_reqwest_error(err, options.timeout))?
                .to_vec();
            Ok(HttpResponse { status, body })
        })
    }
}

fn map_reqwest_error(err: reqwest::Error, timeout: Duration) -> WhisperServerError {
    if err.is_timeout() {
        WhisperServerError::Timeout { timeout }
    } else {
        WhisperServerError::Request(err.to_string())
    }
}

/// Running child-process handle abstracted for testing and clean shutdown semantics.
pub trait ServerProcess: Send + Sync {
    /// Waits until the process exits or encounters a wait error.
    ///
    /// Returns `Ok(exit_code)` when the process exits normally or via signal/termination, or
    /// `Err(message)` if waiting on the OS handle failed. Must be safe to call concurrently from
    /// multiple waiters and after the process has already exited.
    fn wait_exit(&self) -> BoxFuture<'_, Result<Option<i32>, String>>;

    /// Closes the child's stdin pipe so self-terminating servers exit promptly.
    fn close_stdin(&self);

    /// Terminates the child process.
    fn kill(&self);
}

/// Abstraction for spawning a [`ServerProcess`].
pub trait ProcessSpawner: Send + Sync {
    fn spawn(
        &self,
        program_path: &Path,
        args: &[String],
        cwd: &Path,
    ) -> Result<Arc<dyn ServerProcess>, WhisperServerError>;
}

/// Production [`ServerProcess`] backed by `tokio::process::Child`.
///
/// A lightweight watcher task owns the `Child` handle, forwarding exit status into a `watch`
/// channel so multiple waiters (readiness race, 500 ms crash grace window, post-start monitor)
/// observe the exact same exit code without races.
pub struct TokioServerProcess {
    stdin: Mutex<Option<tokio::process::ChildStdin>>,
    exit_rx: watch::Receiver<Option<Result<Option<i32>, String>>>,
    kill_requested: AtomicBool,
    kill_notify: Arc<Notify>,
}

impl TokioServerProcess {
    fn new(mut child: tokio::process::Child) -> Self {
        let stdin = child.stdin.take();
        let (exit_tx, exit_rx) = watch::channel(None);
        let kill_notify = Arc::new(Notify::new());
        let watcher_notify = Arc::clone(&kill_notify);

        tokio::spawn(async move {
            let outcome = tokio::select! {
                res = child.wait() => res
                    .map(|status| status.code())
                    .map_err(|err| err.to_string()),
                _ = watcher_notify.notified() => {
                    let _ = child.start_kill();
                    child.wait().await
                        .map(|status| status.code())
                        .map_err(|err| err.to_string())
                }
            };
            let _ = exit_tx.send(Some(outcome));
        });

        Self {
            stdin: Mutex::new(stdin),
            exit_rx,
            kill_requested: AtomicBool::new(false),
            kill_notify,
        }
    }
}

impl ServerProcess for TokioServerProcess {
    fn wait_exit(&self) -> BoxFuture<'_, Result<Option<i32>, String>> {
        let mut rx = self.exit_rx.clone();
        Box::pin(async move {
            loop {
                if let Some(outcome) = rx.borrow().clone() {
                    return outcome;
                }
                if rx.changed().await.is_err() {
                    return Ok(None);
                }
            }
        })
    }

    fn close_stdin(&self) {
        if let Ok(mut guard) = self.stdin.lock() {
            guard.take();
        }
    }

    fn kill(&self) {
        self.close_stdin();
        if !self.kill_requested.swap(true, Ordering::SeqCst) {
            self.kill_notify.notify_one();
        }
    }
}

impl Drop for TokioServerProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

/// Production [`ProcessSpawner`] using `tokio::process::Command` with piped stdin and hidden console
/// window on Windows.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioProcessSpawner;

impl ProcessSpawner for TokioProcessSpawner {
    fn spawn(
        &self,
        program_path: &Path,
        args: &[String],
        cwd: &Path,
    ) -> Result<Arc<dyn ServerProcess>, WhisperServerError> {
        let mut cmd = tokio::process::Command::new(program_path);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let child = cmd.spawn().map_err(|source| WhisperServerError::Spawn {
            program: program_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| program_path.display().to_string()),
            source,
        })?;

        Ok(Arc::new(TokioServerProcess::new(child)))
    }
}

/// Specialization hook implemented by concrete packaged servers (mirrors subclassing
/// `PackagedServer` in `opensky/app/whisper.js`).
pub trait PackagedServerSpec: Send + Sync {
    /// Working directory the server runs in (defaults to `dir`).
    fn folder(&self, dir: &Path) -> PathBuf {
        dir.to_path_buf()
    }

    /// Returns `true` when all required binaries and model assets are present in `dir`.
    fn available(&self, dir: &Path, platform: &str, arch: &str) -> bool;

    /// Returns the command-line arguments passed when launching the server.
    fn args(&self, port: u16, request_path: &str) -> Vec<String>;

    /// Executes the post-`/health` warm-up step, optionally returning measured inference time in ms.
    fn warm<'a>(
        &'a self,
        http: &'a dyn HttpClient,
        url: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<Option<f64>, WhisperServerError>>;
}

/// Concrete [`PackagedServerSpec`] for `whisper-server` + `ggml-base-q5_1.bin`.
#[derive(Debug, Default, Clone, Copy)]
pub struct WhisperServerSpec;

impl PackagedServerSpec for WhisperServerSpec {
    fn available(&self, dir: &Path, platform: &str, arch: &str) -> bool {
        files(platform, arch)
            .into_iter()
            .all(|name| dir.join(name).exists())
    }

    fn args(&self, port: u16, request_path: &str) -> Vec<String> {
        build_whisper_args(port, request_path)
    }

    fn warm<'a>(
        &'a self,
        http: &'a dyn HttpClient,
        url: &'a str,
        options: &'a HttpRequestOptions,
    ) -> BoxFuture<'a, Result<Option<f64>, WhisperServerError>> {
        Box::pin(async move {
            // Transcribe 1 s of silence once so graphics kernels compile and unsupported Windows
            // CPUs fail before the user speaks.
            let silence_wav = build_warmup_silence_wav();
            let inference_url = format!("{url}/inference");
            let started = Instant::now();
            let response = http
                .post_wav_form(&inference_url, "silence.wav", silence_wav, "json", options)
                .await?;
            if !response.is_ok() {
                return Err(WhisperServerError::HttpStatus {
                    status: response.status,
                    context: "warmup inference",
                });
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            Ok(Some(elapsed_ms))
        })
    }
}

/// Configuration for [`PackagedServer`] / [`WhisperServer`].
#[derive(Clone)]
pub struct PackagedServerConfig {
    pub dir: PathBuf,
    pub platform: String,
    pub arch: String,
    /// Optional explicit binary list overriding [`programs`].
    pub programs: Option<Vec<String>>,
    pub timeout: Duration,
    pub poll_interval: Duration,
    pub exit_grace: Duration,
    pub max_attempts: usize,
    /// Set to `true` when Windows on ARM is running an x64 build under emulation.
    pub translated: bool,
    pub spawner: Arc<dyn ProcessSpawner>,
    pub http: Arc<dyn HttpClient>,
    pub port_allocator: Arc<dyn Fn() -> std::io::Result<u16> + Send + Sync>,
}

impl std::fmt::Debug for PackagedServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackagedServerConfig")
            .field("dir", &self.dir)
            .field("platform", &self.platform)
            .field("arch", &self.arch)
            .field("programs", &self.programs)
            .field("timeout", &self.timeout)
            .field("poll_interval", &self.poll_interval)
            .field("exit_grace", &self.exit_grace)
            .field("max_attempts", &self.max_attempts)
            .field("translated", &self.translated)
            .finish_non_exhaustive()
    }
}

impl PackagedServerConfig {
    /// Creates a config rooted at `dir` with default platform, timeouts, `reqwest` client, and
    /// `tokio` process spawner.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            platform: current_platform().to_string(),
            arch: current_arch().to_string(),
            programs: None,
            timeout: DEFAULT_STARTUP_TIMEOUT,
            poll_interval: DEFAULT_HEALTH_POLL_INTERVAL,
            exit_grace: DEFAULT_EXIT_GRACE_WINDOW,
            max_attempts: DEFAULT_MAX_LAUNCH_ATTEMPTS,
            translated: false,
            spawner: Arc::new(TokioProcessSpawner),
            http: Arc::new(ReqwestHttpClient::new()),
            port_allocator: Arc::new(free_port),
        }
    }

    pub fn with_platform(mut self, platform: impl Into<String>) -> Self {
        self.platform = platform.into();
        self
    }

    pub fn with_arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = arch.into();
        self
    }

    pub fn with_programs<I, S>(mut self, list: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.programs = Some(list.into_iter().map(Into::into).collect());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    pub fn with_exit_grace(mut self, grace: Duration) -> Self {
        self.exit_grace = grace;
        self
    }

    pub fn with_max_attempts(mut self, max_attempts: usize) -> Self {
        self.max_attempts = max_attempts.max(1);
        self
    }

    pub fn with_translated(mut self, translated: bool) -> Self {
        self.translated = translated;
        self
    }

    pub fn with_spawner(mut self, spawner: Arc<dyn ProcessSpawner>) -> Self {
        self.spawner = spawner;
        self
    }

    pub fn with_http(mut self, http: Arc<dyn HttpClient>) -> Self {
        self.http = http;
        self
    }

    pub fn with_port_allocator<F>(mut self, allocator: F) -> Self
    where
        F: Fn() -> std::io::Result<u16> + Send + Sync + 'static,
    {
        self.port_allocator = Arc::new(allocator);
        self
    }
}

struct ActiveChild {
    id: u64,
    process: Arc<dyn ServerProcess>,
}

struct ServerState {
    programs: Vec<String>,
    url: Option<String>,
    inference_ms: Option<f64>,
    child: Option<ActiveChild>,
    closed: bool,
}

#[derive(Deserialize)]
struct HealthBody {
    status: String,
}

/// Manages a packaged loopback server process for the lifetime of the application.
///
/// Starts lazily on first [`start`](Self::start), deduplicates concurrent callers, falls back
/// across compatible CPU builds on `STATUS_ILLEGAL_INSTRUCTION`, and restarts on the next
/// [`start`](Self::start) if the process stops unexpectedly.
pub struct PackagedServer<S: PackagedServerSpec = WhisperServerSpec> {
    spec: S,
    config: PackagedServerConfig,
    state: Arc<Mutex<ServerState>>,
    closed_tx: watch::Sender<bool>,
    launch_lock: tokio::sync::Mutex<()>,
}

/// Specialized [`PackagedServer`] driving `whisper-server` + `ggml-base-q5_1.bin`.
pub type WhisperServer = PackagedServer<WhisperServerSpec>;

impl PackagedServer<WhisperServerSpec> {
    /// Creates a [`WhisperServer`] rooted at `dir` using default production transports.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self::with_spec(WhisperServerSpec, PackagedServerConfig::new(dir))
    }

    /// Creates a [`WhisperServer`] from an explicit [`PackagedServerConfig`].
    pub fn with_config(config: PackagedServerConfig) -> Self {
        Self::with_spec(WhisperServerSpec, config)
    }
}

impl<S: PackagedServerSpec> PackagedServer<S> {
    /// Creates a [`PackagedServer`] using a custom [`PackagedServerSpec`] and config.
    pub fn with_spec(spec: S, config: PackagedServerConfig) -> Self {
        let base_list: Vec<String> = match &config.programs {
            Some(custom) => custom.clone(),
            None => programs(&config.platform, &config.arch)
                .into_iter()
                .map(str::to_string)
                .collect(),
        };

        // Under Windows-on-ARM emulation, prefer the native ARM64 build if shipped alongside x64.
        let resolved_programs = if config.translated {
            if let Some(first) = base_list.first() {
                let arm_binary = for_arm(first);
                if arm_binary != *first && config.dir.join(&arm_binary).exists() {
                    let mut list = Vec::with_capacity(base_list.len() + 1);
                    list.push(arm_binary);
                    list.extend(base_list);
                    list
                } else {
                    base_list
                }
            } else {
                base_list
            }
        } else {
            base_list
        };

        let (closed_tx, _closed_rx) = watch::channel(false);
        let state = Arc::new(Mutex::new(ServerState {
            programs: resolved_programs,
            url: None,
            inference_ms: None,
            child: None,
            closed: false,
        }));

        Self {
            spec,
            config,
            state,
            closed_tx,
            launch_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Returns the working directory used when launching the server.
    pub fn folder(&self) -> PathBuf {
        self.spec.folder(&self.config.dir)
    }

    /// Returns the configured base package directory.
    pub fn dir(&self) -> &Path {
        &self.config.dir
    }

    /// Returns the ordered candidate executable list (mutated when falling back from `0xC000_001D`).
    pub fn programs(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|s| s.programs.clone())
            .unwrap_or_default()
    }

    /// Returns `true` when all required server binaries and model files exist in `dir`.
    pub fn available(&self) -> bool {
        self.spec
            .available(&self.config.dir, &self.config.platform, &self.config.arch)
    }

    /// Returns the active loopback base URL (`http://127.0.0.1:<port>/<secret>`), if running.
    pub fn url(&self) -> Option<String> {
        self.state.lock().ok().and_then(|s| s.url.clone())
    }

    /// Returns the warm-up inference duration in milliseconds measured during the latest launch.
    pub fn inference_ms(&self) -> Option<f64> {
        self.state.lock().ok().and_then(|s| s.inference_ms)
    }

    /// Returns `true` once [`close`](Self::close) has been called.
    pub fn is_closed(&self) -> bool {
        self.state.lock().map(|s| s.closed).unwrap_or(true)
    }

    /// Ensures the server is running and warmed up, returning its verified loopback base URL.
    pub async fn start(&self) -> Result<String, WhisperServerError> {
        if let Some(result) = self.fast_start_check() {
            return result;
        }

        let _guard = self.launch_lock.lock().await;

        if let Some(result) = self.fast_start_check() {
            return result;
        }

        self.launch().await
    }

    fn fast_start_check(&self) -> Option<Result<String, WhisperServerError>> {
        let state = self.state.lock().ok()?;
        if state.closed {
            return Some(Err(WhisperServerError::Closing));
        }
        state.url.clone().map(Ok)
    }

    async fn launch(&self) -> Result<String, WhisperServerError> {
        let mut last_failure: Option<WhisperServerError> = None;

        for _attempt in 0..self.config.max_attempts {
            if self.is_closed() {
                break;
            }

            let program = {
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match state.programs.first() {
                    Some(name) => name.clone(),
                    None => {
                        return Err(WhisperServerError::Request(
                            "no candidate whisper-server executable configured".to_string(),
                        ));
                    }
                }
            };

            match self.open(&program).await {
                Ok(url) => return Ok(url),
                Err(err) => {
                    let stop_retrying =
                        err.is_timeout() || matches!(err, WhisperServerError::Closing);

                    // Permanently drop the faster build if this CPU raised STATUS_ILLEGAL_INSTRUCTION.
                    if err.is_illegal_instruction() {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        if state.programs.len() > 1 && state.programs[0] == program {
                            state.programs.remove(0);
                        }
                    }

                    last_failure = Some(err);
                    if stop_retrying {
                        break;
                    }
                }
            }
        }

        Err(last_failure.unwrap_or(WhisperServerError::Closing))
    }

    async fn open(&self, program: &str) -> Result<String, WhisperServerError> {
        let port = (self.config.port_allocator)()?;
        if self.is_closed() {
            return Err(WhisperServerError::Closing);
        }

        let request_path = generate_request_path();
        let url = format!("http://127.0.0.1:{port}{request_path}");
        let program_path = self.config.dir.join(program);
        let args = self.spec.args(port, &request_path);
        let cwd = self.folder();

        let process = self.config.spawner.spawn(&program_path, &args, &cwd)?;
        let child_id = CHILD_ID_COUNTER.fetch_add(1, Ordering::Relaxed);

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                drop(state);
                process.close_stdin();
                process.kill();
                return Err(WhisperServerError::Closing);
            }
            state.child = Some(ActiveChild {
                id: child_id,
                process: Arc::clone(&process),
            });
            state.url = None;
            state.inference_ms = None;
        }

        let mut closed_rx = self.closed_tx.subscribe();
        let mut closed_rx_check = self.closed_tx.subscribe();
        let startup_result = tokio::select! {
            biased;
            _ = wait_until_closed(&mut closed_rx) => {
                Err(WhisperServerError::Closing)
            }
            exit = process.wait_exit() => {
                self.clear_if_current(child_id);
                if self.is_closed() {
                    Err(WhisperServerError::Closing)
                } else {
                    Err(exit_to_error(program, exit))
                }
            }
            check = self.check(&url, &mut closed_rx_check) => check,
        };

        let warmup_ms = match startup_result {
            Ok(ms) => ms,
            Err(err) => {
                let mut cause = err;
                let still_current = self
                    .state
                    .lock()
                    .ok()
                    .and_then(|s| s.child.as_ref().map(|c| c.id == child_id))
                    .unwrap_or(false);

                // A crash can break HTTP before the exit code arrives. Wait briefly for the exit
                // code since it determines whether we switch to the compatible build.
                if still_current
                    && !cause.is_timeout()
                    && !matches!(cause, WhisperServerError::Closing)
                    && !self.is_closed()
                {
                    let mut grace_closed_rx = self.closed_tx.subscribe();
                    tokio::select! {
                        exit = process.wait_exit() => {
                            cause = exit_to_error(program, exit);
                        }
                        _ = tokio::time::sleep(self.config.exit_grace) => {}
                        _ = wait_until_closed(&mut grace_closed_rx) => {}
                    }
                }

                process.close_stdin();
                process.kill();
                self.clear_if_current(child_id);
                return Err(cause);
            }
        };

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                drop(state);
                process.close_stdin();
                process.kill();
                return Err(WhisperServerError::Closing);
            }
            if state.child.as_ref().map(|c| c.id) != Some(child_id) {
                return Err(WhisperServerError::Stopped);
            }
            state.url = Some(url.clone());
            state.inference_ms = warmup_ms;
        }

        // Clear cached URL automatically if the child exits later so the next start() restarts it.
        let monitor_state = Arc::clone(&self.state);
        let monitor_process = Arc::clone(&process);
        tokio::spawn(async move {
            let _ = monitor_process.wait_exit().await;
            let mut state = monitor_state.lock().unwrap_or_else(|e| e.into_inner());
            if state.child.as_ref().map(|c| c.id) == Some(child_id) {
                state.child = None;
                state.url = None;
            }
        });

        Ok(url)
    }

    async fn check(
        &self,
        url: &str,
        closed_rx: &mut watch::Receiver<bool>,
    ) -> Result<Option<f64>, WhisperServerError> {
        let deadline = tokio::time::Instant::now() + self.config.timeout;
        let health_url = format!("{url}/health");

        loop {
            if *closed_rx.borrow() {
                return Err(WhisperServerError::Closing);
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(WhisperServerError::Timeout {
                    timeout: self.config.timeout,
                });
            }

            let opts = HttpRequestOptions::no_redirect(remaining);
            let health_res = tokio::select! {
                res = self.config.http.get(&health_url, &opts) => res,
                _ = tokio::time::sleep(remaining) => {
                    return Err(WhisperServerError::Timeout {
                        timeout: self.config.timeout,
                    });
                }
                _ = wait_until_closed(closed_rx) => {
                    return Err(WhisperServerError::Closing);
                }
            };

            if let Ok(resp) = health_res
                && resp.is_ok()
                && let Ok(parsed) = resp.json::<HealthBody>()
                && parsed.status == "ok"
            {
                break;
            }

            let sleep_for = self
                .config
                .poll_interval
                .min(deadline.saturating_duration_since(tokio::time::Instant::now()));
            if sleep_for.is_zero() {
                return Err(WhisperServerError::Timeout {
                    timeout: self.config.timeout,
                });
            }
            tokio::select! {
                _ = tokio::time::sleep(sleep_for) => {}
                _ = wait_until_closed(closed_rx) => {
                    return Err(WhisperServerError::Closing);
                }
            }
        }

        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(WhisperServerError::Timeout {
                timeout: self.config.timeout,
            });
        }
        let warm_opts = HttpRequestOptions::no_redirect(remaining);
        tokio::select! {
            res = self.spec.warm(&*self.config.http, url, &warm_opts) => res,
            _ = tokio::time::sleep(remaining) => {
                Err(WhisperServerError::Timeout {
                    timeout: self.config.timeout,
                })
            }
            _ = wait_until_closed(closed_rx) => {
                Err(WhisperServerError::Closing)
            }
        }
    }

    fn clear_if_current(&self, child_id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.child.as_ref().map(|c| c.id) == Some(child_id) {
            state.child = None;
            state.url = None;
        }
    }

    /// Permanently closes the server, terminates any running child process, and rejects future
    /// [`start`](Self::start) calls with [`WhisperServerError::Closing`].
    pub fn close(&self) {
        let active = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
            state.url = None;
            state.child.take()
        };
        let _ = self.closed_tx.send(true);
        if let Some(child) = active {
            child.process.close_stdin();
            child.process.kill();
        }
    }
}

impl<S: PackagedServerSpec> Drop for PackagedServer<S> {
    fn drop(&mut self) {
        self.close();
    }
}

async fn wait_until_closed(rx: &mut watch::Receiver<bool>) {
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

fn exit_to_error(program: &str, exit: Result<Option<i32>, String>) -> WhisperServerError {
    match exit {
        Ok(code) => WhisperServerError::Exited {
            program: program.to_string(),
            code,
        },
        Err(msg) => WhisperServerError::Request(format!("{program} wait error: {msg}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let id = PATH_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "skystrike_os_whisper_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn touch(&self, name: &str, contents: &[u8]) {
            std::fs::write(self.0.join(name), contents).expect("write temp file");
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    type ProcessExit = Option<Result<Option<i32>, String>>;

    struct FakeProcess {
        exit_tx: Mutex<Option<watch::Sender<ProcessExit>>>,
        exit_rx: watch::Receiver<ProcessExit>,
        stdin_closed: AtomicBool,
        killed: AtomicBool,
    }

    impl FakeProcess {
        fn new() -> Arc<Self> {
            let (tx, rx) = watch::channel(None);
            Arc::new(Self {
                exit_tx: Mutex::new(Some(tx)),
                exit_rx: rx,
                stdin_closed: AtomicBool::new(false),
                killed: AtomicBool::new(false),
            })
        }

        fn exit_with(&self, code: Option<i32>) {
            if let Ok(guard) = self.exit_tx.lock()
                && let Some(tx) = guard.as_ref()
            {
                let _ = tx.send(Some(Ok(code)));
            }
        }
    }

    impl ServerProcess for FakeProcess {
        fn wait_exit(&self) -> BoxFuture<'_, Result<Option<i32>, String>> {
            let mut rx = self.exit_rx.clone();
            Box::pin(async move {
                loop {
                    if let Some(outcome) = rx.borrow().clone() {
                        return outcome;
                    }
                    if rx.changed().await.is_err() {
                        return Ok(None);
                    }
                }
            })
        }

        fn close_stdin(&self) {
            self.stdin_closed.store(true, Ordering::SeqCst);
        }

        fn kill(&self) {
            self.killed.store(true, Ordering::SeqCst);
            self.exit_with(None);
        }
    }

    #[derive(Clone)]
    struct SpawnRecord {
        program: String,
        _args: Vec<String>,
        cwd: PathBuf,
        process: Arc<FakeProcess>,
    }

    struct FakeSpawner {
        records: Mutex<Vec<SpawnRecord>>,
        exit_on_spawn: Mutex<VecDeque<Option<i32>>>,
    }

    impl FakeSpawner {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                records: Mutex::new(Vec::new()),
                exit_on_spawn: Mutex::new(VecDeque::new()),
            })
        }

        fn records(&self) -> Vec<SpawnRecord> {
            self.records.lock().unwrap().clone()
        }
    }

    impl ProcessSpawner for FakeSpawner {
        fn spawn(
            &self,
            program_path: &Path,
            args: &[String],
            cwd: &Path,
        ) -> Result<Arc<dyn ServerProcess>, WhisperServerError> {
            let process = FakeProcess::new();
            let program = program_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();

            if let Some(code) = self.exit_on_spawn.lock().unwrap().pop_front() {
                process.exit_with(code);
            }

            self.records.lock().unwrap().push(SpawnRecord {
                program,
                _args: args.to_vec(),
                cwd: cwd.to_path_buf(),
                process: Arc::clone(&process),
            });

            Ok(process)
        }
    }

    type GetHandler =
        dyn Fn(&str, &HttpRequestOptions) -> Result<HttpResponse, WhisperServerError> + Send + Sync;
    type PostHandler = dyn Fn(&str, &str, &[u8], &str, &HttpRequestOptions) -> Result<HttpResponse, WhisperServerError>
        + Send
        + Sync;

    struct FakeHttp {
        on_get: Box<GetHandler>,
        on_post: Box<PostHandler>,
    }

    impl HttpClient for FakeHttp {
        fn get<'a>(
            &'a self,
            url: &'a str,
            options: &'a HttpRequestOptions,
        ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>> {
            let result = (self.on_get)(url, options);
            Box::pin(async move { result })
        }

        fn post_wav_form<'a>(
            &'a self,
            url: &'a str,
            filename: &'a str,
            wav_bytes: Vec<u8>,
            response_format: &'a str,
            options: &'a HttpRequestOptions,
        ) -> BoxFuture<'a, Result<HttpResponse, WhisperServerError>> {
            let result = (self.on_post)(url, filename, &wav_bytes, response_format, options);
            Box::pin(async move { result })
        }
    }

    fn ok_health() -> HttpResponse {
        HttpResponse {
            status: 200,
            body: br#"{"status":"ok"}"#.to_vec(),
        }
    }

    #[test]
    fn programs_matches_platform_and_arch() {
        assert_eq!(
            programs("win32", "x64"),
            vec!["whisper-server.exe", "whisper-server-compat.exe"]
        );
        assert_eq!(programs("win32", "arm64"), vec!["whisper-server.exe"]);
        assert_eq!(programs("darwin", "arm64"), vec!["whisper-server"]);
        assert_eq!(programs("linux", "x64"), vec!["whisper-server"]);
    }

    #[test]
    fn for_arm_rewrites_only_trailing_exe_suffix() {
        assert_eq!(for_arm("whisper-server.exe"), "whisper-server-arm64.exe");
        assert_eq!(
            for_arm("whisper-server-compat.exe"),
            "whisper-server-compat-arm64.exe"
        );
        assert_eq!(for_arm("whisper-server"), "whisper-server");
        assert_eq!(for_arm("tool.exe.bak"), "tool.exe.bak");
    }

    #[test]
    fn files_includes_programs_model_and_license() {
        assert_eq!(
            files("win32", "x64"),
            vec![
                "whisper-server.exe",
                "whisper-server-compat.exe",
                WHISPER_MODEL,
                WHISPER_LICENSE_FILE,
            ]
        );
        assert_eq!(
            files("win32", "arm64"),
            vec!["whisper-server.exe", WHISPER_MODEL, WHISPER_LICENSE_FILE]
        );
        assert_eq!(
            files("darwin", "arm64"),
            vec!["whisper-server", WHISPER_MODEL, WHISPER_LICENSE_FILE]
        );
    }

    #[test]
    fn build_whisper_args_uses_relative_model_path() {
        let args = build_whisper_args(43210, "/0123456789abcdef0123456789abcdef");
        assert_eq!(
            args,
            vec![
                "--host",
                "127.0.0.1",
                "--port",
                "43210",
                "--request-path",
                "/0123456789abcdef0123456789abcdef",
                "--model",
                WHISPER_MODEL,
            ]
        );
    }

    #[test]
    fn generate_request_path_is_unique_32_hex_chars() {
        let a = generate_request_path();
        let b = generate_request_path();
        assert_ne!(a, b);
        for path in [a, b] {
            assert_eq!(path.len(), 33);
            assert!(path.starts_with('/'));
            assert!(
                path[1..]
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
            );
        }
    }

    #[test]
    fn build_warmup_silence_wav_is_valid_16khz_mono_pcm16() {
        let wav = build_warmup_silence_wav();
        assert_eq!(wav.len(), 44 + WARMUP_SILENCE_BYTES);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]),
            (WARMUP_SILENCE_BYTES + 36) as u32
        );
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            WARMUP_SAMPLE_RATE_HZ
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            WARMUP_SILENCE_BYTES as u32
        );
        assert!(wav[44..].iter().all(|&b| b == 0));
    }

    #[test]
    fn free_port_returns_nonzero_port() {
        let port = free_port().expect("allocate free port");
        assert!(port > 0);
    }

    #[test]
    fn available_and_translated_arm_preference() {
        let dir = TempDirGuard::new("avail");
        let cfg = PackagedServerConfig::new(dir.path())
            .with_platform("win32")
            .with_arch("x64")
            .with_translated(true);
        let server = WhisperServer::with_config(cfg);
        assert!(!server.available());
        assert_eq!(
            server.programs(),
            vec!["whisper-server.exe", "whisper-server-compat.exe"]
        );

        dir.touch("whisper-server.exe", b"");
        dir.touch("whisper-server-compat.exe", b"");
        dir.touch(WHISPER_MODEL, b"");
        dir.touch(WHISPER_LICENSE_FILE, b"");
        assert!(server.available());

        // Without arm64 binary, still uses x64 list even with translated = true.
        let without_arm = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_platform("win32")
                .with_arch("x64")
                .with_translated(true),
        );
        assert_eq!(
            without_arm.programs(),
            vec!["whisper-server.exe", "whisper-server-compat.exe"]
        );

        // Once arm64 binary exists under translation, it is prepended.
        dir.touch("whisper-server-arm64.exe", b"");
        let with_arm = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_platform("win32")
                .with_arch("x64")
                .with_translated(true),
        );
        assert_eq!(
            with_arm.programs(),
            vec![
                "whisper-server-arm64.exe",
                "whisper-server.exe",
                "whisper-server-compat.exe"
            ]
        );
    }

    #[test]
    fn verify_model_digest_checks_sha256() {
        let dir = TempDirGuard::new("digest");
        dir.touch(WHISPER_MODEL, b"hello");
        // SHA-256("hello")
        let hello_digest = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        assert!(verify_file_sha256(&dir.path().join(WHISPER_MODEL), hello_digest).unwrap());
        assert!(!verify_model_digest(dir.path()).unwrap());
    }

    #[tokio::test]
    async fn start_health_warm_and_reuse_url() {
        let dir = TempDirGuard::new("happy");
        let spawner = FakeSpawner::new();
        let health_calls = Arc::new(AtomicUsize::new(0));
        let warm_calls = Arc::new(AtomicUsize::new(0));

        let hc = Arc::clone(&health_calls);
        let wc = Arc::clone(&warm_calls);
        let http = Arc::new(FakeHttp {
            on_get: Box::new(move |url, opts| {
                assert!(url.ends_with("/health"));
                assert!(!opts.follow_redirects);
                let n = hc.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Ok(HttpResponse {
                        status: 503,
                        body: br#"{"status":"loading"}"#.to_vec(),
                    })
                } else {
                    Ok(ok_health())
                }
            }),
            on_post: Box::new(move |url, filename, wav, fmt, opts| {
                assert!(url.ends_with("/inference"));
                assert_eq!(filename, "silence.wav");
                assert_eq!(wav.len(), 44 + WARMUP_SILENCE_BYTES);
                assert_eq!(fmt, "json");
                assert!(!opts.follow_redirects);
                wc.fetch_add(1, Ordering::SeqCst);
                Ok(HttpResponse {
                    status: 200,
                    body: br#"{"text":""}"#.to_vec(),
                })
            }),
        });

        let server = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_platform("win32")
                .with_arch("x64")
                .with_poll_interval(Duration::from_millis(5))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45678)),
        );

        let url1 = server.start().await.expect("server start");
        assert!(url1.starts_with("http://127.0.0.1:45678/"));
        assert_eq!(server.url().as_deref(), Some(url1.as_str()));
        assert!(server.inference_ms().is_some());
        assert_eq!(health_calls.load(Ordering::SeqCst), 2);
        assert_eq!(warm_calls.load(Ordering::SeqCst), 1);

        let url2 = server.start().await.expect("second start reuses url");
        assert_eq!(url1, url2);
        assert_eq!(spawner.records().len(), 1);
        assert_eq!(spawner.records()[0].program, "whisper-server.exe");
        assert_eq!(spawner.records()[0].cwd, dir.path());

        server.close();
        assert!(
            spawner.records()[0]
                .process
                .stdin_closed
                .load(Ordering::SeqCst)
        );
        assert!(spawner.records()[0].process.killed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn illegal_instruction_switches_to_compat_build() {
        let dir = TempDirGuard::new("ill");
        let spawner = FakeSpawner::new();
        let spawner_for_http = Arc::clone(&spawner);
        let post_calls = Arc::new(AtomicUsize::new(0));
        let pc = Arc::clone(&post_calls);

        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| Ok(ok_health())),
            on_post: Box::new(move |_, _, _, _, _| {
                let n = pc.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Simulate connection breaking slightly before OS exit code arrives.
                    let first = spawner_for_http.records()[0].process.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        first.exit_with(Some(ILLEGAL_INSTRUCTION_EXIT_CODE as i32));
                    });
                    Err(WhisperServerError::Request("connection reset".to_string()))
                } else {
                    Ok(HttpResponse {
                        status: 200,
                        body: br#"{}"#.to_vec(),
                    })
                }
            }),
        });

        let server = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_platform("win32")
                .with_arch("x64")
                .with_exit_grace(Duration::from_millis(500))
                .with_poll_interval(Duration::from_millis(5))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45679)),
        );

        let url = server.start().await.expect("fallback start succeeds");
        assert!(url.starts_with("http://127.0.0.1:45679/"));
        let records = spawner.records();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].program, "whisper-server.exe");
        assert_eq!(records[1].program, "whisper-server-compat.exe");
        assert_eq!(server.programs(), vec!["whisper-server-compat.exe"]);
    }

    #[tokio::test]
    async fn timeout_stops_after_single_attempt() {
        let dir = TempDirGuard::new("timeout");
        let spawner = FakeSpawner::new();
        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| {
                Ok(HttpResponse {
                    status: 503,
                    body: Vec::new(),
                })
            }),
            on_post: Box::new(|_, _, _, _, _| unreachable!("warm should not run")),
        });

        let server = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_timeout(Duration::from_millis(80))
                .with_poll_interval(Duration::from_millis(10))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45680)),
        );

        let err = server.start().await.expect_err("must time out");
        assert!(err.is_timeout());
        assert_eq!(spawner.records().len(), 1);
    }

    #[tokio::test]
    async fn warmup_http_error_retries_up_to_max_attempts() {
        let dir = TempDirGuard::new("retry");
        let spawner = FakeSpawner::new();
        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| Ok(ok_health())),
            on_post: Box::new(|_, _, _, _, _| {
                Ok(HttpResponse {
                    status: 500,
                    body: Vec::new(),
                })
            }),
        });

        let server = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_max_attempts(3)
                .with_exit_grace(Duration::from_millis(15))
                .with_poll_interval(Duration::from_millis(5))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45681)),
        );

        let err = server.start().await.expect_err("warmup fails");
        assert!(matches!(
            err,
            WhisperServerError::HttpStatus { status: 500, .. }
        ));
        assert_eq!(spawner.records().len(), 3);
    }

    #[tokio::test]
    async fn close_aborts_inflight_and_blocks_future_starts() {
        let dir = TempDirGuard::new("close");
        let spawner = FakeSpawner::new();
        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| {
                Ok(HttpResponse {
                    status: 503,
                    body: Vec::new(),
                })
            }),
            on_post: Box::new(|_, _, _, _, _| unreachable!("warm should not run")),
        });

        let server = Arc::new(WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_timeout(Duration::from_secs(10))
                .with_poll_interval(Duration::from_millis(10))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45682)),
        ));

        let starter = Arc::clone(&server);
        let handle = tokio::spawn(async move { starter.start().await });

        // Wait until the fake child has spawned before closing.
        for _ in 0..50 {
            if !spawner.records().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(spawner.records().len(), 1);

        server.close();
        let err = handle.await.unwrap().expect_err("start aborted by close");
        assert!(matches!(err, WhisperServerError::Closing));
        assert!(spawner.records()[0].process.killed.load(Ordering::SeqCst));

        let after = server
            .start()
            .await
            .expect_err("closed server stays closed");
        assert!(matches!(after, WhisperServerError::Closing));
    }

    #[tokio::test]
    async fn post_exit_restarts_on_next_start() {
        let dir = TempDirGuard::new("restart");
        let spawner = FakeSpawner::new();
        let next_port = Arc::new(AtomicUsize::new(45700));
        let np = Arc::clone(&next_port);
        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| Ok(ok_health())),
            on_post: Box::new(|_, _, _, _, _| {
                Ok(HttpResponse {
                    status: 200,
                    body: br#"{}"#.to_vec(),
                })
            }),
        });

        let server = WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_poll_interval(Duration::from_millis(5))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(move || Ok(np.fetch_add(1, Ordering::SeqCst) as u16)),
        );

        let url1 = server.start().await.expect("first launch");
        spawner.records()[0].process.exit_with(Some(1));
        for _ in 0..50 {
            if server.url().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(server.url().is_none());

        let url2 = server.start().await.expect("restarted launch");
        assert_ne!(url1, url2);
        assert_eq!(spawner.records().len(), 2);
    }

    #[tokio::test]
    async fn concurrent_starts_launch_only_once() {
        let dir = TempDirGuard::new("concurrent");
        let spawner = FakeSpawner::new();
        let http = Arc::new(FakeHttp {
            on_get: Box::new(|_, _| Ok(ok_health())),
            on_post: Box::new(|_, _, _, _, _| {
                Ok(HttpResponse {
                    status: 200,
                    body: br#"{}"#.to_vec(),
                })
            }),
        });

        let server = Arc::new(WhisperServer::with_config(
            PackagedServerConfig::new(dir.path())
                .with_poll_interval(Duration::from_millis(5))
                .with_spawner(spawner.clone())
                .with_http(http)
                .with_port_allocator(|| Ok(45750)),
        ));

        let s1 = Arc::clone(&server);
        let s2 = Arc::clone(&server);
        let (r1, r2) = tokio::join!(s1.start(), s2.start());
        let u1 = r1.expect("start 1");
        let u2 = r2.expect("start 2");
        assert_eq!(u1, u2);
        assert_eq!(spawner.records().len(), 1);
    }
}
