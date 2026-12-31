//! Wave D CLI subcommands:
//! - `skystrike-cli attach`: detached-stdin interactive operator console supporting
//!   `/pause`, `/resume`, `/stop`, `/status`, `/help`, and `/quit` over verified
//!   `skyproto::pipe::OverlappedPipeClient` (or local deterministic session control).
//! - `skystrike-cli record {probe, status, start, stop}`: pure-Rust operator MP4 recording
//!   wiring Windows Media Foundation `RecordingController` + 48 kHz dual-source `AudioMixer`
//!   on Windows and `DesktopBackend` (`LinuxBackend` / `MacOsBackend`) on Linux & macOS.
//! - `wave_d_doctor_section()`: Wave D diagnostic telemetry embedded in `doctor --json`.

use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
#[cfg(all(windows, not(feature = "portable-backend")))]
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[cfg(all(windows, not(feature = "portable-backend")))]
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use skyproto::pipe::{
    ControlRequest, ControlResponse, DEFAULT_ATTACH_PIPE_NAME, OverlappedPipeClient,
};
use skyproto::security::validate_pipe_endpoint;
use skystrike_core::connect::detect_home_dir;
use skystrike_core::desktop_backend::PlatformKind;
#[cfg(any(not(windows), feature = "portable-backend"))]
use skystrike_core::desktop_backend::{DesktopBackend, RecordingProfile};
use skystrike_core::i18n::Locale;
use skystrike_core::os_service::ServiceBackendKind;
use skystrike_voice::mixer::MIX_RATE_HZ;
#[cfg(all(windows, not(feature = "portable-backend")))]
use skystrike_voice::mixer::{AudioMixer, AudioTap, MixerPrivacyState, timestamp_ns};
use skystrike_voice::smart_turn::SMART_TURN_BUDGET;
#[cfg(all(windows, not(feature = "portable-backend")))]
use skystrike_voice::wasapi::WasapiCaptureStream;

#[cfg(all(windows, not(feature = "portable-backend")))]
use skystrike_win::recording::{
    AudioPcmChunk, DEFAULT_RECORDING_FPS, RecordingAudioSource, RecordingBackend,
    RecordingController, RecordingSettings, WinMp4RecordingBackend,
};

use crate::exit_code::{CliOutputSink, ExitStatusCode};

#[cfg(any(not(windows), feature = "portable-backend"))]
const DEFAULT_RECORDING_FPS: u32 = 30;

// ============================================================================
// `skystrike-cli attach` (`/pause`, `/resume`, `/stop`, `/status`, `/quit`)
// ============================================================================

/// Parsed operator slash command for `skystrike-cli attach`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachCommand {
    Pause,
    Resume,
    Stop,
    Status,
    Help,
    Quit,
}

impl AttachCommand {
    /// Parses one operator console line into a typed [`AttachCommand`].
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "/pause" | "/p" => Ok(Self::Pause),
            "/resume" | "/r" => Ok(Self::Resume),
            "/stop" | "/s" => Ok(Self::Stop),
            "/status" => Ok(Self::Status),
            "/help" | "/?" => Ok(Self::Help),
            "/quit" | "/exit" | "/q" => Ok(Self::Quit),
            "" => Err("empty command; expected /pause, /resume, /stop, /status, or /quit".into()),
            other => Err(format!(
                "unknown attach command '{other}'; expected /pause, /resume, /stop, /status, /help, or /quit"
            )),
        }
    }

    pub const fn as_slash_str(self) -> &'static str {
        match self {
            Self::Pause => "/pause",
            Self::Resume => "/resume",
            Self::Stop => "/stop",
            Self::Status => "/status",
            Self::Help => "/help",
            Self::Quit => "/quit",
        }
    }

    pub const fn to_control_request(self, shutdown_host_on_quit: bool) -> Option<ControlRequest> {
        match self {
            Self::Pause => Some(ControlRequest::Pause),
            Self::Resume => Some(ControlRequest::Resume),
            Self::Stop => Some(ControlRequest::Stop),
            Self::Status => Some(ControlRequest::Status),
            Self::Help => None,
            Self::Quit => {
                if shutdown_host_on_quit {
                    Some(ControlRequest::Shutdown)
                } else {
                    None
                }
            }
        }
    }
}

/// CLI options for `skystrike-cli attach`.
#[derive(Debug, Clone)]
pub struct AttachCliOptions {
    pub endpoint: Option<String>,
    pub once: Option<String>,
    pub timeout_ms: u32,
    pub shutdown_host: bool,
}

impl Default for AttachCliOptions {
    fn default() -> Self {
        Self {
            endpoint: None,
            once: None,
            timeout_ms: 2_000,
            shutdown_host: false,
        }
    }
}

/// Result of executing one [`AttachCommand`] against a live host or local session controller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachCommandResult {
    pub command: String,
    pub transport: String,
    pub state: String,
    pub paused: bool,
    pub quit: bool,
    pub detail: String,
}

enum AttachTransport {
    Pipe {
        endpoint: String,
        client: OverlappedPipeClient,
        timeout_ms: u32,
    },
    Local {
        state: String,
        paused: bool,
    },
}

/// Stateful detached-stdin operator console session for `skystrike-cli attach`.
pub struct AttachSession {
    transport: AttachTransport,
    shutdown_host: bool,
}

impl AttachSession {
    /// Connects to a live `skyproto` named pipe (or Unix control socket) when `endpoint` is
    /// provided; otherwise opens a local deterministic control session.
    pub fn open(
        endpoint: Option<&str>,
        timeout_ms: u32,
        shutdown_host: bool,
    ) -> Result<Self, String> {
        let resolved = endpoint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                std::env::var("SKYSTRIKE_IPC_ENDPOINT")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            });

        if let Some(pipe) = resolved {
            #[cfg(windows)]
            validate_pipe_endpoint(&pipe).map_err(|e| e.to_string())?;
            #[cfg(not(windows))]
            {
                let _ = validate_pipe_endpoint;
            }
            let client = crate::operators::connect_host(&pipe)
                .map_err(|e| format!("failed to attach to '{pipe}': {e}"))?;
            Ok(Self {
                transport: AttachTransport::Pipe {
                    endpoint: pipe,
                    client,
                    timeout_ms: timeout_ms.max(100),
                },
                shutdown_host,
            })
        } else {
            // Auto-attach to a running SkyStrike desktop GUI control listener when present;
            // fall back cleanly to local deterministic session control if no GUI is running.
            let default_pipe = DEFAULT_ATTACH_PIPE_NAME.to_owned();
            if let Ok(client) = crate::operators::connect_host(&default_pipe) {
                return Ok(Self {
                    transport: AttachTransport::Pipe {
                        endpoint: default_pipe,
                        client,
                        timeout_ms: timeout_ms.max(100),
                    },
                    shutdown_host,
                });
            }
            Ok(Self {
                transport: AttachTransport::Local {
                    state: "ready".into(),
                    paused: false,
                },
                shutdown_host,
            })
        }
    }

    /// Executes one parsed [`AttachCommand`] and returns a structured result.
    pub fn execute(&mut self, cmd: AttachCommand) -> Result<AttachCommandResult, String> {
        if cmd == AttachCommand::Help {
            return Ok(AttachCommandResult {
                command: cmd.as_slash_str().into(),
                transport: self.transport_label(),
                state: self.local_state_label(),
                paused: self.local_paused(),
                quit: false,
                detail: "Commands: /pause, /resume, /stop, /status, /help, /quit".into(),
            });
        }

        match &mut self.transport {
            AttachTransport::Pipe {
                endpoint,
                client,
                timeout_ms,
            } => {
                if let Some(req) = cmd.to_control_request(self.shutdown_host) {
                    let resp = client
                        .exchange(&req, *timeout_ms)
                        .map_err(|e| format!("IPC control exchange on '{endpoint}' failed: {e}"))?;
                    let (state, paused, detail) = match resp {
                        ControlResponse::Readiness { .. } | ControlResponse::Health { .. } => {
                            return Err("Unexpected host health reply".into());
                        }
                        ControlResponse::StatusReport { state, paused } => (
                            state.clone(),
                            paused,
                            format!("host acknowledged {} -> state={state}", cmd.as_slash_str()),
                        ),
                        ControlResponse::Pong { pid } => {
                            ("running".into(), false, format!("host alive (pid={pid})"))
                        }
                        ControlResponse::AckShutdown => {
                            ("shutdown".into(), true, "host acknowledged shutdown".into())
                        }
                        ControlResponse::SnapshotReady {
                            generation,
                            node_count,
                        } => (
                            "running".into(),
                            false,
                            format!("snapshot generation={generation} nodes={node_count}"),
                        ),
                        ControlResponse::Error(msg) => {
                            return Err(format!("host rejected {}: {msg}", cmd.as_slash_str()));
                        }
                    };
                    Ok(AttachCommandResult {
                        command: cmd.as_slash_str().into(),
                        transport: format!("pipe:{endpoint}"),
                        state,
                        paused,
                        quit: cmd == AttachCommand::Quit,
                        detail,
                    })
                } else {
                    Ok(AttachCommandResult {
                        command: cmd.as_slash_str().into(),
                        transport: format!("pipe:{endpoint}"),
                        state: "detached".into(),
                        paused: false,
                        quit: true,
                        detail: "detached from operator console (host left running)".into(),
                    })
                }
            }
            AttachTransport::Local { state, paused } => {
                let (next_state, next_paused, detail) = match cmd {
                    AttachCommand::Pause => ("paused", true, "local operator session paused"),
                    AttachCommand::Resume => ("running", false, "local operator session resumed"),
                    AttachCommand::Stop => ("stopped", true, "local operator session stopped"),
                    AttachCommand::Status => {
                        return Ok(AttachCommandResult {
                            command: cmd.as_slash_str().into(),
                            transport: "local".into(),
                            state: state.clone(),
                            paused: *paused,
                            quit: false,
                            detail: format!("local session state={state} paused={paused}"),
                        });
                    }
                    AttachCommand::Quit => {
                        ("detached", *paused, "exited local operator attach console")
                    }
                    AttachCommand::Help => unreachable!(),
                };
                *state = next_state.to_owned();
                *paused = next_paused;
                Ok(AttachCommandResult {
                    command: cmd.as_slash_str().into(),
                    transport: "local".into(),
                    state: state.clone(),
                    paused: *paused,
                    quit: cmd == AttachCommand::Quit,
                    detail: detail.into(),
                })
            }
        }
    }

    fn transport_label(&self) -> String {
        match &self.transport {
            AttachTransport::Pipe { endpoint, .. } => format!("pipe:{endpoint}"),
            AttachTransport::Local { .. } => "local".into(),
        }
    }

    fn local_state_label(&self) -> String {
        match &self.transport {
            AttachTransport::Pipe { .. } => "attached".into(),
            AttachTransport::Local { state, .. } => state.clone(),
        }
    }

    fn local_paused(&self) -> bool {
        match &self.transport {
            AttachTransport::Pipe { .. } => false,
            AttachTransport::Local { paused, .. } => *paused,
        }
    }
}

/// Runs an attach command stream from any [`BufRead`] source (detached stdin or test fixture).
pub fn run_attach_with_reader<R: BufRead>(
    opts: &AttachCliOptions,
    reader: R,
) -> Result<Vec<AttachCommandResult>, (String, ExitStatusCode)> {
    let mut session = AttachSession::open(
        opts.endpoint.as_deref(),
        opts.timeout_ms,
        opts.shutdown_host,
    )
    .map_err(|e| (e, ExitStatusCode::Unavailable))?;

    let mut history = Vec::new();
    if let Some(single) = &opts.once {
        let cmd = AttachCommand::parse(single).map_err(|e| (e, ExitStatusCode::Usage))?;
        let res = session
            .execute(cmd)
            .map_err(|e| (e, ExitStatusCode::Runtime))?;
        history.push(res);
        return Ok(history);
    }

    let transcript = crate::terminal_feedback::TranscriptSink::new();
    for line_res in reader.lines() {
        let line =
            line_res.map_err(|e| (format!("stdin read failed: {e}"), ExitStatusCode::Runtime))?;
        if line.trim().is_empty() {
            continue;
        }
        let cmd = AttachCommand::parse(&line).map_err(|e| (e, ExitStatusCode::Usage))?;
        let res = session
            .execute(cmd)
            .map_err(|e| (e, ExitStatusCode::Runtime))?;
        transcript.push(&format!("{}  {}", res.state, res.detail));
        let should_quit = res.quit;
        history.push(res);
        if should_quit {
            break;
        }
    }
    Ok(history)
}

/// CLI entrypoint for `skystrike-cli attach`.
pub fn run_attach(opts: &AttachCliOptions, json_mode: bool) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let stdin = io::stdin();
    let res = run_attach_with_reader(opts, stdin.lock());
    match res {
        Ok(results) => {
            let final_state = results
                .last()
                .map(|r| r.state.as_str())
                .unwrap_or("detached");
            let payload = json!({
                "status": "ok",
                "endpoint": opts.endpoint,
                "commands_executed": results.len(),
                "final_state": final_state,
                "results": results,
            });
            let _ = sink.emit(&payload, || {
                let summary: Vec<String> = results
                    .iter()
                    .map(|r| format!("{} -> {} ({})", r.command, r.state, r.detail))
                    .collect();
                if summary.is_empty() {
                    "SkyStrike attach: exited cleanly (0 commands)".into()
                } else {
                    summary.join("\n")
                }
            });
            ExitStatusCode::Ok
        }
        Err((msg, code)) => {
            let payload = json!({
                "status": "error",
                "error": msg,
                "exit_code": code.as_i32(),
            });
            let _ = sink.emit(&payload, || format!("SkyStrike attach error: {msg}"));
            code
        }
    }
}

// ============================================================================
// `skystrike-cli record` (`probe` | `status` | `start` | `stop`)
// ============================================================================

/// Action selected under `skystrike-cli record`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordAction {
    Probe,
    Status,
    Start {
        duration_secs: u64,
        protected_pause: bool,
    },
    Stop,
}

/// Shared CLI options for `skystrike-cli record`.
#[derive(Debug, Clone)]
pub struct RecordCliOptions {
    pub output_dir: Option<PathBuf>,
    pub fps: u32,
    pub include_hud: bool,
    pub capture_audio: bool,
    pub max_disk_mb: Option<u64>,
    pub prefer_hardware: bool,
}

impl Default for RecordCliOptions {
    fn default() -> Self {
        Self {
            output_dir: None,
            fps: DEFAULT_RECORDING_FPS,
            include_hud: true,
            capture_audio: true,
            max_disk_mb: None,
            prefer_hardware: true,
        }
    }
}

/// Returns the default operator recordings directory (`~/Videos/SkyStrike`).
pub fn default_recordings_dir() -> PathBuf {
    if let Some(home) = detect_home_dir() {
        return home.join("Videos").join("SkyStrike");
    }
    std::env::temp_dir().join("skystrike-recordings")
}

/// Bridges a live WASAPI microphone capture producer + `skystrike_voice::mixer::{AudioTap, AudioMixer}`
/// (48 kHz dual-source mic + loopback with instant `ProtectedPaused` PCM silence zeroing)
/// into `skystrike_win::recording::RecordingAudioSource`.
#[cfg(all(windows, not(feature = "portable-backend")))]
struct VoiceMixerAudioSource {
    mixer: Mutex<AudioMixer>,
    tap: Arc<AudioTap>,
    capture: Mutex<Option<WasapiCaptureStream>>,
    pump_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

#[cfg(all(windows, not(feature = "portable-backend")))]
impl VoiceMixerAudioSource {
    fn new() -> Self {
        let tap = AudioTap::new();
        let mixer = AudioMixer::subscribe(&tap, timestamp_ns());
        let (pcm_tx, mut pcm_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<i16>>();
        let (capture, pump_thread) = match WasapiCaptureStream::start(pcm_tx) {
            Ok(stream) => {
                let tap_clone = Arc::clone(&tap);
                let handle = std::thread::Builder::new()
                    .name("skystrike-record-audio-pump".into())
                    .spawn(move || {
                        while let Some(chunk) = pcm_rx.blocking_recv() {
                            if !tap_clone.is_active() {
                                break;
                            }
                            tap_clone.try_push_mic(timestamp_ns(), &chunk);
                        }
                    })
                    .ok();
                (Some(stream), handle)
            }
            Err(err) => {
                tracing::warn!(error = %err, "record_audio_capture_unavailable");
                (None, None)
            }
        };
        Self {
            mixer: Mutex::new(mixer),
            tap,
            capture: Mutex::new(capture),
            pump_thread: Mutex::new(pump_thread),
        }
    }

    fn stop_producer(&self) {
        self.tap.unsubscribe();
        if let Some(mut stream) = self
            .capture
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            stream.stop();
        }
        if let Some(handle) = self
            .pump_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(all(windows, not(feature = "portable-backend")))]
impl Drop for VoiceMixerAudioSource {
    fn drop(&mut self) {
        self.stop_producer();
    }
}

#[cfg(all(windows, not(feature = "portable-backend")))]
impl RecordingAudioSource for VoiceMixerAudioSource {
    fn drain_chunks(
        &self,
        now_ns: u64,
        flushing: bool,
        protected_paused: bool,
    ) -> Vec<AudioPcmChunk> {
        let mut mixer = self.mixer.lock().unwrap_or_else(|e| e.into_inner());
        let privacy = if protected_paused {
            MixerPrivacyState::ProtectedPaused
        } else {
            MixerPrivacyState::Active
        };
        let mut chunks = Vec::new();
        mixer.drain_with_lookback(now_ns, flushing, privacy, |start_sample_48k, samples| {
            chunks.push(AudioPcmChunk {
                start_sample_48k,
                samples: samples.to_vec(),
            });
        });
        chunks
    }

    fn detach(&self) {
        self.stop_producer();
    }
}

fn inspect_recordings_dir(dir: &Path) -> (usize, u64, Option<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0, None);
    };
    let mut mp4_count = 0usize;
    let mut total_bytes = 0u64;
    let mut latest: Option<(std::time::SystemTime, String)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
        {
            total_bytes = total_bytes.saturating_add(meta.len());
            let is_mp4 = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));
            if is_mp4 {
                mp4_count += 1;
                let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                if latest.as_ref().is_none_or(|(prev, _)| mtime > *prev) {
                    latest = Some((mtime, path.display().to_string()));
                }
            }
        }
    }
    (mp4_count, total_bytes, latest.map(|(_, p)| p))
}

#[cfg(all(windows, not(feature = "portable-backend")))]
fn build_win_recording_settings(opts: &RecordCliOptions) -> RecordingSettings {
    RecordingSettings {
        output_dir: Some(
            opts.output_dir
                .clone()
                .unwrap_or_else(default_recordings_dir),
        ),
        include_hud: opts.include_hud,
        max_disk_mb: opts.max_disk_mb,
        fps: opts.fps.clamp(1, 120),
        prefer_hardware: opts.prefer_hardware,
        capture_audio: opts.capture_audio,
    }
}

/// Probes local recording backend readiness on the active host OS.
pub fn probe_recording_capabilities(opts: &RecordCliOptions) -> Value {
    let output_dir = opts
        .output_dir
        .clone()
        .unwrap_or_else(default_recordings_dir);
    #[cfg(all(windows, not(feature = "portable-backend")))]
    {
        let settings = build_win_recording_settings(opts);
        let backend = WinMp4RecordingBackend::default();
        match backend.probe(&settings) {
            Ok(encoder) => json!({
                "ready": true,
                "platform": PlatformKind::host_default().as_str(),
                "backend": "windows_media_foundation",
                "encoder": encoder,
                "audio_mixer_rate_hz": MIX_RATE_HZ,
                "protected_pause_black_keyframe": true,
                "protected_pause_silence_zeroing": true,
                "include_hud": settings.include_hud,
                "fps": settings.fps,
                "output_dir": output_dir.display().to_string(),
            }),
            Err(err) => json!({
                "ready": false,
                "platform": PlatformKind::host_default().as_str(),
                "backend": "windows_media_foundation",
                "error_code": err.code,
                "error": err.detail,
                "audio_mixer_rate_hz": MIX_RATE_HZ,
                "output_dir": output_dir.display().to_string(),
            }),
        }
    }
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        #[cfg(target_os = "linux")]
        let caps = skystrike_core::linux_backend::LinuxBackend::detect_live(
            skystrike_core::linux_backend::LinuxBackendConfig::default(),
        )
        .capabilities();
        #[cfg(target_os = "macos")]
        let caps = skystrike_core::macos_backend::MacOsBackend::detect_live().capabilities();
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let caps = skystrike_core::desktop_backend::HeadlessBackend::default().capabilities();

        json!({
            "ready": caps.screen_recording,
            "platform": PlatformKind::host_default().as_str(),
            "backend": "desktop_backend_recording",
            "encoder": if caps.screen_recording { "native_platform_recorder" } else { "unavailable" },
            "audio_mixer_rate_hz": MIX_RATE_HZ,
            "protected_pause_black_keyframe": true,
            "protected_pause_silence_zeroing": true,
            "include_hud": opts.include_hud,
            "fps": opts.fps.clamp(1, 120),
            "prefer_hardware": opts.prefer_hardware,
            "max_disk_mb": opts.max_disk_mb,
            "output_dir": output_dir.display().to_string(),
        })
    }
}

/// CLI entrypoint for `skystrike-cli record {probe, status, start, stop}`.
pub async fn run_record(
    action: RecordAction,
    opts: &RecordCliOptions,
    json_mode: bool,
) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let output_dir = opts
        .output_dir
        .clone()
        .unwrap_or_else(default_recordings_dir);

    match action {
        RecordAction::Probe => {
            let probe = probe_recording_capabilities(opts);
            let ready = probe["ready"].as_bool().unwrap_or(false);
            let _ = sink.emit(&probe, || {
                format!(
                    "SkyStrike record probe: ready={} backend={} encoder={} audio={}Hz",
                    ready,
                    probe["backend"].as_str().unwrap_or("unknown"),
                    probe["encoder"].as_str().unwrap_or("unavailable"),
                    MIX_RATE_HZ,
                )
            });
            if ready {
                ExitStatusCode::Ok
            } else {
                ExitStatusCode::Unavailable
            }
        }
        RecordAction::Status => {
            let (mp4_count, total_bytes, latest_file) = inspect_recordings_dir(&output_dir);
            let probe = probe_recording_capabilities(opts);
            let payload = json!({
                "state": "idle",
                "output_dir": output_dir.display().to_string(),
                "directory_exists": output_dir.is_dir(),
                "mp4_file_count": mp4_count,
                "total_bytes": total_bytes,
                "latest_file": latest_file,
                "probe": probe,
            });
            let _ = sink.emit(&payload, || {
                format!(
                    "SkyStrike record status: state=idle dir={} files={} ({:.2} MiB)",
                    output_dir.display(),
                    mp4_count,
                    (total_bytes as f64) / (1024.0 * 1024.0),
                )
            });
            ExitStatusCode::Ok
        }
        RecordAction::Stop => {
            let payload = json!({
                "state": "idle",
                "stopped": true,
                "detail": "No active foreground CLI recording session; use 'skystrike-cli attach --once /stop' to stop a running desktop session.",
            });
            let _ = sink.emit(&payload, || {
                "SkyStrike record stop: idle (no active CLI recording)".into()
            });
            ExitStatusCode::Ok
        }
        RecordAction::Start {
            duration_secs,
            protected_pause,
        } => {
            let clamped_secs = duration_secs.clamp(1, 3600);
            #[cfg(all(windows, not(feature = "portable-backend")))]
            {
                let settings = build_win_recording_settings(opts);
                let audio: Option<Arc<dyn RecordingAudioSource>> = if settings.capture_audio {
                    Some(Arc::new(VoiceMixerAudioSource::new()))
                } else {
                    None
                };
                let controller = RecordingController::new(settings, None, audio);
                let started = Instant::now();
                match controller.start().await {
                    Ok(active_status) => {
                        if protected_pause {
                            controller.set_protected_paused(true);
                        }
                        tokio::time::sleep(Duration::from_secs(clamped_secs)).await;
                        match controller.stop().await {
                            Ok(final_status) => {
                                let payload = json!({
                                    "status": "ok",
                                    "started_state": active_status.state,
                                    "final_state": final_status.state,
                                    "protected_pause_exercised": protected_pause,
                                    "elapsed_ms": started.elapsed().as_millis() as u64,
                                    "last_file": final_status.last_file,
                                    "encoder": final_status.encoder,
                                    "has_audio": final_status.has_audio,
                                    "include_hud": final_status.include_hud,
                                });
                                let _ = sink.emit(&payload, || {
                                    format!(
                                        "SkyStrike recording saved: {} (encoder={})",
                                        final_status.last_file.as_deref().unwrap_or("<none>"),
                                        final_status.encoder.as_deref().unwrap_or("unknown"),
                                    )
                                });
                                ExitStatusCode::Ok
                            }
                            Err(err) => {
                                let payload = json!({
                                    "status": "error",
                                    "error_code": err.code,
                                    "error": err.detail,
                                });
                                let _ = sink.emit(&payload, || {
                                    format!("SkyStrike recording stop failed: {err}")
                                });
                                ExitStatusCode::Runtime
                            }
                        }
                    }
                    Err(err) => {
                        let payload = json!({
                            "status": "error",
                            "error_code": err.code,
                            "error": err.detail,
                        });
                        let _ = sink.emit(&payload, || {
                            format!("SkyStrike recording start failed: {err}")
                        });
                        ExitStatusCode::Unavailable
                    }
                }
            }
            #[cfg(any(not(windows), feature = "portable-backend"))]
            {
                let profile = RecordingProfile {
                    output_path: output_dir.join("skystrike-recording.mp4"),
                    fps: opts.fps.clamp(1, 120) as u8,
                    width: 1920,
                    height: 1080,
                    include_audio: opts.capture_audio,
                    protected_blackout_enabled: true,
                };
                #[cfg(target_os = "linux")]
                let mut backend = skystrike_core::linux_backend::LinuxBackend::detect_live(
                    skystrike_core::linux_backend::LinuxBackendConfig::default(),
                );
                #[cfg(target_os = "macos")]
                let mut backend = skystrike_core::macos_backend::MacOsBackend::detect_live();
                #[cfg(not(any(target_os = "linux", target_os = "macos")))]
                let mut backend = skystrike_core::desktop_backend::HeadlessBackend::default();

                match backend.recording_start(&profile) {
                    Ok(handle) => {
                        if protected_pause {
                            let _ = backend.recording_set_protected(handle, true);
                        }
                        tokio::time::sleep(Duration::from_secs(clamped_secs)).await;
                        match backend.recording_stop(handle) {
                            Ok(state) if profile.output_path.is_file() => {
                                let payload = json!({
                                    "status": "ok",
                                    "platform": PlatformKind::host_default().as_str(),
                                    "protected_pause_exercised": protected_pause,
                                    "final_state": state,
                                    "output_path": profile.output_path.display().to_string(),
                                });
                                let _ = sink.emit(&payload, || {
                                    format!(
                                        "SkyStrike recording finished ({}): {:?}",
                                        PlatformKind::host_default(),
                                        state
                                    )
                                });
                                ExitStatusCode::Ok
                            }
                            Ok(_) => {
                                let payload = json!({
                                    "status": "error",
                                    "error": "native recording backend stopped without writing an output MP4 file",
                                    "output_path": profile.output_path.display().to_string(),
                                });
                                let _ = sink.emit(&payload, || {
                                    "SkyStrike recording failed: no MP4 output file was written"
                                        .into()
                                });
                                ExitStatusCode::Unavailable
                            }
                            Err(err) => {
                                let payload = json!({
                                    "status": "error",
                                    "error": err.to_string(),
                                });
                                let _ = sink.emit(&payload, || {
                                    format!("SkyStrike recording stop failed: {err}")
                                });
                                ExitStatusCode::Runtime
                            }
                        }
                    }
                    Err(err) => {
                        let payload = json!({
                            "status": "error",
                            "error": err.to_string(),
                        });
                        let _ = sink.emit(&payload, || {
                            format!("SkyStrike recording start failed: {err}")
                        });
                        ExitStatusCode::Unavailable
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave D Diagnostic Section for `skystrike-cli doctor --json`
// ============================================================================

fn host_service_backend_kind() -> ServiceBackendKind {
    #[cfg(target_os = "windows")]
    {
        ServiceBackendKind::WindowsTaskScheduler
    }
    #[cfg(target_os = "linux")]
    {
        ServiceBackendKind::SystemdUser
    }
    #[cfg(target_os = "macos")]
    {
        ServiceBackendKind::Launchd
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        ServiceBackendKind::SystemdUser
    }
}

/// Builds the Wave D section included in `skystrike-cli doctor --json`.
pub fn wave_d_doctor_section() -> Value {
    use skystrike_core::desktop_backend::{
        AtSpiReadiness, DisplayProbe, WaylandReachability, X11Reachability,
    };
    let display = DisplayProbe::probe_current();
    let platform = PlatformKind::host_default();
    let tray_backend = match platform {
        PlatformKind::Windows => "win32_shell_notify_icon",
        PlatformKind::LinuxX11 | PlatformKind::LinuxWayland => "linux_status_notifier_item",
        PlatformKind::MacOs => "macos_nsstatusitem",
        PlatformKind::Headless => "noop_tray_host",
    };
    let recording_probe = probe_recording_capabilities(&RecordCliOptions::default());
    json!({
        "platform": platform.as_str(),
        "os_service_backend": host_service_backend_kind(),
        "display_probe":{
           "platform":display.platform.as_str(),
           "windows_native_runtime":cfg!(all(windows,not(feature="portable-backend"))),
           "x11_local":matches!(display.x11,X11Reachability::ReachableLocal{..}),
           "wayland_local":matches!(display.wayland,WaylandReachability::Reachable{..}),
           "at_spi_ready":matches!(display.at_spi,AtSpiReadiness::Ready{..}),
           "capture_environment":display.can_capture,
           "input_environment":display.can_inject_input,
           "wayland_opt_in":display.wayland_virtual_input_opt_in,
           "warning_count":display.warnings.len(),
           "remediation":display.remediation
        },
        "tray_backend": tray_backend,
        "i18n_locale_count": Locale::ALL.len(),
        "i18n_locales": Locale::ALL.iter().map(|l| l.bcp47()).collect::<Vec<_>>(),
        "smart_turn_cpu_budget_ms": SMART_TURN_BUDGET.as_millis() as u64,
        "audio_mixer_rate_hz": MIX_RATE_HZ,
        "skyproto_zpalette_rle": true,
        "skyproto_copyrect": true,
        "skyproto_mtls_spki_pinning": true,
        "studio_hud_theme": "spotify_matte_neutral_dark_strike_orange",
        "recording": recording_probe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use skyproto::pipe::{OverlappedPipeServer, decode_control_request, encode_control_response};
    use std::io::Cursor;

    #[test]
    fn attach_command_parser_accepts_all_required_slash_commands_and_rejects_invalid() {
        assert_eq!(
            AttachCommand::parse("/pause").unwrap(),
            AttachCommand::Pause
        );
        assert_eq!(
            AttachCommand::parse("  /RESUME ").unwrap(),
            AttachCommand::Resume
        );
        assert_eq!(AttachCommand::parse("/stop").unwrap(), AttachCommand::Stop);
        assert_eq!(
            AttachCommand::parse("/status").unwrap(),
            AttachCommand::Status
        );
        assert_eq!(AttachCommand::parse("/quit").unwrap(), AttachCommand::Quit);
        assert!(AttachCommand::parse("/unknown").is_err());
        assert!(AttachCommand::parse("   ").is_err());
    }

    #[test]
    fn attach_console_executes_pause_resume_stop_quit_sequence_locally() {
        let script = "/status\n/pause\n/resume\n/stop\n/quit\n/pause\n";
        let results =
            run_attach_with_reader(&AttachCliOptions::default(), Cursor::new(script.as_bytes()))
                .unwrap();
        assert_eq!(results.len(), 5, "/quit must halt processing immediately");
        assert_eq!(results[0].command, "/status");
        assert_eq!(results[1].state, "paused");
        assert!(results[1].paused);
        assert_eq!(results[2].state, "running");
        assert!(!results[2].paused);
        assert_eq!(results[3].state, "stopped");
        assert!(results[4].quit);
    }

    #[test]
    fn attach_console_exchanges_real_skyproto_control_messages_over_pipe() {
        let pipe = format!(
            r"\\.\pipe\skystrike-attach-test-{}-{}",
            std::process::id(),
            skystrike_voice::mixer::timestamp_ns() % 100_000
        );
        let mut server = OverlappedPipeServer::create(&pipe).unwrap();
        let server_thread = std::thread::spawn(move || {
            server.wait_for_client(2_000).unwrap();
            for expected_paused in [true, false, true] {
                let raw = server.read_message(2_000).unwrap();
                let req = decode_control_request(&raw[4..]).unwrap();
                let (state, paused) = match req {
                    ControlRequest::Pause => ("paused", true),
                    ControlRequest::Resume => ("running", false),
                    ControlRequest::Stop => ("stopped", true),
                    other => panic!("unexpected attach control request: {other:?}"),
                };
                assert_eq!(paused, expected_paused);
                let reply = encode_control_response(&ControlResponse::StatusReport {
                    state: state.into(),
                    paused,
                })
                .unwrap();
                server.write_message(&reply, 2_000).unwrap();
            }
            server.disconnect();
        });

        let opts = AttachCliOptions {
            endpoint: Some(pipe),
            once: None,
            timeout_ms: 2_000,
            shutdown_host: false,
        };
        let results = run_attach_with_reader(
            &opts,
            Cursor::new(b"/pause\n/resume\n/stop\n/quit\n".as_slice()),
        )
        .unwrap();
        server_thread.join().unwrap();

        assert_eq!(results.len(), 4);
        assert_eq!(results[0].state, "paused");
        assert_eq!(results[1].state, "running");
        assert_eq!(results[2].state, "stopped");
        assert!(results[3].quit);
    }

    #[test]
    fn record_probe_and_wave_d_doctor_section_report_valid_json() {
        let probe = probe_recording_capabilities(&RecordCliOptions::default());
        assert_eq!(probe["audio_mixer_rate_hz"], MIX_RATE_HZ);
        assert_eq!(probe["protected_pause_black_keyframe"], true);
        assert_eq!(probe["protected_pause_silence_zeroing"], true);

        let wave_d = wave_d_doctor_section();
        assert_eq!(wave_d["i18n_locale_count"], 9);
        assert_eq!(wave_d["smart_turn_cpu_budget_ms"], 15);
        assert_eq!(wave_d["skyproto_zpalette_rle"], true);
        assert_eq!(wave_d["skyproto_mtls_spki_pinning"], true);
    }
}
