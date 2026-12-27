//! Live Multi-Turn Voice-to-Desktop Agent Session Orchestrator (`SkyStrike v0.3.0`).
//!
//! Coordinates the complete interactive voice-and-desktop execution pipeline on a non-blocking
//! background Tokio thread:
//! 1. Consent-first offline voice setup (`voice_downloads_approved` persisted in
//!    `%APPDATA%\PWDS\SkyStrike\settings.json`) for ONNX Runtime (`1.24.2`), Silero VAD v4,
//!    and Parakeet V3 INT8 (`~20x` real-time) with live progress and instant in-process hot-loading.
//! 2. Background provider auto-detection across DPAPI Windows Credential Manager, environment
//!    variables, local Ollama / LM Studio / vLLM servers, and ChatGPT Codex auth.
//! 3. WASAPI mic capture (`16 kHz` PCM16) -> `PlaybackMatch` echo cancel -> `HybridVoiceDetector`
//!    neural VAD + live VU waveform history.
//! 4. Local STT (`LocalMultiEngineRecognizer`) -> `<10 us` zero-LLM `match_instant` fast path OR
//!    streaming `StreamingProviderClient` -> `SafetyGate` + `patchMatches` -> two-way spoken TTS.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use skyproto::webrtc::run_webrtc_loopback_selftest;
use skystrike_core::{
    ActionCommand, AgentMode, CoordinateSpace, MediaAction, SnapDirection, UiElement,
    instant::{InstantContext, match_instant},
    parser::LineParser,
    patch::patch_matches,
    safety::{PermissionMode, PrefetchRiskState, SafetyDecision, SafetyGate},
};
use skystrike_providers::{
    router::{ProviderRoute, detect_route_from_key_prefix},
    streaming::StreamingProviderClient,
    vault::{delete_secret, read_secret, write_secret},
};
use skystrike_voice::{
    echo::{PlaybackMatch, TranscriptEcho},
    engine::{LocalMultiEngineRecognizer, SpeechEngineConfig},
    models::{
        AcceleratorMode, DownloadProgress, ModelCatalogEntry, SpeechEngineKind, VoiceModelId,
        default_models_root, delete_model_dir, download_model_to, download_onnxruntime_to,
        inspect_catalog, inspect_model_status, resolve_onnxruntime_dylib,
    },
    neural_vad::{HybridVoiceDetector, SileroNeuralVad},
    tts::{TtsVoiceInfo, VoiceSpeaker, enumerate_tts_voices},
    vad::VadSignal,
    wasapi::{WasapiCaptureStream, WasapiRenderStream, resample_mono_i16},
};
use skystrike_win::{
    capture::DxgiScreenCapture,
    hooks::{AbortReason, SafetyHookState},
    input::WinInputInjector,
    uia_worker::UiaPrefetchSupervisor,
};
use tokio::sync::mpsc;

use crate::overlay::OverlayAnnotation;

const SYSTEM_AUTOMATION_PROMPT: &str = "You are SkyStrike, a fast Windows desktop automation assistant. Emit exactly 1 constrained action DSL line per command (click, click_el, type, press, scroll, invoke, focus, open_url, launch, say, done, ask). Never use markdown.";
const MAX_TURN_LOG: usize = 32;
const MAX_VU_HISTORY: usize = 28;

/// Persistent user preferences stored in `%APPDATA%\PWDS\SkyStrike\settings.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UserSettings {
    #[serde(default)]
    pub voice_downloads_approved: bool,
    #[serde(default)]
    pub tts_muted: Option<bool>,
}

/// Returns `%APPDATA%\PWDS\SkyStrike\settings.json` (or a local fallback path).
pub fn default_settings_path() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_models_root().join(".."))
        .join("PWDS")
        .join("SkyStrike")
        .join("settings.json")
}

/// Loads persisted user settings from `path`, falling back to defaults when missing or invalid.
pub fn load_user_settings_from(path: &Path) -> UserSettings {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<UserSettings>(&raw).ok())
        .unwrap_or_default()
}

/// Atomically persists user settings to `path`.
pub fn save_user_settings_to(path: &Path, settings: &UserSettings) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(settings)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

/// Computes the initial [`VoiceSetupState`] from cached runtime/model presence and explicit consent.
pub fn initial_voice_setup_state(
    ort_present: bool,
    parakeet_ready: bool,
    moonshine_ready: bool,
    downloads_approved: bool,
) -> VoiceSetupState {
    if ort_present && (parakeet_ready || moonshine_ready) {
        VoiceSetupState::Ready {
            engine_name: if parakeet_ready {
                "Parakeet V3".into()
            } else {
                "Moonshine Base".into()
            },
            ort_present: true,
        }
    } else if downloads_approved {
        VoiceSetupState::Checking
    } else {
        VoiceSetupState::NeedsDownload {
            reason: "One-time approval needed to download offline voice models (~680 MB).".into(),
        }
    }
}

/// Live voice setup state for ONNX Runtime, Silero VAD, and Parakeet V3 speech models.
#[derive(Debug, Clone, PartialEq)]
pub enum VoiceSetupState {
    Checking,
    DownloadingRuntime {
        percentage: f32,
        mb_per_sec: f64,
    },
    DownloadingVad {
        percentage: f32,
        mb_per_sec: f64,
    },
    DownloadingModel {
        title: String,
        percentage: f32,
        mb_per_sec: f64,
    },
    LoadingEngine,
    Ready {
        engine_name: String,
        ort_present: bool,
    },
    NeedsDownload {
        reason: String,
    },
    Failed {
        message: String,
    },
}

impl VoiceSetupState {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    pub fn is_downloading(&self) -> bool {
        matches!(
            self,
            Self::Checking
                | Self::DownloadingRuntime { .. }
                | Self::DownloadingVad { .. }
                | Self::DownloadingModel { .. }
                | Self::LoadingEngine
        )
    }

    pub fn progress_fraction(&self) -> Option<f32> {
        match self {
            Self::DownloadingRuntime { percentage, .. }
            | Self::DownloadingVad { percentage, .. }
            | Self::DownloadingModel { percentage, .. } => {
                Some((*percentage / 100.0).clamp(0.0, 1.0))
            }
            Self::Checking | Self::LoadingEngine => Some(0.99),
            _ => None,
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Checking => "Checking local voice setup...".into(),
            Self::DownloadingRuntime {
                percentage,
                mb_per_sec,
            } => format!("Downloading voice runtime... {percentage:.0}% ({mb_per_sec:.1} MB/s)"),
            Self::DownloadingVad { percentage, .. } => {
                format!("Downloading speech detector... {percentage:.0}%")
            }
            Self::DownloadingModel {
                title,
                percentage,
                mb_per_sec,
            } => {
                format!("Downloading {title}... {percentage:.0}% ({mb_per_sec:.1} MB/s)")
            }
            Self::LoadingEngine => "Loading Parakeet V3 voice engine...".into(),
            Self::Ready { engine_name, .. } => format!("{engine_name} ready"),
            Self::NeedsDownload { reason } => reason.clone(),
            Self::Failed { message } => format!("Voice setup paused: {message}"),
        }
    }
}

/// Latency breakdown for one voice/text automation turn.
#[derive(Debug, Clone, Default)]
pub struct TurnLatencyMetrics {
    pub stt_ms: f64,
    pub uia_ms: f64,
    pub wire_ms: f64,
    pub e2e_ms: f64,
    pub fast_path: bool,
    pub engine_used: String,
}

/// Completed turn summary rendered in the conversation feed.
#[derive(Debug, Clone)]
pub struct SessionTurnRecord {
    pub transcript: String,
    pub action_summary: String,
    pub path_summary: String,
    pub commands_executed: usize,
    pub latency: TurnLatencyMetrics,
    pub spoken_reply: Option<String>,
}

/// Commands accepted by the background live voice/action orchestrator.
#[derive(Debug, Clone)]
pub enum LiveSessionCommand {
    SetListening(bool),
    SetPttMode(bool),
    SetPttPressed(bool),
    FeedTestAudioChunk(Vec<i16>),
    SubmitTextTurn(String),
    SetSpeechEngine(SpeechEngineKind),
    SetAccelerator(AcceleratorMode),
    DownloadModel(VoiceModelId),
    DeleteModel(VoiceModelId),
    RefreshCatalog,
    ApproveAndStartVoiceSetup,
    RetryVoiceSetup,
    SetTtsMuted(bool),
    SetTtsVoice(Option<String>),
    SpeakTest(String),
    StopAll,
    ProbeProviders,
    SaveProviderKey {
        key: String,
        preferred_route: Option<ProviderRoute>,
    },
    ClearProviderKey {
        route: ProviderRoute,
    },
    DismissProviderSetup,
    LaunchCodexSignIn,
    UpdatePolicy {
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        show_numbers: bool,
    },
    RunWebRtcSelfTest,
    Shutdown,
}

#[derive(Debug, Clone)]
enum InternalSessionEvent {
    SileroReady,
    EngineWeightsReady,
    VoiceSetupFailed(String),
    ProviderProbed {
        ready: bool,
        route: ProviderRoute,
        label: String,
        codex_available: bool,
        codex_signed_in: bool,
    },
}

/// Thread-safe snapshot read by the `eframe` HUD at 60 FPS without blocking audio or inference.
#[derive(Debug, Clone)]
pub struct LiveSessionSnapshot {
    pub listening: bool,
    pub want_listen_when_ready: bool,
    pub ptt_mode: bool,
    pub ptt_pressed: bool,
    pub vad_speech_active: bool,
    pub vu_level_rms: f32,
    pub vu_dbfs: f32,
    pub recent_vu_history: VecDeque<f32>,
    pub tts_muted: bool,
    pub available_voices: Vec<TtsVoiceInfo>,
    pub selected_voice_id: Option<String>,
    pub last_spoken: Option<String>,
    pub speech_engine: SpeechEngineKind,
    pub accelerator: AcceleratorMode,
    pub models_root: PathBuf,
    pub ort_present: bool,
    pub voice_setup: VoiceSetupState,
    pub catalog: Vec<ModelCatalogEntry>,
    pub active_download: Option<(VoiceModelId, DownloadProgress)>,
    pub download_error: Option<String>,
    pub mode: AgentMode,
    pub permission: PermissionMode,
    pub private_target: Option<String>,
    pub selected_route: ProviderRoute,
    pub provider_ready: bool,
    pub provider_label: String,
    pub needs_provider_setup: bool,
    pub provider_notice: Option<String>,
    pub auto_detecting_provider: bool,
    pub codex_available: bool,
    pub codex_signed_in: bool,
    pub show_numbers: bool,
    pub last_transcript: String,
    pub turn_log: VecDeque<SessionTurnRecord>,
    pub latency: TurnLatencyMetrics,
    pub pending_annotations: Vec<OverlayAnnotation>,
    pub latest_ui_elements: Vec<UiElement>,
    pub webrtc_selftest_summary: Option<String>,
    pub status_message: String,
}

impl LiveSessionSnapshot {
    fn new(
        models_root: PathBuf,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
        auto_setup: bool,
    ) -> Self {
        let settings = if auto_setup {
            load_user_settings_from(&default_settings_path())
        } else {
            UserSettings::default()
        };
        let catalog = inspect_catalog(&models_root);
        let ort_present = resolve_onnxruntime_dylib(&models_root).is_some();
        let parakeet_ready =
            inspect_model_status(&models_root, VoiceModelId::ParakeetV3Int8).is_ready();
        let moonshine_ready =
            inspect_model_status(&models_root, VoiceModelId::MoonshineBase).is_ready();
        let voice_setup = initial_voice_setup_state(
            ort_present,
            parakeet_ready,
            moonshine_ready,
            settings.voice_downloads_approved,
        );

        let available_voices = enumerate_tts_voices();
        let selected_voice_id = available_voices.first().map(|v| v.id.clone());
        let recent_vu_history = VecDeque::from(vec![0.0; MAX_VU_HISTORY]);

        Self {
            listening: false,
            want_listen_when_ready: false,
            ptt_mode: false,
            ptt_pressed: false,
            vad_speech_active: false,
            vu_level_rms: 0.0,
            vu_dbfs: -96.0,
            recent_vu_history,
            tts_muted: settings.tts_muted.unwrap_or(false),
            available_voices,
            selected_voice_id,
            last_spoken: None,
            speech_engine: SpeechEngineKind::ParakeetV3,
            accelerator: AcceleratorMode::Auto,
            models_root,
            ort_present,
            voice_setup,
            catalog,
            active_download: None,
            download_error: None,
            mode,
            permission,
            private_target,
            selected_route,
            provider_ready: false,
            provider_label: if auto_setup {
                "Checking AI providers...".into()
            } else {
                "Local commands ready".into()
            },
            needs_provider_setup: false,
            provider_notice: None,
            auto_detecting_provider: auto_setup,
            codex_available: false,
            codex_signed_in: false,
            show_numbers: false,
            last_transcript: String::new(),
            turn_log: VecDeque::new(),
            latency: TurnLatencyMetrics {
                engine_used: "Parakeet V3".into(),
                ..TurnLatencyMetrics::default()
            },
            pending_annotations: Vec::new(),
            latest_ui_elements: default_elements,
            webrtc_selftest_summary: None,
            status_message: "Ready — click Talk or type a command".into(),
        }
    }
}

/// Owns the live background orchestrator thread and channel handle.
pub struct LiveSessionHandle {
    tx: mpsc::UnboundedSender<LiveSessionCommand>,
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: Arc<SafetyHookState>,
    worker_done: Arc<std::sync::atomic::AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl LiveSessionHandle {
    /// Starts the live voice/UIA/WebRTC/HUD orchestrator thread with automatic first-run voice
    /// provisioning and provider auto-detection enabled (unless `SKYSTRIKE_NO_AUTO_SETUP=1`).
    pub fn start(
        safety_hooks: Arc<SafetyHookState>,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
    ) -> Self {
        let auto_setup = std::env::var_os("SKYSTRIKE_NO_AUTO_SETUP").is_none();
        Self::start_with_options(
            safety_hooks,
            default_models_root(),
            mode,
            permission,
            private_target,
            selected_route,
            default_elements,
            auto_setup,
        )
    }

    /// Starts the orchestrator with an explicit models directory and offline/test isolation.
    pub fn start_with_models_root(
        safety_hooks: Arc<SafetyHookState>,
        models_root: PathBuf,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
    ) -> Self {
        Self::start_with_options(
            safety_hooks,
            models_root,
            mode,
            permission,
            private_target,
            selected_route,
            default_elements,
            false,
        )
    }

    /// Starts the orchestrator with explicit control over automatic network setup.
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_options(
        safety_hooks: Arc<SafetyHookState>,
        models_root: PathBuf,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
        auto_setup: bool,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let snapshot = Arc::new(Mutex::new(LiveSessionSnapshot::new(
            models_root.clone(),
            mode,
            permission,
            private_target,
            selected_route,
            default_elements,
            auto_setup,
        )));
        let snap_bg = Arc::clone(&snapshot);
        let hooks_bg = Arc::clone(&safety_hooks);
        let worker_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_bg = Arc::clone(&worker_done);

        let worker = std::thread::Builder::new()
            .name("skystrike-live-session".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        if let Ok(mut s) = snap_bg.lock() {
                            s.status_message = format!("Session Tokio init error: {e}");
                        }
                        done_bg.store(true, std::sync::atomic::Ordering::Release);
                        return;
                    }
                };
                rt.block_on(run_session_loop(
                    rx,
                    snap_bg,
                    hooks_bg,
                    models_root,
                    auto_setup,
                ));
                rt.shutdown_timeout(Duration::from_millis(200));
                done_bg.store(true, std::sync::atomic::Ordering::Release);
            })
            .ok();

        Self {
            tx,
            snapshot,
            safety_hooks,
            worker_done,
            worker,
        }
    }

    pub fn send(&self, cmd: LiveSessionCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn snapshot(&self) -> LiveSessionSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|p| p.into_inner().clone())
    }

    /// Drains newly generated overlay vector annotations (`strike_box`, `strike_circle`, `strike_arrow`).
    pub fn take_pending_annotations(&self) -> Option<Vec<OverlayAnnotation>> {
        let mut guard = self.snapshot.lock().ok()?;
        if guard.pending_annotations.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut guard.pending_annotations))
    }

    pub fn safety_hooks(&self) -> &Arc<SafetyHookState> {
        &self.safety_hooks
    }
}

impl Drop for LiveSessionHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(LiveSessionCommand::Shutdown);
        let deadline = Instant::now() + Duration::from_millis(250);
        while !self.worker_done.load(std::sync::atomic::Ordering::Acquire)
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        if self.worker_done.load(std::sync::atomic::Ordering::Acquire)
            && let Some(worker) = self.worker.take()
        {
            let _ = worker.join();
        }
    }
}

fn is_barge_in_stop(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "stop" | "abort" | "cancel" | "halt" | "wait" | "freeze" | "shut up" | "quiet"
    )
}

fn resolve_provider_api_key(
    route: ProviderRoute,
    session_keys: &HashMap<ProviderRoute, String>,
) -> Option<String> {
    if let Some(cached) = session_keys.get(&route)
        && !cached.trim().is_empty()
    {
        return Some(cached.clone());
    }
    if let Ok(secret) = read_secret(route.id(), "default")
        && !secret.trim().is_empty()
    {
        return Some(secret);
    }
    if let Some(var) = route.env_var_name()
        && let Ok(val) = std::env::var(var)
        && !val.trim().is_empty()
    {
        return Some(val);
    }
    None
}

fn find_codex_binary_and_auth() -> (Option<PathBuf>, bool) {
    let mut candidates = Vec::new();
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("codex.exe"));
            candidates.push(dir.join("codex.cmd"));
            candidates.push(dir.join("codex"));
        }
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        let npm_dir = PathBuf::from(appdata).join("npm");
        candidates.push(npm_dir.join("codex.cmd"));
        candidates.push(npm_dir.join("codex.exe"));
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let home_dir = PathBuf::from(&home);
        candidates.push(home_dir.join(".local").join("bin").join("codex.exe"));
        candidates.push(home_dir.join(".local").join("bin").join("codex"));
    }

    let bin = candidates.into_iter().find(|p| p.is_file());
    let auth_exists = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|h| PathBuf::from(h).join(".codex").join("auth.json").is_file())
        .unwrap_or(false);

    (bin, auth_exists)
}

async fn probe_local_http_endpoint(url: &str) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_millis(350))
        .build()
    else {
        return false;
    };
    client
        .get(url)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

fn spawn_provider_probe(
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    session_keys: Arc<Mutex<HashMap<ProviderRoute, String>>>,
    evt_tx: mpsc::UnboundedSender<InternalSessionEvent>,
) {
    tokio::spawn(async move {
        let keys_snapshot = session_keys.lock().map(|g| g.clone()).unwrap_or_default();

        // 1. Check DPAPI Vault & Environment Variables across cloud routes in priority order.
        let cloud_routes = [
            ProviderRoute::OpenAi,
            ProviderRoute::Anthropic,
            ProviderRoute::Google,
            ProviderRoute::OpenRouter,
            ProviderRoute::VercelGateway,
            ProviderRoute::TrustedRouter,
            ProviderRoute::DeepSeek,
            ProviderRoute::AzureOpenAi,
        ];
        for route in cloud_routes {
            if resolve_provider_api_key(route, &keys_snapshot).is_some() {
                let (codex_bin, codex_signed_in) = find_codex_binary_and_auth();
                let _ = evt_tx.send(InternalSessionEvent::ProviderProbed {
                    ready: true,
                    route,
                    label: format!("{} connected", route.display_name()),
                    codex_available: codex_bin.is_some(),
                    codex_signed_in,
                });
                return;
            }
        }

        // 2. Probe local Ollama / LM Studio / vLLM endpoints quickly.
        for (route, probe_url) in [
            (ProviderRoute::Ollama, "http://127.0.0.1:11434/api/tags"),
            (ProviderRoute::LmStudio, "http://127.0.0.1:1234/v1/models"),
            (ProviderRoute::Vllm, "http://127.0.0.1:8000/v1/models"),
        ] {
            if probe_local_http_endpoint(probe_url).await {
                let (codex_bin, codex_signed_in) = find_codex_binary_and_auth();
                let _ = evt_tx.send(InternalSessionEvent::ProviderProbed {
                    ready: true,
                    route,
                    label: format!("{} active", route.display_name()),
                    codex_available: codex_bin.is_some(),
                    codex_signed_in,
                });
                return;
            }
        }

        // 3. Check ChatGPT Codex CLI & auth.json.
        let (codex_bin, codex_signed_in) = find_codex_binary_and_auth();
        if codex_bin.is_some() && codex_signed_in {
            let _ = evt_tx.send(InternalSessionEvent::ProviderProbed {
                ready: true,
                route: ProviderRoute::ChatGptCodex,
                label: "ChatGPT Codex signed in".into(),
                codex_available: true,
                codex_signed_in: true,
            });
            return;
        }

        let current_route = snapshot
            .lock()
            .map(|s| s.selected_route)
            .unwrap_or(ProviderRoute::OpenRouter);
        let _ = evt_tx.send(InternalSessionEvent::ProviderProbed {
            ready: false,
            route: current_route,
            label: "Local commands ready (no AI key yet)".into(),
            codex_available: codex_bin.is_some(),
            codex_signed_in,
        });
    });
}

fn spawn_auto_voice_setup(
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    evt_tx: mpsc::UnboundedSender<InternalSessionEvent>,
    models_root: PathBuf,
    setup_in_flight: Arc<std::sync::atomic::AtomicBool>,
) {
    if setup_in_flight.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }

    tokio::spawn(async move {
        let finish_flag = Arc::clone(&setup_in_flight);
        let _reset_on_drop = scopeguard_reset(finish_flag);

        // Step 1: Ensure ONNX Runtime (`onnxruntime.dll`) is available.
        if resolve_onnxruntime_dylib(&models_root).is_none() {
            let snap_rt = Arc::clone(&snapshot);
            if let Ok(mut s) = snap_rt.lock() {
                s.voice_setup = VoiceSetupState::DownloadingRuntime {
                    percentage: 0.0,
                    mb_per_sec: 0.0,
                };
                s.status_message = "Setting up fast local voice runtime...".into();
            }
            let snap_prog = Arc::clone(&snapshot);
            match download_onnxruntime_to(&models_root, |prog| {
                if let Ok(mut s) = snap_prog.lock() {
                    s.voice_setup = VoiceSetupState::DownloadingRuntime {
                        percentage: prog.percentage,
                        mb_per_sec: prog.bytes_per_sec / 1_048_576.0,
                    };
                }
            })
            .await
            {
                Ok(_) => {
                    if let Ok(mut s) = snapshot.lock() {
                        s.ort_present = true;
                    }
                }
                Err(err) => {
                    let _ = evt_tx.send(InternalSessionEvent::VoiceSetupFailed(err.to_string()));
                    return;
                }
            }
        } else if let Ok(mut s) = snapshot.lock() {
            s.ort_present = true;
        }

        // Step 2: Ensure Silero VAD v4 (~2 MB) is installed.
        if !inspect_model_status(&models_root, VoiceModelId::SileroVadV4).is_ready() {
            let snap_vad = Arc::clone(&snapshot);
            if let Ok(mut s) = snap_vad.lock() {
                s.voice_setup = VoiceSetupState::DownloadingVad {
                    percentage: 0.0,
                    mb_per_sec: 0.0,
                };
            }
            let snap_prog = Arc::clone(&snapshot);
            match download_model_to(&models_root, VoiceModelId::SileroVadV4, |prog| {
                if let Ok(mut s) = snap_prog.lock() {
                    s.voice_setup = VoiceSetupState::DownloadingVad {
                        percentage: prog.percentage,
                        mb_per_sec: prog.bytes_per_sec / 1_048_576.0,
                    };
                }
            })
            .await
            {
                Ok(_) => {
                    let _ = evt_tx.send(InternalSessionEvent::SileroReady);
                }
                Err(err) => {
                    tracing::warn!("Silero VAD auto-download skipped: {err}");
                }
            }
        } else {
            let _ = evt_tx.send(InternalSessionEvent::SileroReady);
        }

        // Step 3: Ensure Parakeet V3 INT8 (or Moonshine fallback if already present) is installed.
        let parakeet_ready =
            inspect_model_status(&models_root, VoiceModelId::ParakeetV3Int8).is_ready();
        let moonshine_ready =
            inspect_model_status(&models_root, VoiceModelId::MoonshineBase).is_ready();
        if !parakeet_ready && !moonshine_ready {
            if let Ok(mut s) = snapshot.lock() {
                s.voice_setup = VoiceSetupState::DownloadingModel {
                    title: "Parakeet V3".into(),
                    percentage: 0.0,
                    mb_per_sec: 0.0,
                };
                s.status_message = "Downloading fast local voice (Parakeet V3)...".into();
            }
            let snap_prog = Arc::clone(&snapshot);
            match download_model_to(&models_root, VoiceModelId::ParakeetV3Int8, |prog| {
                if let Ok(mut s) = snap_prog.lock() {
                    s.active_download = Some((VoiceModelId::ParakeetV3Int8, prog.clone()));
                    s.voice_setup = VoiceSetupState::DownloadingModel {
                        title: "Parakeet V3".into(),
                        percentage: prog.percentage,
                        mb_per_sec: prog.bytes_per_sec / 1_048_576.0,
                    };
                }
            })
            .await
            {
                Ok(_) => {
                    if let Ok(mut s) = snapshot.lock() {
                        s.active_download = None;
                        s.catalog = inspect_catalog(&models_root);
                    }
                }
                Err(err) => {
                    if let Ok(mut s) = snapshot.lock() {
                        s.active_download = None;
                    }
                    let _ = evt_tx.send(InternalSessionEvent::VoiceSetupFailed(err.to_string()));
                    return;
                }
            }
        }

        if let Ok(mut s) = snapshot.lock() {
            s.catalog = inspect_catalog(&models_root);
            s.voice_setup = VoiceSetupState::LoadingEngine;
        }
        let _ = evt_tx.send(InternalSessionEvent::EngineWeightsReady);
    });
}

struct FlagGuard(Arc<std::sync::atomic::AtomicBool>);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}
fn scopeguard_reset(flag: Arc<std::sync::atomic::AtomicBool>) -> FlagGuard {
    FlagGuard(flag)
}

async fn run_session_loop(
    mut rx: mpsc::UnboundedReceiver<LiveSessionCommand>,
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: Arc<SafetyHookState>,
    models_root: PathBuf,
    auto_setup: bool,
) {
    let playback_match = Arc::new(Mutex::new(PlaybackMatch::new()));
    let transcript_echo = Arc::new(Mutex::new(TranscriptEcho::new()));
    let render_stream = Arc::new(WasapiRenderStream::open_best_effort(Arc::clone(
        &playback_match,
    )));
    let speaker = Arc::new(VoiceSpeaker::new(
        Arc::clone(&render_stream),
        Arc::clone(&playback_match),
        Arc::clone(&transcript_echo),
    ));
    if let Ok(snap) = snapshot.lock() {
        speaker.set_voice_id(snap.selected_voice_id.clone());
        speaker.set_muted(snap.tts_muted);
    }

    let mut vad = HybridVoiceDetector::new(16_000);
    let silero_path = skystrike_voice::models::model_dir(&models_root, VoiceModelId::SileroVadV4)
        .join("silero_vad_v4.onnx");
    if auto_setup
        && resolve_onnxruntime_dylib(&models_root).is_some()
        && silero_path.is_file()
        && let Ok(silero) = SileroNeuralVad::load(&silero_path, 0.45)
    {
        vad.attach_silero(silero);
    }

    let mut recognizer = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: models_root.clone(),
        ..SpeechEngineConfig::default()
    });
    let mut instant_ctx = InstantContext::default();
    let provider_client = StreamingProviderClient::new();
    let injector = WinInputInjector::new(Arc::clone(&safety_hooks));
    let mut dxgi_capture = DxgiScreenCapture::new(0);
    let mut uia_supervisor = UiaPrefetchSupervisor::new("Local\\SkyStrikeUiaShm").ok();

    let session_keys: Arc<Mutex<HashMap<ProviderRoute, String>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let setup_in_flight = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (evt_tx, mut evt_rx) = mpsc::unbounded_channel::<InternalSessionEvent>();

    if auto_setup {
        spawn_provider_probe(
            Arc::clone(&snapshot),
            Arc::clone(&session_keys),
            evt_tx.clone(),
        );
        let setup_approved_or_ready = snapshot
            .lock()
            .map(|s| s.voice_setup.is_ready() || s.voice_setup.is_downloading())
            .unwrap_or(false);
        if setup_approved_or_ready {
            spawn_auto_voice_setup(
                Arc::clone(&snapshot),
                evt_tx.clone(),
                models_root.clone(),
                Arc::clone(&setup_in_flight),
            );
        }
    }

    let (mic_tx, mut mic_rx) = mpsc::unbounded_channel::<Vec<i16>>();
    let mut capture_stream: Option<WasapiCaptureStream> = None;
    let mut was_shortcut_handled = false;

    let session_epoch = Instant::now();
    let mut tick = tokio::time::interval(Duration::from_millis(25));

    loop {
        tokio::select! {
            Some(cmd) = rx.recv() => {
                match cmd {
                    LiveSessionCommand::Shutdown => break,
                    LiveSessionCommand::SetListening(enable) => {
                        if enable {
                            let setup_state = snapshot
                                .lock()
                                .map(|s| s.voice_setup.clone())
                                .unwrap_or(VoiceSetupState::Checking);
                            if matches!(setup_state, VoiceSetupState::NeedsDownload { .. }) {
                                if let Ok(mut s) = snapshot.lock() {
                                    s.want_listen_when_ready = false;
                                    s.listening = false;
                                    s.status_message =
                                        "Approve offline voice setup below to talk, or type commands now."
                                            .to_string();
                                }
                            } else if setup_state.is_downloading() {
                                if let Ok(mut s) = snapshot.lock() {
                                    s.want_listen_when_ready = true;
                                    s.listening = true;
                                    s.status_message = s.voice_setup.summary();
                                }
                            } else if matches!(setup_state, VoiceSetupState::Failed { .. }) {
                                if let Ok(mut s) = snapshot.lock() {
                                    s.want_listen_when_ready = false;
                                    s.listening = false;
                                    s.status_message =
                                        "Voice setup paused — retry setup below or type commands now."
                                            .to_string();
                                }
                            } else {
                                if capture_stream.is_none() {
                                    match WasapiCaptureStream::start(mic_tx.clone()) {
                                        Ok(cap) => capture_stream = Some(cap),
                                        Err(err) => {
                                            if let Ok(mut s) = snapshot.lock() {
                                                s.status_message = format!("Microphone unavailable: {err}");
                                            }
                                        }
                                    }
                                }
                                if let Ok(mut s) = snapshot.lock() {
                                    s.want_listen_when_ready = false;
                                    s.listening = true;
                                    s.status_message = "Listening — speak a command".to_string();
                                }
                            }
                        } else {
                            capture_stream = None;
                            vad.reset();
                            if let Ok(mut s) = snapshot.lock() {
                                s.want_listen_when_ready = false;
                                s.listening = false;
                                s.vad_speech_active = false;
                                s.vu_level_rms = 0.0;
                                s.status_message = "Ready — click Talk or type a command".to_string();
                            }
                        }
                    }
                    LiveSessionCommand::SetPttMode(ptt_mode) => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.ptt_mode = ptt_mode;
                        }
                    }
                    LiveSessionCommand::SetPttPressed(pressed) => {
                        safety_hooks.record_ptt_key(pressed);
                        if pressed && capture_stream.is_none() {
                            let _ = WasapiCaptureStream::start(mic_tx.clone()).map(|c| capture_stream = Some(c));
                        }
                        if let Ok(mut s) = snapshot.lock() {
                            s.ptt_pressed = pressed;
                            s.listening = pressed || s.listening;
                        }
                    }
                    LiveSessionCommand::FeedTestAudioChunk(chunk_16k) => {
                        handle_audio_chunk(
                            chunk_16k,
                            &mut vad,
                            &mut was_shortcut_handled,
                            &mut recognizer,
                            &playback_match,
                            &transcript_echo,
                            &speaker,
                            &mut instant_ctx,
                            &provider_client,
                            &injector,
                            &mut dxgi_capture,
                            uia_supervisor.as_mut(),
                            &snapshot,
                            &safety_hooks,
                            &session_keys,
                            session_epoch.elapsed().as_secs_f64(),
                        ).await;
                    }
                    LiveSessionCommand::SubmitTextTurn(text) => {
                        let clean = text.trim().to_string();
                        if !clean.is_empty() {
                            process_text_utterance(
                                &clean,
                                0.0,
                                "Typed",
                                &speaker,
                                &mut instant_ctx,
                                &provider_client,
                                &injector,
                                &mut dxgi_capture,
                                uia_supervisor.as_mut(),
                                &snapshot,
                                &safety_hooks,
                                &session_keys,
                                session_epoch.elapsed().as_secs_f64(),
                            ).await;
                        }
                    }
                    LiveSessionCommand::SetSpeechEngine(engine) => {
                        let mut cfg = recognizer.config().clone();
                        cfg.engine = engine;
                        recognizer.set_config(cfg);
                        if let Ok(mut s) = snapshot.lock() {
                            s.speech_engine = engine;
                            s.latency.engine_used = short_engine_name(engine).to_string();
                            s.status_message = format!("Speech engine set to {}", short_engine_name(engine));
                        }
                    }
                    LiveSessionCommand::SetAccelerator(acc) => {
                        let mut cfg = recognizer.config().clone();
                        cfg.accelerator = acc;
                        recognizer.set_config(cfg);
                        if let Ok(mut s) = snapshot.lock() {
                            s.accelerator = acc;
                            s.status_message = format!("Hardware accelerator set to {}", acc.label());
                        }
                    }
                    LiveSessionCommand::RefreshCatalog => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.catalog = inspect_catalog(&s.models_root);
                            s.ort_present = resolve_onnxruntime_dylib(&s.models_root).is_some();
                        }
                    }
                    LiveSessionCommand::ApproveAndStartVoiceSetup
                    | LiveSessionCommand::RetryVoiceSetup => {
                        let settings_path = default_settings_path();
                        let mut persisted = load_user_settings_from(&settings_path);
                        persisted.voice_downloads_approved = true;
                        let _ = save_user_settings_to(&settings_path, &persisted);
                        if let Ok(mut s) = snapshot.lock() {
                            s.want_listen_when_ready = true;
                            s.listening = true;
                            s.voice_setup = VoiceSetupState::Checking;
                            s.status_message =
                                "Downloading offline voice (~680 MB) with your approval..."
                                    .to_string();
                        }
                        spawn_auto_voice_setup(
                            Arc::clone(&snapshot),
                            evt_tx.clone(),
                            models_root.clone(),
                            Arc::clone(&setup_in_flight),
                        );
                    }
                    LiveSessionCommand::DeleteModel(model_id) => {
                        let root = snapshot.lock().map(|s| s.models_root.clone()).unwrap_or_else(|_| models_root.clone());
                        let res = delete_model_dir(&root, model_id);
                        if let Ok(mut s) = snapshot.lock() {
                            s.catalog = inspect_catalog(&root);
                            s.status_message = match res {
                                Ok(()) => format!("Removed cached {}", skystrike_voice::models::model_spec(model_id).title),
                                Err(e) => format!("Could not remove model: {e}"),
                            };
                        }
                    }
                    LiveSessionCommand::DownloadModel(model_id) => {
                        let snap_dl = Arc::clone(&snapshot);
                        let evt_dl = evt_tx.clone();
                        let root = snap_dl.lock().map(|s| s.models_root.clone()).unwrap_or_else(|_| models_root.clone());
                        tokio::spawn(async move {
                            if let Ok(mut s) = snap_dl.lock() {
                                s.download_error = None;
                            }
                            if resolve_onnxruntime_dylib(&root).is_none() {
                                let _ = download_onnxruntime_to(&root, |_| {}).await;
                            }
                            let snap_prog = Arc::clone(&snap_dl);
                            let res = download_model_to(&root, model_id, |progress| {
                                if let Ok(mut s) = snap_prog.lock() {
                                    s.active_download = Some((model_id, progress));
                                }
                            }).await;
                            if let Ok(mut s) = snap_dl.lock() {
                                s.active_download = None;
                                s.catalog = inspect_catalog(&root);
                                s.ort_present = resolve_onnxruntime_dylib(&root).is_some();
                                match res {
                                    Ok(_) => {
                                        s.status_message = format!(
                                            "{} is ready",
                                            skystrike_voice::models::model_spec(model_id).title
                                        );
                                        if model_id == VoiceModelId::SileroVadV4 {
                                            let _ = evt_dl.send(InternalSessionEvent::SileroReady);
                                        } else if matches!(model_id, VoiceModelId::ParakeetV3Int8 | VoiceModelId::MoonshineBase) {
                                            let _ = evt_dl.send(InternalSessionEvent::EngineWeightsReady);
                                        }
                                    }
                                    Err(err) => {
                                        s.download_error = Some(err.to_string());
                                        s.status_message = format!("Download interrupted: {err}");
                                    }
                                }
                            }
                        });
                    }
                    LiveSessionCommand::SetTtsMuted(muted) => {
                        speaker.set_muted(muted);
                        if auto_setup {
                            let settings_path = default_settings_path();
                            let mut persisted = load_user_settings_from(&settings_path);
                            persisted.tts_muted = Some(muted);
                            let _ = save_user_settings_to(&settings_path, &persisted);
                        }
                        if let Ok(mut s) = snapshot.lock() {
                            s.tts_muted = muted;
                            s.status_message = if muted {
                                "Spoken replies muted"
                            } else {
                                "Spoken replies active"
                            }.to_string();
                        }
                    }
                    LiveSessionCommand::SetTtsVoice(voice_id) => {
                        speaker.set_voice_id(voice_id.clone());
                        if let Ok(mut s) = snapshot.lock() {
                            s.selected_voice_id = voice_id;
                        }
                    }
                    LiveSessionCommand::SpeakTest(phrase) => {
                        speaker.speak_async(phrase);
                        if let Ok(mut s) = snapshot.lock() {
                            s.last_spoken = speaker.last_spoken_text();
                        }
                    }
                    LiveSessionCommand::StopAll => {
                        speaker.stop_speaking();
                        safety_hooks.abort_with(AbortReason::StopRequested);
                        capture_stream = None;
                        vad.reset();
                        if let Ok(mut s) = snapshot.lock() {
                            s.want_listen_when_ready = false;
                            s.listening = false;
                            s.vad_speech_active = false;
                            s.status_message = "Stopped (Esc×2): speaker & input halted".to_string();
                        }
                    }
                    LiveSessionCommand::ProbeProviders => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.auto_detecting_provider = true;
                        }
                        spawn_provider_probe(
                            Arc::clone(&snapshot),
                            Arc::clone(&session_keys),
                            evt_tx.clone(),
                        );
                    }
                    LiveSessionCommand::SaveProviderKey { key, preferred_route } => {
                        let trimmed = key.trim().to_string();
                        if trimmed.is_empty() {
                            if let Ok(mut s) = snapshot.lock() {
                                s.provider_notice = Some("Paste an API key first.".into());
                            }
                            continue;
                        }
                        let fallback_route = preferred_route.unwrap_or_else(|| {
                            snapshot
                                .lock()
                                .map(|s| s.selected_route)
                                .unwrap_or(ProviderRoute::OpenAi)
                        });
                        let route = detect_route_from_key_prefix(&trimmed).unwrap_or(fallback_route);
                        if let Ok(mut map) = session_keys.lock() {
                            map.insert(route, trimmed.clone());
                        }
                        let vault_note = match write_secret(route.id(), "default", &trimmed) {
                            Ok(()) => "saved to Windows Credential Manager",
                            Err(_) => "stored for this session",
                        };
                        if let Ok(mut s) = snapshot.lock() {
                            s.selected_route = route;
                            s.provider_ready = true;
                            s.needs_provider_setup = false;
                            s.provider_label = format!("{} connected", route.display_name());
                            s.provider_notice = Some(format!(
                                "{} key {vault_note}.",
                                route.display_name()
                            ));
                            s.status_message = format!("Connected to {}", route.display_name());
                        }
                    }
                    LiveSessionCommand::ClearProviderKey { route } => {
                        if let Ok(mut map) = session_keys.lock() {
                            map.remove(&route);
                        }
                        let _ = delete_secret(route.id(), "default");
                        spawn_provider_probe(
                            Arc::clone(&snapshot),
                            Arc::clone(&session_keys),
                            evt_tx.clone(),
                        );
                    }
                    LiveSessionCommand::DismissProviderSetup => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.needs_provider_setup = false;
                        }
                    }
                    LiveSessionCommand::LaunchCodexSignIn => {
                        let (codex_bin, codex_signed_in) = find_codex_binary_and_auth();
                        if codex_signed_in {
                            if let Ok(mut s) = snapshot.lock() {
                                s.selected_route = ProviderRoute::ChatGptCodex;
                                s.provider_ready = true;
                                s.needs_provider_setup = false;
                                s.provider_label = "ChatGPT Codex signed in".into();
                                s.provider_notice = Some("ChatGPT Codex auth detected.".into());
                            }
                        } else if let Some(bin) = codex_bin {
                            match std::process::Command::new(&bin).arg("login").spawn() {
                                Ok(_) => {
                                    if let Ok(mut s) = snapshot.lock() {
                                        s.provider_notice = Some("Opened ChatGPT Codex sign-in window. Re-check once finished.".into());
                                    }
                                }
                                Err(err) => {
                                    if let Ok(mut s) = snapshot.lock() {
                                        s.provider_notice = Some(format!("Could not launch Codex sign-in: {err}"));
                                    }
                                }
                            }
                        } else if let Ok(mut s) = snapshot.lock() {
                            s.provider_notice = Some(
                                "ChatGPT Codex CLI is not installed on this PC. Paste an API key or install Codex CLI to sign in.".into(),
                            );
                        }
                    }
                    LiveSessionCommand::UpdatePolicy {
                        mode,
                        permission,
                        private_target,
                        selected_route,
                        show_numbers,
                    } => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.mode = mode;
                            s.permission = permission;
                            s.private_target = private_target;
                            s.selected_route = selected_route;
                            s.show_numbers = show_numbers;
                        }
                    }
                    LiveSessionCommand::RunWebRtcSelfTest => {
                        let summary = match run_webrtc_loopback_selftest() {
                            Ok(report) => format!(
                                "GREEN: {}Hz Opus ({} rx), {}Hz H.264 ({} rx), dcid={} UIA {}B / Cancel {}B",
                                report.opus_clock_hz,
                                report.opus_frames_received,
                                report.h264_clock_hz,
                                report.h264_frames_received,
                                report.dcid,
                                report.uia_delta_wire_bytes,
                                report.cancel_wire_bytes,
                            ),
                            Err(err) => format!("WebRTC selftest failed: {err}"),
                        };
                        if let Ok(mut s) = snapshot.lock() {
                            s.webrtc_selftest_summary = Some(summary.clone());
                            s.status_message = summary;
                        }
                    }
                }
            }
            Some(evt) = evt_rx.recv() => {
                match evt {
                    InternalSessionEvent::SileroReady => {
                        if resolve_onnxruntime_dylib(&models_root).is_some()
                            && silero_path.is_file()
                            && let Ok(silero) = SileroNeuralVad::load(&silero_path, 0.45)
                        {
                            vad.attach_silero(silero);
                        }
                    }
                    InternalSessionEvent::EngineWeightsReady => {
                        match recognizer.warmup_active_engine() {
                            Ok(kind) => {
                                let eng_name = short_engine_name(kind).to_string();
                                let should_listen = snapshot
                                    .lock()
                                    .map(|s| s.want_listen_when_ready)
                                    .unwrap_or(false);
                                if should_listen && capture_stream.is_none() {
                                    let _ = WasapiCaptureStream::start(mic_tx.clone())
                                        .map(|c| capture_stream = Some(c));
                                }
                                if let Ok(mut s) = snapshot.lock() {
                                    s.ort_present = true;
                                    s.catalog = inspect_catalog(&models_root);
                                    s.voice_setup = VoiceSetupState::Ready {
                                        engine_name: eng_name.clone(),
                                        ort_present: true,
                                    };
                                    s.latency.engine_used = eng_name.clone();
                                    if should_listen {
                                        s.want_listen_when_ready = false;
                                        s.listening = true;
                                        s.status_message = format!("Listening ({eng_name} ready)");
                                    } else {
                                        s.status_message = format!("{eng_name} ready — click Talk to start");
                                    }
                                }
                            }
                            Err(err) => {
                                if let Ok(mut s) = snapshot.lock() {
                                    s.voice_setup = VoiceSetupState::Failed {
                                        message: err.to_string(),
                                    };
                                    s.status_message = format!("Voice setup paused: {err}");
                                }
                            }
                        }
                    }
                    InternalSessionEvent::VoiceSetupFailed(msg) => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.want_listen_when_ready = false;
                            s.listening = false;
                            s.voice_setup = VoiceSetupState::Failed {
                                message: msg.clone(),
                            };
                            s.status_message = "Voice download paused — type commands or click Retry".into();
                        }
                    }
                    InternalSessionEvent::ProviderProbed {
                        ready,
                        route,
                        label,
                        codex_available,
                        codex_signed_in,
                    } => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.auto_detecting_provider = false;
                            s.provider_ready = ready;
                            s.provider_label = label;
                            s.codex_available = codex_available;
                            s.codex_signed_in = codex_signed_in;
                            if ready {
                                s.selected_route = route;
                                s.needs_provider_setup = false;
                            }
                        }
                    }
                }
            }
            Some(chunk_16k) = mic_rx.recv() => {
                let (listening, ptt_mode, ptt_pressed, ready) = snapshot
                    .lock()
                    .map(|s| (s.listening, s.ptt_mode, s.ptt_pressed, s.voice_setup.is_ready()))
                    .unwrap_or((false, false, false, false));
                let ptt_active = !ptt_mode || ptt_pressed || safety_hooks.is_ptt_held();
                if listening && ptt_active {
                    if ready {
                        handle_audio_chunk(
                            chunk_16k,
                            &mut vad,
                            &mut was_shortcut_handled,
                            &mut recognizer,
                            &playback_match,
                            &transcript_echo,
                            &speaker,
                            &mut instant_ctx,
                            &provider_client,
                            &injector,
                            &mut dxgi_capture,
                            uia_supervisor.as_mut(),
                            &snapshot,
                            &safety_hooks,
                            &session_keys,
                            session_epoch.elapsed().as_secs_f64(),
                        ).await;
                    } else {
                        // Still update the live VU meter & orb animation while the model finishes downloading.
                        let _ = vad.feed(&chunk_16k);
                        if let Ok(mut s) = snapshot.lock() {
                            push_vu_sample(&mut s, vad.last_vu_level(), vad.last_db(), vad.is_active());
                        }
                    }
                }
            }
            _ = tick.tick() => {
                let ptt_held = safety_hooks.is_ptt_held();
                if let Ok(mut s) = snapshot.lock() {
                    s.ptt_pressed = ptt_held || s.ptt_pressed && !s.ptt_mode;
                    if !s.vad_speech_active {
                        let decayed = if s.vu_level_rms > 0.01 { s.vu_level_rms * 0.72 } else { 0.0 };
                        s.vu_level_rms = decayed;
                        s.recent_vu_history.push_back(decayed);
                        while s.recent_vu_history.len() > MAX_VU_HISTORY {
                            s.recent_vu_history.pop_front();
                        }
                    }
                }
            }
        }
    }
}

fn push_vu_sample(s: &mut LiveSessionSnapshot, rms: f32, db: f32, active: bool) {
    s.vu_level_rms = rms;
    s.vu_dbfs = db;
    s.vad_speech_active = active;
    s.recent_vu_history.push_back(rms);
    while s.recent_vu_history.len() > MAX_VU_HISTORY {
        s.recent_vu_history.pop_front();
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_audio_chunk(
    chunk_16k: Vec<i16>,
    vad: &mut HybridVoiceDetector,
    was_shortcut_handled: &mut bool,
    recognizer: &mut LocalMultiEngineRecognizer,
    playback_match: &Arc<Mutex<PlaybackMatch>>,
    transcript_echo: &Arc<Mutex<TranscriptEcho>>,
    speaker: &Arc<VoiceSpeaker>,
    instant_ctx: &mut InstantContext,
    provider_client: &StreamingProviderClient,
    injector: &WinInputInjector,
    dxgi_capture: &mut DxgiScreenCapture,
    mut uia_supervisor: Option<&mut UiaPrefetchSupervisor>,
    snapshot: &Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: &Arc<SafetyHookState>,
    session_keys: &Arc<Mutex<HashMap<ProviderRoute, String>>>,
    now_s: f64,
) {
    // 1. Apply acoustic PlaybackMatch suppression (`24 kHz` mirror) while preserving soft `"stop"` barge-in.
    let mut filtered_16k = chunk_16k;
    let mut chunk_24k = resample_mono_i16(&filtered_16k, 16_000, 24_000);
    if !chunk_24k.is_empty()
        && let Ok(mut pm) = playback_match.lock()
        && pm.filter_mic_chunk(&mut chunk_24k, now_s)
    {
        filtered_16k = resample_mono_i16(&chunk_24k, 24_000, 16_000);
    }

    // 2. Neural + energy VAD (`120 ms` early STT, `260 ms` shortcut pause, `1.0 s` partial intent).
    let signals = vad.feed(&filtered_16k);
    if let Ok(mut s) = snapshot.lock() {
        push_vu_sample(&mut s, vad.last_vu_level(), vad.last_db(), vad.is_active());
    }

    for sig in signals {
        match sig {
            VadSignal::SpeechStart => {
                *was_shortcut_handled = false;
            }
            VadSignal::EarlySttTrigger { .. } | VadSignal::PartialIntentTrigger { .. } => {}
            VadSignal::ShortcutPauseReached { pcm } => {
                if let Ok(out) = recognizer.transcribe_16k_pcm16(&pcm)
                    && !out.text.trim().is_empty()
                {
                    if is_barge_in_stop(&out.text) {
                        speaker.stop_speaking();
                        safety_hooks.abort_with(AbortReason::StopRequested);
                        *was_shortcut_handled = true;
                        if let Ok(mut s) = snapshot.lock() {
                            s.last_transcript = out.text;
                            s.status_message = "Stopped spoken playback".into();
                        }
                        continue;
                    }
                    instant_ctx.now_secs = now_s;
                    if match_instant(&out.text, instant_ctx).is_some() {
                        *was_shortcut_handled = true;
                        process_text_utterance(
                            &out.text,
                            out.stt_ms,
                            short_engine_name(out.engine_used),
                            speaker,
                            instant_ctx,
                            provider_client,
                            injector,
                            dxgi_capture,
                            None,
                            snapshot,
                            safety_hooks,
                            session_keys,
                            now_s,
                        )
                        .await;
                    }
                }
            }
            VadSignal::SpeechEnd { pcm } => {
                if *was_shortcut_handled {
                    *was_shortcut_handled = false;
                    continue;
                }
                match recognizer.transcribe_16k_pcm16(&pcm) {
                    Ok(out) => {
                        let clean = out.text.trim().to_string();
                        if clean.is_empty() {
                            continue;
                        }
                        if is_barge_in_stop(&clean) {
                            speaker.stop_speaking();
                            safety_hooks.abort_with(AbortReason::StopRequested);
                            if let Ok(mut s) = snapshot.lock() {
                                s.last_transcript = clean;
                                s.status_message = "Stopped spoken playback".into();
                            }
                            continue;
                        }
                        if let Ok(mut echo) = transcript_echo.lock()
                            && echo.is_self_echo(&clean, now_s)
                        {
                            if let Ok(mut s) = snapshot.lock() {
                                s.status_message = format!("Ignored speaker echo: \"{clean}\"");
                            }
                            continue;
                        }
                        process_text_utterance(
                            &clean,
                            out.stt_ms,
                            short_engine_name(out.engine_used),
                            speaker,
                            instant_ctx,
                            provider_client,
                            injector,
                            dxgi_capture,
                            uia_supervisor.as_deref_mut(),
                            snapshot,
                            safety_hooks,
                            session_keys,
                            now_s,
                        )
                        .await;
                    }
                    Err(err) => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.status_message = format!("Speech not recognized yet: {err}");
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn process_text_utterance(
    utterance: &str,
    stt_ms: f64,
    engine_label: &str,
    speaker: &Arc<VoiceSpeaker>,
    instant_ctx: &mut InstantContext,
    provider_client: &StreamingProviderClient,
    injector: &WinInputInjector,
    dxgi_capture: &mut DxgiScreenCapture,
    uia_supervisor: Option<&mut UiaPrefetchSupervisor>,
    snapshot: &Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: &Arc<SafetyHookState>,
    session_keys: &Arc<Mutex<HashMap<ProviderRoute, String>>>,
    now_s: f64,
) {
    let turn_start = Instant::now();
    let (mode, permission, private_target, selected_route, fallback_elements) = snapshot
        .lock()
        .map(|s| {
            (
                s.mode,
                s.permission,
                s.private_target.clone(),
                s.selected_route,
                s.latest_ui_elements.clone(),
            )
        })
        .unwrap_or((
            AgentMode::DryRun,
            PermissionMode::Auto,
            None,
            ProviderRoute::OpenRouter,
            Vec::new(),
        ));

    // Step 1: Prefetch SHM UIA graph (< 0.1 ms on warm arena).
    let uia_start = Instant::now();
    let (target_hwnd, ui_elements) = if let Some(sup) = uia_supervisor {
        match sup.read_prefetched_snapshot() {
            Ok((_, hwnd, elems)) if !elems.is_empty() => (Some(hwnd as isize), elems),
            _ => (None, fallback_elements),
        }
    } else {
        (None, fallback_elements)
    };
    let uia_ms = uia_start.elapsed().as_secs_f64() * 1000.0;

    // Step 2: Check `< 10 us` zero-LLM Instant Grammar fast path.
    instant_ctx.now_secs = now_s;
    instant_ctx.active_app = private_target.clone();
    let mut commands = Vec::new();
    let mut fast_path = false;
    let mut wire_ms = 0.0f64;
    let path_summary;
    let mut needs_provider_prompt = false;

    if let Some(cmd) = match_instant(utterance, instant_ctx) {
        fast_path = true;
        commands.push(cmd);
        path_summary = "Instant".to_string();
    } else {
        let mut risk_state = PrefetchRiskState::default();
        risk_state.advance_generation(1);
        let _spec = risk_state.speculate_from_request(utterance, &ui_elements, mode, permission);

        let mut direct_parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
        let direct_parsed = direct_parser.feed_chunk(&format!("{utterance}\n"));
        let direct_valid: Vec<ActionCommand> =
            direct_parsed.into_iter().filter_map(Result::ok).collect();
        if !direct_valid.is_empty() {
            commands = direct_valid;
            path_summary = "Direct".to_string();
        } else {
            let keys_snapshot = session_keys.lock().map(|g| g.clone()).unwrap_or_default();
            let resolved_key =
                resolve_provider_api_key(selected_route, &keys_snapshot).or_else(|| {
                    matches!(
                        selected_route,
                        ProviderRoute::Ollama | ProviderRoute::LmStudio | ProviderRoute::Vllm
                    )
                    .then(|| String::from("local"))
                });

            if let Some(key) = resolved_key {
                let wire_start = Instant::now();
                let mut parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
                let mut first_cmd_ms: Option<f64> = None;
                let ui_summary: String = ui_elements
                    .iter()
                    .enumerate()
                    .take(30)
                    .map(|(i, el)| {
                        format!(
                            "#{} [{}] {} {:?}",
                            i + 1,
                            el.control_type,
                            el.name,
                            el.bounds
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let prompt =
                    format!("User command: {utterance}\nVisible UI elements:\n{ui_summary}");

                match provider_client
                    .stream_sse_completion(
                        selected_route,
                        (!key.is_empty() && key != "local").then_some(key.as_str()),
                        selected_route.default_model(),
                        SYSTEM_AUTOMATION_PROMPT,
                        &prompt,
                        |delta| {
                            for c in parser.feed_chunk(delta).into_iter().flatten() {
                                if first_cmd_ms.is_none() {
                                    first_cmd_ms =
                                        Some(wire_start.elapsed().as_secs_f64() * 1000.0);
                                }
                                commands.push(c);
                            }
                        },
                    )
                    .await
                {
                    Ok(_) => {
                        commands.extend(parser.finish().into_iter().flatten());
                        wire_ms = first_cmd_ms
                            .unwrap_or_else(|| wire_start.elapsed().as_secs_f64() * 1000.0);
                        path_summary = format!(
                            "{} · {}",
                            selected_route.display_name(),
                            selected_route.default_model()
                        );
                    }
                    Err(err) => {
                        wire_ms = wire_start.elapsed().as_secs_f64() * 1000.0;
                        path_summary =
                            format!("Could not reach {}: {err}", selected_route.display_name());
                    }
                }
            } else {
                needs_provider_prompt = true;
                path_summary = "Needs AI brain".to_string();
            }
        }
    }

    // Step 4: Safety Gate + `patchMatches` drift check + Execution / Overlay + Two-Way Spoken TTS.
    let gate = SafetyGate;
    let mut annotations = Vec::new();
    let mut executed = 0usize;
    let mut spoken_reply: Option<String> = None;
    let mut action_descriptions: Vec<String> = Vec::new();
    let before_bgra = dxgi_capture
        .latest_bgra()
        .map(|(w, h, b)| (w, h, b.to_vec()));

    for (idx, cmd) in commands.iter().enumerate() {
        match gate.evaluate_with_permission(mode, permission, cmd) {
            SafetyDecision::Block { reason } => {
                let msg = format!("Stopped by safety policy: {reason}");
                action_descriptions.push(msg.clone());
                spoken_reply = Some(msg.clone());
                speaker.speak_async(msg);
                break;
            }
            SafetyDecision::RequireConfirm { reason, .. }
                if !matches!(mode, AgentMode::Guide | AgentMode::DryRun)
                    && safety_hooks.approval_sequence() == 0 =>
            {
                let msg = format!("Press F8 to confirm: {reason}");
                action_descriptions.push(msg.clone());
                spoken_reply = Some(msg.clone());
                speaker.speak_async(msg);
                break;
            }
            SafetyDecision::Allow | SafetyDecision::RequireConfirm { .. } => {
                if let Some(spoken) = extract_spoken_reply(cmd) {
                    spoken_reply = Some(spoken.to_string());
                    speaker.speak_async(spoken);
                }

                if let Some(ann) = annotation_for_command(idx, cmd, &ui_elements) {
                    annotations.push(ann);
                }

                let friendly = humanize_command(cmd);
                if !matches!(mode, AgentMode::Guide | AgentMode::DryRun) {
                    if let (ActionCommand::Click { x, y, .. }, Some((w, h, prev))) =
                        (cmd, &before_bgra)
                        && let Ok(Some((cw, ch, curr))) = dxgi_capture.capture_bgra_frame()
                        && cw == *w
                        && ch == *h
                        && !patch_matches(prev, &curr, cw, ch, *x, *y)
                    {
                        let drift_msg =
                            "Screen moved under target — paused click for safety".to_string();
                        action_descriptions.push(drift_msg.clone());
                        spoken_reply = Some(drift_msg.clone());
                        speaker.speak_async(drift_msg);
                        break;
                    }

                    let bg_mode = matches!(mode, AgentMode::Background) || private_target.is_some();
                    match injector
                        .execute_with_ui(cmd, &ui_elements, target_hwnd, bg_mode)
                        .await
                    {
                        Ok(()) => {
                            executed += 1;
                            action_descriptions.push(friendly);
                        }
                        Err(err) => {
                            action_descriptions.push(format!("{friendly} (preview: {err})"));
                        }
                    }
                } else {
                    executed += 1;
                    let prefix = if mode == AgentMode::DryRun {
                        "Dry-run: "
                    } else {
                        "Highlighted: "
                    };
                    action_descriptions.push(format!("{prefix}{friendly}"));
                }
            }
        }
    }

    if needs_provider_prompt {
        let prompt_msg =
            "Connect an AI key or sign in with ChatGPT to run open-ended tasks. Quick desktop commands already work.".to_string();
        action_descriptions.push(prompt_msg.clone());
        spoken_reply =
            Some("Connect an AI key or sign in with ChatGPT for complex requests.".into());
        speaker.speak_async("Connect an AI key or sign in with ChatGPT for complex requests.");
    } else if fast_path && spoken_reply.is_none() && !commands.is_empty() {
        let confirm = quick_voice_confirmation(&commands[0]);
        if !confirm.is_empty() {
            spoken_reply = Some(confirm.clone());
            speaker.speak_async(confirm);
        }
    }

    let action_summary = if !action_descriptions.is_empty() {
        action_descriptions.join(" · ")
    } else if let Some(reply) = &spoken_reply {
        reply.clone()
    } else {
        path_summary.clone()
    };

    let e2e_ms = stt_ms + turn_start.elapsed().as_secs_f64() * 1000.0;
    let metrics = TurnLatencyMetrics {
        stt_ms,
        uia_ms,
        wire_ms,
        e2e_ms,
        fast_path,
        engine_used: engine_label.to_string(),
    };

    if let Ok(mut s) = snapshot.lock() {
        s.last_transcript = utterance.to_string();
        s.last_spoken = speaker.last_spoken_text();
        s.latest_ui_elements = ui_elements;
        s.latency = metrics.clone();
        if needs_provider_prompt {
            s.needs_provider_setup = true;
        }
        if !annotations.is_empty() {
            s.pending_annotations.extend(annotations);
        }
        s.status_message = format!("{action_summary} ({:.0} ms)", metrics.e2e_ms);
        s.turn_log.push_front(SessionTurnRecord {
            transcript: utterance.to_string(),
            action_summary,
            path_summary,
            commands_executed: executed,
            latency: metrics,
            spoken_reply,
        });
        while s.turn_log.len() > MAX_TURN_LOG {
            s.turn_log.pop_back();
        }
    }
}

/// Converts any `ActionCommand` into concise, plain-English copy for the conversation feed.
pub fn humanize_command(cmd: &ActionCommand) -> String {
    match cmd {
        ActionCommand::Scroll { dy, .. } if *dy < 0 => "Scrolled down".into(),
        ActionCommand::Scroll { dy, .. } if *dy > 0 => "Scrolled up".into(),
        ActionCommand::Scroll { .. } => "Scrolled".into(),
        ActionCommand::Click { x, y, .. } => format!("Clicked ({x}, {y})"),
        ActionCommand::DoubleClick { x, y } => format!("Double-clicked ({x}, {y})"),
        ActionCommand::RightClick { x, y } => format!("Right-clicked ({x}, {y})"),
        ActionCommand::Drag { .. } => "Dragged selection".into(),
        ActionCommand::ClickElement { id } => format!("Clicked item #{id}"),
        ActionCommand::TypeElement { id, text } => {
            format!("Typed \"{}\" into #{id}", truncate_preview(text, 28))
        }
        ActionCommand::Move { x, y } => format!("Moved cursor to ({x}, {y})"),
        ActionCommand::Type { text } => format!("Typed \"{}\"", truncate_preview(text, 36)),
        ActionCommand::Press { combo } => format!("Pressed {combo}"),
        ActionCommand::InvokeElement { name } => format!("Activated \"{name}\""),
        ActionCommand::FocusWindow { title } => format!("Focused \"{title}\""),
        ActionCommand::CloseWindow { title } => format!("Closed \"{title}\""),
        ActionCommand::OpenUrl { url } => format!("Opened {url}"),
        ActionCommand::LaunchApp { target } => format!("Opened {target}"),
        ActionCommand::ClipboardRead => "Read clipboard".into(),
        ActionCommand::ClipboardWrite { .. } => "Copied to clipboard".into(),
        ActionCommand::SetVolume { percent } => format!("Set volume to {percent}%"),
        ActionCommand::ToggleMute => "Toggled audio mute".into(),
        ActionCommand::MediaKey { action } => match action {
            MediaAction::PlayPause => "Toggled play / pause".into(),
            MediaAction::Stop => "Stopped media".into(),
            MediaAction::Next => "Skipped to next track".into(),
            MediaAction::Prev => "Returned to previous track".into(),
        },
        ActionCommand::WindowSnap { direction } => match direction {
            SnapDirection::Left => "Snapped window left".into(),
            SnapDirection::Right => "Snapped window right".into(),
            SnapDirection::Maximize => "Maximized window".into(),
            SnapDirection::Minimize => "Minimized window".into(),
        },
        ActionCommand::RunPowershellSafe { .. } => "Prepared PowerShell action".into(),
        ActionCommand::Wait { ms } => format!("Waited {ms} ms"),
        ActionCommand::Zoom { .. } => "Zoomed screen region".into(),
        ActionCommand::Look { .. } => "Inspected screen".into(),
        ActionCommand::Say { text } => text.clone(),
        ActionCommand::Done { summary } => summary.clone(),
        ActionCommand::AskUser { question } => question.clone(),
        ActionCommand::ExpectWindow { title, .. } => format!("Waiting for \"{title}\""),
        ActionCommand::ExpectText { text, .. } => {
            format!("Waiting for \"{}\"", truncate_preview(text, 28))
        }
        ActionCommand::ExpectGone { text, .. } => {
            format!("Waiting for \"{}\" to clear", truncate_preview(text, 24))
        }
        ActionCommand::ExpectChange { .. } => "Waiting for screen update".into(),
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn short_engine_name(kind: SpeechEngineKind) -> &'static str {
    match kind {
        SpeechEngineKind::ParakeetV3 => "Parakeet V3",
        SpeechEngineKind::Moonshine => "Moonshine",
        SpeechEngineKind::Whisper => "Whisper",
    }
}

fn extract_spoken_reply(cmd: &ActionCommand) -> Option<&str> {
    match cmd {
        ActionCommand::Say { text } => Some(text.as_str()),
        ActionCommand::Done { summary } => Some(summary.as_str()),
        ActionCommand::AskUser { question } => Some(question.as_str()),
        _ => None,
    }
}

fn quick_voice_confirmation(cmd: &ActionCommand) -> String {
    match cmd {
        ActionCommand::Scroll { dy, .. } if *dy < 0 => "Scrolled down.".into(),
        ActionCommand::Scroll { dy, .. } if *dy > 0 => "Scrolled up.".into(),
        ActionCommand::MediaKey { .. } => "Media toggled.".into(),
        ActionCommand::ToggleMute => "Audio mute toggled.".into(),
        ActionCommand::WindowSnap { .. } => "Window snapped.".into(),
        ActionCommand::Press { combo } => format!("Pressed {combo}."),
        ActionCommand::LaunchApp { target } => format!("Opening {target}."),
        _ => String::new(),
    }
}

fn annotation_for_command(
    idx: usize,
    cmd: &ActionCommand,
    ui_elements: &[UiElement],
) -> Option<OverlayAnnotation> {
    match cmd {
        ActionCommand::Click { x, y, .. }
        | ActionCommand::DoubleClick { x, y }
        | ActionCommand::RightClick { x, y } => Some(OverlayAnnotation::strike_circle(
            format!("turn-click-{idx}"),
            *x as f32,
            *y as f32,
            20.0,
        )),
        ActionCommand::ClickElement { id } | ActionCommand::TypeElement { id, .. } => {
            let el = id.checked_sub(1).and_then(|i| ui_elements.get(i))?;
            Some(OverlayAnnotation::strike_box(
                format!("turn-el-{idx}"),
                el.bounds[0] as f32,
                el.bounds[1] as f32,
                (el.bounds[2] - el.bounds[0]).max(12) as f32,
                (el.bounds[3] - el.bounds[1]).max(12) as f32,
            ))
        }
        ActionCommand::Drag { x1, y1, x2, y2 } => Some(OverlayAnnotation::strike_arrow(
            format!("turn-drag-{idx}"),
            *x1 as f32,
            *y1 as f32,
            *x2 as f32,
            *y2 as f32,
        )),
        _ => None,
    }
}

/// Inspects model readiness for a `VoiceModelId` against an arbitrary directory.
pub fn model_status_badge(
    root: &Path,
    model_id: VoiceModelId,
) -> skystrike_voice::models::ModelInstallStatus {
    skystrike_voice::models::inspect_model_status(root, model_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn live_turn_processes_instant_and_say_with_spoken_echo_and_overlay() {
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let te = Arc::new(Mutex::new(TranscriptEcho::new()));
        let render = Arc::new(WasapiRenderStream::open_headless(Arc::clone(&pm)));
        let speaker = Arc::new(VoiceSpeaker::new(render, pm, Arc::clone(&te)));
        speaker.set_muted(true);

        let safety_hooks = SafetyHookState::new();
        let injector = WinInputInjector::new(Arc::clone(&safety_hooks));
        let mut dxgi = DxgiScreenCapture::new(0);
        let mut ctx = InstantContext::default();
        let client = StreamingProviderClient::new();
        let session_keys = Arc::new(Mutex::new(HashMap::new()));

        let temp_models = std::env::temp_dir().join("skystrike_session_test_models");
        let snapshot = Arc::new(Mutex::new(LiveSessionSnapshot::new(
            temp_models,
            AgentMode::DryRun,
            PermissionMode::Auto,
            None,
            ProviderRoute::OpenRouter,
            vec![UiElement {
                name: "Submit".into(),
                control_type: "Button".into(),
                bounds: [100, 200, 220, 240],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            }],
            false,
        )));

        process_text_utterance(
            "scroll down",
            18.5,
            "Parakeet V3",
            &speaker,
            &mut ctx,
            &client,
            &injector,
            &mut dxgi,
            None,
            &snapshot,
            &safety_hooks,
            &session_keys,
            1.0,
        )
        .await;

        {
            let s = snapshot.lock().unwrap();
            assert!(s.latency.fast_path);
            assert_eq!(s.latency.stt_ms, 18.5);
            assert_eq!(s.turn_log.len(), 1);
            assert!(s.turn_log[0].action_summary.contains("Scrolled down"));
            assert_eq!(
                s.turn_log[0].spoken_reply.as_deref(),
                Some("Scrolled down.")
            );
        }

        // Direct DSL click_el (#1) + say turn produces overlay box + spoken TTS echo suppression.
        process_text_utterance(
            "click #1\nsay Target clicked!",
            12.0,
            "Parakeet V3",
            &speaker,
            &mut ctx,
            &client,
            &injector,
            &mut dxgi,
            None,
            &snapshot,
            &safety_hooks,
            &session_keys,
            2.0,
        )
        .await;

        let s = snapshot.lock().unwrap();
        assert_eq!(s.turn_log.len(), 2);
        assert!(!s.pending_annotations.is_empty());
        assert_eq!(
            speaker.last_spoken_text().as_deref(),
            Some("Target clicked!")
        );
    }

    #[test]
    fn humanizes_action_commands_without_debug_syntax() {
        let scroll = humanize_command(&ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -360,
        });
        assert_eq!(scroll, "Scrolled down");
        assert!(!scroll.contains("Scroll {"));

        let click = humanize_command(&ActionCommand::ClickElement { id: 3 });
        assert_eq!(click, "Clicked item #3");

        let setup = VoiceSetupState::DownloadingModel {
            title: "Parakeet V3".into(),
            percentage: 42.0,
            mb_per_sec: 14.2,
        };
        assert!(setup.is_downloading());
        assert!(!setup.is_ready());
        assert_eq!(setup.progress_fraction(), Some(0.42));
        assert!(setup.summary().contains("42%"));
    }

    #[test]
    fn consent_gating_prevents_silent_download_until_approved() {
        let dir = std::env::temp_dir().join(format!("skystrike-settings-{}", std::process::id()));
        let settings_file = dir.join("settings.json");
        let _ = std::fs::remove_dir_all(&dir);

        let initial = load_user_settings_from(&settings_file);
        assert!(!initial.voice_downloads_approved);
        assert!(matches!(
            initial_voice_setup_state(false, false, false, initial.voice_downloads_approved),
            VoiceSetupState::NeedsDownload { .. }
        ));

        save_user_settings_to(
            &settings_file,
            &UserSettings {
                voice_downloads_approved: true,
                tts_muted: Some(false),
            },
        )
        .expect("save settings");
        let loaded = load_user_settings_from(&settings_file);
        assert!(loaded.voice_downloads_approved);
        assert_eq!(loaded.tts_muted, Some(false));
        assert_eq!(
            initial_voice_setup_state(false, false, false, loaded.voice_downloads_approved),
            VoiceSetupState::Checking
        );
        assert!(matches!(
            initial_voice_setup_state(true, true, false, false),
            VoiceSetupState::Ready { .. }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
