//! Live Multi-Turn Voice-to-Desktop Agent Session Orchestrator (`SkyStrike v0.2.0`).
//!
//! Coordinates the complete interactive voice-and-desktop execution pipeline on a non-blocking
//! background Tokio thread:
//! 1. WASAPI mic capture (`16 kHz` PCM16) -> `PlaybackMatch` echo cancel -> `HybridVoiceDetector`
//!    neural VAD (`120 ms` early STT, `260 ms` shortcut pause, `1.0 s` partial intent, `500 ms`
//!    hangover) + live VU meter (`rms`, `dBFS`).
//! 2. Handy-powered local STT (`LocalMultiEngineRecognizer`: Parakeet V3 INT8 default, Moonshine
//!    Base fallback, Whisper multilingual fallback) + `TranscriptEcho` `"stop"` barge-in flush.
//! 3. Zero-LLM `<10 us` `match_instant` fast path OR streaming `StreamingProviderClient` +
//!    incremental `LineParser` + concurrent `PrefetchRiskState::speculate_from_request`.
//! 4. Speculative SHM UIA arena read (`UiaPrefetchSupervisor`) + DXGI `patch_matches` (`<= 0.3%`)
//!    pre-click guard -> adaptive 32-UTF16 `SendInput` / `--private APP` Background UIA &
//!    `PostMessageW` delivery -> `tiny-skia` overlay annotations -> two-way spoken TTS
//!    voice-back (`VoiceSpeaker`) + live `SkyProto` telemetry (`STT / UIA / Wire / E2E ms`).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use skyproto::webrtc::run_webrtc_loopback_selftest;
use skystrike_core::{
    ActionCommand, AgentMode, CoordinateSpace, UiElement,
    instant::{InstantContext, match_instant},
    parser::LineParser,
    patch::patch_matches,
    safety::{PermissionMode, PrefetchRiskState, SafetyDecision, SafetyGate},
};
use skystrike_providers::{
    router::ProviderRoute, streaming::StreamingProviderClient, vault::read_secret,
};
use skystrike_voice::{
    echo::{PlaybackMatch, TranscriptEcho},
    engine::{LocalMultiEngineRecognizer, SpeechEngineConfig},
    models::{
        AcceleratorMode, DownloadProgress, ModelCatalogEntry, SpeechEngineKind, VoiceModelId,
        default_models_root, delete_model_dir, download_model_to, inspect_catalog,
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

/// Completed turn summary rendered in the HUD session log.
#[derive(Debug, Clone)]
pub struct SessionTurnRecord {
    pub transcript: String,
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
    SetTtsMuted(bool),
    SetTtsVoice(Option<String>),
    SpeakTest(String),
    StopAll,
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

/// Thread-safe snapshot read by the `eframe` HUD at 60 FPS without blocking audio or inference.
#[derive(Debug, Clone)]
pub struct LiveSessionSnapshot {
    pub listening: bool,
    pub ptt_mode: bool,
    pub ptt_pressed: bool,
    pub vad_speech_active: bool,
    pub vu_level_rms: f32,
    pub vu_dbfs: f32,
    pub tts_muted: bool,
    pub available_voices: Vec<TtsVoiceInfo>,
    pub selected_voice_id: Option<String>,
    pub last_spoken: Option<String>,
    pub speech_engine: SpeechEngineKind,
    pub accelerator: AcceleratorMode,
    pub models_root: PathBuf,
    pub catalog: Vec<ModelCatalogEntry>,
    pub active_download: Option<(VoiceModelId, DownloadProgress)>,
    pub download_error: Option<String>,
    pub mode: AgentMode,
    pub permission: PermissionMode,
    pub private_target: Option<String>,
    pub selected_route: ProviderRoute,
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
    ) -> Self {
        let catalog = inspect_catalog(&models_root);
        let available_voices = enumerate_tts_voices();
        let selected_voice_id = available_voices.first().map(|v| v.id.clone());
        Self {
            listening: false,
            ptt_mode: false,
            ptt_pressed: false,
            vad_speech_active: false,
            vu_level_rms: 0.0,
            vu_dbfs: -96.0,
            tts_muted: false,
            available_voices,
            selected_voice_id,
            last_spoken: None,
            speech_engine: SpeechEngineKind::ParakeetV3,
            accelerator: AcceleratorMode::Auto,
            models_root,
            catalog,
            active_download: None,
            download_error: None,
            mode,
            permission,
            private_target,
            selected_route,
            show_numbers: false,
            last_transcript: String::new(),
            turn_log: VecDeque::new(),
            latency: TurnLatencyMetrics {
                engine_used: SpeechEngineKind::ParakeetV3.display_name().to_string(),
                ..TurnLatencyMetrics::default()
            },
            pending_annotations: Vec::new(),
            latest_ui_elements: default_elements,
            webrtc_selftest_summary: None,
            status_message: "Voice orchestrator ready (Parakeet V3 default)".to_string(),
        }
    }
}

/// Owns the live background orchestrator thread and channel handle.
pub struct LiveSessionHandle {
    tx: mpsc::UnboundedSender<LiveSessionCommand>,
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: Arc<SafetyHookState>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl LiveSessionHandle {
    /// Starts the live voice/UIA/WebRTC/HUD orchestrator thread.
    pub fn start(
        safety_hooks: Arc<SafetyHookState>,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
    ) -> Self {
        Self::start_with_models_root(
            safety_hooks,
            default_models_root(),
            mode,
            permission,
            private_target,
            selected_route,
            default_elements,
        )
    }

    /// Starts the orchestrator with an explicit models directory (useful for isolated tests).
    pub fn start_with_models_root(
        safety_hooks: Arc<SafetyHookState>,
        models_root: PathBuf,
        mode: AgentMode,
        permission: PermissionMode,
        private_target: Option<String>,
        selected_route: ProviderRoute,
        default_elements: Vec<UiElement>,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let snapshot = Arc::new(Mutex::new(LiveSessionSnapshot::new(
            models_root.clone(),
            mode,
            permission,
            private_target,
            selected_route,
            default_elements,
        )));
        let snap_bg = Arc::clone(&snapshot);
        let hooks_bg = Arc::clone(&safety_hooks);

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
                        return;
                    }
                };
                rt.block_on(run_session_loop(rx, snap_bg, hooks_bg, models_root));
            })
            .ok();

        Self {
            tx,
            snapshot,
            safety_hooks,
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
        if let Some(worker) = self.worker.take() {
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

fn resolve_provider_api_key(route: ProviderRoute) -> Option<String> {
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

async fn run_session_loop(
    mut rx: mpsc::UnboundedReceiver<LiveSessionCommand>,
    snapshot: Arc<Mutex<LiveSessionSnapshot>>,
    safety_hooks: Arc<SafetyHookState>,
    models_root: PathBuf,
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
    }

    let silero_path = skystrike_voice::models::model_dir(&models_root, VoiceModelId::SileroVadV4)
        .join("silero_vad_v4.onnx");
    let mut vad = HybridVoiceDetector::new(16_000);
    if silero_path.is_file()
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
                            if capture_stream.is_none() {
                                match WasapiCaptureStream::start(mic_tx.clone()) {
                                    Ok(cap) => capture_stream = Some(cap),
                                    Err(err) => {
                                        if let Ok(mut s) = snapshot.lock() {
                                            s.status_message = format!("Mic capture virtual/unavailable: {err}");
                                        }
                                    }
                                }
                            }
                            if let Ok(mut s) = snapshot.lock() {
                                s.listening = true;
                                s.status_message = "Listening (WASAPI + Hybrid Neural VAD)".to_string();
                            }
                        } else {
                            capture_stream = None;
                            vad.reset();
                            if let Ok(mut s) = snapshot.lock() {
                                s.listening = false;
                                s.vad_speech_active = false;
                                s.vu_level_rms = 0.0;
                                s.status_message = "Listening paused".to_string();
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
                            session_epoch.elapsed().as_secs_f64(),
                        ).await;
                    }
                    LiveSessionCommand::SubmitTextTurn(text) => {
                        let clean = text.trim().to_string();
                        if !clean.is_empty() {
                            process_text_utterance(
                                &clean,
                                0.0,
                                "Text / Direct",
                                &speaker,
                                &mut instant_ctx,
                                &provider_client,
                                &injector,
                                &mut dxgi_capture,
                                uia_supervisor.as_mut(),
                                &snapshot,
                                &safety_hooks,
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
                            s.latency.engine_used = engine.display_name().to_string();
                            s.status_message = format!("Speech engine set to {}", engine.display_name());
                        }
                    }
                    LiveSessionCommand::SetAccelerator(acc) => {
                        let mut cfg = recognizer.config().clone();
                        cfg.accelerator = acc;
                        recognizer.set_config(cfg);
                        if let Ok(mut s) = snapshot.lock() {
                            s.accelerator = acc;
                            s.status_message = format!("ONNX accelerator set to {}", acc.label());
                        }
                    }
                    LiveSessionCommand::RefreshCatalog => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.catalog = inspect_catalog(&s.models_root);
                        }
                    }
                    LiveSessionCommand::DeleteModel(model_id) => {
                        let root = snapshot.lock().map(|s| s.models_root.clone()).unwrap_or_else(|_| models_root.clone());
                        let res = delete_model_dir(&root, model_id);
                        if let Ok(mut s) = snapshot.lock() {
                            s.catalog = inspect_catalog(&root);
                            s.status_message = match res {
                                Ok(()) => format!("Removed cached model {}", skystrike_voice::models::model_spec(model_id).title),
                                Err(e) => format!("Failed removing model: {e}"),
                            };
                        }
                    }
                    LiveSessionCommand::DownloadModel(model_id) => {
                        let snap_dl = Arc::clone(&snapshot);
                        let root = snap_dl.lock().map(|s| s.models_root.clone()).unwrap_or_else(|_| models_root.clone());
                        tokio::spawn(async move {
                            if let Ok(mut s) = snap_dl.lock() {
                                s.download_error = None;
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
                                match res {
                                    Ok(path) => {
                                        s.status_message = format!(
                                            "Model ready at {}",
                                            path.display()
                                        );
                                    }
                                    Err(err) => {
                                        s.download_error = Some(err.to_string());
                                        s.status_message = format!("Model download failed: {err}");
                                    }
                                }
                            }
                        });
                    }
                    LiveSessionCommand::SetTtsMuted(muted) => {
                        speaker.set_muted(muted);
                        if let Ok(mut s) = snapshot.lock() {
                            s.tts_muted = muted;
                            s.status_message = if muted { "TTS muted" } else { "TTS unmuted" }.to_string();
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
                            s.listening = false;
                            s.vad_speech_active = false;
                            s.status_message = "Emergency Stop (Escx2): speaker flushed & input halted".to_string();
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
                                "GREEN: {}Hz Opus ({} rx), {}Hz H.264 ({} rx), dcid={} UIA {}B / Cancel {}B, Base64={}",
                                report.opus_clock_hz,
                                report.opus_frames_received,
                                report.h264_clock_hz,
                                report.h264_frames_received,
                                report.dcid,
                                report.uia_delta_wire_bytes,
                                report.cancel_wire_bytes,
                                !report.zero_base64_verified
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
            Some(chunk_16k) = mic_rx.recv() => {
                let (listening, ptt_mode, ptt_pressed) = snapshot
                    .lock()
                    .map(|s| (s.listening, s.ptt_mode, s.ptt_pressed))
                    .unwrap_or((false, false, false));
                let ptt_active = !ptt_mode || ptt_pressed || safety_hooks.is_ptt_held();
                if listening && ptt_active {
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
                        session_epoch.elapsed().as_secs_f64(),
                    ).await;
                }
            }
            _ = tick.tick() => {
                let ptt_held = safety_hooks.is_ptt_held();
                if let Ok(mut s) = snapshot.lock() {
                    s.ptt_pressed = ptt_held || s.ptt_pressed && !s.ptt_mode;
                    if !s.vad_speech_active && s.vu_level_rms > 0.01 {
                        s.vu_level_rms *= 0.72;
                    }
                }
            }
        }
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
        s.vu_level_rms = vad.last_vu_level();
        s.vu_dbfs = vad.last_db();
        s.vad_speech_active = vad.is_active();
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
                            s.status_message = "Barge-in STOP: TTS playback flushed".into();
                        }
                        continue;
                    }
                    instant_ctx.now_secs = now_s;
                    let mut test_ctx = instant_ctx.clone();
                    if match_instant(&out.text, &mut test_ctx).is_some() {
                        *was_shortcut_handled = true;
                        process_text_utterance(
                            &out.text,
                            out.stt_ms,
                            out.engine_used.display_name(),
                            speaker,
                            instant_ctx,
                            provider_client,
                            injector,
                            dxgi_capture,
                            None,
                            snapshot,
                            safety_hooks,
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
                                s.status_message = "Barge-in STOP: TTS playback flushed".into();
                            }
                            continue;
                        }
                        if let Ok(mut echo) = transcript_echo.lock()
                            && echo.is_self_echo(&clean, now_s)
                        {
                            if let Ok(mut s) = snapshot.lock() {
                                s.status_message = format!("Echo suppressed: \"{clean}\"");
                            }
                            continue;
                        }
                        process_text_utterance(
                            &clean,
                            out.stt_ms,
                            out.engine_used.display_name(),
                            speaker,
                            instant_ctx,
                            provider_client,
                            injector,
                            dxgi_capture,
                            uia_supervisor.as_deref_mut(),
                            snapshot,
                            safety_hooks,
                            now_s,
                        )
                        .await;
                    }
                    Err(err) => {
                        if let Ok(mut s) = snapshot.lock() {
                            s.status_message = err.to_string();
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
    let mut path_summary;

    if let Some(cmd) = match_instant(utterance, instant_ctx) {
        fast_path = true;
        commands.push(cmd);
        path_summary = "Zero-LLM Instant Match (<10 us)".to_string();
    } else {
        // Step 3: Speculative UIA Risk Prefetch while planning/parsing.
        let mut risk_state = PrefetchRiskState::default();
        risk_state.advance_generation(1);
        let _spec = risk_state.speculate_from_request(utterance, &ui_elements, mode, permission);

        // Try direct DSL parse first in case utterance/input is direct DSL.
        let mut direct_parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
        let direct_parsed = direct_parser.feed_chunk(&format!("{utterance}\n"));
        let direct_valid: Vec<ActionCommand> =
            direct_parsed.into_iter().filter_map(Result::ok).collect();
        if !direct_valid.is_empty() {
            commands = direct_valid;
            path_summary = "Direct DSL Execution".to_string();
        } else if let Some(key) = resolve_provider_api_key(selected_route).or_else(|| {
            matches!(
                selected_route,
                ProviderRoute::Ollama | ProviderRoute::LmStudio | ProviderRoute::Vllm
            )
            .then(|| String::from("local"))
        }) {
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
            let prompt = format!("User command: {utterance}\nVisible UI elements:\n{ui_summary}");

            match provider_client
                .stream_sse_completion(
                    selected_route,
                    (!key.is_empty() && key != "local").then_some(key.as_str()),
                    selected_route.default_model(),
                    SYSTEM_AUTOMATION_PROMPT,
                    &prompt,
                    |delta| {
                        for res in parser.feed_chunk(delta) {
                            if let Ok(c) = res {
                                if first_cmd_ms.is_none() {
                                    first_cmd_ms =
                                        Some(wire_start.elapsed().as_secs_f64() * 1000.0);
                                }
                                commands.push(c);
                            }
                        }
                    },
                )
                .await
            {
                Ok(_) => {
                    for res in parser.finish() {
                        if let Ok(c) = res {
                            commands.push(c);
                        }
                    }
                    wire_ms =
                        first_cmd_ms.unwrap_or_else(|| wire_start.elapsed().as_secs_f64() * 1000.0);
                    path_summary = format!(
                        "Streaming {} ({})",
                        selected_route.display_name(),
                        selected_route.default_model()
                    );
                }
                Err(err) => {
                    wire_ms = wire_start.elapsed().as_secs_f64() * 1000.0;
                    path_summary = format!("Provider unreachable: {err}");
                }
            }
        } else {
            path_summary = format!(
                "No instant match & no API key stored for {} (add key in Providers & Vault or speak an instant command)",
                selected_route.display_name()
            );
        }
    }

    // Step 4: Safety Gate + `patchMatches` drift check + Execution / Overlay + Two-Way Spoken TTS.
    let gate = SafetyGate;
    let mut annotations = Vec::new();
    let mut executed = 0usize;
    let mut spoken_reply: Option<String> = None;
    let before_bgra = dxgi_capture
        .latest_bgra()
        .map(|(w, h, b)| (w, h, b.to_vec()));

    for (idx, cmd) in commands.iter().enumerate() {
        match gate.evaluate_with_permission(mode, permission, cmd) {
            SafetyDecision::Block { reason } => {
                let msg = format!("Blocked action: {reason}");
                spoken_reply = Some(msg.clone());
                speaker.speak_async(msg);
                break;
            }
            SafetyDecision::RequireConfirm { reason, .. }
                if safety_hooks.approval_sequence() == 0 =>
            {
                let msg = format!("Confirm required: {reason}");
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

                if !matches!(mode, AgentMode::Guide | AgentMode::DryRun) {
                    // Optional `patchMatches` pixel drift check when clicking screen coords.
                    if let (ActionCommand::Click { x, y, .. }, Some((w, h, prev))) =
                        (cmd, &before_bgra)
                        && let Ok(Some((cw, ch, curr))) = dxgi_capture.capture_bgra_frame()
                        && cw == *w
                        && ch == *h
                        && !patch_matches(prev, &curr, cw, ch, *x, *y)
                    {
                        let drift_msg =
                            "Screen changed under cursor (patchMatches >0.3%) — paused click"
                                .to_string();
                        spoken_reply = Some(drift_msg.clone());
                        speaker.speak_async(drift_msg);
                        break;
                    }

                    let bg_mode = matches!(mode, AgentMode::Background) || private_target.is_some();
                    match injector
                        .execute_with_ui(cmd, &ui_elements, target_hwnd, bg_mode)
                        .await
                    {
                        Ok(()) => executed += 1,
                        Err(err) => {
                            path_summary = format!("{path_summary} (exec skipped: {err})");
                        }
                    }
                } else {
                    executed += 1;
                }
            }
        }
    }

    if fast_path && spoken_reply.is_none() && !commands.is_empty() {
        let confirm = quick_voice_confirmation(&commands[0]);
        if !confirm.is_empty() {
            spoken_reply = Some(confirm.clone());
            speaker.speak_async(confirm);
        }
    }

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
        if !annotations.is_empty() {
            s.pending_annotations.extend(annotations);
        }
        s.status_message = if path_summary.is_empty() {
            format!("Completed '{utterance}' in {:.1} ms", metrics.e2e_ms)
        } else {
            format!("{} ({:.1} ms E2E)", path_summary, metrics.e2e_ms)
        };
        s.turn_log.push_front(SessionTurnRecord {
            transcript: utterance.to_string(),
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
        )));

        process_text_utterance(
            "scroll down",
            18.5,
            "Parakeet V3 (Recommended — ~20x RT)",
            &speaker,
            &mut ctx,
            &client,
            &injector,
            &mut dxgi,
            None,
            &snapshot,
            &safety_hooks,
            1.0,
        )
        .await;

        {
            let s = snapshot.lock().unwrap();
            assert!(s.latency.fast_path);
            assert_eq!(s.latency.stt_ms, 18.5);
            assert_eq!(s.turn_log.len(), 1);
            assert_eq!(
                s.turn_log[0].spoken_reply.as_deref(),
                Some("Scrolled down.")
            );
        }

        // Direct DSL click_el + say turn produces overlay box + spoken TTS echo suppression.
        process_text_utterance(
            "click 1\nsay Target clicked!",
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
}
