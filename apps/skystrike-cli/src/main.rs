use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use skyproto::{
    frame::{FrameFlags, Lane, SKYPROTO_HEADER_LEN, decode_frame, encode_frame_into},
    shm::{ShmRingBuffer, UiaShmArena},
    tiles::{DirtyRect, decode_tile_packet, encode_tile_packet, packetize_dirty_tiles},
    uia_codec::{
        UiaCompactNode, UiaRole, build_uia_delta_packet, decode_uia_delta, encode_uia_delta,
        node_flags,
    },
    webrtc::run_webrtc_loopback_selftest,
};
use skystrike_core::{
    AgentMode, CoordinateSpace, UiElement,
    instant::{
        InstantContext, match_instant, parse_ui_target_query, resolve_ui_target_from_elements,
    },
    numbers::{BADGE_HELP, NumberCommand, parse_number_command},
    parser::{LineParser, TaskTier, classify_task_tier, system_prompt_for_tier},
    safety::{PermissionMode, SafetyDecision, SafetyGate},
};
use skystrike_providers::{
    ModelVerificationState,
    cli_agents::{
        find_claude_binary, find_gemini_binary, verify_claude_identity, verify_gemini_identity,
    },
    codex::verify_codex_identity,
    router::{ActiveModelConfig, ProviderRoute, is_placeholder_base_url},
    streaming::StreamingProviderClient,
    vault::CredentialScope,
};
use skystrike_voice::{
    engine::{LocalMultiEngineRecognizer, SpeechEngineConfig, ensure_ort_initialized},
    local_bridge::detect_local_gpu_adapters,
    models::{
        AcceleratorMode, SpeechEngineKind, VoiceModelId, default_models_root, download_model_to,
        download_onnxruntime_to, inspect_catalog, inspect_model_status, resolve_onnxruntime_dylib,
    },
    tts::{enumerate_tts_voices, synthesize_text_to_pcm16},
    wasapi::{enumerate_wasapi_endpoints, probe_default_wasapi_mix_format, resample_mono_i16},
};
use skystrike_win::{
    capture::DxgiScreenCapture,
    hooks::current_cursor_pos,
    input::check_uipi_for_hwnd,
    uia_worker::{UiaPrefetchSupervisor, capture_foreground_window},
};

#[derive(Debug, Parser)]
#[command(
    name = "skystrike-cli",
    version,
    about = "SkyStrike diagnostic, IPC/codec microbenchmark, DSL dry-run, UIPI, and SkyProto self-test CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModeArg {
    Guide,
    Drive,
    Background,
    DryRun,
}

impl From<ModeArg> for AgentMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::Guide => Self::Guide,
            ModeArg::Drive => Self::Drive,
            ModeArg::Background => Self::Background,
            ModeArg::DryRun => Self::DryRun,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PermArg {
    RequestReview,
    Auto,
    Turbo,
}

impl From<PermArg> for PermissionMode {
    fn from(value: PermArg) -> Self {
        match value {
            PermArg::RequestReview => Self::RequestReview,
            PermArg::Auto => Self::Auto,
            PermArg::Turbo => Self::Turbo,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect runtime audio endpoints, DXGI GPUs, UIPI status, and BYOK provider routes.
    Inspect,
    /// Run in-process microbenchmarks for SkyProto framing, instant match, 64x64 dirty tiles, and Postcard UIA delta.
    BenchIpc {
        #[arg(long, default_value_t = 20_000)]
        iterations: usize,
    },
    /// Parse a DSL script or inline command and evaluate SafetyGate verdicts without OS execution.
    DryRun {
        #[arg(long)]
        script: Option<PathBuf>,
        #[arg(long, conflicts_with = "script")]
        line: Option<String>,
        /// Preview an instant natural-language command instead of a DSL script.
        #[arg(long, conflicts_with_all=["line","script"])]
        natural: Option<String>,
        /// Force a specific policy. Keyboard previews otherwise use Dry-Run since the CLI has no live focus.
        #[arg(long, value_enum)]
        mode: Option<ModeArg>,
        #[arg(long, value_enum, default_value_t = PermArg::Auto)]
        permission: PermArg,
    },
    /// Verify UIPI mandatory integrity levels against the foreground or specified HWND.
    VerifyUipi {
        #[arg(long, default_value_t = 0)]
        hwnd: isize,
    },
    /// Run loopback self-tests across SkyProto framing, SHM ring/arena, dirty tiles, UIA delta, and QUIC TLS 1.3.
    ProtoSelftest,
    /// Run synthesized component checks and live environment probes without desktop input.
    #[command(visible_alias = "e2e")]
    E2eVerify {
        /// Approve downloading ONNX Runtime, Silero VAD v4, and Parakeet V3 INT8 if not yet cached.
        #[arg(long, default_value_t = false)]
        approve_downloads: bool,
        /// Test authenticated Codex inference using a fixed prompt with no desktop data.
        #[arg(long)]
        verify_codex: bool,
        /// Test the saved provider or a provider ID (e.g. ollama, openai) with a fixed prompt.
        #[arg(long, visible_alias = "check-provider", num_args = 0..=1, default_missing_value = "active")]
        verify_provider: Option<String>,
        /// Exact model for the requested provider check.
        #[arg(long, requires = "verify_provider")]
        model: Option<String>,
        /// Save the successful JSON report to a file as well as printing it.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Benchmark local KittenTTS-2 Nano CPU neural synthesis latency and RTF.
    KittenBench {
        /// Kitten voice ID (e.g. kitten:danny, kitten:serena, kitten:grace, kitten:max).
        #[arg(long, default_value = "kitten:danny")]
        voice: String,
        /// Text to synthesize.
        #[arg(
            long,
            default_value = "Hello from SkyStrike. Kitten neural voice is running locally on your CPU with zero GPU overhead."
        )]
        phrase: String,
    },
    /// Run head-to-head real-hardware millisecond shootout across SkyStrike's optimization paths.
    BenchShootout,
}

fn run_bench_ipc(iterations: usize) -> serde_json::Value {
    let iters = iterations.max(1);
    let mut buf = Vec::with_capacity(SKYPROTO_HEADER_LEN + 64);
    let payload = b"click norm1000 500 500";
    let start_frame = Instant::now();
    for seq in 0..iters {
        let _ = encode_frame_into(
            Lane::Action,
            FrameFlags::PREEMPT,
            seq as u32,
            1_000_000 + seq as u64,
            0,
            payload,
            &mut buf,
        );
        let _ = decode_frame(&buf);
    }
    let frame_elapsed_us = start_frame.elapsed().as_secs_f64() * 1_000_000.0;

    let ctx = InstantContext::default();
    let start_instant = Instant::now();
    for _ in 0..iters {
        let _ = match_instant("scroll down", &ctx);
    }
    let instant_elapsed_us = start_instant.elapsed().as_secs_f64() * 1_000_000.0;

    let bgra = vec![0x38u8; 640 * 360 * 4];
    let dirty = [DirtyRect {
        x: 64,
        y: 64,
        w: 128,
        h: 64,
    }];
    let tile_pkt = packetize_dirty_tiles(&bgra, 640, 360, &dirty, 0.30).unwrap();
    let tile_bytes = encode_tile_packet(&tile_pkt).unwrap();
    let _ = decode_tile_packet(&tile_bytes).unwrap();

    let nodes = vec![UiaCompactNode {
        runtime_id: vec![42, -7, 1],
        id: 1,
        role: UiaRole::Button,
        flags: node_flags::ENABLED,
        bounds: [100, 100, 220, 140],
        name: "Deploy".into(),
    }];
    let uia_pkt = build_uia_delta_packet(&[], &nodes, 2, 0x10);
    let uia_bytes = encode_uia_delta(&uia_pkt).unwrap();
    let _ = decode_uia_delta(&uia_bytes).unwrap();

    json!({
        "iterations": iters,
        "frame_roundtrip_ns_per_op": (frame_elapsed_us * 1000.0) / iters as f64,
        "instant_match_ns_per_op": (instant_elapsed_us * 1000.0) / iters as f64,
        "dirty_tile_packet_bytes": tile_bytes.len(),
        "uia_delta_packet_bytes": uia_bytes.len(),
    })
}

fn evaluate_dry_run(
    text: &str,
    mode: Option<AgentMode>,
    permission: PermissionMode,
) -> (Vec<serde_json::Value>, bool) {
    let mut parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
    let mut cmds = parser.feed_chunk(text);
    cmds.extend(parser.finish());
    evaluate_commands(
        cmds.into_iter().map(|res| res.map_err(|e| e.to_string())),
        mode,
        permission,
    )
}

fn evaluate_commands(
    cmds: impl IntoIterator<Item = Result<skystrike_core::ActionCommand, String>>,
    mode: Option<AgentMode>,
    permission: PermissionMode,
) -> (Vec<serde_json::Value>, bool) {
    let gate = SafetyGate;
    let mut has_block = false;
    let mut items = Vec::new();
    for res in cmds {
        match res {
            Ok(cmd) => {
                // There is no live UIA focus in the CLI. Only a non-executing
                // preview can describe a shortcut without verifying its receiver.
                let policy = mode.unwrap_or(
                    if matches!(
                        cmd,
                        skystrike_core::ActionCommand::Press { .. }
                            | skystrike_core::ActionCommand::Type { .. }
                            | skystrike_core::ActionCommand::WindowSnap { .. }
                    ) {
                        AgentMode::DryRun
                    } else {
                        AgentMode::Drive
                    },
                );
                let verdict = gate.evaluate_with_permission(policy, permission, &cmd);
                let label = match &verdict {
                    SafetyDecision::Allow => "allow",
                    SafetyDecision::RequireConfirm { .. } => "confirm",
                    SafetyDecision::Block { .. } => {
                        has_block = true;
                        "block"
                    }
                };
                items.push(json!({
                    "command": format!("{cmd:?}"),
                    "decision": label,
                    "detail": verdict,
                }));
            }
            Err(e) => {
                has_block = true;
                items.push(json!({
                    "error": e.to_string(),
                    "decision": "parse_error"
                }));
            }
        }
    }
    if items.is_empty() {
        items.push(json!({"error":"No command supplied","decision":"parse_error"}));
        has_block = true;
    }
    (items, has_block)
}

fn run_proto_selftest() -> Result<serde_json::Value, String> {
    let mut bytes = Vec::new();
    encode_frame_into(
        Lane::Action,
        FrameFlags::PREEMPT,
        11,
        99_999,
        42,
        b"ping",
        &mut bytes,
    )
    .map_err(|e| e.to_string())?;
    let (hdr, body) = decode_frame(&bytes).map_err(|e| e.to_string())?;
    if hdr.seq_num() != 11 || body != b"ping" {
        return Err("SkyProto frame roundtrip mismatch".into());
    }

    let pid = std::process::id();
    let ring_name = format!("Local\\SkyStrikeCliRing-{pid}");
    let ring = ShmRingBuffer::create(&ring_name, 4096).map_err(|e| e.to_string())?;
    if !ring.try_push(b"shm-ok").map_err(|e| e.to_string())? {
        return Err("SHM ring buffer push rejected".into());
    }
    let popped = ring.try_pop().ok_or("SHM ring pop returned empty")?;
    if popped != b"shm-ok" {
        return Err("SHM ring pop mismatch".into());
    }

    let arena_name = format!("Local\\SkyStrikeCliArena-{pid}");
    let arena = UiaShmArena::create_or_open(&arena_name).map_err(|e| e.to_string())?;
    let nodes = [UiaCompactNode {
        runtime_id: vec![42, -7, 1],
        id: 1,
        role: UiaRole::Button,
        flags: node_flags::ENABLED,
        bounds: [10, 20, 120, 50],
        name: "Ok".into(),
    }];
    let generation = arena
        .publish_nodes(101, &nodes)
        .map_err(|e| e.to_string())?;
    let (read_gen, read_hwnd, read_nodes) = arena.read_active().map_err(|e| e.to_string())?;
    if read_gen != generation || read_hwnd != 101 || read_nodes.len() != 1 {
        return Err("UIA SHM arena read_active mismatch".into());
    }

    let bgra = vec![0x20u8; 320 * 240 * 4];
    let packet = packetize_dirty_tiles(
        &bgra,
        320,
        240,
        &[DirtyRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        }],
        0.30,
    )
    .map_err(|e| e.to_string())?;
    let encoded = encode_tile_packet(&packet).map_err(|e| e.to_string())?;
    let decoded = decode_tile_packet(&encoded).map_err(|e| e.to_string())?;
    if decoded.dirty_tiles.len() != 1 {
        return Err("tile packet decode mismatch".into());
    }

    let webrtc = run_webrtc_loopback_selftest().map_err(|e| e.to_string())?;

    Ok(json!({
        "status": "ok",
        "skyproto_header_bytes": SKYPROTO_HEADER_LEN,
        "shm_ring_checked": true,
        "uia_shm_arena_gen": generation,
        "tile_packet_bytes": encoded.len(),
        "webrtc_opus_hz": webrtc.opus_clock_hz,
        "webrtc_h264_hz": webrtc.h264_clock_hz,
        "webrtc_dcid": webrtc.dcid,
        "webrtc_uia_delta_bytes": webrtc.uia_delta_wire_bytes,
        "webrtc_cancel_bytes": webrtc.cancel_wire_bytes,
        "webrtc_opus_frames_rx": webrtc.opus_frames_received,
        "webrtc_h264_frames_rx": webrtc.h264_frames_received,
        "webrtc_zero_base64": webrtc.zero_base64_verified,
    }))
}

fn saved_model() -> ActiveModelConfig {
    let mut config = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .and_then(|root| std::fs::read(root.join("PWDS/SkyStrike/settings.json")).ok())
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .and_then(|v| serde_json::from_value::<ActiveModelConfig>(v["active_model"].clone()).ok())
        .unwrap_or_default();
    config.reset_verification();
    config
}

async fn live_probe(
    route: ProviderRoute,
    model: Option<&str>,
) -> Result<serde_json::Value, String> {
    let config = saved_model();
    let same = config.route == Some(route);
    let id = model
        .or_else(|| same.then_some(config.model_id.as_deref()).flatten())
        .unwrap_or_else(|| route.default_model());
    let base = same.then_some(config.base_url.as_deref()).flatten();
    let state = if route == ProviderRoute::ChatGptCodex {
        let path = std::env::var_os("PATH")
            .and_then(|path| {
                std::env::split_paths(&path)
                    .flat_map(|dir| ["codex.exe", "codex.cmd", "codex"].map(|name| dir.join(name)))
                    .find(|p| p.is_file())
            })
            .ok_or("Codex CLI was not found on PATH")?;
        verify_codex_identity(&path, id).await
    } else if route == ProviderRoute::ClaudeCode {
        verify_claude_identity(
            &find_claude_binary().ok_or("Claude Code not installed")?,
            id,
        )
        .await
    } else if route == ProviderRoute::GeminiCli {
        verify_gemini_identity(&find_gemini_binary().ok_or("Gemini CLI not installed")?, id).await
    } else {
        if route.requires_custom_base_url() && base.is_none_or(is_placeholder_base_url) {
            return Err("Configure the Azure deployment endpoint in SkyStrike first.".into());
        }
        let key = CredentialScope::new(route, base, Some(id)).and_then(|scope| scope.read());
        StreamingProviderClient::new()
            .verify_model_identity(route, base, key.as_deref(), id)
            .await
    };
    match state {
        ModelVerificationState::Verified {
            latency_ms,
            served_model,
            ..
        } => Ok(json!({
            "served_model":served_model,
            "route": route.id(), "model": id, "verified": true, "latency_ms": latency_ms
        })),
        other => Err(format!(
            "Live Environment Checks failed for {} / {id}: {other:?}",
            route.id()
        )),
    }
}

fn run_e2e_verify(
    approve_downloads: bool,
    verify_codex: bool,
    verify_provider: Option<String>,
    model: Option<String>,
) -> Result<serde_json::Value, String> {
    let models_root = default_models_root();
    let need_ort = resolve_onnxruntime_dylib(&models_root).is_none();
    let need_silero = !inspect_model_status(&models_root, VoiceModelId::SileroVadV4).is_ready();
    let need_parakeet =
        !inspect_model_status(&models_root, VoiceModelId::ParakeetV3Int8).is_ready();

    if (need_ort || need_silero || need_parakeet) && !approve_downloads {
        let left = skystrike_voice::models::required_runtime_and_model_bytes(
            &models_root,
            SpeechEngineKind::ParakeetV3,
        );
        return Err(format!(
            "Local voice setup needs {:.2} MB. Pass --approve-downloads to install the missing components.",
            left as f64 / 1e6
        ));
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Tokio init failed: {e}"))?;

    if need_ort || need_silero || need_parakeet {
        rt.block_on(async {
            if need_ort {
                download_onnxruntime_to(&models_root, |_| {})
                    .await
                    .map_err(|e| format!("ONNX Runtime download failed: {e}"))?;
            }
            if need_silero {
                download_model_to(&models_root, VoiceModelId::SileroVadV4, |_| {})
                    .await
                    .map_err(|e| format!("Silero VAD download failed: {e}"))?;
            }
            if need_parakeet {
                download_model_to(&models_root, VoiceModelId::ParakeetV3Int8, |_| {})
                    .await
                    .map_err(|e| format!("Parakeet V3 download failed: {e}"))?;
            }
            Ok::<(), String>(())
        })?;
    }

    let ort_path = resolve_onnxruntime_dylib(&models_root)
        .ok_or_else(|| "onnxruntime.dll not found in runtime/models directory".to_string())?;
    ensure_ort_initialized(&models_root, AcceleratorMode::Auto)
        .map_err(|e| format!("ensure_ort_initialized failed: {e}"))?;

    // Synthesize real spoken phrase via Windows TTS and resample to 16 kHz PCM16.
    let (tts_hz, tts_pcm) = synthesize_text_to_pcm16("scroll down", None)
        .map_err(|e| format!("Windows TTS input synthesis failed: {e}"))?;
    if tts_pcm.is_empty() {
        return Err("Windows TTS produced 0 PCM samples for 'scroll down'".into());
    }
    let mut pcm_16k = vec![0i16; 4000];
    pcm_16k.extend(resample_mono_i16(&tts_pcm, tts_hz, 16_000));
    pcm_16k.extend(vec![0i16; 4000]);

    // Transcribe real synthesized audio through Parakeet V3 via transcribe-rs.
    let mut recognizer = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
        models_root: models_root.clone(),
        engine: SpeechEngineKind::ParakeetV3,
        ..SpeechEngineConfig::default()
    });
    let stt_out = recognizer
        .transcribe_16k_pcm16(&pcm_16k)
        .map_err(|e| format!("Parakeet V3 transcription failed: {e}"))?;
    let transcript_clean = stt_out.text.trim().to_string();
    let lower = transcript_clean.to_ascii_lowercase();
    if transcript_clean.is_empty() || !(lower.contains("scroll") && lower.contains("down")) {
        return Err(format!(
            "Parakeet V3 transcript mismatch for 'scroll down': got '{transcript_clean}'"
        ));
    }

    // Run zero-LLM instant.match + SafetyGate on the real Parakeet transcript.
    let matched_cmd = match_instant(&transcript_clean, &InstantContext::default())
        .ok_or_else(|| format!("instant.match did not match '{transcript_clean}'"))?;
    if !matches!(
        matched_cmd,
        skystrike_core::ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -360
        }
    ) {
        return Err(format!("Expected one downward scroll, got {matched_cmd:?}"));
    }
    let safety_decision =
        SafetyGate.evaluate_with_permission(AgentMode::Drive, PermissionMode::Auto, &matched_cmd);
    if !matches!(safety_decision, SafetyDecision::Allow) {
        return Err(format!(
            "Expected SafetyDecision::Allow, got {safety_decision:?}"
        ));
    }

    // Verify SkyProto SHM ring + str0m WebRTC loopback.
    let proto_report = run_proto_selftest()?;

    // Verify DXGI/GPU + UIA supervisor + UIPI check.
    let gpus = detect_local_gpu_adapters();
    let mut dxgi_capture = DxgiScreenCapture::new(0);
    // The first 16 ms Desktop Duplication interval may be idle. Only retry an
    // empty interval, never turn a driver error or an absent frame into success.
    let frame_deadline = Instant::now() + std::time::Duration::from_millis(500);
    let (frame_ready, frame_status) = loop {
        match dxgi_capture.capture_bgra_frame() {
            Ok(Some(_)) => break (true, "Frame acquired".to_owned()),
            Ok(None) if Instant::now() < frame_deadline => continue,
            Ok(None) => break (false, "No frame within 500 ms".to_owned()),
            Err(error) => break (false, error),
        }
    };
    let uia_sup_ok =
        UiaPrefetchSupervisor::new(format!("Local\\SkyStrikeE2eUia-{}", std::process::id()))
            .is_ok();
    let target = capture_foreground_window(std::process::id()).map(|t| t.hwnd);
    let uipi = check_uipi_for_hwnd(target);

    // Verify two-way spoken TTS voice-back synthesis.
    let (reply_hz, reply_pcm) = synthesize_text_to_pcm16("Dry-Run: would scroll down.", None)
        .map_err(|e| format!("Windows TTS reply synthesis failed: {e}"))?;
    if reply_pcm.is_empty() {
        return Err("Windows TTS reply produced 0 PCM samples".into());
    }

    let mut checks = vec![];
    if verify_codex {
        checks.push(rt.block_on(live_probe(ProviderRoute::ChatGptCodex, model.as_deref()))?);
    }
    if let Some(name) = verify_provider {
        let route = if name == "active" {
            saved_model()
                .route
                .ok_or("Select a model or specify --verify-provider <id>.")?
        } else {
            ProviderRoute::ALL
                .iter()
                .copied()
                .find(|r| r.id().eq_ignore_ascii_case(&name))
                .ok_or_else(|| format!("Unknown provider ID: {name}"))?
        };
        checks.push(rt.block_on(live_probe(route, model.as_deref()))?);
    }
    Ok(json!({
        // Report the build revision, never the working directory of a running binary.
        "source_commit": option_env!("SKYSTRIKE_SOURCE_COMMIT").or(option_env!("GITHUB_SHA")),
        "tracked_changes": option_env!("SKYSTRIKE_TRACKED_CHANGES").and_then(|s| s.parse::<bool>().ok()),
        "status": if frame_ready && uia_sup_ok { "synthesized_ok" } else { "partial" },
        "synthesized_ok": true,
        "live_verified": false,
        "Live Environment Checks": {
            "onnxruntime_path": ort_path,
            "gpu_count": gpus.len(),
            "dxgi_frame_captured": frame_ready,
            "dxgi_status": frame_status,
            "uia_shared_memory_open": uia_sup_ok,
            "uipi_target_hwnd":target,
            "uipi_allowed":uipi.as_ref().map(|result|result.allowed),
            "uipi_status": if uipi.is_some() {"Target tested"}else{"No target tested"},
            "provider_inference": checks,
            "microphone_capture": "not tested",
            "desktop_execution": "not tested",
            "audible_playback": "not tested"
        },
        "Synthesized Component Checks": {
            "parakeet_ready": inspect_model_status(&models_root, VoiceModelId::ParakeetV3Int8).is_ready(),
            "silero_ready": inspect_model_status(&models_root, VoiceModelId::SileroVadV4).is_ready(),
            "input_tts_hz": tts_hz,
            "input_pcm_16k_samples": pcm_16k.len(),
            "stt_engine": stt_out.engine_used.id(),
            "stt_transcript": transcript_clean,
            "stt_ms": stt_out.stt_ms,
            "actual_accelerator": recognizer.actual_accelerator_label(),
            "instant_command": format!("{matched_cmd:?}"),
            "safety_decision": "allow",
            "reply_tts_hz": reply_hz,
            "reply_tts_pcm_samples": reply_pcm.len(),
            "proto_selftest": proto_report
        }
    }))
}

fn save_report(path: &std::path::Path, json: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, json)
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect => {
            let endpoints = enumerate_wasapi_endpoints().unwrap_or_default();
            let mix = probe_default_wasapi_mix_format().ok();
            let gpus = detect_local_gpu_adapters();
            let uipi =
                check_uipi_for_hwnd(capture_foreground_window(std::process::id()).map(|t| t.hwnd));
            let routes: Vec<&str> = ProviderRoute::ALL.iter().map(|r| r.id()).collect();
            let models_root = default_models_root();
            let speech_models: Vec<serde_json::Value> = inspect_catalog(&models_root)
                .into_iter()
                .map(|m| {
                    json!({
                        "slug": m.spec.slug,
                        "title": m.spec.title,
                        "license": m.spec.license,
                        "approx_size_mb": m.spec.approx_size_mb,
                        "path": m.path,
                        "status": m.status,
                    })
                })
                .collect();
            let tts_voices = enumerate_tts_voices();
            let report = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "skyproto_header_bytes": SKYPROTO_HEADER_LEN,
                "default_speech_engine": SpeechEngineKind::ParakeetV3.id(),
                "models_dir": models_root,
                "speech_models": speech_models,
                "tts_voices": tts_voices,
                "provider_routes": routes,
                "wasapi_endpoints": endpoints,
                "default_mix_format": mix,
                "gpu_adapters": gpus,
                "uipi": uipi.map(|u| json!({
                    "caller_rid": format!("0x{:04X}", u.caller_rid),
                    "target_rid": format!("0x{:04X}", u.target_rid),
                    "allowed": u.allowed,
                })),
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        Command::BenchIpc { iterations } => {
            let report = run_bench_ipc(iterations);
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        Command::DryRun {
            script,
            line,
            natural,
            mode,
            permission,
        } => {
            let text = if let Some(path) = script {
                match std::fs::read_to_string(&path) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Failed to read {}: {e}", path.display());
                        std::process::exit(2);
                    }
                }
            } else if let Some(l) = line {
                l
            } else {
                "scroll 0 -360\nclick 500 400\nwait 100".to_string()
            };
            let (results, has_block) = if let Some(phrase) = natural {
                let ctx = InstantContext {
                    cursor_pos: current_cursor_pos(),
                    ..Default::default()
                };
                let cmd = match parse_number_command(&phrase) {
                    Some(NumberCommand::Invalid) => Err(BADGE_HELP.into()),
                    Some(NumberCommand::Click(_)) => {
                        Err("Badge clicks require a visible Numbers overlay in SkyStrike.".into())
                    }
                    _ => match_instant(&phrase, &ctx)
                        .ok_or_else(|| "No instant command matched".to_string()),
                };
                evaluate_commands([cmd], mode.map(Into::into), permission.into())
            } else {
                evaluate_dry_run(&text, mode.map(Into::into), permission.into())
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "results": results, "blocked": has_block }))
                    .unwrap()
            );
            if has_block {
                std::process::exit(1);
            }
        }
        Command::VerifyUipi { hwnd } => match check_uipi_for_hwnd(if hwnd == 0 {
            capture_foreground_window(std::process::id()).map(|t| t.hwnd)
        } else {
            Some(hwnd)
        })
        .ok_or("No target tested")
        {
            Ok(u) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "caller_rid": format!("0x{:04X}", u.caller_rid),
                        "target_rid": format!("0x{:04X}", u.target_rid),
                        "allowed": u.allowed,
                    }))
                    .unwrap()
                );
                if !u.allowed {
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("UIPI check failed: {e}");
                std::process::exit(1);
            }
        },
        Command::ProtoSelftest => match run_proto_selftest() {
            Ok(report) => {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            }
            Err(e) => {
                eprintln!("proto-selftest failed: {e}");
                std::process::exit(1);
            }
        },
        Command::E2eVerify {
            approve_downloads,
            verify_codex,
            verify_provider,
            model,
            output,
        } => match run_e2e_verify(approve_downloads, verify_codex, verify_provider, model) {
            Ok(report) => {
                let json = serde_json::to_string_pretty(&report).unwrap();
                if let Some(path) = output
                    && let Err(e) = save_report(&path, &json)
                {
                    eprintln!("Could not write {}: {e}", path.display());
                    std::process::exit(1);
                }
                println!("{json}");
            }
            Err(e) => {
                eprintln!("e2e-verify failed: {e}");
                std::process::exit(1);
            }
        },
        Command::KittenBench { voice, phrase } => {
            let root = default_models_root();
            let load_start = Instant::now();
            let mut engine =
                match skystrike_voice::kitten_tts::KittenTtsEngine::load_from_root(&root) {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("kitten-bench load failed: {e}");
                        std::process::exit(1);
                    }
                };
            let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            let key =
                skystrike_voice::kitten_tts::parse_kitten_voice_key(&voice).unwrap_or("danny");
            let mut runs = Vec::new();
            let mut last_pcm = Vec::new();
            let mut last_audio_ms = 0.0;
            for _ in 0..3 {
                match engine.synthesize_pcm16(&phrase, key, 1.0) {
                    Ok((pcm, m)) => {
                        runs.push(m.synth_ms);
                        last_audio_ms = m.audio_ms;
                        last_pcm = pcm;
                    }
                    Err(e) => {
                        eprintln!("kitten-bench synthesis failed: {e}");
                        std::process::exit(1);
                    }
                }
            }
            let sum_sq: f64 = last_pcm
                .iter()
                .map(|&s| {
                    let v = f64::from(s) / 32768.0;
                    v * v
                })
                .sum();
            let rms = if last_pcm.is_empty() {
                0.0
            } else {
                (sum_sq / last_pcm.len() as f64).sqrt()
            };
            let warm_ms = runs.last().copied().unwrap_or(0.0);
            let rtf = if last_audio_ms > 0.0 {
                warm_ms / last_audio_ms
            } else {
                0.0
            };
            let report = json!({
                "voice": voice,
                "sample_rate_hz": skystrike_voice::kitten_tts::KITTEN_SAMPLE_RATE_HZ,
                "load_ms": (load_ms * 10.0).round() / 10.0,
                "run_synth_ms": runs.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
                "warm_synth_ms": (warm_ms * 10.0).round() / 10.0,
                "audio_ms": (last_audio_ms * 10.0).round() / 10.0,
                "rtf": (rtf * 1000.0).round() / 1000.0,
                "samples": last_pcm.len(),
                "rms": (rms * 10000.0).round() / 10000.0,
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        Command::BenchShootout => {
            let root = default_models_root();
            let ctx = InstantContext::default();

            // 1. Instant <10 us grammar match ("scroll down slowly")
            let iters = 5_000usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = match_instant("scroll down slowly", &ctx);
            }
            let instant_scroll_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / iters as f64;

            // 2. Zero-LLM deictic semantic target resolution over 300 realistic UIA elements
            let mut elements = Vec::with_capacity(300);
            elements.push(UiElement {
                runtime_id: vec![1, 1],
                name: "Address and search bar".into(),
                control_type: "Edit".into(),
                bounds: [260, 48, 1020, 84],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            });
            for i in 1..300_i32 {
                elements.push(UiElement {
                    runtime_id: vec![1, i + 10],
                    name: format!("Toolbar Action {i}"),
                    control_type: if i % 4 == 0 {
                        "TabItem".into()
                    } else {
                        "Button".into()
                    },
                    bounds: [
                        (i % 16) * 110,
                        100 + (i / 16) * 42,
                        (i % 16) * 110 + 96,
                        136 + (i / 16) * 42,
                    ],
                    is_enabled: true,
                    is_password: false,
                    is_selected: None,
                    is_checked: None,
                    is_expanded: None,
                });
            }
            let t1 = Instant::now();
            let mut deictic_hits = 0usize;
            for _ in 0..500 {
                if let Some(q) = parse_ui_target_query("hey you see that search bar?")
                    && resolve_ui_target_from_elements(&q, &elements).is_some()
                {
                    deictic_hits += 1;
                }
            }
            let deictic_uia_us = (t1.elapsed().as_secs_f64() * 1_000_000.0) / 500.0;

            // 3. Prompt compactness: FastUi vs DeepCreative
            let fast_prompt_bytes = system_prompt_for_tier(TaskTier::FastUi).len();
            let deep_prompt_bytes = system_prompt_for_tier(TaskTier::DeepCreative).len();
            let fast_tier_check = classify_task_tier("click settings", Some("chrome.exe"));
            let deep_tier_check =
                classify_task_tier("make a baseball bat in 3d", Some("blender.exe"));

            // 4. Live DXGI capture + 64x36 VisionFingerprint warm timing
            let mon_rect = skystrike_win::input::primary_or_cursor_monitor_rect();
            let _ =
                skystrike_win::capture::capture_desktop_vision_with_fingerprint(mon_rect, 1280, 76);
            let mut dxgi_ms = Vec::new();
            for _ in 0..3 {
                let td = Instant::now();
                if skystrike_win::capture::capture_desktop_vision_with_fingerprint(
                    mon_rect, 1280, 76,
                )
                .is_ok()
                {
                    dxgi_ms.push((td.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                }
            }

            // 5. KittenTTS warm ONNX vs 0 ms Static RAM PCM Clip Bank
            let _ = ensure_ort_initialized(&root, AcceleratorMode::CpuOnly);
            let kitten_warm_ms =
                skystrike_voice::kitten_tts::KittenTtsEngine::load_from_root(&root)
                    .ok()
                    .and_then(|mut eng| {
                        let _ = eng.synthesize_pcm16("This one?", "danny", 1.0);
                        eng.synthesize_pcm16("This one?", "danny", 1.0)
                            .ok()
                            .map(|(_, m)| (m.synth_ms * 10.0).round() / 10.0)
                    });
            skystrike_voice::kitten_tts::prewarm_background(root.clone());
            skystrike_voice::kitten_tts::prewarm_common_kitten_clips("kitten:danny");
            let mut clip_hit = false;
            for _ in 0..80 {
                if skystrike_voice::kitten_tts::lookup_cached_tts_clip("kitten:danny", "This one?")
                    .is_some()
                {
                    clip_hit = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let t_clip = Instant::now();
            let clip_hit = clip_hit
                && skystrike_voice::kitten_tts::lookup_cached_tts_clip("kitten:danny", "This one?")
                    .is_some();
            let clip_bank_us =
                (t_clip.elapsed().as_secs_f64() * 1_000_000.0 * 100.0).round() / 100.0;

            // 6. STT Head-to-Head: Parakeet V3 (64 ms pad, decoder_intra=1) vs Moonshine Base
            let sample_pcm = synthesize_text_to_pcm16("Scroll down slowly.", None)
                .ok()
                .map(|(hz, pcm)| {
                    let mut out = vec![0i16; 3200];
                    out.extend(resample_mono_i16(&pcm, hz, 16_000));
                    out.extend(std::iter::repeat_n(0i16, 4800));
                    out
                });
            let mut stt_parakeet_ms = None;
            let mut stt_parakeet_text = String::new();
            let mut stt_moonshine_ms = None;
            let mut stt_moonshine_text = String::new();
            if let Some(ref pcm16k) = sample_pcm {
                let mut rec_p = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
                    engine: SpeechEngineKind::ParakeetV3,
                    accelerator: AcceleratorMode::CpuOnly,
                    models_root: root.clone(),
                    ..Default::default()
                });
                let _ = rec_p.transcribe_16k_pcm16(pcm16k); // warmup
                if let Ok(out) = rec_p.transcribe_16k_pcm16(pcm16k) {
                    stt_parakeet_ms = Some((out.stt_ms * 10.0).round() / 10.0);
                    stt_parakeet_text = out.text;
                }

                let mut rec_m = LocalMultiEngineRecognizer::new(SpeechEngineConfig {
                    engine: SpeechEngineKind::Moonshine,
                    accelerator: AcceleratorMode::CpuOnly,
                    models_root: root.clone(),
                    ..Default::default()
                });
                let _ = rec_m.transcribe_16k_pcm16(pcm16k); // warmup
                if let Ok(out) = rec_m.transcribe_16k_pcm16(pcm16k) {
                    stt_moonshine_ms = Some((out.stt_ms * 10.0).round() / 10.0);
                    stt_moonshine_text = out.text;
                }
            }

            let report = json!({
                "instant_scroll_us": (instant_scroll_us * 100.0).round() / 100.0,
                "deictic_300_nodes_us": (deictic_uia_us * 100.0).round() / 100.0,
                "deictic_hits": deictic_hits,
                "prompt_fast_bytes": fast_prompt_bytes,
                "prompt_deep_bytes": deep_prompt_bytes,
                "prompt_compression_x": ((deep_prompt_bytes as f64 / fast_prompt_bytes as f64) * 100.0).round() / 100.0,
                "tier_click_settings": format!("{fast_tier_check:?}"),
                "tier_blender_bat": format!("{deep_tier_check:?}"),
                "dxgi_1280_with_fingerprint_ms": dxgi_ms,
                "kitten_warm_onnx_ms": kitten_warm_ms,
                "kitten_ram_clip_bank_hit": clip_hit,
                "kitten_ram_clip_bank_us": clip_bank_us,
                "stt_parakeet_v3_warm_ms": stt_parakeet_ms,
                "stt_parakeet_v3_text": stt_parakeet_text,
                "stt_moonshine_base_warm_ms": stt_moonshine_ms,
                "stt_moonshine_base_text": stt_moonshine_text,
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2e_aliases_preserve_provider_selection_and_output_path() {
        for (verb, flag) in [
            ("e2e", "--check-provider"),
            ("e2e-verify", "--verify-provider"),
        ] {
            let parsed = Cli::try_parse_from([
                "skystrike-cli",
                verb,
                flag,
                "chatgpt",
                "--output",
                "report.json",
            ])
            .unwrap();
            assert!(matches!(parsed.command, Command::E2eVerify {
                verify_provider: Some(id), output: Some(path), approve_downloads: false, verify_codex: false, ..
            } if id == "chatgpt" && path == std::path::Path::new("report.json")));
        }
    }

    #[test]
    fn bench_ipc_and_proto_selftest_succeed() {
        let bench = run_bench_ipc(64);
        assert_eq!(bench["iterations"], 64);

        let selftest = run_proto_selftest().expect("proto selftest");
        assert_eq!(selftest["status"], "ok");
    }

    #[test]
    fn dry_run_blocks_and_gates_risky_commands() {
        let (safe_items, safe_blocked) = evaluate_dry_run(
            "wait 50\nclick 100 100",
            Some(AgentMode::Drive),
            PermissionMode::Auto,
        );
        assert!(!safe_blocked);
        assert_eq!(safe_items[0]["decision"], "allow");

        let (ps_items, ps_blocked) = evaluate_dry_run(
            "type powershell -EncodedCommand AAA",
            Some(AgentMode::DryRun),
            PermissionMode::Auto,
        );
        assert!(!ps_blocked);
        assert_eq!(ps_items[0]["decision"], "confirm");

        let (_, js_blocked) = evaluate_dry_run(
            "open_url javascript:alert(1)",
            Some(AgentMode::Drive),
            PermissionMode::Auto,
        );
        assert!(js_blocked);
    }

    #[test]
    fn natural_and_script_modes_are_explicit() {
        let parsed =
            Cli::try_parse_from(["skystrike-cli", "dry-run", "--natural", "scroll down"]).unwrap();
        assert!(
            matches!(parsed.command,Command::DryRun{natural:Some(text),..} if text=="scroll down")
        );
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "dry-run",
                "--line",
                "wait 30",
                "--natural",
                "scroll down"
            ])
            .is_err()
        );
        assert!(evaluate_dry_run("", Some(AgentMode::Drive), PermissionMode::Auto).1);
        assert!(
            evaluate_dry_run(
                "scroll sideways",
                Some(AgentMode::Drive),
                PermissionMode::Auto
            )
            .1
        );
        let (commands, blocked) = evaluate_dry_run(
            "scroll 0 -360",
            Some(AgentMode::Drive),
            PermissionMode::Auto,
        );
        assert!(!blocked);
        assert_eq!(commands.len(), 1);
        assert!(
            commands[0]["command"]
                .as_str()
                .unwrap()
                .contains("dy: -360")
        );
        // The shared DSL also supports the explicit up/down aliases.
        assert_eq!(
            evaluate_dry_run("scroll down", Some(AgentMode::Drive), PermissionMode::Auto).0,
            commands
        );
    }

    #[test]
    fn cli_parses_e2e_verify_approve_downloads_flag() {
        let active =
            Cli::try_parse_from(["skystrike-cli", "e2e-verify", "--verify-provider"]).unwrap();
        assert!(matches!(
            active.command,
            Command::E2eVerify { verify_provider: Some(id), .. } if id == "active"
        ));
        let cli_default = Cli::try_parse_from(["skystrike-cli", "e2e-verify"]).unwrap();
        assert!(matches!(
            cli_default.command,
            Command::E2eVerify {
                approve_downloads: false,
                ..
            }
        ));

        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "e2e-verify",
                "--verify-codex",
                "--verify-provider",
                "ollama",
                "--model",
                "test"
            ])
            .is_ok()
        );
        let cli_approved =
            Cli::try_parse_from(["skystrike-cli", "e2e-verify", "--approve-downloads"]).unwrap();
        assert!(matches!(
            cli_approved.command,
            Command::E2eVerify {
                approve_downloads: true,
                ..
            }
        ));
    }

    #[test]
    fn keyboard_previews_never_grant_implicit_drive_authority() {
        let cmd = match_instant("find", &Default::default()).unwrap();
        let (natural, blocked) = evaluate_commands([Ok(cmd.clone())], None, PermissionMode::Auto);
        assert!(!blocked);
        assert_eq!(natural[0]["decision"], "confirm");
        let (line, blocked) = evaluate_dry_run("press Ctrl+F", None, PermissionMode::Auto);
        assert!(!blocked);
        assert_eq!(line[0]["decision"], "confirm");
        assert!(evaluate_commands([Ok(cmd)], Some(AgentMode::Drive), PermissionMode::Auto).1);
    }
}
