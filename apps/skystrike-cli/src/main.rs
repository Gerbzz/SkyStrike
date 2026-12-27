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
    AgentMode, CoordinateSpace,
    instant::{InstantContext, match_instant},
    parser::LineParser,
    safety::{PermissionMode, SafetyDecision, SafetyGate},
};
use skystrike_providers::router::ProviderRoute;
use skystrike_voice::{
    local_bridge::detect_local_gpu_adapters,
    models::{SpeechEngineKind, default_models_root, inspect_catalog},
    tts::enumerate_tts_voices,
    wasapi::{enumerate_wasapi_endpoints, probe_default_wasapi_mix_format},
};
use skystrike_win::input::check_uipi_integrity;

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
        #[arg(long)]
        line: Option<String>,
        #[arg(long, value_enum, default_value_t = ModeArg::Drive)]
        mode: ModeArg,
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
    mode: AgentMode,
    permission: PermissionMode,
) -> (Vec<serde_json::Value>, bool) {
    let mut parser = LineParser::new(CoordinateSpace::Pixels, 1920, 1080);
    let mut cmds = parser.feed_chunk(text);
    cmds.extend(parser.finish());
    let gate = SafetyGate;
    let mut has_block = false;
    let mut items = Vec::new();
    for res in cmds {
        match res {
            Ok(cmd) => {
                let verdict = gate.evaluate_with_permission(mode, permission, &cmd);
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

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect => {
            let endpoints = enumerate_wasapi_endpoints().unwrap_or_default();
            let mix = probe_default_wasapi_mix_format().ok();
            let gpus = detect_local_gpu_adapters();
            let uipi = check_uipi_integrity(0).ok();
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
                "scroll down\nclick 500 400\nwait 100".to_string()
            };
            let (results, has_block) = evaluate_dry_run(&text, mode.into(), permission.into());
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "results": results, "blocked": has_block }))
                    .unwrap()
            );
            if has_block {
                std::process::exit(1);
            }
        }
        Command::VerifyUipi { hwnd } => match check_uipi_integrity(hwnd) {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            AgentMode::Drive,
            PermissionMode::Auto,
        );
        assert!(!safe_blocked);
        assert_eq!(safe_items[0]["decision"], "allow");

        let (ps_items, ps_blocked) = evaluate_dry_run(
            "type powershell -EncodedCommand AAA",
            AgentMode::Drive,
            PermissionMode::Auto,
        );
        assert!(!ps_blocked);
        assert_eq!(ps_items[0]["decision"], "confirm");

        let (_, js_blocked) = evaluate_dry_run(
            "open_url javascript:alert(1)",
            AgentMode::Drive,
            PermissionMode::Auto,
        );
        assert!(js_blocked);
    }
}
