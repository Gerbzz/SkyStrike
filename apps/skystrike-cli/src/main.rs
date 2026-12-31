mod commands_wave_b;
mod commands_wave_c;
mod commands_wave_d;
mod dashboard;
mod exit_code;
mod mcp_runtime;
mod operators;
#[cfg(any(not(windows), feature = "portable-backend"))]
mod portable_backend;
mod relay;
mod supply;
mod terminal_feedback;

use std::path::PathBuf;
use std::time::Instant;

#[cfg(any(not(windows), feature = "portable-backend"))]
use crate::portable_backend as skystrike_win;
use clap::{Parser, Subcommand, ValueEnum};
use commands_wave_b::{
    SkillAction, open_live_vault, run_connect, run_credentials_delete, run_credentials_doctor,
    run_credentials_inspect, run_credentials_migrate, run_credentials_put_stdin, run_disconnect,
    run_doctor, run_skill,
};
use commands_wave_c::{
    GroundingBenchMode, GroundingBenchOptions, GuardrailCliOptions, run_bench_grounding,
    run_guardrail_status, run_guardrail_verify,
};
use commands_wave_d::{AttachCliOptions, RecordAction, RecordCliOptions, run_attach, run_record};
use exit_code::ExitStatusCode;
use mcp_runtime::{McpCommandOptions, run_mcp_command};
use serde_json::json;
use skyproto::{
    frame::{FrameFlags, Lane, SKYPROTO_HEADER_LEN, decode_frame, encode_frame_into},
    security::{
        ControlWatchdog, FrameBudget, HandoffIsolation, current_user_sid, user_only_pipe_sddl,
        validate_pipe_endpoint,
    },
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
    op_journal::{OperationJournalStore, OperationResource, OperationStatus},
    parser::{LineParser, TaskTier, classify_task_tier, system_prompt_for_tier},
    region_guard::BoundariesConfig,
    safety::{PermissionMode, SafetyDecision, SafetyGate},
    signing::{
        KeyStatus, PinnedKey, RELEASE_SIGNING_KEYS, ReleaseSignature, TrustAnchor, compute_key_id,
    },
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
    contained_process::{ProcessIdentity, TrustedExe},
    hooks::current_cursor_pos,
    input::check_uipi_for_hwnd,
    private_fs::{Win32SecurityOps, validate_png},
    uia_worker::{UiaPrefetchSupervisor, capture_foreground_window},
};

#[derive(Debug, Parser)]
#[command(
    name = "skystrike-cli",
    version,
    about = "SkyStrike MCP server, coding-agent configurator, credential vault, diagnostics, and IPC/codec CLI"
)]
struct Cli {
    /// Emit strictly pure machine-readable JSON on stdout (diagnostics go to stderr).
    #[arg(long, global = true, default_value_t = false)]
    json: bool,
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
    /// Run one isolated coding-agent turn via a request-capped loopback model, reading stdin.
    Relay(relay::Options),
    #[command(flatten)]
    Supply(supply::Command),
    #[command(flatten)]
    Operator(operators::Command),
    /// Verify a manifest, or publish a new directory after confirming the manifest digest.
    Transfer {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        destination: PathBuf,
        #[arg(long)]
        approve_manifest: Option<String>,
    },
    /// Inspect a transfer claim before retrying an interrupted publication.
    TransferStatus {
        #[arg(long)]
        destination: PathBuf,
    },
    /// Use an isolated browser to download a pinned HTTPS attachment into a new directory.
    #[cfg(all(windows, not(feature = "portable-backend")))]
    DownloadVerified {
        #[arg(long)]
        url: String,
        #[arg(long)]
        destination: PathBuf,
        #[arg(long)]
        sha256: String,
    },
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
        /// Natural language, quoted or split into words. Never executes input.
        #[arg(value_name = "COMMAND", num_args = 1.., conflicts_with_all = ["line","script","natural"])]
        phrase: Vec<String>,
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
    /// Release artifact integrity and Ed25519 signature verification commands.
    Release {
        #[command(subcommand)]
        action: ReleaseCommand,
    },
    /// Serve SkyStrike's dual-protocol inbound MCP server (DXGI + SHM UIA + ConPTY + CDP) over stdio.
    Mcp {
        #[command(subcommand)]
        registry: Option<operators::Registry>,
        /// Require a live SkyStrike host IPC binding (SKYSTRIKE_IPC_ENDPOINT + SKYSTRIKE_IPC_INSTANCE).
        #[arg(long, conflicts_with_all = ["headless", "print_config"])]
        attach_only: bool,
        /// Run standalone headless in-process without requiring a desktop GUI instance.
        #[arg(long, conflicts_with_all = ["attach_only", "print_config"])]
        headless: bool,
        /// Print a copy/paste MCP configuration snippet for one host (or all 7 hosts if omitted).
        #[arg(long, num_args = 0..=1, default_missing_value = "")]
        print_config: Option<String>,
        /// Execution mode for desktop actuation. Drive requires explicit selection.
        #[arg(long, value_enum, default_value_t = ModeArg::Guide)]
        mode: ModeArg,
        /// Working directory for the persistent ConPTY terminal and shell-free FileOps.
        #[arg(long)]
        cwd: Option<PathBuf>,
    },
    /// Atomically register SkyStrike's MCP server in a coding agent's configuration file.
    Connect {
        /// Host coding agent: claude-code, codex, cursor, antigravity, gemini-cli, opencode, github-copilot.
        host: String,
        /// Override path to the host's config file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Override executable path registered in the host config (defaults to current skystrike-cli).
        #[arg(long)]
        binary: Option<PathBuf>,
    },
    /// Atomically remove SkyStrike's managed MCP server entry from a coding agent's configuration file.
    Disconnect {
        /// Host coding agent: claude-code, codex, cursor, antigravity, gemini-cli, opencode, github-copilot.
        host: String,
        /// Override path to the host's config file.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Expected binary path of the managed entry (defaults to current skystrike-cli).
        #[arg(long)]
        binary: Option<PathBuf>,
    },
    /// Install, uninstall, or inspect SkyStrike's SHA-256 manifest-verified SKILL.md.
    Skill {
        #[command(subcommand)]
        action: SkillCommand,
    },
    /// Manage versioned DPAPI credential references (`sky1:...`), audit inline literals, and CAS-migrate configs.
    Credentials {
        /// Override vault directory (defaults to %APPDATA%\PWDS\SkyStrike\vault).
        #[arg(long, global = true)]
        vault_dir: Option<PathBuf>,
        #[command(subcommand)]
        action: CredentialsCommand,
    },
    /// Explicit text-only identity probe. No screenshot, agent action, or provider fallback.
    Provider {
        #[command(subcommand)]
        action: ProviderCommand,
    },
    /// Print SkyStrike's MCP and native tool schemas, without starting a server.
    Tools,
    /// Run live Wave A/B/C diagnostics across OS/DXGI/UIPI/MCP/ConPTY/CDP/Vault/ModelProxy/Grounder/Guardrail with typed exit codes.
    Doctor {
        /// Check configured identity evidence and local permissions without inference.
        #[arg(long)]
        auth: bool,
        /// Override vault directory for live DPAPI probe.
        #[arg(long)]
        vault_dir: Option<PathBuf>,
    },
    /// Inspect and verify Wave C prompt-injection input guardrails (local screener + fail-closed `/v1/checks`).
    Guardrail {
        #[command(subcommand)]
        action: GuardrailCommand,
    },
    /// Run deterministic Wave C benchmark suites (`grounding`).
    Bench {
        #[command(subcommand)]
        action: BenchCommand,
    },
    /// Attach an interactive detached-stdin operator console (`/pause`, `/resume`, `/stop`, `/status`, `/quit`).
    Attach {
        /// Optional SkyProto IPC endpoint (`\\.\pipe\skystrike-...` or Unix control socket); defaults to $SKYSTRIKE_IPC_ENDPOINT or local console.
        #[arg(long)]
        endpoint: Option<String>,
        /// Execute a single slash command (`/pause`, `/resume`, `/stop`, `/status`, `/quit`) non-interactively and exit.
        #[arg(long)]
        once: Option<String>,
        /// IPC exchange timeout in milliseconds (default: 2000).
        #[arg(long, default_value_t = 2_000)]
        timeout_ms: u32,
        /// Forward `ControlRequest::Shutdown` to the host when `/quit` is issued.
        #[arg(long, default_value_t = false)]
        shutdown_host: bool,
    },
    /// Pure-Rust operator MP4 screen recording (`probe`, `status`, `start`, `stop`) with `ProtectedPaused` black keyframes + silence zeroing.
    Record {
        /// Output directory for MP4 recordings (defaults to ~/Videos/SkyStrike).
        #[arg(long, global = true)]
        output_dir: Option<PathBuf>,
        /// Video frame rate in FPS (default: 30).
        #[arg(long, global = true, default_value_t = 30)]
        fps: u32,
        /// Exclude SkyStrike HUD chrome (clean recording mode; fails closed if HUD leaks).
        #[arg(long, global = true, default_value_t = false)]
        no_hud: bool,
        /// Disable 48 kHz dual-source AudioMixer capture.
        #[arg(long, global = true, default_value_t = false)]
        no_audio: bool,
        /// Optional disk usage quota in MiB for the output directory.
        #[arg(long, global = true)]
        max_disk_mb: Option<u64>,
        #[command(subcommand)]
        action: RecordCommand,
    },
}

#[derive(Debug, Subcommand)]
enum ProviderCommand {
    /// Send only a fixed, short verification prompt to the named provider.
    Test {
        route: String,
        /// Probe transport only, without a prompt, account token or inference.
        #[arg(long)]
        transport_only: bool,
        #[arg(long, required_unless_present = "transport_only")]
        model: Option<String>,
    },
}

#[derive(Debug, clap::Subcommand)]
enum RecordCommand {
    /// Probe native H.264 + AAC Media Foundation / OS recording backend availability.
    Probe,
    /// Inspect the recording output directory, MP4 count, disk usage, and encoder readiness.
    Status,
    /// Start a bounded pure-Rust MP4 recording session with optional `ProtectedPaused` verification.
    Start {
        /// Recording duration in seconds before finalizing atomically (default: 5).
        #[arg(long, default_value_t = 5)]
        duration_secs: u64,
        /// Immediately exercise `ProtectedPaused` black CleanPoint keyframe + PCM silence zeroing.
        #[arg(long, default_value_t = false)]
        protected_pause: bool,
    },
    /// Stop an active CLI recording session or report idle status.
    Stop,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum GroundingModeArg {
    SinglePass,
    TwoPass,
    Compare,
}

impl From<GroundingModeArg> for GroundingBenchMode {
    fn from(value: GroundingModeArg) -> Self {
        match value {
            GroundingModeArg::SinglePass => Self::SinglePass,
            GroundingModeArg::TwoPass => Self::TwoPass,
            GroundingModeArg::Compare => Self::Compare,
        }
    }
}

#[derive(Debug, Subcommand)]
enum GuardrailCommand {
    /// Save a loopback verifier for the desktop. Use enable separately.
    Configure {
        #[arg(long)]
        remote_url: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        config_id: Option<String>,
    },
    /// Require the configured verifier before planning. Failure blocks requests.
    Enable,
    /// Disable the optional verifier. Built-in screening stays active.
    Disable,
    /// Inspect active local/remote input guardrail policy and run zero-network local self-tests.
    Status {
        /// Optional JSON file containing an `InputRailConfig`.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional remote `/v1/checks` base URL override (https:// or loopback http://).
        #[arg(long)]
        remote_url: Option<String>,
        /// Optional remote safety classifier model ID override.
        #[arg(long)]
        model: Option<String>,
        /// Optional remote guardrails config_id override.
        #[arg(long)]
        config_id: Option<String>,
        /// Enable fail-closed remote `/v1/checks` screening.
        #[arg(long, default_value_t = false)]
        enable_remote: bool,
    },
    /// Run fail-closed startup benign-probe verification against local and (when enabled) remote `/v1/checks`.
    Verify {
        /// Optional JSON file containing an `InputRailConfig`.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional remote `/v1/checks` base URL override (https:// or loopback http://).
        #[arg(long)]
        remote_url: Option<String>,
        /// Optional remote safety classifier model ID override.
        #[arg(long)]
        model: Option<String>,
        /// Optional remote guardrails config_id override.
        #[arg(long)]
        config_id: Option<String>,
        /// Enable fail-closed remote `/v1/checks` screening.
        #[arg(long, default_value_t = false)]
        enable_remote: bool,
        /// Custom benign probe phrase (defaults to "Hello").
        #[arg(long)]
        probe_text: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    /// Round-trip a synthetic scroll through SkyProto lane 1 with lossless move rectangles.
    Scroll,
    /// Run inscribed-circle GroundingBench comparing single-pass vs RefineMode::Auto 2-pass 1:1 zoom + WinRT OCR probe.
    Grounding {
        /// Number of dense <=20px toolbar/ribbon targets to score (3..=120).
        #[arg(long, default_value_t = 24)]
        cases: usize,
        /// Fixture viewport width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,
        /// Fixture viewport height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,
        /// Evaluation mode: single-pass, two-pass, or compare (default).
        #[arg(long, value_enum, default_value_t = GroundingModeArg::Compare)]
        mode: GroundingModeArg,
    },
}

#[derive(Debug, Subcommand)]
enum SkillCommand {
    /// Install or upgrade embedded SKILL.md and .skystrike-skill-manifest.json.
    Install {
        /// Target a specific host coding agent's skills folder.
        #[arg(long, conflicts_with_all = ["all", "shared", "dir"])]
        host: Option<String>,
        /// Target all 7 coding-agent hosts plus shared ~/.agents/skills/skystrike.
        #[arg(long, conflicts_with_all = ["host", "shared", "dir"])]
        all: bool,
        /// Target ~/.agents/skills/skystrike (default when no target flag is set).
        #[arg(long, conflicts_with_all = ["host", "all", "dir"])]
        shared: bool,
        /// Target an explicit directory path.
        #[arg(long, conflicts_with_all = ["host", "all", "shared"])]
        dir: Option<PathBuf>,
        /// Overwrite locally modified or unmanaged SKILL.md files.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Remove installed SKILL.md and manifest (refuses locally modified files unless --force).
    Uninstall {
        #[arg(long, conflicts_with_all = ["all", "shared", "dir"])]
        host: Option<String>,
        #[arg(long, conflicts_with_all = ["host", "shared", "dir"])]
        all: bool,
        #[arg(long, conflicts_with_all = ["host", "all", "dir"])]
        shared: bool,
        #[arg(long, conflicts_with_all = ["host", "all", "shared"])]
        dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Audit installed SKILL.md files against embedded SHA-256 and manifests.
    Status {
        #[arg(long, conflicts_with_all = ["all", "shared", "dir"])]
        host: Option<String>,
        #[arg(long, conflicts_with_all = ["host", "shared", "dir"])]
        all: bool,
        #[arg(long, conflicts_with_all = ["host", "all", "dir"])]
        shared: bool,
        #[arg(long, conflicts_with_all = ["host", "all", "shared"])]
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum CredentialsCommand {
    /// Inspect version states without revealing secrets.
    Generations,
    /// Write the stored bytes to a pipe only when explicitly requested.
    Read {
        #[arg(long, alias = "ref")]
        reference: String,
        #[arg(long, required = true)]
        raw: bool,
    },
    /// Run a live RAII DPAPI vault self-test probe and inspect generation journal health.
    Doctor,
    /// Store a secret read from stdin into the versioned DPAPI vault and print its `sky1:...` reference.
    Put {
        /// Credential family (`^[a-z][a-z0-9_-]{0,31}$`, e.g. `mcp-auth`, `oauth-token`).
        #[arg(long)]
        family: String,
        /// Resource identifier hashed into the reference (e.g. `github`, `openai`).
        #[arg(long)]
        resource: String,
        /// Read secret bytes strictly from stdin (default and only supported input channel).
        #[arg(long, default_value_t = true)]
        stdin: bool,
    },
    /// Delete a stored credential reference after verifying no active config or consumer still references it.
    Delete {
        /// Versioned credential reference (`sky1:<ns>:<family>:<sha256>:<gen>`).
        #[arg(long, alias = "ref")]
        reference: String,
        /// Additional directories or files to scan for active consumer references.
        #[arg(long = "scan-root")]
        scan_roots: Vec<PathBuf>,
    },
    /// Audit a configuration or key file for inline secret literals versus `sky1:...` references.
    Inspect {
        /// Path to the JSON config or key file to audit.
        #[arg(long)]
        path: PathBuf,
    },
    /// Atomically migrate inline secret literals inside a JSON config file into the DPAPI vault with CAS protection.
    Migrate {
        /// Path to the JSON config file to migrate.
        #[arg(long)]
        path: PathBuf,
        /// Credential family assigned to migrated secrets (default: `config-secret`).
        #[arg(long, default_value = "config-secret")]
        family: String,
    },
}

#[derive(Debug, Subcommand)]
enum ReleaseCommand {
    /// Verify release directory artifacts (PE32+, ICO, PNG bomb/IEND, symlinks, forbidden files, and Ed25519 signatures).
    VerifyArtifacts {
        /// Release artifact directory to verify.
        #[arg(long)]
        dir: PathBuf,
        /// Optional detached Ed25519 signature file (`v1:<key_id>:<sig>`).
        #[arg(long)]
        signature: Option<PathBuf>,
        /// Signed payload file matching `--signature` (e.g. `skystrike-update.json`).
        #[arg(long, requires = "signature")]
        payload: Option<PathBuf>,
        /// Optional hex-encoded 32-byte Ed25519 public key overriding the builtin release trust anchor.
        #[arg(long)]
        pubkey_hex: Option<String>,
        /// Maximum permitted `.exe` artifact size in MiB (default: 25.0).
        #[arg(long, default_value_t = 25.0)]
        max_exe_mib: f64,
        /// Optional directory in which to record an atomic hash-chained verification operation journal.
        #[arg(long)]
        journal_dir: Option<PathBuf>,
    },
}

fn bench_scroll() -> Result<serde_json::Value, skyproto::ProtoError> {
    use skyproto::tiles::*;
    let (w, h, d) = (512u32, 384u32, 32u32);
    let raster = |offset: u32| {
        (0..(w * h))
            .flat_map(|i| {
                let row = i / w + offset;
                if row % 16 < 8 && ((i % w) / 12 + row / 16) % 5 < 3 {
                    [206u8, 192, 144, 255]
                } else {
                    [36, 26, 20, 255]
                }
            })
            .collect::<Vec<_>>()
    };
    let mut old = raster(0);
    let new = raster(d);
    let raw = encode_tile_packet(&packetize_dirty_tiles(
        &new,
        w,
        h,
        &[DirtyRect {
            x: 0,
            y: 0,
            w: w as i32,
            h: h as i32,
        }],
        1.,
    )?)?;
    let sparse = packetize_compressed_tiles(
        &new,
        w,
        h,
        &[DirtyRect {
            x: 0,
            y: (h - d) as i32,
            w: w as i32,
            h: d as i32,
        }],
        &[CopyRectOp {
            src_x: 0,
            src_y: d as i32,
            dst_x: 0,
            dst_y: 0,
            width: w,
            height: h - d,
        }],
        1.,
    )?;
    let mut frame = Vec::new();
    encode_frame_into(
        Lane::Visual,
        FrameFlags::DELTA,
        1,
        0,
        sparse.dirty_tiles.len() as u32,
        &encode_tile_packet(&sparse)?,
        &mut frame,
    )?;
    let (_, payload) = skyproto::frame::decode_frame(&frame)?;
    apply_tile_packet(&mut old, w, h, &decode_tile_packet(payload)?)?;
    if old != new {
        return Err(skyproto::ProtoError::Codec(
            "Scroll round-trip failed".into(),
        ));
    }
    Ok(
        json!({"lossless":true,"raw_bytes":raw.len()+SKYPROTO_HEADER_LEN,"wire_bytes":frame.len(),"ratio":(raw.len()+SKYPROTO_HEADER_LEN) as f64/frame.len() as f64}),
    )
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
                    "command": format!("{cmd:?}"), "policy_mode": policy, "executed": false,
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

    // Verify Wave A SkyProto IPC security primitives (SDDL, FrameBudget, ControlWatchdog, HandoffIsolation).
    let sample_pipe = skyproto::pipe::control_pipe_name(pid);
    validate_pipe_endpoint(&sample_pipe).map_err(|e| e.to_string())?;
    let sddl_checked = current_user_sid()
        .and_then(|sid| user_only_pipe_sddl(&sid))
        .is_ok();
    let budget = FrameBudget::new(4096);
    {
        let reservation = budget.reserve(1024).map_err(|e| e.to_string())?;
        if budget.used() != 1024 {
            return Err("FrameBudget reserve accounting mismatch".into());
        }
        drop(reservation);
    }
    if budget.used() != 0 {
        return Err("FrameBudget RAII refund mismatch".into());
    }
    let t0 = tokio::time::Instant::now();
    let mut watchdog = ControlWatchdog::new(1, 1, t0);
    let t1 = t0 + skyproto::security::HEARTBEAT_INTERVAL;
    let challenge = watchdog
        .poll(t1)
        .map_err(|e| e.to_string())?
        .ok_or("ControlWatchdog failed to emit heartbeat challenge")?;
    watchdog.respond(challenge, t1).map_err(|e| e.to_string())?;
    let isolation = HandoffIsolation::new();
    let isolation_active = !isolation.is_isolated();

    Ok(json!({
        "status": "ok",
        "skyproto_header_bytes": SKYPROTO_HEADER_LEN,
        "shm_ring_checked": true,
        "uia_shm_arena_gen": generation,
        "tile_packet_bytes": encoded.len(),
        "security_sddl_checked": sddl_checked,
        "security_frame_budget_ok": true,
        "security_watchdog_ok": !watchdog.is_control_lost(t1),
        "security_handoff_isolation_ok": isolation_active,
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

fn decode_hex_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(format!(
            "expected 64-char hex Ed25519 public key, got {} chars",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
    let nibble = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex character '{}'", b as char)),
        }
    };
    for i in 0..32 {
        out[i] = (nibble(bytes[2 * i])? << 4) | nibble(bytes[2 * i + 1])?;
    }
    Ok(out)
}

fn is_forbidden_release_artifact(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".pdb")
        || lower.ends_with(".part")
        || lower.ends_with(".tmp")
        || lower.ends_with(".key")
        || lower.ends_with(".pem")
        || lower == "hive.md"
        || lower == ".env"
        || lower.starts_with(".tmp")
}

fn verify_pe32_plus_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return Err("missing DOS MZ header".into());
    }
    let pe_offset = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
    if pe_offset
        .checked_add(26)
        .is_none_or(|end| end > bytes.len())
    {
        return Err("PE header offset out of bounds".into());
    }
    if &bytes[pe_offset..pe_offset + 4] != b"PE\0\0" {
        return Err("missing PE\\0\\0 signature".into());
    }
    let opt_magic = u16::from_le_bytes(bytes[pe_offset + 24..pe_offset + 26].try_into().unwrap());
    if opt_magic != 0x020B {
        return Err(format!(
            "expected PE32+ optional header magic 0x020B, found 0x{opt_magic:04X}"
        ));
    }
    Ok(())
}

fn verify_ico_header(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 6 {
        return Err("truncated ICO header".into());
    }
    let reserved = u16::from_le_bytes([bytes[0], bytes[1]]);
    let ico_type = u16::from_le_bytes([bytes[2], bytes[3]]);
    let count = u16::from_le_bytes([bytes[4], bytes[5]]);
    if reserved != 0 || ico_type != 1 || count == 0 {
        return Err(format!(
            "invalid ICO header (reserved={reserved}, type={ico_type}, count={count})"
        ));
    }
    Ok(())
}

fn open_verified_release_file(path: &std::path::Path) -> Result<(std::fs::File, u64), String> {
    let meta = Win32SecurityOps::reject_reparse_point(path)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("file does not exist: {}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("non-regular file rejected: {}", path.display()));
    }
    let mut opts = std::fs::File::options();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.open(path).map_err(|e| format!("open failed: {e}"))?;
    #[cfg(all(windows, not(feature = "portable-backend")))]
    {
        let id = Win32SecurityOps::query_file_identity(&file)
            .map_err(|e| format!("handle identity check failed: {e}"))?;
        if id.number_of_links != 1 {
            return Err(format!(
                "hardlink rejected (nNumberOfLinks={})",
                id.number_of_links
            ));
        }
    }
    let len = file
        .metadata()
        .map_err(|e| format!("metadata failed: {e}"))?
        .len();
    Ok((file, len))
}

fn read_verified_release_bytes(path: &std::path::Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let (mut file, _) = open_verified_release_file(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("read failed: {e}"))?;
    Ok(bytes)
}

fn verify_release_artifacts(
    dir: &std::path::Path,
    signature: Option<&std::path::Path>,
    payload: Option<&std::path::Path>,
    pubkey_hex: Option<&str>,
    max_exe_mib: f64,
    journal_dir: Option<&std::path::Path>,
) -> Result<serde_json::Value, String> {
    let root_meta = Win32SecurityOps::reject_reparse_point(dir)
        .map_err(|e| format!("root directory security check failed: {e}"))?
        .ok_or_else(|| format!("release directory does not exist: {}", dir.display()))?;
    if !root_meta.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }

    let max_exe_bytes = (max_exe_mib.max(0.1) * 1024.0 * 1024.0) as u64;
    let mut stack = vec![dir.to_path_buf()];
    let mut files_checked = 0usize;
    let mut pe_verified = 0usize;
    let mut png_verified = 0usize;
    let mut ico_verified = 0usize;
    let mut violations = Vec::<String>::new();

    while let Some(current) = stack.pop() {
        let entries = std::fs::read_dir(&current)
            .map_err(|e| format!("read_dir({}) failed: {e}", current.display()))?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| format!("directory entry error: {e}"))?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = path
                .strip_prefix(dir)
                .unwrap_or(&path)
                .display()
                .to_string();

            let meta = match Win32SecurityOps::reject_reparse_point(&path) {
                Ok(Some(m)) => m,
                Ok(None) => {
                    violations.push(format!("{rel}: disappeared during verification"));
                    continue;
                }
                Err(e) => {
                    violations.push(format!("{rel}: {e}"));
                    continue;
                }
            };

            if is_forbidden_release_artifact(&name) {
                violations.push(format!("{rel}: forbidden release artifact"));
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
                continue;
            }
            if !meta.is_file() {
                violations.push(format!("{rel}: non-regular file rejected"));
                continue;
            }

            let (mut file, file_len) = match open_verified_release_file(&path) {
                Ok(opened) => opened,
                Err(e) => {
                    violations.push(format!("{rel}: {e}"));
                    continue;
                }
            };

            files_checked += 1;
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            match ext.as_str() {
                "exe" | "dll" => {
                    if ext == "exe" && file_len > max_exe_bytes {
                        violations.push(format!(
                            "{rel}: executable size {:.2} MiB exceeds {:.2} MiB ceiling",
                            file_len as f64 / (1024.0 * 1024.0),
                            max_exe_mib
                        ));
                    }
                    let mut bytes = Vec::new();
                    match std::io::Read::read_to_end(&mut file, &mut bytes) {
                        Ok(_) => {
                            if let Err(e) = verify_pe32_plus_header(&bytes) {
                                violations.push(format!("{rel}: invalid PE32+: {e}"));
                            } else {
                                pe_verified += 1;
                            }
                        }
                        Err(e) => violations.push(format!("{rel}: read failed: {e}")),
                    }
                }
                "png" => {
                    let mut bytes = Vec::new();
                    match std::io::Read::read_to_end(&mut file, &mut bytes) {
                        Ok(_) => {
                            if let Err(e) = validate_png(&bytes) {
                                violations.push(format!("{rel}: PNG validation failed: {e}"));
                            } else {
                                png_verified += 1;
                            }
                        }
                        Err(e) => violations.push(format!("{rel}: read failed: {e}")),
                    }
                }
                "ico" => {
                    let mut bytes = Vec::new();
                    match std::io::Read::read_to_end(&mut file, &mut bytes) {
                        Ok(_) => {
                            if let Err(e) = verify_ico_header(&bytes) {
                                violations.push(format!("{rel}: invalid ICO: {e}"));
                            } else {
                                ico_verified += 1;
                            }
                        }
                        Err(e) => violations.push(format!("{rel}: read failed: {e}")),
                    }
                }
                _ => {}
            }
        }
    }

    // Optional explicit or auto-discovered detached Ed25519 signature verification.
    let auto_payload = dir.join("skystrike-update.json");
    let auto_sig = dir.join("skystrike-update.json.sig");
    let effective_sig = signature
        .map(std::path::Path::to_path_buf)
        .or_else(|| auto_sig.is_file().then_some(auto_sig));
    let effective_payload = payload
        .map(std::path::Path::to_path_buf)
        .or_else(|| auto_payload.is_file().then_some(auto_payload));

    let mut signature_verified = false;
    let mut verified_key_label: Option<String> = None;

    if let Some(sig_path) = effective_sig {
        let Some(payload_path) = effective_payload else {
            violations.push(format!(
                "signature {} present without matching payload",
                sig_path.display()
            ));
            return Err(format!(
                "release verification failed with {} violation(s): {}",
                violations.len(),
                violations.join("; ")
            ));
        };
        let sig_bytes = read_verified_release_bytes(&sig_path)
            .map_err(|e| format!("signature {} security/read error: {e}", sig_path.display()))?;
        let sig_raw = String::from_utf8(sig_bytes)
            .map_err(|e| format!("signature {} is not valid UTF-8: {e}", sig_path.display()))?;
        let payload_bytes = read_verified_release_bytes(&payload_path).map_err(|e| {
            format!(
                "payload {} security/read error: {e}",
                payload_path.display()
            )
        })?;
        let parsed_sig = ReleaseSignature::parse_wire_str(&sig_raw)
            .map_err(|e| format!("invalid detached signature {}: {e}", sig_path.display()))?;

        let verify_res = if let Some(hex_key) = pubkey_hex {
            let pk = decode_hex_32(hex_key)?;
            let pinned = [PinnedKey {
                key_id: compute_key_id(&pk),
                public_key: pk,
                status: KeyStatus::Active,
                label: "cli-override-pubkey",
            }];
            let anchor = TrustAnchor::new(&pinned).map_err(|e| e.to_string())?;
            anchor.verify_update(&payload_bytes, &parsed_sig)
        } else {
            TrustAnchor::builtin_release().verify_update(&payload_bytes, &parsed_sig)
        };
        match verify_res {
            Ok(verified) => {
                signature_verified = true;
                verified_key_label = Some(verified.label.to_owned());
            }
            Err(e) => violations.push(format!("Ed25519 signature verification failed: {e}")),
        }
    }

    if let Some(jdir) = journal_dir {
        let journal_file = jdir.join("release-verify.jsonl");
        let mut store =
            OperationJournalStore::open_or_create(&journal_file).map_err(|e| e.to_string())?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let op_id = format!("release-verify-{now_ms}");
        let res = OperationResource::new("release", "artifacts").map_err(|e| e.to_string())?;
        let status = if violations.is_empty() {
            OperationStatus::Completed
        } else {
            OperationStatus::Failed
        };
        let summary_payload = skystrike_core::ledger::json_codec::JsonValue::object([(
            "files_checked",
            skystrike_core::ledger::json_codec::JsonValue::UInt(files_checked as u64),
        )]);
        store
            .append_begin(
                &op_id,
                res,
                "verify_artifacts",
                "verifying",
                summary_payload.clone(),
                now_ms,
            )
            .map_err(|e| format!("operation journal begin failed: {e}"))?;
        store
            .append_terminal(&op_id, "finished", status, summary_payload, now_ms)
            .map_err(|e| format!("operation journal finish failed: {e}"))?;
    }

    let report = json!({
        "status": if violations.is_empty() { "verified" } else { "failed" },
        "dir": dir,
        "files_checked": files_checked,
        "pe32_plus_verified": pe_verified,
        "png_verified": png_verified,
        "ico_verified": ico_verified,
        "signature_verified": signature_verified,
        "verified_key_label": verified_key_label,
        "max_exe_mib": max_exe_mib,
        "violations": violations,
    });
    if !violations.is_empty() {
        return Err(serde_json::to_string_pretty(&report).unwrap());
    }
    Ok(report)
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
        let progress = terminal_feedback::TerminalProgressBar::new();
        rt.block_on(async {
            if need_ort {
                download_onnxruntime_to(&models_root, |p| {
                    progress.update("ONNX Runtime", p.downloaded_bytes, p.total_bytes)
                })
                .await
                .map_err(|e| format!("ONNX Runtime download failed: {e}"))?;
            }
            if need_silero {
                download_model_to(&models_root, VoiceModelId::SileroVadV4, |p| {
                    progress.update("Silero", p.downloaded_bytes, p.total_bytes)
                })
                .await
                .map_err(|e| format!("Silero VAD download failed: {e}"))?;
            }
            if need_parakeet {
                download_model_to(&models_root, VoiceModelId::ParakeetV3Int8, |p| {
                    progress.update("Parakeet", p.downloaded_bytes, p.total_bytes)
                })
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

    // Send another synthesized utterance through the same recognizer. No microphone or ShellExecute.
    let (hz, samples) =
        synthesize_text_to_pcm16("Open Discord.", None).map_err(|e| e.to_string())?;
    let mut spoken = vec![0; 4000];
    spoken.extend(resample_mono_i16(&samples, hz, 16_000));
    spoken.extend(vec![0; 4000]);
    let app_stt = recognizer
        .transcribe_16k_pcm16(&spoken)
        .map_err(|e| e.to_string())?;
    let app_cmd = match_instant(&app_stt.text, &InstantContext::default());
    if !matches!(&app_cmd,Some(skystrike_core::ActionCommand::LaunchApp {target}) if target=="discord:")
    {
        return Err(format!(
            "Expected a Discord launch preview. Heard {:?}",
            app_stt.text
        ));
    }
    for cmd in [&matched_cmd, app_cmd.as_ref().unwrap()] {
        if !matches!(
            SafetyGate.evaluate_with_permission(AgentMode::Guide, PermissionMode::Auto, cmd),
            SafetyDecision::Block { .. }
        ) || !matches!(
            SafetyGate.evaluate_with_permission(AgentMode::Drive, PermissionMode::Auto, cmd),
            SafetyDecision::Allow
        ) {
            return Err("Unexpected Guide or Drive decision in non-executing policy check".into());
        }
    }

    // Verify SkyProto SHM ring + str0m WebRTC loopback.
    let proto_report = run_proto_selftest()?;

    // Verify DXGI/GPU + UIA supervisor + UIPI check.
    let gpus = detect_local_gpu_adapters();
    let mut dxgi_capture = DxgiScreenCapture::new(0);
    // The first 16 ms Desktop Duplication interval may be idle. Only retry an
    // empty interval, never turn a driver error or an absent frame into success.
    let frame_deadline = Instant::now() + std::time::Duration::from_millis(500);
    let mut delta_status = "No baseline";
    let (frame_ready, frame_status) = loop {
        match dxgi_capture.capture_bgra_frame() {
            Ok(Some(_baseline)) => {
                #[cfg(all(windows, not(feature = "portable-backend")))]
                {
                    delta_status = match dxgi_capture.capture_verified_tile_delta(&_baseline.2) {
                        Ok(Some(_)) => "Lossless delta verified",
                        Ok(None) => "Static or fresh keyframe required",
                        Err(_) => "Delta capture unavailable",
                    };
                }
                #[cfg(any(not(windows), feature = "portable-backend"))]
                {
                    delta_status = "Native DXGI unavailable";
                }
                break (true, "Frame acquired".to_owned());
            }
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
            "tile_verification":delta_status,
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
            "stt_transcript": transcript_clean, "launch_transcript": app_stt.text, "launch_preview": format!("{app_cmd:?}"), "guide_prevented_input": true,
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

fn print_result(result: Result<serde_json::Value, String>) {
    match result {
        Ok(value) => println!("{value}"),
        Err(error) => {
            println!("{}", json!({"ok":false,"error":error}));
            ExitStatusCode::Runtime.exit()
        }
    }
}

fn transfer(
    src: &std::path::Path,
    path: &std::path::Path,
    dst: &std::path::Path,
    approve: Option<&str>,
) -> Result<serde_json::Value, String> {
    use skystrike_core::{
        file_ops::{SafePath, TransferEntry},
        transfer::{TransferBroker, hash_copy},
    };
    let mut data = vec![];
    let (_, digest) = hash_copy(path, 4 * 1024 * 1024, &mut data).map_err(|e| e.to_string())?;
    let entries: Vec<TransferEntry> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    SafePath::validate_manifest(&entries).map_err(|e| e.to_string())?;
    let broker = TransferBroker::new(dst).map_err(|e| e.to_string())?;
    if approve.is_none() {
        return Ok(
            json!({"state":broker.status().map_err(|e|e.to_string())?,"manifest_sha256":digest,"entries":entries.len(),"preview":true}),
        );
    }
    broker
        .publish(src, &entries, || {
            approve == Some(&digest)
                && hash_copy(path, 4 * 1024 * 1024, std::io::sink()).is_ok_and(|(_, v)| v == digest)
        })
        .map_err(|e| e.to_string())?;
    Ok(json!({"state":"completed","manifest_sha256":digest}))
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Relay(opts) => print_result(relay::run(opts)),
        Command::Transfer {
            source,
            manifest,
            destination,
            approve_manifest,
        } => print_result(transfer(
            &source,
            &manifest,
            &destination,
            approve_manifest.as_deref(),
        )),
        Command::TransferStatus { destination } => print_result(
            skystrike_core::transfer::TransferBroker::new(&destination)
                .and_then(|b| b.status())
                .map(|state| json!({"state":state}))
                .map_err(|e| e.to_string()),
        ),
        #[cfg(all(windows, not(feature = "portable-backend")))]
        Command::DownloadVerified {
            url,
            destination,
            sha256,
        } => print_result(
            tokio::runtime::Runtime::new()
                .map_err(|e| e.to_string())
                .and_then(|rt| {
                    rt.block_on(skystrike_win::browser_pool::download_verified(
                        &url,
                        &destination,
                        &sha256,
                    ))
                })
                .map(|bytes| json!({"state":"completed","bytes":bytes,"sha256":sha256})),
        ),
        Command::Supply(action) => print_result(supply::run(action)),
        Command::Operator(action) => {
            let result = operators::run(action, cli.json);
            if result != Ok(serde_json::Value::Null) {
                print_result(result);
            }
        }
        Command::Provider {
            action:
                ProviderCommand::Test {
                    route,
                    model,
                    transport_only,
                },
        } => {
            let Some(route) = ProviderRoute::ALL.iter().copied().find(|r| r.id() == route) else {
                eprintln!("Unknown provider ID");
                ExitStatusCode::Usage.exit()
            };
            if transport_only {
                let cfg = saved_model();
                let value = if route.is_subscription() {
                    operators::model_evidence(route)
                } else {
                    let base = (cfg.route == Some(route))
                        .then_some(cfg.base_url.as_deref())
                        .flatten();
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(skystrike_providers::diagnostics::probe(route, base))
                };
                println!("{value}");
                if value["reachable"] != true && value["installed"] != true {
                    ExitStatusCode::Unavailable.exit();
                }
                return;
            }
            let model = model.unwrap_or_default();
            if model.trim().is_empty() || route == ProviderRoute::AntigravityCli {
                eprintln!("This route requires a model identity check from the app.");
                ExitStatusCode::Config.exit()
            }
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            match rt.block_on(live_probe(route, Some(model.trim()))) {
                Ok(value) => println!("{value}"),
                Err(e) => {
                    let err = skystrike_providers::router::redact_provider_text(&e);
                    println!(
                        "{}",
                        json!({"route":route.id(),"verified":false,"error":err})
                    );
                    ExitStatusCode::Unavailable.exit()
                }
            }
        }
        Command::Tools => {
            use skystrike_providers::native_tools::{
                MotorTargetMode, ToolSchemaProfile, desktop_tool_declarations,
            };
            println!(
                "{}",
                json!({"mcp":skystrike_core::mcp_server::all_tool_schemas(false),"desktop":desktop_tool_declarations(MotorTargetMode::Grounded,ToolSchemaProfile::Compact,true)})
            );
        }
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
            let trust_anchor_keys: Vec<serde_json::Value> = RELEASE_SIGNING_KEYS
                .iter()
                .map(|k| json!({ "label": k.label, "status": k.status }))
                .collect();
            let self_identity = ProcessIdentity::query_pid(std::process::id()).ok();
            let system32_dir = TrustedExe::system32_dir().ok();
            let default_boundaries = BoundariesConfig::default();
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
                "release_trust_anchor": trust_anchor_keys,
                "system32_dir": system32_dir,
                "process_identity": self_identity,
                "boundaries_protect_password_managers": default_boundaries.protect_password_managers,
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
            phrase,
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
            let natural = natural.or_else(|| (!phrase.is_empty()).then(|| phrase.join(" ")));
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
        Command::Release { action } => match action {
            ReleaseCommand::VerifyArtifacts {
                dir,
                signature,
                payload,
                pubkey_hex,
                max_exe_mib,
                journal_dir,
            } => match verify_release_artifacts(
                &dir,
                signature.as_deref(),
                payload.as_deref(),
                pubkey_hex.as_deref(),
                max_exe_mib,
                journal_dir.as_deref(),
            ) {
                Ok(report) => {
                    println!("{}", serde_json::to_string_pretty(&report).unwrap());
                }
                Err(err) => {
                    eprintln!("{err}");
                    ExitStatusCode::Runtime.exit();
                }
            },
        },
        Command::Mcp {
            registry,
            attach_only,
            headless,
            print_config,
            mode,
            cwd,
        } => {
            if let Some(action) = registry {
                print_result(operators::registry(action));
                return;
            }
            let print_cfg = print_config.map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_owned())
                }
            });
            let code = run_mcp_command(McpCommandOptions {
                attach_only,
                headless,
                print_config: print_cfg,
                mode: mode.into(),
                cwd,
                json: cli.json,
            });
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Connect {
            host,
            config,
            binary,
        } => {
            let code = run_connect(&host, binary.as_deref(), config.as_deref(), cli.json);
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Disconnect {
            host,
            config,
            binary,
        } => {
            let code = run_disconnect(&host, binary.as_deref(), config.as_deref(), cli.json);
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Skill { action } => {
            let code = match action {
                SkillCommand::Install {
                    host,
                    all,
                    shared,
                    dir,
                    force,
                } => run_skill(
                    SkillAction::Install,
                    host.as_deref(),
                    all,
                    shared,
                    dir.as_deref(),
                    force,
                    cli.json,
                ),
                SkillCommand::Uninstall {
                    host,
                    all,
                    shared,
                    dir,
                    force,
                } => run_skill(
                    SkillAction::Uninstall,
                    host.as_deref(),
                    all,
                    shared,
                    dir.as_deref(),
                    force,
                    cli.json,
                ),
                SkillCommand::Status {
                    host,
                    all,
                    shared,
                    dir,
                } => run_skill(
                    SkillAction::Status,
                    host.as_deref(),
                    all,
                    shared,
                    dir.as_deref(),
                    false,
                    cli.json,
                ),
            };
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Credentials { vault_dir, action } => {
            let code = match action {
                CredentialsCommand::Generations => {
                    print_result(operators::credentials(vault_dir.as_deref(), None));
                    return;
                }
                CredentialsCommand::Read { reference, raw } => {
                    if !raw || cli.json {
                        ExitStatusCode::Usage.exit()
                    }
                    if let Err(e) = operators::credentials(vault_dir.as_deref(), Some(reference)) {
                        eprintln!("{e}");
                        ExitStatusCode::Unavailable.exit()
                    }
                    return;
                }
                CredentialsCommand::Doctor => match open_live_vault(vault_dir.as_deref()) {
                    Ok(vault) => run_credentials_doctor(&vault, cli.json).1,
                    Err(e) => {
                        eprintln!("{e}");
                        ExitStatusCode::Unavailable
                    }
                },
                CredentialsCommand::Put {
                    family,
                    resource,
                    stdin: _,
                } => run_credentials_put_stdin(vault_dir.as_deref(), &family, &resource, cli.json),
                CredentialsCommand::Delete {
                    reference,
                    scan_roots,
                } => match open_live_vault(vault_dir.as_deref()) {
                    Ok(vault) => {
                        run_credentials_delete(&vault, &reference, &scan_roots, cli.json).1
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        ExitStatusCode::Unavailable
                    }
                },
                CredentialsCommand::Inspect { path } => run_credentials_inspect(&path, cli.json).1,
                CredentialsCommand::Migrate { path, family } => {
                    match open_live_vault(vault_dir.as_deref()) {
                        Ok(vault) => run_credentials_migrate(&vault, &path, &family, cli.json).1,
                        Err(e) => {
                            eprintln!("{e}");
                            ExitStatusCode::Unavailable
                        }
                    }
                }
            };
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Doctor { vault_dir, auth } => {
            if auth {
                let (mut report, status) =
                    commands_wave_b::build_doctor_report(vault_dir.as_deref());
                let cfg = saved_model();
                report["auth"] = cfg
                    .route
                    .map(operators::model_evidence)
                    .unwrap_or_else(|| json!({"selected":false,"inference":false}));
                report["host"] = operators::health();
                #[cfg(all(windows, not(feature = "portable-backend")))]
                {
                    report["app_container"] = json!(skystrike_win::input::current_app_container());
                }
                if let Ok(skyproto::pipe::ControlResponse::Readiness {
                    pid,
                    overlay,
                    hooks,
                    available,
                }) = operators::ipc(skyproto::pipe::ControlRequest::Readiness)
                    && report["host"]["pid"] == pid
                {
                    let ready = available
                        && overlay == Some(true)
                        && report["os_and_safety"]["uipi"]["allowed"] == true
                        && report["app_container"] == false;
                    report["supervised_actions"] = json!({"hud_exclusion_readback":overlay,"safety_hooks":hooks,"available":available,"ready":ready,"approval_still_required":true});
                } else {
                    report["supervised_actions"] =
                        json!({"ready":false,"reason":"Live HUD unavailable"})
                }
                println!("{report}");
                if status != ExitStatusCode::Ok {
                    status.exit();
                }
                return;
            }
            let code = run_doctor(vault_dir.as_deref(), cli.json);
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Guardrail { action } => {
            let code = match action {
                change @ (GuardrailCommand::Configure { .. }
                | GuardrailCommand::Enable
                | GuardrailCommand::Disable) => {
                    print_result(operators::save_guardrail(change));
                    ExitStatusCode::Ok
                }
                GuardrailCommand::Status {
                    config,
                    remote_url,
                    model,
                    config_id,
                    enable_remote,
                } => run_guardrail_status(
                    &GuardrailCliOptions {
                        config_path: config,
                        remote_url,
                        model,
                        config_id,
                        enable_remote,
                        probe_text: None,
                    },
                    cli.json,
                ),
                GuardrailCommand::Verify {
                    config,
                    remote_url,
                    model,
                    config_id,
                    enable_remote,
                    probe_text,
                } => run_guardrail_verify(
                    &GuardrailCliOptions {
                        config_path: config,
                        remote_url,
                        model,
                        config_id,
                        enable_remote,
                        probe_text,
                    },
                    cli.json,
                ),
            };
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Bench { action } => {
            let code = match action {
                BenchCommand::Scroll => {
                    print_result(bench_scroll().map_err(|e| e.to_string()));
                    return;
                }
                BenchCommand::Grounding {
                    cases,
                    width,
                    height,
                    mode,
                } => run_bench_grounding(
                    &GroundingBenchOptions {
                        cases,
                        width,
                        height,
                        mode: mode.into(),
                    },
                    cli.json,
                ),
            };
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Attach {
            endpoint,
            once,
            timeout_ms,
            shutdown_host,
        } => {
            let code = run_attach(
                &AttachCliOptions {
                    endpoint,
                    once,
                    timeout_ms,
                    shutdown_host,
                },
                cli.json,
            );
            if code != ExitStatusCode::Ok {
                code.exit();
            }
        }
        Command::Record {
            output_dir,
            fps,
            no_hud,
            no_audio,
            max_disk_mb,
            action,
        } => {
            let opts = RecordCliOptions {
                output_dir,
                fps,
                include_hud: !no_hud,
                capture_audio: !no_audio,
                max_disk_mb,
                prefer_hardware: true,
            };
            let rec_action = match action {
                RecordCommand::Probe => RecordAction::Probe,
                RecordCommand::Status => RecordAction::Status,
                RecordCommand::Start {
                    duration_secs,
                    protected_pause,
                } => RecordAction::Start {
                    duration_secs,
                    protected_pause,
                },
                RecordCommand::Stop => RecordAction::Stop,
            };
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build tokio runtime for skystrike-cli record");
            let code = rt.block_on(run_record(rec_action, &opts, cli.json));
            if code != ExitStatusCode::Ok {
                code.exit();
            }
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
    fn wave_d_attach_and_record_subcommands_parse_cleanly() {
        let attach = Cli::try_parse_from([
            "skystrike-cli",
            "--json",
            "attach",
            "--once",
            "/pause",
            "--timeout-ms",
            "1500",
        ])
        .unwrap();
        assert!(attach.json);
        assert!(matches!(
            attach.command,
            Command::Attach {
                once: Some(ref cmd),
                timeout_ms: 1500,
                shutdown_host: false,
                ..
            } if cmd == "/pause"
        ));

        let record = Cli::try_parse_from([
            "skystrike-cli",
            "--json",
            "record",
            "--fps",
            "60",
            "--no-hud",
            "start",
            "--duration-secs",
            "10",
            "--protected-pause",
        ])
        .unwrap();
        assert!(record.json);
        assert!(matches!(
            record.command,
            Command::Record {
                fps: 60,
                no_hud: true,
                action: RecordCommand::Start {
                    duration_secs: 10,
                    protected_pause: true,
                },
                ..
            }
        ));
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
        for words in [vec!["open discord"], vec!["scroll", "down"]] {
            let parsed = Cli::try_parse_from(
                ["skystrike-cli", "dry-run"]
                    .into_iter()
                    .chain(words.clone()),
            )
            .unwrap();
            assert!(matches!(parsed.command,Command::DryRun{phrase,..} if phrase == words));
        }
        for flag in ["--natural", "--line", "--script"] {
            assert!(
                Cli::try_parse_from(["skystrike-cli", "dry-run", flag, "stop", "scroll down"])
                    .is_err()
            );
        }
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

    fn minimal_valid_pe32_plus() -> Vec<u8> {
        let mut buf = vec![0u8; 0x80];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        buf[0x40..0x44].copy_from_slice(b"PE\0\0");
        buf[0x40 + 24..0x40 + 26].copy_from_slice(&0x020Bu16.to_le_bytes());
        buf
    }

    fn minimal_valid_ico() -> Vec<u8> {
        vec![0, 0, 1, 0, 1, 0, 16, 16, 0, 0, 1, 0, 32, 0]
    }

    fn minimal_valid_png_1x1() -> Vec<u8> {
        // Pre-validated 1x1 RGBA PNG (signature + IHDR + stored zlib IDAT + exact IEND).
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let append_chunk = |out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(ctype);
            out.extend_from_slice(data);
            let mut crc: u32 = 0xFFFF_FFFF;
            for &b in ctype.iter().chain(data.iter()) {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            out.extend_from_slice(&(!crc).to_be_bytes());
        };
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // RGBA
        append_chunk(&mut png, b"IHDR", &ihdr);
        // zlib stream: CMF=0x78, FLG=0x01, stored block of 5 bytes [filter=0, R, G, B, A], Adler-32.
        let raw = [0u8, 10, 20, 30, 255];
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let adler = (s2 << 16) | s1;
        let mut zlib = vec![0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF];
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler.to_be_bytes());
        append_chunk(&mut png, b"IDAT", &zlib);
        append_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn release_verify_artifacts_validates_pe_png_ico_forbidden_files_and_ed25519_sig() {
        let dir = std::env::temp_dir().join(format!(
            "skystrike-release-verify-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(dir.join("skystrike.exe"), minimal_valid_pe32_plus()).unwrap();
        std::fs::write(dir.join("icon.ico"), minimal_valid_ico()).unwrap();
        std::fs::write(dir.join("preview.png"), minimal_valid_png_1x1()).unwrap();

        // Sign update manifest with deterministic Ed25519 key.
        let key = skystrike_core::signing::Ed25519SigningKey::from_seed([0x42u8; 32]);
        let payload_bytes = br#"{"version":"0.5.0","sha256":"abc123"}"#;
        let sig = key.sign_update(payload_bytes);
        let payload_path = dir.join("skystrike-update.json");
        let sig_path = dir.join("skystrike-update.json.sig");
        std::fs::write(&payload_path, payload_bytes).unwrap();
        std::fs::write(&sig_path, sig.to_wire_string()).unwrap();

        let pubkey_hex: String = key
            .public_key()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        // CLI argument parser check.
        let parsed = Cli::try_parse_from([
            "skystrike-cli",
            "release",
            "verify-artifacts",
            "--dir",
            dir.to_str().unwrap(),
            "--pubkey-hex",
            &pubkey_hex,
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Command::Release {
                action: ReleaseCommand::VerifyArtifacts { .. }
            }
        ));

        // 1. Clean directory + valid Ed25519 signature passes.
        let ok = verify_release_artifacts(&dir, None, None, Some(&pubkey_hex), 25.0, None)
            .expect("valid release artifacts should pass");
        assert_eq!(ok["status"], "verified");
        assert_eq!(ok["pe32_plus_verified"], 1);
        assert_eq!(ok["png_verified"], 1);
        assert_eq!(ok["ico_verified"], 1);
        assert_eq!(ok["signature_verified"], true);

        // 2. Tampered update payload fails signature check.
        std::fs::write(&payload_path, br#"{"version":"0.5.0","sha256":"evil!!"}"#).unwrap();
        let err =
            verify_release_artifacts(&dir, None, None, Some(&pubkey_hex), 25.0, None).unwrap_err();
        assert!(
            err.contains("Ed25519 signature verification failed"),
            "{err}"
        );
        std::fs::write(&payload_path, payload_bytes).unwrap();

        // 3. Trailing bytes after PNG IEND fail validation.
        let mut bad_png = minimal_valid_png_1x1();
        bad_png.extend_from_slice(b"trailing-polyglot");
        std::fs::write(dir.join("preview.png"), bad_png).unwrap();
        let err =
            verify_release_artifacts(&dir, None, None, Some(&pubkey_hex), 25.0, None).unwrap_err();
        assert!(err.contains("PNG validation failed"), "{err}");
        std::fs::write(dir.join("preview.png"), minimal_valid_png_1x1()).unwrap();

        // 4. Forbidden .pdb file fails verification.
        std::fs::write(dir.join("skystrike.pdb"), b"debug symbols").unwrap();
        let err =
            verify_release_artifacts(&dir, None, None, Some(&pubkey_hex), 25.0, None).unwrap_err();
        assert!(err.contains("forbidden release artifact"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave_b_cli_subcommands_parse_all_flags_cleanly() {
        // mcp modes
        assert!(Cli::try_parse_from(["skystrike-cli", "mcp"]).is_ok());
        assert!(Cli::try_parse_from(["skystrike-cli", "mcp", "--attach-only"]).is_ok());
        assert!(Cli::try_parse_from(["skystrike-cli", "mcp", "--headless"]).is_ok());
        assert!(Cli::try_parse_from(["skystrike-cli", "mcp", "--print-config"]).is_ok());
        assert!(Cli::try_parse_from(["skystrike-cli", "mcp", "--print-config", "codex"]).is_ok());
        assert!(
            Cli::try_parse_from(["skystrike-cli", "mcp", "--attach-only", "--headless"]).is_err()
        );

        // connect & disconnect for all 7 hosts
        for host in [
            "claude-code",
            "codex",
            "cursor",
            "antigravity",
            "gemini-cli",
            "opencode",
            "github-copilot",
        ] {
            assert!(Cli::try_parse_from(["skystrike-cli", "connect", host]).is_ok());
            assert!(Cli::try_parse_from(["skystrike-cli", "disconnect", host, "--json"]).is_ok());
        }

        // skill install|uninstall|status
        assert!(Cli::try_parse_from(["skystrike-cli", "skill", "install", "--all"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "skill",
                "uninstall",
                "--host",
                "codex",
                "--force"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["skystrike-cli", "skill", "status", "--json"]).is_ok());

        // credentials doctor|put|delete|inspect|migrate
        assert!(Cli::try_parse_from(["skystrike-cli", "credentials", "doctor", "--json"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "credentials",
                "put",
                "--family",
                "mcp-auth",
                "--resource",
                "github",
                "--stdin"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "credentials",
                "delete",
                "--reference",
                "sky1:0123456789abcdef0123456789abcdef:mcp-auth:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef:0123456789abcdef0123456789abcdef"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "credentials",
                "inspect",
                "--path",
                "mcp.json"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "credentials",
                "migrate",
                "--path",
                "mcp.json"
            ])
            .is_ok()
        );

        // doctor --json (both before and after subcommand)
        let d1 = Cli::try_parse_from(["skystrike-cli", "doctor", "--json"]).unwrap();
        assert!(d1.json);
        let d2 = Cli::try_parse_from(["skystrike-cli", "--json", "doctor"]).unwrap();
        assert!(d2.json);

        // Wave C: guardrail {status, verify} and bench grounding
        assert!(Cli::try_parse_from(["skystrike-cli", "guardrail", "status", "--json"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "guardrail",
                "verify",
                "--remote-url",
                "http://127.0.0.1:8000",
                "--probe-text",
                "Hello"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "skystrike-cli",
                "bench",
                "grounding",
                "--cases",
                "24",
                "--mode",
                "compare",
                "--json"
            ])
            .is_ok()
        );
    }
}
