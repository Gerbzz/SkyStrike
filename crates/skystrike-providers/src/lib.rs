//! `skystrike-providers`: API key routing, Windows Credential Manager vault,
//! text-only Codex, Claude Code and Gemini CLI runners, OpenAI Realtime / Gemini Live / keep-alive SSE
//! streaming client, guarded MCP JSON-RPC 2.0 stdio client, Wave B multi-transport outbound MCP broker
//! (BM25 catalog, OAuth 2.1 PKCE, DPAPI vault lifecycle), sans-I/O `ShellDriver`, loopback `CliModelProxy`,
//! and Wave C 5-role 4-stage `Grounder`, conservative `json_repair`, multi-provider `native_tools`,
//! fail-closed `InputRailGuard`, and exact nanodollar `SessionMeter`.

pub mod antigravity;
pub mod cli_agents;
mod cli_diagnostics;
pub use cli_diagnostics::auth_failure;
pub mod codex;
pub mod desktop_replay;
pub mod dexter;
pub mod diagnostics;
#[path = "ff_live_gemini.rs"]
pub mod live_gemini;
pub use live_gemini as ff_live_gemini;
#[path = "ff_live_openai.rs"]
pub mod live_openai;
pub use live_openai as ff_live_openai;
pub mod grounder;
pub mod input_rail;
pub mod json_repair;
pub mod live_bridge;
pub mod mcp;
pub mod mcp_broker;
pub mod metering;
pub mod model_proxy;
pub mod native_tools;
pub mod realtime_guard;
pub mod router;
pub mod shell_driver;
pub mod streaming;
pub mod vault;

pub use realtime_guard::{
    AccumulatedToolCall, ColdSetupAudioBuffer, OmniAudioEncoding, OmniAudioFormat,
    OmniCapabilities, OmniDialect, OmniPreflight, RealtimeCompletion, RealtimeGuardEvent,
    ResponseCallAccumulator, ResumePacketAction, ResumeTicket, SetupBufferedItem, SocketProgress,
    ToolAnswerPayload, ToolTurnState, ZeroizingString, poll_socket_progress,
};

pub use antigravity::{
    antigravity_auth_status, antigravity_signed_in, discover_antigravity_models,
    find_antigravity_binary, prewarm_antigravity_acp_background, run_hardened_antigravity_turn,
    run_hardened_antigravity_turn_streaming, shutdown_warm_antigravity_pool,
    verify_antigravity_identity,
};
pub use grounder::{
    FiveRoleRouter, Grounder, GroundingCache, GroundingOutcome, GroundingStage, MotorMode,
    RefineMode, RgbaFrame, RoleId, RoleRoute,
};
pub use input_rail::{
    BenignProbeReport, InputRailConfig, InputRailError, InputRailGuard, LocalScreeningPolicy,
    RailDecision, RemoteRailConfig,
};
pub use json_repair::{
    JsonRepairError, RepairOutcome, decode_json_strings, decode_json_strings_for_tool,
    is_approval_bound_mcp_tool, parse_json_strict,
};
pub use live_bridge::{
    LiveBridgeConfig, LiveBridgeEvent, LiveBridgeHandle, LiveTransportKind, LiveVoiceVisionBridge,
    detect_live_transport, resolve_live_model, start_live_bridge,
};
pub use metering::{
    AttemptGuard, MeterError, MeterRole, MeterUsage, MeteredRoute, SessionMeter, SpendReservation,
    Tariff, UsageOrigin,
};
pub use native_tools::{
    ModelCompatibility, ModelRetryPolicy, ModelRole, MotorTargetMode, NativeToolCodec,
    ProviderWireDialect, RejectedBatch, RoleCompatibilityTable, SchemaCompat,
    SchemaCorrectionTracker, ToolSchemaProfile, TruncationEffortLadder,
};
// Identity-aware result types. Existing module paths remain valid for clients
// that construct the original results with struct literals.
pub use router::{
    ActiveModelConfig, ModelLocality, ReasoningEffort,
    identified::{DiscoveredModel, ModelVerificationState, StreamCompletionResult},
};
pub use skystrike_core::SYSTEM_AUTOMATION_PROMPT;
pub use streaming::VisionAttachment;

use thiserror::Error;

/// Errors returned by provider routing, credential storage, streaming, or MCP calls.
#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("provider configuration error: {0}")]
    Config(String),
    #[error("credential vault error: {0}")]
    Vault(String),
    #[error("provider transport/protocol error: {0}")]
    Transport(String),
    #[error("security sandbox policy rejected: {0}")]
    PolicyRejected(String),
    #[error("MCP tool execution requires confirmation: {0}")]
    ConfirmationRequired(String),
}
