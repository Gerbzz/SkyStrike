//! `skystrike-providers`: API key routing, Windows Credential Manager vault,
//! text-only Codex, Claude Code and Gemini CLI runners, OpenAI Realtime / Gemini Live / keep-alive SSE
//! streaming client, and guarded MCP JSON-RPC 2.0 stdio client.

pub mod antigravity;
pub mod cli_agents;
mod cli_diagnostics;
pub use cli_diagnostics::auth_failure;
pub mod codex;
pub mod ff_accounts;
pub mod ff_anthropic;
pub mod ff_audio_early;
pub mod ff_catalog;
pub mod ff_chatgpt_plan;
pub mod ff_decide_gemini;
pub mod ff_decide_local_llm;
pub mod ff_decide_openai;
pub mod ff_decide_struct;
pub mod ff_deepseek;
pub mod ff_gemini_cua;
pub mod ff_gemini_http;
pub mod ff_key_check;
pub mod ff_keychain;
pub mod ff_live_agent;
pub mod ff_live_gemini;
pub mod ff_live_interact;
pub mod ff_live_openai;
pub mod ff_live_qwen;
pub mod ff_live_support;
pub mod ff_openai_compat;
pub mod ff_openai_resp;
pub mod ff_openrouter;
pub mod ff_redact;
pub mod ff_vercel;
pub mod live_bridge;
pub mod mcp;
pub mod os_ai;
pub mod os_certs;
pub mod os_chat_stream;
pub mod os_codex;
pub mod os_connections;
pub mod os_connector;
pub mod os_deepseek;
pub mod os_gateway_url;
pub mod os_gemini;
pub mod os_gemini_wire;
pub mod os_local_svc;
pub mod os_local_vision;
pub mod os_openai;
pub mod os_openrouter;
pub mod os_providers;
pub mod os_proxy;
pub mod os_realtime;
pub mod os_trustedrouter;
pub mod os_vercel;
pub mod router;
pub mod streaming;
pub mod vault;

pub use antigravity::{
    antigravity_auth_status, antigravity_signed_in, discover_antigravity_models,
    find_antigravity_binary, prewarm_antigravity_acp_background, run_hardened_antigravity_turn,
    run_hardened_antigravity_turn_streaming, shutdown_warm_antigravity_pool,
    verify_antigravity_identity,
};
pub use live_bridge::{
    LiveBridgeConfig, LiveBridgeEvent, LiveBridgeHandle, LiveTransportKind, LiveVoiceVisionBridge,
    detect_live_transport, resolve_live_model, start_live_bridge,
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
