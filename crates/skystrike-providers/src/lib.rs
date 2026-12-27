//! `skystrike-providers`: API key routing, Windows Credential Manager vault,
//! text-only Codex, Claude Code and Gemini CLI runners, OpenAI Realtime / Gemini Live / keep-alive SSE
//! streaming client, and guarded MCP JSON-RPC 2.0 stdio client.

pub mod cli_agents;
mod cli_diagnostics;
pub use cli_diagnostics::auth_failure;
pub mod codex;
pub mod mcp;
pub mod router;
pub mod streaming;
pub mod vault;

// Identity-aware result types. Existing module paths remain valid for clients
// that construct the original results with struct literals.
pub use router::{
    ActiveModelConfig, ModelLocality, ReasoningEffort,
    identified::{DiscoveredModel, ModelVerificationState, StreamCompletionResult},
};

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
