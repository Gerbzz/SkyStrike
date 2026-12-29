use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use skystrike_core::safety::PermissionMode;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::ProviderError;
use crate::router::take_provider_environment;

/// Approval policy controlling when an external MCP tool invocation asks the user.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpApprovalPolicy {
    /// Ask before mutating/high-risk MCP tools; allow read-only tools automatically.
    #[default]
    Matters,
    /// Ask before every MCP tool invocation.
    All,
    /// Allow MCP tool calls automatically (permission Turbo).
    Never,
}

impl McpApprovalPolicy {
    pub fn from_permission(mode: PermissionMode) -> Self {
        match mode {
            PermissionMode::RequestReview => Self::All,
            PermissionMode::Auto => Self::Matters,
            PermissionMode::Turbo => Self::Never,
        }
    }

    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::All => "Ask before every tool",
            Self::Matters => "Ask before write or shell tools",
            Self::Never => "Allow automatically (Turbo)",
        }
    }

    pub const fn plain_description(self) -> &'static str {
        match self {
            Self::All => "Every MCP tool call requires explicit confirmation before running.",
            Self::Matters => {
                "Read-only tools run automatically; mutating or shell tools require confirmation."
            }
            Self::Never => {
                "All discovered MCP tools run without asking while Turbo mode is active."
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    pub read_only_hint: bool,
}

/// Evaluates whether invoking `tool` requires interactive user confirmation.
pub fn check_mcp_tool_policy(
    tool: &McpToolInfo,
    policy: McpApprovalPolicy,
    approved_by_user: bool,
) -> Result<(), ProviderError> {
    if approved_by_user || policy == McpApprovalPolicy::Never {
        return Ok(());
    }
    if policy == McpApprovalPolicy::All || !tool.read_only_hint {
        return Err(ProviderError::ConfirmationRequired(format!(
            "MCP tool '{}' requires explicit user approval",
            tool.name
        )));
    }
    Ok(())
}

/// Guarded MCP JSON-RPC 2.0 stdio client that strips API secrets from child `env` and
/// enforces [`McpApprovalPolicy`] before any external `tools/call`.
pub struct GuardedMcpClient {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: AtomicU64,
    policy: McpApprovalPolicy,
    tools: Vec<McpToolInfo>,
}

impl GuardedMcpClient {
    /// Spawns an MCP stdio server with all provider API keys stripped from `env`, then completes
    /// the JSON-RPC `initialize` handshake.
    pub async fn connect_stdio(
        program: &str,
        args: &[&str],
        policy: McpApprovalPolicy,
    ) -> Result<Self, ProviderError> {
        let mut clean_env: BTreeMap<String, String> = std::env::vars().collect();
        let _ = take_provider_environment(&mut clean_env);

        let mut cmd = Command::new(program);
        cmd.args(args)
            .env_clear()
            .envs(&clean_env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let mut child = cmd
            .spawn()
            .map_err(|e| ProviderError::Transport(format!("spawn MCP server '{program}': {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProviderError::Transport("MCP stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Transport("MCP stdout unavailable".into()))?;

        let mut client = Self {
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: AtomicU64::new(1),
            policy,
            tools: Vec::new(),
        };

        let _ = client
            .rpc_call(
                "initialize",
                json!({
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "SkyStrike", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await?;
        client
            .send_notification("notifications/initialized", json!({}))
            .await?;
        client.refresh_tools().await?;
        Ok(client)
    }

    pub fn tools(&self) -> &[McpToolInfo] {
        &self.tools
    }

    pub async fn refresh_tools(&mut self) -> Result<&[McpToolInfo], ProviderError> {
        let resp = self.rpc_call("tools/list", json!({})).await?;
        let mut parsed = Vec::new();
        if let Some(arr) = resp.get("tools").and_then(|v| v.as_array()) {
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let description = item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let read_only_hint = item
                    .pointer("/annotations/readOnlyHint")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !name.is_empty() {
                    parsed.push(McpToolInfo {
                        name,
                        description,
                        read_only_hint,
                    });
                }
            }
        }
        self.tools = parsed;
        Ok(&self.tools)
    }

    /// Calls `tools/call` after checking [`McpApprovalPolicy`].
    pub async fn call_tool(
        &mut self,
        name: &str,
        arguments: Value,
        approved_by_user: bool,
    ) -> Result<Value, ProviderError> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.name == name)
            .cloned()
            .unwrap_or(McpToolInfo {
                name: name.to_string(),
                description: String::new(),
                read_only_hint: false,
            });
        check_mcp_tool_policy(&tool, self.policy, approved_by_user)?;
        self.rpc_call(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments,
            }),
        )
        .await
    }

    async fn send_notification(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<(), ProviderError> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line =
            serde_json::to_string(&msg).map_err(|e| ProviderError::Transport(e.to_string()))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))
    }

    async fn rpc_call(&mut self, method: &str, params: Value) -> Result<Value, ProviderError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut line =
            serde_json::to_string(&msg).map_err(|e| ProviderError::Transport(e.to_string()))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;

        let mut resp_line = String::new();
        let bytes = self
            .stdout
            .read_line(&mut resp_line)
            .await
            .map_err(|e| ProviderError::Transport(format!("MCP read_line: {e}")))?;
        if bytes == 0 {
            return Err(ProviderError::Transport("MCP server closed stdout".into()));
        }
        let val: Value = serde_json::from_str(resp_line.trim())
            .map_err(|e| ProviderError::Transport(format!("MCP invalid JSON-RPC: {e}")))?;
        if let Some(err) = val.get("error") {
            return Err(ProviderError::Transport(format!("MCP error: {err}")));
        }
        Ok(val.get("result").cloned().unwrap_or(Value::Null))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_policy_gates_mutating_tools_unless_approved() {
        let read_tool = McpToolInfo {
            name: "list_files".into(),
            description: "List workspace files".into(),
            read_only_hint: true,
        };
        let write_tool = McpToolInfo {
            name: "delete_file".into(),
            description: "Delete file".into(),
            read_only_hint: false,
        };

        assert!(check_mcp_tool_policy(&read_tool, McpApprovalPolicy::Matters, false).is_ok());
        assert!(matches!(
            check_mcp_tool_policy(&write_tool, McpApprovalPolicy::Matters, false),
            Err(ProviderError::ConfirmationRequired(_))
        ));
        assert!(check_mcp_tool_policy(&write_tool, McpApprovalPolicy::Matters, true).is_ok());
        assert!(matches!(
            check_mcp_tool_policy(&read_tool, McpApprovalPolicy::All, false),
            Err(ProviderError::ConfirmationRequired(_))
        ));
    }
}
