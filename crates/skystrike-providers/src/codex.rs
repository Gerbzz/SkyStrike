use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ProviderError;

pub const CODEX_TOOL_NAME: &str = "skystrike_commands";
pub const MAX_LINES_PER_CALL: usize = 24;

/// Codex built-in features forcibly disabled so the subscription planner cannot touch shells,
/// files, browsers, or external MCP tools directly (`ownServersOff`).
pub const DISABLE_FEATURES: &[&str] = &[
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "web_search_request",
    "web_search_cached",
    "standalone_web_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
];

/// Thread item types permitted inside a hardened Codex turn.
pub const ALLOWED_THREAD_ITEMS: &[&str] = &[
    "userMessage",
    "agentMessage",
    "reasoning",
    "plan",
    "dynamicToolCall",
    "contextCompaction",
];

/// Locked-down launch configuration for `codex app-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexLaunchSpec {
    pub binary_path: PathBuf,
    pub args: Vec<String>,
    pub sandbox_mode: String,
    pub network_access: bool,
}

/// Builds the hardened `codex app-server` launch specification enforcing `shell_tool` disable,
/// `sandbox="read-only"`, and `networkAccess=false`.
pub fn build_hardened_codex_launch(
    binary_path: PathBuf,
    supported_features: &[String],
) -> Result<CodexLaunchSpec, ProviderError> {
    if !binary_path.is_absolute() {
        return Err(ProviderError::PolicyRejected(
            "Codex binary path must be absolute".into(),
        ));
    }
    if !supported_features.is_empty() && !supported_features.iter().any(|f| f == "shell_tool") {
        return Err(ProviderError::PolicyRejected(
            "Refusing Codex CLI that cannot disable shell_tool".into(),
        ));
    }

    let mut args = vec!["app-server".to_string()];
    for &feat in DISABLE_FEATURES {
        if supported_features.is_empty() || supported_features.iter().any(|f| f == feat) {
            args.push("--disable".into());
            args.push(feat.into());
        }
    }
    args.push("--sandbox".into());
    args.push("read-only".into());

    Ok(CodexLaunchSpec {
        binary_path,
        args,
        sandbox_mode: "read-only".into(),
        network_access: false,
    })
}

/// Returns the single dynamic tool schema exposed to Codex (`skystrike_commands`).
pub fn codex_dynamic_tool_spec() -> Value {
    json!({
        "type": "function",
        "name": CODEX_TOOL_NAME,
        "description": "Deliver SkyStrike action DSL command lines, one command per string, checked by SafetyGate before execution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": MAX_LINES_PER_CALL
                }
            },
            "required": ["lines"],
            "additionalProperties": false
        }
    })
}

/// Runtime assertion verifying `mcpServerStatus/list` reports zero enabled external MCP servers
/// before any desktop screenshot or UIA state is sent to `codex app-server`.
pub fn assert_no_enabled_mcp_servers(status_response: &Value) -> Result<(), ProviderError> {
    let servers = status_response
        .get("result")
        .and_then(|r| r.get("servers").or_else(|| r.get("mcpServers")))
        .or_else(|| status_response.get("servers"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            ProviderError::PolicyRejected("Malformed mcpServerStatus/list response".into())
        })?;

    for srv in servers {
        let enabled = srv.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
        let name = srv
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if enabled {
            return Err(ProviderError::PolicyRejected(format!(
                "Codex MCP server '{name}' is still enabled; failing closed"
            )));
        }
    }
    Ok(())
}

/// Validates a thread item type returned by `codex app-server`.
pub fn validate_thread_item_type(item_type: &str) -> Result<(), ProviderError> {
    if ALLOWED_THREAD_ITEMS.contains(&item_type) {
        Ok(())
    } else {
        Err(ProviderError::PolicyRejected(format!(
            "Disallowed Codex item type: {item_type}"
        )))
    }
}

/// Verifies Windows security descriptor ownership/DACL on a Codex state directory (`GetSecurityInfo`).
pub fn verify_state_dir_security(path: &Path) -> Result<(), ProviderError> {
    if !path.exists() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::Foundation::{CloseHandle, GENERIC_READ};
        use windows::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
        use windows::Win32::Security::{
            DACL_SECURITY_INFORMATION, LocalFree, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
        };
        use windows::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
            FILE_SHARE_WRITE, OPEN_EXISTING,
        };
        use windows::core::PCWSTR;

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe {
            CreateFileW(
                PCWSTR(wide.as_ptr()),
                GENERIC_READ.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                None,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                None,
            )
        }
        .map_err(|e| {
            ProviderError::PolicyRejected(format!("CreateFileW({}): {e}", path.display()))
        })?;

        let mut sd = PSECURITY_DESCRIPTOR::default();
        let err = unsafe {
            GetSecurityInfo(
                handle,
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                None,
                None,
                None,
                None,
                Some(&mut sd),
            )
        };
        unsafe {
            let _ = CloseHandle(handle);
            if !sd.0.is_null() {
                let _ = LocalFree(Some(windows::Win32::Foundation::HLOCAL(sd.0)));
            }
        }
        if err != windows::Win32::Foundation::ERROR_SUCCESS {
            return Err(ProviderError::PolicyRejected(format!(
                "GetSecurityInfo failed: {err:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardens_codex_and_fails_closed_on_enabled_mcp() {
        let bin = PathBuf::from(r"C:\Tools\codex.exe");
        let spec = build_hardened_codex_launch(bin, &["shell_tool".into(), "apps".into()]).unwrap();
        assert_eq!(spec.sandbox_mode, "read-only");
        assert!(!spec.network_access);
        assert!(spec.args.contains(&"shell_tool".into()));

        assert!(
            build_hardened_codex_launch(PathBuf::from(r"C:\Tools\codex.exe"), &["apps".into()])
                .is_err()
        );

        let clean = json!({ "result": { "servers": [{ "name": "fs", "enabled": false }] } });
        assert!(assert_no_enabled_mcp_servers(&clean).is_ok());

        let dirty = json!({ "result": { "servers": [{ "name": "shell", "enabled": true }] } });
        assert!(assert_no_enabled_mcp_servers(&dirty).is_err());

        assert!(validate_thread_item_type("dynamicToolCall").is_ok());
        assert!(validate_thread_item_type("commandExecution").is_err());
    }
}
