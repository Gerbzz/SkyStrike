//! Explicit import/export between the HUD and the CLI's versioned MCP registry.
//! Listing never launches a process or contacts a server.
use crate::session::McpServerConfig;
use skystrike_providers::mcp_broker::{Connections, McpServerSpec, McpTransport};
use std::{fs::File, io::Read, path::Path};
type Result<T> = std::result::Result<T, &'static str>;
const INVALID: &str = "Cannot safely load the shared registry";
#[cfg(all(windows, not(feature = "portable-backend")))]
use skystrike_win::private_fs::Win32SecurityOps as Ops;
fn open(dir: &Path) -> Result<Connections> {
    let path = dir.join("mcp.json");
    for item in [dir, &path] {
        match std::fs::symlink_metadata(item) {
            Ok(meta) if !meta.is_symlink() => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Connections::default()),
            _ => return Err(INVALID),
        }
    }
    #[cfg(all(windows, not(feature = "portable-backend")))]
    let file = {
        Ops::reject_reparse_point(dir).map_err(|_| INVALID)?;
        Ops::open_private_file(&path).map_err(|_| INVALID)?
    };
    #[cfg(any(not(windows), feature = "portable-backend"))]
    let file = File::open(path).map_err(|_| INVALID)?;
    let mut bytes = Vec::new();
    if file
        .take(1_048_577)
        .read_to_end(&mut bytes)
        .map_err(|_| INVALID)?
        > 1_048_576
    {
        return Err(INVALID);
    }
    let value: Connections = serde_json::from_slice(&bytes).map_err(|_| INVALID)?;
    value.registry.validate_all().map_err(|_| INVALID)?;
    Ok(value)
}
pub fn list(dir: &Path) -> Result<Vec<(String, String)>> {
    Ok(open(dir)?
        .registry
        .public_projection()
        .values()
        .map(|p| {
            (
                p.name.clone(),
                format!(
                    "{:?}{}",
                    p.transport_kind,
                    if p.has_oauth { " · OAuth" } else { "" }
                ),
            )
        })
        .collect())
}
fn inspect(s: &McpServerConfig) -> Result<()> {
    if std::iter::once(&s.command).chain(s.args.iter()).any(|v| {
        v.len() > 4096
            || v.chars().any(char::is_control)
            || skystrike_core::memory_store::contains_sensitive_memory(v)
            || [
                "token",
                "secret",
                "authorization",
                "password",
                "api-key",
                "api_key",
            ]
            .iter()
            .any(|key| v.to_lowercase().contains(key))
    }) {
        return Err("Use a credential reference in the CLI instead of inline secrets");
    }
    Ok(())
}
pub fn import(dir: &Path, name: &str) -> Result<McpServerConfig> {
    let mut connections = open(dir)?;
    let spec = connections
        .registry
        .remove(name)
        .ok_or("Refresh the shared server list")?;
    let McpTransport::Stdio {
        command,
        args,
        cwd: None,
        env_vars,
        env_allowlist_extra,
        env_refs,
    } = spec.transport
    else {
        return Err("Use the CLI to manage network servers and working directories");
    };
    if !env_vars.is_empty()
        || !env_refs.is_empty()
        || !env_allowlist_extra.is_empty()
        || connections.oauth_tokens.contains_key(name)
        || spec.approval_policy != Default::default()
    {
        return Err("Keep the server’s credential and approval settings in the CLI");
    }
    let row = McpServerConfig {
        name: name.to_owned(),
        command,
        args,
    };
    inspect(&row)?;
    Ok(row)
}
pub fn export(dir: &Path, s: &McpServerConfig) -> Result<()> {
    inspect(s)?;
    #[cfg(all(windows, not(feature = "portable-backend")))]
    Ops::create_private_dir(dir).map_err(|_| INVALID)?;
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        std::fs::create_dir_all(dir).map_err(|_| INVALID)?;
        if dir.is_symlink() {
            return Err(INVALID);
        }
    }
    let lock_path = dir.join("operator.lock");
    #[cfg(all(windows, not(feature = "portable-backend")))]
    Ops::reject_reparse_point(&lock_path).map_err(|_| INVALID)?;
    if lock_path.is_symlink() {
        return Err(INVALID);
    }
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|_| INVALID)?;
    lock.try_lock()
        .map_err(|_| "The CLI is editing the registry. Try again.")?;
    let mut value = open(dir)?;
    if value
        .registry
        .servers
        .keys()
        .any(|n| n.eq_ignore_ascii_case(&s.name))
    {
        return Err("That name is already registered");
    }
    let spec = McpServerSpec {
        transport: McpTransport::Stdio {
            command: s.command.clone(),
            args: s.args.clone(),
            cwd: None,
            env_allowlist_extra: Vec::new(),
            env_vars: Default::default(),
            env_refs: Default::default(),
        },
        summary: "Local server shared from SkyStrike".into(),
        tool_usage: Default::default(),
        timeout_ms: 30000,
        approval_policy: Default::default(),
    };
    value
        .registry
        .insert_validated(s.name.clone(), spec)
        .map_err(|_| "Invalid shared server specification")?;
    let bytes = serde_json::to_vec_pretty(&value).map_err(|_| INVALID)?;
    if bytes.len() > 1_048_576 {
        return Err("Registry is full");
    }
    let path = dir.join("mcp.json");
    #[cfg(all(windows, not(feature = "portable-backend")))]
    skystrike_win::private_fs::safe_atomic_write(&path, &bytes).map_err(|_| INVALID)?;
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        use std::io::Write;
        let tmp = dir.join(format!("mcp-{}.part", std::process::id()));
        let mut opts = File::options();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp).map_err(|_| INVALID)?;
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|_| INVALID)?;
        drop(file);
        std::fs::rename(tmp, path).map_err(|_| INVALID)?;
    }
    Ok(())
}
#[test]
fn explicit_stdio_exchange_is_atomic_and_refuses_secret_args() {
    let dir = std::env::temp_dir().join(format!("sky-interop-{}", std::process::id()));
    let mut s = McpServerConfig {
        name: "fixture".into(),
        command: "node".into(),
        args: vec!["mock.js".into()],
    };
    export(&dir, &s).unwrap();
    assert!(export(&dir, &s).is_err());
    assert_eq!(list(&dir).unwrap().len(), 1);
    assert_eq!(import(&dir, "fixture").unwrap(), s);
    s.name = "sensitive".into();
    s.args.push("--token".into());
    assert!(export(&dir, &s).is_err());
    for f in ["operator.lock", "mcp.json"] {
        std::fs::remove_file(dir.join(f)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}
