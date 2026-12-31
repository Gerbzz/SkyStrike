//! Outbound Multi-Transport MCP Broker, BM25 Deferred Catalog, OAuth 2.1 PKCE,
//! and DPAPI Credential Vault Lifecycle (`skystrike-providers::mcp_broker`).
//!
//! Pure-Rust implementation covering:
//! - [`transport`]: `McpRegistry` (`Stdio`, `StreamableHttp`, `LegacySse`),
//!   `IsolatedMcpServer` graceful degradation with `[1s, 2s]` transient retries
//!   on `408/425/429/5xx`, cycle-safe `nextCursor` pagination, strict minimal
//!   environment allowlists, and denial of server-initiated `sampling`/`elicitation`/`roots`.
//! - [`bm25`]: CamelCase-splitting weighted BM25 `LocalMcpCatalog` exposing a single
//!   deferred `search_mcp_tools` meta-tool (`name=4.0, summary=1.0, description=1.0,
//!   schema=0.5`) with char-boundary description caps and untrusted delimiters, plus
//!   `AuthoritativeCallRegistry` (canonical RFC 8785 SHA-256 digests, `host_verified`,
//!   and fsynced `JsonlReceiptWriter`).
//! - [`oauth`]: OAuth 2.1 S256 PKCE, `OAuthLoopbackListener` (`127.0.0.1:0`,
//!   constant-time `state` check, `Cache-Control: no-store`), RFC 9728 Protected
//!   Resource Metadata parser, and `reqwest::redirect::Policy::none()` cross-origin
//!   `Authorization` guard.
//! - [`vault_lifecycle`]: Versioned `CredentialRef` (`sky1:<ns>:<family>:<sha256>:<gen>`),
//!   write-ahead `GenerationJournal` (`Staging -> Verified -> Deleted`),
//!   `SecretAuditor` / CAS `SecretMigrator`, and `CredentialConsumerIndex` delete guard.

pub mod bm25;
pub mod oauth;
pub mod transport;
pub mod vault_lifecycle;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::ProviderError;

pub use bm25::{
    AuthoritativeCallRegistry, CallApprovalState, CallReceipt, CatalogSearchHit, CatalogToolDef,
    ClaimDecision, DEFAULT_DESCRIPTION_CAP_CHARS, DEFAULT_INSTRUCTIONS_CAP_CHARS,
    JsonlReceiptWriter, LocalMcpCatalog, PreparedCall, SEARCH_MCP_TOOLS_NAME, cap_description,
    tokenize_terms, validate_arguments_against_schema, validate_tool_schema, wrap_untrusted_text,
};
pub use oauth::{
    AuthorizationServerMetadata, OAuthCallbackOutcome, OAuthCallbackResult, OAuthHttpClient,
    OAuthLoopbackListener, OAuthServerConfig, OAuthState, OAuthTokenSet, PkceChallenge,
    ProtectedResourceMetadata, WwwAuthenticateChallenge, build_authorization_url, is_localhost,
    is_oauth_loopback_host, parse_www_authenticate, protected_resource_metadata_candidates,
    resource_contains, same_origin, validate_oauth_authorize_url,
};
pub use transport::{
    DEFAULT_MAX_TOOL_PAGES, DEFAULT_MAX_TOTAL_TOOLS, IsolatedMcpServer, McpBrokerRuntime,
    McpClientSession, McpLaunchEnv, McpRegistry, McpServerSpec, McpToolSchema, McpTransport,
    McpTransportError, McpTransportKind, NetworkEndpoint, PublicServerProjection,
    ServerFailureReport, ServerRequestAction, TRANSIENT_RETRY_DELAYS, build_minimal_stdio_env,
    build_minimal_stdio_env_from, classify_server_request, denied_server_request_response,
    is_transient_http_status,
};
pub use vault_lifecycle::{
    AuditFieldHit, AuditFindingKind, AuditReport, CredentialConsumerIndex, CredentialRef,
    DpapiVaultBackend, GenerationJournal, GenerationRecord, GenerationState, InMemorySecretBackend,
    KEY_REFERENCE_PREFIX, MAX_VAULT_SECRET_BYTES, MigrationJournalRecord, MigrationReport,
    MigrationState, SecretAuditor, SecretBackend, SecretMigrator, VaultLifecycleError, VaultStore,
    VaultStoreConfig, ZeroizingBytes,
};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Constant-time byte-slice equality preventing timing side-channels on OAuth
/// `state`, PKCE verifiers, vault read-after-write verification, and digests.
#[inline]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        diff |= lhs ^ rhs;
    }
    std::hint::black_box(diff) == 0
}

/// Computes a FIPS 180-4 SHA-256 digest using `skystrike-core`'s zero-dependency kernel.
#[inline]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    skystrike_core::ledger::json_codec::sha256(data)
}

/// Computes a lowercase 64-character hexadecimal SHA-256 digest.
#[inline]
pub fn sha256_hex(data: &[u8]) -> String {
    skystrike_core::ledger::json_codec::sha256_hex(data)
}

/// Encodes `value` into single-line RFC 8785 (JCS) canonical JSON.
pub fn canonical_json_string<T: Serialize>(value: &T) -> Result<String, ProviderError> {
    skystrike_core::ledger::json_codec::to_canonical_json_string(value)
        .map_err(|e| ProviderError::Config(format!("canonical JSON encoding failed: {e}")))
}

/// Computes the deterministic SHA-256 hex digest of `value`'s RFC 8785 canonical JSON form.
pub fn canonical_sha256_hex<T: Serialize>(value: &T) -> Result<String, ProviderError> {
    skystrike_core::ledger::json_codec::canonical_request_hash(value)
        .map_err(|e| ProviderError::Config(format!("canonical JSON hashing failed: {e}")))
}

/// Encodes bytes into lowercase hexadecimal ASCII.
pub fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Fills `buf` with cryptographically secure random bytes from the OS CSPRNG.
pub fn fill_csprng(buf: &mut [u8]) -> Result<(), ProviderError> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let len = u32::try_from(buf.len())
            .map_err(|_| ProviderError::Vault("CSPRNG request exceeds u32::MAX".into()))?;
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(ProviderError::Vault(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                status as u32
            )));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        let mut f = fs::File::open("/dev/urandom")
            .map_err(|e| ProviderError::Vault(format!("open /dev/urandom: {e}")))?;
        f.read_exact(buf)
            .map_err(|e| ProviderError::Vault(format!("read /dev/urandom: {e}")))?;
        Ok(())
    }
}

/// Generates `num_bytes` of OS CSPRNG randomness formatted as `2 * num_bytes` lowercase hex chars.
pub fn random_hex(num_bytes: usize) -> Result<String, ProviderError> {
    let mut buf = vec![0u8; num_bytes];
    fill_csprng(&mut buf)?;
    let hex = hex_encode_lower(&buf);
    for b in &mut buf {
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
    Ok(hex)
}

/// Truncates `s` to at most `max_chars` Unicode scalar values, strictly preserving UTF-8 boundaries.
pub fn truncate_char_boundary(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_owned(),
        None => s.to_owned(),
    }
}

/// Returns current UNIX epoch time in milliseconds.
pub(crate) fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns current UNIX epoch time in seconds.
pub(crate) fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Returns `true` when `meta` describes a symbolic link or Windows NTFS reparse point/junction.
pub(crate) fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

/// Rejects symlinks and Windows NTFS reparse points/junctions on `path` if it exists.
pub(crate) fn reject_symlink(path: &Path) -> Result<(), ProviderError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(ProviderError::PolicyRejected(format!(
                    "refusing symlink or reparse point path '{}'",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(ProviderError::Vault(format!(
            "inspect path '{}': {err}",
            path.display()
        ))),
    }
}

/// Crash-safe atomic file write: rejects symlinks, writes sibling temp file with `create_new`,
/// fsyncs, closes, and atomically replaces `path`.
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), ProviderError> {
    reject_symlink(path)?;
    let parent = path.parent().ok_or_else(|| {
        ProviderError::Config(format!("path '{}' has no parent directory", path.display()))
    })?;
    fs::create_dir_all(parent).map_err(|e| {
        ProviderError::Vault(format!("create directory '{}': {e}", parent.display()))
    })?;
    reject_symlink(parent)?;

    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mcp_broker");
    let tmp_path = parent.join(format!(".{base}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProviderError::Vault(format!(
            "atomic write '{}': {err}",
            path.display()
        )));
    }
    Ok(())
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct Connections {
    #[serde(flatten)]
    pub registry: McpRegistry,
    #[serde(default)]
    pub oauth_tokens: std::collections::BTreeMap<String, CredentialRef>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_handles_equal_unequal_and_different_lengths() {
        assert!(constant_time_eq(b"state-token-123", b"state-token-123"));
        assert!(!constant_time_eq(b"state-token-123", b"state-token-124"));
        assert!(!constant_time_eq(b"short", b"longer"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn csprng_produces_distinct_non_zero_entropy() {
        let a = random_hex(16).expect("csprng a");
        let b = random_hex(16).expect("csprng b");
        assert_eq!(a.len(), 32);
        assert_eq!(b.len(), 32);
        assert_ne!(a, b);
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
    }

    #[test]
    fn truncate_char_boundary_preserves_multibyte_utf8() {
        let text = "Hello 🚀 世界 مرحبا";
        assert_eq!(truncate_char_boundary(text, 7), "Hello 🚀");
        assert_eq!(truncate_char_boundary(text, 0), "");
        assert_eq!(truncate_char_boundary(text, 100), text);
    }
}
