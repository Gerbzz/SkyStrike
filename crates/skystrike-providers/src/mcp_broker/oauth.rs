//! Pure-Rust OAuth 2.1 S256 PKCE, Ephemeral Loopback Callback Listener,
//! RFC 9728 Protected Resource Metadata Parser, and Cross-Origin Redirect Guard.
//!
//! Security invariants enforced unconditionally:
//! - PKCE uses S256 exclusively (RFC 7636); `plain` is never emitted.
//! - Ephemeral loopback listener binds `127.0.0.1:0` (or configured loopback port),
//!   validates `state` in constant time, rejects duplicate parameters, and sets
//!   `Cache-Control: no-store` on every HTTP response.
//! - RFC 9728 Protected Resource Metadata validates same-origin path-segment
//!   containment and rejects userinfo/fragment/non-HTTPS non-loopback URLs.
//! - [`OAuthHttpClient`] configures `reqwest::redirect::Policy::none()` and
//!   hard-blocks any cross-origin redirect that carries an `Authorization` header
//!   or token-exchange form body.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, LOCATION};
use reqwest::{Client, Method, StatusCode, Url, redirect};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::time::{Instant, timeout};

use crate::ProviderError;
use crate::mcp_broker::vault_lifecycle::{CredentialRef, SecretBackend, VaultStore};
use crate::mcp_broker::{constant_time_eq, fill_csprng, now_epoch_secs, sha256_bytes};

/// Maximum metadata / token response size accepted from OAuth servers (1 MiB).
pub const MAX_OAUTH_RESPONSE_BYTES: usize = 1024 * 1024;

/// Maximum raw HTTP request header block accepted by [`OAuthLoopbackListener`] (8 KiB).
const MAX_LOOPBACK_HEADER_BYTES: usize = 8192;

/// Default maximum same-origin redirects manually followed by [`OAuthHttpClient`].
pub const DEFAULT_MAX_REDIRECTS: usize = 5;

/// Public OAuth 2.1 client configuration attached to an HTTP/SSE MCP server.
/// Never stores access or refresh tokens (those live exclusively in [`VaultStore`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthServerConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub callback_host: Option<String>,
    #[serde(default)]
    pub callback_port: u16,
}

impl OAuthServerConfig {
    /// Validates public OAuth client settings against injection and host-spoofing rules.
    pub fn validate(&self) -> Result<(), ProviderError> {
        if let Some(host) = &self.callback_host
            && !matches!(host.as_str(), "" | "localhost" | "127.0.0.1" | "::1")
        {
            return Err(ProviderError::Config(format!(
                "OAuth callback_host must be localhost, 127.0.0.1, or ::1 (got '{host}')"
            )));
        }
        if let Some(client_id) = &self.client_id
            && (client_id.trim().is_empty()
                || client_id.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)))
        {
            return Err(ProviderError::Config(
                "invalid OAuth client_id (empty or contains control bytes)".into(),
            ));
        }
        for scope in &self.scopes {
            if !is_valid_oauth_scope(scope) {
                return Err(ProviderError::Config(format!(
                    "invalid OAuth scope '{scope}': must be printable ASCII without spaces/quotes/backslashes"
                )));
            }
        }
        Ok(())
    }

    pub fn effective_callback_host(&self) -> &str {
        match self.callback_host.as_deref() {
            Some(h) if !h.is_empty() => h,
            _ => "127.0.0.1",
        }
    }
}

/// Validates one RFC 6749 scope token (`%x21 / %x23-5B / %x5D-7E`).
pub fn is_valid_oauth_scope(scope: &str) -> bool {
    !scope.is_empty()
        && scope
            .bytes()
            .all(|b| (33..=126).contains(&b) && b != b'"' && b != b'\\')
}

/// Matches ASCII case variants of `"localhost"` while rejecting non-ASCII
/// Unicode case-fold lookalikes (e.g. Kelvin sign `K`).
pub fn is_localhost(host: &str) -> bool {
    host.len() == "localhost".len() && host.eq_ignore_ascii_case("localhost")
}

/// Returns `true` strictly for `localhost`, `127.0.0.1`, or `::1` (`[::1]`).
pub fn is_oauth_loopback_host(host: &str) -> bool {
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    is_localhost(trimmed) || trimmed == "127.0.0.1" || trimmed == "::1"
}

/// Returns `true` iff `a` and `b` share the exact same scheme, host, and effective port.
pub fn same_origin(a: &Url, b: &Url) -> bool {
    let scheme_eq = a.scheme().eq_ignore_ascii_case(b.scheme());
    let host_eq = match (a.host_str(), b.host_str()) {
        (Some(ha), Some(hb)) => ha.eq_ignore_ascii_case(hb),
        _ => false,
    };
    scheme_eq && host_eq && a.port_or_known_default() == b.port_or_known_default()
}

/// Validates that an OAuth authorization, metadata, or token URL is safe:
/// - No whitespace, CR, LF, or NUL
/// - No embedded userinfo (`user:pass@`) or fragment (`#...`)
/// - Uses `https`, or `http` strictly on an explicit OAuth loopback host.
pub fn validate_oauth_authorize_url(raw: &str) -> Result<Url, ProviderError> {
    if raw.is_empty()
        || raw
            .bytes()
            .any(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0))
    {
        return Err(ProviderError::PolicyRejected(
            "OAuth URL contains whitespace or control bytes".into(),
        ));
    }
    let parsed = Url::parse(raw)
        .map_err(|e| ProviderError::PolicyRejected(format!("invalid OAuth URL: {e}")))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ProviderError::PolicyRejected(
            "OAuth URL must not contain embedded userinfo credentials".into(),
        ));
    }
    if parsed.fragment().is_some() {
        return Err(ProviderError::PolicyRejected(
            "OAuth URL must not contain a fragment".into(),
        ));
    }
    let Some(host) = parsed.host_str() else {
        return Err(ProviderError::PolicyRejected(
            "OAuth URL is missing a host".into(),
        ));
    };
    let scheme_ok = match parsed.scheme() {
        "https" => true,
        "http" => is_oauth_loopback_host(host),
        _ => false,
    };
    if !scheme_ok {
        return Err(ProviderError::PolicyRejected(
            "OAuth URL must use HTTPS or an explicit loopback HTTP host".into(),
        ));
    }
    Ok(parsed)
}

/// Checks RFC 9728 parent-resource containment: `resource` must share origin
/// with `endpoint`, have no userinfo/fragment, match query if `resource` defines
/// one, and equal `endpoint`'s path or be a strict path-segment prefix.
pub fn resource_contains(resource: &Url, endpoint: &Url) -> bool {
    if !resource.username().is_empty()
        || resource.password().is_some()
        || resource.fragment().is_some()
        || !same_origin(resource, endpoint)
    {
        return false;
    }
    if resource.query().is_some() && resource.query() != endpoint.query() {
        return false;
    }
    let parent = resource.path().trim_end_matches('/');
    let child = endpoint.path().trim_end_matches('/');
    if parent.is_empty() {
        return true;
    }
    child == parent
        || (child.len() > parent.len()
            && child.starts_with(parent)
            && child.as_bytes()[parent.len()] == b'/')
}

// ============================================================================
// PKCE S256 & Cryptographic OAuth State
// ============================================================================

/// OAuth 2.1 S256 PKCE verifier + challenge pair (RFC 7636).
#[derive(Clone, PartialEq, Eq)]
pub struct PkceChallenge {
    verifier: String,
    challenge: String,
}

impl PkceChallenge {
    /// Generates a fresh 256-bit CSPRNG PKCE verifier (43 base64url chars) and S256 challenge.
    pub fn generate() -> Result<Self, ProviderError> {
        let mut raw = [0u8; 32];
        fill_csprng(&mut raw)?;
        let verifier = URL_SAFE_NO_PAD.encode(raw);
        for b in &mut raw {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        Self::from_verifier(&verifier)
    }

    /// Computes the S256 PKCE challenge from a caller-supplied RFC 7636 verifier
    /// (`43..=128` characters from `[A-Za-z0-9\-._~]`).
    pub fn from_verifier(verifier: &str) -> Result<Self, ProviderError> {
        if !(43..=128).contains(&verifier.len())
            || !verifier
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~'))
        {
            return Err(ProviderError::Config(
                "PKCE code_verifier must be 43..=128 RFC 7636 unreserved ASCII characters".into(),
            ));
        }
        let digest = sha256_bytes(verifier.as_bytes());
        let challenge = URL_SAFE_NO_PAD.encode(digest);
        Ok(Self {
            verifier: verifier.to_owned(),
            challenge,
        })
    }

    pub fn code_verifier(&self) -> &str {
        &self.verifier
    }

    pub fn code_challenge(&self) -> &str {
        &self.challenge
    }

    pub const fn code_challenge_method(&self) -> &'static str {
        "S256"
    }

    /// Verifies a received `verifier` against this challenge in constant time.
    pub fn verify_verifier(&self, candidate_verifier: &str) -> bool {
        match Self::from_verifier(candidate_verifier) {
            Ok(recomputed) => {
                constant_time_eq(recomputed.challenge.as_bytes(), self.challenge.as_bytes())
            }
            Err(_) => false,
        }
    }
}

impl std::fmt::Debug for PkceChallenge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PkceChallenge")
            .field("verifier", &"[REDACTED]")
            .field("challenge", &self.challenge)
            .field("method", &"S256")
            .finish()
    }
}

/// Cryptographic OAuth 2.1 `state` CSRF token with constant-time verification.
#[derive(Clone)]
pub struct OAuthState(String);

impl OAuthState {
    pub fn generate() -> Result<Self, ProviderError> {
        let mut raw = [0u8; 32];
        fill_csprng(&mut raw)?;
        let token = URL_SAFE_NO_PAD.encode(raw);
        for b in &mut raw {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        Ok(Self(token))
    }

    pub fn from_raw(state: impl Into<String>) -> Result<Self, ProviderError> {
        let s = state.into();
        if s.is_empty() || s.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
            return Err(ProviderError::Config(
                "OAuth state must be non-empty printable ASCII".into(),
            ));
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Constant-time comparison against a callback's `state` query parameter.
    pub fn verify(&self, received: &str) -> bool {
        constant_time_eq(self.0.as_bytes(), received.as_bytes())
    }
}

impl std::fmt::Debug for OAuthState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OAuthState([REDACTED])")
    }
}

// ============================================================================
// RFC 9728 Protected Resource Metadata & WWW-Authenticate Parsing
// ============================================================================

/// One parsed challenge from an HTTP `WWW-Authenticate` header (RFC 9110 / RFC 6750 / RFC 9728).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WwwAuthenticateChallenge {
    pub scheme: String,
    pub params: BTreeMap<String, String>,
}

/// Parses one HTTP `WWW-Authenticate` header value into structured auth challenges.
pub fn parse_www_authenticate(header: &str) -> Vec<WwwAuthenticateChallenge> {
    let mut challenges = Vec::new();
    let bytes = header.as_bytes();
    let mut i = 0;

    let skip_ws_comma = |pos: &mut usize| {
        while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b',') {
            *pos += 1;
        }
    };

    let read_token = |pos: &mut usize| -> String {
        let start = *pos;
        while *pos < bytes.len()
            && bytes[*pos].is_ascii_graphic()
            && !matches!(bytes[*pos], b'=' | b',' | b'"')
        {
            *pos += 1;
        }
        header[start..*pos].to_owned()
    };

    let read_quoted = |pos: &mut usize| -> String {
        // Assumes opening '"' at *pos.
        *pos += 1;
        let mut out = String::new();
        while *pos < bytes.len() {
            let b = bytes[*pos];
            *pos += 1;
            if b == b'\\' && *pos < bytes.len() {
                out.push(bytes[*pos] as char);
                *pos += 1;
            } else if b == b'"' {
                break;
            } else {
                out.push(b as char);
            }
        }
        out
    };

    while i < bytes.len() {
        skip_ws_comma(&mut i);
        if i >= bytes.len() {
            break;
        }
        let scheme = read_token(&mut i);
        if scheme.is_empty() {
            i += 1;
            continue;
        }
        let mut params = BTreeMap::new();
        loop {
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            // Peek ahead to decide if the next token is a `key=value` param or a new scheme.
            let save = i;
            if bytes[i] == b',' {
                i += 1;
                while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
                    i += 1;
                }
            }
            let token_start = i;
            let key = read_token(&mut i);
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'=' && !key.is_empty() {
                i += 1;
                while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
                    i += 1;
                }
                let val = if i < bytes.len() && bytes[i] == b'"' {
                    read_quoted(&mut i)
                } else {
                    read_token(&mut i)
                };
                params.insert(key.to_ascii_lowercase(), val);
            } else {
                // Not a key=value parameter; rewind so the outer loop parses the next scheme.
                i = if token_start > save {
                    token_start
                } else {
                    save
                };
                if i == save {
                    break;
                }
                break;
            }
        }
        challenges.push(WwwAuthenticateChallenge { scheme, params });
    }
    challenges
}

/// Derives ordered RFC 9728 Protected Resource Metadata discovery URLs for `endpoint`:
/// 1. Explicit `resource_metadata="..."` parameters from `WWW-Authenticate` headers
/// 2. Path-aware well-known URI `/.well-known/oauth-protected-resource/<endpoint-path>`
/// 3. Root well-known URI `/.well-known/oauth-protected-resource`
pub fn protected_resource_metadata_candidates(
    endpoint: &Url,
    www_authenticate_headers: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    for header in www_authenticate_headers {
        for ch in parse_www_authenticate(header) {
            if let Some(meta_url) = ch.params.get("resource_metadata")
                && !meta_url.is_empty()
                && !out.contains(meta_url)
            {
                out.push(meta_url.clone());
            }
        }
    }

    let trimmed_path = endpoint.path().trim_start_matches('/');
    if !trimmed_path.is_empty() {
        let mut path_well_known = endpoint.clone();
        path_well_known.set_query(None);
        path_well_known.set_fragment(None);
        path_well_known.set_path(&format!(
            "/.well-known/oauth-protected-resource/{trimmed_path}"
        ));
        let s = path_well_known.to_string();
        if !out.contains(&s) {
            out.push(s);
        }
    }

    let mut root_well_known = endpoint.clone();
    root_well_known.set_query(None);
    root_well_known.set_fragment(None);
    root_well_known.set_path("/.well-known/oauth-protected-resource");
    let root_s = root_well_known.to_string();
    if !out.contains(&root_s) {
        out.push(root_s);
    }

    out
}

/// RFC 9728 OAuth 2.0 Protected Resource Metadata document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtectedResourceMetadata {
    pub resource: String,
    #[serde(default)]
    pub authorization_servers: Vec<String>,
    #[serde(default)]
    pub scopes_supported: Vec<String>,
    #[serde(default)]
    pub bearer_methods_supported: Vec<String>,
    #[serde(default)]
    pub resource_name: Option<String>,
}

impl ProtectedResourceMetadata {
    /// Parses and strictly validates an RFC 9728 Protected Resource Metadata JSON payload
    /// against `endpoint` (verifying resource containment and safe authorization server URLs).
    pub fn parse_and_validate(bytes: &[u8], endpoint: &Url) -> Result<Self, ProviderError> {
        if bytes.len() > MAX_OAUTH_RESPONSE_BYTES {
            return Err(ProviderError::PolicyRejected(
                "RFC 9728 metadata response exceeds 1 MiB limit".into(),
            ));
        }
        let meta: Self = serde_json::from_slice(bytes).map_err(|e| {
            ProviderError::Transport(format!("invalid RFC 9728 Protected Resource Metadata: {e}"))
        })?;
        let resource_url = validate_oauth_authorize_url(&meta.resource)?;
        if !resource_contains(&resource_url, endpoint) {
            return Err(ProviderError::PolicyRejected(format!(
                "RFC 9728 declared resource '{}' does not contain MCP endpoint '{}'",
                meta.resource, endpoint
            )));
        }
        for server in &meta.authorization_servers {
            let _ = validate_oauth_authorize_url(server)?;
        }
        for scope in &meta.scopes_supported {
            if !is_valid_oauth_scope(scope) {
                return Err(ProviderError::PolicyRejected(format!(
                    "RFC 9728 metadata contains invalid scope '{scope}'"
                )));
            }
        }
        Ok(meta)
    }
}

/// RFC 8414 OAuth 2.0 Authorization Server Metadata document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizationServerMetadata {
    pub issuer: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    #[serde(default)]
    pub registration_endpoint: Option<String>,
    #[serde(default)]
    pub code_challenge_methods_supported: Vec<String>,
    #[serde(default)]
    pub scopes_supported: Vec<String>,
}

impl AuthorizationServerMetadata {
    pub fn parse_and_validate(bytes: &[u8]) -> Result<Self, ProviderError> {
        if bytes.len() > MAX_OAUTH_RESPONSE_BYTES {
            return Err(ProviderError::PolicyRejected(
                "RFC 8414 metadata response exceeds 1 MiB limit".into(),
            ));
        }
        let meta: Self = serde_json::from_slice(bytes).map_err(|e| {
            ProviderError::Transport(format!("invalid RFC 8414 server metadata: {e}"))
        })?;
        let _ = validate_oauth_authorize_url(&meta.issuer)?;
        let _ = validate_oauth_authorize_url(&meta.authorization_endpoint)?;
        let _ = validate_oauth_authorize_url(&meta.token_endpoint)?;
        if let Some(reg) = &meta.registration_endpoint {
            let _ = validate_oauth_authorize_url(reg)?;
        }
        meta.ensure_s256_pkce()?;
        Ok(meta)
    }

    /// Ensures the authorization server supports OAuth 2.1 S256 PKCE.
    pub fn ensure_s256_pkce(&self) -> Result<(), ProviderError> {
        if !self.code_challenge_methods_supported.is_empty()
            && !self
                .code_challenge_methods_supported
                .iter()
                .any(|m| m == "S256")
        {
            return Err(ProviderError::PolicyRejected(
                "OAuth authorization server does not advertise S256 PKCE support".into(),
            ));
        }
        Ok(())
    }
}

/// Builds a validated OAuth 2.1 authorization URL carrying S256 PKCE, CSRF `state`,
/// and RFC 8707 `resource` indicator.
pub fn build_authorization_url(
    authorization_endpoint: &str,
    client_id: &str,
    redirect_uri: &str,
    resource: &str,
    scopes: &[String],
    pkce: &PkceChallenge,
    state: &OAuthState,
) -> Result<Url, ProviderError> {
    let mut url = validate_oauth_authorize_url(authorization_endpoint)?;
    let _ = validate_oauth_authorize_url(redirect_uri)?;
    let _ = validate_oauth_authorize_url(resource)?;
    if client_id.trim().is_empty() || client_id.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
        return Err(ProviderError::Config("invalid OAuth client_id".into()));
    }
    for scope in scopes {
        if !is_valid_oauth_scope(scope) {
            return Err(ProviderError::Config(format!(
                "invalid OAuth scope '{scope}'"
            )));
        }
    }
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("response_type", "code");
        pairs.append_pair("client_id", client_id);
        pairs.append_pair("redirect_uri", redirect_uri);
        pairs.append_pair("code_challenge", pkce.code_challenge());
        pairs.append_pair("code_challenge_method", pkce.code_challenge_method());
        pairs.append_pair("state", state.as_str());
        pairs.append_pair("resource", resource);
        if !scopes.is_empty() {
            pairs.append_pair("scope", &scopes.join(" "));
        }
    }
    Ok(url)
}

// ============================================================================
// OAuthLoopbackListener (`127.0.0.1:0`, constant-time state, Cache-Control: no-store)
// ============================================================================

/// Authorized callback payload extracted from the OAuth 2.1 redirect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthCallbackResult {
    pub code: String,
    pub state: String,
    pub iss: Option<String>,
}

/// Terminal outcome returned by [`OAuthLoopbackListener::wait_for_callback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OAuthCallbackOutcome {
    Authorized(OAuthCallbackResult),
    Denied {
        error: String,
        error_description: Option<String>,
    },
}

/// Ephemeral pure-Rust loopback HTTP/1.1 callback server bound to `127.0.0.1:0`
/// (or a configured loopback host/port) enforcing constant-time `state` verification
/// and `Cache-Control: no-store` on every response.
pub struct OAuthLoopbackListener {
    listener: TcpListener,
    local_addr: SocketAddr,
    redirect_host: String,
}

impl OAuthLoopbackListener {
    /// Binds an OS-assigned ephemeral loopback port on `127.0.0.1:0`.
    pub async fn bind_ephemeral() -> Result<Self, ProviderError> {
        Self::bind_host_port("127.0.0.1", 0).await
    }

    /// Binds according to an [`OAuthServerConfig`], defaulting to `127.0.0.1:0`.
    pub async fn bind_for_config(cfg: &OAuthServerConfig) -> Result<Self, ProviderError> {
        cfg.validate()?;
        Self::bind_host_port(cfg.effective_callback_host(), cfg.callback_port).await
    }

    async fn bind_host_port(host: &str, port: u16) -> Result<Self, ProviderError> {
        let bind_ip: IpAddr = match host {
            "127.0.0.1" | "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
            "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
            other => {
                return Err(ProviderError::Config(format!(
                    "OAuth callback host '{other}' is not loopback"
                )));
            }
        };
        let listener = TcpListener::bind(SocketAddr::new(bind_ip, port))
            .await
            .map_err(|e| {
                ProviderError::Transport(format!(
                    "bind OAuth loopback listener {bind_ip}:{port}: {e}"
                ))
            })?;
        let local_addr = listener.local_addr().map_err(|e| {
            ProviderError::Transport(format!("inspect OAuth loopback local_addr: {e}"))
        })?;
        Ok(Self {
            listener,
            local_addr,
            redirect_host: host.to_owned(),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the exact `redirect_uri` (e.g. `http://127.0.0.1:<port>/callback`).
    pub fn redirect_uri(&self) -> String {
        let host = if self.redirect_host == "::1" {
            "[::1]"
        } else {
            &self.redirect_host
        };
        format!("http://{host}:{}/callback", self.local_addr.port())
    }

    /// Waits for a valid OAuth callback matching `expected_state` in constant time.
    ///
    /// Invalid paths, non-GET methods, mismatched states, or duplicate query params
    /// receive `400 Bad Request` with `Cache-Control: no-store` without aborting
    /// the listener (preventing stray favicon or probe requests from breaking login).
    pub async fn wait_for_callback(
        self,
        expected_state: &str,
        wait_timeout: Duration,
    ) -> Result<OAuthCallbackOutcome, ProviderError> {
        if expected_state.is_empty() {
            return Err(ProviderError::Config(
                "expected OAuth state must be non-empty".into(),
            ));
        }
        let deadline = Instant::now() + wait_timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(ProviderError::Transport("oauth_timeout".into()));
            }
            let (mut stream, _) = match timeout(remaining, self.listener.accept()).await {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => {
                    return Err(ProviderError::Transport(format!(
                        "OAuth callback accept failed: {e}"
                    )));
                }
                Err(_) => return Err(ProviderError::Transport("oauth_timeout".into())),
            };

            let read_budget = remaining.min(Duration::from_secs(5));
            let request_bytes = match read_http_headers(&mut stream, read_budget).await {
                Ok(bytes) => bytes,
                Err(_) => {
                    let _ = write_loopback_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "Invalid OAuth callback.\n",
                    )
                    .await;
                    continue;
                }
            };

            match evaluate_callback_request(&request_bytes, expected_state) {
                Ok(outcome) => {
                    let body = match &outcome {
                        OAuthCallbackOutcome::Authorized(_) => {
                            "Sign-in response received. You may close this tab.\n"
                        }
                        OAuthCallbackOutcome::Denied { .. } => {
                            "Authorization was denied. You may close this tab.\n"
                        }
                    };
                    let _ = write_loopback_response(&mut stream, 200, "OK", body).await;
                    return Ok(outcome);
                }
                Err(status_msg) => {
                    let _ = write_loopback_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{status_msg}\n"),
                    )
                    .await;
                }
            }
        }
    }
}

async fn read_http_headers(
    stream: &mut tokio::net::TcpStream,
    budget: Duration,
) -> Result<Vec<u8>, ProviderError> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let deadline = Instant::now() + budget;
    loop {
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            return Ok(buf);
        }
        if buf.len() >= MAX_LOOPBACK_HEADER_BYTES {
            return Err(ProviderError::PolicyRejected(
                "OAuth callback request headers exceeded 8 KiB".into(),
            ));
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(ProviderError::Transport(
                "callback header read timeout".into(),
            ));
        }
        let n = timeout(rem, stream.read(&mut chunk))
            .await
            .map_err(|_| ProviderError::Transport("callback header read timeout".into()))?
            .map_err(|e| ProviderError::Transport(format!("callback read error: {e}")))?;
        if n == 0 {
            break;
        }
        let allowed = (MAX_LOOPBACK_HEADER_BYTES - buf.len()).min(n);
        buf.extend_from_slice(&chunk[..allowed]);
    }
    Ok(buf)
}

async fn write_loopback_response(
    stream: &mut tokio::net::TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Cache-Control: no-store\r\n\
         Pragma: no-cache\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.shutdown().await
}

fn evaluate_callback_request(
    raw: &[u8],
    expected_state: &str,
) -> Result<OAuthCallbackOutcome, &'static str> {
    let text = std::str::from_utf8(raw).map_err(|_| "Invalid OAuth callback.")?;
    let first_line = text.lines().next().ok_or("Invalid OAuth callback.")?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next().ok_or("Invalid OAuth callback.")?;
    let target = parts.next().ok_or("Invalid OAuth callback.")?;
    let version = parts.next().ok_or("Invalid OAuth callback.")?;

    if method != "GET" || !(version == "HTTP/1.1" || version == "HTTP/1.0") {
        return Err("Invalid OAuth callback.");
    }

    let (path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    if path != "/callback" {
        return Err("Invalid OAuth callback.");
    }

    let params = parse_query_multi(raw_query).ok_or("Invalid OAuth callback.")?;
    let states = params.get("state").ok_or("Invalid OAuth callback.")?;
    if states.len() != 1 || !constant_time_eq(states[0].as_bytes(), expected_state.as_bytes()) {
        return Err("Invalid OAuth state.");
    }
    let verified_state = states[0].clone();

    if let Some(errors) = params.get("error") {
        if errors.len() != 1 {
            return Err("Invalid OAuth callback.");
        }
        let desc = params.get("error_description").and_then(|v| {
            if v.len() == 1 {
                Some(v[0].clone())
            } else {
                None
            }
        });
        return Ok(OAuthCallbackOutcome::Denied {
            error: errors[0].clone(),
            error_description: desc,
        });
    }

    let codes = params.get("code").ok_or("Invalid OAuth callback.")?;
    if codes.len() != 1 || codes[0].is_empty() {
        return Err("Invalid OAuth callback.");
    }
    let iss = match params.get("iss") {
        None => None,
        Some(v) if v.len() == 1 => Some(v[0].clone()),
        Some(_) => return Err("Invalid OAuth callback."),
    };

    Ok(OAuthCallbackOutcome::Authorized(OAuthCallbackResult {
        code: codes[0].clone(),
        state: verified_state,
        iss,
    }))
}

fn parse_query_multi(query: &str) -> Option<BTreeMap<String, Vec<String>>> {
    let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if query.is_empty() {
        return Some(map);
    }
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, ""));
        let k = percent_decode(raw_k)?;
        let v = percent_decode(raw_v)?;
        map.entry(k).or_default().push(v);
    }
    Some(map)
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return None;
                }
                let hi = hex_nibble(bytes[i + 1])?;
                let lo = hex_nibble(bytes[i + 2])?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ============================================================================
// OAuth Token Persistence & Cross-Origin Redirect-Guarded HTTP Client
// ============================================================================

/// Persisted OAuth 2.1 token set (stored encrypted in [`VaultStore`], never plaintext on disk).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthTokenSet {
    pub access_token: String,
    #[serde(default = "default_bearer_type")]
    pub token_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_in: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default = "now_epoch_secs")]
    pub issued_at_epoch_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,
}

fn default_bearer_type() -> String {
    "Bearer".to_owned()
}

impl std::fmt::Debug for OAuthTokenSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthTokenSet")
            .field("token_type", &self.token_type)
            .field("access_token", &"[REDACTED]")
            .field(
                "has_refresh_token",
                &self.refresh_token.as_ref().is_some_and(|s| !s.is_empty()),
            )
            .field("expires_in", &self.expires_in)
            .field("scope", &self.scope)
            .field("resource", &self.resource)
            .finish()
    }
}

impl OAuthTokenSet {
    /// Returns `true` if the token expires within `skew_secs` seconds.
    pub fn is_expired(&self, now_secs: u64, skew_secs: u64) -> bool {
        let Some(ttl) = self.expires_in else {
            return false;
        };
        let expiry = self.issued_at_epoch_secs.saturating_add(ttl);
        now_secs.saturating_add(skew_secs) >= expiry
    }

    /// Formats the `Authorization` header value (`Bearer <token>`), rejecting CRLF/NUL.
    pub fn authorization_header_value(&self) -> Result<String, ProviderError> {
        if self.access_token.is_empty()
            || self
                .access_token
                .bytes()
                .any(|b| matches!(b, b'\r' | b'\n' | 0))
            || self
                .token_type
                .bytes()
                .any(|b| matches!(b, b'\r' | b'\n' | 0))
        {
            return Err(ProviderError::PolicyRejected(
                "OAuth token contains empty or control characters".into(),
            ));
        }
        let scheme = if self.token_type.trim().is_empty() {
            "Bearer"
        } else {
            self.token_type.trim()
        };
        Ok(format!("{scheme} {}", self.access_token))
    }

    /// Encrypts and persists this token bundle inside [`VaultStore`] (transparently
    /// handling payloads > 2560 bytes via DPAPI overflow on Windows).
    pub fn save_to_vault<B: SecretBackend>(
        &self,
        vault: &VaultStore<B>,
        server_name: &str,
        endpoint_url: &str,
    ) -> Result<CredentialRef, ProviderError> {
        let payload = serde_json::to_vec(self)
            .map_err(|e| ProviderError::Vault(format!("serialize OAuthTokenSet: {e}")))?;
        let resource = format!("oauth/{server_name}/{}", endpoint_url.trim_end_matches('/'));
        vault
            .put("oauth-token", &resource, &payload)
            .map_err(Into::into)
    }

    /// Loads and decrypts an [`OAuthTokenSet`] from [`VaultStore`].
    pub fn load_from_vault<B: SecretBackend>(
        vault: &VaultStore<B>,
        reference: &CredentialRef,
    ) -> Result<Self, ProviderError> {
        let raw = vault.read(reference).map_err(ProviderError::from)?;
        serde_json::from_slice(raw.as_bytes())
            .map_err(|e| ProviderError::Vault(format!("decode OAuthTokenSet from vault: {e}")))
    }
}

/// Pure-Rust OAuth HTTP client built with `reqwest::redirect::Policy::none()`
/// enforcing strict cross-origin `Authorization` and credential-body protection.
#[derive(Debug, Clone)]
pub struct OAuthHttpClient {
    client: Client,
    max_redirects: usize,
}

impl OAuthHttpClient {
    pub fn new(request_timeout: Duration) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .timeout(request_timeout)
            .redirect(redirect::Policy::none())
            .build()
            .map_err(|e| ProviderError::Transport(format!("build OAuth HTTP client: {e}")))?;
        Ok(Self {
            client,
            max_redirects: DEFAULT_MAX_REDIRECTS,
        })
    }

    pub fn with_max_redirects(mut self, max_redirects: usize) -> Self {
        self.max_redirects = max_redirects;
        self
    }

    /// Executes an HTTP request with manual redirect handling under `redirect::Policy::none()`.
    ///
    /// Security rules:
    /// - Every redirect target must pass [`validate_oauth_authorize_url`].
    /// - If `headers` contains `Authorization` OR `require_same_origin` is `true`,
    ///   any redirect to a different origin fails closed with `ProviderError::PolicyRejected`.
    /// - Never forwards a POST body across origins.
    pub async fn send_guarded(
        &self,
        method: Method,
        initial_url: &Url,
        headers: &HeaderMap,
        body: Option<&[u8]>,
        require_same_origin: bool,
    ) -> Result<reqwest::Response, ProviderError> {
        let _ = validate_oauth_authorize_url(initial_url.as_str())?;
        let has_auth_header = headers.contains_key(AUTHORIZATION);
        let mut current_url = initial_url.clone();
        let mut current_method = method;
        let mut current_body = body.map(|b| b.to_vec());

        for hop in 0..=self.max_redirects {
            let mut req = self
                .client
                .request(current_method.clone(), current_url.clone())
                .headers(headers.clone());
            if let Some(ref payload) = current_body {
                req = req.body(payload.clone());
            }

            let resp = req
                .send()
                .await
                .map_err(|e| ProviderError::Transport(format!("OAuth HTTP request failed: {e}")))?;

            if !resp.status().is_redirection() {
                return Ok(resp);
            }
            if hop == self.max_redirects {
                return Err(ProviderError::PolicyRejected(
                    "OAuth HTTP request exceeded maximum redirect count".into(),
                ));
            }
            let Some(location_val) = resp.headers().get(LOCATION) else {
                return Err(ProviderError::Transport(
                    "OAuth redirect response missing Location header".into(),
                ));
            };
            let location_str = location_val.to_str().map_err(|_| {
                ProviderError::PolicyRejected("OAuth redirect Location header is not ASCII".into())
            })?;
            let next_url = current_url.join(location_str).map_err(|e| {
                ProviderError::PolicyRejected(format!("invalid redirect Location URL: {e}"))
            })?;
            let _ = validate_oauth_authorize_url(next_url.as_str())?;

            if !same_origin(&next_url, initial_url)
                && (has_auth_header || require_same_origin || current_body.is_some())
            {
                return Err(ProviderError::PolicyRejected(format!(
                    "blocked cross-origin redirect from '{}' to '{}' on authenticated/credentialed OAuth request",
                    initial_url.origin().ascii_serialization(),
                    next_url.origin().ascii_serialization()
                )));
            }

            // RFC 9110: 303 converts POST to GET without body; 307/308 preserve method+body.
            if resp.status() == StatusCode::SEE_OTHER {
                current_method = Method::GET;
                current_body = None;
            }
            current_url = next_url;
        }

        Err(ProviderError::PolicyRejected(
            "OAuth HTTP request exceeded maximum redirect count".into(),
        ))
    }

    /// Discovers RFC 9728 Protected Resource Metadata for `endpoint`, validating
    /// every candidate URL and enforcing parent-resource containment.
    pub async fn discover_protected_resource(
        &self,
        endpoint: &Url,
        www_authenticate_headers: &[String],
    ) -> Result<Option<ProtectedResourceMetadata>, ProviderError> {
        let candidates = protected_resource_metadata_candidates(endpoint, www_authenticate_headers);
        let empty_headers = HeaderMap::new();
        for candidate in candidates {
            let url = validate_oauth_authorize_url(&candidate)?;
            let resp = self
                .send_guarded(Method::GET, &url, &empty_headers, None, false)
                .await?;
            if matches!(
                resp.status(),
                StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
            ) {
                continue;
            }
            if resp.status() != StatusCode::OK {
                return Err(ProviderError::Transport(format!(
                    "RFC 9728 metadata endpoint returned HTTP {}",
                    resp.status().as_u16()
                )));
            }
            let body = read_bounded_response(resp, MAX_OAUTH_RESPONSE_BYTES).await?;
            let parsed = ProtectedResourceMetadata::parse_and_validate(&body, endpoint)?;
            return Ok(Some(parsed));
        }
        Ok(None)
    }

    /// Exchanges an authorization code + S256 PKCE `code_verifier` for tokens
    /// at `token_endpoint`, refusing any cross-origin redirect.
    pub async fn exchange_authorization_code(
        &self,
        token_endpoint: &str,
        client_id: &str,
        code: &str,
        redirect_uri: &str,
        pkce: &PkceChallenge,
        resource: &str,
    ) -> Result<OAuthTokenSet, ProviderError> {
        let url = validate_oauth_authorize_url(token_endpoint)?;
        let form = encode_form_urlencoded(&[
            ("grant_type", "authorization_code"),
            ("client_id", client_id),
            ("code", code),
            ("redirect_uri", redirect_uri),
            ("code_verifier", pkce.code_verifier()),
            ("resource", resource),
        ]);
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-www-form-urlencoded"),
        );
        let resp = self
            .send_guarded(Method::POST, &url, &headers, Some(form.as_bytes()), true)
            .await?;
        if resp.status() != StatusCode::OK {
            return Err(ProviderError::Transport(format!(
                "OAuth token exchange failed with HTTP {}",
                resp.status().as_u16()
            )));
        }
        let bytes = read_bounded_response(resp, MAX_OAUTH_RESPONSE_BYTES).await?;
        let mut tokens: OAuthTokenSet = serde_json::from_slice(&bytes)
            .map_err(|e| ProviderError::Transport(format!("decode OAuth token response: {e}")))?;
        if tokens.access_token.is_empty() {
            return Err(ProviderError::Transport(
                "OAuth token response missing access_token".into(),
            ));
        }
        tokens.issued_at_epoch_secs = now_epoch_secs();
        tokens.resource = Some(resource.to_owned());
        Ok(tokens)
    }

    /// Refreshes an expired access token via `grant_type=refresh_token` with RFC 8707 `resource`,
    /// refusing any cross-origin redirect so the refresh token never leaks.
    pub async fn refresh_access_token(
        &self,
        token_endpoint: &str,
        client_id: &str,
        refresh_token: &str,
        resource: &str,
    ) -> Result<OAuthTokenSet, ProviderError> {
        let url = validate_oauth_authorize_url(token_endpoint)?;
        let form = encode_form_urlencoded(&[
            ("grant_type", "refresh_token"),
            ("client_id", client_id),
            ("refresh_token", refresh_token),
            ("resource", resource),
        ]);
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-www-form-urlencoded"),
        );
        let resp = self
            .send_guarded(Method::POST, &url, &headers, Some(form.as_bytes()), true)
            .await?;
        if resp.status() != StatusCode::OK {
            return Err(ProviderError::Transport(format!(
                "OAuth token refresh failed with HTTP {}",
                resp.status().as_u16()
            )));
        }
        let bytes = read_bounded_response(resp, MAX_OAUTH_RESPONSE_BYTES).await?;
        let mut tokens: OAuthTokenSet = serde_json::from_slice(&bytes)
            .map_err(|e| ProviderError::Transport(format!("decode OAuth refresh response: {e}")))?;
        if tokens.access_token.is_empty() {
            return Err(ProviderError::Transport(
                "OAuth refresh response missing access_token".into(),
            ));
        }
        if tokens.refresh_token.is_none() {
            tokens.refresh_token = Some(refresh_token.to_owned());
        }
        tokens.issued_at_epoch_secs = now_epoch_secs();
        tokens.resource = Some(resource.to_owned());
        Ok(tokens)
    }
}

async fn read_bounded_response(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, ProviderError> {
    let mut out = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| ProviderError::Transport(format!("read OAuth HTTP body: {e}")))?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(ProviderError::PolicyRejected(format!(
                "OAuth response body exceeded {max_bytes}-byte cap"
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn encode_form_urlencoded(pairs: &[(&str, &str)]) -> String {
    let mut serializer = Url::parse("http://localhost").expect("valid base");
    {
        let mut q = serializer.query_pairs_mut();
        for &(k, v) in pairs {
            q.append_pair(k, v);
        }
    }
    serializer.query().unwrap_or_default().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn pkce_s256_matches_rfc7636_appendix_b_test_vector() {
        // RFC 7636 Appendix B exact vector
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        let pkce = PkceChallenge::from_verifier(verifier).expect("valid rfc7636 verifier");
        assert_eq!(pkce.code_challenge_method(), "S256");
        assert_eq!(pkce.code_challenge(), expected);
        assert!(pkce.verify_verifier(verifier));
        assert!(!pkce.verify_verifier("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXl"));

        // Generated verifier meets RFC 7636 length and uniqueness requirements
        let generated = PkceChallenge::generate().expect("generate pkce");
        assert_eq!(generated.code_verifier().len(), 43);
        assert_eq!(generated.code_challenge().len(), 43);
        assert!(generated.verify_verifier(generated.code_verifier()));
    }

    #[test]
    fn rfc9728_www_authenticate_and_protected_resource_metadata_validation() {
        let header = r#"Bearer realm="mcp", resource_metadata="https://api.example.com/.well-known/oauth-protected-resource/v1/mcp", scope="read write""#;
        let challenges = parse_www_authenticate(header);
        assert_eq!(challenges.len(), 1);
        assert_eq!(challenges[0].scheme, "Bearer");
        assert_eq!(
            challenges[0]
                .params
                .get("resource_metadata")
                .map(String::as_str),
            Some("https://api.example.com/.well-known/oauth-protected-resource/v1/mcp")
        );

        let endpoint = Url::parse("https://api.example.com/v1/mcp").unwrap();
        let candidates = protected_resource_metadata_candidates(&endpoint, &[header.to_owned()]);
        assert_eq!(
            candidates,
            vec![
                "https://api.example.com/.well-known/oauth-protected-resource/v1/mcp",
                "https://api.example.com/.well-known/oauth-protected-resource",
            ]
        );

        // Parent resource `https://api.example.com/v1` legitimately contains `/v1/mcp`
        let valid_meta = serde_json::json!({
            "resource": "https://api.example.com/v1",
            "authorization_servers": ["https://auth.example.com"],
            "scopes_supported": ["mcp:read", "mcp:write"]
        });
        let parsed = ProtectedResourceMetadata::parse_and_validate(
            &serde_json::to_vec(&valid_meta).unwrap(),
            &endpoint,
        )
        .expect("valid parent resource");
        assert_eq!(parsed.resource, "https://api.example.com/v1");

        // Segment prefix spoofing `/v1` vs `/v10/mcp` MUST fail
        let sibling_endpoint = Url::parse("https://api.example.com/v10/mcp").unwrap();
        assert!(
            ProtectedResourceMetadata::parse_and_validate(
                &serde_json::to_vec(&valid_meta).unwrap(),
                &sibling_endpoint,
            )
            .is_err()
        );

        // Cross-origin resource MUST fail
        let cross_origin = serde_json::json!({
            "resource": "https://evil.example.com/v1",
            "authorization_servers": ["https://auth.example.com"]
        });
        assert!(
            ProtectedResourceMetadata::parse_and_validate(
                &serde_json::to_vec(&cross_origin).unwrap(),
                &endpoint,
            )
            .is_err()
        );
    }

    #[test]
    fn authorize_url_validator_rejects_non_https_non_loopback_userinfo_and_fragments() {
        assert!(validate_oauth_authorize_url("https://auth.example.com/authorize").is_ok());
        assert!(validate_oauth_authorize_url("http://127.0.0.1:8080/authorize").is_ok());
        assert!(validate_oauth_authorize_url("http://localhost:8080/authorize").is_ok());
        assert!(validate_oauth_authorize_url("http://[::1]:8080/authorize").is_ok());

        for bad in [
            "http://auth.example.com/authorize",
            "https://user:pass@auth.example.com/authorize",
            "https://auth.example.com/authorize#frag",
            "https://auth.example.com/authorize\r\nX-Injected: 1",
            "javascript:alert(1)",
        ] {
            assert!(
                validate_oauth_authorize_url(bad).is_err(),
                "must reject {bad}"
            );
        }
    }

    #[tokio::test]
    async fn loopback_listener_checks_state_constant_time_sets_no_store_and_survives_probes() {
        let listener = OAuthLoopbackListener::bind_ephemeral()
            .await
            .expect("bind 127.0.0.1:0");
        let addr = listener.local_addr();
        assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_ne!(addr.port(), 0);
        assert_eq!(
            listener.redirect_uri(),
            format!("http://127.0.0.1:{}/callback", addr.port())
        );

        let state = OAuthState::generate().expect("state");
        let expected_state = state.as_str().to_owned();
        let wait_task = tokio::spawn(async move {
            listener
                .wait_for_callback(&expected_state, Duration::from_secs(5))
                .await
        });

        // 1. Wrong state probe must get 400 + Cache-Control: no-store and NOT terminate listener
        let wrong_resp = raw_http_get(addr, "/callback?code=evil&state=wrong-state-value").await;
        assert!(wrong_resp.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(wrong_resp.contains("Cache-Control: no-store"));

        // 2. Duplicate state parameter must be rejected with 400 + Cache-Control: no-store
        let dup_resp = raw_http_get(
            addr,
            &format!(
                "/callback?code=abc&state={}&state={}",
                state.as_str(),
                state.as_str()
            ),
        )
        .await;
        assert!(dup_resp.starts_with("HTTP/1.1 400 Bad Request"));
        assert!(dup_resp.contains("Cache-Control: no-store"));

        // 3. Valid state + code succeeds with 200 OK + Cache-Control: no-store
        let ok_resp = raw_http_get(
            addr,
            &format!(
                "/callback?code=auth_code_999&state={}&iss=https%3A%2F%2Fauth.example",
                state.as_str()
            ),
        )
        .await;
        assert!(ok_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(ok_resp.contains("Cache-Control: no-store"));

        let outcome = wait_task.await.unwrap().expect("callback outcome");
        assert_eq!(
            outcome,
            OAuthCallbackOutcome::Authorized(OAuthCallbackResult {
                code: "auth_code_999".into(),
                state: state.as_str().to_owned(),
                iss: Some("https://auth.example".into()),
            })
        );
    }

    #[tokio::test]
    async fn oauth_http_client_blocks_cross_origin_authorization_redirect_and_allows_same_origin() {
        // Spawn target server (origin B) that should NEVER receive the Authorization header
        let target_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let target_hit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let target_hit_clone = target_hit.clone();
        let target_task = tokio::spawn(async move {
            if let Ok((mut s, _)) = target_listener.accept().await {
                target_hit_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf).await;
                let _ = s
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
                    .await;
            }
        });

        // Spawn origin A: `/cross` redirects to origin B; `/same` redirects to `/final` on origin A
        let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();
        let origin_task = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((mut s, _)) = origin_listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let resp = if first.starts_with("GET /cross ") {
                    format!(
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:{}/steal\r\nContent-Length: 0\r\n\r\n",
                        target_addr.port()
                    )
                } else if first.starts_with("GET /same ") {
                    format!(
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:{}/final\r\nContent-Length: 0\r\n\r\n",
                        origin_addr.port()
                    )
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nDONE".to_owned()
                };
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let client = OAuthHttpClient::new(Duration::from_secs(5)).expect("client");
        let mut headers = HeaderMap::new();
        headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer secret-token"),
        );

        // Cross-origin redirect MUST fail closed without ever contacting origin B
        let cross_url =
            Url::parse(&format!("http://127.0.0.1:{}/cross", origin_addr.port())).unwrap();
        let err = client
            .send_guarded(Method::GET, &cross_url, &headers, None, false)
            .await
            .expect_err("cross-origin auth redirect must be blocked");
        assert!(matches!(err, ProviderError::PolicyRejected(_)));
        assert!(
            !target_hit.load(std::sync::atomic::Ordering::SeqCst),
            "origin B must NEVER receive redirected Authorization header"
        );

        // Same-origin redirect MUST succeed
        let same_url =
            Url::parse(&format!("http://127.0.0.1:{}/same", origin_addr.port())).unwrap();
        let resp = client
            .send_guarded(Method::GET, &same_url, &headers, None, true)
            .await
            .expect("same-origin redirect succeeds");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.text().await.unwrap(), "DONE");

        target_task.abort();
        origin_task.abort();
    }

    #[tokio::test]
    async fn oauth_full_rfc9728_discovery_code_exchange_refresh_and_vault_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://127.0.0.1:{}", addr.port());
        let base_bg = base.clone();

        let server_task = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut s, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let raw = String::from_utf8_lossy(&buf[..n]);
                let first = raw.lines().next().unwrap_or("");
                let resp = if first.starts_with("GET /.well-known/oauth-protected-resource/v1/mcp ")
                {
                    let body = serde_json::json!({
                        "resource": format!("{base_bg}/v1"),
                        "authorization_servers": [base_bg.to_string()],
                        "scopes_supported": ["mcp:read"]
                    })
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                } else if first.starts_with("POST /token ") {
                    let is_refresh = raw.contains("grant_type=refresh_token");
                    let body = if is_refresh {
                        serde_json::json!({
                            "access_token": "at_refreshed_".to_owned() + &"x".repeat(3000),
                            "token_type": "Bearer",
                            "expires_in": 3600
                        })
                        .to_string()
                    } else {
                        assert!(raw.contains("code_verifier="));
                        assert!(raw.contains("resource="));
                        serde_json::json!({
                            "access_token": "at_initial_123",
                            "token_type": "Bearer",
                            "refresh_token": "rt_secret_456",
                            "expires_in": 60
                        })
                        .to_string()
                    };
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_owned()
                };
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let client = OAuthHttpClient::new(Duration::from_secs(5)).expect("client");
        let endpoint = Url::parse(&format!("{base}/v1/mcp")).unwrap();
        let meta = client
            .discover_protected_resource(&endpoint, &[])
            .await
            .expect("discover")
            .expect("metadata found");
        assert_eq!(meta.resource, format!("{base}/v1"));

        let pkce = PkceChallenge::generate().expect("pkce");
        let state = OAuthState::generate().expect("state");
        let auth_url = build_authorization_url(
            &format!("{base}/authorize"),
            "skystrike-cli",
            "http://127.0.0.1:41234/callback",
            &meta.resource,
            &["mcp:read".into()],
            &pkce,
            &state,
        )
        .expect("authorize url");
        assert!(auth_url.as_str().contains("code_challenge_method=S256"));
        assert!(auth_url.as_str().contains("resource="));

        let initial = client
            .exchange_authorization_code(
                &format!("{base}/token"),
                "skystrike-cli",
                "code-xyz",
                "http://127.0.0.1:41234/callback",
                &pkce,
                &meta.resource,
            )
            .await
            .expect("exchange");
        assert_eq!(initial.access_token, "at_initial_123");
        assert_eq!(initial.refresh_token.as_deref(), Some("rt_secret_456"));

        let refreshed = client
            .refresh_access_token(
                &format!("{base}/token"),
                "skystrike-cli",
                "rt_secret_456",
                &meta.resource,
            )
            .await
            .expect("refresh");
        assert!(refreshed.access_token.len() > 3000);
        assert_eq!(refreshed.refresh_token.as_deref(), Some("rt_secret_456"));

        // Persist >3000-byte token bundle in VaultStore and read back
        let dir =
            std::env::temp_dir().join(format!("skystrike-oauth-vault-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let vault = VaultStore::open_or_init(
            &dir,
            crate::mcp_broker::vault_lifecycle::InMemorySecretBackend::new(),
        )
        .expect("vault");
        let cred_ref = refreshed
            .save_to_vault(&vault, "demo", endpoint.as_str())
            .expect("save token set");
        let loaded = OAuthTokenSet::load_from_vault(&vault, &cred_ref).expect("load token set");
        assert_eq!(loaded.access_token, refreshed.access_token);
        assert_eq!(loaded.refresh_token, refreshed.refresh_token);

        let _ = std::fs::remove_dir_all(&dir);
        server_task.abort();
    }

    async fn raw_http_get(addr: SocketAddr, path: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        String::from_utf8_lossy(&resp).into_owned()
    }
}
