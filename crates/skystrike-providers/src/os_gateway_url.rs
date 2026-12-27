//! Strict SSRF-safe gateway URL normalizer and system proxy resolver.
//!
//! Pure-Rust port of OpenSky's `app/gateway-url.js` and `app/proxy.js`:
//! - Enforces HTTPS for all public hosts while permitting plaintext HTTP only for
//!   loopback (`localhost`, `127.0.0.1`, `[::1]`) and RFC 1918 / IPv6 ULA & link-local /
//!   `.local` mDNS addresses.
//! - Rejects embedded credentials, queries, fragments, whitespace, backslashes,
//!   malformed schemes, and repeated `/chat/completions` suffixes.
//! - Resolves Azure OpenAI resource roots to `/openai/v1/chat/completions` without
//!   mutating explicit gateway paths.
//! - Parses PAC-style proxy directives (`PROXY`, `HTTPS`, `DIRECT`), bypasses proxies
//!   for unencrypted or loopback URLs, strips path/query before probing the system
//!   resolver, and generates child-process `HTTPS_PROXY`/`NO_PROXY` overrides without
//!   clobbering user-configured proxy environment variables.

use std::collections::BTreeMap;
use std::future::Future;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::{Proxy, Url};
use thiserror::Error;
use tokio::time::timeout;

/// Loopback `NO_PROXY` list matching OpenSky (`localhost,127.0.0.1,[::1],::1`).
///
/// Includes both bracketed and unbracketed IPv6 loopback for compatibility across
/// HTTP clients and child CLI processes.
pub const LOCAL_NO_PROXY: &str = "localhost,127.0.0.1,[::1],::1";

/// Default timeout for system proxy resolution (2 seconds).
pub const DEFAULT_PROXY_RESOLVE_TIMEOUT: Duration = Duration::from_millis(2000);

/// Errors returned when validating gateway base URLs or building proxy configurations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GatewayUrlError {
    #[error(
        "Enter a base URL like https://gateway.example.com/v1 without credentials, a query or a fragment."
    )]
    InvalidBaseUrl,
    #[error(
        "Use an address that starts with https://. Without it, only servers on your own network are allowed."
    )]
    HttpsRequired,
    #[error("Enter the base URL without repeated /chat/completions paths.")]
    RepeatedChatCompletions,
    #[error("Invalid proxy URL: {0}")]
    InvalidProxyUrl(String),
}

impl From<GatewayUrlError> for crate::ProviderError {
    fn from(err: GatewayUrlError) -> Self {
        match err {
            GatewayUrlError::HttpsRequired => Self::PolicyRejected(err.to_string()),
            other => Self::Config(other.to_string()),
        }
    }
}

/// Returns `true` if `host` is one of the canonical loopback hosts
/// (`localhost`, `127.0.0.1`, or `[::1]`).
pub fn is_loopback(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "[::1]")
}

/// Returns `true` if `host` belongs to a private/local network:
/// - RFC 1918 IPv4 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`)
/// - IPv6 Unique Local (`fc00::/7`) or Link-Local (`fe80::/10`), bracketed as `[...]`
/// - Single-label `.local` mDNS hostnames (`^[a-z0-9-]+\.local$`)
pub fn is_private_host(host: &str) -> bool {
    if let Ok(v4) = host.parse::<Ipv4Addr>() {
        let [a, b, _, _] = v4.octets();
        return a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168);
    }

    // fc00::/7 and fe80::/10. Leading zeros are dropped by URL serialization, so a
    // shorter first group like `fd::` parses as `0x00fd` and is treated as public.
    if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if let Ok(v6) = inner.parse::<Ipv6Addr>() {
            let seg0 = v6.segments()[0];
            return (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80;
        }
        return false;
    }

    if let Some(label) = host.strip_suffix(".local") {
        return !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    }

    false
}

/// Validates and normalizes a custom gateway base URL for settings display,
/// credential binding, and outbound requests.
///
/// Enforces:
/// - `http://` or `https://` scheme followed by a non-slash authority
/// - No whitespace, backslashes, `?` queries, `#` fragments, or URL credentials
/// - Plaintext `http://` permitted only for loopback or private/local hosts
/// - Trailing slashes and a single trailing `/chat/completions` segment are stripped
/// - Repeated `/chat/completions/chat/completions` paths are rejected
pub fn normalize_base_url(value: &str) -> Result<String, GatewayUrlError> {
    let input = value.trim();
    if !has_http_scheme_with_authority(input) || contains_forbidden_url_chars(input) {
        return Err(GatewayUrlError::InvalidBaseUrl);
    }

    let url = Url::parse(input).map_err(|_| GatewayUrlError::InvalidBaseUrl)?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(GatewayUrlError::InvalidBaseUrl);
    }

    let Some(host) = url.host_str() else {
        return Err(GatewayUrlError::InvalidBaseUrl);
    };

    if url.scheme() == "http" && !is_loopback(host) && !is_private_host(host) {
        return Err(GatewayUrlError::HttpsRequired);
    }

    // Accept a pasted Chat Completions URL without duplicating the route.
    let trimmed = url.path().trim_end_matches('/');
    let path = if let Some(prefix) = trimmed.strip_suffix("chat/completions") {
        if prefix.ends_with('/') {
            prefix.trim_end_matches('/')
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    if path.ends_with("/chat/completions") {
        return Err(GatewayUrlError::RepeatedChatCompletions);
    }

    let origin = url.origin().ascii_serialization();
    if origin == "null" {
        return Err(GatewayUrlError::InvalidBaseUrl);
    }

    Ok(format!("{origin}{path}"))
}

/// Returns the Chat Completions route path for a normalized gateway `root`.
///
/// Azure OpenAI resource roots (`https://<resource>.openai.azure.com`) map to
/// `/openai/v1/chat/completions`; all other roots (including Azure URLs that
/// already include an explicit path) map to `/chat/completions`.
pub fn chat_completions_path(root: &str) -> &'static str {
    if is_azure_openai_root(root) {
        "/openai/v1/chat/completions"
    } else {
        "/chat/completions"
    }
}

/// Normalizes `base_url` and appends the appropriate Chat Completions path.
pub fn chat_completions_url(base_url: &str) -> Result<String, GatewayUrlError> {
    let root = normalize_base_url(base_url)?;
    Ok(format!("{root}{}", chat_completions_path(&root)))
}

fn has_http_scheme_with_authority(input: &str) -> bool {
    let rest = if input.len() >= 8 && input[..8].eq_ignore_ascii_case("https://") {
        &input[8..]
    } else if input.len() >= 7 && input[..7].eq_ignore_ascii_case("http://") {
        &input[7..]
    } else {
        return false;
    };
    matches!(rest.as_bytes().first(), Some(&b) if b != b'/')
}

fn contains_forbidden_url_chars(input: &str) -> bool {
    input
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '\\' | '?' | '#'))
}

fn is_azure_openai_root(root: &str) -> bool {
    let Some(rest) = root.strip_prefix("https://") else {
        return false;
    };
    let Some(resource) = rest.strip_suffix(".openai.azure.com") else {
        return false;
    };
    !resource.is_empty()
        && resource
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Returns `true` when `url` must bypass proxies and connect directly.
///
/// Only encrypted (`https`, `wss`) non-loopback destinations may traverse a proxy,
/// preventing an untrusted proxy from inspecting plaintext keys or screenshots.
pub fn is_direct_url(url: &Url) -> bool {
    if !matches!(url.scheme(), "https" | "wss") {
        return true;
    }
    url.host_str().map(is_loopback).unwrap_or(true)
}

/// Returns `true` when `address` is unparseable or must bypass proxies.
pub fn is_direct_address(address: &str) -> bool {
    match Url::parse(address) {
        Ok(url) => is_direct_url(&url),
        Err(_) => true,
    }
}

/// Parses a PAC-style system proxy response such as `"PROXY 127.0.0.1:7890; DIRECT"`
/// and returns the first usable HTTP/HTTPS proxy origin, or `None` for direct.
///
/// Honors preference order: encountering `DIRECT` stops evaluation immediately,
/// while unsupported directives (such as `SOCKS5`) or malformed entries are skipped.
pub fn parse_pac_proxy(answer: &str) -> Option<String> {
    for part in answer.split(';') {
        let mut tokens = part.split_whitespace();
        let Some(kind) = tokens.next() else {
            continue;
        };
        if kind.eq_ignore_ascii_case("direct") {
            break;
        }
        let scheme = if kind.eq_ignore_ascii_case("proxy") {
            "http://"
        } else if kind.eq_ignore_ascii_case("https") {
            "https://"
        } else {
            continue;
        };
        let Some(place) = tokens.next() else {
            continue;
        };
        if let Ok(url) = Url::parse(&format!("{scheme}{place}"))
            && url.host_str().is_some()
        {
            let origin = url.origin().ascii_serialization();
            if origin != "null" {
                return Some(origin);
            }
        }
    }
    None
}

/// Computes child-process proxy environment variables (`HTTPS_PROXY`, `NO_PROXY`).
///
/// Returns an empty map if `proxy_url` is `None`/empty or if `existing_env` already
/// defines `http_proxy`, `https_proxy`, or `all_proxy` (case-insensitively).
pub fn proxy_env_vars<K, V, I>(
    existing_env: I,
    proxy_url: Option<&str>,
) -> BTreeMap<&'static str, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
{
    let Some(to) = proxy_url.filter(|s| !s.is_empty()) else {
        return BTreeMap::new();
    };

    let user_configured = existing_env.into_iter().any(|(name, _)| {
        let name = name.as_ref();
        name.eq_ignore_ascii_case("http_proxy")
            || name.eq_ignore_ascii_case("https_proxy")
            || name.eq_ignore_ascii_case("all_proxy")
    });
    if user_configured {
        return BTreeMap::new();
    }

    BTreeMap::from([
        ("HTTPS_PROXY", to.to_owned()),
        ("NO_PROXY", LOCAL_NO_PROXY.to_owned()),
    ])
}

/// Known upstream services that do not always route through a standard fetch pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProxyService {
    ChatGpt,
    Api,
    Gemini,
    RouterLive,
}

impl ProxyService {
    /// Returns the probe origin URL for this service.
    pub const fn probe_url(self) -> &'static str {
        match self {
            Self::ChatGpt => "https://chatgpt.com/",
            Self::Api => "https://api.openai.com/",
            Self::Gemini => "https://generativelanguage.googleapis.com/",
            Self::RouterLive => "https://openrouter.ai/",
        }
    }

    /// Looks up a service by OpenSky's canonical key (`chatgpt`, `api`, `gemini`, `routerlive`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "chatgpt" => Some(Self::ChatGpt),
            "api" => Some(Self::Api),
            "gemini" => Some(Self::Gemini),
            "routerlive" => Some(Self::RouterLive),
            _ => None,
        }
    }
}

/// Outcome of probing the system proxy resolver for a target URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyResolution {
    /// Keep the current proxy configuration unchanged (invalid URL, direct/loopback
    /// or unencrypted URL, resolver failure, or resolver timeout).
    Unchanged,
    /// Connect directly without a proxy.
    Direct,
    /// Connect through the specified HTTP/HTTPS proxy origin.
    Proxy(String),
}

/// Settings handed to a [`ProxyApplier`] when the active proxy changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxySettings {
    pub https_proxy: String,
    pub no_proxy: String,
}

/// Boxed future returned by [`ProxyResolver::resolve`].
pub type ProxyFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;

/// Cleanup hook returned by a [`ProxyApplier`] and invoked before switching or clearing a proxy.
pub type UndoHook = Box<dyn FnOnce() + Send>;

/// Side-effect callback invoked whenever [`SystemProxy`] switches to a new active proxy.
pub type ProxyApplier = Box<dyn Fn(&ProxySettings) -> Option<UndoHook> + Send + Sync>;

/// Asynchronous system proxy resolver (e.g. WinHTTP / OS PAC script bridge).
pub trait ProxyResolver: Send + Sync {
    /// Resolves the PAC-style proxy directive for `origin_url` (always `<origin>/`).
    fn resolve<'a>(&'a self, origin_url: &'a str) -> ProxyFuture<'a>;
}

impl<F> ProxyResolver for F
where
    F: Fn(&str) -> ProxyFuture<'_> + Send + Sync,
{
    fn resolve<'a>(&'a self, origin_url: &'a str) -> ProxyFuture<'a> {
        (self)(origin_url)
    }
}

struct ProxyState {
    current: Option<String>,
    undo: Option<UndoHook>,
}

/// Tracks and applies dynamic system proxy resolution for encrypted remote endpoints.
pub struct SystemProxy<R> {
    resolver: R,
    applier: Option<ProxyApplier>,
    timeout: Duration,
    state: Arc<Mutex<ProxyState>>,
}

impl<R: ProxyResolver> SystemProxy<R> {
    /// Creates a new [`SystemProxy`] with [`DEFAULT_PROXY_RESOLVE_TIMEOUT`] and no applier hook.
    pub fn new(resolver: R) -> Self {
        Self {
            resolver,
            applier: None,
            timeout: DEFAULT_PROXY_RESOLVE_TIMEOUT,
            state: Arc::new(Mutex::new(ProxyState {
                current: None,
                undo: None,
            })),
        }
    }

    /// Configures a custom timeout for system proxy resolution.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Configures a callback invoked whenever the active proxy transitions to a new origin.
    pub fn with_applier<F>(mut self, applier: F) -> Self
    where
        F: Fn(&ProxySettings) -> Option<UndoHook> + Send + Sync + 'static,
    {
        self.applier = Some(Box::new(applier));
        self
    }

    /// Returns the currently active proxy origin, if any.
    pub fn current(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .current
            .clone()
    }

    /// Probes the resolver for `address` without mutating internal state.
    ///
    /// Only the sanitized `<origin>/` is passed to the resolver, never paths or queries.
    /// Unencrypted, loopback, or invalid URLs return [`ProxyResolution::Unchanged`]
    /// without invoking the resolver.
    pub async fn find(&self, address: &str) -> ProxyResolution {
        let Ok(url) = Url::parse(address) else {
            return ProxyResolution::Unchanged;
        };
        if is_direct_url(&url) {
            return ProxyResolution::Unchanged;
        }
        let origin = url.origin().ascii_serialization();
        if origin == "null" {
            return ProxyResolution::Unchanged;
        }
        let probe = format!("{origin}/");
        match timeout(self.timeout, self.resolver.resolve(&probe)).await {
            Ok(Ok(answer)) => match parse_pac_proxy(&answer) {
                Some(proxy) => ProxyResolution::Proxy(proxy),
                None => ProxyResolution::Direct,
            },
            Ok(Err(_)) | Err(_) => ProxyResolution::Unchanged,
        }
    }

    /// Applies a [`ProxyResolution`] transition and returns the resulting active proxy.
    pub fn apply_resolution(&self, resolution: ProxyResolution) -> Option<String> {
        let next = match resolution {
            ProxyResolution::Unchanged => return self.current(),
            ProxyResolution::Direct => None,
            ProxyResolution::Proxy(origin) => Some(origin),
        };

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.current == next {
            return state.current.clone();
        }
        if let Some(undo) = state.undo.take() {
            undo();
        }
        if let Some(ref proxy_origin) = next
            && let Some(ref applier) = self.applier
        {
            let settings = ProxySettings {
                https_proxy: proxy_origin.clone(),
                no_proxy: LOCAL_NO_PROXY.to_owned(),
            };
            state.undo = applier(&settings);
        }
        state.current = next;
        state.current.clone()
    }

    /// Resolves and applies the system proxy for `address`, returning the active proxy.
    pub async fn follow(&self, address: &str) -> Option<String> {
        let resolution = self.find(address).await;
        self.apply_resolution(resolution)
    }

    /// Resolves and applies the system proxy for a known [`ProxyService`].
    pub async fn follow_service(&self, service: ProxyService) -> Option<String> {
        self.follow(service.probe_url()).await
    }

    /// Returns the active proxy origin if a WebSocket or TLS connection to `url`
    /// should use the proxy (encrypted non-loopback destination).
    pub fn socket_proxy_for(&self, url: &str) -> Option<String> {
        if is_direct_address(url) {
            return None;
        }
        self.current()
    }

    /// Computes child-process proxy environment variables using the current proxy.
    pub fn env_vars<K, V, I>(&self, existing_env: I) -> BTreeMap<&'static str, String>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
    {
        let current = self.current();
        proxy_env_vars(existing_env, current.as_deref())
    }

    /// Builds a [`reqwest::Proxy`] for `address` using the currently active proxy,
    /// or `Ok(None)` if `address` is direct/unencrypted/loopback or no proxy is active.
    pub fn reqwest_proxy_for(&self, address: &str) -> Result<Option<Proxy>, GatewayUrlError> {
        let Some(proxy_origin) = self.socket_proxy_for(address) else {
            return Ok(None);
        };
        let proxy = Proxy::https(&proxy_origin)
            .map_err(|e| GatewayUrlError::InvalidProxyUrl(e.to_string()))?;
        Ok(Some(proxy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const ROOT: &str = "https://gateway.example.com/team/v1";

    #[test]
    fn loopback_and_private_host_classification() {
        for host in ["localhost", "127.0.0.1", "[::1]"] {
            assert!(is_loopback(host), "expected loopback: {host}");
        }
        for host in [
            "localhost.example.com",
            "127.0.0.1.example.org",
            "127.0.0.2",
            "[::]",
            "10.0.0.1",
            "192.168.1.1",
            "studio.local",
        ] {
            assert!(!is_loopback(host), "unexpected loopback: {host}");
        }

        for host in [
            "10.0.0.1",
            "10.255.255.254",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.0.1",
            "192.168.1.20",
            "[fc00::1]",
            "[fd12:3456:789a::1]",
            "[fe80::1]",
            "[febf::cafe]",
            "studio.local",
            "mac-mini-01.local",
        ] {
            assert!(is_private_host(host), "expected private: {host}");
        }

        for host in [
            "172.15.255.255",
            "172.32.0.1",
            "192.169.0.1",
            "203.0.113.9",
            "[fd::1]",
            "[fbff::1]",
            "[fec0::1]",
            "[::]",
            "[::1]",
            "a.b.local",
            ".local",
            "example.com",
        ] {
            assert!(!is_private_host(host), "unexpected private: {host}");
        }
    }

    #[test]
    fn normalize_base_url_accepts_https_loopback_and_private_http() {
        for base in [
            ROOT,
            "http://127.0.0.1:8000",
            "http://[::1]:8080/v1",
            "http://localhost:3000/api",
            "http://10.0.0.5:8080/v1",
            "http://172.20.1.2:9000",
            "http://192.168.1.20:1234/v1",
            "http://[fd12::1]:8000",
            "http://[fe80::1]:8000",
            "http://studio.local:1234/v1",
        ] {
            assert_eq!(normalize_base_url(&format!("  {base}///  ")).unwrap(), base);
            assert_eq!(
                normalize_base_url(&format!("{base}/chat/completions/")).unwrap(),
                base
            );
        }

        // Canonicalizes host casing and strips default HTTPS port.
        assert_eq!(
            normalize_base_url("https://GATEWAY.example.com:443/team/v1/").unwrap(),
            ROOT
        );
    }

    #[test]
    fn normalize_base_url_rejects_ssrf_credentials_queries_and_malformed_inputs() {
        for bad in [
            "",
            "   ",
            "example.com",
            "file:///tmp/a",
            "https:gateway.example.com",
            "https:///gateway.example.com",
            "https://user:pass@gateway.example.com",
            "https://user@gateway.example.com",
            &format!("{ROOT}?key=example"),
            &format!("{ROOT}#token"),
            "https://gateway.example.com\\team\\v1",
            "https://gateway.example.com/team v1",
        ] {
            assert_eq!(
                normalize_base_url(bad),
                Err(GatewayUrlError::InvalidBaseUrl),
                "expected InvalidBaseUrl for {bad:?}"
            );
        }

        assert_eq!(
            normalize_base_url(&format!("{ROOT}/chat/completions/chat/completions")),
            Err(GatewayUrlError::RepeatedChatCompletions)
        );

        for public_http in [
            "http://localhost.example.com",
            "http://127.0.0.1.example.org",
            "http://203.0.113.9:8000",
            "http://[::]",
            "http://[fd::1]:8000",
            "http://gateway.example.com/team/v1",
        ] {
            assert_eq!(
                normalize_base_url(public_http),
                Err(GatewayUrlError::HttpsRequired),
                "expected HttpsRequired for {public_http:?}"
            );
        }
    }

    #[test]
    fn azure_openai_resource_roots_use_v1_without_mutating_explicit_paths() {
        let azure = "https://example.openai.azure.com";
        for (input, expected_endpoint) in [
            (
                format!("{azure}/"),
                format!("{azure}/openai/v1/chat/completions"),
            ),
            (
                format!("{azure}/openai/v1/chat/completions"),
                format!("{azure}/openai/v1/chat/completions"),
            ),
            (
                format!("{azure}/team/v1"),
                format!("{azure}/team/v1/chat/completions"),
            ),
            (
                format!("{azure}.example.org"),
                format!("{azure}.example.org/chat/completions"),
            ),
            (
                "https://gateway.example.com".to_owned(),
                "https://gateway.example.com/chat/completions".to_owned(),
            ),
        ] {
            assert_eq!(chat_completions_url(&input).unwrap(), expected_endpoint);
        }
    }

    #[test]
    fn parse_pac_proxy_respects_preference_order_and_skips_unsupported_directives() {
        for (answer, expected) in [
            ("DIRECT", None),
            ("", None),
            ("PROXY 127.0.0.1:7890", Some("http://127.0.0.1:7890")),
            (
                "PROXY proxy.example:8080; DIRECT",
                Some("http://proxy.example:8080"),
            ),
            (
                "HTTPS proxy.example:8443",
                Some("https://proxy.example:8443"),
            ),
            ("DIRECT; PROXY proxy.example:8080", None),
            (
                "SOCKS5 127.0.0.1:1080; PROXY 127.0.0.1:7890",
                Some("http://127.0.0.1:7890"),
            ),
            ("SOCKS5 127.0.0.1:1080", None),
            ("PROXY", None),
            ("PROXY [", None),
            ("proxy far:80", Some("http://far")),
        ] {
            assert_eq!(parse_pac_proxy(answer).as_deref(), expected, "{answer:?}");
        }
    }

    #[test]
    fn proxy_env_vars_respects_user_overrides() {
        let to = "http://127.0.0.1:7890";
        let vars = proxy_env_vars([("PATH", "/bin")], Some(to));
        assert_eq!(vars.get("HTTPS_PROXY").map(String::as_str), Some(to));
        assert_eq!(
            vars.get("NO_PROXY").map(String::as_str),
            Some(LOCAL_NO_PROXY)
        );

        assert!(proxy_env_vars([("PATH", "/bin")], None).is_empty());
        assert!(proxy_env_vars([("PATH", "/bin")], Some("")).is_empty());

        for name in ["https_proxy", "HTTPS_PROXY", "Http_Proxy", "ALL_PROXY"] {
            assert!(
                proxy_env_vars([(name, "http://other")], Some(to)).is_empty(),
                "expected empty map when {name} is set"
            );
        }
    }

    struct TestResolver<F>(F);

    impl<F, Fut> ProxyResolver for TestResolver<F>
    where
        F: Fn(String) -> Fut + Send + Sync,
        Fut: Future<Output = Result<String, String>> + Send + 'static,
    {
        fn resolve<'a>(&'a self, origin_url: &'a str) -> ProxyFuture<'a> {
            Box::pin((self.0)(origin_url.to_owned()))
        }
    }

    #[tokio::test]
    async fn system_proxy_follows_changes_and_only_probes_origin() {
        let answer = Arc::new(Mutex::new("DIRECT".to_owned()));
        let asked = Arc::new(Mutex::new(Vec::<String>::new()));
        let used = Arc::new(Mutex::new(Vec::<String>::new()));

        let answer_clone = Arc::clone(&answer);
        let asked_clone = Arc::clone(&asked);
        let used_clone = Arc::clone(&used);

        let proxy = SystemProxy::new(TestResolver(move |url: String| {
            let answer_clone = Arc::clone(&answer_clone);
            let asked_clone = Arc::clone(&asked_clone);
            async move {
                asked_clone.lock().unwrap().push(url);
                Ok(answer_clone.lock().unwrap().clone())
            }
        }))
        .with_applier(move |settings| {
            used_clone
                .lock()
                .unwrap()
                .push(settings.https_proxy.clone());
            let undo_log = Arc::clone(&used_clone);
            Some(Box::new(move || {
                undo_log.lock().unwrap().push("undo".to_owned());
            }))
        });

        let address = "https://models.example/private/file?key=secret";
        proxy.follow(address).await;
        assert!(used.lock().unwrap().is_empty());

        *answer.lock().unwrap() = "PROXY 127.0.0.1:7890".to_owned();
        proxy.follow(address).await;
        proxy.follow(address).await;

        *answer.lock().unwrap() = "PROXY 127.0.0.1:7891".to_owned();
        proxy.follow(address).await;

        *answer.lock().unwrap() = "DIRECT".to_owned();
        proxy.follow(address).await;

        assert_eq!(
            *used.lock().unwrap(),
            vec![
                "http://127.0.0.1:7890",
                "undo",
                "http://127.0.0.1:7891",
                "undo"
            ]
        );
        assert_eq!(proxy.current(), None);
        assert!(
            asked
                .lock()
                .unwrap()
                .iter()
                .all(|url| url == "https://models.example/")
        );
    }

    #[tokio::test]
    async fn system_proxy_never_probes_local_or_unencrypted_addresses() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);

        let proxy = SystemProxy::new(TestResolver(move |_url: String| {
            calls_clone.fetch_add(1, Ordering::SeqCst);
            async { Ok("PROXY 127.0.0.1:7890".to_owned()) }
        }));

        for address in [
            "http://127.0.0.1:11434/api/tags",
            "http://localhost:8080/",
            "http://[::1]:8080/",
            "https://localhost:8443/",
            "http://192.168.1.20:1234/v1/models",
            "http://studio.local:1234/v1/models",
            "no address",
        ] {
            proxy.follow(address).await;
        }

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(proxy.current(), None);
    }

    #[tokio::test]
    async fn system_proxy_keeps_previous_setting_on_timeout_or_error() {
        let mode = Arc::new(AtomicUsize::new(0));
        let mode_clone = Arc::clone(&mode);

        let proxy = SystemProxy::new(TestResolver(move |_url: String| {
            let current_mode = mode_clone.load(Ordering::SeqCst);
            async move {
                match current_mode {
                    0 => Ok("PROXY 127.0.0.1:7890".to_owned()),
                    1 => {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        Ok("DIRECT".to_owned())
                    }
                    _ => Err("No answer".to_owned()),
                }
            }
        }))
        .with_timeout(Duration::from_millis(20));

        proxy.follow("https://a.example/").await;
        assert_eq!(proxy.current().as_deref(), Some("http://127.0.0.1:7890"));

        mode.store(1, Ordering::SeqCst);
        proxy.follow("https://a.example/").await;
        assert_eq!(proxy.current().as_deref(), Some("http://127.0.0.1:7890"));

        mode.store(2, Ordering::SeqCst);
        proxy.follow("https://a.example/").await;
        assert_eq!(proxy.current().as_deref(), Some("http://127.0.0.1:7890"));
    }

    #[tokio::test]
    async fn socket_proxy_and_reqwest_proxy_only_apply_to_encrypted_remote_urls() {
        let proxy = SystemProxy::new(TestResolver(|_url: String| async {
            Ok("PROXY 127.0.0.1:7890".to_owned())
        }));
        proxy.follow_service(ProxyService::Gemini).await;

        assert_eq!(
            proxy
                .socket_proxy_for("wss://live.invalid/session")
                .as_deref(),
            Some("http://127.0.0.1:7890")
        );
        assert_eq!(proxy.socket_proxy_for("ws://live.invalid/session"), None);
        assert_eq!(proxy.socket_proxy_for("wss://localhost:8443/session"), None);
        assert_eq!(proxy.socket_proxy_for("http://127.0.0.1:8000/v1"), None);
        assert!(
            proxy
                .reqwest_proxy_for("https://api.openai.com/v1/chat/completions")
                .unwrap()
                .is_some()
        );
        assert!(
            proxy
                .reqwest_proxy_for("http://192.168.1.20:1234/v1/models")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn service_lookup_and_probe_urls_match_opensky() {
        assert_eq!(
            ProxyService::from_name("chatgpt"),
            Some(ProxyService::ChatGpt)
        );
        assert_eq!(ProxyService::from_name("api"), Some(ProxyService::Api));
        assert_eq!(
            ProxyService::from_name("gemini"),
            Some(ProxyService::Gemini)
        );
        assert_eq!(
            ProxyService::from_name("routerlive"),
            Some(ProxyService::RouterLive)
        );
        assert_eq!(ProxyService::from_name("unknown"), None);
        assert_eq!(ProxyService::ChatGpt.probe_url(), "https://chatgpt.com/");
        assert_eq!(ProxyService::Api.probe_url(), "https://api.openai.com/");
        assert_eq!(
            ProxyService::Gemini.probe_url(),
            "https://generativelanguage.googleapis.com/"
        );
        assert_eq!(
            ProxyService::RouterLive.probe_url(),
            "https://openrouter.ai/"
        );
    }
}
