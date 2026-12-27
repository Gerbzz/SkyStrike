//! Dynamic system proxy resolution, guarded `fetch` routing, child-process
//! proxy environment overrides, and HTTP `CONNECT` WebSocket tunneling.
//!
//! Pure-Rust Wave 2 port of OpenSky's `app/proxy.js`. Reuses and re-exports
//! the shared PAC parser, loopback/direct-bypass policy, service catalog, and
//! [`SystemProxy`] state machine from [`crate::os_gateway_url`], and adds the
//! remaining runtime pieces from `proxy.js`:
//! - Process-wide `OnceLock` singleton (`follow_system_proxy`, `follow_proxy`,
//!   `current_proxy`, `proxy_variables_current`) via [`GlobalProxy`].
//! - Dynamic per-request routing helper ([`fetch_with`]) that applies the
//!   resolved proxy synchronously immediately before invoking the request,
//!   without awaiting in between.
//! - [`ProxiedSocket`] for WebSocket connections over an HTTP `CONNECT` proxy
//!   tunnel when connecting to encrypted (`wss://`) non-loopback endpoints.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reqwest::{Proxy, Url};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::handshake::client::Response;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, client_async_tls_with_config, connect_async_with_config,
};

pub use crate::os_gateway_url::{
    DEFAULT_PROXY_RESOLVE_TIMEOUT, GatewayUrlError, LOCAL_NO_PROXY, ProxyApplier, ProxyFuture,
    ProxyResolution, ProxyResolver, ProxyService, ProxySettings, SystemProxy, UndoHook,
    is_direct_address, is_direct_url, parse_pac_proxy, proxy_env_vars,
};

/// Default timeout for establishing the TCP connection and HTTP `CONNECT` tunnel.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum byte length allowed for an HTTP `CONNECT` proxy response header block.
pub const MAX_CONNECT_RESPONSE_BYTES: usize = 16 * 1024;

/// Errors returned when constructing or connecting a [`ProxiedSocket`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProxyError {
    #[error("invalid target URL: {0}")]
    InvalidUrl(String),
    #[error("invalid proxy URL: {0}")]
    InvalidProxyUrl(String),
    #[error("unsupported proxy scheme: {0}")]
    UnsupportedProxyScheme(String),
    #[error("timed out connecting through proxy")]
    ConnectTimeout,
    #[error("proxy connection failed: {0}")]
    ConnectIo(String),
    #[error("proxy rejected CONNECT tunnel with HTTP {status}: {reason}")]
    TunnelRejected { status: u16, reason: String },
    #[error("malformed proxy CONNECT response: {0}")]
    TunnelMalformed(String),
    #[error("target URL does not match socket destination: {0}")]
    TargetMismatch(String),
    #[error("websocket connection error: {0}")]
    WebSocket(String),
}

impl From<ProxyError> for crate::ProviderError {
    fn from(err: ProxyError) -> Self {
        match err {
            ProxyError::InvalidUrl(_)
            | ProxyError::InvalidProxyUrl(_)
            | ProxyError::UnsupportedProxyScheme(_)
            | ProxyError::TargetMismatch(_) => Self::Config(err.to_string()),
            ProxyError::ConnectTimeout
            | ProxyError::ConnectIo(_)
            | ProxyError::TunnelRejected { .. }
            | ProxyError::TunnelMalformed(_)
            | ProxyError::WebSocket(_) => Self::Transport(err.to_string()),
        }
    }
}

/// Parses an optional PAC-style system proxy response such as
/// `"PROXY 127.0.0.1:7890; DIRECT"`.
///
/// Mirrors OpenSky's `proxyIn(answer)`: `None` (JavaScript `undefined`/`null`)
/// returns `None`, and otherwise delegates to [`parse_pac_proxy`].
pub fn proxy_in(answer: Option<&str>) -> Option<String> {
    parse_pac_proxy(answer?)
}

/// Looks up the probe origin URL for a known OpenSky service key
/// (`"chatgpt"`, `"api"`, `"gemini"`, `"routerlive"`).
pub fn service_address(service: &str) -> Option<&'static str> {
    ProxyService::from_name(service).map(ProxyService::probe_url)
}

/// Computes child-process proxy environment variables (`HTTPS_PROXY`, `NO_PROXY`)
/// using an explicit proxy origin `to`.
///
/// Returns an empty map if `to` is `None`/empty or if `env` already defines
/// `http_proxy`, `https_proxy`, or `all_proxy` (case-insensitively).
pub fn proxy_variables<K, V, I>(env: I, to: Option<&str>) -> BTreeMap<&'static str, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
{
    proxy_env_vars(env, to)
}

/// Resolves the system proxy for `address`, applies it synchronously, and
/// immediately starts `request` with no `await` in between.
///
/// Mirrors OpenSky's `systemProxy.fetch(request)` wrapper. The second argument
/// passed to `request` is the effective proxy origin for `address` — always
/// `None` for unencrypted, loopback, or invalid URLs so plaintext traffic never
/// traverses a proxy.
pub async fn fetch_with<R, F, Fut, Out>(proxy: &SystemProxy<R>, address: &str, request: F) -> Out
where
    R: ProxyResolver,
    F: FnOnce(&str, Option<String>) -> Fut,
    Fut: Future<Output = Out>,
{
    let next = proxy.find(address).await;
    // Nothing may await between applying the resolved proxy and starting the request.
    let active = proxy.apply_resolution(next);
    let effective = if is_direct_address(address) {
        None
    } else {
        active
    };
    request(address, effective).await
}

/// Resolves and applies the system proxy for `address`, returning a
/// [`reqwest::Proxy`] when `address` is an encrypted non-loopback endpoint.
pub async fn reqwest_proxy_for_address<R: ProxyResolver>(
    proxy: &SystemProxy<R>,
    address: &str,
) -> Result<Option<Proxy>, GatewayUrlError> {
    let next = proxy.find(address).await;
    proxy.apply_resolution(next);
    proxy.reqwest_proxy_for(address)
}

/// Type-erased [`ProxyResolver`] wrapper for [`GlobalProxy`].
pub struct BoxedProxyResolver(Box<dyn ProxyResolver>);

impl ProxyResolver for BoxedProxyResolver {
    fn resolve<'a>(&'a self, origin_url: &'a str) -> ProxyFuture<'a> {
        self.0.resolve(origin_url)
    }
}

/// Once-initialized global proxy controller matching OpenSky's module-level
/// `proxy` singleton (`followSystemProxy` / `followProxy`).
pub struct GlobalProxy {
    inner: OnceLock<Arc<SystemProxy<BoxedProxyResolver>>>,
}

impl GlobalProxy {
    /// Creates an empty, uninstalled [`GlobalProxy`].
    pub const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    /// Installs the resolver once with [`DEFAULT_PROXY_RESOLVE_TIMEOUT`].
    ///
    /// Returns `true` if installed by this call, or `false` if already installed.
    pub fn install<R: ProxyResolver + 'static>(&self, resolver: R) -> bool {
        self.install_with_timeout(resolver, DEFAULT_PROXY_RESOLVE_TIMEOUT)
    }

    /// Installs the resolver once with a custom resolution timeout.
    ///
    /// Returns `true` if installed by this call, or `false` if already installed.
    pub fn install_with_timeout<R: ProxyResolver + 'static>(
        &self,
        resolver: R,
        resolve_timeout: Duration,
    ) -> bool {
        if self.inner.get().is_some() {
            return false;
        }
        let proxy = Arc::new(
            SystemProxy::new(BoxedProxyResolver(Box::new(resolver))).with_timeout(resolve_timeout),
        );
        self.inner.set(proxy).is_ok()
    }

    /// Installs a pre-configured [`SystemProxy`] once.
    ///
    /// Returns `true` if installed by this call, or `false` if already installed.
    pub fn install_system_proxy(&self, proxy: SystemProxy<BoxedProxyResolver>) -> bool {
        if self.inner.get().is_some() {
            return false;
        }
        self.inner.set(Arc::new(proxy)).is_ok()
    }

    /// Returns a reference to the installed [`SystemProxy`], if any.
    pub fn get(&self) -> Option<&Arc<SystemProxy<BoxedProxyResolver>>> {
        self.inner.get()
    }

    /// Returns the currently active proxy origin, if installed and set.
    pub fn current(&self) -> Option<String> {
        self.inner.get().and_then(|proxy| proxy.current())
    }

    /// Resolves and applies the proxy for a known OpenSky service key
    /// (`"chatgpt"`, `"api"`, `"gemini"`, `"routerlive"`).
    pub async fn follow_proxy(&self, service: &str) -> Option<String> {
        let svc = ProxyService::from_name(service)?;
        self.follow_service(svc).await
    }

    /// Resolves and applies the proxy for a typed [`ProxyService`].
    pub async fn follow_service(&self, service: ProxyService) -> Option<String> {
        let proxy = self.inner.get()?;
        proxy.follow_service(service).await
    }

    /// Computes child-process proxy environment variables using the current proxy.
    pub fn proxy_variables<K, V, I>(&self, env: I) -> BTreeMap<&'static str, String>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
    {
        let current = self.current();
        proxy_env_vars(env, current.as_deref())
    }
}

impl Default for GlobalProxy {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_PROXY: GlobalProxy = GlobalProxy::new();

/// Installs the process-wide system proxy resolver once (matching OpenSky's
/// `followSystemProxy(session)`).
///
/// Subsequent calls are no-ops and return `false`.
pub fn follow_system_proxy<R: ProxyResolver + 'static>(resolver: R) -> bool {
    GLOBAL_PROXY.install(resolver)
}

/// Installs the process-wide system proxy resolver once with a custom timeout.
///
/// Subsequent calls are no-ops and return `false`.
pub fn follow_system_proxy_with_timeout<R: ProxyResolver + 'static>(
    resolver: R,
    resolve_timeout: Duration,
) -> bool {
    GLOBAL_PROXY.install_with_timeout(resolver, resolve_timeout)
}

/// Returns the installed process-wide [`SystemProxy`], if initialized.
pub fn global_proxy() -> Option<&'static Arc<SystemProxy<BoxedProxyResolver>>> {
    GLOBAL_PROXY.get()
}

/// Returns the currently active process-wide proxy origin, if any.
pub fn current_proxy() -> Option<String> {
    GLOBAL_PROXY.current()
}

/// Resolves and applies the process-wide proxy for a known service key
/// (`"chatgpt"`, `"api"`, `"gemini"`, `"routerlive"`).
///
/// Returns `None` for unknown service names or when no global proxy is installed.
pub async fn follow_proxy(service: &str) -> Option<String> {
    GLOBAL_PROXY.follow_proxy(service).await
}

/// Resolves and applies the process-wide proxy for a typed [`ProxyService`].
pub async fn follow_service_proxy(service: ProxyService) -> Option<String> {
    GLOBAL_PROXY.follow_service(service).await
}

/// Computes child-process proxy environment variables using the process-wide
/// active proxy (matching OpenSky's `proxyVariables(env)` default parameter).
pub fn proxy_variables_current<K, V, I>(env: I) -> BTreeMap<&'static str, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
{
    GLOBAL_PROXY.proxy_variables(env)
}

/// WebSocket connector that routes encrypted non-loopback connections through
/// an active HTTP proxy via `CONNECT` tunneling, matching OpenSky's
/// `ProxiedSocket`.
///
/// Plaintext (`ws://`, `http://`) and loopback (`localhost`, `127.0.0.1`,
/// `[::1]`) targets always connect directly even when a proxy is configured.
#[derive(Debug, Clone)]
pub struct ProxiedSocket {
    target_url: Url,
    proxy_origin: Option<String>,
    connect_timeout: Duration,
    ws_config: Option<WebSocketConfig>,
}

impl ProxiedSocket {
    /// Creates a [`ProxiedSocket`] using the currently active global proxy.
    pub fn new(url: &str) -> Result<Self, ProxyError> {
        let current = current_proxy();
        Self::with_proxy(url, current.as_deref())
    }

    /// Creates a [`ProxiedSocket`] using the active proxy from `system_proxy`.
    pub fn from_system_proxy<R: ProxyResolver>(
        url: &str,
        system_proxy: &SystemProxy<R>,
    ) -> Result<Self, ProxyError> {
        let proxy = system_proxy.socket_proxy_for(url);
        Self::with_proxy(url, proxy.as_deref())
    }

    /// Creates a [`ProxiedSocket`] with an explicit optional proxy origin.
    ///
    /// If `url` is unencrypted or targets loopback, `proxy` is ignored so the
    /// connection always bypasses the proxy.
    pub fn with_proxy(url: &str, proxy: Option<&str>) -> Result<Self, ProxyError> {
        let target_url = Url::parse(url).map_err(|e| ProxyError::InvalidUrl(e.to_string()))?;
        let proxy_origin = if is_direct_url(&target_url) {
            None
        } else {
            proxy.filter(|s| !s.is_empty()).map(ToOwned::to_owned)
        };
        Ok(Self {
            target_url,
            proxy_origin,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            ws_config: None,
        })
    }

    /// Sets the timeout for the TCP connection and HTTP `CONNECT` handshake.
    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self
    }

    /// Sets a custom [`WebSocketConfig`] for the WebSocket handshake/session.
    pub fn with_ws_config(mut self, ws_config: WebSocketConfig) -> Self {
        self.ws_config = Some(ws_config);
        self
    }

    /// Returns the parsed destination URL.
    pub fn target_url(&self) -> &Url {
        &self.target_url
    }

    /// Returns the proxy origin that will be used, or `None` for direct connections.
    pub fn proxy_origin(&self) -> Option<&str> {
        self.proxy_origin.as_deref()
    }

    /// Returns `true` when this socket will traverse a proxy tunnel.
    pub fn uses_proxy(&self) -> bool {
        self.proxy_origin.is_some()
    }

    /// Opens the WebSocket connection to the target URL.
    pub async fn connect(
        self,
    ) -> Result<(WebSocketStream<MaybeTlsStream<TcpStream>>, Response), ProxyError> {
        let target = self.target_url.as_str().to_owned();
        self.connect_request(target).await
    }

    /// Opens the WebSocket connection using a customized client request
    /// (for example with authorization headers).
    ///
    /// When proxying, the request's scheme, host, and port must match the
    /// socket's target URL so the `CONNECT` tunnel always matches the host
    /// sent inside the TLS/WebSocket handshake.
    pub async fn connect_request<R>(
        self,
        request: R,
    ) -> Result<(WebSocketStream<MaybeTlsStream<TcpStream>>, Response), ProxyError>
    where
        R: IntoClientRequest + Unpin,
    {
        let request = request
            .into_client_request()
            .map_err(|e| ProxyError::WebSocket(e.to_string()))?;

        let Some(ref proxy_origin) = self.proxy_origin else {
            return connect_async_with_config(request, self.ws_config, false)
                .await
                .map_err(|e| ProxyError::WebSocket(e.to_string()));
        };

        let request_url = Url::parse(&request.uri().to_string())
            .map_err(|e| ProxyError::InvalidUrl(e.to_string()))?;
        if !same_origin(&request_url, &self.target_url) {
            return Err(ProxyError::TargetMismatch(format!(
                "expected origin {}, got {}",
                self.target_url.origin().ascii_serialization(),
                request_url.origin().ascii_serialization()
            )));
        }

        let stream =
            open_http_connect_tunnel(proxy_origin, &self.target_url, self.connect_timeout).await?;
        client_async_tls_with_config(request, stream, self.ws_config, None)
            .await
            .map_err(|e| ProxyError::WebSocket(e.to_string()))
    }
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

fn format_authority(url: &Url) -> Result<String, ProxyError> {
    let host = url
        .host_str()
        .ok_or_else(|| ProxyError::InvalidUrl("URL is missing a host".to_owned()))?;
    if host.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return Err(ProxyError::InvalidUrl(
            "URL host contains control characters or whitespace".to_owned(),
        ));
    }
    let port = url
        .port_or_known_default()
        .ok_or_else(|| ProxyError::InvalidUrl(format!("unsupported scheme: {}", url.scheme())))?;
    Ok(format!("{host}:{port}"))
}

fn connect_host(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host)
}

fn parse_connect_response(header_bytes: &[u8]) -> Result<(), ProxyError> {
    let text = std::str::from_utf8(header_bytes)
        .map_err(|e| ProxyError::TunnelMalformed(e.to_string()))?;
    let status_line = text
        .split("\r\n")
        .next()
        .ok_or_else(|| ProxyError::TunnelMalformed("empty response".to_owned()))?;
    let mut parts = status_line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| ProxyError::TunnelMalformed("missing HTTP version".to_owned()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(ProxyError::TunnelMalformed(format!(
            "unexpected protocol version: {version}"
        )));
    }
    let status_str = parts
        .next()
        .ok_or_else(|| ProxyError::TunnelMalformed("missing HTTP status code".to_owned()))?;
    let status: u16 = status_str
        .parse()
        .map_err(|_| ProxyError::TunnelMalformed(format!("invalid status code: {status_str}")))?;
    let reason = parts.next().unwrap_or("").trim().to_owned();
    if (200..=299).contains(&status) {
        Ok(())
    } else {
        Err(ProxyError::TunnelRejected { status, reason })
    }
}

/// Opens a TCP connection to an HTTP proxy and negotiates a `CONNECT` tunnel
/// to `target_url`.
///
/// Only unauthenticated `http://` proxies are supported here because TLS-wrapped
/// outer proxy connections require a separate TLS connector crate dependency.
/// Reads the response header one byte at a time so no initial tunneled bytes
/// (such as a TLS ServerHello) are ever consumed or lost.
pub async fn open_http_connect_tunnel(
    proxy_origin: &str,
    target_url: &Url,
    connect_timeout: Duration,
) -> Result<TcpStream, ProxyError> {
    let proxy_url =
        Url::parse(proxy_origin).map_err(|e| ProxyError::InvalidProxyUrl(e.to_string()))?;
    if proxy_url.scheme() != "http" {
        return Err(ProxyError::UnsupportedProxyScheme(
            proxy_url.scheme().to_owned(),
        ));
    }
    if !proxy_url.username().is_empty() || proxy_url.password().is_some() {
        return Err(ProxyError::InvalidProxyUrl(
            "proxy credentials are not supported".to_owned(),
        ));
    }
    let proxy_host = proxy_url
        .host_str()
        .ok_or_else(|| ProxyError::InvalidProxyUrl("proxy URL is missing a host".to_owned()))?;
    let proxy_port = proxy_url
        .port_or_known_default()
        .ok_or_else(|| ProxyError::InvalidProxyUrl("proxy URL is missing a port".to_owned()))?;
    let target_authority = format_authority(target_url)?;
    let tcp_host = connect_host(proxy_host).to_owned();

    timeout(connect_timeout, async move {
        let mut stream = TcpStream::connect((tcp_host.as_str(), proxy_port))
            .await
            .map_err(|e| ProxyError::ConnectIo(e.to_string()))?;
        let request =
            format!("CONNECT {target_authority} HTTP/1.1\r\nHost: {target_authority}\r\n\r\n");
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|e| ProxyError::ConnectIo(e.to_string()))?;

        let mut header = Vec::with_capacity(128);
        let mut byte = [0u8; 1];
        loop {
            stream.read_exact(&mut byte).await.map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    ProxyError::TunnelMalformed(
                        "proxy closed connection before completing CONNECT handshake".to_owned(),
                    )
                } else {
                    ProxyError::ConnectIo(e.to_string())
                }
            })?;
            header.push(byte[0]);
            if header.ends_with(b"\r\n\r\n") {
                break;
            }
            if header.len() >= MAX_CONNECT_RESPONSE_BYTES {
                return Err(ProxyError::TunnelMalformed(
                    "CONNECT response header exceeded maximum size".to_owned(),
                ));
            }
        }

        parse_connect_response(&header)?;
        Ok(stream)
    })
    .await
    .map_err(|_| ProxyError::ConnectTimeout)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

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

    #[test]
    fn proxy_in_handles_none_and_pac_preference_order() {
        assert_eq!(proxy_in(None), None);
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
            assert_eq!(
                proxy_in(Some(answer)).as_deref(),
                expected,
                "answer={answer:?}"
            );
        }
    }

    #[test]
    fn proxy_variables_sets_defaults_unless_user_configured() {
        let to = "http://127.0.0.1:7890";
        let vars = proxy_variables([("PATH", "/bin")], Some(to));
        assert_eq!(vars.get("HTTPS_PROXY").map(String::as_str), Some(to));
        assert_eq!(
            vars.get("NO_PROXY").map(String::as_str),
            Some(LOCAL_NO_PROXY)
        );

        assert!(proxy_variables([("PATH", "/bin")], None).is_empty());
        for name in ["https_proxy", "HTTPS_PROXY", "Http_Proxy", "ALL_PROXY"] {
            assert!(
                proxy_variables([(name, "http://other")], Some(to)).is_empty(),
                "expected empty map when {name} is already set"
            );
        }
    }

    #[tokio::test]
    async fn fetch_with_routes_concurrent_addresses_independently() {
        let now = Arc::new(Mutex::new("direct"));
        let went = Arc::new(Mutex::new(BTreeMap::<String, &'static str>::new()));

        let now_applier = Arc::clone(&now);
        let proxy = SystemProxy::new(TestResolver(|url: String| async move {
            if url.contains("abroad") {
                Ok("PROXY far:80".to_owned())
            } else {
                Ok("DIRECT".to_owned())
            }
        }))
        .with_applier(move |_settings| {
            *now_applier.lock().unwrap() = "proxy";
            let now_undo = Arc::clone(&now_applier);
            Some(Box::new(move || {
                *now_undo.lock().unwrap() = "direct";
            }))
        });

        let abroad = "https://abroad.example/";
        let near = "https://near.example/";
        let local = "http://127.0.0.1:8080/v1";

        let call = |addr: &'static str| {
            let now_req = Arc::clone(&now);
            let went_req = Arc::clone(&went);
            let proxy_ref = &proxy;
            async move {
                fetch_with(proxy_ref, addr, |address, effective| {
                    let state = *now_req.lock().unwrap();
                    went_req.lock().unwrap().insert(address.to_owned(), state);
                    async move { effective }
                })
                .await
            }
        };

        let (r1, r2, r3, r4, r5) = tokio::join!(
            call(abroad),
            call(near),
            call(local),
            call(near),
            call(abroad),
        );

        assert_eq!(r1.as_deref(), Some("http://far"));
        assert_eq!(r2, None);
        assert_eq!(r3, None);
        assert_eq!(r4, None);
        assert_eq!(r5.as_deref(), Some("http://far"));

        let recorded = went.lock().unwrap();
        assert_eq!(recorded.get(abroad).copied(), Some("proxy"));
        assert_eq!(recorded.get(near).copied(), Some("direct"));
    }

    #[tokio::test]
    async fn global_proxy_installs_once_and_follows_known_services() {
        let global = GlobalProxy::new();
        assert_eq!(global.current(), None);
        assert_eq!(global.follow_proxy("gemini").await, None);
        assert!(global.proxy_variables([("PATH", "/bin")]).is_empty());

        let first_calls = Arc::new(AtomicUsize::new(0));
        let first_calls_clone = Arc::clone(&first_calls);
        assert!(global.install(TestResolver(move |url: String| {
            first_calls_clone.fetch_add(1, Ordering::SeqCst);
            async move {
                if url == "https://generativelanguage.googleapis.com/" {
                    Ok("PROXY 127.0.0.1:7890".to_owned())
                } else {
                    Ok("DIRECT".to_owned())
                }
            }
        })));
        // Second installation is ignored.
        assert!(!global.install(TestResolver(|_url: String| async {
            Ok("PROXY 127.0.0.1:9999".to_owned())
        })));

        assert_eq!(global.follow_proxy("unknown").await, None);
        assert_eq!(first_calls.load(Ordering::SeqCst), 0);

        assert_eq!(
            global.follow_proxy("gemini").await.as_deref(),
            Some("http://127.0.0.1:7890")
        );
        assert_eq!(global.current().as_deref(), Some("http://127.0.0.1:7890"));
        assert_eq!(
            global
                .proxy_variables([("PATH", "/bin")])
                .get("HTTPS_PROXY")
                .map(String::as_str),
            Some("http://127.0.0.1:7890")
        );

        assert_eq!(global.follow_proxy("api").await, None);
        assert_eq!(global.current(), None);
    }

    #[test]
    fn service_address_matches_opensky_catalog() {
        assert_eq!(service_address("chatgpt"), Some("https://chatgpt.com/"));
        assert_eq!(service_address("api"), Some("https://api.openai.com/"));
        assert_eq!(
            service_address("gemini"),
            Some("https://generativelanguage.googleapis.com/")
        );
        assert_eq!(
            service_address("routerlive"),
            Some("https://openrouter.ai/")
        );
        assert_eq!(service_address("unknown"), None);
    }

    #[test]
    fn proxied_socket_bypasses_plaintext_and_loopback_targets() {
        let proxy = Some("http://127.0.0.1:7890");
        assert_eq!(
            ProxiedSocket::with_proxy("wss://live.invalid/session", proxy)
                .unwrap()
                .proxy_origin(),
            proxy
        );
        assert!(
            ProxiedSocket::with_proxy("wss://live.invalid/session", proxy)
                .unwrap()
                .uses_proxy()
        );

        for direct_url in [
            "ws://live.invalid/session",
            "wss://localhost:8443/session",
            "wss://127.0.0.1:8443/session",
            "wss://[::1]:8443/session",
            "http://192.168.1.20:1234/v1",
        ] {
            let socket = ProxiedSocket::with_proxy(direct_url, proxy).unwrap();
            assert_eq!(socket.proxy_origin(), None, "expected bypass: {direct_url}");
            assert!(!socket.uses_proxy(), "expected direct: {direct_url}");
        }
    }

    #[tokio::test]
    async fn proxied_socket_sends_connect_and_surfaces_proxy_rejection() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_server = Arc::clone(&seen);

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while stream.read_exact(&mut b).await.is_ok() {
                buf.push(b[0]);
                if buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            *seen_server.lock().unwrap() = String::from_utf8_lossy(&buf).into_owned();
            stream
                .write_all(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                .await
                .unwrap();
        });

        let proxy_origin = format!("http://127.0.0.1:{port}");
        let err = ProxiedSocket::with_proxy("wss://live.invalid/session", Some(&proxy_origin))
            .unwrap()
            .with_connect_timeout(Duration::from_secs(5))
            .connect()
            .await
            .unwrap_err();

        server.await.unwrap();
        assert_eq!(
            err,
            ProxyError::TunnelRejected {
                status: 403,
                reason: "Forbidden".to_owned(),
            }
        );
        let req = seen.lock().unwrap().clone();
        assert!(
            req.starts_with("CONNECT live.invalid:443 HTTP/1.1\r\n"),
            "unexpected request: {req:?}"
        );
        assert!(
            req.contains("\r\nHost: live.invalid:443\r\n"),
            "missing Host header: {req:?}"
        );
    }

    #[tokio::test]
    async fn open_http_connect_tunnel_preserves_bytes_immediately_after_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while stream.read_exact(&mut b).await.is_ok() {
                buf.push(b[0]);
                if buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            // Write headers and immediate tunneled payload in a single write.
            stream
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\nHELLO_TUNNEL")
                .await
                .unwrap();
        });

        let target = Url::parse("wss://[2001:db8::1]:8443/live").unwrap();
        let mut tunnel = open_http_connect_tunnel(
            &format!("http://127.0.0.1:{port}"),
            &target,
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        let mut payload = [0u8; 12];
        tunnel.read_exact(&mut payload).await.unwrap();
        assert_eq!(&payload, b"HELLO_TUNNEL");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn open_http_connect_tunnel_rejects_unsupported_scheme_and_credentials() {
        let target = Url::parse("wss://live.invalid/session").unwrap();
        assert_eq!(
            open_http_connect_tunnel(
                "https://proxy.example:8443",
                &target,
                Duration::from_secs(1)
            )
            .await
            .unwrap_err(),
            ProxyError::UnsupportedProxyScheme("https".to_owned())
        );
        assert!(matches!(
            open_http_connect_tunnel(
                "http://user:pass@proxy.example:8080",
                &target,
                Duration::from_secs(1)
            )
            .await,
            Err(ProxyError::InvalidProxyUrl(_))
        ));
    }

    #[test]
    fn helpers_format_ipv6_and_parse_connect_status_lines() {
        let ipv6_target = Url::parse("wss://[2001:db8::1]:8443/live").unwrap();
        assert_eq!(
            format_authority(&ipv6_target).unwrap(),
            "[2001:db8::1]:8443"
        );
        assert_eq!(connect_host("[::1]"), "::1");
        assert_eq!(connect_host("proxy.example"), "proxy.example");

        assert!(parse_connect_response(b"HTTP/1.1 200 OK\r\n\r\n").is_ok());
        assert!(parse_connect_response(b"HTTP/1.0 204 No Content\r\n\r\n").is_ok());
        assert_eq!(
            parse_connect_response(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n"),
            Err(ProxyError::TunnelRejected {
                status: 407,
                reason: "Proxy Authentication Required".to_owned(),
            })
        );
        assert!(matches!(
            parse_connect_response(b"NOTHTTP 200 OK\r\n\r\n"),
            Err(ProxyError::TunnelMalformed(_))
        ));
    }

    #[tokio::test]
    async fn reqwest_proxy_for_address_resolves_and_respects_direct_bypass() {
        let proxy = SystemProxy::new(TestResolver(|_url: String| async {
            Ok("PROXY 127.0.0.1:7890".to_owned())
        }));
        assert!(
            reqwest_proxy_for_address(&proxy, "https://api.openai.com/v1")
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            reqwest_proxy_for_address(&proxy, "http://127.0.0.1:8080/v1")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn proxied_socket_rejects_mismatched_request_origin() {
        let socket =
            ProxiedSocket::with_proxy("wss://live.invalid/session", Some("http://127.0.0.1:7890"))
                .unwrap();
        let err = socket
            .connect_request("wss://other.invalid/session")
            .await
            .unwrap_err();
        assert!(matches!(err, ProxyError::TargetMismatch(_)));
    }
}
