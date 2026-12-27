//! Pre-save API key verification in pure Rust.
//!
//! Clean-room port of Freefall's `app/Sources/FreefallCore/KeyCheck.swift`
//! (with loopback and base-URL safety rules aligned to `Disclosure.isLoopback`
//! and `src/freefall/config.py::check_base_url`):
//! - Verifies a pasted API key before it is persisted to the credential vault
//!   using one free, read-only HTTP `GET` that lists models or describes the
//!   key — no prompt, no screenshot, nothing billed.
//! - Routes the check to the exact destination the brain will use: either the
//!   provider's default API endpoint or the user's configured custom base URL
//!   (`FREEFALL_<VENDOR>_BASE_URL` / `[base_urls]`).
//! - Refuses to send keys to any custom base URL the brain itself would reject
//!   (non-HTTP(S) schemes, URL credentials, malformed authorities, or remote
//!   cleartext `http://` unless explicitly enabled via
//!   `FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1`), saving such keys as
//!   [`KeyCheckVerdict::NotVerified`] so gateway users can still complete setup.
//! - Marks API key headers sensitive on outbound `reqwest` requests, redacts
//!   header values in [`std::fmt::Debug`] output, disables HTTP redirects on
//!   ephemeral check clients, and bypasses proxies for loopback targets.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::net::IpAddr;
use std::time::Duration;

use reqwest::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};

/// Default timeout for a key verification request (10 seconds, matching `KeyCheck.swift`).
pub const DEFAULT_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// Required `anthropic-version` header sent with Anthropic `/models` key checks.
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";

/// Environment variable that explicitly opts into cleartext `http://` custom base URLs.
pub const ALLOW_CLEARTEXT_BASE_URL_ENV: &str = "FREEFALL_ALLOW_CLEARTEXT_BASE_URL";

/// All provider display names that have a free key-check route.
pub const KEY_CHECK_PROVIDERS: &[&str] =
    &["OpenAI", "Anthropic", "Gemini", "OpenRouter", "DeepSeek"];

/// Outcome of checking an API key before saving it to the credential store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KeyCheckVerdict {
    /// The company (or the gateway) accepted the key.
    Valid,
    /// The company accepted the key but is limiting it (quota or rate).
    Limited,
    /// The company refused the key.
    Refused,
    /// No answer we can trust (offline, a server error): the user decides.
    Unreachable,
    /// Saved without a check: a custom base URL that was not checked, or
    /// a gateway that gave no usable answer.
    NotVerified,
}

impl KeyCheckVerdict {
    /// Whether the key should be saved automatically without asking again.
    pub const fn saves(self) -> bool {
        matches!(self, Self::Valid | Self::Limited | Self::NotVerified)
    }

    /// Plain-language user message for the verdict (matching `KeyCheck.swift`).
    pub const fn message(self) -> &'static str {
        match self {
            Self::Valid => "Key checked and saved in the Keychain.",
            Self::Limited => {
                "Key accepted and saved, but the company says it is over its limit or out of credit."
            }
            Self::Refused => "The company refused this key. Check it and paste it again.",
            Self::Unreachable => {
                "Could not check the key (no connection?). Save it anyway, or try again."
            }
            Self::NotVerified => {
                "Saved in the Keychain, not verified: your custom base URL could not confirm the key."
            }
        }
    }
}

impl fmt::Display for KeyCheckVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// How a provider expects its API key to be attached in HTTP request headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyHeaderAuth {
    /// `Authorization: Bearer <key>`
    Bearer,
    /// `x-api-key: <key>` alongside `anthropic-version: 2023-06-01`
    AnthropicApiKey,
    /// `x-goog-api-key: <key>`
    GoogleApiKey,
}

/// The brain's vendor name and default base URL (`DEFAULT_BASE_URLS` in
/// `src/freefall/config.py`), the free check's path under it, and its header scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyCheckRoute {
    /// Brain vendor identifier (`"openai"`, `"anthropic"`, `"gemini"`, `"openrouter"`, `"deepseek"`).
    pub vendor: &'static str,
    /// Provider's default API base URL without trailing slash.
    pub base_url: &'static str,
    /// Free read-only verification endpoint path appended to the base URL.
    pub path: &'static str,
    /// Header authentication format for the API key.
    pub auth: KeyHeaderAuth,
}

impl KeyCheckRoute {
    /// Builds the HTTP headers carrying `key` for this route.
    pub fn headers(self, key: &str) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        match self.auth {
            KeyHeaderAuth::Bearer => {
                map.insert("Authorization".to_owned(), format!("Bearer {key}"));
            }
            KeyHeaderAuth::AnthropicApiKey => {
                map.insert("x-api-key".to_owned(), key.to_owned());
                map.insert(
                    "anthropic-version".to_owned(),
                    ANTHROPIC_API_VERSION.to_owned(),
                );
            }
            KeyHeaderAuth::GoogleApiKey => {
                map.insert("x-goog-api-key".to_owned(), key.to_owned());
            }
        }
        map
    }
}

/// Looks up the free key-check route for a UI provider name (`BrainLaunch` provider name).
///
/// Returns `None` for providers without an API key (such as `"Local"`, `"Demo"`,
/// `"ChatGPT plan"`) or unknown provider names.
pub fn route(provider: &str) -> Option<KeyCheckRoute> {
    match provider {
        "OpenAI" => Some(KeyCheckRoute {
            vendor: "openai",
            base_url: "https://api.openai.com/v1",
            path: "/models",
            auth: KeyHeaderAuth::Bearer,
        }),
        "Anthropic" => Some(KeyCheckRoute {
            vendor: "anthropic",
            base_url: "https://api.anthropic.com/v1",
            path: "/models",
            auth: KeyHeaderAuth::AnthropicApiKey,
        }),
        "Gemini" => Some(KeyCheckRoute {
            vendor: "gemini",
            base_url: "https://generativelanguage.googleapis.com/v1beta",
            path: "/models",
            auth: KeyHeaderAuth::GoogleApiKey,
        }),
        "OpenRouter" => Some(KeyCheckRoute {
            vendor: "openrouter",
            base_url: "https://openrouter.ai/api/v1",
            path: "/key",
            auth: KeyHeaderAuth::Bearer,
        }),
        "DeepSeek" => Some(KeyCheckRoute {
            vendor: "deepseek",
            base_url: "https://api.deepseek.com",
            path: "/models",
            auth: KeyHeaderAuth::Bearer,
        }),
        _ => None,
    }
}

/// Returns the brain's vendor name for a provider (`"openai"`, `"anthropic"`, ...),
/// or `None` when the provider has no key check.
pub fn vendor(provider: &str) -> Option<&'static str> {
    route(provider).map(|r| r.vendor)
}

/// Returns `true` for `localhost` and loopback IP literals (`127.0.0.0/8`, `::1`,
/// and IPv4-mapped IPv6 loopback `::ffff:127.0.0.0/104`), matching `Disclosure.isLoopback`
/// and `config.py::_is_loopback`.
///
/// Any other hostname may resolve off this machine and returns `false`.
pub fn is_loopback_host(host: &str) -> bool {
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    let normalized = unbracketed.trim_end_matches('.');
    if normalized.is_empty() {
        return false;
    }
    if normalized.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match normalized.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Err(_) => false,
    }
}

/// Returns `true` when `FREEFALL_ALLOW_CLEARTEXT_BASE_URL` is set to `"1"`.
pub fn allow_cleartext_from_env() -> bool {
    std::env::var(ALLOW_CLEARTEXT_BASE_URL_ENV).as_deref() == Ok("1")
}

/// Returns whether the brain itself would send API keys to `base_url`.
///
/// Enforces the same rule as `KeyCheck.brainAllows` and `check_base_url` in
/// `src/freefall/config.py`:
/// - `http://` or `https://` scheme with a non-empty host and explicit `://` authority
/// - No embedded credentials (`user`, `password`, or `@` in the authority)
/// - No whitespace or control characters
/// - Cleartext `http://` allowed only for loopback hosts unless `allow_cleartext` is `true`
pub fn brain_allows_base_url(base_url: &str, allow_cleartext: bool) -> bool {
    if base_url.is_empty()
        || base_url
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }

    let rest = if base_url
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
    {
        &base_url[8..]
    } else if base_url
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
    {
        &base_url[7..]
    } else {
        return false;
    };

    if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') {
        return false;
    }

    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return false;
    }

    let Ok(parsed) = reqwest::Url::parse(base_url) else {
        return false;
    };

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }

    let Some(host) = parsed.host_str() else {
        return false;
    };
    if host.is_empty() {
        return false;
    }

    match parsed.scheme() {
        "https" => true,
        "http" => allow_cleartext || is_loopback_host(host),
        _ => false,
    }
}

/// Pure value description of a free, read-only key verification HTTP request.
///
/// Always uses HTTP `GET`, carries no body (no prompt, no screenshot), keeps
/// the API key strictly in request headers (never in the URL), and uses
/// [`DEFAULT_CHECK_TIMEOUT`].
///
/// [`fmt::Debug`] redacts all header values so keys are never leaked into logs
/// or assertion output.
#[derive(Clone, PartialEq, Eq)]
pub struct KeyCheckRequest {
    /// HTTP method (always `"GET"`).
    pub method: &'static str,
    /// Full target URL (`<base_url><path>`).
    pub url: String,
    /// Ordered HTTP headers carrying the API key (and any required API version header).
    pub headers: BTreeMap<String, String>,
    /// Per-request timeout (10 seconds by default).
    pub timeout: Duration,
}

impl KeyCheckRequest {
    /// Looks up a header value by name using ASCII case-insensitive matching.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Converts this value request into a `GET` [`reqwest::Request`] bound to `client`,
    /// marking key-carrying headers as sensitive.
    pub fn build_reqwest(
        &self,
        client: &reqwest::Client,
    ) -> Result<reqwest::Request, reqwest::Error> {
        let mut builder = client.get(&self.url).timeout(self.timeout);
        for (name, value) in &self.headers {
            if let (Ok(hn), Ok(mut hv)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) {
                if is_secret_header(name) {
                    hv.set_sensitive(true);
                }
                builder = builder.header(hn, hv);
            } else {
                builder = builder.header(name.as_str(), value.as_str());
            }
        }
        builder.build()
    }
}

impl fmt::Debug for KeyCheckRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_headers: BTreeMap<&str, &str> = self
            .headers
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("KeyCheckRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field("headers", &redacted_headers)
            .field("timeout", &self.timeout)
            .finish()
    }
}

fn is_secret_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("authorization")
        || name.eq_ignore_ascii_case("x-api-key")
        || name.eq_ignore_ascii_case("x-goog-api-key")
}

/// What a key check does for a given provider and optional custom base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyCheckPlan {
    /// Send this request (to the company's API, or to an allowed custom base URL).
    Send {
        request: KeyCheckRequest,
        custom: bool,
    },
    /// Save without sending the key anywhere: a custom base URL the brain would refuse.
    SaveUnchecked,
    /// Nothing to check (blank key, or a provider without an API key).
    None,
}

/// Computes the check plan for `provider`, `key`, and optional custom `base_url`.
///
/// `base_url` is the custom base URL the brain will use for this provider, or
/// `None` / empty to use the company's own API.
pub fn plan(
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    allow_cleartext: bool,
) -> KeyCheckPlan {
    let trimmed_key = key.trim();
    let Some(r) = route(provider) else {
        return KeyCheckPlan::None;
    };
    if trimmed_key.is_empty() {
        return KeyCheckPlan::None;
    }

    let custom = base_url.map(|s| s.trim().trim_matches('/')).unwrap_or("");
    let is_custom = !custom.is_empty() && custom != r.base_url;
    if is_custom && !brain_allows_base_url(custom, allow_cleartext) {
        return KeyCheckPlan::SaveUnchecked;
    }

    let target_base = if is_custom { custom } else { r.base_url };
    let full_url = format!("{target_base}{}", r.path);
    if reqwest::Url::parse(&full_url).is_err() {
        return KeyCheckPlan::SaveUnchecked;
    }

    KeyCheckPlan::Send {
        request: KeyCheckRequest {
            method: "GET",
            url: full_url,
            headers: r.headers(trimmed_key),
            timeout: DEFAULT_CHECK_TIMEOUT,
        },
        custom: is_custom,
    }
}

/// Builds the free check request for a provider's own default API (`BrainLaunch`
/// provider name), returning `None` when the key is blank or the provider does
/// not use an API key.
pub fn request(provider: &str, key: &str) -> Option<KeyCheckRequest> {
    match plan(provider, key, None, false) {
        KeyCheckPlan::Send { request, .. } => Some(request),
        KeyCheckPlan::SaveUnchecked | KeyCheckPlan::None => None,
    }
}

/// Maps an HTTP status code from the key check (`None` = no response) to a
/// [`KeyCheckVerdict`].
///
/// A custom base URL that gives no usable answer (a gateway without a models
/// list, a server error, or no connection) saves the key as
/// [`KeyCheckVerdict::NotVerified`] instead of blocking setup; a `401`/`403`
/// refusal is still [`KeyCheckVerdict::Refused`].
pub const fn verdict(status: Option<u16>, custom: bool) -> KeyCheckVerdict {
    let Some(code) = status else {
        return if custom {
            KeyCheckVerdict::NotVerified
        } else {
            KeyCheckVerdict::Unreachable
        };
    };
    match code {
        200..=299 => KeyCheckVerdict::Valid,
        401 | 403 => KeyCheckVerdict::Refused,
        402 | 429 => KeyCheckVerdict::Limited,
        // Gemini answers 400 API_KEY_INVALID on its own API.
        400 if !custom => KeyCheckVerdict::Refused,
        _ if custom => KeyCheckVerdict::NotVerified,
        _ => KeyCheckVerdict::Unreachable,
    }
}

/// Runs the key check using caller-supplied async transport `send` (an ephemeral
/// HTTP client in production, or a stub closure in tests).
pub async fn check<F, Fut>(
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    allow_cleartext: bool,
    send: F,
) -> KeyCheckVerdict
where
    F: FnOnce(KeyCheckRequest) -> Fut,
    Fut: Future<Output = Option<u16>>,
{
    match plan(provider, key, base_url, allow_cleartext) {
        KeyCheckPlan::None => KeyCheckVerdict::Unreachable,
        KeyCheckPlan::SaveUnchecked => KeyCheckVerdict::NotVerified,
        KeyCheckPlan::Send { request, custom } => verdict(send(request).await, custom),
    }
}

/// Builds a fresh ephemeral `reqwest::Client` for a one-shot key check:
/// no cookies, no redirects (so API key headers are never forwarded cross-origin),
/// explicit timeout, and proxy bypass when targeting a loopback host.
pub fn build_ephemeral_client(
    url: &str,
    timeout: Duration,
) -> Result<reqwest::Client, reqwest::Error> {
    let is_loopback = reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(is_loopback_host))
        .unwrap_or(false);
    let mut builder = reqwest::Client::builder()
        .connect_timeout(timeout)
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none());
    if is_loopback {
        builder = builder.no_proxy();
    }
    builder.build()
}

/// Executes `request` with `client` and returns the HTTP status code, or `None`
/// if the request could not be built or no HTTP response was received.
pub async fn send_with_client(client: &reqwest::Client, request: &KeyCheckRequest) -> Option<u16> {
    let req = request.build_reqwest(client).ok()?;
    let resp = client.execute(req).await.ok()?;
    Some(resp.status().as_u16())
}

/// Executes `request` using a fresh ephemeral `reqwest::Client` (no cookies,
/// no local cache, no redirects).
pub async fn send_ephemeral(request: &KeyCheckRequest) -> Option<u16> {
    let client = build_ephemeral_client(&request.url, request.timeout).ok()?;
    send_with_client(&client, request).await
}

/// Runs a live key check against the provider or custom gateway using
/// [`send_ephemeral`].
pub async fn check_live(
    provider: &str,
    key: &str,
    base_url: Option<&str>,
    allow_cleartext: bool,
) -> KeyCheckVerdict {
    check(provider, key, base_url, allow_cleartext, |req| async move {
        send_ephemeral(&req).await
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    #[test]
    fn every_key_provider_has_free_get_check_with_key_in_header() {
        let client = reqwest::Client::new();

        for provider in KEY_CHECK_PROVIDERS {
            let req = request(provider, " sk-test \n")
                .unwrap_or_else(|| panic!("{provider} has no check"));
            assert_eq!(req.method, "GET", "{provider}: method");
            assert!(req.url.starts_with("https://"), "{provider}: scheme");
            assert!(!req.url.contains("sk-test"), "{provider}: key in URL");
            assert_eq!(req.timeout, DEFAULT_CHECK_TIMEOUT, "{provider}: timeout");
            assert!(
                req.headers.values().any(|v| v.ends_with("sk-test")),
                "{provider}: key not sent in headers"
            );

            let built = req
                .build_reqwest(&client)
                .unwrap_or_else(|e| panic!("{provider}: build_reqwest failed: {e}"));
            assert_eq!(built.method(), &reqwest::Method::GET);
            assert!(built.body().is_none(), "{provider}: no prompt/screenshot");
            for (name, val) in built.headers() {
                if is_secret_header(name.as_str()) {
                    assert!(
                        val.is_sensitive(),
                        "{provider}: secret header {name} not marked sensitive"
                    );
                }
            }
        }

        // Exact provider routes and headers.
        let openai = request("OpenAI", "sk-1").unwrap();
        assert_eq!(openai.url, "https://api.openai.com/v1/models");
        assert_eq!(openai.header("authorization"), Some("Bearer sk-1"));

        let anthropic = request("Anthropic", "sk-ant").unwrap();
        assert_eq!(anthropic.url, "https://api.anthropic.com/v1/models");
        assert_eq!(anthropic.header("x-api-key"), Some("sk-ant"));
        assert_eq!(
            anthropic.header("anthropic-version"),
            Some(ANTHROPIC_API_VERSION)
        );

        let gemini = request("Gemini", "AIza-1").unwrap();
        assert_eq!(
            gemini.url,
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        assert_eq!(gemini.header("x-goog-api-key"), Some("AIza-1"));

        let openrouter = request("OpenRouter", "sk-or").unwrap();
        assert_eq!(openrouter.url, "https://openrouter.ai/api/v1/key");
        assert_eq!(openrouter.header("Authorization"), Some("Bearer sk-or"));

        let deepseek = request("DeepSeek", "sk-ds").unwrap();
        assert_eq!(deepseek.url, "https://api.deepseek.com/models");
        assert_eq!(deepseek.header("Authorization"), Some("Bearer sk-ds"));

        // Non-key providers and blank keys yield None.
        assert_eq!(request("Local", "x"), None);
        assert_eq!(request("Demo", "x"), None);
        assert_eq!(request("ChatGPT plan", "x"), None);
        assert_eq!(request("OpenAI", "   "), None);
        assert_eq!(request("OpenAI", "\r\n\t "), None);
    }

    #[tokio::test]
    async fn verdicts_for_default_provider_api() {
        async fn run(status: Option<u16>) -> KeyCheckVerdict {
            check("Anthropic", "k", None, false, |req| async move {
                assert_eq!(req.header("x-api-key"), Some("k"));
                assert_eq!(req.header("anthropic-version"), Some(ANTHROPIC_API_VERSION));
                status
            })
            .await
        }

        assert_eq!(run(Some(200)).await, KeyCheckVerdict::Valid);
        assert_eq!(run(Some(204)).await, KeyCheckVerdict::Valid);
        assert_eq!(run(Some(299)).await, KeyCheckVerdict::Valid);
        assert_eq!(run(Some(400)).await, KeyCheckVerdict::Refused); // Gemini API_KEY_INVALID
        assert_eq!(run(Some(401)).await, KeyCheckVerdict::Refused);
        assert_eq!(run(Some(403)).await, KeyCheckVerdict::Refused);
        assert_eq!(run(Some(402)).await, KeyCheckVerdict::Limited);
        assert_eq!(run(Some(429)).await, KeyCheckVerdict::Limited);
        assert_eq!(run(Some(404)).await, KeyCheckVerdict::Unreachable);
        assert_eq!(run(Some(500)).await, KeyCheckVerdict::Unreachable);
        assert_eq!(run(None).await, KeyCheckVerdict::Unreachable);

        assert!(KeyCheckVerdict::Valid.saves());
        assert!(KeyCheckVerdict::Limited.saves());
        assert!(KeyCheckVerdict::NotVerified.saves());
        assert!(!KeyCheckVerdict::Refused.saves());
        assert!(!KeyCheckVerdict::Unreachable.saves());

        assert_eq!(
            KeyCheckVerdict::Valid.to_string(),
            "Key checked and saved in the Keychain."
        );
        assert_eq!(
            KeyCheckVerdict::Limited.message(),
            "Key accepted and saved, but the company says it is over its limit or out of credit."
        );
        assert_eq!(
            KeyCheckVerdict::Refused.message(),
            "The company refused this key. Check it and paste it again."
        );
        assert_eq!(
            KeyCheckVerdict::Unreachable.message(),
            "Could not check the key (no connection?). Save it anyway, or try again."
        );
        assert_eq!(
            KeyCheckVerdict::NotVerified.message(),
            "Saved in the Keychain, not verified: your custom base URL could not confirm the key."
        );
    }

    #[tokio::test]
    async fn no_request_for_provider_without_key() {
        let sent = Arc::new(AtomicUsize::new(0));
        let sent_ref = Arc::clone(&sent);
        let v = check("Demo", "k", None, false, move |_| {
            sent_ref.fetch_add(1, Ordering::SeqCst);
            async { Some(200) }
        })
        .await;
        assert_eq!(v, KeyCheckVerdict::Unreachable);
        assert_eq!(sent.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn allowed_custom_base_url_is_checked_there() {
        let last_url = Arc::new(std::sync::Mutex::new(String::new()));
        let last_auth = Arc::new(std::sync::Mutex::new(None::<String>));

        let run = |provider: &'static str, base: Option<&'static str>, status: Option<u16>| {
            let last_url = Arc::clone(&last_url);
            let last_auth = Arc::clone(&last_auth);
            async move {
                check(provider, "k", base, false, move |req| async move {
                    *last_url.lock().unwrap() = req.url.clone();
                    *last_auth.lock().unwrap() = req
                        .header("Authorization")
                        .or_else(|| req.header("x-api-key"))
                        .map(str::to_owned);
                    status
                })
                .await
            }
        };

        assert_eq!(
            run("OpenAI", Some("https://gateway.example/v1/"), Some(200)).await,
            KeyCheckVerdict::Valid
        );
        assert_eq!(
            last_url.lock().unwrap().as_str(),
            "https://gateway.example/v1/models"
        );
        assert_eq!(last_auth.lock().unwrap().as_deref(), Some("Bearer k"));

        assert_eq!(
            run("OpenAI", Some("https://gateway.example/v1"), Some(401)).await,
            KeyCheckVerdict::Refused
        );
        assert_eq!(
            run("OpenAI", Some("https://gateway.example/v1"), Some(429)).await,
            KeyCheckVerdict::Limited
        );

        // Gateway without models list, server error, 400, or no answer -> NotVerified (saves).
        for status in [Some(404), Some(500), Some(400), None] {
            assert_eq!(
                run("OpenAI", Some("https://gateway.example/v1"), status).await,
                KeyCheckVerdict::NotVerified,
                "status={status:?}"
            );
        }

        // Loopback over http is allowed just like the brain allows it.
        assert_eq!(
            run("Anthropic", Some("http://127.0.0.1:4000"), Some(200)).await,
            KeyCheckVerdict::Valid
        );
        assert_eq!(
            last_url.lock().unwrap().as_str(),
            "http://127.0.0.1:4000/models"
        );
        assert_eq!(last_auth.lock().unwrap().as_deref(), Some("k"));

        // Default URL written out (with or without trailing slash) or empty is not custom.
        assert_eq!(
            run("OpenAI", Some("https://api.openai.com/v1"), Some(404)).await,
            KeyCheckVerdict::Unreachable
        );
        assert_eq!(
            run("OpenAI", Some("https://api.openai.com/v1/"), Some(404)).await,
            KeyCheckVerdict::Unreachable
        );
        assert_eq!(
            run("OpenAI", Some(""), Some(404)).await,
            KeyCheckVerdict::Unreachable
        );
    }

    #[tokio::test]
    async fn base_url_the_brain_would_refuse_never_gets_the_key() {
        let sent = Arc::new(AtomicUsize::new(0));
        let cred_url = format!("https://user:pw{}gateway.example/v1", "@");
        let bare_at_url = format!("https://{}gateway.example/v1", "@");

        for base in [
            "http://gateway.example/v1",
            cred_url.as_str(),
            bare_at_url.as_str(),
            "ftp://gateway.example",
            "not a url",
            "https://",
        ] {
            let sent_ref = Arc::clone(&sent);
            let v = check("OpenAI", "k", Some(base), false, move |_| {
                sent_ref.fetch_add(1, Ordering::SeqCst);
                async { Some(200) }
            })
            .await;
            assert_eq!(v, KeyCheckVerdict::NotVerified, "base={base}");
            assert!(v.saves(), "setup must be able to finish for {base}");
        }
        assert_eq!(sent.load(Ordering::SeqCst), 0);

        // Cleartext allowed explicitly (FREEFALL_ALLOW_CLEARTEXT_BASE_URL=1): checked there.
        let sent_ref = Arc::clone(&sent);
        let v = check(
            "OpenAI",
            "k",
            Some("http://gateway.example/v1"),
            true,
            move |_| {
                sent_ref.fetch_add(1, Ordering::SeqCst);
                async { Some(200) }
            },
        )
        .await;
        assert_eq!(v, KeyCheckVerdict::Valid);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn brain_allows_base_url_and_vendor_rules() {
        assert!(brain_allows_base_url("https://gw.example/v1", false));
        assert!(brain_allows_base_url("HTTPS://gw.example/v1", false));
        assert!(brain_allows_base_url("http://localhost:4000/v1", false));
        assert!(brain_allows_base_url("http://localhost.:4000/v1", false));
        assert!(brain_allows_base_url("http://127.0.0.1:4000", false));
        assert!(brain_allows_base_url("http://127.0.0.2:4000", false));
        assert!(brain_allows_base_url("http://[::1]:4000", false));
        assert!(brain_allows_base_url(
            "http://[0:0:0:0:0:0:0:1]:4000",
            false
        ));
        assert!(brain_allows_base_url(
            "http://[::ffff:127.0.0.1]:4000",
            false
        ));

        assert!(!brain_allows_base_url("http://10.0.0.2:4000", false));
        assert!(!brain_allows_base_url("http://192.168.1.5:4000", false));
        assert!(!brain_allows_base_url(
            "http://localhost.example:4000",
            false
        ));
        assert!(!brain_allows_base_url("http://0.0.0.0:4000", false));
        assert!(!brain_allows_base_url("http://[::]:4000", false));
        assert!(!brain_allows_base_url(
            &format!("https://a:b{}gw.example", "@"),
            false
        ));
        assert!(!brain_allows_base_url(
            &format!("https://{}gw.example", "@"),
            false
        ));
        assert!(!brain_allows_base_url("https://", false));
        assert!(!brain_allows_base_url("https:///gw.example", false));
        assert!(!brain_allows_base_url("https:gw.example", false));
        assert!(!brain_allows_base_url("http://localhost:99999", false));
        assert!(!brain_allows_base_url(" https://gw.example/v1 ", false));
        assert!(!brain_allows_base_url("https://gw.example/v1\n", false));
        assert!(!brain_allows_base_url("ftp://gw.example", false));
        assert!(!brain_allows_base_url("ééééé://gw.example", false));

        assert!(brain_allows_base_url("http://10.0.0.2:4000", true));

        assert_eq!(vendor("OpenAI"), Some("openai"));
        assert_eq!(vendor("Anthropic"), Some("anthropic"));
        assert_eq!(vendor("Gemini"), Some("gemini"));
        assert_eq!(vendor("OpenRouter"), Some("openrouter"));
        assert_eq!(vendor("DeepSeek"), Some("deepseek"));
        assert_eq!(vendor("Local"), None);
        assert_eq!(vendor("Demo"), None);
    }

    #[test]
    fn loopback_host_classification() {
        for host in [
            "localhost",
            "LOCALHOST",
            "localhost.",
            "127.0.0.1",
            "127.255.255.254",
            "::1",
            "[::1]",
            "0:0:0:0:0:0:0:1",
            "[0:0:0:0:0:0:0:1]",
            "::ffff:127.0.0.1",
            "[::ffff:127.0.0.1]",
        ] {
            assert!(is_loopback_host(host), "expected loopback: {host}");
        }

        for host in [
            "",
            ".",
            "10.0.0.1",
            "192.168.1.1",
            "0.0.0.0",
            "::",
            "[::]",
            "localhost.example.com",
            "mac.local",
            "[::1",
        ] {
            assert!(!is_loopback_host(host), "unexpected loopback: {host}");
        }
    }

    #[test]
    fn debug_redacts_api_key_in_request_and_plan() {
        let secret = "sk-super-secret-value-12345";
        let req = request("OpenAI", secret).unwrap();
        let req_dbg = format!("{req:?}");
        assert!(
            !req_dbg.contains(secret),
            "key leaked in request Debug: {req_dbg}"
        );
        assert!(req_dbg.contains("[REDACTED]"));

        let p = plan("Anthropic", secret, None, false);
        let plan_dbg = format!("{p:?}");
        assert!(
            !plan_dbg.contains(secret),
            "key leaked in plan Debug: {plan_dbg}"
        );
    }

    #[test]
    fn verdict_serde_roundtrip() {
        for v in [
            KeyCheckVerdict::Valid,
            KeyCheckVerdict::Limited,
            KeyCheckVerdict::Refused,
            KeyCheckVerdict::Unreachable,
            KeyCheckVerdict::NotVerified,
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let back: KeyCheckVerdict = serde_json::from_str(&json).unwrap();
            assert_eq!(back, v);
        }
        assert_eq!(
            serde_json::to_string(&KeyCheckVerdict::NotVerified).unwrap(),
            "\"not-verified\""
        );
    }

    #[tokio::test]
    async fn live_loopback_http_check_via_ephemeral_client() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            for (expected_key, status_line) in [
                ("sk-good-loopback", "200 OK"),
                ("sk-bad-loopback", "401 Unauthorized"),
            ] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 1024];
                while req_bytes.len() < 8192 && !req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = sock.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                }
                let raw = String::from_utf8_lossy(&req_bytes);
                assert!(raw.starts_with("GET /models HTTP/1.1"), "got: {raw}");
                assert!(
                    raw.to_ascii_lowercase()
                        .contains(&format!("x-api-key: {expected_key}")),
                    "missing x-api-key in: {raw}"
                );
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let base = format!("http://{addr}");
        let ok = check_live("Anthropic", "sk-good-loopback", Some(&base), false).await;
        assert_eq!(ok, KeyCheckVerdict::Valid);

        let bad = check_live("Anthropic", "sk-bad-loopback", Some(&base), false).await;
        assert_eq!(bad, KeyCheckVerdict::Refused);

        server.await.unwrap();
    }
}
