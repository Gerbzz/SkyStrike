//! Plain-English per-provider data disclosure model.
//!
//! Pure functions and types describing what data leaves the local machine and
//! to whom, shared consistently across onboarding, popovers, settings, and the
//! menu bar.

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

/// Stands in for the speech-to-text of an older brain that reports its planner
/// and checker but not `stt`: named explicitly, since it may leave the machine.
pub const UNKNOWN_SPEECH_SPEC: &str = "unknown-speech-to-text";

/// Provider display name for the ChatGPT plan (routed through the Codex CLI).
pub const CHATGPT_PLAN_PROVIDER: &str = "ChatGPT plan";

/// Push-to-talk's on-device fallback path, shown under the first-run text.
/// It sends nothing, so it adds no company to the recipient list.
pub const ON_DEVICE_SPEECH: &str = "If your speech setting cannot turn a push to talk into text, Apple's speech recognition does it on this Mac. Nothing is sent for that.";

/// Memory disclosure sentence when the active model is remote.
pub const MEMORY_SENT: &str = "Memory is on: your requests also carry a short list of your recent tasks and stated preferences, kept only on this Mac in ~/.freefall.";

/// Memory disclosure sentence when everything runs on this machine.
pub const MEMORY_LOCAL: &str =
    "Memory is on: your recent tasks and stated preferences stay on this Mac in ~/.freefall.";

/// Hint displayed next to the Private mode link.
pub const PRIVATE_MODE_HINT: &str = "Private mode sends only the windows of one app you pick.";

const VOICE_STAYS: &str = "; your voice stays on this Mac";

/// Brain specs that send nothing anywhere: offline safety checks, scripted
/// fakes, disabled push-to-talk, loopback Whisper, and local speech models.
const OFFLINE_SPECS: &[&str] = &[
    "local",
    "heuristic",
    "none",
    "fake",
    "off",
    "whisper-local",
    "parakeet",
    "canary",
    "whisper",
];

/// Capture scope: whole display (`Screen`) or a single app (`App`, i.e. Private mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptureMode {
    /// Stream the whole display the user works on.
    #[default]
    Screen,
    /// Private mode: capture only the chosen target app's windows.
    App,
}

/// Parameters for computing the full list of data recipients.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecipientConfig<'a> {
    /// UI provider name (e.g. `"OpenRouter"`, `"OpenAI"`, `"Local"`, `"Demo"`).
    pub provider: &'a str,
    /// Optional model identifier (e.g. `"google/gemini-3.1-flash-lite"`).
    pub model: Option<&'a str>,
    /// Live voice/vision provider spec (pass `Some(...)` only while Live is on).
    pub live_provider: Option<&'a str>,
    /// Whether an OpenAI API key is saved (used for speech-to-text and safety checks).
    pub openai_key: bool,
    /// Base URL for the local (Ollama) model; non-loopback hosts are named.
    pub local_base_url: Option<&'a str>,
    /// Whether the connected brain reported that speech-to-text stays local.
    pub voice_local: bool,
    /// Safety checker spec (e.g. `"gemini-decision:gemini-decision-2"`).
    pub decider: Option<&'a str>,
    /// Planner, safety check, and STT specs reported by the connected brain.
    pub brain_specs: &'a [&'a str],
}

/// Parameters for generating the setup-level first-run disclosure text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FirstRunConfig<'a> {
    pub provider: &'a str,
    pub model: Option<&'a str>,
    pub live_provider: &'a str,
    pub live_on: bool,
    pub openai_key: bool,
    pub local_base_url: Option<&'a str>,
    pub voice_local: bool,
    pub memory_on: bool,
    pub decider: Option<&'a str>,
}

/// What the user agreed to: the set of companies named in the disclosure they
/// accepted (`None` before the first acceptance).
///
/// Turning Live on or switching the model can add a company; nothing should go
/// to it until the user accepts a disclosure that names it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Consent {
    accepted: Option<BTreeSet<String>>,
}

impl Consent {
    /// Creates an unaccepted consent state.
    pub fn new() -> Self {
        Self { accepted: None }
    }

    /// Creates a consent state with an already-accepted set of recipient names.
    pub fn with_accepted<I, S>(accepted: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            accepted: Some(accepted.into_iter().map(Into::into).collect()),
        }
    }

    /// The accepted recipient set, or `None` before the first acceptance.
    pub fn accepted(&self) -> Option<&BTreeSet<String>> {
        self.accepted.as_ref()
    }

    /// Companies in `recipients` not accepted yet (all of them before the first
    /// acceptance), preserving the order given.
    pub fn unaccepted<S: AsRef<str>>(&self, recipients: &[S]) -> Vec<String> {
        recipients
            .iter()
            .filter(|r| {
                !self
                    .accepted
                    .as_ref()
                    .is_some_and(|set| set.contains(r.as_ref()))
            })
            .map(|r| r.as_ref().to_string())
            .collect()
    }

    /// Returns `true` when the disclosure was accepted at least once and covers
    /// everyone in `recipients`. An empty list (everything stays local) still
    /// requires the first acceptance.
    pub fn covers<S: AsRef<str>>(&self, recipients: &[S]) -> bool {
        let Some(set) = self.accepted.as_ref() else {
            return false;
        };
        recipients.iter().all(|r| set.contains(r.as_ref()))
    }

    /// Records acceptance ("I understand"): grows the accepted set to include
    /// all `recipients`.
    pub fn accept<S: AsRef<str>>(&mut self, recipients: &[S]) {
        let set = self.accepted.get_or_insert_with(BTreeSet::new);
        for r in recipients {
            set.insert(r.as_ref().to_string());
        }
    }

    /// The stored form (sorted recipient names), or `None` before the first
    /// acceptance.
    pub fn stored(&self) -> Option<Vec<String>> {
        self.accepted
            .as_ref()
            .map(|set| set.iter().cloned().collect())
    }

    /// Loads consent from persisted storage, migrating a legacy boolean flag
    /// when no stored recipient list exists yet.
    pub fn load<S, F>(stored: Option<&[S]>, legacy_accepted: bool, legacy_recipients: F) -> Self
    where
        S: AsRef<str>,
        F: FnOnce() -> Vec<String>,
    {
        if let Some(stored) = stored {
            return Self::with_accepted(stored.iter().map(AsRef::as_ref));
        }
        if legacy_accepted {
            Self::with_accepted(legacy_recipients())
        } else {
            Self::new()
        }
    }
}

/// Maps a UI provider name to its brain vendor prefix (matching `BrainLaunch.provider(named:)`).
/// Unknown names fall back to `"openrouter"`.
pub fn provider_vendor(provider_name: &str) -> &'static str {
    if provider_name.eq_ignore_ascii_case("openrouter") {
        "openrouter"
    } else if provider_name.eq_ignore_ascii_case("openai") {
        "openai"
    } else if provider_name.eq_ignore_ascii_case("anthropic") {
        "anthropic"
    } else if provider_name.eq_ignore_ascii_case("gemini") {
        "gemini"
    } else if provider_name.eq_ignore_ascii_case("deepseek") {
        "deepseek"
    } else if provider_name.eq_ignore_ascii_case("local") {
        "ollama"
    } else if provider_name.eq_ignore_ascii_case("chatgpt plan") {
        "chatgpt"
    } else if provider_name.eq_ignore_ascii_case("demo") {
        "fake"
    } else {
        "openrouter"
    }
}

fn eq_ignore_ascii_case_any(s: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| s.eq_ignore_ascii_case(c))
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

/// The company that receives data for a brain vendor prefix; `None` when
/// nothing leaves the machine (a local model, the scripted Demo).
pub fn company(vendor: &str) -> Option<&'static str> {
    if vendor.eq_ignore_ascii_case("openrouter") {
        Some("OpenRouter")
    } else if eq_ignore_ascii_case_any(
        vendor,
        &[
            "openai",
            "openai-responses",
            "openai-realtime",
            "realtime",
            "openai-decisions",
            "decisions",
            "chatgpt",
            "codex",
        ],
    ) {
        Some("OpenAI")
    } else if eq_ignore_ascii_case_any(vendor, &["anthropic", "claude"]) {
        Some("Anthropic")
    } else if eq_ignore_ascii_case_any(
        vendor,
        &[
            "gemini",
            "google",
            "gemini-live",
            "gemini-duplex",
            "gemini-computer-use",
        ],
    ) {
        Some("Google")
    } else if vendor.eq_ignore_ascii_case("deepseek") {
        Some("DeepSeek")
    } else if eq_ignore_ascii_case_any(vendor, &["dashscope", "qwen", "qwen-omni"]) {
        Some("Alibaba Cloud")
    } else if vendor.eq_ignore_ascii_case("vercel") {
        Some("Vercel")
    } else if vendor.eq_ignore_ascii_case("groq") {
        Some("Groq")
    } else if eq_ignore_ascii_case_any(vendor, &["jev", "typesafe"]) {
        Some("TypeSafe")
    } else {
        None
    }
}

/// The company behind a routed model id (`google/gemini-3.1-flash-lite` on
/// OpenRouter -> `"Google"`); `None` when the prefix is unknown or absent.
pub fn model_company(model: &str) -> Option<&'static str> {
    let (prefix, _) = model.split_once('/')?;
    if prefix.eq_ignore_ascii_case("google") {
        Some("Google")
    } else if prefix.eq_ignore_ascii_case("openai") {
        Some("OpenAI")
    } else if prefix.eq_ignore_ascii_case("anthropic") {
        Some("Anthropic")
    } else if eq_ignore_ascii_case_any(prefix, &["meta-llama", "meta"]) {
        Some("Meta")
    } else if eq_ignore_ascii_case_any(prefix, &["mistralai", "mistral"]) {
        Some("Mistral")
    } else if prefix.eq_ignore_ascii_case("qwen") {
        Some("Alibaba Cloud")
    } else if eq_ignore_ascii_case_any(prefix, &["x-ai", "xai"]) {
        Some("xAI")
    } else if prefix.eq_ignore_ascii_case("deepseek") {
        Some("DeepSeek")
    } else if prefix.eq_ignore_ascii_case("moonshotai") {
        Some("Moonshot AI")
    } else if prefix.eq_ignore_ascii_case("z-ai") {
        Some("Zhipu AI")
    } else if prefix.eq_ignore_ascii_case("amazon") {
        Some("Amazon")
    } else if prefix.eq_ignore_ascii_case("microsoft") {
        Some("Microsoft")
    } else if prefix.eq_ignore_ascii_case("cohere") {
        Some("Cohere")
    } else {
        None
    }
}

/// The planner's recipient as people read it: `"OpenAI"`, or for a router that
/// passes the request on, `"OpenRouter (Google model)"`.
pub fn planner_name(provider: &str, model: Option<&str>) -> Option<String> {
    let co = company(provider_vendor(provider))?;
    if let Some(routed) = model.and_then(model_company)
        && routed != co
    {
        return Some(format!("{co} ({routed} model)"));
    }
    Some(co.to_string())
}

fn self_hosted_info(vendor: &str) -> Option<(&'static str, &'static str)> {
    if vendor.eq_ignore_ascii_case("ollama") {
        Some(("ollama", "Ollama"))
    } else if vendor.eq_ignore_ascii_case("lmstudio") {
        Some(("lmstudio", "LM Studio"))
    } else if vendor.eq_ignore_ascii_case("vllm") {
        Some(("vllm", "vLLM"))
    } else if vendor.eq_ignore_ascii_case("nemotron") {
        Some(("nemotron", "Nemotron"))
    } else if vendor.eq_ignore_ascii_case("openai-compatible") {
        Some(("openai-compatible", "model"))
    } else {
        None
    }
}

/// Extracts the host component from a URL string (scheme://[userinfo@]host[:port][/...]).
fn extract_url_host(raw: &str) -> Option<&str> {
    let (scheme, after_scheme) = raw.split_once("://")?;
    let mut scheme_chars = scheme.chars();
    if !scheme_chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        || !scheme_chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return None;
    }

    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() || authority.chars().any(char::is_whitespace) {
        return None;
    }

    // Drop optional userinfo (user:pass@).
    let hostport = authority
        .rsplit_once('@')
        .map_or(authority, |(_, rest)| rest);
    if hostport.is_empty() {
        return None;
    }

    if let Some(rest) = hostport.strip_prefix('[') {
        let (ipv6, tail) = rest.split_once(']')?;
        if ipv6.is_empty() {
            return None;
        }
        if !tail.is_empty() {
            let port = tail.strip_prefix(':')?;
            if !port.is_empty() && !port.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
        }
        return Some(ipv6);
    }

    let host = match hostport.split_once(':') {
        Some((h, port)) => {
            if !port.is_empty() && !port.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            h
        }
        None => hostport,
    };

    if host.is_empty() { None } else { Some(host) }
}

/// A self-hosted server off this machine (`"the vLLM server at gpu-box.lan"`);
/// `None` for no address (the brain's local default) or a loopback address.
pub fn remote_server(base_url: Option<&str>, label: &str) -> Option<String> {
    let raw = base_url?.trim();
    if raw.is_empty() {
        return None;
    }
    let Some(host) = extract_url_host(raw) else {
        return Some(format!("the {label} server at {raw}"));
    };
    if is_loopback(host) {
        None
    } else {
        Some(format!("the {label} server at {host}"))
    }
}

/// Who a brain spec sends data to (`session.created.provider`, `decider`, or
/// `stt`): `"OpenAI"`, `"OpenRouter (Google model)"`, `"the vLLM server at
/// gpu-box.lan"`. Returns `None` when it runs on this machine (an offline
/// check, a speech model the brain runs locally, or a loopback server). An
/// unknown vendor is named by its own id, never left out.
pub fn recipient<F>(spec: Option<&str>, base_url: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    recipient_inner(spec, &base_url)
}

fn recipient_inner(
    spec: Option<&str>,
    base_url: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    let raw = spec?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw == UNKNOWN_SPEECH_SPEC {
        return Some("an unknown speech-to-text service".to_string());
    }
    let (raw_vendor, raw_rest) = match raw.split_once(':') {
        Some((v, r)) => (v, r),
        None => (raw, ""),
    };
    let vendor = raw_vendor.trim();
    let rest = raw_rest.trim();

    if eq_ignore_ascii_case_any(vendor, OFFLINE_SPECS) {
        return None;
    }
    if vendor.eq_ignore_ascii_case("structured") {
        return recipient_inner(Some(rest), base_url);
    }
    if eq_ignore_ascii_case_any(vendor, &["jev", "typesafe"])
        && starts_with_ignore_ascii_case(rest, "openrouter:")
    {
        return Some("OpenRouter".to_string());
    }
    if let Some((canonical, label)) = self_hosted_info(vendor) {
        let url = base_url(canonical);
        return remote_server(url.as_deref(), label);
    }
    let Some(co) = company(vendor) else {
        return Some(vendor.to_ascii_lowercase());
    };
    if let Some(routed) = model_company(rest)
        && routed != co
    {
        return Some(format!("{co} ({routed} model)"));
    }
    Some(co.to_string())
}

/// Computes the deduplicated, ordered list of recipients for the given setup
/// with no self-hosted `base_url` resolver.
pub fn recipients(config: &RecipientConfig<'_>) -> Vec<String> {
    recipients_with_base_url(config, |_| None)
}

/// Computes the deduplicated, ordered list of recipients for the given setup,
/// using `base_url` to resolve addresses of self-hosted vendors reported in
/// `brain_specs`.
pub fn recipients_with_base_url<F>(config: &RecipientConfig<'_>, base_url: F) -> Vec<String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut out: Vec<String> = Vec::new();
    let mut add = |name: Option<String>| {
        if let Some(name) = name
            && !out.contains(&name)
        {
            out.push(name);
        }
    };

    add(planner_name(config.provider, config.model));
    if provider_vendor(config.provider) == "ollama" {
        add(local_server(config.local_base_url));
    }
    if !config.voice_local
        && let Some(vendor) = config
            .live_provider
            .and_then(|live| live.split(':').find(|s| !s.is_empty()))
    {
        add(company(vendor).map(str::to_string));
    }
    add(decider_company(config.decider).map(str::to_string));
    if config.openai_key {
        add(Some("OpenAI".to_string()));
    }
    for spec in config.brain_specs {
        add(recipient_inner(Some(spec), &base_url));
    }
    out
}

/// The company a decider (the safety check) sends the proposed action, task,
/// and newest frame to. Returns `None` for offline/self-hosted checkers and
/// for OpenAI Decisions (already covered by the OpenAI key).
pub fn decider_company(spec: Option<&str>) -> Option<&'static str> {
    let raw = spec?.trim();
    if raw.is_empty() {
        return None;
    }
    let (raw_vendor, rest) = match raw.split_once(':') {
        Some((v, r)) => (v, r),
        None => (raw, ""),
    };
    if eq_ignore_ascii_case_any(raw_vendor, &["gemini-decision", "gemini"]) {
        Some("Google")
    } else if eq_ignore_ascii_case_any(raw_vendor, &["jev", "typesafe"]) {
        if starts_with_ignore_ascii_case(rest, "openrouter:") {
            Some("OpenRouter")
        } else {
            Some("TypeSafe")
        }
    } else if raw_vendor.eq_ignore_ascii_case("structured") {
        let inner = rest.split(':').find(|s| !s.is_empty())?;
        if inner.eq_ignore_ascii_case("openai") {
            None
        } else {
            company(inner)
        }
    } else {
        None
    }
}

/// The decider the brain started by the app will use: `FREEFALL_DECIDER`, else
/// the top-level `decider` key in the brain's TOML config file.
pub fn decider_spec(env: &HashMap<String, String>, config_text: Option<&str>) -> Option<String> {
    if let Some(v) = env.get("FREEFALL_DECIDER")
        && !v.is_empty()
    {
        return Some(v.clone());
    }
    config_value("", "decider", config_text)
}

/// Reads one `key = "value"` entry from the brain's TOML config in `wanted`
/// section (`""` is top level); a dotted `section.key` at the top level counts
/// too.
pub fn config_value(wanted: &str, wanted_key: &str, config_text: Option<&str>) -> Option<String> {
    let text = config_text?;
    let mut section = "";

    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("");
        let t = line.trim();
        if t.starts_with('[') {
            section = t.trim_matches(|c| c == '[' || c == ']' || c == ' ');
            continue;
        }
        let Some((raw_key, raw_val)) = t.split_once('=') else {
            continue;
        };
        let trimmed_key = raw_key.trim();
        let key_matches = section == wanted
            && trimmed_key
                .bytes()
                .filter(|&b| b != b'"')
                .eq(wanted_key.bytes());
        let dotted_matches = section.is_empty()
            && if wanted.is_empty() {
                trimmed_key
                    .bytes()
                    .filter(|&b| b != b'"')
                    .eq(wanted_key.bytes())
            } else {
                trimmed_key.bytes().filter(|&b| b != b'"').eq(wanted
                    .bytes()
                    .chain(std::iter::once(b'.'))
                    .chain(wanted_key.bytes()))
            };
        if key_matches || dotted_matches {
            let value = raw_val.trim().trim_matches(|c| c == '"' || c == '\'');
            return if value.is_empty() {
                None
            } else {
                Some(value.to_string())
            };
        }
    }
    None
}

/// Returns `true` for `localhost` and loopback addresses (`127.0.0.0/8`, `::1`,
/// `0:0:0:0:0:0:0:1`), matching the rule the brain uses.
pub fn is_loopback(host: &str) -> bool {
    let h = host.trim_matches(|c| c == '[' || c == ']');
    if h.eq_ignore_ascii_case("localhost") || h == "::1" || h == "0:0:0:0:0:0:0:1" {
        return true;
    }
    let mut parts = h.split('.');
    parts.next() == Some("127")
        && (0..3).all(|_| parts.next().is_some_and(|p| p.parse::<u8>().is_ok()))
        && parts.next().is_none()
}

/// The Local (Ollama) model's server when it is not on this machine
/// (`"the Ollama server at gpu-box.lan"`); `None` for the default or loopback.
pub fn local_server(base_url: Option<&str>) -> Option<String> {
    remote_server(base_url, "Ollama")
}

/// The Ollama base URL the brain started by the app will use:
/// `FREEFALL_OLLAMA_BASE_URL`, else `ollama` under `[base_urls]` (or
/// `base_urls.ollama`) in the config file.
pub fn ollama_base_url(env: &HashMap<String, String>, config_text: Option<&str>) -> Option<String> {
    base_url("ollama", env, config_text)
}

/// A vendor's base URL as the brain reads it: `FREEFALL_<VENDOR>_BASE_URL`,
/// else `<vendor>` under `[base_urls]` (or `base_urls.<vendor>`) in the config
/// file.
pub fn base_url(
    vendor: &str,
    env: &HashMap<String, String>,
    config_text: Option<&str>,
) -> Option<String> {
    let mut name = String::with_capacity("FREEFALL_".len() + vendor.len() + "_BASE_URL".len());
    name.push_str("FREEFALL_");
    for ch in vendor.chars() {
        if ch == '-' {
            name.push('_');
        } else {
            name.push(ch.to_ascii_uppercase());
        }
    }
    name.push_str("_BASE_URL");
    if let Some(v) = env.get(&name)
        && !v.is_empty()
    {
        return Some(v.clone());
    }
    config_value("base_urls", vendor, config_text)
}

/// Formats a plain-English list: `"OpenAI"`, `"OpenAI and Google"`,
/// `"OpenRouter, Google and OpenAI"`.
pub fn list<S: AsRef<str>>(names: &[S]) -> String {
    match names.len() {
        0 => String::new(),
        1 => names[0].as_ref().to_string(),
        n => {
            let extra = (n - 2) * 2 + 5;
            let cap = names.iter().map(|s| s.as_ref().len()).sum::<usize>() + extra;
            let mut out = String::with_capacity(cap);
            for (i, name) in names[..n - 1].iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(name.as_ref());
            }
            out.push_str(" and ");
            out.push_str(names[n - 1].as_ref());
            out
        }
    }
}

/// The first-run screen text, shown once before any frame is sent.
pub fn first_run<S: AsRef<str>>(recipients: &[S], voice_local: bool, memory_on: bool) -> String {
    if recipients.is_empty() {
        let base = "Freefall reads your screen, your voice and the text of the app you are using on this Mac only, while it is running.";
        return if memory_on {
            format!("{base} {MEMORY_LOCAL}")
        } else {
            base.to_string()
        };
    }
    let names = list(recipients);
    let base = if voice_local {
        format!(
            "Freefall sends your screen and the text of the app you are using to {names}, while it is running. Your voice stays on this Mac."
        )
    } else {
        format!(
            "Freefall sends your screen, your voice and the text of the app you are using to {names}, while it is running."
        )
    };
    if memory_on {
        format!("{base} {MEMORY_SENT}")
    } else {
        base
    }
}

/// Setup-level first-run disclosure text. The Live model's company is named
/// only while `live_on` is `true`.
pub fn first_run_for_setup(config: &FirstRunConfig<'_>) -> String {
    let recs = recipients(&RecipientConfig {
        provider: config.provider,
        model: config.model,
        live_provider: if config.live_on {
            Some(config.live_provider)
        } else {
            None
        },
        openai_key: config.openai_key,
        local_base_url: config.local_base_url,
        voice_local: config.voice_local,
        decider: config.decider,
        brain_specs: &[],
    });
    first_run(&recs, config.voice_local, config.memory_on)
}

/// Who receives per-app notes: the planner only, or for the Local model its
/// remote server when not on loopback. `None` means they stay on this machine.
pub fn notes_recipient(
    provider: &str,
    model: Option<&str>,
    local_base_url: Option<&str>,
) -> Option<String> {
    if provider_vendor(provider) == "ollama" {
        return local_server(local_base_url);
    }
    planner_name(provider, model)
}

/// Per-app notes disclosure sentence (Settings > Privacy).
pub fn app_notes_line(recipient: Option<&str>) -> String {
    match recipient {
        None => "Notes for one app stay on this Mac: the model you picked runs here.".to_string(),
        Some(r) => format!(
            "Notes for one app go to {r} with requests while that app is the one Freefall works in or the one in front."
        ),
    }
}

/// Extra line shown when the disclosure is presented again for newly added
/// recipients.
pub fn new_recipients_line<S: AsRef<str>>(new_recipients: &[S]) -> Option<String> {
    if new_recipients.is_empty() {
        None
    } else {
        Some(format!(
            "New since you last agreed: {}.",
            list(new_recipients)
        ))
    }
}

/// Returns `true` only when the brain confirmed frames and app text stay local
/// (`screen_local == Some(true)`), neither Live nor cloud voice replies are
/// active, and the single listed recipient matches the speech-to-text service.
pub fn only_voice_leaves<S, F>(
    recipients: &[S],
    stt: Option<&str>,
    screen_local: Option<bool>,
    live: bool,
    cloud_replies: bool,
    base_url: F,
) -> bool
where
    S: AsRef<str>,
    F: Fn(&str) -> Option<String>,
{
    if screen_local != Some(true) || live || cloud_replies {
        return false;
    }
    let Some(speech) = recipient(stt, base_url) else {
        return false;
    };
    recipients.len() == 1 && recipients[0].as_ref() == speech
}

/// The menu-bar summary line (e.g. `"Screen → OpenAI"`, `"Safari → OpenAI"`,
/// `"Shared with OpenAI when you ask"`, `"Voice → OpenAI"`).
pub fn menu_bar_title<S: AsRef<str>>(
    capture: CaptureMode,
    target_app: Option<&str>,
    recipients: &[S],
    active: bool,
    voice_only: bool,
) -> String {
    let app = target_app.filter(|s| !s.is_empty());
    if capture == CaptureMode::App && app.is_none() {
        return "Private: no app picked".to_string();
    }
    if recipients.is_empty() {
        return "Stays on this Mac".to_string();
    }
    let comma_joined = |prefix: &str| {
        let sep = " → ";
        let extra = (recipients.len() - 1) * 2;
        let cap = prefix.len()
            + sep.len()
            + recipients.iter().map(|s| s.as_ref().len()).sum::<usize>()
            + extra;
        let mut out = String::with_capacity(cap);
        out.push_str(prefix);
        out.push_str(sep);
        for (i, r) in recipients.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(r.as_ref());
        }
        out
    };
    if voice_only {
        return if active {
            comma_joined("Voice")
        } else {
            format!("Voice shared with {} when you talk", list(recipients))
        };
    }
    if !active {
        return format!("Shared with {} when you ask", list(recipients));
    }
    let prefix = match capture {
        CaptureMode::Screen => "Screen",
        CaptureMode::App => app.unwrap_or(""),
    };
    comma_joined(prefix)
}

/// The indicator sentence for tooltips, popovers, and Settings: what is sent
/// and to whom, distinguishing active vs. idle states, Private mode, local
/// voice, and voice-only cloud speech-to-text.
pub fn indicator<S: AsRef<str>>(
    capture: CaptureMode,
    target_app: Option<&str>,
    recipients: &[S],
    active: bool,
    voice_local: bool,
    voice_only: bool,
) -> String {
    let stays = if voice_local { VOICE_STAYS } else { "" };
    match capture {
        CaptureMode::Screen => {
            if recipients.is_empty() {
                return "Your screen, voice and app text stay on this Mac".to_string();
            }
            let names = list(recipients);
            if voice_only {
                return if active {
                    format!(
                        "Sending your voice to {names}; your screen and app text stay on this Mac"
                    )
                } else {
                    format!(
                        "Your voice is shared with {names} when you talk; your screen and app text stay on this Mac"
                    )
                };
            }
            if voice_local {
                return if active {
                    format!("Sending your screen and app text to {names}{stays}")
                } else {
                    format!("Shared with {names} when you ask: your screen and app text{stays}")
                };
            }
            if active {
                format!("Sending your screen, voice and app text to {names}")
            } else {
                format!("Shared with {names} when you ask: your screen, voice and app text")
            }
        }
        CaptureMode::App => {
            let Some(app) = target_app.filter(|s| !s.is_empty()) else {
                return "Private mode: pick an app to share in Settings".to_string();
            };
            if recipients.is_empty() {
                return format!("Private: only {app}, and it stays on this Mac");
            }
            let names = list(recipients);
            if voice_only {
                return if active {
                    format!(
                        "Private: only {app}, and it stays on this Mac; sending your voice to {names}"
                    )
                } else {
                    format!(
                        "Private: only {app}, and it stays on this Mac; your voice is shared with {names} when you talk"
                    )
                };
            }
            if active {
                format!("Private: sending only {app} to {names}{stays}")
            } else {
                format!("Private: {app} only, shared with {names} when you ask{stays}")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn first_run_text_names_the_provider() {
        assert_eq!(
            first_run(&["OpenAI"], false, false),
            "Freefall sends your screen, your voice and the text of the app you are using to OpenAI, while it is running."
        );
        assert_eq!(
            first_run(&["OpenRouter", "Google", "OpenAI"], false, false),
            "Freefall sends your screen, your voice and the text of the app you are using to OpenRouter, Google and OpenAI, while it is running."
        );
        assert!(first_run::<&str>(&[], false, false).contains("on this Mac only"));
    }

    #[test]
    fn voice_that_stays_local_is_not_listed_as_sent() {
        assert_eq!(
            first_run(&["OpenAI"], true, false),
            "Freefall sends your screen and the text of the app you are using to OpenAI, while it is running. Your voice stays on this Mac."
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                live_provider: Some("gemini-live:gemini-4-live"),
                openai_key: true,
                voice_local: true,
                ..Default::default()
            }),
            vec!["Anthropic", "OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                live_provider: Some("gemini-live:gemini-4-live"),
                openai_key: true,
                ..Default::default()
            }),
            vec!["Anthropic", "Google", "OpenAI"]
        );
        assert_eq!(
            indicator(CaptureMode::Screen, None, &["OpenAI"], true, true, false),
            "Sending your screen and app text to OpenAI; your voice stays on this Mac"
        );
        assert_eq!(
            indicator(
                CaptureMode::App,
                Some("Safari"),
                &["OpenAI"],
                false,
                true,
                false
            ),
            "Private: Safari only, shared with OpenAI when you ask; your voice stays on this Mac"
        );
        assert!(
            !indicator(CaptureMode::Screen, None, &["OpenAI"], true, true, false)
                .contains("voice and")
        );
    }

    #[test]
    fn local_voice_works_with_consent_and_named_companies() {
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                openai_key: true,
                voice_local: true,
                ..Default::default()
            }),
            vec!["Anthropic", "OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenAI",
                model: Some("gpt-6-luna"),
                voice_local: true,
                ..Default::default()
            }),
            vec!["OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Local",
                live_provider: Some("gemini-live:x"),
                local_base_url: Some("http://gpu-box.lan:11434/v1"),
                voice_local: true,
                ..Default::default()
            }),
            vec!["the Ollama server at gpu-box.lan"]
        );

        let mut consent = Consent::new();
        let local = recipients(&RecipientConfig {
            provider: "Anthropic",
            live_provider: Some("gemini-live:x"),
            voice_local: true,
            ..Default::default()
        });
        consent.accept(&local);
        assert!(consent.covers(&local));

        let cloud = recipients(&RecipientConfig {
            provider: "Anthropic",
            live_provider: Some("gemini-live:x"),
            ..Default::default()
        });
        assert!(!consent.covers(&cloud));
        assert_eq!(consent.unaccepted(&cloud), vec!["Google"]);

        assert_eq!(
            first_run_for_setup(&FirstRunConfig {
                provider: "Anthropic",
                live_provider: "gemini-live:x",
                live_on: true,
                voice_local: true,
                ..Default::default()
            }),
            "Freefall sends your screen and the text of the app you are using to Anthropic, while it is running. Your voice stays on this Mac."
        );
        let cloud_text = first_run_for_setup(&FirstRunConfig {
            provider: "Anthropic",
            live_provider: "gemini-live:x",
            live_on: true,
            ..Default::default()
        });
        assert!(cloud_text.contains("to Anthropic and Google"));
    }

    #[test]
    fn local_voice_and_memory_both_show() {
        let both = first_run(&["OpenAI"], true, true);
        assert_eq!(
            both,
            format!(
                "Freefall sends your screen and the text of the app you are using to OpenAI, while it is running. Your voice stays on this Mac. {MEMORY_SENT}"
            )
        );
        assert!(!both.contains("your voice and"));

        assert_eq!(
            first_run_for_setup(&FirstRunConfig {
                provider: "Anthropic",
                live_provider: "gemini-live:x",
                live_on: true,
                voice_local: true,
                memory_on: true,
                ..Default::default()
            }),
            format!(
                "Freefall sends your screen and the text of the app you are using to Anthropic, while it is running. Your voice stays on this Mac. {MEMORY_SENT}"
            )
        );
    }

    #[test]
    fn first_run_mentions_memory_only_when_on() {
        let off = first_run(&["OpenAI"], false, false);
        let on = first_run(&["OpenAI"], false, true);
        assert!(!off.contains("Memory"));
        assert_eq!(on, format!("{off} {MEMORY_SENT}"));
        assert!(on.contains("recent tasks and stated preferences") && on.contains("~/.freefall"));

        let local = first_run::<&str>(&[], false, true);
        assert!(local.ends_with(MEMORY_LOCAL));
        assert!(local.contains("stay on this Mac"));
    }

    #[test]
    fn recipients_are_every_company_that_gets_data() {
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenAI",
                live_provider: Some("openai-realtime:gpt-realtime"),
                openai_key: true,
                ..Default::default()
            }),
            vec!["OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenRouter",
                live_provider: Some("gemini-live:gemini-4-live"),
                openai_key: true,
                ..Default::default()
            }),
            vec!["OpenRouter", "Google", "OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                ..Default::default()
            }),
            vec!["Anthropic"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "DeepSeek",
                model: Some("deepseek-flash"),
                ..Default::default()
            }),
            vec!["DeepSeek"]
        );
        let local_recs = recipients(&RecipientConfig {
            provider: "Local",
            ..Default::default()
        });
        assert!(local_recs.is_empty());
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Demo",
                openai_key: true,
                ..Default::default()
            }),
            vec!["OpenAI"]
        );
        assert_eq!(list(&["A", "B"]), "A and B");
        assert_eq!(list::<&str>(&[]), "");
        assert_eq!(list(&["Only"]), "Only");
    }

    #[test]
    fn first_run_names_live_model_only_while_live_is_on() {
        let demo_live_off = first_run_for_setup(&FirstRunConfig {
            provider: "Demo",
            model: Some("demo"),
            live_provider: "gemini-live:gemini-4-live",
            live_on: false,
            ..Default::default()
        });
        assert!(!demo_live_off.contains("Google") && demo_live_off.contains("on this Mac only"));
        let demo_live_on = first_run_for_setup(&FirstRunConfig {
            provider: "Demo",
            model: Some("demo"),
            live_provider: "gemini-live:gemini-4-live",
            live_on: true,
            ..Default::default()
        });
        assert!(demo_live_on.contains("to Google,"));
        assert_eq!(
            first_run_for_setup(&FirstRunConfig {
                provider: "OpenAI",
                model: Some("gpt-6-luna"),
                live_provider: "gemini-live:gemini-4-live",
                live_on: false,
                openai_key: true,
                ..Default::default()
            }),
            "Freefall sends your screen, your voice and the text of the app you are using to OpenAI, while it is running."
        );
        let anthropic_live = first_run_for_setup(&FirstRunConfig {
            provider: "Anthropic",
            live_provider: "gemini-live:gemini-4-live",
            live_on: true,
            ..Default::default()
        });
        assert!(anthropic_live.contains("to Anthropic and Google,"));
    }

    #[test]
    fn chatgpt_plan_names_openai_without_a_key() {
        assert_eq!(company("chatgpt"), Some("OpenAI"));
        assert_eq!(company("codex"), Some("OpenAI"));
        let recs = recipients(&RecipientConfig {
            provider: CHATGPT_PLAN_PROVIDER,
            ..Default::default()
        });
        assert_eq!(recs, vec!["OpenAI"]);
        assert_eq!(
            first_run_for_setup(&FirstRunConfig {
                provider: CHATGPT_PLAN_PROVIDER,
                live_provider: "gemini-live:gemini-4-live",
                live_on: false,
                ..Default::default()
            }),
            "Freefall sends your screen, your voice and the text of the app you are using to OpenAI, while it is running."
        );
        assert_eq!(
            menu_bar_title(CaptureMode::Screen, None, &recs, true, false),
            "Screen → OpenAI"
        );
    }

    #[test]
    fn switching_to_deepseek_asks_again_and_names_it() {
        let mut consent = Consent::new();
        consent.accept(&recipients(&RecipientConfig {
            provider: "OpenAI",
            openai_key: true,
            ..Default::default()
        }));
        let deepseek = recipients(&RecipientConfig {
            provider: "DeepSeek",
            model: Some("deepseek-flash"),
            ..Default::default()
        });
        assert_eq!(deepseek, vec!["DeepSeek"]);
        assert!(!consent.covers(&deepseek));
        assert_eq!(consent.unaccepted(&deepseek), vec!["DeepSeek"]);
        assert_eq!(
            new_recipients_line(&consent.unaccepted(&deepseek)),
            Some("New since you last agreed: DeepSeek.".to_string())
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "DeepSeek",
                openai_key: true,
                ..Default::default()
            }),
            vec!["DeepSeek", "OpenAI"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenRouter",
                model: Some("deepseek/deepseek-chat"),
                ..Default::default()
            }),
            vec!["OpenRouter (DeepSeek model)"]
        );
    }

    #[test]
    fn live_on_adds_google_and_asks() {
        let mut consent = Consent::new();
        let live_off = recipients(&RecipientConfig {
            provider: "OpenAI",
            ..Default::default()
        });
        let live_on = recipients(&RecipientConfig {
            provider: "OpenAI",
            live_provider: Some("gemini-live:gemini-4-live"),
            ..Default::default()
        });
        assert!(!consent.covers(&live_off));
        consent.accept(&live_off);
        assert!(consent.covers(&live_off));
        assert!(!consent.covers(&live_on));
        assert_eq!(consent.unaccepted(&live_on), vec!["Google"]);
        assert_eq!(
            new_recipients_line(&consent.unaccepted(&live_on)),
            Some("New since you last agreed: Google.".to_string())
        );
        consent.accept(&live_on);
        assert!(consent.covers(&live_on) && consent.covers(&live_off));
        assert_eq!(new_recipients_line::<&str>(&[]), None);

        let mut demo = Consent::new();
        let demo_off = recipients(&RecipientConfig {
            provider: "Demo",
            ..Default::default()
        });
        assert!(demo_off.is_empty() && !demo.covers(&demo_off));
        demo.accept(&demo_off);
        assert!(demo.covers(&demo_off));
        assert!(!demo.covers(&recipients(&RecipientConfig {
            provider: "Demo",
            live_provider: Some("gemini-live:gemini-4-live"),
            ..Default::default()
        })));
    }

    #[test]
    fn switching_back_to_an_accepted_company_does_not_ask() {
        let mut consent = Consent::new();
        let open_ai = recipients(&RecipientConfig {
            provider: "OpenAI",
            ..Default::default()
        });
        let anthropic = recipients(&RecipientConfig {
            provider: "Anthropic",
            ..Default::default()
        });
        consent.accept(&open_ai);
        assert!(!consent.covers(&anthropic));
        assert_eq!(consent.unaccepted(&anthropic), vec!["Anthropic"]);
        consent.accept(&anthropic);
        assert!(consent.covers(&open_ai));
        assert!(consent.covers(&anthropic));
        assert_eq!(
            consent.stored(),
            Some(vec!["Anthropic".to_string(), "OpenAI".to_string()])
        );
    }

    #[test]
    fn demo_to_openai_asks() {
        let mut consent = Consent::new();
        consent.accept(&recipients(&RecipientConfig {
            provider: "Demo",
            ..Default::default()
        }));
        let open_ai = recipients(&RecipientConfig {
            provider: "OpenAI",
            model: Some("gpt-6-luna"),
            ..Default::default()
        });
        assert!(!consent.covers(&open_ai));
        assert_eq!(consent.unaccepted(&open_ai), vec!["OpenAI"]);
        assert!(!consent.covers(&recipients(&RecipientConfig {
            provider: "Demo",
            openai_key: true,
            ..Default::default()
        })));
    }

    #[test]
    fn non_loopback_ollama_is_not_this_mac() {
        let local_recs = recipients(&RecipientConfig {
            provider: "Local",
            ..Default::default()
        });
        assert!(local_recs.is_empty());
        for url in [
            "http://localhost:11434/v1",
            "http://127.0.0.1:11434/v1",
            "http://[::1]:11434/v1",
        ] {
            assert!(
                recipients(&RecipientConfig {
                    provider: "Local",
                    local_base_url: Some(url),
                    ..Default::default()
                })
                .is_empty(),
                "expected loopback for {url}"
            );
        }

        let remote = recipients(&RecipientConfig {
            provider: "Local",
            local_base_url: Some("https://gpu-box.example.net/v1"),
            ..Default::default()
        });
        assert_eq!(remote, vec!["the Ollama server at gpu-box.example.net"]);
        let remote_text = first_run(&remote, false, false);
        assert!(remote_text.contains("to the Ollama server at gpu-box.example.net,"));
        assert!(!remote_text.contains("this Mac"));
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Local",
                local_base_url: Some("http://192.168.1.20:11434/v1"),
                ..Default::default()
            }),
            vec!["the Ollama server at 192.168.1.20"]
        );
        assert!(!is_loopback("127.example.com") && is_loopback("127.0.0.2"));
        assert!(is_loopback("[::1]") && is_loopback("0:0:0:0:0:0:0:1"));

        let mut consent = Consent::new();
        consent.accept::<&str>(&[]);
        assert!(!consent.covers(&remote));

        let toml = "provider = \"ollama:x\"\n[base_urls]\nollama = \"http://gpu-box.example.net:11434/v1\" # remote\n";
        assert_eq!(
            ollama_base_url(&HashMap::new(), Some(toml)),
            Some("http://gpu-box.example.net:11434/v1".to_string())
        );
        assert_eq!(
            ollama_base_url(
                &env_map(&[("FREEFALL_OLLAMA_BASE_URL", "http://10.0.0.5/v1")]),
                Some(toml)
            ),
            Some("http://10.0.0.5/v1".to_string())
        );
        assert_eq!(
            ollama_base_url(&HashMap::new(), Some("base_urls.ollama = 'http://h/v1'\n")),
            Some("http://h/v1".to_string())
        );
        assert_eq!(
            ollama_base_url(&HashMap::new(), Some("[base_urls]\nopenai = \"x\"\n")),
            None
        );
        assert_eq!(ollama_base_url(&HashMap::new(), None), None);
    }

    #[test]
    fn consent_loads_the_set_or_migrates_the_old_flag() {
        assert_eq!(
            Consent::load(Some(&["OpenAI"]), true, || vec!["X".to_string()]).stored(),
            Some(vec!["OpenAI".to_string()])
        );
        let migrated = Consent::load::<&str, _>(None, true, || vec!["OpenAI".to_string()]);
        assert!(migrated.covers(&["OpenAI"]));
        assert!(!migrated.covers(&["OpenAI", "Google"]));
        assert!(
            Consent::load::<&str, _>(None, false, || vec!["OpenAI".to_string()])
                .accepted()
                .is_none()
        );
        assert!(Consent::load(Some(&[] as &[&str]), false, Vec::new).covers::<&str>(&[]));
    }

    #[test]
    fn routed_models_name_the_models_company() {
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenRouter",
                model: Some("google/gemini-3.1-flash-lite"),
                ..Default::default()
            }),
            vec!["OpenRouter (Google model)"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenRouter",
                model: Some("anthropic/claude-haiku-5.5"),
                live_provider: Some("gemini-live:gemini-4-live"),
                openai_key: true,
                ..Default::default()
            }),
            vec!["OpenRouter (Anthropic model)", "Google", "OpenAI"]
        );
        assert_eq!(
            planner_name("OpenRouter", Some("someone-new/model")),
            Some("OpenRouter".to_string())
        );
        assert_eq!(
            planner_name("OpenAI", Some("gpt-6-luna")),
            Some("OpenAI".to_string())
        );
        assert_eq!(planner_name("Local", Some("qwen/qwen2.5vl")), None);
        assert_eq!(
            first_run(&["OpenRouter (Google model)", "OpenAI"], false, false),
            "Freefall sends your screen, your voice and the text of the app you are using to OpenRouter (Google model) and OpenAI, while it is running."
        );
    }

    #[test]
    fn idle_indicator_says_shared_when_you_ask() {
        assert_eq!(
            menu_bar_title(CaptureMode::Screen, None, &["OpenAI"], false, false),
            "Shared with OpenAI when you ask"
        );
        assert_eq!(
            menu_bar_title(
                CaptureMode::App,
                Some("Safari"),
                &["OpenAI", "Google"],
                false,
                false
            ),
            "Shared with OpenAI and Google when you ask"
        );
        assert!(
            indicator(CaptureMode::Screen, None, &["OpenAI"], false, false, false)
                .starts_with("Shared with OpenAI when you ask")
        );
        assert!(
            !indicator(CaptureMode::Screen, None, &["OpenAI"], false, false, false)
                .contains("Sending")
        );
        assert_eq!(
            menu_bar_title(CaptureMode::App, None, &["OpenAI"], true, false),
            "Private: no app picked"
        );
        assert_eq!(
            menu_bar_title::<&str>(CaptureMode::Screen, None, &[], true, false),
            "Stays on this Mac"
        );
    }

    #[test]
    fn indicator_says_what_and_to_whom() {
        assert_eq!(
            indicator(CaptureMode::Screen, None, &["OpenAI"], true, false, false),
            "Sending your screen, voice and app text to OpenAI"
        );
        assert_eq!(
            indicator(
                CaptureMode::App,
                Some("Safari"),
                &["OpenAI", "Google"],
                true,
                false,
                false
            ),
            "Private: sending only Safari to OpenAI and Google"
        );
        assert!(
            indicator(CaptureMode::App, None, &["OpenAI"], true, false, false)
                .contains("pick an app")
        );
        assert_eq!(
            indicator::<&str>(CaptureMode::Screen, None, &[], true, false, false),
            "Your screen, voice and app text stay on this Mac"
        );
        assert_eq!(
            menu_bar_title(
                CaptureMode::Screen,
                None,
                &["OpenAI", "Google"],
                true,
                false
            ),
            "Screen → OpenAI, Google"
        );
        assert_eq!(
            menu_bar_title(CaptureMode::App, Some("Safari"), &["OpenAI"], true, false),
            "Safari → OpenAI"
        );
    }

    #[test]
    fn cloud_speech_to_text_alone_names_the_voice() {
        assert_eq!(
            menu_bar_title(CaptureMode::Screen, None, &["OpenAI"], true, true),
            "Voice → OpenAI"
        );
        assert_eq!(
            menu_bar_title(CaptureMode::Screen, None, &["OpenAI"], false, true),
            "Voice shared with OpenAI when you talk"
        );
        assert_eq!(
            indicator(CaptureMode::Screen, None, &["OpenAI"], true, false, true),
            "Sending your voice to OpenAI; your screen and app text stay on this Mac"
        );
        assert_eq!(
            indicator(CaptureMode::Screen, None, &["OpenAI"], false, false, true),
            "Your voice is shared with OpenAI when you talk; your screen and app text stay on this Mac"
        );
        assert_eq!(
            indicator(
                CaptureMode::App,
                Some("Safari"),
                &["OpenAI"],
                true,
                false,
                true
            ),
            "Private: only Safari, and it stays on this Mac; sending your voice to OpenAI"
        );
        assert_eq!(
            indicator(
                CaptureMode::App,
                Some("Safari"),
                &["OpenAI"],
                false,
                false,
                true
            ),
            "Private: only Safari, and it stays on this Mac; your voice is shared with OpenAI when you talk"
        );
        assert_eq!(
            menu_bar_title(CaptureMode::App, None, &["OpenAI"], true, true),
            "Private: no app picked"
        );
    }

    #[test]
    fn voice_only_needs_the_brains_word_and_nothing_else_going_out() {
        let stt = Some("openai:gpt-4o-mini-transcribe");
        assert!(only_voice_leaves(
            &["OpenAI"],
            stt,
            Some(true),
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves(
            &["OpenAI"],
            stt,
            None,
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves(
            &["OpenAI"],
            stt,
            Some(false),
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves(
            &["OpenAI"],
            stt,
            Some(true),
            true,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves(
            &["OpenAI"],
            stt,
            Some(true),
            false,
            true,
            |_| None
        ));
        assert!(!only_voice_leaves(
            &["Anthropic", "OpenAI"],
            stt,
            Some(true),
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves::<&str, _>(
            &[],
            None,
            Some(true),
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves::<&str, _>(
            &[],
            Some("off"),
            Some(true),
            false,
            false,
            |_| None
        ));
        assert!(!only_voice_leaves::<&str, _>(
            &[],
            Some("whisper-local"),
            Some(true),
            false,
            false,
            |_| None
        ));
    }

    #[test]
    fn what_the_connected_brain_reports_is_named() {
        let r = |specs: &[&str], open_ai_key: bool| {
            recipients(&RecipientConfig {
                provider: "Local",
                openai_key: open_ai_key,
                brain_specs: specs,
                ..Default::default()
            })
        };
        assert!(r(&["ollama:qwen2.5vl:7b", "local", "off"], false).is_empty());
        let local_speech = r(
            &[
                "ollama:qwen2.5vl:7b",
                "heuristic",
                "whisper-local",
                "parakeet:v3",
            ],
            false,
        );
        assert!(local_speech.is_empty());
        assert_eq!(
            r(
                &[
                    "ollama:qwen2.5vl:7b",
                    "openai:gpt-6-luna",
                    "openai:gpt-4o-mini-transcribe"
                ],
                false
            ),
            vec!["OpenAI"]
        );
        assert_eq!(
            r(&["anthropic:claude-sonnet-5", "openai:gpt-6-luna"], false),
            vec!["Anthropic", "OpenAI"]
        );
        assert_eq!(
            r(&["structured:openrouter:google/gemini-2.5-flash"], false),
            vec!["OpenRouter (Google model)"]
        );
        assert_eq!(
            r(&["jev:openrouter:typesafe/jev-1.14"], false),
            vec!["OpenRouter"]
        );
        assert_eq!(r(&["jev"], false), vec!["TypeSafe"]);
        assert_eq!(r(&["groq:whisper-large-v3"], false), vec!["Groq"]);
        assert_eq!(r(&["someco:model"], false), vec!["someco"]);
        assert_eq!(
            r(&[UNKNOWN_SPEECH_SPEC], false),
            vec!["an unknown speech-to-text service"]
        );
        assert!(r(&["nemotron"], false).is_empty());
        let loopback_nemotron = recipients_with_base_url(
            &RecipientConfig {
                provider: "Local",
                brain_specs: &["nemotron"],
                ..Default::default()
            },
            |_| Some("http://127.0.0.1:8000/v1".to_string()),
        );
        assert!(loopback_nemotron.is_empty());
        assert_eq!(
            recipients_with_base_url(
                &RecipientConfig {
                    provider: "Local",
                    brain_specs: &["nemotron"],
                    ..Default::default()
                },
                |_| Some("http://gpu-box.lan:8000/v1".to_string()),
            ),
            vec!["the Nemotron server at gpu-box.lan"]
        );
        assert_eq!(r(&["openai:gpt-6-luna"], true), vec!["OpenAI"]);

        assert_eq!(
            recipients(&RecipientConfig {
                provider: "OpenRouter",
                model: Some("google/gemini-3.1-flash-lite"),
                brain_specs: &["openrouter:google/gemini-3.1-flash-lite", "local"],
                ..Default::default()
            }),
            vec!["OpenRouter (Google model)"]
        );
        assert_eq!(
            recipients_with_base_url(
                &RecipientConfig {
                    provider: "Local",
                    local_base_url: Some("http://gpu-box.lan:11434"),
                    brain_specs: &["ollama:qwen2.5vl:7b"],
                    ..Default::default()
                },
                |_| Some("http://gpu-box.lan:11434".to_string()),
            ),
            vec!["the Ollama server at gpu-box.lan"]
        );
    }

    #[test]
    fn gemini_decider_names_google() {
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                decider: Some("gemini-decision:gemini-decision-2"),
                ..Default::default()
            }),
            vec!["Anthropic", "Google"]
        );
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Gemini",
                openai_key: true,
                decider: Some("gemini-decision"),
                ..Default::default()
            }),
            vec!["Google", "OpenAI"]
        );
        let gemini_decider_text = first_run_for_setup(&FirstRunConfig {
            provider: "Anthropic",
            live_provider: "gemini-live:gemini-4-live",
            live_on: false,
            decider: Some("gemini-decision"),
            ..Default::default()
        });
        assert!(gemini_decider_text.contains("to Anthropic and Google"));
        assert_eq!(
            decider_company(Some("structured:gemini:gemini-3.1-flash-lite")),
            Some("Google")
        );
        assert_eq!(
            decider_company(Some("gemini:gemini-decision-2")),
            Some("Google")
        );
        assert_eq!(decider_company(Some("jev")), Some("TypeSafe"));
        assert_eq!(
            decider_company(Some("jev:openrouter:typesafe/jev-1.14")),
            Some("OpenRouter")
        );
        for spec in [
            "openai:gpt-6-luna",
            "structured:openai:gpt-6-luna",
            "local",
            "nemotron",
            "fake",
            "",
            "  ",
        ] {
            assert_eq!(decider_company(Some(spec)), None, "spec={spec}");
        }
        assert_eq!(
            recipients(&RecipientConfig {
                provider: "Anthropic",
                decider: Some("openai:gpt-6-luna"),
                ..Default::default()
            }),
            vec!["Anthropic"]
        );
        let consent = Consent::with_accepted(["Anthropic"]);
        assert!(!consent.covers(&recipients(&RecipientConfig {
            provider: "Anthropic",
            decider: Some("gemini-decision"),
            ..Default::default()
        })));
    }

    #[test]
    fn decider_spec_comes_from_env_then_config() {
        let toml = "provider = \"anthropic:claude-haiku-5-5\"\ndecider = \"gemini-decision:gemini-decision-2\"  # safety check\n[base_urls]\ndecider = \"x\"\n";
        assert_eq!(
            decider_spec(&HashMap::new(), Some(toml)),
            Some("gemini-decision:gemini-decision-2".to_string())
        );
        assert_eq!(
            decider_spec(&env_map(&[("FREEFALL_DECIDER", "local")]), Some(toml)),
            Some("local".to_string())
        );
        assert_eq!(
            decider_spec(&HashMap::new(), Some("[base_urls]\ndecider = \"x\"\n")),
            None
        );
        assert_eq!(decider_spec(&HashMap::new(), None), None);
        assert_eq!(
            base_url(
                "ollama",
                &HashMap::new(),
                Some("[base_urls]\nollama = \"http://gpu:11434/v1\"\n")
            ),
            Some("http://gpu:11434/v1".to_string())
        );
        assert_eq!(
            base_url(
                "ollama",
                &HashMap::new(),
                Some("base_urls.ollama = \"http://a/v1\"\n")
            ),
            Some("http://a/v1".to_string())
        );
        assert_eq!(
            base_url(
                "openai-compatible",
                &env_map(&[("FREEFALL_OPENAI_COMPATIBLE_BASE_URL", "https://llm.lan/v1")]),
                None
            ),
            Some("https://llm.lan/v1".to_string())
        );
    }

    #[test]
    fn on_device_speech_and_app_notes_wording() {
        assert!(ON_DEVICE_SPEECH.contains("Apple's speech recognition does it on this Mac"));
        assert!(ON_DEVICE_SPEECH.contains("Nothing is sent"));
        let openai_recs = recipients(&RecipientConfig {
            provider: "OpenAI",
            openai_key: true,
            ..Default::default()
        });
        assert!(!openai_recs.contains(&"Apple".to_string()));

        assert_eq!(notes_recipient("Local", None, None), None);
        assert_eq!(
            notes_recipient("Local", None, Some("http://gpu-box.lan:11434/v1")),
            Some("the Ollama server at gpu-box.lan".to_string())
        );
        assert_eq!(
            notes_recipient("OpenRouter", Some("google/gemini-3.1-flash-lite"), None),
            Some("OpenRouter (Google model)".to_string())
        );
        assert_eq!(
            app_notes_line(None),
            "Notes for one app stay on this Mac: the model you picked runs here."
        );
        assert_eq!(
            app_notes_line(Some("OpenAI")),
            "Notes for one app go to OpenAI with requests while that app is the one Freefall works in or the one in front."
        );
    }
}
