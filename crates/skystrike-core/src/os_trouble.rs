//! Plain-English error classification and recovery sheet mapping (clean-room port of `opensky/app/trouble.js`).

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Canonical message shown when Google rejects an API key or Live session due to user region.
pub const UNAVAILABLE_HERE: &str = "Gemini isn’t available in your location. Choose another AI.";

/// Wait duration (in seconds) advertised when an action times out awaiting confirmation.
pub const UNANSWERED_TIMEOUT_SECS: u32 = 24;

/// Host operating system category used to phrase local-machine references (`this PC`, `this Mac`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    #[default]
    Windows,
    MacOs,
    Other,
}

impl Platform {
    /// Returns the host platform for the current compilation target.
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Other
        }
    }

    /// Parses Node/Electron `process.platform` identifiers (`"win32"`, `"darwin"`, etc.).
    pub fn from_id(id: &str) -> Self {
        match id.trim().to_ascii_lowercase().as_str() {
            "win32" | "windows" => Self::Windows,
            "darwin" | "macos" => Self::MacOs,
            _ => Self::Other,
        }
    }

    /// Returns the English noun phrase for this machine (`"this PC"`, `"this Mac"`, or `"this computer"`).
    pub const fn computer_phrase(self) -> &'static str {
        match self {
            Self::Windows => "this PC",
            Self::MacOs => "this Mac",
            Self::Other => "this computer",
        }
    }
}

/// Classification produced by [`kind`] for a provider, runtime, or desktop error message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TroubleKind {
    VoiceModel,
    Microphone,
    Access,
    Protected,
    SignedOut,
    Outdated,
    Limit,
    Key,
    Offline,
    Vision,
    SlowModel,
    Server,
    Failed,
    Unusable,
    Impossible,
    Unseen,
    Missing,
    OnDevice,
    Other,
}

impl TroubleKind {
    /// Returns the camelCase wire identifier matching OpenSky's sheet `id`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VoiceModel => "voiceModel",
            Self::Microphone => "microphone",
            Self::Access => "access",
            Self::Protected => "protected",
            Self::SignedOut => "signedOut",
            Self::Outdated => "outdated",
            Self::Limit => "limit",
            Self::Key => "key",
            Self::Offline => "offline",
            Self::Vision => "vision",
            Self::SlowModel => "slowModel",
            Self::Server => "server",
            Self::Failed => "failed",
            Self::Unusable => "unusable",
            Self::Impossible => "impossible",
            Self::Unseen => "unseen",
            Self::Missing => "missing",
            Self::OnDevice => "onDevice",
            Self::Other => "other",
        }
    }
}

/// Full set of notice sheet identifiers returned by [`trouble`], [`unanswered`], and [`unsure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum NoticeId {
    VoiceModel,
    Microphone,
    Access,
    Protected,
    SignedOut,
    Outdated,
    Limit,
    Key,
    Offline,
    Vision,
    SlowModel,
    Server,
    Failed,
    Unusable,
    Impossible,
    Unseen,
    Missing,
    OnDevice,
    Other,
    Timeout,
    Cancelled,
    Unsure,
}

impl NoticeId {
    /// Returns the camelCase identifier for this notice sheet.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VoiceModel => "voiceModel",
            Self::Microphone => "microphone",
            Self::Access => "access",
            Self::Protected => "protected",
            Self::SignedOut => "signedOut",
            Self::Outdated => "outdated",
            Self::Limit => "limit",
            Self::Key => "key",
            Self::Offline => "offline",
            Self::Vision => "vision",
            Self::SlowModel => "slowModel",
            Self::Server => "server",
            Self::Failed => "failed",
            Self::Unusable => "unusable",
            Self::Impossible => "impossible",
            Self::Unseen => "unseen",
            Self::Missing => "missing",
            Self::OnDevice => "onDevice",
            Self::Other => "other",
            Self::Timeout => "timeout",
            Self::Cancelled => "cancelled",
            Self::Unsure => "unsure",
        }
    }
}

impl From<TroubleKind> for NoticeId {
    fn from(value: TroubleKind) -> Self {
        match value {
            TroubleKind::VoiceModel => Self::VoiceModel,
            TroubleKind::Microphone => Self::Microphone,
            TroubleKind::Access => Self::Access,
            TroubleKind::Protected => Self::Protected,
            TroubleKind::SignedOut => Self::SignedOut,
            TroubleKind::Outdated => Self::Outdated,
            TroubleKind::Limit => Self::Limit,
            TroubleKind::Key => Self::Key,
            TroubleKind::Offline => Self::Offline,
            TroubleKind::Vision => Self::Vision,
            TroubleKind::SlowModel => Self::SlowModel,
            TroubleKind::Server => Self::Server,
            TroubleKind::Failed => Self::Failed,
            TroubleKind::Unusable => Self::Unusable,
            TroubleKind::Impossible => Self::Impossible,
            TroubleKind::Unseen => Self::Unseen,
            TroubleKind::Missing => Self::Missing,
            TroubleKind::OnDevice => Self::OnDevice,
            TroubleKind::Other => Self::Other,
        }
    }
}

/// Recovery action dispatched by the UI when a sheet button is clicked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SheetAction {
    #[serde(rename = "dismiss")]
    Dismiss,
    #[serde(rename = "retry")]
    Retry,
    #[serde(rename = "setup:ai")]
    SetupAi,
    #[serde(rename = "settings")]
    Settings,
    #[serde(rename = "mic")]
    Mic,
    #[serde(rename = "setup:access")]
    SetupAccess,
    #[serde(rename = "carry")]
    Carry,
    #[serde(rename = "setup:chatgpt")]
    SetupChatGpt,
    #[serde(rename = "setup:key")]
    SetupKey,
    #[serde(rename = "setup:local")]
    SetupLocal,
}

impl SheetAction {
    /// Returns the OpenSky main-process action string (`"dismiss"`, `"setup:ai"`, etc.).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dismiss => "dismiss",
            Self::Retry => "retry",
            Self::SetupAi => "setup:ai",
            Self::Settings => "settings",
            Self::Mic => "mic",
            Self::SetupAccess => "setup:access",
            Self::Carry => "carry",
            Self::SetupChatGpt => "setup:chatgpt",
            Self::SetupKey => "setup:key",
            Self::SetupLocal => "setup:local",
        }
    }
}

/// Button rendered on the left or right side of a notice sheet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SheetButton {
    pub label: String,
    pub act: SheetAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<String>,
}

impl SheetButton {
    fn new(label: impl Into<String>, act: SheetAction) -> Self {
        Self {
            label: label.into(),
            act,
            page: None,
        }
    }

    fn with_page(label: impl Into<String>, act: SheetAction, page: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            act,
            page: Some(page.into()),
        }
    }
}

/// Plain-English notice sheet with title, guidance text, and up to two action buttons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TroubleSheet {
    pub id: NoticeId,
    pub title: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<SheetButton>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<SheetButton>,
}

/// Context passed to [`trouble`] / [`trouble_with`] describing the active connection and host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TroubleContext<'a> {
    pub connection: &'a str,
    pub platform: Platform,
    /// Untranslated error message used for classification when `message` was already localized.
    pub original: Option<&'a str>,
}

impl<'a> TroubleContext<'a> {
    /// Creates a context using the current compilation platform and no separate `original` string.
    pub const fn new(connection: &'a str) -> Self {
        Self {
            connection,
            platform: Platform::current(),
            original: None,
        }
    }

    /// Creates a context with an explicit platform.
    pub const fn with_platform(connection: &'a str, platform: Platform) -> Self {
        Self {
            connection,
            platform,
            original: None,
        }
    }

    /// Sets the untranslated original message used for [`kind`] classification.
    pub const fn with_original(mut self, original: &'a str) -> Self {
        self.original = Some(original);
        self
    }
}

struct TroublePatterns {
    google_location: Regex,
    unusable: Regex,
    impossible: Regex,
    unseen: Regex,
    silent: Regex,
    microphone: Regex,
    chatgpt_limit: Regex,
    api_key: Regex,
    network: Regex,
    limit: Regex,
    whisper_or_voice: Regex,
    download: Regex,
    connectivity: Regex,
    slow_model: Regex,
    local_server: Regex,
}

fn patterns() -> &'static TroublePatterns {
    static PATS: OnceLock<TroublePatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static trouble regex-automata pattern");
        TroublePatterns {
            google_location: rx(r"(?i)^User location is not supported for the API use\.?$"),
            unusable: rx(
                r"^(?:Invalid (?:region|position|text|response from|tool arguments|(?:local )?model response|OpenAI Realtime response|(?:Gemini Live|Realtime) tool call)|Unsupported tool request|Unknown tool|Expected 1–\d+ actions|A pointing request can only|The model (?:sent an invalid response|stream failed|response (?:ended early|was too large))|No (?:answer|response) from|Missing local model response|The local model (?:didn’t return valid JSON|stopped before finishing))",
            ),
            impossible: rx(
                r"^(?:Unsupported (?:action|app|shortcut)|Invalid scroll amount|Record 1–15 seconds)",
            ),
            unseen: rx(
                r"^(?:Missing (?:Gemini Live screen frame|screen image)|No screen image from the desktop|Expected a PNG screenshot|(?:Gemini Live|MiniCPM) needs a|Cannot check the current screen)",
            ),
            silent: rx(
                r"^(?:Gemini Live (?:stopped|timed out|refused|is temporarily)|OpenAI Realtime (?:refused|is temporarily)|Codex (?:disconnected|timed out)|.+ returned 5\d\d\.$)",
            ),
            microphone: rx(r"(?i)microphone"),
            chatgpt_limit: rx(r"(?i)(?:usage limit|rate limit|quota|limit reached)"),
            api_key: rx(r"(?i)(?:API key|provider key|\bsk-)"),
            network: rx(r"(?i)network"),
            limit: rx(r"(?i)(?:rate limit|quota|more credits|usage limit)"),
            whisper_or_voice: rx(r"(?i)(?:whisper|^Voice (?:couldn’t start|stopped))"),
            download: rx(r"(?i)download"),
            connectivity: rx(
                r"(?i)(?:network|DNS|could not (?:reach|resolve)|timed out|refused|disconnected|lost the connection|fetch failed|connection failed)",
            ),
            slow_model: rx(
                r"^The local model took more than (?:\{seconds\}|\d+) seconds to reply\. Try a smaller model or a shorter request\.$",
            ),
            local_server: rx(r"(?i)(?:Start Ollama|local (?:API|server|model)|Ollama)"),
        }
    })
}

/// Pre-initializes the static `regex-automata` pattern table so runtime error mapping has zero cold-start jitter.
pub fn warmup_trouble_patterns() {
    let _ = patterns();
}

/// Maps a connection identifier to its user-facing service name (matching `opensky/app/ai.js`).
pub fn service_name(connection: &str) -> &'static str {
    match connection {
        "chatgpt" => "ChatGPT",
        "custom" => "Your server",
        "ollama" => "Ollama",
        "studio" => "MonstarX Studio",
        "minicpm" => "MiniCPM",
        "here" => "On-device AI",
        "openai" | "api" => "OpenAI",
        "gemini" | "google" => "Google",
        "openrouter" | "routerlive" => "OpenRouter",
        "vercel" => "Vercel",
        "deepseek" => "DeepSeek",
        "trustedrouter" => "TrustedRouter",
        _ => "ChatGPT",
    }
}

/// Replaces arbitrary Google location-block text with [`UNAVAILABLE_HERE`] so raw provider prose is never shown.
pub fn google_location_error(reason: &str) -> Option<&'static str> {
    if patterns().google_location.is_match(reason.trim()) {
        Some(UNAVAILABLE_HERE)
    } else {
        None
    }
}

/// Classifies a raw error message and connection id into a [`TroubleKind`] recovery bucket.
pub fn kind(message: &str, connection: &str) -> TroubleKind {
    let pats = patterns();
    if pats.unusable.is_match(message) {
        return TroubleKind::Unusable;
    }
    if pats.impossible.is_match(message) {
        return TroubleKind::Impossible;
    }
    if pats.unseen.is_match(message) {
        return TroubleKind::Unseen;
    }
    if pats.silent.is_match(message) {
        return TroubleKind::Failed;
    }
    // It took the request. Without a connection, that ends sooner.
    if message.starts_with("{provider} timed out") && connection != "custom" {
        return TroubleKind::Failed;
    }
    if pats.microphone.is_match(message) {
        return TroubleKind::Microphone;
    }
    if message.contains("Accessibility in Settings") {
        return TroubleKind::Access;
    }
    if message.contains("Windows blocked input") {
        return TroubleKind::Protected;
    }
    if connection == "chatgpt" {
        if message.starts_with("This ChatGPT model can’t hear you.") {
            return TroubleKind::VoiceModel;
        }
        if message.starts_with("This model needs a newer Codex") {
            return TroubleKind::Outdated;
        }
        if message.contains("Sign in with ChatGPT")
            || message.contains("Codex CLI")
            || message.contains("launch Codex")
        {
            return TroubleKind::SignedOut;
        }
        if pats.chatgpt_limit.is_match(message) {
            return TroubleKind::Limit;
        }
    }
    // Its advice names the network too, but the server did answer.
    if message.contains("server certificate") {
        return TroubleKind::Other;
    }
    if pats.api_key.is_match(message) && !pats.network.is_match(message) {
        return TroubleKind::Key;
    }
    if pats.limit.is_match(message) {
        return TroubleKind::Limit;
    }
    // Speech has a program of its own, whichever AI answers. Its messages say what to do.
    if pats.whisper_or_voice.is_match(message) {
        return TroubleKind::Other;
    }
    if connection == "here" && pats.download.is_match(message) {
        return TroubleKind::Missing;
    }
    if pats.connectivity.is_match(message) {
        if connection == "here" {
            return TroubleKind::OnDevice;
        }
        return match connection {
            "custom" | "ollama" | "studio" | "minicpm" => TroubleKind::Server,
            _ => TroubleKind::Offline,
        };
    }
    if connection == "here" {
        return if message.contains("couldn’t start") || message.contains("server") {
            TroubleKind::OnDevice
        } else {
            TroubleKind::Other
        };
    }
    // Keep model-specific advice separate from a failure to reach the server.
    // For translated timeouts the original template still has {seconds}.
    if connection == "ollama" && message == "Choose an installed Ollama model with vision support."
    {
        return TroubleKind::Vision;
    }
    if matches!(connection, "ollama" | "studio") && pats.slow_model.is_match(message) {
        return TroubleKind::SlowModel;
    }
    if pats.local_server.is_match(message) {
        return TroubleKind::Server;
    }
    TroubleKind::Other
}

/// Default English template substitution for `{key}` placeholders.
fn interpolate(template: &str, vars: &[(&str, &str)]) -> String {
    if vars.is_empty() || !template.contains('{') {
        return template.to_owned();
    }
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('}') {
            let key = &after_open[..close];
            if let Some((_, val)) = vars.iter().find(|(k, _)| *k == key) {
                out.push_str(val);
            } else {
                out.push('{');
                out.push_str(key);
                out.push('}');
            }
            rest = &after_open[close + 1..];
        } else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

#[derive(Clone, Copy)]
enum ButtonSpec {
    Dismiss(&'static str),
    Retry,
    Another,
    Custom(&'static str, SheetAction, Option<&'static str>),
}

impl ButtonSpec {
    fn build<F>(self, tr: &mut F) -> SheetButton
    where
        F: FnMut(&str, &[(&str, &str)]) -> String,
    {
        match self {
            Self::Dismiss(label) => SheetButton::new(tr(label, &[]), SheetAction::Dismiss),
            Self::Retry => SheetButton::new(tr("Try again", &[]), SheetAction::Retry),
            Self::Another => SheetButton::new(tr("Use another AI", &[]), SheetAction::SetupAi),
            Self::Custom(label, act, Some(page)) => {
                SheetButton::with_page(tr(label, &[]), act, page)
            }
            Self::Custom(label, act, None) => SheetButton::new(tr(label, &[]), act),
        }
    }
}

struct PageSpec<'a> {
    title: &'static str,
    text: &'a str,
    left: ButtonSpec,
    right: ButtonSpec,
}

/// Maps an error message and connection context into a plain-English [`TroubleSheet`] with recovery buttons.
pub fn trouble(message: &str, ctx: &TroubleContext<'_>) -> TroubleSheet {
    trouble_with(message, ctx, interpolate)
}

/// Maps an error message into a [`TroubleSheet`] using a caller-provided translation callback `tr(template, vars)`.
pub fn trouble_with<F>(message: &str, ctx: &TroubleContext<'_>, mut tr: F) -> TroubleSheet
where
    F: FnMut(&str, &[(&str, &str)]) -> String,
{
    let original = ctx.original.unwrap_or(message);
    let own = ctx.connection == "custom";
    let base_service = service_name(ctx.connection);
    let service = if own {
        tr(base_service, &[])
    } else {
        base_service.to_owned()
    };
    let computer = tr(ctx.platform.computer_phrase(), &[]);
    let id = kind(original, ctx.connection);

    let spec = match id {
        TroubleKind::VoiceModel => PageSpec {
            title: "Voice couldn’t start",
            text: original,
            left: ButtonSpec::Dismiss("Type instead"),
            right: ButtonSpec::Custom("Settings", SheetAction::Settings, Some("voice")),
        },
        TroubleKind::Microphone => PageSpec {
            title: "Opensky can’t hear you",
            text: "Check that the microphone is on and that Opensky may use it. You can still type.",
            left: ButtonSpec::Dismiss("Type instead"),
            right: ButtonSpec::Custom("Turn on", SheetAction::Mic, None),
        },
        TroubleKind::Access => PageSpec {
            title: "Opensky isn’t allowed to click",
            text: "Turn on “Click and type” and Opensky will finish this for you.",
            left: ButtonSpec::Dismiss("Not now"),
            right: ButtonSpec::Custom("Turn on", SheetAction::SetupAccess, None),
        },
        TroubleKind::Protected => PageSpec {
            title: "Windows blocked this step",
            text: "This can happen in apps running as administrator. Check the result and finish this step before you carry on.",
            left: ButtonSpec::Dismiss("Stop"),
            right: ButtonSpec::Custom("Carry on", SheetAction::Carry, None),
        },
        TroubleKind::SignedOut => PageSpec {
            title: "ChatGPT needs you to sign in",
            text: "Sign in to carry on. Your settings are still here.",
            left: ButtonSpec::Dismiss("Not now"),
            right: ButtonSpec::Custom("Sign in", SheetAction::SetupChatGpt, None),
        },
        TroubleKind::Outdated => PageSpec {
            title: "ChatGPT needs a newer connector",
            text: "The one on {computer} is too old for this model. Opensky adds its own and leaves yours as it is.",
            left: ButtonSpec::Dismiss("Not now"),
            right: ButtonSpec::Custom("Add it", SheetAction::SetupChatGpt, None),
        },
        TroubleKind::Limit => PageSpec {
            title: if own {
                "Your server reached its limit"
            } else {
                "You’ve reached your {service} limit"
            },
            text: if ctx.connection == "chatgpt" {
                "It comes back when your plan resets. Quick commands still work."
            } else if own {
                "Check your credit there, or try again soon. Quick commands still work."
            } else {
                "Check your credit with {service}, or try again soon. Quick commands still work."
            },
            left: ButtonSpec::Dismiss("OK"),
            right: ButtonSpec::Another,
        },
        TroubleKind::Key => PageSpec {
            title: "{service} didn’t accept your key",
            text: "It may have been deleted or replaced. Paste a new one to carry on.",
            left: ButtonSpec::Dismiss("Not now"),
            right: ButtonSpec::Custom("Paste a new key", SheetAction::SetupKey, None),
        },
        TroubleKind::Offline => PageSpec {
            title: "Can’t reach {service}",
            text: "Check your internet connection. Quick commands like “Scroll down” still work.",
            left: ButtonSpec::Dismiss("OK"),
            right: ButtonSpec::Retry,
        },
        TroubleKind::Vision => PageSpec {
            title: "That didn’t work",
            text: original,
            left: ButtonSpec::Dismiss("OK"),
            right: ButtonSpec::Another,
        },
        TroubleKind::SlowModel => PageSpec {
            title: "Your server isn’t answering",
            text: message,
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Server => PageSpec {
            title: "Your server isn’t answering",
            text: if matches!(ctx.connection, "ollama" | "studio" | "minicpm") {
                "Check that {service} is open on {computer}."
            } else {
                "Check that it’s on and on the same network as {computer}."
            },
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Failed => PageSpec {
            title: "That didn’t work",
            text: "{service} isn’t answering. Try again soon.",
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Unusable => PageSpec {
            title: "That didn’t work",
            text: "The AI sent something Opensky can’t use. Try again, or use another AI.",
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Impossible => PageSpec {
            title: "That didn’t work",
            text: "Opensky can’t do one of these steps. Say it another way, or use another AI.",
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Unseen => PageSpec {
            title: "That didn’t work",
            text: "Opensky couldn’t see the screen.",
            left: ButtonSpec::Dismiss("OK"),
            right: ButtonSpec::Retry,
        },
        TroubleKind::Missing => PageSpec {
            title: "The model isn’t here yet",
            text: "The download needs to finish first. Quick commands already work.",
            left: ButtonSpec::Another,
            right: ButtonSpec::Custom("Open the download", SheetAction::SetupLocal, None),
        },
        TroubleKind::OnDevice => PageSpec {
            title: "The model on {computer} stopped",
            text: "Closing other large apps can help. Quick commands still work.",
            left: ButtonSpec::Another,
            right: ButtonSpec::Retry,
        },
        TroubleKind::Other => PageSpec {
            title: "That didn’t work",
            text: message,
            left: ButtonSpec::Dismiss("OK"),
            right: if ctx.connection == "gemini" && original == UNAVAILABLE_HERE {
                ButtonSpec::Another
            } else {
                ButtonSpec::Retry
            },
        },
    };

    let vars = [
        ("service", service.as_str()),
        ("computer", computer.as_str()),
    ];
    TroubleSheet {
        id: id.into(),
        title: tr(spec.title, &vars),
        text: if id == TroubleKind::Other {
            tr(message, &[])
        } else {
            tr(spec.text, &vars)
        },
        left: Some(spec.left.build(&mut tr)),
        right: Some(spec.right.build(&mut tr)),
    }
}

/// Builds a notice sheet when a guarded/confirmed action goes unanswered (`why == "timeout"`) or is cancelled.
pub fn unanswered(why: &str, effect: Option<&str>) -> TroubleSheet {
    unanswered_with(why, effect, interpolate)
}

/// Localized variant of [`unanswered`] using a caller-provided translation callback.
pub fn unanswered_with<F>(why: &str, effect: Option<&str>, mut tr: F) -> TroubleSheet
where
    F: FnMut(&str, &[(&str, &str)]) -> String,
{
    let timeout = why == "timeout";
    let stopped_title = match effect {
        Some("send") => "Not sent",
        Some("pay") => "Not paid",
        Some("delete") => "Nothing deleted",
        Some("move") => "Nothing moved",
        Some("record") => "Not recorded",
        Some("run") => "Not run",
        _ => "Stopped",
    };

    TroubleSheet {
        id: if timeout {
            NoticeId::Timeout
        } else {
            NoticeId::Cancelled
        },
        title: tr(
            if timeout {
                "No answer, so Opensky stopped"
            } else {
                stopped_title
            },
            &[],
        ),
        text: tr(
            if timeout {
                "Opensky waits 24 seconds, then cancels to be safe."
            } else {
                "Everything is still as it was, in case you cancelled by accident."
            },
            &[],
        ),
        left: Some(SheetButton::new(tr("Discard", &[]), SheetAction::Dismiss)),
        right: Some(SheetButton::new(
            tr(if timeout { "Ask me again" } else { "Try again" }, &[]),
            SheetAction::Carry,
        )),
    }
}

/// Builds a verification-uncertainty sheet (`"Did that work?"`) after an unconfirmed action.
pub fn unsure(reason: Option<&str>, can_look: bool) -> TroubleSheet {
    unsure_with(reason, can_look, interpolate)
}

/// Localized variant of [`unsure`] using a caller-provided translation callback.
pub fn unsure_with<F>(reason: Option<&str>, can_look: bool, mut tr: F) -> TroubleSheet
where
    F: FnMut(&str, &[(&str, &str)]) -> String,
{
    let advice = match reason {
        Some("scroll") => {
            "I couldn’t confirm the scroll. Check whether you reached the edge or move the pointer over the list."
        }
        Some("type") => {
            "Check the text in the field before typing again. I couldn’t confirm it appeared."
        }
        Some("press") => "Check which field has the keyboard before pressing the key again.",
        Some("state") => {
            "The control didn’t confirm its new state. Check it before clicking again."
        }
        Some("open") => "Check whether the app opened behind another window.",
        _ => "Opensky couldn’t confirm the result. It stopped to avoid a second click.",
    };

    let (left, right) = if can_look {
        (
            Some(SheetButton::new(tr("Stop", &[]), SheetAction::Dismiss)),
            Some(SheetButton::new(tr("Look again", &[]), SheetAction::Carry)),
        )
    } else {
        (
            None,
            Some(SheetButton::new(tr("OK", &[]), SheetAction::Dismiss)),
        )
    };

    TroubleSheet {
        id: NoticeId::Unsure,
        title: tr("Did that work?", &[]),
        text: tr(advice, &[]),
        left,
        right,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn google_location_error_matches_exact_reason_only() {
        assert_eq!(
            google_location_error("  User location is not supported for the API use.  "),
            Some(UNAVAILABLE_HERE)
        );
        assert_eq!(
            google_location_error("user location is not supported for the api use"),
            Some(UNAVAILABLE_HERE)
        );
        assert_eq!(
            google_location_error("User location is not supported for the API use. Extra details"),
            None
        );
        assert_eq!(google_location_error("Quota exceeded"), None);
    }

    #[test]
    fn service_name_matches_opensky_ai_table() {
        assert_eq!(service_name("chatgpt"), "ChatGPT");
        assert_eq!(service_name("custom"), "Your server");
        assert_eq!(service_name("ollama"), "Ollama");
        assert_eq!(service_name("studio"), "MonstarX Studio");
        assert_eq!(service_name("minicpm"), "MiniCPM");
        assert_eq!(service_name("here"), "On-device AI");
        assert_eq!(service_name("openai"), "OpenAI");
        assert_eq!(service_name("api"), "OpenAI");
        assert_eq!(service_name("gemini"), "Google");
        assert_eq!(service_name("google"), "Google");
        assert_eq!(service_name("openrouter"), "OpenRouter");
        assert_eq!(service_name("routerlive"), "OpenRouter");
        assert_eq!(service_name("vercel"), "Vercel");
        assert_eq!(service_name("deepseek"), "DeepSeek");
        assert_eq!(service_name("trustedrouter"), "TrustedRouter");
        assert_eq!(service_name("unknown-id"), "ChatGPT");
    }

    #[test]
    fn classifies_unusable_impossible_unseen_and_failed() {
        warmup_trouble_patterns();

        assert_eq!(
            kind("Invalid Gemini Live tool call: missing args", "gemini"),
            TroubleKind::Unusable
        );
        assert_eq!(
            kind("Expected 1–6 actions", "openai"),
            TroubleKind::Unusable
        );
        assert_eq!(
            kind("The local model didn’t return valid JSON", "ollama"),
            TroubleKind::Unusable
        );
        assert_eq!(
            kind("Unsupported shortcut: ctrl+alt+del", "openai"),
            TroubleKind::Impossible
        );
        assert_eq!(
            kind("Record 1–15 seconds", "openai"),
            TroubleKind::Impossible
        );
        assert_eq!(
            kind("No screen image from the desktop", "openai"),
            TroubleKind::Unseen
        );
        assert_eq!(
            kind("Gemini Live timed out waiting for turn", "gemini"),
            TroubleKind::Failed
        );
        assert_eq!(kind("OpenAI returned 503.", "openai"), TroubleKind::Failed);
        assert_eq!(kind("{provider} timed out", "openai"), TroubleKind::Failed);
        assert_eq!(kind("{provider} timed out", "custom"), TroubleKind::Server);
    }

    #[test]
    fn classifies_device_access_protected_and_chatgpt_states() {
        assert_eq!(
            kind("No microphone input detected", "openai"),
            TroubleKind::Microphone
        );
        assert_eq!(
            kind("Enable Accessibility in Settings to continue", "openai"),
            TroubleKind::Access
        );
        assert_eq!(
            kind("Windows blocked input to an elevated window", "openai"),
            TroubleKind::Protected
        );
        assert_eq!(
            kind(
                "This ChatGPT model can’t hear you. Use another voice.",
                "chatgpt"
            ),
            TroubleKind::VoiceModel
        );
        assert_eq!(
            kind("This model needs a newer Codex version.", "chatgpt"),
            TroubleKind::Outdated
        );
        assert_eq!(
            kind("Please Sign in with ChatGPT to continue.", "chatgpt"),
            TroubleKind::SignedOut
        );
        assert_eq!(kind("Weekly limit reached", "chatgpt"), TroubleKind::Limit);
        assert_eq!(kind("Weekly limit reached", "openai"), TroubleKind::Other);
    }

    #[test]
    fn classifies_keys_limits_network_and_local_models() {
        assert_eq!(
            kind("Invalid server certificate on custom host", "custom"),
            TroubleKind::Other
        );
        assert_eq!(
            kind("API key not valid (sk-proj-...)", "openai"),
            TroubleKind::Key
        );
        assert_eq!(
            kind("Check your network and API key", "openai"),
            TroubleKind::Offline
        );
        assert_eq!(
            kind("Insufficient quota / more credits needed", "openrouter"),
            TroubleKind::Limit
        );
        assert_eq!(
            kind("Voice couldn’t start on whisper backend", "openai"),
            TroubleKind::Other
        );
        assert_eq!(
            kind("Model download in progress", "here"),
            TroubleKind::Missing
        );
        assert_eq!(
            kind("Local server refused connection", "here"),
            TroubleKind::OnDevice
        );
        assert_eq!(
            kind("Local server couldn’t start", "here"),
            TroubleKind::OnDevice
        );
        assert_eq!(
            kind("Unexpected local runtime note", "here"),
            TroubleKind::Other
        );
        assert_eq!(kind("Connection timed out", "ollama"), TroubleKind::Server);
        assert_eq!(kind("Connection timed out", "openai"), TroubleKind::Offline);
        assert_eq!(
            kind(
                "Choose an installed Ollama model with vision support.",
                "ollama"
            ),
            TroubleKind::Vision
        );
        assert_eq!(
            kind(
                "The local model took more than 45 seconds to reply. Try a smaller model or a shorter request.",
                "studio"
            ),
            TroubleKind::SlowModel
        );
        assert_eq!(
            kind("Start Ollama and try again.", "ollama"),
            TroubleKind::Server
        );
    }

    #[test]
    fn trouble_builds_expected_sheets_and_buttons() {
        let ctx_win = TroubleContext::with_platform("chatgpt", Platform::Windows);
        let outdated = trouble("This model needs a newer Codex", &ctx_win);
        assert_eq!(outdated.id, NoticeId::Outdated);
        assert_eq!(outdated.title, "ChatGPT needs a newer connector");
        assert_eq!(
            outdated.text,
            "The one on this PC is too old for this model. Opensky adds its own and leaves yours as it is."
        );
        assert_eq!(
            outdated.right,
            Some(SheetButton::new("Add it", SheetAction::SetupChatGpt))
        );

        let voice = trouble_with(
            "translated voice msg",
            &TroubleContext::with_platform("chatgpt", Platform::MacOs)
                .with_original("This ChatGPT model can’t hear you. Switch modes."),
            interpolate,
        );
        assert_eq!(voice.id, NoticeId::VoiceModel);
        assert_eq!(
            voice.text,
            "This ChatGPT model can’t hear you. Switch modes."
        );
        assert_eq!(
            voice.right,
            Some(SheetButton::with_page(
                "Settings",
                SheetAction::Settings,
                "voice"
            ))
        );

        let gemini_geo = trouble(
            UNAVAILABLE_HERE,
            &TroubleContext::with_platform("gemini", Platform::Windows),
        );
        assert_eq!(gemini_geo.id, NoticeId::Other);
        assert_eq!(
            gemini_geo.right,
            Some(SheetButton::new("Use another AI", SheetAction::SetupAi))
        );

        let custom_limit = trouble(
            "Rate limit exceeded",
            &TroubleContext::with_platform("custom", Platform::Other),
        );
        assert_eq!(custom_limit.id, NoticeId::Limit);
        assert_eq!(custom_limit.title, "Your server reached its limit");
        assert_eq!(
            custom_limit.text,
            "Check your credit there, or try again soon. Quick commands still work."
        );

        let ollama_server = trouble(
            "Start Ollama first",
            &TroubleContext::with_platform("ollama", Platform::MacOs),
        );
        assert_eq!(ollama_server.id, NoticeId::Server);
        assert_eq!(ollama_server.text, "Check that Ollama is open on this Mac.");

        let custom_server = trouble(
            "Connection refused",
            &TroubleContext::with_platform("custom", Platform::Other),
        );
        assert_eq!(custom_server.id, NoticeId::Server);
        assert_eq!(
            custom_server.text,
            "Check that it’s on and on the same network as this computer."
        );
    }

    #[test]
    fn unanswered_and_unsure_sheets_match_contract() {
        let timed_out = unanswered("timeout", Some("send"));
        assert_eq!(timed_out.id, NoticeId::Timeout);
        assert_eq!(timed_out.title, "No answer, so Opensky stopped");
        assert_eq!(
            timed_out.text,
            "Opensky waits 24 seconds, then cancels to be safe."
        );
        assert_eq!(
            timed_out.left,
            Some(SheetButton::new("Discard", SheetAction::Dismiss))
        );
        assert_eq!(
            timed_out.right,
            Some(SheetButton::new("Ask me again", SheetAction::Carry))
        );

        let cancelled_pay = unanswered("stop", Some("pay"));
        assert_eq!(cancelled_pay.id, NoticeId::Cancelled);
        assert_eq!(cancelled_pay.title, "Not paid");
        assert_eq!(
            cancelled_pay.right,
            Some(SheetButton::new("Try again", SheetAction::Carry))
        );

        let cancelled_other = unanswered("cancel", None);
        assert_eq!(cancelled_other.title, "Stopped");

        let unsure_scroll = unsure(Some("scroll"), true);
        assert_eq!(unsure_scroll.id, NoticeId::Unsure);
        assert_eq!(unsure_scroll.title, "Did that work?");
        assert_eq!(
            unsure_scroll.text,
            "I couldn’t confirm the scroll. Check whether you reached the edge or move the pointer over the list."
        );
        assert_eq!(
            unsure_scroll.left,
            Some(SheetButton::new("Stop", SheetAction::Dismiss))
        );
        assert_eq!(
            unsure_scroll.right,
            Some(SheetButton::new("Look again", SheetAction::Carry))
        );

        let unsure_blocked = unsure(None, false);
        assert_eq!(unsure_blocked.left, None);
        assert_eq!(
            unsure_blocked.right,
            Some(SheetButton::new("OK", SheetAction::Dismiss))
        );
    }

    #[test]
    fn trouble_with_translates_custom_service_only_and_preserves_other_message() {
        let sheet = trouble_with(
            "Localized failure text",
            &TroubleContext::with_platform("custom", Platform::Windows)
                .with_original("network error"),
            |text, vars| {
                let rendered = interpolate(text, vars);
                format!("[TR]{rendered}")
            },
        );
        assert_eq!(sheet.id, NoticeId::Server);
        assert_eq!(
            sheet.text,
            "[TR]Check that it’s on and on the same network as [TR]this PC."
        );

        let other = trouble_with(
            "Pre-translated message",
            &TroubleContext::with_platform("openai", Platform::Windows),
            |text, vars| format!("[TR]{}", interpolate(text, vars)),
        );
        assert_eq!(other.id, NoticeId::Other);
        assert_eq!(other.text, "[TR]Pre-translated message");
    }
}
