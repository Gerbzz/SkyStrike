//! Pure-Rust clean-room port of `opensky/app/settings.js`.
//!
//! Models Opensky's in-bar Settings view-model, navigation stack, scroll
//! restoration, access-check lifecycle, shortcut key-capture state machine,
//! search filters for models/languages, and leave/refresh guards without
//! depending on DOM or Electron runtime APIs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum length accepted for user instructions (`textarea[maxlength=3000]`).
pub const MAX_INSTRUCTIONS_LEN: usize = 3000;

/// Maximum number of model search results shown at once.
pub const MAX_MODEL_RESULTS: usize = 60;

/// Errors produced when validating or navigating Settings state.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SettingsError {
    /// The requested setting key is unknown or its value was rejected.
    #[error("That setting couldn’t be changed.")]
    InvalidOption,
    /// The requested page identifier does not exist.
    #[error("Unknown settings page: {0}")]
    UnknownPage(String),
}

/// Host operating system category matching Electron's `process.platform`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// macOS (`"darwin"`).
    Darwin,
    /// Windows (`"win32"`).
    #[default]
    Win32,
    /// Linux (`"linux"`).
    Linux,
    /// Any other platform identifier.
    Other,
}

impl Platform {
    /// Parses a Node/Electron `process.platform` string.
    #[must_use]
    pub fn from_id(id: &str) -> Self {
        let id = id.trim();
        if id.eq_ignore_ascii_case("darwin") || id.eq_ignore_ascii_case("macos") {
            Self::Darwin
        } else if id.eq_ignore_ascii_case("win32") || id.eq_ignore_ascii_case("windows") {
            Self::Win32
        } else if id.eq_ignore_ascii_case("linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }

    /// Returns the canonical platform identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Darwin => "darwin",
            Self::Win32 => "win32",
            Self::Linux => "linux",
            Self::Other => "other",
        }
    }

    /// Returns `"this Mac"`, `"this PC"`, or `"this computer"`.
    #[must_use]
    pub const fn computer_phrase(self) -> &'static str {
        match self {
            Self::Darwin => "this Mac",
            Self::Win32 => "this PC",
            Self::Linux | Self::Other => "this computer",
        }
    }

    /// Returns the pair of shell locations offered by "Show Opensky in".
    #[must_use]
    pub const fn presence_places(self) -> (&'static str, &'static str) {
        match self {
            Self::Darwin => ("Menu bar", "Dock"),
            Self::Win32 | Self::Linux | Self::Other => ("Tray", "Taskbar"),
        }
    }
}

/// Where spoken audio is transcribed or processed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HearingMode {
    /// Speech is transcribed locally on the device.
    #[default]
    Here,
    /// Audio is streamed directly to the AI provider.
    Ai,
}

/// Confirmation level before Opensky performs actions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewMode {
    /// Ask only before consequential actions.
    #[default]
    Matters,
    /// Ask before every click and keystroke.
    All,
    /// Act without asking for confirmation.
    Never,
}

impl ReviewMode {
    /// Returns the wire/config string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Matters => "matters",
            Self::All => "all",
            Self::Never => "never",
        }
    }

    /// Parses a wire/config value, falling back to `None` when unrecognized.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "matters" => Some(Self::Matters),
            "all" => Some(Self::All),
            "never" => Some(Self::Never),
            _ => None,
        }
    }

    /// Returns the short summary displayed on the main Settings page (`askNames`).
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Matters => "Moving, sending, buying, deleting",
            Self::All => "Every click and keystroke",
            Self::Never => "Never asks",
        }
    }
}

/// Where Opensky displays its desktop icon (`"bar"`, `"dock"`, or `"both"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShowPlace {
    /// Menu bar (macOS) or system tray (Windows).
    Bar,
    /// Dock (macOS) or taskbar (Windows).
    Dock,
    /// Both locations.
    #[default]
    Both,
}

impl ShowPlace {
    /// Returns the wire identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bar => "bar",
            Self::Dock => "dock",
            Self::Both => "both",
        }
    }
}

/// ChatGPT latency/priority tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeedMode {
    /// Standard speed (`""`).
    #[default]
    #[serde(rename = "")]
    Normal,
    /// Priority/fast tier (`"priority"`).
    #[serde(rename = "priority")]
    Priority,
    /// Legacy/internal ultrafast tier (`"ultrafast"`), shown as Fast in the UI.
    #[serde(rename = "ultrafast")]
    Ultrafast,
}

impl SpeedMode {
    /// Returns the wire identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "",
            Self::Priority => "priority",
            Self::Ultrafast => "ultrafast",
        }
    }

    /// Normalizes `"ultrafast"` to `"priority"` for the two-segment UI control.
    #[must_use]
    pub const fn selected_segment(self) -> &'static str {
        match self {
            Self::Normal => "",
            Self::Priority | Self::Ultrafast => "priority",
        }
    }
}

/// Linux pointer movement sensitivity for pausing an active task.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointerMode {
    /// Pause easily on small pointer movements.
    Sensitive,
    /// Standard sensitivity threshold.
    #[default]
    Standard,
    /// Require larger pointer movement before pausing.
    Controller,
}

impl PointerMode {
    /// Returns the wire identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sensitive => "sensitive",
            Self::Standard => "standard",
            Self::Controller => "controller",
        }
    }
}

/// Evaluated OS permission status consumed by the Access page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionState {
    /// Permission is granted or not required.
    #[default]
    Ready,
    /// Can be granted via an OS prompt.
    Allow,
    /// Must be enabled in OS privacy settings.
    Settings,
    /// Requires user guidance / missing tooling.
    Help,
    /// Blocked by MDM or administrator policy.
    Restricted,
    /// Requires a live check to verify.
    Test,
}

impl PermissionState {
    /// Matches `["allow", "settings", "help", "restricted"].includes(state)`.
    #[must_use]
    pub const fn is_off(self) -> bool {
        matches!(
            self,
            Self::Allow | Self::Settings | Self::Help | Self::Restricted
        )
    }
}

/// Snapshot of the three OS permission states shown on the Access page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionSnapshot {
    /// Accessibility / input injection permission.
    pub input: PermissionState,
    /// Screen capture permission.
    pub screen: PermissionState,
    /// Microphone permission.
    pub mic: PermissionState,
}

/// Action dispatched when the user clicks an unavailable permission row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionAction {
    /// Request or open microphone settings.
    Mic,
    /// Request or open input/accessibility settings.
    Input,
    /// Request or open screen capture settings.
    Screen,
    /// Open help guidance (Linux).
    Help,
}

/// Target step when navigating from Settings into the setup flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SetupStep {
    /// Restart setup at the welcome screen.
    Welcome,
    /// Jump to macOS access setup.
    Access,
    /// Connect a ChatGPT account.
    Chatgpt,
    /// Set up an on-device local model.
    Local,
    /// Enter a provider API key.
    Key,
    /// Configure a custom server.
    Server,
}

impl SetupStep {
    /// Returns the wire step identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Welcome => "welcome",
            Self::Access => "access",
            Self::Chatgpt => "chatgpt",
            Self::Local => "local",
            Self::Key => "key",
            Self::Server => "server",
        }
    }
}

/// Credential provenance metadata for a configured provider.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialInfo {
    /// Environment variable name supplying the key, if sourced from the env.
    pub env: Option<String>,
}

/// Language entry supplied in `prefs.languages`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageOption {
    /// Canonical language code (e.g. `"en"`, `"ja"`, `"es"`).
    pub id: String,
    /// English/fallback display label.
    pub label: String,
    /// Localized native name, if available.
    pub native: String,
    /// Whether local Whisper supports transcribing this language.
    #[serde(default = "default_true")]
    pub whisper: bool,
    /// Optional localized quick-command examples.
    #[serde(default)]
    pub examples: Vec<String>,
}

const fn default_true() -> bool {
    true
}

/// Screen/display choice supplied in `prefs.screens`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenOption {
    /// Screen identifier (`"auto"` follows the active window).
    pub id: String,
    /// Whether this display is the OS primary display.
    pub main: bool,
    /// Optional human-readable display label.
    pub label: String,
    /// Horizontal pixel resolution.
    pub width: u32,
    /// Vertical pixel resolution.
    pub height: u32,
    /// Whether this screen is currently selected.
    pub selected: bool,
}

/// Model descriptor displayed on the AI and Models pages.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOption {
    /// Connection/provider identifier (e.g. `"openai"`, `"gemini"`, `"chatgpt"`).
    pub connection: String,
    /// Wire model identifier.
    pub id: String,
    /// Human-readable model name.
    pub name: String,
    /// Short description shown under the title.
    pub detail: String,
    /// Whether the model supports live audio/screen streaming.
    #[serde(default)]
    pub live: bool,
}

/// A live/quiet model pair sharing the same provider API key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivePair {
    /// The live-conversation model option.
    pub live: ModelOption,
    /// The non-live (local speech-to-text) model option.
    pub quiet: ModelOption,
}

/// Result of a single computer check rendered on the Checks page.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Check title.
    pub name: String,
    /// Detail or diagnostic explanation.
    pub detail: String,
    /// Whether the check succeeded.
    pub ok: bool,
    /// Whether the check was skipped.
    pub skipped: bool,
}

/// Full preferences snapshot mirroring the `prefs` object passed to `settings.js`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingsPrefs {
    pub platform: Platform,
    pub locale: String,
    pub configured: bool,
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub models: BTreeMap<String, String>,
    #[serde(default)]
    pub custom_base_url: String,
    #[serde(default)]
    pub credentials: BTreeMap<String, CredentialInfo>,
    pub voice: bool,
    pub hears: HearingMode,
    pub auto_listen: bool,
    pub language: String,
    #[serde(default)]
    pub languages: Vec<LanguageOption>,
    pub review_mode: ReviewMode,
    #[serde(default)]
    pub permissions: PermissionSnapshot,
    #[serde(default)]
    pub shortcut_keys: Vec<String>,
    pub shortcut_fixed: bool,
    pub show: ShowPlace,
    pub start_at_login_available: bool,
    pub start_at_login: bool,
    pub version: String,
    pub speed: SpeedMode,
    #[serde(default)]
    pub screens: Vec<ScreenOption>,
    pub pointer_mode: PointerMode,
    pub window_supported: bool,
    pub one_window: bool,
    pub slow: bool,
    pub control_names: bool,
    pub share_controls: bool,
    #[serde(default)]
    pub preferences: String,
    pub packaged: bool,
    pub updates_itself: bool,
    pub automatic_updates: bool,
    #[serde(default)]
    pub update_progress: String,
    pub wayland: bool,
    pub started_at_login: bool,
    pub onboarded: bool,
}

impl Default for SettingsPrefs {
    fn default() -> Self {
        Self {
            platform: Platform::current(),
            locale: "en".to_owned(),
            configured: false,
            provider: "chatgpt".to_owned(),
            model: String::new(),
            models: BTreeMap::new(),
            custom_base_url: String::new(),
            credentials: BTreeMap::new(),
            voice: true,
            hears: HearingMode::Here,
            auto_listen: false,
            language: "auto".to_owned(),
            languages: Vec::new(),
            review_mode: ReviewMode::Matters,
            permissions: PermissionSnapshot::default(),
            shortcut_keys: Vec::new(),
            shortcut_fixed: false,
            show: ShowPlace::Both,
            start_at_login_available: false,
            start_at_login: false,
            version: "0.0.0".to_owned(),
            speed: SpeedMode::Normal,
            screens: Vec::new(),
            pointer_mode: PointerMode::Standard,
            window_supported: false,
            one_window: false,
            slow: false,
            control_names: false,
            share_controls: false,
            preferences: String::new(),
            packaged: false,
            updates_itself: false,
            automatic_updates: false,
            update_progress: String::new(),
            wayland: false,
            started_at_login: false,
            onboarded: false,
        }
    }
}

impl Platform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }
}

impl SettingsPrefs {
    /// Returns `true` when the `"auto"` active-window screen option is selected.
    #[must_use]
    pub fn follows_window(&self) -> bool {
        self.screens.iter().any(|s| s.id == "auto" && s.selected)
    }

    /// Returns the localized phrase for the local machine (`"this Mac"`, `"this PC"`, `"this computer"`).
    #[must_use]
    pub const fn here(&self) -> &'static str {
        self.platform.computer_phrase()
    }

    /// Resolves the display name for a language identifier, falling back to `"Automatic"`.
    #[must_use]
    pub fn language_name<'a>(&'a self, id: &str) -> &'a str {
        self.languages
            .iter()
            .find(|l| l.id == id)
            .map(|l| {
                if !l.native.is_empty() {
                    l.native.as_str()
                } else if !l.label.is_empty() {
                    l.label.as_str()
                } else {
                    "Automatic"
                }
            })
            .unwrap_or("Automatic")
    }

    /// Returns the `lang` attribute value for the command bar input (`""` for `"auto"`).
    #[must_use]
    pub fn input_lang(&self) -> &str {
        if self.language == "auto" {
            ""
        } else {
            self.language.as_str()
        }
    }

    /// Matches the startup warm-up condition in `settings.js` (lines 963–970).
    #[must_use]
    pub fn should_warm_on_startup(&self) -> bool {
        !self.wayland
            && !self.started_at_login
            && self.onboarded
            && !self.auto_listen
            && self.provider == "chatgpt"
    }

    /// Returns the currently selected screen id, if any.
    #[must_use]
    pub fn selected_screen_id(&self) -> Option<&str> {
        self.screens
            .iter()
            .find(|s| s.selected)
            .map(|s| s.id.as_str())
    }
}

/// Provider/model catalog contract mirroring the helpers imported from `ai.js`.
pub trait ProviderCatalog {
    /// Returns the human-readable name of a connection/provider id.
    fn service_name(&self, connection: &str) -> &str;

    /// Returns the human-readable display name for a model id, falling back to `id`.
    fn model_name<'a>(&self, id: &'a str) -> &'a str;

    /// Returns the curated models associated with the service owning `connection`.
    fn service_models(&self, connection: &str) -> Vec<ModelOption>;

    /// Returns the built-in ChatGPT model choices.
    fn chat_models(&self) -> Vec<ModelOption>;

    /// Returns `true` if `connection` supports browsing additional models.
    fn is_browsable(&self, connection: &str) -> bool;

    /// Returns `true` if `connection` is a live audio/screen connection.
    fn is_live(&self, connection: &str) -> bool;

    /// Returns the live/quiet model pair sharing `connection`'s API key, if one exists.
    fn live_pair(&self, connection: &str) -> Option<LivePair>;
}

/// Built-in catalog reproducing the services and model lists from `opensky/app/ai.js`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultProviderCatalog;

const TERRA_DETAIL: &str = "Sees your screen well, and answers quickly.";

type RawModel = (&'static str, &'static str, &'static str, &'static str, bool);

const BUILTIN_SERVICES: &[&[RawModel]] = &[
    &[
        (
            "openai",
            "gpt-6.1-terra",
            "GPT-6.1 Terra",
            "Sees your screen well. Billed separately from ChatGPT.",
            false,
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "GPT-6.2 Sol",
            "Better at long tasks. Costs more.",
            false,
        ),
        (
            "api",
            "gpt-realtime-2.1",
            "GPT Realtime 2.1",
            "Hears you directly, so your voice goes to OpenAI.",
            true,
        ),
    ],
    &[
        (
            "gemini",
            "gemini-4-live",
            "Gemini 4 Live",
            "Follows along live. Your voice and screen go to Google.",
            true,
        ),
        (
            "gemini",
            "gemini-3.8-live",
            "Gemini 3.8 Live",
            "The earlier version. Also hears you directly.",
            true,
        ),
        (
            "google",
            "gemini-4-neon",
            "Gemini 4 Neon",
            "Your voice stays on this computer.",
            false,
        ),
    ],
    &[
        (
            "openrouter",
            "openai/gpt-6.1-terra",
            "GPT-6.1 Terra",
            TERRA_DETAIL,
            false,
        ),
        (
            "openrouter",
            "anthropic/claude-haiku-5.5",
            "Claude Haiku 5.5",
            "Anthropic’s small, quick model.",
            false,
        ),
        (
            "openrouter",
            "google/gemini-4-neon",
            "Gemini 4 Neon",
            "Google’s quick model.",
            false,
        ),
        (
            "routerlive",
            "google/gemini-3.8-live",
            "Gemini 3.8 Live",
            "Your voice and screen go to OpenRouter and Google.",
            true,
        ),
    ],
    &[
        (
            "vercel",
            "openai/gpt-6.1-terra",
            "GPT-6.1 Terra",
            TERRA_DETAIL,
            false,
        ),
        (
            "vercel",
            "anthropic/claude-haiku-5.5",
            "Claude Haiku 5.5",
            "Anthropic’s small, quick model.",
            false,
        ),
        (
            "vercel",
            "google/gemini-4-neon",
            "Gemini 4 Neon",
            "Google’s quick model.",
            false,
        ),
    ],
    &[(
        "deepseek",
        "deepseek-flash",
        "DeepSeek Flash",
        TERRA_DETAIL,
        false,
    )],
    &[(
        "trustedrouter",
        "anthropic/claude-haiku-5.5",
        "Claude Haiku 5.5",
        TERRA_DETAIL,
        false,
    )],
];

fn raw_model_to_option(raw: &RawModel) -> ModelOption {
    ModelOption {
        connection: raw.0.to_owned(),
        id: raw.1.to_owned(),
        name: raw.2.to_owned(),
        detail: raw.3.to_owned(),
        live: raw.4,
    }
}

fn find_builtin_service_group(connection: &str) -> Option<&'static [RawModel]> {
    BUILTIN_SERVICES
        .iter()
        .copied()
        .find(|models| models.iter().any(|m| m.0 == connection))
}

impl ProviderCatalog for DefaultProviderCatalog {
    fn service_name(&self, connection: &str) -> &str {
        match connection {
            "chatgpt" => "ChatGPT",
            "custom" => "Your server",
            "ollama" => "Ollama",
            "studio" => "MonstarX Studio",
            "minicpm" => "MiniCPM",
            "here" => "On-device AI",
            "openai" | "api" => "OpenAI",
            "google" | "gemini" => "Google",
            "openrouter" | "routerlive" => "OpenRouter",
            "vercel" => "Vercel",
            "deepseek" => "DeepSeek",
            "trustedrouter" => "TrustedRouter",
            _ => "ChatGPT",
        }
    }

    fn model_name<'a>(&self, id: &'a str) -> &'a str {
        match id {
            "gpt-6.1-terra" | "openai/gpt-6.1-terra" => "GPT-6.1 Terra",
            "gpt-6.2-sol" => "GPT-6.2 Sol",
            "gpt-6.3-astra" => "GPT-6.3 Astra",
            "gpt-realtime-2.1" => "GPT Realtime 2.1",
            "gemini-4-live" => "Gemini 4 Live",
            "gemini-3.8-live" | "google/gemini-3.8-live" => "Gemini 3.8 Live",
            "gemini-4-neon" | "google/gemini-4-neon" => "Gemini 4 Neon",
            "anthropic/claude-haiku-5.5" => "Claude Haiku 5.5",
            "deepseek-flash" => "DeepSeek Flash",
            "qwen3-vl-2b" => "Qwen3-VL 2B",
            other => other,
        }
    }

    fn service_models(&self, connection: &str) -> Vec<ModelOption> {
        find_builtin_service_group(connection)
            .map(|models| models.iter().map(raw_model_to_option).collect())
            .unwrap_or_default()
    }

    fn chat_models(&self) -> Vec<ModelOption> {
        vec![
            ModelOption {
                connection: "chatgpt".to_owned(),
                id: "gpt-6.1-terra".to_owned(),
                name: "GPT-6.1 Terra".to_owned(),
                detail: "Quick, and sees your screen well.".to_owned(),
                live: false,
            },
            ModelOption {
                connection: "chatgpt".to_owned(),
                id: "gpt-6.2-sol".to_owned(),
                name: "GPT-6.2 Sol".to_owned(),
                detail: "Better at long tasks. Uses more of your plan.".to_owned(),
                live: false,
            },
            ModelOption {
                connection: "chatgpt".to_owned(),
                id: "gpt-6.3-astra".to_owned(),
                name: "GPT-6.3 Astra".to_owned(),
                detail: "The most capable. Uses the most of your plan.".to_owned(),
                live: false,
            },
        ]
    }

    fn is_browsable(&self, connection: &str) -> bool {
        matches!(
            connection,
            "openrouter" | "vercel" | "deepseek" | "trustedrouter"
        )
    }

    fn is_live(&self, connection: &str) -> bool {
        matches!(connection, "api" | "gemini" | "routerlive" | "minicpm")
    }

    fn live_pair(&self, connection: &str) -> Option<LivePair> {
        let models = find_builtin_service_group(connection)?;
        let live = models.iter().find(|m| m.4)?;
        let quiet = models.iter().find(|m| !m.4)?;
        Some(LivePair {
            live: raw_model_to_option(live),
            quiet: raw_model_to_option(quiet),
        })
    }
}

/// Every page supported inside the Settings bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PageId {
    Main,
    Ai,
    Models,
    Switch,
    Voice,
    Language,
    Ask,
    Access,
    Checks,
    Shortcut,
    More,
    Commands,
    Instructions,
    Updates,
}

impl PageId {
    /// Returns the string key matching `pages` / `titles` in `settings.js`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Ai => "ai",
            Self::Models => "models",
            Self::Switch => "switch",
            Self::Voice => "voice",
            Self::Language => "language",
            Self::Ask => "ask",
            Self::Access => "access",
            Self::Checks => "checks",
            Self::Shortcut => "shortcut",
            Self::More => "more",
            Self::Commands => "commands",
            Self::Instructions => "instructions",
            Self::Updates => "updates",
        }
    }

    /// Parses a page key from JS/IPC (`"main"`, `"ai"`, etc.).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "main" => Some(Self::Main),
            "ai" => Some(Self::Ai),
            "models" => Some(Self::Models),
            "switch" => Some(Self::Switch),
            "voice" => Some(Self::Voice),
            "language" => Some(Self::Language),
            "ask" => Some(Self::Ask),
            "access" => Some(Self::Access),
            "checks" => Some(Self::Checks),
            "shortcut" => Some(Self::Shortcut),
            "more" => Some(Self::More),
            "commands" => Some(Self::Commands),
            "instructions" => Some(Self::Instructions),
            "updates" => Some(Self::Updates),
            _ => None,
        }
    }

    /// Returns the page heading title (`None` for `Main`, which keeps the top bar).
    #[must_use]
    pub const fn title(self) -> Option<&'static str> {
        match self {
            Self::Main => None,
            Self::Ai => Some("Your AI"),
            Self::Models => Some("More models"),
            Self::Switch => Some("Switch AI"),
            Self::Voice => Some("Voice"),
            Self::Language => Some("Language"),
            Self::Ask => Some("Ask before"),
            Self::Access => Some("Access"),
            Self::Checks => Some("Computer check"),
            Self::Shortcut => Some("Shortcut"),
            Self::More => Some("More"),
            Self::Commands => Some("What you can say"),
            Self::Instructions => Some("Instructions"),
            Self::Updates => Some("Updates"),
        }
    }

    /// Returns the parent page reached via Back (`None` for `Main`).
    #[must_use]
    pub const fn back(self) -> Option<Self> {
        match self {
            Self::Main => None,
            Self::Ai | Self::Voice | Self::Ask | Self::Access | Self::Shortcut | Self::More => {
                Some(Self::Main)
            }
            Self::Models | Self::Switch => Some(Self::Ai),
            Self::Language => Some(Self::Voice),
            Self::Checks => Some(Self::Access),
            Self::Commands | Self::Instructions | Self::Updates => Some(Self::More),
        }
    }

    /// Returns `true` for pages whose contents must not be replaced by background `applyPrefs`.
    #[must_use]
    pub const fn preserves_live_state(self) -> bool {
        matches!(self, Self::Instructions | Self::Models | Self::Language)
    }

    /// Returns `true` when focusing the window on this page should refresh OS permissions.
    #[must_use]
    pub const fn watches_access_on_focus(self) -> bool {
        matches!(self, Self::Access | Self::Main)
    }
}

/// Visual tone for tips and status dots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StatusTone {
    /// Neutral / no status badge.
    None,
    /// Healthy / granted (`"ok"`).
    Ok,
    /// Unavailable / failed (`"no"`).
    No,
    /// Warning emphasis (`"warn"`).
    Warn,
}

/// Button style class used in action rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ButtonStyle {
    /// Primary call-to-action (`"pri"`).
    Primary,
    /// Secondary button (`"sec"`).
    Secondary,
}

/// Option inside a segmented control.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentOption {
    /// Wire value stored when selected.
    pub value: String,
    /// Localized button label.
    pub label: String,
}

/// Option inside a radio-style choice group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceItem {
    /// Wire value emitted on selection.
    pub value: String,
    /// Primary option title.
    pub title: String,
    /// Optional secondary detail line.
    pub detail: String,
    /// Optional badge label (e.g. `"Suggested"`).
    pub badge: Option<String>,
}

/// Quick-command pair shown on the "What you can say" page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandExample {
    /// Spoken or typed example text (already wrapped in typographic quotes).
    pub say: String,
    /// Optional short explanation.
    pub description: String,
}

/// Action descriptor emitted by interactive Settings rows and buttons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SettingsAction {
    /// Navigate to another Settings page.
    Navigate(PageId),
    /// Persist a single key/value preference.
    SetOption(String),
    /// Connect to a provider/model pair.
    Connect { connection: String, model: String },
    /// Connect to a provider and then navigate to `Ai`.
    ConnectAndOpenAi { connection: String, model: String },
    /// Toggle start-at-login.
    StartAtLogin,
    /// Open a step in the setup wizard.
    OpenSetup(SetupStep),
    /// Trigger an OS permission prompt or help flow.
    Permission(PermissionAction),
    /// Run the local computer access check.
    TestAccess,
    /// Start recording a new global shortcut.
    RecordShortcut,
    /// Cancel shortcut recording and return to the Shortcut page.
    CancelShortcut,
    /// Save instructions text and return to `More`.
    SaveInstructions,
    /// Trigger an update check now.
    CheckUpdates,
}

/// Structured view descriptor for one permission row on the Access page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessRow {
    /// Permission row title.
    pub title: String,
    /// Detail line (replaced with managed-device message when restricted).
    pub detail: String,
    /// Underlying permission state.
    pub state: PermissionState,
    /// `true` when the permission needs user or admin attention.
    pub off: bool,
    /// Action button label (`"Help"` or `"Turn on"`) when `off` is `true`.
    pub action_label: Option<String>,
    /// Right-aligned status text (`"On"`) when granted.
    pub status_label: Option<String>,
    /// Whether the row button is disabled (true when `Restricted`).
    pub disabled: bool,
    /// Action invoked when clicking an unavailable row.
    pub action: PermissionAction,
    /// Whether macOS should route non-mic actions to setup instead of direct permission API.
    pub open_setup_access: bool,
}

/// A single UI item rendered inside a Settings page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum SettingsItem {
    /// Navigation row that opens another page (`opens(..., { "data-page": ... })`).
    SectionLink {
        page: PageId,
        title: String,
        detail: String,
        value: Option<String>,
        warn: bool,
    },
    /// Navigation row that runs an arbitrary action (e.g. setup step or quick OpenRouter connect).
    ActionLink {
        title: String,
        detail: String,
        value: Option<String>,
        action: SettingsAction,
    },
    /// Static status or label row.
    Row {
        title: String,
        detail: String,
        right: String,
        status: StatusTone,
    },
    /// Row containing a segmented control.
    SegmentedRow {
        title: String,
        detail: String,
        label: String,
        options: Vec<SegmentOption>,
        selected: String,
        setting_key: String,
    },
    /// On/off toggle switch row.
    Toggle {
        title: String,
        detail: Option<String>,
        on: bool,
        action: SettingsAction,
    },
    /// Radio-style choice group.
    Choices {
        label: String,
        items: Vec<ChoiceItem>,
        selected: Option<String>,
        action: SettingsAction,
    },
    /// Section sub-heading label (`.lab`).
    Label { text: String },
    /// Explanatory tip paragraph.
    Tip { text: String, warn: bool },
    /// Search input field paired with its dynamic result list (`models` / `language`).
    SearchInput {
        placeholder: String,
        aria_label: String,
    },
    /// Keycap badge sequence for shortcut display.
    KeyCaps { keys: Vec<String>, recording: bool },
    /// Multi-line instructions textarea.
    Textarea {
        aria_label: String,
        placeholder: String,
        max_length: usize,
        value: String,
    },
    /// Action button container (`.two`).
    Buttons { buttons: Vec<ActionButton> },
    /// Quick-command examples list (`.cmds`).
    Commands { items: Vec<CommandExample> },
    /// Permission row from [`build_access_rows`].
    AccessRow(AccessRow),
}

/// Button inside [`SettingsItem::Buttons`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionButton {
    /// Visual style (`Primary` or `Secondary`).
    pub style: ButtonStyle,
    /// Localized button label.
    pub label: String,
    /// Whether the button is disabled.
    pub disabled: bool,
    /// Action triggered on click.
    pub action: SettingsAction,
}

/// Complete view-model for a rendered Settings page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingsPageView {
    /// Page identifier.
    pub page: PageId,
    /// Heading title (`None` for `Main`).
    pub title: Option<String>,
    /// Parent page for the back button (`None` for `Main`).
    pub back: Option<PageId>,
    /// Ordered list of items on the page.
    pub items: Vec<SettingsItem>,
    /// Inline problem banner message, if any.
    pub problem: Option<String>,
}

fn has_off_access_row(prefs: &SettingsPrefs) -> bool {
    (prefs.voice && prefs.permissions.mic.is_off())
        || (prefs.platform != Platform::Win32
            && (prefs.permissions.input.is_off() || prefs.permissions.screen.is_off()))
}

/// Builds the permission rows shown on the Access page and summarized on Main.
#[must_use]
pub fn build_access_rows(prefs: &SettingsPrefs) -> Vec<AccessRow> {
    let cap = usize::from(prefs.voice)
        + if prefs.platform == Platform::Win32 {
            0
        } else {
            2
        };
    let mut rows = Vec::with_capacity(cap);
    let push_row = |rows: &mut Vec<AccessRow>,
                    title: &str,
                    detail: &str,
                    state: PermissionState,
                    action: PermissionAction| {
        let off = state.is_off();
        let restricted = state == PermissionState::Restricted;
        rows.push(AccessRow {
            title: title.to_owned(),
            detail: if restricted {
                "Turned off by whoever manages this computer".to_owned()
            } else {
                detail.to_owned()
            },
            state,
            off,
            action_label: off.then(|| {
                if state == PermissionState::Help {
                    "Help".to_owned()
                } else {
                    "Turn on".to_owned()
                }
            }),
            status_label: (!off).then(|| "On".to_owned()),
            disabled: restricted,
            action,
            open_setup_access: prefs.platform == Platform::Darwin
                && action != PermissionAction::Mic,
        });
    };

    if prefs.voice {
        push_row(
            &mut rows,
            "Microphone",
            "To hear you",
            prefs.permissions.mic,
            PermissionAction::Mic,
        );
    }
    if prefs.platform == Platform::Win32 {
        return rows;
    }
    let input_action = if prefs.platform == Platform::Linux {
        PermissionAction::Help
    } else {
        PermissionAction::Input
    };
    push_row(
        &mut rows,
        "Click and type",
        "Only when you ask for something",
        prefs.permissions.input,
        input_action,
    );
    let screen_action = if prefs.platform == Platform::Linux {
        PermissionAction::Help
    } else {
        PermissionAction::Screen
    };
    push_row(
        &mut rows,
        "See your screen",
        "To find the right button",
        prefs.permissions.screen,
        screen_action,
    );
    rows
}

/// Builds the summary line for the "Your AI" row on the Main page.
#[must_use]
pub fn build_ai_line(prefs: &SettingsPrefs, catalog: &dyn ProviderCatalog) -> String {
    if !prefs.configured {
        return "Not set up yet".to_owned();
    }
    let service = catalog.service_name(&prefs.provider);
    let model = catalog.model_name(&prefs.model);
    if model.is_empty() {
        service.to_owned()
    } else {
        format!("{service}, {model}")
    }
}

/// Builds the connection status subtitle for the current AI provider.
#[must_use]
pub fn build_ai_status(prefs: &SettingsPrefs) -> String {
    let id = prefs.provider.as_str();
    if id == "chatgpt" {
        return "Signed in".to_owned();
    }
    if matches!(id, "here" | "ollama" | "studio" | "minicpm") {
        return format!("On {}", prefs.here());
    }
    if id == "custom" {
        return prefs.custom_base_url.clone();
    }
    if let Some(env_var) = prefs
        .credentials
        .get(id)
        .and_then(|cred| cred.env.as_deref())
        .filter(|v| !v.is_empty())
    {
        return format!("Key from {env_var}");
    }
    format!("Key saved on {}", prefs.here())
}

/// Builds the audio-processing toggle or tip for the Voice page.
#[must_use]
pub fn build_hearing_control(
    prefs: &SettingsPrefs,
    catalog: &dyn ProviderCatalog,
) -> Option<SettingsItem> {
    let computer = prefs.here();
    if prefs.provider != "chatgpt" {
        let text = if prefs.hears == HearingMode::Ai {
            format!(
                "{} hears you directly while you talk.",
                catalog.service_name(&prefs.provider)
            )
        } else {
            format!("Speech is turned into text on {computer}. The sound is never saved or sent.")
        };
        return Some(SettingsItem::Tip { text, warn: false });
    }
    if !prefs.voice {
        return None;
    }
    Some(SettingsItem::Toggle {
        title: format!("Turn speech into text on {computer}"),
        detail: Some(
            if prefs.hears == HearingMode::Here {
                "The sound is never saved or sent"
            } else {
                "Off. ChatGPT hears you directly."
            }
            .to_owned(),
        ),
        on: prefs.hears == HearingMode::Here,
        action: SettingsAction::SetOption("localVoice".to_owned()),
    })
}

/// Result of filtering the searchable model catalogue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSearchResult {
    /// Matching choice items (capped at [`MAX_MODEL_RESULTS`]).
    pub items: Vec<ChoiceItem>,
    /// Empty-state message when `items` is empty.
    pub empty_tip: Option<String>,
}

fn contains_ascii_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle_lower.len())
        .any(|w| w.eq_ignore_ascii_case(needle_lower.as_bytes()))
}

/// Filters browsable models by case-insensitive substring match against `model.id`.
#[must_use]
pub fn filter_models(
    models: &[ModelOption],
    query: &str,
    provider: &str,
    catalog: &dyn ProviderCatalog,
) -> ModelSearchResult {
    let q = query.trim().to_ascii_lowercase();
    let items: Vec<ChoiceItem> = models
        .iter()
        .filter(|m| contains_ascii_ignore_case(&m.id, &q))
        .take(MAX_MODEL_RESULTS)
        .map(|m| {
            let name = catalog.model_name(&m.id);
            ChoiceItem {
                value: m.id.clone(),
                title: name.to_owned(),
                detail: if name == m.id {
                    String::new()
                } else {
                    m.id.clone()
                },
                badge: None,
            }
        })
        .collect();
    let empty_tip = items.is_empty().then(|| {
        if provider == "custom" {
            "Nothing found. Try another name.".to_owned()
        } else {
            "Nothing found. Only models that can see are listed.".to_owned()
        }
    });
    ModelSearchResult { items, empty_tip }
}

/// Result of filtering the searchable language list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageSearchResult {
    /// Matching language choice items.
    pub items: Vec<ChoiceItem>,
    /// Empty-state message when `items` is empty.
    pub empty_tip: Option<String>,
}

/// Builds and filters the language choice list including `"auto"`.
#[must_use]
pub fn filter_languages(prefs: &SettingsPrefs, query: &str) -> LanguageSearchResult {
    let q = query.trim().to_lowercase();
    let has_query = !q.is_empty();
    let mut items = Vec::with_capacity(prefs.languages.len() + 1);
    let mut haystack = String::new();
    let mut matches_entry = |value: &str, title: &str, detail: &str| -> bool {
        // Hide code-only entries unless the user explicitly searches for them.
        if !has_query && title == value {
            return false;
        }
        if !has_query {
            return true;
        }
        haystack.clear();
        haystack.extend(value.chars().flat_map(char::to_lowercase));
        haystack.push(' ');
        haystack.extend(title.chars().flat_map(char::to_lowercase));
        haystack.push(' ');
        haystack.extend(detail.chars().flat_map(char::to_lowercase));
        haystack.contains(&q)
    };
    if matches_entry("auto", "Automatic", "Switches as you do") {
        items.push(ChoiceItem {
            value: "auto".to_owned(),
            title: "Automatic".to_owned(),
            detail: "Switches as you do".to_owned(),
            badge: Some("Suggested".to_owned()),
        });
    }
    for lang in &prefs.languages {
        let value = lang.id.as_str();
        let title = if !lang.native.is_empty() {
            lang.native.as_str()
        } else {
            lang.label.as_str()
        };
        let detail = if !lang.whisper && prefs.hears == HearingMode::Here {
            "Typing only"
        } else if !lang.native.is_empty() && lang.native != lang.label {
            lang.label.as_str()
        } else {
            ""
        };
        if matches_entry(value, title, detail) {
            items.push(ChoiceItem {
                value: value.to_owned(),
                title: title.to_owned(),
                detail: detail.to_owned(),
                badge: None,
            });
        }
    }
    let empty_tip = items
        .is_empty()
        .then(|| "No language with that name.".to_owned());
    LanguageSearchResult { items, empty_tip }
}

/// Keyboard event fields required for global shortcut capture.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyInput {
    /// Physical DOM/Electron `KeyboardEvent.code` (e.g. `"KeyK"`, `"Space"`, `"F12"`).
    pub code: String,
    pub meta_key: bool,
    pub ctrl_key: bool,
    pub alt_key: bool,
    pub shift_key: bool,
    pub repeat: bool,
}

/// Maps a physical `KeyboardEvent.code` to Electron's accelerator key name.
#[must_use]
pub fn electron_key_name(code: &str) -> Option<&str> {
    if code == "Space" {
        return Some("Space");
    }
    if let Some(rest) = code.strip_prefix("Key")
        && rest.len() == 1
        && rest.as_bytes()[0].is_ascii_uppercase()
    {
        return Some(rest);
    }
    if let Some(rest) = code.strip_prefix("Digit")
        && rest.len() == 1
        && rest.as_bytes()[0].is_ascii_digit()
    {
        return Some(rest);
    }
    if let Some(rest) = code.strip_prefix('F')
        && matches!(rest.len(), 1 | 2)
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return Some(code);
    }
    match code {
        "ArrowUp" => Some("Up"),
        "ArrowDown" => Some("Down"),
        "ArrowLeft" => Some("Left"),
        "ArrowRight" => Some("Right"),
        "Enter" => Some("Enter"),
        "Tab" => Some("Tab"),
        _ => None,
    }
}

/// Returns the platform-appropriate hint text for choosing a global shortcut.
#[must_use]
pub const fn shortcut_hint(platform: Platform, retry: bool) -> &'static str {
    if !matches!(platform, Platform::Darwin) {
        return "Use Ctrl or Alt with another key.";
    }
    if retry {
        "Hold Control, Option or Command and press another key with it."
    } else {
        "Use Control, Option or Command with another key."
    }
}

/// Converts a captured [`KeyInput`] into an Electron accelerator string (e.g. `"Command+Shift+K"`).
#[must_use]
pub fn format_accelerator(platform: Platform, input: &KeyInput) -> Option<String> {
    if input.repeat {
        return None;
    }
    let key = electron_key_name(&input.code)?;
    let mut out = String::with_capacity(32);
    let mut push_part = |part: &str| {
        if !out.is_empty() {
            out.push('+');
        }
        out.push_str(part);
    };
    if input.meta_key {
        push_part(if platform == Platform::Darwin {
            "Command"
        } else {
            "Super"
        });
    }
    if input.ctrl_key {
        push_part("Control");
    }
    if input.alt_key {
        push_part("Alt");
    }
    if input.shift_key {
        push_part("Shift");
    }
    push_part(key);
    Some(out)
}

/// Error category returned when attempting to register a new shortcut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShortcutErrorKind {
    /// Shortcut lacked required modifiers or is disallowed.
    Unsuitable,
    /// Saving/registering the shortcut failed.
    Unsaved,
    /// Another application or OS action already owns the shortcut.
    Conflict,
}

/// Response returned by the host shortcut registration handler.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutChangeResult {
    /// Error reason if registration failed.
    pub error: Option<ShortcutErrorKind>,
    /// Conflicting owner (`"input"`, `"system"`, or app name).
    pub owner: Option<String>,
    /// Parsed key cap labels to display in the error state.
    #[serde(default)]
    pub keys: Vec<String>,
}

/// Formats the warning text shown when a shortcut recording is rejected.
#[must_use]
pub fn format_shortcut_warning(platform: Platform, result: &ShortcutChangeResult) -> String {
    match result.error {
        Some(ShortcutErrorKind::Unsuitable) => shortcut_hint(platform, true).to_owned(),
        Some(ShortcutErrorKind::Unsaved) => "That didn’t work".to_owned(),
        Some(ShortcutErrorKind::Conflict) | None => {
            let owner = match result.owner.as_deref() {
                Some("input") => "switching keyboards",
                Some("system") | None | Some("") => "",
                Some(app) => app,
            };
            if owner.is_empty() {
                "Another app already uses this one. Pick another.".to_owned()
            } else {
                format!("{owner} already uses this one. Pick another.")
            }
        }
    }
}

/// Clamps and restores scroll offset so the opener row stays inside the viewport.
///
/// Mirrors the geometry calculation in `go()` (`settings.js`, lines 877–880).
#[must_use]
pub fn compute_opener_scroll(
    current_scroll: i32,
    view_top: f64,
    view_bottom: f64,
    row_top: f64,
    row_bottom: f64,
    saved_scroll: i32,
) -> i32 {
    let first = (f64::from(current_scroll) + row_bottom - view_bottom).ceil() as i32;
    let last = (f64::from(current_scroll) + row_top - view_top).floor() as i32;
    saved_scroll.max(first).min(last)
}

/// Side effect requested by [`SettingsController`] transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsEffect {
    /// Cancel any active OS shortcut recording session.
    CancelShortcutRecording,
    /// Submit a newly captured accelerator string to the host.
    ChangeShortcut(String),
    /// Focus the bar input after closing Settings.
    FocusBarInput,
    /// Re-run `refresh()` layout fitting.
    RefreshLayout,
}

/// Why shortcut recording stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopRecordingReason {
    /// User left/cancelled; host must resume the previous shortcut.
    Cancel,
    /// A new shortcut is being submitted; do not emit a cancel effect.
    Change,
}

/// Outcome of handling a key press while shortcut recording is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortcutKeyOutcome {
    /// Key was ignored (repeat or unmapped key).
    Ignored,
    /// Escape was pressed; navigated back to `PageId::Shortcut`.
    Cancelled,
    /// A valid accelerator was captured and recording stopped.
    Captured { accelerator: String },
}

/// Outcome of applying a [`ShortcutChangeResult`] after capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortcutResultOutcome {
    /// Shortcut succeeded; controller navigated back to `PageId::Shortcut`.
    Saved,
    /// Shortcut was rejected; renders this warning view on `PageId::Shortcut`.
    Rejected(SettingsPageView),
}

/// Outcome of [`SettingsController::leave_settings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaveOutcome {
    /// Settings was closed.
    Closed,
    /// Kept open because closing would lose state or interrupt an active flow.
    KeptOpen,
}

/// Stateful controller mirroring `settings.js` navigation, guards, checks, and recording.
#[derive(Debug, Clone)]
pub struct SettingsController {
    prefs: SettingsPrefs,
    page: Option<PageId>,
    navigation: u64,
    positions: BTreeMap<PageId, i32>,
    scroll_top: i32,
    recording: Option<u64>,
    next_recording_token: u64,
    check_results: Vec<CheckResult>,
    checking: bool,
    check_error: bool,
    problem: Option<String>,
    draft_instructions: Option<String>,
}

impl SettingsController {
    /// Creates a new closed controller initialized with `prefs`.
    #[must_use]
    pub fn new(prefs: SettingsPrefs) -> Self {
        Self {
            prefs,
            page: None,
            navigation: 0,
            positions: BTreeMap::new(),
            scroll_top: 0,
            recording: None,
            next_recording_token: 1,
            check_results: Vec::new(),
            checking: false,
            check_error: false,
            problem: None,
            draft_instructions: None,
        }
    }

    /// Returns the current preferences snapshot.
    #[must_use]
    pub const fn prefs(&self) -> &SettingsPrefs {
        &self.prefs
    }

    /// Returns the currently open page, or `None` when Settings is hidden.
    #[must_use]
    pub const fn page(&self) -> Option<PageId> {
        self.page
    }

    /// Returns `true` when Settings is currently hidden.
    #[must_use]
    pub const fn is_hidden(&self) -> bool {
        self.page.is_none()
    }

    /// Returns the monotonically increasing navigation counter.
    #[must_use]
    pub const fn navigation(&self) -> u64 {
        self.navigation
    }

    /// Returns the current scroll offset.
    #[must_use]
    pub const fn scroll_top(&self) -> i32 {
        self.scroll_top
    }

    /// Updates the tracked scroll offset.
    pub fn set_scroll_top(&mut self, top: i32) {
        self.scroll_top = top;
    }

    /// Returns `true` while shortcut recording is active.
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        self.recording.is_some()
    }

    /// Returns `true` while an access check is in flight.
    #[must_use]
    pub const fn is_checking(&self) -> bool {
        self.checking
    }

    /// Returns `true` when the latest access check failed on the current visit.
    #[must_use]
    pub const fn has_check_error(&self) -> bool {
        self.check_error
    }

    /// Returns the latest computer check results.
    #[must_use]
    pub fn check_results(&self) -> &[CheckResult] {
        &self.check_results
    }

    /// Returns the current inline error banner text, if any.
    #[must_use]
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// Sets or clears the inline error banner message.
    pub fn set_problem(&mut self, problem: Option<String>) {
        self.problem = problem;
    }

    /// Updates the unsaved draft text shown in the Instructions textarea.
    pub fn set_draft_instructions(&mut self, text: Option<String>) {
        self.draft_instructions = text;
    }

    /// Opens Settings at `next` (defaults to `Main`), ignored on Wayland.
    pub fn open(&mut self, next: Option<PageId>) -> bool {
        if self.prefs.wayland {
            return false;
        }
        self.positions.clear();
        self.page = None;
        self.draft_instructions = None;
        let _ = self.go(next.unwrap_or(PageId::Main));
        true
    }

    /// Opens Settings by page name, falling back to `Main` if the name is unknown.
    pub fn open_by_name(&mut self, name: &str) -> bool {
        self.open(PageId::parse(name))
    }

    /// Navigates to `next`, saving parent scroll position and cancelling recording.
    pub fn go(&mut self, next: PageId) -> Vec<SettingsEffect> {
        self.navigation = self.navigation.wrapping_add(1);
        self.check_error = false;
        self.problem = None;
        let mut effects = self.stop_recording(StopRecordingReason::Cancel);
        let from = self.page;
        if let Some(prev) = from
            && next.back() == Some(prev)
        {
            self.positions.insert(prev, self.scroll_top);
        }
        self.page = Some(next);
        if next != PageId::Instructions {
            self.draft_instructions = None;
        }
        if let Some(saved) = self.positions.get(&next).copied() {
            self.scroll_top = saved;
        } else {
            self.scroll_top = 0;
        }
        effects.push(SettingsEffect::RefreshLayout);
        effects
    }

    /// Closes Settings and clears transient state.
    pub fn close(&mut self) -> Vec<SettingsEffect> {
        self.navigation = self.navigation.wrapping_add(1);
        self.check_results.clear();
        self.check_error = false;
        self.problem = None;
        self.draft_instructions = None;
        let mut effects = self.stop_recording(StopRecordingReason::Cancel);
        self.page = None;
        effects.push(SettingsEffect::RefreshLayout);
        effects.push(SettingsEffect::FocusBarInput);
        effects
    }

    /// Navigates to the current page's parent, or closes Settings from `Main`.
    pub fn back(&mut self) -> Vec<SettingsEffect> {
        match self.page.and_then(PageId::back) {
            Some(parent) => self.go(parent),
            None => self.close(),
        }
    }

    /// Applies updated preferences and reports whether the open page should re-render.
    pub fn apply_prefs(&mut self, next: SettingsPrefs) -> bool {
        self.prefs = next;
        let Some(page) = self.page else {
            return false;
        };
        !(self.recording.is_some() || page.preserves_live_state())
    }

    /// Returns `true` when window focus should trigger a background permission refresh.
    #[must_use]
    pub fn should_refresh_access_on_focus(&self) -> bool {
        self.page.is_some_and(PageId::watches_access_on_focus)
    }

    /// Closes Settings on blur/outside click unless doing so would lose state.
    pub fn leave_settings(&mut self) -> (LeaveOutcome, Vec<SettingsEffect>) {
        let Some(page) = self.page else {
            return (LeaveOutcome::KeptOpen, Vec::new());
        };
        if self.recording.is_some()
            || (self.checking && matches!(page, PageId::Access | PageId::Checks))
        {
            return (LeaveOutcome::KeptOpen, Vec::new());
        }
        if page == PageId::Instructions
            && let Some(draft) = self.draft_instructions.as_deref()
            && draft != self.prefs.preferences
        {
            return (LeaveOutcome::KeptOpen, Vec::new());
        }
        if page == PageId::Access && has_off_access_row(&self.prefs) {
            return (LeaveOutcome::KeptOpen, Vec::new());
        }
        (LeaveOutcome::Closed, self.close())
    }

    /// Starts an access check if one is not already running, returning the visit token.
    pub fn begin_check(&mut self) -> Option<u64> {
        if self.checking {
            return None;
        }
        self.check_error = false;
        self.checking = true;
        Some(self.navigation)
    }

    /// Completes an access check for `visit`, discarding stale responses.
    ///
    /// Returns `true` if the open page should be refreshed or navigated.
    pub fn finish_check(&mut self, visit: u64, result: Result<Vec<CheckResult>, ()>) -> bool {
        if visit != self.navigation {
            self.checking = false;
            return false;
        }
        self.checking = false;
        match result {
            Ok(results) => {
                self.check_results = results;
                let _ = self.go(PageId::Checks);
                true
            }
            Err(()) => {
                self.check_error = true;
                matches!(self.page, Some(PageId::Access | PageId::Checks))
            }
        }
    }

    /// Begins a shortcut recording session, returning its unique cancellation token.
    pub fn begin_shortcut_recording(&mut self) -> Option<u64> {
        if self.recording.is_some() {
            return None;
        }
        let token = self.next_recording_token;
        self.next_recording_token = self.next_recording_token.wrapping_add(1);
        self.recording = Some(token);
        Some(token)
    }

    /// Clears recording state if starting failed for the matching `token`.
    pub fn fail_shortcut_recording_start(&mut self, token: u64) -> bool {
        if self.recording != Some(token) {
            return false;
        }
        self.recording = None;
        true
    }

    /// Builds the "Press the keys you want" recording view if `token` is still active.
    #[must_use]
    pub fn shortcut_recording_view(&self, token: u64) -> Option<SettingsPageView> {
        if self.recording != Some(token) {
            return None;
        }
        Some(SettingsPageView {
            page: PageId::Shortcut,
            title: Some("Shortcut".to_owned()),
            back: Some(PageId::Shortcut),
            items: vec![
                SettingsItem::KeyCaps {
                    keys: vec!["Press the keys you want".to_owned()],
                    recording: true,
                },
                SettingsItem::Tip {
                    text: shortcut_hint(self.prefs.platform, false).to_owned(),
                    warn: false,
                },
                SettingsItem::Buttons {
                    buttons: vec![ActionButton {
                        style: ButtonStyle::Secondary,
                        label: "Cancel".to_owned(),
                        disabled: false,
                        action: SettingsAction::CancelShortcut,
                    }],
                },
            ],
            problem: None,
        })
    }

    /// Stops any active shortcut recording session.
    pub fn stop_recording(&mut self, reason: StopRecordingReason) -> Vec<SettingsEffect> {
        if self.recording.take().is_none() {
            return Vec::new();
        }
        match reason {
            StopRecordingReason::Cancel => vec![SettingsEffect::CancelShortcutRecording],
            StopRecordingReason::Change => Vec::new(),
        }
    }

    /// Handles a keydown event while recording a shortcut.
    pub fn handle_shortcut_key(
        &mut self,
        input: &KeyInput,
    ) -> (ShortcutKeyOutcome, Vec<SettingsEffect>) {
        if input.code == "Escape" {
            let effects = self.go(PageId::Shortcut);
            return (ShortcutKeyOutcome::Cancelled, effects);
        }
        let Some(accelerator) = format_accelerator(self.prefs.platform, input) else {
            return (ShortcutKeyOutcome::Ignored, Vec::new());
        };
        let mut effects = self.stop_recording(StopRecordingReason::Change);
        effects.push(SettingsEffect::ChangeShortcut(accelerator.clone()));
        (ShortcutKeyOutcome::Captured { accelerator }, effects)
    }

    /// Applies the host result from attempting to register a captured shortcut.
    pub fn apply_shortcut_result(
        &mut self,
        result: &ShortcutChangeResult,
    ) -> ShortcutResultOutcome {
        if result.error.is_none() {
            let _ = self.go(PageId::Shortcut);
            return ShortcutResultOutcome::Saved;
        }
        let keep_label = if !self.prefs.shortcut_keys.is_empty() {
            format!("Keep {}", self.prefs.shortcut_keys.join(" "))
        } else {
            "Cancel".to_owned()
        };
        let view = SettingsPageView {
            page: PageId::Shortcut,
            title: Some("Shortcut".to_owned()),
            back: Some(PageId::Shortcut),
            items: vec![
                SettingsItem::KeyCaps {
                    keys: result.keys.clone(),
                    recording: false,
                },
                SettingsItem::Tip {
                    text: format_shortcut_warning(self.prefs.platform, result),
                    warn: true,
                },
                SettingsItem::Buttons {
                    buttons: vec![
                        ActionButton {
                            style: ButtonStyle::Secondary,
                            label: keep_label,
                            disabled: false,
                            action: SettingsAction::Navigate(PageId::Shortcut),
                        },
                        ActionButton {
                            style: ButtonStyle::Primary,
                            label: "Try again".to_owned(),
                            disabled: false,
                            action: SettingsAction::RecordShortcut,
                        },
                    ],
                },
            ],
            problem: None,
        };
        ShortcutResultOutcome::Rejected(view)
    }

    /// Renders the currently open page using `catalog`, or `None` if Settings is closed.
    #[must_use]
    pub fn render_current_page(&self, catalog: &dyn ProviderCatalog) -> Option<SettingsPageView> {
        self.page.map(|page| self.render_page(page, catalog))
    }

    /// Renders a specific [`PageId`] from the current controller state.
    #[must_use]
    pub fn render_page(&self, page: PageId, catalog: &dyn ProviderCatalog) -> SettingsPageView {
        let items = match page {
            PageId::Main => self.render_main(catalog),
            PageId::Ai => self.render_ai(catalog),
            PageId::Models => self.render_models(),
            PageId::Switch => self.render_switch(),
            PageId::Voice => self.render_voice(catalog),
            PageId::Language => self.render_language(),
            PageId::Ask => self.render_ask(),
            PageId::Access => self.render_access(),
            PageId::Checks => self.render_checks(),
            PageId::Shortcut => self.render_shortcut(),
            PageId::More => self.render_more(),
            PageId::Commands => self.render_commands(),
            PageId::Instructions => self.render_instructions(catalog),
            PageId::Updates => self.render_updates(),
        };
        SettingsPageView {
            page,
            title: page.title().map(str::to_owned),
            back: page.back(),
            items,
            problem: self.problem.clone(),
        }
    }

    fn check_button(&self, label: &str) -> SettingsItem {
        SettingsItem::Buttons {
            buttons: vec![ActionButton {
                style: ButtonStyle::Secondary,
                label: if self.checking {
                    "Testing…".to_owned()
                } else {
                    label.to_owned()
                },
                disabled: self.checking,
                action: SettingsAction::TestAccess,
            }],
        }
    }

    fn render_main(&self, catalog: &dyn ProviderCatalog) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let off = has_off_access_row(prefs);
        let (first_place, second_place) = prefs.platform.presence_places();
        let voice_detail = if !prefs.voice {
            "Off".to_owned()
        } else if prefs.hears == HearingMode::Ai {
            format!("Heard by {}", catalog.service_name(&prefs.provider))
        } else {
            format!("Turned into text on {}", prefs.here())
        };
        let shortcut_detail = if prefs.shortcut_keys.is_empty() {
            "Not set".to_owned()
        } else {
            prefs.shortcut_keys.join(" ")
        };

        let mut items = vec![
            SettingsItem::SectionLink {
                page: PageId::Ai,
                title: "Your AI".to_owned(),
                detail: build_ai_line(prefs, catalog),
                value: None,
                warn: false,
            },
            SettingsItem::SectionLink {
                page: PageId::Voice,
                title: "Voice".to_owned(),
                detail: voice_detail,
                value: None,
                warn: false,
            },
            SettingsItem::SectionLink {
                page: PageId::Ask,
                title: "Ask before".to_owned(),
                detail: prefs.review_mode.summary().to_owned(),
                value: None,
                warn: false,
            },
            SettingsItem::SectionLink {
                page: PageId::Access,
                title: "Access".to_owned(),
                detail: if off {
                    "Something is off".to_owned()
                } else {
                    "Everything is on".to_owned()
                },
                value: None,
                warn: off,
            },
            SettingsItem::SectionLink {
                page: PageId::Shortcut,
                title: "Shortcut".to_owned(),
                detail: shortcut_detail,
                value: None,
                warn: prefs.shortcut_keys.is_empty() && !prefs.shortcut_fixed,
            },
        ];

        if prefs.platform != Platform::Linux {
            items.push(SettingsItem::SegmentedRow {
                title: "Show Opensky in".to_owned(),
                detail: String::new(),
                label: "Show Opensky in".to_owned(),
                options: vec![
                    SegmentOption {
                        value: "bar".to_owned(),
                        label: first_place.to_owned(),
                    },
                    SegmentOption {
                        value: "dock".to_owned(),
                        label: second_place.to_owned(),
                    },
                    SegmentOption {
                        value: "both".to_owned(),
                        label: "Both".to_owned(),
                    },
                ],
                selected: prefs.show.as_str().to_owned(),
                setting_key: "show".to_owned(),
            });
        }

        if prefs.start_at_login_available {
            items.push(SettingsItem::Toggle {
                title: "Open at login".to_owned(),
                detail: None,
                on: prefs.start_at_login,
                action: SettingsAction::StartAtLogin,
            });
        }

        items.push(SettingsItem::SectionLink {
            page: PageId::More,
            title: "More".to_owned(),
            detail: String::new(),
            value: Some(format!("Version {}", prefs.version)),
            warn: false,
        });
        items
    }

    fn render_ai(&self, catalog: &dyn ProviderCatalog) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let chat = prefs.provider == "chatgpt";
        let mut list = if chat {
            catalog.chat_models()
        } else {
            catalog
                .service_models(&prefs.provider)
                .into_iter()
                .filter(|m| !m.live || m.id == prefs.model)
                .collect()
        };
        let key = |m: &ModelOption| format!("{} {}", m.connection, m.id);
        let current = format!("{} {}", prefs.provider, prefs.model);
        if !prefs.model.is_empty()
            && !list
                .iter()
                .any(|m| m.connection == prefs.provider && m.id == prefs.model)
        {
            list.push(ModelOption {
                connection: prefs.provider.clone(),
                id: prefs.model.clone(),
                name: catalog.model_name(&prefs.model).to_owned(),
                detail: "The one you chose".to_owned(),
                live: false,
            });
        }
        let pair = catalog.live_pair(&prefs.provider);
        let live = catalog.is_live(&prefs.provider);
        let service_name = catalog.service_name(&prefs.provider);

        let mut items = vec![SettingsItem::SectionLink {
            page: PageId::Switch,
            title: service_name.to_owned(),
            detail: if prefs.configured {
                build_ai_status(prefs)
            } else {
                "Not set up yet".to_owned()
            },
            value: Some("Switch".to_owned()),
            warn: false,
        }];

        if !list.is_empty() {
            let count = list.len();
            items.push(SettingsItem::Label {
                text: "Model".to_owned(),
            });
            items.push(SettingsItem::Choices {
                label: "Model".to_owned(),
                items: list
                    .iter()
                    .enumerate()
                    .map(|(i, m)| ChoiceItem {
                        value: key(m),
                        title: m.name.clone(),
                        detail: m.detail.clone(),
                        badge: (i == 0 && count > 1 && !live).then(|| "Suggested".to_owned()),
                    })
                    .collect(),
                selected: Some(current),
                action: SettingsAction::Connect {
                    connection: prefs.provider.clone(),
                    model: prefs.model.clone(),
                },
            });
        }

        if chat
            || catalog.is_browsable(&prefs.provider)
            || matches!(prefs.provider.as_str(), "custom" | "ollama")
        {
            items.push(SettingsItem::SectionLink {
                page: PageId::Models,
                title: "More models".to_owned(),
                detail: String::new(),
                value: None,
                warn: false,
            });
        }

        if chat {
            items.push(SettingsItem::SegmentedRow {
                title: "Speed".to_owned(),
                detail: "Fast uses more of your plan".to_owned(),
                label: "Speed".to_owned(),
                options: vec![
                    SegmentOption {
                        value: String::new(),
                        label: "Normal".to_owned(),
                    },
                    SegmentOption {
                        value: "priority".to_owned(),
                        label: "Fast".to_owned(),
                    },
                ],
                selected: prefs.speed.selected_segment().to_owned(),
                setting_key: "speed".to_owned(),
            });
        }

        if let Some(pair) = pair {
            let next = if live { &pair.quiet } else { &pair.live };
            let detail = if live {
                if prefs.follows_window() {
                    format!(
                        "Your voice and the screen with the active window go to {service_name} until you stop."
                    )
                } else {
                    format!("Your voice and screen go to {service_name} while you talk")
                }
            } else {
                "Follows along as you talk. Costs more.".to_owned()
            };
            items.push(SettingsItem::Toggle {
                title: "Live conversation".to_owned(),
                detail: Some(detail),
                on: live,
                action: SettingsAction::Connect {
                    connection: next.connection.clone(),
                    model: next.id.clone(),
                },
            });
        }

        items
    }

    fn render_models(&self) -> Vec<SettingsItem> {
        vec![
            SettingsItem::SearchInput {
                placeholder: "Search models".to_owned(),
                aria_label: "Search models".to_owned(),
            },
            SettingsItem::Tip {
                text: "Looking…".to_owned(),
                warn: false,
            },
        ]
    }

    fn render_switch(&self) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let mut items = vec![
            SettingsItem::ActionLink {
                title: "ChatGPT".to_owned(),
                detail: "Uses the plan you already have".to_owned(),
                value: None,
                action: SettingsAction::OpenSetup(SetupStep::Chatgpt),
            },
            SettingsItem::ActionLink {
                title: format!("On {}", prefs.here()),
                detail: "Private and free. One 1.9 GB download.".to_owned(),
                value: None,
                action: SettingsAction::OpenSetup(SetupStep::Local),
            },
        ];

        if let Some(variable) = prefs
            .credentials
            .get("openrouter")
            .and_then(|c| c.env.as_deref())
            .filter(|v| !v.is_empty())
            && !matches!(prefs.provider.as_str(), "openrouter" | "routerlive")
        {
            let model = prefs.models.get("openrouter").cloned().unwrap_or_default();
            items.push(SettingsItem::ActionLink {
                title: "OpenRouter".to_owned(),
                detail: format!("Key from {variable}"),
                value: None,
                action: SettingsAction::ConnectAndOpenAi {
                    connection: "openrouter".to_owned(),
                    model,
                },
            });
        }

        items.push(SettingsItem::ActionLink {
            title: "API key".to_owned(),
            detail: "OpenAI, Google, OpenRouter, Vercel and more".to_owned(),
            value: None,
            action: SettingsAction::OpenSetup(SetupStep::Key),
        });
        items.push(SettingsItem::ActionLink {
            title: "Your own server".to_owned(),
            detail: "On your network or online".to_owned(),
            value: None,
            action: SettingsAction::OpenSetup(SetupStep::Server),
        });
        items.push(SettingsItem::Tip {
            text: "Your current AI stays connected until the new one works.".to_owned(),
            warn: false,
        });
        items
    }

    fn render_voice(&self, catalog: &dyn ProviderCatalog) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let mut items = vec![
            SettingsItem::Toggle {
                title: "Voice".to_owned(),
                detail: Some(
                    if prefs.voice {
                        "Say it instead of typing"
                    } else {
                        "You can still type"
                    }
                    .to_owned(),
                ),
                on: prefs.voice,
                action: SettingsAction::SetOption("voice".to_owned()),
            },
            SettingsItem::SectionLink {
                page: PageId::Language,
                title: "Language".to_owned(),
                detail: prefs.language_name(&prefs.language).to_owned(),
                value: None,
                warn: false,
            },
        ];

        if prefs.voice {
            let detail = (prefs.hears == HearingMode::Ai).then(|| {
                let service = catalog.service_name(&prefs.provider);
                if prefs.follows_window() {
                    format!(
                        "Your voice and the screen with the active window go to {service} until you stop. This can cost money."
                    )
                } else {
                    format!(
                        "Your voice and screen go to {service} until you stop. This can cost money."
                    )
                }
            });
            items.push(SettingsItem::Toggle {
                title: "Start listening when Opensky opens".to_owned(),
                detail,
                on: prefs.auto_listen,
                action: SettingsAction::SetOption("autoListen".to_owned()),
            });
        }

        if let Some(hearing) = build_hearing_control(prefs, catalog) {
            items.push(hearing);
        }
        items
    }

    fn render_language(&self) -> Vec<SettingsItem> {
        vec![SettingsItem::SearchInput {
            placeholder: format!("Search {} languages", self.prefs.languages.len()),
            aria_label: "Search languages".to_owned(),
        }]
    }

    fn render_ask(&self) -> Vec<SettingsItem> {
        let never = self.prefs.review_mode == ReviewMode::Never;
        vec![
            SettingsItem::Choices {
                label: "Ask before".to_owned(),
                items: vec![
                    ChoiceItem {
                        value: "matters".to_owned(),
                        title: "Only when it matters".to_owned(),
                        detail: "Moving, sending, buying, deleting or recording.".to_owned(),
                        badge: Some("Suggested".to_owned()),
                    },
                    ChoiceItem {
                        value: "all".to_owned(),
                        title: "Every click and keystroke".to_owned(),
                        detail: "Slower. You approve each step.".to_owned(),
                        badge: None,
                    },
                    ChoiceItem {
                        value: "never".to_owned(),
                        title: "Never".to_owned(),
                        detail: "Opensky acts without checking with you.".to_owned(),
                        badge: None,
                    },
                ],
                selected: Some(self.prefs.review_mode.as_str().to_owned()),
                action: SettingsAction::SetOption("reviewMode".to_owned()),
            },
            SettingsItem::Tip {
                text: if never {
                    "A wrong click could send, buy or delete something. Stop still works at any time."
                } else {
                    "You can always say or press Stop."
                }
                .to_owned(),
                warn: never,
            },
        ]
    }

    fn render_access(&self) -> Vec<SettingsItem> {
        let mut items: Vec<SettingsItem> = build_access_rows(&self.prefs)
            .into_iter()
            .map(SettingsItem::AccessRow)
            .collect();
        items.push(SettingsItem::Tip {
            text: format!("The test stays on {}.", self.prefs.here()),
            warn: false,
        });
        if self.check_error {
            items.push(SettingsItem::Tip {
                text: "Stop the current task and check again.".to_owned(),
                warn: false,
            });
        }
        items.push(self.check_button("Check my computer"));
        items
    }

    fn render_checks(&self) -> Vec<SettingsItem> {
        let mut items: Vec<SettingsItem> = self
            .check_results
            .iter()
            .map(|r| SettingsItem::Row {
                title: r.name.clone(),
                detail: r.detail.clone(),
                right: if r.skipped {
                    "Skipped"
                } else if r.ok {
                    "Ready"
                } else {
                    "Check"
                }
                .to_owned(),
                status: if r.skipped {
                    StatusTone::None
                } else if r.ok {
                    StatusTone::Ok
                } else {
                    StatusTone::No
                },
            })
            .collect();
        items.push(SettingsItem::Tip {
            text: format!(
                "No typing, clicks or recording. Results stay on {}.",
                self.prefs.here()
            ),
            warn: false,
        });
        if self.check_error {
            items.push(SettingsItem::Tip {
                text: "Stop the current task and check again.".to_owned(),
                warn: false,
            });
        }
        items.push(self.check_button("Check again"));
        items
    }

    fn render_shortcut(&self) -> Vec<SettingsItem> {
        if self.prefs.shortcut_fixed {
            return vec![SettingsItem::Tip {
                text: "Your desktop doesn’t let apps set this. Add a shortcut in its keyboard settings that opens Opensky.".to_owned(),
                warn: false,
            }];
        }
        let has_keys = !self.prefs.shortcut_keys.is_empty();
        vec![
            SettingsItem::KeyCaps {
                keys: self.prefs.shortcut_keys.clone(),
                recording: false,
            },
            SettingsItem::Tip {
                text: if has_keys {
                    "Opens and hides Opensky from any app."
                } else {
                    "Not set"
                }
                .to_owned(),
                warn: !has_keys,
            },
            SettingsItem::Buttons {
                buttons: vec![ActionButton {
                    style: ButtonStyle::Secondary,
                    label: "Change".to_owned(),
                    disabled: false,
                    action: SettingsAction::RecordShortcut,
                }],
            },
        ]
    }

    fn render_more(&self) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let mut items = vec![
            SettingsItem::SectionLink {
                page: PageId::Commands,
                title: "What you can say".to_owned(),
                detail: "Quick commands that skip your AI".to_owned(),
                value: None,
                warn: false,
            },
            SettingsItem::SectionLink {
                page: PageId::Instructions,
                title: "Instructions".to_owned(),
                detail: "How Opensky should work with you".to_owned(),
                value: None,
                warn: false,
            },
        ];

        if !prefs.screens.is_empty() {
            items.push(SettingsItem::Label {
                text: "Screen to share until you quit".to_owned(),
            });
            items.push(SettingsItem::Choices {
                label: "Screen to share until you quit".to_owned(),
                items: prefs
                    .screens
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        if s.id == "auto" {
                            ChoiceItem {
                                value: s.id.clone(),
                                title: "The screen I’m using".to_owned(),
                                detail: "Follows the window you work in".to_owned(),
                                badge: None,
                            }
                        } else {
                            let resolution = format!("{} × {}", s.width, s.height);
                            let detail = if s.label.is_empty() {
                                resolution
                            } else {
                                format!("{} · {resolution}", s.label)
                            };
                            ChoiceItem {
                                value: s.id.clone(),
                                title: if s.main {
                                    "Main screen".to_owned()
                                } else {
                                    format!("Screen {i}")
                                },
                                detail,
                                badge: None,
                            }
                        }
                    })
                    .collect(),
                selected: prefs.selected_screen_id().map(str::to_owned),
                action: SettingsAction::SetOption("workScreen".to_owned()),
            });
        }

        if prefs.platform == Platform::Linux {
            items.push(SettingsItem::SegmentedRow {
                title: "Pause when I move the mouse".to_owned(),
                detail: String::new(),
                label: "Pause when I move the mouse".to_owned(),
                options: vec![
                    SegmentOption {
                        value: "sensitive".to_owned(),
                        label: "Easily".to_owned(),
                    },
                    SegmentOption {
                        value: "standard".to_owned(),
                        label: "Normal".to_owned(),
                    },
                    SegmentOption {
                        value: "controller".to_owned(),
                        label: "Less".to_owned(),
                    },
                ],
                selected: prefs.pointer_mode.as_str().to_owned(),
                setting_key: "pointerMode".to_owned(),
            });
        }

        if prefs.window_supported || prefs.one_window {
            items.push(SettingsItem::Toggle {
                title: "One window only".to_owned(),
                detail: Some(
                    if prefs.one_window {
                        "Focus the window, open the bar with your shortcut and type “use this window”."
                    } else {
                        "Keep other windows out of view."
                    }
                    .to_owned(),
                ),
                on: prefs.one_window,
                action: SettingsAction::SetOption("oneWindow".to_owned()),
            });
        }

        items.push(SettingsItem::Toggle {
            title: "Slower mouse".to_owned(),
            detail: Some("So you can follow along".to_owned()),
            on: prefs.slow,
            action: SettingsAction::SetOption("slow".to_owned()),
        });

        if prefs.control_names {
            items.push(SettingsItem::Toggle {
                title: "Share button names".to_owned(),
                detail: Some(
                    "Helps your AI find things. Names can include private text.".to_owned(),
                ),
                on: prefs.share_controls,
                action: SettingsAction::SetOption("shareControls".to_owned()),
            });
        }

        items.push(SettingsItem::SectionLink {
            page: PageId::Updates,
            title: "Updates".to_owned(),
            detail: String::new(),
            value: None,
            warn: false,
        });
        items.push(SettingsItem::ActionLink {
            title: "Set up again".to_owned(),
            detail: String::new(),
            value: None,
            action: SettingsAction::OpenSetup(SetupStep::Welcome),
        });
        items
    }

    fn render_commands(&self) -> Vec<SettingsItem> {
        const BUILTIN: &[(&str, &str)] = &[
            ("“Scroll down”", "Any page"),
            ("“Open Calculator”", "Any app"),
            ("“Press Command A”", "Any keys"),
            ("“Type Hello”", "Where you’re typing"),
            ("“Show numbers”", "Then “Click 6”"),
            ("“Point to the Search button”", ""),
            ("“Take a screenshot”", "To the clipboard"),
            ("“Record 10”", "Seconds of video"),
        ];
        let own = (self.prefs.language != "en")
            .then(|| {
                self.prefs
                    .languages
                    .iter()
                    .find(|l| l.id == self.prefs.language)
            })
            .flatten();
        let mut items = Vec::with_capacity(BUILTIN.len() + own.map_or(0, |l| l.examples.len()));
        if let Some(own) = own {
            for text in &own.examples {
                items.push(CommandExample {
                    say: format!("“{text}”"),
                    description: String::new(),
                });
            }
        }
        for (say, desc) in BUILTIN {
            items.push(CommandExample {
                say: (*say).to_owned(),
                description: (*desc).to_owned(),
            });
        }
        vec![
            SettingsItem::Commands { items },
            SettingsItem::Tip {
                text: "These happen right away, without your AI.".to_owned(),
                warn: false,
            },
        ]
    }

    fn render_instructions(&self, catalog: &dyn ProviderCatalog) -> Vec<SettingsItem> {
        let value = self
            .draft_instructions
            .clone()
            .unwrap_or_else(|| self.prefs.preferences.clone());
        vec![
            SettingsItem::Textarea {
                aria_label: "Instructions".to_owned(),
                placeholder: "For example: use metric units, and keep emails short.".to_owned(),
                max_length: MAX_INSTRUCTIONS_LEN,
                value,
            },
            SettingsItem::Tip {
                text: format!(
                    "Sent to {} with your requests. Don’t put passwords here.",
                    catalog.service_name(&self.prefs.provider)
                ),
                warn: false,
            },
            SettingsItem::Buttons {
                buttons: vec![ActionButton {
                    style: ButtonStyle::Primary,
                    label: "Save".to_owned(),
                    disabled: false,
                    action: SettingsAction::SaveInstructions,
                }],
            },
        ]
    }

    fn render_updates(&self) -> Vec<SettingsItem> {
        let prefs = &self.prefs;
        let mut items = vec![SettingsItem::Row {
            title: format!("Opensky {}", prefs.version),
            detail: prefs.update_progress.clone(),
            right: String::new(),
            status: StatusTone::None,
        }];
        if prefs.packaged {
            items.push(SettingsItem::Toggle {
                title: if prefs.updates_itself {
                    "Update automatically"
                } else {
                    "Check every day"
                }
                .to_owned(),
                detail: None,
                on: prefs.automatic_updates,
                action: SettingsAction::SetOption("automaticUpdates".to_owned()),
            });
        }
        items.push(SettingsItem::Buttons {
            buttons: vec![ActionButton {
                style: ButtonStyle::Secondary,
                label: "Check now".to_owned(),
                disabled: false,
                action: SettingsAction::CheckUpdates,
            }],
        });
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prefs() -> SettingsPrefs {
        SettingsPrefs {
            platform: Platform::Win32,
            configured: true,
            provider: "chatgpt".to_owned(),
            model: "gpt-6.1-terra".to_owned(),
            voice: true,
            hears: HearingMode::Here,
            language: "en".to_owned(),
            languages: vec![
                LanguageOption {
                    id: "en".to_owned(),
                    label: "English".to_owned(),
                    native: "English".to_owned(),
                    whisper: true,
                    examples: vec!["Ignore on en".to_owned()],
                },
                LanguageOption {
                    id: "ja".to_owned(),
                    label: "Japanese".to_owned(),
                    native: "日本語".to_owned(),
                    whisper: true,
                    examples: vec!["下にスクロール".to_owned()],
                },
                LanguageOption {
                    id: "xx".to_owned(),
                    label: "xx".to_owned(),
                    native: String::new(),
                    whisper: false,
                    examples: Vec::new(),
                },
            ],
            version: "0.3.1".to_owned(),
            ..SettingsPrefs::default()
        }
    }

    #[test]
    fn platform_phrases_and_places() {
        assert_eq!(Platform::from_id("darwin").computer_phrase(), "this Mac");
        assert_eq!(Platform::from_id("win32").computer_phrase(), "this PC");
        assert_eq!(
            Platform::from_id("linux").computer_phrase(),
            "this computer"
        );
        assert_eq!(Platform::Darwin.presence_places(), ("Menu bar", "Dock"));
        assert_eq!(Platform::Win32.presence_places(), ("Tray", "Taskbar"));
    }

    #[test]
    fn access_rows_follow_platform_rules() {
        let mut prefs = sample_prefs();
        prefs.permissions = PermissionSnapshot {
            input: PermissionState::Settings,
            screen: PermissionState::Restricted,
            mic: PermissionState::Allow,
        };
        let win_rows = build_access_rows(&prefs);
        assert_eq!(win_rows.len(), 1);
        assert_eq!(win_rows[0].title, "Microphone");
        assert!(win_rows[0].off);
        assert!(!win_rows[0].open_setup_access);
        assert_eq!(win_rows[0].action_label.as_deref(), Some("Turn on"));

        prefs.voice = false;
        assert!(build_access_rows(&prefs).is_empty());

        prefs.voice = true;
        prefs.platform = Platform::Darwin;
        let mac_rows = build_access_rows(&prefs);
        assert_eq!(mac_rows.len(), 3);
        assert!(!mac_rows[0].open_setup_access);
        assert!(mac_rows[1].open_setup_access);
        assert!(mac_rows[2].disabled);
        assert_eq!(
            mac_rows[2].detail,
            "Turned off by whoever manages this computer"
        );

        prefs.platform = Platform::Linux;
        prefs.permissions.input = PermissionState::Help;
        let linux_rows = build_access_rows(&prefs);
        assert_eq!(linux_rows[1].action, PermissionAction::Help);
        assert_eq!(linux_rows[1].action_label.as_deref(), Some("Help"));
        assert_eq!(linux_rows[2].action, PermissionAction::Help);
    }

    #[test]
    fn ai_line_and_status_variants() {
        let catalog = DefaultProviderCatalog;
        let mut prefs = sample_prefs();
        assert_eq!(build_ai_line(&prefs, &catalog), "ChatGPT, GPT-6.1 Terra");
        assert_eq!(build_ai_status(&prefs), "Signed in");

        prefs.configured = false;
        assert_eq!(build_ai_line(&prefs, &catalog), "Not set up yet");

        prefs.configured = true;
        prefs.provider = "ollama".to_owned();
        prefs.model = String::new();
        assert_eq!(build_ai_line(&prefs, &catalog), "Ollama");
        assert_eq!(build_ai_status(&prefs), "On this PC");

        prefs.provider = "custom".to_owned();
        prefs.custom_base_url = "http://localhost:1234/v1".to_owned();
        assert_eq!(build_ai_status(&prefs), "http://localhost:1234/v1");

        prefs.provider = "openrouter".to_owned();
        prefs.credentials.insert(
            "openrouter".to_owned(),
            CredentialInfo {
                env: Some("OPENROUTER_API_KEY".to_owned()),
            },
        );
        assert_eq!(build_ai_status(&prefs), "Key from OPENROUTER_API_KEY");

        prefs.credentials.clear();
        assert_eq!(build_ai_status(&prefs), "Key saved on this PC");
    }

    #[test]
    fn hearing_control_toggle_vs_tip() {
        let catalog = DefaultProviderCatalog;
        let mut prefs = sample_prefs();
        match build_hearing_control(&prefs, &catalog) {
            Some(SettingsItem::Toggle { on, detail, .. }) => {
                assert!(on);
                assert_eq!(detail.as_deref(), Some("The sound is never saved or sent"));
            }
            other => panic!("expected toggle, got {other:?}"),
        }
        prefs.voice = false;
        assert!(build_hearing_control(&prefs, &catalog).is_none());

        prefs.voice = true;
        prefs.provider = "gemini".to_owned();
        prefs.hears = HearingMode::Ai;
        match build_hearing_control(&prefs, &catalog) {
            Some(SettingsItem::Tip { text, warn }) => {
                assert!(!warn);
                assert_eq!(text, "Google hears you directly while you talk.");
            }
            other => panic!("expected tip, got {other:?}"),
        }
    }

    #[test]
    fn filter_models_caps_and_empty_tips() {
        let catalog = DefaultProviderCatalog;
        let models: Vec<ModelOption> = (0..80)
            .map(|i| ModelOption {
                connection: "openrouter".to_owned(),
                id: format!("org/model-{i}"),
                name: format!("Model {i}"),
                detail: String::new(),
                live: false,
            })
            .collect();
        let res = filter_models(&models, "  MODEL- ", "openrouter", &catalog);
        assert_eq!(res.items.len(), MAX_MODEL_RESULTS);
        assert!(res.empty_tip.is_none());

        let none_custom = filter_models(&models, "zzz", "custom", &catalog);
        assert_eq!(
            none_custom.empty_tip.as_deref(),
            Some("Nothing found. Try another name.")
        );
        let none_other = filter_models(&models, "zzz", "openrouter", &catalog);
        assert_eq!(
            none_other.empty_tip.as_deref(),
            Some("Nothing found. Only models that can see are listed.")
        );
    }

    #[test]
    fn filter_languages_hides_code_only_and_marks_typing_only() {
        let prefs = sample_prefs();
        let all = filter_languages(&prefs, "");
        assert_eq!(all.items[0].value, "auto");
        assert_eq!(all.items[0].badge.as_deref(), Some("Suggested"));
        assert!(!all.items.iter().any(|i| i.value == "xx"));

        let by_code = filter_languages(&prefs, "xx");
        assert_eq!(by_code.items.len(), 1);
        assert_eq!(by_code.items[0].detail, "Typing only");

        let miss = filter_languages(&prefs, "klingon");
        assert_eq!(
            miss.empty_tip.as_deref(),
            Some("No language with that name.")
        );
    }

    #[test]
    fn shortcut_key_mapping_and_warnings() {
        assert_eq!(electron_key_name("Space"), Some("Space"));
        assert_eq!(electron_key_name("KeyK"), Some("K"));
        assert_eq!(electron_key_name("Digit7"), Some("7"));
        assert_eq!(electron_key_name("F12"), Some("F12"));
        assert_eq!(electron_key_name("ArrowUp"), Some("Up"));
        assert_eq!(electron_key_name("ShiftLeft"), None);

        let key = KeyInput {
            code: "KeyK".to_owned(),
            meta_key: true,
            ctrl_key: true,
            alt_key: false,
            shift_key: true,
            repeat: false,
        };
        assert_eq!(
            format_accelerator(Platform::Darwin, &key).as_deref(),
            Some("Command+Control+Shift+K")
        );
        assert_eq!(
            format_accelerator(Platform::Win32, &key).as_deref(),
            Some("Super+Control+Shift+K")
        );
        let repeat = KeyInput {
            repeat: true,
            ..key
        };
        assert_eq!(format_accelerator(Platform::Win32, &repeat), None);

        assert_eq!(
            format_shortcut_warning(
                Platform::Darwin,
                &ShortcutChangeResult {
                    error: Some(ShortcutErrorKind::Unsuitable),
                    ..Default::default()
                }
            ),
            "Hold Control, Option or Command and press another key with it."
        );
        assert_eq!(
            format_shortcut_warning(
                Platform::Win32,
                &ShortcutChangeResult {
                    error: Some(ShortcutErrorKind::Conflict),
                    owner: Some("input".to_owned()),
                    ..Default::default()
                }
            ),
            "switching keyboards already uses this one. Pick another."
        );
        assert_eq!(
            format_shortcut_warning(
                Platform::Win32,
                &ShortcutChangeResult {
                    error: Some(ShortcutErrorKind::Conflict),
                    owner: Some("system".to_owned()),
                    ..Default::default()
                }
            ),
            "Another app already uses this one. Pick another."
        );
    }

    #[test]
    fn controller_navigation_scroll_and_leave_guards() {
        let mut prefs = sample_prefs();
        prefs.wayland = true;
        let mut ctrl = SettingsController::new(prefs.clone());
        assert!(!ctrl.open(None));

        prefs.wayland = false;
        ctrl.apply_prefs(prefs);
        assert!(ctrl.open_by_name("nonexistent"));
        assert_eq!(ctrl.page(), Some(PageId::Main));

        ctrl.set_scroll_top(120);
        ctrl.go(PageId::More);
        assert_eq!(ctrl.page(), Some(PageId::More));
        assert_eq!(ctrl.scroll_top(), 0);
        ctrl.back();
        assert_eq!(ctrl.page(), Some(PageId::Main));
        assert_eq!(ctrl.scroll_top(), 120);

        ctrl.go(PageId::Instructions);
        assert!(!ctrl.apply_prefs(sample_prefs()));
        ctrl.set_draft_instructions(Some("Use metric units".to_owned()));
        let (outcome, _) = ctrl.leave_settings();
        assert_eq!(outcome, LeaveOutcome::KeptOpen);

        ctrl.set_draft_instructions(None);
        let (outcome, effects) = ctrl.leave_settings();
        assert_eq!(outcome, LeaveOutcome::Closed);
        assert!(effects.contains(&SettingsEffect::FocusBarInput));
        assert!(ctrl.is_hidden());
    }

    #[test]
    fn controller_stale_check_and_shortcut_recording() {
        let mut ctrl = SettingsController::new(sample_prefs());
        ctrl.open(Some(PageId::Access));
        let visit = ctrl.begin_check().expect("should start check");
        assert!(ctrl.begin_check().is_none());
        ctrl.go(PageId::Main);
        assert!(!ctrl.finish_check(
            visit,
            Ok(vec![CheckResult {
                name: "Screen".to_owned(),
                detail: "OK".to_owned(),
                ok: true,
                skipped: false,
            }])
        ));
        assert!(ctrl.check_results().is_empty());

        ctrl.go(PageId::Shortcut);
        let token = ctrl.begin_shortcut_recording().expect("start recording");
        assert!(ctrl.shortcut_recording_view(token).is_some());
        let (leave, _) = ctrl.leave_settings();
        assert_eq!(leave, LeaveOutcome::KeptOpen);

        let (key_out, effects) = ctrl.handle_shortcut_key(&KeyInput {
            code: "KeyO".to_owned(),
            ctrl_key: true,
            ..Default::default()
        });
        assert_eq!(
            key_out,
            ShortcutKeyOutcome::Captured {
                accelerator: "Control+O".to_owned()
            }
        );
        assert_eq!(
            effects,
            vec![SettingsEffect::ChangeShortcut("Control+O".to_owned())]
        );
        assert!(!ctrl.is_recording());
    }

    #[test]
    fn render_all_pages_and_warm_condition() {
        let catalog = DefaultProviderCatalog;
        let mut prefs = sample_prefs();
        prefs.onboarded = true;
        assert!(prefs.should_warm_on_startup());
        prefs.auto_listen = true;
        assert!(!prefs.should_warm_on_startup());

        prefs.speed = SpeedMode::Ultrafast;
        prefs.language = "ja".to_owned();
        prefs.credentials.insert(
            "openrouter".to_owned(),
            CredentialInfo {
                env: Some("OPENROUTER_API_KEY".to_owned()),
            },
        );
        prefs.screens = vec![
            ScreenOption {
                id: "auto".to_owned(),
                selected: true,
                ..Default::default()
            },
            ScreenOption {
                id: "display-1".to_owned(),
                main: false,
                label: "Studio".to_owned(),
                width: 2560,
                height: 1440,
                selected: false,
            },
        ];
        prefs.packaged = true;
        prefs.control_names = true;
        prefs.window_supported = true;
        prefs.platform = Platform::Linux;

        let ctrl = SettingsController::new(prefs);
        for page in [
            PageId::Main,
            PageId::Ai,
            PageId::Models,
            PageId::Switch,
            PageId::Voice,
            PageId::Language,
            PageId::Ask,
            PageId::Access,
            PageId::Checks,
            PageId::Shortcut,
            PageId::More,
            PageId::Commands,
            PageId::Instructions,
            PageId::Updates,
        ] {
            let view = ctrl.render_page(page, &catalog);
            assert_eq!(view.page, page);
            assert!(!view.items.is_empty(), "page {page:?} should not be empty");
        }

        let ai_view = ctrl.render_page(PageId::Ai, &catalog);
        let speed_item = ai_view.items.iter().find_map(|item| match item {
            SettingsItem::SegmentedRow {
                setting_key,
                selected,
                ..
            } if setting_key == "speed" => Some(selected.as_str()),
            _ => None,
        });
        assert_eq!(speed_item, Some("priority"));

        let cmds_view = ctrl.render_page(PageId::Commands, &catalog);
        match &cmds_view.items[0] {
            SettingsItem::Commands { items } => {
                assert_eq!(items[0].say, "“下にスクロール”");
                assert_eq!(items.len(), 9);
            }
            other => panic!("expected commands, got {other:?}"),
        }

        assert_eq!(compute_opener_scroll(0, 0.0, 200.0, 240.0, 280.0, 0), 80);
    }
}
