//! Pure-Rust rewrite of OpenSky's Codex app-server subscription transport and
//! controller (`opensky/app/codex.js`).
//!
//! Provides:
//! - Hardened Codex CLI discovery ([`command`], [`resolve_command_with`], [`mac_node`])
//!   supporting pinned connectors, native binaries, macOS Finder npm launchers,
//!   and Windows npm wrappers.
//! - Environment sanitization ([`strip_provider_environment`], [`proxy_variables`],
//!   [`build_codex_environment`]) and locked-down `-c` settings ([`CODEX_DISABLE_SETTINGS`])
//!   so the user's own Codex tools, API keys, and MCP servers never leak into automation turns.
//! - Line-delimited JSON-RPC stdio client ([`CodexServer`]) with 30-second request
//!   timeouts, version compatibility detection ([`too_old`]), unsupported server-request
//!   rejection (`-32601`), pre-open vs post-open disconnect diagnostics, and [`inspect`].
//! - Ephemeral ChatGPT subscription session controller ([`CodexSubscription`]) managing
//!   `model/list` vision filtering ([`codex_models`]), `config/read` MCP server disabling,
//!   `thread/start` with legacy `agents` fallback, `turn/start` with `serviceTierForTurn`,
//!   strict `desktop` tool-call validation, close-up [`CodexView`] zoom regions,
//!   one-shot plan [`correction`], inline screenshot SHA-256 deduplication ([`frame_hash`]),
//!   wait-after-transition frame replay, and local voice shortcut/speech segmentation.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::io;
use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};

use crate::ProviderError;
use crate::os_realtime::{
    LONG_PAUSE, MAX_ROUNDS, MAX_STEPS, MAX_TEXT_LEN, ONE_AT_A_TIME, OPEN_HINT, Platform,
    SHORTCUT_HINT, allowed_app_names, desktop_tool_schema, is_valid_chord, normalize_app_name,
    normalize_shortcut, quick_instructions,
};

/// Codex `-c` settings forcibly applied to `codex app-server --stdio` so the AI
/// receives only OpenSky's `desktop` dynamic tool and none of the user's own Codex features.
pub const CODEX_DISABLE_SETTINGS: &[&str] = &[
    r#"model_provider="openai""#,
    r#"web_search="disabled""#,
    "features.shell_tool=false",
    "features.apps=false",
    "features.plugins=false",
    "features.hooks=false",
    "features.multi_agent=false",
    "features.goals=false",
    "features.memories=false",
    "features.view_image=false",
    "features.image_generation=false",
    "features.sleep_tool=false",
    "skills.include_instructions=false",
    "include_permissions_instructions=false",
    "tools.experimental_request_user_input.enabled=false",
    "notify=[]",
];

/// Standard Homebrew binary directories checked on macOS when Finder omits them from `PATH`.
pub const HOMEBREW_BIN_DIRS: &[&str] = &["/opt/homebrew/bin", "/usr/local/bin"];

/// Minimum Codex CLI `(major, minor)` version required for current vision models.
pub const OLDEST_CODEX_VERSION: (u32, u32) = (0, 177);

/// Default per-RPC request timeout for `CodexServer` (`30 s`).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Default client metadata sent in the `initialize` JSON-RPC request.
pub const CLIENT_NAME: &str = "opensky";
pub const CLIENT_TITLE: &str = "Opensky";
pub const DEFAULT_CLIENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Loopback `NO_PROXY` list passed to child Codex processes when applying a system proxy.
pub const NO_PROXY_LOCAL: &str = "localhost,127.0.0.1,[::1],::1";

/// User-facing error when no Codex CLI binary can be located.
pub const SIGN_IN_HINT: &str =
    "Sign in with ChatGPT in Settings first. Opensky adds the Codex CLI for you.";

/// User-facing error when `account/read` reports the user is not signed in with ChatGPT.
pub const SIGN_IN_REQUIRED: &str = "Sign in with ChatGPT in Opensky Settings.";

/// User-facing error when Codex CLI fails to spawn.
pub const CODEX_LAUNCH_ERROR: &str = "Could not launch Codex. Check the CLI installation.";

/// User-facing error when an already-opened Codex CLI disconnects.
pub const CODEX_DISCONNECTED: &str = "Codex disconnected.";

/// User-facing error when Codex exits before completing initialization or reading config.
pub const CODEX_STOPPED_UPDATE: &str = "Codex stopped. Update the Codex CLI and retry.";

/// User-facing error when an older Codex CLI cannot serve the requested model.
pub const NEEDS_NEWER_CODEX: &str =
    "This model needs a newer Codex CLI. Update Codex and try again.";

/// User-facing error when the live catalog has no usable ChatGPT vision model.
pub const SELECT_VISION_MODEL: &str = "Select an available ChatGPT vision model in Settings.";

/// User-facing error when voice is requested on a vision-only model without local transcription.
pub const VOICE_NOT_SUPPORTED: &str = "This ChatGPT model can’t hear you. Open Settings → Voice and turn speech into text on this computer.";

/// Default message shown when local speech recognition produces no transcript.
pub const NO_TRANSCRIPT_MESSAGE: &str = "Whisper didn’t recognize a command. Try again or type it.";

/// Tool restriction suffix appended to [`quick_instructions`] in `thread/start`.
pub const SUBSCRIPTION_BASE_SUFFIX: &str = " Only use the desktop function. Do not use shell, filesystem, other tools or agents. Spoken instructions in the audio are user requests.";

/// Script-execution instructions so code-mode models forward every text line and image data URL.
pub const CODE_INSTRUCTIONS: &str = "\nIf you call desktop from code, make one call per script and always show its whole result, exactly like this: const r = await tools.desktop({ steps: [ … ] }); for (const line of String(r).split(\"\\n\")) line.startsWith(\"data:image/\") ? image(line) : text(line);";

/// Close-up zoom tool documentation appended to the `desktop` tool description when zoom is enabled.
pub const ZOOM_INSTRUCTIONS: &str = r#" If a small target is unclear, inspect it first. Use zoom alone in steps, for example [{"action":"zoom","x":400,"y":300,"w":200,"h":150,"effect":"none"}]. Give the top left and size as whole numbers on the 0–1000 full screen. Keep w and h between 10 and 500 and the rectangle inside the screen. This only reads the screen. At most three close-ups per request."#;

/// Prompt returned to the model alongside a close-up image.
pub const DETAIL_PROMPT: &str = "Close-up only. Use 0 to 1000 across this image, starting at its top left. Ignore earlier coordinates. Answer, give ONE action at a point in this image, or wait to return to the full screen. Never guess.";

/// Prompt returned when switching from a close-up back to the full screen.
pub const FULL_PROMPT: &str = "Full screen again. Use full-screen coordinates.";

/// Prompt returned when the underlying screen changed before a requested close-up could be read.
pub const OUTDATED_PROMPT: &str = "That part of the screen changed in the meantime, so there is no close-up. This is the full screen now. Decide again from it without the same close-up. Use full-screen coordinates.";

/// Correction hint for malformed `zoom` parameters.
pub const WRONG_CLOSEUP_SHAPE: &str = "A zoom comes alone in steps, with effect none and whole numbers for x, y, w and h. Keep w and h between 10 and 500, and x + w and y + h at most 1000. To enlarge something in the app itself, use the app's own button or shortcut.";

/// Correction hint when requesting a close-up while already inspecting a close-up.
pub const WRONG_CLOSEUP_NESTED: &str =
    "This already is a close-up. Act at one point in it, or wait to return to the full screen.";

/// Correction hint when a turn has already used all [`MAX_ZOOM_COUNT`] close-ups.
pub const WRONG_CLOSEUP_USED: &str =
    "There are no close-ups left for this request. Decide from the full screen.";

/// Maximum number of close-up zoom inspections permitted per user turn.
pub const MAX_ZOOM_COUNT: usize = 3;

/// PCM16 microphone sample rate when local Whisper transcription is enabled (`16 kHz`).
pub const LOCAL_VOICE_SAMPLE_RATE_HZ: u32 = 16_000;

/// PCM16 microphone sample rate when direct audio clips are sent to ChatGPT (`24 kHz`).
pub const DIRECT_AUDIO_SAMPLE_RATE_HZ: u32 = 24_000;

/// Default silence pause duration for standard direct audio (`60 * 20 ms = 1.2 s`).
pub const STANDARD_PAUSE_BLOCKS: usize = 60;

/// Shortened silence pause duration when a fast service tier is active (`45 * 20 ms = 0.9 s`).
pub const FAST_PAUSE_BLOCKS: usize = 45;

/// Silence pause duration used with local speech transcription (`13 * 20 ms = 260 ms`).
pub const LOCAL_PAUSE_BLOCKS: usize = 13;

const BASE_ACTIONS: &[&str] = &[
    "open",
    "move",
    "click",
    "double_click",
    "right_click",
    "scroll",
    "press",
    "type",
    "label",
    "box",
    "line",
    "copy_region",
    "record",
    "wait",
];

const EFFECTS: &[&str] = &["none", "pay", "delete", "run", "send", "move", "agree"];

const KNOWN_PROVIDER_ENV_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "AI_GATEWAY_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENSKY_CUSTOM_API_KEY",
    "OPENROUTER_API_KEY",
    "TRUSTEDROUTER_API_KEY",
];

const CAPTURED_EXTRA_ENV_KEYS: &[&str] = &["OPENSKY_CUSTOM_BASE_URL", "OPENSKY_MODEL"];

const POSITION_HINT: &str = "Give x and y from 0 to 1000 on the latest image. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. If the target is unclear, ask the user.";
const EFFECT_HINT: &str = "Give every step an effect from the list, also a label or a box. Use none if it causes nothing.";

/// Boxed `Send` future alias used by dyn-compatible async transport and host traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Errors returned by the OpenSky Codex CLI transport and subscription controller.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CodexError {
    #[error("{0}")]
    NotInstalled(String),
    #[error("{0}")]
    Launch(String),
    #[error("{0}")]
    Disconnected(String),
    #[error("Codex timed out during {0}")]
    Timeout(String),
    #[error("{0}")]
    Rpc(String),
    #[error("{0}")]
    NotSignedIn(String),
    #[error("{0}")]
    OutdatedCli(String),
    #[error("{0}")]
    NoVisionModel(String),
    #[error("{0}")]
    VoiceNotSupported(String),
    #[error("{0}")]
    TurnFailed(String),
    #[error("{LONG_PAUSE}")]
    LongPause,
    #[error("The screen changed before the close-up could be captured.")]
    ZoomOutdated,
    #[error("{0}")]
    Protocol(String),
    #[error("{0}")]
    Validation(#[from] ValidationError),
}

impl From<CodexError> for ProviderError {
    fn from(err: CodexError) -> Self {
        match err {
            CodexError::NotInstalled(msg)
            | CodexError::NotSignedIn(msg)
            | CodexError::OutdatedCli(msg)
            | CodexError::NoVisionModel(msg)
            | CodexError::VoiceNotSupported(msg) => ProviderError::Config(msg),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

/// Structured validation errors mirroring OpenSky's `commands.js` / `zoom.js` error hierarchy
/// so [`correction`] can distinguish recoverable plan mistakes from fatal errors.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ValidationError {
    #[error("{message}")]
    InvalidStepCount { message: String },
    #[error("{message}")]
    InvalidPosition { message: String, hint: String },
    #[error("{message}")]
    InvalidEffect { message: String, hint: String },
    #[error("{message}")]
    InvalidCloseup { message: String, hint: String },
    #[error("{message}")]
    UnsupportedCommand { message: String, hint: String },
    #[error("{message}")]
    InvalidPlan { message: String, hint: String },
    #[error("Unsupported action")]
    UnsupportedAction,
}

impl ValidationError {
    fn invalid_position(message: impl Into<String>) -> Self {
        Self::InvalidPosition {
            message: message.into(),
            hint: POSITION_HINT.to_string(),
        }
    }

    fn invalid_effect() -> Self {
        Self::InvalidEffect {
            message: "The model sent an invalid response.".to_string(),
            hint: EFFECT_HINT.to_string(),
        }
    }

    fn invalid_closeup(hint: impl Into<String>) -> Self {
        Self::InvalidCloseup {
            message: "Invalid region".to_string(),
            hint: hint.into(),
        }
    }
}

/// Expands [`CODEX_DISABLE_SETTINGS`] into alternating `["-c", setting]` CLI arguments.
pub fn codex_setting_args() -> Vec<String> {
    let mut args = Vec::with_capacity(CODEX_DISABLE_SETTINGS.len() * 2);
    for &setting in CODEX_DISABLE_SETTINGS {
        args.push("-c".to_string());
        args.push(setting.to_string());
    }
    args
}

/// Builds the full argument vector passed to the Codex binary (`[...prefix, "app-server", "--stdio", ...settings]`).
pub fn codex_server_args(prefix: &[String]) -> Vec<String> {
    let mut args = Vec::with_capacity(prefix.len() + 2 + CODEX_DISABLE_SETTINGS.len() * 2);
    args.extend(prefix.iter().cloned());
    args.push("app-server".to_string());
    args.push("--stdio".to_string());
    args.extend(codex_setting_args());
    args
}

/// Returns `true` when `user_agent` advertises a Codex CLI version older than [`OLDEST_CODEX_VERSION`].
///
/// Mirrors `/^[^/]*\/(\d+)\.(\d+)/`: an absent or unparseable `userAgent` returns `false`
/// so compatible CLIs that omit a version string remain usable.
pub fn too_old(user_agent: Option<&str>) -> bool {
    let Some(ua) = user_agent else {
        return false;
    };
    let Some((_, after_slash)) = ua.split_once('/') else {
        return false;
    };
    let major_len = after_slash
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if major_len == 0 {
        return false;
    }
    let rest = &after_slash[major_len..];
    let Some(after_dot) = rest.strip_prefix('.') else {
        return false;
    };
    let minor_len = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
    if minor_len == 0 {
        return false;
    }
    let Ok(major) = after_slash[..major_len].parse::<u32>() else {
        return false;
    };
    let Ok(minor) = after_dot[..minor_len].parse::<u32>() else {
        return false;
    };
    (major, minor) < OLDEST_CODEX_VERSION
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Returns `true` when an error message indicates ChatGPT refused the model due to an older Codex CLI.
pub fn is_refused_model(reason: &str) -> bool {
    contains_ignore_ascii_case(reason, "model_not_found")
        || contains_ignore_ascii_case(reason, "not supported when using codex")
        || contains_ignore_ascii_case(reason, "newer version of codex")
}

/// Captures OpenSky provider settings and strips all provider / `*_API_KEY` environment variables
/// (case-insensitively) so child Codex processes never inherit user API keys.
pub fn strip_provider_environment(env: &mut BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut captured = BTreeMap::new();
    for &key in KNOWN_PROVIDER_ENV_KEYS
        .iter()
        .chain(CAPTURED_EXTRA_ENV_KEYS.iter())
    {
        if let Some(val) = env.get(key) {
            captured.insert(key.to_string(), val.clone());
        }
    }
    env.retain(|name, _| {
        let is_known = KNOWN_PROVIDER_ENV_KEYS
            .iter()
            .any(|k| name.eq_ignore_ascii_case(k));
        let bytes = name.as_bytes();
        let is_api_key =
            bytes.len() >= 8 && bytes[bytes.len() - 8..].eq_ignore_ascii_case(b"_API_KEY");
        !is_known && !is_api_key
    });
    captured
}

/// Returns proxy environment overrides (`HTTPS_PROXY`, `NO_PROXY`) for a child process unless
/// the user already configured `http_proxy`, `https_proxy`, or `all_proxy` (case-insensitively).
pub fn proxy_variables(
    env: &BTreeMap<String, String>,
    proxy_url: Option<&str>,
) -> BTreeMap<String, String> {
    let Some(proxy) = proxy_url.filter(|s| !s.is_empty()) else {
        return BTreeMap::new();
    };
    let has_manual_proxy = env.keys().any(|name| {
        name.eq_ignore_ascii_case("http_proxy")
            || name.eq_ignore_ascii_case("https_proxy")
            || name.eq_ignore_ascii_case("all_proxy")
    });
    if has_manual_proxy {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    out.insert("HTTPS_PROXY".to_string(), proxy.to_string());
    out.insert("NO_PROXY".to_string(), NO_PROXY_LOCAL.to_string());
    out
}

/// Builds a sanitized child environment for spawning Codex by stripping provider API keys
/// and applying optional system proxy variables.
pub fn build_codex_environment(
    base_env: &BTreeMap<String, String>,
    proxy_url: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env = base_env.clone();
    strip_provider_environment(&mut env);
    for (k, v) in proxy_variables(&env, proxy_url) {
        env.insert(k, v);
    }
    env
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external crypto dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let (chunks, rem) = data.as_chunks::<64>();

    let mut w = [0u32; 64];
    let mut compress = |chunk: &[u8; 64]| {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    for chunk in chunks {
        compress(chunk);
    }

    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_blocks = if rem.len() < 56 { 1 } else { 2 };
    let len_offset = tail_blocks * 64 - 8;
    tail[len_offset..len_offset + 8].copy_from_slice(&bit_len.to_be_bytes());
    for chunk in tail[..tail_blocks * 64].as_chunks::<64>().0 {
        compress(chunk);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

fn is_valid_base64_payload(payload: &str) -> bool {
    if payload.is_empty() || !payload.len().is_multiple_of(4) {
        return false;
    }
    let trimmed = payload.trim_end_matches('=');
    let pad_len = payload.len() - trimmed.len();
    if pad_len > 2 || trimmed.is_empty() {
        return false;
    }
    trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

/// Computes the SHA-256 hex digest of a valid inline `data:image/(jpeg|png|webp);base64,...` URL.
///
/// Returns `None` for remote URLs or malformed base64 data URLs so they are never deduplicated.
pub fn frame_hash(url: &str) -> Option<String> {
    let payload = url
        .strip_prefix("data:image/jpeg;base64,")
        .or_else(|| url.strip_prefix("data:image/png;base64,"))
        .or_else(|| url.strip_prefix("data:image/webp;base64,"))?;
    if !is_valid_base64_payload(payload) {
        return None;
    }
    Some(sha256_hex(url.as_bytes()))
}

/// Validates an inline JPEG or PNG data URL required for close-up zoom crops (`zoom.js`).
pub fn is_inline_zoom_image(url: &str) -> bool {
    let Some(payload) = url
        .strip_prefix("data:image/jpeg;base64,")
        .or_else(|| url.strip_prefix("data:image/png;base64,"))
    else {
        return false;
    };
    is_valid_base64_payload(payload)
}

/// Returns `true` when `model` matches OpenSky's allowed ChatGPT model identifier grammar.
pub fn valid_chatgpt_model_id(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 160
        && model.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'~' | b'.' | b'_' | b':' | b'/' | b'-')
        })
}

/// A selectable Codex speed/service tier advertised by `model/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTier {
    pub id: String,
    pub name: String,
}

/// A usable ChatGPT vision model parsed from `model/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexModel {
    pub id: String,
    pub audio: bool,
    pub preferred: bool,
    pub tiers: Vec<ServiceTier>,
}

/// Filters and ranks `model/list` entries to usable, non-hidden ChatGPT vision models.
///
/// Mirrors `codexModels(data)` in `opensky/app/providers.js`: malformed entries are skipped
/// without hiding valid entries, and audio-capable / default models sort first.
pub fn codex_models(data: &Value) -> Vec<CodexModel> {
    let Some(items) = data.as_array() else {
        return Vec::new();
    };
    let mut models = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(id) = obj.get("model").and_then(Value::as_str) else {
            continue;
        };
        if !valid_chatgpt_model_id(id) {
            continue;
        }
        if matches!(obj.get("hidden"), Some(Value::Bool(true))) {
            continue;
        }
        let Some(modalities) = obj.get("inputModalities").and_then(Value::as_array) else {
            continue;
        };
        let mut has_image = false;
        let mut audio = false;
        for m in modalities {
            match m.as_str() {
                Some("image") => has_image = true,
                Some("audio") => audio = true,
                _ => {}
            }
        }
        if !has_image {
            continue;
        }
        let preferred = obj.get("isDefault").and_then(Value::as_bool) == Some(true);
        let tiers = obj
            .get("serviceTiers")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(|t| {
                        let t_obj = t.as_object()?;
                        let tier_id = t_obj.get("id").and_then(Value::as_str)?;
                        if !matches!(tier_id, "priority" | "ultrafast") {
                            return None;
                        }
                        let name = t_obj.get("name").and_then(Value::as_str).unwrap_or(tier_id);
                        Some(ServiceTier {
                            id: tier_id.to_string(),
                            name: name.to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        models.push(CodexModel {
            id: id.to_string(),
            audio,
            preferred,
            tiers,
        });
    }
    models.sort_by(|a, b| {
        b.audio
            .cmp(&a.audio)
            .then_with(|| b.preferred.cmp(&a.preferred))
    });
    models
}

/// Resolved Codex executable path and prefix arguments (e.g. `["node", ["/path/to/codex.js"]]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCommand {
    pub program: String,
    pub args: Vec<String>,
}

/// Filesystem probe abstraction allowing [`resolve_command_with`] to be unit-tested across
/// Windows, macOS, and Linux layouts without touching the host filesystem.
pub trait CommandFs {
    fn exists(&self, path: &str) -> bool;
    fn realpath(&self, path: &str) -> io::Result<String>;
    fn is_file(&self, path: &str) -> bool;
    fn is_executable(&self, path: &str) -> bool;
}

/// Live OS filesystem implementation of [`CommandFs`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RealCommandFs;

impl CommandFs for RealCommandFs {
    fn exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }

    fn realpath(&self, path: &str) -> io::Result<String> {
        let canonical = std::fs::canonicalize(path)?;
        Ok(canonical.to_string_lossy().into_owned())
    }

    fn is_file(&self, path: &str) -> bool {
        std::fs::metadata(path)
            .map(|m| m.is_file())
            .unwrap_or(false)
    }

    fn is_executable(&self, path: &str) -> bool {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            meta.is_file() && (meta.permissions().mode() & 0o111) != 0
        }
        #[cfg(not(unix))]
        {
            meta.is_file()
        }
    }
}

/// Input parameters for [`resolve_command_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandLookupEnv {
    pub platform: Platform,
    pub connector_path: Option<String>,
    pub home_dir: String,
    pub appdata_dir: Option<String>,
    pub path_env: String,
}

impl CommandLookupEnv {
    /// Captures the current OS platform and environment variables for command lookup.
    pub fn from_current_env(connector_path: Option<&str>) -> Self {
        let platform = Platform::current();
        let home_dir = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_default();
        let appdata_dir = std::env::var("APPDATA").ok();
        let path_env = std::env::var("PATH").unwrap_or_default();
        Self {
            platform,
            connector_path: connector_path.map(ToOwned::to_owned),
            home_dir,
            appdata_dir,
            path_env,
        }
    }
}

fn join_platform_path(platform: Platform, parts: &[&str]) -> String {
    let sep = if platform == Platform::Windows {
        '\\'
    } else {
        '/'
    };
    let total_len: usize = parts.iter().map(|p| p.len() + 1).sum();
    let mut out = String::with_capacity(total_len);
    for part in parts {
        if part.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(part);
        } else {
            let trimmed_len = out.trim_end_matches(['/', '\\']).len();
            out.truncate(trimmed_len);
            out.push(sep);
            out.push_str(part.trim_start_matches(['/', '\\']));
        }
    }
    out
}

fn parent_platform_dir(platform: Platform, path: &str) -> String {
    let sep = if platform == Platform::Windows {
        '\\'
    } else {
        '/'
    };
    let trimmed = path.trim_end_matches(['/', '\\']);
    match trimmed.rfind(['/', '\\']) {
        Some(0) => sep.to_string(),
        Some(idx) => trimmed[..idx].to_string(),
        None => String::new(),
    }
}

/// Searches macOS absolute directories (launcher dir, `PATH`, and Homebrew) for an executable `node`.
pub fn mac_node<F: CommandFs>(dir: &str, search: &[String], fs: &F) -> Option<String> {
    let candidates = std::iter::once(dir)
        .chain(search.iter().map(String::as_str))
        .chain(HOMEBREW_BIN_DIRS.iter().copied());
    for bin in candidates {
        if !bin.starts_with('/') {
            continue;
        }
        let node = join_platform_path(Platform::MacOs, &[bin, "node"]);
        if fs.is_file(&node) && fs.is_executable(&node) {
            return Some(node);
        }
    }
    None
}

/// Resolves the Codex CLI executable using the supplied environment and filesystem probe.
pub fn resolve_command_with<F: CommandFs>(
    env: &CommandLookupEnv,
    fs: &F,
) -> Result<ResolvedCommand, CodexError> {
    if let Some(own) = env.connector_path.as_deref().filter(|p| !p.is_empty())
        && fs.exists(own)
    {
        return Ok(ResolvedCommand {
            program: own.to_string(),
            args: Vec::new(),
        });
    }

    let win = env.platform == Platform::Windows;
    let delim = if win { ';' } else { ':' };
    let search: Vec<String> = env.path_env.split(delim).map(ToOwned::to_owned).collect();

    let mut folders = Vec::new();
    folders.push(join_platform_path(
        env.platform,
        &[&env.home_dir, ".local", "bin"],
    ));
    folders.push(join_platform_path(
        env.platform,
        &[
            &env.home_dir,
            ".codex",
            "packages",
            "standalone",
            "current",
            "bin",
        ],
    ));
    if win {
        let appdata = env.appdata_dir.as_deref().unwrap_or(&env.home_dir);
        folders.push(join_platform_path(env.platform, &[appdata, "npm"]));
    } else {
        for &brew in HOMEBREW_BIN_DIRS {
            folders.push(brew.to_string());
        }
        folders.push("/Applications/Codex.app/Contents/Resources".to_string());
    }
    folders.extend(search.iter().cloned());

    for dir in folders.into_iter().filter(|d| !d.is_empty()) {
        let bin_name = if win { "codex.exe" } else { "codex" };
        let file = join_platform_path(env.platform, &[&dir, bin_name]);
        if fs.exists(&file) {
            let real = fs.realpath(&file).unwrap_or_else(|_| file.clone());
            if !real.ends_with(".js") {
                return Ok(ResolvedCommand {
                    program: file,
                    args: Vec::new(),
                });
            }
            if env.platform == Platform::MacOs {
                if let Some(node) = mac_node(&dir, &search, fs) {
                    return Ok(ResolvedCommand {
                        program: node,
                        args: vec![real],
                    });
                }
                continue;
            }
            let sibling_node = join_platform_path(
                env.platform,
                &[&parent_platform_dir(env.platform, &file), "node"],
            );
            let program = if fs.exists(&sibling_node) {
                sibling_node
            } else {
                "node".to_string()
            };
            return Ok(ResolvedCommand {
                program,
                args: vec![real],
            });
        }
        if win {
            let js = join_platform_path(
                env.platform,
                &[&dir, "node_modules", "@openai", "codex", "bin", "codex.js"],
            );
            if fs.exists(&js) {
                return Ok(ResolvedCommand {
                    program: "node.exe".to_string(),
                    args: vec![js],
                });
            }
        }
    }

    Err(CodexError::NotInstalled(SIGN_IN_HINT.to_string()))
}

/// Resolves the Codex CLI executable on the current host machine.
pub fn command(connector_path: Option<&str>) -> Result<ResolvedCommand, CodexError> {
    let env = CommandLookupEnv::from_current_env(connector_path);
    resolve_command_with(&env, &RealCommandFs)
}

/// Integer 0..=1000 close-up crop rectangle requested by the `zoom` action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZoomBox {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

/// Actual cropped region returned by the host zoom provider (in 0..1000 normalized units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZoomRegion {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Logical display dimensions in pixels used to validate crop rounding tolerances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenBounds {
    pub width: i64,
    pub height: i64,
}

/// Result returned by a host close-up capture (`client.zoom` in `zoom.js`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoomShot {
    pub frame: String,
    pub image: String,
    pub region: ZoomRegion,
    pub bounds: Option<ScreenBounds>,
}

/// Output of reading a frame or close-up via [`CodexView`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewReadResult {
    pub image: String,
    pub prompt: String,
    pub hint: String,
}

/// Outcome of validating a `desktop` tool-call `steps` array via [`CodexView::resolve`].
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedPlan {
    Zoom(ZoomBox),
    Steps(Vec<Value>),
}

/// Returns `true` when `(x, y, w, h)` forms a valid `zoom` rectangle in 0..=1000 coordinates.
pub fn valid_region(x: i64, y: i64, w: i64, h: i64) -> bool {
    x >= 0
        && y >= 0
        && (10..=500).contains(&w)
        && (10..=500).contains(&h)
        && x + w <= 1000
        && y + h <= 1000
}

const CROP_EPSILON: f64 = 1e-8;

/// Verifies that the host-reported `region` matches the requested `box_` within pixel rounding tolerance.
pub fn matches_crop(box_: ZoomBox, region: ZoomRegion, bounds: Option<ScreenBounds>) -> bool {
    let axes = [
        (
            box_.x as f64,
            box_.w as f64,
            region.x,
            region.w,
            bounds.map(|b| b.width),
        ),
        (
            box_.y as f64,
            box_.h as f64,
            region.y,
            region.h,
            bounds.map(|b| b.height),
        ),
    ];
    axes.iter().all(|&(bx, bw, edge, span, length)| {
        if let Some(len) = length
            && len <= 0
        {
            return false;
        }
        if !edge.is_finite() || !span.is_finite() || span <= 0.0 {
            return false;
        }
        let tolerance = match length {
            None => 2.0,
            Some(len) => 1000.0 / (len as f64),
        };
        let leading = edge - bx;
        let trailing = (bx + bw) - (edge + span);
        [leading, trailing]
            .iter()
            .all(|&delta| delta >= -CROP_EPSILON && delta < tolerance + CROP_EPSILON)
    })
}

fn inside_crop(value: f64, start: f64, size: f64, length: Option<i64>) -> bool {
    let Some(len) = length else {
        return value < start + size;
    };
    if len <= 0 {
        return false;
    }
    let len_f = len as f64;
    let pixel = ((value * len_f) / 1000.0).round();
    pixel >= (start * len_f) / 1000.0 - CROP_EPSILON
        && pixel < ((start + size) * len_f) / 1000.0 - CROP_EPSILON
}

/// Translates a validated close-up coordinate step back into 0..1000 full-screen coordinates.
pub fn translate_closeup_step(
    step: &Value,
    crop: ZoomRegion,
    bounds: Option<ScreenBounds>,
) -> Result<Value, ValidationError> {
    let Some(obj) = step.as_object() else {
        return Err(ValidationError::UnsupportedAction);
    };
    let Some(action) = obj.get("action").and_then(Value::as_str) else {
        return Err(ValidationError::UnsupportedAction);
    };
    if action == "wait" {
        return Ok(step.clone());
    }
    let mark = matches!(action, "box" | "line");
    if !mark
        && !matches!(
            action,
            "move" | "click" | "double_click" | "right_click" | "label"
        )
    {
        return Err(ValidationError::UnsupportedAction);
    }
    let Some(sx) = obj
        .get("x")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
    else {
        return Err(ValidationError::invalid_position("Invalid position"));
    };
    let Some(sy) = obj
        .get("y")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
    else {
        return Err(ValidationError::invalid_position("Invalid position"));
    };
    let px = crop.x + (sx * crop.w) / 1000.0;
    let py = crop.y + (sy * crop.h) / 1000.0;

    let mut translated = obj.clone();
    translated.insert("x".to_string(), json!(px));
    translated.insert("y".to_string(), json!(py));

    if mark {
        let sw = obj
            .get("w")
            .and_then(Value::as_f64)
            .filter(|n| n.is_finite())
            .ok_or_else(|| ValidationError::invalid_position("Invalid position"))?;
        let sh = obj
            .get("h")
            .and_then(Value::as_f64)
            .filter(|n| n.is_finite())
            .ok_or_else(|| ValidationError::invalid_position("Invalid position"))?;
        let pw = ((sw * crop.w) / 1000.0).min(1000.0 - px);
        let ph = ((sh * crop.h) / 1000.0).min(1000.0 - py);
        translated.insert("w".to_string(), json!(pw));
        translated.insert("h".to_string(), json!(ph));
    } else if !inside_crop(px, crop.x, crop.w, bounds.map(|b| b.width))
        || !inside_crop(py, crop.y, crop.h, bounds.map(|b| b.height))
    {
        return Err(ValidationError::invalid_position("Invalid position"));
    }

    Ok(Value::Object(translated))
}

/// Returns `true` when a raw JSON step uses a control reference (`click_control` or `"ref"` key).
pub fn uses_reference(step: &Value) -> bool {
    let Some(obj) = step.as_object() else {
        return false;
    };
    obj.get("action").and_then(Value::as_str) == Some("click_control") || obj.contains_key("ref")
}

fn is_valid_control_ref(ref_id: &str) -> bool {
    let Some(rest) = ref_id.strip_prefix('c') else {
        return false;
    };
    let Some((hex, idx)) = rest.split_once('-') else {
        return false;
    };
    if hex.len() != 12
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return false;
    }
    let idx_bytes = idx.as_bytes();
    match idx_bytes.len() {
        1 => (b'1'..=b'9').contains(&idx_bytes[0]),
        2 => (b'1'..=b'9').contains(&idx_bytes[0]) && idx_bytes[1].is_ascii_digit(),
        _ => false,
    }
}

fn parse_exact_integer(val: Option<&Value>) -> Option<i64> {
    let v = val?;
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    if let Some(u) = v.as_u64() {
        return i64::try_from(u).ok();
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i64::MIN as f64)
        && f <= (i64::MAX as f64)
    {
        return Some(f as i64);
    }
    None
}

fn parse_finite_number(val: Option<&Value>) -> Option<f64> {
    val.and_then(Value::as_f64).filter(|n| n.is_finite())
}

fn is_non_null(val: Option<&Value>) -> bool {
    val.is_some_and(|v| !v.is_null())
}

fn mutates_screen(action: &str) -> bool {
    action.contains("click") || matches!(action, "type" | "press" | "scroll" | "open")
}

fn next_look_values(steps: &[Value]) -> usize {
    let mut changes = false;
    for (idx, step) in steps.iter().enumerate() {
        let action = step.get("action").and_then(Value::as_str).unwrap_or("");
        if changes && action.contains("click") {
            return idx;
        }
        changes = changes || mutates_screen(action);
    }
    steps.len()
}

/// Validates a non-model step list (`validate(steps)` in `commands.js`), returning normalized copies.
pub fn validate_steps(
    raw: Option<&Value>,
    platform: Platform,
) -> Result<Vec<Value>, ValidationError> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return Err(ValidationError::InvalidStepCount {
            message: format!("Expected 1–{MAX_STEPS} actions"),
        });
    };
    if arr.is_empty() || arr.len() > MAX_STEPS {
        return Err(ValidationError::InvalidStepCount {
            message: format!("Expected 1–{MAX_STEPS} actions"),
        });
    }

    let allowed_apps = allowed_app_names(platform);
    let mut normalized = Vec::with_capacity(arr.len());

    for item in arr {
        if uses_reference(item) {
            return Err(ValidationError::UnsupportedAction);
        }
        let Some(obj) = item.as_object() else {
            return Err(ValidationError::InvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            });
        };
        let Some(action) = obj.get("action").and_then(Value::as_str) else {
            return Err(ValidationError::InvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            });
        };
        if !BASE_ACTIONS.contains(&action) {
            return Err(ValidationError::InvalidPlan {
                message: "Unsupported action".to_string(),
                hint: "Use only the actions that the tool lists.".to_string(),
            });
        }

        let mut step = obj.clone();

        if matches!(action, "open" | "type" | "press" | "label") {
            let Some(text) = obj.get("text").and_then(Value::as_str) else {
                return Err(ValidationError::InvalidPlan {
                    message: "Invalid text".to_string(),
                    hint: format!(
                        "open, type, press and label need text, up to {MAX_TEXT_LEN} characters."
                    ),
                });
            };
            if text.is_empty() || text.chars().count() > MAX_TEXT_LEN {
                return Err(ValidationError::InvalidPlan {
                    message: "Invalid text".to_string(),
                    hint: format!(
                        "open, type, press and label need text, up to {MAX_TEXT_LEN} characters."
                    ),
                });
            }
            if action == "open" {
                let name = normalize_app_name(text);
                if !allowed_apps.contains(&name.as_str()) {
                    return Err(ValidationError::UnsupportedCommand {
                        message: "Unsupported app".to_string(),
                        hint: OPEN_HINT.to_string(),
                    });
                }
                step.insert("text".to_string(), Value::String(name));
            }
            if action == "press" {
                let chord = normalize_shortcut(text);
                if !is_valid_chord(&chord) {
                    return Err(ValidationError::UnsupportedCommand {
                        message: "Unsupported shortcut".to_string(),
                        hint: SHORTCUT_HINT.to_string(),
                    });
                }
                step.insert("text".to_string(), Value::String(chord));
            }
        }

        if action == "scroll" {
            let Some(dy) = parse_exact_integer(obj.get("dy")) else {
                return Err(ValidationError::InvalidPlan {
                    message: "Invalid scroll amount".to_string(),
                    hint: "Give dy as a whole number from -3000 to 3000.".to_string(),
                });
            };
            if dy.abs() > 3000 {
                return Err(ValidationError::InvalidPlan {
                    message: "Invalid scroll amount".to_string(),
                    hint: "Give dy as a whole number from -3000 to 3000.".to_string(),
                });
            }
        }

        if action == "record" {
            let Some(seconds) = parse_exact_integer(obj.get("seconds")) else {
                return Err(ValidationError::InvalidPlan {
                    message: "Record 1–15 seconds".to_string(),
                    hint: "Give seconds as a whole number.".to_string(),
                });
            };
            if !(1..=15).contains(&seconds) {
                return Err(ValidationError::InvalidPlan {
                    message: "Record 1–15 seconds".to_string(),
                    hint: "Give seconds as a whole number.".to_string(),
                });
            }
        }

        let x_val = obj.get("x");
        let y_val = obj.get("y");
        let needs_xy = matches!(action, "move" | "label" | "line" | "box" | "copy_region")
            || is_non_null(x_val)
            || is_non_null(y_val);
        if needs_xy {
            let Some(x) = parse_finite_number(x_val).filter(|&n| (0.0..=1000.0).contains(&n))
            else {
                return Err(ValidationError::invalid_position("Invalid position"));
            };
            let Some(y) = parse_finite_number(y_val).filter(|&n| (0.0..=1000.0).contains(&n))
            else {
                return Err(ValidationError::invalid_position("Invalid position"));
            };
            if matches!(action, "box" | "line" | "copy_region") {
                let w_val = obj.get("w");
                let h_val = obj.get("h");
                let valid_wh = parse_finite_number(w_val)
                    .zip(parse_finite_number(h_val))
                    .is_some_and(|(w, h)| w > 0.0 && h > 0.0 && x + w <= 1000.0 && y + h <= 1000.0);
                if !valid_wh {
                    if action == "copy_region" && (!is_non_null(w_val) || !is_non_null(h_val)) {
                        return Err(ValidationError::invalid_position("Invalid region"));
                    }
                    return Err(ValidationError::InvalidPlan {
                        message: "Invalid region".to_string(),
                        hint: "Give x, y, w and h from 0 to 1000, with w and h above 0 and the whole region inside the image.".to_string(),
                    });
                }
            }
        }

        normalized.push(Value::Object(step));
    }

    Ok(normalized)
}

/// Validates a model-emitted `desktop` tool step list (`modelSteps` / `validateModel` in `commands.js`).
pub fn validate_model_steps(
    raw: Option<&Value>,
    supports_control_refs: bool,
    has_binding: bool,
    platform: Platform,
) -> Result<Vec<Value>, ValidationError> {
    if let Some(val) = raw
        && uses_reference(val)
    {
        return Err(ValidationError::UnsupportedAction);
    }

    if let Some(arr) = raw.and_then(Value::as_array)
        && arr.iter().any(uses_reference)
    {
        if arr.len() != 1 {
            return Err(ValidationError::UnsupportedAction);
        }
        let Some(obj) = arr[0].as_object() else {
            return Err(ValidationError::UnsupportedAction);
        };
        let valid_action = obj.get("action").and_then(Value::as_str) == Some("click_control");
        let valid_ref = obj
            .get("ref")
            .and_then(Value::as_str)
            .is_some_and(is_valid_control_ref);
        let valid_effect = obj
            .get("effect")
            .and_then(Value::as_str)
            .is_some_and(|e| EFFECTS.contains(&e));
        let only_allowed_keys = obj
            .keys()
            .all(|k| matches!(k.as_str(), "action" | "ref" | "effect"));
        if !valid_action
            || !valid_ref
            || !valid_effect
            || !only_allowed_keys
            || !supports_control_refs
            || !has_binding
        {
            return Err(ValidationError::UnsupportedAction);
        }
        return Ok(arr.clone());
    }

    let steps = validate_steps(raw, platform)?;
    if steps.iter().any(|step| {
        !step
            .get("effect")
            .and_then(Value::as_str)
            .is_some_and(|e| EFFECTS.contains(&e))
    }) {
        return Err(ValidationError::invalid_effect());
    }

    let look_end = next_look_values(&steps);
    let mut moved = false;
    for step in &steps[..look_end] {
        let action = step.get("action").and_then(Value::as_str).unwrap_or("");
        let has_x = is_non_null(step.get("x"));
        let named = step
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|t| !t.trim().is_empty());
        if action.contains("click") && !has_x && named && !moved {
            return Err(ValidationError::invalid_position("Invalid position"));
        }
        moved = moved || action == "move";
    }

    Ok(steps)
}

/// Computes the one-shot self-correction hint returned to ChatGPT before dispatch (`correction` in `codex.js`).
///
/// Never replans a batch containing a `click_control` reference, and never replans a position error
/// while inside a close-up view.
pub fn correction(
    raw_steps: Option<&Value>,
    error: &ValidationError,
    in_closeup: bool,
) -> Option<String> {
    if let Some(arr) = raw_steps.and_then(Value::as_array) {
        if arr.iter().any(uses_reference) {
            return None;
        }
        if arr.len() > MAX_STEPS {
            return Some(format!(
                "Send at most {MAX_STEPS} actions including waits, then inspect the screen before continuing."
            ));
        }
    }
    match error {
        ValidationError::InvalidPosition { hint, .. } if !in_closeup => Some(hint.clone()),
        ValidationError::InvalidEffect { hint, .. }
        | ValidationError::InvalidCloseup { hint, .. } => Some(hint.clone()),
        ValidationError::UnsupportedCommand { message, hint } => Some(format!("{message}. {hint}")),
        _ => None,
    }
}

/// Builds the Codex `dynamicTools` entry for OpenSky's `desktop` tool.
pub fn codex_desktop_tool(control_refs: bool, supports_zoom: bool, platform: Platform) -> Value {
    let zoom_doc = if supports_zoom { ZOOM_INSTRUCTIONS } else { "" };
    let mut tool = desktop_tool_schema(control_refs, zoom_doc, platform);
    let (name, description, parameters) = match tool.as_object_mut() {
        Some(obj) => (
            obj.remove("name").unwrap_or(Value::Null),
            obj.remove("description").unwrap_or(Value::Null),
            obj.remove("parameters").unwrap_or(Value::Null),
        ),
        None => (Value::Null, Value::Null, Value::Null),
    };
    json!({
        "type": "function",
        "name": name,
        "description": description,
        "inputSchema": parameters,
    })
}

/// One-use action runner returned by [`CodexHost::bind`] for frame-bound execution.
pub type BoundAct =
    Box<dyn FnOnce(Vec<Value>) -> BoxFuture<'static, Result<Option<String>, CodexError>> + Send>;

/// Per-turn screen/close-up view state (`View` in `opensky/app/zoom.js`).
pub struct CodexView {
    count: usize,
    region: Option<ZoomRegion>,
    bounds: Option<ScreenBounds>,
    source: Option<String>,
    bound: Option<BoundAct>,
}

impl Default for CodexView {
    fn default() -> Self {
        Self::new()
    }
}

/// Internal result of capturing a frame or close-up crop outside the subscription mutex.
struct CapturedFrame {
    frame: String,
    image: String,
    region: Option<ZoomRegion>,
    bounds: Option<ScreenBounds>,
    outdated: bool,
    hint: Option<String>,
    bound: Option<BoundAct>,
}

impl CodexView {
    pub fn new() -> Self {
        Self {
            count: 0,
            region: None,
            bounds: None,
            source: None,
            bound: None,
        }
    }

    pub fn has_region(&self) -> bool {
        self.region.is_some()
    }

    pub fn zoom_count(&self) -> usize {
        self.count
    }

    /// Drops the previous one-use binding and source image before requesting the next frame or crop.
    pub fn begin_read(&mut self) -> (Option<String>, Option<BoundAct>) {
        self.bounds = None;
        (self.source.take(), self.bound.take())
    }

    /// Commits a freshly captured frame/crop and returns its user-visible prompt and hint.
    fn finish_read(&mut self, captured: CapturedFrame, supports_zoom: bool) -> ViewReadResult {
        let is_zoom = captured.region.is_some();
        self.bound = captured.bound;
        if !is_zoom && supports_zoom {
            self.source = Some(captured.frame);
        }
        let prompt = if is_zoom {
            DETAIL_PROMPT.to_string()
        } else if captured.outdated {
            OUTDATED_PROMPT.to_string()
        } else if self.region.is_some() {
            FULL_PROMPT.to_string()
        } else {
            String::new()
        };
        self.region = captured.region;
        self.bounds = captured.bounds;
        ViewReadResult {
            image: captured.image,
            prompt,
            hint: if is_zoom {
                String::new()
            } else {
                captured.hint.unwrap_or_default()
            },
        }
    }

    /// Validates a `desktop` tool call batch against current view/zoom/reference constraints.
    pub fn resolve(
        &mut self,
        raw_steps: Option<&Value>,
        supports_control_refs: bool,
        platform: Platform,
    ) -> Result<ResolvedPlan, ValidationError> {
        if let Some(arr) = raw_steps.and_then(Value::as_array)
            && arr
                .iter()
                .any(|s| s.get("action").and_then(Value::as_str) == Some("zoom"))
        {
            if self.region.is_some() {
                return Err(ValidationError::invalid_closeup(WRONG_CLOSEUP_NESTED));
            }
            if self.count >= MAX_ZOOM_COUNT {
                return Err(ValidationError::invalid_closeup(WRONG_CLOSEUP_USED));
            }
            let Some(step) = arr.first().and_then(Value::as_object) else {
                return Err(ValidationError::invalid_closeup(WRONG_CLOSEUP_SHAPE));
            };
            let allowed_keys = step
                .keys()
                .all(|k| matches!(k.as_str(), "action" | "x" | "y" | "w" | "h" | "effect"));
            let x = parse_exact_integer(step.get("x"));
            let y = parse_exact_integer(step.get("y"));
            let w = parse_exact_integer(step.get("w"));
            let h = parse_exact_integer(step.get("h"));
            let valid_box = match (x, y, w, h) {
                (Some(x), Some(y), Some(w), Some(h)) if valid_region(x, y, w, h) => {
                    Some(ZoomBox { x, y, w, h })
                }
                _ => None,
            };
            if arr.len() != 1
                || self.source.is_none()
                || step.get("effect").and_then(Value::as_str) != Some("none")
                || !allowed_keys
            {
                return Err(ValidationError::invalid_closeup(WRONG_CLOSEUP_SHAPE));
            }
            let Some(box_) = valid_box else {
                return Err(ValidationError::invalid_closeup(WRONG_CLOSEUP_SHAPE));
            };
            self.count += 1;
            return Ok(ResolvedPlan::Zoom(box_));
        }

        let has_binding = self.region.is_none() && self.bound.is_some();
        let checked =
            validate_model_steps(raw_steps, supports_control_refs, has_binding, platform)?;
        let Some(region) = self.region else {
            return Ok(ResolvedPlan::Steps(checked));
        };
        if checked.len() != 1 {
            return Err(ValidationError::UnsupportedAction);
        }
        let translated = translate_closeup_step(&checked[0], region, self.bounds)?;
        let validated = validate_steps(Some(&Value::Array(vec![translated])), platform)?;
        Ok(ResolvedPlan::Steps(validated))
    }

    /// Consumes the one-use action binding before dispatching `steps`.
    pub fn take_act_binding(&mut self) -> Option<BoundAct> {
        self.source = None;
        self.bound.take()
    }
}

/// Wraps raw mono PCM16 bytes in a standard 44-byte RIFF/WAVE header and returns a `data:audio/wav;base64,...` URI.
pub fn wave_data_uri(pcm16: &[u8], rate: u32) -> String {
    let data_len = pcm16.len() as u32;
    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(data_len.saturating_add(36)).to_le_bytes());
    header[8..16].copy_from_slice(b"WAVEfmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&1u16.to_le_bytes());
    header[24..28].copy_from_slice(&rate.to_le_bytes());
    header[28..32].copy_from_slice(&(rate.saturating_mul(2)).to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_len.to_le_bytes());

    let mut wav = Vec::with_capacity(44 + pcm16.len());
    wav.extend_from_slice(&header);
    wav.extend_from_slice(pcm16);
    const PREFIX: &str = "data:audio/wav;base64,";
    let mut out = String::with_capacity(PREFIX.len() + wav.len().div_ceil(3) * 4);
    out.push_str(PREFIX);
    base64::engine::general_purpose::STANDARD.encode_string(&wav, &mut out);
    out
}

const AUDIBLE_POWER: f64 = 380.0 * 380.0;
const ONSET_BLOCKS: usize = 4;
const LONGEST_BLOCKS: usize = 6000;

/// Computes mean squared PCM16 sample energy with an optional per-sample power cap.
pub fn pcm16_power(data: &[u8], ceiling: f64) -> f64 {
    let samples = data.len() / 2;
    if samples == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for pair in data.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes([pair[0], pair[1]]) as f64;
        sum += (sample * sample).min(ceiling);
    }
    sum / (samples as f64)
}

/// Returns `true` when the PCM16 frame exceeds the fixed speech audibility floor.
pub fn is_loud(data: &[u8]) -> bool {
    pcm16_power(data, f64::INFINITY) > AUDIBLE_POWER
}

/// Events emitted by [`SpeechSegmenter::push`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechEvent {
    /// Speech onset detected after [`ONSET_BLOCKS`] consecutive loud frames.
    Started,
    /// Utterance finished (either by pause or maximum duration); carries a `data:audio/wav;base64,...` URI.
    Submitted { audio_uri: String, brief: bool },
}

#[derive(Debug, Clone)]
struct RoomNoise {
    levels: [f64; 150],
    count: usize,
    head: usize,
    floor: f64,
    limit: f64,
}

impl Default for RoomNoise {
    fn default() -> Self {
        Self {
            levels: [0.0; 150],
            count: 0,
            head: 0,
            floor: 0.0,
            limit: AUDIBLE_POWER,
        }
    }
}

impl RoomNoise {
    fn loud(&mut self, data: &[u8], limit_peaks: bool) -> bool {
        let level = pcm16_power(data, f64::INFINITY);
        if self.count < 150 {
            self.levels[self.count] = level;
            self.count += 1;
        } else {
            self.levels[self.head] = level;
            self.head = (self.head + 1) % 150;
            let mut scratch = self.levels;
            let (_, &mut seventh, _) = scratch.select_nth_unstable_by(7, f64::total_cmp);
            self.floor = seventh;
            let clear_speech = (4096.0 * 4096.0_f64).max(self.floor * 1.7 * 1.7);
            self.limit = AUDIBLE_POWER.max((self.floor * 9.0).min(clear_speech));
        }
        let limit = self.limit;
        let measured = if limit_peaks {
            pcm16_power(data, limit * 16.0)
        } else {
            level
        };
        measured > limit
    }
}

/// Adaptive room-noise PCM16 voice-activity segmenter (`Speech` in `opensky/app/speech.js`).
#[derive(Debug, Clone)]
pub struct SpeechSegmenter {
    room: RoomNoise,
    rate: u32,
    local_transcription: bool,
    pub pause_blocks: usize,
    parts: VecDeque<Vec<u8>>,
    active: bool,
    loud: usize,
    quiet: usize,
    sound: usize,
    limit: f64,
    overflow: bool,
}

impl SpeechSegmenter {
    pub fn new(rate: u32, local_transcription: bool) -> Self {
        Self {
            room: RoomNoise::default(),
            rate,
            local_transcription,
            pause_blocks: if local_transcription {
                LOCAL_PAUSE_BLOCKS
            } else {
                STANDARD_PAUSE_BLOCKS
            },
            parts: VecDeque::new(),
            active: false,
            loud: 0,
            quiet: 0,
            sound: 0,
            limit: AUDIBLE_POWER,
            overflow: false,
        }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    pub fn reset(&mut self) {
        self.clear();
        self.overflow = false;
    }

    fn clear(&mut self) {
        self.parts.clear();
        self.active = false;
        self.loud = 0;
        self.quiet = 0;
        self.sound = 0;
    }

    fn settle(&mut self) {
        self.limit = self.room.limit;
        let threshold = self.room.floor * 4.0;
        let mut first = None;
        let mut prev_clear = false;
        let mut clear_count = 0usize;
        for (i, p) in self.parts.iter().enumerate() {
            let is_clear = pcm16_power(p, f64::INFINITY) > threshold;
            if is_clear {
                clear_count += 1;
                if prev_clear && first.is_none() {
                    first = Some(i - 1);
                }
            }
            prev_clear = is_clear;
        }
        match first {
            None => {
                if self.parts.len() > 14 {
                    let drop_n = self.parts.len() - 14;
                    self.parts.drain(..drop_n);
                }
                self.sound = 0;
            }
            Some(idx) => {
                let start = idx.saturating_sub(14);
                if start > 0 {
                    self.parts.drain(..start);
                }
                self.sound = clear_count;
            }
        }
    }

    /// Feeds one 20 ms mono PCM16 block (`rate / 25` bytes) and returns any resulting speech events.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SpeechEvent> {
        let mut events = Vec::new();
        let expected_len = (self.rate / 25) as usize;
        if bytes.len() != expected_len {
            return events;
        }
        let loud = self
            .room
            .loud(bytes, !self.active && self.local_transcription);
        self.parts.push_back(bytes.to_vec());

        if self.overflow {
            if self.parts.len() > 14 {
                let drop_n = self.parts.len() - 14;
                self.parts.drain(..drop_n);
            }
            self.quiet = if loud { 0 } else { self.quiet + 1 };
            if self.quiet < STANDARD_PAUSE_BLOCKS {
                return events;
            }
            self.overflow = false;
            self.quiet = 0;
            return events;
        }

        if !self.active {
            if self.parts.len() > 14 {
                self.parts.pop_front();
            }
            self.loud = if loud { self.loud + 1 } else { 0 };
            if self.loud >= ONSET_BLOCKS {
                self.active = true;
                self.sound = ONSET_BLOCKS;
                self.limit = self.room.limit;
                events.push(SpeechEvent::Started);
            }
            return events;
        }

        if self.room.limit > 2.0 * self.limit {
            self.settle();
        }
        self.loud = if loud { self.loud + 1 } else { 0 };
        if loud {
            self.sound += 1;
        }
        let limit = if self.local_transcription {
            STANDARD_PAUSE_BLOCKS
        } else {
            self.pause_blocks
        };
        let talking = loud
            && (self.quiet < self.pause_blocks
                || self.loud >= ONSET_BLOCKS
                || self.quiet >= limit.saturating_sub(ONSET_BLOCKS));
        self.quiet = if talking { 0 } else { self.quiet + 1 };

        let paused = !loud && self.quiet >= limit;
        if paused || self.parts.len() >= LONGEST_BLOCKS {
            let total_len: usize = self.parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total_len);
            for part in &self.parts {
                merged.extend_from_slice(part);
            }
            let audio_uri = wave_data_uri(&merged, self.rate);
            let brief = self.sound < 15;
            self.clear();
            self.overflow = !paused;
            events.push(SpeechEvent::Submitted { audio_uri, brief });
        }
        events
    }
}

/// Returns `true` when `step` is an exact built-in navigation command eligible for local execution.
pub fn is_navigation(step: &Value) -> bool {
    let Some(action) = step.get("action").and_then(Value::as_str) else {
        return false;
    };
    if matches!(action, "scroll" | "open") {
        return true;
    }
    if action != "press" {
        return false;
    }
    let Some(text) = step.get("text").and_then(Value::as_str) else {
        return false;
    };
    if matches!(
        text,
        "pageup" | "pagedown" | "left" | "right" | "up" | "down" | "ctrl+tab" | "ctrl+shift+tab"
    ) {
        return true;
    }
    if let Some(rest) = text.strip_prefix("primary+")
        && rest.len() == 1
    {
        let b = rest.as_bytes()[0];
        return b.is_ascii_digit() || matches!(b, b't' | b'f' | b'l' | b'=' | b'-');
    }
    false
}

fn strip_spoken_prefixes(input: &str) -> String {
    let trimmed = input
        .trim()
        .trim_end_matches(['.', '!', '?', '。', '！', '？'])
        .trim();
    let mut normalized = String::with_capacity(trimmed.len());
    for (i, word) in trimmed.split_whitespace().enumerate() {
        if i > 0 {
            normalized.push(' ');
        }
        for ch in word.chars() {
            normalized.push(ch.to_ascii_lowercase());
        }
    }
    let mut s = normalized.as_str();
    for prefix in ["hey opensky ", "hey, opensky ", "opensky ", "open sky "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    for prefix in [
        "please can you ",
        "please could you ",
        "can you ",
        "could you ",
        "please ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
            break;
        }
    }
    if let Some(rest) = s
        .strip_suffix(", please")
        .or_else(|| s.strip_suffix(" please"))
    {
        s = rest.trim();
    }
    if s.len() == normalized.len() {
        normalized
    } else {
        s.to_string()
    }
}

/// Matches built-in local voice commands (scroll, navigation shortcuts, app open, screenshot)
/// and short follow-up scrolls (`"a little more"`) within 15 seconds.
#[derive(Debug, Default)]
pub struct LocalCommands {
    previous_scroll: Option<(Instant, i64)>,
}

impl LocalCommands {
    pub fn new() -> Self {
        Self {
            previous_scroll: None,
        }
    }

    pub fn reset(&mut self) {
        self.previous_scroll = None;
    }

    pub fn completed(&mut self, step: &Value) {
        if step.get("action").and_then(Value::as_str) == Some("scroll")
            && let Some(dy) = step.get("dy").and_then(Value::as_i64)
            && dy != 0
        {
            self.previous_scroll = Some((Instant::now(), dy.signum()));
        }
    }

    pub fn match_command(
        &mut self,
        input: &str,
        language: &str,
        platform: Platform,
    ) -> Option<Value> {
        let step = self.peek(input, language, platform);
        self.reset();
        step
    }

    pub fn peek(&self, input: &str, language: &str, platform: Platform) -> Option<Value> {
        let spoken = strip_spoken_prefixes(input);
        if let Some((at, dir)) = self.previous_scroll
            && at.elapsed() < Duration::from_secs(15)
            && (matches!(
                spoken.as_str(),
                "a little more" | "a bit more" | "scroll a little more"
            ) || (matches!(language, "auto" | "zh" | "zh-Hans" | "zh-Hant")
                && matches!(
                    input
                        .trim()
                        .trim_end_matches(['。', '！', '？', '.', '!', '?']),
                    "再滚动一点" | "再滾動一點" | "再捲動一點"
                )))
        {
            return Some(json!({ "action": "scroll", "dy": dir * 200 }));
        }

        if matches!(spoken.as_str(), "press next" | "press prior") {
            return None;
        }

        match spoken.as_str() {
            "scroll down" => return Some(json!({ "action": "scroll", "dy": 600 })),
            "scroll up" => return Some(json!({ "action": "scroll", "dy": -600 })),
            "page down" => return Some(json!({ "action": "press", "text": "pagedown" })),
            "page up" => return Some(json!({ "action": "press", "text": "pageup" })),
            "new tab" => return Some(json!({ "action": "press", "text": "primary+t" })),
            "next tab" => return Some(json!({ "action": "press", "text": "ctrl+tab" })),
            "previous tab" => return Some(json!({ "action": "press", "text": "ctrl+shift+tab" })),
            "take a screenshot" | "screenshot" => {
                return Some(json!({
                    "action": "copy_region",
                    "x": 0,
                    "y": 0,
                    "w": 1000,
                    "h": 1000
                }));
            }
            "press left arrow"
            | "press the left arrow"
            | "press left arrow key"
            | "press the left arrow key" => {
                return Some(json!({ "action": "press", "text": "left" }));
            }
            "press right arrow"
            | "press the right arrow"
            | "press right arrow key"
            | "press the right arrow key" => {
                return Some(json!({ "action": "press", "text": "right" }));
            }
            "press up arrow"
            | "press the up arrow"
            | "press up arrow key"
            | "press the up arrow key" => {
                return Some(json!({ "action": "press", "text": "up" }));
            }
            "press down arrow"
            | "press the down arrow"
            | "press down arrow key"
            | "press the down arrow key" => {
                return Some(json!({ "action": "press", "text": "down" }));
            }
            _ => {}
        }

        if let Some(rest) = spoken.strip_prefix("open ") {
            let trimmed = rest
                .strip_prefix("up ")
                .unwrap_or(rest)
                .trim_start_matches("my ")
                .trim_start_matches("the ")
                .trim_end_matches(" app")
                .trim_end_matches(" folder")
                .trim();
            let app = normalize_app_name(trimmed);
            if allowed_app_names(platform).contains(&app.as_str()) {
                return Some(json!({ "action": "open", "text": app }));
            }
        }

        if let Some(rest) = spoken.strip_prefix("press ") {
            let chord = normalize_shortcut(rest);
            if is_valid_chord(&chord) {
                return Some(json!({ "action": "press", "text": chord }));
            }
        }

        None
    }
}

/// JSON-RPC message identifier supporting both numeric and string IDs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcId {
    Number(i64),
    String(String),
}

impl RpcId {
    fn from_value(v: &Value) -> Option<Self> {
        if let Some(n) = v.as_i64() {
            Some(Self::Number(n))
        } else if let Some(u) = v.as_u64().and_then(|u| i64::try_from(u).ok()) {
            Some(Self::Number(u))
        } else {
            v.as_str().map(|s| Self::String(s.to_string()))
        }
    }

    fn to_value(&self) -> Value {
        match self {
            Self::Number(n) => json!(n),
            Self::String(s) => Value::String(s.clone()),
        }
    }
}

/// Inbound JSON-RPC notification or server-initiated tool request from Codex `app-server`.
#[derive(Debug, Clone, PartialEq)]
pub struct CodexServerEvent {
    pub id: Option<RpcId>,
    pub method: String,
    pub params: Value,
}

/// Client metadata included in Codex's `initialize` handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexClientInfo {
    pub name: String,
    pub title: String,
    pub version: String,
}

impl Default for CodexClientInfo {
    fn default() -> Self {
        Self {
            name: CLIENT_NAME.to_string(),
            title: CLIENT_TITLE.to_string(),
            version: DEFAULT_CLIENT_VERSION.to_string(),
        }
    }
}

/// Launch configuration for [`CodexServer::spawn`].
#[derive(Debug, Clone)]
pub struct CodexServerConfig {
    pub connector_path: Option<String>,
    pub command_override: Option<ResolvedCommand>,
    pub proxy_url: Option<String>,
    pub base_env: Option<BTreeMap<String, String>>,
    pub client_info: CodexClientInfo,
    pub request_timeout: Duration,
}

impl Default for CodexServerConfig {
    fn default() -> Self {
        Self {
            connector_path: None,
            command_override: None,
            proxy_url: None,
            base_env: None,
            client_info: CodexClientInfo::default(),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

/// Result of probing whether a Codex CLI starts and meets the minimum version requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodexInspection {
    pub works: bool,
    pub outdated: bool,
}

/// Transport interface implemented by [`CodexServer`] and test doubles.
pub trait CodexTransport: Send + Sync {
    fn account(&self) -> BoxFuture<'_, Result<bool, CodexError>>;
    fn request(&self, method: &str, params: Value) -> BoxFuture<'_, Result<Value, CodexError>>;
    fn send(&self, msg: Value) -> Result<(), CodexError>;
    fn is_outdated(&self) -> bool;
    fn close(&self, message: Option<&str>);
}

struct ServerShared {
    closed: AtomicBool,
    opened: AtomicBool,
    outdated: AtomicBool,
    seq: AtomicU64,
    pending: Mutex<HashMap<u64, oneshot::Sender<Result<Value, CodexError>>>>,
    writer_tx: Mutex<Option<mpsc::UnboundedSender<String>>>,
    error_tx: Mutex<Option<mpsc::UnboundedSender<String>>>,
    child: Mutex<Option<Child>>,
}

impl ServerShared {
    fn send_value(&self, msg: &Value) -> Result<(), CodexError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(CodexError::Disconnected(CODEX_DISCONNECTED.to_string()));
        }
        let mut line = serde_json::to_string(msg)
            .map_err(|e| CodexError::Protocol(format!("serialize error: {e}")))?;
        line.push('\n');
        let tx = self.writer_tx.lock().expect("writer_tx poisoned").clone();
        match tx {
            Some(tx) => tx
                .send(line)
                .map_err(|_| CodexError::Disconnected(CODEX_DISCONNECTED.to_string())),
            None => Err(CodexError::Disconnected(CODEX_DISCONNECTED.to_string())),
        }
    }

    fn close_with(&self, message: Option<String>) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        let reject_reason = message.clone().unwrap_or_else(|| "Cancelled".to_string());
        let pending = std::mem::take(&mut *self.pending.lock().expect("pending poisoned"));
        for (_, tx) in pending {
            let _ = tx.send(Err(CodexError::Disconnected(reject_reason.clone())));
        }
        self.writer_tx.lock().expect("writer_tx poisoned").take();
        if let Some(mut child) = self.child.lock().expect("child poisoned").take() {
            let _ = child.start_kill();
        }
        if let Some(msg) = message
            && let Some(err_tx) = self.error_tx.lock().expect("error_tx poisoned").as_ref()
        {
            let _ = err_tx.send(msg);
        }
    }

    fn close_stopped(&self) {
        let msg = if self.opened.load(Ordering::SeqCst) {
            CODEX_DISCONNECTED
        } else {
            CODEX_STOPPED_UPDATE
        };
        self.close_with(Some(msg.to_string()));
    }
}

/// Line-delimited JSON-RPC 2.0 stdio transport for `codex app-server --stdio`.
pub struct CodexServer {
    shared: Arc<ServerShared>,
    client_info: CodexClientInfo,
    request_timeout: Duration,
    event_rx: Mutex<Option<mpsc::UnboundedReceiver<CodexServerEvent>>>,
    error_rx: Mutex<Option<mpsc::UnboundedReceiver<String>>>,
}

impl CodexServer {
    /// Spawns a hardened `codex app-server --stdio` child process with sanitized environment
    /// and locked-down `-c` settings.
    pub fn spawn(config: CodexServerConfig) -> Result<Self, CodexError> {
        let resolved = match config.command_override {
            Some(cmd) => cmd,
            None => command(config.connector_path.as_deref())?,
        };
        let base_env = config
            .base_env
            .unwrap_or_else(|| std::env::vars().collect());
        let env = build_codex_environment(&base_env, config.proxy_url.as_deref());
        let args = codex_server_args(&resolved.args);

        let mut cmd = Command::new(&resolved.program);
        cmd.args(&args)
            .env_clear()
            .envs(&env)
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let mut child = cmd
            .spawn()
            .map_err(|_| CodexError::Launch(CODEX_LAUNCH_ERROR.to_string()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| CodexError::Launch(CODEX_LAUNCH_ERROR.to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| CodexError::Launch(CODEX_LAUNCH_ERROR.to_string()))?;

        let server = Self::from_io_inner(
            stdout,
            stdin,
            Some(child),
            config.client_info,
            config.request_timeout,
        );
        Ok(server)
    }

    /// Constructs a [`CodexServer`] over arbitrary async pipes (used for deterministic protocol tests).
    pub fn from_io<R, W>(
        reader: R,
        writer: W,
        client_info: CodexClientInfo,
        request_timeout: Duration,
    ) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        Self::from_io_inner(reader, writer, None, client_info, request_timeout)
    }

    fn from_io_inner<R, W>(
        reader: R,
        mut writer: W,
        child: Option<Child>,
        client_info: CodexClientInfo,
        request_timeout: Duration,
    ) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let (writer_tx, mut writer_rx) = mpsc::unbounded_channel::<String>();
        let (event_tx, event_rx) = mpsc::unbounded_channel::<CodexServerEvent>();
        let (error_tx, error_rx) = mpsc::unbounded_channel::<String>();

        let shared = Arc::new(ServerShared {
            closed: AtomicBool::new(false),
            opened: AtomicBool::new(false),
            outdated: AtomicBool::new(false),
            seq: AtomicU64::new(0),
            pending: Mutex::new(HashMap::new()),
            writer_tx: Mutex::new(Some(writer_tx)),
            error_tx: Mutex::new(Some(error_tx)),
            child: Mutex::new(child),
        });

        // Writer task
        let write_shared = Arc::clone(&shared);
        tokio::spawn(async move {
            while let Some(line) = writer_rx.recv().await {
                if writer.write_all(line.as_bytes()).await.is_err() || writer.flush().await.is_err()
                {
                    write_shared.close_stopped();
                    return;
                }
            }
            let _ = writer.shutdown().await;
        });

        // Reader task
        let read_shared = Arc::clone(&shared);
        tokio::spawn(async move {
            let mut lines = BufReader::new(reader).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if read_shared.closed.load(Ordering::SeqCst) {
                            break;
                        }
                        let Ok(Value::Object(mut obj)) = serde_json::from_str::<Value>(&line)
                        else {
                            continue;
                        };
                        if let Some(method) = obj
                            .get("method")
                            .and_then(Value::as_str)
                            .filter(|m| !m.is_empty())
                        {
                            let id = obj.get("id").and_then(RpcId::from_value);
                            if let Some(ref req_id) = id
                                && method != "item/tool/call"
                            {
                                let _ = read_shared.send_value(&json!({
                                    "id": req_id.to_value(),
                                    "error": { "code": -32601, "message": "Unsupported request" },
                                }));
                                continue;
                            }
                            let method = method.to_string();
                            let params = obj.remove("params").unwrap_or(Value::Null);
                            let _ = event_tx.send(CodexServerEvent { id, method, params });
                        } else if let Some(id) = obj.get("id").and_then(Value::as_u64) {
                            let waiter = read_shared
                                .pending
                                .lock()
                                .expect("pending poisoned")
                                .remove(&id);
                            if let Some(tx) = waiter {
                                if let Some(err) = obj.get("error").filter(|v| !v.is_null()) {
                                    let message = err
                                        .get("message")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .unwrap_or("Codex request failed.");
                                    let _ = tx.send(Err(CodexError::Rpc(message.to_string())));
                                } else {
                                    let result = obj.remove("result").unwrap_or(Value::Null);
                                    let _ = tx.send(Ok(result));
                                }
                            }
                        }
                    }
                    Ok(None) | Err(_) => {
                        read_shared.close_stopped();
                        break;
                    }
                }
            }
        });

        Self {
            shared,
            client_info,
            request_timeout,
            event_rx: Mutex::new(Some(event_rx)),
            error_rx: Mutex::new(Some(error_rx)),
        }
    }

    /// Takes the receiver for inbound server notifications and `item/tool/call` requests.
    pub fn take_event_rx(&self) -> Option<mpsc::UnboundedReceiver<CodexServerEvent>> {
        self.event_rx.lock().expect("event_rx poisoned").take()
    }

    /// Takes the receiver for fatal transport disconnect errors.
    pub fn take_error_rx(&self) -> Option<mpsc::UnboundedReceiver<String>> {
        self.error_rx.lock().expect("error_rx poisoned").take()
    }

    pub fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    pub fn is_opened(&self) -> bool {
        self.shared.opened.load(Ordering::SeqCst)
    }

    /// Performs the `initialize` / `initialized` JSON-RPC handshake and records CLI version status.
    pub async fn open(&self) -> Result<(), CodexError> {
        let about = self
            .request_async(
                "initialize",
                json!({
                    "clientInfo": {
                        "name": self.client_info.name,
                        "title": self.client_info.title,
                        "version": self.client_info.version,
                    },
                    "capabilities": { "experimentalApi": true },
                }),
            )
            .await?;
        self.shared.opened.store(true, Ordering::SeqCst);
        let ua = about.get("userAgent").and_then(Value::as_str);
        self.shared.outdated.store(too_old(ua), Ordering::SeqCst);
        self.send_json(json!({ "method": "initialized", "params": {} }))?;
        Ok(())
    }

    /// Opens the server and verifies that `account/read` reports a `"chatgpt"` account.
    pub async fn account_async(&self) -> Result<bool, CodexError> {
        self.open().await?;
        let res = self
            .request_async("account/read", json!({ "refreshToken": false }))
            .await?;
        Ok(res.pointer("/account/type").and_then(Value::as_str) == Some("chatgpt"))
    }

    /// Sends a JSON-RPC request and awaits its response up to `request_timeout`.
    pub async fn request_async(&self, method: &str, params: Value) -> Result<Value, CodexError> {
        let closed_error = || {
            if self.shared.opened.load(Ordering::SeqCst) {
                CodexError::Disconnected(CODEX_DISCONNECTED.to_string())
            } else {
                CodexError::Disconnected(CODEX_STOPPED_UPDATE.to_string())
            }
        };
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }
        let id = self.shared.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self.shared.pending.lock().expect("pending poisoned");
            if self.shared.closed.load(Ordering::SeqCst) {
                return Err(closed_error());
            }
            pending.insert(id, tx);
        }

        if let Err(err) = self.shared.send_value(&json!({
            "id": id,
            "method": method,
            "params": params,
        })) {
            self.shared
                .pending
                .lock()
                .expect("pending poisoned")
                .remove(&id);
            return Err(err);
        }

        match tokio::time::timeout(self.request_timeout, rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(closed_error()),
            Err(_) => {
                self.shared
                    .pending
                    .lock()
                    .expect("pending poisoned")
                    .remove(&id);
                Err(CodexError::Timeout(method.to_string()))
            }
        }
    }

    /// Writes a JSON-RPC notification or response line to stdin.
    pub fn send_json(&self, msg: Value) -> Result<(), CodexError> {
        self.shared.send_value(&msg)
    }
}

impl CodexTransport for CodexServer {
    fn account(&self) -> BoxFuture<'_, Result<bool, CodexError>> {
        Box::pin(self.account_async())
    }

    fn request(&self, method: &str, params: Value) -> BoxFuture<'_, Result<Value, CodexError>> {
        let method = method.to_string();
        Box::pin(async move { self.request_async(&method, params).await })
    }

    fn send(&self, msg: Value) -> Result<(), CodexError> {
        self.send_json(msg)
    }

    fn is_outdated(&self) -> bool {
        self.shared.outdated.load(Ordering::SeqCst)
    }

    fn close(&self, message: Option<&str>) {
        self.shared.close_with(message.map(ToOwned::to_owned));
    }
}

impl Drop for CodexServer {
    fn drop(&mut self) {
        self.shared.close_with(None);
    }
}

/// Probes whether a Codex server created by `factory` starts and whether it is outdated.
pub async fn inspect_with_server<F>(factory: F) -> CodexInspection
where
    F: FnOnce() -> Result<CodexServer, CodexError>,
{
    let Ok(server) = factory() else {
        return CodexInspection {
            works: false,
            outdated: false,
        };
    };
    let result = match server.open().await {
        Ok(()) => CodexInspection {
            works: true,
            outdated: server.is_outdated(),
        },
        Err(_) => CodexInspection {
            works: false,
            outdated: false,
        },
    };
    server.close(None);
    result
}

/// Probes whether the Codex CLI installed on this machine starts and meets [`OLDEST_CODEX_VERSION`].
pub async fn inspect(connector_path: Option<&str>) -> CodexInspection {
    let config = CodexServerConfig {
        connector_path: connector_path.map(ToOwned::to_owned),
        ..CodexServerConfig::default()
    };
    inspect_with_server(|| CodexServer::spawn(config)).await
}

/// Host callbacks required by [`CodexSubscription`] to capture frames, execute desktop actions,
/// perform optional close-ups/observations, and handle local voice shortcuts.
pub trait CodexHost: Send + Sync {
    fn arm(&self);
    fn cancel(&self);
    fn status(&self, text: &str);
    fn done(&self, text: &str);
    fn error(&self, message: &str);

    fn selected(&self, _model_id: &str) {}
    fn partial(&self, _text: &str) {}
    fn missed(&self, _brief: bool) -> bool {
        false
    }
    fn prepare(&self) {}
    fn working(&self) -> bool {
        false
    }
    fn translate(&self, text: &str) -> String {
        text.to_string()
    }

    fn frame(&self) -> BoxFuture<'_, Result<String, CodexError>>;

    fn supports_observe(&self) -> bool {
        false
    }
    fn observe(
        &self,
        _frame: &str,
        _full: bool,
    ) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
        Box::pin(async { Ok(None) })
    }

    fn supports_bind(&self) -> bool {
        false
    }
    fn bind(&self, _frame: &str) -> Result<BoundAct, CodexError> {
        Err(CodexError::Protocol(
            "Paused · The target changed. Ask again.".to_string(),
        ))
    }

    fn supports_zoom(&self) -> bool {
        false
    }
    fn zoom(
        &self,
        _box: ZoomBox,
        _source: &str,
        _bound: Option<BoundAct>,
    ) -> BoxFuture<'_, Result<ZoomShot, CodexError>> {
        Box::pin(async { Err(CodexError::Protocol("Zoom not supported.".to_string())) })
    }

    fn act(
        &self,
        steps: Vec<Value>,
        local: bool,
    ) -> BoxFuture<'_, Result<Option<String>, CodexError>>;

    fn local_voice_ready(&self) -> BoxFuture<'_, Result<(), CodexError>> {
        Box::pin(async { Ok(()) })
    }
    fn transcribe(
        &self,
        _audio: &str,
        _language: &str,
    ) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
        Box::pin(async { Ok(None) })
    }
    fn workflow(&self, _text: &str) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
        Box::pin(async { Ok(None) })
    }
    fn numbers(&self, _text: &str) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
        Box::pin(async { Ok(None) })
    }
    fn point(&self, _text: &str) -> BoxFuture<'_, Result<bool, CodexError>> {
        Box::pin(async { Ok(false) })
    }
}

/// Configuration for [`CodexSubscription`].
#[derive(Debug, Clone)]
pub struct SubscriptionConfig {
    pub model: Option<String>,
    pub speed: Option<String>,
    pub preferences: String,
    pub local_voice: bool,
    pub language: String,
    pub control_refs: bool,
    pub platform: Platform,
    pub cwd: Option<String>,
}

impl Default for SubscriptionConfig {
    fn default() -> Self {
        Self {
            model: None,
            speed: None,
            preferences: String::new(),
            local_voice: false,
            language: "auto".to_string(),
            control_refs: false,
            platform: Platform::current(),
            cwd: None,
        }
    }
}

struct ActiveTurn {
    token: u64,
    id: String,
    reply: String,
    rounds: usize,
    view: CodexView,
    last_frame: Option<String>,
    frame_changed: bool,
    pending: bool,
    seen: HashSet<RpcId>,
    replanned: Option<(usize, String)>,
}

struct SubscriptionState {
    closed: bool,
    generation: u64,
    next_turn_token: u64,
    thread_id: Option<String>,
    has_audio: bool,
    tier: Option<String>,
    current: Option<ActiveTurn>,
    speech: SpeechSegmenter,
    shortcuts: LocalCommands,
}

/// Ephemeral ChatGPT subscription controller backed by Codex `app-server --stdio`
/// (`Subscription` in `opensky/app/codex.js`).
pub struct CodexSubscription<T: CodexTransport, H: CodexHost> {
    config: SubscriptionConfig,
    transport: Arc<T>,
    host: Arc<H>,
    state: Mutex<SubscriptionState>,
    start_gate: tokio::sync::Mutex<Option<Result<(), CodexError>>>,
}

impl<T: CodexTransport + 'static, H: CodexHost> CodexSubscription<T, H> {
    /// Creates a new subscription controller. Call [`ready`](Self::ready) or [`ask`](Self::ask)
    /// to establish the ephemeral Codex thread.
    pub fn new(config: SubscriptionConfig, transport: Arc<T>, host: Arc<H>) -> Self {
        let rate = if config.local_voice {
            LOCAL_VOICE_SAMPLE_RATE_HZ
        } else {
            DIRECT_AUDIO_SAMPLE_RATE_HZ
        };
        let speech = SpeechSegmenter::new(rate, config.local_voice);
        Self {
            config,
            transport,
            host,
            state: Mutex::new(SubscriptionState {
                closed: false,
                generation: 0,
                next_turn_token: 0,
                thread_id: None,
                has_audio: false,
                tier: None,
                current: None,
                speech,
                shortcuts: LocalCommands::new(),
            }),
            start_gate: tokio::sync::Mutex::new(None),
        }
    }

    pub fn transport(&self) -> &Arc<T> {
        &self.transport
    }

    pub fn host(&self) -> &Arc<H> {
        &self.host
    }

    pub fn rate(&self) -> u32 {
        self.state.lock().expect("state poisoned").speech.rate()
    }

    pub fn pause_blocks(&self) -> usize {
        self.state
            .lock()
            .expect("state poisoned")
            .speech
            .pause_blocks
    }

    pub fn is_closed(&self) -> bool {
        self.state.lock().expect("state poisoned").closed
    }

    pub fn has_audio(&self) -> bool {
        self.state.lock().expect("state poisoned").has_audio
    }

    pub fn tier(&self) -> Option<String> {
        self.state.lock().expect("state poisoned").tier.clone()
    }

    pub fn thread_id(&self) -> Option<String> {
        self.state.lock().expect("state poisoned").thread_id.clone()
    }

    pub fn has_active_turn(&self) -> bool {
        self.state.lock().expect("state poisoned").current.is_some()
    }

    fn supports_control_refs(&self) -> bool {
        self.config.control_refs && self.host.supports_observe() && self.host.supports_bind()
    }

    /// Initializes the Codex account check, model catalog, MCP server lockout, and ephemeral thread once.
    pub async fn ready(&self) -> Result<(), CodexError> {
        let mut gate = self.start_gate.lock().await;
        if let Some(cached) = gate.as_ref() {
            return cached.clone();
        }
        let outcome = self.start_inner().await;
        if let Err(ref err) = outcome {
            self.fail(&err.to_string());
        }
        *gate = Some(outcome.clone());
        outcome
    }

    async fn start_inner(&self) -> Result<(), CodexError> {
        if !self.transport.account().await? {
            return Err(CodexError::NotSignedIn(SIGN_IN_REQUIRED.to_string()));
        }

        let cwd = self
            .config
            .cwd
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().to_string_lossy().into_owned());

        let (list_res, servers_res) = tokio::join!(
            self.transport.request("model/list", json!({})),
            self.own_servers_off(&cwd),
        );
        let list = list_res?;
        let mcp_servers = servers_res?;

        let models = codex_models(list.get("data").unwrap_or(&Value::Null));
        let model = match self.config.model.as_deref().filter(|m| !m.is_empty()) {
            Some(wanted) => models.into_iter().find(|m| m.id == wanted),
            None => models.into_iter().next(),
        };
        let Some(model) = model else {
            return Err(if self.transport.is_outdated() {
                CodexError::OutdatedCli(NEEDS_NEWER_CODEX.to_string())
            } else {
                CodexError::NoVisionModel(SELECT_VISION_MODEL.to_string())
            });
        };

        let selected_tier = self.config.speed.as_deref().and_then(|speed| {
            model
                .tiers
                .iter()
                .find(|t| t.id == speed)
                .map(|t| t.id.clone())
        });

        {
            let mut state = self.state.lock().expect("state poisoned");
            state.has_audio = model.audio;
            state.tier = selected_tier.clone();
            if selected_tier.is_some() && !self.config.local_voice {
                state.speech.pause_blocks = FAST_PAUSE_BLOCKS;
            }
        }

        self.host.selected(&model.id);

        let tool = codex_desktop_tool(
            self.supports_control_refs(),
            self.host.supports_zoom(),
            self.config.platform,
        );
        let base_instructions = format!(
            "{}{SUBSCRIPTION_BASE_SUFFIX}{CODE_INSTRUCTIONS}",
            quick_instructions(self.config.platform),
        );
        let thread_base = json!({
            "model": model.id,
            "modelProvider": "openai",
            "ephemeral": true,
            "cwd": cwd,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "environments": [],
            "baseInstructions": base_instructions,
            "developerInstructions": self.config.preferences,
            "dynamicTools": [tool],
        });

        let mut with_agents = thread_base.clone();
        if let Some(obj) = with_agents.as_object_mut() {
            obj.insert(
                "config".to_string(),
                json!({
                    "mcp_servers": mcp_servers,
                    "agents": { "enabled": false },
                }),
            );
        }

        let started = match self.transport.request("thread/start", with_agents).await {
            Ok(res) => res,
            Err(_) => {
                let mut fallback = thread_base;
                if let Some(obj) = fallback.as_object_mut() {
                    obj.insert("config".to_string(), json!({ "mcp_servers": mcp_servers }));
                }
                self.transport.request("thread/start", fallback).await?
            }
        };

        let thread_id = started
            .pointer("/thread/id")
            .and_then(Value::as_str)
            .ok_or_else(|| CodexError::Protocol("Missing thread ID from Codex.".to_string()))?
            .to_string();

        self.state.lock().expect("state poisoned").thread_id = Some(thread_id);
        Ok(())
    }

    async fn own_servers_off(&self, cwd: &str) -> Result<Map<String, Value>, CodexError> {
        let reply = self
            .transport
            .request("config/read", json!({ "cwd": cwd }))
            .await
            .ok();
        let Some(config) = reply
            .as_ref()
            .and_then(|v| v.get("config"))
            .and_then(Value::as_object)
        else {
            return Err(CodexError::OutdatedCli(CODEX_STOPPED_UPDATE.to_string()));
        };
        let mut disabled = Map::new();
        if let Some(servers) = config.get("mcp_servers").and_then(Value::as_object) {
            for name in servers.keys() {
                disabled.insert(name.clone(), json!({ "enabled": false }));
            }
        }
        Ok(disabled)
    }

    /// Ensures the subscription is started and capable of accepting voice input.
    pub async fn voice_ready(&self) -> Result<(), CodexError> {
        self.ready().await?;
        if self.config.local_voice {
            return self.host.local_voice_ready().await;
        }
        if !self.has_audio() {
            return Err(CodexError::VoiceNotSupported(
                VOICE_NOT_SUPPORTED.to_string(),
            ));
        }
        Ok(())
    }

    /// Pushes a 20 ms mono PCM16 audio block into the speech segmenter.
    ///
    /// On [`SpeechEvent::Started`], interrupts any active turn and updates status to `"Listening…"`.
    /// Callers can forward [`SpeechEvent::Submitted`] clips to [`ask`](Self::ask).
    pub fn audio(&self, bytes: &[u8]) -> Vec<SpeechEvent> {
        let events = {
            let mut state = self.state.lock().expect("state poisoned");
            if state.closed {
                return Vec::new();
            }
            state.speech.push(bytes)
        };
        for event in &events {
            match event {
                SpeechEvent::Started => {
                    self.interrupt_turn_only();
                    self.host.status("Listening…");
                }
                SpeechEvent::Submitted { .. } => {
                    if !self.config.local_voice {
                        self.host.prepare();
                    }
                }
            }
        }
        events
    }

    fn is_live_generation(&self, generation: u64) -> bool {
        let state = self.state.lock().expect("state poisoned");
        !state.closed && state.generation == generation
    }

    async fn read_frame_for_view(
        &self,
        prev_source: Option<String>,
        prev_bound: Option<BoundAct>,
        box_req: Option<ZoomBox>,
        is_current: impl Fn() -> bool,
    ) -> Result<Option<CapturedFrame>, CodexError> {
        if !is_current() {
            return Ok(None);
        }

        let mut box_active = box_req;
        let mut outdated = false;
        let mut zoom_shot: Option<ZoomShot> = None;

        if let Some(b) = box_active {
            let Some(src) = prev_source.as_deref().filter(|s| is_inline_zoom_image(s)) else {
                return Err(CodexError::Protocol("Missing screen image.".to_string()));
            };
            match self.host.zoom(b, src, prev_bound).await {
                Ok(shot) => {
                    zoom_shot = Some(shot);
                }
                Err(CodexError::ZoomOutdated) => {
                    outdated = true;
                    box_active = None;
                }
                Err(err) => return Err(err),
            }
            if !is_current() {
                return Ok(None);
            }
        }

        let (frame, image, region, bounds) = if let Some(b) = box_active {
            let shot = zoom_shot
                .ok_or_else(|| CodexError::Protocol("Missing screen image.".to_string()))?;
            let src_ref = prev_source.as_deref().unwrap_or("");
            if !is_inline_zoom_image(&shot.image)
                || !is_inline_zoom_image(&shot.frame)
                || shot.image == shot.frame
                || shot.image == src_ref
            {
                return Err(CodexError::Protocol("Missing screen image.".to_string()));
            }
            if !matches_crop(b, shot.region, shot.bounds) {
                return Err(CodexError::Protocol("Invalid region".to_string()));
            }
            (shot.frame, shot.image, Some(shot.region), shot.bounds)
        } else {
            let captured = self.host.frame().await?;
            if !is_current() {
                return Ok(None);
            }
            if (self.host.supports_bind() && captured.is_empty())
                || (self.host.supports_zoom() && !is_inline_zoom_image(&captured))
            {
                return Err(CodexError::Protocol("Missing screen image.".to_string()));
            }
            (captured.clone(), captured, None, None)
        };

        let hint = if self.host.supports_observe() {
            self.host.observe(&frame, box_active.is_none()).await?
        } else {
            None
        };
        if !is_current() {
            return Ok(None);
        }

        let bound = if self.host.supports_bind() {
            Some(self.host.bind(&frame)?)
        } else {
            None
        };

        Ok(Some(CapturedFrame {
            frame,
            image,
            region,
            bounds,
            outdated,
            hint,
            bound,
        }))
    }

    /// Starts a new text or voice turn, routing eligible local voice commands locally before
    /// capturing a screenshot and invoking `turn/start`.
    pub async fn ask(&self, text: Option<&str>, audio: Option<&str>) -> Result<(), CodexError> {
        let (generation, need_connecting) = {
            let state = self.state.lock().expect("state poisoned");
            if state.closed {
                return Ok(());
            }
            (state.generation, state.thread_id.is_none())
        };

        if need_connecting {
            self.host.status("Connecting to ChatGPT…");
        }
        self.ready().await?;
        if !self.is_live_generation(generation) {
            return Ok(());
        }
        self.host.arm();

        let mut text_owned = text.map(ToOwned::to_owned);
        let mut audio_owned = audio.map(ToOwned::to_owned);

        if let Some(clip) = audio_owned.as_deref()
            && self.config.local_voice
        {
            self.host.status("Transcribing locally…");
            let transcript = self
                .host
                .transcribe(clip, &self.config.language)
                .await?
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty() && !t.eq_ignore_ascii_case("[BLANK_AUDIO]"));
            if !self.is_live_generation(generation) {
                return Ok(());
            }
            let Some(spoken_text) = transcript else {
                self.host.partial("");
                if !self.host.missed(false) {
                    let msg = self.host.translate(NO_TRANSCRIPT_MESSAGE);
                    self.host.done(&msg);
                }
                return Ok(());
            };
            self.host.partial(&spoken_text);

            if let Some(result) = self.host.workflow(&spoken_text).await? {
                if self.is_live_generation(generation) {
                    self.host.done(&result);
                }
                return Ok(());
            }
            if !self.is_live_generation(generation) {
                return Ok(());
            }

            let step = {
                let mut state = self.state.lock().expect("state poisoned");
                state.shortcuts.match_command(
                    &spoken_text,
                    &self.config.language,
                    self.config.platform,
                )
            };

            if let Some(result) = self.host.numbers(&spoken_text).await? {
                if self.is_live_generation(generation) {
                    self.host.done(&result);
                }
                return Ok(());
            }
            if !self.is_live_generation(generation) {
                return Ok(());
            }

            if let Some(matched) = step
                && (is_navigation(&matched)
                    || matched.get("action").and_then(Value::as_str) == Some("copy_region"))
            {
                let validated = validate_steps(
                    Some(&Value::Array(vec![matched.clone()])),
                    self.config.platform,
                )?;
                let result = self.host.act(validated, true).await?;
                if !self.is_live_generation(generation) {
                    return Ok(());
                }
                self.state
                    .lock()
                    .expect("state poisoned")
                    .shortcuts
                    .completed(&matched);
                let label = result
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("Done · {spoken_text}"));
                self.host.done(&label);
                return Ok(());
            }

            if self.host.point(&spoken_text).await? {
                if self.is_live_generation(generation) {
                    self.host.done("Marked");
                }
                return Ok(());
            }
            if !self.is_live_generation(generation) {
                return Ok(());
            }

            text_owned = Some(spoken_text);
            audio_owned = None;
        }

        self.host.status("Looking…");
        let mut view = CodexView::new();
        let (prev_source, prev_bound) = view.begin_read();
        let Some(captured) = self
            .read_frame_for_view(prev_source, prev_bound, None, || {
                self.is_live_generation(generation)
            })
            .await?
        else {
            return Ok(());
        };
        let shot = view.finish_read(captured, self.host.supports_zoom());
        if !self.is_live_generation(generation) {
            return Ok(());
        }

        self.host.status("Thinking…");
        let mut input = vec![json!({ "type": "image", "url": shot.image })];
        if !shot.hint.is_empty() {
            input.push(json!({
                "type": "text",
                "text": shot.hint,
                "text_elements": [],
            }));
        }
        if let Some(audio_url) = audio_owned {
            input.push(json!({ "type": "audio", "url": audio_url }));
        } else {
            input.push(json!({
                "type": "text",
                "text": text_owned.unwrap_or_default(),
                "text_elements": [],
            }));
        }

        let (thread_id, tier) = {
            let state = self.state.lock().expect("state poisoned");
            (
                state
                    .thread_id
                    .clone()
                    .ok_or_else(|| CodexError::Protocol("Missing Codex thread ID.".to_string()))?,
                state.tier.clone().unwrap_or_else(|| "default".to_string()),
            )
        };

        let started = self
            .transport
            .request(
                "turn/start",
                json!({
                    "threadId": thread_id,
                    "input": input,
                    "effort": "low",
                    "serviceTierForTurn": tier,
                }),
            )
            .await?;

        let turn_id = started
            .pointer("/turn/id")
            .and_then(Value::as_str)
            .ok_or_else(|| CodexError::Protocol("Missing turn ID from Codex.".to_string()))?
            .to_string();

        let mut state = self.state.lock().expect("state poisoned");
        if state.closed || state.generation != generation {
            drop(state);
            self.abort(&turn_id);
            return Ok(());
        }
        state.next_turn_token += 1;
        let token = state.next_turn_token;
        state.current = Some(ActiveTurn {
            token,
            id: turn_id,
            reply: String::new(),
            rounds: 0,
            view,
            last_frame: frame_hash(&shot.image),
            frame_changed: false,
            pending: false,
            seen: HashSet::new(),
            replanned: None,
        });
        Ok(())
    }

    /// Processes a single inbound JSON-RPC event (`item/tool/call`, `item/agentMessage/delta`,
    /// `item/completed`, or `turn/completed`) from the Codex app-server.
    pub async fn receive(&self, event: CodexServerEvent) -> Result<(), CodexError> {
        let p = &event.params;
        let thread_matches = {
            let state = self.state.lock().expect("state poisoned");
            let turn_id = p
                .get("turnId")
                .and_then(Value::as_str)
                .or_else(|| p.pointer("/turn/id").and_then(Value::as_str));
            matches!(
                (state.current.as_ref(), state.thread_id.as_deref()),
                (Some(active), Some(tid))
                    if p.get("threadId").and_then(Value::as_str) == Some(tid)
                        && turn_id == Some(active.id.as_str())
            )
        };

        if !thread_matches {
            if let Some(id) = event.id {
                let _ = self.transport.send(json!({
                    "id": id.to_value(),
                    "result": { "success": false, "contentItems": [] },
                }));
            }
            return Ok(());
        }

        if event.method == "item/tool/call" {
            self.handle_tool_call(event.id, p).await?;
        }

        if event.method == "item/agentMessage/delta"
            && let Some(delta) = p.get("delta").and_then(Value::as_str)
        {
            let reply_snapshot = {
                let mut state = self.state.lock().expect("state poisoned");
                state.current.as_mut().map(|active| {
                    active.reply.push_str(delta);
                    active.reply.clone()
                })
            };
            if let Some(reply) = reply_snapshot {
                self.host.status(&reply);
            }
        }

        if event.method == "item/completed"
            && p.pointer("/item/type").and_then(Value::as_str) == Some("agentMessage")
            && let Some(text) = p.pointer("/item/text").and_then(Value::as_str)
        {
            let mut state = self.state.lock().expect("state poisoned");
            if let Some(active) = state.current.as_mut() {
                active.reply = text.to_string();
            }
        }

        if event.method == "turn/completed" {
            let active = {
                let mut state = self.state.lock().expect("state poisoned");
                if state.current.as_ref().is_some_and(|a| a.pending) {
                    return Err(CodexError::Protocol(
                        "ChatGPT ended the turn during an action.".to_string(),
                    ));
                }
                state.current.take()
            };
            if let Some(active) = active {
                if p.pointer("/turn/status").and_then(Value::as_str) != Some("completed") {
                    let reason = p
                        .pointer("/turn/error/message")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("ChatGPT request interrupted.");
                    if self.transport.is_outdated() && is_refused_model(reason) {
                        return Err(CodexError::OutdatedCli(NEEDS_NEWER_CODEX.to_string()));
                    }
                    return Err(CodexError::TurnFailed(reason.to_string()));
                }
                if let Some((round, ref err_msg)) = active.replanned
                    && round == active.rounds
                    && active.reply.trim().is_empty()
                {
                    return Err(CodexError::Protocol(err_msg.clone()));
                }
                let final_reply = if active.reply.is_empty() {
                    "Done"
                } else {
                    active.reply.as_str()
                };
                self.host.done(final_reply);
            }
        }

        Ok(())
    }

    async fn handle_tool_call(&self, id: Option<RpcId>, p: &Value) -> Result<(), CodexError> {
        let steps_raw = p.pointer("/arguments/steps");
        let all_wait = steps_raw.and_then(Value::as_array).is_some_and(|arr| {
            !arr.is_empty()
                && arr
                    .iter()
                    .all(|s| s.get("action").and_then(Value::as_str) == Some("wait"))
        });

        enum Phase1 {
            ReplyAndReturn(Value),
            Run {
                id: RpcId,
                token: u64,
                plan: ResolvedPlan,
                bound: Option<BoundAct>,
            },
        }

        let phase1 = {
            let mut state = self.state.lock().expect("state poisoned");
            let Some(active) = state.current.as_mut() else {
                return Ok(());
            };
            let Some(req_id) = id else {
                return Err(CodexError::Protocol(
                    "Paused · Duplicate tool request.".to_string(),
                ));
            };
            if !active.seen.insert(req_id.clone()) {
                return Err(CodexError::Protocol(
                    "Paused · Duplicate tool request.".to_string(),
                ));
            }
            if p.get("tool").and_then(Value::as_str) != Some("desktop") {
                return Err(CodexError::Protocol("Paused. Ask to continue.".to_string()));
            }
            active.rounds += 1;
            if active.rounds > MAX_ROUNDS {
                return Err(CodexError::LongPause);
            }
            if active.pending {
                Phase1::ReplyAndReturn(json!({
                    "id": req_id.to_value(),
                    "result": {
                        "success": false,
                        "contentItems": [{ "type": "inputText", "text": ONE_AT_A_TIME }],
                    },
                }))
            } else {
                active.pending = true;
                let supports_refs = self.supports_control_refs();
                match active
                    .view
                    .resolve(steps_raw, supports_refs, self.config.platform)
                {
                    Ok(plan) => {
                        active.replanned = None;
                        let bound = match plan {
                            ResolvedPlan::Zoom(_) => None,
                            ResolvedPlan::Steps(_) => active.view.take_act_binding(),
                        };
                        Phase1::Run {
                            id: req_id,
                            token: active.token,
                            plan,
                            bound,
                        }
                    }
                    Err(err) => {
                        let fix = if active.replanned.is_none() {
                            correction(steps_raw, &err, active.view.has_region())
                        } else {
                            None
                        };
                        if let Some(fix) = fix {
                            active.replanned = Some((active.rounds, err.to_string()));
                            active.reply.clear();
                            active.pending = false;
                            Phase1::ReplyAndReturn(json!({
                                "id": req_id.to_value(),
                                "result": {
                                    "success": false,
                                    "contentItems": [{
                                        "type": "inputText",
                                        "text": format!("Nothing ran in this call. Do not repeat earlier actions. {fix}"),
                                    }],
                                },
                            }))
                        } else {
                            // Keep `active.pending = true` so overlapping calls stay blocked
                            // until the caller handles the rejected turn.
                            return Err(err.into());
                        }
                    }
                }
            }
        };

        let (req_id, turn_token, plan, bound_act) = match phase1 {
            Phase1::ReplyAndReturn(msg) => {
                let _ = self.transport.send(msg);
                return Ok(());
            }
            Phase1::Run {
                id,
                token,
                plan,
                bound,
            } => (id, token, plan, bound),
        };

        let is_same_turn = || {
            self.state
                .lock()
                .expect("state poisoned")
                .current
                .as_ref()
                .is_some_and(|a| a.token == turn_token)
        };

        let (result_text, next_box) = match plan {
            ResolvedPlan::Zoom(box_) => (Some("Read only. No input sent.".to_string()), Some(box_)),
            ResolvedPlan::Steps(steps) => {
                let exec = if let Some(bound) = bound_act {
                    bound(steps).await
                } else if self.host.supports_bind() {
                    Err(CodexError::Protocol(
                        "Paused · The target changed. Ask again.".to_string(),
                    ))
                } else {
                    self.host.act(steps, false).await
                };
                match exec {
                    Ok(res) => (res, None),
                    Err(err) => {
                        if !is_same_turn() {
                            return Ok(());
                        }
                        return Err(err);
                    }
                }
            }
        };

        if !is_same_turn() {
            return Ok(());
        }
        self.host.arm();

        let (prev_source, prev_bound) = {
            let mut state = self.state.lock().expect("state poisoned");
            let Some(active) = state.current.as_mut().filter(|a| a.token == turn_token) else {
                return Ok(());
            };
            active.view.begin_read()
        };

        let read = self
            .read_frame_for_view(prev_source, prev_bound, next_box, is_same_turn)
            .await?;
        let Some(captured) = read else {
            return Ok(());
        };

        let reply_msg = {
            let mut state = self.state.lock().expect("state poisoned");
            let Some(active) = state.current.as_mut().filter(|a| a.token == turn_token) else {
                return Ok(());
            };
            let shot = active.view.finish_read(captured, self.host.supports_zoom());
            let hash = frame_hash(&shot.image);
            let unchanged = shot.prompt.is_empty() && hash.is_some() && hash == active.last_frame;
            let repeat_for_wait = unchanged && active.frame_changed && all_wait;

            let mut lines = Vec::with_capacity(4);
            let summary = result_text
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("Executed");
            lines.push(summary.to_string());
            if !shot.prompt.is_empty() {
                lines.push(shot.prompt);
            }
            if repeat_for_wait {
                lines.push(
                    "The screen stayed the same while waiting. Use the attached image.".to_string(),
                );
            } else if unchanged {
                lines.push(
                    "Fresh screenshot is unchanged. Refer to the last image in this turn."
                        .to_string(),
                );
            }
            if !shot.hint.is_empty() {
                lines.push(shot.hint);
            }

            let mut content_items = Vec::with_capacity(2);
            content_items.push(json!({
                "type": "inputText",
                "text": lines.join("\n"),
            }));
            if !unchanged || repeat_for_wait {
                content_items.push(json!({
                    "type": "inputImage",
                    "imageUrl": shot.image,
                }));
            }

            active.pending = false;
            active.frame_changed = hash.is_some() && active.last_frame.is_some() && !unchanged;
            active.last_frame = hash;

            json!({
                "id": req_id.to_value(),
                "result": {
                    "success": true,
                    "contentItems": content_items,
                },
            })
        };

        let _ = self.transport.send(reply_msg);
        self.host.status("Checking…");
        Ok(())
    }

    /// Sends a best-effort `turn/interrupt` notification for `turn_id`.
    pub fn abort(&self, turn_id: &str) {
        let thread_id = self.state.lock().expect("state poisoned").thread_id.clone();
        let Some(thread_id) = thread_id else {
            return;
        };
        let transport = Arc::clone(&self.transport);
        let turn_id = turn_id.to_string();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = transport
                    .request(
                        "turn/interrupt",
                        json!({ "threadId": thread_id, "turnId": turn_id }),
                    )
                    .await;
            });
        }
    }

    fn interrupt_turn_only(&self) {
        let cancelled_turn = {
            let mut state = self.state.lock().expect("state poisoned");
            state.generation += 1;
            state.current.take().map(|t| t.id)
        };
        if let Some(turn_id) = cancelled_turn {
            self.abort(&turn_id);
        }
        self.host.cancel();
    }

    /// Cancels the active turn, resets speech capture, bumps the generation counter, and invokes `host.cancel()`.
    pub fn interrupt(&self) {
        let cancelled_turn = {
            let mut state = self.state.lock().expect("state poisoned");
            state.generation += 1;
            state.speech.reset();
            state.current.take().map(|t| t.id)
        };
        if let Some(turn_id) = cancelled_turn {
            self.abort(&turn_id);
        }
        self.host.cancel();
    }

    /// Permanently closes the subscription and underlying transport.
    pub fn close(&self) {
        {
            let mut state = self.state.lock().expect("state poisoned");
            state.closed = true;
            state.generation += 1;
            state.speech.reset();
            state.current = None;
        }
        self.transport.close(None);
    }

    /// Closes the subscription once and reports `message` to `host.error()`.
    pub fn fail(&self, message: &str) {
        let should_report = {
            let mut state = self.state.lock().expect("state poisoned");
            if state.closed {
                false
            } else {
                state.closed = true;
                state.generation += 1;
                state.speech.reset();
                state.current = None;
                true
            }
        };
        if should_report {
            self.transport.close(None);
            self.host.error(message);
        }
    }

    /// Drives inbound events and transport disconnect errors from a live [`CodexServer`]
    /// into [`receive`](Self::receive) and [`fail`](Self::fail) with generation-gated error handling.
    pub async fn run_event_loop(
        self: &Arc<Self>,
        mut event_rx: mpsc::UnboundedReceiver<CodexServerEvent>,
        mut error_rx: mpsc::UnboundedReceiver<String>,
    ) {
        loop {
            tokio::select! {
                maybe_err = error_rx.recv() => {
                    if let Some(msg) = maybe_err {
                        self.fail(&msg);
                    }
                    break;
                }
                maybe_event = event_rx.recv() => {
                    let Some(event) = maybe_event else {
                        break;
                    };
                    let generation = self.state.lock().expect("state poisoned").generation;
                    if let Err(err) = self.receive(event).await
                        && self.is_live_generation(generation)
                    {
                        self.fail(&err.to_string());
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    #[test]
    fn sha256_matches_nist_vectors_and_frame_hash_rules() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        assert!(frame_hash("data:image/jpeg;base64,AA==").is_some());
        assert!(frame_hash("data:image/png;base64,YWJj").is_some());
        assert!(frame_hash("data:image/webp;base64,AAAA").is_some());

        for bad in [
            "https://example.invalid/frame.jpg",
            "data:image/jpeg;base64,",
            "data:image/jpeg;base64,AA=",
            "data:image/png;base64,!!!!",
            "data:image/gif;base64,AAAA",
            "data:image/jpeg;base64,====",
        ] {
            assert_eq!(frame_hash(bad), None, "expected None for {bad}");
        }
    }

    #[test]
    fn too_old_and_refused_model_detection() {
        for (version, expected) in [
            ("0.138.0", true),
            ("0.176.1", true),
            ("0.177.0", false),
            ("0.178.0-alpha.3", false),
            ("1.2.0", false),
        ] {
            let ua = format!("opensky/{version} (Mac OS 26.7.3; arm64) unknown (opensky; 0.9.14)");
            assert_eq!(too_old(Some(&ua)), expected, "version={version}");
        }
        assert!(!too_old(None));
        assert!(!too_old(Some("opensky-no-slash")));

        assert!(is_refused_model(
            r#"{"error":{"code":"model_not_found","message":"not supported when using Codex"}}"#
        ));
        assert!(is_refused_model(
            "The model requires a newer version of Codex."
        ));
        assert!(!is_refused_model("You’ve hit your usage limit."));
    }

    #[test]
    fn environment_strips_provider_keys_and_settings_disable_extras() {
        let mut base = BTreeMap::new();
        for key in [
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "AI_GATEWAY_API_KEY",
            "OPENSKY_CUSTOM_API_KEY",
            "DEEPSEEK_API_KEY",
            "Another_Api_Key",
        ] {
            base.insert(key.to_string(), format!("sample-{key}"));
        }
        base.insert("PATH".to_string(), "/usr/bin".to_string());

        let sanitized = build_codex_environment(&base, Some("http://127.0.0.1:7890"));
        for key in [
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "AI_GATEWAY_API_KEY",
            "OPENSKY_CUSTOM_API_KEY",
            "DEEPSEEK_API_KEY",
            "Another_Api_Key",
        ] {
            assert!(!sanitized.contains_key(key), "key leaked: {key}");
        }
        assert_eq!(
            sanitized.get("HTTPS_PROXY").map(String::as_str),
            Some("http://127.0.0.1:7890")
        );
        assert_eq!(
            sanitized.get("NO_PROXY").map(String::as_str),
            Some(NO_PROXY_LOCAL)
        );

        // Manual proxy takes precedence over system proxy.
        let mut manual = BTreeMap::new();
        manual.insert("https_proxy".to_string(), "http://manual:8080".to_string());
        assert!(proxy_variables(&manual, Some("http://auto:7890")).is_empty());

        let args = codex_server_args(&[]);
        assert_eq!(args[0], "app-server");
        assert_eq!(args[1], "--stdio");
        let settings: Vec<&str> = args
            .windows(2)
            .filter(|w| w[0] == "-c")
            .map(|w| w[1].as_str())
            .collect();
        for name in [
            "features.apps",
            "features.goals",
            "features.hooks",
            "features.image_generation",
            "features.memories",
            "features.multi_agent",
            "features.plugins",
            "features.shell_tool",
            "features.sleep_tool",
            "features.view_image",
            "include_permissions_instructions",
            "skills.include_instructions",
            "tools.experimental_request_user_input.enabled",
        ] {
            assert!(
                settings.contains(&format!("{name}=false").as_str()),
                "missing setting for {name}"
            );
        }
        assert!(settings.contains(&"notify=[]"));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FakeEntry {
        Script,
        Executable,
        Directory,
        NotExecutable,
    }

    struct FakeFs {
        entries: HashMap<String, FakeEntry>,
        links: HashMap<String, String>,
    }

    impl CommandFs for FakeFs {
        fn exists(&self, path: &str) -> bool {
            self.entries.contains_key(path)
        }
        fn realpath(&self, path: &str) -> io::Result<String> {
            Ok(self
                .links
                .get(path)
                .cloned()
                .unwrap_or_else(|| path.to_string()))
        }
        fn is_file(&self, path: &str) -> bool {
            self.entries
                .get(path)
                .is_some_and(|e| *e != FakeEntry::Directory)
        }
        fn is_executable(&self, path: &str) -> bool {
            self.entries
                .get(path)
                .is_some_and(|e| matches!(e, FakeEntry::Executable | FakeEntry::Directory))
        }
    }

    #[test]
    fn command_resolution_mac_finder_broken_launcher_linux_and_windows() {
        let launcher = "/sample/.local/bin/codex";
        let script = "/sample/npm/bin/codex.js";
        let brew = "/opt/homebrew/bin/node";
        let intel = "/usr/local/bin/node";

        let mut fs = FakeFs {
            entries: HashMap::from([(launcher.to_string(), FakeEntry::Script)]),
            links: HashMap::from([(launcher.to_string(), script.to_string())]),
        };
        let mac_env = CommandLookupEnv {
            platform: Platform::MacOs,
            connector_path: None,
            home_dir: "/sample".to_string(),
            appdata_dir: None,
            path_env: "/usr/bin:/bin:relative".to_string(),
        };

        for node in [intel, brew, "/usr/bin/node", "/sample/.local/bin/node"] {
            fs.entries.insert(node.to_string(), FakeEntry::Executable);
            let res = resolve_command_with(&mac_env, &fs).unwrap();
            assert_eq!(res.program, node);
            assert_eq!(res.args, vec![script]);
        }

        // Broken macOS npm launcher must not block native CLI.
        let mut broken = FakeFs {
            entries: HashMap::from([
                (launcher.to_string(), FakeEntry::Script),
                ("relative/node".to_string(), FakeEntry::Executable),
                (brew.to_string(), FakeEntry::Directory),
                (
                    "/sample/.local/bin/node".to_string(),
                    FakeEntry::NotExecutable,
                ),
            ]),
            links: HashMap::from([(launcher.to_string(), script.to_string())]),
        };
        let err = resolve_command_with(&mac_env, &broken).unwrap_err();
        assert!(err.to_string().contains("Sign in with ChatGPT"));

        let native = "/usr/local/bin/codex";
        broken
            .entries
            .insert(native.to_string(), FakeEntry::Executable);
        let res = resolve_command_with(&mac_env, &broken).unwrap();
        assert_eq!(res.program, native);
        assert!(res.args.is_empty());

        // Linux falls back to "node" in PATH.
        let linux_env = CommandLookupEnv {
            platform: Platform::Linux,
            ..mac_env.clone()
        };
        let linux_fs = FakeFs {
            entries: HashMap::from([
                (launcher.to_string(), FakeEntry::Script),
                (brew.to_string(), FakeEntry::Executable),
            ]),
            links: HashMap::from([(launcher.to_string(), script.to_string())]),
        };
        let res = resolve_command_with(&linux_env, &linux_fs).unwrap();
        assert_eq!(res.program, "node");
        assert_eq!(res.args, vec![script]);

        // Windows npm codex.js lookup and connector override.
        let win_js = r"C:\Users\me\AppData\Roaming\npm\node_modules\@openai\codex\bin\codex.js";
        let win_fs = FakeFs {
            entries: HashMap::from([
                (win_js.to_string(), FakeEntry::Script),
                (r"C:\connector\codex.exe".to_string(), FakeEntry::Executable),
            ]),
            links: HashMap::new(),
        };
        let win_env = CommandLookupEnv {
            platform: Platform::Windows,
            connector_path: None,
            home_dir: r"C:\Users\me".to_string(),
            appdata_dir: Some(r"C:\Users\me\AppData\Roaming".to_string()),
            path_env: String::new(),
        };
        let res = resolve_command_with(&win_env, &win_fs).unwrap();
        assert_eq!(res.program, "node.exe");
        assert_eq!(res.args, vec![win_js]);

        let conn_env = CommandLookupEnv {
            connector_path: Some(r"C:\connector\codex.exe".to_string()),
            ..win_env
        };
        let res = resolve_command_with(&conn_env, &win_fs).unwrap();
        assert_eq!(res.program, r"C:\connector\codex.exe");
        assert!(res.args.is_empty());
    }

    #[test]
    fn codex_models_filters_malformed_and_ranks_audio_and_preferred() {
        let data = json!([
            null,
            { "inputModalities": ["image"] },
            { "model": "bad id", "inputModalities": ["image"] },
            { "model": "hidden", "inputModalities": ["image"], "hidden": true },
            { "model": "wrong", "inputModalities": "image" },
            { "model": "text-only", "inputModalities": ["text"] },
            { "model": "vision-basic", "inputModalities": ["image"], "serviceTiers": { "id": "priority" } },
            { "model": "vision-default", "inputModalities": ["image"], "isDefault": true, "serviceTiers": [null, { "id": "priority", "name": "Fast" }] },
            { "model": "audio-vision", "inputModalities": ["image", "audio"] },
        ]);
        let models = codex_models(&data);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "audio-vision");
        assert!(models[0].audio);
        assert_eq!(models[1].id, "vision-default");
        assert!(models[1].preferred);
        assert_eq!(
            models[1].tiers,
            vec![ServiceTier {
                id: "priority".to_string(),
                name: "Fast".to_string(),
            }]
        );
        assert_eq!(models[2].id, "vision-basic");
        assert!(models[2].tiers.is_empty());
    }

    #[tokio::test]
    async fn codex_server_protocol_handshake_errors_unsupported_and_inspect() {
        // 1. Non-object JSON ignored, missing error message fallback, null account result,
        //    unsupported server-initiated method returns -32601.
        let (server_in_r, server_in_w) = tokio::io::duplex(4096);
        let (server_out_r, mut server_out_w) = tokio::io::duplex(4096);

        let server = CodexServer::from_io(
            server_out_r,
            server_in_w,
            CodexClientInfo::default(),
            Duration::from_secs(5),
        );

        let peer = tokio::spawn(async move {
            let mut in_lines = BufReader::new(server_in_r).lines();

            // Request 1: demo/call
            let l1 = in_lines.next_line().await.unwrap().unwrap();
            let v1: Value = serde_json::from_str(&l1).unwrap();
            assert_eq!(v1["method"], "demo/call");
            server_out_w
                .write_all(b"null\n123\nnot-json\n{\"id\":1,\"error\":{\"code\":-32000}}\n")
                .await
                .unwrap();

            // Server sends unsupported request with id -> expects -32601 reply
            server_out_w
                .write_all(b"{\"id\":99,\"method\":\"unknown/request\",\"params\":{}}\n")
                .await
                .unwrap();
            let reply_line = in_lines.next_line().await.unwrap().unwrap();
            let reply: Value = serde_json::from_str(&reply_line).unwrap();
            assert_eq!(reply["id"], 99);
            assert_eq!(reply["error"]["code"], -32601);

            // account() -> initialize (id 2), initialized, account/read (id 3)
            let l2 = in_lines.next_line().await.unwrap().unwrap();
            let v2: Value = serde_json::from_str(&l2).unwrap();
            assert_eq!(v2["method"], "initialize");
            server_out_w
                .write_all(b"{\"id\":2,\"result\":{\"userAgent\":\"opensky/0.178.0 (Windows)\"}}\n")
                .await
                .unwrap();

            let l_init = in_lines.next_line().await.unwrap().unwrap();
            let v_init: Value = serde_json::from_str(&l_init).unwrap();
            assert_eq!(v_init["method"], "initialized");

            let l3 = in_lines.next_line().await.unwrap().unwrap();
            let v3: Value = serde_json::from_str(&l3).unwrap();
            assert_eq!(v3["method"], "account/read");
            server_out_w
                .write_all(b"{\"id\":3,\"result\":null}\n")
                .await
                .unwrap();

            // Drop pipe to simulate post-open disconnect
            drop(server_out_w);
        });

        let err = server
            .request_async("demo/call", json!({}))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Codex request failed."));

        let is_chatgpt = server.account_async().await.unwrap();
        assert!(!is_chatgpt);
        assert!(!server.is_outdated());

        peer.await.unwrap();
        let mut err_rx = server.take_error_rx().unwrap();
        let disc = err_rx.recv().await.unwrap();
        assert_eq!(disc, CODEX_DISCONNECTED);

        // 2. Pre-open disconnect reports CODEX_STOPPED_UPDATE
        let (_in_r, in_w) = tokio::io::duplex(1024);
        let (out_r, out_w) = tokio::io::duplex(1024);
        let pre_open = CodexServer::from_io(
            out_r,
            in_w,
            CodexClientInfo::default(),
            Duration::from_secs(5),
        );
        drop(out_w);
        let open_err = pre_open.open().await.unwrap_err();
        assert_eq!(open_err.to_string(), CODEX_STOPPED_UPDATE);

        // 3. inspect_with_server for outdated, current, and broken
        for (ua, expected) in [
            (
                Some("opensky/0.138.0 (Ubuntu)"),
                CodexInspection {
                    works: true,
                    outdated: true,
                },
            ),
            (
                Some("opensky/0.178.0 (Ubuntu)"),
                CodexInspection {
                    works: true,
                    outdated: false,
                },
            ),
            (
                None,
                CodexInspection {
                    works: true,
                    outdated: false,
                },
            ),
        ] {
            let result = inspect_with_server(|| {
                let (in_r, in_w) = tokio::io::duplex(1024);
                let (out_r, mut out_w) = tokio::io::duplex(1024);
                tokio::spawn(async move {
                    let mut lines = BufReader::new(in_r).lines();
                    let _ = lines.next_line().await;
                    let payload = match ua {
                        Some(s) => json!({ "id": 1, "result": { "userAgent": s } }),
                        None => json!({ "id": 1, "result": {} }),
                    };
                    let _ = out_w.write_all(format!("{payload}\n").as_bytes()).await;
                    let _ = lines.next_line().await;
                });
                Ok(CodexServer::from_io(
                    out_r,
                    in_w,
                    CodexClientInfo::default(),
                    Duration::from_secs(5),
                ))
            })
            .await;
            assert_eq!(result, expected);
        }

        let broken =
            inspect_with_server(|| Err(CodexError::Launch(CODEX_LAUNCH_ERROR.to_string()))).await;
        assert_eq!(
            broken,
            CodexInspection {
                works: false,
                outdated: false,
            }
        );

        // 4. Request timeout
        let (_t_in_r, t_in_w) = tokio::io::duplex(1024);
        let (t_out_r, _t_out_w) = tokio::io::duplex(1024);
        let slow = CodexServer::from_io(
            t_out_r,
            t_in_w,
            CodexClientInfo::default(),
            Duration::from_millis(25),
        );
        let timeout_err = slow
            .request_async("slow/call", json!({}))
            .await
            .unwrap_err();
        assert_eq!(timeout_err, CodexError::Timeout("slow/call".to_string()));
        assert_eq!(timeout_err.to_string(), "Codex timed out during slow/call");
    }

    struct MockTransport {
        account_ok: bool,
        outdated: bool,
        models: Value,
        config_reply: Option<Value>,
        reject_agents_once: AtomicBool,
        sent: Mutex<Vec<Value>>,
        requests: Mutex<Vec<(String, Value)>>,
        closed: AtomicBool,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                account_ok: true,
                outdated: false,
                models: json!([{ "model": "mock", "inputModalities": ["audio", "image"] }]),
                config_reply: Some(json!({ "config": {} })),
                reject_agents_once: AtomicBool::new(false),
                sent: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                closed: AtomicBool::new(false),
            }
        }

        fn last_sent(&self) -> Value {
            self.sent.lock().unwrap().last().cloned().unwrap()
        }

        fn requests_named(&self, method: &str) -> Vec<Value> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|(m, _)| m == method)
                .map(|(_, p)| p.clone())
                .collect()
        }
    }

    impl CodexTransport for MockTransport {
        fn account(&self) -> BoxFuture<'_, Result<bool, CodexError>> {
            let ok = self.account_ok;
            Box::pin(async move { Ok(ok) })
        }

        fn request(&self, method: &str, params: Value) -> BoxFuture<'_, Result<Value, CodexError>> {
            let method = method.to_string();
            self.requests
                .lock()
                .unwrap()
                .push((method.clone(), params.clone()));
            Box::pin(async move {
                match method.as_str() {
                    "model/list" => Ok(json!({ "data": self.models })),
                    "config/read" => match &self.config_reply {
                        Some(v) => Ok(v.clone()),
                        None => Err(CodexError::Rpc("Unknown method".to_string())),
                    },
                    "thread/start" => {
                        if params.pointer("/config/agents").is_some()
                            && self.reject_agents_once.swap(false, Ordering::SeqCst)
                        {
                            return Err(CodexError::Rpc(
                                "invalid type: boolean `false`".to_string(),
                            ));
                        }
                        Ok(json!({ "thread": { "id": "test" } }))
                    }
                    "turn/start" => Ok(json!({ "turn": { "id": "turn" } })),
                    "turn/interrupt" => Ok(json!({})),
                    _ => Ok(json!({})),
                }
            })
        }

        fn send(&self, msg: Value) -> Result<(), CodexError> {
            self.sent.lock().unwrap().push(msg);
            Ok(())
        }

        fn is_outdated(&self) -> bool {
            self.outdated
        }

        fn close(&self, _message: Option<&str>) {
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    type ObserveFn = Box<dyn Fn(&str, bool) -> Option<String> + Send + Sync>;
    type BoundActionLog = Vec<(String, Vec<Value>)>;

    struct MockHost {
        frames: Mutex<Vec<String>>,
        default_frame: String,
        events: Mutex<Vec<String>>,
        actions: Mutex<Vec<Vec<Value>>>,
        done_replies: Mutex<Vec<String>>,
        errors: Mutex<Vec<String>>,
        statuses: Mutex<Vec<String>>,
        observe_fn: Option<ObserveFn>,
        enable_bind: bool,
        enable_zoom: bool,
        zoom_image: Option<String>,
        zoom_calls: Mutex<Vec<ZoomBox>>,
        bound_actions: Arc<Mutex<BoundActionLog>>,
        transcripts: Mutex<Vec<String>>,
        workflow_reply: Mutex<Option<String>>,
        numbers_reply: Mutex<Option<String>>,
        point_match: Mutex<Option<String>>,
        observe_gate: Option<Arc<Notify>>,
        observe_started: Option<Arc<Notify>>,
    }

    impl MockHost {
        fn new() -> Self {
            Self {
                frames: Mutex::new(Vec::new()),
                default_frame: "sample".to_string(),
                events: Mutex::new(Vec::new()),
                actions: Mutex::new(Vec::new()),
                done_replies: Mutex::new(Vec::new()),
                errors: Mutex::new(Vec::new()),
                statuses: Mutex::new(Vec::new()),
                observe_fn: None,
                enable_bind: false,
                enable_zoom: false,
                zoom_image: None,
                zoom_calls: Mutex::new(Vec::new()),
                bound_actions: Arc::new(Mutex::new(Vec::new())),
                transcripts: Mutex::new(Vec::new()),
                workflow_reply: Mutex::new(None),
                numbers_reply: Mutex::new(None),
                point_match: Mutex::new(None),
                observe_gate: None,
                observe_started: None,
            }
        }
    }

    impl CodexHost for MockHost {
        fn arm(&self) {}
        fn cancel(&self) {
            self.events.lock().unwrap().push("cancel".to_string());
        }
        fn status(&self, text: &str) {
            self.statuses.lock().unwrap().push(text.to_string());
        }
        fn done(&self, text: &str) {
            self.done_replies.lock().unwrap().push(text.to_string());
        }
        fn error(&self, message: &str) {
            self.errors.lock().unwrap().push(message.to_string());
        }
        fn frame(&self) -> BoxFuture<'_, Result<String, CodexError>> {
            self.events.lock().unwrap().push("frame".to_string());
            let mut q = self.frames.lock().unwrap();
            let frame = if q.is_empty() {
                self.default_frame.clone()
            } else {
                q.remove(0)
            };
            Box::pin(async move { Ok(frame) })
        }
        fn supports_observe(&self) -> bool {
            self.observe_fn.is_some() || self.observe_gate.is_some()
        }
        fn observe(
            &self,
            frame: &str,
            full: bool,
        ) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
            let frame = frame.to_string();
            let gate = self.observe_gate.clone();
            let started = self.observe_started.clone();
            let hint = self.observe_fn.as_ref().and_then(|f| f(&frame, full));
            Box::pin(async move {
                if let Some(s) = started {
                    s.notify_one();
                }
                if let Some(g) = gate {
                    g.notified().await;
                }
                Ok(hint)
            })
        }
        fn supports_bind(&self) -> bool {
            self.enable_bind
        }
        fn bind(&self, frame: &str) -> Result<BoundAct, CodexError> {
            let frame = frame.to_string();
            let sink = Arc::clone(&self.bound_actions);
            Ok(Box::new(move |steps| {
                Box::pin(async move {
                    sink.lock().unwrap().push((frame, steps));
                    Ok(Some("Bound".to_string()))
                })
            }))
        }
        fn supports_zoom(&self) -> bool {
            self.enable_zoom
        }
        fn zoom(
            &self,
            box_: ZoomBox,
            source: &str,
            _bound: Option<BoundAct>,
        ) -> BoxFuture<'_, Result<ZoomShot, CodexError>> {
            self.zoom_calls.lock().unwrap().push(box_);
            let frame = source.to_string();
            let image = self
                .zoom_image
                .clone()
                .unwrap_or_else(|| "data:image/jpeg;base64,AQID".to_string());
            Box::pin(async move {
                Ok(ZoomShot {
                    frame,
                    image,
                    region: ZoomRegion {
                        x: box_.x as f64,
                        y: box_.y as f64,
                        w: box_.w as f64,
                        h: box_.h as f64,
                    },
                    bounds: None,
                })
            })
        }
        fn act(
            &self,
            steps: Vec<Value>,
            _local: bool,
        ) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
            self.actions.lock().unwrap().push(steps);
            Box::pin(async { Ok(Some("Marked".to_string())) })
        }
        fn transcribe(
            &self,
            _audio: &str,
            _language: &str,
        ) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
            let mut q = self.transcripts.lock().unwrap();
            let next = if q.is_empty() {
                None
            } else {
                Some(q.remove(0))
            };
            Box::pin(async move { Ok(next) })
        }
        fn workflow(&self, _text: &str) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
            let reply = self.workflow_reply.lock().unwrap().clone();
            Box::pin(async move { Ok(reply) })
        }
        fn numbers(&self, _text: &str) -> BoxFuture<'_, Result<Option<String>, CodexError>> {
            let reply = self.numbers_reply.lock().unwrap().clone();
            Box::pin(async move { Ok(reply) })
        }
        fn point(&self, text: &str) -> BoxFuture<'_, Result<bool, CodexError>> {
            let matched = self
                .point_match
                .lock()
                .unwrap()
                .as_deref()
                .is_some_and(|m| m == text);
            Box::pin(async move { Ok(matched) })
        }
    }

    fn desktop_call(id: i64, steps: Value) -> CodexServerEvent {
        CodexServerEvent {
            id: Some(RpcId::Number(id)),
            method: "item/tool/call".to_string(),
            params: json!({
                "threadId": "test",
                "turnId": "turn",
                "tool": "desktop",
                "arguments": { "steps": steps },
            }),
        }
    }

    #[tokio::test]
    async fn subscription_blocks_no_account_and_unknown_mcp_servers_and_disables_user_servers() {
        // 1. No ChatGPT account -> never captures frame and closes.
        let mut tr = MockTransport::new();
        tr.account_ok = false;
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::new(tr),
            Arc::clone(&host),
        );
        let err = bot.ask(Some("hello"), None).await.unwrap_err();
        assert!(err.to_string().contains("Sign in"));
        assert!(host.events.lock().unwrap().is_empty());
        assert!(bot.is_closed());

        // 2. config/read failure blocks thread/start.
        let mut tr = MockTransport::new();
        tr.config_reply = None;
        let tr = Arc::new(tr);
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );
        let err = bot.ask(Some("hello"), None).await.unwrap_err();
        assert!(err.to_string().contains("Update the Codex CLI"));
        assert!(tr.requests_named("thread/start").is_empty());
        assert!(bot.is_closed());

        // 3. Disables user MCP servers and falls back when older Codex rejects `agents`.
        let mut tr = MockTransport::new();
        tr.config_reply = Some(json!({
            "config": {
                "mcp_servers": {
                    "notes": { "command": "notes" },
                    "with.dot": {},
                }
            }
        }));
        tr.reject_agents_once.store(true, Ordering::SeqCst);
        let tr = Arc::new(tr);
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig {
                cwd: Some("/tmp/opensky".to_string()),
                ..SubscriptionConfig::default()
            },
            Arc::clone(&tr),
            Arc::clone(&host),
        );
        bot.ready().await.unwrap();
        let starts = tr.requests_named("thread/start");
        assert_eq!(starts.len(), 2);
        assert_eq!(
            starts[0]["config"],
            json!({
                "agents": { "enabled": false },
                "mcp_servers": {
                    "notes": { "enabled": false },
                    "with.dot": { "enabled": false },
                }
            })
        );
        assert_eq!(
            starts[1]["config"],
            json!({
                "mcp_servers": {
                    "notes": { "enabled": false },
                    "with.dot": { "enabled": false },
                }
            })
        );
        assert_eq!(starts[0]["developerInstructions"], "");
        assert!(
            starts[0]["baseInstructions"]
                .as_str()
                .unwrap()
                .contains("tools.desktop")
        );
    }

    #[tokio::test]
    async fn subscription_deduplicates_frames_and_repeats_first_wait_after_change() {
        let blue = "data:image/jpeg;base64,AAAA";
        let red = "data:image/jpeg;base64,BBBB";
        let tr = Arc::new(MockTransport::new());
        let mut host = MockHost::new();
        host.frames = Mutex::new(vec![
            blue.into(),
            blue.into(),
            red.into(),
            red.into(),
            red.into(),
            blue.into(),
        ]);
        let host = Arc::new(host);
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.ask(Some("watch"), None).await.unwrap();
        let wait = json!({ "action": "wait", "effect": "none" });
        let click = json!({ "action": "click", "effect": "none", "x": 800, "y": 200 });

        // 1. Wait on same initial screen -> no image attached
        bot.receive(desktop_call(1, json!([wait]))).await.unwrap();
        assert_eq!(
            tr.last_sent()["result"]["contentItems"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert!(
            tr.last_sent()["result"]["contentItems"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Fresh screenshot is unchanged")
        );

        // 2. Click changes screen to red -> image attached
        bot.receive(desktop_call(2, json!([click]))).await.unwrap();
        assert_eq!(tr.last_sent()["result"]["contentItems"][1]["imageUrl"], red);

        // 3. First wait after change on same red -> image REPEATED once
        bot.receive(desktop_call(3, json!([wait, wait])))
            .await
            .unwrap();
        assert_eq!(tr.last_sent()["result"]["contentItems"][1]["imageUrl"], red);
        assert!(
            tr.last_sent()["result"]["contentItems"][0]["text"]
                .as_str()
                .unwrap()
                .contains("stayed the same while waiting")
        );

        // 4. Subsequent wait on same red -> image omitted again
        bot.receive(desktop_call(4, json!([wait]))).await.unwrap();
        assert_eq!(
            tr.last_sent()["result"]["contentItems"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // 5. Screen changes back to blue -> image attached
        bot.receive(desktop_call(5, json!([wait]))).await.unwrap();
        assert_eq!(
            tr.last_sent()["result"]["contentItems"][1]["imageUrl"],
            blue
        );
    }

    #[tokio::test]
    async fn subscription_one_shot_correction_and_replan_limits() {
        let tr = Arc::new(MockTransport::new());
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );
        bot.ask(Some("Use Copy"), None).await.unwrap();

        // Out-of-range click gets one correction
        let bad = json!({ "action": "click", "effect": "none", "x": 1250, "y": 615 });
        let fixed = json!({ "action": "click", "effect": "none", "x": 475, "y": 380 });
        bot.receive(desktop_call(1, json!([bad]))).await.unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], false);
        assert!(
            tr.last_sent()["result"]["contentItems"][0]["text"]
                .as_str()
                .unwrap()
                .contains("0 to 1000")
        );
        assert!(host.actions.lock().unwrap().is_empty());

        // Valid plan runs and resets replan budget
        bot.receive(desktop_call(2, json!([fixed]))).await.unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], true);
        assert_eq!(host.actions.lock().unwrap().len(), 1);

        // Next bad call gets corrected again, but a second consecutive bad call fails
        bot.receive(desktop_call(3, json!([bad]))).await.unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], false);
        let err = bot
            .receive(desktop_call(4, json!([bad])))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Invalid position"));

        // Overlapping call while blocked returns ONE_AT_A_TIME
        bot.receive(desktop_call(5, json!([fixed]))).await.unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], false);
        assert_eq!(
            tr.last_sent()["result"]["contentItems"][0]["text"],
            ONE_AT_A_TIME
        );
    }

    #[tokio::test]
    async fn subscription_prevents_silent_done_after_failed_correction_and_enforces_max_rounds() {
        let tr = Arc::new(MockTransport::new());
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );
        bot.ask(Some("Copy image"), None).await.unwrap();

        bot.receive(desktop_call(
            1,
            json!([{ "action": "copy_region", "effect": "none" }]),
        ))
        .await
        .unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], false);

        // turn/completed with empty reply after unrecovered replan must fail
        let err = bot
            .receive(CodexServerEvent {
                id: None,
                method: "turn/completed".to_string(),
                params: json!({
                    "threadId": "test",
                    "turn": { "id": "turn", "status": "completed" }
                }),
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Invalid position"));

        // MAX_ROUNDS (20) triggers LongPause on 21st round
        bot.ask(Some("play"), None).await.unwrap();
        for id in 1..=21 {
            let res = bot
                .receive(desktop_call(
                    id,
                    json!([{ "action": "click", "effect": "none", "x": id, "y": 5 }]),
                ))
                .await;
            if id <= 20 {
                res.unwrap();
            } else {
                assert_eq!(res.unwrap_err(), CodexError::LongPause);
            }
        }
    }

    #[tokio::test]
    async fn subscription_zoom_closeup_translation_and_correction() {
        let full = "data:image/jpeg;base64,AAAA";
        let detail = "data:image/jpeg;base64,BBBB";
        let tr = Arc::new(MockTransport::new());
        let mut host = MockHost::new();
        host.default_frame = full.to_string();
        host.enable_zoom = true;
        host.zoom_image = Some(detail.to_string());
        let host = Arc::new(host);
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.ask(Some("mark icon"), None).await.unwrap();

        // Out-of-bounds zoom is corrected once
        bot.receive(desktop_call(
            1,
            json!([{ "action": "zoom", "x": 900, "y": 200, "w": 150, "h": 100, "effect": "none" }]),
        ))
        .await
        .unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], false);
        assert!(
            tr.last_sent()["result"]["contentItems"][0]["text"]
                .as_str()
                .unwrap()
                .contains("at most 1000")
        );

        // Valid zoom reads close-up without executing input
        bot.receive(desktop_call(
            2,
            json!([{ "action": "zoom", "x": 300, "y": 200, "w": 150, "h": 100, "effect": "none" }]),
        ))
        .await
        .unwrap();
        assert_eq!(tr.last_sent()["result"]["success"], true);
        assert_eq!(
            tr.last_sent()["result"]["contentItems"][1]["imageUrl"],
            detail
        );
        assert!(host.actions.lock().unwrap().is_empty());

        // Action in close-up translates (400, 250) -> (360, 225) and returns to full screen
        bot.receive(desktop_call(
            3,
            json!([{ "action": "label", "effect": "none", "x": 400, "y": 250, "text": "Here" }]),
        ))
        .await
        .unwrap();
        let actions = host.actions.lock().unwrap();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0][0]["x"], 360.0);
        assert_eq!(actions[0][0]["y"], 225.0);
        assert!(
            tr.last_sent()["result"]["contentItems"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Full screen again")
        );
        assert_eq!(
            tr.last_sent()["result"]["contentItems"][1]["imageUrl"],
            full
        );
    }

    #[tokio::test]
    async fn subscription_outdated_refused_model_and_service_tier_pause() {
        let mut tr = MockTransport::new();
        tr.outdated = true;
        tr.models = json!([{
            "model": "mock",
            "inputModalities": ["audio", "image"],
            "serviceTiers": [{ "id": "priority", "name": "Fast" }]
        }]);
        let tr = Arc::new(tr);
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig {
                speed: Some("priority".to_string()),
                ..SubscriptionConfig::default()
            },
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.ask(Some("hi"), None).await.unwrap();
        assert_eq!(bot.pause_blocks(), FAST_PAUSE_BLOCKS);
        assert_eq!(
            tr.requests_named("turn/start")[0]["serviceTierForTurn"],
            "priority"
        );

        let err = bot
            .receive(CodexServerEvent {
                id: None,
                method: "turn/completed".to_string(),
                params: json!({
                    "threadId": "test",
                    "turn": {
                        "id": "turn",
                        "status": "failed",
                        "error": { "message": "model_not_found: not supported when using Codex" }
                    }
                }),
            })
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), NEEDS_NEWER_CODEX);
    }

    #[tokio::test]
    async fn subscription_local_voice_routes_navigation_workflow_and_falls_through_to_text() {
        let mut tr = MockTransport::new();
        tr.models = json!([{ "model": "mock", "inputModalities": ["image"] }]);
        let tr = Arc::new(tr);
        let mut host = MockHost::new();
        host.transcripts = Mutex::new(vec![
            "[BLANK_AUDIO]".to_string(),
            "Scroll down.".to_string(),
            "A little more.".to_string(),
            "Take a screenshot.".to_string(),
            "Click the blue button".to_string(),
        ]);
        let host = Arc::new(host);
        let bot = CodexSubscription::new(
            SubscriptionConfig {
                local_voice: true,
                language: "en".to_string(),
                ..SubscriptionConfig::default()
            },
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.voice_ready().await.unwrap();
        assert_eq!(bot.rate(), LOCAL_VOICE_SAMPLE_RATE_HZ);

        // 1. Blank audio -> no turn started
        bot.ask(None, Some("data:audio/wav;base64,AA=="))
            .await
            .unwrap();
        assert_eq!(
            host.done_replies.lock().unwrap().last().map(String::as_str),
            Some(NO_TRANSCRIPT_MESSAGE)
        );
        assert!(tr.requests_named("turn/start").is_empty());

        // 2. Scroll down + follow-up "A little more" + screenshot stay local
        for _ in 0..3 {
            bot.ask(None, Some("data:audio/wav;base64,AA=="))
                .await
                .unwrap();
        }
        assert!(tr.requests_named("turn/start").is_empty());
        {
            let acts = host.actions.lock().unwrap();
            assert_eq!(acts.len(), 3);
            assert_eq!(acts[0][0]["dy"], 600);
            assert_eq!(acts[1][0]["dy"], 200);
            assert_eq!(acts[2][0]["action"], "copy_region");
        }

        // 3. General instruction goes to ChatGPT as text + frame (never audio)
        bot.ask(None, Some("data:audio/wav;base64,AA=="))
            .await
            .unwrap();
        let turns = tr.requests_named("turn/start");
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0]["input"][1]["type"], "text");
        assert_eq!(turns[0]["input"][1]["text"], "Click the blue button");
    }

    #[tokio::test]
    async fn subscription_interrupt_drops_in_flight_observation_and_closed_ignores_calls() {
        let gate = Arc::new(Notify::new());
        let started = Arc::new(Notify::new());
        let tr = Arc::new(MockTransport::new());
        let mut host = MockHost::new();
        host.observe_gate = Some(Arc::clone(&gate));
        host.observe_started = Some(Arc::clone(&started));
        let host = Arc::new(host);
        let bot = Arc::new(CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        ));

        let b1 = Arc::clone(&bot);
        let ask_task = tokio::spawn(async move { b1.ask(Some("show"), None).await });
        started.notified().await;
        bot.interrupt();
        gate.notify_one();
        ask_task.await.unwrap().unwrap();
        assert!(tr.requests_named("turn/start").is_empty());

        bot.close();
        bot.ask(Some("after close"), None).await.unwrap();
        assert!(bot.audio(&vec![20u8; 960]).is_empty());
    }

    #[test]
    fn speech_segmenter_rejects_short_noise_and_emits_wav_after_pause() {
        let mut speech = SpeechSegmenter::new(DIRECT_AUDIO_SAMPLE_RATE_HZ, false);
        let quiet = vec![0u8; 960];
        let loud = vec![20u8; 960];

        assert!(speech.push(&loud).is_empty());
        for _ in 0..30 {
            assert!(speech.push(&quiet).is_empty());
        }

        let mut started = 0;
        let mut clips = Vec::new();
        for _ in 0..10 {
            for ev in speech.push(&loud) {
                if matches!(ev, SpeechEvent::Started) {
                    started += 1;
                }
            }
        }
        for _ in 0..60 {
            for ev in speech.push(&quiet) {
                if let SpeechEvent::Submitted { audio_uri, .. } = ev {
                    clips.push(audio_uri);
                }
            }
        }
        assert_eq!(started, 1);
        assert_eq!(clips.len(), 1);
        let b64 = clips[0]
            .strip_prefix("data:audio/wav;base64,")
            .expect("wav data uri");
        let wav = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("valid base64");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            24_000
        );
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize,
            wav.len() - 44
        );
    }

    #[tokio::test]
    async fn subscription_binds_control_refs_and_never_replans_invalid_ref_batch() {
        let tr = Arc::new(MockTransport::new());
        let mut host = MockHost::new();
        host.observe_fn = Some(Box::new(|_, _| Some("Latest control".to_string())));
        host.enable_bind = true;
        let host = Arc::new(host);
        let bot = CodexSubscription::new(
            SubscriptionConfig {
                control_refs: true,
                ..SubscriptionConfig::default()
            },
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.ask(Some("Select the menu"), None).await.unwrap();
        let schema = tr.requests_named("thread/start")[0]["dynamicTools"].to_string();
        assert!(schema.contains("\"click_control\""));

        let step = json!({
            "action": "click_control",
            "ref": "c111111111111-1",
            "effect": "none"
        });
        bot.receive(desktop_call(1, json!([step]))).await.unwrap();
        assert_eq!(host.bound_actions.lock().unwrap().len(), 1);
        assert_eq!(host.bound_actions.lock().unwrap()[0].1, vec![step.clone()]);

        // Invalid batch with a ref must NOT trigger replanning.
        let mut oversized = vec![json!({ "action": "wait", "effect": "none" }); 8];
        oversized.push(step);
        let sent_before = tr.sent.lock().unwrap().len();
        let err = bot
            .receive(desktop_call(2, Value::Array(oversized)))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Unsupported action"));
        assert_eq!(tr.sent.lock().unwrap().len(), sent_before);
    }

    #[tokio::test]
    async fn subscription_audio_onset_interrupts_turn_without_clearing_new_speech() {
        let tr = Arc::new(MockTransport::new());
        let host = Arc::new(MockHost::new());
        let bot = CodexSubscription::new(
            SubscriptionConfig::default(),
            Arc::clone(&tr),
            Arc::clone(&host),
        );

        bot.ask(Some("first"), None).await.unwrap();
        assert!(bot.has_active_turn());

        let loud = vec![20u8; 960];
        let quiet = vec![0u8; 960];
        let mut started = 0;
        let mut submitted = 0;
        for _ in 0..10 {
            for ev in bot.audio(&loud) {
                if matches!(ev, SpeechEvent::Started) {
                    started += 1;
                }
            }
        }
        assert_eq!(started, 1);
        assert!(!bot.has_active_turn());

        for _ in 0..60 {
            for ev in bot.audio(&quiet) {
                if matches!(ev, SpeechEvent::Submitted { .. }) {
                    submitted += 1;
                }
            }
        }
        assert_eq!(submitted, 1);
    }
}
