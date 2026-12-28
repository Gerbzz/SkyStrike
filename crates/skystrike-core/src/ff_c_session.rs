//! Freefall client session lifecycle, command execution, safety arbitration,
//! privacy gating, and recovery state machine ported into `skystrike-core`.
//!
//! Defaults are fail-safe:
//! - [`Mode::DryRun`] plans every event without posting OS input.
//! - [`CaptureScope::FullScreen`] captures display 1 unless bound to a target
//!   via [`CaptureScope::Private`].
//! - [`ConfirmPolicy::Deny`] denies confirmations on headless clients.
//! - Pressing `Esc` twice stops the session in every mode and releases all held
//!   keys and mouse buttons.
//! - Password manager windows are hidden by default and password fields fail
//!   closed until explicitly confirmed on a retained frame.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Constants & diagnostic messages
// ---------------------------------------------------------------------------

/// Default WebSocket endpoint path for the local brain.
pub const SESSION_PATH: &str = "/v1/session";

/// Capabilities advertised by this client session.
pub const CAPABILITIES: [&str; 2] = ["ax.query", "ax.elements"];

/// Supported platform names in `session.create`.
pub const PLATFORMS: [&str; 3] = ["macos", "windows", "linux"];

/// Binary media frame header size (`>BdI`: 1-byte kind + 8-byte f64 ts + 4-byte u32 seq).
pub const MEDIA_HEADER_BYTES: usize = 13;

/// Maximum characters allowed in a `type` command.
pub const MAX_TYPE_CHARS: usize = 2_000;

/// Maximum milliseconds allowed in a `wait` command.
pub const MAX_WAIT_MS: u64 = 10_000;

/// Maximum characters allowed in an `open` target.
pub const MAX_OPEN_CHARS: usize = 200;

/// Screenshot pixels per scroll line.
pub const SCROLL_PX_PER_LINE: i64 = 40;

/// Wheel lines per detent notch.
pub const LINES_PER_NOTCH: i64 = 3;

/// Crop padding in global points around bound windows in Private mode.
pub const CROP_PADDING_PT: f64 = 8.0;

/// Maximum characters kept in a dialog's text summary.
pub const DIALOG_LIMIT: usize = 200;

/// Maximum accessibility nodes scanned inside a dialog for its text summary.
const DIALOG_NODES: usize = 80;

/// Maximum numbered elements emitted in a single element table.
pub const MAX_ELEMENTS: usize = 150;

/// Maximum characters kept in a reported focused element name.
pub const FOCUS_NAME_LIMIT: usize = 120;

/// Role assigned to password fields in element tables and focus reports.
pub const SECURE_ROLE: &str = "password";

/// Error returned when a command would type into a password field without
/// explicit confirmation on that command.
pub const SECURE_FIELD: &str = "secure_field";

/// Error returned when an element line targets a password row in Background mode.
pub const SECURE_BACKGROUND_FOCUS: &str = "background_focus: a password field is focused before typing, which would steal the foreground in Background mode; click it, then type";

/// Tag stamped onto agent-injected input events so the OS user monitor ignores them.
pub const EVENT_TAG: i64 = 0x05C7_D1FE;

/// Number of recent frame coordinate mappings retained for command targeting.
pub const KEEP_FRAMES: usize = 16;

/// Number of recent accessibility element tables retained for `#N` lookups.
pub const KEEP_TABLES: usize = 8;

/// Maximum unread incoming messages buffered by [`Client::keep_alive`].
pub const KEEP_UNREAD: usize = 256;

/// How long after a command a focus read is re-sent so the brain accepts it
/// after its focus-report settle lag (`1.2 s` + transit margin).
pub const FOCUS_SETTLE: Duration = Duration::from_millis(1500);

/// Error when `start` has an owner token and the brain fails to prove it holds it.
pub const NOT_OURS: &str = "brain not verified: the program at the brain's address did not prove it is the brain \
     this launch started, so nothing was sent. Another program may hold the port; close Freefall and start it again";

/// Close reason emitted by a brain that only serves the launcher that started it.
const OWNER_ONLY_REASON: &str = "serves only the app that started it";

/// Plain-language error when another instance's owner-locked brain holds the port.
pub const ANOTHER_FREEFALL: &str = "another Freefall is running, and its brain serves only the Freefall that started it, \
     so this run sent nothing. Close that Freefall first (on Windows, the \"Freefall brain\" window on the taskbar), \
     then start Freefall again";

const POINTER_REFUSAL_HINT: &str = "Background pointer input refused. Check that the requested point is inside the target window and unobstructed.";
const KEYBOARD_REFUSAL_HINT: &str = "Background keyboard/text input refused. Check that the target window is still open and the intended field is selected.";

/// Wire event names shared between client and brain.
pub mod ev {
    // client -> brain
    pub const SESSION_CREATE: &str = "session.create";
    pub const INPUT_TEXT_APPEND: &str = "input.text.append";
    pub const COMMAND_RESULTS: &str = "computer.command.results";
    pub const INPUT_NACK: &str = "computer.input.nack";
    pub const CONFIRM_REPLY: &str = "confirm.reply";
    pub const CLIENT_STATE: &str = "client.state";
    pub const FRAME_META: &str = "media.frame.meta";
    pub const AX_RESULT: &str = "ax.result";
    pub const AX_ELEMENTS: &str = "ax.elements";

    // brain -> client
    pub const SESSION_CREATED: &str = "session.created";
    pub const LABEL_UPDATED: &str = "computer.label.updated";
    pub const COMMANDS: &str = "computer.commands";
    pub const CONFIRM_REQUEST: &str = "confirm.request";
    pub const SAY: &str = "say";
    pub const TASK_UPDATED: &str = "task.updated";
    pub const ERROR: &str = "error";
    pub const AX_QUERY: &str = "ax.query";
}

// ---------------------------------------------------------------------------
// Wire protocol types
// ---------------------------------------------------------------------------

/// Session execution mode.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Plan every event, post nothing. The default.
    #[default]
    DryRun,
    /// Act on the bound target app only, without stealing the pointer.
    Background,
    /// Post real foreground input; requires explicit drive consent.
    Drive,
    /// Explain, point, and draw; never posts input.
    Guide,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::DryRun => "dry-run",
            Mode::Background => "background",
            Mode::Drive => "drive",
            Mode::Guide => "guide",
        }
    }

    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "dry-run" => Some(Mode::DryRun),
            "background" => Some(Mode::Background),
            "drive" => Some(Mode::Drive),
            "guide" => Some(Mode::Guide),
            _ => None,
        }
    }

    /// Modes where nothing is ever posted to an OS app.
    pub fn posts_nothing(self) -> bool {
        matches!(self, Mode::DryRun | Mode::Guide)
    }
}

/// Platform inferred from a client identifier prefix.
pub fn platform_of(client_name: &str) -> Option<&'static str> {
    let base = client_name.split('/').next().unwrap_or_default();
    match base {
        "freefall-windows" | "skystrike-windows" => Some("windows"),
        "freefall-linux" | "skystrike-linux" => Some("linux"),
        _ => None,
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DisplayInfo {
    pub id: u32,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub origin: [f64; 2],
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct AxFocus {
    pub role: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_cmd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SessionCreate {
    pub client: String,
    pub displays: Vec<DisplayInfo>,
    pub modes: Vec<Mode>,
    pub mode: Mode,
    pub input_backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_app: Option<String>,
    pub capabilities: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drive_consent: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_nonce: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_proof: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct InputTextAppend {
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct FrameMeta {
    pub seq: u32,
    pub width: u32,
    pub height: u32,
    pub display: u32,
    pub scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_rect: Option<Vec<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<[f64; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub windows: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub captured: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ObservedElement {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Structured observation returned inside [`CommandResult::observed`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ObservedOutcome {
    pub via: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<ObservedElement>,
}

impl ObservedOutcome {
    pub fn via(via: impl Into<String>) -> Self {
        ObservedOutcome {
            via: via.into(),
            planned: None,
            released: None,
            element: None,
        }
    }

    pub fn via_with_element(via: impl Into<String>, element: ObservedElement) -> Self {
        ObservedOutcome {
            via: via.into(),
            planned: None,
            released: None,
            element: Some(element),
        }
    }

    pub fn dry_run(planned: Vec<String>, element: Option<ObservedElement>) -> Self {
        ObservedOutcome {
            via: "dry-run".into(),
            planned: Some(planned),
            released: None,
            element,
        }
    }

    pub fn released(via: impl Into<String>, released: Vec<String>) -> Self {
        ObservedOutcome {
            via: via.into(),
            planned: None,
            released: Some(released),
            element: None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CommandResult {
    pub cmd_id: String,
    pub ok: bool,
    pub at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed: Option<ObservedOutcome>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CommandResults {
    pub results: Vec<CommandResult>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum NackScope {
    UserInput,
    Escape,
    Permission,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct InputNack {
    pub scope: NackScope,
    pub cmd_ids: Vec<String>,
    pub released: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ConfirmReply {
    pub confirm_id: String,
    pub approved: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ClientState {
    pub held: Vec<String>,
    pub frontmost_app: Option<String>,
    pub pointer: Point,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drive_consent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_focus: Option<AxFocus>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct AxElement {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct AxElements {
    pub table: String,
    pub frame_seq: u32,
    pub frame: [u32; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elements: Option<Vec<AxElement>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unchanged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offscreen: Option<Vec<AxElement>>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct AxResult {
    pub query_id: String,
    pub app: Option<String>,
    pub elements: Vec<AxElement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<[u32; 2]>,
}

/// Typed payload emitted by the client inside [`ClientEnvelope`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(untagged)]
pub enum ClientPayload {
    SessionCreate(SessionCreate),
    InputTextAppend(InputTextAppend),
    FrameMeta(FrameMeta),
    AxElements(AxElements),
    CommandResults(CommandResults),
    ConfirmReply(ConfirmReply),
    AxResult(AxResult),
    InputNack(InputNack),
    ClientState(ClientState),
}

/// Wire envelope sent from client to brain.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ClientEnvelope {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default)]
    pub ts: f64,
    pub data: ClientPayload,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SessionCreated {
    pub session: String,
    pub brain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_key_env: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub decider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_local: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_proof: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct LabelUpdated {
    pub label: String,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub display: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ElementRef {
    pub table: String,
    pub n: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct WireCommand {
    pub cmd_id: String,
    pub line: String,
    #[serde(default)]
    pub seq: Option<u32>,
    #[serde(default)]
    pub frame_seq: Option<u32>,
    #[serde(default)]
    pub mode: Option<Mode>,
    #[serde(default)]
    pub target: Option<Target>,
    #[serde(default)]
    pub element: Option<ElementRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activate: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Commands {
    pub cmds: Vec<WireCommand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_seq: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ConfirmRequest {
    pub confirm_id: String,
    #[serde(default)]
    pub cmd_id: Option<String>,
    pub summary: String,
    pub countdown_s: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Say {
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ErrorEvent {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_fallback: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct AxQuery {
    pub query_id: String,
    #[serde(default)]
    pub app: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum TaskId {
    Int(i64),
    Str(String),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct TaskUpdated {
    pub task_id: TaskId,
    pub state: String,
    pub title: String,
}

/// Decoded brain-to-client event.
#[derive(Debug, Clone, PartialEq)]
pub enum BrainEvent {
    SessionCreated(SessionCreated),
    Label(LabelUpdated),
    Commands(Commands),
    ConfirmRequest(ConfirmRequest),
    Say(Say),
    Error(ErrorEvent),
    AxQuery(AxQuery),
    TaskUpdated(TaskUpdated),
    Other(String),
}

// ---------------------------------------------------------------------------
// Binary media framing (`>BdI`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MediaKind {
    /// Client -> brain JPEG screen frame.
    ScreenFrame = 1,
    /// Client -> brain PCM16 24 kHz mono audio.
    AudioIn = 2,
    /// Brain -> client PCM16 24 kHz mono agent voice.
    VoiceOut = 3,
}

impl MediaKind {
    pub fn from_byte(b: u8) -> Option<MediaKind> {
        match b {
            1 => Some(MediaKind::ScreenFrame),
            2 => Some(MediaKind::AudioIn),
            3 => Some(MediaKind::VoiceOut),
            _ => None,
        }
    }
}

/// Encode a binary media frame with big-endian `[kind: u8][ts: f64][seq: u32][payload]`.
pub fn encode_media(kind: MediaKind, ts: f64, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MEDIA_HEADER_BYTES + payload.len());
    out.push(kind as u8);
    out.extend_from_slice(&ts.to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decode a binary media frame into `(kind, ts, seq, payload)`.
pub fn decode_media(frame: &[u8]) -> Result<(MediaKind, f64, u32, &[u8]), String> {
    if frame.len() < MEDIA_HEADER_BYTES {
        return Err("short media frame".into());
    }
    let kind = MediaKind::from_byte(frame[0]).ok_or("unknown media kind")?;
    let ts = f64::from_be_bytes(frame[1..9].try_into().unwrap());
    let seq = u32::from_be_bytes(frame[9..13].try_into().unwrap());
    if !ts.is_finite() || ts < 0.0 {
        return Err("invalid media timestamp".into());
    }
    Ok((kind, ts, seq, &frame[MEDIA_HEADER_BYTES..]))
}

// ---------------------------------------------------------------------------
// Owner proof (pure-Rust SHA-256 & HMAC-SHA256)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerRole {
    App,
    Brain,
}

impl OwnerRole {
    fn label(self) -> &'static [u8] {
        match self {
            OwnerRole::App => b"freefall owner app\n",
            OwnerRole::Brain => b"freefall owner brain\n",
        }
    }
}

/// HMAC-SHA256(token, role_label + nonce) as lowercase hex.
pub fn owner_proof(token: &str, role: OwnerRole, nonce: &str) -> String {
    let label = role.label();
    let mut message = Vec::with_capacity(label.len() + nonce.len());
    message.extend_from_slice(label);
    message.extend_from_slice(nonce.as_bytes());
    hex_encode(&hmac_sha256(token.as_bytes(), &message))
}

/// Constant-time proof comparison.
pub fn proof_matches(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// SHA-256 digest encoded as lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    hex_encode(&sha256(data))
}

/// Generate a fresh 32-byte (64-hex-char) nonce using OS-seeded `RandomState`
/// entropy mixed with monotonic clock and atomic counter through SHA-256.
pub fn random_nonce_hex() -> Result<String, String> {
    use std::collections::hash_map::RandomState;
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut seed = Vec::with_capacity(64);
    for i in 0u64..4 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(i);
        seed.extend_from_slice(&h.finish().to_le_bytes());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&std::process::id().to_le_bytes());
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    seed.extend_from_slice(&seq.to_le_bytes());
    Ok(hex_encode(&sha256(&seed)))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&sha256(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + message.len());
    for b in block {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(message);
    let mut outer = [0u8; 96];
    for (dst, b) in outer[..64].iter_mut().zip(block) {
        *dst = b ^ 0x5c;
    }
    outer[64..].copy_from_slice(&sha256(&inner));
    sha256(&outer)
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let pad_zeros = (64 - (data.len() + 9) % 64) % 64;
    let mut padded = Vec::with_capacity(data.len() + 1 + pad_zeros + 8);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(padded.len() + pad_zeros, 0);
    padded.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for chunk in padded.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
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
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Typed-text log redaction
// ---------------------------------------------------------------------------

const QUOTES: [(char, char); 5] = [('"', '"'), ('\'', '\''), ('“', '”'), ('‘', '’'), ('`', '`')];

/// Replaces typed values in `type "..."`, `type #N "..."`, and `write "..."`
/// with `[typed N chars]` so secrets never leak into local session logs.
pub fn without_typed_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for line in s.split_inclusive('\n') {
        scrub_typed_line(line, &mut out);
    }
    out
}

fn contains_ascii_ci(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn scrub_typed_line(s: &str, out: &mut String) {
    if !contains_ascii_ci(s, b"type") && !contains_ascii_ci(s, b"write") {
        out.push_str(s);
        return;
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if let Some((verb_end, open)) = type_start(&chars, i) {
            let body_end = chars.len() - usize::from(chars.last() == Some(&'\n'));
            let quoted = QUOTES
                .iter()
                .any(|q| q.0 == chars[open] || q.1 == chars[open]);
            let start = if quoted { open + 1 } else { open };
            let close = QUOTES
                .iter()
                .find(|q| q.0 == chars[open])
                .map_or(chars[open], |q| q.1);
            let end = quoted
                .then(|| (start..body_end).rev().find(|&j| chars[j] == close))
                .flatten();
            let (value_end, tail) = match end {
                Some(e) => (e, e + 1),
                None => (body_end, body_end),
            };
            let n = value_end - start;
            out.extend(&chars[i..verb_end]);
            use std::fmt::Write as _;
            let _ = write!(out, " [typed {n} char{}]", if n == 1 { "" } else { "s" });
            out.extend(&chars[tail..]);
            return;
        }
        out.push(chars[i]);
        i += 1;
    }
}

fn type_start(c: &[char], i: usize) -> Option<(usize, usize)> {
    if i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_') {
        return None;
    }
    let word = ["type", "write"].into_iter().find(|w| {
        let n = w.len();
        i + n <= c.len()
            && c[i..i + n]
                .iter()
                .zip(w.bytes())
                .all(|(&ch, b)| ch.is_ascii() && (ch as u8).eq_ignore_ascii_case(&b))
    })?;
    let mut j = i + word.len();
    if j < c.len() && (c[j].is_alphanumeric() || c[j] == '_') {
        return None;
    }
    let mut verb_end = j;
    let mut k = j;
    while k < c.len() && c[k].is_whitespace() {
        k += 1;
    }
    if k < c.len() && c[k] == '#' {
        let mut d = k + 1;
        while d < c.len() && c[d].is_whitespace() {
            d += 1;
        }
        let start = d;
        while d < c.len() && c[d].is_ascii_digit() {
            d += 1;
        }
        if d > start {
            verb_end = d;
            j = d;
        }
    }
    let mut k = j;
    let mut sep = false;
    while k < c.len() && c[k].is_whitespace() && c[k] != '\n' {
        k += 1;
        sep = true;
    }
    if k < c.len() && c[k] == ':' {
        k += 1;
        sep = true;
        while k < c.len() && c[k].is_whitespace() && c[k] != '\n' {
            k += 1;
        }
    }
    if !sep || k >= c.len() || c[k] == '\n' {
        return None;
    }
    if QUOTES.iter().any(|q| q.0 == c[k] || q.1 == c[k]) {
        return Some((verb_end, k));
    }
    let lowercase = c[i..i + word.len()]
        .iter()
        .zip(word.bytes())
        .all(|(&ch, b)| ch == b as char);
    (lowercase && c[k] != '[' && at_command(c, i)).then_some((verb_end, k))
}

fn at_command(c: &[char], i: usize) -> bool {
    let mut j = i;
    while j > 0 && matches!(c[j - 1], ' ' | '\t' | '-' | '*' | '>' | '`') {
        j -= 1;
    }
    j == 0 || c[j - 1] == '\n' || (i >= 2 && c[i - 2] == ':' && c[i - 1] == ' ')
}

// ---------------------------------------------------------------------------
// Privacy & target binding
// ---------------------------------------------------------------------------

/// One OS app instance pinned by PID plus process creation/start timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetBinding {
    pub pid: u32,
    pub start_time: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureScope {
    FullScreen {
        display: u32,
    },
    Private {
        display: u32,
        binding: TargetBinding,
        name: String,
    },
}

impl CaptureScope {
    pub fn binding(&self) -> Option<TargetBinding> {
        match self {
            CaptureScope::Private { binding, .. } => Some(*binding),
            CaptureScope::FullScreen { .. } => None,
        }
    }

    pub fn display(&self) -> u32 {
        match self {
            CaptureScope::FullScreen { display } | CaptureScope::Private { display, .. } => {
                *display
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowInfo {
    pub owner: TargetBinding,
    pub rect: [f64; 4],
    pub on_screen: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapturePlan {
    pub region: [f64; 4],
    pub keep: Option<Vec<[f64; 4]>>,
    pub windows: Option<u32>,
    pub hide: Vec<[f64; 4]>,
    pub target_pid: Option<u32>,
    pub hide_password_managers: bool,
}

impl CapturePlan {
    /// Returns `plan.hide` plus any password manager rects observed after the grab.
    pub fn hidden_after_grab(&self, now: impl FnOnce() -> Vec<[f64; 4]>) -> Vec<[f64; 4]> {
        let mut hide = self.hide.clone();
        if self.hide_password_managers {
            hide.extend(hidden_rects(&now(), self.region));
        }
        hide
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureRefusal {
    /// Private mode and the bound target has no visible window on the display.
    NoTargetWindow,
}

fn rect_intersect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// Returns the intersections of `hide` rects with `display`.
pub fn hidden_rects(hide: &[[f64; 4]], display: [f64; 4]) -> Vec<[f64; 4]> {
    hide.iter()
        .filter_map(|r| rect_intersect(*r, display))
        .collect()
}

/// Plans what one capture cycle is permitted to show under `scope`.
pub fn plan_capture(
    scope: &CaptureScope,
    display_bounds: [f64; 4],
    windows: &[WindowInfo],
) -> Result<CapturePlan, CaptureRefusal> {
    let binding = match scope {
        CaptureScope::FullScreen { .. } => {
            return Ok(CapturePlan {
                region: display_bounds,
                keep: None,
                windows: None,
                hide: Vec::new(),
                target_pid: None,
                hide_password_managers: false,
            });
        }
        CaptureScope::Private { binding, .. } => *binding,
    };
    let mine: Vec<[f64; 4]> = windows
        .iter()
        .filter(|w| w.owner == binding && w.on_screen && w.rect[2] > 0.0 && w.rect[3] > 0.0)
        .filter_map(|w| rect_intersect(w.rect, display_bounds))
        .collect();
    if mine.is_empty() {
        return Err(CaptureRefusal::NoTargetWindow);
    }
    let (mut x1, mut y1, mut x2, mut y2) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for r in &mine {
        x1 = x1.min(r[0]);
        y1 = y1.min(r[1]);
        x2 = x2.max(r[0] + r[2]);
        y2 = y2.max(r[1] + r[3]);
    }
    let p = CROP_PADDING_PT;
    let region = rect_intersect(
        [x1 - p, y1 - p, x2 - x1 + 2.0 * p, y2 - y1 + 2.0 * p],
        display_bounds,
    )
    .ok_or(CaptureRefusal::NoTargetWindow)?;
    Ok(CapturePlan {
        region,
        windows: Some(mine.len() as u32),
        keep: Some(mine),
        hide: Vec::new(),
        target_pid: Some(binding.pid),
        hide_password_managers: false,
    })
}

/// Checks whether a PID still refers to the original bound process instance.
pub trait ProcessProbe {
    fn start_time(&self, pid: u32) -> Option<u64>;
}

/// Fail-closed Private-mode frame guard: latches permanently on the first
/// cross-process frame or PID exit/reuse.
#[derive(Debug, Clone)]
pub struct FrameGuard {
    binding: Option<TargetBinding>,
    tripped: Option<String>,
}

impl FrameGuard {
    pub fn new(scope: &CaptureScope) -> Self {
        FrameGuard {
            binding: scope.binding(),
            tripped: None,
        }
    }

    pub fn tripped(&self) -> Option<&str> {
        self.tripped.as_deref()
    }

    pub fn allow(&mut self, owner: Option<TargetBinding>, probe: &dyn ProcessProbe) -> bool {
        if self.tripped.is_some() {
            return false;
        }
        let Some(binding) = self.binding else {
            return true;
        };
        let why = if owner != Some(binding) {
            Some("frame not from the bound target")
        } else if probe.start_time(binding.pid) != Some(binding.start_time) {
            Some("target exited or its pid was reused")
        } else {
            None
        };
        if let Some(why) = why {
            self.tripped = Some(why.to_string());
            return false;
        }
        true
    }
}

/// One normalized accessibility tree node in frame-pixel coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AxNode {
    pub role: String,
    pub title: Option<String>,
    pub label: Option<String>,
    pub placeholder: Option<String>,
    pub id: Option<String>,
    pub value: Option<String>,
    pub enabled: bool,
    pub secure: bool,
    pub focused: bool,
    pub owner: Option<TargetBinding>,
    pub rect: [i64; 4],
    pub dialog: bool,
    pub offscreen: bool,
    pub first_read: bool,
    pub children: Vec<AxNode>,
}

fn normalize_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

pub fn dialog_text(d: &AxNode, binding: TargetBinding) -> String {
    let own = d
        .title
        .as_deref()
        .filter(|t| !t.trim().is_empty())
        .or(d.label.as_deref());
    let mut parts: Vec<&str> = own.into_iter().collect();
    let mut stack: Vec<&AxNode> = d.children.iter().rev().collect();
    let mut seen = 0;
    while let Some(n) = stack.pop() {
        if seen >= DIALOG_NODES {
            break;
        }
        seen += 1;
        if n.secure || n.owner != Some(binding) {
            continue;
        }
        if n.role == "text"
            && let Some(t) = n.title.as_deref().or(n.value.as_deref())
        {
            parts.push(t);
        }
        stack.extend(n.children.iter().rev());
    }
    let mut out: Vec<String> = Vec::new();
    for p in parts {
        let p = normalize_whitespace(p);
        if !p.is_empty() && !out.contains(&p) {
            out.push(p);
        }
    }
    let mut joined = String::with_capacity(DIALOG_LIMIT);
    let mut chars_left = DIALOG_LIMIT;
    for (idx, part) in out.iter().enumerate() {
        if chars_left == 0 {
            break;
        }
        if idx > 0 {
            joined.push(' ');
            chars_left -= 1;
            if chars_left == 0 {
                break;
            }
        }
        for ch in part.chars().take(chars_left) {
            joined.push(ch);
            chars_left -= 1;
        }
    }
    joined
}

type FoundNodes<'a> = Vec<(u8, &'a AxNode, Option<String>)>;

fn collect_rows<'a>(
    roots: &'a [AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
    listed: &dyn Fn(&AxNode) -> bool,
) -> FoundNodes<'a> {
    let mut found: FoundNodes = Vec::new();
    fn walk<'a>(
        n: &'a AxNode,
        binding: TargetBinding,
        frame: [u32; 2],
        listed: &dyn Fn(&AxNode) -> bool,
        dialog: Option<&str>,
        out: &mut FoundNodes<'a>,
    ) {
        if n.owner != Some(binding) {
            return;
        }
        let [x, y, w, h] = n.rect;
        let (cx, cy) = (x + w / 2, y + h / 2);
        let inside = w > 0
            && h > 0
            && cx >= 0
            && cy >= 0
            && cx < frame[0] as i64
            && cy < frame[1] as i64
            && listed(n);
        if n.secure {
            if inside && w > 1 && h > 1 {
                out.push((if n.enabled { 0 } else { 1 }, n, None));
            }
            return;
        }
        let group = match n.role.as_str() {
            "button" | "field" | "link" | "tab" | "menuitem" | "cell" | "row" | "checkbox"
            | "radio" | "combobox" | "slider" | "document" | "terminal" => {
                Some(if n.enabled { 0 } else { 1 })
            }
            "text" | "image" => Some(2),
            _ => None,
        };
        if let (Some(g), true) = (group, inside) {
            out.push((g, n, dialog.map(str::to_string)));
        }
        let own = n
            .dialog
            .then(|| dialog_text(n, binding))
            .filter(|t| !t.is_empty());
        let inner = own.as_deref().or(dialog);
        for c in &n.children {
            walk(c, binding, frame, listed, inner, out);
        }
    }
    for r in roots {
        walk(r, binding, frame, listed, None, &mut found);
    }
    found.sort_by_key(|(g, n, _)| (*g, n.rect[1], n.rect[0]));
    found
}

fn number_rows(found: FoundNodes<'_>) -> Vec<AxElement> {
    found
        .into_iter()
        .take(MAX_ELEMENTS)
        .enumerate()
        .map(|(i, (_, n, dialog))| {
            if n.secure {
                AxElement {
                    n: Some(i as u32 + 1),
                    role: SECURE_ROLE.to_string(),
                    x: n.rect[0],
                    y: n.rect[1],
                    w: n.rect[2],
                    h: n.rect[3],
                    ..Default::default()
                }
            } else {
                AxElement {
                    n: Some(i as u32 + 1),
                    role: n.role.clone(),
                    title: n.title.clone(),
                    label: n.label.clone(),
                    placeholder: n.placeholder.clone(),
                    id: n.id.clone(),
                    value: n.value.clone(),
                    enabled: (!n.enabled).then_some(false),
                    dialog,
                    x: n.rect[0],
                    y: n.rect[1],
                    w: n.rect[2],
                    h: n.rect[3],
                }
            }
        })
        .collect()
}

/// Builds the numbered element table for the bound target, capped at [`MAX_ELEMENTS`].
pub fn element_table(
    roots: &[AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
) -> (Vec<AxElement>, bool) {
    let found = collect_rows(roots, binding, frame, &|n| !n.offscreen);
    let truncated = found.len() > MAX_ELEMENTS;
    (number_rows(found), truncated)
}

/// Builds unnumbered out-of-view rows carried for the brain's safety gate only.
pub fn gate_table(
    roots: &[AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
    table: &[AxElement],
) -> Vec<AxElement> {
    let before = number_rows(collect_rows(roots, binding, frame, &|n| n.first_read));
    if before.is_empty() {
        return Vec::new();
    }
    #[derive(PartialEq, Eq, Hash)]
    struct GateKey<'a>(
        &'a str,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        i64,
        i64,
        i64,
        i64,
    );
    fn key(e: &AxElement) -> GateKey<'_> {
        GateKey(
            e.role.as_str(),
            e.title.as_deref(),
            e.label.as_deref(),
            e.placeholder.as_deref(),
            e.id.as_deref(),
            e.x,
            e.y,
            e.w,
            e.h,
        )
    }
    let existing: HashSet<GateKey<'_>> = table.iter().map(key).collect();
    before
        .into_iter()
        .filter(|e| !existing.contains(&key(e)))
        .map(|e| AxElement { n: None, ..e })
        .collect()
}

/// Returns true if a password field in `binding` has keyboard focus or encloses `clicked`.
pub fn types_into_secure_tree(
    roots: &[AxNode],
    binding: TargetBinding,
    clicked: Option<(i64, i64)>,
) -> bool {
    fn walk(n: &AxNode, binding: TargetBinding, clicked: Option<(i64, i64)>) -> bool {
        if n.owner != Some(binding) {
            return false;
        }
        if n.secure {
            let [x, y, w, h] = n.rect;
            return n.focused
                || clicked.is_some_and(|(cx, cy)| cx >= x && cy >= y && cx < x + w && cy < y + h);
        }
        n.children.iter().any(|c| walk(c, binding, clicked))
    }
    roots.iter().any(|r| walk(r, binding, clicked))
}

/// Returns `(role, name)` of the innermost focused element in `binding`, masking
/// password fields to `(SECURE_ROLE, "")`.
pub fn focused_element(roots: &[AxNode], binding: TargetBinding) -> Option<(String, String)> {
    fn own_name(n: &AxNode) -> Option<String> {
        [
            n.title.as_deref(),
            n.label.as_deref(),
            n.placeholder.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(normalize_whitespace)
        .find(|s| !s.is_empty())
    }
    fn any_focused(n: &AxNode) -> bool {
        n.focused || n.children.iter().any(any_focused)
    }
    fn walk(n: &AxNode, binding: TargetBinding) -> Option<(String, Option<String>)> {
        if n.owner != Some(binding) {
            return None;
        }
        if n.secure {
            return any_focused(n).then(|| (SECURE_ROLE.to_string(), Some(String::new())));
        }
        if let Some((role, name)) = n.children.iter().find_map(|c| walk(c, binding)) {
            let name = name.or_else(|| own_name(n));
            return Some((role, name));
        }
        n.focused.then(|| (n.role.clone(), own_name(n)))
    }
    roots
        .iter()
        .find_map(|r| walk(r, binding))
        .map(|(role, name)| {
            let name = name
                .unwrap_or_default()
                .chars()
                .take(FOCUS_NAME_LIMIT)
                .collect();
            (role, name)
        })
}

/// Returns the target app name only when `frontmost` matches the bound Private target.
pub fn frontmost_for_wire(
    frontmost: Option<TargetBinding>,
    scope: &CaptureScope,
) -> Option<String> {
    match scope {
        CaptureScope::Private { binding, name, .. } if frontmost == Some(*binding) => {
            Some(name.clone())
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Command line grammar & event planner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Line {
    Move {
        x: i64,
        y: i64,
    },
    Click {
        x: i64,
        y: i64,
        button: Button,
        count: u32,
    },
    Double {
        x: i64,
        y: i64,
    },
    Drag {
        x1: i64,
        y1: i64,
        x2: i64,
        y2: i64,
    },
    Scroll {
        x: i64,
        y: i64,
        dx: i64,
        dy: i64,
    },
    Type {
        text: String,
    },
    Press {
        keys: Vec<String>,
    },
    Hold {
        key: String,
    },
    Release {
        key: String,
    },
    Wait {
        ms: u64,
    },
    PressElement {
        n: u32,
    },
    TypeElement {
        n: u32,
        text: String,
    },
    FocusElement {
        n: u32,
    },
    Open {
        target: String,
    },
    NoInput {
        verb: String,
    },
}

impl Line {
    pub fn is_element(&self) -> bool {
        matches!(
            self,
            Line::PressElement { .. } | Line::TypeElement { .. } | Line::FocusElement { .. }
        )
    }

    pub fn posts_input(&self) -> bool {
        !matches!(self, Line::NoInput { .. } | Line::Wait { .. })
    }
}

const KEY_ALIASES: &[(&str, &str)] = &[
    ("command", "cmd"),
    ("meta", "cmd"),
    ("super", "cmd"),
    ("win", "cmd"),
    ("⌘", "cmd"),
    ("rightwin", "rightcmd"),
    ("rightalt", "rightoption"),
    ("rightctrl", "rightcontrol"),
    ("alt", "option"),
    ("opt", "option"),
    ("⌥", "option"),
    ("ctrl", "control"),
    ("ctl", "control"),
    ("⌃", "control"),
    ("⇧", "shift"),
    ("enter", "return"),
    ("ret", "return"),
    ("↩", "return"),
    ("esc", "escape"),
    ("bksp", "backspace"),
    ("del", "forwarddelete"),
    ("pgup", "pageup"),
    ("pgdn", "pagedown"),
    ("page_up", "pageup"),
    ("page_down", "pagedown"),
    ("arrowleft", "left"),
    ("arrowright", "right"),
    ("arrowup", "up"),
    ("arrowdown", "down"),
    ("spacebar", "space"),
    ("minus", "-"),
    ("equal", "="),
    ("equals", "="),
    ("comma", ","),
    ("period", "."),
    ("slash", "/"),
    ("backslash", "\\"),
    ("semicolon", ";"),
    ("quote", "'"),
    ("backtick", "`"),
    ("grave", "`"),
    ("plus", "+"),
];

fn line_tokens(rest: &str) -> impl Iterator<Item = &str> {
    rest.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
}

fn parse_int(tok: Option<&str>) -> Result<i64, String> {
    let t = tok.ok_or("missing number")?;
    let unsigned = t.strip_prefix('-').unwrap_or(t);
    let (whole, part) = unsigned.split_once('.').unwrap_or((unsigned, "0"));
    if [whole, part]
        .iter()
        .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err("not a number".into());
    }
    let v = t.parse::<f64>().map_err(|_| "not a number")?;
    if !(i32::MIN as f64..=i32::MAX as f64).contains(&v) {
        return Err("number out of range".into());
    }
    Ok(v.round_ties_even() as i64)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn parse_element_id(rest: &str) -> Result<(u32, &str), String> {
    let digits = rest.strip_prefix('#').ok_or("missing #N")?;
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    let (n, tail) = digits.split_at(end);
    match n.parse::<u32>() {
        Ok(n) if (1..=100_000).contains(&n) && !tail.starts_with(is_word_char) => {
            Ok((n, tail.trim()))
        }
        _ => Err("bad element id".into()),
    }
}

fn is_quoted_text(s: &str) -> bool {
    s.len() >= 2 && s.starts_with(['"', '\'']) && s.chars().next() == s.chars().last()
}

fn unquote_text(s: &str) -> Result<String, String> {
    let s = s.trim();
    let Some(quote) = s.chars().next().filter(|c| matches!(c, '"' | '\'')) else {
        return Ok(s.into());
    };
    let mut escaped = false;
    let closed = s[1..].chars().any(|c| {
        let end = !escaped && c == quote;
        escaped = !escaped && c == '\\';
        end
    });
    if !closed {
        return Err("unterminated string".into());
    }
    if !is_quoted_text(s) {
        return Ok(s.into());
    }
    let mut out = String::with_capacity(s.len() - 2);
    let mut chars = s[1..s.len() - 1].chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(c @ ('"' | '\'' | '\\')) => out.push(c),
            Some(c) => out.extend(['\\', c]),
            None => out.push('\\'),
        }
    }
    Ok(out)
}

fn validate_typed(text: String) -> Result<String, String> {
    match text.chars().count() {
        0 => Err("type needs text".into()),
        n if n > MAX_TYPE_CHARS => Err("text too long".into()),
        _ => Ok(text),
    }
}

fn canonical_key_name(key: &str) -> String {
    match KEY_ALIASES
        .iter()
        .find(|(alias, _)| alias.eq_ignore_ascii_case(key))
    {
        Some((_, name)) => (*name).into(),
        None => key.to_lowercase(),
    }
}

fn parse_combo(rest: &str) -> Result<Vec<String>, String> {
    if !rest.contains('+') {
        return Ok(vec![canonical_key_name(
            line_tokens(rest).next().ok_or("missing key")?,
        )]);
    }
    let text = rest.split_whitespace().collect::<String>();
    let mut keys: Vec<String> = text.split('+').map(canonical_key_name).collect();
    if text.ends_with("++") {
        keys.truncate(keys.len() - 2);
        keys.push("+".into());
    }
    if keys.iter().any(String::is_empty) {
        return Err("empty key in combo".into());
    }
    Ok(keys)
}

fn canonical_verb(verb: &str) -> &str {
    match verb {
        "doubleclick" | "double_click" | "dblclick" => "double",
        "rightclick" | "right_click" => "click",
        "mouse_move" | "hover" => "move",
        "key" | "hotkey" | "keypress" => "press",
        "sleep" => "wait",
        "finish" => "done",
        "write" => "type",
        v => v,
    }
}

fn parse_element_line(verb: &str, right: bool, rest: &str) -> Result<Line, String> {
    let (n, tail) = parse_element_id(rest)?;
    if verb == "type" {
        if !is_quoted_text(tail) {
            return Err("type #N needs quoted text".into());
        }
        return Ok(Line::TypeElement {
            n,
            text: validate_typed(unquote_text(tail)?)?,
        });
    }
    if right || !tail.is_empty() {
        return Err(format!("{verb} #N takes no options"));
    }
    Ok(if verb == "focus" {
        Line::FocusElement { n }
    } else {
        Line::PressElement { n }
    })
}

/// Parses one brain command line into a [`Line`].
pub fn parse_line(line: &str) -> Result<Line, String> {
    let line = line.trim();
    let end = line
        .find(|c: char| !(c.is_ascii_alphabetic() || c == '_'))
        .unwrap_or(line.len());
    let (word, rest) = line.split_at(end);
    if rest.starts_with(is_word_char) {
        return Err(format!(
            "unknown verb {}",
            line.split_whitespace().next().unwrap_or_default()
        ));
    }
    let word = word.to_ascii_lowercase();
    let right = matches!(word.as_str(), "rightclick" | "right_click");
    let verb = canonical_verb(&word);
    let rest = rest.trim();
    if verb == "focus" || (matches!(verb, "press" | "click" | "type") && rest.starts_with('#')) {
        return parse_element_line(verb, right, rest);
    }
    let quoted = rest.strip_prefix(':').unwrap_or(rest);
    let mut toks = line_tokens(rest);
    Ok(match verb {
        "move" => Line::Move {
            x: parse_int(toks.next())?,
            y: parse_int(toks.next())?,
        },
        "click" => {
            let (x, y) = (parse_int(toks.next())?, parse_int(toks.next())?);
            let mut button = if right { Button::Right } else { Button::Left };
            let mut count = 1;
            for t in toks {
                if t.eq_ignore_ascii_case("left") {
                    button = Button::Left;
                } else if t.eq_ignore_ascii_case("right") {
                    button = Button::Right;
                } else if t.eq_ignore_ascii_case("middle") {
                    button = Button::Middle;
                } else if t.eq_ignore_ascii_case("x1") {
                    count = 1;
                } else if t.eq_ignore_ascii_case("x2") {
                    count = 2;
                } else if t.eq_ignore_ascii_case("x3") {
                    count = 3;
                } else {
                    return Err(format!("unknown click option {t}"));
                }
            }
            Line::Click {
                x,
                y,
                button,
                count,
            }
        }
        "double" => Line::Double {
            x: parse_int(toks.next())?,
            y: parse_int(toks.next())?,
        },
        "drag" => Line::Drag {
            x1: parse_int(toks.next())?,
            y1: parse_int(toks.next())?,
            x2: parse_int(toks.next())?,
            y2: parse_int(toks.next())?,
        },
        "scroll" => Line::Scroll {
            x: parse_int(toks.next())?,
            y: parse_int(toks.next())?,
            dx: parse_int(toks.next())?,
            dy: parse_int(toks.next())?,
        },
        "type" => Line::Type {
            text: validate_typed(unquote_text(quoted)?)?,
        },
        "press" => Line::Press {
            keys: parse_combo(rest)?,
        },
        "hold" | "release" => {
            let tok = toks.next().ok_or("missing key")?;
            let key = if tok.eq_ignore_ascii_case("mouse") {
                match toks.next() {
                    None => "mouse_left".into(),
                    Some(b) if b.eq_ignore_ascii_case("left") => "mouse_left".into(),
                    Some(b) if b.eq_ignore_ascii_case("right") => "mouse_right".into(),
                    Some(b) if b.eq_ignore_ascii_case("middle") => "mouse_middle".into(),
                    Some(b) => {
                        return Err(format!("unknown mouse button {:?}", b.to_ascii_lowercase()));
                    }
                }
            } else {
                canonical_key_name(tok)
            };
            if verb == "hold" {
                Line::Hold { key }
            } else {
                Line::Release { key }
            }
        }
        "wait" => match parse_int(toks.next())? {
            ms if (0..=MAX_WAIT_MS as i64).contains(&ms) => Line::Wait { ms: ms as u64 },
            _ => return Err("wait out of range".into()),
        },
        "open" => {
            let target = unquote_text(quoted)?;
            if target.trim().is_empty()
                || target.chars().count() > MAX_OPEN_CHARS
                || target.chars().any(char::is_control)
            {
                return Err("open needs an app or folder name".into());
            }
            Line::Open { target }
        }
        "inspect" | "say" | "done" | "note" | "task" | "point" => {
            Line::NoInput { verb: verb.into() }
        }
        "" => return Err("empty line".into()),
        other => return Err(format!("unknown verb {other}")),
    })
}

/// Frame-pixel to global-point coordinate mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mapping {
    pub region: [f64; 4],
    pub frame: [u32; 2],
}

impl Mapping {
    pub fn to_global(&self, px: i64, py: i64) -> Result<(f64, f64), String> {
        let [w, h] = self.frame;
        if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
            return Err("bad_command: point outside the frame".into());
        }
        let sx = self.region[2] / w as f64;
        let sy = self.region[3] / h as f64;
        Ok((
            self.region[0] + (px as f64 + 0.5) * sx,
            self.region[1] + (py as f64 + 0.5) * sy,
        ))
    }
}

/// OS-neutral low-level input event planned from a [`Line`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlannedEvent {
    MouseMove { x: f64, y: f64 },
    MouseDown { button: Button },
    MouseUp { button: Button },
    Scroll { dx: i64, dy: i64 },
    KeyDown { key: String },
    KeyUp { key: String },
    Unicode { text: String },
    Sleep { ms: u64 },
}

impl fmt::Display for PlannedEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = |b: &Button| match b {
            Button::Left => "left",
            Button::Right => "right",
            Button::Middle => "middle",
        };
        match self {
            PlannedEvent::MouseMove { x, y } => write!(f, "mouse_move {x:.1} {y:.1}"),
            PlannedEvent::MouseDown { button } => write!(f, "mouse_down {}", b(button)),
            PlannedEvent::MouseUp { button } => write!(f, "mouse_up {}", b(button)),
            PlannedEvent::Scroll { dx, dy } => write!(f, "scroll {dx} {dy}"),
            PlannedEvent::KeyDown { key } => write!(f, "key_down {key}"),
            PlannedEvent::KeyUp { key } => write!(f, "key_up {key}"),
            PlannedEvent::Unicode { text } => {
                write!(f, "unicode {} chars", text.chars().count())
            }
            PlannedEvent::Sleep { ms } => write!(f, "sleep {ms}"),
        }
    }
}

/// Tracks keys and mouse buttons currently held by the agent so recovery can
/// cleanly unwind them without leaving stuck inputs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Held {
    keys: Vec<String>,
    buttons: Vec<Button>,
    pointer: Option<(f64, f64)>,
    pressed_at: Option<(f64, f64)>,
}

pub fn mouse_button(key: &str) -> Option<Button> {
    match key {
        "mouse_left" => Some(Button::Left),
        "mouse_right" => Some(Button::Right),
        "mouse_middle" => Some(Button::Middle),
        _ => None,
    }
}

fn button_name(b: Button) -> &'static str {
    match b {
        Button::Left => "mouse_left",
        Button::Right => "mouse_right",
        Button::Middle => "mouse_middle",
    }
}

impl Held {
    pub fn apply(&mut self, e: &PlannedEvent) {
        match e {
            PlannedEvent::KeyDown { key } if !self.keys.contains(key) => {
                self.keys.push(key.clone())
            }
            PlannedEvent::KeyUp { key } => self.keys.retain(|k| k != key),
            PlannedEvent::MouseMove { x, y } => self.pointer = Some((*x, *y)),
            PlannedEvent::MouseDown { button } if !self.buttons.contains(button) => {
                if self.buttons.is_empty() {
                    self.pressed_at = self.pointer;
                }
                self.buttons.push(*button);
            }
            PlannedEvent::MouseUp { button } => {
                self.buttons.retain(|b| b != button);
                if self.buttons.is_empty() {
                    self.pressed_at = None;
                }
            }
            _ => {}
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty() && self.buttons.is_empty()
    }

    pub fn names(&self) -> Vec<String> {
        self.keys
            .iter()
            .cloned()
            .chain(self.buttons.iter().map(|b| button_name(*b).to_string()))
            .collect()
    }

    /// Release buttons in place, then keys in reverse press order (`release all`).
    pub fn release_events(&self) -> Vec<PlannedEvent> {
        self.buttons
            .iter()
            .map(|b| PlannedEvent::MouseUp { button: *b })
            .chain(
                self.keys
                    .iter()
                    .rev()
                    .map(|k| PlannedEvent::KeyUp { key: k.clone() }),
            )
            .collect()
    }

    /// Safe stop release: moves pointer back to where the held button went down
    /// so releasing does not click/drop onto an unintended target.
    pub fn let_go_events(&self) -> Vec<PlannedEvent> {
        let back = match self.pressed_at {
            Some((x, y)) if !self.buttons.is_empty() => Some(PlannedEvent::MouseMove { x, y }),
            _ => None,
        };
        back.into_iter().chain(self.release_events()).collect()
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.buttons.clear();
        self.pressed_at = None;
    }
}

pub fn scroll_lines(pixels: i64) -> i64 {
    let lines = (pixels as f64 / SCROLL_PX_PER_LINE as f64).round_ties_even() as i64;
    if lines == 0 {
        return -pixels.signum();
    }
    -lines
}

pub fn needs_mapping(line: &Line) -> bool {
    matches!(
        line,
        Line::Move { .. }
            | Line::Click { .. }
            | Line::Double { .. }
            | Line::Drag { .. }
            | Line::Scroll { .. }
    )
}

pub fn plan_unmapped(line: &Line) -> Result<Vec<PlannedEvent>, String> {
    if needs_mapping(line) {
        return Err("no_frame_mapping".into());
    }
    const UNUSED: Mapping = Mapping {
        region: [0.0, 0.0, 1.0, 1.0],
        frame: [1, 1],
    };
    plan_events(line, &UNUSED)
}

pub fn plan_events(line: &Line, map: &Mapping) -> Result<Vec<PlannedEvent>, String> {
    use PlannedEvent::*;
    let at = |x, y| map.to_global(x, y).map(|(x, y)| MouseMove { x, y });
    let click = |button: Button, n: u32| {
        (0..n).flat_map(move |_| [MouseDown { button }, MouseUp { button }])
    };
    Ok(match line {
        Line::Move { x, y } => vec![at(*x, *y)?],
        Line::Click {
            x,
            y,
            button,
            count,
        } => std::iter::once(at(*x, *y)?)
            .chain(click(*button, *count))
            .collect(),
        Line::Double { x, y } => std::iter::once(at(*x, *y)?)
            .chain(click(Button::Left, 2))
            .collect(),
        Line::Drag { x1, y1, x2, y2 } => vec![
            at(*x1, *y1)?,
            MouseDown {
                button: Button::Left,
            },
            at(*x2, *y2)?,
            MouseUp {
                button: Button::Left,
            },
        ],
        Line::Scroll { x, y, dx, dy } => vec![
            at(*x, *y)?,
            Scroll {
                dx: scroll_lines(*dx),
                dy: scroll_lines(*dy),
            },
        ],
        Line::Type { text } => vec![Unicode { text: text.clone() }],
        Line::Press { keys } => keys
            .iter()
            .map(|k| KeyDown { key: k.clone() })
            .chain(keys.iter().rev().map(|k| KeyUp { key: k.clone() }))
            .collect(),
        Line::Hold { key } => vec![match mouse_button(key) {
            Some(button) => MouseDown { button },
            None => KeyDown { key: key.clone() },
        }],
        Line::Release { key } if key == "all" => vec![],
        Line::Release { key } => vec![match mouse_button(key) {
            Some(button) => MouseUp { button },
            None => KeyUp { key: key.clone() },
        }],
        Line::Wait { ms } => vec![Sleep { ms: *ms }],
        Line::PressElement { .. }
        | Line::TypeElement { .. }
        | Line::FocusElement { .. }
        | Line::Open { .. }
        | Line::NoInput { .. } => vec![],
    })
}

// ---------------------------------------------------------------------------
// Safety arbitration (kill switch, user takeover, mode gate)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct KillSwitch {
    window_s: f64,
    last_escape: Option<f64>,
    reason: Option<String>,
}

impl KillSwitch {
    pub fn new() -> Self {
        KillSwitch {
            window_s: 1.0,
            last_escape: None,
            reason: None,
        }
    }

    pub fn stopped(&self) -> bool {
        self.reason.is_some()
    }

    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    pub fn on_escape(&mut self, t: f64) -> bool {
        if let Some(last) = self.last_escape
            && t - last >= 0.0
            && t - last <= self.window_s
        {
            self.trigger("Esc pressed twice");
            self.last_escape = None;
            return true;
        }
        self.last_escape = Some(t);
        false
    }

    pub fn trigger(&mut self, why: &str) {
        if self.reason.is_none() {
            self.reason = Some(why.to_string());
        }
    }

    pub fn reset(&mut self) {
        self.reason = None;
        self.last_escape = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserEventKind {
    KeyDown { escape: bool },
    KeyUp,
    MouseDown,
    MouseUp,
    MouseMove,
    Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserEvent {
    pub kind: UserEventKind,
    pub tag: i64,
    pub t: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Ignore,
    /// User took over while agent was busy: NACK queue and release held input.
    Interrupt,
    /// Double-Esc: permanently stop the session and release held input.
    KillAll,
}

#[derive(Debug, Clone, Default)]
pub struct InputArbiter {
    pub kill: KillSwitch,
    moves: Vec<f64>,
}

impl InputArbiter {
    pub fn new() -> Self {
        InputArbiter {
            kill: KillSwitch::new(),
            moves: Vec::new(),
        }
    }

    pub fn observe(&mut self, e: UserEvent, agent_busy: bool) -> Decision {
        if e.tag == EVENT_TAG {
            return Decision::Ignore;
        }
        if let UserEventKind::KeyDown { escape: true } = e.kind {
            if self.kill.on_escape(e.t) {
                return Decision::KillAll;
            }
            return if agent_busy {
                Decision::Interrupt
            } else {
                Decision::Ignore
            };
        }
        if !agent_busy {
            return Decision::Ignore;
        }
        match e.kind {
            UserEventKind::KeyDown { .. } | UserEventKind::MouseDown | UserEventKind::Scroll => {
                Decision::Interrupt
            }
            UserEventKind::MouseMove => {
                self.moves.retain(|t| e.t - t <= 0.25);
                self.moves.push(e.t);
                if self.moves.len() >= 3 {
                    Decision::Interrupt
                } else {
                    Decision::Ignore
                }
            }
            UserEventKind::KeyUp | UserEventKind::MouseUp => Decision::Ignore,
        }
    }
}

/// Default headless policy for `confirm.request`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfirmPolicy {
    #[default]
    Deny,
    Approve,
}

/// Enforces session-mode invariants before any acting command runs.
pub fn check_mode(
    session_mode: Mode,
    cmd_mode: Option<Mode>,
    drive_consent: bool,
    bound: bool,
) -> Result<(), String> {
    if let Some(m) = cmd_mode
        && m != session_mode
    {
        return Err(format!(
            "bad_command: mode {} in a {} session",
            m.as_str(),
            session_mode.as_str()
        ));
    }
    match session_mode {
        Mode::DryRun => Ok(()),
        Mode::Guide => Err("bad_command: guide mode never acts".into()),
        Mode::Background if !bound => Err("no_target_app".into()),
        Mode::Background => Ok(()),
        Mode::Drive if !drive_consent => Err("bad_command: drive needs consent".into()),
        Mode::Drive => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// OS backend & transport seams
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub owner: Option<TargetBinding>,
}

pub trait Capture {
    fn refresh(&mut self) {}
    fn displays(&self) -> Vec<DisplayInfo>;
    fn display_bounds(&self, display: u32) -> Option<[f64; 4]>;
    fn windows(&self) -> Vec<WindowInfo>;
    fn password_manager_windows(&self) -> Vec<[f64; 4]> {
        Vec::new()
    }
    fn password_manager_windows_for(&self, _target_pid: Option<u32>) -> Vec<[f64; 4]> {
        self.password_manager_windows()
    }
    fn grab(&mut self, display: u32, plan: &CapturePlan) -> Result<Frame, String>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxAction {
    Press,
    Focus,
    Insert(String),
}

pub trait Accessibility {
    fn tree(
        &mut self,
        target: TargetBinding,
        region: [f64; 4],
        frame: [u32; 2],
    ) -> Result<Vec<AxNode>, String>;
    fn act(
        &mut self,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
    ) -> Result<&'static str, String>;
}

pub trait Input {
    fn name(&self) -> &'static str;
    fn post(
        &mut self,
        events: &[PlannedEvent],
        mode: Mode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String>;
    fn held(&self) -> Vec<String> {
        Vec::new()
    }
    fn release_all(&mut self) -> Result<Vec<String>, String> {
        Ok(Vec::new())
    }
    fn let_go(&mut self) -> Result<Vec<String>, String> {
        self.release_all()
    }
}

/// Boxed OS seams consumed by [`Client`].
pub struct Backends {
    pub capture: Box<dyn Capture>,
    pub ax: Box<dyn Accessibility>,
    pub input: Box<dyn Input>,
    pub probe: Box<dyn ProcessProbe>,
}

/// One incoming frame from the brain transport.
#[derive(Debug, Clone, PartialEq)]
pub enum Incoming {
    Event(BrainEvent),
    Binary(Vec<u8>),
    Closed,
}

/// Transport seam between [`Client`] and the brain.
pub trait Transport {
    fn send_event(&mut self, envelope: ClientEnvelope) -> Result<(), String>;
    fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String>;
    /// Returns `Ok(None)` when nothing arrived within `timeout`.
    fn recv(&mut self, timeout: Duration) -> Result<Option<Incoming>, String>;
    /// Optional peer close reason reported when `Incoming::Closed` arrives.
    fn close_reason(&self) -> Option<String> {
        None
    }
}

/// Overflow-safe deadline `timeout` from now (clamps to ~1 year instead of panicking).
pub fn deadline_after(timeout: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(timeout)
        .or_else(|| now.checked_add(Duration::from_secs(365 * 24 * 3600)))
        .unwrap_or(now)
}

/// Message sent by the client over an in-memory test transport.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum OutgoingMessage {
    Event(ClientEnvelope),
    Binary(Vec<u8>),
}

/// Client end of an in-memory bidirectional transport pair.
pub struct MemTransport {
    tx: mpsc::Sender<OutgoingMessage>,
    rx: mpsc::Receiver<Incoming>,
    close_reason: Option<String>,
}

/// Brain end of an in-memory bidirectional transport pair.
pub struct MemBrainPeer {
    tx: mpsc::Sender<Incoming>,
    rx: mpsc::Receiver<OutgoingMessage>,
}

/// Creates a connected `(client_transport, brain_peer)` pair in memory.
pub fn mem_pair() -> (MemTransport, MemBrainPeer) {
    let (c_tx, b_rx) = mpsc::channel();
    let (b_tx, c_rx) = mpsc::channel();
    (
        MemTransport {
            tx: c_tx,
            rx: c_rx,
            close_reason: None,
        },
        MemBrainPeer { tx: b_tx, rx: b_rx },
    )
}

impl MemTransport {
    /// Sets a synthetic peer close reason returned by [`Transport::close_reason`].
    pub fn set_close_reason(&mut self, reason: Option<String>) {
        self.close_reason = reason;
    }
}

impl Transport for MemTransport {
    fn send_event(&mut self, envelope: ClientEnvelope) -> Result<(), String> {
        self.tx
            .send(OutgoingMessage::Event(envelope))
            .map_err(|_| "peer gone".into())
    }

    fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        self.tx
            .send(OutgoingMessage::Binary(bytes))
            .map_err(|_| "peer gone".into())
    }

    fn recv(&mut self, timeout: Duration) -> Result<Option<Incoming>, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(m) => Ok(Some(m)),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(Some(Incoming::Closed)),
        }
    }

    fn close_reason(&self) -> Option<String> {
        self.close_reason.clone()
    }
}

impl MemBrainPeer {
    pub fn send_event(&mut self, event: BrainEvent) -> Result<(), String> {
        self.tx
            .send(Incoming::Event(event))
            .map_err(|_| "client gone".into())
    }

    pub fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        self.tx
            .send(Incoming::Binary(bytes))
            .map_err(|_| "client gone".into())
    }

    pub fn send_closed(&mut self) -> Result<(), String> {
        self.tx
            .send(Incoming::Closed)
            .map_err(|_| "client gone".into())
    }

    pub fn recv(&mut self, timeout: Duration) -> Result<Option<OutgoingMessage>, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(m) => Ok(Some(m)),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err("client disconnected".into()),
        }
    }
}

// ---------------------------------------------------------------------------
// Client configuration & session state machine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// `client` in `session.create`, e.g. `"skystrike-windows/0.4"`.
    pub client_name: String,
    pub mode: Mode,
    pub scope: CaptureScope,
    pub drive_consent: bool,
    pub confirm: ConfirmPolicy,
    /// `platform` in `session.create` (`macos`, `windows`, `linux`).
    pub platform: Option<String>,
    /// Launcher-provisioned owner token. When set, [`Client::start`] performs an
    /// HMAC-SHA256 challenge/response and refuses to act until the brain proves it.
    pub owner_token: Option<String>,
    /// Black out password manager windows in every frame (default `true`).
    pub hide_password_managers: bool,
}

impl ClientConfig {
    pub fn new(client_name: &str) -> Self {
        ClientConfig {
            client_name: client_name.to_string(),
            mode: Mode::DryRun,
            scope: CaptureScope::FullScreen { display: 1 },
            drive_consent: false,
            confirm: ConfirmPolicy::Deny,
            platform: platform_of(client_name).map(str::to_string),
            owner_token: None,
            hide_password_managers: true,
        }
    }
}

/// Drains user OS input events since the previous poll.
pub type UserMonitor = Box<dyn FnMut() -> Vec<UserEvent>>;

/// Optional deterministic or custom nonce generator for owner-proof handshakes.
pub type NonceGenerator = Box<dyn FnMut() -> Result<String, String>>;

fn closed(reason: Option<String>) -> String {
    match reason {
        Some(r) => format!("brain closed the session: {r}"),
        None => "brain closed the session".into(),
    }
}

fn another_freefall(error: String) -> String {
    if error.contains(OWNER_ONLY_REASON) {
        ANOTHER_FREEFALL.into()
    } else {
        error
    }
}

fn submit_key(key: &str) -> Option<&'static str> {
    match key {
        "return" | "enter" | "ret" | "↩" => Some("return"),
        "space" | "spacebar" => Some("space"),
        _ => None,
    }
}

/// Lines whose keys land in the currently focused field.
fn into_focused_field(line: &Line) -> bool {
    match line {
        Line::Type { .. } => true,
        Line::Press { keys } => {
            keys.iter().any(|k| submit_key(k) == Some("return"))
                || (keys.iter().any(|k| submit_key(k) == Some("space"))
                    && keys
                        .iter()
                        .all(|k| submit_key(k) == Some("space") || k == "shift"))
        }
        Line::Hold { key } => submit_key(key).is_some(),
        _ => false,
    }
}

/// True when typed text embeds a non-newline control character (e.g., Tab/Esc)
/// followed by additional printable or newline characters.
fn leaves_field_then_types(line: &Line) -> bool {
    let Line::Type { text } = line else {
        return false;
    };
    let breaks = ['\n', '\r'];
    match text
        .char_indices()
        .find(|(_, ch)| ch.is_control() && !breaks.contains(ch))
    {
        Some((i, ch)) => text[i + ch.len_utf8()..]
            .chars()
            .any(|c| breaks.contains(&c) || !c.is_control()),
        None => false,
    }
}

struct InputRefusal {
    cmd_id: String,
    hint: &'static str,
}

/// Attributes a Background refusal only when the planned event batch contains
/// strictly one input family (pointer-only or keyboard-only).
fn refusal_hint(events: &[PlannedEvent]) -> Option<&'static str> {
    let (mut pointer, mut keys) = (false, false);
    for e in events {
        match e {
            PlannedEvent::MouseMove { .. }
            | PlannedEvent::MouseDown { .. }
            | PlannedEvent::MouseUp { .. }
            | PlannedEvent::Scroll { .. } => pointer = true,
            PlannedEvent::KeyDown { .. }
            | PlannedEvent::KeyUp { .. }
            | PlannedEvent::Unicode { .. } => keys = true,
            PlannedEvent::Sleep { .. } => {}
        }
    }
    match (pointer, keys) {
        (true, false) => Some(POINTER_REFUSAL_HINT),
        (false, true) => Some(KEYBOARD_REFUSAL_HINT),
        _ => None,
    }
}

/// Client session lifecycle, execution queue, privacy guard, and recovery machine.
pub struct Client<T: Transport> {
    pub cfg: ClientConfig,
    t: T,
    b: Backends,
    started: Instant,
    ids: u64,
    pub session: Option<String>,
    seq: u32,
    frames: VecDeque<(u32, Mapping)>,
    guard: FrameGuard,
    tables: VecDeque<(String, Vec<AxElement>)>,
    last_table: Option<(Vec<AxElement>, [u32; 2])>,
    table_serial: u32,
    arbiter: InputArbiter,
    background_actions: u8,
    queue: VecDeque<WireCommand>,
    wake: Option<Instant>,
    finished: Vec<CommandResult>,
    stopped: bool,
    monitor: Option<UserMonitor>,
    nonce_gen: Option<NonceGenerator>,
    clicked: Option<((i64, i64), Mapping)>,
    secure_focus: bool,
    /// Local-only notes (never sent to the brain or a model).
    pub log: Vec<String>,
    pub said: Vec<String>,
    pub labels: Vec<String>,
    pub results: Vec<CommandResult>,
    refusals: Vec<InputRefusal>,
    last_ran: Option<String>,
    last_ran_at: Option<Instant>,
    focus_settled: bool,
    reported_focus: Option<AxFocus>,
    unread: VecDeque<Result<Incoming, String>>,
}

impl<T: Transport> Client<T> {
    pub fn new(cfg: ClientConfig, t: T, b: Backends) -> Self {
        let guard = FrameGuard::new(&cfg.scope);
        Client {
            cfg,
            t,
            b,
            started: Instant::now(),
            ids: 0,
            session: None,
            seq: 0,
            frames: VecDeque::new(),
            guard,
            tables: VecDeque::new(),
            last_table: None,
            table_serial: 0,
            arbiter: InputArbiter::new(),
            background_actions: 0,
            queue: VecDeque::new(),
            wake: None,
            finished: Vec::new(),
            stopped: false,
            monitor: None,
            nonce_gen: None,
            clicked: None,
            secure_focus: false,
            log: Vec::new(),
            said: Vec::new(),
            labels: Vec::new(),
            results: Vec::new(),
            refusals: Vec::new(),
            last_ran: None,
            last_ran_at: None,
            focus_settled: true,
            reported_focus: None,
            unread: VecDeque::new(),
        }
    }

    /// Overrides the nonce generator used for owner-proof handshakes (useful in tests).
    pub fn set_nonce_generator(&mut self, generator: NonceGenerator) {
        self.nonce_gen = Some(generator);
    }

    /// Reads the transport for up to `timeout` without acting on anything,
    /// buffering incoming frames for [`Client::pump`] while keeping the socket alive.
    pub fn keep_alive(&mut self, timeout: Duration) {
        if self.unread.len() >= KEEP_UNREAD
            || matches!(
                self.unread.back(),
                Some(Ok(Incoming::Closed)) | Some(Err(_))
            )
        {
            return;
        }
        match self.t.recv(timeout) {
            Ok(None) => {}
            Ok(Some(m)) => self.unread.push_back(Ok(m)),
            Err(e) => self.unread.push_back(Err(e)),
        }
    }

    pub fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    pub fn guard_tripped(&self) -> Option<&str> {
        self.guard.tripped()
    }

    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    pub fn unread_len(&self) -> usize {
        self.unread.len()
    }

    fn next_nonce(&mut self) -> Result<String, String> {
        match self.nonce_gen.as_mut() {
            Some(f) => f(),
            None => random_nonce_hex(),
        }
    }

    fn record_action(&mut self) {
        if self.cfg.mode == Mode::Background {
            self.background_actions = self.background_actions.saturating_add(1);
        }
    }

    /// Returns and resets the number of successful Background actions since the last call.
    pub fn take_background_actions(&mut self) -> u8 {
        std::mem::take(&mut self.background_actions)
    }

    fn send(&mut self, kind: &str, data: ClientPayload) -> Result<(), String> {
        self.ids += 1;
        let env = ClientEnvelope {
            kind: kind.to_string(),
            id: Some(format!("evt_{:016x}", self.ids)),
            session: self.session.clone(),
            ts: self.now(),
            data,
        };
        self.t.send_event(env)
    }

    fn binding(&self) -> Option<TargetBinding> {
        self.cfg.scope.binding()
    }

    /// Sends `session.create` and waits for `session.created` (verifying the
    /// HMAC-SHA256 owner proof when [`ClientConfig::owner_token`] is configured).
    pub fn start(&mut self, timeout: Duration) -> Result<SessionCreated, String> {
        let mut modes = vec![Mode::DryRun];
        if self.cfg.mode != Mode::DryRun {
            modes.push(self.cfg.mode);
        }
        let target_app = match &self.cfg.scope {
            CaptureScope::Private { name, .. } => Some(name.clone()),
            CaptureScope::FullScreen { .. } => None,
        };
        let mut capabilities = vec![CAPABILITIES[0].to_string()];
        if target_app.is_some() {
            capabilities.push(CAPABILITIES[1].to_string());
        }
        let mut displays = self.b.capture.displays();
        if self.cfg.platform.as_deref() == Some("windows")
            && let CaptureScope::Private { display, .. } = self.cfg.scope
            && let Some(index) = displays.iter().position(|d| d.id == display)
        {
            displays[..=index].rotate_right(1);
        }
        let mut create = SessionCreate {
            client: self.cfg.client_name.clone(),
            displays,
            modes,
            mode: self.cfg.mode,
            input_backend: if self.cfg.mode.posts_nothing() {
                "dry-run".into()
            } else {
                self.b.input.name().into()
            },
            target_app,
            capabilities,
            drive_consent: (self.cfg.mode == Mode::Drive).then_some(self.cfg.drive_consent),
            platform: self.cfg.platform.clone(),
            owner_nonce: None,
            owner_proof: None,
        };
        let mut expected = None;
        if let Some(token) = self.cfg.owner_token.clone() {
            let nonce = self.next_nonce()?;
            create.owner_proof = Some(owner_proof(&token, OwnerRole::App, &nonce));
            expected = Some(owner_proof(&token, OwnerRole::Brain, &nonce));
            create.owner_nonce = Some(nonce);
        }
        self.send(ev::SESSION_CREATE, ClientPayload::SessionCreate(create))?;

        let deadline = deadline_after(timeout);
        let left = || deadline.saturating_duration_since(Instant::now());
        let Some(expected) = expected else {
            while Instant::now() < deadline {
                let event = self.pump(left()).map_err(another_freefall)?;
                if let Some(BrainEvent::SessionCreated(c)) = event {
                    return Ok(c);
                }
            }
            return Err("no session.created from the brain".into());
        };

        // Fail closed before owner verification: ignore every other event until
        // the brain returns `session.created` carrying the matching HMAC proof.
        while Instant::now() < deadline {
            let event = match self.t.recv(left()) {
                Ok(None) | Ok(Some(Incoming::Binary(_))) => continue,
                Ok(Some(Incoming::Event(ev))) => ev,
                Ok(Some(Incoming::Closed)) => {
                    let why = closed(self.t.close_reason());
                    return Err(another_freefall(format!("{NOT_OURS} ({why})")));
                }
                Err(e) => return Err(format!("{NOT_OURS} ({e})")),
            };
            let BrainEvent::SessionCreated(c) = event else {
                continue;
            };
            if !c
                .owner_proof
                .as_deref()
                .is_some_and(|p| proof_matches(p, &expected))
            {
                return Err(NOT_OURS.into());
            }
            self.handle(&BrainEvent::SessionCreated(c.clone()))?;
            return Ok(c);
        }
        Err(format!("{NOT_OURS} (no session.created from the brain)"))
    }

    pub fn send_text(&mut self, text: &str) -> Result<(), String> {
        self.send(
            ev::INPUT_TEXT_APPEND,
            ClientPayload::InputTextAppend(InputTextAppend {
                text: text.to_string(),
            }),
        )
    }

    /// Captures and sends one frame if the scope and [`FrameGuard`] allow it,
    /// followed by the bound target's element table in Private mode.
    pub fn capture_once(&mut self) -> Result<bool, String> {
        if self.stopped || self.guard.tripped().is_some() {
            return Ok(false);
        }
        self.b.capture.refresh();
        let display = self.cfg.scope.display();
        let bounds = self
            .b
            .capture
            .display_bounds(display)
            .ok_or("unknown display")?;
        let windows = self.b.capture.windows();
        let mut plan = match plan_capture(&self.cfg.scope, bounds, &windows) {
            Ok(p) => p,
            Err(why) => {
                self.log.push(format!("no frame: {why:?}"));
                return Ok(false);
            }
        };
        if self.cfg.hide_password_managers {
            plan.hide = hidden_rects(
                &self.b.capture.password_manager_windows_for(plan.target_pid),
                plan.region,
            );
            plan.hide_password_managers = true;
        }
        let captured = self.now();
        let frame = self.b.capture.grab(display, &plan)?;
        if !self.guard.allow(frame.owner, self.b.probe.as_ref()) {
            self.log.push(format!(
                "capture stopped: {}",
                self.guard.tripped().unwrap_or("guard")
            ));
            return Ok(false);
        }
        self.seq += 1;
        let seq = self.seq;
        let size = [frame.width, frame.height];
        self.t.send_binary(encode_media(
            MediaKind::ScreenFrame,
            self.now(),
            seq,
            &frame.jpeg,
        ))?;
        let private = plan.keep.is_some();
        let meta = FrameMeta {
            seq,
            width: frame.width,
            height: frame.height,
            display,
            scale: frame.width as f64 / plan.region[2],
            changed_rect: None,
            region: private.then_some(plan.region),
            windows: plan.windows,
            captured: Some(captured),
        };
        self.send(ev::FRAME_META, ClientPayload::FrameMeta(meta))?;
        self.frames.push_back((
            seq,
            Mapping {
                region: plan.region,
                frame: size,
            },
        ));
        while self.frames.len() > KEEP_FRAMES {
            self.frames.pop_front();
        }
        if let Some(target) = self.binding() {
            self.send_table(target, seq, plan.region, size)?;
        }
        Ok(true)
    }

    fn send_table(
        &mut self,
        target: TargetBinding,
        seq: u32,
        region: [f64; 4],
        size: [u32; 2],
    ) -> Result<(), String> {
        let tree = self.b.ax.tree(target, region, size)?;
        self.report_focus(&tree, target)?;
        let (elements, truncated) = element_table(&tree, target, size);
        let offscreen = gate_table(&tree, target, size, &elements);
        let unchanged_table = self.last_table.as_ref().zip(self.tables.back()).and_then(
            |((prev_offscreen, prev_size), (prev_table, prev_elements))| {
                (*prev_elements == elements && *prev_offscreen == offscreen && *prev_size == size)
                    .then(|| prev_table.clone())
            },
        );
        if let Some(table) = unchanged_table {
            return self.send(
                ev::AX_ELEMENTS,
                ClientPayload::AxElements(AxElements {
                    table,
                    frame_seq: seq,
                    frame: size,
                    elements: None,
                    truncated: None,
                    unchanged: Some(true),
                    offscreen: None,
                }),
            );
        }
        self.table_serial += 1;
        let table = format!("t{}", self.table_serial);
        self.tables.push_back((table.clone(), elements.clone()));
        while self.tables.len() > KEEP_TABLES {
            self.tables.pop_front();
        }
        self.last_table = Some((offscreen.clone(), size));
        self.send(
            ev::AX_ELEMENTS,
            ClientPayload::AxElements(AxElements {
                table,
                frame_seq: seq,
                frame: size,
                elements: Some(elements),
                truncated: truncated.then_some(true),
                unchanged: None,
                offscreen: (!offscreen.is_empty()).then_some(offscreen),
            }),
        )
    }

    /// Receives and handles at most one brain event, and advances any queued
    /// commands once a pending `wait` finishes.
    pub fn pump(&mut self, timeout: Duration) -> Result<Option<BrainEvent>, String> {
        let left = |t: Instant| t.saturating_duration_since(Instant::now());
        let timeout = self.wake.map_or(timeout, |t| timeout.min(left(t)));
        let incoming = match self.unread.pop_front() {
            Some(unread) => Some(unread?),
            None => self.t.recv(timeout)?,
        };
        let event = match incoming {
            None => return self.run_queue().map(|_| None),
            Some(Incoming::Binary(_)) => return Ok(None),
            Some(Incoming::Closed) => return Err(closed(self.t.close_reason())),
            Some(Incoming::Event(ev)) => ev,
        };
        self.handle(&event)?;
        Ok(Some(event))
    }

    fn handle(&mut self, event: &BrainEvent) -> Result<(), String> {
        match event {
            BrainEvent::SessionCreated(c) => self.session = Some(c.session.clone()),
            BrainEvent::Label(l) => {
                if matches!(l.label.as_str(), "Paused" | "Listening") {
                    self.queue.clear();
                    self.wake = None;
                    self.release_input();
                }
                self.labels.push(l.label.clone());
            }
            BrainEvent::Say(s) => self.said.push(s.text.clone()),
            BrainEvent::Error(e) => self.log.push(without_typed_text(&format!(
                "brain error {}: {}",
                e.code, e.message
            ))),
            BrainEvent::Commands(c) => {
                for cmd in &c.cmds {
                    let mut cmd = cmd.clone();
                    if let Some(seq) = c.frame_seq {
                        cmd.frame_seq.get_or_insert(seq);
                    }
                    self.queue.push_back(cmd);
                }
                self.run_queue()?;
            }
            BrainEvent::ConfirmRequest(r) => {
                let approved = self.cfg.confirm == ConfirmPolicy::Approve && !self.stopped;
                self.log.push(without_typed_text(&format!(
                    "confirm {:?}: {}",
                    approved, r.summary
                )));
                self.send(
                    ev::CONFIRM_REPLY,
                    ClientPayload::ConfirmReply(ConfirmReply {
                        confirm_id: r.confirm_id.clone(),
                        approved,
                    }),
                )?;
            }
            BrainEvent::AxQuery(q) => {
                let (elements, frame) = match (self.binding(), self.frames.back().map(|(_, m)| *m))
                {
                    (Some(target), Some(m)) => {
                        let tree = self.b.ax.tree(target, m.region, m.frame)?;
                        (element_table(&tree, target, m.frame).0, Some(m.frame))
                    }
                    _ => (Vec::new(), None),
                };
                let app = match &self.cfg.scope {
                    CaptureScope::Private { name, .. } => Some(name.clone()),
                    CaptureScope::FullScreen { .. } => None,
                };
                self.send(
                    ev::AX_RESULT,
                    ClientPayload::AxResult(AxResult {
                        query_id: q.query_id.clone(),
                        app,
                        elements,
                        frame,
                    }),
                )?;
            }
            BrainEvent::TaskUpdated(_) | BrainEvent::Other(_) => {}
        }
        Ok(())
    }

    fn run_queue(&mut self) -> Result<(), String> {
        while !self.queue.is_empty() {
            if self.poll_user()? != Decision::Ignore {
                break;
            }
            if !self.stopped
                && let Some(front) = self.queue.front()
                && let Ok(Line::Wait { ms }) = parse_line(&front.line)
            {
                let now = Instant::now();
                if now < *self.wake.get_or_insert(now + Duration::from_millis(ms)) {
                    break;
                }
                self.wake = None;
            }
            let Some(c) = self.queue.pop_front() else {
                break;
            };
            let result = self.execute(&c);
            self.finished.push(result);
        }
        self.send_results()
    }

    fn send_results(&mut self) -> Result<(), String> {
        if self.finished.is_empty() {
            return Ok(());
        }
        let results = std::mem::take(&mut self.finished);
        self.results.extend(results.iter().cloned());
        self.send(
            ev::COMMAND_RESULTS,
            ClientPayload::CommandResults(CommandResults { results }),
        )
    }

    fn execute(&mut self, c: &WireCommand) -> CommandResult {
        let outcome = self.run(c);
        self.last_ran = Some(c.cmd_id.clone());
        self.last_ran_at = Some(Instant::now());
        self.focus_settled = false;
        let at = self.now();
        match outcome {
            Ok(observed) => CommandResult {
                cmd_id: c.cmd_id.clone(),
                ok: true,
                at,
                error: None,
                observed: Some(observed),
            },
            Err(error) => CommandResult {
                cmd_id: c.cmd_id.clone(),
                ok: false,
                at,
                error: Some(error),
                observed: None,
            },
        }
    }

    fn run(&mut self, c: &WireCommand) -> Result<ObservedOutcome, String> {
        if self.stopped {
            return Err("bad_command: stopped by the user".into());
        }
        let line = parse_line(&c.line).map_err(|e| format!("bad_command: {e}"))?;
        if !line.posts_input() {
            return Ok(ObservedOutcome::via("noop"));
        }
        let target = self.binding();
        check_mode(
            self.cfg.mode,
            c.mode,
            self.cfg.drive_consent,
            target.is_some(),
        )?;
        if line.is_element() {
            return self.run_element(c, &line);
        }
        if matches!(&line, Line::Release { key } if key == "all") {
            if self.cfg.mode == Mode::DryRun {
                return Ok(ObservedOutcome::dry_run(vec!["release all".into()], None));
            }
            let released = self.release(false);
            return Ok(ObservedOutcome::released("hid-events", released));
        }
        if let Line::Open { target } = &line {
            return self.open(target);
        }
        let mapping = if needs_mapping(&line) {
            let seq = c.frame_seq.or(c.seq).ok_or("no_frame_mapping")?;
            let mapping = self
                .frames
                .iter()
                .find(|(s, _)| *s == seq)
                .map(|(_, m)| *m)
                .ok_or("no_frame_mapping")?;
            Some(mapping)
        } else {
            None
        };
        let events = match mapping {
            Some(mapping) => plan_events(&line, &mapping)?,
            None => plan_unmapped(&line)?,
        };
        if self.cfg.mode == Mode::DryRun {
            let planned: Vec<String> = events.iter().map(ToString::to_string).collect();
            return Ok(ObservedOutcome::dry_run(planned, None));
        }

        // Fail closed on password fields and tab-out-then-type payloads.
        let frame_retained = c
            .frame_seq
            .or(c.seq)
            .is_some_and(|seq| self.frames.iter().any(|(s, _)| *s == seq));
        let needs_frame_check = mapping.is_none() && !frame_retained;
        let needs_confirm_check = c.confirmed != Some(true);
        if (needs_frame_check || needs_confirm_check)
            && (leaves_field_then_types(&line)
                || (into_focused_field(&line) && self.types_into_secure()))
        {
            return Err(if needs_frame_check {
                "no_frame_mapping".into()
            } else {
                SECURE_FIELD.into()
            });
        }

        let via = self.post(&c.cmd_id, &events, target)?;
        if !matches!(
            line,
            Line::Move { .. } | Line::Release { .. } | Line::Scroll { dx: 0, dy: 0, .. }
        ) {
            self.record_action();
        }
        match line {
            Line::Click { x, y, .. } | Line::Double { x, y } => {
                self.clicked = Some(((x, y), mapping.expect("click requires a frame mapping")));
                self.secure_focus = false;
            }
            _ => {}
        }
        Ok(ObservedOutcome::via(via))
    }

    fn post(
        &mut self,
        cmd_id: &str,
        events: &[PlannedEvent],
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String> {
        self.b
            .input
            .post(events, self.cfg.mode, target)
            .inspect_err(|e| {
                let released = self.release_input();
                if !released.is_empty() {
                    self.log
                        .push(format!("released after a failed post: {released:?}"));
                }
                if self.cfg.platform.as_deref() == Some("windows")
                    && self.cfg.mode == Mode::Background
                    && e == "off_target_window"
                    && let Some(hint) = refusal_hint(events)
                {
                    self.refusals.push(InputRefusal {
                        cmd_id: cmd_id.to_string(),
                        hint,
                    });
                }
            })
    }

    fn types_into_secure(&mut self) -> bool {
        if self.secure_focus {
            return true;
        }
        let Some(target) = self.binding() else {
            return true;
        };
        let (clicked, m) = match self.clicked {
            Some((p, m)) => (Some(p), m),
            None => match self.frames.back() {
                Some((_, m)) => (None, *m),
                None => return true,
            },
        };
        match self.b.ax.tree(target, m.region, m.frame) {
            Ok(tree) => types_into_secure_tree(&tree, target, clicked),
            Err(e) => {
                self.log.push(format!(
                    "focus read failed, counted as a password field: {e}"
                ));
                true
            }
        }
    }

    /// Releases every key and mouse button held by the agent (moving any held
    /// button back to its press point first). Never fatal; errors are logged.
    pub fn release_input(&mut self) -> Vec<String> {
        self.release(true)
    }

    fn release(&mut self, back: bool) -> Vec<String> {
        if self.cfg.mode.posts_nothing() {
            return Vec::new();
        }
        let res = if back {
            self.b.input.let_go()
        } else {
            self.b.input.release_all()
        };
        match res {
            Ok(names) => names,
            Err(e) => {
                self.log.push(format!("release failed: {e}"));
                Vec::new()
            }
        }
    }

    /// Installs an OS user-input monitor polled before every queued command.
    pub fn set_user_monitor(&mut self, monitor: UserMonitor) {
        self.monitor = Some(monitor);
    }

    /// Drains user input events from the monitor and returns the strongest decision.
    pub fn poll_user(&mut self) -> Result<Decision, String> {
        let events = match self.monitor.as_mut() {
            Some(m) => m(),
            None => return Ok(Decision::Ignore),
        };
        let mut strongest = Decision::Ignore;
        for e in events {
            match self.on_user_event(e)? {
                Decision::KillAll => strongest = Decision::KillAll,
                Decision::Interrupt if strongest == Decision::Ignore => {
                    strongest = Decision::Interrupt
                }
                _ => {}
            }
        }
        Ok(strongest)
    }

    fn open(&self, name: &str) -> Result<ObservedOutcome, String> {
        let app = |s: &str| s.trim().to_lowercase().trim_end_matches(".exe").to_string();
        if let CaptureScope::Private { name: target, .. } = &self.cfg.scope
            && app(name) != app(target)
        {
            return Err("off_target_app".into());
        }
        if self.cfg.mode == Mode::DryRun {
            return Ok(ObservedOutcome::dry_run(vec!["open".into()], None));
        }
        Err("bad_command: this client cannot open apps or folders yet".into())
    }

    fn run_element(&mut self, c: &WireCommand, line: &Line) -> Result<ObservedOutcome, String> {
        let target = self.binding().ok_or("no_target_app")?;
        let r = c
            .element
            .as_ref()
            .ok_or("bad_command: element line without a table")?;
        let n = match line {
            Line::PressElement { n } | Line::TypeElement { n, .. } | Line::FocusElement { n } => *n,
            _ => unreachable!(),
        };
        if n != r.n {
            return Err("bad_command: element id differs from the table reference".into());
        }
        let el = self
            .tables
            .iter()
            .find(|(t, _)| *t == r.table)
            .and_then(|(_, table)| table.iter().find(|e| e.n == Some(n)))
            .cloned()
            .ok_or("stale_target")?;
        let m = self
            .frames
            .back()
            .map(|(_, m)| *m)
            .ok_or("no_frame_mapping")?;
        let tree = self.b.ax.tree(target, m.region, m.frame)?;
        let (now, _) = element_table(&tree, target, m.frame);
        let same = |e: &AxElement| {
            e.role == el.role
                && (
                    e.title.as_ref(),
                    e.label.as_ref(),
                    e.placeholder.as_ref(),
                    e.id.as_ref(),
                ) == (
                    el.title.as_ref(),
                    el.label.as_ref(),
                    el.placeholder.as_ref(),
                    el.id.as_ref(),
                )
                && (e.x - el.x).abs() <= 1
                && (e.y - el.y).abs() <= 1
                && (e.w - el.w).abs() <= 1
                && (e.h - el.h).abs() <= 1
        };
        let current = now.into_iter().find(same).ok_or("stale_target")?;
        let action = match line {
            Line::PressElement { .. } => AxAction::Press,
            Line::FocusElement { .. } => AxAction::Focus,
            Line::TypeElement { text, .. } => AxAction::Insert(text.clone()),
            _ => unreachable!(),
        };
        if current.enabled == Some(false) && action != AxAction::Focus {
            return Err("element_disabled".into());
        }
        let secure_row = current.role == SECURE_ROLE;
        if self.cfg.mode == Mode::Background && secure_row {
            return Err(SECURE_BACKGROUND_FOCUS.into());
        }
        if self.cfg.mode == Mode::Background
            && (matches!(action, AxAction::Focus)
                || (matches!(action, AxAction::Press)
                    && matches!(current.role.as_str(), "field" | "combobox" | "document")))
        {
            return Err(
                "background_focus: focusing would steal the foreground in Background mode; use coordinates or Drive mode"
                    .into(),
            );
        }
        let read_back = ObservedElement {
            role: current.role.clone(),
            title: current.title.clone(),
            label: current.label.clone(),
        };
        if self.cfg.mode == Mode::DryRun {
            let verb = match action {
                AxAction::Press => "press",
                AxAction::Focus => "focus",
                AxAction::Insert(_) => "insert",
            };
            return Ok(ObservedOutcome::dry_run(
                vec![format!("ax {verb} #{n}")],
                Some(read_back),
            ));
        }
        self.clicked = None;
        let secure = current.role == SECURE_ROLE;
        if secure && let AxAction::Insert(text) = &action {
            if c.confirmed != Some(true) {
                return Err(SECURE_FIELD.into());
            }
            self.b.ax.act(target, &current, &AxAction::Focus)?;
            self.secure_focus = true;
            let events = plan_events(&Line::Type { text: text.clone() }, &m)?;
            let via = self.post(&c.cmd_id, &events, Some(target))?;
            self.record_action();
            return Ok(ObservedOutcome::via_with_element(via, read_back));
        }
        let via = self.b.ax.act(target, &current, &action)?;
        self.secure_focus = secure;
        self.record_action();
        Ok(ObservedOutcome::via_with_element(via, read_back))
    }

    /// Processes a single OS user-input event. Double-Esc permanently stops the
    /// session in every mode; user takeover interrupts active foreground runs.
    pub fn on_user_event(&mut self, e: UserEvent) -> Result<Decision, String> {
        let interrupts = !matches!(self.cfg.mode, Mode::Background | Mode::Guide);
        let busy = interrupts && (!self.queue.is_empty() || !self.b.input.held().is_empty());
        let d = self.arbiter.observe(e, busy);
        let scope = match d {
            Decision::Ignore => return Ok(d),
            Decision::Interrupt => NackScope::UserInput,
            Decision::KillAll => {
                self.stopped = true;
                NackScope::Escape
            }
        };
        let released = self.release_input();
        self.wake = None;
        let cmd_ids: Vec<String> = self.queue.drain(..).map(|c| c.cmd_id).collect();
        let at = self.now();
        self.finished.extend(cmd_ids.iter().map(|id| CommandResult {
            cmd_id: id.clone(),
            ok: false,
            at,
            error: Some("bad_command: interrupted by the user".into()),
            observed: None,
        }));
        let nack = InputNack {
            scope,
            cmd_ids,
            released,
        };
        self.send(ev::INPUT_NACK, ClientPayload::InputNack(nack))?;
        self.send_results()?;
        Ok(d)
    }

    /// Sends a `client.state` update with held inputs, pointer, and focused element.
    pub fn send_state(
        &mut self,
        held: Vec<String>,
        pointer: Point,
        frontmost: Option<TargetBinding>,
    ) -> Result<(), String> {
        let state = ClientState {
            held,
            frontmost_app: frontmost_for_wire(frontmost, &self.cfg.scope),
            pointer,
            drive_consent: (self.cfg.mode == Mode::Drive).then_some(self.cfg.drive_consent),
            ax_focus: self.reported_focus.clone(),
        };
        self.send(ev::CLIENT_STATE, ClientPayload::ClientState(state))
    }

    fn report_focus(&mut self, tree: &[AxNode], target: TargetBinding) -> Result<(), String> {
        let focus = focused_element(tree, target).map(|(role, title)| AxFocus {
            role,
            title,
            context: None,
            after_cmd: self.last_ran.clone(),
            bundle: None,
        });
        let settled = self.last_ran_at.is_none_or(|t| t.elapsed() >= FOCUS_SETTLE);
        let resend = !self.focus_settled && settled && focus.is_some();
        if self.reported_focus == focus && !resend {
            return Ok(());
        }
        self.reported_focus = focus;
        self.focus_settled = settled;
        let held = self.b.input.held();
        self.send_state(held, Point { x: 0.0, y: 0.0 }, None)
    }

    /// Returns diagnostic refusal hints collected during Windows Background mode.
    pub fn refusal_hints(&self) -> impl Iterator<Item = String> + '_ {
        self.refusals
            .iter()
            .map(|r| format!("{}: {}", r.cmd_id, r.hint))
    }
}

/// Ensures held keys and mouse buttons are released on exit, error, or panic.
impl<T: Transport> Drop for Client<T> {
    fn drop(&mut self) {
        let _ = self.release_input();
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    const APP: TargetBinding = TargetBinding {
        pid: 4242,
        start_time: 1,
    };
    const T: Duration = Duration::from_millis(200);

    struct FakeCapture {
        displays: Vec<DisplayInfo>,
        windows: Vec<WindowInfo>,
        owner: Option<TargetBinding>,
        grabs: Rc<RefCell<u32>>,
        password_managers: Rc<RefCell<Vec<[f64; 4]>>>,
        password_manager_targets: Rc<RefCell<Vec<Option<u32>>>>,
        plans: Rc<RefCell<Vec<CapturePlan>>>,
        opens_during_grab: Rc<RefCell<Vec<[f64; 4]>>>,
        hidden: Rc<RefCell<Vec<Vec<[f64; 4]>>>>,
    }

    impl FakeCapture {
        fn new() -> Self {
            FakeCapture {
                displays: vec![DisplayInfo {
                    id: 1,
                    width_pt: 1280.0,
                    height_pt: 800.0,
                    scale: 1.0,
                    origin: [0.0, 0.0],
                }],
                windows: Vec::new(),
                owner: None,
                grabs: Rc::new(RefCell::new(0)),
                password_managers: Rc::default(),
                password_manager_targets: Rc::default(),
                plans: Rc::default(),
                opens_during_grab: Rc::default(),
                hidden: Rc::default(),
            }
        }
    }

    impl Capture for FakeCapture {
        fn displays(&self) -> Vec<DisplayInfo> {
            self.displays.clone()
        }

        fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
            self.displays
                .iter()
                .find(|d| d.id == display)
                .map(|d| [d.origin[0], d.origin[1], d.width_pt, d.height_pt])
        }

        fn windows(&self) -> Vec<WindowInfo> {
            self.windows.clone()
        }

        fn password_manager_windows(&self) -> Vec<[f64; 4]> {
            self.password_managers.borrow().clone()
        }

        fn password_manager_windows_for(&self, target_pid: Option<u32>) -> Vec<[f64; 4]> {
            self.password_manager_targets.borrow_mut().push(target_pid);
            self.password_manager_windows()
        }

        fn grab(&mut self, _display: u32, plan: &CapturePlan) -> Result<Frame, String> {
            *self.grabs.borrow_mut() += 1;
            self.plans.borrow_mut().push(plan.clone());
            let opened: Vec<[f64; 4]> = self.opens_during_grab.borrow_mut().drain(..).collect();
            self.password_managers.borrow_mut().extend(opened);
            let hidden =
                plan.hidden_after_grab(|| self.password_manager_windows_for(plan.target_pid));
            self.hidden.borrow_mut().push(hidden);
            let owner = if plan.keep.is_some() {
                self.owner
            } else {
                None
            };
            Ok(Frame {
                jpeg: vec![0xff, 0xd8, 0xff, 0xd9],
                width: 1280,
                height: 800,
                owner,
            })
        }
    }

    #[derive(Default)]
    struct FakeAccessibility {
        tree: Rc<RefCell<Vec<AxNode>>>,
        acted: Rc<RefCell<Vec<(String, AxAction)>>>,
        reads: Rc<RefCell<Vec<TargetBinding>>>,
        fail: Rc<RefCell<Option<String>>>,
    }

    impl Accessibility for FakeAccessibility {
        fn tree(
            &mut self,
            target: TargetBinding,
            _region: [f64; 4],
            _frame: [u32; 2],
        ) -> Result<Vec<AxNode>, String> {
            self.reads.borrow_mut().push(target);
            if let Some(e) = self.fail.borrow().clone() {
                return Err(e);
            }
            Ok(self.tree.borrow().clone())
        }

        fn act(
            &mut self,
            _target: TargetBinding,
            element: &AxElement,
            action: &AxAction,
        ) -> Result<&'static str, String> {
            let name = element
                .title
                .clone()
                .or(element.label.clone())
                .unwrap_or_default();
            self.acted.borrow_mut().push((name, action.clone()));
            Ok(match action {
                AxAction::Press => "ax-press",
                AxAction::Focus => "ax-focus",
                AxAction::Insert(_) => "ax-insert",
            })
        }
    }

    #[derive(Default)]
    struct FakeInput {
        posted: Rc<RefCell<Vec<(Mode, PlannedEvent)>>>,
        held: Rc<RefCell<Held>>,
        released: Rc<RefCell<Vec<Vec<String>>>>,
        fail_with: Rc<RefCell<Option<String>>>,
    }

    impl FakeInput {
        fn release_with(&mut self, ups: Vec<PlannedEvent>) -> Result<Vec<String>, String> {
            let names = self.held.borrow().names();
            let mode = self
                .posted
                .borrow()
                .last()
                .map(|(m, _)| *m)
                .unwrap_or(Mode::Drive);
            self.posted
                .borrow_mut()
                .extend(ups.into_iter().map(|e| (mode, e)));
            self.held.borrow_mut().clear();
            self.released.borrow_mut().push(names.clone());
            Ok(names)
        }
    }

    impl Input for FakeInput {
        fn name(&self) -> &'static str {
            "fake"
        }

        fn post(
            &mut self,
            events: &[PlannedEvent],
            mode: Mode,
            target: Option<TargetBinding>,
        ) -> Result<&'static str, String> {
            assert!(!mode.posts_nothing(), "dry-run/guide must never post input");
            if let Some(err) = self.fail_with.borrow_mut().take() {
                return Err(err);
            }
            for e in events {
                self.posted.borrow_mut().push((mode, e.clone()));
                self.held.borrow_mut().apply(e);
            }
            Ok(if mode == Mode::Background && target.is_some() {
                "pid-events"
            } else {
                "hid-events"
            })
        }

        fn held(&self) -> Vec<String> {
            self.held.borrow().names()
        }

        fn release_all(&mut self) -> Result<Vec<String>, String> {
            let ups = self.held.borrow().release_events();
            self.release_with(ups)
        }

        fn let_go(&mut self) -> Result<Vec<String>, String> {
            let ups = self.held.borrow().let_go_events();
            self.release_with(ups)
        }
    }

    #[derive(Default, Clone)]
    struct FakeProbe {
        alive: Rc<RefCell<HashMap<u32, u64>>>,
    }

    impl ProcessProbe for FakeProbe {
        fn start_time(&self, pid: u32) -> Option<u64> {
            self.alive.borrow().get(&pid).copied()
        }
    }

    struct FakeHandles {
        tree: Rc<RefCell<Vec<AxNode>>>,
        acted: Rc<RefCell<Vec<(String, AxAction)>>>,
        ax_reads: Rc<RefCell<Vec<TargetBinding>>>,
        ax_fail: Rc<RefCell<Option<String>>>,
        posted: Rc<RefCell<Vec<(Mode, PlannedEvent)>>>,
        held: Rc<RefCell<Held>>,
        released: Rc<RefCell<Vec<Vec<String>>>>,
        fail_with: Rc<RefCell<Option<String>>>,
        alive: Rc<RefCell<HashMap<u32, u64>>>,
        password_managers: Rc<RefCell<Vec<[f64; 4]>>>,
        password_manager_targets: Rc<RefCell<Vec<Option<u32>>>>,
        plans: Rc<RefCell<Vec<CapturePlan>>>,
        opens_during_grab: Rc<RefCell<Vec<[f64; 4]>>>,
        hidden: Rc<RefCell<Vec<Vec<[f64; 4]>>>>,
    }

    fn fake_backends(target: Option<TargetBinding>) -> (Backends, FakeHandles) {
        let mut capture = FakeCapture::new();
        let probe = FakeProbe::default();
        if let Some(t) = target {
            capture.owner = Some(t);
            capture.windows.push(WindowInfo {
                owner: t,
                rect: [100.0, 100.0, 800.0, 500.0],
                on_screen: true,
            });
            probe.alive.borrow_mut().insert(t.pid, t.start_time);
        }
        let ax = FakeAccessibility::default();
        let input = FakeInput::default();
        let handles = FakeHandles {
            tree: ax.tree.clone(),
            acted: ax.acted.clone(),
            ax_reads: ax.reads.clone(),
            ax_fail: ax.fail.clone(),
            posted: input.posted.clone(),
            held: input.held.clone(),
            released: input.released.clone(),
            fail_with: input.fail_with.clone(),
            alive: probe.alive.clone(),
            password_managers: capture.password_managers.clone(),
            password_manager_targets: capture.password_manager_targets.clone(),
            plans: capture.plans.clone(),
            opens_during_grab: capture.opens_during_grab.clone(),
            hidden: capture.hidden.clone(),
        };
        let backends = Backends {
            capture: Box::new(capture),
            ax: Box::new(ax),
            input: Box::new(input),
            probe: Box::new(probe),
        };
        (backends, handles)
    }

    fn created_event(owner_proof: Option<String>) -> BrainEvent {
        BrainEvent::SessionCreated(SessionCreated {
            session: "s_1".into(),
            brain: "test/0.4".into(),
            missing_key_env: None,
            provider: None,
            decider: None,
            stt: None,
            voice_local: None,
            owner_proof,
        })
    }

    fn started_session(
        mode: Mode,
        private: bool,
        tweak: impl FnOnce(&mut ClientConfig),
    ) -> (Client<MemTransport>, MemBrainPeer, FakeHandles) {
        let (transport, mut brain) = mem_pair();
        let (backends, handles) = fake_backends(private.then_some(APP));
        let mut cfg = ClientConfig::new("freefall-test/0.1");
        cfg.mode = mode;
        if private {
            cfg.scope = CaptureScope::Private {
                display: 1,
                binding: APP,
                name: "FixtureApp".into(),
            };
        }
        tweak(&mut cfg);
        brain.send_event(created_event(None)).unwrap();
        let mut client = Client::new(cfg, transport, backends);
        client.start(Duration::from_secs(1)).unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(env) => {
                assert_eq!(env.kind, ev::SESSION_CREATE);
            }
            other => panic!("expected session.create, got {other:?}"),
        }
        (client, brain, handles)
    }

    fn wire_cmd(cmd_id: &str, line: &str) -> WireCommand {
        WireCommand {
            cmd_id: cmd_id.into(),
            line: line.into(),
            seq: None,
            frame_seq: None,
            mode: None,
            target: None,
            element: None,
            confirmed: None,
            activate: None,
        }
    }

    fn run_cmds(
        brain: &mut MemBrainPeer,
        client: &mut Client<MemTransport>,
        frame_seq: Option<u32>,
        cmds: Vec<WireCommand>,
    ) -> Vec<CommandResult> {
        brain
            .send_event(BrainEvent::Commands(Commands { cmds, frame_seq }))
            .unwrap();
        client.pump(T).unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                kind,
                data: ClientPayload::CommandResults(res),
                ..
            }) => {
                assert_eq!(kind, ev::COMMAND_RESULTS);
                res.results
            }
            other => panic!("expected command results, got {other:?}"),
        }
    }

    fn button_node(title: &str, rect: [i64; 4], enabled: bool) -> AxNode {
        AxNode {
            role: "button".into(),
            title: Some(title.into()),
            enabled,
            owner: Some(APP),
            rect,
            ..Default::default()
        }
    }

    #[test]
    fn refusal_hint_needs_one_unambiguous_input_family() {
        let m = Mapping {
            region: [0.0, 0.0, 10.0, 10.0],
            frame: [10, 10],
        };
        let planned = |l: &str| plan_events(&parse_line(l).unwrap(), &m).unwrap();
        assert_eq!(
            refusal_hint(&planned("click 1 1")),
            Some(POINTER_REFUSAL_HINT)
        );
        assert_eq!(
            refusal_hint(&planned(r#"type "x""#)),
            Some(KEYBOARD_REFUSAL_HINT)
        );
        assert_eq!(
            refusal_hint(&planned("press a")),
            Some(KEYBOARD_REFUSAL_HINT)
        );
        assert_eq!(refusal_hint(&planned("wait 10")), None);
        assert_eq!(refusal_hint(&[]), None);
        let mixed = [planned("click 1 1"), planned("press a")].concat();
        assert_eq!(refusal_hint(&mixed), None);
    }

    #[test]
    fn start_deadline_arithmetic_never_panics() {
        let (transport, mut brain) = mem_pair();
        let (backends, _) = fake_backends(None);
        let mut c = Client::new(ClientConfig::new("freefall-test/0.1"), transport, backends);
        brain.send_event(created_event(None)).unwrap();
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.start(Duration::MAX)));
        assert!(got.is_ok(), "start panicked on Duration::MAX");
        assert_eq!(got.unwrap().unwrap().session, "s_1");

        for token in [None, Some("t0ken")] {
            let (transport, _brain) = mem_pair();
            let (backends, _) = fake_backends(None);
            let mut cfg = ClientConfig::new("freefall-test/0.1");
            cfg.owner_token = token.map(str::to_string);
            let mut c = Client::new(cfg, transport, backends);
            let got =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.start(Duration::ZERO)));
            let err = got
                .expect("start panicked")
                .expect_err("no session.created");
            assert!(err.contains("no session.created"), "{err}");
        }
    }

    #[test]
    fn start_owner_proof_verifies_hmac_and_ignores_pre_auth_events() {
        let token = "t".repeat(32);
        let nonce = "n".repeat(32);
        let expected_app = owner_proof(&token, OwnerRole::App, &nonce);
        let expected_brain = owner_proof(&token, OwnerRole::Brain, &nonce);
        // Verify exact compatibility with Freefall's Python/Rust HMAC vectors.
        assert_eq!(
            expected_app,
            "414478ee5e3b3849c5c20943ae231d5df63f434a806eda17eb925f534425b349"
        );
        assert_eq!(
            expected_brain,
            "7347298f512ba4252d77c5c7b308848cf08b82624d70ba197e0e83f342a32351"
        );

        let (transport, mut brain) = mem_pair();
        let (backends, _) = fake_backends(None);
        let mut cfg = ClientConfig::new("freefall-test/0.1");
        cfg.owner_token = Some(token.clone());
        let mut c = Client::new(cfg, transport, backends);
        let fixed_nonce = nonce.clone();
        c.set_nonce_generator(Box::new(move || Ok(fixed_nonce.clone())));

        // A rogue Say before SessionCreated must be dropped without acting.
        brain
            .send_event(BrainEvent::Say(Say {
                text: "spoofed".into(),
            }))
            .unwrap();
        brain
            .send_event(created_event(Some(expected_brain.clone())))
            .unwrap();

        let created = c.start(Duration::from_secs(1)).unwrap();
        assert_eq!(created.session, "s_1");
        assert!(c.said.is_empty(), "pre-auth event must be ignored");
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::SessionCreate(sc),
                ..
            }) => {
                assert_eq!(sc.owner_nonce.as_deref(), Some(nonce.as_str()));
                assert_eq!(sc.owner_proof.as_deref(), Some(expected_app.as_str()));
            }
            other => panic!("{other:?}"),
        }

        // Wrong brain proof must fail with NOT_OURS and never set session.
        let (transport, mut brain) = mem_pair();
        let (backends, _) = fake_backends(None);
        let mut cfg = ClientConfig::new("freefall-test/0.1");
        cfg.owner_token = Some(token);
        let mut c = Client::new(cfg, transport, backends);
        brain
            .send_event(created_event(Some("00".repeat(32))))
            .unwrap();
        let err = c.start(Duration::from_secs(1)).unwrap_err();
        assert_eq!(err, NOT_OURS);
        assert!(c.session.is_none());
    }

    #[test]
    fn another_freefall_close_reason_maps_to_plain_message() {
        let (mut transport, mut brain) = mem_pair();
        transport.set_close_reason(Some(OWNER_ONLY_REASON.into()));
        let (backends, _) = fake_backends(None);
        let mut cfg = ClientConfig::new("freefall-test/0.1");
        cfg.owner_token = Some("t".repeat(32));
        let mut c = Client::new(cfg, transport, backends);
        brain.send_closed().unwrap();
        let err = c.start(Duration::from_secs(1)).unwrap_err();
        assert_eq!(err, ANOTHER_FREEFALL);
    }

    #[test]
    fn windows_private_start_rotates_target_display_first() {
        let (transport, mut brain) = mem_pair();
        let mut cap = FakeCapture::new();
        cap.displays.push(DisplayInfo {
            id: 2,
            width_pt: 1920.0,
            height_pt: 1080.0,
            scale: 1.0,
            origin: [1280.0, 0.0],
        });
        let backends = Backends {
            capture: Box::new(cap),
            ax: Box::new(FakeAccessibility::default()),
            input: Box::new(FakeInput::default()),
            probe: Box::new(FakeProbe::default()),
        };
        let mut cfg = ClientConfig::new("freefall-windows/0.4");
        assert_eq!(cfg.platform.as_deref(), Some("windows"));
        cfg.scope = CaptureScope::Private {
            display: 2,
            binding: APP,
            name: "Notepad".into(),
        };
        let mut c = Client::new(cfg, transport, backends);
        brain.send_event(created_event(None)).unwrap();
        c.start(Duration::from_secs(1)).unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::SessionCreate(sc),
                ..
            }) => {
                assert_eq!(sc.displays[0].id, 2);
                assert_eq!(sc.displays[1].id, 1);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn keep_alive_buffers_without_acting_until_pump() {
        let (mut c, mut brain, _) = started_session(Mode::DryRun, false, |_| {});
        brain
            .send_event(BrainEvent::Say(Say {
                text: "buffered".into(),
            }))
            .unwrap();
        c.keep_alive(T);
        assert_eq!(c.unread_len(), 1);
        assert!(c.said.is_empty(), "keep_alive must not act on events");
        c.pump(T).unwrap();
        assert_eq!(c.unread_len(), 0);
        assert_eq!(c.said, vec!["buffered"]);
    }

    #[test]
    fn password_manager_hiding_before_and_during_grab() {
        let vault = [200.0, 150.0, 300.0, 200.0];
        let prompt = [600.0, 100.0, 200.0, 120.0];
        let (mut c, mut brain, h) = started_session(Mode::DryRun, true, |_| {});
        h.password_managers
            .borrow_mut()
            .extend([vault, [5000.0, 0.0, 10.0, 10.0]]);
        h.opens_during_grab.borrow_mut().push(prompt);
        assert!(c.capture_once().unwrap());
        assert!(matches!(
            brain.recv(T).unwrap().unwrap(),
            OutgoingMessage::Binary(_)
        ));
        assert_eq!(h.plans.borrow().last().unwrap().hide, vec![vault]);
        assert_eq!(
            *h.hidden.borrow().last().unwrap(),
            vec![vault, vault, prompt]
        );
        assert_eq!(
            *h.password_manager_targets.borrow(),
            vec![Some(APP.pid), Some(APP.pid)]
        );
    }

    #[test]
    fn dry_run_plans_coordinates_and_batch_frame_inheritance() {
        let (mut c, mut brain, h) = started_session(Mode::DryRun, false, |_| {});
        assert!(c.capture_once().unwrap());
        let bin = match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Binary(b) => b,
            other => panic!("{other:?}"),
        };
        let (kind, _, seq, _) = decode_media(&bin).unwrap();
        assert_eq!((kind, seq), (MediaKind::ScreenFrame, 1));
        assert!(matches!(
            brain.recv(T).unwrap().unwrap(),
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::FrameMeta(FrameMeta { seq: 1, .. }),
                ..
            })
        ));

        let mut own = wire_cmd("c_own", "click 10 20");
        own.frame_seq = Some(0);
        own.seq = Some(1);
        let mut wrong_mode = wire_cmd("c_mode", "click 10 20");
        wrong_mode.mode = Some(Mode::Drive);
        let results = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![
                wire_cmd("c_batch", "click 10 20"),
                wire_cmd("c_type", r#"type "hello""#),
                wire_cmd("c_say", r#"say "hi""#),
                own,
                wrong_mode,
            ],
        );
        assert!(results[0].ok);
        assert_eq!(
            results[0].observed.as_ref().unwrap().planned.as_deref(),
            Some(
                &[
                    "mouse_move 10.5 20.5".to_string(),
                    "mouse_down left".to_string(),
                    "mouse_up left".to_string()
                ][..]
            )
        );
        assert_eq!(
            results[1].observed.as_ref().unwrap().planned.as_deref(),
            Some(&["unicode 5 chars".to_string()][..])
        );
        assert_eq!(results[2].observed.as_ref().unwrap().via, "noop");
        assert_eq!(results[3].error.as_deref(), Some("no_frame_mapping"));
        let mode_err = results[4].error.as_deref().unwrap();
        assert!(mode_err.starts_with("bad_command: mode drive"));
        assert!(h.posted.borrow().is_empty());
    }

    #[test]
    fn private_background_elements_stale_detection_and_focus_refusal() {
        let (mut c, mut brain, h) = started_session(Mode::Background, true, |_| {});
        let field = AxNode {
            role: "field".into(),
            title: Some("Name".into()),
            enabled: true,
            owner: Some(APP),
            rect: [300, 400, 200, 30],
            ..Default::default()
        };
        let pwd = AxNode {
            role: "field".into(),
            title: Some("Secret".into()),
            enabled: true,
            secure: true,
            owner: Some(APP),
            rect: [300, 450, 200, 30],
            ..Default::default()
        };
        h.tree.borrow_mut().extend([
            button_node("Search", [600, 300, 80, 30], true),
            field,
            pwd,
            button_node("Disabled", [100, 100, 80, 30], false),
        ]);

        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap(); // media
        let _ = brain.recv(T).unwrap().unwrap(); // frame meta
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::AxElements(el),
                ..
            }) => {
                assert_eq!(el.table, "t1");
                let rows = el.elements.unwrap();
                assert_eq!(rows.len(), 4);
                assert_eq!(rows[0].title.as_deref(), Some("Search"));
                assert_eq!(rows[1].role, "field");
                assert_eq!(rows[2].role, SECURE_ROLE);
                assert!(rows[2].title.is_none(), "password name must be stripped");
            }
            other => panic!("{other:?}"),
        }

        // Second identical capture deduplicates element table as `unchanged: true`.
        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::AxElements(el),
                ..
            }) => {
                assert_eq!(el.unchanged, Some(true));
                assert!(el.elements.is_none());
            }
            other => panic!("{other:?}"),
        }

        let mk = |id: &str, line: &str, n: u32| {
            let mut w = wire_cmd(id, line);
            w.element = Some(ElementRef {
                table: "t1".into(),
                n,
            });
            w
        };
        let res = run_cmds(
            &mut brain,
            &mut c,
            Some(2),
            vec![
                mk("c1", "press #1", 1),
                mk("c2", "focus #1", 1),
                mk("c3", "press #2", 2),
                mk("c4", r#"type #2 "Ada""#, 2),
                mk("c5", r#"type #3 "pw""#, 3),
                mk("c6", "press #4", 4),
            ],
        );
        assert_eq!(res[0].observed.as_ref().unwrap().via, "ax-press");
        let focus_err_1 = res[1].error.as_deref().unwrap();
        let focus_err_2 = res[2].error.as_deref().unwrap();
        assert!(focus_err_1.starts_with("background_focus:"));
        assert!(focus_err_2.starts_with("background_focus:"));
        assert_eq!(res[3].observed.as_ref().unwrap().via, "ax-insert");
        assert_eq!(res[4].error.as_deref(), Some(SECURE_BACKGROUND_FOCUS));
        assert_eq!(res[5].error.as_deref(), Some("element_disabled"));
        assert_eq!(c.take_background_actions(), 2);
        assert_eq!(h.acted.borrow().len(), 2);
        assert!(h.ax_reads.borrow().iter().all(|b| *b == APP));

        // AxQuery answers with bound target elements only.
        brain
            .send_event(BrainEvent::AxQuery(AxQuery {
                query_id: "q1".into(),
                app: None,
            }))
            .unwrap();
        c.pump(T).unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::AxResult(ax),
                ..
            }) => {
                assert_eq!(ax.query_id, "q1");
                assert_eq!(ax.app.as_deref(), Some("FixtureApp"));
                assert_eq!(ax.elements.len(), 4);
            }
            other => panic!("{other:?}"),
        }

        // Move button #1 beyond 1px tolerance -> stale_target.
        h.tree.borrow_mut()[0].rect = [610, 300, 80, 30];
        let stale = run_cmds(&mut brain, &mut c, Some(2), vec![mk("c7", "press #1", 1)]);
        assert_eq!(stale[0].error.as_deref(), Some("stale_target"));
    }

    #[test]
    fn password_field_fails_closed_until_confirmed_on_retained_frame() {
        let (mut c, mut brain, h) = started_session(Mode::Drive, true, |cfg| {
            cfg.drive_consent = true;
        });
        let pwd = AxNode {
            role: "field".into(),
            enabled: true,
            secure: true,
            focused: true,
            owner: Some(APP),
            rect: [100, 100, 200, 30],
            ..Default::default()
        };
        h.tree.borrow_mut().push(pwd);
        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap(); // media
        let _ = brain.recv(T).unwrap().unwrap(); // meta
        let _ = brain.recv(T).unwrap().unwrap(); // client.state (focus)
        let _ = brain.recv(T).unwrap().unwrap(); // ax.elements

        // Unconfirmed typing into password field is refused.
        let unconfirmed = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![wire_cmd("t1", r#"type "secret""#)],
        );
        assert_eq!(unconfirmed[0].error.as_deref(), Some(SECURE_FIELD));
        assert!(h.posted.borrow().is_empty());

        // Confirmed typing without a retained frame is refused with no_frame_mapping.
        let mut stale_confirmed = wire_cmd("t2", r#"type "secret""#);
        stale_confirmed.confirmed = Some(true);
        let res = run_cmds(&mut brain, &mut c, Some(99), vec![stale_confirmed]);
        assert_eq!(res[0].error.as_deref(), Some("no_frame_mapping"));

        // Confirmed typing on a retained frame succeeds.
        let mut ok_confirmed = wire_cmd("t3", r#"type "secret""#);
        ok_confirmed.confirmed = Some(true);
        let res = run_cmds(&mut brain, &mut c, Some(1), vec![ok_confirmed]);
        assert!(res[0].ok);
        assert_eq!(h.posted.borrow().len(), 1);

        // Tab-out-then-type requires confirmation even when focus is not a password field.
        h.tree.borrow_mut().clear();
        let tab_type = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![wire_cmd("t4", r#"type "\tsecret""#)],
        );
        assert_eq!(tab_type[0].error.as_deref(), Some(SECURE_FIELD));

        // AX tree read failure fails closed as a password field.
        *h.ax_fail.borrow_mut() = Some("bus dead".into());
        let fail_closed = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![wire_cmd("t5", r#"type "abc""#)],
        );
        assert_eq!(fail_closed[0].error.as_deref(), Some(SECURE_FIELD));
    }

    #[test]
    fn confirmations_scrub_typed_text_and_respect_policy() {
        let (mut c, mut brain, _) = started_session(Mode::DryRun, false, |_| {});
        brain
            .send_event(BrainEvent::ConfirmRequest(ConfirmRequest {
                confirm_id: "k1".into(),
                cmd_id: Some("c1".into()),
                summary: r#"type "hunter2" (password field)"#.into(),
                countdown_s: 30.0,
            }))
            .unwrap();
        c.pump(T).unwrap();
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::ConfirmReply(r),
                ..
            }) => {
                assert_eq!(r.confirm_id, "k1");
                assert!(!r.approved);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            c.log.last().unwrap(),
            "confirm false: type [typed 7 chars] (password field)"
        );
    }

    #[test]
    fn double_esc_kills_and_releases_held_inputs_and_drop_unwinds() {
        let (mut c, mut brain, h) = started_session(Mode::Drive, false, |cfg| {
            cfg.drive_consent = true;
        });
        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();

        // Hold shift and mouse_left via commands, then trigger double-Esc.
        let res = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![
                wire_cmd("h1", "move 10 20"),
                wire_cmd("h2", "hold mouse left"),
                wire_cmd("h3", "hold shift"),
            ],
        );
        assert!(res.iter().all(|r| r.ok));
        assert_eq!(h.held.borrow().names(), vec!["shift", "mouse_left"]);

        let esc = |t| UserEvent {
            kind: UserEventKind::KeyDown { escape: true },
            tag: 0,
            t,
        };
        assert_eq!(c.on_user_event(esc(0.0)).unwrap(), Decision::Interrupt);
        assert!(h.held.borrow().is_empty());
        let _ = brain.recv(T).unwrap().unwrap(); // input.nack from first Esc

        assert_eq!(c.on_user_event(esc(0.4)).unwrap(), Decision::KillAll);
        assert!(c.stopped());
        match brain.recv(T).unwrap().unwrap() {
            OutgoingMessage::Event(ClientEnvelope {
                data: ClientPayload::InputNack(nack),
                ..
            }) => {
                assert_eq!(nack.scope, NackScope::Escape);
            }
            other => panic!("{other:?}"),
        }

        // Subsequent commands are rejected once stopped.
        let after = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![wire_cmd("after", "press a")],
        );
        assert!(!after[0].ok);
        assert!(after[0].error.as_deref().unwrap().contains("stopped"));
    }

    #[test]
    fn label_paused_clears_wait_and_releases_input_and_windows_refusal_hints() {
        let (mut c, mut brain, h) = started_session(Mode::Background, true, |cfg| {
            cfg.platform = Some("windows".into());
        });
        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();

        // Queue a wait followed by a click; wait pauses the queue without sleeping.
        brain
            .send_event(BrainEvent::Commands(Commands {
                frame_seq: Some(1),
                cmds: vec![
                    wire_cmd("w1", "wait 5000"),
                    wire_cmd("c_after", "click 10 10"),
                ],
            }))
            .unwrap();
        c.pump(T).unwrap();
        assert_eq!(c.queued_len(), 2);

        // Paused label aborts remaining queue cleanly.
        brain
            .send_event(BrainEvent::Label(LabelUpdated {
                label: "Paused".into(),
                detail: None,
            }))
            .unwrap();
        c.pump(T).unwrap();
        assert_eq!(c.queued_len(), 0);
        assert_eq!(c.labels, vec!["Paused"]);

        // Windows Background off_target_window records an unambiguous refusal hint.
        *h.fail_with.borrow_mut() = Some("off_target_window".into());
        let r = run_cmds(
            &mut brain,
            &mut c,
            Some(1),
            vec![wire_cmd("bad_click", "click 10 10")],
        );
        assert_eq!(r[0].error.as_deref(), Some("off_target_window"));
        let hints: Vec<String> = c.refusal_hints().collect();
        assert_eq!(hints.len(), 1);
        assert!(hints[0].starts_with("bad_click: Background pointer input refused"));
    }

    #[test]
    fn frame_guard_latches_on_pid_exit_or_reuse() {
        let (mut c, mut brain, h) = started_session(Mode::DryRun, true, |_| {});
        assert!(c.capture_once().unwrap());
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();
        let _ = brain.recv(T).unwrap().unwrap();

        // Simulate PID reuse (different start time).
        h.alive.borrow_mut().insert(APP.pid, 999);
        assert!(!c.capture_once().unwrap());
        assert!(c.guard_tripped().is_some());

        // Guard stays latched even if PID matches again.
        h.alive.borrow_mut().insert(APP.pid, APP.start_time);
        assert!(!c.capture_once().unwrap());
    }

    #[test]
    fn open_checks_private_target_and_media_round_trips() {
        let (mut c, mut brain, _) = started_session(Mode::DryRun, true, |_| {});
        let res = run_cmds(
            &mut brain,
            &mut c,
            None,
            vec![
                wire_cmd("o1", r#"open "FixtureApp.exe""#),
                wire_cmd("o2", r#"open "Calculator""#),
            ],
        );
        assert!(res[0].ok);
        assert_eq!(
            res[0].observed.as_ref().unwrap().planned.as_deref(),
            Some(&["open".to_string()][..])
        );
        assert_eq!(res[1].error.as_deref(), Some("off_target_app"));

        // Verify binary media header layout (`struct.pack(">BdI", 1, 0.5, 17)`).
        let encoded = encode_media(MediaKind::ScreenFrame, 0.5, 17, b"jpeg");
        assert_eq!(
            &encoded[..13],
            &[1, 0x3f, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17]
        );
        let (kind, ts, seq, payload) = decode_media(&encoded).unwrap();
        assert_eq!(
            (kind, ts, seq, payload),
            (MediaKind::ScreenFrame, 0.5, 17, &b"jpeg"[..])
        );
    }

    #[test]
    fn sha256_and_without_typed_text_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            without_typed_text(r#"type #4 "4111 1111 1111 1111""#),
            "type #4 [typed 19 chars]"
        );
        assert_eq!(
            without_typed_text(r#"{"type": "object"}"#),
            r#"{"type": "object"}"#
        );
        let a = random_nonce_hex().unwrap();
        let b = random_nonce_hex().unwrap();
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
    }

    #[test]
    fn drop_releases_any_remaining_held_inputs() {
        let (transport, mut brain) = mem_pair();
        let (backends, h) = fake_backends(None);
        let mut cfg = ClientConfig::new("freefall-test/0.1");
        cfg.mode = Mode::Drive;
        cfg.drive_consent = true;
        brain.send_event(created_event(None)).unwrap();
        {
            let mut c = Client::new(cfg, transport, backends);
            c.start(Duration::from_secs(1)).unwrap();
            let _ = brain.recv(T).unwrap().unwrap();
            let res = run_cmds(
                &mut brain,
                &mut c,
                None,
                vec![wire_cmd("h", "hold control")],
            );
            assert!(res[0].ok);
            assert_eq!(h.held.borrow().names(), vec!["control"]);
        }
        assert!(h.held.borrow().is_empty(), "Drop must release held keys");
        assert_eq!(
            h.released.borrow().last().unwrap(),
            &vec!["control".to_string()]
        );
    }
}
