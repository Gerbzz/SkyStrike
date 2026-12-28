//! Freefall-derived safety policy, user-priority input arbitration, stale-frame guard,
//! password-manager masking blocklist, and payment/delete action guardrails.
//!
//! Pure-Rust clean-room implementation of Freefall's `Safety.swift`, `PasswordManagers.swift`,
//! and client-side mode/confirmation policy.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::types::AgentMode;

/// Tag placed on every input event synthesized by the agent so the input monitor
/// can distinguish agent input from user input.
pub const FREEFALL_EVENT_TAG: i64 = 0x05C7_D1FE;

/// macOS virtual key code for Escape (`Keys.escapeKeyCode` in FreefallCore).
pub const MACOS_ESCAPE_KEY_CODE: u16 = 53;

/// Windows virtual-key code for Escape (`VK_ESCAPE`).
pub const WINDOWS_ESCAPE_KEY_CODE: u16 = 0x1B;

/// Default Escape key code used by [`InputArbiter`] (matches FreefallCore's `53`).
pub const DEFAULT_ESCAPE_KEY_CODE: u16 = MACOS_ESCAPE_KEY_CODE;

/// Default double-Escape window in seconds.
pub const DEFAULT_KILL_SWITCH_WINDOW_SECS: f64 = 1.0;

/// Default age threshold (milliseconds) after which a changed frame marks a command stale.
pub const DEFAULT_STALE_MS: f64 = 1500.0;

/// Default ring capacity for [`FrameHistory`].
pub const DEFAULT_FRAME_HISTORY_CAPACITY: usize = 64;

/// Default hit radius (pixels) around a target point for [`FrameHistory::is_stale`].
pub const DEFAULT_STALE_RADIUS: i32 = 48;

/// Monotonic session clock in seconds; starts at `0.0` on session creation.
#[derive(Debug, Clone)]
pub struct SessionClock {
    start_instant: Instant,
    start_nanos: u64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Creates a new session clock starting at the current monotonic instant.
    pub fn new() -> Self {
        Self {
            start_instant: Instant::now(),
            start_nanos: 0,
        }
    }

    /// Creates a session clock anchored at an explicit uptime nanosecond epoch
    /// (for comparing external display timestamps against session start).
    pub fn from_start_nanos(start_nanos: u64) -> Self {
        Self {
            start_instant: Instant::now(),
            start_nanos,
        }
    }

    /// Elapsed seconds since this clock was created.
    pub fn now(&self) -> f64 {
        self.start_instant.elapsed().as_secs_f64()
    }

    /// Elapsed milliseconds since session timestamp `t` (in seconds).
    pub fn ms_since(&self, t: f64) -> f64 {
        (self.now() - t) * 1000.0
    }

    /// Converts an uptime timestamp in nanoseconds onto this clock; returns `None`
    /// if the instant precedes `start_nanos`.
    pub fn at_uptime_nanos(&self, uptime_nanos: u64) -> Option<f64> {
        if uptime_nanos >= self.start_nanos {
            Some((uptime_nanos - self.start_nanos) as f64 / 1e9)
        } else {
            None
        }
    }

    /// Converts host ticks (with rational timebase `numer / denom` nanoseconds per tick,
    /// e.g. `mach_timebase_info` or QPC conversion) onto this clock; returns `None` if
    /// `denom == 0` or the instant precedes `start_nanos`.
    pub fn at_host_ticks(&self, host_ticks: u64, numer: u32, denom: u32) -> Option<f64> {
        if denom == 0 {
            return None;
        }
        let nanos = ((host_ticks as f64) * (numer as f64) / (denom as f64)).round();
        if !nanos.is_finite() || nanos < 0.0 {
            return None;
        }
        self.at_uptime_nanos(nanos as u64)
    }
}

/// Pressing Escape twice within `window` seconds stops everything. Pure logic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KillSwitch {
    pub window: f64,
    last_escape: Option<f64>,
    reason: Option<String>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new(DEFAULT_KILL_SWITCH_WINDOW_SECS)
    }
}

impl KillSwitch {
    pub fn new(window: f64) -> Self {
        Self {
            window,
            last_escape: None,
            reason: None,
        }
    }

    pub fn last_escape(&self) -> Option<f64> {
        self.last_escape
    }

    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    pub fn stopped(&self) -> bool {
        self.reason.is_some()
    }

    /// Feed an Escape key-down at time `t` (seconds). Returns `true` if this press
    /// completes a double-Escape within `window` and triggers the stop.
    pub fn on_escape(&mut self, t: f64) -> bool {
        if let Some(last) = self.last_escape {
            let dt = t - last;
            if dt >= 0.0 && dt <= self.window {
                self.trigger("Esc pressed twice");
                self.last_escape = None;
                return true;
            }
        }
        self.last_escape = Some(t);
        false
    }

    /// Latches the kill switch with the first stop reason.
    pub fn trigger(&mut self, why: impl Into<String>) {
        if self.reason.is_none() {
            self.reason = Some(why.into());
        }
    }

    /// Clears the latched stop state and last Escape timestamp.
    pub fn reset(&mut self) {
        self.reason = None;
        self.last_escape = None;
    }
}

/// Kind of observed OS input event reduced to what [`InputArbiter`] needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ObservedInputKind {
    KeyDown,
    KeyUp,
    FlagsChanged,
    MouseDown,
    MouseUp,
    MouseMove,
    MouseDrag,
    Scroll,
}

/// What the listen-only input hook saw, reduced to what [`InputArbiter`] needs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObservedInput {
    pub kind: ObservedInputKind,
    pub key_code: Option<u16>,
    /// OS event user-data tag; the agent tags its own synthesized events with [`FREEFALL_EVENT_TAG`].
    pub user_data: i64,
    pub time: f64,
    /// Pointer location in global points/pixels for mouse events, when known.
    pub x: Option<f64>,
    pub y: Option<f64>,
    /// Device-independent modifier bitmask after a `FlagsChanged` event, when known.
    pub flags: Option<u64>,
}

impl ObservedInput {
    pub fn new(kind: ObservedInputKind, time: f64) -> Self {
        Self {
            kind,
            key_code: None,
            user_data: 0,
            time,
            x: None,
            y: None,
            flags: None,
        }
    }

    pub fn with_key_code(mut self, key_code: u16) -> Self {
        self.key_code = Some(key_code);
        self
    }

    pub fn with_user_data(mut self, user_data: i64) -> Self {
        self.user_data = user_data;
        self
    }

    pub fn with_point(mut self, x: f64, y: f64) -> Self {
        self.x = Some(x);
        self.y = Some(y);
        self
    }

    pub fn with_flags(mut self, flags: u64) -> Self {
        self.flags = Some(flags);
        self
    }

    /// True if this event carries the agent's own [`FREEFALL_EVENT_TAG`].
    pub fn is_ours(&self) -> bool {
        self.user_data == FREEFALL_EVENT_TAG
    }
}

/// How much pointer motion counts as "the user took control" (Settings > Safety).
///
/// Gamepad and assistive pointers (head pointers, joysticks, eye trackers) drift
/// and jitter by themselves, which `Standard` can read as a takeover.
///
/// Only pointer motion changes: a click, key, scroll, or drag by the user interrupts
/// in every tolerance, and Esc twice always stops everything.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointerTolerance {
    /// 2 motion events within 0.25 s.
    Sensitive,
    /// 3 motion events within 0.25 s, any distance.
    #[default]
    Standard,
    /// 3 motion events within 0.5 s travelling at least 48 points in a straight line.
    Assistive,
}

impl PointerTolerance {
    pub const ALL: [Self; 3] = [Self::Sensitive, Self::Standard, Self::Assistive];

    pub fn move_threshold(self) -> usize {
        match self {
            Self::Sensitive => 2,
            Self::Standard | Self::Assistive => 3,
        }
    }

    pub fn move_window(self) -> f64 {
        match self {
            Self::Assistive => 0.5,
            Self::Sensitive | Self::Standard => 0.25,
        }
    }

    pub fn min_travel(self) -> f64 {
        match self {
            Self::Assistive => 48.0,
            Self::Sensitive | Self::Standard => 0.0,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Sensitive => "Sensitive",
            Self::Standard => "Standard",
            Self::Assistive => "Assistive",
        }
    }

    pub fn note(self) -> &'static str {
        match self {
            Self::Sensitive => "The smallest pointer move stops a task.",
            Self::Standard => "A short pointer move stops a task.",
            Self::Assistive => {
                "For gamepad, head and other assistive pointers: drift is ignored, a deliberate move still stops a task."
            }
        }
    }

    /// Effective tolerance for `mode`: the chosen tolerance in Drive and Dry-run,
    /// and `Standard` in Background.
    pub fn effective_for_mode(self, mode: AgentMode) -> Self {
        if mode == AgentMode::Background {
            Self::Standard
        } else {
            self
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sensitive" => Some(Self::Sensitive),
            "standard" => Some(Self::Standard),
            "assistive" => Some(Self::Assistive),
            _ => None,
        }
    }
}

/// Decision returned by [`InputArbiter::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ArbiterDecision {
    Ignore,
    /// User took over while the agent was busy (NACK scope `"user-input"`).
    Interrupt,
    /// Escape pressed twice within the kill-switch window (NACK scope `"escape"`).
    KillAll,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MoveSample {
    time: f64,
    x: Option<f64>,
    y: Option<f64>,
}

/// Decides what user input means for a running agent (user-priority rules).
///
/// - Agent-tagged events are ignored.
/// - Esc twice within 1 s: [`ArbiterDecision::KillAll`].
/// - Any other user key, mouse button, drag, or scroll while busy: [`ArbiterDecision::Interrupt`].
/// - A `FlagsChanged` event whose modifier mask equals the last known mask is ignored
///   (keyboard remappers such as Karabiner-Elements repeat unchanged modifier state on focus switch).
/// - Plain mouse motion interrupts only past `move_threshold` events inside `move_window` seconds,
///   and when `min_travel > 0`, only once straight-line travel from the oldest sample in the window
///   to the newest reaches `min_travel`.
#[derive(Debug, Clone)]
pub struct InputArbiter {
    pub kill_switch: KillSwitch,
    pub move_threshold: usize,
    pub move_window: f64,
    pub min_travel: f64,
    pub escape_key_code: u16,
    moves: Vec<MoveSample>,
    last_user_input: Option<f64>,
    last_flags: u64,
}

impl Default for InputArbiter {
    fn default() -> Self {
        Self::new()
    }
}

impl InputArbiter {
    pub fn new() -> Self {
        Self::with_tolerance(PointerTolerance::Standard)
    }

    pub fn with_tolerance(tolerance: PointerTolerance) -> Self {
        let mut arbiter = Self {
            kill_switch: KillSwitch::default(),
            move_threshold: 3,
            move_window: 0.25,
            min_travel: 0.0,
            escape_key_code: DEFAULT_ESCAPE_KEY_CODE,
            moves: Vec::new(),
            last_user_input: None,
            last_flags: 0,
        };
        arbiter.apply(tolerance);
        arbiter
    }

    /// Configures the Escape key code (e.g. [`WINDOWS_ESCAPE_KEY_CODE`] on Windows).
    pub fn with_escape_key_code(mut self, escape_key_code: u16) -> Self {
        self.escape_key_code = escape_key_code;
        self
    }

    /// Applies the pointer-motion rule of `tolerance` and clears buffered motion samples.
    pub fn apply(&mut self, tolerance: PointerTolerance) {
        self.move_threshold = tolerance.move_threshold();
        self.move_window = tolerance.move_window();
        self.min_travel = tolerance.min_travel();
        self.moves.clear();
    }

    pub fn last_user_input(&self) -> Option<f64> {
        self.last_user_input
    }

    pub fn last_flags(&self) -> u64 {
        self.last_flags
    }

    pub fn observe(&mut self, e: ObservedInput, agent_busy: bool) -> ArbiterDecision {
        if e.is_ours() {
            return ArbiterDecision::Ignore;
        }
        if e.kind == ObservedInputKind::FlagsChanged
            && let Some(f) = e.flags
        {
            let unchanged = f == self.last_flags;
            self.last_flags = f;
            if unchanged {
                return ArbiterDecision::Ignore;
            }
        }
        if e.kind == ObservedInputKind::KeyDown && e.key_code == Some(self.escape_key_code) {
            self.last_user_input = Some(e.time);
            if self.kill_switch.on_escape(e.time) {
                return ArbiterDecision::KillAll;
            }
            return if agent_busy {
                ArbiterDecision::Interrupt
            } else {
                ArbiterDecision::Ignore
            };
        }
        self.last_user_input = Some(e.time);
        if !agent_busy {
            return ArbiterDecision::Ignore;
        }
        match e.kind {
            ObservedInputKind::KeyDown
            | ObservedInputKind::MouseDown
            | ObservedInputKind::Scroll
            | ObservedInputKind::MouseDrag
            | ObservedInputKind::FlagsChanged => ArbiterDecision::Interrupt,
            ObservedInputKind::MouseMove => {
                self.moves.retain(|m| e.time - m.time <= self.move_window);
                self.moves.push(MoveSample {
                    time: e.time,
                    x: e.x,
                    y: e.y,
                });
                if self.moves.len() < self.move_threshold {
                    return ArbiterDecision::Ignore;
                }
                if self.min_travel > 0.0
                    && let (Some(first), Some(bx), Some(by)) = (self.moves.first(), e.x, e.y)
                    && let (Some(ax), Some(ay)) = (first.x, first.y)
                {
                    return if (bx - ax).hypot(by - ay) >= self.min_travel {
                        ArbiterDecision::Interrupt
                    } else {
                        ArbiterDecision::Ignore
                    };
                }
                ArbiterDecision::Interrupt
            }
            ObservedInputKind::KeyUp | ObservedInputKind::MouseUp => ArbiterDecision::Ignore,
        }
    }

    /// Seconds since the last observed user input, or `f64::INFINITY` if none was seen.
    pub fn idle_for(&self, now: f64) -> f64 {
        self.last_user_input.map_or(f64::INFINITY, |t| now - t)
    }
}

/// One recorded frame in [`FrameHistory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameHistoryEntry {
    pub seq: u32,
    pub ts: f64,
    /// Bounding box `[x, y, width, height]` of changes since the previous frame.
    /// `None` means unknown region (assume changed); `Some([])` means heartbeat (no change).
    pub changed_rect: Option<Vec<i32>>,
    /// Individual changed rectangles when known. [`FrameHistory::is_stale`] uses only
    /// `changed_rect` (the enclosing bounding box) so far-apart changes never loosen the guard.
    pub changed_rects: Option<Vec<Vec<i32>>>,
}

/// Stale-target guard: drops a command whose reference frame is older than `stale_ms`
/// when the screen changed in or near the target region since that frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameHistory {
    pub stale_ms: f64,
    pub capacity: usize,
    entries: Vec<FrameHistoryEntry>,
}

impl Default for FrameHistory {
    fn default() -> Self {
        Self::new(DEFAULT_STALE_MS, DEFAULT_FRAME_HISTORY_CAPACITY)
    }
}

impl FrameHistory {
    pub fn new(stale_ms: f64, capacity: usize) -> Self {
        Self {
            stale_ms,
            capacity,
            entries: Vec::new(),
        }
    }

    pub fn entries(&self) -> &[FrameHistoryEntry] {
        &self.entries
    }

    pub fn latest(&self) -> Option<&FrameHistoryEntry> {
        self.entries.last()
    }

    pub fn record(
        &mut self,
        seq: u32,
        ts: f64,
        changed_rect: Option<Vec<i32>>,
        changed_rects: Option<Vec<Vec<i32>>>,
    ) {
        self.entries.push(FrameHistoryEntry {
            seq,
            ts,
            changed_rect,
            changed_rects,
        });
        if self.entries.len() > self.capacity {
            let overflow = self.entries.len() - self.capacity;
            self.entries.drain(0..overflow);
        }
    }

    /// Returns `true` when a command planned against `seq` should be dropped.
    /// When `point` is supplied, only subsequent changes touching a square of half-side
    /// `radius` around `point` mark it stale.
    pub fn is_stale(
        &self,
        seq: Option<u32>,
        now: f64,
        point: Option<(i32, i32)>,
        radius: i32,
    ) -> bool {
        let Some(seq) = seq else {
            return false;
        };
        let Some(base) = self.entries.iter().find(|e| e.seq == seq) else {
            return false;
        };
        if (now - base.ts) * 1000.0 <= self.stale_ms {
            return false;
        }
        let mut saw_later = false;
        for e in self.entries.iter().filter(|e| e.seq > seq) {
            saw_later = true;
            let Some((px, py)) = point else {
                return true;
            };
            let Some(r) = e.changed_rect.as_deref() else {
                return true;
            };
            if r.is_empty() {
                continue;
            }
            if r.len() != 4 {
                return true;
            }
            let (px, py, rad) = (i64::from(px), i64::from(py), i64::from(radius));
            let (rx, ry, rw, rh) = (
                i64::from(r[0]),
                i64::from(r[1]),
                i64::from(r[2]),
                i64::from(r[3]),
            );
            let hit =
                px + rad >= rx && px - rad <= rx + rw && py + rad >= ry && py - rad <= ry + rh;
            if hit {
                return true;
            }
        }
        if !saw_later {
            return false;
        }
        false
    }
}

/// Axis-aligned rectangle in global screen points/pixels (origin at top-left).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ScreenRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn min_x(self) -> f64 {
        self.x
    }

    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    pub fn min_y(self) -> f64 {
        self.y
    }

    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    pub fn is_empty(self) -> bool {
        !self.width.is_finite()
            || !self.height.is_finite()
            || !self.x.is_finite()
            || !self.y.is_finite()
            || self.width <= 0.0
            || self.height <= 0.0
    }

    pub fn area(self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.width * self.height
        }
    }

    /// Returns the non-empty intersection of `self` and `other`, or `None` if disjoint.
    pub fn intersection(self, other: Self) -> Option<Self> {
        if self.is_empty() || other.is_empty() {
            return None;
        }
        let min_x = self.min_x().max(other.min_x());
        let min_y = self.min_y().max(other.min_y());
        let max_x = self.max_x().min(other.max_x());
        let max_y = self.max_y().min(other.max_y());
        if max_x > min_x && max_y > min_y {
            Some(Self::new(min_x, min_y, max_x - min_x, max_y - min_y))
        } else {
            None
        }
    }
}

/// Front-to-back window metadata used to compute visible password-manager mask regions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedWindow {
    pub owner_pid: i32,
    pub owner_name: Option<String>,
    pub title: Option<String>,
    pub bounds: ScreenRect,
    pub is_onscreen: bool,
    pub layer: i32,
    pub alpha: f64,
    pub sharing_state: i32,
}

impl ObservedWindow {
    /// Creates an on-screen window entry with default non-occluding layer/alpha/sharing values
    /// (matching `CGWindowList` entries where optional keys are absent).
    pub fn new(
        owner_pid: i32,
        owner_name: impl Into<String>,
        title: impl Into<String>,
        bounds: ScreenRect,
    ) -> Self {
        Self {
            owner_pid,
            owner_name: Some(owner_name.into()),
            title: Some(title.into()),
            bounds,
            is_onscreen: true,
            layer: -1,
            alpha: 0.0,
            sharing_state: 0,
        }
    }

    /// Marks this window as a normal, fully opaque, capture-shared front window (layer 0).
    pub fn as_opaque_front(mut self) -> Self {
        self.layer = 0;
        self.alpha = 1.0;
        self.sharing_state = 1;
        self
    }

    pub fn with_onscreen(mut self, is_onscreen: bool) -> Self {
        self.is_onscreen = is_onscreen;
        self
    }

    pub fn with_layer(mut self, layer: i32) -> Self {
        self.layer = layer;
        self
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_sharing_state(mut self, sharing_state: i32) -> Self {
        self.sharing_state = sharing_state;
        self
    }
}

/// Password managers and system password windows whose surfaces must be masked out
/// of every captured frame before encoding and blocked from agent interaction.
pub struct PasswordManagers;

impl PasswordManagers {
    /// Known password-manager and OS credential-prompt bundle identifiers.
    pub const BUNDLE_IDS: &'static [&'static str] = &[
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword-osx",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.dashlane.dashlanephonefinal",
        "com.dashlane.Dashlane",
        "com.lastpass.LastPass",
        "me.proton.pass.electron",
        "ch.protonmail.pass",
        // System: Keychain Access, the Passwords app, password and Touch ID prompts.
        "com.apple.keychainaccess",
        "com.apple.Passwords",
        "com.apple.SecurityAgent",
    ];

    /// Squashed (lowercase alphanumeric) app-name prefixes.
    pub const APP_NAME_PREFIXES: &'static [&'static str] = &[
        "1password",
        "bitwarden",
        "keepassxc",
        "keepass",
        "dashlane",
        "lastpass",
        "protonpass",
        "keychainaccess",
    ];

    /// Windows password-manager and credential-prompt process executables (lowercased).
    pub const WINDOWS_PROCESS_NAMES: &'static [&'static str] = &[
        "1password.exe",
        "bitwarden.exe",
        "keepassxc.exe",
        "keepass.exe",
        "dashlane.exe",
        "lastpass.exe",
        "protonpass.exe",
        "credentialuibroker.exe",
    ];

    /// System Settings bundle ID (matched only when the window title squashes to `"passwords"`).
    pub const SETTINGS_BUNDLE_ID: &'static str = "com.apple.systempreferences";

    /// Keeps only lowercase alphanumeric Unicode characters.
    pub fn squash(s: &str) -> String {
        s.chars()
            .flat_map(char::to_lowercase)
            .filter(|c| c.is_alphanumeric())
            .collect()
    }

    /// Returns `true` if a window belongs to a known password manager or OS password surface.
    pub fn matches(bundle_id: Option<&str>, app_name: Option<&str>, title: Option<&str>) -> bool {
        if let Some(b) = bundle_id {
            if Self::BUNDLE_IDS.contains(&b) {
                return true;
            }
            if b == Self::SETTINGS_BUNDLE_ID
                && let Some(t) = title
                && Self::squash(t) == "passwords"
            {
                return true;
            }
        }
        let name = Self::squash(app_name.unwrap_or(""));
        if name == "passwords" {
            return true;
        }
        !name.is_empty() && Self::APP_NAME_PREFIXES.iter().any(|p| name.starts_with(p))
    }

    /// Returns `true` if a Windows process executable name (e.g. `"1Password.exe"` or
    /// `"C:\\Program Files\\KeePassXC\\KeePassXC.exe"`) matches a known password manager
    /// or Windows Credential UI broker.
    pub fn matches_windows_process(process_name: &str) -> bool {
        let base = process_name
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(process_name)
            .trim()
            .to_ascii_lowercase();
        if Self::WINDOWS_PROCESS_NAMES.contains(&base.as_str()) {
            return true;
        }
        let stem = base.strip_suffix(".exe").unwrap_or(&base);
        Self::matches(None, Some(stem), None)
    }

    /// Computes the visible parts of on-screen password-manager windows from a
    /// front-to-back window list.
    ///
    /// A window in front covers a vault only when it is a normal window (`layer == 0`),
    /// fully opaque (`alpha >= 1.0`), shared with capture (`sharing_state != 0`), and
    /// not this app's own (`owner_pid != my_pid`). In Private mode (`captured_pid = Some(pid)`),
    /// only windows belonging to `pid` cover `pid`'s vaults because other apps are excluded
    /// from the capture.
    pub fn rects<F>(
        windows: &[ObservedWindow],
        my_pid: i32,
        captured_pid: Option<i32>,
        mut bundle_of: F,
    ) -> Vec<ScreenRect>
    where
        F: FnMut(i32) -> Option<String>,
    {
        let mut out = Vec::new();
        let mut above = Vec::new();
        let mut above_target = Vec::new();

        for w in windows {
            if !w.is_onscreen || w.bounds.is_empty() {
                continue;
            }
            let bundle = bundle_of(w.owner_pid);
            if Self::matches(
                bundle.as_deref(),
                w.owner_name.as_deref(),
                w.title.as_deref(),
            ) {
                let occluders = if captured_pid == Some(w.owner_pid) {
                    &above_target
                } else {
                    &above
                };
                out.extend(Self::visible_parts(w.bounds, occluders));
            }
            if w.layer == 0 && w.alpha >= 1.0 && w.sharing_state != 0 && w.owner_pid != my_pid {
                above.push(w.bounds);
                if captured_pid == Some(w.owner_pid) {
                    above_target.push(w.bounds);
                }
            }
        }
        out
    }

    /// Returns `rect` minus every rectangle in `above`, as non-overlapping rectangles.
    pub fn visible_parts(rect: ScreenRect, above: &[ScreenRect]) -> Vec<ScreenRect> {
        if rect.is_empty() {
            return Vec::new();
        }
        let mut parts = vec![rect];
        for &hole in above {
            let mut next = Vec::with_capacity(parts.len());
            for p in parts {
                let Some(h) = p.intersection(hole) else {
                    next.push(p);
                    continue;
                };
                if h.min_y() > p.min_y() {
                    next.push(ScreenRect::new(
                        p.min_x(),
                        p.min_y(),
                        p.width,
                        h.min_y() - p.min_y(),
                    ));
                }
                if h.max_y() < p.max_y() {
                    next.push(ScreenRect::new(
                        p.min_x(),
                        h.max_y(),
                        p.width,
                        p.max_y() - h.max_y(),
                    ));
                }
                if h.min_x() > p.min_x() {
                    next.push(ScreenRect::new(
                        p.min_x(),
                        h.min_y(),
                        h.min_x() - p.min_x(),
                        h.height,
                    ));
                }
                if h.max_x() < p.max_x() {
                    next.push(ScreenRect::new(
                        h.max_x(),
                        h.min_y(),
                        p.max_x() - h.max_x(),
                        h.height,
                    ));
                }
            }
            parts = next;
        }
        parts
    }
}

/// Default policy for a headless client when answering `confirm.request`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmPolicy {
    /// Fail closed: deny confirmation requests when no interactive UI is present.
    #[default]
    Deny,
    Approve,
}

/// Checks whether a command with `cmd_mode` may execute in `session_mode`.
/// Returns `Err(reason)` with the protocol `bad_command` / `no_target_app` error string.
pub fn check_mode(
    session_mode: AgentMode,
    cmd_mode: Option<AgentMode>,
    drive_consent: bool,
    bound: bool,
) -> Result<(), String> {
    if let Some(m) = cmd_mode
        && m != session_mode
    {
        return Err(format!(
            "bad_command: mode {} in a {} session",
            mode_wire_name(m),
            mode_wire_name(session_mode)
        ));
    }
    match session_mode {
        AgentMode::DryRun => Ok(()),
        AgentMode::Guide => Err("bad_command: guide mode never acts".into()),
        AgentMode::Background if !bound => Err("no_target_app".into()),
        AgentMode::Background => Ok(()),
        AgentMode::Drive if !drive_consent => Err("bad_command: drive needs consent".into()),
        AgentMode::Drive => Ok(()),
    }
}

fn mode_wire_name(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "dry-run",
        AgentMode::Background => "background",
        AgentMode::Drive => "drive",
        AgentMode::Guide => "guide",
    }
}

/// Action sensitivity tier for Freefall's confirmation and guardrail policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensitiveActionTier {
    /// Routine navigation/editing that may proceed without extra confirmation.
    Safe,
    /// Action that requires confirmation when confirmations are enabled (or always for window/app close).
    Confirmable,
    /// Irreversible payment, deletion, or credential action; always requires explicit confirmation.
    Irreversible,
    /// Hard-blocked surface (e.g. password manager vault or OS credential prompt).
    Blocked,
}

/// Category explaining why a guardrail matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailCategory {
    None,
    Payment,
    Deletion,
    AccountOrCredential,
    SendOrPublish,
    WindowOrAppClose,
    PasswordManager,
}

/// Result of classifying a target control/action against Freefall's safety guardrails.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardrailAssessment {
    pub tier: SensitiveActionTier,
    pub category: GuardrailCategory,
    pub reason: String,
}

impl GuardrailAssessment {
    pub fn requires_confirmation(&self) -> bool {
        matches!(
            self.tier,
            SensitiveActionTier::Confirmable | SensitiveActionTier::Irreversible
        )
    }

    pub fn is_blocked(&self) -> bool {
        self.tier == SensitiveActionTier::Blocked
    }
}

/// Normalizes a UI label for guardrail word matching (strips Windows `&` mnemonics and
/// invisible characters, splits camelCase and underscores into space-separated lowercase words).
fn normalize_guardrail_words(label: &str) -> Vec<String> {
    let mut normalized = String::with_capacity(label.len());
    let mut prev_lower = false;
    for ch in label
        .chars()
        .filter(|c| !matches!(c, '&' | '\u{200b}' | '\u{00ad}'))
    {
        if prev_lower && ch.is_ascii_uppercase() {
            normalized.push(' ');
        }
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                normalized.push(lc);
            }
        } else {
            normalized.push(' ');
        }
        prev_lower = ch.is_ascii_lowercase();
    }
    normalized
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect()
}

fn contains_phrase(words: &[String], phrase: &[&str]) -> bool {
    if phrase.is_empty() || words.len() < phrase.len() {
        return false;
    }
    words
        .windows(phrase.len())
        .any(|w| w.iter().zip(phrase).all(|(a, b)| a == b))
}

/// Evaluates a target action label and optional window metadata against Freefall's
/// password-manager blocklist, payment/delete guardrails, and confirmation toggle.
///
/// When `confirmations_enabled` is `false`, routine `SendOrPublish` prompts are relaxed
/// to [`SensitiveActionTier::Safe`], while password-manager blocks, irreversible
/// payment/deletion/credential actions, and app-quit / window-or-tab close guardrails
/// remain enforced.
pub fn classify_sensitive_action(
    label: &str,
    bundle_id: Option<&str>,
    app_name: Option<&str>,
    window_title: Option<&str>,
    confirmations_enabled: bool,
) -> GuardrailAssessment {
    if PasswordManagers::matches(bundle_id, app_name, window_title) {
        return GuardrailAssessment {
            tier: SensitiveActionTier::Blocked,
            category: GuardrailCategory::PasswordManager,
            reason: "Password manager or OS credential surface is blocked".into(),
        };
    }

    let words = normalize_guardrail_words(label);

    const PAYMENT_PHRASES: &[&[&str]] = &[
        &["place", "order"],
        &["buy", "now"],
        &["complete", "purchase"],
        &["confirm", "payment"],
        &["authorize", "payment"],
        &["pay"],
        &["payment"],
        &["checkout"],
        &["purchase"],
        &["buy"],
        &["transfer"],
        &["wire"],
        &["subscribe"],
    ];
    if PAYMENT_PHRASES.iter().any(|p| contains_phrase(&words, p)) {
        return GuardrailAssessment {
            tier: SensitiveActionTier::Irreversible,
            category: GuardrailCategory::Payment,
            reason: format!("Payment or financial action requires confirmation: {label}"),
        };
    }

    const DELETE_PHRASES: &[&[&str]] = &[
        &["empty", "trash"],
        &["empty", "recycle", "bin"],
        &["permanently", "delete"],
        &["delete"],
        &["remove"],
        &["erase"],
        &["wipe"],
        &["destroy"],
        &["format"],
    ];
    if DELETE_PHRASES.iter().any(|p| contains_phrase(&words, p)) {
        return GuardrailAssessment {
            tier: SensitiveActionTier::Irreversible,
            category: GuardrailCategory::Deletion,
            reason: format!("Destructive deletion action requires confirmation: {label}"),
        };
    }

    const CREDENTIAL_PHRASES: &[&[&str]] = &[
        &["api", "key"],
        &["secret", "key"],
        &["sign", "out"],
        &["log", "out"],
        &["password"],
        &["passkey"],
        &["revoke"],
        &["authorize"],
    ];
    if CREDENTIAL_PHRASES
        .iter()
        .any(|p| contains_phrase(&words, p))
    {
        return GuardrailAssessment {
            tier: SensitiveActionTier::Irreversible,
            category: GuardrailCategory::AccountOrCredential,
            reason: format!("Credential or authorization action requires confirmation: {label}"),
        };
    }

    const CLOSE_PHRASES: &[&[&str]] = &[
        &["close", "window"],
        &["close", "tab"],
        &["quit"],
        &["exit"],
        &["shut", "down"],
        &["shutdown"],
        &["restart"],
    ];
    if CLOSE_PHRASES.iter().any(|p| contains_phrase(&words, p)) {
        return GuardrailAssessment {
            tier: SensitiveActionTier::Confirmable,
            category: GuardrailCategory::WindowOrAppClose,
            reason: format!(
                "Quitting an app or closing a window/tab requires confirmation: {label}"
            ),
        };
    }

    const SEND_PHRASES: &[&[&str]] = &[&["send"], &["publish"], &["submit"], &["post"]];
    if SEND_PHRASES.iter().any(|p| contains_phrase(&words, p)) {
        if confirmations_enabled {
            return GuardrailAssessment {
                tier: SensitiveActionTier::Confirmable,
                category: GuardrailCategory::SendOrPublish,
                reason: format!("External send/submit action requires confirmation: {label}"),
            };
        }
        return GuardrailAssessment {
            tier: SensitiveActionTier::Safe,
            category: GuardrailCategory::SendOrPublish,
            reason: "Confirmations disabled for non-destructive send/submit".into(),
        };
    }

    GuardrailAssessment {
        tier: SensitiveActionTier::Safe,
        category: GuardrailCategory::None,
        reason: "Routine action".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(arbiter: &mut InputArbiter, events: &[(ObservedInput, bool)]) -> Vec<ArbiterDecision> {
        events
            .iter()
            .map(|&(e, busy)| arbiter.observe(e, busy))
            .collect()
    }

    fn drift(
        arbiter: &mut InputArbiter,
        events: usize,
        span: f64,
        travel: f64,
        start: f64,
    ) -> ArbiterDecision {
        let mut last = ArbiterDecision::Ignore;
        for i in 0..events {
            let k = if events > 1 {
                i as f64 / (events - 1) as f64
            } else {
                0.0
            };
            let ev = ObservedInput::new(ObservedInputKind::MouseMove, start + span * k)
                .with_point(500.0 + travel * k, 300.0);
            last = arbiter.observe(ev, true);
        }
        last
    }

    #[test]
    fn session_clock_places_uptime_and_host_ticks_on_own_clock() {
        let start = 10_000_000_000u64;
        let clock = SessionClock::from_start_nanos(start);
        assert_eq!(clock.at_uptime_nanos(start + 1_500_000_000), Some(1.5));
        assert_eq!(clock.at_uptime_nanos(start - 1), None);
        // 24 MHz host tick rate -> numer = 125, denom = 3 (41.666... ns/tick)
        assert_eq!(clock.at_host_ticks(240_000_000, 125, 3), Some(0.0));
        assert_eq!(clock.at_host_ticks(276_000_000, 125, 3), Some(1.5));
        assert_eq!(clock.at_host_ticks(100, 1, 0), None);
    }

    #[test]
    fn escape_twice_within_one_second() {
        let mut k = KillSwitch::default();
        assert!(!k.on_escape(1.0));
        assert!(k.on_escape(1.8));
        assert!(k.stopped());
        assert_eq!(k.reason(), Some("Esc pressed twice"));

        let mut k2 = KillSwitch::default();
        assert!(!k2.on_escape(1.0));
        assert!(!k2.on_escape(2.5));
        assert!(!k2.stopped());

        k.reset();
        assert!(!k.stopped());
        assert_eq!(k.last_escape(), None);
    }

    #[test]
    fn arbiter_ignores_own_tagged_events() {
        let mut a = InputArbiter::new();
        let ev = ObservedInput::new(ObservedInputKind::MouseDown, 1.0)
            .with_user_data(FREEFALL_EVENT_TAG);
        assert_eq!(a.observe(ev, true), ArbiterDecision::Ignore);
        assert_eq!(a.last_user_input(), None);
    }

    #[test]
    fn arbiter_interrupts_on_user_input_only_when_busy() {
        let mut a = InputArbiter::new();
        let d = run(
            &mut a,
            &[
                (
                    ObservedInput::new(ObservedInputKind::KeyDown, 1.0).with_key_code(0),
                    false,
                ),
                (
                    ObservedInput::new(ObservedInputKind::KeyDown, 2.0).with_key_code(0),
                    true,
                ),
                (ObservedInput::new(ObservedInputKind::MouseDown, 3.0), true),
                (ObservedInput::new(ObservedInputKind::Scroll, 4.0), true),
                (
                    ObservedInput::new(ObservedInputKind::KeyUp, 5.0).with_key_code(0),
                    true,
                ),
            ],
        );
        assert_eq!(
            d,
            vec![
                ArbiterDecision::Ignore,
                ArbiterDecision::Interrupt,
                ArbiterDecision::Interrupt,
                ArbiterDecision::Interrupt,
                ArbiterDecision::Ignore,
            ]
        );
        assert_eq!(a.idle_for(6.0), 1.0);
    }

    #[test]
    fn flags_changed_without_state_change_does_not_interrupt() {
        let shift: u64 = 0x20000;
        let mut a = InputArbiter::new();
        let d = run(
            &mut a,
            &[
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 1.0).with_flags(0),
                    true,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 1.1).with_flags(0),
                    true,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 2.0).with_flags(shift),
                    false,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 3.0).with_flags(shift),
                    true,
                ),
            ],
        );
        assert_eq!(
            d,
            vec![
                ArbiterDecision::Ignore,
                ArbiterDecision::Ignore,
                ArbiterDecision::Ignore,
                ArbiterDecision::Ignore,
            ]
        );
        assert_eq!(a.idle_for(3.0), 1.0);
        assert_eq!(
            a.observe(
                ObservedInput::new(ObservedInputKind::KeyDown, 4.0).with_key_code(0),
                true
            ),
            ArbiterDecision::Interrupt
        );
    }

    #[test]
    fn real_modifier_press_or_release_still_takes_over() {
        let shift: u64 = 0x20000;
        let command: u64 = 0x100000;
        let mut a = InputArbiter::new();
        let d = run(
            &mut a,
            &[
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 1.0).with_flags(shift),
                    true,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 2.0)
                        .with_flags(shift | command),
                    true,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 3.0).with_flags(shift),
                    true,
                ),
                (
                    ObservedInput::new(ObservedInputKind::FlagsChanged, 4.0).with_flags(0),
                    true,
                ),
            ],
        );
        assert_eq!(
            d,
            vec![
                ArbiterDecision::Interrupt,
                ArbiterDecision::Interrupt,
                ArbiterDecision::Interrupt,
                ArbiterDecision::Interrupt,
            ]
        );
    }

    #[test]
    fn own_tagged_modifier_events_do_not_move_known_state() {
        let command: u64 = 0x100000;
        let mut a = InputArbiter::new();
        assert_eq!(
            a.observe(
                ObservedInput::new(ObservedInputKind::FlagsChanged, 1.0)
                    .with_user_data(FREEFALL_EVENT_TAG)
                    .with_flags(command),
                true
            ),
            ArbiterDecision::Ignore
        );
        assert_eq!(a.last_flags(), 0);
        assert_eq!(
            a.observe(
                ObservedInput::new(ObservedInputKind::FlagsChanged, 2.0).with_flags(0),
                true
            ),
            ArbiterDecision::Ignore
        );
        assert_eq!(
            a.observe(
                ObservedInput::new(ObservedInputKind::FlagsChanged, 3.0).with_flags(command),
                true
            ),
            ArbiterDecision::Interrupt
        );
    }

    #[test]
    fn flags_changed_without_known_state_still_interrupts() {
        let mut a = InputArbiter::new();
        assert_eq!(
            a.observe(
                ObservedInput::new(ObservedInputKind::FlagsChanged, 1.0),
                true
            ),
            ArbiterDecision::Interrupt
        );
    }

    #[test]
    fn small_mouse_jitter_does_not_interrupt() {
        let mut a = InputArbiter::new();
        let d = run(
            &mut a,
            &[
                (ObservedInput::new(ObservedInputKind::MouseMove, 1.0), true),
                (ObservedInput::new(ObservedInputKind::MouseMove, 1.5), true),
                (ObservedInput::new(ObservedInputKind::MouseMove, 1.55), true),
                (ObservedInput::new(ObservedInputKind::MouseMove, 1.6), true),
            ],
        );
        assert_eq!(
            d,
            vec![
                ArbiterDecision::Ignore,
                ArbiterDecision::Ignore,
                ArbiterDecision::Ignore,
                ArbiterDecision::Interrupt,
            ]
        );
    }

    #[test]
    fn escape_twice_kills_even_when_idle() {
        let mut a = InputArbiter::new();
        let esc = DEFAULT_ESCAPE_KEY_CODE;
        let d = run(
            &mut a,
            &[
                (
                    ObservedInput::new(ObservedInputKind::KeyDown, 1.0).with_key_code(esc),
                    false,
                ),
                (
                    ObservedInput::new(ObservedInputKind::KeyDown, 1.4).with_key_code(esc),
                    false,
                ),
            ],
        );
        assert_eq!(d, vec![ArbiterDecision::Ignore, ArbiterDecision::KillAll]);
    }

    #[test]
    fn pointer_tolerance_standard_sensitive_and_assistive() {
        let mut a = InputArbiter::with_tolerance(PointerTolerance::Standard);
        assert_eq!(drift(&mut a, 2, 0.2, 500.0, 10.0), ArbiterDecision::Ignore);
        a = InputArbiter::with_tolerance(PointerTolerance::Standard);
        assert_eq!(drift(&mut a, 3, 0.2, 0.0, 10.0), ArbiterDecision::Interrupt);
        a = InputArbiter::with_tolerance(PointerTolerance::Standard);
        assert_eq!(drift(&mut a, 3, 0.26, 100.0, 10.0), ArbiterDecision::Ignore);

        a = InputArbiter::with_tolerance(PointerTolerance::Sensitive);
        assert_eq!(drift(&mut a, 1, 0.0, 0.0, 10.0), ArbiterDecision::Ignore);
        a = InputArbiter::with_tolerance(PointerTolerance::Sensitive);
        assert_eq!(drift(&mut a, 2, 0.2, 0.0, 10.0), ArbiterDecision::Interrupt);
        a = InputArbiter::with_tolerance(PointerTolerance::Sensitive);
        assert_eq!(drift(&mut a, 2, 0.26, 50.0, 10.0), ArbiterDecision::Ignore);

        a = InputArbiter::with_tolerance(PointerTolerance::Assistive);
        assert_eq!(drift(&mut a, 20, 0.45, 47.9, 10.0), ArbiterDecision::Ignore);
        a = InputArbiter::with_tolerance(PointerTolerance::Assistive);
        assert_eq!(
            drift(&mut a, 20, 0.45, 48.1, 10.0),
            ArbiterDecision::Interrupt
        );
        // Jitter in place never stops a task.
        a = InputArbiter::with_tolerance(PointerTolerance::Assistive);
        for i in 0..200 {
            let wobble = if i % 2 == 0 { 10.0 } else { -10.0 };
            let ev = ObservedInput::new(ObservedInputKind::MouseMove, i as f64 * 0.02)
                .with_point(400.0 + wobble, 300.0 - wobble);
            assert_ne!(a.observe(ev, true), ArbiterDecision::Interrupt);
        }
        // Background always uses Standard.
        for t in PointerTolerance::ALL {
            assert_eq!(
                t.effective_for_mode(AgentMode::Background),
                PointerTolerance::Standard
            );
            assert_eq!(t.effective_for_mode(AgentMode::Drive), t);
            assert_eq!(t.effective_for_mode(AgentMode::DryRun), t);
        }
    }

    #[test]
    fn frame_history_stale_targets_and_heartbeats() {
        let mut h = FrameHistory::new(1500.0, 64);
        h.record(1, 0.0, None, None);
        h.record(2, 1.0, Some(vec![0, 0, 100, 100]), None);
        assert!(!h.is_stale(Some(1), 1.0, None, 48));
        assert!(h.is_stale(Some(1), 2.0, None, 48));
        assert!(!h.is_stale(Some(1), 2.0, Some((900, 700)), 48));
        assert!(h.is_stale(Some(1), 2.0, Some((120, 120)), 48));
        assert!(!h.is_stale(Some(2), 9.0, None, 48));
        assert!(!h.is_stale(Some(99), 9.0, None, 48));
        assert!(!h.is_stale(None, 9.0, None, 48));

        let mut hb = FrameHistory::new(1500.0, 64);
        hb.record(1, 0.0, Some(vec![0, 0, 872, 576]), None);
        hb.record(2, 1.0, Some(vec![]), None);
        hb.record(3, 2.0, Some(vec![]), None);
        assert!(!hb.is_stale(Some(1), 3.0, Some((100, 100)), 48));
        hb.record(4, 2.5, None, None);
        assert!(hb.is_stale(Some(1), 3.0, Some((100, 100)), 48));
    }

    #[test]
    fn password_managers_match_by_bundle_id_name_and_windows_process() {
        for (bundle, name) in [
            ("com.1password.1password", "FixtureApp"),
            ("com.bitwarden.desktop", "FixtureApp"),
            ("org.keepassxc.keepassxc", "FixtureApp"),
            ("com.apple.keychainaccess", "FixtureApp"),
            ("com.apple.Passwords", "FixtureApp"),
            ("com.apple.SecurityAgent", "FixtureApp"),
            ("ai.freefall.fixture", "1Password 7"),
            ("ai.freefall.fixture", "Dashlane"),
            ("ai.freefall.fixture", "LastPass"),
            ("ai.freefall.fixture", "Proton Pass"),
            ("ai.freefall.fixture", "KeePassXC"),
            ("ai.freefall.fixture", "Keychain Access"),
            ("ai.freefall.fixture", "Passwords"),
        ] {
            assert!(
                PasswordManagers::matches(Some(bundle), Some(name), Some("FixtureApp")),
                "expected match for {bundle} / {name}"
            );
        }
        assert!(PasswordManagers::matches(
            Some("com.apple.systempreferences"),
            Some("System Settings"),
            Some("Passwords")
        ));
        assert!(!PasswordManagers::matches(
            Some("com.apple.systempreferences"),
            Some("System Settings"),
            Some("Wi-Fi")
        ));
        assert!(!PasswordManagers::matches(
            Some("ai.freefall.fixture"),
            Some("FixtureApp"),
            Some("Bitwarden")
        ));
        assert!(!PasswordManagers::matches(None, None, None));

        assert!(PasswordManagers::matches_windows_process("1Password.exe"));
        assert!(PasswordManagers::matches_windows_process(
            r"C:\Windows\System32\CredentialUIBroker.exe"
        ));
        assert!(!PasswordManagers::matches_windows_process("notepad.exe"));
    }

    #[test]
    fn password_manager_rects_respect_occlusion_and_private_mode() {
        let vault = ScreenRect::new(0.0, 0.0, 400.0, 300.0);
        let windows = vec![
            ObservedWindow::new(99, "Freefall", "", ScreenRect::new(0.0, 0.0, 100.0, 100.0))
                .as_opaque_front(),
            ObservedWindow::new(12, "App", "", ScreenRect::new(0.0, 200.0, 100.0, 100.0))
                .as_opaque_front()
                .with_alpha(0.5),
            ObservedWindow::new(13, "App", "", ScreenRect::new(100.0, 0.0, 50.0, 50.0))
                .as_opaque_front()
                .with_sharing_state(0),
            ObservedWindow::new(
                10,
                "FixtureApp",
                "",
                ScreenRect::new(200.0, 0.0, 600.0, 400.0),
            )
            .as_opaque_front(),
            ObservedWindow::new(11, "FixtureApp", "Vault", vault),
        ];
        let bundle_of = |pid: i32| match pid {
            11 => Some("com.1password.1password".to_string()),
            _ => None,
        };
        assert_eq!(
            PasswordManagers::rects(&windows, 99, None, bundle_of),
            vec![ScreenRect::new(0.0, 0.0, 200.0, 300.0)]
        );
        // Private mode capturing pid 11: other apps' windows do not carve pid 11's vault.
        assert_eq!(
            PasswordManagers::rects(&windows, 99, Some(11), bundle_of),
            vec![vault]
        );
    }

    #[test]
    fn visible_parts_carves_center_hole() {
        let r = ScreenRect::new(0.0, 0.0, 100.0, 100.0);
        let hole = ScreenRect::new(40.0, 40.0, 20.0, 20.0);
        let parts = PasswordManagers::visible_parts(r, &[hole]);
        let area: f64 = parts.iter().map(|p| p.area()).sum();
        assert_eq!(area, 100.0 * 100.0 - 20.0 * 20.0);
        assert!(parts.iter().all(|p| p.intersection(hole).is_none()));
    }

    #[test]
    fn check_mode_and_confirm_policy() {
        assert_eq!(ConfirmPolicy::default(), ConfirmPolicy::Deny);
        assert!(check_mode(AgentMode::DryRun, Some(AgentMode::DryRun), false, false).is_ok());
        assert!(check_mode(AgentMode::DryRun, Some(AgentMode::Drive), true, true).is_err());
        assert_eq!(
            check_mode(AgentMode::Background, None, false, false),
            Err("no_target_app".into())
        );
        assert!(check_mode(AgentMode::Drive, None, false, true).is_err());
        assert!(check_mode(AgentMode::Drive, None, true, false).is_ok());
        assert!(check_mode(AgentMode::Guide, None, true, true).is_err());
    }

    #[test]
    fn sensitive_action_guardrails_classify_payment_delete_close_and_vault() {
        let vault = classify_sensitive_action(
            "Copy",
            Some("com.1password.1password"),
            Some("1Password"),
            Some("Vault"),
            false,
        );
        assert_eq!(vault.tier, SensitiveActionTier::Blocked);
        assert_eq!(vault.category, GuardrailCategory::PasswordManager);

        let pay = classify_sensitive_action("&Place Order", None, Some("Browser"), None, false);
        assert_eq!(pay.tier, SensitiveActionTier::Irreversible);
        assert_eq!(pay.category, GuardrailCategory::Payment);
        assert!(pay.requires_confirmation());

        let del = classify_sensitive_action("permanentlyDeleteFile", None, None, None, false);
        assert_eq!(del.tier, SensitiveActionTier::Irreversible);
        assert_eq!(del.category, GuardrailCategory::Deletion);

        let close = classify_sensitive_action("Close Tab", None, Some("Browser"), None, false);
        assert_eq!(close.tier, SensitiveActionTier::Confirmable);
        assert_eq!(close.category, GuardrailCategory::WindowOrAppClose);

        let send_on = classify_sensitive_action("Send", None, Some("Mail"), None, true);
        assert_eq!(send_on.tier, SensitiveActionTier::Confirmable);
        let send_off = classify_sensitive_action("Send", None, Some("Mail"), None, false);
        assert_eq!(send_off.tier, SensitiveActionTier::Safe);

        let routine = classify_sensitive_action("Open Settings", None, Some("Browser"), None, true);
        assert_eq!(routine.tier, SensitiveActionTier::Safe);
    }
}
