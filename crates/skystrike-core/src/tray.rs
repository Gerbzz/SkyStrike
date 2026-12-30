//! OS-agnostic system tray contracts, [`ShowPlace`] auto-fallback, monotonic
//! non-toggle menu command IDs, UTF-16 surrogate-safe tooltip formatting,
//! [`OwnWindows`] exclusion tracking, and [`TrayIndicator::NeedsAttention`]
//! privacy signaling.
//!
//! Pure-Rust kernel primitives with zero `unsafe` and zero async-runtime
//! coupling so both synchronous Win32 message loops (`skystrike-win`) and
//! `tokio`-backed UI loops (`skystrike-ui`) share one exact state machine.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum UTF-16 code units (including NUL terminator) in Win32 `NOTIFYICONDATAW::szTip`.
pub const WIN32_NOTIFYICON_TIP_LEN: usize = 128;

/// Errors returned by [`TrayHost`] implementations.
#[derive(Debug, Error)]
pub enum TrayError {
    #[error("system tray host is unavailable: {0}")]
    Unavailable(String),
    #[error("system tray operation failed: {0}")]
    Io(String),
    #[error("system tray host has been shut down")]
    Closed,
}

/// Where SkyStrike presents its primary operator controls.
///
/// Backed by [`TrayAvailability`] auto-fallback so selecting [`ShowPlace::Bar`]
/// never strands the operator if Explorer / the desktop notification area dies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShowPlace {
    /// System tray / menu bar icon only (HUD hidden while tray is available).
    Bar,
    /// Floating desktop HUD / dock only.
    Dock,
    /// Both system tray icon and floating desktop HUD / dock.
    #[default]
    Both,
}

/// Live reachability of the OS notification area / tray icon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayAvailability {
    /// Native tray icon is registered and reachable by the user.
    Available,
    /// Native tray is absent, headless, or Explorer restarted before re-add.
    #[default]
    Unavailable,
}

impl TrayAvailability {
    /// Resolves the effective [`ShowPlace`] given the user's preferred place and
    /// the last HUD-bearing place (`Dock` or `Both`).
    ///
    /// When the user chose [`ShowPlace::Bar`] (tray-only) and the tray becomes
    /// [`TrayAvailability::Unavailable`], automatically restores the HUD using
    /// `last_hud_place` (or [`ShowPlace::Dock`] if `last_hud_place` was `Bar`).
    pub const fn resolved_place(self, desired: ShowPlace, last_hud_place: ShowPlace) -> ShowPlace {
        match (desired, self) {
            (ShowPlace::Bar, Self::Unavailable) => match last_hud_place {
                ShowPlace::Bar => ShowPlace::Dock,
                other => other,
            },
            _ => desired,
        }
    }

    /// Returns `true` when the floating HUD / dock MUST be visible.
    pub const fn is_hud_visible(self, desired: ShowPlace, last_hud_place: ShowPlace) -> bool {
        !matches!(self.resolved_place(desired, last_hud_place), ShowPlace::Bar)
    }

    /// Returns `true` when a native tray icon should actively represent SkyStrike.
    pub const fn is_tray_active(self, desired: ShowPlace) -> bool {
        matches!(self, Self::Available) && matches!(desired, ShowPlace::Bar | ShowPlace::Both)
    }
}

/// Stateful auto-fallback controller binding [`ShowPlace`] preferences to live
/// [`TrayAvailability`] transitions (`TaskbarCreated` recovery and tray loss).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayVisibilityController {
    desired: ShowPlace,
    last_hud_place: ShowPlace,
    availability: TrayAvailability,
}

impl Default for TrayVisibilityController {
    fn default() -> Self {
        Self {
            desired: ShowPlace::Both,
            last_hud_place: ShowPlace::Both,
            availability: TrayAvailability::Unavailable,
        }
    }
}

impl TrayVisibilityController {
    /// Creates a new visibility controller starting in the requested [`ShowPlace`].
    pub const fn new(desired: ShowPlace, availability: TrayAvailability) -> Self {
        let last_hud_place = match desired {
            ShowPlace::Bar => ShowPlace::Dock,
            other => other,
        };
        Self {
            desired,
            last_hud_place,
            availability,
        }
    }

    /// User-configured [`ShowPlace`].
    pub const fn desired_place(&self) -> ShowPlace {
        self.desired
    }

    /// Last HUD-visible [`ShowPlace`] remembered for tray-loss fallback.
    pub const fn last_hud_place(&self) -> ShowPlace {
        self.last_hud_place
    }

    /// Current live [`TrayAvailability`].
    pub const fn availability(&self) -> TrayAvailability {
        self.availability
    }

    /// Updates the user's preferred [`ShowPlace`]. Returns the effective place.
    pub fn set_desired_place(&mut self, place: ShowPlace) -> ShowPlace {
        if !matches!(place, ShowPlace::Bar) {
            self.last_hud_place = place;
        }
        self.desired = place;
        self.effective_place()
    }

    /// Updates live [`TrayAvailability`] (e.g. Explorer crash or `TaskbarCreated`).
    /// Returns the new effective [`ShowPlace`].
    pub fn set_availability(&mut self, availability: TrayAvailability) -> ShowPlace {
        self.availability = availability;
        self.effective_place()
    }

    /// Effective [`ShowPlace`] after applying tray-unavailable auto-fallback.
    pub const fn effective_place(&self) -> ShowPlace {
        self.availability
            .resolved_place(self.desired, self.last_hud_place)
    }

    /// Returns `true` when the HUD is currently auto-restored due to tray loss.
    pub const fn is_fallback_active(&self) -> bool {
        matches!(self.desired, ShowPlace::Bar)
            && matches!(self.availability, TrayAvailability::Unavailable)
    }

    /// Returns `true` when the floating HUD should be shown right now.
    pub const fn is_hud_visible(&self) -> bool {
        self.availability
            .is_hud_visible(self.desired, self.last_hud_place)
    }
}

/// Visual status indicator reflected by the tray icon badge and tooltip.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayIndicator {
    /// Normal active / idle SkyStrike badge.
    #[default]
    Active,
    /// Privacy or physical-pause attention state (e.g. password focus / local resume required).
    NeedsAttention,
    /// Operator MP4 recording actively capturing.
    Recording,
    /// Operator MP4 recording paused for privacy (black keyframe + silence active).
    ProtectedPaused,
}

impl TrayIndicator {
    /// StatusNotifierItem / cross-OS status token (`"NeedsAttention"` or `"Active"`).
    pub const fn status_token(self) -> &'static str {
        match self {
            Self::NeedsAttention | Self::ProtectedPaused => "NeedsAttention",
            Self::Active | Self::Recording => "Active",
        }
    }

    /// Returns `true` when the indicator signals a privacy / operator attention condition.
    pub const fn is_needs_attention(self) -> bool {
        matches!(self, Self::NeedsAttention | Self::ProtectedPaused)
    }
}

/// Action emitted by the native system tray when the user clicks the icon or a menu entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayAction {
    ToggleHud,
    OpenConsole,
    PauseSession,
    ResumeSession,
    StopSession,
    StartRecording,
    StopRecording,
    ReplayHistory {
        session_id: String,
        timestamp_ms: u64,
    },
    SetShowPlace(ShowPlace),
    Quit,
}

/// Localizable text labels rendered inside the native tray popup menu and tooltip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayLabels {
    pub app_name: String,
    pub toggle_hud: String,
    pub open_console: String,
    pub pause_session: String,
    pub resume_session: String,
    pub stop_session: String,
    pub start_recording: String,
    pub stop_recording: String,
    pub replay_last: String,
    pub quit: String,
    pub attention_tag: String,
}

impl Default for TrayLabels {
    fn default() -> Self {
        Self {
            app_name: "SkyStrike".into(),
            toggle_hud: "Toggle SkyStrike HUD".into(),
            open_console: "Open Console".into(),
            pause_session: "Pause Session".into(),
            resume_session: "Resume Session".into(),
            stop_session: "Stop Session".into(),
            start_recording: "Start Recording".into(),
            stop_recording: "Stop Recording".into(),
            replay_last: "Replay Last Action".into(),
            quit: "Quit SkyStrike".into(),
            attention_tag: "Needs Attention".into(),
        }
    }
}

/// Immutable state snapshot pushed to a [`TrayHost`] whenever session,
/// privacy, HUD visibility, or recording state changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraySnapshot {
    pub status_label: String,
    pub tooltip: String,
    pub indicator: TrayIndicator,
    pub show_place: ShowPlace,
    pub hud_visible: bool,
    /// When `true`, forces [`TrayIndicator::NeedsAttention`] and suppresses
    /// replay entries to prevent leaking sensitive context while paused.
    pub private_pause: bool,
    pub session_active: bool,
    pub session_paused: bool,
    pub recording_active: bool,
    pub recording_protected_paused: bool,
    pub recording_available: bool,
    /// Optional `(session_id, timestamp_ms)` for quick history replay.
    pub replay_target: Option<(String, u64)>,
    pub labels: TrayLabels,
}

impl Default for TraySnapshot {
    fn default() -> Self {
        Self {
            status_label: "Ready".into(),
            tooltip: "SkyStrike · Ready".into(),
            indicator: TrayIndicator::Active,
            show_place: ShowPlace::Both,
            hud_visible: true,
            private_pause: false,
            session_active: false,
            session_paused: false,
            recording_active: false,
            recording_protected_paused: false,
            recording_available: true,
            replay_target: None,
            labels: TrayLabels::default(),
        }
    }
}

impl TraySnapshot {
    /// Computes the effective visual indicator, always elevating privacy pause
    /// to [`TrayIndicator::NeedsAttention`] (or [`TrayIndicator::ProtectedPaused`]
    /// when recording is privacy-paused).
    pub const fn effective_indicator(&self) -> TrayIndicator {
        if self.recording_active && self.recording_protected_paused {
            TrayIndicator::ProtectedPaused
        } else if self.private_pause {
            TrayIndicator::NeedsAttention
        } else if self.recording_active {
            TrayIndicator::Recording
        } else {
            self.indicator
        }
    }

    /// Returns the sanitized tooltip string incorporating privacy attention status.
    pub fn effective_tooltip(&self) -> String {
        let base = if self.tooltip.trim().is_empty() {
            if self.status_label.trim().is_empty() {
                self.labels.app_name.clone()
            } else {
                format!("{} · {}", self.labels.app_name, self.status_label.trim())
            }
        } else {
            self.tooltip.clone()
        };
        let sanitized = sanitize_tooltip_text(&base);
        if self.effective_indicator().is_needs_attention()
            && !sanitized.contains(&self.labels.attention_tag)
        {
            format!(
                "{sanitized} [{}]",
                sanitize_tooltip_text(&self.labels.attention_tag)
            )
        } else {
            sanitized
        }
    }

    /// Returns the replay action only when NOT in a privacy-paused state.
    pub fn replay_action(&self) -> Option<TrayAction> {
        if self.private_pause || self.recording_protected_paused {
            return None;
        }
        let (session_id, timestamp_ms) = self.replay_target.as_ref()?;
        Some(TrayAction::ReplayHistory {
            session_id: session_id.clone(),
            timestamp_ms: *timestamp_ms,
        })
    }

    /// Returns the appropriate non-ambiguous recording menu item if recording is enabled.
    pub fn recording_menu_item(&self) -> Option<(&str, TrayAction)> {
        if !self.recording_available && !self.recording_active {
            return None;
        }
        if self.recording_active {
            Some((&self.labels.stop_recording, TrayAction::StopRecording))
        } else {
            Some((&self.labels.start_recording, TrayAction::StartRecording))
        }
    }
}

/// Single entry inside a native popup menu carrying a strictly monotonic command ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayMenuEntry {
    /// Strictly positive, monotonically allocated Win32 / platform command ID (`>= 1`).
    pub id: u32,
    pub label: String,
    pub action: TrayAction,
    pub enabled: bool,
    pub checked: bool,
    pub separator_before: bool,
}

/// Immutable menu generation pairing every displayed command ID with its exact [`TrayAction`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayMenuSnapshot {
    pub generation: u64,
    pub entries: Vec<TrayMenuEntry>,
}

impl TrayMenuSnapshot {
    /// Resolves a returned menu command ID (`0` means cancelled).
    ///
    /// Returns `None` for `0` or any stale/unknown ID from an older menu generation,
    /// guaranteeing a stale click can never trigger an opposite toggle action.
    pub fn resolve_command_id(&self, id: u32) -> Option<TrayAction> {
        if id == 0 {
            return None;
        }
        self.entries
            .iter()
            .find(|entry| entry.id == id && entry.enabled)
            .map(|entry| entry.action.clone())
    }
}

/// Allocates strictly monotonic non-zero menu command IDs (`1..=u16::MAX` safe for Win32 `WM_COMMAND`,
/// wrapping cleanly back to `1` only after exhausting `60_000` distinct commands, never `0`).
///
/// Crucially, opposite toggle actions (`StartRecording` vs `StopRecording`,
/// `PauseSession` vs `ResumeSession`) NEVER share a command ID across menu rebuilds.
#[derive(Debug)]
pub struct MonotonicMenuIds {
    next_id: AtomicU32,
    generation: AtomicU64,
}

impl Default for MonotonicMenuIds {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicMenuIds {
    /// Win32 `TrackPopupMenu` returns `BOOL` (`i32`) where `0` indicates cancel and
    /// standard command IDs stay comfortably inside `1..=60_000`.
    const MAX_COMMAND_ID: u32 = 60_000;

    pub const fn new() -> Self {
        Self {
            next_id: AtomicU32::new(1),
            generation: AtomicU64::new(0),
        }
    }

    /// Allocates the next strictly positive command ID (`1..=60_000`).
    pub fn alloc_id(&self) -> u32 {
        loop {
            let current = self.next_id.load(Ordering::Relaxed);
            let next = if current >= Self::MAX_COMMAND_ID {
                1
            } else {
                current + 1
            };
            if self
                .next_id
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return current;
            }
        }
    }

    /// Builds a fresh [`TrayMenuSnapshot`] from `snapshot` where every item receives
    /// a newly allocated monotonic command ID.
    pub fn build_menu(&self, snapshot: &TraySnapshot) -> TrayMenuSnapshot {
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let mut entries = Vec::with_capacity(8);

        entries.push(TrayMenuEntry {
            id: self.alloc_id(),
            label: snapshot.labels.toggle_hud.clone(),
            action: TrayAction::ToggleHud,
            enabled: true,
            checked: snapshot.hud_visible,
            separator_before: false,
        });

        entries.push(TrayMenuEntry {
            id: self.alloc_id(),
            label: snapshot.labels.open_console.clone(),
            action: TrayAction::OpenConsole,
            enabled: true,
            checked: false,
            separator_before: false,
        });

        if snapshot.session_active {
            if snapshot.session_paused || snapshot.private_pause {
                entries.push(TrayMenuEntry {
                    id: self.alloc_id(),
                    label: snapshot.labels.resume_session.clone(),
                    action: TrayAction::ResumeSession,
                    enabled: !snapshot.private_pause,
                    checked: false,
                    separator_before: true,
                });
            } else {
                entries.push(TrayMenuEntry {
                    id: self.alloc_id(),
                    label: snapshot.labels.pause_session.clone(),
                    action: TrayAction::PauseSession,
                    enabled: true,
                    checked: false,
                    separator_before: true,
                });
            }
            entries.push(TrayMenuEntry {
                id: self.alloc_id(),
                label: snapshot.labels.stop_session.clone(),
                action: TrayAction::StopSession,
                enabled: true,
                checked: false,
                separator_before: false,
            });
        }

        if let Some((label, action)) = snapshot.recording_menu_item() {
            entries.push(TrayMenuEntry {
                id: self.alloc_id(),
                label: label.to_owned(),
                action,
                enabled: true,
                checked: snapshot.recording_active,
                separator_before: !snapshot.session_active,
            });
        }

        if let Some(replay_action) = snapshot.replay_action() {
            entries.push(TrayMenuEntry {
                id: self.alloc_id(),
                label: snapshot.labels.replay_last.clone(),
                action: replay_action,
                enabled: true,
                checked: false,
                separator_before: false,
            });
        }

        entries.push(TrayMenuEntry {
            id: self.alloc_id(),
            label: snapshot.labels.quit.clone(),
            action: TrayAction::Quit,
            enabled: true,
            checked: false,
            separator_before: true,
        });

        TrayMenuSnapshot {
            generation,
            entries,
        }
    }
}

/// Returns `true` for control or Unicode BiDi override/isolate code points that
/// must never appear inside native shell tooltips or popup menu labels.
pub const fn is_prohibited_tray_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0000..=0x001F
            | 0x007F..=0x009F
            | 0x200E..=0x200F
            | 0x202A..=0x202E
            | 0x2066..=0x2069
            | 0x061C
    )
}

/// Sanitizes a tray tooltip or menu string by replacing line breaks with spaces
/// and stripping NUL, C0/C1 control characters, and BiDi override characters.
pub fn sanitize_tooltip_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for c in text.chars() {
        if c == '\r' || c == '\n' || c == '\t' {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        if is_prohibited_tray_char(c) {
            continue;
        }
        last_space = c == ' ';
        out.push(c);
    }
    out.trim_end().to_owned()
}

/// Encodes `text` into a NUL-terminated UTF-16 buffer of length `<= max_units_including_nul`
/// without EVER splitting a UTF-16 surrogate pair (`char::len_utf16() == 2`).
///
/// Strips prohibited control and BiDi characters before encoding.
/// When `max_units_including_nul == 0`, returns an empty `Vec`.
pub fn truncate_utf16_tooltip(text: &str, max_units_including_nul: usize) -> Vec<u16> {
    if max_units_including_nul == 0 {
        return Vec::new();
    }
    let clean = sanitize_tooltip_text(text);
    let max_payload = max_units_including_nul - 1;
    let mut out = Vec::with_capacity(max_units_including_nul.min(clean.len() + 1));
    let mut pair = [0u16; 2];
    for c in clean.chars() {
        let needed = c.len_utf16();
        if out.len() + needed > max_payload {
            break;
        }
        out.extend_from_slice(c.encode_utf16(&mut pair));
    }
    out.push(0);
    out
}

/// Writes a surrogate-safe NUL-terminated tooltip directly into a fixed-size
/// Win32 UTF-16 array (such as `NOTIFYICONDATAW::szTip` `[u16; 128]`).
///
/// Zeroes any trailing unused slots so stale bytes from a previous longer
/// tooltip can never leak past the NUL terminator.
pub fn write_utf16_tooltip_into<const N: usize>(dest: &mut [u16; N], text: &str) -> usize {
    dest.fill(0);
    let encoded = truncate_utf16_tooltip(text, N);
    let len = encoded.len().min(N);
    dest[..len].copy_from_slice(&encoded[..len]);
    len.saturating_sub(1)
}

/// Thread-safe registry of SkyStrike's own native window handles (HWND / X11 Window / NSWindow)
/// so focus checks, hit-tests, and capture exclusion never mistake SkyStrike's tray or HUD
/// windows for external desktop targets.
#[derive(Debug, Default)]
pub struct OwnWindows {
    handles: Mutex<BTreeSet<u64>>,
}

impl OwnWindows {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Registers a native window handle (ignores `0`).
    pub fn register(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        let mut guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(hwnd)
    }

    /// Unregisters a previously registered native window handle.
    pub fn unregister(&self, hwnd: u64) -> bool {
        let mut guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&hwnd)
    }

    /// Returns `true` when `hwnd` belongs to SkyStrike's own UI/tray process.
    pub fn contains(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        let guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        guard.contains(&hwnd)
    }

    /// Registers `hwnd` and returns an RAII guard that removes it on `Drop`.
    pub fn register_scoped(self: &Arc<Self>, hwnd: u64) -> OwnedWindowGuard {
        let inserted = self.register(hwnd);
        OwnedWindowGuard {
            registry: Arc::clone(self),
            hwnd: if inserted { hwnd } else { 0 },
        }
    }

    /// Snapshot of all currently registered own window handles in sorted order.
    pub fn snapshot(&self) -> Vec<u64> {
        let guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().copied().collect()
    }

    /// Number of currently registered own window handles.
    pub fn len(&self) -> usize {
        let guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        guard.len()
    }

    /// Returns `true` when no own windows are currently registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// RAII handle removing a registered window from [`OwnWindows`] when dropped.
#[derive(Debug)]
pub struct OwnedWindowGuard {
    registry: Arc<OwnWindows>,
    hwnd: u64,
}

impl OwnedWindowGuard {
    pub const fn hwnd(&self) -> u64 {
        self.hwnd
    }
}

impl Drop for OwnedWindowGuard {
    fn drop(&mut self) {
        if self.hwnd != 0 {
            self.registry.unregister(self.hwnd);
        }
    }
}

/// Internal shared state for [`TrayAvailabilityChannel`] and [`TrayAvailabilityWatcher`].
#[derive(Debug)]
struct AvailabilityShared {
    state: Mutex<(TrayAvailability, u64, bool)>,
    changed: Condvar,
}

/// Runtime-agnostic sender publishing [`TrayAvailability`] transitions.
#[derive(Debug, Clone)]
pub struct TrayAvailabilityChannel {
    shared: Arc<AvailabilityShared>,
}

impl TrayAvailabilityChannel {
    pub fn new(initial: TrayAvailability) -> (Self, TrayAvailabilityWatcher) {
        let shared = Arc::new(AvailabilityShared {
            state: Mutex::new((initial, 0, false)),
            changed: Condvar::new(),
        });
        let tx = Self {
            shared: Arc::clone(&shared),
        };
        let rx = TrayAvailabilityWatcher {
            shared,
            seen_version: 0,
        };
        (tx, rx)
    }

    /// Current published [`TrayAvailability`].
    pub fn current(&self) -> TrayAvailability {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    /// Replaces the current availability and wakes all watchers if the value changed.
    /// Returns the previous availability.
    pub fn send_replace(&self, next: TrayAvailability) -> TrayAvailability {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev = guard.0;
        if prev != next {
            guard.0 = next;
            guard.1 = guard.1.saturating_add(1);
            self.shared.changed.notify_all();
        }
        prev
    }

    /// Closes the channel and wakes any waiting watchers.
    pub fn close(&self) {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.2 = true;
        self.shared.changed.notify_all();
    }

    /// Creates a new watcher initialized at the current version.
    pub fn subscribe(&self) -> TrayAvailabilityWatcher {
        let version = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1;
        TrayAvailabilityWatcher {
            shared: Arc::clone(&self.shared),
            seen_version: version,
        }
    }
}

/// Subscriber observing [`TrayAvailability`] changes without requiring an async runtime.
#[derive(Debug, Clone)]
pub struct TrayAvailabilityWatcher {
    shared: Arc<AvailabilityShared>,
    seen_version: u64,
}

impl TrayAvailabilityWatcher {
    /// Returns the latest availability without marking it seen.
    pub fn current(&self) -> TrayAvailability {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    /// Returns `true` if a newer availability transition has been published since last observed.
    pub fn has_changed(&self) -> bool {
        let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 != self.seen_version
    }

    /// Reads the latest availability and advances this watcher's seen cursor.
    pub fn borrow_and_update(&mut self) -> TrayAvailability {
        let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        self.seen_version = guard.1;
        guard.0
    }

    /// Waits up to `timeout` for an availability transition.
    /// Returns `Some(new_availability)` when changed, or `None` on timeout/close.
    pub fn wait_change(&mut self, timeout: Duration) -> Option<TrayAvailability> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.1 != self.seen_version {
                self.seen_version = guard.1;
                return Some(guard.0);
            }
            if guard.2 {
                return None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (next_guard, wait_res) = self
                .shared
                .changed
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && guard.1 == self.seen_version {
                return None;
            }
        }
    }
}

/// Multi-subscriber synchronous action broadcaster for [`TrayHost`] implementations.
#[derive(Debug, Default)]
pub struct TrayActionBus {
    next_sub_id: AtomicU64,
    subscribers: Mutex<HashMap<u64, mpsc::SyncSender<TrayAction>>>,
}

impl TrayActionBus {
    const DEFAULT_CAPACITY: usize = 64;

    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Registers a bounded subscriber queue (drops oldest overflow rather than blocking the OS tray thread).
    pub fn subscribe(self: &Arc<Self>) -> TrayActionReceiver {
        let id = self.next_sub_id.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = mpsc::sync_channel(Self::DEFAULT_CAPACITY);
        self.subscribers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, tx);
        TrayActionReceiver {
            bus: Arc::clone(self),
            id,
            rx,
        }
    }

    /// Publishes an action to every live subscriber without blocking the tray UI thread.
    pub fn publish(&self, action: TrayAction) -> usize {
        let mut guard = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        let mut delivered = 0usize;
        let mut disconnected = Vec::new();
        for (&id, tx) in guard.iter() {
            match tx.try_send(action.clone()) {
                Ok(()) => delivered += 1,
                Err(mpsc::TrySendError::Full(_)) => {
                    tracing::warn!(
                        subscriber_id = id,
                        "tray action subscriber lagged; dropping event"
                    );
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    disconnected.push(id);
                }
            }
        }
        for id in disconnected {
            guard.remove(&id);
        }
        delivered
    }
}

/// Receiver for [`TrayAction`] events published by a [`TrayHost`].
#[derive(Debug)]
pub struct TrayActionReceiver {
    bus: Arc<TrayActionBus>,
    id: u64,
    rx: mpsc::Receiver<TrayAction>,
}

impl TrayActionReceiver {
    pub fn try_recv(&self) -> Result<TrayAction, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<TrayAction, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }

    pub fn recv(&self) -> Result<TrayAction, mpsc::RecvError> {
        self.rx.recv()
    }
}

impl Drop for TrayActionReceiver {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.bus.subscribers.lock() {
            guard.remove(&self.id);
        }
    }
}

/// Platform-neutral contract for native desktop notification-area / tray hosts.
pub trait TrayHost: Send + Sync {
    /// Returns the current live availability of the tray icon.
    fn availability(&self) -> TrayAvailability;

    /// Subscribes to asynchronous [`TrayAvailability`] transitions (e.g. `TaskbarCreated` or tray loss).
    fn subscribe_availability(&self) -> TrayAvailabilityWatcher;

    /// Subscribes to user-triggered [`TrayAction`] events from the icon or popup menu.
    fn subscribe_actions(&self) -> TrayActionReceiver;

    /// Pushes a fresh immutable [`TraySnapshot`] (icon badge, tooltip, menu items).
    fn update(&self, snapshot: TraySnapshot) -> Result<(), TrayError>;

    /// Cleanly removes the tray icon and stops any background OS thread.
    fn shutdown(&self) -> Result<(), TrayError> {
        Ok(())
    }
}

/// Headless fallback tray host that always reports [`TrayAvailability::Unavailable`]
/// so [`TrayVisibilityController`] keeps the HUD visible.
#[derive(Debug)]
pub struct NoopTrayHost {
    availability: TrayAvailabilityChannel,
    actions: Arc<TrayActionBus>,
}

impl Default for NoopTrayHost {
    fn default() -> Self {
        Self::new()
    }
}

impl NoopTrayHost {
    pub fn new() -> Self {
        let (availability, _) = TrayAvailabilityChannel::new(TrayAvailability::Unavailable);
        Self {
            availability,
            actions: TrayActionBus::new(),
        }
    }
}

impl TrayHost for NoopTrayHost {
    fn availability(&self) -> TrayAvailability {
        TrayAvailability::Unavailable
    }

    fn subscribe_availability(&self) -> TrayAvailabilityWatcher {
        self.availability.subscribe()
    }

    fn subscribe_actions(&self) -> TrayActionReceiver {
        self.actions.subscribe()
    }

    fn update(&self, _snapshot: TraySnapshot) -> Result<(), TrayError> {
        Ok(())
    }
}

/// Deterministic in-memory [`TrayHost`] for testing `TaskbarCreated` recovery,
/// tray-loss HUD fallback, monotonic menu IDs, and `NeedsAttention` updates.
#[derive(Debug)]
pub struct MockTrayHost {
    availability: TrayAvailabilityChannel,
    actions: Arc<TrayActionBus>,
    menu_ids: MonotonicMenuIds,
    latest_snapshot: Mutex<TraySnapshot>,
    latest_menu: Mutex<TrayMenuSnapshot>,
    shutdown: AtomicBool,
}

impl MockTrayHost {
    pub fn new(initial: TrayAvailability) -> Self {
        let (availability, _) = TrayAvailabilityChannel::new(initial);
        let menu_ids = MonotonicMenuIds::new();
        let snapshot = TraySnapshot::default();
        let menu = menu_ids.build_menu(&snapshot);
        Self {
            availability,
            actions: TrayActionBus::new(),
            menu_ids,
            latest_snapshot: Mutex::new(snapshot),
            latest_menu: Mutex::new(menu),
            shutdown: AtomicBool::new(false),
        }
    }

    /// Simulates a taskbar restart (`TaskbarCreated`) where `re_add_ok` reflects
    /// whether `Shell_NotifyIconW(NIM_ADD)` succeeded.
    pub fn simulate_taskbar_created(&self, re_add_ok: bool) -> TrayAvailability {
        let next = if re_add_ok {
            TrayAvailability::Available
        } else {
            TrayAvailability::Unavailable
        };
        self.availability.send_replace(next);
        next
    }

    /// Simulates the user clicking a popup menu item by its monotonic command ID.
    /// Returns `Some(TrayAction)` if valid in the latest menu generation, or `None` if stale.
    pub fn simulate_menu_click(&self, command_id: u32) -> Option<TrayAction> {
        let action = self
            .latest_menu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve_command_id(command_id)?;
        self.actions.publish(action.clone());
        Some(action)
    }

    /// Simulates a primary icon click (`WM_LBUTTONUP` / `NIN_SELECT`).
    pub fn simulate_primary_click(&self) {
        self.actions.publish(TrayAction::ToggleHud);
    }

    /// Returns the most recent [`TraySnapshot`] pushed via [`TrayHost::update`].
    pub fn latest_snapshot(&self) -> TraySnapshot {
        self.latest_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the active [`TrayMenuSnapshot`] with its monotonic command IDs.
    pub fn latest_menu(&self) -> TrayMenuSnapshot {
        self.latest_menu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl TrayHost for MockTrayHost {
    fn availability(&self) -> TrayAvailability {
        self.availability.current()
    }

    fn subscribe_availability(&self) -> TrayAvailabilityWatcher {
        self.availability.subscribe()
    }

    fn subscribe_actions(&self) -> TrayActionReceiver {
        self.actions.subscribe()
    }

    fn update(&self, snapshot: TraySnapshot) -> Result<(), TrayError> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(TrayError::Closed);
        }
        let menu = self.menu_ids.build_menu(&snapshot);
        *self
            .latest_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = snapshot;
        *self.latest_menu.lock().unwrap_or_else(|e| e.into_inner()) = menu;
        Ok(())
    }

    fn shutdown(&self) -> Result<(), TrayError> {
        self.shutdown.store(true, Ordering::Release);
        self.availability
            .send_replace(TrayAvailability::Unavailable);
        self.availability.close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn show_place_auto_fallback_restores_hud_on_tray_loss_and_recovers_on_taskbar_created() {
        let mut ctrl = TrayVisibilityController::new(ShowPlace::Both, TrayAvailability::Available);
        assert_eq!(ctrl.effective_place(), ShowPlace::Both);
        assert!(ctrl.is_hud_visible());
        assert!(!ctrl.is_fallback_active());

        // User switches to Bar-only while tray is healthy.
        assert_eq!(ctrl.set_desired_place(ShowPlace::Bar), ShowPlace::Bar);
        assert!(!ctrl.is_hud_visible());
        assert_eq!(ctrl.last_hud_place(), ShowPlace::Both);

        // Explorer dies -> tray becomes Unavailable -> HUD automatically restores to last HUD place (Both).
        assert_eq!(
            ctrl.set_availability(TrayAvailability::Unavailable),
            ShowPlace::Both
        );
        assert!(ctrl.is_hud_visible());
        assert!(ctrl.is_fallback_active());

        // Explorer restarts (`TaskbarCreated`) -> tray becomes Available -> honors Bar again.
        assert_eq!(
            ctrl.set_availability(TrayAvailability::Available),
            ShowPlace::Bar
        );
        assert!(!ctrl.is_hud_visible());
        assert!(!ctrl.is_fallback_active());

        // Starting directly in Bar with Unavailable falls back to Dock (never stranded in Bar).
        let bar_start =
            TrayVisibilityController::new(ShowPlace::Bar, TrayAvailability::Unavailable);
        assert_eq!(bar_start.effective_place(), ShowPlace::Dock);
        assert!(bar_start.is_hud_visible());
        assert_eq!(
            TrayAvailability::Unavailable.resolved_place(ShowPlace::Bar, ShowPlace::Bar),
            ShowPlace::Dock
        );
        assert!(TrayAvailability::Available.is_tray_active(ShowPlace::Bar));
        assert!(TrayAvailability::Available.is_tray_active(ShowPlace::Both));
        assert!(!TrayAvailability::Available.is_tray_active(ShowPlace::Dock));
        assert!(!TrayAvailability::Unavailable.is_tray_active(ShowPlace::Bar));
    }

    #[test]
    fn utf16_tooltip_truncation_never_splits_surrogate_pairs_and_strips_bidi_controls() {
        // 126 BMP 'a' + 1 astral emoji (2 UTF-16 code units) + NUL = 129 units -> must drop emoji cleanly!
        let mut s = "a".repeat(126);
        s.push('🚀'); // 2 UTF-16 code units (surrogate pair)
        let encoded = truncate_utf16_tooltip(&s, WIN32_NOTIFYICON_TIP_LEN);
        assert_eq!(encoded.len(), 127); // 126 'a' + NUL
        assert_eq!(*encoded.last().unwrap(), 0);
        let decoded = String::from_utf16(&encoded[..encoded.len() - 1]).unwrap();
        assert_eq!(decoded.len(), 126);
        assert!(!decoded.contains('🚀'));

        // 125 BMP 'a' + 1 astral emoji (2 UTF-16 units) + NUL = 128 units -> fits exactly!
        let mut exact = "a".repeat(125);
        exact.push('🛡');
        let mut buf = [0xFFFFu16; WIN32_NOTIFYICON_TIP_LEN];
        let written = write_utf16_tooltip_into(&mut buf, &exact);
        assert_eq!(written, 127);
        assert_eq!(buf[127], 0);
        let roundtrip = String::from_utf16(&buf[..written]).unwrap();
        assert_eq!(roundtrip, exact);

        // Control characters, NUL, and BiDi overrides are stripped; newlines become spaces.
        let dirty = "SkyStrike\u{202E}Live\0\nActive\u{2066}OK";
        let clean = truncate_utf16_tooltip(dirty, 64);
        let decoded = String::from_utf16(&clean[..clean.len() - 1]).unwrap();
        assert_eq!(decoded, "SkyStrikeLive ActiveOK");
    }

    #[test]
    fn monotonic_menu_command_ids_never_collide_across_recording_or_pause_toggles() {
        let host = MockTrayHost::new(TrayAvailability::Available);
        let rx = host.subscribe_actions();

        let idle_snap = TraySnapshot {
            recording_available: true,
            recording_active: false,
            session_active: true,
            session_paused: false,
            ..Default::default()
        };
        host.update(idle_snap).unwrap();
        let menu1 = host.latest_menu();
        let start_rec_id = menu1
            .entries
            .iter()
            .find(|e| e.action == TrayAction::StartRecording)
            .expect("StartRecording entry")
            .id;
        let pause_id = menu1
            .entries
            .iter()
            .find(|e| e.action == TrayAction::PauseSession)
            .expect("PauseSession entry")
            .id;
        assert!(start_rec_id > 0);
        assert!(pause_id > 0);

        // Transition to recording + paused.
        let rec_snap = TraySnapshot {
            recording_available: true,
            recording_active: true,
            session_active: true,
            session_paused: true,
            ..Default::default()
        };
        host.update(rec_snap).unwrap();
        let menu2 = host.latest_menu();
        assert!(menu2.generation > menu1.generation);
        let stop_rec_id = menu2
            .entries
            .iter()
            .find(|e| e.action == TrayAction::StopRecording)
            .expect("StopRecording entry")
            .id;
        let resume_id = menu2
            .entries
            .iter()
            .find(|e| e.action == TrayAction::ResumeSession)
            .expect("ResumeSession entry")
            .id;
        assert!(stop_rec_id > start_rec_id);
        assert!(resume_id > pause_id);

        // Stale clicks with old StartRecording or PauseSession IDs must be rejected (never toggle Stop/Resume).
        assert_eq!(host.simulate_menu_click(start_rec_id), None);
        assert_eq!(host.simulate_menu_click(pause_id), None);
        assert_eq!(host.simulate_menu_click(0), None);
        assert!(rx.try_recv().is_err());

        // Clicking current StopRecording ID dispatches StopRecording.
        assert_eq!(
            host.simulate_menu_click(stop_rec_id),
            Some(TrayAction::StopRecording)
        );
        assert_eq!(rx.try_recv().unwrap(), TrayAction::StopRecording);
    }

    #[test]
    fn needs_attention_privacy_indicator_elevates_status_and_hides_replay() {
        let mut snap = TraySnapshot {
            status_label: "Password Field".into(),
            tooltip: "SkyStrike · Paused".into(),
            private_pause: true,
            session_active: true,
            replay_target: Some(("sess-1".into(), 1234)),
            ..Default::default()
        };
        assert_eq!(snap.effective_indicator(), TrayIndicator::NeedsAttention);
        assert_eq!(snap.effective_indicator().status_token(), "NeedsAttention");
        assert!(snap.effective_indicator().is_needs_attention());
        assert!(snap.replay_action().is_none());
        assert!(snap.effective_tooltip().contains("Needs Attention"));

        // Resume entry must be disabled while private_pause requires physical local resume.
        let ids = MonotonicMenuIds::new();
        let menu = ids.build_menu(&snap);
        let resume = menu
            .entries
            .iter()
            .find(|e| e.action == TrayAction::ResumeSession)
            .expect("ResumeSession");
        assert!(!resume.enabled);
        assert_eq!(menu.resolve_command_id(resume.id), None);

        // When recording is protected-paused, indicator is ProtectedPaused (still NeedsAttention status token).
        snap.recording_active = true;
        snap.recording_protected_paused = true;
        assert_eq!(snap.effective_indicator(), TrayIndicator::ProtectedPaused);
        assert_eq!(snap.effective_indicator().status_token(), "NeedsAttention");
        assert!(snap.effective_indicator().is_needs_attention());

        // Clearing private_pause restores replay action and normal Recording indicator.
        snap.private_pause = false;
        snap.recording_protected_paused = false;
        assert_eq!(snap.effective_indicator(), TrayIndicator::Recording);
        assert_eq!(snap.effective_indicator().status_token(), "Active");
        assert_eq!(
            snap.replay_action(),
            Some(TrayAction::ReplayHistory {
                session_id: "sess-1".into(),
                timestamp_ms: 1234,
            })
        );
    }

    #[test]
    fn own_windows_registry_tracks_and_releases_scoped_handles() {
        let own = OwnWindows::new();
        assert!(!own.register(0));
        assert!(own.is_empty());

        {
            let guard = own.register_scoped(0x0012_3456);
            assert_eq!(guard.hwnd(), 0x0012_3456);
            assert!(own.contains(0x0012_3456));
            assert_eq!(own.snapshot(), vec![0x0012_3456]);
        }

        assert!(!own.contains(0x0012_3456));
        assert!(own.is_empty());
    }

    #[test]
    fn availability_watcher_receives_taskbar_created_and_shutdown_transitions() {
        let host = MockTrayHost::new(TrayAvailability::Unavailable);
        let mut watch = host.subscribe_availability();
        assert_eq!(watch.current(), TrayAvailability::Unavailable);
        assert!(!watch.has_changed());

        host.simulate_taskbar_created(true);
        assert!(watch.has_changed());
        assert_eq!(watch.borrow_and_update(), TrayAvailability::Available);
        assert!(!watch.has_changed());

        host.simulate_taskbar_created(false);
        assert_eq!(
            watch.wait_change(Duration::from_millis(20)),
            Some(TrayAvailability::Unavailable)
        );

        host.shutdown().unwrap();
        assert!(host.update(TraySnapshot::default()).is_err());
    }

    #[test]
    fn noop_tray_host_always_reports_unavailable() {
        let noop = NoopTrayHost::new();
        assert_eq!(noop.availability(), TrayAvailability::Unavailable);
        assert_eq!(
            noop.subscribe_availability().current(),
            TrayAvailability::Unavailable
        );
        assert!(noop.update(TraySnapshot::default()).is_ok());
        assert!(noop.shutdown().is_ok());
    }
}
