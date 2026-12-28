//! System tray icon, tooltip, popup menu, and Dock/taskbar presence state machine.
//!
//! Pure-Rust port of OpenSky's `app/presence.js` (icon presence, menu entry
//! synthesis, popup placement via [`beside`], macOS Dock / Windows taskbar
//! anchor lifecycle, Windows Jump List user tasks, and renderer-crash fallback).
//!
//! All OS side effects are emitted as declarative [`PresenceEffect`] values so
//! the state machine is deterministic, lock-free, and exhaustively testable
//! across macOS, Windows, and Linux targets.

use serde::{Deserialize, Serialize};

/// Fixed popup menu width in logical pixels (`const width = 250` in OpenSky).
pub const MENU_WIDTH: i32 = 250;

/// Initial placeholder height before the menu reports its measured height.
pub const MENU_INITIAL_HEIGHT: i32 = 10;

/// Target tray icon size in logical pixels (`18x18`).
pub const TRAY_ICON_SIZE: u32 = 18;

/// Cooldown window (ms) after hiding the popup menu during which a click on
/// the tray icon will not immediately re-open the same menu window.
pub const MENU_HIDE_DEBOUNCE_MS: u64 = 250;

/// Default tooltip text when no dynamic status is active.
pub const DEFAULT_TOOLTIP: &str = "SkyStrike";

/// Target operating system governing tray, Dock, taskbar, and menu behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PresencePlatform {
    MacOs,
    Windows,
    Linux,
}

impl PresencePlatform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    /// Returns the platform string matching Node/Electron `process.platform`.
    #[must_use]
    pub const fn as_platform_str(self) -> &'static str {
        match self {
            Self::MacOs => "darwin",
            Self::Windows => "win32",
            Self::Linux => "linux",
        }
    }

    #[must_use]
    pub const fn is_mac(self) -> bool {
        matches!(self, Self::MacOs)
    }

    #[must_use]
    pub const fn is_windows(self) -> bool {
        matches!(self, Self::Windows)
    }

    #[must_use]
    pub const fn is_linux(self) -> bool {
        matches!(self, Self::Linux)
    }
}

/// Where the application lives in the OS shell: menu bar/tray, Dock/taskbar, or both.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PresenceMode {
    /// Menu bar (macOS) or system tray (Windows/Linux) only.
    Bar,
    /// Dock (macOS) or taskbar (Windows) only. Linux always retains the tray.
    Dock,
    /// Both tray/menu bar and Dock/taskbar.
    #[default]
    Both,
}

impl PresenceMode {
    /// Parses `"bar"`, `"dock"`, or `"both"`, defaulting to [`Self::Both`].
    #[must_use]
    pub fn from_config_str(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "bar" => Self::Bar,
            "dock" => Self::Dock,
            _ => Self::Both,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bar => "bar",
            Self::Dock => "dock",
            Self::Both => "both",
        }
    }
}

/// High-level visual status indicator displayed at the top of the popup menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PresenceStatusKind {
    #[default]
    Ready,
    Busy,
    Warn,
}

/// Actionable remediation item placed at the very top of the menu when
/// setup, microphone, or OS accessibility/screen permissions need attention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixAction {
    pub id: String,
    pub label: String,
}

impl FixAction {
    #[must_use]
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
        }
    }
}

/// Localized label strings used when building menu entries and taskbar tasks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresenceLabels {
    pub app_name: String,
    pub stop: String,
    pub ask: String,
    pub stop_listening: String,
    pub start_listening: String,
    pub settings: String,
    pub restart_to_update: String,
    pub check_for_updates: String,
    pub quit: String,
}

impl Default for PresenceLabels {
    fn default() -> Self {
        Self::for_app_name(DEFAULT_TOOLTIP)
    }
}

impl PresenceLabels {
    /// Builds default English labels parameterized by application display name.
    #[must_use]
    pub fn for_app_name(app_name: impl Into<String>) -> Self {
        let app_name = app_name.into();
        Self {
            stop: "Stop".to_owned(),
            ask: format!("Ask {app_name}"),
            stop_listening: "Stop listening".to_owned(),
            start_listening: "Start listening".to_owned(),
            settings: "Settings…".to_owned(),
            restart_to_update: "Restart to update".to_owned(),
            check_for_updates: "Check for updates".to_owned(),
            quit: format!("Quit {app_name}"),
            app_name,
        }
    }
}

/// Point-in-time snapshot of application state used to synthesize menu entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresenceStateSnapshot {
    pub busy: bool,
    /// `None` when voice is disabled or unavailable (e.g. Wayland-only / mic off);
    /// `Some(true)` when actively listening; `Some(false)` when idle.
    pub listening: Option<bool>,
    pub fix: Option<FixAction>,
    /// Key cap labels for the global shortcut (e.g. `["Ctrl", "Shift", "Space"]`).
    pub keys: Vec<String>,
    pub updates: bool,
    pub update_ready: bool,
    pub settings: bool,
    /// Human-readable status line shown in the popup header (e.g. `"Ready"`, `"Listening"`).
    pub status_text: String,
    pub status_kind: PresenceStatusKind,
}

impl Default for PresenceStateSnapshot {
    fn default() -> Self {
        Self {
            busy: false,
            listening: Some(false),
            fix: None,
            keys: Vec::new(),
            updates: true,
            update_ready: false,
            settings: true,
            status_text: "Ready".to_owned(),
            status_kind: PresenceStatusKind::Ready,
        }
    }
}

/// A single entry in the presence menu (action row or horizontal separator).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum MenuEntry {
    Action {
        id: String,
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hint: Option<String>,
        #[serde(default)]
        fix: bool,
    },
    Separator,
}

impl MenuEntry {
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        match self {
            Self::Action { id, .. } => Some(id.as_str()),
            Self::Separator => None,
        }
    }

    #[must_use]
    pub const fn is_separator(&self) -> bool {
        matches!(self, Self::Separator)
    }
}

/// Simplified native system menu item (used for macOS Dock menu, Linux tray
/// context menu, and Windows/macOS fallback when the custom popup fails to load).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SystemMenuTemplateItem {
    Separator,
    Item { id: String, label: String },
}

/// Payload delivered to the custom popup menu view when opened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuPopupPayload {
    pub platform: PresencePlatform,
    pub state_text: String,
    pub kind: PresenceStatusKind,
    pub items: Vec<MenuEntry>,
}

/// Entry for the Windows taskbar Jump List right-click menu (`app.setUserTasks`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowsTaskbarTask {
    pub program: String,
    pub arguments: String,
    pub title: String,
    pub description: String,
    pub icon_path: String,
    pub icon_index: u32,
}

/// 2D integer screen coordinate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenPoint {
    pub x: i32,
    pub y: i32,
}

/// 2D integer logical pixel dimensions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenSize {
    pub width: i32,
    pub height: i32,
}

/// Integer screen rectangle in logical desktop coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl ScreenRect {
    #[must_use]
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[must_use]
    pub const fn is_non_empty(self) -> bool {
        self.width > 0 && self.height > 0
    }
}

/// Display geometry needed to clamp a popup menu inside the active monitor's work area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayMetrics {
    pub bounds: ScreenRect,
    pub work_area: ScreenRect,
}

/// Configuration for creating a [`PresenceStateMachine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresenceConfig {
    pub platform: PresencePlatform,
    pub labels: PresenceLabels,
    pub exec_path: String,
    pub app_path: String,
    pub is_packaged: bool,
}

impl Default for PresenceConfig {
    fn default() -> Self {
        Self {
            platform: PresencePlatform::current(),
            labels: PresenceLabels::default(),
            exec_path: String::new(),
            app_path: String::new(),
            is_packaged: true,
        }
    }
}

/// Parameters for creating the custom frameless popup menu window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PopupMenuSpec {
    pub menu_id: u64,
    pub width: i32,
    pub height: i32,
    pub has_shadow: bool,
    pub mac_panel: bool,
    pub always_on_top_level: String,
    pub visible_on_all_workspaces: bool,
    pub visible_on_full_screen: bool,
    pub skip_transform_process_type: bool,
}

/// Declarative side effects emitted by [`PresenceStateMachine`] for the OS shell layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresenceEffect {
    /// Invoke the application's action dispatcher (`choose(id)`).
    Choose(String),
    /// Promote macOS app activation policy to `"regular"` without activating windows.
    SetMacActivationPolicyRegular,
    /// Show the macOS Dock icon; caller should follow up with
    /// [`PresenceStateMachine::finish_mac_dock_apply`].
    ShowMacDock { request_id: u64 },
    /// Apply full-resolution icon artwork to the macOS Dock.
    SetMacDockIcon,
    /// Hide the macOS Dock icon.
    HideMacDock,
    /// Update the macOS Dock right-click menu.
    SetMacDockMenu(Vec<SystemMenuTemplateItem>),
    /// Create the OS system tray / menu bar icon.
    CreateTray {
        tooltip: String,
        icon_size: u32,
        context_menu: Option<Vec<SystemMenuTemplateItem>>,
    },
    /// Destroy the OS system tray / menu bar icon.
    DestroyTray,
    /// Update the system tray tooltip text.
    SetTrayTooltip(String),
    /// Update the Linux native tray context menu.
    SetTrayContextMenu(Vec<SystemMenuTemplateItem>),
    /// Fallback: pop up the native system context menu on the tray icon.
    PopUpTrayContextMenu(Vec<SystemMenuTemplateItem>),
    /// Create the hidden 1x1 minimized Windows taskbar anchor window.
    CreateTaskbarAnchor { title: String },
    /// Re-minimize the Windows taskbar anchor after the user clicks it.
    MinimizeTaskbarAnchor,
    /// Destroy the Windows taskbar anchor window.
    DestroyTaskbarAnchor,
    /// Prevent the Windows taskbar anchor close event (triggers `Choose("quit")`).
    PreventTaskbarAnchorClose,
    /// Register Windows taskbar Jump List user tasks.
    SetWindowsUserTasks(Vec<WindowsTaskbarTask>),
    /// Create a new custom frameless popup menu window.
    CreatePopupMenu(PopupMenuSpec),
    /// Send the current status and menu entries to the popup menu view.
    SendMenuItems {
        menu_id: u64,
        payload: MenuPopupPayload,
    },
    /// Position and resize the popup menu window.
    SetMenuBounds { menu_id: u64, bounds: ScreenRect },
    /// Show the popup menu window.
    ShowMenu { menu_id: u64 },
    /// Focus the popup menu window.
    FocusMenu { menu_id: u64 },
    /// Hide the popup menu window.
    HideMenu { menu_id: u64 },
    /// Destroy the popup menu window (e.g. after renderer crash or load failure).
    DestroyMenu { menu_id: u64 },
}

/// Synthesizes the ordered presence menu entries for the given state and platform.
///
/// Order matches OpenSky's `entries()` exactly:
/// 1. Optional remediation `fix` item (flagged `fix: true`)
/// 2. `stop` if `busy`
/// 3. `show` ("Ask ...") with platform-formatted shortcut hint
/// 4. `stop` ("Stop listening") or `listen` ("Start listening") when `!busy` and `listening.is_some()`
/// 5. Separator
/// 6. Optional `settings` (with `"⌘ ,"` hint on macOS)
/// 7. Optional `updates` ("Restart to update" or "Check for updates")
/// 8. Trailing separator (only if the last entry is not already a separator)
/// 9. `quit` (with `"⌘ Q"` hint on macOS)
#[must_use]
pub fn entries(
    state: &PresenceStateSnapshot,
    platform: PresencePlatform,
    labels: &PresenceLabels,
) -> Vec<MenuEntry> {
    let mac = platform.is_mac();
    let mut list = Vec::with_capacity(9);

    if let Some(fix) = &state.fix {
        list.push(MenuEntry::Action {
            id: fix.id.clone(),
            label: fix.label.clone(),
            hint: None,
            fix: true,
        });
    }

    if state.busy {
        list.push(MenuEntry::Action {
            id: "stop".to_owned(),
            label: labels.stop.clone(),
            hint: None,
            fix: false,
        });
    }

    let hint = state.keys.join(if mac { " " } else { " + " });
    list.push(MenuEntry::Action {
        id: "show".to_owned(),
        label: labels.ask.clone(),
        hint: if hint.is_empty() { None } else { Some(hint) },
        fix: false,
    });

    if !state.busy
        && let Some(listening) = state.listening
    {
        if listening {
            list.push(MenuEntry::Action {
                id: "stop".to_owned(),
                label: labels.stop_listening.clone(),
                hint: None,
                fix: false,
            });
        } else {
            list.push(MenuEntry::Action {
                id: "listen".to_owned(),
                label: labels.start_listening.clone(),
                hint: None,
                fix: false,
            });
        }
    }

    list.push(MenuEntry::Separator);

    if state.settings {
        list.push(MenuEntry::Action {
            id: "settings".to_owned(),
            label: labels.settings.clone(),
            hint: mac.then(|| "⌘ ,".to_owned()),
            fix: false,
        });
    }

    if state.updates {
        list.push(MenuEntry::Action {
            id: "updates".to_owned(),
            label: if state.update_ready {
                labels.restart_to_update.clone()
            } else {
                labels.check_for_updates.clone()
            },
            hint: None,
            fix: false,
        });
    }

    if !list.last().is_some_and(MenuEntry::is_separator) {
        list.push(MenuEntry::Separator);
    }

    list.push(MenuEntry::Action {
        id: "quit".to_owned(),
        label: labels.quit.clone(),
        hint: mac.then(|| "⌘ Q".to_owned()),
        fix: false,
    });

    list
}

/// Converts menu entries into a native OS menu template (stripping hints and fix badges).
#[must_use]
pub fn build_system_menu_template(items: &[MenuEntry]) -> Vec<SystemMenuTemplateItem> {
    items
        .iter()
        .map(|item| match item {
            MenuEntry::Separator => SystemMenuTemplateItem::Separator,
            MenuEntry::Action { id, label, .. } => SystemMenuTemplateItem::Item {
                id: id.clone(),
                label: label.clone(),
            },
        })
        .collect()
}

/// Builds the Windows taskbar Jump List user tasks (`show`, `settings`, `stop`).
#[must_use]
pub fn build_windows_user_tasks(
    exec_path: &str,
    app_path: &str,
    is_packaged: bool,
    labels: &PresenceLabels,
) -> Vec<WindowsTaskbarTask> {
    let make_task = |id: &str, title: &str| {
        let arguments = if is_packaged {
            format!("--{id}")
        } else {
            format!("\"{app_path}\" --{id}")
        };
        WindowsTaskbarTask {
            program: exec_path.to_owned(),
            arguments,
            title: title.to_owned(),
            description: title.to_owned(),
            icon_path: exec_path.to_owned(),
            icon_index: 0,
        }
    };

    vec![
        make_task("show", &labels.ask),
        make_task("settings", &labels.settings),
        make_task("stop", &labels.stop),
    ]
}

/// JavaScript-compatible `Math.round` (halfway values round toward `+∞`).
#[inline]
fn js_round(value: f64) -> i32 {
    (value + 0.5).floor() as i32
}

/// Places a popup menu of `size` next to its tray `icon`, clamped 10px inside
/// the display's `work_area` horizontally and on the bottom (or 5px below top).
///
/// Exact port of `beside(icon, size, displayAt)` in OpenSky's `app/presence.js`.
#[must_use]
pub fn beside(
    icon: ScreenRect,
    size: ScreenSize,
    display_at: impl FnOnce(ScreenPoint) -> DisplayMetrics,
) -> ScreenRect {
    let middle = ScreenPoint {
        x: js_round(f64::from(icon.x) + f64::from(icon.width) / 2.0),
        y: js_round(f64::from(icon.y) + f64::from(icon.height) / 2.0),
    };
    let DisplayMetrics { bounds, work_area } = display_at(middle);
    let top = f64::from(middle.y) < f64::from(bounds.y) + f64::from(bounds.height) / 2.0;

    let x = (work_area.x + 10).max(
        (middle.x - js_round(f64::from(size.width) / 2.0))
            .min(work_area.x + work_area.width - size.width - 10),
    );

    let y = if top {
        (work_area.y + 5).max(icon.y + icon.height + 5)
    } else {
        (work_area.y + work_area.height - size.height - 10).min(icon.y - size.height - 10)
    };

    ScreenRect {
        x,
        y,
        width: size.width,
        height: size.height,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingMacDockApply {
    request_id: u64,
    target_mode: PresenceMode,
    bar: bool,
    dock: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveMenuState {
    id: u64,
    loading: bool,
    pending_show: bool,
    visible: bool,
}

/// Pure-Rust state machine managing tray icon, tooltip, Dock/taskbar presence,
/// and custom popup menu lifecycle.
#[derive(Debug, Clone)]
pub struct PresenceStateMachine {
    config: PresenceConfig,
    state: PresenceStateSnapshot,
    tooltip: String,
    choice: Option<PresenceMode>,
    quitting: bool,
    tray_created: bool,
    anchor_created: bool,
    next_id: u64,
    pending_mac_dock: Option<PendingMacDockApply>,
    menu: Option<ActiveMenuState>,
    last_hidden_ms: Option<u64>,
    clicked_point: Option<ScreenPoint>,
}

impl PresenceStateMachine {
    /// Creates a new presence state machine with the given configuration and initial state.
    #[must_use]
    pub fn new(config: PresenceConfig, initial_state: PresenceStateSnapshot) -> Self {
        let tooltip = config.labels.app_name.clone();
        Self {
            config,
            state: initial_state,
            tooltip,
            choice: None,
            quitting: false,
            tray_created: false,
            anchor_created: false,
            next_id: 1,
            pending_mac_dock: None,
            menu: None,
            last_hidden_ms: None,
            clicked_point: None,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Returns the configured platform.
    #[must_use]
    pub const fn platform(&self) -> PresencePlatform {
        self.config.platform
    }

    /// Returns the current tooltip string.
    #[must_use]
    pub fn tooltip(&self) -> &str {
        &self.tooltip
    }

    /// Returns the currently selected presence mode, if [`Self::apply`] has been called.
    #[must_use]
    pub const fn choice(&self) -> Option<PresenceMode> {
        self.choice
    }

    /// Returns whether the application is in the quitting state.
    #[must_use]
    pub const fn is_quitting(&self) -> bool {
        self.quitting
    }

    /// Returns whether a tray icon is currently active.
    #[must_use]
    pub const fn has_tray(&self) -> bool {
        self.tray_created
    }

    /// Returns whether the Windows taskbar anchor window is currently active.
    #[must_use]
    pub const fn has_taskbar_anchor(&self) -> bool {
        self.anchor_created
    }

    /// Returns the current popup menu window ID, if one exists.
    #[must_use]
    pub fn active_menu_id(&self) -> Option<u64> {
        self.menu.map(|m| m.id)
    }

    /// Returns whether the popup menu window is currently visible.
    #[must_use]
    pub fn is_menu_visible(&self) -> bool {
        self.menu.is_some_and(|m| m.visible)
    }

    /// Returns the current state snapshot.
    #[must_use]
    pub const fn state(&self) -> &PresenceStateSnapshot {
        &self.state
    }

    /// Updates the state snapshot and returns any refresh effects for native system menus.
    pub fn update_state(&mut self, state: PresenceStateSnapshot) -> Vec<PresenceEffect> {
        self.state = state;
        self.refresh()
    }

    /// Computes the current menu entries for this state machine.
    #[must_use]
    pub fn current_entries(&self) -> Vec<MenuEntry> {
        entries(&self.state, self.config.platform, &self.config.labels)
    }

    /// Computes the current native OS menu template.
    #[must_use]
    pub fn template(&self) -> Vec<SystemMenuTemplateItem> {
        build_system_menu_template(&self.current_entries())
    }

    /// Dispatches `id` only if the current menu actually offered it.
    ///
    /// Prevents untrusted popup renderer pages from invoking arbitrary actions.
    pub fn pick(&self, id: &str) -> Option<PresenceEffect> {
        let offered = self
            .current_entries()
            .iter()
            .any(|item| item.id() == Some(id));
        offered.then(|| PresenceEffect::Choose(id.to_owned()))
    }

    /// Clicking the tray icon performs the same action as `"Ask ..."` (`show`).
    #[must_use]
    pub fn open(&self) -> PresenceEffect {
        PresenceEffect::Choose("show".to_owned())
    }

    /// Marks the app as quitting (mirroring Electron's `app.on("before-quit")`).
    pub fn on_before_quit(&mut self) {
        self.quitting = true;
    }

    /// Applies a presence mode (`bar`, `dock`, or `both`).
    ///
    /// On macOS when `dock` is enabled (`Dock` or `Both`), this emits
    /// `SetMacActivationPolicyRegular` and `ShowMacDock { request_id }` and
    /// suspends the rest of the transition until the host calls
    /// [`Self::finish_mac_dock_apply`], faithfully preserving the async race
    /// guard against `quitting` and superseded `choice` changes in `presence.js`.
    pub fn apply(&mut self, mode: PresenceMode) -> Vec<PresenceEffect> {
        self.choice = Some(mode);
        let platform = self.config.platform;
        let bar = if platform.is_linux() {
            true
        } else {
            mode != PresenceMode::Dock
        };
        let dock = mode != PresenceMode::Bar;

        if platform.is_mac() && dock {
            let request_id = self.alloc_id();
            self.pending_mac_dock = Some(PendingMacDockApply {
                request_id,
                target_mode: mode,
                bar,
                dock,
            });
            return vec![
                PresenceEffect::SetMacActivationPolicyRegular,
                PresenceEffect::ShowMacDock { request_id },
            ];
        }

        self.pending_mac_dock = None;
        self.complete_apply(bar, dock)
    }

    /// Completes a pending macOS Dock transition started by [`Self::apply`].
    ///
    /// - `dock_visible`: whether `app.dock.isVisible()` is true after showing the Dock.
    /// - `icon_applied`: whether setting the full-resolution Dock icon succeeded.
    ///
    /// If either `dock_visible` or `icon_applied` is `false`, the menu bar tray
    /// is forced on (`bar = true`) so the user is never stranded without an entry point.
    pub fn finish_mac_dock_apply(
        &mut self,
        request_id: u64,
        dock_visible: bool,
        icon_applied: bool,
    ) -> Vec<PresenceEffect> {
        let Some(pending) = self.pending_mac_dock else {
            return Vec::new();
        };
        if pending.request_id != request_id {
            return Vec::new();
        }
        self.pending_mac_dock = None;

        if self.quitting {
            return Vec::new();
        }

        if self.choice != Some(pending.target_mode) {
            if self.choice == Some(PresenceMode::Bar) {
                return vec![PresenceEffect::HideMacDock];
            }
            return Vec::new();
        }

        let mut effects = vec![PresenceEffect::SetMacDockIcon];
        let mut bar = pending.bar;
        if !icon_applied || !dock_visible {
            bar = true;
        }
        effects.extend(self.complete_apply(bar, pending.dock));
        effects
    }

    fn complete_apply(&mut self, bar: bool, dock: bool) -> Vec<PresenceEffect> {
        let mut effects = Vec::new();
        let platform = self.config.platform;

        if bar && !self.tray_created {
            self.tray_created = true;
            let context_menu = platform.is_linux().then(|| self.template());
            effects.push(PresenceEffect::CreateTray {
                tooltip: self.tooltip.clone(),
                icon_size: TRAY_ICON_SIZE,
                context_menu,
            });
        } else if !bar && self.tray_created {
            self.tray_created = false;
            effects.push(PresenceEffect::DestroyTray);
        }

        if platform.is_mac() && !dock {
            effects.push(PresenceEffect::HideMacDock);
        }

        if platform.is_windows() {
            effects.extend(self.apply_windows_taskbar(dock));
            effects.push(PresenceEffect::SetWindowsUserTasks(
                build_windows_user_tasks(
                    &self.config.exec_path,
                    &self.config.app_path,
                    self.config.is_packaged,
                    &self.config.labels,
                ),
            ));
        }

        effects.extend(self.refresh());
        effects
    }

    fn apply_windows_taskbar(&mut self, on: bool) -> Vec<PresenceEffect> {
        if !on {
            if self.anchor_created {
                self.anchor_created = false;
                return vec![PresenceEffect::DestroyTaskbarAnchor];
            }
            return Vec::new();
        }
        if self.anchor_created {
            return Vec::new();
        }
        self.anchor_created = true;
        vec![PresenceEffect::CreateTaskbarAnchor {
            title: self.config.labels.app_name.clone(),
        }]
    }

    /// Updates the tray tooltip and refreshes native OS menus.
    pub fn set_tooltip(&mut self, text: impl Into<String>) -> Vec<PresenceEffect> {
        let text = text.into();
        self.tooltip = text.clone();
        let mut effects = Vec::new();
        if self.tray_created {
            effects.push(PresenceEffect::SetTrayTooltip(text));
        }
        effects.extend(self.refresh());
        effects
    }

    /// Refreshes native system menus (macOS Dock menu, or Linux tray context menu).
    #[must_use]
    pub fn refresh(&self) -> Vec<PresenceEffect> {
        if self.config.platform.is_mac() {
            vec![PresenceEffect::SetMacDockMenu(self.template())]
        } else if self.config.platform.is_linux() && self.tray_created {
            vec![PresenceEffect::SetTrayContextMenu(self.template())]
        } else {
            Vec::new()
        }
    }

    /// Handles a primary (left) click on the tray / menu bar icon.
    ///
    /// - macOS: opens/toggles the popup menu.
    /// - Windows / Linux: opens the main bar (`Choose("show")`).
    pub fn on_tray_click(
        &mut self,
        now_ms: u64,
        cursor_pos: Option<ScreenPoint>,
    ) -> Vec<PresenceEffect> {
        if self.config.platform.is_mac() {
            self.popup(now_ms, cursor_pos)
        } else {
            vec![self.open()]
        }
    }

    /// Handles a secondary (right) click on the tray / menu bar icon.
    ///
    /// - macOS / Windows: opens/toggles the custom popup menu.
    /// - Linux: handled natively by the OS context menu (no-op here).
    pub fn on_tray_right_click(
        &mut self,
        now_ms: u64,
        cursor_pos: Option<ScreenPoint>,
    ) -> Vec<PresenceEffect> {
        if self.config.platform.is_linux() {
            Vec::new()
        } else {
            self.popup(now_ms, cursor_pos)
        }
    }

    /// Handles the Windows taskbar anchor window being restored by a taskbar click.
    pub fn on_taskbar_anchor_restore(&self) -> Vec<PresenceEffect> {
        if !self.anchor_created {
            return Vec::new();
        }
        vec![PresenceEffect::MinimizeTaskbarAnchor, self.open()]
    }

    /// Handles the Windows taskbar anchor window receiving a close request.
    ///
    /// If not already quitting, prevents the close and dispatches `Choose("quit")`.
    pub fn on_taskbar_anchor_close(&self) -> Vec<PresenceEffect> {
        if self.quitting {
            return Vec::new();
        }
        vec![
            PresenceEffect::PreventTaskbarAnchorClose,
            PresenceEffect::Choose("quit".to_owned()),
        ]
    }

    /// Opens or toggles the custom popup menu window.
    pub fn popup(&mut self, now_ms: u64, cursor_pos: Option<ScreenPoint>) -> Vec<PresenceEffect> {
        if let Some(menu) = self.menu {
            if menu.visible {
                return vec![PresenceEffect::HideMenu { menu_id: menu.id }];
            }
            if let Some(hidden_at) = self.last_hidden_ms
                && now_ms.saturating_sub(hidden_at) < MENU_HIDE_DEBOUNCE_MS
            {
                return Vec::new();
            }
        }

        // Windows closes the overflow hidden-icons panel before the menu is ready;
        // remember the click point in case tray bounds collapse to 0x0.
        self.clicked_point = if self.config.platform.is_windows() {
            cursor_pos
        } else {
            None
        };

        let mut effects = Vec::new();
        let menu = match self.menu {
            Some(existing) => existing,
            None => {
                let menu_id = self.alloc_id();
                let created = ActiveMenuState {
                    id: menu_id,
                    loading: true,
                    pending_show: true,
                    visible: false,
                };
                self.menu = Some(created);
                effects.push(PresenceEffect::CreatePopupMenu(PopupMenuSpec {
                    menu_id,
                    width: MENU_WIDTH,
                    height: MENU_INITIAL_HEIGHT,
                    has_shadow: self.config.platform.is_mac(),
                    mac_panel: self.config.platform.is_mac(),
                    always_on_top_level: "pop-up-menu".to_owned(),
                    visible_on_all_workspaces: true,
                    visible_on_full_screen: true,
                    skip_transform_process_type: true,
                }));
                created
            }
        };

        if menu.loading {
            if let Some(active) = self.menu.as_mut() {
                active.pending_show = true;
            }
        } else {
            effects.push(self.build_send_items_effect(menu.id));
        }

        effects
    }

    /// Handles the popup menu finishing its initial document/view load (`did-finish-load`).
    pub fn on_menu_finished_load(&mut self, menu_id: u64) -> Vec<PresenceEffect> {
        let Some(active) = self.menu.as_mut() else {
            return Vec::new();
        };
        if active.id != menu_id {
            return Vec::new();
        }
        active.loading = false;
        if active.pending_show {
            active.pending_show = false;
            vec![self.build_send_items_effect(menu_id)]
        } else {
            Vec::new()
        }
    }

    /// Handles the popup menu reporting its measured content height (`menu:size`).
    ///
    /// Computes placement via [`beside`] and emits `SetMenuBounds` (twice on
    /// Windows for cross-DPI scaling), `ShowMenu`, and `FocusMenu`.
    pub fn on_menu_size(
        &mut self,
        menu_id: u64,
        height: f64,
        tray_bounds: ScreenRect,
        display_at: impl FnOnce(ScreenPoint) -> DisplayMetrics,
    ) -> Vec<PresenceEffect> {
        let Some(active) = self.menu.as_mut() else {
            return Vec::new();
        };
        if active.id != menu_id || !self.tray_created || !height.is_finite() {
            return Vec::new();
        }

        let icon = if tray_bounds.is_non_empty() {
            tray_bounds
        } else if let Some(clicked) = self.clicked_point {
            ScreenRect::new(clicked.x, clicked.y, 0, 0)
        } else {
            tray_bounds
        };

        let measured_height = height.ceil() as i32;
        let bounds = beside(
            icon,
            ScreenSize {
                width: MENU_WIDTH,
                height: measured_height,
            },
            display_at,
        );

        active.visible = true;
        let mut effects = vec![PresenceEffect::SetMenuBounds { menu_id, bounds }];
        // Between displays with different DPI scales, Windows sizes the window
        // for the previous monitor on the first call.
        if self.config.platform.is_windows() {
            effects.push(PresenceEffect::SetMenuBounds { menu_id, bounds });
        }
        effects.push(PresenceEffect::ShowMenu { menu_id });
        effects.push(PresenceEffect::FocusMenu { menu_id });
        effects
    }

    /// Handles the user clicking an item inside the custom popup menu (`menu:choose`).
    pub fn on_menu_choose(&mut self, menu_id: u64, id: &str) -> Vec<PresenceEffect> {
        let Some(active) = self.menu else {
            return Vec::new();
        };
        if active.id != menu_id {
            return Vec::new();
        }
        let mut effects = vec![PresenceEffect::HideMenu { menu_id }];
        if !id.is_empty()
            && let Some(chosen) = self.pick(id)
        {
            effects.push(chosen);
        }
        effects
    }

    /// Handles popup menu blur (hides the menu).
    pub fn on_menu_blur(&mut self, menu_id: u64) -> Vec<PresenceEffect> {
        let Some(active) = self.menu else {
            return Vec::new();
        };
        if active.id != menu_id {
            return Vec::new();
        }
        vec![PresenceEffect::HideMenu { menu_id }]
    }

    /// Handles popup menu hidden confirmation, recording the timestamp for debounce.
    pub fn on_menu_hidden(&mut self, menu_id: u64, now_ms: u64) {
        if let Some(active) = self.menu.as_mut()
            && active.id == menu_id
        {
            active.visible = false;
            self.last_hidden_ms = Some(now_ms);
        }
    }

    /// Handles popup menu window closure.
    pub fn on_menu_closed(&mut self, menu_id: u64) {
        if self.menu.is_some_and(|m| m.id == menu_id) {
            self.menu = None;
        }
    }

    /// Handles renderer process crash (`render-process-gone`): retires the broken
    /// window so the next click creates a fresh one.
    pub fn on_menu_render_process_gone(&mut self, menu_id: u64) -> Vec<PresenceEffect> {
        if self.discard_menu(menu_id) {
            vec![PresenceEffect::DestroyMenu { menu_id }]
        } else {
            Vec::new()
        }
    }

    /// Handles popup menu load failure: destroys the broken window and falls back
    /// to the OS native context menu if a tray icon exists.
    pub fn on_menu_load_failed(&mut self, menu_id: u64) -> Vec<PresenceEffect> {
        if !self.discard_menu(menu_id) {
            return Vec::new();
        }
        let mut effects = vec![PresenceEffect::DestroyMenu { menu_id }];
        if self.tray_created {
            effects.push(PresenceEffect::PopUpTrayContextMenu(self.template()));
        }
        effects
    }

    fn discard_menu(&mut self, menu_id: u64) -> bool {
        if self.menu.is_some_and(|m| m.id == menu_id) {
            self.menu = None;
            true
        } else {
            false
        }
    }

    fn build_send_items_effect(&self, menu_id: u64) -> PresenceEffect {
        PresenceEffect::SendMenuItems {
            menu_id,
            payload: MenuPopupPayload {
                platform: self.config.platform,
                state_text: self.state.status_text.clone(),
                kind: self.state.status_kind,
                items: self.current_entries(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_display() -> DisplayMetrics {
        DisplayMetrics {
            bounds: ScreenRect::new(0, 0, 1920, 1080),
            work_area: ScreenRect::new(0, 0, 1920, 1040),
        }
    }

    fn win_config() -> PresenceConfig {
        PresenceConfig {
            platform: PresencePlatform::Windows,
            labels: PresenceLabels::for_app_name("SkyStrike"),
            exec_path: r"C:\Program Files\SkyStrike\skystrike.exe".to_owned(),
            app_path: r"C:\Dev\SkyStrike".to_owned(),
            is_packaged: true,
        }
    }

    fn mac_config() -> PresenceConfig {
        PresenceConfig {
            platform: PresencePlatform::MacOs,
            labels: PresenceLabels::for_app_name("SkyStrike"),
            exec_path: "/Applications/SkyStrike.app/Contents/MacOS/SkyStrike".to_owned(),
            app_path: "/Applications/SkyStrike.app".to_owned(),
            is_packaged: true,
        }
    }

    fn linux_config() -> PresenceConfig {
        PresenceConfig {
            platform: PresencePlatform::Linux,
            labels: PresenceLabels::for_app_name("SkyStrike"),
            exec_path: "/usr/bin/skystrike".to_owned(),
            app_path: "/usr/share/skystrike".to_owned(),
            is_packaged: true,
        }
    }

    #[test]
    fn entries_idle_windows_layout_and_shortcuts() {
        let state = PresenceStateSnapshot {
            busy: false,
            listening: Some(false),
            fix: None,
            keys: vec!["Ctrl".into(), "Space".into()],
            updates: true,
            update_ready: false,
            settings: true,
            status_text: "Ready".into(),
            status_kind: PresenceStatusKind::Ready,
        };
        let list = entries(
            &state,
            PresencePlatform::Windows,
            &PresenceLabels::default(),
        );
        assert_eq!(
            list,
            vec![
                MenuEntry::Action {
                    id: "show".into(),
                    label: "Ask SkyStrike".into(),
                    hint: Some("Ctrl + Space".into()),
                    fix: false,
                },
                MenuEntry::Action {
                    id: "listen".into(),
                    label: "Start listening".into(),
                    hint: None,
                    fix: false,
                },
                MenuEntry::Separator,
                MenuEntry::Action {
                    id: "settings".into(),
                    label: "Settings…".into(),
                    hint: None,
                    fix: false,
                },
                MenuEntry::Action {
                    id: "updates".into(),
                    label: "Check for updates".into(),
                    hint: None,
                    fix: false,
                },
                MenuEntry::Separator,
                MenuEntry::Action {
                    id: "quit".into(),
                    label: "Quit SkyStrike".into(),
                    hint: None,
                    fix: false,
                },
            ]
        );
    }

    #[test]
    fn entries_busy_with_fix_and_update_ready_on_macos() {
        let state = PresenceStateSnapshot {
            busy: true,
            listening: Some(true),
            fix: Some(FixAction::new("access", "Turn on access")),
            keys: vec!["⌥".into(), "Space".into()],
            updates: true,
            update_ready: true,
            settings: true,
            status_text: "Working".into(),
            status_kind: PresenceStatusKind::Busy,
        };
        let list = entries(&state, PresencePlatform::MacOs, &PresenceLabels::default());
        // Fix comes first, then Stop (busy suppresses listening entry), then Ask with space-joined hint.
        assert_eq!(list[0].id(), Some("access"));
        assert_eq!(list[1].id(), Some("stop"));
        assert_eq!(
            list[2],
            MenuEntry::Action {
                id: "show".into(),
                label: "Ask SkyStrike".into(),
                hint: Some("⌥ Space".into()),
                fix: false,
            }
        );
        assert!(list[3].is_separator());
        assert_eq!(
            list[4],
            MenuEntry::Action {
                id: "settings".into(),
                label: "Settings…".into(),
                hint: Some("⌘ ,".into()),
                fix: false,
            }
        );
        assert_eq!(
            list[5],
            MenuEntry::Action {
                id: "updates".into(),
                label: "Restart to update".into(),
                hint: None,
                fix: false,
            }
        );
        assert!(list[6].is_separator());
        assert_eq!(
            list[7],
            MenuEntry::Action {
                id: "quit".into(),
                label: "Quit SkyStrike".into(),
                hint: Some("⌘ Q".into()),
                fix: false,
            }
        );
    }

    #[test]
    fn entries_no_duplicate_separator_when_settings_and_updates_absent() {
        let state = PresenceStateSnapshot {
            busy: false,
            listening: None,
            fix: None,
            keys: vec![],
            updates: false,
            update_ready: false,
            settings: false,
            status_text: "Ready".into(),
            status_kind: PresenceStatusKind::Ready,
        };
        let list = entries(&state, PresencePlatform::Linux, &PresenceLabels::default());
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].id(), Some("show"));
        assert!(list[1].is_separator());
        assert_eq!(list[2].id(), Some("quit"));
    }

    #[test]
    fn entries_listening_true_offers_stop_listening() {
        let state = PresenceStateSnapshot {
            busy: false,
            listening: Some(true),
            ..PresenceStateSnapshot::default()
        };
        let list = entries(
            &state,
            PresencePlatform::Windows,
            &PresenceLabels::default(),
        );
        assert_eq!(
            list[1],
            MenuEntry::Action {
                id: "stop".into(),
                label: "Stop listening".into(),
                hint: None,
                fix: false,
            }
        );
    }

    #[test]
    fn beside_places_below_top_menu_bar_and_clamps_right_edge() {
        let icon = ScreenRect::new(1860, 0, 24, 24);
        let placed = beside(
            icon,
            ScreenSize {
                width: 250,
                height: 220,
            },
            |_| DisplayMetrics {
                bounds: ScreenRect::new(0, 0, 1920, 1080),
                work_area: ScreenRect::new(0, 24, 1920, 1056),
            },
        );
        // Clamped 10px inside right edge: 1920 - 250 - 10 = 1660
        assert_eq!(placed.x, 1660);
        // Below top bar: max(24 + 5, 0 + 24 + 5) = 29
        assert_eq!(placed.y, 29);
        assert_eq!(placed.width, 250);
        assert_eq!(placed.height, 220);
    }

    #[test]
    fn beside_places_above_bottom_windows_taskbar() {
        let icon = ScreenRect::new(1720, 1044, 24, 32);
        let placed = beside(
            icon,
            ScreenSize {
                width: 250,
                height: 200,
            },
            |_| standard_display(),
        );
        // middle.x = 1732; 1732 - 125 = 1607 (within [10, 1660])
        assert_eq!(placed.x, 1607);
        // min(1040 - 200 - 10, 1044 - 200 - 10) = min(830, 834) = 830
        assert_eq!(placed.y, 830);
    }

    #[test]
    fn beside_handles_negative_secondary_monitor_coordinates() {
        let icon = ScreenRect::new(-1910, 10, 20, 20);
        let placed = beside(
            icon,
            ScreenSize {
                width: 250,
                height: 150,
            },
            |_| DisplayMetrics {
                bounds: ScreenRect::new(-1920, 0, 1920, 1080),
                work_area: ScreenRect::new(-1920, 30, 1920, 1050),
            },
        );
        // Clamped 10px from left edge of negative monitor: -1920 + 10 = -1910
        assert_eq!(placed.x, -1910);
        // max(30 + 5, 10 + 20 + 5) = 35
        assert_eq!(placed.y, 35);
    }

    #[test]
    fn windows_user_tasks_packaged_vs_unpackaged() {
        let labels = PresenceLabels::for_app_name("SkyStrike");
        let packaged = build_windows_user_tasks(r"C:\app\sky.exe", r"C:\src", true, &labels);
        assert_eq!(packaged.len(), 3);
        assert_eq!(packaged[0].arguments, "--show");
        assert_eq!(packaged[1].arguments, "--settings");
        assert_eq!(packaged[2].arguments, "--stop");

        let dev = build_windows_user_tasks(r"C:\node\electron.exe", r"C:\src\app", false, &labels);
        assert_eq!(dev[0].arguments, r#""C:\src\app" --show"#);
        assert_eq!(dev[1].arguments, r#""C:\src\app" --settings"#);
        assert_eq!(dev[2].arguments, r#""C:\src\app" --stop"#);
    }

    #[test]
    fn windows_apply_modes_manage_tray_and_taskbar_anchor() {
        let mut sm = PresenceStateMachine::new(win_config(), PresenceStateSnapshot::default());

        let effects = sm.apply(PresenceMode::Both);
        assert!(sm.has_tray());
        assert!(sm.has_taskbar_anchor());
        let has_tray = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::CreateTray { .. }));
        let has_anchor = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::CreateTaskbarAnchor { .. }));
        let has_tasks = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::SetWindowsUserTasks(_)));
        assert!(has_tray);
        assert!(has_anchor);
        assert!(has_tasks);

        // Switch to Bar-only: destroys taskbar anchor, keeps tray.
        let effects = sm.apply(PresenceMode::Bar);
        assert!(sm.has_tray());
        assert!(!sm.has_taskbar_anchor());
        assert!(effects.contains(&PresenceEffect::DestroyTaskbarAnchor));
        assert!(!effects.contains(&PresenceEffect::DestroyTray));

        // Switch to Dock-only: destroys tray, re-creates taskbar anchor.
        let effects = sm.apply(PresenceMode::Dock);
        assert!(!sm.has_tray());
        assert!(sm.has_taskbar_anchor());
        assert!(effects.contains(&PresenceEffect::DestroyTray));
        let recreated_anchor = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::CreateTaskbarAnchor { .. }));
        assert!(recreated_anchor);
    }

    #[test]
    fn windows_taskbar_anchor_restore_and_close_guards() {
        let mut sm = PresenceStateMachine::new(win_config(), PresenceStateSnapshot::default());
        sm.apply(PresenceMode::Both);

        assert_eq!(
            sm.on_taskbar_anchor_restore(),
            vec![
                PresenceEffect::MinimizeTaskbarAnchor,
                PresenceEffect::Choose("show".into()),
            ]
        );

        assert_eq!(
            sm.on_taskbar_anchor_close(),
            vec![
                PresenceEffect::PreventTaskbarAnchorClose,
                PresenceEffect::Choose("quit".into()),
            ]
        );

        sm.on_before_quit();
        assert!(sm.on_taskbar_anchor_close().is_empty());
    }

    #[test]
    fn macos_dock_apply_race_and_fallback_to_bar() {
        let mut sm = PresenceStateMachine::new(mac_config(), PresenceStateSnapshot::default());

        // Start Dock-only apply.
        let effects = sm.apply(PresenceMode::Dock);
        assert_eq!(effects.len(), 2);
        assert_eq!(effects[0], PresenceEffect::SetMacActivationPolicyRegular);
        let req_id = match effects[1] {
            PresenceEffect::ShowMacDock { request_id } => request_id,
            ref other => panic!("unexpected mac apply effect: {other:?}"),
        };

        // If dock stays hidden or icon fails, tray is forced on as a safety fallback.
        let finish = sm.finish_mac_dock_apply(req_id, false, true);
        assert!(sm.has_tray());
        assert!(finish.contains(&PresenceEffect::SetMacDockIcon));
        let created_tray = finish
            .iter()
            .any(|e| matches!(e, PresenceEffect::CreateTray { .. }));
        assert!(created_tray);

        // Race: user switches to Bar while ShowMacDock is in-flight.
        let effects = sm.apply(PresenceMode::Both);
        let req_id_2 = match effects[1] {
            PresenceEffect::ShowMacDock { request_id } => request_id,
            _ => unreachable!(),
        };
        let _ = sm.apply(PresenceMode::Bar);
        // Stale request is ignored because pending_mac_dock was cleared.
        assert!(sm.finish_mac_dock_apply(req_id_2, true, true).is_empty());
    }

    #[test]
    fn linux_always_keeps_tray_even_for_dock_mode() {
        let mut sm = PresenceStateMachine::new(linux_config(), PresenceStateSnapshot::default());
        let effects = sm.apply(PresenceMode::Dock);
        assert!(sm.has_tray());
        assert!(effects.iter().any(|e| matches!(
            e,
            PresenceEffect::CreateTray {
                context_menu: Some(_),
                ..
            }
        )));
    }

    #[test]
    fn popup_lifecycle_debounce_windows_cursor_fallback_and_double_bounds() {
        let mut sm = PresenceStateMachine::new(win_config(), PresenceStateSnapshot::default());
        sm.apply(PresenceMode::Both);

        // Right-click opens popup and creates menu window.
        let effects = sm.on_tray_right_click(1_000, Some(ScreenPoint { x: 1700, y: 1050 }));
        let menu_id = sm.active_menu_id().expect("menu created");
        assert!(effects.iter().any(
            |e| matches!(e, PresenceEffect::CreatePopupMenu(spec) if spec.menu_id == menu_id)
        ));

        // Finish load sends items.
        let load_effects = sm.on_menu_finished_load(menu_id);
        assert!(matches!(
            load_effects.as_slice(),
            [PresenceEffect::SendMenuItems { menu_id: id, .. }] if *id == menu_id
        ));

        // Menu reports size; empty tray bounds fall back to cursor point, and Windows emits SetMenuBounds twice.
        let size_effects = sm.on_menu_size(menu_id, 180.2, ScreenRect::new(0, 0, 0, 0), |_| {
            standard_display()
        });
        let set_bounds_count = size_effects
            .iter()
            .filter(|e| matches!(e, PresenceEffect::SetMenuBounds { .. }))
            .count();
        assert_eq!(set_bounds_count, 2);
        assert!(sm.is_menu_visible());

        // Clicking again while visible hides it.
        let hide_effects = sm.popup(1_100, None);
        assert_eq!(hide_effects, vec![PresenceEffect::HideMenu { menu_id }]);

        // Confirm hidden at t=1100; clicking at t=1200 (<250ms) is debounced.
        sm.on_menu_hidden(menu_id, 1_100);
        assert!(sm.popup(1_200, None).is_empty());

        // Clicking at t=1400 (>=250ms) re-opens immediately without recreating window.
        let reopen_effects = sm.popup(1_400, None);
        assert!(matches!(
            reopen_effects.as_slice(),
            [PresenceEffect::SendMenuItems { menu_id: id, .. }] if *id == menu_id
        ));
    }

    #[test]
    fn pick_rejects_unoffered_action_ids() {
        let mut sm = PresenceStateMachine::new(
            win_config(),
            PresenceStateSnapshot {
                settings: false,
                updates: false,
                ..PresenceStateSnapshot::default()
            },
        );
        sm.apply(PresenceMode::Bar);
        sm.popup(500, None);
        let menu_id = sm.active_menu_id().unwrap();

        // "settings" is not in the menu, so on_menu_choose hides the menu but does NOT dispatch Choose.
        let effects = sm.on_menu_choose(menu_id, "settings");
        assert_eq!(effects, vec![PresenceEffect::HideMenu { menu_id }]);

        // "quit" IS in the menu, so it hides AND dispatches Choose("quit").
        let effects = sm.on_menu_choose(menu_id, "quit");
        assert_eq!(
            effects,
            vec![
                PresenceEffect::HideMenu { menu_id },
                PresenceEffect::Choose("quit".into()),
            ]
        );
    }

    #[test]
    fn menu_load_failure_discards_window_and_falls_back_to_system_menu() {
        let mut sm = PresenceStateMachine::new(mac_config(), PresenceStateSnapshot::default());
        sm.apply(PresenceMode::Bar);
        sm.on_tray_click(1_000, None);
        let menu_id = sm.active_menu_id().unwrap();

        let effects = sm.on_menu_load_failed(menu_id);
        assert!(sm.active_menu_id().is_none());
        assert!(effects.contains(&PresenceEffect::DestroyMenu { menu_id }));
        let fell_back = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::PopUpTrayContextMenu(_)));
        assert!(fell_back);
    }

    #[test]
    fn tooltip_update_emits_tray_tooltip_and_refreshes_native_menu() {
        let mut sm = PresenceStateMachine::new(linux_config(), PresenceStateSnapshot::default());
        sm.apply(PresenceMode::Bar);
        let effects = sm.set_tooltip("SkyStrike · Listening");
        assert_eq!(sm.tooltip(), "SkyStrike · Listening");
        assert!(effects.contains(&PresenceEffect::SetTrayTooltip(
            "SkyStrike · Listening".into()
        )));
        let refreshed_ctx = effects
            .iter()
            .any(|e| matches!(e, PresenceEffect::SetTrayContextMenu(_)));
        assert!(refreshed_ctx);
    }
}
