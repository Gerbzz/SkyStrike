//! Accessibility search, focus/menu inspection, cover-window geometry, and
//! streaming PCM16 voice playback for live voice + screen sessions.
//!
//! Clean-room pure-Rust port of Freefall's `FreefallClient/LiveSupport.swift`:
//! - [`AxContainer`]: identity-compared accessibility container handle for
//!   [`FocusGuard`].
//! - [`MenuSnapshot`] / [`MenuItemSnapshot`]: open-menu snapshot (menu handle
//!   plus item titles and global frames) for open-menu stale checks.
//! - [`AxSearch`]: target-scoped accessibility tree walker (`ax.query` and
//!   element-table collection), transient overlay discovery (menus, popovers,
//!   sheets, dialogs), keyboard focus & open-menu selection tracking, focus
//!   container/opener resolution, `field_focus` delegation to [`FocusGuard`],
//!   and frame-pixel window/cover rectangles.
//! - [`VoicePlayer`] & [`AudioOutputBackend`]: thread-safe 24 kHz mono PCM16LE
//!   streaming audio player with barge-in [`VoicePlayer::flush`], engine-stop
//!   recovery, and RMS/dBFS level metering ([`audio_rms`], [`audio_level`]).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use skystrike_core::ff_elements::WireElement;
use skystrike_core::ff_focus_guard::{
    ContainerLayer, DEFAULT_CONTAINER_WALK_LIMIT, FieldFocus, FocusGuard, container_layer,
};
use skystrike_core::ff_mapping::Mapping;
use thiserror::Error;

/// Re-export of the wire accessibility element struct (`AXElementInfo` in Freefall).
pub type AxElementInfo = WireElement;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default IPC messaging timeout (seconds) applied to accessibility reads on
/// the input queue so a hung app cannot block Stop or user actions.
pub const AX_MESSAGING_TIMEOUT_SECS: f64 = 0.1;

/// Maximum Unicode character length for reported element names, tooltips, and
/// inherited ancestors (`ElementContext.nameLimit`).
pub const ELEMENT_NAME_LIMIT: usize = 120;

/// Maximum Unicode character length for reported element values.
pub const ELEMENT_VALUE_LIMIT: usize = 120;

/// Maximum Unicode character length for aggregated dialog text
/// (`ElementContext.dialogLimit`).
pub const ELEMENT_DIALOG_LIMIT: usize = 200;

/// Default maximum number of elements returned by [`AxSearch::elements`].
pub const DEFAULT_ELEMENT_LIMIT: usize = 300;

/// Default maximum accessibility nodes visited during a single tree walk.
pub const DEFAULT_MAX_NODES: usize = 4_000;

/// Default maximum nodes visited while gathering static text inside a dialog.
pub const DEFAULT_DIALOG_MAX_NODES: usize = 80;

/// Default maximum menu items captured by [`AxSearch::menu_snapshot`].
pub const DEFAULT_MENU_MAX_ITEMS: usize = 40;

/// Maximum open menus scanned when looking for a highlighted menu item.
pub const MENU_SCAN_LIMIT: usize = 4;

/// Maximum items scanned per open menu when looking for a highlighted item.
pub const MENU_ITEM_SCAN_LIMIT: usize = 200;

/// Maximum parent hops walked in [`AxSearch::focus`] to find a fallback name
/// or enclosing dialog.
pub const FOCUS_PARENT_DEPTH: usize = 12;

/// Maximum parent hops walked from the focused element when discovering
/// transient roots (`transientRoots`).
pub const TRANSIENT_FOCUS_DEPTH: usize = 16;

/// Maximum parent hops walked when inheriting dialog text for an open overlay
/// container (`ElementContext.inheritedDialogText`).
pub const INHERITED_DIALOG_DEPTH: usize = 32;

/// Maximum parent hops walked from a hit-tested node when searching for an
/// enclosing `AXMenu` (`AXSearch.menuAt`).
pub const MENU_HIT_PARENT_DEPTH: usize = 4;

/// Vertical offset (in global points) below a pop-up/pull-down button probed
/// by [`AxSearch::menu_probe_points`].
pub const MENU_PROBE_BELOW_OFFSET_PT: f64 = 8.0;

/// Output sample rate for [`VoicePlayer`] (24 kHz mono PCM16LE).
pub const VOICE_SAMPLE_RATE_HZ: u32 = 24_000;

/// Output channel count for [`VoicePlayer`] (`1` = mono).
pub const VOICE_CHANNELS: u16 = 1;

/// Accessibility roles representing text input fields (`AXNode.textRoles`).
pub const TEXT_ROLES: &[&str] = &["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"];

/// Accessibility roles representing directly pressable controls (`AXNode.pressRoles`).
pub const PRESS_ROLES: &[&str] = &[
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXMenuBarItem",
    "AXTab",
];

/// Additional non-text, non-press roles listed by [`AxSearch`] so the planner
/// can match labels, cells, rows, and images.
pub const EXTRA_SEARCH_ROLES: &[&str] = &[
    "AXStaticText",
    "AXCell",
    "AXRow",
    "AXImage",
    "AXLink",
    "AXDisclosureTriangle",
];

/// Roles whose own menu opens under them (`AXSearch.opensMenu`).
pub const OPENS_MENU_ROLES: &[&str] = &["AXPopUpButton", "AXMenuButton", "AXComboBox"];

/// Window layers that never hold a dialog for the task: Dock (20), menu bar
/// (24), and status items / clock (25).
pub const CHROME_LAYERS: &[i32] = &[20, 24, 25];

/// System prompt process bundle identifiers that may cover the target on any
/// window layer (permission, password, Gatekeeper, save panels).
pub const PROMPT_OWNERS: &[&str] = &[
    "com.apple.UserNotificationCenter",
    "com.apple.SecurityAgent",
    "com.apple.coreautha",
    "com.apple.CoreServicesUIAgent",
    "com.apple.universalaccessAuthWarn",
    "com.apple.appkit.xpc.openAndSavePanelService",
    "com.apple.LocalAuthenticationRemoteService",
];

/// Notification banner process bundle identifiers (never a task dialog).
pub const NOTIFICATION_OWNERS: &[&str] = &["com.apple.notificationcenterui"];

// ---------------------------------------------------------------------------
// Geometry Types
// ---------------------------------------------------------------------------

/// A 2D point in global display points (top-left origin, `+X` right, `+Y` down).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    /// Creates a new [`Point`].
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// An axis-aligned rectangle in global display points (`x, y, width, height`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    /// Zero-sized rectangle at the origin.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
    };

    /// Creates a new [`Rect`].
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Left edge (`x`).
    #[inline]
    pub const fn min_x(self) -> f64 {
        self.x
    }

    /// Top edge (`y`).
    #[inline]
    pub const fn min_y(self) -> f64 {
        self.y
    }

    /// Right edge (`x + width`).
    #[inline]
    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge (`y + height`).
    #[inline]
    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    /// Horizontal center (`x + width / 2`).
    #[inline]
    pub fn mid_x(self) -> f64 {
        self.x + self.width * 0.5
    }

    /// Vertical center (`y + height / 2`).
    #[inline]
    pub fn mid_y(self) -> f64 {
        self.y + self.height * 0.5
    }

    /// Returns `true` if `p` lies within `[min_x, max_x) x [min_y, max_y)` for
    /// a non-empty rectangle (matching CoreGraphics `CGRect.contains(CGPoint)`).
    #[inline]
    pub fn contains(self, p: Point) -> bool {
        self.width > 0.0
            && self.height > 0.0
            && p.x >= self.x
            && p.x < self.x + self.width
            && p.y >= self.y
            && p.y < self.y + self.height
    }
}

/// An integer rectangle in downscaled screenshot pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShotRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

// ---------------------------------------------------------------------------
// Container Identity & Open Menu Snapshot
// ---------------------------------------------------------------------------

/// One accessibility element compared by handle identity (`CFEqual` on macOS):
/// the container a focus read found, for [`FocusGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AxContainer<E = u64> {
    pub element: E,
}

impl<E> AxContainer<E> {
    /// Wraps an accessibility element handle as an [`AxContainer`].
    pub const fn new(element: E) -> Self {
        Self { element }
    }
}

/// One item in a [`MenuSnapshot`]: its comparison title and frame in global points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MenuItemSnapshot {
    pub title: String,
    pub frame: Rect,
}

impl MenuItemSnapshot {
    /// Creates a new [`MenuItemSnapshot`].
    pub fn new(title: impl Into<String>, frame: Rect) -> Self {
        Self {
            title: title.into(),
            frame,
        }
    }
}

/// An open menu as a focus read saw it: the menu container and each item's
/// name and frame (global points). The open-menu stale check compares the item
/// under a click's point now with the one there on the line's frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MenuSnapshot<E = u64> {
    pub menu: AxContainer<E>,
    pub items: Vec<MenuItemSnapshot>,
}

impl<E> MenuSnapshot<E> {
    /// Creates a new [`MenuSnapshot`].
    pub fn new(menu: AxContainer<E>, items: Vec<MenuItemSnapshot>) -> Self {
        Self { menu, items }
    }

    /// Returns the name of the first item whose frame contains `p`, if any.
    pub fn title_at(&self, p: Point) -> Option<&str> {
        self.items
            .iter()
            .find(|item| item.frame.contains(p))
            .map(|item| item.title.as_str())
    }
}

// ---------------------------------------------------------------------------
// Process Binding & Application Lookup
// ---------------------------------------------------------------------------

/// A process instance: PID plus kernel start timestamp. A PID alone can be
/// reused by an unrelated process after the target exits; the start time cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub start_sec: i64,
    pub start_usec: i64,
}

impl ProcessIdentity {
    /// Creates a new [`ProcessIdentity`].
    pub const fn new(pid: u32, start_sec: i64, start_usec: i64) -> Self {
        Self {
            pid,
            start_sec,
            start_usec,
        }
    }

    /// Returns `true` only while the bound process is still the exact instance
    /// running under that PID (`current` is `None` once the PID has exited).
    pub fn still_bound(bound: Self, current: Option<Self>) -> bool {
        current == Some(bound)
    }
}

/// Platform-neutral metadata for a running GUI application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunningApp {
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localized_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_name: Option<String>,
}

impl RunningApp {
    /// Creates a new [`RunningApp`].
    pub fn new(
        pid: u32,
        localized_name: Option<impl Into<String>>,
        bundle_id: Option<impl Into<String>>,
    ) -> Self {
        Self {
            pid,
            localized_name: localized_name.map(Into::into),
            bundle_id: bundle_id.map(Into::into),
            executable_name: None,
        }
    }
}

/// Platform adapter for enumerating running applications and verifying process
/// identities.
pub trait AppDirectory {
    /// PID of the current SkyStrike/Freefall host process (never targeted as a
    /// fallback frontmost app).
    fn own_pid(&self) -> u32;

    /// Reads the live [`ProcessIdentity`] for `pid`, or `None` if exited.
    fn process_identity(&self, pid: u32) -> Option<ProcessIdentity>;

    /// Looks up a running GUI application by exact `pid`.
    fn app_by_pid(&self, pid: u32) -> Option<RunningApp>;

    /// Looks up a running GUI application by bundle ID, localized name, or
    /// executable filename (case-insensitive).
    fn find_app(&self, name_or_bundle: &str) -> Option<RunningApp>;

    /// Returns the currently frontmost running application, if any.
    fn frontmost_app(&self) -> Option<RunningApp>;

    /// Resolves a target string as either a numeric PID or an application
    /// name/bundle ID (mirrors `ScreenCapturer.targetProcess`).
    fn target_process(&self, target: &str) -> Option<RunningApp> {
        if let Ok(pid) = target.parse::<u32>() {
            return self.app_by_pid(pid);
        }
        self.find_app(target)
    }
}

/// In-memory [`AppDirectory`] implementation for deterministic orchestration
/// and testing.
#[derive(Debug, Clone, Default)]
pub struct StaticAppDirectory {
    pub own_pid: u32,
    pub frontmost_pid: Option<u32>,
    pub apps: Vec<RunningApp>,
    pub identities: HashMap<u32, ProcessIdentity>,
}

impl AppDirectory for StaticAppDirectory {
    fn own_pid(&self) -> u32 {
        self.own_pid
    }

    fn process_identity(&self, pid: u32) -> Option<ProcessIdentity> {
        self.identities.get(&pid).copied()
    }

    fn app_by_pid(&self, pid: u32) -> Option<RunningApp> {
        self.apps.iter().find(|a| a.pid == pid).cloned()
    }

    fn find_app(&self, name_or_bundle: &str) -> Option<RunningApp> {
        let mut q_lower: Option<String> = None;
        let mut eq_ci = |candidate: &str| -> bool {
            if candidate.is_ascii() && name_or_bundle.is_ascii() {
                candidate.eq_ignore_ascii_case(name_or_bundle)
            } else {
                let q = q_lower.get_or_insert_with(|| name_or_bundle.to_lowercase());
                candidate.to_lowercase() == *q
            }
        };
        let mut name_match = None;
        let mut exec_match = None;
        for a in &self.apps {
            if a.bundle_id.as_deref().is_some_and(&mut eq_ci) {
                return Some(a.clone());
            }
            if name_match.is_none() && a.localized_name.as_deref().is_some_and(&mut eq_ci) {
                name_match = Some(a);
            }
            if exec_match.is_none() && a.executable_name.as_deref().is_some_and(&mut eq_ci) {
                exec_match = Some(a);
            }
        }
        name_match.or(exec_match).cloned()
    }

    fn frontmost_app(&self) -> Option<RunningApp> {
        let pid = self.frontmost_pid?;
        self.app_by_pid(pid)
    }
}

// ---------------------------------------------------------------------------
// Window Listing & Cover Geometry
// ---------------------------------------------------------------------------

/// One on-screen window as reported by the window server (global display points).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListedWindow {
    pub pid: u32,
    pub layer: i32,
    pub alpha: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    pub bounds: Rect,
}

impl ListedWindow {
    /// Creates a new [`ListedWindow`] with `alpha = 1.0`.
    pub fn new(pid: u32, layer: i32, bundle_id: Option<impl Into<String>>, bounds: Rect) -> Self {
        Self {
            pid,
            layer,
            alpha: 1.0,
            bundle_id: bundle_id.map(Into::into),
            bounds,
        }
    }
}

/// Platform adapter for enumerating visible on-screen windows.
pub trait WindowServer {
    /// PID of the host process (excluded from cover windows).
    fn own_pid(&self) -> u32;

    /// Returns all currently visible on-screen windows (excluding desktop elements).
    fn listed_windows(&self) -> Vec<ListedWindow>;
}

/// In-memory [`WindowServer`] implementation.
#[derive(Debug, Clone, Default)]
pub struct StaticWindowServer {
    pub own_pid: u32,
    pub windows: Vec<ListedWindow>,
}

impl WindowServer for StaticWindowServer {
    fn own_pid(&self) -> u32 {
        self.own_pid
    }

    fn listed_windows(&self) -> Vec<ListedWindow> {
        self.windows.clone()
    }
}

/// Frame-pixel rectangles `[x, y, w, h]` of `windows` (global points), clipped
/// to `mapping`'s frame. Windows outside the display are dropped.
///
/// Mirrors `CaptureSource.maskRects(windows:mapping:)`.
pub fn mask_rects(windows: &[Rect], mapping: &Mapping) -> Vec<[i32; 4]> {
    let d = mapping.display;
    if d.width_pt <= 0.0 || d.height_pt <= 0.0 {
        return Vec::new();
    }
    let sx = f64::from(mapping.shot_w) / d.width_pt;
    let sy = f64::from(mapping.shot_h) / d.height_pt;
    let mut out = Vec::with_capacity(windows.len());
    for r in windows {
        let x0 = r.x.max(d.x);
        let y0 = r.y.max(d.y);
        let x1 = (r.x + r.width).min(d.x + d.width_pt);
        let y1 = (r.y + r.height).min(d.y + d.height_pt);
        if !(x1 > x0 && y1 > y0) {
            continue;
        }
        let px = ((x0 - d.x) * sx).floor() as i32;
        let py = ((y0 - d.y) * sy).floor() as i32;
        let pw = (mapping.shot_w as i32 - px).min(((x1 - x0) * sx).ceil() as i32);
        let ph = (mapping.shot_h as i32 - py).min(((y1 - y0) * sy).ceil() as i32);
        if pw > 0 && ph > 0 {
            out.push([px, py, pw, ph]);
        }
    }
    out
}

/// Filters visible windows that can place UI in front of `pid`:
/// - All of `pid`'s own windows on `layer >= 0` (normal windows, sheets, alerts).
/// - System prompt owners ([`PROMPT_OWNERS`]) on any layer.
/// - Any other non-host process window with `layer > 0` outside [`CHROME_LAYERS`]
///   and [`NOTIFICATION_OWNERS`].
///
/// Excludes invisible/zero-sized windows, `own_pid`'s overlay, notification
/// banners, Dock/menu bar/clock chrome, and other apps' normal windows.
///
/// Mirrors `CaptureSource.coverWindows(_:pid:own:)`.
pub fn cover_windows(listed: &[ListedWindow], pid: u32, own_pid: u32) -> Vec<Rect> {
    listed
        .iter()
        .filter_map(|w| {
            if w.alpha <= 0.0 || w.bounds.width <= 0.0 || w.bounds.height <= 0.0 {
                return None;
            }
            if w.pid == pid {
                return (w.layer >= 0).then_some(w.bounds);
            }
            if w.pid == own_pid {
                return None;
            }
            if let Some(bundle) = w.bundle_id.as_deref() {
                if NOTIFICATION_OWNERS.contains(&bundle) {
                    return None;
                }
                if PROMPT_OWNERS.contains(&bundle) {
                    return Some(w.bounds);
                }
            }
            (w.layer > 0 && !CHROME_LAYERS.contains(&w.layer)).then_some(w.bounds)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Accessibility Tree Abstraction
// ---------------------------------------------------------------------------

/// First batched attribute read for one accessibility node (`NodeRead.first`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AxNodeHead {
    pub role: String,
    pub subrole: String,
    pub frame: Option<Rect>,
}

/// Second batched attribute read for a non-secure accessibility node
/// (`NodeRead.second`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AxNodeDetails<Id = u64> {
    pub title: String,
    pub label: String,
    pub identifier: String,
    pub placeholder: String,
    pub help: String,
    pub value: Option<String>,
    pub children: Vec<Id>,
}

/// Non-value name fields read for the focused element (`AxSearch::focus`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxNameFields {
    pub title: String,
    pub label: String,
    pub placeholder: String,
    pub help: String,
}

/// Platform-neutral accessibility tree interface backing [`AxSearch`].
///
/// Follows Freefall's fail-soft contract: unreadable nodes or attributes
/// return `None` / empty defaults instead of throwing.
pub trait AxTree {
    /// Handle type compared by element identity (`CFEqual` on macOS).
    type Id: Copy + Eq + Hash + fmt::Debug + Send + Sync;

    /// Returns the root application accessibility node for `pid`.
    fn application(&self, pid: u32) -> Option<Self::Id>;

    /// Sets the per-element IPC messaging timeout in seconds.
    fn set_messaging_timeout(&self, _node: Self::Id, _timeout_secs: f64) {}

    /// First batched read: `role`, `subrole`, and `frame`.
    fn read_head(&self, node: Self::Id) -> AxNodeHead;

    /// Second batched read: `title` and `label` always; `identifier`,
    /// `placeholder`, `help`, and `value` when `listed` is `true`; `children`
    /// when `walk` is `true`.
    ///
    /// Never called on password / secure fields during element collection or
    /// dialog text extraction.
    fn read_details(&self, node: Self::Id, listed: bool, walk: bool) -> AxNodeDetails<Self::Id>;

    /// Reads name-only attributes (`title`, `label`, `placeholder`, `help`)
    /// without ever reading an element's `value`.
    fn read_name_fields(&self, node: Self::Id) -> AxNameFields {
        let d = self.read_details(node, true, false);
        AxNameFields {
            title: d.title,
            label: d.label,
            placeholder: d.placeholder,
            help: d.help,
        }
    }

    /// All reachable top-level windows for an application root (`AXNode.allWindows`).
    fn all_windows(&self, root: Self::Id) -> Vec<Self::Id>;

    /// Direct children of `node`.
    fn children(&self, node: Self::Id) -> Vec<Self::Id>;

    /// Parent of `node`, if any.
    fn parent(&self, node: Self::Id) -> Option<Self::Id>;

    /// Focused accessibility element of an application root
    /// (`kAXFocusedUIElementAttribute`).
    fn focused(&self, root: Self::Id) -> Option<Self::Id>;

    /// Menu bar element of an application root (`kAXMenuBarAttribute`).
    fn menu_bar(&self, root: Self::Id) -> Option<Self::Id>;

    /// Enclosing window of `node` (`kAXWindowAttribute`).
    fn window_of(&self, node: Self::Id) -> Option<Self::Id>;

    /// Returns `true` when `kAXSelectedAttribute` is `true`.
    fn is_selected(&self, node: Self::Id) -> bool;

    /// Process identifier owning `node`.
    fn pid_of(&self, node: Self::Id) -> u32;

    /// App-scoped hit test at global point `point`.
    fn element_at(&self, app_root: Self::Id, point: Point) -> Option<Self::Id>;
}

/// Focused-element summary reported to the planner and safety gate
/// (`AxSearch::focus`). Never contains an element's value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusInfo {
    pub role: String,
    pub title: String,
    pub context: String,
}

/// Result of [`AxSearch::keyboard_target`]: the node receiving keyboard input
/// plus the pop-up/menu button whose open menu holds it (if any).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyboardTarget<Id = u64> {
    pub focus: Id,
    pub opener: Option<Id>,
}

/// An open overlay root (menu, popover, sheet, or dialog) found by
/// [`AxSearch::transient_roots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientRoot<Id = u64> {
    pub node: Id,
    pub layer: &'static str,
}

/// One node of an in-memory [`MemoryAxTree`].
#[derive(Debug, Clone, Default)]
pub struct MemoryAxNode {
    pub id: u64,
    pub pid: u32,
    pub role: String,
    pub subrole: String,
    pub frame: Option<Rect>,
    pub title: String,
    pub label: String,
    pub identifier: String,
    pub placeholder: String,
    pub help: String,
    pub value: Option<String>,
    pub selected: bool,
    pub parent: Option<u64>,
    pub children: Vec<u64>,
    pub windows: Vec<u64>,
    pub focused: Option<u64>,
    pub menu_bar: Option<u64>,
    pub window: Option<u64>,
}

/// Self-contained in-memory [`AxTree`] for unit testing and offline simulation.
#[derive(Debug, Default)]
pub struct MemoryAxTree {
    pub apps: HashMap<u32, u64>,
    pub nodes: HashMap<u64, MemoryAxNode>,
    pub hit_points: Vec<(u32, Rect, u64)>,
    details_reads: Mutex<Vec<u64>>,
    timeouts: Mutex<Vec<(u64, f64)>>,
}

impl MemoryAxTree {
    /// Creates an empty [`MemoryAxTree`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a node into the tree and registers it as the application root if
    /// its role is `"AXApplication"`.
    pub fn insert(&mut self, node: MemoryAxNode) {
        if node.role == "AXApplication" {
            self.apps.insert(node.pid, node.id);
        }
        self.nodes.insert(node.id, node);
    }

    /// Registers a synthetic hit-test region for `pid`.
    pub fn add_hit_region(&mut self, pid: u32, rect: Rect, target_id: u64) {
        self.hit_points.push((pid, rect, target_id));
    }

    /// Returns the IDs of all nodes for which `read_details` was invoked
    /// (useful for proving password fields are never queried).
    pub fn details_read_ids(&self) -> Vec<u64> {
        self.details_reads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns all `(node_id, timeout_secs)` calls recorded via
    /// `set_messaging_timeout`.
    pub fn recorded_timeouts(&self) -> Vec<(u64, f64)> {
        self.timeouts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl AxTree for MemoryAxTree {
    type Id = u64;

    fn application(&self, pid: u32) -> Option<Self::Id> {
        self.apps.get(&pid).copied()
    }

    fn set_messaging_timeout(&self, node: Self::Id, timeout_secs: f64) {
        self.timeouts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((node, timeout_secs));
    }

    fn read_head(&self, node: Self::Id) -> AxNodeHead {
        match self.nodes.get(&node) {
            Some(n) => AxNodeHead {
                role: n.role.clone(),
                subrole: n.subrole.clone(),
                frame: n.frame,
            },
            None => AxNodeHead::default(),
        }
    }

    fn read_details(&self, node: Self::Id, listed: bool, walk: bool) -> AxNodeDetails<Self::Id> {
        self.details_reads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(node);
        let Some(n) = self.nodes.get(&node) else {
            return AxNodeDetails::default();
        };
        AxNodeDetails {
            title: n.title.clone(),
            label: n.label.clone(),
            identifier: if listed {
                n.identifier.clone()
            } else {
                String::new()
            },
            placeholder: if listed {
                n.placeholder.clone()
            } else {
                String::new()
            },
            help: if listed {
                n.help.clone()
            } else {
                String::new()
            },
            value: if listed { n.value.clone() } else { None },
            children: if walk { n.children.clone() } else { Vec::new() },
        }
    }

    fn read_name_fields(&self, node: Self::Id) -> AxNameFields {
        match self.nodes.get(&node) {
            Some(n) => AxNameFields {
                title: n.title.clone(),
                label: n.label.clone(),
                placeholder: n.placeholder.clone(),
                help: n.help.clone(),
            },
            None => AxNameFields::default(),
        }
    }

    fn all_windows(&self, root: Self::Id) -> Vec<Self::Id> {
        let Some(r) = self.nodes.get(&root) else {
            return Vec::new();
        };
        let mut out = r.windows.clone();
        if let Some(f) = r.focused
            && let Some(fn_node) = self.nodes.get(&f)
        {
            if let Some(w) = fn_node.window
                && !out.contains(&w)
            {
                out.push(w);
            }
            if fn_node.role == "AXWindow" && !out.contains(&f) {
                out.push(f);
            }
        }
        for &c in &r.children {
            if self.nodes.get(&c).is_some_and(|n| n.role == "AXWindow") && !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }

    fn children(&self, node: Self::Id) -> Vec<Self::Id> {
        self.nodes
            .get(&node)
            .map(|n| n.children.clone())
            .unwrap_or_default()
    }

    fn parent(&self, node: Self::Id) -> Option<Self::Id> {
        self.nodes.get(&node).and_then(|n| n.parent)
    }

    fn focused(&self, root: Self::Id) -> Option<Self::Id> {
        self.nodes.get(&root).and_then(|n| n.focused)
    }

    fn menu_bar(&self, root: Self::Id) -> Option<Self::Id> {
        self.nodes.get(&root).and_then(|n| n.menu_bar)
    }

    fn window_of(&self, node: Self::Id) -> Option<Self::Id> {
        self.nodes.get(&node).and_then(|n| n.window)
    }

    fn is_selected(&self, node: Self::Id) -> bool {
        self.nodes.get(&node).is_some_and(|n| n.selected)
    }

    fn pid_of(&self, node: Self::Id) -> u32 {
        self.nodes.get(&node).map_or(0, |n| n.pid)
    }

    fn element_at(&self, app_root: Self::Id, point: Point) -> Option<Self::Id> {
        let pid = self.pid_of(app_root);
        self.hit_points
            .iter()
            .find(|(p, rect, _)| *p == pid && rect.contains(point))
            .map(|(_, _, id)| *id)
    }
}

// ---------------------------------------------------------------------------
// ElementContext Pure Rules
// ---------------------------------------------------------------------------

/// Truncates `s` to at most `limit` Unicode scalar values.
pub fn truncate_chars(s: &str, limit: usize) -> String {
    match s.char_indices().nth(limit) {
        Some((idx, _)) => s[..idx].to_owned(),
        None => s.to_owned(),
    }
}

/// Converts an empty string to `None`, preserving non-empty strings.
#[inline]
pub fn nil_if_empty(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

/// Returns `true` if `role` is a text input role (`AXNode.textRoles`).
#[inline]
pub fn is_text_role(role: &str) -> bool {
    TEXT_ROLES.contains(&role)
}

/// Returns `true` if `role` is a pressable control role (`AXNode.pressRoles`).
#[inline]
pub fn is_press_role(role: &str) -> bool {
    PRESS_ROLES.contains(&role)
}

/// Returns `true` if `role` is listed by [`AxSearch::collect`] (`AXSearch.roles`).
#[inline]
pub fn is_search_role(role: &str) -> bool {
    is_text_role(role) || is_press_role(role) || EXTRA_SEARCH_ROLES.contains(&role)
}

/// Returns `true` if `role` is a control whose own menu opens under it
/// (`AXSearch.opensMenu`).
#[inline]
pub fn is_opens_menu_role(role: &str) -> bool {
    OPENS_MENU_ROLES.contains(&role)
}

/// Returns `true` if `(role, subrole)` identifies a dialog, sheet, or alert
/// container whose title and text provide safety-gate context.
///
/// Titled groups (`AXGroup`) and standard windows (`AXStandardWindow`) are
/// explicitly excluded so routine panes do not trigger false confirmations.
pub fn is_dialog(role: &str, subrole: &str) -> bool {
    role == "AXSheet"
        || role == "AXDialog"
        || matches!(
            subrole,
            "AXDialog" | "AXSystemDialog" | "AXApplicationDialog" | "AXApplicationAlertDialog"
        )
}

/// Maps `(role, subrole)` to an overlay layer name (`"menu"`, `"popover"`,
/// `"sheet"`, `"dialog"`), delegating to [`skystrike_core::ff_focus_guard::container_layer`].
pub fn element_layer(role: &str, subrole: &str) -> Option<&'static str> {
    container_layer(role, subrole).map(ContainerLayer::as_str)
}

fn format_dialog_text_iter<'a>(
    title: &'a str,
    texts: impl Iterator<Item = &'a str>,
    limit: usize,
) -> String {
    let mut seen: HashSet<String> = HashSet::new();
    let mut buf = String::new();
    let mut out = String::new();
    for raw in std::iter::once(title).chain(texts) {
        buf.clear();
        for (i, word) in raw.split_whitespace().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            buf.push_str(word);
        }
        if !buf.is_empty() && !seen.contains(buf.as_str()) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&buf);
            seen.insert(buf.clone());
        }
    }
    if let Some((idx, _)) = out.char_indices().nth(limit) {
        out.truncate(idx);
    }
    out
}

/// Joins a dialog's title and static text lines onto one deduplicated,
/// whitespace-normalized line capped at `limit` characters.
pub fn format_dialog_text(title: &str, texts: &[&str], limit: usize) -> String {
    format_dialog_text_iter(title, texts.iter().copied(), limit)
}

/// Primary visible name of an element: first non-whitespace-only value among
/// `title`, `label`, `placeholder`, then `help`, capped at [`ELEMENT_NAME_LIMIT`].
pub fn element_name(title: &str, label: &str, placeholder: &str, help: &str) -> String {
    let picked = [title, label, placeholder, help]
        .into_iter()
        .find(|s| !s.trim().is_empty())
        .unwrap_or("");
    truncate_chars(picked, ELEMENT_NAME_LIMIT)
}

/// Computes the ancestor name propagated to children of a node. Windows never
/// propagate their title (`AXWindow` resets to `""`).
pub fn ancestor_name(role: &str, own_name: &str, inherited: &str) -> String {
    if role == "AXWindow" {
        return String::new();
    }
    if own_name.is_empty() {
        inherited.to_owned()
    } else {
        truncate_chars(own_name, ELEMENT_NAME_LIMIT)
    }
}

/// Returns `true` if an unnamed element should still be listed because it is
/// pressable and carries either a tooltip (`help`) or a named `ancestor`.
#[inline]
pub fn lists_unnamed(pressable: bool, help: &str, ancestor: &str) -> bool {
    pressable && !(help.is_empty() && ancestor.is_empty())
}

// ---------------------------------------------------------------------------
// AXSearch
// ---------------------------------------------------------------------------

/// Accessibility search, focus inspection, open-menu tracking, and window/cover
/// rectangle helpers for live voice + screen sessions.
pub struct AxSearch;

/// Internal wrapper pairing an [`AxTree::Id`] with its cached `(role, subrole)`
/// so [`FocusGuard::container_of`] and [`FocusGuard::field_focus`] can borrow
/// `&str` directly.
#[derive(Debug, Clone)]
struct TimedNode<Id> {
    id: Id,
    role: String,
    subrole: String,
}

impl AxSearch {
    /// Resolves the application AX is permitted to read.
    ///
    /// - When `target` is `Some`: ONLY that target is eligible. If `bound` is
    ///   present, it wins over the target name and fails closed (`None`) if the
    ///   bound process exited or its PID was reused. Never falls back to the
    ///   frontmost app.
    /// - When `target` is `None`: returns the frontmost app unless it is the
    ///   host process itself (`dir.own_pid()`).
    pub fn app(
        dir: &dyn AppDirectory,
        target: Option<&str>,
        bound: Option<ProcessIdentity>,
    ) -> Option<RunningApp> {
        if let Some(t) = target {
            if let Some(b) = bound {
                if !ProcessIdentity::still_bound(b, dir.process_identity(b.pid)) {
                    return None;
                }
                return dir.app_by_pid(b.pid);
            }
            return dir.target_process(t);
        }
        let own = dir.own_pid();
        dir.frontmost_app().filter(|f| f.pid != own)
    }

    /// Returns `true` if `(role, subrole)` is a password / secure input field.
    ///
    /// Password fields are listed by role and frame only so their names and
    /// values never leave the client.
    #[inline]
    pub fn is_secure(role: &str, subrole: &str) -> bool {
        role == "AXSecureTextField" || subrole == "AXSecureTextField"
    }

    /// Role reported to the planner and safety gate.
    ///
    /// A search field (`AXTextField` with subrole `AXSearchField`) is reported
    /// as `"AXSearchField"` so the safety gate permits Return there without
    /// ever trusting a field's label.
    #[inline]
    pub fn reported_role<'a>(role: &'a str, subrole: &str) -> &'a str {
        if role == "AXTextField" && subrole == "AXSearchField" {
            "AXSearchField"
        } else {
            role
        }
    }

    /// Maps an accessibility frame (global points) into clipped screenshot
    /// pixels; returns `None` when its top-left corner lies off the display.
    pub fn shot_rect(frame: Rect, mapping: &Mapping) -> Option<ShotRect> {
        let (x0, y0) = mapping.to_shot(frame.min_x(), frame.min_y())?;
        let max_x = frame
            .max_x()
            .min(mapping.display.x + mapping.display.width_pt - 0.5);
        let max_y = frame
            .max_y()
            .min(mapping.display.y + mapping.display.height_pt - 0.5);
        let (x1, y1) = mapping.to_shot(max_x, max_y)?;
        let w = (x1 as i32 - x0 as i32).max(1);
        let h = (y1 as i32 - y0 as i32).max(1);
        Some(ShotRect {
            x: x0 as i32,
            y: y0 as i32,
            w,
            h,
        })
    }

    /// Lists actionable and contextual elements of `app` with their frames in
    /// screenshot pixels (answering `ax.query`).
    pub fn elements<T: AxTree>(
        tree: &T,
        app: Option<&RunningApp>,
        mapping: Option<&Mapping>,
        limit: usize,
        max_nodes: usize,
    ) -> (Option<String>, Vec<AxElementInfo>) {
        let (name, found) = Self::collect(tree, app, mapping, limit, max_nodes);
        (name, found.into_iter().map(|(_, info)| info).collect())
    }

    /// Core accessibility walk shared by [`Self::elements`] and element-table
    /// collection: returns `(app_name, Vec<(node_id, AxElementInfo)>)`.
    ///
    /// Open transient overlays (menus, popovers, sheets, dialogs) are walked
    /// before ordinary windows so node/element caps never cut them off, and are
    /// deduplicated so they are never walked twice.
    pub fn collect<T: AxTree>(
        tree: &T,
        app: Option<&RunningApp>,
        mapping: Option<&Mapping>,
        limit: usize,
        max_nodes: usize,
    ) -> (Option<String>, Vec<(T::Id, AxElementInfo)>) {
        let (Some(app), Some(mapping)) = (app, mapping) else {
            return (None, Vec::new());
        };
        let Some(root) = tree.application(app.pid) else {
            return (app.localized_name.clone(), Vec::new());
        };

        let windows = tree.all_windows(root);
        let transient = Self::transient_roots(tree, root, &windows);

        // Stack entry: (node, ancestor, dialog, inherited_layer, is_transient_root)
        type WalkFrame<Id> = (Id, String, String, Option<&'static str>, bool);
        let mut stack: Vec<WalkFrame<T::Id>> = Vec::with_capacity(windows.len() + transient.len());

        for w in windows {
            stack.push((w, String::new(), String::new(), None, false));
        }
        // Push transient roots last (reversed) so LIFO pop walks them first in order.
        for t in transient.iter().rev() {
            let inherited_dialog =
                Self::inherited_dialog_text(tree, t.node, INHERITED_DIALOG_DEPTH);
            stack.push((t.node, String::new(), inherited_dialog, Some(t.layer), true));
        }

        let mut out: Vec<(T::Id, AxElementInfo)> = Vec::new();
        let mut seen = 0usize;

        while seen < max_nodes && out.len() < limit {
            let Some((node_id, ancestor, dialog, inherited_layer, is_root)) = stack.pop() else {
                break;
            };
            seen += 1;

            if !is_root && transient.iter().any(|t| t.node == node_id) {
                continue;
            }

            // Phase 1 batched read: role, subrole, frame only.
            let head = tree.read_head(node_id);
            if Self::is_secure(&head.role, &head.subrole) {
                if let Some(f) = head.frame
                    && f.width > 1.0
                    && f.height > 1.0
                    && let Some(r) = Self::shot_rect(f, mapping)
                {
                    out.push((
                        node_id,
                        AxElementInfo {
                            role: "AXSecureTextField".to_owned(),
                            x: r.x,
                            y: r.y,
                            w: r.w,
                            h: r.h,
                            ..AxElementInfo::default()
                        },
                    ));
                }
                continue;
            }

            // Phase 2 batched read: never invoked for secure fields.
            let listed = is_search_role(&head.role);
            let walk = !is_text_role(&head.role);
            let details = tree.read_details(node_id, listed, walk);

            let layer = element_layer(&head.role, &head.subrole).or(inherited_layer);
            let title = details.title;
            let label = details.label;

            let push_children = walk && !details.children.is_empty();
            let (child_ancestor, child_dialog) = if push_children {
                let own = if title.is_empty() { &label } else { &title };
                let ca = ancestor_name(&head.role, own, &ancestor);
                let cd = if is_dialog(&head.role, &head.subrole) {
                    Self::dialog_text(tree, node_id, own, DEFAULT_DIALOG_MAX_NODES)
                } else {
                    dialog.clone()
                };
                (ca, cd)
            } else {
                (String::new(), String::new())
            };

            if listed
                && let Some(f) = head.frame
                && f.width > 1.0
                && f.height > 1.0
                && let Some(r) = Self::shot_rect(f, mapping)
            {
                let id = details.identifier;
                let placeholder = details.placeholder;
                let help = truncate_chars(&details.help, ELEMENT_NAME_LIMIT);
                let value =
                    truncate_chars(details.value.as_deref().unwrap_or(""), ELEMENT_VALUE_LIMIT);
                let named = !(title.is_empty()
                    && label.is_empty()
                    && id.is_empty()
                    && placeholder.is_empty()
                    && value.is_empty());

                if named || lists_unnamed(is_press_role(&head.role), &help, &ancestor) {
                    let unnamed = title.is_empty()
                        && label.is_empty()
                        && placeholder.is_empty()
                        && help.is_empty()
                        && id.is_empty();
                    out.push((
                        node_id,
                        AxElementInfo {
                            role: Self::reported_role(&head.role, &head.subrole).to_owned(),
                            title: nil_if_empty(title),
                            label: nil_if_empty(label),
                            placeholder: nil_if_empty(placeholder),
                            id: nil_if_empty(id),
                            value: nil_if_empty(value),
                            x: r.x,
                            y: r.y,
                            w: r.w,
                            h: r.h,
                            n: None,
                            enabled: None,
                            help: nil_if_empty(help),
                            ancestor: if unnamed {
                                nil_if_empty(ancestor)
                            } else {
                                None
                            },
                            dialog: nil_if_empty(dialog),
                            layer: layer.map(str::to_owned),
                        },
                    ));
                }
            }

            if push_children {
                for child in details.children.into_iter().rev() {
                    stack.push((
                        child,
                        child_ancestor.clone(),
                        child_dialog.clone(),
                        layer,
                        false,
                    ));
                }
            }
        }

        (app.localized_name.clone(), out)
    }

    /// Discovers open menus, popovers, sheets, and dialogs belonging to `root`
    /// without a full tree walk.
    pub fn transient_roots<T: AxTree>(
        tree: &T,
        root: T::Id,
        windows: &[T::Id],
    ) -> Vec<TransientRoot<T::Id>> {
        let mut out: Vec<TransientRoot<T::Id>> = Vec::new();
        let mut add = |n: T::Id| {
            let head = tree.read_head(n);
            let Some(layer) = element_layer(&head.role, &head.subrole) else {
                return;
            };
            let Some(f) = head.frame else {
                return;
            };
            if !(f.width > 1.0 && f.height > 1.0) {
                return;
            }
            if out.iter().any(|existing| existing.node == n) {
                return;
            }
            out.push(TransientRoot { node: n, layer });
        };

        // Context and pop-up menus hanging directly off the application.
        for child in tree.children(root) {
            add(child);
        }
        // Dialog/alert windows and sheets/popovers directly inside windows.
        for &w in windows {
            add(w);
            for child in tree.children(w) {
                add(child);
            }
        }
        // Open menu bar menu hanging off its selected item.
        if let Some(bar) = tree.menu_bar(root) {
            for item in tree.children(bar) {
                if tree.is_selected(item) {
                    for child in tree.children(item) {
                        add(child);
                    }
                }
            }
        }
        // Container holding the currently focused element.
        let mut cur = tree.focused(root);
        for _ in 0..TRANSIENT_FOCUS_DEPTH {
            let Some(n) = cur else {
                break;
            };
            let head = tree.read_head(n);
            if element_layer(&head.role, &head.subrole).is_some() {
                add(n);
                break;
            }
            if head.role == "AXApplication" || head.role == "AXWindow" {
                break;
            }
            cur = tree.parent(n);
        }

        out
    }

    /// Collects a dialog's title and contained static text (`AXStaticText`),
    /// bounded to `max_nodes` and never reading or descending into secure fields.
    pub fn dialog_text<T: AxTree>(
        tree: &T,
        dialog: T::Id,
        title: &str,
        max_nodes: usize,
    ) -> String {
        let mut texts: Vec<String> = Vec::new();
        let mut stack: Vec<T::Id> = tree.children(dialog).into_iter().rev().collect();
        let mut seen = 0usize;

        while seen < max_nodes {
            let Some(n) = stack.pop() else {
                break;
            };
            seen += 1;
            let head = tree.read_head(n);
            if Self::is_secure(&head.role, &head.subrole) {
                continue;
            }
            let is_static_text = head.role == "AXStaticText";
            let details = tree.read_details(n, is_static_text, true);
            if is_static_text
                && let Some(v) = details.value
                && !v.is_empty()
            {
                texts.push(v);
            }
            for child in details.children.into_iter().rev() {
                stack.push(child);
            }
        }

        format_dialog_text_iter(
            title,
            texts.iter().map(String::as_str),
            ELEMENT_DIALOG_LIMIT,
        )
    }

    /// Returns the dialog text inherited by an open overlay container from its
    /// nearest dialog ancestor up to (and including) its window.
    pub fn inherited_dialog_text<T: AxTree>(tree: &T, node: T::Id, max_depth: usize) -> String {
        let mut cur = tree.parent(node);
        for _ in 0..max_depth {
            let Some(a) = cur else {
                break;
            };
            let head = tree.read_head(a);
            let names = tree.read_name_fields(a);
            let own = if names.title.is_empty() {
                &names.label
            } else {
                &names.title
            };
            if is_dialog(&head.role, &head.subrole) {
                return Self::dialog_text(tree, a, own, DEFAULT_DIALOG_MAX_NODES);
            }
            if head.role == "AXWindow" || head.role == "AXApplication" {
                return String::new();
            }
            cur = tree.parent(a);
        }
        String::new()
    }

    /// Reads the focused element of `app`: its role, name (title, label,
    /// placeholder, help, or nearest non-window named ancestor), and enclosing
    /// dialog context. Never reports an element's value.
    pub fn focus<T: AxTree>(tree: &T, app: Option<&RunningApp>) -> Option<FocusInfo> {
        let app = app?;
        let root = tree.application(app.pid)?;
        tree.set_messaging_timeout(root, AX_MESSAGING_TIMEOUT_SECS);
        let f = Self::keyboard_focus(tree, root)?;
        let f_head = tree.read_head(f);
        let role = if Self::is_secure(&f_head.role, &f_head.subrole) {
            "AXSecureTextField".to_owned()
        } else {
            Self::reported_role(&f_head.role, &f_head.subrole).to_owned()
        };
        let f_names = tree.read_name_fields(f);
        let mut title = element_name(
            &f_names.title,
            &f_names.label,
            &f_names.placeholder,
            &f_names.help,
        );
        let mut context = String::new();
        let mut cur = tree.parent(f);
        for _ in 0..FOCUS_PARENT_DEPTH {
            let Some(n) = cur else {
                break;
            };
            let head = tree.read_head(n);
            if head.role == "AXApplication" {
                break;
            }
            let names = tree.read_name_fields(n);
            let own = if names.title.is_empty() {
                &names.label
            } else {
                &names.title
            };
            if title.is_empty() && head.role != "AXWindow" && !own.is_empty() {
                title = truncate_chars(own, ELEMENT_NAME_LIMIT);
            }
            if context.is_empty() && is_dialog(&head.role, &head.subrole) {
                context = Self::dialog_text(tree, n, own, DEFAULT_DIALOG_MAX_NODES);
            }
            if !title.is_empty() && !context.is_empty() {
                break;
            }
            cur = tree.parent(n);
        }
        Some(FocusInfo {
            role,
            title,
            context,
        })
    }

    /// Returns the sheet, dialog, menu, popover, or window around `app`'s
    /// focused element for [`FocusGuard`].
    pub fn focus_container<T: AxTree>(
        tree: &T,
        app: Option<&RunningApp>,
    ) -> Option<AxContainer<T::Id>> {
        let app = app?;
        let root = tree.application(app.pid)?;
        tree.set_messaging_timeout(root, AX_MESSAGING_TIMEOUT_SECS);
        let f = Self::timed(tree, Self::keyboard_focus(tree, root))?;
        Self::container_of(tree, f).map(AxContainer::new)
    }

    /// While keyboard input targets the open menu of a focused pop-up button,
    /// returns that button's own container (its window or sheet) for
    /// [`FocusGuard::allows`]. Returns `None` otherwise or for app-level
    /// context menus.
    pub fn focus_opener<T: AxTree>(
        tree: &T,
        app: Option<&RunningApp>,
    ) -> Option<AxContainer<T::Id>> {
        let app = app?;
        let root = tree.application(app.pid)?;
        tree.set_messaging_timeout(root, AX_MESSAGING_TIMEOUT_SECS);
        let button = Self::timed(tree, Self::keyboard_target(tree, root)?.opener)?;
        Self::container_of(tree, button).map(AxContainer::new)
    }

    /// Element receiving keyboard input in `root`: the highlighted item of an
    /// open menu when one is open, else the application's focused element.
    pub fn keyboard_focus<T: AxTree>(tree: &T, root: T::Id) -> Option<T::Id> {
        Self::keyboard_target(tree, root).map(|t| t.focus)
    }

    /// Like [`Self::keyboard_focus`], also returning the pop-up/menu button
    /// whose open menu holds the focus (if any).
    pub fn keyboard_target<T: AxTree>(tree: &T, root: T::Id) -> Option<KeyboardTarget<T::Id>> {
        let focused = tree.focused(root);
        let (mut menus, opener) = Self::open_menus(tree, root, focused);
        menus.truncate(MENU_SCAN_LIMIT);
        let pick = Self::menu_selection(
            &menus,
            |&m| {
                tree.children(m)
                    .into_iter()
                    .take(MENU_ITEM_SCAN_LIMIT)
                    .collect()
            },
            |&n| tree.read_head(n).role,
            |&n| tree.is_selected(n),
        );
        if let Some(focus) = pick {
            return Some(KeyboardTarget { focus, opener });
        }
        focused.map(|focus| KeyboardTarget {
            focus,
            opener: None,
        })
    }

    /// Finds the app's open menus: app-level context menus first, else the
    /// open menu of its focused pop-up/menu/combo button (directly under the
    /// button or via hit test over/below the button).
    pub fn open_menus<T: AxTree>(
        tree: &T,
        root: T::Id,
        focused: Option<T::Id>,
    ) -> (Vec<T::Id>, Option<T::Id>) {
        let menus: Vec<T::Id> = tree
            .children(root)
            .into_iter()
            .filter(|&c| tree.read_head(c).role == "AXMenu")
            .collect();
        if !menus.is_empty() {
            return (menus, None);
        }
        let Some(f) = focused else {
            return (Vec::new(), None);
        };
        if !is_opens_menu_role(&tree.read_head(f).role) {
            return (Vec::new(), None);
        }
        let mut own: Vec<T::Id> = tree
            .children(f)
            .into_iter()
            .filter(|&c| tree.read_head(c).role == "AXMenu")
            .collect();
        if own.is_empty()
            && let Some(m) = Self::menu_over(tree, f)
        {
            own.push(m);
        }
        (own, Some(f))
    }

    /// Captures the app's first open menu and up to `max_items` of its
    /// `AXMenuItem` entries (title and global frame). Returns `None` when no
    /// menu is open.
    pub fn menu_snapshot<T: AxTree>(
        tree: &T,
        app: Option<&RunningApp>,
        max_items: usize,
    ) -> Option<MenuSnapshot<T::Id>> {
        let app = app?;
        let root = tree.application(app.pid)?;
        tree.set_messaging_timeout(root, AX_MESSAGING_TIMEOUT_SECS);
        let (menus, _) = Self::open_menus(tree, root, tree.focused(root));
        let menu = Self::timed(tree, menus.into_iter().next())?;
        let items: Vec<MenuItemSnapshot> = tree
            .children(menu)
            .into_iter()
            .take(max_items)
            .filter_map(|c| {
                let n = Self::timed(tree, Some(c))?;
                let head = tree.read_head(n);
                if head.role != "AXMenuItem" {
                    return None;
                }
                let frame = head.frame?;
                let names = tree.read_name_fields(n);
                let title = Self::menu_item_title(&names.title, &names.label);
                Some(MenuItemSnapshot::new(title, frame))
            })
            .collect();
        Some(MenuSnapshot::new(AxContainer::new(menu), items))
    }

    /// Comparison name for a menu item: its title if non-empty, else its label.
    pub fn menu_item_title(title: &str, label: &str) -> String {
        if title.is_empty() {
            label.to_owned()
        } else {
            title.to_owned()
        }
    }

    /// Finds an open menu belonging to `button` via app-scoped hit tests at
    /// [`Self::menu_probe_points`] (handles web `<select>` menus that AX lists
    /// under neither the app nor the button).
    pub fn menu_over<T: AxTree>(tree: &T, button: T::Id) -> Option<T::Id> {
        let rect = tree.read_head(button).frame?;
        let pid = tree.pid_of(button);
        let app = tree.application(pid)?;
        tree.set_messaging_timeout(app, AX_MESSAGING_TIMEOUT_SECS);
        let points = Self::menu_probe_points(rect);
        Self::menu_at(
            &points,
            |p| {
                let hit = tree.element_at(app, p)?;
                if tree.pid_of(hit) == pid {
                    Self::timed(tree, Some(hit))
                } else {
                    None
                }
            },
            |&n| Self::timed(tree, tree.parent(n)),
            |&n| tree.read_head(n).role,
        )
    }

    /// Probe points for [`Self::menu_over`]: the button's center, then
    /// [`MENU_PROBE_BELOW_OFFSET_PT`] (8 pt) below its bottom edge.
    pub fn menu_probe_points(r: Rect) -> Vec<Point> {
        if r.width <= 0.0 || r.height <= 0.0 {
            return Vec::new();
        }
        vec![
            Point::new(r.mid_x(), r.mid_y()),
            Point::new(r.mid_x(), r.max_y() + MENU_PROBE_BELOW_OFFSET_PT),
        ]
    }

    /// Returns the first `AXMenu` found at any probe point in `points` or up to
    /// three parent hops above the hit node (`depth < 4`).
    pub fn menu_at<N, FHit, FParent, FRole, S>(
        points: &[Point],
        mut hit: FHit,
        mut parent: FParent,
        mut role: FRole,
    ) -> Option<N>
    where
        FHit: FnMut(Point) -> Option<N>,
        FParent: FnMut(&N) -> Option<N>,
        FRole: FnMut(&N) -> S,
        S: AsRef<str>,
    {
        for &p in points {
            let mut cur = hit(p);
            let mut depth = 0usize;
            while let Some(node) = cur {
                if depth >= MENU_HIT_PARENT_DEPTH {
                    break;
                }
                if role(&node).as_ref() == "AXMenu" {
                    return Some(node);
                }
                cur = parent(&node);
                depth += 1;
            }
        }
        None
    }

    /// Returns the first highlighted (`selected`) `AXMenuItem` across `menus`.
    pub fn menu_selection<N, M, FItems, FRole, FSelected, S>(
        menus: &[M],
        mut items: FItems,
        mut role: FRole,
        mut selected: FSelected,
    ) -> Option<N>
    where
        FItems: FnMut(&M) -> Vec<N>,
        FRole: FnMut(&N) -> S,
        FSelected: FnMut(&N) -> bool,
        S: AsRef<str>,
    {
        for m in menus {
            for item in items(m) {
                if role(&item).as_ref() == "AXMenuItem" && selected(&item) {
                    return Some(item);
                }
            }
        }
        None
    }

    /// Applies [`AX_MESSAGING_TIMEOUT_SECS`] to `node` when present.
    pub fn timed<T: AxTree>(tree: &T, node: Option<T::Id>) -> Option<T::Id> {
        if let Some(n) = node {
            tree.set_messaging_timeout(n, AX_MESSAGING_TIMEOUT_SECS);
        }
        node
    }

    fn make_timed_node<T: AxTree>(tree: &T, id: T::Id) -> TimedNode<T::Id> {
        tree.set_messaging_timeout(id, AX_MESSAGING_TIMEOUT_SECS);
        let head = tree.read_head(id);
        TimedNode {
            id,
            role: head.role,
            subrole: head.subrole,
        }
    }

    /// Walks up from `node` to find its enclosing sheet, dialog, menu, popover,
    /// or window (`FocusGuard::container_of`), without the window fallback.
    pub fn walk_container<T: AxTree>(tree: &T, node: T::Id) -> Option<T::Id> {
        let start = Self::make_timed_node(tree, node);
        FocusGuard::<AxContainer<T::Id>>::container_of(
            start,
            |n: &TimedNode<T::Id>| tree.parent(n.id).map(|p| Self::make_timed_node(tree, p)),
            |n: &TimedNode<T::Id>| n.role.as_str(),
            |n: &TimedNode<T::Id>| n.subrole.as_str(),
            DEFAULT_CONTAINER_WALK_LIMIT,
        )
        .map(|n| n.id)
    }

    /// [`Self::walk_container`], falling back to the element's `AXWindow`
    /// attribute (web fields can sit deeper than the walk limit).
    pub fn container_of<T: AxTree>(tree: &T, node: T::Id) -> Option<T::Id> {
        Self::walk_container(tree, node).or_else(|| Self::timed(tree, tree.window_of(node)))
    }

    /// Determines where key events typed for `field` would land given `app`'s
    /// currently focused element (`FocusGuard::field_focus`).
    pub fn field_focus<T: AxTree>(tree: &T, field: T::Id, app_root: T::Id) -> FieldFocus {
        tree.set_messaging_timeout(app_root, AX_MESSAGING_TIMEOUT_SECS);
        let focused = tree
            .focused(app_root)
            .map(|id| Self::make_timed_node(tree, id));
        let target_field = Self::make_timed_node(tree, field);
        FocusGuard::<AxContainer<T::Id>>::field_focus(
            focused.as_ref(),
            &target_field,
            |n: &TimedNode<T::Id>| {
                Self::walk_container(tree, n.id).map(|id| Self::make_timed_node(tree, id))
            },
            |n: &TimedNode<T::Id>| {
                tree.window_of(n.id)
                    .map(|id| Self::make_timed_node(tree, id))
            },
            |n: &TimedNode<T::Id>| n.role.as_str(),
            |n: &TimedNode<T::Id>| n.subrole.as_str(),
            |a: &TimedNode<T::Id>, b: &TimedNode<T::Id>| a.id == b.id,
        )
    }

    /// Normal layer-0 on-screen window bounds for `pid` in global points.
    pub fn window_bounds(server: &dyn WindowServer, pid: u32) -> Vec<Rect> {
        server
            .listed_windows()
            .into_iter()
            .filter(|w| w.pid == pid && w.layer == 0)
            .map(|w| w.bounds)
            .collect()
    }

    /// The app's on-screen window rectangles in frame pixels (the same
    /// rectangles the capture mask keeps).
    pub fn window_rects(
        server: &dyn WindowServer,
        app: Option<&RunningApp>,
        mapping: Option<&Mapping>,
    ) -> Vec<[i32; 4]> {
        let (Some(app), Some(mapping)) = (app, mapping) else {
            return Vec::new();
        };
        mask_rects(&Self::window_bounds(server, app.pid), mapping)
    }

    /// Every visible window that can put something in front of `pid` (global points).
    pub fn cover_bounds(server: &dyn WindowServer, pid: u32) -> Vec<Rect> {
        let listed = server.listed_windows();
        cover_windows(&listed, pid, server.own_pid())
    }

    /// Frame-pixel rectangles of every window that can put something in front
    /// of `app`: its own windows on every layer, alerts, and system prompts
    /// (excluding menu bar, clock, Dock, notifications, and host overlay).
    pub fn cover_rects(
        server: &dyn WindowServer,
        app: Option<&RunningApp>,
        mapping: Option<&Mapping>,
    ) -> Vec<[i32; 4]> {
        let (Some(app), Some(mapping)) = (app, mapping) else {
            return Vec::new();
        };
        mask_rects(&Self::cover_bounds(server, app.pid), mapping)
    }
}

// ---------------------------------------------------------------------------
// Audio Level Metering & Streaming VoicePlayer
// ---------------------------------------------------------------------------

/// Decodes little-endian signed 16-bit PCM bytes into `i16` samples.
/// A trailing odd byte (if any) is ignored.
pub fn decode_pcm16_le(pcm: &[u8]) -> Vec<i16> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

/// Converts signed 16-bit PCM samples to normalized `f32` in `[-1.0, ~1.0]`.
pub fn pcm16_to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| f32::from(s) / 32_768.0).collect()
}

/// Root-mean-square amplitude of PCM16 samples in `[0.0, 1.0]`.
pub fn audio_rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|&v| {
            let f = f64::from(v) / 32_768.0;
            f * f
        })
        .sum();
    (sum / samples.len() as f64).sqrt()
}

/// Normalized visual level in `[0.0, 1.0]`, mapping dBFS `[-50, 0]` linearly
/// (`AudioLevel.level` in Freefall).
pub fn audio_level(samples: &[i16]) -> f64 {
    let r = audio_rms(samples);
    if r <= 0.0 {
        return 0.0;
    }
    let db = 20.0 * r.log10();
    ((db + 50.0) / 50.0).clamp(0.0, 1.0)
}

/// Errors produced by an [`AudioOutputBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VoicePlayerError {
    #[error("audio engine failed to start: {0}")]
    EngineStartFailed(String),
}

/// Platform audio engine + player node abstraction driven by [`VoicePlayer`].
pub trait AudioOutputBackend: Send {
    /// Returns `true` once the player node has been attached and connected.
    fn is_attached(&self) -> bool;

    /// Attaches the player node and connects it to the mixer at `(sample_rate, channels)`.
    fn attach_and_connect(&mut self, sample_rate: u32, channels: u16);

    /// Returns `true` while the underlying audio engine is running.
    fn is_engine_running(&self) -> bool;

    /// Starts the underlying audio engine.
    fn start_engine(&mut self) -> Result<(), VoicePlayerError>;

    /// Stops the underlying audio engine.
    fn stop_engine(&mut self);

    /// Returns `true` while the player node is actively rendering queued buffers.
    fn is_node_playing(&self) -> bool;

    /// Starts playback on the player node.
    fn start_node(&mut self);

    /// Stops playback on the player node and drops all still-queued audio.
    fn stop_node(&mut self);

    /// Appends a float32 mono buffer to the player node's playback queue.
    fn schedule_buffer(&mut self, samples: Vec<f32>);
}

/// Deterministic offline [`AudioOutputBackend`] mirroring `AVAudioEngine`
/// manual rendering mode for headless runs and unit tests.
#[derive(Debug, Default)]
pub struct OfflineAudioBackend {
    attached: bool,
    attach_count: usize,
    sample_rate: u32,
    channels: u16,
    engine_running: bool,
    node_playing: bool,
    fail_start: bool,
    queue: VecDeque<f32>,
}

impl OfflineAudioBackend {
    /// Creates a new [`OfflineAudioBackend`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures whether [`Self::start_engine`] simulates a hardware start failure.
    pub fn set_fail_start(&mut self, fail: bool) {
        self.fail_start = fail;
    }

    /// Number of times [`Self::attach_and_connect`] was invoked (must stay `<= 1`).
    pub fn attach_count(&self) -> usize {
        self.attach_count
    }

    /// Configured output format `(sample_rate, channels)` after attachment.
    pub fn format(&self) -> (u32, u16) {
        (self.sample_rate, self.channels)
    }

    /// Number of float32 frames currently queued for playback.
    pub fn queued_frames(&self) -> usize {
        self.queue.len()
    }

    /// Simulates Core Audio / OS stopping the engine (e.g. after a hardware
    /// format change) while leaving the player node attached and its queue
    /// untouched until the player recovers.
    pub fn simulate_engine_stop(&mut self) {
        self.engine_running = false;
    }

    /// Renders `frames` offline samples (zero-padded if fewer are queued).
    /// Returns `None` if the engine is not running.
    pub fn render(&mut self, frames: usize) -> Option<Vec<f32>> {
        if !self.engine_running {
            return None;
        }
        let mut out = Vec::with_capacity(frames);
        for _ in 0..frames {
            if self.node_playing {
                out.push(self.queue.pop_front().unwrap_or(0.0));
            } else {
                out.push(0.0);
            }
        }
        Some(out)
    }
}

impl AudioOutputBackend for OfflineAudioBackend {
    fn is_attached(&self) -> bool {
        self.attached
    }

    fn attach_and_connect(&mut self, sample_rate: u32, channels: u16) {
        self.attached = true;
        self.attach_count += 1;
        self.sample_rate = sample_rate;
        self.channels = channels;
    }

    fn is_engine_running(&self) -> bool {
        self.engine_running
    }

    fn start_engine(&mut self) -> Result<(), VoicePlayerError> {
        if self.fail_start {
            return Err(VoicePlayerError::EngineStartFailed(
                "simulated start failure".to_owned(),
            ));
        }
        self.engine_running = true;
        Ok(())
    }

    fn stop_engine(&mut self) {
        self.engine_running = false;
    }

    fn is_node_playing(&self) -> bool {
        self.node_playing
    }

    fn start_node(&mut self) {
        debug_assert!(self.attached, "start_node called before attach_and_connect");
        self.node_playing = true;
    }

    fn stop_node(&mut self) {
        self.node_playing = false;
        self.queue.clear();
    }

    fn schedule_buffer(&mut self, samples: Vec<f32>) {
        debug_assert!(
            self.attached,
            "schedule_buffer called before attach_and_connect"
        );
        self.queue.extend(samples);
    }
}

/// Callback type invoked with the normalized `[0.0, 1.0]` playback level of
/// each incoming PCM16 chunk.
pub type LevelCallback = Arc<dyn Fn(f64) + Send + Sync>;

/// Plays the live agent's voice (PCM16LE 24 kHz mono chunks) as it streams in.
///
/// Setup, scheduling, flushing, and stopping are serialized under a single
/// mutex so concurrent chunks never schedule onto a half-connected node, while
/// `on_level` is invoked outside the backend lock.
pub struct VoicePlayer<B: AudioOutputBackend = OfflineAudioBackend> {
    backend: Mutex<B>,
    on_level: Mutex<Option<LevelCallback>>,
}

impl Default for VoicePlayer<OfflineAudioBackend> {
    fn default() -> Self {
        Self::new()
    }
}

impl VoicePlayer<OfflineAudioBackend> {
    /// Creates a [`VoicePlayer`] backed by [`OfflineAudioBackend`].
    pub fn new() -> Self {
        Self::with_backend(OfflineAudioBackend::new())
    }
}

impl<B: AudioOutputBackend> VoicePlayer<B> {
    /// Creates a [`VoicePlayer`] wrapping a custom [`AudioOutputBackend`].
    pub fn with_backend(backend: B) -> Self {
        Self {
            backend: Mutex::new(backend),
            on_level: Mutex::new(None),
        }
    }

    /// Sets or clears the audio-level callback invoked on each non-empty PCM chunk.
    pub fn set_on_level(&self, callback: Option<LevelCallback>) {
        *self.on_level.lock().unwrap_or_else(|e| e.into_inner()) = callback;
    }

    /// Decodes a little-endian PCM16 24 kHz mono chunk, emits its level meter
    /// reading, and schedules it for playback.
    ///
    /// Returns the number of scheduled frames, or `0` if `pcm` has fewer than
    /// 2 bytes or the audio engine failed to start.
    pub fn play(&self, pcm: &[u8]) -> usize {
        let chunks = pcm.as_chunks::<2>().0;
        let n = chunks.len();
        if n == 0 {
            return 0;
        }
        let mut float_samples = Vec::with_capacity(n);
        let mut sum_sq = 0.0_f64;
        for chunk in chunks {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f64::from(s) / 32_768.0;
            float_samples.push(f as f32);
            sum_sq += f * f;
        }
        let rms = (sum_sq / n as f64).sqrt();
        let level = if rms <= 0.0 {
            0.0
        } else {
            let db = 20.0 * rms.log10();
            ((db + 50.0) / 50.0).clamp(0.0, 1.0)
        };

        // Invoke level callback outside the backend lock.
        let cb = self
            .on_level
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cb) = cb {
            cb(level);
        }

        let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
        if !backend.is_attached() {
            backend.attach_and_connect(VOICE_SAMPLE_RATE_HZ, VOICE_CHANNELS);
        }
        // Core Audio / OS audio backends can stop the engine after a hardware
        // format change while leaving nodes attached and connected.
        if !backend.is_engine_running() {
            backend.stop_node();
            if backend.start_engine().is_err() {
                return 0;
            }
        }
        backend.schedule_buffer(float_samples);
        if !backend.is_node_playing() {
            backend.start_node();
        }
        n
    }

    /// Barge-in: immediately drops whatever audio is still queued.
    pub fn flush(&self) {
        let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
        if backend.is_attached() {
            backend.stop_node();
        }
    }

    /// Stops playback, drops queued audio, and halts the audio engine.
    pub fn stop(&self) {
        let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
        if backend.is_attached() {
            backend.stop_node();
        }
        backend.stop_engine();
    }

    /// Grants synchronized access to the underlying [`AudioOutputBackend`].
    pub fn with_backend_mut<R>(&self, f: impl FnOnce(&mut B) -> R) -> R {
        let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut backend)
    }
}

impl<B: AudioOutputBackend + fmt::Debug> fmt::Debug for VoicePlayer<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoicePlayer")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use skystrike_core::ff_mapping::DisplayGeometry;

    use super::*;

    fn macbook_mapping() -> Mapping {
        Mapping::new(
            1280,
            831,
            DisplayGeometry::new(1, 0.0, 0.0, 1512.0, 982.0, 2.0, true),
        )
    }

    fn identity_mapping() -> Mapping {
        Mapping::new(
            1000,
            1000,
            DisplayGeometry::new(1, 0.0, 0.0, 1000.0, 1000.0, 1.0, true),
        )
    }

    fn ramp(first: i16, step: i16, frames: usize) -> Vec<i16> {
        (0..frames)
            .map(|i| first.wrapping_add((i as i16).wrapping_mul(step)))
            .collect()
    }

    fn encode_pcm16_le(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn matches_pcm(rendered: &[f32], expected: &[i16]) -> bool {
        rendered.len() == expected.len()
            && rendered
                .iter()
                .zip(expected.iter())
                .all(|(&r, &e)| (r - f32::from(e) / 32_768.0).abs() < 0.0001)
    }

    // ---- AXSearch.app / ProcessIdentity tests (AXSearchTests.swift) ----

    #[test]
    fn target_set_but_not_found_reads_no_app() {
        let dir = StaticAppDirectory {
            own_pid: 100,
            frontmost_pid: Some(200),
            apps: vec![RunningApp::new(200, Some("Mail"), Some("com.apple.mail"))],
            identities: HashMap::new(),
        };
        let app = AxSearch::app(&dir, Some("freefall-no-such-app"), None);
        assert!(app.is_none());

        let tree = MemoryAxTree::new();
        let m = macbook_mapping();
        let (name, els) = AxSearch::elements(
            &tree,
            app.as_ref(),
            Some(&m),
            DEFAULT_ELEMENT_LIMIT,
            DEFAULT_MAX_NODES,
        );
        assert!(name.is_none() && els.is_empty());

        let ws = StaticWindowServer::default();
        assert!(AxSearch::window_rects(&ws, app.as_ref(), Some(&m)).is_empty());
    }

    #[test]
    fn bound_target_that_exited_or_reused_pid_reads_no_app() {
        let bound = ProcessIdentity::new(501, 1_700_000_000, 42);
        let mut dir = StaticAppDirectory {
            own_pid: 100,
            frontmost_pid: Some(200),
            apps: vec![
                RunningApp::new(200, Some("Finder"), Some("com.apple.finder")),
                RunningApp::new(501, Some("Target"), Some("com.example.target")),
            ],
            identities: HashMap::from([(501, bound)]),
        };
        assert_eq!(
            AxSearch::app(&dir, Some("Target"), Some(bound)).map(|a| a.pid),
            Some(501)
        );
        // Bound process exited: never falls back to name or frontmost app.
        dir.identities.remove(&501);
        assert!(AxSearch::app(&dir, Some("Target"), Some(bound)).is_none());
        // PID reused by a different process instance: still rejected.
        dir.identities
            .insert(501, ProcessIdentity::new(501, 1_700_000_999, 1));
        assert!(AxSearch::app(&dir, Some("Target"), Some(bound)).is_none());
    }

    #[test]
    fn bound_target_wins_over_name_and_untargeted_skips_own_pid() {
        let bound = ProcessIdentity::new(501, 1000, 1);
        let dir = StaticAppDirectory {
            own_pid: 100,
            frontmost_pid: Some(100),
            apps: vec![
                RunningApp::new(100, Some("SkyStrike"), Some("ai.skystrike.app")),
                RunningApp::new(200, Some("Finder"), Some("com.apple.finder")),
                RunningApp::new(501, Some("Notes"), Some("com.apple.Notes")),
            ],
            identities: HashMap::from([(501, bound)]),
        };
        let picked = AxSearch::app(&dir, Some("Finder"), Some(bound)).unwrap();
        assert_eq!(picked.pid, 501);
        assert_ne!(picked.bundle_id.as_deref(), Some("com.apple.finder"));

        // Without a target, host's own frontmost process is never read.
        assert!(AxSearch::app(&dir, None, None).is_none());

        // Numeric PID string resolves via app_by_pid.
        assert_eq!(
            AxSearch::app(&dir, Some("200"), None).map(|a| a.pid),
            Some(200)
        );
    }

    #[test]
    fn search_field_reported_by_subrole_and_secure_detection() {
        assert_eq!(
            AxSearch::reported_role("AXTextField", "AXSearchField"),
            "AXSearchField"
        );
        assert_eq!(AxSearch::reported_role("AXTextField", ""), "AXTextField");
        assert_eq!(
            AxSearch::reported_role("AXTextArea", "AXSearchField"),
            "AXTextArea"
        );
        assert_eq!(
            AxSearch::reported_role("AXButton", "AXSearchField"),
            "AXButton"
        );

        assert!(AxSearch::is_secure("AXTextField", "AXSecureTextField"));
        assert!(AxSearch::is_secure("AXSecureTextField", ""));
        assert!(!AxSearch::is_secure("AXTextField", ""));
    }

    // ---- ElementContext pure rules (ElementContextTests.swift) ----

    #[test]
    fn dialog_classification_and_text_formatting() {
        assert!(is_dialog("AXSheet", ""));
        assert!(is_dialog("AXWindow", "AXDialog"));
        assert!(is_dialog("AXWindow", "AXSystemDialog"));
        assert!(is_dialog("AXGroup", "AXApplicationDialog"));
        assert!(is_dialog("AXGroup", "AXApplicationAlertDialog"));
        assert!(!is_dialog("AXGroup", ""));
        assert!(!is_dialog("AXWindow", "AXStandardWindow"));

        let text = format_dialog_text(
            "",
            &[
                "Delete “Report 12”?",
                "This  cannot\nbe undone.",
                "Delete “Report 12”?",
            ],
            ELEMENT_DIALOG_LIMIT,
        );
        assert_eq!(text, "Delete “Report 12”? This cannot be undone.");

        let long = "x".repeat(500);
        let capped = format_dialog_text("Warning", &[&long], ELEMENT_DIALOG_LIMIT);
        assert_eq!(capped.chars().count(), ELEMENT_DIALOG_LIMIT);
    }

    #[test]
    fn element_name_ancestor_and_lists_unnamed() {
        assert_eq!(element_name("", "", "", "Move to Trash"), "Move to Trash");
        assert_eq!(element_name("Send", "x", "", "y"), "Send");
        assert_eq!(element_name(" ", "", "", ""), "");

        assert_eq!(
            ancestor_name("AXGroup", "Message actions", "Toolbar"),
            "Message actions"
        );
        assert_eq!(ancestor_name("AXGroup", "", "Toolbar"), "Toolbar");
        assert_eq!(ancestor_name("AXWindow", "Blog post draft", "Toolbar"), "");

        assert!(lists_unnamed(true, "Delete", ""));
        assert!(lists_unnamed(true, "", "Message actions"));
        assert!(!lists_unnamed(true, "", ""));
        assert!(!lists_unnamed(false, "Delete", "x"));
    }

    // ---- Transient-first element walk & password privacy ----

    #[test]
    fn collect_walks_transient_overlays_first_and_strips_secure_fields() {
        let mut tree = MemoryAxTree::new();
        let pid = 501;

        // App root (1) -> Window (2) -> [window-archive button (3), popover (4)]
        // Popover (4) -> [popover-archive button (5), secret password field (6) -> child (7)]
        tree.insert(MemoryAxNode {
            id: 1,
            pid,
            role: "AXApplication".into(),
            windows: vec![2],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 2,
            pid,
            role: "AXWindow".into(),
            subrole: "AXDialog".into(),
            title: "Delete account?".into(),
            frame: Some(Rect::new(0.0, 0.0, 800.0, 600.0)),
            parent: Some(1),
            children: vec![8, 3, 4],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 8,
            pid,
            role: "AXStaticText".into(),
            value: Some("This cannot be undone.".into()),
            frame: Some(Rect::new(20.0, 20.0, 200.0, 20.0)),
            parent: Some(2),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 3,
            pid,
            role: "AXButton".into(),
            title: "Archive".into(),
            identifier: "window-archive".into(),
            frame: Some(Rect::new(100.0, 100.0, 80.0, 30.0)),
            parent: Some(2),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 4,
            pid,
            role: "AXPopover".into(),
            frame: Some(Rect::new(200.0, 200.0, 300.0, 200.0)),
            parent: Some(2),
            children: vec![5, 6],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 5,
            pid,
            role: "AXButton".into(),
            title: "Archive".into(),
            identifier: "popover-archive".into(),
            frame: Some(Rect::new(220.0, 220.0, 80.0, 30.0)),
            parent: Some(4),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 6,
            pid,
            role: "AXTextField".into(),
            subrole: "AXSecureTextField".into(),
            title: "Password".into(),
            identifier: "popover-passcode".into(),
            value: Some("hunter2".into()),
            frame: Some(Rect::new(220.0, 260.0, 160.0, 24.0)),
            parent: Some(4),
            children: vec![7],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 7,
            pid,
            role: "AXStaticText".into(),
            value: Some("secret-child".into()),
            frame: Some(Rect::new(225.0, 265.0, 50.0, 14.0)),
            parent: Some(6),
            ..Default::default()
        });

        let app = RunningApp::new(pid, Some("FixtureApp"), Some("ai.freefall.fixture"));
        let m = identity_mapping();
        let (name, els) = AxSearch::elements(&tree, Some(&app), Some(&m), 300, 4000);
        assert_eq!(name.as_deref(), Some("FixtureApp"));

        // Popover's button appears with layer="popover" and inherits the dialog text from window (2).
        let pop_btn = els
            .iter()
            .find(|e| e.id.as_deref() == Some("popover-archive"))
            .expect("popover button listed");
        assert_eq!(pop_btn.layer.as_deref(), Some("popover"));
        assert_eq!(
            pop_btn.dialog.as_deref(),
            Some("Delete account? This cannot be undone.")
        );

        // No duplicate listing of popover button (popover walked once, not again via window).
        let pop_count = els
            .iter()
            .filter(|e| e.id.as_deref() == Some("popover-archive"))
            .count();
        assert_eq!(pop_count, 1);

        // Secure field is listed by role and frame ONLY; no name, id, value, and child (7) never walked.
        let sec = els
            .iter()
            .find(|e| e.role == "AXSecureTextField")
            .expect("secure field frame listed");
        assert!(sec.title.is_none());
        assert!(sec.label.is_none());
        assert!(sec.id.is_none());
        assert!(sec.value.is_none());
        assert_eq!((sec.x, sec.y, sec.w, sec.h), (220, 260, 160, 24));
        assert!(
            !els.iter()
                .any(|e| e.value.as_deref() == Some("secret-child"))
        );

        // Verify read_details was NEVER called on the secure field (6) or its child (7).
        let detail_ids = tree.details_read_ids();
        assert!(!detail_ids.contains(&6));
        assert!(!detail_ids.contains(&7));
    }

    // ---- Open menu focus & hit-test probes (OpenMenuFocusTests.swift) ----

    #[derive(Clone)]
    struct StubNode {
        role: &'static str,
        selected: bool,
        kids: Vec<StubNode>,
        name: &'static str,
    }

    #[test]
    fn menu_selection_highlights_and_fallbacks() {
        let menu = StubNode {
            role: "AXMenu",
            selected: false,
            name: "menu",
            kids: vec![
                StubNode {
                    role: "AXMenuItem",
                    selected: false,
                    kids: vec![],
                    name: "Light",
                },
                StubNode {
                    role: "AXMenuItem",
                    selected: true,
                    kids: vec![],
                    name: "Dark",
                },
                StubNode {
                    role: "AXMenuItem",
                    selected: false,
                    kids: vec![],
                    name: "Automatic",
                },
            ],
        };
        let pick = |menus: &[StubNode]| -> Option<&'static str> {
            AxSearch::menu_selection(menus, |m| m.kids.clone(), |n| n.role, |n| n.selected)
                .map(|n| n.name)
        };
        assert_eq!(pick(&[menu]), Some("Dark"));
        assert_eq!(pick(&[]), None);

        let none = StubNode {
            role: "AXMenu",
            selected: false,
            name: "none",
            kids: vec![StubNode {
                role: "AXMenuItem",
                selected: false,
                kids: vec![],
                name: "Light",
            }],
        };
        assert_eq!(pick(std::slice::from_ref(&none)), None);

        let not_item = StubNode {
            role: "AXMenu",
            selected: false,
            name: "hdr",
            kids: vec![StubNode {
                role: "AXStaticText",
                selected: true,
                kids: vec![],
                name: "header",
            }],
        };
        assert_eq!(pick(&[not_item]), None);

        // First menu with a highlighted item wins.
        let b = StubNode {
            role: "AXMenu",
            selected: false,
            name: "b",
            kids: vec![StubNode {
                role: "AXMenuItem",
                selected: true,
                kids: vec![],
                name: "Copy",
            }],
        };
        assert_eq!(pick(&[none, b]), Some("Copy"));
    }

    #[test]
    fn menu_probe_points_and_menu_at_hit_test() {
        let pts = AxSearch::menu_probe_points(Rect::new(100.0, 200.0, 120.0, 20.0));
        assert_eq!(
            pts,
            vec![Point::new(160.0, 210.0), Point::new(160.0, 228.0)]
        );
        assert!(AxSearch::menu_probe_points(Rect::ZERO).is_empty());

        let menu = ("AXMenu", "menu");
        let item = ("AXMenuItem", "Light");

        let found = AxSearch::menu_at(
            &pts,
            |p| if p == pts[0] { Some(item) } else { None },
            |n| {
                if n.0 == "AXMenuItem" {
                    Some(menu)
                } else {
                    None
                }
            },
            |n| n.0,
        );
        assert_eq!(found.map(|n| n.1), Some("menu"));

        let below = AxSearch::menu_at(
            &pts,
            |p| if p == pts[1] { Some(item) } else { None },
            |n| {
                if n.0 == "AXMenuItem" {
                    Some(menu)
                } else {
                    None
                }
            },
            |n| n.0,
        );
        assert_eq!(below.map(|n| n.1), Some("menu"));

        let closed = AxSearch::menu_at(
            &pts,
            |p| {
                Some(if p == pts[0] {
                    ("AXPopUpButton", "Theme")
                } else {
                    ("AXWebArea", "page")
                })
            },
            |_| None,
            |n| n.0,
        );
        assert!(closed.is_none());
    }

    #[test]
    fn focus_focus_container_focus_opener_menu_snapshot_and_field_focus() {
        let mut tree = MemoryAxTree::new();
        let pid = 777;

        // App (1) -> Window (2) -> PopUpButton (3) -> Open Menu (4) -> Items (5: Light, 6: Dark [selected])
        // Also another Window (10) -> TextField (11)
        tree.insert(MemoryAxNode {
            id: 1,
            pid,
            role: "AXApplication".into(),
            windows: vec![2, 10],
            focused: Some(3),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 2,
            pid,
            role: "AXWindow".into(),
            title: "Settings".into(),
            parent: Some(1),
            children: vec![3],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 3,
            pid,
            role: "AXPopUpButton".into(),
            title: "Theme".into(),
            frame: Some(Rect::new(100.0, 200.0, 120.0, 20.0)),
            parent: Some(2),
            window: Some(2),
            children: vec![4],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 4,
            pid,
            role: "AXMenu".into(),
            frame: Some(Rect::new(100.0, 200.0, 120.0, 60.0)),
            parent: Some(3),
            window: Some(2),
            children: vec![5, 6],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 5,
            pid,
            role: "AXMenuItem".into(),
            title: "Light".into(),
            frame: Some(Rect::new(100.0, 200.0, 120.0, 20.0)),
            parent: Some(4),
            window: Some(2),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 6,
            pid,
            role: "AXMenuItem".into(),
            title: "Dark".into(),
            selected: true,
            frame: Some(Rect::new(100.0, 220.0, 120.0, 20.0)),
            parent: Some(4),
            window: Some(2),
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 10,
            pid,
            role: "AXWindow".into(),
            title: "Editor".into(),
            parent: Some(1),
            children: vec![11],
            ..Default::default()
        });
        tree.insert(MemoryAxNode {
            id: 11,
            pid,
            role: "AXTextField".into(),
            parent: Some(10),
            window: Some(10),
            ..Default::default()
        });

        let app = RunningApp::new(pid, Some("Demo"), Some("com.example.demo"));
        let info = AxSearch::focus(&tree, Some(&app)).unwrap();
        assert_eq!(info.role, "AXMenuItem");
        assert_eq!(info.title, "Dark");

        // focus_container is the open menu (4); focus_opener is the pop-up button's window (2).
        assert_eq!(
            AxSearch::focus_container(&tree, Some(&app)),
            Some(AxContainer::new(4))
        );
        assert_eq!(
            AxSearch::focus_opener(&tree, Some(&app)),
            Some(AxContainer::new(2))
        );

        let snap = AxSearch::menu_snapshot(&tree, Some(&app), DEFAULT_MENU_MAX_ITEMS).unwrap();
        assert_eq!(snap.menu, AxContainer::new(4));
        assert_eq!(snap.items.len(), 2);
        assert_eq!(snap.title_at(Point::new(150.0, 210.0)), Some("Light"));
        assert_eq!(snap.title_at(Point::new(150.0, 230.0)), Some("Dark"));
        assert_eq!(snap.title_at(Point::new(10.0, 10.0)), None);

        // field_focus: focused is pop-up button (3) in window (2); field (11) is in window (10) -> OtherWindow.
        assert_eq!(AxSearch::field_focus(&tree, 11, 1), FieldFocus::OtherWindow);
        // field in the same window (3) -> InField.
        assert_eq!(AxSearch::field_focus(&tree, 3, 1), FieldFocus::InField);

        // If focus moves to a sheet (20), field_focus on window (10)'s field is Blocked.
        tree.insert(MemoryAxNode {
            id: 20,
            pid,
            role: "AXSheet".into(),
            parent: Some(10),
            window: Some(10),
            ..Default::default()
        });
        tree.nodes.get_mut(&1).unwrap().focused = Some(20);
        assert_eq!(AxSearch::field_focus(&tree, 11, 1), FieldFocus::Blocked);
    }

    // ---- Mask & Cover window geometry (CapturePlanTests.swift) ----

    #[test]
    fn mask_rects_and_cover_windows_match_capture_plan_rules() {
        let m = macbook_mapping();
        let rects = mask_rects(
            &[
                Rect::new(1052.0, 570.0, 420.0, 372.0),
                Rect::new(1400.0, 900.0, 300.0, 300.0),
                Rect::new(-1600.0, 0.0, 800.0, 600.0),
            ],
            &m,
        );
        assert_eq!(rects.len(), 2);
        assert_eq!(rects[0][0], 890);
        assert_eq!(rects[0][1], 482);
        assert!(rects[0][0] + rects[0][2] <= 1280 && rects[0][1] + rects[0][3] <= 831);
        assert_eq!(rects[1][0] + rects[1][2], 1280);
        assert_eq!(rects[1][1] + rects[1][3], 831);

        let target = 501;
        let own = 42;
        let make = |pid, layer, bundle: Option<&str>, alpha, x| ListedWindow {
            pid,
            layer,
            alpha,
            bundle_id: bundle.map(str::to_owned),
            bounds: Rect::new(x, 0.0, 100.0, 100.0),
        };
        let listed = vec![
            make(target, 0, None, 1.0, 1.0),
            make(target, 8, None, 1.0, 2.0),
            make(900, 8, Some("com.apple.UserNotificationCenter"), 1.0, 3.0),
            make(901, 0, Some("com.apple.SecurityAgent"), 1.0, 4.0),
            make(902, 1000, None, 1.0, 5.0),
            make(903, 0, Some("com.apple.Safari"), 1.0, 6.0),
            make(904, 23, Some("com.apple.notificationcenterui"), 1.0, 7.0),
            make(905, 25, Some("com.apple.controlcenter"), 1.0, 8.0),
            make(906, 24, None, 1.0, 9.0),
            make(907, 20, Some("com.apple.dock"), 1.0, 10.0),
            make(own, 1000, None, 1.0, 11.0),
            make(908, 3, None, 0.0, 12.0),
            make(target, -1, None, 1.0, 13.0),
        ];
        let xs: Vec<f64> = cover_windows(&listed, target, own)
            .into_iter()
            .map(|r| r.x)
            .collect();
        assert_eq!(xs, vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        let ws = StaticWindowServer {
            own_pid: own,
            windows: listed,
        };
        let app = RunningApp::new(target, Some("Target"), None::<String>);
        // window_rects only keeps target's layer-0 window; cover_rects keeps all 5.
        assert_eq!(AxSearch::window_rects(&ws, Some(&app), Some(&m)).len(), 1);
        assert_eq!(AxSearch::cover_rects(&ws, Some(&app), Some(&m)).len(), 5);
    }

    // ---- VoicePlayer & AudioLevel tests (VoicePlayerTests.swift) ----

    #[test]
    fn audio_rms_and_level_bounds() {
        assert_eq!(audio_rms(&[]), 0.0);
        assert_eq!(audio_level(&[]), 0.0);
        assert_eq!(audio_level(&[0, 0, 0, 0]), 0.0);
        // Full-scale signal maps to 1.0.
        assert!((audio_level(&[i16::MIN, i16::MIN]) - 1.0).abs() < 1e-6);
        // Mid-scale signal maps cleanly between 0 and 1.
        let mid = audio_level(&[4096, -4096, 4096, -4096]);
        assert!(mid > 0.5 && mid < 0.8, "mid={mid}");
    }

    #[test]
    fn voice_player_plays_only_new_audio_after_engine_or_player_stops() {
        let player = VoicePlayer::new();
        let old = ramp(1_000, 20, 256);
        let new = ramp(-1_000, -30, 256);
        let old_bytes = encode_pcm16_le(&old);
        let new_bytes = encode_pcm16_le(&new);

        for kind in 0..3 {
            assert_eq!(player.play(&old_bytes), 256);
            let started = player
                .with_backend_mut(|b| b.render(100))
                .expect("engine running");
            assert!(matches_pcm(&started, &old[..100]));

            match kind {
                0 => player.with_backend_mut(|b| b.simulate_engine_stop()),
                1 => player.flush(),
                _ => player.stop(),
            }

            assert_eq!(player.play(&new_bytes), 256);
            let resumed = player
                .with_backend_mut(|b| b.render(256))
                .expect("engine restarted");
            assert!(matches_pcm(&resumed, &new));
            player.flush();
        }
        player.stop();
    }

    #[test]
    fn voice_player_sets_up_once_when_playback_starts_concurrently() {
        let samples = ramp(1_000, 20, 256);
        let pcm = Arc::new(encode_pcm16_le(&samples));

        for _ in 0..25 {
            let player = Arc::new(VoicePlayer::new());
            let level_hits = Arc::new(AtomicUsize::new(0));
            let hits_clone = Arc::clone(&level_hits);
            player.set_on_level(Some(Arc::new(move |lvl| {
                assert!((0.0..=1.0).contains(&lvl));
                hits_clone.fetch_add(1, Ordering::Relaxed);
            })));

            let mut handles = Vec::new();
            for i in 0..4 {
                let p = Arc::clone(&player);
                let data = Arc::clone(&pcm);
                handles.push(thread::spawn(move || {
                    if i == 3 {
                        p.flush();
                    } else {
                        p.play(&data);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }

            assert_eq!(player.with_backend_mut(|b| b.attach_count()), 1);
            assert_eq!(
                player.with_backend_mut(|b| b.format()),
                (VOICE_SAMPLE_RATE_HZ, VOICE_CHANNELS)
            );
            assert_eq!(level_hits.load(Ordering::Relaxed), 3);

            player.flush();
            assert_eq!(player.play(&pcm), 256);
            let rendered = player
                .with_backend_mut(|b| b.render(256))
                .expect("engine running");
            assert!(matches_pcm(&rendered, &samples));
            player.stop();
        }
    }

    #[test]
    fn voice_player_handles_empty_odd_bytes_and_engine_start_failure() {
        let player = VoicePlayer::new();
        assert_eq!(player.play(&[]), 0);
        assert_eq!(player.play(&[0x42]), 0);

        player.with_backend_mut(|b| b.set_fail_start(true));
        let pcm = encode_pcm16_le(&[1000, 2000]);
        assert_eq!(player.play(&pcm), 0);
        assert_eq!(player.with_backend_mut(|b| b.queued_frames()), 0);
    }
}
