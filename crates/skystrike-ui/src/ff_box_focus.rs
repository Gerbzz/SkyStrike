//! Command-box Ask field keyboard focus coordinator (clean-room Rust port of
//! Freefall's `CommandBoxFocus.swift`).
//!
//! When the command box opens via a global shortcut or tray click, the window
//! may appear while another application still owns foreground activation, or
//! another app (such as an IDE) may reclaim activation fractions of a second
//! later. This module models:
//!
//! 1. **View-hierarchy Ask field discovery** ([`ask_field`], [`ask_field_matching`]):
//!    prefers the editable, visible text field matching the Ask placeholder
//!    (plain or attributed), falling back to the first editable visible text
//!    field in depth-first pre-order.
//! 2. **First-responder & field-editor detection** ([`is_focused`], [`focus`],
//!    [`has_keyboard`]): recognizes both direct widget focus and an active field
//!    editor editing on behalf of the Ask field.
//! 3. **Deferred retry & activation state machine** ([`CommandBoxFocusSession`]):
//!    sans-IO port of `CommandBoxFocus.focusWhenReady`, handling:
//!    - deferral to the next main-loop turn so newly mounted UI builds its field;
//!    - cooperative activation retries every `retry_after_secs` up to `wait_secs`
//!      (capped at `max(1, floor(wait / max(retry_after, 0.01)) - 1)` tries);
//!    - a one-shot app-activation observer that expires at `wait_secs` and leaves
//!      another window (e.g. Settings) with the keyboard if the user switched;
//!    - a `wait_secs` missed-keyboard check that runs even when the app started
//!      active (catching foreground theft right after activation);
//!    - non-activating floating panel mode (`activates = false`), which never
//!      requests app activation and retries window focus directly.
//! 4. **Monotonic clock & `egui` adapters** ([`CommandBoxFocusTracker`],
//!    [`EguiBoxFocus`]) for direct integration into SkyStrike's UI loop.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// SkyStrike's default Ask field placeholder text.
pub const ASK_PLACEHOLDER: &str = "Ask SkyStrike to do something";

/// Upstream Freefall Ask field placeholder text (also matched by default).
pub const LEGACY_ASK_PLACEHOLDER: &str = "Ask Freefall to do something";

/// Default maximum time (seconds) to retry focus/activation and wait before
/// reporting a missed-keyboard notice.
pub const DEFAULT_WAIT_SECS: f64 = 2.0;

/// Default interval (seconds) between activation/focus retries.
pub const DEFAULT_RETRY_AFTER_SECS: f64 = 0.1;

/// Lower bound (seconds) applied to `retry_after_secs` when computing the retry
/// budget, matching `max(retryAfter, 0.01)` in Freefall.
pub const MIN_RETRY_AFTER_SECS: f64 = 0.01;

/// Stable identifier for a node in a window's view/widget hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FocusNodeId(pub u64);

impl FocusNodeId {
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }
}

/// Stable identifier for a host window or panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FocusWindowId(pub u64);

impl FocusWindowId {
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }
}

/// Semantic kind of a node inside a window's content view tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusViewKind {
    Container,
    TextField,
    Button,
    Other,
}

/// Node in a window's content view hierarchy inspected by [`ask_field`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusViewNode {
    pub id: FocusNodeId,
    pub kind: FocusViewKind,
    pub editable: bool,
    pub hidden: bool,
    pub placeholder: Option<String>,
    pub attributed_placeholder: Option<String>,
    pub children: Vec<FocusViewNode>,
}

impl FocusViewNode {
    /// Creates a container node with child subviews.
    #[must_use]
    pub fn container(id: FocusNodeId, children: Vec<FocusViewNode>) -> Self {
        Self {
            id,
            kind: FocusViewKind::Container,
            editable: false,
            hidden: false,
            placeholder: None,
            attributed_placeholder: None,
            children,
        }
    }

    /// Creates an editable, visible text field with an optional plain placeholder.
    #[must_use]
    pub fn text_field(id: FocusNodeId, placeholder: Option<impl Into<String>>) -> Self {
        Self {
            id,
            kind: FocusViewKind::TextField,
            editable: true,
            hidden: false,
            placeholder: placeholder.map(Into::into),
            attributed_placeholder: None,
            children: Vec::new(),
        }
    }

    /// Creates an editable, visible text field without a placeholder.
    #[must_use]
    pub fn text_field_unlabeled(id: FocusNodeId) -> Self {
        Self {
            id,
            kind: FocusViewKind::TextField,
            editable: true,
            hidden: false,
            placeholder: None,
            attributed_placeholder: None,
            children: Vec::new(),
        }
    }

    /// Creates an editable, visible text field whose placeholder is supplied as an
    /// attributed string (mirroring `NSTextField.placeholderAttributedString`).
    #[must_use]
    pub fn attributed_text_field(
        id: FocusNodeId,
        attributed_placeholder: impl Into<String>,
    ) -> Self {
        Self {
            id,
            kind: FocusViewKind::TextField,
            editable: true,
            hidden: false,
            placeholder: None,
            attributed_placeholder: Some(attributed_placeholder.into()),
            children: Vec::new(),
        }
    }

    /// Creates a non-editable button control (such as a Settings gear).
    #[must_use]
    pub fn button(id: FocusNodeId) -> Self {
        Self {
            id,
            kind: FocusViewKind::Button,
            editable: false,
            hidden: false,
            placeholder: None,
            attributed_placeholder: None,
            children: Vec::new(),
        }
    }

    /// Overrides whether this node is editable.
    #[must_use]
    pub fn with_editable(mut self, editable: bool) -> Self {
        self.editable = editable;
        self
    }

    /// Overrides whether this node is hidden.
    #[must_use]
    pub fn with_hidden(mut self, hidden: bool) -> Self {
        self.hidden = hidden;
        self
    }

    /// Replaces the child subviews of this node.
    #[must_use]
    pub fn with_children(mut self, children: Vec<FocusViewNode>) -> Self {
        self.children = children;
        self
    }

    /// Returns `true` when this node is a visible, editable text field.
    #[must_use]
    pub const fn is_editable_visible_text_field(&self) -> bool {
        matches!(self.kind, FocusViewKind::TextField) && self.editable && !self.hidden
    }

    /// Returns `true` when either the plain or attributed placeholder equals `expected`.
    #[must_use]
    pub fn matches_placeholder(&self, expected: &str) -> bool {
        self.placeholder.as_deref() == Some(expected)
            || self.attributed_placeholder.as_deref() == Some(expected)
    }
}

/// The current first responder inside a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirstResponder {
    /// The control itself is the first responder.
    Node(FocusNodeId),
    /// A shared field editor (`NSTextView` with `isFieldEditor == true`) is
    /// actively editing on behalf of `delegate`.
    FieldEditor {
        editor_id: FocusNodeId,
        delegate: FocusNodeId,
    },
}

impl FirstResponder {
    /// Returns `true` if `self` represents `field_id` directly or via its field editor.
    #[must_use]
    pub const fn targets(self, field_id: FocusNodeId) -> bool {
        match self {
            Self::Node(id) => id.0 == field_id.0,
            Self::FieldEditor { delegate, .. } => delegate.0 == field_id.0,
        }
    }
}

/// Host window abstraction mirroring the `NSWindow` operations used by
/// `CommandBoxFocus`.
pub trait FocusWindow {
    fn id(&self) -> FocusWindowId;
    fn is_visible(&self) -> bool;
    fn is_key_window(&self) -> bool;
    fn content_view(&self) -> Option<&FocusViewNode>;
    fn layout_subtree_if_needed(&mut self);
    fn make_key(&mut self);
    fn first_responder(&self) -> Option<FirstResponder>;
    fn make_first_responder(&mut self, target: Option<FocusNodeId>) -> bool;
}

/// In-memory [`FocusWindow`] implementation suitable for pure-Rust state
/// tracking, headless simulations, and unit tests.
#[derive(Debug, Clone)]
pub struct BoxFocusWindow {
    id: FocusWindowId,
    visible: bool,
    key_window: bool,
    content: Option<FocusViewNode>,
    deferred_content: Option<FocusViewNode>,
    first_responder: Option<FirstResponder>,
    use_field_editor: bool,
    field_editor_id: FocusNodeId,
    refuse_first_responder: bool,
    layout_passes: usize,
    make_key_calls: usize,
    make_first_responder_calls: usize,
}

impl BoxFocusWindow {
    /// Creates a new hidden, non-key window with an optional content view tree.
    #[must_use]
    pub fn new(id: FocusWindowId, content: Option<FocusViewNode>) -> Self {
        Self {
            id,
            visible: false,
            key_window: false,
            content,
            deferred_content: None,
            first_responder: None,
            use_field_editor: false,
            field_editor_id: FocusNodeId::new(u64::MAX),
            refuse_first_responder: false,
            layout_passes: 0,
            make_key_calls: 0,
            make_first_responder_calls: 0,
        }
    }

    /// Sets whether the window reports itself visible on screen.
    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    /// Sets whether the window currently holds key-window status.
    pub fn set_key_window(&mut self, key: bool) {
        self.key_window = key;
    }

    /// Replaces the window's content view immediately.
    pub fn set_content_view(&mut self, content: Option<FocusViewNode>) {
        self.content = content;
    }

    /// Supplies a content view tree that will be installed on the next
    /// [`FocusWindow::layout_subtree_if_needed`] pass (modeling lazy UI hosting).
    pub fn set_deferred_content(&mut self, content: FocusViewNode) {
        self.deferred_content = Some(content);
    }

    /// Configures `make_first_responder` to install a [`FirstResponder::FieldEditor`]
    /// delegating to the target field instead of a direct [`FirstResponder::Node`].
    pub fn set_use_field_editor(&mut self, enabled: bool, editor_id: FocusNodeId) {
        self.use_field_editor = enabled;
        self.field_editor_id = editor_id;
    }

    /// Forces `make_first_responder` to reject non-`None` focus requests.
    pub fn set_refuse_first_responder(&mut self, refuse: bool) {
        self.refuse_first_responder = refuse;
    }

    /// Directly assigns the window's first responder (e.g. for custom test states).
    pub fn set_first_responder_raw(&mut self, responder: Option<FirstResponder>) {
        self.first_responder = responder;
    }

    /// Number of [`FocusWindow::layout_subtree_if_needed`] invocations recorded.
    #[must_use]
    pub const fn layout_passes(&self) -> usize {
        self.layout_passes
    }

    /// Number of [`FocusWindow::make_key`] invocations recorded.
    #[must_use]
    pub const fn make_key_calls(&self) -> usize {
        self.make_key_calls
    }

    /// Number of [`FocusWindow::make_first_responder`] invocations recorded.
    #[must_use]
    pub const fn make_first_responder_calls(&self) -> usize {
        self.make_first_responder_calls
    }
}

impl FocusWindow for BoxFocusWindow {
    fn id(&self) -> FocusWindowId {
        self.id
    }

    fn is_visible(&self) -> bool {
        self.visible
    }

    fn is_key_window(&self) -> bool {
        self.key_window
    }

    fn content_view(&self) -> Option<&FocusViewNode> {
        self.content.as_ref()
    }

    fn layout_subtree_if_needed(&mut self) {
        self.layout_passes += 1;
        if let Some(pending) = self.deferred_content.take() {
            self.content = Some(pending);
        }
    }

    fn make_key(&mut self) {
        self.make_key_calls += 1;
        self.key_window = true;
    }

    fn first_responder(&self) -> Option<FirstResponder> {
        self.first_responder
    }

    fn make_first_responder(&mut self, target: Option<FocusNodeId>) -> bool {
        self.make_first_responder_calls += 1;
        match target {
            None => {
                self.first_responder = None;
                true
            }
            Some(node_id) => {
                if self.refuse_first_responder {
                    return false;
                }
                self.first_responder = Some(if self.use_field_editor {
                    FirstResponder::FieldEditor {
                        editor_id: self.field_editor_id,
                        delegate: node_id,
                    }
                } else {
                    FirstResponder::Node(node_id)
                });
                true
            }
        }
    }
}

/// Finds the Ask field in `root`: the first editable, visible text field matching
/// [`ASK_PLACEHOLDER`] or [`LEGACY_ASK_PLACEHOLDER`] (plain or attributed), or
/// else the first editable, visible text field in depth-first pre-order.
#[must_use]
pub fn ask_field(root: &FocusViewNode) -> Option<&FocusViewNode> {
    ask_field_matching_any(root, &[ASK_PLACEHOLDER, LEGACY_ASK_PLACEHOLDER])
}

/// Finds the Ask field in `root` matching an exact `placeholder` string (plain
/// or attributed), else falling back to the first editable, visible text field.
#[must_use]
pub fn ask_field_matching<'a>(
    root: &'a FocusViewNode,
    placeholder: &str,
) -> Option<&'a FocusViewNode> {
    ask_field_matching_any(root, &[placeholder])
}

fn ask_field_matching_any<'a>(
    root: &'a FocusViewNode,
    placeholders: &[&str],
) -> Option<&'a FocusViewNode> {
    fn walk<'a>(
        node: &'a FocusViewNode,
        placeholders: &[&str],
        first: &mut Option<&'a FocusViewNode>,
    ) -> Option<&'a FocusViewNode> {
        if node.is_editable_visible_text_field() {
            if placeholders.iter().any(|p| node.matches_placeholder(p)) {
                return Some(node);
            }
            if first.is_none() {
                *first = Some(node);
            }
        }
        for child in &node.children {
            if let Some(found) = walk(child, placeholders, first) {
                return Some(found);
            }
        }
        None
    }

    let mut first = None;
    walk(root, placeholders, &mut first).or(first)
}

/// Returns `true` when `field_id` is the window's first responder (directly or
/// via its active field editor).
#[must_use]
pub fn is_focused(field_id: FocusNodeId, window: &dyn FocusWindow) -> bool {
    window
        .first_responder()
        .is_some_and(|responder| responder.targets(field_id))
}

/// Lays out `window`'s content view, makes `window` key if it is visible, and
/// sets its Ask field as first responder. Returns `true` when the Ask field now
/// holds focus.
pub fn focus(window: &mut dyn FocusWindow) -> bool {
    focus_with_matcher(window, ask_field)
}

/// Same as [`focus`], using an explicit Ask field `placeholder`.
pub fn focus_matching(window: &mut dyn FocusWindow, placeholder: &str) -> bool {
    focus_with_matcher(window, |root| ask_field_matching(root, placeholder))
}

fn focus_with_matcher<F>(window: &mut dyn FocusWindow, matcher: F) -> bool
where
    F: Fn(&FocusViewNode) -> Option<&FocusViewNode>,
{
    window.layout_subtree_if_needed();

    let Some(field_id) = window.content_view().and_then(matcher).map(|node| node.id) else {
        return false;
    };

    if window.is_visible() {
        window.make_key();
    }
    if !is_focused(field_id, &*window) {
        let _ = window.make_first_responder(Some(field_id));
    }
    is_focused(field_id, &*window)
}

/// Returns `true` when typing reaches the Ask field: `window` is the key window
/// and its Ask field is focused.
#[must_use]
pub fn has_keyboard(window: &dyn FocusWindow) -> bool {
    has_keyboard_with_matcher(window, ask_field)
}

/// Same as [`has_keyboard`], using an explicit Ask field `placeholder`.
#[must_use]
pub fn has_keyboard_matching(window: &dyn FocusWindow, placeholder: &str) -> bool {
    has_keyboard_with_matcher(window, |root| ask_field_matching(root, placeholder))
}

fn has_keyboard_with_matcher<F>(window: &dyn FocusWindow, matcher: F) -> bool
where
    F: Fn(&FocusViewNode) -> Option<&FocusViewNode>,
{
    if !window.is_key_window() {
        return false;
    }
    let Some(content) = window.content_view() else {
        return false;
    };
    let Some(field) = matcher(content) else {
        return false;
    };
    is_focused(field.id, window)
}

/// Timing and activation policy for [`CommandBoxFocusSession`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FocusPolicy {
    /// Maximum window (seconds) to retry activation/focus and keep the
    /// activation observer alive before evaluating whether the keyboard was missed.
    pub wait_secs: f64,
    /// Delay (seconds) between consecutive retry checks.
    pub retry_after_secs: f64,
    /// `true` for activating windows/popovers (requests app activation and
    /// observes `didBecomeActive`); `false` for non-activating floating panels
    /// that take key status without activating the app.
    pub activates: bool,
}

impl Default for FocusPolicy {
    fn default() -> Self {
        Self::popover()
    }
}

impl FocusPolicy {
    /// Policy for an anchored popover or regular window that requires app activation.
    #[must_use]
    pub const fn popover() -> Self {
        Self {
            wait_secs: DEFAULT_WAIT_SECS,
            retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
            activates: true,
        }
    }

    /// Policy for a non-activating floating command panel (`CommandBoxPanel`)
    /// that takes keyboard focus without bringing the whole app to front.
    #[must_use]
    pub const fn non_activating_panel() -> Self {
        Self {
            wait_secs: DEFAULT_WAIT_SECS,
            retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
            activates: false,
        }
    }

    #[must_use]
    pub const fn with_wait_secs(mut self, wait_secs: f64) -> Self {
        self.wait_secs = wait_secs;
        self
    }

    #[must_use]
    pub const fn with_retry_after_secs(mut self, retry_after_secs: f64) -> Self {
        self.retry_after_secs = retry_after_secs;
        self
    }

    #[must_use]
    pub const fn with_activates(mut self, activates: bool) -> Self {
        self.activates = activates;
        self
    }

    /// Clamped retry interval (`>= MIN_RETRY_AFTER_SECS`) used for budget math.
    #[must_use]
    pub fn clamped_retry_after(&self) -> f64 {
        if self.retry_after_secs.is_finite() {
            self.retry_after_secs.max(MIN_RETRY_AFTER_SECS)
        } else {
            MIN_RETRY_AFTER_SECS
        }
    }

    /// Maximum number of scheduled retry ticks within `wait_secs`.
    ///
    /// Matches Freefall's `max(1, Int(wait / max(retryAfter, 0.01)) - 1)`.
    #[must_use]
    pub fn retry_budget(&self) -> usize {
        if !self.wait_secs.is_finite() || self.wait_secs <= 0.0 {
            return 1;
        }
        let step = self.clamped_retry_after();
        let ratio = (self.wait_secs / step).trunc();
        if !ratio.is_finite() || ratio <= 2.0 {
            return 1;
        }
        let capped = ratio.min(i64::MAX as f64) as i64;
        (capped - 1).max(1) as usize
    }
}

/// Snapshot of host window and application state sampled when a focus-session
/// event or timer fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusWindowProbe {
    /// `false` if the target window was closed or deallocated (`weak window == nil`).
    pub window_alive: bool,
    /// Whether the target window is currently visible on screen.
    pub window_visible: bool,
    /// Whether the application is currently active in the foreground.
    pub app_active: bool,
    /// Whether keystrokes currently reach the target window's Ask field.
    pub has_keyboard: bool,
    /// The application's current key window, if any (checked on `didBecomeActive`
    /// so focus is not stolen back if the user moved to Settings or another window).
    pub app_key_window: Option<FocusWindowId>,
}

impl FocusWindowProbe {
    /// Builds a probe for a live [`FocusWindow`] combined with app-level state.
    #[must_use]
    pub fn from_window(
        window: &dyn FocusWindow,
        app_active: bool,
        app_key_window: Option<FocusWindowId>,
    ) -> Self {
        Self {
            window_alive: true,
            window_visible: window.is_visible(),
            app_active,
            has_keyboard: has_keyboard(window),
            app_key_window,
        }
    }

    /// Builds a probe representing a window that has already been dropped.
    #[must_use]
    pub const fn dropped() -> Self {
        Self {
            window_alive: false,
            window_visible: false,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        }
    }
}

/// Kind of timer scheduled by [`CommandBoxFocusSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusTimerKind {
    /// Periodic retry timer (`retry_after_secs`).
    Retry,
    /// Final deadline timer (`wait_secs`) that disarms the activation observer
    /// and checks whether keyboard focus was missed.
    WaitDeadline,
}

/// Timer scheduling request emitted by [`CommandBoxFocusSession`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScheduledFocusTimer {
    pub id: u64,
    pub kind: FocusTimerKind,
    pub delay_secs: f64,
}

/// Side-effect command emitted by [`CommandBoxFocusSession`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FocusCommand {
    /// Call [`focus`] on the target window.
    FocusWindow(FocusWindowId),
    /// Ask the OS to activate the application (cooperative activation).
    ActivateApp,
    /// Schedule a one-shot timer and feed its `id` back via
    /// [`CommandBoxFocusSession::on_timer`].
    ScheduleTimer(ScheduledFocusTimer),
    /// Begin listening for the OS "application did become active" notification.
    ObserveAppDidBecomeActive,
    /// Stop listening for the "application did become active" notification.
    RemoveAppDidBecomeActiveObserver,
    /// Notify the user/UI that the box is still visible without keyboard focus.
    ReportKeyboardMissed,
}

/// Lifecycle phase of a [`CommandBoxFocusSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusSessionPhase {
    /// Created and waiting for the next main-loop turn before initial focus.
    Deferred,
    /// Initial focus ran; timers and/or the activation observer are still active.
    Monitoring,
    /// All retries, deadlines, and observers have completed or been cancelled.
    Completed,
}

/// Pure sans-IO state machine porting `CommandBoxFocus.focusWhenReady`.
///
/// Typical flow:
/// 1. Construct with [`Self::new`] when the command box opens (starts in
///    [`FocusSessionPhase::Deferred`], matching `DispatchQueue.main.async`).
/// 2. On the next main-loop turn, call [`Self::on_next_turn`] and execute the
///    returned [`FocusCommand`]s.
/// 3. Feed scheduled timer expirations into [`Self::on_timer`] and app
///    activation notifications into [`Self::on_app_did_become_active`].
#[derive(Debug, Clone)]
pub struct CommandBoxFocusSession {
    window_id: FocusWindowId,
    policy: FocusPolicy,
    phase: FocusSessionPhase,
    retries_left: usize,
    retry_timer_id: Option<u64>,
    deadline_timer_id: Option<u64>,
    observing_activation: bool,
    missed_reported: bool,
    next_timer_id: u64,
}

impl CommandBoxFocusSession {
    /// Creates a new focus session in [`FocusSessionPhase::Deferred`].
    #[must_use]
    pub fn new(window_id: FocusWindowId, policy: FocusPolicy) -> Self {
        Self {
            window_id,
            policy,
            phase: FocusSessionPhase::Deferred,
            retries_left: 0,
            retry_timer_id: None,
            deadline_timer_id: None,
            observing_activation: false,
            missed_reported: false,
            next_timer_id: 1,
        }
    }

    #[must_use]
    pub const fn window_id(&self) -> FocusWindowId {
        self.window_id
    }

    #[must_use]
    pub const fn policy(&self) -> FocusPolicy {
        self.policy
    }

    #[must_use]
    pub const fn phase(&self) -> FocusSessionPhase {
        self.phase
    }

    #[must_use]
    pub const fn is_observing_activation(&self) -> bool {
        self.observing_activation
    }

    #[must_use]
    pub const fn retries_left(&self) -> usize {
        self.retries_left
    }

    #[must_use]
    pub const fn missed_reported(&self) -> bool {
        self.missed_reported
    }

    fn alloc_timer(&mut self, kind: FocusTimerKind, delay_secs: f64) -> ScheduledFocusTimer {
        let id = self.next_timer_id;
        self.next_timer_id = self.next_timer_id.saturating_add(1);
        ScheduledFocusTimer {
            id,
            kind,
            delay_secs,
        }
    }

    fn maybe_complete(&mut self) {
        if self.phase == FocusSessionPhase::Monitoring
            && self.retry_timer_id.is_none()
            && self.deadline_timer_id.is_none()
            && !self.observing_activation
        {
            self.phase = FocusSessionPhase::Completed;
        }
    }

    /// Runs the deferred next-turn step (the body of `DispatchQueue.main.async`).
    ///
    /// Emits an immediate [`FocusCommand::FocusWindow`], schedules the retry and
    /// wait-deadline timers according to [`FocusPolicy`], and registers a one-shot
    /// app-activation observer when `policy.activates && !probe.app_active`.
    pub fn on_next_turn(&mut self, probe: FocusWindowProbe) -> Vec<FocusCommand> {
        if self.phase != FocusSessionPhase::Deferred {
            return Vec::new();
        }
        if !probe.window_alive {
            self.phase = FocusSessionPhase::Completed;
            return Vec::new();
        }

        self.phase = FocusSessionPhase::Monitoring;
        let mut commands = Vec::with_capacity(4);
        commands.push(FocusCommand::FocusWindow(self.window_id));

        let tries = self.policy.retry_budget();

        if !self.policy.activates {
            self.retries_left = tries;
            let retry_timer = self.alloc_timer(FocusTimerKind::Retry, self.policy.retry_after_secs);
            self.retry_timer_id = Some(retry_timer.id);
            commands.push(FocusCommand::ScheduleTimer(retry_timer));

            let deadline_timer =
                self.alloc_timer(FocusTimerKind::WaitDeadline, self.policy.wait_secs);
            self.deadline_timer_id = Some(deadline_timer.id);
            commands.push(FocusCommand::ScheduleTimer(deadline_timer));
            return commands;
        }

        let active = probe.app_active;
        if !active {
            self.retries_left = tries;
            let retry_timer = self.alloc_timer(FocusTimerKind::Retry, self.policy.retry_after_secs);
            self.retry_timer_id = Some(retry_timer.id);
            commands.push(FocusCommand::ScheduleTimer(retry_timer));
        }

        let deadline_timer = self.alloc_timer(FocusTimerKind::WaitDeadline, self.policy.wait_secs);
        self.deadline_timer_id = Some(deadline_timer.id);
        commands.push(FocusCommand::ScheduleTimer(deadline_timer));

        if !active {
            self.observing_activation = true;
            commands.push(FocusCommand::ObserveAppDidBecomeActive);
        }

        commands
    }

    /// Handles a scheduled [`FocusTimerKind::Retry`] or [`FocusTimerKind::WaitDeadline`]
    /// timer firing.
    pub fn on_timer(&mut self, timer_id: u64, probe: FocusWindowProbe) -> Vec<FocusCommand> {
        if self.phase != FocusSessionPhase::Monitoring {
            return Vec::new();
        }

        if self.retry_timer_id == Some(timer_id) {
            self.retry_timer_id = None;
            return self.handle_retry_tick(probe);
        }

        if self.deadline_timer_id == Some(timer_id) {
            self.deadline_timer_id = None;
            return self.handle_wait_deadline(probe);
        }

        Vec::new()
    }

    fn handle_retry_tick(&mut self, probe: FocusWindowProbe) -> Vec<FocusCommand> {
        if !probe.window_alive || !probe.window_visible {
            self.retries_left = 0;
            self.maybe_complete();
            return Vec::new();
        }

        if (!self.policy.activates || probe.app_active) && probe.has_keyboard {
            self.retries_left = 0;
            self.maybe_complete();
            return Vec::new();
        }

        let mut commands = Vec::with_capacity(2);
        if self.policy.activates && !probe.app_active {
            commands.push(FocusCommand::ActivateApp);
        } else {
            commands.push(FocusCommand::FocusWindow(self.window_id));
        }

        if self.retries_left > 1 {
            self.retries_left -= 1;
            let next_retry = self.alloc_timer(FocusTimerKind::Retry, self.policy.retry_after_secs);
            self.retry_timer_id = Some(next_retry.id);
            commands.push(FocusCommand::ScheduleTimer(next_retry));
        } else {
            self.retries_left = 0;
        }

        self.maybe_complete();
        commands
    }

    fn handle_wait_deadline(&mut self, probe: FocusWindowProbe) -> Vec<FocusCommand> {
        let mut commands = Vec::with_capacity(2);
        if self.observing_activation {
            self.observing_activation = false;
            commands.push(FocusCommand::RemoveAppDidBecomeActiveObserver);
        }

        if probe.window_alive && probe.window_visible {
            let has_focus = if self.policy.activates {
                probe.app_active && probe.has_keyboard
            } else {
                probe.has_keyboard
            };
            if !has_focus && !self.missed_reported {
                self.missed_reported = true;
                commands.push(FocusCommand::ReportKeyboardMissed);
            }
        }

        self.maybe_complete();
        commands
    }

    /// Handles the OS "application did become active" notification.
    ///
    /// One-shot: removes the observer immediately so later activations do not
    /// steal focus back. Also respects `probe.app_key_window`: if the user
    /// already moved to another window (e.g. Settings), leaves it the keyboard.
    pub fn on_app_did_become_active(&mut self, probe: FocusWindowProbe) -> Vec<FocusCommand> {
        if self.phase != FocusSessionPhase::Monitoring || !self.observing_activation {
            return Vec::new();
        }

        self.observing_activation = false;
        let mut commands = Vec::with_capacity(2);
        commands.push(FocusCommand::RemoveAppDidBecomeActiveObserver);

        let owns_or_no_key =
            probe.app_key_window.is_none() || probe.app_key_window == Some(self.window_id);
        if probe.window_alive && owns_or_no_key {
            commands.push(FocusCommand::FocusWindow(self.window_id));
        }

        self.maybe_complete();
        commands
    }

    /// Cancels the session immediately (e.g. when the command box closes or a
    /// newer open request supersedes this one).
    pub fn cancel(&mut self) -> Vec<FocusCommand> {
        if self.phase == FocusSessionPhase::Completed {
            return Vec::new();
        }
        self.phase = FocusSessionPhase::Completed;
        self.retries_left = 0;
        self.retry_timer_id = None;
        self.deadline_timer_id = None;
        if self.observing_activation {
            self.observing_activation = false;
            vec![FocusCommand::RemoveAppDidBecomeActiveObserver]
        } else {
            Vec::new()
        }
    }
}

/// High-level side effects emitted by [`CommandBoxFocusTracker`], with internal
/// timer and activation-observer bookkeeping already managed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FocusEffect {
    /// Focus the target window and its Ask text field.
    FocusWindow(FocusWindowId),
    /// Ask the OS to activate the application cooperatively.
    ActivateApp,
    /// Report that keyboard focus still did not reach the Ask field after `wait_secs`.
    ReportKeyboardMissed,
}

/// Monotonic-clock driver wrapping [`CommandBoxFocusSession`] for frame-based
/// UI loops (`eframe` / `egui`) without requiring OS timer threads.
#[derive(Debug, Clone, Default)]
pub struct CommandBoxFocusTracker {
    session: Option<CommandBoxFocusSession>,
    retry_due: Option<(u64, f64)>,
    deadline_due: Option<(u64, f64)>,
}

impl CommandBoxFocusTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            session: None,
            retry_due: None,
            deadline_due: None,
        }
    }

    /// Starts a fresh deferred focus session for `window_id`, replacing any
    /// previous session cleanly.
    pub fn start(&mut self, window_id: FocusWindowId, policy: FocusPolicy) {
        self.session = Some(CommandBoxFocusSession::new(window_id, policy));
        self.retry_due = None;
        self.deadline_due = None;
    }

    /// Cancels the active focus session, if any.
    pub fn cancel(&mut self) {
        if let Some(session) = &mut self.session {
            let _ = session.cancel();
        }
        self.session = None;
        self.retry_due = None;
        self.deadline_due = None;
    }

    /// Returns `true` while a session is deferred or actively monitoring.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.phase() != FocusSessionPhase::Completed)
    }

    /// Current phase of the active session, if any.
    #[must_use]
    pub fn phase(&self) -> Option<FocusSessionPhase> {
        self.session.as_ref().map(CommandBoxFocusSession::phase)
    }

    /// Returns `true` when the active session is listening for an app activation event.
    #[must_use]
    pub fn is_observing_activation(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(CommandBoxFocusSession::is_observing_activation)
    }

    /// Delay in seconds until the tracker next needs [`Self::tick`] to run, or
    /// `None` when idle/completed.
    #[must_use]
    pub fn next_wake_delay_secs(&self, now_secs: f64) -> Option<f64> {
        let session = self.session.as_ref()?;
        match session.phase() {
            FocusSessionPhase::Deferred => Some(0.0),
            FocusSessionPhase::Completed => None,
            FocusSessionPhase::Monitoring => {
                let mut earliest: Option<f64> = None;
                for due in [self.retry_due, self.deadline_due].into_iter().flatten() {
                    let rem = (due.1 - now_secs).max(0.0);
                    earliest = Some(earliest.map_or(rem, |cur| cur.min(rem)));
                }
                earliest
            }
        }
    }

    /// Delivers an app-activation notification (`didBecomeActive`) to the active session.
    pub fn notify_app_became_active(&mut self, probe: FocusWindowProbe) -> Vec<FocusEffect> {
        let Some(session) = &mut self.session else {
            return Vec::new();
        };
        let commands = session.on_app_did_become_active(probe);
        let mut effects = Vec::new();
        self.absorb_commands(commands, 0.0, &mut effects);
        self.cleanup_if_completed();
        effects
    }

    /// Advances the focus tracker at monotonic timestamp `now_secs`.
    pub fn tick(&mut self, now_secs: f64, probe: FocusWindowProbe) -> Vec<FocusEffect> {
        let Some(session) = &mut self.session else {
            return Vec::new();
        };

        let mut effects = Vec::new();
        if session.phase() == FocusSessionPhase::Deferred {
            let commands = session.on_next_turn(probe);
            self.absorb_commands(commands, now_secs, &mut effects);
            self.cleanup_if_completed();
            return effects;
        }

        // Fire due retry (at most once per tick, matching `asyncAfter(.now() + retryAfter)`),
        // then fire the wait deadline if reached.
        let retry_ready = self.retry_due.filter(|&(_, due)| now_secs >= due);
        if let Some((timer_id, _)) = retry_ready {
            self.retry_due = None;
            if let Some(session) = &mut self.session {
                let commands = session.on_timer(timer_id, probe);
                self.absorb_commands(commands, now_secs, &mut effects);
            }
        }

        let deadline_ready = self.deadline_due.filter(|&(_, due)| now_secs >= due);
        if let Some((timer_id, _)) = deadline_ready {
            self.deadline_due = None;
            if let Some(session) = &mut self.session {
                let commands = session.on_timer(timer_id, probe);
                // Once the wait deadline has elapsed on a wall-clock loop, drop
                // any overdue retry so the tracker stops requesting repaints.
                let _ = session.cancel();
                self.absorb_commands(commands, now_secs, &mut effects);
            }
            self.retry_due = None;
        }

        self.cleanup_if_completed();
        effects
    }

    fn absorb_commands(
        &mut self,
        commands: Vec<FocusCommand>,
        now_secs: f64,
        effects: &mut Vec<FocusEffect>,
    ) {
        for command in commands {
            match command {
                FocusCommand::FocusWindow(id) => effects.push(FocusEffect::FocusWindow(id)),
                FocusCommand::ActivateApp => effects.push(FocusEffect::ActivateApp),
                FocusCommand::ReportKeyboardMissed => {
                    effects.push(FocusEffect::ReportKeyboardMissed)
                }
                FocusCommand::ScheduleTimer(timer) => {
                    let delay = if timer.delay_secs.is_finite() {
                        timer.delay_secs.max(0.0)
                    } else {
                        0.0
                    };
                    let due = now_secs + delay;
                    match timer.kind {
                        FocusTimerKind::Retry => self.retry_due = Some((timer.id, due)),
                        FocusTimerKind::WaitDeadline => self.deadline_due = Some((timer.id, due)),
                    }
                }
                FocusCommand::ObserveAppDidBecomeActive
                | FocusCommand::RemoveAppDidBecomeActiveObserver => {}
            }
        }
    }

    fn cleanup_if_completed(&mut self) {
        if self
            .session
            .as_ref()
            .is_some_and(|s| s.phase() == FocusSessionPhase::Completed)
        {
            self.retry_due = None;
            self.deadline_due = None;
        }
    }
}

/// Result of one [`EguiBoxFocus::update`] / [`EguiBoxFocus::update_at`] frame pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EguiBoxFocusOutput {
    /// True when this frame asked the host window & Ask `TextEdit` to take focus.
    pub focus_window: bool,
    /// True when this frame asked the host OS to activate the application.
    pub activate_app: bool,
    /// True when the `wait_secs` deadline elapsed while the visible box still
    /// lacked keyboard focus.
    pub keyboard_missed: bool,
    /// True when `window_is_key && ask_response.has_focus()` on this frame.
    pub has_keyboard: bool,
    /// True while a focus session is still deferred or monitoring.
    pub active_session: bool,
}

/// `egui`-friendly controller that connects [`CommandBoxFocusTracker`] to an
/// Ask [`egui::TextEdit`] response and schedules `egui::Context` repaints.
#[derive(Debug, Clone)]
pub struct EguiBoxFocus {
    window_id: FocusWindowId,
    tracker: CommandBoxFocusTracker,
    was_app_active: bool,
    missed_count: usize,
}

impl EguiBoxFocus {
    #[must_use]
    pub const fn new(window_id: FocusWindowId) -> Self {
        Self {
            window_id,
            tracker: CommandBoxFocusTracker::new(),
            was_app_active: false,
            missed_count: 0,
        }
    }

    /// Starts a focus session for an activating popover window (`activates = true`).
    pub fn begin_popover(&mut self) {
        self.tracker.start(self.window_id, FocusPolicy::popover());
    }

    /// Starts a focus session for a non-activating floating panel (`activates = false`).
    pub fn begin_panel(&mut self) {
        self.tracker
            .start(self.window_id, FocusPolicy::non_activating_panel());
    }

    /// Starts a focus session with a custom [`FocusPolicy`].
    pub fn begin_with_policy(&mut self, policy: FocusPolicy) {
        self.tracker.start(self.window_id, policy);
    }

    /// Cancels any active focus session.
    pub fn cancel(&mut self) {
        self.tracker.cancel();
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.tracker.is_active()
    }

    #[must_use]
    pub const fn missed_count(&self) -> usize {
        self.missed_count
    }

    /// Advances the focus state machine using `ctx.input(|i| i.time)` and applies
    /// focus requests directly to `ask_response`.
    pub fn update(
        &mut self,
        ctx: &egui::Context,
        ask_response: &egui::Response,
        visible: bool,
        window_is_key: bool,
        app_active: bool,
        app_key_window: Option<FocusWindowId>,
    ) -> EguiBoxFocusOutput {
        let now_secs = ctx.input(|i| i.time);
        self.update_at(
            ctx,
            now_secs,
            ask_response,
            visible,
            window_is_key,
            app_active,
            app_key_window,
        )
    }

    /// Deterministic variant of [`Self::update`] taking an explicit `now_secs` timestamp.
    #[allow(clippy::too_many_arguments)]
    pub fn update_at(
        &mut self,
        ctx: &egui::Context,
        now_secs: f64,
        ask_response: &egui::Response,
        visible: bool,
        window_is_key: bool,
        app_active: bool,
        app_key_window: Option<FocusWindowId>,
    ) -> EguiBoxFocusOutput {
        let has_kbd = window_is_key && ask_response.has_focus();
        let probe = FocusWindowProbe {
            window_alive: true,
            window_visible: visible,
            app_active,
            has_keyboard: has_kbd,
            app_key_window,
        };

        let mut output = EguiBoxFocusOutput {
            focus_window: false,
            activate_app: false,
            keyboard_missed: false,
            has_keyboard: has_kbd,
            active_session: false,
        };

        let mut apply_effects = |effects: Vec<FocusEffect>, missed_count: &mut usize| {
            for effect in effects {
                match effect {
                    FocusEffect::FocusWindow(_) => {
                        output.focus_window = true;
                        ask_response.request_focus();
                    }
                    FocusEffect::ActivateApp => {
                        output.activate_app = true;
                    }
                    FocusEffect::ReportKeyboardMissed => {
                        *missed_count = missed_count.saturating_add(1);
                        output.keyboard_missed = true;
                    }
                }
            }
        };

        if !self.was_app_active && app_active {
            let active_effects = self.tracker.notify_app_became_active(probe);
            apply_effects(active_effects, &mut self.missed_count);
        }
        self.was_app_active = app_active;
        let tick_effects = self.tracker.tick(now_secs, probe);
        apply_effects(tick_effects, &mut self.missed_count);

        if let Some(delay) = self.tracker.next_wake_delay_secs(now_secs) {
            if delay <= 0.0 {
                ctx.request_repaint();
            } else if delay.is_finite() {
                ctx.request_repaint_after(Duration::from_secs_f64(delay));
            }
        }

        output.active_session = self.tracker.is_active();
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_popover_tree() -> (FocusViewNode, FocusNodeId, FocusNodeId) {
        let other_field_id = FocusNodeId::new(10);
        let ask_field_id = FocusNodeId::new(20);
        let gear_id = FocusNodeId::new(30);
        let root = FocusViewNode::container(
            FocusNodeId::new(1),
            vec![
                FocusViewNode::button(gear_id),
                FocusViewNode::text_field(other_field_id, Some("Filter history")),
                FocusViewNode::container(
                    FocusNodeId::new(2),
                    vec![FocusViewNode::text_field(
                        ask_field_id,
                        Some(ASK_PLACEHOLDER),
                    )],
                ),
            ],
        );
        (root, ask_field_id, other_field_id)
    }

    fn scheduled_timers(commands: &[FocusCommand]) -> Vec<ScheduledFocusTimer> {
        commands
            .iter()
            .filter_map(|cmd| match *cmd {
                FocusCommand::ScheduleTimer(t) => Some(t),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn ask_field_prefers_matching_placeholder_and_attributed_placeholder() {
        let (root, ask_id, other_id) = sample_popover_tree();
        let found = ask_field(&root).expect("should find ask field");
        assert_eq!(found.id, ask_id);

        // Legacy Freefall placeholder via attributed_placeholder also matches.
        let attributed_id = FocusNodeId::new(42);
        let attr_tree = FocusViewNode::container(
            FocusNodeId::new(1),
            vec![
                FocusViewNode::text_field(other_id, Some("Search")),
                FocusViewNode::attributed_text_field(attributed_id, LEGACY_ASK_PLACEHOLDER),
            ],
        );
        assert_eq!(ask_field(&attr_tree).map(|n| n.id), Some(attributed_id));

        // Exact custom placeholder match falls back to first editable visible text field.
        assert_eq!(
            ask_field_matching(&root, "Nonexistent placeholder").map(|n| n.id),
            Some(other_id)
        );

        // Hidden and read-only text fields are ignored.
        let visible_fallback = FocusNodeId::new(99);
        let filtered_tree = FocusViewNode::container(
            FocusNodeId::new(1),
            vec![
                FocusViewNode::text_field(FocusNodeId::new(50), Some(ASK_PLACEHOLDER))
                    .with_hidden(true),
                FocusViewNode::text_field(FocusNodeId::new(51), Some(ASK_PLACEHOLDER))
                    .with_editable(false),
                FocusViewNode::button(FocusNodeId::new(52)),
                FocusViewNode::text_field(visible_fallback, Some("Notes")),
            ],
        );
        assert_eq!(
            ask_field(&filtered_tree).map(|n| n.id),
            Some(visible_fallback)
        );

        // Tree with no editable text fields returns None.
        let empty = FocusViewNode::container(
            FocusNodeId::new(1),
            vec![FocusViewNode::button(FocusNodeId::new(2))],
        );
        assert!(ask_field(&empty).is_none());
    }

    #[test]
    fn is_focused_recognizes_direct_responder_and_field_editor_delegate() {
        let (root, ask_id, other_id) = sample_popover_tree();
        let mut window = BoxFocusWindow::new(FocusWindowId::new(1), Some(root));

        assert!(!is_focused(ask_id, &window));

        window.set_first_responder_raw(Some(FirstResponder::Node(ask_id)));
        assert!(is_focused(ask_id, &window));
        assert!(!is_focused(other_id, &window));

        window.set_first_responder_raw(Some(FirstResponder::FieldEditor {
            editor_id: FocusNodeId::new(777),
            delegate: ask_id,
        }));
        assert!(is_focused(ask_id, &window));
        assert!(!is_focused(other_id, &window));

        window.set_first_responder_raw(Some(FirstResponder::FieldEditor {
            editor_id: FocusNodeId::new(777),
            delegate: other_id,
        }));
        assert!(!is_focused(ask_id, &window));
        assert!(is_focused(other_id, &window));
    }

    #[test]
    fn focus_lays_out_subtree_makes_key_only_when_visible_and_focuses_ask_field() {
        // Mirrors AskFieldFocusTests.theAskFieldIsFirstResponderOnceTheBoxOpens.
        let (root, ask_id, _) = sample_popover_tree();
        let mut window = BoxFocusWindow::new(FocusWindowId::new(1), None);
        window.set_deferred_content(root);
        window.set_use_field_editor(true, FocusNodeId::new(500));

        assert!(!is_focused(ask_id, &window));
        assert!(focus(&mut window));
        assert_eq!(window.layout_passes(), 1);
        assert_eq!(
            window.make_key_calls(),
            0,
            "off-screen window is not made key"
        );
        assert!(is_focused(ask_id, &window));
        assert_eq!(window.make_first_responder_calls(), 1);

        // Calling focus again while already focused does not redundantly re-assign responder.
        window.set_visible(true);
        assert!(focus(&mut window));
        assert_eq!(window.make_key_calls(), 1);
        assert_eq!(window.make_first_responder_calls(), 1);
        assert!(has_keyboard(&window));

        // Refusing first responder causes focus() to return false.
        window.make_first_responder(None);
        window.set_refuse_first_responder(true);
        assert!(!focus(&mut window));
        assert!(!has_keyboard(&window));
    }

    #[test]
    fn has_keyboard_requires_key_window_and_focused_ask_field() {
        let (root, ask_id, other_id) = sample_popover_tree();
        let mut window = BoxFocusWindow::new(FocusWindowId::new(1), Some(root));

        // Not key, not focused.
        assert!(!has_keyboard(&window));

        // Focused, but window is not key.
        window.make_first_responder(Some(ask_id));
        assert!(is_focused(ask_id, &window));
        assert!(!has_keyboard(&window));

        // Key window + ask field focused -> true.
        window.set_key_window(true);
        assert!(has_keyboard(&window));

        // Key window + different field focused -> false.
        window.make_first_responder(Some(other_id));
        assert!(!has_keyboard(&window));

        // Missing content view -> false.
        window.set_content_view(None);
        assert!(!has_keyboard(&window));
    }

    #[test]
    fn focus_when_ready_defers_and_refocuses_once_on_app_activation() {
        // Mirrors AskFieldFocusTests.theFocusIsSetAgainWhenTheAppBecomesActive.
        let (root, ask_id, _) = sample_popover_tree();
        let win_id = FocusWindowId::new(1);
        let mut window = BoxFocusWindow::new(win_id, Some(root));

        let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
        assert_eq!(session.phase(), FocusSessionPhase::Deferred);
        assert!(
            !is_focused(ask_id, &window),
            "deferred to the next main-queue turn"
        );

        let init_cmds = session.on_next_turn(FocusWindowProbe::from_window(&window, false, None));
        assert!(init_cmds.contains(&FocusCommand::FocusWindow(win_id)));
        assert!(init_cmds.contains(&FocusCommand::ObserveAppDidBecomeActive));
        assert!(session.is_observing_activation());
        assert!(focus(&mut window));
        assert!(is_focused(ask_id, &window));

        // Something took focus away before activation finished.
        window.make_first_responder(None);
        assert!(!is_focused(ask_id, &window));

        // First didBecomeActive removes observer and re-focuses the ask field.
        let act_cmds = session.on_app_did_become_active(FocusWindowProbe {
            window_alive: true,
            window_visible: false,
            app_active: true,
            has_keyboard: false,
            app_key_window: None,
        });
        assert_eq!(
            act_cmds,
            vec![
                FocusCommand::RemoveAppDidBecomeActiveObserver,
                FocusCommand::FocusWindow(win_id),
            ]
        );
        assert!(!session.is_observing_activation());
        assert!(focus(&mut window));
        assert!(is_focused(ask_id, &window));

        // Only once: a later activation does not take focus back.
        window.make_first_responder(None);
        let second_cmds = session.on_app_did_become_active(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: true,
            has_keyboard: false,
            app_key_window: Some(win_id),
        });
        assert!(second_cmds.is_empty());
        assert!(!is_focused(ask_id, &window));
    }

    #[test]
    fn activation_observer_leaves_another_key_window_the_keyboard() {
        let win_id = FocusWindowId::new(1);
        let settings_win_id = FocusWindowId::new(2);
        let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());

        let _ = session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        });

        // User switched to Settings before activation arrived.
        let cmds = session.on_app_did_become_active(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: true,
            has_keyboard: false,
            app_key_window: Some(settings_win_id),
        });
        assert_eq!(cmds, vec![FocusCommand::RemoveAppDidBecomeActiveObserver]);
    }

    #[test]
    fn active_app_has_no_observer_or_retry_but_still_reports_miss_if_stolen() {
        // Mirrors anActiveAppIsFocusedWithNoWait and
        // theMissIsShownEvenWhenTheAppWasActiveAtFirst.
        let win_id = FocusWindowId::new(1);
        let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());

        let cmds = session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: true,
            has_keyboard: false,
            app_key_window: Some(win_id),
        });
        assert!(cmds.contains(&FocusCommand::FocusWindow(win_id)));
        assert!(!cmds.contains(&FocusCommand::ObserveAppDidBecomeActive));
        assert!(!session.is_observing_activation());

        // Only the wait deadline (2.0s) is scheduled; no activation retry timer.
        let timers = scheduled_timers(&cmds);
        assert_eq!(timers.len(), 1);
        assert_eq!(timers[0].kind, FocusTimerKind::WaitDeadline);
        assert_eq!(timers[0].delay_secs, 2.0);

        // Activation notification does nothing because no observer was attached.
        assert!(
            session
                .on_app_did_become_active(FocusWindowProbe {
                    window_alive: true,
                    window_visible: true,
                    app_active: true,
                    has_keyboard: false,
                    app_key_window: Some(win_id),
                })
                .is_empty()
        );

        // Another app (e.g. VS Code) stole the front back before wait elapsed.
        let deadline_cmds = session.on_timer(
            timers[0].id,
            FocusWindowProbe {
                window_alive: true,
                window_visible: true,
                app_active: false,
                has_keyboard: false,
                app_key_window: None,
            },
        );
        assert_eq!(deadline_cmds, vec![FocusCommand::ReportKeyboardMissed]);
        assert_eq!(session.phase(), FocusSessionPhase::Completed);
    }

    #[test]
    fn without_activation_retries_and_reports_miss_only_when_visible() {
        // Mirrors AskFieldFocusTests.withoutActivationItIsAskedAgainAndTheMissIsShown.
        let win_id = FocusWindowId::new(1);
        let policy = FocusPolicy::popover()
            .with_wait_secs(2.0)
            .with_retry_after_secs(0.3);

        // Invisible window: timers are scheduled at [0.3, 2.0], but firing them
        // performs 0 activations and reports 0 misses.
        let mut hidden_session = CommandBoxFocusSession::new(win_id, policy);
        let cmds = hidden_session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: false,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        });
        let timers = scheduled_timers(&cmds);
        let delays: Vec<f64> = timers.iter().map(|t| t.delay_secs).collect();
        assert_eq!(delays, vec![0.3, 2.0]);

        let hidden_probe = FocusWindowProbe {
            window_alive: true,
            window_visible: false,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        };
        let mut activations = 0usize;
        let mut missed = 0usize;
        for timer in timers {
            for cmd in hidden_session.on_timer(timer.id, hidden_probe) {
                match cmd {
                    FocusCommand::ActivateApp => activations += 1,
                    FocusCommand::ReportKeyboardMissed => missed += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(activations, 0, "a box no longer on screen is not retried");
        assert_eq!(missed, 0, "invisible window does not report a miss");

        // Visible window: firing the deadline reports the miss once.
        let mut visible_session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
        let vis_cmds = visible_session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        });
        let vis_timers = scheduled_timers(&vis_cmds);
        let vis_probe = FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        };
        let mut shown = 0usize;
        for timer in vis_timers {
            for cmd in visible_session.on_timer(timer.id, vis_probe) {
                if cmd == FocusCommand::ReportKeyboardMissed {
                    shown += 1;
                }
            }
        }
        assert_eq!(shown, 1);
    }

    #[test]
    fn activation_is_retried_until_keyboard_acquired_and_capped_at_budget() {
        // Mirrors AskFieldFocusTests.activationIsRetriedUntilTheBoxHasTheKeyboard.
        let win_id = FocusWindowId::new(1);
        for granted_after in [3usize, usize::MAX] {
            let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
            let mut active = false;
            let mut activations = 0usize;

            let init_cmds = session.on_next_turn(FocusWindowProbe {
                window_alive: true,
                window_visible: true,
                app_active: active,
                has_keyboard: active,
                app_key_window: None,
            });
            let mut pending_retry = scheduled_timers(&init_cmds)
                .into_iter()
                .find(|t| t.kind == FocusTimerKind::Retry);

            let mut guard = 0usize;
            while let Some(timer) = pending_retry.take() {
                guard += 1;
                assert!(guard <= 100, "retry loop must terminate");
                let cmds = session.on_timer(
                    timer.id,
                    FocusWindowProbe {
                        window_alive: true,
                        window_visible: true,
                        app_active: active,
                        has_keyboard: active,
                        app_key_window: active.then_some(win_id),
                    },
                );
                for cmd in cmds {
                    match cmd {
                        FocusCommand::ActivateApp => {
                            activations += 1;
                            if activations >= granted_after {
                                active = true;
                            }
                        }
                        FocusCommand::ScheduleTimer(t) if t.kind == FocusTimerKind::Retry => {
                            pending_retry = Some(t);
                        }
                        _ => {}
                    }
                }
            }

            assert_eq!(
                activations,
                granted_after.min(19),
                "granted_after={granted_after}"
            );
        }
    }

    #[test]
    fn no_miss_when_box_has_keyboard_after_activation() {
        // Mirrors AskFieldFocusTests.noMissWhenTheBoxHasTheKeyboard.
        let win_id = FocusWindowId::new(1);
        let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
        let mut active = false;
        let mut missed = 0usize;

        let init_cmds = session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: active,
            has_keyboard: true,
            app_key_window: Some(win_id),
        });
        let timers = scheduled_timers(&init_cmds);
        for timer in timers {
            let cmds = session.on_timer(
                timer.id,
                FocusWindowProbe {
                    window_alive: true,
                    window_visible: true,
                    app_active: active,
                    has_keyboard: true,
                    app_key_window: Some(win_id),
                },
            );
            for cmd in cmds {
                match cmd {
                    FocusCommand::ActivateApp => active = true,
                    FocusCommand::ReportKeyboardMissed => missed += 1,
                    _ => {}
                }
            }
        }
        assert!(active);
        assert_eq!(missed, 0);
    }

    #[test]
    fn non_activating_panel_never_asks_for_activation_and_refocuses_on_retry() {
        // Mirrors AskFieldFocusTests.theNonActivatingBoxNeverAsksForActivation.
        let win_id = FocusWindowId::new(7);
        let policy = FocusPolicy::non_activating_panel()
            .with_wait_secs(2.0)
            .with_retry_after_secs(0.3);

        for keyed in [false, true] {
            let mut session = CommandBoxFocusSession::new(win_id, policy);
            let probe = FocusWindowProbe {
                window_alive: true,
                window_visible: true,
                app_active: false,
                has_keyboard: keyed,
                app_key_window: keyed.then_some(win_id),
            };
            let init_cmds = session.on_next_turn(probe);
            let timers = scheduled_timers(&init_cmds);
            let delays: Vec<f64> = timers.iter().map(|t| t.delay_secs).collect();
            assert_eq!(delays, vec![0.3, 2.0], "keyed={keyed}");
            assert!(!session.is_observing_activation());

            let mut activations = 0usize;
            let mut refocuses = 0usize;
            let mut missed = 0usize;
            for timer in timers {
                for cmd in session.on_timer(timer.id, probe) {
                    match cmd {
                        FocusCommand::ActivateApp => activations += 1,
                        FocusCommand::FocusWindow(id) if id == win_id => refocuses += 1,
                        FocusCommand::ReportKeyboardMissed => missed += 1,
                        _ => {}
                    }
                }
            }
            // App activation notifications are completely ignored for non-activating panels.
            assert!(session.on_app_did_become_active(probe).is_empty());

            assert_eq!(activations, 0, "keyed={keyed}");
            assert_eq!(refocuses, usize::from(!keyed), "keyed={keyed}");
            assert_eq!(missed, usize::from(!keyed), "keyed={keyed}");
        }
    }

    #[test]
    fn deadline_and_cancel_remove_observer_and_handle_dropped_window() {
        let win_id = FocusWindowId::new(3);

        // Dropped window on initial turn completes immediately with no commands.
        let mut dead_session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
        assert!(
            dead_session
                .on_next_turn(FocusWindowProbe::dropped())
                .is_empty()
        );
        assert_eq!(dead_session.phase(), FocusSessionPhase::Completed);

        // Cancel removes active activation observer and ignores subsequent events.
        let mut session = CommandBoxFocusSession::new(win_id, FocusPolicy::popover());
        let init_cmds = session.on_next_turn(FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        });
        let timers = scheduled_timers(&init_cmds);
        assert_eq!(
            session.cancel(),
            vec![FocusCommand::RemoveAppDidBecomeActiveObserver]
        );
        assert_eq!(session.phase(), FocusSessionPhase::Completed);
        assert!(session.cancel().is_empty());
        for timer in timers {
            assert!(
                session
                    .on_timer(
                        timer.id,
                        FocusWindowProbe {
                            window_alive: true,
                            window_visible: true,
                            app_active: false,
                            has_keyboard: false,
                            app_key_window: None,
                        }
                    )
                    .is_empty()
            );
        }
    }

    #[test]
    fn retry_budget_matches_freefall_formula_and_handles_edge_cases() {
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(2.0)
                .with_retry_after_secs(0.1)
                .retry_budget(),
            19
        );
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(2.0)
                .with_retry_after_secs(0.3)
                .retry_budget(),
            5
        );
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(2.0)
                .with_retry_after_secs(0.0)
                .retry_budget(),
            199
        );
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(0.05)
                .with_retry_after_secs(0.1)
                .retry_budget(),
            1
        );
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(-1.0)
                .with_retry_after_secs(0.1)
                .retry_budget(),
            1
        );
        assert_eq!(
            FocusPolicy::popover()
                .with_wait_secs(f64::NAN)
                .with_retry_after_secs(f64::NAN)
                .retry_budget(),
            1
        );
    }

    #[test]
    fn clock_tracker_drives_retries_activation_and_deadline_over_time() {
        let win_id = FocusWindowId::new(11);
        let mut tracker = CommandBoxFocusTracker::new();
        assert!(!tracker.is_active());
        assert_eq!(tracker.next_wake_delay_secs(0.0), None);

        tracker.start(
            win_id,
            FocusPolicy::popover()
                .with_wait_secs(1.0)
                .with_retry_after_secs(0.25),
        );
        assert!(tracker.is_active());
        assert_eq!(tracker.next_wake_delay_secs(10.0), Some(0.0));

        let unactive_probe = FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: false,
            app_key_window: None,
        };

        // Deferred turn at t = 10.0 focuses window and arms retry at 10.25 and deadline at 11.0.
        let eff0 = tracker.tick(10.0, unactive_probe);
        assert_eq!(eff0, vec![FocusEffect::FocusWindow(win_id)]);
        assert!(tracker.is_observing_activation());
        assert_eq!(tracker.next_wake_delay_secs(10.0), Some(0.25));

        // Before retry due (t = 10.1): no effects.
        assert!(tracker.tick(10.1, unactive_probe).is_empty());

        // Retry 1 at t = 10.25 asks to activate.
        assert_eq!(
            tracker.tick(10.25, unactive_probe),
            vec![FocusEffect::ActivateApp]
        );

        // App becomes active at t = 10.3: focuses window once.
        let active_probe = FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: true,
            has_keyboard: true,
            app_key_window: Some(win_id),
        };
        assert_eq!(
            tracker.notify_app_became_active(active_probe),
            vec![FocusEffect::FocusWindow(win_id)]
        );
        assert!(!tracker.is_observing_activation());

        // Next retry at t = 10.5 sees app_active && has_keyboard -> stops retrying.
        assert!(tracker.tick(10.5, active_probe).is_empty());
        // Deadline at t = 11.0 sees app_active && has_keyboard -> no miss, completes.
        assert!(tracker.tick(11.0, active_probe).is_empty());
        assert!(!tracker.is_active());
        assert_eq!(tracker.next_wake_delay_secs(11.0), None);

        // Large clock jump past deadline reports miss and terminates cleanly.
        tracker.start(
            win_id,
            FocusPolicy::non_activating_panel().with_wait_secs(1.0),
        );
        let _ = tracker.tick(20.0, unactive_probe);
        let jump_effects = tracker.tick(25.0, unactive_probe);
        assert!(jump_effects.contains(&FocusEffect::ReportKeyboardMissed));
        assert!(!tracker.is_active());
        assert_eq!(tracker.next_wake_delay_secs(25.0), None);
    }

    #[test]
    fn egui_box_focus_requests_text_edit_focus_and_tracks_miss() {
        let ctx = egui::Context::default();
        let win_id = FocusWindowId::new(42);
        let mut focus_ctl = EguiBoxFocus::new(win_id);
        let mut draft = String::new();

        focus_ctl.begin_panel();
        assert!(focus_ctl.is_active());

        let run_step = |now_secs: f64,
                        visible: bool,
                        window_is_key: bool,
                        app_active: bool,
                        ctl: &mut EguiBoxFocus,
                        text: &mut String|
         -> EguiBoxFocusOutput {
            let mut result = EguiBoxFocusOutput::default();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::Vec2::new(400.0, 120.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let resp =
                            ui.add(egui::TextEdit::singleline(text).hint_text(ASK_PLACEHOLDER));
                        result = ctl.update_at(
                            ui.ctx(),
                            now_secs,
                            &resp,
                            visible,
                            window_is_key,
                            app_active,
                            window_is_key.then_some(win_id),
                        );
                    });
                },
            );
            out.textures_delta.clear();
            result
        };

        // Frame 1 (t = 0.0): deferred turn fires FocusWindow and requests egui focus.
        let out1 = run_step(0.0, true, false, false, &mut focus_ctl, &mut draft);
        assert!(out1.focus_window);
        assert!(!out1.activate_app);
        assert!(!out1.keyboard_missed);

        // Frame 2 (t = 2.5): window never became key -> reports keyboard missed.
        let out2 = run_step(2.5, true, false, false, &mut focus_ctl, &mut draft);
        assert!(out2.keyboard_missed);
        assert_eq!(focus_ctl.missed_count(), 1);
        assert!(!out2.active_session);
    }

    #[test]
    fn serde_roundtrip_for_policy_probe_and_view_tree() {
        let policy = FocusPolicy::non_activating_panel()
            .with_wait_secs(1.5)
            .with_retry_after_secs(0.2);
        let policy_json = serde_json::to_string(&policy).expect("serialize policy");
        let restored_policy: FocusPolicy =
            serde_json::from_str(&policy_json).expect("deserialize policy");
        assert_eq!(restored_policy, policy);

        let (tree, _, _) = sample_popover_tree();
        let tree_json = serde_json::to_string(&tree).expect("serialize view tree");
        let restored_tree: FocusViewNode =
            serde_json::from_str(&tree_json).expect("deserialize view tree");
        assert_eq!(restored_tree, tree);

        let probe = FocusWindowProbe {
            window_alive: true,
            window_visible: true,
            app_active: false,
            has_keyboard: true,
            app_key_window: Some(FocusWindowId::new(9)),
        };
        let probe_json = serde_json::to_string(&probe).expect("serialize probe");
        let restored_probe: FocusWindowProbe =
            serde_json::from_str(&probe_json).expect("deserialize probe");
        assert_eq!(restored_probe, probe);
    }
}
