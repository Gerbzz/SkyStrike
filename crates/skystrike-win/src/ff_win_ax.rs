//! Target-bound Windows UI Automation (`WinAx`) and point-based accessibility
//! helpers (`element_chain`, `press`, `is_trusted`).
//!
//! Clean-room Rust 2024 port of:
//! - `freefall/clients/windows/src/win/ax.rs`: cached UIA subtree reading on
//!   the bound target's top-level windows (excluding File Explorer desktop and
//!   taskbar windows, and reading Store apps from their `CoreWindow` rather
//!   than `ApplicationFrameHost`), fail-closed password redaction, and
//!   pointer-free pattern execution (`Invoke`, `Toggle`, `SelectionItem`,
//!   `ExpandCollapse`, `Value.SetValue`, `SetFocus`, and `LegacyIAccessible`
//!   `DoDefaultAction`).
//! - `freefall/src/freefall/act/ax.py`: fail-soft element-at-point ancestor
//!   chain inspection (`PointAxElement`, `element_chain`), live-mode element
//!   press (`press`, `press_at`), and accessibility availability check
//!   (`is_trusted`).

use serde::{Deserialize, Serialize};

use crate::ff_win_uia::frame_rect;
pub use crate::ff_win_uia::{
    AxAction, AxElement, AxNode, Patterns, TargetBinding, UiaAct, UiaElement,
};
use crate::ff_win_winlist;

/// Default ancestor walk depth for [`element_chain`], matching Freefall's
/// `ax.py` (`depth: int = 4`).
pub const DEFAULT_CHAIN_DEPTH: usize = 4;

/// Maximum character length of the name segment in [`PointAxElement::label`].
pub const MAX_LABEL_CHARS: usize = 60;

/// Target-bound accessibility backend interface (read tree + pointer-free act).
pub trait Accessibility {
    /// Reads the accessibility tree of `target`'s on-screen top-level windows,
    /// mapping screen bounding boxes from `region` into `frame` pixels.
    fn tree(
        &mut self,
        target: TargetBinding,
        region: [f64; 4],
        frame: [u32; 2],
    ) -> Result<Vec<AxNode>, String>;

    /// Performs `action` on `element` without moving the pointer.
    /// Returns `observed.via` (`"ax-press"`, `"ax-focus"`, or `"ax-value"`).
    fn act(
        &mut self,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
    ) -> Result<&'static str, String>;
}

/// Converts a `wgc`/`ff_win_uia` [`TargetBinding`] into the structurally
/// identical [`ff_win_winlist::TargetBinding`].
#[inline]
fn to_winlist_binding(target: TargetBinding) -> ff_win_winlist::TargetBinding {
    ff_win_winlist::TargetBinding {
        pid: target.pid,
        start_time: target.start_time,
    }
}

/// Recursively maps a [`UiaElement`] subtree's screen-space `rect`s into
/// `frame` pixels relative to `region`.
pub fn map_rects(e: &mut UiaElement, region: [f64; 4], frame: [u32; 2]) {
    let r = e.rect;
    e.rect = frame_rect(
        [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64],
        region,
        frame,
    );
    for c in &mut e.children {
        map_rects(c, region, frame);
    }
}

/// Selects the target's top-level window handles to read via UIA, in topmost-first
/// order:
/// 1. Takes `target`'s on-screen windows via [`ff_win_winlist::paint_order`] and
///    reverses to topmost-first.
/// 2. Drops File Explorer desktop/taskbar windows when a folder window exists
///    via [`ff_win_winlist::ax_windows`].
/// 3. Resolves Store app `CoreWindow` roots via `owner_of`, skipping any window
///    whose owner PID changed away from `target.pid`.
pub fn resolve_target_ax_windows(
    windows: &[(isize, ff_win_winlist::WindowInfo)],
    target: TargetBinding,
    class_of: &dyn Fn(isize) -> String,
    owner_of: &dyn Fn(isize) -> (u32, isize),
) -> Vec<isize> {
    let classes: Vec<(isize, String)> =
        ff_win_winlist::paint_order(windows, to_winlist_binding(target))
            .into_iter()
            .rev()
            .map(|(hwnd, _)| (hwnd, class_of(hwnd)))
            .collect();
    let named: Vec<(isize, &str)> = classes.iter().map(|(h, c)| (*h, c.as_str())).collect();
    ff_win_winlist::ax_windows(&named)
        .into_iter()
        .filter_map(|hwnd| {
            let (pid, root) = owner_of(hwnd);
            (pid == target.pid).then_some(root)
        })
        .collect()
}

/// Picks the first non-zero focus candidate `[hwndFocus, hwndCaret, hwndActive]`
/// (falling back to `top`) and verifies that it belongs to the bound target.
pub fn resolve_focus_window_from_candidates(
    candidates: [isize; 3],
    top: isize,
    owned_by_target: &dyn Fn(isize) -> bool,
) -> Result<isize, &'static str> {
    let h = ff_win_winlist::first_window(&candidates, top);
    if h == 0 || !owned_by_target(h) {
        return Err("off_target_window");
    }
    Ok(h)
}

/// Resolves the target's active focus window (`GUITHREADINFO` focus/caret/active
/// or topmost shared window) so Background mode still tracks focused password
/// fields even while another application is in the foreground.
pub fn focus_window(target: TargetBinding) -> Result<isize, String> {
    #[cfg(windows)]
    {
        win_impl::focus_window_win(target)
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Err("off_target_window".into())
    }
}

/// Formats a string like Python's `repr()` (single-quoted unless it contains
/// single quotes without double quotes).
fn py_repr_str(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Lightweight accessibility snapshot of an element under a global screen point
/// (and its ancestors), ported from `freefall/src/freefall/act/ax.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PointAxElement {
    pub role: String,
    pub title: String,
    pub description: String,
    pub value: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// Fail-closed password flag: when `true`, `title`, `description`, and
    /// `value` are never exposed.
    #[serde(default)]
    pub is_password: bool,
    /// Optional UIA runtime ID on Windows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_id: Vec<i32>,
}

impl PointAxElement {
    /// Human-readable one-line label matching `ax.py`'s `AXElement.label()`:
    /// `<role> '<name>'`, with `"AX"` prefix stripped, newlines flattened, and
    /// name capped at [`MAX_LABEL_CHARS`] characters. Password fields never
    /// reveal their title, description, or value.
    pub fn label(&self) -> String {
        if self.is_password {
            return "password ''".to_string();
        }
        let raw_name = if !self.title.is_empty() {
            self.title.as_str()
        } else if !self.description.is_empty() {
            self.description.as_str()
        } else {
            self.value.as_str()
        };
        let flattened = raw_name.replace('\n', " ");
        let clipped: String = flattened.chars().take(MAX_LABEL_CHARS).collect();
        let role = self.role.strip_prefix("AX").unwrap_or(self.role.as_str());
        let role = if role.is_empty() { "element" } else { role };
        format!("{role} {}", py_repr_str(&clipped))
            .trim()
            .to_string()
    }

    /// Center point `(cx, cy)` in global screen coordinates.
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }
}

/// Returns `true` when an ancestor's role represents the application or desktop
/// boundary where [`build_element_chain`] stops climbing.
pub fn is_chain_stop_role(role: &str) -> bool {
    matches!(role, "AXApplication" | "application" | "desktop")
}

/// Abstract point-hit and parent-walker used by [`build_element_chain`] so the
/// chain traversal and boundary rules are unit-testable without live COM UIA.
pub trait PointWalker {
    type Node;

    fn element_at(&self, gx: f64, gy: f64) -> Option<Self::Node>;
    fn parent(&self, node: &Self::Node) -> Option<Self::Node>;
    fn describe(&self, node: &Self::Node) -> PointAxElement;

    fn is_root_stop(&self, _node: &Self::Node, described: &PointAxElement) -> bool {
        is_chain_stop_role(&described.role)
    }
}

/// Walks the element at `(gx, gy)` plus up to `depth` ancestors, stopping before
/// the application/desktop root (`is_root_stop`).
pub fn build_element_chain<W: PointWalker>(
    walker: &W,
    gx: f64,
    gy: f64,
    depth: usize,
) -> Vec<PointAxElement> {
    let Some(mut cur) = walker.element_at(gx, gy) else {
        return Vec::new();
    };
    let mut chain = vec![walker.describe(&cur)];
    for _ in 0..depth {
        let Some(parent) = walker.parent(&cur) else {
            break;
        };
        let desc = walker.describe(&parent);
        if walker.is_root_stop(&parent, &desc) {
            break;
        }
        chain.push(desc);
        cur = parent;
    }
    chain
}

/// Chooses the single UIA press action for a point-resolved element in live
/// mode. Password fields are always refused (`None`).
pub fn select_point_press_action(patterns: Patterns, is_password: bool) -> Option<UiaAct> {
    if is_password {
        return None;
    }
    if patterns.invoke {
        Some(UiaAct::Invoke)
    } else if patterns.toggle {
        Some(UiaAct::Toggle)
    } else if patterns.selection_item {
        Some(UiaAct::Select)
    } else if patterns.expand_collapse {
        Some(UiaAct::Expand)
    } else if patterns.default_action {
        Some(UiaAct::DefaultAction)
    } else {
        None
    }
}

/// A [`PointAxElement`] optionally retaining its live Windows UIA element handle
/// so [`press`] can invoke it without touching the mouse pointer.
#[derive(Debug, Clone)]
pub struct LivePointElement {
    pub element: PointAxElement,
    #[cfg(windows)]
    raw: Option<windows::Win32::UI::Accessibility::IUIAutomationElement>,
}

impl LivePointElement {
    /// Creates a detached (data-only) [`LivePointElement`].
    pub fn detached(element: PointAxElement) -> Self {
        Self {
            element,
            #[cfg(windows)]
            raw: None,
        }
    }

    /// Convenience wrapper around [`PointAxElement::label`].
    pub fn label(&self) -> String {
        self.element.label()
    }

    /// Invokes a press action on the underlying UIA element (live mode only).
    /// Fails soft to `false` if detached, password-protected, unsupported, or
    /// on non-Windows platforms.
    pub fn press(&self) -> bool {
        press(self)
    }
}

/// Returns the accessibility element at global point `(gx, gy)` plus up to
/// `depth` ancestors. Fails soft (returns an empty `Vec`) when UIA is
/// unavailable or on non-Windows hosts.
pub fn element_chain(gx: f64, gy: f64, depth: usize) -> Vec<PointAxElement> {
    element_chain_live(gx, gy, depth)
        .into_iter()
        .map(|live| live.element)
        .collect()
}

/// Live-handle variant of [`element_chain`] whose items can be passed to
/// [`press`]. Fails soft (returns an empty `Vec`) on error or non-Windows hosts.
pub fn element_chain_live(gx: f64, gy: f64, depth: usize) -> Vec<LivePointElement> {
    #[cfg(windows)]
    {
        win_impl::element_chain_live_win(gx, gy, depth)
    }
    #[cfg(not(windows))]
    {
        let _ = (gx, gy, depth);
        Vec::new()
    }
}

/// Performs a UIA press action on `element` (live mode only) without moving the
/// cursor. Returns `true` on success and `false` on any error or on non-Windows
/// hosts. Never presses password fields.
pub fn press(element: &LivePointElement) -> bool {
    #[cfg(windows)]
    {
        if element.element.is_password {
            return false;
        }
        let Some(raw) = &element.raw else {
            return false;
        };
        win_impl::press_uia_element(raw)
    }
    #[cfg(not(windows))]
    {
        let _ = element;
        false
    }
}

/// Resolves the UIA element at global screen coordinates `(gx, gy)` and presses
/// it via UIA patterns (live mode only). Fails soft to `false`.
pub fn press_at(gx: f64, gy: f64) -> bool {
    element_chain_live(gx, gy, 0).first().is_some_and(press)
}

/// Returns `true` when the platform accessibility API is available to this
/// process (on Windows, verifies `CUIAutomation` can be instantiated). Fails
/// soft to `false`.
pub fn is_trusted() -> bool {
    #[cfg(windows)]
    {
        win_impl::is_trusted_win()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Target-bound Windows UI Automation reader and pattern-based actor.
///
/// Mirrors `freefall/clients/windows/src/win/ax.rs::WinAx`: builds a single
/// `TreeScope_Subtree` + `ControlViewCondition` cache request, walks only the
/// bound target's top-level windows (resolving Store app `CoreWindow`s and
/// filtering File Explorer shell windows), never reads password values, and
/// executes [`AxAction`] without touching the pointer.
pub struct WinAx {
    /// Background mode: focus-stealing UIA actions are refused.
    background: bool,
    last: Vec<UiaElement>,
    #[cfg(windows)]
    com: win_impl::WinAxCom,
}

impl WinAx {
    /// Creates a new [`WinAx`] instance bound to COM `IUIAutomation`.
    /// Assumes COM is initialized (MTA) on the calling thread, or initializes
    /// MTA best-effort if needed.
    pub fn new(background: bool) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self {
                background,
                last: Vec::new(),
                com: win_impl::WinAxCom::new()?,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = background;
            Err("uia: Windows UI Automation requires Windows".into())
        }
    }

    /// Returns whether this instance enforces Background-mode focus rules.
    pub fn is_background(&self) -> bool {
        self.background
    }

    /// Returns the cached [`UiaElement`] roots from the most recent `tree` call.
    pub fn last_elements(&self) -> &[UiaElement] {
        &self.last
    }

    /// Clears cached elements and live COM element references.
    pub fn clear(&mut self) {
        self.last.clear();
        #[cfg(windows)]
        self.com.clear();
    }
}

impl Accessibility for WinAx {
    fn tree(
        &mut self,
        target: TargetBinding,
        region: [f64; 4],
        frame: [u32; 2],
    ) -> Result<Vec<AxNode>, String> {
        self.clear();
        #[cfg(windows)]
        {
            win_impl::win_ax_tree(&mut self.com, &mut self.last, target, region, frame)
        }
        #[cfg(not(windows))]
        {
            let _ = (target, region, frame);
            Err("uia: Windows UI Automation requires Windows".into())
        }
    }

    fn act(
        &mut self,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
    ) -> Result<&'static str, String> {
        #[cfg(windows)]
        {
            win_impl::win_ax_act(
                &self.com,
                &self.last,
                self.background,
                target,
                element,
                action,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (target, element, action);
            Err("uia: Windows UI Automation requires Windows".into())
        }
    }
}

#[cfg(windows)]
mod win_impl {
    use std::ffi::c_void;

    use windows::Win32::Foundation::{HWND, POINT};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationElement,
        IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
        IUIAutomationLegacyIAccessiblePattern, IUIAutomationSelectionItemPattern,
        IUIAutomationTogglePattern, IUIAutomationValuePattern, TreeScope_Subtree,
        UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId, UIA_ClassNamePropertyId,
        UIA_ControlTypePropertyId, UIA_ExpandCollapsePatternId, UIA_HasKeyboardFocusPropertyId,
        UIA_HelpTextPropertyId, UIA_InvokePatternId, UIA_IsDialogPropertyId,
        UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId, UIA_IsPasswordPropertyId,
        UIA_LegacyIAccessiblePatternId, UIA_NamePropertyId, UIA_NativeWindowHandlePropertyId,
        UIA_PROPERTY_ID, UIA_ProcessIdPropertyId, UIA_SelectionItemPatternId, UIA_TogglePatternId,
        UIA_ValuePatternId, UIA_WindowIsModalPropertyId,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GUITHREADINFO, GetDesktopWindow, GetGUIThreadInfo, GetWindowThreadProcessId,
    };
    use windows::core::BSTR;

    use super::{
        AxAction, AxElement, AxNode, LivePointElement, Patterns, PointAxElement, TargetBinding,
        UiaAct, UiaElement, is_chain_stop_role, map_rects, resolve_focus_window_from_candidates,
        resolve_target_ax_windows, select_point_press_action, to_winlist_binding,
    };
    use crate::ff_win_uia::{self, Budget, Cached, property};
    use crate::ff_win_winlist::{
        self, class_name_win, memo_start_time_win, owner_of_win, start_time_win, windows_win,
    };

    // Compile-time check that ff_win_uia's pure property IDs match the Windows SDK.
    const _: () = {
        assert!(UIA_BoundingRectanglePropertyId.0 == property::BOUNDING_RECTANGLE);
        assert!(UIA_ProcessIdPropertyId.0 == property::PROCESS_ID);
        assert!(UIA_ControlTypePropertyId.0 == property::CONTROL_TYPE);
        assert!(UIA_NamePropertyId.0 == property::NAME);
        assert!(UIA_IsEnabledPropertyId.0 == property::IS_ENABLED);
        assert!(UIA_AutomationIdPropertyId.0 == property::AUTOMATION_ID);
        assert!(UIA_HelpTextPropertyId.0 == property::HELP_TEXT);
        assert!(UIA_IsPasswordPropertyId.0 == property::IS_PASSWORD);
        assert!(UIA_ClassNamePropertyId.0 == property::CLASS_NAME);
        assert!(UIA_WindowIsModalPropertyId.0 == property::WINDOW_IS_MODAL);
        assert!(UIA_IsDialogPropertyId.0 == property::IS_DIALOG);
        assert!(UIA_HasKeyboardFocusPropertyId.0 == property::HAS_KEYBOARD_FOCUS);
        assert!(UIA_NativeWindowHandlePropertyId.0 == property::NATIVE_WINDOW_HANDLE);
        assert!(UIA_IsOffscreenPropertyId.0 == property::IS_OFFSCREEN);
    };

    fn err(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("uia: {what}: {e}")
    }

    #[inline]
    fn hwnd_from_raw(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    fn ensure_com_mta() {
        // SAFETY: Best-effort MTA init on the calling thread; RPC_E_CHANGED_MODE
        // or S_FALSE simply mean COM is already initialized on this thread.
        let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    }

    /// Reads a cached boolean property; returns `false` when not cached,
    /// unsupported, or non-boolean.
    unsafe fn cached_bool(e: &IUIAutomationElement, id: i32) -> bool {
        // SAFETY: cached read on an element from this thread's UIA client.
        unsafe { e.GetCachedPropertyValue(UIA_PROPERTY_ID(id)) }
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false)
    }

    /// A cached element of the target paired with the target's focus window
    /// handle (`0` when unknown).
    struct CachedElement(IUIAutomationElement, isize);

    impl Cached for CachedElement {
        fn has_focus(&self) -> bool {
            // SAFETY: cached read on an element from this thread's UIA client.
            let (focus, hwnd) = unsafe {
                (
                    self.0
                        .CachedHasKeyboardFocus()
                        .map(|b| b.as_bool())
                        .unwrap_or(false),
                    self.0
                        .CachedNativeWindowHandle()
                        .map(|h| h.0 as isize)
                        .unwrap_or(0),
                )
            };
            focus || (self.1 != 0 && hwnd == self.1)
        }

        fn is_offscreen(&self) -> Option<bool> {
            // SAFETY: cached read on an element from this thread's UIA client.
            unsafe { self.0.CachedIsOffscreen() }
                .ok()
                .map(|b| b.as_bool())
        }

        fn is_password(&self) -> bool {
            // SAFETY: cached read; unknown is treated as secret (fail-closed).
            unsafe { self.0.CachedIsPassword() }
                .map(|b| b.as_bool())
                .unwrap_or(true)
        }

        fn rect(&self) -> [i64; 4] {
            // SAFETY: cached read on an element from this thread's UIA client.
            let r = unsafe { self.0.CachedBoundingRectangle() }.unwrap_or_default();
            [
                i64::from(r.left),
                i64::from(r.top),
                i64::from(r.right - r.left),
                i64::from(r.bottom - r.top),
            ]
        }

        fn children(&self) -> impl Iterator<Item = Self> {
            // SAFETY: cached child array owned by COM.
            let list = unsafe { self.0.GetCachedChildren() }.ok();
            let n = list
                .as_ref()
                .and_then(|l| unsafe { l.Length() }.ok())
                .unwrap_or(0);
            let focus = self.1;
            (0..n).filter_map(move |i| {
                unsafe { list.as_ref()?.GetElement(i) }
                    .ok()
                    .map(|c| CachedElement(c, focus))
            })
        }
    }

    pub(super) struct WinAxCom {
        uia: IUIAutomation,
        cache: IUIAutomationCacheRequest,
        store: Vec<IUIAutomationElement>,
    }

    impl WinAxCom {
        pub(super) fn new() -> Result<Self, String> {
            ensure_com_mta();
            // SAFETY: COM is initialized on this thread.
            unsafe {
                let uia: IUIAutomation =
                    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                        .map_err(err("CUIAutomation"))?;
                let cache = uia.CreateCacheRequest().map_err(err("cache request"))?;
                for id in property::CACHED {
                    cache
                        .AddProperty(UIA_PROPERTY_ID(id))
                        .map_err(err("cache property"))?;
                }
                for id in property::DIALOG {
                    // Older Windows builds may reject IsDialog; ignore unsupported IDs.
                    let _ = cache.AddProperty(UIA_PROPERTY_ID(id));
                }
                cache
                    .SetTreeScope(TreeScope_Subtree)
                    .map_err(err("tree scope"))?;
                let filter = uia.ControlViewCondition().map_err(err("control view"))?;
                cache.SetTreeFilter(&filter).map_err(err("tree filter"))?;
                Ok(Self {
                    uia,
                    cache,
                    store: Vec::new(),
                })
            }
        }

        pub(super) fn clear(&mut self) {
            self.store.clear();
        }

        fn read(&mut self, e: &CachedElement, under_password: bool) -> UiaElement {
            let (is_password, rect) = (Cached::is_password(e), Cached::rect(e));
            let el = &e.0;
            // SAFETY: cached reads on an element from this thread's UIA client.
            unsafe {
                let control_type = el.CachedControlType().map(|c| c.0).unwrap_or(0);
                let mut out = UiaElement {
                    handle: self.store.len(),
                    control_type,
                    name: el.CachedName().map(|s| s.to_string()).unwrap_or_default(),
                    automation_id: el
                        .CachedAutomationId()
                        .map(|s| s.to_string())
                        .unwrap_or_default(),
                    help_text: el
                        .CachedHelpText()
                        .map(|s| s.to_string())
                        .unwrap_or_default(),
                    is_enabled: el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(false),
                    is_password,
                    has_keyboard_focus: el
                        .CachedHasKeyboardFocus()
                        .map(|b| b.as_bool())
                        .unwrap_or(false),
                    native_window: el
                        .CachedNativeWindowHandle()
                        .map(|h| h.0 as isize)
                        .unwrap_or(0),
                    process_id: el.CachedProcessId().unwrap_or(0) as u32,
                    class_name: el
                        .CachedClassName()
                        .map(|s| s.to_string())
                        .unwrap_or_default(),
                    is_dialog: cached_bool(el, property::IS_DIALOG),
                    is_modal: cached_bool(el, property::WINDOW_IS_MODAL),
                    rect,
                    ..Default::default()
                };
                self.store.push(el.clone());
                if ff_win_uia::reads_value(control_type, is_password, under_password)
                    && let Ok(p) =
                        el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    && let Ok(v) = p.CurrentValue()
                {
                    out.value = Some(ff_win_uia::clip_value(&v.to_string()));
                }
                out
            }
        }
    }

    pub(super) fn query_patterns(e: &IUIAutomationElement) -> Patterns {
        // SAFETY: pattern queries on a live element; failures mean "not supported".
        unsafe {
            Patterns {
                invoke: e
                    .GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                    .is_ok(),
                toggle: e
                    .GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                    .is_ok(),
                selection_item: e
                    .GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                        UIA_SelectionItemPatternId,
                    )
                    .is_ok(),
                expand_collapse: e
                    .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                        UIA_ExpandCollapsePatternId,
                    )
                    .is_ok(),
                value: e
                    .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .is_ok(),
                default_action: e
                    .GetCurrentPatternAs::<IUIAutomationLegacyIAccessiblePattern>(
                        UIA_LegacyIAccessiblePatternId,
                    )
                    .and_then(|p| p.CurrentDefaultAction())
                    .is_ok_and(|a| !a.is_empty()),
            }
        }
    }

    fn execute_uia_act(live: &IUIAutomationElement, act: &UiaAct) -> windows::core::Result<()> {
        // SAFETY: pattern calls on a live element chosen by `plan_act` or `select_point_press_action`.
        unsafe {
            match act {
                UiaAct::Invoke => live
                    .GetCurrentPatternAs::<IUIAutomationInvokePattern>(UIA_InvokePatternId)
                    .and_then(|p| p.Invoke()),
                UiaAct::Toggle => live
                    .GetCurrentPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                    .and_then(|p| p.Toggle()),
                UiaAct::Select => live
                    .GetCurrentPatternAs::<IUIAutomationSelectionItemPattern>(
                        UIA_SelectionItemPatternId,
                    )
                    .and_then(|p| p.Select()),
                UiaAct::Expand => live
                    .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(
                        UIA_ExpandCollapsePatternId,
                    )
                    .and_then(|p| p.Expand()),
                UiaAct::DefaultAction => live
                    .GetCurrentPatternAs::<IUIAutomationLegacyIAccessiblePattern>(
                        UIA_LegacyIAccessiblePatternId,
                    )
                    .and_then(|p| p.DoDefaultAction()),
                UiaAct::Focus => live.SetFocus(),
                UiaAct::SetValue(v) => live
                    .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .and_then(|p| p.SetValue(&BSTR::from(v.as_str()))),
            }
        }
    }

    fn owned_by_target(raw_hwnd: isize, target: TargetBinding) -> bool {
        if raw_hwnd == 0 {
            return false;
        }
        let mut pid = 0u32;
        // SAFETY: read-only process ID query; invalid HWND yields 0.
        unsafe { GetWindowThreadProcessId(hwnd_from_raw(raw_hwnd), Some(&mut pid)) };
        pid == target.pid && start_time_win(pid) == Some(target.start_time)
    }

    pub(super) fn focus_window_win(target: TargetBinding) -> Result<isize, String> {
        let windows = windows_win();
        let top = ff_win_winlist::shared_windows(
            ff_win_winlist::paint_order(&windows, to_winlist_binding(target)),
            class_name_win,
        )
        .last()
        .map(|(h, _)| *h)
        .ok_or_else(|| "off_target_window".to_string())?;
        // A Store app's input thread is its CoreWindow's, not ApplicationFrameHost's.
        let top = owner_of_win(top).1;
        // SAFETY: read-only thread/GUI queries on a window of the target.
        let candidates = unsafe {
            let thread = GetWindowThreadProcessId(hwnd_from_raw(top), None);
            let mut gui = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            if GetGUIThreadInfo(thread, &mut gui).is_ok() {
                [
                    gui.hwndFocus.0 as isize,
                    gui.hwndCaret.0 as isize,
                    gui.hwndActive.0 as isize,
                ]
            } else {
                [0; 3]
            }
        };
        resolve_focus_window_from_candidates(candidates, top, &|h| owned_by_target(h, target))
            .map_err(str::to_string)
    }

    pub(super) fn win_ax_tree(
        com: &mut WinAxCom,
        last: &mut Vec<UiaElement>,
        target: TargetBinding,
        region: [f64; 4],
        frame: [u32; 2],
    ) -> Result<Vec<AxNode>, String> {
        if start_time_win(target.pid) != Some(target.start_time) {
            return Err("uia: the target app exited".into());
        }
        let mut budget = Budget::default();
        let focus = focus_window_win(target).unwrap_or(0);
        let windows = windows_win();
        let roots = resolve_target_ax_windows(&windows, target, &class_name_win, &owner_of_win);
        for root_hwnd in roots {
            if budget.spent() {
                break;
            }
            // SAFETY: window verified to belong to `target.pid` by `resolve_target_ax_windows`.
            let root = match unsafe {
                com.uia
                    .ElementFromHandleBuildCache(hwnd_from_raw(root_hwnd), &com.cache)
            } {
                Ok(r) => r,
                Err(_) => continue,
            };
            let mut read = |e: &CachedElement, under_password| com.read(e, under_password);
            let root = CachedElement(root, focus);
            if let Some(mut e) =
                ff_win_uia::read_subtree(&root, false, 0, None, &mut budget, &mut read)
            {
                map_rects(&mut e, region, frame);
                last.push(e);
            }
        }
        for e in last.iter_mut() {
            ff_win_uia::mark_focus_window(e, focus);
        }
        let start = memo_start_time_win();
        Ok(last.iter().map(|e| ff_win_uia::to_ax(e, &start)).collect())
    }

    pub(super) fn win_ax_act(
        com: &WinAxCom,
        last: &[UiaElement],
        background: bool,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
    ) -> Result<&'static str, String> {
        let start = memo_start_time_win();
        let found = ff_win_uia::locate(last, element, &start, target)
            .ok_or("stale_target")?
            .clone();
        let live = com.store.get(found.handle).ok_or("stale_target")?.clone();
        let mut e = found;
        e.patterns = query_patterns(&live);
        let current = if matches!(action, AxAction::Insert(_)) && !e.is_password {
            // SAFETY: ValuePattern on a live, non-password element of the bound target.
            unsafe {
                let p = live
                    .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .ok();
                if let Some(p) = &p
                    && p.CurrentIsReadOnly().map(|b| b.as_bool()).unwrap_or(true)
                {
                    return Err("bad_command: the field is read-only".into());
                }
                p.and_then(|p| p.CurrentValue().ok()).map(|v| v.to_string())
            }
        } else {
            None
        };
        let act = ff_win_uia::plan_act(&e, action, current.as_deref(), background)?;
        execute_uia_act(&live, &act).map_err(err("act"))?;
        Ok(act.via())
    }

    fn describe_live_element(el: &IUIAutomationElement) -> PointAxElement {
        // SAFETY: read-only live UIA property queries; password check fails closed.
        unsafe {
            let is_password = el.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(true);
            let control_type = el.CurrentControlType().map(|c| c.0).unwrap_or(0);
            let r = el.CurrentBoundingRectangle().unwrap_or_default();
            let runtime_id = crate::uia_worker::runtime_id(el).unwrap_or_default();
            if is_password {
                return PointAxElement {
                    role: ff_win_uia::SECURE_ROLE.to_string(),
                    title: String::new(),
                    description: String::new(),
                    value: String::new(),
                    x: f64::from(r.left),
                    y: f64::from(r.top),
                    w: f64::from(r.right - r.left),
                    h: f64::from(r.bottom - r.top),
                    is_password: true,
                    runtime_id,
                };
            }
            let title = el.CurrentName().map(|s| s.to_string()).unwrap_or_default();
            let description = el
                .CurrentHelpText()
                .map(|s| s.to_string())
                .unwrap_or_default();
            let value = if ff_win_uia::reads_value(control_type, false, false)
                && let Ok(p) =
                    el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                && let Ok(v) = p.CurrentValue()
            {
                ff_win_uia::clip_value(&v.to_string())
            } else {
                String::new()
            };
            PointAxElement {
                role: ff_win_uia::role(control_type).to_string(),
                title,
                description,
                value,
                x: f64::from(r.left),
                y: f64::from(r.top),
                w: f64::from(r.right - r.left),
                h: f64::from(r.bottom - r.top),
                is_password: false,
                runtime_id,
            }
        }
    }

    pub(super) fn element_chain_live_win(gx: f64, gy: f64, depth: usize) -> Vec<LivePointElement> {
        ensure_com_mta();
        // SAFETY: COM UIA point query and control-view ancestor walk; all errors fail soft.
        unsafe {
            let Ok(uia) =
                CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
            else {
                return Vec::new();
            };
            let pt = POINT {
                x: gx.round() as i32,
                y: gy.round() as i32,
            };
            let Ok(mut cur) = uia.ElementFromPoint(pt) else {
                return Vec::new();
            };
            let desktop = GetDesktopWindow();
            let mut chain = vec![LivePointElement {
                element: describe_live_element(&cur),
                raw: Some(cur.clone()),
            }];
            let Ok(walker) = uia.ControlViewWalker() else {
                return chain;
            };
            for _ in 0..depth {
                let Ok(parent) = walker.GetParentElement(&cur) else {
                    break;
                };
                if parent
                    .CurrentNativeWindowHandle()
                    .is_ok_and(|h| h == desktop)
                {
                    break;
                }
                let desc = describe_live_element(&parent);
                if is_chain_stop_role(&desc.role) {
                    break;
                }
                chain.push(LivePointElement {
                    element: desc,
                    raw: Some(parent.clone()),
                });
                cur = parent;
            }
            chain
        }
    }

    pub(super) fn press_uia_element(el: &IUIAutomationElement) -> bool {
        // SAFETY: fail-closed password check before pattern dispatch.
        let is_password = unsafe { el.CurrentIsPassword() }
            .map(|b| b.as_bool())
            .unwrap_or(true);
        let patterns = query_patterns(el);
        let Some(act) = select_point_press_action(patterns, is_password) else {
            return false;
        };
        execute_uia_act(el, &act).is_ok()
    }

    pub(super) fn is_trusted_win() -> bool {
        ensure_com_mta();
        // SAFETY: read-only COM instantiation check.
        unsafe { CoCreateInstance::<_, IUIAutomation>(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff_win_uia::control;

    const TARGET: TargetBinding = TargetBinding {
        pid: 42,
        start_time: 12345,
    };

    fn win_info(pid: u32, start_time: u64, on_screen: bool) -> ff_win_winlist::WindowInfo {
        ff_win_winlist::WindowInfo {
            owner: ff_win_winlist::TargetBinding { pid, start_time },
            rect: [0.0, 0.0, 800.0, 600.0],
            on_screen,
        }
    }

    #[test]
    fn point_ax_element_label_prefers_title_then_description_then_value() {
        let mut el = PointAxElement {
            role: "AXButton".into(),
            title: "Save\nDraft".into(),
            description: "Desc".into(),
            value: "Val".into(),
            ..Default::default()
        };
        assert_eq!(el.label(), "Button 'Save Draft'");

        el.title.clear();
        assert_eq!(el.label(), "Button 'Desc'");

        el.description.clear();
        assert_eq!(el.label(), "Button 'Val'");

        el.role.clear();
        assert_eq!(el.label(), "element 'Val'");
    }

    #[test]
    fn point_ax_element_label_clips_to_60_chars_and_redacts_passwords() {
        let long = "a".repeat(80);
        let el = PointAxElement {
            role: "field".into(),
            title: long,
            ..Default::default()
        };
        let expected = format!("field '{}'", "a".repeat(MAX_LABEL_CHARS));
        assert_eq!(el.label(), expected);

        let pw = PointAxElement {
            role: "field".into(),
            title: "Master Password".into(),
            description: "Secret".into(),
            value: "hunter2".into(),
            is_password: true,
            ..Default::default()
        };
        let label = pw.label();
        assert_eq!(label, "password ''");
        assert!(!label.contains("hunter2") && !label.contains("Master"));
    }

    #[test]
    fn point_ax_element_label_handles_quotes_like_python_repr() {
        let el = PointAxElement {
            role: "AXButton".into(),
            title: "Don't Save".into(),
            ..Default::default()
        };
        assert_eq!(el.label(), "Button \"Don't Save\"");

        let both = PointAxElement {
            role: "button".into(),
            title: "Say 'hi' \"now\"".into(),
            ..Default::default()
        };
        assert_eq!(both.label(), "button 'Say \\'hi\\' \"now\"'");
    }

    struct MockWalker {
        nodes: Vec<(Option<usize>, PointAxElement)>,
        hit: Option<usize>,
    }

    impl PointWalker for MockWalker {
        type Node = usize;

        fn element_at(&self, _gx: f64, _gy: f64) -> Option<Self::Node> {
            self.hit
        }

        fn parent(&self, node: &Self::Node) -> Option<Self::Node> {
            self.nodes.get(*node).and_then(|(p, _)| *p)
        }

        fn describe(&self, node: &Self::Node) -> PointAxElement {
            self.nodes[*node].1.clone()
        }
    }

    #[test]
    fn build_element_chain_walks_ancestors_respects_depth_and_stops_at_application() {
        let mk = |role: &str, title: &str| PointAxElement {
            role: role.into(),
            title: title.into(),
            ..Default::default()
        };
        let walker = MockWalker {
            nodes: vec![
                (Some(1), mk("AXButton", "OK")),
                (Some(2), mk("AXGroup", "Actions")),
                (Some(3), mk("AXWindow", "Dialog")),
                (None, mk("AXApplication", "MyApp")),
            ],
            hit: Some(0),
        };

        let full = build_element_chain(&walker, 10.0, 20.0, DEFAULT_CHAIN_DEPTH);
        let titles: Vec<&str> = full.iter().map(|e| e.title.as_str()).collect();
        assert_eq!(titles, vec!["OK", "Actions", "Dialog"]);

        let shallow = build_element_chain(&walker, 10.0, 20.0, 1);
        let shallow_titles: Vec<&str> = shallow.iter().map(|e| e.title.as_str()).collect();
        assert_eq!(shallow_titles, vec!["OK", "Actions"]);

        let empty_walker = MockWalker {
            nodes: Vec::new(),
            hit: None,
        };
        assert!(build_element_chain(&empty_walker, 0.0, 0.0, 4).is_empty());
    }

    #[test]
    fn select_point_press_action_follows_priority_and_refuses_passwords() {
        let all = Patterns {
            invoke: true,
            toggle: true,
            selection_item: true,
            expand_collapse: true,
            value: true,
            default_action: true,
        };
        assert_eq!(select_point_press_action(all, true), None);
        assert_eq!(select_point_press_action(all, false), Some(UiaAct::Invoke));
        assert_eq!(
            select_point_press_action(
                Patterns {
                    toggle: true,
                    default_action: true,
                    ..Default::default()
                },
                false,
            ),
            Some(UiaAct::Toggle)
        );
        assert_eq!(
            select_point_press_action(
                Patterns {
                    selection_item: true,
                    ..Default::default()
                },
                false,
            ),
            Some(UiaAct::Select)
        );
        assert_eq!(
            select_point_press_action(
                Patterns {
                    expand_collapse: true,
                    ..Default::default()
                },
                false,
            ),
            Some(UiaAct::Expand)
        );
        assert_eq!(
            select_point_press_action(
                Patterns {
                    default_action: true,
                    ..Default::default()
                },
                false,
            ),
            Some(UiaAct::DefaultAction)
        );
        assert_eq!(select_point_press_action(Patterns::default(), false), None);
    }

    #[test]
    fn resolve_target_ax_windows_filters_explorer_shell_and_remaps_core_window() {
        // Z-order topmost first: taskbar (1), folder (2), Store frame (3), another app (4).
        let windows = vec![
            (1, win_info(42, 12345, true)),
            (2, win_info(42, 12345, true)),
            (3, win_info(42, 12345, true)),
            (4, win_info(99, 77777, true)),
        ];
        let class_of = |h: isize| match h {
            1 => "Shell_TrayWnd".to_string(),
            2 => "CabinetWClass".to_string(),
            3 => "ApplicationFrameWindow".to_string(),
            _ => "Other".to_string(),
        };
        let owner_of = |h: isize| match h {
            // Frame 3 hosts CoreWindow 300 owned by pid 42.
            3 => (42, 300),
            // Folder 2 is owned directly by pid 42.
            2 => (42, 2),
            // Anything else changed owner.
            _ => (999, h),
        };
        let resolved = resolve_target_ax_windows(&windows, TARGET, &class_of, &owner_of);
        assert_eq!(resolved, vec![2, 300]);
    }

    #[test]
    fn resolve_focus_window_prefers_focus_then_caret_then_active_then_top_and_checks_owner() {
        assert_eq!(
            resolve_focus_window_from_candidates([10, 20, 30], 40, &|h| h == 10),
            Ok(10)
        );
        assert_eq!(
            resolve_focus_window_from_candidates([0, 20, 30], 40, &|h| h == 20),
            Ok(20)
        );
        assert_eq!(
            resolve_focus_window_from_candidates([0, 0, 30], 40, &|h| h == 30),
            Ok(30)
        );
        assert_eq!(
            resolve_focus_window_from_candidates([0, 0, 0], 40, &|h| h == 40),
            Ok(40)
        );
        assert_eq!(
            resolve_focus_window_from_candidates([10, 0, 0], 40, &|_| false),
            Err("off_target_window")
        );
        assert_eq!(
            resolve_focus_window_from_candidates([0, 0, 0], 0, &|_| true),
            Err("off_target_window")
        );
    }

    #[test]
    fn map_rects_scales_tree_recursively() {
        let mut root = UiaElement {
            control_type: control::WINDOW,
            rect: [100, 100, 400, 200],
            children: vec![UiaElement {
                control_type: control::BUTTON,
                rect: [200, 150, 100, 40],
                ..Default::default()
            }],
            ..Default::default()
        };
        map_rects(&mut root, [100.0, 100.0, 800.0, 400.0], [400, 200]);
        assert_eq!(root.rect, [0, 0, 200, 100]);
        assert_eq!(root.children[0].rect, [50, 25, 50, 20]);
    }

    #[test]
    fn detached_live_point_element_press_fails_soft() {
        let detached = LivePointElement::detached(PointAxElement {
            role: "button".into(),
            title: "Submit".into(),
            ..Default::default()
        });
        assert_eq!(detached.label(), "button 'Submit'");
        assert!(!detached.press());
        assert!(!press(&detached));
    }
}
