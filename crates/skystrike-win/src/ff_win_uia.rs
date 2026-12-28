//! Native Windows UI Automation (UIA) tree walker, privacy-filtered element table,
//! clickable control extractor, and pattern action planner ported from Freefall and
//! integrated with `skystrike-core` / `skystrike-win`.
//!
//! All tree-walking, visibility culling, password-field redaction, dialog attribution,
//! coordinate mapping, element matching, and action planning logic is pure Rust and
//! runs cross-platform for deterministic unit testing; the COM `IUIAutomation` bridge
//! (`WinAx`) is compiled under `#[cfg(windows)]`.

use std::collections::HashSet;
use std::rc::Rc;

use serde::{Deserialize, Serialize};
use skystrike_core::{UiElement, WindowIdentity};

use crate::WinError;
pub use crate::wgc::TargetBinding;

/// UIA_*ControlTypeId values.
pub mod control {
    pub const BUTTON: i32 = 50000;
    pub const CHECK_BOX: i32 = 50002;
    pub const COMBO_BOX: i32 = 50003;
    pub const EDIT: i32 = 50004;
    pub const HYPERLINK: i32 = 50005;
    pub const IMAGE: i32 = 50006;
    pub const LIST_ITEM: i32 = 50007;
    pub const LIST: i32 = 50008;
    pub const MENU_ITEM: i32 = 50011;
    pub const RADIO_BUTTON: i32 = 50013;
    pub const SLIDER: i32 = 50015;
    pub const SPINNER: i32 = 50016;
    pub const TAB_ITEM: i32 = 50019;
    pub const TEXT: i32 = 50020;
    pub const TOOL_BAR: i32 = 50021;
    pub const TREE: i32 = 50023;
    pub const TREE_ITEM: i32 = 50024;
    pub const GROUP: i32 = 50026;
    pub const DATA_ITEM: i32 = 50029;
    pub const DOCUMENT: i32 = 50030;
    pub const SPLIT_BUTTON: i32 = 50031;
    pub const WINDOW: i32 = 50032;
    pub const PANE: i32 = 50033;
}

/// Maps a Win32 UIA `CONTROLTYPEID` to Freefall's normalized accessibility role name.
pub fn role(control_type: i32) -> &'static str {
    use control::*;
    match control_type {
        BUTTON | SPLIT_BUTTON => "button",
        EDIT => "field",
        DOCUMENT => "document", // a whole page or document: not a text field for the focus floor
        HYPERLINK => "link",
        TAB_ITEM => "tab",
        MENU_ITEM => "menuitem",
        DATA_ITEM => "cell",
        LIST_ITEM | TREE_ITEM => "row",
        CHECK_BOX => "checkbox",
        RADIO_BUTTON => "radio",
        COMBO_BOX => "combobox",
        SLIDER | SPINNER => "slider",
        TEXT => "text",
        IMAGE => "image",
        WINDOW => "window",
        _ => "group",
    }
}

/// Maps a normalized Freefall role string back to the corresponding SkyStrike `UiElement`
/// `control_type` recognized by `skyproto::uia_codec::UiaRole::from_role_str`.
pub fn skystrike_control_type(role_name: &str) -> &'static str {
    match role_name {
        "button" => "Button",
        "field" | SECURE_ROLE => "Edit",
        "document" => "Document",
        "link" => "Hyperlink",
        "tab" => "TabItem",
        "menuitem" => "MenuItem",
        "cell" | "row" => "ListItem",
        "checkbox" => "CheckBox",
        "radio" => "RadioButton",
        "combobox" => "ComboBox",
        "text" => "Text",
        "window" => "Window",
        _ => "Other",
    }
}

/// UIA_*PropertyId values the backend's one cache request holds. The value
/// (ValuePattern.Value) is deliberately not cached: it is read afterwards for
/// text fields only, and never for a password field or anything under it.
pub mod property {
    pub const BOUNDING_RECTANGLE: i32 = 30001;
    pub const PROCESS_ID: i32 = 30002;
    pub const CONTROL_TYPE: i32 = 30003;
    pub const NAME: i32 = 30005;
    pub const HAS_KEYBOARD_FOCUS: i32 = 30008;
    pub const IS_ENABLED: i32 = 30010;
    pub const AUTOMATION_ID: i32 = 30011;
    pub const CLASS_NAME: i32 = 30012;
    pub const HELP_TEXT: i32 = 30013;
    pub const IS_PASSWORD: i32 = 30019;
    pub const NATIVE_WINDOW_HANDLE: i32 = 30020;
    pub const IS_OFFSCREEN: i32 = 30022;
    /// WindowPattern.IsModal.
    pub const WINDOW_IS_MODAL: i32 = 30077;
    /// Windows 10 1809 and later; added to the cache request when the
    /// system knows it (an older one refuses the id).
    pub const IS_DIALOG: i32 = 30174;

    pub const CACHED: [i32; 11] = [
        BOUNDING_RECTANGLE,
        PROCESS_ID,
        CONTROL_TYPE,
        NAME,
        HAS_KEYBOARD_FOCUS,
        IS_ENABLED,
        AUTOMATION_ID,
        HELP_TEXT,
        IS_PASSWORD,
        NATIVE_WINDOW_HANDLE,
        IS_OFFSCREEN,
    ];

    /// Cached too, each only when the system accepts it: they tell a dialog
    /// (`is_dialog`), and an unknown one reads as "not a dialog".
    pub const DIALOG: [i32; 3] = [CLASS_NAME, WINDOW_IS_MODAL, IS_DIALOG];
}

/// The window class of a classic Win32 dialog box (MessageBox, the common
/// dialogs, DialogBox).
pub const DIALOG_CLASS: &str = "#32770";

/// Longest field value put in an element table.
pub const MAX_VALUE_CHARS: usize = 200;

/// Bounds of one read, so a huge app cannot stall the session: it ends once
/// `MAX_NODES` elements are kept, or `MAX_SEEN` were looked at (kept or not).
pub const MAX_NODES: usize = 3000;
pub const MAX_SEEN: usize = 60_000;
pub const MAX_DEPTH: usize = 40;

/// Maximum numbered elements returned in [`element_table`].
pub const MAX_ELEMENTS: usize = 150;
/// Longest `dialog` text, in characters.
pub const DIALOG_LIMIT: usize = 200;
/// Nodes read under a dialog for its text.
const DIALOG_NODES: usize = 80;
/// Longest name `focused_element` reports, in characters.
pub const FOCUS_NAME_LIMIT: usize = 120;

/// The role of a password field in the element table.
pub const SECURE_ROLE: &str = "password";
/// The error of a line that would type into a password field without explicit confirmation.
pub const SECURE_FIELD: &str = "secure_field";
/// The error of an element line on a password row in Background mode.
pub const SECURE_BACKGROUND_FOCUS: &str = "background_focus: a password field is focused before typing, which would steal the foreground in Background mode; click it, then type";

const CONTROLS: [&str; 13] = [
    "button", "field", "link", "tab", "menuitem", "cell", "row", "checkbox", "radio", "combobox",
    "slider", "document", "terminal",
];
const CONTENT: [&str; 2] = ["text", "image"];

/// Converts a SkyStrike [`WindowIdentity`] into a [`TargetBinding`].
pub fn target_binding_from_identity(identity: WindowIdentity) -> TargetBinding {
    TargetBinding {
        pid: identity.pid,
        start_time: identity.creation_time_100ns,
    }
}

/// Returns `true` when `binding` matches `identity`'s `(pid, creation_time_100ns)`.
pub fn binding_matches_window(binding: TargetBinding, identity: WindowIdentity) -> bool {
    binding.pid == identity.pid && binding.start_time == identity.creation_time_100ns
}

/// High-level accessibility action dispatched against a located UIA element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxAction {
    Press,
    Focus,
    Insert(String),
}

/// One element of the target app serialized for planning and safety gating.
/// Secure (password) fields list only `role` and bounding box.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AxElement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

impl AxElement {
    /// Center point `(cx, cy)` in frame pixels.
    pub fn center(&self) -> (i64, i64) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    /// Converts this [`AxElement`] into a SkyStrike [`UiElement`] (`[left, top, right, bottom]`),
    /// fail-closed redacting password fields.
    pub fn to_ui_element(
        &self,
        runtime_id: Vec<i32>,
        is_selected: Option<bool>,
        is_checked: Option<bool>,
        is_expanded: Option<bool>,
    ) -> UiElement {
        let is_password = self.role == SECURE_ROLE;
        let left = self.x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let top = self.y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let right = self
            .x
            .saturating_add(self.w)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let bottom = self
            .y
            .saturating_add(self.h)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        if is_password {
            return UiElement {
                runtime_id,
                name: "[REDACTED]".to_string(),
                control_type: "Edit".to_string(),
                bounds: [left, top, right, bottom],
                is_enabled: self.enabled != Some(false),
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            };
        }
        let name = self
            .title
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.label.as_deref().filter(|s| !s.trim().is_empty()))
            .or_else(|| self.placeholder.as_deref().filter(|s| !s.trim().is_empty()))
            .unwrap_or_default()
            .to_string();
        UiElement {
            runtime_id,
            name,
            control_type: skystrike_control_type(&self.role).to_string(),
            bounds: [left, top, right, bottom],
            is_enabled: self.enabled != Some(false),
            is_password: false,
            is_selected,
            is_checked,
            is_expanded,
        }
    }
}

/// One normalized accessibility node as an OS backend reads it, rect in frame pixels.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AxNode {
    pub role: String,
    pub title: Option<String>,
    pub label: Option<String>,
    pub placeholder: Option<String>,
    pub id: Option<String>,
    pub value: Option<String>,
    pub enabled: bool,
    /// Password or other protected text: listed by role (`SECURE_ROLE`) and
    /// frame only, never a name or value, and nothing under it is listed.
    pub secure: bool,
    /// Keyboard focus state; used for safety checks and never sent to the model.
    pub focused: bool,
    pub owner: Option<TargetBinding>,
    pub rect: [i64; 4],
    /// A dialog, sheet or alert whose title and text become the `dialog` of elements under it.
    pub dialog: bool,
    /// Out of view (scrolled or collapsed away), kept only for `gate_table`.
    pub offscreen: bool,
    /// Among the first `MAX_NODES` elements looked at before out-of-view filtering.
    pub first_read: bool,
    pub children: Vec<AxNode>,
}

/// A dialog or alert: UIA's IsDialog (set by apps and browsers for
/// role="dialog" and role="alertdialog"), a modal window (WindowPattern
/// IsModal), or a classic Win32 dialog box window. Its name and text are the
/// `dialog` of every element in it.
pub fn is_dialog(e: &UiaElement) -> bool {
    e.is_dialog || e.is_modal || (e.control_type == control::WINDOW && e.class_name == DIALOG_CLASS)
}

/// Is the value of this element read for the table? Text fields and combo
/// boxes only, never a password field, never anything under one.
pub fn reads_value(control_type: i32, is_password: bool, under_password: bool) -> bool {
    !is_password && !under_password && matches!(control_type, control::EDIT | control::COMBO_BOX)
}

/// A field value as the table holds it: at most `MAX_VALUE_CHARS` characters.
pub fn clip_value(v: &str) -> String {
    v.chars().take(MAX_VALUE_CHARS).collect()
}

/// The control patterns an element supports, asked at act time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Patterns {
    pub invoke: bool,
    pub toggle: bool,
    pub selection_item: bool,
    pub expand_collapse: bool,
    pub value: bool,
    /// LegacyIAccessiblePattern: classic Win32 controls that offer none of
    /// the patterns above still have a default action.
    pub default_action: bool,
}

/// The UIA properties the backend caches for each element.
#[derive(Debug, Clone, Default)]
pub struct UiaElement {
    /// Index of the live `IUIAutomationElement` in the backend's store.
    pub handle: usize,
    /// UIA runtime identity within the owning window (`GetRuntimeId`).
    pub runtime_id: Vec<i32>,
    pub patterns: Patterns,
    pub control_type: i32,
    pub name: String,
    pub automation_id: String,
    pub help_text: String,
    /// `ValuePattern.Value`; never read for password fields.
    pub value: Option<String>,
    pub is_enabled: bool,
    /// `UIA_IsPasswordPropertyId`.
    pub is_password: bool,
    pub is_selected: Option<bool>,
    pub is_checked: Option<bool>,
    pub is_expanded: Option<bool>,
    /// `UIA_HasKeyboardFocusPropertyId` (true only while the app is in front),
    /// or the element is the target's focus window (`mark_focus_window`).
    pub has_keyboard_focus: bool,
    /// `UIA_NativeWindowHandlePropertyId` (0 for windowless elements).
    pub native_window: isize,
    pub process_id: u32,
    /// BoundingRectangle mapped to frame pixels by the backend (`[x, y, w, h]`).
    pub rect: [i64; 4],
    /// `UIA_ClassNamePropertyId`.
    pub class_name: String,
    /// `UIA_IsDialogPropertyId`.
    pub is_dialog: bool,
    /// `UIA_WindowIsModalPropertyId`.
    pub is_modal: bool,
    /// Out of view, kept for the gate's names only (`read_subtree`).
    pub offscreen: bool,
    /// Among the first `MAX_NODES` elements the read looked at: what the read
    /// kept before out-of-view elements were left out (`AxNode::first_read`).
    pub first_read: bool,
    pub children: Vec<UiaElement>,
}

/// What one read has used of its bounds, over all of the target's windows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Budget {
    pub kept: usize,
    pub seen: usize,
}

impl Budget {
    pub fn spent(&self) -> bool {
        self.kept >= MAX_NODES || self.seen >= MAX_SEEN
    }
}

/// One element of a window's cached subtree as the read walks it: the
/// backend's `IUIAutomationElement`.
pub trait Cached: Sized {
    /// `UIA_IsOffscreenPropertyId`: scrolled or collapsed out of view. `None`
    /// when it cannot be read.
    fn is_offscreen(&self) -> Option<bool>;
    /// `UIA_IsPasswordPropertyId`; unknown is treated as a secret.
    fn is_password(&self) -> bool;
    /// `UIA_HasKeyboardFocusPropertyId`, or the element is the target's focus
    /// window (`mark_focus_window`).
    fn has_focus(&self) -> bool;
    /// BoundingRectangle as `[left, top, width, height]` in screen pixels.
    fn rect(&self) -> [i64; 4];
    fn children(&self) -> impl Iterator<Item = Self>;
}

/// Is an element its provider calls offscreen in view all the same, going by
/// its box? It is when the box is more than a line and centred in `view`:
/// what shows of the elements in view above it (`None`: nothing bounds it).
fn shown(rect: [i64; 4], view: Option<[i64; 4]>) -> bool {
    let (cx, cy) = (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2);
    rect[2] > 1
        && rect[3] > 1
        && view.is_none_or(|v| cx >= v[0] && cy >= v[1] && cx < v[0] + v[2] && cy < v[1] + v[3])
}

/// `view` for what is under an element in view: the part of it the element's
/// box covers. A box with no area bounds nothing, and a box apart from
/// `view` (a menu opened beside its item) is in view by itself.
fn narrow(view: Option<[i64; 4]>, rect: [i64; 4]) -> Option<[i64; 4]> {
    if rect[2] <= 0 || rect[3] <= 0 {
        return view;
    }
    let Some(v) = view else { return Some(rect) };
    let (left, top) = (v[0].max(rect[0]), v[1].max(rect[1]));
    let (right, bottom) = (
        (v[0] + v[2]).min(rect[0] + rect[2]),
        (v[1] + v[3]).min(rect[1] + rect[3]),
    );
    Some(if right > left && bottom > top {
        [left, top, right - left, bottom - top]
    } else {
        rect
    })
}

/// A window's cached subtree to the pure structs. `read` reads one element
/// (told whether it is under a password field); its children are set here.
/// The root is read with `view` `None`.
///
/// An element scrolled or collapsed out of view is not listed unless its box
/// shows inside `view` (`shown`), it is a password field, or it has keyboard
/// focus (keeping its ancestors so typing into a scrolled-away password or
/// focused field is still tracked). Elements among the first `MAX_NODES` seen
/// are also retained with `offscreen = true` and `first_read = true` so the
/// safety gate (`gate_table`) still inspects scrolled-away labels.
pub fn read_subtree<E: Cached>(
    e: &E,
    under_password: bool,
    depth: usize,
    view: Option<[i64; 4]>,
    budget: &mut Budget,
    read: &mut dyn FnMut(&E, bool) -> UiaElement,
) -> Option<UiaElement> {
    budget.seen += 1;
    let first_read = budget.seen <= MAX_NODES;
    let rect = e.rect();
    let in_view = depth == 0 || e.is_offscreen() != Some(true) || shown(rect, view);
    let listed = in_view || e.is_password() || e.has_focus();
    // A listed element counts against the read's bound before its children
    // are walked, so they see what is left of it.
    if listed {
        budget.kept += 1;
    }
    let mut children = Vec::new();
    if depth < MAX_DEPTH && !budget.spent() {
        let under = under_password || e.is_password();
        let view = if in_view { narrow(view, rect) } else { view };
        for c in e.children() {
            if budget.spent() {
                break;
            }
            children.extend(read_subtree(&c, under, depth + 1, view, budget, read));
        }
    }
    if !listed && !first_read && children.is_empty() {
        return None;
    }
    let mut out = read(e, under_password);
    out.offscreen = !listed;
    out.first_read = first_read;
    out.children = children;
    Some(out)
}

fn non_empty(s: &str) -> Option<String> {
    (!s.trim().is_empty()).then(|| s.to_string())
}

/// Converts a [`UiaElement`] subtree to [`AxNode`], binding each node to its
/// owning process instance via `start_time(pid)` and stripping password subtrees
/// and values.
pub fn to_ax(e: &UiaElement, start_time: &dyn Fn(u32) -> Option<u64>) -> AxNode {
    AxNode {
        role: role(e.control_type).to_string(),
        title: non_empty(&e.name),
        label: non_empty(&e.help_text),
        placeholder: None,
        id: non_empty(&e.automation_id),
        value: if e.is_password { None } else { e.value.clone() },
        enabled: e.is_enabled,
        secure: e.is_password,
        focused: e.has_keyboard_focus,
        owner: start_time(e.process_id).map(|start_time| TargetBinding {
            pid: e.process_id,
            start_time,
        }),
        rect: e.rect,
        dialog: !e.is_password && is_dialog(e),
        offscreen: e.offscreen,
        first_read: e.first_read,
        children: if e.is_password {
            Vec::new()
        } else {
            e.children.iter().map(|c| to_ax(c, start_time)).collect()
        },
    }
}

/// Background mode posts keys to the target's focus window
/// (`GetGUIThreadInfo`) even while another app is in front, when UIA reports
/// no keyboard focus: a password edit that is that window counts as focused,
/// so it is known to take the typing. Only a password edit: any other window
/// may be a container whose own focus is somewhere inside it.
pub fn mark_focus_window(e: &mut UiaElement, hwnd: isize) {
    if hwnd != 0 && e.native_window == hwnd && e.is_password {
        e.has_keyboard_focus = true;
    }
    for c in &mut e.children {
        mark_focus_window(c, hwnd);
    }
}

/// Maps a `BoundingRectangle` (`[left, top, width, height]` in screen pixels) to
/// pixels of the frame that shows `region` (global points) at `frame`.
pub fn frame_rect(screen: [f64; 4], region: [f64; 4], frame: [u32; 2]) -> [i64; 4] {
    let sx = f64::from(frame[0]) / region[2];
    let sy = f64::from(frame[1]) / region[3];
    [
        ((screen[0] - region[0]) * sx).round() as i64,
        ((screen[1] - region[1]) * sy).round() as i64,
        (screen[2] * sx).round() as i64,
        (screen[3] * sy).round() as i64,
    ]
}

/// Finds the live [`UiaElement`] matching an [`AxElement`] row from the table,
/// skipping other processes, offscreen wrappers, and password subtrees.
/// A password field matches by role (`SECURE_ROLE`) and rect (within 1 px) only.
pub fn locate<'a>(
    roots: &'a [UiaElement],
    el: &AxElement,
    start_time: &dyn Fn(u32) -> Option<u64>,
    target: TargetBinding,
) -> Option<&'a UiaElement> {
    fn walk<'a>(
        e: &'a UiaElement,
        el: &AxElement,
        start_time: &dyn Fn(u32) -> Option<u64>,
        target: TargetBinding,
    ) -> Option<&'a UiaElement> {
        if start_time(e.process_id) != Some(target.start_time) || e.process_id != target.pid {
            return None;
        }
        if e.offscreen {
            // Never a row of the table: only what is under it can match.
            return e
                .children
                .iter()
                .find_map(|c| walk(c, el, start_time, target));
        }
        let close = |a: i64, b: i64| (a - b).abs() <= 1;
        let rect_close = |r: [i64; 4]| {
            close(r[0], el.x) && close(r[1], el.y) && close(r[2], el.w) && close(r[3], el.h)
        };
        if e.is_password {
            // Never anything under it.
            return (el.role == SECURE_ROLE && rect_close(e.rect)).then_some(e);
        }
        fn non_empty_ref(s: &str) -> Option<&str> {
            (!s.trim().is_empty()).then_some(s)
        }
        if role(e.control_type) == el.role
            && non_empty_ref(&e.name) == el.title.as_deref()
            && non_empty_ref(&e.help_text) == el.label.as_deref()
            && non_empty_ref(&e.automation_id) == el.id.as_deref()
            && rect_close(e.rect)
        {
            return Some(e);
        }
        e.children
            .iter()
            .find_map(|c| walk(c, el, start_time, target))
    }
    roots.iter().find_map(|r| walk(r, el, start_time, target))
}

/// What the backend does through UI Automation for one action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiaAct {
    Invoke,
    Toggle,
    Select,
    Expand,
    /// `LegacyIAccessiblePattern.DoDefaultAction`: the last press fallback.
    DefaultAction,
    Focus,
    /// `ValuePattern.SetValue` with the whole new value.
    SetValue(String),
}

impl UiaAct {
    /// `observed.via` for the result.
    pub fn via(&self) -> &'static str {
        match self {
            UiaAct::Invoke
            | UiaAct::Toggle
            | UiaAct::Select
            | UiaAct::Expand
            | UiaAct::DefaultAction => "ax-press",
            UiaAct::Focus => "ax-focus",
            UiaAct::SetValue(_) => "ax-value",
        }
    }
}

/// Pick the pattern for an action without touching the pointer.
///
/// `current` is the field's `ValuePattern.Value` read just before (never for a
/// password field); typed text is appended to it. In Background mode, focus-stealing
/// actions (`Focus`, `Press` on fields/documents, and any action on password fields)
/// are refused recoverably with `background_focus`.
pub fn plan_act(
    e: &UiaElement,
    action: &AxAction,
    current: Option<&str>,
    background: bool,
) -> Result<UiaAct, String> {
    if background && e.is_password {
        return Err(SECURE_BACKGROUND_FOCUS.into());
    }
    if background {
        let wants_focus = match action {
            AxAction::Focus => true,
            AxAction::Press => matches!(role(e.control_type), "field" | "combobox" | "document"),
            AxAction::Insert(_) => false,
        };
        if wants_focus {
            return Err(
                "background_focus: focusing would steal the foreground in Background mode; use coordinates or Drive mode"
                    .into(),
            );
        }
    }
    if e.is_password {
        return match action {
            AxAction::Focus | AxAction::Press => Ok(UiaAct::Focus),
            AxAction::Insert(_) => {
                Err("bad_command: secure text fields are never read or typed by element".into())
            }
        };
    }
    let p = e.patterns;
    let field = matches!(role(e.control_type), "field" | "combobox" | "document");
    Ok(match action {
        AxAction::Focus => UiaAct::Focus,
        AxAction::Press if p.invoke => UiaAct::Invoke,
        AxAction::Press if p.toggle => UiaAct::Toggle,
        AxAction::Press if p.selection_item => UiaAct::Select,
        AxAction::Press if p.expand_collapse => UiaAct::Expand,
        AxAction::Press if field => UiaAct::Focus,
        // Only when no modern pattern is present: one action chosen here, never fall through.
        AxAction::Press if p.default_action => UiaAct::DefaultAction,
        AxAction::Press => return Err("bad_command: element has no press action".into()),
        AxAction::Insert(text) if p.value => {
            let current = current.ok_or("bad_command: could not read the current field value")?;
            let mut next = String::with_capacity(current.len() + text.len());
            next.push_str(current);
            next.push_str(text);
            UiaAct::SetValue(next)
        }
        AxAction::Insert(_) => return Err("bad_command: element takes no text".into()),
    })
}

/// A dialog's title (its name, else its description), then the text nodes
/// under it, whitespace collapsed, repeats dropped, on one line and capped
/// at `DIALOG_LIMIT` characters. Never reads under a secure field or another process.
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
        let mut words = p.split_whitespace();
        let Some(first) = words.next() else {
            continue;
        };
        let mut collapsed = String::with_capacity(p.len());
        collapsed.push_str(first);
        for word in words {
            collapsed.push(' ');
            collapsed.push_str(word);
        }
        if !out.contains(&collapsed) {
            out.push(collapsed);
        }
    }
    let mut result = String::new();
    let mut count = 0;
    for (i, s) in out.iter().enumerate() {
        if count >= DIALOG_LIMIT {
            break;
        }
        if i > 0 {
            result.push(' ');
            count += 1;
        }
        for ch in s.chars() {
            if count >= DIALOG_LIMIT {
                break;
            }
            result.push(ch);
            count += 1;
        }
    }
    result
}

type Found<'a> = Vec<(u8, &'a AxNode, Option<Rc<str>>)>;

fn collect_rows<'a>(
    roots: &'a [AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
    listed: &dyn Fn(&AxNode) -> bool,
) -> Found<'a> {
    let mut found: Found = Vec::new();
    fn walk<'a>(
        n: &'a AxNode,
        binding: TargetBinding,
        frame: [u32; 2],
        listed: &dyn Fn(&AxNode) -> bool,
        dialog: Option<&Rc<str>>,
        out: &mut Found<'a>,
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
            && cx < i64::from(frame[0])
            && cy < i64::from(frame[1])
            && listed(n);
        if n.secure {
            if inside && w > 1 && h > 1 {
                out.push((u8::from(!n.enabled), n, None));
            }
            return;
        }
        let group = if CONTROLS.contains(&n.role.as_str()) {
            Some(u8::from(!n.enabled))
        } else if CONTENT.contains(&n.role.as_str()) {
            Some(2)
        } else {
            None
        };
        if let (Some(g), true) = (group, inside) {
            out.push((g, n, dialog.cloned()));
        }
        let own: Option<Rc<str>> = n
            .dialog
            .then(|| dialog_text(n, binding))
            .filter(|t| !t.is_empty())
            .map(Rc::from);
        let inner = own.as_ref().or(dialog);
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

fn number_rows(found: Found<'_>) -> Vec<AxElement> {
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
                    dialog: dialog.map(|d| d.as_ref().to_owned()),
                    x: n.rect[0],
                    y: n.rect[1],
                    w: n.rect[2],
                    h: n.rect[3],
                }
            }
        })
        .collect()
}

/// Builds the numbered element table of the bound target: enabled controls, then
/// disabled ones, then text and images, sorted in reading order and capped at
/// `MAX_ELEMENTS` (`truncated = true` when more exist).
pub fn element_table(
    roots: &[AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
) -> (Vec<AxElement>, bool) {
    let found = collect_rows(roots, binding, frame, &|n| !n.offscreen);
    let truncated = found.len() > MAX_ELEMENTS;
    (number_rows(found), truncated)
}

/// Unnumbered offscreen rows held solely for the safety gate (`first_read` nodes
/// that `element_table` omitted because they were out of view).
pub fn gate_table(
    roots: &[AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
    table: &[AxElement],
) -> Vec<AxElement> {
    let before = number_rows(collect_rows(roots, binding, frame, &|n| n.first_read));
    #[allow(clippy::type_complexity)]
    fn key(
        a: &AxElement,
    ) -> (
        &str,
        Option<&str>,
        Option<&str>,
        Option<&str>,
        Option<&str>,
        i64,
        i64,
        i64,
        i64,
    ) {
        (
            a.role.as_str(),
            a.title.as_deref(),
            a.label.as_deref(),
            a.placeholder.as_deref(),
            a.id.as_deref(),
            a.x,
            a.y,
            a.w,
            a.h,
        )
    }
    let present: HashSet<_> = table.iter().map(key).collect();
    before
        .into_iter()
        .filter(|e| !present.contains(&key(e)))
        .map(|e| AxElement { n: None, ..e })
        .collect()
}

/// Returns `true` if typing into the bound target would land in a password field
/// (either it currently holds keyboard focus, or `clicked` landed inside its rect).
pub fn types_into_secure(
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

/// Returns `(role, name)` of the innermost focused node belonging to `binding`
/// (reporting `(SECURE_ROLE, "")` for password fields, never values).
pub fn focused_element(roots: &[AxNode], binding: TargetBinding) -> Option<(String, String)> {
    fn own_name(n: &AxNode) -> Option<String> {
        for s in [&n.title, &n.label, &n.placeholder].into_iter().flatten() {
            let mut words = s.split_whitespace();
            if let Some(first) = words.next() {
                let mut out = String::with_capacity(s.len());
                out.push_str(first);
                for w in words {
                    out.push(' ');
                    out.push_str(w);
                }
                return Some(out);
            }
        }
        None
    }
    fn any_focused(n: &AxNode) -> bool {
        n.focused || n.children.iter().any(any_focused)
    }
    fn walk(n: &AxNode, binding: TargetBinding, named: Option<&str>) -> Option<(String, String)> {
        if n.owner != Some(binding) {
            return None;
        }
        if n.secure {
            return any_focused(n).then(|| (SECURE_ROLE.to_string(), String::new()));
        }
        let own = own_name(n);
        let named = own.as_deref().or(named);
        if let Some(inner) = n.children.iter().find_map(|c| walk(c, binding, named)) {
            return Some(inner);
        }
        n.focused.then(|| {
            let name = named
                .unwrap_or_default()
                .chars()
                .take(FOCUS_NAME_LIMIT)
                .collect();
            (n.role.clone(), name)
        })
    }
    roots.iter().find_map(|r| walk(r, binding, None))
}

/// Returns `true` if `role_name` is an interactive control role (excluding passive
/// content like `"text"` / `"image"`, `"window"`, `"group"`, and `"password"`).
pub fn is_clickable_role(role_name: &str) -> bool {
    CONTROLS.contains(&role_name)
}

/// Extracts enabled, interactive, non-password clickable controls from an [`AxNode`] forest,
/// preserving reading order and `MAX_ELEMENTS` bounds from [`element_table`].
pub fn extract_clickable_controls(
    roots: &[AxNode],
    binding: TargetBinding,
    frame: [u32; 2],
) -> Vec<AxElement> {
    let (table, _) = element_table(roots, binding, frame);
    table
        .into_iter()
        .filter(|el| el.enabled != Some(false) && is_clickable_role(&el.role))
        .collect()
}

/// Converts a single [`UiaElement`] into a SkyStrike [`UiElement`] (`[left, top, right, bottom]`),
/// redacting password names and values fail-closed.
pub fn sanitize_uia_element_to_ui(e: &UiaElement) -> UiElement {
    let left = e.rect[0].clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let top = e.rect[1].clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let right = e.rect[0]
        .saturating_add(e.rect[2])
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let bottom = e.rect[1]
        .saturating_add(e.rect[3])
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    if e.is_password {
        return UiElement {
            runtime_id: e.runtime_id.clone(),
            name: "[REDACTED]".to_string(),
            control_type: "Edit".to_string(),
            bounds: [left, top, right, bottom],
            is_enabled: e.is_enabled,
            is_password: true,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
    }
    let name = if !e.name.trim().is_empty() {
        e.name.clone()
    } else if !e.help_text.trim().is_empty() {
        e.help_text.clone()
    } else {
        String::new()
    };
    UiElement {
        runtime_id: e.runtime_id.clone(),
        name,
        control_type: skystrike_control_type(role(e.control_type)).to_string(),
        bounds: [left, top, right, bottom],
        is_enabled: e.is_enabled,
        is_password: false,
        is_selected: e.is_selected,
        is_checked: e.is_checked,
        is_expanded: e.is_expanded,
    }
}

/// Converts a [`UiaElement`] forest through [`to_ax`] + [`element_table`] into SkyStrike
/// [`UiElement`]s, preserving `runtime_id` and pattern states (`is_selected`, `is_checked`,
/// `is_expanded`) for non-password elements while keeping strict process and password isolation.
pub fn to_ui_elements(
    roots: &[UiaElement],
    binding: TargetBinding,
    frame: [u32; 2],
    start_time: &dyn Fn(u32) -> Option<u64>,
) -> Vec<UiElement> {
    let ax_roots: Vec<AxNode> = roots.iter().map(|r| to_ax(r, start_time)).collect();
    let (table, _) = element_table(&ax_roots, binding, frame);
    table
        .into_iter()
        .map(|ax_el| {
            if let Some(live) = locate(roots, &ax_el, start_time, binding) {
                ax_el.to_ui_element(
                    live.runtime_id.clone(),
                    live.is_selected,
                    live.is_checked,
                    live.is_expanded,
                )
            } else {
                ax_el.to_ui_element(Vec::new(), None, None, None)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Native Windows COM IUIAutomation Walker & Pattern Executor
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_com {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, ExpandCollapseState, ExpandCollapseState_Collapsed,
        ExpandCollapseState_Expanded, IUIAutomation, IUIAutomationCacheRequest,
        IUIAutomationElement, IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
        IUIAutomationLegacyIAccessiblePattern, IUIAutomationSelectionItemPattern,
        IUIAutomationTogglePattern, IUIAutomationValuePattern, ToggleState, ToggleState_Off,
        ToggleState_On, TreeScope_Subtree, UIA_AutomationIdPropertyId,
        UIA_BoundingRectanglePropertyId, UIA_ClassNamePropertyId, UIA_ControlTypePropertyId,
        UIA_ExpandCollapseExpandCollapseStatePropertyId, UIA_ExpandCollapsePatternId,
        UIA_HasKeyboardFocusPropertyId, UIA_HelpTextPropertyId, UIA_InvokePatternId,
        UIA_IsDialogPropertyId, UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId,
        UIA_IsPasswordPropertyId, UIA_LegacyIAccessiblePatternId, UIA_NamePropertyId,
        UIA_NativeWindowHandlePropertyId, UIA_PROPERTY_ID, UIA_ProcessIdPropertyId,
        UIA_SelectionItemIsSelectedPropertyId, UIA_SelectionItemPatternId, UIA_TogglePatternId,
        UIA_ToggleToggleStatePropertyId, UIA_ValuePatternId, UIA_WindowIsModalPropertyId,
    };
    use windows::core::BSTR;

    use super::{
        AxAction, Budget, Cached, Patterns, UiaAct, UiaElement, clip_value, frame_rect,
        mark_focus_window, plan_act, property, read_subtree, reads_value,
    };
    use crate::WinError;

    // Compile-time verification that our pure property constants match the Windows SDK.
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

    fn uia_err(what: &'static str, err: windows::core::Error) -> WinError {
        WinError::Os(format!("uia: {what}: {err}"))
    }

    unsafe fn cached_bool(e: &IUIAutomationElement, id: i32) -> bool {
        // SAFETY: `e` is a cached UIA element obtained from this thread's COM apartment.
        unsafe { e.GetCachedPropertyValue(UIA_PROPERTY_ID(id)) }
            .ok()
            .and_then(|v| bool::try_from(&v).ok())
            .unwrap_or(false)
    }

    fn toggle_to_bool(state: ToggleState) -> Option<bool> {
        (state == ToggleState_Off || state == ToggleState_On).then_some(state == ToggleState_On)
    }

    fn expand_to_bool(state: ExpandCollapseState) -> Option<bool> {
        (state == ExpandCollapseState_Collapsed || state == ExpandCollapseState_Expanded)
            .then_some(state == ExpandCollapseState_Expanded)
    }

    pub(super) struct CachedElement(pub(super) IUIAutomationElement, pub(super) isize);

    impl Cached for CachedElement {
        fn is_offscreen(&self) -> Option<bool> {
            // SAFETY: cached property access on a valid COM UIA element.
            unsafe { self.0.CachedIsOffscreen() }
                .ok()
                .map(|b| b.as_bool())
        }

        fn is_password(&self) -> bool {
            // SAFETY: cached property access; fail closed (`true`) when unreadable.
            unsafe { self.0.CachedIsPassword() }
                .map(|b| b.as_bool())
                .unwrap_or(true)
        }

        fn has_focus(&self) -> bool {
            // SAFETY: cached property access on a valid COM UIA element.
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

        fn rect(&self) -> [i64; 4] {
            // SAFETY: cached property access on a valid COM UIA element.
            let r = unsafe { self.0.CachedBoundingRectangle() }.unwrap_or_default();
            [
                i64::from(r.left),
                i64::from(r.top),
                i64::from(r.right - r.left),
                i64::from(r.bottom - r.top),
            ]
        }

        fn children(&self) -> impl Iterator<Item = Self> {
            // SAFETY: `GetCachedChildren` returns cached child array or empty.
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
        pub(super) fn new() -> Result<Self, WinError> {
            // SAFETY: COM must be initialized on the calling thread (`CoInitializeEx`).
            unsafe {
                let uia: IUIAutomation =
                    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                        .map_err(|e| uia_err("CUIAutomation", e))?;
                let cache = uia
                    .CreateCacheRequest()
                    .map_err(|e| uia_err("cache request", e))?;
                for id in property::CACHED {
                    cache
                        .AddProperty(UIA_PROPERTY_ID(id))
                        .map_err(|e| uia_err("cache property", e))?;
                }
                for id in property::DIALOG {
                    // Older Windows versions may reject `IsDialog`; ignore unsupported IDs.
                    let _ = cache.AddProperty(UIA_PROPERTY_ID(id));
                }
                for (pattern, prop) in [
                    (UIA_TogglePatternId, UIA_ToggleToggleStatePropertyId),
                    (
                        UIA_SelectionItemPatternId,
                        UIA_SelectionItemIsSelectedPropertyId,
                    ),
                    (
                        UIA_ExpandCollapsePatternId,
                        UIA_ExpandCollapseExpandCollapseStatePropertyId,
                    ),
                ] {
                    let _ = cache
                        .AddPattern(pattern)
                        .and_then(|_| cache.AddProperty(prop));
                }
                cache
                    .SetTreeScope(TreeScope_Subtree)
                    .map_err(|e| uia_err("tree scope", e))?;
                let filter = uia
                    .ControlViewCondition()
                    .map_err(|e| uia_err("control view", e))?;
                cache
                    .SetTreeFilter(&filter)
                    .map_err(|e| uia_err("tree filter", e))?;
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
            // SAFETY: all cached reads come from the cache built by `self.cache`.
            unsafe {
                let control_type = el.CachedControlType().map(|c| c.0).unwrap_or(0);
                let mut out = UiaElement {
                    handle: self.store.len(),
                    runtime_id: crate::uia_worker::runtime_id(el).unwrap_or_default(),
                    control_type,
                    name: if is_password {
                        String::new()
                    } else {
                        el.CachedName().map(|s| s.to_string()).unwrap_or_default()
                    },
                    automation_id: if is_password {
                        String::new()
                    } else {
                        el.CachedAutomationId()
                            .map(|s| s.to_string())
                            .unwrap_or_default()
                    },
                    help_text: if is_password {
                        String::new()
                    } else {
                        el.CachedHelpText()
                            .map(|s| s.to_string())
                            .unwrap_or_default()
                    },
                    is_enabled: el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(false),
                    is_password,
                    is_selected: if !is_password && !under_password {
                        el.GetCachedPatternAs::<IUIAutomationSelectionItemPattern>(
                            UIA_SelectionItemPatternId,
                        )
                        .and_then(|p| p.CachedIsSelected())
                        .ok()
                        .map(|v| v.as_bool())
                    } else {
                        None
                    },
                    is_checked: if !is_password && !under_password {
                        el.GetCachedPatternAs::<IUIAutomationTogglePattern>(UIA_TogglePatternId)
                            .and_then(|p| p.CachedToggleState())
                            .ok()
                            .and_then(toggle_to_bool)
                    } else {
                        None
                    },
                    is_expanded: if !is_password && !under_password {
                        el.GetCachedPatternAs::<IUIAutomationExpandCollapsePattern>(
                            UIA_ExpandCollapsePatternId,
                        )
                        .and_then(|p| p.CachedExpandCollapseState())
                        .ok()
                        .and_then(expand_to_bool)
                    } else {
                        None
                    },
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
                if reads_value(control_type, is_password, under_password)
                    && let Ok(p) =
                        el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    && let Ok(v) = p.CurrentValue()
                {
                    out.value = Some(clip_value(&v.to_string()));
                }
                out
            }
        }

        fn map_rects(e: &mut UiaElement, region: [f64; 4], frame: [u32; 2]) {
            let r = e.rect;
            e.rect = frame_rect(
                [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64],
                region,
                frame,
            );
            for c in &mut e.children {
                Self::map_rects(c, region, frame);
            }
        }

        pub(super) fn read_window(
            &mut self,
            hwnd: isize,
            focus_hwnd: isize,
            region: [f64; 4],
            frame: [u32; 2],
            budget: &mut Budget,
        ) -> Option<UiaElement> {
            let h = HWND(hwnd as *mut std::ffi::c_void);
            // SAFETY: `ElementFromHandleBuildCache` reads the window subtree with `self.cache`.
            let root = unsafe { self.uia.ElementFromHandleBuildCache(h, &self.cache) }.ok()?;
            let root = CachedElement(root, focus_hwnd);
            let mut read = |e: &CachedElement, under_password| self.read(e, under_password);
            let mut elem = read_subtree(&root, false, 0, None, budget, &mut read)?;
            if region[2] > 0.0 && region[3] > 0.0 && frame[0] > 0 && frame[1] > 0 {
                Self::map_rects(&mut elem, region, frame);
            }
            mark_focus_window(&mut elem, focus_hwnd);
            Some(elem)
        }

        fn query_patterns(e: &IUIAutomationElement) -> Patterns {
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

        pub(super) fn execute_act(
            &self,
            mut found: UiaElement,
            action: &AxAction,
            background: bool,
        ) -> Result<&'static str, WinError> {
            let live = self
                .store
                .get(found.handle)
                .ok_or_else(|| WinError::Os("stale_target".into()))?
                .clone();
            found.patterns = Self::query_patterns(&live);
            let current = if matches!(action, AxAction::Insert(_)) && !found.is_password {
                // SAFETY: `ValuePattern` on a live, non-password element of the bound target.
                unsafe {
                    let p = live
                        .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                        .ok();
                    if let Some(p) = &p
                        && p.CurrentIsReadOnly().map(|b| b.as_bool()).unwrap_or(true)
                    {
                        return Err(WinError::Os("bad_command: the field is read-only".into()));
                    }
                    p.and_then(|p| p.CurrentValue().ok()).map(|v| v.to_string())
                }
            } else {
                None
            };
            let act =
                plan_act(&found, action, current.as_deref(), background).map_err(WinError::Os)?;
            // SAFETY: pattern action on the live element chosen by `plan_act`.
            unsafe {
                match &act {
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
            .map_err(|e| uia_err("act", e))?;
            Ok(act.via())
        }
    }
}

/// Stateful Windows UIA reader and pattern-based actor scoped to a bound target.
pub struct WinAx {
    background: bool,
    last: Vec<UiaElement>,
    #[cfg(windows)]
    com: win_com::WinAxCom,
}

impl WinAx {
    /// Initializes a UI Automation client and cache request (`ControlViewCondition`, subtree).
    /// Fails on non-Windows hosts with [`WinError::Os`].
    pub fn new(background: bool) -> Result<Self, WinError> {
        #[cfg(windows)]
        {
            Ok(Self {
                background,
                last: Vec::new(),
                com: win_com::WinAxCom::new()?,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = background;
            Err(WinError::Os(
                "Windows UI Automation requires Windows".into(),
            ))
        }
    }

    pub fn is_background(&self) -> bool {
        self.background
    }

    pub fn last_elements(&self) -> &[UiaElement] {
        &self.last
    }

    pub fn clear(&mut self) {
        self.last.clear();
        #[cfg(windows)]
        self.com.clear();
    }

    /// Reads the cached UIA subtrees for `hwnds` belonging to `target`, sharing a single
    /// [`Budget`] across all windows, mapping screen coordinates into `frame` pixels, and
    /// returning normalized [`AxNode`] roots.
    pub fn read_windows(
        &mut self,
        target: TargetBinding,
        hwnds: &[isize],
        focus_hwnd: isize,
        region: [f64; 4],
        frame: [u32; 2],
        start_time: &dyn Fn(u32) -> Option<u64>,
    ) -> Result<Vec<AxNode>, WinError> {
        self.clear();
        if start_time(target.pid) != Some(target.start_time) {
            return Err(WinError::Os("uia: the target app exited".into()));
        }
        #[cfg(windows)]
        {
            let mut budget = Budget::default();
            for &hwnd in hwnds {
                if budget.spent() {
                    break;
                }
                if let Some(elem) =
                    self.com
                        .read_window(hwnd, focus_hwnd, region, frame, &mut budget)
                {
                    self.last.push(elem);
                }
            }
            Ok(self.last.iter().map(|e| to_ax(e, start_time)).collect())
        }
        #[cfg(not(windows))]
        {
            let _ = (hwnds, focus_hwnd, region, frame);
            Err(WinError::Os(
                "Windows UI Automation requires Windows".into(),
            ))
        }
    }

    /// Executes an [`AxAction`] against an [`AxElement`] located in the most recent read
    /// without moving the mouse cursor. Returns `observed.via` (`"ax-press"`, `"ax-focus"`,
    /// or `"ax-value"`).
    pub fn act(
        &self,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
        start_time: &dyn Fn(u32) -> Option<u64>,
    ) -> Result<&'static str, WinError> {
        let found = locate(&self.last, element, start_time, target)
            .ok_or_else(|| WinError::Os("stale_target".into()))?
            .clone();
        #[cfg(windows)]
        {
            self.com.execute_act(found, action, self.background)
        }
        #[cfg(not(windows))]
        {
            let _ = (found, action);
            Err(WinError::Os(
                "Windows UI Automation requires Windows".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const APP: TargetBinding = TargetBinding {
        pid: 10,
        start_time: 99,
    };

    #[test]
    fn a_document_is_not_a_text_field() {
        assert_eq!(role(control::DOCUMENT), "document");
        assert_eq!(role(control::EDIT), "field");
    }

    #[test]
    fn maps_controls_lists_password_fields_by_role_and_frame_only_and_never_other_processes() {
        let el = |control_type, name: &str, pid, rect| UiaElement {
            control_type,
            name: name.into(),
            is_enabled: true,
            process_id: pid,
            rect,
            ..Default::default()
        };
        let mut pw = el(control::EDIT, "Password", 10, [0, 40, 100, 20]);
        pw.is_password = true;
        pw.value = Some("hunter2".into());
        let mut window = el(control::WINDOW, "Sign in", 10, [0, 0, 400, 300]);
        window.children = vec![
            el(control::EDIT, "User", 10, [0, 10, 100, 20]),
            pw,
            el(control::BUTTON, "OK", 10, [0, 80, 50, 20]),
            el(control::BUTTON, "Injected", 11, [0, 120, 50, 20]),
        ];
        let start = |pid: u32| Some(if pid == 10 { 99 } else { 1 });
        let node = to_ax(&window, &start);
        assert_eq!(node.children[1].value, None);
        let (table, _) = element_table(&[node], APP, [400, 300]);
        let names: Vec<_> = table
            .iter()
            .map(|e| (e.role.as_str(), e.title.clone()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("field", Some("User".to_string())),
                ("password", None),
                ("button", Some("OK".to_string()))
            ]
        );
        assert_eq!(
            (table[1].x, table[1].y, table[1].w, table[1].h),
            (0, 40, 100, 20)
        );
        let listed = format!("{table:?}");
        assert!(
            !listed.contains("hunter2") && !listed.contains("Password"),
            "{listed}"
        );
        assert_eq!(role(control::SPLIT_BUTTON), "button");
        assert_eq!(role(12345), "group");
    }

    #[test]
    fn a_button_in_a_dialog_carries_its_text() {
        let start = |pid: u32| (pid == 10).then_some(99);
        let el = |control_type, name: &str, rect| UiaElement {
            control_type,
            name: name.into(),
            is_enabled: true,
            process_id: 10,
            rect,
            ..Default::default()
        };
        type Mark = fn(&mut UiaElement);
        let dialogs: [(&str, Mark); 4] = [
            ("IsDialog", |d| d.is_dialog = true),
            ("modal window", |d| d.is_modal = true),
            ("Win32 dialog box", |d| d.class_name = DIALOG_CLASS.into()),
            ("pane with IsDialog (a web dialog)", |d| {
                d.control_type = control::PANE;
                d.is_dialog = true;
            }),
        ];
        for (what, mark) in dialogs {
            let mut d = el(control::WINDOW, "Delete report?", [50, 50, 300, 200]);
            mark(&mut d);
            d.children = vec![
                el(control::TEXT, "This cannot be undone.", [60, 60, 200, 20]),
                el(control::BUTTON, "OK", [60, 150, 50, 20]),
            ];
            let mut main = el(control::WINDOW, "Reports", [0, 0, 400, 300]);
            main.children = vec![el(control::BUTTON, "New", [10, 10, 50, 20]), d];
            let (table, _) = element_table(&[to_ax(&main, &start)], APP, [400, 300]);
            let dialog = |t: &str| {
                table
                    .iter()
                    .find(|e| e.title.as_deref() == Some(t))
                    .unwrap()
                    .dialog
                    .clone()
            };
            assert_eq!(
                dialog("OK").as_deref(),
                Some("Delete report? This cannot be undone."),
                "{what}"
            );
            assert_eq!(dialog("New"), None, "{what}: outside the dialog");
            let new_el = table
                .iter()
                .find(|e| e.title.as_deref() == Some("New"))
                .unwrap();
            assert!(
                serde_json::to_value(new_el)
                    .unwrap()
                    .get("dialog")
                    .is_none()
            );
        }
        let mut pane = el(control::PANE, "x", [0, 0, 1, 1]);
        pane.class_name = DIALOG_CLASS.into();
        assert!(!is_dialog(&el(control::WINDOW, "Reports", [0, 0, 1, 1])) && !is_dialog(&pane));
    }

    #[test]
    fn rects_map_into_the_frame() {
        assert_eq!(
            frame_rect(
                [300.0, 200.0, 100.0, 40.0],
                [100.0, 100.0, 2560.0, 1600.0],
                [1280, 800]
            ),
            [100, 50, 50, 20]
        );
        assert_eq!(
            frame_rect([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 100.0, 100.0], [100, 100]),
            [0, 0, 10, 10]
        );
    }

    fn fixture() -> (UiaElement, TargetBinding) {
        let mut field = UiaElement {
            handle: 1,
            runtime_id: vec![1, 10],
            control_type: control::EDIT,
            name: "Name".into(),
            is_enabled: true,
            process_id: 10,
            rect: [10, 20, 200, 24],
            ..Default::default()
        };
        field.patterns.value = true;
        let mut button = UiaElement {
            handle: 2,
            runtime_id: vec![2, 10],
            control_type: control::BUTTON,
            name: "Press me".into(),
            is_enabled: true,
            process_id: 10,
            rect: [10, 100, 90, 30],
            ..Default::default()
        };
        button.patterns.invoke = true;
        let mut pw = UiaElement {
            handle: 3,
            runtime_id: vec![3, 10],
            control_type: control::EDIT,
            name: "Press me".into(),
            is_password: true,
            is_enabled: true,
            process_id: 10,
            rect: [10, 100, 90, 30],
            ..Default::default()
        };
        pw.patterns = Patterns {
            invoke: true,
            value: true,
            ..Default::default()
        };
        let window = UiaElement {
            handle: 0,
            control_type: control::WINDOW,
            name: "Fixture".into(),
            is_enabled: true,
            process_id: 10,
            rect: [0, 0, 400, 300],
            children: vec![pw, field, button],
            ..Default::default()
        };
        (window, APP)
    }

    #[test]
    fn locate_finds_the_table_element_and_never_a_password_field() {
        let (window, me) = fixture();
        let start = |pid: u32| (pid == 10).then_some(99);
        let (table, _) = element_table(&[to_ax(&window, &start)], me, [400, 300]);
        let button = table.iter().find(|e| e.role == "button").unwrap();
        assert_eq!(
            locate(std::slice::from_ref(&window), button, &start, me)
                .unwrap()
                .handle,
            2
        );
        let mut moved = button.clone();
        moved.y += 5;
        assert!(locate(std::slice::from_ref(&window), &moved, &start, me).is_none());
        let reused = TargetBinding {
            pid: 10,
            start_time: 1,
        };
        assert!(
            locate(std::slice::from_ref(&window), button, &start, reused).is_none(),
            "pid reused"
        );
        let pw = table.iter().find(|e| e.role == "password").unwrap();
        assert_eq!(pw.title, None);
        assert_eq!(
            locate(std::slice::from_ref(&window), pw, &start, me)
                .unwrap()
                .handle,
            3
        );
    }

    #[test]
    fn the_focus_window_marks_a_password_edit_focused() {
        let (mut window, me) = fixture();
        window.children[0].native_window = 0x1234;
        window.children[1].native_window = 0x5678;
        let start = |pid: u32| (pid == 10).then_some(99);
        let typing_secure = |w: &UiaElement| types_into_secure(&[to_ax(w, &start)], me, None);
        assert!(!typing_secure(&window));
        let mut plain = window.clone();
        mark_focus_window(&mut plain, 0x5678);
        assert!(!typing_secure(&plain), "the Name field has focus");
        assert!(!plain.children[1].has_keyboard_focus);
        assert_eq!(focused_element(&[to_ax(&plain, &start)], me), None);
        mark_focus_window(&mut window, 0x1234);
        assert!(window.children[0].has_keyboard_focus);
        assert!(
            typing_secure(&window),
            "the password edit is the focus window"
        );
        mark_focus_window(&mut window, 0);
        let mut fg = fixture().0;
        fg.children[0].has_keyboard_focus = true;
        assert!(typing_secure(&fg));
    }

    #[test]
    fn actions_pick_a_pattern_without_the_pointer() {
        let (window, _) = fixture();
        let [pw, field, button] = [
            &window.children[0],
            &window.children[1],
            &window.children[2],
        ];
        assert_eq!(
            plan_act(button, &AxAction::Press, None, false).unwrap(),
            UiaAct::Invoke
        );
        assert_eq!(
            plan_act(button, &AxAction::Focus, None, false)
                .unwrap()
                .via(),
            "ax-focus"
        );
        assert!(plan_act(button, &AxAction::Insert("x".into()), None, false).is_err());
        assert_eq!(
            plan_act(field, &AxAction::Press, None, false).unwrap(),
            UiaAct::Focus
        );
        let insert = AxAction::Insert("lo".into());
        let set = plan_act(field, &insert, Some("hel"), false).unwrap();
        assert_eq!(
            (set.via(), set),
            ("ax-value", UiaAct::SetValue("hello".into()))
        );
        let empty = plan_act(field, &insert, Some(""), false).unwrap();
        assert_eq!(empty, UiaAct::SetValue("lo".into()));
        assert!(plan_act(field, &insert, None, false).is_err());
        assert!(plan_act(pw, &AxAction::Insert("secret".into()), Some(""), false).is_err());
        assert_eq!(
            plan_act(pw, &AxAction::Press, None, false).unwrap(),
            UiaAct::Focus
        );
        assert_eq!(
            plan_act(pw, &AxAction::Focus, None, false).unwrap(),
            UiaAct::Focus
        );
        for a in [
            AxAction::Press,
            AxAction::Focus,
            AxAction::Insert("secret".into()),
        ] {
            assert_eq!(
                plan_act(pw, &a, Some(""), true).unwrap_err(),
                SECURE_BACKGROUND_FOCUS
            );
        }
        let mut check = UiaElement {
            control_type: control::CHECK_BOX,
            ..Default::default()
        };
        check.patterns.toggle = true;
        assert_eq!(
            plan_act(&check, &AxAction::Press, None, false).unwrap(),
            UiaAct::Toggle
        );
        let text = UiaElement {
            control_type: control::TEXT,
            ..Default::default()
        };
        assert!(plan_act(&text, &AxAction::Press, None, false).is_err());
    }

    #[test]
    fn default_action_is_the_last_press_fallback_and_never_for_passwords() {
        let mut legacy = UiaElement {
            control_type: control::BUTTON,
            ..Default::default()
        };
        legacy.patterns.default_action = true;
        let act = plan_act(&legacy, &AxAction::Press, None, false).unwrap();
        assert_eq!((act.via(), act), ("ax-press", UiaAct::DefaultAction));
        legacy.patterns.invoke = true;
        assert_eq!(
            plan_act(&legacy, &AxAction::Press, None, false).unwrap(),
            UiaAct::Invoke
        );
        let mut field = UiaElement {
            control_type: control::EDIT,
            ..Default::default()
        };
        field.patterns.default_action = true;
        assert_eq!(
            plan_act(&field, &AxAction::Press, None, false).unwrap(),
            UiaAct::Focus
        );
        let mut pw = UiaElement {
            control_type: control::EDIT,
            is_password: true,
            ..Default::default()
        };
        pw.patterns.default_action = true;
        assert_eq!(
            plan_act(&pw, &AxAction::Press, None, false).unwrap(),
            UiaAct::Focus,
            "focus only"
        );
        let mut other = UiaElement {
            control_type: control::BUTTON,
            ..Default::default()
        };
        other.patterns.default_action = true;
        assert!(plan_act(&other, &AxAction::Insert("x".into()), None, false).is_err());
    }

    #[test]
    fn values_are_read_for_plain_fields_only() {
        assert!(reads_value(control::EDIT, false, false));
        assert!(!reads_value(control::EDIT, true, false), "password field");
        assert!(
            !reads_value(control::EDIT, false, true),
            "under a password field"
        );
        assert!(!reads_value(control::BUTTON, false, false));
        assert!(
            !reads_value(control::DOCUMENT, false, false),
            "documents can be huge"
        );
        assert_eq!(clip_value(&"x".repeat(500)).len(), MAX_VALUE_CHARS);
        assert!(
            !property::CACHED.contains(&30045) && !property::DIALOG.contains(&30045),
            "the value is never in the cache request"
        );
    }

    #[test]
    fn background_refuses_focus_stealing_actions() {
        let button = UiaElement {
            control_type: control::BUTTON,
            patterns: Patterns {
                invoke: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let field = UiaElement {
            control_type: control::EDIT,
            patterns: Patterns {
                value: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let err = plan_act(&button, &AxAction::Focus, None, true).unwrap_err();
        assert!(err.starts_with("background_focus"), "{err}");
        let err = plan_act(&field, &AxAction::Press, None, true).unwrap_err();
        assert!(err.starts_with("background_focus"), "{err}");
        assert_eq!(
            plan_act(&button, &AxAction::Press, None, true).unwrap(),
            UiaAct::Invoke
        );
        assert!(matches!(
            plan_act(&field, &AxAction::Insert("x".into()), Some(""), true).unwrap(),
            UiaAct::SetValue(_)
        ));
        assert_eq!(
            plan_act(&button, &AxAction::Focus, None, false).unwrap(),
            UiaAct::Focus
        );
    }

    /// A cached element as its provider reports it, for `read_subtree`.
    #[derive(Default)]
    struct Fake {
        control_type: i32,
        name: String,
        offscreen: Option<bool>,
        password: bool,
        focused: bool,
        rect: [i64; 4],
        children: Vec<Fake>,
    }

    impl Cached for &Fake {
        fn is_offscreen(&self) -> Option<bool> {
            self.offscreen
        }
        fn is_password(&self) -> bool {
            self.password
        }
        fn has_focus(&self) -> bool {
            self.focused
        }
        fn rect(&self) -> [i64; 4] {
            self.rect
        }
        fn children(&self) -> impl Iterator<Item = Self> {
            self.children.iter()
        }
    }

    fn fake(control_type: i32, name: &str, rect: [i64; 4], children: Vec<Fake>) -> Fake {
        Fake {
            control_type,
            name: name.into(),
            offscreen: Some(false),
            rect,
            children,
            ..Default::default()
        }
    }

    fn out(mut e: Fake) -> Fake {
        e.offscreen = Some(true);
        e.children = e.children.into_iter().map(out).collect();
        e
    }

    fn read_fake(root: &Fake) -> (UiaElement, Budget, Vec<String>) {
        let (mut budget, mut under) = (Budget::default(), Vec::new());
        let e = read_subtree(
            &root,
            false,
            0,
            None,
            &mut budget,
            &mut |e: &&Fake, under_password| {
                if under_password {
                    under.push(e.name.clone());
                }
                UiaElement {
                    control_type: e.control_type,
                    name: e.name.clone(),
                    is_enabled: true,
                    is_password: e.password,
                    has_keyboard_focus: e.focused,
                    process_id: 10,
                    rect: e.rect,
                    ..Default::default()
                }
            },
        )
        .expect("a window's root is always kept");
        (e, budget, under)
    }

    fn kept(e: &UiaElement) -> Vec<(&str, bool)> {
        e.children
            .iter()
            .map(|c| (c.name.as_str(), c.offscreen))
            .collect()
    }

    fn listed(e: &UiaElement, frame: [u32; 2]) -> Vec<String> {
        let (table, _) = element_table(&[to_ax(e, &|_| Some(99))], APP, frame);
        table
            .iter()
            .map(|e| format!("{} {}", e.role, e.title.as_deref().unwrap_or_default()))
            .collect()
    }

    #[test]
    fn what_is_scrolled_or_collapsed_out_of_view_is_not_listed() {
        let options = fake(
            control::LIST,
            "Country",
            [120, 424, 200, 40],
            vec![
                fake(control::LIST_ITEM, "Albania", [120, 424, 200, 20], vec![]),
                fake(control::LIST_ITEM, "Belgium", [120, 444, 200, 20], vec![]),
            ],
        );
        let window = fake(
            control::WINDOW,
            "Example - Browser",
            [0, 0, 1280, 800],
            vec![
                fake(
                    control::TOOL_BAR,
                    "Toolbar",
                    [0, 30, 1280, 60],
                    vec![
                        fake(control::BUTTON, "Back", [8, 40, 32, 32], vec![]),
                        fake(
                            control::EDIT,
                            "Address and search bar",
                            [100, 40, 900, 32],
                            vec![],
                        ),
                    ],
                ),
                fake(
                    control::DOCUMENT,
                    "Example",
                    [0, 90, 1280, 710],
                    vec![
                        out(fake(
                            control::HYPERLINK,
                            "Pricing",
                            [120, 50, 80, 20],
                            vec![],
                        )),
                        fake(control::HYPERLINK, "Docs", [120, 300, 60, 20], vec![]),
                        fake(
                            control::COMBO_BOX,
                            "Country",
                            [120, 400, 200, 24],
                            vec![out(options)],
                        ),
                        fake(control::BUTTON, "Send", [120, 430, 80, 30], vec![]),
                    ],
                ),
            ],
        );
        let (e, budget, _) = read_fake(&window);
        assert_eq!(
            listed(&e, [1280, 800]),
            [
                "button Back",
                "field Address and search bar",
                "document Example",
                "link Docs",
                "combobox Country",
                "button Send"
            ]
        );
        assert_eq!(budget, Budget { kept: 8, seen: 12 });
    }

    #[test]
    fn a_long_list_scrolled_to_its_end_still_lists_what_is_in_view() {
        let rows = (0..4000i64)
            .map(|i| {
                let (name, rect) = (format!("Row {i}"), [20, 100 + (i - 3990) * 20, 300, 20]);
                let row = fake(
                    control::LIST_ITEM,
                    &name,
                    rect,
                    vec![fake(control::TEXT, &name, rect, vec![])],
                );
                if i < 3990 { out(row) } else { row }
            })
            .collect();
        let window = fake(
            control::WINDOW,
            "Picker",
            [0, 0, 1280, 800],
            vec![
                fake(control::LIST, "Items", [20, 100, 300, 200], rows),
                fake(control::BUTTON, "OK", [1100, 740, 80, 30], vec![]),
            ],
        );
        let (e, budget, _) = read_fake(&window);
        let rows = listed(&e, [1280, 800]);
        let shown: Vec<_> = rows.iter().filter(|r| r.starts_with("row ")).collect();
        assert_eq!(
            (shown.len(), shown[0].as_str(), shown[9].as_str()),
            (10, "row Row 3990", "row Row 3999")
        );
        assert!(rows.iter().any(|r| r == "button OK"), "{rows:?}");
        assert_eq!(
            budget,
            Budget {
                kept: 23,
                seen: 8003
            }
        );
    }

    #[test]
    fn an_element_out_of_view_is_kept_for_what_is_in_view_under_it() {
        let header = Fake {
            offscreen: Some(true),
            ..fake(
                control::GROUP,
                "Header",
                [0, -200, 1280, 120],
                vec![
                    out(fake(
                        control::HYPERLINK,
                        "Old news",
                        [20, -150, 80, 20],
                        vec![],
                    )),
                    fake(
                        control::TOOL_BAR,
                        "Pinned bar",
                        [0, 90, 1280, 40],
                        vec![fake(control::HYPERLINK, "Home", [20, 100, 60, 20], vec![])],
                    ),
                ],
            )
        };
        let footer = fake(
            control::GROUP,
            "Footer",
            [0, 2000, 1280, 120],
            vec![fake(
                control::HYPERLINK,
                "Contact",
                [20, 2040, 80, 20],
                vec![],
            )],
        );
        let window = fake(
            control::WINDOW,
            "Example - Browser",
            [0, 0, 1280, 800],
            vec![fake(
                control::DOCUMENT,
                "Example",
                [0, 90, 1280, 710],
                vec![header, out(footer)],
            )],
        );
        let (e, budget, _) = read_fake(&window);
        let page = &e.children[0];
        assert_eq!(kept(page), [("Header", true), ("Footer", true)]);
        assert_eq!(
            kept(&page.children[0]),
            [("Old news", true), ("Pinned bar", false)]
        );
        assert_eq!(kept(&page.children[0].children[1]), [("Home", false)]);
        assert_eq!(listed(&e, [1280, 800]), ["document Example", "link Home"]);
        assert_eq!(budget, Budget { kept: 4, seen: 8 });
    }

    #[test]
    fn an_element_called_offscreen_is_out_of_view_only_when_its_box_agrees() {
        let checkbox = |name: &str, rect| out(fake(control::CHECK_BOX, name, rect, vec![]));
        let menu = fake(
            control::LIST,
            "Products",
            [100, 130, 200, 300],
            vec![
                fake(control::HYPERLINK, "Tables", [100, 130, 200, 30], vec![]),
                out(fake(
                    control::CHECK_BOX,
                    "Only new",
                    [100, 160, 200, 30],
                    vec![],
                )),
                out(fake(
                    control::HYPERLINK,
                    "Scrolled away",
                    [100, 60, 200, 30],
                    vec![],
                )),
            ],
        );
        let page = fake(
            control::DOCUMENT,
            "Example",
            [0, 90, 1280, 710],
            vec![
                fake(
                    control::MENU_ITEM,
                    "Products",
                    [100, 100, 80, 30],
                    vec![menu],
                ),
                fake(
                    control::GROUP,
                    "Dark mode",
                    [400, 300, 60, 34],
                    vec![checkbox("Dark mode", [400, 300, 60, 34])],
                ),
                out(fake(
                    control::GROUP,
                    "Compact",
                    [400, -300, 60, 34],
                    vec![checkbox("Compact", [400, -300, 60, 34])],
                )),
                out(fake(
                    control::HYPERLINK,
                    "Clipped",
                    [120, 90, 80, 1],
                    vec![],
                )),
            ],
        );
        let (e, budget, _) = read_fake(&fake(
            control::WINDOW,
            "Example - Browser",
            [0, 0, 1280, 800],
            vec![page],
        ));
        assert_eq!(
            listed(&e, [1280, 800]),
            [
                "document Example",
                "menuitem Products",
                "link Tables",
                "checkbox Only new",
                "checkbox Dark mode"
            ]
        );
        assert_eq!(budget, Budget { kept: 8, seen: 12 });
    }

    #[test]
    fn a_root_and_an_element_that_cannot_say_are_read_as_before() {
        let buttons = vec![
            Fake {
                offscreen: None,
                ..fake(control::BUTTON, "Cannot say", [10, 10, 80, 30], vec![])
            },
            fake(control::BUTTON, "Shown", [10, 50, 80, 30], vec![]),
            out(fake(
                control::BUTTON,
                "Scrolled away",
                [10, -40, 80, 30],
                vec![],
            )),
        ];
        let window = Fake {
            offscreen: Some(true),
            ..fake(control::WINDOW, "Window", [0, 0, 400, 300], buttons)
        };
        let (e, budget, _) = read_fake(&window);
        assert_eq!(
            listed(&e, [400, 300]),
            ["button Cannot say", "button Shown"]
        );
        assert_eq!(budget, Budget { kept: 3, seen: 4 });
        for (window_rect, button_rect) in [
            ([0, 0, 400, 300], [10, -40, 80, 30]),
            ([0, 0, 0, 0], [10, 0, 80, 1]),
        ] {
            let away = fake(control::BUTTON, "Scrolled away", button_rect, vec![]);
            let (e, budget, _) = read_fake(&out(fake(
                control::WINDOW,
                "Window",
                window_rect,
                vec![away],
            )));
            assert_eq!(kept(&e), [("Scrolled away", true)], "for the gate only");
            assert!(listed(&e, [400, 300]).is_empty());
            assert_eq!(budget, Budget { kept: 1, seen: 2 });
        }
    }

    #[test]
    fn what_is_under_a_password_field_is_still_told_so() {
        let vault = Fake {
            password: true,
            offscreen: Some(true),
            ..fake(
                control::GROUP,
                "Vault",
                [0, 0, 0, 0],
                vec![fake(
                    control::EDIT,
                    "Pin",
                    [10, 10, 80, 30],
                    vec![fake(control::TEXT, "Hint", [10, 10, 80, 30], vec![])],
                )],
            )
        };
        let window = fake(
            control::WINDOW,
            "Window",
            [0, 0, 400, 300],
            vec![vault, fake(control::EDIT, "Name", [10, 50, 80, 30], vec![])],
        );
        let (e, _, under) = read_fake(&window);
        assert_eq!(under, ["Hint", "Pin"]);
        assert_eq!(listed(&e, [400, 300]), ["field Name"]);
    }

    #[test]
    fn a_read_ends_at_what_it_keeps_or_looks_at() {
        let buttons = |n: usize, y: i64| -> Vec<Fake> {
            (0..n)
                .map(|i| {
                    fake(
                        control::BUTTON,
                        &format!("Button {i}"),
                        [0, y, 10, 10],
                        vec![],
                    )
                })
                .collect()
        };
        let wide = fake(
            control::WINDOW,
            "Wide",
            [0, 0, 10, 10],
            buttons(MAX_NODES + 500, 0),
        );
        let (e, budget, _) = read_fake(&wide);
        assert_eq!(e.children.len(), MAX_NODES - 1);
        assert_eq!(
            budget,
            Budget {
                kept: MAX_NODES,
                seen: MAX_NODES
            }
        );

        let mut children = buttons(MAX_NODES - 2, 0);
        children.push(Fake {
            offscreen: Some(true),
            ..fake(control::GROUP, "Scrolled", [0, -100, 10, 10], buttons(1, 0))
        });
        children.push(fake(control::BUTTON, "Last", [0, 0, 10, 10], vec![]));
        let (e, budget, _) = read_fake(&fake(control::WINDOW, "Full", [0, 0, 10, 10], children));
        assert_eq!(budget.kept, MAX_NODES);
        let last = e.children.last().unwrap();
        assert_eq!((last.name.as_str(), last.offscreen), ("Scrolled", true));
        assert_eq!(kept(last), [("Button 0", false)]);

        let mut children: Vec<Fake> = buttons(MAX_SEEN, -100).into_iter().map(out).collect();
        children.push(fake(control::BUTTON, "Last", [0, 0, 10, 10], vec![]));
        let (e, budget, _) = read_fake(&fake(control::WINDOW, "Long", [0, 0, 10, 10], children));
        assert_eq!(e.children.len(), MAX_NODES - 1);
        assert!(
            e.children
                .iter()
                .all(|c| c.offscreen && c.first_read && c.name != "Last")
        );
        assert_eq!(
            budget,
            Budget {
                kept: 1,
                seen: MAX_SEEN
            }
        );

        let mut deep = fake(control::GROUP, "Deepest", [0, 0, 10, 10], vec![]);
        for _ in 0..MAX_DEPTH + 5 {
            deep = fake(control::GROUP, "Group", [0, 0, 10, 10], vec![deep]);
        }
        assert_eq!(read_fake(&deep).1.kept, MAX_DEPTH + 1);
    }

    #[test]
    fn a_click_at_a_point_is_judged_by_what_is_shown_there() {
        let window = fake(
            control::WINDOW,
            "Files",
            [0, 0, 800, 600],
            vec![
                fake(
                    control::COMBO_BOX,
                    "Country",
                    [100, 300, 200, 24],
                    vec![out(fake(
                        control::LIST,
                        "Country",
                        [100, 324, 200, 40],
                        vec![fake(
                            control::LIST_ITEM,
                            "Albania",
                            [130, 335, 40, 15],
                            vec![],
                        )],
                    ))],
                ),
                fake(control::BUTTON, "Delete", [120, 330, 80, 30], vec![]),
            ],
        );
        let (e, _, _) = read_fake(&window);
        let (table, _) = element_table(&[to_ax(&e, &|_| Some(99))], APP, [800, 600]);
        let (x, y) = (150, 342);
        let hit = table
            .iter()
            .filter(|el| el.x <= x && x < el.x + el.w && el.y <= y && y < el.y + el.h)
            .min_by_key(|el| el.w * el.h)
            .map(|el| format!("{} {}", el.role, el.title.as_deref().unwrap_or_default()));
        assert_eq!(hit.as_deref(), Some("button Delete"));
    }

    fn scrolled_sign_in(password_focused: bool, user_focused: bool) -> Fake {
        let user = Fake {
            focused: user_focused,
            ..out(fake(
                control::EDIT,
                "Card number",
                [10, -100, 200, 24],
                vec![],
            ))
        };
        let password = Fake {
            password: true,
            focused: password_focused,
            ..out(fake(control::EDIT, "Password", [10, -60, 200, 24], vec![]))
        };
        let fields = out(fake(
            control::GROUP,
            "Fields",
            [0, -110, 400, 90],
            vec![user, password],
        ));
        fake(
            control::WINDOW,
            "Sign in",
            [0, 0, 400, 300],
            vec![fake(
                control::GROUP,
                "Form",
                [0, 0, 400, 300],
                vec![
                    fields,
                    fake(control::BUTTON, "Next", [10, 50, 80, 30], vec![]),
                ],
            )],
        )
    }

    #[test]
    fn offscreen_password_field_is_kept() {
        let pw = Fake {
            password: true,
            ..out(fake(control::EDIT, "Password", [10, -60, 200, 24], vec![]))
        };
        let window = fake(
            control::WINDOW,
            "Sign in",
            [0, 0, 400, 300],
            vec![fake(
                control::GROUP,
                "Form",
                [0, 0, 400, 300],
                vec![pw, fake(control::BUTTON, "Next", [10, 50, 80, 30], vec![])],
            )],
        );
        let (e, _, _) = read_fake(&window);
        let names: Vec<_> = e.children[0]
            .children
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert!(
            names.contains(&"Password".to_string()),
            "password field dropped: {names:?}"
        );
    }

    #[test]
    fn typing_into_a_focused_password_field_scrolled_out_of_view_still_asks() {
        let (e, _, _) = read_fake(&scrolled_sign_in(true, false));
        let fields = &e.children[0].children[0];
        assert_eq!(fields.name, "Fields");
        assert_eq!(kept(fields), [("Card number", true), ("Password", false)]);
        assert!(fields.children[1].has_keyboard_focus);
        assert!(types_into_secure(&[to_ax(&e, &|_| Some(99))], APP, None));

        let (e, _, _) = read_fake(&scrolled_sign_in(false, false));
        assert!(types_into_secure(
            &[to_ax(&e, &|_| Some(99))],
            APP,
            Some((20, -50))
        ));
        assert!(!types_into_secure(&[to_ax(&e, &|_| Some(99))], APP, None));
    }

    #[test]
    fn a_focused_control_scrolled_out_of_view_is_kept_with_its_ancestors() {
        let (e, _, _) = read_fake(&scrolled_sign_in(false, true));
        let fields = &e.children[0].children[0];
        assert_eq!(fields.name, "Fields");
        let focus: Vec<_> = fields
            .children
            .iter()
            .map(|c| (c.name.as_str(), c.has_keyboard_focus))
            .collect();
        assert_eq!(focus, [("Card number", true), ("Password", false)]);
        assert_eq!(kept(fields), [("Card number", false), ("Password", false)]);
        let ax = to_ax(&e, &|_| Some(99));
        let focused = |n: &AxNode| -> Vec<String> {
            fn walk(n: &AxNode, out: &mut Vec<String>) {
                if n.focused {
                    out.push(n.title.clone().unwrap_or_default());
                }
                n.children.iter().for_each(|c| walk(c, out));
            }
            let mut out = Vec::new();
            walk(n, &mut out);
            out
        };
        assert_eq!(focused(&ax), ["Card number"]);
        assert!(!types_into_secure(std::slice::from_ref(&ax), APP, None));
        assert!(types_into_secure(&[ax], APP, Some((20, -50))));
    }

    #[test]
    fn names_scrolled_out_of_view_still_reach_the_gate() {
        for (weak, strong) in [("Expiry date", "Card number"), ("Initials", "Signature")] {
            let window = fake(
                control::WINDOW,
                "Checkout",
                [0, 0, 400, 300],
                vec![fake(
                    control::DOCUMENT,
                    "Page",
                    [0, 100, 400, 200],
                    vec![
                        out(fake(control::EDIT, strong, [10, 40, 200, 24], vec![])),
                        fake(control::EDIT, weak, [10, 150, 200, 24], vec![]),
                    ],
                )],
            );
            let (e, _, _) = read_fake(&window);
            assert_eq!(
                listed(&e, [400, 300]),
                ["document Page", &format!("field {weak}")]
            );
            let tree = [to_ax(&e, &|_| Some(99))];
            let (table, _) = element_table(&tree, APP, [400, 300]);
            let gate = gate_table(&tree, APP, [400, 300], &table);
            let names: Vec<_> = gate
                .iter()
                .map(|r| (r.n, r.role.as_str(), r.title.as_deref()))
                .collect();
            assert_eq!(names, [(None, "field", Some(strong))], "{weak}");
        }
    }

    #[test]
    fn clickable_control_extractor_and_skystrike_ui_element_bridge() {
        let mut disabled_btn = UiaElement {
            runtime_id: vec![1, 2],
            control_type: control::BUTTON,
            name: "Disabled".into(),
            is_enabled: false,
            process_id: 10,
            rect: [10, 10, 80, 24],
            ..Default::default()
        };
        disabled_btn.patterns.invoke = true;

        let mut save_btn = UiaElement {
            runtime_id: vec![1, 3],
            control_type: control::BUTTON,
            name: "Save".into(),
            is_enabled: true,
            process_id: 10,
            rect: [10, 40, 80, 24],
            ..Default::default()
        };
        save_btn.patterns.invoke = true;

        let mut check = UiaElement {
            runtime_id: vec![1, 4],
            control_type: control::CHECK_BOX,
            name: "Remember me".into(),
            is_enabled: true,
            is_checked: Some(true),
            process_id: 10,
            rect: [10, 70, 120, 20],
            ..Default::default()
        };
        check.patterns.toggle = true;

        let label = UiaElement {
            runtime_id: vec![1, 5],
            control_type: control::TEXT,
            name: "Read only label".into(),
            is_enabled: true,
            process_id: 10,
            rect: [10, 100, 120, 20],
            ..Default::default()
        };

        let pw = UiaElement {
            runtime_id: vec![1, 6],
            control_type: control::EDIT,
            name: "Secret".into(),
            is_password: true,
            is_enabled: true,
            process_id: 10,
            rect: [10, 130, 150, 24],
            ..Default::default()
        };

        let win = UiaElement {
            control_type: control::WINDOW,
            name: "App".into(),
            is_enabled: true,
            process_id: 10,
            rect: [0, 0, 400, 300],
            children: vec![disabled_btn, save_btn, check, label, pw],
            ..Default::default()
        };

        let start = |pid: u32| (pid == 10).then_some(99);
        let ax_tree = [to_ax(&win, &start)];
        let clickable = extract_clickable_controls(&ax_tree, APP, [400, 300]);
        let clickable_titles: Vec<_> = clickable
            .iter()
            .filter_map(|e| e.title.as_deref())
            .collect();
        assert_eq!(clickable_titles, ["Save", "Remember me"]);

        let ui = to_ui_elements(&[win], APP, [400, 300], &start);
        assert_eq!(ui.len(), 5);
        assert_eq!(ui[0].name, "Save");
        assert_eq!(ui[0].bounds, [10, 40, 90, 64]);
        assert_eq!(ui[0].runtime_id, vec![1, 3]);
        assert_eq!(ui[1].name, "Remember me");
        assert_eq!(ui[1].is_checked, Some(true));
        assert_eq!(ui[1].control_type, "CheckBox");
        let pw_ui = ui.iter().find(|u| u.is_password).unwrap();
        assert_eq!(pw_ui.name, "[REDACTED]");
        assert_eq!(pw_ui.bounds, [10, 130, 160, 154]);
    }
}
