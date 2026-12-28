//! Windows UI Automation (UIA) password-field bounding-box masking.
//!
//! Pure-Rust port of Freefall's `SecureFieldMask.swift` adapted to Windows UIA
//! password controls (`UIA_IsPasswordPropertyId`, `PasswordBox`, browser
//! `Document` / `AXWebArea` controls, and Chromium/Electron accessibility tree
//! activation).
//!
//! # Security & Fail-Closed Guarantees
//! - **Bounds only, never values**: `Value.Value` is never read or cached.
//! - **The focused field fails closed**: every frame probes the focused element
//!   (system-wide in full-screen mode so password prompts in another process's
//!   panel count; scoped to the shared app in Private mode). If the element is
//!   a password field with valid finite positive bounds, those bounds are
//!   masked. If UIA is unavailable, times out, returns an error, reports an
//!   unreadable property, or returns invalid/empty bounds, the frame is **held**
//!   and not transmitted.
//! - **Web pages fail closed**: when a browser reports the web document itself
//!   as focused, the probe asks the document for its focused descendant and
//!   caret enclosing element (walking up to 3 parents so text nodes inside a
//!   password input still resolve to the field, across up to 4 nested frames).
//!   An empty page (`child_count == 0`) holds with [`HoldReason::WebPageHidden`]
//!   and requests accessibility tree activation. A page that will not report its
//!   focus holds until a bounded single-page password check ([`check_page`])
//!   finds it clean (cached for [`PAGE_TTL_SECS`] and refreshed asynchronously
//!   after [`PAGE_REFRESH_SECS`]).
//! - **Other password fields are best effort**: a bounded background scan of the
//!   foreground (or shared) app's windows refreshes at most every
//!   [`SCAN_TTL_SECS`], capped by node count ([`SCAN_MAX_NODES`]) and deadline
//!   ([`SCAN_DEADLINE_SECS`]).
//!
//! All decision logic is pure and OS-neutral (operating over [`UiaOps`],
//! [`MaskRect`], [`WindowLayerEntry`], and [`MaskHooks`]) so every error path,
//! web-focus edge case, z-order fallback check, hung-app timeout, and crash
//! ledger rule is unit-testable without a live desktop.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// UIA connection/transaction messaging timeout (ms), matching macOS `0.08 s`.
pub const MESSAGING_TIMEOUT_MS: u32 = 80;
/// Maximum wall-clock time a frame waits for the focused-element probe (`0.1 s`).
pub const FOCUS_WAIT_SECS: f64 = 0.1;
/// Refresh interval for the best-effort background window scan (`0.5 s`).
pub const SCAN_TTL_SECS: f64 = 0.5;
/// Validity window of a single-page clean check (`1.0 s`).
pub const PAGE_TTL_SECS: f64 = 1.0;
/// Age after which a clean page check is refreshed in the background (`0.5 s`).
pub const PAGE_REFRESH_SECS: f64 = 0.5;
/// Maximum age before stale page-check entries are pruned (`10.0 s`).
pub const PAGE_CACHE_PRUNE_SECS: f64 = 10.0;
/// Cache duration for UIA availability / trust check (`1.0 s`).
pub const TRUST_CACHE_SECS: f64 = 1.0;
/// Maximum UIA nodes visited during a best-effort app scan.
pub const SCAN_MAX_NODES: usize = 1500;
/// Wall-clock deadline for a best-effort app scan (`0.3 s`).
pub const SCAN_DEADLINE_SECS: f64 = 0.3;
/// Maximum UIA nodes visited when walking an opaque web page.
pub const PAGE_WALK_MAX_NODES: usize = 3000;
/// Wall-clock deadline when walking an opaque web page (`0.3 s`).
pub const PAGE_WALK_DEADLINE_SECS: f64 = 0.3;
/// Maximum text fields returned by a single-page search before reporting `Capped`.
pub const SEARCH_LIMIT: usize = 1000;
/// Maximum nested web frame depth probed before failing closed.
pub const MAX_WEB_FRAME_DEPTH: usize = 4;
/// Maximum parent hops climbed from a caret/text leaf to find a password ancestor.
pub const MAX_CARET_PARENT_HOPS: usize = 3;
/// Maximum rows retained in the on-disk crash-recovery accessibility ledger.
pub const MAX_SAVED_MANUAL_ROWS: usize = 64;
/// Retry interval (s) after a failed Chromium/Electron accessibility wake-up.
pub const MANUAL_RETRY_AFTER_SECS: f64 = 2.0;
/// Default duration (s) a continuous hold lasts before surfacing to UI/brain.
pub const HOLD_REPORT_AFTER_SECS: f64 = 2.0;
/// Default inflation margin (+4 px) applied around password bounding boxes.
pub const PASSWORD_MASK_PADDING_PX: i64 = 4;

/// Chromium-based browser executables on Windows whose web UIA trees are built
/// lazily on demand.
pub const CHROMIUM_BROWSER_EXES: &[&str] = &[
    "chrome.exe",
    "chrome_beta.exe",
    "chrome_dev.exe",
    "chrome_canary.exe",
    "chromium.exe",
    "msedge.exe",
    "msedge_beta.exe",
    "msedge_dev.exe",
    "msedge_canary.exe",
    "brave.exe",
    "arc.exe",
    "vivaldi.exe",
    "opera.exe",
    "opera_gx.exe",
];

/// Non-activating Windows shell window classes owned by `explorer.exe` that
/// never take keyboard focus for password entry.
const NON_FOCUS_EXPLORER_CLASSES: &[&str] = &[
    "shell_traywnd",
    "shell_secondarytraywnd",
    "progman",
    "workerw",
    "tasklistthumbnailwnd",
];

/// Screen-space rectangle in virtual-desktop coordinates (`x, y, width, height`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl MaskRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Constructs a [`MaskRect`] from Windows `RECT` `[left, top, right, bottom]`.
    pub fn from_ltrb(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            x: f64::from(left),
            y: f64::from(top),
            width: f64::from(right) - f64::from(left),
            height: f64::from(bottom) - f64::from(top),
        }
    }

    /// True when all coordinates are finite and both dimensions are strictly positive.
    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    pub fn min_x(&self) -> f64 {
        self.x
    }

    pub fn min_y(&self) -> f64 {
        self.y
    }

    pub fn max_x(&self) -> f64 {
        self.x + self.width
    }

    pub fn max_y(&self) -> f64 {
        self.y + self.height
    }

    pub fn to_xywh(&self) -> [f64; 4] {
        [self.x, self.y, self.width, self.height]
    }

    /// Converts a valid [`MaskRect`] into integer `[left, top, right, bottom]`
    /// coordinates compatible with `capture::redact_password_rects`.
    pub fn to_ltrb_i32(&self) -> Option<[i32; 4]> {
        if !self.is_valid() {
            return None;
        }
        let left = self
            .x
            .floor()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let top = self
            .y
            .floor()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let right = (self.x + self.width)
            .ceil()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let bottom = (self.y + self.height)
            .ceil()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        (right > left && bottom > top).then_some([left, top, right, bottom])
    }
}

/// Blacks out (`#000000`, opaque alpha `0xFF`) every valid [`MaskRect`] in a
/// packed `BGRA8888` frame buffer before encoding.
///
/// Each rectangle in virtual-desktop space is translated by `frame_origin`,
/// multiplied by `scale`, expanded by `padding_px` on all four sides, and
/// clamped to `[0, frame_width] × [0, frame_height]`. Non-finite, empty, or
/// off-frame rectangles are ignored safely. Returns `true` if at least one pixel
/// was painted black.
pub fn redact_bgra_with_masks(
    bgra: &mut [u8],
    frame_width: u32,
    frame_height: u32,
    frame_origin: [f64; 2],
    scale: f64,
    masks: &[MaskRect],
    padding_px: i64,
) -> bool {
    if frame_width == 0
        || frame_height == 0
        || masks.is_empty()
        || !scale.is_finite()
        || scale <= 0.0
        || !frame_origin[0].is_finite()
        || !frame_origin[1].is_finite()
    {
        return false;
    }
    let expected = (frame_width as usize)
        .saturating_mul(frame_height as usize)
        .saturating_mul(4);
    if bgra.len() < expected {
        return false;
    }

    let w_i64 = i64::from(frame_width);
    let h_i64 = i64::from(frame_height);
    let row_bytes = (frame_width as usize) * 4;
    let pad = padding_px.max(0);
    const BLACK_PX: [u8; 4] = [0x00, 0x00, 0x00, 0xFF];

    let mut redacted = false;
    for rect in masks {
        if !rect.is_valid() {
            continue;
        }
        let fx0 = (rect.x - frame_origin[0]) * scale;
        let fy0 = (rect.y - frame_origin[1]) * scale;
        let fx1 = (rect.x + rect.width - frame_origin[0]) * scale;
        let fy1 = (rect.y + rect.height - frame_origin[1]) * scale;
        if !(fx0.is_finite() && fy0.is_finite() && fx1.is_finite() && fy1.is_finite()) {
            continue;
        }
        let x0 = ((fx0.floor() as i64).saturating_sub(pad)).clamp(0, w_i64) as usize;
        let y0 = ((fy0.floor() as i64).saturating_sub(pad)).clamp(0, h_i64) as usize;
        let x1 = ((fx1.ceil() as i64).saturating_add(pad)).clamp(0, w_i64) as usize;
        let y1 = ((fy1.ceil() as i64).saturating_add(pad)).clamp(0, h_i64) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        redacted = true;
        for row in y0..y1 {
            let start = row * row_bytes + x0 * 4;
            let end = row * row_bytes + x1 * 4;
            for px in bgra[start..end].as_chunks_mut::<4>().0 {
                px.copy_from_slice(&BLACK_PX);
            }
        }
    }
    redacted
}

/// Decision for a single captured frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Black out these virtual-desktop rectangles before encoding, then send.
    Mask(Vec<MaskRect>),
    /// Fail closed: do not send the frame.
    Hold(HoldReason),
}

/// Why a frame was held instead of transmitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HoldReason {
    FocusedUnknown,
    NoBounds,
    NoAccess,
    WebFieldUnknown,
    WebPageTooLarge,
    WebPageHidden,
}

impl HoldReason {
    /// Wire/log string (always starts with `"frame held:"` and fits within 200 bytes).
    pub const fn reason(self) -> &'static str {
        match self {
            Self::FocusedUnknown => {
                "frame held: the focused element may be a password field and could not be checked"
            }
            Self::NoBounds => "frame held: focused password field has no bounds",
            Self::NoAccess => {
                "frame held: UI Automation is unavailable, so password fields cannot be hidden"
            }
            Self::WebFieldUnknown => {
                "frame held: the focused field in a web page could not be checked"
            }
            Self::WebPageTooLarge => {
                "frame held: the web page is too large to check for password fields"
            }
            Self::WebPageHidden => "frame held: the web page shows no content to UI Automation",
        }
    }

    /// User-facing overlay message: mentions `"a password field"` ONLY when one
    /// is actually focused (`NoBounds`), so other holds never leak false claims.
    pub const fn overlay_text(self) -> &'static str {
        match self {
            Self::NoAccess => "Allow UI Automation access to share the screen",
            Self::NoBounds => "Screen paused: a password field is focused",
            Self::FocusedUnknown => {
                "SkyStrike can't check the focused field for a password. Click into the app to continue."
            }
            Self::WebFieldUnknown => {
                "SkyStrike can't check this page for password fields. Click into the page to continue."
            }
            Self::WebPageTooLarge => {
                "This page is too large to check for password fields. Click into a field to continue."
            }
            Self::WebPageHidden => {
                "SkyStrike can't see this page's content, so it can't check it for password fields."
            }
        }
    }
}

/// Capture scope determining which process(es) are probed and scanned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskScope {
    /// Whole display: system-wide focused element decides; `front_pid` is the
    /// app covered by the best-effort background scan (and z-order fallback).
    Screen { front_pid: Option<u32> },
    /// Private mode: only the shared application (`pid`).
    App(u32),
}

impl MaskScope {
    pub const fn scan_pid(self) -> Option<u32> {
        match self {
            Self::Screen { front_pid } => front_pid,
            Self::App(pid) => Some(pid),
        }
    }
}

/// Outcome of probing the currently focused UI element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FocusedField {
    /// Nothing focused, or focused element is confirmed not a password field.
    None,
    /// Focused element is an opaque web area whose focused control could not be resolved.
    WebArea { page_id: u64 },
    /// Focused element is a web area exposing zero children to UIA.
    HiddenPage,
    /// Focused element is a password control with valid finite positive bounds.
    Secure(MaskRect),
    /// Focused element is a password control whose bounds are missing, empty, or non-finite.
    NoBounds,
    /// UIA error, timeout, or unreadable property: cannot tell (fails closed).
    Unknown,
    /// UIA / UIPI access denied (`E_ACCESSDENIED`).
    NoAccess,
}

/// Error classes returned by UIA property/tree queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiaReadError {
    /// Provider timed out or could not complete (`UIA_E_TIMEOUT`, RPC timeout).
    CannotComplete,
    /// Generic failure or `S_OK` with an unexpectedly missing value.
    Failure,
    /// Access denied / UIPI elevation barrier (`E_ACCESSDENIED`).
    AccessDenied,
    /// Element vanished during the read (`UIA_E_ELEMENTNOTAVAILABLE`).
    ElementNotAvailable,
    /// Interface or method not implemented (`E_NOTIMPL`).
    NotImplemented,
    /// Invalid argument or unexpected variant/type (`E_INVALIDARG`).
    InvalidArgument,
}

/// Raw status code before normalization into [`UiaRead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiaStatus {
    Success,
    NoValue,
    Unsupported,
    Error(UiaReadError),
}

/// Result of one UIA attribute or navigation read.
///
/// Only `NoValue` / `Unsupported` become [`UiaRead::Absent`]; every other error
/// becomes [`UiaRead::Failed`] so classification fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiaRead<T> {
    Value(T),
    Absent,
    Failed(UiaReadError),
}

impl<T> UiaRead<T> {
    /// Normalizes a raw `(status, value)` pair. `Success` with `None` is never
    /// trusted as `Absent` — it becomes `Failed(UiaReadError::Failure)`.
    pub fn from_status(status: UiaStatus, value: Option<T>) -> Self {
        match status {
            UiaStatus::Success => match value {
                Some(v) => Self::Value(v),
                None => Self::Failed(UiaReadError::Failure),
            },
            UiaStatus::NoValue | UiaStatus::Unsupported => Self::Absent,
            UiaStatus::Error(err) => Self::Failed(err),
        }
    }
}

/// Outcome of checking one opaque web page for password fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageCheck {
    /// No password field found in the entire page.
    Clean,
    /// At least one password field exists in the page.
    Found,
    /// Search limit, node cap, or deadline hit before finishing the page.
    Capped,
    /// A UIA read failed or timed out during the page check.
    Failed,
}

/// Result of a bounded best-effort scan of one application's windows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScanResult {
    pub rects: Vec<MaskRect>,
    /// True when the scan hit `max_nodes` or `deadline_secs`.
    pub capped: bool,
}

/// Returns `true` when UIA properties identify a password input control.
///
/// Checks `UIA_IsPasswordPropertyId` first, plus explicit secure-control role
/// and class names (`PasswordBox`, `AXSecureTextField`, WinUI/WPF
/// `*.PasswordBox`). Ordinary `Edit` / `Text` controls return `false`.
pub fn is_secure_control(is_password: bool, control_type: &str, class_name: &str) -> bool {
    if is_password {
        return true;
    }
    if matches!(
        control_type,
        "AXSecureTextField" | "SecureTextField" | "PasswordBox"
    ) {
        return true;
    }
    matches!(
        class_name,
        "AXSecureTextField"
            | "SecureTextField"
            | "PasswordBox"
            | "Windows.UI.Xaml.Controls.PasswordBox"
            | "Microsoft.UI.Xaml.Controls.PasswordBox"
    ) || class_name.ends_with(".PasswordBox")
}

/// Returns `true` when an element represents a browser/Electron web document
/// container whose inner focus must be resolved fail-closed.
///
/// Distinguishes Chromium/Edge/Firefox/Electron/WebView2 web documents from
/// native Win32 editors (such as Notepad's `RichEditD2DPT`, which also reports
/// `ControlType == Document` but `FrameworkId == Win32` and zero UIA children).
pub fn is_web_area(control_type: &str, framework_id: &str, class_name: &str) -> bool {
    if control_type == "AXWebArea" {
        return true;
    }
    if control_type != "Document" {
        return false;
    }
    let fw = framework_id.trim();
    if matches!(
        fw,
        "Chrome" | "Chromium" | "Gecko" | "Blink" | "WebKit" | "MicrosoftEdge" | "InternetExplorer"
    ) {
        return true;
    }
    matches!(
        class_name.trim(),
        "Chrome_RenderWidgetHostHWND"
            | "MozillaContentWindowClass"
            | "Internet Explorer_Server"
            | "WebView2"
    )
}

/// Pure focused-element classifier keeping every error class testable.
pub fn classify_focused<E, Fp, Fc, Fcl, Fb>(
    focus: UiaRead<E>,
    is_password: Fp,
    control_type: Fc,
    class_name: Fcl,
    bounds: Fb,
) -> FocusedField
where
    Fp: FnOnce(&E) -> UiaRead<bool>,
    Fc: FnOnce(&E) -> UiaRead<String>,
    Fcl: FnOnce(&E) -> UiaRead<String>,
    Fb: FnOnce(&E) -> UiaRead<MaskRect>,
{
    fn map_err(err: UiaReadError) -> FocusedField {
        match err {
            UiaReadError::AccessDenied => FocusedField::NoAccess,
            _ => FocusedField::Unknown,
        }
    }

    let element = match focus {
        UiaRead::Value(e) => e,
        UiaRead::Absent => return FocusedField::None,
        UiaRead::Failed(e) => return map_err(e),
    };

    let pw = match is_password(&element) {
        UiaRead::Value(b) => b,
        UiaRead::Absent => false,
        UiaRead::Failed(e) => return map_err(e),
    };
    let ct = match control_type(&element) {
        UiaRead::Value(s) => s,
        UiaRead::Absent => String::new(),
        UiaRead::Failed(e) => return map_err(e),
    };
    let cls = match class_name(&element) {
        UiaRead::Value(s) => s,
        UiaRead::Absent => String::new(),
        UiaRead::Failed(e) => return map_err(e),
    };

    if !is_secure_control(pw, &ct, &cls) {
        return FocusedField::None;
    }

    match bounds(&element) {
        UiaRead::Value(rect) if rect.is_valid() => FocusedField::Secure(rect),
        UiaRead::Value(_) | UiaRead::Absent => FocusedField::NoBounds,
        UiaRead::Failed(UiaReadError::AccessDenied) => FocusedField::NoAccess,
        UiaRead::Failed(_) => FocusedField::NoBounds,
    }
}

/// Abstract UIA operations used by focused probing, web-focus resolution,
/// single-page checking, and bounded tree scanning.
pub trait UiaOps<E> {
    /// System-wide focused application root element.
    fn focused_app(&mut self) -> UiaRead<E>;
    /// Whether `front_pid` owns the topmost focusable on-screen window.
    fn front_on_top(&mut self, front_pid: u32) -> bool;
    /// Whether Windows secure input / Secure Desktop / credential prompt is active.
    fn secure_input_active(&mut self) -> bool;
    /// Root UIA element for a given application `pid`.
    fn app_element(&mut self, pid: u32) -> UiaRead<E>;
    /// Configures the short messaging timeout before reading an element.
    fn set_timeout(&mut self, el: &E);
    /// Focused UI element inside `container` (an application or web area).
    fn focused_in(&mut self, container: &E) -> UiaRead<E>;
    /// Reads `UIA_IsPasswordPropertyId`.
    fn is_password(&mut self, el: &E) -> UiaRead<bool>;
    /// Reads `UIA_ControlTypePropertyId` as a canonical control type name.
    fn control_type(&mut self, el: &E) -> UiaRead<String>;
    /// Reads `UIA_FrameworkIdPropertyId`.
    fn framework_id(&mut self, el: &E) -> UiaRead<String>;
    /// Reads `UIA_ClassNamePropertyId`.
    fn class_name(&mut self, el: &E) -> UiaRead<String>;
    /// Reads `UIA_BoundingRectanglePropertyId`.
    fn bounds(&mut self, el: &E) -> UiaRead<MaskRect>;
    /// Element enclosing the caret inside a web area (`TextPattern2::GetCaretRange`).
    fn caret_element(&mut self, web_area: &E) -> UiaRead<E>;
    /// Parent element in the UIA control view tree.
    fn parent(&mut self, el: &E) -> UiaRead<E>;
    /// Number of direct children exposed by a web area.
    fn child_count(&mut self, el: &E) -> UiaRead<usize>;
    /// True when two handles refer to the same UIA element (`CompareElements`).
    fn same_element(&self, a: &E, b: &E) -> bool;
    /// Stable 64-bit identity across reads (e.g. hashed `GetRuntimeId`).
    fn element_id(&self, el: &E) -> u64;
    /// Records a web area whose focus could not be resolved, for background [`check_page`].
    fn on_opaque_page(&mut self, page: &E);
    /// Notified when an app's focused web page exposes zero children.
    fn on_empty_page(&mut self, app: &E);
    /// Direct children of `el` for bounded subtree walks.
    fn children(&mut self, el: &E) -> UiaRead<Vec<E>>;
    /// Searches a web page for text/password fields; `Absent` when unsupported.
    fn search_text_fields(&mut self, page: &E) -> UiaRead<Vec<E>>;
    /// Monotonic clock in seconds.
    fn now_secs(&mut self) -> f64;
}

/// Intermediate result of resolving focus inside a browser web area.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebFocus<E> {
    /// Concrete element (or absent/failed focus) ready for [`classify_focused`].
    Element(UiaRead<E>),
    /// Opaque web area that did not report where its focus is.
    Page(E),
    /// Web area with zero children: accessibility tree is not exposed.
    EmptyPage,
    /// A UIA read failed on the web-focus path (fails closed).
    Failed(UiaReadError),
}

fn unwrap_read<T>(read: UiaRead<T>) -> Result<Option<T>, UiaReadError> {
    match read {
        UiaRead::Value(v) => Ok(Some(v)),
        UiaRead::Absent => Ok(None),
        UiaRead::Failed(e) => Err(e),
    }
}

fn check_web_area<E>(el: &E, ops: &mut dyn UiaOps<E>) -> Result<bool, UiaReadError> {
    let ct = unwrap_read(ops.control_type(el))?.unwrap_or_default();
    if ct == "AXWebArea" {
        return Ok(true);
    }
    if ct != "Document" {
        return Ok(false);
    }
    let fw = unwrap_read(ops.framework_id(el))?.unwrap_or_default();
    let cls = unwrap_read(ops.class_name(el))?.unwrap_or_default();
    Ok(is_web_area(&ct, &fw, &cls))
}

fn check_secure<E>(el: &E, ops: &mut dyn UiaOps<E>) -> Result<bool, UiaReadError> {
    let pw = unwrap_read(ops.is_password(el))?.unwrap_or(false);
    let ct = unwrap_read(ops.control_type(el))?.unwrap_or_default();
    let cls = unwrap_read(ops.class_name(el))?.unwrap_or_default();
    Ok(is_secure_control(pw, &ct, &cls))
}

/// Climbs up to [`MAX_CARET_PARENT_HOPS`] parents from a focused/caret leaf
/// (stopping at any web area boundary) so a text leaf inside a password input
/// resolves to the password input itself.
fn climb_to_secure_ancestor<E: Clone>(el: E, ops: &mut dyn UiaOps<E>) -> Result<E, UiaReadError> {
    let mut cur = el.clone();
    for _ in 0..MAX_CARET_PARENT_HOPS {
        let Some(parent) = unwrap_read(ops.parent(&cur))? else {
            break;
        };
        ops.set_timeout(&parent);
        if check_web_area(&parent, ops)? {
            break;
        }
        if check_secure(&parent, ops)? {
            return Ok(parent);
        }
        cur = parent;
    }
    Ok(el)
}

/// Resolves focus inside a browser web area (`Document` / `AXWebArea`).
///
/// Fails closed on empty pages, any failed read (other than `Absent`), and
/// frames nested past [`MAX_WEB_FRAME_DEPTH`].
pub fn resolve_web_focus<E: Clone>(focus: UiaRead<E>, ops: &mut dyn UiaOps<E>) -> WebFocus<E> {
    let top = match &focus {
        UiaRead::Value(el) => match check_web_area(el, ops) {
            Ok(true) => el.clone(),
            Ok(false) => return WebFocus::Element(focus),
            Err(e) => return WebFocus::Failed(e),
        },
        UiaRead::Absent | UiaRead::Failed(_) => return WebFocus::Element(focus),
    };

    let mut area = top;
    for _ in 0..MAX_WEB_FRAME_DEPTH {
        match unwrap_read(ops.child_count(&area)) {
            Ok(Some(n)) if n > 0 => {}
            Ok(_) => return WebFocus::EmptyPage,
            Err(e) => return WebFocus::Failed(e),
        }

        let mut inner: Option<E> = None;
        match unwrap_read(ops.focused_in(&area)) {
            Ok(Some(f)) if !ops.same_element(&f, &area) => {
                ops.set_timeout(&f);
                match check_web_area(&f, ops) {
                    Ok(false) => match climb_to_secure_ancestor(f, ops) {
                        Ok(resolved) => return WebFocus::Element(UiaRead::Value(resolved)),
                        Err(e) => return WebFocus::Failed(e),
                    },
                    Ok(true) => inner = Some(f),
                    Err(e) => return WebFocus::Failed(e),
                }
            }
            Ok(_) => {}
            Err(e) => return WebFocus::Failed(e),
        }

        match unwrap_read(ops.caret_element(&area)) {
            Ok(Some(c)) if !ops.same_element(&c, &area) => {
                ops.set_timeout(&c);
                match check_web_area(&c, ops) {
                    Ok(false) => match climb_to_secure_ancestor(c, ops) {
                        Ok(resolved) => return WebFocus::Element(UiaRead::Value(resolved)),
                        Err(e) => return WebFocus::Failed(e),
                    },
                    Ok(true) => {}
                    Err(e) => return WebFocus::Failed(e),
                }
            }
            Ok(_) => {}
            Err(e) => return WebFocus::Failed(e),
        }

        match inner {
            Some(next) => area = next,
            None => return WebFocus::Page(area),
        }
    }

    WebFocus::Failed(UiaReadError::Failure)
}

/// Probes the focused field for `scope`, applying the fail-closed z-order
/// fallback when the system-wide focused-app read returns `CannotComplete`.
pub fn focused_field<E: Clone>(scope: MaskScope, ops: &mut dyn UiaOps<E>) -> FocusedField {
    let mut fallback = false;
    let app = match scope {
        MaskScope::Screen { front_pid } => {
            let sys = ops.focused_app();
            if matches!(sys, UiaRead::Failed(UiaReadError::CannotComplete)) {
                if let Some(front) = front_pid {
                    if ops.front_on_top(front) {
                        fallback = true;
                        ops.app_element(front)
                    } else {
                        sys
                    }
                } else {
                    sys
                }
            } else {
                sys
            }
        }
        MaskScope::App(pid) => ops.app_element(pid),
    };

    let focus = match &app {
        UiaRead::Value(a) => {
            ops.set_timeout(a);
            ops.focused_in(a)
        }
        UiaRead::Absent => UiaRead::Absent,
        UiaRead::Failed(e) => UiaRead::Failed(*e),
    };

    if fallback && matches!(focus, UiaRead::Absent) {
        return FocusedField::Unknown;
    }
    if let UiaRead::Value(ref el) = focus {
        ops.set_timeout(el);
    }

    let field = match resolve_web_focus(focus, ops) {
        WebFocus::Element(resolved) => {
            let ops_cell = std::cell::RefCell::new(&mut *ops);
            classify_focused(
                resolved,
                |e| ops_cell.borrow_mut().is_password(e),
                |e| ops_cell.borrow_mut().control_type(e),
                |e| ops_cell.borrow_mut().class_name(e),
                |e| ops_cell.borrow_mut().bounds(e),
            )
        }
        WebFocus::Page(page) => {
            ops.on_opaque_page(&page);
            FocusedField::WebArea {
                page_id: ops.element_id(&page),
            }
        }
        WebFocus::EmptyPage => {
            if let UiaRead::Value(ref a) = app {
                ops.on_empty_page(a);
            }
            FocusedField::HiddenPage
        }
        WebFocus::Failed(UiaReadError::AccessDenied) => FocusedField::NoAccess,
        WebFocus::Failed(_) => FocusedField::Unknown,
    };

    // Under fallback + active secure input (e.g. UAC / credential prompt), hold
    // unless we already identified a focused password field (or another hold).
    if fallback
        && ops.secure_input_active()
        && matches!(field, FocusedField::None | FocusedField::WebArea { .. })
    {
        return FocusedField::Unknown;
    }

    field
}

/// Checks one opaque web page for password fields.
///
/// First attempts a single UIA subtree search (`search_text_fields`). If the
/// provider does not support search (`Absent`), walks the page's subtree with a
/// hard node and time budget. Any failed read returns [`PageCheck::Failed`] and
/// never lets frames through.
pub fn check_page<E: Clone>(
    page: &E,
    ops: &mut dyn UiaOps<E>,
    max_nodes: usize,
    deadline_secs: f64,
) -> PageCheck {
    ops.set_timeout(page);

    fn element_is_secure<E>(el: &E, ops: &mut dyn UiaOps<E>) -> Option<bool> {
        ops.set_timeout(el);
        let pw = match ops.is_password(el) {
            UiaRead::Value(b) => b,
            UiaRead::Absent => false,
            UiaRead::Failed(_) => return None,
        };
        if pw {
            return Some(true);
        }
        let ct = match ops.control_type(el) {
            UiaRead::Value(s) => s,
            UiaRead::Absent => return Some(false),
            UiaRead::Failed(_) => return None,
        };
        let cls = match ops.class_name(el) {
            UiaRead::Value(s) => s,
            UiaRead::Absent => String::new(),
            UiaRead::Failed(_) => return None,
        };
        Some(is_secure_control(false, &ct, &cls))
    }

    match ops.search_text_fields(page) {
        UiaRead::Value(fields) => {
            if fields.len() >= SEARCH_LIMIT {
                return PageCheck::Capped;
            }
            for f in &fields {
                match element_is_secure(f, ops) {
                    Some(true) => return PageCheck::Found,
                    Some(false) => {}
                    None => return PageCheck::Failed,
                }
            }
            return PageCheck::Clean;
        }
        UiaRead::Failed(_) => return PageCheck::Failed,
        UiaRead::Absent => {}
    }

    let end = ops.now_secs() + deadline_secs;
    let mut stack = vec![page.clone()];
    let mut seen = 0usize;
    while let Some(el) = stack.pop() {
        if seen >= max_nodes || ops.now_secs() >= end {
            return PageCheck::Capped;
        }
        seen += 1;
        match element_is_secure(&el, ops) {
            Some(true) => return PageCheck::Found,
            Some(false) => {}
            None => return PageCheck::Failed,
        }
        match ops.children(&el) {
            UiaRead::Value(kids) => stack.extend(kids),
            UiaRead::Absent => {}
            UiaRead::Failed(_) => return PageCheck::Failed,
        }
    }
    PageCheck::Clean
}

/// Bounded best-effort scan for password controls under `roots`.
///
/// Prioritizes web areas onto the top of the DFS stack so embedded web content
/// is visited before chrome siblings. Stops at `max_nodes` or `deadline_secs`,
/// and never descends under a password control.
pub fn scan_secure_tree<E: Clone>(
    roots: Vec<E>,
    ops: &mut dyn UiaOps<E>,
    max_nodes: usize,
    deadline_secs: f64,
) -> ScanResult {
    let end = ops.now_secs() + deadline_secs;
    let mut out = ScanResult::default();
    let mut stack: Vec<(E, String, String)> = Vec::with_capacity(roots.len());
    let mut web_buf: Vec<(E, String, String)> = Vec::new();

    let mut tag_batch = |els: Vec<E>,
                         ops: &mut dyn UiaOps<E>,
                         stack: &mut Vec<(E, String, String)>,
                         capped: &mut bool| {
        stack.reserve(els.len());
        web_buf.clear();
        for el in els {
            if ops.now_secs() >= end {
                *capped = true;
                break;
            }
            ops.set_timeout(&el);
            let ct = match ops.control_type(&el) {
                UiaRead::Value(s) => s,
                _ => String::new(),
            };
            let cls = match ops.class_name(&el) {
                UiaRead::Value(s) => s,
                _ => String::new(),
            };
            let fw = if ct == "Document" {
                match ops.framework_id(&el) {
                    UiaRead::Value(s) => s,
                    _ => String::new(),
                }
            } else {
                String::new()
            };
            if is_web_area(&ct, &fw, &cls) {
                web_buf.push((el, ct, cls));
            } else {
                stack.push((el, ct, cls));
            }
        }
        // Stack is LIFO: push non-web first so web areas sit on top.
        stack.append(&mut web_buf);
    };

    tag_batch(roots, ops, &mut stack, &mut out.capped);
    let mut seen = 0usize;

    while let Some((el, ct, cls)) = stack.pop() {
        if seen >= max_nodes || ops.now_secs() >= end {
            out.capped = true;
            break;
        }
        seen += 1;
        let pw = matches!(ops.is_password(&el), UiaRead::Value(true));
        if is_secure_control(pw, &ct, &cls) {
            if let UiaRead::Value(rect) = ops.bounds(&el)
                && rect.is_valid()
            {
                out.rects.push(rect);
            }
            // Never read children of a password field.
            continue;
        }
        if let UiaRead::Value(kids) = ops.children(&el) {
            tag_batch(kids, ops, &mut stack, &mut out.capped);
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Z-order fallback safety (Windows analogue of macOS frontIsOnTop)
// ---------------------------------------------------------------------------

/// One top-level window in z-order (front to back) for [`front_is_on_top`].
#[derive(Debug, Clone, PartialEq)]
pub struct WindowLayerEntry {
    pub pid: u32,
    pub owner_name: Option<String>,
    pub class_name: String,
    pub rect: MaskRect,
    pub visible: bool,
    pub cloaked: bool,
    pub iconic: bool,
    /// Layered opacity (`0` = fully transparent, `255` = opaque).
    pub alpha: u8,
    /// `WS_EX_TOPMOST`.
    pub topmost: bool,
    /// `WS_EX_NOACTIVATE`.
    pub no_activate: bool,
}

impl WindowLayerEntry {
    pub fn new(pid: u32, class_name: impl Into<String>, rect: MaskRect) -> Self {
        Self {
            pid,
            owner_name: None,
            class_name: class_name.into(),
            rect,
            visible: true,
            cloaked: false,
            iconic: false,
            alpha: 255,
            topmost: false,
            no_activate: false,
        }
    }
}

/// Returns `true` when `path` points to `<drive>:\windows\<relative_tail>` on a
/// valid drive letter (rejecting arbitrary user paths or UNC shares).
fn is_exact_windows_binary(path: &str, relative_tail: &str) -> bool {
    let trimmed = path.trim();
    let stripped = trimmed
        .strip_prefix(r"\\?\")
        .or_else(|| trimmed.strip_prefix(r"\??\"))
        .unwrap_or(trimmed);
    let bytes = stripped.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || !matches!(bytes[2], b'\\' | b'/')
    {
        return false;
    }
    let after_drive = &bytes[3..];
    let tail = relative_tail.as_bytes();
    if after_drive.len() != 8 + tail.len()
        || !after_drive[..7].eq_ignore_ascii_case(b"windows")
        || !matches!(after_drive[7], b'\\' | b'/')
    {
        return false;
    }
    after_drive[8..]
        .iter()
        .zip(tail)
        .all(|(&a, &b)| (if a == b'/' { b'\\' } else { a }).eq_ignore_ascii_case(&b))
}

/// Returns `true` ONLY for trusted non-focus Windows shell processes running
/// from their exact `%SystemRoot%` executable with a known non-focus window
/// class (never Start Menu, Search, or arbitrary executables named `explorer.exe`).
pub fn is_system_non_focus_owner(
    owner_name: Option<&str>,
    class_name: &str,
    pid: u32,
    process_path: &dyn Fn(u32) -> Option<String>,
) -> bool {
    let cls = class_name.trim();
    let owner = owner_name.map(str::trim);
    let explorer_ok = NON_FOCUS_EXPLORER_CLASSES
        .iter()
        .any(|&c| cls.eq_ignore_ascii_case(c))
        && owner.is_none_or(|n| {
            n.eq_ignore_ascii_case("explorer.exe") || n.eq_ignore_ascii_case("explorer")
        });
    let dwm_ok =
        owner.is_none_or(|n| n.eq_ignore_ascii_case("dwm.exe") || n.eq_ignore_ascii_case("dwm"));
    if !explorer_ok && !dwm_ok {
        return false;
    }
    let Some(raw_path) = process_path(pid) else {
        return false;
    };

    if explorer_ok && is_exact_windows_binary(&raw_path, "explorer.exe") {
        return true;
    }

    if dwm_ok && is_exact_windows_binary(&raw_path, "system32\\dwm.exe") {
        return true;
    }

    false
}

/// Returns `true` for a non-activating topmost tray/status icon confined
/// strictly inside a monitor's taskbar strip (with `0.5` px slack).
///
/// Dropdowns, popups, and quick-access panels extending outside or taller than
/// the taskbar strip return `false`.
pub fn is_taskbar_tray_item(entry: &WindowLayerEntry, taskbar_strips: &[MaskRect]) -> bool {
    if !entry.topmost || !entry.no_activate || !entry.rect.is_valid() {
        return false;
    }
    const SLACK: f64 = 0.5;
    taskbar_strips.iter().any(|bar| {
        bar.is_valid()
            && entry.rect.width <= bar.width + SLACK
            && entry.rect.height <= bar.height + SLACK
            && entry.rect.min_x() >= bar.min_x() - SLACK
            && entry.rect.max_x() <= bar.max_x() + SLACK
            && entry.rect.min_y() >= bar.min_y() - SLACK
            && entry.rect.max_y() <= bar.max_y() + SLACK
    })
}

/// Computes each monitor's taskbar strip from `(monitor_rect, work_rect)` pairs
/// (corresponding to `MONITORINFO.rcMonitor` and `MONITORINFO.rcWork`).
pub fn taskbar_strips_from_monitors(monitors: &[(MaskRect, MaskRect)]) -> Vec<MaskRect> {
    let mut strips = Vec::with_capacity(monitors.len());
    for &(mon, work) in monitors {
        if !mon.is_valid() || !work.is_valid() {
            continue;
        }
        // Bottom taskbar
        let bottom_h = mon.max_y() - work.max_y();
        if bottom_h > 0.0 {
            strips.push(MaskRect::new(
                mon.min_x(),
                work.max_y(),
                mon.width,
                bottom_h,
            ));
        }
        // Top taskbar
        let top_h = work.min_y() - mon.min_y();
        if top_h > 0.0 {
            strips.push(MaskRect::new(mon.min_x(), mon.min_y(), mon.width, top_h));
        }
        // Left taskbar
        let left_w = work.min_x() - mon.min_x();
        if left_w > 0.0 {
            strips.push(MaskRect::new(mon.min_x(), mon.min_y(), left_w, mon.height));
        }
        // Right taskbar
        let right_w = mon.max_x() - work.max_x();
        if right_w > 0.0 {
            strips.push(MaskRect::new(
                work.max_x(),
                mon.min_y(),
                right_w,
                mon.height,
            ));
        }
    }
    strips
}

/// True when `front_pid` owns the topmost focusable on-screen window in
/// `windows` (ordered front-to-back): no focusable window of another process
/// sits above `front_pid`'s top window.
///
/// Skips `own_pid` (our overlay), invisible/cloaked/minimized/zero-alpha/empty
/// windows, verified non-focus Windows system chrome, and non-activating
/// taskbar tray icons. Returns `false` when `front_pid` has no visible window.
pub fn front_is_on_top(
    windows: &[WindowLayerEntry],
    front_pid: u32,
    own_pid: u32,
    taskbar_strips: &[MaskRect],
    process_path: &dyn Fn(u32) -> Option<String>,
) -> bool {
    for w in windows {
        if w.pid == 0 || (own_pid != 0 && w.pid == own_pid) {
            continue;
        }
        if !w.visible || w.cloaked || w.iconic || w.alpha == 0 {
            continue;
        }
        if !w.rect.is_valid() || w.rect.width <= 1.0 || w.rect.height <= 1.0 {
            continue;
        }
        if w.pid == front_pid {
            return true;
        }
        if is_system_non_focus_owner(w.owner_name.as_deref(), &w.class_name, w.pid, process_path) {
            continue;
        }
        if is_taskbar_tray_item(w, taskbar_strips) {
            continue;
        }
        return false;
    }
    false
}

// ---------------------------------------------------------------------------
// Chromium / Electron accessibility tree ledger & crash recovery
// ---------------------------------------------------------------------------

/// Process identity pinned by `(pid, creation_time_100ns)` (`GetProcessTimes`
/// creation `FILETIME`) so a recycled PID is never confused with an earlier
/// process instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProcessInstance {
    pub pid: u32,
    pub creation_time_100ns: u64,
}

impl ProcessInstance {
    pub const fn new(pid: u32, creation_time_100ns: u64) -> Self {
        Self {
            pid,
            creation_time_100ns,
        }
    }

    /// True only when `current` is the exact same live process instance.
    pub fn still_bound(self, current: Option<Self>) -> bool {
        current == Some(self)
    }
}

/// Returns `true` when `exe_name` is a known Chromium browser or the app is
/// built on Electron (requiring explicit accessibility tree activation).
pub fn wants_manual_accessibility(exe_name: Option<&str>, is_electron: bool) -> bool {
    if is_electron {
        return true;
    }
    let Some(name) = exe_name else {
        return false;
    };
    let file = name.rsplit(['\\', '/']).next().unwrap_or(name).trim();
    CHROMIUM_BROWSER_EXES
        .iter()
        .any(|&exe| file.eq_ignore_ascii_case(exe))
}

/// Outcome of requesting accessibility tree enablement on one process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagOutcome {
    /// Flag was off and we enabled it (ours to track/restore).
    Flipped,
    /// Already enabled by another assistive tool or the user (not ours to disable).
    AlreadyOn,
    /// Request failed; eligible to retry after [`MANUAL_RETRY_AFTER_SECS`].
    Failed,
}

/// Turns on an accessibility flag unless it is already `Value(true)`.
pub fn turn_on<E>(
    app: &E,
    read: impl FnOnce(&E) -> UiaRead<bool>,
    set: impl FnOnce(&E) -> bool,
) -> FlagOutcome {
    if matches!(read(app), UiaRead::Value(true)) {
        return FlagOutcome::AlreadyOn;
    }
    if set(app) {
        FlagOutcome::Flipped
    } else {
        FlagOutcome::Failed
    }
}

/// Tracks which process instances were asked for accessibility tree activation,
/// skipped, retried, or flipped by us.
#[derive(Debug, Default)]
pub struct ManualLedger {
    pub asked: HashSet<ProcessInstance>,
    pub skipped: HashSet<ProcessInstance>,
    pub failed_at: HashMap<ProcessInstance, f64>,
    pub flipped: Vec<ProcessInstance>,
}

impl ManualLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `id` has not settled (`asked`) and any prior failure
    /// is at least [`MANUAL_RETRY_AFTER_SECS`] old.
    pub fn due(&self, id: ProcessInstance, now_secs: f64) -> bool {
        if self.asked.contains(&id) {
            return false;
        }
        self.failed_at
            .get(&id)
            .is_none_or(|t| now_secs - *t >= MANUAL_RETRY_AFTER_SECS)
    }

    /// Records `outcome` for `id`. Returns `true` when `flipped` changed.
    pub fn record(&mut self, id: ProcessInstance, outcome: FlagOutcome, now_secs: f64) -> bool {
        match outcome {
            FlagOutcome::Flipped => {
                self.asked.insert(id);
                self.failed_at.remove(&id);
                self.flipped.push(id);
                true
            }
            FlagOutcome::AlreadyOn => {
                self.asked.insert(id);
                self.failed_at.remove(&id);
                false
            }
            FlagOutcome::Failed => {
                self.failed_at.insert(id, now_secs);
                false
            }
        }
    }
}

/// Persists the newest [`MAX_SAVED_MANUAL_ROWS`] flipped process instances as
/// JSON `[[pid, creation_time_100ns], ...]` via atomic temp-file rename.
/// Removes `path` when `ids` is empty.
pub fn save_flipped(ids: &[ProcessInstance], path: &Path) {
    if ids.is_empty() {
        let _ = std::fs::remove_file(path);
        return;
    }
    let start = ids.len().saturating_sub(MAX_SAVED_MANUAL_ROWS);
    let rows: Vec<[u64; 2]> = ids[start..]
        .iter()
        .map(|id| [u64::from(id.pid), id.creation_time_100ns])
        .collect();
    let Ok(bytes) = serde_json::to_vec(&rows) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, path).is_err() {
        // Fallback on Windows if destination already exists.
        let _ = std::fs::remove_file(path);
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Loads persisted [`ProcessInstance`] rows from `path`; returns an empty list
/// when the file is missing or malformed.
pub fn load_flipped(path: &Path) -> Vec<ProcessInstance> {
    let Ok(data) = std::fs::read(path) else {
        return Vec::new();
    };
    let Ok(rows) = serde_json::from_slice::<Vec<Vec<u64>>>(&data) else {
        return Vec::new();
    };
    rows.into_iter()
        .filter_map(|row| {
            if row.len() == 2 {
                let pid = u32::try_from(row[0]).ok()?;
                Some(ProcessInstance::new(pid, row[1]))
            } else {
                None
            }
        })
        .collect()
}

/// Restores processes recorded before an unclean exit that are still the same
/// live [`ProcessInstance`], then removes the ledger file.
pub fn restore_after_crash(
    path: &Path,
    current: &dyn Fn(u32) -> Option<ProcessInstance>,
    set_off: &mut dyn FnMut(u32),
) {
    for id in load_flipped(path) {
        if id.still_bound(current(id.pid)) {
            set_off(id.pid);
        }
    }
    let _ = std::fs::remove_file(path);
}

// ---------------------------------------------------------------------------
// Hung-app single-flight prober
// ---------------------------------------------------------------------------

type ProbeJob = Box<dyn FnOnce() -> FocusedField + Send + 'static>;

struct ProberState {
    busy: bool,
    pending_job: Option<ProbeJob>,
    result_seq: u64,
    result: FocusedField,
    shutdown: bool,
}

/// Runs at most one focused-element probe at a time on a dedicated worker
/// thread and waits at most `limit`.
///
/// If an app hangs inside UIA, subsequent frames immediately receive
/// [`FocusedField::Unknown`] without stalling capture or queuing unbounded
/// threads. Once the stuck probe returns, normal probing resumes automatically.
pub struct BoundedProber {
    shared: Arc<(Mutex<ProberState>, Condvar, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl BoundedProber {
    pub fn new() -> Self {
        let shared = Arc::new((
            Mutex::new(ProberState {
                busy: false,
                pending_job: None,
                result_seq: 0,
                result: FocusedField::Unknown,
                shutdown: false,
            }),
            Condvar::new(), // job_ready
            Condvar::new(), // job_done
        ));
        let bg = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("skystrike-secure-focus".into())
            .spawn(move || {
                let (lock, job_ready, job_done) = &*bg;
                loop {
                    let job = {
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while st.pending_job.is_none() && !st.shutdown {
                            st = job_ready.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if st.shutdown {
                            return;
                        }
                        st.pending_job.take()
                    };
                    if let Some(work) = job {
                        let res = work();
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.result = res;
                        st.result_seq = st.result_seq.wrapping_add(1);
                        st.busy = false;
                        job_done.notify_all();
                    }
                }
            })
            .ok();

        Self { shared, worker }
    }

    /// Executes `work` on the probe thread and waits up to `limit`.
    /// Returns [`FocusedField::Unknown`] immediately if a previous probe is
    /// still running or if `work` exceeds `limit`.
    pub fn run<F>(&self, limit: Duration, work: F) -> FocusedField
    where
        F: FnOnce() -> FocusedField + Send + 'static,
    {
        if self.worker.is_none() {
            return FocusedField::Unknown;
        }
        let (lock, job_ready, job_done) = &*self.shared;
        let target_seq = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if st.busy {
                return FocusedField::Unknown;
            }
            st.busy = true;
            st.pending_job = Some(Box::new(work));
            let next_seq = st.result_seq.wrapping_add(1);
            job_ready.notify_one();
            next_seq
        };

        let deadline = Instant::now() + limit;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.result_seq != target_seq {
            let now = Instant::now();
            if now >= deadline {
                return FocusedField::Unknown;
            }
            let (guard, wait_res) = job_done
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
            if wait_res.timed_out() && st.result_seq != target_seq {
                return FocusedField::Unknown;
            }
        }
        st.result
    }
}

impl Default for BoundedProber {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BoundedProber {
    fn drop(&mut self) {
        let (lock, job_ready, _) = &*self.shared;
        let busy = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            job_ready.notify_all();
            st.busy
        };
        // Only join if not currently wedged inside a hung app call.
        if !busy && let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Lasting-hold state tracker (debounces UI/brain reporting & log dedup)
// ---------------------------------------------------------------------------

/// Transition emitted by [`HoldTracker::observe`].
#[derive(Debug, Clone, PartialEq)]
pub struct HoldUpdate {
    /// New log line to emit locally (once per hold reason or resume).
    pub log_line: Option<String>,
    /// Change to report to the UI/brain (`Some(Some((reason, since)))` when a
    /// lasting hold is active or changes reason; `Some(None)` when cleared).
    pub report_change: Option<Option<(HoldReason, f64)>>,
}

/// Tracks continuous frame holds so transient 1-frame glitches do not flicker
/// the overlay, lasting holds are reported once per reason, and resuming clears
/// the hold cleanly.
#[derive(Debug)]
pub struct HoldTracker {
    pub report_after_secs: f64,
    hold_since: Option<f64>,
    last_logged: Option<HoldReason>,
    reported: Option<HoldReason>,
}

impl HoldTracker {
    pub fn new(report_after_secs: f64) -> Self {
        Self {
            report_after_secs: report_after_secs.max(0.0),
            hold_since: None,
            last_logged: None,
            reported: None,
        }
    }

    pub fn hold_since(&self) -> Option<f64> {
        self.hold_since
    }

    /// Observes one frame's [`Verdict`] at monotonic timestamp `now_secs`.
    pub fn observe(&mut self, verdict: &Verdict, now_secs: f64) -> HoldUpdate {
        match verdict {
            Verdict::Hold(reason) => {
                let since = *self.hold_since.get_or_insert(now_secs);
                let log_line = if self.last_logged != Some(*reason) {
                    self.last_logged = Some(*reason);
                    Some(reason.reason().to_string())
                } else {
                    None
                };
                let report_change = if now_secs - since >= self.report_after_secs
                    && self.reported != Some(*reason)
                {
                    self.reported = Some(*reason);
                    Some(Some((*reason, since)))
                } else {
                    None
                };
                HoldUpdate {
                    log_line,
                    report_change,
                }
            }
            Verdict::Mask(_) => {
                let was_held = self.last_logged.is_some();
                let was_reported = self.reported.is_some();
                self.hold_since = None;
                self.last_logged = None;
                self.reported = None;
                HoldUpdate {
                    log_line: was_held
                        .then(|| "frames resumed: password fields can be hidden again".into()),
                    report_change: was_reported.then_some(None),
                }
            }
        }
    }
}

impl Default for HoldTracker {
    fn default() -> Self {
        Self::new(HOLD_REPORT_AFTER_SECS)
    }
}

// ---------------------------------------------------------------------------
// Stateful SecureFieldMask coordinator
// ---------------------------------------------------------------------------

type BgTask = Box<dyn FnOnce() + Send + 'static>;

/// Injectable hooks for [`SecureFieldMask`], enabling deterministic tests
/// alongside the live Windows UIA backend.
pub struct MaskHooks {
    pub trusted: Arc<dyn Fn() -> bool + Send + Sync>,
    pub focused: Arc<dyn Fn(MaskScope) -> FocusedField + Send + Sync>,
    pub scan: Arc<dyn Fn(u32) -> ScanResult + Send + Sync>,
    pub check_page: Arc<dyn Fn(u64) -> PageCheck + Send + Sync>,
    pub now_secs: Arc<dyn Fn() -> f64 + Send + Sync>,
    pub background: Arc<dyn Fn(BgTask) + Send + Sync>,
    /// Optional separate dispatcher used when scanning our own process (so
    /// self-scans cannot deadlock UIA against the UI thread).
    pub self_scan_dispatch: Option<Arc<dyn Fn(BgTask) + Send + Sync>>,
    pub on_log: Option<Arc<dyn Fn(String) + Send + Sync>>,
    pub own_pid: u32,
    pub scan_ttl_secs: f64,
    pub page_ttl_secs: f64,
    pub page_refresh_secs: f64,
    pub trust_cache_secs: f64,
}

impl MaskHooks {
    /// Builds production hooks wired to the live Windows UIA backend (or a
    /// fail-closed non-Windows stub).
    pub fn live() -> Self {
        let origin = Instant::now();
        Self {
            trusted: Arc::new(live_is_trusted),
            focused: Arc::new(live_probe_focused),
            scan: Arc::new(live_scan_secure),
            check_page: Arc::new(live_check_remembered_page),
            now_secs: Arc::new(move || origin.elapsed().as_secs_f64()),
            background: Arc::new(|task| {
                let _ = std::thread::Builder::new()
                    .name("skystrike-secure-scan".into())
                    .spawn(task);
            }),
            self_scan_dispatch: None,
            on_log: Some(Arc::new(|msg| tracing::warn!("{msg}"))),
            own_pid: std::process::id(),
            scan_ttl_secs: SCAN_TTL_SECS,
            page_ttl_secs: PAGE_TTL_SECS,
            page_refresh_secs: PAGE_REFRESH_SECS,
            trust_cache_secs: TRUST_CACHE_SECS,
        }
    }
}

struct MaskState {
    last_scan: Option<(u32, f64, Vec<MaskRect>)>,
    scanning: bool,
    capped_logged: HashSet<u32>,
    page_checks: HashMap<u64, (f64, PageCheck)>,
    page_checking: HashSet<u64>,
    trust_cache: Option<(f64, bool)>,
}

impl MaskState {
    fn new() -> Self {
        Self {
            last_scan: None,
            scanning: false,
            capped_logged: HashSet::new(),
            page_checks: HashMap::new(),
            page_checking: HashSet::new(),
            trust_cache: None,
        }
    }
}

/// Thread-safe per-frame password-field masking coordinator.
pub struct SecureFieldMask {
    hooks: Arc<MaskHooks>,
    state: Arc<Mutex<MaskState>>,
}

impl SecureFieldMask {
    /// Creates a [`SecureFieldMask`] connected to the live Windows UIA backend.
    pub fn new_live() -> Self {
        Self::with_hooks(MaskHooks::live())
    }

    /// Creates a [`SecureFieldMask`] with custom injectable hooks.
    pub fn with_hooks(hooks: MaskHooks) -> Self {
        Self {
            hooks: Arc::new(hooks),
            state: Arc::new(Mutex::new(MaskState::new())),
        }
    }

    /// Clears cached scan, page-check, and trust state.
    pub fn clear_cache(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *st = MaskState::new();
    }

    /// Evaluates one frame under `scope`, returning either bounding boxes to
    /// black out ([`Verdict::Mask`]) or a fail-closed hold ([`Verdict::Hold`]).
    pub fn verdict(&self, scope: MaskScope) -> Verdict {
        if !self.is_trusted() {
            return Verdict::Hold(HoldReason::NoAccess);
        }

        let mut out: Vec<MaskRect> = Vec::new();
        let mut web_page: Option<u64> = None;

        match (self.hooks.focused)(scope) {
            FocusedField::None => {}
            FocusedField::WebArea { page_id } => {
                web_page = Some(page_id);
            }
            FocusedField::Secure(rect) => {
                out.push(rect);
            }
            FocusedField::NoBounds => return Verdict::Hold(HoldReason::NoBounds),
            FocusedField::Unknown => return Verdict::Hold(HoldReason::FocusedUnknown),
            FocusedField::HiddenPage => return Verdict::Hold(HoldReason::WebPageHidden),
            FocusedField::NoAccess => return Verdict::Hold(HoldReason::NoAccess),
        }

        let page_hold = web_page.and_then(|page_id| self.page_hold(page_id));
        let Some(pid) = scope.scan_pid() else {
            return match page_hold {
                Some(h) => Verdict::Hold(h),
                None => Verdict::Mask(out),
            };
        };

        let due = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let now = (self.hooks.now_secs)();
            if page_hold.is_none()
                && let Some((last_pid, _, rects)) = &st.last_scan
                && *last_pid == pid
            {
                out.extend_from_slice(rects);
            }
            let due = !st.scanning
                && match &st.last_scan {
                    Some((last_pid, last_at, _)) => {
                        *last_pid != pid || now - *last_at >= self.hooks.scan_ttl_secs
                    }
                    None => true,
                };
            if due {
                st.scanning = true;
            }
            due
        };

        if due {
            let hooks = Arc::clone(&self.hooks);
            let state = Arc::clone(&self.state);
            let refresh: BgTask = Box::new(move || {
                let found = (hooks.scan)(pid);
                let first_capped = {
                    let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                    let t = (hooks.now_secs)();
                    st.last_scan = Some((pid, t, found.rects));
                    st.scanning = false;
                    found.capped && st.capped_logged.insert(pid)
                };
                if first_capped && let Some(log) = &hooks.on_log {
                    log(format!(
                        "password scan of pid {pid} stopped at its limit ({SCAN_MAX_NODES} elements or {SCAN_DEADLINE_SECS} s): password fields past it are not hidden"
                    ));
                }
            });

            if pid == self.hooks.own_pid {
                if let Some(self_dispatch) = &self.hooks.self_scan_dispatch {
                    self_dispatch(refresh);
                } else {
                    (self.hooks.background)(refresh);
                }
            } else {
                (self.hooks.background)(refresh);
            }
        }

        if let Some(hold) = page_hold {
            return Verdict::Hold(hold);
        }

        Verdict::Mask(out)
    }

    fn page_hold(&self, page_id: u64) -> Option<HoldReason> {
        let (cached, age, due) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let now = (self.hooks.now_secs)();
            let cached = st.page_checks.get(&page_id).copied();
            let age = cached.map_or(f64::INFINITY, |(at, _)| now - at);
            let due = !st.page_checking.contains(&page_id) && age >= self.hooks.page_refresh_secs;
            if due {
                st.page_checking.insert(page_id);
            }
            (cached, age, due)
        };

        if due {
            let hooks = Arc::clone(&self.hooks);
            let state = Arc::clone(&self.state);
            (self.hooks.background)(Box::new(move || {
                let result = (hooks.check_page)(page_id);
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                let t = (hooks.now_secs)();
                st.page_checks
                    .retain(|_, (at, _)| t - *at < PAGE_CACHE_PRUNE_SECS);
                st.page_checks.insert(page_id, (t, result));
                st.page_checking.remove(&page_id);
            }));
        }

        let Some((_, result)) = cached.filter(|_| age < self.hooks.page_ttl_secs) else {
            return Some(HoldReason::WebFieldUnknown);
        };
        match result {
            PageCheck::Clean => None,
            PageCheck::Capped => Some(HoldReason::WebPageTooLarge),
            PageCheck::Found | PageCheck::Failed => Some(HoldReason::WebFieldUnknown),
        }
    }

    fn is_trusted(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = (self.hooks.now_secs)();
        if let Some((at, ok)) = st.trust_cache
            && now - at < self.hooks.trust_cache_secs
        {
            return ok;
        }
        let ok = (self.hooks.trusted)();
        st.trust_cache = Some((now, ok));
        ok
    }
}

// ---------------------------------------------------------------------------
// Stable runtime-id hashing helper
// ---------------------------------------------------------------------------

/// Computes a deterministic 64-bit FNV-1a identity from a UIA `RuntimeId` slice.
pub fn hash_runtime_id(runtime_id: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &part in runtime_id {
        for b in part.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Maps Windows UIA `CONTROLTYPEID` integers to canonical control type names.
pub fn uia_control_type_label(control_type_id: i32) -> &'static str {
    match control_type_id {
        50000 => "Button",
        50002 => "CheckBox",
        50003 => "ComboBox",
        50004 => "Edit",
        50005 => "Hyperlink",
        50007 => "ListItem",
        50008 => "List",
        50011 => "MenuItem",
        50013 => "RadioButton",
        50019 => "TabItem",
        50020 => "Text",
        50023 => "Tree",
        50024 => "TreeItem",
        50025 => "Custom",
        50026 => "Group",
        50030 => "Document",
        50031 => "SplitButton",
        50032 => "Window",
        50033 => "Pane",
        _ => "Other",
    }
}

// ---------------------------------------------------------------------------
// Live Windows UIA backend
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_uia {
    use super::*;
    use std::sync::OnceLock;

    use windows::Win32::Foundation::{
        CloseHandle, E_ACCESSDENIED, E_INVALIDARG, E_NOTIMPL, FILETIME, HWND, LPARAM, RECT, WPARAM,
    };
    use windows::Win32::Graphics::Dwm::DwmGetWindowAttribute;
    use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO,
    };
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, SAFEARRAY};

    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoUninitialize};
    use windows::Win32::System::Ole::{
        SafeArrayDestroy, SafeArrayGetDim, SafeArrayGetElement, SafeArrayGetElemsize,
        SafeArrayGetLBound, SafeArrayGetUBound,
    };
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, QueryFullProcessImageNameW,
    };
    use windows::Win32::System::Threading::{
        PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, CUIAutomation8, IUIAutomation, IUIAutomation2, IUIAutomationElement,
        IUIAutomationTextPattern2, IUIAutomationTreeWalker, TreeScope_Descendants,
        TreeScope_Subtree, UIA_ControlTypePropertyId, UIA_DocumentControlTypeId,
        UIA_EditControlTypeId, UIA_HasKeyboardFocusPropertyId, UIA_IsPasswordPropertyId,
        UIA_TextPattern2Id,
    };
    use windows::Win32::UI::Accessibility::{
        UIA_E_ELEMENTNOTAVAILABLE, UIA_E_NOTSUPPORTED, UIA_E_TIMEOUT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetClassNameW, GetForegroundWindow, GetLayeredWindowAttributes,
        GetWindowLongW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsWindowVisible, SendMessageTimeoutW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GWL_EXSTYLE, LWA_ALPHA, OBJID_CLIENT, SMTO_ABORTIFHUNG, WM_GETOBJECT, WS_EX_LAYERED,
        WS_EX_NOACTIVATE, WS_EX_TOPMOST,
    };

    use windows::core::Interface;
    use windows::core::{BOOL, PWSTR};

    const HRESULT_NOINTERFACE: u32 = 0x8000_4002;
    const HRESULT_RPC_TIMEOUT: u32 = 0x8001_011F;
    const MAX_REMEMBERED_PAGES: usize = 16;

    #[derive(Debug, Clone)]
    struct RememberedPage {
        hwnd: isize,
        pid: u32,
        runtime_id: Vec<i32>,
    }

    static PROBER: OnceLock<BoundedProber> = OnceLock::new();
    static REMEMBERED_PAGES: OnceLock<Mutex<HashMap<u64, RememberedPage>>> = OnceLock::new();
    static MANUAL_LEDGER: OnceLock<Mutex<ManualLedger>> = OnceLock::new();
    static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();

    fn uptime_secs() -> f64 {
        MONOTONIC_EPOCH
            .get_or_init(Instant::now)
            .elapsed()
            .as_secs_f64()
    }

    fn prober() -> &'static BoundedProber {
        PROBER.get_or_init(BoundedProber::new)
    }

    fn remembered_pages() -> &'static Mutex<HashMap<u64, RememberedPage>> {
        REMEMBERED_PAGES.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn manual_ledger() -> &'static Mutex<ManualLedger> {
        MANUAL_LEDGER.get_or_init(|| Mutex::new(ManualLedger::new()))
    }

    struct ComGuard(bool);

    impl ComGuard {
        fn init_mta() -> Self {
            let ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
            Self(ok)
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    fn create_automation() -> Result<IUIAutomation, UiaReadError> {
        let auto: IUIAutomation = unsafe {
            CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
                .or_else(|_| CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER))
        }
        .map_err(map_win_error)?;

        if let Ok(auto2) = auto.cast::<IUIAutomation2>() {
            unsafe {
                let _ = auto2.SetConnectionTimeout(MESSAGING_TIMEOUT_MS);
                let _ = auto2.SetTransactionTimeout(MESSAGING_TIMEOUT_MS);
            }
        }
        Ok(auto)
    }

    fn map_win_error(err: windows::core::Error) -> UiaReadError {
        let hr = err.code();
        let code = hr.0 as u32;
        if hr == E_ACCESSDENIED {
            UiaReadError::AccessDenied
        } else if code == UIA_E_TIMEOUT || code == HRESULT_RPC_TIMEOUT {
            UiaReadError::CannotComplete
        } else if code == UIA_E_ELEMENTNOTAVAILABLE {
            UiaReadError::ElementNotAvailable
        } else if hr == E_NOTIMPL {
            UiaReadError::NotImplemented
        } else if hr == E_INVALIDARG {
            UiaReadError::InvalidArgument
        } else {
            UiaReadError::Failure
        }
    }

    fn map_uia_read<T>(res: windows::core::Result<T>) -> UiaRead<T> {
        match res {
            Ok(v) => UiaRead::Value(v),
            Err(e) => {
                let hr = e.code();
                let code = hr.0 as u32;
                if hr.is_ok() || code == UIA_E_NOTSUPPORTED {
                    UiaRead::Absent
                } else {
                    UiaRead::Failed(map_win_error(e))
                }
            }
        }
    }

    fn read_runtime_id(el: &IUIAutomationElement) -> Option<Vec<i32>> {
        struct OwnedArray(*mut SAFEARRAY);
        impl Drop for OwnedArray {
            fn drop(&mut self) {
                unsafe {
                    let _ = SafeArrayDestroy(self.0);
                }
            }
        }
        unsafe {
            let ptr = el.GetRuntimeId().ok()?;
            if ptr.is_null() {
                return None;
            }
            let array = OwnedArray(ptr);
            if SafeArrayGetDim(array.0) != 1 || SafeArrayGetElemsize(array.0) != 4 {
                return None;
            }
            let lo = SafeArrayGetLBound(array.0, 1).ok()?;
            let hi = SafeArrayGetUBound(array.0, 1).ok()?;
            if !(0..256).contains(&hi.checked_sub(lo)?) {
                return None;
            }
            (lo..=hi)
                .map(|idx| {
                    let mut val = 0i32;
                    SafeArrayGetElement(array.0, &idx, (&raw mut val).cast()).ok()?;
                    Some(val)
                })
                .collect()
        }
    }

    pub fn process_path_win(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut buf = [0u16; 1024];
            let mut len = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                PWSTR(buf.as_mut_ptr()),
                &mut len,
            )
            .is_ok();
            let _ = CloseHandle(handle);
            ok.then(|| String::from_utf16_lossy(&buf[..len as usize]))
        }
    }

    pub fn process_instance_win(pid: u32) -> Option<ProcessInstance> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut created = FILETIME::default();
            let mut exited = FILETIME::default();
            let ok = GetProcessTimes(
                handle,
                &mut created,
                &mut exited,
                &mut FILETIME::default(),
                &mut FILETIME::default(),
            )
            .is_ok();
            let _ = CloseHandle(handle);
            if !ok || exited.dwLowDateTime != 0 || exited.dwHighDateTime != 0 {
                return None;
            }
            let ct = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
            (ct != 0).then_some(ProcessInstance::new(pid, ct))
        }
    }

    fn first_visible_hwnd_for_pid(target_pid: u32) -> Option<isize> {
        struct Ctx {
            pid: u32,
            found: Option<isize>,
        }
        unsafe extern "system" fn cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            unsafe {
                let ctx = &mut *(lparam.0 as *mut Ctx);
                let mut pid = 0u32;
                GetWindowThreadProcessId(hwnd, Some(&mut pid));
                if pid == ctx.pid && IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() {
                    let mut cloaked = 0u32;
                    let _ = DwmGetWindowAttribute(
                        hwnd,
                        DWMWA_CLOAKED,
                        (&raw mut cloaked).cast(),
                        std::mem::size_of::<u32>() as u32,
                    );
                    if cloaked == 0 {
                        ctx.found = Some(hwnd.0 as isize);
                        return BOOL(0);
                    }
                }
            }
            BOOL(1)
        }
        let mut ctx = Ctx {
            pid: target_pid,
            found: None,
        };
        unsafe {
            let _ = EnumWindows(Some(cb), LPARAM(std::ptr::from_mut(&mut ctx) as isize));
        }
        ctx.found
    }

    fn visible_hwnds_for_pid(target_pid: u32) -> Vec<isize> {
        struct Ctx {
            pid: u32,
            out: Vec<isize>,
        }
        unsafe extern "system" fn cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            unsafe {
                let ctx = &mut *(lparam.0 as *mut Ctx);
                let mut pid = 0u32;
                GetWindowThreadProcessId(hwnd, Some(&mut pid));
                if pid == ctx.pid && IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() {
                    let mut cloaked = 0u32;
                    let _ = DwmGetWindowAttribute(
                        hwnd,
                        DWMWA_CLOAKED,
                        (&raw mut cloaked).cast(),
                        std::mem::size_of::<u32>() as u32,
                    );
                    if cloaked == 0 {
                        ctx.out.push(hwnd.0 as isize);
                    }
                }
            }
            BOOL(1)
        }
        let mut ctx = Ctx {
            pid: target_pid,
            out: Vec::new(),
        };
        unsafe {
            let _ = EnumWindows(Some(cb), LPARAM(std::ptr::from_mut(&mut ctx) as isize));
        }
        ctx.out
    }

    fn taskbar_strips_win() -> Vec<MaskRect> {
        unsafe extern "system" fn cb(
            mon: HMONITOR,
            _hdc: HDC,
            _rect: *mut RECT,
            lparam: LPARAM,
        ) -> BOOL {
            unsafe {
                let out = &mut *(lparam.0 as *mut Vec<(MaskRect, MaskRect)>);
                let mut info = MONITORINFO {
                    cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                if GetMonitorInfoW(mon, &mut info).as_bool() {
                    let m = info.rcMonitor;
                    let w = info.rcWork;
                    out.push((
                        MaskRect::from_ltrb(m.left, m.top, m.right, m.bottom),
                        MaskRect::from_ltrb(w.left, w.top, w.right, w.bottom),
                    ));
                }
            }
            BOOL(1)
        }
        let mut pairs: Vec<(MaskRect, MaskRect)> = Vec::new();
        unsafe {
            let _ = EnumDisplayMonitors(
                None,
                None,
                Some(cb),
                LPARAM(std::ptr::from_mut(&mut pairs) as isize),
            );
        }
        taskbar_strips_from_monitors(&pairs)
    }

    fn window_layers_win() -> Vec<WindowLayerEntry> {
        unsafe extern "system" fn cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            unsafe {
                let out = &mut *(lparam.0 as *mut Vec<WindowLayerEntry>);
                let mut pid = 0u32;
                GetWindowThreadProcessId(hwnd, Some(&mut pid));
                if pid == 0 {
                    return BOOL(1);
                }
                let visible = IsWindowVisible(hwnd).as_bool();
                if !visible {
                    return BOOL(1);
                }
                let iconic = IsIconic(hwnd).as_bool();
                if iconic {
                    return BOOL(1);
                }
                let mut cloaked = 0u32;
                let _ = DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_CLOAKED,
                    (&raw mut cloaked).cast(),
                    std::mem::size_of::<u32>() as u32,
                );
                if cloaked != 0 {
                    return BOOL(1);
                }
                let mut r = RECT::default();
                if DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&raw mut r).cast(),
                    std::mem::size_of::<RECT>() as u32,
                )
                .is_err()
                {
                    let _ = GetWindowRect(hwnd, &mut r);
                }
                let mut cls_buf = [0u16; 128];
                let cls_len = GetClassNameW(hwnd, &mut cls_buf);
                let class_name = if cls_len > 0 {
                    String::from_utf16_lossy(&cls_buf[..cls_len as usize])
                } else {
                    String::new()
                };
                let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
                let topmost = (ex_style & WS_EX_TOPMOST.0) != 0;
                let no_activate = (ex_style & WS_EX_NOACTIVATE.0) != 0;
                let mut alpha = 255u8;
                if (ex_style & WS_EX_LAYERED.0) != 0 {
                    let mut a = 255u8;
                    let mut flags = Default::default();
                    if GetLayeredWindowAttributes(hwnd, None, Some(&mut a), Some(&mut flags))
                        .is_ok()
                        && (flags & LWA_ALPHA) == LWA_ALPHA
                    {
                        alpha = a;
                    }
                }
                let owner_name = process_path_win(pid)
                    .and_then(|p| p.rsplit(['\\', '/']).next().map(str::to_owned));
                out.push(WindowLayerEntry {
                    pid,
                    owner_name,
                    class_name,
                    rect: MaskRect::from_ltrb(r.left, r.top, r.right, r.bottom),
                    visible,
                    cloaked: cloaked != 0,
                    iconic,
                    alpha,
                    topmost,
                    no_activate,
                });
            }
            BOOL(1)
        }
        let mut out = Vec::new();
        unsafe {
            let _ = EnumWindows(Some(cb), LPARAM(std::ptr::from_mut(&mut out) as isize));
        }
        out
    }

    fn wake_chromium_uia_tree(pid: u32, force: bool, now_secs: f64) {
        let Some(id) = process_instance_win(pid) else {
            return;
        };
        let mut ledger = manual_ledger().lock().unwrap_or_else(|e| e.into_inner());
        if !ledger.due(id, now_secs) {
            return;
        }
        if !force {
            if ledger.skipped.contains(&id) {
                return;
            }
            let exe = process_path_win(pid);
            let is_electron = exe.as_deref().is_some_and(|p| {
                Path::new(p)
                    .parent()
                    .is_some_and(|dir| dir.join("resources\\electron.asar").exists())
            });
            if !wants_manual_accessibility(exe.as_deref(), is_electron) {
                ledger.skipped.insert(id);
                return;
            }
        }
        let hwnds = visible_hwnds_for_pid(pid);
        let mut woke = false;
        for raw_hwnd in hwnds {
            let hwnd = HWND(raw_hwnd as *mut std::ffi::c_void);
            let mut result = 0usize;
            let sent = unsafe {
                SendMessageTimeoutW(
                    hwnd,
                    WM_GETOBJECT,
                    WPARAM(0),
                    LPARAM(OBJID_CLIENT.0 as isize),
                    SMTO_ABORTIFHUNG,
                    MESSAGING_TIMEOUT_MS,
                    Some(&mut result),
                )
            };
            if sent.0 != 0 {
                woke = true;
                break;
            }
        }
        let outcome = if woke {
            FlagOutcome::Flipped
        } else {
            FlagOutcome::Failed
        };
        let _ = ledger.record(id, outcome, now_secs);
    }

    fn secure_input_active_win() -> bool {
        unsafe {
            let fg = GetForegroundWindow();
            if fg.is_invalid() {
                // Null foreground window can occur on Secure Desktop / UAC.
                return true;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(fg, Some(&mut pid));
            let exe = process_path_win(pid).unwrap_or_default();
            let tlen = GetWindowTextLengthW(fg);
            let title = if tlen > 0 {
                let mut buf = vec![0u16; (tlen as usize) + 1];
                let n = GetWindowTextW(fg, &mut buf);
                String::from_utf16_lossy(&buf[..n.max(0) as usize])
            } else {
                String::new()
            };
            crate::capture::is_password_manager_window(&exe, &title)
        }
    }

    struct LiveUiaOps {
        auto: IUIAutomation,
        walker: IUIAutomationTreeWalker,
    }

    impl LiveUiaOps {
        fn new(auto: IUIAutomation) -> Result<Self, UiaReadError> {
            let walker = unsafe { auto.ControlViewWalker() }.map_err(map_win_error)?;
            Ok(Self { auto, walker })
        }
    }

    impl UiaOps<IUIAutomationElement> for LiveUiaOps {
        fn focused_app(&mut self) -> UiaRead<IUIAutomationElement> {
            let focused = match map_uia_read(unsafe { self.auto.GetFocusedElement() }) {
                UiaRead::Value(el) => el,
                UiaRead::Absent => return UiaRead::Absent,
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            let pid = match map_uia_read(unsafe { focused.CurrentProcessId() }) {
                UiaRead::Value(p) if p > 0 => p as u32,
                UiaRead::Value(_) | UiaRead::Absent => return UiaRead::Value(focused),
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            if let UiaRead::Value(app) = self.app_element(pid) {
                UiaRead::Value(app)
            } else {
                UiaRead::Value(focused)
            }
        }

        fn front_on_top(&mut self, front_pid: u32) -> bool {
            let layers = window_layers_win();
            let strips = taskbar_strips_win();
            front_is_on_top(
                &layers,
                front_pid,
                std::process::id(),
                &strips,
                &process_path_win,
            )
        }

        fn secure_input_active(&mut self) -> bool {
            secure_input_active_win()
        }

        fn app_element(&mut self, pid: u32) -> UiaRead<IUIAutomationElement> {
            let Some(first) = first_visible_hwnd_for_pid(pid) else {
                return UiaRead::Absent;
            };
            let h = HWND(first as *mut std::ffi::c_void);
            map_uia_read(unsafe { self.auto.ElementFromHandle(h) })
        }

        fn set_timeout(&mut self, _el: &IUIAutomationElement) {
            // IUIAutomation2 timeouts are configured per automation instance.
        }

        fn focused_in(
            &mut self,
            container: &IUIAutomationElement,
        ) -> UiaRead<IUIAutomationElement> {
            let container_pid = unsafe { container.CurrentProcessId() }.ok();
            let mut same_as_container = None;
            if let UiaRead::Value(global) = map_uia_read(unsafe { self.auto.GetFocusedElement() }) {
                let same_pid = container_pid
                    .is_none_or(|cpid| unsafe { global.CurrentProcessId() }.ok() == Some(cpid));
                if same_pid {
                    if !self.same_element(&global, container) {
                        return UiaRead::Value(global);
                    }
                    same_as_container = Some(global);
                }
            }
            let cond = match unsafe {
                self.auto
                    .CreatePropertyCondition(UIA_HasKeyboardFocusPropertyId, &VARIANT::from(true))
            } {
                Ok(c) => c,
                Err(e) => return UiaRead::Failed(map_win_error(e)),
            };
            match map_uia_read(unsafe { container.FindFirst(TreeScope_Descendants, &cond) }) {
                UiaRead::Value(desc) => UiaRead::Value(desc),
                UiaRead::Absent => match same_as_container {
                    Some(g) => UiaRead::Value(g),
                    None => UiaRead::Absent,
                },
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn is_password(&mut self, el: &IUIAutomationElement) -> UiaRead<bool> {
            match map_uia_read(unsafe { el.CurrentIsPassword() }) {
                UiaRead::Value(b) => UiaRead::Value(b.as_bool()),
                UiaRead::Absent => UiaRead::Absent,
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn control_type(&mut self, el: &IUIAutomationElement) -> UiaRead<String> {
            match map_uia_read(unsafe { el.CurrentControlType() }) {
                UiaRead::Value(id) => UiaRead::Value(uia_control_type_label(id.0).to_string()),
                UiaRead::Absent => UiaRead::Absent,
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn framework_id(&mut self, el: &IUIAutomationElement) -> UiaRead<String> {
            match map_uia_read(unsafe { el.CurrentFrameworkId() }) {
                UiaRead::Value(bstr) => UiaRead::Value(bstr.to_string()),
                UiaRead::Absent => UiaRead::Absent,
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn class_name(&mut self, el: &IUIAutomationElement) -> UiaRead<String> {
            match map_uia_read(unsafe { el.CurrentClassName() }) {
                UiaRead::Value(bstr) => UiaRead::Value(bstr.to_string()),
                UiaRead::Absent => UiaRead::Absent,
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn bounds(&mut self, el: &IUIAutomationElement) -> UiaRead<MaskRect> {
            match map_uia_read(unsafe { el.CurrentBoundingRectangle() }) {
                UiaRead::Value(r) => {
                    UiaRead::Value(MaskRect::from_ltrb(r.left, r.top, r.right, r.bottom))
                }
                UiaRead::Absent => UiaRead::Absent,
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn caret_element(
            &mut self,
            web_area: &IUIAutomationElement,
        ) -> UiaRead<IUIAutomationElement> {
            let pattern: IUIAutomationTextPattern2 = match unsafe {
                web_area.GetCurrentPatternAs::<IUIAutomationTextPattern2>(UIA_TextPattern2Id)
            } {
                Ok(p) => p,
                Err(e) => {
                    let code = e.code().0 as u32;
                    if e.code().is_ok() || code == UIA_E_NOTSUPPORTED || code == HRESULT_NOINTERFACE
                    {
                        return UiaRead::Absent;
                    }
                    return UiaRead::Failed(map_win_error(e));
                }
            };
            let mut is_active = BOOL(0);
            let range = match map_uia_read(unsafe { pattern.GetCaretRange(&mut is_active) }) {
                UiaRead::Value(r) => r,
                UiaRead::Absent => return UiaRead::Absent,
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            map_uia_read(unsafe { range.GetEnclosingElement() })
        }

        fn parent(&mut self, el: &IUIAutomationElement) -> UiaRead<IUIAutomationElement> {
            map_uia_read(unsafe { self.walker.GetParentElement(el) })
        }

        fn child_count(&mut self, el: &IUIAutomationElement) -> UiaRead<usize> {
            match map_uia_read(unsafe { self.walker.GetFirstChildElement(el) }) {
                UiaRead::Value(_) => UiaRead::Value(1),
                UiaRead::Absent => UiaRead::Value(0),
                UiaRead::Failed(e) => UiaRead::Failed(e),
            }
        }

        fn same_element(&self, a: &IUIAutomationElement, b: &IUIAutomationElement) -> bool {
            unsafe { self.auto.CompareElements(a, b) }.is_ok_and(|v| v.as_bool())
        }

        fn element_id(&self, el: &IUIAutomationElement) -> u64 {
            match read_runtime_id(el) {
                Some(rid) if !rid.is_empty() => hash_runtime_id(&rid),
                _ => el.as_raw() as usize as u64,
            }
        }

        fn on_opaque_page(&mut self, page: &IUIAutomationElement) {
            let runtime_id = read_runtime_id(page).unwrap_or_default();
            let id = if !runtime_id.is_empty() {
                hash_runtime_id(&runtime_id)
            } else {
                page.as_raw() as usize as u64
            };
            let pid = unsafe { page.CurrentProcessId() }.unwrap_or(0).max(0) as u32;
            let hwnd = first_visible_hwnd_for_pid(pid).unwrap_or(0);
            let mut pages = remembered_pages().lock().unwrap_or_else(|e| e.into_inner());
            if pages.len() >= MAX_REMEMBERED_PAGES {
                pages.clear();
            }
            pages.insert(
                id,
                RememberedPage {
                    hwnd,
                    pid,
                    runtime_id,
                },
            );
        }

        fn on_empty_page(&mut self, app: &IUIAutomationElement) {
            if let Ok(pid) = unsafe { app.CurrentProcessId() }
                && pid > 0
            {
                wake_chromium_uia_tree(pid as u32, true, uptime_secs());
            }
        }

        fn children(&mut self, el: &IUIAutomationElement) -> UiaRead<Vec<IUIAutomationElement>> {
            let mut kids = Vec::new();
            let mut cur = match map_uia_read(unsafe { self.walker.GetFirstChildElement(el) }) {
                UiaRead::Value(c) => c,
                UiaRead::Absent => return UiaRead::Value(kids),
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            loop {
                let next = map_uia_read(unsafe { self.walker.GetNextSiblingElement(&cur) });
                kids.push(cur);
                match next {
                    UiaRead::Value(n) => cur = n,
                    UiaRead::Absent => break,
                    UiaRead::Failed(e) => return UiaRead::Failed(e),
                }
            }
            UiaRead::Value(kids)
        }

        fn search_text_fields(
            &mut self,
            page: &IUIAutomationElement,
        ) -> UiaRead<Vec<IUIAutomationElement>> {
            let pw_cond = match unsafe {
                self.auto
                    .CreatePropertyCondition(UIA_IsPasswordPropertyId, &VARIANT::from(true))
            } {
                Ok(c) => c,
                Err(e) => return UiaRead::Failed(map_win_error(e)),
            };
            let edit_cond = match unsafe {
                self.auto.CreatePropertyCondition(
                    UIA_ControlTypePropertyId,
                    &VARIANT::from(UIA_EditControlTypeId.0),
                )
            } {
                Ok(c) => c,
                Err(e) => return UiaRead::Failed(map_win_error(e)),
            };
            let cond = match unsafe { self.auto.CreateOrCondition(&pw_cond, &edit_cond) } {
                Ok(c) => c,
                Err(e) => return UiaRead::Failed(map_win_error(e)),
            };
            let arr = match map_uia_read(unsafe { page.FindAll(TreeScope_Subtree, &cond) }) {
                UiaRead::Value(a) => a,
                UiaRead::Absent => return UiaRead::Absent,
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            let len = match map_uia_read(unsafe { arr.Length() }) {
                UiaRead::Value(n) if n >= 0 => n as usize,
                UiaRead::Value(_) | UiaRead::Absent => return UiaRead::Value(Vec::new()),
                UiaRead::Failed(e) => return UiaRead::Failed(e),
            };
            let cap = len.min(SEARCH_LIMIT);
            let mut out = Vec::with_capacity(cap);
            for i in 0..cap {
                match map_uia_read(unsafe { arr.GetElement(i as i32) }) {
                    UiaRead::Value(el) => out.push(el),
                    UiaRead::Absent => {}
                    UiaRead::Failed(e) => return UiaRead::Failed(e),
                }
            }
            UiaRead::Value(out)
        }

        fn now_secs(&mut self) -> f64 {
            uptime_secs()
        }
    }

    pub fn is_trusted() -> bool {
        let _com = ComGuard::init_mta();
        create_automation().is_ok()
    }

    pub fn probe_focused(scope: MaskScope) -> FocusedField {
        prober().run(Duration::from_secs_f64(FOCUS_WAIT_SECS), move || {
            let _com = ComGuard::init_mta();
            if let Some(pid) = scope.scan_pid() {
                wake_chromium_uia_tree(pid, false, uptime_secs());
            }
            let auto = match create_automation() {
                Ok(a) => a,
                Err(UiaReadError::AccessDenied) => return FocusedField::NoAccess,
                Err(_) => return FocusedField::Unknown,
            };
            let mut ops = match LiveUiaOps::new(auto) {
                Ok(o) => o,
                Err(UiaReadError::AccessDenied) => return FocusedField::NoAccess,
                Err(_) => return FocusedField::Unknown,
            };
            focused_field(scope, &mut ops)
        })
    }

    pub fn scan_secure(pid: u32) -> ScanResult {
        let _com = ComGuard::init_mta();
        if pid != std::process::id() {
            wake_chromium_uia_tree(pid, false, uptime_secs());
        }
        let Ok(auto) = create_automation() else {
            return ScanResult::default();
        };
        let Ok(mut ops) = LiveUiaOps::new(auto) else {
            return ScanResult::default();
        };
        let roots: Vec<IUIAutomationElement> = visible_hwnds_for_pid(pid)
            .into_iter()
            .filter_map(|raw| {
                let h = HWND(raw as *mut std::ffi::c_void);
                unsafe { ops.auto.ElementFromHandle(h) }.ok()
            })
            .collect();
        scan_secure_tree(roots, &mut ops, SCAN_MAX_NODES, SCAN_DEADLINE_SECS)
    }

    pub fn check_remembered_page(page_id: u64) -> PageCheck {
        let remembered = {
            let pages = remembered_pages().lock().unwrap_or_else(|e| e.into_inner());
            pages.get(&page_id).cloned()
        };
        let Some(entry) = remembered else {
            return PageCheck::Failed;
        };
        if entry.hwnd == 0 {
            return PageCheck::Failed;
        }
        let _com = ComGuard::init_mta();
        let Ok(auto) = create_automation() else {
            return PageCheck::Failed;
        };
        let Ok(mut ops) = LiveUiaOps::new(auto) else {
            return PageCheck::Failed;
        };
        let hwnd = HWND(entry.hwnd as *mut std::ffi::c_void);
        let Ok(root) = (unsafe { ops.auto.ElementFromHandle(hwnd) }) else {
            return PageCheck::Failed;
        };
        // Verify process ownership has not changed.
        if entry.pid != 0 && unsafe { root.CurrentProcessId() }.ok() != Some(entry.pid as i32) {
            return PageCheck::Failed;
        }
        // Try to re-locate the exact remembered Document element by runtime_id;
        // if not directly matched, fall back to checking the owning window root.
        let target = if !entry.runtime_id.is_empty() {
            let mut matched = None;
            if let Ok(doc_cond) = unsafe {
                ops.auto.CreatePropertyCondition(
                    UIA_ControlTypePropertyId,
                    &VARIANT::from(UIA_DocumentControlTypeId.0),
                )
            } && let Ok(arr) = unsafe { root.FindAll(TreeScope_Subtree, &doc_cond) }
                && let Ok(len) = unsafe { arr.Length() }
            {
                for i in 0..len.clamp(0, 64) {
                    if let Ok(doc) = unsafe { arr.GetElement(i) }
                        && read_runtime_id(&doc).as_deref() == Some(entry.runtime_id.as_slice())
                    {
                        matched = Some(doc);
                        break;
                    }
                }
            }
            matched.unwrap_or(root)
        } else {
            root
        };
        check_page(
            &target,
            &mut ops,
            PAGE_WALK_MAX_NODES,
            PAGE_WALK_DEADLINE_SECS,
        )
    }
}

fn live_is_trusted() -> bool {
    #[cfg(windows)]
    {
        win_uia::is_trusted()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn live_probe_focused(scope: MaskScope) -> FocusedField {
    #[cfg(windows)]
    {
        win_uia::probe_focused(scope)
    }
    #[cfg(not(windows))]
    {
        let _ = scope;
        FocusedField::NoAccess
    }
}

fn live_scan_secure(pid: u32) -> ScanResult {
    #[cfg(windows)]
    {
        win_uia::scan_secure(pid)
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        ScanResult::default()
    }
}

fn live_check_remembered_page(page_id: u64) -> PageCheck {
    #[cfg(windows)]
    {
        win_uia::check_remembered_page(page_id)
    }
    #[cfg(not(windows))]
    {
        let _ = page_id;
        PageCheck::Failed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const SECURE_RECT: MaskRect = MaskRect::new(10.0, 20.0, 100.0, 22.0);
    const WEB_BOX: MaskRect = MaskRect::new(5.0, 6.0, 70.0, 20.0);

    // -----------------------------------------------------------------------
    // Fake UIA tree for deterministic testing of every read/error/web path
    // -----------------------------------------------------------------------

    struct FakeTree {
        is_password: HashMap<u64, UiaRead<bool>>,
        control_type: HashMap<u64, UiaRead<String>>,
        framework_id: HashMap<u64, UiaRead<String>>,
        class_name: HashMap<u64, UiaRead<String>>,
        bounds: HashMap<u64, UiaRead<MaskRect>>,
        focused: HashMap<u64, UiaRead<u64>>,
        caret: HashMap<u64, UiaRead<u64>>,
        parent: HashMap<u64, UiaRead<u64>>,
        child_count: HashMap<u64, UiaRead<usize>>,
        children: HashMap<u64, UiaRead<Vec<u64>>>,
        search: HashMap<u64, UiaRead<Vec<u64>>>,
        focused_app: UiaRead<u64>,
        top_owner: Option<u32>,
        secure_input: bool,
        log: Vec<String>,
        clock: f64,
        tick: f64,
    }

    impl FakeTree {
        fn new() -> Self {
            Self {
                is_password: HashMap::new(),
                control_type: HashMap::new(),
                framework_id: HashMap::new(),
                class_name: HashMap::new(),
                bounds: HashMap::new(),
                focused: HashMap::new(),
                caret: HashMap::new(),
                parent: HashMap::new(),
                child_count: HashMap::new(),
                children: HashMap::new(),
                search: HashMap::new(),
                focused_app: UiaRead::Value(1),
                top_owner: None,
                secure_input: false,
                log: Vec::new(),
                clock: 0.0,
                tick: 0.0,
            }
        }

        fn field(&mut self, id: u64, secure: bool) {
            self.field_at(id, secure, WEB_BOX);
        }

        fn field_at(&mut self, id: u64, secure: bool, rect: MaskRect) {
            self.is_password.insert(id, UiaRead::Value(secure));
            self.control_type.insert(id, UiaRead::Value("Edit".into()));
            self.class_name.insert(id, UiaRead::Value(String::new()));
            self.bounds.insert(id, UiaRead::Value(rect));
        }

        fn web_doc(&mut self, id: u64) {
            self.control_type
                .insert(id, UiaRead::Value("Document".into()));
            self.framework_id
                .insert(id, UiaRead::Value("Chrome".into()));
            self.class_name
                .insert(id, UiaRead::Value("Chrome_RenderWidgetHostHWND".into()));
        }

        fn cannot_complete(top: Option<u32>) -> Self {
            let mut t = Self::new();
            t.focused_app = UiaRead::Failed(UiaReadError::CannotComplete);
            t.top_owner = top;
            t
        }

        fn with_page() -> Self {
            let mut t = Self::new();
            t.focused.insert(42, UiaRead::Value(2));
            t.web_doc(2);
            t
        }
    }

    impl UiaOps<u64> for FakeTree {
        fn focused_app(&mut self) -> UiaRead<u64> {
            self.log.push("focusedApp".into());
            self.focused_app.clone()
        }

        fn front_on_top(&mut self, front_pid: u32) -> bool {
            self.log.push("frontOnTop".into());
            self.top_owner == Some(front_pid)
        }

        fn secure_input_active(&mut self) -> bool {
            self.log.push("secureInput".into());
            self.secure_input
        }

        fn app_element(&mut self, pid: u32) -> UiaRead<u64> {
            self.log.push(format!("app {pid}"));
            UiaRead::Value(u64::from(pid))
        }

        fn set_timeout(&mut self, el: &u64) {
            self.log.push(format!("timeout {el}"));
        }

        fn focused_in(&mut self, container: &u64) -> UiaRead<u64> {
            self.log.push(format!("focused {container}"));
            self.focused
                .get(container)
                .cloned()
                .unwrap_or(UiaRead::Absent)
        }

        fn is_password(&mut self, el: &u64) -> UiaRead<bool> {
            self.is_password.get(el).cloned().unwrap_or(UiaRead::Absent)
        }

        fn control_type(&mut self, el: &u64) -> UiaRead<String> {
            self.control_type
                .get(el)
                .cloned()
                .unwrap_or(UiaRead::Absent)
        }

        fn framework_id(&mut self, el: &u64) -> UiaRead<String> {
            self.framework_id
                .get(el)
                .cloned()
                .unwrap_or(UiaRead::Absent)
        }

        fn class_name(&mut self, el: &u64) -> UiaRead<String> {
            self.class_name.get(el).cloned().unwrap_or(UiaRead::Absent)
        }

        fn bounds(&mut self, el: &u64) -> UiaRead<MaskRect> {
            self.bounds.get(el).cloned().unwrap_or(UiaRead::Absent)
        }

        fn caret_element(&mut self, web_area: &u64) -> UiaRead<u64> {
            self.log.push(format!("caret {web_area}"));
            self.caret.get(web_area).cloned().unwrap_or(UiaRead::Absent)
        }

        fn parent(&mut self, el: &u64) -> UiaRead<u64> {
            self.parent.get(el).cloned().unwrap_or(UiaRead::Absent)
        }

        fn child_count(&mut self, el: &u64) -> UiaRead<usize> {
            self.child_count
                .get(el)
                .cloned()
                .unwrap_or(UiaRead::Value(1))
        }

        fn same_element(&self, a: &u64, b: &u64) -> bool {
            a == b
        }

        fn element_id(&self, el: &u64) -> u64 {
            *el
        }

        fn on_opaque_page(&mut self, page: &u64) {
            self.log.push(format!("page {page}"));
        }

        fn on_empty_page(&mut self, app: &u64) {
            self.log.push(format!("emptyPage {app}"));
        }

        fn children(&mut self, el: &u64) -> UiaRead<Vec<u64>> {
            self.log.push(format!("children {el}"));
            self.children
                .get(el)
                .cloned()
                .unwrap_or_else(|| UiaRead::Value(Vec::new()))
        }

        fn search_text_fields(&mut self, page: &u64) -> UiaRead<Vec<u64>> {
            self.log.push(format!("search {page}"));
            self.search.get(page).cloned().unwrap_or(UiaRead::Absent)
        }

        fn now_secs(&mut self) -> f64 {
            self.clock += self.tick;
            self.clock
        }
    }

    // -----------------------------------------------------------------------
    // Harness for stateful SecureFieldMask verdict tests
    // -----------------------------------------------------------------------

    struct Harness {
        clock: Arc<Mutex<f64>>,
        trusted: Arc<AtomicBool>,
        scans: Arc<AtomicUsize>,
        queued: Arc<Mutex<Vec<BgTask>>>,
        self_queued: Arc<Mutex<Vec<BgTask>>>,
        logs: Arc<Mutex<Vec<String>>>,
        page_result: Arc<Mutex<PageCheck>>,
        checked_pages: Arc<Mutex<Vec<u64>>>,
        mask: SecureFieldMask,
    }

    impl Harness {
        fn new(
            focused: impl Fn(MaskScope) -> FocusedField + Send + Sync + 'static,
            scan_override: Option<Arc<dyn Fn(u32) -> ScanResult + Send + Sync>>,
        ) -> Self {
            let clock = Arc::new(Mutex::new(0.0f64));
            let trusted = Arc::new(AtomicBool::new(true));
            let scans = Arc::new(AtomicUsize::new(0));
            let queued: Arc<Mutex<Vec<BgTask>>> = Arc::new(Mutex::new(Vec::new()));
            let self_queued: Arc<Mutex<Vec<BgTask>>> = Arc::new(Mutex::new(Vec::new()));
            let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let page_result = Arc::new(Mutex::new(PageCheck::Clean));
            let checked_pages: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));

            let c = Arc::clone(&clock);
            let tr = Arc::clone(&trusted);
            let sc = Arc::clone(&scans);
            let q = Arc::clone(&queued);
            let sq = Arc::clone(&self_queued);
            let lg = Arc::clone(&logs);
            let pr = Arc::clone(&page_result);
            let cp = Arc::clone(&checked_pages);

            let scan_fn: Arc<dyn Fn(u32) -> ScanResult + Send + Sync> = scan_override
                .unwrap_or_else(|| {
                    Arc::new(move |pid| {
                        sc.fetch_add(1, Ordering::SeqCst);
                        ScanResult {
                            rects: if pid == 42 {
                                vec![MaskRect::new(10.0, 10.0, 5.0, 5.0)]
                            } else {
                                Vec::new()
                            },
                            capped: false,
                        }
                    })
                });

            let mask = SecureFieldMask::with_hooks(MaskHooks {
                trusted: Arc::new(move || tr.load(Ordering::SeqCst)),
                focused: Arc::new(focused),
                scan: scan_fn,
                check_page: Arc::new(move |page_id| {
                    cp.lock().unwrap().push(page_id);
                    *pr.lock().unwrap()
                }),
                now_secs: Arc::new(move || *c.lock().unwrap()),
                background: Arc::new(move |task| q.lock().unwrap().push(task)),
                self_scan_dispatch: Some(Arc::new(move |task| sq.lock().unwrap().push(task))),
                on_log: Some(Arc::new(move |line| lg.lock().unwrap().push(line))),
                own_pid: 9999,
                scan_ttl_secs: SCAN_TTL_SECS,
                page_ttl_secs: PAGE_TTL_SECS,
                page_refresh_secs: PAGE_REFRESH_SECS,
                trust_cache_secs: TRUST_CACHE_SECS,
            });

            Self {
                clock,
                trusted,
                scans,
                queued,
                self_queued,
                logs,
                page_result,
                checked_pages,
                mask,
            }
        }

        fn run_all(&self) {
            loop {
                let task = {
                    let mut q = self.queued.lock().unwrap();
                    if q.is_empty() {
                        None
                    } else {
                        Some(q.remove(0))
                    }
                };
                match task {
                    Some(t) => t(),
                    None => break,
                }
            }
        }

        fn run_self_all(&self) {
            loop {
                let task = {
                    let mut q = self.self_queued.lock().unwrap();
                    if q.is_empty() {
                        None
                    } else {
                        Some(q.remove(0))
                    }
                };
                match task {
                    Some(t) => t(),
                    None => break,
                }
            }
        }

        fn set_time(&self, t: f64) {
            *self.clock.lock().unwrap() = t;
        }
    }

    // -----------------------------------------------------------------------
    // 1. Pixel redaction & MaskRect validation
    // -----------------------------------------------------------------------

    #[test]
    fn bgra_redaction_blacks_out_valid_and_partial_fields_and_ignores_nan_and_offscreen() {
        // White 160x120 frame representing 80x60 pt area at (-240, 40) with scale 2.
        let mut bgra = vec![255u8; 160 * 120 * 4];
        let masks = [
            MaskRect::new(-220.0, 45.0, 20.0, 12.0), // inside frame -> (40, 10) 40x24 px
            MaskRect::new(-250.0, 80.0, 20.0, 15.0), // half off left edge
            MaskRect::new(500.0, 500.0, 50.0, 20.0), // off frame
            MaskRect::new(-230.0, 50.0, f64::NAN, 10.0), // NaN width
        ];
        assert!(redact_bgra_with_masks(
            &mut bgra,
            160,
            120,
            [-240.0, 40.0],
            2.0,
            &masks,
            0,
        ));
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 160 + x) * 4;
            [bgra[i], bgra[i + 1], bgra[i + 2], bgra[i + 3]]
        };
        assert_eq!(px(60, 20), [0, 0, 0, 255]);
        assert_eq!(px(8, 96), [0, 0, 0, 255]);
        assert_eq!(px(60, 96), [255, 255, 255, 255]);
        assert_eq!(px(150, 5), [255, 255, 255, 255]);
    }

    #[test]
    fn no_or_offscreen_fields_leave_frame_untouched() {
        let mut bgra = vec![255u8; 32 * 32 * 4];
        assert!(!redact_bgra_with_masks(
            &mut bgra,
            32,
            32,
            [0.0, 0.0],
            1.0,
            &[],
            4,
        ));
        assert!(!redact_bgra_with_masks(
            &mut bgra,
            32,
            32,
            [0.0, 0.0],
            1.0,
            &[MaskRect::new(200.0, 200.0, 10.0, 10.0)],
            4,
        ));
        assert!(bgra.iter().all(|&b| b == 255));
    }

    // -----------------------------------------------------------------------
    // 2. UiaRead & classify_focused error taxonomy
    // -----------------------------------------------------------------------

    #[test]
    fn only_no_value_and_unsupported_count_as_absent() {
        for status in [UiaStatus::NoValue, UiaStatus::Unsupported] {
            assert_eq!(UiaRead::<u32>::from_status(status, None), UiaRead::Absent);
        }
        for err in [
            UiaReadError::CannotComplete,
            UiaReadError::Failure,
            UiaReadError::AccessDenied,
            UiaReadError::ElementNotAvailable,
            UiaReadError::NotImplemented,
            UiaReadError::InvalidArgument,
        ] {
            assert_eq!(
                UiaRead::<u32>::from_status(UiaStatus::Error(err), None),
                UiaRead::Failed(err)
            );
        }
        // Success with None cannot be trusted as Absent.
        assert_eq!(
            UiaRead::<u32>::from_status(UiaStatus::Success, None),
            UiaRead::Failed(UiaReadError::Failure)
        );
    }

    #[test]
    fn classify_password_ordinary_and_error_cases() {
        // Password via IsPassword=true
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Value(true),
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Absent,
                |_| UiaRead::Value(SECURE_RECT),
            ),
            FocusedField::Secure(SECURE_RECT)
        );
        // Password via WPF/WinUI PasswordBox class name even if IsPassword absent
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Absent,
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Value("Microsoft.UI.Xaml.Controls.PasswordBox".into()),
                |_| UiaRead::Value(SECURE_RECT),
            ),
            FocusedField::Secure(SECURE_RECT)
        );
        // Absent focus or ordinary control -> None
        assert_eq!(
            classify_focused(
                UiaRead::<u64>::Absent,
                |_| UiaRead::Value(true),
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Absent,
                |_| UiaRead::Value(SECURE_RECT),
            ),
            FocusedField::None
        );
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Value(false),
                |_| UiaRead::Value("Button".into()),
                |_| UiaRead::Value(String::new()),
                |_| UiaRead::Value(SECURE_RECT),
            ),
            FocusedField::None
        );
        // Every non-AccessDenied error is Unknown
        for err in [
            UiaReadError::CannotComplete,
            UiaReadError::Failure,
            UiaReadError::ElementNotAvailable,
            UiaReadError::NotImplemented,
            UiaReadError::InvalidArgument,
        ] {
            assert_eq!(
                classify_focused(
                    UiaRead::<u64>::Failed(err),
                    |_| UiaRead::Value(false),
                    |_| UiaRead::Absent,
                    |_| UiaRead::Absent,
                    |_| UiaRead::Value(SECURE_RECT),
                ),
                FocusedField::Unknown
            );
            assert_eq!(
                classify_focused(
                    UiaRead::Value(1u64),
                    |_| UiaRead::Failed(err),
                    |_| UiaRead::Absent,
                    |_| UiaRead::Absent,
                    |_| UiaRead::Value(SECURE_RECT),
                ),
                FocusedField::Unknown
            );
            assert_eq!(
                classify_focused(
                    UiaRead::Value(1u64),
                    |_| UiaRead::Value(false),
                    |_| UiaRead::Failed(err),
                    |_| UiaRead::Absent,
                    |_| UiaRead::Value(SECURE_RECT),
                ),
                FocusedField::Unknown
            );
        }
        // AccessDenied is always NoAccess
        assert_eq!(
            classify_focused(
                UiaRead::<u64>::Failed(UiaReadError::AccessDenied),
                |_| UiaRead::Absent,
                |_| UiaRead::Absent,
                |_| UiaRead::Absent,
                |_| UiaRead::Absent,
            ),
            FocusedField::NoAccess
        );
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Value(true),
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Absent,
                |_| UiaRead::Failed(UiaReadError::AccessDenied),
            ),
            FocusedField::NoAccess
        );
    }

    #[test]
    fn bad_missing_or_failed_bounds_hold_frame() {
        let bad_rects = [
            MaskRect::new(1.0, 1.0, f64::NAN, 10.0),
            MaskRect::new(f64::NAN, 1.0, 10.0, 10.0),
            MaskRect::new(1.0, f64::INFINITY, 10.0, 10.0),
            MaskRect::new(1.0, 1.0, 0.0, 10.0),
            MaskRect::new(1.0, 1.0, 10.0, -3.0),
        ];
        for rect in bad_rects {
            assert_eq!(
                classify_focused(
                    UiaRead::Value(1u64),
                    |_| UiaRead::Value(true),
                    |_| UiaRead::Value("Edit".into()),
                    |_| UiaRead::Absent,
                    |_| UiaRead::Value(rect),
                ),
                FocusedField::NoBounds
            );
        }
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Value(true),
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Absent,
                |_| UiaRead::Absent,
            ),
            FocusedField::NoBounds
        );
        assert_eq!(
            classify_focused(
                UiaRead::Value(1u64),
                |_| UiaRead::Value(true),
                |_| UiaRead::Value("Edit".into()),
                |_| UiaRead::Absent,
                |_| UiaRead::Failed(UiaReadError::CannotComplete),
            ),
            FocusedField::NoBounds
        );
    }

    // -----------------------------------------------------------------------
    // 3. Whole-screen focus, Private mode, and fallback safety (#1217)
    // -----------------------------------------------------------------------

    #[test]
    fn whole_screen_and_private_mode_set_timeout_before_focus_read() {
        let mut t = FakeTree::new();
        t.focused.insert(1, UiaRead::Value(10));
        t.field(10, true);
        assert_eq!(
            focused_field(MaskScope::Screen { front_pid: None }, &mut t),
            FocusedField::Secure(WEB_BOX)
        );
        assert_eq!(
            &t.log[..4],
            &["focusedApp", "timeout 1", "focused 1", "timeout 10"]
        );

        let mut priv_t = FakeTree::new();
        priv_t.focused.insert(42, UiaRead::Value(10));
        priv_t.field(10, true);
        assert_eq!(
            focused_field(MaskScope::App(42), &mut priv_t),
            FocusedField::Secure(WEB_BOX)
        );
        assert_eq!(
            &priv_t.log[..4],
            &["app 42", "timeout 42", "focused 42", "timeout 10"]
        );
        assert!(!priv_t.log.contains(&"focusedApp".to_string()));
    }

    #[test]
    fn fallback_runs_only_on_cannot_complete_when_front_is_on_top() {
        let mut t = FakeTree::cannot_complete(Some(42));
        t.focused.insert(42, UiaRead::Value(10));
        t.field(10, true);
        assert_eq!(
            focused_field(
                MaskScope::Screen {
                    front_pid: Some(42)
                },
                &mut t
            ),
            FocusedField::Secure(WEB_BOX)
        );
        assert_eq!(
            &t.log[..6],
            &[
                "focusedApp",
                "frontOnTop",
                "app 42",
                "timeout 42",
                "focused 42",
                "timeout 10"
            ]
        );

        // Another app on top -> held, front app never asked.
        for top in [Some(7), None] {
            let mut other = FakeTree::cannot_complete(top);
            other.focused.insert(42, UiaRead::Value(10));
            other.field(10, false);
            assert_eq!(
                focused_field(
                    MaskScope::Screen {
                        front_pid: Some(42)
                    },
                    &mut other
                ),
                FocusedField::Unknown
            );
            assert!(!other.log.contains(&"app 42".to_string()));
        }

        // Absent focus in fallback -> Unknown (focus may be in another process).
        let mut absent = FakeTree::cannot_complete(Some(42));
        assert_eq!(
            focused_field(
                MaskScope::Screen {
                    front_pid: Some(42)
                },
                &mut absent
            ),
            FocusedField::Unknown
        );

        // Other errors never trigger fallback.
        for err in [
            UiaReadError::Failure,
            UiaReadError::NotImplemented,
            UiaReadError::ElementNotAvailable,
        ] {
            let mut fail = FakeTree::new();
            fail.focused_app = UiaRead::Failed(err);
            fail.top_owner = Some(42);
            fail.focused.insert(42, UiaRead::Value(10));
            fail.field(10, false);
            assert_eq!(
                focused_field(
                    MaskScope::Screen {
                        front_pid: Some(42)
                    },
                    &mut fail
                ),
                FocusedField::Unknown
            );
            assert!(!fail.log.contains(&"app 42".to_string()));
        }
    }

    #[test]
    fn secure_input_holds_fallback_unless_password_field_found() {
        let mut plain = FakeTree::cannot_complete(Some(42));
        plain.secure_input = true;
        plain.focused.insert(42, UiaRead::Value(10));
        plain.field(10, false);
        assert_eq!(
            focused_field(
                MaskScope::Screen {
                    front_pid: Some(42)
                },
                &mut plain
            ),
            FocusedField::Unknown
        );

        let mut secure = FakeTree::cannot_complete(Some(42));
        secure.secure_input = true;
        secure.focused.insert(42, UiaRead::Value(10));
        secure.field(10, true);
        assert_eq!(
            focused_field(
                MaskScope::Screen {
                    front_pid: Some(42)
                },
                &mut secure
            ),
            FocusedField::Secure(WEB_BOX)
        );

        // Normal path does not consult secure_input.
        let mut normal = FakeTree::new();
        normal.secure_input = true;
        normal.focused.insert(1, UiaRead::Value(10));
        normal.field(10, false);
        assert_eq!(
            focused_field(MaskScope::Screen { front_pid: Some(1) }, &mut normal),
            FocusedField::None
        );
        assert!(!normal.log.contains(&"secureInput".to_string()));
    }

    // -----------------------------------------------------------------------
    // 4. Web-area focus, caret climbing, nested frames, and hidden pages
    // -----------------------------------------------------------------------

    #[test]
    fn web_focus_resolves_direct_focus_caret_parent_and_nested_frames() {
        // Page's own focus answers directly -> caret not queried.
        let mut t = FakeTree::with_page();
        t.focused.insert(2, UiaRead::Value(10));
        t.field(10, true);
        assert_eq!(
            focused_field(MaskScope::App(42), &mut t),
            FocusedField::Secure(WEB_BOX)
        );
        assert!(!t.log.contains(&"caret 2".to_string()));

        // Page reports itself focused -> caret finds password field.
        let mut c = FakeTree::with_page();
        c.focused.insert(2, UiaRead::Value(2));
        c.caret.insert(2, UiaRead::Value(10));
        c.field(10, true);
        assert_eq!(
            focused_field(MaskScope::App(42), &mut c),
            FocusedField::Secure(WEB_BOX)
        );

        // Caret inside text leaf -> climbs up to 3 parents to password field.
        let mut leaf = FakeTree::with_page();
        leaf.caret.insert(2, UiaRead::Value(11));
        leaf.control_type.insert(11, UiaRead::Value("Text".into()));
        leaf.parent.insert(11, UiaRead::Value(12));
        leaf.control_type.insert(12, UiaRead::Value("Group".into()));
        leaf.parent.insert(12, UiaRead::Value(10));
        leaf.field(10, true);
        assert_eq!(
            focused_field(MaskScope::App(42), &mut leaf),
            FocusedField::Secure(WEB_BOX)
        );

        // Nested iframe -> resolved in turn.
        let mut iframe = FakeTree::with_page();
        iframe.focused.insert(2, UiaRead::Value(3));
        iframe.web_doc(3);
        iframe.focused.insert(3, UiaRead::Value(10));
        iframe.field(10, true);
        assert_eq!(
            focused_field(MaskScope::App(42), &mut iframe),
            FocusedField::Secure(WEB_BOX)
        );

        // Native Notepad RichEdit Document is NOT treated as a web area.
        let mut notepad = FakeTree::new();
        notepad.focused.insert(42, UiaRead::Value(20));
        notepad
            .control_type
            .insert(20, UiaRead::Value("Document".into()));
        notepad
            .framework_id
            .insert(20, UiaRead::Value("Win32".into()));
        notepad
            .class_name
            .insert(20, UiaRead::Value("RichEditD2DPT".into()));
        notepad.child_count.insert(20, UiaRead::Value(0));
        assert_eq!(
            focused_field(MaskScope::App(42), &mut notepad),
            FocusedField::None
        );
    }

    #[test]
    fn web_focus_fails_closed_on_empty_page_errors_and_deep_frames() {
        // Empty page triggers on_empty_page and returns HiddenPage.
        for empty in [UiaRead::Value(0), UiaRead::Absent] {
            let mut t = FakeTree::with_page();
            t.child_count.insert(2, empty);
            assert_eq!(
                focused_field(MaskScope::App(42), &mut t),
                FocusedField::HiddenPage
            );
            assert!(t.log.contains(&"emptyPage 42".to_string()));
            assert!(!t.log.contains(&"focused 2".to_string()));
        }

        // Opaque page reports WebArea with its identity.
        let mut opaque = FakeTree::with_page();
        assert_eq!(
            focused_field(MaskScope::App(42), &mut opaque),
            FocusedField::WebArea { page_id: 2 }
        );
        assert!(opaque.log.contains(&"page 2".to_string()));

        // Failed read on web path -> Unknown (or NoAccess for AccessDenied).
        let mut broken = FakeTree::with_page();
        broken
            .caret
            .insert(2, UiaRead::Failed(UiaReadError::CannotComplete));
        assert_eq!(
            focused_field(MaskScope::App(42), &mut broken),
            FocusedField::Unknown
        );

        let mut denied = FakeTree::with_page();
        denied
            .focused
            .insert(2, UiaRead::Failed(UiaReadError::AccessDenied));
        assert_eq!(
            focused_field(MaskScope::App(42), &mut denied),
            FocusedField::NoAccess
        );

        // Frames nested past MAX_WEB_FRAME_DEPTH -> Unknown.
        let mut deep = FakeTree::with_page();
        for id in 2..8u64 {
            deep.web_doc(id);
            deep.focused.insert(id, UiaRead::Value(id + 1));
        }
        assert_eq!(
            focused_field(MaskScope::App(42), &mut deep),
            FocusedField::Unknown
        );
    }

    // -----------------------------------------------------------------------
    // 5. Single-page check (search fast-path & bounded walk)
    // -----------------------------------------------------------------------

    #[test]
    fn check_page_uses_search_and_respects_caps_and_failures() {
        let mut t = FakeTree::with_page();
        t.field(10, false);
        t.field(11, true);
        t.search.insert(2, UiaRead::Value(vec![10, 11]));
        assert_eq!(check_page(&2, &mut t, 3000, 0.3), PageCheck::Found);

        t.search.insert(2, UiaRead::Value(vec![10]));
        assert_eq!(check_page(&2, &mut t, 3000, 0.3), PageCheck::Clean);
        assert!(!t.log.iter().any(|l| l.starts_with("children")));

        t.search
            .insert(2, UiaRead::Failed(UiaReadError::CannotComplete));
        assert_eq!(check_page(&2, &mut t, 3000, 0.3), PageCheck::Failed);

        t.search.insert(
            2,
            UiaRead::Value((100..100 + SEARCH_LIMIT as u64).collect()),
        );
        assert_eq!(check_page(&2, &mut t, 3000, 0.3), PageCheck::Capped);

        // Without search support -> bounded subtree walk.
        let mut walk = FakeTree::with_page();
        walk.children.insert(2, UiaRead::Value((3..50).collect()));
        for id in 3..50u64 {
            walk.control_type.insert(id, UiaRead::Value("Group".into()));
        }
        assert_eq!(check_page(&2, &mut walk, 10, 0.3), PageCheck::Capped);
        walk.tick = 0.1;
        assert_eq!(check_page(&2, &mut walk, 3000, 0.3), PageCheck::Capped);
        walk.tick = 0.0;
        assert_eq!(check_page(&2, &mut walk, 3000, 0.3), PageCheck::Clean);
        walk.field(49, true);
        assert_eq!(check_page(&2, &mut walk, 3000, 0.3), PageCheck::Found);
    }

    // -----------------------------------------------------------------------
    // 6. Bounded scan prioritizes web areas & skips children of password fields
    // -----------------------------------------------------------------------

    #[test]
    fn scan_secure_tree_prioritizes_web_areas_and_never_descends_into_password_children() {
        let mut t = FakeTree::new();
        t.control_type.insert(1, UiaRead::Value("Window".into()));
        t.children.insert(1, UiaRead::Value(vec![2, 3]));
        t.web_doc(2);
        t.children.insert(2, UiaRead::Value(vec![10]));
        t.field_at(10, true, SECURE_RECT);
        // Secret child under password field must never be visited.
        t.children.insert(10, UiaRead::Value(vec![11]));
        t.control_type.insert(11, UiaRead::Value("Text".into()));

        t.control_type.insert(3, UiaRead::Value("Group".into()));
        t.children.insert(3, UiaRead::Value(vec![20, 21, 22]));

        // Tight budget of 3 nodes still finds the password field inside the web area first!
        let res = scan_secure_tree(vec![1], &mut t, 3, 1.0);
        assert_eq!(res.rects, vec![SECURE_RECT]);
        assert!(res.capped);
        assert!(!t.log.contains(&"children 10".to_string()));
    }

    // -----------------------------------------------------------------------
    // 7. Windows z-order front_is_on_top & taskbar strips
    // -----------------------------------------------------------------------

    #[test]
    fn front_is_on_top_enforces_exact_system_paths_and_taskbar_bounds() {
        let paths = |pid: u32| -> Option<String> {
            match pid {
                30 => Some(r"C:\Windows\explorer.exe".into()),
                31 => Some(r"C:\Windows\System32\dwm.exe".into()),
                40 => Some(r"C:\Users\alice\AppData\explorer.exe".into()),
                41 => None,
                _ => Some(r"C:\Program Files\App\app.exe".into()),
            }
        };

        let monitors = [
            (
                MaskRect::new(0.0, 0.0, 1920.0, 1080.0),
                MaskRect::new(0.0, 0.0, 1920.0, 1040.0),
            ),
            (
                MaskRect::new(1920.0, 0.0, 1920.0, 1080.0),
                MaskRect::new(1920.0, 0.0, 1920.0, 1048.0),
            ),
        ];
        let bars = taskbar_strips_from_monitors(&monitors);
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0], MaskRect::new(0.0, 1040.0, 1920.0, 40.0));
        assert_eq!(bars[1], MaskRect::new(1920.0, 1048.0, 1920.0, 32.0));

        let front = WindowLayerEntry::new(
            42,
            "Chrome_WidgetWin_1",
            MaskRect::new(0.0, 0.0, 800.0, 600.0),
        );
        let own =
            WindowLayerEntry::new(1, "SkyStrikeOverlay", MaskRect::new(0.0, 0.0, 800.0, 600.0));
        let real_tray = WindowLayerEntry {
            owner_name: Some("explorer.exe".into()),
            ..WindowLayerEntry::new(30, "Shell_TrayWnd", bars[0])
        };
        let real_dwm = WindowLayerEntry {
            owner_name: Some("dwm.exe".into()),
            ..WindowLayerEntry::new(31, "Dwm", MaskRect::new(0.0, 0.0, 1920.0, 1080.0))
        };
        let mut invisible =
            WindowLayerEntry::new(9, "Popup", MaskRect::new(0.0, 0.0, 300.0, 300.0));
        invisible.alpha = 0;

        assert!(front_is_on_top(
            &[own, invisible, real_dwm, real_tray, front.clone()],
            42,
            1,
            &bars,
            &paths
        ));

        // Spoofed explorer.exe from user dir -> rejected!
        let spoof_tray = WindowLayerEntry {
            owner_name: Some("explorer.exe".into()),
            ..WindowLayerEntry::new(40, "Shell_TrayWnd", bars[0])
        };
        assert!(!front_is_on_top(
            &[spoof_tray, front.clone()],
            42,
            1,
            &bars,
            &paths
        ));

        // Unreadable path -> rejected!
        let unreadable = WindowLayerEntry {
            owner_name: Some("explorer.exe".into()),
            ..WindowLayerEntry::new(41, "Shell_TrayWnd", bars[0])
        };
        assert!(!front_is_on_top(
            &[unreadable, front.clone()],
            42,
            1,
            &bars,
            &paths
        ));

        // Password manager quick panel above front -> rejected!
        let pw_panel = WindowLayerEntry::new(
            7,
            "1PasswordQuickAccess",
            MaskRect::new(400.0, 200.0, 360.0, 420.0),
        );
        assert!(!front_is_on_top(
            &[pw_panel, front.clone()],
            42,
            1,
            &bars,
            &paths
        ));

        // Non-activating tray icon inside taskbar strip -> allowed.
        let mut tray_icon =
            WindowLayerEntry::new(7, "TrayIcon", MaskRect::new(1700.0, 1044.0, 24.0, 32.0));
        tray_icon.topmost = true;
        tray_icon.no_activate = true;
        assert!(front_is_on_top(
            &[tray_icon, front.clone()],
            42,
            1,
            &bars,
            &paths
        ));

        // Popup above taskbar strip -> rejected even if topmost + no_activate.
        let mut tray_popup =
            WindowLayerEntry::new(7, "TrayPopup", MaskRect::new(1500.0, 600.0, 360.0, 440.0));
        tray_popup.topmost = true;
        tray_popup.no_activate = true;
        assert!(!front_is_on_top(&[tray_popup, front], 42, 1, &bars, &paths));
    }

    // -----------------------------------------------------------------------
    // 8. Verdicts, caching, opaque-page caching, and hold messages
    // -----------------------------------------------------------------------

    #[test]
    fn verdicts_mask_focused_cache_scans_and_respect_trust() {
        let h = Harness::new(
            |_| FocusedField::Secure(MaskRect::new(1.0, 1.0, 5.0, 5.0)),
            None,
        );
        assert_eq!(
            h.mask.verdict(MaskScope::Screen {
                front_pid: Some(42)
            }),
            Verdict::Mask(vec![MaskRect::new(1.0, 1.0, 5.0, 5.0)])
        );
        assert_eq!(h.queued.lock().unwrap().len(), 1);
        assert_eq!(h.scans.load(Ordering::SeqCst), 0);
        h.run_all();
        h.set_time(0.2);
        let Verdict::Mask(two) = h.mask.verdict(MaskScope::Screen {
            front_pid: Some(42),
        }) else {
            panic!("expected mask");
        };
        assert_eq!(two.len(), 2);
        assert!(h.queued.lock().unwrap().is_empty());

        // Stale scan queues a refresh while continuing to return cached rects.
        h.set_time(0.6);
        let _ = h.mask.verdict(MaskScope::Screen {
            front_pid: Some(42),
        });
        assert_eq!(h.queued.lock().unwrap().len(), 1);
        h.queued.lock().unwrap().clear();

        // Different app never receives pid 42's cached password rects.
        assert_eq!(
            h.mask.verdict(MaskScope::App(7)),
            Verdict::Mask(vec![MaskRect::new(1.0, 1.0, 5.0, 5.0)])
        );

        // Own PID uses self_scan_dispatch.
        let own = Harness::new(|_| FocusedField::Secure(SECURE_RECT), None);
        let _ = own.mask.verdict(MaskScope::App(9999));
        assert_eq!(own.self_queued.lock().unwrap().len(), 1);
        assert!(own.queued.lock().unwrap().is_empty());
        own.run_self_all();

        // Untrusted holds without probing; trusted again after cache TTL.
        let probes = Arc::new(AtomicUsize::new(0));
        let p_clone = Arc::clone(&probes);
        let ut = Harness::new(
            move |_| {
                p_clone.fetch_add(1, Ordering::SeqCst);
                FocusedField::None
            },
            None,
        );
        ut.trusted.store(false, Ordering::SeqCst);
        assert_eq!(
            ut.mask.verdict(MaskScope::Screen {
                front_pid: Some(42)
            }),
            Verdict::Hold(HoldReason::NoAccess)
        );
        assert_eq!(probes.load(Ordering::SeqCst), 0);
        ut.trusted.store(true, Ordering::SeqCst);
        ut.set_time(1.5);
        assert_eq!(
            ut.mask.verdict(MaskScope::Screen { front_pid: None }),
            Verdict::Mask(Vec::new())
        );
    }

    #[test]
    fn opaque_page_holds_until_checked_clean_and_expires_after_page_ttl() {
        let page_id = Arc::new(Mutex::new(2u64));
        let pid_clone = Arc::clone(&page_id);
        let h = Harness::new(
            move |_| FocusedField::WebArea {
                page_id: *pid_clone.lock().unwrap(),
            },
            None,
        );
        // First frame of page 2: held while check is queued.
        assert_eq!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Hold(HoldReason::WebFieldUnknown)
        );
        h.run_all();
        assert_eq!(*h.checked_pages.lock().unwrap(), vec![2]);

        // Now clean -> flows with app's scanned fields.
        assert_eq!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Mask(vec![MaskRect::new(10.0, 10.0, 5.0, 5.0)])
        );

        // At 0.6 s (> page_refresh, < page_ttl): keeps flowing while re-checking.
        h.set_time(0.6);
        assert!(matches!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Mask(_)
        ));
        assert!(!h.queued.lock().unwrap().is_empty());
        // Drop queued re-check so it never completes; after 1.1 s -> held again.
        h.queued.lock().unwrap().clear();
        h.set_time(1.1);
        assert_eq!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Hold(HoldReason::WebFieldUnknown)
        );

        // Switching to page 9 holds independently even if page 2 was clean.
        *page_id.lock().unwrap() = 9;
        assert_eq!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Hold(HoldReason::WebFieldUnknown)
        );

        // Capped page check -> WebPageTooLarge.
        *h.page_result.lock().unwrap() = PageCheck::Capped;
        h.run_all();
        assert_eq!(
            h.mask.verdict(MaskScope::App(42)),
            Verdict::Hold(HoldReason::WebPageTooLarge)
        );
    }

    #[test]
    fn capped_scan_is_logged_once_per_app() {
        let h = Harness::new(
            |_| FocusedField::None,
            Some(Arc::new(|_| ScanResult {
                rects: Vec::new(),
                capped: true,
            })),
        );
        let _ = h.mask.verdict(MaskScope::Screen {
            front_pid: Some(42),
        });
        h.run_all();
        h.set_time(1.0);
        let _ = h.mask.verdict(MaskScope::Screen {
            front_pid: Some(42),
        });
        h.run_all();
        let logs = h.logs.lock().unwrap();
        assert_eq!(logs.len(), 1);
        assert!(logs[0].contains("stopped at its limit"));
    }

    #[test]
    fn hold_reasons_and_overlay_text_preserve_privacy_invariants() {
        let all = [
            HoldReason::FocusedUnknown,
            HoldReason::NoBounds,
            HoldReason::NoAccess,
            HoldReason::WebFieldUnknown,
            HoldReason::WebPageTooLarge,
            HoldReason::WebPageHidden,
        ];
        let overlays: HashSet<&str> = all.iter().map(|r| r.overlay_text()).collect();
        assert_eq!(overlays.len(), all.len());
        for h in all {
            assert!(h.reason().starts_with("frame held:"));
            assert!(h.reason().len() <= 200);
            assert_eq!(
                h.overlay_text().contains("a password field"),
                h == HoldReason::NoBounds,
                "unexpected password-field wording for {h:?}"
            );
        }

        // HiddenPage verdict maps to WebPageHidden without starting a background scan.
        let hidden = Harness::new(|_| FocusedField::HiddenPage, None);
        assert_eq!(
            hidden.mask.verdict(MaskScope::App(42)),
            Verdict::Hold(HoldReason::WebPageHidden)
        );
        assert_eq!(
            hidden.mask.verdict(MaskScope::Screen { front_pid: None }),
            Verdict::Hold(HoldReason::WebPageHidden)
        );
        assert!(hidden.queued.lock().unwrap().is_empty());
    }

    #[test]
    fn mask_rect_and_uia_helpers_validate_and_hash_deterministically() {
        assert_eq!(
            MaskRect::new(10.2, 20.8, 100.1, 22.4).to_ltrb_i32(),
            Some([10, 20, 111, 44])
        );
        assert_eq!(MaskRect::new(0.0, 0.0, 0.0, 10.0).to_ltrb_i32(), None);
        assert_eq!(MaskRect::new(f64::NAN, 0.0, 10.0, 10.0).to_ltrb_i32(), None);
        assert_eq!(hash_runtime_id(&[42, -7, 1]), hash_runtime_id(&[42, -7, 1]));
        assert_ne!(hash_runtime_id(&[42, -7, 1]), hash_runtime_id(&[42, -7, 2]));
        assert_eq!(uia_control_type_label(50004), "Edit");
        assert_eq!(uia_control_type_label(50030), "Document");
        assert_eq!(uia_control_type_label(99999), "Other");
    }

    // -----------------------------------------------------------------------
    // 9. Chromium/Electron manual ledger & crash recovery persistence
    // -----------------------------------------------------------------------

    #[test]
    fn manual_ledger_retries_failures_and_persists_crash_recovery() {
        assert!(wants_manual_accessibility(
            Some(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            false
        ));
        assert!(wants_manual_accessibility(Some("msedge.exe"), false));
        assert!(!wants_manual_accessibility(Some("notepad.exe"), false));
        assert!(wants_manual_accessibility(Some("slack.exe"), true));

        let mut sets = 0usize;
        assert_eq!(
            turn_on(
                &1,
                |_| UiaRead::Value(true),
                |_| {
                    sets += 1;
                    true
                }
            ),
            FlagOutcome::AlreadyOn
        );
        assert_eq!(sets, 0);
        assert_eq!(
            turn_on(
                &1,
                |_| UiaRead::Value(false),
                |_| {
                    sets += 1;
                    true
                }
            ),
            FlagOutcome::Flipped
        );
        assert_eq!(sets, 1);

        let mut ledger = ManualLedger::new();
        let id = ProcessInstance::new(600, 100);
        assert!(ledger.due(id, 0.0));
        assert!(!ledger.record(id, FlagOutcome::Failed, 0.0));
        assert!(!ledger.due(id, 1.0));
        assert!(ledger.due(id, MANUAL_RETRY_AFTER_SECS));
        assert!(ledger.record(id, FlagOutcome::Flipped, 2.0));
        assert!(!ledger.due(id, 100.0));
        // Recycled PID with different creation_time_100ns is due again.
        assert!(ledger.due(ProcessInstance::new(600, 999), 100.0));

        // Crash recovery round-trip & row cap
        let dir = std::env::temp_dir().join(format!(
            "skystrike-ff-secure-mask-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("manual-uia.json");

        let alive = ProcessInstance::new(501, 10);
        let restarted = ProcessInstance::new(502, 10);
        let gone = ProcessInstance::new(503, 10);
        save_flipped(&[alive, restarted, gone], &file);
        assert_eq!(load_flipped(&file), vec![alive, restarted, gone]);

        let mut restored = Vec::new();
        restore_after_crash(
            &file,
            &|pid| match pid {
                501 => Some(alive),
                502 => Some(ProcessInstance::new(502, 99)),
                _ => None,
            },
            &mut |pid| restored.push(pid),
        );
        assert_eq!(restored, vec![501]);
        assert!(!file.exists());

        // Capped at MAX_SAVED_MANUAL_ROWS (newest kept).
        let many: Vec<ProcessInstance> = (0..100u32)
            .map(|i| ProcessInstance::new(700 + i, 1))
            .collect();
        save_flipped(&many, &file);
        let loaded = load_flipped(&file);
        assert_eq!(loaded.len(), MAX_SAVED_MANUAL_ROWS);
        assert_eq!(loaded, many[100 - MAX_SAVED_MANUAL_ROWS..]);

        // Empty removes file; malformed returns empty.
        save_flipped(&[], &file);
        assert!(!file.exists());
        std::fs::write(&file, b"not json").unwrap();
        assert!(load_flipped(&file).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // 10. HoldTracker & BoundedProber hung-app protection
    // -----------------------------------------------------------------------

    #[test]
    fn hold_tracker_reports_once_per_reason_and_clears_on_resume() {
        let mut tracker = HoldTracker::new(2.0);
        let u1 = tracker.observe(&Verdict::Hold(HoldReason::NoBounds), 10.0);
        assert_eq!(u1.log_line.as_deref(), Some(HoldReason::NoBounds.reason()));
        assert_eq!(u1.report_change, None);
        assert_eq!(tracker.hold_since(), Some(10.0));

        let u2 = tracker.observe(&Verdict::Hold(HoldReason::NoBounds), 12.0);
        assert_eq!(u2.log_line, None);
        assert_eq!(u2.report_change, Some(Some((HoldReason::NoBounds, 10.0))));

        // Duplicate while still held emits nothing.
        let u3 = tracker.observe(&Verdict::Hold(HoldReason::NoBounds), 13.0);
        assert_eq!(u3.log_line, None);
        assert_eq!(u3.report_change, None);

        // Reason changes -> reported once.
        let u4 = tracker.observe(&Verdict::Hold(HoldReason::NoAccess), 14.0);
        assert_eq!(u4.log_line.as_deref(), Some(HoldReason::NoAccess.reason()));
        assert_eq!(u4.report_change, Some(Some((HoldReason::NoAccess, 10.0))));

        // Frames resume -> clears hold and logs resume.
        let u5 = tracker.observe(&Verdict::Mask(Vec::new()), 15.0);
        assert!(u5.log_line.as_deref().unwrap().contains("frames resumed"));
        assert_eq!(u5.report_change, Some(None));
        assert_eq!(tracker.hold_since(), None);
    }

    #[test]
    fn hung_probe_never_stalls_capture_and_recovers_when_released() {
        let prober = BoundedProber::new();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g_bg = Arc::clone(&gate);

        let start = Instant::now();
        let r1 = prober.run(Duration::from_millis(60), move || {
            let (lock, cv) = &*g_bg;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            FocusedField::None
        });
        assert_eq!(r1, FocusedField::Unknown);
        assert!(start.elapsed() < Duration::from_millis(400));

        // While stuck, subsequent frames fail closed immediately.
        let again = Instant::now();
        assert_eq!(
            prober.run(Duration::from_millis(60), || FocusedField::None),
            FocusedField::Unknown
        );
        assert!(again.elapsed() < Duration::from_millis(40));

        // Release the stuck probe and confirm normal probing resumes.
        {
            let (lock, cv) = &*gate;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        let mut answered = FocusedField::Unknown;
        for _ in 0..50 {
            answered = prober.run(Duration::from_millis(60), || {
                FocusedField::Secure(SECURE_RECT)
            });
            if answered != FocusedField::Unknown {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(answered, FocusedField::Secure(SECURE_RECT));
    }
}
