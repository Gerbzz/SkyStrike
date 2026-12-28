//! Top-level window z-order enumeration, Store/UWP frame attribution, shell
//! filtering, occlusion geometry, and background keyboard target selection.
//!
//! All decision logic operates on OS-neutral structs (`RawWindow`, `WindowInfo`,
//! `ChildWindow`) so it is fully unit-testable on any platform. Under
//! `#[cfg(windows)]`, live Win32 helpers read raw properties via `EnumWindows`,
//! `EnumChildWindows`, `GetWindowThreadProcessId`, `IsWindowVisible`, `IsIconic`,
//! `DwmGetWindowAttribute` (`DWMWA_CLOAKED`, `DWMWA_EXTENDED_FRAME_BOUNDS`),
//! `GetClassNameW`, `GetWindowDisplayAffinity`, and `GetProcessTimes`.

use skystrike_core::WindowIdentity;

/// Process identity pinned by `(pid, start_time)` (`GetProcessTimes` creation
/// `FILETIME`) so a recycled PID never hijacks a `--private APP` session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetBinding {
    pub pid: u32,
    /// Process creation time (`FILETIME` 100 ns ticks since 1601-01-01).
    pub start_time: u64,
}

impl TargetBinding {
    /// Converts a core [`WindowIdentity`] into a process [`TargetBinding`].
    pub fn from_window_identity(identity: WindowIdentity) -> Self {
        Self {
            pid: identity.pid,
            start_time: identity.creation_time_100ns,
        }
    }

    /// Pairs this process binding with a specific `hwnd` as a [`WindowIdentity`].
    pub fn with_hwnd(self, hwnd: isize) -> WindowIdentity {
        WindowIdentity {
            hwnd,
            pid: self.pid,
            creation_time_100ns: self.start_time,
        }
    }
}

/// Answers whether a PID still belongs to the same live process instance.
pub trait ProcessProbe {
    fn start_time(&self, pid: u32) -> Option<u64>;
}

/// A top-level window as the OS lists it, with bounds `[x, y, w, h]` in global
/// desktop coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowInfo {
    pub owner: TargetBinding,
    pub rect: [f64; 4],
    pub on_screen: bool,
}

/// Returns which monitor streams (`-(display_index + 1)`) a re-enumerated
/// display layout invalidates.
///
/// A stream survives only when its monitor remains at the same index with the
/// exact same handle and rectangle.
pub fn stale_monitor_keys(old: &[(isize, [i32; 4])], new: &[(isize, [i32; 4])]) -> Vec<isize> {
    let mut stale = Vec::new();
    for (i, (handle, rect)) in old.iter().enumerate() {
        let survives = new.get(i).is_some_and(|(h, r)| h == handle && r == rect);
        if !survives {
            stale.push(-((i as isize) + 1));
        }
    }
    stale
}

/// Combines `FILETIME` halves into a single 64-bit 100 ns timestamp since 1601.
pub fn filetime(low: u32, high: u32) -> u64 {
    ((high as u64) << 32) | u64::from(low)
}

/// One top-level window as `EnumWindows` reports it, in z-order (topmost first).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RawWindow {
    /// Window handle as an integer so pure logic remains OS-neutral.
    pub hwnd: isize,
    pub pid: u32,
    pub visible: bool,
    /// `DWMWA_CLOAKED`: on another virtual desktop, or a suspended UWP frame.
    pub cloaked: bool,
    pub iconic: bool,
    /// `WS_EX_TOOLWINDOW` without `WS_EX_APPWINDOW`.
    pub tool: bool,
    /// `DWMWA_EXTENDED_FRAME_BOUNDS`: `[left, top, right, bottom]` in physical
    /// pixels, excluding invisible resize borders.
    pub bounds: [i32; 4],
    /// `GetClassNameW` result.
    pub class: String,
    /// A Store app frame's child windows as `(class, pid, hwnd)`; empty otherwise.
    pub hosted: Vec<(String, u32, isize)>,
    /// True when the owning process image is `ApplicationFrameHost.exe`
    /// (queried only for windows of [`FRAME_HOST_CLASS`]).
    pub frame_host: bool,
    /// `WS_EX_LAYERED` or `WS_EX_TRANSPARENT`: may be translucent/click-through,
    /// so it never counts as occluding a password manager window behind it.
    pub see_through: bool,
    /// `GetWindowDisplayAffinity != WDA_NONE`: excluded from screen capture,
    /// so windows behind it remain visible in captured frames.
    pub excluded_from_capture: bool,
}

impl RawWindow {
    /// True when the window is visible, uncloaked, not minimized, and has
    /// positive width and height.
    pub fn on_screen(&self) -> bool {
        self.visible
            && !self.cloaked
            && !self.iconic
            && self.bounds[2] > self.bounds[0]
            && self.bounds[3] > self.bounds[1]
    }

    /// Bounds converted from `[left, top, right, bottom]` to `[x, y, width, height]`.
    pub fn rect(&self) -> [f64; 4] {
        let [l, t, r, b] = self.bounds;
        [
            f64::from(l),
            f64::from(t),
            f64::from(r - l),
            f64::from(b - t),
        ]
    }
}

/// Top-level window class wrapping every Store (UWP) app frame.
pub const FRAME_HOST_CLASS: &str = "ApplicationFrameWindow";
/// Child window class owned by the Store app's own process inside the frame.
pub const CORE_WINDOW_CLASS: &str = "Windows.UI.Core.CoreWindow";
/// Executable name of the Store app frame host process.
pub const FRAME_HOST_IMAGE: &str = "ApplicationFrameHost.exe";

/// Top-level shell windows owned by `explorer.exe` besides its folder windows:
/// the desktop (`Progman`, `WorkerW`), taskbars, and desktop window class.
pub const SHELL_CLASSES: [&str; 5] = [
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "#32769",
];

/// Returns true if `class` is one of the Windows shell's desktop or taskbar classes.
pub fn is_shell_window(class: &str) -> bool {
    SHELL_CLASSES.contains(&class)
}

/// Window classes of a File Explorer folder window.
pub const FOLDER_CLASSES: [&str; 2] = ["CabinetWClass", "ExploreWClass"];

/// Filters a target's `(hwnd, class)` windows for UI Automation.
///
/// File Explorer owns the desktop and taskbars alongside open folder windows.
/// While the target has at least one folder window, shell windows and windows
/// with an unreadable (empty) class are excluded so UIA inspects the folder
/// rather than desktop icons. Without a folder window, all windows are kept.
pub fn ax_windows(windows: &[(isize, &str)]) -> Vec<isize> {
    let has_folder = windows
        .iter()
        .any(|(_, class)| FOLDER_CLASSES.contains(class));
    windows
        .iter()
        .filter(|(_, class)| !has_folder || !(class.is_empty() || is_shell_window(class)))
        .map(|(h, _)| *h)
        .collect()
}

/// Filters Private-mode capture windows in paint order using [`ax_windows`] rules
/// so File Explorer with an open folder shares only its folder windows (avoiding
/// desktop/taskbar capture failures and wrong-window key routing).
pub fn shared_windows(
    order: Vec<(isize, [f64; 4])>,
    class: impl Fn(isize) -> String,
) -> Vec<(isize, [f64; 4])> {
    let classes: Vec<String> = order.iter().map(|(h, _)| class(*h)).collect();
    let has_folder = classes.iter().any(|c| FOLDER_CLASSES.contains(&c.as_str()));
    if !has_folder {
        return order;
    }
    order
        .into_iter()
        .zip(classes)
        .filter(|(_, c)| !(c.is_empty() || is_shell_window(c)))
        .map(|(item, _)| item)
        .collect()
}

/// Returns true when `image_path` names `ApplicationFrameHost.exe` (any path, any case).
pub fn is_frame_host_image(image_path: &str) -> bool {
    image_path
        .rsplit(['\\', '/'])
        .next()
        .is_some_and(|file| file.eq_ignore_ascii_case(FRAME_HOST_IMAGE))
}

/// Resolves the owning `(pid, target_hwnd)` of a top-level window.
///
/// Store app frames hosted by `ApplicationFrameHost.exe` (`FRAME_HOST_CLASS`
/// with `frame_host == true`) are re-attributed to the hosted `CoreWindow`
/// child's `(pid, hwnd)`. Suspended frames without a live `CoreWindow` remain
/// attributed to the host and never match a Store app target.
pub fn owner(w: &RawWindow) -> (u32, isize) {
    if w.class == FRAME_HOST_CLASS
        && w.frame_host
        && let Some((_, pid, hwnd)) = w
            .hosted
            .iter()
            .find(|(class, pid, _)| class == CORE_WINDOW_CLASS && *pid != w.pid)
    {
        return (*pid, *hwnd);
    }
    (w.pid, w.hwnd)
}

/// Converts raw z-ordered windows into `(hwnd, WindowInfo)` pairs, preserving
/// topmost-first order.
///
/// Hidden windows (`!w.visible`) and windows whose owning process start time
/// cannot be read are excluded.
pub fn window_infos(
    raws: &[RawWindow],
    start_time: &dyn Fn(u32) -> Option<u64>,
) -> Vec<(isize, WindowInfo)> {
    raws.iter()
        .filter(|w| w.visible)
        .filter_map(|w| {
            let (pid, _) = owner(w);
            let start_time = start_time(pid)?;
            Some((
                w.hwnd,
                WindowInfo {
                    owner: TargetBinding { pid, start_time },
                    rect: w.rect(),
                    on_screen: w.on_screen(),
                },
            ))
        })
        .collect()
}

/// Returns the bound target's on-screen windows in bottom-to-top paint order
/// so compositing higher windows overwrites lower ones.
pub fn paint_order(
    windows: &[(isize, WindowInfo)],
    binding: TargetBinding,
) -> Vec<(isize, [f64; 4])> {
    windows
        .iter()
        .rev()
        .filter(|(_, w)| w.owner == binding && w.on_screen)
        .map(|(h, w)| (*h, w.rect))
        .collect()
}

/// Password managers and system credential dialogs matched by executable stem
/// (lowercase, punctuation stripped).
pub const PASSWORD_MANAGER_APPS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "dashlane",
    "lastpass",
    "protonpass",
    "credentialuibroker",
    "seahorse",
    "gcrprompter",
    "kwalletmanager",
];

/// System credential windows owned by general-purpose processes, matched by
/// `(owner_prefix, exact_squashed_title)`.
pub const PASSWORD_MANAGER_TITLES: &[(&str, &str)] = &[
    ("explorer", "credentialmanager"),
    ("seahorse", "passwordsandkeys"),
    ("kwalletd", "kdewallet"),
];

fn squash_alnum(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars().filter(|c| c.is_alphanumeric()) {
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

/// Returns true when a window owned by `exe` with caption `title` belongs to a
/// password manager or OS credential prompt.
pub fn is_password_manager(exe: &str, title: &str) -> bool {
    let file = exe.rsplit(['/', '\\']).next().unwrap_or(exe);
    let stem = match file.rsplit_once('.') {
        Some((s, ext)) if ext.eq_ignore_ascii_case("exe") => s,
        _ => file,
    };
    let app = squash_alnum(stem);
    if !app.is_empty() && PASSWORD_MANAGER_APPS.iter().any(|m| app.starts_with(m)) {
        return true;
    }
    if !PASSWORD_MANAGER_TITLES
        .iter()
        .any(|(owner, _)| app.starts_with(owner))
    {
        return false;
    }
    let squashed_title = squash_alnum(title);
    PASSWORD_MANAGER_TITLES
        .iter()
        .any(|(owner, expected_title)| app.starts_with(owner) && squashed_title == *expected_title)
}

/// Computes the intersection of two `[x, y, w, h]` rectangles, returning `None`
/// if the overlap has zero or negative area.
pub fn intersect_rect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// Converts `[x, y, w, h]` into integer `[left, top, right, bottom]` bounds
/// rounded outward so edge pixels of redacted regions are never missed.
pub fn rect_xywh_to_ltrb(rect: [f64; 4]) -> [i32; 4] {
    let [x, y, w, h] = rect;
    let l = x.floor() as i32;
    let t = y.floor() as i32;
    let r = (x + w).ceil() as i32;
    let b = (y + h).ceil() as i32;
    [l, t, r, b]
}

/// Subtracts every occluding rectangle in `above` from `rect`, returning the
/// remaining non-overlapping visible strips (empty when completely covered).
pub fn visible_parts(rect: [f64; 4], above: &[[f64; 4]]) -> Vec<[f64; 4]> {
    if rect[2] <= 0.0 || rect[3] <= 0.0 {
        return Vec::new();
    }
    let mut parts = vec![rect];
    let mut next = Vec::new();
    for hole in above {
        next.clear();
        next.reserve(parts.len() + 3);
        for &p in &parts {
            let Some([hx, hy, hw, hh]) = intersect_rect(p, *hole) else {
                next.push(p);
                continue;
            };
            let [x, y, w, h] = p;
            if hy > y {
                next.push([x, y, w, hy - y]);
            }
            if hy + hh < y + h {
                next.push([x, hy + hh, w, y + h - (hy + hh)]);
            }
            if hx > x {
                next.push([x, hy, hx - x, hh]);
            }
            if hx + hw < x + w {
                next.push([hx + hw, hy, x + w - (hx + hw), hh]);
            }
        }
        std::mem::swap(&mut parts, &mut next);
        if parts.is_empty() {
            break;
        }
    }
    parts
}

/// Computes unoccluded visible portions of vault windows in a front-to-back
/// z-ordered list.
///
/// `is_vault` identifies password-manager windows, `covers` identifies opaque
/// captured windows that occlude windows behind them, and `rect` extracts
/// `[x, y, w, h]`. When `scoped_to_target` is true (Private mode), a vault
/// belonging to the bound target (`is_target`) is occluded only by the target's
/// own windows, because other apps' windows are absent from Private capture.
pub fn visible_vaults_for<W>(
    front_to_back: &[W],
    is_vault: impl Fn(&W) -> bool,
    covers: impl Fn(&W) -> bool,
    is_target: impl Fn(&W) -> bool,
    scoped_to_target: bool,
    rect: impl Fn(&W) -> [f64; 4],
) -> Vec<[f64; 4]> {
    let mut out = Vec::new();
    let mut above: Vec<[f64; 4]> = Vec::new();
    let mut above_target: Vec<[f64; 4]> = Vec::new();
    for w in front_to_back {
        let target = scoped_to_target && is_target(w);
        if is_vault(w) {
            let occluders = if target { &above_target } else { &above };
            out.extend(visible_parts(rect(w), occluders));
        }
        if covers(w) {
            let r = rect(w);
            above.push(r);
            if target {
                above_target.push(r);
            }
        }
    }
    out
}

/// Full-screen occlusion pass: computes unoccluded rectangles of all vault
/// windows across all opaque captured windows in front of them.
pub fn visible_vaults<W>(
    front_to_back: &[W],
    is_vault: impl Fn(&W) -> bool,
    covers: impl Fn(&W) -> bool,
    rect: impl Fn(&W) -> [f64; 4],
) -> Vec<[f64; 4]> {
    visible_vaults_for(front_to_back, is_vault, covers, |_| false, false, rect)
}

/// Computes unoccluded on-screen `[x, y, w, h]` rectangles of password-manager
/// windows for frame black-out.
///
/// When `target_pid` is `Some(pid)` (Private mode), a vault owned by `pid` is
/// covered only by `pid`'s own opaque captured windows.
pub fn password_manager_rects_for(
    raws: &[RawWindow],
    target_pid: Option<u32>,
    exe: &dyn Fn(u32) -> Option<String>,
    title: &dyn Fn(isize) -> String,
) -> Vec<[f64; 4]> {
    visible_vaults_for(
        raws,
        |w| {
            let (pid, _) = owner(w);
            w.on_screen() && is_password_manager(&exe(pid).unwrap_or_default(), &title(w.hwnd))
        },
        |w| w.on_screen() && !w.see_through && !w.excluded_from_capture,
        |w| target_pid.is_some_and(|pid| owner(w).0 == pid),
        target_pid.is_some(),
        RawWindow::rect,
    )
}

/// Full-screen [`password_manager_rects_for`] with `target_pid = None`.
pub fn password_manager_rects(
    raws: &[RawWindow],
    exe: &dyn Fn(u32) -> Option<String>,
    title: &dyn Fn(isize) -> String,
) -> Vec<[f64; 4]> {
    password_manager_rects_for(raws, None, exe, title)
}

/// Returns the first non-zero handle in `candidates`, or `fallback` if all are zero.
pub fn first_window(candidates: &[isize], fallback: isize) -> isize {
    candidates
        .iter()
        .copied()
        .find(|h| *h != 0)
        .unwrap_or(fallback)
}

/// Win32 `Edit` control style flag indicating a masked password field.
pub const ES_PASSWORD: u32 = 0x0020;
/// Win32 `Edit` control style flag indicating a read-only field.
pub const ES_READONLY: u32 = 0x0800;

/// Returns true for classic Win32 `Edit` and `RichEdit*` controls (including
/// Windows 11 Notepad's `RichEditD2DPT`).
pub fn is_text_control_class(class: &str) -> bool {
    class.eq_ignore_ascii_case("edit")
        || class
            .as_bytes()
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"richedit"))
}

/// One descendant child window under a target's topmost window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildWindow {
    pub hwnd: isize,
    /// True for `Edit`/`RichEdit*` classes or wrappers whose underlying real
    /// class is an edit control (`RealGetWindowClassW`).
    pub text_control: bool,
    pub visible: bool,
    pub enabled: bool,
    pub has_area: bool,
    /// Fails closed (`true`) when `ES_PASSWORD` or UIA `IsPassword` is set on
    /// this control or any descendant, or when the state could not be read.
    pub password: bool,
    pub read_only: bool,
    /// True when this child is or sits inside the last clicked child window.
    pub under_clicked: bool,
}

impl ChildWindow {
    /// True when this child is a visible, enabled, non-password, writable text
    /// control with non-zero bounds.
    pub fn is_writable_text(&self) -> bool {
        self.visible
            && self.enabled
            && self.has_area
            && !self.password
            && !self.read_only
            && self.text_control
    }
}

/// Error returned when background typing refuses a clicked or descendant
/// password field so secrets are never redirected into a plain-text box.
pub const MAY_BE_PASSWORD: &str = "type_not_delivered: the field these keys would go to is or may be a password \
     field; Background mode types into a password field only when the app reports it has keyboard focus";

/// State of the most recent click's child window as seen by [`background_key_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LastClick {
    /// No click since the session began (or on a different target).
    None,
    /// A live window handle of the target under its topmost window.
    Window(isize),
    /// The previously clicked child closed or moved outside `top`.
    Lost,
}

/// The target thread's `GUITHREADINFO` window handles paired with whether each
/// handle belongs to the bound target app instance (`0` = none reported).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadFocus {
    pub focus: (isize, bool),
    pub caret: (isize, bool),
    pub active: (isize, bool),
}

/// Target window chosen for background `WM_CHAR`/`WM_KEYDOWN` messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyTarget {
    /// `GUITHREADINFO` reported an active focus or caret control.
    Focus(isize),
    /// A prior click landed on or wrapped this writable text control.
    ClickedText(isize),
    /// The window contains exactly one visible writable text control.
    UniqueText(isize),
    /// A prior click hit this non-top-level child (such as a custom editor pane).
    Clicked(isize),
    /// Multiple writable text controls exist and none was focused or clicked.
    AmbiguousText(isize),
    /// No child editor matched; fell back to `hwndActive` or `top`.
    TopFallback(isize),
}

impl KeyTarget {
    /// Extracts the chosen `hwnd`.
    pub fn hwnd(self) -> isize {
        match self {
            KeyTarget::Focus(h)
            | KeyTarget::ClickedText(h)
            | KeyTarget::UniqueText(h)
            | KeyTarget::Clicked(h)
            | KeyTarget::AmbiguousText(h)
            | KeyTarget::TopFallback(h) => h,
        }
    }
}

/// Chooses the target `hwnd` for background keyboard input without stealing focus.
///
/// Refuses with `"off_target_window"` if `focus`, `caret`, or `active` belongs
/// to another process, and fails closed with [`MAY_BE_PASSWORD`] if the last
/// clicked child is, contains, or may be a password field.
pub fn background_key_target(
    thread: ThreadFocus,
    last_click: LastClick,
    children: &[ChildWindow],
    top: isize,
) -> Result<KeyTarget, &'static str> {
    let ThreadFocus {
        focus,
        caret,
        active,
    } = thread;
    if [focus, caret, active]
        .iter()
        .any(|&(h, own)| h != 0 && !own)
    {
        return Err("off_target_window");
    }
    if let Some(h) = [focus.0, caret.0].into_iter().find(|h| *h != 0) {
        return Ok(KeyTarget::Focus(h));
    }
    let fallback = if active.0 != 0 { active.0 } else { top };
    let clicked = match last_click {
        LastClick::None => None,
        LastClick::Window(c) if c == 0 || c == top => {
            return Ok(KeyTarget::TopFallback(fallback));
        }
        LastClick::Lost => return Ok(KeyTarget::TopFallback(fallback)),
        LastClick::Window(c) => Some(c),
    };
    let mut clicked_window = None;
    if let Some(clicked) = clicked {
        let Some(exact) = children.iter().find(|c| c.hwnd == clicked) else {
            return Err(MAY_BE_PASSWORD);
        };
        if exact.password || children.iter().any(|c| c.under_clicked && c.password) {
            return Err(MAY_BE_PASSWORD);
        }
        if exact.is_writable_text() {
            return Ok(KeyTarget::ClickedText(clicked));
        }
        clicked_window = Some(exact);
    }
    let writable: Vec<&ChildWindow> = children.iter().filter(|c| c.is_writable_text()).collect();
    if clicked_window.is_some() {
        let mut under = writable.iter().filter(|c| c.under_clicked);
        if let (Some(only), None) = (under.next(), under.next()) {
            return Ok(KeyTarget::ClickedText(only.hwnd));
        }
    }
    if writable.len() == 1 {
        return Ok(KeyTarget::UniqueText(writable[0].hwnd));
    }
    if writable.len() > 1 {
        return Ok(KeyTarget::AmbiguousText(fallback));
    }
    if let Some(c) = clicked_window
        && c.visible
        && c.enabled
    {
        return Ok(KeyTarget::Clicked(c.hwnd));
    }
    Ok(KeyTarget::TopFallback(fallback))
}

fn exe_stem(path: &str, any_case: bool) -> &str {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    match file.rsplit_once('.') {
        Some((stem, ext))
            if ext == "exe" || ext == "EXE" || (any_case && ext.eq_ignore_ascii_case("exe")) =>
        {
            stem
        }
        _ => file,
    }
}

/// Case-insensitive executable stem matcher for `--private NAME`.
///
/// Matches bare names (`notepad`), `.exe` names in any casing (`Notepad.ExE`),
/// and full paths while keeping backward compatibility with mixed-case `.EXe`
/// stems.
pub fn exe_matches(image_path: &str, name: &str) -> bool {
    [false, true].into_iter().any(|any_case| {
        let want = exe_stem(name, any_case);
        !want.is_empty() && exe_stem(image_path, any_case).eq_ignore_ascii_case(want)
    })
}

const TERMINAL: &str = "WindowsTerminal";

fn refusal(name: &str) -> Option<String> {
    if exe_matches(name, TERMINAL) {
        return Some(
            "Private mode cannot share Windows Terminal: its tabs can hold other programs, so \
             the agent could see or type into the wrong one. Start the shell in a console window \
             of its own (for example conhost.exe powershell) and name the shell instead (--private \
             powershell)"
                .to_string(),
        );
    }
    if exe_matches(name, FRAME_HOST_IMAGE) {
        return Some(
            "Private mode cannot share ApplicationFrameHost: it draws the frame of every Store \
             app, so the agent could see another app. Name the Store app itself instead (for \
             example Notepad or CalculatorApp)"
                .to_string(),
        );
    }
    None
}

/// Selects the `--private NAME` target process from the topmost on-screen
/// window whose executable matches `name`.
pub fn find_target(
    windows: &[(isize, WindowInfo)],
    name: &str,
    image: &dyn Fn(u32) -> Option<String>,
) -> Result<TargetBinding, String> {
    if let Some(refused) = refusal(name) {
        return Err(refused);
    }
    windows
        .iter()
        .filter(|(_, w)| w.on_screen)
        .find(|(_, w)| image(w.owner.pid).is_some_and(|p| exe_matches(&p, name)))
        .map(|(_, w)| w.owner)
        .ok_or_else(|| {
            let missing = format!("no visible window of an app named {name:?}; start it first");
            let terminal = windows.iter().any(|(_, w)| {
                w.on_screen && image(w.owner.pid).is_some_and(|p| exe_matches(&p, TERMINAL))
            });
            if terminal && !exe_matches(name, TERMINAL) {
                let stem = name.rsplit(['\\', '/']).next().unwrap_or(name);
                format!(
                    "{missing}. If it runs in Windows Terminal, Private mode cannot share it: Windows \
                     Terminal shows it inside a window whose tabs can hold other programs. Start it in \
                     a console window of its own (conhost.exe {stem}) and try again"
                )
            } else {
                missing
            }
        })
}

const MAX_CONSIDERED: usize = 40;
const MAX_TITLE: usize = 60;

/// Resolves `--private NAME` directly over `raws`, reporting every visible
/// top-level window considered (up to [`MAX_CONSIDERED`]) if no match is found.
pub fn find_target_in(
    raws: &[RawWindow],
    name: &str,
    start_time: &dyn Fn(u32) -> Option<u64>,
    image: &dyn Fn(u32) -> Option<String>,
    title: &dyn Fn(isize) -> String,
) -> Result<TargetBinding, String> {
    if let Some(refused) = refusal(name) {
        return Err(refused);
    }
    find_target(&window_infos(raws, start_time), name, image).map_err(|missing| {
        let lines = considered(raws, start_time, image, title);
        if lines.is_empty() {
            return format!("{missing}. No visible window was found at all");
        }
        format!(
            "{missing}. Windows considered (titles can name your files; edit them before sharing \
             this):\n{}",
            lines.join("\n")
        )
    })
}

fn considered(
    raws: &[RawWindow],
    start_time: &dyn Fn(u32) -> Option<u64>,
    image: &dyn Fn(u32) -> Option<String>,
    title: &dyn Fn(isize) -> String,
) -> Vec<String> {
    let visible: Vec<&RawWindow> = raws.iter().filter(|w| w.visible).collect();
    let mut lines: Vec<String> = visible
        .iter()
        .take(MAX_CONSIDERED)
        .map(|w| {
            let (pid, _) = owner(w);
            let path = image(pid);
            let file = path
                .as_deref()
                .map(|p| p.rsplit(['\\', '/']).next().unwrap_or(p).to_string())
                .unwrap_or_else(|| "(process not readable)".to_string());
            let state = if start_time(pid).is_none() {
                "process not readable, so never matched"
            } else if w.class == FRAME_HOST_CLASS && w.frame_host && pid == w.pid {
                "Store app frame whose app was not found (suspended or starting)"
            } else if w.cloaked {
                "cloaked (another desktop, or a suspended Store app)"
            } else if w.iconic {
                "minimized"
            } else if !w.on_screen() {
                "zero size"
            } else {
                "on screen"
            };
            let t = title(w.hwnd);
            let mut shown: String = t.chars().take(MAX_TITLE).collect();
            if t.chars().count() > MAX_TITLE {
                shown.push('…');
            }
            format!("  {shown:?} {file} (pid {pid}): {state}")
        })
        .collect();
    if visible.len() > MAX_CONSIDERED {
        lines.push(format!("  … and {} more", visible.len() - MAX_CONSIDERED));
    }
    lines
}

#[cfg(windows)]
mod win_probe {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;

    use windows::Win32::Foundation::{
        CloseHandle, FILETIME, HANDLE, HWND, LPARAM, RECT, WAIT_TIMEOUT,
    };
    use windows::Win32::Graphics::Dwm::{
        DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
    };
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, QueryFullProcessImageNameW, WaitForSingleObject,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumChildWindows, EnumWindows, GWL_EXSTYLE, GetClassNameW, GetWindowDisplayAffinity,
        GetWindowLongPtrW, GetWindowRect, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
        IsWindowVisible, WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
    };
    use windows::core::{BOOL, PWSTR};

    use super::{
        FRAME_HOST_CLASS, ProcessProbe, RawWindow, TargetBinding, WindowInfo, filetime,
        find_target_in, is_frame_host_image, owner, password_manager_rects_for, window_infos,
    };

    struct ProcessHandle(HANDLE);

    impl Drop for ProcessHandle {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `OpenProcess` and is closed once on drop.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn open_process(pid: u32) -> Option<ProcessHandle> {
        if pid == 0 {
            return None;
        }
        // SAFETY: read-only query + synchronization access; handle is owned by `ProcessHandle`.
        unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                false,
                pid,
            )
        }
        .ok()
        .map(ProcessHandle)
    }

    /// Returns the creation `FILETIME` (in 100 ns ticks) of a live process, or
    /// `None` if `pid` does not exist, has exited, or cannot be opened.
    pub fn start_time_win(pid: u32) -> Option<u64> {
        let p = open_process(pid)?;
        // SAFETY: zero-timeout wait checks whether the process is still running.
        if unsafe { WaitForSingleObject(p.0, 0) } != WAIT_TIMEOUT {
            return None;
        }
        let (mut created, mut exited, mut kernel, mut user) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // SAFETY: four valid `FILETIME` out pointers for the duration of the call.
        unsafe { GetProcessTimes(p.0, &mut created, &mut exited, &mut kernel, &mut user) }.ok()?;
        let t = filetime(created.dwLowDateTime, created.dwHighDateTime);
        (t != 0).then_some(t)
    }

    /// Memoizes [`start_time_win`] per PID for a single enumeration pass.
    pub fn memo_start_time_win() -> impl Fn(u32) -> Option<u64> {
        let seen = RefCell::new(HashMap::new());
        move |pid| {
            *seen
                .borrow_mut()
                .entry(pid)
                .or_insert_with(|| start_time_win(pid))
        }
    }

    /// Returns the full Win32 executable image path of `pid`.
    pub fn image_path_win(pid: u32) -> Option<String> {
        let p = open_process(pid)?;
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        // SAFETY: `buf` holds `len` `u16` elements and `len` receives the written length.
        unsafe {
            QueryFullProcessImageNameW(p.0, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
        }
        .ok()?;
        Some(String::from_utf16_lossy(&buf[..len as usize]))
    }

    fn hwnd_from_raw(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    fn pid_of(h: HWND) -> u32 {
        let mut pid = 0u32;
        // SAFETY: valid out pointer; invalid `HWND` yields 0.
        unsafe { GetWindowThreadProcessId(h, Some(&mut pid)) };
        pid
    }

    unsafe extern "system" fn collect_hwnd(h: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to a `&mut Vec<HWND>` alive for `EnumWindows`/`EnumChildWindows`.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(h);
        BOOL(1)
    }

    /// Reads the window class name via `GetClassNameW`.
    pub fn class_name_win(raw_hwnd: isize) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid stack buffer; stale handles return 0.
        let n = unsafe { GetClassNameW(hwnd_from_raw(raw_hwnd), &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    /// Reads the window title via `GetWindowTextW`.
    pub fn title_win(raw_hwnd: isize) -> String {
        let mut buf = [0u16; 256];
        // SAFETY: valid stack buffer; stale handles return 0.
        let n = unsafe { GetWindowTextW(hwnd_from_raw(raw_hwnd), &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    fn hosted_children(h: HWND, class: &str) -> Vec<(String, u32, isize)> {
        if class != FRAME_HOST_CLASS {
            return Vec::new();
        }
        let mut children: Vec<HWND> = Vec::new();
        // SAFETY: callback appends to `children`, which outlives `EnumChildWindows`.
        let _ = unsafe {
            EnumChildWindows(
                Some(h),
                Some(collect_hwnd),
                LPARAM(&mut children as *mut Vec<HWND> as isize),
            )
        };
        children
            .into_iter()
            .map(|c| (class_name_win(c.0 as isize), pid_of(c), c.0 as isize))
            .collect()
    }

    fn is_frame_host(pid: u32, class: &str) -> bool {
        class == FRAME_HOST_CLASS && image_path_win(pid).is_some_and(|p| is_frame_host_image(&p))
    }

    /// Resolves the live owning `(pid, target_hwnd)` of a Win32 window.
    pub fn owner_of_win(raw_hwnd: isize) -> (u32, isize) {
        let h = hwnd_from_raw(raw_hwnd);
        let class = class_name_win(raw_hwnd);
        let pid = pid_of(h);
        let raw = RawWindow {
            hwnd: raw_hwnd,
            pid,
            hosted: hosted_children(h, &class),
            frame_host: is_frame_host(pid, &class),
            class,
            ..Default::default()
        };
        owner(&raw)
    }

    fn inspect_raw_window(h: HWND) -> RawWindow {
        // SAFETY: read-only window queries; stale handles fail harmlessly.
        unsafe {
            let mut cloaked = 0u32;
            let cloaked = DwmGetWindowAttribute(
                h,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
            .is_ok()
                && cloaked != 0;

            let mut r = RECT::default();
            if DwmGetWindowAttribute(
                h,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut r as *mut RECT).cast(),
                std::mem::size_of::<RECT>() as u32,
            )
            .is_err()
            {
                let _ = GetWindowRect(h, &mut r);
            }

            let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let class = class_name_win(h.0 as isize);
            let pid = pid_of(h);
            let mut affinity = 0u32;
            // Fail closed: unreadable display affinity counts as excluded from capture
            // so it never claims to cover a vault behind it.
            let excluded_from_capture =
                GetWindowDisplayAffinity(h, &mut affinity).is_err() || affinity != 0;

            RawWindow {
                hwnd: h.0 as isize,
                pid,
                visible: IsWindowVisible(h).as_bool(),
                cloaked,
                iconic: IsIconic(h).as_bool(),
                tool: (ex & WS_EX_TOOLWINDOW.0) != 0 && (ex & WS_EX_APPWINDOW.0) == 0,
                bounds: [r.left, r.top, r.right, r.bottom],
                hosted: hosted_children(h, &class),
                frame_host: is_frame_host(pid, &class),
                class,
                see_through: (ex & (WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0)) != 0,
                excluded_from_capture,
            }
        }
    }

    /// Enumerates all top-level windows in z-order (topmost first).
    pub fn raw_windows_win() -> Vec<RawWindow> {
        let mut hwnds: Vec<HWND> = Vec::new();
        // SAFETY: callback pushes into `hwnds`, which outlives `EnumWindows`.
        if unsafe {
            EnumWindows(
                Some(collect_hwnd),
                LPARAM(&mut hwnds as *mut Vec<HWND> as isize),
            )
        }
        .is_err()
        {
            return Vec::new();
        }
        hwnds.into_iter().map(inspect_raw_window).collect()
    }

    /// Enumerates visible top-level windows with their owning app instance.
    pub fn windows_win() -> Vec<(isize, WindowInfo)> {
        window_infos(&raw_windows_win(), &memo_start_time_win())
    }

    /// Returns unoccluded on-screen password manager rectangles for full-screen capture.
    pub fn password_manager_windows_win() -> Vec<[f64; 4]> {
        password_manager_windows_for_win(None)
    }

    /// Returns unoccluded on-screen password manager rectangles, scoped to
    /// `target_pid` in Private mode (`None` for full-screen).
    pub fn password_manager_windows_for_win(target_pid: Option<u32>) -> Vec<[f64; 4]> {
        let seen = RefCell::new(HashMap::new());
        let exe = |pid: u32| {
            seen.borrow_mut()
                .entry(pid)
                .or_insert_with(|| image_path_win(pid))
                .clone()
        };
        password_manager_rects_for(&raw_windows_win(), target_pid, &exe, &title_win)
    }

    /// Resolves `--private NAME` against live top-level Windows processes.
    pub fn find_target_win(name: &str) -> Result<TargetBinding, String> {
        let seen_exe = RefCell::new(HashMap::new());
        let exe = |pid: u32| {
            seen_exe
                .borrow_mut()
                .entry(pid)
                .or_insert_with(|| image_path_win(pid))
                .clone()
        };
        find_target_in(
            &raw_windows_win(),
            name,
            &memo_start_time_win(),
            &exe,
            &title_win,
        )
    }

    /// Live Windows process probe implementing [`ProcessProbe`].
    #[derive(Debug, Default, Clone, Copy)]
    pub struct WinProcessProbe;

    impl ProcessProbe for WinProcessProbe {
        fn start_time(&self, pid: u32) -> Option<u64> {
            start_time_win(pid)
        }
    }
}

#[cfg(windows)]
pub use win_probe::{
    WinProcessProbe, class_name_win, find_target_win, image_path_win, memo_start_time_win,
    owner_of_win, password_manager_windows_for_win, password_manager_windows_win, raw_windows_win,
    start_time_win, title_win, windows_win,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(hwnd: isize, pid: u32, bounds: [i32; 4]) -> RawWindow {
        RawWindow {
            hwnd,
            pid,
            visible: true,
            bounds,
            ..Default::default()
        }
    }

    #[test]
    fn password_manager_windows_are_listed_by_image_and_title() {
        let raws = vec![
            raw(1, 10, [0, 0, 400, 300]),
            raw(2, 11, [500, 0, 900, 300]),
            raw(3, 12, [0, 400, 300, 600]),
            raw(4, 13, [0, 0, 100, 100]),
            RawWindow {
                iconic: true,
                ..raw(5, 14, [0, 0, 50, 50])
            },
        ];
        let exe = |pid: u32| {
            Some(
                match pid {
                    10 => r"C:\fixture\1Password.exe",
                    11 => r"C:\fixture\FixtureApp.exe",
                    12 => r"C:\Windows\explorer.exe",
                    13 => r"C:\fixture\KeePassXC.exe",
                    _ => r"C:\fixture\Bitwarden.exe",
                }
                .to_string(),
            )
        };
        let title = |hwnd: isize| {
            if hwnd == 3 {
                "Credential Manager".into()
            } else {
                "FixtureApp".into()
            }
        };
        assert_eq!(
            password_manager_rects(&raws, &exe, &title),
            vec![[0.0, 0.0, 400.0, 300.0], [0.0, 400.0, 300.0, 200.0]]
        );
    }

    #[test]
    fn a_vault_under_another_window_is_hidden_only_where_it_shows() {
        let raws = vec![
            RawWindow {
                see_through: true,
                ..raw(1, 20, [0, 0, 2000, 2000])
            },
            RawWindow {
                excluded_from_capture: true,
                ..raw(2, 21, [0, 0, 150, 150])
            },
            raw(3, 11, [200, 0, 600, 400]),
            raw(4, 10, [0, 0, 400, 300]),
        ];
        let exe = |pid: u32| {
            Some(
                if pid == 10 {
                    r"C:\fixture\1Password.exe"
                } else {
                    r"C:\fixture\FixtureApp.exe"
                }
                .to_string(),
            )
        };
        let title = |_| String::from("FixtureApp");
        assert_eq!(
            password_manager_rects(&raws, &exe, &title),
            vec![[0.0, 0.0, 200.0, 300.0]]
        );
    }

    #[test]
    fn private_mode_target_vaults_are_not_covered_by_other_apps_windows() {
        let raws = vec![
            raw(1, 10, [0, 0, 800, 600]),
            raw(2, 11, [100, 100, 500, 400]),
            raw(3, 12, [0, 0, 100, 100]),
        ];
        let exe = |pid: u32| {
            Some(
                match pid {
                    10 => r"C:\fixture\Safari.exe",
                    11 => r"C:\fixture\1Password.exe",
                    _ => r"C:\Windows\explorer.exe",
                }
                .to_string(),
            )
        };
        let title = |hwnd: isize| {
            if hwnd == 3 {
                "Credential Manager".into()
            } else {
                String::new()
            }
        };
        assert_eq!(
            password_manager_rects_for(&raws, Some(11), &exe, &title),
            vec![[100.0, 100.0, 400.0, 300.0]]
        );
        assert_eq!(
            password_manager_rects_for(&raws, Some(12), &exe, &title),
            vec![[0.0, 0.0, 100.0, 100.0]]
        );
        assert!(password_manager_rects(&raws, &exe, &title).is_empty());
    }

    #[test]
    fn private_mode_normal_target_still_covers_a_background_vault() {
        let raws = vec![raw(1, 10, [200, 0, 600, 400]), raw(2, 11, [0, 0, 400, 300])];
        let exe = |pid: u32| {
            Some(
                if pid == 10 {
                    r"C:\fixture\FixtureApp.exe"
                } else {
                    r"C:\fixture\1Password.exe"
                }
                .to_string(),
            )
        };
        let title = |_| String::from("FixtureApp");
        assert_eq!(
            password_manager_rects_for(&raws, Some(10), &exe, &title),
            vec![[0.0, 0.0, 200.0, 300.0]]
        );
        let covered = vec![
            raw(1, 10, [-10, -10, 500, 500]),
            raw(2, 11, [0, 0, 400, 300]),
        ];
        assert!(password_manager_rects_for(&covered, Some(10), &exe, &title).is_empty());
    }

    #[test]
    fn private_mode_store_password_manager_matches_through_owner_not_frame_host() {
        let host_pid = 500;
        let store_pid = 42;
        let other_store_pid = 43;
        let store_frame = |hwnd, app_pid, core, bounds| RawWindow {
            class: FRAME_HOST_CLASS.into(),
            frame_host: true,
            hosted: vec![(CORE_WINDOW_CLASS.into(), app_pid, core)],
            ..raw(hwnd, host_pid, bounds)
        };
        let exe = |pid: u32| {
            Some(
                if pid == host_pid {
                    r"C:\Windows\System32\ApplicationFrameHost.exe"
                } else if pid == store_pid {
                    r"C:\Program Files\WindowsApps\Microsoft.1Password_8wekyb3d8bbwe\1Password.exe"
                } else if pid == other_store_pid {
                    r"C:\Program Files\WindowsApps\Microsoft.WindowsCalculator_8wekyb3d8bbwe\CalculatorApp.exe"
                } else {
                    r"C:\fixture\Safari.exe"
                }
                .to_string(),
            )
        };
        let title = |_| String::new();
        let vault = store_frame(1, store_pid, 11, [0, 0, 400, 300]);

        let raws = vec![
            raw(2, 10, [0, 0, 800, 600]),
            store_frame(3, other_store_pid, 13, [0, 0, 800, 600]),
            vault.clone(),
        ];
        assert_eq!(
            password_manager_rects_for(&raws, Some(store_pid), &exe, &title),
            vec![[0.0, 0.0, 400.0, 300.0]]
        );

        let raws = vec![raw(2, 10, [200, 0, 600, 400]), vault.clone()];
        assert_eq!(
            password_manager_rects_for(&raws, Some(host_pid), &exe, &title),
            vec![[0.0, 0.0, 200.0, 300.0]]
        );
        assert_eq!(
            password_manager_rects(&raws, &exe, &title),
            vec![[0.0, 0.0, 200.0, 300.0]]
        );

        let raws = vec![store_frame(4, store_pid, 14, [200, 0, 400, 300]), vault];
        assert_eq!(
            password_manager_rects_for(&raws, Some(store_pid), &exe, &title),
            vec![[200.0, 0.0, 200.0, 300.0], [0.0, 0.0, 200.0, 300.0]]
        );
    }

    #[test]
    fn visible_parts_splits_center_hole_into_four_non_overlapping_strips() {
        let base = [0.0, 0.0, 100.0, 100.0];
        let hole = [20.0, 30.0, 40.0, 20.0];
        let parts = visible_parts(base, &[hole]);
        assert_eq!(
            parts,
            vec![
                [0.0, 0.0, 100.0, 30.0],
                [0.0, 50.0, 100.0, 50.0],
                [0.0, 30.0, 20.0, 20.0],
                [60.0, 30.0, 40.0, 20.0],
            ]
        );
        let total_area: f64 = parts.iter().map(|r| r[2] * r[3]).sum();
        assert_eq!(total_area, 100.0 * 100.0 - 40.0 * 20.0);
        assert!(visible_parts(base, &[base]).is_empty());
        assert_eq!(
            visible_parts([0.0, 0.0, 0.0, 10.0], &[]),
            Vec::<[f64; 4]>::new()
        );
    }

    #[test]
    fn rect_conversions_and_identity_bridge() {
        assert_eq!(
            rect_xywh_to_ltrb([10.2, 20.8, 30.1, 40.2]),
            [10, 20, 41, 61]
        );
        let binding = TargetBinding {
            pid: 42,
            start_time: 12345,
        };
        let id = binding.with_hwnd(99);
        assert_eq!(
            id,
            WindowIdentity {
                hwnd: 99,
                pid: 42,
                creation_time_100ns: 12345,
            }
        );
        assert_eq!(TargetBinding::from_window_identity(id), binding);
    }

    #[test]
    fn filetime_joins_the_halves() {
        assert_eq!(filetime(0x0000_0001, 0x01DB_0000), 0x01DB_0000_0000_0001);
    }

    #[test]
    fn lists_visible_uncloaked_windows_with_their_instance() {
        let mut cloaked = raw(3, 20, [0, 0, 100, 100]);
        cloaked.cloaked = true;
        let mut minimized = raw(4, 10, [0, 0, 100, 100]);
        minimized.iconic = true;
        let mut hidden = raw(5, 10, [0, 0, 100, 100]);
        hidden.visible = false;
        let raws = [
            raw(1, 10, [100, 50, 500, 350]),
            raw(2, 99, [0, 0, 10, 10]),
            cloaked,
            minimized,
            hidden,
        ];
        let start = |pid: u32| (pid != 99).then_some(u64::from(pid) * 1000);
        let list = window_infos(&raws, &start);
        assert_eq!(list.len(), 3);
        assert_eq!(
            list[0].1,
            WindowInfo {
                owner: TargetBinding {
                    pid: 10,
                    start_time: 10000,
                },
                rect: [100.0, 50.0, 400.0, 300.0],
                on_screen: true,
            }
        );
        assert!(!list[1].1.on_screen);
        assert!(!list[2].1.on_screen);
    }

    #[test]
    fn a_store_app_frame_belongs_to_the_app_not_the_frame_host() {
        let mut frame = raw(1, 500, [0, 0, 300, 400]);
        frame.class = FRAME_HOST_CLASS.into();
        frame.frame_host = true;
        frame.hosted = vec![
            ("ApplicationFrameTitleBarWindow".into(), 500, 11),
            (CORE_WINDOW_CLASS.into(), 42, 12),
        ];
        assert_eq!(owner(&frame), (42, 12));

        let mut imposter = frame.clone();
        imposter.frame_host = false;
        assert_eq!(owner(&imposter), (500, 1));

        let list = window_infos(&[frame.clone()], &|pid| Some(u64::from(pid)));
        assert_eq!((list[0].0, list[0].1.owner.pid), (1, 42));

        frame.hosted.truncate(1);
        assert_eq!(owner(&frame), (500, 1));

        let mut other = raw(2, 7, [0, 0, 1, 1]);
        other.hosted = vec![(CORE_WINDOW_CLASS.into(), 42, 12)];
        assert_eq!(owner(&other), (7, 2));
    }

    #[test]
    fn names_the_frame_host_image_in_any_folder_and_case() {
        assert!(is_frame_host_image(
            r"C:\Windows\System32\ApplicationFrameHost.exe"
        ));
        assert!(is_frame_host_image(
            r"C:\WINDOWS\system32\applicationframehost.EXE"
        ));
        assert!(!is_frame_host_image(
            r"C:\Windows\Temp\ApplicationFrameHost.exe.evil"
        ));
        assert!(!is_frame_host_image(r"C:\x\NotApplicationFrameHost.exe"));
        assert!(!is_frame_host_image(""));
    }

    #[test]
    fn binding_one_store_app_never_captures_another() {
        let frame = |hwnd, app_pid, core| RawWindow {
            class: FRAME_HOST_CLASS.into(),
            frame_host: true,
            hosted: vec![(CORE_WINDOW_CLASS.into(), app_pid, core)],
            ..raw(hwnd, 500, [0, 0, 100, 100])
        };
        let list = window_infos(&[frame(1, 42, 11), frame(2, 43, 12)], &|pid| {
            Some(u64::from(pid))
        });
        let calculator = TargetBinding {
            pid: 42,
            start_time: 42,
        };
        let order = paint_order(&list, calculator);
        assert_eq!(order.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        let host = TargetBinding {
            pid: 500,
            start_time: 500,
        };
        assert!(paint_order(&list, host).is_empty());
    }

    fn store_desktop() -> Vec<RawWindow> {
        let frame = |hwnd, hosted: Vec<(String, u32, isize)>| RawWindow {
            class: FRAME_HOST_CLASS.into(),
            frame_host: true,
            hosted,
            ..raw(hwnd, 500, [0, 0, 400, 300])
        };
        let title_bar = ("ApplicationFrameTitleBarWindow".to_string(), 500, 90);
        vec![
            frame(
                1,
                vec![title_bar.clone(), (CORE_WINDOW_CLASS.into(), 42, 11)],
            ),
            frame(
                2,
                vec![title_bar.clone(), (CORE_WINDOW_CLASS.into(), 43, 12)],
            ),
            frame(3, vec![title_bar]),
            RawWindow {
                class: FRAME_HOST_CLASS.into(),
                hosted: vec![(CORE_WINDOW_CLASS.into(), 42, 11)],
                ..raw(4, 600, [0, 0, 400, 300])
            },
        ]
    }

    fn store_image(pid: u32) -> Option<String> {
        Some(
            match pid {
                500 => r"C:\Windows\System32\ApplicationFrameHost.exe",
                42 => {
                    r"C:\Program Files\WindowsApps\Microsoft.WindowsNotepad_8wekyb3d8bbwe\Notepad\Notepad.exe"
                }
                43 => {
                    r"C:\Program Files\WindowsApps\Microsoft.WindowsCalculator_8wekyb3d8bbwe\CalculatorApp.exe"
                }
                600 => r"C:\Tools\lookalike.exe",
                _ => return None,
            }
            .to_string(),
        )
    }

    #[test]
    fn store_notepad_is_found_through_the_frame_host_and_shares_only_its_frame() {
        let raws = store_desktop();
        let start = |pid: u32| Some(u64::from(pid) * 10);
        let notitle = |_| String::new();
        let notepad = find_target_in(&raws, "Notepad", &start, &store_image, &notitle).unwrap();
        assert_eq!(
            notepad,
            TargetBinding {
                pid: 42,
                start_time: 420,
            }
        );
        let list = window_infos(&raws, &start);
        let shared: Vec<isize> = paint_order(&list, notepad)
            .iter()
            .map(|(h, _)| *h)
            .collect();
        assert_eq!(shared, vec![1]);

        let calculator =
            find_target_in(&raws, "calculatorapp.exe", &start, &store_image, &notitle).unwrap();
        assert_eq!(calculator.pid, 43);
        let shared: Vec<isize> = paint_order(&list, calculator)
            .iter()
            .map(|(h, _)| *h)
            .collect();
        assert_eq!(shared, vec![2]);
    }

    #[test]
    fn the_frame_host_itself_is_never_bound() {
        let raws = store_desktop();
        let start = |pid: u32| Some(u64::from(pid));
        for name in [
            "ApplicationFrameHost",
            "applicationframehost.EXE",
            r"C:\Windows\System32\ApplicationFrameHost.exe",
        ] {
            let e =
                find_target_in(&raws, name, &start, &store_image, &|_| String::new()).unwrap_err();
            assert!(
                e.contains("cannot share ApplicationFrameHost"),
                "{name}: {e}"
            );
            assert!(!e.contains("Windows considered"), "{name}: {e}");
            let e = find_target(&window_infos(&raws, &start), name, &store_image).unwrap_err();
            assert!(
                e.contains("cannot share ApplicationFrameHost"),
                "{name}: {e}"
            );
        }
    }

    #[test]
    fn no_match_lists_the_windows_considered() {
        let mut minimized = raw(5, 42, [0, 0, 400, 300]);
        minimized.iconic = true;
        let mut elsewhere = raw(6, 43, [0, 0, 400, 300]);
        elsewhere.cloaked = true;
        let mut hidden = raw(7, 44, [0, 0, 400, 300]);
        hidden.visible = false;
        let mut raws = store_desktop();
        raws.extend([minimized, elsewhere, hidden, raw(8, 77, [0, 0, 400, 300])]);
        let start = |pid: u32| (pid != 77).then_some(u64::from(pid));
        let title = |h: isize| match h {
            1 => "Untitled - Notepad".to_string(),
            5 => "notes.txt - Notepad".to_string(),
            8 => "x".repeat(100),
            _ => format!("window {h}"),
        };
        let e = find_target_in(&raws, "Word", &start, &store_image, &title).unwrap_err();
        assert!(
            e.starts_with("no visible window of an app named \"Word\"; start it first."),
            "{e}"
        );
        for line in [
            "  \"Untitled - Notepad\" Notepad.exe (pid 42): on screen",
            "  \"window 2\" CalculatorApp.exe (pid 43): on screen",
            "  \"window 3\" ApplicationFrameHost.exe (pid 500): Store app frame whose app was not found",
            "  \"window 4\" lookalike.exe (pid 600): on screen",
            "  \"notes.txt - Notepad\" Notepad.exe (pid 42): minimized",
            "  \"window 6\" CalculatorApp.exe (pid 43): cloaked",
        ] {
            assert!(e.contains(line), "missing {line:?} in:\n{e}");
        }
        assert!(!e.contains("window 7"), "{e}");
        assert!(
            e.contains(&format!(
                "  \"{}…\" (process not readable) (pid 77): process not readable",
                "x".repeat(60)
            )),
            "{e}"
        );
        assert!(!e.contains("WindowsApps"), "{e}");

        let many: Vec<RawWindow> = (1..=50).map(|h| raw(h, 9, [0, 0, 1, 1])).collect();
        let e = find_target_in(&many, "Word", &start, &|_| None, &|_| String::new()).unwrap_err();
        assert_eq!(e.lines().count(), 1 + MAX_CONSIDERED + 1, "{e}");
        assert!(e.ends_with("  … and 10 more"), "{e}");

        let e = find_target_in(&[], "Word", &start, &store_image, &title).unwrap_err();
        assert!(e.ends_with("No visible window was found at all"), "{e}");
    }

    #[test]
    fn private_mode_paints_only_the_target_bottom_first() {
        let me = TargetBinding {
            pid: 10,
            start_time: 1,
        };
        let other = TargetBinding {
            pid: 11,
            start_time: 1,
        };
        let reused = TargetBinding {
            pid: 10,
            start_time: 2,
        };
        let w = |owner, x| WindowInfo {
            owner,
            rect: [x, 0.0, 10.0, 10.0],
            on_screen: true,
        };
        let list = vec![
            (1, w(me, 1.0)),
            (2, w(other, 2.0)),
            (3, w(reused, 3.0)),
            (4, w(me, 4.0)),
        ];
        assert_eq!(
            paint_order(&list, me),
            vec![(4, [4.0, 0.0, 10.0, 10.0]), (1, [1.0, 0.0, 10.0, 10.0])]
        );
    }

    #[test]
    fn keys_go_to_the_focus_then_caret_then_active_window() {
        assert_eq!(first_window(&[7, 8, 9], 1), 7);
        assert_eq!(first_window(&[0, 8, 9], 1), 8);
        assert_eq!(first_window(&[0, 0, 9], 1), 9);
        assert_eq!(first_window(&[0, 0, 0], 1), 1);
    }

    fn exe_matches_0_2_0(image_path: &str, name: &str) -> bool {
        let file = image_path.rsplit(['\\', '/']).next().unwrap_or(image_path);
        let stem = file
            .strip_suffix(".exe")
            .or_else(|| file.strip_suffix(".EXE"))
            .unwrap_or(file);
        let want = name.rsplit(['\\', '/']).next().unwrap_or(name);
        let want = want
            .strip_suffix(".exe")
            .or_else(|| want.strip_suffix(".EXE"))
            .unwrap_or(want);
        !want.is_empty() && stem.eq_ignore_ascii_case(want)
    }

    #[test]
    fn private_only_adds_apps_never_loses_one() {
        let stems = [
            "notepad", "Notepad", "a.EXe", "a.exe", "a.Exe", "a", "", ".", "x.y",
        ];
        let suffixes = [
            "", ".exe", ".EXE", ".Exe", ".eXe", ".exE", ".exe.exe", ".EXe.exe", ".exe.bak",
        ];
        let names: Vec<String> = stems
            .iter()
            .flat_map(|s| suffixes.iter().map(move |x| format!("{s}{x}")))
            .flat_map(|n| {
                [
                    n.clone(),
                    format!(r"C:\Program Files\App\{n}"),
                    format!("C:/apps/{n}"),
                ]
            })
            .collect();
        let mut added = 0;
        for image in &names {
            for name in &names {
                let (old, new) = (exe_matches_0_2_0(image, name), exe_matches(image, name));
                assert!(!old || new, "{image:?} with {name:?}");
                added += usize::from(new && !old);
            }
        }
        assert!(added > 0);
        assert!(exe_matches(r"C:\x\a.EXe", "a.EXe.exe"));
    }

    #[test]
    fn private_matches_a_full_path_and_a_bare_exe_name_in_any_case() {
        let image = r"C:\Windows\System32\NOTEPAD.Exe";
        for name in [
            "notepad",
            "Notepad.exe",
            "notepad.EXE",
            "NotePad.eXe",
            r"C:\Windows\System32\notepad.exe",
            "c:/windows/system32/Notepad.ExE",
        ] {
            assert!(exe_matches(image, name), "{name:?}");
        }
        assert!(!exe_matches(image, "notepad.com"));
        assert!(!exe_matches(image, r"C:\Windows\notepad++.exe"));
    }

    #[test]
    fn private_matches_a_mixed_case_exe_suffix_on_either_side() {
        assert!(exe_matches("notepad.exe", "C:/Windows/Notepad.Exe"));
        assert!(exe_matches(r"C:\Apps\笔记.Pro.eXe", "笔记.pro"));
        assert!(!exe_matches("editor.exe.bak", "editor"));
        assert!(!exe_matches("editor.exe.exe", "editor"));
        assert!(exe_matches(".ExE", ".ExE"));
    }

    #[test]
    fn finds_the_target_by_executable_name() {
        assert!(exe_matches(r"C:\Windows\System32\notepad.exe", "Notepad"));
        assert!(exe_matches(
            r"C:\x\freefall-fixture.exe",
            "freefall-fixture.exe"
        ));
        assert!(!exe_matches(r"C:\x\notepad++.exe", "notepad"));
        assert!(!exe_matches(r"C:\x\a.exe", ""));

        let a = TargetBinding {
            pid: 1,
            start_time: 5,
        };
        let b = TargetBinding {
            pid: 2,
            start_time: 6,
        };
        let w = |owner, on_screen| WindowInfo {
            owner,
            rect: [0.0, 0.0, 1.0, 1.0],
            on_screen,
        };
        let list = vec![(1, w(a, false)), (2, w(b, true)), (3, w(a, true))];
        let image = |pid: u32| {
            Some(if pid == 1 {
                r"C:\a\notepad.exe".to_string()
            } else {
                r"C:\b\calc.exe".to_string()
            })
        };
        assert_eq!(find_target(&list, "notepad", &image).unwrap(), a);
        assert_eq!(find_target(&list, "Notepad.ExE", &image).unwrap(), a);
        assert!(
            find_target(&list, "word", &image)
                .unwrap_err()
                .ends_with("start it first")
        );
    }

    #[test]
    fn a_console_program_in_windows_terminal_is_never_bound_to_the_terminal() {
        let terminal = TargetBinding {
            pid: 1,
            start_time: 5,
        };
        let w = |on_screen| WindowInfo {
            owner: terminal,
            rect: [0.0, 0.0, 1.0, 1.0],
            on_screen,
        };
        let list = vec![(1, w(true)), (2, w(true))];
        let image =
            |_| Some(r"C:\Program Files\WindowsApps\Terminal\WindowsTerminal.exe".to_string());
        for (name, stem) in [
            ("cmd", "cmd"),
            ("powershell.exe", "powershell.exe"),
            (r"C:\x\pwsh", "pwsh"),
        ] {
            let e = find_target(&list, name, &image).unwrap_err();
            assert!(e.contains("Private mode cannot share it"), "{e}");
            assert!(e.contains(&format!("(conhost.exe {stem})")), "{e}");
            assert!(!e.contains("--private"), "{e}");
        }
        assert!(find_target(&list, "windowsterminal", &image).is_err());
        let hidden = vec![(1, w(false))];
        assert!(
            find_target(&hidden, "cmd", &image)
                .unwrap_err()
                .ends_with("start it first")
        );
    }

    #[test]
    fn windows_terminal_itself_is_refused_in_any_case() {
        let terminal = TargetBinding {
            pid: 1,
            start_time: 5,
        };
        let w = WindowInfo {
            owner: terminal,
            rect: [0.0, 0.0, 1.0, 1.0],
            on_screen: true,
        };
        let list = vec![(1, w.clone())];
        let image =
            |_| Some(r"C:\Program Files\WindowsApps\Terminal\WindowsTerminal.exe".to_string());
        for name in [
            "WindowsTerminal",
            "windowsterminal",
            "WINDOWSTERMINAL",
            "WindowsTerminal.exe",
            "windowsterminal.EXE",
            r"C:\Program Files\WindowsApps\Terminal\WindowsTerminal.exe",
        ] {
            let e = find_target(&list, name, &image).unwrap_err();
            assert!(e.contains("cannot share Windows Terminal"), "{name}: {e}");
            assert!(e.contains("console window of its own"), "{name}: {e}");
            assert!(!e.contains("--private WindowsTerminal"), "{name}: {e}");
        }
        assert!(
            find_target(&[], "WindowsTerminal", &image)
                .unwrap_err()
                .contains("cannot share Windows Terminal")
        );

        let shell = TargetBinding {
            pid: 2,
            start_time: 7,
        };
        let list = vec![(1, w.clone()), (2, WindowInfo { owner: shell, ..w })];
        let image = |pid: u32| {
            Some(if pid == 1 {
                r"C:\Program Files\WindowsApps\Terminal\WindowsTerminal.exe".to_string()
            } else {
                r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe".to_string()
            })
        };
        assert_eq!(find_target(&list, "powershell", &image).unwrap(), shell);
        assert_eq!(find_target(&list, "PowerShell.exe", &image).unwrap(), shell);
    }

    fn child(hwnd: isize, class: &str) -> ChildWindow {
        ChildWindow {
            hwnd,
            text_control: is_text_control_class(class),
            visible: true,
            enabled: true,
            has_area: true,
            password: false,
            read_only: false,
            under_clicked: false,
        }
    }

    fn bg(active: isize) -> ThreadFocus {
        ThreadFocus {
            active: (active, active != 0),
            ..ThreadFocus::default()
        }
    }

    #[test]
    fn background_key_target_selects_writable_child_and_skips_passwords() {
        let focus = ThreadFocus {
            focus: (7, true),
            active: (1, true),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(
                focus,
                LastClick::Window(9),
                &[child(10, "RichEditD2DPT")],
                1
            ),
            Ok(KeyTarget::Focus(7))
        );
        let caret = ThreadFocus {
            caret: (8, true),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(caret, LastClick::None, &[child(10, "RichEditD2DPT")], 1),
            Ok(KeyTarget::Focus(8))
        );

        let mut hidden_tab = child(11, "RichEditD2DPT");
        hidden_tab.visible = false;
        let notepad_children = vec![
            child(10, "NotepadTextBox"),
            child(12, "RichEditD2DPT"),
            hidden_tab,
            child(13, "Windows.UI.Composition.DesktopWindowContentBridge"),
        ];
        assert_eq!(
            background_key_target(bg(1), LastClick::None, &notepad_children, 1),
            Ok(KeyTarget::UniqueText(12))
        );

        let mut clicked_wrapper = notepad_children.clone();
        clicked_wrapper[0].under_clicked = true;
        clicked_wrapper[1].under_clicked = true;
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(10), &clicked_wrapper, 1),
            Ok(KeyTarget::ClickedText(12))
        );

        let mut pw = child(21, "EDIT");
        pw.password = true;
        let mut ro = child(22, "Edit");
        ro.read_only = true;
        let fixture_children = vec![child(20, "EDIT"), pw, ro, child(23, "BUTTON")];
        assert_eq!(
            background_key_target(bg(1), LastClick::None, &fixture_children, 1),
            Ok(KeyTarget::UniqueText(20))
        );

        let two_fields = vec![child(30, "EDIT"), child(31, "EDIT")];
        assert_eq!(
            background_key_target(bg(1), LastClick::None, &two_fields, 1),
            Ok(KeyTarget::AmbiguousText(1))
        );
        let mut clicked_31 = two_fields.clone();
        clicked_31[1].under_clicked = true;
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(31), &clicked_31, 1),
            Ok(KeyTarget::ClickedText(31))
        );

        let mut custom = vec![child(40, "CustomEditorPane")];
        custom[0].under_clicked = true;
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(40), &custom, 1),
            Ok(KeyTarget::Clicked(40))
        );
        assert_eq!(
            background_key_target(bg(99), LastClick::None, &custom, 1),
            Ok(KeyTarget::TopFallback(99))
        );
        assert_eq!(
            background_key_target(bg(0), LastClick::Window(1), &custom, 1),
            Ok(KeyTarget::TopFallback(1))
        );
    }

    #[test]
    fn a_click_on_the_top_window_never_moves_keys_to_another_field() {
        let plain = [child(52, "Edit")];
        assert_eq!(
            background_key_target(bg(1), LastClick::None, &plain, 9),
            Ok(KeyTarget::UniqueText(52))
        );
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(9), &plain, 9),
            Ok(KeyTarget::TopFallback(1))
        );
        assert_eq!(
            background_key_target(bg(0), LastClick::Window(9), &plain, 9),
            Ok(KeyTarget::TopFallback(9))
        );
    }

    #[test]
    fn background_key_target_refuses_focus_in_another_process() {
        let notepad = [child(10, "RichEditD2DPT")];
        let foreign_focus = ThreadFocus {
            focus: (77, false),
            active: (1, true),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(foreign_focus, LastClick::None, &notepad, 1),
            Err("off_target_window")
        );
        assert_eq!(
            background_key_target(foreign_focus, LastClick::Window(10), &notepad, 1),
            Err("off_target_window")
        );
        let foreign_caret = ThreadFocus {
            caret: (78, false),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(foreign_caret, LastClick::None, &notepad, 1),
            Err("off_target_window")
        );
        let foreign_active = ThreadFocus {
            active: (79, false),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(foreign_active, LastClick::None, &notepad, 1),
            Err("off_target_window")
        );
        let mixed = ThreadFocus {
            focus: (7, true),
            caret: (78, false),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(mixed, LastClick::None, &notepad, 1),
            Err("off_target_window")
        );
    }

    #[test]
    fn background_key_target_refuses_a_clicked_password_field_of_any_class() {
        let mut winforms_pw = child(50, "WindowsForms10.EDIT.app.0.141b42a_r6_ad1");
        winforms_pw.text_control = false;
        winforms_pw.password = true;
        winforms_pw.under_clicked = true;
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(50), &[winforms_pw.clone()], 1),
            Err(MAY_BE_PASSWORD)
        );

        let mut vcl_pw = child(51, "TEdit");
        vcl_pw.password = true;
        vcl_pw.under_clicked = true;
        let login = vec![child(52, "Edit"), vcl_pw];
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(51), &login, 1),
            Err(MAY_BE_PASSWORD)
        );
        assert_eq!(
            background_key_target(bg(1), LastClick::Lost, &login, 1),
            Ok(KeyTarget::TopFallback(1))
        );

        let mut panel = child(60, "TPanel");
        panel.under_clicked = true;
        let mut inner_pw = child(61, "Edit");
        inner_pw.password = true;
        inner_pw.under_clicked = true;
        let mut inner_user = child(62, "Edit");
        inner_user.under_clicked = true;
        assert_eq!(
            background_key_target(
                bg(1),
                LastClick::Window(60),
                &[panel, inner_pw, inner_user],
                1
            ),
            Err(MAY_BE_PASSWORD)
        );
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(70), &[child(52, "Edit")], 1),
            Err(MAY_BE_PASSWORD)
        );

        let mut unread = child(80, "CustomEditorPane");
        unread.password = true;
        unread.under_clicked = true;
        assert_eq!(
            background_key_target(bg(1), LastClick::Window(80), &[unread], 1),
            Err(MAY_BE_PASSWORD)
        );

        let focused = ThreadFocus {
            focus: (50, true),
            ..ThreadFocus::default()
        };
        assert_eq!(
            background_key_target(focused, LastClick::Window(50), &[winforms_pw], 1),
            Ok(KeyTarget::Focus(50))
        );
    }

    #[test]
    fn desktop_taskbar_and_desktop_window_classes_are_the_shell() {
        for class in [
            "Progman",
            "WorkerW",
            "Shell_TrayWnd",
            "Shell_SecondaryTrayWnd",
            "#32769",
        ] {
            assert!(is_shell_window(class), "{class}");
        }
        for class in [
            "CabinetWClass",
            "ExploreWClass",
            "Notepad",
            "Chrome_WidgetWin_1",
            "progman",
            "",
        ] {
            assert!(!is_shell_window(class), "{class}");
        }
    }

    #[test]
    fn file_explorer_reads_its_folder_window_not_the_desktop_icons() {
        let explorer = [
            (1, "Progman"),
            (2, "Shell_TrayWnd"),
            (3, "CabinetWClass"),
            (4, "WorkerW"),
            (5, "Shell_SecondaryTrayWnd"),
            (6, "CabinetWClass"),
        ];
        assert_eq!(ax_windows(&explorer), vec![3, 6]);
    }

    #[test]
    fn without_a_folder_window_explorer_keeps_every_window() {
        let no_folder = [
            (1, "Progman"),
            (2, "Shell_TrayWnd"),
            (3, "XamlExplorerHostIslandWindow"),
        ];
        assert_eq!(ax_windows(&no_folder), vec![1, 2, 3]);
    }

    #[test]
    fn with_a_folder_window_an_unnamed_window_is_left_out_too() {
        let explorer = [
            (1, "Progman"),
            (2, ""),
            (3, "CabinetWClass"),
            (4, "ExploreWClass"),
        ];
        assert_eq!(ax_windows(&explorer), vec![3, 4]);
    }

    #[test]
    fn other_apps_and_a_shell_only_target_are_unchanged() {
        let notepad = [(7, "Notepad"), (8, "#32770")];
        assert_eq!(ax_windows(&notepad), vec![7, 8]);
        let desktop = [(1, "Progman"), (2, "Shell_TrayWnd")];
        assert_eq!(ax_windows(&desktop), vec![1, 2]);
        assert!(ax_windows(&[]).is_empty());
    }

    #[test]
    fn private_file_explorer_captures_its_folder_window_not_the_desktop() {
        let rect = |w: f64, h: f64| [0.0, 0.0, w, h];
        let order = vec![
            (1, rect(1536.0, 864.0)),
            (3, rect(753.0, 420.0)),
            (2, rect(1536.0, 72.0)),
        ];
        let class =
            |h: isize| ["", "Progman", "Shell_TrayWnd", "CabinetWClass"][h as usize].to_string();
        assert_eq!(
            shared_windows(order.clone(), class),
            vec![(3, rect(753.0, 420.0))]
        );
        let desktop = vec![order[0], order[2]];
        assert_eq!(shared_windows(desktop.clone(), class), desktop);
        let notepad = vec![(7, rect(800.0, 600.0)), (8, rect(300.0, 200.0))];
        let classes = |h: isize| if h == 7 { "Notepad" } else { "#32770" }.to_string();
        assert_eq!(shared_windows(notepad.clone(), classes), notepad);
    }

    #[test]
    fn unchanged_layout_keeps_every_stream() {
        let a = vec![(1, [0, 0, 100, 100]), (2, [100, 0, 100, 100])];
        assert!(stale_monitor_keys(&a, &a).is_empty());
    }

    #[test]
    fn moved_monitor_drops_only_its_stream() {
        let old = vec![(1, [0, 0, 100, 100]), (2, [100, 156, 200, 200])];
        let new = vec![(1, [0, 0, 100, 100]), (2, [100, 0, 200, 200])];
        assert_eq!(stale_monitor_keys(&old, &new), vec![-2]);
    }

    #[test]
    fn replugged_or_reordered_monitors_drop_their_streams() {
        let old = vec![(1, [0, 0, 100, 100]), (2, [100, 0, 100, 100])];
        let new = vec![(7, [0, 0, 100, 100]), (8, [100, 0, 100, 100])];
        assert_eq!(stale_monitor_keys(&old, &new), vec![-1, -2]);
        let shorter = vec![(1, [0, 0, 100, 100])];
        assert_eq!(stale_monitor_keys(&old, &shorter), vec![-2]);
    }
}
