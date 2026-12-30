//! Fail-closed Windows visual preflight, thread-local physical-pixel DPI guard,
//! 3-checkpoint abort-in-place drag verifier, and topological caret-vs-glyph ROI detector.
//!
//! All Win32 queries enter [`PhysicalPixels`] (`PER_MONITOR_AWARE_V2`) on the calling thread
//! and restore the previous thread awareness context on drop so shared Tokio worker threads
//! are never left in a mutated DPI state.

use std::marker::PhantomData;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::WinError;
use crate::capture::CaptureRect;

/// Default approach lead ceiling on Windows (accounts for ~15.6 ms system timer granularity).
pub const WINDOWS_DRAG_APPROACH_MAX_LEAD: Duration = Duration::from_millis(40);
/// Default approach lead ceiling on high-resolution non-Windows timers.
pub const DEFAULT_DRAG_APPROACH_MAX_LEAD: Duration = Duration::from_millis(16);

/// RAII thread-local `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` guard.
///
/// Deliberately `!Send` (`PhantomData<*mut ()>`) because Win32 DPI awareness context is
/// thread-local; dropping on another thread would corrupt that thread's awareness state.
pub struct PhysicalPixels {
    #[cfg(windows)]
    previous: windows::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT,
    _not_send: PhantomData<*mut ()>,
}

impl PhysicalPixels {
    /// Enters `PER_MONITOR_AWARE_V2` on the current thread and restores the prior context on drop.
    pub fn enter() -> Result<Self, WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::HiDpi::{
                DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
            };
            let previous =
                unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
            if previous.is_invalid() {
                return Err(WinError::Os(format!(
                    "SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(Self {
                previous,
                _not_send: PhantomData,
            })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {
                _not_send: PhantomData,
            })
        }
    }

    /// Reads the physical desktop cursor coordinates under the active `PER_MONITOR_AWARE_V2` guard.
    pub fn cursor_pos(&self) -> Result<(i32, i32), WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::UI::WindowsAndMessaging::GetPhysicalCursorPos;
            let mut pt = POINT::default();
            unsafe { GetPhysicalCursorPos(&mut pt) }
                .map_err(|e| WinError::Os(format!("GetPhysicalCursorPos failed: {e}")))?;
            Ok((pt.x, pt.y))
        }
        #[cfg(not(windows))]
        {
            Err(WinError::Os("GetPhysicalCursorPos requires Windows".into()))
        }
    }

    /// Queries the physical virtual-desktop bounding rectangle via `GetSystemMetrics`.
    pub fn virtual_desktop_bounds(&self) -> Result<CaptureRect, WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{
                GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
                SM_YVIRTUALSCREEN,
            };
            let x = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
            let y = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
            let width = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) };
            let height = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) };
            if width <= 0 || height <= 0 {
                return Err(WinError::Os(
                    "GetSystemMetrics returned non-positive virtual screen dimensions".into(),
                ));
            }
            Ok(CaptureRect {
                x,
                y,
                width: width as u32,
                height: height as u32,
            })
        }
        #[cfg(not(windows))]
        {
            Err(WinError::Os(
                "virtual desktop query requires Windows".into(),
            ))
        }
    }
}

impl Drop for PhysicalPixels {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows::Win32::UI::HiDpi::SetThreadDpiAwarenessContext;
            unsafe {
                let _ = SetThreadDpiAwarenessContext(self.previous);
            }
        }
    }
}

/// Interactive desktop / UAC / Winlogon gate snapshot obtained via `OpenInputDesktop`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputDesktopStatus {
    pub station_visible: bool,
    pub desktop_name: Option<String>,
    pub interactive: bool,
    pub secure_desktop_suspected: bool,
    pub reason: Option<String>,
}

/// Pure classifier translating window-station visibility and input desktop name into gate status.
pub fn classify_input_desktop(
    station_visible: bool,
    desktop_name: Option<String>,
) -> InputDesktopStatus {
    let Some(name) = desktop_name.filter(|s| !s.trim().is_empty()) else {
        return InputDesktopStatus {
            station_visible,
            desktop_name: None,
            interactive: false,
            secure_desktop_suspected: true,
            reason: Some("input_desktop_unavailable_or_uac".into()),
        };
    };
    let is_default = name.eq_ignore_ascii_case("default");
    let secure_suspected = name.eq_ignore_ascii_case("winlogon")
        || name.eq_ignore_ascii_case("disconnect")
        || name.eq_ignore_ascii_case("screen-saver");
    let interactive = station_visible && is_default;
    let reason = if interactive {
        None
    } else if !station_visible {
        Some("window_station_not_visible".into())
    } else if secure_suspected {
        Some(format!("secure_or_locked_desktop:{name}"))
    } else {
        Some(format!("non_default_desktop:{name}"))
    };
    InputDesktopStatus {
        station_visible,
        desktop_name: Some(name),
        interactive,
        secure_desktop_suspected: secure_suspected,
        reason,
    }
}

/// Probes whether the current interactive input desktop is `"Default"` (not UAC / Winlogon).
pub fn probe_input_desktop() -> InputDesktopStatus {
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        const UOI_FLAGS: i32 = 1;
        const UOI_NAME: i32 = 2;
        const WSF_VISIBLE: u32 = 0x0001;
        const DESKTOP_READOBJECTS: u32 = 0x0001;
        const DESKTOP_SWITCHDESKTOP: u32 = 0x0100;

        #[repr(C)]
        #[derive(Default)]
        struct UserObjectFlags {
            inherit: i32,
            reserved: i32,
            flags: u32,
        }

        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetProcessWindowStation() -> *mut c_void;
            fn GetUserObjectInformationW(
                h_obj: *mut c_void,
                n_index: i32,
                pv_info: *mut c_void,
                n_length: u32,
                lpn_length_needed: *mut u32,
            ) -> i32;
            fn OpenInputDesktop(
                dw_flags: u32,
                f_inherit: i32,
                dw_desired_access: u32,
            ) -> *mut c_void;
            fn CloseDesktop(h_desktop: *mut c_void) -> i32;
        }

        struct DesktopGuard(*mut c_void);
        impl Drop for DesktopGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe {
                        let _ = CloseDesktop(self.0);
                    }
                }
            }
        }

        let station_visible = unsafe {
            let station = GetProcessWindowStation();
            let mut flags = UserObjectFlags::default();
            let mut needed = 0u32;
            !station.is_null()
                && GetUserObjectInformationW(
                    station,
                    UOI_FLAGS,
                    (&raw mut flags).cast(),
                    size_of::<UserObjectFlags>() as u32,
                    &mut needed,
                ) != 0
                && (flags.flags & WSF_VISIBLE) != 0
        };

        let raw_desktop =
            unsafe { OpenInputDesktop(0, 0, DESKTOP_READOBJECTS | DESKTOP_SWITCHDESKTOP) };
        if raw_desktop.is_null() {
            return classify_input_desktop(station_visible, None);
        }
        let desktop = DesktopGuard(raw_desktop);

        let mut name_buf = [0u16; 256];
        let mut needed = 0u32;
        let ok = unsafe {
            GetUserObjectInformationW(
                desktop.0,
                UOI_NAME,
                name_buf.as_mut_ptr().cast(),
                (name_buf.len() * size_of::<u16>()) as u32,
                &mut needed,
            ) != 0
        };
        if !ok {
            return classify_input_desktop(station_visible, None);
        }
        let nul_pos = name_buf
            .iter()
            .position(|&u| u == 0)
            .unwrap_or(name_buf.len());
        let name = String::from_utf16_lossy(&name_buf[..nul_pos]);
        classify_input_desktop(station_visible, Some(name))
    }
    #[cfg(not(windows))]
    {
        classify_input_desktop(false, None)
    }
}

/// Modal state decoded from Win32 `GUITHREADINFO`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuiModalFlags {
    pub raw_flags: u32,
    pub caret_blinking: bool,
    pub in_move_size: bool,
    pub in_menu_mode: bool,
    pub system_menu_mode: bool,
    pub popup_menu_mode: bool,
    pub active_hwnd: isize,
    pub focus_hwnd: isize,
    pub capture_hwnd: isize,
    pub menu_owner_hwnd: isize,
    pub move_size_hwnd: isize,
}

impl GuiModalFlags {
    pub const GUI_CARETBLINKING: u32 = 0x0001;
    pub const GUI_INMOVESIZE: u32 = 0x0002;
    pub const GUI_INMENUMODE: u32 = 0x0004;
    pub const GUI_SYSTEMMENUMODE: u32 = 0x0008;
    pub const GUI_POPUPMENUMODE: u32 = 0x0010;

    /// Constructs [`GuiModalFlags`] from raw `GUITHREADINFO` fields.
    pub const fn from_raw(
        raw_flags: u32,
        active_hwnd: isize,
        focus_hwnd: isize,
        capture_hwnd: isize,
        menu_owner_hwnd: isize,
        move_size_hwnd: isize,
    ) -> Self {
        Self {
            raw_flags,
            caret_blinking: (raw_flags & Self::GUI_CARETBLINKING) != 0,
            in_move_size: (raw_flags & Self::GUI_INMOVESIZE) != 0,
            in_menu_mode: (raw_flags & Self::GUI_INMENUMODE) != 0,
            system_menu_mode: (raw_flags & Self::GUI_SYSTEMMENUMODE) != 0,
            popup_menu_mode: (raw_flags & Self::GUI_POPUPMENUMODE) != 0,
            active_hwnd,
            focus_hwnd,
            capture_hwnd,
            menu_owner_hwnd,
            move_size_hwnd,
        }
    }

    /// Returns `true` when the target GUI thread is inside a modal menu or move/size loop.
    pub const fn has_blocking_modal(&self) -> bool {
        self.in_move_size
            || self.in_menu_mode
            || self.system_menu_mode
            || self.popup_menu_mode
            || self.menu_owner_hwnd != 0
            || self.move_size_hwnd != 0
    }
}

/// Per-point hit-test and Z-order occlusion result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointHitFacts {
    pub x: i32,
    pub y: i32,
    pub inside_root: bool,
    pub child_hwnd: Option<isize>,
    pub hit_root_hwnd: Option<isize>,
    pub occluded: bool,
    pub occluder_hwnd: Option<isize>,
    pub occluder_class: Option<String>,
}

mod opt_capture_rect_serde {
    use crate::capture::CaptureRect;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct RectRepr {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    }

    pub fn serialize<S: Serializer>(v: &Option<CaptureRect>, s: S) -> Result<S::Ok, S::Error> {
        let repr = v.map(|r| RectRepr {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        });
        repr.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<CaptureRect>, D::Error> {
        let repr = Option::<RectRepr>::deserialize(d)?;
        Ok(repr.map(|r| CaptureRect {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }))
    }
}

/// Complete Win32 visual preflight snapshot gathered under the input lock.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualPreflightFacts {
    pub target_hwnd: isize,
    pub window_exists: bool,
    pub window_visible: bool,
    pub window_cloaked: bool,
    pub window_minimized: bool,
    #[serde(with = "opt_capture_rect_serde")]
    pub extended_frame_bounds: Option<CaptureRect>,
    #[serde(with = "opt_capture_rect_serde")]
    pub outer_bounds: Option<CaptureRect>,
    pub foreground_root_hwnd: Option<isize>,
    pub focus_root_hwnd: Option<isize>,
    pub modal_flags: Option<GuiModalFlags>,
    pub desktop: InputDesktopStatus,
    pub points: Vec<PointHitFacts>,
}

/// Specific fail-closed rejection produced by [`VisualPreflightFacts::evaluate`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PreflightFailure {
    #[error("interactive desktop unavailable (UAC/Winlogon gate): {reason}")]
    SecureDesktop { reason: String },
    #[error("target window {hwnd:#x} no longer exists")]
    WindowMissing { hwnd: isize },
    #[error("target window {hwnd:#x} is hidden or DWM-cloaked")]
    WindowNotVisible { hwnd: isize },
    #[error("target window {hwnd:#x} is minimized (iconic)")]
    WindowMinimized { hwnd: isize },
    #[error("target window bounds unavailable")]
    BoundsUnavailable,
    #[error("target window geometry drifted beyond {tolerance_px} px tolerance")]
    GeometryDrifted {
        expected: CaptureRect,
        actual: CaptureRect,
        tolerance_px: u32,
    },
    #[error("target thread is in a modal menu or move/size loop (flags={raw_flags:#x})")]
    ModalLoopActive { raw_flags: u32 },
    #[error(
        "target window {target_hwnd:#x} does not own active focus (fg={foreground:?}, focus={focus:?})"
    )]
    FocusLost {
        target_hwnd: isize,
        foreground: Option<isize>,
        focus: Option<isize>,
    },
    #[error("point ({x}, {y}) lies outside target window bounds")]
    PointOutsideRoot { x: i32, y: i32 },
    #[error("point ({x}, {y}) is occluded by class={occluder_class:?} hwnd={occluder_hwnd:?}")]
    PointOccluded {
        x: i32,
        y: i32,
        occluder_hwnd: Option<isize>,
        occluder_class: Option<String>,
    },
}

/// Configuration knobs for [`VisualPreflightFacts::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreflightPolicy {
    pub expected_bounds: Option<CaptureRect>,
    pub geometry_tolerance_px: u32,
    pub require_focus: bool,
    pub reject_modals: bool,
}

impl Default for PreflightPolicy {
    fn default() -> Self {
        Self {
            expected_bounds: None,
            geometry_tolerance_px: 2,
            require_focus: false,
            reject_modals: true,
        }
    }
}

impl VisualPreflightFacts {
    /// Returns the authoritative physical bounds (`DWMWA_EXTENDED_FRAME_BOUNDS` preferred over `GetWindowRect`).
    pub const fn effective_bounds(&self) -> Option<CaptureRect> {
        match self.extended_frame_bounds {
            Some(r) => Some(r),
            None => self.outer_bounds,
        }
    }

    /// Evaluates all collected facts fail-closed against `policy`.
    pub fn evaluate(&self, policy: PreflightPolicy) -> Result<(), PreflightFailure> {
        if !self.desktop.interactive {
            return Err(PreflightFailure::SecureDesktop {
                reason: self
                    .desktop
                    .reason
                    .clone()
                    .unwrap_or_else(|| "non_interactive_desktop".into()),
            });
        }
        if !self.window_exists {
            return Err(PreflightFailure::WindowMissing {
                hwnd: self.target_hwnd,
            });
        }
        if !self.window_visible || self.window_cloaked {
            return Err(PreflightFailure::WindowNotVisible {
                hwnd: self.target_hwnd,
            });
        }
        if self.window_minimized {
            return Err(PreflightFailure::WindowMinimized {
                hwnd: self.target_hwnd,
            });
        }

        let Some(actual_bounds) = self.effective_bounds() else {
            return Err(PreflightFailure::BoundsUnavailable);
        };
        if let Some(expected) = policy.expected_bounds
            && !rects_within_tolerance(expected, actual_bounds, policy.geometry_tolerance_px)
        {
            return Err(PreflightFailure::GeometryDrifted {
                expected,
                actual: actual_bounds,
                tolerance_px: policy.geometry_tolerance_px,
            });
        }

        if policy.reject_modals
            && let Some(modal) = self.modal_flags
            && modal.has_blocking_modal()
        {
            return Err(PreflightFailure::ModalLoopActive {
                raw_flags: modal.raw_flags,
            });
        }

        if policy.require_focus
            && (self.foreground_root_hwnd != Some(self.target_hwnd)
                || self.focus_root_hwnd != Some(self.target_hwnd))
        {
            return Err(PreflightFailure::FocusLost {
                target_hwnd: self.target_hwnd,
                foreground: self.foreground_root_hwnd,
                focus: self.focus_root_hwnd,
            });
        }

        for pt in &self.points {
            if !pt.inside_root {
                return Err(PreflightFailure::PointOutsideRoot { x: pt.x, y: pt.y });
            }
            if pt.occluded || pt.hit_root_hwnd != Some(self.target_hwnd) {
                return Err(PreflightFailure::PointOccluded {
                    x: pt.x,
                    y: pt.y,
                    occluder_hwnd: pt.occluder_hwnd.or(pt.hit_root_hwnd),
                    occluder_class: pt.occluder_class.clone(),
                });
            }
        }

        Ok(())
    }
}

fn rect_contains_point(rect: CaptureRect, x: i32, y: i32) -> bool {
    rect.width > 0
        && rect.height > 0
        && x >= rect.x
        && y >= rect.y
        && x.abs_diff(rect.x) < rect.width
        && y.abs_diff(rect.y) < rect.height
}

fn rects_within_tolerance(a: CaptureRect, b: CaptureRect, tol: u32) -> bool {
    a.x.abs_diff(b.x) <= tol
        && a.y.abs_diff(b.y) <= tol
        && a.width.abs_diff(b.width) <= tol
        && a.height.abs_diff(b.height) <= tol
}

/// Probes live Win32 [`VisualPreflightFacts`] for `target_hwnd` and physical `points`
/// under a thread-local [`PhysicalPixels`] (`PER_MONITOR_AWARE_V2`) guard.
pub fn probe_visual_preflight(
    target_hwnd: isize,
    points: &[(i32, i32)],
) -> Result<VisualPreflightFacts, WinError> {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use windows::Win32::Foundation::{HWND, POINT, RECT};
        use windows::Win32::Graphics::Dwm::{
            DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            GA_ROOT, GUITHREADINFO, GW_HWNDPREV, GWL_EXSTYLE, GetAncestor, GetClassNameW,
            GetForegroundWindow, GetGUIThreadInfo, GetWindow, GetWindowLongW, GetWindowRect,
            GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, WS_EX_TRANSPARENT,
            WindowFromPoint,
        };

        let _pixels = PhysicalPixels::enter()?;
        let desktop = probe_input_desktop();
        if target_hwnd == 0 {
            return Ok(VisualPreflightFacts {
                target_hwnd,
                window_exists: false,
                window_visible: false,
                window_cloaked: false,
                window_minimized: false,
                extended_frame_bounds: None,
                outer_bounds: None,
                foreground_root_hwnd: None,
                focus_root_hwnd: None,
                modal_flags: None,
                desktop,
                points: Vec::new(),
            });
        }

        let hwnd = HWND(target_hwnd as *mut c_void);
        let to_capture_rect = |r: RECT| -> Option<CaptureRect> {
            let w = i64::from(r.right) - i64::from(r.left);
            let h = i64::from(r.bottom) - i64::from(r.top);
            if w <= 0 || h <= 0 {
                return None;
            }
            Some(CaptureRect {
                x: r.left,
                y: r.top,
                width: w as u32,
                height: h as u32,
            })
        };

        let read_class = |h: HWND| -> Option<String> {
            let mut buf = [0u16; 128];
            let n = unsafe { GetClassNameW(h, &mut buf) };
            if n <= 0 {
                return None;
            }
            let s = String::from_utf16_lossy(&buf[..n as usize]);
            Some(s.chars().take(64).collect())
        };

        let root_of = |h: HWND| -> Option<HWND> {
            if h.is_invalid() {
                return None;
            }
            let r = unsafe { GetAncestor(h, GA_ROOT) };
            Some(if r.is_invalid() { h } else { r })
        };

        let is_cloaked = |h: HWND| -> bool {
            let mut cloaked = 0u32;
            unsafe {
                DwmGetWindowAttribute(
                    h,
                    DWMWA_CLOAKED,
                    (&raw mut cloaked).cast(),
                    size_of::<u32>() as u32,
                )
                .is_ok()
                    && cloaked != 0
            }
        };

        let window_bounds = |h: HWND| -> (Option<CaptureRect>, Option<CaptureRect>) {
            let mut dwm_rect = RECT::default();
            let extended = unsafe {
                DwmGetWindowAttribute(
                    h,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&raw mut dwm_rect).cast(),
                    size_of::<RECT>() as u32,
                )
                .ok()
                .and_then(|()| to_capture_rect(dwm_rect))
            };
            let mut raw_rect = RECT::default();
            let outer = unsafe {
                GetWindowRect(h, &mut raw_rect)
                    .ok()
                    .and_then(|()| to_capture_rect(raw_rect))
            };
            (extended, outer)
        };

        let window_exists = unsafe { IsWindow(Some(hwnd)).as_bool() };
        if !window_exists {
            return Ok(VisualPreflightFacts {
                target_hwnd,
                window_exists: false,
                window_visible: false,
                window_cloaked: false,
                window_minimized: false,
                extended_frame_bounds: None,
                outer_bounds: None,
                foreground_root_hwnd: None,
                focus_root_hwnd: None,
                modal_flags: None,
                desktop,
                points: Vec::new(),
            });
        }

        let window_visible = unsafe { IsWindowVisible(hwnd).as_bool() };
        let window_cloaked = is_cloaked(hwnd);
        let window_minimized = unsafe { IsIconic(hwnd).as_bool() };
        let (extended_frame_bounds, outer_bounds) = window_bounds(hwnd);
        let effective = extended_frame_bounds.or(outer_bounds);

        let fg_hwnd = unsafe { GetForegroundWindow() };
        let foreground_root_hwnd = root_of(fg_hwnd).map(|h| h.0 as isize);

        let mut modal_flags = None;
        let mut focus_root_hwnd = None;
        let tid = unsafe { GetWindowThreadProcessId(hwnd, None) };
        if tid != 0 {
            let mut gti = GUITHREADINFO {
                cbSize: size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            if unsafe { GetGUIThreadInfo(tid, &mut gti) }.is_ok() {
                focus_root_hwnd = root_of(gti.hwndFocus).map(|h| h.0 as isize);
                modal_flags = Some(GuiModalFlags::from_raw(
                    gti.flags.0,
                    gti.hwndActive.0 as isize,
                    gti.hwndFocus.0 as isize,
                    gti.hwndCapture.0 as isize,
                    gti.hwndMenuOwner.0 as isize,
                    gti.hwndMoveSize.0 as isize,
                ));
            }
        }

        let mut point_facts = Vec::with_capacity(points.len());
        for &(x, y) in points {
            let inside_root = effective.is_some_and(|r| rect_contains_point(r, x, y));
            let child = unsafe { WindowFromPoint(POINT { x, y }) };
            let hit_root = root_of(child);
            let hit_root_raw = hit_root.map(|h| h.0 as isize);

            let mut occluded = hit_root_raw != Some(target_hwnd);
            let mut occluder_hwnd = if occluded { hit_root_raw } else { None };
            let mut occluder_class = if occluded {
                hit_root.and_then(read_class)
            } else {
                None
            };

            // Also walk Z-order upward (`GW_HWNDPREV`) to catch click-through/layered occluders
            // visually covering `(x, y)` above the target window.
            if !occluded {
                let mut prev = hwnd;
                for _ in 0..256 {
                    let Ok(above) = (unsafe { GetWindow(prev, GW_HWNDPREV) }) else {
                        break;
                    };
                    if above.is_invalid() {
                        break;
                    }
                    prev = above;
                    if !unsafe { IsWindowVisible(above).as_bool() }
                        || unsafe { IsIconic(above).as_bool() }
                        || is_cloaked(above)
                    {
                        continue;
                    }
                    let ex_style = unsafe { GetWindowLongW(above, GWL_EXSTYLE) } as u32;
                    if (ex_style & WS_EX_TRANSPARENT.0) != 0 {
                        continue;
                    }
                    let (above_ext, above_outer) = window_bounds(above);
                    if above_ext
                        .or(above_outer)
                        .is_some_and(|r| rect_contains_point(r, x, y))
                    {
                        occluded = true;
                        occluder_hwnd = Some(above.0 as isize);
                        occluder_class = read_class(above);
                        break;
                    }
                }
            }

            point_facts.push(PointHitFacts {
                x,
                y,
                inside_root,
                child_hwnd: (!child.is_invalid()).then_some(child.0 as isize),
                hit_root_hwnd: hit_root_raw,
                occluded,
                occluder_hwnd,
                occluder_class,
            });
        }

        Ok(VisualPreflightFacts {
            target_hwnd,
            window_exists,
            window_visible,
            window_cloaked,
            window_minimized,
            extended_frame_bounds,
            outer_bounds,
            foreground_root_hwnd,
            focus_root_hwnd,
            modal_flags,
            desktop,
            points: point_facts,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = (target_hwnd, points);
        Err(WinError::Os(
            "Win32 visual preflight requires Windows".into(),
        ))
    }
}

/// Identifies the three parallel safety checkpoints along a drag trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DragCheckpointKind {
    Pickup,
    Midpoint,
    Approach,
}

/// Per-checkpoint timing slot `[scheduled_at, deadline]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DragCheckpointSlot {
    pub kind: DragCheckpointKind,
    pub scheduled_at: Instant,
    pub deadline: Instant,
}

/// Outcome of evaluating a 3-checkpoint drag guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DragCheckpointOutcome {
    /// All three checkpoints passed before their respective deadlines; safe to drop at destination.
    AllPassed,
    /// A checkpoint failed or missed its deadline; the held mouse button was aborted in place.
    AbortedInPlace {
        checkpoint: DragCheckpointKind,
        reason: String,
        aborted_at: (i32, i32),
    },
}

/// 3-checkpoint drag safety schedule (`Pickup`, `Midpoint`, `Approach`) with abort-in-place semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DragCheckpoints {
    pub slots: [DragCheckpointSlot; 3],
    pub arrival: Instant,
}

impl DragCheckpoints {
    /// Builds the 3-checkpoint schedule for a drag starting at `start` and arriving at `arrival`.
    pub fn schedule(start: Instant, arrival: Instant) -> Self {
        let max_lead = if cfg!(windows) {
            WINDOWS_DRAG_APPROACH_MAX_LEAD
        } else {
            DEFAULT_DRAG_APPROACH_MAX_LEAD
        };
        Self::schedule_with_approach_lead(start, arrival, max_lead)
    }

    /// Deterministic builder allowing custom approach lead ceiling.
    pub fn schedule_with_approach_lead(
        start: Instant,
        arrival: Instant,
        max_approach_lead: Duration,
    ) -> Self {
        let span = arrival.saturating_duration_since(start);
        let midpoint = start + span / 2;
        let approach_lead = (span / 4).min(max_approach_lead);
        let approach = arrival
            .checked_sub(approach_lead)
            .unwrap_or(start)
            .max(midpoint);

        Self {
            slots: [
                DragCheckpointSlot {
                    kind: DragCheckpointKind::Pickup,
                    scheduled_at: start,
                    deadline: midpoint.max(start),
                },
                DragCheckpointSlot {
                    kind: DragCheckpointKind::Midpoint,
                    scheduled_at: midpoint,
                    deadline: approach.max(midpoint),
                },
                DragCheckpointSlot {
                    kind: DragCheckpointKind::Approach,
                    scheduled_at: approach,
                    deadline: arrival,
                },
            ],
            arrival,
        }
    }

    /// Synchronously evaluates all 3 checkpoints in order; on the first failure, immediately
    /// triggers `abort_in_place` at the current pointer position without traveling further.
    pub fn run_sync<P, A>(
        &self,
        mut probe: P,
        mut current_cursor: impl FnMut() -> (i32, i32),
        mut abort_in_place: A,
    ) -> DragCheckpointOutcome
    where
        P: FnMut(DragCheckpointSlot) -> Result<(), String>,
        A: FnMut((i32, i32)),
    {
        for slot in self.slots {
            if let Err(reason) = probe(slot) {
                let pos = current_cursor();
                abort_in_place(pos);
                return DragCheckpointOutcome::AbortedInPlace {
                    checkpoint: slot.kind,
                    reason,
                    aborted_at: pos,
                };
            }
        }
        DragCheckpointOutcome::AllPassed
    }

    /// Runs all 3 checkpoints concurrently via `tokio::try_join!` so a stalled pickup probe
    /// never prevents midpoint or approach probes from starting; aborts in place on any failure.
    pub async fn run_parallel<F, Fut, C, A>(
        &self,
        probe: F,
        current_cursor: C,
        abort_in_place: A,
    ) -> DragCheckpointOutcome
    where
        F: Fn(DragCheckpointSlot) -> Fut + Sync,
        Fut: std::future::Future<Output = Result<(), String>>,
        C: FnOnce() -> (i32, i32),
        A: FnOnce((i32, i32)),
    {
        let run_one = |slot: DragCheckpointSlot| {
            let probe = &probe;
            async move {
                let now = Instant::now();
                if slot.scheduled_at > now {
                    tokio::time::sleep(slot.scheduled_at - now).await;
                }
                let now = Instant::now();
                if now > slot.deadline {
                    return Err((slot.kind, "checkpoint deadline elapsed before probe".into()));
                }
                let budget = slot.deadline.saturating_duration_since(now);
                match tokio::time::timeout(budget, probe(slot)).await {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(reason)) => Err((slot.kind, reason)),
                    Err(_) => Err((slot.kind, "checkpoint probe timed out".into())),
                }
            }
        };

        let result = tokio::try_join!(
            run_one(self.slots[0]),
            run_one(self.slots[1]),
            run_one(self.slots[2]),
        );

        match result {
            Ok(((), (), ())) => DragCheckpointOutcome::AllPassed,
            Err((checkpoint, reason)) => {
                let pos = current_cursor();
                abort_in_place(pos);
                DragCheckpointOutcome::AbortedInPlace {
                    checkpoint,
                    reason,
                    aborted_at: pos,
                }
            }
        }
    }
}

/// Pixel channel order for raw 32-bit image slices passed to [`compare_roi_topological`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Bgra8,
    Rgba8,
}

/// Topological classification returned by [`compare_roi_topological`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoiChangeKind {
    /// No pixel exceeded channel noise tolerance inside the ROI.
    Unchanged,
    /// Changed pixels form a single contiguous tall narrow solid vertical bar (blinking text caret).
    CaretBlinkOnly,
    /// Changed pixels represent real UI content (glyph typed, button state, multiple strokes, etc.).
    MeaningfulChange,
    /// Inputs had mismatched dimensions, invalid buffers, or out-of-bounds ROI.
    Inconclusive,
}

/// Dimensional bounds classifying a blinking caret stroke.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaretLimits {
    pub max_width_px: u32,
    pub min_height_px: u32,
    pub max_height_px: u32,
    pub channel_noise_tolerance: u8,
}

impl Default for CaretLimits {
    fn default() -> Self {
        Self {
            max_width_px: 4,
            min_height_px: 8,
            max_height_px: 48,
            channel_noise_tolerance: 3,
        }
    }
}

impl CaretLimits {
    /// Derives DPI-aware caret bounds for a display scale factor (e.g. `1.0`, `1.5`, `2.0`).
    pub fn for_scale(scale_factor: f64, is_text_or_enter: bool) -> Self {
        let s = if scale_factor.is_finite() && scale_factor > 0.0 {
            scale_factor.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let max_width_px = if s >= 2.0 {
            4
        } else {
            (2.0 * s).ceil().clamp(1.0, 4.0) as u32
        };
        let max_height_px = if is_text_or_enter {
            (50.0 * s).ceil().min(64.0) as u32
        } else {
            (48.0 * s).ceil().min(64.0) as u32
        };
        Self {
            max_width_px,
            min_height_px: 8,
            max_height_px,
            channel_noise_tolerance: 3,
        }
    }
}

/// Topologically distinguishes a blinking text caret from a real glyph or UI change inside `roi`.
///
/// Works directly on 32-bit `BGRA8888` or `RGBA8888` frames (ignoring alpha):
/// - Rejects any row containing disjoint horizontal runs (e.g., letter strokes or borders).
/// - Rejects any skipped vertical row or horizontally non-overlapping consecutive rows
///   (e.g., dotted `i`, colon `:`, or two separate elements).
/// - Classifies as [`RoiChangeKind::CaretBlinkOnly`] only when the bounding box is a single
///   contiguous solid vertical bar (`width <= max_width_px`, `min_height <= height <= max_height`,
///   `height >= 4 * width`, `shortest_run >= ceil(width / 2)`, fill ratio `>= 75%`).
pub fn compare_roi_topological(
    before: &[u8],
    after: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    roi: CaptureRect,
    limits: CaretLimits,
) -> RoiChangeKind {
    let _ = format; // RGB are channels 0..3 in both BGRA and RGBA (alpha is channel 3).
    if width == 0 || height == 0 || roi.width == 0 || roi.height == 0 {
        return RoiChangeKind::Inconclusive;
    }
    let Some(expected_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return RoiChangeKind::Inconclusive;
    };
    if before.len() != expected_len || after.len() != expected_len {
        return RoiChangeKind::Inconclusive;
    }
    if roi.x < 0 || roi.y < 0 {
        return RoiChangeKind::Inconclusive;
    }
    let rx = roi.x as u32;
    let ry = roi.y as u32;
    if rx.checked_add(roi.width).is_none_or(|end| end > width)
        || ry.checked_add(roi.height).is_none_or(|end| end > height)
    {
        return RoiChangeKind::Inconclusive;
    }

    let stride = (width as usize) * 4;
    let tol = limits.channel_noise_tolerance;
    let (mut left, mut top, mut right, mut bottom) = (rx + roi.width, ry + roi.height, 0u32, 0u32);
    let mut prev_run: Option<(u32, u32)> = None;
    let mut shortest_run = roi.width;
    let mut changed_pixels = 0u32;

    for row in ry..ry + roi.height {
        let row_start = (row as usize) * stride + (rx as usize) * 4;
        let row_end = row_start + (roi.width as usize) * 4;
        let row_a = &before[row_start..row_end];
        let row_b = &after[row_start..row_end];
        if row_a == row_b {
            continue;
        }

        let (mut first, mut last) = (rx + roi.width, 0u32);
        for (col_idx, (pa, pb)) in row_a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(row_b.as_chunks::<4>().0)
            .enumerate()
        {
            if pa[0].abs_diff(pb[0]) <= tol
                && pa[1].abs_diff(pb[1]) <= tol
                && pa[2].abs_diff(pb[2]) <= tol
            {
                continue;
            }
            let col = rx + col_idx as u32;
            // A second disconnected horizontal run on the same row cannot be a single caret.
            if last != 0 && col != last {
                return RoiChangeKind::MeaningfulChange;
            }
            first = first.min(col);
            last = col + 1;
            if last - first > limits.max_width_px {
                return RoiChangeKind::MeaningfulChange;
            }
        }

        if last == 0 {
            continue;
        }

        // Consecutive changed rows must be vertically contiguous and horizontally overlapping.
        if let Some((prev_first, prev_last)) = prev_run
            && (row != bottom || first >= prev_last || last <= prev_first)
        {
            return RoiChangeKind::MeaningfulChange;
        }

        prev_run = Some((first, last));
        top = top.min(row);
        bottom = row + 1;
        left = left.min(first);
        right = right.max(last);

        let box_w = right - left;
        let box_h = bottom - top;
        if box_w > limits.max_width_px || box_h > limits.max_height_px {
            return RoiChangeKind::MeaningfulChange;
        }

        shortest_run = shortest_run.min(last - first);
        changed_pixels += last - first;
    }

    if changed_pixels == 0 {
        return RoiChangeKind::Unchanged;
    }

    let box_w = right - left;
    let box_h = bottom - top;
    if box_w <= limits.max_width_px
        && (limits.min_height_px..=limits.max_height_px).contains(&box_h)
        && box_h >= box_w * 4
        && shortest_run >= box_w.div_ceil(2)
        && u64::from(changed_pixels) * 4 >= u64::from(box_w) * u64::from(box_h) * 3
    {
        RoiChangeKind::CaretBlinkOnly
    } else {
        RoiChangeKind::MeaningfulChange
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn sample_facts() -> VisualPreflightFacts {
        VisualPreflightFacts {
            target_hwnd: 0x1234,
            window_exists: true,
            window_visible: true,
            window_cloaked: false,
            window_minimized: false,
            extended_frame_bounds: Some(CaptureRect {
                x: 100,
                y: 100,
                width: 800,
                height: 600,
            }),
            outer_bounds: Some(CaptureRect {
                x: 92,
                y: 100,
                width: 816,
                height: 608,
            }),
            foreground_root_hwnd: Some(0x1234),
            focus_root_hwnd: Some(0x1234),
            modal_flags: Some(GuiModalFlags::default()),
            desktop: classify_input_desktop(true, Some("Default".into())),
            points: vec![PointHitFacts {
                x: 200,
                y: 200,
                inside_root: true,
                child_hwnd: Some(0x1235),
                hit_root_hwnd: Some(0x1234),
                occluded: false,
                occluder_hwnd: None,
                occluder_class: None,
            }],
        }
    }

    #[test]
    fn desktop_gate_rejects_uac_winlogon_and_invisible_station() {
        let default = classify_input_desktop(true, Some("Default".into()));
        assert!(default.interactive);
        assert!(!default.secure_desktop_suspected);

        let winlogon = classify_input_desktop(true, Some("Winlogon".into()));
        assert!(!winlogon.interactive);
        assert!(winlogon.secure_desktop_suspected);

        let uac_denied = classify_input_desktop(true, None);
        assert!(!uac_denied.interactive);
        assert!(uac_denied.secure_desktop_suspected);

        let hidden_station = classify_input_desktop(false, Some("Default".into()));
        assert!(!hidden_station.interactive);
    }

    #[test]
    fn visual_preflight_evaluates_all_fail_closed_conditions() {
        let policy = PreflightPolicy {
            expected_bounds: Some(CaptureRect {
                x: 100,
                y: 100,
                width: 800,
                height: 600,
            }),
            geometry_tolerance_px: 2,
            require_focus: true,
            reject_modals: true,
        };
        let facts = sample_facts();
        assert_eq!(facts.evaluate(policy), Ok(()));

        // UAC / Winlogon blocks immediately.
        let mut secure = facts.clone();
        secure.desktop = classify_input_desktop(true, Some("Winlogon".into()));
        assert!(matches!(
            secure.evaluate(policy),
            Err(PreflightFailure::SecureDesktop { .. })
        ));

        // Iconic/minimized fails closed.
        let mut iconic = facts.clone();
        iconic.window_minimized = true;
        assert_eq!(
            iconic.evaluate(policy),
            Err(PreflightFailure::WindowMinimized { hwnd: 0x1234 })
        );

        // Geometry drift beyond tolerance fails closed.
        let mut drifted = facts.clone();
        drifted.extended_frame_bounds.as_mut().unwrap().x += 10;
        assert!(matches!(
            drifted.evaluate(policy),
            Err(PreflightFailure::GeometryDrifted { .. })
        ));

        // GUITHREADINFO modal menu blocks input.
        let mut modal = facts.clone();
        modal.modal_flags = Some(GuiModalFlags::from_raw(
            GuiModalFlags::GUI_INMENUMODE,
            0x1234,
            0x1234,
            0,
            0x9999,
            0,
        ));
        assert!(matches!(
            modal.evaluate(policy),
            Err(PreflightFailure::ModalLoopActive { .. })
        ));

        // Occluded point reports occluder_class cleanly.
        let mut occluded = facts.clone();
        occluded.points[0].occluded = true;
        occluded.points[0].hit_root_hwnd = Some(0xABCD);
        occluded.points[0].occluder_hwnd = Some(0xABCD);
        occluded.points[0].occluder_class = Some("#32770".into());
        assert_eq!(
            occluded.evaluate(policy),
            Err(PreflightFailure::PointOccluded {
                x: 200,
                y: 200,
                occluder_hwnd: Some(0xABCD),
                occluder_class: Some("#32770".into()),
            })
        );
    }

    #[test]
    fn drag_checkpoints_schedule_and_abort_in_place_on_midpoint_failure() {
        let start = Instant::now();
        let arrival = start + Duration::from_millis(200);
        let cp =
            DragCheckpoints::schedule_with_approach_lead(start, arrival, Duration::from_millis(40));
        assert_eq!(cp.slots[0].kind, DragCheckpointKind::Pickup);
        assert_eq!(cp.slots[1].kind, DragCheckpointKind::Midpoint);
        assert_eq!(cp.slots[2].kind, DragCheckpointKind::Approach);
        assert_eq!(cp.slots[0].scheduled_at, start);
        assert_eq!(cp.slots[1].scheduled_at, start + Duration::from_millis(100));
        assert_eq!(cp.slots[2].scheduled_at, start + Duration::from_millis(160));

        let aborted_pos = Cell::new(None);
        let outcome = cp.run_sync(
            |slot| {
                if slot.kind == DragCheckpointKind::Midpoint {
                    Err("popup occluded destination".into())
                } else {
                    Ok(())
                }
            },
            || (312, 428),
            |pos| aborted_pos.set(Some(pos)),
        );

        assert_eq!(aborted_pos.get(), Some((312, 428)));
        assert_eq!(
            outcome,
            DragCheckpointOutcome::AbortedInPlace {
                checkpoint: DragCheckpointKind::Midpoint,
                reason: "popup occluded destination".into(),
                aborted_at: (312, 428),
            }
        );
    }

    #[tokio::test]
    async fn drag_checkpoints_parallel_passes_all_three() {
        let start = Instant::now();
        let arrival = start + Duration::from_millis(240);
        let cp =
            DragCheckpoints::schedule_with_approach_lead(start, arrival, Duration::from_millis(45));
        let aborted = Cell::new(false);
        let outcome = cp
            .run_parallel(|_slot| async { Ok(()) }, || (0, 0), |_| aborted.set(true))
            .await;
        assert_eq!(outcome, DragCheckpointOutcome::AllPassed);
        assert!(!aborted.get());
    }

    fn paint_rect(buf: &mut [u8], w: u32, x: u32, y: u32, rw: u32, rh: u32, rgb: [u8; 3]) {
        for py in y..y + rh {
            for px in x..x + rw {
                let idx = ((py * w + px) * 4) as usize;
                buf[idx] = rgb[0];
                buf[idx + 1] = rgb[1];
                buf[idx + 2] = rgb[2];
                buf[idx + 3] = 255;
            }
        }
    }

    #[test]
    fn compare_roi_topological_distinguishes_caret_from_glyphs_and_noise() {
        let (w, h) = (120u32, 80u32);
        let roi = CaptureRect {
            x: 10,
            y: 10,
            width: 100,
            height: 60,
        };
        let limits = CaretLimits::default();
        let before = vec![20u8; (w * h * 4) as usize];

        // Identical frame => Unchanged.
        assert_eq!(
            compare_roi_topological(&before, &before, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::Unchanged
        );

        // Sub-tolerance noise (<=3) => Unchanged.
        let mut noisy = before.clone();
        paint_rect(&mut noisy, w, 30, 20, 20, 20, [22, 23, 21]);
        assert_eq!(
            compare_roi_topological(&before, &noisy, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::Unchanged
        );

        // 2x18 solid vertical blinking caret => CaretBlinkOnly.
        let mut caret = before.clone();
        paint_rect(&mut caret, w, 40, 22, 2, 18, [240, 240, 240]);
        assert_eq!(
            compare_roi_topological(&before, &caret, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::CaretBlinkOnly
        );

        // Dotted 'i' (gap row between dot and stem) => MeaningfulChange!
        let mut dotted_i = before.clone();
        paint_rect(&mut dotted_i, w, 40, 20, 2, 2, [240, 240, 240]);
        paint_rect(&mut dotted_i, w, 40, 24, 2, 12, [240, 240, 240]);
        assert_eq!(
            compare_roi_topological(&before, &dotted_i, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::MeaningfulChange
        );

        // Letter 'H' (two horizontal strokes on same row) => MeaningfulChange!
        let mut glyph_h = before.clone();
        paint_rect(&mut glyph_h, w, 40, 22, 2, 14, [240, 240, 240]);
        paint_rect(&mut glyph_h, w, 46, 22, 2, 14, [240, 240, 240]);
        assert_eq!(
            compare_roi_topological(&before, &glyph_h, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::MeaningfulChange
        );

        // Wide block (8x16) => MeaningfulChange.
        let mut wide = before.clone();
        paint_rect(&mut wide, w, 40, 22, 8, 16, [240, 240, 240]);
        assert_eq!(
            compare_roi_topological(&before, &wide, w, h, PixelFormat::Bgra8, roi, limits),
            RoiChangeKind::MeaningfulChange
        );

        // Out-of-bounds ROI => Inconclusive.
        let bad_roi = CaptureRect {
            x: 100,
            y: 10,
            width: 50,
            height: 20,
        };
        assert_eq!(
            compare_roi_topological(&before, &caret, w, h, PixelFormat::Bgra8, bad_roi, limits),
            RoiChangeKind::Inconclusive
        );
    }

    #[tokio::test]
    async fn drag_checkpoints_parallel_aborts_in_place_on_failure() {
        let start = Instant::now();
        let arrival = start + Duration::from_millis(80);
        let cp =
            DragCheckpoints::schedule_with_approach_lead(start, arrival, Duration::from_millis(20));
        let aborted_pos = Cell::new(None);
        let outcome = cp
            .run_parallel(
                |slot| async move {
                    if slot.kind == DragCheckpointKind::Midpoint {
                        Err("window minimized mid-drag".into())
                    } else {
                        Ok(())
                    }
                },
                || (512, 384),
                |pos| aborted_pos.set(Some(pos)),
            )
            .await;
        assert_eq!(aborted_pos.get(), Some((512, 384)));
        assert_eq!(
            outcome,
            DragCheckpointOutcome::AbortedInPlace {
                checkpoint: DragCheckpointKind::Midpoint,
                reason: "window minimized mid-drag".into(),
                aborted_at: (512, 384),
            }
        );
    }

    #[test]
    fn compare_roi_topological_hidpi_scale_limits() {
        let (w, h) = (120u32, 80u32);
        let roi = CaptureRect {
            x: 10,
            y: 10,
            width: 100,
            height: 60,
        };
        let limits_2x = CaretLimits::for_scale(2.0, true);
        let before = vec![0u8; (w * h * 4) as usize];

        // 4x32 solid caret at 2x DPI => CaretBlinkOnly.
        let mut hidpi_caret = before.clone();
        paint_rect(&mut hidpi_caret, w, 30, 15, 4, 32, [255, 255, 255]);
        assert_eq!(
            compare_roi_topological(
                &before,
                &hidpi_caret,
                w,
                h,
                PixelFormat::Rgba8,
                roi,
                limits_2x
            ),
            RoiChangeKind::CaretBlinkOnly
        );

        // 5x32 exceeds max_width_px (4) => MeaningfulChange.
        let mut too_wide = before.clone();
        paint_rect(&mut too_wide, w, 30, 15, 5, 32, [255, 255, 255]);
        assert_eq!(
            compare_roi_topological(&before, &too_wide, w, h, PixelFormat::Rgba8, roi, limits_2x),
            RoiChangeKind::MeaningfulChange
        );
    }

    #[cfg(windows)]
    #[test]
    fn physical_pixels_guard_enters_and_restores_without_error() {
        let guard = PhysicalPixels::enter().expect("PER_MONITOR_AWARE_V2 available on Windows");
        let desktop = guard
            .virtual_desktop_bounds()
            .expect("virtual screen bounds");
        assert!(desktop.width > 0 && desktop.height > 0);
        drop(guard);

        let desktop_status = probe_input_desktop();
        // Whether running interactively or headless in CI, probe_input_desktop never panics.
        if desktop_status.interactive {
            assert!(desktop_status.desktop_name.is_some());
        }
        let null_facts = probe_visual_preflight(0, &[]).expect("null hwnd probe");
        assert!(!null_facts.window_exists);
    }
}
