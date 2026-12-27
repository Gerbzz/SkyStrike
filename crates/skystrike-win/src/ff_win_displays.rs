//! Multi-monitor virtual screen geometry, DPI scale enumeration, and cursor position via Win32.
//!
//! Coordinates are physical virtual-screen pixels with the origin at the primary display's
//! top-left and Y growing downward. Secondary monitors positioned to the left or above the
//! primary display therefore have negative `x` or `y` origins.
//!
//! Clean-room Rust rewrite of Freefall's `displays_win.py` and `_win32.py` with per-monitor
//! effective DPI scale enumeration via `GetDpiForMonitor`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::WinError;

/// Standard Windows baseline DPI (100% scale = 96 DPI).
pub const STANDARD_DPI: u32 = 96;

/// Win32 `MONITORINFOF_PRIMARY` flag value.
pub const MONITOR_FLAG_PRIMARY: u32 = 1;

/// Physical geometry and DPI scaling metadata for a single active display.
///
/// When per-monitor DPI awareness is active on Windows, `x`, `y`, `width_pt`, and `height_pt`
/// are already in physical virtual-screen pixels, so `scale` is `1.0` (matching Freefall's
/// cross-platform `Mapping` contract) while `dpi_scale` records the monitor's Windows UI
/// scaling factor (`dpi_x / 96.0`, e.g. `1.25`, `1.5`, `2.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    /// Stable per-monitor number extracted from trailing digits of `device_name`
    /// (e.g. `\\.\DISPLAY2` -> `2`), or the 1-based enumeration fallback index.
    pub display_id: u32,
    /// Win32 GDI monitor device name (e.g. `\\.\DISPLAY1`).
    pub device_name: String,
    /// Left origin in physical virtual-screen pixels.
    pub x: f64,
    /// Top origin in physical virtual-screen pixels.
    pub y: f64,
    /// Monitor width in physical virtual-screen pixels.
    pub width_pt: f64,
    /// Monitor height in physical virtual-screen pixels.
    pub height_pt: f64,
    /// Coordinate-space backing pixels per point (`1.0` on per-monitor DPI-aware Windows).
    pub scale: f64,
    /// Effective horizontal DPI from `GetDpiForMonitor(MDT_EFFECTIVE_DPI)`.
    pub dpi_x: u32,
    /// Effective vertical DPI from `GetDpiForMonitor(MDT_EFFECTIVE_DPI)`.
    pub dpi_y: u32,
    /// Windows scaling factor (`dpi_x as f64 / 96.0`, e.g. `1.0` at 100%, `1.5` at 150%).
    pub dpi_scale: f64,
    /// `true` when this monitor is the Windows primary display (`MONITORINFOF_PRIMARY`).
    pub is_main: bool,
    /// Full monitor bounds `[left, top, right, bottom]` in physical virtual-screen pixels.
    pub bounds_px: [i32; 4],
    /// Desktop work-area bounds `[left, top, right, bottom]` excluding taskbars/appbars.
    pub work_area_px: [i32; 4],
}

impl DisplayGeometry {
    /// Returns `true` if global physical coordinate `(x, y)` lies inside `[x, x + w) x [y, y + h)`.
    pub fn contains_point(&self, x: f64, y: f64) -> bool {
        self.x <= x && x < self.x + self.width_pt && self.y <= y && y < self.y + self.height_pt
    }

    /// Returns `true` if integer virtual-screen pixel `(px, py)` lies within `bounds_px`.
    pub fn contains_pixel(&self, px: i32, py: i32) -> bool {
        px >= self.bounds_px[0]
            && px < self.bounds_px[2]
            && py >= self.bounds_px[1]
            && py < self.bounds_px[3]
    }

    /// Human-readable resolution summary matching Freefall's diagnostic messages.
    pub fn summary(&self) -> String {
        let main_tag = if self.is_main { " (main)" } else { "" };
        format!("{:.0}x{:.0}{main_tag}", self.width_pt, self.height_pt)
    }
}

/// Bounding box of the multi-monitor Windows virtual screen in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualScreenBounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl VirtualScreenBounds {
    /// Exclusive right edge (`x + width`).
    pub fn right(&self) -> i32 {
        self.x.saturating_add(self.width)
    }

    /// Exclusive bottom edge (`y + height`).
    pub fn bottom(&self) -> i32 {
        self.y.saturating_add(self.height)
    }

    /// Returns `true` if `(px, py)` falls inside the virtual screen rectangle.
    pub fn contains_pixel(&self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    /// Computes the bounding union of all supplied display geometries.
    pub fn from_displays(displays: &[DisplayGeometry]) -> Option<Self> {
        let mut iter = displays.iter();
        let first = iter.next()?;
        let mut left = first.bounds_px[0];
        let mut top = first.bounds_px[1];
        let mut right = first.bounds_px[2];
        let mut bottom = first.bounds_px[3];
        for d in iter {
            left = left.min(d.bounds_px[0]);
            top = top.min(d.bounds_px[1]);
            right = right.max(d.bounds_px[2]);
            bottom = bottom.max(d.bounds_px[3]);
        }
        Some(Self {
            x: left,
            y: top,
            width: right.saturating_sub(left).max(0),
            height: bottom.saturating_sub(top).max(0),
        })
    }
}

/// Raw Win32 monitor record captured during `EnumDisplayMonitors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMonitorRecord {
    pub device_name: String,
    pub monitor_rect: [i32; 4],
    pub work_rect: [i32; 4],
    pub flags: u32,
    pub dpi_x: Option<u32>,
    pub dpi_y: Option<u32>,
}

/// Outcome of reading a single enumerated monitor handle via `GetMonitorInfoW`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MonitorReadResult {
    Ok(RawMonitorRecord),
    /// `GetMonitorInfoW` failed with this Win32 `GetLastError()` code.
    Unreadable(u32),
}

/// Extracts the stable monitor number from trailing ASCII digits in `device`
/// (e.g. `"\\\\.\\DISPLAY2"` -> `2`), falling back to `fallback` when none exist.
pub fn display_number(device: &str, fallback: u32) -> u32 {
    let trimmed = device.trim_end_matches('\0');
    let digit_start = trimmed
        .char_indices()
        .rev()
        .take_while(|&(_, ch)| ch.is_ascii_digit())
        .last()
        .map(|(idx, _)| idx);

    match digit_start {
        Some(idx) => trimmed[idx..].parse::<u32>().unwrap_or(fallback),
        None => fallback,
    }
}

/// Decodes a NUL-terminated UTF-16 `szDevice` buffer into a `String`.
pub fn decode_device_name(raw: &[u16]) -> String {
    let len = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    String::from_utf16_lossy(&raw[..len])
}

/// Converts a Windows effective DPI value (e.g. `96`, `144`, `192`) into a scale factor.
pub fn dpi_to_scale(dpi: u32) -> f64 {
    if dpi == 0 {
        1.0
    } else {
        f64::from(dpi) / f64::from(STANDARD_DPI)
    }
}

/// Normalizes, validates, and sorts raw enumerated monitor records.
///
/// Fails closed if any enumerated monitor could not be read via `GetMonitorInfoW`, because
/// silently dropping an unreadable monitor would renumber fallback IDs and indices.
/// Sorted with the primary monitor first, then left-to-right (`x`), then top-to-bottom (`y`).
pub fn process_monitor_records(
    records: Vec<MonitorReadResult>,
) -> Result<Vec<DisplayGeometry>, WinError> {
    let mut found = Vec::with_capacity(records.len());
    let mut unreadable = Vec::new();

    for record in records {
        match record {
            MonitorReadResult::Unreadable(err) => unreadable.push(err),
            MonitorReadResult::Ok(raw) => {
                let [left, top, right, bottom] = raw.monitor_rect;
                let width = right.saturating_sub(left).max(0);
                let height = bottom.saturating_sub(top).max(0);
                let dpi_x = raw.dpi_x.filter(|&d| d > 0).unwrap_or(STANDARD_DPI);
                let dpi_y = raw.dpi_y.filter(|&d| d > 0).unwrap_or(dpi_x);
                let fallback_id = (found.len() as u32).saturating_add(1);
                let display_id = display_number(&raw.device_name, fallback_id);

                found.push(DisplayGeometry {
                    display_id,
                    device_name: raw.device_name,
                    x: f64::from(left),
                    y: f64::from(top),
                    width_pt: f64::from(width),
                    height_pt: f64::from(height),
                    scale: 1.0,
                    dpi_x,
                    dpi_y,
                    dpi_scale: dpi_to_scale(dpi_x),
                    is_main: (raw.flags & MONITOR_FLAG_PRIMARY) != 0,
                    bounds_px: raw.monitor_rect,
                    work_area_px: raw.work_rect,
                });
            }
        }
    }

    if !unreadable.is_empty() {
        return Err(WinError::Os(format!(
            "could not read {} of {} monitors (GetMonitorInfoW failed: {}), so display numbers cannot be trusted",
            unreadable.len(),
            found.len() + unreadable.len(),
            unreadable[0]
        )));
    }

    found.sort_by(|a, b| {
        (!a.is_main)
            .cmp(&(!b.is_main))
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });

    Ok(found)
}

/// Finds the display containing global physical pixel coordinate `(x, y)`.
pub fn display_at(x: f64, y: f64, displays: &[DisplayGeometry]) -> Option<&DisplayGeometry> {
    displays.iter().find(|d| d.contains_point(x, y))
}

/// Selects a display from a pre-enumerated sorted slice:
/// - `index == 0`: display containing `cursor`, or `displays[0]` (main) if outside/unavailable.
/// - `index >= 1`: 1-based position in `displays`.
pub fn pick_display_from(
    index: usize,
    displays: &[DisplayGeometry],
    cursor: Option<(f64, f64)>,
) -> Result<DisplayGeometry, WinError> {
    if displays.is_empty() {
        return Err(WinError::Os(
            "no active display: the screen is asleep or locked, wake it and retry".into(),
        ));
    }

    if index > 0 {
        if let Some(display) = displays.get(index - 1) {
            return Ok(display.clone());
        }
        let known = displays
            .iter()
            .enumerate()
            .map(|(idx, d)| format!("{} = {}", idx + 1, d.summary()))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(WinError::Os(format!(
            "display {index} does not exist: this computer has {} ({known})",
            displays.len()
        )));
    }

    if let Some(hit) = cursor.and_then(|(cx, cy)| display_at(cx, cy, displays)) {
        return Ok(hit.clone());
    }

    Ok(displays[0].clone())
}

/// Computes the combined bounding box across all enumerated displays.
pub fn virtual_screen_bounds(displays: &[DisplayGeometry]) -> Option<VirtualScreenBounds> {
    VirtualScreenBounds::from_displays(displays)
}

/// Compares display geometries deterministically by primary flag and origin.
pub fn compare_display_order(a: &DisplayGeometry, b: &DisplayGeometry) -> Ordering {
    (!a.is_main)
        .cmp(&(!b.is_main))
        .then_with(|| a.x.total_cmp(&b.x))
        .then_with(|| a.y.total_cmp(&b.y))
}

#[cfg(windows)]
mod win_impl {
    use std::mem::size_of;
    use std::sync::atomic::{AtomicBool, Ordering};

    use std::sync::Mutex;

    use windows::Win32::Foundation::{GetLastError, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO, MONITORINFOEXW,
    };
    use windows::Win32::UI::HiDpi::{
        GetDpiForMonitor, GetProcessDpiAwareness, SetProcessDpiAwareness,
        SetProcessDpiAwarenessContext,
    };

    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, MDT_EFFECTIVE_DPI,
        PROCESS_PER_MONITOR_DPI_AWARE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };

    use windows::core::BOOL;

    use super::decode_device_name;

    use super::{MonitorReadResult, RawMonitorRecord, VirtualScreenBounds};
    use crate::WinError;

    static DPI_AWARE: AtomicBool = AtomicBool::new(false);
    static DPI_INIT_LOCK: Mutex<()> = Mutex::new(());

    /// Puts the current process in per-monitor DPI-aware mode (idempotent).
    ///
    /// Display rects, cursor positions, and mouse injection then all share physical
    /// virtual-screen pixels instead of being virtualized by Windows at non-100% scaling.
    pub fn ensure_dpi_aware() -> Result<(), WinError> {
        if DPI_AWARE.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = DPI_INIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if DPI_AWARE.load(Ordering::Acquire) {
            return Ok(());
        }

        // Windows 10 1703+ supports Per-Monitor Awareness v2.
        // SAFETY: process-wide DPI awareness API taking a static handle constant.
        if unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) }
            .is_ok()
        {
            DPI_AWARE.store(true, Ordering::Release);
            return Ok(());
        }

        // Earlier builds support v1, or the host/manifest may already have locked a DPI mode.
        // SAFETY: querying or setting the current process's DPI awareness mode.
        unsafe {
            if SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE).is_err() {
                let current = GetProcessDpiAwareness(None).map_err(|e| {
                    WinError::Os(format!(
                        "Per-monitor DPI awareness unavailable (GetProcessDpiAwareness failed: {e})"
                    ))
                })?;
                if current != PROCESS_PER_MONITOR_DPI_AWARE {
                    return Err(WinError::Os(format!(
                        "Per-monitor DPI awareness unavailable (current mode: {}). Run in a fresh process.",
                        current.0
                    )));
                }
            }
        }

        DPI_AWARE.store(true, Ordering::Release);
        Ok(())
    }

    unsafe extern "system" fn collect_monitor(
        hmonitor: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        lparam: LPARAM,
    ) -> BOOL {
        // SAFETY: `lparam` points to the caller's `Vec<MonitorReadResult>` alive for the duration
        // of `EnumDisplayMonitors`.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<MonitorReadResult>) };

        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;

        // SAFETY: `MONITORINFOEXW` starts with `MONITORINFO` (`#[repr(C)]`) and `cbSize` is set
        // to `size_of::<MONITORINFOEXW>()`, which `GetMonitorInfoW` expects for extended info.
        let ok = unsafe { GetMonitorInfoW(hmonitor, (&raw mut info).cast::<MONITORINFO>()) };
        if !ok.as_bool() {
            // SAFETY: thread-local Win32 last-error read immediately after failed API call.
            let err = unsafe { GetLastError().0 };
            out.push(MonitorReadResult::Unreadable(err));
            return BOOL(1);
        }

        let mut dpi_x = 0u32;
        let mut dpi_y = 0u32;
        // SAFETY: `hmonitor` is valid for this callback; output pointers are stack locals.
        let (dpi_x, dpi_y) =
            if unsafe { GetDpiForMonitor(hmonitor, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }
                .is_ok()
            {
                (Some(dpi_x), Some(dpi_y))
            } else {
                (None, None)
            };

        let rc_mon = info.monitorInfo.rcMonitor;
        let rc_work = info.monitorInfo.rcWork;
        out.push(MonitorReadResult::Ok(RawMonitorRecord {
            device_name: decode_device_name(&info.szDevice),
            monitor_rect: [rc_mon.left, rc_mon.top, rc_mon.right, rc_mon.bottom],
            work_rect: [rc_work.left, rc_work.top, rc_work.right, rc_work.bottom],
            flags: info.monitorInfo.dwFlags,
            dpi_x,
            dpi_y,
        }));

        BOOL(1)
    }

    /// Enumerates all active monitors in physical virtual-screen coordinates with DPI scales.
    pub fn enumerate_raw_monitors() -> Result<Vec<MonitorReadResult>, WinError> {
        ensure_dpi_aware()?;
        let mut records: Vec<MonitorReadResult> = Vec::new();
        // SAFETY: `collect_monitor` only pushes into `records` while `EnumDisplayMonitors` runs
        // synchronously on the current thread.
        let ok = unsafe {
            EnumDisplayMonitors(
                None,
                None,
                Some(collect_monitor),
                LPARAM((&raw mut records) as isize),
            )
        };
        if !ok.as_bool() {
            // SAFETY: reading Win32 last error immediately after `EnumDisplayMonitors` returned FALSE.
            let err = unsafe { GetLastError().0 };
            return Err(WinError::Os(format!(
                "could not list the displays: EnumDisplayMonitors failed ({err})"
            )));
        }
        Ok(records)
    }

    /// Reads the current mouse cursor position in physical virtual-screen pixels.
    pub fn cursor_position() -> Result<(f64, f64), WinError> {
        ensure_dpi_aware()?;
        let mut point = POINT::default();
        // SAFETY: `point` is a stack-allocated `POINT` out parameter.
        if let Err(err) = unsafe { GetCursorPos(&mut point) } {
            // SAFETY: reading Win32 last error for parity with `displays_win.py`.
            let code = unsafe { GetLastError().0 };
            return Err(WinError::Os(format!(
                "could not read the cursor position: GetCursorPos failed ({code}: {err})"
            )));
        }
        Ok((f64::from(point.x), f64::from(point.y)))
    }

    /// Queries the Windows virtual-screen bounding box via `GetSystemMetrics`.
    pub fn virtual_screen_metrics() -> Result<VirtualScreenBounds, WinError> {
        ensure_dpi_aware()?;
        // SAFETY: pure Win32 read-only system metric queries.
        unsafe {
            Ok(VirtualScreenBounds {
                x: GetSystemMetrics(SM_XVIRTUALSCREEN),
                y: GetSystemMetrics(SM_YVIRTUALSCREEN),
                width: GetSystemMetrics(SM_CXVIRTUALSCREEN),
                height: GetSystemMetrics(SM_CYVIRTUALSCREEN),
            })
        }
    }
}

#[cfg(not(windows))]
mod win_impl {
    use super::{MonitorReadResult, VirtualScreenBounds};
    use crate::WinError;

    pub fn ensure_dpi_aware() -> Result<(), WinError> {
        Err(WinError::Os(
            "display enumeration via Win32 is only available on Windows".into(),
        ))
    }

    pub fn enumerate_raw_monitors() -> Result<Vec<MonitorReadResult>, WinError> {
        Err(WinError::Os(
            "display enumeration via Win32 is only available on Windows".into(),
        ))
    }

    pub fn cursor_position() -> Result<(f64, f64), WinError> {
        Err(WinError::Os(
            "cursor_position via Win32 is only available on Windows".into(),
        ))
    }

    pub fn virtual_screen_metrics() -> Result<VirtualScreenBounds, WinError> {
        Err(WinError::Os(
            "virtual_screen_metrics via Win32 is only available on Windows".into(),
        ))
    }
}

/// Ensures the current process is per-monitor DPI aware (idempotent).
pub fn ensure_dpi_aware() -> Result<(), WinError> {
    win_impl::ensure_dpi_aware()
}

/// Lists all active displays in physical virtual-screen coordinates with DPI scaling metadata,
/// sorted with the primary monitor first, then left-to-right, then top-to-bottom.
pub fn list_displays() -> Result<Vec<DisplayGeometry>, WinError> {
    let records = win_impl::enumerate_raw_monitors()?;
    process_monitor_records(records)
}

/// Returns the cursor position `(x, y)` in physical virtual-screen pixels.
pub fn cursor_position() -> Result<(f64, f64), WinError> {
    win_impl::cursor_position()
}

/// Picks a display by 1-based index, or `0` for the display currently under the cursor.
pub fn pick_display(index: usize) -> Result<DisplayGeometry, WinError> {
    let displays = list_displays()?;
    if index == 0 {
        let cursor = cursor_position()?;
        pick_display_from(0, &displays, Some(cursor))
    } else {
        pick_display_from(index, &displays, None)
    }
}

/// Queries the Windows virtual screen bounds directly via `GetSystemMetrics`.
pub fn virtual_screen_metrics() -> Result<VirtualScreenBounds, WinError> {
    win_impl::virtual_screen_metrics()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_monitor(
        device: &str,
        rect: [i32; 4],
        primary: bool,
        dpi: Option<u32>,
    ) -> MonitorReadResult {
        MonitorReadResult::Ok(RawMonitorRecord {
            device_name: device.to_string(),
            monitor_rect: rect,
            work_rect: [rect[0], rect[1], rect[2], rect[3] - 48],
            flags: if primary { MONITOR_FLAG_PRIMARY } else { 0 },
            dpi_x: dpi,
            dpi_y: dpi,
        })
    }

    #[test]
    fn display_number_extracts_trailing_digits_or_uses_fallback() {
        assert_eq!(display_number(r"\\.\DISPLAY1", 9), 1);
        assert_eq!(display_number(r"\\.\DISPLAY2", 9), 2);
        assert_eq!(display_number(r"\\.\DISPLAY12", 1), 12);
        assert_eq!(display_number("\\\\.\\DISPLAY3\0\0", 1), 3);
        assert_eq!(display_number(r"\\.\DISPLAY", 4), 4);
        assert_eq!(display_number("", 7), 7);
        assert_eq!(display_number("MonitorA", 3), 3);
    }

    #[test]
    fn decode_device_name_stops_at_first_nul() {
        let mut buf = [0u16; 32];
        let encoded: Vec<u16> = r"\\.\DISPLAY2".encode_utf16().collect();
        buf[..encoded.len()].copy_from_slice(&encoded);
        // Leave `buf[encoded.len()]` as the first NUL (`0u16`) and place trailing garbage after it.
        buf[encoded.len() + 1] = b'X' as u16;
        assert_eq!(decode_device_name(&buf), r"\\.\DISPLAY2");
    }

    #[test]
    fn dpi_to_scale_maps_standard_windows_scales() {
        assert_eq!(dpi_to_scale(0), 1.0);
        assert_eq!(dpi_to_scale(96), 1.0);
        assert_eq!(dpi_to_scale(120), 1.25);
        assert_eq!(dpi_to_scale(144), 1.5);
        assert_eq!(dpi_to_scale(192), 2.0);
    }

    #[test]
    fn process_monitor_records_sorts_main_first_then_x_then_y_with_negative_origins() {
        let records = vec![
            raw_monitor(r"\\.\DISPLAY3", [-1920, -200, 0, 880], false, Some(120)),
            raw_monitor(r"\\.\DISPLAY2", [2560, 0, 4480, 1080], false, Some(144)),
            raw_monitor(r"\\.\DISPLAY1", [0, 0, 2560, 1440], true, Some(192)),
            raw_monitor(r"\\.\DISPLAY4", [-1920, 880, 0, 1960], false, None),
        ];

        let displays = process_monitor_records(records).expect("should succeed");
        assert_eq!(displays.len(), 4);

        // Primary always first even when another monitor has negative x.
        assert!(displays[0].is_main);
        assert_eq!(displays[0].display_id, 1);
        assert_eq!(displays[0].x, 0.0);
        assert_eq!(displays[0].width_pt, 2560.0);
        assert_eq!(displays[0].height_pt, 1440.0);
        assert_eq!(displays[0].scale, 1.0);
        assert_eq!(displays[0].dpi_x, 192);
        assert_eq!(displays[0].dpi_scale, 2.0);

        // Left-side monitors sorted by x = -1920, then y = -200 before y = 880.
        assert_eq!(displays[1].display_id, 3);
        assert_eq!(displays[1].x, -1920.0);
        assert_eq!(displays[1].y, -200.0);
        assert_eq!(displays[1].dpi_scale, 1.25);

        assert_eq!(displays[2].display_id, 4);
        assert_eq!(displays[2].x, -1920.0);
        assert_eq!(displays[2].y, 880.0);
        assert_eq!(displays[2].dpi_x, STANDARD_DPI);
        assert_eq!(displays[2].dpi_scale, 1.0);

        // Right-side monitor last.
        assert_eq!(displays[3].display_id, 2);
        assert_eq!(displays[3].x, 2560.0);
        assert_eq!(displays[3].dpi_scale, 1.5);
    }

    #[test]
    fn process_monitor_records_fails_closed_when_any_monitor_is_unreadable() {
        let records = vec![
            raw_monitor(r"\\.\DISPLAY1", [0, 0, 1920, 1080], true, Some(96)),
            MonitorReadResult::Unreadable(5),
            raw_monitor(r"\\.\DISPLAY3", [1920, 0, 3840, 1080], false, Some(96)),
        ];

        let err = process_monitor_records(records).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("could not read 1 of 3 monitors"));
        assert!(msg.contains("GetMonitorInfoW failed: 5"));
        assert!(msg.contains("display numbers cannot be trusted"));
    }

    #[test]
    fn process_monitor_records_uses_enumeration_fallback_when_device_has_no_digits() {
        let records = vec![
            raw_monitor("PRIMARY_DEV", [0, 0, 1920, 1080], true, Some(96)),
            raw_monitor("SECONDARY_DEV", [1920, 0, 3840, 1080], false, Some(96)),
        ];

        let displays = process_monitor_records(records).expect("should succeed");
        assert_eq!(displays[0].display_id, 1);
        assert_eq!(displays[1].display_id, 2);
    }

    #[test]
    fn display_at_and_pick_display_from_handle_half_open_bounds_and_errors() {
        let displays = process_monitor_records(vec![
            raw_monitor(r"\\.\DISPLAY2", [-1920, 0, 0, 1080], false, Some(96)),
            raw_monitor(r"\\.\DISPLAY1", [0, 0, 2560, 1440], true, Some(144)),
        ])
        .unwrap();

        // Main display is index 0 in sorted list.
        assert_eq!(display_at(0.0, 0.0, &displays).unwrap().display_id, 1);
        // Right/bottom edges are exclusive.
        assert!(display_at(2560.0, 100.0, &displays).is_none());
        // Left-side negative coordinates match secondary display.
        assert_eq!(display_at(-1.0, 500.0, &displays).unwrap().display_id, 2);

        // Index 0 picks display under cursor, falling back to main when cursor outside.
        assert_eq!(
            pick_display_from(0, &displays, Some((-500.0, 200.0)))
                .unwrap()
                .display_id,
            2
        );
        assert_eq!(
            pick_display_from(0, &displays, Some((9999.0, 9999.0)))
                .unwrap()
                .display_id,
            1
        );

        // 1-based explicit pick.
        assert_eq!(pick_display_from(1, &displays, None).unwrap().display_id, 1);
        assert_eq!(pick_display_from(2, &displays, None).unwrap().display_id, 2);

        // Out-of-range error lists known displays.
        let err = pick_display_from(3, &displays, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("display 3 does not exist: this computer has 2"));
        assert!(err.contains("1 = 2560x1440 (main)"));
        assert!(err.contains("2 = 1920x1080"));

        // Empty display list error.
        let empty_err = pick_display_from(0, &[], None).unwrap_err().to_string();
        assert!(empty_err.contains("no active display"));
    }

    #[test]
    fn virtual_screen_bounds_unions_disjoint_and_negative_monitors() {
        let displays = process_monitor_records(vec![
            raw_monitor(r"\\.\DISPLAY2", [-1920, -120, 0, 960], false, Some(96)),
            raw_monitor(r"\\.\DISPLAY1", [0, 0, 2560, 1440], true, Some(144)),
        ])
        .unwrap();

        let vs = virtual_screen_bounds(&displays).expect("non-empty");
        assert_eq!(
            vs,
            VirtualScreenBounds {
                x: -1920,
                y: -120,
                width: 4480,
                height: 1560,
            }
        );
        assert_eq!(vs.right(), 2560);
        assert_eq!(vs.bottom(), 1440);
        assert!(vs.contains_pixel(-1920, -120));
        assert!(!vs.contains_pixel(2560, 1440));
        assert!(virtual_screen_bounds(&[]).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn live_windows_display_and_cursor_enumeration_succeeds() {
        ensure_dpi_aware().expect("per-monitor DPI awareness should succeed");
        let displays = list_displays().expect("at least one display should be enumerated");
        assert!(!displays.is_empty());
        assert!(displays[0].is_main);
        assert!(displays[0].width_pt > 0.0);
        assert!(displays[0].height_pt > 0.0);
        assert_eq!(displays[0].scale, 1.0);
        assert!(displays[0].dpi_x >= 96);
        assert!(displays[0].dpi_scale >= 1.0);

        let vs_from_displays = virtual_screen_bounds(&displays).unwrap();
        let vs_metrics = virtual_screen_metrics().expect("GetSystemMetrics should succeed");
        assert_eq!(vs_from_displays, vs_metrics);

        // Cursor read should succeed in interactive desktop sessions; if headless/locked it returns WinError::Os.
        if let Ok((cx, cy)) = cursor_position() {
            assert!(cx.is_finite() && cy.is_finite());
        }
    }
}
