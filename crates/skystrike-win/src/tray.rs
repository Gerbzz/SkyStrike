//! Native Win32 system tray host (`Shell_NotifyIconW`) running on a dedicated
//! `"skystrike-tray"` OS thread with `TaskbarCreated` recovery, per-DPI vector
//! `HICON` sizing, UTF-16 surrogate-safe tooltips, monotonic non-toggle popup
//! menu command IDs, [`OwnWindows`] exclusion, and [`TrayIndicator::NeedsAttention`]
//! visual badges.
//!
//! Architecture invariants:
//! - Uses a hidden **top-level** `WS_POPUP` + `WS_EX_TOOLWINDOW` window (never
//!   `HWND_MESSAGE`), because Explorer broadcasts `TaskbarCreated` only to
//!   top-level windows.
//! - Registers its HWND in [`OwnWindows`] for its full lifetime so focus and
//!   capture subsystems never misclassify SkyStrike's tray window.
//! - Re-renders and swaps its `HICON` on `WM_DPICHANGED`, `WM_SETTINGCHANGE`,
//!   `WM_DISPLAYCHANGE`, and indicator transitions, always destroying the
//!   previous `HICON` via `DestroyIcon` (zero GDI leaks).
//! - Publishes live [`TrayAvailability`] transitions to both synchronous
//!   (`skystrike_core::tray::TrayAvailabilityWatcher`) and async
//!   (`tokio::sync::watch::Receiver<TrayAvailability>`) subscribers so
//!   [`ShowPlace::Bar`] auto-falls back to the HUD whenever the tray dies.

use std::sync::Arc;

use skystrike_core::tray::{
    MonotonicMenuIds, NoopTrayHost, OwnWindows, TrayAction, TrayActionBus, TrayActionReceiver,
    TrayAvailability, TrayAvailabilityChannel, TrayAvailabilityWatcher, TrayError, TrayHost,
    TrayIndicator, TrayMenuSnapshot, TraySnapshot,
};

/// Exact OS thread name hosting the Win32 tray message loop.
pub const TRAY_THREAD_NAME: &str = "skystrike-tray";
/// Minimum icon pixel dimension accepted by [`render_tray_icon_bgra`].
pub const MIN_TRAY_ICON_SIZE: usize = 16;
/// Maximum icon pixel dimension accepted by [`render_tray_icon_bgra`].
pub const MAX_TRAY_ICON_SIZE: usize = 256;

/// Pure-Rust state transition helper invoked when Explorer broadcasts
/// `TaskbarCreated` (or on initial icon registration).
///
/// Updates `availability` to [`TrayAvailability::Available`] iff `add_icon()`
/// succeeds, otherwise [`TrayAvailability::Unavailable`] (triggering HUD fallback).
pub fn handle_taskbar_created(
    availability: &TrayAvailabilityChannel,
    tokio_status: Option<&tokio::sync::watch::Sender<TrayAvailability>>,
    add_icon: impl FnOnce() -> bool,
) -> TrayAvailability {
    let next = if add_icon() {
        TrayAvailability::Available
    } else {
        TrayAvailability::Unavailable
    };
    availability.send_replace(next);
    if let Some(tx) = tokio_status {
        tx.send_replace(next);
    }
    next
}

/// Pure-Rust shell verification transition invoked on update pings, DPI shifts,
/// and display/setting changes: tries `NIM_MODIFY` first and falls back to
/// `NIM_ADD` re-registration if Explorer restarted or dropped the icon.
pub fn handle_shell_verify(
    availability: &TrayAvailabilityChannel,
    tokio_status: Option<&tokio::sync::watch::Sender<TrayAvailability>>,
    modify_icon: impl FnOnce() -> bool,
    add_icon: impl FnOnce() -> bool,
) -> TrayAvailability {
    if modify_icon() {
        availability.send_replace(TrayAvailability::Available);
        if let Some(tx) = tokio_status {
            tx.send_replace(TrayAvailability::Available);
        }
        TrayAvailability::Available
    } else {
        handle_taskbar_created(availability, tokio_status, add_icon)
    }
}

/// Clamps a queried Win32 `GetSystemMetricsForDpi(SM_CXSMICON, dpi)` value into
/// a safe square pixel size (`16..=256`), falling back to `16` when the metric
/// is non-positive.
pub fn resolve_icon_pixel_size(metric_px: i32) -> usize {
    if metric_px <= 0 {
        MIN_TRAY_ICON_SIZE
    } else {
        (metric_px as usize).clamp(MIN_TRAY_ICON_SIZE, MAX_TRAY_ICON_SIZE)
    }
}

/// Renders SkyStrike's 4×4 supersampled premultiplied BGRA tray emblem together
/// with a WORD-aligned 1-bpp monochrome Win32 AND mask at `size × size` pixels.
///
/// Reflects [`TrayIndicator`] via a high-contrast corner status badge:
/// - [`TrayIndicator::Active`]: clean obsidian-and-cyan SkyStrike crest.
/// - [`TrayIndicator::NeedsAttention`]: amber/orange privacy-attention badge.
/// - [`TrayIndicator::Recording`]: crimson active-recording badge.
/// - [`TrayIndicator::ProtectedPaused`]: amber-ringed dark shield pause badge.
pub fn render_tray_icon_bgra(size: usize, indicator: TrayIndicator) -> (Vec<[u8; 4]>, Vec<u8>) {
    let size = size.clamp(MIN_TRAY_ICON_SIZE, MAX_TRAY_ICON_SIZE);
    let mut pixels = vec![[0u8; 4]; size * size];
    let mask_stride = size.div_ceil(16) * 2;
    let mut mask = vec![0xFFu8; mask_stride * size];

    for (idx, pixel) in pixels.iter_mut().enumerate() {
        let px = idx % size;
        let py = idx / size;
        let mut accum = [0u16; 4];

        for sy in 0..4usize {
            for sx in 0..4usize {
                // Normalized [0.0, 32.0] emblem design space.
                let nx = ((4 * px + sx) as f32 + 0.5) * 8.0 / size as f32;
                let ny = ((4 * py + sy) as f32 + 0.5) * 8.0 / size as f32;

                let sample_bgra = sample_emblem_bgra(nx, ny, indicator);
                if sample_bgra[3] == 0 {
                    continue;
                }
                for (c, v) in accum.iter_mut().zip(sample_bgra) {
                    *c += u16::from(v);
                }
            }
        }

        // Premultiplied BGRA average over 16 subsamples.
        *pixel = accum.map(|v| ((v + 8) / 16) as u8);
        if pixel[3] > 0 {
            mask[py * mask_stride + px / 8] &= !(0x80 >> (px % 8));
        }
    }

    (pixels, mask)
}

/// Evaluates one supersample point in `[0.0, 32.0]^2` returning premultiplied `[B, G, R, A]`.
fn sample_emblem_bgra(x: f32, y: f32, indicator: TrayIndicator) -> [u8; 4] {
    // Corner status badge centered at (24.5, 24.5) in design space.
    let bdx = x - 24.5;
    let bdy = y - 24.5;
    let badge_dist2 = bdx * bdx + bdy * bdy;
    match indicator {
        TrayIndicator::Active => {}
        TrayIndicator::NeedsAttention => {
            if badge_dist2 <= 4.4 * 4.4 {
                return [18, 165, 255, 255]; // Vibrant amber/orange (BGRA)
            }
            if badge_dist2 <= 5.6 * 5.6 {
                return [20, 20, 24, 255]; // Crisp obsidian ring
            }
        }
        TrayIndicator::Recording => {
            if badge_dist2 <= 4.4 * 4.4 {
                return [48, 48, 238, 255]; // Vivid crimson recording dot (BGRA)
            }
            if badge_dist2 <= 5.6 * 5.6 {
                return [18, 18, 18, 255];
            }
        }
        TrayIndicator::ProtectedPaused => {
            if badge_dist2 <= 2.6 * 2.6 {
                return [18, 18, 18, 255]; // Matte neutral dark privacy core
            }
            if badge_dist2 <= 4.8 * 4.8 {
                return [22, 115, 249, 255]; // PWDS Strike Orange privacy ring (#F97316 BGRA)
            }
            if badge_dist2 <= 5.8 * 5.8 {
                return [18, 18, 18, 255];
            }
        }
    }

    // Main circular Spotify Matte Neutral Dark (#181818) disc with PWDS Strike Orange (#F97316) rim.
    let cx = x - 16.0;
    let cy = y - 16.0;
    let r2 = cx * cx + cy * cy;
    if r2 > 14.5 * 14.5 {
        return [0, 0, 0, 0];
    }

    // Outer PWDS Strike Orange rim (#F97316 -> BGRA [22, 115, 249, 255])
    if r2 >= 12.2 * 12.2 {
        return [22, 115, 249, 255];
    }

    // Stylized diagonal SkyStrike lightning / wing glyph inside the disc.
    let upper_bolt =
        (6.5..=17.5).contains(&y) && x >= 17.5 - (y - 6.5) * 0.58 && x <= 21.8 - (y - 6.5) * 0.42;
    let lower_bolt = (14.5..=25.5).contains(&y)
        && x >= 15.8 - (y - 14.5) * 0.46
        && x <= 20.6 - (y - 14.5) * 0.58;
    let bridge = (14.2..=17.4).contains(&y) && (11.5..=20.8).contains(&x);
    if upper_bolt || lower_bolt || bridge {
        return [255, 255, 255, 255]; // Pure crisp white strike glyph (#FFFFFF BGRA)
    }

    // Spotify Matte Neutral Dark inner fill (#181818 -> BGRA [24, 24, 24, 255])
    [24, 24, 24, 255]
}

/// Starts the native Win32 system tray host on `"skystrike-tray"`, or falls back
/// to [`NoopTrayHost`] on non-Windows platforms or headless failures.
pub fn platform_tray(own_windows: Option<Arc<OwnWindows>>) -> Arc<dyn TrayHost> {
    #[cfg(windows)]
    {
        match Win32TrayHost::start(own_windows) {
            Ok(host) => Arc::new(host),
            Err(err) => {
                tracing::warn!(error = %err, "win32_tray_start_failed_fallback_noop");
                Arc::new(NoopTrayHost::new())
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = own_windows;
        Arc::new(NoopTrayHost::new())
    }
}

/// Native Win32 `Shell_NotifyIconW` tray host backed by a dedicated `"skystrike-tray"` thread.
pub struct Win32TrayHost {
    #[cfg(windows)]
    hwnd: isize,
    #[cfg(windows)]
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    availability: TrayAvailabilityChannel,
    tokio_availability: tokio::sync::watch::Receiver<TrayAvailability>,
    actions: Arc<TrayActionBus>,
    tokio_actions: tokio::sync::broadcast::Sender<TrayAction>,
    #[cfg(windows)]
    state: Arc<std::sync::Mutex<TraySnapshot>>,
    menu_ids: Arc<MonotonicMenuIds>,
    closed: std::sync::atomic::AtomicBool,
}

impl Win32TrayHost {
    /// Launches the `"skystrike-tray"` Win32 message thread, registers the hidden
    /// top-level `TaskbarCreated` receiver window, and publishes initial availability.
    pub fn start(own_windows: Option<Arc<OwnWindows>>) -> Result<Self, TrayError> {
        #[cfg(windows)]
        {
            os::start(own_windows)
        }
        #[cfg(not(windows))]
        {
            let _ = own_windows;
            Err(TrayError::Unavailable(
                "Win32 system tray requires Windows".into(),
            ))
        }
    }

    /// Async `tokio::sync::watch` view of [`TrayAvailability`] for UI/runtime tasks.
    pub fn watch_availability(&self) -> tokio::sync::watch::Receiver<TrayAvailability> {
        self.tokio_availability.clone()
    }

    /// Async `tokio::sync::broadcast` stream of [`TrayAction`] events for UI/runtime tasks.
    pub fn subscribe_tokio_actions(&self) -> tokio::sync::broadcast::Receiver<TrayAction> {
        self.tokio_actions.subscribe()
    }

    /// Builds a fresh monotonic menu snapshot using this host's allocator (useful for diagnostics).
    pub fn preview_menu(&self, snapshot: &TraySnapshot) -> TrayMenuSnapshot {
        self.menu_ids.build_menu(snapshot)
    }
}

impl TrayHost for Win32TrayHost {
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
        use std::sync::atomic::Ordering;
        if self.closed.load(Ordering::Acquire) {
            return Err(TrayError::Closed);
        }
        #[cfg(windows)]
        {
            *self.state.lock().unwrap_or_else(|e| e.into_inner()) = snapshot;
            os::post_update_ping(self.hwnd)?;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = snapshot;
            Err(TrayError::Unavailable(
                "Win32 system tray requires Windows".into(),
            ))
        }
    }

    fn shutdown(&self) -> Result<(), TrayError> {
        use std::sync::atomic::Ordering;
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        #[cfg(windows)]
        {
            os::close_host(self.hwnd, &self.thread);
        }
        self.availability
            .send_replace(TrayAvailability::Unavailable);
        self.availability.close();
        Ok(())
    }
}

impl Drop for Win32TrayHost {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

#[cfg(windows)]
mod os {
    use std::cell::{Cell, OnceCell, RefCell};
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;

    use skystrike_core::tray::{
        MonotonicMenuIds, OwnWindows, TrayAction, TrayActionBus, TrayAvailability,
        TrayAvailabilityChannel, TrayError, TrayIndicator, TrayMenuEntry, TraySnapshot,
        write_utf16_tooltip_into,
    };
    use tokio::sync::{broadcast, watch};
    use windows::Win32::Foundation::{
        ERROR_CLASS_ALREADY_EXISTS, GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject, HGDIOBJ};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
    use windows::Win32::UI::Shell::{
        NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NIN_SELECT,
        NOTIFYICONDATAW, Shell_NotifyIconW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, EndMenu, GetCursorPos,
        GetMessageW, HICON, ICONINFO, MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING, MSG,
        PostMessageW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW, SM_CXSMICON,
        SetForegroundWindow, TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu,
        TranslateMessage, WM_APP, WM_CLOSE, WM_CONTEXTMENU, WM_DISPLAYCHANGE, WM_DPICHANGED,
        WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WM_SETTINGCHANGE, WNDCLASSW, WS_EX_TOOLWINDOW,
        WS_POPUP,
    };
    use windows::core::{PCWSTR, w};

    use super::{
        TRAY_THREAD_NAME, Win32TrayHost, handle_shell_verify, handle_taskbar_created,
        render_tray_icon_bgra, resolve_icon_pixel_size,
    };

    const WM_TRAY_CALLBACK: u32 = WM_APP + 2;
    const WM_TRAY_UPDATE: u32 = WM_APP + 3;

    pub(super) fn start(own_windows: Option<Arc<OwnWindows>>) -> Result<Win32TrayHost, TrayError> {
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<isize, String>>(1);
        let (availability, _) = TrayAvailabilityChannel::new(TrayAvailability::Unavailable);
        let (tokio_avail_tx, tokio_avail_rx) = watch::channel(TrayAvailability::Unavailable);
        let actions = TrayActionBus::new();
        let (tokio_actions_tx, _) = broadcast::channel(64);
        let state = Arc::new(Mutex::new(TraySnapshot::default()));
        let menu_ids = Arc::new(MonotonicMenuIds::new());

        let worker_avail = availability.clone();
        let worker_actions = Arc::clone(&actions);
        let worker_tokio_actions = tokio_actions_tx.clone();
        let worker_state = Arc::clone(&state);
        let worker_menu_ids = Arc::clone(&menu_ids);

        let thread = thread::Builder::new()
            .name(TRAY_THREAD_NAME.into())
            .spawn(move || {
                run_tray_loop(
                    ready_tx,
                    worker_avail,
                    tokio_avail_tx,
                    worker_actions,
                    worker_tokio_actions,
                    worker_state,
                    worker_menu_ids,
                    own_windows,
                );
            })
            .map_err(|e| TrayError::Io(format!("spawn {TRAY_THREAD_NAME}: {e}")))?;

        match ready_rx.recv() {
            Ok(Ok(hwnd)) => Ok(Win32TrayHost {
                hwnd,
                thread: Mutex::new(Some(thread)),
                availability,
                tokio_availability: tokio_avail_rx,
                actions,
                tokio_actions: tokio_actions_tx,
                state,
                menu_ids,
                closed: AtomicBool::new(false),
            }),
            Ok(Err(msg)) => {
                let _ = thread.join();
                Err(TrayError::Unavailable(msg))
            }
            Err(_) => {
                let _ = thread.join();
                Err(TrayError::Unavailable(
                    "Win32 tray thread exited before initialization completed".into(),
                ))
            }
        }
    }

    pub(super) fn post_update_ping(hwnd: isize) -> Result<(), TrayError> {
        if hwnd == 0 {
            return Err(TrayError::Closed);
        }
        // SAFETY: `hwnd` is the live hidden tray window owned by the tray thread.
        unsafe {
            PostMessageW(
                Some(HWND(hwnd as *mut c_void)),
                WM_TRAY_UPDATE,
                WPARAM(0),
                LPARAM(0),
            )
        }
        .map_err(|e| TrayError::Io(format!("PostMessageW(WM_TRAY_UPDATE): {e}")))
    }

    pub(super) fn close_host(hwnd: isize, thread_slot: &Mutex<Option<thread::JoinHandle<()>>>) {
        if let Some(handle) = thread_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if hwnd != 0 {
                // SAFETY: Posts `WM_CLOSE` to break out of `GetMessageW` (and calls `EndMenu`).
                let _ = unsafe {
                    PostMessageW(
                        Some(HWND(hwnd as *mut c_void)),
                        WM_CLOSE,
                        WPARAM(0),
                        LPARAM(0),
                    )
                };
            }
            let _ = handle.join();
        }
    }

    struct TrayWindowState {
        taskbar_created_msg: u32,
        data: NOTIFYICONDATAW,
        icon: Cell<HICON>,
        icon_size: Cell<usize>,
        icon_indicator: Cell<TrayIndicator>,
        availability: TrayAvailabilityChannel,
        tokio_availability: watch::Sender<TrayAvailability>,
        actions: Arc<TrayActionBus>,
        tokio_actions: broadcast::Sender<TrayAction>,
        snapshot: Arc<Mutex<TraySnapshot>>,
        menu_ids: Arc<MonotonicMenuIds>,
        last_tooltip: RefCell<String>,
    }

    thread_local! {
        static TRAY_STATE: OnceCell<TrayWindowState> = const { OnceCell::new() };
    }

    impl TrayWindowState {
        fn publish(&self, command: windows::Win32::UI::Shell::NOTIFY_ICON_MESSAGE) -> bool {
            let snap = self
                .snapshot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let indicator = snap.effective_indicator();
            let tooltip = snap.effective_tooltip();
            *self.last_tooltip.borrow_mut() = tooltip.clone();

            let mut data = self.data;
            write_utf16_tooltip_into(&mut data.szTip, &tooltip);

            // SAFETY: Called exclusively on the `"skystrike-tray"` thread owning `data.hWnd`.
            unsafe {
                let dpi = GetDpiForWindow(data.hWnd);
                let metric = if dpi > 0 {
                    GetSystemMetricsForDpi(SM_CXSMICON, dpi)
                } else {
                    16
                };
                let target_size = resolve_icon_pixel_size(metric);
                let needs_new_icon = self.icon.get().is_invalid()
                    || self.icon_size.get() != target_size
                    || self.icon_indicator.get() != indicator;
                if needs_new_icon && let Some(new_icon) = create_hicon(target_size, indicator) {
                    let old = self.icon.replace(new_icon);
                    if !old.is_invalid() {
                        let _ = DestroyIcon(old);
                    }
                    self.icon_size.set(target_size);
                    self.icon_indicator.set(indicator);
                }
                data.hIcon = self.icon.get();
                !data.hIcon.is_invalid() && Shell_NotifyIconW(command, &data).as_bool()
            }
        }

        fn register(&self) {
            handle_taskbar_created(&self.availability, Some(&self.tokio_availability), || {
                self.publish(NIM_ADD)
            });
        }

        fn verify(&self) {
            handle_shell_verify(
                &self.availability,
                Some(&self.tokio_availability),
                || self.publish(NIM_MODIFY),
                || self.publish(NIM_ADD),
            );
        }

        fn emit_action(&self, action: TrayAction) {
            self.actions.publish(action.clone());
            let _ = self.tokio_actions.send(action);
        }

        fn handle_callback(&self, event: u32) {
            let action = match event {
                WM_LBUTTONUP | NIN_SELECT => TrayAction::ToggleHud,
                WM_RBUTTONUP | WM_CONTEXTMENU => {
                    // Snapshot & release lock before entering the modal `TrackPopupMenu` loop.
                    let snap = self
                        .snapshot
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let menu = self.menu_ids.build_menu(&snap);
                    let chosen_id = show_popup_menu(self.data.hWnd, &menu.entries);
                    let Some(action) = menu.resolve_command_id(chosen_id) else {
                        return;
                    };
                    action
                }
                _ => return,
            };
            self.emit_action(action);
        }
    }

    /// Creates a native Win32 `HICON` from premultiplied BGRA + monochrome AND mask.
    pub(crate) fn create_hicon(size: usize, indicator: TrayIndicator) -> Option<HICON> {
        let (pixels, mask) = render_tray_icon_bgra(size, indicator);
        let dim = i32::try_from(size).ok()?;
        // SAFETY: `pixels` holds `size * size * 4` bytes (32-bpp BGRA) and `mask` holds
        // WORD-aligned 1-bpp monochrome rows (`size.div_ceil(16) * 2 * size` bytes).
        unsafe {
            let color = CreateBitmap(dim, dim, 1, 32, Some(pixels.as_ptr().cast()));
            if color.is_invalid() {
                return None;
            }
            let mono = CreateBitmap(dim, dim, 1, 1, Some(mask.as_ptr().cast()));
            if mono.is_invalid() {
                let _ = DeleteObject(HGDIOBJ(color.0));
                return None;
            }
            let info = ICONINFO {
                fIcon: true.into(),
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: mono,
                hbmColor: color,
            };
            let icon = CreateIconIndirect(&info).ok();
            let _ = DeleteObject(HGDIOBJ(color.0));
            let _ = DeleteObject(HGDIOBJ(mono.0));
            icon.filter(|h| !h.is_invalid())
        }
    }

    fn show_popup_menu(hwnd: HWND, entries: &[TrayMenuEntry]) -> u32 {
        // SAFETY: Runs on the `"skystrike-tray"` thread owning `hwnd`.
        unsafe {
            let mut pt = POINT::default();
            if GetCursorPos(&mut pt).is_err() {
                return 0;
            }
            let Ok(menu) = CreatePopupMenu() else {
                return 0;
            };
            for (idx, entry) in entries.iter().enumerate() {
                if entry.separator_before && idx > 0 {
                    let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                }
                let mut flags = MF_STRING;
                if !entry.enabled {
                    flags |= MF_GRAYED;
                }
                if entry.checked {
                    flags |= MF_CHECKED;
                }
                let wide: Vec<u16> = entry.label.encode_utf16().chain([0]).collect();
                if AppendMenuW(menu, flags, entry.id as usize, PCWSTR(wide.as_ptr())).is_err() {
                    let _ = DestroyMenu(menu);
                    return 0;
                }
            }
            let _ = SetForegroundWindow(hwnd);
            let choice = TrackPopupMenu(
                menu,
                TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON,
                pt.x,
                pt.y,
                Some(0),
                hwnd,
                None,
            );
            // Required Win32 shell fix so subsequent clicks outside dismiss cleanly.
            let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
            let _ = DestroyMenu(menu);
            u32::try_from(choice.0).unwrap_or(0)
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_CLOSE {
            // SAFETY: Ends any active modal popup menu so shutdown cannot deadlock.
            unsafe {
                let _ = EndMenu();
                PostQuitMessage(0);
            }
            return LRESULT(0);
        }
        TRAY_STATE.with(|cell| {
            if let Some(tray) = cell.get() {
                if msg == tray.taskbar_created_msg {
                    tray.register();
                    return LRESULT(0);
                }
                if matches!(
                    msg,
                    WM_TRAY_UPDATE | WM_DPICHANGED | WM_SETTINGCHANGE | WM_DISPLAYCHANGE
                ) {
                    tray.verify();
                    return LRESULT(0);
                }
                if msg == WM_TRAY_CALLBACK {
                    tray.handle_callback((lparam.0 as u16) as u32);
                    return LRESULT(0);
                }
            }
            // SAFETY: Standard Win32 default procedure passthrough.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tray_loop(
        ready: mpsc::SyncSender<Result<isize, String>>,
        availability: TrayAvailabilityChannel,
        tokio_availability: watch::Sender<TrayAvailability>,
        actions: Arc<TrayActionBus>,
        tokio_actions: broadcast::Sender<TrayAction>,
        snapshot: Arc<Mutex<TraySnapshot>>,
        menu_ids: Arc<MonotonicMenuIds>,
        own_windows: Option<Arc<OwnWindows>>,
    ) {
        // SAFETY: All Win32 window, message-loop, and Shell_NotifyIconW operations execute
        // exclusively on this dedicated `"skystrike-tray"` thread.
        unsafe {
            let taskbar_created_msg = RegisterWindowMessageW(w!("TaskbarCreated"));
            if taskbar_created_msg == 0 {
                let _ = ready.send(Err("RegisterWindowMessageW(TaskbarCreated) failed".into()));
                return;
            }
            let hmodule = match GetModuleHandleW(None) {
                Ok(m) => m,
                Err(e) => {
                    let _ = ready.send(Err(format!("GetModuleHandleW failed: {e}")));
                    return;
                }
            };
            let hinstance = HINSTANCE(hmodule.0);
            let class_name = w!("SkyStrike.TrayWindow");
            let wnd_class = WNDCLASSW {
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance,
                lpszClassName: class_name,
                ..Default::default()
            };
            if RegisterClassW(&wnd_class) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS {
                let _ = ready.send(Err(format!("RegisterClassW failed: {:?}", GetLastError())));
                return;
            }
            let hwnd = match CreateWindowExW(
                WS_EX_TOOLWINDOW,
                class_name,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                0,
                0,
                None,
                None,
                Some(hinstance),
                None,
            ) {
                Ok(h) if !h.is_invalid() => h,
                Ok(_) => {
                    let _ = ready.send(Err("CreateWindowExW returned invalid HWND".into()));
                    return;
                }
                Err(e) => {
                    let _ = ready.send(Err(format!("CreateWindowExW failed: {e}")));
                    return;
                }
            };

            let _own_guard = own_windows
                .as_ref()
                .map(|reg| reg.register_scoped(hwnd.0 as u64));

            let data = NOTIFYICONDATAW {
                cbSize: size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: 1,
                uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
                uCallbackMessage: WM_TRAY_CALLBACK,
                ..Default::default()
            };

            TRAY_STATE.with(|cell| {
                let state = cell.get_or_init(|| TrayWindowState {
                    taskbar_created_msg,
                    data,
                    icon: Cell::new(HICON::default()),
                    icon_size: Cell::new(0),
                    icon_indicator: Cell::new(TrayIndicator::Active),
                    availability,
                    tokio_availability,
                    actions,
                    tokio_actions,
                    snapshot,
                    menu_ids,
                    last_tooltip: RefCell::new(String::new()),
                });
                state.register();
            });

            if ready.send(Ok(hwnd.0 as isize)).is_ok() {
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }

            let _ = Shell_NotifyIconW(NIM_DELETE, &data);
            let _ = DestroyWindow(hwnd);
            TRAY_STATE.with(|cell| {
                if let Some(state) = cell.get() {
                    let old_icon = state.icon.replace(HICON::default());
                    if !old_icon.is_invalid() {
                        let _ = DestroyIcon(old_icon);
                    }
                    state
                        .availability
                        .send_replace(TrayAvailability::Unavailable);
                    state
                        .tokio_availability
                        .send_replace(TrayAvailability::Unavailable);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::tray::{
        ShowPlace, TrayVisibilityController, WIN32_NOTIFYICON_TIP_LEN, write_utf16_tooltip_into,
    };

    #[test]
    fn taskbar_created_and_verify_drive_availability_and_show_place_fallback() {
        let (avail_tx, mut avail_rx) = TrayAvailabilityChannel::new(TrayAvailability::Unavailable);
        let (tokio_tx, tokio_rx) = tokio::sync::watch::channel(TrayAvailability::Unavailable);
        let mut vis = TrayVisibilityController::new(ShowPlace::Bar, TrayAvailability::Unavailable);
        assert_eq!(vis.effective_place(), ShowPlace::Dock);

        // Explorer broadcasts TaskbarCreated -> NIM_ADD succeeds.
        let status = handle_taskbar_created(&avail_tx, Some(&tokio_tx), || true);
        assert_eq!(status, TrayAvailability::Available);
        assert_eq!(avail_rx.borrow_and_update(), TrayAvailability::Available);
        assert_eq!(*tokio_rx.borrow(), TrayAvailability::Available);
        assert_eq!(vis.set_availability(status), ShowPlace::Bar);
        assert!(!vis.is_hud_visible());

        // Subsequent verify sees NIM_MODIFY fail AND NIM_ADD fail (Explorer dead) -> HUD auto-restores!
        let lost = handle_shell_verify(&avail_tx, Some(&tokio_tx), || false, || false);
        assert_eq!(lost, TrayAvailability::Unavailable);
        assert_eq!(avail_rx.borrow_and_update(), TrayAvailability::Unavailable);
        assert_eq!(*tokio_rx.borrow(), TrayAvailability::Unavailable);
        assert_eq!(vis.set_availability(lost), ShowPlace::Dock);
        assert!(vis.is_hud_visible());

        // Explorer recovers -> NIM_MODIFY fails, fallback NIM_ADD succeeds -> Available restored!
        let recovered = handle_shell_verify(&avail_tx, Some(&tokio_tx), || false, || true);
        assert_eq!(recovered, TrayAvailability::Available);
        assert_eq!(vis.set_availability(recovered), ShowPlace::Bar);
    }

    #[test]
    fn per_dpi_icon_renderer_builds_valid_premultiplied_bgra_and_word_aligned_masks() {
        for &dpi_px in &[16usize, 20, 24, 32, 48] {
            let (active_px, active_mask) = render_tray_icon_bgra(dpi_px, TrayIndicator::Active);
            let (attn_px, attn_mask) = render_tray_icon_bgra(dpi_px, TrayIndicator::NeedsAttention);
            let (rec_px, _) = render_tray_icon_bgra(dpi_px, TrayIndicator::Recording);
            let (pause_px, _) = render_tray_icon_bgra(dpi_px, TrayIndicator::ProtectedPaused);

            let expected_stride = dpi_px.div_ceil(16) * 2;
            assert_eq!(active_px.len(), dpi_px * dpi_px);
            assert_eq!(active_mask.len(), expected_stride * dpi_px);
            assert_eq!(attn_mask.len(), expected_stride * dpi_px);

            // Corners outside the circular disc must stay fully transparent and masked out.
            assert_eq!(active_px[0][3], 0);
            assert_ne!(active_mask[0] & 0x80, 0);

            // Center pixel must be opaque and unmasked.
            let center = (dpi_px / 2) * dpi_px + (dpi_px / 2);
            assert_eq!(active_px[center][3], 255);

            // NeedsAttention, Recording, and ProtectedPaused produce distinct badge pixels in lower-right.
            assert_ne!(active_px, attn_px);
            assert_ne!(attn_px, rec_px);
            assert_ne!(attn_px, pause_px);

            // Premultiplied alpha invariant: B, G, R <= A for every pixel.
            for p in &attn_px {
                assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]);
            }

            // Palette invariant: PWDS Strike Orange rim (#F97316 -> BGRA [22,115,249]) and
            // Spotify Matte Neutral Dark fill (#181818 -> BGRA [24,24,24]), zero legacy cyan.
            assert!(
                active_px.contains(&[22, 115, 249, 255]),
                "tray rim must use PWDS Strike Orange #F97316"
            );
            assert!(
                active_px.contains(&[24, 24, 24, 255]),
                "tray disc must use Spotify Matte Neutral Dark #181818"
            );
            assert!(
                !active_px.contains(&[245, 208, 56, 255]),
                "legacy cyan-azure tray rim must not appear"
            );
        }

        assert_eq!(resolve_icon_pixel_size(0), MIN_TRAY_ICON_SIZE);
        assert_eq!(resolve_icon_pixel_size(-4), MIN_TRAY_ICON_SIZE);
        assert_eq!(resolve_icon_pixel_size(24), 24);
        assert_eq!(resolve_icon_pixel_size(512), MAX_TRAY_ICON_SIZE);
    }

    #[cfg(windows)]
    #[test]
    fn win32_hicon_creation_succeeds_across_dpi_sizes_and_indicators() {
        use windows::Win32::UI::WindowsAndMessaging::DestroyIcon;
        for &size in &[16usize, 24, 32] {
            for indicator in [
                TrayIndicator::Active,
                TrayIndicator::NeedsAttention,
                TrayIndicator::Recording,
                TrayIndicator::ProtectedPaused,
            ] {
                let hicon = os::create_hicon(size, indicator)
                    .expect("CreateIconIndirect must succeed on Windows");
                assert!(!hicon.is_invalid());
                // SAFETY: `hicon` was returned by `CreateIconIndirect` above.
                unsafe {
                    DestroyIcon(hicon).expect("DestroyIcon must release handle cleanly");
                }
            }
        }
    }

    #[test]
    fn notify_icon_tooltip_buffer_stays_utf16_surrogate_safe() {
        let mut tip = [0u16; WIN32_NOTIFYICON_TIP_LEN];
        let payload = format!("SkyStrike · {}🔒", "A".repeat(114));
        let written = write_utf16_tooltip_into(&mut tip, &payload);
        assert!(written < WIN32_NOTIFYICON_TIP_LEN);
        assert_eq!(tip[written], 0);
        assert!(String::from_utf16(&tip[..written]).is_ok());
    }
}
