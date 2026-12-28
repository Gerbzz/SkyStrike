//! `skystrike-win`: Native Windows 11 perception, redaction, UIA prefetch, and safety-hook engine.
//!
//! Combines:
//! - [`capture`]: `IDXGIOutputDuplication` pre-copy `GetFrameDirtyRects` 0-ms idle skip,
//!   persistent staging texture, [`hdr`] scRGB FP16 HDR->SDR LUT, pre-JPEG `#000000`
//!   password-manager & UIA `IsPassword + 4px` redaction, and verified `WDA_EXCLUDEFROMCAPTURE`.
//! - [`wgc`]: Windows Graphics Capture (`--private APP`) `(pid, start_time)` multi-HWND composite.
//! - [`uia_worker`]: Persistent Job-Object `--uia-worker` (`1,100 ms` watchdog) +
//!   `SetWinEventHook(WINEVENT_OUTOFCONTEXT)` speculative UIA graph prefetching into `skyproto` SHM.
//! - [`input`]: Adaptive 32-UTF16 batched `SendInput` (`15 ms/char` fallback on `RichEditD2DPT`),
//!   `ClipCursor` 1x1 dual-pointer coexistence, UIPI `TokenIntegrityLevel` check, and Background delivery.
//! - [`hooks`]: `THREAD_PRIORITY_HIGHEST` LL hooks (`<=600 ms` `Esc×2`, `let_go_records`, physical `F8`).

pub mod app_index;
pub mod capture;
pub mod ff_app_names;
pub mod ff_capture_ring;
pub mod ff_capturer;
pub mod ff_event_poster;
pub mod ff_kbd_layout;
pub mod ff_own_windows;
pub mod ff_secure_mask;
pub mod ff_win_ax;
pub mod ff_win_background;
pub mod ff_win_brain;
pub mod ff_win_capture;
pub mod ff_win_displays;
pub mod ff_win_frame;
pub mod ff_win_hooks;
pub mod ff_win_input;
pub mod ff_win_interrupt;
pub mod ff_win_keys;
pub mod ff_win_monitor;
pub mod ff_win_uia;
pub mod ff_win_winlist;
pub mod ff_winacl;
pub mod hdr;
pub mod hooks;
pub mod input;
pub mod os_browser_cdp;
pub mod os_ctrl_detail;
pub mod os_ctrl_front;
pub mod os_ctrl_windows;
pub mod os_hotkey;
pub mod os_idle;
pub mod os_input_guard;
pub mod os_native_win;
pub mod os_paste;
pub mod os_pointer;
pub mod os_screen_sample;
pub mod os_target_check;
pub mod os_visibility;
pub mod os_win_apps;
pub mod os_win_capture;
pub mod os_zoom;
pub mod uia_worker;
pub mod wgc;

use thiserror::Error;

/// Errors returned by Windows capture, UIA, input, or hook primitives.
#[derive(Debug, Error)]
pub enum WinError {
    #[error("Windows operation failed: {0}")]
    Os(String),
    #[error("UIPI elevation block: {0}")]
    UipiBlocked(String),
    #[error("privacy check blocked: {0}")]
    PrivacyBlocked(String),
    #[error("UIA worker timed out after {0} ms")]
    UiaTimeout(u64),
    #[error("aborted: {0}")]
    Aborted(String),
    #[error("{sent} of {total} clicks sent. {reason}")]
    PartialGesture { sent: u8, total: u8, reason: String },
}
