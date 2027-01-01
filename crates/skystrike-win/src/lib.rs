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
//! - [`preflight`]: `!Send` `PhysicalPixels` DPI guard, under-lock visual preflight, UAC/Winlogon gate,
//!   3-checkpoint abort-in-place drag verifier, and topological caret-vs-glyph ROI detector.
//! - [`frame_gate`]: Two-phase `FrameGate`, volatile `ZeroizingBuffer`, WDA pixel-proof exclusion,
//!   and monotonic WGC QPC barrier.
//! - [`contained_process`]: Win32 Job-Object process containment, `ProcessIdentity`, and `TrustedExe`.
//! - [`private_fs`]: Born-private `SE_DACL_PROTECTED` FS ops, `safe_atomic_edit`, `PendingExport`,
//!   and pure-Rust PNG CRC/IEND/DEFLATE-bomb validator.
//! - [`conpty_terminal`]: Native Win32 ConPTY persistent shell session and async [`TerminalOpRegistry`].
//! - [`browser_pool`]: Bounded LRU multi-tab isolated CDP [`BrowserSessionPool`], Registry browser
//!   discovery, ephemeral `--user-data-dir` launcher, and SHA-256 verified download tracking.
//! - [`ocr`]: Native zero-binary Windows WinRT `Windows.Media.Ocr.OcrEngine` with `< 4` named
//!   UIA-node ROI gating and deterministic pure-Rust text-region fallback.
//! - [`game_motor`]: Hardware DirectInput XT scancode synthesis, relative RawInput mouse-delta
//!   bursts (`SubpixelDeltaAccumulator`), and sustained non-blocking `GameMotorScheduler` tied to
//!   Wave A `InputLedger` and `< 100 ms` takeover relinquishment.
//! - [`tray`]: Native Win32 `Shell_NotifyIconW` tray host on dedicated `"skystrike-tray"` thread
//!   with `TaskbarCreated` recovery, per-DPI vector `HICON` sizing, and `OwnWindows` exclusion.
//! - [`recording`]: Pure-Rust Windows Media Foundation H.264 + lazy AAC MP4 operator recorder with
//!   `ProtectedPaused` pure-black `CleanPoint` IDR keyframes, PCM silence zeroing, sparse 128×128
//!   `TileSnapshot` HUD exposure latching, and same-FS `RecordingFile` staging.

pub mod app_index;
#[path = "ff_app_names.rs"]
pub mod app_names;
pub mod browser_pool;
pub mod capture;
pub mod conpty_terminal;
pub mod contained_process;
#[cfg(windows)]
pub mod visible_tabs;
pub use app_names as ff_app_names;
#[path = "ff_win_displays.rs"]
pub mod displays;
pub use displays as ff_win_displays;
#[path = "ff_win_hooks.rs"]
pub mod physical_hooks;
pub use physical_hooks as ff_win_hooks;
#[path = "ff_win_monitor.rs"]
pub mod monitor;
pub use monitor as ff_win_monitor;
#[path = "ff_win_winlist.rs"]
pub mod window_list;
pub use window_list as ff_win_winlist;
#[path = "os_browser_cdp.rs"]
pub mod browser_cdp;
pub mod frame_gate;
pub mod game_motor;
pub mod hdr;
pub mod hooks;
pub mod input;
pub mod ocr;
pub use browser_cdp as os_browser_cdp;
#[path = "os_win_apps.rs"]
pub mod installed_apps;
pub use installed_apps as os_win_apps;
pub mod preflight;
pub mod private_fs;
pub mod recording;
pub mod tray;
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
