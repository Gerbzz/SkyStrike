//! Continuous change-gated capture loop, screen-grab backends, and capture
//! error type.
//!
//! Clean-room Rust port of Freefall's `freefall/capture/errors.py`,
//! `freefall/capture/backends.py`, and `freefall/capture/capturer.py` using
//! only `std` and dependencies already in `skystrike-win`:
//! - [`CaptureError`]: single human-readable error type for capture refusals.
//! - [`CaptureBackend`], [`GdiBackend`], [`PASSWORD_MANAGER_BUNDLE_IDS`], and
//!   [`make_backend`]: screen-grab backend abstraction with native Win32 GDI
//!   per-grab `BitBlt` capture (matching Python's thread-safe `MSSBackend`
//!   semantics on Windows) and bilinear aspect-preserving downscaling.
//! - [`Clock`] / [`SessionClock`]: monotonic session clock returning elapsed
//!   seconds since session start.
//! - [`JpegEncoder`] / [`WicJpegEncoder`]: JPEG encoding backed by the crate's
//!   WIC encoder on Windows.
//! - [`Capturer`]: continuous change-gated capture loop pushing kept/heartbeat
//!   frames into [`FrameRing`], tracking [`CaptureStats`], updating
//!   `verified_t` on skipped frames, and invoking `on_frame` /
//!   `on_capture_lost` callbacks.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::WinError;
use crate::ff_capture_ring::{
    ChangeGate, DisplayGeometry, FrameRing, GrayImage, RingFrame, fit_size,
};
use crate::ff_win_frame::Bgra;

/// Default capture rate in frames per second.
pub const DEFAULT_FPS: f64 = 4.0;

/// Minimum allowed capture rate in frames per second (`1 / max(fps, 0.1)`).
pub const MIN_FPS: f64 = 0.1;

/// Default maximum length (px) for the longer edge of captured frames.
pub const DEFAULT_MAX_EDGE: u32 = 1280;

/// Default JPEG encoding quality (`1..=100`).
pub const DEFAULT_JPEG_QUALITY: u8 = 70;

/// Maximum time [`Capturer::stop`] waits for the capture thread to exit.
pub const STOP_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum capture edge accepted by [`GdiBackend`] to prevent runaway allocations.
#[cfg(windows)]
const MAX_GDI_CAPTURE_EDGE_PX: u32 = 16_384;

/// Password managers and system password dialogs that ScreenCaptureKit always
/// excludes on macOS (mirrors Freefall's `PASSWORD_MANAGER_BUNDLE_IDS`).
pub const PASSWORD_MANAGER_BUNDLE_IDS: &[&str] = &[
    "com.1password.1password",
    "com.agilebits.onepassword7",
    "com.agilebits.onepassword-osx",
    "com.bitwarden.desktop",
    "org.keepassxc.keepassxc",
    "com.dashlane.dashlanephonefinal",
    "com.dashlane.Dashlane",
    "com.lastpass.LastPass",
    "me.proton.pass.electron",
    "ch.protonmail.pass",
    "com.apple.keychainaccess",
    "com.apple.Passwords",
    "com.apple.SecurityAgent",
];

/// Returns `true` if `bundle_id` is in [`PASSWORD_MANAGER_BUNDLE_IDS`].
pub fn is_password_manager_bundle_id(bundle_id: &str) -> bool {
    PASSWORD_MANAGER_BUNDLE_IDS.contains(&bundle_id)
}

/// The one error type the capture layer returns.
///
/// The CLI, control channel, and session all report a refused capture to a
/// person, so every refusal carries a readable sentence with a cause in it
/// rather than a raw driver code.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct CaptureError(pub String);

impl CaptureError {
    /// Creates a new [`CaptureError`] with the given message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// Returns the human-readable error message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl From<String> for CaptureError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for CaptureError {
    fn from(message: &str) -> Self {
        Self(message.to_string())
    }
}

impl From<WinError> for CaptureError {
    fn from(err: WinError) -> Self {
        Self(err.to_string())
    }
}

impl From<CaptureError> for WinError {
    fn from(err: CaptureError) -> Self {
        WinError::Os(err.0)
    }
}

/// Converts a Win32 [`crate::ff_win_displays::DisplayGeometry`] into the
/// ring-buffer [`DisplayGeometry`] used by [`Capturer`] and [`FrameRing`].
pub fn ring_display_from_win(win: &crate::ff_win_displays::DisplayGeometry) -> DisplayGeometry {
    DisplayGeometry {
        display_id: u64::from(win.display_id),
        x: win.x,
        y: win.y,
        width_pt: win.width_pt,
        height_pt: win.height_pt,
        scale: win.scale,
        is_main: win.is_main,
    }
}

/// Monotonic session clock source returning elapsed seconds since session start.
pub trait Clock: Send + Sync {
    /// Seconds elapsed since session start.
    fn now(&self) -> f64;
}

/// Monotonic session clock (mirrors `freefall/clock.py::SessionClock`).
#[derive(Debug, Clone)]
pub struct SessionClock {
    t0_mono: Instant,
    t0_wall_s: f64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionClock {
    /// Starts a new session clock anchored at the current monotonic and wall times.
    pub fn new() -> Self {
        let t0_mono = Instant::now();
        let t0_wall_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Self { t0_mono, t0_wall_s }
    }

    /// Seconds elapsed since session start on the monotonic clock.
    pub fn now(&self) -> f64 {
        self.t0_mono.elapsed().as_secs_f64()
    }

    /// Converts an [`Instant`] to seconds relative to session start.
    pub fn from_instant(&self, instant: Instant) -> f64 {
        if instant >= self.t0_mono {
            instant.duration_since(self.t0_mono).as_secs_f64()
        } else {
            -self.t0_mono.duration_since(instant).as_secs_f64()
        }
    }

    /// Converts a session-relative timestamp `t` (seconds) to Unix wall time.
    pub fn wall(&self, t: f64) -> f64 {
        self.t0_wall_s + t
    }
}

impl Clock for SessionClock {
    fn now(&self) -> f64 {
        SessionClock::now(self)
    }
}

/// Downscales a packed `BGRA8888` image so its longer edge is at most
/// `max_edge`, preserving aspect ratio and never upscaling.
///
/// Uses [`fit_size`] (round-half-to-even) and bilinear pixel-center sampling,
/// matching `freefall/capture/gate.py::downscale`.
pub fn downscale_bgra(src: Bgra, max_edge: u32) -> Result<Bgra, CaptureError> {
    let (dst_w, dst_h) = fit_size(src.width, src.height, max_edge)?;
    if dst_w == src.width && dst_h == src.height {
        return Ok(src);
    }
    let expected = (src.width as usize)
        .checked_mul(src.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| CaptureError::new("BGRA frame dimensions overflow"))?;
    if src.data.len() < expected {
        return Err(CaptureError::new(format!(
            "BGRA byte length mismatch: expected at least {expected}, got {}",
            src.data.len()
        )));
    }
    Ok(resize_bgra_bilinear(&src, dst_w, dst_h))
}

fn resize_bgra_bilinear(src: &Bgra, dst_w: u32, dst_h: u32) -> Bgra {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let max_x = (sw - 1) as f64;
    let max_y = (sh - 1) as f64;
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;

    let mut x_samples = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        x_samples.push((x0 * 4, x1 * 4, sx - x0 as f64));
    }

    let row_bytes = sw * 4;
    let mut data = Vec::with_capacity(dw * dh * 4);
    for dy in 0..dh {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f64;
        let inv_fy = 1.0 - fy;
        let row0 = &src.data[y0 * row_bytes..(y0 + 1) * row_bytes];
        let row1 = &src.data[y1 * row_bytes..(y1 + 1) * row_bytes];

        for &(x0, x1, fx) in &x_samples {
            let inv_fx = 1.0 - fx;
            for c in 0..4 {
                let top = f64::from(row0[x0 + c]) * inv_fx + f64::from(row0[x1 + c]) * fx;
                let bot = f64::from(row1[x0 + c]) * inv_fx + f64::from(row1[x1 + c]) * fx;
                let val = (top * inv_fy + bot * fy).round().clamp(0.0, 255.0) as u8;
                data.push(val);
            }
        }
    }

    Bgra {
        width: dst_w,
        height: dst_h,
        data,
    }
}

/// Screen-grab backend returning a downscaled `BGRA8888` image for a display.
pub trait CaptureBackend: Send + Sync {
    /// Short backend name recorded in frame metadata (`meta.extra["backend"]`).
    fn name(&self) -> &str;

    /// Grabs `display` and returns a packed `BGRA8888` frame whose longer edge
    /// is at most `max_edge`.
    fn grab(&self, display: &DisplayGeometry, max_edge: u32) -> Result<Bgra, CaptureError>;
}

/// Native Windows GDI `BitBlt` screen-grab backend (Rust equivalent of
/// Freefall's `MSSBackend` on Windows).
///
/// Allocates fresh DC and top-down DIB section handles per grab so it is safe
/// to invoke from any background capture thread without thread-affinity issues.
#[derive(Debug, Clone)]
pub struct GdiBackend {
    include_layered: bool,
}

impl Default for GdiBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl GdiBackend {
    /// Creates a new [`GdiBackend`] capturing layered windows (`CAPTUREBLT`).
    pub fn new() -> Self {
        Self {
            include_layered: true,
        }
    }

    /// Creates a [`GdiBackend`] with explicit `CAPTUREBLT` control.
    pub fn with_layered(include_layered: bool) -> Self {
        Self { include_layered }
    }
}

/// Validates and converts a [`DisplayGeometry`] into integer `(x, y, w, h)`
/// capture bounds.
pub fn display_capture_rect(
    display: &DisplayGeometry,
) -> Result<(i32, i32, u32, u32), CaptureError> {
    if !display.x.is_finite()
        || !display.y.is_finite()
        || !display.width_pt.is_finite()
        || !display.height_pt.is_finite()
    {
        return Err(CaptureError::new(
            "display geometry contains non-finite coordinates",
        ));
    }
    let width = display.width_pt.round();
    let height = display.height_pt.round();
    if width <= 0.0 || height <= 0.0 {
        return Err(CaptureError::new(format!(
            "display {} has non-positive dimensions ({}x{})",
            display.display_id, display.width_pt, display.height_pt
        )));
    }
    if width > f64::from(u32::MAX) || height > f64::from(u32::MAX) {
        return Err(CaptureError::new(
            "display dimensions exceed supported pixel range",
        ));
    }
    Ok((
        display.x.round() as i32,
        display.y.round() as i32,
        width as u32,
        height as u32,
    ))
}

#[cfg(windows)]
fn grab_gdi_region(
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    include_layered: bool,
) -> Result<Bgra, CaptureError> {
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleDC,
        CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, HGDIOBJ,
        ROP_CODE, ReleaseDC, SRCCOPY, SelectObject,
    };

    if width == 0 || height == 0 {
        return Err(CaptureError::new(
            "GDI capture requires non-zero width and height",
        ));
    }
    if width > MAX_GDI_CAPTURE_EDGE_PX || height > MAX_GDI_CAPTURE_EDGE_PX {
        return Err(CaptureError::new(format!(
            "GDI capture dimensions {width}x{height} exceed max {MAX_GDI_CAPTURE_EDGE_PX}px"
        )));
    }

    let _ = crate::ff_win_displays::ensure_dpi_aware();

    let w = width as i32;
    let h = height as i32;
    let byte_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| CaptureError::new("GDI capture buffer size overflow"))?;
    let rop = if include_layered {
        ROP_CODE(SRCCOPY.0 | CAPTUREBLT.0)
    } else {
        SRCCOPY
    };

    // SAFETY: Win32 GDI handles are checked before use and released on every
    // exit path in reverse acquisition order.
    unsafe {
        let screen_dc = GetDC(None);
        if screen_dc.is_invalid() {
            return Err(CaptureError::new(
                "screen capture failed: GetDC(None) returned an invalid handle",
            ));
        }

        let mem_dc = CreateCompatibleDC(Some(screen_dc));
        if mem_dc.is_invalid() {
            let _ = ReleaseDC(None, screen_dc);
            return Err(CaptureError::new(
                "screen capture failed: CreateCompatibleDC failed",
            ));
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let dib = match CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bmp) => bmp,
            Err(e) => {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return Err(CaptureError::new(format!(
                    "screen capture failed: CreateDIBSection failed: {e}"
                )));
            }
        };
        if dib.is_invalid() || bits.is_null() {
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);
            return Err(CaptureError::new(
                "screen capture failed: CreateDIBSection returned an invalid bitmap",
            ));
        }

        let old_obj = SelectObject(mem_dc, HGDIOBJ(dib.0));
        if old_obj.is_invalid() {
            let _ = DeleteObject(HGDIOBJ(dib.0));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);
            return Err(CaptureError::new(
                "screen capture failed: could not select capture bitmap",
            ));
        }

        let blit_res = BitBlt(mem_dc, 0, 0, w, h, Some(screen_dc), x, y, rop);
        let result = if blit_res.is_ok() && GdiFlush().as_bool() {
            let src = std::slice::from_raw_parts(bits.cast::<u8>(), byte_len);
            let mut data = src.to_vec();
            for px in data.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
            Ok(Bgra {
                width,
                height,
                data,
            })
        } else {
            Err(CaptureError::new(format!(
                "screen capture failed: BitBlt ({x}, {y}, {width}x{height}) failed"
            )))
        };

        let _ = SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(HGDIOBJ(dib.0));
        let _ = DeleteDC(mem_dc);
        let _ = ReleaseDC(None, screen_dc);

        result
    }
}

#[cfg(not(windows))]
fn grab_gdi_region(
    _x: i32,
    _y: i32,
    _width: u32,
    _height: u32,
    _include_layered: bool,
) -> Result<Bgra, CaptureError> {
    Err(CaptureError::new(
        "GDI screen capture is only available on Windows",
    ))
}

impl CaptureBackend for GdiBackend {
    fn name(&self) -> &str {
        "gdi"
    }

    fn grab(&self, display: &DisplayGeometry, max_edge: u32) -> Result<Bgra, CaptureError> {
        let (x, y, width, height) = display_capture_rect(display)?;
        let raw = grab_gdi_region(x, y, width, height, self.include_layered)?;
        downscale_bgra(raw, max_edge)
    }
}

/// Selects a screen-capture backend matching Freefall's `make_backend` rules.
///
/// On Windows:
/// - Non-empty `exclude_bundle_ids` is refused (`--exclude-app` is macOS-only).
/// - `"sck"` / `"screencapturekit"` is refused as macOS-only.
/// - `"auto"`, `"mss"`, and `"gdi"` construct [`GdiBackend`].
/// - Any other backend name returns a [`CaptureError`].
pub fn make_backend(
    prefer: &str,
    exclude_bundle_ids: &[String],
) -> Result<Arc<dyn CaptureBackend>, CaptureError> {
    if !exclude_bundle_ids.is_empty() {
        return Err(CaptureError::new(
            "--exclude-app requires macOS. Windows captures the entire selected display.",
        ));
    }
    match prefer {
        "sck" | "screencapturekit" => Err(CaptureError::new(
            "sck is macOS-only; use --capture-backend mss on Windows",
        )),
        "auto" | "mss" | "gdi" => Ok(Arc::new(GdiBackend::new())),
        other => Err(CaptureError::new(format!(
            "unknown capture backend {other}"
        ))),
    }
}

/// Encodes a packed `BGRA8888` frame to JPEG bytes at the requested quality (`1..=100`).
pub trait JpegEncoder: Send + Sync {
    /// Encodes `frame` to JPEG bytes at `quality` (`1..=100`).
    fn encode(&self, frame: &Bgra, quality: u8) -> Result<Vec<u8>, CaptureError>;
}

/// Windows Imaging Component (WIC) JPEG encoder reusing scratch buffers across frames.
#[derive(Debug, Default)]
pub struct WicJpegEncoder {
    #[cfg(windows)]
    scratch: Mutex<(Vec<u8>, Vec<u8>)>,
}

impl WicJpegEncoder {
    /// Creates a new [`WicJpegEncoder`].
    pub fn new() -> Self {
        Self::default()
    }
}

/// Encodes a packed `BGRA8888` frame to JPEG via Windows Imaging Component (WIC).
#[cfg(windows)]
pub fn encode_jpeg_wic(frame: &Bgra, quality: u8) -> Result<Vec<u8>, CaptureError> {
    let mut scaled_buf = Vec::new();
    let mut bgr_buf = Vec::new();
    let (_, _, jpeg) = crate::capture::encode_bgra_jpeg_wic_with_options(
        &frame.data,
        frame.width,
        frame.height,
        None,
        quality,
        &mut scaled_buf,
        &mut bgr_buf,
    )
    .map_err(CaptureError::new)?;
    Ok(jpeg)
}

/// Stub on non-Windows targets where WIC is unavailable.
#[cfg(not(windows))]
pub fn encode_jpeg_wic(_frame: &Bgra, _quality: u8) -> Result<Vec<u8>, CaptureError> {
    Err(CaptureError::new(
        "WIC JPEG encoding is only available on Windows",
    ))
}

impl JpegEncoder for WicJpegEncoder {
    fn encode(&self, frame: &Bgra, quality: u8) -> Result<Vec<u8>, CaptureError> {
        #[cfg(windows)]
        {
            let mut guard = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (scaled_buf, bgr_buf) = &mut *guard;
            let (_, _, jpeg) = crate::capture::encode_bgra_jpeg_wic_with_options(
                &frame.data,
                frame.width,
                frame.height,
                None,
                quality,
                scaled_buf,
                bgr_buf,
            )
            .map_err(CaptureError::new)?;
            Ok(jpeg)
        }
        #[cfg(not(windows))]
        {
            encode_jpeg_wic(frame, quality)
        }
    }
}

/// Rolling capture statistics (mirrors `Capturer.stats` in `capturer.py`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CaptureStats {
    pub grabs: u64,
    pub kept: u64,
    pub errors: u64,
    pub grab_ms: f64,
    pub encode_ms: f64,
}

/// Configuration for [`Capturer`].
#[derive(Debug, Clone)]
pub struct CapturerConfig {
    /// Target capture cadence in frames per second (clamped to `>= 0.1`).
    pub fps: f64,
    /// Maximum long-edge length in pixels passed to the backend.
    pub max_edge: u32,
    /// JPEG encoding quality (`1..=100`).
    pub jpeg_quality: u8,
}

impl Default for CapturerConfig {
    fn default() -> Self {
        Self {
            fps: DEFAULT_FPS,
            max_edge: DEFAULT_MAX_EDGE,
            jpeg_quality: DEFAULT_JPEG_QUALITY,
        }
    }
}

impl CapturerConfig {
    /// Returns the capture loop period (`1.0 / max(fps, 0.1)`).
    pub fn period(&self) -> Duration {
        let effective_fps = if self.fps.is_finite() {
            self.fps.max(MIN_FPS)
        } else {
            DEFAULT_FPS
        };
        Duration::from_secs_f64(1.0 / effective_fps)
    }
}

/// Callback invoked whenever [`Capturer`] pushes a kept frame into its ring.
pub type OnFrameCallback = Arc<dyn Fn(&Arc<RingFrame>) + Send + Sync>;

/// Callback invoked when the background capture loop fails after at least one
/// frame has already been kept.
pub type OnCaptureLostCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Default)]
struct StatsState {
    stats: CaptureStats,
    last_error: Option<String>,
}

struct StopSignal {
    stopped: Mutex<bool>,
    cvar: Condvar,
}

impl StopSignal {
    fn new() -> Self {
        Self {
            stopped: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn is_set(&self) -> bool {
        *self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set(&self) {
        let mut guard = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = true;
        self.cvar.notify_all();
    }

    fn wait_timeout(&self, duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let guard = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard {
            return;
        }
        let _ = self.cvar.wait_timeout_while(guard, duration, |s| !*s);
    }
}

struct CapturerInner {
    backend: Arc<dyn CaptureBackend>,
    encoder: Arc<dyn JpegEncoder>,
    display: DisplayGeometry,
    clock: Arc<dyn Clock>,
    ring: Arc<FrameRing>,
    config: CapturerConfig,
    gate: Mutex<ChangeGate>,
    on_frame: Option<OnFrameCallback>,
    on_capture_lost: Option<OnCaptureLostCallback>,
    stats: Mutex<StatsState>,
    stop: StopSignal,
    running: AtomicBool,
    exited: (Mutex<bool>, Condvar),
}

impl CapturerInner {
    fn capture_once(&self) -> Result<Option<Arc<RingFrame>>, CaptureError> {
        let t = self.clock.now();
        let t0 = Instant::now();
        let img = self.backend.grab(&self.display, self.config.max_edge)?;
        let t1 = Instant::now();
        let grab_ms = round_1dp(t1.duration_since(t0).as_secs_f64() * 1000.0);

        {
            let mut st = self
                .stats
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.stats.grabs += 1;
            st.stats.grab_ms = grab_ms;
        }

        let gray = GrayImage::from_bgra(img.width, img.height, &img.data)?;
        let decision = {
            let mut gate = self
                .gate
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            gate.check(gray, t)
        };

        if !decision.keep {
            // The screen still matches the newest kept frame: record that so the
            // observation clock measures real staleness, not gate hold time.
            if let Some(newest) = self.ring.newest() {
                newest.update_meta(|meta| {
                    meta.extra
                        .insert("verified_t".to_string(), serde_json::json!(t));
                });
            }
            return Ok(None);
        }

        let jpeg = self.encoder.encode(&img, self.config.jpeg_quality)?;
        let encode_ms = round_1dp(t1.elapsed().as_secs_f64() * 1000.0);

        {
            let mut st = self
                .stats
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.stats.encode_ms = encode_ms;
            st.stats.kept += 1;
        }

        let mut frame = RingFrame::new(jpeg, img.width, img.height, t);
        frame.display = Some(self.display.clone());
        frame.changed = decision.changed;
        frame.diff = round_2dp(decision.score);
        frame.update_meta(|meta| {
            meta.changed_rect = decision.rect;
            meta.extra
                .insert("grab_ms".to_string(), serde_json::json!(grab_ms));
            meta.extra
                .insert("encode_ms".to_string(), serde_json::json!(encode_ms));
            meta.extra.insert(
                "backend".to_string(),
                serde_json::json!(self.backend.name()),
            );
        });

        let pushed = self.ring.push(frame);
        if let Some(ref cb) = self.on_frame {
            cb(&pushed);
        }
        Ok(Some(pushed))
    }

    fn run_loop(&self) {
        let period = self.config.period();
        while !self.stop.is_set() {
            let start = Instant::now();
            if let Err(err) = self.capture_once() {
                {
                    let mut st = self
                        .stats
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.stats.errors += 1;
                    st.last_error = Some(err.to_string());
                }
                // Before the first frame there is no stale observation to act on.
                if let Some(ref on_lost) = self.on_capture_lost
                    && !self.stop.is_set()
                    && self.ring.newest().is_some()
                {
                    on_lost();
                    break;
                }
            }
            let elapsed = start.elapsed();
            if let Some(remaining) = period.checked_sub(elapsed) {
                self.stop.wait_timeout(remaining);
            }
        }
        self.running.store(false, Ordering::Release);
        let (lock, cvar) = &self.exited;
        let mut done = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *done = true;
        cvar.notify_all();
    }
}

/// Grabs the chosen display at up to `fps`, keeps changed (or heartbeat)
/// frames, encodes them to JPEG, and pushes them into a [`FrameRing`].
pub struct Capturer {
    inner: Arc<CapturerInner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Capturer {
    /// Creates a new [`Capturer`] with default configuration, WIC JPEG
    /// encoding, a fresh [`FrameRing`], and a default [`ChangeGate`].
    pub fn new(
        backend: Arc<dyn CaptureBackend>,
        display: DisplayGeometry,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self::builder(backend, display, clock).build()
    }

    /// Starts building a [`Capturer`] with custom ring, gate, encoder, or callbacks.
    pub fn builder(
        backend: Arc<dyn CaptureBackend>,
        display: DisplayGeometry,
        clock: Arc<dyn Clock>,
    ) -> CapturerBuilder {
        CapturerBuilder {
            backend,
            encoder: Arc::new(WicJpegEncoder::new()),
            display,
            clock,
            ring: None,
            config: CapturerConfig::default(),
            gate: None,
            on_frame: None,
            on_capture_lost: None,
        }
    }

    /// Returns the shared [`FrameRing`] fed by this capturer.
    pub fn ring(&self) -> Arc<FrameRing> {
        Arc::clone(&self.inner.ring)
    }

    /// Returns the display geometry being captured.
    pub fn display(&self) -> &DisplayGeometry {
        &self.inner.display
    }

    /// Returns the capturer configuration.
    pub fn config(&self) -> &CapturerConfig {
        &self.inner.config
    }

    /// Returns a snapshot of the current [`CaptureStats`].
    pub fn stats(&self) -> CaptureStats {
        self.inner
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
            .clone()
    }

    /// Returns the most recent background capture error message, if any.
    pub fn last_error(&self) -> Option<String> {
        self.inner
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_error
            .clone()
    }

    /// Returns `true` if the background capture thread is currently running.
    pub fn is_running(&self) -> bool {
        self.inner.running.load(Ordering::Acquire)
    }

    /// Performs a single grab -> change-gate -> JPEG-encode -> ring-push cycle.
    ///
    /// Returns `Ok(None)` when the change gate suppresses an unchanged frame
    /// (updating `verified_t` on the newest kept frame in the ring).
    pub fn capture_once(&self) -> Result<Option<Arc<RingFrame>>, CaptureError> {
        self.inner.capture_once()
    }

    /// Spawns the background `"freefall-capture"` thread if not already started.
    pub fn start(&self) -> Result<(), CaptureError> {
        let mut slot = self
            .thread
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_some() || self.inner.stop.is_set() {
            return Ok(());
        }
        {
            let (lock, _) = &self.inner.exited;
            let mut done = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *done = false;
        }
        self.inner.running.store(true, Ordering::Release);
        let inner = Arc::clone(&self.inner);
        let handle = thread::Builder::new()
            .name("freefall-capture".to_string())
            .spawn(move || inner.run_loop())
            .map_err(|e| {
                self.inner.running.store(false, Ordering::Release);
                CaptureError::new(format!("failed to start capture thread: {e}"))
            })?;
        *slot = Some(handle);
        Ok(())
    }

    /// Signals the background capture thread to stop and waits up to
    /// [`STOP_JOIN_TIMEOUT`] (2 seconds) for it to exit.
    pub fn stop(&self) {
        self.inner.stop.set();
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            let (lock, cvar) = &self.inner.exited;
            let guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (guard, _) = cvar
                .wait_timeout_while(guard, STOP_JOIN_TIMEOUT, |done| !*done)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *guard {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for Capturer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Builder for [`Capturer`].
pub struct CapturerBuilder {
    backend: Arc<dyn CaptureBackend>,
    encoder: Arc<dyn JpegEncoder>,
    display: DisplayGeometry,
    clock: Arc<dyn Clock>,
    ring: Option<Arc<FrameRing>>,
    config: CapturerConfig,
    gate: Option<ChangeGate>,
    on_frame: Option<OnFrameCallback>,
    on_capture_lost: Option<OnCaptureLostCallback>,
}

impl CapturerBuilder {
    /// Uses an existing [`FrameRing`] instead of allocating a new default one.
    pub fn ring(mut self, ring: Arc<FrameRing>) -> Self {
        self.ring = Some(ring);
        self
    }

    /// Sets the target capture rate in frames per second.
    pub fn fps(mut self, fps: f64) -> Self {
        self.config.fps = fps;
        self
    }

    /// Sets the maximum long-edge pixel length.
    pub fn max_edge(mut self, max_edge: u32) -> Self {
        self.config.max_edge = max_edge;
        self
    }

    /// Sets the JPEG encoding quality (`1..=100`).
    pub fn jpeg_quality(mut self, quality: u8) -> Self {
        self.config.jpeg_quality = quality;
        self
    }

    /// Sets a custom [`CapturerConfig`].
    pub fn config(mut self, config: CapturerConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets a custom [`ChangeGate`].
    pub fn gate(mut self, gate: ChangeGate) -> Self {
        self.gate = Some(gate);
        self
    }

    /// Sets a custom [`JpegEncoder`] (defaults to [`WicJpegEncoder`]).
    pub fn encoder(mut self, encoder: Arc<dyn JpegEncoder>) -> Self {
        self.encoder = encoder;
        self
    }

    /// Registers a callback invoked on every kept frame.
    pub fn on_frame(mut self, cb: OnFrameCallback) -> Self {
        self.on_frame = Some(cb);
        self
    }

    /// Registers a callback invoked when capture fails after the first frame.
    pub fn on_capture_lost(mut self, cb: OnCaptureLostCallback) -> Self {
        self.on_capture_lost = Some(cb);
        self
    }

    /// Builds the [`Capturer`].
    pub fn build(self) -> Capturer {
        Capturer {
            inner: Arc::new(CapturerInner {
                backend: self.backend,
                encoder: self.encoder,
                display: self.display,
                clock: self.clock,
                ring: self.ring.unwrap_or_else(|| Arc::new(FrameRing::default())),
                config: self.config,
                gate: Mutex::new(self.gate.unwrap_or_default()),
                on_frame: self.on_frame,
                on_capture_lost: self.on_capture_lost,
                stats: Mutex::new(StatsState::default()),
                stop: StopSignal::new(),
                running: AtomicBool::new(false),
                exited: (Mutex::new(false), Condvar::new()),
            }),
            thread: Mutex::new(None),
        }
    }
}

#[inline]
fn round_1dp(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

#[inline]
fn round_2dp(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    struct FakeClock {
        now: Mutex<f64>,
    }

    impl FakeClock {
        fn new(initial: f64) -> Arc<Self> {
            Arc::new(Self {
                now: Mutex::new(initial),
            })
        }

        fn set(&self, t: f64) {
            *self.now.lock().unwrap() = t;
        }
    }

    impl Clock for FakeClock {
        fn now(&self) -> f64 {
            *self.now.lock().unwrap()
        }
    }

    struct FakeEncoder {
        fail: AtomicBool,
    }

    impl FakeEncoder {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                fail: AtomicBool::new(false),
            })
        }
    }

    impl JpegEncoder for FakeEncoder {
        fn encode(&self, frame: &Bgra, quality: u8) -> Result<Vec<u8>, CaptureError> {
            if self.fail.load(Ordering::Acquire) {
                return Err(CaptureError::new("encoder failed"));
            }
            Ok(vec![0xFF, 0xD8, quality, (frame.width & 0xFF) as u8])
        }
    }

    struct ScriptedBackend {
        name: String,
        frames: Mutex<VecDeque<Result<Bgra, CaptureError>>>,
        fallback: Mutex<Option<Result<Bgra, CaptureError>>>,
    }

    impl ScriptedBackend {
        fn new(name: &str, items: Vec<Result<Bgra, CaptureError>>) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                frames: Mutex::new(items.into()),
                fallback: Mutex::new(None),
            })
        }

        fn with_fallback(self: Arc<Self>, item: Result<Bgra, CaptureError>) -> Arc<Self> {
            *self.fallback.lock().unwrap() = Some(item);
            self
        }
    }

    impl CaptureBackend for ScriptedBackend {
        fn name(&self) -> &str {
            &self.name
        }

        fn grab(&self, _display: &DisplayGeometry, max_edge: u32) -> Result<Bgra, CaptureError> {
            let next = self.frames.lock().unwrap().pop_front();
            let raw = match next {
                Some(res) => res?,
                None => self
                    .fallback
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| Err(CaptureError::new("no more scripted frames")))?,
            };
            downscale_bgra(raw, max_edge)
        }
    }

    fn solid_bgra(w: u32, h: u32, b: u8, g: u8, r: u8) -> Bgra {
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&[b, g, r, 255]);
        }
        Bgra {
            width: w,
            height: h,
            data,
        }
    }

    fn sample_display() -> DisplayGeometry {
        DisplayGeometry {
            display_id: 1,
            x: 0.0,
            y: 0.0,
            width_pt: 1920.0,
            height_pt: 1080.0,
            scale: 1.0,
            is_main: true,
        }
    }

    #[test]
    fn capture_error_converts_cleanly_with_win_error() {
        let err = CaptureError::new("display 2 not shareable");
        assert_eq!(err.message(), "display 2 not shareable");
        assert_eq!(err.to_string(), "display 2 not shareable");

        let win: WinError = err.clone().into();
        assert!(win.to_string().contains("display 2 not shareable"));

        let back: CaptureError = WinError::Os("boom".into()).into();
        assert!(back.to_string().contains("boom"));
    }

    #[test]
    fn password_manager_bundle_ids_contains_expected_entries() {
        assert_eq!(PASSWORD_MANAGER_BUNDLE_IDS.len(), 13);
        assert!(is_password_manager_bundle_id("com.1password.1password"));
        assert!(is_password_manager_bundle_id("com.bitwarden.desktop"));
        assert!(is_password_manager_bundle_id("com.apple.SecurityAgent"));
        assert!(!is_password_manager_bundle_id("com.example.notepad"));
    }

    #[test]
    fn make_backend_enforces_windows_rules() {
        let b_auto = make_backend("auto", &[]).expect("auto should succeed");
        assert_eq!(b_auto.name(), "gdi");

        let b_mss = make_backend("mss", &[]).expect("mss should succeed");
        assert_eq!(b_mss.name(), "gdi");

        let b_gdi = make_backend("gdi", &[]).expect("gdi should succeed");
        assert_eq!(b_gdi.name(), "gdi");

        let sck_err = make_backend("sck", &[]).err().expect("sck must fail");
        assert!(sck_err.message().contains("macOS-only"));

        let sck_full_err = make_backend("screencapturekit", &[])
            .err()
            .expect("screencapturekit must fail");
        assert!(sck_full_err.message().contains("macOS-only"));

        let excl_err = make_backend("auto", &["com.1password.1password".into()])
            .err()
            .expect("exclude_bundle_ids must fail on Windows");
        assert!(excl_err.message().contains("--exclude-app requires macOS"));

        let unknown_err = make_backend("wayland", &[])
            .err()
            .expect("unknown backend must fail");
        assert!(unknown_err.message().contains("unknown capture backend"));
    }

    #[test]
    fn display_capture_rect_validates_bounds() {
        let ok = display_capture_rect(&sample_display()).expect("valid");
        assert_eq!(ok, (0, 0, 1920, 1080));

        let neg_origin = DisplayGeometry {
            x: -1920.0,
            y: -120.0,
            width_pt: 1920.0,
            height_pt: 1080.0,
            ..sample_display()
        };
        assert_eq!(
            display_capture_rect(&neg_origin).expect("negative origin valid"),
            (-1920, -120, 1920, 1080)
        );

        let zero_w = DisplayGeometry {
            width_pt: 0.0,
            ..sample_display()
        };
        assert!(display_capture_rect(&zero_w).is_err());

        let nan_x = DisplayGeometry {
            x: f64::NAN,
            ..sample_display()
        };
        assert!(display_capture_rect(&nan_x).is_err());
    }

    #[test]
    fn downscale_bgra_preserves_aspect_and_never_upscales() {
        let small = solid_bgra(64, 48, 10, 20, 30);
        let unchanged = downscale_bgra(small.clone(), 1280).expect("no-op");
        assert_eq!(unchanged, small);

        let big = solid_bgra(200, 100, 40, 80, 120);
        let scaled = downscale_bgra(big, 100).expect("downscale");
        assert_eq!((scaled.width, scaled.height), (100, 50));
        assert_eq!(&scaled.data[0..4], &[40, 80, 120, 255]);
        assert_eq!(&scaled.data[scaled.data.len() - 4..], &[40, 80, 120, 255]);
    }

    #[test]
    fn capture_once_gates_unchanged_frames_updates_verified_t_and_keeps_heartbeat() {
        let clock = FakeClock::new(1.0);
        let frame_a = solid_bgra(16, 16, 20, 20, 20);
        let frame_b = solid_bgra(16, 16, 200, 200, 200);
        let backend = ScriptedBackend::new(
            "test-backend",
            vec![
                Ok(frame_a.clone()), // t=1.0: first frame -> kept, changed=true
                Ok(frame_a.clone()), // t=1.2: identical -> skipped, updates verified_t
                Ok(frame_a.clone()), // t=3.5: heartbeat (>= 2.0s) -> kept, changed=false
                Ok(frame_b),         // t=3.7: changed -> kept, changed=true
            ],
        );

        let seen = Arc::new(AtomicUsize::new(0));
        let seen_cb = Arc::clone(&seen);

        let capturer = Capturer::builder(backend, sample_display(), clock.clone())
            .encoder(FakeEncoder::new())
            .gate(ChangeGate::new(1.5, 2.0))
            .jpeg_quality(75)
            .on_frame(Arc::new(move |_| {
                seen_cb.fetch_add(1, Ordering::AcqRel);
            }))
            .build();

        // 1. First frame kept.
        let f1 = capturer
            .capture_once()
            .expect("grab 1")
            .expect("first frame kept");
        assert!(f1.changed);
        assert_eq!(f1.t, 1.0);
        assert_eq!(f1.width, 16);
        assert_eq!(f1.height, 16);
        let m1 = f1.meta_snapshot();
        assert_eq!(m1.changed_rect, Some([0, 0, 16, 16]));
        assert_eq!(
            m1.extra.get("backend"),
            Some(&serde_json::json!("test-backend"))
        );
        assert!(m1.extra.contains_key("grab_ms"));
        assert!(m1.extra.contains_key("encode_ms"));

        // 2. Identical frame skipped, updates verified_t on newest kept frame.
        clock.set(1.2);
        let f2 = capturer.capture_once().expect("grab 2");
        assert!(f2.is_none());
        let newest_meta = capturer.ring().newest().unwrap().meta_snapshot();
        assert_eq!(
            newest_meta.extra.get("verified_t"),
            Some(&serde_json::json!(1.2))
        );

        // 3. Heartbeat elapsed -> kept with changed=false and no changed_rect.
        clock.set(3.5);
        let f3 = capturer
            .capture_once()
            .expect("grab 3")
            .expect("heartbeat kept");
        assert!(!f3.changed);
        assert_eq!(f3.meta_snapshot().changed_rect, None);

        // 4. Visual change -> kept with changed=true and changed_rect.
        clock.set(3.7);
        let f4 = capturer
            .capture_once()
            .expect("grab 4")
            .expect("changed frame kept");
        assert!(f4.changed);
        assert!(f4.diff > 100.0);
        assert_eq!(f4.meta_snapshot().changed_rect, Some([0, 0, 16, 16]));

        let stats = capturer.stats();
        assert_eq!(stats.grabs, 4);
        assert_eq!(stats.kept, 3);
        assert_eq!(stats.errors, 0);
        assert_eq!(seen.load(Ordering::Acquire), 3);
        assert_eq!(capturer.ring().len(), 3);
    }

    #[test]
    fn background_loop_triggers_on_capture_lost_only_after_first_frame() {
        // Case A: Error BEFORE first frame does not fire on_capture_lost; recovers on next frame.
        let clock = FakeClock::new(0.0);
        let frame_ok = solid_bgra(8, 8, 50, 50, 50);
        let backend = ScriptedBackend::new(
            "flaky",
            vec![
                Err(CaptureError::new("transient startup error")),
                Ok(frame_ok),
                Err(CaptureError::new("display disconnected")),
            ],
        )
        .with_fallback(Err(CaptureError::new("still disconnected")));

        let lost_count = Arc::new(AtomicUsize::new(0));
        let lost_cb = Arc::clone(&lost_count);
        let lost_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let lost_signal_cb = Arc::clone(&lost_signal);

        let capturer = Capturer::builder(backend, sample_display(), clock)
            .encoder(FakeEncoder::new())
            .fps(200.0)
            .on_capture_lost(Arc::new(move || {
                lost_cb.fetch_add(1, Ordering::AcqRel);
                let (lock, cvar) = &*lost_signal_cb;
                *lock.lock().unwrap() = true;
                cvar.notify_all();
            }))
            .build();

        capturer.start().expect("start");

        let (lock, cvar) = &*lost_signal;
        let guard = lock.lock().unwrap();
        let (guard, _) = cvar
            .wait_timeout_while(guard, Duration::from_secs(2), |done| !*done)
            .unwrap();
        assert!(*guard, "on_capture_lost should fire after first frame");
        drop(guard);

        capturer.stop();
        assert_eq!(lost_count.load(Ordering::Acquire), 1);
        assert_eq!(capturer.ring().len(), 1);
        let stats = capturer.stats();
        assert_eq!(stats.kept, 1);
        assert_eq!(stats.errors, 2);
        assert_eq!(
            capturer.last_error().as_deref(),
            Some("display disconnected")
        );
    }

    #[test]
    fn session_clock_advances_monotonically() {
        let clock = SessionClock::new();
        let t1 = clock.now();
        thread::sleep(Duration::from_millis(5));
        let t2 = clock.now();
        assert!(t2 >= t1);
        assert!(clock.wall(t2) >= clock.wall(t1));
    }

    #[test]
    fn config_period_clamps_non_positive_and_nan_fps() {
        let zero = CapturerConfig {
            fps: 0.0,
            ..Default::default()
        };
        assert_eq!(zero.period(), Duration::from_secs(10));

        let nan = CapturerConfig {
            fps: f64::NAN,
            ..Default::default()
        };
        assert_eq!(nan.period(), Duration::from_millis(250));
    }
}
