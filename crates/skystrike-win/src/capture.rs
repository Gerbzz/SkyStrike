use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use skystrike_core::patch::{PATCH_HEIGHT, PATCH_WIDTH, patch_matches};
use skystrike_core::{CapturedFrame, CoordinateSpace};

use crate::WinError;

/// Maximum single drift-patch edge length (px) accepted by [`capture_target_patch`].
pub const MAX_PATCH_EDGE_PX: u32 = 4096;
/// Maximum edge length (px) accepted for full-monitor / zoom GDI capture buffers.
const MAX_CAPTURE_EDGE_PX: u32 = 16_384;
/// Default vision frame maximum width (px), preserving aspect ratio.
pub const DEFAULT_VISION_MAX_WIDTH: u32 = MAX_CAPTURE_WIDTH_PX;
/// Default JPEG encoding quality `[1..=100]` for desktop vision frames and zoom crops.
pub const DEFAULT_VISION_JPEG_QUALITY: u8 = 80;
/// Default polling cadence (ms) for [`wait_for_visual_settle`].
pub const SETTLE_POLL_CADENCE_MS: u64 = 20;
/// Default quiet window (ms) after a visual reaction before declaring settled.
pub const DEFAULT_SETTLE_QUIET_MS: u64 = 90;
/// Minimum consecutive identical frames required after a reaction to count as visually quiet.
const MIN_QUIET_CONSECUTIVE_FRAMES: u32 = 2;
/// Short DXGI acquire timeout (ms) used on cold vision capture before falling back to GDI.
#[cfg(windows)]
const VISION_DXGI_COLD_TIMEOUT_MS: u32 = 4;

/// Screen-space rectangle in physical virtual desktop pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl CaptureRect {
    /// Creates a `width × height` rectangle centered around physical screen point `(cx, cy)`.
    pub fn centered_around(cx: i32, cy: i32, width: u32, height: u32) -> Self {
        Self {
            x: cx.saturating_sub((width / 2) as i32),
            y: cy.saturating_sub((height / 2) as i32),
            width,
            height,
        }
    }
}

/// Lightweight captured `BGRA8888` patch plus content hash for pre-click `patchMatches` visual
/// drift protection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchDigest {
    pub rect: CaptureRect,
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub hash: u64,
    /// True even if every masked pixel was already black.
    pub redacted: bool,
}

impl PatchDigest {
    /// Constructs a [`PatchDigest`] after validating `BGRA8888` byte length.
    pub fn from_bgra(rect: CaptureRect, bgra: Vec<u8>) -> Result<Self, WinError> {
        if rect.width == 0 || rect.height == 0 {
            return Err(WinError::Os("patch dimensions must be non-zero".into()));
        }
        let expected = (rect.width as usize)
            .saturating_mul(rect.height as usize)
            .saturating_mul(4);
        if bgra.len() != expected {
            return Err(WinError::Os(format!(
                "patch BGRA byte length mismatch: expected {expected}, got {}",
                bgra.len()
            )));
        }
        let hash = compute_patch_hash(&bgra);
        Ok(Self {
            rect,
            width: rect.width,
            height: rect.height,
            bgra,
            hash,
            redacted: false,
        })
    }

    /// Only unmasked patches may prove a match. A false result alone is
    /// insufficient evidence for an ExpectChange postcondition.
    pub fn matches_patch(&self, other: &Self) -> bool {
        if self.redacted
            || other.redacted
            || self.width == 0
            || self.height == 0
            || self.width != other.width
            || self.height != other.height
        {
            return false;
        }
        if self.hash == other.hash && self.bgra == other.bgra {
            return true;
        }
        patch_matches(
            &self.bgra,
            &other.bgra,
            self.width,
            self.height,
            (self.width / 2) as i32,
            (self.height / 2) as i32,
        )
    }
}

/// Deterministic 64-bit FNV-1a digest over raw `BGRA8888` patch bytes.
pub fn compute_patch_hash(bgra: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bgra {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fast 4-lane word-level 64-bit hash over visible RGB channels of a `BGRA8888` buffer.
/// Masks out the alpha byte of every pixel so GDI `BitBlt` captures need no alpha-fixup pass
/// while inspecting 100% of RGB bytes ~20-30x faster than byte-wise FNV-1a.
pub(crate) fn hash_bgra_rgb_fast(bgra: &[u8]) -> u64 {
    const RGB_MASK_U64: u64 = 0x00FF_FFFF_00FF_FFFF;
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;

    let mut h0 = K0 ^ (bgra.len() as u64);
    let mut h1 = K1;
    let mut h2 = K2;
    let mut h3 = K3;

    let (blocks, rem) = bgra.as_chunks::<32>();
    for blk in blocks {
        let words = blk.as_chunks::<8>().0;
        let w0 = u64::from_le_bytes(words[0]) & RGB_MASK_U64;
        let w1 = u64::from_le_bytes(words[1]) & RGB_MASK_U64;
        let w2 = u64::from_le_bytes(words[2]) & RGB_MASK_U64;
        let w3 = u64::from_le_bytes(words[3]) & RGB_MASK_U64;
        h0 = (h0 ^ w0).wrapping_mul(K1).rotate_left(27);
        h1 = (h1 ^ w1).wrapping_mul(K2).rotate_left(31);
        h2 = (h2 ^ w2).wrapping_mul(K3).rotate_left(29);
        h3 = (h3 ^ w3).wrapping_mul(K0).rotate_left(23);
    }

    for px in rem.as_chunks::<4>().0 {
        let rgb = u64::from(u32::from_le_bytes([px[0], px[1], px[2], 0]));
        h0 = (h0 ^ rgb).wrapping_mul(K1).rotate_left(27);
    }

    let mut h = h0 ^ h1.rotate_left(13) ^ h2.rotate_left(29) ^ h3.rotate_left(47);
    h ^= h >> 30;
    h = h.wrapping_mul(K1);
    h ^= h >> 27;
    h = h.wrapping_mul(K2);
    h ^ (h >> 31)
}

/// Extracts a sub-rectangle [`PatchDigest`] from an in-memory `BGRA8888` desktop frame when `rect`
/// lies completely inside `[frame_origin, frame_origin + (frame_w, frame_h))`.
pub fn extract_bgra_patch(
    frame_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    frame_origin: [i32; 2],
    rect: CaptureRect,
) -> Option<PatchDigest> {
    if rect.width == 0 || rect.height == 0 || frame_w == 0 || frame_h == 0 {
        return None;
    }
    let expected_frame = (frame_w as usize)
        .saturating_mul(frame_h as usize)
        .saturating_mul(4);
    if frame_bgra.len() < expected_frame {
        return None;
    }
    let rel_x = rect.x.checked_sub(frame_origin[0])?;
    let rel_y = rect.y.checked_sub(frame_origin[1])?;
    if rel_x < 0 || rel_y < 0 {
        return None;
    }
    let rx = rel_x as u32;
    let ry = rel_y as u32;
    if rx.checked_add(rect.width)? > frame_w || ry.checked_add(rect.height)? > frame_h {
        return None;
    }

    let src_stride = (frame_w as usize) * 4;
    let dst_stride = (rect.width as usize) * 4;
    let mut out = vec![0u8; dst_stride * (rect.height as usize)];
    for row in 0..(rect.height as usize) {
        let src_start = (ry as usize + row) * src_stride + (rx as usize) * 4;
        let dst_start = row * dst_stride;
        out[dst_start..dst_start + dst_stride]
            .copy_from_slice(&frame_bgra[src_start..src_start + dst_stride]);
    }
    PatchDigest::from_bgra(rect, out).ok()
}

/// Persistent top-down 32-bit GDI DIB section and reusable 24bpp BGR scratch buffer.
/// Eliminates repeated `CreateDIBSection` virtual-memory commits, kernel page faults,
/// and 15-33 MB `Vec` copies during desktop vision fallback and visual settle polling.
#[cfg(windows)]
struct GdiCaptureScratch {
    mem_dc: windows::Win32::Graphics::Gdi::HDC,
    dib: windows::Win32::Graphics::Gdi::HBITMAP,
    old_obj: windows::Win32::Graphics::Gdi::HGDIOBJ,
    bits: *mut u8,
    width: u32,
    height: u32,
    bgr_buf: Vec<u8>,
    tight_buf: Vec<u8>,
}

#[cfg(windows)]
unsafe impl Send for GdiCaptureScratch {}

#[cfg(any(windows, test))]
fn pack_strided_bgra_rows(
    src: &[u8],
    src_stride: usize,
    width: u32,
    height: u32,
    set_opaque_alpha: bool,
    dst: &mut Vec<u8>,
) {
    let dst_stride = (width as usize) * 4;
    let total_len = dst_stride * (height as usize);
    dst.clear();
    dst.reserve(total_len);
    if src_stride == dst_stride {
        dst.extend_from_slice(&src[..total_len]);
    } else {
        for row in 0..(height as usize) {
            let start = row * src_stride;
            dst.extend_from_slice(&src[start..start + dst_stride]);
        }
    }
    if set_opaque_alpha {
        for px in dst.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
}

#[cfg(windows)]
impl GdiCaptureScratch {
    fn new() -> Self {
        Self {
            mem_dc: windows::Win32::Graphics::Gdi::HDC::default(),
            dib: windows::Win32::Graphics::Gdi::HBITMAP::default(),
            old_obj: windows::Win32::Graphics::Gdi::HGDIOBJ::default(),
            bits: std::ptr::null_mut(),
            width: 0,
            height: 0,
            bgr_buf: Vec::new(),
            tight_buf: Vec::new(),
        }
    }

    fn release_dib(&mut self) {
        use windows::Win32::Graphics::Gdi::{DeleteObject, HBITMAP, HGDIOBJ, SelectObject};
        if !self.dib.is_invalid() {
            unsafe {
                if !self.mem_dc.is_invalid() && !self.old_obj.is_invalid() {
                    let _ = SelectObject(self.mem_dc, self.old_obj);
                }
                let _ = DeleteObject(HGDIOBJ(self.dib.0));
            }
            self.dib = HBITMAP::default();
            self.old_obj = HGDIOBJ::default();
            self.bits = std::ptr::null_mut();
            self.width = 0;
            self.height = 0;
        }
    }

    /// Captures `rect` into the persistent grow-only top-down 32-bit DIB without destroying a
    /// larger cached DIB (e.g. a full-monitor surface reused across `240×108` click patches and
    /// close-up zoom crops), passing `(dib_pixels, dib_stride_bytes, bgr_buf, tight_buf)` to `f`.
    fn capture_strided_with<T>(
        &mut self,
        rect: CaptureRect,
        include_layered: bool,
        f: impl FnOnce(&mut [u8], usize, &mut Vec<u8>, &mut Vec<u8>) -> Result<T, WinError>,
    ) -> Result<T, WinError> {
        use windows::Win32::Graphics::Gdi::{
            BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleDC,
            CreateDIBSection, DIB_RGB_COLORS, DeleteObject, GdiFlush, GetDC, HDC, HGDIOBJ,
            ROP_CODE, ReleaseDC, SRCCOPY, SelectObject,
        };

        struct ScreenDcGuard(HDC);
        impl Drop for ScreenDcGuard {
            fn drop(&mut self) {
                if !self.0.is_invalid() {
                    unsafe {
                        let _ = ReleaseDC(None, self.0);
                    }
                }
            }
        }

        if rect.width == 0 || rect.height == 0 {
            return Err(WinError::Os(
                "GDI capture requires non-zero width and height".into(),
            ));
        }
        if rect.width > MAX_CAPTURE_EDGE_PX || rect.height > MAX_CAPTURE_EDGE_PX {
            return Err(WinError::Os(format!(
                "GDI capture dimensions {}x{} exceed max {}px",
                rect.width, rect.height, MAX_CAPTURE_EDGE_PX
            )));
        }

        let w = rect.width as i32;
        let h = rect.height as i32;
        let rop = if include_layered {
            ROP_CODE(SRCCOPY.0 | CAPTUREBLT.0)
        } else {
            SRCCOPY
        };

        unsafe {
            let screen_dc = ScreenDcGuard(GetDC(None));
            if screen_dc.0.is_invalid() {
                return Err(WinError::Os("GetDC(None) failed".into()));
            }
            if self.mem_dc.is_invalid() {
                self.mem_dc = CreateCompatibleDC(Some(screen_dc.0));
                if self.mem_dc.is_invalid() {
                    return Err(WinError::Os("CreateCompatibleDC failed".into()));
                }
            }
            if self.dib.is_invalid()
                || self.bits.is_null()
                || self.width < rect.width
                || self.height < rect.height
            {
                let dib_w = self.width.max(rect.width);
                let dib_h = self.height.max(rect.height);
                self.release_dib();
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: dib_w as i32,
                        biHeight: -(dib_h as i32), // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
                let dib =
                    CreateDIBSection(Some(self.mem_dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
                        .map_err(|e| WinError::Os(format!("CreateDIBSection failed: {e}")))?;
                if dib.is_invalid() || bits.is_null() {
                    return Err(WinError::Os(
                        "CreateDIBSection returned invalid bitmap".into(),
                    ));
                }
                let old_obj = SelectObject(self.mem_dc, HGDIOBJ(dib.0));
                if old_obj.is_invalid() {
                    let _ = DeleteObject(HGDIOBJ(dib.0));
                    return Err(WinError::Os("Could not select the capture bitmap".into()));
                }
                self.dib = dib;
                self.old_obj = old_obj;
                self.bits = bits.cast::<u8>();
                self.width = dib_w;
                self.height = dib_h;
            }

            let blit_res = BitBlt(
                self.mem_dc,
                0,
                0,
                w,
                h,
                Some(screen_dc.0),
                rect.x,
                rect.y,
                rop,
            );
            let ok = blit_res.is_ok() && GdiFlush().as_bool();
            drop(screen_dc);
            if !ok {
                return Err(WinError::Os(format!(
                    "BitBlt ({}, {}, {}x{}) failed",
                    rect.x, rect.y, rect.width, rect.height
                )));
            }

            let dib_stride = (self.width as usize) * 4;
            let dib_bytes = dib_stride * (self.height as usize);
            let bgra = std::slice::from_raw_parts_mut(self.bits, dib_bytes);
            f(bgra, dib_stride, &mut self.bgr_buf, &mut self.tight_buf)
        }
    }

    fn capture_with<T>(
        &mut self,
        rect: CaptureRect,
        include_layered: bool,
        f: impl FnOnce(&mut [u8], &mut Vec<u8>) -> Result<T, WinError>,
    ) -> Result<T, WinError> {
        let dst_stride = (rect.width as usize) * 4;
        let byte_len = dst_stride * (rect.height as usize);
        self.capture_strided_with(
            rect,
            include_layered,
            |raw, dib_stride, bgr_buf, tight_buf| {
                if dib_stride == dst_stride {
                    f(&mut raw[..byte_len], bgr_buf)
                } else {
                    pack_strided_bgra_rows(
                        raw,
                        dib_stride,
                        rect.width,
                        rect.height,
                        false,
                        tight_buf,
                    );
                    f(&mut tight_buf[..byte_len], bgr_buf)
                }
            },
        )
    }
}

#[cfg(windows)]
impl Drop for GdiCaptureScratch {
    fn drop(&mut self) {
        self.release_dib();
        if !self.mem_dc.is_invalid() {
            unsafe {
                let _ = windows::Win32::Graphics::Gdi::DeleteDC(self.mem_dc);
            }
            self.mem_dc = windows::Win32::Graphics::Gdi::HDC::default();
        }
    }
}

#[cfg(windows)]
fn shared_gdi_scratch() -> &'static Mutex<GdiCaptureScratch> {
    static SHARED: OnceLock<Mutex<GdiCaptureScratch>> = OnceLock::new();
    SHARED.get_or_init(|| Mutex::new(GdiCaptureScratch::new()))
}

/// Captures a raw `BGRA8888` screen rectangle via Win32 GDI `BitBlt` into the persistent shared
/// top-down 32-bit DIB scratch buffer (eliminating per-click `CreateCompatibleDC`/`CreateDIBSection`).
/// When `include_layered` is `true`, uses `SRCCOPY | CAPTUREBLT` so layered Win11 windows/popups
/// are captured cleanly while still honoring `WDA_EXCLUDEFROMCAPTURE` on excluded overlays.
#[cfg(windows)]
fn capture_bgra_gdi(rect: CaptureRect, include_layered: bool) -> Result<Vec<u8>, WinError> {
    let mut gdi = shared_gdi_scratch()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    gdi.capture_strided_with(rect, include_layered, |bits, stride, _, _| {
        let mut buf = Vec::new();
        pack_strided_bgra_rows(bits, stride, rect.width, rect.height, true, &mut buf);
        Ok(buf)
    })
}

/// Captures a lightweight screen-space `BGRA8888` [`PatchDigest`] via Win32 GDI `BitBlt` into a
/// top-down 32-bit DIB section, redacting any overlapping visible password-manager windows.
/// Works reliably even on completely static desktops where DXGI returns `IdleSkipped`.
pub fn capture_target_patch(rect: CaptureRect) -> Result<PatchDigest, WinError> {
    if rect.width == 0 || rect.height == 0 {
        return Err(WinError::Os(
            "capture_target_patch requires non-zero width and height".into(),
        ));
    }
    if rect.width > MAX_PATCH_EDGE_PX || rect.height > MAX_PATCH_EDGE_PX {
        return Err(WinError::Os(format!(
            "capture_target_patch dimensions {}x{} exceed max {}px",
            rect.width, rect.height, MAX_PATCH_EDGE_PX
        )));
    }
    #[cfg(windows)]
    {
        let bgra = capture_bgra_gdi(rect, false)?;
        masked_patch(rect, bgra, visible_password_manager_rects_win())
    }
    #[cfg(not(windows))]
    {
        Err(WinError::Os("capture_target_patch requires Windows".into()))
    }
}

#[cfg(any(windows, test))]
fn masked_patch(
    rect: CaptureRect,
    mut bgra: Vec<u8>,
    inventory: Result<Vec<[i32; 4]>, String>,
) -> Result<PatchDigest, WinError> {
    let masks = inventory.map_err(WinError::PrivacyBlocked)?;
    let redacted = redact_region(&mut bgra, rect, &masks);
    let mut digest = PatchDigest::from_bgra(rect, bgra)?;
    digest.redacted = redacted;
    Ok(digest)
}

/// Captures a `size × size` `BGRA8888` patch centered around `(x, y)` for visual drift checks.
pub fn capture_frame_patch_around(x: i32, y: i32, size: u32) -> Result<Vec<u8>, WinError> {
    let rect = CaptureRect::centered_around(x, y, size, size);
    capture_target_patch(rect).map(|d| d.bgra)
}

/// Captures the canonical `240×108` (`PATCH_WIDTH × PATCH_HEIGHT`) drift-guard baseline patch
/// centered around click target `(x, y)`.
pub fn capture_click_drift_patch(x: i32, y: i32) -> Result<PatchDigest, WinError> {
    let rect = CaptureRect::centered_around(x, y, PATCH_WIDTH, PATCH_HEIGHT);
    capture_target_patch(rect)
}

/// Password-box inflation margin (+4 px) applied before JPEG encoding.
pub const PASSWORD_REDACT_PADDING_PX: i64 = 4;
/// Default DXGI acquire timeout (ms).
pub const DEFAULT_ACQUIRE_TIMEOUT_MS: u32 = 16;
/// Maximum capture output width (downscaled via fixed-point bilinear LUT).
pub const MAX_CAPTURE_WIDTH_PX: u32 = 1280;

/// Known Windows password-manager executables and Credential UI hosts redacted pre-JPEG.
pub const PASSWORD_MANAGER_IMAGES: &[&str] = &[
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "dashlane",
    "lastpass",
    "protonpass",
    "proton pass",
    "credentialuibroker",
];

/// Returns `true` when `exe_path` or `title` identifies a Windows password manager / Credential UI.
pub fn is_password_manager_window(exe_path: &str, title: &str) -> bool {
    let file = exe_path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_path)
        .trim()
        .to_ascii_lowercase();
    let stem = file.strip_suffix(".exe").unwrap_or(&file);
    if PASSWORD_MANAGER_IMAGES
        .iter()
        .any(|p| stem == *p || stem.contains(p))
    {
        return true;
    }
    let lower_title = title.trim().to_ascii_lowercase();
    stem == "explorer" && lower_title.contains("credential manager")
}

/// Blacks out (`#000000`) every `[left, top, right, bottom]` rectangle inflated by `+4 px` in a
/// `BGRA8888` frame buffer before any compression or network transmission.
pub fn redact_password_rects(bgra: &mut [u8], width: u32, height: u32, rects: &[[i32; 4]]) {
    redact_region(
        bgra,
        CaptureRect {
            x: 0,
            y: 0,
            width,
            height,
        },
        rects,
    );
}

/// Use the same padded intersection for blackout and for drift evidence.
fn redact_region(bgra: &mut [u8], region: CaptureRect, rects: &[[i32; 4]]) -> bool {
    let CaptureRect {
        x,
        y,
        width,
        height,
    } = region;
    if width == 0 || height == 0 || rects.is_empty() {
        return false;
    }
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if bgra.len() < expected {
        return false;
    }
    let w_i64 = width as i64;
    let h_i64 = height as i64;
    let row_bytes = (width as usize) * 4;
    const BLACK_PX: [u8; 4] = [0x00, 0x00, 0x00, 0xFF];

    let mut redacted = false;
    for rect in rects {
        if rect[0] >= rect[2] || rect[1] >= rect[3] {
            continue;
        }
        let x0 = (i64::from(rect[0]) - i64::from(x) - PASSWORD_REDACT_PADDING_PX).clamp(0, w_i64)
            as usize;
        let y0 = (i64::from(rect[1]) - i64::from(y) - PASSWORD_REDACT_PADDING_PX).clamp(0, h_i64)
            as usize;
        let x1 = (i64::from(rect[2]) - i64::from(x) + PASSWORD_REDACT_PADDING_PX).clamp(0, w_i64)
            as usize;
        let y1 = (i64::from(rect[3]) - i64::from(y) + PASSWORD_REDACT_PADDING_PX).clamp(0, h_i64)
            as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        redacted = true;
        for y in y0..y1 {
            let start = y * row_bytes + x0 * 4;
            let end = y * row_bytes + x1 * 4;
            for px in bgra[start..end].as_chunks_mut::<4>().0 {
                *px = BLACK_PX;
            }
        }
    }
    redacted
}

/// Pre-copy DXGI frame emission gate (`0 ms` idle skip when dirty_rects == 0 && move_rects == 0).
pub fn should_emit_frame(
    dirty_rects: &[[i32; 4]],
    move_rect_count: usize,
    force_emit: bool,
) -> bool {
    if force_emit || move_rect_count > 0 {
        return true;
    }
    dirty_rects.iter().any(|r| r[2] > r[0] && r[3] > r[1])
}

/// Returns `true` when `exe_path` identifies Windows Explorer, the only executable for which
/// [`is_password_manager_window`] inspects the window title (`"Credential Manager"`).
#[cfg(any(windows, test))]
pub(crate) fn exe_requires_title_for_password_check(exe_path: &str) -> bool {
    let file = exe_path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_path)
        .trim();
    file.eq_ignore_ascii_case("explorer") || file.eq_ignore_ascii_case("explorer.exe")
}

/// Fixed-point (`8.8`) bilinear BGRA downscaler reusing `out`'s heap capacity.
pub fn downscale_bgra_bilinear_into(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_width: u32,
    out: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width <= max_width || width == 0 || height == 0 || max_width == 0 || bgra.len() < expected {
        return None;
    }
    let dst_w = max_width;
    let dst_h = ((height as u64 * dst_w as u64) / width as u64).max(1) as u32;
    let src_stride = (width as usize) * 4;
    let dst_stride = (dst_w as usize) * 4;
    out.resize(dst_stride * (dst_h as usize), 0);

    // Exact 2x2 box fast-path (e.g. 2560x1440 -> 1280x720): mathematically identical to 8.8
    // bilinear at fx=0.5, fy=0.5 with zero multiplications and zero LUT allocation.
    if width == dst_w.saturating_mul(2) && height == dst_h.saturating_mul(2) {
        for dy in 0..(dst_h as usize) {
            let row0 = &bgra[(dy * 2) * src_stride..(dy * 2 + 1) * src_stride];
            let row1 = &bgra[(dy * 2 + 1) * src_stride..(dy * 2 + 2) * src_stride];
            let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];
            for ((p0, p1), dst) in row0
                .as_chunks::<8>()
                .0
                .iter()
                .zip(row1.as_chunks::<8>().0.iter())
                .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
            {
                dst[0] = ((u32::from(p0[0])
                    + u32::from(p0[4])
                    + u32::from(p1[0])
                    + u32::from(p1[4])
                    + 2)
                    >> 2) as u8;
                dst[1] = ((u32::from(p0[1])
                    + u32::from(p0[5])
                    + u32::from(p1[1])
                    + u32::from(p1[5])
                    + 2)
                    >> 2) as u8;
                dst[2] = ((u32::from(p0[2])
                    + u32::from(p0[6])
                    + u32::from(p1[2])
                    + u32::from(p1[6])
                    + 2)
                    >> 2) as u8;
                dst[3] = ((u32::from(p0[3])
                    + u32::from(p0[7])
                    + u32::from(p1[3])
                    + u32::from(p1[7])
                    + 2)
                    >> 2) as u8;
            }
        }
        return Some((dst_w, dst_h));
    }

    const FP_SHIFT: u32 = 8;
    const FP_ONE: u64 = 1 << FP_SHIFT;
    const FP_ONE_U32: u32 = 1 << FP_SHIFT;
    const FP_HALF: u64 = FP_ONE / 2;
    const FP_HALF_SQ: u32 = 1 << (FP_SHIFT * 2 - 1);

    let max_src_x_fp = ((width - 1) as u64) << FP_SHIFT;
    let max_src_y_fp = ((height - 1) as u64) << FP_SHIFT;

    let mut x_lut: Vec<(usize, usize, u32)> = Vec::with_capacity(dst_w as usize);
    for dx in 0..dst_w {
        let num = (2 * dx as u64 + 1) * (width as u64) * FP_HALF;
        let src_x_fp = (num / dst_w as u64)
            .saturating_sub(FP_HALF)
            .min(max_src_x_fp);
        let x0 = (src_x_fp >> FP_SHIFT) as usize;
        let x1 = (x0 + 1).min(width as usize - 1);
        let fx = (src_x_fp & (FP_ONE - 1)) as u32;
        x_lut.push((x0 * 4, x1 * 4, fx));
    }

    for dy in 0..(dst_h as usize) {
        let num = (2 * dy as u64 + 1) * (height as u64) * FP_HALF;
        let src_y_fp = (num / dst_h as u64)
            .saturating_sub(FP_HALF)
            .min(max_src_y_fp);
        let y0 = (src_y_fp >> FP_SHIFT) as usize;
        let y1 = (y0 + 1).min(height as usize - 1);
        let fy = (src_y_fp & (FP_ONE - 1)) as u32;
        let inv_fy = FP_ONE_U32 - fy;

        let row0 = &bgra[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &bgra[y1 * src_stride..(y1 + 1) * src_stride];
        let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];

        for (&(x0_off, x1_off, fx), dst) in
            x_lut.iter().zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
        {
            let inv_fx = FP_ONE_U32 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;
            let p00 = &row0[x0_off..x0_off + 4];
            let p10 = &row0[x1_off..x1_off + 4];
            let p01 = &row1[x0_off..x0_off + 4];
            let p11 = &row1[x1_off..x1_off + 4];
            for c in 0..4 {
                let v = u32::from(p00[c]) * w00
                    + u32::from(p10[c]) * w10
                    + u32::from(p01[c]) * w01
                    + u32::from(p11[c]) * w11;
                dst[c] = ((v + FP_HALF_SQ) >> (FP_SHIFT * 2)) as u8;
            }
        }
    }
    Some((dst_w, dst_h))
}

/// Converts packed `BGRA8888` pixels directly into packed `BGR888` bytes inside `bgr_out`,
/// reusing `bgr_out`'s heap capacity with zero `Vec::push` branching.
pub(crate) fn bgra_to_bgr_into(
    bgra: &[u8],
    width: u32,
    height: u32,
    bgr_out: &mut Vec<u8>,
) -> bool {
    let Some(px_count) = (width as usize).checked_mul(height as usize) else {
        return false;
    };
    let Some(expected_bgra) = px_count.checked_mul(4) else {
        return false;
    };
    let Some(dst_len) = px_count.checked_mul(3) else {
        return false;
    };
    if width == 0 || height == 0 || bgra.len() < expected_bgra {
        return false;
    }
    bgr_out.resize(dst_len, 0);
    for (src, dst) in bgra[..expected_bgra]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(bgr_out.as_chunks_mut::<3>().0.iter_mut())
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    true
}

/// Fused aspect-preserving BGRA -> 24bpp BGR downscaler writing directly into `bgr_out` with
/// zero intermediate 32bpp `scaled_buf` allocation or alpha work:
/// - Exact `2×2` box average for 1440p (`2560×1440 -> 1280×720`)
/// - Exact `3×3` box average for 4K (`3840×2160 -> 1280×720`), preserving thin 1px UI text
/// - Area box average for ratios `> 2×` (5K / ultrawide), eliminating point-sampling aliasing
/// - Fixed-point `8.8` bilinear for ratios in `(1×, 2×]` (e.g. 1080p `1920×1080 -> 1280×720`)
pub(crate) fn downscale_bgra_to_bgr_into(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_width: u32,
    bgr_out: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width <= max_width || width == 0 || height == 0 || max_width == 0 || bgra.len() < expected {
        return None;
    }
    let dst_w = max_width;
    let dst_h = ((u64::from(height) * u64::from(dst_w)) / u64::from(width)).max(1) as u32;
    let src_stride = (width as usize) * 4;
    let dst_stride = (dst_w as usize) * 3;
    let dst_len = dst_stride.checked_mul(dst_h as usize)?;
    bgr_out.resize(dst_len, 0);

    // Fast-path A: Exact 2x2 box (e.g. 2560x1440 -> 1280x720).
    if width == dst_w.saturating_mul(2) && height == dst_h.saturating_mul(2) {
        for dy in 0..(dst_h as usize) {
            let row0 = &bgra[(dy * 2) * src_stride..(dy * 2 + 1) * src_stride];
            let row1 = &bgra[(dy * 2 + 1) * src_stride..(dy * 2 + 2) * src_stride];
            let dst_row = &mut bgr_out[dy * dst_stride..(dy + 1) * dst_stride];
            for ((p0, p1), dst) in row0
                .as_chunks::<8>()
                .0
                .iter()
                .zip(row1.as_chunks::<8>().0.iter())
                .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
            {
                dst[0] = ((u32::from(p0[0])
                    + u32::from(p0[4])
                    + u32::from(p1[0])
                    + u32::from(p1[4])
                    + 2)
                    >> 2) as u8;
                dst[1] = ((u32::from(p0[1])
                    + u32::from(p0[5])
                    + u32::from(p1[1])
                    + u32::from(p1[5])
                    + 2)
                    >> 2) as u8;
                dst[2] = ((u32::from(p0[2])
                    + u32::from(p0[6])
                    + u32::from(p1[2])
                    + u32::from(p1[6])
                    + 2)
                    >> 2) as u8;
            }
        }
        return Some((dst_w, dst_h));
    }

    // Fast-path B: Exact 3x3 box (e.g. 4K 3840x2160 -> 1280x720) — keeps 1px UI text crisp.
    if width == dst_w.saturating_mul(3) && height == dst_h.saturating_mul(3) {
        for dy in 0..(dst_h as usize) {
            let sy = dy * 3;
            let row0 = &bgra[sy * src_stride..(sy + 1) * src_stride];
            let row1 = &bgra[(sy + 1) * src_stride..(sy + 2) * src_stride];
            let row2 = &bgra[(sy + 2) * src_stride..(sy + 3) * src_stride];
            let dst_row = &mut bgr_out[dy * dst_stride..(dy + 1) * dst_stride];
            for (((p0, p1), p2), dst) in row0
                .as_chunks::<12>()
                .0
                .iter()
                .zip(row1.as_chunks::<12>().0.iter())
                .zip(row2.as_chunks::<12>().0.iter())
                .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
            {
                let b = u32::from(p0[0])
                    + u32::from(p0[4])
                    + u32::from(p0[8])
                    + u32::from(p1[0])
                    + u32::from(p1[4])
                    + u32::from(p1[8])
                    + u32::from(p2[0])
                    + u32::from(p2[4])
                    + u32::from(p2[8]);
                let g = u32::from(p0[1])
                    + u32::from(p0[5])
                    + u32::from(p0[9])
                    + u32::from(p1[1])
                    + u32::from(p1[5])
                    + u32::from(p1[9])
                    + u32::from(p2[1])
                    + u32::from(p2[5])
                    + u32::from(p2[9]);
                let r = u32::from(p0[2])
                    + u32::from(p0[6])
                    + u32::from(p0[10])
                    + u32::from(p1[2])
                    + u32::from(p1[6])
                    + u32::from(p1[10])
                    + u32::from(p2[2])
                    + u32::from(p2[6])
                    + u32::from(p2[10]);
                dst[0] = ((b + 4) / 9) as u8;
                dst[1] = ((g + 4) / 9) as u8;
                dst[2] = ((r + 4) / 9) as u8;
            }
        }
        return Some((dst_w, dst_h));
    }

    // Fast-path C: Area box downscale for >2x reduction (e.g. 5K, 3440x1440 ultrawide)
    // so every source pixel contributes and thin UI strokes never alias away.
    if width > dst_w.saturating_mul(2) {
        let mut x_ranges: Vec<(usize, usize)> = Vec::with_capacity(dst_w as usize);
        for dx in 0..(dst_w as usize) {
            let x0 = (dx * width as usize) / dst_w as usize;
            let x1 = (((dx + 1) * width as usize) / dst_w as usize)
                .max(x0 + 1)
                .min(width as usize);
            x_ranges.push((x0, x1));
        }
        for dy in 0..(dst_h as usize) {
            let y0 = (dy * height as usize) / dst_h as usize;
            let y1 = (((dy + 1) * height as usize) / dst_h as usize)
                .max(y0 + 1)
                .min(height as usize);
            let y_count = (y1 - y0) as u64;
            let dst_row = &mut bgr_out[dy * dst_stride..(dy + 1) * dst_stride];
            for (&(x0, x1), dst) in x_ranges
                .iter()
                .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
            {
                let mut b = 0u64;
                let mut g = 0u64;
                let mut r = 0u64;
                for sy in y0..y1 {
                    let row = &bgra[sy * src_stride + x0 * 4..sy * src_stride + x1 * 4];
                    for px in row.as_chunks::<4>().0 {
                        b += u64::from(px[0]);
                        g += u64::from(px[1]);
                        r += u64::from(px[2]);
                    }
                }
                let count = y_count * (x1 - x0) as u64;
                let half = count / 2;
                dst[0] = ((b + half) / count) as u8;
                dst[1] = ((g + half) / count) as u8;
                dst[2] = ((r + half) / count) as u8;
            }
        }
        return Some((dst_w, dst_h));
    }

    // Fast-path D: Fused 8.8 fixed-point bilinear BGRA -> BGR for (1x, 2x] ratios (e.g. 1080p).
    const FP_SHIFT: u32 = 8;
    const FP_ONE: u64 = 1 << FP_SHIFT;
    const FP_ONE_U32: u32 = 1 << FP_SHIFT;
    const FP_HALF: u64 = FP_ONE / 2;
    const FP_HALF_SQ: u32 = 1 << (FP_SHIFT * 2 - 1);

    let max_src_x_fp = ((width - 1) as u64) << FP_SHIFT;
    let max_src_y_fp = ((height - 1) as u64) << FP_SHIFT;

    let mut x_lut: Vec<(usize, usize, u32)> = Vec::with_capacity(dst_w as usize);
    for dx in 0..dst_w {
        let num = (2 * dx as u64 + 1) * (width as u64) * FP_HALF;
        let src_x_fp = (num / dst_w as u64)
            .saturating_sub(FP_HALF)
            .min(max_src_x_fp);
        let x0 = (src_x_fp >> FP_SHIFT) as usize;
        let x1 = (x0 + 1).min(width as usize - 1);
        let fx = (src_x_fp & (FP_ONE - 1)) as u32;
        x_lut.push((x0 * 4, x1 * 4, fx));
    }

    for dy in 0..(dst_h as usize) {
        let num = (2 * dy as u64 + 1) * (height as u64) * FP_HALF;
        let src_y_fp = (num / dst_h as u64)
            .saturating_sub(FP_HALF)
            .min(max_src_y_fp);
        let y0 = (src_y_fp >> FP_SHIFT) as usize;
        let y1 = (y0 + 1).min(height as usize - 1);
        let fy = (src_y_fp & (FP_ONE - 1)) as u32;
        let inv_fy = FP_ONE_U32 - fy;

        let row0 = &bgra[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &bgra[y1 * src_stride..(y1 + 1) * src_stride];
        let dst_row = &mut bgr_out[dy * dst_stride..(dy + 1) * dst_stride];

        for (&(x0_off, x1_off, fx), dst) in
            x_lut.iter().zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
        {
            let inv_fx = FP_ONE_U32 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;
            let p00 = &row0[x0_off..x0_off + 3];
            let p10 = &row0[x1_off..x1_off + 3];
            let p01 = &row1[x0_off..x0_off + 3];
            let p11 = &row1[x1_off..x1_off + 3];
            dst[0] = ((u32::from(p00[0]) * w00
                + u32::from(p10[0]) * w10
                + u32::from(p01[0]) * w01
                + u32::from(p11[0]) * w11
                + FP_HALF_SQ)
                >> (FP_SHIFT * 2)) as u8;
            dst[1] = ((u32::from(p00[1]) * w00
                + u32::from(p10[1]) * w10
                + u32::from(p01[1]) * w01
                + u32::from(p11[1]) * w11
                + FP_HALF_SQ)
                >> (FP_SHIFT * 2)) as u8;
            dst[2] = ((u32::from(p00[2]) * w00
                + u32::from(p10[2]) * w10
                + u32::from(p01[2]) * w01
                + u32::from(p11[2]) * w11
                + FP_HALF_SQ)
                >> (FP_SHIFT * 2)) as u8;
        }
    }
    Some((dst_w, dst_h))
}

/// Prepares packed 24bpp BGR pixels in `bgr_out` for JPEG encoding, fusing downscale +
/// channel strip into one pass whenever `max_width` requires shrinking.
pub(crate) fn prepare_bgr_for_jpeg(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_width: Option<u32>,
    bgr_out: &mut Vec<u8>,
) -> Result<(u32, u32), String> {
    if let Some(mw) = max_width
        && let Some((out_w, out_h)) = downscale_bgra_to_bgr_into(bgra, width, height, mw, bgr_out)
    {
        return Ok((out_w, out_h));
    }
    if !bgra_to_bgr_into(bgra, width, height, bgr_out) {
        return Err("Invalid BGRA dimensions or buffer length for JPEG encoding".into());
    }
    Ok((width, height))
}

/// Applies `WDA_EXCLUDEFROMCAPTURE` and verifies via `GetWindowDisplayAffinity` readback that
/// Windows honors self-capture exclusion (catching virtual/RDP adapters that silently ignore it).
pub fn apply_and_verify_capture_exclusion(hwnd_raw: isize) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowDisplayAffinity, SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
        };
        if hwnd_raw == 0 {
            return false;
        }
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        unsafe {
            if SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE).is_err() {
                return false;
            }
            let mut actual = 0u32;
            if GetWindowDisplayAffinity(hwnd, &mut actual).is_err() {
                return false;
            }
            actual == WDA_EXCLUDEFROMCAPTURE.0
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
        false
    }
}

/// Full-desktop vision frame paired with its physical Win32 monitor bounds
/// (`[left, top, right, bottom]`) so normalized `[0..=1000]` coordinates map
/// cleanly back to exact physical screen pixels on multi-monitor setups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopVisionCapture {
    pub frame: CapturedFrame,
    pub monitor_rect: [i32; 4],
}

impl DesktopVisionCapture {
    /// Physical `(width, height)` in pixels of the captured monitor.
    pub fn monitor_size(&self) -> (u32, u32) {
        monitor_rect_size(self.monitor_rect)
    }

    /// Maps normalized `[0..=1000]` coordinates to exact physical Win32 screen pixels
    /// inside `self.monitor_rect` (clamped so `1000` stays on the last pixel of this monitor).
    pub fn map_norm1000_to_screen(&self, x_norm: i32, y_norm: i32) -> (i32, i32) {
        map_norm1000_to_monitor_rect(self.monitor_rect, x_norm, y_norm)
    }

    /// Maps downscaled JPEG frame pixel coordinates `(frame_x, frame_y)` back to exact
    /// physical Win32 screen pixels inside `self.monitor_rect`.
    pub fn map_frame_px_to_screen(&self, frame_x: i32, frame_y: i32) -> (i32, i32) {
        map_frame_px_to_monitor_rect(
            self.monitor_rect,
            self.frame.width,
            self.frame.height,
            frame_x,
            frame_y,
        )
    }

    /// Converts an OpenSky-style normalized `[0..=1000]` zoom rectangle `(x, y, w, h)`
    /// into a physical [`CaptureRect`] strictly inside `self.monitor_rect`.
    pub fn map_norm1000_zoom_box(
        &self,
        x_norm: i32,
        y_norm: i32,
        w_norm: u32,
        h_norm: u32,
    ) -> CaptureRect {
        map_norm1000_box_to_monitor_rect(self.monitor_rect, x_norm, y_norm, w_norm, h_norm)
    }
}

/// Returns `(width, height)` for `[left, top, right, bottom]`, clamping degenerate rects to `>= 1`.
fn monitor_rect_size(monitor_rect: [i32; 4]) -> (u32, u32) {
    let w = (i64::from(monitor_rect[2]) - i64::from(monitor_rect[0])).max(1) as u32;
    let h = (i64::from(monitor_rect[3]) - i64::from(monitor_rect[1])).max(1) as u32;
    (w, h)
}

/// Maps normalized `[0..=1000]` coordinates into physical Win32 screen pixels inside `monitor_rect`.
pub fn map_norm1000_to_monitor_rect(
    monitor_rect: [i32; 4],
    x_norm: i32,
    y_norm: i32,
) -> (i32, i32) {
    let (w, h) = monitor_rect_size(monitor_rect);
    let (dx, dy) =
        CoordinateSpace::Norm1000.to_pixels(x_norm.clamp(0, 1000), y_norm.clamp(0, 1000), w, h);
    (
        monitor_rect[0].saturating_add(dx),
        monitor_rect[1].saturating_add(dy),
    )
}

/// Maps pixel coordinates from a downscaled frame `(frame_w, frame_h)` back to physical screen
/// pixels inside `monitor_rect`.
pub fn map_frame_px_to_monitor_rect(
    monitor_rect: [i32; 4],
    frame_w: u32,
    frame_h: u32,
    frame_x: i32,
    frame_y: i32,
) -> (i32, i32) {
    let (mon_w, mon_h) = monitor_rect_size(monitor_rect);
    let fw = i64::from(frame_w.max(1));
    let fh = i64::from(frame_h.max(1));
    let fx = i64::from(frame_x).clamp(0, fw - 1);
    let fy = i64::from(frame_y).clamp(0, fh - 1);
    let dx = ((fx * i64::from(mon_w) + fw / 2) / fw).clamp(0, i64::from(mon_w) - 1) as i32;
    let dy = ((fy * i64::from(mon_h) + fh / 2) / fh).clamp(0, i64::from(mon_h) - 1) as i32;
    (
        monitor_rect[0].saturating_add(dx),
        monitor_rect[1].saturating_add(dy),
    )
}

/// Maps an OpenSky-style normalized `[0..=1000]` crop box into physical pixels inside `monitor_rect`.
pub fn map_norm1000_box_to_monitor_rect(
    monitor_rect: [i32; 4],
    x_norm: i32,
    y_norm: i32,
    w_norm: u32,
    h_norm: u32,
) -> CaptureRect {
    let (mon_w, mon_h) = monitor_rect_size(monitor_rect);
    let xn = x_norm.clamp(0, 999);
    let yn = y_norm.clamp(0, 999);
    let wn = w_norm.clamp(1, (1000 - xn) as u32);
    let hn = h_norm.clamp(1, (1000 - yn) as u32);
    let (left, top) = map_norm1000_to_monitor_rect(monitor_rect, xn, yn);
    let crop_w = (((u64::from(wn) * u64::from(mon_w)) + 500) / 1000)
        .max(1)
        .min(u64::from(mon_w)) as u32;
    let crop_h = (((u64::from(hn) * u64::from(mon_h)) + 500) / 1000)
        .max(1)
        .min(u64::from(mon_h)) as u32;
    clamp_zoom_crop_rect(monitor_rect, left, top, crop_w, crop_h).unwrap_or(CaptureRect {
        x: monitor_rect[0],
        y: monitor_rect[1],
        width: mon_w,
        height: mon_h,
    })
}

/// Clamps a physical close-up zoom crop `(x, y, w, h)` strictly inside `monitor_rect` while
/// preserving its requested size whenever possible.
pub fn clamp_zoom_crop_rect(
    monitor_rect: [i32; 4],
    x: i32,
    y: i32,
    w: u32,
    h: u32,
) -> Result<CaptureRect, WinError> {
    if monitor_rect[2] <= monitor_rect[0] || monitor_rect[3] <= monitor_rect[1] {
        return Err(WinError::Os(format!(
            "invalid monitor_rect: {monitor_rect:?}"
        )));
    }
    if w == 0 || h == 0 {
        return Err(WinError::Os(
            "capture_zoom_crop requires non-zero width and height".into(),
        ));
    }
    let mon_left = i64::from(monitor_rect[0]);
    let mon_top = i64::from(monitor_rect[1]);
    let mon_right = i64::from(monitor_rect[2]);
    let mon_bottom = i64::from(monitor_rect[3]);
    let mon_w = (mon_right - mon_left) as u32;
    let mon_h = (mon_bottom - mon_top) as u32;

    let crop_w = w.min(mon_w).max(1);
    let crop_h = h.min(mon_h).max(1);
    let crop_x = i64::from(x).clamp(mon_left, mon_right - i64::from(crop_w)) as i32;
    let crop_y = i64::from(y).clamp(mon_top, mon_bottom - i64::from(crop_h)) as i32;

    Ok(CaptureRect {
        x: crop_x,
        y: crop_y,
        width: crop_w,
        height: crop_h,
    })
}

/// Returns `true` when every pixel in `bgra` has `B == 0 && G == 0 && R == 0` (or buffer is empty),
/// used to catch hybrid-GPU DXGI black-frame failures and trigger GDI `BitBlt` fallback.
pub fn is_all_black_bgra(bgra: &[u8]) -> bool {
    const RGB_MASK_U64: u64 = 0x00FF_FFFF_00FF_FFFF;
    if bgra.len() < 4 {
        return true;
    }
    let (pairs, rem) = bgra.as_chunks::<8>();
    if pairs
        .iter()
        .any(|w| (u64::from_le_bytes(*w) & RGB_MASK_U64) != 0)
    {
        return false;
    }
    !rem.as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
}

/// Resolves the effective desktop vision width cap so 1440p/4K displays always downscale
/// cleanly to `<= MAX_CAPTURE_WIDTH_PX` (`1280px`) and never emit oversized raw JPEGs.
pub(crate) fn clamp_vision_max_width(max_width: u32) -> u32 {
    if max_width == 0 {
        DEFAULT_VISION_MAX_WIDTH
    } else {
        max_width.min(MAX_CAPTURE_WIDTH_PX)
    }
}

/// Computes the downscaled dimensions `(out_w, out_h)` for `(width, height)` under `max_width`
/// matching [`downscale_bgra_bilinear_into`].
pub fn compute_scaled_dimensions(width: u32, height: u32, max_width: u32) -> (u32, u32) {
    let effective_max = if max_width == 0 {
        DEFAULT_VISION_MAX_WIDTH
    } else {
        max_width
    };
    if width <= effective_max || width == 0 || height == 0 {
        (width, height)
    } else {
        let dst_w = effective_max;
        let dst_h = ((u64::from(height) * u64::from(dst_w)) / u64::from(width)).max(1) as u32;
        (dst_w, dst_h)
    }
}

#[cfg(windows)]
fn shared_dxgi_capturer() -> &'static Mutex<DxgiScreenCapture> {
    static SHARED: OnceLock<Mutex<DxgiScreenCapture>> = OnceLock::new();
    SHARED.get_or_init(|| Mutex::new(DxgiScreenCapture::new(0)))
}

/// Compact `64×36` grayscale luminance fingerprint for `<0.05 ms` objective screen-change and
/// changed-region (`0..=1000` bbox) verification across multi-step agent rounds.
pub const VISION_FP_W: usize = 64;
pub const VISION_FP_H: usize = 36;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionFingerprint {
    pub luma: [u8; VISION_FP_W * VISION_FP_H],
}

/// Objective visual diff between two [`VisionFingerprint`] snapshots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionDiffReport {
    /// Percentage (`0.0..=100.0`) of grid cells whose luminance changed by more than threshold.
    pub diff_pct: f32,
    /// Tight `[x1, y1, x2, y2]` bounding box in `0..=1000` normalized coordinates covering all
    /// changed cells, or `None` when frames are visually identical.
    pub changed_bbox_norm: Option<[i32; 4]>,
}

impl VisionFingerprint {
    /// Downsamples a raw `BGRA8888` monitor buffer into a `64×36` luminance grid in `<0.05 ms`.
    pub fn from_bgra(bgra: &[u8], width: u32, height: u32) -> Option<Self> {
        let w = width as usize;
        let h = height as usize;
        let expected = w.checked_mul(h)?.checked_mul(4)?;
        if w == 0 || h == 0 || bgra.len() < expected {
            return None;
        }
        let mut luma = [0u8; VISION_FP_W * VISION_FP_H];
        for gy in 0..VISION_FP_H {
            let sy = ((gy * 2 + 1) * h) / (VISION_FP_H * 2);
            let sy = sy.min(h - 1);
            let row_off = sy * w * 4;
            for gx in 0..VISION_FP_W {
                let sx = ((gx * 2 + 1) * w) / (VISION_FP_W * 2);
                let sx = sx.min(w - 1);
                let idx = row_off + sx * 4;
                let b = u32::from(bgra[idx]);
                let g = u32::from(bgra[idx + 1]);
                let r = u32::from(bgra[idx + 2]);
                luma[gy * VISION_FP_W + gx] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            }
        }
        Some(Self { luma })
    }

    /// Compares `self` against `other` and returns the changed cell percentage plus the exact
    /// `[x1, y1, x2, y2]` bounding box in `0..=1000` normalized coordinates.
    pub fn diff(&self, other: &Self) -> VisionDiffReport {
        const LUMA_THRESHOLD: u8 = 8;
        let mut changed = 0usize;
        let mut min_x = VISION_FP_W;
        let mut min_y = VISION_FP_H;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        for gy in 0..VISION_FP_H {
            let row = gy * VISION_FP_W;
            for gx in 0..VISION_FP_W {
                let a = self.luma[row + gx];
                let b = other.luma[row + gx];
                if a.abs_diff(b) > LUMA_THRESHOLD {
                    changed += 1;
                    min_x = min_x.min(gx);
                    min_y = min_y.min(gy);
                    max_x = max_x.max(gx);
                    max_y = max_y.max(gy);
                }
            }
        }
        let total = (VISION_FP_W * VISION_FP_H) as f32;
        let diff_pct = (changed as f32 / total) * 100.0;
        let changed_bbox_norm = (changed > 0).then(|| {
            let x1 = ((min_x * 1000) / VISION_FP_W).min(1000) as i32;
            let y1 = ((min_y * 1000) / VISION_FP_H).min(1000) as i32;
            let x2 = (((max_x + 1) * 1000) / VISION_FP_W).min(1000) as i32;
            let y2 = (((max_y + 1) * 1000) / VISION_FP_H).min(1000) as i32;
            [x1, y1, x2.max(x1), y2.max(y1)]
        });
        VisionDiffReport {
            diff_pct,
            changed_bbox_norm,
        }
    }
}

/// Captures the active/primary monitor into a redacted, aspect-preserving downscaled JPEG frame
/// together with its exact physical Win32 `monitor_rect`.
///
/// Tries [`DxgiScreenCapture`] first when the active monitor matches DXGI output 0 (reusing
/// persistent buffers with zero full-frame clones), and instantly falls back to Win32 GDI
/// `BitBlt` (`SRCCOPY | CAPTUREBLT`) via a persistent DIB scratch section on any DXGI init error,
/// timeout, `DXGI_ERROR_ACCESS_LOST`, multi-monitor mismatch, or hybrid-GPU black-frame failure.
pub fn capture_desktop_vision(
    max_width: u32,
    jpeg_quality: u8,
) -> Result<DesktopVisionCapture, WinError> {
    capture_desktop_vision_for_window(None, max_width, jpeg_quality)
}

/// Captures the monitor containing `target_hwnd` (falling back to cursor/primary monitor) into
/// a redacted, aspect-preserving downscaled JPEG frame paired with its monitor bounds.
pub fn capture_desktop_vision_for_window(
    target_hwnd: Option<isize>,
    max_width: u32,
    jpeg_quality: u8,
) -> Result<DesktopVisionCapture, WinError> {
    let monitor_rect = crate::input::monitor_rect_for_window(target_hwnd);
    capture_desktop_vision_for_rect(monitor_rect, max_width, jpeg_quality)
}

/// Captures the exact physical display `monitor_rect` into a redacted JPEG frame.
pub fn capture_desktop_vision_for_rect(
    monitor_rect: [i32; 4],
    max_width: u32,
    jpeg_quality: u8,
) -> Result<DesktopVisionCapture, WinError> {
    capture_desktop_vision_with_fingerprint(monitor_rect, max_width, jpeg_quality)
        .map(|(cap, _)| cap)
}

/// Captures the exact physical display `monitor_rect` into a redacted JPEG frame paired with a
/// `<0.05 ms` `64×36` [`VisionFingerprint`] for objective pixel-diff and changed-region tracking.
pub fn capture_desktop_vision_with_fingerprint(
    monitor_rect: [i32; 4],
    max_width: u32,
    jpeg_quality: u8,
) -> Result<(DesktopVisionCapture, Option<VisionFingerprint>), WinError> {
    #[cfg(windows)]
    {
        let (mon_w, mon_h) = monitor_rect_size(monitor_rect);
        let region = CaptureRect {
            x: monitor_rect[0],
            y: monitor_rect[1],
            width: mon_w,
            height: mon_h,
        };
        let effective_max_w = clamp_vision_max_width(max_width);
        let effective_quality = if jpeg_quality == 0 {
            DEFAULT_VISION_JPEG_QUALITY
        } else {
            jpeg_quality.clamp(1, 100)
        };

        if let Ok(mut dxgi) = shared_dxgi_capturer().lock() {
            match dxgi.capture_vision_jpeg_for_monitor(
                monitor_rect,
                effective_max_w,
                effective_quality,
            ) {
                Ok(Some((out_w, out_h, jpeg_bytes))) => {
                    let fp = dxgi.latest_vision_fingerprint();
                    return Ok((
                        DesktopVisionCapture {
                            frame: CapturedFrame {
                                width: out_w,
                                height: out_h,
                                jpeg_bytes,
                                secure_desktop_active: false,
                                is_private_mode: false,
                            },
                            monitor_rect,
                        },
                        fp,
                    ));
                }
                Ok(None) => {}
                Err(WinError::PrivacyBlocked(msg)) => return Err(WinError::PrivacyBlocked(msg)),
                Err(_) => {}
            }
        }

        let mut gdi = shared_gdi_scratch()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (out_w, out_h, jpeg_bytes, fp) = gdi.capture_with(region, true, |bgra, bgr_buf| {
            let masks = visible_password_manager_rects_win().map_err(WinError::PrivacyBlocked)?;
            let _ = redact_region(bgra, region, &masks);
            let fp = VisionFingerprint::from_bgra(bgra, mon_w, mon_h);
            let mut unused_scaled = Vec::new();
            let (ow, oh, jpg) = encode_bgra_jpeg_wic_with_options(
                bgra,
                mon_w,
                mon_h,
                Some(effective_max_w),
                effective_quality,
                &mut unused_scaled,
                bgr_buf,
            )
            .map_err(WinError::Os)?;
            Ok((ow, oh, jpg, fp))
        })?;

        Ok((
            DesktopVisionCapture {
                frame: CapturedFrame {
                    width: out_w,
                    height: out_h,
                    jpeg_bytes,
                    secure_desktop_active: false,
                    is_private_mode: false,
                },
                monitor_rect,
            },
            fp,
        ))
    }
    #[cfg(not(windows))]
    {
        let _ = (monitor_rect, max_width, jpeg_quality);
        Err(WinError::Os(
            "capture_desktop_vision requires Windows".into(),
        ))
    }
}

/// Captures the active/primary monitor into a redacted, aspect-preserving downscaled
/// [`CapturedFrame`]. See [`capture_desktop_vision`] when you also need `monitor_rect`.
pub fn capture_desktop_vision_frame(
    max_width: u32,
    jpeg_quality: u8,
) -> Result<CapturedFrame, WinError> {
    capture_desktop_vision(max_width, jpeg_quality).map(|cap| cap.frame)
}

/// Captures an OpenSky-style close-up zoom crop `(x, y, w, h)` clamped strictly inside
/// `monitor_rect`, redacting visible password-manager windows and encoding to crisp JPEG.
pub fn capture_zoom_crop(
    monitor_rect: [i32; 4],
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    jpeg_quality: u8,
) -> Result<CapturedFrame, WinError> {
    let crop = clamp_zoom_crop_rect(monitor_rect, x, y, w, h)?;
    let effective_quality = if jpeg_quality == 0 {
        DEFAULT_VISION_JPEG_QUALITY
    } else {
        jpeg_quality.clamp(1, 100)
    };
    #[cfg(windows)]
    {
        let mut gdi = shared_gdi_scratch()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (out_w, out_h, jpeg_bytes) = gdi.capture_with(crop, true, |bgra, bgr_buf| {
            let masks = visible_password_manager_rects_win().map_err(WinError::PrivacyBlocked)?;
            let _ = redact_region(bgra, crop, &masks);
            let mut unused_scaled = Vec::new();
            encode_bgra_jpeg_wic_with_options(
                bgra,
                crop.width,
                crop.height,
                Some(MAX_CAPTURE_WIDTH_PX),
                effective_quality,
                &mut unused_scaled,
                bgr_buf,
            )
            .map_err(WinError::Os)
        })?;

        Ok(CapturedFrame {
            width: out_w,
            height: out_h,
            jpeg_bytes,
            secure_desktop_active: false,
            is_private_mode: false,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = (crop, effective_quality);
        Err(WinError::Os("capture_zoom_crop requires Windows".into()))
    }
}

/// Outcome returned by [`wait_for_visual_settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettleReport {
    pub reacted: bool,
    pub settled: bool,
    pub elapsed_ms: u64,
    pub frames_checked: u32,
}

/// Pure Freefall-style visual settle state machine (no clock or OS I/O).
#[derive(Debug, Clone)]
struct VisualSettleMachine {
    baseline_hash: u64,
    quiet_ms: u64,
    reacted: bool,
    settled: bool,
    last_hash: u64,
    last_change_ms: u64,
    quiet_consecutive: u32,
    frames_checked: u32,
}

impl VisualSettleMachine {
    fn new(baseline_hash: u64, quiet_ms: u64) -> Self {
        Self {
            baseline_hash,
            quiet_ms,
            reacted: false,
            settled: false,
            last_hash: baseline_hash,
            last_change_ms: 0,
            quiet_consecutive: 0,
            frames_checked: 0,
        }
    }

    /// Feeds one sampled `(now_ms, hash)` and returns `true` when the screen has both reacted
    /// and stayed visually quiet for at least `MIN_QUIET_CONSECUTIVE_FRAMES` consecutive polls
    /// spanning `>= quiet_ms`.
    fn observe(&mut self, now_ms: u64, sample_hash: u64) -> bool {
        self.frames_checked = self.frames_checked.saturating_add(1);
        if !self.reacted {
            if sample_hash != self.baseline_hash {
                self.reacted = true;
                self.last_hash = sample_hash;
                self.last_change_ms = now_ms;
                self.quiet_consecutive = 0;
            }
            return false;
        }
        if sample_hash != self.last_hash {
            self.last_hash = sample_hash;
            self.last_change_ms = now_ms;
            self.quiet_consecutive = 0;
            return false;
        }
        self.quiet_consecutive = self.quiet_consecutive.saturating_add(1);
        if sample_hash != self.baseline_hash
            && self.quiet_consecutive >= MIN_QUIET_CONSECUTIVE_FRAMES
            && now_ms.saturating_sub(self.last_change_ms) >= self.quiet_ms
        {
            self.settled = true;
            return true;
        }
        false
    }

    /// Suggests the next sleep interval (ms) so we maintain `cadence_ms` after accounting for
    /// `sample_cost_ms` and land cleanly on `quiet_ms` once at least one quiet frame has matched.
    fn next_poll_delay_ms(&self, now_ms: u64, cadence_ms: u64, sample_cost_ms: u64) -> u64 {
        let cadence = cadence_ms.max(1);
        let adjusted_cadence = if sample_cost_ms == 0 {
            cadence
        } else {
            cadence.saturating_sub(sample_cost_ms).max(1)
        };
        if self.reacted && self.quiet_consecutive >= 1 {
            let elapsed_quiet = now_ms.saturating_sub(self.last_change_ms);
            let remaining_quiet = self.quiet_ms.saturating_sub(elapsed_quiet);
            if remaining_quiet > 0 && remaining_quiet < adjusted_cadence {
                return remaining_quiet;
            }
        }
        adjusted_cadence
    }

    // A transient blink back to baseline is never a settled change.
    fn report(&self, elapsed_ms: u64) -> SettleReport {
        SettleReport {
            reacted: self.reacted,
            settled: self.settled,
            elapsed_ms,
            frames_checked: self.frames_checked,
        }
    }
}

/// Captures a baseline RGB digest for `region` (or the active/primary monitor when `None`)
/// using the exact same persistent-DIB redacted GDI sampler as [`wait_for_visual_settle`].
pub fn capture_settle_baseline_hash(region: Option<CaptureRect>) -> Result<u64, WinError> {
    #[cfg(windows)]
    {
        let rect = match region {
            Some(r) => r,
            None => {
                let mon = crate::input::primary_or_cursor_monitor_rect();
                let (w, h) = monitor_rect_size(mon);
                CaptureRect {
                    x: mon[0],
                    y: mon[1],
                    width: w,
                    height: h,
                }
            }
        };
        let mut gdi = shared_gdi_scratch()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        gdi.capture_with(rect, false, |bgra, _| {
            let masks = visible_password_manager_rects_win().map_err(WinError::PrivacyBlocked)?;
            let _ = redact_region(bgra, rect, &masks);
            Ok(hash_bgra_rgb_fast(bgra))
        })
    }
    #[cfg(not(windows))]
    {
        let _ = region;
        Err(WinError::Os(
            "capture_settle_baseline_hash requires Windows".into(),
        ))
    }
}

struct SettleParams {
    baseline_hash: u64,
    max_wait_ms: u64,
    quiet_ms: u64,
    cadence_ms: u64,
}

fn wait_for_visual_settle_with(
    params: SettleParams,
    abort: &AtomicBool,
    mut elapsed_ms_fn: impl FnMut() -> u64,
    mut sample_fn: impl FnMut() -> Result<u64, WinError>,
    mut sleep_ms_fn: impl FnMut(u64),
) -> SettleReport {
    let SettleParams {
        baseline_hash,
        max_wait_ms,
        quiet_ms,
        cadence_ms,
    } = params;
    let mut machine = VisualSettleMachine::new(baseline_hash, quiet_ms);
    if abort.load(Ordering::Acquire) || max_wait_ms == 0 {
        return machine.report(elapsed_ms_fn());
    }

    loop {
        if abort.load(Ordering::Acquire) {
            return machine.report(elapsed_ms_fn());
        }
        let poll_start_ms = elapsed_ms_fn();
        if poll_start_ms >= max_wait_ms {
            return machine.report(poll_start_ms);
        }
        if let Ok(hash) = sample_fn() {
            let sample_ms = elapsed_ms_fn();
            if machine.observe(sample_ms, hash) {
                return machine.report(sample_ms);
            }
        }
        let after_sample_ms = elapsed_ms_fn();
        if abort.load(Ordering::Acquire) || after_sample_ms >= max_wait_ms {
            return machine.report(after_sample_ms);
        }
        let sample_cost_ms = after_sample_ms.saturating_sub(poll_start_ms);
        let desired_wait = machine.next_poll_delay_ms(after_sample_ms, cadence_ms, sample_cost_ms);
        let remaining_budget = max_wait_ms.saturating_sub(after_sample_ms);
        let wake_at_ms = after_sample_ms.saturating_add(desired_wait.min(remaining_budget));
        loop {
            if abort.load(Ordering::Acquire) {
                return machine.report(elapsed_ms_fn());
            }
            let now = elapsed_ms_fn();
            let remaining = wake_at_ms.saturating_sub(now);
            if remaining == 0 {
                break;
            }
            let slice = remaining.min(10);
            sleep_ms_fn(slice);
        }
    }
}

/// Polls fast screen/region hashes at a ~20 ms cadence, detects when pixels react after an
/// action, and returns the millisecond 2 consecutive frames stay visually quiet (`quiet_ms`),
/// or aborts immediately when `abort` is set (`Esc` / `Stop`).
pub fn wait_for_visual_settle(
    region: Option<CaptureRect>,
    baseline_hash: u64,
    max_wait_ms: u64,
    quiet_ms: u64,
    abort: &AtomicBool,
) -> SettleReport {
    let start = Instant::now();
    wait_for_visual_settle_with(
        SettleParams {
            baseline_hash,
            max_wait_ms,
            quiet_ms,
            cadence_ms: SETTLE_POLL_CADENCE_MS,
        },
        abort,
        || start.elapsed().as_millis() as u64,
        || capture_settle_baseline_hash(region),
        |ms| std::thread::sleep(Duration::from_millis(ms)),
    )
}

/// Capture frame result from [`DxgiScreenCapture::capture_once`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureStatus {
    Frame {
        frame: CapturedFrame,
        dirty_rects: Vec<[i32; 4]>,
    },
    /// Zero dirty rects and unchanged pointer: 0 ms PCIe readback skipped.
    IdleSkipped,
}

/// Windows DXGI Desktop Duplication engine with pre-copy dirty-rect skip, persistent staging
/// texture, scRGB HDR LUT tonemapping, password blackout, and WIC JPEG encoding.
pub struct DxgiScreenCapture {
    output_index: u32,
    acquire_timeout_ms: u32,
    password_rects: Arc<RwLock<Vec<[i32; 4]>>>,
    force_next_frame: bool,
    capture_epoch: crate::frame_gate::CaptureEpoch,
    virtual_adapter_detected: bool,
    #[cfg(windows)]
    state: Option<DxgiState>,
}

#[cfg(windows)]
struct CachedVisionJpeg {
    max_width: u32,
    jpeg_quality: u8,
    out_w: u32,
    out_h: u32,
    jpeg_bytes: Vec<u8>,
}

#[cfg(windows)]
struct DxgiState {
    origin: [i32; 2],
    device: windows::Win32::Graphics::Direct3D11::ID3D11Device,
    context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
    duplication: windows::Win32::Graphics::Dxgi::IDXGIOutputDuplication,
    staging: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    staging_fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    width: u32,
    height: u32,
    hdr_lut: Option<crate::hdr::SdrLookup>,
    move_count: usize,
    move_buf: Vec<windows::Win32::Graphics::Dxgi::DXGI_OUTDUPL_MOVE_RECT>,
    dirty_buf: Vec<windows::Win32::Foundation::RECT>,
    dirty_rects_raw: Vec<[i32; 4]>,
    hdr_raw_buf: Vec<u8>,
    bgra_buf: Vec<u8>,
    frame_redactions: Vec<[i32; 4]>,
    scaled_buf: Vec<u8>,
    bgr_buf: Vec<u8>,
    cached_vision: Option<CachedVisionJpeg>,
}

#[cfg(windows)]
unsafe impl Send for DxgiState {}
#[cfg(windows)]
unsafe impl Sync for DxgiState {}

impl DxgiScreenCapture {
    pub fn new(output_index: u32) -> Self {
        Self {
            output_index,
            acquire_timeout_ms: DEFAULT_ACQUIRE_TIMEOUT_MS,
            password_rects: Arc::new(RwLock::new(Vec::new())),
            force_next_frame: true,
            capture_epoch: crate::frame_gate::CaptureEpoch::new(),
            virtual_adapter_detected: false,
            #[cfg(windows)]
            state: None,
        }
    }

    /// Returns the atomic [`CaptureEpoch`](crate::frame_gate::CaptureEpoch) guarding concurrent
    /// reads against display/privacy transitions.
    pub fn capture_epoch(&self) -> &crate::frame_gate::CaptureEpoch {
        &self.capture_epoch
    }

    /// Returns `true` if the active DXGI adapter matches a known virtual/mirror display driver
    /// that may ignore `WDA_EXCLUDEFROMCAPTURE` (requiring hide-and-restore fallback).
    pub fn virtual_adapter_detected(&self) -> bool {
        self.virtual_adapter_detected
    }

    pub fn set_password_rects(&self, rects: Vec<[i32; 4]>) {
        if let Ok(mut guard) = self.password_rects.write() {
            *guard = rects;
        }
    }

    pub fn force_keyframe(&mut self) {
        self.force_next_frame = true;
    }

    /// Captures the next changed desktop frame or returns `IdleSkipped` in `<0.02 ms` when static.
    pub fn capture_once(&mut self) -> Result<CaptureStatus, String> {
        #[cfg(windows)]
        {
            self.capture_once_win()
        }
        #[cfg(not(windows))]
        {
            let _ = (self.output_index, self.acquire_timeout_ms);
            Err("DXGI Desktop Duplication requires Windows".into())
        }
    }

    /// Returns the most recently captured raw `BGRA8888` frame buffer `(width, height, bgra)`
    /// for zero-decode `patchMatches` drift inspection.
    pub fn latest_bgra(&self) -> Option<(u32, u32, &[u8])> {
        #[cfg(windows)]
        {
            let state = self.state.as_ref()?;
            let expected = (state.width as usize)
                .saturating_mul(state.height as usize)
                .saturating_mul(4);
            if expected == 0 || state.bgra_buf.len() < expected {
                return None;
            }
            Some((state.width, state.height, &state.bgra_buf[..expected]))
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Captures a fresh frame and returns a cloned `BGRA8888` buffer `(width, height, bgra)`
    /// (falling back to cached pixels when the desktop was completely static).
    pub fn capture_bgra_frame(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        self.force_next_frame = true;
        let _ = self.capture_once()?;
        Ok(self.latest_bgra().map(|(w, h, buf)| (w, h, buf.to_vec())))
    }

    /// Encode a fresh, sparse DXGI update relative to the caller's last
    /// acknowledged frame. Missing, stale, protected or mismatched baselines
    /// require a new keyframe. Never transmit a speculative CopyRect.
    #[cfg(windows)]
    pub fn capture_verified_tile_delta(
        &mut self,
        baseline: &[u8],
    ) -> Result<Option<skyproto::tiles::TilePacket>, String> {
        use skyproto::tiles::*;
        self.force_next_frame = true;
        let CaptureStatus::Frame { .. } = self.capture_once()? else {
            return Ok(None);
        };
        let Some((w, h, bgra)) = self.latest_bgra() else {
            return Ok(None);
        };
        let Some(state) = self.state.as_ref() else {
            return Ok(None);
        };
        if baseline.len() != bgra.len() || !state.frame_redactions.is_empty() || baseline == bgra {
            return Ok(None);
        }
        let moves = state.move_buf[..state.move_count]
            .iter()
            .map(|m| {
                let r = m.DestinationRect;
                CopyRectOp {
                    src_x: m.SourcePoint.x,
                    src_y: m.SourcePoint.y,
                    dst_x: r.left,
                    dst_y: r.top,
                    width: r.right.saturating_sub(r.left).max(0) as u32,
                    height: r.bottom.saturating_sub(r.top).max(0) as u32,
                }
            })
            .collect::<Vec<_>>();
        let dirty = state
            .dirty_rects_raw
            .iter()
            .map(|[x, y, right, bottom]| DirtyRect {
                x: *x,
                y: *y,
                w: right.saturating_sub(*x),
                h: bottom.saturating_sub(*y),
            })
            .collect::<Vec<_>>();
        let packet = packetize_compressed_tiles(bgra, w, h, &dirty, &moves, 0.6)
            .map_err(|e| e.to_string())?;
        if packet.full_frame_fallback {
            return Ok(None);
        }
        let mut check = baseline.to_vec();
        apply_tile_packet(&mut check, w, h, &packet).map_err(|e| e.to_string())?;
        Ok((check == bgra).then_some(packet))
    }

    /// Captures a lightweight `240×108` visual drift baseline patch centered around `(x, y)`,
    /// reusing the cached DXGI frame when available and falling back cleanly to GDI `BitBlt`
    /// so static desktops never skip drift protection.
    pub fn capture_baseline_patch(&mut self, x: i32, y: i32) -> Result<PatchDigest, WinError> {
        let rect = CaptureRect::centered_around(x, y, PATCH_WIDTH, PATCH_HEIGHT);
        #[cfg(windows)]
        {
            if self.latest_bgra().is_none() {
                let _ = self.capture_bgra_frame();
            }
            if let Some(state) = self.state.as_ref()
                && let Some(mut digest) = extract_bgra_patch(
                    &state.bgra_buf,
                    state.width,
                    state.height,
                    state.origin,
                    rect,
                )
            {
                let local = CaptureRect {
                    x: rect.x.saturating_sub(state.origin[0]),
                    y: rect.y.saturating_sub(state.origin[1]),
                    ..rect
                };
                digest.redacted = redact_region(&mut digest.bgra, local, &state.frame_redactions);
                return Ok(digest);
            }
        }
        capture_target_patch(rect)
    }

    /// Re-captures the screen region matching `baseline.rect` and verifies that the pixels under
    /// the click target have not drifted beyond `skystrike_core::patch::patch_matches` tolerance.
    pub fn verify_click_patch(&mut self, baseline: &PatchDigest) -> Result<bool, WinError> {
        let current = capture_target_patch(baseline.rect)?;
        Ok(baseline.matches_patch(&current))
    }

    #[cfg(windows)]
    fn ensure_initialized(&mut self) -> Result<(), String> {
        if self.state.is_some() {
            return Ok(());
        }
        use windows::Win32::Graphics::Direct3D::{
            D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0,
        };
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
        use windows::Win32::Graphics::Dxgi::{IDXGIAdapter, IDXGIDevice, IDXGIOutput1};
        use windows::core::Interface;

        unsafe {
            let mut device = None;
            let mut context = None;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                Default::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .map_err(|e| format!("D3D11CreateDevice failed: {e}"))?;

            let device = device.ok_or("D3D11CreateDevice returned no device")?;
            let context = context.ok_or("D3D11CreateDevice returned no context")?;
            let dxgi_device: IDXGIDevice = device
                .cast()
                .map_err(|e| format!("IDXGIDevice cast failed: {e}"))?;
            let adapter: IDXGIAdapter = dxgi_device
                .GetAdapter()
                .map_err(|e| format!("GetAdapter failed: {e}"))?;
            if let Ok(adapter_desc) = adapter.GetDesc() {
                let end = adapter_desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(adapter_desc.Description.len());
                let desc_str = String::from_utf16_lossy(&adapter_desc.Description[..end]);
                let dev_id = format!(
                    "VEN_{:04X}&DEV_{:04X}",
                    adapter_desc.VendorId, adapter_desc.DeviceId
                );
                self.virtual_adapter_detected =
                    crate::frame_gate::is_virtual_or_mirror_adapter(&desc_str, &dev_id);
                if self.virtual_adapter_detected {
                    tracing::warn!(
                        target: "skystrike::capture",
                        adapter = %desc_str,
                        "Virtual or mirror DXGI adapter detected; WDA hide-fallback required"
                    );
                }
            }
            let _ = self.capture_epoch.retire();
            let output = adapter
                .EnumOutputs(self.output_index)
                .map_err(|e| format!("EnumOutputs({}) failed: {e}", self.output_index))?;
            let output_desc = output
                .GetDesc()
                .map_err(|e| format!("GetDesc failed: {e}"))?;
            let output1: IDXGIOutput1 = output
                .cast()
                .map_err(|e| format!("IDXGIOutput1 cast failed: {e}"))?;
            let duplication = output1
                .DuplicateOutput(&device)
                .map_err(|e| format!("DuplicateOutput failed: {e}"))?;

            let sdr_scale = crate::hdr::query_sdr_white_scale(&output_desc.DeviceName);
            let hdr_lut = Some(crate::hdr::SdrLookup::new(sdr_scale.unwrap_or(1.0)));
            let bounds = output_desc.DesktopCoordinates;

            self.state = Some(DxgiState {
                origin: [bounds.left, bounds.top],
                device,
                context,
                duplication,
                staging: None,
                staging_fmt: DXGI_FORMAT_B8G8R8A8_UNORM,
                width: (bounds.right - bounds.left).max(0) as u32,
                height: (bounds.bottom - bounds.top).max(0) as u32,
                hdr_lut,
                move_count: 0,
                move_buf: Vec::new(),
                dirty_buf: Vec::new(),
                dirty_rects_raw: Vec::new(),
                hdr_raw_buf: Vec::new(),
                bgra_buf: Vec::new(),
                frame_redactions: Vec::new(),
                scaled_buf: Vec::new(),
                bgr_buf: Vec::new(),
                cached_vision: None,
            });
            self.force_next_frame = true;
            Ok(())
        }
    }

    #[cfg(windows)]
    fn capture_once_win(&mut self) -> Result<CaptureStatus, String> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_STAGING, ID3D11Texture2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
            DXGI_OUTDUPL_MOVE_RECT,
        };
        use windows::core::Interface;

        self.ensure_initialized()?;
        let state = self.state.as_mut().ok_or("DXGI state uninitialized")?;

        let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut desktop_resource = None;
        let acquire_res = unsafe {
            state.duplication.AcquireNextFrame(
                self.acquire_timeout_ms,
                &mut frame_info,
                &mut desktop_resource,
            )
        };

        if let Err(err) = acquire_res {
            let code = err.code();
            if code == DXGI_ERROR_WAIT_TIMEOUT {
                return Ok(CaptureStatus::IdleSkipped);
            }
            if code == DXGI_ERROR_ACCESS_LOST {
                self.state = None;
                self.force_next_frame = true;
                return Ok(CaptureStatus::Frame {
                    frame: CapturedFrame {
                        width: 0,
                        height: 0,
                        jpeg_bytes: Vec::new(),
                        secure_desktop_active: true,
                        is_private_mode: false,
                    },
                    dirty_rects: Vec::new(),
                });
            }
            return Err(format!("AcquireNextFrame failed: {err}"));
        }

        let result = (|| -> Result<CaptureStatus, String> {
            let meta_bytes = frame_info.TotalMetadataBufferSize as usize;
            if meta_bytes == 0 && frame_info.AccumulatedFrames == 0 && !self.force_next_frame {
                return Ok(CaptureStatus::IdleSkipped);
            }

            state.dirty_rects_raw.clear();
            let mut move_rect_count = 0usize;
            if meta_bytes > 0 {
                let move_cap =
                    (meta_bytes / std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>().max(1)).max(1);
                state
                    .move_buf
                    .resize(move_cap, DXGI_OUTDUPL_MOVE_RECT::default());
                let mut move_bytes_req = 0u32;
                if unsafe {
                    state.duplication.GetFrameMoveRects(
                        (state.move_buf.len() * std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>())
                            as u32,
                        state.move_buf.as_mut_ptr(),
                        &mut move_bytes_req,
                    )
                }
                .is_ok()
                {
                    move_rect_count =
                        (move_bytes_req as usize) / std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>();
                }

                let dirty_cap = (meta_bytes / std::mem::size_of::<RECT>().max(1)).max(1);
                state.dirty_buf.resize(dirty_cap, RECT::default());
                let mut dirty_bytes_req = 0u32;
                if unsafe {
                    state.duplication.GetFrameDirtyRects(
                        (state.dirty_buf.len() * std::mem::size_of::<RECT>()) as u32,
                        state.dirty_buf.as_mut_ptr(),
                        &mut dirty_bytes_req,
                    )
                }
                .is_ok()
                {
                    let count = (dirty_bytes_req as usize) / std::mem::size_of::<RECT>();
                    state.dirty_rects_raw.extend(
                        state.dirty_buf[..count]
                            .iter()
                            .map(|r| [r.left, r.top, r.right, r.bottom]),
                    );
                }
            }

            state.move_count = move_rect_count.min(state.move_buf.len());
            if !should_emit_frame(
                &state.dirty_rects_raw,
                move_rect_count,
                self.force_next_frame,
            ) {
                return Ok(CaptureStatus::IdleSkipped);
            }

            let resource = desktop_resource.ok_or("AcquireNextFrame returned no resource")?;
            let frame_tex: ID3D11Texture2D = resource
                .cast()
                .map_err(|e| format!("ID3D11Texture2D cast failed: {e}"))?;
            let mut tex_desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { frame_tex.GetDesc(&mut tex_desc) };
            if crate::frame_gate::is_protected_d3d11_texture(tex_desc.MiscFlags) {
                return Err("DXGI refused DRM/protected D3D11 texture".into());
            }
            let width = tex_desc.Width;
            let height = tex_desc.Height;

            if state.staging.is_none()
                || state.width != width
                || state.height != height
                || state.staging_fmt != tex_desc.Format
            {
                let staging_desc = D3D11_TEXTURE2D_DESC {
                    Width: width,
                    Height: height,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: tex_desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_STAGING,
                    BindFlags: 0,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    MiscFlags: 0,
                };
                let mut staging_tex = None;
                unsafe {
                    state
                        .device
                        .CreateTexture2D(&staging_desc, None, Some(&mut staging_tex))
                }
                .map_err(|e| format!("CreateTexture2D staging failed: {e}"))?;
                state.staging = staging_tex;
                state.staging_fmt = tex_desc.Format;
                state.width = width;
                state.height = height;
            }

            let staging = state.staging.as_ref().ok_or("missing staging texture")?;
            unsafe { state.context.CopyResource(staging, &frame_tex) };
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            unsafe {
                state
                    .context
                    .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            }
            .map_err(|e| format!("Map staging texture failed: {e}"))?;

            let bgra_stride = (width as usize) * 4;
            state.bgra_buf.resize(bgra_stride * (height as usize), 0);

            if tex_desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                let src_row_bytes = (width as usize) * 8;
                state.hdr_raw_buf.resize(src_row_bytes, 0);
                let lut = state
                    .hdr_lut
                    .get_or_insert_with(|| crate::hdr::SdrLookup::new(1.0));
                unsafe {
                    let base = mapped.pData as *const u8;
                    let pitch = mapped.RowPitch as usize;
                    for y in 0..(height as usize) {
                        let src = std::slice::from_raw_parts(base.add(y * pitch), src_row_bytes);
                        state.hdr_raw_buf.copy_from_slice(src);
                        let dst = &mut state.bgra_buf[y * bgra_stride..(y + 1) * bgra_stride];
                        lut.convert_row(&state.hdr_raw_buf, dst);
                    }
                    state.context.Unmap(staging, 0);
                }
            } else {
                unsafe {
                    let base = mapped.pData as *const u8;
                    let pitch = mapped.RowPitch as usize;
                    if pitch == bgra_stride {
                        let total = bgra_stride * (height as usize);
                        let src = std::slice::from_raw_parts(base, total);
                        state.bgra_buf[..total].copy_from_slice(src);
                    } else {
                        for y in 0..(height as usize) {
                            let src = std::slice::from_raw_parts(base.add(y * pitch), bgra_stride);
                            let dst = &mut state.bgra_buf[y * bgra_stride..(y + 1) * bgra_stride];
                            dst.copy_from_slice(src);
                        }
                    }
                    state.context.Unmap(staging, 0);
                }
            }

            // Pre-JPEG blackout: UIA IsPassword rects (+4px) + visible password-manager HWNDs.
            let mut local_redactions: Vec<[i32; 4]> = Vec::new();
            {
                let pw_rects = self
                    .password_rects
                    .read()
                    .map_err(|_| "Password masks unavailable")?;
                for r in pw_rects.iter() {
                    local_redactions.push([
                        r[0].saturating_sub(state.origin[0]),
                        r[1].saturating_sub(state.origin[1]),
                        r[2].saturating_sub(state.origin[0]),
                        r[3].saturating_sub(state.origin[1]),
                    ]);
                }
            }
            for pm_rect in visible_password_manager_rects_win()? {
                local_redactions.push([
                    pm_rect[0].saturating_sub(state.origin[0]),
                    pm_rect[1].saturating_sub(state.origin[1]),
                    pm_rect[2].saturating_sub(state.origin[0]),
                    pm_rect[3].saturating_sub(state.origin[1]),
                ]);
            }
            redact_password_rects(&mut state.bgra_buf, width, height, &local_redactions);
            state.frame_redactions = local_redactions;
            state.cached_vision = None;

            let jpeg_bytes = encode_bgra_jpeg_wic(
                &state.bgra_buf,
                width,
                height,
                &mut state.scaled_buf,
                &mut state.bgr_buf,
            )?;
            self.force_next_frame = false;

            Ok(CaptureStatus::Frame {
                frame: CapturedFrame {
                    width,
                    height,
                    jpeg_bytes,
                    secure_desktop_active: false,
                    is_private_mode: false,
                },
                dirty_rects: state.dirty_rects_raw.clone(),
            })
        })();

        unsafe {
            let _ = state.duplication.ReleaseFrame();
        }
        // A failed mask scan must never leave raw pixels available via latest_bgra.
        if result.is_err() {
            state.bgra_buf.clear();
            state.frame_redactions.clear();
            state.cached_vision = None;
        }
        result
    }

    /// Collects current local-origin redaction rectangles (`password_rects` + visible password
    /// managers) fail-closed.
    #[cfg(windows)]
    fn collect_local_redactions(&self, origin: [i32; 2]) -> Result<Vec<[i32; 4]>, WinError> {
        let mut local_redactions: Vec<[i32; 4]> = Vec::new();
        {
            let pw_rects = self
                .password_rects
                .read()
                .map_err(|_| WinError::PrivacyBlocked("Password masks unavailable".into()))?;
            for r in pw_rects.iter() {
                local_redactions.push([
                    r[0].saturating_sub(origin[0]),
                    r[1].saturating_sub(origin[1]),
                    r[2].saturating_sub(origin[0]),
                    r[3].saturating_sub(origin[1]),
                ]);
            }
        }
        for pm_rect in visible_password_manager_rects_win().map_err(WinError::PrivacyBlocked)? {
            local_redactions.push([
                pm_rect[0].saturating_sub(origin[0]),
                pm_rect[1].saturating_sub(origin[1]),
                pm_rect[2].saturating_sub(origin[0]),
                pm_rect[3].saturating_sub(origin[1]),
            ]);
        }
        Ok(local_redactions)
    }

    /// Encodes the cached `state.bgra_buf` for `capture_vision_jpeg_for_monitor` when DXGI
    /// reported no pixel changes (timeout or cursor-only update), reusing `cached_vision` when
    /// active redaction masks and output options match.
    #[cfg(windows)]
    fn latest_vision_fingerprint(&self) -> Option<VisionFingerprint> {
        let state = self.state.as_ref()?;
        VisionFingerprint::from_bgra(&state.bgra_buf, state.width, state.height)
    }

    #[cfg(windows)]
    fn encode_cached_vision_frame(
        &mut self,
        max_width: u32,
        jpeg_quality: u8,
    ) -> Result<Option<(u32, u32, Vec<u8>)>, WinError> {
        let Some(state) = self.state.as_ref() else {
            return Ok(None);
        };
        let expected = (state.width as usize)
            .saturating_mul(state.height as usize)
            .saturating_mul(4);
        if expected == 0 || state.bgra_buf.len() < expected {
            return Ok(None);
        }
        let origin = state.origin;
        let width = state.width;
        let height = state.height;
        let local_redactions = self.collect_local_redactions(origin)?;
        let Some(state) = self.state.as_mut() else {
            return Ok(None);
        };
        if local_redactions == state.frame_redactions {
            if let Some(cached) = &state.cached_vision
                && cached.max_width == max_width
                && cached.jpeg_quality == jpeg_quality
            {
                return Ok(Some((
                    cached.out_w,
                    cached.out_h,
                    cached.jpeg_bytes.clone(),
                )));
            }
            let (out_w, out_h, jpeg_bytes) = encode_bgra_jpeg_wic_with_options(
                &state.bgra_buf[..expected],
                width,
                height,
                Some(max_width),
                jpeg_quality,
                &mut state.scaled_buf,
                &mut state.bgr_buf,
            )
            .map_err(WinError::Os)?;
            state.cached_vision = Some(CachedVisionJpeg {
                max_width,
                jpeg_quality,
                out_w,
                out_h,
                jpeg_bytes: jpeg_bytes.clone(),
            });
            return Ok(Some((out_w, out_h, jpeg_bytes)));
        }
        let mut redacted_copy = state.bgra_buf[..expected].to_vec();
        redact_password_rects(&mut redacted_copy, width, height, &local_redactions);
        let (out_w, out_h, jpeg_bytes) = encode_bgra_jpeg_wic_with_options(
            &redacted_copy,
            width,
            height,
            Some(max_width),
            jpeg_quality,
            &mut state.scaled_buf,
            &mut state.bgr_buf,
        )
        .map_err(WinError::Os)?;
        Ok(Some((out_w, out_h, jpeg_bytes)))
    }

    /// Attempts a fast DXGI capture for `monitor_rect`, encoding directly from persistent DXGI
    /// scratch buffers without cloning the 15-33 MB BGRA frame. Returns `Ok(None)` when DXGI is
    /// unavailable, output 0 does not match `monitor_rect`, cold acquire times out without cached
    /// pixels, `DXGI_ERROR_ACCESS_LOST` occurs, or the raw frame is all-black (hybrid-GPU bug),
    /// allowing the caller to fall back immediately to Win32 GDI `BitBlt`.
    #[cfg(windows)]
    fn capture_vision_jpeg_for_monitor(
        &mut self,
        monitor_rect: [i32; 4],
        max_width: u32,
        jpeg_quality: u8,
    ) -> Result<Option<(u32, u32, Vec<u8>)>, WinError> {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_STAGING, ID3D11Texture2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
        };
        use windows::core::Interface;

        let (mon_w, mon_h) = monitor_rect_size(monitor_rect);
        if self.ensure_initialized().is_err() {
            return Ok(None);
        }
        let Some(state) = self.state.as_mut() else {
            return Ok(None);
        };
        if state.origin != [monitor_rect[0], monitor_rect[1]]
            || state.width != mon_w
            || state.height != mon_h
        {
            return Ok(None);
        }

        let origin = state.origin;
        let expected = (state.width as usize)
            .saturating_mul(state.height as usize)
            .saturating_mul(4);
        let has_cached_frame = expected > 0 && state.bgra_buf.len() >= expected;
        let timeout_ms = if has_cached_frame {
            0
        } else {
            VISION_DXGI_COLD_TIMEOUT_MS
        };

        let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut desktop_resource = None;
        let acquire_res = unsafe {
            state
                .duplication
                .AcquireNextFrame(timeout_ms, &mut frame_info, &mut desktop_resource)
        };

        if let Err(err) = acquire_res {
            let code = err.code();
            if code == DXGI_ERROR_WAIT_TIMEOUT {
                if !has_cached_frame {
                    return Ok(None);
                }
                return self.encode_cached_vision_frame(max_width, jpeg_quality);
            }
            if code == DXGI_ERROR_ACCESS_LOST {
                self.state = None;
                self.force_next_frame = true;
            }
            return Ok(None);
        }

        let cursor_only_update = has_cached_frame
            && frame_info.AccumulatedFrames == 0
            && frame_info.LastPresentTime == 0;
        let encode_result = (|| -> Result<Option<(u32, u32, Vec<u8>)>, WinError> {
            if cursor_only_update {
                return self.encode_cached_vision_frame(max_width, jpeg_quality);
            }

            let state = self
                .state
                .as_mut()
                .ok_or_else(|| WinError::Os("DXGI state unexpectedly cleared".into()))?;
            let Some(resource) = desktop_resource else {
                return Ok(None);
            };
            let Ok(frame_tex) = resource.cast::<ID3D11Texture2D>() else {
                return Ok(None);
            };
            let mut tex_desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { frame_tex.GetDesc(&mut tex_desc) };
            if crate::frame_gate::is_protected_d3d11_texture(tex_desc.MiscFlags) {
                return Err(WinError::PrivacyBlocked(
                    "DXGI refused DRM/protected D3D11 texture".into(),
                ));
            }
            let width = tex_desc.Width;
            let height = tex_desc.Height;
            if width != mon_w || height != mon_h {
                return Ok(None);
            }

            if state.staging.is_none()
                || state.width != width
                || state.height != height
                || state.staging_fmt != tex_desc.Format
            {
                let staging_desc = D3D11_TEXTURE2D_DESC {
                    Width: width,
                    Height: height,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: tex_desc.Format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Usage: D3D11_USAGE_STAGING,
                    BindFlags: 0,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    MiscFlags: 0,
                };
                let mut staging_tex = None;
                if unsafe {
                    state
                        .device
                        .CreateTexture2D(&staging_desc, None, Some(&mut staging_tex))
                }
                .is_err()
                {
                    return Ok(None);
                }
                state.staging = staging_tex;
                state.staging_fmt = tex_desc.Format;
                state.width = width;
                state.height = height;
            }

            let Some(staging) = state.staging.as_ref() else {
                return Ok(None);
            };
            unsafe { state.context.CopyResource(staging, &frame_tex) };
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            if unsafe {
                state
                    .context
                    .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            }
            .is_err()
            {
                return Ok(None);
            }

            let bgra_stride = (width as usize) * 4;
            let total_bytes = bgra_stride * (height as usize);
            state.bgra_buf.resize(total_bytes, 0);
            state.cached_vision = None;

            if tex_desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                let src_row_bytes = (width as usize) * 8;
                state.hdr_raw_buf.resize(src_row_bytes, 0);
                let lut = state
                    .hdr_lut
                    .get_or_insert_with(|| crate::hdr::SdrLookup::new(1.0));
                unsafe {
                    let base = mapped.pData as *const u8;
                    let pitch = mapped.RowPitch as usize;
                    for y in 0..(height as usize) {
                        let src = std::slice::from_raw_parts(base.add(y * pitch), src_row_bytes);
                        state.hdr_raw_buf.copy_from_slice(src);
                        let dst = &mut state.bgra_buf[y * bgra_stride..(y + 1) * bgra_stride];
                        lut.convert_row(&state.hdr_raw_buf, dst);
                    }
                    state.context.Unmap(staging, 0);
                }
            } else {
                unsafe {
                    let base = mapped.pData as *const u8;
                    let pitch = mapped.RowPitch as usize;
                    if pitch == bgra_stride {
                        let src = std::slice::from_raw_parts(base, total_bytes);
                        state.bgra_buf[..total_bytes].copy_from_slice(src);
                    } else {
                        for y in 0..(height as usize) {
                            let src = std::slice::from_raw_parts(base.add(y * pitch), bgra_stride);
                            let dst = &mut state.bgra_buf[y * bgra_stride..(y + 1) * bgra_stride];
                            dst.copy_from_slice(src);
                        }
                    }
                    state.context.Unmap(staging, 0);
                }
            }

            // Catch hybrid-GPU DXGI black-frame failures before redaction so GDI takes over.
            if is_all_black_bgra(&state.bgra_buf) {
                state.bgra_buf.clear();
                state.frame_redactions.clear();
                return Ok(None);
            }

            let local_redactions = self.collect_local_redactions(origin)?;
            let state = self
                .state
                .as_mut()
                .ok_or_else(|| WinError::Os("DXGI state unexpectedly cleared".into()))?;
            redact_password_rects(&mut state.bgra_buf, width, height, &local_redactions);
            state.frame_redactions = local_redactions;
            self.force_next_frame = false;

            let (out_w, out_h, jpeg_bytes) = encode_bgra_jpeg_wic_with_options(
                &state.bgra_buf,
                width,
                height,
                Some(max_width),
                jpeg_quality,
                &mut state.scaled_buf,
                &mut state.bgr_buf,
            )
            .map_err(WinError::Os)?;
            state.cached_vision = Some(CachedVisionJpeg {
                max_width,
                jpeg_quality,
                out_w,
                out_h,
                jpeg_bytes: jpeg_bytes.clone(),
            });
            Ok(Some((out_w, out_h, jpeg_bytes)))
        })();

        if let Some(state) = self.state.as_mut() {
            unsafe {
                let _ = state.duplication.ReleaseFrame();
            }
            if encode_result.is_err() {
                state.bgra_buf.clear();
                state.frame_redactions.clear();
                state.cached_vision = None;
            }
        }
        encode_result
    }
}

// A class name alone is no proof of shell ownership. In particular, two
// failed PID queries must never be considered the same owner.
#[cfg(any(windows, test))]
fn known_shell_window(
    pid: Option<u32>,
    shell_pid: Option<u32>,
    class: impl FnOnce() -> String,
) -> bool {
    pid.is_some()
        && pid == shell_pid
        && matches!(
            class().as_str(),
            "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd"
        )
}

// Only a positively identified, non-sensitive executable can rule out a mask.
// Keep bounds lazy so an unrelated window cannot invalidate a whole frame.
#[cfg(any(windows, test))]
fn collect_visible_mask(
    rects: &mut Vec<[i32; 4]>,
    image: Result<&str, ()>,
    title: &str,
    bounds: impl FnOnce() -> Result<[i32; 4], String>,
) -> Result<(), String> {
    if matches!(image, Ok(exe) if !exe.trim().is_empty() && !is_password_manager_window(exe, title))
    {
        return Ok(());
    }
    rects.push(bounds()?);
    Ok(())
}

#[cfg(windows)]
pub fn visible_password_manager_rects_win() -> Result<Vec<[i32; 4]>, String> {
    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Dwm::{
        DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetClassNameW, GetShellWindow, GetWindowRect, GetWindowTextLengthW,
        GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
    };
    use windows::core::BOOL;

    struct Inventory {
        rects: Vec<[i32; 4]>,
        shell_pid: Option<u32>,
        error: Option<String>,
    }
    fn owner(hwnd: HWND) -> Option<u32> {
        let mut pid = 0;
        let tid = unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
        (tid != 0 && pid != 0).then_some(pid)
    }
    let mut inventory = Inventory {
        rects: Vec::new(),
        shell_pid: owner(unsafe { GetShellWindow() }),
        error: None,
    };
    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let out = unsafe { &mut *(lparam.0 as *mut Inventory) };
        unsafe {
            if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut cloaked: u32 = 0;
            if DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
            .is_ok()
                && cloaked != 0
            {
                return BOOL(1);
            }
            let pid = owner(hwnd);
            if pid == Some(std::process::id()) {
                return BOOL(1);
            }
            if known_shell_window(pid, out.shell_pid, || {
                let mut class = [0u16; 256];
                let n = GetClassNameW(hwnd, &mut class);
                String::from_utf16_lossy(&class[..n.max(0) as usize])
            }) {
                return BOOL(1);
            }
            let identity = pid.and_then(|pid| {
                crate::uia_worker::window_identity(hwnd.0 as isize).filter(|w| w.pid == pid)
            });
            let image = identity.as_ref().map(|w| w.process_name.as_str()).ok_or(());
            // Only explorer.exe titles ("Credential Manager") can affect password-manager
            // classification; skip cross-process GetWindowTextW for all other executables.
            let title = if matches!(image, Ok(exe) if exe_requires_title_for_password_check(exe)) {
                let tlen = GetWindowTextLengthW(hwnd);
                if tlen > 0 {
                    let mut stack_buf = [0u16; 256];
                    if (tlen as usize) < stack_buf.len() {
                        let copied = GetWindowTextW(hwnd, &mut stack_buf);
                        String::from_utf16_lossy(&stack_buf[..copied.max(0) as usize])
                    } else {
                        let mut tbuf = vec![0u16; (tlen as usize) + 1];
                        let copied = GetWindowTextW(hwnd, &mut tbuf);
                        String::from_utf16_lossy(&tbuf[..copied.max(0) as usize])
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let bounds = || {
                let mut r = RECT::default();
                let valid = |r: &RECT| r.right > r.left && r.bottom > r.top;
                let extended = DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&mut r as *mut RECT).cast(),
                    std::mem::size_of::<RECT>() as u32,
                )
                .is_ok()
                    && valid(&r);
                if !extended && (GetWindowRect(hwnd, &mut r).is_err() || !valid(&r)) {
                    return Err("Cannot determine protected window bounds".into());
                }
                Ok([r.left, r.top, r.right, r.bottom])
            };
            if let Err(error) = collect_visible_mask(&mut out.rects, image, &title, bounds) {
                out.error = Some(error);
                return BOOL(0);
            }
        }
        BOOL(1)
    }

    let result = unsafe {
        EnumWindows(
            Some(enum_proc),
            LPARAM(&mut inventory as *mut Inventory as isize),
        )
    };
    if let Some(error) = inventory.error {
        return Err(error);
    }
    result.map_err(|e| format!("Cannot enumerate password-manager windows: {e}"))?;
    Ok(inventory.rects)
}

#[cfg(windows)]
pub(crate) fn encode_bgra_jpeg_wic(
    bgra: &[u8],
    width: u32,
    height: u32,
    scaled_buf: &mut Vec<u8>,
    bgr_buf: &mut Vec<u8>,
) -> Result<Vec<u8>, String> {
    let (_, _, jpeg) = encode_bgra_jpeg_wic_with_options(
        bgra,
        width,
        height,
        Some(MAX_CAPTURE_WIDTH_PX),
        DEFAULT_VISION_JPEG_QUALITY,
        scaled_buf,
        bgr_buf,
    )?;
    Ok(jpeg)
}

#[cfg(windows)]
fn with_cached_wic_factory<T>(
    f: impl FnOnce(&windows::Win32::Graphics::Imaging::IWICImagingFactory) -> Result<T, String>,
) -> Result<T, String> {
    use std::cell::RefCell;
    use windows::Win32::Foundation::{RPC_E_CHANGED_MODE, S_FALSE, S_OK};
    use windows::Win32::Graphics::Imaging::{CLSID_WICImagingFactory, IWICImagingFactory};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    };

    struct CachedWicFactory {
        factory: Option<IWICImagingFactory>,
        com_initialized: bool,
    }

    impl Drop for CachedWicFactory {
        fn drop(&mut self) {
            // Release the COM interface before balancing CoUninitialize on thread exit.
            self.factory = None;
            if self.com_initialized {
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    thread_local! {
        static WIC_FACTORY: RefCell<Option<CachedWicFactory>> = const { RefCell::new(None) };
    }

    WIC_FACTORY.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            unsafe {
                let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
                let com_initialized = hr == S_OK || hr == S_FALSE;
                if hr.is_err() && hr != RPC_E_CHANGED_MODE {
                    return Err(format!("CoInitializeEx failed: {hr:?}"));
                }
                match CoCreateInstance::<_, IWICImagingFactory>(
                    &CLSID_WICImagingFactory,
                    None,
                    CLSCTX_INPROC_SERVER,
                ) {
                    Ok(factory) => {
                        *slot = Some(CachedWicFactory {
                            factory: Some(factory),
                            com_initialized,
                        });
                    }
                    Err(e) => {
                        if com_initialized {
                            CoUninitialize();
                        }
                        return Err(format!("WIC factory failed: {e}"));
                    }
                }
            }
        }
        let factory = slot
            .as_ref()
            .and_then(|cached| cached.factory.as_ref())
            .ok_or_else(|| "WIC factory unavailable".to_string())?;
        f(factory)
    })
}

#[cfg(windows)]
pub(crate) fn encode_bgra_jpeg_wic_with_options(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_width: Option<u32>,
    jpeg_quality: u8,
    _scaled_buf: &mut Vec<u8>,
    bgr_buf: &mut Vec<u8>,
) -> Result<(u32, u32, Vec<u8>), String> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::Graphics::Imaging::{
        GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR, IWICBitmapEncoder,
        WICBitmapEncoderNoCache,
    };
    use windows::Win32::System::Com::StructuredStorage::{
        CreateStreamOnHGlobal, GetHGlobalFromStream, PROPBAG2,
    };
    use windows::Win32::System::Com::{IStream, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET};
    use windows::Win32::System::Memory::{GlobalLock, GlobalUnlock};
    use windows::Win32::System::Variant::VARIANT;
    use windows::core::{GUID, PWSTR, w};

    let (out_w, out_h) = prepare_bgr_for_jpeg(bgra, width, height, max_width, bgr_buf)?;
    let quality_f32 = f32::from(jpeg_quality.clamp(1, 100)) / 100.0;

    with_cached_wic_factory(|factory| unsafe {
        let stream: IStream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
            .map_err(|e| format!("CreateStreamOnHGlobal failed: {e}"))?;
        let encoder: IWICBitmapEncoder = factory
            .CreateEncoder(&GUID_ContainerFormatJpeg, std::ptr::null())
            .map_err(|e| format!("WIC CreateEncoder failed: {e}"))?;
        encoder
            .Initialize(&stream, WICBitmapEncoderNoCache)
            .map_err(|e| format!("WIC encoder Initialize failed: {e}"))?;

        let mut frame_encode = None;
        let mut prop_bag = None;
        encoder
            .CreateNewFrame(&mut frame_encode, &mut prop_bag)
            .map_err(|e| format!("WIC CreateNewFrame failed: {e}"))?;
        let frame_encode = frame_encode.ok_or("WIC CreateNewFrame returned None")?;

        if let Some(ref bag) = prop_bag {
            let prop_name = w!("ImageQuality");
            let prop = PROPBAG2 {
                pstrName: PWSTR(prop_name.as_ptr() as *mut u16),
                ..Default::default()
            };
            let val = VARIANT::from(quality_f32);
            let _ = bag.Write(1, &prop, &val);
        }

        frame_encode
            .Initialize(prop_bag.as_ref())
            .map_err(|e| format!("WIC frame Initialize failed: {e}"))?;
        frame_encode
            .SetSize(out_w, out_h)
            .map_err(|e| format!("WIC SetSize failed: {e}"))?;
        let mut pixel_format: GUID = GUID_WICPixelFormat24bppBGR;
        frame_encode
            .SetPixelFormat(&mut pixel_format)
            .map_err(|e| format!("WIC SetPixelFormat failed: {e}"))?;

        frame_encode
            .WritePixels(out_h, out_w * 3, bgr_buf.as_slice())
            .map_err(|e| format!("WIC WritePixels failed: {e}"))?;
        frame_encode
            .Commit()
            .map_err(|e| format!("WIC frame Commit failed: {e}"))?;
        encoder
            .Commit()
            .map_err(|e| format!("WIC encoder Commit failed: {e}"))?;

        let mut stat = STATSTG::default();
        stream
            .Stat(&mut stat, STATFLAG_NONAME)
            .map_err(|e| format!("IStream Stat failed: {e}"))?;
        let len = usize::try_from(stat.cbSize).unwrap_or(0);
        let mut out = Vec::with_capacity(len);
        let copied_direct = if len == 0 {
            true
        } else if let Ok(hglobal) = GetHGlobalFromStream(&stream) {
            let ptr = GlobalLock(hglobal);
            if !ptr.is_null() {
                out.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>(), len));
                let _ = GlobalUnlock(hglobal);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !copied_direct {
            stream
                .Seek(0, STREAM_SEEK_SET, None)
                .map_err(|e| format!("IStream Seek failed: {e}"))?;
            out.resize(len, 0);
            let mut read = 0u32;
            stream
                .Read(out.as_mut_ptr().cast(), len as u32, Some(&mut read))
                .ok()
                .map_err(|e| format!("IStream Read failed: {e}"))?;
            out.truncate(read as usize);
        }
        Ok((out_w, out_h, out))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_mask_exemptions_require_a_known_owner_and_class() {
        for class in [
            "Progman",
            "WorkerW",
            "Shell_TrayWnd",
            "Shell_SecondaryTrayWnd",
        ] {
            assert!(known_shell_window(Some(8), Some(8), || class.into()));
            assert!(!known_shell_window(Some(9), Some(8), || class.into()));
            assert!(!known_shell_window(None, None, || class.into()));
        }
        assert!(!known_shell_window(Some(8), Some(8), String::new));
        assert!(!known_shell_window(Some(8), Some(8), || "CabinetWClass".into()));
    }

    #[test]
    fn unknown_visible_process_masks_overlapping_pixels() {
        let rect = CaptureRect::centered_around(50, 50, 2, 2);
        for image in [Err(()), Ok(""), Ok("keepass.exe")] {
            let mut masks = Vec::new();
            collect_visible_mask(&mut masks, image, "Notes", || Ok([45, 45, 55, 55])).unwrap();
            let patch = masked_patch(rect, vec![255; 16], Ok(masks)).unwrap();
            assert!(patch.redacted);
            assert_eq!(patch.bgra, [0, 0, 0, 255].repeat(4));
            assert!(!patch.matches_patch(&patch));
        }
        let mut masks = Vec::new();
        collect_visible_mask(&mut masks, Ok("notepad.exe"), "Notes", || unreachable!()).unwrap();
        assert!(masks.is_empty());
    }

    #[test]
    fn unknown_visible_process_without_bounds_rejects_capture() {
        let mut masks = Vec::new();
        let inventory = collect_visible_mask(&mut masks, Err(()), "Notes", || {
            Err("Missing window bounds".into())
        })
        .map(|()| masks);
        assert!(inventory.is_err());
        let rect = CaptureRect::centered_around(50, 50, 2, 2);
        assert!(matches!(
            masked_patch(rect, vec![255; 16], inventory),
            Err(WinError::PrivacyBlocked(_))
        ));
    }

    #[test]
    fn incomplete_mask_inventory_cannot_produce_a_clean_patch() {
        let rect = CaptureRect::centered_around(50, 50, 2, 2);
        for reason in ["EnumWindows failed", "Missing protected window bounds"] {
            assert!(matches!(
                masked_patch(rect, vec![0; 16], Err(reason.into())),
                Err(WinError::PrivacyBlocked(message)) if message == reason
            ));
        }
        assert!(
            !masked_patch(rect, vec![0; 16], Ok(vec![]))
                .unwrap()
                .redacted
        );
    }

    #[test]
    fn any_padded_blackout_invalidates_even_identical_black_pixels() {
        let rect = CaptureRect {
            x: -10,
            y: 20,
            width: 2,
            height: 2,
        };
        let mut patch = PatchDigest::from_bgra(rect, [0, 0, 0, 255].repeat(4)).unwrap();
        let clean = patch.clone();
        assert!(!redact_region(&mut patch.bgra, rect, &[[-4, 20, 0, 21]]));
        patch.redacted = redact_region(&mut patch.bgra, rect, &[[-5, 20, 0, 21]]);
        assert!(patch.redacted);
        assert_eq!(patch.bgra, clean.bgra);
        assert!(!patch.matches_patch(&patch));
        assert!(!patch.matches_patch(&clean));
        assert!(!clean.matches_patch(&patch));
    }

    #[test]
    fn password_manager_detection_and_4px_blackout() {
        assert!(is_password_manager_window(
            r"C:\Program Files\1Password\1Password.exe",
            "1Password"
        ));
        assert!(is_password_manager_window(
            r"C:\Windows\explorer.exe",
            "Credential Manager"
        ));
        assert!(!is_password_manager_window(
            r"C:\Windows\System32\notepad.exe",
            "notes.txt"
        ));

        let mut bgra = vec![0xFFu8; 20 * 20 * 4];
        redact_password_rects(&mut bgra, 20, 20, &[[8, 8, 12, 12]]);
        // (4,4) is inside +4px margin -> #000000.
        let inside = (4 * 20 + 4) * 4;
        assert_eq!(&bgra[inside..inside + 4], &[0, 0, 0, 255]);
        // (3,3) is outside margin -> untouched.
        let outside = (3 * 20 + 3) * 4;
        assert_eq!(&bgra[outside..outside + 4], &[255, 255, 255, 255]);
    }

    #[test]
    fn idle_skip_respects_dirty_and_move_rects() {
        assert!(!should_emit_frame(&[], 0, false));
        assert!(!should_emit_frame(&[[0, 0, 0, 0]], 0, false));
        assert!(should_emit_frame(&[], 1, false));
        assert!(should_emit_frame(&[[10, 10, 50, 50]], 0, false));
        assert!(should_emit_frame(&[], 0, true));
    }

    #[test]
    fn patch_digest_extraction_and_drift_detection() {
        let frame_w = 320u32;
        let frame_h = 200u32;
        let frame = vec![42u8; (frame_w * frame_h * 4) as usize];
        let rect = CaptureRect::centered_around(160, 100, PATCH_WIDTH, PATCH_HEIGHT);
        assert_eq!(
            rect,
            CaptureRect {
                x: 40,
                y: 46,
                width: 240,
                height: 108
            }
        );

        let baseline = extract_bgra_patch(&frame, frame_w, frame_h, [0, 0], rect).unwrap();
        let identical = extract_bgra_patch(&frame, frame_w, frame_h, [0, 0], rect).unwrap();
        assert_eq!(baseline.hash, identical.hash);
        assert!(baseline.matches_patch(&identical));

        // Large visual shift inside patch -> drift detected.
        let mut drifted_frame = frame.clone();
        for y in 70..110 {
            for x in 120..180 {
                let idx = (y * frame_w as usize + x) * 4;
                drifted_frame[idx] = 240;
                drifted_frame[idx + 1] = 240;
                drifted_frame[idx + 2] = 240;
            }
        }
        let drifted = extract_bgra_patch(&drifted_frame, frame_w, frame_h, [0, 0], rect).unwrap();
        assert_ne!(baseline.hash, drifted.hash);
        assert!(!baseline.matches_patch(&drifted));

        // Zero-sized or out-of-bounds patch rejected fail-closed.
        assert!(
            capture_target_patch(CaptureRect {
                x: 0,
                y: 0,
                width: 0,
                height: 10
            })
            .is_err()
        );
        assert!(
            extract_bgra_patch(
                &frame,
                frame_w,
                frame_h,
                [0, 0],
                CaptureRect {
                    x: 300,
                    y: 190,
                    width: 64,
                    height: 64,
                }
            )
            .is_none()
        );
    }

    #[test]
    fn desktop_vision_capture_scaling_and_multi_monitor_mapping() {
        // Aspect-preserving downscale dimensions.
        assert_eq!(compute_scaled_dimensions(2560, 1440, 1280), (1280, 720));
        assert_eq!(compute_scaled_dimensions(1920, 1080, 1280), (1280, 720));
        assert_eq!(compute_scaled_dimensions(1024, 768, 1280), (1024, 768));
        assert_eq!(compute_scaled_dimensions(3840, 2160, 0), (1280, 720));

        // Verify bilinear downscaler matches compute_scaled_dimensions.
        let src = vec![0x80u8; 640 * 360 * 4];
        let mut scaled = Vec::new();
        let dims = downscale_bgra_bilinear_into(&src, 640, 360, 320, &mut scaled).unwrap();
        assert_eq!(dims, compute_scaled_dimensions(640, 360, 320));
        assert_eq!(scaled.len(), 320 * 180 * 4);

        // Multi-monitor negative-origin mapping (secondary monitor left of primary).
        let cap = DesktopVisionCapture {
            frame: CapturedFrame {
                width: 1280,
                height: 720,
                jpeg_bytes: Vec::new(),
                secure_desktop_active: false,
                is_private_mode: false,
            },
            monitor_rect: [-2560, 0, 0, 1440],
        };
        assert_eq!(cap.monitor_size(), (2560, 1440));
        assert_eq!(cap.map_norm1000_to_screen(0, 0), (-2560, 0));
        assert_eq!(cap.map_norm1000_to_screen(500, 500), (-1280, 720));
        // Grid 1000 stays on the last pixel of this monitor (-1, 1439), never spilling onto x=0.
        assert_eq!(cap.map_norm1000_to_screen(1000, 1000), (-1, 1439));
        // Frame pixel mapping back to full physical coordinates.
        assert_eq!(cap.map_frame_px_to_screen(0, 0), (-2560, 0));
        assert_eq!(cap.map_frame_px_to_screen(640, 360), (-1280, 720));

        // Close-up zoom crop clamping strictly inside monitor_rect.
        let clamped = clamp_zoom_crop_rect([0, 0, 1920, 1080], 1800, 950, 320, 240).unwrap();
        assert_eq!(
            clamped,
            CaptureRect {
                x: 1600,
                y: 840,
                width: 320,
                height: 240
            }
        );
        let neg_crop = cap.map_norm1000_zoom_box(500, 250, 250, 250);
        assert_eq!(
            neg_crop,
            CaptureRect {
                x: -1280,
                y: 360,
                width: 640,
                height: 360
            }
        );
        assert!(clamp_zoom_crop_rect([0, 0, 1920, 1080], 10, 10, 0, 100).is_err());
        assert!(clamp_zoom_crop_rect([100, 0, 100, 1080], 10, 10, 100, 100).is_err());

        // Hybrid-GPU black-frame detection.
        assert!(is_all_black_bgra(&[]));
        assert!(is_all_black_bgra(&[0, 0, 0, 255, 0, 0, 0, 255]));
        assert!(!is_all_black_bgra(&[0, 0, 0, 255, 0, 1, 0, 255]));
    }

    #[test]
    fn receiver_counts_delivery_separately_from_visible_change() {
        let mut received = 0;
        for (sample, stable) in [
            ([9, 9, 9, 9], false),
            ([5, 9, 9, 9], false),
            ([5, 5, 5, 5], true),
        ] {
            let mut machine = VisualSettleMachine::new(9, 50);
            received += 1;
            for (i, hash) in sample.into_iter().enumerate() {
                machine.observe(i as u64 * 40, hash);
            }
            assert_eq!(machine.report(120).settled, stable);
        }
        assert_eq!(received, 3);
    }

    #[test]
    fn visual_settle_state_machine_reacts_resets_on_animation_and_settles() {
        use std::cell::Cell;

        let abort = AtomicBool::new(false);
        let clock = Cell::new(0u64);
        // Timeline: unchanged at t=0, animates H1 -> H2 -> H3, then stays quiet at H3.
        let samples = [100u64, 200, 300, 400, 400, 400, 400];
        let mut idx = 0usize;
        let report = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 1000,
                quiet_ms: 90,
                cadence_ms: 35,
            },
            &abort,
            || clock.get(),
            || {
                let h = samples[idx.min(samples.len() - 1)];
                idx += 1;
                Ok(h)
            },
            |ms| clock.set(clock.get() + ms),
        );
        assert!(report.reacted);
        assert!(report.settled);
        // t=0:100, t=35:200(react), t=70:300(anim), t=105:400(anim), t=140:400(q1), t=175:400(q2, dt=70<90), t=195:400(q3, dt=90>=90)
        assert_eq!(report.elapsed_ms, 195);
        assert_eq!(report.frames_checked, 7);
    }

    #[test]
    fn visual_settle_requires_two_consecutive_quiet_frames_even_with_zero_quiet_ms() {
        use std::cell::Cell;

        let abort = AtomicBool::new(false);
        let clock = Cell::new(0u64);
        let samples = [200u64, 200, 200];
        let mut idx = 0usize;
        let report = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 500,
                quiet_ms: 0,
                cadence_ms: 35,
            },
            &abort,
            || clock.get(),
            || {
                let h = samples[idx.min(samples.len() - 1)];
                idx += 1;
                Ok(h)
            },
            |ms| clock.set(clock.get() + ms),
        );
        assert!(report.reacted);
        assert!(report.settled);
        // t=0:200(react,q0), t=35:200(q1), t=70:200(q2 -> settled)
        assert_eq!(report.frames_checked, 3);
        assert_eq!(report.elapsed_ms, 70);
    }

    #[test]
    fn visual_settle_reports_no_reaction_cap_and_immediate_abort() {
        use std::cell::Cell;

        // Never reacts before max_wait_ms.
        let abort = AtomicBool::new(false);
        let clock = Cell::new(0u64);
        let no_react = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 777,
                max_wait_ms: 105,
                quiet_ms: 90,
                cadence_ms: 35,
            },
            &abort,
            || clock.get(),
            || Ok(777),
            |ms| clock.set(clock.get() + ms),
        );
        assert!(!no_react.reacted);
        assert!(!no_react.settled);
        assert_eq!(no_react.elapsed_ms, 105);
        assert!(no_react.frames_checked >= 3);

        // Reacts continuously until max_wait_ms -> reacted=true, settled=false.
        let clock2 = Cell::new(0u64);
        let mut seq = 1u64;
        let spinning = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 0,
                max_wait_ms: 105,
                quiet_ms: 90,
                cadence_ms: 35,
            },
            &abort,
            || clock2.get(),
            || {
                let v = seq;
                seq += 1;
                Ok(v)
            },
            |ms| clock2.set(clock2.get() + ms),
        );
        assert!(spinning.reacted);
        assert!(!spinning.settled);
        assert_eq!(spinning.elapsed_ms, 105);

        // Aborted immediately on Esc/Stop.
        let abort_now = AtomicBool::new(true);
        let aborted = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 1000,
                quiet_ms: 90,
                cadence_ms: 35,
            },
            &abort_now,
            || 0,
            || panic!("must not sample when already aborted"),
            |_| panic!("must not sleep when already aborted"),
        );
        assert!(!aborted.reacted);
        assert!(!aborted.settled);
        assert_eq!(aborted.frames_checked, 0);

        // Aborted mid-sleep wakes within <= 10ms slice.
        let abort_mid = AtomicBool::new(false);
        let clock3 = Cell::new(0u64);
        let mut polls = 0u32;
        let mid = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 1000,
                quiet_ms: 90,
                cadence_ms: 35,
            },
            &abort_mid,
            || clock3.get(),
            || {
                polls += 1;
                Ok(200)
            },
            |ms| {
                let next = clock3.get() + ms;
                clock3.set(next);
                if next >= 10 {
                    abort_mid.store(true, Ordering::Release);
                }
            },
        );
        assert!(mid.reacted);
        assert!(!mid.settled);
        assert_eq!(polls, 1);
        assert_eq!(mid.elapsed_ms, 10);
    }

    #[test]
    fn fast_rgb_hash_ignores_alpha_and_detects_single_pixel_change() {
        let mut frame_a = vec![0u8; 32 * 4 + 12]; // 35 pixels (4 full 32B blocks + 3 tail pixels)
        for (i, px) in frame_a.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = (i * 7) as u8;
            px[1] = (i * 13) as u8;
            px[2] = (i * 29) as u8;
            px[3] = 0x00;
        }
        let mut frame_b = frame_a.clone();
        for px in frame_b.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        assert_eq!(hash_bgra_rgb_fast(&frame_a), hash_bgra_rgb_fast(&frame_b));

        // Flip 1 bit in an aligned block pixel -> different hash.
        let mut mutated_block = frame_a.clone();
        mutated_block[10 * 4 + 1] ^= 1;
        assert_ne!(
            hash_bgra_rgb_fast(&frame_a),
            hash_bgra_rgb_fast(&mutated_block)
        );

        // Flip 1 bit in a tail pixel -> different hash.
        let mut mutated_tail = frame_a.clone();
        let last_px = frame_a.len() - 4;
        mutated_tail[last_px + 2] ^= 1;
        assert_ne!(
            hash_bgra_rgb_fast(&frame_a),
            hash_bgra_rgb_fast(&mutated_tail)
        );
    }

    #[test]
    fn fused_bgra_to_bgr_downscalers_cover_1x_1_5x_2x_3x_and_area_box() {
        // Vision width clamping guarantees 1440p/4K never bypass the 1280px cap.
        assert_eq!(clamp_vision_max_width(0), DEFAULT_VISION_MAX_WIDTH);
        assert_eq!(clamp_vision_max_width(2560), MAX_CAPTURE_WIDTH_PX);
        assert_eq!(clamp_vision_max_width(3840), MAX_CAPTURE_WIDTH_PX);
        assert_eq!(clamp_vision_max_width(1280), 1280);
        assert_eq!(clamp_vision_max_width(960), 960);

        // 1x direct BGRA -> BGR strip (no downscale).
        let src_1x = [10u8, 20, 30, 0xFF, 40, 50, 60, 0x00];
        let mut bgr = Vec::new();
        assert_eq!(
            prepare_bgr_for_jpeg(&src_1x, 2, 1, Some(1280), &mut bgr).unwrap(),
            (2, 1)
        );
        assert_eq!(bgr, vec![10, 20, 30, 40, 50, 60]);

        // Exact 2x2 fast-path matches bilinear RGB bit-for-bit.
        let (w2, h2) = (8u32, 4u32);
        let mut src_2x = vec![0u8; (w2 * h2 * 4) as usize];
        for (i, px) in src_2x.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = ((i * 19) % 256) as u8;
            px[1] = ((i * 37) % 256) as u8;
            px[2] = ((i * 73) % 256) as u8;
            px[3] = 255;
        }
        let mut ref_bgra = Vec::new();
        assert_eq!(
            downscale_bgra_bilinear_into(&src_2x, w2, h2, 4, &mut ref_bgra),
            Some((4, 2))
        );
        assert_eq!(
            prepare_bgr_for_jpeg(&src_2x, w2, h2, Some(4), &mut bgr).unwrap(),
            (4, 2)
        );
        let expected_2x: Vec<u8> = ref_bgra
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        assert_eq!(bgr, expected_2x);

        // Exact 3x3 box fast-path (4K -> 1280 proportion): a single 1px white UI stroke on the
        // outer edge of a 3x3 cell must contribute (~28), never drop out like point sampling.
        let mut src_3x = vec![0u8; 9 * 6 * 4];
        src_3x[0] = 255;
        src_3x[1] = 255;
        src_3x[2] = 255;
        src_3x[3] = 255;
        assert_eq!(
            prepare_bgr_for_jpeg(&src_3x, 9, 6, Some(3), &mut bgr).unwrap(),
            (3, 2)
        );
        assert_eq!(&bgr[0..3], &[28, 28, 28]);
        assert_eq!(&bgr[3..6], &[0, 0, 0]);

        // >2x non-integer area box (ultrawide proportion 11x6 -> 4x2): solid color stays exact.
        let src_area = [12u8, 134, 210, 255].repeat(11 * 6);
        assert_eq!(
            prepare_bgr_for_jpeg(&src_area, 11, 6, Some(4), &mut bgr).unwrap(),
            (4, 2)
        );
        assert_eq!(bgr, [12u8, 134, 210].repeat(8));

        // 1.5x fused bilinear (1080p -> 720p proportion 6x4 -> 4x2) matches bilinear RGB exact.
        let (w15, h15) = (6u32, 4u32);
        let mut src_15 = vec![0u8; (w15 * h15 * 4) as usize];
        for (i, px) in src_15.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = ((i * 23) % 256) as u8;
            px[1] = ((i * 53) % 256) as u8;
            px[2] = ((i * 97) % 256) as u8;
            px[3] = 255;
        }
        let mut ref_15 = Vec::new();
        assert_eq!(
            downscale_bgra_bilinear_into(&src_15, w15, h15, 4, &mut ref_15),
            Some((4, 2))
        );
        assert_eq!(
            prepare_bgr_for_jpeg(&src_15, w15, h15, Some(4), &mut bgr).unwrap(),
            (4, 2)
        );
        let expected_15: Vec<u8> = ref_15
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        assert_eq!(bgr, expected_15);
    }

    #[test]
    fn visual_settle_compensates_sample_cost_and_respects_wall_clock_wake_deadline() {
        use std::cell::Cell;

        let abort = AtomicBool::new(false);
        let clock = Cell::new(0u64);
        // Simulate a 10ms capture per poll on a 20ms cadence with immediate reaction at poll 1.
        // Without sample-cost compensation each cycle would take 30ms instead of 20ms.
        let report = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 500,
                quiet_ms: 60,
                cadence_ms: 20,
            },
            &abort,
            || clock.get(),
            || {
                clock.set(clock.get() + 10);
                Ok(200)
            },
            |ms| clock.set(clock.get() + ms),
        );
        assert!(report.reacted);
        assert!(report.settled);
        // Poll 1: 0..10 (react, last_change=10), wait 10 -> 20
        // Poll 2: 20..30 (q1, dt=20), wait 10 -> 40
        // Poll 3: 40..50 (q2, dt=40), wait 10 -> 60
        // Poll 4: 60..70 (q3, dt=60 >= 60) -> settled at 70ms!
        assert_eq!(report.elapsed_ms, 70);
        assert_eq!(report.frames_checked, 4);

        // Simulate Windows 16ms timer oversleep on sleep(10): wall-clock wake deadline must exit
        // immediately after 1 oversleep instead of issuing extra fixed 10ms sleep slices.
        let clock2 = Cell::new(0u64);
        let mut sleep_calls = 0u32;
        let report2 = wait_for_visual_settle_with(
            SettleParams {
                baseline_hash: 100,
                max_wait_ms: 500,
                quiet_ms: 30,
                cadence_ms: 15,
            },
            &abort,
            || clock2.get(),
            || Ok(200),
            |_requested| {
                sleep_calls += 1;
                clock2.set(clock2.get() + 16);
            },
        );
        assert!(report2.reacted);
        assert!(report2.settled);
        // Poll 1 @0 (react) -> 1 oversleep(16) >= 15 -> Poll 2 @16 (q1, rem=14) -> 1 oversleep(16) -> Poll 3 @32 (q2, dt=32>=30 -> settled!)
        assert_eq!(sleep_calls, 2);
        assert_eq!(report2.elapsed_ms, 32);
    }

    #[test]
    fn explorer_title_check_shortcut_matches_password_manager_rules() {
        assert!(exe_requires_title_for_password_check("explorer"));
        assert!(exe_requires_title_for_password_check("explorer.exe"));
        assert!(exe_requires_title_for_password_check(
            r"C:\Windows\EXPLORER.EXE"
        ));
        assert!(!exe_requires_title_for_password_check(
            r"C:\Windows\System32\notepad.exe"
        ));
        assert!(!exe_requires_title_for_password_check(
            r"C:\Program Files\1Password\1Password.exe"
        ));
    }

    #[cfg(windows)]
    #[test]
    fn wic_jpeg_encode_roundtrips_high_res_downscale_cleanly() {
        // Verify 1440p (2x2 box) and 4K (3x3 box) both downscale to 1280x720 with valid JPEG
        // markers, compact payloads, and zero allocation into unused scaled_buf.
        for (w, h) in [(2560u32, 1440u32), (3840u32, 2160u32)] {
            let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
            for y in 0..(h as usize) {
                let row_off = y * (w as usize) * 4;
                for x in (0..(w as usize)).step_by(16) {
                    let off = row_off + x * 4;
                    bgra[off] = (x & 0xFF) as u8;
                    bgra[off + 1] = (y & 0xFF) as u8;
                    bgra[off + 2] = 0xE0;
                    bgra[off + 3] = 0xFF;
                }
            }
            let mut scaled_buf = Vec::new();
            let mut bgr_buf = Vec::new();
            let (out_w, out_h, jpeg) = encode_bgra_jpeg_wic_with_options(
                &bgra,
                w,
                h,
                Some(DEFAULT_VISION_MAX_WIDTH),
                DEFAULT_VISION_JPEG_QUALITY,
                &mut scaled_buf,
                &mut bgr_buf,
            )
            .expect("WIC JPEG encode should succeed");
            assert_eq!((out_w, out_h), (1280, 720));
            assert!(
                scaled_buf.is_empty(),
                "fused downscaler must not allocate scaled_buf"
            );
            assert!(jpeg.len() > 256 && jpeg.len() < 512 * 1024);
            assert_eq!(&jpeg[..2], &[0xFF, 0xD8], "missing JPEG SOI marker");
            assert_eq!(
                &jpeg[jpeg.len() - 2..],
                &[0xFF, 0xD9],
                "missing JPEG EOI marker"
            );
        }
    }

    #[test]
    fn pack_strided_bgra_rows_handles_tight_and_larger_dib_subrects() {
        // 4x2 DIB (stride = 16 bytes), extracting a 2x2 top-left sub-rect.
        let mut src = Vec::new();
        for row in 0u8..2 {
            for col in 0u8..4 {
                src.extend_from_slice(&[row * 10 + col, 1, 2, 0]);
            }
        }
        let mut dst = Vec::new();
        pack_strided_bgra_rows(&src, 16, 2, 2, true, &mut dst);
        assert_eq!(
            dst,
            vec![
                0, 1, 2, 0xFF, 1, 1, 2, 0xFF, // row 0, cols 0..2
                10, 1, 2, 0xFF, 11, 1, 2, 0xFF, // row 1, cols 0..2
            ]
        );

        // Exact stride preserves alpha when set_opaque_alpha is false.
        let exact = vec![5, 6, 7, 0x40, 8, 9, 10, 0x80];
        pack_strided_bgra_rows(&exact, 8, 2, 1, false, &mut dst);
        assert_eq!(dst, exact);
    }

    #[test]
    fn vision_fingerprint_computes_exact_diff_pct_and_changed_region_norm_bbox() {
        let w = 128u32;
        let h = 72u32;
        let mut before = vec![240u8; (w * h * 4) as usize];
        let mut after = before.clone();
        // Paint a dark rectangle in the middle-right quadrant [x: 64..96, y: 18..54].
        for y in 18..54 {
            for x in 64..96 {
                let idx = ((y * w + x) * 4) as usize;
                after[idx] = 20;
                after[idx + 1] = 20;
                after[idx + 2] = 20;
                after[idx + 3] = 255;
            }
        }
        let fp_a = VisionFingerprint::from_bgra(&before, w, h).unwrap();
        let fp_b = VisionFingerprint::from_bgra(&after, w, h).unwrap();
        let identical = fp_a.diff(&fp_a);
        assert_eq!(identical.diff_pct, 0.0);
        assert!(identical.changed_bbox_norm.is_none());

        let changed = fp_a.diff(&fp_b);
        // 1/4 width * 1/2 height = 12.5% changed area
        assert!(
            (changed.diff_pct - 12.5).abs() < 1.0,
            "got {}",
            changed.diff_pct
        );
        let bbox = changed.changed_bbox_norm.expect("changed bbox");
        assert!(bbox[0] >= 480 && bbox[0] <= 520, "x1={}", bbox[0]);
        assert!(bbox[1] >= 230 && bbox[1] <= 270, "y1={}", bbox[1]);
        assert!(bbox[2] >= 730 && bbox[2] <= 770, "x2={}", bbox[2]);
        assert!(bbox[3] >= 730 && bbox[3] <= 770, "y2={}", bbox[3]);

        // Erasing back to `before` restores 0.0% diff.
        before[0] = 240;
        let restored = fp_a.diff(&VisionFingerprint::from_bgra(&before, w, h).unwrap());
        assert_eq!(restored.diff_pct, 0.0);
    }

    #[cfg(windows)]
    #[test]
    fn cached_wic_factory_reuses_same_com_instance_on_thread() {
        use windows::core::Interface;

        let ptr1 = with_cached_wic_factory(|f| Ok(f.as_raw() as usize)).unwrap();
        let ptr2 = with_cached_wic_factory(|f| Ok(f.as_raw() as usize)).unwrap();
        assert_ne!(ptr1, 0);
        assert_eq!(ptr1, ptr2, "thread-local WIC factory must be reused");
    }
}
