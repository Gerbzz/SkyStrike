use std::sync::{Arc, RwLock};

use bytes::Bytes;
use skystrike_core::CapturedFrame;
use skystrike_core::patch::{PATCH_HEIGHT, PATCH_WIDTH, patch_matches};

use crate::WinError;

/// Maximum single drift-patch edge length (px) accepted by [`capture_target_patch`].
pub const MAX_PATCH_EDGE_PX: u32 = 4096;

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
        use windows::Win32::Graphics::Gdi::{
            BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleDC, CreateDIBSection,
            DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, HGDIOBJ, ReleaseDC, SRCCOPY,
            SelectObject,
        };

        let w = rect.width as i32;
        let h = rect.height as i32;
        let byte_len = (rect.width as usize)
            .saturating_mul(rect.height as usize)
            .saturating_mul(4);

        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return Err(WinError::Os("GetDC(None) failed".into()));
            }
            let mem_dc = CreateCompatibleDC(Some(screen_dc));
            if mem_dc.is_invalid() {
                let _ = ReleaseDC(None, screen_dc);
                return Err(WinError::Os("CreateCompatibleDC failed".into()));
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
            let dib = match CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            {
                Ok(bmp) => bmp,
                Err(e) => {
                    let _ = DeleteDC(mem_dc);
                    let _ = ReleaseDC(None, screen_dc);
                    return Err(WinError::Os(format!("CreateDIBSection failed: {e}")));
                }
            };
            if dib.is_invalid() || bits.is_null() {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return Err(WinError::Os(
                    "CreateDIBSection returned invalid bitmap".into(),
                ));
            }

            let old_obj = SelectObject(mem_dc, HGDIOBJ(dib.0));
            if old_obj.is_invalid() {
                let _ = DeleteObject(HGDIOBJ(dib.0));
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return Err(WinError::Os("Could not select the capture bitmap".into()));
            }
            let blit_res = BitBlt(mem_dc, 0, 0, w, h, Some(screen_dc), rect.x, rect.y, SRCCOPY);
            let bgra = if blit_res.is_ok() && GdiFlush().as_bool() {
                let src = std::slice::from_raw_parts(bits as *const u8, byte_len);
                let mut buf = src.to_vec();
                for px in buf.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
                Ok(buf)
            } else {
                Err(WinError::Os(format!(
                    "BitBlt patch ({}, {}, {}x{}) failed",
                    rect.x, rect.y, rect.width, rect.height
                )))
            };

            let _ = SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(HGDIOBJ(dib.0));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);

            masked_patch(rect, bgra?, visible_password_manager_rects_win())
        }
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

    const FP_SHIFT: u32 = 8;
    const FP_ONE: u64 = 1 << FP_SHIFT;
    const FP_ONE_U32: u32 = 1 << FP_SHIFT;
    const FP_HALF: u64 = FP_ONE / 2;
    const FP_HALF_SQ: u32 = 1 << (FP_SHIFT * 2 - 1);

    let max_src_x_fp = ((width - 1) as u64) << FP_SHIFT;
    let max_src_y_fp = ((height - 1) as u64) << FP_SHIFT;

    let x_lut: Vec<(usize, usize, u32)> = (0..dst_w)
        .map(|dx| {
            let num = (2 * dx as u64 + 1) * (width as u64) * FP_HALF;
            let src_x_fp = (num / dst_w as u64)
                .saturating_sub(FP_HALF)
                .min(max_src_x_fp);
            let x0 = (src_x_fp >> FP_SHIFT) as usize;
            let x1 = (x0 + 1).min(width as usize - 1);
            let fx = (src_x_fp & (FP_ONE - 1)) as u32;
            (x0 * 4, x1 * 4, fx)
        })
        .collect();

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

        for (dx, &(x0_off, x1_off, fx)) in x_lut.iter().enumerate() {
            let inv_fx = FP_ONE_U32 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;
            let dst_off = dx * 4;
            for c in 0..4 {
                let v = (row0[x0_off + c] as u32) * w00
                    + (row0[x1_off + c] as u32) * w10
                    + (row1[x0_off + c] as u32) * w01
                    + (row1[x1_off + c] as u32) * w11;
                dst_row[dst_off + c] = ((v + FP_HALF_SQ) >> (FP_SHIFT * 2)) as u8;
            }
        }
    }
    Some((dst_w, dst_h))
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
    #[cfg(windows)]
    state: Option<DxgiState>,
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
    move_buf: Vec<windows::Win32::Graphics::Dxgi::DXGI_OUTDUPL_MOVE_RECT>,
    dirty_buf: Vec<windows::Win32::Foundation::RECT>,
    dirty_rects_raw: Vec<[i32; 4]>,
    hdr_raw_buf: Vec<u8>,
    bgra_buf: Vec<u8>,
    frame_redactions: Vec<[i32; 4]>,
    scaled_buf: Vec<u8>,
    bgr_buf: Vec<u8>,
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
            #[cfg(windows)]
            state: None,
        }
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
                move_buf: Vec::new(),
                dirty_buf: Vec::new(),
                dirty_rects_raw: Vec::new(),
                hdr_raw_buf: Vec::new(),
                bgra_buf: Vec::new(),
                frame_redactions: Vec::new(),
                scaled_buf: Vec::new(),
                bgr_buf: Vec::new(),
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
                    for y in 0..(height as usize) {
                        let src = std::slice::from_raw_parts(base.add(y * pitch), bgra_stride);
                        let dst = &mut state.bgra_buf[y * bgra_stride..(y + 1) * bgra_stride];
                        dst.copy_from_slice(src);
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
                    jpeg_bytes: Bytes::from(jpeg_bytes).to_vec(),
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
        }
        result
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
            // A caption cannot make a failed process lookup safe.
            let tlen = if image.is_ok() {
                GetWindowTextLengthW(hwnd)
            } else {
                0
            };
            let title = if tlen > 0 {
                let mut tbuf = vec![0u16; (tlen as usize) + 1];
                let copied = GetWindowTextW(hwnd, &mut tbuf);
                String::from_utf16_lossy(&tbuf[..copied.max(0) as usize])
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
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR,
        IWICBitmapEncoder, IWICImagingFactory, WICBitmapEncoderNoCache,
    };
    use windows::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, PROPBAG2};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, IStream,
        STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::core::{GUID, PWSTR, w};

    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("WIC factory failed: {e}"))?;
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
            let val = VARIANT::from(0.78_f32);
            let _ = bag.Write(1, &prop, &val);
        }

        let (scaled, out_w, out_h): (&[u8], u32, u32) = if let Some((w, h)) =
            downscale_bgra_bilinear_into(bgra, width, height, MAX_CAPTURE_WIDTH_PX, scaled_buf)
        {
            (scaled_buf.as_slice(), w, h)
        } else {
            (bgra, width, height)
        };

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

        let px_count = (out_w as usize) * (out_h as usize);
        bgr_buf.clear();
        bgr_buf.reserve(px_count * 3);
        for px in scaled.as_chunks::<4>().0.iter().take(px_count) {
            bgr_buf.push(px[0]);
            bgr_buf.push(px[1]);
            bgr_buf.push(px[2]);
        }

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
        stream
            .Seek(0, STREAM_SEEK_SET, None)
            .map_err(|e| format!("IStream Seek failed: {e}"))?;
        let mut out = vec![0u8; len];
        let mut read = 0u32;
        stream
            .Read(out.as_mut_ptr().cast(), len as u32, Some(&mut read))
            .ok()
            .map_err(|e| format!("IStream Read failed: {e}"))?;
        out.truncate(read as usize);
        Ok(out)
    }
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
}
