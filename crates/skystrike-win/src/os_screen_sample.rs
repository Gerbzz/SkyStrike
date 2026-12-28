//! Pure-Rust port of OpenSky's `screen-sample.js` and companion sampled screen-change
//! and visual-diff heuristics (`controls/detail.js`, `bar.js`, `controls/review.js`,
//! `controls/outcome.js`, `gemini.js`, and `codex.js`).
//!
//! Provides:
//! - Inward-rounded `0..1000` millicoordinate -> physical-pixel crop snapping ([`detail_rect`])
//!   and `<= 1440 px` max-edge overview (`0.78`) / detail (`0.92`) single-frame sampling
//!   ([`draw_screen_bgra`], [`detail_sample`], [`encode_sample_jpeg`]).
//! - Live monitor frame-burst detection and bounded `2`-frame / `120 ms` pre-capture settle
//!   planning ([`LiveSampleTracker`]).
//! - Display-bound frame stream deduplication with post-change `wait` single-settle emission
//!   ([`DisplayKeyInfo`], [`ScreenStreamDeduplicator`]).
//! - L1-RGB (`> 84`) visual diff heuristics: [`patch_matches_region`] (with `+4 px` field ring
//!   inflation and `360x108` hover-highlight exclusion), [`small_change`] (caret-rejecting subtle
//!   UI change detector), [`left_text`] (typed-glyph column/row spread verifier), and
//!   [`MovementTracker`] (3-frame `8x8` animated/video background isolator).
//! - Fast sampled column/row directional scroll & pane-motion verification ([`compare_scroll`],
//!   [`scroll_moved`]) and strided full-frame screen-change detection ([`sampled_frame_diff`],
//!   [`ScreenChangeDetector`]).

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// OpenSky normalized coordinate space (`0.0..=1000.0` thousandths of the screen).
pub const MILLI_SCALE: f64 = 1000.0;

/// Maximum longer-edge dimension (`1440 px`) for overview and close-up screen samples.
pub const MAX_SAMPLE_EDGE_PX: u32 = 1440;

/// Overview JPEG encoding quality (`0.78`) retained locally or streamed as full-screen context.
pub const OVERVIEW_JPEG_QUALITY: f32 = 0.78;

/// High-detail close-up JPEG encoding quality (`0.92`) sent to vision models during zoom.
pub const DETAIL_JPEG_QUALITY: f32 = 0.92;

/// Per-pixel L1 RGB delta threshold (`|dB| + |dG| + |dR| > 84`) separating UI changes from codec noise.
pub const L1_RGB_DIFF_THRESHOLD: i32 = 84;

/// Per-pixel L1 RGB noise floor (`gap > 8`) used by [`MovementTracker`] across 3-frame rounds.
pub const MOVEMENT_NOISE_FLOOR: i32 = 8;

/// Spatial tile edge (`8x8 px`) used by [`MovementTracker`] to mask lively/video regions.
pub const MOVEMENT_BLOCK_PX: u32 = 8;

/// Outer border margin (`+4 px`) included around normalized focus/input areas for focus rings.
pub const AREA_EDGE_PADDING_PX: i32 = 4;

/// Minimum allowed changed-pixel budget (`78 px`) for carets and minor jitter inside an area patch.
pub const FEW_CHANGED_PIXELS: usize = 78;

/// Maximum allowed changed-pixel ceiling (`320 px`) in [`patch_matches_region`].
pub const MAX_PATCH_CHANGED_PIXELS: usize = 320;

/// Permitted fraction (`0.3%`) of changed pixels before [`patch_matches_region`] reports drift.
pub const PATCH_CHANGED_FRACTION: f64 = 0.003;

/// Default click-neighborhood verification patch dimensions (`240x108 px`).
pub const CLICK_PATCH_WIDTH: u32 = 240;
pub const CLICK_PATCH_HEIGHT: u32 = 108;

/// Hover/highlight exclusion patch dimensions (`360x108 px`) around an exempted button click.
pub const BESIDE_PATCH_WIDTH: u32 = 360;
pub const BESIDE_PATCH_HEIGHT: u32 = 108;

/// Default pointer-tip spot dimensions (`32x16 px`) when no control bounding box is available.
pub const SMALL_SPOT_WIDTH: u32 = 32;
pub const SMALL_SPOT_HEIGHT: u32 = 16;

/// Minimum inter-sample interval (`800 ms`) for live monitor frame-burst detection.
pub const LIVE_BURST_MIN_ELAPSED_MS: u64 = 800;

/// Maximum inter-sample interval (`1500 ms`) for live monitor frame-burst detection and reuse.
pub const LIVE_BURST_MAX_ELAPSED_MS: u64 = 1500;

/// Minimum presented video frames (`8`) within the `800..=1500 ms` window indicating active motion.
pub const LIVE_BURST_MIN_FRAMES: u64 = 8;

/// Number of monitor frame callbacks (`2`) to await when a live burst precedes a capture request.
pub const MONITOR_SETTLE_FRAMES: u32 = 2;

/// Hard upper bound (`120 ms`) when waiting for a still or settling monitor to present new frames.
pub const MONITOR_SETTLE_TIMEOUT_MS: u64 = 120;

/// Default CPU time budget (`250 ms`) for [`compare_scroll`] before yielding `Indeterminate`.
pub const SCROLL_COMPARE_PATIENCE_MS: u64 = 250;

/// Errors returned by screen sampling, cropping, and visual diff primitives.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScreenSampleError {
    #[error("Invalid region")]
    InvalidRegion,
    #[error("invalid frame dimensions: {0}")]
    InvalidDimensions(String),
    #[error("Missing screen image.")]
    MissingScreenImage,
    #[error("Paused \u{b7} The target changed. Ask again.")]
    TargetChanged,
    #[error("JPEG screen sample encoding failed: {0}")]
    EncodeFailed(String),
}

/// Point in OpenSky's `0..=1000` normalized screen space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MilliPoint {
    pub x: f64,
    pub y: f64,
}

impl MilliPoint {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn is_valid_screen_point(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.x >= 0.0
            && self.y >= 0.0
            && self.x <= MILLI_SCALE
            && self.y <= MILLI_SCALE
    }
}

/// Rectangle in OpenSky's `0..=1000` normalized screen space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MilliBox {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl MilliBox {
    #[inline]
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite()
    }
}

/// Pixel-space rectangle within a native or downscaled frame (`x, y, width, height`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplePixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl SamplePixelRect {
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn contains_point(self, px: u32, py: u32) -> bool {
        px >= self.x
            && py >= self.y
            && px < self.x.saturating_add(self.width)
            && py < self.y.saturating_add(self.height)
    }
}

/// Inward-snapped native pixel rectangle paired with its exact drawn `0..1000` region.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetailRect {
    pub rect: SamplePixelRect,
    pub region: MilliBox,
}

/// Packed `BGRA8888` frame snapshot (`width * height * 4` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleFrame {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

impl SampleFrame {
    /// Creates a validated [`SampleFrame`] from packed `BGRA8888` bytes.
    pub fn new(width: u32, height: u32, bgra: Vec<u8>) -> Result<Self, ScreenSampleError> {
        let expected = expected_bgra_len(width, height)?;
        if bgra.len() != expected {
            return Err(ScreenSampleError::InvalidDimensions(format!(
                "expected {expected} BGRA bytes for {width}x{height}, got {}",
                bgra.len()
            )));
        }
        Ok(Self {
            width,
            height,
            bgra,
        })
    }

    /// Creates a solid-color `BGRA8888` frame filled with `pixel` (`[B, G, R, A]`).
    pub fn solid(width: u32, height: u32, pixel: [u8; 4]) -> Result<Self, ScreenSampleError> {
        let expected = expected_bgra_len(width, height)?;
        let mut bgra = vec![0u8; expected];
        for dst in bgra.as_chunks_mut::<4>().0 {
            dst.copy_from_slice(&pixel);
        }
        Ok(Self {
            width,
            height,
            bgra,
        })
    }

    /// Deterministic 64-bit FNV-1a digest over all packed `BGRA8888` bytes.
    pub fn digest(&self) -> u64 {
        fnv1a_64(&self.bgra)
    }

    /// Extracts a cropped [`SampleFrame`] sub-rectangle without scaling.
    pub fn crop(&self, rect: SamplePixelRect) -> Result<Self, ScreenSampleError> {
        validate_subrect(self.width, self.height, rect)?;
        let src_stride = (self.width as usize) * 4;
        let dst_stride = (rect.width as usize) * 4;
        let mut out = vec![0u8; dst_stride * (rect.height as usize)];
        for row in 0..(rect.height as usize) {
            let src_off = (rect.y as usize + row) * src_stride + (rect.x as usize) * 4;
            let dst_off = row * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&self.bgra[src_off..src_off + dst_stride]);
        }
        Ok(Self {
            width: rect.width,
            height: rect.height,
            bgra: out,
        })
    }
}

/// Rendered screen sample produced by [`draw_screen_bgra`].
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedSample {
    pub frame: SampleFrame,
    pub digest: u64,
    pub jpeg_quality: f32,
    pub detail: bool,
}

/// Paired full-screen overview and high-detail close-up frozen from the same source frame.
#[derive(Debug, Clone, PartialEq)]
pub struct DetailSample {
    /// Overview of the entire display (`<= 1440 px` max edge, `0.78` JPEG quality) kept locally
    /// for focus tracking and pre-click visual drift verification.
    pub frame: RenderedSample,
    /// High-detail close-up crop (`<= 1440 px` max edge, `0.92` JPEG quality) sent to the model.
    pub image: RenderedSample,
    /// Native pixel crop rectangle drawn into `image`.
    pub rect: SamplePixelRect,
    /// Exact back-projected `0..1000` normalized coordinates corresponding to `rect`.
    pub region: MilliBox,
}

#[inline]
fn expected_bgra_len(width: u32, height: u32) -> Result<usize, ScreenSampleError> {
    if width == 0 || height == 0 {
        return Err(ScreenSampleError::InvalidDimensions(
            "width and height must be non-zero".into(),
        ));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ScreenSampleError::InvalidDimensions("frame byte size overflow".into()))
}

#[inline]
fn validate_subrect(
    frame_w: u32,
    frame_h: u32,
    rect: SamplePixelRect,
) -> Result<(), ScreenSampleError> {
    if frame_w == 0 || frame_h == 0 || rect.width == 0 || rect.height == 0 {
        return Err(ScreenSampleError::InvalidRegion);
    }
    let right = rect
        .x
        .checked_add(rect.width)
        .ok_or(ScreenSampleError::InvalidRegion)?;
    let bottom = rect
        .y
        .checked_add(rect.height)
        .ok_or(ScreenSampleError::InvalidRegion)?;
    if right > frame_w || bottom > frame_h {
        return Err(ScreenSampleError::InvalidRegion);
    }
    Ok(())
}

/// Deterministic 64-bit FNV-1a hash over raw bytes.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// JavaScript `Math.round(x)` semantics (`floor(x + 0.5)`).
#[inline]
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// Computes the inward-snapped native pixel rectangle and exact back-projected `0..1000`
/// normalized region for `box_region` on a `width x height` frame (`detailRect` in
/// `screen-sample.js`).
///
/// Leading edges round up (`ceil`) and trailing edges round down (`floor`) so both crop
/// boundaries remain strictly inside the requested rectangle.
pub fn detail_rect(
    width: u32,
    height: u32,
    box_region: MilliBox,
) -> Result<DetailRect, ScreenSampleError> {
    if width == 0 || height == 0 || !box_region.is_finite() {
        return Err(ScreenSampleError::InvalidRegion);
    }
    let wf = f64::from(width);
    let hf = f64::from(height);
    let left = ((wf * box_region.x) / MILLI_SCALE).ceil();
    let top = ((hf * box_region.y) / MILLI_SCALE).ceil();
    let wide = ((wf * (box_region.x + box_region.w)) / MILLI_SCALE).floor() - left;
    let tall = ((hf * (box_region.y + box_region.h)) / MILLI_SCALE).floor() - top;

    if !(wide > 0.0
        && tall > 0.0
        && left >= 0.0
        && top >= 0.0
        && left + wide <= wf
        && top + tall <= hf)
    {
        return Err(ScreenSampleError::InvalidRegion);
    }

    let rect = SamplePixelRect {
        x: left as u32,
        y: top as u32,
        width: wide as u32,
        height: tall as u32,
    };
    let region = MilliBox {
        x: (left * MILLI_SCALE) / wf,
        y: (top * MILLI_SCALE) / hf,
        w: (wide * MILLI_SCALE) / wf,
        h: (tall * MILLI_SCALE) / hf,
    };
    Ok(DetailRect { rect, region })
}

/// Computes output canvas dimensions `(w, h)` scaled down proportionally so neither edge exceeds
/// `max_edge` (`drawScreen` in `screen-sample.js`).
pub fn draw_screen_dimensions(
    width: u32,
    height: u32,
    max_edge: u32,
) -> Result<(u32, u32), ScreenSampleError> {
    if width == 0 || height == 0 || max_edge == 0 {
        return Err(ScreenSampleError::InvalidDimensions(
            "width, height, and max_edge must be non-zero".into(),
        ));
    }
    let longest = f64::from(width.max(height));
    let scale = (f64::from(max_edge) / longest).min(1.0);
    let w = js_round(f64::from(width) * scale).max(1.0) as u32;
    let h = js_round(f64::from(height) * scale).max(1.0) as u32;
    Ok((w, h))
}

/// Crops `rect` out of `source` and scales it to fit within [`MAX_SAMPLE_EDGE_PX`] (`1440 px`),
/// tagging overview (`0.78`) vs close-up detail (`0.92`) JPEG quality (`drawScreen` in
/// `screen-sample.js`).
pub fn draw_screen_bgra(
    source: &SampleFrame,
    rect: SamplePixelRect,
    detail: bool,
) -> Result<RenderedSample, ScreenSampleError> {
    let _ = expected_bgra_len(source.width, source.height)?;
    if source.bgra.len() < (source.width as usize) * (source.height as usize) * 4 {
        return Err(ScreenSampleError::InvalidDimensions(
            "source BGRA buffer shorter than declared dimensions".into(),
        ));
    }
    validate_subrect(source.width, source.height, rect)?;
    let (dst_w, dst_h) = draw_screen_dimensions(rect.width, rect.height, MAX_SAMPLE_EDGE_PX)?;
    let frame = if dst_w == rect.width && dst_h == rect.height {
        source.crop(rect)?
    } else {
        resample_subrect_bilinear(source, rect, dst_w, dst_h)?
    };
    let digest = frame.digest();
    let jpeg_quality = if detail {
        DETAIL_JPEG_QUALITY
    } else {
        OVERVIEW_JPEG_QUALITY
    };
    Ok(RenderedSample {
        frame,
        digest,
        jpeg_quality,
        detail,
    })
}

/// Atomically samples both the full-screen overview (`0.78`) and the inward-snapped close-up crop
/// (`0.92`) from a single frozen [`SampleFrame`] (`detailSample` in `screen-sample.js` and
/// `compositorDetail` in `controls/detail.js`).
pub fn detail_sample(
    source: &SampleFrame,
    box_region: MilliBox,
) -> Result<DetailSample, ScreenSampleError> {
    let DetailRect { rect, region } = detail_rect(source.width, source.height, box_region)?;
    let full_rect = SamplePixelRect::new(0, 0, source.width, source.height);
    let frame = draw_screen_bgra(source, full_rect, false)?;
    let image = draw_screen_bgra(source, rect, true)?;
    Ok(DetailSample {
        frame,
        image,
        rect,
        region,
    })
}

/// Fixed-point (`8.8`) bilinear resampler operating directly on a sub-rectangle of `source`.
fn resample_subrect_bilinear(
    source: &SampleFrame,
    rect: SamplePixelRect,
    dst_w: u32,
    dst_h: u32,
) -> Result<SampleFrame, ScreenSampleError> {
    let out_len = expected_bgra_len(dst_w, dst_h)?;
    let mut out = vec![0u8; out_len];
    let src_stride = (source.width as usize) * 4;
    let dst_stride = (dst_w as usize) * 4;

    const FP_SHIFT: u32 = 8;
    const FP_ONE: u64 = 1 << FP_SHIFT;
    const FP_ONE_U32: u32 = 1 << FP_SHIFT;
    const FP_HALF: u64 = FP_ONE / 2;
    const FP_HALF_SQ: u32 = 1 << (FP_SHIFT * 2 - 1);

    let max_local_x_fp = (u64::from(rect.width - 1)) << FP_SHIFT;
    let max_local_y_fp = (u64::from(rect.height - 1)) << FP_SHIFT;

    let x_lut: Vec<(usize, usize, u32)> = (0..dst_w)
        .map(|dx| {
            let num = (2 * u64::from(dx) + 1) * u64::from(rect.width) * FP_HALF;
            let local_x_fp = (num / u64::from(dst_w))
                .saturating_sub(FP_HALF)
                .min(max_local_x_fp);
            let lx0 = (local_x_fp >> FP_SHIFT) as u32;
            let lx1 = (lx0 + 1).min(rect.width - 1);
            let fx = (local_x_fp & (FP_ONE - 1)) as u32;
            (
                ((rect.x + lx0) as usize) * 4,
                ((rect.x + lx1) as usize) * 4,
                fx,
            )
        })
        .collect();

    for dy in 0..(dst_h as usize) {
        let num = (2 * (dy as u64) + 1) * u64::from(rect.height) * FP_HALF;
        let local_y_fp = (num / u64::from(dst_h))
            .saturating_sub(FP_HALF)
            .min(max_local_y_fp);
        let ly0 = (local_y_fp >> FP_SHIFT) as u32;
        let ly1 = (ly0 + 1).min(rect.height - 1);
        let fy = (local_y_fp & (FP_ONE - 1)) as u32;
        let inv_fy = FP_ONE_U32 - fy;

        let y0 = (rect.y + ly0) as usize;
        let y1 = (rect.y + ly1) as usize;
        let row0 = &source.bgra[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &source.bgra[y1 * src_stride..(y1 + 1) * src_stride];
        let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];

        for (dx, &(x0_off, x1_off, fx)) in x_lut.iter().enumerate() {
            let inv_fx = FP_ONE_U32 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;
            let p00 = &row0[x0_off..x0_off + 4];
            let p10 = &row0[x1_off..x1_off + 4];
            let p01 = &row1[x0_off..x0_off + 4];
            let p11 = &row1[x1_off..x1_off + 4];
            let dst_px = &mut dst_row[dx * 4..dx * 4 + 4];
            for c in 0..4 {
                let v = u32::from(p00[c]) * w00
                    + u32::from(p10[c]) * w10
                    + u32::from(p01[c]) * w01
                    + u32::from(p11[c]) * w11;
                dst_px[c] = ((v + FP_HALF_SQ) >> (FP_SHIFT * 2)) as u8;
            }
        }
    }

    Ok(SampleFrame {
        width: dst_w,
        height: dst_h,
        bgra: out,
    })
}

/// Encodes a [`RenderedSample`] into JPEG bytes via Windows Imaging Component (WIC) at its
/// configured quality (`0.78` overview or `0.92` close-up detail).
pub fn encode_sample_jpeg(sample: &RenderedSample) -> Result<Vec<u8>, ScreenSampleError> {
    let expected = expected_bgra_len(sample.frame.width, sample.frame.height)?;
    if sample.frame.bgra.len() != expected {
        return Err(ScreenSampleError::InvalidDimensions(
            "sample BGRA buffer length mismatch".into(),
        ));
    }
    #[cfg(windows)]
    {
        encode_bgra_wic_jpeg_with_quality(
            &sample.frame.bgra,
            sample.frame.width,
            sample.frame.height,
            sample.jpeg_quality.clamp(0.1, 1.0),
        )
        .map_err(ScreenSampleError::EncodeFailed)
    }
    #[cfg(not(windows))]
    {
        Err(ScreenSampleError::EncodeFailed(
            "WIC JPEG encoding requires Windows".into(),
        ))
    }
}

/// Converts packed 32-bit `BGRA8888` pixels into 4-byte-aligned 24-bit `BGR` scanlines suitable
/// for WIC `GUID_WICPixelFormat24bppBGR` `WritePixels` (including odd crop widths like `767 px`).
pub fn bgra_to_padded_bgr24(
    bgra: &[u8],
    width: u32,
    height: u32,
) -> Result<(u32, Vec<u8>), ScreenSampleError> {
    let expected = expected_bgra_len(width, height)?;
    if bgra.len() < expected {
        return Err(ScreenSampleError::InvalidDimensions(
            "BGRA buffer shorter than declared dimensions".into(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let bgr_stride = (w * 3).div_ceil(4) * 4;
    let mut out = vec![0u8; bgr_stride * h];
    for y in 0..h {
        let src_row = &bgra[y * w * 4..(y + 1) * w * 4];
        let dst_row = &mut out[y * bgr_stride..y * bgr_stride + w * 3];
        for (src_px, dst_px) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<3>().0.iter_mut())
        {
            dst_px[0] = src_px[0];
            dst_px[1] = src_px[1];
            dst_px[2] = src_px[2];
        }
    }
    Ok((bgr_stride as u32, out))
}

#[cfg(windows)]
fn encode_bgra_wic_jpeg_with_quality(
    bgra: &[u8],
    width: u32,
    height: u32,
    quality: f32,
) -> Result<Vec<u8>, String> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR,
        IWICBitmapEncoder, IWICImagingFactory, WICBitmapEncoderNoCache,
    };
    use windows::Win32::System::Com as com;
    use windows::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, PROPBAG2};
    use windows::Win32::System::Variant::VARIANT;

    let (bgr_stride, bgr_buf) =
        bgra_to_padded_bgr24(bgra, width, height).map_err(|e| e.to_string())?;

    unsafe {
        let _ = com::CoInitializeEx(None, com::COINIT_MULTITHREADED);
        let factory: IWICImagingFactory =
            com::CoCreateInstance(&CLSID_WICImagingFactory, None, com::CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("WIC factory failed: {e}"))?;
        let stream: com::IStream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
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
            let prop_name = windows::core::w!("ImageQuality");
            let prop = PROPBAG2 {
                pstrName: windows::core::PWSTR(prop_name.as_ptr() as *mut u16),
                ..Default::default()
            };
            let val = VARIANT::from(quality);
            let _ = bag.Write(1, &prop, &val);
        }

        frame_encode
            .Initialize(prop_bag.as_ref())
            .map_err(|e| format!("WIC frame Initialize failed: {e}"))?;
        frame_encode
            .SetSize(width, height)
            .map_err(|e| format!("WIC SetSize failed: {e}"))?;
        let mut pixel_format: windows::core::GUID = GUID_WICPixelFormat24bppBGR;
        frame_encode
            .SetPixelFormat(&mut pixel_format)
            .map_err(|e| format!("WIC SetPixelFormat failed: {e}"))?;

        frame_encode
            .WritePixels(height, bgr_stride, bgr_buf.as_slice())
            .map_err(|e| format!("WIC WritePixels failed: {e}"))?;
        frame_encode
            .Commit()
            .map_err(|e| format!("WIC frame Commit failed: {e}"))?;
        encoder
            .Commit()
            .map_err(|e| format!("WIC encoder Commit failed: {e}"))?;

        let mut stat = com::STATSTG::default();
        stream
            .Stat(&mut stat, com::STATFLAG_NONAME)
            .map_err(|e| format!("IStream Stat failed: {e}"))?;
        let len = usize::try_from(stat.cbSize).unwrap_or(0);
        stream
            .Seek(0, com::STREAM_SEEK_SET, None)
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

// ============================================================================
// Live Monitor Burst & Pre-Capture Settle Heuristic (`bar.js`: `noteSample`)
// ============================================================================

/// Capture surface kind reported by the active video/capture track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplaySurfaceKind {
    Monitor,
    Window,
    Other,
}

/// Playback telemetry snapshot from a live capture track (`noteSample` in `bar.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackPlaybackSample {
    pub track_id: u64,
    pub surface: DisplaySurfaceKind,
    pub live: bool,
    pub muted: bool,
    pub total_video_frames: u64,
    pub at_ms: u64,
}

/// Recorded monitor sample state including whether a `>= 8`-frame burst was detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordedMonitorSample {
    pub track_id: u64,
    pub at_ms: u64,
    pub count: u64,
    pub moving: bool,
}

/// Pre-request monitor settle plan (`waitForMonitor` in `bar.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonitorSettlePlan {
    /// Draw immediately; desktop was quiet or already settled.
    Immediate,
    /// Wait up to `frames` callbacks bounded by `timeout_ms` (`2` frames / `120 ms`) so an
    /// in-flight scroll or repaint finishes presenting before freezing the screenshot.
    WaitFrames { frames: u32, timeout_ms: u64 },
}

/// Tracks ~1 Hz background listening samples to detect active monitor bursts (`bar.js`).
#[derive(Debug, Clone, Default)]
pub struct LiveSampleTracker {
    last: Option<RecordedMonitorSample>,
}

impl LiveSampleTracker {
    #[inline]
    pub const fn new() -> Self {
        Self { last: None }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.last = None;
    }

    #[inline]
    pub const fn last_sample(&self) -> Option<RecordedMonitorSample> {
        self.last
    }

    /// Records a background `"listening"` sample (`noteSample` in `bar.js`).
    ///
    /// Consumes the previous sample and marks `moving = true` when the same live, unmuted monitor
    /// track presented at least [`LIVE_BURST_MIN_FRAMES`] (`8`) new frames within
    /// `800..=1500 ms`.
    pub fn note_listening_sample(
        &mut self,
        sample: TrackPlaybackSample,
        window_only: bool,
    ) -> Option<RecordedMonitorSample> {
        let previous = self.last.take();
        if window_only
            || sample.surface != DisplaySurfaceKind::Monitor
            || !sample.live
            || sample.muted
            || sample.total_video_frames < 1
        {
            return None;
        }
        let moving = previous.is_some_and(|prev| {
            sample.at_ms >= prev.at_ms && {
                let elapsed = sample.at_ms - prev.at_ms;
                prev.track_id == sample.track_id
                    && (LIVE_BURST_MIN_ELAPSED_MS..=LIVE_BURST_MAX_ELAPSED_MS).contains(&elapsed)
                    && sample.total_video_frames >= prev.count
                    && (sample.total_video_frames - prev.count) >= LIVE_BURST_MIN_FRAMES
            }
        });
        let recorded = RecordedMonitorSample {
            track_id: sample.track_id,
            at_ms: sample.at_ms,
            count: sample.total_video_frames,
            moving,
        };
        self.last = Some(recorded);
        Some(recorded)
    }

    /// Consumes the last listening sample when an actionable `"request"` capture begins and
    /// decides whether to wait `2` frames (`<= 120 ms`) for an active monitor scroll to settle.
    pub fn plan_request_capture(
        &mut self,
        track_id: u64,
        live: bool,
        muted: bool,
        now_ms: u64,
        window_only: bool,
    ) -> MonitorSettlePlan {
        let previous = self.last.take();
        if window_only || !live || muted {
            return MonitorSettlePlan::Immediate;
        }
        if previous.is_some_and(|prev| {
            prev.moving
                && prev.track_id == track_id
                && now_ms >= prev.at_ms
                && (now_ms - prev.at_ms) <= LIVE_BURST_MAX_ELAPSED_MS
        }) {
            return MonitorSettlePlan::WaitFrames {
                frames: MONITOR_SETTLE_FRAMES,
                timeout_ms: MONITOR_SETTLE_TIMEOUT_MS,
            };
        }
        MonitorSettlePlan::Immediate
    }
}

// ============================================================================
// Display Identity & Stream Frame Deduplication (`detail.js`, `gemini.js`, `codex.js`)
// ============================================================================

/// Display topology identity bound to a captured screenshot (`displayKey` in `controls/detail.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DisplayKeyInfo {
    pub id: i64,
    pub scale_factor_milli: u32,
    pub rotation_deg: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl DisplayKeyInfo {
    /// Formats the canonical OpenSky display key `id/scale/rotation/x/y/width/height`.
    pub fn display_key(&self) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(40);
        let _ = write!(out, "{}/", self.id);
        if self.scale_factor_milli.is_multiple_of(1000) {
            let _ = write!(out, "{}", self.scale_factor_milli / 1000);
        } else {
            let whole = self.scale_factor_milli / 1000;
            let frac = self.scale_factor_milli % 1000;
            if frac.is_multiple_of(100) {
                let _ = write!(out, "{whole}.{}", frac / 100);
            } else if frac.is_multiple_of(10) {
                let _ = write!(out, "{whole}.{:02}", frac / 10);
            } else {
                let _ = write!(out, "{whole}.{frac:03}");
            }
        }
        let _ = write!(
            out,
            "/{}/{}/{}/{}/{}",
            self.rotation_deg, self.x, self.y, self.width, self.height
        );
        out
    }
}

/// Emission verdict from [`ScreenStreamDeduplicator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameEmitDecision {
    /// Frame differs (or starts a new user prompt / new display) and may be sent immediately.
    EmitNow,
    /// Screen settled after an earlier in-turn visual change during a `wait` follow-up: emit once
    /// so the model sees the settled view, then suppress subsequent identical waits (`codex.js`).
    EmitSettledOnce,
    /// Frame is unchanged on the same display and requires no transmission.
    SkipUnchanged,
    /// Frame changed, but continuous background rate-limiting requests waiting `wait_ms` first.
    Throttle { wait_ms: u64 },
}

/// Deduplicates unchanged background and `wait`-turn frames while guaranteeing that matching
/// pixels on a *different* display are never treated as the same target (`gemini.js` & `codex.js`).
#[derive(Debug, Clone)]
pub struct ScreenStreamDeduplicator {
    frame_interval_ms: u64,
    last_digest: Option<u64>,
    last_display: Option<DisplayKeyInfo>,
    last_sent_ms: Option<u64>,
    frame_changed_in_turn: bool,
}

impl ScreenStreamDeduplicator {
    pub const fn new(frame_interval_ms: u64) -> Self {
        Self {
            frame_interval_ms,
            last_digest: None,
            last_display: None,
            last_sent_ms: None,
            frame_changed_in_turn: false,
        }
    }

    pub fn reset(&mut self) {
        self.last_digest = None;
        self.last_display = None;
        self.last_sent_ms = None;
        self.frame_changed_in_turn = false;
    }

    /// Evaluates whether a frame with `digest` captured on `display` at `now_ms` should be sent.
    pub fn evaluate(
        &mut self,
        digest: u64,
        display: DisplayKeyInfo,
        now_ms: u64,
        is_user_prompt: bool,
        is_wait_followup: bool,
        continuous_stream: bool,
    ) -> FrameEmitDecision {
        let same_target_pixels =
            self.last_digest == Some(digest) && self.last_display == Some(display);
        let unchanged = !is_user_prompt && same_target_pixels;

        if unchanged {
            if is_wait_followup && self.frame_changed_in_turn {
                self.frame_changed_in_turn = false;
                self.last_sent_ms = Some(now_ms);
                return FrameEmitDecision::EmitSettledOnce;
            }
            return FrameEmitDecision::SkipUnchanged;
        }

        if continuous_stream
            && !is_user_prompt
            && let Some(prev_sent) = self.last_sent_ms
        {
            let next_allowed = prev_sent.saturating_add(self.frame_interval_ms);
            if now_ms < next_allowed {
                return FrameEmitDecision::Throttle {
                    wait_ms: next_allowed - now_ms,
                };
            }
        }

        let had_previous = self.last_digest.is_some();
        self.frame_changed_in_turn = had_previous && !same_target_pixels;
        self.last_digest = Some(digest);
        self.last_display = Some(display);
        self.last_sent_ms = Some(now_ms);
        FrameEmitDecision::EmitNow
    }
}

// ============================================================================
// L1-RGB Visual Diff Heuristics (`controls/review.js`)
// ============================================================================

/// Computes the L1 color-channel distance (`|dB| + |dG| + |dR|`) between two `BGRA8888` pixels.
#[inline]
pub fn pixel_l1_rgb(a: &[u8], b: &[u8]) -> i32 {
    (i32::from(a[0]) - i32::from(b[0])).abs()
        + (i32::from(a[1]) - i32::from(b[1])).abs()
        + (i32::from(a[2]) - i32::from(b[2])).abs()
}

/// Returns `true` when two `BGRA8888` pixels differ by more than [`L1_RGB_DIFF_THRESHOLD`] (`84`).
#[inline]
pub fn pixel_differs(a: &[u8], b: &[u8]) -> bool {
    pixel_l1_rgb(a, b) > L1_RGB_DIFF_THRESHOLD
}

/// Centers a `patch_w x patch_h` pixel box around normalized `point` (`0..1000`), clamped to
/// `(width, height)` (`around` in `controls/review.js`).
pub fn around_point(
    width: u32,
    height: u32,
    point: MilliPoint,
    patch_w: u32,
    patch_h: u32,
) -> Option<SamplePixelRect> {
    if width == 0
        || height == 0
        || patch_w == 0
        || patch_h == 0
        || !point.x.is_finite()
        || !point.y.is_finite()
    {
        return None;
    }
    let w = patch_w.min(width);
    let h = patch_h.min(height);
    let at = |middle: f64, length: u32, most: u32| -> u32 {
        js_round(middle - f64::from(length) / 2.0).clamp(0.0, f64::from(most - length)) as u32
    };
    Some(SamplePixelRect {
        x: at((point.x * f64::from(width)) / MILLI_SCALE, w, width),
        y: at((point.y * f64::from(height)) / MILLI_SCALE, h, height),
        width: w,
        height: h,
    })
}

/// Resolves the pixel comparison region for a step (`placeOf` in `controls/review.js`).
///
/// - When `area` is supplied, inflates its outer pixel bounds by [`AREA_EDGE_PADDING_PX`] (`+4 px`)
///   clamped to `(width, height)`.
/// - Otherwise, when `click_point` is supplied, centers a `240x108` (`CLICK_PATCH`) box around it.
/// - Otherwise, returns the full `width x height` frame rectangle.
pub fn place_of(
    width: u32,
    height: u32,
    click_point: Option<MilliPoint>,
    area: Option<MilliBox>,
) -> Option<SamplePixelRect> {
    if width == 0 || height == 0 {
        return None;
    }
    if let Some(area) = area {
        if !area.is_finite() {
            return None;
        }
        let wf = f64::from(width);
        let hf = f64::from(height);
        let edge = i64::from(AREA_EDGE_PADDING_PX);
        let left =
            (((area.x * wf) / MILLI_SCALE).floor() as i64 - edge).clamp(0, i64::from(width)) as u32;
        let top = (((area.y * hf) / MILLI_SCALE).floor() as i64 - edge).clamp(0, i64::from(height))
            as u32;
        let right = ((((area.x + area.w) * wf) / MILLI_SCALE).ceil() as i64 + edge)
            .clamp(0, i64::from(width)) as u32;
        let bottom = ((((area.y + area.h) * hf) / MILLI_SCALE).ceil() as i64 + edge)
            .clamp(0, i64::from(height)) as u32;
        if right <= left || bottom <= top {
            return None;
        }
        return Some(SamplePixelRect {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        });
    }
    if let Some(pt) = click_point {
        return around_point(width, height, pt, CLICK_PATCH_WIDTH, CLICK_PATCH_HEIGHT);
    }
    Some(SamplePixelRect::new(0, 0, width, height))
}

/// Compares the relevant screen region between `old` and `current` (`patchMatches` in
/// `controls/review.js`).
///
/// Permits minor JPEG noise and blinking carets (`min(320, max(area ? 78 : 0, ceil(px * 0.003)))`)
/// while rejecting moving buttons, popups, or target changes. When `except` is provided, pixels
/// inside the `360x108` (`beside`) hover neighborhood around `except` are ignored so a button
/// lighting up under the cursor can be distinguished from changes elsewhere on the screen.
pub fn patch_matches_region(
    old: &SampleFrame,
    current: &SampleFrame,
    click_point: Option<MilliPoint>,
    area: Option<MilliBox>,
    except: Option<MilliPoint>,
) -> bool {
    if old.width == 0
        || old.height == 0
        || old.width != current.width
        || old.height != current.height
    {
        return false;
    }
    let Ok(expected) = expected_bgra_len(old.width, old.height) else {
        return false;
    };
    if old.bgra.len() < expected || current.bgra.len() < expected {
        return false;
    }
    let Some(place) = place_of(old.width, old.height, click_point, area) else {
        return false;
    };
    if place.width == old.width && place.height == old.height && old.bgra == current.bgra {
        return true;
    }

    let region_pixels = (place.width as usize) * (place.height as usize);
    let floor = if area.is_some() {
        FEW_CHANGED_PIXELS
    } else {
        0
    };
    let scaled = ((region_pixels as f64) * PATCH_CHANGED_FRACTION).ceil() as usize;
    let limit = scaled.max(floor).min(MAX_PATCH_CHANGED_PIXELS);

    let own = except.and_then(|pt| {
        around_point(
            old.width,
            old.height,
            pt,
            BESIDE_PATCH_WIDTH,
            BESIDE_PATCH_HEIGHT,
        )
    });

    let stride = (old.width as usize) * 4;
    let mut different = 0usize;
    for row in 0..place.height {
        let fy = place.y + row;
        let row_base = (fy as usize) * stride;
        let own_x = own
            .filter(|r| fy >= r.y && fy < r.y.saturating_add(r.height))
            .map(|r| (r.x, r.x.saturating_add(r.width)));
        for col in 0..place.width {
            let fx = place.x + col;
            if own_x.is_some_and(|(x0, x1)| fx >= x0 && fx < x1) {
                continue;
            }
            let idx = row_base + (fx as usize) * 4;
            if pixel_differs(&old.bgra[idx..idx + 4], &current.bgra[idx..idx + 4]) {
                different += 1;
                if different > limit {
                    return false;
                }
            }
        }
    }
    true
}

/// Detects subtle genuine UI updates (such as a single calculator digit changing) that
/// [`patch_matches_region`] lets through, while rejecting a tall, thin blinking cursor or hover
/// highlight around `except` (`smallChange` in `controls/review.js`).
pub fn small_change(
    old: &SampleFrame,
    current: &SampleFrame,
    area: Option<MilliBox>,
    except: Option<MilliPoint>,
) -> bool {
    if old.width == 0
        || old.height == 0
        || old.width != current.width
        || old.height != current.height
    {
        return false;
    }
    let Ok(expected) = expected_bgra_len(old.width, old.height) else {
        return false;
    };
    if old.bgra.len() < expected || current.bgra.len() < expected || old.bgra == current.bgra {
        return false;
    }
    let Some(place) = place_of(old.width, old.height, None, area) else {
        return false;
    };
    let own = except.and_then(|pt| {
        around_point(
            old.width,
            old.height,
            pt,
            BESIDE_PATCH_WIDTH,
            BESIDE_PATCH_HEIGHT,
        )
    });

    let mut cols = vec![false; place.width as usize];
    let mut rows = vec![false; place.height as usize];
    let mut col_count = 0usize;
    let mut row_count = 0usize;
    let stride = (old.width as usize) * 4;

    for row in 0..place.height {
        let fy = place.y + row;
        let row_base = (fy as usize) * stride;
        let own_x = own
            .filter(|r| fy >= r.y && fy < r.y.saturating_add(r.height))
            .map(|r| (r.x, r.x.saturating_add(r.width)));
        for col in 0..place.width {
            let fx = place.x + col;
            if own_x.is_some_and(|(x0, x1)| fx >= x0 && fx < x1) {
                continue;
            }
            let idx = row_base + (fx as usize) * 4;
            if pixel_differs(&old.bgra[idx..idx + 4], &current.bgra[idx..idx + 4]) {
                if !cols[col as usize] {
                    cols[col as usize] = true;
                    col_count += 1;
                }
                if !rows[row as usize] {
                    rows[row as usize] = true;
                    row_count += 1;
                }
            }
        }
    }

    col_count > 3 && row_count > 1 && col_count * 4 >= row_count
}

/// Verifies whether typing `text` left visible glyphs inside `area`, even in wide text fields
/// where a short word alters fewer total pixels than [`patch_matches_region`] tolerates
/// (`leftText` in `controls/review.js`).
///
/// Trims the top/bottom focus-ring border (`min(3, floor(h * 0.15))`) and requires changed pixels
/// spanning at least `max(4, min(40, letters * 1.5, width / 2))` columns across `> 1` rows (or `1`
/// row for thin punctuation-only strings like `"-"`).
pub fn left_text(old: &SampleFrame, current: &SampleFrame, area: MilliBox, text: &str) -> bool {
    if old.width == 0
        || old.height == 0
        || old.width != current.width
        || old.height != current.height
    {
        return false;
    }
    let Ok(expected) = expected_bgra_len(old.width, old.height) else {
        return false;
    };
    if old.bgra.len() < expected || current.bgra.len() < expected || old.bgra == current.bgra {
        return false;
    }

    let thin = !text.chars().any(|c| c.is_alphanumeric());
    if thin && !patch_matches_region(old, current, None, Some(area), None) {
        return true;
    }

    let Some(place) = place_of(old.width, old.height, None, Some(area)) else {
        return false;
    };

    let hf = f64::from(old.height);
    let y = (area.y * hf) / MILLI_SCALE - f64::from(place.y);
    let h = (area.h * hf) / MILLI_SCALE;
    let trim: i64 = if thin {
        -i64::from(AREA_EDGE_PADDING_PX)
    } else {
        ((h * 0.15).floor() as i64).min(3)
    };
    let top = ((y.floor() as i64) + trim).clamp(0, i64::from(place.height)) as u32;
    let bottom = (((y + h).ceil() as i64) - trim).clamp(0, i64::from(place.height)) as u32;
    if top >= bottom {
        return false;
    }

    let letters = text.chars().filter(|c| !c.is_whitespace()).count();
    let wide = ((letters as f64) * 1.5)
        .min(40.0)
        .min(f64::from(place.width) / 2.0)
        .max(4.0);

    let mut cols = vec![false; place.width as usize];
    let mut rows = vec![false; place.height as usize];
    let mut col_count = 0usize;
    let mut row_count = 0usize;
    let stride = (old.width as usize) * 4;

    for row in top..bottom {
        let fy = place.y + row;
        let row_base = (fy as usize) * stride;
        for col in 0..place.width {
            let fx = place.x + col;
            let idx = row_base + (fx as usize) * 4;
            if pixel_differs(&old.bgra[idx..idx + 4], &current.bgra[idx..idx + 4]) {
                if !cols[col as usize] {
                    cols[col as usize] = true;
                    col_count += 1;
                }
                if !rows[row as usize] {
                    rows[row as usize] = true;
                    row_count += 1;
                }
                if (col_count as f64) >= wide && (thin || row_count > 1) {
                    return true;
                }
            }
        }
    }
    false
}

// ============================================================================
// Lively Background / Video Isolator (`controls/review.js`: `movement`)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SpotBounds {
    x: f64,
    y: f64,
    right: f64,
    bottom: f64,
}

impl SpotBounds {
    fn from_inside_box(width: u32, height: u32, b: MilliBox) -> Self {
        let bw = (b.w * f64::from(width)) / MILLI_SCALE;
        let bh = (b.h * f64::from(height)) / MILLI_SCALE;
        let trim = bw.min(bh) * 0.15;
        let x = (b.x * f64::from(width)) / MILLI_SCALE + trim;
        let y = (b.y * f64::from(height)) / MILLI_SCALE + trim;
        Self {
            x,
            y,
            right: x + (bw - 2.0 * trim),
            bottom: y + (bh - 2.0 * trim),
        }
    }

    fn from_pixel_rect(r: SamplePixelRect) -> Self {
        Self {
            x: f64::from(r.x),
            y: f64::from(r.y),
            right: f64::from(r.x + r.width),
            bottom: f64::from(r.y + r.height),
        }
    }

    #[inline]
    fn contains(self, px: u32, py: u32) -> bool {
        let x = f64::from(px);
        let y = f64::from(py);
        x >= self.x && x < self.right && y >= self.y && y < self.bottom
    }
}

/// Mask of stable vs animated regions learned after 3 lively rounds by [`MovementTracker`].
#[derive(Debug, Clone)]
pub struct MovementClassifier {
    frame_width: u32,
    frame_height: u32,
    place: SamplePixelRect,
    in_spot: Vec<bool>,
    moved_blocks: Vec<bool>,
    blocks_per_row: usize,
    spot_limit: usize,
    itself: bool,
}

impl MovementClassifier {
    /// `true` when the target spot itself is animated (e.g. a glowing or pulsing button).
    #[inline]
    pub const fn itself(&self) -> bool {
        self.itself
    }

    /// Compares only the interior target `spot` between `old` and `now`.
    pub fn spot_matches(&self, old: &SampleFrame, now: &SampleFrame) -> bool {
        self.same_filtered(old, now, self.spot_limit, |i, _, _| self.in_spot[i])
    }

    /// Compares all `8x8` blocks inside `place` that stood still while lively regions moved.
    pub fn rest_matches(&self, old: &SampleFrame, now: &SampleFrame) -> bool {
        self.same_filtered(old, now, FEW_CHANGED_PIXELS, |_, col, row| {
            let b_idx = (row as usize / MOVEMENT_BLOCK_PX as usize) * self.blocks_per_row
                + (col as usize / MOVEMENT_BLOCK_PX as usize);
            !self.moved_blocks[b_idx]
        })
    }

    fn same_filtered(
        &self,
        old: &SampleFrame,
        now: &SampleFrame,
        most: usize,
        counts: impl Fn(usize, u32, u32) -> bool,
    ) -> bool {
        if old.width != self.frame_width
            || old.height != self.frame_height
            || now.width != self.frame_width
            || now.height != self.frame_height
        {
            return false;
        }
        let Ok(expected) = expected_bgra_len(self.frame_width, self.frame_height) else {
            return false;
        };
        if old.bgra.len() < expected || now.bgra.len() < expected {
            return false;
        }
        let stride = (self.frame_width as usize) * 4;
        let mut different = 0usize;
        let mut local_idx = 0usize;
        for row in 0..self.place.height {
            let fy = self.place.y + row;
            let row_base = (fy as usize) * stride;
            for col in 0..self.place.width {
                let fx = self.place.x + col;
                if counts(local_idx, col, row) {
                    let off = row_base + (fx as usize) * 4;
                    if pixel_differs(&old.bgra[off..off + 4], &now.bgra[off..off + 4]) {
                        different += 1;
                        if different > most {
                            return false;
                        }
                    }
                }
                local_idx += 1;
            }
        }
        true
    }
}

/// Verdict returned by each frame observation fed into [`MovementTracker`].
#[derive(Debug, Clone)]
pub enum MovementStatus {
    /// Region came to rest (or dimensions invalidated); standard patch comparison applies (`null`).
    Settled,
    /// Accumulating frames across 3-frame rounds before deciding (`undefined`).
    NeedMoreFrames,
    /// Confirmed continuous animation/video after `>= 3` lively rounds; provides isolated
    /// `spot_matches` and `rest_matches` comparators.
    Lively(MovementClassifier),
}

#[derive(Debug, Clone)]
struct MovementInit {
    frame_width: u32,
    frame_height: u32,
    place: SamplePixelRect,
    in_spot: Vec<bool>,
    moved_blocks: Vec<bool>,
    blocks_per_row: usize,
    spot_limit: usize,
}

/// Stateful 3-frame-per-round motion isolator (`movement` in `controls/review.js`).
#[derive(Debug, Clone)]
pub struct MovementTracker {
    click_point: Option<MilliPoint>,
    area: Option<MilliBox>,
    control_box: Option<MilliBox>,
    init: Option<MovementInit>,
    first: Option<Vec<u8>>,
    second: Option<Vec<u8>>,
    rounds: usize,
    lively: usize,
    itself: bool,
}

impl MovementTracker {
    pub fn new(
        click_point: Option<MilliPoint>,
        area: Option<MilliBox>,
        control_box: Option<MilliBox>,
    ) -> Self {
        Self {
            click_point,
            area,
            control_box,
            init: None,
            first: None,
            second: None,
            rounds: 0,
            lively: 0,
            itself: false,
        }
    }

    /// Feeds the next frame into the movement state machine.
    pub fn observe(&mut self, frame: &SampleFrame) -> MovementStatus {
        let Ok(expected) = expected_bgra_len(frame.width, frame.height) else {
            return MovementStatus::Settled;
        };
        if frame.bgra.len() < expected {
            return MovementStatus::Settled;
        }

        if self.init.is_none() {
            let Some(place) = place_of(frame.width, frame.height, self.click_point, self.area)
            else {
                return MovementStatus::Settled;
            };
            let spot = if let Some(b) = self.control_box {
                if !b.is_finite() {
                    return MovementStatus::Settled;
                }
                SpotBounds::from_inside_box(frame.width, frame.height, b)
            } else if let Some(pt) = self.click_point {
                let Some(r) = around_point(
                    frame.width,
                    frame.height,
                    pt,
                    SMALL_SPOT_WIDTH,
                    SMALL_SPOT_HEIGHT,
                ) else {
                    return MovementStatus::Settled;
                };
                SpotBounds::from_pixel_rect(r)
            } else if let Some(a) = self.area {
                SpotBounds::from_inside_box(frame.width, frame.height, a)
            } else {
                return MovementStatus::Settled;
            };

            let total_px = (place.width as usize) * (place.height as usize);
            let mut in_spot = Vec::with_capacity(total_px);
            let mut own_count = 0usize;
            for row in 0..place.height {
                for col in 0..place.width {
                    let hit = spot.contains(place.x + col, place.y + row);
                    if hit {
                        own_count += 1;
                    }
                    in_spot.push(hit);
                }
            }
            if own_count == 0 {
                return MovementStatus::Settled;
            }
            let spot_limit = if self.area.is_some() {
                FEW_CHANGED_PIXELS
            } else {
                FEW_CHANGED_PIXELS.min(((own_count as f64) * 0.05).ceil() as usize)
            };
            let blocks_per_row = (place.width as usize).div_ceil(MOVEMENT_BLOCK_PX as usize);
            let block_rows = (place.height as usize).div_ceil(MOVEMENT_BLOCK_PX as usize);
            self.init = Some(MovementInit {
                frame_width: frame.width,
                frame_height: frame.height,
                place,
                in_spot,
                moved_blocks: vec![false; blocks_per_row * block_rows],
                blocks_per_row,
                spot_limit,
            });
        }

        let Some(state) = self.init.as_mut() else {
            return MovementStatus::Settled;
        };
        if frame.width != state.frame_width || frame.height != state.frame_height {
            return MovementStatus::Settled;
        }
        let Ok(cropped) = frame.crop(state.place) else {
            return MovementStatus::Settled;
        };
        let now = cropped.bgra;

        if self.first.is_none() {
            self.first = Some(now);
            return MovementStatus::NeedMoreFrames;
        }
        if self.second.is_none() {
            self.second = Some(now);
            return MovementStatus::NeedMoreFrames;
        }

        let first = self.first.take().unwrap_or_default();
        let second = self.second.take().unwrap_or_default();

        let mut any = 0usize;
        let mut all = 0usize;
        let mut own = 0usize;
        let pw = state.place.width as usize;
        let ph = state.place.height as usize;
        let block_px = MOVEMENT_BLOCK_PX as usize;

        let mut i = 0usize;
        for row in 0..ph {
            let row_block_base = (row / block_px) * state.blocks_per_row;
            for col in 0..pw {
                let off = i * 4;
                let gap = pixel_l1_rgb(&first[off..off + 4], &second[off..off + 4])
                    .max(pixel_l1_rgb(&second[off..off + 4], &now[off..off + 4]));
                if gap > 0 {
                    any += 1;
                }
                if gap > MOVEMENT_NOISE_FLOOR {
                    state.moved_blocks[row_block_base + (col / block_px)] = true;
                    all += 1;
                    if state.in_spot[i] {
                        own += 1;
                    }
                }
                i += 1;
            }
        }

        self.first = Some(now);
        self.second = None;
        self.rounds += 1;

        if any == 0 {
            return MovementStatus::Settled;
        }
        if all > FEW_CHANGED_PIXELS {
            self.lively += 1;
        }
        if own > state.spot_limit {
            self.itself = true;
        }
        if self.rounds.saturating_sub(self.lively) > 1 {
            return MovementStatus::Settled;
        }
        if self.lively < 3 {
            return MovementStatus::NeedMoreFrames;
        }

        MovementStatus::Lively(MovementClassifier {
            frame_width: state.frame_width,
            frame_height: state.frame_height,
            place: state.place,
            in_spot: state.in_spot.clone(),
            moved_blocks: state.moved_blocks.clone(),
            blocks_per_row: state.blocks_per_row,
            spot_limit: state.spot_limit,
            itself: self.itself,
        })
    }
}

// ============================================================================
// Fast Sampled Directional Scroll / Motion Detector (`controls/outcome.js`)
// ============================================================================

/// Parameters for verifying directional vertical scroll motion around a wheel target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollSampleQuery {
    /// Wheel target X in `0..=1000` normalized screen space.
    pub x: f64,
    /// Wheel target Y in `0..=1000` normalized screen space.
    pub y: f64,
    /// Requested wheel scroll delta (`dy > 0` scrolls down / content shifts up; `dy < 0` scrolls up).
    pub dy: f64,
    /// Optional resting position of the user's physical cursor if distinct from `(x, y)`.
    pub mouse: Option<MilliPoint>,
    /// Optional override for the `250 ms` patience budget.
    pub patience: Duration,
}

impl ScrollSampleQuery {
    pub const fn new(x: f64, y: f64, dy: f64) -> Self {
        Self {
            x,
            y,
            dy,
            mouse: None,
            patience: Duration::from_millis(SCROLL_COMPARE_PATIENCE_MS),
        }
    }

    pub const fn with_mouse(mut self, mouse: MilliPoint) -> Self {
        self.mouse = Some(mouse);
        self
    }

    pub const fn with_patience(mut self, patience: Duration) -> Self {
        self.patience = patience;
        self
    }
}

/// Three-valued outcome of [`compare_scroll`] matching OpenSky's `compare` (`true` / `false` / `null`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScrollOutcome {
    /// Target pane under `(x, y)` demonstrably scrolled in `sign(dy)` direction (`true`).
    Moved,
    /// Target pane stayed still, moved the wrong way, or only another pane/video changed (`false`).
    Unchanged,
    /// Substantial visual change occurred near `(x, y)` whose exact shift distance cannot be
    /// measured (e.g. jump larger than pane height or patience budget exceeded) (`null`).
    Indeterminate,
}

struct SampledColumn {
    rows: Vec<u8>,
    sums: Vec<i32>,
}

/// Convenience boolean wrapper returning `true` iff [`compare_scroll`] yields [`ScrollOutcome::Moved`].
#[inline]
pub fn scroll_moved(before: &SampleFrame, after: &SampleFrame, query: ScrollSampleQuery) -> bool {
    compare_scroll(before, after, query) == ScrollOutcome::Moved
}

/// Fast sampled column/row vertical motion verifier (`compare` in `controls/outcome.js`).
///
/// Cuts narrow strided columns outward from the wheel pointer, blurs rows vertically (`[1, 2, 1] >> 2`)
/// across alternating RGB channels to tolerate sub-pixel downscale shifts, prunes row matches via
/// 4-quarter row sums, masks out static cursor arrows, bounds the active pane by stationary rows
/// above/below `(x, y)`, and tallies multi-column, multi-band shift votes.
pub fn compare_scroll(
    before: &SampleFrame,
    after: &SampleFrame,
    query: ScrollSampleQuery,
) -> ScrollOutcome {
    const COMMON: usize = 40;
    const ENOUGH: f64 = 100.0;
    const STILL: f64 = 2.0;
    const CURSOR_LEFT: i32 = 12;
    const CURSOR_RIGHT: i32 = 24;
    const CURSOR_ABOVE: i32 = 16;
    const CURSOR_BELOW: i32 = 28;

    if !MilliPoint::new(query.x, query.y).is_valid_screen_point()
        || !query.dy.is_finite()
        || query.dy == 0.0
    {
        return ScrollOutcome::Unchanged;
    }
    let width = before.width;
    let height = before.height;
    if width != after.width || height != after.height || width < 32 || height < 32 {
        return ScrollOutcome::Unchanged;
    }
    let Ok(expected) = expected_bgra_len(width, height) else {
        return ScrollOutcome::Unchanged;
    };
    if before.bgra.len() != expected || after.bgra.len() != expected {
        return ScrollOutcome::Unchanged;
    }

    let pixel = |pt: MilliPoint| -> [i32; 2] {
        [
            js_round((pt.x * f64::from(width - 1)) / MILLI_SCALE) as i32,
            js_round((pt.y * f64::from(height - 1)) / MILLI_SCALE) as i32,
        ]
    };
    let [cx, cy_i32] = pixel(MilliPoint::new(query.x, query.y));
    let cy = cy_i32 as isize;
    let mut arrows = [[cx, cy_i32]; 2];
    let mut arrow_len = 1usize;
    if let Some(mouse) = query.mouse.filter(|m| m.x.is_finite() && m.y.is_finite()) {
        arrows[arrow_len] = pixel(mouse);
        arrow_len += 1;
    }

    let w_usize = width as usize;
    let h_usize = height as usize;
    let h_isize = height as isize;
    let wide = (w_usize / 34).max(8);
    let gap = (wide / 16).max(1);
    let points = wide / gap;

    let sample_column = |frame: &SampleFrame, left: usize| -> SampledColumn {
        let mut rows = vec![0u8; h_usize * points];
        let mut sums = vec![0i32; h_usize * 4];
        let bytes = &frame.bgra;
        for p in 0..points {
            let offset = (left + p * gap) * 4 + (p % 3);
            let quarter = (p * 4) / points;
            for row in 0..h_usize {
                let r_prev = row.saturating_sub(1);
                let r_next = (row + 1).min(h_usize - 1);
                let v0 = u32::from(bytes[r_prev * w_usize * 4 + offset]);
                let v1 = u32::from(bytes[row * w_usize * 4 + offset]);
                let v2 = u32::from(bytes[r_next * w_usize * 4 + offset]);
                let val = ((v0 + 2 * v1 + v2) >> 2) as u8;
                rows[row * points + p] = val;
                sums[row * 4 + quarter] += i32::from(val);
            }
        }
        SampledColumn { rows, sums }
    };

    let difference =
        |from: &SampledColumn, row: usize, to: &SampledColumn, other: usize, limit: f64| -> i32 {
            let mut sum = 0i32;
            let a_base = row * points;
            let b_base = other * points;
            for p in 0..points {
                if (sum as f64) > limit {
                    break;
                }
                sum += (i32::from(from.rows[a_base + p]) - i32::from(to.rows[b_base + p])).abs();
            }
            sum
        };

    let unlike =
        |from: &SampledColumn, row: usize, to: &SampledColumn, other: usize, limit: f64| -> bool {
            let mut sum = 0i32;
            let a_base = row * 4;
            let b_base = other * 4;
            for q in 0..4 {
                sum += (from.sums[a_base + q] - to.sums[b_base + q]).abs();
            }
            (sum as f64) > limit
        };

    let flat = |from: &SampledColumn, row: usize| -> bool {
        let start = row * points + 3;
        let end = (row + 1) * points;
        for p in start..end {
            if (i32::from(from.rows[p]) - i32::from(from.rows[p - 3])).abs() > 6 {
                return false;
            }
        }
        true
    };

    let farthest = ((height as f64) * 0.88).floor() as isize;
    let vote_len = (2 * farthest + 1) as usize;
    let radius = ((height as f64) * 0.38).ceil() as isize;
    let pace = js_round((height as f64) / 270.0).max(1.0) as isize;
    let band = (pace * 4).max(1);

    struct ScrollAcc {
        votes: Vec<f64>,
        columns: Vec<u32>,
        parts: Vec<u32>,
        now_weights: Vec<f64>,
        then_weights: Vec<f64>,
        top: isize,
        bottom: isize,
        low: isize,
        high: isize,
        total: f64,
    }

    let mut acc = ScrollAcc {
        votes: vec![0.0_f64; vote_len],
        columns: vec![0_u32; vote_len],
        parts: vec![0_u32; vote_len],
        now_weights: vec![0.0_f64; h_usize],
        then_weights: vec![0.0_f64; h_usize],
        top: 0,
        bottom: h_isize,
        low: h_isize,
        high: 0,
        total: 0.0,
    };

    let places = |from: &SampledColumn,
                  to: &SampledColumn,
                  row: isize,
                  change: i32,
                  pane_top: isize,
                  pane_bottom: isize,
                  fits: &mut Vec<isize>|
     -> bool {
        let moved_row = (change as f64) >= (points as f64) * 2.2;
        let limit = ((points as f64) * 1.3).max(if moved_row {
            (change as f64) * 0.4
        } else {
            0.0
        });
        let min_dist = if moved_row { 2 } else { 4 };
        let start_other = pane_top.max(row - farthest);
        let end_other = pane_bottom.min(row + farthest + 1);
        fits.clear();
        let row_u = row as usize;
        for other in start_other..end_other {
            if fits.len() > COMMON {
                break;
            }
            if (other - row).abs() >= min_dist {
                let other_u = other as usize;
                if !unlike(from, row_u, to, other_u, limit)
                    && (difference(from, row_u, to, other_u, limit) as f64) <= limit
                {
                    fits.push(other - row);
                }
            }
        }
        fits.len() <= COMMON
    };

    let worth = |from: &SampledColumn, row: usize, fits_len: usize| -> f64 {
        let base = if flat(from, row) { 0.1 } else { 1.0 };
        base / (fits_len.max(1) as f64)
    };

    struct NearVotes {
        votes: Vec<f64>,
        total: f64,
    }

    let mut fits_buf: Vec<isize> = Vec::with_capacity(COMMON + 1);
    let look = |left: usize, bit: u32, acc: &mut ScrollAcc, fits: &mut Vec<isize>| -> bool {
        let col_before = sample_column(before, left);
        let col_after = sample_column(after, left);
        let mut changed: Vec<(isize, i32)> = Vec::new();
        let mut ends = [acc.top, acc.bottom];
        let left_i32 = left as i32;
        let right_i32 = (left + wide) as i32;
        let mut covers = [[0i32; 2]; 2];
        let mut cover_len = 0usize;
        for &arrow in &arrows[..arrow_len] {
            if left_i32 <= arrow[0] + CURSOR_RIGHT && right_i32 > arrow[0] - CURSOR_LEFT {
                covers[cover_len] = arrow;
                cover_len += 1;
            }
        }

        let mut stayed = 0.0_f64;
        let mut around = 0.0_f64;
        let mut went = 0.0_f64;

        for (side, way) in [(-1_isize), 1_isize].into_iter().enumerate() {
            let mut quiet = 0.0_f64;
            let mut edge: Option<isize> = None;
            let mut row = if side != 0 { cy } else { cy - pace };
            let mut i = 0usize;
            while (row - cy).abs() <= radius && row >= acc.top && row < acc.bottom {
                let row_i32 = row as i32;
                let under_cursor = covers[..cover_len]
                    .iter()
                    .any(|&[_, ay]| row_i32 >= ay - CURSOR_ABOVE && row_i32 <= ay + CURSOR_BELOW);
                if under_cursor {
                    row += way * pace;
                    i += 1;
                    continue;
                }
                let row_u = row as usize;
                let change = difference(&col_after, row_u, &col_before, row_u, f64::INFINITY);
                if (change as f64) >= (points as f64) * 2.2 {
                    stayed += quiet;
                    quiet = 0.0;
                    edge = None;
                    changed.push((row, change));
                    acc.low = acc.low.min(row);
                    acc.high = acc.high.max(row + pace);
                    row += way * pace;
                    i += 1;
                    continue;
                }
                let has_fits = i.is_multiple_of(2)
                    && places(
                        &col_after,
                        &col_before,
                        row,
                        change,
                        acc.top,
                        acc.bottom,
                        fits,
                    );
                if has_fits {
                    if edge.is_none() {
                        edge = Some(row);
                    }
                    quiet += worth(&col_after, row_u, fits.len());
                    if quiet >= STILL {
                        let e = edge.unwrap_or(row);
                        ends[side] = if side != 0 { e } else { e + 1 };
                        break;
                    }
                }
                row += way * pace;
                i += 1;
            }
            around += quiet;
        }

        if acc.total == 0.0 && ((ends[1] - ends[0]) as f64) >= (height as f64) * 0.1 {
            acc.top = ends[0];
            acc.bottom = ends[1];
        } else {
            stayed += around;
        }

        for &(row, change) in &changed {
            let row_u = row as usize;
            for (from, to, sign, use_now) in [
                (&col_after, &col_before, 1_isize, true),
                (&col_before, &col_after, -1_isize, false),
            ] {
                if !places(from, to, row, change, acc.top, acc.bottom, fits) {
                    continue;
                }
                let weight = worth(from, row_u, fits.len());
                went += weight;
                acc.total += weight;
                if use_now {
                    acc.now_weights[row_u] += weight;
                } else {
                    acc.then_weights[row_u] += weight;
                }
                for &shift in fits.iter() {
                    let v_idx = (shift * sign + farthest) as usize;
                    acc.votes[v_idx] += weight;
                    acc.columns[v_idx] |= bit;
                    let was = if sign > 0 { row + shift } else { row };
                    let band_bit = ((was.max(0) / band) % 31) as u32;
                    acc.parts[v_idx] |= 1u32 << band_bit;
                }
            }
        }

        stayed >= 1.0 && stayed > went
    };

    #[derive(Clone, Copy)]
    struct BestShift {
        score: f64,
        distance: isize,
        spread: bool,
        share: f64,
    }

    let sum_weights = |weights: &[f64], first: isize, last: isize| -> f64 {
        let start = first.max(0) as usize;
        let end = last.clamp(0, h_isize) as usize;
        if start >= end {
            0.0
        } else {
            weights[start..end].iter().sum()
        }
    };

    let best = |direction: isize, acc: &ScrollAcc| -> BestShift {
        let first = if (acc.low as f64) < (cy as f64) - (radius as f64) * 0.7 {
            acc.top
        } else {
            acc.low
        };
        let last = if (acc.high as f64) > (cy as f64) + (radius as f64) * 0.7 {
            acc.bottom
        } else {
            acc.high
        };
        let mut score = 0.0_f64;
        let mut distance = 0_isize;
        let mut spread = false;
        let span = (last - first).max(0) as f64;
        let most = farthest.min((span * 0.88).floor() as isize);

        for shift in 2..=most {
            let idx_isize = farthest + shift * direction;
            let idx = idx_isize as usize;
            let next_isize = idx_isize + direction;
            let (next_vote, next_col, next_part) =
                if next_isize >= 0 && (next_isize as usize) < vote_len {
                    let ni = next_isize as usize;
                    (acc.votes[ni], acc.columns[ni], acc.parts[ni])
                } else {
                    (0.0, 0, 0)
                };
            let both = acc.votes[idx] + next_vote;
            let col_mask = acc.columns[idx] | next_col;
            let part_mask = acc.parts[idx] | next_part;
            if both > score && col_mask.count_ones() >= 2 && part_mask.count_ones() >= 3 {
                score = both;
                distance = shift * direction;
                spread = part_mask.count_ones() >= 5;
            }
        }

        let possible = sum_weights(&acc.now_weights, first - distance, last - distance)
            + sum_weights(&acc.then_weights, first + distance, last + distance);
        let share = if possible > 0.0 {
            score / possible
        } else {
            0.0
        };
        BestShift {
            score,
            distance,
            spread,
            share,
        }
    };

    let second_best = |distance: isize, vote_arr: &[f64]| -> f64 {
        let mut most = 0.0_f64;
        for shift in (2 - farthest)..farthest {
            if (shift - distance).abs() > 3 && shift.abs() > 1 {
                let i = (farthest + shift) as usize;
                let pair_prev = vote_arr[i] + vote_arr[i - 1];
                let pair_next = vote_arr[i] + vote_arr[i + 1];
                most = most.max(pair_prev).max(pair_next);
            }
        }
        most
    };

    let moved_in_dir = |way: isize, acc: &ScrollAcc, near: Option<&NearVotes>| -> bool {
        let forward = best(way, acc);
        let back = best(-way, acc);
        if let Some(near) = near {
            let i_isize = farthest + forward.distance;
            if i_isize < 0 || (i_isize as usize) >= near.votes.len() {
                return false;
            }
            let next_isize = i_isize + way;
            let next_vote = if next_isize >= 0 && (next_isize as usize) < near.votes.len() {
                near.votes[next_isize as usize]
            } else {
                0.0
            };
            let both = near.votes[i_isize as usize] + next_vote;
            if both < near.total * 0.01 || both < second_best(forward.distance, &near.votes) {
                return false;
            }
        }
        if forward.score >= 5.0
            && forward.share >= 0.4
            && forward.score * forward.share > back.score * back.share * 3.0
        {
            return true;
        }
        forward.score >= 20.0
            && forward.share >= 0.2
            && forward.spread
            && forward.score > second_best(forward.distance, &acc.votes) * 3.0
    };

    let way: isize = if query.dy > 0.0 { 1 } else { -1 };
    let began = Instant::now();
    let mut near: Option<NearVotes> = None;

    let start = (cx - (wide as i32 >> 1))
        .max(0)
        .min((width as i32) - (wide as i32)) as usize;
    if look(start, 1, &mut acc, &mut fits_buf) {
        return ScrollOutcome::Unchanged;
    }

    let mut open = [true, true];
    let mut rooms = [[acc.top, acc.bottom], [acc.top, acc.bottom]];
    let mut step_idx = 1usize;

    while open[0] || open[1] {
        if step_idx > 2 && acc.total >= ENOUGH {
            if moved_in_dir(way, &acc, near.as_ref()) {
                return ScrollOutcome::Moved;
            }
            if near.is_none() {
                near = Some(NearVotes {
                    votes: acc.votes.clone(),
                    total: acc.total,
                });
            }
            if began.elapsed() > query.patience {
                return ScrollOutcome::Indeterminate;
            }
        }

        for side in [0usize, 1usize] {
            let offset = (step_idx * wide) as isize;
            let left_isize = if side != 0 {
                (start as isize) + offset
            } else {
                (start as isize) - offset
            };
            if acc.total == 0.0 {
                acc.top = rooms[side][0];
                acc.bottom = rooms[side][1];
            }
            if open[side] {
                if left_isize >= 0 && (left_isize as usize) + wide <= w_usize {
                    let bit_shift = (1 + ((2 * step_idx + side) % 30)) as u32;
                    let stayed = look(
                        left_isize as usize,
                        1u32 << bit_shift,
                        &mut acc,
                        &mut fits_buf,
                    );
                    open[side] = !stayed;
                } else {
                    open[side] = false;
                }
            }
            if acc.total == 0.0 {
                rooms[side] = [acc.top, acc.bottom];
            }
        }
        step_idx += 1;
    }

    if moved_in_dir(way, &acc, near.as_ref()) {
        ScrollOutcome::Moved
    } else if near.is_some() && !moved_in_dir(-way, &acc, near.as_ref()) {
        ScrollOutcome::Indeterminate
    } else {
        ScrollOutcome::Unchanged
    }
}

// ============================================================================
// Fast Strided Full-Frame Screen-Change Detector
// ============================================================================

/// Configuration for fast strided 2D grid screen-change detection ([`sampled_frame_diff`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SampleDiffConfig {
    /// Grid sampling stride in pixels (`>= 1`, default `8` -> 1/64th of pixels inspected).
    pub stride_px: u32,
    /// Per-pixel L1 RGB change threshold (default [`L1_RGB_DIFF_THRESHOLD`] = `84`).
    pub l1_rgb_threshold: i32,
    /// Minimum fraction of sampled points exceeding `l1_rgb_threshold` to declare a change.
    pub min_changed_fraction: f64,
    /// Minimum absolute count of changed sample points required (rejects single-caret jitter).
    pub min_changed_samples: usize,
}

impl Default for SampleDiffConfig {
    fn default() -> Self {
        Self {
            stride_px: 8,
            l1_rgb_threshold: L1_RGB_DIFF_THRESHOLD,
            min_changed_fraction: PATCH_CHANGED_FRACTION,
            min_changed_samples: 4,
        }
    }
}

/// Visual diff telemetry produced by [`sampled_frame_diff`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SampleDiffReport {
    pub changed: bool,
    pub total_samples: usize,
    pub changed_samples: usize,
    pub changed_fraction: f64,
    pub mean_l1_rgb: f64,
    pub max_l1_rgb: i32,
    /// Inclusive bounding box in native pixels enclosing all changed sample points.
    pub dirty_bounds: Option<SamplePixelRect>,
    /// Normalized `0..1000` bounding box enclosing all changed sample points.
    pub dirty_region: Option<MilliBox>,
}

/// Computes a fast strided 2D grid visual diff between two equal-sized `BGRA8888` frames.
pub fn sampled_frame_diff(
    prev: &SampleFrame,
    curr: &SampleFrame,
    config: &SampleDiffConfig,
) -> Result<SampleDiffReport, ScreenSampleError> {
    let expected = expected_bgra_len(prev.width, prev.height)?;
    if prev.width != curr.width || prev.height != curr.height {
        return Err(ScreenSampleError::InvalidDimensions(format!(
            "frame size mismatch: {}x{} vs {}x{}",
            prev.width, prev.height, curr.width, curr.height
        )));
    }
    if prev.bgra.len() < expected || curr.bgra.len() < expected {
        return Err(ScreenSampleError::InvalidDimensions(
            "BGRA buffer shorter than declared dimensions".into(),
        ));
    }

    let stride = config.stride_px.max(1);
    let row_bytes = (prev.width as usize) * 4;
    let mut total_samples = 0usize;
    let mut changed_samples = 0usize;
    let mut l1_sum: u64 = 0;
    let mut max_l1 = 0i32;

    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    let mut y = stride / 2;
    if y >= prev.height {
        y = 0;
    }
    while y < prev.height {
        let base = (y as usize) * row_bytes;
        let mut x = stride / 2;
        if x >= prev.width {
            x = 0;
        }
        while x < prev.width {
            let off = base + (x as usize) * 4;
            let delta = pixel_l1_rgb(&prev.bgra[off..off + 4], &curr.bgra[off..off + 4]);
            total_samples += 1;
            l1_sum += delta as u64;
            if delta > max_l1 {
                max_l1 = delta;
            }
            if delta > config.l1_rgb_threshold {
                changed_samples += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            x = x.saturating_add(stride);
            if stride == 0 {
                break;
            }
        }
        y = y.saturating_add(stride);
    }

    let changed_fraction = if total_samples > 0 {
        (changed_samples as f64) / (total_samples as f64)
    } else {
        0.0
    };
    let mean_l1_rgb = if total_samples > 0 {
        (l1_sum as f64) / (total_samples as f64)
    } else {
        0.0
    };

    let (dirty_bounds, dirty_region) = if changed_samples > 0 {
        let x0 = min_x.saturating_sub(stride / 2);
        let y0 = min_y.saturating_sub(stride / 2);
        let x1 = (max_x.saturating_add(stride.div_ceil(2)).max(x0 + 1)).min(prev.width);
        let y1 = (max_y.saturating_add(stride.div_ceil(2)).max(y0 + 1)).min(prev.height);
        let rect = SamplePixelRect::new(x0, y0, x1 - x0, y1 - y0);
        let wf = f64::from(prev.width);
        let hf = f64::from(prev.height);
        let region = MilliBox::new(
            (f64::from(rect.x) * MILLI_SCALE) / wf,
            (f64::from(rect.y) * MILLI_SCALE) / hf,
            (f64::from(rect.width) * MILLI_SCALE) / wf,
            (f64::from(rect.height) * MILLI_SCALE) / hf,
        );
        (Some(rect), Some(region))
    } else {
        (None, None)
    };

    let changed = changed_samples >= config.min_changed_samples
        && changed_fraction >= config.min_changed_fraction;

    Ok(SampleDiffReport {
        changed,
        total_samples,
        changed_samples,
        changed_fraction,
        mean_l1_rgb,
        max_l1_rgb: max_l1,
        dirty_bounds,
        dirty_region,
    })
}

/// Stateful screen-change detector combining display-key binding, downscaled `<= 1440 px`
/// overview caching, FNV-1a fast-path equality, and strided L1-RGB visual diffing.
#[derive(Debug, Clone)]
pub struct ScreenChangeDetector {
    config: SampleDiffConfig,
    baseline: Option<(DisplayKeyInfo, RenderedSample)>,
}

impl ScreenChangeDetector {
    pub fn new(config: SampleDiffConfig) -> Self {
        Self {
            config,
            baseline: None,
        }
    }

    pub fn reset(&mut self) {
        self.baseline = None;
    }

    pub fn baseline_sample(&self) -> Option<&RenderedSample> {
        self.baseline.as_ref().map(|(_, s)| s)
    }

    /// Observes a new native desktop [`SampleFrame`] on `display`, updating the internal
    /// `<= 1440 px` overview baseline when a meaningful change (or display switch) occurs.
    pub fn observe(
        &mut self,
        frame: &SampleFrame,
        display: DisplayKeyInfo,
    ) -> Result<SampleDiffReport, ScreenSampleError> {
        let full = SamplePixelRect::new(0, 0, frame.width, frame.height);
        let rendered = draw_screen_bgra(frame, full, false)?;

        let Some((prev_display, prev_sample)) = &self.baseline else {
            let total = ((rendered.frame.width.div_ceil(self.config.stride_px.max(1))) as usize)
                * ((rendered.frame.height.div_ceil(self.config.stride_px.max(1))) as usize);
            let full_out = SamplePixelRect::new(0, 0, rendered.frame.width, rendered.frame.height);
            self.baseline = Some((display, rendered));
            return Ok(SampleDiffReport {
                changed: true,
                total_samples: total,
                changed_samples: total,
                changed_fraction: 1.0,
                mean_l1_rgb: 0.0,
                max_l1_rgb: 0,
                dirty_bounds: Some(full_out),
                dirty_region: Some(MilliBox::new(0.0, 0.0, MILLI_SCALE, MILLI_SCALE)),
            });
        };

        // Display change or resolution change always counts as a full target change.
        if *prev_display != display
            || prev_sample.frame.width != rendered.frame.width
            || prev_sample.frame.height != rendered.frame.height
        {
            let total = ((rendered.frame.width.div_ceil(self.config.stride_px.max(1))) as usize)
                * ((rendered.frame.height.div_ceil(self.config.stride_px.max(1))) as usize);
            let full_out = SamplePixelRect::new(0, 0, rendered.frame.width, rendered.frame.height);
            self.baseline = Some((display, rendered));
            return Ok(SampleDiffReport {
                changed: true,
                total_samples: total,
                changed_samples: total,
                changed_fraction: 1.0,
                mean_l1_rgb: 255.0,
                max_l1_rgb: 765,
                dirty_bounds: Some(full_out),
                dirty_region: Some(MilliBox::new(0.0, 0.0, MILLI_SCALE, MILLI_SCALE)),
            });
        }

        if prev_sample.digest == rendered.digest && prev_sample.frame.bgra == rendered.frame.bgra {
            return Ok(SampleDiffReport {
                changed: false,
                total_samples: 0,
                changed_samples: 0,
                changed_fraction: 0.0,
                mean_l1_rgb: 0.0,
                max_l1_rgb: 0,
                dirty_bounds: None,
                dirty_region: None,
            });
        }

        let report = sampled_frame_diff(&prev_sample.frame, &rendered.frame, &self.config)?;
        if report.changed {
            self.baseline = Some((display, rendered));
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_rect(frame: &mut SampleFrame, x: u32, y: u32, w: u32, h: u32, bgra: [u8; 4]) {
        let x1 = (x + w).min(frame.width);
        let y1 = (y + h).min(frame.height);
        let stride = (frame.width as usize) * 4;
        for row in y..y1 {
            let base = (row as usize) * stride;
            for col in x..x1 {
                let off = base + (col as usize) * 4;
                frame.bgra[off..off + 4].copy_from_slice(&bgra);
            }
        }
    }

    #[test]
    fn detail_rect_rounds_inwards_matching_opensky_4k_compositor_vector() {
        let box_region = MilliBox::new(601.0, 251.0, 200.0, 150.0);
        let got = detail_rect(3840, 2160, box_region).expect("valid 4K detail rect");
        assert_eq!(got.rect, SamplePixelRect::new(2308, 543, 767, 323));
        assert_eq!(got.region.x, (2308.0 * 1000.0) / 3840.0);
        assert_eq!(got.region.y, (543.0 * 1000.0) / 2160.0);
        assert_eq!(got.region.w, (767.0 * 1000.0) / 3840.0);
        assert_eq!(got.region.h, (323.0 * 1000.0) / 2160.0);

        // Overflowing right/bottom edge, zero size, negative coordinates, or NaN fail closed.
        assert_eq!(
            detail_rect(3840, 2160, MilliBox::new(950.0, 251.0, 200.0, 150.0)),
            Err(ScreenSampleError::InvalidRegion)
        );
        assert_eq!(
            detail_rect(3840, 2160, MilliBox::new(-1.0, 10.0, 100.0, 100.0)),
            Err(ScreenSampleError::InvalidRegion)
        );
        assert_eq!(
            detail_rect(3840, 2160, MilliBox::new(100.0, 100.0, 0.0, 100.0)),
            Err(ScreenSampleError::InvalidRegion)
        );
        assert_eq!(
            detail_rect(3840, 2160, MilliBox::new(f64::NAN, 100.0, 100.0, 100.0)),
            Err(ScreenSampleError::InvalidRegion)
        );
        assert_eq!(
            detail_rect(0, 2160, box_region),
            Err(ScreenSampleError::InvalidRegion)
        );
    }

    #[test]
    fn detail_sample_scales_overview_to_1440_and_preserves_native_closeup() {
        let mut frame_4k = SampleFrame::solid(3840, 2160, [24, 30, 40, 255]).unwrap();
        paint_rect(&mut frame_4k, 2320, 560, 200, 120, [10, 140, 250, 255]);

        let sample = detail_sample(&frame_4k, MilliBox::new(601.0, 251.0, 200.0, 150.0)).unwrap();
        assert_eq!(sample.frame.frame.width, 1440);
        assert_eq!(sample.frame.frame.height, 810);
        assert_eq!(sample.frame.jpeg_quality, OVERVIEW_JPEG_QUALITY);
        assert!(!sample.frame.detail);

        assert_eq!(sample.image.frame.width, 767);
        assert_eq!(sample.image.frame.height, 323);
        assert_eq!(sample.image.jpeg_quality, DETAIL_JPEG_QUALITY);
        assert!(sample.image.detail);
        assert_ne!(sample.frame.digest, sample.image.digest);

        let (stride_odd, bgr_odd) = bgra_to_padded_bgr24(
            &sample.image.frame.bgra,
            sample.image.frame.width,
            sample.image.frame.height,
        )
        .unwrap();
        assert_eq!(stride_odd, 2304);
        assert_eq!(bgr_odd.len(), (2304 * 323) as usize);

        #[cfg(windows)]
        {
            let overview_jpg = encode_sample_jpeg(&sample.frame).unwrap();
            let detail_jpg = encode_sample_jpeg(&sample.image).unwrap();
            assert!(overview_jpg.starts_with(&[0xFF, 0xD8]));
            assert!(detail_jpg.starts_with(&[0xFF, 0xD8]));
        }
    }

    #[test]
    fn live_sample_tracker_detects_monitor_frame_burst_and_bounds_settle_wait() {
        let mut tracker = LiveSampleTracker::new();
        let s1 = tracker
            .note_listening_sample(
                TrackPlaybackSample {
                    track_id: 7,
                    surface: DisplaySurfaceKind::Monitor,
                    live: true,
                    muted: false,
                    total_video_frames: 100,
                    at_ms: 1_000,
                },
                false,
            )
            .unwrap();
        assert!(!s1.moving);

        // 12 frames over 1,050 ms -> burst detected.
        let s2 = tracker
            .note_listening_sample(
                TrackPlaybackSample {
                    track_id: 7,
                    surface: DisplaySurfaceKind::Monitor,
                    live: true,
                    muted: false,
                    total_video_frames: 112,
                    at_ms: 2_050,
                },
                false,
            )
            .unwrap();
        assert!(s2.moving);

        // Request arrives 400 ms later on same live monitor -> waits 2 frames (<= 120 ms).
        assert_eq!(
            tracker.plan_request_capture(7, true, false, 2_450, false),
            MonitorSettlePlan::WaitFrames {
                frames: 2,
                timeout_ms: 120,
            }
        );
        // Consumed once -> next immediate request does not stall.
        assert_eq!(
            tracker.plan_request_capture(7, true, false, 2_500, false),
            MonitorSettlePlan::Immediate
        );

        // Window-only or stale (> 1500 ms) bursts never trigger monitor waits.
        tracker.note_listening_sample(
            TrackPlaybackSample {
                track_id: 7,
                surface: DisplaySurfaceKind::Monitor,
                live: true,
                muted: false,
                total_video_frames: 200,
                at_ms: 5_000,
            },
            false,
        );
        tracker.note_listening_sample(
            TrackPlaybackSample {
                track_id: 7,
                surface: DisplaySurfaceKind::Monitor,
                live: true,
                muted: false,
                total_video_frames: 220,
                at_ms: 6_000,
            },
            false,
        );
        assert_eq!(
            tracker.plan_request_capture(7, true, false, 7_600, false),
            MonitorSettlePlan::Immediate
        );
    }

    #[test]
    fn stream_deduplicator_binds_display_key_and_emits_settled_wait_once() {
        let disp_a = DisplayKeyInfo {
            id: 1,
            scale_factor_milli: 2000,
            rotation_deg: 0,
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        };
        let disp_b = DisplayKeyInfo { id: 2, ..disp_a };
        assert_eq!(disp_a.display_key(), "1/2/0/0/0/1920/1080");

        let mut dedup = ScreenStreamDeduplicator::new(1000);
        assert_eq!(
            dedup.evaluate(0xAA, disp_a, 100, true, false, false),
            FrameEmitDecision::EmitNow
        );
        assert_eq!(
            dedup.evaluate(0xAA, disp_a, 300, false, false, false),
            FrameEmitDecision::SkipUnchanged
        );
        // Same pixel digest on a DIFFERENT monitor must NOT be skipped.
        assert_eq!(
            dedup.evaluate(0xAA, disp_b, 400, false, false, false),
            FrameEmitDecision::EmitNow
        );
        // Frame changes during action, then settles across two waits -> emit settled once, skip next.
        assert_eq!(
            dedup.evaluate(0xBB, disp_b, 1500, false, false, false),
            FrameEmitDecision::EmitNow
        );
        assert_eq!(
            dedup.evaluate(0xBB, disp_b, 2600, false, true, false),
            FrameEmitDecision::EmitSettledOnce
        );
        assert_eq!(
            dedup.evaluate(0xBB, disp_b, 3700, false, true, false),
            FrameEmitDecision::SkipUnchanged
        );
    }

    #[test]
    fn patch_matches_distinguishes_button_hover_highlight_from_distant_change() {
        let start = SampleFrame::solid(720, 450, [240, 240, 240, 255]).unwrap();
        let mut lit = start.clone();
        // Search button at (450..600, 200..216) in 720x450 pixels (~ x=729, y=462 in 0..1000).
        paint_rect(&mut lit, 450, 200, 150, 16, [90, 90, 90, 255]);
        let button = MilliPoint::new(729.0, 462.0);

        assert!(!patch_matches_region(&start, &lit, None, None, None));
        assert!(patch_matches_region(&start, &lit, None, None, Some(button)));

        // Distant list opens at (100..500, 50..170) -> fails even with `except: Some(button)`.
        let mut distant = lit.clone();
        paint_rect(&mut distant, 100, 50, 400, 120, [90, 90, 90, 255]);
        assert!(!patch_matches_region(
            &start,
            &distant,
            None,
            None,
            Some(button)
        ));
    }

    #[test]
    fn small_change_ignores_blinking_caret_and_catches_single_digit_update() {
        let base = SampleFrame::solid(720, 450, [240, 240, 240, 255]).unwrap();

        // Tall thin blinking cursor (2 px wide x 22 px tall = 44 changed pixels).
        let mut with_caret = base.clone();
        paint_rect(&mut with_caret, 165, 95, 2, 22, [30, 30, 30, 255]);
        assert!(patch_matches_region(&base, &with_caret, None, None, None));
        assert!(!small_change(&base, &with_caret, None, None));

        // Single calculator digit (6 px wide x 14 px tall = 84 changed pixels, < 320 full-screen limit).
        let mut with_digit = base.clone();
        paint_rect(&mut with_digit, 150, 100, 6, 14, [30, 30, 30, 255]);
        assert!(patch_matches_region(&base, &with_digit, None, None, None));
        assert!(small_change(&base, &with_digit, None, None));
    }

    #[test]
    fn left_text_verifies_typed_characters_and_ignores_focus_ring_or_caret() {
        let base = SampleFrame::solid(720, 450, [245, 245, 245, 255]).unwrap();
        // Address field at normalized (x=140, y=66, w=555, h=36) -> pixels ~(100, 30, 400x16).
        let field = MilliBox::new(140.0, 66.0, 555.0, 36.0);

        // Focus ring on top/bottom 1px edge + 2px caret in middle must NOT falsely confirm "example.org".
        let mut caret_and_ring = base.clone();
        paint_rect(&mut caret_and_ring, 100, 30, 400, 1, [40, 120, 240, 255]);
        paint_rect(&mut caret_and_ring, 100, 45, 400, 1, [40, 120, 240, 255]);
        paint_rect(&mut caret_and_ring, 108, 33, 2, 10, [20, 20, 20, 255]);
        assert!(!left_text(&base, &caret_and_ring, field, "example.org"));

        // Actual horizontal glyph run (24 px wide x 8 px tall inside vertical interior) confirms typing!
        let mut typed = caret_and_ring.clone();
        paint_rect(&mut typed, 110, 34, 24, 8, [20, 20, 20, 255]);
        assert!(left_text(&base, &typed, field, "example.org"));
    }

    #[test]
    fn movement_tracker_isolates_video_blocks_from_static_button_spot() {
        let click = MilliPoint::new(800.0, 500.0);
        let area = MilliBox::new(0.0, 0.0, 1000.0, 1000.0);
        let button_box = MilliBox::new(750.0, 450.0, 100.0, 100.0);
        let mut tracker = MovementTracker::new(Some(click), Some(area), Some(button_box));

        let make_video_frame = |shade: u8, button_shade: u8| -> SampleFrame {
            let mut f = SampleFrame::solid(200, 120, [230, 230, 230, 255]).unwrap();
            // Animated video pane on the left (x: 10..80, y: 10..90).
            paint_rect(&mut f, 10, 10, 70, 80, [shade, 40, 255 - shade, 255]);
            // Static target button on the right (x: 150..170, y: 54..66).
            paint_rect(
                &mut f,
                150,
                54,
                20,
                12,
                [button_shade, button_shade, button_shade, 255],
            );
            f
        };

        let shades = [20u8, 80, 140, 200, 50, 110, 170];
        let mut classifier = None;
        for &s in &shades {
            let frame = make_video_frame(s, 60);
            if let MovementStatus::Lively(c) = tracker.observe(&frame) {
                classifier = Some(c);
                break;
            }
        }
        let c = classifier.expect("3 lively rounds should produce MovementClassifier");
        assert!(!c.itself());

        let f_a = make_video_frame(25, 60);
        let f_b = make_video_frame(215, 60);
        assert!(c.spot_matches(&f_a, &f_b));
        assert!(c.rest_matches(&f_a, &f_b));

        // If the button itself or static surrounding UI changes, spot_matches / rest_matches catches it!
        let f_button_changed = make_video_frame(215, 220);
        assert!(!c.spot_matches(&f_a, &f_button_changed));

        let mut f_popup = f_b.clone();
        paint_rect(&mut f_popup, 110, 20, 30, 30, [10, 10, 10, 255]);
        assert!(!c.rest_matches(&f_a, &f_popup));
    }

    // Synthetic textured document generator ported from OpenSky's `action-outcomes.test.js`.
    #[derive(Clone, Copy)]
    struct SheetSpec {
        shift: i32,
        ink: u8,
        paper: u8,
        left: u32,
        right: u32,
        still_before_x: u32,
        list: Option<(u32, u32, u32, u32, u32, i32)>, // (x, y, w, h, words_w, shift)
    }

    impl Default for SheetSpec {
        fn default() -> Self {
            Self {
                shift: 0,
                ink: 40,
                paper: 255,
                left: 60,
                right: 540,
                still_before_x: 0,
                list: None,
            }
        }
    }

    fn make_sheet(spec: SheetSpec) -> SampleFrame {
        let width = 600u32;
        let height = 400u32;
        let mut frame =
            SampleFrame::solid(width, height, [spec.paper, spec.paper, spec.paper, 255]).unwrap();
        let chance = |n: i32| -> f64 {
            let v = (f64::from(n)).sin() * 43758.5453;
            v - v.floor()
        };
        for y in 0..height {
            for x in 0..width {
                let inside = spec.list.and_then(|(lx, ly, lw, lh, words_w, lshift)| {
                    if x >= lx && x < lx + lw && y >= ly && y < ly + lh {
                        Some((lx, words_w, lshift))
                    } else {
                        None
                    }
                });
                if inside.is_some_and(|(lx, words_w, _)| x >= lx + words_w) {
                    continue;
                }
                let row = (y as i32)
                    + if let Some((_, _, lshift)) = inside {
                        7000 + lshift
                    } else if x >= spec.still_before_x && spec.list.is_none() {
                        spec.shift
                    } else {
                        0
                    };
                let line = row.div_euclid(20);
                let in_line = row.rem_euclid(20);
                let letter = in_line < 10
                    && x >= spec.left
                    && x < spec.right
                    && chance(line * 71 + (x as i32 / 25) * 13) > 0.2
                    && chance(line * 311 + in_line * 37 + ((x >> 1) as i32) * 7) > 0.5;
                let c = if letter { spec.ink } else { spec.paper };
                let off = ((y * width + x) as usize) * 4;
                frame.bgra[off] = c;
                frame.bgra[off + 1] = c;
                frame.bgra[off + 2] = c;
            }
        }
        frame
    }

    #[test]
    fn compare_scroll_verifies_direction_pale_text_split_panes_and_indeterminate_jumps() {
        let before = make_sheet(SheetSpec::default());
        let after_down = make_sheet(SheetSpec {
            shift: 90,
            ..SheetSpec::default()
        });
        let at = ScrollSampleQuery::new(500.0, 500.0, 300.0);
        assert!(scroll_moved(&before, &after_down, at));
        assert!(!scroll_moved(
            &before,
            &after_down,
            ScrollSampleQuery::new(500.0, 500.0, -300.0)
        ));
        assert!(scroll_moved(
            &after_down,
            &before,
            ScrollSampleQuery::new(500.0, 500.0, -300.0)
        ));

        // Pale gray text on white paper and empty margin beside text both work.
        let pale_before = make_sheet(SheetSpec {
            ink: 225,
            left: 330,
            ..SheetSpec::default()
        });
        let pale_after = make_sheet(SheetSpec {
            ink: 225,
            left: 330,
            shift: 60,
            ..SheetSpec::default()
        });
        assert!(scroll_moved(
            &pale_before,
            &pale_after,
            ScrollSampleQuery::new(200.0, 500.0, 300.0)
        ));

        // Split pane: left half stationary (0..300), right half scrolled (300..600).
        let split_before = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            still_before_x: 300,
            ..SheetSpec::default()
        });
        let split_after = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            still_before_x: 300,
            shift: 90,
            ..SheetSpec::default()
        });
        assert!(!scroll_moved(
            &split_before,
            &split_after,
            ScrollSampleQuery::new(200.0, 500.0, 300.0)
        ));
        assert!(scroll_moved(
            &split_before,
            &split_after,
            ScrollSampleQuery::new(800.0, 500.0, 300.0)
        ));

        // Embedded small scrollable list surrounded by static text, plus resting user cursor nearby.
        let list_before = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            list: Some((200, 140, 240, 120, 90, 0)),
            ..SheetSpec::default()
        });
        let list_after = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            list: Some((200, 140, 240, 120, 90, 50)),
            ..SheetSpec::default()
        });
        let list_query =
            ScrollSampleQuery::new(620.0, 500.0, 60.0).with_mouse(MilliPoint::new(520.0, 500.0));
        assert!(scroll_moved(&list_before, &list_after, list_query));
        assert!(!scroll_moved(
            &list_before,
            &list_after,
            ScrollSampleQuery::new(500.0, 200.0, 60.0)
        ));

        // Jump larger than the entire page height -> Indeterminate (`null`), not false positive.
        let jump_far = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            shift: 5000,
            ..SheetSpec::default()
        });
        let full_before = make_sheet(SheetSpec {
            left: 0,
            right: 600,
            ..SheetSpec::default()
        });
        assert_eq!(
            compare_scroll(&full_before, &jump_far, at),
            ScrollOutcome::Indeterminate
        );
    }

    #[test]
    fn sampled_frame_diff_and_detector_report_dirty_region_and_skip_noise() {
        let disp = DisplayKeyInfo {
            id: 1,
            scale_factor_milli: 1000,
            rotation_deg: 0,
            x: 0,
            y: 0,
            width: 640,
            height: 360,
        };
        let mut detector = ScreenChangeDetector::new(SampleDiffConfig::default());
        let base = SampleFrame::solid(640, 360, [30, 35, 42, 255]).unwrap();

        // Initial observation seeds baseline.
        let r0 = detector.observe(&base, disp).unwrap();
        assert!(r0.changed);

        // Sub-threshold codec jitter (+10 per channel -> L1 = 30 <= 84) is ignored.
        let mut noisy = base.clone();
        paint_rect(&mut noisy, 0, 0, 640, 360, [40, 45, 52, 255]);
        let r1 = detector.observe(&noisy, disp).unwrap();
        assert!(!r1.changed);
        assert_eq!(r1.changed_samples, 0);
        assert!(r1.dirty_bounds.is_none());

        // Visible dialog appearing in center triggers change + bounded dirty region.
        let mut dialog = base.clone();
        paint_rect(&mut dialog, 200, 100, 240, 160, [235, 238, 245, 255]);
        let r2 = detector.observe(&dialog, disp).unwrap();
        assert!(r2.changed);
        let bounds = r2.dirty_bounds.expect("dirty bounds populated");
        assert!(bounds.x >= 192 && bounds.x <= 208);
        assert!(bounds.y >= 92 && bounds.y <= 108);
        assert!(r2.dirty_region.is_some());
    }
}
