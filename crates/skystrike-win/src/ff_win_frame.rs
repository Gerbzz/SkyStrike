//! Pure-Rust Windows frame capture and monitor cropping helpers.
//!
//! Converts D3D11 staging texture readbacks into packed BGRA frames, crops
//! monitor regions, composites Private-mode per-window captures onto an opaque
//! black canvas, downscales oversized frames with an aspect-preserving box
//! filter, converts frames to 4-byte-aligned 24-bit BGR rows for WIC JPEG
//! encoding, and classifies `Windows.Graphics.Capture` availability failures.

/// Maximum allowed length (in pixels) for the longer edge before encoding.
///
/// A second resize downstream can place model coordinates in a different space
/// than the captured frame.
pub const MAX_EDGE: u32 = 1920;

/// Packed 8-bit BGRA pixel buffer (`width * 4` bytes per row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bgra {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Bgra {
    /// Creates an opaque black `width x height` BGRA frame (`[0, 0, 0, 255]`).
    pub fn black(width: u32, height: u32) -> Bgra {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let mut data = vec![0u8; len];
        for px in data.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        Bgra {
            width,
            height,
            data,
        }
    }

    /// Unpacks a mapped D3D11 staging texture whose rows are `row_pitch` bytes
    /// apart into a tightly packed [`Bgra`] buffer.
    pub fn from_rows(
        width: u32,
        height: u32,
        row_pitch: usize,
        src: &[u8],
    ) -> Result<Bgra, String> {
        let row = (width as usize)
            .checked_mul(4)
            .ok_or_else(|| "capture: frame dimensions overflow".to_string())?;
        if row_pitch < row {
            return Err("capture: short texture readback".into());
        }
        let required = if height == 0 {
            0
        } else {
            row_pitch
                .checked_mul(height as usize - 1)
                .and_then(|n| n.checked_add(row))
                .ok_or_else(|| "capture: frame dimensions overflow".to_string())?
        };
        if src.len() < required {
            return Err("capture: short texture readback".into());
        }
        let total = row
            .checked_mul(height as usize)
            .ok_or_else(|| "capture: frame dimensions overflow".to_string())?;
        let mut data = Vec::with_capacity(total);
        for y in 0..height as usize {
            let start = y * row_pitch;
            data.extend_from_slice(&src[start..start + row]);
        }
        Ok(Bgra {
            width,
            height,
            data,
        })
    }

    fn px(&self, x: u32, y: u32) -> &[u8] {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        &self.data[i..i + 4]
    }
}

/// Scales `src` down until neither edge exceeds `max_edge`, preserving aspect
/// ratio with a box filter.
pub fn fit(src: Bgra, max_edge: u32) -> Bgra {
    let edge = max_edge.max(1);
    if src.height <= src.width.max(edge) || src.width == 0 || src.height == 0 {
        return downscale(src, edge);
    }
    // Fix the height directly; a narrow portrait crop may already be 1 px wide.
    let width = ((src.width as u64 * edge as u64) / src.height as u64).max(1) as u32;
    resize(src, width, edge)
}

/// Returns `true` when a captured frame's content dimensions contain pixels.
///
/// Windows Graphics Capture emits `0x0` (or negative) sizes while a window is
/// minimized or actively resizing; those frames must be skipped.
pub fn has_pixels(width: i32, height: i32) -> bool {
    width > 0 && height > 0
}

/// Returns `true` when the frame content (`[width, height]`) outgrew the
/// allocated capture buffers (`[width, height]`), indicating a clipped readback.
pub fn cut_off(content: [i32; 2], buffers: [i32; 2]) -> bool {
    content[0] > buffers[0] || content[1] > buffers[1]
}

fn clamp_rect(r: [f64; 4], w: u32, h: u32) -> Option<[u32; 4]> {
    let x0 = r[0].floor().max(0.0) as i64;
    let y0 = r[1].floor().max(0.0) as i64;
    let x1 = ((r[0] + r[2]).ceil() as i64).min(w as i64);
    let y1 = ((r[1] + r[3]).ceil() as i64).min(h as i64);
    (x1 > x0 && y1 > y0).then_some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

/// Extracts the sub-rectangle of `src` (whose top-left pixel lies at global
/// `origin`) that falls inside `region` (`[x, y, width, height]` in global pixels).
pub fn crop(src: &Bgra, origin: [f64; 2], region: [f64; 4]) -> Result<Bgra, String> {
    let local = [
        region[0] - origin[0],
        region[1] - origin[1],
        region[2],
        region[3],
    ];
    let [x, y, w, h] =
        clamp_rect(local, src.width, src.height).ok_or("capture: region outside the display")?;
    let expected = (src.width as usize)
        .saturating_mul(src.height as usize)
        .saturating_mul(4);
    if src.data.len() < expected {
        return Err("capture: short source image".into());
    }
    let mut data = Vec::with_capacity(w as usize * h as usize * 4);
    for row in y..y + h {
        let start = (row as usize * src.width as usize + x as usize) * 4;
        data.extend_from_slice(&src.data[start..start + w as usize * 4]);
    }
    Ok(Bgra {
        width: w,
        height: h,
        data,
    })
}

/// One captured window layer for Private-mode compositing.
pub struct Layer<'a> {
    pub image: &'a Bgra,
    /// Global pixel coordinate of `image`'s top-left pixel.
    pub origin: [f64; 2],
    /// Global `[x, y, width, height]` rectangle retained from this layer.
    pub keep: [f64; 4],
}

/// Outcome of reading a single target window during Private-mode capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowRead {
    /// Captured pixel buffer.
    Pixels(Bgra),
    /// Read succeeded, but the pixels must be discarded (owner changed mid-read).
    Dropped,
    /// Windows refused to create/read a capture item for this window.
    Refused(String),
}

/// Reads each target window in `wanted` (paint order) for Private mode.
///
/// Secondary windows that refuse capture (e.g. `0x80070057` on Windows 10) or
/// are dropped mid-read map to `None` so [`composite_windows`] paints opaque
/// black in their paint-order slot instead of exposing underlying windows.
/// Fails closed if `main` is refused, if all windows fail/drop with a refusal,
/// or if `read` returns any hard error.
pub fn read_windows<W: Copy + PartialEq>(
    wanted: &[W],
    main: Option<W>,
    mut read: impl FnMut(W) -> Result<WindowRead, String>,
) -> Result<Vec<(W, Option<Bgra>)>, String> {
    let mut images = Vec::with_capacity(wanted.len());
    let mut first_refusal = None;
    for &w in wanted {
        match read(w)? {
            WindowRead::Pixels(img) => images.push((w, Some(img))),
            WindowRead::Dropped => images.push((w, None)),
            WindowRead::Refused(e) => {
                if Some(w) == main {
                    return Err(e);
                }
                first_refusal.get_or_insert(e);
                images.push((w, None));
            }
        }
    }
    match first_refusal {
        Some(e) if images.iter().all(|(_, img)| img.is_none()) => Err(e),
        _ => Ok(images),
    }
}

/// Composites `region` from Private-mode `parts` (`(window, full_rect, keep_rect)`
/// in bottom-to-top paint order) and the per-window `read` results.
///
/// A window present in `read` with `None` is painted opaque black over its
/// kept region so occluded windows beneath it never bleed through; windows
/// absent from `read` are skipped.
pub fn composite_windows<W: PartialEq>(
    region: [f64; 4],
    parts: &[(W, [f64; 4], [f64; 4])],
    read: &[(W, Option<Bgra>)],
) -> Bgra {
    let find_read = |w: &W| read.iter().find(|(r, _)| r == w).map(|(_, img)| img);
    let blacks: Vec<Option<Bgra>> = parts
        .iter()
        .map(|(w, rect, _)| {
            matches!(find_read(w), Some(None)).then(|| {
                Bgra::black(
                    rect[2].round().max(1.0) as u32,
                    rect[3].round().max(1.0) as u32,
                )
            })
        })
        .collect();
    let layers: Vec<Layer<'_>> = parts
        .iter()
        .zip(&blacks)
        .filter_map(|((w, rect, keep), black)| {
            let image = match find_read(w)? {
                Some(img) => img,
                None => black.as_ref()?,
            };
            Some(Layer {
                image,
                origin: [rect[0], rect[1]],
                keep: *keep,
            })
        })
        .collect();
    composite(region, &layers)
}

/// Composites `layers` (bottom-to-top) onto an opaque black canvas covering `region`.
pub fn composite(region: [f64; 4], layers: &[Layer<'_>]) -> Bgra {
    let w = region[2].round().max(1.0) as u32;
    let h = region[3].round().max(1.0) as u32;
    let mut out = Bgra::black(w, h);
    for layer in layers {
        let local = [
            layer.keep[0] - region[0],
            layer.keep[1] - region[1],
            layer.keep[2],
            layer.keep[3],
        ];
        let Some([x, y, kw, kh]) = clamp_rect(local, w, h) else {
            continue;
        };
        // Find contiguous source-column runs and copy each span across rows.
        let src_x = |ox: u32| region[0] + ox as f64 - layer.origin[0];
        let mut ox = x;
        while ox < x + kw {
            let gx = src_x(ox);
            if !(0.0..layer.image.width as f64).contains(&gx) {
                ox += 1;
                continue;
            }
            let sx = gx as u32;
            // Fractional origins can repeat or skip a column at rounding boundaries.
            let limit = (x + kw - ox).min(layer.image.width - sx);
            let len = (1..limit)
                .find(|&i| src_x(ox + i) as u32 != sx + i)
                .unwrap_or(limit);
            let bytes = len as usize * 4;
            for oy in y..y + kh {
                let gy = region[1] + oy as f64 - layer.origin[1];
                if !(0.0..layer.image.height as f64).contains(&gy) {
                    continue;
                }
                let s = (gy as usize * layer.image.width as usize + sx as usize) * 4;
                let d = (oy as usize * w as usize + ox as usize) * 4;
                let src_row = &layer.image.data[s..s + bytes];
                let dst_row = &mut out.data[d..d + bytes];
                for (to, from) in dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src_row.as_chunks::<4>().0.iter())
                {
                    // Preserve opaque 255 alpha in the composited output.
                    to[..3].copy_from_slice(&from[..3]);
                }
            }
            ox += len;
        }
    }
    out
}

/// Scales `src` down to at most `max_width` pixels wide (box filter),
/// preserving aspect ratio.
pub fn downscale(src: Bgra, max_width: u32) -> Bgra {
    let max_width = max_width.max(1);
    if src.width <= max_width || src.height == 0 {
        return src;
    }
    let w = max_width;
    let h = ((src.height as u64 * w as u64) / src.width as u64).max(1) as u32;
    resize(src, w, h)
}

fn resize(src: Bgra, w: u32, h: u32) -> Bgra {
    let mut data = vec![0u8; w as usize * h as usize * 4];
    for y in 0..h {
        let y0 = y as u64 * src.height as u64 / h as u64;
        let y1 = ((y as u64 + 1) * src.height as u64 / h as u64).max(y0 + 1);
        for x in 0..w {
            let x0 = x as u64 * src.width as u64 / w as u64;
            let x1 = ((x as u64 + 1) * src.width as u64 / w as u64).max(x0 + 1);
            let mut acc = [0u64; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = src.px(sx as u32, sy as u32);
                    for c in 0..4 {
                        acc[c] += p[c] as u64;
                    }
                }
            }
            let n = (y1 - y0) * (x1 - x0);
            let i = (y as usize * w as usize + x as usize) * 4;
            for c in 0..4 {
                data[i + c] = (acc[c] / n) as u8;
            }
        }
    }
    Bgra {
        width: w,
        height: h,
        data,
    }
}

/// Converts packed 32-bit BGRA to 24-bit BGR (`GUID_WICPixelFormat24bppBGR`)
/// with each scanline padded to a 4-byte boundary. Returns `(stride, buffer)`.
pub fn to_bgr24(src: &Bgra) -> (u32, Vec<u8>) {
    let stride = (src.width as usize * 3).div_ceil(4) * 4;
    let mut out = vec![0u8; stride * src.height as usize];
    for y in 0..src.height as usize {
        let row_src = &src.data[y * src.width as usize * 4..];
        let row_dst = &mut out[y * stride..];
        for (x, dst_px) in row_dst[..src.width as usize * 3]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            let s = x * 4;
            dst_px.copy_from_slice(&row_src[s..s + 3]);
        }
    }
    (stride as u32, out)
}

/// Diagnoses why `Windows.Graphics.Capture` cannot start, or returns `None` if
/// capture is available.
///
/// Any `Some(reason)` fails closed:
/// - Session `0` (SSH or service logon) has no interactive desktop or DWM.
/// - `!consent_allowed` means `graphicsCaptureProgrammatic` is denied in
///   Windows Privacy & security settings.
/// - `supported` reflects `GraphicsCaptureSession::IsSupported()`.
pub fn capture_unavailable(
    session: Option<u32>,
    consent_allowed: bool,
    supported: Result<bool, String>,
) -> Option<String> {
    if session == Some(0) {
        return Some(
            "capture: this process runs in Windows session 0 (an SSH or service logon), which has no desktop \
             to capture. Run SkyStrike from a signed-in desktop session, or use --fake"
                .into(),
        );
    }
    if !consent_allowed {
        return Some(
            "capture: screen capture is turned off for apps in Windows Settings > Privacy & security \
             (graphicsCaptureProgrammatic is denied); allow it there before running SkyStrike"
                .into(),
        );
    }
    match supported {
        Ok(true) => None,
        Ok(false) => Some(
            "capture: Windows says screen capture (Windows.Graphics.Capture) is not available in this session. \
             It needs Windows 10 1903 or later and a desktop with a display driver: a remote, virtual or \
             locked-down session (no GPU or Basic Display Adapter only, capture blocked by policy) can turn it \
             off. Run SkyStrike from the signed-in desktop of this PC, or use --fake to check the rest"
                .into(),
        ),
        Err(e) => Some(format!(
            "capture: the Windows.Graphics.Capture check failed: {e}. Run SkyStrike from the signed-in \
             desktop of this PC, and include this line if you report it"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FrameMapping {
        region: [f64; 4],
        frame: [u32; 2],
    }

    impl FrameMapping {
        fn to_global(&self, px: i64, py: i64) -> Result<(f64, f64), String> {
            let [w, h] = self.frame;
            if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                return Err("bad_command: point outside the frame".into());
            }
            let sx = self.region[2] / w as f64;
            let sy = self.region[3] / h as f64;
            Ok((
                self.region[0] + (px as f64 + 0.5) * sx,
                self.region[1] + (py as f64 + 0.5) * sy,
            ))
        }
    }

    fn click(region: [f64; 4], out: &Bgra, px: i64, py: i64) -> (f64, f64) {
        FrameMapping {
            region,
            frame: [out.width, out.height],
        }
        .to_global(px, py)
        .unwrap()
    }

    fn solid(w: u32, h: u32, bgr: [u8; 3]) -> Bgra {
        let mut b = Bgra::black(w, h);
        for px in b.data.as_chunks_mut::<4>().0 {
            px[..3].copy_from_slice(&bgr);
        }
        b
    }

    #[test]
    fn one_window_that_refuses_its_capture_is_black_and_the_others_still_make_the_frame() {
        const REFUSED: &str = "capture: window item: The parameter is incorrect. (0x80070057)";
        let main = solid(8, 2, [10, 20, 30]);
        let parts = [
            (1, [0.0, 0.0, 8.0, 2.0], [0.0, 0.0, 8.0, 2.0]),
            (2, [2.0, 0.0, 2.0, 2.0], [2.0, 0.0, 2.0, 2.0]),
        ];
        let refuse_2 = |hwnd| match hwnd {
            1 => Ok(WindowRead::Pixels(main.clone())),
            _ => Ok(WindowRead::Refused(REFUSED.to_string())),
        };
        let read = read_windows(&[1, 2], Some(1), refuse_2).unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!((read[0].0, read[1].0, read[1].1.is_none()), (1, 2, true));
        let frame = composite_windows([0.0, 0.0, 8.0, 2.0], &parts, &read);
        let px = |x: usize, y: usize| &frame.data[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
        for x in [0, 1, 4, 7] {
            assert_eq!(px(x, 0), &[10, 20, 30, 255], "column {x}");
        }
        for (x, y) in [(2, 0), (3, 0), (2, 1), (3, 1)] {
            assert_eq!(px(x, y), &[0, 0, 0, 255], "({x}, {y})");
        }

        let drop_2 = |hwnd| match hwnd {
            1 => Ok(WindowRead::Pixels(main.clone())),
            _ => Ok(WindowRead::Dropped),
        };
        let read = read_windows(&[1, 2], Some(1), drop_2).unwrap();
        let dropped = composite_windows([0.0, 0.0, 8.0, 2.0], &parts, &read);
        assert_eq!(&dropped.data[2 * 4..2 * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&dropped.data[..4], &[10, 20, 30, 255]);

        let refuse_1 = |hwnd| match hwnd {
            1 => Ok(WindowRead::Refused(REFUSED.to_string())),
            _ => Ok(WindowRead::Pixels(main.clone())),
        };
        assert_eq!(
            read_windows(&[1, 2], Some(1), refuse_1).unwrap_err(),
            REFUSED
        );

        let all = read_windows(&[1, 2], None, |_| {
            Ok(WindowRead::Refused(REFUSED.to_string()))
        });
        assert_eq!(all.unwrap_err(), REFUSED);

        let broken = read_windows(&[1, 2], Some(1), |hwnd| match hwnd {
            1 => Ok(WindowRead::Pixels(main.clone())),
            _ => Err("capture: no frame".to_string()),
        });
        assert_eq!(broken.unwrap_err(), "capture: no frame");

        let all_dropped = read_windows(&[1, 2], Some(1), |_| Ok(WindowRead::Dropped)).unwrap();
        assert!(all_dropped.iter().all(|(_, img)| img.is_none()));

        let dropped_and_refused = read_windows(&[1, 2], Some(1), |hwnd| match hwnd {
            1 => Ok(WindowRead::Dropped),
            _ => Ok(WindowRead::Refused(REFUSED.to_string())),
        });
        assert_eq!(
            dropped_and_refused.unwrap_err(),
            REFUSED,
            "nothing was read"
        );
    }

    #[test]
    fn composite_windows_skips_unwanted_windows_not_in_read() {
        let main = solid(4, 2, [11, 22, 33]);
        let parts = [
            (1, [0.0, 0.0, 4.0, 2.0], [0.0, 0.0, 4.0, 2.0]),
            (99, [0.0, 0.0, 4.0, 2.0], [0.0, 0.0, 4.0, 2.0]),
        ];
        let read = [(1, Some(main))];
        let frame = composite_windows([0.0, 0.0, 4.0, 2.0], &parts, &read);
        assert_eq!(&frame.data[..4], &[11, 22, 33, 255]);
    }

    #[test]
    fn capture_reports_the_real_error_and_what_to_try() {
        assert_eq!(capture_unavailable(Some(7), true, Ok(true)), None);
        assert_eq!(capture_unavailable(None, true, Ok(true)), None);
        let off = capture_unavailable(Some(7), true, Ok(false)).unwrap();
        assert!(
            off.contains("not available in this session") && off.contains("--fake"),
            "{off}"
        );
        let why = capture_unavailable(
            Some(7),
            true,
            Err("Class not registered (0x80040154)".into()),
        )
        .unwrap();
        assert!(
            why.contains("0x80040154") && why.contains("check failed") && !why.contains("1903"),
            "{why}"
        );
        let missing_session = capture_unavailable(None, true, Ok(false)).unwrap();
        assert!(missing_session.contains("not available"));
    }

    #[test]
    fn empty_capture_frames_have_no_pixels() {
        assert!(!has_pixels(0, 720));
        assert!(!has_pixels(1280, 0));
        assert!(!has_pixels(-1, -1));
        assert!(!has_pixels(0, 0));
        assert!(has_pixels(1280, 720));
        assert!(has_pixels(1, 1));
    }

    #[test]
    fn fit_caps_the_height_of_portrait_frames() {
        for ((w, h), want) in [
            ((2160, 3840), (1080, 1920)),
            ((1600, 2560), (1200, 1920)),
            ((1920, 2880), (1280, 1920)),
            ((1, 2160), (1, 1920)),
            ((2, 4096), (1, 1920)),
            ((1001, 3000), (640, 1920)),
        ] {
            let out = fit(Bgra::black(w, h), MAX_EDGE);
            assert_eq!((out.width, out.height), want, "{w}x{h}");
        }
        for ((w, h), want) in [
            ((3840, 2160), (1920, 1080)),
            ((3440, 1440), (1920, 803)),
            ((1920, 1080), (1920, 1080)),
            ((1080, 1920), (1080, 1920)),
        ] {
            let out = fit(Bgra::black(w, h), MAX_EDGE);
            assert_eq!((out.width, out.height), want, "{w}x{h}");
        }
        let zero_h = fit(Bgra::black(4000, 0), MAX_EDGE);
        assert_eq!((zero_h.width, zero_h.height), (4000, 0));
    }

    #[test]
    fn fit_averages_rows_even_when_the_width_cannot_shrink() {
        let mut strip = Bgra::black(1, 4);
        for (i, px) in strip.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = 20 * i as u8;
        }
        let out = fit(strip, 2);
        assert_eq!((out.width, out.height), (1, 2));
        assert_eq!(out.data, [10, 0, 0, 255, 50, 0, 0, 255]);
    }

    #[test]
    fn fit_keeps_both_edges_within_the_cap_and_the_aspect() {
        for w in 1..=40 {
            for h in 1..=40 {
                let src = Bgra::black(w, h);
                let out = fit(src.clone(), 16);
                let got = format!("{w}x{h} -> {}x{}", out.width, out.height);
                if w.max(h) <= 16 {
                    assert_eq!(out, src, "{got}");
                    continue;
                }
                if h <= w {
                    assert_eq!(out, downscale(src, 16), "{got}");
                }
                assert_eq!(out.width.max(out.height), 16, "{got}");
                assert!(out.width.min(out.height) >= 1, "{got}");
                let skew = (out.width * h).abs_diff(out.height * w);
                assert!(skew <= w.max(h), "{got}");
            }
        }
    }

    #[test]
    fn clicks_on_a_fitted_portrait_frame_land_on_both_axes() {
        let region = [1920.0, 0.0, 2160.0, 3840.0];
        let old = downscale(Bgra::black(2160, 3840), MAX_EDGE);
        assert_eq!((old.width, old.height), (1920, 3413));
        let out = fit(Bgra::black(2160, 3840), MAX_EDGE);
        assert_eq!((out.width, out.height), (1080, 1920));
        assert_eq!(click(region, &out, 0, 0), (1921.0, 1.0));
        assert_eq!(click(region, &out, 540, 960), (1920.0 + 1081.0, 1921.0));
        assert_eq!(click(region, &out, 1079, 1919), (1920.0 + 2159.0, 3839.0));

        let map = FrameMapping {
            region,
            frame: [out.width, out.height],
        };
        assert!(map.to_global(0, 1920).is_err());
        assert!(map.to_global(1080, 0).is_err());

        let region = [0.0, 0.0, 1001.0, 3000.0];
        let out = fit(Bgra::black(1001, 3000), MAX_EDGE);
        assert_eq!((out.width, out.height), (640, 1920));
        let (x, y) = click(region, &out, 639, 1919);
        assert!(
            (1000.0..1001.0).contains(&x) && (2998.0..3000.0).contains(&y),
            "{x},{y}"
        );
    }

    #[test]
    fn clicks_on_a_landscape_frame_map_as_before() {
        let region = [0.0, 0.0, 3840.0, 2160.0];
        let out = fit(Bgra::black(3840, 2160), MAX_EDGE);
        assert_eq!(out, downscale(Bgra::black(3840, 2160), MAX_EDGE));
        assert_eq!((out.width, out.height), (1920, 1080));
        assert_eq!(click(region, &out, 0, 0), (1.0, 1.0));
        assert_eq!(click(region, &out, 960, 540), (1921.0, 1081.0));
        assert_eq!(click(region, &out, 1919, 1079), (3839.0, 2159.0));

        let region = [-1920.0, 0.0, 1920.0, 1080.0];
        let out = fit(Bgra::black(1920, 1080), MAX_EDGE);
        assert_eq!((out.width, out.height), (1920, 1080));
        assert_eq!(click(region, &out, 100, 200), (-1820.0 + 0.5, 200.5));
    }

    #[test]
    fn readback_strips_row_padding() {
        let mut rows = vec![0u8; 2 * 16];
        rows[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        rows[16..24].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let b = Bgra::from_rows(2, 2, 16, &rows).unwrap();
        assert_eq!(b.data, (1..=16).collect::<Vec<u8>>());
        assert!(Bgra::from_rows(2, 2, 4, &rows).is_err());
        assert!(Bgra::from_rows(2, 3, 16, &rows).is_err());
        let empty = Bgra::from_rows(2, 0, 8, &[]).unwrap();
        assert_eq!(empty.data, Vec::<u8>::new());
    }

    #[test]
    fn a_frame_is_cut_off_only_when_its_content_outgrew_the_buffers() {
        assert!(!cut_off([522, 379], [522, 379]));
        assert!(!cut_off([400, 300], [522, 379]), "a smaller window fits");
        assert!(cut_off([900, 379], [522, 379]), "wider");
        assert!(cut_off([522, 640], [522, 379]), "taller");
        assert!(
            cut_off([900, 300], [522, 379]),
            "wider and shorter is still cut off"
        );
    }

    #[test]
    fn crop_takes_the_region_from_a_display_with_an_origin() {
        let mut d = solid(4, 2, [0, 0, 0]);
        let (x, y, width) = (3, 1, 4);
        d.data[(y * width + x) * 4] = 77;
        let c = crop(&d, [-4.0, 0.0], [-1.0, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!((c.width, c.height, c.data[0]), (1, 1, 77));
        assert!(crop(&d, [0.0, 0.0], [10.0, 10.0, 5.0, 5.0]).is_err());

        // Partial overlap clamps to display bounds.
        let clipped = crop(&d, [0.0, 0.0], [2.0, 0.0, 10.0, 5.0]).unwrap();
        assert_eq!((clipped.width, clipped.height), (2, 2));
        assert_eq!(clipped.px(1, 1)[0], 77);
    }

    #[test]
    fn composite_holds_only_the_target_windows_on_black() {
        let red = solid(4, 4, [0, 0, 255]);
        let blue = solid(4, 4, [255, 0, 0]);
        let layers = [
            Layer {
                image: &red,
                origin: [101.0, 101.0],
                keep: [101.0, 101.0, 4.0, 4.0],
            },
            Layer {
                image: &blue,
                origin: [104.0, 102.0],
                keep: [104.0, 102.0, 4.0, 4.0],
            },
        ];
        let out = composite([100.0, 100.0, 10.0, 6.0], &layers);
        let at = |x: usize, y: usize| out.data[(y * 10 + x) * 4..(y * 10 + x) * 4 + 3].to_vec();
        assert_eq!((out.width, out.height), (10, 6));
        assert_eq!(at(0, 0), vec![0, 0, 0], "padding is black");
        assert_eq!(at(1, 1), vec![0, 0, 255]);
        assert_eq!(at(4, 2), vec![255, 0, 0], "upper window wins");
        assert_eq!(at(9, 0), vec![0, 0, 0]);

        let small = solid(1, 1, [9, 9, 9]);
        let out = composite(
            [0.0, 0.0, 3.0, 1.0],
            &[Layer {
                image: &small,
                origin: [0.0, 0.0],
                keep: [0.0, 0.0, 3.0, 1.0],
            }],
        );
        assert_eq!(&out.data[..3], &[9, 9, 9]);
        assert_eq!(&out.data[4..7], &[0, 0, 0]);
    }

    #[test]
    fn composite_keeps_lower_pixels_outside_the_upper_capture() {
        let region = [-3.0, -1.0, 5.0, 3.0];
        let lower = solid(5, 3, [9, 7, 8]);
        let mut upper = solid(3, 2, [0, 7, 8]);
        for (i, pixel) in upper.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[0] = i as u8 + 1;
            pixel[3] = 0;
        }
        let layers = [
            Layer {
                image: &lower,
                origin: [-3.0, -1.0],
                keep: region,
            },
            Layer {
                image: &upper,
                origin: [-2.0, -1.0],
                keep: region,
            },
        ];
        let out = composite(region, &layers);
        let expected = [9, 1, 2, 3, 9, 9, 4, 5, 6, 9, 9, 9, 9, 9, 9];
        let pixels: Vec<_> = expected
            .into_iter()
            .flat_map(|blue| [blue, 7, 8, 255])
            .collect();
        assert_eq!(out.data, pixels);
    }

    #[test]
    fn composite_keeps_the_pixel_mapping_at_fractional_origins() {
        let mut image = solid(7, 1, [0, 0, 0]);
        for (i, pixel) in image.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[0] = i as u8 + 1;
        }
        let layer = Layer {
            image: &image,
            origin: [0.1, 0.0],
            keep: [1.1, 0.0, 5.0, 1.0],
        };
        let out = composite([0.1, 0.0, 7.0, 1.0], &[layer]);
        let blue: Vec<_> = out.data.as_chunks::<4>().0.iter().map(|p| p[0]).collect();
        assert_eq!(blue, [0, 2, 3, 4, 4, 6, 0]);
    }

    fn composite_per_pixel(region: [f64; 4], layers: &[Layer<'_>]) -> Bgra {
        let w = region[2].round().max(1.0) as u32;
        let h = region[3].round().max(1.0) as u32;
        let mut out = Bgra::black(w, h);
        for l in layers {
            let local = [
                l.keep[0] - region[0],
                l.keep[1] - region[1],
                l.keep[2],
                l.keep[3],
            ];
            let Some([x, y, kw, kh]) = clamp_rect(local, w, h) else {
                continue;
            };
            for oy in y..y + kh {
                for ox in x..x + kw {
                    let gx = region[0] + ox as f64 - l.origin[0];
                    let gy = region[1] + oy as f64 - l.origin[1];
                    if gx < 0.0
                        || gy < 0.0
                        || gx >= l.image.width as f64
                        || gy >= l.image.height as f64
                    {
                        continue;
                    }
                    let src = l.image.px(gx as u32, gy as u32);
                    let i = (oy as usize * w as usize + ox as usize) * 4;
                    out.data[i..i + 3].copy_from_slice(&src[..3]);
                }
            }
        }
        out
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn coord(&mut self, span: u64) -> f64 {
            const FRACTIONS: [f64; 8] = [0.0, 0.0, 0.1, 0.2, 0.25, 0.3, 0.7, 0.9];
            let whole = (self.next() % (2 * span + 1)) as f64 - span as f64;
            whole + FRACTIONS[(self.next() % 8) as usize]
        }
    }

    #[test]
    fn composite_matches_the_per_pixel_mapping_on_random_layouts() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2_000 {
            let region = [
                r.coord(50),
                r.coord(50),
                r.coord(30).abs() + 1.0,
                r.coord(20).abs() + 1.0,
            ];
            let images: Vec<Bgra> = (0..1 + r.next() % 3)
                .map(|_| {
                    let (w, h) = (1 + r.next() % 40, 1 + r.next() % 30);
                    let data = (0..w * h * 4).map(|_| r.next() as u8).collect();
                    Bgra {
                        width: w as u32,
                        height: h as u32,
                        data,
                    }
                })
                .collect();
            let layers: Vec<Layer<'_>> = images
                .iter()
                .map(|image| Layer {
                    image,
                    origin: [r.coord(60), r.coord(60)],
                    keep: [
                        r.coord(60),
                        r.coord(60),
                        r.coord(45).abs(),
                        r.coord(45).abs(),
                    ],
                })
                .collect();
            assert_eq!(
                composite(region, &layers).data,
                composite_per_pixel(region, &layers).data,
                "region {region:?}"
            );
        }
    }

    #[test]
    fn downscale_keeps_aspect_and_averages() {
        let mut b = solid(4, 2, [0, 0, 0]);
        b.data[0] = 200;
        let d = downscale(b.clone(), 2);
        assert_eq!((d.width, d.height), (2, 1));
        assert_eq!(d.data[0], 50, "four pixels averaged");
        assert_eq!(downscale(b.clone(), 1920), b, "small frames untouched");
    }

    #[test]
    fn bgr24_rows_are_padded_to_four_bytes() {
        let (stride, buf) = to_bgr24(&solid(3, 2, [1, 2, 3]));
        assert_eq!(stride, 12);
        assert_eq!(&buf[..9], &[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        assert_eq!(buf.len(), 24);
    }

    #[test]
    fn capture_in_session_zero_names_the_session_not_the_windows_version() {
        for consent in [true, false] {
            for supported in [
                Ok(true),
                Ok(false),
                Err("the specified service is not installed".to_string()),
            ] {
                let why = capture_unavailable(Some(0), consent, supported).unwrap();
                assert!(why.contains("session 0"), "{why}");
                assert!(!why.contains("1903"), "{why}");
            }
        }
    }

    #[test]
    fn denied_capture_consent_fails_closed_even_when_capture_is_supported() {
        for session in [Some(1), None] {
            for supported in [Ok(true), Ok(false), Err("0x80070005".to_string())] {
                let why = capture_unavailable(session, false, supported).unwrap();
                assert!(
                    why.contains("Privacy & security")
                        && why.contains("graphicsCaptureProgrammatic"),
                    "{why}"
                );
            }
        }
    }

    #[test]
    fn capture_reports_the_real_error_and_the_version_only_when_unsupported() {
        assert_eq!(capture_unavailable(Some(7), true, Ok(true)), None);
        assert_eq!(capture_unavailable(None, true, Ok(true)), None);
        let unsupported = capture_unavailable(Some(7), true, Ok(false)).unwrap();
        assert!(unsupported.contains("1903"));
        let why = capture_unavailable(Some(7), true, Err("0x80070424".into())).unwrap();
        assert!(why.contains("0x80070424") && !why.contains("1903"), "{why}");
    }
}
