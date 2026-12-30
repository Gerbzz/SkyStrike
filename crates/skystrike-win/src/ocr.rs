//! Native zero-binary Windows WinRT OCR (`Windows.Media.Ocr.OcrEngine`) with ROI gating
//! and a deterministic pure-Rust high-contrast text-region fallback.
//!
//! The `winrt-ocr` feature is enabled by default in `crates/skystrike-win/Cargo.toml`
//! alongside `windows` features `Media_Ocr`, `Graphics_Imaging`, `Storage_Streams`, and
//! `Foundation_Collections`. When no user-profile OCR language pack is installed (or on
//! non-Windows targets), [`WinRtOcrEngine`] transparently falls back to the deterministic
//! pure-Rust ROI text-region detector so ROI gating, line/word segmentation, and
//! bounding-box projection remain operational with zero external binaries.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use skystrike_core::UiElement;

use crate::WinError;

/// Exact `windows = "0.62"` crate features required to compile the native WinRT OCR path.
pub const REQUIRED_WINRT_OCR_FEATURES: &[&str] = &[
    "Media_Ocr",
    "Graphics_Imaging",
    "Storage_Streams",
    "Foundation_Collections",
];

/// Default threshold for automatic OCR ROI gating: trigger OCR whenever UIA yields
/// fewer than 4 named non-container nodes inside the target ROI.
pub const DEFAULT_MIN_UIA_NAMED_NODES: usize = 4;

/// UIA container / structural control types excluded when counting named leaf nodes for OCR gating.
const CONTAINER_CONTROL_TYPES: &[&str] = &[
    "window",
    "pane",
    "group",
    "document",
    "custom",
    "list",
    "tree",
    "table",
    "scrollbar",
    "toolbar",
    "statusbar",
    "titlebar",
    "menubar",
    "tab",
    "header",
    "other",
];

/// Pixel channel order of an input raster buffer supplied to [`WinRtOcrEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    #[default]
    Rgba8,
    Bgra8,
}

/// Which OCR implementation produced an [`OcrExtractionResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrBackendKind {
    /// Native `Windows.Media.Ocr.OcrEngine::TryCreateFromUserProfileLanguages`.
    WinRt,
    /// Deterministic pure-Rust high-contrast stroke-band text-region detector.
    FallbackRegionDetector,
}

/// Why [`should_trigger_ocr`] allowed or skipped OCR execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrGateReason {
    /// UIA produced fewer than `threshold` named non-container nodes in the ROI.
    SparseUiaTree,
    /// UIA already covers the ROI densely; OCR is unnecessary.
    DenseUiaCoverage,
}

/// Result of evaluating ROI OCR gating against a live UIA snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrGateDecision {
    pub should_run: bool,
    pub named_non_container_count: usize,
    pub threshold: usize,
    pub reason: OcrGateReason,
}

/// Extracted word (or fallback text-region token) with full-frame `[left, top, right, bottom]` box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrWordBox {
    pub text: String,
    /// `[left, top, right, bottom]` in full-frame pixels.
    pub bounds: [i32; 4],
    pub line_index: usize,
    pub word_index: usize,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl OcrWordBox {
    pub fn center(&self) -> (i32, i32) {
        (
            (i64::from(self.bounds[0]) + i64::from(self.bounds[2])).div_euclid(2) as i32,
            (i64::from(self.bounds[1]) + i64::from(self.bounds[3])).div_euclid(2) as i32,
        )
    }

    pub fn width(&self) -> u32 {
        self.bounds[2].saturating_sub(self.bounds[0]).max(0) as u32
    }

    pub fn height(&self) -> u32 {
        self.bounds[3].saturating_sub(self.bounds[1]).max(0) as u32
    }
}

/// Extracted line composed of ordered [`OcrWordBox`] spans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrLineBox {
    pub text: String,
    /// Union `[left, top, right, bottom]` box across all words in this line.
    pub bounds: [i32; 4],
    pub words: Vec<OcrWordBox>,
}

/// Ranked query match returned by [`OcrExtractionResult::match_query`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrQueryMatch {
    pub text: String,
    pub bounds: [i32; 4],
    pub line_index: usize,
    pub score: f32,
    pub exact: bool,
}

impl OcrQueryMatch {
    pub fn center(&self) -> (i32, i32) {
        (
            (i64::from(self.bounds[0]) + i64::from(self.bounds[2])).div_euclid(2) as i32,
            (i64::from(self.bounds[1]) + i64::from(self.bounds[3])).div_euclid(2) as i32,
        )
    }
}

/// Complete OCR extraction payload for one frame/ROI pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrExtractionResult {
    pub backend: OcrBackendKind,
    /// Effective clamped `[left, top, right, bottom]` ROI inside the source frame.
    pub roi: [i32; 4],
    pub lines: Vec<OcrLineBox>,
    pub words: Vec<OcrWordBox>,
    pub full_text: String,
    pub elapsed_ms: u64,
    pub text_angle_deg: Option<f64>,
}

impl OcrExtractionResult {
    /// Matches `query` against individual extracted words AND contiguous multi-word spans on the
    /// same line (e.g. `"Save As"` merges the boxes for `"Save"` and `"As"`), sorted best-first.
    pub fn match_query(&self, query: &str) -> Vec<OcrQueryMatch> {
        let norm_query = normalize_ocr_text(query);
        if norm_query.is_empty() {
            return Vec::new();
        }
        let query_tokens: Vec<&str> = norm_query.split_whitespace().collect();
        let mut matches = Vec::new();

        for (line_idx, line) in self.lines.iter().enumerate() {
            // Contiguous word windows matching multi-word queries cleanly.
            let win_len = query_tokens.len();
            if win_len > 1 && line.words.len() >= win_len {
                for start in 0..=(line.words.len() - win_len) {
                    let slice = &line.words[start..start + win_len];
                    let joined = slice
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let norm_span = normalize_ocr_text(&joined);
                    if let Some((score, exact)) = score_text_pair(&norm_query, &norm_span) {
                        let bounds = union_boxes(slice.iter().map(|w| w.bounds));
                        matches.push(OcrQueryMatch {
                            text: joined,
                            bounds,
                            line_index: line_idx,
                            score,
                            exact,
                        });
                    }
                }
            }

            // Single-word matches.
            for word in &line.words {
                let norm_word = normalize_ocr_text(&word.text);
                if let Some((score, exact)) = score_text_pair(&norm_query, &norm_word) {
                    matches.push(OcrQueryMatch {
                        text: word.text.clone(),
                        bounds: word.bounds,
                        line_index: line_idx,
                        score,
                        exact,
                    });
                }
            }
        }

        matches.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.exact.cmp(&a.exact))
                .then_with(|| a.line_index.cmp(&b.line_index))
                .then_with(|| a.bounds[1].cmp(&b.bounds[1]))
                .then_with(|| a.bounds[0].cmp(&b.bounds[0]))
        });
        // Deduplicate identical bounding boxes keeping the highest score.
        let mut deduped: Vec<OcrQueryMatch> = Vec::with_capacity(matches.len());
        for candidate in matches {
            if !deduped.iter().any(|m| m.bounds == candidate.bounds) {
                deduped.push(candidate);
            }
        }
        deduped
    }
}

/// Returns `true` when this binary was compiled with the native Windows `winrt-ocr` feature.
pub const fn is_winrt_ocr_compiled() -> bool {
    cfg!(all(windows, feature = "winrt-ocr"))
}

/// Returns `true` if a UIA control type string represents a structural container rather than
/// a directly labeled leaf control.
pub fn is_container_control_type(control_type: &str) -> bool {
    let trimmed = control_type.trim();
    trimmed.is_empty()
        || CONTAINER_CONTROL_TYPES
            .iter()
            .any(|c| trimmed.eq_ignore_ascii_case(c))
}

fn rects_intersect(a: [i32; 4], b: [i32; 4]) -> bool {
    a[2] > a[0]
        && a[3] > a[1]
        && b[2] > b[0]
        && b[3] > b[1]
        && a[0] < b[2]
        && b[0] < a[2]
        && a[1] < b[3]
        && b[1] < a[3]
}

/// Counts visible, non-password, non-container UIA elements carrying a non-empty name
/// inside `roi` (or across the entire snapshot when `roi` is `None`).
pub fn count_named_non_container_uia_nodes(elements: &[UiElement], roi: Option<[i32; 4]>) -> usize {
    elements
        .iter()
        .filter(|el| {
            !el.is_password
                && !el.name.trim().is_empty()
                && !is_container_control_type(&el.control_type)
                && roi.is_none_or(|r| rects_intersect(el.bounds, r))
        })
        .count()
}

/// Evaluates automatic ROI OCR gating: triggers OCR whenever UIA exposes fewer than
/// `min_named_nodes` (default [`DEFAULT_MIN_UIA_NAMED_NODES`] = 4) named non-container nodes.
pub fn should_trigger_ocr(
    elements: &[UiElement],
    roi: Option<[i32; 4]>,
    min_named_nodes: usize,
) -> OcrGateDecision {
    let count = count_named_non_container_uia_nodes(elements, roi);
    let should_run = count < min_named_nodes;
    OcrGateDecision {
        should_run,
        named_non_container_count: count,
        threshold: min_named_nodes,
        reason: if should_run {
            OcrGateReason::SparseUiaTree
        } else {
            OcrGateReason::DenseUiaCoverage
        },
    }
}

/// Configuration parameters for [`WinRtOcrEngine`] and its pure-Rust ROI text-region fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrConfig {
    /// Minimum named non-container UIA nodes required before skipping OCR.
    pub min_uia_named_nodes: usize,
    /// Allow falling back to the pure-Rust stroke-band text-region detector when WinRT OCR
    /// is not compiled in or no user-profile OCR language pack is installed.
    pub allow_fallback: bool,
    /// Adjacent-pixel luma contrast threshold for fallback text stroke detection (`1..=255`).
    pub fallback_contrast_threshold: u8,
    /// Minimum horizontal gap (pixels) separating adjacent words on the same text line.
    pub fallback_word_gap_px: u32,
    /// Minimum/maximum height (pixels) for a fallback detected text line band.
    pub fallback_min_line_height_px: u32,
    pub fallback_max_line_height_px: u32,
    /// Maximum number of word boxes returned per extraction call.
    pub max_words: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            min_uia_named_nodes: DEFAULT_MIN_UIA_NAMED_NODES,
            allow_fallback: true,
            fallback_contrast_threshold: 36,
            fallback_word_gap_px: 4,
            fallback_min_line_height_px: 5,
            fallback_max_line_height_px: 96,
            max_words: 512,
        }
    }
}

/// Native WinRT OCR facade with automatic ROI gating and deterministic pure-Rust fallback.
#[derive(Debug, Clone)]
pub struct WinRtOcrEngine {
    config: OcrConfig,
}

impl Default for WinRtOcrEngine {
    fn default() -> Self {
        Self::new(OcrConfig::default())
    }
}

impl WinRtOcrEngine {
    pub fn new(config: OcrConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &OcrConfig {
        &self.config
    }

    /// Evaluates the `< 4 named non-container UIA nodes` gate for `roi`.
    pub fn gate(&self, elements: &[UiElement], roi: Option<[i32; 4]>) -> OcrGateDecision {
        should_trigger_ocr(elements, roi, self.config.min_uia_named_nodes)
    }

    /// Runs OCR only when [`Self::gate`] reports sparse UIA coverage inside `roi`.
    pub fn recognize_if_needed(
        &self,
        elements: &[UiElement],
        pixels: &[u8],
        frame_width: u32,
        frame_height: u32,
        format: PixelFormat,
        roi: Option<[i32; 4]>,
    ) -> Result<Option<OcrExtractionResult>, WinError> {
        if !self.gate(elements, roi).should_run {
            return Ok(None);
        }
        self.recognize(pixels, frame_width, frame_height, format, roi)
            .map(Some)
    }

    /// Extracts word/line bounding boxes from `pixels` inside `roi` (or full frame if `None`).
    ///
    /// Uses native `Windows.Media.Ocr.OcrEngine` when compiled with the `winrt-ocr` feature on
    /// Windows, falling back to [`detect_text_regions_fallback`] when `allow_fallback` is true.
    pub fn recognize(
        &self,
        pixels: &[u8],
        frame_width: u32,
        frame_height: u32,
        format: PixelFormat,
        roi: Option<[i32; 4]>,
    ) -> Result<OcrExtractionResult, WinError> {
        let clamped_roi = validate_and_clamp_roi(pixels, frame_width, frame_height, roi)?;

        #[cfg(all(windows, feature = "winrt-ocr"))]
        {
            match recognize_winrt_native(
                pixels,
                frame_width,
                format,
                clamped_roi,
                self.config.max_words,
            ) {
                Ok(result) => return Ok(result),
                Err(err) if !self.config.allow_fallback => return Err(err),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "WinRT OcrEngine unavailable; falling back to pure-Rust ROI text-region detector"
                    );
                }
            }
        }

        if !self.config.allow_fallback {
            return Err(WinError::Os(format!(
                "WinRT OCR feature 'winrt-ocr' is not enabled (required windows features: {})",
                REQUIRED_WINRT_OCR_FEATURES.join(", ")
            )));
        }

        Ok(detect_text_regions_fallback(
            pixels,
            frame_width,
            format,
            clamped_roi,
            &self.config,
        ))
    }
}

fn validate_and_clamp_roi(
    pixels: &[u8],
    frame_width: u32,
    frame_height: u32,
    roi: Option<[i32; 4]>,
) -> Result<[i32; 4], WinError> {
    if frame_width == 0 || frame_height == 0 {
        return Err(WinError::Os(
            "OCR frame width and height must be positive".into(),
        ));
    }
    let expected_bytes = (frame_width as usize)
        .checked_mul(frame_height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| WinError::Os("OCR frame dimensions overflowed buffer size".into()))?;
    if pixels.len() != expected_bytes {
        return Err(WinError::Os(format!(
            "OCR pixel buffer length {} does not match {}x{}x4 ({expected_bytes})",
            pixels.len(),
            frame_width,
            frame_height
        )));
    }
    let max_w = i32::try_from(frame_width)
        .map_err(|_| WinError::Os("OCR frame width exceeds i32::MAX".into()))?;
    let max_h = i32::try_from(frame_height)
        .map_err(|_| WinError::Os("OCR frame height exceeds i32::MAX".into()))?;
    let raw = roi.unwrap_or([0, 0, max_w, max_h]);
    let left = raw[0].clamp(0, max_w);
    let top = raw[1].clamp(0, max_h);
    let right = raw[2].clamp(0, max_w);
    let bottom = raw[3].clamp(0, max_h);
    if right <= left || bottom <= top {
        return Err(WinError::Os(format!(
            "OCR ROI [{}, {}, {}, {}] is empty after clamping to {}x{}",
            raw[0], raw[1], raw[2], raw[3], frame_width, frame_height
        )));
    }
    Ok([left, top, right, bottom])
}

/// Native Windows 10/11 WinRT `Windows.Media.Ocr.OcrEngine` path.
#[cfg(all(windows, feature = "winrt-ocr"))]
fn recognize_winrt_native(
    pixels: &[u8],
    frame_width: u32,
    format: PixelFormat,
    roi: [i32; 4],
    max_words: usize,
) -> Result<OcrExtractionResult, WinError> {
    use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;

    let started = Instant::now();
    let roi_w = (roi[2] - roi[0]) as u32;
    let roi_h = (roi[3] - roi[1]) as u32;

    let max_dim = OcrEngine::MaxImageDimension()
        .map_err(|e| WinError::Os(format!("OcrEngine::MaxImageDimension failed: {e}")))?;
    if roi_w > max_dim || roi_h > max_dim {
        return Err(WinError::Os(format!(
            "OCR ROI {roi_w}x{roi_h} exceeds WinRT OcrEngine::MaxImageDimension ({max_dim})"
        )));
    }

    let engine = OcrEngine::TryCreateFromUserProfileLanguages().map_err(|e| {
        WinError::Os(format!(
            "OcrEngine::TryCreateFromUserProfileLanguages failed: {e}"
        ))
    })?;

    // Extract ROI into tight BGRA8 buffer (natively supported by Windows.Media.Ocr).
    let mut bgra = Vec::with_capacity((roi_w as usize) * (roi_h as usize) * 4);
    let stride = (frame_width as usize) * 4;
    for y in roi[1]..roi[3] {
        let row_start = (y as usize) * stride + (roi[0] as usize) * 4;
        let row_end = row_start + (roi_w as usize) * 4;
        let row = &pixels[row_start..row_end];
        match format {
            PixelFormat::Bgra8 => bgra.extend_from_slice(row),
            PixelFormat::Rgba8 => {
                for px in row.as_chunks::<4>().0 {
                    bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
        }
    }

    let writer =
        DataWriter::new().map_err(|e| WinError::Os(format!("DataWriter::new failed: {e}")))?;
    writer
        .WriteBytes(&bgra)
        .map_err(|e| WinError::Os(format!("DataWriter::WriteBytes failed: {e}")))?;
    let buffer = writer
        .DetachBuffer()
        .map_err(|e| WinError::Os(format!("DataWriter::DetachBuffer failed: {e}")))?;

    let bitmap = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
        &buffer,
        BitmapPixelFormat::Bgra8,
        roi_w as i32,
        roi_h as i32,
        BitmapAlphaMode::Ignore,
    )
    .map_err(|e| {
        WinError::Os(format!(
            "SoftwareBitmap::CreateCopyWithAlphaFromBuffer failed: {e}"
        ))
    })?;

    let ocr_result = engine
        .RecognizeAsync(&bitmap)
        .map_err(|e| WinError::Os(format!("OcrEngine::RecognizeAsync start failed: {e}")))?
        .join()
        .map_err(|e| WinError::Os(format!("OcrEngine::RecognizeAsync join failed: {e}")))?;

    let text_angle_deg = ocr_result.TextAngle().ok().and_then(|r| r.Value().ok());
    let full_text = ocr_result
        .Text()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();

    let raw_lines = ocr_result
        .Lines()
        .map_err(|e| WinError::Os(format!("OcrResult::Lines failed: {e}")))?;

    let mut lines = Vec::new();
    let mut words = Vec::new();

    'outer: for (line_idx, line) in raw_lines.into_iter().enumerate() {
        let raw_words = match line.Words() {
            Ok(w) => w,
            Err(_) => continue,
        };
        let mut line_words = Vec::new();
        for (word_idx, word) in raw_words.into_iter().enumerate() {
            if words.len() >= max_words {
                break 'outer;
            }
            let text = word.Text().map(|s| s.to_string_lossy()).unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            let rect = match word.BoundingRect() {
                Ok(r) => r,
                Err(_) => continue,
            };
            let left = roi[0] + rect.X.floor() as i32;
            let top = roi[1] + rect.Y.floor() as i32;
            let right = roi[0] + (rect.X + rect.Width).ceil() as i32;
            let bottom = roi[1] + (rect.Y + rect.Height).ceil() as i32;
            if right <= left || bottom <= top {
                continue;
            }
            let wbox = OcrWordBox {
                text,
                bounds: [left, top, right, bottom],
                line_index: line_idx,
                word_index: word_idx,
                confidence: 0.95,
            };
            words.push(wbox.clone());
            line_words.push(wbox);
        }
        if !line_words.is_empty() {
            let line_text = line
                .Text()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|_| {
                    line_words
                        .iter()
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                });
            let bounds = union_boxes(line_words.iter().map(|w| w.bounds));
            lines.push(OcrLineBox {
                text: line_text,
                bounds,
                words: line_words,
            });
        }
    }

    Ok(OcrExtractionResult {
        backend: OcrBackendKind::WinRt,
        roi,
        lines,
        words,
        full_text,
        elapsed_ms: started.elapsed().as_millis() as u64,
        text_angle_deg,
    })
}

/// Deterministic pure-Rust high-contrast text-region segmenter over an RGBA8/BGRA8 ROI.
///
/// Computes Rec.601 integer luminance and horizontal/vertical edge transitions, then projects
/// edge energy along rows (to isolate text line bands) and columns (to isolate word boxes),
/// offsetting every output box back into full-frame pixel coordinates.
pub fn detect_text_regions_fallback(
    pixels: &[u8],
    frame_width: u32,
    format: PixelFormat,
    roi: [i32; 4],
    config: &OcrConfig,
) -> OcrExtractionResult {
    let started = Instant::now();
    let roi_w = (roi[2] - roi[0]) as usize;
    let roi_h = (roi[3] - roi[1]) as usize;
    let stride = (frame_width as usize) * 4;

    // 1. Compute integer luminance plane over ROI.
    let mut luma = vec![0u8; roi_w * roi_h];
    for ry in 0..roi_h {
        let fy = (roi[1] as usize) + ry;
        let row_offset = fy * stride + (roi[0] as usize) * 4;
        for rx in 0..roi_w {
            let i = row_offset + rx * 4;
            let (r, g, b) = match format {
                PixelFormat::Rgba8 => (pixels[i], pixels[i + 1], pixels[i + 2]),
                PixelFormat::Bgra8 => (pixels[i + 2], pixels[i + 1], pixels[i]),
            };
            luma[ry * roi_w + rx] =
                ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b) + 128) >> 8) as u8;
        }
    }

    // 2. Binary edge map + horizontal row projection.
    let thresh = config.fallback_contrast_threshold.max(1);
    let mut edge_map = vec![0u8; roi_w * roi_h];
    let mut row_edges = vec![0u32; roi_h];

    for ry in 0..roi_h {
        let mut count = 0u32;
        for rx in 0..roi_w {
            let cur = luma[ry * roi_w + rx];
            let horiz = rx > 0 && cur.abs_diff(luma[ry * roi_w + (rx - 1)]) >= thresh;
            let vert = ry > 0 && cur.abs_diff(luma[(ry - 1) * roi_w + rx]) >= thresh;
            if horiz || vert {
                edge_map[ry * roi_w + rx] = 1;
                count += 1;
            }
        }
        row_edges[ry] = count;
    }

    // 3. Segment contiguous horizontal text-line bands (bridging 1-px internal gaps).
    let mut raw_bands: Vec<(usize, usize)> = Vec::new();
    let mut band_start: Option<usize> = None;
    let mut empty_run = 0usize;
    for (ry, &edges) in row_edges.iter().enumerate() {
        if edges >= 2 {
            if band_start.is_none() {
                band_start = Some(ry);
            }
            empty_run = 0;
        } else if let Some(start) = band_start {
            empty_run += 1;
            if empty_run > 1 {
                let end = ry + 1 - empty_run;
                raw_bands.push((start, end));
                band_start = None;
                empty_run = 0;
            }
        }
    }
    if let Some(start) = band_start {
        let end = roi_h.saturating_sub(empty_run);
        if end > start {
            raw_bands.push((start, end));
        }
    }

    let min_h = config.fallback_min_line_height_px.max(1) as usize;
    let max_h = config.fallback_max_line_height_px.max(min_h as u32) as usize;
    let word_gap = config.fallback_word_gap_px.max(1) as usize;

    let mut lines = Vec::new();
    let mut words = Vec::new();

    for (y0, y1) in raw_bands {
        let band_h = y1.saturating_sub(y0);
        if band_h < min_h || band_h > max_h {
            continue;
        }
        // Vertical projection inside the line band.
        let mut col_edges = vec![0u32; roi_w];
        for ry in y0..y1 {
            let row = &edge_map[ry * roi_w..(ry + 1) * roi_w];
            for (rx, &e) in row.iter().enumerate() {
                col_edges[rx] += u32::from(e);
            }
        }

        let mut word_spans: Vec<(usize, usize, u32)> = Vec::new();
        let mut w_start: Option<usize> = None;
        let mut gap = 0usize;
        let mut active_edges = 0u32;

        for (rx, &ce) in col_edges.iter().enumerate() {
            if ce > 0 {
                if w_start.is_none() {
                    w_start = Some(rx);
                    active_edges = 0;
                }
                active_edges = active_edges.saturating_add(ce);
                gap = 0;
            } else if let Some(start) = w_start {
                gap += 1;
                if gap >= word_gap {
                    let end = rx + 1 - gap;
                    if end.saturating_sub(start) >= 3 {
                        word_spans.push((start, end, active_edges));
                    }
                    w_start = None;
                    gap = 0;
                    active_edges = 0;
                }
            }
        }
        if let Some(start) = w_start {
            let end = roi_w.saturating_sub(gap);
            if end.saturating_sub(start) >= 3 {
                word_spans.push((start, end, active_edges));
            }
        }

        if word_spans.is_empty() {
            continue;
        }

        let line_idx = lines.len();
        let mut line_words = Vec::with_capacity(word_spans.len());
        for (word_idx, (x0, x1, edges)) in word_spans.into_iter().enumerate() {
            if words.len() >= config.max_words {
                break;
            }
            let area = ((x1 - x0) * band_h).max(1) as f32;
            let density = (edges as f32 / area).clamp(0.0, 1.0);
            let confidence = (0.35 + density * 0.55).clamp(0.1, 0.90);
            let bounds = [
                roi[0] + x0 as i32,
                roi[1] + y0 as i32,
                roi[0] + x1 as i32,
                roi[1] + y1 as i32,
            ];
            let wbox = OcrWordBox {
                text: format!("region_l{line_idx}_w{word_idx}"),
                bounds,
                line_index: line_idx,
                word_index: word_idx,
                confidence,
            };
            words.push(wbox.clone());
            line_words.push(wbox);
        }

        if !line_words.is_empty() {
            let bounds = union_boxes(line_words.iter().map(|w| w.bounds));
            let text = line_words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(OcrLineBox {
                text,
                bounds,
                words: line_words,
            });
        }
        if words.len() >= config.max_words {
            break;
        }
    }

    let full_text = lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    OcrExtractionResult {
        backend: OcrBackendKind::FallbackRegionDetector,
        roi,
        lines,
        words,
        full_text,
        elapsed_ms: started.elapsed().as_millis() as u64,
        text_angle_deg: None,
    }
}

fn union_boxes(mut iter: impl Iterator<Item = [i32; 4]>) -> [i32; 4] {
    let Some(first) = iter.next() else {
        return [0, 0, 0, 0];
    };
    iter.fold(first, |acc, b| {
        [
            acc[0].min(b[0]),
            acc[1].min(b[1]),
            acc[2].max(b[2]),
            acc[3].max(b[3]),
        ]
    })
}

fn normalize_ocr_text(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn score_text_pair(norm_query: &str, norm_candidate: &str) -> Option<(f32, bool)> {
    if norm_query.is_empty() || norm_candidate.is_empty() {
        return None;
    }
    if norm_candidate == norm_query {
        return Some((1.0, true));
    }
    if norm_candidate.starts_with(norm_query) || norm_query.starts_with(norm_candidate) {
        let min_len = norm_query.len().min(norm_candidate.len()) as f32;
        let max_len = norm_query.len().max(norm_candidate.len()) as f32;
        let ratio = min_len / max_len;
        if ratio >= 0.5 {
            return Some((0.75 + 0.2 * ratio, false));
        }
    }
    if norm_candidate.contains(norm_query) {
        let ratio = norm_query.len() as f32 / norm_candidate.len() as f32;
        return Some((0.65 + 0.2 * ratio, false));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ui(name: &str, control_type: &str, bounds: [i32; 4], is_password: bool) -> UiElement {
        UiElement {
            runtime_id: vec![1, 2],
            name: name.into(),
            control_type: control_type.into(),
            bounds,
            is_enabled: true,
            is_password,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }
    }

    /// Paints a synthetic bitmap-style glyph block (alternating vertical strokes) into RGBA8.
    fn paint_glyph_word(
        buf: &mut [u8],
        frame_w: usize,
        x0: usize,
        y0: usize,
        width: usize,
        height: usize,
    ) {
        for y in y0..(y0 + height) {
            for x in x0..(x0 + width) {
                let stroke = (x - x0) % 2 == 0 || y == y0 || y == y0 + height - 1;
                if stroke {
                    let idx = (y * frame_w + x) * 4;
                    buf[idx] = 245;
                    buf[idx + 1] = 245;
                    buf[idx + 2] = 245;
                    buf[idx + 3] = 255;
                }
            }
        }
    }

    #[test]
    fn roi_gate_triggers_below_four_named_non_container_nodes() {
        let elements = vec![
            // Containers and unnamed/password nodes must NOT count toward UIA density.
            make_ui("Main Window", "Window", [0, 0, 800, 600], false),
            make_ui("Canvas Pane", "Pane", [0, 0, 800, 600], false),
            make_ui("   ", "Button", [10, 10, 50, 30], false),
            make_ui("Secret", "Edit", [10, 40, 120, 60], true),
            // Three valid named non-container nodes inside ROI [0, 0, 400, 300]:
            make_ui("File", "MenuItem", [10, 10, 40, 28], false),
            make_ui("Edit", "MenuItem", [50, 10, 80, 28], false),
            make_ui("View", "MenuItem", [90, 10, 120, 28], false),
            // Fourth valid node lies OUTSIDE ROI:
            make_ui("Help", "MenuItem", [500, 10, 540, 28], false),
        ];

        let decision = should_trigger_ocr(
            &elements,
            Some([0, 0, 400, 300]),
            DEFAULT_MIN_UIA_NAMED_NODES,
        );
        assert!(decision.should_run);
        assert_eq!(decision.named_non_container_count, 3);
        assert_eq!(decision.reason, OcrGateReason::SparseUiaTree);

        // Full-frame includes the 4th node ("Help") -> dense UIA coverage skips OCR.
        let full = should_trigger_ocr(&elements, None, DEFAULT_MIN_UIA_NAMED_NODES);
        assert!(!full.should_run);
        assert_eq!(full.named_non_container_count, 4);
        assert_eq!(full.reason, OcrGateReason::DenseUiaCoverage);
    }

    #[test]
    fn fallback_detector_segments_lines_and_words_with_roi_offset() {
        let w = 200usize;
        let h = 120usize;
        let mut pixels = vec![16u8; w * h * 4];
        for px in pixels.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }

        // Line 0 inside ROI [20, 20, 180, 100]: two words separated by 12 px gap.
        paint_glyph_word(&mut pixels, w, 30, 30, 24, 12);
        paint_glyph_word(&mut pixels, w, 66, 30, 30, 12);
        // Line 1 inside ROI: one word below a 20 px vertical gap.
        paint_glyph_word(&mut pixels, w, 34, 62, 40, 14);

        let res = detect_text_regions_fallback(
            &pixels,
            w as u32,
            PixelFormat::Rgba8,
            [20, 20, 180, 100],
            &OcrConfig::default(),
        );

        assert_eq!(res.backend, OcrBackendKind::FallbackRegionDetector);
        assert_eq!(res.roi, [20, 20, 180, 100]);
        assert_eq!(res.lines.len(), 2);
        assert_eq!(res.words.len(), 3);
        assert_eq!(res.lines[0].words.len(), 2);
        assert_eq!(res.lines[1].words.len(), 1);

        // Every word box must stay offset in full-frame coordinates inside the painted regions.
        let w0 = &res.lines[0].words[0];
        let w1 = &res.lines[0].words[1];
        let w2 = &res.lines[1].words[0];
        assert!(w0.bounds[0] >= 29 && w0.bounds[2] <= 56);
        assert!(w1.bounds[0] >= 65 && w1.bounds[2] <= 98);
        assert!(w2.bounds[1] >= 61 && w2.bounds[3] <= 78);
    }

    #[test]
    fn engine_recognize_executes_active_backend_cleanly() {
        let w = 200usize;
        let h = 120usize;
        let mut pixels = vec![16u8; w * h * 4];
        for px in pixels.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        paint_glyph_word(&mut pixels, w, 30, 30, 24, 12);

        let engine = WinRtOcrEngine::default();
        let res = engine
            .recognize(
                &pixels,
                w as u32,
                h as u32,
                PixelFormat::Rgba8,
                Some([20, 20, 180, 100]),
            )
            .expect("active OCR engine succeeds");
        assert_eq!(res.roi, [20, 20, 180, 100]);
        if !is_winrt_ocr_compiled() {
            assert_eq!(res.backend, OcrBackendKind::FallbackRegionDetector);
            assert_eq!(res.words.len(), 1);
        }
    }

    #[test]
    fn match_query_merges_multi_word_line_spans_and_ranks_exact_first() {
        let line0 = OcrLineBox {
            text: "Save As Draft".into(),
            bounds: [10, 20, 140, 36],
            words: vec![
                OcrWordBox {
                    text: "Save".into(),
                    bounds: [10, 20, 48, 36],
                    line_index: 0,
                    word_index: 0,
                    confidence: 0.95,
                },
                OcrWordBox {
                    text: "As".into(),
                    bounds: [54, 20, 74, 36],
                    line_index: 0,
                    word_index: 1,
                    confidence: 0.95,
                },
                OcrWordBox {
                    text: "Draft".into(),
                    bounds: [80, 20, 140, 36],
                    line_index: 0,
                    word_index: 2,
                    confidence: 0.95,
                },
            ],
        };
        let result = OcrExtractionResult {
            backend: OcrBackendKind::WinRt,
            roi: [0, 0, 200, 100],
            words: line0.words.clone(),
            lines: vec![line0],
            full_text: "Save As Draft".into(),
            elapsed_ms: 4,
            text_angle_deg: Some(0.0),
        };

        let multi = result.match_query("save as");
        assert!(!multi.is_empty());
        assert!(multi[0].exact);
        assert_eq!(multi[0].bounds, [10, 20, 74, 36]);
        assert_eq!(multi[0].center(), (42, 28));

        let single = result.match_query("draft");
        assert_eq!(single.len(), 1);
        assert!(single[0].exact);
        assert_eq!(single[0].bounds, [80, 20, 140, 36]);
    }

    #[test]
    fn recognize_rejects_mismatched_buffer_and_empty_roi() {
        let engine = WinRtOcrEngine::default();
        assert!(
            engine
                .recognize(&[0u8; 16], 4, 4, PixelFormat::Rgba8, None)
                .is_err()
        );
        assert!(
            engine
                .recognize(&[0u8; 64], 4, 4, PixelFormat::Rgba8, Some([3, 3, 2, 2]))
                .is_err()
        );
    }

    #[test]
    fn recognize_if_needed_skips_when_uia_is_dense() {
        let dense = vec![
            make_ui("A", "Button", [0, 0, 10, 10], false),
            make_ui("B", "Button", [10, 0, 20, 10], false),
            make_ui("C", "Button", [20, 0, 30, 10], false),
            make_ui("D", "Button", [30, 0, 40, 10], false),
        ];
        let engine = WinRtOcrEngine::default();
        let buf = vec![0u8; 64 * 64 * 4];
        let skipped = engine
            .recognize_if_needed(&dense, &buf, 64, 64, PixelFormat::Rgba8, None)
            .unwrap();
        assert!(skipped.is_none());
    }
}
