//! OpenSky pre-click target drift, pixel stability, and unambiguous OCR target-pointing engine.
//!
//! Clean-room pure-Rust port of OpenSky's target verification & pointing pipeline:
//! - Unambiguous complete-label OCR target matching (`match_label`), local-contrast summed-area
//!   table white-ink binarization (`mask_bgra_local_contrast`), and single-active-job bounded
//!   worker pool (`LabelPool`) with `700 ms` active timeout worker recycling and `120 s` idle
//!   eviction (`pointing.js` + `label-worker.js`).
//! - Pre-click `240×108` (`CLICK_PATCH`) & `key_area + 4 px` pixel drift verification
//!   (`patch_matches_target`), slow-approach landing zone threshold
//!   (`is_within_click_landing_zone`), post-type character spread verification
//!   (`left_text_in_area`), subtle non-caret state change detection (`small_change_in_area`),
//!   and 3-frame `8×8`-block lively/animated surface isolation (`MovementAnalyzer`)
//!   (`controls/review.js`, `controls/map.js`, `controls/guard.js`).
//! - Pre-click target identity, focus stability, hover-highlight baseline caching
//!   (`HoverBaselineCache`), one-shot transient redraw check, and bounded post-redraw calm
//!   settling (`evaluate_pre_click_target`, `CalmTargetSettler`).

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use crate::WinError;

use crate::capture;

// ---------------------------------------------------------------------------
// OpenSky Pointing & Pre-Click Stability Constants
// ---------------------------------------------------------------------------

/// Default per-frame OCR label read timeout (`700 ms`, `READ_TIMEOUT` in `pointing.js`).
pub const LABEL_READ_TIMEOUT_MS: u64 = 700;

/// Default worker idle eviction timeout (`120,000 ms`, `IDLE_TIMEOUT` in `pointing.js`).
pub const LABEL_IDLE_TIMEOUT_MS: u64 = 120_000;

/// Hard pixel ceiling (`4,000,000` px) rejected by `decodeFrame` and `LabelPool::read`.
pub const MAX_LABEL_FRAME_PIXELS: usize = 4_000_000;

/// Bitflag on an OCR word box marking the end of a recognized text line (`word.flags & 2`).
pub const OCR_END_OF_LINE_FLAG: u32 = 2;

/// Maximum confidence (`< 0.65`) below which a leading icon-stem OCR artifact (`ii`/`ll`/`1`)
/// is stripped from a multi-word line.
pub const OCR_LEADING_ARTIFACT_MAX_CONFIDENCE: f32 = 0.65;

/// Minimum per-word OCR confidence (`>= 0.78`) required for every token in a matched label.
pub const OCR_MIN_WORD_CONFIDENCE: f32 = 0.78;

/// Summed-area local contrast half-window radius (`16 px` in `label-worker.js`).
pub const LOCAL_CONTRAST_RADIUS_PX: usize = 16;

/// Minimum luminance (`> 194`) for white UI label ink on a colored surface.
pub const WHITE_INK_MIN_GRAY: u8 = 194;

/// Minimum luminance elevation above local mean (`gray > mean + 33.0`).
pub const WHITE_INK_CONTRAST_DELTA: f64 = 33.0;

/// Maximum surrounding local mean luminance (`mean < 165.0`) for colored UI surfaces.
pub const WHITE_INK_MAX_LOCAL_MEAN: f64 = 165.0;

/// Default click comparison & slow-approach landing patch width (`240 px`).
pub const CLICK_PATCH_WIDTH: u32 = 240;

/// Default click comparison & slow-approach landing patch height (`108 px`).
pub const CLICK_PATCH_HEIGHT: u32 = 108;

/// Expanded hover-glow exclusion patch width (`360 px`, `beside.width`).
pub const BESIDE_PATCH_WIDTH: u32 = 360;

/// Expanded hover-glow exclusion patch height (`108 px`, `beside.height`).
pub const BESIDE_PATCH_HEIGHT: u32 = 108;

/// Pointer-centered fallback spot width (`32 px`, `small.width`) when no control box is known.
pub const SMALL_SPOT_WIDTH: u32 = 32;

/// Pointer-centered fallback spot height (`16 px`, `small.height`) when no control box is known.
pub const SMALL_SPOT_HEIGHT: u32 = 16;

/// Extra border (`4 px`, `edge`) added around a keyboard focus area so focus rings are included.
pub const KEY_AREA_EDGE_PX: i32 = 4;

/// Baseline changed-pixel budget (`78 px`, `few`) covering carets and minor JPEG jitter.
pub const FEW_CHANGED_PIXELS: usize = 78;

/// Hard ceiling (`320 px`) on tolerated changed pixels inside any `patchMatches` comparison.
pub const MAX_CHANGED_PIXELS: usize = 320;

/// Maximum tolerated fraction (`0.3%`, `0.003`) of differing pixels in a comparison region.
pub const MAX_CHANGED_PIXEL_RATIO: f64 = 0.003;

/// Per-pixel L1 RGB delta threshold (`|dB| + |dG| + |dR| > 84`) for a meaningful visual change.
pub const PIXEL_DIFF_L1_THRESHOLD: u16 = 84;

/// Per-pixel L1 RGB noise floor (`gap <= 8`) ignored when mapping animated `8×8` blocks.
pub const LIVELY_NOISE_L1_THRESHOLD: u16 = 8;

/// Spatial tile size (`8×8 px`) used by `MovementAnalyzer` to mask animated background blocks.
pub const MOVEMENT_BLOCK_PX: u32 = 8;

/// Fractional inset (`15%` of `min(width, height)`) trimmed from control boxes to drop rounded
/// corners and background bleed.
pub const CONTROL_INTERIOR_TRIM_RATIO: f64 = 0.15;

/// Maximum fraction (`5%`) of pixels inside a button's interior spot allowed to vary across frames.
pub const SPOT_MAX_CHANGED_RATIO: f64 = 0.05;

/// Number of lively 3-frame rounds (`3`) required before classifying a surface as continuously animated.
pub const MIN_LIVELY_ROUNDS: u32 = 3;

/// Maximum normalized distance (`< 5` thousandths) within which a settled hover frame is reused.
pub const HOVER_REUSE_RADIUS_NORM: f64 = 5.0;

/// Width (`40 px`) of the pointer-centered check spot after bringing a background window forward.
pub const CAME_FORWARD_SPOT_WIDTH_PX: u32 = 40;

/// Height (`24 px`) of the pointer-centered check spot after bringing a background window forward.
pub const CAME_FORWARD_SPOT_HEIGHT_PX: u32 = 24;

/// Poll delay (`100 ms`) between pre-click stability re-checks.
pub const RECHECK_POLL_DELAY_MS: u64 = 100;

/// Maximum bounded duration (`1,200 ms`) to wait for a redrawn target to settle calm.
pub const CALM_SETTLE_TIMEOUT_MS: u64 = 1_200;

/// Maximum frame comparisons (`11`, `i <= 10`) allowed while waiting for a redrawn screen to calm.
pub const CALM_MAX_POLLS: usize = 11;

// ---------------------------------------------------------------------------
// JavaScript-Compatible Rounding & String Normalization Helpers
// ---------------------------------------------------------------------------

/// Matches JavaScript `Math.round(v)` (`floor(v + 0.5)`), rounding `+0.5` toward `+∞`.
#[inline]
fn js_round_i32(v: f64) -> i32 {
    (v + 0.5).floor() as i32
}

/// Matches JavaScript `Math.round(v)` clamped to non-negative `u32`.
#[inline]
fn js_round_nonneg_i64(v: f64) -> i64 {
    (v + 0.5).floor() as i64
}

/// Lowercases `text`, collapses all runs of non-`[a-z0-9]` characters into single spaces, and
/// trims leading/trailing whitespace (`pointing.js` `clean`).
pub fn clean_label_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    if text.is_ascii() {
        for b in text.bytes() {
            let b = b.to_ascii_lowercase();
            if b.is_ascii_alphanumeric() {
                if pending_space && !out.is_empty() {
                    out.push(' ');
                }
                out.push(b as char);
                pending_space = false;
            } else if !out.is_empty() {
                pending_space = true;
            }
        }
        return out;
    }
    for ch in text.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            pending_space = false;
        } else if !out.is_empty() {
            pending_space = true;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pointing & OCR Unambiguous Target Matching (`pointing.js` + `label-worker.js`)
// ---------------------------------------------------------------------------

/// Pixel-space bounding box of a single OCR word token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrWordRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Recognized OCR word box emitted by a label reader backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrWord {
    pub text: String,
    pub confidence: f32,
    /// Bitmask flags; bit `2` ([`OCR_END_OF_LINE_FLAG`]) marks end-of-line.
    pub flags: u32,
    pub rect: OcrWordRect,
}

/// Normalized `[0..=1000]` screen point returned by unambiguous label matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormPoint {
    pub x: i32,
    pub y: i32,
}

impl NormPoint {
    /// Projects normalized `[0..=1000]` coordinates onto pixel coordinates inside `(width, height)`.
    pub fn to_pixel_point(self, width: u32, height: u32) -> Option<(i32, i32)> {
        if width == 0 || height == 0 {
            return None;
        }
        let px = js_round_nonneg_i64((f64::from(self.x) * f64::from(width)) / 1000.0)
            .clamp(0, i64::from(width - 1)) as i32;
        let py = js_round_nonneg_i64((f64::from(self.y) * f64::from(height)) / 1000.0)
            .clamp(0, i64::from(height - 1)) as i32;
        Some((px, py))
    }
}

/// Validated `BGRA8888` frame accepted by [`LabelPool`] and pixel stability analyzers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgraFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl BgraFrame {
    /// Validates non-zero dimensions, `width * height <= MAX_LABEL_FRAME_PIXELS`, and exact
    /// `BGRA8888` byte length (`width * height * 4`).
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        let pixels = validate_label_frame_dimensions(width, height)?;
        if data.len() != pixels.checked_mul(4)? {
            return None;
        }
        Some(Self {
            width,
            height,
            data,
        })
    }
}

/// OCR word list paired with the dimensions of the frame it was extracted from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrFrameWords {
    pub words: Vec<OcrWord>,
    pub width: u32,
    pub height: u32,
}

/// Checks that `(width, height)` are non-zero and contain at most [`MAX_LABEL_FRAME_PIXELS`].
#[inline]
pub fn validate_label_frame_dimensions(width: u32, height: u32) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    let pixels = (width as usize).checked_mul(height as usize)?;
    (pixels <= MAX_LABEL_FRAME_PIXELS).then_some(pixels)
}

/// Matches an unambiguous, complete UI label against OCR `words` (`matchLabel` in `pointing.js`).
///
/// Safety invariants:
/// - Rejects non-ASCII targets and queries shorter than 2 characters after stripping optional
///   leading `"the "` and trailing `" button"` / `" tab"` / `" link"`.
/// - Strips a low-confidence (`< 0.65`) leading icon-border OCR artifact (`ii`, `ll`, `il`, `li`, `1`)
///   from multi-word lines.
/// - Requires every word in the matched line to have `confidence >= 0.78`.
/// - Returns `Some(NormPoint)` **only** when exactly one line on the entire frame matches
///   (`matches.len() == 1`); zero or ambiguous multiple matches return `None`.
pub fn match_label(words: &[OcrWord], target: &str, width: u32, height: u32) -> Option<NormPoint> {
    if width == 0 || height == 0 || !target.is_ascii() {
        return None;
    }
    let cleaned_target = clean_label_tokens(target);
    let full = cleaned_target
        .strip_prefix("the ")
        .unwrap_or(&cleaned_target);
    let stripped = full
        .strip_suffix(" button")
        .or_else(|| full.strip_suffix(" tab"))
        .or_else(|| full.strip_suffix(" link"))
        .unwrap_or(full);

    if stripped.len() < 2 {
        return None;
    }

    let mut matched: Option<NormPoint> = None;
    let mut line: Vec<(&OcrWord, String)> = Vec::new();
    let mut joined = String::new();

    for word in words {
        let text = clean_label_tokens(&word.text);
        if !text.is_empty() {
            line.push((word, text));
        }
        if (word.flags & OCR_END_OF_LINE_FLAG) == 0 {
            continue;
        }
        let active_line = if line.len() > 1
            && line[0].0.confidence < OCR_LEADING_ARTIFACT_MAX_CONFIDENCE
            && matches!(line[0].1.as_str(), "ii" | "ll" | "il" | "li" | "1")
        {
            &line[1..]
        } else {
            &line[..]
        };

        if !active_line.is_empty()
            && active_line
                .iter()
                .all(|(w, _)| w.confidence >= OCR_MIN_WORD_CONFIDENCE)
        {
            joined.clear();
            for (idx, (_, tok)) in active_line.iter().enumerate() {
                if idx > 0 {
                    joined.push(' ');
                }
                joined.push_str(tok);
            }
            if joined == full || joined == stripped {
                let first_left = i64::from(active_line[0].0.rect.left);
                let last_right = i64::from(active_line[active_line.len() - 1].0.rect.right);
                let mut min_top = i64::MAX;
                let mut max_bottom = i64::MIN;
                for (w, _) in active_line {
                    let t = i64::from(w.rect.top);
                    let b = i64::from(w.rect.bottom);
                    if t < min_top {
                        min_top = t;
                    }
                    if b > max_bottom {
                        max_bottom = b;
                    }
                }

                let x = js_round_i32((500.0 * (first_left + last_right) as f64) / f64::from(width));
                let y = js_round_i32((500.0 * (min_top + max_bottom) as f64) / f64::from(height));
                if (0..=1000).contains(&x) && (0..=1000).contains(&y) {
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some(NormPoint { x, y });
                }
            }
        }
        line.clear();
    }

    matched
}

/// Applies OpenSky's constant-time summed-area-table local contrast binarizer (`mask` in
/// `label-worker.js`) in place on a `BGRA8888` buffer, isolating white UI text (`0`) against
/// colored button/pill backgrounds (`255`).
pub fn mask_bgra_local_contrast(bgra: &mut [u8], width: u32, height: u32) -> bool {
    let Some(pixel_count) = validate_label_frame_dimensions(width, height) else {
        return false;
    };
    let Some(required_bytes) = pixel_count.checked_mul(4) else {
        return false;
    };
    if bgra.len() < required_bytes {
        return false;
    }

    let w = width as usize;
    let h = height as usize;
    let stride = w + 1;
    // Max possible sum: MAX_LABEL_FRAME_PIXELS (4_000_000) * 255 = 1_020_000_000 < u32::MAX.
    let mut sum = vec![0u32; stride * (h + 1)];
    let mut gray = vec![0u8; pixel_count];

    for y in 0..h {
        let mut row_acc = 0u32;
        let bgra_row = &bgra[y * w * 4..(y + 1) * w * 4];
        let gray_row = &mut gray[y * w..(y + 1) * w];
        let (prev_part, curr_part) = sum.split_at_mut((y + 1) * stride);
        let prev_sum_row = &prev_part[y * stride..];
        let curr_sum_row = &mut curr_part[..stride];
        for x in 0..w {
            let k = x * 4;
            let lum = ((u32::from(bgra_row[k])
                + u32::from(bgra_row[k + 1]) * 6
                + u32::from(bgra_row[k + 2]) * 3)
                / 10) as u8;
            gray_row[x] = lum;
            row_acc += u32::from(lum);
            curr_sum_row[x + 1] = prev_sum_row[x + 1] + row_acc;
        }
    }

    for y in 0..h {
        let top = y.saturating_sub(LOCAL_CONTRAST_RADIUS_PX);
        let bottom = (y + LOCAL_CONTRAST_RADIUS_PX).min(h);
        let row_height = bottom - top;
        let row_a = &sum[top * stride..(top + 1) * stride];
        let row_b = &sum[bottom * stride..(bottom + 1) * stride];
        let gray_row = &gray[y * w..(y + 1) * w];
        let bgra_row = &mut bgra[y * w * 4..(y + 1) * w * 4];
        for (x, &g) in gray_row.iter().enumerate() {
            let is_ink = g > WHITE_INK_MIN_GRAY && {
                let left = x.saturating_sub(LOCAL_CONTRAST_RADIUS_PX);
                let right = (x + LOCAL_CONTRAST_RADIUS_PX).min(w);
                let area = ((right - left) * row_height) as f64;
                let window_sum = (row_b[right] - row_b[left]) - (row_a[right] - row_a[left]);
                let mean = f64::from(window_sum) / area;
                f64::from(g) > mean + WHITE_INK_CONTRAST_DELTA && mean < WHITE_INK_MAX_LOCAL_MEAN
            };
            let fill = if is_ink { 0u8 } else { 255u8 };
            let k = x * 4;
            bgra_row[k] = fill;
            bgra_row[k + 1] = fill;
            bgra_row[k + 2] = fill;
        }
    }

    true
}

/// Parsed spoken/typed `"point to ..."` / `"highlight ..."` request (`pointTarget` in `map.js`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointTargetQuery {
    pub label: String,
    pub button_stem: Option<String>,
}

/// Extracts a standalone pointing target from user text, rejecting compound follow-up commands
/// like `"point to Save and click it"` while allowing labels like `"Save and close"`.
pub fn parse_point_target(
    text: &str,
    language: &str,
    max_label_chars: usize,
) -> Option<PointTargetQuery> {
    let trimmed = text.trim();
    if trimmed.is_empty() || max_label_chars == 0 {
        return None;
    }

    let prefix_len = if trimmed
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("point to ") || p.eq_ignore_ascii_case("point at "))
    {
        Some(9)
    } else if trimmed
        .get(..10)
        .is_some_and(|p| p.eq_ignore_ascii_case("highlight "))
    {
        Some(10)
    } else {
        None
    };

    if let Some(plen) = prefix_len {
        let mut rest = trimmed[plen..].trim();
        if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case("the ") {
            rest = rest[4..].trim_start();
        }
        rest = rest.trim_end_matches(['.', '?']).trim_end();
        if rest.len() >= 8 && rest[rest.len() - 8..].eq_ignore_ascii_case(", please") {
            rest = rest[..rest.len() - 8].trim_end();
        } else if rest.len() >= 7 && rest[rest.len() - 7..].eq_ignore_ascii_case(" please") {
            rest = rest[..rest.len() - 7].trim_end();
        }
        let char_count = rest.chars().count();
        if (1..=160).contains(&char_count)
            && char_count <= max_label_chars
            && !contains_compound_followup_clause(rest)
        {
            return Some(PointTargetQuery {
                label: rest.to_string(),
                button_stem: None,
            });
        }
        return None;
    }

    if !matches!(language, "auto" | "zh" | "zh-Hans" | "zh-Hant") {
        return None;
    }
    let mut zh = trimmed;
    if let Some(stripped) = zh.strip_prefix('请').or_else(|| zh.strip_prefix('請')) {
        zh = stripped;
    }
    let zh = zh.strip_prefix("指出")?;
    let zh = zh.trim_end_matches(['。', '！', '？', '.', '!', '?']);
    let (raw_stem, suffix) = if let Some(s) = zh.strip_suffix("按钮") {
        (s, "按钮")
    } else {
        let s = zh.strip_suffix("按鈕")?;
        (s, "按鈕")
    };
    let stem = raw_stem.trim();
    let stem_chars = stem.chars().count();
    let suffix_chars = suffix.chars().count();
    if stem.is_empty()
        || stem_chars > 158
        || stem_chars + suffix_chars > max_label_chars
        || raw_stem.contains("按钮")
        || raw_stem.contains("按鈕")
        || raw_stem.contains("指出")
        || raw_stem.contains("然后")
        || raw_stem.contains("然後")
        || raw_stem.chars().any(|c| {
            c.is_control()
                || matches!(
                    c,
                    '，' | '。' | '！' | '？' | '、' | '；' | ',' | '.' | '!' | '?' | ';'
                )
        })
    {
        return None;
    }
    Some(PointTargetQuery {
        label: format!("{stem}{suffix}"),
        button_stem: Some(stem.to_string()),
    })
}

fn contains_compound_followup_clause(label: &str) -> bool {
    const VERBS: &[&str] = &[
        "click", "press", "tap", "select", "choose", "open", "close", "type", "scroll", "drag",
        "tell", "explain", "say", "describe", "read",
    ];
    const OBJECTS: &[&str] = &[
        "it", "its", "that", "this", "them", "the", "me", "what", "why", "how",
    ];

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Start,
        AfterSep,
        AfterVerb,
    }

    let mut state = State::Start;
    let mut step = |tok: &str| -> bool {
        if tok == "," || tok.eq_ignore_ascii_case("and") || tok.eq_ignore_ascii_case("then") {
            state = State::AfterSep;
        } else if state == State::AfterSep && VERBS.iter().any(|v| tok.eq_ignore_ascii_case(v)) {
            state = State::AfterVerb;
        } else if state == State::AfterVerb && OBJECTS.iter().any(|o| tok.eq_ignore_ascii_case(o)) {
            return true;
        } else {
            state = State::Start;
        }
        false
    };

    for word in label.split_whitespace() {
        let mut rest = word;
        while let Some(pos) = rest.find(',') {
            if pos > 0 && step(&rest[..pos]) {
                return true;
            }
            if step(",") {
                return true;
            }
            rest = &rest[pos + 1..];
        }
        if !rest.is_empty() && step(rest) {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Serialized Single-Active-Job Label Worker Pool (`LabelPool` in `pointing.js`)
// ---------------------------------------------------------------------------

/// One OCR job dispatched to a live [`LabelWorkerInstance`].
#[derive(Debug, Clone)]
pub struct LabelWorkerJob {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Callback sink bound to a specific worker token so stale or terminated workers can never
/// resolve later requests.
#[derive(Clone)]
pub struct LabelWorkerSink {
    worker_token: u64,
    inner: Weak<Mutex<PoolState>>,
}

impl LabelWorkerSink {
    /// Delivers recognized words for `request_id` from this worker.
    pub fn complete(&self, request_id: u64, words: Vec<OcrWord>) {
        let Some(arc) = self.inner.upgrade() else {
            return;
        };
        let to_notify = {
            let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
            if state.worker.as_ref().map(|w| w.token) != Some(self.worker_token) {
                return;
            }
            if state.active != Some(request_id) {
                return;
            }
            let Some((width, height)) = state
                .pending
                .get(&request_id)
                .map(|req| (req.width, req.height))
            else {
                return;
            };
            let item = remove_pending_locked(
                &mut state,
                request_id,
                Some(OcrFrameWords {
                    words,
                    width,
                    height,
                }),
            );
            arm_idle_timer_if_needed_locked(&arc, &mut state);
            item
        };
        if let Some((tx, value)) = to_notify {
            let _ = tx.send(value);
        }
        drive_pool(&arc);
    }

    /// Reports a worker error or unexpected exit, failing all currently pending requests.
    pub fn fail(&self) {
        let Some(arc) = self.inner.upgrade() else {
            return;
        };
        let (worker_to_terminate, to_notify) = {
            let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
            if state.worker.as_ref().map(|w| w.token) != Some(self.worker_token) {
                return;
            }
            let worker = take_worker_locked(&mut state);
            state.queue.clear();
            let to_notify = drain_all_pending_locked(&mut state);
            (worker, to_notify)
        };
        if let Some(instance) = worker_to_terminate {
            instance.terminate();
        }
        notify_all(to_notify);
    }
}

/// Handle to a single stateful OCR worker instance managed by [`LabelPool`].
pub trait LabelWorkerInstance: Send {
    /// Submits a single frame read job to this worker. At most one job is active at a time.
    fn post_job(&self, job: LabelWorkerJob) -> Result<(), String>;
    /// Terminates the worker immediately when an active job times out, aborts, or idles out.
    fn terminate(&self);
}

/// Factory creating fresh [`LabelWorkerInstance`] instances on demand.
pub trait LabelWorkerFactory: Send + Sync {
    fn create_worker(&self, sink: LabelWorkerSink) -> Result<Box<dyn LabelWorkerInstance>, String>;
}

/// Lightweight cooperative cancellation token mirroring `AbortSignal` in `pointing.js`.
#[derive(Clone, Default)]
pub struct LabelAbortSignal {
    inner: Arc<Mutex<AbortState>>,
}

#[derive(Default)]
struct AbortState {
    aborted: bool,
    listeners: Vec<Box<dyn FnOnce() + Send>>,
}

impl LabelAbortSignal {
    /// Creates an active (non-aborted) cancellation signal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if [`Self::abort`] has already been triggered.
    pub fn is_aborted(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).aborted
    }

    /// Fires this abort signal once, invoking any registered request cancellation hooks immediately.
    pub fn abort(&self) {
        let callbacks = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.aborted {
                return;
            }
            guard.aborted = true;
            std::mem::take(&mut guard.listeners)
        };
        for cb in callbacks {
            cb();
        }
    }

    fn on_abort(&self, callback: impl FnOnce() + Send + 'static) {
        let mut pending_cb = Some(callback);
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.aborted
                && let Some(cb) = pending_cb.take()
            {
                guard.listeners.push(Box::new(cb));
            }
        }
        if let Some(cb) = pending_cb {
            cb();
        }
    }
}

/// Configuration for [`LabelPool`].
#[derive(Debug, Clone, Copy)]
pub struct LabelPoolConfig {
    pub read_timeout: Duration,
    pub idle_timeout: Duration,
    /// When `true` (default), spawns OS timer threads enforcing `read_timeout` and `idle_timeout`.
    /// Set to `false` in deterministic tests driven by [`LabelPool::advance_clock`].
    pub spawn_timer_threads: bool,
}

impl Default for LabelPoolConfig {
    fn default() -> Self {
        Self {
            read_timeout: Duration::from_millis(LABEL_READ_TIMEOUT_MS),
            idle_timeout: Duration::from_millis(LABEL_IDLE_TIMEOUT_MS),
            spawn_timer_threads: true,
        }
    }
}

enum WorkerInstanceState {
    /// `factory.create_worker` is currently running outside the pool mutex.
    Spawning,
    /// Worker is live and currently stored in `PoolState`.
    Ready(Box<dyn LabelWorkerInstance>),
    /// Worker is live and temporarily checked out while `post_job` runs outside the pool mutex.
    Posting,
}

struct LiveWorker {
    token: u64,
    state: WorkerInstanceState,
}

struct PendingRequest {
    width: u32,
    height: u32,
    data: Option<Vec<u8>>,
    deadline_ms: u64,
    tx: oneshot::Sender<Option<OcrFrameWords>>,
    cancelled_flag: Arc<AtomicBool>,
}

struct PoolState {
    config: LabelPoolConfig,
    factory: Arc<dyn LabelWorkerFactory>,
    worker: Option<LiveWorker>,
    active: Option<u64>,
    dispatching: bool,
    queue: VecDeque<u64>,
    pending: HashMap<u64, PendingRequest>,
    next_request_id: u64,
    next_worker_token: u64,
    clock_ms: u64,
    idle_deadline_ms: Option<(u64, u64)>,
    idle_generation: u64,
}

/// Awaitable future resolving to `Option<OcrFrameWords>` for one [`LabelPool::read_words`] request.
pub struct ReadWordsFuture {
    rx: oneshot::Receiver<Option<OcrFrameWords>>,
}

impl ReadWordsFuture {
    fn immediate_none() -> Self {
        let (tx, rx) = oneshot::channel();
        let _ = tx.send(None);
        Self { rx }
    }

    /// Blocks the current thread until the OCR read resolves, times out, or is aborted.
    pub fn wait_blocking(self) -> Option<OcrFrameWords> {
        self.rx.blocking_recv().unwrap_or(None)
    }
}

impl Future for ReadWordsFuture {
    type Output = Option<OcrFrameWords>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match Pin::new(&mut self.rx).poll(cx) {
            Poll::Ready(Ok(val)) => Poll::Ready(val),
            Poll::Ready(Err(_)) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Awaitable future resolving to `Option<NormPoint>` for one [`LabelPool::read_label`] request.
pub struct ReadLabelFuture {
    inner: ReadWordsFuture,
    target: String,
}

impl ReadLabelFuture {
    /// Blocks the current thread until the label lookup resolves, times out, or is aborted.
    pub fn wait_blocking(self) -> Option<NormPoint> {
        let res = self.inner.wait_blocking()?;
        match_label(&res.words, &self.target, res.width, res.height)
    }
}

impl Future for ReadLabelFuture {
    type Output = Option<NormPoint>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match Pin::new(&mut self.inner).poll(cx) {
            Poll::Ready(Some(res)) => {
                Poll::Ready(match_label(&res.words, &self.target, res.width, res.height))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Serialized OCR worker pool porting OpenSky's `LabelPool` (`pointing.js`):
/// - Keeps at most one worker alive across requests and sends at most one active job at a time.
/// - Drops cancelled/timed-out queued reads before they ever touch the worker.
/// - Terminates and replaces the busy worker whenever the active read is cancelled or times out,
///   preventing head-of-line blocking behind a wedged OCR job.
/// - Automatically evicts the idle worker after `idle_timeout` (`120 s`).
#[derive(Clone)]
pub struct LabelPool {
    inner: Arc<Mutex<PoolState>>,
}

impl LabelPool {
    /// Creates a new [`LabelPool`] backed by `factory`.
    pub fn new(config: LabelPoolConfig, factory: Arc<dyn LabelWorkerFactory>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolState {
                config,
                factory,
                worker: None,
                active: None,
                dispatching: false,
                queue: VecDeque::new(),
                pending: HashMap::new(),
                next_request_id: 0,
                next_worker_token: 0,
                clock_ms: 0,
                idle_deadline_ms: None,
                idle_generation: 0,
            })),
        }
    }

    /// Returns whether a live worker instance is currently resident in the pool.
    pub fn has_live_worker(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .worker
            .as_ref()
            .is_some_and(|w| !matches!(w.state, WorkerInstanceState::Spawning))
    }

    /// Advances the pool's deterministic clock by `elapsed`, expiring any timed-out reads or idle workers.
    pub fn advance_clock(&self, elapsed: Duration) {
        let (worker_to_terminate, to_notify) = {
            let mut state = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let delta_ms = elapsed.as_millis().min(u128::from(u64::MAX / 2)) as u64;
            state.clock_ms = state.clock_ms.saturating_add(delta_ms);
            let now = state.clock_ms;

            let mut expired: Vec<u64> = state
                .pending
                .iter()
                .filter_map(|(&id, req)| (now >= req.deadline_ms).then_some(id))
                .collect();
            expired.sort_unstable();

            let mut worker_to_terminate = None;
            let mut to_notify = Vec::new();
            for id in expired {
                if state.active == Some(id) {
                    if let Some(inst) = take_worker_locked(&mut state) {
                        worker_to_terminate = Some(inst);
                    }
                } else {
                    state.queue.retain(|&queued_id| queued_id != id);
                }
                if let Some(item) = remove_pending_locked(&mut state, id, None) {
                    to_notify.push(item);
                }
            }

            if state.pending.is_empty()
                && let Some((worker_token, idle_at)) = state.idle_deadline_ms
                && now >= idle_at
                && state.worker.as_ref().map(|w| w.token) == Some(worker_token)
                && let Some(inst) = take_worker_locked(&mut state)
            {
                worker_to_terminate = Some(inst);
            }

            (worker_to_terminate, to_notify)
        };

        if let Some(instance) = worker_to_terminate {
            instance.terminate();
        }
        notify_all(to_notify);
        drive_pool(&self.inner);
    }

    /// Resolves OCR words for `frame`, or `None` on invalid dimensions, timeout, or abort.
    pub fn read_words(
        &self,
        frame: BgraFrame,
        signal: Option<&LabelAbortSignal>,
    ) -> ReadWordsFuture {
        if let Some(sig) = signal
            && sig.is_aborted()
        {
            return ReadWordsFuture::immediate_none();
        }
        let Some(pixels) = validate_label_frame_dimensions(frame.width, frame.height) else {
            return ReadWordsFuture::immediate_none();
        };
        let Some(expected_len) = pixels.checked_mul(4) else {
            return ReadWordsFuture::immediate_none();
        };
        if frame.data.len() != expected_len {
            return ReadWordsFuture::immediate_none();
        }

        let (tx, rx) = oneshot::channel();
        let cancelled_flag = Arc::new(AtomicBool::new(false));
        let id = {
            let mut state = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            state.next_request_id += 1;
            let id = state.next_request_id;
            let timeout_dur = state.config.read_timeout;
            let timeout_ms = timeout_dur.as_millis().min(u128::from(u64::MAX / 2)) as u64;
            let deadline_ms = state.clock_ms.saturating_add(timeout_ms);
            let spawn_timers = state.config.spawn_timer_threads;

            state.idle_deadline_ms = None;
            state.idle_generation = state.idle_generation.wrapping_add(1);
            state.pending.insert(
                id,
                PendingRequest {
                    width: frame.width,
                    height: frame.height,
                    data: Some(frame.data),
                    deadline_ms,
                    tx,
                    cancelled_flag: Arc::clone(&cancelled_flag),
                },
            );
            state.queue.push_back(id);

            if spawn_timers {
                let weak = Arc::downgrade(&self.inner);
                let flag = Arc::clone(&cancelled_flag);
                std::thread::spawn(move || {
                    std::thread::sleep(timeout_dur);
                    if !flag.load(Ordering::Acquire)
                        && let Some(arc) = weak.upgrade()
                    {
                        cancel_request(&arc, id);
                    }
                });
            }

            id
        };

        if let Some(sig) = signal {
            let weak = Arc::downgrade(&self.inner);
            sig.on_abort(move || {
                if let Some(arc) = weak.upgrade() {
                    cancel_request(&arc, id);
                }
            });
            if sig.is_aborted() {
                cancel_request(&self.inner, id);
            }
        }

        drive_pool(&self.inner);

        ReadWordsFuture { rx }
    }

    /// Finds a single unambiguous label `target` on `frame` (`readLabel` in `pointing.js`).
    pub fn read_label(
        &self,
        frame: BgraFrame,
        target: &str,
        signal: Option<&LabelAbortSignal>,
    ) -> ReadLabelFuture {
        ReadLabelFuture {
            inner: self.read_words(frame, signal),
            target: target.to_string(),
        }
    }

    /// Terminates any resident worker and resolves all pending/queued reads with `None`.
    pub fn close(&self) {
        let (worker_to_terminate, to_notify) = {
            let mut state = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            state.queue.clear();
            let worker = take_worker_locked(&mut state);
            let to_notify = drain_all_pending_locked(&mut state);
            (worker, to_notify)
        };
        if let Some(instance) = worker_to_terminate {
            instance.terminate();
        }
        notify_all(to_notify);
    }
}

type PendingResolution = (
    oneshot::Sender<Option<OcrFrameWords>>,
    Option<OcrFrameWords>,
);

enum DispatchAction {
    SpawnWorker {
        request_id: u64,
        worker_token: u64,
        factory: Arc<dyn LabelWorkerFactory>,
        sink: LabelWorkerSink,
    },
    PostJob {
        worker_token: u64,
        instance: Box<dyn LabelWorkerInstance>,
        job: LabelWorkerJob,
    },
    Done,
}

struct DispatchGuard<'a> {
    arc: &'a Arc<Mutex<PoolState>>,
    checked_out_token: Option<u64>,
    active: bool,
}

impl<'a> DispatchGuard<'a> {
    fn new(arc: &'a Arc<Mutex<PoolState>>) -> Self {
        Self {
            arc,
            checked_out_token: None,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
        self.checked_out_token = None;
    }
}

impl Drop for DispatchGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut state = self.arc.lock().unwrap_or_else(|e| e.into_inner());
        state.dispatching = false;
        if let Some(token) = self.checked_out_token
            && state.worker.as_ref().map(|w| w.token) == Some(token)
        {
            let _ = take_worker_locked(&mut state);
        }
    }
}

fn cancel_request(arc: &Arc<Mutex<PoolState>>, id: u64) {
    let (worker_to_terminate, to_notify) = {
        let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
        if !state.pending.contains_key(&id) {
            return;
        }
        let worker_to_terminate = if state.active == Some(id) {
            take_worker_locked(&mut state)
        } else {
            state.queue.retain(|&queued_id| queued_id != id);
            None
        };
        let to_notify = remove_pending_locked(&mut state, id, None);
        arm_idle_timer_if_needed_locked(arc, &mut state);
        (worker_to_terminate, to_notify)
    };
    if let Some(instance) = worker_to_terminate {
        instance.terminate();
    }
    if let Some((tx, value)) = to_notify {
        let _ = tx.send(value);
    }
    drive_pool(arc);
}

fn take_worker_locked(state: &mut PoolState) -> Option<Box<dyn LabelWorkerInstance>> {
    state.idle_deadline_ms = None;
    state.idle_generation = state.idle_generation.wrapping_add(1);
    state.active = None;
    let worker = state.worker.take()?;
    match worker.state {
        WorkerInstanceState::Ready(instance) => Some(instance),
        WorkerInstanceState::Spawning | WorkerInstanceState::Posting => None,
    }
}

fn remove_pending_locked(
    state: &mut PoolState,
    id: u64,
    value: Option<OcrFrameWords>,
) -> Option<PendingResolution> {
    let req = state.pending.remove(&id)?;
    req.cancelled_flag.store(true, Ordering::Release);
    if state.active == Some(id) {
        state.active = None;
    }
    Some((req.tx, value))
}

fn drain_all_pending_locked(state: &mut PoolState) -> Vec<PendingResolution> {
    let mut ids: Vec<u64> = state.pending.keys().copied().collect();
    ids.sort_unstable();
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        if let Some(item) = remove_pending_locked(state, id, None) {
            out.push(item);
        }
    }
    out
}

fn notify_all(resolutions: Vec<PendingResolution>) {
    for (tx, value) in resolutions {
        let _ = tx.send(value);
    }
}

/// Pumps queued requests onto the single worker without holding the pool mutex across
/// `factory.create_worker`, `worker.post_job`, or `worker.terminate`, preventing re-entrant
/// deadlocks when a worker invokes `LabelWorkerSink::complete` / `fail` synchronously.
fn drive_pool(arc: &Arc<Mutex<PoolState>>) {
    {
        let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
        if state.dispatching {
            return;
        }
        state.dispatching = true;
    }

    let mut guard = DispatchGuard::new(arc);

    loop {
        let (action, to_notify) = {
            let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
            let mut to_notify = Vec::new();
            let action = loop {
                if state.active.is_some() {
                    break DispatchAction::Done;
                }
                let Some(id) = state.queue.pop_front() else {
                    break DispatchAction::Done;
                };
                if !state.pending.contains_key(&id) {
                    continue;
                }
                state.idle_deadline_ms = None;
                state.idle_generation = state.idle_generation.wrapping_add(1);

                if state.worker.is_none() {
                    state.next_worker_token += 1;
                    let token = state.next_worker_token;
                    state.worker = Some(LiveWorker {
                        token,
                        state: WorkerInstanceState::Spawning,
                    });
                    let sink = LabelWorkerSink {
                        worker_token: token,
                        inner: Arc::downgrade(arc),
                    };
                    break DispatchAction::SpawnWorker {
                        request_id: id,
                        worker_token: token,
                        factory: Arc::clone(&state.factory),
                        sink,
                    };
                }

                let Some((width, height, data)) = state
                    .pending
                    .get_mut(&id)
                    .and_then(|r| r.data.take().map(|d| (r.width, r.height, d)))
                else {
                    if let Some(item) = remove_pending_locked(&mut state, id, None) {
                        to_notify.push(item);
                    }
                    continue;
                };

                let worker = state.worker.as_mut().expect("worker ensured above");
                let worker_token = worker.token;
                let instance =
                    match std::mem::replace(&mut worker.state, WorkerInstanceState::Posting) {
                        WorkerInstanceState::Ready(inst) => inst,
                        other => {
                            worker.state = other;
                            if let Some(req) = state.pending.get_mut(&id) {
                                req.data = Some(data);
                            }
                            state.queue.push_front(id);
                            break DispatchAction::Done;
                        }
                    };

                state.active = Some(id);
                break DispatchAction::PostJob {
                    worker_token,
                    instance,
                    job: LabelWorkerJob {
                        id,
                        width,
                        height,
                        data,
                    },
                };
            };

            if matches!(action, DispatchAction::Done) {
                arm_idle_timer_if_needed_locked(arc, &mut state);
                state.dispatching = false;
                guard.disarm();
            }
            (action, to_notify)
        };

        notify_all(to_notify);

        match action {
            DispatchAction::Done => return,
            DispatchAction::SpawnWorker {
                request_id,
                worker_token,
                factory,
                sink,
            } => {
                guard.checked_out_token = Some(worker_token);
                let created = factory.create_worker(sink);
                guard.checked_out_token = None;

                let (to_terminate, failed_notify) = {
                    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
                    match created {
                        Ok(instance) => {
                            if let Some(worker) =
                                state.worker.as_mut().filter(|w| w.token == worker_token)
                            {
                                worker.state = WorkerInstanceState::Ready(instance);
                                if state.pending.contains_key(&request_id) {
                                    state.queue.push_front(request_id);
                                }
                                (None, None)
                            } else {
                                (Some(instance), None)
                            }
                        }
                        Err(_) => {
                            if state.worker.as_ref().map(|w| w.token) == Some(worker_token) {
                                let _ = take_worker_locked(&mut state);
                            }
                            (None, remove_pending_locked(&mut state, request_id, None))
                        }
                    }
                };
                if let Some(instance) = to_terminate {
                    instance.terminate();
                }
                if let Some((tx, value)) = failed_notify {
                    let _ = tx.send(value);
                }
            }
            DispatchAction::PostJob {
                worker_token,
                instance,
                job,
            } => {
                let request_id = job.id;
                guard.checked_out_token = Some(worker_token);
                let post_res = instance.post_job(job);
                guard.checked_out_token = None;

                let (to_terminate, failed_notify) = {
                    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
                    if post_res.is_err() {
                        if state.worker.as_ref().map(|w| w.token) == Some(worker_token) {
                            let _ = take_worker_locked(&mut state);
                        }
                        (
                            Some(instance),
                            remove_pending_locked(&mut state, request_id, None),
                        )
                    } else if let Some(worker) =
                        state.worker.as_mut().filter(|w| w.token == worker_token)
                    {
                        worker.state = WorkerInstanceState::Ready(instance);
                        (None, None)
                    } else {
                        (Some(instance), None)
                    }
                };
                if let Some(inst) = to_terminate {
                    inst.terminate();
                }
                if let Some((tx, value)) = failed_notify {
                    let _ = tx.send(value);
                }
            }
        }
    }
}

fn arm_idle_timer_if_needed_locked(arc: &Arc<Mutex<PoolState>>, state: &mut PoolState) {
    if !state.pending.is_empty() || state.idle_deadline_ms.is_some() {
        return;
    }
    let Some(worker_token) = state
        .worker
        .as_ref()
        .filter(|w| !matches!(w.state, WorkerInstanceState::Spawning))
        .map(|w| w.token)
    else {
        return;
    };
    let idle_dur = state.config.idle_timeout;
    let idle_ms = idle_dur.as_millis().min(u128::from(u64::MAX / 2)) as u64;
    state.idle_generation = state.idle_generation.wrapping_add(1);
    let idle_gen = state.idle_generation;
    state.idle_deadline_ms = Some((worker_token, state.clock_ms.saturating_add(idle_ms)));

    if state.config.spawn_timer_threads {
        let weak = Arc::downgrade(arc);
        std::thread::spawn(move || {
            std::thread::sleep(idle_dur);
            if let Some(pool_arc) = weak.upgrade() {
                let worker_to_terminate = {
                    let mut guard = pool_arc.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.pending.is_empty()
                        && guard.idle_generation == idle_gen
                        && guard.worker.as_ref().map(|w| w.token) == Some(worker_token)
                    {
                        take_worker_locked(&mut guard)
                    } else {
                        None
                    }
                };
                if let Some(instance) = worker_to_terminate {
                    instance.terminate();
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Normalized Geometry, Focus Stability & `keyArea` (`controls/guard.js`)
// ---------------------------------------------------------------------------

/// Normalized rectangle in thousandths (`[0.0..=1000.0]`) of the display or frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl NormRect {
    /// Full `[0..1000] × [0..1000]` screen rectangle (`everything` in `guard.js`).
    pub const EVERYTHING: Self = Self {
        x: 0.0,
        y: 0.0,
        w: 1000.0,
        h: 1000.0,
    };

    /// Projects a physical pixel box onto `[0..1000]` thousandths relative to `screen_bounds`.
    pub fn from_pixel_box(
        box_rect: capture::CaptureRect,
        screen_bounds: capture::CaptureRect,
    ) -> Option<Self> {
        if screen_bounds.width == 0
            || screen_bounds.height == 0
            || box_rect.width == 0
            || box_rect.height == 0
        {
            return None;
        }
        let sw = f64::from(screen_bounds.width);
        let sh = f64::from(screen_bounds.height);
        Some(Self {
            x: (f64::from(box_rect.x - screen_bounds.x) * 1000.0) / sw,
            y: (f64::from(box_rect.y - screen_bounds.y) * 1000.0) / sh,
            w: (f64::from(box_rect.width) * 1000.0) / sw,
            h: (f64::from(box_rect.height) * 1000.0) / sh,
        })
    }

    /// Returns `true` when every edge (`x, y, w, h`) drifted by `< 1.0` thousandth (`still` in `guard.js`).
    #[inline]
    pub fn is_still(&self, other: &Self) -> bool {
        (self.x - other.x).abs() < 1.0
            && (self.y - other.y).abs() < 1.0
            && (self.w - other.w).abs() < 1.0
            && (self.h - other.h).abs() < 1.0
    }

    /// Computes the visible intersection of `self` and `other` clamped to `[0.0, 1000.0]`.
    pub fn overlap(&self, other: &Self) -> Option<Self> {
        let x = self.x.max(other.x).max(0.0);
        let y = self.y.max(other.y).max(0.0);
        let right = (self.x + self.w).min(other.x + other.w).min(1000.0);
        let bottom = (self.y + self.h).min(other.y + other.h).min(1000.0);
        let w = right - x;
        let h = bottom - y;
        (w > 0.0 && h > 0.0).then_some(Self { x, y, w, h })
    }

    /// Returns `true` when the control reports only a tiny caret spot (`w < 10` or `h < 6` thousandths).
    #[inline]
    pub fn is_tiny(&self) -> bool {
        self.w < 10.0 || self.h < 6.0
    }

    /// Returns `true` if normalized point `(px, py)` lies inside `[x, x + w) × [y, y + h)`.
    #[inline]
    pub fn contains_point(&self, px: f64, py: f64) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    /// Returns `true` if the entire rectangle lies inside `[0, 1000] × [0, 1000]`.
    #[inline]
    pub fn is_within_screen(&self) -> bool {
        self.x >= 0.0 && self.y >= 0.0 && self.x + self.w <= 1000.0 && self.y + self.h <= 1000.0
    }
}

/// Focused editable field identity and normalized bounding box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusFieldInfo {
    pub id: String,
    pub rect: NormRect,
}

/// Snapshot of which window and field currently hold keyboard focus, plus user hardware input counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusSnapshot {
    pub window_id: String,
    pub source_id: Option<String>,
    pub frame: Option<NormRect>,
    pub field: Option<FocusFieldInfo>,
    pub user_clicks: Option<u64>,
    pub user_strokes: Option<u64>,
}

impl FocusSnapshot {
    /// Checks whether two focus snapshots belong to the same top-level window (`sameWindow`).
    pub fn same_window(&self, other: &Self) -> bool {
        (!self.window_id.is_empty() && self.window_id == other.window_id)
            || matches!(
                (&self.source_id, &other.source_id),
                (Some(a), Some(b)) if !a.is_empty() && a == b
            )
    }
}

/// Outcome of `resolve_key_area` (`keyArea` in `controls/guard.js`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeyAreaDecision {
    /// Focus metadata is unavailable; the entire screen must remain visually unchanged.
    WholeScreen,
    /// Focus stayed on the same window/control; this region must remain visually unchanged.
    Region { rect: NormRect, is_field: bool },
    /// Focus moved to a different window or field, or the target geometry shifted (`>= 1/1000`).
    FocusDrifted,
}

/// Determines what region of the screen must remain visually stable before sending keyboard input
/// (`keyArea` in `controls/guard.js`).
pub fn resolve_key_area(
    seen: Option<&FocusSnapshot>,
    now: Option<&FocusSnapshot>,
    user_touched: bool,
) -> KeyAreaDecision {
    let (Some(seen), Some(now)) = (seen, now) else {
        return KeyAreaDecision::WholeScreen;
    };
    if !seen.same_window(now) {
        return KeyAreaDecision::FocusDrifted;
    }
    if let (Some(seen_field), Some(now_field)) = (&seen.field, &now.field) {
        if seen_field.id != now_field.id || !seen_field.rect.is_still(&now_field.rect) {
            return KeyAreaDecision::FocusDrifted;
        }
        let frame = seen.frame.unwrap_or(NormRect::EVERYTHING);
        if let Some(area) = seen_field.rect.overlap(&frame)
            && !user_touched
            && !area.is_tiny()
            && area.w * area.h <= (frame.w * frame.h) / 2.0
        {
            return KeyAreaDecision::Region {
                rect: area,
                is_field: true,
            };
        }
    }
    let (Some(seen_frame), Some(now_frame)) = (seen.frame, now.frame) else {
        return KeyAreaDecision::WholeScreen;
    };
    if !seen_frame.is_still(&now_frame) {
        return KeyAreaDecision::FocusDrifted;
    }
    match seen_frame.overlap(&NormRect::EVERYTHING) {
        Some(rect) => KeyAreaDecision::Region {
            rect,
            is_field: false,
        },
        None => KeyAreaDecision::FocusDrifted,
    }
}

// ---------------------------------------------------------------------------
// Comparison Patch Geometry & Pixel Stability (`controls/review.js` + `main.js`)
// ---------------------------------------------------------------------------

/// Step target classification governing which comparison patch [`place_of_target`] selects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TargetStepKind {
    /// Click / double-click / right-click at normalized `[0..1000]` coordinates `(x, y)`.
    ClickNorm { x: f64, y: f64 },
    /// Click / double-click / right-click at physical frame pixel coordinates `(x, y)`.
    ClickPixels { x: i32, y: i32 },
    /// Non-click action (`type`, `press`, `wait`) comparing either `area` or the whole frame.
    NonClick,
}

impl TargetStepKind {
    /// Converts this step's click target into normalized `[0..1000]` coordinates for `(w, h)`.
    pub fn click_norm_coords(self, frame_w: u32, frame_h: u32) -> Option<(f64, f64)> {
        if frame_w == 0 || frame_h == 0 {
            return None;
        }
        match self {
            Self::ClickNorm { x, y } => Some((x, y)),
            Self::ClickPixels { x, y } => Some((
                (f64::from(x) * 1000.0) / f64::from(frame_w),
                (f64::from(y) * 1000.0) / f64::from(frame_h),
            )),
            Self::NonClick => None,
        }
    }
}

/// Clamped pixel sub-rectangle inside a `(frame_w, frame_h)` frame buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl PixelRect {
    /// Converts this frame-local rectangle into a desktop [`capture::CaptureRect`] offset by `origin`.
    pub fn to_capture_rect(self, origin_x: i32, origin_y: i32) -> capture::CaptureRect {
        capture::CaptureRect {
            x: origin_x.saturating_add(self.x as i32),
            y: origin_y.saturating_add(self.y as i32),
            width: self.width,
            height: self.height,
        }
    }
}

/// Centers a `patch_w × patch_h` pixel box around normalized thousandths `(norm_x, norm_y)`,
/// clamping against `(frame_w, frame_h)` edges (`around` in `controls/review.js`).
pub fn around_norm_point(
    frame_w: u32,
    frame_h: u32,
    norm_x: f64,
    norm_y: f64,
    patch_w: u32,
    patch_h: u32,
) -> Option<PixelRect> {
    if frame_w == 0 || frame_h == 0 || patch_w == 0 || patch_h == 0 {
        return None;
    }
    let w = patch_w.min(frame_w);
    let h = patch_h.min(frame_h);
    let mid_x = (norm_x * f64::from(frame_w)) / 1000.0;
    let mid_y = (norm_y * f64::from(frame_h)) / 1000.0;
    let x = js_round_nonneg_i64(mid_x - f64::from(w) / 2.0)
        .max(0)
        .min(i64::from(frame_w - w)) as u32;
    let y = js_round_nonneg_i64(mid_y - f64::from(h) / 2.0)
        .max(0)
        .min(i64::from(frame_h - h)) as u32;
    Some(PixelRect {
        x,
        y,
        width: w,
        height: h,
    })
}

/// Centers a `patch_w × patch_h` pixel box around physical frame pixel `(px_x, px_y)`, clamping
/// against `(frame_w, frame_h)`.
pub fn around_pixel_point(
    frame_w: u32,
    frame_h: u32,
    px_x: i32,
    px_y: i32,
    patch_w: u32,
    patch_h: u32,
) -> Option<PixelRect> {
    if frame_w == 0 || frame_h == 0 || patch_w == 0 || patch_h == 0 {
        return None;
    }
    let w = patch_w.min(frame_w);
    let h = patch_h.min(frame_h);
    let x = js_round_nonneg_i64(f64::from(px_x) - f64::from(w) / 2.0)
        .max(0)
        .min(i64::from(frame_w - w)) as u32;
    let y = js_round_nonneg_i64(f64::from(px_y) - f64::from(h) / 2.0)
        .max(0)
        .min(i64::from(frame_h - h)) as u32;
    Some(PixelRect {
        x,
        y,
        width: w,
        height: h,
    })
}

/// Computes the exact pixel region compared for drift (`placeOf` in `controls/review.js`).
///
/// - When `area` is provided, expands its thousandths box by [`KEY_AREA_EDGE_PX`] (`4 px`) on all
///   sides so focus rings and validation borders are included.
/// - Otherwise, for click steps, returns the `240×108` [`CLICK_PATCH_WIDTH`]×[`CLICK_PATCH_HEIGHT`]
///   region centered on the target point.
/// - For non-click steps without `area`, returns `None` (indicating full-frame comparison).
pub fn place_of_target(
    frame_w: u32,
    frame_h: u32,
    step: TargetStepKind,
    area: Option<NormRect>,
) -> Option<PixelRect> {
    if frame_w == 0 || frame_h == 0 {
        return None;
    }
    if let Some(a) = area {
        let fw = f64::from(frame_w);
        let fh = f64::from(frame_h);
        let left = (((a.x * fw) / 1000.0).floor() as i32 - KEY_AREA_EDGE_PX).max(0);
        let top = (((a.y * fh) / 1000.0).floor() as i32 - KEY_AREA_EDGE_PX).max(0);
        let right =
            ((((a.x + a.w) * fw) / 1000.0).ceil() as i32 + KEY_AREA_EDGE_PX).min(frame_w as i32);
        let bottom =
            ((((a.y + a.h) * fh) / 1000.0).ceil() as i32 + KEY_AREA_EDGE_PX).min(frame_h as i32);
        if right <= left || bottom <= top {
            return None;
        }
        return Some(PixelRect {
            x: left as u32,
            y: top as u32,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        });
    }
    match step {
        TargetStepKind::ClickNorm { x, y } => around_norm_point(
            frame_w,
            frame_h,
            x,
            y,
            CLICK_PATCH_WIDTH,
            CLICK_PATCH_HEIGHT,
        ),
        TargetStepKind::ClickPixels { x, y } => around_pixel_point(
            frame_w,
            frame_h,
            x,
            y,
            CLICK_PATCH_WIDTH,
            CLICK_PATCH_HEIGHT,
        ),
        TargetStepKind::NonClick => None,
    }
}

/// Computes the trimmed interior of a control (`inside` in `controls/review.js`), stripping `15%`
/// of `min(width, height)` off every edge so rounded corners and background motion behind them
/// are excluded.
pub fn inside_control_box(frame_w: u32, frame_h: u32, box_norm: NormRect) -> Option<PixelRect> {
    if frame_w == 0 || frame_h == 0 || box_norm.w <= 0.0 || box_norm.h <= 0.0 {
        return None;
    }
    let width = (box_norm.w * f64::from(frame_w)) / 1000.0;
    let height = (box_norm.h * f64::from(frame_h)) / 1000.0;
    let trim = width.min(height) * CONTROL_INTERIOR_TRIM_RATIO;
    let inner_w = width - 2.0 * trim;
    let inner_h = height - 2.0 * trim;
    if inner_w <= 0.0 || inner_h <= 0.0 {
        return None;
    }
    let x0 = ((box_norm.x * f64::from(frame_w)) / 1000.0 + trim)
        .floor()
        .max(0.0) as u32;
    let y0 = ((box_norm.y * f64::from(frame_h)) / 1000.0 + trim)
        .floor()
        .max(0.0) as u32;
    let x1 =
        (((box_norm.x * f64::from(frame_w)) / 1000.0 + trim + inner_w).ceil() as u32).min(frame_w);
    let y1 =
        (((box_norm.y * f64::from(frame_h)) / 1000.0 + trim + inner_h).ceil() as u32).min(frame_h);
    (x1 > x0 && y1 > y0).then_some(PixelRect {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// Returns `true` when an interpolated cursor approach step enters the `240×108` click comparison
/// patch (`|dx| <= 120 && |dy| <= 54`, `main.js:3018-3019`).
///
/// OpenSky finishes a checked click in a single move across this landing zone so an intermediate
/// hover never lights up the button before the final pre-click pixel comparison runs.
#[inline]
pub fn is_within_click_landing_zone(target_px: (i32, i32), next_px: (i32, i32)) -> bool {
    let half_w = (CLICK_PATCH_WIDTH / 2) as i32;
    let half_h = (CLICK_PATCH_HEIGHT / 2) as i32;
    (target_px.0 - next_px.0).abs() <= half_w && (target_px.1 - next_px.1).abs() <= half_h
}

/// Computes the narrow `40×24 px` normalized spot area around `(step_norm_x, step_norm_y)` used
/// when a partially-occluded window was just brought forward (`cameForward` in `guard.js`).
pub fn came_forward_spot_area(
    frame_w: u32,
    frame_h: u32,
    step_norm_x: f64,
    step_norm_y: f64,
) -> Option<NormRect> {
    if frame_w == 0 || frame_h == 0 {
        return None;
    }
    let w = (f64::from(CAME_FORWARD_SPOT_WIDTH_PX) * 1000.0) / f64::from(frame_w);
    let h = (f64::from(CAME_FORWARD_SPOT_HEIGHT_PX) * 1000.0) / f64::from(frame_h);
    Some(NormRect {
        x: step_norm_x - w / 2.0,
        y: step_norm_y - h / 2.0,
        w,
        h,
    })
}

/// Computes L1 RGB Manhattan distance `|dB| + |dG| + |dR|` between two `BGRA8888` slices at `idx`.
#[inline]
pub fn pixel_l1_distance(a: &[u8], b: &[u8], idx: usize) -> u16 {
    let db = u16::from(a[idx].abs_diff(b[idx]));
    let dg = u16::from(a[idx + 1].abs_diff(b[idx + 1]));
    let dr = u16::from(a[idx + 2].abs_diff(b[idx + 2]));
    db + dg + dr
}

/// Returns `true` when the `BGRA8888` pixel at `idx` changed by `> 84` L1 RGB (`differs` in `review.js`).
#[inline]
pub fn pixel_differs(a: &[u8], b: &[u8], idx: usize) -> bool {
    pixel_l1_distance(a, b, idx) > PIXEL_DIFF_L1_THRESHOLD
}

/// Borrowed `BGRA8888` frame view for [`patch_matches_target`].
#[derive(Debug, Clone, Copy)]
pub struct BgraFrameRef<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
}

impl<'a> BgraFrameRef<'a> {
    pub const fn new(data: &'a [u8], width: u32, height: u32) -> Self {
        Self {
            data,
            width,
            height,
        }
    }
}

/// Compares the target patch or focus region between `old` and `curr` (`patchMatches` in
/// `controls/review.js`).
///
/// - Ignores JPEG compression noise (`L1 <= 84`) and blinking carets (`<= min(320, max(area ? 78 : 0, ceil(pixels * 0.003)))`).
/// - When `except_click_norm` is supplied, ignores pixels inside the `360×108` `beside` hover-glow
///   box centered on that normalized click point.
pub fn patch_matches_target(
    old: BgraFrameRef<'_>,
    curr: BgraFrameRef<'_>,
    step: TargetStepKind,
    area: Option<NormRect>,
    except_click_norm: Option<(f64, f64)>,
) -> bool {
    let BgraFrameRef {
        data: old_bgra,
        width: old_w,
        height: old_h,
    } = old;
    let BgraFrameRef {
        data: curr_bgra,
        width: curr_w,
        height: curr_h,
    } = curr;
    if old_w == 0 || old_h == 0 || old_w != curr_w || old_h != curr_h {
        return false;
    }
    let Some(expected_bytes) = (old_w as usize)
        .checked_mul(old_h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return false;
    };
    if old_bgra.len() < expected_bytes || curr_bgra.len() < expected_bytes {
        return false;
    }

    let region = match place_of_target(old_w, old_h, step, area) {
        Some(r) => r,
        None => PixelRect {
            x: 0,
            y: 0,
            width: old_w,
            height: old_h,
        },
    };
    if region.width == 0 || region.height == 0 {
        return false;
    }

    let region_pixels = (region.width as usize) * (region.height as usize);
    let proportional = ((region_pixels as f64) * MAX_CHANGED_PIXEL_RATIO).ceil() as usize;
    let floor = if area.is_some() {
        FEW_CHANGED_PIXELS
    } else {
        0
    };
    let limit = MAX_CHANGED_PIXELS.min(floor.max(proportional));

    let spared = except_click_norm.and_then(|(ex, ey)| {
        around_norm_point(
            region.width,
            region.height,
            ex,
            ey,
            BESIDE_PATCH_WIDTH,
            BESIDE_PATCH_HEIGHT,
        )
    });

    let stride = (old_w as usize) * 4;
    let row_bytes = (region.width as usize) * 4;
    let mut different = 0usize;

    for row in 0..region.height {
        let base = ((region.y + row) as usize) * stride + (region.x as usize) * 4;
        let old_row = &old_bgra[base..base + row_bytes];
        let curr_row = &curr_bgra[base..base + row_bytes];
        if old_row == curr_row {
            continue;
        }
        let spared_x = spared.and_then(|own| {
            (row >= own.y && row < own.y + own.height).then_some(own.x..own.x + own.width)
        });
        for col in 0..region.width {
            if let Some(ref skip) = spared_x
                && skip.contains(&col)
            {
                continue;
            }
            let idx = (col as usize) * 4;
            if pixel_differs(old_row, curr_row, idx) {
                different += 1;
                if different > limit {
                    return false;
                }
            }
        }
    }

    true
}

/// Checks whether typing `typed_text` left visible characters inside `area` (`leftText` in
/// `controls/review.js`), distinguishing multi-column character ink (`>= 1.5 px/letter`, `>= 2`
/// rows, away from top/bottom focus-ring edges) from a thin blinking cursor.
pub fn left_text_in_area(
    old_bgra: &[u8],
    curr_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    area: NormRect,
    typed_text: &str,
) -> bool {
    if frame_w == 0 || frame_h == 0 {
        return false;
    }
    let Some(expected_bytes) = (frame_w as usize)
        .checked_mul(frame_h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return false;
    };
    if old_bgra.len() < expected_bytes || curr_bgra.len() < expected_bytes {
        return false;
    }
    if old_bgra[..expected_bytes] == curr_bgra[..expected_bytes] {
        return false;
    }

    let thin = !typed_text.chars().any(char::is_alphanumeric);
    if thin
        && !patch_matches_target(
            BgraFrameRef::new(old_bgra, frame_w, frame_h),
            BgraFrameRef::new(curr_bgra, frame_w, frame_h),
            TargetStepKind::NonClick,
            Some(area),
            None,
        )
    {
        return true;
    }

    let Some(place) = place_of_target(frame_w, frame_h, TargetStepKind::NonClick, Some(area))
    else {
        return false;
    };
    let y_rel = (area.y * f64::from(frame_h)) / 1000.0 - f64::from(place.y);
    let h_px = (area.h * f64::from(frame_h)) / 1000.0;
    let trim = if thin {
        -KEY_AREA_EDGE_PX
    } else {
        3.min((h_px * CONTROL_INTERIOR_TRIM_RATIO).floor() as i32)
    };
    let top = (y_rel.floor() as i32 + trim).max(0) as u32;
    let bottom = ((y_rel + h_px).ceil() as i32 - trim)
        .max(0)
        .min(place.height as i32) as u32;
    if bottom <= top {
        return false;
    }

    let letters = typed_text.chars().filter(|c| !c.is_whitespace()).count();
    let wide = (4.0_f64).max(
        (40.0_f64)
            .min(letters as f64 * 1.5)
            .min(f64::from(place.width) / 2.0),
    );

    let stride = (frame_w as usize) * 4;
    let row_bytes = (place.width as usize) * 4;
    let mut col_bits = vec![0u64; (place.width as usize).div_ceil(64)];
    let mut col_count = 0usize;
    let mut row_count = 0usize;

    for r in top..bottom {
        let base = ((place.y + r) as usize) * stride + (place.x as usize) * 4;
        let old_row = &old_bgra[base..base + row_bytes];
        let curr_row = &curr_bgra[base..base + row_bytes];
        if old_row == curr_row {
            continue;
        }
        let mut row_seen = false;
        for c in 0..place.width {
            let idx = (c as usize) * 4;
            if pixel_differs(old_row, curr_row, idx) {
                if !row_seen {
                    row_seen = true;
                    row_count += 1;
                }
                let word = &mut col_bits[(c as usize) >> 6];
                let mask = 1u64 << (c & 63);
                if (*word & mask) == 0 {
                    *word |= mask;
                    col_count += 1;
                }
                if (col_count as f64) >= wide && (thin || row_count > 1) {
                    return true;
                }
            }
        }
    }

    false
}

/// Detects subtle non-caret UI changes (such as a single calculator digit) that fall below
/// `patch_matches_target`'s 78-pixel floor (`smallChange` in `controls/review.js`).
///
/// Rejects tall, narrow blinking carets (`columns > 3 && rows > 1 && columns * 4 >= rows`) and
/// optionally spares the `360×108` hover-glow region around `except_click_norm`.
pub fn small_change_in_area(
    old_bgra: &[u8],
    curr_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    area: Option<NormRect>,
    except_click_norm: Option<(f64, f64)>,
) -> bool {
    if frame_w == 0 || frame_h == 0 {
        return false;
    }
    let Some(expected_bytes) = (frame_w as usize)
        .checked_mul(frame_h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return false;
    };
    if old_bgra.len() < expected_bytes || curr_bgra.len() < expected_bytes {
        return false;
    }
    if old_bgra[..expected_bytes] == curr_bgra[..expected_bytes] {
        return false;
    }

    let place =
        place_of_target(frame_w, frame_h, TargetStepKind::NonClick, area).unwrap_or(PixelRect {
            x: 0,
            y: 0,
            width: frame_w,
            height: frame_h,
        });
    let spared = except_click_norm.and_then(|(ex, ey)| {
        around_norm_point(
            frame_w,
            frame_h,
            ex,
            ey,
            BESIDE_PATCH_WIDTH,
            BESIDE_PATCH_HEIGHT,
        )
    });

    let stride = (frame_w as usize) * 4;
    let row_bytes = (place.width as usize) * 4;
    let mut col_bits = vec![0u64; (place.width as usize).div_ceil(64)];
    let mut col_count = 0usize;
    let mut row_count = 0usize;

    for r in 0..place.height {
        let base = ((place.y + r) as usize) * stride + (place.x as usize) * 4;
        let old_row = &old_bgra[base..base + row_bytes];
        let curr_row = &curr_bgra[base..base + row_bytes];
        if old_row == curr_row {
            continue;
        }
        let abs_y = place.y + r;
        let spared_x = spared.and_then(|own| {
            (abs_y >= own.y && abs_y < own.y + own.height).then_some(own.x..own.x + own.width)
        });
        let mut row_seen = false;
        for c in 0..place.width {
            if let Some(ref skip) = spared_x
                && skip.contains(&(place.x + c))
            {
                continue;
            }
            let idx = (c as usize) * 4;
            if !pixel_differs(old_row, curr_row, idx) {
                continue;
            }
            if !row_seen {
                row_seen = true;
                row_count += 1;
            }
            let word = &mut col_bits[(c as usize) >> 6];
            let mask = 1u64 << (c & 63);
            if (*word & mask) == 0 {
                *word |= mask;
                col_count += 1;
            }
        }
    }

    col_count > 3 && row_count > 1 && col_count * 4 >= row_count
}

// ---------------------------------------------------------------------------
// Lively / Animated Surface Stability Analyzer (`movement` in `controls/review.js`)
// ---------------------------------------------------------------------------

/// Verified motion mask for a continuously animated UI region (video, game, or glowing button).
#[derive(Debug, Clone)]
pub struct LivelyMotionProfile {
    frame_w: u32,
    frame_h: u32,
    place: PixelRect,
    spot: PixelRect,
    spot_limit: usize,
    blocks_w: usize,
    moved_blocks: Vec<u64>,
    /// True if the target control's own interior (`spot`) is animating/glowing (`itself`).
    pub spot_animates_itself: bool,
}

impl LivelyMotionProfile {
    fn validate_frames(
        &self,
        old_bgra: &[u8],
        old_w: u32,
        old_h: u32,
        now_bgra: &[u8],
        now_w: u32,
        now_h: u32,
    ) -> bool {
        if old_w != self.frame_w
            || old_h != self.frame_h
            || now_w != self.frame_w
            || now_h != self.frame_h
        {
            return false;
        }
        let Some(expected_bytes) = (self.frame_w as usize)
            .checked_mul(self.frame_h as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return false;
        };
        old_bgra.len() >= expected_bytes && now_bgra.len() >= expected_bytes
    }

    /// Checks whether the interior of the target control (`spot`) still matches between `old_bgra`
    /// and `now_bgra` within `spot_limit` (`movement.spot(old, now)`).
    pub fn spot_matches(
        &self,
        old_bgra: &[u8],
        old_w: u32,
        old_h: u32,
        now_bgra: &[u8],
        now_w: u32,
        now_h: u32,
    ) -> bool {
        if !self.validate_frames(old_bgra, old_w, old_h, now_bgra, now_w, now_h) {
            return false;
        }
        let x0 = self.place.x.max(self.spot.x);
        let y0 = self.place.y.max(self.spot.y);
        let x1 = (self.place.x + self.place.width).min(self.spot.x + self.spot.width);
        let y1 = (self.place.y + self.place.height).min(self.spot.y + self.spot.height);
        if x1 <= x0 || y1 <= y0 {
            return true;
        }
        let stride = (self.frame_w as usize) * 4;
        let row_bytes = ((x1 - x0) as usize) * 4;
        let mut different = 0usize;
        for abs_y in y0..y1 {
            let base = (abs_y as usize) * stride + (x0 as usize) * 4;
            let old_row = &old_bgra[base..base + row_bytes];
            let now_row = &now_bgra[base..base + row_bytes];
            if old_row == now_row {
                continue;
            }
            for col in 0..(x1 - x0) {
                let idx = (col as usize) * 4;
                if pixel_differs(old_row, now_row, idx) {
                    different += 1;
                    if different > self.spot_limit {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Checks whether every `8×8` spatial block that stood still during observation still matches
    /// between `old_bgra` and `now_bgra` within [`FEW_CHANGED_PIXELS`] (`movement.rest(old, now)`).
    pub fn rest_matches(
        &self,
        old_bgra: &[u8],
        old_w: u32,
        old_h: u32,
        now_bgra: &[u8],
        now_w: u32,
        now_h: u32,
    ) -> bool {
        if !self.validate_frames(old_bgra, old_w, old_h, now_bgra, now_w, now_h) {
            return false;
        }
        let stride = (self.frame_w as usize) * 4;
        let row_bytes = (self.place.width as usize) * 4;
        let mut different = 0usize;
        for rel_y in 0..self.place.height {
            let abs_y = self.place.y + rel_y;
            let base = (abs_y as usize) * stride + (self.place.x as usize) * 4;
            let old_row = &old_bgra[base..base + row_bytes];
            let now_row = &now_bgra[base..base + row_bytes];
            if old_row == now_row {
                continue;
            }
            let block_row_offset = ((rel_y / MOVEMENT_BLOCK_PX) as usize) * self.blocks_w;
            let mut rel_x = 0u32;
            while rel_x < self.place.width {
                let block_idx = block_row_offset + (rel_x / MOVEMENT_BLOCK_PX) as usize;
                let block_end = (rel_x + MOVEMENT_BLOCK_PX).min(self.place.width);
                if (self.moved_blocks[block_idx >> 6] & (1u64 << (block_idx & 63))) == 0 {
                    for x in rel_x..block_end {
                        let idx = (x as usize) * 4;
                        if pixel_differs(old_row, now_row, idx) {
                            different += 1;
                            if different > FEW_CHANGED_PIXELS {
                                return false;
                            }
                        }
                    }
                }
                rel_x = block_end;
            }
        }
        true
    }
}

/// Step result from feeding one live frame into [`MovementAnalyzer`].
#[derive(Debug, Clone)]
pub enum MovementPoll {
    /// More frames are required to finish the 3-frame round or reach 3 lively rounds (`undefined`).
    NeedMoreFrames,
    /// Motion stopped (e.g. a notification finished sliding in) or frame geometry became invalid (`null`).
    Settled,
    /// Region is continuously lively; returns a [`LivelyMotionProfile`] separating static vs animated blocks.
    Lively(LivelyMotionProfile),
}

/// Multi-frame pixel motion isolator porting OpenSky's `movement(step, area, box)` (`review.js`).
#[derive(Debug, Clone)]
pub struct MovementAnalyzer {
    step: TargetStepKind,
    area: Option<NormRect>,
    control_box: Option<NormRect>,
    bound_geometry: Option<(u32, u32, PixelRect, PixelRect, usize)>,
    first_crop: Option<Vec<u8>>,
    second_crop: Option<Vec<u8>>,
    spare_crop: Option<Vec<u8>>,
    rounds: u32,
    lively_rounds: u32,
    itself: bool,
    blocks_w: usize,
    moved_blocks: Vec<u64>,
}

impl MovementAnalyzer {
    /// Creates a new [`MovementAnalyzer`] for `step`, optional keyboard `area`, and optional `control_box`.
    pub fn new(
        step: TargetStepKind,
        area: Option<NormRect>,
        control_box: Option<NormRect>,
    ) -> Self {
        Self {
            step,
            area,
            control_box,
            bound_geometry: None,
            first_crop: None,
            second_crop: None,
            spare_crop: None,
            rounds: 0,
            lively_rounds: 0,
            itself: false,
            blocks_w: 0,
            moved_blocks: Vec::new(),
        }
    }

    /// Feeds the next consecutive `BGRA8888` desktop frame into the 3-frame round detector.
    pub fn observe_frame(&mut self, frame_bgra: &[u8], frame_w: u32, frame_h: u32) -> MovementPoll {
        if frame_w == 0 || frame_h == 0 {
            return MovementPoll::Settled;
        }
        let Some(expected_bytes) = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return MovementPoll::Settled;
        };
        if frame_bgra.len() < expected_bytes {
            return MovementPoll::Settled;
        }

        if self.bound_geometry.is_none() {
            let Some(place) = place_of_target(frame_w, frame_h, self.step, self.area) else {
                return MovementPoll::Settled;
            };
            let spot_opt = if let Some(b) = self.control_box {
                inside_control_box(frame_w, frame_h, b)
            } else {
                self.step
                    .click_norm_coords(frame_w, frame_h)
                    .and_then(|(nx, ny)| {
                        around_norm_point(
                            frame_w,
                            frame_h,
                            nx,
                            ny,
                            SMALL_SPOT_WIDTH,
                            SMALL_SPOT_HEIGHT,
                        )
                    })
            };
            let Some(spot) = spot_opt else {
                return MovementPoll::Settled;
            };

            let ix0 = place.x.max(spot.x);
            let iy0 = place.y.max(spot.y);
            let ix1 = (place.x + place.width).min(spot.x + spot.width);
            let iy1 = (place.y + place.height).min(spot.y + spot.height);
            let own_pixels = if ix1 > ix0 && iy1 > iy0 {
                ((ix1 - ix0) as usize) * ((iy1 - iy0) as usize)
            } else {
                0
            };
            if own_pixels == 0 {
                return MovementPoll::Settled;
            }
            let spot_limit = if self.area.is_some() {
                FEW_CHANGED_PIXELS
            } else {
                FEW_CHANGED_PIXELS
                    .min(((own_pixels as f64) * SPOT_MAX_CHANGED_RATIO).ceil() as usize)
            };
            let blocks_w = (place.width as usize).div_ceil(MOVEMENT_BLOCK_PX as usize);
            let blocks_h = (place.height as usize).div_ceil(MOVEMENT_BLOCK_PX as usize);
            self.blocks_w = blocks_w;
            self.moved_blocks = vec![0u64; (blocks_w * blocks_h).div_ceil(64)];
            self.bound_geometry = Some((frame_w, frame_h, place, spot, spot_limit));
        }

        let (bound_w, bound_h, place, spot, spot_limit) =
            self.bound_geometry.expect("geometry initialized above");
        if frame_w != bound_w || frame_h != bound_h {
            return MovementPoll::Settled;
        }

        let mut crop = self.spare_crop.take().unwrap_or_default();
        crop_bgra_region_into(frame_bgra, frame_w, place, &mut crop);
        if self.first_crop.is_none() {
            self.first_crop = Some(crop);
            return MovementPoll::NeedMoreFrames;
        }
        if self.second_crop.is_none() {
            self.second_crop = Some(crop);
            return MovementPoll::NeedMoreFrames;
        }

        let first = self.first_crop.as_ref().expect("checked first");
        let second = self.second_crop.as_ref().expect("checked second");

        let mut any = 0usize;
        let mut all = 0usize;
        let mut own = 0usize;
        let row_bytes = (place.width as usize) * 4;
        let spot_x1 = spot.x + spot.width;
        let spot_y1 = spot.y + spot.height;

        for rel_y in 0..place.height {
            let row_start = (rel_y as usize) * row_bytes;
            let row_end = row_start + row_bytes;
            let f_row = &first[row_start..row_end];
            let s_row = &second[row_start..row_end];
            let c_row = &crop[row_start..row_end];
            if f_row == s_row && s_row == c_row {
                continue;
            }
            let abs_y = place.y + rel_y;
            let y_in_spot = abs_y >= spot.y && abs_y < spot_y1;
            let block_row_offset = ((rel_y / MOVEMENT_BLOCK_PX) as usize) * self.blocks_w;
            for rel_x in 0..place.width {
                let k = (rel_x as usize) * 4;
                let gap =
                    pixel_l1_distance(f_row, s_row, k).max(pixel_l1_distance(s_row, c_row, k));
                if gap > 0 {
                    any += 1;
                }
                if gap <= LIVELY_NOISE_L1_THRESHOLD {
                    continue;
                }
                let block_idx = block_row_offset + (rel_x / MOVEMENT_BLOCK_PX) as usize;
                self.moved_blocks[block_idx >> 6] |= 1u64 << (block_idx & 63);
                all += 1;

                if y_in_spot {
                    let abs_x = place.x + rel_x;
                    if abs_x >= spot.x && abs_x < spot_x1 {
                        own += 1;
                    }
                }
            }
        }

        self.spare_crop = self.first_crop.replace(crop);
        self.second_crop = None;
        self.rounds += 1;

        if any == 0 {
            return MovementPoll::Settled;
        }
        if all > FEW_CHANGED_PIXELS {
            self.lively_rounds += 1;
        }
        self.itself |= own > spot_limit;

        if self.rounds.saturating_sub(self.lively_rounds) > 1 {
            return MovementPoll::Settled;
        }
        if self.lively_rounds < MIN_LIVELY_ROUNDS {
            return MovementPoll::NeedMoreFrames;
        }

        MovementPoll::Lively(LivelyMotionProfile {
            frame_w: bound_w,
            frame_h: bound_h,
            place,
            spot,
            spot_limit,
            blocks_w: self.blocks_w,
            moved_blocks: self.moved_blocks.clone(),
            spot_animates_itself: self.itself,
        })
    }
}

fn crop_bgra_region_into(frame_bgra: &[u8], frame_w: u32, rect: PixelRect, out: &mut Vec<u8>) {
    let src_stride = (frame_w as usize) * 4;
    let dst_stride = (rect.width as usize) * 4;
    let total = dst_stride * (rect.height as usize);
    out.resize(total, 0);
    for r in 0..(rect.height as usize) {
        let src = (rect.y as usize + r) * src_stride + (rect.x as usize) * 4;
        let dst = r * dst_stride;
        out[dst..dst + dst_stride].copy_from_slice(&frame_bgra[src..src + dst_stride]);
    }
}

// ---------------------------------------------------------------------------
// Pre-Click Target Drift, Hover Cache & Recheck Gate (`controls/guard.js`)
// ---------------------------------------------------------------------------

/// Result of querying the accessibility / UIA worker whether a bound target control still exists
/// at its expected window and runtime identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlIdentityCheck {
    /// Control exists with the exact expected identity, role, and state (`true`).
    Matched,
    /// Control disappeared, moved, or changed toggle state (`false`).
    Changed,
    /// UIA helper timed out (`"late"`): safe only for stateless non-confirmed foreground targets
    /// whose window still holds focus and whose pixel patch matches cleanly.
    Late,
}

/// Metadata describing the expected control bound during observation/planning.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundTargetControl {
    pub window_id: String,
    pub control_id: String,
    pub norm_box: NormRect,
    /// True if the control exposes a boolean toggle/selection state (`checkbox`, `switch`, `radio`, `tab`).
    pub has_boolean_state: bool,
    /// True if the action was bound by explicit control reference (`click_control`) or native fallback.
    pub requires_strict_identity: bool,
}

/// Why a pre-click target check declared the target stale and aborted input injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetStaleReason {
    /// Target control disappeared, changed identity, or moved.
    ControlIdentityMismatch,
    /// UIA helper answered `"late"` on a stateful toggle or strictly-referenced control.
    LateHelperOnStatefulTarget,
    /// UIA helper answered `"late"` and pixel patch also drifted.
    LateHelperWithPixelDrift,
    /// Active/focused window changed or its frame geometry shifted (`>= 1/1000`).
    WindowOrFocusDrifted,
    /// User clicked or typed while the action was pending.
    UserInputIntervened,
    /// Invalid or missing screen frame buffer.
    MissingFrame,
}

/// Decision produced by pre-click target drift & pixel stability verification (`recheck` in `guard.js`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetCheckVerdict {
    /// Target control identity, window focus, and pixel patch are stable; safe to click.
    Stable,
    /// Target survived a brief single-frame icon redraw (`painted`) and returned to baseline.
    StableAfterBriefRedraw,
    /// Target sits on a verified lively/animated surface while its control spot (and static
    /// surroundings on sensitive clicks) remained intact.
    StableLivelySurface { glowing_button: bool },
    /// Target redrew before dispatch; caller may run [`wait_until_target_calm_with`] to request a fresh plan.
    Redrawn { lively: bool },
    /// Target changed or became ambiguous (`"Paused · The target changed. Ask again."`).
    Stale(TargetStaleReason),
}

impl TargetCheckVerdict {
    /// Returns `true` if the target passed verification and input may be dispatched.
    #[inline]
    pub fn is_safe_to_click(&self) -> bool {
        matches!(
            self,
            Self::Stable | Self::StableAfterBriefRedraw | Self::StableLivelySurface { .. }
        )
    }
}

/// Caches the post-hover appearance of a button (`hover` / `hoverFrame` in `controls/guard.js`)
/// when OpenSky's own `move` step lit up the control immediately after verifying the pre-hover patch.
#[derive(Debug, Clone, Default)]
pub struct HoverBaselineCache {
    entry: Option<(f64, f64, BgraFrame)>,
}

impl HoverBaselineCache {
    /// Creates an empty hover cache.
    pub fn new() -> Self {
        Self { entry: None }
    }

    /// Clears any cached hover frame (e.g. on monitor switch or post-action completion).
    pub fn clear(&mut self) {
        self.entry = None;
    }

    /// Records a settled hover frame at normalized coordinates `(norm_x, norm_y)`.
    pub fn record(&mut self, norm_x: f64, norm_y: f64, frame: BgraFrame) {
        self.entry = Some((norm_x, norm_y, frame));
    }

    /// Returns the cached hover baseline frame if `(norm_x, norm_y)` lies within `< 5` thousandths
    /// on both axes (`hoverFrame` in `guard.js`).
    pub fn frame_for(&self, norm_x: f64, norm_y: f64) -> Option<&BgraFrame> {
        let (hx, hy, frame) = self.entry.as_ref()?;
        if (hx - norm_x).abs() < HOVER_REUSE_RADIUS_NORM
            && (hy - norm_y).abs() < HOVER_REUSE_RADIUS_NORM
        {
            Some(frame)
        } else {
            None
        }
    }
}

/// Evaluates whether a step on a lively/animated surface is safe to proceed (`lively` in `guard.js`).
///
/// Safety rules:
/// - For sensitive/costly actions (`!is_ordinary`), static background blocks (`profile.rest_matches`)
///   **must** match the baseline frame.
/// - The control's interior `spot` must match unless the control itself glows (`spot_animates_itself`),
///   which is permitted **only** for ordinary foreground clicks on a positively identified control!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_lively_surface_safety(
    profile: &LivelyMotionProfile,
    baseline: &BgraFrame,
    current: &BgraFrame,
    is_ordinary_action: bool,
    is_background_mode: bool,
    is_plain_click: bool,
    control_matched: Option<ControlIdentityCheck>,
) -> bool {
    if !is_ordinary_action
        && !profile.rest_matches(
            &baseline.data,
            baseline.width,
            baseline.height,
            &current.data,
            current.width,
            current.height,
        )
    {
        return false;
    }

    let positively_known_button =
        is_plain_click && control_matched == Some(ControlIdentityCheck::Matched);
    let spot_ok = profile.spot_matches(
        &baseline.data,
        baseline.width,
        baseline.height,
        &current.data,
        current.width,
        current.height,
    );
    if !spot_ok
        && !(profile.spot_animates_itself
            && is_ordinary_action
            && positively_known_button
            && !is_background_mode)
    {
        return false;
    }

    match control_matched {
        None => true,
        Some(ControlIdentityCheck::Matched) => true,
        Some(ControlIdentityCheck::Changed | ControlIdentityCheck::Late) => false,
    }
}

/// Snapshot inputs for a synchronous pre-click target drift & stability check (`recheck` in `guard.js`).
pub struct PreClickCheckInput<'a> {
    pub baseline: &'a BgraFrame,
    pub current: &'a BgraFrame,
    pub step: TargetStepKind,
    pub area: Option<NormRect>,
    pub is_ordinary_action: bool,
    pub is_background_mode: bool,
    pub is_plain_click: bool,
    pub target_control: Option<&'a BoundTargetControl>,
    pub control_check: Option<ControlIdentityCheck>,
    pub expected_focus: Option<&'a FocusSnapshot>,
    pub current_focus: Option<&'a FocusSnapshot>,
    /// Optional extra frame captured `100 ms + lag` later for transient icon-redraw recovery (`painted`).
    pub painted_retry_frame: Option<&'a BgraFrame>,
    /// Optional already-classified lively surface profile from `MovementAnalyzer`.
    pub lively_profile: Option<&'a LivelyMotionProfile>,
}

/// Runs OpenSky's full pre-click target drift, control identity, focus geometry, and pixel
/// stability check (`recheck` in `controls/guard.js`).
pub fn evaluate_pre_click_target(input: &PreClickCheckInput<'_>) -> TargetCheckVerdict {
    if input.baseline.width == 0
        || input.baseline.height == 0
        || input.current.width == 0
        || input.current.height == 0
    {
        return TargetCheckVerdict::Stale(TargetStaleReason::MissingFrame);
    }

    // 1. Verify bound UIA / accessibility control identity if present.
    let mut was_late = false;
    if let Some(ctrl) = input.target_control {
        match input.control_check {
            Some(ControlIdentityCheck::Matched) => {}
            Some(ControlIdentityCheck::Late) => {
                if ctrl.requires_strict_identity || ctrl.has_boolean_state {
                    return TargetCheckVerdict::Stale(
                        TargetStaleReason::LateHelperOnStatefulTarget,
                    );
                }
                let focused_ok = input
                    .current_focus
                    .is_some_and(|f| f.window_id == ctrl.window_id);
                if !focused_ok {
                    return TargetCheckVerdict::Stale(TargetStaleReason::WindowOrFocusDrifted);
                }
                was_late = true;
            }
            Some(ControlIdentityCheck::Changed) | None => {
                return TargetCheckVerdict::Stale(TargetStaleReason::ControlIdentityMismatch);
            }
        }
    }

    // 2. Verify expected window identity & frame stillness (catches another window with identical pixels).
    if let Some(expected) = input.expected_focus {
        let Some(curr_focus) = input.current_focus else {
            return TargetCheckVerdict::Stale(TargetStaleReason::WindowOrFocusDrifted);
        };
        if !curr_focus.same_window(expected) {
            return TargetCheckVerdict::Stale(TargetStaleReason::WindowOrFocusDrifted);
        }
        match (curr_focus.frame, expected.frame) {
            (Some(cf), Some(ef)) if !cf.is_still(&ef) => {
                return TargetCheckVerdict::Stale(TargetStaleReason::WindowOrFocusDrifted);
            }
            (Some(_), None) | (None, Some(_)) => {
                return TargetCheckVerdict::Stale(TargetStaleReason::WindowOrFocusDrifted);
            }
            _ => {}
        }
        if let (Some(ec), Some(cc)) = (expected.user_clicks, curr_focus.user_clicks)
            && cc != ec
        {
            return TargetCheckVerdict::Stale(TargetStaleReason::UserInputIntervened);
        }
        if let (Some(es), Some(cs)) = (expected.user_strokes, curr_focus.user_strokes)
            && cs != es
        {
            return TargetCheckVerdict::Stale(TargetStaleReason::UserInputIntervened);
        }
    }

    // 3. Fast path: `240×108` click patch or `area + 4px` pixel region matches directly.
    let direct_match = patch_matches_target(
        BgraFrameRef::new(
            &input.baseline.data,
            input.baseline.width,
            input.baseline.height,
        ),
        BgraFrameRef::new(
            &input.current.data,
            input.current.width,
            input.current.height,
        ),
        input.step,
        input.area,
        None,
    );
    if direct_match {
        return TargetCheckVerdict::Stable;
    }

    // When the UIA helper was too slow ("late"), pixels alone must match cleanly without retries.
    if was_late {
        return TargetCheckVerdict::Stale(TargetStaleReason::LateHelperWithPixelDrift);
    }

    // 4. Lively surface check (e.g. video playing behind control or glowing button).
    if let Some(profile) = input.lively_profile
        && evaluate_lively_surface_safety(
            profile,
            input.baseline,
            input.current,
            input.is_ordinary_action,
            input.is_background_mode,
            input.is_plain_click,
            input.control_check,
        )
    {
        return TargetCheckVerdict::StableLivelySurface {
            glowing_button: profile.spot_animates_itself,
        };
    }

    // 5. One-shot brief icon redraw recovery (`painted`: `100 ms + lag` extra look with verified identity).
    if let Some(retry_frame) = input.painted_retry_frame
        && input.control_check == Some(ControlIdentityCheck::Matched)
        && patch_matches_target(
            BgraFrameRef::new(
                &input.baseline.data,
                input.baseline.width,
                input.baseline.height,
            ),
            BgraFrameRef::new(&retry_frame.data, retry_frame.width, retry_frame.height),
            input.step,
            input.area,
            None,
        )
    {
        return TargetCheckVerdict::StableAfterBriefRedraw;
    }

    TargetCheckVerdict::Redrawn {
        lively: input.lively_profile.is_some(),
    }
}

/// Step outcome for [`CalmTargetSettler`] while waiting for a redrawn target region to come to rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalmStepOutcome {
    /// Target is still changing; sleep [`RECHECK_POLL_DELAY_MS`] (`100 ms`) and capture another frame.
    KeepPolling,
    /// Two consecutive frames matched within budget; returns the settled baseline frame.
    Settled(BgraFrame),
    /// User focus drifted, poll count exceeded [`CALM_MAX_POLLS`], or [`CALM_SETTLE_TIMEOUT_MS`] elapsed.
    TimedOutOrDrifted,
}

/// Bounded post-redraw calm-settling state machine (`lookAgain` in `controls/guard.js`).
#[derive(Debug, Clone)]
pub struct CalmTargetSettler {
    step: TargetStepKind,
    area: Option<NormRect>,
    prev_frame: Option<BgraFrame>,
    polls: usize,
}

impl CalmTargetSettler {
    /// Creates a new bounded calm-settler for `step` and optional keyboard `area`.
    pub fn new(step: TargetStepKind, area: Option<NormRect>) -> Self {
        Self {
            step,
            area,
            prev_frame: None,
            polls: 0,
        }
    }

    /// Feeds the next observed `frame` at `elapsed_ms` since the redraw began.
    pub fn feed_frame(
        &mut self,
        frame: BgraFrame,
        elapsed_ms: u64,
        user_stayed: bool,
    ) -> CalmStepOutcome {
        if !user_stayed {
            return CalmStepOutcome::TimedOutOrDrifted;
        }
        let Some(prev) = self.prev_frame.take() else {
            self.prev_frame = Some(frame);
            return CalmStepOutcome::KeepPolling;
        };
        if self.polls >= CALM_MAX_POLLS || elapsed_ms >= CALM_SETTLE_TIMEOUT_MS {
            return CalmStepOutcome::TimedOutOrDrifted;
        }
        self.polls += 1;
        if patch_matches_target(
            BgraFrameRef::new(&prev.data, prev.width, prev.height),
            BgraFrameRef::new(&frame.data, frame.width, frame.height),
            self.step,
            self.area,
            None,
        ) {
            CalmStepOutcome::Settled(frame)
        } else {
            self.prev_frame = Some(frame);
            CalmStepOutcome::KeepPolling
        }
    }
}

/// Polls consecutive frames (`<= 11` polls, `<= 1,200 ms`, `100 ms` interval) after a pre-dispatch
/// redraw until two back-to-back frames pass `patch_matches_target` and `stayed_fn` remains true
/// (`lookAgain` calm-wait in `controls/guard.js`).
pub fn wait_until_target_calm_with<ReadFn, StayedFn, SleepFn>(
    step: TargetStepKind,
    area: Option<NormRect>,
    mut read_frame: ReadFn,
    mut stayed_fn: StayedFn,
    mut sleep_fn: SleepFn,
) -> Option<BgraFrame>
where
    ReadFn: FnMut() -> Option<BgraFrame>,
    StayedFn: FnMut() -> bool,
    SleepFn: FnMut(Duration),
{
    if !stayed_fn() {
        return None;
    }
    let mut settler = CalmTargetSettler::new(step, area);
    let first = read_frame()?;
    if matches!(
        settler.feed_frame(first, 0, true),
        CalmStepOutcome::TimedOutOrDrifted
    ) {
        return None;
    }

    let mut elapsed_ms = 0u64;
    for _ in 0..CALM_MAX_POLLS {
        sleep_fn(Duration::from_millis(RECHECK_POLL_DELAY_MS));
        elapsed_ms = elapsed_ms.saturating_add(RECHECK_POLL_DELAY_MS);
        let curr = read_frame()?;
        match settler.feed_frame(curr, elapsed_ms, stayed_fn()) {
            CalmStepOutcome::KeepPolling => continue,
            CalmStepOutcome::Settled(frame) => {
                return stayed_fn().then_some(frame);
            }
            CalmStepOutcome::TimedOutOrDrifted => return None,
        }
    }

    None
}

/// Captures a live Windows `240×108` screen patch around physical desktop coordinates `(screen_x, screen_y)`
/// and verifies it against an earlier baseline [`capture::PatchDigest`] captured at planning time.
///
/// Fails closed (`Ok(false)`) if either patch overlapped a redacted password-manager window or
/// exceeded OpenSky's `0.3%` / `L1 > 84` visual drift threshold.
pub fn verify_live_click_patch_stability(
    baseline_patch: &capture::PatchDigest,
    screen_x: i32,
    screen_y: i32,
) -> Result<bool, WinError> {
    if baseline_patch.redacted {
        return Ok(false);
    }
    let rect = capture::CaptureRect::centered_around(
        screen_x,
        screen_y,
        baseline_patch.width.max(1),
        baseline_patch.height.max(1),
    );
    let live_patch = capture::capture_target_patch(rect)?;
    Ok(baseline_patch.matches_patch(&live_patch))
}

/// Extracts a `240×108` [`capture::PatchDigest`] around physical desktop point `(screen_x, screen_y)` from
/// an in-memory `BGRA8888` frame buffer for fast zero-GDI pre-click baseline snapshotting.
pub fn snapshot_click_patch_from_frame(
    frame_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    frame_origin: [i32; 2],
    screen_x: i32,
    screen_y: i32,
) -> Option<capture::PatchDigest> {
    let local_x = screen_x.checked_sub(frame_origin[0])?;
    let local_y = screen_y.checked_sub(frame_origin[1])?;
    let pixel_rect = around_pixel_point(
        frame_w,
        frame_h,
        local_x,
        local_y,
        CLICK_PATCH_WIDTH,
        CLICK_PATCH_HEIGHT,
    )?;
    capture::extract_bgra_patch(
        frame_bgra,
        frame_w,
        frame_h,
        frame_origin,
        pixel_rect.to_capture_rect(frame_origin[0], frame_origin[1]),
    )
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn make_word(
        text: &str,
        confidence: f32,
        eol: bool,
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    ) -> OcrWord {
        OcrWord {
            text: text.to_string(),
            confidence,
            flags: if eol { OCR_END_OF_LINE_FLAG } else { 0 },
            rect: OcrWordRect {
                left,
                top,
                right,
                bottom,
            },
        }
    }

    fn solid_frame(w: u32, h: u32, b: u8, g: u8, r: u8) -> BgraFrame {
        let mut data = vec![0u8; (w as usize) * (h as usize) * 4];
        for px in data.as_chunks_mut::<4>().0 {
            px[0] = b;
            px[1] = g;
            px[2] = r;
            px[3] = 255;
        }
        BgraFrame {
            width: w,
            height: h,
            data,
        }
    }

    fn paint_rect(frame: &mut BgraFrame, x0: u32, y0: u32, w: u32, h: u32, bgra_color: [u8; 4]) {
        for y in y0..(y0 + h).min(frame.height) {
            for x in x0..(x0 + w).min(frame.width) {
                let idx = ((y * frame.width + x) as usize) * 4;
                frame.data[idx..idx + 4].copy_from_slice(&bgra_color);
            }
        }
    }

    #[test]
    fn match_label_accepts_single_unambiguous_line_and_strips_control_suffix_and_icon_artifact() {
        // Leading low-confidence "ll" icon stem (< 0.65) before "Copy" + "link" on a 1000x500 frame.
        let words = vec![
            make_word("ll", 0.42, false, 90, 100, 96, 120),
            make_word("Copy", 0.92, false, 100, 100, 160, 120),
            make_word("link", 0.89, true, 168, 98, 220, 122),
        ];

        // "the copy link button" -> full = "copy link button", stripped = "copy link" -> matches!
        let pt = match_label(&words, "the Copy link button", 1000, 500).expect("unique match");
        // x = round(500 * (100 + 220) / 1000) = 160
        // y = round(500 * (98 + 122) / 500) = 220
        assert_eq!(pt, NormPoint { x: 160, y: 220 });
    }

    #[test]
    fn match_label_rejects_ambiguous_duplicates_low_confidence_non_ascii_and_short_names() {
        let duplicate_words = vec![
            make_word("Save", 0.95, true, 100, 100, 160, 124),
            make_word("Save", 0.94, true, 400, 100, 460, 124),
        ];
        assert_eq!(match_label(&duplicate_words, "Save", 1000, 1000), None);

        let low_conf = vec![make_word("Submit", 0.77, true, 100, 100, 180, 124)];
        assert_eq!(match_label(&low_conf, "Submit", 1000, 1000), None);

        let valid = vec![make_word("Save", 0.95, true, 100, 100, 160, 124)];
        assert_eq!(match_label(&valid, "a button", 1000, 1000), None);
        assert_eq!(match_label(&valid, "Säve", 1000, 1000), None);
    }

    #[test]
    fn mask_bgra_local_contrast_isolates_white_text_on_colored_button() {
        // Dark-blue button surface (B=180, G=70, R=20 -> gray = (180 + 420 + 60)/10 = 66 < 165).
        let mut frame = solid_frame(64, 32, 180, 70, 20);
        // Draw bright white 2x8 glyph stroke at center (gray = 255 > 194 and > mean + 33).
        paint_rect(&mut frame, 30, 12, 2, 8, [255, 255, 255, 255]);

        assert!(mask_bgra_local_contrast(
            &mut frame.data,
            frame.width,
            frame.height
        ));

        let ink_idx = ((15 * frame.width + 30) as usize) * 4;
        assert_eq!(&frame.data[ink_idx..ink_idx + 3], &[0, 0, 0]);

        let bg_idx = ((2 * frame.width + 2) as usize) * 4;
        assert_eq!(&frame.data[bg_idx..bg_idx + 3], &[255, 255, 255]);
    }

    #[test]
    fn parse_point_target_allows_button_names_with_and_but_rejects_compound_actions() {
        assert_eq!(
            parse_point_target("Point to the Save and close, please.", "en", 96),
            Some(PointTargetQuery {
                label: "Save and close".to_string(),
                button_stem: None,
            })
        );
        assert_eq!(
            parse_point_target("point to Save and click it", "en", 96),
            None
        );
        assert_eq!(
            parse_point_target("请指出发送按钮。", "zh-Hans", 96),
            Some(PointTargetQuery {
                label: "发送按钮".to_string(),
                button_stem: Some("发送".to_string()),
            })
        );
    }

    #[test]
    fn label_pool_recycles_wedged_active_worker_on_timeout_and_serves_next_queued_job() {
        struct ScriptedFactory {
            spawns: AtomicUsize,
            terminations: Arc<AtomicUsize>,
        }

        struct ScriptedWorker {
            worker_index: usize,
            sink: LabelWorkerSink,
            terminations: Arc<AtomicUsize>,
        }

        impl LabelWorkerInstance for ScriptedWorker {
            fn post_job(&self, job: LabelWorkerJob) -> Result<(), String> {
                // Worker #1 wedges forever; Worker #2 responds immediately!
                if self.worker_index >= 2 {
                    self.sink.complete(
                        job.id,
                        vec![make_word("Continue", 0.96, true, 200, 100, 300, 140)],
                    );
                }
                Ok(())
            }

            fn terminate(&self) {
                self.terminations.fetch_add(1, Ordering::SeqCst);
            }
        }

        impl LabelWorkerFactory for ScriptedFactory {
            fn create_worker(
                &self,
                sink: LabelWorkerSink,
            ) -> Result<Box<dyn LabelWorkerInstance>, String> {
                let idx = self.spawns.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(Box::new(ScriptedWorker {
                    worker_index: idx,
                    sink,
                    terminations: Arc::clone(&self.terminations),
                }))
            }
        }

        let terminations = Arc::new(AtomicUsize::new(0));
        let factory = Arc::new(ScriptedFactory {
            spawns: AtomicUsize::new(0),
            terminations: Arc::clone(&terminations),
        });
        let pool = LabelPool::new(
            LabelPoolConfig {
                spawn_timer_threads: false,
                ..LabelPoolConfig::default()
            },
            factory,
        );

        let f1 = BgraFrame::new(500, 240, vec![0u8; 500 * 240 * 4]).unwrap();
        let f2 = f1.clone();
        let f3 = f1.clone();
        let abort_sig = LabelAbortSignal::new();

        let fut1 = pool.read_label(f1, "Continue", None);

        // Queue a second read and abort it before it ever reaches the worker.
        let fut2 = pool.read_label(f2, "Continue", Some(&abort_sig));
        abort_sig.abort();
        assert_eq!(fut2.wait_blocking(), None);

        // Enqueue a third live read 200ms later so its 700ms deadline (t=900ms) outlives fut1 (t=700ms).
        pool.advance_clock(Duration::from_millis(200));
        let fut3 = pool.read_label(f3, "Continue", None);

        // Advance past fut1's 700ms active timeout (to t=710ms): Worker #1 terminates, Worker #2 spawns and resolves fut3!
        pool.advance_clock(Duration::from_millis(LABEL_READ_TIMEOUT_MS - 190));
        assert_eq!(fut1.wait_blocking(), None);
        assert_eq!(fut3.wait_blocking(), Some(NormPoint { x: 500, y: 500 }));
        assert_eq!(terminations.load(Ordering::SeqCst), 1);
        assert!(pool.has_live_worker());

        // Advance past the 120s idle eviction timer: Worker #2 is cleanly evicted.
        pool.advance_clock(Duration::from_millis(LABEL_IDLE_TIMEOUT_MS + 50));
        assert!(!pool.has_live_worker());
        assert_eq!(terminations.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn label_pool_handles_reentrant_sync_complete_and_fail_without_deadlock() {
        struct SyncFactory {
            spawns: Arc<AtomicUsize>,
            terminations: Arc<AtomicUsize>,
            fail_on_worker: usize,
        }

        struct SyncWorker {
            worker_index: usize,
            fail_on_worker: usize,
            sink: LabelWorkerSink,
            terminations: Arc<AtomicUsize>,
        }

        impl LabelWorkerInstance for SyncWorker {
            fn post_job(&self, job: LabelWorkerJob) -> Result<(), String> {
                if self.worker_index == self.fail_on_worker {
                    self.sink.fail();
                } else if self.worker_index >= 2 {
                    self.sink.complete(
                        job.id,
                        vec![make_word("Apply", 0.95, true, 100, 100, 200, 140)],
                    );
                }
                Ok(())
            }

            fn terminate(&self) {
                self.terminations.fetch_add(1, Ordering::SeqCst);
            }
        }

        impl LabelWorkerFactory for SyncFactory {
            fn create_worker(
                &self,
                sink: LabelWorkerSink,
            ) -> Result<Box<dyn LabelWorkerInstance>, String> {
                let idx = self.spawns.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(Box::new(SyncWorker {
                    worker_index: idx,
                    fail_on_worker: self.fail_on_worker,
                    sink,
                    terminations: Arc::clone(&self.terminations),
                }))
            }
        }

        // Case 1: Wedged worker #1 timed out with TWO queued jobs -> worker #2 completes both synchronously!
        let spawns = Arc::new(AtomicUsize::new(0));
        let terminations = Arc::new(AtomicUsize::new(0));
        let pool = LabelPool::new(
            LabelPoolConfig {
                spawn_timer_threads: false,
                ..LabelPoolConfig::default()
            },
            Arc::new(SyncFactory {
                spawns: Arc::clone(&spawns),
                terminations: Arc::clone(&terminations),
                fail_on_worker: 99,
            }),
        );

        let frame = BgraFrame::new(400, 200, vec![0u8; 400 * 200 * 4]).unwrap();
        let f1 = pool.read_label(frame.clone(), "Apply", None);
        pool.advance_clock(Duration::from_millis(200));
        let f2 = pool.read_label(frame.clone(), "Apply", None);
        let f3 = pool.read_label(frame.clone(), "Apply", None);

        pool.advance_clock(Duration::from_millis(LABEL_READ_TIMEOUT_MS - 190));
        assert_eq!(f1.wait_blocking(), None);
        assert!(f2.wait_blocking().is_some());
        assert!(f3.wait_blocking().is_some());
        assert_eq!(spawns.load(Ordering::SeqCst), 2);
        assert_eq!(terminations.load(Ordering::SeqCst), 1);
        assert!(pool.has_live_worker());

        // Case 2: Worker synchronously calls `sink.fail()` inside `post_job` -> terminates once, no deadlock!
        let fail_terms = Arc::new(AtomicUsize::new(0));
        let fail_pool = LabelPool::new(
            LabelPoolConfig {
                spawn_timer_threads: false,
                ..LabelPoolConfig::default()
            },
            Arc::new(SyncFactory {
                spawns: Arc::new(AtomicUsize::new(0)),
                terminations: Arc::clone(&fail_terms),
                fail_on_worker: 1,
            }),
        );
        let failed = fail_pool.read_label(frame, "Apply", None);
        assert_eq!(failed.wait_blocking(), None);
        assert!(!fail_pool.has_live_worker());
        assert_eq!(fail_terms.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn patch_matches_landing_zone_and_except_beside_mask_work_accurately() {
        assert!(is_within_click_landing_zone((500, 300), (620, 354)));
        assert!(!is_within_click_landing_zone((500, 300), (621, 300)));
        assert!(!is_within_click_landing_zone((500, 300), (500, 355)));

        let old = solid_frame(800, 600, 30, 30, 30);
        let mut curr = old.clone();
        // Paint a 100x40 hover glow right around normalized point (500, 500) -> pixel (400, 300).
        paint_rect(&mut curr, 350, 280, 100, 40, [220, 180, 120, 255]);

        // Direct click patch at (500, 500) sees 4,000 changed pixels (> 78) -> rejects!
        assert!(!patch_matches_target(
            BgraFrameRef::new(&old.data, old.width, old.height),
            BgraFrameRef::new(&curr.data, curr.width, curr.height),
            TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
            None,
            None,
        ));

        // Full-screen check sparing `beside` (360x108) around (500, 500) -> passes!
        assert!(patch_matches_target(
            BgraFrameRef::new(&old.data, old.width, old.height),
            BgraFrameRef::new(&curr.data, curr.width, curr.height),
            TargetStepKind::NonClick,
            None,
            Some((500.0, 500.0)),
        ));
    }

    #[test]
    fn left_text_and_small_change_reject_blinking_caret_and_detect_real_characters() {
        let old = solid_frame(500, 300, 25, 25, 25);
        let area = NormRect {
            x: 200.0,
            y: 300.0,
            w: 400.0,
            h: 120.0,
        };

        // 1px wide, 20px tall blinking caret inside the input box -> rejected by both!
        let mut caret_only = old.clone();
        paint_rect(&mut caret_only, 120, 100, 1, 20, [240, 240, 240, 255]);
        assert!(!left_text_in_area(
            &old.data,
            &caret_only.data,
            old.width,
            old.height,
            area,
            "hello",
        ));
        assert!(!small_change_in_area(
            &old.data,
            &caret_only.data,
            old.width,
            old.height,
            Some(area),
            None,
        ));

        // Typed word ("hello" -> 5 letters -> wide >= 7.5 cols, >= 2 rows) -> accepted!
        let mut typed = old.clone();
        paint_rect(&mut typed, 120, 104, 14, 10, [240, 240, 240, 255]);
        assert!(left_text_in_area(
            &old.data,
            &typed.data,
            old.width,
            old.height,
            area,
            "hello",
        ));
        assert!(small_change_in_area(
            &old.data,
            &typed.data,
            old.width,
            old.height,
            Some(area),
            None,
        ));
    }

    #[test]
    fn movement_analyzer_separates_animated_background_from_static_button_spot() {
        let step = TargetStepKind::ClickNorm { x: 500.0, y: 500.0 };
        let button_box = NormRect {
            x: 460.0,
            y: 460.0,
            w: 80.0,
            h: 80.0,
        };
        let mut analyzer = MovementAnalyzer::new(step, None, Some(button_box));

        let make_animated_frame = |phase: u8| {
            let mut f = solid_frame(500, 300, 30, 30, 30);
            // Animated banner at left side of the 240x108 click patch (x: 140..190, y: 105..195),
            // completely outside the button interior at center (250, 150).
            paint_rect(
                &mut f,
                140,
                105,
                50,
                90,
                [phase, phase.wrapping_mul(3), 255u8.wrapping_sub(phase), 255],
            );
            // Static button interior at center.
            paint_rect(&mut f, 230, 138, 40, 24, [60, 140, 240, 255]);
            f
        };

        let baseline = make_animated_frame(10);
        // 3 rounds of 3 frames each (1st round uses 3 frames, rounds 2 & 3 reuse last frame + 2 new frames = 7 frames total).
        let phases = [10u8, 80, 160, 40, 190, 90, 230];
        let mut profile = None;
        for &p in &phases {
            let f = make_animated_frame(p);
            if let MovementPoll::Lively(prof) = analyzer.observe_frame(&f.data, f.width, f.height) {
                profile = Some(prof);
            }
        }
        let prof = profile.expect("3 lively rounds must classify lively surface");
        assert!(!prof.spot_animates_itself);

        let now = make_animated_frame(200);
        assert!(prof.spot_matches(
            &baseline.data,
            baseline.width,
            baseline.height,
            &now.data,
            now.width,
            now.height,
        ));
        assert!(prof.rest_matches(
            &baseline.data,
            baseline.width,
            baseline.height,
            &now.data,
            now.width,
            now.height,
        ));

        // Now replace the button itself -> spot_matches must reject!
        let mut replaced_button = now.clone();
        paint_rect(&mut replaced_button, 235, 140, 30, 20, [20, 20, 220, 255]);
        assert!(!prof.spot_matches(
            &baseline.data,
            baseline.width,
            baseline.height,
            &replaced_button.data,
            replaced_button.width,
            replaced_button.height,
        ));
    }

    #[test]
    fn key_area_and_pre_click_target_evaluator_enforce_identity_focus_and_redraw_guards() {
        let seen = FocusSnapshot {
            window_id: "hwnd:100".to_string(),
            source_id: None,
            frame: Some(NormRect {
                x: 100.0,
                y: 100.0,
                w: 600.0,
                h: 600.0,
            }),
            field: Some(FocusFieldInfo {
                id: "edit-1".to_string(),
                rect: NormRect {
                    x: 150.0,
                    y: 200.0,
                    w: 200.0,
                    h: 50.0,
                },
            }),
            user_clicks: Some(4),
            user_strokes: Some(12),
        };
        assert!(matches!(
            resolve_key_area(Some(&seen), Some(&seen), false),
            KeyAreaDecision::Region { is_field: true, .. }
        ));

        let mut moved_window = seen.clone();
        moved_window.window_id = "hwnd:999".to_string();
        assert_eq!(
            resolve_key_area(Some(&seen), Some(&moved_window), false),
            KeyAreaDecision::FocusDrifted
        );

        let baseline = solid_frame(400, 300, 40, 40, 40);
        let mut drifted = baseline.clone();
        paint_rect(&mut drifted, 160, 120, 80, 60, [230, 90, 40, 255]);

        let ctrl = BoundTargetControl {
            window_id: "hwnd:100".to_string(),
            control_id: "btn-send".to_string(),
            norm_box: NormRect {
                x: 400.0,
                y: 400.0,
                w: 200.0,
                h: 200.0,
            },
            has_boolean_state: true,
            requires_strict_identity: false,
        };

        // Late UIA helper on a boolean toggle control MUST fail closed as Stale!
        let verdict_late_toggle = evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &baseline,
            step: TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&ctrl),
            control_check: Some(ControlIdentityCheck::Late),
            expected_focus: Some(&seen),
            current_focus: Some(&seen),
            painted_retry_frame: None,
            lively_profile: None,
        });
        assert_eq!(
            verdict_late_toggle,
            TargetCheckVerdict::Stale(TargetStaleReason::LateHelperOnStatefulTarget)
        );

        // Matched control with brief transient icon redraw that recovers on `painted_retry_frame` -> StableAfterBriefRedraw!
        let verdict_painted = evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &drifted,
            step: TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&ctrl),
            control_check: Some(ControlIdentityCheck::Matched),
            expected_focus: Some(&seen),
            current_focus: Some(&seen),
            painted_retry_frame: Some(&baseline),
            lively_profile: None,
        });
        assert_eq!(verdict_painted, TargetCheckVerdict::StableAfterBriefRedraw);
        assert!(verdict_painted.is_safe_to_click());
    }

    #[test]
    fn wait_until_target_calm_returns_settled_frame_once_consecutive_patches_stabilize() {
        let f1 = solid_frame(320, 200, 20, 20, 20);
        let mut f2 = f1.clone();
        paint_rect(&mut f2, 120, 70, 80, 60, [200, 80, 80, 255]);
        let f3 = f2.clone();

        let mut frames = VecDeque::from(vec![f1, f2, f3.clone()]);
        let mut slept_ms = 0u64;

        let settled = wait_until_target_calm_with(
            TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
            None,
            || frames.pop_front(),
            || true,
            |dur| slept_ms += dur.as_millis() as u64,
        );

        assert_eq!(settled, Some(f3));
        assert_eq!(slept_ms, 2 * RECHECK_POLL_DELAY_MS);
    }
}
