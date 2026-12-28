//! Clean-room pure-Rust port of Freefall's benchmark suite:
//!
//! - `scripts/bench_gate.py` (plus `capture/gate.py` `ChangeGate`): synthetic
//!   1280×800 mail-window frame pairs, verdict scoring, steady-state check timing,
//!   and deterministic 4 fps change-detection simulation.
//! - `scripts/bench_speed.py`: wire framing (`>BdI`), scenario catalog, simulated
//!   `BenchFixture` app (state machine, AX table, RGB rendering), card-streaming
//!   consistency checks, prompt-cache/image-dedup stats (SHA-1 truncated IDs),
//!   audio RMS/noise/fan generators, session-log step breakdown (`loop_steps`),
//!   and markdown summary tables.
//! - `scripts/bench_wait.py`: all 20 act-or-wait screen timelines driven directly
//!   through [`crate::ff_settle::ActOrWait`], [`crate::ff_settle::LocalJudge`],
//!   [`crate::ff_settle::DecisionJudge`], [`crate::ff_settle::VirtualClock`], and
//!   [`crate::ff_settle::VirtualRing`] across `fixed`, `local`, `decision`, and
//!   `hybrid` strategies.
//! - `scripts/latency_bench.py`: release-gate baseline validation, per-part
//!   specifications, summary aggregation, ABBA alternate-round noise verdict,
//!   and markdown comparison tables.
//!
//! Zero external crates beyond `skystrike-core`'s existing dependencies (`serde`,
//! `thiserror`, and `std`). No screen capture, no microphone, no network, no
//! subprocess execution, and no model calls.

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::ff_settle::{
    ActOrWait, ChangedRect, DecisionJudge, ElementTable, LocalJudge, MAX_EARLY_WAITS,
    PredicateAnswer, Rect, SETTLE_EXTRA_S, SettleClock, SettleElement, SettleFrame, StepEndReason,
    VirtualClock, VirtualRing, WAIT_THRESHOLD, WaitDecider, WaitQuestion, WaitQuestionKind,
    early_wait_rule, settle_rule, wait_line_rule, wait_questions, wait_reason,
};

// ===========================================================================
// Shared helpers: rounding, percentiles, deterministic PRNG, intervals, SHA-1
// ===========================================================================

/// Rounds `value` to `decimals` decimal places.
pub fn round_to(value: f64, decimals: u32) -> f64 {
    let factor = 10_f64.powi(decimals as i32);
    (value * factor).round() / factor
}

fn collect_sorted_finite(xs: &[f64]) -> Vec<f64> {
    let mut vals: Vec<f64> = xs.iter().copied().filter(|v| v.is_finite()).collect();
    vals.sort_by(f64::total_cmp);
    vals
}

fn pct_sorted(vals: &[f64], q: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let q = q.clamp(0.0, 1.0);
    let k = (vals.len() - 1) as f64 * q;
    let lo = k.floor() as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    Some(vals[lo] + (vals[hi] - vals[lo]) * (k - lo as f64))
}

/// Linear-interpolated percentile over finite values, or `None` when empty.
///
/// Mirrors `pct()` in `bench_gate.py`, `bench_speed.py`, and `latency_bench.py`.
pub fn pct(xs: &[f64], q: f64) -> Option<f64> {
    let vals = collect_sorted_finite(xs);
    pct_sorted(&vals, q)
}

/// Linear-interpolated percentile rounded to `decimals` decimal places.
pub fn pct_rounded(xs: &[f64], q: f64, decimals: u32) -> Option<f64> {
    pct(xs, q).map(|v| round_to(v, decimals))
}

/// `p50` / `p95` / `n` summary statistic.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PercentileStats {
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub n: usize,
}

impl PercentileStats {
    /// Computes `p50`, `p95`, and finite sample count, rounding to `decimals`.
    pub fn from_values(xs: &[f64], decimals: u32) -> Self {
        let vals = collect_sorted_finite(xs);
        Self {
            p50: pct_sorted(&vals, 0.5).map(|v| round_to(v, decimals)),
            p95: pct_sorted(&vals, 0.95).map(|v| round_to(v, decimals)),
            n: vals.len(),
        }
    }
}

/// Formats a millisecond value like `bench_gate.fmt`: `"-"` for `None`,
/// 2 decimals below 10 ms, rounded integer at or above 10 ms.
pub fn fmt_ms_gate(v: Option<f64>) -> String {
    match v {
        None => "-".to_string(),
        Some(x) if x < 10.0 => format!("{x:.2}"),
        Some(x) => format!("{x:.0}"),
    }
}

/// Formats a millisecond value like `latency_bench.fmt`: `"-"` for `None`,
/// 1 decimal when `|v| < 10`, rounded integer otherwise.
pub fn fmt_ms_latency(v: Option<f64>) -> String {
    match v {
        None => "-".to_string(),
        Some(x) if x.abs() < 10.0 => format!("{x:.1}"),
        Some(x) => format!("{x:.0}"),
    }
}

/// Formats `median / p90` like `bench_speed._mp`.
pub fn fmt_median_p90(xs: &[f64]) -> String {
    let vals = collect_sorted_finite(xs);
    let (Some(m), Some(p)) = (pct_sorted(&vals, 0.5), pct_sorted(&vals, 0.9)) else {
        return "-".to_string();
    };
    if m < 10.0 {
        format!("{m:.1} / {p:.1}")
    } else {
        format!("{m:.0} / {p:.0}")
    }
}

/// Total milliseconds covered by `(start_s, end_s)` spans, counting overlaps once.
///
/// Mirrors `bench_speed.merged_ms`.
pub fn merged_ms(spans: &[(f64, f64)]) -> f64 {
    let mut valid: Vec<(f64, f64)> = spans
        .iter()
        .copied()
        .filter(|&(a, b)| a.is_finite() && b.is_finite() && b > a)
        .collect();
    valid.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.total_cmp(&y.1)));

    let mut total = 0.0;
    let mut end: Option<f64> = None;
    for (a, b) in valid {
        match end {
            None => {
                total += b - a;
                end = Some(b);
            }
            Some(e) if a > e => {
                total += b - a;
                end = Some(b);
            }
            Some(e) if b > e => {
                total += b - e;
                end = Some(b);
            }
            Some(_) => {}
        }
    }
    total * 1000.0
}

/// Deterministic zero-dependency PRNG (`splitmix64`) with Box-Muller Gaussian.
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
    spare_gauss: Option<f64>,
}

impl SeededRng {
    /// Seeds a new generator.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_gauss: None,
        }
    }

    /// Next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Uniform `f64` in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Gaussian sample with given `mean` and `std_dev` (Box-Muller transform).
    pub fn gauss(&mut self, mean: f64, std_dev: f64) -> f64 {
        if let Some(z) = self.spare_gauss.take() {
            return mean + z * std_dev;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_gauss = Some(r * theta.sin());
        mean + (r * theta.cos()) * std_dev
    }
}

/// Pure-Rust SHA-1 (FIPS 180-4) returning the first 12 lowercase hex chars,
/// matching `bench_speed._image_ids` (`hashlib.sha1(data).hexdigest()[:12]`).
pub fn sha1_hex12(data: &[u8]) -> String {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0_u32; 80];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1_u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    format!("{h0:08x}{:04x}", h1 >> 16)
}

// ===========================================================================
// Minimal pure-Rust RGB canvas & 5×7 bitmap font (replaces Pillow)
// ===========================================================================

/// Packed 24-bit RGB image buffer (row-major, `width * height * 3` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbFrame {
    /// Allocates a frame filled with `rgb`.
    pub fn filled(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let count = (width as usize) * (height as usize);
        let pixels = if rgb[0] == rgb[1] && rgb[1] == rgb[2] {
            vec![rgb[0]; count * 3]
        } else {
            rgb.as_slice().repeat(count)
        };
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Sets pixel `(x, y)` if within bounds.
    #[inline]
    pub fn put_pixel(&mut self, x: i32, y: i32, rgb: [u8; 3]) {
        if x < 0 || y < 0 {
            return;
        }
        let (x, y) = (x as u32, y as u32);
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        self.pixels[idx] = rgb[0];
        self.pixels[idx + 1] = rgb[1];
        self.pixels[idx + 2] = rgb[2];
    }

    /// Fills an inclusive rectangle `(x0, y0, x1, y1)` (clamped to bounds).
    pub fn fill_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, rgb: [u8; 3]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let max_x = x1.min(self.width - 1);
        let max_y = y1.min(self.height - 1);
        if x0 > max_x || y0 > max_y {
            return;
        }
        let stride = (self.width as usize) * 3;
        let x0_b = (x0 as usize) * 3;
        let x1_b = ((max_x as usize) + 1) * 3;
        let mono = rgb[0] == rgb[1] && rgb[1] == rgb[2];
        for y in y0..=max_y {
            let row = (y as usize) * stride;
            let slice = &mut self.pixels[row + x0_b..row + x1_b];
            if mono {
                slice.fill(rgb[0]);
            } else {
                for px in slice.as_chunks_mut::<3>().0 {
                    *px = rgb;
                }
            }
        }
    }

    /// Draws an axis-aligned rectangle outline with stroke thickness `width`.
    pub fn stroke_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, rgb: [u8; 3], width: u32) {
        let t = width.max(1);
        for i in 0..t {
            let ix0 = x0.saturating_add(i);
            let iy0 = y0.saturating_add(i);
            let ix1 = x1.saturating_sub(i);
            let iy1 = y1.saturating_sub(i);
            if ix0 > ix1 || iy0 > iy1 {
                break;
            }
            self.fill_rect(ix0, iy0, ix1, iy0, rgb);
            self.fill_rect(ix0, iy1, ix1, iy1, rgb);
            self.fill_rect(ix0, iy0, ix0, iy1, rgb);
            self.fill_rect(ix1, iy0, ix1, iy1, rgb);
        }
    }

    /// Draws a Bresenham line segment with optional square brush thickness.
    pub fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3], width: i32) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        let r = (width.max(1) - 1) / 2;
        loop {
            for oy in -r..=r {
                for ox in -r..=r {
                    self.put_pixel(x + ox, y + oy, rgb);
                }
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// Draws an elliptical arc inside `(x0, y0, x1, y1)` from `start_deg` to `end_deg`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_arc(
        &mut self,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        start_deg: f64,
        end_deg: f64,
        rgb: [u8; 3],
        width: u32,
    ) {
        let cx = (x0 as f64 + x1 as f64) * 0.5;
        let cy = (y0 as f64 + y1 as f64) * 0.5;
        let rx = ((x1 as f64 - x0 as f64) * 0.5).max(1.0);
        let ry = ((y1 as f64 - y0 as f64) * 0.5).max(1.0);
        let half_w = (width.max(1) as f64 - 1.0) * 0.5;
        let r_lim = half_w.ceil() as i32;
        let steps =
            ((rx.max(ry) * (end_deg - start_deg).abs().to_radians()).ceil() as usize * 3).max(64);
        for i in 0..=steps {
            let deg = start_deg + (end_deg - start_deg) * (i as f64 / steps as f64);
            let (sin_r, cos_r) = deg.to_radians().sin_cos();
            for dr in -r_lim..=r_lim {
                let rr_x = (rx + dr as f64).max(0.0);
                let rr_y = (ry + dr as f64).max(0.0);
                let px = (cx + rr_x * cos_r).round() as i32;
                let py = (cy + rr_y * sin_r).round() as i32;
                self.put_pixel(px, py, rgb);
            }
        }
    }

    /// Renders ASCII text using a crisp built-in 5×7 glyph renderer (6 px advance).
    pub fn draw_text(&mut self, x: u32, y: u32, text: &str, rgb: [u8; 3]) {
        let mut cx = x as i32;
        let cy = y as i32;
        for ch in text.chars() {
            let glyph = ascii_glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5_u8 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.put_pixel(cx + i32::from(col), cy + row as i32, rgb);
                    }
                }
            }
            cx += 6;
        }
    }

    /// Converts RGB to 8-bit grayscale using ITU-R BT.601 luma weights
    /// matching Pillow's `Image.convert("L")`.
    pub fn to_luma(&self) -> Vec<u8> {
        self.pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|px| {
                let l = (px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114 + 500) / 1000;
                l.min(255) as u8
            })
            .collect()
    }
}

/// Deterministic 5×7 bitmap glyphs for benchmark UI labels.
///
/// Printable ASCII characters that have bespoke glyphs render as crisp letters
/// and digits; any other non-space printable character hashes deterministically
/// into a distinct 5×7 pattern so label differences are always visually distinct.
fn ascii_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0; 7],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        'A' | 'a' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'E' | 'e' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' | 'f' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'I' | 'i' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' | 'j' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'M' | 'm' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'S' | 's' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' | 't' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'V' | 'v' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'X' | 'x' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        ':' => [
            0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000,
        ],
        _ => {
            let mut h = ch as u32;
            let mut out = [0_u8; 7];
            for row in &mut out {
                h = h.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *row = ((h >> 16) as u8 & 0b11111) | 0b00100;
            }
            out
        }
    }
}

// ===========================================================================
// 1. Change-gate benchmark (scripts/bench_gate.py + capture/gate.py)
// ===========================================================================

/// Standard benchmark canvas width (`bench_gate.py`).
pub const GATE_W: u32 = 1280;
/// Standard benchmark canvas height (`bench_gate.py`).
pub const GATE_H: u32 = 800;
/// Timeout cap (seconds) when waiting for a changed frame (`bench_gate.py`).
pub const GATE_CAP_S: f64 = 2.5;
/// Thumbnail dimensions for global mean-abs diff (`capture/gate.py`).
pub const GATE_THUMB_W: usize = 96;
pub const GATE_THUMB_H: usize = 60;
/// Cell reduction edge length in pixels (`capture/gate.py`).
pub const GATE_CELL: usize = 4;
/// Per-cell threshold multiplier (`capture/gate.py`).
pub const GATE_LOCAL_PER_THRESHOLD: f64 = 4.0;
/// Maximum bounding-box width/height classified as a blinking text caret.
pub const GATE_CARET_W: u32 = 4;
pub const GATE_CARET_H: u32 = 48;

/// Known release dev-commit mapping shared by `bench_gate.py` and `latency_bench.py`.
pub const FREEFALL_RELEASES: &[(&str, &str)] =
    &[("v0.3.1", "c1aa77411d52274ff4480726682ba4e5be69cb35")];

/// Outcome of a single [`ChangeGate::check`] call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateCheckResult {
    pub keep: bool,
    pub changed: bool,
    pub score: f64,
    pub rect: Option<[u32; 4]>,
}

/// Clean-room pure-Rust port of `freefall.capture.gate.ChangeGate`.
#[derive(Debug, Clone)]
pub struct ChangeGate {
    pub threshold: f64,
    pub heartbeat_s: f64,
    last_thumb: Option<Vec<u8>>,
    last_kept_t: Option<f64>,
    last_size: Option<(u32, u32)>,
    last_gray: Option<Vec<u8>>,
    last_cells: Option<Vec<u8>>,
    /// Changed region `[x, y, w, h]` of the most recent check, or `None` if unchanged.
    pub rect: Option<[u32; 4]>,
}

impl Default for ChangeGate {
    fn default() -> Self {
        Self::new(1.5, 2.0)
    }
}

impl ChangeGate {
    /// Creates a gate with global thumbnail threshold and heartbeat interval (seconds).
    pub fn new(threshold: f64, heartbeat_s: f64) -> Self {
        Self {
            threshold,
            heartbeat_s,
            last_thumb: None,
            last_kept_t: None,
            last_size: None,
            last_gray: None,
            last_cells: None,
            rect: None,
        }
    }

    /// Evaluates `frame` at session time `t`.
    pub fn check(&mut self, frame: &RgbFrame, t: f64) -> GateCheckResult {
        let gray = frame.to_luma();
        let w = frame.width;
        let h = frame.height;
        let same_size = self.last_size == Some((w, h));
        let mut th: Option<Vec<u8>> = None;
        let mut cells: Option<Vec<u8>> = None;
        let mut rect: Option<[u32; 4]> = None;
        let score: f64;
        let mut changed: bool;

        if same_size && self.threshold > 0.0 && self.last_gray.as_deref() == Some(gray.as_slice()) {
            score = 0.0;
            changed = false;
        } else {
            let new_th =
                resize_luma_bilinear(&gray, w as usize, h as usize, GATE_THUMB_W, GATE_THUMB_H);
            score = luma_mean_abs_diff(self.last_thumb.as_deref(), &new_th);
            changed = score >= self.threshold || !same_size;
            let local = GATE_LOCAL_PER_THRESHOLD * self.threshold;
            if changed {
                let full = [0, 0, w, h];
                if !same_size {
                    rect = Some(full);
                } else if let Some(prev) = self.last_gray.as_deref() {
                    rect =
                        moved_rect_luma(prev, &gray, w as usize, h as usize, local).or_else(|| {
                            if prev == gray.as_slice() {
                                None
                            } else {
                                Some(full)
                            }
                        });
                }
            } else if same_size {
                if self.last_cells.is_none()
                    && let Some(prev) = self.last_gray.as_deref()
                {
                    self.last_cells =
                        Some(reduce_cells_mean(prev, w as usize, h as usize, GATE_CELL));
                }
                let new_cells = reduce_cells_mean(&gray, w as usize, h as usize, GATE_CELL);
                let max_cell_diff = self
                    .last_cells
                    .as_deref()
                    .map_or(0, |prev| max_abs_diff(prev, &new_cells));
                if (max_cell_diff as f64) > local {
                    let r = self.last_gray.as_deref().and_then(|prev| {
                        moved_rect_luma(prev, &gray, w as usize, h as usize, local)
                    });
                    let is_caret = r.is_some_and(|b| b[2] <= GATE_CARET_W && b[3] <= GATE_CARET_H);
                    changed = !is_caret;
                    rect = r;
                }
                cells = Some(new_cells);
            }
            th = Some(new_th);
        }

        let heartbeat = self
            .last_kept_t
            .is_none_or(|prev_t| (t - prev_t) >= self.heartbeat_s);
        let keep = changed || heartbeat;
        if keep {
            if let Some(new_th) = th {
                self.last_thumb = Some(new_th);
                self.last_size = Some((w, h));
                self.last_gray = Some(gray);
                self.last_cells = cells;
            }
            self.last_kept_t = Some(t);
        }
        self.rect = if changed { rect } else { None };
        GateCheckResult {
            keep,
            changed,
            score,
            rect: self.rect,
        }
    }
}

fn resize_luma_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return vec![0; dw * dh];
    }
    let mut out = Vec::with_capacity(dw * dh);
    let x_scale = sw as f64 / dw as f64;
    let y_scale = sh as f64 / dh as f64;
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;
    let x_coords: Vec<(usize, usize, f64)> = (0..dw)
        .map(|dx| {
            let sx = ((dx as f64 + 0.5) * x_scale - 0.5).clamp(0.0, max_sx);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            (x0, x1, sx - x0 as f64)
        })
        .collect();
    for dy in 0..dh {
        let sy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f64;
        let row0 = &src[y0 * sw..(y0 + 1) * sw];
        let row1 = &src[y1 * sw..(y1 + 1) * sw];
        for &(x0, x1, fx) in &x_coords {
            let p00 = row0[x0] as f64;
            let p10 = row0[x1] as f64;
            let p01 = row1[x0] as f64;
            let p11 = row1[x1] as f64;
            let top = p00 + (p10 - p00) * fx;
            let bot = p01 + (p11 - p01) * fx;
            let val = top + (bot - top) * fy;
            out.push(val.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

fn luma_mean_abs_diff(a: Option<&[u8]>, b: &[u8]) -> f64 {
    let Some(a) = a else {
        return 255.0;
    };
    if a.is_empty() || a.len() != b.len() {
        return 255.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.len() as f64
}

fn reduce_cells_mean(src: &[u8], w: usize, h: usize, cell: usize) -> Vec<u8> {
    let cw = w.div_ceil(cell);
    let ch = h.div_ceil(cell);
    let mut out = Vec::with_capacity(cw * ch);
    if cell == 4 {
        let full_ch = h / 4;
        let full_cw = w / 4;
        for cy in 0..full_ch {
            let y0 = cy * 4;
            let r0 = &src[y0 * w..(y0 + 1) * w];
            let r1 = &src[(y0 + 1) * w..(y0 + 2) * w];
            let r2 = &src[(y0 + 2) * w..(y0 + 3) * w];
            let r3 = &src[(y0 + 3) * w..(y0 + 4) * w];
            for cx in 0..full_cw {
                let x = cx * 4;
                let s0 = u32::from(r0[x])
                    + u32::from(r0[x + 1])
                    + u32::from(r0[x + 2])
                    + u32::from(r0[x + 3]);
                let s1 = u32::from(r1[x])
                    + u32::from(r1[x + 1])
                    + u32::from(r1[x + 2])
                    + u32::from(r1[x + 3]);
                let s2 = u32::from(r2[x])
                    + u32::from(r2[x + 1])
                    + u32::from(r2[x + 2])
                    + u32::from(r2[x + 3]);
                let s3 = u32::from(r3[x])
                    + u32::from(r3[x + 1])
                    + u32::from(r3[x + 2])
                    + u32::from(r3[x + 3]);
                out.push(((s0 + s1 + s2 + s3) >> 4) as u8);
            }
            if full_cw < cw {
                let x0 = full_cw * 4;
                let count = ((w - x0) * 4) as u32;
                let mut sum = 0_u32;
                for r in [r0, r1, r2, r3] {
                    for &v in &r[x0..w] {
                        sum += u32::from(v);
                    }
                }
                out.push((sum / count.max(1)) as u8);
            }
        }
        if full_ch < ch {
            let y0 = full_ch * 4;
            let rows = h - y0;
            for cx in 0..cw {
                let x0 = cx * 4;
                let x1 = (x0 + 4).min(w);
                let count = (rows * (x1 - x0)) as u32;
                let mut sum = 0_u32;
                for y in y0..h {
                    for &v in &src[y * w + x0..y * w + x1] {
                        sum += u32::from(v);
                    }
                }
                out.push((sum / count.max(1)) as u8);
            }
        }
        return out;
    }
    for cy in 0..ch {
        let y0 = cy * cell;
        let y1 = (y0 + cell).min(h);
        for cx in 0..cw {
            let x0 = cx * cell;
            let x1 = (x0 + cell).min(w);
            let count = ((y1 - y0) * (x1 - x0)) as u32;
            let mut sum = 0_u32;
            for y in y0..y1 {
                for &v in &src[y * w + x0..y * w + x1] {
                    sum += u32::from(v);
                }
            }
            out.push((sum / count.max(1)) as u8);
        }
    }
    out
}

fn max_abs_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn moved_rect_luma(a: &[u8], b: &[u8], w: usize, h: usize, level: f64) -> Option<[u32; 4]> {
    if a.len() != b.len() || a.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    if level.is_nan() || level >= 255.0 {
        return None;
    }
    if level < 0.0 {
        return Some([0, 0, w as u32, h as u32]);
    }
    let thresh = level.floor() as u8;
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0_usize;
    let mut max_y = 0_usize;
    let mut any = false;
    for y in 0..h {
        let row = y * w;
        let ra = &a[row..row + w];
        let rb = &b[row..row + w];
        if ra == rb {
            continue;
        }
        let mut row_any = false;
        for (x, (&pa, &pb)) in ra.iter().zip(rb.iter()).enumerate() {
            if pa.abs_diff(pb) > thresh {
                row_any = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
        if row_any {
            if !any {
                min_y = y;
                any = true;
            }
            max_y = y;
        }
    }
    if !any {
        return None;
    }
    Some([
        min_x as u32,
        min_y as u32,
        (max_x - min_x + 1) as u32,
        (max_y - min_y + 1) as u32,
    ])
}

/// One labeled synthetic frame pair for `bench_gate`.
#[derive(Debug, Clone)]
pub struct GatePair {
    pub name: &'static str,
    pub before: RgbFrame,
    pub after: RgbFrame,
    /// `Some(true)` = must report change, `Some(false)` = must not, `None` = unscored.
    pub want: Option<bool>,
}

fn draw_mail_ui(query: &str, label: &str, extra: impl FnOnce(&mut RgbFrame)) -> RgbFrame {
    let mut im = RgbFrame::filled(GATE_W, GATE_H, [246, 246, 246]);
    im.fill_rect(0, 0, GATE_W - 1, 52, [232, 232, 236]);
    im.draw_text(20, 18, "File  Edit  View  Window  Help", [20, 20, 20]);
    im.fill_rect(0, 52, 240, GATE_H - 1, [238, 238, 242]);
    for (i, name) in ["Inbox", "Drafts", "Sent", "Archive", "Trash"]
        .iter()
        .enumerate()
    {
        im.draw_text(24, 80 + 28 * i as u32, name, [30, 30, 30]);
    }
    im.fill_rect(280, 80, 900, 112, [255, 255, 255]);
    im.stroke_rect(280, 80, 900, 112, [180, 180, 180], 1);
    im.draw_text(290, 90, query, [0, 0, 0]);
    im.draw_text(280, 130, label, [80, 80, 80]);
    for i in 0..12_u32 {
        let y = 160 + 44 * i;
        let fill = if i % 2 == 1 {
            [255, 255, 255]
        } else {
            [250, 250, 252]
        };
        im.fill_rect(280, y, 1240, y + 40, fill);
        let line = format!("Message {}: quarterly report draft and notes", i + 1);
        im.draw_text(292, y + 14, &line, [40, 40, 40]);
    }
    extra(&mut im);
    im
}

/// Builds all 9 labeled 1280×800 mail-window frame pairs from `bench_gate.frames`.
pub fn build_gate_frames() -> Vec<GatePair> {
    let caret = |x: u32| move |im: &mut RgbFrame| im.fill_rect(x, 88, x + 1, 104, [0, 0, 0]);
    let spinner = |angle: f64| {
        move |im: &mut RgbFrame| {
            im.draw_arc(1200, 16, 1220, 36, angle, angle + 270.0, [90, 90, 90], 3);
        }
    };
    let toast = |im: &mut RgbFrame| {
        im.fill_rect(940, 700, 1260, 770, [40, 40, 46]);
        im.draw_text(960, 728, "Message archived", [255, 255, 255]);
    };
    let check = |im: &mut RgbFrame| {
        im.stroke_rect(250, 214, 264, 228, [60, 60, 60], 1);
        im.draw_line(252, 221, 257, 226, [20, 120, 255], 2);
        im.draw_line(257, 226, 263, 216, [20, 120, 255], 2);
    };

    let base = draw_mail_ui("Jev", "3 items", |_| {});
    let typed = draw_mail_ui("Jevx", "3 items", |_| {});
    fn with_extra(src: &RgbFrame, f: impl FnOnce(&mut RgbFrame)) -> RgbFrame {
        let mut im = src.clone();
        f(&mut im);
        im
    }

    vec![
        GatePair {
            name: "same frame",
            before: base.clone(),
            after: base.clone(),
            want: Some(false),
        },
        GatePair {
            name: "typed one character",
            before: base.clone(),
            after: typed.clone(),
            want: Some(true),
        },
        GatePair {
            name: "typed, caret moved",
            before: with_extra(&base, caret(308)),
            after: with_extra(&typed, caret(314)),
            want: Some(true),
        },
        GatePair {
            name: "label update",
            before: base.clone(),
            after: draw_mail_ui("Jev", "4 items", |_| {}),
            want: Some(true),
        },
        GatePair {
            name: "checkbox ticked",
            before: base.clone(),
            after: with_extra(&base, check),
            want: Some(true),
        },
        GatePair {
            name: "toast",
            before: base.clone(),
            after: with_extra(&base, toast),
            want: Some(true),
        },
        GatePair {
            name: "new page",
            before: base.clone(),
            after: RgbFrame::filled(GATE_W, GATE_H, [30, 30, 34]),
            want: Some(true),
        },
        GatePair {
            name: "caret blink",
            before: base.clone(),
            after: with_extra(&base, caret(308)),
            want: Some(false),
        },
        GatePair {
            name: "spinner step",
            before: with_extra(&base, spinner(0.0)),
            after: with_extra(&base, spinner(45.0)),
            want: None,
        },
    ]
}

/// Verdict record for a single labeled frame pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdict {
    pub changed: bool,
    pub score: f64,
    pub want: Option<bool>,
    pub rect: Option<[u32; 4]>,
}

/// Aggregate verdict report across all frame pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateVerdictsReport {
    pub pairs: BTreeMap<String, GateVerdict>,
    pub wrong: usize,
    pub scored: usize,
}

/// Steady-state `ChangeGate::check` timing report (ms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateCheckMsReport {
    pub idle: PercentileStats,
    pub small_change: PercentileStats,
    pub broad_change: PercentileStats,
}

/// Per-change simulated capturer detection latency report (ms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateChangedPairReport {
    pub new_pixels_ms: PercentileStats,
    pub changed_frame_ms: PercentileStats,
    pub changed_within_cap_ok: usize,
    pub changed_within_cap_total: usize,
}

/// Full simulated capturer latency report across scored positive pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateChangedReport {
    pub per_pair: BTreeMap<String, GateChangedPairReport>,
    pub all_miss_as_cap: PercentileStats,
}

/// Combined output of `bench_gate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateBenchReport {
    pub verdicts: GateVerdictsReport,
    pub check_ms: GateCheckMsReport,
    pub changed: GateChangedReport,
}

/// Evaluates [`ChangeGate`] verdicts on every pair in `pairs`.
pub fn eval_gate_verdicts(pairs: &[GatePair]) -> GateVerdictsReport {
    let mut out = BTreeMap::new();
    let mut wrong = 0_usize;
    let mut scored = 0_usize;
    for pair in pairs {
        let mut g = ChangeGate::default();
        g.check(&pair.before, 0.0);
        let res = g.check(&pair.after, 0.5);
        if let Some(want) = pair.want {
            scored += 1;
            if res.changed != want {
                wrong += 1;
            }
        }
        out.insert(
            pair.name.to_string(),
            GateVerdict {
                changed: res.changed,
                score: round_to(res.score, 3),
                want: pair.want,
                rect: res.rect,
            },
        );
    }
    GateVerdictsReport {
        pairs: out,
        wrong,
        scored,
    }
}

/// Times steady-state `ChangeGate::check` on idle, small-change, and broad-change sequences.
pub fn eval_gate_check_ms(pairs: &[GatePair], iterations: usize) -> GateCheckMsReport {
    let typed = pairs
        .iter()
        .find(|p| p.name == "typed one character")
        .expect("typed one character pair missing");
    let page = pairs
        .iter()
        .find(|p| p.name == "new page")
        .expect("new page pair missing");
    let a = &typed.before;
    let small = &typed.after;
    let broad = &page.after;

    let bench_seq = |seq: &[&RgbFrame]| -> PercentileStats {
        let mut g = ChangeGate::default();
        g.check(seq[0], 0.0);
        let mut xs = Vec::with_capacity(seq.len().saturating_sub(1));
        for (i, &img) in seq.iter().enumerate().skip(1) {
            let t0 = Instant::now();
            let _ = g.check(img, 0.01 * i as f64);
            xs.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        PercentileStats::from_values(&xs, 2)
    };

    let idle_seq: Vec<&RgbFrame> = vec![a; iterations + 1];
    let small_seq: Vec<&RgbFrame> = (0..=iterations)
        .map(|i| if i % 2 == 0 { a } else { small })
        .collect();
    let broad_seq: Vec<&RgbFrame> = (0..=iterations)
        .map(|i| if i % 2 == 0 { a } else { broad })
        .collect();

    GateCheckMsReport {
        idle: bench_seq(&idle_seq),
        small_change: bench_seq(&small_seq),
        broad_change: bench_seq(&broad_seq),
    }
}

/// Deterministic virtual-clock simulation of `bench_gate._one` over a `fps` capturer loop.
pub fn simulate_gate_changed(
    pairs: &[GatePair],
    runs: usize,
    seed: u64,
    fps: f64,
    threshold: f64,
    heartbeat_s: f64,
) -> GateChangedReport {
    let period = 1.0 / fps.max(0.1);
    let mut rng = SeededRng::new(seed);
    let mut per_pair = BTreeMap::new();
    let mut every = Vec::new();

    for pair in pairs {
        if pair.want != Some(true) || pair.name == "new page" {
            continue;
        }
        let mut new_pixels = Vec::with_capacity(runs);
        let mut changed_ms = Vec::with_capacity(runs);
        for _ in 0..runs {
            let mut gate = ChangeGate::new(threshold, heartbeat_s);
            let mut t = 0.0;
            // Warm up on `before` frames for 0.6 s.
            while t < 0.6 {
                gate.check(&pair.before, t);
                t += period;
            }
            let switch_t = t - rng.uniform(0.0, period);
            let end_t = switch_t + GATE_CAP_S;
            let mut px: Option<f64> = None;
            let mut ch: Option<f64> = None;
            while t <= end_t + 1e-9 {
                let res = gate.check(&pair.after, t);
                if res.keep && t > switch_t {
                    let dt_ms = (t - switch_t) * 1000.0;
                    if px.is_none() {
                        px = Some(dt_ms);
                    }
                    if res.changed {
                        ch = Some(dt_ms);
                        break;
                    }
                }
                t += period;
            }
            if let Some(p) = px {
                new_pixels.push(p);
            }
            if let Some(c) = ch {
                changed_ms.push(c);
                every.push(c);
            } else {
                every.push(GATE_CAP_S * 1000.0);
            }
        }
        per_pair.insert(
            pair.name.to_string(),
            GateChangedPairReport {
                new_pixels_ms: PercentileStats::from_values(&new_pixels, 2),
                changed_frame_ms: PercentileStats::from_values(&changed_ms, 2),
                changed_within_cap_ok: changed_ms.len(),
                changed_within_cap_total: runs,
            },
        );
    }

    GateChangedReport {
        per_pair,
        all_miss_as_cap: PercentileStats::from_values(&every, 2),
    }
}

/// Formats a [`GateBenchReport`] matching `bench_gate.report`.
pub fn format_gate_report(name: &str, report: &GateBenchReport) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "{name}: wrong verdicts {}/{}",
        report.verdicts.wrong, report.verdicts.scored
    ));
    for (pair, v) in &report.verdicts.pairs {
        let mark = match v.want {
            Some(w) if w != v.changed => "  WRONG",
            _ => "",
        };
        let rect = v.rect.map_or_else(String::new, |r| format!(" rect={r:?}"));
        lines.push(format!(
            "  {pair:<20} changed={:<5} score={:.3}{rect}{mark}",
            v.changed, v.score
        ));
    }
    lines.push(format!(
        "  check ms: idle {} / {}; small change {} / {}; broad change {} / {}",
        fmt_ms_gate(report.check_ms.idle.p50),
        fmt_ms_gate(report.check_ms.idle.p95),
        fmt_ms_gate(report.check_ms.small_change.p50),
        fmt_ms_gate(report.check_ms.small_change.p95),
        fmt_ms_gate(report.check_ms.broad_change.p50),
        fmt_ms_gate(report.check_ms.broad_change.p95),
    ));
    lines.push(
        "  | change | new pixels p50 | p95 | changed frame p50 | p95 | changed within 2.5 s |"
            .to_string(),
    );
    lines.push("  |---|---:|---:|---:|---:|---:|".to_string());
    for (pair, x) in &report.changed.per_pair {
        lines.push(format!(
            "  | {pair} | {} | {} | {} | {} | {}/{} |",
            fmt_ms_gate(x.new_pixels_ms.p50),
            fmt_ms_gate(x.new_pixels_ms.p95),
            fmt_ms_gate(x.changed_frame_ms.p50),
            fmt_ms_gate(x.changed_frame_ms.p95),
            x.changed_within_cap_ok,
            x.changed_within_cap_total
        ));
    }
    lines.push(format!(
        "  changed frame, all changes (a miss counts as {:.0}): {} / {} ms",
        GATE_CAP_S * 1000.0,
        fmt_ms_gate(report.changed.all_miss_as_cap.p50),
        fmt_ms_gate(report.changed.all_miss_as_cap.p95)
    ));
    lines.join("\n")
}

// ===========================================================================
// 2. Speed benchmark (scripts/bench_speed.py)
// ===========================================================================

/// Wire PCM sample rate (`bench_speed.RATE`).
pub const SPEED_RATE: u32 = 24_000;
/// Client default audio chunk duration in seconds (`bench_speed.CHUNK_S`).
pub const SPEED_CHUNK_S: f64 = 0.04;
/// Simulated FixtureApp frame width/height (`bench_speed.W`, `H`).
pub const SPEED_W: u32 = 872;
pub const SPEED_H: u32 = 576;
/// Animated banner area for `--busy-screen` (`x0, y0, x1, y1`).
pub const SPEED_BANNER: [u32; 4] = [0, SPEED_H - 96, SPEED_W, SPEED_H];
/// Search text field rectangle (`x0, y0, x1, y1`).
pub const SPEED_FIELD: [u32; 4] = [40, 120, 652, 168];
/// Search button rectangle (`x0, y0, x1, y1`).
pub const SPEED_BUTTON: [u32; 4] = [668, 120, 800, 168];
/// Search result link rectangles (`--loop` full fixture).
pub const SPEED_RESULTS: [[u32; 4]; 3] = [
    [40, 250, 400, 270],
    [40, 276, 400, 296],
    [40, 302, 400, 322],
];
/// Opened-item label rectangle (`--loop` full fixture).
pub const SPEED_OPENED: [u32; 4] = [40, 340, 400, 356];
/// Inline Actions button rectangle (`--loop` full fixture).
pub const SPEED_ACTIONS: [u32; 4] = [668, 400, 800, 440];
/// Actions menu item rectangles: Rename, Archive (`--loop` full fixture).
pub const SPEED_MENU: [[u32; 4]; 2] = [[676, 336, 792, 358], [676, 362, 792, 384]];
/// Maximum control-socket path byte length (`bench_speed.SOCKET_PATH_MAX`).
pub const SPEED_SOCKET_PATH_MAX: usize = 103;
/// Environment variable prefixes stripped during benchmark isolation.
pub const SPEED_ISOLATED_PREFIXES: &[&str] = &["FREEFALL_"];
/// Action verbs counted toward `action_ms` (`bench_speed.ACTS`).
pub const SPEED_ACTS: &[&str] = &[
    "click", "double", "right", "type", "press", "scroll", "drag", "focus", "open", "hold",
    "release", "key",
];

/// Binary wire header matching Python `struct.Struct(">BdI")` (13 bytes big-endian).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeedWireHeader {
    pub kind: u8,
    pub ts_s: f64,
    pub seq: u32,
}

impl SpeedWireHeader {
    /// Encodes header into 13 big-endian bytes.
    pub fn pack(self) -> [u8; 13] {
        let mut buf = [0_u8; 13];
        buf[0] = self.kind;
        buf[1..9].copy_from_slice(&self.ts_s.to_be_bytes());
        buf[9..13].copy_from_slice(&self.seq.to_be_bytes());
        buf
    }

    /// Decodes header from 13 big-endian bytes.
    pub fn unpack(buf: &[u8; 13]) -> Self {
        let mut ts = [0_u8; 8];
        let mut seq = [0_u8; 4];
        ts.copy_from_slice(&buf[1..9]);
        seq.copy_from_slice(&buf[9..13]);
        Self {
            kind: buf[0],
            ts_s: f64::from_be_bytes(ts),
            seq: u32::from_be_bytes(seq),
        }
    }
}

/// One scripted speed-benchmark scenario (`bench_speed.Scenario`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeedScenario {
    pub name: &'static str,
    pub transcript: &'static str,
    pub script: &'static str,
    pub expect: &'static str,
    pub audio: Option<&'static str>,
}

/// Core 5 scenarios (`bench_speed.SCENARIOS`).
pub fn core_speed_scenarios() -> Vec<SpeedScenario> {
    let click_x = (SPEED_BUTTON[0] + SPEED_BUTTON[2]) / 2;
    let click_y = (SPEED_BUTTON[1] + SPEED_BUTTON[3]) / 2;
    let click_script: &'static str = match (click_x, click_y) {
        (734, 144) => "click 734 144\n---\ndone \"clicked Search\"\n",
        _ => unreachable!(),
    };
    vec![
        SpeedScenario {
            name: "search",
            transcript: "Type Jev into the search field, then press the Search button.",
            script: "type #1 \"Jev\"\npress #2\n---\ndone \"searched for Jev\"\n",
            expect: "search",
            audio: None,
        },
        SpeedScenario {
            name: "answer",
            transcript: "What does the result label say?",
            script: "say \"It says No search yet.\"\ndone \"answered\"\n",
            expect: "answer",
            audio: None,
        },
        SpeedScenario {
            name: "scroll",
            transcript: "Scroll down.",
            script: "done \"nothing to do\"\n",
            expect: "scroll",
            audio: None,
        },
        SpeedScenario {
            name: "find",
            transcript: "Open the find bar.",
            script: "press cmd+f\n---\ndone \"find bar open\"\n",
            expect: "find",
            audio: None,
        },
        SpeedScenario {
            name: "click",
            transcript: "Click the Search button.",
            script: click_script,
            expect: "click",
            audio: None,
        },
    ]
}

/// Three fixed `--loop` scenarios (`bench_speed.LOOP_SCENARIOS`).
pub fn loop_speed_scenarios() -> Vec<SpeedScenario> {
    vec![
        SpeedScenario {
            name: "loop-search",
            transcript: "Type Jev into the search field, then press the Search button.",
            script: "type #1 \"Jev\"\npress #2\n---\ndone \"searched for Jev\"\n",
            expect: "search",
            audio: Some("search"),
        },
        SpeedScenario {
            name: "loop-open",
            transcript: "Search for Jev, then open the second result.",
            script: "type #1 \"Jev\"\npress #2\n---\npress #5\n---\ndone \"opened the second result\"\n",
            expect: "open",
            audio: Some("search"),
        },
        SpeedScenario {
            name: "loop-menu",
            transcript: "Open the Actions menu and choose Archive.",
            script: "press #8\n---\npress #10\n---\ndone \"archived from the menu\"\n",
            expect: "menu",
            audio: Some("click"),
        },
    ]
}

/// Extra loop diagnostics (`bench_speed.LOOP_EXTRA`).
pub fn loop_extra_scenarios() -> Vec<SpeedScenario> {
    vec![
        SpeedScenario {
            name: "loop-fail",
            transcript: "Open the Reports folder, then search for Jev in it.",
            script: "type #1 \"Jev\"\nopen \"Reports\"\n",
            expect: "never",
            audio: Some("search"),
        },
        SpeedScenario {
            name: "loop-split",
            transcript: "Type Jev into the search field, then press the Search button.",
            script: "type #1 \"Jev\"\n---\npress #2\n---\ndone \"searched for Jev\"\n",
            expect: "search",
            audio: Some("search"),
        },
        SpeedScenario {
            name: "loop-vary",
            transcript: "Open the Reports folder, then search for Jev in it.",
            script: concat!(
                "type #1 \"Jev\"\nopen \"Reports\"\n---\n",
                "type #1 \" Reports\"\nopen \"Reports folder\"\n---\n",
                "type #1 \" in Reports\"\nopen \"Documents\"\n"
            ),
            expect: "never",
            audio: Some("search"),
        },
        SpeedScenario {
            name: "loop-cycle",
            transcript: "Open the Reports folder, then search for Jev in it.",
            script: concat!(
                "press #3\n---\npress #7\n---\npress #3\n---\npress #7\n---\n",
                "press #3\n---\npress #7\n---\npress #3\n---\npress #7\n"
            ),
            expect: "never",
            audio: Some("search"),
        },
    ]
}

/// Long-answer extra scenario (`bench_speed.ANSWER_EXTRA`).
pub fn answer_extra_scenarios() -> Vec<SpeedScenario> {
    vec![SpeedScenario {
        name: "answer-long",
        transcript: "What does the result label say?",
        script: concat!(
            "say \"The result label under the search field says No search yet. ",
            "Nothing has been searched in this window so far, so there are no results to show. ",
            "Type a name into the search field and press the Search button, and the label will ",
            "list what was found.\"\ndone \"answered\"\n"
        ),
        expect: "answer",
        audio: Some("answer"),
    }]
}

/// Returns all 13 scenarios (`bench_speed.ALL_SCENARIOS`).
pub fn all_speed_scenarios() -> Vec<SpeedScenario> {
    let mut out = core_speed_scenarios();
    out.extend(loop_speed_scenarios());
    out.extend(loop_extra_scenarios());
    out.extend(answer_extra_scenarios());
    out
}

/// Returns `true` for scenarios in `LOOP_SCENARIOS ∪ LOOP_EXTRA`.
pub fn is_loopish_scenario(name: &str) -> bool {
    matches!(
        name,
        "loop-search"
            | "loop-open"
            | "loop-menu"
            | "loop-fail"
            | "loop-split"
            | "loop-vary"
            | "loop-cycle"
    )
}

/// Element entry emitted by [`BenchFixture::elements`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixtureAxElement {
    pub n: u32,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    pub id: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Simulated FixtureApp matching `bench_speed.BenchFixture`.
#[derive(Debug, Clone)]
pub struct BenchFixture {
    pub query: String,
    pub result: String,
    pub focused: bool,
    pub find_open: bool,
    pub scrolled: usize,
    pub busy: bool,
    pub tick: u32,
    pub full: bool,
    pub results: Vec<String>,
    pub opened: String,
    pub menu_open: bool,
    pub capture_ms: Vec<f64>,
    pub encode_ms: Vec<f64>,
}

impl BenchFixture {
    /// Creates a new simulated fixture (`full = true` enables results, opened label, and Actions menu).
    pub fn new(full: bool) -> Self {
        Self {
            query: String::new(),
            result: "No search yet".to_string(),
            focused: false,
            find_open: false,
            scrolled: 0,
            busy: false,
            tick: 0,
            full,
            results: Vec::new(),
            opened: "Nothing opened".to_string(),
            menu_open: false,
            capture_ms: Vec::new(),
            encode_ms: Vec::new(),
        }
    }

    /// Executes the Search action.
    pub fn search(&mut self) {
        if self.query.is_empty() {
            self.result = "Type something first".to_string();
        } else {
            self.result = format!("Results for {}", self.query);
        }
        if self.full {
            if self.query.is_empty() {
                self.results.clear();
            } else {
                self.results = (1..=3)
                    .map(|i| format!("{} result {i}", self.query))
                    .collect();
            }
            self.opened = "Nothing opened".to_string();
        }
    }

    /// Evaluates whether the simulated app reached the scenario's expected end state.
    pub fn goal(&self, expect: &str) -> bool {
        match expect {
            "search" => self.result == "Results for Jev",
            "open" => self.opened == "Opened Jev result 2",
            "menu" => self.opened == "Archive from the menu",
            "scroll" => self.scrolled > 0,
            "find" => self.find_open,
            "click" => self.result != "No search yet",
            "never" => false,
            _ => false,
        }
    }

    /// Applies one DSL command line; returns `true` when visible state changed.
    pub fn apply(&mut self, line: &str) -> bool {
        let mut parts = line.split_whitespace();
        let Some(p0) = parts.next() else {
            return false;
        };
        let p1 = parts.next();
        let p2 = parts.next();
        if p0 == "press" && matches!(p1, Some("cmd+f" | "ctrl+f")) {
            let changed = !self.find_open;
            self.find_open = true;
            return changed;
        }
        if p0 == "scroll" {
            self.scrolled += 1;
            return true;
        }
        let before = (
            self.query.clone(),
            self.result.clone(),
            self.focused,
            self.opened.clone(),
            self.menu_open,
        );
        if let Some(arg1) = p1.and_then(|s| s.strip_prefix('#')) {
            if let Ok(n) = arg1.parse::<usize>() {
                if matches!(p0, "press" | "focus" | "type") && n == 1 {
                    self.focused = true;
                }
                if p0 == "type"
                    && n == 1
                    && let Some(text) = split_n_rest(line, 2)
                {
                    self.query.push_str(text.trim().trim_matches('"'));
                }
                if p0 == "press" && n == 2 {
                    self.focused = false;
                    self.search();
                }
                if self.full && p0 == "press" {
                    if n >= 4 && n < 4 + self.results.len() {
                        self.opened = format!("Opened {}", self.results[n - 4]);
                    } else if n == 8 {
                        self.menu_open = !self.menu_open;
                    } else if matches!(n, 9 | 10) && self.menu_open {
                        let label = if n == 9 { "Rename" } else { "Archive" };
                        self.opened = format!("{label} from the menu");
                        self.menu_open = false;
                    }
                }
            }
        } else if p0 == "click"
            && let (Some(sx), Some(sy)) = (p1, p2)
        {
            if let (Ok(x), Ok(y)) = (sx.parse::<u32>(), sy.parse::<u32>()) {
                let inside = |r: [u32; 4]| x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];
                self.focused = inside(SPEED_FIELD);
                if inside(SPEED_BUTTON) {
                    self.search();
                }
            }
        } else if p0 == "type" && self.focused {
            if let Some(text) = split_n_rest(line, 1) {
                self.query.push_str(text.trim().trim_matches('"'));
            }
        } else if p0 == "press" && p1 == Some("return") && self.focused {
            self.search();
        }
        (
            self.query.as_str(),
            self.result.as_str(),
            self.focused,
            self.opened.as_str(),
            self.menu_open,
        ) != (
            before.0.as_str(),
            before.1.as_str(),
            before.2,
            before.3.as_str(),
            before.4,
        )
    }

    /// Returns the accessibility element table (`ax.elements`) for the current state.
    pub fn elements(&self) -> Vec<FixtureAxElement> {
        let mk = |n,
                  role: &str,
                  title: Option<&str>,
                  value: Option<&str>,
                  placeholder: Option<&str>,
                  id: &str,
                  r: [u32; 4]| {
            FixtureAxElement {
                n,
                role: role.to_string(),
                title: title.map(str::to_string),
                value: value.map(str::to_string),
                placeholder: placeholder.map(str::to_string),
                id: id.to_string(),
                x: r[0],
                y: r[1],
                w: r[2] - r[0],
                h: r[3] - r[1],
            }
        };
        let mut out = vec![
            mk(
                1,
                "AXTextField",
                None,
                if self.query.is_empty() {
                    None
                } else {
                    Some(self.query.as_str())
                },
                Some("Search"),
                "search-field",
                SPEED_FIELD,
            ),
            mk(
                2,
                "AXButton",
                Some("Search"),
                None,
                None,
                "search-button",
                SPEED_BUTTON,
            ),
            mk(
                3,
                "AXStaticText",
                None,
                Some(self.result.as_str()),
                None,
                "result-label",
                [40, 220, 400, 236],
            ),
        ];
        if self.full {
            for (i, (r, text)) in SPEED_RESULTS.iter().zip(self.results.iter()).enumerate() {
                out.push(FixtureAxElement {
                    n: 4 + i as u32,
                    role: "AXLink".to_string(),
                    title: Some(text.clone()),
                    value: None,
                    placeholder: None,
                    id: format!("result-{}", i + 1),
                    x: r[0],
                    y: r[1],
                    w: r[2] - r[0],
                    h: r[3] - r[1],
                });
            }
            out.push(mk(
                7,
                "AXStaticText",
                None,
                Some(self.opened.as_str()),
                None,
                "opened-label",
                SPEED_OPENED,
            ));
            out.push(mk(
                8,
                "AXButton",
                Some("Actions"),
                None,
                None,
                "actions-button",
                SPEED_ACTIONS,
            ));
            if self.menu_open {
                for (i, (r, label)) in SPEED_MENU.iter().zip(["Rename", "Archive"]).enumerate() {
                    out.push(FixtureAxElement {
                        n: 9 + i as u32,
                        role: "AXMenuItem".to_string(),
                        title: Some(label.to_string()),
                        value: None,
                        placeholder: None,
                        id: format!("menu-{}", label.to_ascii_lowercase()),
                        x: r[0],
                        y: r[1],
                        w: r[2] - r[0],
                        h: r[3] - r[1],
                    });
                }
            }
        }
        out
    }

    /// Renders the fixture's current UI onto an 872×576 RGB canvas.
    pub fn draw(&self) -> RgbFrame {
        let mut im = RgbFrame::filled(SPEED_W, SPEED_H, [236, 236, 236]);
        im.draw_text(40, 60, "Fixture", [0, 0, 0]);
        im.fill_rect(
            SPEED_FIELD[0],
            SPEED_FIELD[1],
            SPEED_FIELD[2],
            SPEED_FIELD[3],
            [255, 255, 255],
        );
        let outline = if self.focused {
            [60, 120, 255]
        } else {
            [180, 180, 180]
        };
        im.stroke_rect(
            SPEED_FIELD[0],
            SPEED_FIELD[1],
            SPEED_FIELD[2],
            SPEED_FIELD[3],
            outline,
            2,
        );
        let (field_text, field_color) = if self.query.is_empty() {
            ("Search", [150, 150, 150])
        } else {
            (self.query.as_str(), [0, 0, 0])
        };
        im.draw_text(
            SPEED_FIELD[0] + 8,
            SPEED_FIELD[1] + 16,
            field_text,
            field_color,
        );
        im.fill_rect(
            SPEED_BUTTON[0],
            SPEED_BUTTON[1],
            SPEED_BUTTON[2],
            SPEED_BUTTON[3],
            [60, 120, 255],
        );
        im.draw_text(
            SPEED_BUTTON[0] + 40,
            SPEED_BUTTON[1] + 16,
            "Search",
            [255, 255, 255],
        );
        im.draw_text(40, 220, &self.result, [0, 0, 0]);
        if self.scrolled > 0 {
            im.draw_text(40, 260, &format!("Scrolled {}", self.scrolled), [0, 0, 0]);
        }
        if self.busy {
            im.fill_rect(
                SPEED_BANNER[0],
                SPEED_BANNER[1],
                SPEED_BANNER[2] - 1,
                SPEED_BANNER[3] - 1,
                [30, 30, 40],
            );
            let bar_w = (self.tick.wrapping_mul(53)) % SPEED_W;
            if bar_w > 0 {
                im.fill_rect(
                    0,
                    SPEED_BANNER[1],
                    bar_w,
                    SPEED_BANNER[1] + 12,
                    [255, 170, 0],
                );
            }
            im.draw_text(
                24,
                SPEED_BANNER[1] + 40,
                &format!("LIVE {}", self.tick),
                [255, 255, 255],
            );
        }
        if self.full {
            for (r, text) in SPEED_RESULTS.iter().zip(self.results.iter()) {
                im.draw_text(r[0], r[1] + 4, text, [20, 80, 220]);
            }
            im.draw_text(SPEED_OPENED[0], SPEED_OPENED[1], &self.opened, [90, 90, 90]);
            im.fill_rect(
                SPEED_ACTIONS[0],
                SPEED_ACTIONS[1],
                SPEED_ACTIONS[2],
                SPEED_ACTIONS[3],
                [255, 255, 255],
            );
            im.stroke_rect(
                SPEED_ACTIONS[0],
                SPEED_ACTIONS[1],
                SPEED_ACTIONS[2],
                SPEED_ACTIONS[3],
                [180, 180, 180],
                1,
            );
            im.draw_text(
                SPEED_ACTIONS[0] + 36,
                SPEED_ACTIONS[1] + 14,
                "Actions",
                [0, 0, 0],
            );
            if self.menu_open {
                im.fill_rect(668, 330, 800, 392, [250, 250, 250]);
                im.stroke_rect(668, 330, 800, 392, [160, 160, 160], 1);
                for (r, label) in SPEED_MENU.iter().zip(["Rename", "Archive"]) {
                    im.draw_text(r[0] + 4, r[1] + 4, label, [0, 0, 0]);
                }
            }
        }
        im
    }
}

/// Mimics Python `line.split(" ", n)[n]` returning the remainder after `n` spaces.
fn split_n_rest(line: &str, n: usize) -> Option<&str> {
    let mut rest = line;
    for _ in 0..n {
        let idx = rest.find(' ')?;
        rest = &rest[idx + 1..];
    }
    Some(rest)
}

/// Returns the goal as the newest of `seqs` showed it when drawn, falling back
/// to the newest known frame in `shown` (`bench_speed.shown_goal`).
pub fn shown_goal(shown: &BTreeMap<u64, bool>, seqs: &[u64]) -> bool {
    if let Some(best) = seqs.iter().copied().filter(|s| shown.contains_key(s)).max() {
        return shown[&best];
    }
    shown.last_key_value().is_some_and(|(_, &v)| v)
}

/// One event delivered to the answer card (`bench_speed.card_consistent`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardEvent {
    Partial(String),
    Withdrawn,
    Whole(String),
}

/// Verifies every streamed partial run grows monotonically into the complete
/// `say` line that closes it, or is withdrawn before anything else appears.
pub fn card_consistent(card: &[CardEvent]) -> bool {
    let mut words: Option<&str> = None;
    for item in card {
        match item {
            CardEvent::Partial(text) => {
                if let Some(prev) = words
                    && !text.starts_with(prev)
                {
                    return false;
                }
                words = Some(text.as_str());
            }
            CardEvent::Withdrawn => {
                words = None;
            }
            CardEvent::Whole(text) => {
                if let Some(prev) = words
                    && !text.starts_with(prev)
                {
                    return false;
                }
                words = None;
            }
        }
    }
    words.is_none()
}

/// Who issued a recorded model call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCaller {
    Planner,
    Decider,
}

/// One provider call record (`bench_speed.MODEL_CALLS` entry).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCall {
    pub who: ModelCaller,
    pub text: String,
    #[serde(default)]
    pub system: String,
    pub images: Vec<String>,
    pub seqs: Vec<u64>,
}

/// Computes `(sha1_hex12[], seqs[])` for image payloads (`bench_speed._image_ids`).
pub fn image_ids(images: &[(u64, &[u8])]) -> (Vec<String>, Vec<u64>) {
    let hashes = images.iter().map(|&(_, bytes)| sha1_hex12(bytes)).collect();
    let seqs = images.iter().map(|&(seq, _)| seq).collect();
    (hashes, seqs)
}

/// Prompt-cache and duplicate-image metrics for one run (`bench_speed.model_call_stats`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCallStats {
    pub planner_calls: usize,
    pub decider_calls: usize,
    pub prefix_kept: Vec<f64>,
    pub system_same: usize,
    pub images_sent: usize,
    pub images_unique: usize,
    pub repeat_images: usize,
    pub same_frame_twice: usize,
}

/// Aggregates prompt-cache prefix retention and duplicate-image stats.
pub fn model_call_stats(calls: &[ModelCall]) -> ModelCallStats {
    let planner: Vec<&ModelCall> = calls
        .iter()
        .filter(|c| c.who == ModelCaller::Planner)
        .collect();
    let mut prefix_kept = Vec::with_capacity(planner.len().saturating_sub(1));
    for pair in planner.windows(2) {
        let mut a = pair[0].text.chars();
        let mut b = pair[1].text.chars();
        let mut shared = 0_usize;
        let mut len_a = 0_usize;
        for x in &mut a {
            len_a += 1;
            if b.next() == Some(x) {
                shared += 1;
            } else {
                len_a += a.count();
                break;
            }
        }
        let len_a = len_a.max(1);
        prefix_kept.push(round_to(shared as f64 / len_a as f64, 3));
    }
    let system_same = planner.first().map_or(0, |first| {
        planner.iter().filter(|c| c.system == first.system).count()
    });
    let mut sent = 0_usize;
    let mut unique = HashSet::new();
    let mut seq_set = HashSet::new();
    let mut same_frame_twice = 0_usize;
    let mut decider_calls = 0_usize;
    for c in calls {
        if c.who == ModelCaller::Decider {
            decider_calls += 1;
        }
        sent += c.images.len();
        for h in &c.images {
            unique.insert(h.as_str());
        }
        seq_set.clear();
        if c.seqs.iter().any(|&s| !seq_set.insert(s)) {
            same_frame_twice += 1;
        }
    }
    let images_unique = unique.len();
    ModelCallStats {
        planner_calls: planner.len(),
        decider_calls,
        prefix_kept,
        system_same,
        images_sent: sent,
        images_unique,
        repeat_images: sent.saturating_sub(images_unique),
        same_frame_twice,
    }
}

/// RMS level in dBFS for signed 16-bit PCM samples (`-120.0` for silence/empty).
pub fn rms_dbfs(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return -120.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let x = s as f64 / 32768.0;
            x * x
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-6 {
        -120.0
    } else {
        20.0 * rms.log10()
    }
}

/// End time (seconds) of the last voiced 20 ms frame (`bench_speed.last_voiced_s`).
pub fn last_voiced_s(pcm: &[i16], rate: u32, threshold_db: f64) -> f64 {
    if rate == 0 || pcm.is_empty() {
        return 0.0;
    }
    let step = (rate / 50).max(1) as usize;
    for (idx, chunk) in pcm.chunks(step).enumerate().rev() {
        if rms_dbfs(chunk) > threshold_db {
            let hi = ((idx + 1) * step).min(pcm.len());
            return hi as f64 / rate as f64;
        }
    }
    0.0
}

/// Generates quiet seeded room noise (~`-60 dBFS` at default `level = 30.0`).
pub fn generate_noise(n_samples: usize, rng: &mut SeededRng, level: f64) -> Vec<i16> {
    (0..n_samples)
        .map(|_| rng.gauss(0.0, level).round().clamp(-32768.0, 32767.0) as i16)
        .collect()
}

/// Adds seeded room noise to `pcm` with saturating `i16` clamping.
pub fn mix_noise(pcm: &[i16], rng: &mut SeededRng, level: f64) -> Vec<i16> {
    pcm.iter()
        .map(|&x| {
            let n = rng.gauss(0.0, level).round().clamp(-32768.0, 32767.0) as i16;
            x.saturating_add(n)
        })
        .collect()
}

/// Generates steady low-passed fan/hum noise (~`-35 dBFS` at default `level = 600.0`).
pub fn generate_fan(n_samples: usize, rng: &mut SeededRng, level: f64) -> Vec<i16> {
    let mut out = Vec::with_capacity(n_samples);
    let mut lp = 0.0;
    for _ in 0..n_samples {
        lp = 0.9 * lp + 0.1 * rng.gauss(0.0, 1.0);
        out.push((lp * level * 4.4).round().clamp(-32768.0, 32767.0) as i16);
    }
    out
}

/// One end-of-speech replay measurement (`bench_speed.replay`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayRun {
    pub endpoint_ms: Option<i64>,
    pub cut_off: bool,
    pub no_end: bool,
}

/// Formats the markdown replay summary table (`bench_speed.replay_table`).
pub fn format_replay_table(results: &BTreeMap<String, Vec<ReplayRun>>) -> String {
    let mut rows = vec![
        "| audio | endpoint p50 / p95 | cut off early | no end within 3 s |".to_string(),
        "|---|---:|---:|---:|".to_string(),
    ];
    for (name, runs) in results {
        let xs = collect_sorted_finite(
            &runs
                .iter()
                .filter(|r| !r.cut_off)
                .filter_map(|r| r.endpoint_ms.map(|v| v as f64))
                .collect::<Vec<_>>(),
        );
        let cell = match (pct_sorted(&xs, 0.5), pct_sorted(&xs, 0.95)) {
            (Some(m), Some(p)) => format!("{m:.0} / {p:.0}"),
            _ => "-".to_string(),
        };
        let cut = runs.iter().filter(|r| r.cut_off).count();
        let never = runs.iter().filter(|r| r.no_end).count();
        rows.push(format!(
            "| {name} | {cell} | {cut}/{} | {never}/{} |",
            runs.len(),
            runs.len()
        ));
    }
    rows.join("\n")
}

/// Returns `true` when `<home>/.freefall/control-<port>.sock` fits in 103 bytes
/// (`bench_speed.socket_fits`).
pub fn socket_fits(home: &str, port: u16) -> bool {
    let sep_len = usize::from(!(home.ends_with('/') || home.ends_with('\\')));
    let port_digits = match port {
        0..=9 => 1,
        10..=99 => 2,
        100..=999 => 3,
        1000..=9999 => 4,
        _ => 5,
    };
    // ".freefall/control-" (18) + port_digits + ".sock" (5) = 23 + port_digits
    home.len() + sep_len + 23 + port_digits <= SPEED_SOCKET_PATH_MAX
}

/// Typed session-log events consumed by [`compute_loop_steps`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    TaskStart {
        t: f64,
    },
    RunDone {
        t: f64,
        #[serde(default)]
        status: Option<String>,
    },
    Turn {
        turn: u32,
        #[serde(default)]
        request_t: Option<f64>,
        #[serde(default)]
        frame_t: Option<f64>,
    },
    TurnDone {
        turn: u32,
        t: f64,
    },
    Timing {
        turn: u32,
        #[serde(default)]
        line_done_t: Option<f64>,
        #[serde(default)]
        dispatched_t: Option<f64>,
        #[serde(default)]
        dispatch_ms: Option<f64>,
        #[serde(default)]
        app_response_ms: Option<f64>,
    },
    Decision {
        t: f64,
        #[serde(default)]
        ms: Option<f64>,
    },
}

/// One planner step breakdown (`bench_speed.loop_steps`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopStep {
    pub frame_age_ms: Option<f64>,
    pub model_ms: Option<f64>,
    pub action_ms: Vec<f64>,
    pub app_ms: Vec<f64>,
    pub verify_ms: Option<f64>,
    pub step_ms: Option<f64>,
    pub commands: usize,
}

/// Full per-run step breakdown (`bench_speed.loop_steps`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopStepsReport {
    pub steps: Vec<LoopStep>,
    pub task_ms: Option<f64>,
    pub idle_ms: Option<f64>,
    pub cancelled_turns: usize,
    pub decider_calls: usize,
    pub decision_ms: Vec<f64>,
    pub status: Option<String>,
}

/// Computes per-step and idle timing breakdown from a session event log.
pub fn compute_loop_steps(events: &[SessionEvent]) -> LoopStepsReport {
    let mut start: Option<f64> = None;
    let mut done_t: Option<f64> = None;
    let mut status: Option<String> = None;
    let mut turns: BTreeMap<u32, (Option<f64>, Option<f64>)> = BTreeMap::new();
    let mut turns_done: BTreeMap<u32, f64> = BTreeMap::new();
    type TurnTimingRow = (Option<f64>, Option<f64>, Option<f64>, Option<f64>);
    let mut timings_by_turn: BTreeMap<u32, Vec<TurnTimingRow>> = BTreeMap::new();
    let mut decisions: Vec<(f64, Option<f64>)> = Vec::new();

    for ev in events {
        match ev {
            SessionEvent::TaskStart { t } => {
                if start.is_none() {
                    start = Some(*t);
                }
            }
            SessionEvent::RunDone { t, status: st } => {
                if done_t.is_none() {
                    done_t = Some(*t);
                    status = st.clone();
                }
            }
            SessionEvent::Turn {
                turn,
                request_t,
                frame_t,
            } => {
                turns.insert(*turn, (*request_t, *frame_t));
            }
            SessionEvent::TurnDone { turn, t } => {
                turns_done.insert(*turn, *t);
            }
            SessionEvent::Timing {
                turn,
                line_done_t,
                dispatched_t,
                dispatch_ms,
                app_response_ms,
            } => {
                timings_by_turn.entry(*turn).or_default().push((
                    *line_done_t,
                    *dispatched_t,
                    *dispatch_ms,
                    *app_response_ms,
                ));
            }
            SessionEvent::Decision { t, ms } => {
                decisions.push((*t, *ms));
            }
        }
    }

    let mut requests: Vec<f64> = turns
        .iter()
        .filter(|(n, _)| turns_done.contains_key(n))
        .filter_map(|(_, (req, _))| *req)
        .collect();
    requests.sort_by(f64::total_cmp);

    let mut steps = Vec::with_capacity(turns_done.len());
    let mut busy: Vec<(f64, f64)> = Vec::new();
    let mut cancelled = 0_usize;

    for (&turn_n, &(req_opt, frame_opt)) in &turns {
        let Some(&td_t) = turns_done.get(&turn_n) else {
            cancelled += 1;
            if let (Some(req), Some(end)) = (req_opt, done_t) {
                busy.push((req, end));
            }
            continue;
        };
        let cmds = timings_by_turn
            .get(&turn_n)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let reply = cmds
            .iter()
            .filter_map(|c| c.0)
            .reduce(f64::max)
            .unwrap_or(td_t);
        if let Some(req) = req_opt {
            busy.push((req, reply));
        }
        let last_posted = cmds.iter().filter_map(|c| c.1).reduce(f64::max);
        let nxt = req_opt
            .and_then(|req| {
                let pos = requests.partition_point(|&r| r.total_cmp(&req).is_le());
                requests.get(pos).copied().filter(|&r| r > req)
            })
            .or(done_t);
        steps.push(LoopStep {
            frame_age_ms: match (frame_opt, req_opt) {
                (Some(ft), Some(req)) => Some(round_to((req - ft) * 1000.0, 1)),
                _ => None,
            },
            model_ms: req_opt.map(|req| round_to((reply - req) * 1000.0, 1)),
            action_ms: cmds.iter().filter_map(|c| c.2).collect(),
            app_ms: cmds.iter().filter_map(|c| c.3).collect(),
            verify_ms: match (last_posted, nxt) {
                (Some(lp), Some(n)) => Some(round_to((n - lp) * 1000.0, 1)),
                _ => None,
            },
            step_ms: match (req_opt, nxt) {
                (Some(req), Some(n)) => Some(round_to((n - req) * 1000.0, 1)),
                _ => None,
            },
            commands: cmds.len(),
        });
        for c in cmds {
            if let (Some(a), Some(b)) = (c.0, c.1) {
                busy.push((a, b));
            }
        }
    }

    let mut decision_ms = Vec::with_capacity(decisions.len());
    for &(dt, ms_opt) in &decisions {
        if let Some(ms) = ms_opt {
            busy.push((dt - ms / 1000.0, dt));
            decision_ms.push(ms);
        }
    }

    let task_ms = match (start, done_t) {
        (Some(s), Some(e)) => Some((e - s) * 1000.0),
        _ => None,
    };
    let idle_ms = match (start, done_t, task_ms) {
        (Some(s), Some(e), Some(t_ms)) => {
            for (a, b) in &mut busy {
                *a = a.max(s);
                *b = b.min(e);
            }
            Some(round_to(t_ms - merged_ms(&busy), 1))
        }
        _ => None,
    };

    LoopStepsReport {
        steps,
        task_ms: task_ms.map(|v| round_to(v, 1)),
        idle_ms,
        cancelled_turns: cancelled,
        decider_calls: decisions.len(),
        decision_ms,
        status,
    }
}

/// One completed scenario run record (`bench_speed.one_run` + post-log fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedRunResult {
    pub ok: bool,
    pub endpoint_ms: Option<f64>,
    pub feedback_ms: Option<f64>,
    pub pointer_ms: Option<f64>,
    pub action_ms: Option<f64>,
    pub answer_ms: Option<f64>,
    pub answer_full_ms: Option<f64>,
    pub done_ms: Option<f64>,
    pub planner_turns: usize,
    pub model_frames: Option<usize>,
    #[serde(default)]
    pub capture_ms: Vec<f64>,
    #[serde(default)]
    pub encode_ms: Vec<f64>,
    #[serde(default)]
    pub loop_report: Option<LoopStepsReport>,
    #[serde(default)]
    pub model_calls: Option<ModelCallStats>,
}

/// One `--launch` run record (`bench_speed.launch_runs`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LaunchRunResult {
    pub listening_ms: Option<f64>,
    pub session_ms: Option<f64>,
    pub ready_ms: Option<f64>,
}

/// Mean frames handed to models across runs, keeping measured zeros (`bench_speed.mean_frames`).
pub fn mean_frames(runs: &[SpeedRunResult]) -> String {
    let mut sum = 0_usize;
    let mut count = 0_usize;
    for f in runs.iter().filter_map(|r| r.model_frames) {
        sum += f;
        count += 1;
    }
    if count == 0 {
        "-".to_string()
    } else {
        format!("{:.1}", sum as f64 / count as f64)
    }
}

/// Formats the main speed markdown table (`bench_speed.table`).
pub fn format_speed_table(results: &BTreeMap<String, Vec<SpeedRunResult>>) -> String {
    let cols = [
        "endpoint", "feedback", "pointer", "action", "answer", "done",
    ];
    let mut rows = vec![
        format!(
            "| scenario | {} | planner calls | frames to model | success |",
            cols.iter()
                .map(|c| format!("{c} p50 / p95"))
                .collect::<Vec<_>>()
                .join(" | ")
        ),
        format!("|---|{}", "---:|".repeat(cols.len() + 3)),
    ];
    for (name, runs) in results {
        let cell = |vals: Vec<f64>| {
            let sorted = collect_sorted_finite(&vals);
            match (pct_sorted(&sorted, 0.5), pct_sorted(&sorted, 0.95)) {
                (Some(m), Some(p)) => format!("{m:.0} / {p:.0}"),
                _ => "-".to_string(),
            }
        };
        let cells = [
            cell(runs.iter().filter_map(|r| r.endpoint_ms).collect()),
            cell(runs.iter().filter_map(|r| r.feedback_ms).collect()),
            cell(runs.iter().filter_map(|r| r.pointer_ms).collect()),
            cell(runs.iter().filter_map(|r| r.action_ms).collect()),
            cell(runs.iter().filter_map(|r| r.answer_ms).collect()),
            cell(runs.iter().filter_map(|r| r.done_ms).collect()),
        ];
        let turns =
            runs.iter().map(|r| r.planner_turns).sum::<usize>() as f64 / runs.len().max(1) as f64;
        let frames = mean_frames(runs);
        let ok = runs.iter().filter(|r| r.ok).count();
        rows.push(format!(
            "| {name} | {} | {turns:.1} | {frames} | {ok}/{} |",
            cells.join(" | "),
            runs.len()
        ));
    }
    rows.join("\n")
}

/// Formats the `--loop` breakdown table (`bench_speed.loop_table`).
pub fn format_loop_table(results: &BTreeMap<String, Vec<SpeedRunResult>>) -> String {
    let mut rows = vec![
        "| task | success | steps | cancelled turns | commands | decider calls | screenshots per step | task ms | idle ms | capture ms (frame) | encode ms (frame) | frame age ms (step) | model ms (step) | action ms (command) | app ms (command) | verify ms (step) |".to_string(),
        format!("|---|{}", "---:|".repeat(15)),
    ];
    for (name, runs) in results {
        let lp: Vec<&LoopStepsReport> =
            runs.iter().filter_map(|r| r.loop_report.as_ref()).collect();
        let steps: Vec<&LoopStep> = lp.iter().flat_map(|x| x.steps.iter()).collect();
        let shots: Vec<f64> = runs
            .iter()
            .filter_map(|r| {
                let lr = r.loop_report.as_ref()?;
                let f = r.model_frames?;
                (!lr.steps.is_empty()).then_some(f as f64 / lr.steps.len() as f64)
            })
            .collect();
        let ok = runs.iter().filter(|r| r.ok).count();
        let cells = [
            format!("{ok}/{}", runs.len()),
            fmt_median_p90(&lp.iter().map(|x| x.steps.len() as f64).collect::<Vec<_>>()),
            fmt_median_p90(
                &lp.iter()
                    .map(|x| x.cancelled_turns as f64)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &lp.iter()
                    .map(|x| x.steps.iter().map(|s| s.commands as f64).sum())
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &lp.iter()
                    .map(|x| x.decider_calls as f64)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(&shots),
            fmt_median_p90(&lp.iter().filter_map(|x| x.task_ms).collect::<Vec<_>>()),
            fmt_median_p90(&lp.iter().filter_map(|x| x.idle_ms).collect::<Vec<_>>()),
            fmt_median_p90(
                &runs
                    .iter()
                    .flat_map(|r| r.capture_ms.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &runs
                    .iter()
                    .flat_map(|r| r.encode_ms.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &steps
                    .iter()
                    .filter_map(|s| s.frame_age_ms)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(&steps.iter().filter_map(|s| s.model_ms).collect::<Vec<_>>()),
            fmt_median_p90(
                &steps
                    .iter()
                    .flat_map(|s| s.action_ms.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &steps
                    .iter()
                    .flat_map(|s| s.app_ms.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(&steps.iter().filter_map(|s| s.verify_ms).collect::<Vec<_>>()),
        ];
        rows.push(format!("| {name} | {} |", cells.join(" | ")));
    }
    rows.join("\n")
}

/// Formats the provider prompt-cache / repeat-image table (`bench_speed.model_calls_table`).
pub fn format_model_calls_table(results: &BTreeMap<String, Vec<SpeedRunResult>>) -> String {
    let mut rows = vec![
        "| task | planner calls | decider calls | prefix kept (planner call) | system prompt same | images sent | images unique | repeat images | requests with a frame twice |".to_string(),
        format!("|---|{}", "---:|".repeat(8)),
    ];
    for (name, runs) in results {
        let mc: Vec<&ModelCallStats> = runs.iter().filter_map(|r| r.model_calls.as_ref()).collect();
        if mc.is_empty() {
            continue;
        }
        let sys_same: usize = mc.iter().map(|m| m.system_same).sum();
        let p_calls: usize = mc.iter().map(|m| m.planner_calls).sum();
        let twice: usize = mc.iter().map(|m| m.same_frame_twice).sum();
        let cells = [
            fmt_median_p90(
                &mc.iter()
                    .map(|m| m.planner_calls as f64)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &mc.iter()
                    .map(|m| m.decider_calls as f64)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &mc.iter()
                    .flat_map(|m| m.prefix_kept.iter().copied())
                    .collect::<Vec<_>>(),
            ),
            format!("{sys_same}/{p_calls}"),
            fmt_median_p90(&mc.iter().map(|m| m.images_sent as f64).collect::<Vec<_>>()),
            fmt_median_p90(
                &mc.iter()
                    .map(|m| m.images_unique as f64)
                    .collect::<Vec<_>>(),
            ),
            fmt_median_p90(
                &mc.iter()
                    .map(|m| m.repeat_images as f64)
                    .collect::<Vec<_>>(),
            ),
            twice.to_string(),
        ];
        rows.push(format!("| {name} | {} |", cells.join(" | ")));
    }
    rows.join("\n")
}

/// Formats the `--launch` cold-start table (`bench_speed.launch_table`).
pub fn format_launch_table(runs: &[LaunchRunResult]) -> String {
    let mut rows = vec![
        "| from brain process start | median ms | p90 ms | n |".to_string(),
        "|---|---:|---:|---:|".to_string(),
    ];
    let entries: [(&str, Vec<f64>); 3] = [
        (
            "brain listening (first WebSocket connect)",
            runs.iter().filter_map(|r| r.listening_ms).collect(),
        ),
        (
            "session created",
            runs.iter().filter_map(|r| r.session_ms).collect(),
        ),
        (
            "ready: first frame captured, encoded and sent",
            runs.iter().filter_map(|r| r.ready_ms).collect(),
        ),
    ];
    for (label, xs) in entries {
        let sorted = collect_sorted_finite(&xs);
        let f = |v: Option<f64>| v.map_or_else(|| "-".to_string(), |x| format!("{x:.0}"));
        rows.push(format!(
            "| {label} | {} | {} | {}/{} |",
            f(pct_sorted(&sorted, 0.5)),
            f(pct_sorted(&sorted, 0.9)),
            xs.len(),
            runs.len()
        ));
    }
    rows.join("\n")
}

// ===========================================================================
// 3. Act-or-wait benchmark (scripts/bench_wait.py) — directly uses ff_settle
// ===========================================================================

/// Approach names evaluated in `bench_wait`.
pub const WAIT_APPROACHES: [&str; 4] = ["fixed", "local", "decision", "hybrid"];
/// Standard frame dimensions for `bench_wait` timelines.
pub const WAIT_W: u32 = 1280;
pub const WAIT_H: u32 = 800;
/// Simulated capture cadence (4 fps).
pub const WAIT_FPS: f64 = 4.0;
/// Reaction timeout (`BrainConfig.app_response_timeout_s`).
pub const WAIT_REACT_S: f64 = 1.5;

/// Ground-truth visual flags attached to a synthetic timeline frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitTruth {
    pub loading: bool,
    pub opening: bool,
    pub agent: bool,
}

/// One frame in a `bench_wait` scenario timeline paired with its truth labels.
#[derive(Debug, Clone, PartialEq)]
pub struct WaitScenarioFrame {
    pub frame: SettleFrame,
    pub truth: WaitTruth,
}

/// Accessibility element window active during `[from_s, until_s]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TableWindow {
    pub from_s: f64,
    pub until_s: f64,
    pub role: &'static str,
    pub rect: [f64; 4],
}

/// What follows a planner `wait MS` line (`bench_wait.Scenario.after`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitAfter {
    Pixel,
    Element,
}

/// One `bench_wait` scenario timeline.
#[derive(Debug, Clone)]
pub struct WaitScenario {
    pub name: &'static str,
    pub what: &'static str,
    pub frames: Vec<WaitScenarioFrame>,
    pub ready_t: Option<f64>,
    pub wait_ms: Option<u64>,
    pub table: Option<TableWindow>,
    pub forever: bool,
    pub acting_until: Option<f64>,
    pub after: WaitAfter,
}

fn wfr(
    t: f64,
    rect: Option<[f64; 4]>,
    windows: usize,
    changed: bool,
    truth: WaitTruth,
) -> WaitScenarioFrame {
    let changed_rect = match rect {
        Some([x, y, w, h]) => ChangedRect::Area(Rect::new(x, y, w, h)),
        None => ChangedRect::Unknown,
    };
    WaitScenarioFrame {
        frame: SettleFrame::new(0, WAIT_W, WAIT_H, t, changed, changed_rect, Some(windows)),
        truth,
    }
}

fn wfr_empty(t: f64, changed: bool) -> WaitScenarioFrame {
    WaitScenarioFrame {
        frame: SettleFrame::new(0, WAIT_W, WAIT_H, t, changed, ChangedRect::Empty, Some(1)),
        truth: WaitTruth::default(),
    }
}

fn ticks(a: f64, b: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut t = a;
    while t <= b + 1e-9 {
        out.push(round_to(t, 4));
        t += step;
    }
    out
}

/// Builds all 20 synthetic timelines from `scripts/bench_wait.py:scenarios`.
pub fn build_wait_scenarios() -> Vec<WaitScenario> {
    let w = WAIT_W as f64;
    let h = WAIT_H as f64;
    let full = Some([0.0, 0.0, w, h]);
    let page = Some([0.0, 80.0, w, 720.0]);
    let spin = Some([620.0, 380.0, 40.0, 40.0]);
    let step = 1.0 / WAIT_FPS;
    let no_truth = WaitTruth::default();
    let loading = WaitTruth {
        loading: true,
        ..Default::default()
    };
    let opening = WaitTruth {
        opening: true,
        ..Default::default()
    };
    let agent = WaitTruth {
        agent: true,
        ..Default::default()
    };

    let before = vec![wfr(-0.5, full, 1, true, no_truth), wfr_empty(-0.25, false)];
    let with_before = |mut extra: Vec<WaitScenarioFrame>| {
        let mut v = before.clone();
        v.append(&mut extra);
        v
    };

    let mut out = Vec::with_capacity(20);
    out.push(WaitScenario {
        name: "instant_click",
        what: "a toggle redraws once",
        frames: with_before(vec![wfr(
            0.25,
            Some([400.0, 300.0, 120.0, 40.0]),
            1,
            true,
            no_truth,
        )]),
        ready_t: Some(0.25),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    {
        let mut extra: Vec<_> = ticks(0.25, 1.5, step)
            .into_iter()
            .map(|t| wfr(t, spin, 1, true, loading))
            .collect();
        extra.push(wfr(1.75, page, 1, true, no_truth));
        extra.push(wfr(2.0, Some([0.0, 600.0, w, 200.0]), 1, true, no_truth));
        out.push(WaitScenario {
            name: "page_load_spinner",
            what: "a link click: spinner 1.5 s, then the page draws",
            frames: with_before(extra),
            ready_t: Some(2.0),
            wait_ms: None,
            table: None,
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    out.push(WaitScenario {
        name: "page_load_blank",
        what: "the page goes blank (no spinner) for 1.4 s, then draws",
        frames: with_before(vec![
            wfr(0.25, page, 1, true, loading),
            wfr(1.75, page, 1, true, no_truth),
        ]),
        ready_t: Some(1.75),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "sheet_open",
        what: "Save opens a sheet that slides in over two frames",
        frames: with_before(vec![
            wfr(0.25, Some([340.0, 0.0, 600.0, 200.0]), 2, true, opening),
            wfr(0.5, Some([340.0, 0.0, 600.0, 420.0]), 2, true, no_truth),
        ]),
        ready_t: Some(0.5),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "no_change_click",
        what: "a click that does nothing",
        frames: before.clone(),
        ready_t: None,
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "slow_reaction",
        what: "an app that redraws 0.9 s after the click",
        frames: with_before(vec![wfr(1.0, page, 1, true, no_truth)]),
        ready_t: Some(1.0),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    {
        let mut frames: Vec<_> = ticks(-1.0, 3.0, step)
            .into_iter()
            .map(|t| wfr(t, Some([100.0, 100.0, 640.0, 360.0]), 1, true, no_truth))
            .collect();
        frames.push(wfr(
            0.25,
            Some([900.0, 500.0, 200.0, 60.0]),
            1,
            true,
            no_truth,
        ));
        out.push(WaitScenario {
            name: "video_playing",
            what: "a video plays in one area; the click changes another",
            frames,
            ready_t: Some(0.25),
            wait_ms: None,
            table: None,
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    {
        let mut extra: Vec<_> = ticks(0.25, 2.75, step)
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                wfr(
                    t,
                    Some([300.0, 200.0 + 20.0 * i as f64, 700.0, 24.0]),
                    1,
                    true,
                    agent,
                )
            })
            .collect();
        extra.push(wfr(
            3.0,
            Some([300.0, 120.0, 700.0, 600.0]),
            1,
            true,
            no_truth,
        ));
        out.push(WaitScenario {
            name: "agent_streaming",
            what: "an assistant writes its reply for 2.75 s",
            frames: with_before(extra),
            ready_t: Some(3.0),
            wait_ms: None,
            table: None,
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    {
        let mut extra = vec![wfr(
            0.25,
            Some([300.0, 300.0, 400.0, 30.0]),
            1,
            true,
            no_truth,
        )];
        for t in ticks(0.75, 3.0, 0.5) {
            extra.push(wfr(t, Some([310.0, 306.0, 2.0, 18.0]), 1, true, no_truth));
        }
        out.push(WaitScenario {
            name: "caret_blink",
            what: "focus a field: it highlights, then the caret blinks",
            frames: with_before(extra),
            ready_t: Some(0.25),
            wait_ms: None,
            table: None,
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    {
        let mut extra: Vec<_> = ticks(0.25, 2.0, step)
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                wfr(
                    t,
                    Some([300.0, 400.0, 40.0 + 30.0 * i as f64, 3.0]),
                    1,
                    true,
                    loading,
                )
            })
            .collect();
        extra.push(wfr(
            2.25,
            Some([300.0, 380.0, 600.0, 60.0]),
            1,
            true,
            no_truth,
        ));
        out.push(WaitScenario {
            name: "progress_bar",
            what: "a download bar 3 px tall fills for 2 s (looks like a caret to frame diff)",
            frames: with_before(extra),
            ready_t: Some(2.25),
            wait_ms: None,
            table: Some(TableWindow {
                from_s: 0.25,
                until_s: 2.0,
                role: "AXProgressIndicator",
                rect: [300.0, 396.0, 600.0, 10.0],
            }),
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    out.push(WaitScenario {
        name: "wait_line_page_load",
        what: "click a link; wait 2000: the page is drawn at 0.75 s",
        frames: with_before(vec![
            wfr(0.25, page, 1, true, loading),
            wfr(0.5, page, 1, true, loading),
            wfr(0.75, page, 1, true, no_truth),
        ]),
        ready_t: Some(0.75),
        wait_ms: Some(2000),
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "wait_line_page_load_el",
        what: "click a link; wait 2000; press #12: the page is drawn at 0.75 s",
        frames: with_before(vec![
            wfr(0.25, page, 1, true, loading),
            wfr(0.5, page, 1, true, loading),
            wfr(0.75, page, 1, true, no_truth),
        ]),
        ready_t: Some(0.75),
        wait_ms: Some(2000),
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Element,
    });
    out.push(WaitScenario {
        name: "wait_line_quick_sheet_el",
        what: "press cmd+s; wait 1000; press #4: the sheet is down at 0.5 s",
        frames: with_before(vec![
            wfr(0.25, Some([340.0, 0.0, 600.0, 200.0]), 2, true, opening),
            wfr(0.5, Some([340.0, 0.0, 600.0, 420.0]), 2, true, no_truth),
        ]),
        ready_t: Some(0.5),
        wait_ms: Some(1000),
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Element,
    });
    {
        let mut extra: Vec<_> = ticks(0.25, 2.25, step)
            .into_iter()
            .map(|t| wfr(t, spin, 1, true, loading))
            .collect();
        extra.push(wfr(2.5, page, 1, true, no_truth));
        out.push(WaitScenario {
            name: "wait_line_long_load",
            what: "open a URL; wait 3000: spinner, page drawn at 2.5 s",
            frames: with_before(extra),
            ready_t: Some(2.5),
            wait_ms: Some(3000),
            table: None,
            forever: false,
            acting_until: None,
            after: WaitAfter::Pixel,
        });
    }
    out.push(WaitScenario {
        name: "wait_line_quick_sheet",
        what: "press cmd+s; wait 1000: the sheet is down at 0.5 s",
        frames: with_before(vec![
            wfr(0.25, Some([340.0, 0.0, 600.0, 200.0]), 2, true, opening),
            wfr(0.5, Some([340.0, 0.0, 600.0, 420.0]), 2, true, no_truth),
        ]),
        ready_t: Some(0.5),
        wait_ms: Some(1000),
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "wait_line_blank_page",
        what: "click a link; wait 2000: the page goes blank, then draws at 1.75 s (a still screen mid-load)",
        frames: with_before(vec![
            wfr(0.25, page, 1, true, loading),
            wfr(1.75, page, 1, true, no_truth),
        ]),
        ready_t: Some(1.75),
        wait_ms: Some(2000),
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "still_progress_bar",
        what: "a toggle redraws; a storage bar the table lists as a progress indicator never moves",
        frames: with_before(vec![wfr(
            0.25,
            Some([400.0, 300.0, 120.0, 40.0]),
            1,
            true,
            no_truth,
        )]),
        ready_t: Some(0.25),
        wait_ms: None,
        table: Some(TableWindow {
            from_s: -1.0,
            until_s: 9.0,
            role: "AXProgressIndicator",
            rect: [40.0, 700.0, 300.0, 10.0],
        }),
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "press_highlight",
        what: "a small square toolbar button: hover highlight before the click, press and release after",
        frames: vec![
            wfr(-0.5, full, 1, true, no_truth),
            wfr(-0.2, Some([600.0, 20.0, 32.0, 32.0]), 1, true, no_truth),
            wfr(0.1, Some([600.0, 20.0, 32.0, 32.0]), 1, true, no_truth),
            wfr(0.25, Some([600.0, 20.0, 32.0, 32.0]), 1, true, no_truth),
        ],
        ready_t: Some(0.25),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "other_agent_acting",
        what: "the caller flags another agent acting until 1.1 s (a hook: the app does not set it yet)",
        frames: with_before(vec![
            wfr(0.25, Some([400.0, 300.0, 120.0, 40.0]), 1, true, no_truth),
            wfr(0.75, Some([600.0, 200.0, 300.0, 200.0]), 1, true, no_truth),
        ]),
        ready_t: Some(1.1),
        wait_ms: None,
        table: None,
        forever: false,
        acting_until: Some(1.1),
        after: WaitAfter::Pixel,
    });
    out.push(WaitScenario {
        name: "spinner_forever",
        what: "a spinner that never stops (a stuck page): act at the cap",
        frames: with_before(
            ticks(0.25, 6.0, step)
                .into_iter()
                .map(|t| wfr(t, spin, 1, true, loading))
                .collect(),
        ),
        ready_t: Some(WAIT_REACT_S + SETTLE_EXTRA_S),
        wait_ms: None,
        table: None,
        forever: true,
        acting_until: None,
        after: WaitAfter::Pixel,
    });
    out
}

/// Truth-backed stub decider implementing [`WaitDecider`] (`bench_wait.StubDecider`).
#[derive(Clone)]
pub struct StubWaitDecider {
    clock: VirtualClock,
    decide_ms: f64,
    flip: usize,
    requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    truth_by_seq: BTreeMap<u64, WaitTruth>,
}

impl StubWaitDecider {
    fn new(
        clock: VirtualClock,
        decide_ms: f64,
        flip: usize,
        requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        truth_by_seq: BTreeMap<u64, WaitTruth>,
    ) -> Self {
        Self {
            clock,
            decide_ms,
            flip,
            requests,
            truth_by_seq,
        }
    }
}

impl WaitDecider for StubWaitDecider {
    fn decide(
        &mut self,
        questions: &[WaitQuestion],
        _context: &str,
        frame: &SettleFrame,
        _budget_s: Option<f64>,
    ) -> Result<Vec<PredicateAnswer>, String> {
        let req_no = self
            .requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        let wrong = self.flip > 0 && (req_no % 10) < self.flip;
        let truth = self
            .truth_by_seq
            .get(&frame.seq)
            .copied()
            .unwrap_or_default();
        let answers = questions
            .iter()
            .map(|q| {
                let raw = match WaitQuestionKind::from_predicate_name(q.name) {
                    Some(WaitQuestionKind::Loading) => truth.loading,
                    Some(WaitQuestionKind::Opening) => truth.opening,
                    Some(WaitQuestionKind::OtherActing) => truth.agent,
                    None => false,
                };
                let yes = raw != wrong;
                PredicateAnswer::new(q.name, Some(if yes { 0.9 } else { 0.08 }))
                    .with_latency_ms(self.decide_ms)
            })
            .collect();
        self.clock.advance_by(self.decide_ms / 1000.0);
        Ok(answers)
    }
}

/// Verdict classification for one `(scenario, approach)` measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitVerdict {
    Ok,
    FalseAct,
    FalseWait,
}

impl WaitVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::FalseAct => "false_act",
            Self::FalseWait => "false_wait",
        }
    }
}

/// One row of the `bench_wait` matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaitRow {
    pub scenario: String,
    pub approach: String,
    pub act_t: f64,
    pub reason: String,
    pub asks: usize,
    pub verdict: WaitVerdict,
    pub waits: Vec<String>,
}

/// Aggregated metrics for one approach across a slice of rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaitApproachSummary {
    pub steps: usize,
    pub mean_wait_s: f64,
    pub saved_per_step_s: f64,
    pub false_act: usize,
    pub false_wait: usize,
    pub ok: usize,
    pub decider_requests: usize,
    pub effective_mean_s: f64,
}

/// Parameters controlling a `bench_wait` run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaitBenchParams {
    pub decide_ms: f64,
    pub flip_per_10: usize,
    pub tolerance_s: f64,
    pub turn_s: f64,
    pub fps: f64,
}

/// Full result returned by [`run_wait_bench`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaitBenchResult {
    pub params: WaitBenchParams,
    pub rows: Vec<WaitRow>,
    pub summary: BTreeMap<String, WaitApproachSummary>,
    pub settle_steps: BTreeMap<String, WaitApproachSummary>,
    pub wait_lines: BTreeMap<String, WaitApproachSummary>,
}

/// Judges a single row against `sc.ready_t` and `tolerance` (`bench_wait.judge_row`).
pub fn judge_wait_row(sc: &WaitScenario, act_t: f64, reason: &str, tolerance: f64) -> WaitVerdict {
    let Some(ready_t) = sc.ready_t else {
        return if reason == "no_change" {
            WaitVerdict::Ok
        } else {
            WaitVerdict::FalseAct
        };
    };
    if sc.forever {
        return if act_t >= ready_t - 1e-6 {
            WaitVerdict::Ok
        } else {
            WaitVerdict::FalseAct
        };
    }
    if act_t < ready_t - 1e-6 {
        return WaitVerdict::FalseAct;
    }
    if act_t > ready_t + tolerance + 1e-6 {
        WaitVerdict::FalseWait
    } else {
        WaitVerdict::Ok
    }
}

/// Baseline `fixed` strategy (`bench_wait.fixed`).
pub fn run_fixed_wait(sc: &WaitScenario) -> (f64, String) {
    if let Some(ms) = sc.wait_ms {
        return (ms as f64 / 1000.0, "fixed wait".to_string());
    }
    let first = sc
        .frames
        .iter()
        .map(|wf| &wf.frame)
        .filter(|f| f.changed && f.t > 0.0)
        .min_by(|a, b| a.t.total_cmp(&b.t));
    match first {
        Some(f) if f.t <= WAIT_REACT_S => (f.t, "first change".to_string()),
        _ => (WAIT_REACT_S, "no_change".to_string()),
    }
}

fn eval_act_or_wait(
    sc: &WaitScenario,
    approach: &str,
    decide_ms: f64,
    flip: usize,
    requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> (f64, String, usize, Vec<String>) {
    if let Some(wait_ms) = sc.wait_ms
        && sc.after != WaitAfter::Element
    {
        return (
            wait_ms as f64 / 1000.0,
            "full wait".to_string(),
            0,
            Vec::new(),
        );
    }

    let clock = VirtualClock::new(0.0);
    let mut sorted = sc.frames.clone();
    sorted.sort_by(|a, b| a.frame.t.total_cmp(&b.frame.t));
    let mut frames = Vec::with_capacity(sorted.len());
    let mut truth_by_seq = BTreeMap::new();
    for (i, mut wf) in sorted.into_iter().enumerate() {
        let seq = (i + 1) as u64;
        wf.frame.seq = seq;
        truth_by_seq.insert(seq, wf.truth);
        frames.push(wf.frame);
    }

    let hybrid_frames = (approach == "hybrid").then(|| frames.clone());
    let ring = VirtualRing::new(frames, clock.clone(), 8);
    let stub = StubWaitDecider::new(clock.clone(), decide_ms, flip, requests, truth_by_seq);

    let table_spec = sc.table.clone();
    let table_clock = clock.clone();
    let make_table = move |_f: &SettleFrame| -> Option<ElementTable> {
        let t = table_spec.as_ref()?;
        let now = table_clock.now();
        if t.from_s <= now && now <= t.until_s {
            let [x, y, w, h] = t.rect;
            Some(ElementTable {
                frame_seq: None,
                elements: vec![SettleElement::new(t.role, Rect::new(x, y, w, h))],
            })
        } else {
            None
        }
    };

    let acting_until = sc.acting_until;
    let acting_clock = clock.clone();
    let is_acting = move || acting_until.is_some_and(|u| acting_clock.now() < u);

    if let Some(wait_ms) = sc.wait_ms {
        let rule = wait_line_rule(wait_ms as f64 / 1000.0);
        let out = if approach == "decision" {
            ActOrWait::new(ring, DecisionJudge::new(stub), clock.clone())
                .with_table(make_table)
                .with_other_acting(is_acting)
                .wait(0.0, rule, None)
        } else {
            ActOrWait::new(ring, LocalJudge::default(), clock.clone())
                .with_table(make_table)
                .with_other_acting(is_acting)
                .wait(0.0, rule, None)
        };
        return (
            clock.now(),
            out.reason.as_str().to_string(),
            out.asks,
            out.waits
                .into_iter()
                .map(|w| w.as_str().to_string())
                .collect(),
        );
    }

    let rule = settle_rule(WAIT_REACT_S);
    let out = if approach == "decision" {
        ActOrWait::new(ring, DecisionJudge::new(stub), clock.clone())
            .with_table(make_table)
            .with_other_acting(is_acting)
            .wait(0.0, rule, None)
    } else {
        let mut aow = ActOrWait::new(ring, LocalJudge::default(), clock.clone())
            .with_table(make_table.clone())
            .with_other_acting(is_acting.clone());
        let out = aow.wait(0.0, rule, None);
        if approach == "hybrid" && out.reason != StepEndReason::NoChange {
            let frames = hybrid_frames.as_deref().unwrap_or(&[]);
            let mut asks = out.asks;
            let mut waits: Vec<String> = out.waits.iter().map(|w| w.as_str().to_string()).collect();
            let mut stub_hybrid = stub;
            let qs = wait_questions();
            for _ in 0..MAX_EARLY_WAITS {
                let Some(frame) = frames
                    .iter()
                    .rev()
                    .find(|f| f.t <= clock.now() + 1e-9)
                    .cloned()
                else {
                    break;
                };
                let t0 = clock.now();
                let answers = stub_hybrid
                    .decide(&qs, "", &frame, None)
                    .unwrap_or_default();
                asks += 1;
                let mut why = wait_reason(&answers, WAIT_THRESHOLD);
                if is_acting() && why.is_none() {
                    why = Some(WaitQuestionKind::OtherActing);
                }
                let Some(reason_kind) = why else {
                    clock.set(t0); // hidden behind the planner's own latency
                    break;
                };
                waits.push(format!("early:{}", reason_kind.as_str()));
                let mut early_judge = DecisionJudge::new(stub_hybrid.clone());
                early_judge.seed(frame.seq, &answers);
                let early_ring = VirtualRing::new(frames.to_vec(), clock.clone(), 8);
                let step = ActOrWait::new(early_ring, early_judge, clock.clone())
                    .with_table(make_table.clone())
                    .with_other_acting(is_acting.clone())
                    .wait(clock.now(), early_wait_rule(), None);
                asks += step.asks;
            }
            return (clock.now(), out.reason.as_str().to_string(), asks, waits);
        }
        return (
            clock.now(),
            out.reason.as_str().to_string(),
            out.asks,
            out.waits
                .into_iter()
                .map(|w| w.as_str().to_string())
                .collect(),
        );
    };

    (
        clock.now(),
        out.reason.as_str().to_string(),
        out.asks,
        out.waits
            .into_iter()
            .map(|w| w.as_str().to_string())
            .collect(),
    )
}

fn summarize_wait_rows(
    rows: &[WaitRow],
    filter: impl Fn(&WaitRow) -> bool,
    base: &BTreeMap<String, f64>,
    turn_s: f64,
) -> BTreeMap<String, WaitApproachSummary> {
    #[derive(Default)]
    struct Acc {
        steps: usize,
        false_acts: usize,
        false_waits: usize,
        ok: usize,
        sum_t: f64,
        sum_saved: f64,
        reqs: usize,
    }
    let mut accs: [Acc; 4] = Default::default();
    for r in rows {
        if !filter(r) {
            continue;
        }
        let Some(idx) = WAIT_APPROACHES.iter().position(|&a| a == r.approach) else {
            continue;
        };
        let a = &mut accs[idx];
        a.steps += 1;
        match r.verdict {
            WaitVerdict::FalseAct => a.false_acts += 1,
            WaitVerdict::FalseWait => a.false_waits += 1,
            WaitVerdict::Ok => a.ok += 1,
        }
        a.sum_t += r.act_t;
        a.sum_saved += base.get(&r.scenario).copied().unwrap_or(r.act_t) - r.act_t;
        a.reqs += r.asks;
    }
    let mut out = BTreeMap::new();
    for (approach, a) in WAIT_APPROACHES.into_iter().zip(accs) {
        if a.steps == 0 {
            continue;
        }
        let n = a.steps as f64;
        let mean = a.sum_t / n;
        let saved = a.sum_saved / n;
        out.insert(
            approach.to_string(),
            WaitApproachSummary {
                steps: a.steps,
                mean_wait_s: round_to(mean, 3),
                saved_per_step_s: round_to(saved, 3),
                false_act: a.false_acts,
                false_wait: a.false_waits,
                ok: a.ok,
                decider_requests: a.reqs,
                effective_mean_s: round_to(mean + a.false_acts as f64 * turn_s / n, 3),
            },
        );
    }
    out
}

/// Runs all 20 `bench_wait` scenarios across all 4 approaches (`fixed`, `local`,
/// `decision`, `hybrid`) using [`ActOrWait`] on deterministic virtual clocks.
pub fn run_wait_bench(decide_ms: f64, flip: usize, tolerance: f64, turn_s: f64) -> WaitBenchResult {
    let scenarios = build_wait_scenarios();
    let requests = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut rows = Vec::with_capacity(scenarios.len() * WAIT_APPROACHES.len());
    let mut base = BTreeMap::new();
    let mut wait_line_names = HashSet::new();

    for sc in &scenarios {
        if sc.wait_ms.is_some() {
            wait_line_names.insert(sc.name);
        }
        let (t, why) = run_fixed_wait(sc);
        base.insert(sc.name.to_string(), t);
        rows.push(WaitRow {
            scenario: sc.name.to_string(),
            approach: "fixed".to_string(),
            act_t: t,
            verdict: judge_wait_row(sc, t, &why, tolerance),
            reason: why,
            asks: 0,
            waits: Vec::new(),
        });
        for &approach in &WAIT_APPROACHES[1..] {
            let (t, why, asks, waits) = eval_act_or_wait(
                sc,
                approach,
                decide_ms,
                flip,
                std::sync::Arc::clone(&requests),
            );
            let t_r = round_to(t, 3);
            rows.push(WaitRow {
                scenario: sc.name.to_string(),
                approach: approach.to_string(),
                act_t: t_r,
                verdict: judge_wait_row(sc, t_r, &why, tolerance),
                reason: why,
                asks,
                waits,
            });
        }
    }

    WaitBenchResult {
        params: WaitBenchParams {
            decide_ms,
            flip_per_10: flip,
            tolerance_s: tolerance,
            turn_s,
            fps: WAIT_FPS,
        },
        summary: summarize_wait_rows(&rows, |_| true, &base, turn_s),
        settle_steps: summarize_wait_rows(
            &rows,
            |r| !wait_line_names.contains(r.scenario.as_str()),
            &base,
            turn_s,
        ),
        wait_lines: summarize_wait_rows(
            &rows,
            |r| wait_line_names.contains(r.scenario.as_str()),
            &base,
            turn_s,
        ),
        rows,
    }
}

/// Formats a [`WaitBenchResult`] matching `bench_wait.table`.
pub fn format_wait_table(result: &WaitBenchResult) -> String {
    let mut lines = Vec::new();
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    let mut by = BTreeMap::new();
    for r in &result.rows {
        if seen.insert(r.scenario.as_str()) {
            names.push(r.scenario.as_str());
        }
        by.insert((r.scenario.as_str(), r.approach.as_str()), r);
    }

    let mut header = format!("{:<26}", "scenario");
    for a in WAIT_APPROACHES {
        header.push_str(&format!("{a:>16}"));
    }
    lines.push(header);
    for n in &names {
        let mut row = format!("{n:<26}");
        for a in WAIT_APPROACHES {
            if let Some(r) = by.get(&(*n, a)) {
                let mark = match r.verdict {
                    WaitVerdict::Ok => "",
                    WaitVerdict::FalseAct => " ACT!",
                    WaitVerdict::FalseWait => " WAIT!",
                };
                row.push_str(&format!("{:>9.2}s{mark:<6}", r.act_t));
            }
        }
        lines.push(row);
    }
    for (title, map) in [
        ("all steps", &result.summary),
        ("after an action (settle)", &result.settle_steps),
        ("wait MS lines", &result.wait_lines),
    ] {
        lines.push(String::new());
        lines.push(format!(
            "{title:<26}{:>8}{:>14}{:>11}{:>12}{:>13}{:>13}",
            "mean s", "saved/step s", "false act", "false wait", "decider req", "effective s"
        ));
        for a in WAIT_APPROACHES {
            if let Some(s) = map.get(a) {
                lines.push(format!(
                    "  {a:<24}{:>8.3}{:>14.3}{:>11}{:>12}{:>13}{:>13.3}",
                    s.mean_wait_s,
                    s.saved_per_step_s,
                    s.false_act,
                    s.false_wait,
                    s.decider_requests,
                    s.effective_mean_s
                ));
            }
        }
    }
    let p = &result.params;
    lines.push(format!(
        "\n{} steps; decider stub {} ms, wrong {} in 10; false wait = acted > {} s after ready; effective adds {} s per false act.",
        names.len(),
        p.decide_ms,
        p.flip_per_10,
        p.tolerance_s,
        p.turn_s
    ));
    lines.join("\n")
}

// ===========================================================================
// 4. Latency release gate (scripts/latency_bench.py)
// ===========================================================================

/// Required minimum runs per loop task (`latency_bench.RUNS_PER_TASK`).
pub const LATENCY_RUNS_PER_TASK: usize = 20;
/// Stub planner TTFT (ms) from `scripts/route_probe.py` warm median (`2026-12-25`).
pub const LATENCY_TTFT_MS: u64 = 480;
/// Stub decider latency (ms) from `scripts/route_probe.py` warm median (`2026-12-25`).
pub const LATENCY_DECIDE_MS: u64 = 177;
/// Release gate target for request-to-first-action p50 (ms).
pub const LATENCY_FIRST_ACTION_TARGET_MS: f64 = 1000.0;
/// Fixed arguments passed to `bench_speed.py` for loop measurements.
pub const LATENCY_LOOP_ARGS: &[&str] = &[
    "--loop",
    "--stt-ms",
    "0",
    "--jitter",
    "0",
    "--endpoint",
    "release:0",
];
/// Human-readable description of the stub timings.
pub const LATENCY_STUB_SOURCE: &str = "text-only warm medians from scripts/route_probe.py, 2026-12-25: default planner openrouter:anthropic/claude-haiku-5.5 first token 480 ms, default decider openai:gpt-6-luna 177 ms; a screenshot in the request adds time not included";
/// Standard hotkey overlay note (`latency_bench.HOTKEY`).
pub const LATENCY_HOTKEY_STATUS: &str = "not measured";
pub const LATENCY_HOTKEY_WHY: &str = "needs the Mac app's overlay window and a real key press; on the host Mac that would open windows and post keys during the user's session, so it runs only in the suite's macOS VM";

/// Provenance label embedded in every baseline record (`latency_bench.LABEL`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatorLabel {
    pub kind: String,
    pub not_a_real_model_run: bool,
    pub model: String,
    pub stub_delay_ms: f64,
    pub stub_decider_ms: f64,
    pub stub_source: String,
    pub measures: String,
}

impl Default for SimulatorLabel {
    fn default() -> Self {
        Self {
            kind: "simulator".to_string(),
            not_a_real_model_run: true,
            model: "stub".to_string(),
            stub_delay_ms: LATENCY_TTFT_MS as f64,
            stub_decider_ms: LATENCY_DECIDE_MS as f64,
            stub_source: LATENCY_STUB_SOURCE.to_string(),
            measures: "Freefall's own time with stand-in model and decider at fixed waits, not any model's speed".to_string(),
        }
    }
}

/// Per-task summary inside [`LatencySummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyTaskSummary {
    pub ok: usize,
    pub runs: usize,
    pub steps: PercentileStats,
    pub task_ms: PercentileStats,
}

/// Per-part summary map inside [`LatencySummary`] (ordered key names matching `latency_bench.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySummary {
    pub step_ms: PercentileStats,
    pub first_action_ms: PercentileStats,
    pub task_ms: PercentileStats,
    pub success: String,
    pub tasks: BTreeMap<String, LatencyTaskSummary>,
    pub parts: BTreeMap<String, PercentileStats>,
    pub launch_ready_ms: PercentileStats,
    pub hotkey_overlay_status: String,
}

/// Aggregates loop and launch benchmark results (`latency_bench.summarize`).
pub fn summarize_latency(
    loop_results: &BTreeMap<String, Vec<SpeedRunResult>>,
    launch_runs: &[LaunchRunResult],
) -> LatencySummary {
    let mut all_runs = Vec::new();
    let mut tasks = BTreeMap::new();
    let mut first_actions = Vec::new();
    let mut all_steps = Vec::new();
    let mut task_ms_all = Vec::new();
    let mut capture_all = Vec::new();
    let mut encode_all = Vec::new();
    let mut idle_all = Vec::new();
    let mut shots_all = Vec::new();
    let mut prefix_all = Vec::new();
    let mut repeat_all = Vec::new();
    let mut twice_all = Vec::new();
    let mut has_calls = false;

    for (name, rs) in loop_results {
        let ok = rs.iter().filter(|r| r.ok).count();
        let mut t_steps = Vec::new();
        let mut t_ms = Vec::new();
        for r in rs {
            all_runs.push(r);
            if let (Some(a), Some(e)) = (r.action_ms, r.endpoint_ms) {
                first_actions.push(a - e);
            }
            capture_all.extend_from_slice(&r.capture_ms);
            encode_all.extend_from_slice(&r.encode_ms);
            if let Some(lr) = &r.loop_report {
                t_steps.push(lr.steps.len() as f64);
                if let Some(tm) = lr.task_ms {
                    t_ms.push(tm);
                    task_ms_all.push(tm);
                }
                if let Some(im) = lr.idle_ms {
                    idle_all.push(im);
                }
                if !lr.steps.is_empty()
                    && let Some(mf) = r.model_frames
                {
                    shots_all.push(mf as f64 / lr.steps.len() as f64);
                }
                for s in &lr.steps {
                    all_steps.push(s);
                }
            }
            if let Some(mc) = &r.model_calls {
                has_calls = true;
                prefix_all.extend_from_slice(&mc.prefix_kept);
                repeat_all.push(mc.repeat_images as f64);
                twice_all.push(mc.same_frame_twice as f64);
            }
        }
        tasks.insert(
            name.clone(),
            LatencyTaskSummary {
                ok,
                runs: rs.len(),
                steps: PercentileStats::from_values(&t_steps, 1),
                task_ms: PercentileStats::from_values(&t_ms, 1),
            },
        );
    }

    let ok_total = all_runs.iter().filter(|r| r.ok).count();
    let mut parts = BTreeMap::new();
    parts.insert(
        "capture_ms".to_string(),
        PercentileStats::from_values(&capture_all, 1),
    );
    parts.insert(
        "encode_ms".to_string(),
        PercentileStats::from_values(&encode_all, 1),
    );
    parts.insert(
        "frame_age_ms".to_string(),
        PercentileStats::from_values(
            &all_steps
                .iter()
                .filter_map(|s| s.frame_age_ms)
                .collect::<Vec<_>>(),
            1,
        ),
    );
    parts.insert(
        "model_ms".to_string(),
        PercentileStats::from_values(
            &all_steps
                .iter()
                .filter_map(|s| s.model_ms)
                .collect::<Vec<_>>(),
            1,
        ),
    );
    parts.insert(
        "action_ms".to_string(),
        PercentileStats::from_values(
            &all_steps
                .iter()
                .flat_map(|s| s.action_ms.iter().copied())
                .collect::<Vec<_>>(),
            1,
        ),
    );
    parts.insert(
        "app_ms".to_string(),
        PercentileStats::from_values(
            &all_steps
                .iter()
                .flat_map(|s| s.app_ms.iter().copied())
                .collect::<Vec<_>>(),
            1,
        ),
    );
    parts.insert(
        "verify_ms".to_string(),
        PercentileStats::from_values(
            &all_steps
                .iter()
                .filter_map(|s| s.verify_ms)
                .collect::<Vec<_>>(),
            1,
        ),
    );
    parts.insert(
        "idle_ms".to_string(),
        PercentileStats::from_values(&idle_all, 1),
    );
    parts.insert(
        "screenshots_per_step".to_string(),
        PercentileStats::from_values(&shots_all, 1),
    );
    if has_calls {
        parts.insert(
            "prompt_prefix_kept".to_string(),
            PercentileStats::from_values(&prefix_all, 1),
        );
        parts.insert(
            "repeat_images_per_task".to_string(),
            PercentileStats::from_values(&repeat_all, 1),
        );
        parts.insert(
            "requests_with_a_frame_twice".to_string(),
            PercentileStats::from_values(&twice_all, 1),
        );
    }

    LatencySummary {
        step_ms: PercentileStats::from_values(
            &all_steps
                .iter()
                .filter_map(|s| s.step_ms)
                .collect::<Vec<_>>(),
            1,
        ),
        first_action_ms: PercentileStats::from_values(&first_actions, 1),
        task_ms: PercentileStats::from_values(&task_ms_all, 1),
        success: format!("{ok_total}/{}", all_runs.len()),
        tasks,
        parts,
        launch_ready_ms: PercentileStats::from_values(
            &launch_runs
                .iter()
                .filter_map(|r| r.ready_ms)
                .collect::<Vec<_>>(),
            1,
        ),
        hotkey_overlay_status: LATENCY_HOTKEY_STATUS.to_string(),
    }
}

/// Isolated harness specification (`latency_bench.PARTS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatencyPartSpec {
    pub name: &'static str,
    pub metric: &'static str,
    pub where_note: Option<&'static str>,
    pub bench_args: &'static [&'static str],
    pub keys: &'static [&'static str],
}

/// Returns all 11 isolated part specs from `latency_bench.PARTS`.
pub fn latency_part_specs() -> &'static [LatencyPartSpec] {
    const ANSWER_ARGS: &[&str] = &[
        "--scenario",
        "answer",
        "--stt-ms",
        "0",
        "--jitter",
        "0",
        "--endpoint",
        "release:0",
    ];
    const LAUNCH_ARGS: &[&str] = &["--launch"];
    &[
        LatencyPartSpec {
            name: "hotkey-overlay",
            metric: "hotkey press to overlay shown",
            where_note: Some("suite macOS VM (app window and key press)"),
            bench_args: &[],
            keys: &[],
        },
        LatencyPartSpec {
            name: "launch-ready",
            metric: "brain process start to first frame sent",
            where_note: None,
            bench_args: LAUNCH_ARGS,
            keys: &["launch_ready_ms"],
        },
        LatencyPartSpec {
            name: "capture",
            metric: "per frame capture and encode; screenshots to models per step",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["capture_ms", "encode_ms", "screenshots_per_step"],
        },
        LatencyPartSpec {
            name: "perception",
            metric: "frame age at the model request (waiting for the element table)",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["frame_age_ms"],
        },
        LatencyPartSpec {
            name: "planner-prompt",
            metric: "planner accuracy and first-token time with the real system prompt on fixture frames",
            where_note: Some(
                "the suite macOS VM with a real small model, or text-only prompts on the host",
            ),
            bench_args: &[],
            keys: &[],
        },
        LatencyPartSpec {
            name: "model-call",
            metric: "model request to its last command line",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["model_ms"],
        },
        LatencyPartSpec {
            name: "action",
            metric: "command line to input posted (gate, decision); input to changed frame",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["action_ms", "app_ms"],
        },
        LatencyPartSpec {
            name: "verify",
            metric: "last input of a step to the next request or the end",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["verify_ms"],
        },
        LatencyPartSpec {
            name: "loop-control",
            metric: "per step and idle time per task",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["step_ms", "idle_ms"],
        },
        LatencyPartSpec {
            name: "first-action",
            metric: "end of the request to the first input acknowledged (a path that need not wait for the planner)",
            where_note: None,
            bench_args: LATENCY_LOOP_ARGS,
            keys: &["first_action_ms"],
        },
        LatencyPartSpec {
            name: "answer-card",
            metric: "end of the request to the written answer: its first words on the card (answer_ms), the whole answer (answer_full_ms)",
            where_note: None,
            bench_args: ANSWER_ARGS,
            keys: &["answer_ms", "answer_full_ms"],
        },
    ]
}

/// Recorded release baseline (`latency_bench.file_for`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyBaseline {
    #[serde(flatten)]
    pub label: SimulatorLabel,
    pub ref_name: String,
    pub commit: String,
    pub summary: LatencySummary,
}

/// Checks whether a recorded baseline satisfies release-gate integrity rules (`latency_bench.problems`).
pub fn baseline_problems(data: &LatencyBaseline, ref_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let expected = SimulatorLabel::default();
    if data.label != expected {
        if data.label.kind != expected.kind {
            out.push(format!(
                "kind is {:?}, want {:?}",
                data.label.kind, expected.kind
            ));
        }
        if data.label.not_a_real_model_run != expected.not_a_real_model_run {
            out.push(format!(
                "not_a_real_model_run is {}, want {}",
                data.label.not_a_real_model_run, expected.not_a_real_model_run
            ));
        }
        if data.label.model != expected.model {
            out.push(format!(
                "model is {:?}, want {:?}",
                data.label.model, expected.model
            ));
        }
        if (data.label.stub_delay_ms - expected.stub_delay_ms).abs() > 1e-9 {
            out.push(format!(
                "stub_delay_ms is {}, want {}",
                data.label.stub_delay_ms, expected.stub_delay_ms
            ));
        }
        if (data.label.stub_decider_ms - expected.stub_decider_ms).abs() > 1e-9 {
            out.push(format!(
                "stub_decider_ms is {}, want {}",
                data.label.stub_decider_ms, expected.stub_decider_ms
            ));
        }
    }
    if let Some(&(_, expected_commit)) = FREEFALL_RELEASES.iter().find(|&&(r, _)| r == ref_name)
        && data.commit != expected_commit
    {
        out.push(format!(
            "commit {} is not {ref_name}'s {expected_commit}",
            data.commit
        ));
    }
    let s = &data.summary;
    for (key, stat) in [
        ("step_ms", s.step_ms),
        ("first_action_ms", s.first_action_ms),
        ("task_ms", s.task_ms),
        ("launch_ready_ms", s.launch_ready_ms),
    ] {
        if stat.p50.is_none_or(|v| v == 0.0) {
            out.push(format!("no {key}"));
        }
    }
    for (name, t) in &s.tasks {
        if t.runs < LATENCY_RUNS_PER_TASK {
            out.push(format!(
                "{name}: {} runs, want {LATENCY_RUNS_PER_TASK}",
                t.runs
            ));
        }
        if t.ok < t.runs {
            out.push(format!("{name}: {}/{} succeeded", t.ok, t.runs));
        }
    }
    if s.tasks.len() < 3 {
        out.push("fewer than three loop tasks".to_string());
    }
    out
}

/// Checks whether `head` passes the latency release gate against `base` (`latency_bench.faster`).
pub fn check_faster(base: &LatencySummary, head: &LatencySummary) -> Vec<String> {
    let mut out = Vec::new();
    for (q, b, h) in [
        ("p50", base.step_ms.p50, head.step_ms.p50),
        ("p95", base.step_ms.p95, head.step_ms.p95),
    ] {
        if !matches!((b, h), (Some(bv), Some(hv)) if hv < bv) {
            out.push(format!(
                "per step {q}: {} ms is not faster than {} ms",
                fmt_ms_latency(h),
                fmt_ms_latency(b)
            ));
        }
    }
    let fa = head.first_action_ms.p50;
    if !fa.is_some_and(|v| v < LATENCY_FIRST_ACTION_TARGET_MS) {
        out.push(format!(
            "request to first action p50: {} ms, target under {LATENCY_FIRST_ACTION_TARGET_MS:.0} ms",
            fmt_ms_latency(fa)
        ));
    }
    out
}

/// Pools task maps across multiple alternate rounds (`latency_bench.pooled`).
pub fn pooled_task_runs<T: Clone>(rounds: &[BTreeMap<String, Vec<T>>]) -> BTreeMap<String, Vec<T>> {
    let mut out: BTreeMap<String, Vec<T>> = BTreeMap::new();
    for round in rounds {
        for (task, runs) in round {
            out.entry(task.clone())
                .or_default()
                .extend(runs.iter().cloned());
        }
    }
    out
}

/// Result of the ABBA alternate-round noise gate (`latency_bench.alternate_verdict`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlternateVerdict {
    pub gaps: Vec<String>,
    pub gap_ms: Option<f64>,
    pub spread_ms: Option<f64>,
    pub rounds_faster: usize,
    pub rounds: usize,
}

/// Evaluates whether pooled head wins in all rounds but one and beats ref's own round spread.
pub fn alternate_verdict(
    ref_name: &str,
    ref_rounds: &[LatencySummary],
    head_rounds: &[LatencySummary],
    pooled_ref: &LatencySummary,
    pooled_head: &LatencySummary,
) -> AlternateVerdict {
    let rounds = ref_rounds.len();
    let wins = ref_rounds
        .iter()
        .zip(head_rounds.iter())
        .filter(|(r, h)| {
            matches!(
                (r.step_ms.p50, h.step_ms.p50),
                (Some(rv), Some(hv)) if hv < rv
            )
        })
        .count();
    let gap = match (pooled_ref.step_ms.p50, pooled_head.step_ms.p50) {
        (Some(b), Some(h)) => Some(b - h),
        _ => None,
    };
    let mut min_p50: Option<f64> = None;
    let mut max_p50: Option<f64> = None;
    for p in ref_rounds.iter().filter_map(|r| r.step_ms.p50) {
        min_p50 = Some(min_p50.map_or(p, |m| m.min(p)));
        max_p50 = Some(max_p50.map_or(p, |m| m.max(p)));
    }
    let spread = match (min_p50, max_p50) {
        (Some(lo), Some(hi)) => Some(hi - lo),
        _ => None,
    };
    let mut gaps = check_faster(pooled_ref, pooled_head);
    if rounds > 0 && wins < rounds.saturating_sub(1) {
        gaps.push(format!(
            "per step p50: this checkout is faster in {wins} of {rounds} rounds, want {} or more",
            rounds.saturating_sub(1)
        ));
    }
    if !matches!((gap, spread), (Some(g), Some(s)) if g > s) {
        gaps.push(format!(
            "per step p50: the pooled lead {} ms is not larger than the spread of {ref_name}'s round p50s, {} ms",
            fmt_ms_latency(gap),
            fmt_ms_latency(spread)
        ));
    }
    AlternateVerdict {
        gaps,
        gap_ms: gap,
        spread_ms: spread,
        rounds_faster: wins,
        rounds,
    }
}

/// One approach inside `benchmarks/latency/parts.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartApproach {
    pub name: String,
    pub p50_ms: Option<f64>,
}

/// One row of `benchmarks/latency/parts.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartRegistryEntry {
    pub part: String,
    pub approaches: Vec<PartApproach>,
    pub winner: Option<String>,
    pub command: String,
}

/// Validates the per-part registry (`latency_bench.parts_problems`).
pub fn parts_problems(entries: &[PartRegistryEntry]) -> Vec<String> {
    let mut out = Vec::new();
    if entries.is_empty() {
        out.push("no parts in benchmarks/latency/parts.json".to_string());
        return out;
    }
    for p in entries {
        let measured = p.approaches.iter().filter(|a| a.p50_ms.is_some()).count();
        if measured < 2 {
            out.push(format!(
                "{}: {measured} approach(es) measured, want 2 or more",
                p.part
            ));
        }
        if p.winner.as_deref().is_none_or(str::is_empty) {
            out.push(format!("{}: no winner yet", p.part));
        }
    }
    out
}

/// Formats the baseline / comparison markdown table (`latency_bench.table`).
pub fn format_latency_table(
    base: &LatencySummary,
    head: Option<&LatencySummary>,
    names: (&str, &str),
) -> String {
    let mut rows: Vec<(String, PercentileStats, Option<PercentileStats>)> = vec![
        (
            "per step".to_string(),
            base.step_ms,
            head.map(|h| h.step_ms),
        ),
        (
            "request to first action".to_string(),
            base.first_action_ms,
            head.map(|h| h.first_action_ms),
        ),
        ("task".to_string(), base.task_ms, head.map(|h| h.task_ms)),
    ];
    for (k, b_stat) in &base.parts {
        let label = format!(
            "part: {}",
            k.strip_suffix("_ms").unwrap_or(k).replace('_', " ")
        );
        rows.push((label, *b_stat, head.and_then(|h| h.parts.get(k).copied())));
    }
    rows.push((
        "launch to ready".to_string(),
        base.launch_ready_ms,
        head.map(|h| h.launch_ready_ms),
    ));

    let mut lines = vec![
        format!(
            "| ms | {} p50 | p95{} |",
            names.0,
            if head.is_some() {
                format!(" | {} p50 | p95", names.1)
            } else {
                String::new()
            }
        ),
        format!(
            "|---|---:|---:{}|",
            if head.is_some() { "|---:|---:" } else { "" }
        ),
    ];
    for (label, b, h_opt) in rows {
        let mut line = format!(
            "| {label} | {} | {}",
            fmt_ms_latency(b.p50),
            fmt_ms_latency(b.p95)
        );
        if let Some(h) = h_opt {
            line.push_str(&format!(
                " | {} | {}",
                fmt_ms_latency(h.p50),
                fmt_ms_latency(h.p95)
            ));
        } else if head.is_some() {
            line.push_str(" | - | -");
        }
        line.push_str(" |");
        lines.push(line);
    }
    lines.push(format!(
        "| hotkey to overlay | {LATENCY_HOTKEY_STATUS} | |{}",
        if head.is_some() { " | |" } else { "" }
    ));
    lines.join("\n")
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pct_merged_ms_and_sha1() {
        assert_eq!(pct(&[], 0.5), None);
        assert_eq!(pct(&[10.0], 0.95), Some(10.0));
        assert!((pct(&[1.0, 2.0, 3.0, 4.0], 0.5).unwrap() - 2.5).abs() < 1e-9);
        assert!((pct(&[0.0, 100.0], 0.95).unwrap() - 95.0).abs() < 1e-9);
        assert_eq!(fmt_ms_gate(None), "-");
        assert_eq!(fmt_ms_gate(Some(3.456)), "3.46");
        assert_eq!(fmt_ms_gate(Some(123.4)), "123");
        assert_eq!(fmt_ms_latency(Some(4.56)), "4.6");
        assert_eq!(fmt_ms_latency(Some(480.2)), "480");

        let merged = merged_ms(&[(0.0, 1.0), (0.5, 2.0), (3.0, 4.0), (5.0, 4.0)]);
        assert!((merged - 3000.0).abs() < 1e-9);

        // Known SHA-1("abc")[:12] == "a9993e364706"
        assert_eq!(sha1_hex12(b"abc"), "a9993e364706");
        assert_eq!(sha1_hex12(b""), "da39a3ee5e6b");
    }

    #[test]
    fn gate_verdicts_score_all_eight_mail_pairs_cleanly() {
        let pairs = build_gate_frames();
        assert_eq!(pairs.len(), 9);
        let verdicts = eval_gate_verdicts(&pairs);
        assert_eq!(verdicts.scored, 8);
        assert_eq!(
            verdicts.wrong, 0,
            "unexpected wrong verdicts: {:?}",
            verdicts.pairs
        );
        assert!(!verdicts.pairs["same frame"].changed);
        assert!(!verdicts.pairs["caret blink"].changed);
        assert!(verdicts.pairs["typed one character"].changed);
        assert!(verdicts.pairs["typed, caret moved"].changed);
        assert!(verdicts.pairs["label update"].changed);
        assert!(verdicts.pairs["checkbox ticked"].changed);
        assert!(verdicts.pairs["toast"].changed);
        assert!(verdicts.pairs["new page"].changed);
    }

    #[test]
    fn gate_check_ms_and_simulated_changed_report() {
        let pairs = build_gate_frames();
        let timing = eval_gate_check_ms(&pairs, 3);
        assert_eq!(timing.idle.n, 3);
        assert_eq!(timing.small_change.n, 3);
        assert_eq!(timing.broad_change.n, 3);

        let changed = simulate_gate_changed(&pairs, 4, 1, 4.0, 1.5, 2.0);
        assert_eq!(changed.per_pair.len(), 5);
        for rep in changed.per_pair.values() {
            assert_eq!(rep.changed_within_cap_ok, 4);
            assert_eq!(rep.changed_within_cap_total, 4);
        }
        assert_eq!(changed.all_miss_as_cap.n, 20);
        let rendered = format_gate_report(
            "unit",
            &GateBenchReport {
                verdicts: eval_gate_verdicts(&pairs),
                check_ms: timing,
                changed,
            },
        );
        assert!(rendered.contains("wrong verdicts 0/8"));
    }

    #[test]
    fn speed_wire_header_scenarios_and_fixture_state_machine() {
        let hdr = SpeedWireHeader {
            kind: 2,
            ts_s: 1.25,
            seq: 42,
        };
        let raw = hdr.pack();
        assert_eq!(raw.len(), 13);
        assert_eq!(SpeedWireHeader::unpack(&raw), hdr);

        assert_eq!(core_speed_scenarios().len(), 5);
        assert_eq!(loop_speed_scenarios().len(), 3);
        assert_eq!(loop_extra_scenarios().len(), 4);
        assert_eq!(answer_extra_scenarios().len(), 1);
        assert_eq!(all_speed_scenarios().len(), 13);
        assert!(is_loopish_scenario("loop-search"));
        assert!(!is_loopish_scenario("search"));

        let mut fx = BenchFixture::new(true);
        assert!(!fx.goal("search"));
        assert!(fx.apply("type #1 \"Jev\""));
        assert!(fx.apply("press #2"));
        assert!(fx.goal("search"));
        assert_eq!(fx.elements().len(), 8);

        assert!(fx.apply("press #5"));
        assert!(fx.goal("open"));
        assert!(fx.apply("press #8"));
        assert!(fx.menu_open);
        assert_eq!(fx.elements().len(), 10);
        assert!(fx.apply("press #10"));
        assert!(fx.goal("menu"));
        assert!(!fx.menu_open);

        let frame = fx.draw();
        assert_eq!((frame.width, frame.height), (SPEED_W, SPEED_H));
    }

    #[test]
    fn speed_card_consistency_model_stats_and_audio_helpers() {
        assert!(card_consistent(&[
            CardEvent::Partial("It".into()),
            CardEvent::Partial("It says".into()),
            CardEvent::Whole("It says No search yet.".into()),
        ]));
        assert!(card_consistent(&[
            CardEvent::Partial("Oops".into()),
            CardEvent::Withdrawn,
            CardEvent::Whole("Real answer".into()),
        ]));
        assert!(!card_consistent(&[CardEvent::Partial("dangling".into())]));
        assert!(!card_consistent(&[
            CardEvent::Partial("Hello".into()),
            CardEvent::Whole("World".into()),
        ]));

        let calls = vec![
            ModelCall {
                who: ModelCaller::Planner,
                text: "system:A\0user:B".into(),
                system: "A".into(),
                images: vec!["h1".into()],
                seqs: vec![1],
            },
            ModelCall {
                who: ModelCaller::Planner,
                text: "system:A\0user:B\0turn:2".into(),
                system: "A".into(),
                images: vec!["h1".into(), "h2".into()],
                seqs: vec![1, 1],
            },
            ModelCall {
                who: ModelCaller::Decider,
                text: "risk".into(),
                system: String::new(),
                images: vec!["h2".into()],
                seqs: vec![2],
            },
        ];
        let stats = model_call_stats(&calls);
        assert_eq!(stats.planner_calls, 2);
        assert_eq!(stats.decider_calls, 1);
        assert_eq!(stats.prefix_kept, vec![1.0]);
        assert_eq!(stats.system_same, 2);
        assert_eq!(stats.images_sent, 4);
        assert_eq!(stats.images_unique, 2);
        assert_eq!(stats.repeat_images, 2);
        assert_eq!(stats.same_frame_twice, 1);

        let mut shown = BTreeMap::new();
        shown.insert(1, false);
        shown.insert(3, true);
        assert!(!shown_goal(&shown, &[1]));
        assert!(shown_goal(&shown, &[1, 3]));
        assert!(shown_goal(&shown, &[99]));

        let mut rng = SeededRng::new(1);
        let n = generate_noise(2400, &mut rng, 30.0);
        assert!(rms_dbfs(&n) < -50.0);
        let f = generate_fan(4800, &mut rng, 600.0);
        assert!(rms_dbfs(&f) > -45.0);
        assert!(socket_fits("/tmp/ffb-12345678", 8793));
        assert!(!socket_fits(&"/a".repeat(60), 8793));

        let mut tone = vec![0_i16; SPEED_RATE as usize];
        for s in &mut tone[..SPEED_RATE as usize / 2] {
            *s = 12_000;
        }
        assert!((last_voiced_s(&tone, SPEED_RATE, -40.0) - 0.5).abs() < 0.025);
    }

    #[test]
    fn speed_loop_steps_computes_spans_and_cancelled_turns() {
        let events = vec![
            SessionEvent::TaskStart { t: 0.0 },
            SessionEvent::Turn {
                turn: 1,
                request_t: Some(0.1),
                frame_t: Some(0.05),
            },
            SessionEvent::Timing {
                turn: 1,
                line_done_t: Some(0.6),
                dispatched_t: Some(0.65),
                dispatch_ms: Some(50.0),
                app_response_ms: Some(150.0),
            },
            SessionEvent::TurnDone { turn: 1, t: 0.7 },
            SessionEvent::Decision {
                t: 0.9,
                ms: Some(100.0),
            },
            SessionEvent::Turn {
                turn: 2,
                request_t: Some(0.8),
                frame_t: Some(0.75),
            },
            SessionEvent::RunDone {
                t: 1.0,
                status: Some("done".into()),
            },
        ];
        let report = compute_loop_steps(&events);
        assert_eq!(report.steps.len(), 1);
        assert_eq!(report.cancelled_turns, 1);
        assert_eq!(report.decider_calls, 1);
        assert_eq!(report.status.as_deref(), Some("done"));
        assert_eq!(report.steps[0].frame_age_ms, Some(50.0));
        assert_eq!(report.steps[0].model_ms, Some(500.0));
        assert_eq!(report.steps[0].verify_ms, Some(350.0));
        assert_eq!(report.steps[0].step_ms, Some(900.0));
        assert_eq!(report.task_ms, Some(1000.0));
        assert_eq!(report.idle_ms, Some(250.0));
    }

    #[test]
    fn wait_bench_runs_all_20_scenarios_across_all_4_approaches() {
        let res = run_wait_bench(200.0, 0, 0.5, 2.0);
        assert_eq!(res.rows.len(), 20 * 4);
        assert_eq!(res.summary.len(), 4);
        assert_eq!(res.summary["fixed"].steps, 20);
        assert_eq!(res.summary["local"].steps, 20);
        assert_eq!(res.summary["decision"].steps, 20);
        assert_eq!(res.summary["hybrid"].steps, 20);
        // Zero-flip decision should never false-act on page_load_spinner.
        let decision_spinner = res
            .rows
            .iter()
            .find(|r| r.scenario == "page_load_spinner" && r.approach == "decision")
            .unwrap();
        assert_eq!(decision_spinner.verdict, WaitVerdict::Ok);
        // At decide_ms=200, hybrid's first early_wait hits early_wait_rule()'s 1.3s cap at
        // 0.25 + 0.20 + 1.30 = 1.75s right on the no-truth frame before the 2.0s finish,
        // while at the measured 177ms decider median both hybrid and decision succeed.
        let hybrid_blank = res
            .rows
            .iter()
            .find(|r| r.scenario == "page_load_blank" && r.approach == "hybrid")
            .unwrap();
        assert_eq!(hybrid_blank.verdict, WaitVerdict::Ok);
        let res_177 = run_wait_bench(LATENCY_DECIDE_MS as f64, 0, 0.5, 2.0);
        let hybrid_spinner = res_177
            .rows
            .iter()
            .find(|r| r.scenario == "page_load_spinner" && r.approach == "hybrid")
            .unwrap();
        assert_eq!(hybrid_spinner.verdict, WaitVerdict::Ok);
        // Pixel wait lines keep full wait across every approach.
        let pixel_wl = res
            .rows
            .iter()
            .find(|r| r.scenario == "wait_line_page_load" && r.approach == "hybrid")
            .unwrap();
        assert!((pixel_wl.act_t - 2.0).abs() < 1e-6);

        let table = format_wait_table(&res);
        assert!(table.contains("20 steps;"));
        assert!(table.contains("page_load_spinner"));
        assert!(table.contains("spinner_forever"));
    }

    #[test]
    fn latency_summary_baseline_checks_and_alternate_verdict() {
        let make_run = |task_ms: f64, step_ms: f64, first_act: f64| SpeedRunResult {
            ok: true,
            endpoint_ms: Some(0.0),
            feedback_ms: Some(first_act),
            pointer_ms: Some(first_act),
            action_ms: Some(first_act),
            answer_ms: None,
            answer_full_ms: None,
            done_ms: Some(task_ms),
            planner_turns: 2,
            model_frames: Some(2),
            capture_ms: vec![2.0],
            encode_ms: vec![3.0],
            loop_report: Some(LoopStepsReport {
                steps: vec![LoopStep {
                    frame_age_ms: Some(10.0),
                    model_ms: Some(480.0),
                    action_ms: vec![20.0],
                    app_ms: vec![150.0],
                    verify_ms: Some(50.0),
                    step_ms: Some(step_ms),
                    commands: 1,
                }],
                task_ms: Some(task_ms),
                idle_ms: Some(40.0),
                cancelled_turns: 0,
                decider_calls: 1,
                decision_ms: vec![177.0],
                status: Some("done".into()),
            }),
            model_calls: Some(ModelCallStats {
                planner_calls: 2,
                decider_calls: 1,
                prefix_kept: vec![1.0],
                system_same: 2,
                images_sent: 2,
                images_unique: 2,
                repeat_images: 0,
                same_frame_twice: 0,
            }),
        };

        let mut base_tasks = BTreeMap::new();
        let mut head_tasks = BTreeMap::new();
        for name in ["loop-search", "loop-open", "loop-menu"] {
            base_tasks.insert(name.to_string(), vec![make_run(1800.0, 900.0, 650.0); 20]);
            head_tasks.insert(name.to_string(), vec![make_run(1400.0, 700.0, 520.0); 20]);
        }
        let launch = vec![LaunchRunResult {
            listening_ms: Some(120.0),
            session_ms: Some(150.0),
            ready_ms: Some(210.0),
        }];
        let base_s = summarize_latency(&base_tasks, &launch);
        let head_s = summarize_latency(&head_tasks, &launch);

        let base = LatencyBaseline {
            label: SimulatorLabel::default(),
            ref_name: "v0.3.1".into(),
            commit: FREEFALL_RELEASES[0].1.into(),
            summary: base_s.clone(),
        };
        assert!(baseline_problems(&base, "v0.3.1").is_empty());
        assert!(check_faster(&base_s, &head_s).is_empty());
        assert!(!check_faster(&head_s, &base_s).is_empty());

        let alt_ok = alternate_verdict(
            "v0.3.1",
            &[base_s.clone(), base_s.clone(), base_s.clone()],
            &[head_s.clone(), head_s.clone(), head_s.clone()],
            &base_s,
            &head_s,
        );
        assert!(alt_ok.gaps.is_empty());
        assert_eq!(alt_ok.rounds_faster, 3);
        assert_eq!(alt_ok.gap_ms, Some(200.0));
        assert_eq!(alt_ok.spread_ms, Some(0.0));

        assert_eq!(latency_part_specs().len(), 11);
        assert!(!parts_problems(&[]).is_empty());
        let tbl = format_latency_table(&base_s, Some(&head_s), ("v0.3.1", "this checkout"));
        assert!(tbl.contains("per step"));
        assert!(tbl.contains("launch to ready"));
        assert!(tbl.contains("hotkey to overlay"));

        let speed_tbl = format_speed_table(&head_tasks);
        let loop_tbl = format_loop_table(&head_tasks);
        let calls_tbl = format_model_calls_table(&head_tasks);
        let launch_tbl = format_launch_table(&launch);
        assert!(speed_tbl.contains("loop-search"));
        assert!(loop_tbl.contains("loop-open"));
        assert!(calls_tbl.contains("loop-menu"));
        assert!(launch_tbl.contains("210"));
    }
}
