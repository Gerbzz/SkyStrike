//! Pure-Rust clean-room port of OpenSky's animated setup sky canvas (`opensky/app/sky.js`)
//! and full-screen click-through overlay mark controller (`opensky/app/overlay.js`).
//!
//! # Sky Scene (`sky.js`)
//! One normalized altitude number (`height` in `0.0..=1.0`) drives the entire setup backdrop:
//! - At `0.0`: night at the foot of the five ridged multifractal mountain layers, with 120
//!   twinkling stars and drifting valley mist.
//! - At `0.5`: climbing blue dawn with a rising horizon glow.
//! - At `1.0`: bright daylight above a scrolling 5x6 sea of procedural cloud puffs and a
//!   lower daylight veil.
//!
//! # Overlay Controller (`overlay.js`)
//! Pure-Rust state machine, geometry solver, animation sampler, and `tiny-skia` rasterizer for
//! OpenSky's full-screen overlay marks:
//! - Platform corner/pointer calibration (`win` / `windows` classes and tip-origin offsets).
//! - Native-pixel vs. `0..=1000` normalized coordinate resolution (`overlay_point`).
//! - Screen-clamped highlight boxes (`draw_box_rect`), SVG-equivalent lines (`draw_line_mark`),
//!   1-based number badges, auto-flipping callout labels/captions (via [`crate::os_label_place`]),
//!   and OpenSky's gliding/tapping peak pointer.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, GradientStop, LineCap, LineJoin, LinearGradient,
    Paint, Path, PathBuilder, Pixmap, PixmapPaint, Point, RadialGradient, Rect, SpreadMode, Stroke,
    Transform,
};

use crate::os_label_place::{
    BorderInsets, COORD_SCALE, CaptionPlacement, LabelPlacement, PlacementConfig, Point2, Rect2,
    Size2, VerticalSide, ViewBox, place_caption_with_insets, place_label_with_config,
};

// ============================================================================
// Sky constants (opensky/app/sky.js)
// ============================================================================

/// Logical canvas width of OpenSky's setup backdrop (`720 px`).
pub const SKY_LOGICAL_WIDTH: f64 = 720.0;

/// Logical canvas height of OpenSky's setup backdrop (`596 px`).
pub const SKY_LOGICAL_HEIGHT: f64 = 596.0;

/// Full fill/polygon vertical extent used inside `Sky::draw` (`600 px`).
pub const SKY_DRAW_HEIGHT: f64 = 600.0;

/// Vertical span of the main three-stop sky linear gradient (`470 px`).
pub const SKY_GRADIENT_HEIGHT: f64 = 470.0;

/// Maximum device pixel ratio applied to the sky backing buffer (`Math.min(2, devicePixelRatio)`).
pub const SKY_MAX_DPR: f64 = 2.0;

/// Duration of the cubic ease-out climb transition in milliseconds (`1400 ms`).
pub const SKY_CLIMB_DURATION_MS: f64 = 1_400.0;

/// Deterministic frozen timestamp (ms) drawn when `prefers-reduced-motion: reduce` is active.
pub const SKY_REDUCED_MOTION_TIME_MS: f64 = 52_000.0;

/// Minimum inter-frame interval in milliseconds (~30 FPS: `time - this.last > 30`).
pub const SKY_FRAME_INTERVAL_MS: f64 = 30.0;

/// Number of procedural twinkling stars rendered in the night/dusk sky.
pub const SKY_STAR_COUNT: usize = 120;

/// Horizontal height samples per mountain ridge (`0..=240`, step `3 px` across `720 px`).
pub const SKY_RIDGE_SAMPLES: usize = 241;

/// Horizontal pixel spacing between consecutive mountain ridge samples (`3 px`).
pub const SKY_RIDGE_STEP_X: f64 = 3.0;

/// Width in pixels of each procedural cloud puff canvas (`420 px`).
pub const PUFF_WIDTH: u32 = 420;

/// Height in pixels of each procedural cloud puff canvas (`200 px`).
pub const PUFF_HEIGHT: u32 = 200;

/// Number of radial blobs painted per color pass in [`puff_blobs`] (`64`).
pub const PUFF_BLOBS_PER_PASS: usize = 64;

/// Four procedural cloud puff seeds `(seed, flat)` matching `Sky::constructor`.
///
/// Indices `0..3` are volumetric clouds used in the above-cloud sea; index `3` is flat valley mist.
pub const PUFF_SPECS: [(f64, bool); 4] = [(5.0, false), (23.0, false), (61.0, false), (90.0, true)];

/// Depth interpolation weights from atmospheric haze toward near-peak ink across the 5 ridge rows.
pub const MOUNTAIN_DEPTH_WEIGHTS: [f64; 5] = [0.2, 0.42, 0.63, 0.83, 0.97];

/// Three altitude lighting keyframes (`0.0` night, `0.5` climbing dawn, `1.0` daylight above clouds).
pub const SKY_LIGHT_STOPS: [SkyLightStop; 3] = [
    SkyLightStop {
        top: [5.0, 10.0, 28.0],        // #050a1c
        middle: [14.0, 37.0, 84.0],    // #0e2554
        horizon: [58.0, 114.0, 180.0], // #3a72b4
        ink: [4.0, 8.0, 25.0],         // #040819
    },
    SkyLightStop {
        top: [8.0, 32.0, 90.0],         // #08205a
        middle: [29.0, 93.0, 192.0],    // #1d5dc0
        horizon: [143.0, 203.0, 246.0], // #8fcbf6
        ink: [5.0, 18.0, 51.0],         // #051233
    },
    SkyLightStop {
        top: [15.0, 91.0, 214.0],       // #0f5bd6
        middle: [73.0, 165.0, 248.0],   // #49a5f8
        horizon: [217.0, 242.0, 255.0], // #d9f2ff
        ink: [18.0, 60.0, 134.0],       // #123c86
    },
];

/// Static configuration for OpenSky's five parallax mountain ridge layers.
pub const MOUNTAIN_ROW_SPECS: [MountainRowSpec; 5] = [
    MountainRowSpec {
        base_y: 292.0,
        tall: 150.0,
        rate: 0.011,
        seed: 3.0,
    },
    MountainRowSpec {
        base_y: 342.0,
        tall: 140.0,
        rate: 0.0125,
        seed: 41.0,
    },
    MountainRowSpec {
        base_y: 396.0,
        tall: 128.0,
        rate: 0.0105,
        seed: 87.0,
    },
    MountainRowSpec {
        base_y: 462.0,
        tall: 112.0,
        rate: 0.0095,
        seed: 133.0,
    },
    MountainRowSpec {
        base_y: 540.0,
        tall: 96.0,
        rate: 0.008,
        seed: 211.0,
    },
];

/// RGB triplet for pure white used in horizon glow and ridge rim-light blending.
const WHITE_RGB: [f64; 3] = [255.0, 255.0, 255.0];

/// RGB triplet for twinkling star pixels (`rgba(225,240,255,...)`).
const STAR_RGB: [u8; 3] = [225, 240, 255];

/// RGB triplet for the lower above-clouds daylight veil (`rgba(236,247,255,...)`).
const VEIL_RGB: [u8; 3] = [236, 247, 255];

// ============================================================================
// Overlay constants (opensky/app/overlay.js + label.css + tokens.css)
// ============================================================================

/// Minimum screen-edge clearance in logical pixels for highlight boxes (`const edge = 4`).
pub const BOX_EDGE_MARGIN: f32 = 4.0;

/// Outward padding in logical pixels around a target rect for highlight boxes (`10 px`).
pub const BOX_OUTSET: f32 = 10.0;

/// Border thickness of `.box` marks in logical pixels (`border: 3px solid`).
pub const BOX_BORDER_WIDTH: f32 = 3.0;

/// Stroke thickness of `.line` marks in logical pixels (`stroke-width: 4`).
pub const LINE_STROKE_WIDTH: f32 = 4.0;

/// Width and height of a `.number` badge in logical pixels (`27px`, centered with `-13.5px`).
pub const NUMBER_BADGE_SIZE: f32 = 27.0;

/// SVG `viewBox` of OpenSky's gliding peak pointer (`overlay.js`: `viewBox="12 20 102 80"`).
pub const OVERLAY_POINTER_VIEWBOX: ViewBox = ViewBox {
    min_x: 12.0,
    min_y: 20.0,
    width: 102.0,
    height: 80.0,
};

/// SVG path data of OpenSky's gliding peak pointer (`overlay.js`).
pub const OVERLAY_POINTER_SVG_PATH: &str = "M18 87 65 29q4-5 7 1l37 57-38-24z";

/// Logical width and height of `.pointer` in `label.css` (`34px`).
pub const OVERLAY_POINTER_SIZE: f32 = 34.0;

/// Rotation of OpenSky's gliding peak pointer in degrees (`rotate(-38deg)`).
pub const OVERLAY_POINTER_ROTATION_DEG: f32 = -38.0;

/// Initial arrival offset applied the first time the pointer appears (`translate(40px, 60px)`).
pub const OVERLAY_POINTER_ENTRANCE_OFFSET: Point2 = Point2::new(40.0, 60.0);

/// Non-Windows pointer tip offset inside the `34x34` host box (`margin: -2px 0 0 -16px`).
pub const OVERLAY_POINTER_TIP_DEFAULT: Point2 = Point2::new(16.0, 2.0);

/// Windows pointer tip offset calibrated to the outer stroked peak (`--tip-x: 18.81px; --tip-y: 1.076px`).
pub const OVERLAY_POINTER_TIP_WINDOWS: Point2 = Point2::new(18.81, 1.076);

/// Quick pointer glide, fade-in, and tap duration in milliseconds (`--motion-quick: 200ms`).
pub const OVERLAY_POINTER_QUICK_MS: f64 = 200.0;

/// Slow pointer glide duration in milliseconds (`--motion-arrive: 700ms`).
pub const OVERLAY_POINTER_SLOW_MS: f64 = 700.0;

/// Scale factor reached at the midpoint (`50%`) of the pointer tap dip (`scale(0.78)`).
pub const OVERLAY_POINTER_TAP_SCALE: f32 = 0.78;

/// Mark entrance animation duration in milliseconds (`animation: arrive 500ms`).
pub const OVERLAY_MARK_ARRIVE_MS: f64 = 500.0;

/// CSS `--ease-out` cubic-bezier control points (`cubic-bezier(0.2, 0.8, 0.2, 1)`).
pub const OVERLAY_EASE_OUT: (f64, f64, f64, f64) = (0.2, 0.8, 0.2, 1.0);

/// Default OpenSky accent color (`--color-accent: #1763e6`).
pub const OVERLAY_COLOR_ACCENT: [u8; 4] = [0x17, 0x63, 0xE6, 0xFF];

/// Default OpenSky primary white outline (`--color-primary: #ffffff`).
pub const OVERLAY_COLOR_PRIMARY: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];

/// Default OpenSky soft glow halo (`--color-glow: #7cc4ff80`).
pub const OVERLAY_COLOR_GLOW: [u8; 4] = [0x7C, 0xC4, 0xFF, 0x80];

// ============================================================================
// Pure math & color helpers (sky.js + wave.js)
// ============================================================================

/// Parses a `#rrggbb` hex string into `[r, g, b]` channel values in `0.0..=255.0`.
///
/// Mirrors `const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));`.
pub fn parse_hex_rgb(hex: &str) -> Option<[f64; 3]> {
    let digits = hex.strip_prefix('#')?;
    if digits.len() != 6 || !digits.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&digits[0..2], 16).ok()?;
    let g = u8::from_str_radix(&digits[2..4], 16).ok()?;
    let b = u8::from_str_radix(&digits[4..6], 16).ok()?;
    Some([f64::from(r), f64::from(g), f64::from(b)])
}

/// Linearly interpolates two `[r, g, b]` triplets (`a + (b - a) * t`).
#[inline]
pub fn mix_rgb(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Formats an `[r, g, b]` triplet and `alpha` into OpenSky's `rgba(r,g,b,a)` string.
///
/// Mirrors `const css = (c, a = 1) => \`rgba(${c.map(Math.round)},${a})\`;`.
pub fn css_rgba(color: [f64; 3], alpha: f64) -> String {
    let r = color[0].round().clamp(0.0, 255.0) as u8;
    let g = color[1].round().clamp(0.0, 255.0) as u8;
    let b = color[2].round().clamp(0.0, 255.0) as u8;
    format!("rgba({r},{g},{b},{alpha})")
}

/// Converts a floating `[r, g, b]` triplet (`0..=255`) and `alpha` (`0..=1`) to RGBA bytes.
#[inline]
pub fn rgba_to_u8(color: [f64; 3], alpha: f64) -> [u8; 4] {
    [
        color[0].round().clamp(0.0, 255.0) as u8,
        color[1].round().clamp(0.0, 255.0) as u8,
        color[2].round().clamp(0.0, 255.0) as u8,
        (alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Clamped cubic Hermite smoothstep in `[0.0, 1.0]`.
///
/// Mirrors `smooth(from, to, x)` in `opensky/app/sky.js`.
#[inline]
pub fn smoothstep(from: f64, to: f64, x: f64) -> f64 {
    if (to - from).abs() <= f64::EPSILON {
        return if x >= to { 1.0 } else { 0.0 };
    }
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Cubic ease-out `1 - (1 - t)^3` for `t` clamped to `[0.0, 1.0]`.
#[inline]
pub fn ease_out_cubic(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    1.0 - (1.0 - c).powi(3)
}

/// Deterministic scalar hash in `[0.0, 1.0)` matching `opensky/app/wave.js`.
#[inline]
pub fn hash(n: f64) -> f64 {
    let s = (n * 127.1).sin() * 43_758.545_3;
    s - s.floor()
}

/// 1D value noise with cubic Hermite interpolation matching `opensky/app/wave.js`.
#[inline]
pub fn noise(x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    hash(i) * (1.0 - u) + hash(i + 1.0) * u
}

/// 6-octave ridged multifractal terrain profile matching `opensky/app/wave.js`.
pub fn ridge(x: f64, seed: f64) -> f64 {
    let mut value = 0.0;
    let mut size = 0.56;
    let mut rate = 1.0;
    for octave in 0..6 {
        let sample = noise(x * rate + seed + f64::from(octave) * 17.0);
        value += size * (1.0 - (2.0 * sample - 1.0).abs());
        size *= 0.46;
        rate *= 2.07;
    }
    value
}

/// Clamps `device_pixel_ratio` using OpenSky's `Math.min(2, devicePixelRatio) || 1` rule.
#[inline]
pub fn clamp_dpr(device_pixel_ratio: f64) -> f64 {
    if !device_pixel_ratio.is_finite() || device_pixel_ratio <= 0.0 {
        1.0
    } else {
        device_pixel_ratio.min(SKY_MAX_DPR)
    }
}

/// Computes the physical backing canvas dimensions `(width, height)` for the sky backdrop.
#[inline]
pub fn sky_backing_size(device_pixel_ratio: f64) -> (u32, u32) {
    let ratio = clamp_dpr(device_pixel_ratio);
    let width = (SKY_LOGICAL_WIDTH * ratio).round().max(1.0) as u32;
    let height = (SKY_LOGICAL_HEIGHT * ratio).round().max(1.0) as u32;
    (width, height)
}

/// Evaluates a CSS `cubic-bezier(x1, y1, x2, y2)` easing curve at normalized time `t` in `[0, 1]`.
pub fn cubic_bezier_ease(x1: f64, y1: f64, x2: f64, y2: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let sample_x = |u: f64| -> f64 {
        ((1.0 - 3.0 * x2 + 3.0 * x1) * u + (3.0 * x2 - 6.0 * x1)) * u * u + 3.0 * x1 * u
    };
    let sample_dx = |u: f64| -> f64 {
        (3.0 * (1.0 - 3.0 * x2 + 3.0 * x1) * u + 2.0 * (3.0 * x2 - 6.0 * x1)) * u + 3.0 * x1
    };
    let sample_y = |u: f64| -> f64 {
        ((1.0 - 3.0 * y2 + 3.0 * y1) * u + (3.0 * y2 - 6.0 * y1)) * u * u + 3.0 * y1 * u
    };

    // Newton-Raphson refinement with bisection fallback.
    let mut u = t;
    for _ in 0..8 {
        let err = sample_x(u) - t;
        if err.abs() < 1e-7 {
            return sample_y(u);
        }
        let d = sample_dx(u);
        if d.abs() < 1e-7 {
            break;
        }
        u = (u - err / d).clamp(0.0, 1.0);
    }

    let mut lo = 0.0;
    let mut hi = 1.0;
    u = t;
    for _ in 0..20 {
        let x = sample_x(u);
        if (x - t).abs() < 1e-7 {
            break;
        }
        if x < t {
            lo = u;
        } else {
            hi = u;
        }
        u = 0.5 * (lo + hi);
    }
    sample_y(u)
}

// ============================================================================
// Sky data structures & procedural generators (opensky/app/sky.js)
// ============================================================================

/// Four RGB colors defining the sky gradient and nearest peak ink at an altitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyLightStop {
    /// Zenith sky color (`y = 0`).
    pub top: [f64; 3],
    /// Mid-sky band (`55%` down the `470 px` sky gradient).
    pub middle: [f64; 3],
    /// Horizon band (`100%` of the `470 px` sky gradient).
    pub horizon: [f64; 3],
    /// Nearest mountain ridge ink color.
    pub ink: [f64; 3],
}

impl SkyLightStop {
    /// Interpolates smoothly between two lighting stops.
    #[inline]
    pub fn mix(self, other: Self, t: f64) -> Self {
        Self {
            top: mix_rgb(self.top, other.top, t),
            middle: mix_rgb(self.middle, other.middle, t),
            horizon: mix_rgb(self.horizon, other.horizon, t),
            ink: mix_rgb(self.ink, other.ink, t),
        }
    }
}

/// Samples the three-keyframe OpenSky lighting palette at normalized altitude `height` in `[0, 1]`.
pub fn sample_sky_lighting(height: f64) -> SkyLightStop {
    let up = height.clamp(0.0, 1.0);
    let half = if up < 0.5 { 0 } else { 1 };
    let t = (up - (half as f64) * 0.5) / 0.5;
    SKY_LIGHT_STOPS[half].mix(SKY_LIGHT_STOPS[half + 1], t)
}

/// Parameters for one parallax mountain ridge layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainRowSpec {
    pub base_y: f64,
    pub tall: f64,
    pub rate: f64,
    pub seed: f64,
}

/// Pre-sampled mountain ridge row (`241` heights across `x = 0, 3, ..., 720`).
#[derive(Debug, Clone, PartialEq)]
pub struct MountainRow {
    pub base_y: f64,
    pub tall: f64,
    pub heights: Vec<f64>,
}

impl MountainRow {
    /// Samples all `241` ridge heights for a [`MountainRowSpec`].
    pub fn from_spec(spec: MountainRowSpec) -> Self {
        let mut heights = Vec::with_capacity(SKY_RIDGE_SAMPLES);
        for i in 0..SKY_RIDGE_SAMPLES {
            heights.push(ridge((i as f64) * SKY_RIDGE_STEP_X * spec.rate, spec.seed));
        }
        Self {
            base_y: spec.base_y,
            tall: spec.tall,
            heights,
        }
    }
}

/// Single soft radial gradient puff blob emitted by [`puff_blobs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PuffBlob {
    pub color: [u8; 3],
    pub center_x: f64,
    pub center_y: f64,
    pub focal_y: f64,
    pub radius: f64,
    pub inner_alpha: f64,
}

/// Generates all `128` radial cloud puff blobs (`64` shadow + `64` sunlit white) matching `puff()`.
pub fn puff_blobs(seed: f64, flat: bool) -> Vec<PuffBlob> {
    let mut blobs = Vec::with_capacity(PUFF_BLOBS_PER_PASS * 2);
    let passes: [([u8; 3], f64); 2] = [([130, 178, 232], 14.0), ([255, 255, 255], 0.0)];
    let vertical_span = if flat { 20.0 } else { 74.0 };
    for (color, drop_y) in passes {
        for i in 0..PUFF_BLOBS_PER_PASS {
            let fi = i as f64;
            let u = hash(seed + fi) + hash(seed + fi + 99.0) - 1.0;
            let x = 210.0 + u * 165.0;
            let r = (16.0 + hash(seed + fi * 3.0) * 36.0) * (1.0 - u.abs() * 0.5);
            let y = 142.0 - hash(seed + fi * 7.0) * vertical_span * (1.0 - u.abs()) + drop_y;
            blobs.push(PuffBlob {
                color,
                center_x: x,
                center_y: y,
                focal_y: y - r * 0.25,
                radius: r,
                inner_alpha: 0.5,
            });
        }
    }
    blobs
}

/// Rasterizes a procedural `420x200` cloud puff sprite into a premultiplied `tiny_skia::Pixmap`.
pub fn render_puff_pixmap(seed: f64, flat: bool) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(PUFF_WIDTH, PUFF_HEIGHT)?;
    for blob in puff_blobs(seed, flat) {
        let [r, g, b] = blob.color;
        let inner = Color::from_rgba8(r, g, b, (blob.inner_alpha * 255.0).round() as u8);
        let outer = Color::from_rgba8(r, g, b, 0);
        let Some(shader) = RadialGradient::new(
            Point::from_xy(blob.center_x as f32, blob.focal_y as f32),
            0.0,
            Point::from_xy(blob.center_x as f32, blob.center_y as f32),
            blob.radius as f32,
            vec![GradientStop::new(0.0, inner), GradientStop::new(1.0, outer)],
            SpreadMode::Pad,
            Transform::identity(),
        ) else {
            continue;
        };
        let Some(rect) = Rect::from_xywh(
            (blob.center_x - blob.radius) as f32,
            (blob.center_y - blob.radius) as f32,
            (2.0 * blob.radius) as f32,
            (2.0 * blob.radius) as f32,
        ) else {
            continue;
        };
        let paint = Paint {
            shader,
            anti_alias: true,
            ..Paint::default()
        };
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }
    Some(pixmap)
}

/// Star draw command emitted by [`Sky::build_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarDraw {
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub alpha: f64,
}

/// Horizon radial glow descriptor emitted by [`Sky::build_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonGlowDraw {
    pub center_x: f64,
    pub center_y: f64,
    pub radius: f64,
    pub inner_rgb: [f64; 3],
    pub inner_alpha: f64,
    pub outer_rgb: [f64; 3],
}

/// Valley mist or above-cloud sprite draw command emitted by [`Sky::build_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudSpriteDraw {
    pub puff_index: usize,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub alpha: f64,
}

/// One mountain ridge layer draw command emitted by [`Sky::build_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct MountainDraw {
    pub depth: usize,
    pub baseline_y: f64,
    /// `241` ridge vertices `(x, y)` from `x = 0` to `x = 720`.
    pub points: Vec<(f64, f64)>,
    pub fill_top_rgb: [f64; 3],
    pub fill_bottom_rgb: [f64; 3],
    pub fill_gradient_y0: f64,
    pub fill_gradient_y1: f64,
    pub rim_rgb: [f64; 3],
    pub rim_alpha: f64,
    /// Optional pair of drifting valley mist sprites (present when `depth < 4 && height < 0.9`).
    pub mist: Option<[CloudSpriteDraw; 2]>,
}

/// Lower daylight veil gradient drawn over the cloud sea when `cover > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudVeilDraw {
    pub y0: f64,
    pub y1: f64,
    pub rect_y: f64,
    pub rect_height: f64,
    pub bottom_alpha: f64,
}

/// Complete declarative scene snapshot produced by [`Sky::build_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct SkyFrame {
    pub height: f64,
    pub time_ms: f64,
    pub ratio: f64,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub lighting: SkyLightStop,
    pub star_visibility: f64,
    pub stars: Vec<StarDraw>,
    pub horizon_glow: HorizonGlowDraw,
    pub mountain_fall: f64,
    pub mountains: Vec<MountainDraw>,
    pub cloud_cover: f64,
    pub clouds: Vec<CloudSpriteDraw>,
    pub cloud_veil: Option<CloudVeilDraw>,
}

/// Outcome of advancing [`Sky::tick`] at a given timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyTick {
    /// Whether this tick crossed the `30 ms` cadence and updated `height`.
    pub drew: bool,
    /// Effective animation timestamp (ms) passed to `draw` (`52_000` under reduced motion).
    pub draw_time_ms: Option<f64>,
    /// Current altitude after easing (`0.0..=1.0`).
    pub height: f64,
    /// Whether another animation frame remains scheduled.
    pub still_running: bool,
}

struct StarTemplate {
    fi: f64,
    x: f64,
    base_y: f64,
    size: f64,
    brightness: f64,
    y_fade: f64,
}

fn star_templates() -> &'static [StarTemplate; SKY_STAR_COUNT] {
    static STARS: OnceLock<[StarTemplate; SKY_STAR_COUNT]> = OnceLock::new();
    STARS.get_or_init(|| {
        std::array::from_fn(|i| {
            let fi = i as f64;
            let base_y = hash(fi + 9.0) * 340.0;
            StarTemplate {
                fi,
                x: hash(fi) * SKY_LOGICAL_WIDTH,
                base_y,
                size: if hash(fi + 200.0) > 0.93 { 1.9 } else { 1.05 },
                brightness: 0.2 + 0.7 * hash(fi + 50.0),
                y_fade: 1.0 - base_y / 400.0,
            }
        })
    })
}

fn cached_mountain_rows() -> &'static [MountainRow; 5] {
    static ROWS: OnceLock<[MountainRow; 5]> = OnceLock::new();
    ROWS.get_or_init(|| MOUNTAIN_ROW_SPECS.map(MountainRow::from_spec))
}

fn cached_puffs() -> Option<&'static [Pixmap; 4]> {
    static PUFFS: OnceLock<Option<[Pixmap; 4]>> = OnceLock::new();
    PUFFS
        .get_or_init(|| {
            let p0 = render_puff_pixmap(PUFF_SPECS[0].0, PUFF_SPECS[0].1)?;
            let p1 = render_puff_pixmap(PUFF_SPECS[1].0, PUFF_SPECS[1].1)?;
            let p2 = render_puff_pixmap(PUFF_SPECS[2].0, PUFF_SPECS[2].1)?;
            let p3 = render_puff_pixmap(PUFF_SPECS[3].0, PUFF_SPECS[3].1)?;
            Some([p0, p1, p2, p3])
        })
        .as_ref()
}

/// Animated OpenSky setup backdrop controller (`class Sky` in `opensky/app/sky.js`).
#[derive(Debug, Clone)]
pub struct Sky {
    height: f64,
    target: f64,
    from: f64,
    began_ms: f64,
    last_ms: f64,
    reduced_motion: bool,
    hidden: bool,
    frame_scheduled: bool,
    rows: [MountainRow; 5],
}

impl Default for Sky {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Sky {
    /// Creates a new `Sky` starting at altitude `0.0` (night at the foot of the mountains).
    pub fn new(reduced_motion: bool) -> Self {
        let rows = cached_mountain_rows().clone();
        Self {
            height: 0.0,
            target: 0.0,
            from: 0.0,
            began_ms: 0.0,
            last_ms: 0.0,
            reduced_motion,
            hidden: false,
            frame_scheduled: false,
            rows,
        }
    }

    /// Current eased altitude in `0.0..=1.0`.
    #[inline]
    pub fn height(&self) -> f64 {
        self.height
    }

    /// Target altitude set by the last [`Self::climb`] call.
    #[inline]
    pub fn target(&self) -> f64 {
        self.target
    }

    /// Whether reduced-motion mode is active (`prefers-reduced-motion: reduce`).
    #[inline]
    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    /// Whether the host window/document is currently hidden (`document.hidden`).
    #[inline]
    pub fn is_hidden(&self) -> bool {
        self.hidden
    }

    /// Whether an animation frame is currently scheduled (`Boolean(this.frame)`).
    #[inline]
    pub fn is_running(&self) -> bool {
        self.frame_scheduled
    }

    /// Pre-sampled mountain ridge rows.
    #[inline]
    pub fn rows(&self) -> &[MountainRow; 5] {
        &self.rows
    }

    /// Updates `prefers-reduced-motion` preference.
    pub fn set_reduced_motion(&mut self, reduced_motion: bool) {
        self.reduced_motion = reduced_motion;
    }

    /// Mirrors `document.addEventListener("visibilitychange", () => this.run())`.
    ///
    /// Pausing when hidden drops any pending frame; becoming visible resumes the loop.
    pub fn set_hidden(&mut self, hidden: bool) {
        self.hidden = hidden;
        if hidden {
            self.frame_scheduled = false;
        } else {
            self.run();
        }
    }

    /// Begins a `1400 ms` cubic ease-out climb toward `to` (`0.0..=1.0`) starting at `now_ms`.
    pub fn climb(&mut self, to: f64, now_ms: f64) {
        self.from = self.height;
        self.target = to.clamp(0.0, 1.0);
        self.began_ms = now_ms;
        self.run();
    }

    /// Schedules the animation loop if not already running and not hidden.
    pub fn run(&mut self) -> bool {
        if self.frame_scheduled || self.hidden {
            return false;
        }
        self.frame_scheduled = true;
        true
    }

    /// Advances one `requestAnimationFrame` callback at `time_ms`.
    ///
    /// Preserves `sky.js` semantics:
    /// - Returns without drawing or rescheduling when `hidden`.
    /// - Throttles draws to `time_ms - self.last_ms > 30.0`.
    /// - Eases altitude via `1 - (1 - t)^3` over `1400 ms`, or snaps immediately (`t = 1`)
    ///   and freezes animation at `52_000 ms` when `reduced_motion` is enabled.
    pub fn tick(&mut self, time_ms: f64) -> SkyTick {
        self.frame_scheduled = false;
        if self.hidden {
            return SkyTick {
                drew: false,
                draw_time_ms: None,
                height: self.height,
                still_running: false,
            };
        }

        let mut drew = false;
        let mut draw_time_ms = None;

        if time_ms - self.last_ms > SKY_FRAME_INTERVAL_MS {
            self.last_ms = time_ms;
            let t = if self.reduced_motion {
                1.0
            } else {
                ((time_ms - self.began_ms) / SKY_CLIMB_DURATION_MS).clamp(0.0, 1.0)
            };
            let ease = ease_out_cubic(t);
            self.height = self.from + (self.target - self.from) * ease;
            drew = true;
            draw_time_ms = Some(if self.reduced_motion {
                SKY_REDUCED_MOTION_TIME_MS
            } else {
                time_ms
            });
            if self.reduced_motion {
                return SkyTick {
                    drew,
                    draw_time_ms,
                    height: self.height,
                    still_running: false,
                };
            }
        }

        self.frame_scheduled = true;
        SkyTick {
            drew,
            draw_time_ms,
            height: self.height,
            still_running: true,
        }
    }

    /// Builds a complete deterministic [`SkyFrame`] at the current altitude and `time_ms`.
    pub fn build_frame(&self, time_ms: f64, device_pixel_ratio: f64) -> SkyFrame {
        self.build_frame_at_height(self.height, time_ms, device_pixel_ratio)
    }

    /// Builds a complete deterministic [`SkyFrame`] for an explicit `height` (`0.0..=1.0`).
    pub fn build_frame_at_height(
        &self,
        height: f64,
        time_ms: f64,
        device_pixel_ratio: f64,
    ) -> SkyFrame {
        let up = height.clamp(0.0, 1.0);
        let ratio = clamp_dpr(device_pixel_ratio);
        let (pixel_width, pixel_height) = sky_backing_size(ratio);
        let lighting = sample_sky_lighting(up);

        // Stars
        let star_visibility = 1.0 - smoothstep(0.1, 0.5, up);
        let mut stars = Vec::new();
        if star_visibility > 0.0 {
            let time_phase = time_ms / 900.0;
            let y_offset = up * 90.0;
            stars.reserve(SKY_STAR_COUNT);
            for star in star_templates() {
                let twinkle = 0.75 + 0.25 * (time_phase + star.fi).sin();
                let alpha = star_visibility * star.brightness * star.y_fade * twinkle;
                stars.push(StarDraw {
                    x: star.x,
                    y: star.base_y + y_offset,
                    size: star.size,
                    alpha,
                });
            }
        }

        // Horizon radial glow
        let glow_y = 330.0 - up * 60.0;
        let horizon_glow = HorizonGlowDraw {
            center_x: 540.0,
            center_y: glow_y,
            radius: 380.0,
            inner_rgb: mix_rgb(lighting.horizon, WHITE_RGB, 0.5),
            inner_alpha: 0.5,
            outer_rgb: lighting.horizon,
        };

        // Five parallax mountain ridges + valley mist
        let mountain_fall = smoothstep(0.68, 1.0, up);
        let base_haze = mix_rgb(lighting.horizon, lighting.middle, 0.35);
        let mut mountains = Vec::with_capacity(self.rows.len());
        for (depth, row) in self.rows.iter().enumerate() {
            let fdepth = depth as f64;
            let y = row.base_y + up * 26.0 * fdepth + mountain_fall * (120.0 + fdepth * 95.0);
            let color = mix_rgb(base_haze, lighting.ink, MOUNTAIN_DEPTH_WEIGHTS[depth]);
            let mut points = Vec::with_capacity(SKY_RIDGE_SAMPLES);
            for (i, &h) in row.heights.iter().enumerate() {
                points.push((
                    (i as f64) * SKY_RIDGE_STEP_X,
                    y - (h - 0.42) * row.tall * 1.5,
                ));
            }
            let bottom_blend = if depth < 4 { 0.42 - fdepth * 0.08 } else { 0.0 };
            let mist = if depth < 4 && up < 0.9 {
                let drift = ((time_ms / 1000.0) * (0.4 + fdepth * 0.35)).rem_euclid(360.0);
                let alpha = 0.13 * (1.0 - mountain_fall);
                Some([
                    CloudSpriteDraw {
                        puff_index: 3,
                        x: drift - 240.0,
                        y: y - 70.0,
                        width: 560.0,
                        height: 150.0,
                        alpha,
                    },
                    CloudSpriteDraw {
                        puff_index: 3,
                        x: drift + 150.0,
                        y: y - 60.0,
                        width: 560.0,
                        height: 150.0,
                        alpha,
                    },
                ])
            } else {
                None
            };
            mountains.push(MountainDraw {
                depth,
                baseline_y: y,
                points,
                fill_top_rgb: color,
                fill_bottom_rgb: mix_rgb(color, lighting.horizon, bottom_blend),
                fill_gradient_y0: y - 80.0,
                fill_gradient_y1: y + 130.0,
                rim_rgb: mix_rgb(color, WHITE_RGB, 0.5),
                rim_alpha: 0.34 - fdepth * 0.06,
                mist,
            });
        }

        // Above-cloud sea (5 rows x 6 clouds) + bottom daylight veil
        let cloud_cover = smoothstep(0.66, 0.98, up);
        let mut clouds = Vec::new();
        let cloud_veil = if cloud_cover > 0.0 {
            clouds.reserve(5 * 6);
            for r in 0..5 {
                let fr = r as f64;
                let scale = (0.9 + fr * 0.32) * 0.8;
                let y = 292.0 + fr * 62.0 + (1.0 - cloud_cover) * 260.0;
                for i in 0..6 {
                    let fi = i as f64;
                    let x = (fi * 190.0 + fr * 83.0 + (time_ms / 1000.0) * (2.0 + fr * 2.2))
                        .rem_euclid(1140.0)
                        - 330.0;
                    clouds.push(CloudSpriteDraw {
                        puff_index: (i + r) % 3,
                        x,
                        y,
                        width: (PUFF_WIDTH as f64) * scale,
                        height: (PUFF_HEIGHT as f64) * scale,
                        alpha: cloud_cover,
                    });
                }
            }
            Some(CloudVeilDraw {
                y0: 400.0,
                y1: 560.0,
                rect_y: 400.0,
                rect_height: 200.0,
                bottom_alpha: 0.96 * cloud_cover,
            })
        } else {
            None
        };

        SkyFrame {
            height: up,
            time_ms,
            ratio,
            pixel_width,
            pixel_height,
            lighting,
            star_visibility,
            stars,
            horizon_glow,
            mountain_fall,
            mountains,
            cloud_cover,
            clouds,
            cloud_veil,
        }
    }

    /// Lazily builds and caches the 4 procedural `420x200` cloud puff pixmaps.
    pub fn ensure_puffs(&mut self) -> Option<&[Pixmap; 4]> {
        cached_puffs()
    }

    /// Rasterizes the current sky frame into a premultiplied `tiny_skia::Pixmap`.
    ///
    /// Matches Canvas 2D layer order and transforms in `opensky/app/sky.js`.
    pub fn draw_pixmap(&mut self, time_ms: f64, device_pixel_ratio: f64) -> Option<Pixmap> {
        let frame = self.build_frame(time_ms, device_pixel_ratio);
        let puffs = self.ensure_puffs()?;
        render_sky_frame(&frame, puffs)
    }
}

/// Renders a [`SkyFrame`] and its 4 cached cloud puff sprites into a `tiny_skia::Pixmap`.
pub fn render_sky_frame(frame: &SkyFrame, puffs: &[Pixmap; 4]) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(frame.pixel_width, frame.pixel_height)?;
    let ratio = frame.ratio as f32;
    let logical_xform = Transform::from_scale(ratio, ratio);
    let full_rect = Rect::from_xywh(0.0, 0.0, SKY_LOGICAL_WIDTH as f32, SKY_DRAW_HEIGHT as f32)?;

    // 1. Sky vertical 3-stop linear gradient (0, 0) -> (0, 470).
    if let Some(shader) = LinearGradient::new(
        Point::from_xy(0.0, 0.0),
        Point::from_xy(0.0, SKY_GRADIENT_HEIGHT as f32),
        vec![
            GradientStop::new(0.0, rgb_to_skia_color(frame.lighting.top, 1.0)),
            GradientStop::new(0.55, rgb_to_skia_color(frame.lighting.middle, 1.0)),
            GradientStop::new(1.0, rgb_to_skia_color(frame.lighting.horizon, 1.0)),
        ],
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        let paint = Paint {
            shader,
            anti_alias: false,
            ..Paint::default()
        };
        pixmap.fill_rect(full_rect, &paint, logical_xform, None);
    }

    // 2. Twinkling stars.
    if !frame.stars.is_empty() {
        let mut paint = Paint {
            anti_alias: false,
            ..Paint::default()
        };
        for star in &frame.stars {
            let alpha_u8 = (star.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if alpha_u8 == 0 {
                continue;
            }
            paint.set_color_rgba8(STAR_RGB[0], STAR_RGB[1], STAR_RGB[2], alpha_u8);
            if let Some(rect) = Rect::from_xywh(
                star.x as f32,
                star.y as f32,
                star.size as f32,
                star.size as f32,
            ) {
                pixmap.fill_rect(rect, &paint, logical_xform, None);
            }
        }
    }

    // 3. Horizon radial glow.
    let glow = &frame.horizon_glow;
    if let Some(shader) = RadialGradient::new(
        Point::from_xy(glow.center_x as f32, glow.center_y as f32),
        0.0,
        Point::from_xy(glow.center_x as f32, glow.center_y as f32),
        glow.radius as f32,
        vec![
            GradientStop::new(0.0, rgb_to_skia_color(glow.inner_rgb, glow.inner_alpha)),
            GradientStop::new(1.0, rgb_to_skia_color(glow.outer_rgb, 0.0)),
        ],
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        let paint = Paint {
            shader,
            anti_alias: true,
            ..Paint::default()
        };
        pixmap.fill_rect(full_rect, &paint, logical_xform, None);
    }

    // 4. Five parallax mountain ridge layers + drifting valley mist.
    let rim_stroke = Stroke {
        width: 1.0,
        ..Stroke::default()
    };
    for layer in &frame.mountains {
        let mut pb = PathBuilder::new();
        pb.move_to(0.0, SKY_DRAW_HEIGHT as f32);
        for &(px, py) in &layer.points {
            pb.line_to(px as f32, py as f32);
        }
        pb.line_to(SKY_LOGICAL_WIDTH as f32, SKY_DRAW_HEIGHT as f32);
        pb.close();

        if let Some(path) = pb.finish() {
            if let Some(shader) = LinearGradient::new(
                Point::from_xy(0.0, layer.fill_gradient_y0 as f32),
                Point::from_xy(0.0, layer.fill_gradient_y1 as f32),
                vec![
                    GradientStop::new(0.0, rgb_to_skia_color(layer.fill_top_rgb, 1.0)),
                    GradientStop::new(1.0, rgb_to_skia_color(layer.fill_bottom_rgb, 1.0)),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let fill_paint = Paint {
                    shader,
                    anti_alias: true,
                    ..Paint::default()
                };
                pixmap.fill_path(&path, &fill_paint, FillRule::Winding, logical_xform, None);
            }

            let mut stroke_paint = Paint {
                anti_alias: true,
                ..Paint::default()
            };
            stroke_paint.set_color(rgb_to_skia_color(layer.rim_rgb, layer.rim_alpha));
            pixmap.stroke_path(&path, &stroke_paint, &rim_stroke, logical_xform, None);
        }

        if let Some(mist_pair) = &layer.mist {
            for sprite in mist_pair {
                draw_cloud_sprite(&mut pixmap, &puffs[sprite.puff_index], sprite, ratio);
            }
        }
    }

    // 5. Above-cloud sea sprites.
    for sprite in &frame.clouds {
        draw_cloud_sprite(&mut pixmap, &puffs[sprite.puff_index], sprite, ratio);
    }

    // 6. Lower daylight veil.
    if let Some(veil) = &frame.cloud_veil
        && let (Some(shader), Some(rect)) = (
            LinearGradient::new(
                Point::from_xy(0.0, veil.y0 as f32),
                Point::from_xy(0.0, veil.y1 as f32),
                vec![
                    GradientStop::new(
                        0.0,
                        Color::from_rgba8(VEIL_RGB[0], VEIL_RGB[1], VEIL_RGB[2], 0),
                    ),
                    GradientStop::new(
                        1.0,
                        Color::from_rgba8(
                            VEIL_RGB[0],
                            VEIL_RGB[1],
                            VEIL_RGB[2],
                            (veil.bottom_alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
                        ),
                    ),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ),
            Rect::from_xywh(
                0.0,
                veil.rect_y as f32,
                SKY_LOGICAL_WIDTH as f32,
                veil.rect_height as f32,
            ),
        )
    {
        let paint = Paint {
            shader,
            anti_alias: false,
            ..Paint::default()
        };
        pixmap.fill_rect(rect, &paint, logical_xform, None);
    }

    Some(pixmap)
}

/// Converts a premultiplied `tiny_skia::Pixmap` into an `egui::ColorImage`.
pub fn pixmap_to_egui_image(pixmap: &Pixmap) -> egui::ColorImage {
    egui::ColorImage::from_rgba_premultiplied(
        [pixmap.width() as usize, pixmap.height() as usize],
        pixmap.data(),
    )
}

fn draw_cloud_sprite(pixmap: &mut Pixmap, puff: &Pixmap, sprite: &CloudSpriteDraw, ratio: f32) {
    let opacity = sprite.alpha.clamp(0.0, 1.0) as f32;
    if opacity <= 0.0 || sprite.width <= 0.0 || sprite.height <= 0.0 {
        return;
    }
    let sx = (sprite.width as f32) / (puff.width() as f32);
    let sy = (sprite.height as f32) / (puff.height() as f32);
    let xform = Transform::from_row(
        sx * ratio,
        0.0,
        0.0,
        sy * ratio,
        (sprite.x as f32) * ratio,
        (sprite.y as f32) * ratio,
    );
    let paint = PixmapPaint {
        opacity,
        blend_mode: BlendMode::SourceOver,
        quality: FilterQuality::Bilinear,
    };
    pixmap.draw_pixmap(0, 0, puff.as_ref(), &paint, xform, None);
}

#[inline]
fn rgb_to_skia_color(rgb: [f64; 3], alpha: f64) -> Color {
    let [r, g, b, a] = rgba_to_u8(rgb, alpha);
    Color::from_rgba8(r, g, b, a)
}

// ============================================================================
// Overlay controller & mark geometry (opensky/app/overlay.js)
// ============================================================================

/// Host platform rules driving corner shapes (`win`) and pointer calibration (`windows`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OverlayPlatform {
    MacOs,
    Windows,
    Linux,
}

impl OverlayPlatform {
    /// Returns the compile-time target platform.
    #[inline]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    /// Parses a browser `navigator.platform` string matching `overlay.js` lines 2–5:
    /// - `!/Mac/.test(navigator.platform)` -> `win` corner class
    /// - `navigator.platform.startsWith("Win")` -> `windows` pointer calibration
    pub fn from_navigator_platform(platform: &str) -> Self {
        if platform.contains("Mac") {
            Self::MacOs
        } else if platform.starts_with("Win") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    /// Returns the document root style classes added at startup in `overlay.js`.
    #[inline]
    pub const fn style_classes(self) -> PlatformStyleClasses {
        PlatformStyleClasses {
            win: !matches!(self, Self::MacOs),
            windows: matches!(self, Self::Windows),
        }
    }

    /// Returns the pointer tip anchor inside the `34x34` pointer host box.
    #[inline]
    pub const fn pointer_tip_origin(self) -> Point2 {
        match self {
            Self::Windows => OVERLAY_POINTER_TIP_WINDOWS,
            Self::MacOs | Self::Linux => OVERLAY_POINTER_TIP_DEFAULT,
        }
    }

    #[inline]
    pub const fn is_windows(self) -> bool {
        matches!(self, Self::Windows)
    }
}

/// Root CSS class flags applied by `overlay.js` (`document.documentElement.classList`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlatformStyleClasses {
    /// Added on every non-macOS platform (`!/Mac/.test(navigator.platform)`).
    pub win: bool,
    /// Added on Windows (`navigator.platform.startsWith("Win")`).
    pub windows: bool,
}

/// Resolves an overlay mark's logical `(x, y)` coordinate from either a native pixel offset
/// (divided by `device_pixel_ratio`) or OpenSky's `0..=1000` normalized grid.
///
/// Exact Rust port of `overlayPoint({ x, y }, pixel)` in `opensky/app/overlay.js`.
#[inline]
pub fn overlay_point(
    norm_x: f32,
    norm_y: f32,
    pixel: Option<Point2>,
    viewport: Size2,
    device_pixel_ratio: f32,
) -> Point2 {
    if let Some(px) = pixel {
        let dpr = if device_pixel_ratio.is_finite() && device_pixel_ratio > 0.0 {
            device_pixel_ratio
        } else {
            1.0
        };
        return Point2::new(px.x / dpr, px.y / dpr);
    }
    Point2::new(
        (norm_x * viewport.width) / COORD_SCALE,
        (norm_y * viewport.height) / COORD_SCALE,
    )
}

/// Computes a highlight box rectangle expanded by `10 px` outside its target while staying
/// at least `4 px` inside every edge of `viewport`.
///
/// Exact Rust port of `drawBox(el, x, y, w, h)` in `opensky/app/overlay.js`.
#[inline]
pub fn draw_box_rect(x: f32, y: f32, w: f32, h: f32, viewport: Size2) -> Rect2 {
    let left = (x - BOX_OUTSET).max(BOX_EDGE_MARGIN);
    let top = (y - BOX_OUTSET).max(BOX_EDGE_MARGIN);
    let right = (x + w + BOX_OUTSET).min(viewport.width - BOX_EDGE_MARGIN);
    let bottom = (y + h + BOX_OUTSET).min(viewport.height - BOX_EDGE_MARGIN);
    Rect2::new(left, top, (right - left).max(0.0), (bottom - top).max(0.0))
}

/// Geometry of a line mark (`drawLine(el, x, y, w, h)` in `opensky/app/overlay.js`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineGeometry {
    /// Host container rectangle `(left, top, width, height)`.
    pub bounds: Rect2,
    /// Line start `(0%, 0%)` in viewport coordinates.
    pub start: Point2,
    /// Line end `(100%, 100%)` in viewport coordinates.
    pub end: Point2,
}

/// Constructs a [`LineGeometry`] matching `drawLine(el, x, y, w, h)`.
#[inline]
pub fn draw_line_mark(x: f32, y: f32, w: f32, h: f32) -> LineGeometry {
    LineGeometry {
        bounds: Rect2::new(x, y, w, h),
        start: Point2::new(x, y),
        end: Point2::new(x + w, y + h),
    }
}

/// Raw pixel-coordinate point inside an `"action": "numbers"` overlay step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NumberPoint {
    pub x: f32,
    pub y: f32,
}

/// Declarative IPC payload received on the `"mark"` channel in `opensky/app/overlay.js`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "lowercase")]
pub enum OverlayStep {
    /// Moves (or spawns) OpenSky's gliding peak pointer.
    Pointer {
        x: f32,
        y: f32,
        #[serde(default)]
        slow: bool,
    },
    /// Dips the currently connected pointer (`tapPointer`).
    Tap,
    /// Clears all marks and displays 1-based numbered badges at logical pixel coordinates.
    Numbers { points: Vec<NumberPoint> },
    /// Places a point callout label + auto-flipping pointer chevron.
    Label { x: f32, y: f32, text: String },
    /// Draws a diagonal/horizontal/vertical line mark with an optional caption.
    Line {
        x: f32,
        y: f32,
        #[serde(default)]
        w: f32,
        #[serde(default)]
        h: f32,
        #[serde(default)]
        text: Option<String>,
    },
    /// Draws a screen-clamped highlight box around `(x, y, w, h)` with an optional caption.
    Box {
        x: f32,
        y: f32,
        #[serde(default)]
        w: f32,
        #[serde(default)]
        h: f32,
        #[serde(default)]
        text: Option<String>,
    },
}

/// Caption attached to a box or line mark.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptionMark {
    pub text: String,
    pub placement: CaptionPlacement,
}

/// Numbered target badge emitted by `OverlayStep::Numbers`.
#[derive(Debug, Clone, PartialEq)]
pub struct NumberBadge {
    /// 1-based badge number (`1`, `2`, ...).
    pub index: usize,
    /// Center coordinate in logical viewport pixels (`left`, `top`).
    pub center: Point2,
    /// Centered `27x27` badge rectangle (`margin: -13.5px 0 0 -13.5px`).
    pub bounds: Rect2,
    /// Rendered label string (`index.to_string()`).
    pub text: String,
    /// Timestamp (ms) when the badge was created.
    pub created_ms: f64,
}

/// Active visual mark currently mounted on the overlay.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayMark {
    Number(NumberBadge),
    Label {
        placement: LabelPlacement,
        text: String,
        created_ms: f64,
    },
    Line {
        geometry: LineGeometry,
        caption: Option<CaptionMark>,
        created_ms: f64,
    },
    Box {
        bounds: Rect2,
        caption: Option<CaptionMark>,
        created_ms: f64,
    },
}

impl OverlayMark {
    /// Evaluates the `.mark` entrance animation `(opacity, scale)` at `now_ms`.
    ///
    /// Matches `@keyframes arrive { from { opacity: 0; transform: scale(0.96); } }` over `500ms`.
    pub fn arrive_pose(&self, now_ms: f64, reduced_motion: bool) -> (f32, f32) {
        if reduced_motion {
            return (1.0, 1.0);
        }
        let created_ms = match self {
            Self::Number(b) => b.created_ms,
            Self::Label { created_ms, .. }
            | Self::Line { created_ms, .. }
            | Self::Box { created_ms, .. } => *created_ms,
        };
        let t = ((now_ms - created_ms) / OVERLAY_MARK_ARRIVE_MS).clamp(0.0, 1.0);
        let (x1, y1, x2, y2) = OVERLAY_EASE_OUT;
        let eased = cubic_bezier_ease(x1, y1, x2, y2, t) as f32;
        (eased, 0.96 + 0.04 * eased)
    }
}

/// Instantaneous sampled pose of OpenSky's gliding peak pointer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerPose {
    /// Current tip coordinate in logical viewport pixels.
    pub tip: Point2,
    /// Top-left corner of the `34x34` pointer container in logical viewport pixels.
    pub box_origin: Point2,
    /// Rotation around the tip pivot in degrees (`-38.0`).
    pub rotation_deg: f32,
    /// Current scale (`1.0` at rest, dipping to `0.78` at tap midpoint).
    pub scale: f32,
    /// Fade-in opacity (`0.0..=1.0` over `200 ms`).
    pub opacity: f32,
    /// Whether this pointer uses the slow (`700 ms`) transition duration.
    pub slow: bool,
    /// Whether any glide, fade, or tap animation is still in flight.
    pub is_animating: bool,
}

/// Connected pointer animation state (`let peak` + `movePointer` + `tapPointer` in `overlay.js`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayPointer {
    from: Point2,
    to: Point2,
    move_started_ms: f64,
    move_duration_ms: f64,
    spawned_ms: f64,
    slow: bool,
    tap_started_ms: Option<f64>,
    tap_generation: u64,
}

impl OverlayPointer {
    /// Spawns a newly connected pointer that glides up from `(target + (40, 60))` to `target`.
    pub fn spawn(target: Point2, slow: bool, reduced_motion: bool, now_ms: f64) -> Self {
        let start = if reduced_motion {
            target
        } else {
            Point2::new(
                target.x + OVERLAY_POINTER_ENTRANCE_OFFSET.x,
                target.y + OVERLAY_POINTER_ENTRANCE_OFFSET.y,
            )
        };
        let duration = if reduced_motion {
            0.0
        } else if slow {
            OVERLAY_POINTER_SLOW_MS
        } else {
            OVERLAY_POINTER_QUICK_MS
        };
        Self {
            from: start,
            to: target,
            move_started_ms: now_ms,
            move_duration_ms: duration,
            spawned_ms: now_ms,
            slow,
            tap_started_ms: None,
            tap_generation: 0,
        }
    }

    /// Glides an already-connected pointer from its current sampled position to `target`.
    pub fn move_to(
        &mut self,
        target: Point2,
        slow: bool,
        platform: OverlayPlatform,
        reduced_motion: bool,
        now_ms: f64,
    ) {
        let current = self.sample(platform, reduced_motion, now_ms).tip;
        self.from = if reduced_motion { target } else { current };
        self.to = target;
        self.move_started_ms = now_ms;
        self.slow = slow;
        self.move_duration_ms = if reduced_motion {
            0.0
        } else if slow {
            OVERLAY_POINTER_SLOW_MS
        } else {
            OVERLAY_POINTER_QUICK_MS
        };
    }

    /// Restarts the `200 ms` tap dip animation (`tapPointer`).
    pub fn tap(&mut self, now_ms: f64) {
        self.tap_started_ms = Some(now_ms);
        self.tap_generation = self.tap_generation.wrapping_add(1);
    }

    /// Number of times `tap()` has been triggered on this connected pointer instance.
    #[inline]
    pub fn tap_generation(&self) -> u64 {
        self.tap_generation
    }

    /// Final target tip position of the current glide.
    #[inline]
    pub fn target(&self) -> Point2 {
        self.to
    }

    /// Starting tip position of the current glide.
    #[inline]
    pub fn start(&self) -> Point2 {
        self.from
    }

    /// Whether the active glide uses the slow (`700 ms`) class.
    #[inline]
    pub fn is_slow(&self) -> bool {
        self.slow
    }

    /// Evaluates the pointer's exact position, fade opacity, rotation, and tap dip scale at `now_ms`.
    pub fn sample(
        &self,
        platform: OverlayPlatform,
        reduced_motion: bool,
        now_ms: f64,
    ) -> PointerPose {
        let (x1, y1, x2, y2) = OVERLAY_EASE_OUT;

        // Glide interpolation
        let (tip, moving) = if reduced_motion || self.move_duration_ms <= 0.0 {
            (self.to, false)
        } else {
            let raw = (now_ms - self.move_started_ms) / self.move_duration_ms;
            let t = raw.clamp(0.0, 1.0);
            let eased = cubic_bezier_ease(x1, y1, x2, y2, t) as f32;
            let pos = Point2::new(
                self.from.x + (self.to.x - self.from.x) * eased,
                self.from.y + (self.to.y - self.from.y) * eased,
            );
            (pos, raw < 1.0)
        };

        // Initial fade-in (`pointer-fade 200ms var(--ease-out)`)
        let (opacity, fading) = if reduced_motion {
            (1.0, false)
        } else {
            let raw = (now_ms - self.spawned_ms) / OVERLAY_POINTER_QUICK_MS;
            let t = raw.clamp(0.0, 1.0);
            let eased = cubic_bezier_ease(x1, y1, x2, y2, t) as f32;
            (eased, raw < 1.0)
        };

        // Tap dip (`@keyframes tap { 50% { transform: rotate(-38deg) scale(0.78); } }`)
        let (scale, tapping) = match self.tap_started_ms {
            Some(started) if !reduced_motion => {
                let raw = (now_ms - started) / OVERLAY_POINTER_QUICK_MS;
                if (0.0..1.0).contains(&raw) {
                    let dip = if raw <= 0.5 {
                        (raw * 2.0) as f32
                    } else {
                        ((1.0 - raw) * 2.0) as f32
                    };
                    (1.0 - (1.0 - OVERLAY_POINTER_TAP_SCALE) * dip, true)
                } else {
                    (1.0, false)
                }
            }
            _ => (1.0, false),
        };

        let origin = platform.pointer_tip_origin();
        PointerPose {
            tip,
            box_origin: Point2::new(tip.x - origin.x, tip.y - origin.y),
            rotation_deg: OVERLAY_POINTER_ROTATION_DEG,
            scale,
            opacity,
            slow: self.slow,
            is_animating: moving || fading || tapping,
        }
    }
}

/// Default text-bubble size heuristic matching `.mark span` CSS metrics
/// (`font-size: 14px`, `line-height: 1.35`, `padding: 7px 13px`, `max-width: 280px`).
pub fn estimate_bubble_size(text: &str, viewport: Size2) -> Size2 {
    let max_width = crate::os_label_place::LABEL_MAX_WIDTH;
    let pad_x = 26.0_f32;
    let pad_y = 14.0_f32;
    let char_w = 8.2_f32;
    let line_h = 14.0_f32 * 1.35;
    let inner_max_w = (max_width - pad_x).max(char_w);

    let mut longest_line_w = 0.0_f32;
    let mut total_lines = 0_usize;
    for raw_line in text.split('\n') {
        let chars = raw_line.chars().count().max(1) as f32;
        let raw_w = chars * char_w;
        if raw_w <= inner_max_w {
            longest_line_w = longest_line_w.max(raw_w);
            total_lines += 1;
        } else {
            longest_line_w = inner_max_w;
            total_lines += (raw_w / inner_max_w).ceil() as usize;
        }
    }
    let lines = total_lines.max(1) as f32;
    let width = (longest_line_w + pad_x).min(max_width);
    let height = (lines * line_h + pad_y).min(viewport.max_label_height().max(line_h + pad_y));
    Size2::new(width, height)
}

/// Full-screen overlay scene controller porting `opensky/app/overlay.js`.
#[derive(Debug, Clone)]
pub struct OverlayState {
    viewport: Size2,
    device_pixel_ratio: f32,
    platform: OverlayPlatform,
    reduced_motion: bool,
    marks: Vec<OverlayMark>,
    pointer: Option<OverlayPointer>,
}

impl OverlayState {
    /// Creates an empty overlay controller for a monitor viewport.
    pub fn new(
        viewport: Size2,
        device_pixel_ratio: f32,
        platform: OverlayPlatform,
        reduced_motion: bool,
    ) -> Self {
        let dpr = if device_pixel_ratio.is_finite() && device_pixel_ratio > 0.0 {
            device_pixel_ratio
        } else {
            1.0
        };
        Self {
            viewport,
            device_pixel_ratio: dpr,
            platform,
            reduced_motion,
            marks: Vec::new(),
            pointer: None,
        }
    }

    #[inline]
    pub fn viewport(&self) -> Size2 {
        self.viewport
    }

    #[inline]
    pub fn device_pixel_ratio(&self) -> f32 {
        self.device_pixel_ratio
    }

    #[inline]
    pub fn platform(&self) -> OverlayPlatform {
        self.platform
    }

    #[inline]
    pub fn style_classes(&self) -> PlatformStyleClasses {
        self.platform.style_classes()
    }

    #[inline]
    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    pub fn set_reduced_motion(&mut self, reduced_motion: bool) {
        self.reduced_motion = reduced_motion;
    }

    pub fn set_viewport(&mut self, viewport: Size2, device_pixel_ratio: f32) {
        self.viewport = viewport;
        if device_pixel_ratio.is_finite() && device_pixel_ratio > 0.0 {
            self.device_pixel_ratio = device_pixel_ratio;
        }
    }

    #[inline]
    pub fn marks(&self) -> &[OverlayMark] {
        &self.marks
    }

    #[inline]
    pub fn pointer(&self) -> Option<&OverlayPointer> {
        self.pointer.as_ref()
    }

    /// Samples the active gliding pointer's pose at `now_ms`, if connected.
    pub fn pointer_pose(&self, now_ms: f64) -> Option<PointerPose> {
        self.pointer
            .as_ref()
            .map(|p| p.sample(self.platform, self.reduced_motion, now_ms))
    }

    /// Handles `sky.on("clear", () => document.body.replaceChildren())`.
    ///
    /// Removes every mark and disconnects the pointer so the next pointer mark re-enters
    /// from below (`+40px, +60px`).
    pub fn clear(&mut self) {
        self.marks.clear();
        self.pointer = None;
    }

    /// Handles `sky.on("mark", (s, pixel) => ...)` using [`estimate_bubble_size`] for text layout.
    pub fn handle_mark(&mut self, step: OverlayStep, pixel: Option<Point2>, now_ms: f64) {
        let viewport = self.viewport;
        self.handle_mark_with_measurer(step, pixel, now_ms, |text| {
            estimate_bubble_size(text, viewport)
        });
    }

    /// Handles `sky.on("mark", (s, pixel) => ...)` using a caller-supplied text bubble measurer.
    pub fn handle_mark_with_measurer<F>(
        &mut self,
        step: OverlayStep,
        pixel: Option<Point2>,
        now_ms: f64,
        mut measure_bubble: F,
    ) where
        F: FnMut(&str) -> Size2,
    {
        let placement_cfg = PlacementConfig {
            is_windows: self.platform.is_windows(),
            ..PlacementConfig::default()
        };

        match step {
            OverlayStep::Pointer { x, y, slow } => {
                let target = overlay_point(x, y, pixel, self.viewport, self.device_pixel_ratio);
                if let Some(pointer) = self.pointer.as_mut() {
                    pointer.move_to(target, slow, self.platform, self.reduced_motion, now_ms);
                } else {
                    self.pointer = Some(OverlayPointer::spawn(
                        target,
                        slow,
                        self.reduced_motion,
                        now_ms,
                    ));
                }
            }
            OverlayStep::Tap => {
                if let Some(pointer) = self.pointer.as_mut() {
                    pointer.tap(now_ms);
                }
            }
            OverlayStep::Numbers { points } => {
                // Mirrors `document.body.replaceChildren()` before adding numbered badges.
                self.clear();
                let half = NUMBER_BADGE_SIZE * 0.5;
                self.marks.reserve(points.len());
                for (i, pt) in points.into_iter().enumerate() {
                    let index = i + 1;
                    let center = Point2::new(pt.x, pt.y);
                    let bounds = Rect2::new(
                        pt.x - half,
                        pt.y - half,
                        NUMBER_BADGE_SIZE,
                        NUMBER_BADGE_SIZE,
                    );
                    self.marks.push(OverlayMark::Number(NumberBadge {
                        index,
                        center,
                        bounds,
                        text: index.to_string(),
                        created_ms: now_ms,
                    }));
                }
            }
            OverlayStep::Label { x, y, text } => {
                let anchor = overlay_point(x, y, pixel, self.viewport, self.device_pixel_ratio);
                let label_size = measure_bubble(&text);
                let placement =
                    place_label_with_config(anchor, label_size, self.viewport, placement_cfg);
                self.marks.push(OverlayMark::Label {
                    placement,
                    text,
                    created_ms: now_ms,
                });
            }
            OverlayStep::Line { x, y, w, h, text } => {
                let pt = overlay_point(x, y, pixel, self.viewport, self.device_pixel_ratio);
                let px_w = (w * self.viewport.width) / COORD_SCALE;
                let px_h = (h * self.viewport.height) / COORD_SCALE;
                let geometry = draw_line_mark(pt.x, pt.y, px_w, px_h);
                let caption = text.filter(|t| !t.is_empty()).map(|t| {
                    let size = measure_bubble(&t);
                    let placement = place_caption_with_insets(
                        geometry.bounds,
                        BorderInsets::ZERO,
                        size,
                        self.viewport,
                        placement_cfg,
                    );
                    CaptionMark { text: t, placement }
                });
                self.marks.push(OverlayMark::Line {
                    geometry,
                    caption,
                    created_ms: now_ms,
                });
            }
            OverlayStep::Box { x, y, w, h, text } => {
                let pt = overlay_point(x, y, pixel, self.viewport, self.device_pixel_ratio);
                let px_w = (w * self.viewport.width) / COORD_SCALE;
                let px_h = (h * self.viewport.height) / COORD_SCALE;
                let bounds = draw_box_rect(pt.x, pt.y, px_w, px_h, self.viewport);
                let caption = text.filter(|t| !t.is_empty()).map(|t| {
                    let size = measure_bubble(&t);
                    let placement = place_caption_with_insets(
                        bounds,
                        BorderInsets::new(BOX_BORDER_WIDTH, BOX_BORDER_WIDTH),
                        size,
                        self.viewport,
                        placement_cfg,
                    );
                    CaptionMark { text: t, placement }
                });
                self.marks.push(OverlayMark::Box {
                    bounds,
                    caption,
                    created_ms: now_ms,
                });
            }
        }
    }

    /// Returns `true` if any active mark or the gliding pointer still requires animation ticks.
    pub fn needs_animation(&self, now_ms: f64) -> bool {
        if self.reduced_motion {
            return false;
        }
        if let Some(pose) = self.pointer_pose(now_ms)
            && pose.is_animating
        {
            return true;
        }
        self.marks.iter().any(|mark| {
            let created = match mark {
                OverlayMark::Number(b) => b.created_ms,
                OverlayMark::Label { created_ms, .. }
                | OverlayMark::Line { created_ms, .. }
                | OverlayMark::Box { created_ms, .. } => *created_ms,
            };
            now_ms - created < OVERLAY_MARK_ARRIVE_MS
        })
    }

    /// Rasterizes all active vector marks (boxes, lines, bubbles, pointer chevrons, number
    /// badges, and the gliding peak pointer) onto a transparent premultiplied `tiny_skia::Pixmap`.
    pub fn render_to_pixmap(&self, now_ms: f64) -> Option<Pixmap> {
        let dpr = self.device_pixel_ratio;
        let width = (self.viewport.width * dpr).round().max(1.0) as u32;
        let height = (self.viewport.height * dpr).round().max(1.0) as u32;
        let mut pixmap = Pixmap::new(width, height)?;
        let base_xform = Transform::from_scale(dpr, dpr);
        let control_radius = if self.style_classes().win { 6.0 } else { 10.0 };
        let tile_radius = if self.style_classes().win { 8.0 } else { 14.0 };

        for mark in &self.marks {
            let (alpha, _scale) = mark.arrive_pose(now_ms, self.reduced_motion);
            if alpha <= 0.0 {
                continue;
            }
            match mark {
                OverlayMark::Box {
                    bounds, caption, ..
                } => {
                    render_highlight_box(&mut pixmap, *bounds, control_radius, alpha, base_xform);
                    if let Some(cap) = caption {
                        render_bubble_rect(
                            &mut pixmap,
                            cap.placement.bubble,
                            tile_radius,
                            alpha,
                            base_xform,
                        );
                    }
                }
                OverlayMark::Line {
                    geometry, caption, ..
                } => {
                    render_line_mark(&mut pixmap, *geometry, alpha, base_xform);
                    if let Some(cap) = caption {
                        render_bubble_rect(
                            &mut pixmap,
                            cap.placement.bubble,
                            tile_radius,
                            alpha,
                            base_xform,
                        );
                    }
                }
                OverlayMark::Label { placement, .. } => {
                    render_bubble_rect(
                        &mut pixmap,
                        placement.bubble,
                        tile_radius,
                        alpha,
                        base_xform,
                    );
                    render_label_chevron(&mut pixmap, placement, alpha, base_xform);
                }
                OverlayMark::Number(badge) => {
                    render_bubble_rect(
                        &mut pixmap,
                        badge.bounds,
                        control_radius,
                        alpha,
                        base_xform,
                    );
                }
            }
        }

        if let Some(pose) = self.pointer_pose(now_ms)
            && pose.opacity > 0.0
        {
            render_gliding_pointer(&mut pixmap, pose, self.platform, base_xform);
        }

        Some(pixmap)
    }
}

/// Builds OpenSky's peak pointer path (`M18 87 65 29q4-5 7 1l37 57-38-24z`) in SVG user coordinates.
pub fn build_peak_pointer_path() -> Option<Path> {
    let mut pb = PathBuilder::new();
    pb.move_to(18.0, 87.0);
    pb.line_to(65.0, 29.0);
    pb.quad_to(69.0, 24.0, 72.0, 30.0);
    pb.line_to(109.0, 87.0);
    pb.line_to(71.0, 63.0);
    pb.close();
    pb.finish()
}

fn build_rounded_rect_path(rect: Rect2, radius: f32) -> Option<Path> {
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return None;
    }
    let r = radius.clamp(0.0, rect.width.min(rect.height) * 0.5);
    let x0 = rect.x;
    let y0 = rect.y;
    let x1 = rect.right();
    let y1 = rect.bottom();
    let k = 0.552_284_8 * r;

    let mut pb = PathBuilder::new();
    pb.move_to(x0 + r, y0);
    pb.line_to(x1 - r, y0);
    pb.cubic_to(x1 - r + k, y0, x1, y0 + r - k, x1, y0 + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
    pb.line_to(x0 + r, y1);
    pb.cubic_to(x0 + r - k, y1, x0, y1 - r + k, x0, y1 - r);
    pb.line_to(x0, y0 + r);
    pb.cubic_to(x0, y0 + r - k, x0 + r - k, y0, x0 + r, y0);
    pb.close();
    pb.finish()
}

fn paint_rgba_scaled(rgba: [u8; 4], alpha: f32) -> Paint<'static> {
    let a = ((f32::from(rgba[3]) * alpha.clamp(0.0, 1.0)).round()).clamp(0.0, 255.0) as u8;
    let mut paint = Paint {
        anti_alias: true,
        ..Paint::default()
    };
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], a);
    paint
}

fn render_highlight_box(
    pixmap: &mut Pixmap,
    bounds: Rect2,
    radius: f32,
    alpha: f32,
    base_xform: Transform,
) {
    let Some(path) = build_rounded_rect_path(bounds, radius) else {
        return;
    };
    // Outer white halo (`0 0 0 2px var(--color-primary)`) + accent border (`3px solid`).
    let outer_stroke = Stroke {
        width: BOX_BORDER_WIDTH + 4.0,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let white = paint_rgba_scaled(OVERLAY_COLOR_PRIMARY, alpha);
    pixmap.stroke_path(&path, &white, &outer_stroke, base_xform, None);

    let inner_stroke = Stroke {
        width: BOX_BORDER_WIDTH,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let accent = paint_rgba_scaled(OVERLAY_COLOR_ACCENT, alpha);
    pixmap.stroke_path(&path, &accent, &inner_stroke, base_xform, None);
}

fn render_line_mark(
    pixmap: &mut Pixmap,
    geometry: LineGeometry,
    alpha: f32,
    base_xform: Transform,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(geometry.start.x, geometry.start.y);
    pb.line_to(geometry.end.x, geometry.end.y);
    let Some(path) = pb.finish() else {
        return;
    };

    let halo_stroke = Stroke {
        width: LINE_STROKE_WIDTH + 2.0,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let white = paint_rgba_scaled(OVERLAY_COLOR_PRIMARY, alpha);
    pixmap.stroke_path(&path, &white, &halo_stroke, base_xform, None);

    let core_stroke = Stroke {
        width: LINE_STROKE_WIDTH,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let accent = paint_rgba_scaled(OVERLAY_COLOR_ACCENT, alpha);
    pixmap.stroke_path(&path, &accent, &core_stroke, base_xform, None);
}

fn render_bubble_rect(
    pixmap: &mut Pixmap,
    bounds: Rect2,
    radius: f32,
    alpha: f32,
    base_xform: Transform,
) {
    let Some(path) = build_rounded_rect_path(bounds, radius) else {
        return;
    };
    let fill = paint_rgba_scaled(OVERLAY_COLOR_ACCENT, alpha);
    pixmap.fill_path(&path, &fill, FillRule::Winding, base_xform, None);

    let ring = Stroke {
        width: 2.0,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let white = paint_rgba_scaled(OVERLAY_COLOR_PRIMARY, alpha);
    pixmap.stroke_path(&path, &white, &ring, base_xform, None);
}

fn cached_peak_pointer_path() -> Option<&'static Path> {
    static PEAK_PATH: OnceLock<Option<Path>> = OnceLock::new();
    PEAK_PATH.get_or_init(build_peak_pointer_path).as_ref()
}

fn render_label_chevron(
    pixmap: &mut Pixmap,
    placement: &LabelPlacement,
    alpha: f32,
    base_xform: Transform,
) {
    let Some(path) = cached_peak_pointer_path() else {
        return;
    };
    let vb = placement.pointer.view_box;
    let b = placement.pointer.bounds;
    let sx = b.width / vb.width;
    let sy = b.height / vb.height;
    let cx = b.center_x();
    let cy = b.center_y();
    let mut xform = Transform::from_translate(-vb.min_x, -vb.min_y)
        .post_scale(sx, sy)
        .post_translate(b.x, b.y);
    if matches!(placement.side, VerticalSide::Above) {
        xform = xform.post_rotate_at(180.0, cx, cy);
    }
    xform = xform.post_concat(base_xform);

    let white = paint_rgba_scaled(OVERLAY_COLOR_PRIMARY, alpha);
    let outline = Stroke {
        width: 8.0,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(path, &white, &outline, xform, None);

    let fill = paint_rgba_scaled(OVERLAY_COLOR_ACCENT, alpha);
    pixmap.fill_path(path, &fill, FillRule::Winding, xform, None);
}

/// Computes the `tiny_skia::Transform` mapping OpenSky's pointer SVG coordinates into
/// physical pixel coordinates, keeping the calibrated Windows tip `(68.43, 23.23)` pinned
/// to `pose.tip` across rotation (`-38 deg`) and tap scaling (`0.78`).
pub fn gliding_pointer_transform(
    pose: PointerPose,
    platform: OverlayPlatform,
    base_xform: Transform,
) -> Transform {
    let vb = OVERLAY_POINTER_VIEWBOX;
    let svg_scale = OVERLAY_POINTER_SIZE / vb.width;
    let pivot = match platform {
        OverlayPlatform::Windows => OVERLAY_POINTER_TIP_WINDOWS,
        OverlayPlatform::MacOs | OverlayPlatform::Linux => Point2::new(
            OVERLAY_POINTER_SIZE * 0.5,
            (OVERLAY_POINTER_SIZE * vb.height / vb.width) * 0.2,
        ),
    };

    Transform::from_translate(-vb.min_x, -vb.min_y)
        .post_scale(svg_scale, svg_scale)
        .post_translate(-pivot.x, -pivot.y)
        .post_scale(pose.scale, pose.scale)
        .post_rotate(pose.rotation_deg)
        .post_translate(pose.box_origin.x + pivot.x, pose.box_origin.y + pivot.y)
        .post_concat(base_xform)
}

fn render_gliding_pointer(
    pixmap: &mut Pixmap,
    pose: PointerPose,
    platform: OverlayPlatform,
    base_xform: Transform,
) {
    let Some(path) = cached_peak_pointer_path() else {
        return;
    };
    let xform = gliding_pointer_transform(pose, platform, base_xform);

    // Subtle sky-blue glow halo behind the white border.
    let glow_stroke = Stroke {
        width: 13.0,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let glow = paint_rgba_scaled(OVERLAY_COLOR_GLOW, pose.opacity * 0.7);
    pixmap.stroke_path(path, &glow, &glow_stroke, xform, None);

    let border = Stroke {
        width: 7.0,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };
    let white = paint_rgba_scaled(OVERLAY_COLOR_PRIMARY, pose.opacity);
    pixmap.stroke_path(path, &white, &border, xform, None);

    let fill = paint_rgba_scaled(OVERLAY_COLOR_ACCENT, pose.opacity * 0.82);
    pixmap.fill_path(path, &fill, FillRule::Winding, xform, None);
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const VIEWPORT_1080P: Size2 = Size2::new(1920.0, 1080.0);

    fn assert_approx_f64(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    fn assert_approx_f32(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn hex_mix_css_and_smoothstep_match_sky_js() {
        assert_eq!(parse_hex_rgb("#050a1c"), Some([5.0, 10.0, 28.0]));
        assert_eq!(parse_hex_rgb("#d9f2ff"), Some([217.0, 242.0, 255.0]));
        assert_eq!(parse_hex_rgb("invalid"), None);

        let mixed = mix_rgb([0.0, 100.0, 200.0], [100.0, 200.0, 0.0], 0.25);
        assert_approx_f64(mixed[0], 25.0, 1e-9);
        assert_approx_f64(mixed[1], 125.0, 1e-9);
        assert_approx_f64(mixed[2], 150.0, 1e-9);
        assert_eq!(css_rgba([14.4, 37.6, 84.0], 0.5), "rgba(14,38,84,0.5)");

        assert_approx_f64(smoothstep(0.1, 0.5, 0.0), 0.0, 1e-12);
        assert_approx_f64(smoothstep(0.1, 0.5, 0.1), 0.0, 1e-12);
        assert_approx_f64(smoothstep(0.1, 0.5, 0.3), 0.5, 1e-12);
        assert_approx_f64(smoothstep(0.1, 0.5, 0.5), 1.0, 1e-12);
        assert_approx_f64(smoothstep(0.1, 0.5, 1.0), 1.0, 1e-12);
    }

    #[test]
    fn hash_noise_and_ridge_are_deterministic_and_bounded() {
        for i in 0..50 {
            let h = hash(i as f64);
            assert!((0.0..1.0).contains(&h));
            let n = noise((i as f64) * 0.37);
            assert!((0.0..=1.0).contains(&n));
            let r = ridge((i as f64) * 0.12, 41.0);
            assert!((0.0..=1.2).contains(&r));
        }
        assert_approx_f64(ridge(1.23, 87.0), ridge(1.23, 87.0), 1e-12);
    }

    #[test]
    fn sky_lighting_stops_interpolate_across_halves() {
        let night = sample_sky_lighting(0.0);
        assert_eq!(night, SKY_LIGHT_STOPS[0]);

        let mid = sample_sky_lighting(0.5);
        assert_eq!(mid, SKY_LIGHT_STOPS[1]);

        let day = sample_sky_lighting(1.0);
        assert_eq!(day, SKY_LIGHT_STOPS[2]);

        let quarter = sample_sky_lighting(0.25);
        let expected_top = mix_rgb(SKY_LIGHT_STOPS[0].top, SKY_LIGHT_STOPS[1].top, 0.5);
        assert_approx_f64(quarter.top[0], expected_top[0], 1e-9);
        assert_approx_f64(quarter.top[1], expected_top[1], 1e-9);
        assert_approx_f64(quarter.top[2], expected_top[2], 1e-9);
    }

    #[test]
    fn sky_backing_size_clamps_dpr_to_two_and_falls_back_to_one() {
        assert_eq!(sky_backing_size(1.0), (720, 596));
        assert_eq!(sky_backing_size(1.5), (1080, 894));
        assert_eq!(sky_backing_size(2.0), (1440, 1192));
        assert_eq!(sky_backing_size(3.5), (1440, 1192));
        assert_eq!(sky_backing_size(0.0), (720, 596));
        assert_eq!(sky_backing_size(-1.0), (720, 596));
        assert_eq!(sky_backing_size(f64::NAN), (720, 596));
    }

    #[test]
    fn sky_climb_eases_with_30ms_throttle_and_pauses_when_hidden() {
        let mut sky = Sky::new(false);
        assert!(!sky.is_running());

        sky.climb(1.0, 100.0);
        assert!(sky.is_running());

        // First tick > 30ms from last_ms (0.0) draws immediately at t=0.0.
        let t0 = sky.tick(100.0);
        assert!(t0.drew);
        assert_eq!(t0.draw_time_ms, Some(100.0));
        assert_approx_f64(t0.height, 0.0, 1e-9);
        assert!(t0.still_running);

        // Within 30ms throttle window: skips draw but keeps running.
        let t_skip = sky.tick(120.0);
        assert!(!t_skip.drew);
        assert_eq!(t_skip.draw_time_ms, None);
        assert!(t_skip.still_running);

        // Halfway through 1400ms climb -> ease_out_cubic(0.5) = 1 - 0.5^3 = 0.875.
        let t_mid = sky.tick(800.0);
        assert!(t_mid.drew);
        assert_approx_f64(t_mid.height, 0.875, 1e-9);

        // Hidden pauses the loop; becoming visible resumes it.
        sky.set_hidden(true);
        assert!(!sky.is_running());
        let t_hidden = sky.tick(1500.0);
        assert!(!t_hidden.drew);
        assert!(!t_hidden.still_running);

        sky.set_hidden(false);
        assert!(sky.is_running());
        let t_done = sky.tick(1600.0);
        assert!(t_done.drew);
        assert_approx_f64(t_done.height, 1.0, 1e-9);
    }

    #[test]
    fn sky_reduced_motion_snaps_altitude_and_freezes_at_52000ms() {
        let mut sky = Sky::new(true);
        sky.climb(0.56, 100.0);
        let tick = sky.tick(100.0);
        assert!(tick.drew);
        assert_eq!(tick.draw_time_ms, Some(SKY_REDUCED_MOTION_TIME_MS));
        assert_approx_f64(tick.height, 0.56, 1e-9);
        assert!(!tick.still_running);
        assert!(!sky.is_running());
    }

    #[test]
    fn sky_frame_layers_transition_from_starry_night_to_above_clouds() {
        let sky = Sky::new(false);

        // At altitude 0.0: 120 stars visible, valley mist on depths 0..4, no above-cloud sea.
        let night = sky.build_frame_at_height(0.0, 1_000.0, 1.0);
        assert_eq!(night.stars.len(), SKY_STAR_COUNT);
        assert_approx_f64(night.star_visibility, 1.0, 1e-9);
        assert_eq!(night.mountains.len(), 5);
        assert!(night.mountains[0].mist.is_some());
        assert!(night.mountains[3].mist.is_some());
        assert!(night.mountains[4].mist.is_none());
        assert_eq!(night.clouds.len(), 0);
        assert!(night.cloud_veil.is_none());

        // At altitude 1.0: stars hidden, valley mist hidden, 30 above-cloud sprites + veil present.
        let day = sky.build_frame_at_height(1.0, 5_000.0, 1.0);
        assert_eq!(day.stars.len(), 0);
        assert_approx_f64(day.star_visibility, 0.0, 1e-9);
        assert!(day.mountains.iter().all(|m| m.mist.is_none()));
        assert_eq!(day.clouds.len(), 30);
        let veil = day.cloud_veil.expect("cloud veil must exist at height 1.0");
        assert_approx_f64(veil.bottom_alpha, 0.96, 1e-9);
    }

    #[test]
    fn sky_renders_non_empty_pixmap_and_converts_to_egui_image() {
        let mut sky = Sky::new(false);
        sky.climb(1.0, 0.0);
        let _ = sky.tick(2_000.0);

        let pixmap = sky
            .draw_pixmap(SKY_REDUCED_MOTION_TIME_MS, 1.0)
            .expect("sky pixmap should render");
        assert_eq!(pixmap.width(), 720);
        assert_eq!(pixmap.height(), 596);
        assert!(pixmap.data().iter().any(|&b| b > 0));

        let img = pixmap_to_egui_image(&pixmap);
        assert_eq!(img.size, [720, 596]);
    }

    #[test]
    fn puff_blobs_count_and_flat_vs_volumetric_spread() {
        let vol = puff_blobs(5.0, false);
        let flat = puff_blobs(90.0, true);
        assert_eq!(vol.len(), 128);
        assert_eq!(flat.len(), 128);
        // Volumetric puffs rise noticeably higher (smaller y) than flat valley mist.
        let vol_min_y = vol.iter().map(|b| b.center_y).fold(f64::INFINITY, f64::min);
        let flat_min_y = flat
            .iter()
            .map(|b| b.center_y)
            .fold(f64::INFINITY, f64::min);
        assert!(vol_min_y < flat_min_y);
    }

    #[test]
    fn overlay_platform_classes_match_navigator_platform() {
        let mac = OverlayPlatform::from_navigator_platform("MacIntel");
        assert_eq!(mac, OverlayPlatform::MacOs);
        assert_eq!(
            mac.style_classes(),
            PlatformStyleClasses {
                win: false,
                windows: false,
            }
        );

        let win = OverlayPlatform::from_navigator_platform("Win32");
        assert_eq!(win, OverlayPlatform::Windows);
        assert_eq!(
            win.style_classes(),
            PlatformStyleClasses {
                win: true,
                windows: true,
            }
        );

        let linux = OverlayPlatform::from_navigator_platform("Linux x86_64");
        assert_eq!(linux, OverlayPlatform::Linux);
        assert_eq!(
            linux.style_classes(),
            PlatformStyleClasses {
                win: true,
                windows: false,
            }
        );
    }

    #[test]
    fn overlay_point_prefers_native_pixel_offset_over_normalized_grid() {
        let grid = overlay_point(500.0, 250.0, None, VIEWPORT_1080P, 2.0);
        assert_approx_f32(grid.x, 960.0, 1e-4);
        assert_approx_f32(grid.y, 270.0, 1e-4);

        let native = overlay_point(
            500.0,
            250.0,
            Some(Point2::new(600.0, 300.0)),
            VIEWPORT_1080P,
            1.5,
        );
        assert_approx_f32(native.x, 400.0, 1e-4);
        assert_approx_f32(native.y, 200.0, 1e-4);
    }

    #[test]
    fn draw_box_rect_expands_by_ten_and_clamps_to_four_px_edge() {
        let mid = draw_box_rect(100.0, 200.0, 300.0, 50.0, VIEWPORT_1080P);
        assert_eq!(mid, Rect2::new(90.0, 190.0, 320.0, 70.0));

        // Near top-left corner: clamps to 4px margin.
        let top_left = draw_box_rect(2.0, 5.0, 40.0, 30.0, VIEWPORT_1080P);
        assert_approx_f32(top_left.x, 4.0, 1e-4);
        assert_approx_f32(top_left.y, 4.0, 1e-4);
        assert_approx_f32(top_left.right(), 52.0, 1e-4);
        assert_approx_f32(top_left.bottom(), 45.0, 1e-4);

        // Near bottom-right corner: clamps to viewport - 4px.
        let bot_right = draw_box_rect(1890.0, 1050.0, 50.0, 50.0, VIEWPORT_1080P);
        assert_approx_f32(bot_right.x, 1880.0, 1e-4);
        assert_approx_f32(bot_right.y, 1040.0, 1e-4);
        assert_approx_f32(bot_right.right(), 1916.0, 1e-4);
        assert_approx_f32(bot_right.bottom(), 1076.0, 1e-4);
    }

    #[test]
    fn pointer_enters_from_below_glides_taps_and_disconnects_on_clear() {
        let mut overlay = OverlayState::new(VIEWPORT_1080P, 1.0, OverlayPlatform::Windows, false);

        // Tap before any pointer exists is a no-op.
        overlay.handle_mark(OverlayStep::Tap, None, 100.0);
        assert!(overlay.pointer().is_none());

        // First pointer appears from (+40, +60) below target and glides to (960, 540).
        overlay.handle_mark(
            OverlayStep::Pointer {
                x: 500.0,
                y: 500.0,
                slow: false,
            },
            None,
            100.0,
        );
        let at_start = overlay.pointer_pose(100.0).expect("pointer connected");
        assert_approx_f32(at_start.tip.x, 1000.0, 1e-3);
        assert_approx_f32(at_start.tip.y, 600.0, 1e-3);
        assert_approx_f32(at_start.opacity, 0.0, 1e-3);
        assert!(at_start.is_animating);

        // After 200ms glide finishes at exact target with Windows tip origin applied.
        let arrived = overlay.pointer_pose(300.0).expect("pointer connected");
        assert_approx_f32(arrived.tip.x, 960.0, 1e-3);
        assert_approx_f32(arrived.tip.y, 540.0, 1e-3);
        assert_approx_f32(arrived.box_origin.x, 960.0 - 18.81, 1e-3);
        assert_approx_f32(arrived.box_origin.y, 540.0 - 1.076, 1e-3);
        assert_approx_f32(arrived.opacity, 1.0, 1e-3);
        assert!(!arrived.is_animating);

        // Tap dips to 0.78 at midpoint (100ms into 200ms tap).
        overlay.handle_mark(OverlayStep::Tap, None, 400.0);
        let mid_tap = overlay.pointer_pose(500.0).expect("pointer connected");
        assert_approx_f32(mid_tap.scale, OVERLAY_POINTER_TAP_SCALE, 1e-3);
        assert!(mid_tap.is_animating);
        let after_tap = overlay.pointer_pose(600.0).expect("pointer connected");
        assert_approx_f32(after_tap.scale, 1.0, 1e-3);

        // Slow glide uses 700ms duration.
        overlay.handle_mark(
            OverlayStep::Pointer {
                x: 250.0,
                y: 250.0,
                slow: true,
            },
            None,
            700.0,
        );
        let slow_mid = overlay.pointer_pose(1050.0).expect("pointer connected");
        assert!(slow_mid.slow);
        assert!(slow_mid.is_animating);
        assert!(slow_mid.tip.x < 960.0 && slow_mid.tip.x > 480.0);

        // Clear disconnects the pointer.
        overlay.clear();
        assert!(overlay.pointer().is_none());
        assert!(overlay.marks().is_empty());
    }

    #[test]
    fn overlay_marks_numbers_label_box_line_and_json_roundtrip() {
        let mut overlay = OverlayState::new(VIEWPORT_1080P, 1.0, OverlayPlatform::Windows, false);

        // Box with caption (non-empty) and line with empty caption (ignored).
        overlay.handle_mark_with_measurer(
            OverlayStep::Box {
                x: 100.0,
                y: 200.0,
                w: 100.0,
                h: 50.0,
                text: Some("Target box".into()),
            },
            None,
            0.0,
            |_| Size2::new(140.0, 34.0),
        );
        overlay.handle_mark_with_measurer(
            OverlayStep::Line {
                x: 500.0,
                y: 500.0,
                w: 100.0,
                h: 0.0,
                text: Some(String::new()),
            },
            None,
            0.0,
            |_| Size2::new(100.0, 34.0),
        );
        overlay.handle_mark_with_measurer(
            OverlayStep::Label {
                x: 500.0,
                y: 500.0,
                text: "Click here".into(),
            },
            None,
            0.0,
            |_| Size2::new(120.0, 34.0),
        );
        assert_eq!(overlay.marks().len(), 3);
        if let OverlayMark::Box { caption, .. } = &overlay.marks()[0] {
            assert!(caption.is_some());
        } else {
            panic!("expected box mark");
        }
        if let OverlayMark::Line { caption, .. } = &overlay.marks()[1] {
            assert!(caption.is_none());
        } else {
            panic!("expected line mark");
        }

        // Numbers replaces all existing marks and disconnects any pointer.
        overlay.handle_mark(
            OverlayStep::Pointer {
                x: 100.0,
                y: 100.0,
                slow: false,
            },
            None,
            10.0,
        );
        assert!(overlay.pointer().is_some());

        overlay.handle_mark(
            OverlayStep::Numbers {
                points: vec![
                    NumberPoint { x: 120.0, y: 80.0 },
                    NumberPoint { x: 400.0, y: 260.0 },
                ],
            },
            None,
            20.0,
        );
        assert!(overlay.pointer().is_none());
        assert_eq!(overlay.marks().len(), 2);
        if let OverlayMark::Number(first) = &overlay.marks()[0] {
            assert_eq!(first.index, 1);
            assert_eq!(first.text, "1");
            assert_approx_f32(first.bounds.x, 120.0 - 13.5, 1e-4);
            assert_approx_f32(first.bounds.y, 80.0 - 13.5, 1e-4);
        } else {
            panic!("expected number badge");
        }

        // Exact OpenSky JSON IPC deserialization.
        let step: OverlayStep =
            serde_json::from_str(r#"{"action":"pointer","x":500,"y":400,"slow":true}"#)
                .expect("pointer JSON should parse");
        assert_eq!(
            step,
            OverlayStep::Pointer {
                x: 500.0,
                y: 400.0,
                slow: true,
            }
        );

        // Rasterization succeeds and draws non-transparent pixels.
        let pixmap = overlay
            .render_to_pixmap(1000.0)
            .expect("overlay pixmap should render");
        assert_eq!(pixmap.width(), 1920);
        assert_eq!(pixmap.height(), 1080);
        assert!(pixmap.data().iter().any(|&b| b > 0));
    }

    #[test]
    fn cubic_bezier_ease_out_is_monotonic_and_fast_starting() {
        let (x1, y1, x2, y2) = OVERLAY_EASE_OUT;
        assert_approx_f64(cubic_bezier_ease(x1, y1, x2, y2, 0.0), 0.0, 1e-9);
        assert_approx_f64(cubic_bezier_ease(x1, y1, x2, y2, 1.0), 1.0, 1e-9);
        let mid = cubic_bezier_ease(x1, y1, x2, y2, 0.5);
        assert!(mid > 0.75 && mid < 0.95);
        let mut prev = 0.0;
        for i in 1..=20 {
            let cur = cubic_bezier_ease(x1, y1, x2, y2, (i as f64) / 20.0);
            assert!(cur >= prev);
            prev = cur;
        }
    }

    #[test]
    fn peak_pointer_path_builds_cleanly() {
        let path = build_peak_pointer_path().expect("peak path should be valid");
        let bounds = path.bounds();
        assert_approx_f32(bounds.left(), 18.0, 1e-3);
        assert_approx_f32(bounds.right(), 109.0, 1e-3);
        assert_approx_f32(bounds.bottom(), 87.0, 1e-3);
        // Verify quadratic peak crest stays near y ~ 26.75 (between 24 and 30).
        assert!(bounds.top() >= 24.0 && bounds.top() <= 30.0);
    }

    #[test]
    fn windows_pointer_tip_stays_pinned_under_rotation_and_tap_scale() {
        let mut overlay = OverlayState::new(VIEWPORT_1080P, 1.0, OverlayPlatform::Windows, false);
        overlay.handle_mark(
            OverlayStep::Pointer {
                x: 500.0,
                y: 500.0,
                slow: false,
            },
            None,
            0.0,
        );
        overlay.handle_mark(OverlayStep::Tap, None, 300.0);

        for (ts, expected_scale) in [(250.0, 1.0), (400.0, OVERLAY_POINTER_TAP_SCALE)] {
            let pose = overlay.pointer_pose(ts).expect("pointer connected");
            assert_approx_f32(pose.scale, expected_scale, 1e-3);
            let xform =
                gliding_pointer_transform(pose, OverlayPlatform::Windows, Transform::identity());
            let mut svg_tip = Point::from_xy(68.43, 23.23);
            xform.map_point(&mut svg_tip);
            assert_approx_f32(svg_tip.x, pose.tip.x, 1e-2);
            assert_approx_f32(svg_tip.y, pose.tip.y, 1e-2);
        }
    }

    #[test]
    fn overlay_reduced_motion_snaps_pointer_and_disables_animations() {
        let mut overlay = OverlayState::new(VIEWPORT_1080P, 1.0, OverlayPlatform::MacOs, true);
        overlay.handle_mark(
            OverlayStep::Pointer {
                x: 500.0,
                y: 250.0,
                slow: true,
            },
            None,
            100.0,
        );
        overlay.handle_mark(OverlayStep::Tap, None, 100.0);
        let pose = overlay.pointer_pose(100.0).expect("pointer connected");
        assert_approx_f32(pose.tip.x, 960.0, 1e-3);
        assert_approx_f32(pose.tip.y, 270.0, 1e-3);
        assert_approx_f32(pose.opacity, 1.0, 1e-3);
        assert_approx_f32(pose.scale, 1.0, 1e-3);
        assert!(!pose.is_animating);
        assert!(!overlay.needs_animation(100.0));
    }
}
