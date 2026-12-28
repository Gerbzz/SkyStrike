//! Pure-Rust `egui` rewrite of the PWDS 2026 Obsidian-Dusk & Strike Orange animated horizon
//! backdrop and onboarding hero artwork.
//!
//! Combines:
//! - Altitude-driven atmospheric sky, twinkling starfield, Strike Orange horizon solar corona,
//!   5-layer ridged multifractal mountain parallax, drifting valley mist, procedural above-cloud
//!   sea, readability scrim, and vertical altimeter rail (adapted from `opensky/app/sky.js` &
//!   `wave.js` into PWDS 2026 Dark-Studio tokens).
//! - Decorative onboarding hero band illustrations: [`ShareArtSpec`], [`PermissionsArtSpec`],
//!   and the scripted [`PracticeStageSpec`] with the PWDS "Drop" companion cursor (adapted from
//!   `FreefallApp/OnboardingArt.swift`).

use std::sync::OnceLock;
use std::time::Duration;

use egui::{
    Align2, Color32, ColorImage, CornerRadius, Mesh, Painter, Pos2, Rect, Response, Sense, Shape,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};

use crate::theme::{companion, font_body, font_mono, font_semibold};

/// Canonical backdrop width from the reference horizon canvas (`sky.js`).
pub const CANONICAL_WIDTH: f32 = 720.0;

/// Canonical backdrop height from the reference horizon canvas (`sky.js`).
pub const CANONICAL_HEIGHT: f32 = 596.0;

/// Canonical height for the onboarding practice stage (`OnboardingArt.swift`).
pub const PRACTICE_STAGE_HEIGHT: f32 = 168.0;

/// Duration of the cubic ease-out altitude climb transition in seconds (`1400 ms` in `sky.js`).
pub const CLIMB_DURATION_S: f64 = 1.4;

/// Deterministic frozen timestamp used when reduced motion is enabled (`52000 ms` in `sky.js`).
pub const REDUCED_MOTION_TIME_S: f64 = 52.0;

/// Target animation cadence for mist drift and star twinkle (~30 FPS, matching `sky.js`).
pub const ANIMATION_FRAME_INTERVAL_MS: u64 = 33;

/// Number of procedural twinkling stars rendered in the night/dusk sky.
pub const STAR_COUNT: usize = 120;

/// Number of horizontal height samples per mountain ridge (`0..=240`, step 3 px across 720 px).
pub const RIDGE_SAMPLES: usize = 241;

/// Raster width of each procedural cloud puff sprite (half of 420 px, GPU linearly filtered).
const PUFF_TEX_WIDTH: usize = 210;

/// Raster height of each procedural cloud puff sprite (half of 200 px, GPU linearly filtered).
const PUFF_TEX_HEIGHT: usize = 100;

/// Full normalized UV rectangle `[0, 0]..=[1, 1]`.
const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

/// Deterministic hash in `[0.0, 1.0)` matching `opensky/app/wave.js`.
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

/// 6-octave ridged multifractal mountain profile matching `opensky/app/wave.js`.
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

/// Clamped cubic Hermite smoothstep in `[0.0, 1.0]`.
#[inline]
pub fn smoothstep(from: f32, to: f32, x: f32) -> f32 {
    if (to - from).abs() <= f32::EPSILON {
        return if x >= to { 1.0 } else { 0.0 };
    }
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Cubic ease-out `1 - (1 - t)^3` clamped to `[0.0, 1.0]`.
#[inline]
pub fn ease_out_cubic(t: f32) -> f32 {
    let clamped = t.clamp(0.0, 1.0);
    1.0 - (1.0 - clamped).powi(3)
}

/// Linearly interpolates two `[r, g, b]` triplets in `0.0..=255.0`.
#[inline]
pub fn rgb_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Converts a floating `[r, g, b]` triplet (`0..=255`) and `alpha` (`0..=1`) into a
/// premultiplied `egui::Color32`.
#[inline]
pub fn rgb_to_color32(rgb: [f32; 3], alpha: f32) -> Color32 {
    let r = rgb[0].round().clamp(0.0, 255.0) as u8;
    let g = rgb[1].round().clamp(0.0, 255.0) as u8;
    let b = rgb[2].round().clamp(0.0, 255.0) as u8;
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

#[inline]
const fn hex_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xFF) as f32,
        ((hex >> 8) & 0xFF) as f32,
        (hex & 0xFF) as f32,
    ]
}

#[inline]
const fn color_from_rgba_bytes(rgba: [u8; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied_const(rgba[0], rgba[1], rgba[2], rgba[3])
}

/// Named setup/onboarding step altitudes matching `opensky/app/setup.js`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SkyAltitude {
    /// Obsidian night at the foot of the peaks (`0.00`).
    Welcome,
    /// Microphone / speech selection (`0.12`).
    Mic,
    /// Voice model setup (`0.12`).
    Voice,
    /// AI provider / share policy (`0.24`).
    Ai,
    /// Privacy & screen share step (`0.24`).
    Share,
    /// System permissions step (`0.36`).
    Permissions,
    /// Global shortcut step (`0.47`).
    Shortcut,
    /// Practice directory run (`0.56`).
    Practice,
    /// Above the clouds, ready to fly (`1.00`).
    Ready,
    /// Arbitrary normalized altitude clamped to `[0.0, 1.0]`.
    Custom(f32),
}

impl SkyAltitude {
    /// Returns the normalized sky altitude in `[0.0, 1.0]`.
    pub fn height(self) -> f32 {
        match self {
            Self::Welcome => 0.0,
            Self::Mic | Self::Voice => 0.12,
            Self::Ai | Self::Share => 0.24,
            Self::Permissions => 0.36,
            Self::Shortcut => 0.47,
            Self::Practice => 0.56,
            Self::Ready => 1.0,
            Self::Custom(h) => h.clamp(0.0, 1.0),
        }
    }

    /// Normalized altimeter rail needle progress in `[0.0, 1.0]`.
    pub fn step_progress(self) -> f32 {
        match self {
            Self::Welcome => 0.0,
            Self::Mic | Self::Voice => 1.0 / 6.0,
            Self::Ai | Self::Share => 2.0 / 6.0,
            Self::Permissions => 3.0 / 6.0,
            Self::Shortcut => 4.0 / 6.0,
            Self::Practice => 5.0 / 6.0,
            Self::Ready => 1.0,
            Self::Custom(h) => h.clamp(0.0, 1.0),
        }
    }
}

/// Atmospheric color sample for a single altitude stop (`0.0`, `0.5`, or `1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyStop {
    /// Zenith sky color (`y = 0`).
    pub top: [f32; 3],
    /// Mid-altitude band (`55%` down sky gradient).
    pub middle: [f32; 3],
    /// Horizon band (`100%` of sky gradient).
    pub horizon: [f32; 3],
    /// Nearest mountain ridge ink color.
    pub ink: [f32; 3],
    /// Radial horizon glow core color.
    pub glow: [f32; 3],
}

impl SkyStop {
    /// Interpolates smoothly between two atmospheric stops.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            top: rgb_lerp(self.top, other.top, t),
            middle: rgb_lerp(self.middle, other.middle, t),
            horizon: rgb_lerp(self.horizon, other.horizon, t),
            ink: rgb_lerp(self.ink, other.ink, t),
            glow: rgb_lerp(self.glow, other.glow, t),
        }
    }
}

/// Complete atmospheric palette for the animated horizon canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyPalette {
    /// Unique tag used to detect palette switches for cached cloud puff textures.
    pub cache_key: u64,
    /// Three altitude keyframes: `[0.0 (foot), 0.5 (dusk/ridge), 1.0 (above clouds)]`.
    pub stops: [SkyStop; 3],
    /// Starfield base RGB tint.
    pub star_tint: [f32; 3],
    /// Cloud underside shadow RGB for procedural puff textures.
    pub cloud_shadow: [f32; 3],
    /// Cloud upper sunlit highlight RGB for procedural puff textures.
    pub cloud_highlight: [f32; 3],
    /// Lower cloud-sea veil RGB when `height` approaches `1.0`.
    pub veil_color: [f32; 3],
    /// Bottom readability scrim RGB (`#scrim` equivalent).
    pub scrim_bottom: [f32; 3],
    /// Ridge rim-light highlight RGB blended onto mountain crests.
    pub rim_tint: [f32; 3],
    /// Active needle & completed tick color on the altimeter rail.
    pub altimeter_accent: Color32,
}

impl SkyPalette {
    /// PWDS 2026 Dark-Studio Obsidian-Dusk & Strike Orange horizon palette.
    ///
    /// Anchored to PWDS tokens (`#0c0e13` / `#111318` obsidian canvas, `#f97316` Strike Orange,
    /// `#fb923c` warm horizon blaze, `#38bdf8` telemetry sky altitude).
    pub const OBSIDIAN_DUSK: Self = Self {
        cache_key: 0x5057_4453_0001,
        stops: [
            // 0.0: Deep obsidian night with smoldering Strike Orange ember on the horizon.
            SkyStop {
                top: hex_rgb(0x070910),
                middle: hex_rgb(0x111626),
                horizon: hex_rgb(0x522719),
                ink: hex_rgb(0x0B0D11),
                glow: hex_rgb(0xF97316),
            },
            // 0.5: Obsidian-dusk plum slate breaking into luminous Strike Orange alpenglow.
            SkyStop {
                top: hex_rgb(0x0E1529),
                middle: hex_rgb(0x2B2239),
                horizon: hex_rgb(0xE25F1A),
                ink: hex_rgb(0x111318),
                glow: hex_rgb(0xFF8A3D),
            },
            // 1.0: High-altitude twilight cobalt opening into radiant Strike Orange-gold cloud tops.
            SkyStop {
                top: hex_rgb(0x13284C),
                middle: hex_rgb(0x2B6AA3),
                horizon: hex_rgb(0xFDBA74),
                ink: hex_rgb(0x182235),
                glow: hex_rgb(0xFFE8C8),
            },
        ],
        star_tint: hex_rgb(0xE6EEFF),
        cloud_shadow: hex_rgb(0x5A3A48),
        cloud_highlight: hex_rgb(0xFFDFC4),
        veil_color: hex_rgb(0x181B22),
        scrim_bottom: hex_rgb(0x0C0E13),
        rim_tint: hex_rgb(0xFF9F5A),
        altimeter_accent: Color32::from_rgb(0xF9, 0x73, 0x16),
    };

    /// PWDS Light-Studio warm dawn-to-daylight palette echoing `OnboardingStyle.swift`'s
    /// `skyLight` (`#A9C6F2` -> `#D3DCEF` -> `#F8D9C2` -> `#F6BE9E`).
    pub const DAYLIGHT_STUDIO: Self = Self {
        cache_key: 0x5057_4453_0002,
        stops: [
            // 0.0: Pre-dawn slate blue with warm apricot horizon.
            SkyStop {
                top: hex_rgb(0x294473),
                middle: hex_rgb(0x6389BD),
                horizon: hex_rgb(0xF2B996),
                ink: hex_rgb(0x1F2B42),
                glow: hex_rgb(0xF97316),
            },
            // 0.5: Crisp morning sky with soft Strike Orange peach glow.
            SkyStop {
                top: hex_rgb(0x5E93D6),
                middle: hex_rgb(0xA9C6F2),
                horizon: hex_rgb(0xF8D9C2),
                ink: hex_rgb(0x364E75),
                glow: hex_rgb(0xFDBA74),
            },
            // 1.0: Bright daylight above white clouds.
            SkyStop {
                top: hex_rgb(0x3582E0),
                middle: hex_rgb(0x8DC4F8),
                horizon: hex_rgb(0xFFF3E6),
                ink: hex_rgb(0x476D9E),
                glow: hex_rgb(0xFFFFFF),
            },
        ],
        star_tint: hex_rgb(0xFFFFFF),
        cloud_shadow: hex_rgb(0x82B2E8),
        cloud_highlight: hex_rgb(0xFFFFFF),
        veil_color: hex_rgb(0xF4F7FC),
        scrim_bottom: hex_rgb(0xF3F4F6),
        rim_tint: hex_rgb(0xFFFFFF),
        altimeter_accent: Color32::from_rgb(0xC2, 0x41, 0x0C),
    };

    /// Selects the cohesive PWDS palette for the current dark/light UI mode.
    pub const fn for_dark(dark_mode: bool) -> Self {
        if dark_mode {
            Self::OBSIDIAN_DUSK
        } else {
            Self::DAYLIGHT_STUDIO
        }
    }

    /// Samples the 3-stop sky atmosphere at normalized `height` in `[0.0, 1.0]`.
    pub fn sample(&self, height: f32) -> SkyStop {
        let up = height.clamp(0.0, 1.0);
        if up < 0.5 {
            self.stops[0].lerp(self.stops[1], up * 2.0)
        } else {
            self.stops[1].lerp(self.stops[2], (up - 0.5) * 2.0)
        }
    }
}

/// Precomputed mountain ridge row matching `rows` in `opensky/app/sky.js`.
#[derive(Debug, Clone)]
pub struct RidgeLayer {
    /// Canonical baseline Y coordinate in `[0, 596]`.
    pub base_y: f32,
    /// Peak amplitude multiplier.
    pub tall: f32,
    /// Horizontal spatial frequency.
    pub rate: f64,
    /// Deterministic noise seed.
    pub seed: f64,
    /// Precomputed 241 height samples across canonical `0..=720` (step 3).
    pub heights: Vec<f32>,
}

/// Five parallax ridge descriptors ported verbatim from `opensky/app/sky.js`.
const RIDGE_SPECS: [(f32, f32, f64, f64); 5] = [
    (292.0, 150.0, 0.011, 3.0),
    (342.0, 140.0, 0.0125, 41.0),
    (396.0, 128.0, 0.0105, 87.0),
    (462.0, 112.0, 0.0095, 133.0),
    (540.0, 96.0, 0.008, 211.0),
];

/// Depth blend weights from horizon mist toward nearest peak ink (`sky.js` line 128).
const RIDGE_INK_WEIGHTS: [f32; 5] = [0.20, 0.42, 0.63, 0.83, 0.97];

/// Builds all 5 deterministic parallax mountain ridge layers.
pub fn build_ridge_layers() -> [RidgeLayer; 5] {
    static CACHED_RIDGE_LAYERS: OnceLock<[RidgeLayer; 5]> = OnceLock::new();
    CACHED_RIDGE_LAYERS
        .get_or_init(|| {
            RIDGE_SPECS.map(|(base_y, tall, rate, seed)| {
                let heights = (0..RIDGE_SAMPLES)
                    .map(|i| ridge((i as f64) * 3.0 * rate, seed) as f32)
                    .collect();
                RidgeLayer {
                    base_y,
                    tall,
                    rate,
                    seed,
                    heights,
                }
            })
        })
        .clone()
}

/// Procedural soft cloud puff rasterizer ported from `puff(seed, flat)` in `opensky/app/sky.js`.
///
/// Renders two passes (underside shadow offset by `+14 px` and upper sunlit highlight) of 64
/// deterministic radial-gradient lobes using Porter-Duff `source-over` compositing, returning
/// a premultiplied [`ColorImage`] suitable for linear GPU filtering.
pub fn generate_puff_image(
    seed: f64,
    flat: bool,
    shadow_rgb: [f32; 3],
    highlight_rgb: [f32; 3],
) -> ColorImage {
    let w = PUFF_TEX_WIDTH;
    let h = PUFF_TEX_HEIGHT;
    let scale_x = (w as f32) / 420.0;
    let scale_y = (h as f32) / 200.0;

    // Premultiplied linear-ish float buffer [r, g, b, a] in 0..=1.
    let mut buf = vec![[0.0f32; 4]; w * h];

    let vertical_spread = if flat { 20.0 } else { 74.0 };
    let passes = [(shadow_rgb, 14.0f32), (highlight_rgb, 0.0f32)];
    for (rgb, drop) in passes {
        let sr = (rgb[0] / 255.0).clamp(0.0, 1.0);
        let sg = (rgb[1] / 255.0).clamp(0.0, 1.0);
        let sb = (rgb[2] / 255.0).clamp(0.0, 1.0);

        for i in 0..64 {
            let fi = f64::from(i);
            let u = (hash(seed + fi) + hash(seed + fi + 99.0) - 1.0) as f32;
            let cx = (210.0 + u * 165.0) * scale_x;
            let r =
                ((16.0 + (hash(seed + fi * 3.0) as f32) * 36.0) * (1.0 - u.abs() * 0.5)) * scale_x;
            let cy = (142.0 - (hash(seed + fi * 7.0) as f32) * vertical_spread * (1.0 - u.abs())
                + drop)
                * scale_y;
            let focal_y = cy - r * 0.25;

            if r <= 0.5 {
                continue;
            }
            let min_x = (cx - r).floor().max(0.0) as usize;
            let max_x = ((cx + r).ceil() as usize).min(w.saturating_sub(1));
            let min_y = (cy - r).floor().max(0.0) as usize;
            let max_y = ((cy + r).ceil() as usize).min(h.saturating_sub(1));
            let inv_r = 1.0 / r;
            let r2 = r * r;

            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                let dy_c = fy - cy;
                let dy_f = fy - focal_y;
                let dy_c2 = dy_c * dy_c;
                let dy_f2 = dy_f * dy_f;
                let row = &mut buf[py * w..(py + 1) * w];
                for (px, dst) in row.iter_mut().enumerate().take(max_x + 1).skip(min_x) {
                    let fx = px as f32 + 0.5;
                    let dx = fx - cx;
                    let dx2 = dx * dx;
                    let d2_outer = dx2 + dy_c2;
                    if d2_outer >= r2 {
                        continue;
                    }
                    // Smooth focal radial falloff approximating HTML5 createRadialGradient(x, y-0.25r, 0, x, y, r).
                    let dist_outer = d2_outer.sqrt() * inv_r;
                    let dist_focal = (dx2 + dy_f2).sqrt() * inv_r;
                    let t = (0.65 * dist_outer + 0.35 * dist_focal).clamp(0.0, 1.0);
                    let src_a = 0.5 * (1.0 - t);
                    if src_a <= 0.001 {
                        continue;
                    }
                    let inv_a = 1.0 - src_a;
                    dst[0] = sr * src_a + dst[0] * inv_a;
                    dst[1] = sg * src_a + dst[1] * inv_a;
                    dst[2] = sb * src_a + dst[2] * inv_a;
                    dst[3] = src_a + dst[3] * inv_a;
                }
            }
        }
    }

    let pixels = buf
        .into_iter()
        .map(|[r, g, b, a]| {
            let au = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
            let ru = ((r.clamp(0.0, 1.0) * 255.0).round() as u8).min(au);
            let gu = ((g.clamp(0.0, 1.0) * 255.0).round() as u8).min(au);
            let bu = ((b.clamp(0.0, 1.0) * 255.0).round() as u8).min(au);
            Color32::from_rgba_premultiplied(ru, gu, bu, au)
        })
        .collect();

    ColorImage::new([w, h], pixels)
}

/// Configuration for [`SkyBackdrop`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyBackdropConfig {
    /// Active atmospheric palette (`SkyPalette::OBSIDIAN_DUSK` by default).
    pub palette: SkyPalette,
    /// When `true`, snaps altitude transitions immediately and freezes mist/twinkle at
    /// [`REDUCED_MOTION_TIME_S`].
    pub reduced_motion: bool,
    /// Draws a subtle lower readability scrim that fades out at peak daylight/cloud height.
    pub show_scrim: bool,
    /// Draws the left-edge vertical altimeter tick rail and Strike Orange needle.
    pub show_altimeter: bool,
    /// Optional explicit altimeter needle position `[0.0, 1.0]`. Defaults to current sky height.
    pub altimeter_progress: Option<f32>,
    /// Number of major step intervals on the altimeter rail (each subdivided into 4 ticks).
    pub altimeter_steps: usize,
    /// Optional rounded clipping border outline (purely decorative; 0.0 disables).
    pub border_corner_radius: f32,
}

impl Default for SkyBackdropConfig {
    fn default() -> Self {
        Self {
            palette: SkyPalette::OBSIDIAN_DUSK,
            reduced_motion: false,
            show_scrim: true,
            show_altimeter: false,
            altimeter_progress: None,
            altimeter_steps: 6,
            border_corner_radius: 0.0,
        }
    }
}

/// Animated pure-Rust `egui` horizon backdrop with PWDS Obsidian-Dusk & Strike Orange grading.
pub struct SkyBackdrop {
    height: f32,
    from_height: f32,
    target_height: f32,
    climb_began_s: Option<f64>,
    ridges: [RidgeLayer; 5],
    puff_textures: Option<[TextureHandle; 4]>,
    cached_palette_key: u64,
    config: SkyBackdropConfig,
}

impl Default for SkyBackdrop {
    fn default() -> Self {
        Self::obsidian_dusk()
    }
}

impl SkyBackdrop {
    /// Creates a new backdrop initialized at ground altitude (`0.0`) with the given config.
    pub fn new(config: SkyBackdropConfig) -> Self {
        Self {
            height: 0.0,
            from_height: 0.0,
            target_height: 0.0,
            climb_began_s: None,
            ridges: build_ridge_layers(),
            puff_textures: None,
            cached_palette_key: 0,
            config,
        }
    }

    /// Creates a backdrop configured with PWDS Obsidian-Dusk & Strike Orange tokens.
    pub fn obsidian_dusk() -> Self {
        Self::new(SkyBackdropConfig::default())
    }

    /// Creates a backdrop configured with PWDS Daylight-Studio tokens.
    pub fn daylight_studio() -> Self {
        Self::new(SkyBackdropConfig {
            palette: SkyPalette::DAYLIGHT_STUDIO,
            ..SkyBackdropConfig::default()
        })
    }

    /// Returns a shared reference to the current backdrop configuration.
    pub const fn config(&self) -> &SkyBackdropConfig {
        &self.config
    }

    /// Returns a mutable reference to the backdrop configuration.
    pub fn config_mut(&mut self) -> &mut SkyBackdropConfig {
        &mut self.config
    }

    /// Current interpolated sky altitude in `[0.0, 1.0]`.
    pub const fn height(&self) -> f32 {
        self.height
    }

    /// Target sky altitude in `[0.0, 1.0]`.
    pub const fn target_height(&self) -> f32 {
        self.target_height
    }

    /// Returns the 5 precomputed mountain ridge layers.
    pub fn ridges(&self) -> &[RidgeLayer; 5] {
        &self.ridges
    }

    /// Sets sky altitude immediately without transition.
    pub fn set_height_immediate(&mut self, height: f32) {
        let clamped = height.clamp(0.0, 1.0);
        self.height = clamped;
        self.from_height = clamped;
        self.target_height = clamped;
        self.climb_began_s = None;
    }

    /// Starts a smooth `1.4 s` cubic ease-out climb toward `target` (or snaps immediately when
    /// `reduced_motion` is enabled).
    pub fn climb_to(&mut self, target: f32, now_s: f64) {
        let clamped = target.clamp(0.0, 1.0);
        if self.config.reduced_motion {
            self.set_height_immediate(clamped);
            return;
        }
        self.from_height = self.height;
        self.target_height = clamped;
        self.climb_began_s = Some(now_s);
    }

    /// Starts a climb to a named setup [`SkyAltitude`], also syncing altimeter progress if enabled.
    pub fn climb_to_altitude(&mut self, altitude: SkyAltitude, now_s: f64) {
        self.config.altimeter_progress = Some(altitude.step_progress());
        self.climb_to(altitude.height(), now_s);
    }

    /// Advances the altitude climb curve to `now_s` and returns the current height in `[0.0, 1.0]`.
    pub fn advance(&mut self, now_s: f64) -> f32 {
        if self.config.reduced_motion {
            self.height = self.target_height;
            self.from_height = self.target_height;
            self.climb_began_s = None;
            return self.height;
        }
        if let Some(began) = self.climb_began_s {
            let elapsed = (now_s - began).max(0.0);
            let t = (elapsed / CLIMB_DURATION_S).min(1.0) as f32;
            let eased = ease_out_cubic(t);
            self.height = self.from_height + (self.target_height - self.from_height) * eased;
            if t >= 1.0 {
                self.height = self.target_height;
                self.climb_began_s = None;
            }
        }
        self.height
    }

    /// Returns whether an altitude transition is currently in flight.
    pub const fn is_climbing(&self) -> bool {
        self.climb_began_s.is_some()
    }

    /// Resolves the effective animation timestamp, freezing at [`REDUCED_MOTION_TIME_S`] when
    /// reduced motion is enabled.
    pub const fn render_time(&self, now_s: f64) -> f64 {
        if self.config.reduced_motion {
            REDUCED_MOTION_TIME_S
        } else {
            now_s
        }
    }

    /// Ensures the 4 procedural cloud puff textures are uploaded for the active palette.
    fn ensure_puff_textures(&mut self, ctx: &egui::Context) {
        if self.puff_textures.is_some() && self.cached_palette_key == self.config.palette.cache_key
        {
            return;
        }
        let shadow = self.config.palette.cloud_shadow;
        let highlight = self.config.palette.cloud_highlight;
        let key = self.config.palette.cache_key;

        let specs = [
            (5.0, false, "ff_sky_puff_0"),
            (23.0, false, "ff_sky_puff_1"),
            (61.0, false, "ff_sky_puff_2"),
            (90.0, true, "ff_sky_puff_mist"),
        ];
        let handles = specs.map(|(seed, flat, name)| {
            let img = generate_puff_image(seed, flat, shadow, highlight);
            ctx.load_texture(format!("{name}_{key:x}"), img, TextureOptions::LINEAR)
        });
        self.puff_textures = Some(handles);
        self.cached_palette_key = key;
    }

    /// Allocates an exact-size canvas in `ui` and paints the animated horizon backdrop.
    pub fn show(&mut self, ui: &mut Ui, size: Vec2) -> Response {
        let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
        let now_s = ui.input(|i| i.time);
        self.paint(ui, rect, now_s);
        response
    }

    /// Allocates a hero band of `size`, paints the animated sky backdrop, and composites the
    /// requested [`OnboardingHeroArt`] illustration cleanly on top.
    pub fn show_hero_band(&mut self, ui: &mut Ui, size: Vec2, art: &OnboardingHeroArt) -> Response {
        let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
        let now_s = ui.input(|i| i.time);
        self.paint(ui, rect, now_s);
        let dark_mode = self.config.palette.cache_key == SkyPalette::OBSIDIAN_DUSK.cache_key;
        let render_t = self.render_time(now_s);
        let painter = ui.painter_at(rect);
        paint_onboarding_art(&painter, rect, art, dark_mode, render_t);
        response
    }

    /// Paints the animated horizon canvas into `rect`, advancing transitions, lazily caching
    /// procedural cloud puff textures, and requesting 30 FPS repaints when motion is enabled.
    pub fn paint(&mut self, ui: &Ui, rect: Rect, now_s: f64) {
        if rect.width() <= 0.5 || rect.height() <= 0.5 {
            return;
        }
        self.advance(now_s);
        self.ensure_puff_textures(ui.ctx());
        let render_t = self.render_time(now_s);
        let painter = ui.painter_at(rect);
        self.paint_internal(&painter, rect, render_t, self.puff_textures.as_ref());

        if !self.config.reduced_motion {
            ui.ctx()
                .request_repaint_after(Duration::from_millis(ANIMATION_FRAME_INTERVAL_MS));
        }
    }

    /// Pure geometry/mesh paint entry point that requires no mutable texture cache.
    ///
    /// Useful for stateless snapshots or headless mesh verification; mist and clouds render as
    /// soft translucent layered radial fans when GPU textures have not been uploaded.
    pub fn paint_static_at(&self, painter: &Painter, rect: Rect, time_s: f64) {
        if rect.width() <= 0.5 || rect.height() <= 0.5 {
            return;
        }
        let clipped = painter.with_clip_rect(painter.clip_rect().intersect(rect));
        let render_t = self.render_time(time_s);
        self.paint_internal(&clipped, rect, render_t, self.puff_textures.as_ref());
    }

    fn paint_internal(
        &self,
        painter: &Painter,
        rect: Rect,
        time_s: f64,
        puffs: Option<&[TextureHandle; 4]>,
    ) {
        let sx = rect.width() / CANONICAL_WIDTH;
        let sy = rect.height() / CANONICAL_HEIGHT;
        let map_x = |x: f32| rect.left() + x * sx;
        let map_y = |y: f32| rect.top() + y * sy;

        let up = self.height.clamp(0.0, 1.0);
        let stop = self.config.palette.sample(up);

        // 1. Three-stop vertical sky gradient (0 -> 0.55 -> 1.0 across y = 0..470, solid below).
        paint_sky_gradient(painter, rect, &stop, map_y(470.0));

        // 2. Twinkling starfield fading out as altitude rises (0.1 -> 0.5).
        let star_vis = 1.0 - smoothstep(0.1, 0.5, up);
        if star_vis > 0.005 {
            let time_phase = (time_s * 1000.0) / 900.0;
            let star_scale = sx.min(sy).max(0.6);
            let y_shift = up * 90.0;
            for star in star_specs() {
                let twinkle = 0.75 + 0.25 * ((time_phase + star.phase).sin() as f32);
                let alpha = star_vis * star.base_alpha * twinkle;
                if alpha <= 0.01 {
                    continue;
                }
                let px = map_x(star.x);
                let py = map_y(star.y + y_shift);
                let color = rgb_to_color32(self.config.palette.star_tint, alpha);
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(px, py),
                        Vec2::splat(star.base_size * star_scale),
                    ),
                    CornerRadius::ZERO,
                    color,
                );
            }
        }

        // 3. Strike Orange radial horizon solar glow at (540, 330 - up * 60), r = 380.
        let glow_center = Pos2::new(map_x(540.0), map_y(330.0 - up * 60.0));
        let glow_core = rgb_lerp(stop.horizon, stop.glow, 0.65);
        paint_radial_glow(
            painter,
            glow_center,
            380.0 * sx,
            380.0 * sy,
            glow_core,
            stop.horizon,
            0.54,
        );

        // 4. Five parallax mountain ridge layers with vertical mist gradient, Strike Orange
        //    rim-light crest stroke, and drifting valley mist.
        let fall = smoothstep(0.68, 1.0, up);
        let mist_base = rgb_lerp(stop.horizon, stop.middle, 0.35);

        for (depth, row) in self.ridges.iter().enumerate() {
            let depth_f = depth as f32;
            let row_y = row.base_y + up * 26.0 * depth_f + fall * (120.0 + depth_f * 95.0);
            let ridge_top_rgb = rgb_lerp(mist_base, stop.ink, RIDGE_INK_WEIGHTS[depth]);
            let bottom_mist_factor = if depth < 4 {
                0.42 - depth_f * 0.08
            } else {
                0.0
            };
            let ridge_bot_rgb = rgb_lerp(ridge_top_rgb, stop.horizon, bottom_mist_factor);

            let grad_top_y = map_y(row_y - 80.0);
            let grad_bot_y = map_y(row_y + 130.0);
            let inv_grad_span = 1.0 / (grad_bot_y - grad_top_y).max(1.0);
            let bot_t = ((rect.bottom() - grad_top_y) * inv_grad_span).clamp(0.0, 1.0);
            let bot_color = rgb_to_color32(rgb_lerp(ridge_top_rgb, ridge_bot_rgb, bot_t), 1.0);
            let tall_scale = row.tall * 1.5;

            let mut mesh = Mesh::default();
            mesh.reserve_vertices(RIDGE_SAMPLES * 2);
            mesh.reserve_triangles((RIDGE_SAMPLES - 1) * 2);

            let mut crest = Vec::with_capacity(RIDGE_SAMPLES);
            for (i, &h_val) in row.heights.iter().enumerate() {
                let x = map_x((i as f32) * 3.0);
                let crest_y = map_y(row_y - (h_val - 0.42) * tall_scale);
                crest.push(Pos2::new(x, crest_y));

                let top_t = ((crest_y - grad_top_y) * inv_grad_span).clamp(0.0, 1.0);
                let top_color = rgb_to_color32(rgb_lerp(ridge_top_rgb, ridge_bot_rgb, top_t), 1.0);

                let idx = (i * 2) as u32;
                mesh.colored_vertex(Pos2::new(x, crest_y), top_color);
                mesh.colored_vertex(Pos2::new(x, rect.bottom()), bot_color);
                if i > 0 {
                    let prev = idx - 2;
                    mesh.add_triangle(prev, idx, prev + 1);
                    mesh.add_triangle(idx, idx + 1, prev + 1);
                }
            }
            painter.add(Shape::from(mesh));

            // Crisp horizon/Strike Orange rim light along ridge crest.
            let rim_rgb = rgb_lerp(ridge_top_rgb, self.config.palette.rim_tint, 0.52);
            let rim_alpha = (0.34 - depth_f * 0.06).max(0.04);
            painter.add(Shape::line(
                crest,
                Stroke::new(1.0, rgb_to_color32(rim_rgb, rim_alpha)),
            ));

            // Drifting valley mist behind foreground ridges.
            if depth < 4 && up < 0.9 {
                let mist_alpha = 0.13 * (1.0 - fall);
                if mist_alpha > 0.005 {
                    let drift = ((time_s as f32) * (0.4 + depth_f * 0.35)).rem_euclid(360.0);
                    let mist_w = 560.0 * sx;
                    let mist_h = 150.0 * sy;
                    for (dx, dy) in [(-240.0, -70.0), (150.0, -60.0)] {
                        let mrect = Rect::from_min_size(
                            Pos2::new(map_x(drift + dx), map_y(row_y + dy)),
                            Vec2::new(mist_w, mist_h),
                        );
                        paint_cloud_sprite(
                            painter,
                            puffs.map(|t| &t[3]),
                            mrect,
                            mist_alpha,
                            self.config.palette.cloud_highlight,
                        );
                    }
                }
            }
        }

        // 5. Above-the-clouds sea as altitude climbs past 0.66.
        let cover = smoothstep(0.66, 0.98, up);
        if cover > 0.005 {
            for r in 0..5usize {
                let rf = r as f32;
                let scale = (0.9 + rf * 0.32) * 0.8;
                let cw = 420.0 * scale * sx;
                let ch = 200.0 * scale * sy;
                let y = map_y(292.0 + rf * 62.0 + (1.0 - cover) * 260.0);
                for i in 0..6usize {
                    let raw_x = (i as f32) * 190.0 + rf * 83.0 + (time_s as f32) * (2.0 + rf * 2.2);
                    let x = map_x(raw_x.rem_euclid(1140.0) - 330.0);
                    let crect = Rect::from_min_size(Pos2::new(x, y), Vec2::new(cw, ch));
                    let sprite = puffs.map(|t| &t[(i + r) % 3]);
                    paint_cloud_sprite(
                        painter,
                        sprite,
                        crect,
                        cover,
                        self.config.palette.cloud_highlight,
                    );
                }
            }

            // Atmospheric cloud-deck veil from y = 400..560.
            paint_vertical_band(
                painter,
                Rect::from_min_max(Pos2::new(rect.left(), map_y(400.0)), rect.max),
                map_y(560.0),
                rgb_to_color32(self.config.palette.veil_color, 0.0),
                rgb_to_color32(self.config.palette.veil_color, 0.92 * cover),
            );
        }

        // 6. Optional lower readability scrim (fades out at full altitude).
        if self.config.show_scrim {
            let scrim_alpha = 0.76 * (1.0 - smoothstep(0.82, 1.0, up));
            if scrim_alpha > 0.01 {
                let scrim_start = rect.top() + rect.height() * 0.45;
                let scrim_end = rect.top() + rect.height() * 0.88;
                paint_vertical_band(
                    painter,
                    Rect::from_min_max(Pos2::new(rect.left(), scrim_start), rect.max),
                    scrim_end,
                    rgb_to_color32(self.config.palette.scrim_bottom, 0.0),
                    rgb_to_color32(self.config.palette.scrim_bottom, scrim_alpha),
                );
            }
        }

        // 7. Optional vertical altimeter rail (`#rail` from `setup.css` / `setup.js`).
        if self.config.show_altimeter {
            let progress = self.config.altimeter_progress.unwrap_or(up).clamp(0.0, 1.0);
            paint_altimeter_rail(
                painter,
                rect,
                progress,
                self.config.altimeter_steps.max(1),
                self.config.palette.altimeter_accent,
            );
        }

        // 8. Optional subtle glass perimeter border.
        if self.config.border_corner_radius > 0.0 {
            let radius = self.config.border_corner_radius.round().clamp(0.0, 255.0) as u8;
            painter.rect_stroke(
                rect,
                CornerRadius::same(radius),
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
                StrokeKind::Inside,
            );
        }
    }
}

/// Paints the 3-stop sky gradient (`0 -> 0.55 -> 1.0` across `rect.top()..horizon_y`, solid below).
fn paint_sky_gradient(painter: &Painter, rect: Rect, stop: &SkyStop, horizon_y: f32) {
    let top_y = rect.top();
    let bot_y = rect.bottom();
    let h_y = horizon_y.clamp(top_y + 1.0, bot_y);
    let mid_y = top_y + (h_y - top_y) * 0.55;

    let c_top = rgb_to_color32(stop.top, 1.0);
    let c_mid = rgb_to_color32(stop.middle, 1.0);
    let c_hor = rgb_to_color32(stop.horizon, 1.0);

    let mut mesh = Mesh::default();
    mesh.reserve_vertices(8);
    mesh.reserve_triangles(6);

    let rows = [(top_y, c_top), (mid_y, c_mid), (h_y, c_hor), (bot_y, c_hor)];
    for (idx_row, (y, col)) in rows.into_iter().enumerate() {
        mesh.colored_vertex(Pos2::new(rect.left(), y), col);
        mesh.colored_vertex(Pos2::new(rect.right(), y), col);
        if idx_row > 0 {
            let base = ((idx_row - 1) * 2) as u32;
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base + 1, base + 3, base + 2);
        }
    }
    painter.add(Shape::from(mesh));
}

#[derive(Clone, Copy)]
struct StarSpec {
    x: f32,
    y: f32,
    base_size: f32,
    base_alpha: f32,
    phase: f64,
}

fn star_specs() -> &'static [StarSpec; STAR_COUNT] {
    static STARS: OnceLock<[StarSpec; STAR_COUNT]> = OnceLock::new();
    STARS.get_or_init(|| {
        std::array::from_fn(|i| {
            let fi = i as f64;
            let y = (hash(fi + 9.0) as f32) * 340.0;
            let base_size = if hash(fi + 200.0) > 0.93 { 1.9 } else { 1.05 };
            let base_alpha = (0.2 + 0.7 * (hash(fi + 50.0) as f32)) * (1.0 - y / 400.0);
            let x = (hash(fi) as f32) * CANONICAL_WIDTH;
            StarSpec {
                x,
                y,
                base_size,
                base_alpha,
                phase: fi,
            }
        })
    })
}

const RADIAL_GLOW_SEGMENTS: usize = 40;

fn radial_unit_circle() -> &'static [(f32, f32); RADIAL_GLOW_SEGMENTS] {
    static UNIT_CIRCLE: OnceLock<[(f32, f32); RADIAL_GLOW_SEGMENTS]> = OnceLock::new();
    UNIT_CIRCLE.get_or_init(|| {
        std::array::from_fn(|s| {
            let angle = (s as f32) * (std::f32::consts::TAU / RADIAL_GLOW_SEGMENTS as f32);
            (angle.cos(), angle.sin())
        })
    })
}

/// Paints a smooth 3-ring radial gradient glow mesh centered at `center`.
fn paint_radial_glow(
    painter: &Painter,
    center: Pos2,
    rx: f32,
    ry: f32,
    inner_rgb: [f32; 3],
    outer_rgb: [f32; 3],
    peak_alpha: f32,
) {
    if rx <= 1.0 || ry <= 1.0 || peak_alpha <= 0.005 {
        return;
    }
    const SEGMENTS: usize = RADIAL_GLOW_SEGMENTS;
    const RINGS: [(f32, f32); 3] = [(0.34, 0.62), (0.68, 0.22), (1.0, 0.0)];

    let unit_circle = radial_unit_circle();
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(1 + RINGS.len() * SEGMENTS);
    mesh.reserve_triangles(SEGMENTS + (RINGS.len() - 1) * SEGMENTS * 2);

    mesh.colored_vertex(center, rgb_to_color32(inner_rgb, peak_alpha));

    for (ring_idx, &(radius_frac, alpha_frac)) in RINGS.iter().enumerate() {
        let color = rgb_to_color32(
            rgb_lerp(inner_rgb, outer_rgb, radius_frac),
            peak_alpha * alpha_frac,
        );
        let ring_rx = rx * radius_frac;
        let ring_ry = ry * radius_frac;
        let ring_start = (1 + ring_idx * SEGMENTS) as u32;
        for &(cos_a, sin_a) in unit_circle {
            let p = Pos2::new(center.x + cos_a * ring_rx, center.y + sin_a * ring_ry);
            mesh.colored_vertex(p, color);
        }

        if ring_idx == 0 {
            for s in 0..SEGMENTS {
                let a = ring_start + s as u32;
                let b = ring_start + ((s + 1) % SEGMENTS) as u32;
                mesh.add_triangle(0, a, b);
            }
        } else {
            let prev_start = (1 + (ring_idx - 1) * SEGMENTS) as u32;
            for s in 0..SEGMENTS {
                let next_s = ((s + 1) % SEGMENTS) as u32;
                let p0 = prev_start + s as u32;
                let p1 = prev_start + next_s;
                let c0 = ring_start + s as u32;
                let c1 = ring_start + next_s;
                mesh.add_triangle(p0, p1, c0);
                mesh.add_triangle(p1, c1, c0);
            }
        }
    }

    painter.add(Shape::from(mesh));
}

/// Paints a vertical gradient strip fading from `top_color` at `rect.top()` to `bot_color` at
/// `stop_y`, and solid `bot_color` from `stop_y` to `rect.bottom()`.
fn paint_vertical_band(
    painter: &Painter,
    rect: Rect,
    stop_y: f32,
    top_color: Color32,
    bot_color: Color32,
) {
    if rect.height() <= 0.5 {
        return;
    }
    let clamped_stop = stop_y.clamp(rect.top(), rect.bottom());
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(6);
    mesh.reserve_triangles(4);

    mesh.colored_vertex(Pos2::new(rect.left(), rect.top()), top_color);
    mesh.colored_vertex(Pos2::new(rect.right(), rect.top()), top_color);
    mesh.colored_vertex(Pos2::new(rect.left(), clamped_stop), bot_color);
    mesh.colored_vertex(Pos2::new(rect.right(), clamped_stop), bot_color);
    mesh.colored_vertex(Pos2::new(rect.left(), rect.bottom()), bot_color);
    mesh.colored_vertex(Pos2::new(rect.right(), rect.bottom()), bot_color);

    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    if rect.bottom() > clamped_stop + 0.5 {
        mesh.add_triangle(2, 3, 4);
        mesh.add_triangle(3, 5, 4);
    }
    painter.add(Shape::from(mesh));
}

/// Paints a cached procedural cloud puff sprite, or a soft radial mesh fallback if textures are
/// unavailable (e.g. headless static paint).
fn paint_cloud_sprite(
    painter: &Painter,
    texture: Option<&TextureHandle>,
    rect: Rect,
    alpha: f32,
    fallback_rgb: [f32; 3],
) {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.004 {
        return;
    }
    if let Some(tex) = texture {
        let tint = Color32::from_rgba_unmultiplied(255, 255, 255, (alpha * 255.0).round() as u8);
        painter.image(tex.id(), rect, UV_FULL, tint);
    } else {
        paint_radial_glow(
            painter,
            rect.center(),
            rect.width() * 0.45,
            rect.height() * 0.36,
            fallback_rgb,
            fallback_rgb,
            alpha * 0.42,
        );
    }
}

/// Paints the left-edge altimeter tick rail and Strike Orange needle (`#rail` in `setup.css`).
fn paint_altimeter_rail(
    painter: &Painter,
    rect: Rect,
    progress: f32,
    steps: usize,
    accent: Color32,
) {
    let sx = rect.width() / CANONICAL_WIDTH;
    let sy = rect.height() / CANONICAL_HEIGHT;
    let rail_left = rect.left() + 20.0 * sx;
    let rail_top = rect.top() + 112.0 * sy;
    let rail_height = 368.0 * sy;
    let total_ticks = steps * 4;

    let clamped_sx = sx.clamp(0.7, 1.3);
    let major_w = 13.0 * clamped_sx;
    let minor_w = 7.0 * clamped_sx;
    let inv_total_ticks = 1.0 / (total_ticks as f32);
    let color_done = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 255);
    let color_major = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 153);
    let color_minor = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 77);

    for i in 0..=total_ticks {
        let part = (i as f32) * inv_total_ticks;
        let y = rail_top + (1.0 - part) * rail_height;
        let is_major = i % 4 == 0;
        let is_done = part <= progress + 1e-4;
        let width = if is_major { major_w } else { minor_w };
        let color = if is_done {
            color_done
        } else if is_major {
            color_major
        } else {
            color_minor
        };
        painter.line_segment(
            [Pos2::new(rail_left, y), Pos2::new(rail_left + width, y)],
            Stroke::new(1.5, color),
        );
    }

    let needle_y = rail_top + (1.0 - progress) * rail_height;
    let needle_w = 20.0 * clamped_sx;
    painter.line_segment(
        [
            Pos2::new(rail_left, needle_y),
            Pos2::new(rail_left + needle_w, needle_y),
        ],
        Stroke::new(2.5, accent),
    );
}

// ============================================================================
// Onboarding Hero Artwork (pure-Rust egui port of FreefallApp/OnboardingArt.swift)
// ============================================================================

/// Data specification for the screen-share privacy illustration (`ShareArt` in `OnboardingArt.swift`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareArtSpec {
    /// Cloud provider or recipient labels (at most 3 displayed). Empty means local-only mode.
    pub recipients: Vec<String>,
    /// When `Some(app)`, draws darkened redacted windows behind the single shared app window.
    pub private_app: Option<String>,
    /// Local device pill caption when `recipients` is empty (defaults to `"This PC only"`).
    pub local_device_label: String,
}

impl Default for ShareArtSpec {
    fn default() -> Self {
        Self {
            recipients: Vec::new(),
            private_app: None,
            local_device_label: "This PC only".to_owned(),
        }
    }
}

/// Data specification for the 3-tile permissions illustration (`PermissionsArt` in `OnboardingArt.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PermissionsArtSpec {
    /// Permission grant flags for `[Act, See, Hear]`.
    pub granted: [bool; 3],
}

/// Scripted practice run phases ported from `GuidePhase` in `OnboardingView.swift`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GuidePhase {
    #[default]
    Idle,
    Asked,
    ClickField,
    Typing,
    PressSearch,
    Done,
}

impl GuidePhase {
    /// Ordered sequence played during the onboarding practice animation.
    pub const SCRIPT: [Self; 5] = [
        Self::Asked,
        Self::ClickField,
        Self::Typing,
        Self::PressSearch,
        Self::Done,
    ];

    /// Returns `true` while the scripted Drop demo is actively moving or typing.
    pub const fn is_running(self) -> bool {
        !matches!(self, Self::Idle | Self::Done)
    }

    /// Plain-English status caption for accessibility and the floating Strike Orange pill.
    pub const fn caption(self) -> &'static str {
        match self {
            Self::Idle => "Watch it search a practice app.",
            Self::Asked => "You said: search the directory for Jev.",
            Self::ClickField => "Clicking the search field",
            Self::Typing => "Typing Jev",
            Self::PressSearch => "Pressing Search",
            Self::Done => "Done. Your pointer never moved.",
        }
    }

    /// Search input contents shown inside the mock directory card.
    pub const fn query(self) -> &'static str {
        match self {
            Self::Typing | Self::PressSearch | Self::Done => "Jev",
            Self::Idle | Self::Asked | Self::ClickField => "",
        }
    }

    /// Monospaced directory result line shown in the practice card.
    pub const fn result_text(self) -> &'static str {
        match self {
            Self::Done => "Results for Jev: Jev Lindqvist",
            _ => "No search yet",
        }
    }

    /// Target position of the Drop tip in canonical `720 x 168` practice stage coordinates.
    pub const fn target_canonical(self) -> Pos2 {
        match self {
            Self::Idle | Self::Asked => PRACTICE_REST_POS,
            Self::ClickField | Self::Typing => PRACTICE_FIELD_POS,
            Self::PressSearch | Self::Done => PRACTICE_SEARCH_POS,
        }
    }

    /// Companion Drop visual state corresponding to this phase.
    pub const fn buddy_mood(self) -> PracticeBuddyMood {
        match self {
            Self::Idle => PracticeBuddyMood::Idle,
            Self::Asked => PracticeBuddyMood::Thinking,
            Self::ClickField | Self::Typing | Self::PressSearch => PracticeBuddyMood::Working,
            Self::Done => PracticeBuddyMood::Done,
        }
    }
}

/// Visual mood for the Strike Orange "Drop" companion cursor on the practice stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PracticeBuddyMood {
    #[default]
    Idle,
    Thinking,
    Working,
    Done,
}

/// Specification for the interactive-lookalike practice directory stage (`PracticeStage`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PracticeStageSpec {
    /// Current scripted guide phase.
    pub phase: GuidePhase,
    /// Optional interpolated Drop tip position in canonical `720 x 168` coordinates.
    pub drop_pos_override: Option<Pos2>,
}

/// Unified hero band illustration selector for [`SkyBackdrop::show_hero_band`].
#[derive(Debug, Clone, Default, PartialEq)]
pub enum OnboardingHeroArt {
    #[default]
    None,
    Share(ShareArtSpec),
    Permissions(PermissionsArtSpec),
    Practice(PracticeStageSpec),
}

// Canonical 720 x 168 PracticeStage geometry ported from `OnboardingArt.swift` lines 140-144.
const PRACTICE_CARD_RECT: Rect =
    Rect::from_min_max(Pos2::new(150.0, 22.0), Pos2::new(530.0, 148.0));
const PRACTICE_FIELD_POS: Pos2 = Pos2::new(150.0 + 16.0 + 150.0, 22.0 + 14.0 + 17.0 + 10.0 + 14.0);
const PRACTICE_SEARCH_POS: Pos2 = Pos2::new(
    150.0 + 16.0 + 230.0 + 8.0 + 66.0,
    22.0 + 14.0 + 17.0 + 10.0 + 20.0,
);
const PRACTICE_REST_POS: Pos2 = Pos2::new(610.0, 116.0);

/// Surface palette for the decorative onboarding hero art cards & chips.
struct ArtColors {
    paper: Color32,
    paper_subtle: Color32,
    ink: Color32,
    ink2: Color32,
    line: Color32,
    orange: Color32,
    emerald: Color32,
    shadow: Color32,
    skeleton: Color32,
    redacted: Color32,
}

impl ArtColors {
    fn for_mode(dark_mode: bool) -> Self {
        if dark_mode {
            Self {
                paper: Color32::from_rgba_unmultiplied(0x18, 0x1B, 0x22, 0xF2),
                paper_subtle: Color32::from_rgb(0x23, 0x29, 0x36),
                ink: Color32::from_rgb(0xF3, 0xF5, 0xF8),
                ink2: Color32::from_rgb(0xB0, 0xB8, 0xC6),
                line: Color32::from_rgb(0x34, 0x3C, 0x4E),
                orange: color_from_rgba_bytes(companion::STRIKE_ORANGE),
                emerald: color_from_rgba_bytes(companion::LANDED_EMERALD),
                shadow: Color32::from_rgba_unmultiplied(0x05, 0x07, 0x0C, 0x7A),
                skeleton: Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 0x24),
                redacted: Color32::from_rgba_unmultiplied(0x07, 0x09, 0x0E, 0xD8),
            }
        } else {
            Self {
                paper: Color32::WHITE,
                paper_subtle: Color32::from_rgb(0xEE, 0xF0, 0xF3),
                ink: Color32::from_rgb(0x15, 0x17, 0x1C),
                ink2: Color32::from_rgb(0x50, 0x55, 0x5F),
                line: Color32::from_rgb(0xD5, 0xD8, 0xDE),
                orange: Color32::from_rgb(0xC9, 0x3C, 0x12),
                emerald: Color32::from_rgb(0x13, 0x7A, 0x50),
                shadow: Color32::from_rgba_unmultiplied(0x00, 0x00, 0x00, 0x28),
                skeleton: Color32::from_rgba_unmultiplied(0x15, 0x17, 0x1C, 0x1A),
                redacted: Color32::from_rgba_unmultiplied(0x0B, 0x0D, 0x11, 0xD2),
            }
        }
    }
}

/// Paints the selected [`OnboardingHeroArt`] centered inside `rect`.
pub fn paint_onboarding_art(
    painter: &Painter,
    rect: Rect,
    art: &OnboardingHeroArt,
    dark_mode: bool,
    time_s: f64,
) {
    match art {
        OnboardingHeroArt::None => {}
        OnboardingHeroArt::Share(spec) => paint_share_art(painter, rect, spec, dark_mode, time_s),
        OnboardingHeroArt::Permissions(spec) => {
            paint_permissions_art(painter, rect, spec, dark_mode);
        }
        OnboardingHeroArt::Practice(spec) => {
            paint_practice_stage(painter, rect, spec, dark_mode, time_s);
        }
    }
}

/// Paints the screen-share & recipient illustration (`ShareArt` from `OnboardingArt.swift`).
pub fn paint_share_art(
    painter: &Painter,
    rect: Rect,
    spec: &ShareArtSpec,
    dark_mode: bool,
    time_s: f64,
) {
    let c = ArtColors::for_mode(dark_mode);
    let scale = (rect.width() / 560.0)
        .min(rect.height() / 168.0)
        .clamp(0.55, 1.35);
    let center = rect.center();

    // Mini window cluster sits on the left; animated transfer dots in middle; recipient chips right.
    let win_center = Pos2::new(center.x - 122.0 * scale, center.y - 6.0 * scale);
    let win_w = 190.0 * scale;
    let win_h = 112.0 * scale;

    if spec.private_app.is_some() {
        let back_a = Rect::from_center_size(
            win_center + Vec2::new(-46.0 * scale, -18.0 * scale),
            Vec2::new(150.0 * scale, 96.0 * scale),
        );
        let back_b = Rect::from_center_size(
            win_center + Vec2::new(62.0 * scale, 26.0 * scale),
            Vec2::new(120.0 * scale, 80.0 * scale),
        );
        let r = CornerRadius::same((10.0 * scale).round() as u8);
        painter.rect_filled(back_a, r, c.redacted);
        painter.rect_filled(back_b, r, c.redacted);
    }

    // Soft drop shadow + main MiniWindow.
    let win_rect = Rect::from_center_size(win_center, Vec2::new(win_w, win_h));
    let win_radius = CornerRadius::same((10.0 * scale).round() as u8);
    painter.rect_filled(
        win_rect.translate(Vec2::new(0.0, 6.0 * scale)),
        win_radius,
        c.shadow,
    );
    painter.rect(
        win_rect,
        win_radius,
        c.paper,
        Stroke::new(1.0, c.line),
        StrokeKind::Inside,
    );
    paint_traffic_dots(
        painter,
        win_rect.min + Vec2::new(10.0 * scale, 9.0 * scale),
        4.0 * scale,
        5.0 * scale,
    );

    // MiniWindow body: sidebar preview block + 4 skeleton capsule bars.
    let body_top = win_rect.top() + 24.0 * scale;
    let sidebar = Rect::from_min_size(
        Pos2::new(win_rect.left() + 10.0 * scale, body_top),
        Vec2::new(56.0 * scale, 72.0 * scale),
    );
    painter.rect_filled(
        sidebar,
        CornerRadius::same((5.0 * scale).round() as u8),
        c.skeleton,
    );

    let line_x = sidebar.right() + 8.0 * scale;
    for (idx, w) in [96.0f32, 80.0, 104.0, 60.0].into_iter().enumerate() {
        let ly = body_top + (idx as f32) * 12.0 * scale;
        let bar = Rect::from_min_size(Pos2::new(line_x, ly), Vec2::new(w * scale, 5.0 * scale));
        painter.rect_filled(bar, CornerRadius::same(3), c.skeleton);
    }

    // Bottom pill tag: "Only <App>" or "Your screen".
    let tag_text = match &spec.private_app {
        Some(app) => format!("Only {app}"),
        None => "Your screen".to_owned(),
    };
    let tag_center = Pos2::new(win_center.x, win_center.y + 62.0 * scale);
    paint_pill_badge(
        painter,
        tag_center,
        tag_text,
        11.5 * scale,
        c.paper,
        c.ink,
        Stroke::new(1.0, c.line),
    );

    // Center transfer dots + right-pointing triangle arrow.
    let arrow_y = win_center.y;
    let dots_start_x = win_rect.right() + 18.0 * scale;
    for i in 0..5 {
        let pulse = 0.55 + 0.45 * ((time_s * 3.2 - f64::from(i) * 0.55).sin() as f32).max(0.0);
        let dot_color = Color32::from_rgba_unmultiplied(
            255,
            255,
            255,
            ((0.45 + 0.50 * pulse) * 255.0).round() as u8,
        );
        let cx = dots_start_x + (i as f32) * 11.0 * scale;
        painter.circle_filled(Pos2::new(cx, arrow_y), 2.5 * scale, dot_color);
    }
    let tri_x = dots_start_x + 5.0 * 11.0 * scale;
    let tri_r = 5.5 * scale;
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(tri_x, arrow_y - tri_r),
            Pos2::new(tri_x + tri_r * 1.45, arrow_y),
            Pos2::new(tri_x, arrow_y + tri_r),
        ],
        Color32::from_rgba_unmultiplied(255, 255, 255, 235),
        Stroke::NONE,
    ));

    // Right-hand destination SkyChips.
    let chips_x = tri_x + 24.0 * scale;
    if spec.recipients.is_empty() {
        let label = if spec.local_device_label.is_empty() {
            "This PC only"
        } else {
            &spec.local_device_label
        };
        paint_sky_chip(painter, Pos2::new(chips_x, arrow_y), label, true, scale, &c);
    } else {
        let shown = &spec.recipients[..spec.recipients.len().min(3)];
        let chip_h = 32.0 * scale;
        let gap = 8.0 * scale;
        let total_h =
            (shown.len() as f32) * chip_h + ((shown.len().saturating_sub(1)) as f32) * gap;
        let start_y = arrow_y - total_h * 0.5 + chip_h * 0.5;
        for (idx, recipient) in shown.iter().enumerate() {
            let cy = start_y + (idx as f32) * (chip_h + gap);
            paint_sky_chip(painter, Pos2::new(chips_x, cy), recipient, false, scale, &c);
        }
    }
}

/// Paints the 3-tile permissions artwork (`PermissionsArt` from `OnboardingArt.swift`).
pub fn paint_permissions_art(
    painter: &Painter,
    rect: Rect,
    spec: &PermissionsArtSpec,
    dark_mode: bool,
) {
    let c = ArtColors::for_mode(dark_mode);
    let scale = (rect.width() / 360.0)
        .min(rect.height() / 140.0)
        .clamp(0.55, 1.35);

    let tile_size = 78.0 * scale;
    let spacing = 26.0 * scale;
    let total_w = tile_size * 3.0 + spacing * 2.0;
    let left_x = rect.center().x - total_w * 0.5;
    let tile_top = rect.center().y - tile_size * 0.5 - 12.0 * scale;
    let radius = CornerRadius::same((20.0 * scale).round() as u8);

    let tiles = [
        (0usize, "Act", spec.granted[0]),
        (1usize, "See", spec.granted[1]),
        (2usize, "Hear", spec.granted[2]),
    ];

    for (idx, word, granted) in tiles {
        let tx = left_x + (idx as f32) * (tile_size + spacing);
        let tile_rect = Rect::from_min_size(Pos2::new(tx, tile_top), Vec2::splat(tile_size));

        // Shadow + rounded tile card.
        painter.rect_filled(
            tile_rect.translate(Vec2::new(0.0, 5.0 * scale)),
            radius,
            c.shadow,
        );
        let border = if granted {
            Stroke::new(1.5, c.emerald)
        } else {
            Stroke::new(1.0, c.line)
        };
        painter.rect(tile_rect, radius, c.paper, border, StrokeKind::Inside);

        // Vector glyph inside tile.
        let glyph_center = tile_rect.center();
        let glyph_color = if granted { c.ink } else { c.ink2 };
        match idx {
            0 => paint_glyph_act(painter, glyph_center, 15.0 * scale, glyph_color),
            1 => paint_glyph_see(painter, glyph_center, 15.0 * scale, glyph_color, c.orange),
            _ => paint_glyph_hear(painter, glyph_center, 15.0 * scale, glyph_color),
        }

        // Top-right grant status badge.
        let badge_pos = Pos2::new(
            tile_rect.right() - 2.0 * scale,
            tile_rect.top() + 2.0 * scale,
        );
        let badge_r = 10.5 * scale;
        painter.circle_filled(badge_pos, badge_r + 2.0 * scale, c.paper);
        if granted {
            painter.circle_filled(badge_pos, badge_r, c.emerald);
            paint_checkmark(painter, badge_pos, 5.0 * scale, Color32::WHITE);
        } else {
            painter.circle_stroke(badge_pos, badge_r - 1.0, Stroke::new(1.6, c.ink2));
        }

        // Bottom caption pill.
        paint_pill_badge(
            painter,
            Pos2::new(tile_rect.center().x, tile_rect.bottom() + 18.0 * scale),
            word,
            12.5 * scale,
            c.paper,
            c.ink,
            Stroke::new(1.0, c.line),
        );
    }
}

/// Paints the scripted directory practice stage with the Strike Orange Drop cursor
/// (`PracticeStage` from `OnboardingArt.swift`).
pub fn paint_practice_stage(
    painter: &Painter,
    rect: Rect,
    spec: &PracticeStageSpec,
    dark_mode: bool,
    time_s: f64,
) {
    let c = ArtColors::for_mode(dark_mode);
    let scale = (rect.width() / CANONICAL_WIDTH)
        .min(rect.height() / PRACTICE_STAGE_HEIGHT)
        .clamp(0.45, 1.45);
    let stage_size = Vec2::new(CANONICAL_WIDTH * scale, PRACTICE_STAGE_HEIGHT * scale);
    let origin = rect.center() - stage_size * 0.5;
    let map_pt = |p: Pos2| Pos2::new(origin.x + p.x * scale, origin.y + p.y * scale);

    // Practice directory card (150, 22, 380 x 126).
    let card_rect = Rect::from_min_max(
        map_pt(PRACTICE_CARD_RECT.min),
        map_pt(PRACTICE_CARD_RECT.max),
    );
    let card_r = CornerRadius::same((12.0 * scale).round() as u8);
    painter.rect_filled(
        card_rect.translate(Vec2::new(0.0, 8.0 * scale)),
        card_r,
        c.shadow,
    );
    painter.rect(
        card_rect,
        card_r,
        c.paper,
        Stroke::new(1.0, c.line),
        StrokeKind::Inside,
    );

    // Card header: 3 traffic dots + "Practice: Directory".
    let header_y = card_rect.top() + 18.0 * scale;
    paint_traffic_dots(
        painter,
        Pos2::new(card_rect.left() + 16.0 * scale, header_y - 4.0 * scale),
        4.2 * scale,
        5.0 * scale,
    );
    painter.text(
        Pos2::new(card_rect.left() + 62.0 * scale, header_y),
        Align2::LEFT_CENTER,
        "Practice: Directory",
        font_semibold(13.0 * scale),
        c.ink,
    );

    // Search field + Search button row.
    let row_top = card_rect.top() + 41.0 * scale;
    let field_rect = Rect::from_min_size(
        Pos2::new(card_rect.left() + 16.0 * scale, row_top),
        Vec2::new(230.0 * scale, 28.0 * scale),
    );
    let field_active = matches!(spec.phase, GuidePhase::ClickField | GuidePhase::Typing);
    let field_stroke = if field_active {
        Stroke::new(2.0, c.orange)
    } else {
        Stroke::new(1.0, c.line)
    };
    let field_r = CornerRadius::same((7.0 * scale).round() as u8);
    painter.rect(
        field_rect,
        field_r,
        c.paper,
        field_stroke,
        StrokeKind::Inside,
    );

    // Magnifying glass icon inside search field.
    let glass_center = Pos2::new(
        field_rect.left() + 14.0 * scale,
        field_rect.center().y - 1.0,
    );
    painter.circle_stroke(glass_center, 4.0 * scale, Stroke::new(1.3, c.ink2));
    painter.line_segment(
        [
            glass_center + Vec2::splat(2.8 * scale),
            glass_center + Vec2::splat(6.0 * scale),
        ],
        Stroke::new(1.4, c.ink2),
    );

    let query = spec.phase.query();
    let (field_text, field_color) = if query.is_empty() {
        ("Search people", c.ink2)
    } else {
        (query, c.ink)
    };
    painter.text(
        Pos2::new(field_rect.left() + 26.0 * scale, field_rect.center().y),
        Align2::LEFT_CENTER,
        field_text,
        font_body(13.0 * scale),
        field_color,
    );

    // "Search" button.
    let btn_rect = Rect::from_min_size(
        Pos2::new(field_rect.right() + 8.0 * scale, row_top),
        Vec2::new(76.0 * scale, 28.0 * scale),
    );
    let btn_active = spec.phase == GuidePhase::PressSearch;
    let btn_stroke = if btn_active {
        Stroke::new(2.0, c.orange)
    } else {
        Stroke::new(1.0, c.line)
    };
    painter.rect(
        btn_rect,
        field_r,
        c.paper_subtle,
        btn_stroke,
        StrokeKind::Inside,
    );
    painter.text(
        btn_rect.center(),
        Align2::CENTER_CENTER,
        "Search",
        font_semibold(13.0 * scale),
        c.ink,
    );

    // Monospace result row with emerald checkmark when Done.
    let result_y = row_top + 48.0 * scale;
    let mut result_x = card_rect.left() + 16.0 * scale;
    if spec.phase == GuidePhase::Done {
        let check_pos = Pos2::new(result_x + 7.0 * scale, result_y);
        painter.circle_filled(check_pos, 6.5 * scale, c.emerald);
        paint_checkmark(painter, check_pos, 3.2 * scale, Color32::WHITE);
        result_x += 20.0 * scale;
    }
    painter.text(
        Pos2::new(result_x, result_y),
        Align2::LEFT_CENTER,
        spec.phase.result_text(),
        font_mono(11.5 * scale),
        c.ink2,
    );

    // Voice prompt bubble during `Asked`.
    if spec.phase == GuidePhase::Asked {
        paint_pill_badge(
            painter,
            map_pt(Pos2::new(565.0, 80.0)),
            "\u{201C}Search the directory for Jev\u{201D}",
            12.0 * scale,
            c.paper,
            c.ink,
            Stroke::new(1.0, c.line),
        );
    }

    // PWDS Strike Orange "Drop" companion cursor positioned with tip at target.
    let drop_canonical = spec
        .drop_pos_override
        .unwrap_or_else(|| spec.phase.target_canonical());
    let drop_tip = map_pt(drop_canonical);
    paint_practice_drop(painter, drop_tip, scale, spec.phase.buddy_mood(), time_s);

    // Floating Strike Orange caption pill while actively executing steps.
    if spec.phase.is_running() && spec.phase != GuidePhase::Asked {
        let pill_center = map_pt(drop_canonical + Vec2::new(102.0, 34.0));
        paint_pill_badge(
            painter,
            pill_center,
            spec.phase.caption(),
            11.5 * scale,
            c.orange,
            Color32::WHITE,
            Stroke::NONE,
        );
    }
}

/// Paints the 3 macOS/studio window header dots.
fn paint_traffic_dots(painter: &Painter, top_left: Pos2, radius: f32, gap: f32) {
    let colors = [
        Color32::from_rgb(0xFF, 0x5F, 0x57),
        Color32::from_rgb(0xFE, 0xBC, 0x2E),
        Color32::from_rgb(0x28, 0xC8, 0x40),
    ];
    for (i, col) in colors.into_iter().enumerate() {
        let cx = top_left.x + radius + (i as f32) * (radius * 2.0 + gap);
        let cy = top_left.y + radius;
        painter.circle_filled(Pos2::new(cx, cy), radius, col);
    }
}

/// Paints a rounded pill badge centered at `center`.
fn paint_pill_badge(
    painter: &Painter,
    center: Pos2,
    text: impl Into<String>,
    font_size: f32,
    fill: Color32,
    fg: Color32,
    stroke: Stroke,
) {
    let galley = painter.layout_no_wrap(text.into(), font_semibold(font_size), fg);
    let pad_x = font_size * 0.85;
    let h = (font_size * 1.9).max(20.0);
    let w = galley.size().x + pad_x * 2.0;
    let pill = Rect::from_center_size(center, Vec2::new(w, h));
    let r = CornerRadius::same((h * 0.5).round().clamp(1.0, 255.0) as u8);
    painter.rect(pill, r, fill, stroke, StrokeKind::Inside);
    painter.galley(
        Pos2::new(
            pill.center().x - galley.size().x * 0.5,
            pill.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
}

/// Paints a left-aligned `SkyChip` pill with an optional Strike Orange selection ring & check.
fn paint_sky_chip(
    painter: &Painter,
    left_center: Pos2,
    text: &str,
    selected: bool,
    scale: f32,
    c: &ArtColors,
) {
    let font_size = 12.5 * scale;
    let galley = painter.layout_no_wrap(text.to_owned(), font_semibold(font_size), c.ink);
    let h = 32.0 * scale;
    let check_extra = if selected { 18.0 * scale } else { 0.0 };
    let w = galley.size().x + 28.0 * scale + check_extra;
    let pill = Rect::from_min_size(
        Pos2::new(left_center.x, left_center.y - h * 0.5),
        Vec2::new(w, h),
    );
    let r = CornerRadius::same((h * 0.5).round().clamp(1.0, 255.0) as u8);

    painter.rect_filled(pill.translate(Vec2::new(0.0, 3.0 * scale)), r, c.shadow);
    let stroke = if selected {
        Stroke::new(2.0, c.orange)
    } else {
        Stroke::new(1.0, c.line)
    };
    painter.rect(pill, r, c.paper, stroke, StrokeKind::Inside);
    painter.galley(
        Pos2::new(
            pill.left() + 14.0 * scale,
            pill.center().y - galley.size().y * 0.5,
        ),
        galley,
        c.ink,
    );

    if selected {
        let check_pos = Pos2::new(pill.right() - 14.0 * scale, pill.center().y);
        painter.circle_filled(check_pos, 6.5 * scale, c.orange);
        paint_checkmark(painter, check_pos, 3.2 * scale, Color32::WHITE);
    }
}

/// Paints a crisp 2-segment checkmark centered at `center`.
fn paint_checkmark(painter: &Painter, center: Pos2, size: f32, color: Color32) {
    let stroke = Stroke::new((size * 0.38).max(1.4), color);
    let p0 = Pos2::new(center.x - size * 0.72, center.y + size * 0.05);
    let p1 = Pos2::new(center.x - size * 0.12, center.y + size * 0.68);
    let p2 = Pos2::new(center.x + size * 0.85, center.y - size * 0.58);
    painter.line_segment([p0, p1], stroke);
    painter.line_segment([p1, p2], stroke);
}

/// Minimal vector pointer/tap glyph for the `"Act"` permission tile.
fn paint_glyph_act(painter: &Painter, center: Pos2, r: f32, color: Color32) {
    let tip = Pos2::new(center.x - r * 0.45, center.y - r * 0.65);
    let pts = vec![
        tip,
        Pos2::new(center.x - r * 0.45, center.y + r * 0.62),
        Pos2::new(center.x - r * 0.02, center.y + r * 0.30),
        Pos2::new(center.x + r * 0.55, center.y + r * 0.30),
    ];
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
    painter.circle_stroke(tip, r * 0.42, Stroke::new(1.5, color));
}

/// Minimal vector capture-frame glyph for the `"See"` permission tile.
fn paint_glyph_see(painter: &Painter, center: Pos2, r: f32, color: Color32, accent: Color32) {
    let box_rect = Rect::from_center_size(center, Vec2::new(r * 1.9, r * 1.35));
    let stroke = Stroke::new(2.0, color);
    let corners = [
        (
            box_rect.left_top(),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ),
        (
            box_rect.right_top(),
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ),
        (
            box_rect.left_bottom(),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, -1.0),
        ),
        (
            box_rect.right_bottom(),
            Vec2::new(-1.0, 0.0),
            Vec2::new(0.0, -1.0),
        ),
    ];
    let leg = r * 0.48;
    for (corner, dx, dy) in corners {
        painter.line_segment([corner, corner + dx * leg], stroke);
        painter.line_segment([corner, corner + dy * leg], stroke);
    }
    painter.circle_filled(center, r * 0.30, accent);
}

/// Minimal vector microphone glyph for the `"Hear"` permission tile.
fn paint_glyph_hear(painter: &Painter, center: Pos2, r: f32, color: Color32) {
    let capsule = Rect::from_center_size(
        Pos2::new(center.x, center.y - r * 0.25),
        Vec2::new(r * 0.68, r * 1.15),
    );
    painter.rect_filled(capsule, CornerRadius::same((r * 0.34).round() as u8), color);
    let stroke = Stroke::new(2.0, color);
    let stand_top = center.y + r * 0.42;
    let stand_bot = center.y + r * 0.85;
    painter.line_segment(
        [
            Pos2::new(center.x, stand_top),
            Pos2::new(center.x, stand_bot),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - r * 0.45, stand_bot),
            Pos2::new(center.x + r * 0.45, stand_bot),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - r * 0.56, center.y + r * 0.02),
            Pos2::new(center.x - r * 0.56, center.y + r * 0.30),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + r * 0.56, center.y + r * 0.02),
            Pos2::new(center.x + r * 0.56, center.y + r * 0.30),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x - r * 0.56, center.y + r * 0.30),
            Pos2::new(center.x + r * 0.56, center.y + r * 0.30),
        ],
        stroke,
    );
}

/// Paints the glossy PWDS Strike Orange "Drop" companion cursor with its pointer tip at `tip`.
fn paint_practice_drop(
    painter: &Painter,
    tip: Pos2,
    scale: f32,
    mood: PracticeBuddyMood,
    time_s: f64,
) {
    let breath =
        1.0 + 0.05 * ((time_s * std::f64::consts::TAU / companion::BREATH_PERIOD_S).sin() as f32);
    let r = 13.0 * scale * breath;
    let body_center = tip + Vec2::new(r * 1.15, r * 1.15);

    let hi = color_from_rgba_bytes(companion::STRIKE_ORANGE_HI);
    let mid = color_from_rgba_bytes(companion::STRIKE_ORANGE);
    let deep = color_from_rgba_bytes(companion::STRIKE_ORANGE_DEEP);
    let halo = color_from_rgba_bytes(companion::DARK_HALO);

    // Subtle dark drop halo for contrast on both dusk and bright skies.
    painter.circle_filled(body_center + Vec2::new(0.0, 2.0 * scale), r * 1.18, halo);

    // Teardrop tangent beak connecting tip to glossy orb.
    let perp = Vec2::new(-0.707, 0.707) * (r * 0.78);
    painter.add(Shape::convex_polygon(
        vec![tip, body_center + perp, body_center - perp],
        mid,
        Stroke::NONE,
    ));

    // Layered glossy orb.
    painter.circle_filled(body_center, r, deep);
    painter.circle_filled(body_center - Vec2::splat(r * 0.08), r * 0.90, mid);
    painter.circle_filled(body_center - Vec2::new(r * 0.28, r * 0.30), r * 0.42, hi);
    painter.circle_filled(
        body_center - Vec2::new(r * 0.34, r * 0.36),
        r * 0.18,
        Color32::from_rgba_unmultiplied(255, 255, 255, 195),
    );

    // Mood-specific telemetry halo ring.
    match mood {
        PracticeBuddyMood::Idle => {}
        PracticeBuddyMood::Thinking => {
            let pulse = 0.5 + 0.5 * ((time_s * 5.0).sin() as f32);
            let sky = color_from_rgba_bytes(companion::SKY_ACCENT);
            painter.circle_stroke(
                body_center,
                r * (1.25 + 0.20 * pulse),
                Stroke::new(1.8, sky),
            );
        }
        PracticeBuddyMood::Working => {
            let gold = color_from_rgba_bytes(companion::SHIMMER_GOLD);
            painter.circle_stroke(body_center, r * 1.24, Stroke::new(1.8, gold));
        }
        PracticeBuddyMood::Done => {
            let ok = color_from_rgba_bytes(companion::LANDED_EMERALD);
            painter.circle_stroke(body_center, r * 1.28, Stroke::new(2.2, ok));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_deterministic_and_bounded_in_unit_interval() {
        for i in -50..250 {
            let h = hash(f64::from(i));
            assert!(
                (0.0..1.0).contains(&h),
                "hash({i}) = {h} escaped [0.0, 1.0)"
            );
            assert_eq!(h, hash(f64::from(i)));
        }
        // Matches JS: s = Math.sin(1 * 127.1) * 43758.5453; s - Math.floor(s).
        let expected = (127.1_f64.sin() * 43_758.545_3).fract();
        let expected_pos = if expected < 0.0 {
            expected + 1.0
        } else {
            expected
        };
        assert!((hash(1.0) - expected_pos).abs() < 1e-12);
    }

    #[test]
    fn noise_and_ridge_are_continuous_and_bounded() {
        for step in 0..100 {
            let x = f64::from(step) * 0.13;
            let n = noise(x);
            assert!((0.0..=1.0).contains(&n), "noise({x}) = {n}");

            let r = ridge(x, 41.0);
            // Geometric sum of 6 octaves: 0.56 * (1 - 0.46^6) / (1 - 0.46) ≈ 1.027.
            assert!((0.0..=1.10).contains(&r), "ridge({x}) = {r}");
        }
        assert!((noise(3.0) - hash(3.0)).abs() < 1e-12);
    }

    #[test]
    fn smoothstep_and_ease_out_cubic_curves_match_reference() {
        assert_eq!(smoothstep(0.1, 0.5, -1.0), 0.0);
        assert_eq!(smoothstep(0.1, 0.5, 0.1), 0.0);
        assert!((smoothstep(0.1, 0.5, 0.3) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep(0.1, 0.5, 0.5), 1.0);
        assert_eq!(smoothstep(0.1, 0.5, 2.0), 1.0);

        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert!((ease_out_cubic(0.5) - 0.875).abs() < 1e-6);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_out_cubic(1.5), 1.0);
    }

    #[test]
    fn palette_sampling_interpolates_and_clamps_cleanly() {
        for palette in [SkyPalette::OBSIDIAN_DUSK, SkyPalette::DAYLIGHT_STUDIO] {
            assert_eq!(palette.sample(-0.5), palette.stops[0]);
            assert_eq!(palette.sample(0.0), palette.stops[0]);
            assert_eq!(palette.sample(0.5), palette.stops[1]);
            assert_eq!(palette.sample(1.0), palette.stops[2]);
            assert_eq!(palette.sample(2.0), palette.stops[2]);

            let quarter = palette.sample(0.25);
            let expected_top = rgb_lerp(palette.stops[0].top, palette.stops[1].top, 0.5);
            for ch in 0..3 {
                assert!((quarter.top[ch] - expected_top[ch]).abs() < 1e-4);
            }
        }
        assert_eq!(SkyPalette::for_dark(true), SkyPalette::OBSIDIAN_DUSK);
        assert_eq!(SkyPalette::for_dark(false), SkyPalette::DAYLIGHT_STUDIO);
    }

    #[test]
    fn backdrop_climb_respects_cubic_ease_and_reduced_motion() {
        let mut sky = SkyBackdrop::obsidian_dusk();
        assert_eq!(sky.height(), 0.0);
        assert!(!sky.is_climbing());

        sky.climb_to_altitude(SkyAltitude::Ready, 10.0);
        assert!(sky.is_climbing());
        assert_eq!(sky.target_height(), 1.0);

        // Halfway through 1.4 s climb => cubic ease-out(0.5) = 0.875.
        let mid = sky.advance(10.0 + CLIMB_DURATION_S * 0.5);
        assert!((mid - 0.875).abs() < 1e-5, "expected 0.875, got {mid}");
        assert!(sky.is_climbing());

        let end = sky.advance(10.0 + CLIMB_DURATION_S + 0.1);
        assert_eq!(end, 1.0);
        assert!(!sky.is_climbing());

        // Reduced motion snaps immediately and locks animation time to 52.0 s.
        sky.config_mut().reduced_motion = true;
        sky.climb_to(0.24, 20.0);
        assert_eq!(sky.height(), 0.24);
        assert!(!sky.is_climbing());
        assert_eq!(sky.render_time(999.0), REDUCED_MOTION_TIME_S);
    }

    #[test]
    fn ridge_layers_match_canonical_dimensions() {
        let layers = build_ridge_layers();
        assert_eq!(layers.len(), 5);
        for (i, layer) in layers.iter().enumerate() {
            assert_eq!(layer.heights.len(), RIDGE_SAMPLES);
            assert!(layer.heights.iter().all(|h| h.is_finite() && *h >= 0.0));
            if i > 0 {
                assert!(layer.base_y > layers[i - 1].base_y);
            }
        }
    }

    #[test]
    fn procedural_cloud_puff_is_valid_premultiplied_alpha() {
        for (seed, flat) in [(5.0, false), (90.0, true)] {
            let img = generate_puff_image(
                seed,
                flat,
                SkyPalette::OBSIDIAN_DUSK.cloud_shadow,
                SkyPalette::OBSIDIAN_DUSK.cloud_highlight,
            );
            assert_eq!(img.size, [PUFF_TEX_WIDTH, PUFF_TEX_HEIGHT]);
            assert_eq!(img.pixels.len(), PUFF_TEX_WIDTH * PUFF_TEX_HEIGHT);

            let mut max_alpha = 0u8;
            for px in &img.pixels {
                assert!(
                    px.r() <= px.a() && px.g() <= px.a() && px.b() <= px.a(),
                    "pixel {px:?} violates premultiplied alpha invariant"
                );
                max_alpha = max_alpha.max(px.a());
            }
            assert!(
                max_alpha > 120,
                "cloud puff (seed={seed}, flat={flat}) should have visible core, max_alpha={max_alpha}"
            );
            // Extreme top-left corner should remain transparent.
            assert_eq!(img.pixels[0].a(), 0);
        }
    }

    #[test]
    fn guide_phase_script_and_practice_geometry_match_reference() {
        assert_eq!(GuidePhase::SCRIPT.len(), 5);
        assert!(!GuidePhase::Idle.is_running());
        assert!(GuidePhase::Asked.is_running());
        assert!(GuidePhase::Typing.is_running());
        assert!(!GuidePhase::Done.is_running());

        assert_eq!(GuidePhase::Idle.query(), "");
        assert_eq!(GuidePhase::ClickField.query(), "");
        assert_eq!(GuidePhase::Typing.query(), "Jev");
        assert_eq!(
            GuidePhase::Done.result_text(),
            "Results for Jev: Jev Lindqvist"
        );
        assert_eq!(GuidePhase::Done.buddy_mood(), PracticeBuddyMood::Done);
        assert_eq!(GuidePhase::Idle.target_canonical(), PRACTICE_REST_POS);
        assert_eq!(GuidePhase::Typing.target_canonical(), PRACTICE_FIELD_POS);
        assert_eq!(GuidePhase::Done.target_canonical(), PRACTICE_SEARCH_POS);
    }

    #[test]
    fn headless_egui_renders_backdrop_across_altitudes_and_hero_art() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let mut sky = SkyBackdrop::obsidian_dusk();
        sky.config_mut().show_altimeter = true;
        sky.config_mut().border_corner_radius = 12.0;

        let art_cases = [
            (0.0, OnboardingHeroArt::None),
            (
                0.24,
                OnboardingHeroArt::Share(ShareArtSpec {
                    recipients: vec!["OpenAI".to_owned(), "Anthropic".to_owned()],
                    private_app: Some("Notes".to_owned()),
                    local_device_label: "This PC only".to_owned(),
                }),
            ),
            (0.24, OnboardingHeroArt::Share(ShareArtSpec::default())),
            (
                0.36,
                OnboardingHeroArt::Permissions(PermissionsArtSpec {
                    granted: [true, true, false],
                }),
            ),
            (
                0.56,
                OnboardingHeroArt::Practice(PracticeStageSpec {
                    phase: GuidePhase::Asked,
                    drop_pos_override: None,
                }),
            ),
            (
                0.56,
                OnboardingHeroArt::Practice(PracticeStageSpec {
                    phase: GuidePhase::Typing,
                    drop_pos_override: None,
                }),
            ),
            (
                1.0,
                OnboardingHeroArt::Practice(PracticeStageSpec {
                    phase: GuidePhase::Done,
                    drop_pos_override: None,
                }),
            ),
        ];

        for (altitude, art) in art_cases {
            sky.set_height_immediate(altitude);
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let resp = sky.show_hero_band(ui, Vec2::new(720.0, 220.0), &art);
                    assert_eq!(resp.rect.size(), Vec2::new(720.0, 220.0));
                });
            });
            output.textures_delta.clear();
            assert!(
                !output.shapes.is_empty(),
                "expected painted shapes at altitude={altitude}"
            );
            for clipped in &output.shapes {
                if let Shape::Mesh(mesh) = &clipped.shape {
                    assert!(
                        mesh.is_valid(),
                        "invalid mesh emitted at altitude={altitude}"
                    );
                }
            }
        }

        // Also exercise Daylight-Studio static painter path without texture cache.
        let light_sky = SkyBackdrop::daylight_studio();
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(720.0, 596.0), Sense::hover());
            light_sky.paint_static_at(ui.painter(), rect, 12.5);
        });
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
    }
}
