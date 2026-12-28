//! Pure-Rust clean-room port of OpenSky's live microphone amplitude & mountain-ridge
//! waveform engine (`app/wave.js`), extended with floating Command Pill bar geometry
//! and Drop listening rings / radial orb spokes.
//!
//! Key guarantees matching OpenSky `DESIGN.md` and `app/wave.js`:
//! - **Real microphone level only**: PCM16 little-endian byte slices (including unaligned or
//!   odd-length views), `&[i16]` frames, and normalized `&[f32]` WASAPI buffers map real acoustic
//!   power in `[-52 dBFS, -16 dBFS]` linearly onto `[0.0, 1.0]`. Never plays a canned loop.
//! - **Living quiet baseline**: At `level = 0.0`, the 6-octave mountain ridge maintains a subtle
//!   low crest so an active, quiet microphone is never mistaken for broken or frozen.
//! - **Smooth 60 Hz exponential envelope**: `level += (target - level) * 0.22` per animation frame
//!   (plus variable-timestep `step_dt` calibrated to 60 Hz for 120–240 Hz displays).
//! - **Reduced Motion compliance**: When `reduced_motion` is enabled, horizontal ridge travel and
//!   outward Drop ring propagation freeze at `time = 0` while heights and ring glow still respond
//!   live in place to the speaker's voice.

use std::f64::consts::{PI, TAU};

/// Canonical per-frame exponential smoothing factor (`0.22` at 60 Hz) from OpenSky `Wave.start()`.
pub const LEVEL_SMOOTHING: f32 = 0.22;

/// Reference frame rate (`60 Hz`) for variable-timestep exponential smoothing in [`WaveGenerator::step_dt`].
pub const REFERENCE_FPS: f32 = 60.0;

/// Lower speech loudness bound (`-52 dBFS`) mapped to `0.0` ridge amplitude.
pub const SPEECH_DB_FLOOR: f64 = -52.0;

/// Speech dynamic range span (`36 dB`, covering `-52 dBFS` through `-16 dBFS`).
pub const SPEECH_DB_SPAN: f64 = 36.0;

/// Full-scale squared PCM16 sample power (`2^30 = 32768^2`).
pub const PCM16_FULL_SCALE_POWER: f64 = (1_u64 << 30) as f64;

/// Power floor epsilon (`1e-9`, yielding `-90 dB` on digital silence) preventing `log10(0)`.
pub const AUDIO_POWER_EPSILON: f64 = 1e-9;

/// Number of octaves in OpenSky's ridged multifractal voice contour (`6`).
pub const RIDGE_OCTAVES: usize = 6;

/// Initial first-octave ridge amplitude (`0.56`).
pub const RIDGE_INITIAL_SIZE: f64 = 0.56;

/// Per-octave amplitude decay multiplier (`0.46`).
pub const RIDGE_GAIN: f64 = 0.46;

/// Per-octave spatial frequency lacunarity (`2.07`).
pub const RIDGE_LACUNARITY: f64 = 2.07;

/// Per-octave phase offset stride (`17.0`).
pub const RIDGE_OCTAVE_STRIDE: f64 = 17.0;

/// Default listening waveform canvas width in the floating pill (`104 px`, `bar.css`).
pub const PILL_WAVE_WIDTH: f32 = 104.0;

/// Compact waveform canvas width once live transcript words appear (`56 px`, `.heard #wave`).
pub const PILL_WAVE_COMPACT_WIDTH: f32 = 56.0;

/// Canonical waveform canvas height in the floating pill (`26 px`, `bar.css`).
pub const PILL_WAVE_HEIGHT: f32 = 26.0;

/// Bottom baseline inset (`1.5 px`) from canvas bottom (`base = height - 1.5`).
pub const WAVE_BASELINE_INSET: f32 = 1.5;

/// Horizontal sample step (`2.0 px`) used when tracing OpenSky ridge polygons.
pub const WAVE_SAMPLE_STEP_PX: f32 = 2.0;

/// Maximum HiDPI backing-store pixel ratio (`Math.min(2, devicePixelRatio) || 1`).
pub const MAX_DEVICE_PIXEL_RATIO: f32 = 2.0;

/// Default number of discrete vertical bars in the floating Command Pill waveform strip.
pub const DEFAULT_PILL_BAR_COUNT: usize = 20;

/// Hard upper bound on generated pill waveform bars to prevent runaway allocations.
pub const MAX_PILL_BAR_COUNT: usize = 512;

/// Minimum normalized bar capsule height (`8%`) so outer/quiet bars remain crisp rounded pills.
pub const MIN_PILL_BAR_NORM: f32 = 0.08;

/// Canonical `2.2 s` (`2,200 ms`) outward ring spread period for the Drop / Mic button (`COMPONENTS.md`).
pub const DROP_RING_PERIOD_MS: f64 = 2_200.0;

/// Default number of concentric listening rings radiating around the Drop trigger.
pub const DEFAULT_DROP_RING_COUNT: usize = 3;

/// Hard upper bound on concentric Drop listening rings.
pub const MAX_DROP_RING_COUNT: usize = 16;

/// Default number of radial VU ridge spokes around the Drop listening orb.
pub const DEFAULT_DROP_SPOKE_COUNT: usize = 24;

/// Hard upper bound on radial Drop spokes.
pub const MAX_DROP_SPOKE_COUNT: usize = 256;

/// Maximum vertex count per contour layer even if an oversized viewport width is passed.
const MAX_CONTOUR_SAMPLES: usize = 4_096;

/// Usable vertical crest travel (`26.0 - 1.5 = 24.5 px`) in OpenSky's canonical 26 px pill.
const CANONICAL_USABLE_RISE_PX: f64 = (PILL_WAVE_HEIGHT - WAVE_BASELINE_INSET) as f64;

#[inline]
fn sanitize_unit_f32(value: f32) -> f32 {
    if !value.is_finite() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

#[inline]
fn sanitize_time_ms(time_ms: f64) -> f64 {
    if time_ms.is_finite() { time_ms } else { 0.0 }
}

/// Deterministic scalar hash in `[0.0, 1.0]` matching OpenSky `hash(n)` (`sin(n * 127.1) * 43758.5453`).
///
/// Uses `s - s.floor()` rather than `s.fract()` so negative sine lobes wrap into `[0.0, 1.0]`
/// identically to JavaScript's `s - Math.floor(s)`.
#[inline]
pub fn hash(n: f64) -> f64 {
    if !n.is_finite() {
        return 0.0;
    }
    let s = (n * 127.1).sin() * 43_758.545_3;
    (s - s.floor()).clamp(0.0, 1.0)
}

/// Smooth 1D cubic-Hermite value noise in `[0.0, 1.0]` matching OpenSky `noise(x)`.
#[inline]
pub fn noise(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    hash(i) * (1.0 - u) + hash(i + 1.0) * u
}

/// 6-octave folded mountain-ridge multifractal matching OpenSky `ridge(x, seed)`.
///
/// Returns a non-negative ridge elevation (typically in `[0.0, ~1.03]`).
pub fn ridge(x: f64, seed: f64) -> f64 {
    if !x.is_finite() || !seed.is_finite() {
        return 0.0;
    }
    let mut value = 0.0;
    let mut size = RIDGE_INITIAL_SIZE;
    let mut rate = 1.0;
    for octave in 0..RIDGE_OCTAVES {
        let sample = noise(x * rate + seed + (octave as f64) * RIDGE_OCTAVE_STRIDE);
        value += size * (1.0 - (2.0 * sample - 1.0).abs());
        size *= RIDGE_GAIN;
        rate *= RIDGE_LACUNARITY;
    }
    value
}

/// Acoustic power and normalized `[0.0, 1.0]` ridge level measured from a microphone block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioMeasurement {
    /// Number of complete mono samples included in the measurement.
    pub sample_count: usize,
    /// Mean squared PCM16-scale sample power (`0.0..=2^30`).
    pub mean_power: f64,
    /// Logarithmic power in dBFS (`10 * log10(mean_power / 2^30 + 1e-9)`).
    pub db: f64,
    /// Normalized speech level in `[0.0, 1.0]` mapped from `[-52 dB, -16 dB]`.
    pub level: f32,
}

impl AudioMeasurement {
    /// Digital silence measurement (`0` power, `-90 dB`, `0.0` level).
    pub const SILENT: Self = Self {
        sample_count: 0,
        mean_power: 0.0,
        db: -90.0,
        level: 0.0,
    };

    #[inline]
    fn from_mean_power(sample_count: usize, mean_power: f64) -> Self {
        let clean_mean = if sample_count > 0 && mean_power.is_finite() && mean_power > 0.0 {
            mean_power
        } else {
            0.0
        };
        let db = 10.0 * (clean_mean / PCM16_FULL_SCALE_POWER + AUDIO_POWER_EPSILON).log10();
        let level = ((db - SPEECH_DB_FLOOR) / SPEECH_DB_SPAN).clamp(0.0, 1.0) as f32;
        Self {
            sample_count,
            mean_power: clean_mean,
            db,
            level,
        }
    }
}

impl Default for AudioMeasurement {
    fn default() -> Self {
        Self::SILENT
    }
}

/// Measures mean squared power, dBFS, and `[0.0, 1.0]` ridge level from raw little-endian PCM16 bytes.
///
/// Matches OpenSky `measureAudio(bytes)`:
/// - Reads ONLY complete 2-byte little-endian `i16` samples inside `bytes`.
/// - Safely handles arbitrary subslice offsets and ignores any trailing odd byte.
/// - Never overflows on `i16::MIN` (`-32768`).
pub fn measure_audio(bytes: &[u8]) -> AudioMeasurement {
    let (pairs, _remainder) = bytes.as_chunks::<2>();
    if pairs.is_empty() {
        return AudioMeasurement::SILENT;
    }
    let mut power_acc = 0.0_f64;
    for &pair in pairs {
        let sample = f64::from(i16::from_le_bytes(pair));
        power_acc += sample * sample;
    }
    let mean_power = power_acc / (pairs.len() as f64);
    AudioMeasurement::from_mean_power(pairs.len(), mean_power)
}

/// Convenience meter returning the normalized `[0.0, 1.0]` speech loudness of little-endian PCM16 bytes.
///
/// Direct equivalent of `loudness(bytes)` in OpenSky `app/wave.js`.
#[inline]
pub fn loudness(bytes: &[u8]) -> f32 {
    measure_audio(bytes).level
}

/// Measures mean squared power, dBFS, and `[0.0, 1.0]` ridge level directly from mono `i16` samples.
///
/// Produces bit-identical results to [`measure_audio`] on little-endian PCM16 byte slices without
/// intermediate byte conversion.
pub fn measure_pcm16(samples: &[i16]) -> AudioMeasurement {
    if samples.is_empty() {
        return AudioMeasurement::SILENT;
    }
    let mut power_acc = 0.0_f64;
    for &s in samples {
        let sample = f64::from(s);
        power_acc += sample * sample;
    }
    let mean_power = power_acc / (samples.len() as f64);
    AudioMeasurement::from_mean_power(samples.len(), mean_power)
}

/// Convenience meter returning the normalized `[0.0, 1.0]` speech loudness of mono `i16` samples.
#[inline]
pub fn loudness_pcm16(samples: &[i16]) -> f32 {
    measure_pcm16(samples).level
}

/// Measures mean squared power, dBFS, and `[0.0, 1.0]` ridge level from normalized `[-1.0, 1.0]`
/// float32 WASAPI audio frames.
///
/// Non-finite (`NaN`/`Inf`) samples are safely skipped so a corrupt driver frame cannot poison UI rendering.
pub fn measure_f32(samples: &[f32]) -> AudioMeasurement {
    if samples.is_empty() {
        return AudioMeasurement::SILENT;
    }
    let mut power_acc = 0.0_f64;
    let mut valid_count = 0_usize;
    for &s in samples {
        if s.is_finite() {
            let scaled = f64::from(s.clamp(-1.0, 1.0)) * 32_768.0;
            power_acc += scaled * scaled;
            valid_count += 1;
        }
    }
    if valid_count == 0 {
        return AudioMeasurement::SILENT;
    }
    let mean_power = power_acc / (valid_count as f64);
    AudioMeasurement::from_mean_power(valid_count, mean_power)
}

/// Convenience meter returning the normalized `[0.0, 1.0]` speech loudness of float32 samples.
#[inline]
pub fn loudness_f32(samples: &[f32]) -> f32 {
    measure_f32(samples).level
}

/// Semantic visual layer in OpenSky's dual-ridge voice shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveLayerRole {
    /// Background translucent ice-blue ridge (`--color-ice`, `alpha = 0.35`, `pace = 1.7`, `stretch = 1.12`).
    Ice,
    /// Foreground high-contrast primary text ridge (`--color-text`, `alpha = 0.95`, `pace = 1.0`, `stretch = 0.85`).
    Text,
}

impl WaveLayerRole {
    /// Returns the original OpenSky CSS design token name for this layer.
    pub const fn css_token(self) -> &'static str {
        match self {
            Self::Ice => "--color-ice",
            Self::Text => "--color-text",
        }
    }

    /// Returns the canonical rendering parameters for this layer.
    pub const fn spec(self) -> WaveLayerSpec {
        match self {
            Self::Ice => WAVE_LAYERS[0],
            Self::Text => WAVE_LAYERS[1],
        }
    }
}

/// Parameters controlling one mountain-ridge layer in OpenSky `drawWave`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveLayerSpec {
    pub role: WaveLayerRole,
    pub alpha: f32,
    pub pace: f64,
    pub stretch: f64,
}

/// Canonical back-to-front layer order from OpenSky `drawWave`:
/// 1. `--color-ice` (`alpha = 0.35`, `pace = 1.7`, `stretch = 1.12`)
/// 2. `--color-text` (`alpha = 0.95`, `pace = 1.0`, `stretch = 0.85`)
pub const WAVE_LAYERS: [WaveLayerSpec; 2] = [
    WaveLayerSpec {
        role: WaveLayerRole::Ice,
        alpha: 0.35,
        pace: 1.7,
        stretch: 1.12,
    },
    WaveLayerSpec {
        role: WaveLayerRole::Text,
        alpha: 0.95,
        pace: 1.0,
        stretch: 0.85,
    },
];

/// 2D logical pixel coordinate inside a waveform canvas or floating pill rect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WavePoint {
    pub x: f32,
    pub y: f32,
}

impl WavePoint {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// Sampled ridge polyline and closed fill polygon for one [`WaveLayerRole`].
#[derive(Debug, Clone, PartialEq)]
pub struct WaveLayerContour {
    pub role: WaveLayerRole,
    pub alpha: f32,
    pub baseline_y: f32,
    /// Upper crest vertices from `x = 0` to `x <= width` (stepped by `2 px`).
    pub ridge_points: Vec<WavePoint>,
    /// Closed fill polygon starting at `(0, baseline_y)`, tracing `ridge_points`, and ending at `(width, baseline_y)`.
    pub closed_polygon: Vec<WavePoint>,
}

/// Clamps HiDPI device pixel ratio to `(0.0, 2.0]` with fallback `1.0`, matching
/// `const ratio = Math.min(2, devicePixelRatio) || 1` in OpenSky `drawWave`.
#[inline]
pub fn effective_pixel_ratio(device_pixel_ratio: f32) -> f32 {
    if device_pixel_ratio.is_finite() && device_pixel_ratio > 0.0 {
        device_pixel_ratio.min(MAX_DEVICE_PIXEL_RATIO)
    } else {
        1.0
    }
}

/// Computes physical backing-store dimensions `(canvas_width_px, canvas_height_px, effective_ratio)`
/// matching OpenSky's HiDPI canvas resize check.
pub fn backing_canvas_size(width: f32, height: f32, device_pixel_ratio: f32) -> (u32, u32, f32) {
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return (0, 0, effective_pixel_ratio(device_pixel_ratio));
    }
    let ratio = effective_pixel_ratio(device_pixel_ratio);
    let px_w = (width * ratio).round().clamp(0.0, u32::MAX as f32) as u32;
    let px_h = (height * ratio).round().clamp(0.0, u32::MAX as f32) as u32;
    (px_w, px_h, ratio)
}

/// Evaluates the upward ridge elevation (in logical pixels above `baseline_y`) at normalized
/// horizontal position `u` in `[0.0, 1.0]` using OpenSky `drawWave`'s exact formula:
/// `sin(pi * u) * (2 + ridge(u * 4.5 + time / (900 * pace), 5 + pace * 9) * (4 + level * 19) * (height / 26)) * stretch`.
pub fn sample_layer_rise(
    u: f64,
    height: f32,
    level: f32,
    time_ms: f64,
    spec: WaveLayerSpec,
) -> f32 {
    if !u.is_finite() || !height.is_finite() || height <= 0.0 || spec.pace <= 0.0 {
        return 0.0;
    }
    let clamped_u = u.clamp(0.0, 1.0);
    let clean_level = f64::from(sanitize_unit_f32(level));
    let clean_time = sanitize_time_ms(time_ms);
    let edge = (PI * clamped_u).sin().max(0.0);
    let peak = ridge(
        clamped_u * 4.5 + clean_time / (900.0 * spec.pace),
        5.0 + spec.pace * 9.0,
    );
    let height_scale = f64::from(height) / f64::from(PILL_WAVE_HEIGHT);
    let rise = edge * (2.0 + peak * (4.0 + clean_level * 19.0) * height_scale) * spec.stretch;
    rise.max(0.0) as f32
}

/// Generates both `Ice` and `Text` ridge contours for a waveform viewport of `(width, height)`,
/// porting OpenSky `drawWave(canvas, level, time)` into pure Rust geometry.
///
/// Returns an empty vector if `width <= 0.0`, `height <= 0.0`, or dimensions are non-finite.
pub fn compute_wave_contours(
    width: f32,
    height: f32,
    level: f32,
    time_ms: f64,
) -> Vec<WaveLayerContour> {
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Vec::new();
    }
    let clean_level = sanitize_unit_f32(level);
    let clean_time = sanitize_time_ms(time_ms);
    let base = (height - WAVE_BASELINE_INSET).max(0.0);
    let min_step = width / (MAX_CONTOUR_SAMPLES as f32);
    let step = WAVE_SAMPLE_STEP_PX.max(min_step);
    let estimated_samples = ((width / step).floor() as usize).saturating_add(1);

    let mut contours = Vec::with_capacity(WAVE_LAYERS.len());
    for spec in WAVE_LAYERS {
        let mut ridge_points = Vec::with_capacity(estimated_samples);
        let mut closed_polygon = Vec::with_capacity(estimated_samples + 2);
        closed_polygon.push(WavePoint::new(0.0, base));

        let mut i = 0_usize;
        loop {
            let x = (i as f32) * step;
            if x > width || i > MAX_CONTOUR_SAMPLES {
                break;
            }
            let u = f64::from(x) / f64::from(width);
            let rise = sample_layer_rise(u, height, clean_level, clean_time, spec);
            let pt = WavePoint::new(x, base - rise);
            ridge_points.push(pt);
            closed_polygon.push(pt);
            i += 1;
        }

        closed_polygon.push(WavePoint::new(width, base));
        contours.push(WaveLayerContour {
            role: spec.role,
            alpha: spec.alpha,
            baseline_y: base,
            ridge_points,
            closed_polygon,
        });
    }
    contours
}

/// One vertical rounded waveform bar inside SkyStrike's floating Command Pill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PillWaveBar {
    /// Zero-based bar index from left to right (`0..bar_count`).
    pub index: usize,
    /// Normalized horizontal bar center `(index + 0.5) / bar_count` in `(0.0, 1.0)`.
    pub center_u: f32,
    /// Primary (`--color-text`) normalized bar height in `[MIN_PILL_BAR_NORM, 1.0]`.
    pub height_norm: f32,
    /// Background (`--color-ice`) normalized glow bar height in `[MIN_PILL_BAR_NORM, 1.0]`.
    pub ice_height_norm: f32,
    /// Primary bar pixel height scaled to `pill_height`.
    pub height_px: f32,
    /// Background ice glow bar pixel height scaled to `pill_height`.
    pub ice_height_px: f32,
    /// Primary bar opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Secondary ice glow opacity (`0.35`).
    pub ice_alpha: f32,
}

/// Generates `bar_count` smooth center-tapered vertical waveform bars for the floating Command Pill,
/// sampled directly from OpenSky's dual-layer 6-octave mountain ridge at the given smoothed `level`.
pub fn compute_pill_bars(
    bar_count: usize,
    pill_height: f32,
    level: f32,
    time_ms: f64,
) -> Vec<PillWaveBar> {
    if bar_count == 0 || !pill_height.is_finite() || pill_height <= 0.0 {
        return Vec::new();
    }
    let count = bar_count.min(MAX_PILL_BAR_COUNT);
    let clean_level = sanitize_unit_f32(level);
    let clean_time = sanitize_time_ms(time_ms);
    let ice_spec = WaveLayerRole::Ice.spec();
    let text_spec = WaveLayerRole::Text.spec();
    let min_px = 1.0_f32.min(pill_height);

    let mut bars = Vec::with_capacity(count);
    for index in 0..count {
        let u = ((index as f64) + 0.5) / (count as f64);
        let rise_text_canonical = f64::from(sample_layer_rise(
            u,
            PILL_WAVE_HEIGHT,
            clean_level,
            clean_time,
            text_spec,
        ));
        let rise_ice_canonical = f64::from(sample_layer_rise(
            u,
            PILL_WAVE_HEIGHT,
            clean_level,
            clean_time,
            ice_spec,
        ));

        let height_norm =
            ((rise_text_canonical / CANONICAL_USABLE_RISE_PX) as f32).clamp(MIN_PILL_BAR_NORM, 1.0);
        let ice_height_norm =
            ((rise_ice_canonical / CANONICAL_USABLE_RISE_PX) as f32).clamp(MIN_PILL_BAR_NORM, 1.0);

        let height_px = (height_norm * pill_height).clamp(min_px, pill_height);
        let ice_height_px = (ice_height_norm * pill_height).clamp(min_px, pill_height);
        let alpha = (0.65 + 0.30 * (height_norm.max(clean_level))).clamp(0.0, text_spec.alpha);

        bars.push(PillWaveBar {
            index,
            center_u: u as f32,
            height_norm,
            ice_height_norm,
            height_px,
            ice_height_px,
            alpha,
            ice_alpha: ice_spec.alpha,
        });
    }
    bars
}

/// Tuning parameters for concentric listening rings around SkyStrike's Drop / Mic trigger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropRingConfig {
    /// Number of concentric staggered rings (`1..=MAX_DROP_RING_COUNT`).
    pub ring_count: usize,
    /// Full outward spread cycle period in milliseconds (`2,200 ms` per OpenSky `COMPONENTS.md`).
    pub period_ms: f64,
    /// Baseline fractional radius expansion when listening in silence (`0.36` -> `1.36x` radius).
    pub idle_expansion: f32,
    /// Additional fractional radius expansion added at `level = 1.0`.
    pub voice_expansion: f32,
    /// Inner-perimeter ring alpha while listening quietly.
    pub base_alpha: f32,
    /// Additional ring alpha boost at `level = 1.0`.
    pub voice_alpha_boost: f32,
    /// Base ring stroke thickness in logical pixels.
    pub base_stroke_width: f32,
    /// Additional stroke thickness at `level = 1.0`.
    pub voice_stroke_boost: f32,
}

impl Default for DropRingConfig {
    fn default() -> Self {
        Self {
            ring_count: DEFAULT_DROP_RING_COUNT,
            period_ms: DROP_RING_PERIOD_MS,
            idle_expansion: 0.36,
            voice_expansion: 0.48,
            base_alpha: 0.48,
            voice_alpha_boost: 0.42,
            base_stroke_width: 1.5,
            voice_stroke_boost: 1.25,
        }
    }
}

/// Geometry and opacity for one concentric listening ring radiating around the Drop button.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropListeningRing {
    /// Zero-based ring index (`0..ring_count`).
    pub index: usize,
    /// Normalized outward spread progress in `[0.0, 1.0]`.
    pub phase: f32,
    /// Current ring radius in logical pixels (`base_radius * radius_scale`).
    pub radius: f32,
    /// Multiplicative radius scale relative to `base_radius` (`>= 1.0`).
    pub radius_scale: f32,
    /// Ring stroke width in logical pixels.
    pub stroke_width: f32,
    /// Ring opacity in `[0.0, 1.0]` fading smoothly to `0.0` at the outer edge.
    pub alpha: f32,
}

/// Computes concentric Drop listening rings modulated by smoothed microphone `level` and OpenSky's
/// `2.2 s` ease-out spread cadence.
///
/// When `reduced_motion` is `true`, rings remain stationary in time (`COMPONENTS.md`: *"Reduce Motion:
/// a still ring"*) while expanding and brightening gently in place with real voice amplitude.
pub fn compute_drop_rings(
    base_radius: f32,
    level: f32,
    time_ms: f64,
    reduced_motion: bool,
    config: &DropRingConfig,
) -> Vec<DropListeningRing> {
    if !base_radius.is_finite() || base_radius <= 0.0 || config.ring_count == 0 {
        return Vec::new();
    }
    let count = config.ring_count.min(MAX_DROP_RING_COUNT);
    let clean_level = sanitize_unit_f32(level);
    let clean_time = sanitize_time_ms(time_ms);
    let period = if config.period_ms.is_finite() && config.period_ms > 1.0 {
        config.period_ms
    } else {
        DROP_RING_PERIOD_MS
    };
    let idle_exp = if config.idle_expansion.is_finite() {
        config.idle_expansion.max(0.0)
    } else {
        0.36
    };
    let voice_exp = if config.voice_expansion.is_finite() {
        config.voice_expansion.max(0.0)
    } else {
        0.48
    };
    let base_alpha = sanitize_unit_f32(config.base_alpha);
    let alpha_boost = sanitize_unit_f32(config.voice_alpha_boost);
    let base_stroke = if config.base_stroke_width.is_finite() && config.base_stroke_width > 0.0 {
        config.base_stroke_width
    } else {
        1.5
    };
    let stroke_boost = if config.voice_stroke_boost.is_finite() && config.voice_stroke_boost >= 0.0
    {
        config.voice_stroke_boost
    } else {
        0.0
    };

    let mut rings = Vec::with_capacity(count);
    for index in 0..count {
        if reduced_motion {
            let stationary_phase = ((index + 1) as f32) / ((count + 1) as f32);
            let max_expansion = idle_exp * 0.65 + clean_level * voice_exp;
            let radius_scale = 1.0 + stationary_phase * max_expansion;
            let radius = base_radius * radius_scale;
            let alpha = ((base_alpha + clean_level * alpha_boost)
                * (1.0 - stationary_phase * 0.70))
                .clamp(0.0, 1.0);
            let stroke_width = (base_stroke
                + clean_level * stroke_boost * (1.0 - stationary_phase * 0.30))
                .max(0.5);
            rings.push(DropListeningRing {
                index,
                phase: stationary_phase,
                radius,
                radius_scale,
                stroke_width,
                alpha,
            });
        } else {
            let offset = (index as f64) / (count as f64);
            let phase_f64 = ((clean_time / period) + offset).rem_euclid(1.0);
            let phase = phase_f64 as f32;
            // Ease-out radial curve ("Everything uses ease-out: it starts fast and settles").
            let inv = 1.0 - phase;
            let eased = 1.0 - inv * inv;
            let ridge_pulse =
                ridge(clean_time / 1_400.0 + (index as f64) * 1.37, 19.0).clamp(0.0, 1.1) as f32;
            let max_expansion =
                idle_exp + clean_level * voice_expansion_with_ridge(voice_exp, ridge_pulse);
            let radius_scale = 1.0 + eased * max_expansion;
            let radius = base_radius * radius_scale;
            let fade = inv.powf(1.25);
            let alpha = ((base_alpha + clean_level * alpha_boost) * fade).clamp(0.0, 1.0);
            let stroke_width =
                ((base_stroke + clean_level * stroke_boost) * (1.0 - 0.35 * phase)).max(0.5);
            rings.push(DropListeningRing {
                index,
                phase,
                radius,
                radius_scale,
                stroke_width,
                alpha,
            });
        }
    }
    rings
}

#[inline]
fn voice_expansion_with_ridge(voice_expansion: f32, ridge_pulse: f32) -> f32 {
    voice_expansion + 0.08 * ridge_pulse
}

/// One radial VU ridge spoke distributed seamlessly around the circumference of the Drop orb.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropRadialSpoke {
    pub index: usize,
    pub angle_rad: f32,
    pub dir_x: f32,
    pub dir_y: f32,
    pub inner_radius: f32,
    pub outer_radius: f32,
    pub amplitude_norm: f32,
    pub alpha: f32,
}

/// Generates `spoke_count` seamless periodic radial spokes around a circular Drop listening orb.
///
/// Maps `(cos(theta), sin(theta))` onto OpenSky's 6-octave [`ridge`] field so the circular
/// contour has zero seam discontinuity where `theta = 2*pi` wraps back to `theta = 0`.
pub fn compute_drop_radial_spokes(
    spoke_count: usize,
    base_radius: f32,
    max_spoke_len: f32,
    level: f32,
    time_ms: f64,
) -> Vec<DropRadialSpoke> {
    if spoke_count == 0 || !base_radius.is_finite() || base_radius <= 0.0 {
        return Vec::new();
    }
    let count = spoke_count.min(MAX_DROP_SPOKE_COUNT);
    let clean_max_len = if max_spoke_len.is_finite() && max_spoke_len > 0.0 {
        max_spoke_len
    } else {
        0.0
    };
    let clean_level = sanitize_unit_f32(level);
    let clean_time = sanitize_time_ms(time_ms);

    let mut spokes = Vec::with_capacity(count);
    for index in 0..count {
        let angle = (index as f64) * TAU / (count as f64);
        let (sin_a, cos_a) = angle.sin_cos();
        let peak = ridge(
            (1.0 + cos_a) * 1.75 + clean_time / 900.0,
            14.0 + sin_a * 2.25,
        );
        let rise_canonical = (2.0 + peak * (4.0 + f64::from(clean_level) * 19.0)) * 0.85;
        let amplitude_norm =
            ((rise_canonical / CANONICAL_USABLE_RISE_PX) as f32).clamp(MIN_PILL_BAR_NORM, 1.0);
        let outer_radius = base_radius + amplitude_norm * clean_max_len;
        let alpha = (0.45 + 0.50 * amplitude_norm.max(clean_level)).clamp(0.0, 0.95);

        spokes.push(DropRadialSpoke {
            index,
            angle_rad: angle as f32,
            dir_x: cos_a as f32,
            dir_y: sin_a as f32,
            inner_radius: base_radius,
            outer_radius,
            amplitude_norm,
            alpha,
        });
    }
    spokes
}

/// Complete single-frame visual snapshot ready for immediate-mode `egui` painting of both the
/// floating Command Pill and the Drop listening rings.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveFrameSnapshot {
    pub running: bool,
    pub level: f32,
    pub target: f32,
    pub peak_hold: f32,
    pub effective_time_ms: f64,
    pub pill_width: f32,
    pub pill_height: f32,
    pub pill_bars: Vec<PillWaveBar>,
    pub contours: Vec<WaveLayerContour>,
    pub drop_rings: Vec<DropListeningRing>,
    pub drop_spokes: Vec<DropRadialSpoke>,
}

/// Stateful live microphone waveform & Drop listening ring controller porting OpenSky `class Wave`.
#[derive(Debug, Clone)]
pub struct WaveGenerator {
    level: f32,
    target: f32,
    peak_hold: f32,
    smoothing: f32,
    running: bool,
    reduced_motion: bool,
    compact: bool,
    last_time_ms: Option<f64>,
    drop_ring_config: DropRingConfig,
}

impl Default for WaveGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveGenerator {
    /// Creates an idle waveform generator (`level = 0`, `target = 0`, `smoothing = 0.22`).
    pub fn new() -> Self {
        Self {
            level: 0.0,
            target: 0.0,
            peak_hold: 0.0,
            smoothing: LEVEL_SMOOTHING,
            running: false,
            reduced_motion: false,
            compact: false,
            last_time_ms: None,
            drop_ring_config: DropRingConfig::default(),
        }
    }

    /// Creates a waveform generator initialized with the OS `prefers-reduced-motion` preference.
    pub fn with_reduced_motion(reduced_motion: bool) -> Self {
        let mut wave = Self::new();
        wave.reduced_motion = reduced_motion;
        wave
    }

    /// Starts live animation (`Wave.prototype.start`). Idempotent if already running.
    pub fn start(&mut self) {
        if self.running {
            return;
        }
        self.running = true;
    }

    /// Stops live animation and zeroes both smoothed `level` and `target` (`Wave.prototype.stop`).
    pub fn stop(&mut self) {
        self.running = false;
        self.level = 0.0;
        self.target = 0.0;
        self.peak_hold = 0.0;
        self.last_time_ms = None;
    }

    /// Returns `true` while the generator is actively running (`mode == "listening"`).
    #[inline]
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Current exponentially smoothed amplitude level in `[0.0, 1.0]`.
    #[inline]
    pub fn level(&self) -> f32 {
        self.level
    }

    /// Current clamped target amplitude level in `[0.0, 1.0]`.
    #[inline]
    pub fn target(&self) -> f32 {
        self.target
    }

    /// Smoothly decaying peak-hold envelope in `[0.0, 1.0]`.
    #[inline]
    pub fn peak_hold(&self) -> f32 {
        self.peak_hold
    }

    /// Returns `true` when Reduced Motion mode freezes horizontal ridge travel and ring outward motion.
    #[inline]
    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    /// Updates the Reduced Motion preference (`prefers-reduced-motion: reduce`).
    #[inline]
    pub fn set_reduced_motion(&mut self, reduced_motion: bool) {
        self.reduced_motion = reduced_motion;
    }

    /// Returns `true` when the pill uses compact `56 px` width alongside live transcript text (`.heard #wave`).
    #[inline]
    pub fn is_compact(&self) -> bool {
        self.compact
    }

    /// Toggles compact (`56 px`) vs full (`104 px`) floating pill waveform width.
    #[inline]
    pub fn set_compact(&mut self, compact: bool) {
        self.compact = compact;
    }

    /// Returns the recommended `(width, height)` in logical pixels for the floating pill waveform.
    #[inline]
    pub fn pill_dimensions(&self) -> (f32, f32) {
        let width = if self.compact {
            PILL_WAVE_COMPACT_WIDTH
        } else {
            PILL_WAVE_WIDTH
        };
        (width, PILL_WAVE_HEIGHT)
    }

    /// Per-frame 60 Hz smoothing factor (default `0.22`).
    #[inline]
    pub fn smoothing(&self) -> f32 {
        self.smoothing
    }

    /// Overrides the per-frame 60 Hz smoothing factor, clamped to `(0.0, 1.0]`.
    pub fn set_smoothing(&mut self, smoothing: f32) {
        if smoothing.is_finite() && smoothing > 0.0 {
            self.smoothing = smoothing.min(1.0);
        }
    }

    /// Returns the current Drop listening ring configuration.
    #[inline]
    pub fn drop_ring_config(&self) -> &DropRingConfig {
        &self.drop_ring_config
    }

    /// Replaces the Drop listening ring configuration.
    #[inline]
    pub fn set_drop_ring_config(&mut self, config: DropRingConfig) {
        self.drop_ring_config = config;
    }

    /// Sets the target microphone amplitude, clamped to `[0.0, 1.0]` (`Wave.prototype.set`).
    #[inline]
    pub fn set(&mut self, level: f32) {
        self.target = sanitize_unit_f32(level);
    }

    /// Measures a raw little-endian PCM16 microphone byte block, updates `target`, and returns the measurement.
    pub fn feed_bytes(&mut self, pcm16_le: &[u8]) -> AudioMeasurement {
        let measurement = measure_audio(pcm16_le);
        self.set(measurement.level);
        measurement
    }

    /// Measures a mono `i16` microphone block, updates `target`, and returns the measurement.
    pub fn feed_pcm16(&mut self, samples: &[i16]) -> AudioMeasurement {
        let measurement = measure_pcm16(samples);
        self.set(measurement.level);
        measurement
    }

    /// Measures a normalized `[-1.0, 1.0]` float32 microphone block, updates `target`, and returns the measurement.
    pub fn feed_f32(&mut self, samples: &[f32]) -> AudioMeasurement {
        let measurement = measure_f32(samples);
        self.set(measurement.level);
        measurement
    }

    /// Returns the effective animation timestamp (`0.0` when `reduced_motion` is active, matching
    /// `this.still.matches ? 0 : time` in OpenSky `Wave.start()`).
    #[inline]
    pub fn effective_time_ms(&self, time_ms: f64) -> f64 {
        if self.reduced_motion {
            0.0
        } else {
            sanitize_time_ms(time_ms)
        }
    }

    /// Advances one canonical 60 Hz animation step (`this.level += (this.target - this.level) * 0.22`)
    /// and returns the updated smoothed `level`.
    pub fn step(&mut self, time_ms: f64) -> f32 {
        self.last_time_ms = Some(sanitize_time_ms(time_ms));
        self.apply_smoothing_factor(self.smoothing, 1.0)
    }

    /// Advances exponential smoothing by an arbitrary elapsed frame delta `dt_secs` (`> 0.0`),
    /// calibrated so `dt_secs = 1.0 / 60.0` matches [`Self::step`] identically while 120–240 Hz
    /// monitors maintain identical continuous-time attack and decay speed.
    pub fn step_dt(&mut self, time_ms: f64, dt_secs: f32) -> f32 {
        self.last_time_ms = Some(sanitize_time_ms(time_ms));
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return self.level;
        }
        let frames_60hz = (dt_secs * REFERENCE_FPS).clamp(0.0, 15.0);
        let alpha = 1.0 - (1.0 - self.smoothing).powf(frames_60hz);
        self.apply_smoothing_factor(alpha, frames_60hz)
    }

    fn apply_smoothing_factor(&mut self, alpha: f32, frame_scale: f32) -> f32 {
        let clamped_alpha = sanitize_unit_f32(alpha);
        self.level = sanitize_unit_f32(self.level + (self.target - self.level) * clamped_alpha);
        if self.level >= self.peak_hold {
            self.peak_hold = self.level;
        } else {
            self.peak_hold = (self.peak_hold - 0.015 * frame_scale).max(self.level);
        }
        self.level
    }

    /// Samples the dual-layer mountain-ridge polygons at the generator's current smoothed `level`.
    pub fn contours(&self, width: f32, height: f32, time_ms: f64) -> Vec<WaveLayerContour> {
        compute_wave_contours(width, height, self.level, self.effective_time_ms(time_ms))
    }

    /// Samples `bar_count` vertical floating-pill waveform bars at the generator's current smoothed `level`.
    pub fn pill_bars(&self, bar_count: usize, pill_height: f32, time_ms: f64) -> Vec<PillWaveBar> {
        compute_pill_bars(
            bar_count,
            pill_height,
            self.level,
            self.effective_time_ms(time_ms),
        )
    }

    /// Samples concentric Drop listening rings at the generator's current smoothed `level`.
    pub fn drop_rings(&self, base_radius: f32, time_ms: f64) -> Vec<DropListeningRing> {
        compute_drop_rings(
            base_radius,
            self.level,
            self.effective_time_ms(time_ms),
            self.reduced_motion,
            &self.drop_ring_config,
        )
    }

    /// Samples seamless radial Drop orb spokes at the generator's current smoothed `level`.
    pub fn drop_radial_spokes(
        &self,
        spoke_count: usize,
        base_radius: f32,
        max_spoke_len: f32,
        time_ms: f64,
    ) -> Vec<DropRadialSpoke> {
        compute_drop_radial_spokes(
            spoke_count,
            base_radius,
            max_spoke_len,
            self.level,
            self.effective_time_ms(time_ms),
        )
    }

    /// Advances one frame (using elapsed time since previous frame when available, or one 60 Hz step
    /// on the first frame) and produces a complete [`WaveFrameSnapshot`] for the floating pill and Drop orb.
    pub fn snapshot(
        &mut self,
        time_ms: f64,
        bar_count: usize,
        drop_base_radius: f32,
    ) -> WaveFrameSnapshot {
        let clean_time = sanitize_time_ms(time_ms);
        if let Some(prev_ms) = self.last_time_ms {
            let delta_ms = clean_time - prev_ms;
            if delta_ms > 0.0 {
                self.step_dt(clean_time, (delta_ms / 1_000.0) as f32);
            } else {
                self.last_time_ms = Some(clean_time);
            }
        } else {
            self.step(clean_time);
        }

        let effective_time_ms = self.effective_time_ms(clean_time);
        let (pill_width, pill_height) = self.pill_dimensions();
        let max_spoke_len = (drop_base_radius * 0.24).max(2.0);

        WaveFrameSnapshot {
            running: self.running,
            level: self.level,
            target: self.target,
            peak_hold: self.peak_hold,
            effective_time_ms,
            pill_width,
            pill_height,
            pill_bars: compute_pill_bars(bar_count, pill_height, self.level, effective_time_ms),
            contours: compute_wave_contours(pill_width, pill_height, self.level, effective_time_ms),
            drop_rings: compute_drop_rings(
                drop_base_radius,
                self.level,
                effective_time_ms,
                self.reduced_motion,
                &self.drop_ring_config,
            ),
            drop_spokes: compute_drop_radial_spokes(
                DEFAULT_DROP_SPOKE_COUNT,
                drop_base_radius,
                max_spoke_len,
                self.level,
                effective_time_ms,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_ignores_loud_samples_outside_microphone_slice() {
        // Direct port of OpenSky test/wave.test.js:
        // "the meter ignores loud samples outside the microphone slice"
        let mut storage = vec![0x7f_u8; 1024];
        storage[100..740].fill(0);
        assert_eq!(loudness(&storage[100..740]), 0.0);

        let mut sample_storage = vec![0x7f7f_i16; 512];
        sample_storage[50..370].fill(0);
        assert_eq!(loudness_pcm16(&sample_storage[50..370]), 0.0);
    }

    #[test]
    fn unaligned_views_measure_only_complete_little_endian_pcm16_samples() {
        // Direct port of OpenSky test/wave.test.js:
        // +1024 ([0, 4]) and -1024 ([0, 252]) have identical power; trailing byte 127 is half a sample.
        let bytes = [127_u8, 0, 4, 0, 252, 127, 127];
        let single_level = loudness(&[0_u8, 4]);
        assert!(
            single_level > 0.0 && single_level < 1.0,
            "expected mid-range speech level for +-1024 PCM16, got {single_level}"
        );
        assert_eq!(loudness(&bytes[1..6]), single_level);
        assert_eq!(loudness_pcm16(&[1024_i16, -1024_i16]), single_level);
    }

    #[test]
    fn meter_reads_zero_without_a_complete_sample() {
        // Direct port of OpenSky test/wave.test.js:
        // "the meter reads zero without a complete sample"
        assert_eq!(loudness(&[]), 0.0);
        assert_eq!(loudness(&[255_u8]), 0.0);
        assert_eq!(loudness_pcm16(&[]), 0.0);
        assert_eq!(loudness_f32(&[]), 0.0);
    }

    #[test]
    fn pcm16_extremes_and_f32_nan_samples_never_overflow_or_poison() {
        let min_samples = [i16::MIN; 320];
        let min_bytes: Vec<u8> = min_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let m_bytes = measure_audio(&min_bytes);
        let m_pcm = measure_pcm16(&min_samples);
        assert_eq!(m_bytes.sample_count, 320);
        assert_eq!(m_bytes.mean_power, PCM16_FULL_SCALE_POWER);
        assert!((m_bytes.db - 0.0).abs() < 1e-6);
        assert_eq!(m_bytes.level, 1.0);
        assert_eq!(m_pcm, m_bytes);

        // Non-finite float samples are skipped cleanly without producing NaN.
        let dirty_f32 = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0];
        let m_dirty = measure_f32(&dirty_f32);
        assert_eq!(m_dirty.sample_count, 2);
        assert_eq!(m_dirty.level, 0.0);

        let all_nan = [f32::NAN; 4];
        assert_eq!(measure_f32(&all_nan), AudioMeasurement::SILENT);
    }

    #[test]
    fn hash_noise_and_ridge_stay_bounded_deterministic_and_nan_safe() {
        for i in -200..=200 {
            let x = (i as f64) * 0.137;
            let h = hash(x);
            assert!((0.0..=1.0).contains(&h), "hash({x}) out of [0, 1]: {h}");
            let n = noise(x);
            assert!((0.0..=1.0).contains(&n), "noise({x}) out of [0, 1]: {n}");
            let r = ridge(x, 14.0);
            assert!(
                (0.0..=1.1).contains(&r),
                "ridge({x}, 14.0) out of expected range: {r}"
            );
            assert_eq!(r, ridge(x, 14.0));
        }

        // Continuity check: tiny delta in x produces tiny delta in noise & ridge.
        let r0 = ridge(1.234_5, 14.0);
        let r1 = ridge(1.234_6, 14.0);
        assert!((r1 - r0).abs() < 0.02);

        // Non-finite inputs return 0.0 safely.
        assert_eq!(hash(f64::NAN), 0.0);
        assert_eq!(noise(f64::INFINITY), 0.0);
        assert_eq!(ridge(f64::NAN, 14.0), 0.0);
        assert_eq!(ridge(1.0, f64::NEG_INFINITY), 0.0);
    }

    #[test]
    fn wave_contours_pin_edges_show_quiet_baseline_and_rise_with_speech() {
        let quiet = compute_wave_contours(PILL_WAVE_WIDTH, PILL_WAVE_HEIGHT, 0.0, 500.0);
        let loud = compute_wave_contours(PILL_WAVE_WIDTH, PILL_WAVE_HEIGHT, 1.0, 500.0);
        assert_eq!(quiet.len(), 2);
        assert_eq!(quiet[0].role, WaveLayerRole::Ice);
        assert_eq!(quiet[1].role, WaveLayerRole::Text);

        let expected_base = PILL_WAVE_HEIGHT - WAVE_BASELINE_INSET;
        for (q_layer, l_layer) in quiet.iter().zip(loud.iter()) {
            assert_eq!(q_layer.baseline_y, expected_base);
            assert_eq!(
                q_layer.closed_polygon.first(),
                Some(&WavePoint::new(0.0, expected_base))
            );
            assert_eq!(
                q_layer.closed_polygon.last(),
                Some(&WavePoint::new(PILL_WAVE_WIDTH, expected_base))
            );
            // Ends of the ridge (`x = 0` and `x = 104`) pin smoothly to `baseline_y` via `sin(pi * x / width)`.
            let first_ridge = q_layer.ridge_points.first().expect("first point");
            let last_ridge = q_layer.ridge_points.last().expect("last point");
            assert!((first_ridge.y - expected_base).abs() < 1e-4);
            assert!((last_ridge.y - expected_base).abs() < 1e-4);

            // Quiet listening still shows a visible low ridge in the center (`y < baseline_y`).
            let mid_idx = q_layer.ridge_points.len() / 2;
            let quiet_rise = expected_base - q_layer.ridge_points[mid_idx].y;
            let loud_rise = expected_base - l_layer.ridge_points[mid_idx].y;
            assert!(
                quiet_rise > 1.5,
                "quiet ridge should remain visibly alive: {quiet_rise}"
            );
            assert!(
                loud_rise > quiet_rise + 4.0,
                "loud speech must raise ridge substantially ({loud_rise} vs {quiet_rise})"
            );
        }

        // Zero / negative / NaN viewport widths guard cleanly to empty output.
        assert!(compute_wave_contours(0.0, 26.0, 0.5, 100.0).is_empty());
        assert!(compute_wave_contours(104.0, -5.0, 0.5, 100.0).is_empty());
        assert!(compute_wave_contours(f32::NAN, 26.0, 0.5, 100.0).is_empty());
    }

    #[test]
    fn backing_canvas_size_clamps_hidpi_ratio_at_2x() {
        assert_eq!(backing_canvas_size(104.0, 26.0, 1.0), (104, 26, 1.0));
        assert_eq!(backing_canvas_size(104.0, 26.0, 1.5), (156, 39, 1.5));
        assert_eq!(backing_canvas_size(104.0, 26.0, 3.0), (208, 52, 2.0));
        assert_eq!(backing_canvas_size(104.0, 26.0, 0.0), (104, 26, 1.0));
        assert_eq!(backing_canvas_size(0.0, 26.0, 2.0), (0, 0, 2.0));
    }

    #[test]
    fn pill_bars_taper_toward_edges_and_scale_monotonically_with_level() {
        let quiet_bars = compute_pill_bars(DEFAULT_PILL_BAR_COUNT, PILL_WAVE_HEIGHT, 0.0, 320.0);
        let speech_bars = compute_pill_bars(DEFAULT_PILL_BAR_COUNT, PILL_WAVE_HEIGHT, 0.85, 320.0);
        assert_eq!(quiet_bars.len(), DEFAULT_PILL_BAR_COUNT);
        assert_eq!(speech_bars.len(), DEFAULT_PILL_BAR_COUNT);

        for (qb, sb) in quiet_bars.iter().zip(speech_bars.iter()) {
            assert!((MIN_PILL_BAR_NORM..=1.0).contains(&qb.height_norm));
            assert!((MIN_PILL_BAR_NORM..=1.0).contains(&sb.height_norm));
            assert!(sb.height_norm >= qb.height_norm);
            assert!(sb.height_px >= qb.height_px);
        }

        // Center bars should exceed the outermost edge bars due to the `sin(pi * u)` pill envelope.
        let center = speech_bars[DEFAULT_PILL_BAR_COUNT / 2].height_norm;
        let left_edge = speech_bars[0].height_norm;
        let right_edge = speech_bars[DEFAULT_PILL_BAR_COUNT - 1].height_norm;
        assert!(center > left_edge);
        assert!(center > right_edge);

        // Oversized bar count is safely capped.
        let capped = compute_pill_bars(99_999, 26.0, 0.5, 0.0);
        assert_eq!(capped.len(), MAX_PILL_BAR_COUNT);
    }

    #[test]
    fn drop_rings_spread_with_2200ms_period_and_freeze_under_reduced_motion() {
        let cfg = DropRingConfig::default();
        let rings_t0 = compute_drop_rings(28.0, 0.2, 0.0, false, &cfg);
        let rings_t550 = compute_drop_rings(28.0, 0.2, 550.0, false, &cfg);
        let rings_loud = compute_drop_rings(28.0, 0.95, 550.0, false, &cfg);
        assert_eq!(rings_t0.len(), DEFAULT_DROP_RING_COUNT);
        assert_ne!(rings_t0[0].radius, rings_t550[0].radius);
        assert!(rings_loud[1].radius > rings_t550[1].radius);
        assert!(rings_loud[1].alpha > rings_t550[1].alpha);

        // After exactly one 2,200 ms period, ring phase wraps cleanly (modulo ridge harmonic breath).
        let rings_period = compute_drop_rings(28.0, 0.2, DROP_RING_PERIOD_MS, false, &cfg);
        assert!((rings_t0[0].phase - rings_period[0].phase).abs() < 1e-5);

        // Reduced Motion: rings stay completely stationary across timestamps while still scaling with voice level!
        let still_a = compute_drop_rings(28.0, 0.3, 0.0, true, &cfg);
        let still_b = compute_drop_rings(28.0, 0.3, 1_375.0, true, &cfg);
        let still_loud = compute_drop_rings(28.0, 0.9, 1_375.0, true, &cfg);
        assert_eq!(still_a, still_b);
        assert!(still_loud[0].radius > still_a[0].radius);
        assert!(still_loud[0].alpha > still_a[0].alpha);
    }

    #[test]
    fn drop_radial_spokes_wrap_seamlessly_around_full_circle() {
        let spokes = compute_drop_radial_spokes(64, 24.0, 8.0, 0.75, 420.0);
        assert_eq!(spokes.len(), 64);
        for s in &spokes {
            assert!(s.outer_radius >= s.inner_radius);
            assert!(s.outer_radius <= 32.0 + 1e-4);
        }
        // Adjacent spokes across the 2*pi -> 0 seam (`spokes[63]` and `spokes[0]`) must have smooth continuity.
        let seam_delta = (spokes[0].amplitude_norm - spokes[63].amplitude_norm).abs();
        assert!(
            seam_delta < 0.20,
            "unexpected seam jump across 0/2pi boundary: {seam_delta}"
        );
    }

    #[test]
    fn wave_generator_lifecycle_smoothing_dt_calibration_and_reduced_motion() {
        let mut wave = WaveGenerator::new();
        assert!(!wave.is_running());
        assert_eq!(wave.pill_dimensions(), (104.0, 26.0));

        wave.set_compact(true);
        assert_eq!(wave.pill_dimensions(), (56.0, 26.0));
        wave.set_compact(false);

        wave.start();
        wave.start(); // idempotent
        assert!(wave.is_running());

        wave.set(1.5); // clamped to 1.0
        assert_eq!(wave.target(), 1.0);
        let after_one = wave.step(16.666_7);
        assert!((after_one - LEVEL_SMOOTHING).abs() < 1e-6);

        // High-refresh invariance: two 120 Hz steps (`dt = 1/120 s`) equal one 60 Hz step (`dt = 1/60 s`).
        let mut wave_60 = WaveGenerator::new();
        let mut wave_120 = WaveGenerator::new();
        wave_60.set(0.8);
        wave_120.set(0.8);
        let l60 = wave_60.step_dt(16.666_7, 1.0 / 60.0);
        wave_120.step_dt(8.333_3, 1.0 / 120.0);
        let l120 = wave_120.step_dt(16.666_7, 1.0 / 120.0);
        assert!(
            (l60 - l120).abs() < 1e-5,
            "120 Hz double step ({l120}) must match 60 Hz single step ({l60})"
        );

        // Reduced motion freezes snapshot effective_time_ms at 0.0 while keeping live smoothed level.
        wave.set_reduced_motion(true);
        let snap_a = wave.snapshot(500.0, 16, 24.0);
        // Lock level == target so next snapshot has identical level at a different timestamp.
        wave.set(wave.level());
        let snap_b = wave.snapshot(9_999.0, 16, 24.0);
        assert_eq!(snap_a.effective_time_ms, 0.0);
        assert_eq!(snap_b.effective_time_ms, 0.0);
        assert_eq!(snap_a.pill_bars, snap_b.pill_bars);
        assert_eq!(snap_a.drop_rings, snap_b.drop_rings);

        // Stop resets running, level, target, and peak_hold to 0.
        wave.stop();
        assert!(!wave.is_running());
        assert_eq!(wave.level(), 0.0);
        assert_eq!(wave.target(), 0.0);
        assert_eq!(wave.peak_hold(), 0.0);
    }
}
