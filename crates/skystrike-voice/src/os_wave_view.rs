//! Pure-Rust clean-room port of OpenSky's isolated question microphone-level view
//! (`opensky/app/controls/wave-view.js`, paired with `review.html` and `review.css`).
//!
//! By design, this view **only** receives live microphone amplitude values to animate the
//! compact `#wave` canvas (`56 px × 26 px`) in the review/question header. It holds no
//! reference to the answer, decision callbacks, proposal text, preview image, or IPC sender.

use crate::os_wave::{
    PILL_WAVE_COMPACT_WIDTH, PILL_WAVE_HEIGHT, PillWaveBar, WaveFrameSnapshot, WaveGenerator,
    WaveLayerContour,
};

/// Canonical event name dispatched for microphone amplitude updates (`"level"`).
pub const LEVEL_EVENT_NAME: &str = "level";

/// Default logical width (`56 px`) of the `#wave` canvas on the question dialog (`review.css`).
pub const QUESTION_WAVE_WIDTH: f32 = PILL_WAVE_COMPACT_WIDTH;

/// Default logical height (`26 px`) of the `#wave` canvas on the question dialog (`review.css`).
pub const QUESTION_WAVE_HEIGHT: f32 = PILL_WAVE_HEIGHT;

#[inline]
fn sanitize_unit_f32(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_dimension(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

/// Typed payload equivalent to OpenSky's `CustomEvent("level", { detail: level })`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelEvent {
    /// Raw normalized microphone amplitude (`0.0..=1.0`, clamped on intake).
    pub detail: f32,
}

impl LevelEvent {
    /// Creates a new [`LevelEvent`] carrying the given raw microphone amplitude.
    #[inline]
    pub const fn new(detail: f32) -> Self {
        Self { detail }
    }

    /// Returns `detail` clamped to `[0.0, 1.0]`, mapping non-finite values to `0.0`.
    #[inline]
    pub fn normalized(&self) -> f32 {
        sanitize_unit_f32(self.detail)
    }
}

/// Isolated microphone-level view attached to a review/confirmation question header.
///
/// Mirrors `opensky/app/controls/wave-view.js`:
/// - Instantiates a single compact [`WaveGenerator`] (`56 px × 26 px`, matching `#wave` in
///   `review.css`).
/// - Starts hidden (`<canvas id="wave" hidden>`) until the host marks the prompt as spoken.
/// - On every `"level"` event, calls `wave.start()` and `wave.set(event.detail)`.
/// - Has zero access to any answer, decision, proposal content, or control channel.
#[derive(Debug, Clone)]
pub struct QuestionWaveView {
    wave: WaveGenerator,
    width: f32,
    height: f32,
    visible: bool,
    events_received: u64,
}

impl Default for QuestionWaveView {
    fn default() -> Self {
        Self::new()
    }
}

impl QuestionWaveView {
    /// Creates a hidden, idle question waveform view using canonical `56 px × 26 px` dimensions.
    pub fn new() -> Self {
        Self::from_wave(WaveGenerator::new())
    }

    /// Creates a hidden, idle question waveform view honoring `prefers-reduced-motion`.
    pub fn with_reduced_motion(reduced_motion: bool) -> Self {
        Self::from_wave(WaveGenerator::with_reduced_motion(reduced_motion))
    }

    /// Wraps an existing [`WaveGenerator`], forcing compact pill mode for the question header.
    pub fn from_wave(mut wave: WaveGenerator) -> Self {
        wave.set_compact(true);
        Self {
            wave,
            width: QUESTION_WAVE_WIDTH,
            height: QUESTION_WAVE_HEIGHT,
            visible: false,
            events_received: 0,
        }
    }

    /// Returns `true` when the question waveform canvas is visible (`!hidden`).
    #[inline]
    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// Shows or hides the question waveform canvas (mirroring `wave.hidden = !data.spoken`).
    #[inline]
    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    /// Returns the logical `(width, height)` of the question waveform canvas.
    #[inline]
    pub fn dimensions(&self) -> (f32, f32) {
        (self.width, self.height)
    }

    /// Updates the logical canvas dimensions, falling back to canonical defaults for invalid values.
    pub fn set_dimensions(&mut self, width: f32, height: f32) {
        self.width = sanitize_dimension(width, QUESTION_WAVE_WIDTH);
        self.height = sanitize_dimension(height, QUESTION_WAVE_HEIGHT);
    }

    /// Returns `true` after a `"level"` event has started the view and before [`Self::stop`].
    #[inline]
    pub fn is_running(&self) -> bool {
        self.wave.is_running()
    }

    /// Current exponentially smoothed microphone amplitude in `[0.0, 1.0]`.
    #[inline]
    pub fn level(&self) -> f32 {
        self.wave.level()
    }

    /// Current clamped target microphone amplitude in `[0.0, 1.0]`.
    #[inline]
    pub fn target(&self) -> f32 {
        self.wave.target()
    }

    /// Current decaying peak-hold envelope in `[0.0, 1.0]`.
    #[inline]
    pub fn peak_hold(&self) -> f32 {
        self.wave.peak_hold()
    }

    /// Returns `true` when horizontal wave motion is frozen for Reduced Motion compliance.
    #[inline]
    pub fn reduced_motion(&self) -> bool {
        self.wave.reduced_motion()
    }

    /// Updates the Reduced Motion preference on the underlying waveform generator.
    #[inline]
    pub fn set_reduced_motion(&mut self, reduced_motion: bool) {
        self.wave.set_reduced_motion(reduced_motion);
    }

    /// Total number of accepted `"level"` events delivered to this view.
    #[inline]
    pub fn events_received(&self) -> u64 {
        self.events_received
    }

    /// Read-only access to the underlying [`WaveGenerator`].
    #[inline]
    pub fn wave(&self) -> &WaveGenerator {
        &self.wave
    }

    /// Handles a `"level"` event identically to `wave-view.js`:
    /// calls `view.start()` and `view.set(event.detail)`.
    pub fn handle_event(&mut self, event: LevelEvent) {
        self.wave.start();
        self.wave.set(event.normalized());
        self.events_received = self.events_received.saturating_add(1);
    }

    /// Convenience entrypoint for a raw microphone level sample (`view.start(); view.set(detail)`).
    pub fn on_level(&mut self, detail: f32) {
        self.handle_event(LevelEvent::new(detail));
    }

    /// Dispatches a named DOM-style event, accepting **only** [`LEVEL_EVENT_NAME`] (`"level"`).
    ///
    /// Any other event name is ignored and returns `false`, preserving the strict boundary between
    /// the microphone visualization and question answers/controls.
    pub fn dispatch(&mut self, event_name: &str, detail: f32) -> bool {
        if event_name == LEVEL_EVENT_NAME {
            self.on_level(detail);
            true
        } else {
            false
        }
    }

    /// Stops the animation and resets smoothed amplitude, target, and peak hold to zero.
    pub fn stop(&mut self) {
        self.wave.stop();
    }

    /// Advances one canonical 60 Hz animation step on the underlying waveform generator.
    pub fn step(&mut self, time_ms: f64) -> f32 {
        self.wave.step(time_ms)
    }

    /// Advances exponential smoothing by `dt_secs`, calibrated to 60 Hz frame timing.
    pub fn step_dt(&mut self, time_ms: f64, dt_secs: f32) -> f32 {
        self.wave.step_dt(time_ms, dt_secs)
    }

    /// Samples the dual-layer mountain-ridge polygons at this view's canvas dimensions.
    pub fn contours(&self, time_ms: f64) -> Vec<WaveLayerContour> {
        self.wave.contours(self.width, self.height, time_ms)
    }

    /// Samples `bar_count` vertical pill waveform bars scaled to this view's height.
    pub fn pill_bars(&self, bar_count: usize, time_ms: f64) -> Vec<PillWaveBar> {
        self.wave.pill_bars(bar_count, self.height, time_ms)
    }

    /// Advances one frame and returns a complete [`WaveFrameSnapshot`] for rendering.
    pub fn snapshot(
        &mut self,
        time_ms: f64,
        bar_count: usize,
        drop_base_radius: f32,
    ) -> WaveFrameSnapshot {
        self.wave.snapshot(time_ms, bar_count, drop_base_radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_hidden_idle_with_canonical_question_dimensions() {
        let view = QuestionWaveView::new();
        assert!(!view.is_visible());
        assert!(!view.is_running());
        assert_eq!(view.level(), 0.0);
        assert_eq!(view.target(), 0.0);
        assert_eq!(view.peak_hold(), 0.0);
        assert_eq!(view.events_received(), 0);
        assert_eq!(
            view.dimensions(),
            (QUESTION_WAVE_WIDTH, QUESTION_WAVE_HEIGHT)
        );
        assert_eq!(view.dimensions(), (56.0, 26.0));
        assert!(view.wave().is_compact());
        assert_eq!(view.wave().pill_dimensions(), (56.0, 26.0));
    }

    #[test]
    fn default_matches_new() {
        let a = QuestionWaveView::new();
        let b = QuestionWaveView::default();
        assert_eq!(a.dimensions(), b.dimensions());
        assert_eq!(a.is_visible(), b.is_visible());
        assert_eq!(a.is_running(), b.is_running());
        assert_eq!(a.events_received(), b.events_received());
    }

    #[test]
    fn level_event_starts_view_and_sets_clamped_target() {
        let mut view = QuestionWaveView::new();
        view.handle_event(LevelEvent::new(0.65));
        assert!(view.is_running());
        assert!((view.target() - 0.65).abs() < 1e-6);
        assert_eq!(view.events_received(), 1);

        // Subsequent events keep the view running and update the target.
        view.on_level(0.2);
        assert!(view.is_running());
        assert!((view.target() - 0.2).abs() < 1e-6);
        assert_eq!(view.events_received(), 2);
    }

    #[test]
    fn level_event_normalizes_out_of_range_and_non_finite_values() {
        assert_eq!(LevelEvent::new(-0.5).normalized(), 0.0);
        assert_eq!(LevelEvent::new(1.75).normalized(), 1.0);
        assert_eq!(LevelEvent::new(f32::NAN).normalized(), 0.0);
        assert_eq!(LevelEvent::new(f32::INFINITY).normalized(), 0.0);
        assert_eq!(LevelEvent::new(f32::NEG_INFINITY).normalized(), 0.0);
        assert!((LevelEvent::new(0.42).normalized() - 0.42).abs() < 1e-6);

        let mut view = QuestionWaveView::new();
        view.on_level(2.5);
        assert_eq!(view.target(), 1.0);

        view.on_level(f32::NAN);
        assert_eq!(view.target(), 0.0);

        view.on_level(-1.0);
        assert_eq!(view.target(), 0.0);
        assert_eq!(view.events_received(), 3);
    }

    #[test]
    fn dispatch_accepts_only_level_event_name() {
        let mut view = QuestionWaveView::new();

        for rejected in ["proposal", "allow", "cancel", "stop", "page", "LEVEL", ""] {
            assert!(!view.dispatch(rejected, 0.9), "should reject {rejected:?}");
            assert!(!view.is_running());
            assert_eq!(view.target(), 0.0);
            assert_eq!(view.events_received(), 0);
        }

        assert!(view.dispatch(LEVEL_EVENT_NAME, 0.75));
        assert!(view.is_running());
        assert!((view.target() - 0.75).abs() < 1e-6);
        assert_eq!(view.events_received(), 1);
    }

    #[test]
    fn stop_resets_amplitude_without_changing_visibility_or_dimensions() {
        let mut view = QuestionWaveView::new();
        view.set_visible(true);
        view.set_dimensions(72.0, 30.0);
        view.on_level(0.9);
        view.step(16.0);
        assert!(view.is_running());
        assert!(view.level() > 0.0);
        assert!(view.peak_hold() > 0.0);

        view.stop();
        assert!(!view.is_running());
        assert_eq!(view.level(), 0.0);
        assert_eq!(view.target(), 0.0);
        assert_eq!(view.peak_hold(), 0.0);
        assert!(view.is_visible());
        assert_eq!(view.dimensions(), (72.0, 30.0));
        assert_eq!(view.events_received(), 1);
    }

    #[test]
    fn from_wave_forces_compact_mode() {
        let mut wave = WaveGenerator::new();
        wave.set_compact(false);
        assert_eq!(wave.pill_dimensions(), (104.0, 26.0));

        let view = QuestionWaveView::from_wave(wave);
        assert!(view.wave().is_compact());
        assert_eq!(view.wave().pill_dimensions(), (56.0, 26.0));
        assert_eq!(view.dimensions(), (56.0, 26.0));
        assert!(!view.is_visible());
    }

    #[test]
    fn set_dimensions_sanitizes_invalid_values() {
        let mut view = QuestionWaveView::new();
        view.set_dimensions(80.0, 32.0);
        assert_eq!(view.dimensions(), (80.0, 32.0));

        view.set_dimensions(0.0, -5.0);
        assert_eq!(
            view.dimensions(),
            (QUESTION_WAVE_WIDTH, QUESTION_WAVE_HEIGHT)
        );

        view.set_dimensions(f32::NAN, f32::INFINITY);
        assert_eq!(
            view.dimensions(),
            (QUESTION_WAVE_WIDTH, QUESTION_WAVE_HEIGHT)
        );
    }

    #[test]
    fn reduced_motion_propagates_to_underlying_wave() {
        let mut view = QuestionWaveView::with_reduced_motion(true);
        assert!(view.reduced_motion());
        assert_eq!(view.contours(0.0), view.contours(4_200.0));

        view.set_reduced_motion(false);
        assert!(!view.reduced_motion());
    }

    #[test]
    fn step_contours_bars_and_snapshot_reflect_level_updates() {
        let mut view = QuestionWaveView::new();
        view.set_visible(true);
        view.on_level(0.8);

        let level = view.step(16.666);
        assert!(level > 0.0 && level <= 0.8);

        let level_next = view.step_dt(33.333, 1.0 / 60.0);
        assert!(level_next > level);

        let contours = view.contours(33.333);
        assert_eq!(contours.len(), 2);
        assert!(!contours[0].ridge_points.is_empty());

        let bars = view.pill_bars(12, 33.333);
        assert_eq!(bars.len(), 12);
        assert!(bars.iter().all(|b| b.height_px > 0.0));

        let snap = view.snapshot(50.0, 12, 24.0);
        assert!(snap.running);
        assert_eq!(snap.pill_width, QUESTION_WAVE_WIDTH);
        assert_eq!(snap.pill_height, QUESTION_WAVE_HEIGHT);
        assert_eq!(snap.pill_bars.len(), 12);
        assert_eq!(snap.contours.len(), 2);
    }
}
