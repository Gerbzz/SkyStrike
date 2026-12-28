//! Neural Voice Activity Detection combining pure-Rust `earshot` (zero external weights) and
//! optional ONNX `SileroVad` (`silero_vad_v4.onnx`), integrated with [`AdaptiveEnergyVad`] timing.

use std::path::Path;

use earshot::{Detector, FRAME_SIZE as EARSHOT_FRAME_SAMPLES};
use transcribe_rs::vad::{SileroVad, Vad};

use crate::VoiceError;
use crate::vad::{AdaptiveEnergyVad, VadSignal, chunk_rms_dbfs};

/// Pure-Rust `earshot` WebRTC neural VAD operating on `16 ms` (`256` samples @ `16 kHz`) frames.
pub struct EarshotNeuralVad {
    detector: Box<Detector>,
    threshold: f32,
}

impl EarshotNeuralVad {
    pub fn new(threshold: f32) -> Self {
        Self {
            detector: Detector::default_boxed(),
            threshold: threshold.clamp(0.0, 1.0),
        }
    }

    pub fn frame_samples(&self) -> usize {
        EARSHOT_FRAME_SAMPLES
    }

    /// Evaluates one `256`-sample `16 kHz` PCM16 frame and returns `(is_speech, confidence)`.
    pub fn predict_frame(&mut self, frame_256: &[i16]) -> (bool, f32) {
        if frame_256.len() != EARSHOT_FRAME_SAMPLES {
            return (false, 0.0);
        }
        let score = self.detector.predict(frame_256);
        let prob = score.as_f32();
        (prob >= self.threshold || score.is_voice(), prob)
    }

    pub fn reset(&mut self) {
        self.detector.reset();
    }
}

/// ONNX Silero VAD v4 wrapper (`30 ms` / `480` samples @ `16 kHz`).
pub struct SileroNeuralVad {
    inner: SileroVad,
}

impl SileroNeuralVad {
    pub fn load(model_path: &Path, threshold: f32) -> Result<Self, VoiceError> {
        let root = model_path.parent().and_then(Path::parent);
        if let Some(root) = root
            && model_path == root.join("vad/silero_vad_v4.onnx")
        {
            crate::models::verify_cached_model(root, crate::models::VoiceModelId::SileroVadV4)?;
        }
        if let Some(root) = root.filter(|r| crate::models::resolve_onnxruntime_dylib(r).is_some()) {
            crate::models::ensure_ort_for_root(root)?;
        } else {
            crate::models::ensure_ort_initialized()?;
        }
        let inner = SileroVad::new(model_path, threshold.clamp(0.0, 1.0))
            .map_err(|e| VoiceError::Bridge(format!("Silero VAD load failed: {e}")))?;
        Ok(Self { inner })
    }

    pub fn frame_samples(&self) -> usize {
        self.inner.frame_size()
    }

    pub fn speech_probability(&mut self, frame_480_i16: &[i16]) -> Result<f32, VoiceError> {
        let mut f32_buf = Vec::with_capacity(frame_480_i16.len());
        for &s in frame_480_i16 {
            f32_buf.push(f32::from(s) / 32768.0);
        }
        self.inner
            .speech_probability(&f32_buf)
            .map_err(|e| VoiceError::Bridge(format!("Silero VAD inference failed: {e}")))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Hybrid VAD engine coupling neural speech probability (`SileroVad` when installed, else
/// built-in pure-Rust `earshot`) with `AdaptiveEnergyVad`'s `120 ms` early-STT, `260 ms`
/// shortcut-pause, `1.0 s` partial-intent, and `500 ms` hangover timings + live VU telemetry.
pub struct HybridVoiceDetector {
    energy: AdaptiveEnergyVad,
    earshot: EarshotNeuralVad,
    silero: Option<SileroNeuralVad>,
    speech_threshold: f32,
    silence_threshold: f32,
    earshot_pending: Vec<i16>,
    silero_pending: Vec<i16>,
    last_neural_prob: f32,
    inference_failed: bool,
    last_vu_level: f32,
    last_db: f32,
}

impl HybridVoiceDetector {
    pub fn new(sample_rate_hz: u32) -> Self {
        Self {
            energy: AdaptiveEnergyVad::new(sample_rate_hz),
            earshot: EarshotNeuralVad::new(0.45),
            silero: None,
            speech_threshold: 0.45,
            silence_threshold: 0.3,
            earshot_pending: Vec::with_capacity(EARSHOT_FRAME_SAMPLES * 2),
            silero_pending: Vec::with_capacity(960),
            last_neural_prob: 0.0,
            inference_failed: false,
            last_vu_level: 0.0,
            last_db: -120.0,
        }
    }

    /// Configures the silence hangover and steady-noise escape durations (in milliseconds)
    /// used to finalize an utterance without splitting natural mid-sentence pauses.
    pub fn set_hangover_ms(&mut self, hangover_ms: u32, noise_escape_ms: u32) {
        let hangover_ms = hangover_ms.max(200);
        self.energy.hangover_ms = hangover_ms;
        self.energy.noise_escape_ms = noise_escape_ms.max(hangover_ms);
    }

    /// Attaches an initialized ONNX `SileroNeuralVad` instance when available.
    pub fn attach_silero(&mut self, silero: SileroNeuralVad) {
        self.reset();
        self.speech_threshold = silero.inner.threshold().clamp(0.01, 1.0);
        self.silence_threshold = self.speech_threshold * (2.0 / 3.0);
        self.silero = Some(silero);
    }

    fn feed_neural_frame(&mut self, frame: &[i16], probability: f32) -> Vec<VadSignal> {
        // A broken inference must not turn a partial utterance into a
        // completed command by fabricating 500 ms of silence.
        if !probability.is_finite() {
            if !self.inference_failed {
                tracing::warn!("Silero inference failed. Discarding incomplete utterance.");
            }
            self.inference_failed = true;
            self.last_neural_prob = 0.0;
            self.energy.reset();
            if let Some(silero) = &mut self.silero {
                silero.reset();
            }
            return Vec::new();
        }
        self.inference_failed = false;
        self.last_neural_prob = probability.clamp(0., 1.);
        let voiced = if self.energy.is_active() {
            self.last_neural_prob > self.silence_threshold
        } else {
            self.last_neural_prob >= self.speech_threshold
        };
        // The shared 90 ms onset and 500 ms hangover count only complete
        // neural frames. Short microphone chunks cannot reuse stale scores.
        self.energy.feed_classified(frame, Some(voiced))
    }

    pub fn neural_backend_name(&self) -> &'static str {
        if self.silero.is_some() {
            "Silero ONNX"
        } else {
            "Earshot Pure-Rust"
        }
    }

    pub fn last_neural_probability(&self) -> f32 {
        self.last_neural_prob
    }

    /// Normalized `[0.0, 1.0]` live audio VU meter level derived from chunk dBFS (`-60..0 dB`).
    pub fn last_vu_level(&self) -> f32 {
        self.last_vu_level
    }

    pub fn last_db(&self) -> f32 {
        self.last_db
    }

    pub fn is_active(&self) -> bool {
        self.energy.is_active()
    }

    pub fn noise_floor_db(&self) -> f32 {
        self.energy.noise_floor_db()
    }

    /// Feeds a `16 kHz` mono PCM16 chunk (typically 20 ms = 320 samples), updates VU & neural
    /// probability, and emits [`VadSignal`] transitions (`EarlySttTrigger`, `ShortcutPauseReached`,
    /// `PartialIntentTrigger`, `SpeechEnd`).
    pub fn feed(&mut self, samples_16k: &[i16]) -> Vec<VadSignal> {
        if samples_16k.is_empty() {
            return Vec::new();
        }
        let (_rms, db) = chunk_rms_dbfs(samples_16k);
        self.last_db = db;
        self.last_vu_level = ((db + 60.0) / 60.0).clamp(0.0, 1.0);

        if self.silero.is_some() {
            self.silero_pending.extend_from_slice(samples_16k);
            let mut signals = Vec::new();
            let mut pending = std::mem::take(&mut self.silero_pending);
            let mut consumed = 0;
            while let Some(silero) = self.silero.as_mut() {
                let end = consumed + silero.frame_samples();
                let Some(frame) = pending.get(consumed..end) else {
                    break;
                };
                let score = silero.speech_probability(frame);
                // A failed inference is not evidence of speech. In particular,
                // a loud transient must not override a silent neural result.
                signals.extend(self.feed_neural_frame(frame, score.unwrap_or(f32::NAN)));
                consumed = end;
            }
            pending.drain(..consumed);
            self.silero_pending = pending;
            return signals;
        }

        self.earshot_pending.extend_from_slice(samples_16k);
        while self.earshot_pending.len() >= EARSHOT_FRAME_SAMPLES {
            let frame: Vec<i16> = self
                .earshot_pending
                .drain(..EARSHOT_FRAME_SAMPLES)
                .collect();
            let (_voice, prob) = self.earshot.predict_frame(&frame);
            self.last_neural_prob = prob;
        }

        self.energy.feed(samples_16k)
    }

    pub fn reset(&mut self) {
        self.energy.reset();
        self.earshot.reset();
        if let Some(ref mut s) = self.silero {
            s.reset();
        }
        self.earshot_pending.clear();
        self.silero_pending.clear();
        self.inference_failed = false;
        self.last_neural_prob = 0.0;
        self.last_vu_level = 0.0;
        self.last_db = -120.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_scores_cannot_trigger_a_partial_utterance_or_reuse_onset() {
        let mut detector = HybridVoiceDetector::new(16_000);
        for _ in 0..3 {
            detector.feed_neural_frame(&[1; 480], 0.8);
        }
        assert!(detector.is_active());
        for _ in 0..20 {
            assert!(
                detector
                    .feed_neural_frame(&[20_000; 480], f32::NAN)
                    .is_empty()
            );
        }
        assert!(!detector.is_active());
        assert!(detector.feed_neural_frame(&[1; 480], 0.8).is_empty());
    }

    #[test]
    fn neural_onset_offset_and_hangover_override_energy_in_both_directions() {
        let mut detector = HybridVoiceDetector::new(16_000);
        let loud = [20000; 480];
        let soft = [1; 480];
        for _ in 0..10 {
            assert!(detector.feed_neural_frame(&loud, 0.4).is_empty());
        }
        for _ in 0..2 {
            assert!(detector.feed_neural_frame(&soft, 0.9).is_empty());
        }
        assert_eq!(
            detector.feed_neural_frame(&soft, 0.9),
            [VadSignal::SpeechStart]
        );
        for _ in 0..25 {
            detector.feed_neural_frame(&soft, 0.4);
        }
        assert!(detector.is_active());
        let mut signals = Vec::new();
        for _ in 0..16 {
            signals.extend(detector.feed_neural_frame(&loud, 0.05));
        }
        assert!(detector.is_active());
        assert!(
            signals
                .iter()
                .any(|s| matches!(s, VadSignal::EarlySttTrigger { .. }))
        );
        assert!(
            signals
                .iter()
                .any(|s| matches!(s, VadSignal::ShortcutPauseReached { .. }))
        );
        let end = detector.feed_neural_frame(&loud, 0.05);
        assert!(matches!(end.as_slice(),[VadSignal::SpeechEnd{pcm}] if pcm.ends_with(&loud)));
        assert!(!detector.is_active());
        detector.reset();
        assert_eq!(detector.last_neural_probability(), 0.);
    }

    #[test]
    fn earshot_scores_silence_below_voice_and_hybrid_tracks_vu_and_signals() {
        let mut vad = EarshotNeuralVad::new(0.5);
        let silence = [0i16; EARSHOT_FRAME_SAMPLES];
        let (is_voice, prob) = vad.predict_frame(&silence);
        assert!(!is_voice);
        assert!(prob < 0.5);

        let mut hybrid = HybridVoiceDetector::new(16_000);
        assert_eq!(hybrid.neural_backend_name(), "Earshot Pure-Rust");

        let speech = vec![7_500i16; 320];
        for _ in 0..10 {
            let _ = hybrid.feed(&speech);
        }
        assert!(hybrid.is_active());
        assert!(hybrid.last_vu_level() > 0.5);
    }

    #[test]
    fn set_hangover_ms_survives_mid_sentence_pause_and_fires_after_configured_silence() {
        let mut detector = HybridVoiceDetector::new(16_000);
        detector.set_hangover_ms(1_450, 2_000);

        let speech = vec![7_500i16; 320]; // 20 ms speech chunk
        let silence = vec![0i16; 320]; // 20 ms silence chunk

        // 200 ms of speech activates VAD.
        for _ in 0..10 {
            let _ = detector.feed(&speech);
        }
        assert!(detector.is_active());

        // 700 ms mid-sentence pause (35 * 20 ms) must not split the utterance.
        for _ in 0..35 {
            let signals = detector.feed(&silence);
            assert!(
                !signals
                    .iter()
                    .any(|s| matches!(s, VadSignal::SpeechEnd { .. })),
                "SpeechEnd fired prematurely during 700 ms mid-sentence pause"
            );
        }
        assert!(detector.is_active());

        // Resuming speech resets silence hangover cleanly.
        for _ in 0..10 {
            let signals = detector.feed(&speech);
            assert!(
                !signals
                    .iter()
                    .any(|s| matches!(s, VadSignal::SpeechEnd { .. }))
            );
        }
        assert!(detector.is_active());

        // 1,440 ms of silence (72 * 20 ms) is still just below the 1,450 ms hangover.
        for _ in 0..72 {
            let signals = detector.feed(&silence);
            assert!(
                !signals
                    .iter()
                    .any(|s| matches!(s, VadSignal::SpeechEnd { .. }))
            );
        }
        assert!(detector.is_active());

        // Crossing 1,450 ms (1,460 ms total) finalizes the utterance.
        let end_signals = detector.feed(&silence);
        assert!(
            end_signals
                .iter()
                .any(|s| matches!(s, VadSignal::SpeechEnd { .. }))
        );
        assert!(!detector.is_active());
    }
}
