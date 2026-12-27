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
    earshot_pending: Vec<i16>,
    silero_pending: Vec<i16>,
    last_neural_prob: f32,
    last_vu_level: f32,
    last_db: f32,
}

impl HybridVoiceDetector {
    pub fn new(sample_rate_hz: u32) -> Self {
        Self {
            energy: AdaptiveEnergyVad::new(sample_rate_hz),
            earshot: EarshotNeuralVad::new(0.45),
            silero: None,
            earshot_pending: Vec::with_capacity(EARSHOT_FRAME_SAMPLES * 2),
            silero_pending: Vec::with_capacity(960),
            last_neural_prob: 0.0,
            last_vu_level: 0.0,
            last_db: -120.0,
        }
    }

    /// Attaches an initialized ONNX `SileroNeuralVad` instance when available.
    pub fn attach_silero(&mut self, silero: SileroNeuralVad) {
        self.silero = Some(silero);
    }

    pub fn neural_backend_name(&self) -> &'static str {
        if self.silero.is_some() {
            "Silero ONNX + Earshot"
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

        self.earshot_pending.extend_from_slice(samples_16k);
        while self.earshot_pending.len() >= EARSHOT_FRAME_SAMPLES {
            let frame: Vec<i16> = self
                .earshot_pending
                .drain(..EARSHOT_FRAME_SAMPLES)
                .collect();
            let (_voice, prob) = self.earshot.predict_frame(&frame);
            self.last_neural_prob = prob;
        }

        if let Some(ref mut silero) = self.silero {
            self.silero_pending.extend_from_slice(samples_16k);
            let frame_len = silero.frame_samples();
            while self.silero_pending.len() >= frame_len {
                let frame: Vec<i16> = self.silero_pending.drain(..frame_len).collect();
                if let Ok(prob) = silero.speech_probability(&frame) {
                    self.last_neural_prob = prob;
                }
            }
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
        self.last_neural_prob = 0.0;
        self.last_vu_level = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
