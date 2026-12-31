//! Neural Voice Activity Detection combining pure-Rust `earshot` (zero external weights) and
//! optional ONNX `SileroVad` (`silero_vad_v4.onnx`), integrated with [`AdaptiveEnergyVad`] timing.

use std::path::Path;

use earshot::{Detector, FRAME_SIZE as EARSHOT_FRAME_SAMPLES};
use transcribe_rs::vad::{SileroVad, Vad};

use crate::VoiceError;
use crate::smart_turn::{SmartTurnDecision, SmartTurnDetector};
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
    f32_scratch: Vec<f32>,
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
        let f32_scratch = Vec::with_capacity(inner.frame_size());
        Ok(Self { inner, f32_scratch })
    }

    pub fn frame_samples(&self) -> usize {
        self.inner.frame_size()
    }

    pub fn speech_probability(&mut self, frame_480_i16: &[i16]) -> Result<f32, VoiceError> {
        self.f32_scratch.clear();
        self.f32_scratch
            .extend(frame_480_i16.iter().map(|&s| f32::from(s) / 32768.0));
        self.inner
            .speech_probability(&self.f32_scratch)
            .map_err(|e| VoiceError::Bridge(format!("Silero VAD inference failed: {e}")))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

const PENDING_COMPACT_THRESHOLD: usize = 1_280;
const PENDING_INITIAL_CAPACITY: usize = 2_048;

/// Hybrid VAD engine coupling neural speech probability (`SileroVad` when installed, else
/// built-in pure-Rust `earshot`) with `AdaptiveEnergyVad`'s `120 ms` early-STT, `260 ms`
/// shortcut-pause, `1.0 s` partial-intent, and `500 ms` hangover timings + live VU telemetry.
pub struct HybridVoiceDetector {
    energy: AdaptiveEnergyVad,
    earshot: EarshotNeuralVad,
    silero: Option<SileroNeuralVad>,
    smart_turn: Option<SmartTurnDetector>,
    speech_threshold: f32,
    silence_threshold: f32,
    earshot_pending: Vec<i16>,
    earshot_pending_pos: usize,
    silero_pending: Vec<i16>,
    silero_pending_pos: usize,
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
            smart_turn: None,
            speech_threshold: 0.45,
            silence_threshold: 0.3,
            earshot_pending: Vec::with_capacity(PENDING_INITIAL_CAPACITY),
            earshot_pending_pos: 0,
            silero_pending: Vec::with_capacity(PENDING_INITIAL_CAPACITY),
            silero_pending_pos: 0,
            last_neural_prob: 0.0,
            inference_failed: false,
            last_vu_level: 0.0,
            last_db: -120.0,
        }
    }

    /// Speech settings for the desktop session, also used by the offline audio fixture.
    pub fn for_commands() -> Self {
        let mut detector = Self::new(16_000);
        detector.energy.preroll_ms = Some(540);
        detector.set_hangover_ms(1_050, 1_750);
        detector.set_trailing_pad_ms(Some(340));
        detector
    }

    /// A read-only candidate for offline decoding. This never ends the utterance.
    pub fn settled_audio(&self) -> Option<&[i16]> {
        self.energy.settled_audio()
    }

    /// Give a trailing connector or dictation prefix more time. Never retain
    /// audio across utterances, reset, or a microphone change.
    pub fn wait_for_continuation(&mut self) {
        if self.energy.is_active() {
            self.energy.continuation_pause = true;
        }
    }

    /// Configures the silence hangover and steady-noise escape durations (in milliseconds)
    /// used to finalize an utterance without splitting natural mid-sentence pauses.
    pub fn set_hangover_ms(&mut self, hangover_ms: u32, noise_escape_ms: u32) {
        let hangover_ms = hangover_ms.max(200);
        self.energy.hangover_ms = hangover_ms;
        self.energy.noise_escape_ms = noise_escape_ms.max(hangover_ms);
    }

    /// Configures how many milliseconds of audio after the last voiced frame to keep when
    /// `SpeechEnd` fires due to silence hangover (`None` preserves the full hangover audio).
    pub fn set_trailing_pad_ms(&mut self, pad_ms: Option<u32>) {
        self.energy.trailing_pad_ms = pad_ms;
    }

    /// Attaches an initialized ONNX `SileroNeuralVad` instance when available.
    pub fn attach_silero(&mut self, silero: SileroNeuralVad) {
        self.reset();
        self.speech_threshold = silero.inner.threshold().clamp(0.01, 1.0);
        self.silence_threshold = self.speech_threshold * (2.0 / 3.0);
        self.silero = Some(silero);
    }

    /// Attaches an in-process CPU [`SmartTurnDetector`] to evaluate turn completion over the
    /// rolling 8-second `16 kHz` speech window without GPU contention.
    pub fn attach_smart_turn(&mut self, detector: SmartTurnDetector) {
        self.smart_turn = Some(detector);
    }

    /// Returns the attached [`SmartTurnDetector`], if any.
    pub fn smart_turn(&self) -> Option<&SmartTurnDetector> {
        self.smart_turn.as_ref()
    }

    /// Returns a mutable reference to the attached [`SmartTurnDetector`], if any.
    pub fn smart_turn_mut(&mut self) -> Option<&mut SmartTurnDetector> {
        self.smart_turn.as_mut()
    }

    /// Evaluates end-of-turn completion probability on the attached [`SmartTurnDetector`].
    pub fn evaluate_smart_turn(&mut self) -> Option<SmartTurnDecision> {
        self.smart_turn
            .as_mut()
            .map(SmartTurnDetector::predict_endpoint)
    }

    #[cfg(test)]
    fn feed_neural_frame(&mut self, frame: &[i16], probability: f32) -> Vec<VadSignal> {
        let mut out = Vec::new();
        self.feed_neural_frame_into(frame, probability, &mut out);
        out
    }

    fn feed_neural_frame_into(
        &mut self,
        frame: &[i16],
        probability: f32,
        out: &mut Vec<VadSignal>,
    ) {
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
            return;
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
        self.energy.feed_classified_into(frame, Some(voiced), out);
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
        if let Some(smart_turn) = &mut self.smart_turn {
            smart_turn.push_pcm16(samples_16k);
        }

        if self.silero.is_some() {
            self.silero_pending.extend_from_slice(samples_16k);
            let mut signals = Vec::new();
            let mut pending = std::mem::take(&mut self.silero_pending);
            let mut pos = self.silero_pending_pos;
            while let Some(silero) = self.silero.as_mut() {
                let frame_len = silero.frame_samples();
                if frame_len == 0 {
                    break;
                }
                let Some(end) = pos.checked_add(frame_len) else {
                    break;
                };
                let Some(frame) = pending.get(pos..end) else {
                    break;
                };
                let score = silero.speech_probability(frame);
                // A failed inference is not evidence of speech. In particular,
                // a loud transient must not override a silent neural result.
                self.feed_neural_frame_into(frame, score.unwrap_or(f32::NAN), &mut signals);
                pos = end;
            }
            if pos >= pending.len() {
                pending.clear();
                pos = 0;
            } else if pos >= PENDING_COMPACT_THRESHOLD {
                pending.drain(..pos);
                pos = 0;
            }
            self.silero_pending = pending;
            self.silero_pending_pos = pos;
            return signals;
        }

        self.earshot_pending.extend_from_slice(samples_16k);
        let mut pos = self.earshot_pending_pos;
        while let Some(end) = pos.checked_add(EARSHOT_FRAME_SAMPLES) {
            let Some(frame) = self.earshot_pending.get(pos..end) else {
                break;
            };
            let (_voice, prob) = self.earshot.predict_frame(frame);
            self.last_neural_prob = prob;
            pos = end;
        }
        if pos >= self.earshot_pending.len() {
            self.earshot_pending.clear();
            pos = 0;
        } else if pos >= PENDING_COMPACT_THRESHOLD {
            self.earshot_pending.drain(..pos);
            pos = 0;
        }
        self.earshot_pending_pos = pos;

        self.energy.feed(samples_16k)
    }

    pub fn reset(&mut self) {
        self.energy.reset();
        self.earshot.reset();
        if let Some(ref mut s) = self.silero {
            s.reset();
        }
        if let Some(ref mut st) = self.smart_turn {
            st.reset();
        }
        self.earshot_pending.clear();
        self.earshot_pending_pos = 0;
        self.silero_pending.clear();
        self.silero_pending_pos = 0;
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
    fn settled_audio_cannot_drop_a_word_after_a_mid_sentence_pause() {
        let mut vad = HybridVoiceDetector::for_commands();
        for _ in 0..12 {
            vad.feed(&[6000; 320]);
        }
        for _ in 0..20 {
            vad.feed(&[0; 320]);
        }
        let partial = vad.settled_audio().unwrap().to_vec();
        for _ in 0..6 {
            vad.feed(&[4000; 320]);
        }
        assert!(vad.settled_audio().is_none());
        for _ in 0..22 {
            vad.feed(&[0; 320]);
        }
        let final_audio = vad.settled_audio().unwrap().to_vec();
        assert!(final_audio.len() > partial.len() && final_audio.contains(&4000));
        let mut finished = Vec::new();
        for _ in 0..40 {
            for event in vad.feed(&[0; 320]) {
                if let VadSignal::SpeechEnd { pcm } = event {
                    finished.push(pcm);
                }
            }
        }
        assert_eq!(finished, [final_audio]);
        assert!(vad.settled_audio().is_none());
    }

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

    #[test]
    fn set_trailing_pad_ms_trims_hangover_silence_and_preserves_tail_and_default_none() {
        // (a) Hybrid feed path with hangover_ms = 1,450 and trailing_pad_ms = Some(350).
        let mut trimmed = HybridVoiceDetector::new(16_000);
        trimmed.set_hangover_ms(1_450, 2_000);
        trimmed.set_trailing_pad_ms(Some(350));

        let speech = vec![7_500i16; 320]; // 20 ms speech
        let final_speech = vec![9_500i16; 320]; // 20 ms marked word end
        let quiet_tail = vec![42i16; 320]; // ~-58 dBFS quiet consonant tail
        let silence = vec![0i16; 320]; // 20 ms dead silence

        for _ in 0..10 {
            assert!(trimmed.feed(&silence).is_empty());
        }
        for _ in 0..49 {
            let _ = trimmed.feed(&speech);
        }
        let _ = trimmed.feed(&final_speech);
        assert!(trimmed.is_active());

        let mut trimmed_pcm = None;
        for i in 0..75 {
            let chunk = if i < 15 { &quiet_tail } else { &silence };
            for sig in trimmed.feed(chunk) {
                if let VadSignal::SpeechEnd { pcm } = sig {
                    trimmed_pcm = Some(pcm);
                }
            }
        }
        let trimmed_pcm = trimmed_pcm.expect("SpeechEnd should fire after 1,450 ms hangover");
        let preroll_samples = 5 * 320; // 100 ms pre-speech preroll
        let speech_samples = 50 * 320; // 1,000 ms speech
        let pad_samples = 350 * 16; // 350 ms trailing pad (5,600 samples)
        assert_eq!(
            trimmed_pcm.len(),
            preroll_samples + speech_samples + pad_samples
        );
        let last_voiced_end = preroll_samples + speech_samples;
        assert_eq!(
            &trimmed_pcm[last_voiced_end - 320..last_voiced_end],
            final_speech.as_slice()
        );
        assert!(
            trimmed_pcm[last_voiced_end..last_voiced_end + 15 * 320]
                .iter()
                .all(|&s| s == 42)
        );

        // (a2) Neural 30 ms frame path (Silero timing) with hangover_ms = 1,450 and trailing_pad_ms = Some(350).
        let mut neural = HybridVoiceDetector::new(16_000);
        neural.set_hangover_ms(1_450, 2_000);
        neural.set_trailing_pad_ms(Some(350));

        let n_speech = [7_500i16; 480];
        let n_final = [9_500i16; 480];
        let n_tail = [42i16; 480];
        let n_silence = [0i16; 480];

        for _ in 0..10 {
            assert!(neural.feed_neural_frame(&n_silence, 0.05).is_empty());
        }
        for _ in 0..33 {
            let _ = neural.feed_neural_frame(&n_speech, 0.9);
        }
        let _ = neural.feed_neural_frame(&n_final, 0.9);
        assert!(neural.is_active());

        let mut neural_pcm = None;
        for i in 0..50 {
            let frame = if i < 10 { &n_tail } else { &n_silence };
            for sig in neural.feed_neural_frame(frame, 0.05) {
                if let VadSignal::SpeechEnd { pcm } = sig {
                    neural_pcm = Some(pcm);
                }
            }
        }
        let neural_pcm = neural_pcm.expect("neural SpeechEnd should fire at 1,470 ms silence");
        let n_preroll = 7 * 480; // 210 ms pre-speech preroll before 3 * 30 ms onset
        let n_speech_samples = 34 * 480; // 1,020 ms voiced speech
        let n_untrimmed = n_preroll + n_speech_samples + 49 * 480;
        assert_eq!(neural_pcm.len(), n_preroll + n_speech_samples + pad_samples);
        assert!(n_untrimmed - neural_pcm.len() > 16_000);
        let n_last_voiced = n_preroll + n_speech_samples;
        assert_eq!(
            &neural_pcm[n_last_voiced - 480..n_last_voiced],
            n_final.as_slice()
        );
        assert!(
            neural_pcm[n_last_voiced..n_last_voiced + 10 * 480]
                .iter()
                .all(|&s| s == 42)
        );

        // (b) Default trailing_pad_ms = None preserves full untrimmed hangover audio.
        let mut untrimmed = HybridVoiceDetector::new(16_000);
        untrimmed.set_hangover_ms(1_450, 2_000);
        let end_marker = vec![7i16; 320];

        for _ in 0..10 {
            assert!(untrimmed.feed(&silence).is_empty());
        }
        for _ in 0..50 {
            let _ = untrimmed.feed(&speech);
        }
        let mut full_pcm = None;
        for i in 0..75 {
            let chunk = if i == 72 { &end_marker } else { &silence };
            for sig in untrimmed.feed(chunk) {
                if let VadSignal::SpeechEnd { pcm } = sig {
                    full_pcm = Some(pcm);
                }
            }
        }
        let full_pcm = full_pcm.expect("default SpeechEnd should fire at 1,460 ms silence");
        assert_eq!(full_pcm.len(), preroll_samples + speech_samples + 73 * 320);
        assert!(full_pcm.ends_with(&end_marker));
        assert!(full_pcm.len() - trimmed_pcm.len() > 16_000);
    }

    #[test]
    fn feed_reuses_pending_buffer_without_reallocating() {
        let mut detector = HybridVoiceDetector::new(16_000);
        let initial_cap = detector.earshot_pending.capacity();
        let initial_ptr = detector.earshot_pending.as_ptr();

        // Standard 20 ms (320-sample) chunks.
        let chunk_320 = vec![0i16; 320];
        for _ in 0..200 {
            let _ = detector.feed(&chunk_320);
        }
        assert_eq!(detector.earshot_pending.capacity(), initial_cap);
        assert_eq!(detector.earshot_pending.as_ptr(), initial_ptr);
        assert!(detector.earshot_pending.is_empty());
        assert_eq!(detector.earshot_pending_pos, 0);

        // Non-dividing 300-sample chunks exercise read-cursor compaction without reallocating.
        let chunk_300 = vec![0i16; 300];
        for _ in 0..200 {
            let _ = detector.feed(&chunk_300);
        }
        assert_eq!(detector.earshot_pending.capacity(), initial_cap);
        assert_eq!(detector.earshot_pending.as_ptr(), initial_ptr);
        assert!(detector.earshot_pending.len() < EARSHOT_FRAME_SAMPLES + PENDING_COMPACT_THRESHOLD);
    }

    #[test]
    fn hybrid_detector_feeds_attached_smart_turn_and_classifies_completion() {
        let mut detector = HybridVoiceDetector::new(16_000);
        assert!(detector.evaluate_smart_turn().is_none());
        detector.attach_smart_turn(SmartTurnDetector::default());

        // Feed 600 ms of voiced speech followed by 900 ms of trailing silence.
        let speech_chunk: Vec<i16> = (0..320)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                ((2.0 * std::f32::consts::PI * 220.0 * t).sin() * 9_000.0) as i16
            })
            .collect();
        let silence_chunk = vec![0i16; 320];
        for _ in 0..30 {
            let _ = detector.feed(&speech_chunk);
        }
        for _ in 0..45 {
            let _ = detector.feed(&silence_chunk);
        }

        let decision = detector
            .evaluate_smart_turn()
            .expect("attached SmartTurnDetector should produce a decision");
        assert!(decision.probability.is_finite());
        assert!(decision.is_complete);
        assert!(decision.features.trailing_silence_ms >= 800);

        detector.reset();
        assert!(detector.smart_turn().unwrap().window().is_empty());
    }
}
