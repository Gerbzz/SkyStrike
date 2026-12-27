use std::collections::VecDeque;

/// Default shortcut endpoint silence pause (`260 ms`) matching OpenSky speculative voice shortcuts.
pub const SHORTCUT_PAUSE_MS: u32 = 260;
/// Early-STT firing point inside the `260 ms` shortcut pause (`120 ms` into silence).
pub const EARLY_STT_TRIGGER_MS: u32 = 120;
/// Rolling mid-speech partial-utterance intent trigger interval (`1.0 s` = `1,000 ms`).
pub const PARTIAL_INTENT_INTERVAL_MS: u32 = 1000;
/// General AI turn silence hangover (`500 ms`) preventing mid-sentence cutoffs.
pub const GENERAL_HANGOVER_MS: u32 = 500;
/// Steady room noise escape timeout (`750 ms`).
pub const NOISE_ESCAPE_MS: u32 = 750;

/// Events emitted by [`AdaptiveEnergyVad`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadSignal {
    SpeechStart,
    /// Triggered `120 ms` into a pause (`260 ms` shortcut path) to overlap local STT with VAD wait.
    EarlySttTrigger {
        pcm_so_far: Vec<i16>,
    },
    /// Triggered every `1.0 s` during sustained speech for mid-utterance intent planning.
    PartialIntentTrigger {
        pcm_so_far: Vec<i16>,
        elapsed_ms: u32,
    },
    /// Triggered at `260 ms` silence when caller operates in shortcut-pause mode.
    ShortcutPauseReached {
        pcm: Vec<i16>,
    },
    /// Full utterance ended (`500 ms` hangover, steady noise escape, or max duration).
    SpeechEnd {
        pcm: Vec<i16>,
    },
}

/// Computes normalized RMS energy and dBFS of a mono PCM16 chunk.
pub fn chunk_rms_dbfs(samples: &[i16]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, -120.0);
    }
    let acc: f64 = samples
        .iter()
        .map(|&s| {
            let f = f64::from(s) / 32768.0;
            f * f
        })
        .sum();
    let mean = acc / (samples.len() as f64);
    if mean <= 0.0 {
        return (0.0, -120.0);
    }
    let rms = mean.sqrt() as f32;
    let db = (20.0 * (rms as f64).log10()) as f32;
    (rms, db)
}

/// Adaptive energy VAD combining:
/// - Adaptive room noise floor tracking (`margin_db = 12 dB`, `min_db = -45 dBFS`)
/// - `90 ms` speech onset + pre-roll buffer
/// - `120 ms` speculative early-STT trigger & `260 ms` shortcut pause signal
/// - `1.0 s` rolling partial-utterance intent trigger
/// - `500 ms` general hangover & `750 ms` steady-noise escape
#[derive(Debug, Clone)]
pub struct AdaptiveEnergyVad {
    pub sample_rate_hz: u32,
    pub margin_db: f32,
    pub min_db: f32,
    pub start_ms: u32,
    pub early_stt_ms: u32,
    pub shortcut_pause_ms: u32,
    pub hangover_ms: u32,
    pub partial_intent_ms: u32,
    pub noise_escape_ms: u32,
    pub max_utterance_ms: u32,

    noise_db: f32,
    active: bool,
    voiced_ms: u32,
    silent_ms: u32,
    active_elapsed_ms: u32,
    next_partial_ms: u32,
    early_stt_fired: bool,
    shortcut_fired: bool,
    peak_db: f32,
    steady_ms: u32,
    steady_lo: f32,
    steady_hi: f32,
    preroll: VecDeque<Vec<i16>>,
    utterance: Vec<i16>,
}

impl AdaptiveEnergyVad {
    pub fn new(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.max(8000),
            margin_db: 12.0,
            min_db: -45.0,
            start_ms: 90,
            early_stt_ms: EARLY_STT_TRIGGER_MS,
            shortcut_pause_ms: SHORTCUT_PAUSE_MS,
            hangover_ms: GENERAL_HANGOVER_MS,
            partial_intent_ms: PARTIAL_INTENT_INTERVAL_MS,
            noise_escape_ms: NOISE_ESCAPE_MS,
            max_utterance_ms: 20_000,
            noise_db: -60.0,
            active: false,
            voiced_ms: 0,
            silent_ms: 0,
            active_elapsed_ms: 0,
            next_partial_ms: PARTIAL_INTENT_INTERVAL_MS,
            early_stt_fired: false,
            shortcut_fired: false,
            peak_db: -120.0,
            steady_ms: 0,
            steady_lo: 0.0,
            steady_hi: 0.0,
            preroll: VecDeque::with_capacity(12),
            utterance: Vec::new(),
        }
    }

    pub fn noise_floor_db(&self) -> f32 {
        self.noise_db
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Feeds one 20 ms mono PCM16 chunk and returns all triggered VAD signals.
    pub fn feed(&mut self, samples: &[i16]) -> Vec<VadSignal> {
        self.feed_classified(samples, None)
    }

    /// Reuse the audio pre-roll, pause triggers and hangover for neural
    /// frames without second-guessing Silero using input amplitude.
    pub(crate) fn feed_classified(
        &mut self,
        samples: &[i16],
        neural: Option<bool>,
    ) -> Vec<VadSignal> {
        if samples.is_empty() {
            return Vec::new();
        }
        let chunk_ms =
            (((samples.len() as u64) * 1000) / (self.sample_rate_hz as u64)).max(1) as u32;
        let (_rms, db) = chunk_rms_dbfs(samples);
        let threshold_db = self.min_db.max(self.noise_db + self.margin_db);
        let voiced = neural.unwrap_or(db > threshold_db);

        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        let mut out = Vec::new();
        if !self.active {
            if self.preroll.len() >= 10 {
                self.preroll.pop_front();
            }
            self.preroll.push_back(samples.to_vec());
            if voiced {
                self.voiced_ms = self.voiced_ms.saturating_add(chunk_ms);
                self.peak_db = self.peak_db.max(db);
            } else {
                self.voiced_ms = 0;
                self.peak_db = -120.0;
            }
            if self.voiced_ms >= self.start_ms {
                self.active = true;
                self.silent_ms = 0;
                self.active_elapsed_ms = self.voiced_ms;
                self.next_partial_ms = self.partial_intent_ms;
                self.early_stt_fired = false;
                self.shortcut_fired = false;
                self.steady_ms = 0;
                self.utterance.clear();
                for chunk in &self.preroll {
                    self.utterance.extend_from_slice(chunk);
                }
                out.push(VadSignal::SpeechStart);
            }
            return out;
        }

        self.utterance.extend_from_slice(samples);
        self.active_elapsed_ms = self.active_elapsed_ms.saturating_add(chunk_ms);

        if voiced {
            self.peak_db = self.peak_db.max(db);
            self.silent_ms = 0;
            self.early_stt_fired = false;
            self.shortcut_fired = false;

            // Track steady lower-level noise after loud speech.
            if neural.is_none() && db <= self.peak_db - 10.0 {
                if self.steady_ms > 0 {
                    let lo = self.steady_lo.min(db);
                    let hi = self.steady_hi.max(db);
                    if hi - lo <= 6.0 {
                        self.steady_lo = lo;
                        self.steady_hi = hi;
                        self.steady_ms = self.steady_ms.saturating_add(chunk_ms);
                    } else {
                        self.steady_lo = db;
                        self.steady_hi = db;
                        self.steady_ms = chunk_ms;
                    }
                } else {
                    self.steady_lo = db;
                    self.steady_hi = db;
                    self.steady_ms = chunk_ms;
                }
            } else {
                self.steady_ms = 0;
            }
        } else {
            self.silent_ms = self.silent_ms.saturating_add(chunk_ms);
        }

        if !voiced && !self.early_stt_fired && self.silent_ms >= self.early_stt_ms {
            self.early_stt_fired = true;
            out.push(VadSignal::EarlySttTrigger {
                pcm_so_far: self.utterance.clone(),
            });
        }

        if !voiced && !self.shortcut_fired && self.silent_ms >= self.shortcut_pause_ms {
            self.shortcut_fired = true;
            out.push(VadSignal::ShortcutPauseReached {
                pcm: self.utterance.clone(),
            });
        }

        if self.active_elapsed_ms >= self.next_partial_ms {
            self.next_partial_ms = self.next_partial_ms.saturating_add(self.partial_intent_ms);
            out.push(VadSignal::PartialIntentTrigger {
                pcm_so_far: self.utterance.clone(),
                elapsed_ms: self.active_elapsed_ms,
            });
        }

        let escaped = self.noise_escape_ms > 0 && self.steady_ms >= self.noise_escape_ms;
        if escaped {
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        if self.silent_ms >= self.hangover_ms
            || escaped
            || self.active_elapsed_ms >= self.max_utterance_ms
        {
            let pcm = std::mem::take(&mut self.utterance);
            self.reset();
            out.push(VadSignal::SpeechEnd { pcm });
        }

        out
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.voiced_ms = 0;
        self.silent_ms = 0;
        self.active_elapsed_ms = 0;
        self.next_partial_ms = self.partial_intent_ms;
        self.early_stt_fired = false;
        self.shortcut_fired = false;
        self.peak_db = -120.0;
        self.steady_ms = 0;
        self.preroll.clear();
        self.utterance.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_early_stt_120ms_shortcut_260ms_partial_1s_and_hangover_500ms() {
        let mut vad = AdaptiveEnergyVad::new(16_000);
        let speech_chunk = vec![8_000i16; 320]; // 20 ms loud speech
        let silent_chunk = vec![0i16; 320]; // 20 ms silence

        let mut saw_start = false;
        let mut saw_partial = false;
        let mut saw_early = false;
        let mut saw_shortcut = false;
        let mut saw_end = false;

        // 1,100 ms of speech (55 * 20 ms chunks) -> SpeechStart + 1.0s PartialIntentTrigger.
        for _ in 0..55 {
            for sig in vad.feed(&speech_chunk) {
                match sig {
                    VadSignal::SpeechStart => saw_start = true,
                    VadSignal::PartialIntentTrigger { .. } => saw_partial = true,
                    _ => {}
                }
            }
        }
        assert!(saw_start);
        assert!(saw_partial);

        // 500 ms of silence (25 * 20 ms chunks) -> 120ms EarlySTT -> 260ms Shortcut -> 500ms End.
        for _ in 0..25 {
            for sig in vad.feed(&silent_chunk) {
                match sig {
                    VadSignal::EarlySttTrigger { .. } => saw_early = true,
                    VadSignal::ShortcutPauseReached { .. } => saw_shortcut = true,
                    VadSignal::SpeechEnd { .. } => saw_end = true,
                    _ => {}
                }
            }
        }
        assert!(saw_early);
        assert!(saw_shortcut);
        assert!(saw_end);
        assert!(!vad.is_active());
    }
}
