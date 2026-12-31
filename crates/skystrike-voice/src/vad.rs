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
    /// Optional trailing audio pad (in milliseconds) retained after the last voiced sample when
    /// `SpeechEnd` fires due to silence hangover (`silent_ms >= hangover_ms`).
    ///
    /// Defaults to `None` (no trimming) to preserve full hangover audio; setting e.g. `Some(350)`
    /// with a `1,450 ms` hangover keeps trailing unvoiced consonants while stripping >1 s of dead
    /// room silence before STT.
    pub trailing_pad_ms: Option<u32>,
    pub partial_intent_ms: u32,
    pub noise_escape_ms: u32,
    pub max_utterance_ms: u32,

    noise_db: f32,
    active: bool,
    voiced_ms: u32,
    silent_ms: u32,
    pub(crate) continuation_pause: bool,
    active_elapsed_ms: u32,
    next_partial_ms: u32,
    early_stt_fired: bool,
    shortcut_fired: bool,
    peak_db: f32,
    steady_ms: u32,
    steady_lo: f32,
    steady_hi: f32,
    pub(crate) preroll_ms: Option<u32>,
    preroll: VecDeque<Vec<i16>>,
    utterance: Vec<i16>,
    last_voiced_len: usize,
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
            trailing_pad_ms: None,
            partial_intent_ms: PARTIAL_INTENT_INTERVAL_MS,
            noise_escape_ms: NOISE_ESCAPE_MS,
            max_utterance_ms: 20_000,
            noise_db: -60.0,
            active: false,
            voiced_ms: 0,
            silent_ms: 0,
            continuation_pause: false,
            active_elapsed_ms: 0,
            next_partial_ms: PARTIAL_INTENT_INTERVAL_MS,
            early_stt_fired: false,
            shortcut_fired: false,
            peak_db: -120.0,
            steady_ms: 0,
            steady_lo: 0.0,
            steady_hi: 0.0,
            preroll_ms: None,
            preroll: VecDeque::with_capacity(12),
            utterance: Vec::new(),
            last_voiced_len: 0,
        }
    }

    /// Once the entire trailing pad is buffered, these are exactly the samples
    /// SpeechEnd will return unless speech resumes. Additional speech always
    /// increases the end index, even when its duration is just one frame.
    pub(crate) fn settled_audio(&self) -> Option<&[i16]> {
        let pad = self.trailing_pad_ms? as usize * self.sample_rate_hz as usize / 1000;
        let end = self.last_voiced_len.checked_add(pad)?;
        if !self.active || self.silent_ms == 0 || self.utterance.len() < end {
            return None;
        }
        self.utterance.get(..end)
    }

    pub fn noise_floor_db(&self) -> f32 {
        self.noise_db
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Feeds one 20 ms mono PCM16 chunk and returns all triggered VAD signals.
    pub fn feed(&mut self, samples: &[i16]) -> Vec<VadSignal> {
        let mut out = Vec::new();
        self.feed_classified_into(samples, None, &mut out);
        out
    }

    /// Reuse the audio pre-roll, pause triggers and hangover for neural
    /// frames without second-guessing Silero using input amplitude.
    pub(crate) fn feed_classified_into(
        &mut self,
        samples: &[i16],
        neural: Option<bool>,
        out: &mut Vec<VadSignal>,
    ) {
        if samples.is_empty() {
            return;
        }
        let chunk_ms =
            (((samples.len() as u64) * 1000) / (self.sample_rate_hz as u64)).max(1) as u32;
        let db = if neural.is_some() {
            -120.0
        } else {
            chunk_rms_dbfs(samples).1
        };
        let threshold_db = self.min_db.max(self.noise_db + self.margin_db);
        let voiced = neural.unwrap_or(db > threshold_db);

        if !voiced && !self.active && neural.is_none() {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        if !self.active {
            // Capture callbacks vary in size. Bound pre-roll by duration, not callback count.
            let mut slot = if self.preroll_ms.is_none() && self.preroll.len() >= 10 {
                let mut reused = self.preroll.pop_front().unwrap_or_default();
                reused.clear();
                reused
            } else {
                Vec::with_capacity(samples.len())
            };
            slot.extend_from_slice(samples);
            self.preroll.push_back(slot);
            if let Some(ms) = self.preroll_ms {
                let budget = (self.sample_rate_hz as usize * ms as usize) / 1000;
                let mut buffered: usize = self.preroll.iter().map(Vec::len).sum();
                while let Some(first) = self.preroll.front() {
                    if buffered - first.len() < budget {
                        break;
                    }
                    buffered -= first.len();
                    self.preroll.pop_front();
                }
            }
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
                self.continuation_pause = false;
                self.active_elapsed_ms = self.voiced_ms;
                self.next_partial_ms = self.partial_intent_ms;
                self.early_stt_fired = false;
                self.shortcut_fired = false;
                self.steady_ms = 0;
                self.utterance.clear();
                let preroll_samples: usize = self.preroll.iter().map(Vec::len).sum();
                self.utterance.reserve(preroll_samples);
                for chunk in &self.preroll {
                    self.utterance.extend_from_slice(chunk);
                }
                self.last_voiced_len = self.utterance.len();
                out.push(VadSignal::SpeechStart);
            }
            return;
        }

        self.utterance.extend_from_slice(samples);
        self.active_elapsed_ms = self.active_elapsed_ms.saturating_add(chunk_ms);

        if voiced {
            self.last_voiced_len = self.utterance.len();
            self.peak_db = self.peak_db.max(db);
            self.silent_ms = 0;
            self.continuation_pause = false;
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

        let escaped = self.noise_escape_ms > 0 && self.steady_ms >= self.noise_escape_ms;
        // Hold only a single unfinished clause. The next voiced frame
        // restores normal latency, even if a continuation was requested twice.
        let hangover = if self.continuation_pause {
            self.hangover_ms.max(2_000)
        } else {
            self.hangover_ms
        };
        let hangover_expired = self.silent_ms >= hangover;
        let will_end =
            hangover_expired || escaped || self.active_elapsed_ms >= self.max_utterance_ms;

        if !will_end {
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
        }

        if escaped {
            self.noise_db = self.noise_db.max(self.steady_hi);
        }

        if will_end {
            let mut pcm = std::mem::take(&mut self.utterance);
            if hangover_expired && let Some(pad_ms) = self.trailing_pad_ms {
                let pad_samples =
                    usize::try_from((u64::from(pad_ms) * u64::from(self.sample_rate_hz)) / 1000)
                        .unwrap_or(usize::MAX);
                let keep = self
                    .last_voiced_len
                    .saturating_add(pad_samples)
                    .min(pcm.len());
                pcm.truncate(keep);
            }
            self.reset();
            out.push(VadSignal::SpeechEnd { pcm });
        }
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.voiced_ms = 0;
        self.silent_ms = 0;
        self.continuation_pause = false;
        self.active_elapsed_ms = 0;
        self.next_partial_ms = self.partial_intent_ms;
        self.early_stt_fired = false;
        self.shortcut_fired = false;
        self.peak_db = -120.0;
        self.steady_ms = 0;
        self.preroll.clear();
        self.utterance.clear();
        self.last_voiced_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfinished_pause_is_bounded_and_does_not_delay_the_next_endpoint() {
        for resume in [true, false] {
            let mut vad = AdaptiveEnergyVad::new(16000);
            vad.hangover_ms = 1050;
            for _ in 0..20 {
                vad.feed(&[8000; 320]);
            }
            vad.continuation_pause = true;
            for _ in 0..75 {
                vad.feed(&[0; 320]);
            }
            assert!(vad.is_active());
            if resume {
                for _ in 0..7 {
                    vad.feed(&[8000; 320]);
                }
                assert!(!vad.continuation_pause);
                for _ in 0..53 {
                    vad.feed(&[0; 320]);
                }
            } else {
                for _ in 0..25 {
                    vad.feed(&[0; 320]);
                }
            }
            assert!(!vad.is_active() && !vad.continuation_pause);
        }
    }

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

    #[test]
    fn trailing_pad_trims_hangover_dead_air_while_preserving_speech_tail() {
        let mut vad = AdaptiveEnergyVad::new(16_000);
        vad.hangover_ms = 1_450;
        vad.noise_escape_ms = 2_000;
        vad.trailing_pad_ms = Some(350);

        let speech_chunk = vec![8_000i16; 320]; // 20 ms voiced speech
        let final_speech_chunk = vec![9_500i16; 320]; // 20 ms marked final voiced chunk
        let quiet_tail_chunk = vec![42i16; 320]; // ~-58 dBFS unvoiced consonant tail
        let silent_chunk = vec![0i16; 320]; // 20 ms dead silence

        // Populate pre-roll with 200 ms of pre-speech silence (100 ms remains before 100 ms onset).
        for _ in 0..10 {
            assert!(vad.feed(&silent_chunk).is_empty());
        }

        // Feed 1.0 s of speech (50 * 20 ms = 16,000 samples).
        for _ in 0..49 {
            let _ = vad.feed(&speech_chunk);
        }
        let _ = vad.feed(&final_speech_chunk);
        assert!(vad.is_active());

        // Feed 300 ms quiet consonant tail + 1,200 ms dead room silence (1.5 s total).
        let mut ended_pcm = None;
        for i in 0..75 {
            let chunk = if i < 15 {
                &quiet_tail_chunk
            } else {
                &silent_chunk
            };
            for sig in vad.feed(chunk) {
                if let VadSignal::SpeechEnd { pcm } = sig {
                    ended_pcm = Some(pcm);
                }
            }
        }

        let pcm = ended_pcm.expect("SpeechEnd should fire after 1,450 ms hangover");
        let preroll_samples = 5 * 320; // 100 ms pre-speech preroll
        let speech_samples = 50 * 320; // 1,000 ms speech
        let pad_samples = 350 * 16; // 350 ms trailing pad (5,600 samples)
        let untrimmed_samples = preroll_samples + speech_samples + 73 * 320; // 1,460 ms hangover

        assert_eq!(pcm.len(), preroll_samples + speech_samples + pad_samples);
        assert!(
            untrimmed_samples - pcm.len() > 16_000,
            "expected >1 s of dead air stripped, dropped {} samples",
            untrimmed_samples - pcm.len()
        );
        // Full voiced speech tail is intact.
        let last_voiced_end = preroll_samples + speech_samples;
        assert_eq!(
            &pcm[last_voiced_end - 320..last_voiced_end],
            final_speech_chunk.as_slice()
        );
        // Full 300 ms quiet consonant tail after last voiced frame is intact.
        assert!(
            pcm[last_voiced_end..last_voiced_end + 15 * 320]
                .iter()
                .all(|&s| s == 42)
        );
        assert!(!vad.is_active());
    }

    #[test]
    fn skips_redundant_clones_when_speech_end_fires_same_chunk_and_preserves_noise_floor_with_neural()
     {
        let mut vad = AdaptiveEnergyVad::new(16_000);
        vad.early_stt_ms = 20;
        vad.shortcut_pause_ms = 20;
        vad.hangover_ms = 20;
        vad.partial_intent_ms = 110;
        let speech = vec![8_000i16; 320];
        let silence = vec![0i16; 320];

        for _ in 0..5 {
            let _ = vad.feed(&speech);
        }
        assert!(vad.is_active());

        // Single 20 ms silence hits early_stt, shortcut_pause, partial_intent, AND hangover_ms at once.
        let sigs = vad.feed(&silence);
        assert_eq!(sigs.len(), 1);
        assert!(matches!(sigs[0], VadSignal::SpeechEnd { .. }));

        // Neural classification must not corrupt noise_floor_db with a sentinel -120 dB value.
        let mut nvad = AdaptiveEnergyVad::new(16_000);
        let initial_noise = nvad.noise_floor_db();
        let mut out = Vec::new();
        nvad.feed_classified_into(&speech, Some(false), &mut out);
        assert_eq!(nvad.noise_floor_db(), initial_noise);
    }

    #[test]
    fn default_trailing_pad_none_preserves_full_hangover_pcm() {
        let mut vad = AdaptiveEnergyVad::new(16_000);
        assert_eq!(vad.trailing_pad_ms, None);
        vad.hangover_ms = 1_450;
        vad.noise_escape_ms = 2_000;

        let speech_chunk = vec![8_000i16; 320];
        let silent_chunk = vec![0i16; 320];
        let hangover_end_marker = vec![7i16; 320]; // ~-73 dBFS, below silence threshold

        for _ in 0..10 {
            assert!(vad.feed(&silent_chunk).is_empty());
        }
        for _ in 0..50 {
            let _ = vad.feed(&speech_chunk);
        }
        assert!(vad.is_active());

        let mut ended_pcm = None;
        for i in 0..75 {
            let chunk = if i == 72 {
                &hangover_end_marker
            } else {
                &silent_chunk
            };
            for sig in vad.feed(chunk) {
                if let VadSignal::SpeechEnd { pcm } = sig {
                    ended_pcm = Some(pcm);
                }
            }
        }

        let pcm = ended_pcm.expect("SpeechEnd should fire at 1,460 ms silence");
        assert_eq!(pcm.len(), 5 * 320 + 50 * 320 + 73 * 320);
        assert!(pcm.ends_with(&hangover_end_marker));
        assert!(!vad.is_active());
    }
}
