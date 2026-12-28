//! Early transcription: start speech-to-text in the pause at the end of a
//! request, before the recording ends.
//!
//! People stop talking a few hundred milliseconds before they let go of the
//! talk keys (push to talk) and the VAD waits `hangover_ms` of silence before
//! it closes an utterance (continuous voice). Both waits used to come before
//! any transcription started. Here, once the speaker has been quiet for
//! `pause_ms`, what was said so far is transcribed at once. When the recording
//! then ends with nothing but quiet audio after that point, that transcript is
//! the answer, so the release or hangover no longer adds a whole transcription
//! to the wait. If the speaker talks again, the early transcript is thrown away
//! and the recording is transcribed in full as before.
//!
//! Talking again is judged more strictly than speech is found: once the pause
//! has started a run, any sound more than `after_margin_db` above the noise
//! floor, or above the level the full recording counts as sound
//! ([`SILENCE_DBFS`] + 3.0 dB), drops it. A quiet last word (`"... and close
//! it"`, said lower than the rest, over a fan) is below the voice threshold but
//! is still part of the request, so only quiet as low as the room keeps the
//! early transcript. The pause itself is timed on that same quiet.
//!
//! `stt_early` modes:
//! - `"auto"` (default): only for speech-to-text that stays on this computer
//!   (an on-device model or the loopback Whisper server), where a discarded
//!   early run costs nothing but CPU.
//! - `"on"`: enabled for any vendor (a cloud service may be called twice for
//!   one request).
//! - `"off"`: never enabled.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::task::JoinHandle;

/// Valid `stt_early` mode strings.
pub const MODES: [&str; 3] = ["auto", "on", "off"];

/// Analysis window duration in milliseconds (30 ms).
pub const WINDOW_MS: u32 = 30;

/// Digital / near-silence threshold in dBFS, matching Freefall's
/// `utterance.SILENCE_DBFS`.
pub const SILENCE_DBFS: f64 = -55.0;

/// Default quiet pause required after speech before launching an early run (ms).
pub const DEFAULT_PAUSE_MS: u32 = 250;

/// Default margin above the adaptive noise floor that counts as voice (dB).
pub const DEFAULT_MARGIN_DB: f64 = 12.0;

/// Default absolute floor for voice detection (dBFS).
pub const DEFAULT_MIN_DB: f64 = -45.0;

/// Default margin above the noise floor above which post-pause audio counts as
/// non-quiet sound and invalidates the early transcript (dB).
pub const DEFAULT_AFTER_MARGIN_DB: f64 = 6.0;

/// Default absolute floor for post-pause non-quiet sound (`SILENCE_DBFS + 3.0`).
pub const DEFAULT_AFTER_MIN_DB: f64 = SILENCE_DBFS + 3.0;

/// Default initial room noise floor estimate (dBFS).
pub const DEFAULT_NOISE_DB: f64 = -60.0;

/// Loopback Whisper server vendor prefix (`whisper-local` / `whisper-local:<model>`).
pub const LOCAL_VENDOR: &str = "whisper-local";

/// On-device ONNX speech-to-text specs that keep audio strictly local.
pub const LOCAL_MODELS: [&str; 4] = [
    "parakeet:v3",
    "canary:180m-flash",
    "whisper:small",
    "whisper:turbo",
];

/// Errors produced by early-transcription configuration or validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EarlyError {
    /// An unrecognised `stt_early` setting string was supplied.
    #[error("stt_early must be one of auto, on, off (got {0:?})")]
    InvalidMode(String),
}

/// Policy controlling whether speculative early transcription is active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EarlyMode {
    /// Enable only when speech-to-text runs locally on this machine.
    #[default]
    Auto,
    /// Enable for every STT vendor, including cloud endpoints.
    On,
    /// Never run early transcription.
    Off,
}

impl EarlyMode {
    /// Canonical lowercase representation (`"auto"`, `"on"`, or `"off"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for EarlyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EarlyMode {
    type Err = EarlyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        check_mode(Some(s))
    }
}

/// Normalize and validate an `stt_early` setting.
///
/// `None` or `Some("")` defaults to [`EarlyMode::Auto`]; any other string is
/// trimmed and ASCII-lowercased and must match `"auto"`, `"on"`, or `"off"`.
pub fn check_mode(value: Option<&str>) -> Result<EarlyMode, EarlyError> {
    let raw = match value {
        None | Some("") => return Ok(EarlyMode::Auto),
        Some(s) => s,
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(EarlyMode::Auto),
        "on" => Ok(EarlyMode::On),
        "off" => Ok(EarlyMode::Off),
        _ => Err(EarlyError::InvalidMode(raw.to_owned())),
    }
}

/// Return `true` when `stt_spec` keeps voice audio on this computer (either the
/// loopback `whisper-local` server or one of the on-device [`LOCAL_MODELS`]).
pub fn voice_stays_local(stt_spec: &str) -> bool {
    let vendor = stt_spec.split(':').next().unwrap_or("");
    vendor == LOCAL_VENDOR || LOCAL_MODELS.contains(&stt_spec)
}

/// Decide whether early transcription should be enabled for `stt_spec` and the
/// configured `stt_early` mode.
pub fn early_enabled(stt_spec: &str, stt_early: Option<&str>) -> Result<bool, EarlyError> {
    match check_mode(stt_early)? {
        EarlyMode::Off => Ok(false),
        EarlyMode::On => Ok(true),
        EarlyMode::Auto => Ok(voice_stays_local(stt_spec)),
    }
}

/// Compute the RMS energy of 16-bit signed little-endian mono PCM in dBFS.
///
/// Returns `-120.0` for empty or all-zero input. Trailing odd byte (if any) is
/// ignored, matching Freefall's `vad.rms_dbfs`.
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let samples = pcm.len() / 2;
    if samples == 0 {
        return -120.0;
    }
    let mut sum_sq = 0.0_f64;
    for pair in pcm.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes([pair[0], pair[1]]) as f64;
        sum_sq += sample * sample;
    }
    let mean_sq = sum_sq / (samples as f64);
    if mean_sq <= 0.0 {
        return -120.0;
    }
    20.0 * (mean_sq.sqrt() / 32768.0).log10()
}

/// Acoustic classification of a single PCM window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowLevel {
    /// Above the voice threshold (`max(min_db, noise_db + margin_db)`).
    Voice,
    /// Below voice, but louder than the quiet room floor
    /// (`max(after_min_db, noise_db + after_margin_db)`).
    Sound,
    /// At or below the quiet room threshold.
    Quiet,
}

/// Tuning parameters for [`EarlyTranscriber`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EarlyConfig {
    /// Sample rate in Hz of the incoming 16-bit mono PCM stream.
    pub rate: u32,
    /// Milliseconds of quiet after speech required to start an early run.
    pub pause_ms: u32,
    /// Decibels above the adaptive noise floor that count as voice.
    pub margin_db: f64,
    /// Absolute floor in dBFS for voice.
    pub min_db: f64,
    /// Decibels above the noise floor that still count as quiet after a pause.
    pub after_margin_db: f64,
    /// Absolute floor in dBFS for post-pause non-quiet sound.
    pub after_min_db: f64,
    /// Initial room noise floor estimate in dBFS.
    pub noise_db: f64,
}

impl Default for EarlyConfig {
    fn default() -> Self {
        Self {
            rate: 16_000,
            pause_ms: DEFAULT_PAUSE_MS,
            margin_db: DEFAULT_MARGIN_DB,
            min_db: DEFAULT_MIN_DB,
            after_margin_db: DEFAULT_AFTER_MARGIN_DB,
            after_min_db: DEFAULT_AFTER_MIN_DB,
            noise_db: DEFAULT_NOISE_DB,
        }
    }
}

impl EarlyConfig {
    /// Construct a default configuration for the given sample rate (Hz).
    pub fn with_rate(rate: u32) -> Self {
        Self {
            rate,
            ..Self::default()
        }
    }
}

/// Telemetry counters for an [`EarlyTranscriber`] lifecycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EarlyStats {
    /// Number of early transcriptions started.
    pub started: u64,
    /// Number of early transcripts returned and used as the final answer.
    pub used: u64,
    /// Number of early transcripts discarded because the speaker continued.
    pub discarded: u64,
    /// On the last use, how long the end of the recording still waited for the
    /// early transcription task to complete, in milliseconds.
    pub wait_ms: f64,
}

/// Boxed future returned by [`EarlySttBackend::transcribe`].
pub type SttFuture = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'static>>;

/// Minimal async speech-to-text backend interface consumed by
/// [`EarlyTranscriber`].
pub trait EarlySttBackend: Send + Sync + 'static {
    /// Backend identifier (e.g. `"whisper-local:whisper-1"`, `"parakeet:v3"`).
    fn name(&self) -> &str;

    /// Transcribe 16-bit signed little-endian mono PCM at `rate` Hz.
    fn transcribe(&self, pcm: Vec<u8>, rate: u32) -> SttFuture;
}

/// Watches one recording as PCM chunks arrive and speculatively transcribes it
/// during a post-speech pause.
///
/// Call [`feed`](Self::feed) (or [`feed_lazy`](Self::feed_lazy)) after
/// appending each incoming chunk to the full recording buffer. Call
/// [`take`](Self::take) when the recording ends: it returns `Some(transcript)`
/// when the early transcript covers everything that was said, or `None` when
/// the caller should transcribe the whole recording itself. Call
/// [`cancel`](Self::cancel) if the recording is aborted/discarded.
pub struct EarlyTranscriber {
    stt: Arc<dyn EarlySttBackend>,
    config: EarlyConfig,
    noise_db: f64,
    stats: EarlyStats,
    heard: bool,
    silent_samples: u64,
    snap_noise_db: Option<f64>,
    valid: bool,
    task: Option<JoinHandle<Result<String, String>>>,
    rest: Vec<u8>,
}

impl fmt::Debug for EarlyTranscriber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EarlyTranscriber")
            .field("stt", &self.stt.name())
            .field("config", &self.config)
            .field("noise_db", &self.noise_db)
            .field("stats", &self.stats)
            .field("heard", &self.heard)
            .field("silent_samples", &self.silent_samples)
            .field("snap_noise_db", &self.snap_noise_db)
            .field("valid", &self.valid)
            .field("has_task", &self.task.is_some())
            .field("rest_len", &self.rest.len())
            .finish()
    }
}

impl EarlyTranscriber {
    /// Create a new [`EarlyTranscriber`] with default thresholds for `rate` Hz.
    pub fn new(stt: Arc<dyn EarlySttBackend>, rate: u32) -> Self {
        Self::with_config(stt, EarlyConfig::with_rate(rate))
    }

    /// Create a new [`EarlyTranscriber`] seeded with a pre-learned room noise
    /// floor (for example, from an active VAD before an utterance opened).
    pub fn with_noise_db(stt: Arc<dyn EarlySttBackend>, rate: u32, noise_db: f64) -> Self {
        let mut config = EarlyConfig::with_rate(rate);
        config.noise_db = noise_db;
        Self::with_config(stt, config)
    }

    /// Create a new [`EarlyTranscriber`] with explicit tuning parameters.
    pub fn with_config(stt: Arc<dyn EarlySttBackend>, config: EarlyConfig) -> Self {
        let noise_db = config.noise_db;
        Self {
            stt,
            config,
            noise_db,
            stats: EarlyStats::default(),
            heard: false,
            silent_samples: 0,
            snap_noise_db: None,
            valid: false,
            task: None,
            rest: Vec::new(),
        }
    }

    /// Read-only access to the current telemetry counters.
    pub const fn stats(&self) -> &EarlyStats {
        &self.stats
    }

    /// Read-only access to the active configuration.
    pub const fn config(&self) -> &EarlyConfig {
        &self.config
    }

    /// Current adaptive room noise floor estimate in dBFS.
    pub const fn noise_db(&self) -> f64 {
        self.noise_db
    }

    /// Whether voice energy has been detected in this recording so far.
    pub const fn heard_voice(&self) -> bool {
        self.heard
    }

    /// Whether an early transcription snapshot is currently valid (no non-quiet
    /// audio has arrived since the snapshot was taken).
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Whether a speculative transcription task is currently attached.
    pub const fn has_task(&self) -> bool {
        self.task.is_some()
    }

    /// Whether the attached speculative transcription task has finished
    /// (returns `false` when no task has been started).
    pub fn is_task_finished(&self) -> bool {
        self.task.as_ref().is_some_and(|t| t.is_finished())
    }

    /// Byte length of one 30 ms PCM16 analysis window (always an even number >= 2).
    pub fn window_bytes(&self) -> usize {
        let samples = (u64::from(self.config.rate) * u64::from(WINDOW_MS) / 1000) as usize;
        (samples * 2).max(2)
    }

    /// Classify a PCM window as [`WindowLevel::Voice`], [`WindowLevel::Sound`],
    /// or [`WindowLevel::Quiet`] and update the adaptive room noise floor.
    fn classify_level(&mut self, window: &[u8]) -> WindowLevel {
        let db = rms_dbfs(window);
        if db
            > self
                .config
                .min_db
                .max(self.noise_db + self.config.margin_db)
        {
            return WindowLevel::Voice;
        }
        let sound = db
            > self
                .config
                .after_min_db
                .max(self.noise_db + self.config.after_margin_db);
        // Before any voice the floor follows the room freely (a fan that was
        // already on). After it, only quiet moves it.
        if !self.heard || !sound {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
            if let Some(snap_noise_db) = self.snap_noise_db {
                // A word that grows louder can lift the floor one quiet window
                // at a time. Keep the cap even after a discard so the rest of
                // the word cannot be mistaken for another pause.
                self.noise_db = self.noise_db.min(snap_noise_db);
            }
        }
        if sound {
            WindowLevel::Sound
        } else {
            WindowLevel::Quiet
        }
    }

    /// Feed a newly arrived PCM `chunk` alongside the full recording `audio` so
    /// far. `audio` is copied only if this call launches a new early run.
    ///
    /// Returns `true` if a new speculative transcription task was started.
    pub fn feed(&mut self, chunk: &[u8], audio: &[u8]) -> bool {
        self.feed_lazy(chunk, || audio.to_vec())
    }

    /// Like [`feed`](Self::feed), but obtains the full recording snapshot
    /// lazily via `audio_snapshot` only when an early run actually starts.
    ///
    /// Returns `true` if a new speculative transcription task was started.
    pub fn feed_lazy<F>(&mut self, chunk: &[u8], audio_snapshot: F) -> bool
    where
        F: FnOnce() -> Vec<u8>,
    {
        let mut data = Vec::with_capacity(self.rest.len() + chunk.len());
        data.extend_from_slice(&self.rest);
        data.extend_from_slice(chunk);

        let step = self.window_bytes();
        let whole = data.len() - (data.len() % step);
        self.rest.clear();
        self.rest.extend_from_slice(&data[whole..]);

        let step_samples = (step / 2) as u64;
        for window in data[..whole].chunks_exact(step) {
            let level = self.classify_level(window);
            if level == WindowLevel::Quiet || (level == WindowLevel::Sound && !self.heard) {
                self.silent_samples += step_samples;
                continue;
            }
            if level == WindowLevel::Voice {
                self.heard = true;
            }
            self.silent_samples = 0;
            if self.valid {
                // They went on talking, maybe softly: the early transcript is
                // incomplete.
                self.valid = false;
                self.stats.discarded += 1;
            }
        }

        let task_idle = self.task.as_ref().is_none_or(|t| t.is_finished());
        if self.heard
            && self.silent_samples.saturating_mul(1000)
                >= u64::from(self.config.pause_ms).saturating_mul(u64::from(self.config.rate))
            && !self.valid
            && task_idle
        {
            return self.start(audio_snapshot());
        }
        false
    }

    fn start(&mut self, pcm: Vec<u8>) -> bool {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            // No active Tokio runtime: the caller transcribes at the end as before.
            return false;
        };
        self.task = None;
        self.snap_noise_db = Some(self.noise_db);
        self.valid = true;
        self.stats.started += 1;
        let stt = Arc::clone(&self.stt);
        let rate = self.config.rate;
        self.task = Some(handle.spawn(async move { stt.transcribe(pcm, rate).await }));
        // The incomplete window carried so far is part of the snapshot: from
        // here on, only audio that arrives after it is judged against the run.
        self.rest.clear();
        true
    }

    /// Consume and return the early transcript when it covers everything that
    /// was said, or `None` when the caller should transcribe the full recording
    /// itself.
    ///
    /// Returns `None` also when the early run failed or produced blank text:
    /// the caller then transcribes the whole recording, which reports any error
    /// the usual way.
    pub async fn take(&mut self) -> Option<String> {
        let task = self.task.take();
        let valid = self.valid;
        self.valid = false;
        self.snap_noise_db = None;

        let task = task?;
        if !valid {
            // Superseded. Abort the speculative task and wait for teardown.
            task.abort();
            let _ = task.await;
            return None;
        }
        if !self.rest.is_empty() {
            let rest = std::mem::take(&mut self.rest);
            let level = self.classify_level(&rest);
            self.rest = rest;
            if level != WindowLevel::Quiet {
                // The recording ends with an incomplete window feed() never
                // judged. If it carries speech, the snapshot misses it: the
                // early transcript is dropped, and the caller transcribes
                // everything, unpadded.
                task.abort();
                let _ = task.await;
                self.stats.discarded += 1;
                return None;
            }
        }

        let t0 = Instant::now();
        let text = match task.await {
            Ok(Ok(text)) => text,
            Ok(Err(err)) => {
                tracing::debug!(
                    stt = self.stt.name(),
                    error = %err,
                    "early transcription failed; falling back to full recording"
                );
                return None;
            }
            Err(join_err) => {
                tracing::debug!(
                    stt = self.stt.name(),
                    error = %join_err,
                    "early transcription task cancelled or failed; falling back"
                );
                return None;
            }
        };
        if text.trim().is_empty() {
            return None;
        }
        self.stats.used += 1;
        self.stats.wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Some(text)
    }

    /// Drop any active early run (e.g. when the recording is cancelled/discarded).
    pub fn cancel(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
        self.valid = false;
        self.snap_noise_db = None;
    }
}

impl Drop for EarlyTranscriber {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::sync::Notify;

    const RATE: u32 = 24_000;

    /// A square wave at about -18 dBFS: speech to any energy check.
    fn voiced(ms: u32) -> Vec<u8> {
        let pairs = (RATE as usize * ms as usize) / 1000 / 2;
        let pattern: [u8; 4] = [0x00, 0x10, 0x00, 0xF0];
        let mut out = Vec::with_capacity(pairs * 4);
        for _ in 0..pairs {
            out.extend_from_slice(&pattern);
        }
        out
    }

    /// Digital silence of `ms` milliseconds.
    fn quiet(ms: u32) -> Vec<u8> {
        vec![0u8; (RATE as usize * ms as usize / 1000) * 2]
    }

    /// A sine wave whose RMS is `dbfs` (200 Hz gives whole periods in every 30 ms window).
    fn tone(ms: u32, dbfs: f64, hz: f64) -> Vec<u8> {
        let amp = 32768.0 * 10.0_f64.powf(dbfs / 20.0) * 2.0_f64.sqrt();
        let n = (RATE as usize * ms as usize) / 1000;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = (amp * (2.0 * PI * hz * (i as f64) / (RATE as f64)).sin()) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    struct CountingStt {
        text: String,
        delay: Duration,
        fail: bool,
        calls: Mutex<Vec<usize>>,
        started_notify: Option<Arc<Notify>>,
    }

    impl CountingStt {
        fn new(text: &str) -> Arc<Self> {
            Arc::new(Self {
                text: text.to_owned(),
                delay: Duration::ZERO,
                fail: false,
                calls: Mutex::new(Vec::new()),
                started_notify: None,
            })
        }

        fn with_delay(text: &str, delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                text: text.to_owned(),
                delay,
                fail: false,
                calls: Mutex::new(Vec::new()),
                started_notify: None,
            })
        }

        fn failing() -> Arc<Self> {
            Arc::new(Self {
                text: String::new(),
                delay: Duration::ZERO,
                fail: true,
                calls: Mutex::new(Vec::new()),
                started_notify: None,
            })
        }

        fn with_notify(text: &str, delay: Duration, notify: Arc<Notify>) -> Arc<Self> {
            Arc::new(Self {
                text: text.to_owned(),
                delay,
                fail: false,
                calls: Mutex::new(Vec::new()),
                started_notify: Some(notify),
            })
        }

        fn calls(&self) -> Vec<usize> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl EarlySttBackend for CountingStt {
        fn name(&self) -> &str {
            "fake:counting"
        }

        fn transcribe(&self, pcm: Vec<u8>, _rate: u32) -> SttFuture {
            self.calls.lock().unwrap().push(pcm.len());
            if let Some(notify) = &self.started_notify {
                notify.notify_one();
            }
            let delay = self.delay;
            let fail = self.fail;
            let text = self.text.clone();
            Box::pin(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if fail {
                    return Err("STT HTTP 500".to_owned());
                }
                Ok(text)
            })
        }
    }

    fn feed_all(early: &mut EarlyTranscriber, chunks: &[Vec<u8>]) -> Vec<u8> {
        let mut audio = Vec::new();
        let piece_len = (RATE as usize * 2) / 50; // 20 ms pieces
        for c in chunks {
            for piece in c.chunks(piece_len) {
                audio.extend_from_slice(piece);
                early.feed(piece, &audio);
            }
        }
        audio
    }

    #[test]
    fn rms_dbfs_matches_reference_levels() {
        assert_eq!(rms_dbfs(&[]), -120.0);
        assert_eq!(rms_dbfs(&[0x7F]), -120.0);
        assert_eq!(rms_dbfs(&quiet(30)), -120.0);
        let t = tone(30, -30.0, 200.0);
        assert!((rms_dbfs(&t) - (-30.0)).abs() < 0.25);
    }

    #[test]
    fn mode_parsing_and_early_enabled_policy() {
        assert_eq!(check_mode(None).unwrap(), EarlyMode::Auto);
        assert_eq!(check_mode(Some("")).unwrap(), EarlyMode::Auto);
        assert_eq!(check_mode(Some(" ON ")).unwrap(), EarlyMode::On);
        assert_eq!(check_mode(Some("Off")).unwrap(), EarlyMode::Off);
        assert_eq!(check_mode(Some("auto")).unwrap(), EarlyMode::Auto);

        let err = check_mode(Some("sometimes")).unwrap_err();
        assert!(err.to_string().contains("auto, on, off"));

        assert!(!early_enabled("openai:gpt-4o-mini-transcribe", Some("auto")).unwrap());
        assert!(early_enabled("whisper-local", Some("auto")).unwrap());
        assert!(early_enabled("whisper-local:whisper-1", Some("auto")).unwrap());
        assert!(early_enabled("whisper:small", Some("auto")).unwrap());
        assert!(early_enabled("parakeet:v3", Some("auto")).unwrap());
        assert!(early_enabled("openai:gpt-4o-mini-transcribe", Some("on")).unwrap());
        assert!(!early_enabled("whisper-local", Some("off")).unwrap());
        assert!(early_enabled("whisper-local", Some("sometimes")).is_err());
    }

    #[test]
    fn no_event_loop_means_no_early_run() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        feed_all(&mut early, &[voiced(500), quiet(300)]);
        assert_eq!(early.stats().started, 0);
        assert!(stt.calls().is_empty());
    }

    #[tokio::test]
    async fn pause_then_release_uses_the_early_transcript() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        let speech = voiced(600);
        let silence = quiet(400);
        feed_all(&mut early, &[speech.clone(), silence.clone()]);
        assert_eq!(early.stats().started, 1);
        assert_eq!(early.take().await.as_deref(), Some("search for jev"));

        let calls = stt.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0] > speech.len());
        assert!(calls[0] < speech.len() + silence.len());
        assert_eq!(early.stats().used, 1);
    }

    #[tokio::test]
    async fn speaking_again_after_pause_discards_early_transcript() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt, RATE);
        feed_all(&mut early, &[voiced(600), quiet(300), voiced(400)]);
        assert_eq!(early.stats().started, 1);
        assert_eq!(early.stats().discarded, 1);
        assert_eq!(early.take().await, None);
    }

    #[tokio::test]
    async fn soft_last_word_over_fan_steady_and_rising_drops_early_transcript() {
        let patterns: [&[f64]; 2] = [
            &[-40.0, -40.0, -40.0, -40.0, -40.0, -40.0],
            &[-45.0, -44.0, -43.0, -42.0, -41.0, -40.0],
        ];
        for levels in patterns {
            let stt = CountingStt::new("search for jev");
            let mut early = EarlyTranscriber::new(stt, RATE);
            let mut last_word = Vec::new();
            for &db in levels {
                last_word.extend_from_slice(&tone(100, db, 200.0));
            }
            let audio = feed_all(
                &mut early,
                &[
                    tone(1000, -48.0, 120.0),
                    tone(800, -30.0, 200.0),
                    tone(500, -48.0, 120.0),
                    last_word,
                    tone(400, -48.0, 120.0),
                ],
            );
            assert_eq!(audio.len(), 158_400);
            assert!(early.stats().started >= 1);
            assert!(early.stats().discarded >= 1);
            assert_eq!(early.take().await, None);
        }
    }

    #[tokio::test]
    async fn fan_alone_after_pause_keeps_early_transcript() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        feed_all(
            &mut early,
            &[
                tone(1000, -48.0, 120.0),
                tone(800, -30.0, 200.0),
                tone(900, -48.0, 120.0),
            ],
        );
        assert_eq!(early.take().await.as_deref(), Some("search for jev"));
        assert_eq!(stt.calls().len(), 1);
    }

    #[tokio::test]
    async fn soft_last_word_in_quiet_room_drops_early_transcript() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt, RATE);
        feed_all(
            &mut early,
            &[
                quiet(300),
                tone(800, -30.0, 200.0),
                quiet(400),
                tone(500, -50.0, 200.0),
                quiet(300),
            ],
        );
        assert_eq!(early.take().await, None);
    }

    #[tokio::test]
    async fn second_pause_starts_new_early_run() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt, RATE);
        feed_all(&mut early, &[voiced(500), quiet(300)]);
        tokio::time::sleep(Duration::from_millis(10)).await;
        feed_all(&mut early, &[voiced(400), quiet(300)]);
        assert_eq!(early.stats().started, 2);
        assert_eq!(early.take().await.as_deref(), Some("search for jev"));
    }

    #[tokio::test]
    async fn silence_alone_never_starts_transcription() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        feed_all(&mut early, &[quiet(2000)]);
        assert_eq!(early.take().await, None);
        assert!(stt.calls().is_empty());
    }

    #[tokio::test]
    async fn failed_early_run_falls_back_to_full_transcription() {
        let stt = CountingStt::failing();
        let mut early = EarlyTranscriber::new(stt, RATE);
        feed_all(&mut early, &[voiced(500), quiet(300)]);
        assert_eq!(early.take().await, None);
    }

    #[tokio::test]
    async fn short_final_word_after_pause_rejects_stale_early_transcript() {
        let started = Arc::new(Notify::new());
        let stt = CountingStt::with_notify(
            "search for jev",
            Duration::from_millis(50),
            Arc::clone(&started),
        );
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        let mut audio = Vec::new();
        for chunk in [voiced(600), quiet(300)] {
            audio.extend_from_slice(&chunk);
            early.feed(&chunk, &audio);
        }
        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .expect("early run should start");
        assert_eq!(stt.calls(), vec![43_200]);

        for chunk in [quiet(10), voiced(15)] {
            audio.extend_from_slice(&chunk);
            early.feed(&chunk, &audio);
        }
        assert_eq!(early.take().await, None);
        assert_eq!(early.stats().used, 0);
        assert_eq!(early.stats().discarded, 1);

        let _ = stt.transcribe(audio.clone(), RATE).await;
        assert_eq!(stt.calls(), vec![43_200, 44_400]);
    }

    #[tokio::test]
    async fn below_floor_tail_keeps_early_transcript_whole_or_split() {
        let mut tail = Vec::new();
        for _ in 0..120 {
            tail.extend_from_slice(&[0x68, 0x00, 0x98, 0xFF]);
        }
        tail.extend_from_slice(&quiet(20));

        for pieces in [
            vec![tail.clone()],
            vec![tail[..480].to_vec(), tail[480..].to_vec()],
        ] {
            let stt = CountingStt::new("search for jev");
            let mut early = EarlyTranscriber::new(stt.clone(), RATE);
            let mut audio = Vec::new();
            for chunk in [voiced(600), quiet(300)] {
                audio.extend_from_slice(&chunk);
                early.feed(&chunk, &audio);
            }
            for chunk in pieces {
                audio.extend_from_slice(&chunk);
                early.feed(&chunk, &audio);
            }
            assert_eq!(early.take().await.as_deref(), Some("search for jev"));
            assert_eq!(stt.calls(), vec![43_200]);
        }
    }

    #[tokio::test]
    async fn quiet_residual_after_snapshot_reuses_early_transcript() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        let mut audio = Vec::new();
        for chunk in [voiced(600), quiet(300), quiet(10)] {
            audio.extend_from_slice(&chunk);
            early.feed(&chunk, &audio);
        }
        assert_eq!(early.take().await.as_deref(), Some("search for jev"));
        assert_eq!(stt.calls(), vec![43_200]);
        assert_eq!(early.stats().used, 1);
    }

    #[tokio::test]
    async fn sound_in_snapshots_own_partial_window_is_not_new_speech() {
        let stt = CountingStt::new("search for jev");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        let mut audio = Vec::new();
        let mut pause_plus_tail = quiet(310);
        pause_plus_tail.extend_from_slice(&voiced(15));
        for chunk in [voiced(600), pause_plus_tail] {
            audio.extend_from_slice(&chunk);
            early.feed(&chunk, &audio);
        }
        let tail_quiet = quiet(10);
        audio.extend_from_slice(&tail_quiet);
        early.feed(&tail_quiet, &audio);

        assert_eq!(early.take().await.as_deref(), Some("search for jev"));
        assert_eq!(early.stats().discarded, 0);
        assert_eq!(stt.calls(), vec![44_400]);
    }

    #[tokio::test]
    async fn blank_early_transcript_falls_back_to_whole_recording() {
        let stt = CountingStt::new("   ");
        let mut early = EarlyTranscriber::new(stt.clone(), RATE);
        let mut audio = Vec::new();
        for chunk in [voiced(600), quiet(300), quiet(10)] {
            audio.extend_from_slice(&chunk);
            early.feed(&chunk, &audio);
        }
        assert_eq!(early.take().await, None);
        let _ = stt.transcribe(audio, RATE).await;
        assert_eq!(stt.calls(), vec![43_200, 43_680]);
    }

    #[tokio::test]
    async fn partial_tail_variants_match_early_tail_suite() {
        async fn run_with_tail(tail: &[Vec<u8>]) -> Option<String> {
            let stt = CountingStt::new("search for jev");
            let mut early = EarlyTranscriber::new(stt, RATE);
            let mut audio = feed_all(&mut early, &[voiced(600), quiet(400)]);
            for chunk in tail {
                audio.extend_from_slice(chunk);
                early.feed(chunk, &audio);
            }
            assert_eq!(early.stats().started, 1);
            early.take().await
        }

        assert_eq!(run_with_tail(&[]).await.as_deref(), Some("search for jev"));
        assert_eq!(
            run_with_tail(&[quiet(10)]).await.as_deref(),
            Some("search for jev")
        );
        for ms in [4, 5, 10, 14, 16] {
            assert_eq!(run_with_tail(&[voiced(ms)]).await, None);
        }
        assert_eq!(run_with_tail(&[tone(10, -40.0, 200.0)]).await, None);
        assert_eq!(run_with_tail(&[voiced(20)]).await, None);
    }

    #[tokio::test]
    async fn cancel_aborts_pending_run_and_resets_state() {
        let stt = CountingStt::with_delay("delete everything", Duration::from_secs(10));
        let mut early = EarlyTranscriber::new(stt, RATE);
        feed_all(&mut early, &[voiced(600), quiet(400)]);
        assert!(early.has_task());
        assert!(early.is_valid());
        early.cancel();
        assert!(!early.has_task());
        assert!(!early.is_valid());
        assert_eq!(early.take().await, None);
    }
}
