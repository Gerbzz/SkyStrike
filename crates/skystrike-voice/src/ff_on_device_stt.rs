//! Clean-room Rust port of Freefall's `OnDeviceSpeech.swift`, `Speech.swift`, and `Audio.swift`.
//!
//! Combines three voice client building blocks with zero microphone, window, or network side effects
//! unless explicitly injected:
//!
//! 1. **On-device STT fallback** (`SpeechFallback`, `OnDeviceRecognizer`, `OnDeviceRecognitionRequest`,
//!    `PushToTalkFallbackBuffer`, `Pcm16MonoBuffer`, `Once`): push-to-talk's final local speech path
//!    when configured/downloaded brain speech paths fail. On-device-only requests are enforced and
//!    unsupported locales never escalate to remote servers.
//! 2. **Spoken reply TTS** (`SpeechSettings`, `SpeechEngine`, `SystemSpeech`, `OpenAiSpeech`,
//!    `SpeechFactory`): opt-in spoken replies defaulting to the system voice, with optional
//!    streamed OpenAI PCM16 24 kHz mono synthesis and immediate `stop()` cancellation with strict
//!    `output -> state` lock ordering so stopped lines can never emit audio after flush.
//! 3. **PCM capture pipeline & watchdog** (`PcmAudioFormat`, `PcmAudioBuffer`, `PcmConverter`,
//!    `PcmChunker`, `AudioLevel`, `MicrophonePermission`, `MicStreamer`, `MicrophoneAudioWatch`):
//!    resamples arbitrary PCM (including discrete multichannel mics) to 24 kHz mono PCM16,
//!    packets 20–40 ms little-endian chunks, computes dBFS meter levels, preserves hardware tap
//!    format selection and safe stop-before-remove-tap ordering, and tracks stream stalls.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use futures_util::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::VoiceError;
use crate::tts::enumerate_tts_voices;

/// Boxed `Send` future alias used to keep async traits object-safe without extra crates.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Boxed `Send` byte-chunk stream for OpenAI streamed PCM16 TTS responses.
pub type ByteChunkStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, OpenAiFetchError>> + Send>>;

fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// 1. On-Device Speech Fallback (ported from OnDeviceSpeech.swift)
// ---------------------------------------------------------------------------

/// Target sample rate for push-to-talk PCM16 mono capture and fallback STT (Hz).
pub const SPEECH_FALLBACK_SAMPLE_RATE: u32 = 24_000;

/// Maximum duration retained in memory for fallback transcription (seconds).
pub const SPEECH_FALLBACK_MAX_SECONDS: usize = 120;

/// Maximum byte size kept for the fallback: 120 s at 24 kHz mono PCM16.
pub const SPEECH_FALLBACK_MAX_BYTES: usize =
    SPEECH_FALLBACK_MAX_SECONDS * (SPEECH_FALLBACK_SAMPLE_RATE as usize) * 2;

/// User-facing notice shown once per session the first time the local fallback runs.
///
/// Mirrors `SpeechFallback.notice` from upstream `OnDeviceSpeech.swift`, phrased without
/// macOS-specific branding.
pub const SPEECH_FALLBACK_NOTICE: &str =
    "Using on-device speech until your speech setting works (Settings > Voice).";

/// What push-to-talk does after the brain's own speech paths fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechFallbackChoice {
    /// Transcribe the client's buffered copy locally on this machine.
    OnDevice,
    /// Nothing on this machine can transcribe it; show the brain's setup message.
    SetUp,
}

/// Speech transcription paths in the exact order they are tried.
///
/// The first two (`Configured`, `DownloadedLocal`) execute in the brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechFallbackPath {
    Configured,
    DownloadedLocal,
    OnDevice,
    SetUp,
}

impl SpeechFallbackPath {
    /// Canonical string identifier matching upstream raw values.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::DownloadedLocal => "downloaded_local",
            Self::OnDevice => "on_device",
            Self::SetUp => "set_up",
        }
    }
}

/// Errors produced by on-device speech recognition.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OnDeviceSpeechError {
    #[error("on-device speech recognition is unavailable for this locale")]
    NotOnDevice,
    #[error("no audio samples provided for on-device speech recognition")]
    NoAudio,
    #[error("on-device speech recognizer heard no speech")]
    NothingHeard,
    #[error("speech recognition permission was denied")]
    PermissionDenied,
    #[error("on-device speech recognition failed: {0}")]
    Engine(String),
}

impl From<OnDeviceSpeechError> for VoiceError {
    fn from(err: OnDeviceSpeechError) -> Self {
        VoiceError::Bridge(err.to_string())
    }
}

/// Immutable request configuration enforcing local-only, final-only recognition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnDeviceRecognitionRequest {
    pub requires_on_device_recognition: bool,
    pub should_report_partial_results: bool,
    pub locale: String,
}

impl OnDeviceRecognitionRequest {
    /// Constructs a request guaranteed to run on device and emit only the final result.
    #[must_use]
    pub fn on_device(locale: impl Into<String>) -> Self {
        Self {
            requires_on_device_recognition: true,
            should_report_partial_results: false,
            locale: locale.into(),
        }
    }

    /// Returns `true` strictly when remote server escalation and partial streaming are disabled.
    #[must_use]
    pub const fn is_on_device_only(&self) -> bool {
        self.requires_on_device_recognition && !self.should_report_partial_results
    }
}

/// Validated 24 kHz mono signed 16-bit PCM buffer fed to an [`OnDeviceRecognizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pcm16MonoBuffer {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

impl Pcm16MonoBuffer {
    /// Decodes little-endian PCM16 mono bytes at 24 kHz.
    ///
    /// Returns `None` when fewer than 2 bytes (0 complete frames) are supplied. Any trailing odd
    /// byte is ignored, matching `AppleOnDeviceSpeech.buffer(_:)`.
    #[must_use]
    pub fn from_le_pcm16(pcm: &[u8]) -> Option<Self> {
        let frames = pcm.len() / 2;
        if frames == 0 {
            return None;
        }
        let samples = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        Some(Self {
            sample_rate: SPEECH_FALLBACK_SAMPLE_RATE,
            channels: 1,
            samples,
        })
    }

    /// Number of mono PCM frames stored in this buffer.
    #[must_use]
    pub fn frame_len(&self) -> usize {
        self.samples.len()
    }

    /// Duration represented by this buffer in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }

    /// Encodes samples back into little-endian PCM16 bytes.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        PcmChunker::little_endian(&self.samples)
    }
}

/// Object-safe contract for push-to-talk's final local speech-to-text recognizer.
///
/// Implementations must never touch the network for recognition when `supports_on_device` is
/// `false`.
pub trait OnDeviceRecognizer: Send + Sync {
    /// Returns `true` when this machine can recognize `locale` offline without network access.
    fn supports_on_device(&self, locale: &str) -> bool;

    /// Returns `true` when speech recognition permission is granted (asking once if undecided).
    fn authorize(&self) -> BoxFuture<'_, bool>;

    /// Transcribes 24 kHz mono little-endian PCM16 bytes locally on device.
    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        locale: &'a str,
    ) -> BoxFuture<'a, Result<String, OnDeviceSpeechError>>;
}

/// Policy helpers governing fallback selection, limits, and locale resolution.
pub struct SpeechFallback;

impl SpeechFallback {
    /// Ordered fallback sequence matching upstream `SpeechFallback.order`.
    pub const ORDER: [SpeechFallbackPath; 4] = [
        SpeechFallbackPath::Configured,
        SpeechFallbackPath::DownloadedLocal,
        SpeechFallbackPath::OnDevice,
        SpeechFallbackPath::SetUp,
    ];

    /// Notice shown once per session when the on-device fallback runs.
    pub const NOTICE: &'static str = SPEECH_FALLBACK_NOTICE;

    /// Maximum audio bytes retained for fallback transcription (120 s at 24 kHz PCM16).
    pub const MAX_BYTES: usize = SPEECH_FALLBACK_MAX_BYTES;

    /// Decides whether push-to-talk should invoke local on-device recognition or show the brain's
    /// setup message.
    pub async fn choose(
        brain_asked: bool,
        recognizer: Option<&dyn OnDeviceRecognizer>,
        locale: &str,
        has_audio: bool,
    ) -> SpeechFallbackChoice {
        if !brain_asked || !has_audio {
            return SpeechFallbackChoice::SetUp;
        }
        let Some(r) = recognizer else {
            return SpeechFallbackChoice::SetUp;
        };
        if !r.supports_on_device(locale) {
            return SpeechFallbackChoice::SetUp;
        }
        if r.authorize().await {
            SpeechFallbackChoice::OnDevice
        } else {
            SpeechFallbackChoice::SetUp
        }
    }

    /// Resolves the recognition locale: explicit Voice setting if non-empty, else system locale.
    #[must_use]
    pub fn locale(voice_language: &str, system_locale: &str) -> String {
        let trimmed = voice_language.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        let sys = system_locale.trim();
        if !sys.is_empty() {
            sys.to_string()
        } else {
            "en-US".to_string()
        }
    }
}

/// Lock-free single-shot gate ensuring a callback completes at most once.
#[derive(Debug, Default)]
pub struct Once {
    done: AtomicBool,
}

impl Once {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
        }
    }

    /// Returns `true` strictly for the first caller across all threads.
    pub fn take(&self) -> bool {
        !self.done.swap(true, Ordering::AcqRel)
    }

    /// Returns whether [`Self::take`] has already succeeded.
    #[must_use]
    pub fn is_taken(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

/// Per-utterance push-to-talk audio copy held only while recording and cleared upon use.
#[derive(Debug, Clone, Default)]
pub struct PushToTalkFallbackBuffer {
    bytes: Vec<u8>,
    recording: bool,
    max_bytes: usize,
}

impl PushToTalkFallbackBuffer {
    /// Creates an empty buffer capped at [`SpeechFallback::MAX_BYTES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_bytes(SpeechFallback::MAX_BYTES)
    }

    /// Creates an empty buffer capped at `max_bytes` (rounded down to an even PCM16 frame boundary).
    #[must_use]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            bytes: Vec::new(),
            recording: false,
            max_bytes: max_bytes - (max_bytes % 2),
        }
    }

    /// Starts a fresh push-to-talk copy, discarding any prior audio.
    pub fn begin_talk(&mut self) {
        self.bytes.clear();
        self.recording = true;
    }

    /// Appends PCM16 bytes while recording is active, enforcing the byte cap on frame boundaries.
    pub fn send_audio(&mut self, pcm: &[u8]) {
        if !self.recording || self.bytes.len() >= self.max_bytes {
            return;
        }
        let remaining = self.max_bytes - self.bytes.len();
        let take = pcm.len().min(remaining);
        let even = take - (take % 2);
        if even > 0 {
            self.bytes.extend_from_slice(&pcm[..even]);
        }
    }

    /// Marks the press complete so trailing chunks (e.g. Live mode) are not appended.
    pub fn end_audio(&mut self) {
        self.recording = false;
    }

    /// Moves and clears the retained audio copy.
    pub fn take(&mut self) -> Vec<u8> {
        self.recording = false;
        std::mem::take(&mut self.bytes)
    }

    /// Clears any retained copy without returning it.
    pub fn clear(&mut self) {
        self.recording = false;
        self.bytes.clear();
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[must_use]
    pub fn has_audio(&self) -> bool {
        !self.bytes.is_empty()
    }

    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.recording
    }
}

/// Executes the push-to-talk audio error fallback flow against `buffer`.
///
/// - Returns `Ok(None)` when the brain did not request fallback, no recognizer/locale support is
///   available, permission is denied, or no audio was buffered (caller keeps brain's message).
/// - Always clears `buffer` once a fallback decision is evaluated so audio is never retained.
/// - Returns `Err(OnDeviceSpeechError::NothingHeard)` when recognition yields empty text.
pub async fn resolve_audio_error_fallback(
    brain_asked: bool,
    recognizer: Option<&dyn OnDeviceRecognizer>,
    voice_language: &str,
    system_locale: &str,
    buffer: &mut PushToTalkFallbackBuffer,
) -> Result<Option<String>, OnDeviceSpeechError> {
    if !brain_asked {
        return Ok(None);
    }
    let pcm = buffer.take();
    let locale = SpeechFallback::locale(voice_language, system_locale);
    let choice = SpeechFallback::choose(true, recognizer, &locale, !pcm.is_empty()).await;
    if choice != SpeechFallbackChoice::OnDevice {
        return Ok(None);
    }
    let Some(recognizer) = recognizer else {
        return Ok(None);
    };
    let text = recognizer.transcribe(&pcm, &locale).await?;
    if text.trim().is_empty() {
        return Err(OnDeviceSpeechError::NothingHeard);
    }
    Ok(Some(text))
}

/// Backend closure type for [`LocalSpeechAdapter`].
pub type LocalTranscribeFn = Arc<
    dyn Fn(Pcm16MonoBuffer, OnDeviceRecognitionRequest) -> Result<String, OnDeviceSpeechError>
        + Send
        + Sync,
>;

/// Pure-Rust on-device recognizer adapter enforcing offline locale checks, PCM validation,
/// on-device-only requests, and single-shot completion.
pub struct LocalSpeechAdapter {
    supported_locales: Vec<String>,
    authorized: AtomicBool,
    transcribe_fn: LocalTranscribeFn,
}

impl LocalSpeechAdapter {
    /// Creates an adapter supporting the given locale prefixes/tags (case-insensitive).
    #[must_use]
    pub fn new(
        supported_locales: Vec<String>,
        authorized: bool,
        transcribe_fn: LocalTranscribeFn,
    ) -> Self {
        Self {
            supported_locales,
            authorized: AtomicBool::new(authorized),
            transcribe_fn,
        }
    }

    /// Updates the authorization flag (used by settings UI or tests).
    pub fn set_authorized(&self, allowed: bool) {
        self.authorized.store(allowed, Ordering::Release);
    }

    /// Runs validation and invokes the local backend once.
    pub fn transcribe_sync(&self, pcm: &[u8], locale: &str) -> Result<String, OnDeviceSpeechError> {
        if !self.supports_on_device(locale) {
            return Err(OnDeviceSpeechError::NotOnDevice);
        }
        let Some(buffer) = Pcm16MonoBuffer::from_le_pcm16(pcm) else {
            return Err(OnDeviceSpeechError::NoAudio);
        };
        let request = OnDeviceRecognitionRequest::on_device(locale);
        let once = Once::new();
        let result = (self.transcribe_fn)(buffer, request);
        if !once.take() {
            return Err(OnDeviceSpeechError::Engine("duplicate completion".into()));
        }
        let text = result?;
        if text.is_empty() {
            Err(OnDeviceSpeechError::NothingHeard)
        } else {
            Ok(text)
        }
    }
}

impl OnDeviceRecognizer for LocalSpeechAdapter {
    fn supports_on_device(&self, locale: &str) -> bool {
        let needle = locale.trim();
        if needle.is_empty() {
            return false;
        }
        self.supported_locales
            .iter()
            .any(|supported| supported.eq_ignore_ascii_case(needle))
    }

    fn authorize(&self) -> BoxFuture<'_, bool> {
        let allowed = self.authorized.load(Ordering::Acquire);
        Box::pin(async move { allowed })
    }

    fn transcribe<'a>(
        &'a self,
        pcm: &'a [u8],
        locale: &'a str,
    ) -> BoxFuture<'a, Result<String, OnDeviceSpeechError>> {
        let result = self.transcribe_sync(pcm, locale);
        Box::pin(async move { result })
    }
}

// ---------------------------------------------------------------------------
// 2. Spoken Replies TTS (ported from Speech.swift)
// ---------------------------------------------------------------------------

/// Selectable spoken-reply engine kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechEngineKind {
    /// On-device system synthesizer (default: no key, no network).
    #[default]
    System,
    /// Optional OpenAI streamed PCM16 cloud voice.
    OpenAi,
}

/// User configuration from Settings > Voice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechSettings {
    /// Spoken replies are opt-in: off unless the user turned them on.
    pub enabled: bool,
    pub engine: SpeechEngineKind,
    /// On-device voice identifier (`None` = system default) or OpenAI voice name.
    pub voice: Option<String>,
    /// Speech rate in `0.0..=1.0`, where `0.5` is normal speed.
    pub rate: f64,
}

impl Default for SpeechSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            engine: SpeechEngineKind::System,
            voice: None,
            rate: 0.5,
        }
    }
}

impl SpeechSettings {
    /// Supported OpenAI cloud voice names.
    pub const CLOUD_VOICES: &'static [&'static str] = &[
        "alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer",
    ];

    /// Constructs settings matching upstream defaults with overrides.
    #[must_use]
    pub fn new(enabled: bool, engine: SpeechEngineKind, voice: Option<String>, rate: f64) -> Self {
        Self {
            enabled,
            engine,
            voice,
            rate,
        }
    }

    /// Clamps `rate` into `0.0..=1.0`, mapping non-finite values to `0.5`.
    #[must_use]
    pub fn clamped_rate(&self) -> f64 {
        if self.rate.is_finite() {
            self.rate.clamp(0.0, 1.0)
        } else {
            0.5
        }
    }

    /// Returns the configured voice if valid in [`Self::CLOUD_VOICES`], else `"alloy"`.
    #[must_use]
    pub fn normalized_cloud_voice(&self) -> &'static str {
        if let Some(ref v) = self.voice
            && let Some(found) = Self::CLOUD_VOICES.iter().copied().find(|c| *c == v)
        {
            return found;
        }
        "alloy"
    }

    /// Maps `0.0..=1.0` rate to OpenAI speed factor (`0 -> 0.5x`, `0.5 -> 1.0x`, `1 -> 2.0x`).
    #[must_use]
    pub fn openai_speed_for_rate(rate: f64) -> f64 {
        let clamped = if rate.is_finite() {
            rate.clamp(0.0, 1.0)
        } else {
            0.5
        };
        2.0_f64.powf((clamped - 0.5) * 2.0)
    }
}

/// Spoken reply engine interface: queues lines in order and silences immediately on `stop()`.
pub trait SpeechEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn speak(&self, text: &str);
    fn stop(&self);
}

/// Installed system voice entry formatted for Settings pickers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemVoiceInfo {
    pub id: String,
    pub name: String,
    pub language: String,
}

impl SystemVoiceInfo {
    /// Picker label: `"Name (language)"`.
    #[must_use]
    pub fn display_label(&self) -> String {
        format!("{} ({})", self.name, self.language)
    }

    /// Sorts voices by `(language, name)`, matching `SystemSpeech.voices`.
    pub fn sort_voices(voices: &mut [Self]) {
        voices.sort_by(|a, b| (&a.language, &a.name).cmp(&(&b.language, &b.name)));
    }

    /// Enumerates installed OS voices via `crate::tts::enumerate_tts_voices()`, sorted for UI.
    #[must_use]
    pub fn installed() -> Vec<Self> {
        let mut out: Vec<Self> = enumerate_tts_voices()
            .into_iter()
            .map(|v| Self {
                id: v.id,
                name: v.display_name,
                language: v.language,
            })
            .collect();
        Self::sort_voices(&mut out);
        out
    }
}

/// Prepared utterance queued on a [`SystemSpeechSink`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechUtterance {
    pub text: String,
    pub voice: Option<String>,
    pub rate: f32,
}

/// Backend sink receiving utterances from [`SystemSpeech`].
pub trait SystemSpeechSink: Send + Sync {
    fn enqueue(&self, utterance: SpeechUtterance);
    fn stop_immediate(&self);
}

/// On-device spoken-reply engine backed by an injected [`SystemSpeechSink`].
pub struct SystemSpeech {
    voice: Option<String>,
    rate: f32,
    sink: Arc<dyn SystemSpeechSink>,
}

impl SystemSpeech {
    pub const NAME: &'static str = "system";
    pub const MIN_RATE: f32 = 0.0;
    pub const MAX_RATE: f32 = 1.0;

    /// Creates a system speech engine mapping `rate` (`0.0..=1.0`) linearly into `[MIN_RATE, MAX_RATE]`.
    #[must_use]
    pub fn new(voice: Option<String>, rate: f64, sink: Arc<dyn SystemSpeechSink>) -> Self {
        Self::with_rate_bounds(voice, rate, Self::MIN_RATE, Self::MAX_RATE, sink)
    }

    /// Creates a system speech engine with explicit platform rate bounds.
    #[must_use]
    pub fn with_rate_bounds(
        voice: Option<String>,
        rate: f64,
        min_rate: f32,
        max_rate: f32,
        sink: Arc<dyn SystemSpeechSink>,
    ) -> Self {
        Self {
            voice,
            rate: Self::map_rate(rate, min_rate, max_rate),
            sink,
        }
    }

    /// Linearly maps normalized `0.0..=1.0` rate into `[min_rate, max_rate]`.
    #[must_use]
    pub fn map_rate(rate: f64, min_rate: f32, max_rate: f32) -> f32 {
        let clamped = if rate.is_finite() {
            rate.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let lo = f64::from(min_rate);
        let hi = f64::from(max_rate);
        (lo + (hi - lo) * clamped) as f32
    }

    /// Builds the utterance played for `text`, returning `None` for blank lines.
    #[must_use]
    pub fn utterance(&self, text: &str) -> Option<SpeechUtterance> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(SpeechUtterance {
            text: trimmed.to_string(),
            voice: self.voice.clone(),
            rate: self.rate,
        })
    }

    /// Configured utterance rate.
    #[must_use]
    pub const fn rate(&self) -> f32 {
        self.rate
    }
}

impl SpeechEngine for SystemSpeech {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn speak(&self, text: &str) {
        if let Some(utterance) = self.utterance(text) {
            self.sink.enqueue(utterance);
        }
    }

    fn stop(&self) {
        self.sink.stop_immediate();
    }
}

/// Streamed PCM16 24 kHz mono audio destination.
pub trait PcmSink: Send + Sync {
    fn play(&self, pcm: &[u8]);
    fn flush(&self);
}

/// Fetch errors surfaced by OpenAI streamed TTS (never embeds secrets).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OpenAiFetchError {
    #[error("HTTP {0}")]
    Status(u16),
    #[error("network error: {0}")]
    Network(String),
    #[error("error")]
    Other,
}

impl OpenAiFetchError {
    /// Human-readable error summary matching `OpenAISpeech.describe(_:)`.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Status(code) => format!("HTTP {code}"),
            Self::Network(msg) if !msg.is_empty() => format!("network error: {msg}"),
            Self::Network(_) => "network error".to_string(),
            Self::Other => "error".to_string(),
        }
    }
}

/// Prepared OpenAI `/v1/audio/speech` request specification.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenAiSpeechRequest {
    pub endpoint: String,
    pub model: String,
    pub timeout_secs: u64,
    pub voice: String,
    pub input: String,
    pub response_format: String,
    pub speed: f64,
}

impl OpenAiSpeechRequest {
    /// Builds a JSON payload with alphabetically sorted keys (`serde_json::Map` uses `BTreeMap`
    /// without `preserve_order`).
    #[must_use]
    pub fn to_json_body(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "input".into(),
            serde_json::Value::String(self.input.clone()),
        );
        map.insert(
            "model".into(),
            serde_json::Value::String(self.model.clone()),
        );
        map.insert(
            "response_format".into(),
            serde_json::Value::String(self.response_format.clone()),
        );
        map.insert("speed".into(), serde_json::json!(self.speed));
        map.insert(
            "voice".into(),
            serde_json::Value::String(self.voice.clone()),
        );
        serde_json::Value::Object(map)
    }

    /// Formats the bearer authorization header value.
    #[must_use]
    pub fn authorization_header(api_key: &str) -> String {
        format!("Bearer {api_key}")
    }
}

/// Injectable streaming HTTP fetcher taking `(request, api_key)`.
pub type OpenAiFetchFn = Arc<dyn Fn(OpenAiSpeechRequest, String) -> ByteChunkStream + Send + Sync>;

/// Plain-words error callback invoked without exposing API keys.
pub type SpeechErrorCallback = Arc<dyn Fn(String) + Send + Sync>;

struct OpenAiSpeechState {
    queue: VecDeque<String>,
    worker: Option<tokio::task::AbortHandle>,
    generation: u64,
    on_error: Option<SpeechErrorCallback>,
}

struct OpenAiSpeechInner {
    key: String,
    voice: String,
    speed: f64,
    sink: Arc<dyn PcmSink>,
    fallback: Option<Arc<dyn SpeechEngine>>,
    fetch: OpenAiFetchFn,
    runtime: Option<tokio::runtime::Handle>,
    /// Lock ordering invariant: `output` is acquired BEFORE `state` whenever playing a chunk,
    /// and `stop()` increments `generation` under `state`, releases `state`, and THEN acquires
    /// `output` to flush the sink. This guarantees no stopped line emits audio after flush.
    output: Mutex<()>,
    state: Mutex<OpenAiSpeechState>,
}

impl OpenAiSpeechInner {
    fn current(&self, generation: u64) -> bool {
        lock_unpoison(&self.state).generation == generation
    }

    fn next_line(&self, generation: u64) -> Option<String> {
        let mut guard = lock_unpoison(&self.state);
        if guard.generation != generation {
            return None;
        }
        match guard.queue.pop_front() {
            Some(line) => Some(line),
            None => {
                guard.worker = None;
                None
            }
        }
    }

    fn play_chunk(&self, pcm: &[u8], generation: u64) -> bool {
        let _output_guard = lock_unpoison(&self.output);
        if !self.current(generation) {
            return false;
        }
        self.sink.play(pcm);
        true
    }

    fn report_error(&self, message: String) {
        let cb = lock_unpoison(&self.state).on_error.clone();
        if let Some(cb) = cb {
            cb(message);
        }
    }

    fn build_request(&self, text: &str) -> OpenAiSpeechRequest {
        OpenAiSpeechRequest {
            endpoint: OpenAiSpeech::ENDPOINT.to_string(),
            model: OpenAiSpeech::MODEL.to_string(),
            timeout_secs: OpenAiSpeech::TIMEOUT_SECS,
            voice: self.voice.clone(),
            input: text.to_string(),
            response_format: "pcm".to_string(),
            speed: (self.speed * 100.0).round() / 100.0,
        }
    }

    async fn drain(&self, generation: u64) {
        while let Some(text) = self.next_line(generation) {
            let mut pending: Vec<u8> = Vec::with_capacity(OpenAiSpeech::CHUNK_BYTES);
            let mut played = false;
            let req = self.build_request(&text);
            let mut stream = (self.fetch)(req, self.key.clone());
            let mut failed: Option<OpenAiFetchError> = None;

            while let Some(item) = stream.next().await {
                if !self.current(generation) {
                    return;
                }
                match item {
                    Ok(bytes) => {
                        if pending.is_empty() && bytes.len() >= OpenAiSpeech::CHUNK_BYTES {
                            let mut offset = 0;
                            while bytes.len() - offset >= OpenAiSpeech::CHUNK_BYTES {
                                let end = offset + OpenAiSpeech::CHUNK_BYTES;
                                if !self.play_chunk(&bytes[offset..end], generation) {
                                    return;
                                }
                                played = true;
                                offset = end;
                            }
                            if offset < bytes.len() {
                                pending.extend_from_slice(&bytes[offset..]);
                            }
                        } else {
                            pending.extend_from_slice(&bytes);
                            let mut offset = 0;
                            while pending.len() - offset >= OpenAiSpeech::CHUNK_BYTES {
                                let end = offset + OpenAiSpeech::CHUNK_BYTES;
                                if !self.play_chunk(&pending[offset..end], generation) {
                                    return;
                                }
                                played = true;
                                offset = end;
                            }
                            if offset > 0 {
                                pending.drain(..offset);
                            }
                        }
                    }
                    Err(err) => {
                        failed = Some(err);
                        break;
                    }
                }
            }

            if !self.current(generation) {
                return;
            }

            if let Some(err) = failed {
                self.report_error(format!(
                    "cloud voice failed: {}; using the on-device voice",
                    err.describe()
                ));
                if !played && let Some(ref fallback) = self.fallback {
                    fallback.speak(&text);
                }
                continue;
            }

            let even = pending.len() - (pending.len() % 2);
            if even > 0 && !self.play_chunk(&pending[..even], generation) {
                return;
            }
        }
    }
}

/// Streamed OpenAI cloud TTS engine with 100 ms PCM16 chunking and automatic on-device fallback.
#[derive(Clone)]
pub struct OpenAiSpeech {
    inner: Arc<OpenAiSpeechInner>,
}

impl OpenAiSpeech {
    pub const NAME: &'static str = "openai";
    pub const ENDPOINT: &'static str = "https://api.openai.com/v1/audio/speech";
    pub const MODEL: &'static str = "gpt-4o-mini-tts";
    /// 100 ms of PCM16 at 24 kHz mono.
    pub const CHUNK_BYTES: usize = 4_800;
    /// Maximum characters sent per utterance request.
    pub const MAX_INPUT_CHARS: usize = 4_000;
    /// HTTP request timeout in seconds.
    pub const TIMEOUT_SECS: u64 = 20;

    /// Constructs a new streamed OpenAI speech engine.
    #[must_use]
    pub fn new(
        key: impl Into<String>,
        voice: impl Into<String>,
        rate: f64,
        sink: Arc<dyn PcmSink>,
        fallback: Option<Arc<dyn SpeechEngine>>,
        fetch: OpenAiFetchFn,
    ) -> Self {
        Self::with_runtime(key, voice, rate, sink, fallback, fetch, None)
    }

    /// Constructs a new streamed OpenAI speech engine bound to an explicit Tokio runtime handle.
    #[must_use]
    pub fn with_runtime(
        key: impl Into<String>,
        voice: impl Into<String>,
        rate: f64,
        sink: Arc<dyn PcmSink>,
        fallback: Option<Arc<dyn SpeechEngine>>,
        fetch: OpenAiFetchFn,
        runtime: Option<tokio::runtime::Handle>,
    ) -> Self {
        Self {
            inner: Arc::new(OpenAiSpeechInner {
                key: key.into(),
                voice: voice.into(),
                speed: SpeechSettings::openai_speed_for_rate(rate),
                sink,
                fallback,
                fetch,
                runtime,
                output: Mutex::new(()),
                state: Mutex::new(OpenAiSpeechState {
                    queue: VecDeque::new(),
                    worker: None,
                    generation: 0,
                    on_error: None,
                }),
            }),
        }
    }

    /// Registers a plain-words error callback (never receives the API key).
    pub fn set_on_error(&self, cb: Option<SpeechErrorCallback>) {
        lock_unpoison(&self.inner.state).on_error = cb;
    }

    /// Builds the OpenAI HTTP request descriptor for `text` (without issuing a network call).
    #[must_use]
    pub fn request_for(&self, text: &str) -> OpenAiSpeechRequest {
        self.inner.build_request(text)
    }

    /// Current playback generation counter (incremented on every [`Self::stop`]).
    #[must_use]
    pub fn generation(&self) -> u64 {
        lock_unpoison(&self.inner.state).generation
    }

    /// Streams queued lines synchronously inside an async context (useful for deterministic tests).
    pub async fn drain_now(&self) {
        let generation = self.generation();
        self.inner.drain(generation).await;
    }

    fn clip_input(trimmed: &str) -> String {
        if trimmed.len() <= Self::MAX_INPUT_CHARS {
            return trimmed.to_string();
        }
        match trimmed.char_indices().nth(Self::MAX_INPUT_CHARS) {
            Some((idx, _)) => trimmed[..idx].to_string(),
            None => trimmed.to_string(),
        }
    }

    /// Enqueues `text` without spawning a background worker (paired with [`Self::drain_now`]).
    pub fn enqueue_for_drain(&self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped = Self::clip_input(trimmed);
        lock_unpoison(&self.inner.state).queue.push_back(clipped);
    }

    /// Builds the production streaming `reqwest` fetcher yielding body chunks up to `CHUNK_BYTES`.
    #[must_use]
    pub fn reqwest_fetch(client: reqwest::Client) -> OpenAiFetchFn {
        Arc::new(move |req: OpenAiSpeechRequest, api_key: String| {
            let client = client.clone();
            let stream = futures_util::stream::unfold(
                ReqwestFetchState::Init {
                    client,
                    req,
                    api_key,
                },
                |state| async move {
                    match state {
                        ReqwestFetchState::Done => None,
                        ReqwestFetchState::Init {
                            client,
                            req,
                            api_key,
                        } => {
                            let resp = match client
                                .post(&req.endpoint)
                                .bearer_auth(&api_key)
                                .json(&req.to_json_body())
                                .timeout(Duration::from_secs(req.timeout_secs))
                                .send()
                                .await
                            {
                                Ok(r) => r,
                                Err(e) => {
                                    return Some((
                                        Err(OpenAiFetchError::Network(e.to_string())),
                                        ReqwestFetchState::Done,
                                    ));
                                }
                            };
                            let status = resp.status();
                            if !status.is_success() {
                                return Some((
                                    Err(OpenAiFetchError::Status(status.as_u16())),
                                    ReqwestFetchState::Done,
                                ));
                            }
                            let mut byte_stream: Pin<
                                Box<dyn Stream<Item = reqwest::Result<Vec<u8>>> + Send>,
                            > = Box::pin(resp.bytes_stream().map(|r| r.map(|b| b.to_vec())));
                            let mut buf = Vec::with_capacity(Self::CHUNK_BYTES);
                            next_reqwest_chunk(&mut byte_stream, &mut buf)
                                .await
                                .map(|item| {
                                    let next_state = match item {
                                        Err(_) => ReqwestFetchState::Done,
                                        Ok(_) => ReqwestFetchState::Reading {
                                            stream: byte_stream,
                                            buf,
                                        },
                                    };
                                    (item, next_state)
                                })
                        }
                        ReqwestFetchState::Reading {
                            mut stream,
                            mut buf,
                        } => next_reqwest_chunk(&mut stream, &mut buf).await.map(|item| {
                            let next_state = match item {
                                Err(_) => ReqwestFetchState::Done,
                                Ok(_) => ReqwestFetchState::Reading { stream, buf },
                            };
                            (item, next_state)
                        }),
                    }
                },
            );
            Box::pin(stream)
        })
    }
}

enum ReqwestFetchState {
    Init {
        client: reqwest::Client,
        req: OpenAiSpeechRequest,
        api_key: String,
    },
    Reading {
        stream: Pin<Box<dyn Stream<Item = reqwest::Result<Vec<u8>>> + Send>>,
        buf: Vec<u8>,
    },
    Done,
}

async fn next_reqwest_chunk(
    stream: &mut Pin<Box<dyn Stream<Item = reqwest::Result<Vec<u8>>> + Send>>,
    buf: &mut Vec<u8>,
) -> Option<Result<Vec<u8>, OpenAiFetchError>> {
    if buf.len() >= OpenAiSpeech::CHUNK_BYTES {
        return Some(Ok(buf.drain(..OpenAiSpeech::CHUNK_BYTES).collect()));
    }
    loop {
        match stream.next().await {
            Some(Ok(chunk)) => {
                if buf.is_empty() && chunk.len() == OpenAiSpeech::CHUNK_BYTES {
                    return Some(Ok(chunk));
                }
                buf.extend_from_slice(&chunk);
                if buf.len() >= OpenAiSpeech::CHUNK_BYTES {
                    return Some(Ok(buf.drain(..OpenAiSpeech::CHUNK_BYTES).collect()));
                }
            }
            Some(Err(err)) => {
                return Some(Err(OpenAiFetchError::Network(err.to_string())));
            }
            None => {
                if buf.is_empty() {
                    return None;
                }
                return Some(Ok(std::mem::take(buf)));
            }
        }
    }
}

impl SpeechEngine for OpenAiSpeech {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn speak(&self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped = Self::clip_input(trimmed);
        let (should_start, generation) = {
            let mut guard = lock_unpoison(&self.inner.state);
            guard.queue.push_back(clipped);
            (guard.worker.is_none(), guard.generation)
        };
        if !should_start {
            return;
        }

        let handle = self
            .inner
            .runtime
            .clone()
            .or_else(|| tokio::runtime::Handle::try_current().ok());
        if let Some(handle) = handle {
            let inner = Arc::clone(&self.inner);
            let join = handle.spawn(async move {
                inner.drain(generation).await;
            });
            let mut guard = lock_unpoison(&self.inner.state);
            if guard.generation == generation {
                guard.worker = Some(join.abort_handle());
            } else {
                join.abort();
            }
        } else {
            // No active Tokio runtime: avoid panicking and fall back to the local voice immediately.
            let line = self.inner.next_line(generation);
            self.inner.report_error(
                "cloud voice failed: no async runtime available; using the on-device voice"
                    .to_string(),
            );
            if let Some(text) = line
                && let Some(ref fallback) = self.inner.fallback
            {
                fallback.speak(&text);
            }
        }
    }

    fn stop(&self) {
        // End the active generation BEFORE waiting on `output` so a worker that just released
        // `output` cannot slip one more chunk in ahead of `flush()`.
        let worker = {
            let mut guard = lock_unpoison(&self.inner.state);
            guard.generation = guard.generation.wrapping_add(1);
            guard.queue.clear();
            guard.worker.take()
        };
        if let Some(handle) = worker {
            handle.abort();
        }
        {
            let _output_guard = lock_unpoison(&self.inner.output);
            self.inner.sink.flush();
        }
        if let Some(ref fallback) = self.inner.fallback {
            fallback.stop();
        }
    }
}

/// Constructs the configured [`SpeechEngine`], mirroring upstream `Speech.make(_:openAIKey:)`.
pub struct SpeechFactory;

impl SpeechFactory {
    /// Returns `None` when voice is disabled. Falls back to [`SystemSpeech`] if OpenAI is selected
    /// without a non-empty API key.
    #[must_use]
    pub fn make(
        settings: &SpeechSettings,
        open_ai_key: impl FnOnce() -> Option<String>,
        system_sink: Arc<dyn SystemSpeechSink>,
        pcm_sink: Arc<dyn PcmSink>,
        fetch: Option<OpenAiFetchFn>,
    ) -> Option<Arc<dyn SpeechEngine>> {
        if !settings.enabled {
            return None;
        }
        let local_voice = if settings.engine == SpeechEngineKind::System {
            settings.voice.clone()
        } else {
            None
        };
        let local = Arc::new(SystemSpeech::new(local_voice, settings.rate, system_sink));
        if settings.engine == SpeechEngineKind::OpenAi
            && let Some(key) = open_ai_key().map(|k| k.trim().to_string())
            && !key.is_empty()
        {
            let voice = settings.normalized_cloud_voice();
            let fetch_fn =
                fetch.unwrap_or_else(|| OpenAiSpeech::reqwest_fetch(reqwest::Client::new()));
            return Some(Arc::new(OpenAiSpeech::new(
                key,
                voice,
                settings.rate,
                pcm_sink,
                Some(local),
                fetch_fn,
            )));
        }
        Some(local)
    }
}

// ---------------------------------------------------------------------------
// 3. Audio Conversion, Chunking, Levels, Permissions & Watchdog (Audio.swift)
// ---------------------------------------------------------------------------

/// Sample encoding of an incoming PCM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PcmSampleFormat {
    F32,
    I16,
}

/// Channel layout tag distinguishing standard speaker layouts from discrete multichannel mics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelLayoutKind {
    #[default]
    Standard,
    /// Discrete ordered channels (`kAudioChannelLayoutTag_DiscreteInOrder | channels`).
    /// Downmixing standard speaker positions can zero these out, so channel 0 is selected directly.
    DiscreteInOrder,
}

/// Descriptor for an audio capture or conversion format.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PcmAudioFormat {
    pub sample_rate: f64,
    pub channels: u32,
    pub sample_format: PcmSampleFormat,
    pub interleaved: bool,
    pub channel_layout: ChannelLayoutKind,
}

impl PcmAudioFormat {
    /// Canonical target format: 24 kHz mono signed 16-bit interleaved PCM.
    pub const OUTPUT_24K_MONO_I16: Self = Self {
        sample_rate: 24_000.0,
        channels: 1,
        sample_format: PcmSampleFormat::I16,
        interleaved: true,
        channel_layout: ChannelLayoutKind::Standard,
    };

    /// Standard non-interleaved `f32` capture format with the given sample rate and channel count.
    #[must_use]
    pub const fn standard_f32(sample_rate: f64, channels: u32) -> Self {
        Self {
            sample_rate,
            channels,
            sample_format: PcmSampleFormat::F32,
            interleaved: false,
            channel_layout: ChannelLayoutKind::Standard,
        }
    }

    /// Discrete multichannel `f32` capture format (no speaker positions).
    #[must_use]
    pub const fn discrete_f32(sample_rate: f64, channels: u32) -> Self {
        Self {
            sample_rate,
            channels,
            sample_format: PcmSampleFormat::F32,
            interleaved: false,
            channel_layout: ChannelLayoutKind::DiscreteInOrder,
        }
    }

    /// Invalid/empty format placeholder (e.g. hardware reported no format).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            sample_rate: 0.0,
            channels: 0,
            sample_format: PcmSampleFormat::F32,
            interleaved: false,
            channel_layout: ChannelLayoutKind::Standard,
        }
    }

    /// Returns `true` when sample rate is positive/finite and channel count is non-zero.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.sample_rate.is_finite() && self.sample_rate > 0.0 && self.channels > 0
    }

    /// Returns `true` for discrete multichannel layouts that must select channel 0 directly.
    #[must_use]
    pub const fn is_discrete_multichannel(&self) -> bool {
        self.channels > 1 && matches!(self.channel_layout, ChannelLayoutKind::DiscreteInOrder)
    }
}

/// Planar normalized (`-1.0..=1.0`) PCM buffer paired with its source [`PcmAudioFormat`].
#[derive(Debug, Clone, PartialEq)]
pub struct PcmAudioBuffer {
    pub format: PcmAudioFormat,
    /// Planar channel vectors (`channels.len()` matches active channels).
    pub channels: Vec<Vec<f32>>,
}

impl PcmAudioBuffer {
    /// Creates a buffer from planar `f32` channel slices.
    #[must_use]
    pub fn from_planar_f32(format: PcmAudioFormat, channels: Vec<Vec<f32>>) -> Self {
        Self { format, channels }
    }

    /// Creates a buffer from interleaved `f32` samples.
    #[must_use]
    pub fn from_interleaved_f32(format: PcmAudioFormat, samples: &[f32]) -> Self {
        let ch_count = format.channels.max(1) as usize;
        let frames = samples.len() / ch_count;
        let mut channels: Vec<Vec<f32>> =
            (0..ch_count).map(|_| Vec::with_capacity(frames)).collect();
        for frame in samples.chunks_exact(ch_count) {
            for (ch, &sample) in frame.iter().enumerate() {
                channels[ch].push(sample);
            }
        }
        Self { format, channels }
    }

    /// Creates a buffer from interleaved signed 16-bit PCM samples.
    #[must_use]
    pub fn from_interleaved_i16(format: PcmAudioFormat, samples: &[i16]) -> Self {
        let ch_count = format.channels.max(1) as usize;
        let frames = samples.len() / ch_count;
        let mut channels: Vec<Vec<f32>> =
            (0..ch_count).map(|_| Vec::with_capacity(frames)).collect();
        for frame in samples.chunks_exact(ch_count) {
            for (ch, &sample) in frame.iter().enumerate() {
                channels[ch].push(f32::from(sample) / 32_768.0);
            }
        }
        Self { format, channels }
    }

    /// Creates a mono buffer from little-endian PCM16 bytes.
    #[must_use]
    pub fn from_le_pcm16_mono(sample_rate: f64, pcm: &[u8]) -> Self {
        let format = PcmAudioFormat {
            sample_rate,
            channels: 1,
            sample_format: PcmSampleFormat::I16,
            interleaved: true,
            channel_layout: ChannelLayoutKind::Standard,
        };
        let samples: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32_768.0)
            .collect();
        Self {
            format,
            channels: vec![samples],
        }
    }

    /// Number of audio frames (shortest channel length).
    #[must_use]
    pub fn frame_len(&self) -> usize {
        self.channels.iter().map(Vec::len).min().unwrap_or(0)
    }
}

/// Converts arbitrary PCM buffers to 24 kHz mono signed 16-bit samples.
#[derive(Debug, Clone)]
pub struct PcmConverter {
    input_format: PcmAudioFormat,
    channel_map: Option<Vec<usize>>,
}

impl PcmConverter {
    /// Target output format (24 kHz mono PCM16 interleaved).
    pub const OUTPUT_FORMAT: PcmAudioFormat = PcmAudioFormat::OUTPUT_24K_MONO_I16;

    /// Creates a converter for `input`, returning `None` if `input` is invalid.
    #[must_use]
    pub fn new(input: PcmAudioFormat) -> Option<Self> {
        if !input.is_valid() {
            return None;
        }
        // Discrete multichannel microphones have no speaker positions for a mono downmix.
        // Selecting channel 0 avoids silence/cross-channel bleed while leaving standard layouts
        // unchanged.
        let channel_map = if input.is_discrete_multichannel() {
            Some(vec![0])
        } else {
            None
        };
        Some(Self {
            input_format: input,
            channel_map,
        })
    }

    /// Source format this converter was constructed for.
    #[must_use]
    pub const fn input_format(&self) -> PcmAudioFormat {
        self.input_format
    }

    /// Optional explicit channel selection map (`Some(&[0])` for discrete multichannel mics).
    #[must_use]
    pub fn channel_map(&self) -> Option<&[usize]> {
        self.channel_map.as_deref()
    }

    /// Downmixes (or selects channel 0) and linearly resamples `buffer` to 24 kHz mono `i16`.
    #[must_use]
    pub fn convert(&mut self, buffer: &PcmAudioBuffer) -> Vec<i16> {
        let frames = buffer.frame_len();
        if frames == 0 || !buffer.format.is_valid() {
            return Vec::new();
        }
        let mono = self.downmix_mono(buffer, frames);
        let in_rate = buffer.format.sample_rate;
        let out_rate = Self::OUTPUT_FORMAT.sample_rate;
        if (in_rate - out_rate).abs() < f64::EPSILON {
            return mono.iter().copied().map(float_to_i16).collect();
        }
        let out_frames = ((frames as f64) * (out_rate / in_rate)).floor() as usize;
        if out_frames == 0 {
            return Vec::new();
        }
        let step = in_rate / out_rate;
        let last = frames - 1;
        let mut out = Vec::with_capacity(out_frames);
        for i in 0..out_frames {
            let src_pos = (i as f64) * step;
            let idx = src_pos.floor() as usize;
            let frac = (src_pos - idx as f64) as f32;
            let s0 = mono[idx.min(last)];
            let s1 = mono[(idx + 1).min(last)];
            out.push(float_to_i16(s0 + (s1 - s0) * frac));
        }
        out
    }

    fn downmix_mono<'a>(&self, buffer: &'a PcmAudioBuffer, frames: usize) -> Cow<'a, [f32]> {
        if let Some(ref map) = self.channel_map
            && let Some(&ch_idx) = map.first()
            && let Some(ch) = buffer.channels.get(ch_idx)
        {
            return Cow::Borrowed(&ch[..frames]);
        }
        let ch_count = buffer.channels.len();
        if ch_count == 1 {
            return Cow::Borrowed(&buffer.channels[0][..frames]);
        }
        let inv = 1.0 / (ch_count as f32);
        let mut mono = Vec::with_capacity(frames);
        for frame_idx in 0..frames {
            let sum: f32 = buffer.channels.iter().map(|ch| ch[frame_idx]).sum();
            mono.push(sum * inv);
        }
        Cow::Owned(mono)
    }
}

fn float_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let scaled = (sample.clamp(-1.0, 1.0) * 32_767.0).round();
    scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

/// Collects mono PCM16 samples and emits fixed-size little-endian chunks (20–40 ms).
#[derive(Debug, Clone)]
pub struct PcmChunker {
    samples_per_chunk: usize,
    pending: Vec<i16>,
}

impl Default for PcmChunker {
    fn default() -> Self {
        Self {
            samples_per_chunk: (SPEECH_FALLBACK_SAMPLE_RATE as usize) * 40 / 1000,
            pending: Vec::new(),
        }
    }
}

impl PcmChunker {
    /// Creates a chunker emitting `chunk_ms` (20..=40 ms) packets at `sample_rate` Hz.
    pub fn new(chunk_ms: u32, sample_rate: u32) -> Result<Self, VoiceError> {
        if !(20..=40).contains(&chunk_ms) {
            return Err(VoiceError::Packetizer(format!(
                "chunks must be 20-40 ms (got {chunk_ms} ms)"
            )));
        }
        if sample_rate == 0 {
            return Err(VoiceError::Packetizer("sample rate must be > 0".into()));
        }
        Ok(Self {
            samples_per_chunk: ((u64::from(sample_rate) * u64::from(chunk_ms)) / 1000) as usize,
            pending: Vec::new(),
        })
    }

    /// Number of mono `i16` samples in each emitted packet.
    #[must_use]
    pub const fn samples_per_chunk(&self) -> usize {
        self.samples_per_chunk
    }

    /// Byte length of each emitted little-endian PCM16 packet.
    #[must_use]
    pub const fn chunk_byte_len(&self) -> usize {
        self.samples_per_chunk * 2
    }

    /// Number of samples currently buffered waiting for a full chunk.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Pushes samples and returns all completed little-endian PCM16 chunks in order.
    pub fn push(&mut self, samples: &[i16]) -> Vec<Vec<u8>> {
        self.pending.extend_from_slice(samples);
        if self.samples_per_chunk == 0 || self.pending.len() < self.samples_per_chunk {
            return Vec::new();
        }
        let num_chunks = self.pending.len() / self.samples_per_chunk;
        let consume = num_chunks * self.samples_per_chunk;
        let mut out = Vec::with_capacity(num_chunks);
        for chunk in self.pending[..consume].chunks_exact(self.samples_per_chunk) {
            out.push(Self::little_endian(chunk));
        }
        self.pending.drain(..consume);
        out
    }

    /// Flushes any remaining partial chunk as little-endian PCM16 bytes.
    pub fn flush(&mut self) -> Option<Vec<u8>> {
        if self.pending.is_empty() {
            return None;
        }
        let bytes = Self::little_endian(&self.pending);
        self.pending.clear();
        Some(bytes)
    }

    /// Encodes signed 16-bit samples as packed little-endian bytes.
    #[must_use]
    pub fn little_endian(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }
}

/// RMS and normalized dBFS level helpers driving UI listening rings.
pub struct AudioLevel;

impl AudioLevel {
    /// Root-mean-square amplitude in `0.0..=1.0`.
    #[must_use]
    pub fn rms(samples: &[i16]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples
            .iter()
            .map(|&v| {
                let f = f64::from(v) / 32_768.0;
                f * f
            })
            .sum();
        (sum / (samples.len() as f64)).sqrt()
    }

    /// Linearly maps dBFS `-50.0..=0.0` to `0.0..=1.0`.
    #[must_use]
    pub fn level(samples: &[i16]) -> f64 {
        let r = Self::rms(samples);
        if r <= 0.0 {
            return 0.0;
        }
        let db = 20.0 * r.log10();
        ((db + 50.0) / 50.0).clamp(0.0, 1.0)
    }
}

/// OS microphone capture authorization status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicPermissionStatus {
    NotDetermined,
    Restricted,
    Denied,
    Authorized,
}

/// Requests microphone access without opening an audio capture stream.
pub struct MicrophonePermission {
    status: MicPermissionStatus,
    requesting: bool,
    read_status: Arc<dyn Fn() -> MicPermissionStatus + Send + Sync>,
    request: Arc<dyn Fn() -> BoxFuture<'static, bool> + Send + Sync>,
}

impl MicrophonePermission {
    /// Creates a permission controller with injected status reader and async prompt function.
    #[must_use]
    pub fn new(
        read_status: Arc<dyn Fn() -> MicPermissionStatus + Send + Sync>,
        request: Arc<dyn Fn() -> BoxFuture<'static, bool> + Send + Sync>,
    ) -> Self {
        let status = read_status();
        Self {
            status,
            requesting: false,
            read_status,
            request,
        }
    }

    #[must_use]
    pub const fn status(&self) -> MicPermissionStatus {
        self.status
    }

    #[must_use]
    pub const fn is_requesting(&self) -> bool {
        self.requesting
    }

    /// Re-reads the OS authorization status.
    pub fn refresh(&mut self) -> MicPermissionStatus {
        let current = (self.read_status)();
        if current != self.status {
            self.status = current;
        }
        self.status
    }

    /// Prompts once when `NotDetermined`, otherwise invokes `open_settings`.
    pub async fn resolve<F: FnOnce()>(&mut self, open_settings: F) {
        if self.requesting {
            return;
        }
        self.refresh();
        if self.status != MicPermissionStatus::NotDetermined {
            open_settings();
            return;
        }
        self.requesting = true;
        let _ = (self.request)().await;
        self.requesting = false;
        self.refresh();
    }
}

/// Chunk callback emitting 20–40 ms little-endian PCM16 packets.
pub type ChunkCallback = Arc<dyn Fn(Vec<u8>) + Send + Sync>;

/// Meter callback emitting normalized `0.0..=1.0` RMS dBFS levels.
pub type LevelCallback = Arc<dyn Fn(f64) + Send + Sync>;

/// Raw tap callback invoked on the audio thread.
pub type MicTapCallback = Arc<dyn Fn(&PcmAudioBuffer) + Send + Sync>;

/// Microphone streaming contract driven by app state or fakes in tests.
pub trait MicrophoneStreaming: Send + Sync {
    fn set_on_chunk(&self, cb: Option<ChunkCallback>);
    fn set_on_level(&self, cb: Option<LevelCallback>);
    fn device_id(&self) -> Option<u32>;
    fn set_device_id(&self, device_id: Option<u32>);
    fn start(&self) -> Result<(), VoiceError>;
    fn stop(&self);
}

/// Low-level audio input node underneath [`MicStreamer`].
pub trait MicInput: Send + Sync {
    /// Installs the bus 0 tap and returns the format it was installed with.
    fn install_tap(&self, device_id: Option<u32>, on_buffer: MicTapCallback) -> PcmAudioFormat;
    fn start(&self) -> Result<(), VoiceError>;
    fn stop(&self);
    fn remove_tap(&self);
}

struct MicStreamerState {
    generation: u64,
    converter: Option<PcmConverter>,
    chunker: PcmChunker,
    on_chunk: Option<ChunkCallback>,
    on_level: Option<LevelCallback>,
    running: bool,
    device_id: Option<u32>,
}

/// Microphone -> 24 kHz mono PCM16 chunk streamer.
///
/// Preserves upstream safety invariants:
/// - **Stop-before-remove-tap** (public #2285): `stop()` advances the run generation first, stops
///   the engine before removing the tap, and only flushes the tail after any in-flight tap
///   callback completes.
/// - **Failed-start cleanup**: if `input.start()` fails, the tap is removed immediately so the
///   next `start()` never collides with a stale bus 0 tap.
/// - **Hardware tap format** (public #1207): [`Self::tap_format`] prefers valid hardware input
///   format over the node's cached output format.
pub struct MicStreamer {
    input: Arc<dyn MicInput>,
    state: Arc<Mutex<MicStreamerState>>,
}

impl MicStreamer {
    /// Creates a new streamer wrapping `input`.
    #[must_use]
    pub fn new(input: Arc<dyn MicInput>) -> Self {
        Self {
            input,
            state: Arc::new(Mutex::new(MicStreamerState {
                generation: 0,
                converter: None,
                chunker: PcmChunker::default(),
                on_chunk: None,
                on_level: None,
                running: false,
                device_id: None,
            })),
        }
    }

    /// Selects the tap installation format: input hardware format when valid, else node format.
    #[must_use]
    pub fn tap_format(hardware: PcmAudioFormat, node: PcmAudioFormat) -> PcmAudioFormat {
        if hardware.is_valid() { hardware } else { node }
    }

    /// Returns `true` while the stream is running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        lock_unpoison(&self.state).running
    }

    /// Feeds a synthetic buffer directly through the converter and chunker (for tests).
    pub fn handle(&self, buffer: &PcmAudioBuffer) {
        let mut guard = lock_unpoison(&self.state);
        Self::process_locked(&mut guard, buffer);
    }

    fn tap_state(state: &Arc<Mutex<MicStreamerState>>, buffer: &PcmAudioBuffer, generation: u64) {
        let mut guard = lock_unpoison(state);
        if guard.generation != generation {
            return;
        }
        Self::process_locked(&mut guard, buffer);
    }

    fn process_locked(guard: &mut MicStreamerState, buffer: &PcmAudioBuffer) {
        if guard.converter.is_none() {
            guard.converter = PcmConverter::new(buffer.format);
        }
        let samples = match guard.converter.as_mut() {
            Some(converter) => converter.convert(buffer),
            None => return,
        };
        if samples.is_empty() {
            return;
        }
        if let Some(ref on_level) = guard.on_level {
            on_level(AudioLevel::level(&samples));
        }
        let chunks = guard.chunker.push(&samples);
        if let Some(ref on_chunk) = guard.on_chunk {
            for chunk in chunks {
                on_chunk(chunk);
            }
        }
    }
}

impl MicrophoneStreaming for MicStreamer {
    fn set_on_chunk(&self, cb: Option<ChunkCallback>) {
        lock_unpoison(&self.state).on_chunk = cb;
    }

    fn set_on_level(&self, cb: Option<LevelCallback>) {
        lock_unpoison(&self.state).on_level = cb;
    }

    fn device_id(&self) -> Option<u32> {
        lock_unpoison(&self.state).device_id
    }

    fn set_device_id(&self, device_id: Option<u32>) {
        lock_unpoison(&self.state).device_id = device_id;
    }

    fn start(&self) -> Result<(), VoiceError> {
        let (generation, device_id) = {
            let mut guard = lock_unpoison(&self.state);
            if guard.running {
                return Ok(());
            }
            guard.generation = guard.generation.wrapping_add(1);
            guard.chunker = PcmChunker::default();
            guard.converter = None;
            (guard.generation, guard.device_id)
        };

        let weak = Arc::downgrade(&self.state);
        let fmt = self.input.install_tap(
            device_id,
            Arc::new(move |buffer: &PcmAudioBuffer| {
                if let Some(state) = weak.upgrade() {
                    Self::tap_state(&state, buffer, generation);
                }
            }),
        );

        {
            let mut guard = lock_unpoison(&self.state);
            if guard.converter.is_none() {
                guard.converter = PcmConverter::new(fmt);
            }
        }

        if let Err(err) = self.input.start() {
            // Left in place, this tap would make the next start install a duplicate tap on bus 0.
            self.input.remove_tap();
            let mut guard = lock_unpoison(&self.state);
            guard.generation = guard.generation.wrapping_add(1);
            guard.converter = None;
            return Err(err);
        }

        lock_unpoison(&self.state).running = true;
        Ok(())
    }

    fn stop(&self) {
        {
            let mut guard = lock_unpoison(&self.state);
            if !guard.running {
                return;
            }
            guard.running = false;
            guard.generation = guard.generation.wrapping_add(1);
        }
        // Stop engine before removing the tap so no render cycle races teardown.
        self.input.stop();
        self.input.remove_tap();
        let (tail, on_chunk) = {
            let mut guard = lock_unpoison(&self.state);
            let tail = guard.chunker.flush();
            guard.converter = None;
            (tail, guard.on_chunk.clone())
        };
        if let (Some(tail), Some(cb)) = (tail, on_chunk) {
            cb(tail);
        }
    }
}

/// Pure, clock-injected watchdog detecting missing PCM callbacks during active capture.
///
/// Any PCM callback counts (including silence); only missing callbacks trigger a stall warning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicrophoneAudioWatch {
    timeout: f64,
    started_at: Option<f64>,
    last_pcm: Option<f64>,
    warned: bool,
}

impl Default for MicrophoneAudioWatch {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TIMEOUT_SECS)
    }
}

impl MicrophoneAudioWatch {
    /// Default silence-free callback stall threshold in seconds.
    pub const DEFAULT_TIMEOUT_SECS: f64 = 2.0;

    #[must_use]
    pub const fn new(timeout_secs: f64) -> Self {
        Self {
            timeout: timeout_secs,
            started_at: None,
            last_pcm: None,
            warned: false,
        }
    }

    #[must_use]
    pub const fn timeout(&self) -> f64 {
        self.timeout
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.started_at.is_some()
    }

    pub fn start(&mut self, now_secs: f64) {
        self.started_at = Some(now_secs);
        self.last_pcm = None;
        self.warned = false;
    }

    pub fn stop(&mut self) {
        self.started_at = None;
        self.last_pcm = None;
        self.warned = false;
    }

    /// Records an arriving PCM callback. Returns `true` strictly when ending a warned stall.
    pub fn pcm(&mut self, now_secs: f64) -> bool {
        if self.started_at.is_none() {
            return false;
        }
        self.last_pcm = Some(now_secs);
        let recovered = self.warned;
        self.warned = false;
        recovered
    }

    /// Seconds elapsed during an active warned stall, or `None` when healthy/inactive.
    #[must_use]
    pub fn stalled_for(&self, now_secs: f64) -> Option<f64> {
        let start = self.started_at?;
        if !self.warned {
            return None;
        }
        Some(now_secs - self.last_pcm.unwrap_or(start))
    }

    /// Returns `true` once per stall when elapsed time since start/last callback reaches `timeout`.
    pub fn check(&mut self, now_secs: f64) -> bool {
        let Some(start) = self.started_at else {
            return false;
        };
        if self.warned {
            return false;
        }
        if now_secs - self.last_pcm.unwrap_or(start) >= self.timeout {
            self.warned = true;
            return true;
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    struct FakeRecognizer {
        on_device: bool,
        allowed: bool,
        result: Result<String, OnDeviceSpeechError>,
        heard: Mutex<Vec<Vec<u8>>>,
    }

    impl FakeRecognizer {
        fn new(
            on_device: bool,
            allowed: bool,
            result: Result<String, OnDeviceSpeechError>,
        ) -> Self {
            Self {
                on_device,
                allowed,
                result,
                heard: Mutex::new(Vec::new()),
            }
        }

        fn heard(&self) -> Vec<Vec<u8>> {
            lock_unpoison(&self.heard).clone()
        }
    }

    impl OnDeviceRecognizer for FakeRecognizer {
        fn supports_on_device(&self, _locale: &str) -> bool {
            self.on_device
        }

        fn authorize(&self) -> BoxFuture<'_, bool> {
            let allowed = self.allowed;
            Box::pin(async move { allowed })
        }

        fn transcribe<'a>(
            &'a self,
            pcm: &'a [u8],
            _locale: &'a str,
        ) -> BoxFuture<'a, Result<String, OnDeviceSpeechError>> {
            lock_unpoison(&self.heard).push(pcm.to_vec());
            let result = self.result.clone();
            Box::pin(async move { result })
        }
    }

    #[derive(Default)]
    struct RecordingSystemSink {
        spoken: Mutex<Vec<SpeechUtterance>>,
        stops: Mutex<usize>,
    }

    impl SystemSpeechSink for RecordingSystemSink {
        fn enqueue(&self, utterance: SpeechUtterance) {
            lock_unpoison(&self.spoken).push(utterance);
        }

        fn stop_immediate(&self) {
            *lock_unpoison(&self.stops) += 1;
        }
    }

    #[derive(Default)]
    struct RecordingPcmSink {
        chunks: Mutex<Vec<Vec<u8>>>,
        flushes: Mutex<usize>,
    }

    impl PcmSink for RecordingPcmSink {
        fn play(&self, pcm: &[u8]) {
            lock_unpoison(&self.chunks).push(pcm.to_vec());
        }

        fn flush(&self) {
            *lock_unpoison(&self.flushes) += 1;
        }
    }

    struct FakeMicInput {
        calls: Mutex<Vec<&'static str>>,
        taps: Mutex<Vec<MicTapCallback>>,
        fail_start: AtomicBool,
        format: PcmAudioFormat,
    }

    impl FakeMicInput {
        fn new(format: PcmAudioFormat) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                taps: Mutex::new(Vec::new()),
                fail_start: AtomicBool::new(false),
                format,
            }
        }

        fn calls(&self) -> Vec<&'static str> {
            lock_unpoison(&self.calls).clone()
        }

        fn last_tap(&self) -> MicTapCallback {
            lock_unpoison(&self.taps)
                .last()
                .expect("tap installed")
                .clone()
        }
    }

    impl MicInput for FakeMicInput {
        fn install_tap(
            &self,
            _device_id: Option<u32>,
            on_buffer: MicTapCallback,
        ) -> PcmAudioFormat {
            lock_unpoison(&self.calls).push("installTap");
            lock_unpoison(&self.taps).push(on_buffer);
            self.format
        }

        fn start(&self) -> Result<(), VoiceError> {
            lock_unpoison(&self.calls).push("start");
            if self.fail_start.load(Ordering::Acquire) {
                return Err(VoiceError::AudioDevice("fake start failure".into()));
            }
            Ok(())
        }

        fn stop(&self) {
            lock_unpoison(&self.calls).push("stop");
        }

        fn remove_tap(&self) {
            lock_unpoison(&self.calls).push("removeTap");
        }
    }

    fn sine_buffer(format: PcmAudioFormat, frames: usize, freq_hz: f32) -> PcmAudioBuffer {
        let mut ch0 = Vec::with_capacity(frames);
        for i in 0..frames {
            let phase =
                2.0 * std::f32::consts::PI * freq_hz * (i as f32) / (format.sample_rate as f32);
            ch0.push(0.25 * phase.sin());
        }
        let mut channels = vec![ch0];
        for _ in 1..format.channels {
            channels.push(vec![0.0; frames]);
        }
        PcmAudioBuffer::from_planar_f32(format, channels)
    }

    #[tokio::test]
    async fn speech_fallback_order_and_selection_rules() {
        assert_eq!(
            SpeechFallback::ORDER,
            [
                SpeechFallbackPath::Configured,
                SpeechFallbackPath::DownloadedLocal,
                SpeechFallbackPath::OnDevice,
                SpeechFallbackPath::SetUp,
            ]
        );
        let ok = FakeRecognizer::new(true, true, Ok("open browser".into()));
        let denied = FakeRecognizer::new(true, false, Ok("open browser".into()));
        let no_local = FakeRecognizer::new(false, true, Ok("open browser".into()));

        assert_eq!(
            SpeechFallback::choose(true, Some(&ok), "en-US", true).await,
            SpeechFallbackChoice::OnDevice
        );
        assert_eq!(
            SpeechFallback::choose(false, Some(&ok), "en-US", true).await,
            SpeechFallbackChoice::SetUp
        );
        assert_eq!(
            SpeechFallback::choose(true, None, "en-US", true).await,
            SpeechFallbackChoice::SetUp
        );
        assert_eq!(
            SpeechFallback::choose(true, Some(&ok), "en-US", false).await,
            SpeechFallbackChoice::SetUp
        );
        assert_eq!(
            SpeechFallback::choose(true, Some(&denied), "en-US", true).await,
            SpeechFallbackChoice::SetUp
        );
        assert_eq!(
            SpeechFallback::choose(true, Some(&no_local), "xx", true).await,
            SpeechFallbackChoice::SetUp
        );
        assert!(no_local.heard().is_empty());
    }

    #[test]
    fn on_device_request_and_pcm_buffer_validation() {
        let req = OnDeviceRecognitionRequest::on_device("en-US");
        assert!(req.is_on_device_only());
        assert!(req.requires_on_device_recognition);
        assert!(!req.should_report_partial_results);

        let pcm = PcmChunker::little_endian(&[1, -2, 300]);
        let buf = Pcm16MonoBuffer::from_le_pcm16(&pcm).expect("valid buffer");
        assert_eq!(buf.sample_rate, 24_000);
        assert_eq!(buf.channels, 1);
        assert_eq!(buf.samples, vec![1, -2, 300]);
        assert!(Pcm16MonoBuffer::from_le_pcm16(&[]).is_none());
        assert!(Pcm16MonoBuffer::from_le_pcm16(&[0x01]).is_none());

        assert_eq!(SpeechFallback::locale("fr", "en-US"), "fr");
        assert_eq!(SpeechFallback::locale("", "en-GB"), "en-GB");
        assert_eq!(SpeechFallback::MAX_BYTES, 120 * 24_000 * 2);

        let once = Once::new();
        assert!(once.take());
        assert!(!once.take());
        assert!(once.is_taken());
    }

    #[tokio::test]
    async fn push_to_talk_fallback_buffer_lifecycle() {
        let mut buf = PushToTalkFallbackBuffer::with_max_bytes(8);
        buf.begin_talk();
        buf.send_audio(&PcmChunker::little_endian(&[100, -100, 200]));
        buf.send_audio(&PcmChunker::little_endian(&[50, 77]));
        buf.end_audio();
        buf.send_audio(&PcmChunker::little_endian(&[999])); // ignored after release
        assert_eq!(buf.len(), 8);

        let rec = FakeRecognizer::new(true, true, Ok("open terminal".into()));
        let text = resolve_audio_error_fallback(true, Some(&rec), "", "en-US", &mut buf)
            .await
            .expect("ok");
        assert_eq!(text.as_deref(), Some("open terminal"));
        assert_eq!(
            rec.heard(),
            vec![PcmChunker::little_endian(&[100, -100, 200, 50])]
        );
        assert!(buf.is_empty());

        buf.begin_talk();
        buf.send_audio(&PcmChunker::little_endian(&[7]));
        buf.end_audio();
        let skipped = resolve_audio_error_fallback(false, Some(&rec), "", "en-US", &mut buf)
            .await
            .expect("ok");
        assert_eq!(skipped, None);

        let empty_rec = FakeRecognizer::new(true, true, Ok("   ".into()));
        let err = resolve_audio_error_fallback(true, Some(&empty_rec), "", "en-US", &mut buf).await;
        assert_eq!(err, Err(OnDeviceSpeechError::NothingHeard));
    }

    #[test]
    fn system_speech_and_factory_behavior() {
        let sys_sink = Arc::new(RecordingSystemSink::default());
        let pcm_sink = Arc::new(RecordingPcmSink::default());

        let off = SpeechFactory::make(
            &SpeechSettings::default(),
            || None,
            sys_sink.clone(),
            pcm_sink.clone(),
            None,
        );
        assert!(off.is_none());

        let settings =
            SpeechSettings::new(true, SpeechEngineKind::OpenAi, Some("nova".into()), 0.5);
        let fallback_to_sys = SpeechFactory::make(
            &settings,
            || Some("   ".into()),
            sys_sink.clone(),
            pcm_sink.clone(),
            None,
        )
        .expect("engine");
        assert_eq!(fallback_to_sys.name(), "system");
        fallback_to_sys.speak("   ");
        fallback_to_sys.speak("  hello world\n");
        fallback_to_sys.stop();

        let spoken = lock_unpoison(&sys_sink.spoken);
        assert_eq!(spoken.len(), 1);
        assert_eq!(spoken[0].text, "hello world");
        assert_eq!(*lock_unpoison(&sys_sink.stops), 1);

        assert!((SpeechSettings::openai_speed_for_rate(0.0) - 0.5).abs() < 1e-9);
        assert!((SpeechSettings::openai_speed_for_rate(0.5) - 1.0).abs() < 1e-9);
        assert!((SpeechSettings::openai_speed_for_rate(1.0) - 2.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn openai_speech_chunks_and_falls_back_on_error() {
        let pcm_sink = Arc::new(RecordingPcmSink::default());
        let sys_sink = Arc::new(RecordingSystemSink::default());
        let fallback: Arc<dyn SpeechEngine> =
            Arc::new(SystemSpeech::new(None, 0.5, sys_sink.clone()));

        let fetch: OpenAiFetchFn = Arc::new(|_req, _key| {
            let first = vec![1u8; OpenAiSpeech::CHUNK_BYTES + 10];
            let second = vec![2u8; 3]; // total trailing 13 bytes -> 12 even bytes played
            Box::pin(futures_util::stream::iter(vec![Ok(first), Ok(second)]))
        });
        let speech = OpenAiSpeech::new(
            "secret-key",
            "alloy",
            0.5,
            pcm_sink.clone(),
            Some(fallback.clone()),
            fetch,
        );
        let req = speech.request_for("hi");
        let keys: Vec<String> = req
            .to_json_body()
            .as_object()
            .expect("object")
            .keys()
            .cloned()
            .collect();
        assert_eq!(
            keys,
            vec!["input", "model", "response_format", "speed", "voice"]
        );

        speech.enqueue_for_drain("hi");
        speech.drain_now().await;
        {
            let chunks = lock_unpoison(&pcm_sink.chunks);
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks[0].len(), OpenAiSpeech::CHUNK_BYTES);
            assert_eq!(chunks[1].len(), 12);
        }

        // Error before any chunk played triggers on_error (without key) and local fallback.
        let errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let errors_cb = errors.clone();
        let failing_fetch: OpenAiFetchFn = Arc::new(|_req, _key| {
            Box::pin(futures_util::stream::iter(vec![Err(
                OpenAiFetchError::Status(401),
            )]))
        });
        let failing = OpenAiSpeech::new(
            "super-secret-never-logged",
            "alloy",
            0.5,
            pcm_sink.clone(),
            Some(fallback),
            failing_fetch,
        );
        failing.set_on_error(Some(Arc::new(move |msg| {
            lock_unpoison(&errors_cb).push(msg);
        })));
        failing.enqueue_for_drain("fallback line");
        failing.drain_now().await;

        let err_list = lock_unpoison(&errors);
        assert_eq!(err_list.len(), 1);
        assert!(err_list[0].contains("HTTP 401"));
        assert!(!err_list[0].contains("super-secret-never-logged"));
        assert_eq!(lock_unpoison(&sys_sink.spoken).len(), 1);
        assert_eq!(lock_unpoison(&sys_sink.spoken)[0].text, "fallback line");

        failing.stop();
        assert_eq!(*lock_unpoison(&pcm_sink.flushes), 1);
    }

    #[test]
    fn discrete_multichannel_and_resampling_rates() {
        for channels in [3_u32, 9_u32] {
            let format = PcmAudioFormat::discrete_f32(48_000.0, channels);
            let input = sine_buffer(format, 4_800, 440.0);
            let mut conv = PcmConverter::new(format).expect("converter");
            assert_eq!(conv.channel_map(), Some(&[0][..]));
            let samples = conv.convert(&input);
            assert!(samples.len() >= 960);
            assert!(AudioLevel::rms(&samples) > 0.1);

            // Non-zero data in channels 1.. must not leak into mono capture.
            let mut chs = vec![vec![0.0_f32; 4_800]];
            for _ in 1..channels {
                chs.push(vec![0.25_f32; 4_800]);
            }
            let silent_buf = PcmAudioBuffer::from_planar_f32(format, chs);
            let silent = conv.convert(&silent_buf);
            assert!(!silent.is_empty());
            assert!(AudioLevel::rms(&silent) < 0.001);
        }

        let node = PcmAudioFormat::standard_f32(44_100.0, 1);
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let hw = PcmAudioFormat::standard_f32(rate, 1);
            let tap = MicStreamer::tap_format(hw, node);
            assert!((tap.sample_rate - rate).abs() < f64::EPSILON);
            let frames = (rate / 10.0) as usize;
            let input = sine_buffer(tap, frames, 440.0);
            let samples = PcmConverter::new(tap).expect("conv").convert(&input);
            assert!(samples.len() >= 960);
            assert!(AudioLevel::rms(&samples) > 0.1);
        }
        assert_eq!(MicStreamer::tap_format(PcmAudioFormat::empty(), node), node);
    }

    #[test]
    fn mic_streamer_stop_ordering_and_in_flight_tap_safety() {
        let format = PcmAudioFormat::standard_f32(24_000.0, 1);
        let input = Arc::new(FakeMicInput::new(format));
        let mic = MicStreamer::new(input.clone());

        mic.start().expect("start");
        mic.stop();
        assert_eq!(
            input.calls(),
            vec!["installTap", "start", "stop", "removeTap"]
        );
        assert!(!mic.is_running());
        mic.stop();
        assert_eq!(input.calls().len(), 4);

        // Failed start removes tap so subsequent start succeeds.
        let input2 = Arc::new(FakeMicInput::new(format));
        input2.fail_start.store(true, Ordering::Release);
        let mic2 = MicStreamer::new(input2.clone());
        assert!(mic2.start().is_err());
        assert_eq!(input2.calls(), vec!["installTap", "start", "removeTap"]);
        assert!(!mic2.is_running());
        input2.fail_start.store(false, Ordering::Release);
        mic2.start().expect("retry start");
        assert!(mic2.is_running());
        mic2.stop();

        // In-flight tap finishes its full chunk before stop flushes the tail.
        let input3 = Arc::new(FakeMicInput::new(format));
        let mic3 = Arc::new(MicStreamer::new(input3.clone()));
        let sizes = Arc::new(Mutex::new(Vec::<usize>::new()));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let first = Arc::new(AtomicBool::new(true));
        let sizes_cb = sizes.clone();
        let entered_cb = entered.clone();
        let release_cb = release.clone();
        let first_cb = first.clone();
        mic3.set_on_chunk(Some(Arc::new(move |chunk| {
            if first_cb.swap(false, Ordering::AcqRel) {
                entered_cb.wait();
                release_cb.wait();
            }
            lock_unpoison(&sizes_cb).push(chunk.len());
        })));
        mic3.start().expect("start");
        let tap = input3.last_tap();
        let buf = sine_buffer(format, 1_500, 440.0);

        let tap_handle = std::thread::spawn({
            let buf = buf.clone();
            move || tap(&buf)
        });
        entered.wait();

        let mic_stop = mic3.clone();
        let stop_handle = std::thread::spawn(move || mic_stop.stop());
        release.wait();

        tap_handle.join().expect("tap join");
        stop_handle.join().expect("stop join");

        let full_chunk = PcmChunker::default().chunk_byte_len();
        let got = lock_unpoison(&sizes).clone();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], full_chunk);
        assert!(got[1] > 0 && got[1] < full_chunk);

        // Stale queued callback after stop emits nothing.
        let stale_tap = input3.last_tap();
        stale_tap(&buf);
        assert_eq!(lock_unpoison(&sizes).clone(), got);
    }

    #[tokio::test]
    async fn microphone_permission_and_audio_watch() {
        let current = Arc::new(Mutex::new(MicPermissionStatus::NotDetermined));
        let prompts = Arc::new(Mutex::new(0usize));
        let opened = Arc::new(Mutex::new(0usize));

        let cur_read = current.clone();
        let cur_req = current.clone();
        let prompts_req = prompts.clone();
        let mut perm = MicrophonePermission::new(
            Arc::new(move || *lock_unpoison(&cur_read)),
            Arc::new(move || {
                let cur = cur_req.clone();
                let prompts = prompts_req.clone();
                Box::pin(async move {
                    *lock_unpoison(&prompts) += 1;
                    *lock_unpoison(&cur) = MicPermissionStatus::Authorized;
                    true
                })
            }),
        );
        perm.resolve(|| *lock_unpoison(&opened) += 1).await;
        assert_eq!(*lock_unpoison(&prompts), 1);
        assert_eq!(*lock_unpoison(&opened), 0);
        assert_eq!(perm.status(), MicPermissionStatus::Authorized);

        perm.resolve(|| *lock_unpoison(&opened) += 1).await;
        assert_eq!(*lock_unpoison(&prompts), 1);
        assert_eq!(*lock_unpoison(&opened), 1);

        let mut watch = MicrophoneAudioWatch::new(2.0);
        watch.start(10.0);
        assert!(!watch.check(11.9));
        assert!(watch.check(12.0));
        assert_eq!(watch.stalled_for(12.5), Some(2.5));
        assert!(!watch.check(15.0)); // once per stall
        assert!(watch.pcm(16.0)); // recovers once
        assert_eq!(watch.stalled_for(16.0), None);
        assert!(!watch.pcm(16.1));
        assert!(!watch.check(17.9));
        assert!(watch.check(18.1));
        watch.stop();
        assert!(!watch.check(30.0));
        assert!(!watch.pcm(30.1));
    }
}
