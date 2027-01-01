//! `skystrike-voice`: Handy-powered multi-engine local STT (Parakeet V3 INT8, Moonshine Base,
//! Whisper fallback), Silero/Earshot neural VAD + in-process CPU `SmartTurn` EoT + adaptive timing
//! (`260 ms` shortcut + `120 ms` early-STT + `1.0 s` partial-intent triggers), KittenTTS-2 Nano &
//! native TTS, 20 ms Opus/PCM16 packetizer, fast Rust `PlaybackMatch` & `TranscriptEcho` +
//! sample-accurate `HeardPrefix` barge-in & `-12 dB` ducking, 48 kHz dual-source `AudioMixer`,
//! WASAPI hotplug supervision on Windows, and cross-platform `cpal` audio on Linux/macOS.

pub mod barge_in;
pub mod echo;
pub mod engine;
pub mod fast_parakeet;
pub mod kitten_tts;
pub mod local_bridge;
pub mod mixer;
pub mod models;
pub mod neural_vad;
pub mod packetizer;
pub mod playback;
pub mod smart_turn;
pub mod supervise;
pub mod tts;
pub mod vad;
pub mod wasapi;

pub use barge_in::{
    CaptureGate, FractionalAudioCodec, HeardPrefix, PlaybackAckCapabilities, PlaybackAckFrame,
    PlaybackAckTracker, PlaybackCursorTracker, PlaybackDucker, PlaybackKey, PlaybackPosition,
    PlaybackPrecision, RemotePcmStreamValidator, SentenceCursor, SentenceSpeech,
    duck_playback_samples, has_tool_delta, heard_prefix, speech_text, strip_private_tags,
};
pub use mixer::{AudioMixer, MixerPrivacyState, SessionClock};
pub use smart_turn::{
    DownloadRetryPolicy, SmartTurnBackend, SmartTurnConfig, SmartTurnDecision, SmartTurnDetector,
    SmartTurnFeatures, SmartTurnOnnxModel, SmartTurnRingWindow, SmartTurnStatus,
    VerifiedDownloadRetry, verify_loaded_ort_module,
};
pub use supervise::{
    AudioDrops, AudioTopologyConfig, AudioTopologyGuard, MicHealth, MicrophoneDiagnostics,
    SampleCursor, VoiceDeviceState, WasapiFailureKind, WasapiStreamError, WasapiSupervisePolicy,
    measure_microphone, negotiate_capture_format, supervise_capture,
};

use thiserror::Error;

/// Errors returned by `skystrike-voice` audio, VAD, echo-cancel, and local-model pipelines.
#[derive(Debug, Error)]
pub enum VoiceError {
    #[error("WASAPI audio device error: {0}")]
    AudioDevice(String),
    #[error("audio encoding/packetizer error: {0}")]
    Packetizer(String),
    #[error("voice engine: {0}")]
    Bridge(String),
}
