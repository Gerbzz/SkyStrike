//! `skystrike-voice`: WASAPI capture/playback, adaptive VAD (`260 ms` shortcut + `120 ms`
//! early-STT + `1.0 s` partial-intent triggers), 20 ms Opus/PCM16 packetizer, fast Rust
//! `PlaybackMatch` & `TranscriptEcho` barge-in suppression, and local RTX 4060 GPU / HTTP bridge.

pub mod echo;
pub mod local_bridge;
pub mod packetizer;
pub mod vad;
pub mod wasapi;

use thiserror::Error;

/// Errors returned by `skystrike-voice` audio, VAD, echo-cancel, and local-model pipelines.
#[derive(Debug, Error)]
pub enum VoiceError {
    #[error("WASAPI audio device error: {0}")]
    AudioDevice(String),
    #[error("audio encoding/packetizer error: {0}")]
    Packetizer(String),
    #[error("local speech/LLM bridge error: {0}")]
    Bridge(String),
}
