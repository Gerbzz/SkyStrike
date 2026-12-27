//! `skystrike-voice`: Handy-powered multi-engine local STT (Parakeet V3 INT8, Moonshine Base,
//! Whisper fallback), Silero/Earshot neural VAD + adaptive timing (`260 ms` shortcut + `120 ms`
//! early-STT + `1.0 s` partial-intent triggers), native Windows two-way TTS, 20 ms Opus/PCM16
//! packetizer, fast Rust `PlaybackMatch` & `TranscriptEcho` barge-in suppression, and WASAPI I/O.

pub mod echo;
pub mod engine;
pub mod local_bridge;
pub mod models;
pub mod neural_vad;
pub mod packetizer;
pub mod tts;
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
