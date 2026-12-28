//! `skystrike-voice`: Handy-powered multi-engine local STT (Parakeet V3 INT8, Moonshine Base,
//! Whisper fallback), Silero/Earshot neural VAD + adaptive timing (`260 ms` shortcut + `120 ms`
//! early-STT + `1.0 s` partial-intent triggers), native Windows two-way TTS, 20 ms Opus/PCM16
//! packetizer, fast Rust `PlaybackMatch` & `TranscriptEcho` barge-in suppression, and WASAPI I/O.

pub mod echo;
pub mod engine;
pub mod fast_parakeet;
pub mod ff_audio_sources;
pub mod ff_audio_vad_tests;
pub mod ff_languages;
pub mod ff_live_echo;
pub mod ff_local_speech;
pub mod ff_on_device_stt;
pub mod ff_stt_router;
pub mod ff_utterance;
pub mod ff_vad_state;
pub mod ff_voice_bargein;
pub mod ff_voice_loop;
pub mod kitten_tts;
pub mod local_bridge;
pub mod models;
pub mod neural_vad;
pub mod os_audio;
pub mod os_on_device;
pub mod os_speech;
pub mod os_voice_back;
pub mod os_wave;
pub mod os_wave_view;
pub mod os_whisper;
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
    #[error("voice engine: {0}")]
    Bridge(String),
}
