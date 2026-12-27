//! Native two-way spoken Text-to-Speech coordinator for SkyStrike.
//!
//! Synthesizes assistant responses (`say(...)`, `done(...)`, `ask(...)`) into uncompressed PCM16
//! via built-in Windows WinRT `SpeechSynthesizer` (zero external subprocesses) with SAPI5 voice
//! discovery, routes PCM audio through [`WasapiRenderStream`] so [`PlaybackMatch`] and
//! [`TranscriptEcho`] stay synchronized, and immediately flushes playback on `"stop"` barge-in
//! or `Esc×2`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::VoiceError;
use crate::echo::{PlaybackMatch, TranscriptEcho};
use crate::wasapi::WasapiRenderStream;

/// Selectable TTS backend strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsBackend {
    /// Built-in Windows WinRT OneCore voices (`SpeechSynthesizer`), zero download required.
    #[default]
    WindowsNative,
    /// Optional local Kokoro-82M ONNX slot when cached; falls back cleanly to Windows native voices.
    KokoroOnnx,
}

/// Discovered Windows TTS voice descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVoiceInfo {
    pub id: String,
    pub display_name: String,
    pub language: String,
}

/// Lists installed Windows TTS voices without spawning external tools or shell processes.
pub fn enumerate_tts_voices() -> Vec<TtsVoiceInfo> {
    #[cfg(windows)]
    {
        use windows::Media::SpeechSynthesis::SpeechSynthesizer;
        use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};

        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        }
        let Ok(list) = SpeechSynthesizer::AllVoices() else {
            return default_fallback_voice();
        };
        let count = list.Size().unwrap_or(0);
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            if let Ok(voice) = list.GetAt(idx) {
                let id = voice.Id().map(|h| h.to_string()).unwrap_or_default();
                let display_name = voice
                    .DisplayName()
                    .map(|h| h.to_string())
                    .unwrap_or_else(|_| format!("Voice #{idx}"));
                let language = voice
                    .Language()
                    .map(|h| h.to_string())
                    .unwrap_or_else(|_| "en-US".to_string());
                if !id.is_empty() {
                    out.push(TtsVoiceInfo {
                        id,
                        display_name,
                        language,
                    });
                }
            }
        }
        if out.is_empty() {
            default_fallback_voice()
        } else {
            out
        }
    }
    #[cfg(not(windows))]
    {
        default_fallback_voice()
    }
}

fn default_fallback_voice() -> Vec<TtsVoiceInfo> {
    vec![TtsVoiceInfo {
        id: "default".to_string(),
        display_name: "System Default Voice".to_string(),
        language: "en-US".to_string(),
    }]
}

/// Synthesizes `text` into `(sample_rate_hz, mono_pcm16)` via native WinRT `SpeechSynthesizer`.
pub fn synthesize_text_to_pcm16(
    text: &str,
    preferred_voice_id: Option<&str>,
) -> Result<(u32, Vec<i16>), VoiceError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((24_000, Vec::new()));
    }

    #[cfg(windows)]
    {
        use crate::packetizer::decode_wav_pcm16;
        use windows::Media::SpeechSynthesis::SpeechSynthesizer;
        use windows::Storage::Streams::DataReader;
        use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};
        use windows::core::HSTRING;

        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        }

        let synth = SpeechSynthesizer::new().map_err(|e| {
            VoiceError::AudioDevice(format!("WinRT SpeechSynthesizer::new failed: {e}"))
        })?;

        if let Some(wanted) = preferred_voice_id
            && !wanted.is_empty()
            && wanted != "default"
            && let Ok(voices) = SpeechSynthesizer::AllVoices()
        {
            let count = voices.Size().unwrap_or(0);
            for i in 0..count {
                if let Ok(v) = voices.GetAt(i) {
                    let vid = v.Id().map(|h| h.to_string()).unwrap_or_default();
                    let vname = v.DisplayName().map(|h| h.to_string()).unwrap_or_default();
                    if vid == wanted || vname.eq_ignore_ascii_case(wanted) {
                        let _ = synth.SetVoice(&v);
                        break;
                    }
                }
            }
        }

        let htext = HSTRING::from(trimmed);
        let stream = synth
            .SynthesizeTextToStreamAsync(&htext)
            .map_err(|e| VoiceError::AudioDevice(format!("SynthesizeTextToStreamAsync: {e}")))?
            .join()
            .map_err(|e| {
                VoiceError::AudioDevice(format!("SynthesizeTextToStreamAsync join: {e}"))
            })?;

        let size = stream
            .Size()
            .map_err(|e| VoiceError::AudioDevice(format!("SpeechSynthesisStream::Size: {e}")))?
            as usize;
        if size == 0 {
            return Ok((24_000, Vec::new()));
        }

        let input = stream
            .GetInputStreamAt(0)
            .map_err(|e| VoiceError::AudioDevice(format!("GetInputStreamAt(0): {e}")))?;
        let reader = DataReader::CreateDataReader(&input)
            .map_err(|e| VoiceError::AudioDevice(format!("CreateDataReader: {e}")))?;
        reader
            .LoadAsync(size as u32)
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::LoadAsync: {e}")))?
            .join()
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::LoadAsync join: {e}")))?;

        let mut wav_bytes = vec![0u8; size];
        reader
            .ReadBytes(&mut wav_bytes)
            .map_err(|e| VoiceError::AudioDevice(format!("DataReader::ReadBytes: {e}")))?;

        decode_wav_pcm16(&wav_bytes)
    }

    #[cfg(not(windows))]
    {
        let _ = preferred_voice_id;
        Ok((24_000, Vec::new()))
    }
}

/// Thread-safe two-way spoken speaker managing WASAPI playback, `PlaybackMatch` echo cancel,
/// `TranscriptEcho` self-speech suppression, mute toggle, and voice selection.
pub struct VoiceSpeaker {
    render: Arc<WasapiRenderStream>,
    playback_match: Arc<Mutex<PlaybackMatch>>,
    transcript_echo: Arc<Mutex<TranscriptEcho>>,
    muted: Arc<AtomicBool>,
    selected_voice_id: Arc<Mutex<Option<String>>>,
    last_spoken: Arc<Mutex<Option<String>>>,
    epoch: Instant,
}

impl VoiceSpeaker {
    /// Creates a live [`VoiceSpeaker`] sharing echo/barge-in trackers with the voice recognizer.
    pub fn new(
        render: Arc<WasapiRenderStream>,
        playback_match: Arc<Mutex<PlaybackMatch>>,
        transcript_echo: Arc<Mutex<TranscriptEcho>>,
    ) -> Self {
        Self {
            render,
            playback_match,
            transcript_echo,
            muted: Arc::new(AtomicBool::new(false)),
            selected_voice_id: Arc::new(Mutex::new(None)),
            last_spoken: Arc::new(Mutex::new(None)),
            epoch: Instant::now(),
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
        if muted {
            self.stop_speaking();
        }
    }

    pub fn selected_voice_id(&self) -> Option<String> {
        self.selected_voice_id.lock().ok().and_then(|g| g.clone())
    }

    pub fn set_voice_id(&self, voice_id: Option<String>) {
        if let Ok(mut g) = self.selected_voice_id.lock() {
            *g = voice_id;
        }
    }

    pub fn last_spoken_text(&self) -> Option<String> {
        self.last_spoken.lock().ok().and_then(|g| g.clone())
    }

    pub fn playback_match(&self) -> Arc<Mutex<PlaybackMatch>> {
        Arc::clone(&self.playback_match)
    }

    pub fn transcript_echo(&self) -> Arc<Mutex<TranscriptEcho>> {
        Arc::clone(&self.transcript_echo)
    }

    pub fn now_secs(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    /// Streams raw realtime audio (e.g. OpenAI Realtime `24 kHz` / WebRTC `48 kHz` audio track)
    /// directly to WASAPI speaker output with automatic [`PlaybackMatch`] echo tracking.
    pub fn push_realtime_pcm16(&self, sample_rate_hz: u32, samples: &[i16]) {
        if self.is_muted() || samples.is_empty() {
            return;
        }
        self.render.enqueue_pcm16(sample_rate_hz, samples);
    }

    /// Records the spoken text for [`TranscriptEcho`] suppression and speaks it on a background
    /// synthesis worker thread so caller/HUD loops remain strictly non-blocking.
    pub fn speak_async(&self, text: impl Into<String>) {
        let text = text.into();
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(mut last) = self.last_spoken.lock() {
            *last = Some(trimmed.clone());
        }
        if let Ok(mut echo) = self.transcript_echo.lock() {
            echo.record_tts(&trimmed, self.now_secs());
        }
        if self.is_muted() {
            return;
        }

        let render = Arc::clone(&self.render);
        let muted = Arc::clone(&self.muted);
        let gen_before = render.generation();
        let voice = self.selected_voice_id();

        let _ = std::thread::Builder::new()
            .name("skystrike-tts-speak".into())
            .spawn(move || {
                if muted.load(Ordering::Relaxed) {
                    return;
                }
                if let Ok((rate, pcm)) = synthesize_text_to_pcm16(&trimmed, voice.as_deref())
                    && !muted.load(Ordering::Relaxed)
                    && render.generation() == gen_before
                {
                    render.enqueue_pcm16(rate, &pcm);
                }
            });
    }

    /// Immediately stops all queued TTS / realtime voice playback (e.g. `"stop"` barge-in or `Esc×2`).
    pub fn stop_speaking(&self) {
        self.render.flush_immediate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_speaker_records_echo_streams_pcm_and_barge_in_flushes() {
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let te = Arc::new(Mutex::new(TranscriptEcho::new()));
        let render = Arc::new(WasapiRenderStream::open_headless(Arc::clone(&pm)));
        let speaker = VoiceSpeaker::new(Arc::clone(&render), Arc::clone(&pm), Arc::clone(&te));

        speaker.push_realtime_pcm16(24_000, &vec![2000i16; 480]);
        assert!(render.queued_samples() > 0);

        speaker.stop_speaking();
        assert_eq!(render.queued_samples(), 0);

        speaker.set_muted(true);
        speaker.speak_async("Opening Notepad application right now.");
        assert_eq!(
            speaker.last_spoken_text().as_deref(),
            Some("Opening Notepad application right now.")
        );
        let is_echo = speaker.transcript_echo().lock().unwrap().is_self_echo(
            "opening notepad application right now",
            speaker.now_secs() + 0.05,
        );
        assert!(is_echo);

        let voices = enumerate_tts_voices();
        assert!(!voices.is_empty());
    }
}
