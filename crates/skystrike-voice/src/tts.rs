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
    /// Local KittenTTS-2 Nano (`24 kHz`, 17M INT8 ONNX on CPU, 10 neural English voices).
    KittenOnnx,
    /// Reserved for future use.
    KokoroOnnx,
}

/// Discovered Windows TTS voice descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVoiceInfo {
    pub id: String,
    pub display_name: String,
    pub language: String,
}

/// Lists available TTS voices: installed KittenTTS-2 Nano neural voices first, followed by
/// built-in Windows WinRT voices (zero external subprocesses).
pub fn enumerate_tts_voices() -> Vec<TtsVoiceInfo> {
    let mut out = Vec::new();
    let root = crate::models::default_models_root();
    if crate::kitten_tts::is_ready_in(&root) {
        out.extend(crate::kitten_tts::kitten_voice_catalog());
    }
    #[cfg(windows)]
    {
        use windows::Media::SpeechSynthesis::SpeechSynthesizer;
        let _com = crate::wasapi::audio_com_scope();
        if let Ok(list) = SpeechSynthesizer::AllVoices() {
            let count = list.Size().unwrap_or(0);
            out.reserve(count as usize);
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
        }
    }
    out
}

/// Synthesizes `text` into `(sample_rate_hz, mono_pcm16)` via KittenTTS-2 Nano ONNX when a
/// `kitten:*` voice is selected (falling back cleanly to Windows WinRT if unavailable), or
/// directly via native WinRT `SpeechSynthesizer` for Windows voices.
pub fn synthesize_text_to_pcm16(
    text: &str,
    preferred_voice_id: Option<&str>,
) -> Result<(u32, Vec<i16>), VoiceError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((24_000, Vec::new()));
    }

    if let Some(id) = preferred_voice_id.filter(|id| crate::kitten_tts::is_kitten_voice_id(id)) {
        match crate::kitten_tts::synthesize_pcm16_cached(trimmed, id, 1.0) {
            Ok((rate, pcm, _metrics)) if !pcm.is_empty() => return Ok((rate, pcm)),
            Ok(_) => return Ok((crate::kitten_tts::KITTEN_SAMPLE_RATE_HZ, Vec::new())),
            Err(err) => {
                tracing::warn!(%err, voice = id, "KittenTTS synthesis failed; falling back to Windows native TTS");
            }
        }
    }

    synthesize_windows_native_pcm16(trimmed, preferred_voice_id)
}

fn synthesize_windows_native_pcm16(
    trimmed: &str,
    preferred_voice_id: Option<&str>,
) -> Result<(u32, Vec<i16>), VoiceError> {
    #[cfg(windows)]
    {
        use crate::packetizer::decode_wav_pcm16;
        use windows::Media::SpeechSynthesis::SpeechSynthesizer;
        use windows::Storage::Streams::DataReader;
        use windows::core::HSTRING;

        let _com = crate::wasapi::audio_com_scope();

        let synth = SpeechSynthesizer::new().map_err(|e| {
            VoiceError::AudioDevice(format!("WinRT SpeechSynthesizer::new failed: {e}"))
        })?;

        if let Some(wanted) = preferred_voice_id.filter(|id| {
            !id.is_empty() && *id != "default" && !crate::kitten_tts::is_kitten_voice_id(id)
        }) {
            let voices = SpeechSynthesizer::AllVoices()
                .map_err(|e| VoiceError::AudioDevice(format!("Cannot enumerate voices: {e}")))?;
            let voice = (0..voices.Size().unwrap_or_default())
                .filter_map(|i| voices.GetAt(i).ok())
                .find(|v| {
                    v.Id().is_ok_and(|id| id == wanted)
                        || v.DisplayName()
                            .is_ok_and(|name| name.to_string().eq_ignore_ascii_case(wanted))
                })
                .ok_or_else(|| {
                    VoiceError::AudioDevice("Selected voice is no longer available".into())
                })?;
            synth
                .SetVoice(&voice)
                .map_err(|e| VoiceError::AudioDevice(format!("Cannot select voice: {e}")))?;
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
        self.muted.load(Ordering::Acquire)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Release);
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
        let generation = self.render.generation();
        if self.is_muted() || samples.is_empty() {
            return;
        }
        self.render
            .enqueue_realtime(sample_rate_hz, samples, generation);
    }

    /// Fire-and-forget entry point for existing callers.
    pub fn speak_async(&self, text: impl Into<String>) {
        let _ = self.start_reply(text);
    }

    /// Await synthesis and actual WASAPI drain, for example for a setup sample.
    /// Muted, cancelled and headless replies never return success.
    pub fn speak_and_wait(
        &self,
        text: impl Into<String>,
    ) -> impl Future<Output = Result<(), VoiceError>> + Send + 'static {
        // Capture the generation before the waiter can be scheduled. A Stop
        // between scheduling and first poll must invalidate this reply too.
        let reply = self.start_reply(text);
        async move {
            reply?
                .await
                .map_err(|_| VoiceError::AudioDevice("Speech worker stopped".into()))?
        }
    }

    fn start_reply(
        &self,
        text: impl Into<String>,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<(), VoiceError>>, VoiceError> {
        let generation = self.render.generation();
        if self.is_muted() {
            return Err(VoiceError::AudioDevice("Spoken replies are muted".into()));
        }
        if !self.render.can_play() {
            return Err(VoiceError::AudioDevice("No active speaker endpoint".into()));
        }
        let text = text.into().trim().to_owned();
        if text.is_empty() {
            return Err(VoiceError::AudioDevice("Empty spoken reply".into()));
        }
        let render = Arc::downgrade(&self.render);
        let muted = Arc::clone(&self.muted);
        let record = self.playback_recorder(generation);
        let voice = self.selected_voice_id();
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("skystrike-tts-speak".into())
            .spawn(move || {
                let cancelled = || VoiceError::AudioDevice("Speech playback interrupted".into());
                let play = || {
                    if muted.load(Ordering::Acquire) {
                        return Err(cancelled());
                    }
                    let (rate, pcm) = synthesize_text_to_pcm16(&text, voice.as_deref())?;
                    if rate == 0 || pcm.is_empty() {
                        return Err(VoiceError::AudioDevice(
                            "Speech synthesis returned no audio".into(),
                        ));
                    }
                    if muted.load(Ordering::Acquire) {
                        return Err(cancelled());
                    }
                    let played = render
                        .upgrade()
                        .and_then(|stream| stream.enqueue_reply(rate, &pcm, generation))
                        .ok_or_else(cancelled)?;
                    // Flushing, render failure and stream shutdown disconnect
                    // all outstanding replies, without holding the stream open.
                    played.recv().map_err(|_| cancelled())?;
                    record(text).then_some(()).ok_or_else(cancelled)
                };
                let _ = tx.send(play());
            })
            .map_err(|e| VoiceError::AudioDevice(format!("Cannot start speech worker: {e}")))?;
        Ok(rx)
    }

    fn playback_recorder(&self, generation: u64) -> impl FnOnce(String) -> bool + Send + 'static {
        let last_spoken = Arc::clone(&self.last_spoken);
        let transcript_echo = Arc::clone(&self.transcript_echo);
        let epoch = self.epoch;
        let muted = Arc::clone(&self.muted);
        let render = Arc::downgrade(&self.render);
        move |text| {
            let Ok(mut echo) = transcript_echo.lock() else {
                return false;
            };
            let Ok(mut last) = last_spoken.lock() else {
                return false;
            };
            if muted.load(Ordering::Acquire)
                || render
                    .upgrade()
                    .is_none_or(|r| r.generation() != generation)
            {
                return false;
            }
            echo.record_tts(&text, epoch.elapsed().as_secs_f64());
            *last = Some(text);
            true
        }
    }

    /// Immediately stops all queued TTS / realtime voice playback (e.g. `"stop"` barge-in or `Esc×2`).
    pub fn stop_speaking(&self) {
        self.render.flush_immediate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn headless_and_muted_samples_never_report_playback() {
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let render = Arc::new(WasapiRenderStream::open_headless(Arc::clone(&pm)));
        let speaker = VoiceSpeaker::new(
            Arc::clone(&render),
            pm,
            Arc::new(Mutex::new(TranscriptEcho::new())),
        );
        assert!(speaker.speak_and_wait("Headless").await.is_err());
        speaker.set_muted(true);
        let err = speaker.speak_and_wait("Muted").await.unwrap_err();
        assert!(err.to_string().contains("muted"));
        assert_eq!(render.queued_samples(), 0);
        assert_eq!(speaker.last_spoken_text(), None);
    }

    #[test]
    fn muted_replies_never_update_telemetry_or_echo() {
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
        assert_eq!(speaker.last_spoken_text(), None);
        assert_eq!(render.queued_samples(), 0);
        let is_echo = speaker.transcript_echo().lock().unwrap().is_self_echo(
            "opening notepad application right now",
            speaker.now_secs() + 0.05,
        );
        assert!(!is_echo);
        speaker.set_muted(false);
        let finished = speaker.playback_recorder(render.generation());
        let interrupted = speaker.playback_recorder(render.generation());
        finished("Previously spoken sentence played successfully".into());
        assert!(te.lock().unwrap().is_self_echo(
            "Previously spoken sentence played successfully",
            speaker.now_secs()
        ));
        speaker.set_muted(true);
        speaker.set_muted(false);
        interrupted("Cancelled during synthesis".into());
        speaker.set_muted(true);
        speaker.speak_async("Muted reply");
        assert_eq!(
            speaker.last_spoken_text().as_deref(),
            Some("Previously spoken sentence played successfully")
        );

        let voices = enumerate_tts_voices();
        assert!(voices.iter().all(|v| !v.id.is_empty() && v.id != "default"));
    }

    #[test]
    fn repeated_voice_enumeration_across_transient_threads_keeps_mta_alive() {
        for _ in 0..3 {
            let voices = std::thread::spawn(enumerate_tts_voices).join().unwrap();
            assert!(voices.iter().all(|v| !v.id.is_empty() && v.id != "default"));
        }
    }
}
