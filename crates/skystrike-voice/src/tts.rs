//! Native two-way spoken Text-to-Speech coordinator for SkyStrike.
//!
//! Synthesizes assistant responses (`say(...)`, `done(...)`, `ask(...)`) into uncompressed PCM16
//! via built-in Windows WinRT `SpeechSynthesizer` (zero external subprocesses) with SAPI5 voice
//! discovery, routes PCM audio through [`WasapiRenderStream`] so [`PlaybackMatch`] and
//! [`TranscriptEcho`] stay synchronized, and immediately flushes playback on `"stop"` barge-in
//! or `Esc×2`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::VoiceError;
use crate::echo::{PlaybackMatch, TranscriptEcho};
use crate::wasapi::WasapiRenderStream;

const SHORT_REPLY_MAX_WORDS: usize = 5;
const SHORT_REPLY_MAX_CHARS: usize = 36;
const COMMA_SPLIT_MIN_WORDS: usize = 4;
const COMMA_SPLIT_MIN_CHARS: usize = 32;
/// Brief natural breath pause (`25 ms`) inserted before streamed KittenTTS clauses #2..N.
const STREAM_INTER_CLAUSE_GAP_MS: u64 = 25;

fn has_spoken_content(s: &str) -> bool {
    s.chars().any(char::is_alphanumeric)
}

fn ends_with_abbreviation(s: &str) -> bool {
    let trimmed = s
        .trim_end()
        .trim_end_matches(['"', '\'', '\u{201D}', '\u{2019}', ')', ']']);
    let Some(without_dot) = trimmed.strip_suffix('.') else {
        return false;
    };
    let last_word = without_dot
        .rsplit(|c: char| {
            c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '\u{201C}' | '\u{2018}')
        })
        .next()
        .unwrap_or("");
    matches!(
        last_word.to_ascii_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" | "etc" | "e.g" | "i.e"
    )
}

/// Splits multi-sentence or long assistant replies into natural spoken clauses for low-latency
/// streaming synthesis.
///
/// - Short replies (`<= 5` words AND `<= 36` chars) are returned unchanged as a single clause
///   with zero split overhead.
/// - Breaks on sentence terminators (`. `, `! `, `? `), newlines, `; `, and `: ` (preserving
///   common abbreviations, decimals, version numbers, times, and paths).
/// - Breaks on `, ` once the accumulated clause already has `>= 4` words and `>= 32` chars.
/// - Never emits empty or punctuation-only fragments.
pub fn split_tts_clauses(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if !has_spoken_content(trimmed) {
        return Vec::new();
    }
    if trimmed.chars().count() <= SHORT_REPLY_MAX_CHARS
        && trimmed.split_whitespace().count() <= SHORT_REPLY_MAX_WORDS
    {
        return vec![trimmed.to_owned()];
    }

    let mut clauses = Vec::new();
    let mut cur = String::new();
    let mut chars = trimmed.chars().peekable();

    let flush = |clauses: &mut Vec<String>, cur: &mut String| {
        let part = cur.trim();
        if has_spoken_content(part) {
            clauses.push(part.to_owned());
        }
        cur.clear();
    };

    while let Some(c) = chars.next() {
        match c {
            '\n' | '\r' => flush(&mut clauses, &mut cur),
            ch if ch.is_whitespace() => {
                if !cur.is_empty() {
                    cur.push(ch);
                }
            }
            '.' | '!' | '?' => {
                cur.push(c);
                while chars
                    .peek()
                    .is_some_and(|&nc| matches!(nc, '.' | '!' | '?'))
                {
                    if let Some(nc) = chars.next() {
                        cur.push(nc);
                    }
                }
                while chars.peek().is_some_and(|&nc| {
                    matches!(nc, '"' | '\'' | '\u{201D}' | '\u{2019}' | ')' | ']')
                }) {
                    if let Some(nc) = chars.next() {
                        cur.push(nc);
                    }
                }
                if chars.peek().is_some_and(|nc| nc.is_whitespace())
                    && !ends_with_abbreviation(&cur)
                {
                    flush(&mut clauses, &mut cur);
                }
            }
            ';' | ':' => {
                cur.push(c);
                if chars.peek().is_some_and(|nc| nc.is_whitespace()) {
                    flush(&mut clauses, &mut cur);
                }
            }
            ',' => {
                let ready_to_break = chars.peek().is_some_and(|nc| nc.is_whitespace()) && {
                    let candidate = cur.trim();
                    candidate.chars().count() >= COMMA_SPLIT_MIN_CHARS
                        && candidate.split_whitespace().count() >= COMMA_SPLIT_MIN_WORDS
                };
                cur.push(',');
                if ready_to_break {
                    flush(&mut clauses, &mut cur);
                }
            }
            other => cur.push(other),
        }
    }
    flush(&mut clauses, &mut cur);
    clauses
}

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
        if let Some((pcm, rate)) = crate::kitten_tts::lookup_cached_tts_clip(id, trimmed)
            && rate > 0
            && !pcm.is_empty()
        {
            return Ok((rate, pcm));
        }
        match crate::kitten_tts::synthesize_pcm16_with_voice(trimmed, id, 1.0) {
            Ok((rate, pcm, _metrics)) if !pcm.is_empty() => return Ok((rate, pcm)),
            Ok(_) => return Ok((crate::kitten_tts::KITTEN_SAMPLE_RATE_HZ, Vec::new())),
            Err(err) => {
                tracing::warn!(%err, voice = id, "KittenTTS synthesis failed; falling back to Windows native TTS");
            }
        }
    }

    synthesize_windows_native_pcm16(trimmed, preferred_voice_id)
}

#[cfg_attr(not(windows), allow(unused_variables))]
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
        let _ = self.start_reply(text, None);
    }

    /// Await synthesis and actual WASAPI drain, for example for a setup sample.
    /// Muted, cancelled and headless replies never return success.
    pub fn speak_and_wait(
        &self,
        text: impl Into<String>,
    ) -> impl Future<Output = Result<(), VoiceError>> + Send + 'static {
        // Capture the generation before the waiter can be scheduled. A Stop
        // between scheduling and first poll must invalidate this reply too.
        let reply = self.start_reply(text, None);
        async move {
            reply?
                .await
                .map_err(|_| VoiceError::AudioDevice("Speech worker stopped".into()))?
        }
    }

    /// Capture one render generation for the whole answer. Only complete sentences
    /// with a drained WASAPI receipt advance the caller's cursor.
    pub fn speak_tracked(
        &self,
        text: String,
        cursor: Arc<Mutex<crate::barge_in::SentenceCursor>>,
    ) -> impl Future<Output = Result<(), VoiceError>> + Send + 'static {
        let reply = self.start_reply(text, Some(cursor));
        async move {
            reply?
                .await
                .map_err(|_| VoiceError::AudioDevice("Speech worker stopped".into()))?
        }
    }
    fn start_reply(
        &self,
        text: impl Into<String>,
        cursor: Option<Arc<Mutex<crate::barge_in::SentenceCursor>>>,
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
        let record_echo = self.echo_recorder(generation);
        let record = self.playback_recorder(generation);
        let voice = self.selected_voice_id();
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("skystrike-tts-speak".into())
            .spawn(move || {
                let result = (|| {
                    let mut rest = text.as_str();
                    let mut echo = Some(record_echo);
                    while !rest.trim().is_empty() {
                        let part = if cursor.is_some() {
                            crate::barge_in::extract_next_sentence(rest, true).unwrap_or(rest)
                        } else {
                            rest
                        };
                        let samples = speak_reply_blocking(
                            part.trim().to_owned(),
                            voice.as_deref(),
                            generation,
                            &render,
                            &muted,
                            |_| {
                                if let Some(rec) = echo.take() {
                                    rec(&text);
                                }
                            },
                        )?;
                        if muted.load(Ordering::Acquire)
                            || render
                                .upgrade()
                                .is_none_or(|r| r.generation() != generation)
                        {
                            return Err(interrupted_err());
                        }
                        if let Some(cursor) = &cursor {
                            cursor
                                .lock()
                                .map_err(|_| interrupted_err())?
                                .push_sentence(samples, part.to_owned());
                        }
                        rest = &rest[part.len()..];
                    }
                    record(text).then_some(()).ok_or_else(interrupted_err)
                })();
                let _ = tx.send(result);
            })
            .map_err(|e| VoiceError::AudioDevice(format!("Cannot start speech worker: {e}")))?;
        Ok(rx)
    }

    fn echo_recorder(&self, generation: u64) -> impl FnOnce(&str) + Send + 'static {
        let transcript_echo = Arc::clone(&self.transcript_echo);
        let epoch = self.epoch;
        let muted = Arc::clone(&self.muted);
        let render = Arc::downgrade(&self.render);
        move |text| {
            let Ok(mut echo) = transcript_echo.lock() else {
                return;
            };
            if muted.load(Ordering::Acquire)
                || render
                    .upgrade()
                    .is_none_or(|r| r.generation() != generation)
            {
                return;
            }
            echo.record_tts(text, epoch.elapsed().as_secs_f64());
        }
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

fn interrupted_err() -> VoiceError {
    VoiceError::AudioDevice("Speech playback interrupted".into())
}

fn speak_reply_blocking(
    text: String,
    voice: Option<&str>,
    generation: u64,
    render: &Weak<WasapiRenderStream>,
    muted: &AtomicBool,
    record_echo: impl FnOnce(&str),
) -> Result<usize, VoiceError> {
    let reported_samples =
        |n: usize, hz: u32| n.saturating_mul(24_000).div_ceil(hz.max(1) as usize);
    let is_cancelled = || {
        muted.load(Ordering::Acquire)
            || render
                .upgrade()
                .is_none_or(|stream| stream.generation() != generation)
    };
    if is_cancelled() {
        return Err(interrupted_err());
    }

    // Clause-level streaming synthesis for KittenTTS when >= 2 clauses:
    // synthesize clause #1 and enqueue immediately for ~150-250 ms TTFA, then
    // synthesize & enqueue clauses #2..N while clause #1 is already playing.
    // Check the 0 ms RAM static clip bank FIRST to bypass ONNX synthesis and inter-clause gaps.
    if let Some(kitten_id) = voice.filter(|id| crate::kitten_tts::is_kitten_voice_id(id)) {
        if let Some((pcm, rate)) = crate::kitten_tts::lookup_cached_tts_clip(kitten_id, &text)
            && rate > 0
            && !pcm.is_empty()
        {
            if is_cancelled() {
                return Err(interrupted_err());
            }
            let played = render
                .upgrade()
                .and_then(|stream| stream.enqueue_reply(rate, &pcm, generation))
                .ok_or_else(interrupted_err)?;
            record_echo(&text);
            played.recv().map_err(|_| interrupted_err())?;
            return Ok(reported_samples(pcm.len(), rate));
        }

        let clauses = split_tts_clauses(&text);
        if clauses.len() >= 2 {
            let mut record_echo = Some(record_echo);
            let mut samples = 0usize;
            let final_played = stream_clauses_with(
                &text,
                &clauses,
                &is_cancelled,
                |clause| {
                    if let Some((pcm, rate)) =
                        crate::kitten_tts::lookup_cached_tts_clip(kitten_id, clause)
                        && rate > 0
                        && !pcm.is_empty()
                    {
                        return Ok((rate, pcm));
                    }
                    crate::kitten_tts::synthesize_pcm16_with_voice(clause, kitten_id, 1.0)
                        .map(|(rate, pcm, _metrics)| (rate, pcm))
                },
                |remaining| synthesize_windows_native_pcm16(remaining, None),
                |rate, pcm, is_first| {
                    samples = samples.saturating_add(reported_samples(pcm.len(), rate));
                    let receipt = render
                        .upgrade()
                        .and_then(|stream| stream.enqueue_reply(rate, pcm, generation))?;
                    if is_first && let Some(rec) = record_echo.take() {
                        rec(&text);
                    }
                    Some(receipt)
                },
            )?;
            final_played.recv().map_err(|_| interrupted_err())?;
            return Ok(samples);
        }
    }

    let (rate, pcm) = synthesize_text_to_pcm16(&text, voice)?;
    if rate == 0 || pcm.is_empty() {
        return Err(VoiceError::AudioDevice(
            "Speech synthesis returned no audio".into(),
        ));
    }
    if is_cancelled() {
        return Err(interrupted_err());
    }
    let played = render
        .upgrade()
        .and_then(|stream| stream.enqueue_reply(rate, &pcm, generation))
        .ok_or_else(interrupted_err)?;
    record_echo(&text);
    // Flushing, render failure and stream shutdown disconnect
    // all outstanding replies, without holding the stream open.
    played.recv().map_err(|_| interrupted_err())?;
    Ok(reported_samples(pcm.len(), rate))
}

/// Synthesizes and enqueues `clauses` one-by-one in order, checking `is_cancelled` before and
/// after every clause so `"stop"` barge-in aborts immediately, and returns the final clause's
/// playback receipt.
fn stream_clauses_with<R>(
    full_text: &str,
    clauses: &[String],
    is_cancelled: &impl Fn() -> bool,
    mut synth_clause: impl FnMut(&str) -> Result<(u32, Vec<i16>), VoiceError>,
    mut synth_fallback: impl FnMut(&str) -> Result<(u32, Vec<i16>), VoiceError>,
    mut enqueue: impl FnMut(u32, &[i16], bool) -> Option<R>,
) -> Result<R, VoiceError> {
    let mut last_receipt: Option<R> = None;

    for (idx, clause) in clauses.iter().enumerate() {
        if is_cancelled() {
            return Err(interrupted_err());
        }

        match synth_clause(clause) {
            Ok((rate, pcm)) => {
                if rate == 0 || pcm.is_empty() {
                    continue;
                }
                if is_cancelled() {
                    return Err(interrupted_err());
                }
                let is_first = last_receipt.is_none();
                let receipt = if is_first {
                    enqueue(rate, &pcm, true)
                } else {
                    let gap = ((u64::from(rate) * STREAM_INTER_CLAUSE_GAP_MS) / 1000) as usize;
                    let mut padded = Vec::with_capacity(gap + pcm.len());
                    padded.resize(gap, 0);
                    padded.extend_from_slice(&pcm);
                    enqueue(rate, &padded, false)
                }
                .ok_or_else(interrupted_err)?;
                last_receipt = Some(receipt);
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    clause = idx,
                    "KittenTTS clause synthesis failed; falling back to Windows native TTS"
                );
                if is_cancelled() {
                    return Err(interrupted_err());
                }
                let is_first = last_receipt.is_none();
                let remaining = if is_first {
                    full_text.to_owned()
                } else {
                    clauses[idx..].join(" ")
                };
                let (rate, pcm) = synth_fallback(&remaining)?;
                if rate == 0 || pcm.is_empty() {
                    break;
                }
                if is_cancelled() {
                    return Err(interrupted_err());
                }
                let receipt = enqueue(rate, &pcm, is_first).ok_or_else(interrupted_err)?;
                last_receipt = Some(receipt);
                break;
            }
        }
    }

    last_receipt.ok_or_else(|| VoiceError::AudioDevice("Speech synthesis returned no audio".into()))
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

    #[test]
    fn split_tts_clauses_keeps_short_single_clause_unchanged() {
        let short_one = "Opening Google Chrome now.";
        assert_eq!(split_tts_clauses(short_one), vec![short_one]);

        let short_two = "Done. Clicked the export button.";
        assert_eq!(split_tts_clauses(short_two), vec![short_two]);

        // Single sentence without internal terminators stays intact even past 5 words.
        let single_sentence = "One two three four five six seven eight nine ten.";
        assert_eq!(split_tts_clauses(single_sentence), vec![single_sentence]);

        // Multi-sentence replies exceeding 5 words / 36 chars stream by clause.
        let six_words = "Done. Now opening Google Chrome today.";
        assert_eq!(
            split_tts_clauses(six_words),
            vec!["Done.", "Now opening Google Chrome today."]
        );
    }

    #[test]
    fn split_tts_clauses_splits_multi_sentence_and_preserves_special_tokens() {
        let reply = "Opening Google Chrome now. Let me know what you want to search for.";
        assert_eq!(
            split_tts_clauses(reply),
            vec![
                "Opening Google Chrome now.",
                "Let me know what you want to search for.",
            ]
        );

        let mixed = "Dr. Smith opened v0.4.4 at 10:30! Did it load cleanly? Next step: verify audio; then save.\nAll checks passed.";
        let clauses = split_tts_clauses(mixed);
        assert_eq!(
            clauses,
            vec![
                "Dr. Smith opened v0.4.4 at 10:30!",
                "Did it load cleanly?",
                "Next step:",
                "verify audio;",
                "then save.",
                "All checks passed.",
            ]
        );

        // Exact word preservation.
        let original_words: Vec<&str> = mixed.split_whitespace().collect();
        let clause_words: Vec<&str> = clauses.iter().flat_map(|c| c.split_whitespace()).collect();
        assert_eq!(clause_words, original_words);
    }

    #[test]
    fn split_tts_clauses_breaks_long_comma_clauses_only_past_threshold() {
        let long_commas = "I scanned your entire desktop window carefully, found the orange upload button near the top right corner, and moved the pointer right onto it.";
        let clauses = split_tts_clauses(long_commas);
        assert_eq!(
            clauses,
            vec![
                "I scanned your entire desktop window carefully,",
                "found the orange upload button near the top right corner,",
                "and moved the pointer right onto it.",
            ]
        );
        let original_words: Vec<&str> = long_commas.split_whitespace().collect();
        let clause_words: Vec<&str> = clauses.iter().flat_map(|c| c.split_whitespace()).collect();
        assert_eq!(clause_words, original_words);

        // Short leading comma (< 4 words / < 32 chars) must NOT split early.
        let short_lead =
            "Yes, I am opening your browser window right now so you can review the latest report.";
        assert_eq!(split_tts_clauses(short_lead), vec![short_lead]);
    }

    #[test]
    fn split_tts_clauses_handles_empty_whitespace_and_punctuation_only() {
        assert!(split_tts_clauses("").is_empty());
        assert!(split_tts_clauses("   \n\t\r\n  ").is_empty());
        assert!(split_tts_clauses("... ! ? ; : ,").is_empty());

        let noisy =
            "Opening Google Chrome now.   ! ?  \n\n  Let me know what you want to search for.";
        let clauses = split_tts_clauses(noisy);
        assert_eq!(
            clauses,
            vec![
                "Opening Google Chrome now.",
                "Let me know what you want to search for.",
            ]
        );
        assert!(clauses.iter().all(|c| has_spoken_content(c)));
    }

    #[test]
    fn stream_clauses_enqueues_first_clause_immediately_and_aborts_on_barge_in() {
        let reply = "Opening Google Chrome now. Let me know what you want to search for. I can also open your bookmarks.";
        let clauses = split_tts_clauses(reply);
        assert_eq!(clauses.len(), 3);

        // 1) Verify clause #0 is enqueued BEFORE clause #1 is even synthesized, full reply is
        //    recorded in TranscriptEcho on clause #0 enqueue, and final receipt is returned.
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let te = Arc::new(Mutex::new(TranscriptEcho::new()));
        let render = Arc::new(WasapiRenderStream::open_headless(Arc::clone(&pm)));
        let speaker = VoiceSpeaker::new(Arc::clone(&render), Arc::clone(&pm), Arc::clone(&te));
        let mut echo_rec = Some(speaker.echo_recorder(render.generation()));
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let mut enqueued_lens = Vec::new();
        let final_idx = stream_clauses_with(
            reply,
            &clauses,
            &|| false,
            |c| {
                events.borrow_mut().push(format!("synth:{c}"));
                Ok((24_000, vec![100i16; 240]))
            },
            |_| unreachable!("fallback should not run"),
            |_rate, pcm, is_first| {
                if is_first && let Some(rec) = echo_rec.take() {
                    rec(reply);
                }
                events
                    .borrow_mut()
                    .push(format!("enqueue:first={is_first}"));
                enqueued_lens.push(pcm.len());
                Some(enqueued_lens.len())
            },
        )
        .unwrap();
        let events = events.into_inner();
        assert_eq!(final_idx, 3);
        assert_eq!(events[0], format!("synth:{}", clauses[0]));
        assert_eq!(events[1], "enqueue:first=true");
        assert_eq!(events[2], format!("synth:{}", clauses[1]));
        assert_eq!(events[3], "enqueue:first=false");
        assert_eq!(enqueued_lens[0], 240);
        // Clauses #2..N carry the 25 ms inter-clause breath gap (600 samples @ 24 kHz).
        assert_eq!(enqueued_lens[1], 600 + 240);
        assert_eq!(enqueued_lens[2], 600 + 240);
        let now_s = speaker.now_secs();
        assert!(
            te.lock()
                .unwrap()
                .is_self_echo("let me know what you want to search for", now_s)
        );
        assert!(
            !te.lock()
                .unwrap()
                .is_self_echo("stop opening google chrome", now_s)
        );

        // 2) Verify "stop" barge-in after clause #0 halts synthesis immediately before clause #1.
        let start_gen = render.generation();
        let mut synth_count = 0usize;
        let err = stream_clauses_with(
            reply,
            &clauses,
            &|| render.generation() != start_gen,
            |_c| {
                synth_count += 1;
                Ok((24_000, vec![100i16; 240]))
            },
            |_| unreachable!("fallback should not run"),
            |_rate, _pcm, _is_first| {
                // Simulate "stop" barge-in right after clause #0 starts playing.
                render.flush_immediate();
                Some(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("interrupted"));
        assert_eq!(
            synth_count, 1,
            "barge-in must halt before synthesizing clause #2"
        );
    }
}
