//! Pure-Rust port of Freefall's `audio/sources.py`.
//!
//! Mono PCM16LE audio source helpers and async chunk streams:
//!
//! - [`parse_wav`] / [`read_wav`]: strict 16-bit uncompressed PCM WAV decoding that rejects
//!   truncated data chunks and incomplete final frames, downmixes multi-channel audio to mono
//!   using floor division, and ignores trailing chunks after complete audio.
//! - [`encode_wav`] / [`write_wav`]: canonical 44-byte mono PCM16LE WAV writer that validates
//!   inputs before touching the destination path so invalid writes never clobber an existing file.
//! - [`resample`] / [`resample_i16`]: linear resampling with exact fast paths for integer
//!   decimation (`src % dst == 0`) and `3:2` downsampling (e.g. `24 kHz -> 16 kHz`) matching
//!   Freefall's truncation-toward-zero semantics.
//! - [`wav_chunks`] / [`WavChunkStream`]: async chunk replay paced by exact sample deadlines
//!   (minimum 1 sample per chunk for very low sample rates) with optional `~/`/`~\` expansion
//!   that preserves the caller's original path spelling in I/O errors.
//! - [`mic_channel`] / [`MicChunkSender`] / [`MicChunkStream`]: lock-free async queue bridge
//!   for callback-driven live microphone backends, plus [`mic_chunks`] returning
//!   [`AudioSourceError::MicUnavailable`] when no hardware backend is attached.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::Duration;

use thiserror::Error;
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep};

/// Default chunk duration in milliseconds (`30 ms`).
pub const CHUNK_MS: u32 = 30;

/// Default live microphone sample rate in Hz (`16 kHz`).
pub const DEFAULT_MIC_RATE_HZ: u32 = 16_000;

/// Width of a single PCM16 sample in bytes.
pub const PCM16_SAMPLE_WIDTH: usize = 2;

/// Canonical RIFF/WAVE header size for mono PCM16 audio.
const WAV_HEADER_LEN: usize = 44;

/// `WAVE_FORMAT_PCM` format tag.
const WAVE_FORMAT_PCM: u16 = 1;

/// Maximum PCM payload size that fits in a 32-bit RIFF chunk (`u32::MAX - 36`).
const MAX_WAV_DATA_LEN: usize = (u32::MAX as usize) - 36;

/// Errors produced by WAV I/O, resampling, chunking, and live microphone sources.
#[derive(Debug, Error)]
pub enum AudioSourceError {
    #[error("only 16-bit PCM WAV is supported")]
    UnsupportedSampleWidth { actual_bits: u16 },
    #[error("only uncompressed PCM WAV is supported (format tag {format_tag})")]
    UnsupportedFormat { format_tag: u16 },
    #[error("WAV channel count must be positive")]
    ZeroChannels,
    #[error("WAV sample rate must be positive")]
    InvalidSampleRate,
    #[error("invalid WAV: {0}")]
    InvalidWav(String),
    #[error("truncated PCM WAV: audio ends before the declared frame count")]
    TruncatedData,
    #[error("truncated PCM WAV: incomplete final frame")]
    IncompleteFinalFrame,
    #[error("PCM16 audio must contain whole samples")]
    OddByteLength,
    #[error("resampling rates must be positive")]
    InvalidResampleRate,
    #[error("chunk duration must be positive")]
    InvalidChunkDuration,
    #[error("audio I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("live microphone capture is unavailable: {0}")]
    MicUnavailable(String),
}

/// A mono PCM16LE audio chunk paired with its sample rate in Hz.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioChunk {
    /// Raw mono signed 16-bit little-endian PCM bytes.
    pub pcm: Vec<u8>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
}

impl AudioChunk {
    /// Number of whole PCM16 samples carried by this chunk.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.pcm.len() / PCM16_SAMPLE_WIDTH
    }

    /// Playback duration of this chunk at `self.sample_rate`.
    #[must_use]
    pub fn duration(&self) -> Duration {
        if self.sample_rate == 0 {
            return Duration::ZERO;
        }
        samples_to_duration(self.sample_count(), self.sample_rate)
    }

    /// Decodes the chunk's PCM16LE bytes into signed 16-bit samples.
    #[must_use]
    pub fn to_samples(&self) -> Vec<i16> {
        pcm16_le_to_samples(&self.pcm)
    }
}

/// Parsed fields from a WAV `fmt ` chunk.
#[derive(Debug, Clone, Copy)]
struct WavFormat {
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
}

/// Byte span of a WAV `data` chunk within the source buffer.
#[derive(Debug, Clone, Copy)]
struct WavDataSpan {
    offset: usize,
    size: usize,
}

/// Converts a sample count at `rate` Hz into an exact `Duration` without float drift.
fn samples_to_duration(samples: usize, rate: u32) -> Duration {
    let nanos = (samples as u128) * 1_000_000_000u128 / u128::from(rate);
    let secs = (nanos / 1_000_000_000u128) as u64;
    let subsec_nanos = (nanos % 1_000_000_000u128) as u32;
    Duration::new(secs, subsec_nanos)
}

/// Decodes aligned little-endian PCM16 bytes into `i16` samples.
fn pcm16_le_to_samples(pcm: &[u8]) -> Vec<i16> {
    let mut samples = Vec::with_capacity(pcm.len() / PCM16_SAMPLE_WIDTH);
    for pair in pcm.as_chunks::<PCM16_SAMPLE_WIDTH>().0 {
        samples.push(i16::from_le_bytes(*pair));
    }
    samples
}

/// Encodes `i16` samples into little-endian PCM16 bytes.
fn samples_to_pcm16_le(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * PCM16_SAMPLE_WIDTH);
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Parses an in-memory WAV buffer and returns `(mono_pcm16le, sample_rate)`.
///
/// Mirrors Freefall's `read_wav` validation guarantees:
/// - Only uncompressed 16-bit PCM (`WAVE_FORMAT_PCM`) with positive channel count and sample rate
///   is accepted.
/// - Files ending before the declared `data` chunk length fail with
///   [`AudioSourceError::TruncatedData`].
/// - `data` chunks carrying a partial trailing frame fail with
///   [`AudioSourceError::IncompleteFinalFrame`].
/// - Any subchunks following a complete `data` chunk (such as `JUNK`) are ignored.
/// - Multi-channel audio is averaged down to mono using floor division (`div_euclid`).
pub fn parse_wav(bytes: &[u8]) -> Result<(Vec<u8>, u32), AudioSourceError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioSourceError::InvalidWav(
            "missing RIFF/WAVE header".to_owned(),
        ));
    }

    let mut fmt: Option<WavFormat> = None;
    let mut data_span: Option<WavDataSpan> = None;
    let mut cursor = 12usize;

    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let payload_start = cursor + 8;

        if chunk_id == b"fmt " {
            let payload_end = payload_start.checked_add(chunk_size).ok_or_else(|| {
                AudioSourceError::InvalidWav("fmt chunk size overflow".to_owned())
            })?;
            if payload_end > bytes.len() {
                return Err(AudioSourceError::InvalidWav(
                    "truncated fmt chunk".to_owned(),
                ));
            }
            if chunk_size < 16 {
                return Err(AudioSourceError::InvalidWav(
                    "fmt chunk shorter than 16 bytes".to_owned(),
                ));
            }
            let body = &bytes[payload_start..payload_end];
            fmt = Some(WavFormat {
                format_tag: u16::from_le_bytes([body[0], body[1]]),
                channels: u16::from_le_bytes([body[2], body[3]]),
                sample_rate: u32::from_le_bytes([body[4], body[5], body[6], body[7]]),
                block_align: u16::from_le_bytes([body[12], body[13]]),
                bits_per_sample: u16::from_le_bytes([body[14], body[15]]),
            });
            if data_span.is_some() {
                break;
            }
        } else if chunk_id == b"data" {
            data_span = Some(WavDataSpan {
                offset: payload_start,
                size: chunk_size,
            });
            // Never scan past the audio payload once format metadata is known.
            if fmt.is_some() {
                break;
            }
        }

        let padded_size = chunk_size
            .checked_add(chunk_size & 1)
            .ok_or_else(|| AudioSourceError::InvalidWav("chunk size overflow".to_owned()))?;
        let Some(next_cursor) = payload_start.checked_add(padded_size) else {
            break;
        };
        if next_cursor > bytes.len() {
            // Stop cleanly if the file ended right inside data or without a trailing pad byte.
            break;
        }
        cursor = next_cursor;
    }

    let fmt = fmt.ok_or_else(|| AudioSourceError::InvalidWav("missing fmt chunk".to_owned()))?;
    if fmt.format_tag != WAVE_FORMAT_PCM {
        return Err(AudioSourceError::UnsupportedFormat {
            format_tag: fmt.format_tag,
        });
    }
    if fmt.bits_per_sample != 16 {
        return Err(AudioSourceError::UnsupportedSampleWidth {
            actual_bits: fmt.bits_per_sample,
        });
    }
    if fmt.sample_rate == 0 {
        return Err(AudioSourceError::InvalidSampleRate);
    }
    if fmt.channels == 0 {
        return Err(AudioSourceError::ZeroChannels);
    }

    let channels = usize::from(fmt.channels);
    let frame_size = channels * PCM16_SAMPLE_WIDTH;
    if fmt.block_align != 0 && usize::from(fmt.block_align) != frame_size {
        return Err(AudioSourceError::InvalidWav(format!(
            "block_align {} does not match {} channels * 2 bytes",
            fmt.block_align, channels
        )));
    }

    let data_span =
        data_span.ok_or_else(|| AudioSourceError::InvalidWav("missing data chunk".to_owned()))?;
    let data_end = data_span
        .offset
        .checked_add(data_span.size)
        .ok_or(AudioSourceError::TruncatedData)?;
    if data_end > bytes.len() {
        return Err(AudioSourceError::TruncatedData);
    }
    if !data_span.size.is_multiple_of(frame_size) {
        return Err(AudioSourceError::IncompleteFinalFrame);
    }

    let raw = &bytes[data_span.offset..data_end];
    if channels == 1 {
        return Ok((raw.to_vec(), fmt.sample_rate));
    }

    let frames = raw.len() / frame_size;
    let mut mono = Vec::with_capacity(frames * PCM16_SAMPLE_WIDTH);
    let ch_i64 = i64::from(fmt.channels);
    for frame in raw.chunks_exact(frame_size) {
        let mut sum = 0i64;
        for sample_bytes in frame.as_chunks::<PCM16_SAMPLE_WIDTH>().0 {
            sum += i64::from(i16::from_le_bytes(*sample_bytes));
        }
        // Floor division matches Python's `sum(samples[i : i + ch]) // ch`.
        let avg = sum
            .div_euclid(ch_i64)
            .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        mono.extend_from_slice(&avg.to_le_bytes());
    }

    Ok((mono, fmt.sample_rate))
}

/// Reads a WAV file from disk and returns `(mono_pcm16le, sample_rate)`.
pub fn read_wav(path: impl AsRef<Path>) -> Result<(Vec<u8>, u32), AudioSourceError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| AudioSourceError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_wav(&bytes)
}

/// Encodes mono PCM16LE bytes and sample rate into a canonical 44-byte-header WAV buffer.
pub fn encode_wav(pcm: &[u8], rate: u32) -> Result<Vec<u8>, AudioSourceError> {
    if rate == 0 {
        return Err(AudioSourceError::InvalidSampleRate);
    }
    if !pcm.len().is_multiple_of(PCM16_SAMPLE_WIDTH) {
        return Err(AudioSourceError::OddByteLength);
    }
    if pcm.len() > MAX_WAV_DATA_LEN {
        return Err(AudioSourceError::InvalidWav(
            "PCM payload exceeds 32-bit RIFF size limit".to_owned(),
        ));
    }

    let data_len = pcm.len() as u32;
    let riff_size = 36u32 + data_len;
    let byte_rate = rate.checked_mul(PCM16_SAMPLE_WIDTH as u32).ok_or_else(|| {
        AudioSourceError::InvalidWav("WAV byte rate exceeds 32-bit header field".to_owned())
    })?;

    let mut out = Vec::with_capacity(WAV_HEADER_LEN + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(PCM16_SAMPLE_WIDTH as u16).to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    Ok(out)
}

/// Validates and writes mono PCM16LE audio as a WAV file.
///
/// Validation runs before opening the destination so invalid audio or sample rates never
/// overwrite an existing WAV file.
pub fn write_wav(path: impl AsRef<Path>, pcm: &[u8], rate: u32) -> Result<(), AudioSourceError> {
    let encoded = encode_wav(pcm, rate)?;
    let path = path.as_ref();
    std::fs::write(path, encoded).map_err(|source| AudioSourceError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Linearly resamples mono signed 16-bit samples from `src` Hz to `dst` Hz.
///
/// Fast paths:
/// - `src == dst`: returns a clone of `samples`.
/// - `src > dst && src % dst == 0`: exact integer decimation keeping `floor(len * dst / src)`.
/// - `2 * src == 3 * dst` (e.g. `24 kHz -> 16 kHz`): each input triple produces its first sample
///   and the midpoint of the other two, truncated toward zero (including negative halves).
pub fn resample_i16(samples: &[i16], src: u32, dst: u32) -> Result<Vec<i16>, AudioSourceError> {
    if src == 0 || dst == 0 {
        return Err(AudioSourceError::InvalidResampleRate);
    }
    if src == dst {
        return Ok(samples.to_vec());
    }

    let out_len = ((samples.len() as u128) * u128::from(dst) / u128::from(src)) as usize;
    if out_len == 0 {
        return Ok(Vec::new());
    }

    if src > dst && src.is_multiple_of(dst) {
        let step = (src / dst) as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            out.push(samples[i * step]);
        }
        return Ok(out);
    }

    if 2u128 * u128::from(src) == 3u128 * u128::from(dst) {
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let base = (i / 2) * 3;
            if i % 2 == 0 {
                out.push(samples[base]);
            } else {
                // Integer division in Rust truncates toward zero, matching Python `int((a + b) / 2)`.
                let sum = i32::from(samples[base + 1]) + i32::from(samples[base + 2]);
                out.push((sum / 2) as i16);
            }
        }
        return Ok(out);
    }

    let src_f = f64::from(src);
    let dst_f = f64::from(dst);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * src_f / dst_f;
        let j = pos as usize;
        let frac = pos - (j as f64);
        let a = samples.get(j).copied().map_or(0.0, f64::from);
        let b = samples.get(j + 1).copied().map_or(a, f64::from);
        let interpolated = (a + (b - a) * frac) as i32;
        out.push(interpolated.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
    }
    Ok(out)
}

/// Linearly resamples mono PCM16LE bytes from `src` Hz to `dst` Hz.
pub fn resample(pcm: &[u8], src: u32, dst: u32) -> Result<Vec<u8>, AudioSourceError> {
    if src == 0 || dst == 0 {
        return Err(AudioSourceError::InvalidResampleRate);
    }
    if !pcm.len().is_multiple_of(PCM16_SAMPLE_WIDTH) {
        return Err(AudioSourceError::OddByteLength);
    }
    if src == dst {
        return Ok(pcm.to_vec());
    }

    let samples = pcm16_le_to_samples(pcm);
    let resampled = resample_i16(&samples, src, dst)?;
    Ok(samples_to_pcm16_le(&resampled))
}

/// Computes the number of PCM16 samples per chunk, clamped to at least 1 sample.
///
/// Below `34 Hz` a `30 ms` chunk truncates to 0 samples; clamping to `1` keeps low-rate replay
/// advancing through every sample.
#[must_use]
pub fn chunk_sample_count(rate: u32, chunk_ms: u32) -> usize {
    ((u64::from(rate) * u64::from(chunk_ms)) / 1000).max(1) as usize
}

/// Computes the byte width of one mono PCM16LE chunk, clamped to at least 2 bytes.
#[must_use]
pub fn chunk_byte_len(rate: u32, chunk_ms: u32) -> usize {
    chunk_sample_count(rate, chunk_ms) * PCM16_SAMPLE_WIDTH
}

/// Expands a leading `~/` or `~<sep>` prefix to the current user's home directory.
///
/// Explicit relative paths such as `./~/recording.wav` and bare `~` are left literal.
#[must_use]
pub fn expand_tilde_path(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    let rest = if let Some(stripped) = raw.strip_prefix("~/") {
        stripped
    } else if std::path::MAIN_SEPARATOR != '/'
        && let Some(stripped) = raw.strip_prefix("~\\")
    {
        stripped
    } else {
        return path.to_path_buf();
    };

    let Some(home) = resolve_home_dir() else {
        return path.to_path_buf();
    };
    if rest.is_empty() {
        home
    } else {
        home.join(rest)
    }
}

/// Resolves the user home directory from standard platform environment variables.
fn resolve_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(profile));
        }
        let drive = std::env::var_os("HOMEDRIVE").filter(|v| !v.is_empty())?;
        let path = std::env::var_os("HOMEPATH").filter(|v| !v.is_empty())?;
        let mut combined = drive;
        combined.push(path);
        Some(PathBuf::from(combined))
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

/// Monotonic clock and async sleep abstraction used for deterministic pacing tests.
pub trait AsyncClock: Send + Sync {
    /// Returns elapsed monotonic time relative to this clock's origin.
    fn now(&self) -> Duration;

    /// Asynchronously sleeps for `duration`.
    fn sleep(&self, duration: Duration) -> impl Future<Output = ()> + Send;
}

/// Default [`AsyncClock`] backed by `tokio::time::Instant` and `tokio::time::sleep`.
#[derive(Debug, Clone)]
pub struct MonotonicClock {
    origin: Instant,
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored to the current Tokio instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncClock for MonotonicClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }

    async fn sleep(&self, duration: Duration) {
        sleep(duration).await;
    }
}

/// Async stream yielding mono PCM16LE chunks from an in-memory buffer or WAV file.
///
/// When `realtime` is `true`, each chunk waits until its cumulative sample-count deadline
/// relative to when iteration began, accounting for consumer processing time and pacing the
/// final partial chunk by its actual sample count.
#[derive(Debug, Clone)]
pub struct WavChunkStream {
    pcm: Vec<u8>,
    sample_rate: u32,
    realtime: bool,
    step_bytes: usize,
    offset: usize,
    started_at: Option<Duration>,
    clock: MonotonicClock,
}

impl WavChunkStream {
    /// Creates a chunk stream over already-decoded mono PCM16LE bytes.
    pub fn from_pcm(
        pcm: Vec<u8>,
        sample_rate: u32,
        realtime: bool,
        chunk_ms: u32,
    ) -> Result<Self, AudioSourceError> {
        if sample_rate == 0 {
            return Err(AudioSourceError::InvalidSampleRate);
        }
        if chunk_ms == 0 {
            return Err(AudioSourceError::InvalidChunkDuration);
        }
        if !pcm.len().is_multiple_of(PCM16_SAMPLE_WIDTH) {
            return Err(AudioSourceError::OddByteLength);
        }
        let step_bytes = chunk_byte_len(sample_rate, chunk_ms);
        Ok(Self {
            pcm,
            sample_rate,
            realtime,
            step_bytes,
            offset: 0,
            started_at: None,
            clock: MonotonicClock::new(),
        })
    }

    /// Sample rate in Hz of the yielded chunks.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Maximum byte size of each yielded chunk (always an even number >= 2).
    #[must_use]
    pub fn step_bytes(&self) -> usize {
        self.step_bytes
    }

    /// Total PCM16LE byte length of the underlying audio.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.pcm.len()
    }

    /// Returns `true` when no further chunks remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.offset >= self.pcm.len()
    }

    /// Number of chunks remaining to be yielded.
    #[must_use]
    pub fn remaining_chunks(&self) -> usize {
        self.pcm
            .len()
            .saturating_sub(self.offset)
            .div_ceil(self.step_bytes)
    }

    /// Yields the next chunk using the stream's default Tokio monotonic clock.
    pub async fn next(&mut self) -> Option<AudioChunk> {
        let clock = self.clock.clone();
        self.next_with_clock(&clock).await
    }

    /// Yields the next chunk paced against the caller-provided [`AsyncClock`].
    pub async fn next_with_clock<C: AsyncClock>(&mut self, clock: &C) -> Option<AudioChunk> {
        if self.offset >= self.pcm.len() {
            return None;
        }
        let started_at = *self.started_at.get_or_insert_with(|| {
            if self.realtime {
                clock.now()
            } else {
                Duration::ZERO
            }
        });
        let end = (self.offset + self.step_bytes).min(self.pcm.len());
        if self.realtime {
            let end_sample = end / PCM16_SAMPLE_WIDTH;
            let deadline =
                started_at.saturating_add(samples_to_duration(end_sample, self.sample_rate));
            let now = clock.now();
            if deadline > now {
                clock.sleep(deadline - now).await;
            }
        }
        let chunk = AudioChunk {
            pcm: self.pcm[self.offset..end].to_vec(),
            sample_rate: self.sample_rate,
        };
        self.offset = end;
        Some(chunk)
    }
}

/// Opens a WAV file and returns an async [`WavChunkStream`].
///
/// Leading `~/` or `~\` prefixes are expanded (explicit `./~/` paths stay literal). If opening
/// fails with an I/O error, the returned [`AudioSourceError::Io`] keeps the user's original path
/// spelling so a profile directory name is not leaked into error output.
pub fn wav_chunks(
    path: impl AsRef<Path>,
    realtime: bool,
    chunk_ms: u32,
) -> Result<WavChunkStream, AudioSourceError> {
    if chunk_ms == 0 {
        return Err(AudioSourceError::InvalidChunkDuration);
    }
    let original = path.as_ref();
    let source = expand_tilde_path(original);
    let (pcm, rate) = match read_wav(&source) {
        Ok(data) => data,
        Err(AudioSourceError::Io {
            path: err_path,
            source: io_err,
        }) if err_path == source => {
            return Err(AudioSourceError::Io {
                path: original.to_path_buf(),
                source: io_err,
            });
        }
        Err(err) => return Err(err),
    };
    WavChunkStream::from_pcm(pcm, rate, realtime, chunk_ms)
}

/// Callback-side producer handle for a [`MicChunkStream`].
#[derive(Debug, Clone)]
pub struct MicChunkSender {
    tx: mpsc::UnboundedSender<Vec<u8>>,
}

impl MicChunkSender {
    /// Pushes a raw mono PCM16LE chunk captured on a real-time audio callback thread.
    pub fn push_bytes(&self, pcm: Vec<u8>) -> Result<(), AudioSourceError> {
        if !pcm.len().is_multiple_of(PCM16_SAMPLE_WIDTH) {
            return Err(AudioSourceError::OddByteLength);
        }
        self.tx
            .send(pcm)
            .map_err(|_| AudioSourceError::MicUnavailable("receiver closed".to_owned()))
    }

    /// Encodes and pushes mono `i16` samples captured on a real-time audio callback thread.
    pub fn push_samples(&self, samples: &[i16]) -> Result<(), AudioSourceError> {
        self.push_bytes(samples_to_pcm16_le(samples))
    }

    /// Returns `true` when the paired [`MicChunkStream`] has been dropped.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

/// Async receiver yielding live mono PCM16LE chunks pushed by a microphone backend.
#[derive(Debug)]
pub struct MicChunkStream {
    rx: mpsc::UnboundedReceiver<Vec<u8>>,
    sample_rate: u32,
    block_size: usize,
}

impl MicChunkStream {
    /// Sample rate in Hz configured for this microphone stream.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Target samples-per-callback block size (`max(1, rate * chunk_ms / 1000)`).
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Waits for the next microphone chunk, returning `None` once all senders drop.
    pub async fn next(&mut self) -> Option<AudioChunk> {
        let pcm = self.rx.recv().await?;
        Some(AudioChunk {
            pcm,
            sample_rate: self.sample_rate,
        })
    }
}

/// Creates a paired `(MicChunkSender, MicChunkStream)` queue mirroring Freefall's `mic_chunks`
/// callback-to-async-loop bridge.
pub fn mic_channel(
    rate: u32,
    chunk_ms: u32,
) -> Result<(MicChunkSender, MicChunkStream), AudioSourceError> {
    if rate == 0 {
        return Err(AudioSourceError::InvalidSampleRate);
    }
    if chunk_ms == 0 {
        return Err(AudioSourceError::InvalidChunkDuration);
    }
    let (tx, rx) = mpsc::unbounded_channel();
    Ok((
        MicChunkSender { tx },
        MicChunkStream {
            rx,
            sample_rate: rate,
            block_size: chunk_sample_count(rate, chunk_ms),
        },
    ))
}

/// Stub live-microphone constructor mirroring Freefall's optional `voice` extra error when no
/// hardware backend is wired directly into `ff_audio_sources`.
///
/// Use [`mic_channel`] to bridge a platform backend (such as `wasapi`) into an async chunk stream.
pub fn mic_chunks(rate: u32, chunk_ms: u32) -> Result<MicChunkStream, AudioSourceError> {
    if rate == 0 {
        return Err(AudioSourceError::InvalidSampleRate);
    }
    if chunk_ms == 0 {
        return Err(AudioSourceError::InvalidChunkDuration);
    }
    Err(AudioSourceError::MicUnavailable(
        "no platform audio backend attached; bridge live capture via mic_channel".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_wav_path(label: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "skystrike_ff_audio_sources_{}_{}_{}.wav",
            std::process::id(),
            id,
            label
        ))
    }

    fn build_wav_bytes(
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        pcm: &[u8],
    ) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * u32::from(block_align);
        let data_len = pcm.len() as u32;
        let riff_size = 36u32 + data_len;
        let mut out = Vec::with_capacity(WAV_HEADER_LEN + pcm.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(pcm);
        out
    }

    struct FakeClock {
        now: Mutex<Duration>,
    }

    impl FakeClock {
        fn new() -> Self {
            Self {
                now: Mutex::new(Duration::ZERO),
            }
        }

        fn advance(&self, delta: Duration) {
            let mut guard = self.now.lock().expect("fake clock lock");
            *guard += delta;
        }
    }

    impl AsyncClock for FakeClock {
        fn now(&self) -> Duration {
            *self.now.lock().expect("fake clock lock")
        }

        async fn sleep(&self, duration: Duration) {
            self.advance(duration);
        }
    }

    #[test]
    fn write_and_read_mono_wav_roundtrip() {
        let path = temp_wav_path("roundtrip");
        let pcm = samples_to_pcm16_le(&[-32_768, -1, 0, 1234, 32_767]);
        write_wav(&path, &pcm, 16_000).expect("write wav");
        let (decoded, rate) = read_wav(&path).expect("read wav");
        let _ = std::fs::remove_file(&path);
        assert_eq!(rate, 16_000);
        assert_eq!(decoded, pcm);
    }

    #[test]
    fn read_wav_rejects_missing_pcm_bytes() {
        for channels in [1u16, 2u16] {
            let frame_count = 2usize;
            let sample = 300i16.to_le_bytes();
            let pcm: Vec<u8> = sample
                .into_iter()
                .cycle()
                .take(frame_count * usize::from(channels) * 2)
                .collect();
            let mut wav = build_wav_bytes(channels, 16_000, 16, &pcm);
            wav.truncate(wav.len() - 2);
            let err = parse_wav(&wav).expect_err("truncated wav must fail");
            assert!(matches!(err, AudioSourceError::TruncatedData));
            assert!(err.to_string().contains("truncated PCM WAV"));
        }
    }

    #[test]
    fn read_wav_rejects_incomplete_final_frame() {
        for (channels, extra_bytes) in [(1u16, 1usize), (2, 1), (2, 2), (2, 3)] {
            let mut pcm = Vec::new();
            for _ in 0..(usize::from(channels) * 2) {
                pcm.extend_from_slice(&300i16.to_le_bytes());
            }
            pcm.resize(pcm.len() + extra_bytes, 0);
            let wav = build_wav_bytes(channels, 16_000, 16, &pcm);
            let err = parse_wav(&wav).expect_err("partial frame must fail");
            assert!(matches!(err, AudioSourceError::IncompleteFinalFrame));
            assert!(err.to_string().contains("incomplete final frame"));
        }
    }

    #[test]
    fn read_wav_rejects_invalid_headers() {
        let pcm = samples_to_pcm16_le(&[100, 200]);

        let zero_rate = build_wav_bytes(1, 0, 16, &pcm);
        assert!(matches!(
            parse_wav(&zero_rate),
            Err(AudioSourceError::InvalidSampleRate)
        ));

        let bits_24 = build_wav_bytes(1, 16_000, 24, &[0u8; 6]);
        assert!(matches!(
            parse_wav(&bits_24),
            Err(AudioSourceError::UnsupportedSampleWidth { actual_bits: 24 })
        ));

        let mut float_wav = build_wav_bytes(1, 16_000, 16, &pcm);
        float_wav[20..22].copy_from_slice(&3u16.to_le_bytes());
        assert!(matches!(
            parse_wav(&float_wav),
            Err(AudioSourceError::UnsupportedFormat { format_tag: 3 })
        ));

        let zero_ch = build_wav_bytes(0, 16_000, 16, &[]);
        assert!(matches!(
            parse_wav(&zero_ch),
            Err(AudioSourceError::ZeroChannels)
        ));

        assert!(matches!(
            parse_wav(b"not a wav"),
            Err(AudioSourceError::InvalidWav(_))
        ));
    }

    #[test]
    fn read_wav_downmixes_stereo_and_ignores_trailing_chunk() {
        let pcm = samples_to_pcm16_le(&[100, 300, 200, 400, -1, 0]);
        let mut wav = build_wav_bytes(2, 16_000, 16, &pcm);
        wav.extend_from_slice(b"JUNK");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(b"abcd");
        let riff_size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&riff_size.to_le_bytes());

        let (mono, rate) = parse_wav(&wav).expect("stereo wav with trailing JUNK");
        assert_eq!(rate, 16_000);
        // (-1 + 0) // 2 == -1 with floor division.
        assert_eq!(pcm16_le_to_samples(&mono), vec![200, 300, -1]);
    }

    #[test]
    fn invalid_write_wav_does_not_replace_existing_file() {
        let path = temp_wav_path("no_clobber");
        let valid_pcm = vec![0u8; 20];
        write_wav(&path, &valid_pcm, 16_000).expect("seed wav");
        let original = std::fs::read(&path).expect("read seed");

        assert!(matches!(
            write_wav(&path, &[0u8], 16_000),
            Err(AudioSourceError::OddByteLength)
        ));
        assert!(matches!(
            write_wav(&path, &[0u8, 0u8], 0),
            Err(AudioSourceError::InvalidSampleRate)
        ));

        let after = std::fs::read(&path).expect("read after failed writes");
        let _ = std::fs::remove_file(&path);
        assert_eq!(after, original);
    }

    #[test]
    fn downsample_pcm16_prefixes_match_freefall() {
        let samples: [i16; 12] = [-32_768, -4, -1, 32_767, 3, 4, -9, -32_768, 32_767, 8, 5, -2];
        let cases: &[(u32, u32, &[i16])] = &[
            (48_000, 16_000, &[-32_768, 32_767, -9, 8]),
            (48_000, 24_000, &[-32_768, -1, 3, -9, 32_767, 5]),
            (24_000, 16_000, &[-32_768, -2, 32_767, 3, -9, 0, 8, 1]),
        ];

        for &(src, dst, expected) in cases {
            for size in 0..=samples.len() {
                let pcm = samples_to_pcm16_le(&samples[..size]);
                let out = resample(&pcm, src, dst).expect("resample prefix");
                let take = (size * dst as usize) / src as usize;
                assert_eq!(
                    out,
                    samples_to_pcm16_le(&expected[..take]),
                    "mismatch for {src}->{dst} size={size}"
                );
            }
        }
    }

    #[test]
    fn resample_rejects_odd_length_and_zero_rates() {
        for src in [16_000u32, 24_000, 48_000] {
            assert!(matches!(
                resample(&[1, 0, 2], src, 16_000),
                Err(AudioSourceError::OddByteLength)
            ));
        }
        assert!(matches!(
            resample(&[0, 0], 0, 16_000),
            Err(AudioSourceError::InvalidResampleRate)
        ));
        assert!(matches!(
            resample(&[0, 0], 16_000, 0),
            Err(AudioSourceError::InvalidResampleRate)
        ));
    }

    #[test]
    fn resample_general_linear_and_identity() {
        let input = vec![0i16, 1000, 2000, 3000];
        assert_eq!(
            resample_i16(&input, 16_000, 16_000).expect("identity"),
            input
        );

        let upsampled = resample_i16(&input, 16_000, 32_000).expect("upsample 2x");
        assert_eq!(upsampled, vec![0, 500, 1000, 1500, 2000, 2500, 3000, 3000]);

        let arbitrary = resample_i16(&[0, 100, 200, 300, 400], 5, 3).expect("5->3");
        assert_eq!(arbitrary.len(), 3);
        assert_eq!(arbitrary[0], 0);
        assert_eq!(arbitrary[1], 166);
        assert_eq!(arbitrary[2], 333);
    }

    #[test]
    fn expand_tilde_keeps_relative_literal_and_preserves_error_path() {
        let relative = Path::new("./~/recording.wav");
        assert_eq!(expand_tilde_path(relative), relative);

        let bare = Path::new("~");
        assert_eq!(expand_tilde_path(bare), bare);

        if let Some(home) = resolve_home_dir() {
            assert_eq!(
                expand_tilde_path(Path::new("~/voice/clip.wav")),
                home.join("voice/clip.wav")
            );
            #[cfg(windows)]
            assert_eq!(
                expand_tilde_path(Path::new(r"~\voice\clip.wav")),
                home.join(r"voice\clip.wav")
            );
        }

        let missing = Path::new("~/definitely_missing_skystrike_wav_file.wav");
        let err = wav_chunks(missing, false, CHUNK_MS).expect_err("missing tilde wav");
        match err {
            AudioSourceError::Io { path, .. } => assert_eq!(path, missing),
            other => panic!("expected Io error preserving user path, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn wav_replay_uses_sample_deadlines() {
        let path = temp_wav_path("pacing_short");
        let pcm = samples_to_pcm16_le(&vec![1i16; 1040]); // 65 ms at 16 kHz
        write_wav(&path, &pcm, 16_000).expect("write pacing wav");

        let mut stream = wav_chunks(&path, true, CHUNK_MS).expect("open stream");
        let clock = FakeClock::new();
        let mut collected = Vec::new();
        let mut times_ms = Vec::new();

        while let Some(chunk) = stream.next_with_clock(&clock).await {
            assert_eq!(chunk.sample_rate, 16_000);
            collected.extend_from_slice(&chunk.pcm);
            times_ms.push((clock.now().as_secs_f64() * 1000.0).round() as u64);
            clock.advance(Duration::from_millis(3));
        }

        let _ = std::fs::remove_file(&path);
        assert_eq!(collected, pcm);
        assert_eq!(times_ms, vec![30, 60, 65]);
    }

    #[tokio::test]
    async fn very_low_sample_rate_still_replays_every_sample() {
        let path = temp_wav_path("pacing_slow");
        let pcm = samples_to_pcm16_le(&[1, 2, 3]); // 20 Hz -> 0.6 samples per 30 ms
        write_wav(&path, &pcm, 20).expect("write low-rate wav");

        let mut stream = wav_chunks(&path, true, CHUNK_MS).expect("open stream");
        let clock = FakeClock::new();
        let mut collected = Vec::new();
        let mut times_ms = Vec::new();

        while let Some(chunk) = stream.next_with_clock(&clock).await {
            collected.extend_from_slice(&chunk.pcm);
            times_ms.push((clock.now().as_secs_f64() * 1000.0).round() as u64);
        }

        let _ = std::fs::remove_file(&path);
        assert_eq!(collected, pcm);
        assert_eq!(times_ms, vec![50, 100, 150]);
    }

    #[tokio::test]
    async fn fast_wav_replay_yields_all_chunks_without_sleeping() {
        let pcm = samples_to_pcm16_le(&vec![42i16; 1000]);
        let mut stream =
            WavChunkStream::from_pcm(pcm.clone(), 16_000, false, CHUNK_MS).expect("stream");
        assert_eq!(stream.step_bytes(), 960);
        assert_eq!(stream.remaining_chunks(), 3);

        let mut collected = Vec::new();
        while let Some(chunk) = stream.next().await {
            collected.extend_from_slice(&chunk.pcm);
        }
        assert!(stream.is_empty());
        assert_eq!(collected, pcm);
    }

    #[tokio::test]
    async fn mic_channel_bridges_chunks_and_stub_reports_unavailable() {
        let (tx, mut rx) = mic_channel(DEFAULT_MIC_RATE_HZ, CHUNK_MS).expect("mic channel");
        assert_eq!(rx.sample_rate(), 16_000);
        assert_eq!(rx.block_size(), 480);
        assert!(matches!(
            tx.push_bytes(vec![0u8; 3]),
            Err(AudioSourceError::OddByteLength)
        ));

        tx.push_samples(&[10, -20, 30]).expect("push samples");
        drop(tx);

        let first = rx.next().await.expect("first chunk");
        assert_eq!(first.sample_rate, 16_000);
        assert_eq!(first.to_samples(), vec![10, -20, 30]);
        assert!(rx.next().await.is_none());

        assert!(matches!(
            mic_chunks(DEFAULT_MIC_RATE_HZ, CHUNK_MS),
            Err(AudioSourceError::MicUnavailable(_))
        ));
        assert!(matches!(
            mic_chunks(0, CHUNK_MS),
            Err(AudioSourceError::InvalidSampleRate)
        ));
        assert!(matches!(
            mic_chunks(DEFAULT_MIC_RATE_HZ, 0),
            Err(AudioSourceError::InvalidChunkDuration)
        ));
    }
}
