//! 48 kHz dual-source passive audio tap and timestamped mono [`AudioMixer`]
//! combining microphone input and system loopback / TTS playback with a 50 ms
//! lookback coalescing window and instant PCM silence zeroing on `ProtectedPaused`.
//!
//! Safety & real-time invariants:
//! - [`AudioTap`] performs **zero locks and zero heap allocations** on WASAPI
//!   hardware callbacks whenever no recorder subscriber is active.
//! - Slot-based atomic backpressure bounds total in-flight packets (including
//!   future-timestamped playback packets queued inside [`AudioMixer`]) so a
//!   stalled recorder never blocks audio capture or TTS playback.
//! - Entering [`MixerPrivacyState::ProtectedPaused`] immediately volatile-zeros
//!   queued and pending audio buffers, advances a monotonic protection floor so
//!   delayed packets can **never** leak after resume, and emits pure-zero PCM16
//!   silence chunks for active audio tracks.

use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, compiler_fence};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Canonical mono output sample rate emitted by [`AudioMixer`] (`48 kHz`).
pub const MIX_RATE_HZ: u32 = 48_000;
/// Default microphone input tap rate (`16 kHz` STT feed -> 3× linear upsample).
pub const TAP_MIC_RATE_HZ: u32 = 16_000;
/// Default KittenTTS / realtime voice playback tap rate (`24 kHz` -> 2× linear upsample).
pub const TAP_PLAYBACK_RATE_HZ: u32 = 24_000;
/// Default WASAPI loopback / native capture tap rate (`48 kHz` -> 1× native passthrough).
pub const TAP_LOOPBACK_RATE_HZ: u32 = 48_000;
/// Default 50 ms lookback window allowing out-of-order mic and loopback/playback
/// packets to settle before mixing and emission.
pub const DEFAULT_LOOKBACK_NS: u64 = 50_000_000;
/// Maximum PCM samples emitted per mixer callback (`20 ms @ 48 kHz = 960 samples`).
pub const DEFAULT_CHUNK_SAMPLES: usize = 960;
/// Callback jitter coalescing threshold (`5 ms @ 48 kHz = 240 samples`).
pub const JITTER_COALESCE_SAMPLES: u64 = (MIX_RATE_HZ / 200) as u64;
/// Default bounded frame capacity for [`AudioTap::subscribe`].
pub const DEFAULT_TAP_CAPACITY: usize = 64;

static PROCESS_ORIGIN: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Monotonic process-relative nanosecond timestamp shared by audio taps and recording.
pub fn timestamp_ns() -> u64 {
    PROCESS_ORIGIN.elapsed().as_nanos() as u64
}

/// Anchored monotonic session clock enabling delayed audio callbacks to preserve
/// their original capture ordering relative to a recording session origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionClock {
    origin_ns: u64,
}

impl Default for SessionClock {
    fn default() -> Self {
        Self {
            origin_ns: timestamp_ns(),
        }
    }
}

impl SessionClock {
    /// Creates a [`SessionClock`] anchored at an explicit process-relative nanosecond origin.
    pub const fn from_origin_ns(origin_ns: u64) -> Self {
        Self { origin_ns }
    }

    /// Returns the process-relative origin in nanoseconds.
    pub const fn origin_ns(self) -> u64 {
        self.origin_ns
    }

    /// Elapsed nanoseconds since this session clock's origin.
    pub fn now_ns(self) -> u64 {
        timestamp_ns().saturating_sub(self.origin_ns)
    }

    /// Converts an [`Instant`] captured on or after the session origin into
    /// session-relative nanoseconds. Returns `None` for pre-session instants.
    pub fn at_ns(self, instant: Instant) -> Option<u64> {
        let elapsed = instant.checked_duration_since(*PROCESS_ORIGIN)?;
        (elapsed.as_nanos() as u64).checked_sub(self.origin_ns)
    }

    /// Converts a session-relative timestamp into the global recording tap timeline.
    pub const fn recording_ns(self, session_ns: u64) -> u64 {
        self.origin_ns.saturating_add(session_ns)
    }
}

/// Identifies the input source and native sample rate of an [`AudioTapFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapSource {
    /// 16 kHz mono microphone PCM16 (upsampled 3× to 48 kHz).
    Mic16k,
    /// 48 kHz mono microphone PCM16 (1× native rate).
    Mic48k,
    /// 24 kHz mono TTS / voice playback PCM16 (upsampled 2× to 48 kHz).
    Playback24k,
    /// 48 kHz mono WASAPI loopback PCM16 (1× native rate).
    Loopback48k,
}

impl TapSource {
    /// Native sample rate in Hz for this tap source.
    pub const fn sample_rate_hz(self) -> u32 {
        match self {
            Self::Mic16k => TAP_MIC_RATE_HZ,
            Self::Playback24k => TAP_PLAYBACK_RATE_HZ,
            Self::Mic48k | Self::Loopback48k => MIX_RATE_HZ,
        }
    }

    /// Exact integer upsampling factor to reach [`MIX_RATE_HZ`] (48 kHz).
    pub const fn upsample_factor(self) -> usize {
        match self {
            Self::Mic16k => 3,
            Self::Playback24k => 2,
            Self::Mic48k | Self::Loopback48k => 1,
        }
    }

    /// Dual-source mixer lane (`0` = microphone, `1` = loopback / playback).
    pub const fn lane_index(self) -> usize {
        match self {
            Self::Mic16k | Self::Mic48k => 0,
            Self::Playback24k | Self::Loopback48k => 1,
        }
    }
}

/// Privacy enforcement mode for [`AudioMixer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MixerPrivacyState {
    /// Normal dual-source mic + loopback mixing.
    #[default]
    Active,
    /// Privacy pause active: immediately zero buffered audio, drop incoming
    /// packets, advance protection watermark, and emit pure PCM silence.
    ProtectedPaused,
}

#[derive(Debug)]
struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Timestamped mono PCM16 packet emitted by [`AudioTap`].
pub struct AudioTapFrame {
    pub source: TapSource,
    pub timestamp_ns: u64,
    pub samples: Vec<i16>,
    _slot: Option<Slot>,
}

impl AudioTapFrame {
    /// Creates a standalone frame (primarily for tests or direct feed injection).
    pub fn new(source: TapSource, timestamp_ns: u64, samples: Vec<i16>) -> Self {
        Self {
            source,
            timestamp_ns,
            samples,
            _slot: None,
        }
    }

    /// Volatile-zeros the PCM samples inside this frame before dropping.
    pub fn zeroize(&mut self) {
        volatile_zeroize_i16(&mut self.samples);
        self.samples.clear();
    }
}

impl std::fmt::Debug for AudioTapFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioTapFrame")
            .field("source", &self.source)
            .field("timestamp_ns", &self.timestamp_ns)
            .field("samples", &self.samples.len())
            .finish_non_exhaustive()
    }
}

impl Clone for AudioTapFrame {
    fn clone(&self) -> Self {
        Self {
            source: self.source,
            timestamp_ns: self.timestamp_ns,
            samples: self.samples.clone(),
            _slot: None,
        }
    }
}

impl PartialEq for AudioTapFrame {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
            && self.timestamp_ns == other.timestamp_ns
            && self.samples == other.samples
    }
}

impl Eq for AudioTapFrame {}

struct Subscription {
    tx: SyncSender<AudioTapFrame>,
    available: Arc<AtomicUsize>,
}

/// Passive single-subscriber nonblocking PCM observer shared between WASAPI
/// capture / loopback / TTS threads and [`AudioMixer`].
pub struct AudioTap {
    active: AtomicBool,
    sender: RwLock<Option<Subscription>>,
    dropped: AtomicU64,
}

impl Default for AudioTap {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            sender: RwLock::new(None),
            dropped: AtomicU64::new(0),
        }
    }
}

impl std::fmt::Debug for AudioTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioTap")
            .field("active", &self.is_active())
            .field("dropped_frames", &self.dropped_frames())
            .finish()
    }
}

impl AudioTap {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Returns `true` while a recorder / mixer holds an active subscription.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Subscribes to nonblocking audio frames with bounded in-flight `capacity`.
    /// Capacity tracks frames until dropped (including packets queued in the mixer).
    pub fn subscribe(&self, capacity: usize) -> Receiver<AudioTapFrame> {
        let capacity = capacity.max(1);
        let (tx, rx) = mpsc::sync_channel(capacity);
        let mut guard = self.sender.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(Subscription {
            tx,
            available: Arc::new(AtomicUsize::new(capacity)),
        });
        self.active.store(true, Ordering::Release);
        rx
    }

    /// Detaches the active subscriber immediately so audio callbacks return to zero overhead.
    pub fn unsubscribe(&self) {
        self.active.store(false, Ordering::Release);
        let mut guard = self.sender.write().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    /// Number of frames dropped due to subscriber lag or lock contention.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Pushes a 16 kHz mono microphone PCM16 packet without blocking.
    pub fn try_push_mic(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Mic16k, timestamp_ns, samples);
    }

    /// Pushes a 48 kHz mono microphone PCM16 packet without blocking.
    pub fn try_push_mic_48k(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Mic48k, timestamp_ns, samples);
    }

    /// Pushes a 24 kHz mono TTS / playback PCM16 packet without blocking.
    pub fn try_push_playback(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Playback24k, timestamp_ns, samples);
    }

    /// Pushes a 48 kHz mono WASAPI loopback PCM16 packet without blocking.
    pub fn try_push_loopback(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Loopback48k, timestamp_ns, samples);
    }

    /// Pushes a tagged PCM16 packet without blocking or allocating when inactive.
    pub fn try_push(&self, source: TapSource, timestamp_ns: u64, samples: &[i16]) {
        if samples.is_empty() || !self.active.load(Ordering::Acquire) {
            return;
        }
        let Ok(guard) = self.sender.try_read() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(Subscription { tx, available }) = guard.as_ref() else {
            return;
        };
        let mut current = available.load(Ordering::Relaxed);
        let acquired = loop {
            let Some(next) = current.checked_sub(1) else {
                break false;
            };
            match available.compare_exchange_weak(
                current,
                next,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => break true,
                Err(actual) => current = actual,
            }
        };
        if !acquired {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if tx
            .try_send(AudioTapFrame {
                source,
                timestamp_ns,
                samples: samples.to_vec(),
                _slot: Some(Slot(Arc::clone(available))),
            })
            .is_err()
        {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Downmixes interleaved stereo PCM16 `[L0, R0, L1, R1, ...]` into mono PCM16.
pub fn downmix_stereo_i16(interleaved: &[i16]) -> Vec<i16> {
    let mut out = Vec::with_capacity(interleaved.len() / 2);
    for &[left, right] in interleaved.as_chunks::<2>().0 {
        let mixed = (i32::from(left) + i32::from(right)) / 2;
        out.push(mixed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
    }
    out
}

/// Converts multi-channel interleaved IEEE-754 `f32` (`[-1.0, 1.0]`) WASAPI audio
/// into mono signed 16-bit PCM.
pub fn f32_interleaved_to_pcm16_mono(interleaved: &[f32], channels: usize) -> Vec<i16> {
    if channels == 0 || interleaved.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    let inv_ch = 1.0 / (channels as f32);
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .sum();
        let avg = (sum * inv_ch).clamp(-1.0, 1.0);
        let scaled = if avg >= 1.0 {
            i16::MAX
        } else if avg <= -1.0 {
            i16::MIN
        } else {
            (avg * 32767.0).round() as i16
        };
        out.push(scaled);
    }
    out
}

/// Volatile-zeros a slice of `i16` samples so sensitive audio cannot remain in freed RAM.
fn volatile_zeroize_i16(samples: &mut [i16]) {
    for sample in samples.iter_mut() {
        // SAFETY: `sample` is a valid, aligned, exclusively borrowed mutable reference.
        unsafe {
            ptr::write_volatile(sample, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Volatile-zeros a `VecDeque<i16>` and clears it.
fn volatile_zeroize_deque(deque: &mut VecDeque<i16>) {
    let (a, b) = deque.as_mut_slices();
    volatile_zeroize_i16(a);
    volatile_zeroize_i16(b);
    deque.clear();
}

/// 48 kHz mono dual-source mixer combining microphone and loopback/playback feeds
/// with a configurable lookback window (default `50 ms`), per-lane jitter coalescing,
/// and instant silence zeroing on [`MixerPrivacyState::ProtectedPaused`].
pub struct AudioMixer {
    frames: Receiver<AudioTapFrame>,
    origin_ns: u64,
    lookback_ns: u64,
    cursor: u64,
    /// Monotonic protected sample floor: no packet sample before this index may ever
    /// be mixed or emitted after a `ProtectedPaused` interval.
    protected_floor_sample: u64,
    /// Per-lane (`0` = mic, `1` = loopback/playback) expected next output sample index.
    next: [u64; 2],
    queued: VecDeque<AudioTapFrame>,
    pending: VecDeque<i16>,
    has_audio: bool,
    privacy_state: MixerPrivacyState,
}

impl AudioMixer {
    /// Subscribes to `tap` anchored at recording start `origin_ns` with the default
    /// 50 ms lookback window and 64-frame bounded buffer.
    pub fn subscribe(tap: &AudioTap, origin_ns: u64) -> Self {
        Self::from_receiver(tap.subscribe(DEFAULT_TAP_CAPACITY), origin_ns)
    }

    /// Constructs a mixer directly over a pre-created frame receiver.
    pub fn from_receiver(frames: Receiver<AudioTapFrame>, origin_ns: u64) -> Self {
        Self {
            frames,
            origin_ns,
            lookback_ns: DEFAULT_LOOKBACK_NS,
            cursor: 0,
            protected_floor_sample: 0,
            next: [0; 2],
            queued: VecDeque::new(),
            pending: VecDeque::new(),
            has_audio: false,
            privacy_state: MixerPrivacyState::Active,
        }
    }

    /// Overrides the lookback coalescing window (default [`DEFAULT_LOOKBACK_NS`] = 50 ms).
    pub const fn with_lookback_ns(mut self, lookback_ns: u64) -> Self {
        self.lookback_ns = lookback_ns;
        self
    }

    /// Configured lookback window in nanoseconds.
    pub const fn lookback_ns(&self) -> u64 {
        self.lookback_ns
    }

    /// Recording origin timestamp in nanoseconds.
    pub const fn origin_ns(&self) -> u64 {
        self.origin_ns
    }

    /// Current output sample cursor at 48 kHz relative to `origin_ns`.
    pub const fn cursor_samples(&self) -> u64 {
        self.cursor
    }

    /// Current [`MixerPrivacyState`].
    pub const fn privacy_state(&self) -> MixerPrivacyState {
        self.privacy_state
    }

    /// Returns `true` once any unmuted audio packet has been observed or queued.
    pub fn has_audio(&self) -> bool {
        self.has_audio || !self.queued.is_empty()
    }

    /// Converts a monotonic nanosecond timestamp into a 48 kHz sample index relative to `origin_ns`.
    pub fn position(&self, ns: u64) -> u64 {
        (u128::from(ns.saturating_sub(self.origin_ns)) * u128::from(MIX_RATE_HZ) / 1_000_000_000)
            as u64
    }

    /// Immediately transitions the mixer into or out of [`MixerPrivacyState::ProtectedPaused`].
    ///
    /// Entering `ProtectedPaused` immediately volatile-zeros all queued and pending
    /// PCM buffers, discards buffered channel packets, resets per-lane jitter cursors,
    /// and raises the protected sample watermark to `position(now_ns)`.
    pub fn set_protected_paused(&mut self, paused: bool, now_ns: u64) {
        if paused {
            self.privacy_state = MixerPrivacyState::ProtectedPaused;
            self.purge_and_zeroize(now_ns);
        } else {
            self.privacy_state = MixerPrivacyState::Active;
        }
    }

    /// Drains audio up to `now_ns - lookback_ns` (or `now_ns` when `flushing == true`).
    ///
    /// Applies the 50 ms lookback window during steady-state recording so delayed
    /// microphone packets have time to arrive before earlier-scheduled playback or
    /// loopback packets are finalized.
    pub fn drain_with_lookback(
        &mut self,
        now_ns: u64,
        flushing: bool,
        privacy: MixerPrivacyState,
        emit: impl FnMut(u64, &[i16]),
    ) {
        let muted = matches!(privacy, MixerPrivacyState::ProtectedPaused);
        let until_ns = if flushing || muted {
            now_ns
        } else {
            now_ns.saturating_sub(self.lookback_ns)
        };
        self.drain(until_ns, muted, emit);
    }

    /// Emits up to 20 ms (`960` samples @ 48 kHz) per callback up to `until_ns`,
    /// passing `(first_sample_index, pcm_slice)`.
    ///
    /// - Emits nothing before the first real non-muted audio packet (even during pauses).
    /// - When `protected_paused` is `true`, immediately zeros all pending/queued audio,
    ///   drops incoming packets, raises the anti-replay protection floor, and emits
    ///   pure-zero `[0i16]` PCM silence across the paused span if audio has started.
    pub fn drain(
        &mut self,
        until_ns: u64,
        protected_paused: bool,
        mut emit: impl FnMut(u64, &[i16]),
    ) {
        let end = self.position(until_ns);
        if protected_paused {
            self.privacy_state = MixerPrivacyState::ProtectedPaused;
            self.purge_and_zeroize(until_ns);
        } else {
            self.privacy_state = MixerPrivacyState::Active;
            // Playback/loopback may be timestamped slightly ahead of mic callbacks.
            // Keep packets sorted until the lookback cutoff passes them.
            self.queued.extend(self.frames.try_iter());
            self.queued
                .make_contiguous()
                .sort_by_key(|f| f.timestamp_ns);
            while let Some(frame) = self.queued.pop_front() {
                if frame.timestamp_ns >= until_ns {
                    self.queued.push_front(frame);
                    break;
                }
                self.mix(frame);
            }
        }

        if !self.has_audio {
            // Never rewind past a protected/muted interval.
            self.cursor = self.cursor.max(end);
            return;
        }

        let mut chunk = [0i16; DEFAULT_CHUNK_SAMPLES];
        while self.cursor < end {
            let count = chunk.len().min((end - self.cursor) as usize);
            if protected_paused {
                chunk[..count].fill(0);
            } else {
                for sample in &mut chunk[..count] {
                    *sample = self.pending.pop_front().unwrap_or(0);
                }
            }
            emit(self.cursor, &chunk[..count]);
            self.cursor += count as u64;
        }
    }

    fn purge_and_zeroize(&mut self, until_ns: u64) {
        for mut frame in self.frames.try_iter() {
            frame.zeroize();
        }
        while let Some(mut frame) = self.queued.pop_front() {
            frame.zeroize();
        }
        volatile_zeroize_deque(&mut self.pending);
        self.next = [0; 2];
        let floor = self.position(until_ns);
        self.protected_floor_sample = self.protected_floor_sample.max(floor).max(self.cursor);
    }

    fn mix(&mut self, mut frame: AudioTapFrame) {
        if frame.samples.is_empty() {
            return;
        }
        let lane = frame.source.lane_index();
        let factor = frame.source.upsample_factor();
        let mut start = self.position(frame.timestamp_ns);
        let prev_next = self.next[lane];
        // Coalesce sub-5 ms callback jitter independently per source lane.
        if prev_next != 0 && start.abs_diff(prev_next) < JITTER_COALESCE_SAMPLES {
            start = prev_next;
        }
        let end = start.saturating_add((frame.samples.len() * factor) as u64);
        let floor = self.cursor.max(self.protected_floor_sample);
        if end <= floor {
            frame.zeroize();
            return;
        }
        self.next[lane] = end;
        if !self.has_audio {
            self.cursor = start.max(floor);
            self.has_audio = true;
        }
        let effective_start = start.max(self.cursor).max(self.protected_floor_sample);
        if end <= effective_start {
            frame.zeroize();
            return;
        }
        let len = (end - self.cursor) as usize;
        if self.pending.len() < len {
            self.pending.resize(len, 0);
        }
        let skipped = effective_start.saturating_sub(start) as usize;
        let offset = effective_start.saturating_sub(self.cursor) as usize;
        for (i, dest) in self.pending.range_mut(offset..len).enumerate() {
            let sample_val = if factor == 1 {
                frame.samples[skipped + i]
            } else {
                let idx = (skipped + i) / factor;
                let phase = ((skipped + i) % factor) as i32;
                let a = frame.samples[idx];
                let b = frame.samples.get(idx + 1).copied().unwrap_or(a);
                let interp = i32::from(a) + (i32::from(b) - i32::from(a)) * phase / factor as i32;
                interp as i16
            };
            *dest = dest.saturating_add(sample_val);
        }
        frame.zeroize();
    }
}

impl Drop for AudioMixer {
    fn drop(&mut self) {
        for mut frame in self.frames.try_iter() {
            frame.zeroize();
        }
        while let Some(mut frame) = self.queued.pop_front() {
            frame.zeroize();
        }
        volatile_zeroize_deque(&mut self.pending);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn session_clock_preserves_capture_order_and_rejects_pre_origin_instants() {
        let origin_ns = timestamp_ns() + 10_000_000;
        let clock = SessionClock::from_origin_ns(origin_ns);
        let start = *PROCESS_ORIGIN + Duration::from_nanos(origin_ns);
        let t1 = clock.at_ns(start + Duration::from_millis(12)).unwrap();
        let t2 = clock.at_ns(start + Duration::from_millis(25)).unwrap();
        let t3 = clock.at_ns(start + Duration::from_millis(45)).unwrap();
        assert_eq!([t1, t2, t3], [12_000_000, 25_000_000, 45_000_000]);
        assert_eq!(clock.at_ns(start), Some(0));
        assert_eq!(clock.at_ns(start - Duration::from_millis(1)), None);
        assert_eq!(clock.recording_ns(t1), origin_ns + t1);
    }

    #[test]
    fn audio_tap_is_passive_and_enforces_slot_backpressure() {
        let tap = AudioTap::new();
        assert!(!tap.is_active());
        tap.try_push_mic(0, &[1; 320]);
        tap.try_push_loopback(1, &[2; 960]);
        assert_eq!(tap.dropped_frames(), 0);

        let rx = tap.subscribe(1);
        assert!(tap.is_active());
        tap.try_push_mic(2, &[]);
        tap.try_push_mic(3, &[10, 20]);
        // Capacity is 1 -> second frame is dropped instead of blocking hardware callback.
        tap.try_push_loopback(4, &[30, 40]);
        assert_eq!(tap.dropped_frames(), 1);

        let first = rx.try_recv().unwrap();
        let cloned = first.clone();
        assert_eq!((first.source, first.timestamp_ns), (TapSource::Mic16k, 3));
        assert_eq!(first.samples, [10, 20]);

        // Slot stays occupied until `first` is dropped, even if cloned.
        tap.try_push_playback(5, &[50]);
        assert_eq!(tap.dropped_frames(), 2);

        drop(first);
        tap.try_push_loopback(6, &[60]);
        let next = rx.try_recv().unwrap();
        assert_eq!(
            (next.source, next.timestamp_ns),
            (TapSource::Loopback48k, 6)
        );
        assert_eq!(cloned.samples, [10, 20]);

        tap.unsubscribe();
        assert!(!tap.is_active());
        tap.try_push_mic(7, &[70]);
        assert_eq!(tap.dropped_frames(), 2);
    }

    #[test]
    fn mixer_upsamples_saturates_and_zeros_immediately_on_protected_paused() {
        let tap = AudioTap::new();
        let mut mixer = AudioMixer::subscribe(&tap, 0);

        // No audio yet -> emits nothing.
        mixer.drain(1_000_000_000, false, |_, _| panic!("video only"));
        assert!(!mixer.has_audio());

        // 16 kHz mic (3x) + 24 kHz playback (2x) aligned at t = 1.1s (sample 52_800).
        // Mic [0, 300] -> [0, 100, 200, 300, 300, 300]
        // Play [0, 20, 40] -> [0, 10, 20, 30, 40, 40]
        // Sum: [0, 110, 220, 330, 340, 340]
        tap.try_push_mic(1_100_000_000, &[0, 300]);
        tap.try_push_playback(1_100_000_000, &[0, 20, 40]);
        let mut pcm = Vec::new();
        mixer.drain(1_100_125_000, false, |start, samples| {
            assert_eq!(start, 52_800);
            pcm.extend_from_slice(samples);
        });
        assert!(mixer.has_audio());
        assert_eq!(pcm, [0, 110, 220, 330, 340, 340]);

        // Saturation test with 16 kHz mic + 48 kHz loopback.
        tap.try_push_mic(1_100_125_000, &[30_000, -30_000]);
        tap.try_push_loopback(1_100_125_000, &[10_000, 0, 0, -10_000, -10_000, -10_000]);
        mixer.drain(1_100_250_000, false, |_, s| pcm.extend_from_slice(s));
        assert_eq!(pcm[6], i16::MAX);
        assert_eq!(pcm[11], i16::MIN);

        // ProtectedPaused immediately zeroes buffered & incoming packets and emits 960 zero samples (20 ms).
        tap.try_push_mic(1_100_250_000, &[777; 320]);
        tap.try_push_loopback(1_100_250_000, &[888; 960]);
        mixer.drain(1_120_250_000, true, |_, s| pcm.extend_from_slice(s));
        assert_eq!(mixer.privacy_state(), MixerPrivacyState::ProtectedPaused);
        assert_eq!(&pcm[12..], &[0i16; 960]);

        // Resume emits new post-pause packets cleanly.
        tap.try_push_loopback(1_120_250_000, &[123, 456]);
        mixer.drain(1_120_291_667, false, |_, s| pcm.extend_from_slice(s));
        assert_eq!(mixer.privacy_state(), MixerPrivacyState::Active);
        assert_eq!(&pcm[972..], &[123, 456]);
    }

    #[test]
    fn delayed_packet_cannot_leak_protected_samples_after_resume() {
        let tap = AudioTap::new();
        let mut mixer = AudioMixer::subscribe(&tap, 0);

        // Packet captured during a ProtectedPaused interval.
        tap.try_push_mic(100_000_000, &[500; 320]);
        mixer.drain(120_000_000, true, |_, _| {
            panic!("must not emit before audio starts")
        });

        // Even if the caller passes an earlier clock or a delayed packet arrives after resume,
        // the protected floor prevents it from ever leaking into output.
        mixer.drain(90_000_000, false, |_, _| panic!("still video only"));
        tap.try_push_mic(100_000_000, &[500; 320]);
        mixer.drain(140_000_000, false, |_, _| {
            panic!("stale protected audio must drop")
        });
        assert!(!mixer.has_audio());
    }

    #[test]
    fn fifty_ms_lookback_lets_late_mic_mix_with_earlier_loopback() {
        let tap = AudioTap::new();
        let mut mixer = AudioMixer::subscribe(&tap, 1_000_000_000);
        assert_eq!(mixer.lookback_ns(), DEFAULT_LOOKBACK_NS);

        // Loopback arrives first timestamped at +20 ms (1_020_000_000).
        tap.try_push_loopback(1_020_000_000, &[100; 960]);
        // At now = +55 ms, 50 ms lookback stops at +5 ms -> holds loopback queued!
        mixer.drain_with_lookback(1_055_000_000, false, MixerPrivacyState::Active, |_, _| {
            panic!("too early inside 50 ms lookback")
        });

        // Late mic packet covering +10 ms..+30 ms arrives before +60 ms cutoff.
        tap.try_push_mic(1_010_000_000, &[200; 320]);
        let mut pcm = Vec::new();
        // Now = +90 ms -> lookback cutoff is +40 ms -> emits +10 ms..+40 ms (1440 samples).
        mixer.drain_with_lookback(
            1_090_000_000,
            false,
            MixerPrivacyState::Active,
            |start, samples| {
                assert_eq!(start, 480 + pcm.len() as u64);
                pcm.extend_from_slice(samples);
            },
        );
        assert_eq!(pcm.len(), 1440);
        assert_eq!(&pcm[..480], &[200; 480]);
        assert_eq!(&pcm[480..960], &[300; 480]);
        assert_eq!(&pcm[960..], &[100; 480]);
    }

    #[test]
    fn set_protected_paused_immediately_zeros_pending_mix_buffer() {
        let tap = AudioTap::new();
        let mut mixer = AudioMixer::subscribe(&tap, 0);
        // Push a 20 ms loopback packet at t = 0, drain only 10 ms so 10 ms stays in `pending`.
        tap.try_push_loopback(0, &[900; 960]);
        let mut first_half = Vec::new();
        mixer.drain(10_000_000, false, |_, s| first_half.extend_from_slice(s));
        assert_eq!(first_half.len(), 480);
        assert!(first_half.iter().all(|&v| v == 900));

        // Flip to ProtectedPaused right at 10 ms -> remaining 10 ms in `pending` must be zeroed instantly!
        mixer.set_protected_paused(true, 10_000_000);
        let mut second_half = Vec::new();
        mixer.drain(20_000_000, true, |_, s| second_half.extend_from_slice(s));
        assert_eq!(second_half.len(), 480);
        assert!(second_half.iter().all(|&v| v == 0));
    }

    #[test]
    fn stereo_and_f32_downmix_helpers_preserve_amplitude_and_clamp_safely() {
        assert_eq!(
            downmix_stereo_i16(&[1000, 3000, -4000, 2000]),
            vec![2000, -1000]
        );
        assert_eq!(
            f32_interleaved_to_pcm16_mono(&[1.0, 1.0, -1.0, -1.0, 0.5, -0.5, f32::NAN, 0.0], 2),
            vec![i16::MAX, i16::MIN, 0, 0]
        );
    }
}
