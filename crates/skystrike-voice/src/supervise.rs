//! WASAPI capture supervision, hotplug recovery, microphone health diagnostics,
//! zero-lock [`AudioTap`] with RAII [`Slot`] backpressure, exact fractional-remainder
//! [`SampleCursor`], atomic [`AudioDrops`] counters, and verified [`AudioTopologyConfig::Isolated`]
//! headset bypass.
//!
//! Designed to sit cleanly atop SkyStrike's native WASAPI / ONNX voice pipeline with zero
//! locks or allocations on the live hardware audio callback thread when inactive.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc as std_mpsc};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep_until};

use crate::VoiceError;

/// Standard mono capture sample rate (`16 kHz`) fed into STT and VAD.
pub const TAP_MIC_RATE_HZ: u32 = 16_000;
/// Standard mono playback sample rate (`24 kHz`) rendered by TTS / live voice.
pub const TAP_PLAYBACK_RATE_HZ: u32 = 24_000;
/// Canonical 20 ms microphone packet length at `16 kHz` (`320` samples).
pub const CAPTURE_PACKET_SAMPLES: usize = 320;
/// Default packet stall watchdog deadline (`2 s`) for both first-packet arrival and mid-stream stalls.
pub const PACKET_TIMEOUT: Duration = Duration::from_secs(2);
/// Default exponential WASAPI hotplug recovery backoff schedule (`100..=1600 ms`, `3.1 s` total).
pub const WASAPI_BACKOFF_MS: [u64; 5] = [100, 200, 400, 800, 1600];
/// Maximum microphone diagnostic test duration (`30 s`).
pub const MAX_DIAGNOSTIC_DURATION: Duration = Duration::from_secs(30);

/// Win32 WASAPI `AUDCLNT_E_DEVICE_INVALIDATED` (`0x88890004`): endpoint unplugged or default changed.
pub const AUDCLNT_E_DEVICE_INVALIDATED: i32 = 0x8889_0004_u32 as i32;
/// Win32 WASAPI `AUDCLNT_E_DEVICE_IN_USE` (`0x8889000A`): endpoint temporarily locked exclusively.
pub const AUDCLNT_E_DEVICE_IN_USE: i32 = 0x8889_000A_u32 as i32;
/// Win32 WASAPI `AUDCLNT_E_ENDPOINT_CREATE_FAILED` (`0x8889000F`): endpoint creation race during plug/unplug.
pub const AUDCLNT_E_ENDPOINT_CREATE_FAILED: i32 = 0x8889_000F_u32 as i32;
/// Win32 WASAPI `AUDCLNT_E_SERVICE_NOT_RUNNING` (`0x88890010`): Windows Audio service restarting.
pub const AUDCLNT_E_SERVICE_NOT_RUNNING: i32 = 0x8889_0010_u32 as i32;
/// Win32 WASAPI `AUDCLNT_E_RESOURCES_INVALIDATED` (`0x88890026`): audio engine session invalidated.
pub const AUDCLNT_E_RESOURCES_INVALIDATED: i32 = 0x8889_0026_u32 as i32;
/// Win32 `AUDCLNT_E_UNSUPPORTED_FORMAT` (`0x88890008`): mix/capture format rejected by endpoint.
pub const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008_u32 as i32;
/// Win32 `E_ACCESSDENIED` (`0x80070005`): microphone privacy permission denied.
pub const E_ACCESSDENIED: i32 = 0x8007_0005_u32 as i32;

// ============================================================================
// WASAPI Supervision Policy & State Machine
// ============================================================================

/// Categorized WASAPI / capture stream failure driving supervision backoff and format fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasapiFailureKind {
    /// `AUDCLNT_E_DEVICE_INVALIDATED` (or resources invalidated / default endpoint switched).
    DeviceInvalidated,
    /// `AUDCLNT_E_ENDPOINT_CREATE_FAILED` during transient hotplug or AudioSrv restart.
    EndpointCreateFailed,
    /// `AUDCLNT_E_DEVICE_IN_USE` while another app briefly holds exclusive mode.
    DeviceInUse,
    /// No audio packets arrived within [`PACKET_TIMEOUT`] (`2 s`).
    PacketTimeout,
    /// Requested channel layout / sample format rejected (`AUDCLNT_E_UNSUPPORTED_FORMAT`).
    UnsupportedFormat,
    /// OS privacy permission denied (`E_ACCESSDENIED`) — never retried.
    PermissionDenied,
    /// Non-recoverable failure that immediately transitions the device to `Degraded`.
    Fatal,
}

impl WasapiFailureKind {
    /// Classifies a Win32 WASAPI `HRESULT` into its supervision failure category.
    #[must_use]
    pub const fn from_hresult(hr: i32) -> Self {
        match hr {
            AUDCLNT_E_DEVICE_INVALIDATED | AUDCLNT_E_RESOURCES_INVALIDATED => {
                Self::DeviceInvalidated
            }
            AUDCLNT_E_ENDPOINT_CREATE_FAILED | AUDCLNT_E_SERVICE_NOT_RUNNING => {
                Self::EndpointCreateFailed
            }
            AUDCLNT_E_DEVICE_IN_USE => Self::DeviceInUse,
            AUDCLNT_E_UNSUPPORTED_FORMAT => Self::UnsupportedFormat,
            E_ACCESSDENIED => Self::PermissionDenied,
            _ => Self::Fatal,
        }
    }

    /// Returns `true` if this failure should be retried under the WASAPI recovery backoff policy.
    #[must_use]
    pub const fn is_recoverable(self) -> bool {
        matches!(
            self,
            Self::DeviceInvalidated
                | Self::EndpointCreateFailed
                | Self::DeviceInUse
                | Self::PacketTimeout
        )
    }
}

/// Structured capture stream error surfaced to [`supervise_capture`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasapiStreamError {
    pub kind: WasapiFailureKind,
    pub hresult: Option<i32>,
    pub message: String,
}

impl WasapiStreamError {
    #[must_use]
    pub fn new(kind: WasapiFailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            hresult: None,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn from_hresult(hr: i32, message: impl Into<String>) -> Self {
        Self {
            kind: WasapiFailureKind::from_hresult(hr),
            hresult: Some(hr),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn packet_timeout(first_packet: bool) -> Self {
        let msg = if first_packet {
            "Timed out waiting 2 s for the first microphone packet"
        } else {
            "Microphone stalled for 2 s"
        };
        Self::new(WasapiFailureKind::PacketTimeout, msg)
    }
}

impl std::fmt::Display for WasapiStreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(hr) = self.hresult {
            write!(f, "{} (0x{:08X})", self.message, hr as u32)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for WasapiStreamError {}

/// Live supervision health state of the active microphone capture device.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceDeviceState {
    #[default]
    Healthy,
    Recovering {
        attempt: u8,
    },
    Degraded {
        reason: String,
    },
}

/// Recovery and stall-watchdog policy for WASAPI capture supervision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasapiSupervisePolicy {
    /// Ordered retry backoff delays in milliseconds (`[100, 200, 400, 800, 1600]`).
    pub backoff_ms: Vec<u64>,
    /// Maximum silence between hardware packet notifications before declaring a stall (`2 s`).
    pub packet_timeout: Duration,
}

impl Default for WasapiSupervisePolicy {
    fn default() -> Self {
        Self {
            backoff_ms: WASAPI_BACKOFF_MS.to_vec(),
            packet_timeout: PACKET_TIMEOUT,
        }
    }
}

impl WasapiSupervisePolicy {
    /// Returns the backoff delay for zero-based `attempt`, or `None` once the retry budget is spent.
    #[must_use]
    pub fn backoff_for_attempt(&self, attempt: usize) -> Option<Duration> {
        self.backoff_ms
            .get(attempt)
            .copied()
            .map(Duration::from_millis)
    }

    /// Evaluates whether `error` is recoverable at zero-based `attempt` and returns the sleep delay.
    #[must_use]
    pub fn next_retry_delay(&self, kind: WasapiFailureKind, attempt: usize) -> Option<Duration> {
        if !kind.is_recoverable() {
            return None;
        }
        self.backoff_for_attempt(attempt)
    }

    /// Total cumulative backoff duration across all configured retry attempts.
    #[must_use]
    pub fn total_backoff(&self) -> Duration {
        Duration::from_millis(self.backoff_ms.iter().copied().sum())
    }

    /// Maximum number of recovery retries before transitioning to [`VoiceDeviceState::Degraded`].
    #[must_use]
    pub fn max_retries(&self) -> usize {
        self.backoff_ms.len()
    }
}

/// Event emitted from an active capture stream to its [`supervise_capture`] monitor.
pub type CaptureHeartbeat = Result<(), WasapiStreamError>;

/// Sample encoding advertised by a WASAPI capture endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureSampleFormat {
    F32,
    I16,
    I24,
    I32,
}

/// Candidate capture format evaluated during WASAPI `IsFormatSupported` negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CaptureFormatCandidate {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub format: CaptureSampleFormat,
}

impl CaptureFormatCandidate {
    #[must_use]
    pub const fn new(sample_rate_hz: u32, channels: u16, format: CaptureSampleFormat) -> Self {
        Self {
            sample_rate_hz,
            channels,
            format,
        }
    }

    /// Heuristic preference key prioritizing `16 kHz` / `48 kHz` mono/stereo `F32`/`I16` layouts.
    fn preference_rank(self) -> (u8, u8, u8, u32) {
        let rate_tier = match self.sample_rate_hz {
            TAP_MIC_RATE_HZ => 3,
            48_000 => 2,
            44_100 | 32_000 | 24_000 => 1,
            _ => 0,
        };
        let channel_tier = match self.channels {
            1 => 3,
            2 => 2,
            3..=8 => 1,
            _ => 0,
        };
        let format_tier = match self.format {
            CaptureSampleFormat::F32 => 3,
            CaptureSampleFormat::I16 => 2,
            CaptureSampleFormat::I32 => 1,
            CaptureSampleFormat::I24 => 0,
        };
        (rate_tier, channel_tier, format_tier, self.sample_rate_hz)
    }
}

/// Negotiates a WASAPI capture format with multi-channel fallback.
///
/// - When `stalled` is `false`, attempts the endpoint's native mix format first.
/// - When `stalled` is `true` and the native layout has `> 2` channels (e.g. a 4-channel
///   laptop beamforming array that opens cleanly but emits zero packets), tries advertised
///   alternative formats first before falling back to the native layout.
/// - Immediately propagates device-loss or permission errors without probing fallback formats.
pub fn negotiate_capture_format<S, I>(
    default_format: Result<CaptureFormatCandidate, WasapiStreamError>,
    advertised_formats: impl FnOnce() -> Result<I, WasapiStreamError>,
    stalled: bool,
    mut open: impl FnMut(CaptureFormatCandidate) -> Result<S, WasapiStreamError>,
) -> Result<S, WasapiStreamError>
where
    I: IntoIterator<Item = CaptureFormatCandidate>,
{
    let native = default_format.as_ref().ok().copied();
    let is_format_rejection = |err: &WasapiStreamError| {
        err.kind == WasapiFailureKind::UnsupportedFormat
            || (err.kind == WasapiFailureKind::Fatal && native.is_some_and(|c| c.channels > 2))
    };

    let deferred_native = match default_format {
        Ok(cfg) if stalled && cfg.channels > 2 => Ok(cfg),
        default_res => match default_res.and_then(&mut open) {
            Err(err) if is_format_rejection(&err) => Err(err),
            result => return result,
        },
    };

    let mut candidates: Vec<CaptureFormatCandidate> = advertised_formats()?.into_iter().collect();
    candidates.sort_by_key(|c| std::cmp::Reverse(c.preference_rank()));
    candidates.dedup();

    for candidate in candidates {
        if native == Some(candidate) {
            continue;
        }
        match open(candidate) {
            Err(err) if is_format_rejection(&err) => continue,
            result => return result,
        }
    }

    deferred_native.and_then(open)
}

/// Runs a supervised capture lifecycle with hotplug recovery and a 2-second packet stall watchdog.
///
/// - Each generation receives a fresh `mpsc::channel(2)` heartbeat channel so stale errors from
///   an invalidated endpoint can never contaminate its replacement.
/// - Receiving the first packet resets `attempt = 0` and reports [`VoiceDeviceState::Healthy`].
/// - Recoverable failures (`AUDCLNT_E_DEVICE_INVALIDATED`, `AUDCLNT_E_ENDPOINT_CREATE_FAILED`,
///   `AUDCLNT_E_DEVICE_IN_USE`, or 2 s `PACKET_TIMEOUT`) sleep through `policy.backoff_ms`
///   (`[100, 200, 400, 800, 1600] ms`) while watching `out_tx.closed()`.
/// - Exhausting the retry budget or hitting a non-recoverable error reports
///   [`VoiceDeviceState::Degraded`] and delivers a terminal [`VoiceError::AudioDevice`] to `out_tx`.
pub async fn supervise_capture<T, S, F>(
    policy: &WasapiSupervisePolicy,
    out_tx: &mpsc::Sender<Result<T, VoiceError>>,
    mut open: impl FnMut(mpsc::Sender<CaptureHeartbeat>, bool) -> F,
    mut on_state_change: impl FnMut(VoiceDeviceState),
) where
    F: Future<Output = Result<S, WasapiStreamError>>,
{
    let mut attempt = 0usize;
    let mut started = false;
    let mut stalled = false;

    loop {
        let (hb_tx, hb_rx) = mpsc::channel(2);
        let first_deadline = Instant::now() + policy.packet_timeout;

        let open_result = tokio::select! {
            biased;
            _ = out_tx.closed() => return,
            res = open(hb_tx, stalled) => res,
        };

        let error = match open_result {
            Err(err) => err,
            Ok(_stream_guard) => {
                started = true;
                let Some((err, timed_out)) =
                    monitor_stream(out_tx, hb_rx, first_deadline, policy.packet_timeout, || {
                        attempt = 0;
                        on_state_change(VoiceDeviceState::Healthy);
                    })
                    .await
                else {
                    return;
                };
                stalled = timed_out;
                err
            }
        };

        if let Some(delay) = policy.next_retry_delay(error.kind, attempt) {
            attempt += 1;
            on_state_change(VoiceDeviceState::Recovering {
                attempt: u8::try_from(attempt).unwrap_or(u8::MAX),
            });
            tokio::select! {
                biased;
                _ = out_tx.closed() => return,
                _ = tokio::time::sleep(delay) => continue,
            }
        }

        let reason = error.to_string();
        on_state_change(VoiceDeviceState::Degraded {
            reason: reason.clone(),
        });
        let prefix = if started {
            "WASAPI capture failed"
        } else {
            "WASAPI microphone unavailable"
        };
        let _ = out_tx
            .send(Err(VoiceError::AudioDevice(format!("{prefix}: {reason}"))))
            .await;
        return;
    }
}

async fn monitor_stream<T>(
    out_tx: &mpsc::Sender<Result<T, VoiceError>>,
    mut heartbeats: mpsc::Receiver<CaptureHeartbeat>,
    mut deadline: Instant,
    packet_timeout: Duration,
    on_first_packet: impl FnOnce(),
) -> Option<(WasapiStreamError, bool)> {
    let mut first = Some(on_first_packet);
    loop {
        tokio::select! {
            biased;
            _ = out_tx.closed() => return None,
            event = heartbeats.recv() => match event {
                Some(Ok(())) => {
                    deadline = Instant::now() + packet_timeout;
                    if let Some(ready) = first.take() {
                        ready();
                    }
                }
                Some(Err(err)) => return Some((err, false)),
                None => {
                    return Some((
                        WasapiStreamError::from_hresult(
                            AUDCLNT_E_DEVICE_INVALIDATED,
                            "capture stream ended unexpectedly",
                        ),
                        false,
                    ));
                }
            },
            _ = sleep_until(deadline) => {
                return Some((WasapiStreamError::packet_timeout(first.is_some()), true));
            }
        }
    }
}

// ============================================================================
// Microphone Health Diagnostics
// ============================================================================

/// Diagnostic health classification produced by [`measure_microphone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicHealth {
    /// Zero complete packets arrived before the diagnostic window expired.
    NoPackets,
    /// At least one packet arrived, then delivery stalled for [`PACKET_TIMEOUT`] (`2 s`).
    Stalled,
    /// Packets arrived continuously, but every sample was zero (muted/disconnected capsule).
    Silent,
    /// Non-zero audio signal arrived continuously without stalling.
    Active,
}

/// Summary report emitted by [`measure_microphone`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicrophoneDiagnostics {
    pub device_id: String,
    pub device_name: String,
    pub sample_rate_hz: u32,
    pub packets: usize,
    pub peak: u16,
    pub peak_rms_dbfs: f32,
    pub status: MicHealth,
}

/// Measures incoming `16 kHz` PCM16 capture packets for up to `duration` (clamped to `30 s`),
/// applying a `2 s` [`PACKET_TIMEOUT`] stall watchdog even while recovery is underway.
pub async fn measure_microphone(
    device_id: impl Into<String>,
    device_name: impl Into<String>,
    duration: Duration,
    mut frames: mpsc::Receiver<Result<Vec<i16>, VoiceError>>,
) -> Result<MicrophoneDiagnostics, VoiceError> {
    measure_microphone_with_timeout(
        device_id,
        device_name,
        duration,
        PACKET_TIMEOUT,
        &mut frames,
    )
    .await
}

/// Configurable variant of [`measure_microphone`] for deterministic timeout testing.
pub async fn measure_microphone_with_timeout(
    device_id: impl Into<String>,
    device_name: impl Into<String>,
    duration: Duration,
    packet_timeout: Duration,
    frames: &mut mpsc::Receiver<Result<Vec<i16>, VoiceError>>,
) -> Result<MicrophoneDiagnostics, VoiceError> {
    let mut report = MicrophoneDiagnostics {
        device_id: device_id.into(),
        device_name: device_name.into(),
        sample_rate_hz: TAP_MIC_RATE_HZ,
        packets: 0,
        peak: 0,
        peak_rms_dbfs: -120.0,
        status: MicHealth::NoPackets,
    };

    let mut last_packet = Instant::now();
    let end = last_packet + duration.min(MAX_DIAGNOSTIC_DURATION);

    loop {
        let stall_deadline = last_packet + packet_timeout;
        tokio::select! {
            biased;
            _ = sleep_until(end.min(stall_deadline)) => {
                if stall_deadline <= end && report.packets > 0 {
                    report.status = MicHealth::Stalled;
                }
                break;
            }
            maybe_frame = frames.recv() => {
                let Some(samples) = maybe_frame.transpose()? else {
                    break;
                };
                if samples.is_empty() {
                    continue;
                }
                last_packet = Instant::now();
                report.packets += 1;
                let pkt_peak = samples
                    .iter()
                    .map(|s| s.unsigned_abs())
                    .max()
                    .unwrap_or(0);
                report.peak = report.peak.max(pkt_peak);
                let rms_db = packet_rms_dbfs(&samples);
                if rms_db > report.peak_rms_dbfs {
                    report.peak_rms_dbfs = rms_db;
                }
                report.status = if report.peak == 0 {
                    MicHealth::Silent
                } else {
                    MicHealth::Active
                };
            }
        }
    }

    Ok(report)
}

fn packet_rms_dbfs(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let mean = sum_sq / (samples.len() as f64);
    if mean <= 0.0 {
        return -120.0;
    }
    (10.0 * mean.log10()) as f32
}

// ============================================================================
// Zero-Lock AudioTap with RAII Slot Backpressure
// ============================================================================

/// Audio stream origin recorded by [`AudioTap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapSource {
    Mic16k,
    Playback24k,
}

/// RAII capacity permit held by an original [`AudioTapFrame`].
///
/// Releasing the frame returns one slot to the owning subscription's atomic budget so a
/// downstream mixer queuing future playback frames still enforces bounded memory.
#[derive(Debug)]
pub struct Slot {
    available: Arc<AtomicUsize>,
}

impl Slot {
    fn acquire(available: &Arc<AtomicUsize>) -> Option<Self> {
        let mut current = available.load(Ordering::Relaxed);
        loop {
            let next = current.checked_sub(1)?;
            match available.compare_exchange_weak(
                current,
                next,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(Self {
                        available: Arc::clone(available),
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.available.fetch_add(1, Ordering::Release);
    }
}

/// One timestamped mono PCM16 packet captured by [`AudioTap`].
///
/// Cloning an [`AudioTapFrame`] copies its payload without cloning its RAII [`Slot`], ensuring
/// only the original frame owns backpressure capacity in its originating subscription.
pub struct AudioTapFrame {
    pub source: TapSource,
    pub timestamp_ns: u64,
    pub samples: Vec<i16>,
    _slot: Option<Slot>,
}

impl AudioTapFrame {
    /// Returns `true` if this frame currently holds a live backpressure [`Slot`].
    #[must_use]
    pub fn holds_slot(&self) -> bool {
        self._slot.is_some()
    }
}

impl std::fmt::Debug for AudioTapFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioTapFrame")
            .field("source", &self.source)
            .field("timestamp_ns", &self.timestamp_ns)
            .field("samples", &self.samples.len())
            .field("holds_slot", &self._slot.is_some())
            .finish()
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

struct TapSubscription {
    tx: std_mpsc::SyncSender<AudioTapFrame>,
    available: Arc<AtomicUsize>,
}

/// Passive non-blocking single-subscriber PCM observer.
///
/// When inactive (`is_active() == false`), [`Self::try_push_mic`] and [`Self::try_push_playback`]
/// perform a single atomic load with **zero locks** and **zero allocations**. When active, a
/// contended writer or full capacity budget drops excess frames immediately without ever blocking
/// a hardware WASAPI callback thread.
pub struct AudioTap {
    active: AtomicBool,
    subscription: RwLock<Option<TapSubscription>>,
    dropped: AtomicU64,
}

impl Default for AudioTap {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            subscription: RwLock::new(None),
            dropped: AtomicU64::new(0),
        }
    }
}

impl AudioTap {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Replaces any prior subscriber with a fresh bounded subscription of `capacity` frames.
    ///
    /// Slots are owned by each original [`AudioTapFrame`] until dropped, including frames already
    /// received by a recorder mixer and buffered for future synchronization.
    pub fn subscribe(&self, capacity: usize) -> std_mpsc::Receiver<AudioTapFrame> {
        let cap = capacity.max(1);
        let (tx, rx) = std_mpsc::sync_channel(cap);
        let mut guard = self
            .subscription
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(TapSubscription {
            tx,
            available: Arc::new(AtomicUsize::new(cap)),
        });
        self.active.store(true, Ordering::Release);
        rx
    }

    /// Detaches the active subscriber and immediately restores the zero-lock fast path.
    pub fn unsubscribe(&self) {
        self.active.store(false, Ordering::Release);
        let mut guard = self
            .subscription
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    /// Total frames dropped due to lock contention, exhausted [`Slot`] budget, or disconnected receiver.
    #[must_use]
    pub fn dropped_frames(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Non-blocking push of a `16 kHz` mono microphone packet.
    pub fn try_push_mic(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Mic16k, timestamp_ns, samples);
    }

    /// Non-blocking push of a `24 kHz` mono playback packet.
    pub fn try_push_playback(&self, timestamp_ns: u64, samples: &[i16]) {
        self.try_push(TapSource::Playback24k, timestamp_ns, samples);
    }

    fn try_push(&self, source: TapSource, timestamp_ns: u64, samples: &[i16]) {
        if samples.is_empty() || !self.active.load(Ordering::Acquire) {
            return;
        }
        let Ok(guard) = self.subscription.try_read() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(sub) = guard.as_ref() else {
            return;
        };
        let Some(slot) = Slot::acquire(&sub.available) else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let frame = AudioTapFrame {
            source,
            timestamp_ns,
            samples: samples.to_vec(),
            _slot: Some(slot),
        };
        if sub.tx.try_send(frame).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// ============================================================================
// Exact Fractional-Remainder SampleCursor<const RATE: u32>
// ============================================================================

/// Monotonic, non-overlapping hardware-aligned nanosecond span for one audio packet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioInterval {
    pub start_ns: u64,
    pub end_ns: u64,
    pub sample_rate_hz: u32,
}

impl AudioInterval {
    #[must_use]
    pub const fn duration_ns(self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// Fractional-remainder nanosecond sample cursor for one audio device stream.
///
/// Prevents callback jitter from creating overlapping packet timestamps while tracking the
/// exact sub-nanosecond numerator remainder (`mod RATE`) so non-integer-nanosecond sample rates
/// such as `24 kHz` (`41,666.666... ns/sample`) and `44.1 kHz` accumulate **zero** long-term drift.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SampleCursor<const RATE: u32> {
    next_ns: u64,
    remainder: u64,
}

impl<const RATE: u32> SampleCursor<RATE> {
    const _NON_ZERO_RATE: () = assert!(RATE > 0, "SampleCursor RATE must be non-zero");

    #[must_use]
    pub const fn new() -> Self {
        let () = Self::_NON_ZERO_RATE;
        Self {
            next_ns: 0,
            remainder: 0,
        }
    }

    /// Stamps `count` samples starting no earlier than `start_ns` (or `self.next_ns` if jittered).
    pub fn stamp(&mut self, start_ns: u64, count: usize) -> AudioInterval {
        let start = start_ns.max(self.next_ns);
        let rate = u128::from(RATE);
        let numerator = (count as u128)
            .saturating_mul(1_000_000_000)
            .saturating_add(u128::from(self.remainder));
        let duration_ns = u64::try_from(numerator / rate).unwrap_or(u64::MAX);
        self.remainder = (numerator % rate) as u64;
        self.next_ns = start.saturating_add(duration_ns);
        AudioInterval {
            start_ns: start,
            end_ns: self.next_ns,
            sample_rate_hz: RATE,
        }
    }

    /// Stamps `count` samples whose packet ends at `end_ns` (QPC capture callback instant).
    pub fn ending_at(&mut self, end_ns: u64, count: usize) -> AudioInterval {
        let approx_duration =
            u64::try_from((count as u128).saturating_mul(1_000_000_000) / u128::from(RATE))
                .unwrap_or(u64::MAX);
        self.stamp(end_ns.saturating_sub(approx_duration), count)
    }

    #[must_use]
    pub const fn next_ns(&self) -> u64 {
        self.next_ns
    }

    #[must_use]
    pub const fn remainder(&self) -> u64 {
        self.remainder
    }

    pub fn reset(&mut self) {
        self.next_ns = 0;
        self.remainder = 0;
    }
}

/// Canonical `16 kHz` microphone capture timestamp cursor.
pub type MicCursor = SampleCursor<TAP_MIC_RATE_HZ>;
/// Canonical `24 kHz` speaker playback timestamp cursor.
pub type PlaybackCursor = SampleCursor<TAP_PLAYBACK_RATE_HZ>;

// ============================================================================
// Atomic AudioDrops Telemetry
// ============================================================================

/// Pipeline stage at which a bounded audio queue dropped a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioDropStage {
    /// Capture callback queue overflowed before consumer drained it.
    Capture,
    /// Downstream recognizer / live-bridge forward queue overflowed.
    Forward,
}

/// Point-in-time snapshot of [`AudioDrops`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioDropCounters {
    pub capture: u64,
    pub forward: u64,
}

impl AudioDropCounters {
    #[must_use]
    pub const fn total(self) -> u64 {
        self.capture.saturating_add(self.forward)
    }
}

/// Lock-free packet-loss counters shared across capture callbacks and forwarding monitors.
///
/// Recorder tap losses (`AudioTap::dropped_frames`) and intentionally gated silence are accounted
/// for separately so real voice-pipeline losses are never masked.
#[derive(Debug, Default)]
pub struct AudioDrops {
    capture: AtomicU64,
    forward: AtomicU64,
}

impl AudioDrops {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            capture: AtomicU64::new(0),
            forward: AtomicU64::new(0),
        }
    }

    pub fn record(&self, stage: AudioDropStage) {
        match stage {
            AudioDropStage::Capture => {
                self.capture.fetch_add(1, Ordering::Relaxed);
            }
            AudioDropStage::Forward => {
                self.forward.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[must_use]
    pub fn counters(&self) -> AudioDropCounters {
        AudioDropCounters {
            capture: self.capture.load(Ordering::Relaxed),
            forward: self.forward.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.capture.store(0, Ordering::Relaxed);
        self.forward.store(0, Ordering::Relaxed);
    }
}

// ============================================================================
// Verified Headset Isolation (`AudioTopologyConfig::Isolated`)
// ============================================================================

/// Acoustic coupling topology between active capture and playback endpoints.
///
/// Echo cancellation may only be bypassed when configured as [`AudioTopologyConfig::Isolated`]
/// **and** both the active capture and playback endpoint IDs exactly match the verified pair.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum AudioTopologyConfig {
    /// Acoustic coupling has not been verified (echo suppression remains active).
    #[default]
    Unknown,
    /// Loudspeaker and microphone share room air (echo suppression always active).
    SharedAcoustic,
    /// Verified acoustically isolated headset/earpiece pair identified by exact endpoint IDs.
    Isolated {
        verified_input_id: String,
        verified_output_id: String,
    },
}

impl AudioTopologyConfig {
    /// Convenience constructor for [`Self::Isolated`].
    #[must_use]
    pub fn isolated(
        verified_input_id: impl Into<String>,
        verified_output_id: impl Into<String>,
    ) -> Self {
        Self::Isolated {
            verified_input_id: verified_input_id.into(),
            verified_output_id: verified_output_id.into(),
        }
    }

    /// Returns `true` iff this config is [`Self::Isolated`] with non-empty verified IDs that
    /// exactly match both active capture and playback endpoints.
    #[must_use]
    pub fn verified_isolation(
        &self,
        active_input_id: Option<&str>,
        active_output_id: Option<&str>,
    ) -> bool {
        let Self::Isolated {
            verified_input_id,
            verified_output_id,
        } = self
        else {
            return false;
        };
        let Some(active_in) = active_input_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        let Some(active_out) = active_output_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        let expected_in = verified_input_id.trim();
        let expected_out = verified_output_id.trim();
        !expected_in.is_empty()
            && !expected_out.is_empty()
            && expected_in == active_in
            && expected_out == active_out
    }
}

/// Thread-safe live topology tracker that automatically drops echo-bypass isolation whenever
/// device supervision leaves [`VoiceDeviceState::Healthy`] or active endpoint IDs drift.
#[derive(Debug, Default)]
pub struct AudioTopologyGuard {
    isolated: AtomicBool,
    state: Mutex<TopologySnapshot>,
}

#[derive(Debug, Clone, Default)]
struct TopologySnapshot {
    config: AudioTopologyConfig,
    active_input_id: Option<String>,
    active_output_id: Option<String>,
}

impl AudioTopologyGuard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the configured topology and active endpoint pair, recomputing verified isolation.
    pub fn update(
        &self,
        config: AudioTopologyConfig,
        active_input_id: Option<&str>,
        active_output_id: Option<&str>,
    ) -> bool {
        let verified = config.verified_isolation(active_input_id, active_output_id);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.config = config;
        guard.active_input_id = active_input_id.map(str::to_owned);
        guard.active_output_id = active_output_id.map(str::to_owned);
        self.isolated.store(verified, Ordering::Release);
        verified
    }

    /// Immediately revokes isolation when the microphone enters `Recovering` or `Degraded`.
    pub fn on_device_state_changed(&self, device_state: &VoiceDeviceState) {
        if !matches!(device_state, VoiceDeviceState::Healthy) {
            self.revoke();
        }
    }

    /// Clears active endpoint binding and forces echo suppression back on immediately.
    pub fn revoke(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.active_input_id = None;
        guard.active_output_id = None;
        self.isolated.store(false, Ordering::Release);
    }

    /// Lock-free check suitable for the live capture callback thread.
    #[must_use]
    pub fn is_verified_isolated(&self) -> bool {
        self.isolated.load(Ordering::Acquire)
    }
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::ready;

    #[test]
    fn hresult_classification_and_backoff_schedule_match_spec() {
        let policy = WasapiSupervisePolicy::default();
        assert_eq!(policy.backoff_ms, [100, 200, 400, 800, 1600]);
        assert_eq!(policy.packet_timeout, Duration::from_secs(2));
        assert_eq!(policy.total_backoff(), Duration::from_millis(3_100));

        assert_eq!(
            WasapiFailureKind::from_hresult(AUDCLNT_E_DEVICE_INVALIDATED),
            WasapiFailureKind::DeviceInvalidated
        );
        assert_eq!(
            WasapiFailureKind::from_hresult(AUDCLNT_E_ENDPOINT_CREATE_FAILED),
            WasapiFailureKind::EndpointCreateFailed
        );
        assert_eq!(
            WasapiFailureKind::from_hresult(AUDCLNT_E_DEVICE_IN_USE),
            WasapiFailureKind::DeviceInUse
        );
        assert_eq!(
            WasapiFailureKind::from_hresult(E_ACCESSDENIED),
            WasapiFailureKind::PermissionDenied
        );
        assert!(WasapiFailureKind::DeviceInvalidated.is_recoverable());
        assert!(WasapiFailureKind::EndpointCreateFailed.is_recoverable());
        assert!(WasapiFailureKind::DeviceInUse.is_recoverable());
        assert!(WasapiFailureKind::PacketTimeout.is_recoverable());
        assert!(!WasapiFailureKind::PermissionDenied.is_recoverable());
        assert!(!WasapiFailureKind::UnsupportedFormat.is_recoverable());
        assert!(
            policy
                .next_retry_delay(WasapiFailureKind::PermissionDenied, 0)
                .is_none()
        );
        assert_eq!(
            policy.next_retry_delay(WasapiFailureKind::DeviceInvalidated, 4),
            Some(Duration::from_millis(1_600))
        );
        assert_eq!(
            policy.next_retry_delay(WasapiFailureKind::DeviceInvalidated, 5),
            None
        );
    }

    #[tokio::test]
    async fn supervise_recovers_from_invalidated_endpoint_and_device_in_use() {
        let policy = WasapiSupervisePolicy {
            backoff_ms: vec![2, 4, 8, 16, 32],
            packet_timeout: Duration::from_millis(80),
        };
        let (tx, mut rx) = mpsc::channel::<Result<Vec<i16>, VoiceError>>(2);
        let mut states = Vec::new();
        let mut open_calls = 0usize;

        let supervisor = supervise_capture(
            &policy,
            &tx,
            |hb, _stalled| {
                open_calls += 1;
                match open_calls {
                    1 => {
                        hb.try_send(Err(WasapiStreamError::from_hresult(
                            AUDCLNT_E_DEVICE_INVALIDATED,
                            "USB headset unplugged",
                        )))
                        .unwrap();
                        ready(Ok(hb))
                    }
                    2 => ready(Err(WasapiStreamError::from_hresult(
                        AUDCLNT_E_ENDPOINT_CREATE_FAILED,
                        "endpoint creating",
                    ))),
                    3 => ready(Err(WasapiStreamError::from_hresult(
                        AUDCLNT_E_DEVICE_IN_USE,
                        "exclusive lock held",
                    ))),
                    _ => {
                        hb.try_send(Ok(())).unwrap();
                        tx.try_send(Ok(vec![123; CAPTURE_PACKET_SAMPLES])).unwrap();
                        ready(Ok(hb))
                    }
                }
            },
            |state| states.push(state),
        );

        let consumer = async {
            let pkt = rx.recv().await.unwrap().unwrap();
            assert_eq!(pkt.len(), CAPTURE_PACKET_SAMPLES);
            drop(rx);
        };

        tokio::join!(supervisor, consumer);
        assert_eq!(
            states,
            [
                VoiceDeviceState::Recovering { attempt: 1 },
                VoiceDeviceState::Recovering { attempt: 2 },
                VoiceDeviceState::Recovering { attempt: 3 },
                VoiceDeviceState::Healthy,
            ]
        );
    }

    #[tokio::test]
    async fn supervise_exhausts_retry_budget_and_enters_degraded() {
        let policy = WasapiSupervisePolicy {
            backoff_ms: vec![2, 4, 8, 16, 32],
            packet_timeout: Duration::from_millis(80),
        };
        let (tx, mut rx) = mpsc::channel::<Result<Vec<i16>, VoiceError>>(2);
        let started = Instant::now();
        let mut states = Vec::new();

        supervise_capture(
            &policy,
            &tx,
            |hb, _| {
                hb.try_send(Err(WasapiStreamError::from_hresult(
                    AUDCLNT_E_DEVICE_INVALIDATED,
                    "endpoint lost",
                )))
                .unwrap();
                ready(Ok(hb))
            },
            |state| states.push(state),
        )
        .await;

        assert!(started.elapsed() >= Duration::from_millis(55));
        assert_eq!(states.len(), 6);
        assert!(matches!(
            states.last(),
            Some(VoiceDeviceState::Degraded { reason }) if reason.contains("endpoint lost")
        ));
        let err = rx.try_recv().unwrap().unwrap_err();
        assert!(err.to_string().contains("endpoint lost"));
    }

    #[tokio::test]
    async fn stall_watchdog_resets_on_packets_and_sets_stalled_after_timeout() {
        let policy = WasapiSupervisePolicy {
            backoff_ms: vec![10, 20, 40, 80, 160],
            packet_timeout: Duration::from_millis(60),
        };
        let (tx, rx) = mpsc::channel::<Result<Vec<i16>, VoiceError>>(2);
        let (open_tx, mut open_rx) = mpsc::channel(2);
        let mut states = Vec::new();

        let supervisor = supervise_capture(
            &policy,
            &tx,
            |hb, stalled| {
                open_tx.try_send((hb.clone(), stalled)).unwrap();
                ready(Ok(hb))
            },
            |state| states.push(state),
        );

        let driver = async {
            let (hb1, stalled1) = open_rx.recv().await.unwrap();
            assert!(!stalled1);
            for _ in 0..3 {
                hb1.try_send(Ok(())).unwrap();
                tokio::time::sleep(Duration::from_millis(25)).await;
                assert!(open_rx.try_recv().is_err());
            }
            // Stop sending heartbeats so the 60 ms watchdog fires and reopens with stalled = true.
            let (_hb2, stalled2) = tokio::time::timeout(Duration::from_millis(400), open_rx.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(stalled2);
            drop(rx);
        };

        tokio::join!(supervisor, driver);
        assert_eq!(
            states,
            [
                VoiceDeviceState::Healthy,
                VoiceDeviceState::Recovering { attempt: 1 },
            ]
        );
    }

    #[test]
    fn multi_channel_format_negotiation_falls_back_on_stalled_array() {
        let native_4ch = CaptureFormatCandidate::new(48_000, 4, CaptureSampleFormat::F32);
        let alt_16k_mono = CaptureFormatCandidate::new(16_000, 1, CaptureSampleFormat::I16);
        let alt_48k_i16 = CaptureFormatCandidate::new(48_000, 4, CaptureSampleFormat::I16);

        let mut tried = Vec::new();
        let chosen = negotiate_capture_format(
            Ok(native_4ch),
            || Ok([alt_48k_i16, alt_16k_mono]),
            true,
            |cand| {
                tried.push(cand);
                Ok(cand)
            },
        )
        .unwrap();
        assert_eq!(chosen, alt_16k_mono);
        assert_eq!(tried, [alt_16k_mono]);

        // Permission errors propagate immediately without probing alternatives.
        let perm = WasapiStreamError::from_hresult(E_ACCESSDENIED, "mic denied");
        let res = negotiate_capture_format(
            Ok(native_4ch),
            || -> Result<[CaptureFormatCandidate; 0], _> {
                panic!("should not enumerate fallback formats on E_ACCESSDENIED")
            },
            false,
            |_| Err::<CaptureFormatCandidate, _>(perm.clone()),
        );
        assert_eq!(res, Err(perm));
    }

    #[tokio::test]
    async fn measure_microphone_reports_all_four_mic_health_states() {
        let stall_timeout = Duration::from_millis(40);

        // 1. NoPackets
        let (_tx1, mut rx1) = mpsc::channel(4);
        let r1 = measure_microphone_with_timeout(
            "m1",
            "Mic 1",
            Duration::from_millis(120),
            stall_timeout,
            &mut rx1,
        )
        .await
        .unwrap();
        assert_eq!(r1.status, MicHealth::NoPackets);
        assert_eq!(r1.packets, 0);

        // 2. Stalled (receives 1 packet then stalls > 40 ms within 160 ms window)
        let (tx2, mut rx2) = mpsc::channel(4);
        tx2.send(Ok(vec![500; CAPTURE_PACKET_SAMPLES]))
            .await
            .unwrap();
        let r2 = measure_microphone_with_timeout(
            "m2",
            "Mic 2",
            Duration::from_millis(160),
            stall_timeout,
            &mut rx2,
        )
        .await
        .unwrap();
        assert_eq!(r2.status, MicHealth::Stalled);
        assert_eq!(r2.packets, 1);
        assert_eq!(r2.peak, 500);

        // 3. Silent (continuous zero packets until duration ends)
        let (tx3, mut rx3) = mpsc::channel(4);
        let feed_silent = async move {
            for _ in 0..6 {
                if tx3.send(Ok(vec![0; CAPTURE_PACKET_SAMPLES])).await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        };
        let (r3, ()) = tokio::join!(
            measure_microphone_with_timeout(
                "m3",
                "Mic 3",
                Duration::from_millis(65),
                stall_timeout,
                &mut rx3,
            ),
            feed_silent
        );
        let r3 = r3.unwrap();
        assert_eq!(r3.status, MicHealth::Silent);
        assert!(r3.packets >= 2);
        assert_eq!(r3.peak, 0);

        // 4. Active (non-zero audio throughout window)
        let (tx4, mut rx4) = mpsc::channel(4);
        let feed_active = async move {
            for _ in 0..6 {
                if tx4
                    .send(Ok(vec![-8192; CAPTURE_PACKET_SAMPLES]))
                    .await
                    .is_err()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        };
        let (r4, ()) = tokio::join!(
            measure_microphone_with_timeout(
                "m4",
                "Mic 4",
                Duration::from_millis(65),
                stall_timeout,
                &mut rx4,
            ),
            feed_active
        );
        let r4 = r4.unwrap();
        assert_eq!(r4.status, MicHealth::Active);
        assert_eq!(r4.peak, 8192);
        assert!(r4.peak_rms_dbfs > -15.0);
    }

    #[test]
    fn audio_tap_raii_slot_enforces_backpressure_and_clone_does_not_pin_slot() {
        let tap = AudioTap::new();
        assert!(!tap.is_active());
        // Inactive fast-path does not count drops.
        tap.try_push_mic(0, &[1, 2, 3]);
        assert_eq!(tap.dropped_frames(), 0);

        let old_rx = tap.subscribe(1);
        assert!(tap.is_active());
        tap.try_push_mic(10, &[1]);

        // Re-subscribing isolates the new subscription's slot pool.
        let rx = tap.subscribe(1);
        tap.try_push_mic(20, &[2]);
        let frame = rx.try_recv().unwrap();
        assert!(frame.holds_slot());
        let cloned = frame.clone();
        assert!(!cloned.holds_slot());
        assert_eq!(cloned, frame);

        // Dropping old receiver frees old pool, NOT new pool.
        drop(old_rx);
        tap.try_push_playback(30, &[3]);
        assert_eq!(tap.dropped_frames(), 1);

        // Dropping original frame returns the slot even while clone is still alive.
        drop(frame);
        tap.try_push_playback(40, &[4]);
        let next = rx.try_recv().unwrap();
        assert_eq!(next.source, TapSource::Playback24k);
        assert_eq!(next.timestamp_ns, 40);
        assert_eq!(next.samples, [4]);
        assert_eq!(cloned.samples, [2]);

        tap.unsubscribe();
        assert!(!tap.is_active());
    }

    #[test]
    fn sample_cursor_preserves_exact_24khz_fractional_nanoseconds_with_zero_drift() {
        let mut cursor = PlaybackCursor::new();
        // 3 packets of 1 sample at 24 kHz = 3 / 24_000 s = 125_000 ns exact (41666 + 41667 + 41667).
        let a = cursor.stamp(0, 1);
        let b = cursor.stamp(0, 1); // jittered earlier start_ns clamped monotonically
        let c = cursor.stamp(0, 1);
        assert_eq!(a.duration_ns(), 41_666);
        assert_eq!(b.start_ns, a.end_ns);
        assert_eq!(b.duration_ns(), 41_667);
        assert_eq!(c.start_ns, b.end_ns);
        assert_eq!(c.duration_ns(), 41_667);
        assert_eq!(c.end_ns, 125_000);
        assert_eq!(cursor.remainder(), 0);

        // One full second in prime-sized bursts (17 samples) lands on 1_000_000_000 ns exact.
        let mut cursor = PlaybackCursor::new();
        let mut total = 0usize;
        while total + 17 <= 24_000 {
            let iv = cursor.stamp(0, 17);
            assert!(iv.end_ns > iv.start_ns);
            total += 17;
        }
        let iv = cursor.stamp(0, 24_000 - total);
        assert_eq!(iv.end_ns, 1_000_000_000);
        assert_eq!(cursor.remainder(), 0);
    }

    #[test]
    fn audio_drops_and_topology_isolation_guard_behave_strictly() {
        let drops = AudioDrops::new();
        drops.record(AudioDropStage::Capture);
        drops.record(AudioDropStage::Capture);
        drops.record(AudioDropStage::Forward);
        assert_eq!(
            drops.counters(),
            AudioDropCounters {
                capture: 2,
                forward: 1
            }
        );
        assert_eq!(drops.counters().total(), 3);
        drops.reset();
        assert_eq!(drops.counters(), AudioDropCounters::default());

        let iso = AudioTopologyConfig::isolated("usb-headset-mic", "usb-headset-spk");
        let guard = AudioTopologyGuard::new();
        assert!(guard.update(
            iso.clone(),
            Some("usb-headset-mic"),
            Some("usb-headset-spk")
        ));
        assert!(guard.is_verified_isolated());

        // Switching either endpoint immediately revokes isolation.
        assert!(!guard.update(iso.clone(), Some("usb-headset-mic"), Some("desk-speakers")));
        assert!(!guard.is_verified_isolated());

        // Re-establishing exact match restores isolation; non-Healthy supervision revokes it.
        assert!(guard.update(
            iso.clone(),
            Some("usb-headset-mic"),
            Some("usb-headset-spk")
        ));
        guard.on_device_state_changed(&VoiceDeviceState::Recovering { attempt: 1 });
        assert!(!guard.is_verified_isolated());

        // Unknown / SharedAcoustic never bypass echo suppression.
        assert!(!AudioTopologyConfig::Unknown.verified_isolation(Some("a"), Some("b")));
        assert!(!AudioTopologyConfig::SharedAcoustic.verified_isolation(Some("a"), Some("b")));
        assert!(!AudioTopologyConfig::isolated("", "b").verified_isolation(Some(""), Some("b")));
    }

    #[tokio::test]
    async fn dropping_receiver_cancels_supervision_mid_backoff_without_reopening() {
        let policy = WasapiSupervisePolicy {
            backoff_ms: vec![500, 1_000],
            packet_timeout: Duration::from_secs(2),
        };
        let (tx, rx) = mpsc::channel::<Result<Vec<i16>, VoiceError>>(1);
        let mut opens = 0usize;
        let mut states = Vec::new();
        let started = Instant::now();

        let supervisor = supervise_capture(
            &policy,
            &tx,
            |_, _| {
                opens += 1;
                ready(Err::<(), _>(WasapiStreamError::from_hresult(
                    AUDCLNT_E_DEVICE_INVALIDATED,
                    "unplugged",
                )))
            },
            |s| states.push(s),
        );

        let cancel = async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            drop(rx);
        };

        tokio::join!(supervisor, cancel);
        assert_eq!(opens, 1);
        assert_eq!(states, [VoiceDeviceState::Recovering { attempt: 1 }]);
        assert!(started.elapsed() < Duration::from_millis(250));
    }
}
