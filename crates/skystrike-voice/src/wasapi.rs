use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::VoiceError;
use crate::echo::PlaybackMatch;
#[cfg(windows)]
#[path = "render_reference.rs"]
mod render_reference;

#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
#[cfg(windows)]
use windows::Win32::{
    Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT},
    System::Threading::{CreateEventW, SetEvent, WaitForMultipleObjects, WaitForSingleObject},
};

/// One-shot cancellation shared with the session even before the endpoint opens.
pub struct AudioStop {
    stopped: AtomicBool,
    #[cfg(windows)]
    playback_reference: AtomicBool,
    #[cfg(windows)]
    wake: Result<OwnedHandle, VoiceError>,
    #[cfg(windows)]
    started: AtomicBool,
}

impl Default for AudioStop {
    fn default() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            #[cfg(windows)]
            playback_reference: AtomicBool::new(false),
            // Publish the manual-reset event with the token. A simultaneous
            // signal and startup can never both miss the cancellation.
            #[cfg(windows)]
            wake: audio_event(),
            #[cfg(windows)]
            started: AtomicBool::new(false),
        }
    }
}

impl AudioStop {
    pub fn signal(&self) {
        self.stopped.store(true, Ordering::Release);
        #[cfg(windows)]
        if let Ok(event) = &self.wake {
            let _ = unsafe { SetEvent(HANDLE(event.as_raw_handle())) };
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    #[cfg(windows)]
    fn wait(&self, millis: u32) -> bool {
        let event = self.wake.as_ref().expect("worker wake event");
        unsafe { WaitForSingleObject(HANDLE(event.as_raw_handle()), millis) != WAIT_TIMEOUT }
    }
}

#[cfg(windows)]
fn audio_event() -> Result<OwnedHandle, VoiceError> {
    // Manual reset keeps cancellation visible if it precedes a worker wait.
    let event = unsafe { CreateEventW(None, true, false, None) }
        .map_err(|e| VoiceError::AudioDevice(format!("Create audio event: {e}")))?;
    // SAFETY: CreateEventW transferred a unique, valid handle to us.
    Ok(unsafe { OwnedHandle::from_raw_handle(event.0) })
}

#[cfg(windows)]
fn start_audio_worker<T: Send + 'static>(
    name: &'static str,
    stop: &Arc<AudioStop>,
    run: impl FnOnce(Arc<AudioStop>, Box<dyn FnOnce(Result<T, VoiceError>) + Send>) + Send + 'static,
) -> Result<(std::thread::JoinHandle<()>, T), VoiceError> {
    let wake = stop
        .wake
        .as_ref()
        .map_err(|e| VoiceError::AudioDevice(e.to_string()))?;
    if stop.started.swap(true, Ordering::AcqRel) {
        return Err(VoiceError::AudioDevice(
            "Audio worker already started".into(),
        ));
    }
    if stop.is_stopped() {
        return Err(VoiceError::AudioDevice("Audio startup cancelled".into()));
    }
    let ready = Arc::new(audio_event()?);
    let notify = ready.clone();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let report = Box::new(move |result| {
        let _ = tx.send(result);
        let _ = unsafe { SetEvent(HANDLE(notify.as_raw_handle())) };
    });
    let worker_stop = stop.clone();
    let worker = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || run(worker_stop, report))
        .map_err(|e| VoiceError::AudioDevice(format!("Spawn {name}: {e}")))?;
    let handles = [
        HANDLE(wake.as_raw_handle()),
        HANDLE(ready.as_raw_handle()),
        HANDLE(worker.as_raw_handle()),
    ];
    let wait = unsafe { WaitForMultipleObjects(&handles, false, 10_000) };
    let result = if wait.0 == WAIT_OBJECT_0.0 + 1 {
        rx.try_recv()
            .unwrap_or_else(|_| Err(VoiceError::AudioDevice("Audio startup failed".into())))
    } else {
        Err(VoiceError::AudioDevice(format!(
            "{name} startup cancelled, failed or timed out"
        )))
    };
    match result {
        Ok(format) => Ok((worker, format)),
        Err(err) => {
            stop_audio_worker(
                stop,
                &mut Some(worker),
                Instant::now() + Duration::from_millis(90),
            );
            Err(err)
        }
    }
}

/// Balance every successful CoInitializeEx (including S_FALSE) on its
/// originating thread. An existing STA remains owned by the host.
///
/// Pins the process-wide MTA once via `CoIncrementMTAUsage` so `CoUninitialize`
/// on transient worker/test threads never drops the MTA refcount to 0 and
/// unloads WinRT DLLs out from under `windows-rs`'s static `FactoryCache`.
#[cfg(windows)]
pub(crate) fn audio_com_scope() -> impl Drop {
    use std::sync::OnceLock;
    use windows::Win32::System::Com::{
        COINIT_MULTITHREADED, CoIncrementMTAUsage, CoInitializeEx, CoUninitialize,
    };
    static MTA_PIN: OnceLock<usize> = OnceLock::new();
    let _ = MTA_PIN.get_or_init(|| {
        // SAFETY: Keeps the process-wide Multi-Threaded Apartment alive for the
        // process lifetime so cached WinRT activation factories stay valid across
        // short-lived threads calling CoInitializeEx/CoUninitialize.
        unsafe { CoIncrementMTAUsage() }
            .map(|cookie| cookie.0 as usize)
            .unwrap_or(0)
    });
    struct ComScope(bool, std::marker::PhantomData<*mut ()>);
    impl Drop for ComScope {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() }
            }
        }
    }
    let initialized = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
    ComScope(initialized, std::marker::PhantomData)
}

// The COM objects live entirely on their worker. A stuck device driver must
// not block HUD teardown. Both workers share the same absolute deadline.
fn stop_audio_worker(
    stop: &AudioStop,
    handle: &mut Option<std::thread::JoinHandle<()>>,
    deadline: Instant,
) {
    stop.signal();
    if let Some(worker) = handle.take() {
        #[cfg(windows)]
        {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(u128::from(u32::MAX - 1)) as u32;
            if unsafe { WaitForSingleObject(HANDLE(worker.as_raw_handle()), remaining) }
                != WAIT_OBJECT_0
            {
                tracing::warn!("Audio worker did not exit before the shutdown deadline");
                return;
            }
        }
        #[cfg(not(windows))]
        while !worker.is_finished() {
            if Instant::now() >= deadline {
                tracing::warn!("Audio worker did not exit before the shutdown deadline");
                return;
            }
            std::thread::sleep(
                Duration::from_millis(2).min(deadline.saturating_duration_since(Instant::now())),
            );
        }
        let _ = worker.join();
    }
}

/// Enumerated Windows audio endpoint metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioEndpointInfo {
    pub id: String,
    pub name: String,
    pub is_capture: bool,
    pub is_default: bool,
}

/// Maximum half-length of the anti-aliasing Hamming-windowed sinc FIR kernel (`2 * 24 + 1 = 49` taps).
const MAX_FIR_HALF_TAPS: usize = 24;

/// Number of quantized fractional phase intervals in the polyphase FIR LUT for non-integer
/// downsampling ratios (e.g. `44.1 kHz -> 16 kHz`). Storing `POLYPHASE_PHASES + 1` rows lets
/// `StreamingResampler::push` linearly interpolate between adjacent phases with sub-LSB accuracy
/// and zero `sin`/`cos` calls on the audio thread.
const POLYPHASE_PHASES: usize = 64;

/// Number of consumed prefix samples allowed to accumulate before compacting the resampler buffer.
const RESAMPLER_COMPACT_THRESHOLD: usize = 2048;

/// Computes normalized symmetric Hamming-windowed sinc FIR weights for an integer downsample ratio.
///
/// Returns `(center_weight, tail_weights)` where `tail_weights[k]` (`0 <= k < half_taps`) is the
/// normalized weight at sample distance `k + 1` on both sides of the center tap (`w[-d] == w[+d]`).
fn build_symmetric_fir_weights(ratio: f64, half_taps: usize) -> (f64, [f64; MAX_FIR_HALF_TAPS]) {
    let cutoff = 0.45 / ratio;
    let pi = std::f64::consts::PI;
    let ht_f = half_taps as f64;
    let mut tail = [0.0_f64; MAX_FIR_HALF_TAPS];
    // At dist = 0, sinc(0) = 1.0 and Hamming(0) = 0.54 + 0.46 * cos(0) = 1.0.
    let w0 = 1.0_f64;
    let mut w_sum = w0;
    for (idx, slot) in tail.iter_mut().take(half_taps).enumerate() {
        let dist = (idx + 1) as f64;
        let x = dist * 2.0 * cutoff;
        let sinc = if x.abs() < 1e-9 {
            1.0
        } else {
            (pi * x).sin() / (pi * x)
        };
        let u = (dist / ht_f).clamp(-1.0, 1.0);
        let win = 0.54 + 0.46 * (pi * u).cos();
        let w = sinc * win;
        *slot = w;
        w_sum += 2.0 * w;
    }
    if w_sum.abs() > 1e-9 {
        let inv_sum = 1.0 / w_sum;
        for slot in tail.iter_mut().take(half_taps) {
            *slot *= inv_sum;
        }
        (w0 * inv_sum, tail)
    } else {
        (1.0, [0.0; MAX_FIR_HALF_TAPS])
    }
}

/// Precomputes a flat `(POLYPHASE_PHASES + 1) x (2 * half_taps + 1)` normalized polyphase FIR LUT
/// for non-integer downsampling ratios (`frac = phase / POLYPHASE_PHASES`, `phase in 0..=64`).
fn build_polyphase_fir_lut(ratio: f64, half_taps: usize) -> Vec<f64> {
    let taps = 2 * half_taps + 1;
    let cutoff = 0.45 / ratio;
    let pi = std::f64::consts::PI;
    let ht_i = half_taps as isize;
    let ht_f = half_taps as f64;
    let mut lut = vec![0.0_f64; (POLYPHASE_PHASES + 1) * taps];

    for phase in 0..=POLYPHASE_PHASES {
        let frac = (phase as f64) / (POLYPHASE_PHASES as f64);
        let row = &mut lut[phase * taps..(phase + 1) * taps];
        let mut w_sum = 0.0_f64;
        for (slot, k) in row.iter_mut().zip(-ht_i..=ht_i) {
            let dist = (k as f64) - frac;
            let x = dist * 2.0 * cutoff;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (pi * x).sin() / (pi * x)
            };
            let u = (dist / ht_f).clamp(-1.0, 1.0);
            let win = 0.54 + 0.46 * (pi * u).cos();
            let w = sinc * win;
            *slot = w;
            w_sum += w;
        }
        if w_sum.abs() > 1e-9 {
            let inv_sum = 1.0 / w_sum;
            for slot in row.iter_mut() {
                *slot *= inv_sum;
            }
        } else {
            row.fill(0.0);
            row[half_taps] = 1.0;
        }
    }
    lut
}

#[inline(always)]
fn convolve_symmetric_const<const HALF_TAPS: usize>(
    buf: &[i16],
    center: usize,
    w0: f64,
    tail: &[f64; MAX_FIR_HALF_TAPS],
) -> i16 {
    let win = &buf[center - HALF_TAPS..=center + HALF_TAPS];
    let mut acc = f64::from(win[HALF_TAPS]) * w0;
    let mut k = 0;
    while k < HALF_TAPS {
        let d = k + 1;
        let pair = i32::from(win[HALF_TAPS - d]) + i32::from(win[HALF_TAPS + d]);
        acc += f64::from(pair) * tail[k];
        k += 1;
    }
    acc.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

#[inline(always)]
fn convolve_symmetric_interior(
    buf: &[i16],
    center: usize,
    half_taps: usize,
    w0: f64,
    tail: &[f64; MAX_FIR_HALF_TAPS],
) -> i16 {
    let win = &buf[center - half_taps..=center + half_taps];
    let mut acc = f64::from(win[half_taps]) * w0;
    let mut k = 0;
    while k < half_taps {
        let d = k + 1;
        let pair = i32::from(win[half_taps - d]) + i32::from(win[half_taps + d]);
        acc += f64::from(pair) * tail[k];
        k += 1;
    }
    acc.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

#[inline(always)]
fn convolve_symmetric_clamped(
    samples: &[i16],
    center: usize,
    half_taps: usize,
    w0: f64,
    tail: &[f64; MAX_FIR_HALF_TAPS],
) -> i16 {
    let last = (samples.len() - 1) as isize;
    let c_idx = center as isize;
    let mut acc = f64::from(samples[center]) * w0;
    let mut k = 0;
    while k < half_taps {
        let d = (k + 1) as isize;
        let left = samples[(c_idx - d).clamp(0, last) as usize];
        let right = samples[(c_idx + d).clamp(0, last) as usize];
        acc += f64::from(i32::from(left) + i32::from(right)) * tail[k];
        k += 1;
    }
    acc.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

/// Resamples mono PCM16 audio from `src_rate` to `dst_rate` (`16_000` / `24_000` / `48_000`).
///
/// Uses a Hamming-windowed sinc anti-aliasing FIR low-pass filter when downsampling
/// (e.g. `48 kHz -> 16 kHz`) so high-frequency consonants (`> 7.2 kHz`) never alias into speech
/// formants, and linear interpolation when upsampling.
pub fn resample_mono_i16(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len =
        (((samples.len() as u64) * (dst_rate as u64)) / (src_rate as u64)).max(1) as usize;
    let mut out = Vec::with_capacity(out_len);
    let ratio = (src_rate as f64) / (dst_rate as f64);

    if src_rate > dst_rate {
        let half_taps = ((ratio * 4.0).ceil() as usize).clamp(8, MAX_FIR_HALF_TAPS);

        // Fast path for exact integer downsample ratios (e.g. 48 kHz -> 16 kHz, 32 kHz -> 16 kHz,
        // 96 kHz -> 16 kHz): precompute the symmetric normalized FIR weights ONCE per call.
        if src_rate.is_multiple_of(dst_rate) {
            let step = (src_rate / dst_rate) as usize;
            let (w0, tail) = build_symmetric_fir_weights(ratio, half_taps);
            let len = samples.len();
            let mut center = 0usize;
            for _ in 0..out_len {
                let val = if center >= half_taps && center + half_taps < len {
                    match half_taps {
                        8 => convolve_symmetric_const::<8>(samples, center, w0, &tail),
                        12 => convolve_symmetric_const::<12>(samples, center, w0, &tail),
                        24 => convolve_symmetric_const::<24>(samples, center, w0, &tail),
                        _ => convolve_symmetric_interior(samples, center, half_taps, w0, &tail),
                    }
                } else {
                    convolve_symmetric_clamped(samples, center, half_taps, w0, &tail)
                };
                out.push(val);
                center += step;
            }
            return out;
        }

        // Anti-aliasing low-pass cutoff at 0.45 * dst_rate in source-sample units.
        let cutoff = 0.45 / ratio;
        let half_taps_i = half_taps as isize;
        let len_i = samples.len() as isize;
        let pi = std::f64::consts::PI;

        for i in 0..out_len {
            let center = (i as f64) * ratio;
            let c_idx = center.floor() as isize;
            let mut acc = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for k in -half_taps_i..=half_taps_i {
                let s_idx = (c_idx + k).clamp(0, len_i - 1) as usize;
                let dist = (c_idx + k) as f64 - center;
                let x = dist * 2.0 * cutoff;
                let sinc = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (pi * x).sin() / (pi * x)
                };
                // Hamming window over [-half_taps, half_taps].
                let u = (dist / (half_taps as f64)).clamp(-1.0, 1.0);
                let win = 0.54 + 0.46 * (pi * u).cos();
                let w = sinc * win;
                acc += f64::from(samples[s_idx]) * w;
                w_sum += w;
            }
            let val = if w_sum.abs() > 1e-9 {
                acc / w_sum
            } else {
                f64::from(samples[(c_idx.clamp(0, len_i - 1)) as usize])
            };
            out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
        }
        return out;
    }

    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = (src_pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = src_pos - (idx as f64);
        let val = f64::from(samples[idx]) * (1.0 - frac) + f64::from(samples[next]) * frac;
        out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    }
    out
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

enum ResamplerKernel {
    Identity,
    IntegerDownsample {
        step: usize,
        w0: f64,
        tail: [f64; MAX_FIR_HALF_TAPS],
        center: usize,
    },
    PolyphaseDownsample {
        step_int: usize,
        step_rem: u64,
        den: u64,
        inv_den: f64,
        lut: Vec<f64>,
        center: usize,
        rem: u64,
    },
    LinearUpsample {
        step_int: usize,
        step_rem: u64,
        den: u64,
        inv_den: f64,
        center: usize,
        rem: u64,
    },
}

/// Phase-continuous anti-aliased streaming resampler for live WASAPI capture packets.
///
/// Preserves exact rational sample position and FIR filter history across packet boundaries so
/// `48 kHz -> 16 kHz` (or `44.1 kHz -> 16 kHz`) microphone capture has zero clicks, zero drift,
/// and zero `sin`/`cos` calls on the live audio thread.
pub struct StreamingResampler {
    half_taps: usize,
    buf: Vec<i16>,
    head: usize,
    kernel: ResamplerKernel,
}

impl StreamingResampler {
    pub fn new(src_rate: u32, dst_rate: u32) -> Self {
        let src = src_rate.max(1);
        let dst = dst_rate.max(1);
        if src == dst {
            return Self {
                half_taps: 0,
                buf: Vec::new(),
                head: 0,
                kernel: ResamplerKernel::Identity,
            };
        }
        let ratio = (src as f64) / (dst as f64);
        let (half_taps, kernel) = if src > dst {
            let half_taps = ((ratio * 4.0).ceil() as usize).clamp(8, MAX_FIR_HALF_TAPS);
            if src.is_multiple_of(dst) {
                let step = (src / dst) as usize;
                let (w0, tail) = build_symmetric_fir_weights(ratio, half_taps);
                (
                    half_taps,
                    ResamplerKernel::IntegerDownsample {
                        step,
                        w0,
                        tail,
                        center: half_taps,
                    },
                )
            } else {
                let g = gcd_u32(src, dst);
                let num = u64::from(src / g);
                let den = u64::from(dst / g);
                let lut = build_polyphase_fir_lut(ratio, half_taps);
                (
                    half_taps,
                    ResamplerKernel::PolyphaseDownsample {
                        step_int: (num / den) as usize,
                        step_rem: num % den,
                        den,
                        inv_den: 1.0 / (den as f64),
                        lut,
                        center: half_taps,
                        rem: 0,
                    },
                )
            }
        } else {
            let g = gcd_u32(src, dst);
            let num = u64::from(src / g);
            let den = u64::from(dst / g);
            (
                1,
                ResamplerKernel::LinearUpsample {
                    step_int: (num / den) as usize,
                    step_rem: num % den,
                    den,
                    inv_den: 1.0 / (den as f64),
                    center: 1,
                    rem: 0,
                },
            )
        };
        let mut buf = Vec::with_capacity(RESAMPLER_COMPACT_THRESHOLD * 2);
        buf.resize(half_taps, 0);
        Self {
            half_taps,
            buf,
            head: 0,
            kernel,
        }
    }

    pub fn push(&mut self, samples: &[i16]) -> Vec<i16> {
        if samples.is_empty() {
            return Vec::new();
        }
        if matches!(self.kernel, ResamplerKernel::Identity) {
            return samples.to_vec();
        }
        self.buf.extend_from_slice(samples);
        let limit_usize = self.buf.len().saturating_sub(self.half_taps + 1);

        match &mut self.kernel {
            ResamplerKernel::Identity => unreachable!(),
            ResamplerKernel::IntegerDownsample {
                step,
                w0,
                tail,
                center,
            } => {
                if *center >= limit_usize {
                    return Vec::new();
                }
                let step_val = *step;
                let w0_val = *w0;
                let out_len = (limit_usize - *center).div_ceil(step_val);
                let mut out = Vec::with_capacity(out_len);
                let mut c = *center;
                match self.half_taps {
                    8 => {
                        while c < limit_usize {
                            out.push(convolve_symmetric_const::<8>(&self.buf, c, w0_val, tail));
                            c += step_val;
                        }
                    }
                    12 => {
                        while c < limit_usize {
                            out.push(convolve_symmetric_const::<12>(&self.buf, c, w0_val, tail));
                            c += step_val;
                        }
                    }
                    24 => {
                        while c < limit_usize {
                            out.push(convolve_symmetric_const::<24>(&self.buf, c, w0_val, tail));
                            c += step_val;
                        }
                    }
                    ht => {
                        while c < limit_usize {
                            out.push(convolve_symmetric_interior(&self.buf, c, ht, w0_val, tail));
                            c += step_val;
                        }
                    }
                }
                *center = c;
                self.head = c.saturating_sub(self.half_taps).min(self.buf.len());
                if self.head >= RESAMPLER_COMPACT_THRESHOLD {
                    let drop_count = self.head;
                    self.buf.drain(..drop_count);
                    *center -= drop_count;
                    self.head = 0;
                }
                out
            }
            ResamplerKernel::PolyphaseDownsample {
                step_int,
                step_rem,
                den,
                inv_den,
                lut,
                center,
                rem,
            } => {
                if *center >= limit_usize {
                    return Vec::new();
                }
                let s_int = *step_int;
                let s_rem = *step_rem;
                let den_val = *den;
                let inv_den_val = *inv_den;
                let num_step = (s_int as u64) * den_val + s_rem;
                let remaining_num = ((limit_usize - *center) as u64) * den_val - *rem;
                let out_len = remaining_num.div_ceil(num_step) as usize;
                let mut out = Vec::with_capacity(out_len);
                let half_taps = self.half_taps;
                let taps = 2 * half_taps + 1;
                let phases_f = POLYPHASE_PHASES as f64;
                let mut c = *center;
                let mut r = *rem;

                while c < limit_usize {
                    let frac = (r as f64) * inv_den_val;
                    let scaled = frac * phases_f;
                    let phase = (scaled.floor() as usize).min(POLYPHASE_PHASES - 1);
                    let alpha = scaled - (phase as f64);
                    let base = phase * taps;
                    let w0 = &lut[base..base + taps];
                    let w1 = &lut[base + taps..base + 2 * taps];
                    let win = &self.buf[c - half_taps..c - half_taps + taps];
                    let mut acc0 = 0.0_f64;
                    let mut acc1 = 0.0_f64;
                    let mut i = 0;
                    while i < taps {
                        let s = f64::from(win[i]);
                        acc0 += s * w0[i];
                        acc1 += s * w1[i];
                        i += 1;
                    }
                    let val = acc0 + alpha * (acc1 - acc0);
                    out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
                    let next_r = r + s_rem;
                    if next_r >= den_val {
                        c += s_int + 1;
                        r = next_r - den_val;
                    } else {
                        c += s_int;
                        r = next_r;
                    }
                }
                *center = c;
                *rem = r;
                self.head = c.saturating_sub(self.half_taps).min(self.buf.len());
                if self.head >= RESAMPLER_COMPACT_THRESHOLD {
                    let drop_count = self.head;
                    self.buf.drain(..drop_count);
                    *center -= drop_count;
                    self.head = 0;
                }
                out
            }
            ResamplerKernel::LinearUpsample {
                step_int,
                step_rem,
                den,
                inv_den,
                center,
                rem,
            } => {
                if *center >= limit_usize {
                    return Vec::new();
                }
                let s_int = *step_int;
                let s_rem = *step_rem;
                let den_val = *den;
                let inv_den_val = *inv_den;
                let num_step = (s_int as u64) * den_val + s_rem;
                let remaining_num = ((limit_usize - *center) as u64) * den_val - *rem;
                let out_len = remaining_num.div_ceil(num_step) as usize;
                let mut out = Vec::with_capacity(out_len);
                let mut c = *center;
                let mut r = *rem;

                while c < limit_usize {
                    let frac = (r as f64) * inv_den_val;
                    let val =
                        f64::from(self.buf[c]) * (1.0 - frac) + f64::from(self.buf[c + 1]) * frac;
                    out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
                    let next_r = r + s_rem;
                    if next_r >= den_val {
                        c += s_int + 1;
                        r = next_r - den_val;
                    } else {
                        c += s_int;
                        r = next_r;
                    }
                }
                *center = c;
                *rem = r;
                self.head = c.saturating_sub(self.half_taps).min(self.buf.len());
                if self.head >= RESAMPLER_COMPACT_THRESHOLD {
                    let drop_count = self.head;
                    self.buf.drain(..drop_count);
                    *center -= drop_count;
                    self.head = 0;
                }
                out
            }
        }
    }
}

// Some USB interfaces expose the two polarities of one balanced microphone.
// Averaging those channels destroys speech. Select the same (left) polarity
// across packets only when the summed signal nearly cancels for a full block.
fn stereo_source(frames: impl Iterator<Item = (f64, f64)>) -> Option<usize> {
    let (mut left, mut right, mut sum) = (0., 0., 0.);
    let mut n = 0;
    for (l, r) in frames {
        left += l * l;
        right += r * r;
        sum += (l + r) * (l + r);
        n += 1;
    }
    if left > 1e-10 && right < left * 0.01 {
        Some(0)
    } else if right > 1e-10 && left < right * 0.01 {
        Some(1)
    } else if n >= 32 && sum < (left + right) * 0.005 {
        Some(0)
    } else {
        None
    }
}

fn downmix_f32_to_mono_i16_into(interleaved: &[f32], channels: u16, out: &mut Vec<i16>) {
    out.clear();
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return;
    }
    let frames = interleaved.len() / ch;
    out.reserve(frames);
    if ch == 1 {
        for &sample in interleaved {
            out.push((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
        return;
    }
    if ch == 2
        && let Some(k) = stereo_source(
            interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f64::from(f[0]), f64::from(f[1]))),
        )
    {
        out.extend(
            interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f[k].clamp(-1., 1.) * 32767.).round() as i16),
        );
        return;
    }
    let inv = 1.0 / (ch as f32);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        let mono = (sum * inv).clamp(-1.0, 1.0);
        out.push((mono * 32767.0).round() as i16);
    }
}

/// Converts interleaved multi-channel IEEE-float32 samples down to mono PCM16.
///
/// For 2-channel headset/USB microphones where only one channel carries speech and the other
/// is silent (`< 1%` energy), preserves the active channel at full gain instead of attenuating
/// by `-6 dB`.
pub fn downmix_f32_to_mono_i16(interleaved: &[f32], channels: u16) -> Vec<i16> {
    let mut out = Vec::new();
    downmix_f32_to_mono_i16_into(interleaved, channels, &mut out);
    out
}

fn downmix_i16_to_mono_i16_into(interleaved: &[i16], channels: u16, out: &mut Vec<i16>) {
    out.clear();
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return;
    }
    if ch == 1 {
        out.extend_from_slice(interleaved);
        return;
    }
    let frames = interleaved.len() / ch;
    out.reserve(frames);
    if ch == 2
        && let Some(k) = stereo_source(
            interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f64::from(f[0]), f64::from(f[1]))),
        )
    {
        out.extend(interleaved.as_chunks::<2>().0.iter().map(|f| f[k]));
        return;
    }
    for frame in interleaved.chunks_exact(ch) {
        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
        out.push((sum / (ch as i32)).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
}

/// Converts interleaved multi-channel PCM16 samples down to mono PCM16.
pub fn downmix_i16_to_mono_i16(interleaved: &[i16], channels: u16) -> Vec<i16> {
    let mut out = Vec::new();
    downmix_i16_to_mono_i16_into(interleaved, channels, &mut out);
    out
}

/// Converts interleaved multi-channel signed 32-bit integer PCM samples down to mono PCM16 into `out`.
#[cfg(any(windows, test))]
fn downmix_i32_to_mono_i16_into(interleaved: &[i32], channels: u16, out: &mut Vec<i16>) {
    out.clear();
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return;
    }
    let frames = interleaved.len() / ch;
    out.reserve(frames);
    if ch == 2
        && let Some(k) = stereo_source(
            interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f64::from(f[0]), f64::from(f[1]))),
        )
    {
        out.extend(
            interleaved
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f[k] >> 16) as i16),
        );
        return;
    }
    for frame in interleaved.chunks_exact(ch) {
        let sum: i64 = frame.iter().map(|&s| i64::from(s)).sum();
        let avg = sum / (ch as i64);
        out.push((avg >> 16).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16);
    }
}

/// Converts interleaved multi-channel packed 24-bit signed little-endian PCM bytes to mono PCM16 into `out`.
#[cfg(any(windows, test))]
fn downmix_i24_to_mono_i16_into(bytes: &[u8], channels: u16, out: &mut Vec<i16>) {
    out.clear();
    let ch = (channels as usize).max(1);
    let stride = ch * 3;
    if bytes.len() < stride {
        return;
    }
    let frames = bytes.len() / stride;
    out.reserve(frames);
    let unpack = |s: &[u8]| i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8;
    if ch == 2
        && let Some(k) = stereo_source(
            bytes
                .as_chunks::<6>()
                .0
                .iter()
                .map(|f| (f64::from(unpack(f)), f64::from(unpack(&f[3..])))),
        )
    {
        out.extend(
            bytes
                .as_chunks::<6>()
                .0
                .iter()
                .map(|f| (unpack(&f[3 * k..]) >> 8) as i16),
        );
        return;
    }
    for frame in bytes.chunks_exact(stride) {
        let mut sum: i64 = 0;
        for sample in frame.as_chunks::<3>().0 {
            let v = unpack(sample);
            sum += i64::from(v);
        }
        let avg = sum / (ch as i64);
        out.push((avg >> 8).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16);
    }
}

/// Read PKEY_Device_FriendlyName from IMMDevice::OpenPropertyStore(STGM_READ).
/// The voice crate enables StructuredStorage but not the Shell PropertiesSystem
/// feature. These two COM vtable prefixes are the corresponding Windows ABI.
#[cfg(windows)]
fn endpoint_friendly_name(device: &windows::Win32::Media::Audio::IMMDevice) -> Option<String> {
    use std::ffi::c_void;
    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::System::Com::{
        CoTaskMemFree, STGM, STGM_READ,
        StructuredStorage::{PROPVARIANT, PropVariantClear, PropVariantToStringAlloc},
    };
    use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface};

    const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };
    #[repr(C)]
    struct DeviceVtbl {
        base: IUnknown_Vtbl,
        activate: usize,
        open_property_store:
            unsafe extern "system" fn(*mut c_void, STGM, *mut *mut c_void) -> HRESULT,
    }
    #[repr(C)]
    struct PropertyStoreVtbl {
        base: IUnknown_Vtbl,
        get_count: usize,
        get_at: usize,
        get_value:
            unsafe extern "system" fn(*mut c_void, *const PROPERTYKEY, *mut PROPVARIANT) -> HRESULT,
    }

    // SAFETY: both vtables start with IUnknown. The device owns the first,
    // and the returned IPropertyStore reference keeps the second alive.
    unsafe {
        let vt = &**device.as_raw().cast::<*const DeviceVtbl>();
        let mut raw = std::ptr::null_mut();
        (vt.open_property_store)(device.as_raw(), STGM_READ, &mut raw)
            .ok()
            .ok()?;
        if raw.is_null() {
            return None;
        }
        let store = IUnknown::from_raw(raw);
        let vt = &**store.as_raw().cast::<*const PropertyStoreVtbl>();
        let mut value = PROPVARIANT::default();
        let result = (vt.get_value)(store.as_raw(), &PKEY_DEVICE_FRIENDLY_NAME, &mut value);
        let text = result.ok().and_then(|_| PropVariantToStringAlloc(&value));
        let _ = PropVariantClear(&mut value);
        let text = text.ok()?;
        if text.is_null() {
            return None;
        }
        let name = text.to_string().ok();
        CoTaskMemFree(Some(text.0.cast()));
        name.filter(|s| !s.trim().is_empty())
    }
}

/// Lists active Windows WASAPI capture & render endpoints.
pub fn enumerate_wasapi_endpoints() -> Result<Vec<AudioEndpointInfo>, VoiceError> {
    #[cfg(windows)]
    {
        use windows::Win32::Media::Audio::{
            DEVICE_STATE_ACTIVE, IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eConsole,
            eRender,
        };
        use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};
        let device_id = |dev: &windows::Win32::Media::Audio::IMMDevice| unsafe {
            let pw = dev.GetId().ok()?;
            if pw.is_null() {
                return None;
            }
            let id = pw.to_string().ok();
            CoTaskMemFree(Some(pw.0.cast()));
            id.filter(|s| !s.is_empty())
        };
        unsafe {
            let _com = audio_com_scope();
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| VoiceError::AudioDevice(format!("MMDeviceEnumerator: {e}")))?;

            let mut out = Vec::new();
            for (flow, is_capture) in [(eCapture, true), (eRender, false)] {
                let default_id = enumerator
                    .GetDefaultAudioEndpoint(flow, eConsole)
                    .ok()
                    .and_then(|dev| device_id(&dev));

                let coll = enumerator
                    .EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)
                    .map_err(|e| VoiceError::AudioDevice(format!("EnumAudioEndpoints: {e}")))?;
                let count = coll
                    .GetCount()
                    .map_err(|e| VoiceError::AudioDevice(format!("Endpoint count: {e}")))?;
                for i in 0..count {
                    if let Ok(dev) = coll.Item(i)
                        && let Some(id) = device_id(&dev)
                    {
                        let is_default = default_id.as_deref() == Some(id.as_str());
                        let label = endpoint_friendly_name(&dev).unwrap_or_else(|| {
                            let kind = if is_capture { "Microphone" } else { "Speaker" };
                            format!("{kind} ({id})")
                        });
                        out.push(AudioEndpointInfo {
                            id,
                            name: label,
                            is_capture,
                            is_default,
                        });
                    }
                }
            }
            Ok(out)
        }
    }
    #[cfg(not(windows))]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let mut out = Vec::new();

        let default_in_name = host.default_input_device().and_then(|d| d.name().ok());
        if let Ok(inputs) = host.input_devices() {
            for (idx, dev) in inputs.enumerate() {
                let name = dev
                    .name()
                    .unwrap_or_else(|_| format!("Input Device {}", idx + 1));
                let is_default = default_in_name.as_deref() == Some(name.as_str());
                out.push(AudioEndpointInfo {
                    id: format!("cpal-in:{name}"),
                    name,
                    is_capture: true,
                    is_default,
                });
            }
        }

        let default_out_name = host.default_output_device().and_then(|d| d.name().ok());
        if let Ok(outputs) = host.output_devices() {
            for (idx, dev) in outputs.enumerate() {
                let name = dev
                    .name()
                    .unwrap_or_else(|_| format!("Output Device {}", idx + 1));
                let is_default = default_out_name.as_deref() == Some(name.as_str());
                out.push(AudioEndpointInfo {
                    id: format!("cpal-out:{name}"),
                    name,
                    is_capture: false,
                    is_default,
                });
            }
        }

        if out.is_empty() {
            out.push(AudioEndpointInfo {
                id: "cpal-in:default".into(),
                name: "Default Microphone".into(),
                is_capture: true,
                is_default: true,
            });
            out.push(AudioEndpointInfo {
                id: "cpal-out:default".into(),
                name: "Default Playback".into(),
                is_capture: false,
                is_default: true,
            });
        }
        Ok(out)
    }
}

/// Change the default render endpoint without sending keys to a foreground app.
pub fn set_output_volume(percent: u8, cancelled: impl Fn() -> bool) -> Result<(), String> {
    if percent > 100 {
        return Err("Volume must be between 0 and 100".into());
    }
    change_output(Some(percent), false, cancelled)
}

pub fn set_output_mute(muted: bool, cancelled: impl Fn() -> bool) -> Result<(), String> {
    change_output(None, muted, cancelled)
}

fn change_output(
    percent: Option<u8>,
    muted: bool,
    cancelled: impl Fn() -> bool,
) -> Result<(), String> {
    if cancelled() {
        return Err("Volume change cancelled".into());
    }
    #[cfg(windows)]
    {
        use windows::Win32::{
            Media::Audio::{
                Endpoints::IAudioEndpointVolume, IMMDeviceEnumerator, MMDeviceEnumerator, eConsole,
                eRender,
            },
            System::Com::{CLSCTX_ALL, CoCreateInstance},
        };
        let _scope = audio_com_scope();
        unsafe {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| e.to_string())?;
            let device = enumerator
                .GetDefaultAudioEndpoint(eRender, eConsole)
                .map_err(|e| e.to_string())?;
            let volume: IAudioEndpointVolume = device
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| e.to_string())?;
            if cancelled() {
                return Err("Volume change cancelled".into());
            }
            match percent {
                Some(value) => {
                    volume.SetMasterVolumeLevelScalar(f32::from(value) / 100., std::ptr::null())
                }
                None => volume.SetMute(muted, std::ptr::null()),
            }
            .map_err(|e| e.to_string())
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (percent, muted);
        Err("Volume control requires Windows".into())
    }
}

/// Validates and opens a WASAPI capture client configuration for the default microphone.
pub fn probe_default_wasapi_mix_format() -> Result<(u32, u16), VoiceError> {
    #[cfg(windows)]
    {
        use windows::Win32::Media::Audio::{
            IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eConsole,
        };
        use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};
        unsafe {
            let _com = audio_com_scope();
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| VoiceError::AudioDevice(format!("MMDeviceEnumerator: {e}")))?;
            let dev = enumerator
                .GetDefaultAudioEndpoint(eCapture, eConsole)
                .map_err(|e| VoiceError::AudioDevice(format!("GetDefaultAudioEndpoint: {e}")))?;
            let client: windows::Win32::Media::Audio::IAudioClient = dev
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| VoiceError::AudioDevice(format!("IAudioClient::Activate: {e}")))?;
            let fmt_ptr = client
                .GetMixFormat()
                .map_err(|e| VoiceError::AudioDevice(format!("GetMixFormat: {e}")))?;
            let fmt = std::ptr::read_unaligned(fmt_ptr);
            let rate = fmt.nSamplesPerSec;
            let channels = fmt.nChannels;
            CoTaskMemFree(Some(fmt_ptr.cast()));
            Ok((rate, channels))
        }
    }
    #[cfg(not(windows))]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        if let Some(dev) = host.default_input_device()
            && let Ok(cfg) = dev.default_input_config()
        {
            return Ok((cfg.sample_rate().0, cfg.channels()));
        }
        Ok((48_000, 1))
    }
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy)]
enum WasapiSampleFormat {
    Float32,
    Pcm16,
    Pcm24,
    Pcm32,
}

#[cfg(windows)]
unsafe fn inspect_mix_format(
    fmt_ptr: *const windows::Win32::Media::Audio::WAVEFORMATEX,
) -> Result<(u32, u16, WasapiSampleFormat), VoiceError> {
    use windows::Win32::Media::Audio::WAVEFORMATEXTENSIBLE;
    use windows::core::GUID;

    // `KSDATAFORMAT_SUBTYPE_PCM`: {00000001-0000-0010-8000-00AA00389B71}
    const KSDATAFORMAT_SUBTYPE_PCM: GUID = GUID::from_u128(0x00000001_0000_0010_8000_00AA00389B71);
    // `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`: {00000003-0000-0010-8000-00AA00389B71}
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: GUID =
        GUID::from_u128(0x00000003_0000_0010_8000_00AA00389B71);
    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

    let fmt = unsafe { std::ptr::read_unaligned(fmt_ptr) };
    let rate = fmt.nSamplesPerSec.max(8_000);
    let channels = fmt.nChannels.max(1);
    let bits = fmt.wBitsPerSample;

    let sample_fmt = match (fmt.wFormatTag, bits) {
        (WAVE_FORMAT_IEEE_FLOAT, 32) => WasapiSampleFormat::Float32,
        (WAVE_FORMAT_PCM, 16) => WasapiSampleFormat::Pcm16,
        (WAVE_FORMAT_PCM, 24) => WasapiSampleFormat::Pcm24,
        (WAVE_FORMAT_PCM, 32) => WasapiSampleFormat::Pcm32,
        (WAVE_FORMAT_EXTENSIBLE, _) if fmt.cbSize >= 22 => {
            let ext = unsafe { std::ptr::read_unaligned(fmt_ptr as *const WAVEFORMATEXTENSIBLE) };
            let subformat = ext.SubFormat;
            if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                WasapiSampleFormat::Float32
            } else if subformat == KSDATAFORMAT_SUBTYPE_PCM && bits == 32 {
                WasapiSampleFormat::Pcm32
            } else if subformat == KSDATAFORMAT_SUBTYPE_PCM && bits == 24 {
                WasapiSampleFormat::Pcm24
            } else if bits == 16 {
                WasapiSampleFormat::Pcm16
            } else {
                WasapiSampleFormat::Float32
            }
        }
        (_, 32) => WasapiSampleFormat::Float32,
        (_, 24) => WasapiSampleFormat::Pcm24,
        (_, 16) => WasapiSampleFormat::Pcm16,
        (tag, b) => {
            return Err(VoiceError::AudioDevice(format!(
                "Unsupported WASAPI mix format tag=0x{tag:04X} bits={b}"
            )));
        }
    };
    Ok((rate, channels, sample_fmt))
}

/// Live Windows WASAPI shared-mode microphone capture handle streaming `16 kHz` mono PCM16 chunks.
pub struct WasapiCaptureStream {
    stop: Arc<AudioStop>,
    handle: Option<std::thread::JoinHandle<()>>,
    pub mix_sample_rate: u32,
    pub mix_channels: u16,
}

impl WasapiCaptureStream {
    pub fn playback_reference_active(&self) -> bool {
        #[cfg(windows)]
        {
            self.stop.playback_reference.load(Ordering::Acquire)
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
    /// Starts capturing the default microphone into an unbounded channel of `16 kHz` mono PCM16 chunks.
    pub fn start(tx: mpsc::UnboundedSender<Vec<i16>>) -> Result<Self, VoiceError> {
        Self::start_on_endpoint(tx, None)
    }

    /// Open the selected capture endpoint, or follow the Windows default when unset.
    pub fn start_on_endpoint(
        tx: mpsc::UnboundedSender<Vec<i16>>,
        endpoint: Option<String>,
    ) -> Result<Self, VoiceError> {
        Self::start_cancellable(tx, endpoint, Arc::default())
    }

    pub fn start_cancellable(
        tx: mpsc::UnboundedSender<Vec<i16>>,
        endpoint: Option<String>,
        stop: Arc<AudioStop>,
    ) -> Result<Self, VoiceError> {
        #[cfg(windows)]
        {
            let (handle, (mix_sample_rate, mix_channels)) = start_audio_worker(
                "skystrike-wasapi-capture",
                &stop,
                move |stop_worker, ready| {
                    use windows::Win32::Media::Audio::{
                        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, IAudioCaptureClient,
                        IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eConsole,
                    };
                    use windows::Win32::System::Com::{
                        CLSCTX_ALL, CoCreateInstance, CoTaskMemFree,
                    };

                    unsafe {
                        let _com = audio_com_scope();
                        let init = (|| -> Result<(IAudioClient, IAudioCaptureClient, u32, u16, WasapiSampleFormat), VoiceError> {
                            let enumerator: IMMDeviceEnumerator =
                                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                                    .map_err(|e| VoiceError::AudioDevice(format!("MMDeviceEnumerator: {e}")))?;
                            let dev = match endpoint.as_deref() {
                                Some(id) => enumerator.GetDevice(&windows::core::HSTRING::from(id)),
                                None => enumerator.GetDefaultAudioEndpoint(eCapture, eConsole),
                            }
                            .map_err(|e| VoiceError::AudioDevice(format!("Microphone unavailable: {e}")))?;
                            let client: IAudioClient = dev
                                .Activate(CLSCTX_ALL, None)
                                .map_err(|e| VoiceError::AudioDevice(format!("Capture Activate: {e}")))?;
                            let fmt_ptr = client
                                .GetMixFormat()
                                .map_err(|e| VoiceError::AudioDevice(format!("Capture GetMixFormat: {e}")))?;
                            let parsed = inspect_mix_format(fmt_ptr);
                            let init = parsed.and_then(|(rate, ch, sample_fmt)| {
                                    // 100 ms shared buffer in 100-ns reference time units.
                                    client
                                        .Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 1_000_000, 0, fmt_ptr, None)
                                        .map_err(|e| VoiceError::AudioDevice(format!("Capture Initialize: {e}")))?;
                                    let capture: IAudioCaptureClient = client
                                        .GetService()
                                        .map_err(|e| VoiceError::AudioDevice(format!("GetService<IAudioCaptureClient>: {e}")))?;
                                    if stop_worker.is_stopped() {
                                        return Err(VoiceError::AudioDevice("Capture cancelled during startup".into()));
                                    }
                                    client
                                        .Start()
                                        .map_err(|e| VoiceError::AudioDevice(format!("Capture Start: {e}")))?;
                                    Ok((client, capture, rate, ch, sample_fmt))
                            });
                            CoTaskMemFree(Some(fmt_ptr.cast()));
                            init
                        })();

                        let (client, capture, mix_rate, mix_ch, sample_fmt) = match init {
                            Ok(tup) => {
                                ready(Ok((tup.2, tup.3)));
                                tup
                            }
                            Err(err) => {
                                ready(Err(err));
                                return;
                            }
                        };

                        let mut resampler = StreamingResampler::new(mix_rate, 16_000);
                        // Pre-allocate ~50 ms of mono scratch space to avoid per-packet heap churn.
                        let mut mono_mix = Vec::with_capacity((mix_rate as usize / 20).max(512));

                        let mut speaker_guard = render_reference::SpeakerGuard::new();
                        'capture: while !stop_worker.is_stopped() {
                            speaker_guard.refresh(&stop_worker);
                            let mut processed_any = false;
                            loop {
                                let Ok(pkt_frames) = capture.GetNextPacketSize() else {
                                    break 'capture;
                                };
                                if pkt_frames == 0 || stop_worker.is_stopped() {
                                    break;
                                }
                                processed_any = true;
                                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                                let mut num_frames = 0u32;
                                let mut flags = 0u32;
                                if capture
                                    .GetBuffer(
                                        &mut data_ptr,
                                        &mut num_frames,
                                        &mut flags,
                                        None,
                                        None,
                                    )
                                    .is_err()
                                {
                                    break 'capture;
                                }
                                let mic_packet = if num_frames > 0 {
                                    let is_silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32))
                                        != 0
                                        || data_ptr.is_null();
                                    let mono_slice: &[i16] = if is_silent {
                                        mono_mix.clear();
                                        mono_mix.resize(num_frames as usize, 0);
                                        &mono_mix
                                    } else {
                                        let total_samples =
                                            (num_frames as usize) * (mix_ch as usize);
                                        match sample_fmt {
                                            WasapiSampleFormat::Float32 => {
                                                let floats = std::slice::from_raw_parts(
                                                    data_ptr as *const f32,
                                                    total_samples,
                                                );
                                                downmix_f32_to_mono_i16_into(
                                                    floats,
                                                    mix_ch,
                                                    &mut mono_mix,
                                                );
                                                &mono_mix
                                            }
                                            WasapiSampleFormat::Pcm16 if mix_ch == 1 => {
                                                std::slice::from_raw_parts(
                                                    data_ptr as *const i16,
                                                    total_samples,
                                                )
                                            }
                                            WasapiSampleFormat::Pcm16 => {
                                                let pcm = std::slice::from_raw_parts(
                                                    data_ptr as *const i16,
                                                    total_samples,
                                                );
                                                downmix_i16_to_mono_i16_into(
                                                    pcm,
                                                    mix_ch,
                                                    &mut mono_mix,
                                                );
                                                &mono_mix
                                            }
                                            WasapiSampleFormat::Pcm24 => {
                                                let bytes = std::slice::from_raw_parts(
                                                    data_ptr as *const u8,
                                                    total_samples * 3,
                                                );
                                                downmix_i24_to_mono_i16_into(
                                                    bytes,
                                                    mix_ch,
                                                    &mut mono_mix,
                                                );
                                                &mono_mix
                                            }
                                            WasapiSampleFormat::Pcm32 => {
                                                let pcm = std::slice::from_raw_parts(
                                                    data_ptr as *const i32,
                                                    total_samples,
                                                );
                                                downmix_i32_to_mono_i16_into(
                                                    pcm,
                                                    mix_ch,
                                                    &mut mono_mix,
                                                );
                                                &mono_mix
                                            }
                                        }
                                    };
                                    Some(resampler.push(mono_slice))
                                } else {
                                    None
                                };
                                // Release the device packet before doing any echo analysis.
                                if capture.ReleaseBuffer(num_frames).is_err()
                                    || stop_worker.is_stopped()
                                {
                                    break 'capture;
                                }
                                if let Some(pcm) = mic_packet
                                    && !speaker_guard.submit(&tx, pcm)
                                {
                                    break 'capture;
                                }
                            }
                            if !processed_any && stop_worker.wait(5) {
                                break;
                            }
                        }
                        let _ = client.Stop();
                    }
                },
            )?;

            Ok(Self {
                stop,
                handle: Some(handle),
                mix_sample_rate,
                mix_channels,
            })
        }

        #[cfg(not(windows))]
        {
            use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
            let (ready_tx, ready_rx) =
                std::sync::mpsc::sync_channel::<Result<(u32, u16), VoiceError>>(1);
            let worker_stop = Arc::clone(&stop);
            let handle = std::thread::Builder::new()
                .name("skystrike-cpal-capture".into())
                .spawn(move || {
                    let host = cpal::default_host();
                    let target_name = endpoint
                        .as_deref()
                        .map(|s| s.strip_prefix("cpal-in:").unwrap_or(s));
                    let device = target_name
                        .and_then(|wanted| {
                            host.input_devices().ok().and_then(|mut devs| {
                                devs.find(|d| d.name().ok().as_deref() == Some(wanted))
                            })
                        })
                        .or_else(|| host.default_input_device());
                    let Some(device) = device else {
                        let _ = ready_tx.send(Err(VoiceError::AudioDevice(
                            "No cpal input audio device available".into(),
                        )));
                        return;
                    };
                    let supported = match device.default_input_config() {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "cpal default_input_config: {e}"
                            ))));
                            return;
                        }
                    };
                    let sample_rate = supported.sample_rate().0.max(8_000);
                    let channels = supported.channels().max(1);
                    let sample_format = supported.sample_format();
                    let config: cpal::StreamConfig = supported.into();
                    let resampler =
                        Arc::new(Mutex::new(StreamingResampler::new(sample_rate, 16_000)));
                    let scratch = Arc::new(Mutex::new(Vec::<i16>::with_capacity(
                        (sample_rate as usize / 20).max(512),
                    )));
                    let err_fn = |err| {
                        tracing::warn!(error = %err, "cpal input stream error");
                    };
                    let stream_res = match sample_format {
                        cpal::SampleFormat::F32 => {
                            let tx_c = tx.clone();
                            let rs = Arc::clone(&resampler);
                            let sc = Arc::clone(&scratch);
                            let st = Arc::clone(&worker_stop);
                            device.build_input_stream(
                                &config,
                                move |data: &[f32], _| {
                                    if st.is_stopped() {
                                        return;
                                    }
                                    let mut mono = sc.lock().unwrap_or_else(|e| e.into_inner());
                                    downmix_f32_to_mono_i16_into(data, channels, &mut mono);
                                    let chunk =
                                        rs.lock().unwrap_or_else(|e| e.into_inner()).push(&mono);
                                    if !chunk.is_empty() {
                                        let _ = tx_c.send(chunk);
                                    }
                                },
                                err_fn,
                                None,
                            )
                        }
                        cpal::SampleFormat::I16 => {
                            let tx_c = tx.clone();
                            let rs = Arc::clone(&resampler);
                            let sc = Arc::clone(&scratch);
                            let st = Arc::clone(&worker_stop);
                            device.build_input_stream(
                                &config,
                                move |data: &[i16], _| {
                                    if st.is_stopped() {
                                        return;
                                    }
                                    let mut mono = sc.lock().unwrap_or_else(|e| e.into_inner());
                                    downmix_i16_to_mono_i16_into(data, channels, &mut mono);
                                    let chunk =
                                        rs.lock().unwrap_or_else(|e| e.into_inner()).push(&mono);
                                    if !chunk.is_empty() {
                                        let _ = tx_c.send(chunk);
                                    }
                                },
                                err_fn,
                                None,
                            )
                        }
                        cpal::SampleFormat::U16 => {
                            let tx_c = tx.clone();
                            let rs = Arc::clone(&resampler);
                            let sc = Arc::clone(&scratch);
                            let st = Arc::clone(&worker_stop);
                            device.build_input_stream(
                                &config,
                                move |data: &[u16], _| {
                                    if st.is_stopped() {
                                        return;
                                    }
                                    let converted: Vec<i16> = data
                                        .iter()
                                        .map(|&s| (i32::from(s) - 32768) as i16)
                                        .collect();
                                    let mut mono = sc.lock().unwrap_or_else(|e| e.into_inner());
                                    downmix_i16_to_mono_i16_into(&converted, channels, &mut mono);
                                    let chunk =
                                        rs.lock().unwrap_or_else(|e| e.into_inner()).push(&mono);
                                    if !chunk.is_empty() {
                                        let _ = tx_c.send(chunk);
                                    }
                                },
                                err_fn,
                                None,
                            )
                        }
                        other => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "Unsupported cpal input sample format: {other:?}"
                            ))));
                            return;
                        }
                    };
                    let stream = match stream_res {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "cpal build_input_stream: {e}"
                            ))));
                            return;
                        }
                    };
                    if let Err(e) = stream.play() {
                        let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                            "cpal capture play: {e}"
                        ))));
                        return;
                    }
                    let _ = ready_tx.send(Ok((sample_rate, channels)));
                    while !worker_stop.is_stopped() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    drop(stream);
                })
                .map_err(|e| VoiceError::AudioDevice(format!("Spawn cpal capture: {e}")))?;

            let (mix_sample_rate, mix_channels) = match ready_rx
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| VoiceError::AudioDevice("cpal capture startup timed out".into()))?
            {
                Ok(fmt) => fmt,
                Err(err) => {
                    stop_audio_worker(
                        &stop,
                        &mut Some(handle),
                        Instant::now() + Duration::from_millis(90),
                    );
                    return Err(err);
                }
            };
            Ok(Self {
                stop,
                handle: Some(handle),
                mix_sample_rate,
                mix_channels,
            })
        }
    }

    pub fn signal_stop(&self) {
        self.stop.signal();
    }

    pub fn stop_before(&mut self, deadline: Instant) {
        stop_audio_worker(&self.stop, &mut self.handle, deadline);
    }

    pub fn stop(&mut self) {
        self.stop_before(Instant::now() + Duration::from_millis(90));
    }
}

impl Drop for WasapiCaptureStream {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(windows)]
unsafe fn write_mono_slices_to_render_buffer(
    dst_ptr: *mut u8,
    first: &[i16],
    second: &[i16],
    ch: usize,
    sample_fmt: WasapiSampleFormat,
) {
    let total = first.len() + second.len();
    let samples = first.iter().chain(second.iter());
    match sample_fmt {
        WasapiSampleFormat::Float32 => {
            let out = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, total * ch) };
            for (frame, &s) in out.chunks_exact_mut(ch).zip(samples) {
                frame.fill((s as f32) / 32768.0);
            }
        }
        WasapiSampleFormat::Pcm16 => {
            let out = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut i16, total * ch) };
            for (frame, &s) in out.chunks_exact_mut(ch).zip(samples) {
                frame.fill(s);
            }
        }
        WasapiSampleFormat::Pcm24 => {
            let out = unsafe { std::slice::from_raw_parts_mut(dst_ptr, total * ch * 3) };
            for (frame, &s) in out.chunks_exact_mut(ch * 3).zip(samples) {
                let bytes = (i32::from(s) << 8).to_le_bytes();
                for sample in frame.as_chunks_mut::<3>().0 {
                    sample.copy_from_slice(&bytes[..3]);
                }
            }
        }
        WasapiSampleFormat::Pcm32 => {
            let out = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut i32, total * ch) };
            for (frame, &s) in out.chunks_exact_mut(ch).zip(samples) {
                frame.fill(i32::from(s) << 16);
            }
        }
    }
}

/// Shared playback queue & barge-in flush state for [`WasapiRenderStream`].
#[derive(Debug, Default)]
struct RenderQueueState {
    ducker: crate::barge_in::PlaybackDucker,
    /// Resampled mono PCM16 samples ready at the Windows render mix sample rate.
    samples: VecDeque<i16>,
    generation: u64,
    #[cfg(all(windows, test))]
    reset_generation: u64,
    submitted: u64,
    completions: VecDeque<(u64, std::sync::mpsc::Sender<()>)>,
}

impl RenderQueueState {
    #[cfg(any(windows, test))]
    fn attenuate_pending(&mut self, now: u64, count: usize) {
        if !self.ducker.is_ducked(now) {
            return;
        }
        let (a, b) = self.samples.as_mut_slices();
        let n = a.len().min(count);
        crate::barge_in::duck_playback_samples(&mut a[..n]);
        crate::barge_in::duck_playback_samples(&mut b[..count - n]);
    }

    fn track_reply(&mut self) -> std::sync::mpsc::Receiver<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.completions
            .push_back((self.submitted + self.samples.len() as u64, tx));
        rx
    }

    // ReleaseBuffer only submits audio. GetCurrentPadding tells us how much
    // has yet to play. Signal each reply only after its last frame drains.
    #[cfg(any(windows, test))]
    fn acknowledge_played(&mut self, padding: u32) {
        let played = self.submitted.saturating_sub(u64::from(padding));
        while self
            .completions
            .front()
            .is_some_and(|(end, _)| *end <= played)
        {
            if let Some((_, tx)) = self.completions.pop_front() {
                let _ = tx.send(());
            }
        }
    }

    fn cancel(&mut self) {
        self.ducker.clear();
        self.samples.clear();
        self.completions.clear();
        self.submitted = 0;
        self.generation = self.generation.wrapping_add(1);
    }
}

/// Live Windows WASAPI shared-mode speaker playback stream supporting low-latency duplex voice,
/// TTS output, instant `"stop"` barge-in flush, and automatic [`PlaybackMatch`] acoustic sync.
pub struct WasapiRenderStream {
    stop: Arc<AudioStop>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    queue: Arc<Mutex<RenderQueueState>>,
    playback_match: Arc<Mutex<PlaybackMatch>>,
    mix_sample_rate: u32,
    queued_generation: Arc<AtomicU64>,
    epoch: Instant,
}

impl WasapiRenderStream {
    /// Opens the default WASAPI speaker endpoint (or virtual render queue in headless mode).
    pub fn open_with_playback_match(
        playback_match: Arc<Mutex<PlaybackMatch>>,
    ) -> Result<Self, VoiceError> {
        Self::open_cancellable(playback_match, Arc::default())
    }

    pub fn open_cancellable(
        playback_match: Arc<Mutex<PlaybackMatch>>,
        stop: Arc<AudioStop>,
    ) -> Result<Self, VoiceError> {
        let queue = Arc::new(Mutex::new(RenderQueueState::default()));
        let queued_generation = Arc::new(AtomicU64::new(0));
        let epoch = Instant::now();

        #[cfg(windows)]
        {
            let queue_worker = Arc::clone(&queue);
            let worker_generation = Arc::clone(&queued_generation);
            let (handle, mix_sample_rate) = start_audio_worker(
                "skystrike-wasapi-render",
                &stop,
                move |stop_worker, ready| {
                    use windows::Win32::Media::Audio::{
                        AUDCLNT_SHAREMODE_SHARED, IAudioClient, IAudioRenderClient,
                        IMMDeviceEnumerator, MMDeviceEnumerator, eConsole, eRender,
                    };
                    use windows::Win32::System::Com::{
                        CLSCTX_ALL, CoCreateInstance, CoTaskMemFree,
                    };

                    unsafe {
                        let _com = audio_com_scope();
                        let init = (|| -> Result<(IAudioClient, IAudioRenderClient, u32, u32, u16, WasapiSampleFormat), VoiceError> {
                            let enumerator: IMMDeviceEnumerator =
                                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                                    .map_err(|e| VoiceError::AudioDevice(format!("MMDeviceEnumerator: {e}")))?;
                            let dev = enumerator
                                .GetDefaultAudioEndpoint(eRender, eConsole)
                                .map_err(|e| VoiceError::AudioDevice(format!("No default speaker: {e}")))?;
                            let client: IAudioClient = dev
                                .Activate(CLSCTX_ALL, None)
                                .map_err(|e| VoiceError::AudioDevice(format!("Render Activate: {e}")))?;
                            let fmt_ptr = client
                                .GetMixFormat()
                                .map_err(|e| VoiceError::AudioDevice(format!("Render GetMixFormat: {e}")))?;
                            let parsed = inspect_mix_format(fmt_ptr);
                            let init = parsed.and_then(|(rate, ch, sample_fmt)| {
                                    client
                                        .Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 1_000_000, 0, fmt_ptr, None)
                                        .map_err(|e| VoiceError::AudioDevice(format!("Render Initialize: {e}")))?;
                                    let buf_frames = client
                                        .GetBufferSize()
                                        .map_err(|e| VoiceError::AudioDevice(format!("Render GetBufferSize: {e}")))?;
                                    let render: IAudioRenderClient = client
                                        .GetService()
                                        .map_err(|e| VoiceError::AudioDevice(format!("GetService<IAudioRenderClient>: {e}")))?;
                                    if stop_worker.is_stopped() {
                                        return Err(VoiceError::AudioDevice("Render cancelled during startup".into()));
                                    }
                                    client
                                        .Start()
                                        .map_err(|e| VoiceError::AudioDevice(format!("Render Start: {e}")))?;
                                    Ok((client, render, buf_frames, rate, ch, sample_fmt))
                            });
                            CoTaskMemFree(Some(fmt_ptr.cast()));
                            init
                        })();

                        let (client, render, buf_frames, _mix_rate, mix_ch, sample_fmt) = match init
                        {
                            Ok(tup) => {
                                ready(Ok(tup.3));
                                tup
                            }
                            Err(err) => {
                                ready(Err(err));
                                return;
                            }
                        };

                        let mut active_generation = 0;
                        while !stop_worker.is_stopped() {
                            let generation = worker_generation.load(Ordering::Acquire);
                            if generation != active_generation {
                                // Clear the hardware padding as well as the application queue.
                                if client.Stop().is_err()
                                    || client.Reset().is_err()
                                    || client.Start().is_err()
                                {
                                    break;
                                }
                                active_generation = generation;
                                #[cfg(test)]
                                {
                                    queue_worker.lock().unwrap().reset_generation = generation;
                                }
                            }
                            let Ok(padding) = client.GetCurrentPadding() else {
                                break;
                            };
                            let avail = buf_frames.saturating_sub(padding) as usize;
                            let mut q = match queue_worker.lock() {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            if q.generation != active_generation {
                                continue;
                            }
                            q.acknowledge_played(padding);
                            if avail > 0 {
                                let count = q.samples.len().min(avail);
                                if count > 0 {
                                    let nframes = count as u32;
                                    let Ok(dst_ptr) = render.GetBuffer(nframes) else {
                                        break;
                                    };
                                    q.attenuate_pending(epoch.elapsed().as_nanos() as u64, count);
                                    let (raw_first, raw_second) = q.samples.as_slices();
                                    let n1 = raw_first.len().min(count);
                                    let n2 = count - n1;
                                    write_mono_slices_to_render_buffer(
                                        dst_ptr,
                                        &raw_first[..n1],
                                        &raw_second[..n2],
                                        mix_ch as usize,
                                        sample_fmt,
                                    );
                                    q.samples.drain(..count);
                                    // Reserve this range before dropping the lock. Only
                                    // a subsequent successful padding poll can acknowledge it.
                                    q.submitted += u64::from(nframes);
                                    drop(q);
                                    let cancelled = worker_generation.load(Ordering::Acquire)
                                        != active_generation;
                                    if render
                                        .ReleaseBuffer(if cancelled { 0 } else { nframes }, 0)
                                        .is_err()
                                    {
                                        break;
                                    }
                                    continue;
                                }
                            }
                            drop(q);
                            if stop_worker.wait(5) {
                                break;
                            }
                        }
                        stop_worker.signal();
                        if let Ok(mut q) = queue_worker.lock() {
                            q.cancel();
                            worker_generation.store(q.generation, Ordering::Release);
                        }
                        let _ = client.Stop();
                    }
                },
            )?;

            Ok(Self {
                stop,
                handle: Mutex::new(Some(handle)),
                queue,
                playback_match,
                mix_sample_rate,
                queued_generation,
                epoch,
            })
        }

        #[cfg(not(windows))]
        {
            use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<u32, VoiceError>>(1);
            let queue_worker = Arc::clone(&queue);
            let worker_generation = Arc::clone(&queued_generation);
            let worker_stop = Arc::clone(&stop);
            let handle = std::thread::Builder::new()
                .name("skystrike-cpal-render".into())
                .spawn(move || {
                    let host = cpal::default_host();
                    let Some(device) = host.default_output_device() else {
                        let _ = ready_tx.send(Err(VoiceError::AudioDevice(
                            "No cpal output audio device available".into(),
                        )));
                        return;
                    };
                    let supported = match device.default_output_config() {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "cpal default_output_config: {e}"
                            ))));
                            return;
                        }
                    };
                    let mix_rate = supported.sample_rate().0.max(8_000);
                    let channels = (supported.channels() as usize).max(1);
                    let sample_format = supported.sample_format();
                    let config: cpal::StreamConfig = supported.into();
                    let err_fn = |err| {
                        tracing::warn!(error = %err, "cpal output stream error");
                    };
                    fn drain_mono(
                        q_arc: &Arc<Mutex<RenderQueueState>>,
                        gen_arc: &Arc<AtomicU64>,
                        frames: usize,
                        mut write_frame: impl FnMut(usize, i16),
                    ) {
                        let active_gen = gen_arc.load(Ordering::Acquire);
                        let mut q = q_arc.lock().unwrap_or_else(|e| e.into_inner());
                        if q.generation != active_gen {
                            for i in 0..frames {
                                write_frame(i, 0);
                            }
                            return;
                        }
                        let mut emitted = 0u64;
                        for i in 0..frames {
                            if let Some(s) = q.samples.pop_front() {
                                write_frame(i, s);
                                emitted += 1;
                            } else {
                                write_frame(i, 0);
                            }
                        }
                        q.submitted += emitted;
                        let played = q.submitted;
                        while q.completions.front().is_some_and(|(end, _)| *end <= played) {
                            if let Some((_, done_tx)) = q.completions.pop_front() {
                                let _ = done_tx.send(());
                            }
                        }
                    }
                    let stream_res = match sample_format {
                        cpal::SampleFormat::F32 => {
                            let q_arc = Arc::clone(&queue_worker);
                            let g_arc = Arc::clone(&worker_generation);
                            device.build_output_stream(
                                &config,
                                move |data: &mut [f32], _| {
                                    let frames = data.len() / channels;
                                    drain_mono(&q_arc, &g_arc, frames, |i, s| {
                                        let v = f32::from(s) / 32768.0;
                                        let base = i * channels;
                                        data[base..base + channels].fill(v);
                                    });
                                },
                                err_fn,
                                None,
                            )
                        }
                        cpal::SampleFormat::I16 => {
                            let q_arc = Arc::clone(&queue_worker);
                            let g_arc = Arc::clone(&worker_generation);
                            device.build_output_stream(
                                &config,
                                move |data: &mut [i16], _| {
                                    let frames = data.len() / channels;
                                    drain_mono(&q_arc, &g_arc, frames, |i, s| {
                                        let base = i * channels;
                                        data[base..base + channels].fill(s);
                                    });
                                },
                                err_fn,
                                None,
                            )
                        }
                        cpal::SampleFormat::U16 => {
                            let q_arc = Arc::clone(&queue_worker);
                            let g_arc = Arc::clone(&worker_generation);
                            device.build_output_stream(
                                &config,
                                move |data: &mut [u16], _| {
                                    let frames = data.len() / channels;
                                    drain_mono(&q_arc, &g_arc, frames, |i, s| {
                                        let v = (i32::from(s) + 32768) as u16;
                                        let base = i * channels;
                                        data[base..base + channels].fill(v);
                                    });
                                },
                                err_fn,
                                None,
                            )
                        }
                        other => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "Unsupported cpal output sample format: {other:?}"
                            ))));
                            return;
                        }
                    };
                    let stream = match stream_res {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                                "cpal build_output_stream: {e}"
                            ))));
                            return;
                        }
                    };
                    if let Err(e) = stream.play() {
                        let _ = ready_tx.send(Err(VoiceError::AudioDevice(format!(
                            "cpal render play: {e}"
                        ))));
                        return;
                    }
                    let _ = ready_tx.send(Ok(mix_rate));
                    while !worker_stop.is_stopped() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    drop(stream);
                    worker_stop.signal();
                    if let Ok(mut q) = queue_worker.lock() {
                        q.cancel();
                        worker_generation.store(q.generation, Ordering::Release);
                    }
                })
                .map_err(|e| VoiceError::AudioDevice(format!("Spawn cpal render: {e}")))?;

            let mix_sample_rate = match ready_rx
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| VoiceError::AudioDevice("cpal render startup timed out".into()))?
            {
                Ok(rate) => rate,
                Err(err) => {
                    stop_audio_worker(
                        &stop,
                        &mut Some(handle),
                        Instant::now() + Duration::from_millis(90),
                    );
                    return Err(err);
                }
            };
            Ok(Self {
                stop,
                handle: Mutex::new(Some(handle)),
                queue,
                playback_match,
                mix_sample_rate,
                queued_generation,
                epoch,
            })
        }
    }

    /// Creates a silent queue-only render stream for tests or headless machines lacking an audio endpoint.
    pub fn open_headless(playback_match: Arc<Mutex<PlaybackMatch>>) -> Self {
        Self {
            stop: Arc::default(),
            handle: Mutex::new(None),
            queue: Arc::new(Mutex::new(RenderQueueState::default())),
            playback_match,
            mix_sample_rate: 48_000,
            queued_generation: Arc::new(AtomicU64::new(0)),
            epoch: Instant::now(),
        }
    }

    /// Creates a render stream opening real WASAPI playback when available, gracefully degrading
    /// to headless reference tracking if no Windows speaker endpoint is attached.
    pub fn open_best_effort(playback_match: Arc<Mutex<PlaybackMatch>>) -> Self {
        Self::open_with_playback_match(Arc::clone(&playback_match))
            .unwrap_or_else(|_| Self::open_headless(playback_match))
    }

    pub fn mix_sample_rate(&self) -> u32 {
        self.mix_sample_rate
    }

    pub fn queued_samples(&self) -> usize {
        self.queue
            .lock()
            .map(|q| q.samples.len())
            .unwrap_or_default()
    }

    /// Enqueues mono PCM16 audio for speaker playback and updates [`PlaybackMatch`] (`24 kHz`)
    /// so acoustic echo cancellation strips our own spoken voice without blocking `"stop"` barge-in.
    pub fn enqueue_pcm16(&self, sample_rate_hz: u32, samples: &[i16]) {
        self.enqueue_realtime(sample_rate_hz, samples, self.generation());
    }

    pub(crate) fn enqueue_realtime(&self, rate: u32, pcm: &[i16], generation: u64) {
        let _ = self.queue_audio(rate, pcm, generation, false);
    }

    pub(crate) fn can_play(&self) -> bool {
        !self.stop.is_stopped()
            && self
                .handle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|worker| !worker.is_finished())
    }

    pub(crate) fn enqueue_reply(
        &self,
        rate: u32,
        pcm: &[i16],
        generation: u64,
    ) -> Option<std::sync::mpsc::Receiver<()>> {
        if !self.can_play() {
            return None;
        }
        self.queue_audio(rate, pcm, generation, true)
    }

    fn queue_audio(
        &self,
        sample_rate_hz: u32,
        samples: &[i16],
        generation: u64,
        track_reply: bool,
    ) -> Option<std::sync::mpsc::Receiver<()>> {
        if samples.is_empty() || sample_rate_hz == 0 || self.stop.is_stopped() {
            return None;
        }
        let pcm_24k: std::borrow::Cow<'_, [i16]> = if sample_rate_hz == 24_000 {
            std::borrow::Cow::Borrowed(samples)
        } else {
            std::borrow::Cow::Owned(resample_mono_i16(samples, sample_rate_hz, 24_000))
        };
        let resampled_mix: std::borrow::Cow<'_, [i16]> = if sample_rate_hz == self.mix_sample_rate {
            std::borrow::Cow::Borrowed(samples)
        } else if self.mix_sample_rate == 24_000 {
            std::borrow::Cow::Borrowed(pcm_24k.as_ref())
        } else {
            std::borrow::Cow::Owned(resample_mono_i16(
                samples,
                sample_rate_hz,
                self.mix_sample_rate,
            ))
        };
        let mut q = self.queue.lock().ok()?;
        if self.stop.is_stopped() || q.generation != generation {
            return None;
        }
        q.samples.extend(resampled_mix.iter().copied());
        let receipt = track_reply.then(|| q.track_reply());
        drop(q);
        if let Ok(mut pm) = self.playback_match.lock()
            && self.generation() == generation
        {
            let now_s = self.epoch.elapsed().as_secs_f64();
            pm.append_playback(&pcm_24k, now_s);
        }
        receipt
    }

    /// Immediately flushes all pending speaker playback (used on `"stop"` barge-in and `Esc×2`).
    pub fn flush_immediate(&self) {
        if let Ok(mut q) = self.queue.lock() {
            q.cancel();
            self.queued_generation
                .store(q.generation, Ordering::Release);
        }
        if let Ok(mut pm) = self.playback_match.lock() {
            pm.clear();
        }
    }

    pub fn duck_playback(&self) {
        if let Ok(queue) = self.queue.try_lock() {
            queue
                .ducker
                .duck_playback(self.epoch.elapsed().as_nanos() as u64);
        }
    }
    pub fn generation(&self) -> u64 {
        self.queued_generation.load(Ordering::Acquire)
    }

    pub fn signal_stop(&self) {
        self.stop.signal();
    }

    pub fn stop_before(&self, deadline: Instant) {
        let mut worker = self.handle.lock().unwrap_or_else(|e| e.into_inner()).take();
        stop_audio_worker(&self.stop, &mut worker, deadline);
    }

    pub fn stop(&mut self) {
        self.stop_before(Instant::now() + Duration::from_millis(90));
    }
}

impl Drop for WasapiRenderStream {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_rejects_invalid_or_cancelled_requests_before_opening_an_endpoint() {
        assert_eq!(
            set_output_volume(101, || false).unwrap_err(),
            "Volume must be between 0 and 100"
        );
        assert_eq!(
            set_output_volume(50, || true).unwrap_err(),
            "Volume change cancelled"
        );
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an active Windows audio output endpoint"]
    fn installed_render_drains_and_recovers_after_flush() {
        let endpoints = enumerate_wasapi_endpoints().unwrap();
        let render_endpoint = endpoints
            .iter()
            .find(|endpoint| !endpoint.is_capture && endpoint.is_default)
            .expect("The output test requires a default render endpoint");
        assert!(!render_endpoint.name.trim().is_empty());
        assert_ne!(
            render_endpoint.name,
            format!("Speaker ({})", render_endpoint.id),
            "Expected PKEY_Device_FriendlyName on the active output device"
        );
        let render = WasapiRenderStream::open_with_playback_match(Arc::new(Mutex::new(
            PlaybackMatch::new(),
        )))
        .unwrap();
        let enqueue = |samples| {
            render
                .enqueue_reply(24_000, &vec![0; samples], render.generation())
                .unwrap()
        };
        let completed = enqueue(2_400);
        completed.recv_timeout(Duration::from_secs(3)).unwrap();
        let cancelled = enqueue(48_000);
        let ready = Instant::now();
        while render.queue.lock().unwrap().submitted == 0 {
            assert!(ready.elapsed() < Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(render.queued_samples() > 0);
        let start = Instant::now();
        render.flush_immediate();
        assert_eq!(
            cancelled.recv_timeout(Duration::from_millis(200)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        );
        while render.queue.lock().unwrap().reset_generation != render.generation() {
            assert!(
                start.elapsed() < Duration::from_millis(200),
                "endpoint did not reset"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(start.elapsed() < Duration::from_millis(200));
        eprintln!("Active WASAPI playback cancelled in {:?}", start.elapsed());
        enqueue(2_400).recv_timeout(Duration::from_secs(3)).unwrap();
        let deadline = Instant::now() + Duration::from_millis(250);
        render.stop_before(deadline);
        assert_eq!(
            Arc::strong_count(&render.stop),
            1,
            "render worker still running"
        );
        assert!(Instant::now() < deadline);
    }

    #[test]
    fn provisional_vad_only_ducks_pending_audio_and_flush_clears_it() {
        let mut q = RenderQueueState::default();
        q.samples.extend([10000; 4]);
        q.ducker.duck_playback(0);
        q.attenuate_pending(10, 2);
        assert!(q.samples[0] < 2600 && q.samples[0] > 2400);
        assert_eq!(q.samples[2], 10000);
        q.cancel();
        assert!(!q.ducker.is_ducked(100));
    }
    #[test]
    fn playback_receipts_wait_for_hardware_drain_and_cancel_on_stop() {
        let mut q = RenderQueueState::default();
        q.samples.extend([1, 2, 3]);
        let first = q.track_reply();
        q.samples.extend([4, 5, 6]);
        let second = q.track_reply();
        q.submitted = 6;
        q.samples.clear();
        q.acknowledge_played(4);
        assert!(first.try_recv().is_err());
        q.acknowledge_played(3);
        assert_eq!(first.try_recv(), Ok(()));
        assert!(second.try_recv().is_err());
        q.cancel();
        q.acknowledge_played(0);
        assert_eq!(
            second.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        );
        let render = WasapiRenderStream::open_headless(Arc::new(Mutex::new(PlaybackMatch::new())));
        assert!(render.enqueue_reply(24_000, &[1, 2, 3], 0).is_none());
        assert!(render.queue_audio(24_000, &[1], 1, true).is_none());
        let old = render.generation();
        render.flush_immediate();
        render.enqueue_realtime(24_000, &[1, 2], old);
        assert_eq!(render.queued_samples(), 0);
    }

    #[test]
    fn resamples_48k_down_to_16k_exact_length() {
        // 20 ms @ 48 kHz = 960 samples -> 20 ms @ 16 kHz = 320 samples.
        let src: Vec<i16> = (0..960).map(|i| ((i * 17) % 3000) as i16).collect();
        let dst = resample_mono_i16(&src, 48_000, 16_000);
        assert_eq!(dst.len(), 320);

        let stereo_f32 = vec![0.5_f32, -0.5_f32, 0.25_f32, 0.25_f32];
        let mono = downmix_f32_to_mono_i16(&stereo_f32, 2);
        assert_eq!(mono.len(), 2);
        assert_eq!(mono[0], 0);
        assert!(mono[1] > 8000);

        // Single-active-channel headset mic preserves full gain instead of halving (-6 dB).
        let one_side = vec![0.5_f32, 0.0, 0.5_f32, 0.0];
        let full = downmix_f32_to_mono_i16(&one_side, 2);
        assert!(
            full[0] > 15_000,
            "expected full-gain active channel, got {}",
            full[0]
        );

        // Phase-continuous streaming resampler attenuates >8 kHz Nyquist-aliasing tone (16 kHz @ 48 kHz).
        let mut sr = StreamingResampler::new(48_000, 16_000);
        let mut aliased_tone = Vec::with_capacity(4800);
        for n in 0..4800 {
            let v = ((2.0 * std::f64::consts::PI * 16_000.0 * (n as f64) / 48_000.0).sin()
                * 20_000.0) as i16;
            aliased_tone.push(v);
        }
        let mut out_all = Vec::new();
        for chunk in aliased_tone.chunks(480) {
            out_all.extend(sr.push(chunk));
        }
        let peak_after = out_all[16..]
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(
            peak_after < 1_500,
            "expected strong anti-aliasing attenuation, got peak={peak_after}"
        );
    }

    /// Reference direct per-sample Hamming-windowed sinc streaming resampler evaluated at the
    /// exact rational sample position `n * src_rate / dst_rate` (direct `sin`/`cos` per tap).
    fn reference_streaming_resample(
        samples: &[i16],
        src_rate: u32,
        dst_rate: u32,
        chunk_size: usize,
    ) -> Vec<i16> {
        let ratio = (src_rate as f64) / (dst_rate as f64);
        let half_taps = if src_rate > dst_rate {
            ((ratio * 4.0).ceil() as usize).clamp(8, 24)
        } else {
            1
        };
        let g = gcd_u32(src_rate, dst_rate);
        let num = u64::from(src_rate / g);
        let den = u64::from(dst_rate / g);
        let mut buf = vec![0i16; half_taps];
        let mut center = half_taps;
        let mut rem = 0_u64;
        let mut out = Vec::new();
        let pi = std::f64::consts::PI;

        for chunk in samples.chunks(chunk_size.max(1)) {
            if src_rate == dst_rate {
                out.extend_from_slice(chunk);
                continue;
            }
            buf.extend_from_slice(chunk);
            let limit = buf.len().saturating_sub(half_taps + 1);
            if center >= limit {
                continue;
            }
            if src_rate > dst_rate {
                let cutoff = 0.45 / ratio;
                let ht = half_taps as isize;
                while center < limit {
                    let c_idx = center as isize;
                    let frac = (rem as f64) / (den as f64);
                    let mut acc = 0.0_f64;
                    let mut w_sum = 0.0_f64;
                    for k in -ht..=ht {
                        let s_idx = (c_idx + k) as usize;
                        let dist = (k as f64) - frac;
                        let x = dist * 2.0 * cutoff;
                        let sinc = if x.abs() < 1e-9 {
                            1.0
                        } else {
                            (pi * x).sin() / (pi * x)
                        };
                        let u = (dist / (half_taps as f64)).clamp(-1.0, 1.0);
                        let win = 0.54 + 0.46 * (pi * u).cos();
                        let w = sinc * win;
                        acc += f64::from(buf[s_idx]) * w;
                        w_sum += w;
                    }
                    let val = if w_sum.abs() > 1e-9 {
                        acc / w_sum
                    } else {
                        f64::from(buf[center])
                    };
                    out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
                    let total = rem + num;
                    center += (total / den) as usize;
                    rem = total % den;
                }
            } else {
                while center < limit {
                    let frac = (rem as f64) / (den as f64);
                    let val =
                        f64::from(buf[center]) * (1.0 - frac) + f64::from(buf[center + 1]) * frac;
                    out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
                    let total = rem + num;
                    center += (total / den) as usize;
                    rem = total % den;
                }
            }
            let drop_count = center.saturating_sub(half_taps);
            if drop_count > 0 && drop_count < buf.len() {
                buf.drain(..drop_count);
                center -= drop_count;
            }
        }
        out
    }

    fn reference_resample_mono_i16(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
        let out_len =
            (((samples.len() as u64) * (dst_rate as u64)) / (src_rate as u64)).max(1) as usize;
        let ratio = (src_rate as f64) / (dst_rate as f64);
        let cutoff = 0.45 / ratio;
        let half_taps = ((ratio * 4.0).ceil() as isize).clamp(8, 24);
        let len_i = samples.len() as isize;
        let pi = std::f64::consts::PI;
        let mut out = Vec::with_capacity(out_len);

        for i in 0..out_len {
            let center = (i as f64) * ratio;
            let c_idx = center.floor() as isize;
            let mut acc = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for k in -half_taps..=half_taps {
                let s_idx = (c_idx + k).clamp(0, len_i - 1) as usize;
                let dist = (c_idx + k) as f64 - center;
                let x = dist * 2.0 * cutoff;
                let sinc = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (pi * x).sin() / (pi * x)
                };
                let u = (dist / (half_taps as f64)).clamp(-1.0, 1.0);
                let win = 0.54 + 0.46 * (pi * u).cos();
                let w = sinc * win;
                acc += f64::from(samples[s_idx]) * w;
                w_sum += w;
            }
            let val = if w_sum.abs() > 1e-9 {
                acc / w_sum
            } else {
                f64::from(samples[(c_idx.clamp(0, len_i - 1)) as usize])
            };
            out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
        }
        out
    }

    fn synth_multitone(sample_rate: u32, len: usize) -> Vec<i16> {
        let sr = sample_rate as f64;
        let tau = std::f64::consts::TAU;
        (0..len)
            .map(|n| {
                let t = (n as f64) / sr;
                let v = 9_000.0 * (tau * 310.0 * t).sin()
                    + 7_000.0 * (tau * 1_250.0 * t).sin()
                    + 5_000.0 * (tau * 3_400.0 * t).sin()
                    + 4_000.0 * (tau * 6_200.0 * t).sin()
                    + 4_000.0 * (tau * 11_500.0 * t).sin();
                v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
            })
            .collect()
    }

    #[test]
    fn streaming_resampler_matches_reference_within_1_lsb_and_attenuates_aliasing() {
        // Test exact integer ratios (48k, 32k, 96k -> 16k), non-integer 64-phase polyphase LUT
        // (44.1k -> 16k, 24k -> 16k), identity (16k -> 16k), and upsampling (16k -> 48k) across
        // multiple RESAMPLER_COMPACT_THRESHOLD compaction cycles.
        let cases: &[(u32, u32, usize, usize, i32)] = &[
            (48_000, 16_000, 9_600, 480, 0),
            (32_000, 16_000, 6_400, 320, 0),
            (96_000, 16_000, 19_200, 960, 0),
            (44_100, 16_000, 8_820, 441, 1),
            (24_000, 16_000, 4_800, 240, 0),
            (16_000, 16_000, 3_200, 160, 0),
            (16_000, 48_000, 4_800, 160, 0),
        ];

        for &(src_rate, dst_rate, len, chunk_size, max_allowed_lsb) in cases {
            let input = synth_multitone(src_rate, len);
            let expected = reference_streaming_resample(&input, src_rate, dst_rate, chunk_size);
            let mut sr = StreamingResampler::new(src_rate, dst_rate);
            let mut actual = Vec::with_capacity(expected.len());
            for chunk in input.chunks(chunk_size) {
                actual.extend(sr.push(chunk));
            }
            assert_eq!(
                actual.len(),
                expected.len(),
                "length mismatch for {src_rate} -> {dst_rate}"
            );
            let max_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= max_allowed_lsb,
                "{src_rate} -> {dst_rate}: max_diff={max_diff} exceeds allowed {max_allowed_lsb} LSB"
            );
        }

        // Verify strong anti-aliasing attenuation of >8 kHz tones AND unity speech-band passband
        // at BOTH 48 kHz -> 16 kHz and 44.1 kHz -> 16 kHz.
        let alias_cases: &[(u32, usize, &[f64])] = &[
            (48_000, 480, &[10_000.0, 16_000.0]),
            (44_100, 441, &[10_000.0, 14_000.0]),
        ];
        let tau = std::f64::consts::TAU;

        for &(src_rate, chunk_size, stopband_freqs) in alias_cases {
            // Passband check: 1 kHz tone should survive at near unity gain.
            let pass_in: Vec<i16> = (0..(src_rate as usize / 4))
                .map(|n| ((tau * 1_000.0 * (n as f64) / (src_rate as f64)).sin() * 20_000.0) as i16)
                .collect();
            let mut sr_pass = StreamingResampler::new(src_rate, 16_000);
            let mut pass_out = Vec::new();
            for chunk in pass_in.chunks(chunk_size) {
                pass_out.extend(sr_pass.push(chunk));
            }
            let pass_peak = pass_out[32..]
                .iter()
                .map(|s| s.unsigned_abs())
                .max()
                .unwrap_or(0);
            assert!(
                (19_000..=20_500).contains(&pass_peak),
                "{src_rate} -> 16000 passband 1 kHz peak={pass_peak} out of range"
            );

            // Stopband check: >8 kHz tones must be strongly attenuated (>32 dB).
            for &freq in stopband_freqs {
                let stop_in: Vec<i16> = (0..(src_rate as usize / 4))
                    .map(|n| {
                        ((tau * freq * (n as f64) / (src_rate as f64)).sin() * 20_000.0) as i16
                    })
                    .collect();
                let mut sr_stop = StreamingResampler::new(src_rate, 16_000);
                let mut stop_out = Vec::new();
                for chunk in stop_in.chunks(chunk_size) {
                    stop_out.extend(sr_stop.push(chunk));
                }
                let stop_peak = stop_out[32..]
                    .iter()
                    .map(|s| s.unsigned_abs())
                    .max()
                    .unwrap_or(0);
                assert!(
                    stop_peak < 500,
                    "{src_rate} -> 16000 stopband {freq} Hz peak={stop_peak} (expected < 500)"
                );
            }
        }
    }

    #[test]
    fn resample_mono_i16_integer_fast_path_matches_reference() {
        for &(src_rate, dst_rate) in &[(48_000, 16_000), (32_000, 16_000), (96_000, 16_000)] {
            for &len in &[1usize, 5, 25, 960, 4_800] {
                let src = synth_multitone(src_rate, len);
                let expected = reference_resample_mono_i16(&src, src_rate, dst_rate);
                let actual = resample_mono_i16(&src, src_rate, dst_rate);
                assert_eq!(actual.len(), expected.len());
                let max_diff = actual
                    .iter()
                    .zip(expected.iter())
                    .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                    .max()
                    .unwrap_or(0);
                assert_eq!(
                    max_diff, 0,
                    "resample_mono_i16 {src_rate} -> {dst_rate} (len={len}) differed by {max_diff} LSB"
                );
            }
        }
    }

    #[test]
    fn stereo_cancellation_and_single_channel_preserve_quiet_waveforms() {
        let mono: Vec<i16> = (0..320)
            .map(|k| (128.0 * (k as f32 * 0.12).sin()) as i16)
            .collect();
        for pair in [0, 1, 2] {
            let samples: Vec<_> = mono
                .iter()
                .flat_map(|&x| match pair {
                    0 => [x, -x],
                    1 => [0, x],
                    _ => [x, 0],
                })
                .collect();
            assert_eq!(downmix_i16_to_mono_i16(&samples, 2), mono);
            let floats: Vec<_> = samples.iter().map(|&x| f32::from(x) / 32767.).collect();
            assert_eq!(downmix_f32_to_mono_i16(&floats, 2), mono);
            let words: Vec<_> = samples.iter().map(|&x| i32::from(x) << 16).collect();
            let bytes: Vec<_> = words
                .iter()
                .flat_map(|x| x.to_le_bytes().into_iter().skip(1))
                .collect();
            let mut out = Vec::new();
            downmix_i32_to_mono_i16_into(&words, 2, &mut out);
            assert_eq!(out, mono);
            downmix_i24_to_mono_i16_into(&bytes, 2, &mut out);
            assert_eq!(out, mono);
        }
        assert_eq!(downmix_i16_to_mono_i16(&[128, -128], 2), [0]);
    }

    #[test]
    fn downmix_into_reuses_scratch_buffer_across_sample_formats() {
        let mut scratch = Vec::with_capacity(64);
        let initial_ptr = scratch.as_ptr();
        let initial_cap = scratch.capacity();

        // Float32 single-active stereo channel preserves full gain.
        let one_side_f32 = [0.5_f32, 0.0, -0.5, 0.0, 0.25, 0.0];
        downmix_f32_to_mono_i16_into(&one_side_f32, 2, &mut scratch);
        assert_eq!(scratch.len(), 3);
        assert!(scratch[0] > 16_000 && scratch[1] < -16_000);
        assert_eq!(scratch.as_ptr(), initial_ptr);
        assert_eq!(scratch.capacity(), initial_cap);

        // PCM16 single-active stereo channel preserves full gain.
        let one_side_i16 = [0_i16, 12_000, 0, -12_000];
        downmix_i16_to_mono_i16_into(&one_side_i16, 2, &mut scratch);
        assert_eq!(scratch, [12_000, -12_000]);
        assert_eq!(scratch.as_ptr(), initial_ptr);

        // PCM24 packed little-endian stereo average.
        let p24_pos = (16_000_i32 << 8).to_le_bytes();
        let p24_neg = (-8_000_i32 << 8).to_le_bytes();
        let bytes = [
            p24_pos[0], p24_pos[1], p24_pos[2], p24_neg[0], p24_neg[1], p24_neg[2],
        ];
        downmix_i24_to_mono_i16_into(&bytes, 2, &mut scratch);
        assert_eq!(scratch, [4_000]);
        assert_eq!(scratch.as_ptr(), initial_ptr);

        // PCM32 stereo average.
        let pcm32 = [16_000_i32 << 16, -8_000_i32 << 16];
        downmix_i32_to_mono_i16_into(&pcm32, 2, &mut scratch);
        assert_eq!(scratch, [4_000]);
        assert_eq!(scratch.as_ptr(), initial_ptr);
    }

    #[cfg(windows)]
    #[test]
    fn write_mono_slices_handles_wrapped_ring_buffer_across_formats() {
        let mut deque = VecDeque::with_capacity(4);
        deque.push_back(1);
        deque.push_back(2);
        deque.pop_front();
        deque.pop_front();
        deque.extend([1000i16, -2000, 3000, -4000]);
        let (first, second) = deque.as_slices();
        assert!(!first.is_empty() && !second.is_empty());

        let mut pcm16 = vec![0i16; 8];
        unsafe {
            write_mono_slices_to_render_buffer(
                pcm16.as_mut_ptr().cast(),
                first,
                second,
                2,
                WasapiSampleFormat::Pcm16,
            );
        }
        assert_eq!(pcm16, [1000, 1000, -2000, -2000, 3000, 3000, -4000, -4000]);

        let mut f32buf = vec![0f32; 8];
        unsafe {
            write_mono_slices_to_render_buffer(
                f32buf.as_mut_ptr().cast(),
                first,
                second,
                2,
                WasapiSampleFormat::Float32,
            );
        }
        assert!((f32buf[0] - 1000.0 / 32768.0).abs() < 1e-6);
        assert!((f32buf[7] + 4000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn render_stream_headless_updates_playback_match_and_flushes() {
        let pm = Arc::new(Mutex::new(PlaybackMatch::new()));
        let render = WasapiRenderStream::open_headless(Arc::clone(&pm));
        render.enqueue_pcm16(24_000, &vec![4000i16; 480]);
        assert!(render.queued_samples() > 0);

        render.flush_immediate();
        assert_eq!(render.queued_samples(), 0);
        assert_eq!(render.generation(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn endpoint_enumeration_uses_device_labels_without_recording_or_rendering() {
        let Ok(endpoints) = enumerate_wasapi_endpoints() else {
            return;
        };
        for endpoint in endpoints {
            assert!(!endpoint.id.is_empty() && !endpoint.id.starts_with("wasapi-"));
            assert!(!endpoint.name.trim().is_empty());
            assert!(
                !endpoint.name.starts_with("Microphone #")
                    && !endpoint.name.starts_with("Speaker #")
            );
        }
    }

    #[test]
    fn shared_audio_shutdown_signals_both_workers_and_joins_before_deadline() {
        let finished = Arc::new(AtomicU64::new(0));
        let worker = |stop: Arc<AudioStop>| {
            let finished = Arc::clone(&finished);
            std::thread::spawn(move || {
                while !stop.is_stopped() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                finished.fetch_add(1, Ordering::Release);
            })
        };
        let stop = Arc::new(AudioStop::default());
        let mut capture = WasapiCaptureStream {
            handle: Some(worker(stop.clone())),
            stop,
            mix_channels: 1,
            mix_sample_rate: 48000,
        };
        let render = WasapiRenderStream::open_headless(Arc::new(Mutex::new(PlaybackMatch::new())));
        *render.handle.lock().unwrap() = Some(worker(render.stop.clone()));
        let start = Instant::now();
        let deadline = start + Duration::from_millis(250);
        capture.signal_stop();
        render.signal_stop();
        capture.stop_before(deadline);
        render.stop_before(deadline);
        assert!(capture.handle.is_none() && render.handle.lock().unwrap().is_none());
        assert_eq!(finished.load(Ordering::Acquire), 2);
        eprintln!("Both audio workers joined in {:?}", start.elapsed());
        assert!(Instant::now() < deadline);
    }

    #[cfg(windows)]
    #[test]
    fn early_stop_is_latched_before_worker_startup() {
        let stop = Arc::new(AudioStop::default());
        stop.signal();
        assert!(stop.wait(0));
        assert!(stop.wait(0), "manual reset must remain signalled");
        assert!(
            start_audio_worker::<()>("cancelled audio", &stop, |_, _| panic!(
                "started after cancellation"
            ))
            .is_err()
        );
    }

    #[cfg(windows)]
    #[test]
    fn blocked_capture_render_and_startup_exit_within_one_deadline() {
        // Exercise the production OS waits with a timeout far beyond the budget.
        let blocked = |stop: &Arc<AudioStop>| {
            start_audio_worker("blocked audio", stop, |token, ready| {
                ready(Ok(()));
                assert!(token.wait(5_000));
                assert!(token.is_stopped());
            })
            .unwrap()
            .0
        };
        let stop = Arc::new(AudioStop::default());
        let mut capture = WasapiCaptureStream {
            handle: Some(blocked(&stop)),
            stop,
            mix_channels: 1,
            mix_sample_rate: 48000,
        };
        let render = WasapiRenderStream::open_headless(Arc::new(Mutex::new(PlaybackMatch::new())));
        *render.handle.lock().unwrap() = Some(blocked(&render.stop));
        let starting = Arc::new(AudioStop::default());
        let pending = starting.clone();
        let (entered, waiting) = std::sync::mpsc::channel();
        let opening = std::thread::spawn(move || {
            let result =
                start_audio_worker::<()>("blocked startup", &pending, move |token, _ready| {
                    entered.send(()).unwrap();
                    assert!(token.wait(5_000));
                });
            assert!(result.is_err());
        });
        waiting.recv_timeout(Duration::from_secs(2)).unwrap();
        let start = Instant::now();
        let deadline = start + Duration::from_millis(250);
        capture.signal_stop();
        render.signal_stop();
        starting.signal();
        capture.stop_before(deadline);
        render.stop_before(deadline);
        opening.join().unwrap();
        // Taking a JoinHandle alone would also succeed for a detached thread.
        for token in [&capture.stop, &render.stop, &starting] {
            assert_eq!(Arc::strong_count(token), 1);
        }
        eprintln!("Blocked audio workers exited in {:?}", start.elapsed());
        assert!(Instant::now() < deadline);
    }
}
