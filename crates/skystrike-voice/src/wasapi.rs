use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::VoiceError;
use crate::echo::PlaybackMatch;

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
    wake: Result<OwnedHandle, VoiceError>,
    #[cfg(windows)]
    started: AtomicBool,
}

impl Default for AudioStop {
    fn default() -> Self {
        Self {
            stopped: AtomicBool::new(false),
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
        // Anti-aliasing low-pass cutoff at 0.45 * dst_rate in source-sample units.
        let cutoff = 0.45 / ratio;
        let half_taps = ((ratio * 4.0).ceil() as isize).clamp(8, 24);
        let len_i = samples.len() as isize;
        let pi = std::f64::consts::PI;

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
                // Hamming window over [-half_taps, half_taps].
                let u = (dist / (half_taps as f64)).clamp(-1.0, 1.0);
                let win = 0.54 + 0.46 * (pi * u).cos();
                let w = sinc * win;
                acc += (samples[s_idx] as f64) * w;
                w_sum += w;
            }
            let val = if w_sum.abs() > 1e-9 {
                acc / w_sum
            } else {
                samples[(c_idx.clamp(0, len_i - 1)) as usize] as f64
            };
            out.push(val.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
        }
        return out;
    }

    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = (src_pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = src_pos - (idx as f64);
        let val = (samples[idx] as f64) * (1.0 - frac) + (samples[next] as f64) * frac;
        out.push(val.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
    }
    out
}

/// Phase-continuous anti-aliased streaming resampler for live WASAPI capture packets.
///
/// Preserves fractional sample position and FIR filter history across packet boundaries so
/// `48 kHz -> 16 kHz` (or `44.1 kHz -> 16 kHz`) microphone capture has zero clicks or aliasing.
#[cfg(any(windows, test))]
pub(crate) struct StreamingResampler {
    src_rate: u32,
    dst_rate: u32,
    half_taps: usize,
    buf: Vec<i16>,
    pos: f64,
}

#[cfg(any(windows, test))]
impl StreamingResampler {
    pub(crate) fn new(src_rate: u32, dst_rate: u32) -> Self {
        let ratio = (src_rate.max(1) as f64) / (dst_rate.max(1) as f64);
        let half_taps = if src_rate > dst_rate {
            ((ratio * 4.0).ceil() as usize).clamp(8, 24)
        } else {
            1
        };
        Self {
            src_rate: src_rate.max(1),
            dst_rate: dst_rate.max(1),
            half_taps,
            buf: vec![0i16; half_taps],
            pos: half_taps as f64,
        }
    }

    pub(crate) fn push(&mut self, samples: &[i16]) -> Vec<i16> {
        if samples.is_empty() {
            return Vec::new();
        }
        if self.src_rate == self.dst_rate {
            return samples.to_vec();
        }
        self.buf.extend_from_slice(samples);
        let ratio = (self.src_rate as f64) / (self.dst_rate as f64);
        let limit = (self.buf.len().saturating_sub(self.half_taps + 1)) as f64;
        if self.pos >= limit {
            return Vec::new();
        }
        let est = (((limit - self.pos) / ratio).ceil() as usize).saturating_add(2);
        let mut out = Vec::with_capacity(est);
        let pi = std::f64::consts::PI;

        if self.src_rate > self.dst_rate {
            let cutoff = 0.45 / ratio;
            let ht = self.half_taps as isize;
            while self.pos < limit {
                let c_idx = self.pos.floor() as isize;
                let mut acc = 0.0_f64;
                let mut w_sum = 0.0_f64;
                for k in -ht..=ht {
                    let s_idx = (c_idx + k) as usize;
                    let dist = (c_idx + k) as f64 - self.pos;
                    let x = dist * 2.0 * cutoff;
                    let sinc = if x.abs() < 1e-9 {
                        1.0
                    } else {
                        (pi * x).sin() / (pi * x)
                    };
                    let u = (dist / (self.half_taps as f64)).clamp(-1.0, 1.0);
                    let win = 0.54 + 0.46 * (pi * u).cos();
                    let w = sinc * win;
                    acc += (self.buf[s_idx] as f64) * w;
                    w_sum += w;
                }
                let val = if w_sum.abs() > 1e-9 {
                    acc / w_sum
                } else {
                    self.buf[c_idx as usize] as f64
                };
                out.push(val.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
                self.pos += ratio;
            }
        } else {
            while self.pos < limit {
                let idx = self.pos.floor() as usize;
                let frac = self.pos - (idx as f64);
                let val = (self.buf[idx] as f64) * (1.0 - frac) + (self.buf[idx + 1] as f64) * frac;
                out.push(val.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
                self.pos += ratio;
            }
        }

        let drop_count = (self.pos.floor() as usize).saturating_sub(self.half_taps);
        if drop_count > 0 && drop_count < self.buf.len() {
            self.buf.drain(..drop_count);
            self.pos -= drop_count as f64;
        }
        out
    }
}

/// Converts interleaved multi-channel IEEE-float32 samples down to mono PCM16.
///
/// For 2-channel headset/USB microphones where only one channel carries speech and the other
/// is silent (`< 1%` energy), preserves the active channel at full gain instead of attenuating
/// by `-6 dB`.
pub fn downmix_f32_to_mono_i16(interleaved: &[f32], channels: u16) -> Vec<i16> {
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames);
    if ch == 2 {
        let mut e0 = 0.0_f64;
        let mut e1 = 0.0_f64;
        for frame in interleaved.as_chunks::<2>().0 {
            e0 += f64::from(frame[0]) * f64::from(frame[0]);
            e1 += f64::from(frame[1]) * f64::from(frame[1]);
        }
        if e0 > 1e-10 && e1 < e0 * 0.01 {
            for frame in interleaved.as_chunks::<2>().0 {
                out.push((frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
            return out;
        }
        if e1 > 1e-10 && e0 < e1 * 0.01 {
            for frame in interleaved.as_chunks::<2>().0 {
                out.push((frame[1].clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
            return out;
        }
    }
    let inv = 1.0 / (ch as f32);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        let mono = (sum * inv).clamp(-1.0, 1.0);
        out.push((mono * 32767.0).round() as i16);
    }
    out
}

/// Converts interleaved multi-channel PCM16 samples down to mono PCM16.
pub fn downmix_i16_to_mono_i16(interleaved: &[i16], channels: u16) -> Vec<i16> {
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return Vec::new();
    }
    if ch == 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames);
    if ch == 2 {
        let mut e0 = 0_u128;
        let mut e1 = 0_u128;
        for frame in interleaved.as_chunks::<2>().0 {
            e0 += (i64::from(frame[0]) * i64::from(frame[0])) as u128;
            e1 += (i64::from(frame[1]) * i64::from(frame[1])) as u128;
        }
        if e0 > 0 && e1 * 100 < e0 {
            for frame in interleaved.as_chunks::<2>().0 {
                out.push(frame[0]);
            }
            return out;
        }
        if e1 > 0 && e0 * 100 < e1 {
            for frame in interleaved.as_chunks::<2>().0 {
                out.push(frame[1]);
            }
            return out;
        }
    }
    for frame in interleaved.chunks_exact(ch) {
        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
        out.push((sum / (ch as i32)).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
    out
}

/// Converts interleaved multi-channel signed 32-bit integer PCM samples down to mono PCM16.
#[cfg(windows)]
fn downmix_i32_to_mono_i16(interleaved: &[i32], channels: u16) -> Vec<i16> {
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(ch) {
        let sum: i64 = frame.iter().map(|&s| i64::from(s)).sum();
        let avg = sum / (ch as i64);
        out.push((avg >> 16).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16);
    }
    out
}

/// Converts interleaved multi-channel packed 24-bit signed little-endian PCM bytes to mono PCM16.
#[cfg(windows)]
fn downmix_i24_to_mono_i16(bytes: &[u8], channels: u16) -> Vec<i16> {
    let ch = (channels as usize).max(1);
    let stride = ch * 3;
    if bytes.len() < stride {
        return Vec::new();
    }
    let frames = bytes.len() / stride;
    let mut out = Vec::with_capacity(frames);
    for frame in bytes.chunks_exact(stride) {
        let mut sum: i64 = 0;
        for sample in frame.as_chunks::<3>().0 {
            let v = i32::from_le_bytes([0, sample[0], sample[1], sample[2]]) >> 8;
            sum += i64::from(v);
        }
        let avg = sum / (ch as i64);
        out.push((avg >> 8).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16);
    }
    out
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
        Ok(vec![
            AudioEndpointInfo {
                id: "mock-mic-0".into(),
                name: "Default Microphone".into(),
                is_capture: true,
                is_default: true,
            },
            AudioEndpointInfo {
                id: "mock-spk-0".into(),
                name: "Default Playback".into(),
                is_capture: false,
                is_default: true,
            },
        ])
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

                        'capture: while !stop_worker.is_stopped() {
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
                                if num_frames > 0 {
                                    let is_silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32))
                                        != 0
                                        || data_ptr.is_null();
                                    let mono_mix = if is_silent {
                                        vec![0i16; num_frames as usize]
                                    } else {
                                        let total_samples =
                                            (num_frames as usize) * (mix_ch as usize);
                                        match sample_fmt {
                                            WasapiSampleFormat::Float32 => {
                                                let floats = std::slice::from_raw_parts(
                                                    data_ptr as *const f32,
                                                    total_samples,
                                                );
                                                downmix_f32_to_mono_i16(floats, mix_ch)
                                            }
                                            WasapiSampleFormat::Pcm16 => {
                                                let pcm = std::slice::from_raw_parts(
                                                    data_ptr as *const i16,
                                                    total_samples,
                                                );
                                                downmix_i16_to_mono_i16(pcm, mix_ch)
                                            }
                                            WasapiSampleFormat::Pcm24 => {
                                                let bytes = std::slice::from_raw_parts(
                                                    data_ptr as *const u8,
                                                    total_samples * 3,
                                                );
                                                downmix_i24_to_mono_i16(bytes, mix_ch)
                                            }
                                            WasapiSampleFormat::Pcm32 => {
                                                let pcm = std::slice::from_raw_parts(
                                                    data_ptr as *const i32,
                                                    total_samples,
                                                );
                                                downmix_i32_to_mono_i16(pcm, mix_ch)
                                            }
                                        }
                                    };
                                    let mono_16k = resampler.push(&mono_mix);
                                    if !mono_16k.is_empty() && tx.send(mono_16k).is_err() {
                                        let _ = capture.ReleaseBuffer(num_frames);
                                        let _ = client.Stop();
                                        return;
                                    }
                                }
                                if capture.ReleaseBuffer(num_frames).is_err() {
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
            let _ = (tx, endpoint);
            Ok(Self {
                stop,
                handle: None,
                mix_sample_rate: 48_000,
                mix_channels: 1,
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

/// Shared playback queue & barge-in flush state for [`WasapiRenderStream`].
#[derive(Debug, Default)]
struct RenderQueueState {
    /// Resampled mono PCM16 samples ready at the Windows render mix sample rate.
    samples: VecDeque<i16>,
    generation: u64,
    #[cfg(all(windows, test))]
    reset_generation: u64,
    submitted: u64,
    completions: VecDeque<(u64, std::sync::mpsc::Sender<()>)>,
}

impl RenderQueueState {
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
                                let to_write: Vec<i16> = q.samples.drain(..count).collect();
                                if !to_write.is_empty() {
                                    let nframes = to_write.len() as u32;
                                    // Reserve this range before dropping the lock. Only
                                    // a subsequent successful padding poll can acknowledge it.
                                    q.submitted += u64::from(nframes);
                                    drop(q);
                                    if let Ok(dst_ptr) = render.GetBuffer(nframes) {
                                        let ch = mix_ch as usize;
                                        match sample_fmt {
                                            WasapiSampleFormat::Float32 => {
                                                let out = std::slice::from_raw_parts_mut(
                                                    dst_ptr as *mut f32,
                                                    to_write.len() * ch,
                                                );
                                                for (frame, &s) in
                                                    out.chunks_exact_mut(ch).zip(to_write.iter())
                                                {
                                                    frame.fill((s as f32) / 32768.0);
                                                }
                                            }
                                            WasapiSampleFormat::Pcm16 => {
                                                let out = std::slice::from_raw_parts_mut(
                                                    dst_ptr as *mut i16,
                                                    to_write.len() * ch,
                                                );
                                                for (frame, &s) in
                                                    out.chunks_exact_mut(ch).zip(to_write.iter())
                                                {
                                                    frame.fill(s);
                                                }
                                            }
                                            WasapiSampleFormat::Pcm24 => {
                                                let out = std::slice::from_raw_parts_mut(
                                                    dst_ptr,
                                                    to_write.len() * ch * 3,
                                                );
                                                for (frame, &s) in out
                                                    .chunks_exact_mut(ch * 3)
                                                    .zip(to_write.iter())
                                                {
                                                    let bytes = (i32::from(s) << 8).to_le_bytes();
                                                    for sample in frame.as_chunks_mut::<3>().0 {
                                                        sample.copy_from_slice(&bytes[..3]);
                                                    }
                                                }
                                            }
                                            WasapiSampleFormat::Pcm32 => {
                                                let out = std::slice::from_raw_parts_mut(
                                                    dst_ptr as *mut i32,
                                                    to_write.len() * ch,
                                                );
                                                for (frame, &s) in
                                                    out.chunks_exact_mut(ch).zip(to_write.iter())
                                                {
                                                    frame.fill(i32::from(s) << 16);
                                                }
                                            }
                                        }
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
                                    break;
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
            Ok(Self {
                stop,
                handle: Mutex::new(None),
                queue,
                playback_match,
                mix_sample_rate: 48_000,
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
        let pcm_24k = resample_mono_i16(samples, sample_rate_hz, 24_000);
        let resampled_mix = resample_mono_i16(samples, sample_rate_hz, self.mix_sample_rate);
        let mut q = self.queue.lock().ok()?;
        if self.stop.is_stopped() || q.generation != generation {
            return None;
        }
        q.samples.extend(resampled_mix);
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
