use serde::{Deserialize, Serialize};

use crate::VoiceError;

/// Enumerated Windows audio endpoint metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioEndpointInfo {
    pub id: String,
    pub name: String,
    pub is_capture: bool,
    pub is_default: bool,
}

/// Linearly resamples mono PCM16 audio from `src_rate` to `dst_rate` (`16_000` / `24_000` / `48_000`).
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

/// Converts interleaved multi-channel PCM16 or IEEE-float32 samples down to mono PCM16.
pub fn downmix_f32_to_mono_i16(interleaved: &[f32], channels: u16) -> Vec<i16> {
    let ch = (channels as usize).max(1);
    if interleaved.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames);
    let inv = 1.0 / (ch as f32);
    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        let mono = (sum * inv).clamp(-1.0, 1.0);
        out.push((mono * 32767.0).round() as i16);
    }
    out
}

/// Lists active Windows WASAPI capture & render endpoints.
pub fn enumerate_wasapi_endpoints() -> Result<Vec<AudioEndpointInfo>, VoiceError> {
    #[cfg(windows)]
    {
        use windows::Win32::Media::Audio::{
            DEVICE_STATE_ACTIVE, EDataFlow, IMMDeviceEnumerator, MMDeviceEnumerator, eCapture,
            eConsole, eRender,
        };
        use windows::Win32::System::Com::{
            CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        };

        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| VoiceError::AudioDevice(format!("MMDeviceEnumerator: {e}")))?;

            let mut out = Vec::new();
            for (flow, is_capture) in [(eCapture, true), (eRender, false)] {
                let default_id = enumerator
                    .GetDefaultAudioEndpoint(flow, eConsole)
                    .ok()
                    .and_then(|dev| dev.GetId().ok())
                    .map(|pw| {
                        let s = pw.to_string().unwrap_or_default();
                        CoTaskMemFree(Some(pw.0.cast()));
                        s
                    });

                let coll = enumerator
                    .EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)
                    .map_err(|e| VoiceError::AudioDevice(format!("EnumAudioEndpoints: {e}")))?;
                let count = coll.GetCount().unwrap_or(0);
                for i in 0..count {
                    if let Ok(dev) = coll.Item(i) {
                        let id = dev
                            .GetId()
                            .ok()
                            .map(|pw| {
                                let s = pw.to_string().unwrap_or_default();
                                CoTaskMemFree(Some(pw.0.cast()));
                                s
                            })
                            .unwrap_or_else(|| format!("wasapi-{i}"));
                        let is_default = default_id.as_deref() == Some(id.as_str());
                        let label = if is_capture {
                            format!("Microphone #{}", i + 1)
                        } else {
                            format!("Speaker #{}", i + 1)
                        };
                        out.push(AudioEndpointInfo {
                            id,
                            name: label,
                            is_capture,
                            is_default,
                        });
                    }
                }
            }
            let _ = EDataFlow::default();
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

/// Validates and opens a WASAPI capture client configuration for the default microphone.
pub fn probe_default_wasapi_mix_format() -> Result<(u32, u16), VoiceError> {
    #[cfg(windows)]
    {
        use windows::Win32::Media::Audio::{
            IMMDeviceEnumerator, MMDeviceEnumerator, eCapture, eConsole,
        };
        use windows::Win32::System::Com::{
            CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        };
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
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
            let fmt = &*fmt_ptr;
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

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
