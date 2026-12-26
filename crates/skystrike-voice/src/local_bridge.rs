use serde::{Deserialize, Serialize};
use skyproto::shm::ShmRingBuffer;
use skyproto::transport::HttpKeepAlivePool;

use crate::VoiceError;
use crate::packetizer::encode_wav_pcm16;

/// Detected local GPU compute capability for Whisper/Parakeet/VLM acceleration (RTX 4060 target).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalGpuAdapter {
    pub name: String,
    pub dedicated_vram_mb: u64,
    pub backend: String,
}

/// Discovers active local GPU adapters via DXGI (`RTX 4060` CUDA/DirectML/Vulkan readiness).
pub fn detect_local_gpu_adapters() -> Vec<LocalGpuAdapter> {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        let mut out = Vec::new();
        unsafe {
            if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
                let mut idx = 0u32;
                while let Ok(adapter) = factory.EnumAdapters1(idx) {
                    if let Ok(desc) = adapter.GetDesc1() {
                        let name_len = desc
                            .Description
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(desc.Description.len());
                        let name = String::from_utf16_lossy(&desc.Description[..name_len]);
                        let vram_mb = (desc.DedicatedVideoMemory as u64) / (1024 * 1024);
                        if vram_mb > 0 {
                            let backend = if name.to_ascii_lowercase().contains("nvidia") {
                                "CUDA / DirectML"
                            } else {
                                "DirectML / Vulkan"
                            };
                            out.push(LocalGpuAdapter {
                                name,
                                dedicated_vram_mb: vram_mb,
                                backend: backend.into(),
                            });
                        }
                    }
                    idx += 1;
                }
            }
        }
        out
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Local RTX 4060 GPU / HTTP Whisper + SHM ring bridge.
pub struct LocalSpeechBridge {
    whisper_endpoint: String,
    pool: HttpKeepAlivePool,
    shm_audio: Option<ShmRingBuffer>,
}

impl LocalSpeechBridge {
    pub fn new(whisper_endpoint: impl Into<String>, shm_name: Option<&str>) -> Self {
        let shm_audio = shm_name.and_then(|n| ShmRingBuffer::create(n, 256 * 1024).ok());
        Self {
            whisper_endpoint: whisper_endpoint.into(),
            pool: HttpKeepAlivePool::new(),
            shm_audio,
        }
    }

    pub fn whisper_endpoint(&self) -> &str {
        &self.whisper_endpoint
    }

    /// Writes raw mono PCM16 bytes directly into the local SHM ring buffer (0 HTTP/WAV overhead)
    /// when a co-located CUDA/DirectML STT worker is attached.
    pub fn push_shm_pcm16(&self, samples: &[i16]) -> Result<bool, VoiceError> {
        let Some(ref shm) = self.shm_audio else {
            return Ok(false);
        };
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        shm.try_push(&bytes)
            .map_err(|e| VoiceError::Bridge(e.to_string()))
    }

    /// Transcribes `samples` (`16 kHz` mono PCM16) against the local GPU Whisper HTTP server.
    pub async fn transcribe_http(
        &self,
        samples: &[i16],
        sample_rate_hz: u32,
        language_hint: Option<&str>,
    ) -> Result<String, VoiceError> {
        let wav = encode_wav_pcm16(samples, sample_rate_hz);
        let client = self
            .pool
            .client_for(&self.whisper_endpoint)
            .await
            .map_err(|e| VoiceError::Bridge(e.to_string()))?;

        let part = reqwest::multipart::Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| VoiceError::Bridge(e.to_string()))?;
        let mut form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("response_format", "json");
        if let Some(lang) = language_hint {
            form = form.text("language", lang.to_string());
        }

        let resp = client
            .post(&self.whisper_endpoint)
            .multipart(form)
            .send()
            .await
            .map_err(|e| VoiceError::Bridge(format!("local whisper POST failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| VoiceError::Bridge(format!("local whisper JSON decode: {e}")))?;
        if !status.is_success() {
            return Err(VoiceError::Bridge(format!(
                "local whisper HTTP {status}: {body}"
            )));
        }
        Ok(body
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim()
            .to_string())
    }
}

/// Persistent HTTP keep-alive bridge for local Ollama / LM Studio / vLLM inference (`300 s` read timeout).
pub struct LocalLlmBridge {
    base_url: String,
    pool: HttpKeepAlivePool,
}

impl LocalLlmBridge {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            pool: HttpKeepAlivePool::new(),
        }
    }

    /// Queries `/v1/models` on Ollama / LM Studio / vLLM to list loaded local models.
    pub async fn list_models(&self) -> Result<Vec<String>, VoiceError> {
        let url = format!("{}/v1/models", self.base_url);
        let client = self
            .pool
            .client_for(&url)
            .await
            .map_err(|e| VoiceError::Bridge(e.to_string()))?;
        let resp = client
            .get(&url)
            .send()
            .await
            .map_err(|e| VoiceError::Bridge(format!("local LLM models query failed: {e}")))?;
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| VoiceError::Bridge(format!("local LLM models JSON failed: {e}")))?;
        let ids = body
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(|id| id.as_str()).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_speech_bridge_pushes_pcm16_frames() {
        let shm_name = format!("Local\\SkyStrikeSpeechBridgeTest-{}", std::process::id());
        let bridge = LocalSpeechBridge::new("http://127.0.0.1:8080/inference", Some(&shm_name));
        assert!(bridge.push_shm_pcm16(&[100i16; 320]).unwrap());
    }
}
