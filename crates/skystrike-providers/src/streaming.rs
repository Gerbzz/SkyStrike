use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use skyproto::transport::HttpKeepAlivePool;
use tokio_tungstenite::tungstenite::Message;

use crate::ProviderError;
use crate::router::{ProviderRoute, redact_provider_text};

/// Builds the OpenAI Realtime WebSocket session update payload (`24 kHz` PCM16 + server VAD).
pub fn openai_realtime_session_config(instructions: &str, voice: &str) -> Value {
    json!({
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "instructions": instructions,
            "voice": voice,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": {
                "type": "server_vad",
                "silence_duration_ms": 270,
                "prefix_padding_ms": 200
            }
        }
    })
}

/// Builds a Gemini Live `BidiGenerateContent` setup message (`16 kHz` in / `24 kHz` out,
/// native `START_OF_ACTIVITY_INTERRUPTS` barge-in).
pub fn gemini_live_setup_payload(model: &str, system_instruction: &str) -> Value {
    json!({
        "setup": {
            "model": format!("models/{model}"),
            "generationConfig": {
                "responseModalities": ["AUDIO", "TEXT"],
                "speechConfig": {
                    "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": "Aoede" } }
                }
            },
            "realtimeInputConfig": {
                "automaticActivityDetection": {
                    "disabled": false,
                    "silenceDurationMs": 260
                },
                "activityHandling": "START_OF_ACTIVITY_INTERRUPTS"
            },
            "systemInstruction": {
                "parts": [{ "text": system_instruction }]
            }
        }
    })
}

/// Encodes a 20 ms `16 kHz` PCM16 audio chunk for Gemini Live `realtimeInput`.
pub fn gemini_live_audio_chunk(pcm16_le: &[u8]) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD.encode(pcm16_le);
    json!({
        "realtimeInput": {
            "mediaChunks": [{
                "mimeType": "audio/pcm;rate=16000",
                "data": b64
            }]
        }
    })
}

/// Unified streaming provider client sharing a persistent `120 s` [`HttpKeepAlivePool`] with
/// TLS `warm()` pre-warming and `finish_later()` SSE drain.
#[derive(Clone)]
pub struct StreamingProviderClient {
    pool: HttpKeepAlivePool,
}

impl Default for StreamingProviderClient {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingProviderClient {
    pub fn new() -> Self {
        Self {
            pool: HttpKeepAlivePool::new(),
        }
    }

    pub async fn prewarm_route(&self, route: ProviderRoute) -> bool {
        self.pool.warm(route.default_base_url()).await
    }

    /// Streams an OpenAI-compatible or Anthropic SSE completion, invoking `on_delta` on each
    /// streamed token chunk and calling `HttpKeepAlivePool::finish_later()` so warm TLS sockets
    /// return cleanly to the `120 s` pool.
    pub async fn stream_sse_completion<F>(
        &self,
        route: ProviderRoute,
        api_key: Option<&str>,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
        mut on_delta: F,
    ) -> Result<String, ProviderError>
    where
        F: FnMut(&str),
    {
        let base = route.default_base_url().trim_end_matches('/');
        let is_anthropic = route == ProviderRoute::Anthropic;
        let url = if is_anthropic {
            format!("{base}/messages")
        } else {
            format!("{base}/chat/completions")
        };

        let body = if is_anthropic {
            json!({
                "model": model,
                "max_tokens": 1024,
                "stream": true,
                "system": [{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": { "type": "ephemeral" }
                }],
                "messages": [{ "role": "user", "content": user_prompt }]
            })
        } else {
            json!({
                "model": model,
                "stream": true,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            })
        };

        let client = self
            .pool
            .client_for(&url)
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        let mut req = client.post(&url).json(&body);
        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
            if is_anthropic {
                req = req
                    .header("x-api-key", key)
                    .header("anthropic-version", "2023-06-01");
            } else {
                req = req.bearer_auth(key);
            }
        }

        let mut resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(ProviderError::Transport(format!(
                "HTTP {status}: {}",
                redact_provider_text(&text)
            )));
        }

        let mut full_text = String::new();
        let mut line_buf = String::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?
        {
            line_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim().to_string();
                line_buf.drain(..=nl);
                if let Some(data) = line.strip_prefix("data:") {
                    let payload = data.trim();
                    if payload == "[DONE]" {
                        HttpKeepAlivePool::finish_later(resp);
                        return Ok(full_text);
                    }
                    if let Some(delta) = extract_sse_text_delta(payload) {
                        on_delta(&delta);
                        full_text.push_str(&delta);
                    }
                }
            }
        }

        HttpKeepAlivePool::finish_later(resp);
        Ok(full_text)
    }

    /// Connects a full-duplex WebSocket session to OpenAI Realtime or Gemini Live and sends setup.
    pub async fn connect_realtime_ws(
        ws_url: &str,
        bearer_token: Option<&str>,
        setup_message: &Value,
    ) -> Result<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        ProviderError,
    > {
        skyproto::transport::ensure_crypto_provider();
        let _ = bearer_token;
        let (mut ws, _) = tokio_tungstenite::connect_async(ws_url)
            .await
            .map_err(|e| ProviderError::Transport(redact_provider_text(&e.to_string())))?;
        let text = serde_json::to_string(setup_message)
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        ws.send(Message::Text(text.into()))
            .await
            .map_err(|e| ProviderError::Transport(e.to_string()))?;
        let _ = ws.flush().await;
        let _ = StreamExt::size_hint(&ws);
        Ok(ws)
    }
}

/// Extracts streamed text deltas from OpenAI Chat Completions, Responses, or Anthropic SSE JSON.
pub fn extract_sse_text_delta(json_payload: &str) -> Option<String> {
    let val: Value = serde_json::from_str(json_payload).ok()?;
    if let Some(content) = val
        .pointer("/choices/0/delta/content")
        .and_then(|v| v.as_str())
    {
        return Some(content.to_string());
    }
    if let Some(text) = val.pointer("/delta/text").and_then(|v| v.as_str()) {
        return Some(text.to_string());
    }
    if val.get("type").and_then(|v| v.as_str()) == Some("response.output_text.delta")
        && let Some(delta) = val.get("delta").and_then(|v| v.as_str())
    {
        return Some(delta.to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_and_anthropic_sse_deltas() {
        let oa = r#"{"choices":[{"delta":{"content":"click #4\n"}}]}"#;
        assert_eq!(extract_sse_text_delta(oa).as_deref(), Some("click #4\n"));

        let ant =
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"done \"ok\""}}"#;
        assert_eq!(extract_sse_text_delta(ant).as_deref(), Some("done \"ok\""));

        let setup = gemini_live_setup_payload("gemini-3.8-live", "Be fast.");
        assert_eq!(
            setup["setup"]["realtimeInputConfig"]["activityHandling"],
            "START_OF_ACTIVITY_INTERRUPTS"
        );
    }
}
