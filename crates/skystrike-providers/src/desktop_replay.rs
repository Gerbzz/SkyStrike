//! Short-lived, same-route native tool context for the next observation of
//! one desktop turn. Never serialize it into settings, transcripts or logs.
use crate::{
    ProviderError,
    native_tools::{AssistantTurn, NativeToolCodec, ProviderWireDialect as Dialect},
    router::ProviderRoute,
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

struct Prior {
    route: ProviderRoute,
    base: Option<String>,
    model: String,
    dialect: Dialect,
    exchanges: std::collections::VecDeque<Vec<Value>>,
    consumed: bool,
    count: u32,
}

#[derive(Default, Clone)]
pub struct DesktopReplay(Arc<Mutex<Option<Prior>>>);
impl DesktopReplay {
    pub fn request_bytes(&self) -> usize {
        self.0
            .lock()
            .ok()
            .and_then(|s| {
                s.as_ref()
                    .and_then(|p| serde_json::to_vec(&p.exchanges).ok())
            })
            .map_or(0, |v| v.len() + 160)
    }
    pub(crate) fn remember(
        &self,
        route: ProviderRoute,
        base: Option<&str>,
        model: &str,
        dialect: Dialect,
        turn: &AssistantTurn,
        count: u32,
    ) -> Result<(), ProviderError> {
        if turn.calls.is_empty() || turn.calls.len() > 16 {
            return Ok(());
        }
        let mut messages = NativeToolCodec::encode_assistant_replay(dialect, turn, false)?;
        // An accepted tool call is not proof that dispatch or verification succeeded.
        let results=turn.calls.iter().map(|c|(c.clone(),json!({"status":"unverified","instruction":"Use the new observation and controller ledger to check the result."}))).collect::<Vec<_>>();
        messages.extend(NativeToolCodec::encode_tool_results(dialect, &results));
        if let Ok(mut slot) = self.0.lock() {
            let mut exchanges = slot
                .take()
                .filter(|p| {
                    p.consumed
                        && count >= p.count
                        && (p.route, p.base.as_deref(), p.model.as_str(), p.dialect)
                            == (route, base, model, dialect)
                })
                .map(|p| p.exchanges)
                .unwrap_or_default();
            exchanges.push_back(messages);
            while exchanges.len() > 8
                || serde_json::to_vec(&exchanges).map_or(true, |v| v.len() > 24 * 1024)
            {
                if exchanges.pop_front().is_none() {
                    return Ok(());
                }
            }
            if !exchanges.is_empty() {
                *slot = Some(Prior {
                    route,
                    base: base.map(String::from),
                    model: model.into(),
                    dialect,
                    exchanges,
                    consumed: false,
                    count,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn apply(
        &self,
        route: ProviderRoute,
        base: Option<&str>,
        model: &str,
        dialect: Dialect,
        body: &mut Value,
        count: u32,
    ) -> usize {
        let Ok(mut slot) = self.0.lock() else {
            return 0;
        };
        let Some(prior) = slot.as_mut() else {
            return 0;
        };
        if prior.consumed {
            return 0;
        }
        if count < prior.count
            || (route, base, model, dialect)
                != (
                    prior.route,
                    prior.base.as_deref(),
                    prior.model.as_str(),
                    prior.dialect,
                )
        {
            *slot = None;
            return 0;
        }
        let key = match dialect {
            Dialect::OpenAiResponses => "input",
            Dialect::Gemini => "contents",
            _ => "messages",
        };
        let Some(messages) = body.get_mut(key).and_then(Value::as_array_mut) else {
            return 0;
        };
        let Some(mut current) = messages.pop() else {
            return 0;
        };
        let intro = format!(
            "Previous desktop step for this same request. Controller action count since that observation: {}. Check the fresh observation for outcomes.",
            count.saturating_sub(prior.count)
        );
        let mut previous = prior
            .exchanges
            .iter()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        let size = serde_json::to_vec(&previous)
            .map(|v| v.len())
            .unwrap_or_default()
            + intro.len();
        // Gemini and Anthropic require tool results immediately before the next
        // text/image parts in a single user message.
        if matches!(dialect, Dialect::Gemini | Dialect::Anthropic) {
            let field = if dialect == Dialect::Gemini {
                "parts"
            } else {
                "content"
            };
            if let Some(mut results) = previous.pop() {
                if let (Some(dst), Some(src)) =
                    (results[field].as_array_mut(), current[field].as_array_mut())
                {
                    dst.append(src);
                    current = results;
                } else {
                    messages.push(current);
                    return 0;
                }
            }
        }
        messages.push(if dialect == Dialect::Gemini {
            json!({"role":"user","parts":[{"text":intro}]})
        } else {
            json!({"role":"user","content":intro})
        });
        messages.append(&mut previous);
        prior.consumed = true;
        messages.push(current);
        size
    }
}

#[test]
fn replay_preserves_native_signatures_and_is_consumed_once_on_exact_route() {
    for (dialect, payload, token) in [
        (
            Dialect::OpenAiResponses,
            json!({"status":"completed","output":[{"type":"reasoning","encrypted_content":"opaque-test"},{"type":"function_call","name":"wait","call_id":"a","arguments":"{}"}]}),
            "opaque-test",
        ),
        (
            Dialect::OpenAiChat,
            json!({"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"id":"a","function":{"name":"wait","arguments":"{}"},"extra_content":{"fixture":"extra-test"}}]}}]}),
            "extra-test",
        ),
        (
            Dialect::Anthropic,
            json!({"stop_reason":"tool_use","content":[{"type":"thinking","thinking":"fixture","signature":"signed-test"},{"type":"tool_use","id":"a","name":"wait","input":{}}]}),
            "signed-test",
        ),
        (
            Dialect::Gemini,
            json!({"candidates":[{"finishReason":"STOP","content":{"parts":[{"thoughtSignature":"part-test","functionCall":{"name":"wait","args":{}}}]}}]}),
            "part-test",
        ),
        (
            Dialect::DeepSeek,
            json!({"choices":[{"finish_reason":"tool_calls","message":{"reasoning_content":"test-field","tool_calls":[{"id":"a","function":{"name":"wait","arguments":"{}"}}]}}]}),
            "test-field",
        ),
    ] {
        let route = ProviderRoute::LmStudio;
        let turn = NativeToolCodec::decode_response(dialect, &payload).unwrap();
        let replay = DesktopReplay::default();
        let mut body = json!({"input":[{"role":"user","content":"check"}],"messages":[{"role":"user","content":[]}],"contents":[{"role":"user","parts":[]}]});
        replay
            .remember(route, None, "fixture", dialect, &turn, 0)
            .unwrap();
        assert_eq!(
            replay.apply(route, Some("another"), "fixture", dialect, &mut body, 0),
            0
        );
        assert!(!body.to_string().contains(token));
        replay
            .remember(route, None, "fixture", dialect, &turn, 0)
            .unwrap();
        assert!(replay.apply(route, None, "fixture", dialect, &mut body, 1) > 0);
        assert!(body.to_string().contains(token) && body.to_string().contains("unverified"));
        assert_eq!(
            replay.apply(route, None, "fixture", dialect, &mut body, 1),
            0
        );
        replay
            .remember(route, None, "fixture", dialect, &turn, 1)
            .unwrap();
        let mut next = json!({"input":[{"role":"user","content":"fresh"}],"messages":[{"role":"user","content":[]}],"contents":[{"role":"user","parts":[]}]});
        assert!(replay.apply(route, None, "fixture", dialect, &mut next, 2) > 0);
        assert!(next.to_string().matches(token).count() >= 2);
        replay
            .remember(route, None, "fixture", dialect, &turn, 2)
            .unwrap();
        assert_eq!(
            replay.apply(route, None, "switched", dialect, &mut next, 2),
            0
        );
        assert_eq!(replay.request_bytes(), 0);
    }
}
