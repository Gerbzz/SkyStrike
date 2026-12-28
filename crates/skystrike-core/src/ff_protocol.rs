//! Freefall client <-> brain wire protocol (v1) ported into `skystrike-core`.
//!
//! Combines the Swift app contract (`app/Sources/FreefallCore/Protocol.swift`)
//! and the Rust brain/wire decoder (`clients/protocol/src/brain.rs` and
//! shared constants from `clients/protocol/src/lib.rs`).
//!
//! Uses only `std`, `serde`, and `thiserror` (zero `unsafe`, no `serde_json`
//! dependency). A self-contained RFC 8259 JSON value, parser, formatter, and
//! `serde::Serializer`/`Deserializer` bridge power [`Envelope`],
//! [`ClientEvent::decode`], [`Incoming::parse`], [`BrainEvent::parse`], and
//! [`encode_brain`], preserving `#[serde(deny_unknown_fields)]` and exact wire
//! schemas across every payload type.

use std::collections::BTreeMap;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::{self, DeserializeOwned, IntoDeserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{
    SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Shared endpoints, event names, and capabilities
// ---------------------------------------------------------------------------

/// Default WebSocket endpoint path for the local brain.
pub const SESSION_PATH: &str = "/v1/session";

/// Default local WebSocket URL for the brain session endpoint.
pub const DEFAULT_BRAIN_URL: &str = "ws://127.0.0.1:8765/v1/session";

/// Capabilities advertised by the cross-platform Rust skeleton client.
pub const CAPABILITIES: [&str; 2] = ["ax.query", "ax.elements"];

/// Supported platform names in `session.create`.
pub const PLATFORMS: [&str; 3] = ["macos", "windows", "linux"];

/// Wire event names shared between client and brain (protocol v1).
pub mod ev {
    // client -> brain
    pub const SESSION_CREATE: &str = "session.create";
    pub const INPUT_TEXT_APPEND: &str = "input.text.append";
    pub const INPUT_AUDIO_END: &str = "input.audio.end";
    pub const COMMAND_RESULTS: &str = "computer.command.results";
    pub const INPUT_NACK: &str = "computer.input.nack";
    pub const TASK_ACTIVATE: &str = "task.activate";
    pub const TASK_DISMISS: &str = "task.dismiss";
    pub const TASK_FINISH: &str = "task.finish";
    pub const CONFIRM_REPLY: &str = "confirm.reply";
    /// The answer to `drive.request`.
    pub const DRIVE_REPLY: &str = "drive.reply";
    pub const CLIENT_STATE: &str = "client.state";
    pub const FRAME_META: &str = "media.frame.meta";
    pub const LIVE_START: &str = "live.start";
    pub const LIVE_STOP: &str = "live.stop";
    pub const AX_RESULT: &str = "ax.result";
    pub const AX_ELEMENTS: &str = "ax.elements";
    /// The user's local memory as short planner context (`""` = none).
    pub const MEMORY_SET: &str = "memory.set";
    pub const ROUTINES_SET: &str = "routines.set";
    /// Type an answer into the focused field (safety gate and mode apply).
    pub const ANSWER_INSERT: &str = "answer.insert";
    /// The user cleared, dismissed, or paused drawings, or one moved.
    pub const DRAW_EVENT: &str = "draw.event";

    // brain -> client
    pub const SESSION_CREATED: &str = "session.created";
    pub const LABEL_UPDATED: &str = "computer.label.updated";
    pub const COMMANDS: &str = "computer.commands";
    pub const SAFETY_STARTED: &str = "computer.safety.started";
    pub const SAFETY_FINISHED: &str = "computer.safety.finished";
    pub const CONFIRM_REQUEST: &str = "confirm.request";
    /// Background: may this one task run in Drive? A timeout is a no.
    pub const DRIVE_REQUEST: &str = "drive.request";
    /// The brain heard a spoken or typed answer: close the card.
    pub const DRIVE_ANSWERED: &str = "drive.answered";
    /// A task's Drive grant started (`active: true`) or ended (`active: false`).
    pub const DRIVE_TASK: &str = "drive.task";
    pub const INK_DRAW: &str = "ink.draw";
    pub const SAY: &str = "say";
    /// Partial words of a streaming `say` line (sent with `say.stream`).
    pub const SAY_PARTIAL: &str = "say.partial";
    pub const TASK_UPDATED: &str = "task.updated";
    pub const CLOCK_REPORT: &str = "clock.report";
    /// One model request completed, for the activity log (`activity.log`).
    pub const MODEL_CALL: &str = "model.call";
    pub const ERROR: &str = "error";
    pub const LIVE_STATE: &str = "live.state";
    pub const LIVE_TRANSCRIPT: &str = "live.transcript";
    pub const LIVE_ACTIVITY: &str = "live.activity";
    pub const AX_QUERY: &str = "ax.query";
}

/// All 20 client-to-brain event names.
pub const CLIENT_TO_BRAIN: [&str; 20] = [
    ev::SESSION_CREATE,
    ev::INPUT_TEXT_APPEND,
    ev::INPUT_AUDIO_END,
    ev::COMMAND_RESULTS,
    ev::INPUT_NACK,
    ev::TASK_ACTIVATE,
    ev::TASK_DISMISS,
    ev::TASK_FINISH,
    ev::CONFIRM_REPLY,
    ev::DRIVE_REPLY,
    ev::CLIENT_STATE,
    ev::FRAME_META,
    ev::LIVE_START,
    ev::LIVE_STOP,
    ev::AX_RESULT,
    ev::AX_ELEMENTS,
    ev::MEMORY_SET,
    ev::ROUTINES_SET,
    ev::ANSWER_INSERT,
    ev::DRAW_EVENT,
];

/// All 20 brain-to-client event names.
pub const BRAIN_TO_CLIENT: [&str; 20] = [
    ev::SESSION_CREATED,
    ev::LABEL_UPDATED,
    ev::COMMANDS,
    ev::SAFETY_STARTED,
    ev::SAFETY_FINISHED,
    ev::CONFIRM_REQUEST,
    ev::DRIVE_REQUEST,
    ev::DRIVE_ANSWERED,
    ev::DRIVE_TASK,
    ev::INK_DRAW,
    ev::SAY,
    ev::SAY_PARTIAL,
    ev::TASK_UPDATED,
    ev::CLOCK_REPORT,
    ev::MODEL_CALL,
    ev::ERROR,
    ev::LIVE_STATE,
    ev::LIVE_TRANSCRIPT,
    ev::LIVE_ACTIVITY,
    ev::AX_QUERY,
];

/// App metadata constants matching `Freefall` in `Protocol.swift`.
pub mod app_info {
    pub const VERSION: &str = "0.3.1";
    pub const CLIENT_NAME: &str = "Freefall.app/0.3";
    /// Tag stamped onto agent-injected input events so user monitors ignore them.
    pub const EVENT_TAG: i64 = 0x05C7_D1FE;
    pub const DEFAULT_BRAIN_URL: &str = super::DEFAULT_BRAIN_URL;
    /// Spoken replies and Live voice output flag (off in v0.4.0).
    pub const VOICE_OUTPUT: bool = false;
    /// Default app capabilities when `VOICE_OUTPUT` is `false`.
    pub const CAPABILITIES: &[&str] = &["ax.query", "ax.elements", "live", "focus.bundle"];
    /// Default app capabilities when `VOICE_OUTPUT` is `true`.
    pub const CAPABILITIES_WITH_VOICE: &[&str] = &[
        "ax.query",
        "ax.elements",
        "live",
        "focus.bundle",
        "voice.out",
    ];
    /// Instant commands that need no model or API key.
    pub const INSTANT_EXAMPLES: &[&str] =
        &["scroll down", "next tab", "zoom in", "open Safari", "again"];
}

/// The platform a client binary declares from its `client` string prefix.
pub fn platform_of(client_name: &str) -> Option<&'static str> {
    let base = client_name.split('/').next().unwrap_or_default();
    match base {
        "freefall-windows" => Some("windows"),
        "freefall-linux" => Some("linux"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Live providers and local speech models (`Protocol.swift`)
// ---------------------------------------------------------------------------

/// Live backends the desktop app may start.
pub mod live_providers {
    pub const APP_DEFAULT: &str = "gemini-live:gemini-live-1";
    pub const APP_VENDORS: &[&str] = &[
        "gemini-live",
        "gemini",
        "gemini-duplex",
        "openai-realtime",
        "realtime",
        "openai",
    ];

    /// Return `spec` when its vendor is allowed for the app, else [`APP_DEFAULT`].
    pub fn for_app(spec: Option<&str>) -> &str {
        let Some(s) = spec else {
            return APP_DEFAULT;
        };
        let Some(vendor) = s.split(':').next() else {
            return APP_DEFAULT;
        };
        if APP_VENDORS.iter().any(|v| v.eq_ignore_ascii_case(vendor)) {
            s
        } else {
            APP_DEFAULT
        }
    }
}

/// One line of local speech model install/status output.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeechModelState {
    Checking,
    Unavailable,
    Missing,
    Ready,
    Downloading(f64),
    Failed(String),
}

impl SpeechModelState {
    /// Parse a single status/progress line from `speech-model install` or `status`.
    pub fn parse_line(line: &str) -> Option<Self> {
        let mut parts = line.splitn(2, ' ');
        match parts.next()? {
            "unavailable" => Some(Self::Unavailable),
            "missing" => Some(Self::Missing),
            "ready" => Some(Self::Ready),
            "progress" => {
                let raw = parts.next()?;
                let p = raw.parse::<f64>().ok()?;
                if !p.is_finite() {
                    return None;
                }
                Some(Self::Downloading(p.clamp(0.0, 1.0)))
            }
            "error" => Some(Self::Failed(
                parts
                    .next()
                    .unwrap_or("The speech model could not be installed.")
                    .to_string(),
            )),
            _ => None,
        }
    }

    /// Explain why `speech-model remove` failed, or `None` when `succeeded` is `true`.
    pub fn removal_error(succeeded: bool, output: &[String]) -> Option<String> {
        if succeeded {
            return None;
        }
        for line in output.iter().rev() {
            if line.starts_with("error ")
                && let Some(Self::Failed(why)) = Self::parse_line(line)
                && !why.is_empty()
            {
                return Some(why);
            }
        }
        Some("The speech model could not be removed.".to_string())
    }
}

/// A local speech-to-text model descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalSpeechModel {
    pub id: &'static str,
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
}

impl LocalSpeechModel {
    pub const ALL: &'static [LocalSpeechModel] = &[
        LocalSpeechModel {
            id: "parakeet:v3",
            name: "Parakeet v3",
            size: "670 MB",
            note: "Recommended. Accurate and quick, 25 European languages.",
        },
        LocalSpeechModel {
            id: "canary:180m-flash",
            name: "Canary 180M Flash",
            size: "580 MB",
            note: "Fastest, but misses more words. English, French, German or Spanish. Uses your Mac's language by default.",
        },
        LocalSpeechModel {
            id: "whisper:small",
            name: "Whisper Small",
            size: "250 MB",
            note: "Smallest, 99 languages. About 2 s a sentence on an Intel Mac; weak on single words.",
        },
        LocalSpeechModel {
            id: "whisper:turbo",
            name: "Whisper Turbo",
            size: "1.1 GB",
            note: "Accurate, 99 languages. Slow without a recent Mac: about 10 s a sentence on Intel. Uses up to 4 GB of memory.",
        },
    ];

    /// Look up a saved model spec, or `None` (cloud) when unrecognized.
    pub fn named(id: Option<&str>) -> Option<&'static LocalSpeechModel> {
        let target = id?;
        Self::ALL.iter().find(|m| m.id == target)
    }

    /// Parse a `speech-model status` line of the form `"<spec> ready"` or `"<spec> missing"`.
    pub fn status(line: &str) -> Option<(&'static str, SpeechModelState)> {
        let mut parts = line.split(' ');
        let spec = parts.next()?;
        let state_str = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let model = Self::named(Some(spec))?;
        let state = SpeechModelState::parse_line(state_str)?;
        Some((model.id, state))
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced when parsing, formatting, or converting protocol JSON.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProtocolError {
    #[error("json parse error at byte {offset}: {message}")]
    Parse { offset: usize, message: String },
    #[error("json serialization error: {0}")]
    Serialize(String),
    #[error("json deserialization error: {0}")]
    Deserialize(String),
    #[error("invalid protocol event: {0}")]
    Event(String),
}

impl serde::ser::Error for ProtocolError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Serialize(msg.to_string())
    }
}

impl serde::de::Error for ProtocolError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Deserialize(msg.to_string())
    }
}

// ---------------------------------------------------------------------------
// Dynamic JSON value + RFC 8259 parser/formatter + serde bridge
// ---------------------------------------------------------------------------

/// Ordered string-keyed map for dynamic JSON objects (sorted keys on output).
pub type JsonMap = BTreeMap<String, JsonValue>;

const MAX_JSON_DEPTH: usize = 128;

/// A dynamic RFC 8259 JSON value used for extensible protocol payloads without
/// requiring `serde_json` in `skystrike-core`.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum JsonValue {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonMap),
}

impl JsonValue {
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) if f.is_finite() => Some(f.round() as i64),
            Self::String(s) => s
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(|f| f.round() as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            Self::String(s) => s.parse::<f64>().ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&JsonMap> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Parse an RFC 8259 JSON string into a [`JsonValue`].
    pub fn parse(text: &str) -> Result<Self, ProtocolError> {
        let mut parser = JsonParser::new(text);
        parser.skip_ws();
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(parser.err("trailing characters after JSON value"));
        }
        Ok(value)
    }

    /// Format this value as compact JSON with sorted object keys and unescaped `/`.
    pub fn to_json_string(&self) -> Result<String, ProtocolError> {
        let mut out = String::new();
        write_json_value(self, &mut out)?;
        Ok(out)
    }

    /// Convert any `Serialize` type into a [`JsonValue`].
    pub fn from_value<T: Serialize + ?Sized>(value: &T) -> Result<Self, ProtocolError> {
        value.serialize(JsonSerializer)
    }

    /// Decode this [`JsonValue`] into any `DeserializeOwned` type.
    pub fn decode<T: DeserializeOwned>(&self) -> Result<T, ProtocolError> {
        T::deserialize(self.clone())
    }

    /// Consume and decode this [`JsonValue`] into any `DeserializeOwned` type.
    pub fn into_typed<T: DeserializeOwned>(self) -> Result<T, ProtocolError> {
        T::deserialize(self)
    }

    /// Serialize any `Serialize` value directly to compact JSON text.
    pub fn serialize_to_string<T: Serialize + ?Sized>(value: &T) -> Result<String, ProtocolError> {
        Self::from_value(value)?.to_json_string()
    }

    /// Parse JSON text and deserialize directly into `T`.
    pub fn deserialize_from_str<T: DeserializeOwned>(text: &str) -> Result<T, ProtocolError> {
        Self::parse(text)?.into_typed()
    }
}

impl From<bool> for JsonValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for JsonValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<f64> for JsonValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<String> for JsonValue {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&str> for JsonValue {
    fn from(v: &str) -> Self {
        Self::String(v.to_string())
    }
}

impl From<Vec<JsonValue>> for JsonValue {
    fn from(v: Vec<JsonValue>) -> Self {
        Self::Array(v)
    }
}

impl From<JsonMap> for JsonValue {
    fn from(v: JsonMap) -> Self {
        Self::Object(v)
    }
}

impl Serialize for JsonValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Int(i) => serializer.serialize_i64(*i),
            Self::Float(f) => serializer.serialize_f64(*f),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(arr) => {
                let mut seq = serializer.serialize_seq(Some(arr.len()))?;
                for item in arr {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Self::Object(map) => {
                let mut m = serializer.serialize_map(Some(map.len()))?;
                for (k, v) in map {
                    m.serialize_entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonValueVisitor;

        impl<'de> Visitor<'de> for JsonValueVisitor {
            type Value = JsonValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(JsonValue::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(JsonValue::Int(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                match i64::try_from(v) {
                    Ok(i) => Ok(JsonValue::Int(i)),
                    Err(_) => Ok(JsonValue::Float(v as f64)),
                }
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if v.is_finite() {
                    Ok(JsonValue::Float(v))
                } else {
                    Err(E::custom("non-finite float in JSON"))
                }
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(JsonValue::String(v.to_string()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(JsonValue::String(v))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(JsonValue::Null)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(JsonValue::Null)
            }

            fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                JsonValue::deserialize(d)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    out.push(item);
                }
                Ok(JsonValue::Array(out))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = JsonMap::new();
                while let Some((k, v)) = map.next_entry()? {
                    out.insert(k, v);
                }
                Ok(JsonValue::Object(out))
            }
        }

        deserializer.deserialize_any(JsonValueVisitor)
    }
}

// ---------------------------------------------------------------------------
// Minimal RFC 8259 parser & writer
// ---------------------------------------------------------------------------

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, message: impl Into<String>) -> ProtocolError {
        ProtocolError::Parse {
            offset: self.pos,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ProtocolError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(_) => Err(self.err(format!("expected '{}'", expected as char))),
            None => Err(self.err(format!(
                "unexpected end of input; expected '{}'",
                expected as char
            ))),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), ProtocolError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err(format!(
                "expected literal '{}'",
                String::from_utf8_lossy(lit)
            )))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, ProtocolError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("JSON nesting depth exceeded"));
        }
        match self.peek() {
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(self.err(format!("unexpected byte 0x{b:02x}"))),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, ProtocolError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, ProtocolError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = JsonMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ProtocolError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("incomplete \\u escape"));
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(self.err("invalid hex in \\u escape")),
            };
            val = (val << 4) | u16::from(digit);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, ProtocolError> {
        self.expect_byte(b'"')?;
        let mut out: Option<String> = None;
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let tail = &self.src[chunk_start..self.pos];
                self.pos += 1;
                return Ok(match out {
                    Some(mut buf) => {
                        buf.push_str(tail);
                        buf
                    }
                    None => tail.to_string(),
                });
            }
            if b == b'\\' {
                let out = out.get_or_insert_with(String::new);
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| self.err("unterminated escape sequence"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(self.err("unpaired high UTF-16 surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low UTF-16 surrogate"));
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unpaired low UTF-16 surrogate"));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err(format!("invalid escape '\\{}'", esc as char))),
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, ProtocolError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let token = &self.src[start..self.pos];
        if !is_float && let Ok(i) = token.parse::<i64>() {
            return Ok(JsonValue::Int(i));
        }
        let f = token
            .parse::<f64>()
            .map_err(|_| self.err("invalid floating-point number"))?;
        if !f.is_finite() {
            return Err(self.err("number out of finite f64 range"));
        }
        Ok(JsonValue::Float(f))
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut chunk_start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0c => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            c if c < 0x20 => {
                if chunk_start < i {
                    out.push_str(&s[chunk_start..i]);
                }
                use fmt::Write;
                let _ = write!(out, "\\u{c:04x}");
                chunk_start = i + 1;
                continue;
            }
            _ => continue,
        };
        if chunk_start < i {
            out.push_str(&s[chunk_start..i]);
        }
        out.push_str(esc);
        chunk_start = i + 1;
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
    out.push('"');
}

fn write_json_value(value: &JsonValue, out: &mut String) -> Result<(), ProtocolError> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(i) => {
            use fmt::Write;
            let _ = write!(out, "{i}");
        }
        JsonValue::Float(f) => {
            if !f.is_finite() {
                return Err(ProtocolError::Serialize(
                    "non-finite float cannot be serialized to JSON".to_string(),
                ));
            }
            use fmt::Write;
            let _ = write!(out, "{f}");
        }
        JsonValue::String(s) => write_json_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_string(k, out);
                out.push(':');
                write_json_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// serde::Serializer -> JsonValue
// ---------------------------------------------------------------------------

struct JsonSerializer;

impl Serializer for JsonSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    type SerializeSeq = SeqSerializer;
    type SerializeTuple = SeqSerializer;
    type SerializeTupleStruct = SeqSerializer;
    type SerializeTupleVariant = TupleVariantSerializer;
    type SerializeMap = MapSerializer;
    type SerializeStruct = MapSerializer;
    type SerializeStructVariant = StructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(v))
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Int(i64::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        match i64::try_from(v) {
            Ok(i) => Ok(JsonValue::Int(i)),
            Err(_) => Ok(JsonValue::Float(v as f64)),
        }
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(v))
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(ProtocolError::Serialize(
                "non-finite float cannot be serialized to JSON".to_string(),
            ));
        }
        Ok(JsonValue::Float(v))
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::String(v.to_string()))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::String(v.to_string()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Array(
            v.iter().map(|b| JsonValue::Int(i64::from(*b))).collect(),
        ))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Null)
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Null)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Null)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::String(variant.to_string()))
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut map = JsonMap::new();
        map.insert(variant.to_string(), value.serialize(self)?);
        Ok(JsonValue::Object(map))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SeqSerializer(Vec::with_capacity(len.unwrap_or(0))))
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(TupleVariantSerializer {
            variant: variant.to_string(),
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(MapSerializer {
            map: JsonMap::new(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.serialize_map(None)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(StructVariantSerializer {
            variant: variant.to_string(),
            map: JsonMap::new(),
        })
    }
}

struct SeqSerializer(Vec<JsonValue>);

impl SerializeSeq for SeqSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.push(value.serialize(JsonSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Array(self.0))
    }
}

impl SerializeTuple for SeqSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for SeqSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct TupleVariantSerializer {
    variant: String,
    items: Vec<JsonValue>,
}

impl SerializeTupleVariant for TupleVariantSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(JsonSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let mut map = JsonMap::new();
        map.insert(self.variant, JsonValue::Array(self.items));
        Ok(JsonValue::Object(map))
    }
}

struct MapSerializer {
    map: JsonMap,
    next_key: Option<String>,
}

impl SerializeMap for MapSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        match key.serialize(JsonSerializer)? {
            JsonValue::String(s) => {
                self.next_key = Some(s);
                Ok(())
            }
            _ => Err(ProtocolError::Serialize(
                "JSON object key must be a string".to_string(),
            )),
        }
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self.next_key.take().ok_or_else(|| {
            ProtocolError::Serialize("serialize_value called without key".to_string())
        })?;
        self.map.insert(key, value.serialize(JsonSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Object(self.map))
    }
}

impl SerializeStruct for MapSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.map
            .insert(key.to_string(), value.serialize(JsonSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JsonValue::Object(self.map))
    }
}

struct StructVariantSerializer {
    variant: String,
    map: JsonMap,
}

impl SerializeStructVariant for StructVariantSerializer {
    type Ok = JsonValue;
    type Error = ProtocolError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.map
            .insert(key.to_string(), value.serialize(JsonSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let mut outer = JsonMap::new();
        outer.insert(self.variant, JsonValue::Object(self.map));
        Ok(JsonValue::Object(outer))
    }
}

// ---------------------------------------------------------------------------
// serde::Deserializer <- JsonValue
// ---------------------------------------------------------------------------

impl<'de> Deserializer<'de> for JsonValue {
    type Error = ProtocolError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self {
            JsonValue::Null => visitor.visit_unit(),
            JsonValue::Bool(b) => visitor.visit_bool(b),
            JsonValue::Int(i) if i >= 0 => visitor.visit_u64(i as u64),
            JsonValue::Int(i) => visitor.visit_i64(i),
            JsonValue::Float(f) => visitor.visit_f64(f),
            JsonValue::String(s) => visitor.visit_string(s),
            JsonValue::Array(items) => visitor.visit_seq(JsonSeqAccess(items.into_iter())),
            JsonValue::Object(map) => visitor.visit_map(JsonMapAccess {
                iter: map.into_iter(),
                value: None,
            }),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self {
            JsonValue::Null => visitor.visit_none(),
            other => visitor.visit_some(other),
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self {
            JsonValue::String(s) => visitor.visit_enum(UnitEnumAccess(s)),
            JsonValue::Object(map) if map.len() == 1 => {
                let (variant, value) = map
                    .into_iter()
                    .next()
                    .ok_or_else(|| de::Error::custom("empty enum object"))?;
                visitor.visit_enum(MapEnumAccess(variant, value))
            }
            other => Err(de::Error::invalid_type(
                unexpected_of(&other),
                &"string or single-entry object",
            )),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_unit()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct
        identifier
    }
}

fn unexpected_of(val: &JsonValue) -> de::Unexpected<'_> {
    match val {
        JsonValue::Null => de::Unexpected::Unit,
        JsonValue::Bool(b) => de::Unexpected::Bool(*b),
        JsonValue::Int(i) if *i >= 0 => de::Unexpected::Unsigned(*i as u64),
        JsonValue::Int(i) => de::Unexpected::Signed(*i),
        JsonValue::Float(f) => de::Unexpected::Float(*f),
        JsonValue::String(s) => de::Unexpected::Str(s.as_str()),
        JsonValue::Array(_) => de::Unexpected::Seq,
        JsonValue::Object(_) => de::Unexpected::Map,
    }
}

struct JsonSeqAccess(std::vec::IntoIter<JsonValue>);

impl<'de> SeqAccess<'de> for JsonSeqAccess {
    type Error = ProtocolError;

    fn next_element_seed<T: de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        match self.0.next() {
            Some(val) => seed.deserialize(val).map(Some),
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.0.len())
    }
}

struct JsonMapAccess {
    iter: std::collections::btree_map::IntoIter<String, JsonValue>,
    value: Option<JsonValue>,
}

impl<'de> MapAccess<'de> for JsonMapAccess {
    type Error = ProtocolError;

    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        match self.iter.next() {
            Some((k, v)) => {
                self.value = Some(v);
                seed.deserialize(JsonValue::String(k)).map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let v = self
            .value
            .take()
            .ok_or_else(|| de::Error::custom("next_value_seed called before next_key_seed"))?;
        seed.deserialize(v)
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.iter.len())
    }
}

struct UnitEnumAccess(String);

impl<'de> de::EnumAccess<'de> for UnitEnumAccess {
    type Error = ProtocolError;
    type Variant = UnitVariantAccess;

    fn variant_seed<V: de::DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let val = seed.deserialize(self.0.into_deserializer())?;
        Ok((val, UnitVariantAccess))
    }
}

struct UnitVariantAccess;

impl<'de> de::VariantAccess<'de> for UnitVariantAccess {
    type Error = ProtocolError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn newtype_variant_seed<T: de::DeserializeSeed<'de>>(
        self,
        _seed: T,
    ) -> Result<T::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"newtype variant",
        ))
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"tuple variant",
        ))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"struct variant",
        ))
    }
}

struct MapEnumAccess(String, JsonValue);

impl<'de> de::EnumAccess<'de> for MapEnumAccess {
    type Error = ProtocolError;
    type Variant = JsonVariantAccess;

    fn variant_seed<V: de::DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let val = seed.deserialize(self.0.into_deserializer())?;
        Ok((val, JsonVariantAccess(self.1)))
    }
}

struct JsonVariantAccess(JsonValue);

impl<'de> de::VariantAccess<'de> for JsonVariantAccess {
    type Error = ProtocolError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        Err(de::Error::invalid_type(
            unexpected_of(&self.0),
            &"unit variant",
        ))
    }

    fn newtype_variant_seed<T: de::DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        seed.deserialize(self.0)
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_seq(visitor)
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_map(visitor)
    }
}

// ---------------------------------------------------------------------------
// Envelope and shared enums
// ---------------------------------------------------------------------------

static NEXT_EVT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Session mode on the wire (`dry-run`, `background`, `drive`, `guide`).
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Plan every event, post nothing. The default.
    #[default]
    DryRun,
    /// Act on the bound target app only, without the user's pointer.
    Background,
    /// Post real input; needs explicit drive consent.
    Drive,
    /// Explain, point and draw; never act.
    Guide,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DryRun => "dry-run",
            Self::Background => "background",
            Self::Drive => "drive",
            Self::Guide => "guide",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "dry-run" => Some(Self::DryRun),
            "background" => Some(Self::Background),
            "drive" => Some(Self::Drive),
            "guide" => Some(Self::Guide),
            _ => None,
        }
    }

    /// Modes where nothing is ever posted to an app.
    pub fn posts_nothing(self) -> bool {
        matches!(self, Self::DryRun | Self::Guide)
    }
}

/// Reason a client refused or aborted input (`user-input`, `escape`, `permission`).
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum NackScope {
    UserInput,
    Escape,
    Permission,
}

/// Wire envelope: `{"type", "id", "session", "ts", "data"}`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Envelope {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default)]
    pub ts: f64,
    pub data: JsonValue,
}

impl Envelope {
    /// Build a new envelope with a freshly generated `"evt_..."` id.
    pub fn new(kind: impl Into<String>, session: Option<String>, ts: f64, data: JsonValue) -> Self {
        Self {
            kind: kind.into(),
            id: Some(Self::new_id()),
            session,
            ts,
            data,
        }
    }

    /// Generate an `"evt_<20 lowercase hex>"` identifier matching `Envelope.newID()`.
    pub fn new_id() -> String {
        let seq = NEXT_EVT_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(seq);
        hasher.write_u64(nanos);
        let hi = hasher.finish();
        let lo = nanos ^ seq.rotate_left(17);
        format!("evt_{hi:016x}{:04x}", lo & 0xffff)
    }

    /// Encode to compact JSON text with sorted object keys and unescaped `/`.
    pub fn encoded(&self) -> Result<String, ProtocolError> {
        JsonValue::serialize_to_string(self)
    }

    /// Decode an envelope from JSON text.
    pub fn decode(text: &str) -> Result<Self, ProtocolError> {
        JsonValue::deserialize_from_str(text)
    }

    /// Decode the envelope's `data` field into a typed payload.
    pub fn payload<T: DeserializeOwned>(&self) -> Result<T, ProtocolError> {
        self.data.decode()
    }
}

/// Encode one client envelope as JSON text with a deterministic hex id.
pub fn encode_client(
    kind: &str,
    session: Option<&str>,
    ts: f64,
    id: u64,
    data: &impl Serialize,
) -> Result<String, ProtocolError> {
    let env = Envelope {
        kind: kind.to_string(),
        id: Some(format!("evt_{id:016x}")),
        session: session.map(str::to_string),
        ts,
        data: JsonValue::from_value(data)?,
    };
    env.encoded()
}

// ---------------------------------------------------------------------------
// client -> brain payloads (`clients/protocol/src/brain.rs` + `Protocol.swift`)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    Macos,
    Windows,
    Linux,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Capture {
    #[default]
    Screen,
    App,
}

impl Capture {
    pub const DEFAULT_MODE: Self = Self::Screen;

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Screen => "screen",
            Self::App => "app",
        }
    }

    /// Resolve `--capture`: an explicit value wins; otherwise naming a target
    /// app keeps Private (`app`) mode, else `screen`.
    pub fn resolve(raw: Option<&str>, target_app: Option<&str>) -> Option<Self> {
        if let Some(s) = raw {
            return match s {
                "screen" => Some(Self::Screen),
                "app" => Some(Self::App),
                _ => None,
            };
        }
        Some(if target_app.is_some() {
            Self::App
        } else {
            Self::DEFAULT_MODE
        })
    }

    pub fn guards_frames(self, target_app: Option<&str>) -> bool {
        self == Self::App && target_app.is_some()
    }

    pub fn restricts_clicks(self, target_app: Option<&str>) -> bool {
        self == Self::App && target_app.is_some()
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Display {
    pub id: u32,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub origin: [f64; 2],
}

impl Display {
    pub fn new(
        id: u32,
        width_pt: f64,
        height_pt: f64,
        scale: f64,
        origin_x: f64,
        origin_y: f64,
    ) -> Self {
        Self {
            id,
            width_pt,
            height_pt,
            scale,
            origin: [origin_x, origin_y],
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SessionCreate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displays: Option<Vec<Display>>,
    pub modes: Vec<Mode>,
    pub mode: Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_consent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<Capture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmations: Option<bool>,
    /// Absent: the brain assumes its own OS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<Platform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_notes: Option<bool>,
    /// Owner-token challenge nonce (HMAC-SHA256 proof never sends the token).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_nonce: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_proof: Option<String>,
}

impl SessionCreate {
    /// Construct a `session.create` payload following `Protocol.swift`'s defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn for_app(
        client: impl Into<String>,
        displays: Vec<Display>,
        mode: Mode,
        input_backend: impl Into<String>,
        target_app: Option<String>,
        capture: Capture,
        confirmations: bool,
        capabilities: Option<Vec<String>>,
        platform: Platform,
    ) -> Self {
        let modes = if mode == Mode::DryRun {
            vec![Mode::DryRun]
        } else {
            vec![Mode::DryRun, mode]
        };
        Self {
            client: Some(client.into()),
            displays: Some(displays),
            modes,
            mode,
            input_backend: Some(input_backend.into()),
            target_app,
            capabilities,
            drive_consent: None,
            capture: Some(capture),
            confirmations: if confirmations { None } else { Some(false) },
            platform: Some(platform),
            app_notes: None,
            owner_nonce: None,
            owner_proof: None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InputTextAppend {
    pub text: String,
    /// A History replay: starts with origin `model`, never remembered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<bool>,
    /// Explicit Run button: names a routine, never a new prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routine_only: Option<bool>,
    /// On-device transcript fallback for push-to-talk: handled as speech.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Empty {}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CommandResult {
    pub cmd_id: String,
    pub ok: bool,
    pub at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<JsonMap>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CommandResults {
    pub results: Vec<CommandResult>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InputNack {
    pub scope: NackScope,
    pub cmd_ids: Vec<String>,
    pub released: Vec<String>,
}

/// A task id: the brain's own integer, or a string a client echoes back.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum TaskId {
    Int(i64),
    Str(String),
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(i) => write!(f, "{i}"),
            Self::Str(s) => f.write_str(s),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TaskAction {
    pub task_id: TaskId,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConfirmReply {
    pub confirm_id: String,
    pub approved: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DriveReply {
    pub request_id: String,
    pub approved: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// The focused element of the target app: what Space or Return would press.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AxFocus {
    pub role: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_cmd: Option<String>,
    /// The bundle id of the app the focus was read in (`focus.bundle`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ClientState {
    pub held: Vec<String>,
    /// The target's name when it is frontmost, else `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontmost_app: Option<String>,
    /// The bundle id of the app `frontmost_app` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontmost_bundle: Option<String>,
    /// The bundle id of the app a key line would go to now (`focus.bundle`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys_bundle: Option<String>,
    pub pointer: Point,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_consent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_focus: Option<AxFocus>,
    /// While the client holds frames: reason and session timestamp since when.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_held: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_held_since: Option<f64>,
}

impl ClientState {
    /// Construct a [`ClientState`] trimming whitespace-only `focus_context` to `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_focus(
        held: Vec<String>,
        frontmost_app: Option<String>,
        pointer_x: f64,
        pointer_y: f64,
        ax_focus: Option<(String, String)>,
        focus_context: Option<String>,
        focus_after_cmd: Option<String>,
        focus_bundle: Option<String>,
    ) -> Self {
        let context = focus_context.filter(|s| !s.trim().is_empty());
        Self {
            held,
            frontmost_app,
            frontmost_bundle: None,
            keys_bundle: None,
            pointer: Point {
                x: pointer_x,
                y: pointer_y,
            },
            drive_consent: None,
            ax_focus: ax_focus.map(|(role, title)| AxFocus {
                role,
                title,
                context,
                after_cmd: focus_after_cmd,
                bundle: focus_bundle,
            }),
            frames_held: None,
            frames_held_since: None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FrameMeta {
    pub seq: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_rect: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub windows: Option<u32>,
    /// Capture timestamp on the client clock (never later than `ts`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveStart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Spoken replies are opt-in: anything but `true` keeps voice silent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speak: Option<bool>,
}

/// One row of the accessibility table. Role and names are untrusted app text.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct AxElement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestor: Option<String>,
    /// Title and text of the dialog, sheet, or alert around the element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    /// Layer on top of the app (`"menu"`, `"popover"`, `"sheet"`, or `"dialog"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AxElements {
    pub table: String,
    pub frame_seq: u64,
    pub frame: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<Vec<AxElement>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unchanged: Option<bool>,
    /// Out-of-view unnumbered elements for the safety gate only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offscreen: Option<Vec<AxElement>>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AxResult {
    pub query_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    pub elements: Vec<AxElement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub windows: Option<Vec<[i64; 4]>>,
    /// Every window that can put something in front of the app.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covers: Option<Vec<[i64; 4]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<[u32; 2]>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MemorySet {
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RoutineAction {
    Press,
    Focus,
    Type,
    Plan,
}

/// One routine step. Action-specific required fields are validated when building
/// the routine catalog.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoutineStep {
    pub action: RoutineAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoutinePlan {
    pub request: String,
    pub target: String,
    pub steps: Vec<RoutineStep>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Routine {
    pub name: String,
    pub plan: RoutinePlan,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoutinesSet {
    pub routines: Vec<Routine>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AnswerInsert {
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DrawKind {
    Cleared,
    Dismissed,
    Moved,
    Paused,
    Resumed,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DrawBy {
    User,
    Client,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DrawEvent {
    pub kind: DrawKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ids: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<DrawBy>,
}

impl DrawEvent {
    /// Maximum number of drawing ids forwarded in a single [`DrawEvent`].
    pub const MAX_IDS: usize = 32;

    /// Build a [`DrawEvent`] matching `Protocol.swift`: empty `ids` becomes
    /// `None`, otherwise truncated to [`Self::MAX_IDS`].
    pub fn new(kind: DrawKind, mut ids: Vec<String>, by_user: bool) -> Self {
        let ids = if ids.is_empty() {
            None
        } else {
            ids.truncate(Self::MAX_IDS);
            Some(ids)
        };
        Self {
            kind,
            ids,
            by: Some(if by_user {
                DrawBy::User
            } else {
                DrawBy::Client
            }),
        }
    }
}

/// A decoded client event, as the brain receives it.
#[derive(Debug, Clone, PartialEq)]
pub enum ClientEvent {
    SessionCreate(SessionCreate),
    InputTextAppend(InputTextAppend),
    InputAudioEnd,
    CommandResults(CommandResults),
    InputNack(InputNack),
    TaskActivate(TaskAction),
    TaskDismiss(TaskAction),
    TaskFinish(TaskAction),
    ConfirmReply(ConfirmReply),
    DriveReply(DriveReply),
    ClientState(ClientState),
    FrameMeta(FrameMeta),
    LiveStart(LiveStart),
    LiveStop,
    AxResult(AxResult),
    AxElements(AxElements),
    MemorySet(MemorySet),
    RoutinesSet(RoutinesSet),
    AnswerInsert(AnswerInsert),
    DrawEvent(DrawEvent),
}

/// One received client text frame: the envelope metadata and decoded event.
#[derive(Debug, Clone, PartialEq)]
pub struct Incoming {
    pub id: Option<String>,
    pub session: Option<String>,
    pub ts: f64,
    pub event: ClientEvent,
}

impl ClientEvent {
    /// Decode the `data` of a client event named `kind`. A brain-to-client
    /// name or an unknown name is an error.
    pub fn decode(kind: &str, data: JsonValue) -> Result<Self, String> {
        fn d<T: DeserializeOwned>(kind: &str, data: JsonValue) -> Result<T, String> {
            data.into_typed()
                .map_err(|e| format!("bad {kind} data: {e}"))
        }
        Ok(match kind {
            ev::SESSION_CREATE => Self::SessionCreate(d(kind, data)?),
            ev::INPUT_TEXT_APPEND => Self::InputTextAppend(d(kind, data)?),
            ev::INPUT_AUDIO_END => d::<Empty>(kind, data).map(|_| Self::InputAudioEnd)?,
            ev::COMMAND_RESULTS => Self::CommandResults(d(kind, data)?),
            ev::INPUT_NACK => Self::InputNack(d(kind, data)?),
            ev::TASK_ACTIVATE => Self::TaskActivate(d(kind, data)?),
            ev::TASK_DISMISS => Self::TaskDismiss(d(kind, data)?),
            ev::TASK_FINISH => Self::TaskFinish(d(kind, data)?),
            ev::CONFIRM_REPLY => Self::ConfirmReply(d(kind, data)?),
            ev::DRIVE_REPLY => Self::DriveReply(d(kind, data)?),
            ev::CLIENT_STATE => Self::ClientState(d(kind, data)?),
            ev::FRAME_META => Self::FrameMeta(d(kind, data)?),
            ev::LIVE_START => Self::LiveStart(d(kind, data)?),
            ev::LIVE_STOP => d::<Empty>(kind, data).map(|_| Self::LiveStop)?,
            ev::AX_RESULT => Self::AxResult(d(kind, data)?),
            ev::AX_ELEMENTS => Self::AxElements(d(kind, data)?),
            ev::MEMORY_SET => Self::MemorySet(d(kind, data)?),
            ev::ROUTINES_SET => Self::RoutinesSet(d(kind, data)?),
            ev::ANSWER_INSERT => Self::AnswerInsert(d(kind, data)?),
            ev::DRAW_EVENT => Self::DrawEvent(d(kind, data)?),
            other if BRAIN_TO_CLIENT.contains(&other) => {
                return Err(format!("{other} goes brain to client"));
            }
            other => return Err(format!("unknown event {other}")),
        })
    }

    /// The event name on the wire.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::SessionCreate(_) => ev::SESSION_CREATE,
            Self::InputTextAppend(_) => ev::INPUT_TEXT_APPEND,
            Self::InputAudioEnd => ev::INPUT_AUDIO_END,
            Self::CommandResults(_) => ev::COMMAND_RESULTS,
            Self::InputNack(_) => ev::INPUT_NACK,
            Self::TaskActivate(_) => ev::TASK_ACTIVATE,
            Self::TaskDismiss(_) => ev::TASK_DISMISS,
            Self::TaskFinish(_) => ev::TASK_FINISH,
            Self::ConfirmReply(_) => ev::CONFIRM_REPLY,
            Self::DriveReply(_) => ev::DRIVE_REPLY,
            Self::ClientState(_) => ev::CLIENT_STATE,
            Self::FrameMeta(_) => ev::FRAME_META,
            Self::LiveStart(_) => ev::LIVE_START,
            Self::LiveStop => ev::LIVE_STOP,
            Self::AxResult(_) => ev::AX_RESULT,
            Self::AxElements(_) => ev::AX_ELEMENTS,
            Self::MemorySet(_) => ev::MEMORY_SET,
            Self::RoutinesSet(_) => ev::ROUTINES_SET,
            Self::AnswerInsert(_) => ev::ANSWER_INSERT,
            Self::DrawEvent(_) => ev::DRAW_EVENT,
        }
    }
}

impl Incoming {
    /// Parse one client text frame.
    pub fn parse(text: &str) -> Result<Self, String> {
        let env = Envelope::decode(text).map_err(|e| format!("bad envelope: {e}"))?;
        if !CLIENT_TO_BRAIN.contains(&env.kind.as_str()) {
            return Err(format!("not a client event: {}", env.kind));
        }
        let event = ClientEvent::decode(&env.kind, env.data)?;
        Ok(Self {
            id: env.id,
            session: env.session,
            ts: env.ts,
            event,
        })
    }
}

// ---------------------------------------------------------------------------
// brain -> client payloads (`clients/protocol/src/brain.rs` + `Protocol.swift`)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SafetyOutcome {
    Allow,
    Confirm,
    Block,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SafetyTarget {
    pub x: f64,
    pub y: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<u32>,
}

/// `computer.safety.started` and `computer.safety.finished`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SafetyEvent {
    pub cmd_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<SafetyOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Target pixels of frame `frame_seq` on `computer.safety.started`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<SafetyTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_seq: Option<u32>,
    /// Second `computer.safety.finished` when a targeted line was not sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withdrawn: Option<bool>,
}

/// Latency of one command, in milliseconds per stage.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ClockReport {
    pub cmd_id: String,
    #[serde(default)]
    pub obs: Option<f64>,
    #[serde(default)]
    pub net: Option<f64>,
    #[serde(default)]
    pub inf: Option<f64>,
    #[serde(default)]
    pub line: Option<f64>,
    #[serde(default)]
    pub disp: Option<f64>,
    #[serde(default)]
    pub app: Option<f64>,
    #[serde(default)]
    pub fb: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InkShape {
    Circle,
    Rect,
    Arrow,
    Line,
    Text,
    Clear,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InkDraw {
    pub shape: InkShape,
    pub params: JsonMap,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveState {
    pub on: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Speaker {
    User,
    Agent,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveTranscript {
    pub role: Speaker,
    pub text: String,
    #[serde(rename = "final", default, skip_serializing_if = "Option::is_none")]
    pub is_final: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LiveActivity {
    pub who: Speaker,
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SessionCreated {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routines: Option<bool>,
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brain: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_local: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_local: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_proof: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_ask: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_switch: Option<bool>,
}

/// Known agent status labels sent in `computer.label.updated`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentLabel {
    #[serde(rename = "Listening")]
    Listening,
    #[serde(rename = "Thinking")]
    Thinking,
    #[serde(rename = "Working")]
    Working,
    #[serde(rename = "Paused")]
    Paused,
    #[serde(rename = "Waiting for you")]
    Waiting,
    #[serde(rename = "Idle")]
    Idle,
}

impl AgentLabel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Working => "Working",
            Self::Paused => "Paused",
            Self::Waiting => "Waiting for you",
            Self::Idle => "Idle",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "Listening" => Some(Self::Listening),
            "Thinking" => Some(Self::Thinking),
            "Working" => Some(Self::Working),
            "Paused" => Some(Self::Paused),
            "Waiting for you" => Some(Self::Waiting),
            "Idle" => Some(Self::Idle),
            _ => None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct LabelUpdated {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl LabelUpdated {
    /// Map the wire label string to [`AgentLabel`], falling back to [`AgentLabel::Working`].
    pub fn known(&self) -> AgentLabel {
        AgentLabel::parse(&self.label).unwrap_or(AgentLabel::Working)
    }
}

/// Element reference on a numbered command.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ElementRef {
    pub table: String,
    pub n: u32,
}

/// Base64 PNG cut from the frame for `copy X Y W H`.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct CommandPicture {
    pub png: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct WireCommand {
    pub cmd_id: String,
    pub line: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<SafetyTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<CommandPicture>,
    /// Newest frame seq the model had seen when writing this line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_seq: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<ElementRef>,
    /// Act through AX only; refuse with `ax_focus_failed` instead of clicking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_only: Option<bool>,
    /// User approved this line; required to type into a password field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<bool>,
    /// Task whose Drive grant this line runs under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Background `open` of an app or folder only: bring it forward.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activate: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct CommandsEvent {
    pub cmds: Vec<WireCommand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_seq: Option<u32>,
}

impl CommandsEvent {
    /// Fill missing per-command `frame_seq` values from the batch's `frame_seq`.
    pub fn apply_batch_frame_seq(&mut self) {
        if let Some(seq) = self.frame_seq {
            for cmd in &mut self.cmds {
                cmd.frame_seq.get_or_insert(seq);
            }
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ConfirmRequest {
    pub confirm_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmd_id: Option<String>,
    pub summary: String,
    pub countdown_s: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DriveRequest {
    pub request_id: String,
    pub task_id: String,
    pub reason: String,
    pub summary: String,
    pub countdown_s: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct DriveAnswered {
    pub request_id: String,
    pub approved: bool,
    /// `"voice"` or `"text"`.
    pub by: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct DriveTask {
    pub task_id: String,
    pub request_id: String,
    pub active: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct SayEvent {
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct SayPartial {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withdrawn: Option<bool>,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct TaskUpdated {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routine: Option<RoutinePlan>,
    pub task_id: String,
    pub state: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<Vec<String>>,
    /// `"user"` or `"model"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
}

impl TaskUpdated {
    pub fn started_by_user(&self) -> bool {
        self.origin.as_deref() == Some("user")
    }
}

impl<'de> Deserialize<'de> for TaskUpdated {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawTaskUpdated {
            task_id: TaskId,
            state: String,
            #[serde(default)]
            title: Option<String>,
            #[serde(default)]
            notes: Option<JsonValue>,
            #[serde(default)]
            origin: Option<String>,
            #[serde(default)]
            routine: Option<RoutinePlan>,
        }

        let raw = RawTaskUpdated::deserialize(deserializer)?;
        let notes = match raw.notes {
            Some(JsonValue::Array(items)) => {
                let strs: Option<Vec<String>> = items
                    .into_iter()
                    .map(|v| match v {
                        JsonValue::String(s) => Some(s),
                        _ => None,
                    })
                    .collect();
                strs
            }
            Some(JsonValue::String(s)) => Some(vec![s]),
            _ => None,
        };
        Ok(Self {
            routine: raw.routine,
            task_id: raw.task_id.to_string(),
            state: raw.state,
            title: raw.title.unwrap_or_default(),
            notes,
            origin: raw.origin,
        })
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ModelCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    pub source: String,
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<u32>,
    pub images: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usd: Option<f64>,
    pub billing: String,
    pub cmd_ids: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ErrorEvent {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_fallback: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct AxQuery {
    pub query_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub windows_only: Option<bool>,
}

/// A decoded brain-to-client event covering all 20 v1 wire event names.
#[derive(Debug, Clone, PartialEq)]
pub enum BrainEvent {
    SessionCreated(SessionCreated),
    LabelUpdated(LabelUpdated),
    Commands(CommandsEvent),
    SafetyStarted(SafetyEvent),
    SafetyFinished(SafetyEvent),
    ConfirmRequest(ConfirmRequest),
    DriveRequest(DriveRequest),
    DriveAnswered(DriveAnswered),
    DriveTask(DriveTask),
    InkDraw(InkDraw),
    Say(SayEvent),
    SayPartial(SayPartial),
    TaskUpdated(TaskUpdated),
    ClockReport(ClockReport),
    ModelCall(ModelCall),
    Error(ErrorEvent),
    LiveState(LiveState),
    LiveTranscript(LiveTranscript),
    LiveActivity(LiveActivity),
    AxQuery(AxQuery),
}

impl BrainEvent {
    /// Decode the `data` of a brain-to-client event named `kind`.
    pub fn decode(kind: &str, data: JsonValue) -> Result<Self, String> {
        fn d<T: DeserializeOwned>(kind: &str, data: JsonValue) -> Result<T, String> {
            data.into_typed()
                .map_err(|e| format!("bad {kind} data: {e}"))
        }
        Ok(match kind {
            ev::SESSION_CREATED => Self::SessionCreated(d(kind, data)?),
            ev::LABEL_UPDATED => Self::LabelUpdated(d(kind, data)?),
            ev::COMMANDS => {
                let mut batch: CommandsEvent = d(kind, data)?;
                batch.apply_batch_frame_seq();
                Self::Commands(batch)
            }
            ev::SAFETY_STARTED => Self::SafetyStarted(d(kind, data)?),
            ev::SAFETY_FINISHED => Self::SafetyFinished(d(kind, data)?),
            ev::CONFIRM_REQUEST => Self::ConfirmRequest(d(kind, data)?),
            ev::DRIVE_REQUEST => Self::DriveRequest(d(kind, data)?),
            ev::DRIVE_ANSWERED => Self::DriveAnswered(d(kind, data)?),
            ev::DRIVE_TASK => Self::DriveTask(d(kind, data)?),
            ev::INK_DRAW => Self::InkDraw(d(kind, data)?),
            ev::SAY => Self::Say(d(kind, data)?),
            ev::SAY_PARTIAL => Self::SayPartial(d(kind, data)?),
            ev::TASK_UPDATED => Self::TaskUpdated(d(kind, data)?),
            ev::CLOCK_REPORT => Self::ClockReport(d(kind, data)?),
            ev::MODEL_CALL => Self::ModelCall(d(kind, data)?),
            ev::ERROR => Self::Error(d(kind, data)?),
            ev::LIVE_STATE => Self::LiveState(d(kind, data)?),
            ev::LIVE_TRANSCRIPT => Self::LiveTranscript(d(kind, data)?),
            ev::LIVE_ACTIVITY => Self::LiveActivity(d(kind, data)?),
            ev::AX_QUERY => Self::AxQuery(d(kind, data)?),
            other if CLIENT_TO_BRAIN.contains(&other) => {
                return Err(format!("{other} goes client to brain"));
            }
            other => return Err(format!("unknown event {other}")),
        })
    }

    /// Parse one brain text frame.
    pub fn parse(text: &str) -> Result<Self, String> {
        let env = Envelope::decode(text).map_err(|e| format!("bad envelope: {e}"))?;
        Self::decode(&env.kind, env.data)
    }

    /// The event name on the wire.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::SessionCreated(_) => ev::SESSION_CREATED,
            Self::LabelUpdated(_) => ev::LABEL_UPDATED,
            Self::Commands(_) => ev::COMMANDS,
            Self::SafetyStarted(_) => ev::SAFETY_STARTED,
            Self::SafetyFinished(_) => ev::SAFETY_FINISHED,
            Self::ConfirmRequest(_) => ev::CONFIRM_REQUEST,
            Self::DriveRequest(_) => ev::DRIVE_REQUEST,
            Self::DriveAnswered(_) => ev::DRIVE_ANSWERED,
            Self::DriveTask(_) => ev::DRIVE_TASK,
            Self::InkDraw(_) => ev::INK_DRAW,
            Self::Say(_) => ev::SAY,
            Self::SayPartial(_) => ev::SAY_PARTIAL,
            Self::TaskUpdated(_) => ev::TASK_UPDATED,
            Self::ClockReport(_) => ev::CLOCK_REPORT,
            Self::ModelCall(_) => ev::MODEL_CALL,
            Self::Error(_) => ev::ERROR,
            Self::LiveState(_) => ev::LIVE_STATE,
            Self::LiveTranscript(_) => ev::LIVE_TRANSCRIPT,
            Self::LiveActivity(_) => ev::LIVE_ACTIVITY,
            Self::AxQuery(_) => ev::AX_QUERY,
        }
    }
}

/// One brain envelope as JSON text: brain frames always carry `id`, `session`, and `ts`.
pub fn encode_brain(
    kind: &str,
    id: &str,
    session: &str,
    ts: f64,
    data: &impl Serialize,
) -> Result<String, String> {
    if !BRAIN_TO_CLIENT.contains(&kind) {
        return Err(format!("not a brain event: {kind}"));
    }
    let env = Envelope {
        kind: kind.to_string(),
        id: Some(id.to_string()),
        session: Some(session.to_string()),
        ts,
        data: JsonValue::from_value(data).map_err(|e| e.to_string())?,
    };
    env.encoded().map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_capture_and_platform_helpers() {
        assert_eq!(Mode::default(), Mode::DryRun);
        assert_eq!(Mode::parse("dry-run"), Some(Mode::DryRun));
        assert_eq!(Mode::parse("guide"), Some(Mode::Guide));
        assert_eq!(Mode::parse("nope"), None);
        assert!(Mode::DryRun.posts_nothing());
        assert!(Mode::Guide.posts_nothing());
        assert!(!Mode::Background.posts_nothing());
        assert!(!Mode::Drive.posts_nothing());

        assert_eq!(Capture::resolve(None, None), Some(Capture::Screen));
        assert_eq!(Capture::resolve(None, Some("Safari")), Some(Capture::App));
        assert_eq!(
            Capture::resolve(Some("screen"), Some("Safari")),
            Some(Capture::Screen)
        );
        assert_eq!(Capture::resolve(Some("bogus"), None), None);
        assert!(Capture::App.guards_frames(Some("Safari")));
        assert!(!Capture::App.guards_frames(None));
        assert!(!Capture::Screen.restricts_clicks(Some("Safari")));

        assert_eq!(platform_of("freefall-windows/0.3"), Some("windows"));
        assert_eq!(platform_of("freefall-linux/0.3"), Some("linux"));
        assert_eq!(platform_of("freefall-windows-extra/0.3"), None);
        assert_eq!(platform_of("custom"), None);
        assert!(PLATFORMS.contains(&"macos"));
    }

    #[test]
    fn live_providers_and_speech_models() {
        assert_eq!(
            live_providers::for_app(Some("openai-realtime:v1")),
            "openai-realtime:v1"
        );
        assert_eq!(live_providers::for_app(Some("GEMINI:live")), "GEMINI:live");
        assert_eq!(
            live_providers::for_app(Some("qwen-omni:stub")),
            live_providers::APP_DEFAULT
        );
        assert_eq!(live_providers::for_app(None), live_providers::APP_DEFAULT);

        assert!(LocalSpeechModel::named(Some("parakeet:v3")).is_some());
        assert!(LocalSpeechModel::named(Some("unknown")).is_none());
        assert_eq!(
            LocalSpeechModel::status("whisper:small ready"),
            Some(("whisper:small", SpeechModelState::Ready))
        );
        assert_eq!(LocalSpeechModel::status("unknown ready"), None);
        assert_eq!(
            SpeechModelState::parse_line("progress 1.5"),
            Some(SpeechModelState::Downloading(1.0))
        );
        assert_eq!(
            SpeechModelState::parse_line("progress -0.2"),
            Some(SpeechModelState::Downloading(0.0))
        );
        assert_eq!(
            SpeechModelState::removal_error(true, &["error nope".into()]),
            None
        );
        assert_eq!(
            SpeechModelState::removal_error(false, &["info".into(), "error busy".into()]),
            Some("busy".to_string())
        );
    }

    #[test]
    fn json_parser_and_formatter_edge_cases() {
        let parsed =
            JsonValue::parse(r#"{"z":"a/b","a":[true,false,null,-12,3.5,"\uD83D\uDE00"]}"#)
                .unwrap();
        let encoded = parsed.to_json_string().unwrap();
        // Sorted keys, unescaped slash, surrogate pair decoded to UTF-8.
        assert_eq!(
            encoded,
            "{\"a\":[true,false,null,-12,3.5,\"\u{1F600}\"],\"z\":\"a/b\"}"
        );

        assert!(JsonValue::parse("01").is_err());
        assert!(JsonValue::parse("[1,]").is_err());
        assert!(JsonValue::parse(r#"{"a":1,}"#).is_err());
        assert!(JsonValue::parse("\"raw\nnewline\"").is_err());
        assert!(JsonValue::parse(r#""\uD800""#).is_err());
        assert!(JsonValue::parse("null trailing").is_err());
        assert!(JsonValue::Float(f64::NAN).to_json_string().is_err());

        let deep = "[".repeat(MAX_JSON_DEPTH + 2) + &"]".repeat(MAX_JSON_DEPTH + 2);
        assert!(JsonValue::parse(&deep).is_err());
    }

    #[test]
    fn envelope_new_id_and_round_trip() {
        let id = Envelope::new_id();
        assert!(id.starts_with("evt_"));
        assert_eq!(id.len(), 24);

        let env = Envelope::new(
            ev::SAY,
            Some("sess_1".to_string()),
            12.5,
            JsonValue::from_value(&SayEvent {
                text: "hi/there".to_string(),
            })
            .unwrap(),
        );
        let wire = env.encoded().unwrap();
        assert!(wire.contains("\"type\":\"say\""));
        assert!(wire.contains("hi/there"));
        let back = Envelope::decode(&wire).unwrap();
        assert_eq!(back, env);
        let say: SayEvent = back.payload().unwrap();
        assert_eq!(say.text, "hi/there");
    }

    #[test]
    fn client_events_decode_and_reject_unknown_fields() {
        let session = SessionCreate::for_app(
            app_info::CLIENT_NAME,
            vec![Display::new(1, 1440.0, 900.0, 2.0, 0.0, 0.0)],
            Mode::Background,
            "cg",
            Some("Safari".to_string()),
            Capture::App,
            true,
            Some(
                app_info::CAPABILITIES
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            Platform::Macos,
        );
        assert_eq!(session.modes, vec![Mode::DryRun, Mode::Background]);
        assert_eq!(session.confirmations, None);
        let json = encode_client(ev::SESSION_CREATE, Some("s1"), 1.0, 7, &session).unwrap();
        let incoming = Incoming::parse(&json).unwrap();
        assert_eq!(incoming.id.as_deref(), Some("evt_0000000000000007"));
        assert_eq!(incoming.event.kind(), ev::SESSION_CREATE);
        assert_eq!(incoming.event, ClientEvent::SessionCreate(session));

        // Unknown field rejected by deny_unknown_fields.
        let bad = r#"{"type":"session.create","ts":1,"data":{"modes":["dry-run"],"mode":"dry-run","extra":1}}"#;
        assert!(Incoming::parse(bad).is_err());

        // Empty payloads accept {} and reject extras.
        assert_eq!(
            Incoming::parse(r#"{"type":"input.audio.end","ts":2,"data":{}}"#)
                .unwrap()
                .event,
            ClientEvent::InputAudioEnd
        );
        assert!(Incoming::parse(r#"{"type":"live.stop","ts":2,"data":{"x":true}}"#).is_err());

        // TaskId accepts int or string.
        match Incoming::parse(r#"{"type":"task.activate","ts":3,"data":{"task_id":42}}"#)
            .unwrap()
            .event
        {
            ClientEvent::TaskActivate(a) => assert_eq!(a.task_id, TaskId::Int(42)),
            other => panic!("unexpected {other:?}"),
        }
        match Incoming::parse(r#"{"type":"task.finish","ts":3,"data":{"task_id":"t-9"}}"#)
            .unwrap()
            .event
        {
            ClientEvent::TaskFinish(a) => assert_eq!(a.task_id, TaskId::Str("t-9".into())),
            other => panic!("unexpected {other:?}"),
        }

        // Brain event rejected on client decoder.
        assert!(ClientEvent::decode(ev::SAY, JsonValue::Object(JsonMap::new())).is_err());
        assert!(ClientEvent::decode("nope.event", JsonValue::Object(JsonMap::new())).is_err());

        // InputNack kebab-case scope.
        match Incoming::parse(
            r#"{"type":"computer.input.nack","ts":4,"data":{"scope":"user-input","cmd_ids":["c1"],"released":["shift"]}}"#,
        )
        .unwrap()
        .event
        {
            ClientEvent::InputNack(n) => assert_eq!(n.scope, NackScope::UserInput),
            other => panic!("unexpected {other:?}"),
        }

        // RoutinesSet round-trip.
        let routines = RoutinesSet {
            routines: vec![Routine {
                name: "open-mail".into(),
                plan: RoutinePlan {
                    request: "check mail".into(),
                    target: "Mail".into(),
                    steps: vec![RoutineStep {
                        action: RoutineAction::Press,
                        role: Some("button".into()),
                        label: Some("Get Mail".into()),
                        word: None,
                    }],
                },
            }],
        };
        let wire = encode_client(ev::ROUTINES_SET, Some("s"), 5.0, 9, &routines).unwrap();
        assert_eq!(
            Incoming::parse(&wire).unwrap().event,
            ClientEvent::RoutinesSet(routines)
        );
    }

    #[test]
    fn client_state_and_draw_event_helpers() {
        let st = ClientState::with_focus(
            vec![],
            Some("Notes".into()),
            10.0,
            20.0,
            Some(("button".into(), "Save".into())),
            Some("   ".into()),
            Some("c1".into()),
            Some("com.apple.Notes".into()),
        );
        assert_eq!(st.ax_focus.as_ref().unwrap().context, None);
        assert_eq!(
            st.ax_focus.as_ref().unwrap().bundle.as_deref(),
            Some("com.apple.Notes")
        );

        let ids: Vec<String> = (0..40).map(|i| format!("d{i}")).collect();
        let draw = DrawEvent::new(DrawKind::Cleared, ids, true);
        assert_eq!(draw.ids.as_ref().unwrap().len(), DrawEvent::MAX_IDS);
        assert_eq!(draw.by, Some(DrawBy::User));
        let empty = DrawEvent::new(DrawKind::Paused, vec![], false);
        assert_eq!(empty.ids, None);
        assert_eq!(empty.by, Some(DrawBy::Client));
    }

    #[test]
    fn brain_events_encode_and_parse() {
        // Commands batch frame_seq fills missing command frame_seq only.
        let text = r#"{"type":"computer.commands","id":"e1","session":"s1","ts":10,"data":{"frame_seq":7,"cmds":[{"cmd_id":"c1","line":"click 1 2","mode":"dry-run","target":{"x":1,"y":2}},{"cmd_id":"c2","line":"scroll down 3","frame_seq":5,"activate":true}]}}"#;
        match BrainEvent::parse(text).unwrap() {
            BrainEvent::Commands(batch) => {
                assert_eq!(batch.cmds[0].frame_seq, Some(7));
                assert_eq!(batch.cmds[1].frame_seq, Some(5));
                assert_eq!(batch.cmds[1].activate, Some(true));
                let encoded = JsonValue::serialize_to_string(&batch.cmds[0]).unwrap();
                assert!(!encoded.contains("activate"));
            }
            other => panic!("unexpected {other:?}"),
        }

        // TaskUpdated lenient decoding (numeric task_id, single string notes, missing title).
        let t_text = r#"{"type":"task.updated","data":{"task_id":12,"state":"active","notes":"step one","origin":"user"}}"#;
        match BrainEvent::parse(t_text).unwrap() {
            BrainEvent::TaskUpdated(t) => {
                assert_eq!(t.task_id, "12");
                assert_eq!(t.title, "");
                assert_eq!(t.notes, Some(vec!["step one".to_string()]));
                assert!(t.started_by_user());
            }
            other => panic!("unexpected {other:?}"),
        }

        // encode_brain checks direction and emits LiveTranscript `final` rename.
        let tx = LiveTranscript {
            role: Speaker::Agent,
            text: "Done".into(),
            is_final: Some(true),
        };
        let wire = encode_brain(ev::LIVE_TRANSCRIPT, "e2", "s1", 11.0, &tx).unwrap();
        assert!(wire.contains("\"final\":true"));
        assert!(!wire.contains("is_final"));
        match BrainEvent::parse(&wire).unwrap() {
            BrainEvent::LiveTranscript(decoded) => assert_eq!(decoded, tx),
            other => panic!("unexpected {other:?}"),
        }

        assert!(encode_brain(ev::SESSION_CREATE, "e3", "s1", 1.0, &Empty {}).is_err());

        // LabelUpdated known fallback.
        let lbl = LabelUpdated {
            label: "Waiting for you".into(),
            detail: None,
        };
        assert_eq!(lbl.known(), AgentLabel::Waiting);
        let unknown_lbl = LabelUpdated {
            label: "Custom".into(),
            detail: None,
        };
        assert_eq!(unknown_lbl.known(), AgentLabel::Working);

        // SafetyEvent, ClockReport, InkDraw, LiveActivity, ModelCall round-trip.
        let safety = SafetyEvent {
            cmd_id: "c1".into(),
            risk: Some(0.2),
            outcome: Some(SafetyOutcome::Allow),
            reason: None,
            target: Some(SafetyTarget {
                x: 5.0,
                y: 6.0,
                display: Some(1),
            }),
            frame_seq: Some(3),
            withdrawn: None,
        };
        let s_wire = encode_brain(ev::SAFETY_STARTED, "e4", "s1", 12.0, &safety).unwrap();
        assert_eq!(
            BrainEvent::parse(&s_wire).unwrap(),
            BrainEvent::SafetyStarted(safety)
        );
    }
}
