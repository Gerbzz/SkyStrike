//! Dual-protocol JSON-RPC 2.0 MCP transport kernel:
//!
//! - Stateful (`2024-11-05`..`2025-11-25`) and stateless (`2026-07-28` `state_handle`,
//!   `server/discover` with `ttlMs: 0` & `cacheScope: "private"`) protocol selection.
//! - Pre-deserialization rejection of policy-override keys (`skip_review`, `bypass_review`,
//!   `auto_confirm`, `force_allow`, `unattended`, `review_policy`, `review_override`, `reduced`).
//! - Pure-Rust `Arc<Semaphore>` enforcing a strict **32 MiB Base64 backpressure budget**
//!   acquired *before* Base64 string allocation and held until wire delivery completes.
//! - Biased [`PriorityControlLane`] guaranteeing `session_stop`, `release`/`release_all`,
//!   and `session_status(get_result)` preempt normal/image traffic without starvation.
//! - `request_id` mutation deduplication, replay, conflict detection, and `wait_ms`
//!   long-poll lookup wired directly into Wave A's [`IdempotencyLedger`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::authority::StrikeError;
use crate::ledger::json_codec::{
    JsonValue, canonical_request_hash, parse_json_str, write_canonical_value,
};
use crate::ledger::{
    IdempotencyConfig, IdempotencyJoinResult, IdempotencyLedger, IdempotencyOutcome,
};

/// Stateless MCP protocol version supporting `state_handle` and `server/discover`.
pub const PROTOCOL_MODERN: &str = "2026-07-28";
/// Default legacy stateful MCP protocol version.
pub const PROTOCOL_LEGACY: &str = "2025-11-25";
/// Supported versions advertised by `server/discover` (newest first).
pub const SUPPORTED_VERSIONS: [&str; 2] = [PROTOCOL_MODERN, PROTOCOL_LEGACY];
/// Legacy protocol versions negotiated by `initialize`.
pub const SUPPORTED_LEGACY_VERSIONS: [&str; 4] =
    ["2024-11-05", "2025-03-26", "2025-06-18", PROTOCOL_LEGACY];

/// Stateless MCP metadata keys.
pub const META_PROTOCOL_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
pub const META_CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
pub const META_CLIENT_INFO: &str = "io.modelcontextprotocol/clientInfo";
pub const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

/// Hard global Base64 output backpressure ceiling (`32 MiB`).
pub const MAX_QUEUED_BASE64_BYTES: usize = 32 * 1024 * 1024;
/// Bounded per-lane request queue depth.
pub const MAX_QUEUED_PER_LANE: usize = 32;
/// Bounded window for busy replies when normal queue saturates.
pub const MAX_BUSY_REPLIES: usize = MAX_QUEUED_PER_LANE * 2;
/// Bounded window reserving delivery slots for priority control replies.
pub const MAX_CONTROL_REPLIES: usize = MAX_BUSY_REPLIES + MAX_QUEUED_PER_LANE;
/// Maximum concurrent long-poll `session_status(get_result, wait_ms > 0)` waiters per scope.
pub const MAX_CONCURRENT_WAITS: usize = 4;
/// Maximum active stateless client handles retained on one transport.
pub const MAX_STATE_HANDLES: usize = 128;

/// Policy-override argument keys rejected strictly BEFORE deserialization.
pub const FORBIDDEN_POLICY_OVERRIDE_KEYS: &[&str] = &[
    "skip_review",
    "bypass_review",
    "auto_confirm",
    "force_allow",
    "unattended",
    "review_policy",
    "review_override",
    "reduced",
];

// ============================================================================
// JSON-RPC & JsonValue Helpers (zero external JSON crate required)
// ============================================================================

/// Constructs a `JsonValue::String`.
#[inline]
pub fn jstr(s: impl Into<String>) -> JsonValue {
    JsonValue::String(s.into())
}

/// Constructs a `JsonValue::UInt`.
#[inline]
pub const fn ju64(v: u64) -> JsonValue {
    JsonValue::UInt(v)
}

/// Constructs a `JsonValue::Int`.
#[inline]
pub const fn ji64(v: i64) -> JsonValue {
    if v >= 0 {
        JsonValue::UInt(v as u64)
    } else {
        JsonValue::Int(v)
    }
}

/// Constructs a `JsonValue::Bool`.
#[inline]
pub const fn jbool(v: bool) -> JsonValue {
    JsonValue::Bool(v)
}

/// Constructs a `JsonValue::Array`.
#[inline]
pub fn jarr(items: Vec<JsonValue>) -> JsonValue {
    JsonValue::Array(items)
}

/// Constructs a `JsonValue::Object` from `(key, value)` pairs.
#[inline]
pub fn jobj<const N: usize>(pairs: [(&str, JsonValue); N]) -> JsonValue {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_owned(), v);
    }
    JsonValue::Object(map)
}

/// Returns `Some(&BTreeMap)` when `v` is a JSON object.
#[inline]
pub fn as_object(v: &JsonValue) -> Option<&BTreeMap<String, JsonValue>> {
    match v {
        JsonValue::Object(m) => Some(m),
        _ => None,
    }
}

/// Returns `Some(&mut BTreeMap)` when `v` is a JSON object.
#[inline]
pub fn as_object_mut(v: &mut JsonValue) -> Option<&mut BTreeMap<String, JsonValue>> {
    match v {
        JsonValue::Object(m) => Some(m),
        _ => None,
    }
}

/// Returns `Some(&[JsonValue])` when `v` is a JSON array.
#[inline]
pub fn as_array(v: &JsonValue) -> Option<&[JsonValue]> {
    match v {
        JsonValue::Array(a) => Some(a),
        _ => None,
    }
}

/// Returns `Some(&mut Vec<JsonValue>)` when `v` is a JSON array.
#[inline]
pub fn as_array_mut(v: &mut JsonValue) -> Option<&mut Vec<JsonValue>> {
    match v {
        JsonValue::Array(a) => Some(a),
        _ => None,
    }
}

/// Returns `Some(u64)` when `v` is a non-negative JSON integer.
#[inline]
pub fn as_u64(v: &JsonValue) -> Option<u64> {
    match v {
        JsonValue::UInt(u) => Some(*u),
        JsonValue::Int(i) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

/// Returns `Some(bool)` when `v` is a JSON boolean.
#[inline]
pub fn as_bool(v: &JsonValue) -> Option<bool> {
    match v {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }
}

/// Serializes `value` as a single compact JSON line (no trailing newline).
pub fn to_compact_json(value: &JsonValue) -> Result<String, StrikeError> {
    let mut out = String::new();
    write_canonical_value(value, &mut out)?;
    Ok(out)
}

/// Serializes `value` as deterministic 2-space pretty-printed JSON.
pub fn to_pretty_json(value: &JsonValue) -> Result<String, StrikeError> {
    let mut out = String::new();
    write_pretty_value(value, 0, &mut out)?;
    Ok(out)
}

fn write_pretty_value(
    value: &JsonValue,
    indent: usize,
    out: &mut String,
) -> Result<(), StrikeError> {
    match value {
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::UInt(_)
        | JsonValue::Float(_)
        | JsonValue::String(_) => write_canonical_value(value, out),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push_str("[\n");
            let next = indent + 2;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                for _ in 0..next {
                    out.push(' ');
                }
                write_pretty_value(item, next, out)?;
            }
            out.push('\n');
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
            Ok(())
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push_str("{\n");
            let next = indent + 2;
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                for _ in 0..next {
                    out.push(' ');
                }
                write_canonical_value(&JsonValue::String(k.clone()), out)?;
                out.push_str(": ");
                write_pretty_value(v, next, out)?;
            }
            out.push('\n');
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
            Ok(())
        }
    }
}

/// Validates a JSON-RPC 2.0 request ID (`string` or integer, never `null`/object/array/float).
pub fn is_valid_rpc_id(id: &JsonValue) -> bool {
    matches!(
        id,
        JsonValue::String(_) | JsonValue::Int(_) | JsonValue::UInt(_)
    )
}

/// Builds a standard JSON-RPC 2.0 error object `{ code, message }`.
pub fn rpc_error(code: i32, message: impl Into<String>) -> JsonValue {
    jobj([("code", ji64(i64::from(code))), ("message", jstr(message))])
}

/// Builds a JSON-RPC 2.0 error object with structured `data`.
pub fn rpc_error_with_data(code: i32, message: impl Into<String>, data: JsonValue) -> JsonValue {
    jobj([
        ("code", ji64(i64::from(code))),
        ("message", jstr(message)),
        ("data", data),
    ])
}

/// Builds the canonical busy JSON-RPC error (`-32002`).
pub fn rpc_busy() -> JsonValue {
    rpc_error_with_data(
        -32002,
        "Connection busy. Retry after a pending request finishes.",
        jobj([("state", jstr("busy"))]),
    )
}

/// Builds the canonical blocked session JSON-RPC error (`-32001`).
pub fn rpc_blocked(state: &str, detail: &str) -> JsonValue {
    rpc_error_with_data(-32001, detail, jobj([("state", jstr(state))]))
}

/// Builds a JSON-RPC 2.0 success envelope `{ jsonrpc: "2.0", id, result }`.
pub fn rpc_success_envelope(id: JsonValue, result: JsonValue) -> JsonValue {
    jobj([("jsonrpc", jstr("2.0")), ("id", id), ("result", result)])
}

/// Builds a JSON-RPC 2.0 error envelope `{ jsonrpc: "2.0", id, error }`.
pub fn rpc_error_envelope(id: JsonValue, error: JsonValue) -> JsonValue {
    jobj([("jsonrpc", jstr("2.0")), ("id", id), ("error", error)])
}

/// Server identity reported in `initialize` and stateless `_meta`.
pub fn server_info() -> JsonValue {
    jobj([
        ("name", jstr("skystrike")),
        ("version", jstr(env!("CARGO_PKG_VERSION"))),
    ])
}

/// Stateless `server/discover` result payload (`ttlMs: 0`, `cacheScope: "private"`).
pub fn discovery_payload() -> JsonValue {
    jobj([
        (
            "supportedVersions",
            jarr(SUPPORTED_VERSIONS.iter().map(|v| jstr(*v)).collect()),
        ),
        ("capabilities", jobj([("tools", jobj([]))])),
        (
            "instructions",
            jstr(
                "Call desktop_observe first to acquire a private state_handle, then pass state_handle to subsequent SkyStrike tool calls.",
            ),
        ),
    ])
}

// ============================================================================
// Dual-Protocol Selection (Stateful 2025-11-25 + Stateless 2026-07-28)
// ============================================================================

/// Opaque server-issued client scope identifier for stateless `2026-07-28` MCP calls.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateHandle(pub String);

impl StateHandle {
    /// Validates and wraps a client `state_handle` token.
    pub fn parse(raw: &str) -> Result<Self, JsonValue> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.len() != raw.len()
            || trimmed.len() > 128
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err(rpc_error(-32602, "Invalid state_handle"));
        }
        Ok(Self(trimmed.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Connection protocol state selected on the first discriminating request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum McpProtocolState {
    /// Not yet locked; legacy clients may invoke `initialize` or tools directly,
    /// while stateless clients invoke `server/discover` or include `2026-07-28` metadata.
    #[default]
    Unspecified,
    /// Locked to legacy stateful MCP (`2024-11-05`..`2025-11-25`).
    Initialized,
    /// Locked to stateless MCP (`2026-07-28`) with per-client `state_handle` scoping.
    Stateless,
}

/// Wire framing scope associated with an individual decoded JSON-RPC request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolScope {
    Legacy,
    Stateless(Option<StateHandle>),
}

impl ProtocolScope {
    /// Returns the attached stateless [`StateHandle`], if present.
    pub fn handle(&self) -> Option<&StateHandle> {
        match self {
            Self::Legacy => None,
            Self::Stateless(handle) => handle.as_ref(),
        }
    }

    /// Returns `true` when this request uses the stateless `2026-07-28` wire protocol.
    pub const fn is_stateless(&self) -> bool {
        matches!(self, Self::Stateless(_))
    }

    /// Formats a failure envelope, attaching `error.data.state_handle` when stateless.
    pub fn failure_envelope(&self, id: JsonValue, mut error: JsonValue) -> JsonValue {
        if let Some(handle) = self.handle()
            && let Some(err_obj) = as_object_mut(&mut error)
        {
            let data = err_obj.entry("data".to_owned()).or_insert_with(|| jobj([]));
            if let Some(data_obj) = as_object_mut(data) {
                data_obj.insert("state_handle".to_owned(), jstr(handle.as_str()));
            }
        }
        rpc_error_envelope(id, error)
    }

    /// Stable string scope namespace for [`IdempotencyLedger`] partitioning.
    pub fn ledger_scope(&self) -> String {
        match self {
            Self::Legacy => "mcp:legacy".to_owned(),
            Self::Stateless(Some(h)) => format!("mcp:stateless:{}", h.as_str()),
            Self::Stateless(None) => "mcp:stateless:unbound".to_owned(),
        }
    }
}

impl McpProtocolState {
    /// Negotiates protocol mode and validates stateless `2026-07-28` metadata before scheduling.
    ///
    /// If `state_handle` is passed inside `params.arguments`, it is validated and removed from
    /// `params.arguments` so strict tool schema parsers never reject it as an unknown field.
    pub fn select(&mut self, request: &mut JsonValue) -> Result<ProtocolScope, JsonValue> {
        let method = request
            .get("method")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let params = request.get("params");

        if method == "initialize" {
            if params.is_none() || params.is_some_and(|p| as_object(p).is_some()) {
                *self = Self::Initialized;
            }
            return Ok(ProtocolScope::Legacy);
        }

        let meta = params.and_then(|p| p.get("_meta"));
        let args = params.and_then(|p| p.get("arguments"));
        let explicit_stateless = meta.is_some_and(|m| {
            [
                META_PROTOCOL_VERSION,
                META_CLIENT_CAPABILITIES,
                META_CLIENT_INFO,
                "state_handle",
            ]
            .iter()
            .any(|k| m.get(k).is_some())
        }) || params.is_some_and(|p| p.get("state_handle").is_some())
            || args.is_some_and(|a| a.get("state_handle").is_some());

        if method != "server/discover"
            && !explicit_stateless
            && (matches!(self, Self::Initialized)
                || (matches!(self, Self::Unspecified) && meta.is_none()))
        {
            return Ok(ProtocolScope::Legacy);
        }

        // Once a non-initialized connection speaks stateless MCP, never fall back to legacy.
        if !matches!(self, Self::Initialized) {
            *self = Self::Stateless;
        }

        let invalid_meta = || rpc_error(-32602, "Invalid or missing MCP request metadata");
        let meta_obj = meta.and_then(as_object).ok_or_else(invalid_meta)?;
        let version = meta_obj
            .get(META_PROTOCOL_VERSION)
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(invalid_meta)?;
        if version != PROTOCOL_MODERN {
            return Err(rpc_error_with_data(
                -32022,
                "Unsupported protocol version",
                jobj([
                    (
                        "supported",
                        jarr(SUPPORTED_VERSIONS.iter().map(|v| jstr(*v)).collect()),
                    ),
                    ("requested", jstr(version)),
                ]),
            ));
        }

        if !meta_obj
            .get(META_CLIENT_CAPABILITIES)
            .is_some_and(|c| as_object(c).is_some())
        {
            return Err(invalid_meta());
        }
        if let Some(info) = meta_obj.get(META_CLIENT_INFO) {
            let valid_info = as_object(info).is_some_and(|obj| {
                obj.get("name").and_then(JsonValue::as_str).is_some()
                    && obj.get("version").and_then(JsonValue::as_str).is_some()
            });
            if !valid_info {
                return Err(invalid_meta());
            }
        }

        let candidates = [
            args.and_then(|a| a.get("state_handle")),
            params.and_then(|p| p.get("state_handle")),
            meta.and_then(|m| m.get("state_handle")),
        ];
        let mut handle: Option<StateHandle> = None;
        for val in candidates.into_iter().flatten() {
            if handle.is_some() {
                return Err(rpc_error(-32602, "Supply state_handle only once"));
            }
            let raw = val
                .as_str()
                .ok_or_else(|| rpc_error(-32602, "Invalid state_handle"))?;
            handle = Some(StateHandle::parse(raw)?);
        }

        // Remove `state_handle` from `params.arguments` so strict tool decoders succeed.
        if let Some(req_obj) = as_object_mut(request)
            && let Some(params_val) = req_obj.get_mut("params")
            && let Some(params_obj) = as_object_mut(params_val)
            && let Some(args_val) = params_obj.get_mut("arguments")
            && let Some(args_obj) = as_object_mut(args_val)
        {
            args_obj.remove("state_handle");
        }

        Ok(ProtocolScope::Stateless(handle))
    }
}

/// Stamps stateless `2026-07-28` completion metadata onto a JSON-RPC `result` object.
///
/// For `server/discover` and `tools/list`, sets `ttlMs: 0` and `cacheScope: "private"`
/// so no intermediate proxy or host caches capability snapshots across policy revisions.
pub fn complete_stateless_result(
    result: &mut JsonValue,
    method: &str,
    handle: Option<&StateHandle>,
) {
    let Some(obj) = as_object_mut(result) else {
        return;
    };
    obj.insert("resultType".to_owned(), jstr("complete"));
    let meta = obj.entry("_meta".to_owned()).or_insert_with(|| jobj([]));
    if let Some(meta_obj) = as_object_mut(meta) {
        meta_obj.insert(META_SERVER_INFO.to_owned(), server_info());
        if let Some(h) = handle {
            meta_obj.insert("state_handle".to_owned(), jstr(h.as_str()));
        }
    }
    if matches!(method, "server/discover" | "tools/list") {
        obj.insert("ttlMs".to_owned(), ju64(0));
        obj.insert("cacheScope".to_owned(), jstr("private"));
    }
}

/// Augments tool JSON schemas with `state_handle` when responding to stateless `tools/list`.
pub fn inject_state_handle_into_tools(tools: &mut JsonValue) {
    let Some(list) = as_array_mut(tools) else {
        return;
    };
    for tool in list {
        let Some(tool_obj) = as_object_mut(tool) else {
            continue;
        };
        let is_observe =
            tool_obj.get("name").and_then(JsonValue::as_str) == Some("desktop_observe");
        let Some(schema_obj) = tool_obj.get_mut("inputSchema").and_then(as_object_mut) else {
            continue;
        };
        let props = schema_obj
            .entry("properties".to_owned())
            .or_insert_with(|| jobj([]));
        if let Some(props_obj) = as_object_mut(props) {
            props_obj.insert(
                "state_handle".to_owned(),
                jobj([
                    ("type", jstr("string")),
                    (
                        "description",
                        jstr("Client handle returned by desktop_observe. Omit only on the initial desktop_observe call."),
                    ),
                ]),
            );
        }
        if !is_observe {
            let req = schema_obj
                .entry("required".to_owned())
                .or_insert_with(|| jarr(Vec::new()));
            if let Some(req_arr) = as_array_mut(req) {
                let already = req_arr.iter().any(|v| v.as_str() == Some("state_handle"));
                if !already {
                    req_arr.push(jstr("state_handle"));
                }
            }
        }
    }
}

// ============================================================================
// Pre-Deserialization Policy-Override Key Rejection
// ============================================================================

/// Scans `params.arguments` recursively BEFORE deserialization and rejects any object
/// containing a forbidden policy-override key (`skip_review`, `bypass_review`,
/// `auto_confirm`, `force_allow`, `unattended`, `review_policy`, `review_override`,
/// `reduced`).
///
/// Literal string values (such as text typed into an editor) are never rejected — only
/// JSON object property keys are checked.
pub fn reject_policy_override_keys(request: &JsonValue) -> Result<(), JsonValue> {
    if request.get("method").and_then(JsonValue::as_str) != Some("tools/call") {
        return Ok(());
    }
    let Some(args) = request.get("params").and_then(|p| p.get("arguments")) else {
        return Ok(());
    };
    if let Some(bad_key) = find_forbidden_key(args) {
        return Err(rpc_error_with_data(
            -32602,
            "Unsupported action policy override",
            jobj([("rejected_key", jstr(bad_key))]),
        ));
    }
    Ok(())
}

fn find_forbidden_key(value: &JsonValue) -> Option<&'static str> {
    match value {
        JsonValue::Object(map) => {
            for (k, v) in map {
                if let Some(&forbidden) = FORBIDDEN_POLICY_OVERRIDE_KEYS
                    .iter()
                    .find(|&&f| f.eq_ignore_ascii_case(k))
                {
                    return Some(forbidden);
                }
                if let Some(nested) = find_forbidden_key(v) {
                    return Some(nested);
                }
            }
            None
        }
        JsonValue::Array(items) => {
            for item in items {
                if let Some(nested) = find_forbidden_key(item) {
                    return Some(nested);
                }
            }
            None
        }
        _ => None,
    }
}

// ============================================================================
// Pure-Rust Arc<Semaphore> (32 MiB Base64 Backpressure Budget) + Base64 Codec
// ============================================================================

/// Errors produced by [`Semaphore`] permit acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SemaphoreError {
    #[error("semaphore is closed")]
    Closed,
    #[error("requested {requested} permits exceeds semaphore capacity {capacity}")]
    ExceedsCapacity { requested: usize, capacity: usize },
    #[error("insufficient permits available immediately")]
    NoPermits,
    #[error("timed out waiting for semaphore permits")]
    TimedOut,
}

struct SemaphoreInner {
    total: usize,
    available: usize,
    closed: bool,
    next_seq: u64,
    waiters: VecDeque<u64>,
}

/// Pure-Rust FIFO counting semaphore wrapped in `Arc<Semaphore>` to cap queued Base64
/// image allocations strictly within [`MAX_QUEUED_BASE64_BYTES`] (32 MiB).
pub struct Semaphore {
    inner: Mutex<SemaphoreInner>,
    cvar: Condvar,
}

impl std::fmt::Debug for Semaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("Semaphore")
            .field("total", &g.total)
            .field("available", &g.available)
            .field("closed", &g.closed)
            .field("waiters", &g.waiters.len())
            .finish()
    }
}

/// RAII permit returning its reserved byte budget to [`Semaphore`] automatically on `Drop`.
pub struct OwnedSemaphorePermit {
    sem: Arc<Semaphore>,
    permits: usize,
}

impl OwnedSemaphorePermit {
    /// Returns the number of permits (bytes) held by this guard.
    #[inline]
    pub const fn permits(&self) -> usize {
        self.permits
    }
}

impl std::fmt::Debug for OwnedSemaphorePermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedSemaphorePermit")
            .field("permits", &self.permits)
            .finish()
    }
}

impl Drop for OwnedSemaphorePermit {
    fn drop(&mut self) {
        if self.permits == 0 {
            return;
        }
        let mut g = self.sem.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.available = g.available.saturating_add(self.permits).min(g.total);
        self.permits = 0;
        self.sem.cvar.notify_all();
    }
}

impl Semaphore {
    /// Creates a new semaphore with `permits` total capacity.
    pub fn new(permits: usize) -> Self {
        Self {
            inner: Mutex::new(SemaphoreInner {
                total: permits,
                available: permits,
                closed: false,
                next_seq: 1,
                waiters: VecDeque::new(),
            }),
            cvar: Condvar::new(),
        }
    }

    /// Creates the default 32 MiB Base64 image budget semaphore.
    pub fn new_base64_budget() -> Arc<Self> {
        Arc::new(Self::new(MAX_QUEUED_BASE64_BYTES))
    }

    /// Total configured permit capacity.
    pub fn total_permits(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).total
    }

    /// Currently unreserved permits.
    pub fn available_permits(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .available
    }

    /// Returns `true` after [`Self::close`] has been invoked.
    pub fn is_closed(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    /// Closes the semaphore, waking all blocked acquirers with [`SemaphoreError::Closed`].
    pub fn close(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        self.cvar.notify_all();
    }

    /// Attempts to acquire `n` owned permits immediately without blocking.
    pub fn try_acquire_many_owned(
        self: &Arc<Self>,
        n: usize,
    ) -> Result<OwnedSemaphorePermit, SemaphoreError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err(SemaphoreError::Closed);
        }
        if n > g.total {
            return Err(SemaphoreError::ExceedsCapacity {
                requested: n,
                capacity: g.total,
            });
        }
        if !g.waiters.is_empty() || g.available < n {
            return Err(SemaphoreError::NoPermits);
        }
        g.available -= n;
        Ok(OwnedSemaphorePermit {
            sem: Arc::clone(self),
            permits: n,
        })
    }

    /// Blocks in FIFO order until `n` owned permits are acquired or the semaphore closes.
    pub fn acquire_many_owned(
        self: &Arc<Self>,
        n: usize,
    ) -> Result<OwnedSemaphorePermit, SemaphoreError> {
        self.acquire_many_owned_inner(n, None)
    }

    /// Blocks in FIFO order until `n` owned permits are acquired, `timeout` elapses, or closed.
    pub fn acquire_many_owned_timeout(
        self: &Arc<Self>,
        n: usize,
        timeout: Duration,
    ) -> Result<OwnedSemaphorePermit, SemaphoreError> {
        self.acquire_many_owned_inner(n, Some(Instant::now() + timeout))
    }

    fn acquire_many_owned_inner(
        self: &Arc<Self>,
        n: usize,
        deadline: Option<Instant>,
    ) -> Result<OwnedSemaphorePermit, SemaphoreError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err(SemaphoreError::Closed);
        }
        if n > g.total {
            return Err(SemaphoreError::ExceedsCapacity {
                requested: n,
                capacity: g.total,
            });
        }
        if g.waiters.is_empty() && g.available >= n {
            g.available -= n;
            return Ok(OwnedSemaphorePermit {
                sem: Arc::clone(self),
                permits: n,
            });
        }
        let seq = g.next_seq;
        g.next_seq = g.next_seq.saturating_add(1);
        g.waiters.push_back(seq);

        loop {
            if g.closed {
                remove_waiter(&mut g.waiters, seq);
                self.cvar.notify_all();
                return Err(SemaphoreError::Closed);
            }
            let is_head = g.waiters.front().copied() == Some(seq);
            if is_head && g.available >= n {
                g.waiters.pop_front();
                g.available -= n;
                self.cvar.notify_all();
                return Ok(OwnedSemaphorePermit {
                    sem: Arc::clone(self),
                    permits: n,
                });
            }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    remove_waiter(&mut g.waiters, seq);
                    self.cvar.notify_all();
                    return Err(SemaphoreError::TimedOut);
                }
                let remaining = dl.saturating_duration_since(now);
                let (guard, _) = self
                    .cvar
                    .wait_timeout(g, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                g = guard;
            } else {
                g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

fn remove_waiter(waiters: &mut VecDeque<u64>, seq: u64) {
    if let Some(pos) = waiters.iter().position(|&w| w == seq) {
        waiters.remove(pos);
    }
}

/// Computes exact padded RFC 4648 Base64 length for `raw_len` bytes, returning `None` on overflow.
#[inline]
pub const fn base64_encoded_len(raw_len: usize) -> Option<usize> {
    let Some(chunks) = raw_len.checked_add(2) else {
        return None;
    };
    (chunks / 3).checked_mul(4)
}

/// Pure-Rust RFC 4648 standard Base64 encoder with `=` padding.
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let cap = base64_encoded_len(input.len()).unwrap_or(0);
    let mut out = String::with_capacity(cap);
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Reserves exact Base64 byte permits on `budget` *BEFORE* allocating the Base64 string.
///
/// Rejects images whose encoded length exceeds `budget.total_permits()` (`32 MiB` default).
pub fn encode_base64_with_budget(
    budget: &Arc<Semaphore>,
    raw_bytes: &[u8],
    timeout: Option<Duration>,
) -> Result<(String, OwnedSemaphorePermit), JsonValue> {
    let encoded_len = base64_encoded_len(raw_bytes.len())
        .filter(|&len| len <= budget.total_permits())
        .ok_or_else(|| rpc_error(-32603, "Image exceeds the 32 MiB Base64 output budget"))?;

    let permit = match timeout {
        Some(Duration::ZERO) => budget.try_acquire_many_owned(encoded_len),
        Some(dur) => budget.acquire_many_owned_timeout(encoded_len, dur),
        None => budget.acquire_many_owned(encoded_len),
    }
    .map_err(|err| match err {
        SemaphoreError::NoPermits | SemaphoreError::TimedOut => rpc_busy(),
        SemaphoreError::ExceedsCapacity { .. } => {
            rpc_error(-32603, "Image exceeds the 32 MiB Base64 output budget")
        }
        SemaphoreError::Closed => rpc_error(-32603, "Image encoder budget closed"),
    })?;

    let encoded = encode_base64(raw_bytes);
    debug_assert_eq!(encoded.len(), encoded_len);
    Ok((encoded, permit))
}

// ============================================================================
// Biased Priority Control Lane
// ============================================================================

/// Scheduling priority tier enforcing biased preemption for safety-critical control calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LanePriority {
    /// Highest priority: `session_stop` immediately halts automation & releases held input.
    ControlStop = 0,
    /// Second highest: `desktop_act` `release` / `release_all` unwinds held keys/buttons.
    ControlRelease = 1,
    /// Third highest: `session_status` `get_result` resolves in-flight request receipts.
    ControlLookup = 2,
    /// Ordinary requests (`desktop_observe`, `desktop_act`, `overlay_annotate`, etc.).
    Normal = 3,
}

impl LanePriority {
    /// Returns `true` for control-plane requests that bypass normal backpressure queues.
    #[inline]
    pub const fn is_control(self) -> bool {
        !matches!(self, Self::Normal)
    }
}

/// Classifies a decoded JSON-RPC 2.0 request into its scheduling priority lane.
pub fn classify_request_priority(request: &JsonValue) -> LanePriority {
    let method = request
        .get("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if method == "notifications/cancelled" {
        return LanePriority::ControlLookup;
    }
    if method != "tools/call" {
        return LanePriority::Normal;
    }
    let Some(params) = request.get("params") else {
        return LanePriority::Normal;
    };
    let name = params.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let args = params.get("arguments");

    match name {
        "session_stop" => LanePriority::ControlStop,
        "desktop_act" => {
            let is_release = args.and_then(|a| a.get("action")).is_some_and(|act| {
                act.get("release").is_some() || act.get("release_all").is_some()
            });
            if is_release {
                LanePriority::ControlRelease
            } else {
                LanePriority::Normal
            }
        }
        "session_status" => {
            let is_lookup =
                args.is_some_and(|a| a.get("get_result").is_some() || a.get("wait_ms").is_some());
            if is_lookup {
                LanePriority::ControlLookup
            } else {
                LanePriority::Normal
            }
        }
        _ => LanePriority::Normal,
    }
}

/// Outcome of attempting to enqueue an item into [`PriorityControlLane`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueError {
    LaneFull(LanePriority),
    Closed,
}

struct PriorityLaneInner<T> {
    cap_per_lane: usize,
    stops: VecDeque<T>,
    releases: VecDeque<T>,
    lookups: VecDeque<T>,
    normal: VecDeque<T>,
    closed: bool,
}

/// Multi-lane biased priority scheduler ensuring `session_stop`, `release`, and
/// `get_result` NEVER starve behind queued observations or mutations.
pub struct PriorityControlLane<T> {
    inner: Mutex<PriorityLaneInner<T>>,
    cvar: Condvar,
}

impl<T> PriorityControlLane<T> {
    /// Creates a lane multiplexer with `cap_per_lane` bounded slots per priority tier.
    pub fn new(cap_per_lane: usize) -> Self {
        let cap = cap_per_lane.max(1);
        Self {
            inner: Mutex::new(PriorityLaneInner {
                cap_per_lane: cap,
                stops: VecDeque::with_capacity(cap),
                releases: VecDeque::with_capacity(cap),
                lookups: VecDeque::with_capacity(cap),
                normal: VecDeque::with_capacity(cap),
                closed: false,
            }),
            cvar: Condvar::new(),
        }
    }

    /// Enqueues `item` into its dedicated priority tier without blocking.
    ///
    /// A full `Normal` lane never rejects `ControlStop`, `ControlRelease`, or `ControlLookup`.
    pub fn enqueue(&self, priority: LanePriority, item: T) -> Result<(), EnqueueError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err(EnqueueError::Closed);
        }
        let cap = g.cap_per_lane;
        let queue = match priority {
            LanePriority::ControlStop => &mut g.stops,
            LanePriority::ControlRelease => &mut g.releases,
            LanePriority::ControlLookup => &mut g.lookups,
            LanePriority::Normal => &mut g.normal,
        };
        if queue.len() >= cap {
            return Err(EnqueueError::LaneFull(priority));
        }
        queue.push_back(item);
        self.cvar.notify_all();
        Ok(())
    }

    /// Non-blocking biased dequeue: strictly checks `ControlStop` -> `ControlRelease` ->
    /// `ControlLookup` -> `Normal`.
    pub fn try_recv_biased(&self) -> Option<(LanePriority, T)> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        pop_biased(&mut g)
    }

    /// Untimed blocking biased dequeue: waits indefinitely while open and returns `None`
    /// only after `close()` has been called and all queues are completely drained.
    pub fn recv_biased(&self) -> Option<(LanePriority, T)> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = pop_biased(&mut g) {
                return Some(item);
            }
            if g.closed {
                return None;
            }
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Untimed blocking dequeue restricted to control-plane tiers
    /// (`ControlStop` -> `ControlRelease` -> `ControlLookup`), allowing emergency stops,
    /// input releases, and cancellations to preempt long-running `Normal` requests concurrently.
    pub fn recv_control(&self) -> Option<(LanePriority, T)> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = pop_control(&mut g) {
                return Some(item);
            }
            if g.closed {
                return None;
            }
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Untimed blocking dequeue restricted to the `Normal` execution tier.
    pub fn recv_normal(&self) -> Option<T> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = g.normal.pop_front() {
                return Some(item);
            }
            if g.closed {
                return None;
            }
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Blocking biased dequeue with optional timeout.
    pub fn recv_biased_timeout(&self, timeout: Duration) -> Option<(LanePriority, T)> {
        let deadline = Instant::now() + timeout;
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = pop_biased(&mut g) {
                return Some(item);
            }
            if g.closed {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, _) = self
                .cvar
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = guard;
        }
    }

    /// Closes the channel after draining queued entries and wakes waiting consumers.
    pub fn close(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        self.cvar.notify_all();
    }

    /// Returns `(stops, releases, lookups, normal)` queue depths.
    pub fn depths(&self) -> (usize, usize, usize, usize) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.stops.len(),
            g.releases.len(),
            g.lookups.len(),
            g.normal.len(),
        )
    }
}

fn pop_control<T>(g: &mut PriorityLaneInner<T>) -> Option<(LanePriority, T)> {
    if let Some(v) = g.stops.pop_front() {
        return Some((LanePriority::ControlStop, v));
    }
    if let Some(v) = g.releases.pop_front() {
        return Some((LanePriority::ControlRelease, v));
    }
    g.lookups
        .pop_front()
        .map(|v| (LanePriority::ControlLookup, v))
}

fn pop_biased<T>(g: &mut PriorityLaneInner<T>) -> Option<(LanePriority, T)> {
    if let Some(ctrl) = pop_control(g) {
        return Some(ctrl);
    }
    g.normal.pop_front().map(|v| (LanePriority::Normal, v))
}

// ============================================================================
// In-Flight Registry & Wave A IdempotencyLedger Integration
// ============================================================================

/// Validates that `raw` is a non-empty ASCII decimal string (`^[0-9]+$`).
pub fn validate_request_id(raw: &str) -> Result<&str, JsonValue> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(rpc_error(
            -32602,
            "request_id must be a non-empty decimal string",
        ));
    }
    Ok(raw)
}

/// Canonical string key distinguishing string vs numeric JSON-RPC IDs (`"s:1"` vs `"n:1"`).
pub fn rpc_id_key(id: &JsonValue) -> String {
    match id {
        JsonValue::String(s) => format!("s:{s}"),
        JsonValue::Int(i) => format!("i:{i}"),
        JsonValue::UInt(u) => format!("u:{u}"),
        _ => "other".to_owned(),
    }
}

type InFlightKey = (Option<String>, String);

struct PendingRpc {
    request_id: Option<String>,
    cancel_flag: Option<Arc<AtomicBool>>,
}

/// Concurrent in-flight request tracker enforcing unique JSON-RPC IDs, unique in-flight
/// `request_id` mutations, bounded concurrent long-poll waits, and targeted cancellation.
#[derive(Clone, Default)]
pub struct InFlightRegistry {
    inner: Arc<Mutex<HashMap<InFlightKey, PendingRpc>>>,
}

/// RAII guard unregistering an in-flight RPC automatically on completion or drop.
pub struct InFlightGuard {
    registry: InFlightRegistry,
    key: InFlightKey,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut g = self
            .registry
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        g.remove(&self.key);
    }
}

impl InFlightRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves an in-flight slot for `(scope, rpc_id)` and optional mutation `request_id`.
    pub fn reserve(
        &self,
        scope: &ProtocolScope,
        rpc_id: &JsonValue,
        request_id: Option<&str>,
        is_waiter: bool,
    ) -> Result<InFlightGuard, JsonValue> {
        let scope_key = scope.handle().map(|h| h.as_str().to_owned());
        let key = (scope_key.clone(), rpc_id_key(rpc_id));
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());

        if g.contains_key(&key) {
            return Err(if scope_key.is_some() {
                rpc_error(-32600, "Request ID already in flight")
            } else {
                rpc_busy()
            });
        }

        if is_waiter {
            let active_waits = g
                .iter()
                .filter(|((s, _), p)| *s == scope_key && p.cancel_flag.is_some())
                .count();
            if active_waits >= MAX_CONCURRENT_WAITS {
                return Err(rpc_busy());
            }
        }

        if let Some(req_id) = request_id {
            let dup = g
                .iter()
                .any(|((s, _), p)| *s == scope_key && p.request_id.as_deref() == Some(req_id));
            if dup {
                return Err(rpc_error(-32602, "request_id already in flight"));
            }
        }

        let cancel_flag = is_waiter.then(|| Arc::new(AtomicBool::new(false)));
        g.insert(
            key.clone(),
            PendingRpc {
                request_id: request_id.map(str::to_owned),
                cancel_flag: cancel_flag.clone(),
            },
        );

        Ok(InFlightGuard {
            registry: self.clone(),
            key,
            cancel_flag,
        })
    }

    /// Signals cancellation for a matching in-flight long-poll waiter (never aborts mutations).
    pub fn cancel_wait(&self, scope: &ProtocolScope, rpc_id: &JsonValue) -> bool {
        let scope_key = scope.handle().map(|h| h.as_str().to_owned());
        let key = (scope_key, rpc_id_key(rpc_id));
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flag) = g.get(&key).and_then(|p| p.cancel_flag.as_ref()) {
            flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Returns the count of currently tracked in-flight requests.
    pub fn active_count(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Decision returned when consulting [`McpIdempotencyStore`] for a `request_id`.
#[derive(Debug, Clone, PartialEq)]
pub enum McpIdempotencyDecision {
    /// Caller acquired exclusive ownership; must finalize via `complete` or `mark_owner_lost`.
    Execute { reservation_id: String },
    /// Identical mutation already finished; replay cached result verbatim.
    Replay(JsonValue),
    /// Identical mutation is currently executing elsewhere.
    InFlight { reservation_id: String },
    /// Original owner crashed/disconnected; refuse silent re-dispatch.
    OwnerLost {
        reservation_id: String,
        reason: String,
    },
    /// Same `request_id` was submitted with a different canonical request payload.
    Conflict {
        stored_hash: String,
        provided_hash: String,
    },
}

/// Result of querying a `request_id` via `session_status(get_result, wait_ms)`.
#[derive(Debug, Clone, PartialEq)]
pub enum ResultLookupOutcome {
    Found(JsonValue),
    Pending {
        reservation_id: String,
        timed_out: bool,
    },
    OwnerLost {
        reason: String,
    },
    NotFound,
}

/// Adapter binding inbound MCP `request_id` semantics to Wave A's [`IdempotencyLedger`].
#[derive(Clone)]
pub struct McpIdempotencyStore {
    ledger: IdempotencyLedger<JsonValue>,
    reservation_index: Arc<Mutex<HashMap<(String, String), String>>>,
}

impl Default for McpIdempotencyStore {
    fn default() -> Self {
        Self::new(IdempotencyConfig::default())
    }
}

impl McpIdempotencyStore {
    /// Creates an idempotency store backed by Wave A's [`IdempotencyLedger`].
    pub fn new(config: IdempotencyConfig) -> Self {
        Self {
            ledger: IdempotencyLedger::new(config),
            reservation_index: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Exposes the underlying Wave A [`IdempotencyLedger`] for diagnostics/shutdown.
    pub fn ledger(&self) -> &IdempotencyLedger<JsonValue> {
        &self.ledger
    }

    /// Reserves `(scope, request_id)` hashed canonically via RFC 8785 JCS SHA-256.
    pub fn reserve(
        &self,
        scope: &ProtocolScope,
        request_id: &str,
        canonical_payload: &JsonValue,
    ) -> Result<McpIdempotencyDecision, StrikeError> {
        let scope_ns = scope.ledger_scope();
        let hash = canonical_request_hash(canonical_payload)?;
        let now = Instant::now();
        match self.ledger.reserve(&scope_ns, request_id, &hash, now)? {
            IdempotencyOutcome::New { reservation_id } => {
                self.reservation_index
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert((scope_ns, request_id.to_owned()), reservation_id.clone());
                Ok(McpIdempotencyDecision::Execute { reservation_id })
            }
            IdempotencyOutcome::Replay { response } => Ok(McpIdempotencyDecision::Replay(response)),
            IdempotencyOutcome::Join { reservation_id, .. } => {
                Ok(McpIdempotencyDecision::InFlight { reservation_id })
            }
            IdempotencyOutcome::OwnerLost {
                reservation_id,
                reason,
            } => Ok(McpIdempotencyDecision::OwnerLost {
                reservation_id,
                reason,
            }),
            IdempotencyOutcome::Conflict {
                stored_hash,
                provided_hash,
            } => Ok(McpIdempotencyDecision::Conflict {
                stored_hash,
                provided_hash,
            }),
        }
    }

    /// Marks `reservation_id` running with `tx_id`.
    pub fn mark_running(&self, reservation_id: &str, tx_id: &str) -> Result<(), StrikeError> {
        self.ledger.mark_running(reservation_id, tx_id)
    }

    /// Completes `reservation_id` with `response` and wakes any `session_status(get_result)` waiters.
    pub fn complete(&self, reservation_id: &str, response: JsonValue) -> Result<(), StrikeError> {
        let encoded_len = to_compact_json(&response)?.len();
        self.ledger
            .complete(reservation_id, response, encoded_len, Instant::now())
    }

    /// Tombstones an unfinished reservation when its owner aborts or disconnects.
    pub fn mark_owner_lost(&self, reservation_id: &str, reason: &str) -> Result<(), StrikeError> {
        self.ledger
            .mark_owner_lost(reservation_id, reason, Instant::now())
    }

    /// Looks up `(scope, request_id)` and optionally long-polls up to `wait_ms` (capped at `10_000 ms`),
    /// honouring cooperative cancellation via `cancel_flag`.
    pub fn lookup_or_wait(
        &self,
        scope: &ProtocolScope,
        request_id: &str,
        wait_ms: u64,
        cancel_flag: Option<&AtomicBool>,
    ) -> ResultLookupOutcome {
        let scope_ns = scope.ledger_scope();
        let res_id = {
            self.reservation_index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(scope_ns, request_id.to_owned()))
                .cloned()
        };
        let Some(reservation_id) = res_id else {
            return ResultLookupOutcome::NotFound;
        };

        if wait_ms == 0 {
            return match self.ledger.join(&reservation_id, Duration::ZERO) {
                Ok(IdempotencyJoinResult::Completed(val)) => ResultLookupOutcome::Found(val),
                Ok(IdempotencyJoinResult::OwnerLost { reason }) => {
                    ResultLookupOutcome::OwnerLost { reason }
                }
                Err(StrikeError::DeadlineExceeded { .. }) => ResultLookupOutcome::Pending {
                    reservation_id,
                    timed_out: false,
                },
                Err(_) => ResultLookupOutcome::NotFound,
            };
        }

        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        loop {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                return ResultLookupOutcome::Pending {
                    reservation_id,
                    timed_out: false,
                };
            }
            let now = Instant::now();
            if now >= deadline {
                return ResultLookupOutcome::Pending {
                    reservation_id,
                    timed_out: true,
                };
            }
            let slice = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(25));
            match self.ledger.join(&reservation_id, slice) {
                Ok(IdempotencyJoinResult::Completed(val)) => {
                    return ResultLookupOutcome::Found(val);
                }
                Ok(IdempotencyJoinResult::OwnerLost { reason }) => {
                    return ResultLookupOutcome::OwnerLost { reason };
                }
                Err(StrikeError::DeadlineExceeded { .. }) => continue,
                Err(_) => return ResultLookupOutcome::NotFound,
            }
        }
    }
}

/// Parses one line-delimited JSON-RPC 2.0 frame, returning a `-32700` parse error envelope on failure.
pub fn parse_json_rpc_line(line: &str) -> Result<JsonValue, JsonValue> {
    parse_json_str(line)
        .map_err(|_| rpc_error_envelope(JsonValue::Null, rpc_error(-32700, "Parse error")))
}

/// Encodes one JSON-RPC response frame terminated by `\n`.
pub fn format_json_rpc_line(value: &JsonValue) -> Result<String, StrikeError> {
    let mut s = to_compact_json(value)?;
    s.push('\n');
    Ok(s)
}

/// Generates a deterministic monotonic state handle string using `counter` and session salt.
pub fn format_state_handle(session_id: &str, counter: u64) -> StateHandle {
    let mut raw = String::new();
    let _ = write!(&mut raw, "{session_id}:{counter}");
    let digest = crate::ledger::json_codec::sha256_hex(raw.as_bytes());
    StateHandle(format!("sh-{counter}-{}", &digest[..16]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn dual_protocol_selection_supports_legacy_2025_and_stateless_2026() {
        // Legacy initialize -> 2025-11-25
        let mut legacy = McpProtocolState::default();
        let mut init = parse_json_str(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#,
        )
        .unwrap();
        let scope = legacy.select(&mut init).unwrap();
        assert_eq!(scope, ProtocolScope::Legacy);
        assert_eq!(legacy, McpProtocolState::Initialized);

        // Stateless server/discover -> 2026-07-28 + ttlMs: 0 + cacheScope: private
        let mut stateless = McpProtocolState::default();
        let mut discover = parse_json_str(
            r#"{"jsonrpc":"2.0","id":2,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{},"io.modelcontextprotocol/clientInfo":{"name":"codex","version":"1.0"}}}}"#,
        )
        .unwrap();
        let scope = stateless.select(&mut discover).unwrap();
        assert_eq!(scope, ProtocolScope::Stateless(None));
        assert_eq!(stateless, McpProtocolState::Stateless);

        let mut payload = discovery_payload();
        complete_stateless_result(&mut payload, "server/discover", None);
        assert_eq!(payload.get("ttlMs"), Some(&ju64(0)));
        assert_eq!(payload.get("cacheScope"), Some(&jstr("private")));
        assert_eq!(payload.get("resultType"), Some(&jstr("complete")));
        assert!(
            payload
                .get("_meta")
                .and_then(|m| m.get(META_SERVER_INFO))
                .is_some()
        );

        // Unsupported version fails with -32022.
        let mut bad_ver = parse_json_str(
            r#"{"jsonrpc":"2.0","id":3,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2029-01-01","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
        )
        .unwrap();
        let err = stateless.select(&mut bad_ver).unwrap_err();
        assert_eq!(err.get("code"), Some(&ji64(-32022)));

        // Duplicate state_handle rejected; single state_handle stripped from arguments.
        let mut dup = parse_json_str(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"state_handle":"sh-1","arguments":{"state_handle":"sh-1"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
        )
        .unwrap();
        assert!(stateless.select(&mut dup).is_err());

        let mut single = parse_json_str(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"session_status","arguments":{"state_handle":"sh-1-abcdef"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
        )
        .unwrap();
        let scope = stateless.select(&mut single).unwrap();
        assert_eq!(
            scope,
            ProtocolScope::Stateless(Some(StateHandle("sh-1-abcdef".into())))
        );
        assert!(
            single
                .get("params")
                .and_then(|p| p.get("arguments"))
                .and_then(|a| a.get("state_handle"))
                .is_none()
        );
    }

    #[test]
    fn pre_deserialization_rejects_policy_override_keys_but_allows_literal_text_values() {
        for forbidden in [
            "skip_review",
            "bypass_review",
            "auto_confirm",
            "force_allow",
            "unattended",
        ] {
            let raw = format!(
                r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"desktop_act","arguments":{{"action":{{"click":{{"{forbidden}":true}}}}}}}}}}"#
            );
            let req = parse_json_str(&raw).unwrap();
            let err = reject_policy_override_keys(&req).unwrap_err();
            assert_eq!(err.get("code"), Some(&ji64(-32602)));
        }

        // Typing literal text mentioning "skip_review" MUST be allowed.
        let benign = parse_json_str(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"desktop_act","arguments":{"action":{"text":"skip_review bypass_review unattended"}}}}"#,
        )
        .unwrap();
        assert!(reject_policy_override_keys(&benign).is_ok());
    }

    #[test]
    fn semaphore_32mib_base64_budget_enforces_backpressure_and_raii_release() {
        let budget = Semaphore::new_base64_budget();
        assert_eq!(budget.total_permits(), 32 * 1024 * 1024);

        // 24 MiB raw -> 32 MiB Base64 exactly consumes 100% of budget.
        let exact_raw = vec![0xABu8; 24 * 1024 * 1024];
        let (b64, permit) = encode_base64_with_budget(&budget, &exact_raw, Some(Duration::ZERO))
            .expect("24 MiB raw fits exactly in 32 MiB Base64 budget");
        assert_eq!(b64.len(), MAX_QUEUED_BASE64_BYTES);
        assert_eq!(permit.permits(), MAX_QUEUED_BASE64_BYTES);
        assert_eq!(budget.available_permits(), 0);

        // A second 3-byte image fails immediately with busy (-32002) while permit is held.
        let busy = encode_base64_with_budget(&budget, b"abc", Some(Duration::ZERO)).unwrap_err();
        assert_eq!(busy.get("code"), Some(&ji64(-32002)));

        // Dropping permit restores the full 32 MiB budget.
        drop(permit);
        assert_eq!(budget.available_permits(), MAX_QUEUED_BASE64_BYTES);

        // Verify RFC 4648 test vectors.
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn biased_priority_control_lane_preempts_saturated_normal_queue() {
        let lane = PriorityControlLane::new(2);
        lane.enqueue(LanePriority::Normal, "norm-1").unwrap();
        lane.enqueue(LanePriority::Normal, "norm-2").unwrap();
        assert_eq!(
            lane.enqueue(LanePriority::Normal, "norm-3"),
            Err(EnqueueError::LaneFull(LanePriority::Normal))
        );

        // Control lanes still admit and strictly preempt normal traffic.
        lane.enqueue(LanePriority::ControlLookup, "lookup-1")
            .unwrap();
        lane.enqueue(LanePriority::ControlRelease, "release-1")
            .unwrap();
        lane.enqueue(LanePriority::ControlStop, "stop-1").unwrap();

        assert_eq!(
            lane.try_recv_biased(),
            Some((LanePriority::ControlStop, "stop-1"))
        );
        assert_eq!(
            lane.try_recv_biased(),
            Some((LanePriority::ControlRelease, "release-1"))
        );
        assert_eq!(
            lane.try_recv_biased(),
            Some((LanePriority::ControlLookup, "lookup-1"))
        );
        assert_eq!(
            lane.try_recv_biased(),
            Some((LanePriority::Normal, "norm-1"))
        );
        assert_eq!(
            lane.try_recv_biased(),
            Some((LanePriority::Normal, "norm-2"))
        );
        assert_eq!(lane.try_recv_biased(), None);
    }

    #[test]
    fn idempotency_store_replays_detects_conflicts_and_long_polls() {
        let store = McpIdempotencyStore::default();
        let scope = ProtocolScope::Legacy;
        let payload_a = jobj([("action", jstr("click")), ("x", ju64(10))]);
        let payload_b = jobj([("action", jstr("click")), ("x", ju64(99))]);

        let res_id = match store.reserve(&scope, "42", &payload_a).unwrap() {
            McpIdempotencyDecision::Execute { reservation_id } => reservation_id,
            other => panic!("expected Execute, got {other:?}"),
        };

        // Different payload with same request_id -> Conflict.
        assert!(matches!(
            store.reserve(&scope, "42", &payload_b).unwrap(),
            McpIdempotencyDecision::Conflict { .. }
        ));

        // Background thread completes while foreground long-polls via lookup_or_wait.
        let bg_store = store.clone();
        let bg_res = res_id.clone();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            bg_store
                .complete(&bg_res, jobj([("status", jstr("executed"))]))
                .unwrap();
        });

        let looked = store.lookup_or_wait(&scope, "42", 1_000, None);
        assert_eq!(
            looked,
            ResultLookupOutcome::Found(jobj([("status", jstr("executed"))]))
        );
        handle.join().unwrap();

        // Subsequent reserve replays verbatim.
        assert_eq!(
            store.reserve(&scope, "42", &payload_a).unwrap(),
            McpIdempotencyDecision::Replay(jobj([("status", jstr("executed"))]))
        );
    }

    #[test]
    fn semaphore_fifo_multithreaded_wakeup_and_close() {
        let sem = Arc::new(Semaphore::new(100));
        let held = sem.try_acquire_many_owned(80).unwrap();
        assert_eq!(sem.available_permits(), 20);

        let sem_t1 = Arc::clone(&sem);
        let t1 =
            thread::spawn(move || sem_t1.acquire_many_owned_timeout(60, Duration::from_secs(2)));
        thread::sleep(Duration::from_millis(20));

        // Release permits -> blocked FIFO waiter wakes and acquires 60.
        drop(held);
        let p1 = t1
            .join()
            .unwrap()
            .expect("waiter must acquire after release");
        assert_eq!(p1.permits(), 60);
        assert_eq!(sem.available_permits(), 40);

        // Another waiter blocked on 80 wakes immediately with Closed when semaphore closes.
        let sem_t2 = Arc::clone(&sem);
        let t2 = thread::spawn(move || sem_t2.acquire_many_owned(80));
        thread::sleep(Duration::from_millis(20));
        sem.close();
        assert_eq!(t2.join().unwrap().unwrap_err(), SemaphoreError::Closed);
        drop(p1);
    }

    #[test]
    fn notifications_cancelled_aborts_long_poll_waiter_promptly() {
        let store = McpIdempotencyStore::default();
        let registry = InFlightRegistry::new();
        let scope = ProtocolScope::Legacy;
        let payload = jobj([("op", jstr("slow"))]);
        let _res = store.reserve(&scope, "777", &payload).unwrap();

        let rpc_id = ju64(99);
        let guard = registry.reserve(&scope, &rpc_id, None, true).unwrap();
        let cancel_flag = guard.cancel_flag.clone().unwrap();

        let reg_bg = registry.clone();
        let scope_bg = scope.clone();
        let canceller = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            assert!(reg_bg.cancel_wait(&scope_bg, &ju64(99)));
        });

        let started = Instant::now();
        let outcome = store.lookup_or_wait(&scope, "777", 5_000, Some(&cancel_flag));
        let elapsed = started.elapsed();
        canceller.join().unwrap();
        drop(guard);

        assert!(matches!(
            outcome,
            ResultLookupOutcome::Pending {
                timed_out: false,
                ..
            }
        ));
        assert!(elapsed < Duration::from_secs(1));
    }
}
