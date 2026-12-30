//! SkyStrike Inbound Dual-Protocol MCP Server (`2025-11-25` stateful + `2026-07-28` stateless).
//!
//! Wires together:
//! - [`protocol`]: Dual-protocol negotiation, pre-deserialization policy-override rejection,
//!   32 MiB `Arc<Semaphore>` Base64 backpressure budget, biased [`PriorityControlLane`],
//!   and Wave A [`IdempotencyLedger`](crate::ledger::IdempotencyLedger) integration.
//! - [`tools`]: Full schemas, strict validators, and [`McpBackend`] contract for all 8 tools
//!   (`desktop_observe`, `desktop_act`, `overlay_annotate`, `session_status`, `session_resume`,
//!   `session_stop`, `terminal_exec`/`terminal_op`, `browser_act`/`browser_observe`).
//! - [`workflow`]: Bounded 1–3 step [`ActionBlock`] and 1–12 step [`WorkflowV1`] with up to
//!   3 intermediate checkpoint screenshots and window-continuity scoping.

pub mod protocol;
pub mod tools;
pub mod workflow;

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::authority::StrikeError;
use crate::ledger::json_codec::{JsonValue, to_json_value};
use crate::region_guard::ScreenRect;
use crate::types::AgentMode;

pub use protocol::{
    EnqueueError, FORBIDDEN_POLICY_OVERRIDE_KEYS, InFlightGuard, InFlightRegistry, LanePriority,
    MAX_BUSY_REPLIES, MAX_CONCURRENT_WAITS, MAX_CONTROL_REPLIES, MAX_QUEUED_BASE64_BYTES,
    MAX_QUEUED_PER_LANE, MAX_STATE_HANDLES, META_CLIENT_CAPABILITIES, META_CLIENT_INFO,
    META_PROTOCOL_VERSION, META_SERVER_INFO, McpIdempotencyDecision, McpIdempotencyStore,
    McpProtocolState, OwnedSemaphorePermit, PROTOCOL_LEGACY, PROTOCOL_MODERN, PriorityControlLane,
    ProtocolScope, ResultLookupOutcome, SUPPORTED_LEGACY_VERSIONS, SUPPORTED_VERSIONS, Semaphore,
    SemaphoreError, StateHandle, base64_encoded_len, classify_request_priority,
    complete_stateless_result, discovery_payload, encode_base64, encode_base64_with_budget,
    format_json_rpc_line, parse_json_rpc_line, reject_policy_override_keys, to_compact_json,
    to_pretty_json, validate_request_id,
};
pub use tools::{
    ActBackendReply, ActCoordinateSpace, ActionEnvelope, BrowserActParams, BrowserOpKind,
    BrowserOpResult, CandidateSearchResult, DesktopActBody, DesktopActParams, DesktopObserveParams,
    HostCapabilitiesSnapshot, MAX_OVERLAY_SHAPES, MAX_SESSION_WAIT_MS,
    MAX_TASK_REFERENCE_CANDIDATES, McpBackend, ObserveBackendReply, OverlayAnnotateParams,
    OverlayAnnotateResult, OverlayAnnotationShape, PRIMARY_TOOL_NAMES, PostActionMode,
    PostObservationFrame, SemanticAction, SemanticCandidate, SemanticIntent, SessionLifecycleState,
    SessionSnapshot, SessionStatusParams, SingleAction, TerminalOpKind, TerminalOpParams,
    TerminalOpResult, all_tool_schemas, check_terminal_safety, filter_uia_candidates,
};
pub use workflow::{
    ACTION_BLOCK_MAX_EXPIRY_MS, ACTION_BLOCK_MAX_STEPS, ActionBlock, ActionTarget, BatchOutcome,
    CheckpointFrame, ElementaryStep, MAX_WORKFLOW_CHECKPOINTS, MAX_WORKFLOW_CHORD_KEYS,
    MAX_WORKFLOW_CLICK_COUNT, MAX_WORKFLOW_IMAGES, MAX_WORKFLOW_JPEG_BYTES, MAX_WORKFLOW_STEPS,
    MAX_WORKFLOW_TEXT_SCALARS, MAX_WORKFLOW_TOTAL_WAIT_MS, MAX_WORKFLOW_WAIT_MS, NormPoint,
    StepTiming, WORKFLOW_DEADLINE, WorkflowExecutionResult, WorkflowScope, WorkflowV1,
    execute_workflow,
};

use protocol::{
    as_object, as_object_mut, format_state_handle, is_valid_rpc_id, jarr, jbool, jobj, jstr, ju64,
    rpc_blocked, rpc_busy, rpc_error, rpc_error_envelope, rpc_success_envelope, server_info,
};

// ============================================================================
// Per-Client View Baseline & Post-Flush Commit
// ============================================================================

/// Most recent desktop observation baseline delivered to one MCP client scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewBaseline {
    pub observation_id: u64,
    pub surface_id: u64,
    pub bounds: ScreenRect,
    pub cropped: bool,
}

#[derive(Debug, Default)]
struct ClientViewState {
    last_view: Option<ViewBaseline>,
}

/// Deferred baseline update committed ONLY when the outbound image line flushes cleanly.
struct PostViewCommit {
    views: Arc<Mutex<ClientViewState>>,
    previous_id: Option<u64>,
    next: ViewBaseline,
}

impl PostViewCommit {
    fn commit(self) {
        let mut g = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if g.last_view.as_ref().map(|v| v.observation_id) == self.previous_id {
            g.last_view = Some(self.next);
        }
    }
}

/// Hard global cap on concurrent long-poll waiter threads spawned by `serve_stdio_rw`.
pub const MAX_LONG_POLL_WAITER_THREADS: usize = MAX_CONCURRENT_WAITS * 2;

/// Outbound JSON-RPC response frame retaining Base64 [`OwnedSemaphorePermit`]s until flush.
pub struct OutboundFrame {
    pub payload: JsonValue,
    _permits: Vec<OwnedSemaphorePermit>,
    post_view: Option<PostViewCommit>,
}

impl OutboundFrame {
    fn plain(payload: JsonValue) -> Self {
        Self {
            payload,
            _permits: Vec::new(),
            post_view: None,
        }
    }

    /// Total Base64 byte permits currently charged against the 32 MiB budget by this frame.
    pub fn reserved_base64_bytes(&self) -> usize {
        self._permits
            .iter()
            .map(OwnedSemaphorePermit::permits)
            .sum()
    }

    /// Commits any deferred post-action observation baseline once the frame is flushed to wire.
    pub fn delivered(&mut self) {
        if let Some(commit) = self.post_view.take() {
            commit.commit();
        }
    }
}

// ============================================================================
// Inbound Dual-Protocol MCP Server
// ============================================================================

/// Production pure-Rust inbound MCP server supporting both stateful (`2025-11-25`) and
/// stateless (`2026-07-28`) clients over line-delimited JSON-RPC stdio or IPC.
pub struct McpServer<B: McpBackend> {
    backend: Arc<B>,
    protocol: Mutex<McpProtocolState>,
    in_flight: InFlightRegistry,
    idempotency: McpIdempotencyStore,
    image_budget: Arc<Semaphore>,
    encode_timeout: Option<Duration>,
    legacy_views: Arc<Mutex<ClientViewState>>,
    stateless_handles: Mutex<HashMap<StateHandle, Arc<Mutex<ClientViewState>>>>,
    handle_counter: AtomicU64,
}

impl<B: McpBackend + 'static> McpServer<B> {
    /// Creates an MCP server with the default 32 MiB Base64 budget and Wave A idempotency ledger.
    pub fn new(backend: Arc<B>) -> Self {
        Self::with_budget(
            backend,
            Semaphore::new_base64_budget(),
            Some(Duration::from_millis(250)),
        )
    }

    /// Creates an MCP server with an explicit Base64 [`Semaphore`] and permit wait timeout.
    pub fn with_budget(
        backend: Arc<B>,
        image_budget: Arc<Semaphore>,
        encode_timeout: Option<Duration>,
    ) -> Self {
        Self {
            backend,
            protocol: Mutex::new(McpProtocolState::default()),
            in_flight: InFlightRegistry::new(),
            idempotency: McpIdempotencyStore::default(),
            image_budget,
            encode_timeout,
            legacy_views: Arc::new(Mutex::new(ClientViewState::default())),
            stateless_handles: Mutex::new(HashMap::new()),
            handle_counter: AtomicU64::new(1),
        }
    }

    /// Returns the shared 32 MiB Base64 backpressure semaphore.
    pub fn image_budget(&self) -> &Arc<Semaphore> {
        &self.image_budget
    }

    /// Returns the Wave A [`McpIdempotencyStore`].
    pub fn idempotency(&self) -> &McpIdempotencyStore {
        &self.idempotency
    }

    /// Returns the currently negotiated protocol mode.
    pub fn protocol_state(&self) -> McpProtocolState {
        *self.protocol.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Processes a single JSON-RPC 2.0 request and returns an optional [`OutboundFrame`].
    ///
    /// Notifications (no `id`) never return a response and can only cancel in-flight waits.
    pub fn handle_request(&self, mut request: JsonValue) -> Option<OutboundFrame> {
        let valid_version = request.get("jsonrpc").and_then(JsonValue::as_str) == Some("2.0");
        let valid_method = request.get("method").and_then(JsonValue::as_str).is_some();
        let id_opt = request.get("id").cloned();
        if !valid_version || !valid_method || id_opt.as_ref().is_some_and(|id| !is_valid_rpc_id(id))
        {
            return Some(OutboundFrame::plain(rpc_error_envelope(
                JsonValue::Null,
                rpc_error(-32600, "Invalid Request"),
            )));
        }

        let is_cancel =
            request.get("method").and_then(JsonValue::as_str) == Some("notifications/cancelled");
        // Never execute fire-and-forget mutations from notifications without an `id`.
        if id_opt.is_none() && !is_cancel {
            return None;
        }

        let scope = match self
            .protocol
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .select(&mut request)
        {
            Ok(scope) => scope,
            Err(err) => {
                let id = id_opt?;
                return Some(OutboundFrame::plain(rpc_error_envelope(id, err)));
            }
        };

        // Handle cancellation notification silently against matching long-poll waiters only.
        if is_cancel && id_opt.is_none() {
            if let Some(target_id) = request.get("params").and_then(|p| p.get("requestId")) {
                self.in_flight.cancel_wait(&scope, target_id);
            }
            return None;
        }

        let id = id_opt.expect("non-cancel requests have valid id");
        if is_cancel {
            return Some(OutboundFrame::plain(scope.failure_envelope(
                id,
                rpc_error(-32602, "Expected a cancellation notification without id"),
            )));
        }

        // Pre-deserialization rejection of policy-override keys (`skip_review`, etc.).
        if let Err(err) = reject_policy_override_keys(&request) {
            return Some(OutboundFrame::plain(scope.failure_envelope(id, err)));
        }

        // Validate registered stateless state_handle if provided.
        if let Some(handle) = scope.handle()
            && !self
                .stateless_handles
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(handle)
        {
            return Some(OutboundFrame::plain(scope.failure_envelope(
                id,
                rpc_error(
                    -32602,
                    "Missing or expired state_handle. Start with desktop_observe.",
                ),
            )));
        }

        let method = request
            .get("method")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let params = request.get("params").cloned().unwrap_or_else(|| jobj([]));
        if as_object(&params).is_none() {
            return Some(OutboundFrame::plain(
                scope.failure_envelope(id, rpc_error(-32602, "Invalid params")),
            ));
        }

        let req_id_str = params
            .get("arguments")
            .and_then(|a| a.get("request_id"))
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let is_waiter = method == "tools/call"
            && params.get("name").and_then(JsonValue::as_str) == Some("session_status")
            && params
                .get("arguments")
                .and_then(|a| a.get("wait_ms"))
                .and_then(protocol::as_u64)
                .is_some_and(|ms| ms > 0);

        let guard = match self
            .in_flight
            .reserve(&scope, &id, req_id_str.as_deref(), is_waiter)
        {
            Ok(g) => g,
            Err(err) => {
                return Some(OutboundFrame::plain(scope.failure_envelope(id, err)));
            }
        };

        let result = self.dispatch_method(&method, &params, &scope, &guard);
        match result {
            Ok((mut frame, minted_handle)) => {
                if scope.is_stateless() {
                    let effective_handle = minted_handle.as_ref().or_else(|| scope.handle());
                    complete_stateless_result(&mut frame.payload, &method, effective_handle);
                }
                frame.payload = rpc_success_envelope(id, frame.payload);
                Some(frame)
            }
            Err(err) => Some(OutboundFrame::plain(scope.failure_envelope(id, err))),
        }
    }

    /// Runs line-delimited JSON-RPC over `reader` / `writer` using a biased [`PriorityControlLane`]
    /// with concurrent control-lane and normal-lane execution so emergency `session_stop`,
    /// `release`/`release_all`, `notifications/cancelled`, and `session_status(get_result)`
    /// preempt long-running normal operations (`terminal_exec`, `workflow_v1`) immediately,
    /// without idle timeouts or deadlocks.
    pub fn serve_stdio_rw<R, W>(self: &Arc<Self>, reader: R, mut writer: W) -> io::Result<()>
    where
        R: BufRead + Send + 'static,
        W: Write,
    {
        let inbound = Arc::new(PriorityControlLane::<Result<JsonValue, JsonValue>>::new(
            MAX_QUEUED_PER_LANE,
        ));
        let outbound = Arc::new(PriorityControlLane::<OutboundFrame>::new(
            MAX_QUEUED_PER_LANE.max(MAX_CONTROL_REPLIES),
        ));

        let reader_inbound = Arc::clone(&inbound);
        let reader_thread = thread::spawn(move || {
            let mut reader = reader;
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = buf.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        match parse_json_rpc_line(trimmed) {
                            Ok(req) => {
                                let prio = classify_request_priority(&req);
                                if reader_inbound.enqueue(prio, Ok(req)).is_err()
                                    && prio == LanePriority::Normal
                                {
                                    let _ = reader_inbound.enqueue(
                                        LanePriority::ControlLookup,
                                        Err(rpc_error_envelope(JsonValue::Null, rpc_busy())),
                                    );
                                }
                            }
                            Err(parse_err_envelope) => {
                                let _ = reader_inbound
                                    .enqueue(LanePriority::Normal, Err(parse_err_envelope));
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            reader_inbound.close();
        });

        // Dedicated Control Worker: executes ControlStop / ControlRelease / ControlLookup /
        // notifications/cancelled concurrently with any long-running Normal operation.
        // Long-polling `session_status(wait_ms > 0)` runs on a short-lived waiter thread so
        // even an active 10 s long-poll never delays `session_stop` or `notifications/cancelled`.
        let ctrl_server = Arc::clone(self);
        let ctrl_in = Arc::clone(&inbound);
        let ctrl_out = Arc::clone(&outbound);
        let control_worker = thread::spawn(move || {
            let mut waiters: Vec<thread::JoinHandle<()>> = Vec::new();
            while let Some((prio, item)) = ctrl_in.recv_control() {
                // Reap and join finished long-poll waiter handles immediately so OS thread
                // handles are reclaimed before checking the hard waiter cap.
                let mut i = 0;
                while i < waiters.len() {
                    if waiters[i].is_finished() {
                        let handle = waiters.swap_remove(i);
                        let _ = handle.join();
                    } else {
                        i += 1;
                    }
                }

                let is_long_poll = matches!(&item, Ok(req) if is_long_poll_wait_request(req));
                if is_long_poll {
                    let req_id = match &item {
                        Ok(req) => req.get("id").cloned().unwrap_or(JsonValue::Null),
                        Err(_) => JsonValue::Null,
                    };
                    if waiters.len() >= MAX_LONG_POLL_WAITER_THREADS {
                        let _ = ctrl_out.enqueue(
                            prio,
                            OutboundFrame::plain(rpc_error_envelope(req_id, rpc_busy())),
                        );
                        continue;
                    }
                    let srv = Arc::clone(&ctrl_server);
                    let out = Arc::clone(&ctrl_out);
                    match thread::Builder::new()
                        .name("skystrike-mcp-waiter".to_owned())
                        .spawn(move || {
                            if let Ok(req) = item
                                && let Some(frame) = srv.handle_request(req)
                            {
                                let _ = out.enqueue(prio, frame);
                            }
                        }) {
                        Ok(handle) => waiters.push(handle),
                        Err(_) => {
                            // Never panic `control_worker` on OS thread exhaustion; keep
                            // emergency `session_stop` and `release_all` alive!
                            let _ = ctrl_out.enqueue(
                                prio,
                                OutboundFrame::plain(rpc_error_envelope(req_id, rpc_busy())),
                            );
                        }
                    }
                    continue;
                }

                let frame_opt = match item {
                    Ok(req) => ctrl_server.handle_request(req),
                    Err(prebaked_err) => Some(OutboundFrame::plain(prebaked_err)),
                };
                if let Some(frame) = frame_opt {
                    let _ = ctrl_out.enqueue(prio, frame);
                }
            }
            for h in waiters {
                let _ = h.join();
            }
        });

        // Dedicated Normal Worker: executes ordinary sequential desktop/terminal/browser tools.
        let norm_server = Arc::clone(self);
        let norm_in = Arc::clone(&inbound);
        let norm_out = Arc::clone(&outbound);
        let normal_worker = thread::spawn(move || {
            while let Some(item) = norm_in.recv_normal() {
                let frame_opt = match item {
                    Ok(req) => norm_server.handle_request(req),
                    Err(prebaked_err) => Some(OutboundFrame::plain(prebaked_err)),
                };
                if let Some(frame) = frame_opt {
                    let _ = norm_out.enqueue(LanePriority::Normal, frame);
                }
            }
        });

        // Coordinator thread closes `outbound` only after BOTH workers (and all waiters) finish.
        let coord_out = Arc::clone(&outbound);
        let coord = thread::spawn(move || {
            let _ = reader_thread.join();
            let _ = control_worker.join();
            let _ = normal_worker.join();
            coord_out.close();
        });

        // Caller thread owns `writer: W` (no `Send` bound required) and flushes outbound frames
        // in strict biased priority order (`ControlStop` -> `ControlRelease` -> `ControlLookup` -> `Normal`).
        let mut write_err: Option<io::Error> = None;
        while let Some((_prio, mut frame)) = outbound.recv_biased() {
            if write_err.is_some() {
                // Drain remaining frames cleanly so permits release and workers never deadlock.
                continue;
            }
            let line = match format_json_rpc_line(&frame.payload) {
                Ok(l) => l,
                Err(e) => {
                    write_err = Some(io::Error::new(io::ErrorKind::InvalidData, e.to_string()));
                    continue;
                }
            };
            if let Err(e) = writer
                .write_all(line.as_bytes())
                .and_then(|()| writer.flush())
            {
                write_err = Some(e);
                continue;
            }
            frame.delivered();
            // Dropping `frame` immediately releases its Base64 `OwnedSemaphorePermit`s.
        }

        let _ = coord.join();
        match write_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn dispatch_method(
        &self,
        method: &str,
        params: &JsonValue,
        scope: &ProtocolScope,
        guard: &InFlightGuard,
    ) -> Result<(OutboundFrame, Option<StateHandle>), JsonValue> {
        match method {
            "initialize" => {
                let requested = params
                    .get("protocolVersion")
                    .and_then(JsonValue::as_str)
                    .filter(|v| SUPPORTED_LEGACY_VERSIONS.contains(v))
                    .unwrap_or(PROTOCOL_LEGACY);
                let result = jobj([
                    ("protocolVersion", jstr(requested)),
                    (
                        "capabilities",
                        jobj([("tools", jobj([("listChanged", jbool(false))]))]),
                    ),
                    ("serverInfo", server_info()),
                ]);
                Ok((OutboundFrame::plain(result), None))
            }
            "server/discover" => Ok((OutboundFrame::plain(discovery_payload()), None)),
            "ping" => Ok((OutboundFrame::plain(jobj([])), None)),
            "tools/list" => {
                let tools = all_tool_schemas(scope.is_stateless());
                Ok((OutboundFrame::plain(jobj([("tools", tools)])), None))
            }
            "tools/call" => self.dispatch_tool(params, scope, guard),
            _ => Err(rpc_error(-32601, "Method not found")),
        }
    }

    fn dispatch_tool(
        &self,
        params: &JsonValue,
        scope: &ProtocolScope,
        guard: &InFlightGuard,
    ) -> Result<(OutboundFrame, Option<StateHandle>), JsonValue> {
        let name = params
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| rpc_error(-32602, "Expected a tool name"))?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| jobj([]));
        if as_object(&args).is_none() {
            return Err(rpc_error(-32602, "Expected an arguments object"));
        }

        // Stateless 2026-07-28: every tool except initial `desktop_observe` requires state_handle.
        if matches!(scope, ProtocolScope::Stateless(None)) && name != "desktop_observe" {
            return Err(rpc_error(
                -32602,
                "Missing or expired state_handle. Start with desktop_observe.",
            ));
        }

        match name {
            "desktop_observe" => self.call_desktop_observe(&args, scope),
            "desktop_act" => self.call_desktop_act(&args, scope).map(|f| (f, None)),
            "overlay_annotate" => self.call_overlay_annotate(&args, scope).map(|f| (f, None)),
            "session_status" => self
                .call_session_status(&args, scope, guard)
                .map(|f| (f, None)),
            "session_resume" => self.call_session_resume(&args).map(|f| (f, None)),
            "session_stop" => self.call_session_stop(&args).map(|f| (f, None)),
            "terminal_exec" | "terminal_op" => {
                self.call_terminal_op(&args, scope).map(|f| (f, None))
            }
            "browser_act" => self
                .call_browser_act(&args, scope, false)
                .map(|f| (f, None)),
            "browser_observe" => self.call_browser_act(&args, scope, true).map(|f| (f, None)),
            _ => Err(rpc_error(-32602, format!("Unknown tool '{name}'"))),
        }
    }

    fn views_for(&self, scope: &ProtocolScope) -> Result<Arc<Mutex<ClientViewState>>, JsonValue> {
        match scope {
            ProtocolScope::Legacy => Ok(Arc::clone(&self.legacy_views)),
            ProtocolScope::Stateless(Some(handle)) => self
                .stateless_handles
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(handle)
                .cloned()
                .ok_or_else(|| {
                    rpc_error(
                        -32602,
                        "Missing or expired state_handle. Start with desktop_observe.",
                    )
                }),
            ProtocolScope::Stateless(None) => Ok(Arc::new(Mutex::new(ClientViewState::default()))),
        }
    }

    fn call_desktop_observe(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
    ) -> Result<(OutboundFrame, Option<StateHandle>), JsonValue> {
        let params = DesktopObserveParams::parse(args)?;
        let initial_stateless = matches!(scope, ProtocolScope::Stateless(None));
        if initial_stateless && (params.source.is_some() || params.since_observation_id.is_some()) {
            return Err(rpc_error(
                -32602,
                "Initial stateless desktop_observe cannot use source or since_observation_id",
            ));
        }

        let status = self.backend.session_status().map_err(strike_to_rpc)?;
        if status.state.is_blocked() {
            return Err(rpc_blocked(
                status.state.as_str(),
                "Desktop observation blocked while session is paused, reviewing, or stopped.",
            ));
        }

        let views = self.views_for(scope)?;
        let reply = self.backend.observe(&params).map_err(strike_to_rpc)?;

        let minted_handle = if initial_stateless {
            let mut handles = self
                .stateless_handles
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if handles.len() >= MAX_STATE_HANDLES {
                return Err(rpc_error(-32002, "Too many active state handles"));
            }
            let seq = self.handle_counter.fetch_add(1, Ordering::Relaxed);
            let h = format_state_handle(&status.session_id, seq);
            handles.insert(h.clone(), Arc::clone(&views));
            Some(h)
        } else {
            None
        };
        let effective_handle = minted_handle.as_ref().or_else(|| scope.handle());

        match reply {
            ObserveBackendReply::Full {
                observation_id,
                surface_id,
                monitor_id,
                bounds,
                width,
                height,
                cropped,
                active_window_title,
                jpeg_bytes,
            } => {
                let (b64, permit) = encode_base64_with_budget(
                    &self.image_budget,
                    &jpeg_bytes,
                    self.encode_timeout,
                )?;
                let mut meta = jobj([
                    ("observation_id", ju64(observation_id)),
                    ("surface_id", ju64(surface_id)),
                    ("monitor_id", jstr(monitor_id)),
                    ("width", ju64(u64::from(width))),
                    ("height", ju64(u64::from(height))),
                    ("cropped", jbool(cropped)),
                    ("bounds", to_json_value(&bounds).map_err(strike_to_rpc)?),
                ]);
                if let Some(title) = active_window_title
                    && let Some(obj) = as_object_mut(&mut meta)
                {
                    obj.insert("active_window_title".to_owned(), jstr(title));
                }
                if let Some(h) = effective_handle
                    && let Some(obj) = as_object_mut(&mut meta)
                {
                    obj.insert("state_handle".to_owned(), jstr(h.as_str()));
                }

                // Update baseline immediately on observation capture.
                {
                    let mut g = views.lock().unwrap_or_else(|e| e.into_inner());
                    g.last_view = Some(ViewBaseline {
                        observation_id,
                        surface_id,
                        bounds,
                        cropped,
                    });
                }

                let content = image_tool_result(&meta, vec![b64], false)?;
                Ok((
                    OutboundFrame {
                        payload: content,
                        _permits: vec![permit],
                        post_view: None,
                    },
                    minted_handle,
                ))
            }
            ObserveBackendReply::Unchanged {
                observation_id,
                surface_id,
            } => {
                let mut meta = jobj([
                    ("status", jstr("unchanged")),
                    ("observation_id", ju64(observation_id)),
                    ("surface_id", ju64(surface_id)),
                ]);
                if let Some(h) = effective_handle
                    && let Some(obj) = as_object_mut(&mut meta)
                {
                    obj.insert("state_handle".to_owned(), jstr(h.as_str()));
                }
                Ok((
                    OutboundFrame::plain(text_tool_result(&meta, false)?),
                    minted_handle,
                ))
            }
            ObserveBackendReply::SemanticOnly {
                observation_id,
                sampled_mono_us,
                elements,
            } => {
                let mut meta = if let Some(ref query) = params.task_reference {
                    let search = filter_uia_candidates(&elements, query);
                    jobj([
                        ("observation_id", ju64(observation_id)),
                        ("sampled_mono_us", jstr(sampled_mono_us.to_string())),
                        ("task_reference", jstr(search.task_reference)),
                        (
                            "candidates",
                            to_json_value(&search.candidates).map_err(strike_to_rpc)?,
                        ),
                        ("total_matches", ju64(search.total_matches as u64)),
                        ("ambiguous", jbool(search.ambiguous)),
                        ("truncated", jbool(search.truncated)),
                    ])
                } else {
                    let safe_elements: Vec<_> =
                        elements.into_iter().filter(|el| !el.is_password).collect();
                    jobj([
                        ("observation_id", ju64(observation_id)),
                        ("sampled_mono_us", jstr(sampled_mono_us.to_string())),
                        (
                            "elements",
                            to_json_value(&safe_elements).map_err(strike_to_rpc)?,
                        ),
                    ])
                };
                if let Some(h) = effective_handle
                    && let Some(obj) = as_object_mut(&mut meta)
                {
                    obj.insert("state_handle".to_owned(), jstr(h.as_str()));
                }
                Ok((
                    OutboundFrame::plain(text_tool_result(&meta, false)?),
                    minted_handle,
                ))
            }
        }
    }

    fn call_desktop_act(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
    ) -> Result<OutboundFrame, JsonValue> {
        let params = DesktopActParams::parse(args)?;
        let is_priority_release = matches!(
            params.body,
            DesktopActBody::Single(SingleAction::Release { .. } | SingleAction::ReleaseAll { .. })
        );

        let status = self.backend.session_status().map_err(strike_to_rpc)?;
        if status.state.is_blocked() && !is_priority_release {
            return Err(rpc_blocked(
                status.state.as_str(),
                "Desktop actuation blocked while session is paused, reviewing, or stopped.",
            ));
        }

        let views = self.views_for(scope)?;
        let is_workflow = matches!(params.body, DesktopActBody::Workflow(_));
        if (is_workflow || params.return_observation)
            && views
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .last_view
                .as_ref()
                .is_some_and(|v| v.cropped)
        {
            return Err(rpc_error(
                -32602,
                "Obtain a fresh full desktop_observe frame after a cropped roi capture before workflow_v1 or return_observation.",
            ));
        }

        // Wave A IdempotencyLedger reservation whenever request_id is supplied.
        let reservation_id = if let Some(ref req_id) = params.request_id {
            let canonical_req = jobj([("tool", jstr("desktop_act")), ("args", args.clone())]);
            match self
                .idempotency
                .reserve(scope, req_id, &canonical_req)
                .map_err(strike_to_rpc)?
            {
                McpIdempotencyDecision::Execute { reservation_id } => {
                    let _ = self.idempotency.mark_running(&reservation_id, req_id);
                    Some(reservation_id)
                }
                McpIdempotencyDecision::Replay(cached) => {
                    return Ok(OutboundFrame::plain(cached));
                }
                McpIdempotencyDecision::InFlight { .. } => {
                    return Err(rpc_error(-32602, "request_id already in flight"));
                }
                McpIdempotencyDecision::OwnerLost { reason, .. } => {
                    return Err(rpc_error(
                        -32000,
                        format!(
                            "Previous request owner lost; inspect screen before retrying: {reason}"
                        ),
                    ));
                }
                McpIdempotencyDecision::Conflict { .. } => {
                    return Err(rpc_error(
                        -32602,
                        "Idempotency conflict: request_id already bound to different arguments",
                    ));
                }
            }
        } else {
            None
        };

        let reply = match self.backend.act(&params) {
            Ok(r) => r,
            Err(err) => {
                if let Some(ref res_id) = reservation_id {
                    let _ = self.idempotency.mark_owner_lost(res_id, &err.to_string());
                }
                return Err(strike_to_rpc(err));
            }
        };

        let failed = matches!(reply.batch, Some(BatchOutcome::Aborted { .. }));
        let mut data = jobj([("status", jstr(reply.status))]);
        if let Some(obj) = as_object_mut(&mut data) {
            if let Some(obs_id) = reply.observation_id {
                obj.insert("observation_id".to_owned(), ju64(obs_id));
            }
            if let Some(ref batch) = reply.batch {
                obj.insert(
                    "batch".to_owned(),
                    to_json_value(batch).map_err(strike_to_rpc)?,
                );
            }
            if let Some(ref detail) = reply.detail {
                obj.insert("detail".to_owned(), jstr(detail.clone()));
            }
            if let Some(ref req_id) = params.request_id {
                obj.insert("request_id".to_owned(), jstr(req_id.clone()));
            }
        }

        // Encode checkpoint screenshots + optional final post-action observation under 32 MiB budget.
        let mut encoded_images = Vec::new();
        let mut permits = Vec::new();
        let mut checkpoint_metas = Vec::new();

        for cp in reply.checkpoints {
            if let Ok((b64, permit)) =
                encode_base64_with_budget(&self.image_budget, &cp.jpeg_bytes, self.encode_timeout)
            {
                checkpoint_metas.push(jobj([
                    ("step", ju64(u64::from(cp.step))),
                    ("observation_id", ju64(cp.observation_id)),
                    ("width", ju64(u64::from(cp.width))),
                    ("height", ju64(u64::from(cp.height))),
                ]));
                encoded_images.push(b64);
                permits.push(permit);
            }
        }
        if !checkpoint_metas.is_empty()
            && let Some(obj) = as_object_mut(&mut data)
        {
            obj.insert("checkpoints".to_owned(), jarr(checkpoint_metas));
        }

        let mut post_view = None;
        if params.return_observation {
            if let Some(post) = reply.post_observation {
                match encode_base64_with_budget(
                    &self.image_budget,
                    &post.jpeg_bytes,
                    self.encode_timeout,
                ) {
                    Ok((b64, permit)) => {
                        let prev_id = views
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .last_view
                            .as_ref()
                            .map(|v| v.observation_id);
                        post_view = Some(PostViewCommit {
                            views: Arc::clone(&views),
                            previous_id: prev_id,
                            next: ViewBaseline {
                                observation_id: post.observation_id,
                                surface_id: post.surface_id,
                                bounds: post.bounds,
                                cropped: false,
                            },
                        });
                        if let Some(obj) = as_object_mut(&mut data) {
                            obj.insert(
                                "observation".to_owned(),
                                jobj([
                                    ("observation_id", ju64(post.observation_id)),
                                    ("surface_id", ju64(post.surface_id)),
                                    ("width", ju64(u64::from(post.width))),
                                    ("height", ju64(u64::from(post.height))),
                                ]),
                            );
                        }
                        encoded_images.push(b64);
                        permits.push(permit);
                    }
                    Err(_) => {
                        if let Some(obj) = as_object_mut(&mut data) {
                            obj.insert(
                                "observation_error".to_owned(),
                                jstr("Post-action observation exceeded Base64 budget; call desktop_observe without repeating the action."),
                            );
                            obj.insert("retryable".to_owned(), jbool(false));
                        }
                    }
                }
            } else if let Some(obj) = as_object_mut(&mut data) {
                obj.insert(
                    "observation_error".to_owned(),
                    jstr("Post-action observation unavailable; call desktop_observe without repeating the action."),
                );
                obj.insert("retryable".to_owned(), jbool(false));
            }
        }

        // Persist lightweight text receipt (without raw JPEG base64 bloat) in IdempotencyLedger.
        let text_receipt = text_tool_result(&data, failed)?;
        if let Some(ref res_id) = reservation_id {
            let _ = self.idempotency.complete(res_id, text_receipt.clone());
        }

        if encoded_images.is_empty() {
            Ok(OutboundFrame::plain(text_receipt))
        } else {
            let payload = image_tool_result(&data, encoded_images, failed)?;
            Ok(OutboundFrame {
                payload,
                _permits: permits,
                post_view,
            })
        }
    }

    fn call_overlay_annotate(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
    ) -> Result<OutboundFrame, JsonValue> {
        let params = OverlayAnnotateParams::parse(args)?;

        let reservation_id = if let Some(ref req_id) = params.request_id {
            let canonical_req = jobj([("tool", jstr("overlay_annotate")), ("args", args.clone())]);
            match self
                .idempotency
                .reserve(scope, req_id, &canonical_req)
                .map_err(strike_to_rpc)?
            {
                McpIdempotencyDecision::Execute { reservation_id } => Some(reservation_id),
                McpIdempotencyDecision::Replay(cached) => return Ok(OutboundFrame::plain(cached)),
                McpIdempotencyDecision::InFlight { .. } => {
                    return Err(rpc_error(-32602, "request_id already in flight"));
                }
                McpIdempotencyDecision::OwnerLost { reason, .. } => {
                    return Err(rpc_error(-32000, reason));
                }
                McpIdempotencyDecision::Conflict { .. } => {
                    return Err(rpc_error(
                        -32602,
                        "Idempotency conflict on overlay_annotate request_id",
                    ));
                }
            }
        } else {
            None
        };

        // Overlay annotation is explicitly read-only and allowed in Guide mode.
        let res = self
            .backend
            .overlay_annotate(&params)
            .map_err(strike_to_rpc)?;
        let data = to_json_value(&res).map_err(strike_to_rpc)?;
        let payload = text_tool_result(&data, false)?;
        if let Some(ref res_id) = reservation_id {
            let _ = self.idempotency.complete(res_id, payload.clone());
        }
        Ok(OutboundFrame::plain(payload))
    }

    fn call_session_status(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
        guard: &InFlightGuard,
    ) -> Result<OutboundFrame, JsonValue> {
        let params = SessionStatusParams::parse(args)?;
        match params {
            SessionStatusParams::Status => {
                let status = self.backend.session_status().map_err(strike_to_rpc)?;
                let mut data = to_json_value(&status).map_err(strike_to_rpc)?;
                if let Some(obj) = as_object_mut(&mut data) {
                    obj.insert(
                        "available_base64_budget_bytes".to_owned(),
                        ju64(self.image_budget.available_permits() as u64),
                    );
                }
                Ok(OutboundFrame::plain(text_tool_result(&data, false)?))
            }
            SessionStatusParams::GetResult {
                request_id,
                wait_ms,
            } => {
                let outcome = self.idempotency.lookup_or_wait(
                    scope,
                    &request_id,
                    wait_ms,
                    guard.cancel_flag.as_deref(),
                );
                match outcome {
                    ResultLookupOutcome::Found(receipt) => Ok(OutboundFrame::plain(receipt)),
                    ResultLookupOutcome::Pending {
                        reservation_id,
                        timed_out,
                    } => {
                        let data = jobj([
                            ("request_id", jstr(request_id)),
                            ("reservation_id", jstr(reservation_id)),
                            ("state", jstr("pending")),
                            ("timed_out", jbool(timed_out)),
                        ]);
                        Ok(OutboundFrame::plain(text_tool_result(&data, false)?))
                    }
                    ResultLookupOutcome::OwnerLost { reason } => {
                        let data = jobj([
                            ("request_id", jstr(request_id)),
                            ("state", jstr("owner_lost")),
                            ("reason", jstr(reason)),
                        ]);
                        Ok(OutboundFrame::plain(text_tool_result(&data, true)?))
                    }
                    ResultLookupOutcome::NotFound => {
                        let data = jobj([
                            ("request_id", jstr(request_id)),
                            ("state", jstr("result_unavailable")),
                        ]);
                        Ok(OutboundFrame::plain(text_tool_result(&data, true)?))
                    }
                }
            }
            SessionStatusParams::TakeCommand { request_id } => {
                let data = jobj([
                    ("request_id", jstr(request_id)),
                    ("command", JsonValue::Null),
                    ("status", jstr("empty")),
                ]);
                Ok(OutboundFrame::plain(text_tool_result(&data, false)?))
            }
        }
    }

    fn call_session_resume(&self, args: &JsonValue) -> Result<OutboundFrame, JsonValue> {
        tools::validate_empty_args(args)?;
        // Strictly read-only: NEVER clears physical pause, stop, or review card.
        let status = self.backend.session_status().map_err(strike_to_rpc)?;
        if status.state.is_blocked() {
            return Err(rpc_blocked(
                status.state.as_str(),
                "Session remains paused or stopped; physical operator resume is required.",
            ));
        }
        let data = to_json_value(&status).map_err(strike_to_rpc)?;
        Ok(OutboundFrame::plain(text_tool_result(&data, false)?))
    }

    fn call_session_stop(&self, args: &JsonValue) -> Result<OutboundFrame, JsonValue> {
        tools::validate_empty_args(args)?;
        let status = self.backend.session_stop().map_err(strike_to_rpc)?;
        let data = to_json_value(&status).map_err(strike_to_rpc)?;
        Ok(OutboundFrame::plain(text_tool_result(&data, false)?))
    }

    fn call_terminal_op(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
    ) -> Result<OutboundFrame, JsonValue> {
        let params = TerminalOpParams::parse(args)?;
        let status = self.backend.session_status().map_err(strike_to_rpc)?;
        if status.state.is_blocked() && params.op != TerminalOpKind::Cancel {
            return Err(rpc_blocked(
                status.state.as_str(),
                "Terminal operation blocked while session is paused or stopped.",
            ));
        }
        let is_mutating = matches!(
            params.op,
            TerminalOpKind::Execute | TerminalOpKind::ExecuteAsync | TerminalOpKind::WriteFile
        );
        if is_mutating && matches!(status.mode, AgentMode::Guide | AgentMode::DryRun) {
            return Err(rpc_error(
                -32001,
                format!(
                    "Mutating terminal operation '{:?}' is blocked in {:?} mode",
                    params.op, status.mode
                ),
            ));
        }
        if matches!(
            params.op,
            TerminalOpKind::Execute | TerminalOpKind::ExecuteAsync
        ) && let Some(ref cmd) = params.command
        {
            check_terminal_safety(status.mode, cmd)?;
        }

        let reservation_id = if let Some(ref req_id) = params.request_id {
            let canonical_req = jobj([("tool", jstr("terminal_exec")), ("args", args.clone())]);
            match self
                .idempotency
                .reserve(scope, req_id, &canonical_req)
                .map_err(strike_to_rpc)?
            {
                McpIdempotencyDecision::Execute { reservation_id } => Some(reservation_id),
                McpIdempotencyDecision::Replay(cached) => return Ok(OutboundFrame::plain(cached)),
                McpIdempotencyDecision::InFlight { .. } => {
                    return Err(rpc_error(-32602, "request_id already in flight"));
                }
                McpIdempotencyDecision::OwnerLost { reason, .. } => {
                    return Err(rpc_error(-32000, reason));
                }
                McpIdempotencyDecision::Conflict { .. } => {
                    return Err(rpc_error(
                        -32602,
                        "Idempotency conflict on terminal request_id",
                    ));
                }
            }
        } else {
            None
        };

        let res = self.backend.terminal_op(&params).map_err(strike_to_rpc)?;
        let data = to_json_value(&res).map_err(strike_to_rpc)?;
        let payload = text_tool_result(&data, !res.ok)?;
        if let Some(ref res_id) = reservation_id {
            let _ = self.idempotency.complete(res_id, payload.clone());
        }
        Ok(OutboundFrame::plain(payload))
    }

    fn call_browser_act(
        &self,
        args: &JsonValue,
        scope: &ProtocolScope,
        default_observe: bool,
    ) -> Result<OutboundFrame, JsonValue> {
        let params = BrowserActParams::parse(args, default_observe)?;
        let status = self.backend.session_status().map_err(strike_to_rpc)?;
        let is_read_only = matches!(
            params.op,
            BrowserOpKind::Observe | BrowserOpKind::ListSelectOptions
        );
        if status.state.is_blocked() {
            return Err(rpc_blocked(
                status.state.as_str(),
                "Browser operation blocked while session is paused or stopped.",
            ));
        }
        if matches!(status.mode, AgentMode::Guide | AgentMode::DryRun) && !is_read_only {
            return Err(rpc_error(
                -32001,
                format!(
                    "Mutating browser operations are blocked in {:?} mode",
                    status.mode
                ),
            ));
        }

        let reservation_id = if let Some(ref req_id) = params.request_id {
            let canonical_req = jobj([("tool", jstr("browser_act")), ("args", args.clone())]);
            match self
                .idempotency
                .reserve(scope, req_id, &canonical_req)
                .map_err(strike_to_rpc)?
            {
                McpIdempotencyDecision::Execute { reservation_id } => Some(reservation_id),
                McpIdempotencyDecision::Replay(cached) => return Ok(OutboundFrame::plain(cached)),
                McpIdempotencyDecision::InFlight { .. } => {
                    return Err(rpc_error(-32602, "request_id already in flight"));
                }
                McpIdempotencyDecision::OwnerLost { reason, .. } => {
                    return Err(rpc_error(-32000, reason));
                }
                McpIdempotencyDecision::Conflict { .. } => {
                    return Err(rpc_error(
                        -32602,
                        "Idempotency conflict on browser request_id",
                    ));
                }
            }
        } else {
            None
        };

        let res = self.backend.browser_act(&params).map_err(strike_to_rpc)?;
        let data = to_json_value(&res).map_err(strike_to_rpc)?;
        let payload = text_tool_result(&data, !res.ok)?;
        if let Some(ref res_id) = reservation_id {
            let _ = self.idempotency.complete(res_id, payload.clone());
        }
        Ok(OutboundFrame::plain(payload))
    }
}

fn is_long_poll_wait_request(req: &JsonValue) -> bool {
    req.get("method").and_then(JsonValue::as_str) == Some("tools/call")
        && req
            .get("params")
            .and_then(|p| p.get("name"))
            .and_then(JsonValue::as_str)
            == Some("session_status")
        && req
            .get("params")
            .and_then(|p| p.get("arguments"))
            .and_then(|a| a.get("wait_ms"))
            .and_then(protocol::as_u64)
            .is_some_and(|ms| ms > 0)
}

fn text_tool_result(data: &JsonValue, is_error: bool) -> Result<JsonValue, JsonValue> {
    let text = to_compact_json(data).map_err(strike_to_rpc)?;
    Ok(jobj([
        (
            "content",
            jarr(vec![jobj([("type", jstr("text")), ("text", jstr(text))])]),
        ),
        ("structuredContent", data.clone()),
        ("isError", jbool(is_error)),
    ]))
}

fn image_tool_result(
    meta: &JsonValue,
    images_b64: Vec<String>,
    is_error: bool,
) -> Result<JsonValue, JsonValue> {
    let text = to_compact_json(meta).map_err(strike_to_rpc)?;
    let mut content = Vec::with_capacity(1 + images_b64.len());
    content.push(jobj([("type", jstr("text")), ("text", jstr(text))]));
    for data in images_b64 {
        content.push(jobj([
            ("type", jstr("image")),
            ("mimeType", jstr("image/jpeg")),
            ("data", jstr(data)),
        ]));
    }
    Ok(jobj([
        ("content", jarr(content)),
        ("structuredContent", meta.clone()),
        ("isError", jbool(is_error)),
    ]))
}

fn strike_to_rpc(err: StrikeError) -> JsonValue {
    match err {
        StrikeError::InvalidRequest { reason }
        | StrikeError::InvalidTarget { reason, .. }
        | StrikeError::ValidationFailed { reason, .. } => rpc_error(-32602, reason),
        StrikeError::ResourceBusy { .. } | StrikeError::QueueFull { .. } => rpc_busy(),
        StrikeError::PolicyRefused { reason, .. } => rpc_blocked("policy_refused", &reason),
        StrikeError::AuthorityRevoked { .. } => {
            rpc_blocked("stopped", "Execution authority revoked")
        }
        other => rpc_error(-32000, other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    use crate::authority::{ExecutionEpoch, SurfaceBindingRef};
    use crate::ledger::json_codec::parse_json_str;
    use crate::region_guard::PolicyWindow;
    use crate::types::UiElement;

    struct FakeBackendState {
        mode: AgentMode,
        lifecycle: SessionLifecycleState,
        epoch: ExecutionEpoch,
        obs_id: u64,
        scene_rev: u64,
        held_inputs: usize,
        act_calls: usize,
        stop_calls: usize,
        overlay_shapes: Vec<OverlayAnnotationShape>,
        terminal_cmds: Vec<String>,
        browser_url: Option<String>,
        elements: Vec<UiElement>,
    }

    struct FakeBackend {
        state: Mutex<FakeBackendState>,
    }

    impl FakeBackend {
        fn new(mode: AgentMode) -> Self {
            Self {
                state: Mutex::new(FakeBackendState {
                    mode,
                    lifecycle: SessionLifecycleState::Active,
                    epoch: ExecutionEpoch::INITIAL,
                    obs_id: 1,
                    scene_rev: 1,
                    held_inputs: 2,
                    act_calls: 0,
                    stop_calls: 0,
                    overlay_shapes: Vec::new(),
                    terminal_cmds: Vec::new(),
                    browser_url: None,
                    elements: vec![
                        UiElement {
                            runtime_id: vec![10],
                            name: "Search Box".into(),
                            control_type: "Edit".into(),
                            bounds: [100, 100, 400, 130],
                            is_enabled: true,
                            is_password: false,
                            is_selected: None,
                            is_checked: None,
                            is_expanded: None,
                        },
                        UiElement {
                            runtime_id: vec![11],
                            name: "Search Secret".into(),
                            control_type: "Edit".into(),
                            bounds: [100, 140, 400, 170],
                            is_enabled: true,
                            is_password: true,
                            is_selected: None,
                            is_checked: None,
                            is_expanded: None,
                        },
                    ],
                }),
            }
        }
    }

    impl McpBackend for FakeBackend {
        fn session_status(&self) -> Result<SessionSnapshot, StrikeError> {
            let g = self.state.lock().unwrap();
            Ok(SessionSnapshot {
                session_id: "sess-test-1".into(),
                mode: g.mode,
                state: g.lifecycle,
                execution_epoch: g.epoch,
                generation_id: 1,
                scene_revision: g.scene_rev,
                observation_id: Some(g.obs_id),
                held_inputs_count: g.held_inputs,
                capabilities: HostCapabilitiesSnapshot::default(),
            })
        }

        fn session_stop(&self) -> Result<SessionSnapshot, StrikeError> {
            let mut g = self.state.lock().unwrap();
            g.stop_calls += 1;
            g.held_inputs = 0;
            g.lifecycle = SessionLifecycleState::Stopped;
            g.epoch = g.epoch.next();
            drop(g);
            self.session_status()
        }

        fn observe(
            &self,
            params: &DesktopObserveParams,
        ) -> Result<ObserveBackendReply, StrikeError> {
            let mut g = self.state.lock().unwrap();
            if !params.include_image {
                return Ok(ObserveBackendReply::SemanticOnly {
                    observation_id: g.obs_id,
                    sampled_mono_us: 999_001,
                    elements: g.elements.clone(),
                });
            }
            if params.since_observation_id == Some(g.obs_id) {
                return Ok(ObserveBackendReply::Unchanged {
                    observation_id: g.obs_id,
                    surface_id: 1,
                });
            }
            g.obs_id += 1;
            let bounds = params.roi.unwrap_or(ScreenRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            });
            Ok(ObserveBackendReply::Full {
                observation_id: g.obs_id,
                surface_id: 1,
                monitor_id: params
                    .monitor_id
                    .clone()
                    .unwrap_or_else(|| "primary".into()),
                bounds,
                width: bounds.width,
                height: bounds.height,
                cropped: params.roi.is_some(),
                active_window_title: Some("SkyStrike Studio".into()),
                jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9],
            })
        }

        fn act(&self, params: &DesktopActParams) -> Result<ActBackendReply, StrikeError> {
            let mut g = self.state.lock().unwrap();
            g.act_calls += 1;
            match &params.body {
                DesktopActBody::Workflow(wf) => {
                    let now = std::time::Instant::now();
                    let scope = WorkflowScope::new(
                        now,
                        SurfaceBindingRef {
                            surface_id: 1,
                            binding_generation: 1,
                        },
                        1,
                        1,
                        PolicyWindow {
                            id: "0x10".into(),
                            app: Some("notepad.exe".into()),
                            process_id: Some(1234),
                            creation_time_100ns: Some(555),
                        },
                        ScreenRect {
                            x: 0,
                            y: 0,
                            width: 1920,
                            height: 1080,
                        },
                    );
                    let mut obs_seq = g.obs_id;
                    let res = execute_workflow(
                        wf,
                        &scope,
                        g.mode == AgentMode::DryRun,
                        || now,
                        |_ord, _step| Ok(()),
                        |ord| {
                            obs_seq += 1;
                            Ok(CheckpointFrame {
                                step: ord,
                                observation_id: obs_seq,
                                width: 640,
                                height: 360,
                                jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                            })
                        },
                    )?;
                    g.obs_id = obs_seq + 1;
                    let post_obs = params.return_observation.then(|| PostObservationFrame {
                        observation_id: g.obs_id,
                        surface_id: 1,
                        bounds: ScreenRect {
                            x: 0,
                            y: 0,
                            width: 1920,
                            height: 1080,
                        },
                        width: 1920,
                        height: 1080,
                        jpeg_bytes: vec![0xFF, 0xD8, 0x00, 0x01, 0xFF, 0xD9],
                    });
                    Ok(ActBackendReply {
                        status: "completed".into(),
                        observation_id: Some(g.obs_id),
                        batch: Some(res.outcome),
                        checkpoints: res.checkpoints,
                        post_observation: post_obs,
                        detail: None,
                    })
                }
                DesktopActBody::Block(block) => {
                    g.obs_id += 1;
                    Ok(ActBackendReply {
                        status: "completed".into(),
                        observation_id: Some(g.obs_id),
                        batch: Some(BatchOutcome::Completed {
                            completed_steps: block.steps().len(),
                            planned_steps: block.steps().len(),
                        }),
                        checkpoints: Vec::new(),
                        post_observation: None,
                        detail: None,
                    })
                }
                DesktopActBody::Single(_) | DesktopActBody::Semantic(_) => {
                    g.obs_id += 1;
                    let post_obs = params.return_observation.then(|| PostObservationFrame {
                        observation_id: g.obs_id,
                        surface_id: 1,
                        bounds: ScreenRect {
                            x: 0,
                            y: 0,
                            width: 1920,
                            height: 1080,
                        },
                        width: 1920,
                        height: 1080,
                        jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                    });
                    Ok(ActBackendReply {
                        status: "executed".into(),
                        observation_id: Some(g.obs_id),
                        batch: None,
                        checkpoints: Vec::new(),
                        post_observation: post_obs,
                        detail: None,
                    })
                }
            }
        }

        fn overlay_annotate(
            &self,
            params: &OverlayAnnotateParams,
        ) -> Result<OverlayAnnotateResult, StrikeError> {
            let mut g = self.state.lock().unwrap();
            g.scene_rev += 1;
            g.overlay_shapes = params.shapes.clone();
            Ok(OverlayAnnotateResult {
                scene_revision: g.scene_rev,
                shape_count: g.overlay_shapes.len(),
                cleared: g.overlay_shapes.is_empty(),
            })
        }

        fn terminal_op(&self, params: &TerminalOpParams) -> Result<TerminalOpResult, StrikeError> {
            let mut g = self.state.lock().unwrap();
            if let Some(ref cmd) = params.command {
                g.terminal_cmds.push(cmd.clone());
            }
            Ok(TerminalOpResult {
                ok: true,
                op: params.op,
                session_id: Some(params.session_id.clone().unwrap_or_else(|| "term-1".into())),
                op_id: Some("op-1".into()),
                exit_code: Some(0),
                cwd: Some("C:\\Dev\\StrikeSuite".into()),
                output: Some("ok\n".into()),
                truncated: false,
            })
        }

        fn browser_act(&self, params: &BrowserActParams) -> Result<BrowserOpResult, StrikeError> {
            let mut g = self.state.lock().unwrap();
            if let Some(ref url) = params.url {
                g.browser_url = Some(url.clone());
            }
            Ok(BrowserOpResult {
                ok: true,
                op: params.op,
                session_id: Some("br-1".into()),
                tab_id: Some("tab-1".into()),
                url: g.browser_url.clone(),
                title: Some("SkyStrike Docs".into()),
                options: Vec::new(),
                summary: Some("ready".into()),
            })
        }
    }

    #[test]
    fn stateful_2025_end_to_end_all_8_tools_and_idempotency() {
        let backend = Arc::new(FakeBackend::new(AgentMode::Drive));
        let server = Arc::new(McpServer::new(Arc::clone(&backend)));

        // 1. initialize (2025-11-25)
        let init = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            init.payload
                .get("result")
                .and_then(|r| r.get("protocolVersion")),
            Some(&jstr("2025-11-25"))
        );

        // 2. tools/list -> 8 tools
        let list = server
            .handle_request(
                parse_json_str(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            list.payload
                .get("result")
                .and_then(|r| r.get("tools"))
                .and_then(protocol::as_array)
                .map(<[_]>::len),
            Some(8)
        );

        // 3. desktop_observe full + unchanged + pixel-free task_reference
        let mut obs = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"monitor_id":"primary"}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert!(obs.reserved_base64_bytes() > 0);
        obs.delivered();
        drop(obs);
        assert_eq!(
            server.image_budget().available_permits(),
            MAX_QUEUED_BASE64_BYTES
        );

        let unchanged = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"since_observation_id":2}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            unchanged
                .payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("status")),
            Some(&jstr("unchanged"))
        );

        let sem = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"include_image":false,"task_reference":"search"}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            sem.payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("total_matches")),
            Some(&ju64(1))
        );

        // 4. desktop_act workflow_v1 with 3 checkpoints + return_observation + idempotency replay
        let wf_req = parse_json_str(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"desktop_act","arguments":{"request_id":"101","coordinates":"source_normalized","post_action":"automatic","return_observation":true,"workflow":{"steps":[{"click":{"target":{"point":{"x":0.5,"y":0.5}}}},{"type_text":{"text":"hello"}},{"press_key":{"chord":["Enter"]}},{"wait":{"ms":100}},{"press_key":{"chord":["Tab"]}}],"checkpoints":[1,2,4]}}}}"#,
        )
        .unwrap();
        let mut wf_res = server.handle_request(wf_req.clone()).unwrap();
        // 1 text + 3 checkpoint images + 1 final post-action image = 5 content items.
        assert_eq!(
            wf_res
                .payload
                .get("result")
                .and_then(|r| r.get("content"))
                .and_then(protocol::as_array)
                .map(<[_]>::len),
            Some(5)
        );
        wf_res.delivered();
        drop(wf_res);
        assert_eq!(backend.state.lock().unwrap().act_calls, 1);

        // Replaying identical request_id "101" does NOT re-execute backend.act()!
        let _replay = server.handle_request(wf_req).unwrap();
        assert_eq!(backend.state.lock().unwrap().act_calls, 1);

        // Look up request_id "101" via session_status(get_result).
        let lookup = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"session_status","arguments":{"get_result":"101","wait_ms":100}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            lookup
                .payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("status")),
            Some(&jstr("completed"))
        );

        // 5. overlay_annotate (works even in Guide mode)
        let ann = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"overlay_annotate","arguments":{"shapes":[{"circle":{"center":{"x":0.5,"y":0.5},"radius_px":20.0}}]}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            ann.payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("shape_count")),
            Some(&ju64(1))
        );

        // 6. terminal_exec + terminal_op alias
        let term = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"terminal_op","arguments":{"op":"execute","command":"git status"}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            term.payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("exit_code")),
            Some(&ju64(0))
        );

        // 7. browser_act + browser_observe alias
        let br_open = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"browser_act","arguments":{"op":"open","url":"https://skystrike.dev/docs"}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            br_open
                .payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("url")),
            Some(&jstr("https://skystrike.dev/docs"))
        );
        let br_obs = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"browser_observe","arguments":{}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            br_obs
                .payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("ok")),
            Some(&jbool(true))
        );

        // 8. session_stop + read-only session_resume refusal while stopped
        let stop = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"session_stop","arguments":{}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            stop.payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("state")),
            Some(&jstr("stopped"))
        );
        let resume = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"session_resume","arguments":{}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            resume.payload.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32001))
        );
    }

    #[test]
    fn stateless_2026_discover_mints_state_handle_and_enforces_scoping() {
        let backend = Arc::new(FakeBackend::new(AgentMode::Drive));
        let server = Arc::new(McpServer::new(backend));

        // 1. server/discover
        let disc = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":"d1","method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            disc.payload.get("result").and_then(|r| r.get("ttlMs")),
            Some(&ju64(0))
        );
        assert_eq!(
            disc.payload.get("result").and_then(|r| r.get("cacheScope")),
            Some(&jstr("private"))
        );

        // 2. session_status without state_handle rejected.
        let no_handle = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":"s1","method":"tools/call","params":{"name":"session_status","arguments":{},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            no_handle.payload.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32602))
        );

        // 3. Initial desktop_observe mints state_handle.
        let obs = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":"o1","method":"tools/call","params":{"name":"desktop_observe","arguments":{},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        let handle = obs
            .payload
            .get("result")
            .and_then(|r| r.get("_meta"))
            .and_then(|m| m.get("state_handle"))
            .and_then(JsonValue::as_str)
            .expect("initial stateless desktop_observe must mint state_handle")
            .to_owned();

        // 4. Subsequent session_status with minted state_handle succeeds and echoes it.
        let status_req = format!(
            r#"{{"jsonrpc":"2.0","id":"s2","method":"tools/call","params":{{"name":"session_status","arguments":{{"state_handle":"{handle}"}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#
        );
        let status = server
            .handle_request(parse_json_str(&status_req).unwrap())
            .unwrap();
        assert_eq!(
            status
                .payload
                .get("result")
                .and_then(|r| r.get("_meta"))
                .and_then(|m| m.get("state_handle")),
            Some(&jstr(handle))
        );
    }

    #[test]
    fn stdio_loop_emits_pure_json_lines_and_rejects_policy_override() {
        let backend = Arc::new(FakeBackend::new(AgentMode::Guide));
        let server = Arc::new(McpServer::new(backend));

        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"desktop_act\",\"arguments\":{\"action\":{\"text\":\"ok\"},\"skip_review\":true}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"overlay_annotate\",\"arguments\":{\"shapes\":[]}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"session_stop\",\"arguments\":{}}}\n"
        );
        let reader = Cursor::new(input.as_bytes().to_vec());
        let mut out = Vec::new();
        server.serve_stdio_rw(reader, &mut out).unwrap();

        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4);
        let mut parsed = Vec::new();
        for line in lines {
            parsed.push(parse_json_str(line).expect("every stdout line must be pure JSON"));
        }
        // Policy override request #2 was rejected with -32602.
        let err_2 = parsed
            .iter()
            .find(|v| v.get("id") == Some(&ju64(2)))
            .expect("response id=2 present");
        assert_eq!(
            err_2.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32602))
        );
        // Guide-mode overlay_annotate #3 succeeded.
        let ok_3 = parsed
            .iter()
            .find(|v| v.get("id") == Some(&ju64(3)))
            .expect("response id=3 present");
        assert!(ok_3.get("result").is_some());
    }

    #[test]
    fn cropped_roi_blocks_workflow_until_full_observe_and_budget_never_blocks_stop() {
        let backend = Arc::new(FakeBackend::new(AgentMode::Drive));
        // Tight budget fitting exactly one 8-byte JPEG (12 Base64 bytes).
        let tight_budget = Arc::new(Semaphore::new(12));
        let server = Arc::new(McpServer::with_budget(
            Arc::clone(&backend),
            tight_budget,
            Some(Duration::ZERO),
        ));

        // 1. Cropped roi observe succeeds and charges 12 Base64 permits.
        let cropped = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"roi":{"x":10,"y":10,"width":200,"height":100}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(cropped.reserved_base64_bytes(), 12);

        // 2. While first image frame is undelivered/held, a second image observe returns -32002 busy.
        let busy_obs = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"desktop_observe","arguments":{}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            busy_obs.payload.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32002))
        );

        // 3. Workflow after cropped ROI is rejected even before budget check.
        let bad_wf = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"desktop_act","arguments":{"request_id":"55","workflow":{"steps":[{"press_key":{"chord":["Enter"]}}]}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            bad_wf.payload.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32602))
        );

        // 4. Even while Base64 budget is 100% exhausted, session_stop succeeds immediately!
        let stop = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"session_stop","arguments":{}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            stop.payload
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("state")),
            Some(&jstr("stopped"))
        );

        drop(cropped);
        assert_eq!(server.image_budget().available_permits(), 12);
    }

    #[test]
    fn idempotency_conflict_rejects_mismatched_payload_for_reused_request_id() {
        let backend = Arc::new(FakeBackend::new(AgentMode::Drive));
        let server = Arc::new(McpServer::new(Arc::clone(&backend)));

        let first = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"desktop_act","arguments":{"request_id":"900","action":{"text":"alpha"}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert!(first.payload.get("result").is_some());
        assert_eq!(backend.state.lock().unwrap().act_calls, 1);

        // Reusing request_id "900" with different text ("beta") MUST fail with -32602 conflict!
        let conflict = server
            .handle_request(
                parse_json_str(
                    r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"desktop_act","arguments":{"request_id":"900","action":{"text":"beta"}}}}"#,
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            conflict.payload.get("error").and_then(|e| e.get("code")),
            Some(&protocol::ji64(-32602))
        );
        assert_eq!(backend.state.lock().unwrap().act_calls, 1);
    }

    #[test]
    fn control_lane_preempts_blocked_terminal_exec_and_cancels_long_poll() {
        use std::io::BufReader;
        use std::sync::{Condvar, mpsc};

        struct BlockingBackend {
            started_tx: Mutex<Option<mpsc::Sender<()>>>,
            release: Arc<(Mutex<bool>, Condvar)>,
            stopped: Mutex<bool>,
        }

        impl McpBackend for BlockingBackend {
            fn session_status(&self) -> Result<SessionSnapshot, StrikeError> {
                let stopped = *self.stopped.lock().unwrap();
                Ok(SessionSnapshot {
                    session_id: "block-test".into(),
                    mode: AgentMode::Drive,
                    state: if stopped {
                        SessionLifecycleState::Stopped
                    } else {
                        SessionLifecycleState::Active
                    },
                    execution_epoch: ExecutionEpoch::INITIAL,
                    generation_id: 1,
                    scene_revision: 1,
                    observation_id: None,
                    held_inputs_count: 0,
                    capabilities: HostCapabilitiesSnapshot::default(),
                })
            }

            fn session_stop(&self) -> Result<SessionSnapshot, StrikeError> {
                *self.stopped.lock().unwrap() = true;
                self.session_status()
            }

            fn observe(
                &self,
                _: &DesktopObserveParams,
            ) -> Result<ObserveBackendReply, StrikeError> {
                Ok(ObserveBackendReply::SemanticOnly {
                    observation_id: 1,
                    sampled_mono_us: 1,
                    elements: Vec::new(),
                })
            }

            fn act(&self, _: &DesktopActParams) -> Result<ActBackendReply, StrikeError> {
                Ok(ActBackendReply {
                    status: "ok".into(),
                    observation_id: None,
                    batch: None,
                    checkpoints: Vec::new(),
                    post_observation: None,
                    detail: None,
                })
            }

            fn overlay_annotate(
                &self,
                _: &OverlayAnnotateParams,
            ) -> Result<OverlayAnnotateResult, StrikeError> {
                Ok(OverlayAnnotateResult {
                    scene_revision: 1,
                    shape_count: 0,
                    cleared: true,
                })
            }

            fn terminal_op(
                &self,
                params: &TerminalOpParams,
            ) -> Result<TerminalOpResult, StrikeError> {
                if let Some(tx) = self.started_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let (lock, cv) = &*self.release;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cv.wait(released).unwrap();
                }
                Ok(TerminalOpResult {
                    ok: true,
                    op: params.op,
                    session_id: Some("block-test".into()),
                    op_id: None,
                    exit_code: Some(0),
                    cwd: None,
                    output: Some("done".into()),
                    truncated: false,
                })
            }

            fn browser_act(
                &self,
                params: &BrowserActParams,
            ) -> Result<BrowserOpResult, StrikeError> {
                Ok(BrowserOpResult {
                    ok: true,
                    op: params.op,
                    session_id: None,
                    tab_id: None,
                    url: None,
                    title: None,
                    options: Vec::new(),
                    summary: None,
                })
            }
        }

        // Streaming pipe reader fed incrementally from this test thread.
        struct ChannelReader {
            rx: mpsc::Receiver<String>,
            buf: Vec<u8>,
            pos: usize,
        }
        impl io::Read for ChannelReader {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.buf.len() {
                    match self.rx.recv() {
                        Ok(s) => {
                            self.buf = s.into_bytes();
                            self.pos = 0;
                        }
                        Err(_) => return Ok(0),
                    }
                }
                let n = out.len().min(self.buf.len() - self.pos);
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }
        struct ChannelWriter {
            tx: mpsc::Sender<String>,
            partial: String,
        }
        impl io::Write for ChannelWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.partial.push_str(&String::from_utf8_lossy(buf));
                while let Some(idx) = self.partial.find('\n') {
                    let line = self.partial[..idx].to_owned();
                    self.partial.drain(..=idx);
                    let _ = self.tx.send(line);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let (started_tx, started_rx) = mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let backend = Arc::new(BlockingBackend {
            started_tx: Mutex::new(Some(started_tx)),
            release: Arc::clone(&release),
            stopped: Mutex::new(false),
        });
        let server = Arc::new(McpServer::new(backend));

        let (in_tx, in_rx) = mpsc::channel();
        let (out_tx, out_rx) = mpsc::channel();
        let srv_handle = Arc::clone(&server);
        let runner = thread::spawn(move || {
            let reader = BufReader::new(ChannelReader {
                rx: in_rx,
                buf: Vec::new(),
                pos: 0,
            });
            let writer = ChannelWriter {
                tx: out_tx,
                partial: String::new(),
            };
            srv_handle.serve_stdio_rw(reader, writer).unwrap();
        });

        // 1. Send a blocking terminal_exec on the Normal lane and wait until it enters backend.
        in_tx
            .send("{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"terminal_exec\",\"arguments\":{\"op\":\"execute\",\"command\":\"slow\"}}}\n".to_owned())
            .unwrap();
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("terminal_exec must enter backend");

        // 2. While Normal lane is blocked, send session_stop on Control lane -> MUST return immediately!
        in_tx
            .send("{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"session_stop\",\"arguments\":{}}}\n".to_owned())
            .unwrap();
        let stop_line = out_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("session_stop must preempt blocked terminal_exec immediately");
        let stop_val = parse_json_str(&stop_line).unwrap();
        assert_eq!(stop_val.get("id"), Some(&ju64(11)));
        assert_eq!(
            stop_val
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("state")),
            Some(&jstr("stopped"))
        );

        // 3. Unblock terminal_exec and verify its response arrives cleanly afterwards.
        {
            let (lock, cv) = &*release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        let term_line = out_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("terminal_exec reply must follow");
        let term_val = parse_json_str(&term_line).unwrap();
        assert_eq!(term_val.get("id"), Some(&ju64(10)));

        // 4. Verify Guide & DryRun modes block mutating write_file and browser_act!
        for mode in [AgentMode::Guide, AgentMode::DryRun] {
            let b = Arc::new(FakeBackend::new(mode));
            let s = McpServer::new(b);
            let wf_err = s
                .handle_request(
                    parse_json_str(
                        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"terminal_exec","arguments":{"op":"write_file","path":"a.txt","content":"hi"}}}"#,
                    )
                    .unwrap(),
                )
                .unwrap();
            assert_eq!(
                wf_err.payload.get("error").and_then(|e| e.get("code")),
                Some(&protocol::ji64(-32001)),
                "write_file must be blocked in {mode:?}"
            );
            let br_err = s
                .handle_request(
                    parse_json_str(
                        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"browser_act","arguments":{"op":"open","url":"https://example.com"}}}"#,
                    )
                    .unwrap(),
                )
                .unwrap();
            assert_eq!(
                br_err.payload.get("error").and_then(|e| e.get("code")),
                Some(&protocol::ji64(-32001)),
                "browser open must be blocked in {mode:?}"
            );
        }

        drop(in_tx);
        runner.join().unwrap();
    }

    #[test]
    fn long_poll_waiter_cap_returns_busy_and_preserves_session_stop_preemption() {
        use std::io::BufReader;
        use std::sync::mpsc;

        struct PipeReader {
            rx: mpsc::Receiver<String>,
            buf: Vec<u8>,
            pos: usize,
        }
        impl io::Read for PipeReader {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.buf.len() {
                    match self.rx.recv() {
                        Ok(s) => {
                            self.buf = s.into_bytes();
                            self.pos = 0;
                        }
                        Err(_) => return Ok(0),
                    }
                }
                let n = out.len().min(self.buf.len() - self.pos);
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }
        struct PipeWriter {
            tx: mpsc::Sender<String>,
            partial: String,
        }
        impl io::Write for PipeWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.partial.push_str(&String::from_utf8_lossy(buf));
                while let Some(idx) = self.partial.find('\n') {
                    let line = self.partial[..idx].to_owned();
                    self.partial.drain(..=idx);
                    let _ = self.tx.send(line);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let backend = Arc::new(FakeBackend::new(AgentMode::Drive));
        let server = Arc::new(McpServer::new(backend));

        // 1. Mint 3 independent stateless 2026-07-28 client scopes (`h1`, `h2`, `h3`).
        // Each scope allows up to `MAX_CONCURRENT_WAITS` (4) waits, so `h1` + `h2` can saturate
        // the global `MAX_LONG_POLL_WAITER_THREADS` (8) cap while `h3` still has 0 scope waits.
        let mut handles = Vec::new();
        for idx in 1..=3 {
            let obs = server
                .handle_request(
                    parse_json_str(&format!(
                        r#"{{"jsonrpc":"2.0","id":"mint-{idx}","method":"tools/call","params":{{"name":"desktop_observe","arguments":{{"include_image":false}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#
                    ))
                    .unwrap(),
                )
                .unwrap();
            let h = obs
                .payload
                .get("result")
                .and_then(|r| r.get("_meta"))
                .and_then(|m| m.get("state_handle"))
                .and_then(JsonValue::as_str)
                .expect("must mint stateless state_handle")
                .to_owned();
            handles.push(h);
        }

        // 2. Reserve one in-flight mutation per scope so long-poll waiters genuinely block.
        let mut res_ids = Vec::new();
        for (i, h) in handles.iter().enumerate() {
            let scope = ProtocolScope::Stateless(Some(StateHandle(h.clone())));
            let req_id = format!("{}", 901 + i);
            let decision = server
                .idempotency()
                .reserve(&scope, &req_id, &jobj([("req", jstr(&req_id))]))
                .unwrap();
            match decision {
                McpIdempotencyDecision::Execute { reservation_id } => res_ids.push(reservation_id),
                other => panic!("expected Execute reservation, got {other:?}"),
            }
        }

        let (in_tx, in_rx) = mpsc::channel();
        let (out_tx, out_rx) = mpsc::channel();
        let srv_handle = Arc::clone(&server);
        let runner = thread::spawn(move || {
            let reader = BufReader::new(PipeReader {
                rx: in_rx,
                buf: Vec::new(),
                pos: 0,
            });
            let writer = PipeWriter {
                tx: out_tx,
                partial: String::new(),
            };
            srv_handle.serve_stdio_rw(reader, writer).unwrap();
        });

        // 3. Saturate ALL `MAX_LONG_POLL_WAITER_THREADS` (8) OS waiter threads across `h1` & `h2`.
        for i in 0..MAX_CONCURRENT_WAITS {
            let id = 100 + i as u64;
            in_tx
                .send(format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"session_status","arguments":{{"state_handle":"{}","get_result":"901","wait_ms":5000}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#,
                    handles[0]
                ) + "\n")
                .unwrap();
        }
        for i in 0..MAX_CONCURRENT_WAITS {
            let id = 200 + i as u64;
            in_tx
                .send(format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"session_status","arguments":{{"state_handle":"{}","get_result":"902","wait_ms":5000}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#,
                    handles[1]
                ) + "\n")
                .unwrap();
        }

        // Wait until all 8 waiter threads are actively sleeping in InFlightRegistry.
        let wait_deadline = std::time::Instant::now() + Duration::from_secs(2);
        while server.in_flight.active_count() < MAX_LONG_POLL_WAITER_THREADS {
            assert!(
                std::time::Instant::now() < wait_deadline,
                "timed out waiting for {MAX_LONG_POLL_WAITER_THREADS} active long-poll waiters (got {})",
                server.in_flight.active_count()
            );
            thread::sleep(Duration::from_millis(5));
        }

        // 4. Send 2 excess long-poll requests on fresh scope `h3` (which has 0 scope waits!).
        // Global `control_worker` cap MUST immediately reject BOTH with -32002 (rpc_busy)
        // WITHOUT spawning a 9th waiter thread!
        for id in [300u64, 301u64] {
            in_tx
                .send(format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"session_status","arguments":{{"state_handle":"{}","get_result":"903","wait_ms":5000}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#,
                    handles[2]
                ) + "\n")
                .unwrap();
        }
        for expected_id in [300u64, 301u64] {
            let line = out_rx
                .recv_timeout(Duration::from_millis(500))
                .expect("excess long-poll must return rpc_busy immediately");
            let val = parse_json_str(&line).unwrap();
            assert_eq!(val.get("id"), Some(&ju64(expected_id)));
            assert_eq!(
                val.get("error").and_then(|e| e.get("code")),
                Some(&protocol::ji64(-32002)),
                "expected -32002 busy error, got {val:?}"
            );
        }

        // 5. While all 8 waiter threads are STILL sleeping, `session_stop` MUST still
        // execute immediately on `control_worker`!
        in_tx
            .send(format!(
                r#"{{"jsonrpc":"2.0","id":400,"method":"tools/call","params":{{"name":"session_stop","arguments":{{"state_handle":"{}"}},"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#,
                handles[2]
            ) + "\n")
            .unwrap();
        let stop_line = out_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("session_stop must preempt saturated long-poll waiters immediately");
        let stop_val = parse_json_str(&stop_line).unwrap();
        assert_eq!(stop_val.get("id"), Some(&ju64(400)));
        assert_eq!(
            stop_val
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .and_then(|s| s.get("state")),
            Some(&jstr("stopped"))
        );

        // 6. Complete `h1` and `h2` reservations -> wakes all 8 sleeping waiters promptly!
        let done_payload = text_tool_result(&jobj([("done", jbool(true))]), false).unwrap();
        server
            .idempotency()
            .complete(&res_ids[0], done_payload.clone())
            .unwrap();
        server
            .idempotency()
            .complete(&res_ids[1], done_payload)
            .unwrap();
        for _ in 0..MAX_LONG_POLL_WAITER_THREADS {
            let line = out_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("woken long-poll waiter must deliver result promptly");
            let val = parse_json_str(&line).unwrap();
            assert!(
                val.get("result").is_some(),
                "expected ok receipt, got {val:?}"
            );
        }

        drop(in_tx);
        runner.join().unwrap();
    }
}
