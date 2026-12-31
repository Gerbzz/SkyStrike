//! Live production inbound MCP runtime (`skystrike-cli mcp`) wiring SkyStrike's
//! pure-Rust DXGI capture, SHM UIA prefetch, live `HookMonitor` + `SafetyHookState`/`InputLedger`,
//! `SafetyGate::evaluate_in_app` + `WinInputInjector`, Win32 ConPTY `TerminalOpRegistry` +
//! root-jailed `FileOps`, multi-tab `BrowserSessionPool` + live async RFC 6455 WebSocket CDP,
//! and verified SDDL named-pipe `--attach-only` host binding.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(any(not(windows), feature = "portable-backend"))]
use crate::portable_backend as skystrike_win;
use serde_json::{Value, json};
use skyproto::pipe::{ControlRequest, ControlResponse};
use skyproto::security::validate_pipe_endpoint;
use skystrike_core::authority::{ExecutionEpoch, StrikeError, SurfaceBindingRef};
use skystrike_core::connect::{HostClient, print_config_snippet};
use skystrike_core::file_ops::FileOps;
use skystrike_core::hold::{HeldGroup, MAX_RENEWABLE_HOLD_MS};
use skystrike_core::instant::{parse_ui_target_query, resolve_ui_target_from_elements};
use skystrike_core::mcp_server::{
    ActBackendReply, ActionBlock, ActionTarget, BatchOutcome, BrowserActParams, BrowserOpKind,
    BrowserOpResult, CheckpointFrame, DesktopActBody, DesktopActParams, DesktopObserveParams,
    ElementaryStep, HostCapabilitiesSnapshot, McpBackend, McpServer, ObserveBackendReply,
    OverlayAnnotateParams, OverlayAnnotateResult, OverlayAnnotationShape, PostObservationFrame,
    SemanticAction, SemanticIntent, SessionLifecycleState, SessionSnapshot, SingleAction,
    TerminalOpKind, TerminalOpParams, TerminalOpResult, WorkflowScope, WorkflowV1,
    execute_workflow, filter_uia_candidates,
};
use skystrike_core::region_guard::{BoundariesConfig, PolicyWindow, ScreenRect};
use skystrike_core::safety::{PermissionMode, SafetyDecision, SafetyGate};
use skystrike_core::types::{ActionCommand, AgentMode, UiElement};
use skystrike_providers::shell_driver::MCP_BINDING_ENV_KEYS;
use skystrike_win::browser_pool::{
    BrowserLaunchConfig, BrowserProcessLauncher, BrowserSessionPool, DEFAULT_MAX_SESSIONS,
    PoolBrowserAction, SessionId, TabCdpFactory, TabId, WsCdpClient, WsTabCdpFactory,
};
use skystrike_win::capture::{
    CaptureRect, DEFAULT_VISION_JPEG_QUALITY, DEFAULT_VISION_MAX_WIDTH, VisionFingerprint,
    capture_desktop_vision_for_rect, capture_desktop_vision_with_fingerprint, capture_target_patch,
    capture_zoom_crop,
};
use skystrike_win::conpty_terminal::{ConPtyConfig, TerminalOpRegistry, TerminalOpStatus};
use skystrike_win::ff_win_displays::list_displays;
use skystrike_win::hooks::{AbortReason, HookMonitor, SafetyHookState};
use skystrike_win::input::{WinInputInjector, parse_key_combo, primary_or_cursor_monitor_rect};
use skystrike_win::ocr::{OcrConfig, PixelFormat, WinRtOcrEngine};
use skystrike_win::uia_worker::{
    UiaPrefetchSupervisor, capture_foreground_window, capture_uia_elements_for_hwnd,
};

use crate::exit_code::{CliOutputSink, ExitStatusCode};

/// Maps validated MCP [`BrowserActParams`] to [`PoolBrowserAction`], routing human labels
/// (e.g. `"Sign In"`, `"United States"`) to semantic `LOCATE_CONTROL_SCRIPT` actions and
/// pure ASCII-decimal indices (without scope) to indexed DOM actions.
pub fn map_browser_op_to_pool_action(
    params: &BrowserActParams,
    allowed_origin: &str,
) -> Option<PoolBrowserAction> {
    let is_ascii_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match params.op {
        BrowserOpKind::CreateTab => Some(PoolBrowserAction::CreateTab {
            url: params
                .url
                .clone()
                .unwrap_or_else(|| allowed_origin.to_owned()),
        }),
        BrowserOpKind::SwitchTab => Some(PoolBrowserAction::SwitchTab {
            tab_id: TabId(params.tab_id.clone().unwrap_or_default()),
        }),
        BrowserOpKind::CloseTab => Some(PoolBrowserAction::CloseTab {
            tab_id: TabId(params.tab_id.clone().unwrap_or_default()),
        }),
        BrowserOpKind::Scroll => Some(PoolBrowserAction::Scroll {
            dx: params.dx.unwrap_or(0),
            dy: params.dy.unwrap_or(0),
        }),
        BrowserOpKind::ScrollToText => Some(PoolBrowserAction::ScrollToText {
            text: params.text.clone().unwrap_or_default(),
        }),
        BrowserOpKind::GoBack => Some(PoolBrowserAction::GoBack),
        BrowserOpKind::Refresh => Some(PoolBrowserAction::Refresh {
            ignore_cache: false,
        }),
        BrowserOpKind::ListSelectOptions => Some(PoolBrowserAction::ListSelectOptions {
            name: params.name.clone().unwrap_or_default(),
            scope: params.scope.clone(),
        }),
        BrowserOpKind::Click => {
            let name = params.name.clone().unwrap_or_default();
            if params.scope.is_none()
                && is_ascii_digits(&name)
                && let Ok(index) = name.parse::<u32>()
            {
                Some(PoolBrowserAction::ClickIndex { index })
            } else {
                Some(PoolBrowserAction::ClickNamed {
                    name,
                    scope: params.scope.clone(),
                })
            }
        }
        BrowserOpKind::Type => {
            let name = params.name.clone().unwrap_or_default();
            let text = params.text.clone().unwrap_or_default();
            if params.scope.is_none()
                && is_ascii_digits(&name)
                && let Ok(index) = name.parse::<u32>()
            {
                Some(PoolBrowserAction::InputIndex { index, text })
            } else {
                Some(PoolBrowserAction::TypeNamed {
                    name,
                    text,
                    scope: params.scope.clone(),
                })
            }
        }
        BrowserOpKind::Select => {
            let name = params.name.clone().unwrap_or_default();
            let option = params.text.clone().unwrap_or_default();
            if params.scope.is_none()
                && is_ascii_digits(&name)
                && is_ascii_digits(&option)
                && let Ok(index) = name.parse::<u32>()
            {
                Some(PoolBrowserAction::SelectOptionIndex {
                    index,
                    option_index: option,
                })
            } else {
                Some(PoolBrowserAction::SelectNamed {
                    name,
                    option,
                    scope: params.scope.clone(),
                })
            }
        }
        BrowserOpKind::Open | BrowserOpKind::Observe | BrowserOpKind::Close => None,
    }
}

// ============================================================================
// Live Inbound MCP Backend (`LiveMcpBackend`)
// ============================================================================

#[derive(Debug, Clone)]
struct LastObservationState {
    observation_id: u64,
    surface_id: u64,
    bounds: ScreenRect,
    fingerprint: Option<VisionFingerprint>,
    elements: Vec<UiElement>,
}

struct MutableSessionState {
    lifecycle: SessionLifecycleState,
    execution_epoch: ExecutionEpoch,
    generation_id: u64,
    scene_revision: u64,
    last_observation: Option<LastObservationState>,
    overlay_shapes: Vec<OverlayAnnotationShape>,
    active_browser_session: Option<SessionId>,
    last_browser_tab: Option<TabId>,
}

/// Live SkyStrike desktop + ConPTY terminal + multi-tab CDP browser MCP backend.
pub struct LiveMcpBackend {
    attachment: Option<(String, u32)>,
    attached_seq: std::sync::atomic::AtomicU64,
    registered: bool,
    session_id: String,
    mode: AgentMode,
    workspace_root: PathBuf,
    runtime: tokio::runtime::Runtime,
    safety: Arc<SafetyHookState>,
    hook_monitor: Mutex<Option<HookMonitor>>,
    uia_supervisor: Mutex<Option<UiaPrefetchSupervisor>>,
    terminal: Arc<TerminalOpRegistry>,
    browser_pool: Arc<BrowserSessionPool>,
    boundaries: BoundariesConfig,
    state: Mutex<MutableSessionState>,
    obs_seq: AtomicU64,
    hold_gen: Arc<AtomicU64>,
    mono_origin: Instant,
}

impl LiveMcpBackend {
    /// Creates a new live backend jailed to `working_directory` in `mode`.
    ///
    /// When `mode == AgentMode::Drive`, starts the native `THREAD_PRIORITY_HIGHEST`
    /// low-level `HookMonitor` so physical takeover and `Esc×2` immediately preempt automation.
    pub fn new(mode: AgentMode, working_directory: PathBuf) -> Result<Self, String> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| format!("failed to create MCP Tokio runtime: {e}"))?;

        let workspace_root = skystrike_core::file_ops::strip_windows_verbatim_prefix(
            &std::fs::canonicalize(&working_directory)
                .unwrap_or_else(|_| working_directory.clone()),
        );

        let pid = std::process::id();
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let session_id = format!("skystrike-mcp-{pid}-{now_ms}");

        let safety = SafetyHookState::new();
        let hook_monitor = if mode == AgentMode::Drive {
            HookMonitor::start(Arc::clone(&safety)).ok()
        } else {
            None
        };

        // Best-effort SHM UIA supervisor (live foreground UIA fallback always available).
        let uia_sup = UiaPrefetchSupervisor::new(format!("Local\\SkyStrikeMcpUia-{pid}")).ok();

        let conpty_cfg = ConPtyConfig {
            working_directory: workspace_root.clone(),
            ..ConPtyConfig::default()
        };
        let terminal = Arc::new(TerminalOpRegistry::new(conpty_cfg));
        let browser_pool = Arc::new(BrowserSessionPool::new(DEFAULT_MAX_SESSIONS));

        Ok(Self {
            attachment: None,
            attached_seq: Default::default(),
            registered: false,
            session_id,
            mode,
            workspace_root,
            runtime,
            safety,
            hook_monitor: Mutex::new(hook_monitor),
            uia_supervisor: Mutex::new(uia_sup),
            terminal,
            browser_pool,
            boundaries: BoundariesConfig::default(),
            state: Mutex::new(MutableSessionState {
                lifecycle: SessionLifecycleState::Active,
                execution_epoch: ExecutionEpoch::INITIAL,
                generation_id: 1,
                scene_revision: 1,
                last_observation: None,
                overlay_shapes: Vec::new(),
                active_browser_session: None,
                last_browser_tab: None,
            }),
            obs_seq: AtomicU64::new(1),
            hold_gen: Arc::new(AtomicU64::new(0)),
            mono_origin: Instant::now(),
        })
    }

    /// Returns the workspace root directory enforced as the FileOps & ConPTY cwd jail.
    #[cfg(test)]
    pub(crate) fn workspace_root(&self) -> &std::path::Path {
        &self.workspace_root
    }

    /// Exposes the live [`SafetyHookState`] for deterministic takeover/abort tests.
    #[cfg(test)]
    pub(crate) fn safety_state(&self) -> &Arc<SafetyHookState> {
        &self.safety
    }

    // Re-check the same, owner-only host before each operation. A dead host, changed
    // process, private target, pause, or mode downgrade must stop the detached worker.
    fn host_request(&self, q: ControlRequest) -> Result<String, StrikeError> {
        let deny = || {
            StrikeError::PolicyRefused{category:"host".into(),reason:"Attached host unavailable, expired or refused action. Check the outcome before retrying.".into()}
        };
        let (pipe, pid) = self.attachment.as_ref().ok_or_else(deny)?;
        let mut client = crate::operators::connect_host(pipe).map_err(|_| deny())?;
        if client.server_pid() != Some(*pid) {
            return Err(deny());
        }
        match client.exchange(&q, 800) {
            Ok(ControlResponse::StatusReport {
                state,
                paused: false,
            }) => Ok(state),
            _ => Err(deny()),
        }
    }
    fn register(&mut self) -> Result<(), StrikeError> {
        if let Some((_, host_pid)) = &self.attachment {
            let state = self.host_request(ControlRequest::RegisterMcp {
                host_pid: *host_pid,
                drive: self.mode == AgentMode::Drive,
            })?;
            if state != "registered" {
                return Err(StrikeError::PolicyRefused {
                    category: "host".into(),
                    reason: "Host registration failed".into(),
                });
            }
            self.registered = true;
        }
        Ok(())
    }
    fn check_host(&self) -> Result<(), StrikeError> {
        if let Some((pipe, host_pid)) = &self.attachment {
            let allowed = crate::operators::connect_host(pipe).and_then(|mut client| {
                client.exchange(
                    &ControlRequest::CheckAccess {
                        host_pid: *host_pid,
                        drive: self.mode == AgentMode::Drive,
                    },
                    500,
                )
            });
            if !matches!(allowed,Ok(ControlResponse::Pong{pid}) if pid==*host_pid) {
                self.safety.abort_with(AbortReason::StopRequested);
                self.hold_gen.fetch_add(1, Ordering::AcqRel);
                let _ = self.safety.let_go_records();
                return Err(StrikeError::PolicyRefused {
                    category: "host".into(),
                    reason:
                        "Host unavailable or policy changed. Reattach after checking SkyStrike."
                            .into(),
                });
            }
        }
        Ok(())
    }

    fn next_observation_id(&self) -> u64 {
        self.obs_seq.fetch_add(1, Ordering::Relaxed)
    }

    fn sampled_mono_us(&self) -> u64 {
        self.mono_origin.elapsed().as_micros().min(u64::MAX as u128) as u64
    }

    /// Synchronizes hardware hook abort / physical-takeover state into session lifecycle.
    fn sync_safety_lifecycle(&self, g: &mut MutableSessionState) {
        if self.safety.is_aborted() && g.lifecycle != SessionLifecycleState::Stopped {
            let _ = self.safety.let_go_records();
            g.lifecycle = SessionLifecycleState::Stopped;
            g.execution_epoch = g.execution_epoch.next();
            g.generation_id = g.generation_id.saturating_add(1);
        } else if self.safety.physical_takeover_detected()
            && g.lifecycle == SessionLifecycleState::Active
        {
            let _ = self.safety.let_go_records();
            g.lifecycle = SessionLifecycleState::Paused;
            g.execution_epoch = g.execution_epoch.next();
            g.generation_id = g.generation_id.saturating_add(1);
        }
    }

    fn snapshot_locked(&self, g: &MutableSessionState) -> SessionSnapshot {
        SessionSnapshot {
            session_id: self.session_id.clone(),
            mode: self.mode,
            state: g.lifecycle,
            execution_epoch: g.execution_epoch,
            generation_id: g.generation_id,
            scene_revision: g.scene_revision,
            observation_id: g.last_observation.as_ref().map(|o| o.observation_id),
            held_inputs_count: self.safety.held_input_count(),
            capabilities: HostCapabilitiesSnapshot::default(),
        }
    }

    fn resolve_monitor_rect(&self, monitor_id: Option<&str>) -> ([i32; 4], String) {
        if let Ok(displays) = list_displays()
            && !displays.is_empty()
        {
            if let Some(wanted) = monitor_id {
                let needle = wanted.trim();
                if let Some(found) = displays.iter().find(|d| {
                    d.device_name.eq_ignore_ascii_case(needle)
                        || d.display_id.to_string() == needle
                        || (needle.eq_ignore_ascii_case("primary") && d.is_main)
                }) {
                    return (found.bounds_px, found.device_name.clone());
                }
            }
            if let Some(main) = displays.iter().find(|d| d.is_main).or(displays.first()) {
                return (main.bounds_px, main.device_name.clone());
            }
        }
        (primary_or_cursor_monitor_rect(), "primary".to_owned())
    }

    /// Collects live UIA elements, verified focused control (if present), and foreground process name.
    fn collect_live_uia_context(&self) -> (Vec<UiElement>, Option<UiElement>, Option<String>) {
        let fg = capture_foreground_window(std::process::id());
        let process_name = fg.as_ref().map(|f| f.process_name.clone());

        if let Ok(guard) = self.uia_supervisor.lock()
            && let Some(sup) = guard.as_ref()
        {
            let snap = sup.latest_live_snapshot();
            let (_, _, elements) = sup.latest_live_elements();
            if !elements.is_empty() {
                let focused = UiaPrefetchSupervisor::focused_element(&snap);
                return (elements, focused, process_name);
            }
        }

        if let Some(fg_win) = fg
            && let Ok(elements) = capture_uia_elements_for_hwnd(fg_win.hwnd)
        {
            let focused = elements
                .iter()
                .find(|el| {
                    el.is_enabled
                        && !el.is_password
                        && !el.runtime_id.is_empty()
                        && el.is_selected == Some(true)
                })
                .or_else(|| {
                    elements.iter().find(|el| {
                        el.is_enabled
                            && !el.is_password
                            && !el.runtime_id.is_empty()
                            && matches!(el.control_type.as_str(), "Edit" | "Document")
                    })
                })
                .cloned();
            return (elements, focused, process_name);
        }

        (Vec::new(), None, process_name)
    }

    fn collect_live_uia_elements(&self) -> Vec<UiElement> {
        self.collect_live_uia_context().0
    }

    fn current_bounds(&self) -> ScreenRect {
        if let Some(obs) = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_observation
            .as_ref()
        {
            return obs.bounds;
        }
        let (rect, _) = self.resolve_monitor_rect(None);
        rect_to_screen_rect(rect)
    }

    fn resolve_target_px(&self, target: &ActionTarget) -> Result<(i32, i32), StrikeError> {
        match target {
            ActionTarget::Point(pt) => pt.to_pixels(self.current_bounds()),
            ActionTarget::Node(node_id) => {
                let elements = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .last_observation
                    .as_ref()
                    .map(|o| o.elements.clone())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| self.collect_live_uia_elements());
                let idx = usize::try_from(node_id.saturating_sub(1)).unwrap_or(usize::MAX);
                let Some(el) = elements.get(idx) else {
                    return Err(StrikeError::InvalidTarget {
                        target_kind: "node".into(),
                        reason: format!("UIA node {node_id} not found in current snapshot"),
                    });
                };
                if el.is_password || !el.is_enabled {
                    return Err(StrikeError::PolicyRefused {
                        category: "password_or_disabled".into(),
                        reason: "target UIA control is disabled or protected".into(),
                    });
                }
                Ok(el.center())
            }
            ActionTarget::Query(query) => {
                let elements = self.collect_live_uia_elements();
                if let Some(parsed) = parse_ui_target_query(query)
                    && let Some(resolved) = resolve_ui_target_from_elements(&parsed, &elements)
                {
                    return Ok(resolved.element.center());
                }
                let matches = filter_uia_candidates(&elements, query);
                if let Some(first) = matches.candidates.first() {
                    let cx = (i64::from(first.bounds[0]) + i64::from(first.bounds[2])).div_euclid(2)
                        as i32;
                    let cy = (i64::from(first.bounds[1]) + i64::from(first.bounds[3])).div_euclid(2)
                        as i32;
                    return Ok((cx, cy));
                }
                // Stage-2 ROI-gated WinRT OCR fallback when UIA tree is sparse (< 4 named leaf nodes).
                let ocr = WinRtOcrEngine::new(OcrConfig::default());
                let (mon_rect, _) = self.resolve_monitor_rect(None);
                let mon_w = (mon_rect[2] - mon_rect[0]).max(1) as u32;
                let mon_h = (mon_rect[3] - mon_rect[1]).max(1) as u32;
                if ocr.gate(&elements, Some(mon_rect)).should_run
                    && mon_w <= 4096
                    && mon_h <= 4096
                    && let Ok(patch) = capture_target_patch(CaptureRect {
                        x: mon_rect[0],
                        y: mon_rect[1],
                        width: mon_w,
                        height: mon_h,
                    })
                    && !patch.redacted
                    && let Ok(ocr_res) = ocr.recognize(
                        &patch.bgra,
                        patch.width,
                        patch.height,
                        PixelFormat::Bgra8,
                        None,
                    )
                    && let Some(hit) = ocr_res.match_query(query).first()
                {
                    let (lx, ly) = hit.center();
                    return Ok((
                        mon_rect[0].saturating_add(lx),
                        mon_rect[1].saturating_add(ly),
                    ));
                }
                Err(StrikeError::InvalidTarget {
                    target_kind: "query".into(),
                    reason: format!("no UIA or WinRT OCR target matched '{query}'"),
                })
            }
        }
    }

    /// Evaluates `cmd` against live UIA context via `SafetyGate::evaluate_in_app`,
    /// checks hardware abort/takeover state, honors `DryRun` previews cleanly without
    /// injecting OS input, and injects via `WinInputInjector` with verified focus in `Drive`.
    fn dispatch_command(&self, cmd: &ActionCommand) -> Result<(), StrikeError> {
        self.check_host()?;
        {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.sync_safety_lifecycle(&mut g);
            if g.lifecycle.is_blocked() {
                return Err(StrikeError::AuthorityRevoked {
                    current_epoch: g.execution_epoch,
                });
            }
        }

        let target = if self.attachment.is_some() && !matches!(cmd, ActionCommand::Wait { .. }) {
            capture_foreground_window(std::process::id()).map(|w| skystrike_core::WindowIdentity {
                hwnd: w.hwnd,
                pid: w.pid,
                creation_time_100ns: w.creation_time_100ns,
            })
        } else {
            None
        };
        let (elements, focused, process_name) = self.collect_live_uia_context();
        let decision = SafetyGate::default().evaluate_in_app(
            self.mode,
            PermissionMode::Auto,
            cmd,
            &elements,
            focused.as_ref(),
            process_name.as_deref(),
        );

        match decision {
            SafetyDecision::Allow => {}
            SafetyDecision::RequireConfirm { reason, .. } => {
                // In DryRun mode, `SafetyGate::evaluate_in_app` marks non-blocked previewable
                // actions with `"Dry-run preview: ..."`; irreversible/critical actions omit that
                // prefix and MUST remain refused fail-closed.
                if self.mode == AgentMode::DryRun && reason.starts_with("Dry-run preview:") {
                    return Ok(());
                }
                return Err(StrikeError::PolicyRefused {
                    category: "approval_required".into(),
                    reason,
                });
            }
            SafetyDecision::Block { reason } => {
                return Err(StrikeError::PolicyRefused {
                    category: "safety_gate".into(),
                    reason,
                });
            }
        }

        if matches!(self.mode, AgentMode::DryRun | AgentMode::Guide) {
            if let ActionCommand::Wait { ms } = cmd {
                std::thread::sleep(Duration::from_millis((*ms).min(1000)));
            }
            return Ok(());
        }

        if self.attachment.is_some() {
            let seq = self.attached_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let payload =
                serde_json::to_vec(&(cmd, target)).map_err(|_| StrikeError::ValidationFailed {
                    field: "action".into(),
                    reason: "Could not encode action".into(),
                })?;
            let mut state = self.host_request(ControlRequest::McpStep { seq, payload })?;
            let until = Instant::now() + Duration::from_secs(8);
            while state == "pending" && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(30));
                state = self.host_request(ControlRequest::McpReceipt { seq })?;
            }
            if state == "dispatched_unverified" {
                return Ok(());
            }
            return Err(StrikeError::ServiceUnavailable {
                service: "host".into(),
                reason: "No dispatch receipt. Do not retry blindly.".into(),
            });
        }
        let turn_gen = self.safety.begin_input_turn(matches!(
            cmd,
            ActionCommand::Type { .. } | ActionCommand::Press { .. }
        ));
        let mut injector = WinInputInjector::for_turn(Arc::clone(&self.safety), turn_gen);
        if let Some(ref f) = focused {
            injector = injector.with_focused_element(f);
        }
        self.runtime.block_on(injector.execute(cmd)).map_err(|msg| {
            StrikeError::ServiceUnavailable {
                service: "input_dispatch".into(),
                reason: msg,
            }
        })
    }

    fn execute_elementary_step(&self, step: &ElementaryStep) -> Result<(), StrikeError> {
        match step {
            ElementaryStep::Move { target } => {
                let (x, y) = self.resolve_target_px(target)?;
                self.dispatch_command(&ActionCommand::Move { x, y })
            }
            ElementaryStep::Click {
                target,
                button,
                count,
            } => {
                let (x, y) = self.resolve_target_px(target)?;
                self.dispatch_command(&ActionCommand::Click {
                    x,
                    y,
                    button: *button,
                    count: *count,
                })
            }
            ElementaryStep::Scroll { target, delta } => {
                let (x, y) = self.resolve_target_px(target)?;
                self.dispatch_command(&ActionCommand::Scroll {
                    x: Some(x),
                    y: Some(y),
                    dx: 0,
                    dy: delta.saturating_mul(120),
                })
            }
            ElementaryStep::TypeText { text } => {
                self.dispatch_command(&ActionCommand::Type { text: text.clone() })
            }
            ElementaryStep::PressKey { chord } => {
                let combo = chord.join("+");
                self.dispatch_command(&ActionCommand::Press { combo })
            }
            ElementaryStep::Wait { ms } => self.dispatch_command(&ActionCommand::Wait { ms: *ms }),
        }
    }

    fn capture_post_observation(&self) -> Option<PostObservationFrame> {
        let (rect, _) = self.resolve_monitor_rect(None);
        let cap = capture_desktop_vision_for_rect(
            rect,
            DEFAULT_VISION_MAX_WIDTH,
            DEFAULT_VISION_JPEG_QUALITY,
        )
        .ok()?;
        let obs_id = self.next_observation_id();
        Some(PostObservationFrame {
            observation_id: obs_id,
            surface_id: 1,
            bounds: rect_to_screen_rect(cap.monitor_rect),
            width: cap.frame.width,
            height: cap.frame.height,
            jpeg_bytes: cap.frame.jpeg_bytes,
        })
    }

    /// Resolves and jails `requested_cwd` strictly inside `self.workspace_root`,
    /// rejecting intermediate/leaf symlinks and Windows NTFS directory junctions.
    fn resolve_jailed_cwd(&self, requested_cwd: Option<&str>) -> Result<PathBuf, StrikeError> {
        let base = self.terminal.working_directory();
        let jail = FileOps::new(&base).with_root_jail(&self.workspace_root);
        match requested_cwd {
            Some(dir) => jail
                .resolve_path(dir)
                .map_err(|e| StrikeError::PolicyRefused {
                    category: "workspace_jail".into(),
                    reason: e.to_string(),
                }),
            None => jail
                .resolve_path(&base)
                .or_else(|_| jail.resolve_path(&self.workspace_root))
                .map_err(|e| StrikeError::PolicyRefused {
                    category: "workspace_jail".into(),
                    reason: e.to_string(),
                }),
        }
    }

    /// Validates, SafetyGate-checks, injects OS down edges, records in `InputLedger`,
    /// and arms an automatic hard-deadline release timer for `spec.duration_ms`.
    fn apply_hold_spec(
        &self,
        spec: &skystrike_core::hold::HoldSpec,
    ) -> Result<&'static str, StrikeError> {
        if self.attachment.is_some() {
            return Err(StrikeError::PolicyRefused {
                category: "hold".into(),
                reason: "Persistent holds require direct control of the input lease.".into(),
            });
        }
        if !spec.is_authorized(MAX_RENEWABLE_HOLD_MS) {
            return Err(StrikeError::ValidationFailed {
                field: "hold".into(),
                reason: format!("hold duration exceeds {MAX_RENEWABLE_HOLD_MS} ms or is empty"),
            });
        }
        if self.mode == AgentMode::Guide {
            return Err(StrikeError::PolicyRefused {
                category: "guide_mode".into(),
                reason: "Hold actions are blocked in Guide mode".into(),
            });
        }

        // Validate against SafetyGate with live UIA context before touching any OS input.
        let (elements, focused, process_name) = self.collect_live_uia_context();
        let representative_cmd = match &spec.inputs {
            HeldGroup::Keys { keys, modifier } => {
                let mut parts: Vec<String> = Vec::new();
                if let Some(m) = modifier {
                    parts.push(format!("{m:?}"));
                }
                parts.extend(keys.iter().cloned());
                ActionCommand::Press {
                    combo: parts.join("+"),
                }
            }
            HeldGroup::Button { button, anchor } => ActionCommand::Click {
                x: anchor.0,
                y: anchor.1,
                button: *button,
                count: 1,
            },
        };
        let decision = SafetyGate::default().evaluate_in_app(
            self.mode,
            PermissionMode::Auto,
            &representative_cmd,
            &elements,
            focused.as_ref(),
            process_name.as_deref(),
        );
        match decision {
            SafetyDecision::Allow => {}
            SafetyDecision::RequireConfirm { reason, .. } => {
                if self.mode == AgentMode::DryRun && reason.starts_with("Dry-run preview:") {
                    return Ok("planned");
                }
                return Err(StrikeError::PolicyRefused {
                    category: "approval_required".into(),
                    reason,
                });
            }
            SafetyDecision::Block { reason } => {
                return Err(StrikeError::PolicyRefused {
                    category: "safety_gate".into(),
                    reason,
                });
            }
        }
        if self.mode == AgentMode::DryRun {
            return Ok("planned");
        }

        let hold_token = self.hold_gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        let duration = Duration::from_millis(u64::from(spec.duration_ms.get()));

        match &spec.inputs {
            HeldGroup::Keys { keys, modifier } => {
                let mut vks = Vec::new();
                if let Some(m) = modifier {
                    vks.push(modifier_to_vk(*m));
                }
                for key in keys {
                    let parsed =
                        parse_key_combo(key).map_err(|reason| StrikeError::ValidationFailed {
                            field: "hold.keys".into(),
                            reason,
                        })?;
                    vks.extend(parsed);
                }
                for &vk in &vks {
                    self.safety.record_modifier_down(vk);
                    if let Err(err) = SafetyHookState::send_hold_vk_edge(vk, true) {
                        let _ = self.safety.let_go_records();
                        return Err(StrikeError::ServiceUnavailable {
                            service: "hold_key".into(),
                            reason: err,
                        });
                    }
                }
            }
            HeldGroup::Button { button, anchor } => {
                self.dispatch_command(&ActionCommand::Move {
                    x: anchor.0,
                    y: anchor.1,
                })?;
                self.safety
                    .record_held_button_down(*button, anchor.0, anchor.1);
                if let Err(err) = SafetyHookState::send_hold_mouse_edge(*button, true) {
                    let _ = self.safety.let_go_records();
                    return Err(StrikeError::ServiceUnavailable {
                        service: "hold_button".into(),
                        reason: err,
                    });
                }
            }
        }

        // Arm automatic hard-deadline auto-release timer so held keys/buttons NEVER stick.
        let safety_timer = Arc::clone(&self.safety);
        let hold_gen_timer = Arc::clone(&self.hold_gen);
        self.runtime.spawn(async move {
            tokio::time::sleep(duration).await;
            if hold_gen_timer.load(Ordering::Acquire) == hold_token {
                let _ = safety_timer.let_go_records();
            }
        });

        Ok("held")
    }
}

impl Drop for LiveMcpBackend {
    fn drop(&mut self) {
        if self.registered {
            let _ = self.host_request(ControlRequest::UnregisterMcp);
        }
        self.hold_gen.fetch_add(1, Ordering::AcqRel);
        let _ = self.safety.let_go_records();
        if let Some(mut mon) = self
            .hook_monitor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            mon.signal_shutdown();
            mon.wait_until(Instant::now() + Duration::from_millis(250));
        }
        self.runtime.block_on(async {
            self.terminal.shutdown().await;
            self.browser_pool.shutdown_all().await;
        });
    }
}

impl McpBackend for LiveMcpBackend {
    fn session_status(&self) -> Result<SessionSnapshot, StrikeError> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_safety_lifecycle(&mut g);
        Ok(self.snapshot_locked(&g))
    }

    fn session_stop(&self) -> Result<SessionSnapshot, StrikeError> {
        // 1. Immediately abort safety hooks, cancel auto-release timers, & release all held inputs.
        self.hold_gen.fetch_add(1, Ordering::AcqRel);
        self.safety.abort_with(AbortReason::StopRequested);
        let _ = self.safety.let_go_records();

        // 2. Shut down active ConPTY terminal + isolated CDP browser sessions.
        self.runtime.block_on(async {
            self.terminal.shutdown().await;
            self.browser_pool.shutdown_all().await;
        });

        // 3. Bump execution epoch and transition to Stopped.
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.lifecycle = SessionLifecycleState::Stopped;
        g.execution_epoch = g.execution_epoch.next();
        g.generation_id = g.generation_id.saturating_add(1);
        g.overlay_shapes.clear();
        g.active_browser_session = None;
        g.last_browser_tab = None;
        Ok(self.snapshot_locked(&g))
    }

    fn observe(&self, params: &DesktopObserveParams) -> Result<ObserveBackendReply, StrikeError> {
        self.check_host()?;
        if !params.include_image {
            let elements = self.collect_live_uia_elements();
            let obs_id = self.next_observation_id();
            let mono_us = self.sampled_mono_us();
            let bounds = self.current_bounds();
            {
                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                g.last_observation = Some(LastObservationState {
                    observation_id: obs_id,
                    surface_id: 1,
                    bounds,
                    fingerprint: None,
                    elements: elements.clone(),
                });
            }
            return Ok(ObserveBackendReply::SemanticOnly {
                observation_id: obs_id,
                sampled_mono_us: mono_us,
                elements,
            });
        }

        let (monitor_rect, monitor_name) = self.resolve_monitor_rect(params.monitor_id.as_deref());
        let max_w = params
            .max_size
            .map(|[w, _]| w)
            .unwrap_or(DEFAULT_VISION_MAX_WIDTH);

        if let Some(roi) = params.roi {
            let frame = capture_zoom_crop(
                monitor_rect,
                roi.x,
                roi.y,
                roi.width,
                roi.height,
                DEFAULT_VISION_JPEG_QUALITY,
            )
            .map_err(|e| StrikeError::ServiceUnavailable {
                service: "capture_zoom_crop".into(),
                reason: e.to_string(),
            })?;
            let obs_id = self.next_observation_id();
            let title = capture_foreground_window(std::process::id()).map(|fg| fg.title);
            {
                let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                g.last_observation = Some(LastObservationState {
                    observation_id: obs_id,
                    surface_id: 1,
                    bounds: roi,
                    fingerprint: None,
                    elements: Vec::new(),
                });
            }
            return Ok(ObserveBackendReply::Full {
                observation_id: obs_id,
                surface_id: 1,
                monitor_id: monitor_name,
                bounds: roi,
                width: frame.width,
                height: frame.height,
                cropped: true,
                active_window_title: title,
                jpeg_bytes: frame.jpeg_bytes,
            });
        }

        let (cap, fp) = capture_desktop_vision_with_fingerprint(
            monitor_rect,
            max_w,
            DEFAULT_VISION_JPEG_QUALITY,
        )
        .map_err(|e| StrikeError::ServiceUnavailable {
            service: "capture_desktop_vision".into(),
            reason: e.to_string(),
        })?;

        if let Some(since_id) = params.since_observation_id {
            let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = g.last_observation.as_ref()
                && prev.observation_id == since_id
                && let (Some(prev_fp), Some(cur_fp)) = (&prev.fingerprint, &fp)
                && prev_fp.diff(cur_fp).changed_bbox_norm.is_none()
            {
                return Ok(ObserveBackendReply::Unchanged {
                    observation_id: prev.observation_id,
                    surface_id: prev.surface_id,
                });
            }
        }

        let obs_id = self.next_observation_id();
        let bounds = rect_to_screen_rect(cap.monitor_rect);
        let title = capture_foreground_window(std::process::id()).map(|fg| fg.title);
        {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.last_observation = Some(LastObservationState {
                observation_id: obs_id,
                surface_id: 1,
                bounds,
                fingerprint: fp,
                elements: Vec::new(),
            });
        }

        Ok(ObserveBackendReply::Full {
            observation_id: obs_id,
            surface_id: 1,
            monitor_id: monitor_name,
            bounds,
            width: cap.frame.width,
            height: cap.frame.height,
            cropped: false,
            active_window_title: title,
            jpeg_bytes: cap.frame.jpeg_bytes,
        })
    }

    fn act(&self, params: &DesktopActParams) -> Result<ActBackendReply, StrikeError> {
        let is_priority_release = matches!(
            params.body,
            DesktopActBody::Single(SingleAction::Release { .. } | SingleAction::ReleaseAll { .. })
        );

        // Enforce live hardware abort / takeover latch on all non-release actions.
        if !is_priority_release {
            self.check_host()?;
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.sync_safety_lifecycle(&mut g);
            if g.lifecycle.is_blocked() {
                return Err(StrikeError::AuthorityRevoked {
                    current_epoch: g.execution_epoch,
                });
            }
        }

        // Check password-manager protection boundary before mutating desktop state.
        if self.boundaries.protect_password_managers
            && !is_priority_release
            && let Some(fg) = capture_foreground_window(std::process::id())
            && skystrike_win::capture::is_password_manager_window(&fg.process_name, &fg.title)
        {
            return Err(StrikeError::PolicyRefused {
                category: "private_app".into(),
                reason: "desktop actuation refused while a protected password manager is focused"
                    .into(),
            });
        }

        let mut checkpoints = Vec::new();
        let mut batch = None;
        let mut detail = None;
        let status = match &params.body {
            DesktopActBody::Single(action) => match action {
                SingleAction::Click {
                    target,
                    button,
                    count,
                } => {
                    let (x, y) = self.resolve_target_px(target)?;
                    self.dispatch_command(&ActionCommand::Click {
                        x,
                        y,
                        button: *button,
                        count: *count,
                    })?;
                    "ok".to_owned()
                }
                SingleAction::Move { target } => {
                    let (x, y) = self.resolve_target_px(target)?;
                    self.dispatch_command(&ActionCommand::Move { x, y })?;
                    "ok".to_owned()
                }
                SingleAction::Drag { from, to } => {
                    let (x1, y1) = self.resolve_target_px(from)?;
                    let (x2, y2) = self.resolve_target_px(to)?;
                    self.dispatch_command(&ActionCommand::Drag { x1, y1, x2, y2 })?;
                    "ok".to_owned()
                }
                SingleAction::Stroke { points } => {
                    let bounds = self.current_bounds();
                    let mut px_pts = Vec::with_capacity(points.len());
                    for pt in points {
                        px_pts.push(pt.to_pixels(bounds)?);
                    }
                    self.dispatch_command(&ActionCommand::Stroke { points: px_pts })?;
                    "ok".to_owned()
                }
                SingleAction::Scroll { target, delta } => {
                    let (x, y) = self.resolve_target_px(target)?;
                    self.dispatch_command(&ActionCommand::Scroll {
                        x: Some(x),
                        y: Some(y),
                        dx: 0,
                        dy: delta.saturating_mul(120),
                    })?;
                    "ok".to_owned()
                }
                SingleAction::Text(text) => {
                    self.dispatch_command(&ActionCommand::Type { text: text.clone() })?;
                    "ok".to_owned()
                }
                SingleAction::Key { chord } => {
                    self.dispatch_command(&ActionCommand::Press {
                        combo: chord.join("+"),
                    })?;
                    "ok".to_owned()
                }
                SingleAction::Hold(spec) => self.apply_hold_spec(spec)?.to_owned(),
                SingleAction::Release { .. } | SingleAction::ReleaseAll { .. } => {
                    self.hold_gen.fetch_add(1, Ordering::AcqRel);
                    let (released_mods, released_drag) = self.safety.let_go_records();
                    detail = Some(format!(
                        "released {} modifier(s), drag_cleared={}",
                        released_mods.len(),
                        released_drag.is_some()
                    ));
                    "released".to_owned()
                }
                SingleAction::BeginTurn {} => {
                    let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    g.generation_id = g.generation_id.saturating_add(1);
                    "turn_started".to_owned()
                }
                SingleAction::Finish { turn_id } => {
                    detail = Some(format!("turn {turn_id} finished"));
                    "finished".to_owned()
                }
                SingleAction::Inspect { .. } => {
                    let fg = capture_foreground_window(std::process::id());
                    detail = fg.map(|f| format!("{} ({})", f.title, f.process_name));
                    "inspected".to_owned()
                }
                SingleAction::Wait { ms } => {
                    self.dispatch_command(&ActionCommand::Wait { ms: *ms })?;
                    "ok".to_owned()
                }
            },
            DesktopActBody::Block(block) => {
                let outcome = self.run_action_block(block)?;
                let st = match &outcome {
                    BatchOutcome::Completed { .. } => "completed",
                    BatchOutcome::Planned { .. } => "planned",
                    BatchOutcome::Aborted { .. } => "aborted",
                }
                .to_owned();
                batch = Some(outcome);
                st
            }
            DesktopActBody::Workflow(wf) => {
                let res = self.run_workflow_v1(wf)?;
                checkpoints = res.checkpoints;
                let st = match &res.outcome {
                    BatchOutcome::Completed { .. } => "completed",
                    BatchOutcome::Planned { .. } => "planned",
                    BatchOutcome::Aborted { .. } => "aborted",
                }
                .to_owned();
                batch = Some(res.outcome);
                st
            }
            DesktopActBody::Semantic(sem) => {
                self.run_semantic_action(sem)?;
                "ok".to_owned()
            }
        };

        let post_observation = if params.return_observation {
            self.capture_post_observation()
        } else {
            None
        };
        let obs_id = post_observation
            .as_ref()
            .map(|p| p.observation_id)
            .or_else(|| {
                self.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .last_observation
                    .as_ref()
                    .map(|o| o.observation_id)
            });

        Ok(ActBackendReply {
            status,
            observation_id: obs_id,
            batch,
            checkpoints,
            post_observation,
            detail,
        })
    }

    fn overlay_annotate(
        &self,
        params: &OverlayAnnotateParams,
    ) -> Result<OverlayAnnotateResult, StrikeError> {
        let bounds = self.current_bounds();
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let cleared = params.shapes.is_empty();
        if params
            .base_revision
            .is_some_and(|revision| revision != g.scene_revision)
        {
            return Err(StrikeError::PolicyRefused {
                category: "overlay".into(),
                reason: "Scene changed. Observe again.".into(),
            });
        }
        if let Some((pipe, host_pid)) = &self.attachment {
            self.check_host()?;
            let batch = serde_json::to_vec(&(bounds, &params.shapes)).map_err(|_| {
                StrikeError::PolicyRefused {
                    category: "overlay".into(),
                    reason: "Invalid overlay batch".into(),
                }
            })?;
            let reply = crate::operators::connect_host(pipe).and_then(|mut client| {
                client.exchange(
                    &ControlRequest::Annotate {
                        host_pid: *host_pid,
                        batch,
                    },
                    500,
                )
            });
            if !matches!(reply,Ok(ControlResponse::StatusReport{state,paused:false}) if state=="overlay_queued")
            {
                return Err(StrikeError::PolicyRefused {
                    category: "overlay".into(),
                    reason: "The attached host did not accept this overlay.".into(),
                });
            }
        }
        g.overlay_shapes = params.shapes.clone();
        g.scene_revision = g.scene_revision.saturating_add(1);
        Ok(OverlayAnnotateResult {
            scene_revision: g.scene_revision,
            shape_count: g.overlay_shapes.len(),
            cleared,
        })
    }

    fn terminal_op(&self, params: &TerminalOpParams) -> Result<TerminalOpResult, StrikeError> {
        self.check_host()?;
        if self.session_status()?.state.is_blocked() {
            return Err(StrikeError::PolicyRefused {
                category: "lifecycle".into(),
                reason: "Session paused or stopped".into(),
            });
        }
        // Defense-in-depth mode gating: Guide & DryRun never execute shell commands or write files.
        let is_mutating = matches!(
            params.op,
            TerminalOpKind::Execute | TerminalOpKind::ExecuteAsync | TerminalOpKind::WriteFile
        );
        if is_mutating && matches!(self.mode, AgentMode::Guide | AgentMode::DryRun) {
            return Err(StrikeError::PolicyRefused {
                category: "mode_gate".into(),
                reason: format!(
                    "Mutating terminal operation '{:?}' is blocked in {:?} mode",
                    params.op, self.mode
                ),
            });
        }

        // Jail caller-supplied cwd strictly inside `self.workspace_root`.
        let jailed_cwd = self.resolve_jailed_cwd(params.cwd.as_deref())?;
        let explicit_cwd = params.cwd.as_ref().map(|_| jailed_cwd.clone());

        match params.op {
            TerminalOpKind::Execute => {
                let cmd =
                    params
                        .command
                        .as_deref()
                        .ok_or_else(|| StrikeError::ValidationFailed {
                            field: "command".into(),
                            reason: "command is required".into(),
                        })?;
                let timeout = params.timeout_ms.map(Duration::from_millis);
                let res = self
                    .runtime
                    .block_on(self.terminal.execute(cmd, timeout, explicit_cwd.as_deref()))
                    .map_err(|e| StrikeError::ServiceUnavailable {
                        service: "conpty_execute".into(),
                        reason: e.to_string(),
                    })?;
                let combined_out = match res.output_tail {
                    Some(tail) => format!("{}\n...[truncated]...\n{}", res.output, tail),
                    None => res.output,
                };
                Ok(TerminalOpResult {
                    ok: res.success,
                    op: TerminalOpKind::Execute,
                    session_id: Some(self.session_id.clone()),
                    op_id: None,
                    exit_code: Some(res.exit_code),
                    cwd: Some(res.working_directory.display().to_string()),
                    output: Some(combined_out),
                    truncated: res.output_truncated,
                })
            }
            TerminalOpKind::ExecuteAsync => {
                let cmd =
                    params
                        .command
                        .as_deref()
                        .ok_or_else(|| StrikeError::ValidationFailed {
                            field: "command".into(),
                            reason: "command is required".into(),
                        })?;
                let timeout = params.timeout_ms.map(Duration::from_millis);
                let op_id = self.runtime.block_on(async {
                    self.terminal
                        .execute_async(cmd.to_owned(), timeout, explicit_cwd)
                });
                Ok(TerminalOpResult {
                    ok: true,
                    op: TerminalOpKind::ExecuteAsync,
                    session_id: Some(self.session_id.clone()),
                    op_id: Some(op_id),
                    exit_code: None,
                    cwd: Some(jailed_cwd.display().to_string()),
                    output: None,
                    truncated: false,
                })
            }
            TerminalOpKind::Poll => {
                let op_id =
                    params
                        .op_id
                        .as_deref()
                        .ok_or_else(|| StrikeError::ValidationFailed {
                            field: "op_id".into(),
                            reason: "op_id is required".into(),
                        })?;
                let snap = self
                    .terminal
                    .poll(op_id)
                    .ok_or_else(|| StrikeError::InvalidTarget {
                        target_kind: "terminal_op".into(),
                        reason: format!("operation '{op_id}' not found"),
                    })?;
                let (exit_code, output, truncated) = match snap.result {
                    Some(res) => (Some(res.exit_code), Some(res.output), res.output_truncated),
                    None => (None, Some(format!("status={:?}", snap.status)), false),
                };
                Ok(TerminalOpResult {
                    ok: !matches!(
                        snap.status,
                        TerminalOpStatus::Failed | TerminalOpStatus::Cancelled
                    ),
                    op: TerminalOpKind::Poll,
                    session_id: Some(self.session_id.clone()),
                    op_id: Some(snap.operation_id),
                    exit_code,
                    cwd: Some(snap.working_directory.display().to_string()),
                    output,
                    truncated,
                })
            }
            TerminalOpKind::Cancel => {
                let op_id =
                    params
                        .op_id
                        .as_deref()
                        .ok_or_else(|| StrikeError::ValidationFailed {
                            field: "op_id".into(),
                            reason: "op_id is required".into(),
                        })?;
                let outcome =
                    self.terminal
                        .cancel(op_id)
                        .map_err(|e| StrikeError::ServiceUnavailable {
                            service: "conpty_cancel".into(),
                            reason: e.to_string(),
                        })?;
                Ok(TerminalOpResult {
                    ok: true,
                    op: TerminalOpKind::Cancel,
                    session_id: Some(self.session_id.clone()),
                    op_id: Some(op_id.to_owned()),
                    exit_code: None,
                    cwd: Some(jailed_cwd.display().to_string()),
                    output: Some(format!("{outcome:?}")),
                    truncated: false,
                })
            }
            TerminalOpKind::ReadFile => {
                let path = params
                    .path
                    .as_deref()
                    .ok_or_else(|| StrikeError::ValidationFailed {
                        field: "path".into(),
                        reason: "path is required".into(),
                    })?;
                let ops = FileOps::new(&jailed_cwd).with_root_jail(&self.workspace_root);
                let res = ops.read_file(path).map_err(map_file_ops_err("file_read"))?;
                Ok(TerminalOpResult {
                    ok: true,
                    op: TerminalOpKind::ReadFile,
                    session_id: Some(self.session_id.clone()),
                    op_id: None,
                    exit_code: Some(0),
                    cwd: Some(jailed_cwd.display().to_string()),
                    output: Some(res.content),
                    truncated: false,
                })
            }
            TerminalOpKind::WriteFile => {
                let path = params
                    .path
                    .as_deref()
                    .ok_or_else(|| StrikeError::ValidationFailed {
                        field: "path".into(),
                        reason: "path is required".into(),
                    })?;
                let content =
                    params
                        .content
                        .as_deref()
                        .ok_or_else(|| StrikeError::ValidationFailed {
                            field: "content".into(),
                            reason: "content is required".into(),
                        })?;
                let ops = FileOps::new(&jailed_cwd).with_root_jail(&self.workspace_root);
                let res = ops
                    .save_file(path, content)
                    .map_err(map_file_ops_err("file_write"))?;
                Ok(TerminalOpResult {
                    ok: true,
                    op: TerminalOpKind::WriteFile,
                    session_id: Some(self.session_id.clone()),
                    op_id: None,
                    exit_code: Some(0),
                    cwd: Some(jailed_cwd.display().to_string()),
                    output: Some(format!(
                        "wrote {} bytes (sha256={})",
                        res.bytes_written, res.sha256
                    )),
                    truncated: false,
                })
            }
            TerminalOpKind::Stat => {
                let path = params
                    .path
                    .as_deref()
                    .ok_or_else(|| StrikeError::ValidationFailed {
                        field: "path".into(),
                        reason: "path is required".into(),
                    })?;
                let ops = FileOps::new(&jailed_cwd).with_root_jail(&self.workspace_root);
                let stat = ops.stat(path).map_err(map_file_ops_err("file_stat"))?;
                let summary = serde_json::to_string(&stat).unwrap_or_default();
                Ok(TerminalOpResult {
                    ok: true,
                    op: TerminalOpKind::Stat,
                    session_id: Some(self.session_id.clone()),
                    op_id: None,
                    exit_code: Some(0),
                    cwd: Some(jailed_cwd.display().to_string()),
                    output: Some(summary),
                    truncated: false,
                })
            }
        }
    }

    fn browser_act(&self, params: &BrowserActParams) -> Result<BrowserOpResult, StrikeError> {
        self.check_host()?;
        if self.session_status()?.state.is_blocked() {
            return Err(StrikeError::PolicyRefused {
                category: "lifecycle".into(),
                reason: "Session paused or stopped".into(),
            });
        }
        let is_read_only = matches!(
            params.op,
            BrowserOpKind::Observe | BrowserOpKind::ListSelectOptions
        );
        if !is_read_only && matches!(self.mode, AgentMode::Guide | AgentMode::DryRun) {
            return Err(StrikeError::PolicyRefused {
                category: "mode_gate".into(),
                reason: format!(
                    "Mutating browser operation '{:?}' is blocked in {:?} mode",
                    params.op, self.mode
                ),
            });
        }
        self.runtime.block_on(self.browser_act_async(params))
    }
}

fn map_file_ops_err(
    service: &'static str,
) -> impl FnOnce(skystrike_core::FileOpsError) -> StrikeError {
    move |err| match err {
        skystrike_core::FileOpsError::OutsideRoot { .. }
        | skystrike_core::FileOpsError::SymlinkRejected(_)
        | skystrike_core::FileOpsError::UnsafePath { .. } => StrikeError::PolicyRefused {
            category: "workspace_jail".into(),
            reason: err.to_string(),
        },
        other => StrikeError::ServiceUnavailable {
            service: service.into(),
            reason: other.to_string(),
        },
    }
}

impl LiveMcpBackend {
    fn run_action_block(&self, block: &ActionBlock) -> Result<BatchOutcome, StrikeError> {
        let planned_steps = block.steps().len();
        if matches!(self.mode, AgentMode::DryRun | AgentMode::Guide) {
            return Ok(BatchOutcome::Planned { planned_steps });
        }
        let started = Instant::now();
        let timing = block.timing();
        let mut completed_steps = 0usize;
        for (idx, step) in block.steps().iter().enumerate() {
            if let Some(windows) = timing {
                let w = windows[idx];
                let elapsed = started.elapsed().as_millis() as u64;
                if elapsed >= w.expiry_ms {
                    return Ok(BatchOutcome::Aborted {
                        completed_steps,
                        planned_steps,
                        reason: format!("step {} expired at {} ms", idx + 1, elapsed),
                    });
                }
                if w.offset_ms > elapsed {
                    std::thread::sleep(Duration::from_millis(w.offset_ms - elapsed));
                }
            }
            if let Err(err) = self.execute_elementary_step(step) {
                return Ok(BatchOutcome::Aborted {
                    completed_steps,
                    planned_steps,
                    reason: err.to_string(),
                });
            }
            completed_steps += 1;
        }
        Ok(BatchOutcome::Completed {
            completed_steps,
            planned_steps,
        })
    }

    fn run_workflow_v1(
        &self,
        workflow: &WorkflowV1,
    ) -> Result<skystrike_core::mcp_server::WorkflowExecutionResult, StrikeError> {
        let now = Instant::now();
        let bounds = self.current_bounds();
        let fg = capture_foreground_window(std::process::id());
        let policy_win = PolicyWindow {
            id: fg
                .as_ref()
                .map(|f| format!("{:#x}", f.hwnd))
                .unwrap_or_else(|| "0x0".into()),
            app: fg.as_ref().map(|f| f.process_name.clone()),
            process_id: fg.as_ref().map(|f| f.pid),
            creation_time_100ns: fg.as_ref().map(|f| f.creation_time_100ns),
        };
        let scope = WorkflowScope::new(
            now,
            SurfaceBindingRef {
                surface_id: 1,
                binding_generation: 1,
            },
            1,
            1,
            policy_win,
            bounds,
        );

        let dry_run = matches!(self.mode, AgentMode::DryRun | AgentMode::Guide);
        let (monitor_rect, _) = self.resolve_monitor_rect(None);

        execute_workflow(
            workflow,
            &scope,
            dry_run,
            Instant::now,
            |_ordinal, step| self.execute_elementary_step(step),
            |ordinal| {
                let cap = capture_desktop_vision_for_rect(
                    monitor_rect,
                    DEFAULT_VISION_MAX_WIDTH,
                    DEFAULT_VISION_JPEG_QUALITY,
                )
                .map_err(|e| StrikeError::ServiceUnavailable {
                    service: "workflow_checkpoint".into(),
                    reason: e.to_string(),
                })?;
                Ok(CheckpointFrame {
                    step: ordinal,
                    observation_id: self.next_observation_id(),
                    width: cap.frame.width,
                    height: cap.frame.height,
                    jpeg_bytes: cap.frame.jpeg_bytes,
                })
            },
        )
    }

    fn run_semantic_action(&self, sem: &SemanticAction) -> Result<(), StrikeError> {
        let cmd = match sem.intent {
            SemanticIntent::OpenUrl => ActionCommand::OpenUrl {
                url: sem.target.clone(),
            },
            SemanticIntent::LaunchApp => ActionCommand::LaunchApp {
                target: sem.target.clone(),
            },
            SemanticIntent::FocusWindow => ActionCommand::FocusWindow {
                title: sem.target.clone(),
            },
            SemanticIntent::ClipboardPaste => ActionCommand::ClipboardWrite {
                text: sem.target.clone(),
            },
        };
        self.dispatch_command(&cmd)
    }

    async fn browser_act_async(
        &self,
        params: &BrowserActParams,
    ) -> Result<BrowserOpResult, StrikeError> {
        match params.op {
            BrowserOpKind::Open => {
                let url = params
                    .url
                    .as_deref()
                    .ok_or_else(|| StrikeError::ValidationFailed {
                        field: "url".into(),
                        reason: "https:// url is required".into(),
                    })?;
                let launched = BrowserProcessLauncher::launch(BrowserLaunchConfig::default())
                    .await
                    .map_err(|e| StrikeError::ServiceUnavailable {
                        service: "browser_launch".into(),
                        reason: e.to_string(),
                    })?;
                let version = launched.cdp_version().clone();
                let browser_cdp = WsCdpClient::connect(&version.web_socket_debugger_url)
                    .await
                    .map_err(|e| StrikeError::ServiceUnavailable {
                        service: "cdp_connect".into(),
                        reason: e.to_string(),
                    })?;
                let tab_factory: Arc<dyn TabCdpFactory> =
                    Arc::new(WsTabCdpFactory { port: version.port });
                let (session_id, tab_id) = self
                    .browser_pool
                    .create_session(url, browser_cdp, tab_factory)
                    .await
                    .map_err(|e| StrikeError::ServiceUnavailable {
                        service: "browser_create_session".into(),
                        reason: e.to_string(),
                    })?;
                if let Ok(sess_arc) = self.browser_pool.get_session(&session_id) {
                    let mut sess = sess_arc.lock().await;
                    sess.attach_launched_browser(launched);
                }
                {
                    let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    g.active_browser_session = Some(session_id.clone());
                    g.last_browser_tab = Some(tab_id.clone());
                }
                Ok(BrowserOpResult {
                    ok: true,
                    op: BrowserOpKind::Open,
                    session_id: Some(session_id.0),
                    tab_id: Some(tab_id.0),
                    url: Some(url.to_owned()),
                    title: None,
                    options: Vec::new(),
                    summary: Some(format!("opened isolated {} session", version.browser)),
                })
            }
            BrowserOpKind::Observe => {
                let target_sid = self.resolve_browser_session_id(params.session_id.as_deref());
                let Some(sid) = target_sid else {
                    return Ok(BrowserOpResult {
                        ok: true,
                        op: BrowserOpKind::Observe,
                        session_id: None,
                        tab_id: None,
                        url: None,
                        title: None,
                        options: Vec::new(),
                        summary: Some("no active browser sessions".into()),
                    });
                };
                let sess_arc = self.browser_pool.get_session(&sid).map_err(|e| {
                    StrikeError::InvalidTarget {
                        target_kind: "browser_session".into(),
                        reason: e.to_string(),
                    }
                })?;
                let sess = sess_arc.lock().await;
                let tabs = sess.list_tabs();
                let active = tabs.iter().find(|t| t.is_active).or(tabs.first());
                Ok(BrowserOpResult {
                    ok: true,
                    op: BrowserOpKind::Observe,
                    session_id: Some(sid.0),
                    tab_id: active.map(|t| t.tab_id.0.clone()),
                    url: active.map(|t| t.current_url.clone()),
                    title: active.map(|t| t.title.clone()),
                    options: Vec::new(),
                    summary: Some(format!(
                        "{} tab(s) open on origin {}",
                        tabs.len(),
                        sess.allowed_origin()
                    )),
                })
            }
            BrowserOpKind::Close => {
                let sid = self
                    .resolve_browser_session_id(params.session_id.as_deref())
                    .ok_or_else(|| StrikeError::InvalidTarget {
                        target_kind: "browser_session".into(),
                        reason: "no active browser session to close".into(),
                    })?;
                self.browser_pool.close_session(&sid).await.map_err(|e| {
                    StrikeError::ServiceUnavailable {
                        service: "browser_close".into(),
                        reason: e.to_string(),
                    }
                })?;
                {
                    let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if g.active_browser_session.as_ref() == Some(&sid) {
                        g.active_browser_session = None;
                        g.last_browser_tab = None;
                    }
                }
                Ok(BrowserOpResult {
                    ok: true,
                    op: BrowserOpKind::Close,
                    session_id: Some(sid.0),
                    tab_id: None,
                    url: None,
                    title: None,
                    options: Vec::new(),
                    summary: Some("browser session closed".into()),
                })
            }
            _ => {
                let sid = self
                    .resolve_browser_session_id(params.session_id.as_deref())
                    .ok_or_else(|| StrikeError::InvalidTarget {
                        target_kind: "browser_session".into(),
                        reason: "no active browser session; call browser_act(op=\"open\") first"
                            .into(),
                    })?;
                let sess_arc = self.browser_pool.get_session(&sid).map_err(|e| {
                    StrikeError::InvalidTarget {
                        target_kind: "browser_session".into(),
                        reason: e.to_string(),
                    }
                })?;
                let mut sess = sess_arc.lock().await;
                let action = map_browser_op_to_pool_action(params, sess.allowed_origin())
                    .ok_or_else(|| StrikeError::InvalidRequest {
                        reason: "unsupported browser action".into(),
                    })?;
                let outcome = sess.execute_action(action).await.map_err(|e| {
                    StrikeError::ServiceUnavailable {
                        service: "browser_action".into(),
                        reason: e.to_string(),
                    }
                })?;
                let options = outcome
                    .output
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| {
                                v.get("label").and_then(Value::as_str).map(str::to_owned)
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                Ok(BrowserOpResult {
                    ok: outcome.ok,
                    op: params.op,
                    session_id: Some(sid.0),
                    tab_id: outcome.active_tab_id.map(|t| t.0),
                    url: None,
                    title: None,
                    options,
                    summary: Some(outcome.output.to_string()),
                })
            }
        }
    }

    fn resolve_browser_session_id(&self, explicit: Option<&str>) -> Option<SessionId> {
        if let Some(id) = explicit.filter(|s| !s.trim().is_empty()) {
            return Some(SessionId(id.to_owned()));
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_browser_session
            .clone()
            .or_else(|| self.browser_pool.list_session_ids().into_iter().next())
    }
}

fn rect_to_screen_rect(rect: [i32; 4]) -> ScreenRect {
    ScreenRect {
        x: rect[0],
        y: rect[1],
        width: rect[2].saturating_sub(rect[0]).max(1) as u32,
        height: rect[3].saturating_sub(rect[1]).max(1) as u32,
    }
}

fn modifier_to_vk(m: skystrike_core::hold::Modifier) -> u16 {
    match m {
        skystrike_core::hold::Modifier::Shift => 0x10,
        skystrike_core::hold::Modifier::Control => 0x11,
        skystrike_core::hold::Modifier::Alt => 0x12,
        skystrike_core::hold::Modifier::Meta => 0x5B,
    }
}

// ============================================================================
// Attach-Only Live Host Pipe Verification (`--attach-only`)
// ============================================================================

/// Connects to the configured SkyStrike host SDDL named pipe, verifies server owner SID
/// via `OverlappedPipeClient::connect`, and performs a live `Ping` -> `Pong` handshake.
///
/// Fails closed with [`ExitStatusCode::Unavailable`] whenever no live host is reachable.
pub fn verify_attach_only_pipe(
    endpoint: Option<&str>,
    instance: Option<&str>,
) -> Result<u32, (ExitStatusCode, String)> {
    let Some(pipe) = endpoint.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err((
            ExitStatusCode::Unavailable,
            "mcp --attach-only requires SKYSTRIKE_IPC_ENDPOINT from a live SkyStrike host session"
                .into(),
        ));
    };
    if let Err(e) = validate_pipe_endpoint(pipe) {
        return Err((
            ExitStatusCode::Config,
            format!("invalid SKYSTRIKE_IPC_ENDPOINT '{pipe}': {e}"),
        ));
    }
    if instance.map(str::trim).is_none_or(str::is_empty) {
        return Err((
            ExitStatusCode::Unavailable,
            "mcp --attach-only requires SKYSTRIKE_IPC_INSTANCE".into(),
        ));
    }

    #[cfg(windows)]
    {
        let mut client = crate::operators::connect_host(pipe).map_err(|e| {
            (
                ExitStatusCode::Unavailable,
                format!("failed to attach to live SkyStrike host pipe '{pipe}': {e}"),
            )
        })?;
        match client.exchange(&ControlRequest::Ping, 2_000) {
            Ok(ControlResponse::Pong { pid }) if pid > 0 => Ok(pid),
            Ok(other) => Err((
                ExitStatusCode::Unavailable,
                format!("unexpected attach-only handshake reply on '{pipe}': {other:?}"),
            )),
            Err(e) => Err((
                ExitStatusCode::Unavailable,
                format!("attach-only Ping handshake failed on '{pipe}': {e}"),
            )),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (pipe, ControlRequest::Ping, ControlResponse::AckShutdown);
        Err((
            ExitStatusCode::Unavailable,
            "attach-only named-pipe IPC requires Windows".into(),
        ))
    }
}

// ============================================================================
// CLI Entrypoint: `skystrike-cli mcp [--attach-only | --headless | --print-config]`
// ============================================================================

/// Options for `skystrike-cli mcp`.
#[derive(Debug, Clone)]
pub struct McpCommandOptions {
    pub attach_only: bool,
    pub headless: bool,
    pub print_config: Option<Option<String>>,
    pub mode: AgentMode,
    pub cwd: Option<PathBuf>,
    pub json: bool,
}

/// Executes `skystrike-cli mcp` and returns a deterministic [`ExitStatusCode`].
pub fn run_mcp_command(opts: McpCommandOptions) -> ExitStatusCode {
    let sink = CliOutputSink::new(opts.json);

    // 1. `--print-config [host]` emits copy/paste MCP config snippet(s) and exits immediately.
    if let Some(host_opt) = opts.print_config {
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                sink.diag(&format!("failed to determine current executable path: {e}"));
                return ExitStatusCode::Runtime;
            }
        };
        if let Some(host_name) = host_opt {
            let host = match host_name.parse::<HostClient>() {
                Ok(h) => h,
                Err(e) => {
                    sink.diag(&e.to_string());
                    return ExitStatusCode::Usage;
                }
            };
            match print_config_snippet(host, &exe) {
                Ok(snippet) => {
                    if opts.json {
                        let payload = json!({
                            "host": host.cli_name(),
                            "binary": exe,
                            "snippet": snippet,
                        });
                        let _ = sink.emit(&payload, || snippet.clone());
                    } else {
                        print!("{snippet}");
                    }
                    return ExitStatusCode::Ok;
                }
                Err(e) => {
                    sink.diag(&e.to_string());
                    return ExitStatusCode::Config;
                }
            }
        } else {
            let mut map = serde_json::Map::new();
            for host in HostClient::all() {
                if let Ok(snippet) = print_config_snippet(*host, &exe) {
                    map.insert(host.cli_name().to_owned(), Value::String(snippet));
                }
            }
            let payload = json!({
                "binary": exe,
                "hosts": map,
            });
            let _ = sink.emit(&payload, || serde_json::to_string_pretty(&payload).unwrap());
            return ExitStatusCode::Ok;
        }
    }

    // 2. `--attach-only` MUST verify a live SkyStrike host pipe via owner-SID + Ping/Pong handshake.
    let mut attachment = None;
    if opts.attach_only {
        let endpoint = std::env::var(MCP_BINDING_ENV_KEYS[0]).ok();
        let instance = std::env::var(MCP_BINDING_ENV_KEYS[1]).ok();
        match verify_attach_only_pipe(endpoint.as_deref(), instance.as_deref()) {
            Ok(host_pid) => {
                attachment = endpoint.clone().map(|pipe| (pipe, host_pid));
                sink.diag(&format!(
                    "skystrike-cli mcp: attached to live SkyStrike host pid={host_pid} ({})",
                    endpoint.as_deref().unwrap_or("")
                ));
            }
            Err((code, msg)) => {
                sink.diag(&msg);
                return code;
            }
        }
    } else if opts.headless {
        sink.diag("skystrike-cli mcp: starting standalone headless stdio JSON-RPC server");
    }

    let cwd = opts
        .cwd
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let backend = match LiveMcpBackend::new(opts.mode, cwd) {
        Ok(mut b) => {
            b.attachment = attachment;
            if let Err(e) = b.check_host().and_then(|_| b.register()) {
                sink.diag(&e.to_string());
                return ExitStatusCode::Blocked;
            }
            Arc::new(b)
        }
        Err(e) => {
            sink.diag(&format!("failed to initialize LiveMcpBackend: {e}"));
            return ExitStatusCode::Runtime;
        }
    };
    let server = Arc::new(McpServer::new(backend));

    // Serve line-delimited JSON-RPC strictly on stdin/stdout (zero banners on stdout!).
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = io::BufReader::new(stdin);
    match server.serve_stdio_rw(reader, stdout.lock()) {
        Ok(()) => ExitStatusCode::Ok,
        Err(e) => {
            sink.diag(&format!("MCP stdio server I/O error: {e}"));
            ExitStatusCode::Runtime
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Cursor;
    use std::num::NonZeroU16;

    /// Real end-to-end stdio MCP smoke test driving `McpServer<LiveMcpBackend>` across:
    /// `initialize` -> `tools/list` (8 tools) -> `session_status` ->
    /// `desktop_observe(include_image:false)` -> `terminal_exec` (live Win32 ConPTY!) ->
    /// `session_stop`!
    #[test]
    fn e2e_stdio_mcp_smoke_initialize_tools_status_observe_terminal_stop() {
        let cwd = std::env::temp_dir();
        let backend = Arc::new(
            LiveMcpBackend::new(AgentMode::Drive, cwd).expect("LiveMcpBackend should initialize"),
        );
        let server = Arc::new(McpServer::new(backend));

        let requests = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"smoke","version":"1.0"}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session_status","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"include_image":false}}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"terminal_exec","arguments":{"op":"execute","command":"Write-Output 'skystrike-wave-b-smoke-ok'"}}}"#,
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"session_stop","arguments":{}}}"#,
        ]
        .join("\n")
            + "\n";

        let reader = io::BufReader::new(Cursor::new(requests.into_bytes()));
        let mut out_bytes = Vec::new();
        server
            .serve_stdio_rw(reader, &mut out_bytes)
            .expect("serve_stdio_rw should complete cleanly");

        let out_str = String::from_utf8(out_bytes).expect("stdout must be valid UTF-8");
        let lines: Vec<Value> = out_str
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                serde_json::from_str::<Value>(l).expect("each stdout line must be pure JSON-RPC")
            })
            .collect();

        assert_eq!(
            lines.len(),
            6,
            "expected 6 JSON-RPC responses, got: {out_str}"
        );

        let by_id: HashMap<u64, &Value> = lines
            .iter()
            .map(|v| (v["id"].as_u64().expect("numeric response id"), v))
            .collect();

        assert_eq!(by_id[&1]["result"]["protocolVersion"], "2025-11-25");
        let tools = by_id[&2]["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert_eq!(tools.len(), 8);

        let stop_text = by_id[&6]["result"]["content"][0]["text"]
            .as_str()
            .expect("session_stop text content");
        let stop_json: Value = serde_json::from_str(stop_text).unwrap();
        assert_eq!(stop_json["state"], "stopped");
    }

    /// Strict turn-by-turn stdio smoke test in Drive mode verifying real live ConPTY
    /// `terminal_exec`, pixel-free `desktop_observe`, `session_status`, and `session_stop`.
    #[test]
    fn e2e_interactive_turn_by_turn_mcp_smoke_with_live_conpty() {
        let cwd = std::env::temp_dir();
        let backend = Arc::new(
            LiveMcpBackend::new(AgentMode::Drive, cwd).expect("LiveMcpBackend should initialize"),
        );
        let server = Arc::new(McpServer::new(backend));

        let send = |line: &str| -> Value {
            let req = skystrike_core::mcp_server::parse_json_rpc_line(line).unwrap();
            let mut frame = server.handle_request(req).expect("expected response frame");
            frame.delivered();
            let wire = skystrike_core::mcp_server::format_json_rpc_line(&frame.payload).unwrap();
            serde_json::from_str(wire.trim()).unwrap()
        };

        let r1 = send(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"interactive-smoke","version":"1.0"}}}"#,
        );
        assert_eq!(r1["result"]["protocolVersion"], "2025-11-25");

        let r2 = send(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#);
        assert_eq!(r2["result"]["tools"].as_array().unwrap().len(), 8);

        let r3 = send(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session_status","arguments":{}}}"#,
        );
        let s3: Value =
            serde_json::from_str(r3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(s3["state"], "active");

        let r4 = send(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"include_image":false}}}"#,
        );
        assert_eq!(r4["result"]["isError"], false);

        let echo_cmd = if cfg!(windows) {
            "Write-Output 'skystrike-conpty-live-ok'"
        } else {
            "echo skystrike-conpty-live-ok"
        };
        let r5 = send(&format!(
            r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"terminal_exec","arguments":{{"op":"execute","command":"{echo_cmd}"}}}}}}"#
        ));
        assert_eq!(r5["result"]["isError"], false, "terminal_exec failed: {r5}");
        let s5: Value =
            serde_json::from_str(r5["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(s5["ok"], true);
        assert_eq!(s5["exit_code"], 0);
        assert!(
            s5["output"]
                .as_str()
                .unwrap_or("")
                .contains("skystrike-conpty-live-ok"),
            "unexpected terminal output: {s5}"
        );

        let r6 = send(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"session_stop","arguments":{}}}"#,
        );
        let s6: Value =
            serde_json::from_str(r6["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(s6["state"], "stopped");

        let r7 = send(
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"include_image":false}}}"#,
        );
        assert!(r7["error"].is_object());
    }

    #[test]
    fn browser_action_mapper_preserves_human_labels_and_option_text() {
        let click_label = BrowserActParams {
            op: BrowserOpKind::Click,
            session_id: None,
            tab_id: None,
            url: None,
            name: Some("Sign In".into()),
            scope: None,
            text: None,
            dx: None,
            dy: None,
            request_id: None,
        };
        assert_eq!(
            map_browser_op_to_pool_action(&click_label, "https://example.com"),
            Some(PoolBrowserAction::ClickNamed {
                name: "Sign In".into(),
                scope: None,
            })
        );

        let select_label = BrowserActParams {
            op: BrowserOpKind::Select,
            session_id: None,
            tab_id: None,
            url: None,
            name: Some("Country".into()),
            scope: Some("Billing".into()),
            text: Some("United States".into()),
            dx: None,
            dy: None,
            request_id: None,
        };
        assert_eq!(
            map_browser_op_to_pool_action(&select_label, "https://example.com"),
            Some(PoolBrowserAction::SelectNamed {
                name: "Country".into(),
                option: "United States".into(),
                scope: Some("Billing".into()),
            })
        );

        let click_index = BrowserActParams {
            op: BrowserOpKind::Click,
            session_id: None,
            tab_id: None,
            url: None,
            name: Some("7".into()),
            scope: None,
            text: None,
            dx: None,
            dy: None,
            request_id: None,
        };
        assert_eq!(
            map_browser_op_to_pool_action(&click_index, "https://example.com"),
            Some(PoolBrowserAction::ClickIndex { index: 7 })
        );
    }

    #[test]
    fn file_ops_root_jail_blocks_escape_and_dry_run_blocks_mutations() {
        let sandbox =
            std::env::temp_dir().join(format!("skystrike_mcp_jail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sandbox);
        std::fs::create_dir_all(&sandbox).unwrap();
        std::fs::write(sandbox.join("inside.txt"), "safe").unwrap();

        // 1. Drive backend: FileOps inside jail works, traversal & absolute escape fail closed.
        let drive = LiveMcpBackend::new(AgentMode::Drive, sandbox.clone()).unwrap();
        assert!(drive.workspace_root().is_dir());

        let ok_read = drive
            .terminal_op(&TerminalOpParams {
                op: TerminalOpKind::ReadFile,
                session_id: None,
                command: None,
                cwd: None,
                op_id: None,
                timeout_ms: None,
                path: Some("inside.txt".into()),
                content: None,
                request_id: None,
            })
            .unwrap();
        assert_eq!(ok_read.output.as_deref(), Some("safe"));

        // Legitimate in-workspace non-verbatim absolute path MUST succeed!
        let abs_inside =
            skystrike_core::file_ops::strip_windows_verbatim_prefix(&sandbox.join("inside.txt"));
        let ok_abs = drive
            .terminal_op(&TerminalOpParams {
                op: TerminalOpKind::ReadFile,
                session_id: None,
                command: None,
                cwd: None,
                op_id: None,
                timeout_ms: None,
                path: Some(abs_inside.to_string_lossy().into_owned()),
                content: None,
                request_id: None,
            })
            .expect("legitimate in-workspace absolute path must be accepted");
        assert_eq!(ok_abs.output.as_deref(), Some("safe"));

        // Real Windows NTFS directory junction inside workspace MUST be rejected for read, write, stat, and cwd!
        #[cfg(windows)]
        {
            let outside =
                std::env::temp_dir().join(format!("skystrike_mcp_jail_out_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&outside);
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("secret.txt"), "top-secret").unwrap();

            let junc = sandbox.join("junc");
            let status = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &junc.to_string_lossy(),
                    &outside.to_string_lossy(),
                ])
                .status()
                .expect("mklink /J must run");
            assert!(status.success(), "mklink /J failed: {status}");

            for (op, path, cwd, content) in [
                (
                    TerminalOpKind::ReadFile,
                    Some("junc/secret.txt"),
                    None,
                    None,
                ),
                (
                    TerminalOpKind::WriteFile,
                    Some("junc/sub/pwn.txt"),
                    None,
                    Some("bad"),
                ),
                (TerminalOpKind::Stat, Some("junc/secret.txt"), None, None),
                (TerminalOpKind::Stat, Some("secret.txt"), Some("junc"), None),
            ] {
                let err = drive
                    .terminal_op(&TerminalOpParams {
                        op,
                        session_id: None,
                        command: None,
                        cwd: cwd.map(str::to_owned),
                        op_id: None,
                        timeout_ms: None,
                        path: path.map(str::to_owned),
                        content: content.map(str::to_owned),
                        request_id: None,
                    })
                    .unwrap_err();
                assert!(
                    matches!(err, StrikeError::PolicyRefused { .. }),
                    "junction escape for op={op:?} path={path:?} cwd={cwd:?} must fail closed, got {err:?}"
                );
            }
            assert!(!outside.join("sub").exists());
            let _ = std::fs::remove_dir(&junc);
            let _ = std::fs::remove_dir_all(&outside);
        }

        // Relative traversal outside jail rejected!
        let err_rel = drive
            .terminal_op(&TerminalOpParams {
                op: TerminalOpKind::WriteFile,
                session_id: None,
                command: None,
                cwd: None,
                op_id: None,
                timeout_ms: None,
                path: Some("../escaped.txt".into()),
                content: Some("bad".into()),
                request_id: None,
            })
            .unwrap_err();
        assert!(
            matches!(err_rel, StrikeError::PolicyRefused { .. }),
            "{err_rel:?}"
        );

        // Caller-supplied cwd outside jail rejected!
        let (outside_cwd, outside_file) = if cfg!(windows) {
            (r"C:\Windows", "win.ini")
        } else {
            ("/etc", "hosts")
        };
        let err_cwd = drive
            .terminal_op(&TerminalOpParams {
                op: TerminalOpKind::ReadFile,
                session_id: None,
                command: None,
                cwd: Some(outside_cwd.into()),
                op_id: None,
                timeout_ms: None,
                path: Some(outside_file.into()),
                content: None,
                request_id: None,
            })
            .unwrap_err();
        assert!(
            matches!(err_cwd, StrikeError::PolicyRefused { .. }),
            "{err_cwd:?}"
        );

        // 2. DryRun backend blocks mutating terminal write_file/execute AND browser_act(open),
        // while cleanly allowing DryRun preview on desktop_act Hold without OS input.
        let dry = LiveMcpBackend::new(AgentMode::DryRun, sandbox.clone()).unwrap();
        let err_wf = dry
            .terminal_op(&TerminalOpParams {
                op: TerminalOpKind::WriteFile,
                session_id: None,
                command: None,
                cwd: None,
                op_id: None,
                timeout_ms: None,
                path: Some("should_not_exist.txt".into()),
                content: Some("nope".into()),
                request_id: None,
            })
            .unwrap_err();
        assert!(matches!(err_wf, StrikeError::PolicyRefused { .. }));
        assert!(!sandbox.join("should_not_exist.txt").exists());

        let err_br = dry
            .browser_act(&BrowserActParams {
                op: BrowserOpKind::Open,
                session_id: None,
                tab_id: None,
                url: Some("https://example.com".into()),
                name: None,
                scope: None,
                text: None,
                dx: None,
                dy: None,
                request_id: None,
            })
            .unwrap_err();
        assert!(matches!(err_br, StrikeError::PolicyRefused { .. }));

        // DryRun Hold previews cleanly without injecting OS input.
        let hold_res = dry
            .act(&DesktopActParams {
                body: DesktopActBody::Single(SingleAction::Hold(skystrike_core::hold::HoldSpec {
                    inputs: HeldGroup::Keys {
                        keys: vec!["Down".into()],
                        modifier: None,
                    },
                    duration_ms: NonZeroU16::new(200).unwrap(),
                })),
                request_id: Some("77".into()),
                coordinates: Default::default(),
                post_action: Default::default(),
                return_observation: false,
                view_correlation: None,
                sampled_mono_us: None,
                envelope: None,
            })
            .unwrap();
        assert_eq!(hold_res.status, "planned");

        // 3. Hardware abort/takeover reflects immediately in session_status & blocks act!
        drive.safety_state().abort_with(AbortReason::DoubleEsc);
        let snap = drive.session_status().unwrap();
        assert_eq!(snap.state, SessionLifecycleState::Stopped);

        let _ = std::fs::remove_dir_all(&sandbox);
    }

    #[cfg(windows)]
    #[test]
    fn attach_only_fails_without_live_pipe_and_succeeds_against_live_owner_pipe() {
        let missing = format!(r"\\.\pipe\skystrike-ctrl-missing-{}", std::process::id());
        let (code, _) = verify_attach_only_pipe(Some(&missing), Some("inst-1")).unwrap_err();
        assert_eq!(code, ExitStatusCode::Unavailable);

        // Start a real owner-SID-protected OverlappedPipeServer and verify Ping -> Pong handshake!
        let live_pipe = format!(r"\\.\pipe\skystrike-attach-test-{}", std::process::id());
        let mut server = skyproto::pipe::OverlappedPipeServer::create(&live_pipe).unwrap();
        let expected_pid = std::process::id();
        let srv_thread = std::thread::spawn(move || {
            server.wait_for_client(3_000).unwrap();
            let raw = server.read_message(3_000).unwrap();
            let req = skyproto::pipe::decode_control_request(&raw[4..]).unwrap();
            assert_eq!(req, ControlRequest::Ping);
            let resp = skyproto::pipe::encode_control_response(&ControlResponse::Pong {
                pid: expected_pid,
            })
            .unwrap();
            server.write_message(&resp, 3_000).unwrap();
            server.disconnect();
        });

        let pid = verify_attach_only_pipe(Some(&live_pipe), Some("inst-live"))
            .expect("attach-only must succeed against live owner pipe");
        assert_eq!(pid, expected_pid);
        srv_thread.join().unwrap();
    }
}
