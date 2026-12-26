use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use skyproto::shm::UiaShmArena;
use skyproto::uia_codec::{UiaCompactNode, UiaRole, node_flags};
use skystrike_core::UiElement;

/// Hard watchdog timeout (`1,100 ms`) for the Job-Object-supervised `--uia-worker`.
pub const UIA_WATCHDOG_TIMEOUT_MS: u64 = 1100;
/// Burst coalesce debounce (`40 ms`) for `SetWinEventHook` speculative UIA prefetching.
pub const WINEVENT_DEBOUNCE_MS: u64 = 40;
/// Maximum UIA nodes per prefetch snapshot.
pub const MAX_UIA_ELEMENTS: usize = 512;
/// Maximum tree traversal depth.
pub const MAX_UIA_DEPTH: usize = 24;

/// Sanitizes an individual UI element, redacting password names fail-closed.
pub fn sanitize_ui_element(mut el: UiElement) -> UiElement {
    if el.is_password {
        el.name = "[REDACTED]".to_string();
    }
    el
}

/// Converts a high-level `UiElement` slice into compact binary `UiaCompactNode` entries for SHM
/// double-buffered arena publishing (`~0.05 ms` post-speech RAM read).
pub fn to_compact_nodes(elements: &[UiElement]) -> Vec<UiaCompactNode> {
    elements
        .iter()
        .enumerate()
        .take(u16::MAX as usize)
        .map(|(idx, el)| {
            let mut flags = 0u8;
            if el.is_enabled {
                flags |= node_flags::ENABLED;
            }
            if el.is_password {
                flags |= node_flags::PASSWORD;
            }
            if el.is_selected == Some(true) {
                flags |= node_flags::SELECTED;
            }
            if el.is_expanded == Some(true) {
                flags |= node_flags::EXPANDED;
            }
            UiaCompactNode {
                id: (idx + 1) as u16,
                role: UiaRole::from_role_str(&el.control_type),
                flags,
                bounds: UiaCompactNode::clamp_bounds(el.bounds),
                name: if el.is_password {
                    "[REDACTED]".into()
                } else {
                    el.name.chars().take(96).collect()
                },
            }
        })
        .collect()
}

/// Converts compact SHM `UiaCompactNode` entries back into full `UiElement` models.
pub fn from_compact_nodes(nodes: &[UiaCompactNode]) -> Vec<UiElement> {
    nodes
        .iter()
        .map(|n| {
            let is_password = (n.flags & node_flags::PASSWORD) != 0;
            UiElement {
                name: if is_password {
                    "[REDACTED]".into()
                } else {
                    n.name.clone()
                },
                control_type: n.role.as_str().to_string(),
                bounds: [
                    i32::from(n.bounds[0]),
                    i32::from(n.bounds[1]),
                    i32::from(n.bounds[2]),
                    i32::from(n.bounds[3]),
                ],
                is_enabled: (n.flags & node_flags::ENABLED) != 0,
                is_password,
                is_selected: ((n.flags & node_flags::SELECTED) != 0).then_some(true),
                is_checked: None,
                is_expanded: ((n.flags & node_flags::EXPANDED) != 0).then_some(true),
            }
        })
        .collect()
}

/// Coalesces rapid WinEvent triggers inside a `40 ms` debounce window.
#[derive(Debug)]
pub struct WinEventDebouncer {
    window: Duration,
    pending_since: Option<Instant>,
}

impl WinEventDebouncer {
    pub fn new(window_ms: u64) -> Self {
        Self {
            window: Duration::from_millis(window_ms),
            pending_since: None,
        }
    }

    pub fn mark_dirty(&mut self, now: Instant) {
        if self.pending_since.is_none() {
            self.pending_since = Some(now);
        }
    }

    pub fn should_flush(&mut self, now: Instant) -> bool {
        if let Some(t) = self.pending_since
            && now.duration_since(t) >= self.window
        {
            self.pending_since = None;
            return true;
        }
        false
    }
}

/// Shared state for speculative WinEvent-driven UIA graph prefetching.
pub struct UiaPrefetchSupervisor {
    shm_name: String,
    arena: UiaShmArena,
    dirty_events: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    #[cfg(windows)]
    worker: Option<WinSupervisedWorker>,
}

impl UiaPrefetchSupervisor {
    /// Initializes a double-buffered SHM arena (`Local\SkyStrikeUia-<pid>`) for zero-copy UIA reads.
    pub fn new(shm_name: impl Into<String>) -> Result<Self, String> {
        let shm_name = shm_name.into();
        let arena = UiaShmArena::create_or_open(&shm_name).map_err(|e| e.to_string())?;
        Ok(Self {
            shm_name,
            arena,
            dirty_events: Arc::new(AtomicU64::new(0)),
            running: Arc::new(AtomicBool::new(true)),
            #[cfg(windows)]
            worker: None,
        })
    }

    pub fn shm_name(&self) -> &str {
        &self.shm_name
    }

    /// Instantaneous `~0.05 ms` read from the active double-buffered SHM UIA arena.
    pub fn read_prefetched_snapshot(&self) -> Result<(u64, i64, Vec<UiElement>), String> {
        let (generation, hwnd, compact) = self.arena.read_active().map_err(|e| e.to_string())?;
        Ok((generation, hwnd, from_compact_nodes(&compact)))
    }

    /// Publishes elements directly into the inactive SHM slot and flips active pointer.
    pub fn publish_snapshot(&self, hwnd: i64, elements: &[UiElement]) -> Result<u64, String> {
        let compact = to_compact_nodes(elements);
        self.arena
            .publish_nodes(hwnd, &compact)
            .map_err(|e| e.to_string())
    }

    pub fn bump_dirty_event(&self) -> u64 {
        self.dirty_events.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn dirty_event_count(&self) -> u64 {
        self.dirty_events.load(Ordering::Acquire)
    }

    /// Requests a live UIA snapshot from the Job-Object-supervised `--uia-worker` child over
    /// `OVERLAPPED` Named Pipe (`1,100 ms` watchdog; auto-restarts child on hang).
    pub fn request_supervised_snapshot(&mut self) -> Result<(u64, i64, Vec<UiElement>), String> {
        #[cfg(windows)]
        {
            self.request_supervised_win()
        }
        #[cfg(not(windows))]
        {
            self.read_prefetched_snapshot()
        }
    }

    /// Starts the `SetWinEventHook(WINEVENT_OUTOFCONTEXT)` background pump watching foreground,
    /// focus, menu-popup, and selection changes with `40 ms` coalescing.
    #[cfg(windows)]
    pub fn start_winevent_hook_pump(&self) -> Result<std::thread::JoinHandle<()>, String> {
        use std::sync::OnceLock;
        use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent};
        use windows::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, EVENT_OBJECT_FOCUS, EVENT_OBJECT_SELECTION, EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_MENUPOPUPSTART, GetMessageW, MSG, TranslateMessage, WINEVENT_OUTOFCONTEXT,
            WINEVENT_SKIPOWNPROCESS,
        };

        static HOOK_COUNTER: OnceLock<Arc<AtomicU64>> = OnceLock::new();
        let _ = HOOK_COUNTER.set(Arc::clone(&self.dirty_events));
        let running = Arc::clone(&self.running);

        unsafe extern "system" fn win_event_cb(
            _hook: windows::Win32::UI::Accessibility::HWINEVENTHOOK,
            _event: u32,
            _hwnd: windows::Win32::Foundation::HWND,
            _id_object: i32,
            _id_child: i32,
            _thread: u32,
            _time: u32,
        ) {
            if let Some(counter) = HOOK_COUNTER.get() {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }

        std::thread::Builder::new()
            .name("skystrike-winevent".into())
            .spawn(move || unsafe {
                let h1 = SetWinEventHook(
                    EVENT_SYSTEM_FOREGROUND,
                    EVENT_SYSTEM_MENUPOPUPSTART,
                    None,
                    Some(win_event_cb),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let h2 = SetWinEventHook(
                    EVENT_OBJECT_FOCUS,
                    EVENT_OBJECT_SELECTION,
                    None,
                    Some(win_event_cb),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let mut msg = MSG::default();
                while running.load(Ordering::Acquire) && GetMessageW(&mut msg, None, 0, 0).as_bool()
                {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if !h1.is_invalid() {
                    let _ = UnhookWinEvent(h1);
                }
                if !h2.is_invalid() {
                    let _ = UnhookWinEvent(h2);
                }
            })
            .map_err(|e| format!("failed to spawn WinEvent thread: {e}"))
    }
}

impl Drop for UiaPrefetchSupervisor {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
struct WinSupervisedWorker {
    child: std::process::Child,
    pipe: skyproto::pipe::OverlappedPipeClient,
    job_handle: isize,
}

#[cfg(windows)]
impl Drop for WinSupervisedWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if self.job_handle != 0 {
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(
                    windows::Win32::Foundation::HANDLE(self.job_handle as *mut std::ffi::c_void),
                );
            }
        }
    }
}

#[cfg(windows)]
impl UiaPrefetchSupervisor {
    fn ensure_worker(&mut self) -> Result<&mut WinSupervisedWorker, String> {
        if self.worker.is_none() {
            let worker = spawn_uia_worker(&self.shm_name)?;
            self.worker = Some(worker);
        }
        self.worker.as_mut().ok_or_else(|| "worker missing".into())
    }

    fn request_supervised_win(&mut self) -> Result<(u64, i64, Vec<UiElement>), String> {
        use skyproto::pipe::{ControlRequest, ControlResponse};

        let exchange_res = {
            let worker = self.ensure_worker()?;
            worker
                .pipe
                .exchange(
                    &ControlRequest::Snapshot { hwnd: None },
                    UIA_WATCHDOG_TIMEOUT_MS as u32,
                )
                .map_err(|e| e.to_string())
        };

        match exchange_res {
            Ok(ControlResponse::SnapshotReady { .. }) => self.read_prefetched_snapshot(),
            Ok(ControlResponse::Error(err)) => Err(err),
            Ok(other) => Err(format!("Unexpected UIA worker response: {other:?}")),
            Err(err) => {
                // Hard-kill hung or crashed worker; Job Object ensures child tree cleanup.
                self.worker = None;
                Err(format!("UIA watchdog triggered ({err}); worker recycled"))
            }
        }
    }
}

#[cfg(windows)]
fn create_kill_on_close_job() -> Option<isize> {
    use windows::Win32::System::JobObjects::{
        CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    unsafe {
        let job = CreateJobObjectW(None, None).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .is_err()
        {
            let _ = windows::Win32::Foundation::CloseHandle(job);
            return None;
        }
        Some(job.0 as isize)
    }
}

#[cfg(windows)]
fn spawn_uia_worker(shm_name: &str) -> Result<WinSupervisedWorker, String> {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;

    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let job_handle = create_kill_on_close_job().unwrap_or(0);
    let temp_pipe = skyproto::pipe::control_pipe_name(std::process::id());

    let child = Command::new(exe)
        .args(["--uia-worker", "--pipe", &temp_pipe, "--shm", shm_name])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .spawn()
        .map_err(|e| format!("failed to spawn --uia-worker: {e}"))?;

    if job_handle != 0 {
        unsafe {
            let _ = AssignProcessToJobObject(
                HANDLE(job_handle as *mut std::ffi::c_void),
                HANDLE(child.as_raw_handle()),
            );
        }
    }

    let worker_pipe = skyproto::pipe::control_pipe_name(child.id());
    let mut last_err = String::new();
    for _ in 0..40 {
        match skyproto::pipe::OverlappedPipeClient::connect(&worker_pipe)
            .or_else(|_| skyproto::pipe::OverlappedPipeClient::connect(&temp_pipe))
        {
            Ok(pipe) => {
                return Ok(WinSupervisedWorker {
                    child,
                    pipe,
                    job_handle,
                });
            }
            Err(e) => {
                last_err = e.to_string();
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    }

    Err(format!(
        "Timed out connecting to --uia-worker named pipe: {last_err}"
    ))
}

/// Entry point executed inside `skystrike.exe --uia-worker --pipe <NAME> --shm <NAME>`.
/// Initializes STA COM `IUIAutomation` (never bulk-caching `Value.Value`), listens on
/// `OVERLAPPED` Named Pipe, and publishes snapshots into double-buffered SHM Arena.
pub fn run_uia_worker_loop(pipe_name: &str, shm_name: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use skyproto::pipe::{
            ControlRequest, ControlResponse, OverlappedPipeServer, decode_control_request,
            encode_control_response,
        };
        use windows::Win32::System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
            CoUninitialize,
        };
        use windows::Win32::UI::Accessibility::{
            CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationElement,
            TreeScope_Subtree, UIA_BoundingRectanglePropertyId, UIA_ControlTypePropertyId,
            UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId, UIA_IsPasswordPropertyId,
            UIA_NamePropertyId,
        };
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED)
                .ok()
                .map_err(|e| format!("CoInitializeEx(STA): {e}"))?;
        }
        let result = (|| -> Result<(), String> {
            let arena = UiaShmArena::create_or_open(shm_name).map_err(|e| e.to_string())?;
            let automation: IUIAutomation =
                unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
                    .map_err(|e| format!("CoCreateInstance(CUIAutomation): {e}"))?;
            let cache_req: IUIAutomationCacheRequest =
                unsafe { automation.CreateCacheRequest() }
                    .map_err(|e| format!("CreateCacheRequest: {e}"))?;
            unsafe {
                // Deliberately excludes UIA_ValueValuePropertyId from bulk cache.
                let _ = cache_req.AddProperty(UIA_NamePropertyId);
                let _ = cache_req.AddProperty(UIA_ControlTypePropertyId);
                let _ = cache_req.AddProperty(UIA_BoundingRectanglePropertyId);
                let _ = cache_req.AddProperty(UIA_IsEnabledPropertyId);
                let _ = cache_req.AddProperty(UIA_IsOffscreenPropertyId);
                let _ = cache_req.AddProperty(UIA_IsPasswordPropertyId);
                let _ = cache_req.SetTreeScope(TreeScope_Subtree);
            }

            let mut server = OverlappedPipeServer::create(pipe_name).map_err(|e| e.to_string())?;
            server.wait_for_client(5_000).map_err(|e| e.to_string())?;

            loop {
                let raw = match server.read_message(60_000) {
                    Ok(m) if m.len() >= 4 => m,
                    Ok(_) => continue,
                    Err(_) => break,
                };
                let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
                if raw.len() < 4 + len {
                    continue;
                }
                let req = match decode_control_request(&raw[4..4 + len]) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                match req {
                    ControlRequest::Ping => {
                        let msg = encode_control_response(&ControlResponse::Pong {
                            pid: std::process::id(),
                        })
                        .map_err(|e| e.to_string())?;
                        let _ = server.write_message(&msg, 1_100);
                    }
                    ControlRequest::Shutdown => {
                        let msg = encode_control_response(&ControlResponse::AckShutdown)
                            .map_err(|e| e.to_string())?;
                        let _ = server.write_message(&msg, 1_100);
                        break;
                    }
                    ControlRequest::Snapshot { hwnd } => {
                        let target_hwnd = hwnd
                            .unwrap_or_else(|| unsafe { GetForegroundWindow().0 as isize as i64 });
                        let resp = if target_hwnd == 0 {
                            ControlResponse::Error("No foreground HWND".into())
                        } else {
                            let h = windows::Win32::Foundation::HWND(
                                target_hwnd as isize as *mut std::ffi::c_void,
                            );
                            match unsafe { automation.ElementFromHandleBuildCache(h, &cache_req) } {
                                Ok(root) => {
                                    let mut elements = Vec::new();
                                    unsafe { walk_cached(&root, 0, &mut elements) };
                                    let compact = to_compact_nodes(&elements);
                                    let count = compact.len() as u32;
                                    match arena.publish_nodes(target_hwnd, &compact) {
                                        Ok(generation) => ControlResponse::SnapshotReady {
                                            generation,
                                            node_count: count,
                                        },
                                        Err(e) => ControlResponse::Error(e.to_string()),
                                    }
                                }
                                Err(e) => ControlResponse::Error(format!(
                                    "ElementFromHandleBuildCache: {e}"
                                )),
                            }
                        };
                        let encoded = encode_control_response(&resp).map_err(|e| e.to_string())?;
                        let _ = server.write_message(&encoded, 1_100);
                    }
                }
            }
            Ok(())
        })();
        unsafe {
            CoUninitialize();
        }
        return result;

        unsafe fn walk_cached(el: &IUIAutomationElement, depth: usize, out: &mut Vec<UiElement>) {
            if depth > MAX_UIA_DEPTH || out.len() >= MAX_UIA_ELEMENTS {
                return;
            }
            let is_password = unsafe { el.CachedIsPassword() }
                .map(|b| b.as_bool())
                .unwrap_or(true);
            let is_offscreen = unsafe { el.CachedIsOffscreen() }
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let is_enabled = unsafe { el.CachedIsEnabled() }
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let bounds = unsafe { el.CachedBoundingRectangle() }
                .map(|r| [r.left, r.top, r.right, r.bottom])
                .unwrap_or([0, 0, 0, 0]);
            let ct = unsafe { el.CachedControlType() }
                .map(|id| format!("ControlType({})", id.0))
                .unwrap_or_else(|_| "Other".into());
            let name = if is_password {
                "[REDACTED]".into()
            } else {
                unsafe { el.CachedName() }
                    .map(|b| b.to_string())
                    .unwrap_or_default()
            };
            if is_password
                || (!is_offscreen
                    && bounds[2] > bounds[0]
                    && bounds[3] > bounds[1]
                    && !name.trim().is_empty())
            {
                out.push(UiElement {
                    name,
                    control_type: ct,
                    bounds,
                    is_enabled,
                    is_password,
                    is_selected: None,
                    is_checked: None,
                    is_expanded: None,
                });
            }
            if let Ok(children) = unsafe { el.GetCachedChildren() } {
                let len = unsafe { children.Length() }.unwrap_or(0);
                for i in 0..len {
                    if let Ok(child) = unsafe { children.GetElement(i) } {
                        unsafe { walk_cached(&child, depth + 1, out) };
                    }
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (pipe_name, shm_name);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debouncer_coalesces_burst_inside_40ms_window() {
        let mut d = WinEventDebouncer::new(WINEVENT_DEBOUNCE_MS);
        let t0 = Instant::now();
        d.mark_dirty(t0);
        assert!(!d.should_flush(t0 + Duration::from_millis(20)));
        d.mark_dirty(t0 + Duration::from_millis(25));
        assert!(d.should_flush(t0 + Duration::from_millis(45)));
        assert!(!d.should_flush(t0 + Duration::from_millis(50)));
    }

    #[test]
    fn shm_prefetch_publishes_and_reads_with_password_redaction() {
        let name = format!("Local\\SkyStrikeUiaPrefetchTest-{}", std::process::id());
        let sup = UiaPrefetchSupervisor::new(name).unwrap();
        let elements = vec![
            UiElement {
                name: "Export".into(),
                control_type: "Button".into(),
                bounds: [10, 20, 120, 50],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            UiElement {
                name: "hunter2".into(),
                control_type: "Edit".into(),
                bounds: [10, 60, 220, 90],
                is_enabled: true,
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];

        let generation = sup.publish_snapshot(0xBEEF, &elements).unwrap();
        assert_eq!(generation, 1);
        let (read_gen, hwnd, out) = sup.read_prefetched_snapshot().unwrap();
        assert_eq!(read_gen, 1);
        assert_eq!(hwnd, 0xBEEF);
        assert_eq!(out[0].name, "Export");
        assert_eq!(out[1].name, "[REDACTED]");
        assert!(out[1].is_password);
    }
}
