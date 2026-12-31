use serde::{Deserialize, Serialize};

/// Execution policy governing how SkyStrike acts on the user's desktop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Click-through HUD annotations only; never injects OS input.
    Guide,
    /// Foreground active cursor/keyboard automation with hardware safety hooks.
    Drive,
    /// Scoped `--private APP` background UIA automation without stealing the pointer.
    Background,
    /// Full planning & safety preview with zero OS side-effects.
    #[default]
    DryRun,
}

/// Coordinate space emitted by planners or DSL lines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    /// Physical desktop/frame pixels.
    #[default]
    Pixels,
    /// Normalized `[0..=1000]` thousandths of the frame width/height.
    Norm1000,
}

impl CoordinateSpace {
    /// Converts `(x, y)` from `self` into pixel coordinates for `(width, height)`.
    pub fn to_pixels(self, x: i32, y: i32, width: u32, height: u32) -> (i32, i32) {
        match self {
            Self::Pixels => (x, y),
            Self::Norm1000 => {
                let px = ((i64::from(x) * i64::from(width)) + 500) / 1000;
                let py = ((i64::from(y) * i64::from(height)) + 500) / 1000;
                (
                    px.clamp(0, width.saturating_sub(1) as i64) as i32,
                    py.clamp(0, height.saturating_sub(1) as i64) as i32,
                )
            }
        }
    }

    /// Converts `(w, h)` extents from `self` into pixel dimensions for `(frame_w, frame_h)`.
    pub fn to_pixel_size(self, w: u32, h: u32, frame_w: u32, frame_h: u32) -> (u32, u32) {
        match self {
            Self::Pixels => (w, h),
            Self::Norm1000 => {
                let pw = ((u64::from(w) * u64::from(frame_w)) + 500) / 1000;
                let ph = ((u64::from(h) * u64::from(frame_h)) + 500) / 1000;
                (
                    pw.clamp(1, u64::from(frame_w.max(1))) as u32,
                    ph.clamp(1, u64::from(frame_h.max(1))) as u32,
                )
            }
        }
    }
}

/// Media playback control key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaAction {
    PlayPause,
    Stop,
    Next,
    Prev,
    Mute,
    Unmute,
}

/// Window snap direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnapDirection {
    Left,
    Right,
    Maximize,
    Minimize,
}

/// Mouse button for click/drag actions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

/// Normalized UI Automation element extracted from the active window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiElement {
    /// UIA identity within the lifetime of its owning window. Empty means unverifiable.
    #[serde(default)]
    pub runtime_id: Vec<i32>,
    pub name: String,
    pub control_type: String,
    /// `[left, top, right, bottom]` in physical screen pixels.
    pub bounds: [i32; 4],
    pub is_enabled: bool,
    /// Fails closed (`true` when unreadable) to prevent leaking secrets.
    pub is_password: bool,
    #[serde(default)]
    pub is_selected: Option<bool>,
    #[serde(default)]
    pub is_checked: Option<bool>,
    #[serde(default)]
    pub is_expanded: Option<bool>,
}

impl UiElement {
    pub fn center(&self) -> (i32, i32) {
        (
            (i64::from(self.bounds[0]) + i64::from(self.bounds[2])).div_euclid(2) as i32,
            (i64::from(self.bounds[1]) + i64::from(self.bounds[3])).div_euclid(2) as i32,
        )
    }
}

/// An HWND and PID alone can both be reused after the process exits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowIdentity {
    pub hwnd: isize,
    pub pid: u32,
    pub creation_time_100ns: u64,
}

/// Visible top-level desktop window metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub pid: u32,
    pub start_time: u64,
    pub title: String,
    pub process_name: String,
    pub bounds: [i32; 4],
    pub is_foreground: bool,
}

/// Captured desktop or private-mode window frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Vec<u8>,
    pub secure_desktop_active: bool,
    pub is_private_mode: bool,
}

/// Constrained 1-command-per-line action DSL emitted by the streaming planner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionCommand {
    Click {
        x: i32,
        y: i32,
        button: MouseButton,
        count: u8,
    },
    DoubleClick {
        x: i32,
        y: i32,
    },
    RightClick {
        x: i32,
        y: i32,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    },
    /// Continuous multi-point freehand canvas/brush/eraser stroke (`2..=64` waypoints).
    Stroke {
        points: Vec<(i32, i32)>,
    },
    ClickElement {
        id: usize,
    },
    TypeElement {
        id: usize,
        text: String,
    },
    Move {
        x: i32,
        y: i32,
    },
    Scroll {
        x: Option<i32>,
        y: Option<i32>,
        dx: i32,
        dy: i32,
    },
    Type {
        text: String,
    },
    Press {
        combo: String,
    },
    InvokeElement {
        name: String,
    },
    FocusWindow {
        title: String,
    },
    CloseWindow {
        title: String,
    },
    OpenUrl {
        url: String,
    },
    LaunchApp {
        target: String,
    },
    ClipboardRead,
    ClipboardWrite {
        text: String,
    },
    SetVolume {
        percent: u8,
    },
    ToggleMute,
    MediaKey {
        action: MediaAction,
    },
    WindowSnap {
        direction: SnapDirection,
    },
    RunPowershellSafe {
        script: String,
    },
    /// Executes a command inside SkyStrike's persistent Win32 ConPTY shell (`OsConPtySession`),
    /// supporting terminal builds, diagnostics, and headless Blender `bpy` scripts.
    TerminalExec {
        command: String,
    },
    /// Dispatches a same-origin multi-tab CDP browser operation via `BrowserSessionPool`.
    BrowserAct {
        op: String,
        target: String,
        value: Option<String>,
    },
    /// Resolves a semantic visual target through the 4-stage `Grounder` (SHM UIA -> ROI-gated
    /// WinRT OCR -> `GroundingCache` -> 2-pass coarse-to-fine zoom) and clicks it.
    GroundClick {
        query: String,
        button: MouseButton,
        count: u8,
    },
    /// Sustained DirectInput XT scancode key/modifier hold supervised by `GameMotorScheduler`.
    GameHold {
        keys: Vec<String>,
        duration_ms: u16,
    },
    /// Smooth relative RawInput mouse-delta camera turn (`GameMotorScheduler`).
    GameLook {
        dx: i32,
        dy: i32,
        steps: u16,
    },
    Wait {
        ms: u64,
    },
    Zoom {
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    },
    Look {
        reason: String,
    },
    /// Declares an explicit multi-step checklist (`1..=12` items) for complex/big tasks.
    SetPlan {
        steps: Vec<String>,
    },
    /// Marks 1-based checklist step `step` completed.
    CompletePlanStep {
        step: usize,
    },
    /// Switches active desktop vision capture to 1-based display `index` without moving the user's hand.
    SwitchMonitor {
        index: u8,
    },
    /// Smoothly auto-scrolls the active window at `dy_per_tick` wheel units every `interval_ms` ms
    /// until the user says `"stop"`, presses `Esc×2`, takes over input, or issues a new command.
    AutoScroll {
        dy_per_tick: i32,
        interval_ms: u32,
    },
    Say {
        text: String,
    },
    /// Draws an animated curved glowing Strike Orange arrow pointing at `(x, y)` with an optional callout pill.
    DrawArrow {
        x: i32,
        y: i32,
        from_x: Option<i32>,
        from_y: Option<i32>,
        label: Option<String>,
        space: CoordinateSpace,
    },
    /// Draws an animated hand-drawn glowing circle/ellipse highlight around a button or region.
    DrawCircle {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        label: Option<String>,
        space: CoordinateSpace,
    },
    /// Draws a rounded highlight box with an optional label.
    DrawBox {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        label: Option<String>,
        space: CoordinateSpace,
    },
    /// Flies the Freefall Drop companion cursor to `(x, y)` and hovers with caption without clicking.
    PointAt {
        x: i32,
        y: i32,
        label: Option<String>,
        space: CoordinateSpace,
    },
    ExpectWindow {
        title: String,
        timeout_ms: u64,
    },
    ExpectText {
        text: String,
        timeout_ms: u64,
    },
    ExpectGone {
        text: String,
        timeout_ms: u64,
    },
    ExpectChange {
        timeout_ms: u64,
    },
    AskUser {
        question: String,
    },
    Done {
        summary: String,
    },
}

impl ActionCommand {
    /// Returns `true` when the command renders a read-only HUD overlay mark and never injects OS input.
    pub const fn is_overlay_annotation(&self) -> bool {
        matches!(
            self,
            Self::DrawArrow { .. }
                | Self::DrawCircle { .. }
                | Self::DrawBox { .. }
                | Self::PointAt { .. }
        )
    }
}
