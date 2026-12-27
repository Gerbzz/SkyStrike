use serde::{Deserialize, Serialize};

/// Execution policy governing how SkyStrike acts on the user's desktop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Click-through HUD annotations only; never injects OS input.
    Guide,
    /// Foreground active cursor/keyboard automation with hardware safety hooks.
    Drive,
    /// Scoped `--private APP` background UIA/`PostMessageW` automation without stealing pointer.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    Say {
        text: String,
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
