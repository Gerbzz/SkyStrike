//! Dynamic close-up `View` zoom crop state machine and sub-region -> full-desktop coordinate
//! back-projection, clean-room ported from OpenSky (`zoom.js`, `controls/detail.js`, and
//! `screen-sample.js`).
//!
//! Key safety & mathematical invariants enforced by this module:
//! - **Opt-in, bounded, read-only inspection**: A `zoom` request must appear alone in `steps` with
//!   `effect == "none"`, integer `x, y, w, h` on the `0..=1000` full-screen grid, `10 <= w, h <= 500`,
//!   `x + w <= 1000`, `y + h <= 1000`, no extra fields, no nested close-ups, and at most
//!   [`MAX_CLOSEUPS_PER_REQUEST`] (`3`) close-ups per user request.
//! - **Inward pixel rounding & dual-edge crop verification**: Pixel crop rectangles round their
//!   leading edges inwards via `ceil` and trailing edges inwards via `floor` ([`compute_crop_rect`]),
//!   returning the exact fractional `0.0..=1000.0` [`CropRegion`] actually drawn. [`matches_crop`]
//!   verifies leading and trailing edges independently (`< 1000.0 / length + 1e-8`) because their
//!   combined inward rounding error can approach two pixels.
//! - **Fractional back-projection & high-DPI logical-pixel guard**: Close-up coordinates (`0..=1000`
//!   across the close-up) project back to full-screen `0.0..=1000.0` fractional coordinates without
//!   premature rounding ([`translate_step`], [`back_project_norm1000_point`]). Crop right and bottom
//!   edges are strictly exclusive, and when display [`DisplayBounds`] are known, [`inside_crop_axis`]
//!   also checks the rounded logical pixel (`round(value * length / 1000)`) so a click on a scaled
//!   display can never land one pixel outside the cropped image shown to the model.
//! - **Single-use frame bindings & outdated close-up recovery**: [`ZoomView`] and [`AsyncZoomView`]
//!   consume the previous one-use binding before requesting any new picture, strip full-screen UIA
//!   control hints while viewing a close-up, and transparently fall back to a fresh full-screen
//!   capture with [`OUTDATED_PROMPT`] if the target area changed while the model was thinking.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use skystrike_core::patch::patch_matches;
use skystrike_core::{ActionCommand, CoordinateSpace};
use thiserror::Error;

use crate::WinError;

use crate::capture::CaptureRect;

/// Normalized coordinate axis range (`0..=1000`) used across full-screen and close-up views.
pub const NORM_AXIS_MAX: i32 = 1000;
/// Floating-point normalized axis upper bound (`1000.0`).
pub const NORM_AXIS_MAX_F64: f64 = 1000.0;
/// Minimum allowed close-up width or height on the `0..=1000` grid.
pub const MIN_ZOOM_SPAN: i32 = 10;
/// Maximum allowed close-up width or height on the `0..=1000` grid.
pub const MAX_ZOOM_SPAN: i32 = 500;
/// Maximum number of close-up inspections permitted within a single user request.
pub const MAX_CLOSEUPS_PER_REQUEST: usize = 3;
/// Maximum number of steps permitted in a single model `desktop` tool call.
pub const MAX_STEPS_PER_BATCH: usize = 8;
/// Maximum text payload length permitted on `open`, `type`, `press`, or `label` steps.
pub const MAX_STEP_TEXT_LEN: usize = 5000;
/// Maximum absolute scroll delta permitted on a `scroll` step.
pub const MAX_SCROLL_DELTA: i32 = 3000;
/// Minimum recording duration in whole seconds.
pub const MIN_RECORD_SECONDS: i32 = 1;
/// Maximum recording duration in whole seconds.
pub const MAX_RECORD_SECONDS: i32 = 15;
/// Floating-point tolerance (`1e-8`) accounting for IEEE-754 rounding in crop-edge comparisons.
pub const CROP_EPSILON: f64 = 1e-8;
/// Maximum output pixel edge (`1440 px`) when encoding overview or close-up JPEG frames.
pub const MAX_CLOSEUP_EDGE_PX: u32 = 1440;
/// Overview full-frame JPEG quality (`0.78`).
pub const OVERVIEW_JPEG_QUALITY: f32 = 0.78;
/// High-detail close-up crop JPEG quality (`0.92`).
pub const CLOSEUP_JPEG_QUALITY: f32 = 0.92;

/// Tool description suffix appended only when the client supports request/response close-up `zoom`.
pub const ZOOM_INSTRUCTIONS: &str = " If a small target is unclear, inspect it first. Use zoom alone in steps, for example [{\"action\":\"zoom\",\"x\":400,\"y\":300,\"w\":200,\"h\":150,\"effect\":\"none\"}]. Give the top left and size as whole numbers on the 0\u{2013}1000 full screen. Keep w and h between 10 and 500 and the rectangle inside the screen. This only reads the screen. At most three close-ups per request.";

/// System/turn prompt attached when delivering a close-up crop image to the vision model.
pub const DETAIL_PROMPT: &str = "Close-up only. Use 0 to 1000 across this image, starting at its top left. Ignore earlier coordinates. Answer, give ONE action at a point in this image, or wait to return to the full screen. Never guess.";

/// System/turn prompt attached on the first full-screen frame immediately following a close-up.
pub const FULL_PROMPT: &str = "Full screen again. Use full-screen coordinates.";

/// System/turn prompt attached when a requested close-up region changed before capture completed.
pub const OUTDATED_PROMPT: &str = "That part of the screen changed in the meantime, so there is no close-up. This is the full screen now. Decide again from it without the same close-up. Use full-screen coordinates.";

/// Correction hint when a `zoom` call has bad shape, extra steps, non-integer bounds, or bad effect.
pub const WRONG_CLOSEUP_SHAPE: &str = "A zoom comes alone in steps, with effect none and whole numbers for x, y, w and h. Keep w and h between 10 and 500, and x + w and y + h at most 1000. To enlarge something in the app itself, use the app's own button or shortcut.";

/// Correction hint when the model requests a close-up while already inspecting a close-up.
pub const WRONG_CLOSEUP_NESTED: &str =
    "This already is a close-up. Act at one point in it, or wait to return to the full screen.";

/// Correction hint when the model exceeds [`MAX_CLOSEUPS_PER_REQUEST`] close-ups in one request.
pub const WRONG_CLOSEUP_USED: &str =
    "There are no close-ups left for this request. Decide from the full screen.";

/// Base desktop tool description before optional [`ZOOM_INSTRUCTIONS`] suffixing.
pub const BASE_DESKTOP_TOOL_DESCRIPTION: &str = "Perform 1\u{2013}8 ordered actions per call, including waits. All positions and dimensions use 0 to 1000 on each axis. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. Inspect the new screen before the next batch.";

/// Standard user-visible pause message when a bound target frame or display changed.
pub const PAUSED_TARGET_CHANGED: &str = "Paused \u{00b7} The target changed. Ask again.";

/// Error message emitted when a required inline screen image is absent or invalid.
pub const MISSING_SCREEN_IMAGE: &str = "Missing screen image.";

const INVALID_POSITION_HINT: &str = "Give x and y from 0 to 1000 on the latest image. For copy_region give x, y, w and h of the requested image. To copy text, use the app's Copy command. If the target is unclear, ask the user.";
const INVALID_EFFECT_HINT: &str = "Give every step an effect from the list, also a label or a box. Use none if it causes nothing.";
const INVALID_REGION_HINT: &str = "Give x, y, w and h from 0 to 1000, with w and h above 0 and the whole region inside the image.";
const INVALID_TEXT_HINT: &str = "open, type, press and label need text, up to 5000 characters.";
const INVALID_SCROLL_HINT: &str = "Give dy as a whole number from -3000 to 3000.";
const INVALID_RECORD_HINT: &str = "Give seconds as a whole number.";
const UNSUPPORTED_ACTION_HINT: &str = "Use only the actions that the tool lists.";

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Exact ECMAScript `Math.round` semantics (ties round toward `+Infinity`).
#[inline]
pub fn js_math_round(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    if value >= 0.0 {
        (value + 0.5).floor()
    } else if (value - value.floor() - 0.5).abs() == 0.0 {
        value.ceil()
    } else {
        (value + 0.5).floor()
    }
}

/// Specific reason a model's `zoom` step was rejected as an invalid close-up request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WrongCloseupKind {
    /// Non-singleton batch, missing zoom source, `effect != "none"`, extra keys, or out-of-range box.
    Shape,
    /// Requested a close-up while already viewing a close-up.
    Nested,
    /// All [`MAX_CLOSEUPS_PER_REQUEST`] (`3`) close-ups for this turn were already consumed.
    Used,
}

impl WrongCloseupKind {
    /// Human- and model-readable correction hint explaining how to recover on the next call.
    pub const fn hint(self) -> &'static str {
        match self {
            Self::Shape => WRONG_CLOSEUP_SHAPE,
            Self::Nested => WRONG_CLOSEUP_NESTED,
            Self::Used => WRONG_CLOSEUP_USED,
        }
    }
}

/// Errors produced during close-up crop validation, `View` state transitions, or coordinate
/// back-projection.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ZoomError {
    /// Recoverable close-up request mistake (`InvalidCloseup` in `commands.js`); safe to ask the
    /// model to re-plan once because `zoom` only reads the screen.
    #[error("Invalid region")]
    InvalidCloseup(WrongCloseupKind),

    /// Recoverable malformed model plan (`InvalidPlan` family in `commands.js`).
    #[error("{message}")]
    InvalidPlan {
        message: String,
        hint: Option<String>,
    },

    /// Hard non-recoverable action violation (e.g., multi-step batch or unsupported action on a
    /// close-up, or misused `click_control` reference). Must never automatically request another click.
    #[error("Unsupported action")]
    UnsupportedAction,

    /// Hard non-recoverable view-boundary violation in [`translate_step`] / back-projection when a
    /// point lacks finite coordinates or rounds outside the inspected logical pixels.
    #[error("Invalid position")]
    InvalidBoundaryPosition,

    /// Hard non-recoverable crop alignment failure when a returned crop does not match the requested
    /// [`ZoomBox`] within inward pixel-rounding bounds.
    #[error("Invalid region")]
    InvalidCropRegion,

    /// Missing, non-inline, or duplicate overview/close-up screen image.
    #[error("{MISSING_SCREEN_IMAGE}")]
    MissingScreenImage,

    /// One-use frame binding was already consumed, missing, or invalidated by display/focus drift.
    #[error("{PAUSED_TARGET_CHANGED}")]
    TargetChanged,

    /// Target area changed before the close-up could be captured (`error.outdated == true`).
    /// Caught inside [`ZoomView::read`] / [`AsyncZoomView::read`] to fall back to full screen.
    #[error("{0}")]
    OutdatedCloseup(String),

    /// Underlying capture, observation, or actuator driver error.
    #[error("{0}")]
    Client(String),
}

impl ZoomError {
    /// Returns `true` only for `InvalidPlan` / `InvalidCloseup` errors where the model may safely
    /// submit a corrected plan once against the current image before dispatch.
    pub const fn is_recoverable(&self) -> bool {
        matches!(self, Self::InvalidCloseup(_) | Self::InvalidPlan { .. })
    }

    /// Returns `true` when this error signals an outdated close-up (`error.outdated == true`).
    pub const fn is_outdated(&self) -> bool {
        matches!(self, Self::OutdatedCloseup(_))
    }

    /// Optional model-facing correction hint associated with recoverable plan errors.
    pub fn hint(&self) -> Option<&str> {
        match self {
            Self::InvalidCloseup(kind) => Some(kind.hint()),
            Self::InvalidPlan { hint, .. } => hint.as_deref(),
            _ => None,
        }
    }

    /// Formats OpenSky's `planAgain` retry feedback string for recoverable errors.
    pub fn plan_again_prompt(&self) -> Option<String> {
        if !self.is_recoverable() {
            return None;
        }
        const SUFFIX: &str = "Do not repeat earlier actions. Send a corrected plan in a new desktop call, or answer if no action is needed.";
        let raw_msg = self.to_string();
        let trimmed = raw_msg.strip_suffix('.').unwrap_or(&raw_msg);
        let hint = self.hint().filter(|s| !s.is_empty());
        let cap = 14 + trimmed.len() + hint.map_or(0, |h| 1 + h.len()) + 1 + SUFFIX.len();
        let mut out = String::with_capacity(cap);
        out.push_str("Nothing ran. ");
        out.push_str(trimmed);
        out.push('.');
        if let Some(h) = hint {
            out.push(' ');
            out.push_str(h);
        }
        out.push(' ');
        out.push_str(SUFFIX);
        Some(out)
    }
}

impl From<ZoomError> for WinError {
    fn from(err: ZoomError) -> Self {
        match err {
            ZoomError::TargetChanged | ZoomError::OutdatedCloseup(_) => {
                WinError::Aborted(err.to_string())
            }
            other => WinError::Os(other.to_string()),
        }
    }
}

/// Requested close-up zoom rectangle on the integer `0..=1000` full-screen coordinate grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ZoomBox {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl ZoomBox {
    /// Constructs and validates a [`ZoomBox`], returning [`ZoomError::InvalidCloseup`] on out-of-range
    /// coordinates or dimensions.
    pub fn new_checked(x: i32, y: i32, w: i32, h: i32) -> Result<Self, ZoomError> {
        let candidate = Self { x, y, w, h };
        if valid_region(&candidate) {
            Ok(candidate)
        } else {
            Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape))
        }
    }

    /// Extracts and validates a [`ZoomBox`] from a [`skystrike_core::ActionCommand::Zoom`] variant.
    pub fn try_from_action(cmd: &ActionCommand) -> Result<Self, ZoomError> {
        match *cmd {
            ActionCommand::Zoom { x, y, w, h } => {
                let w_i32 = i32::try_from(w)
                    .map_err(|_| ZoomError::InvalidCloseup(WrongCloseupKind::Shape))?;
                let h_i32 = i32::try_from(h)
                    .map_err(|_| ZoomError::InvalidCloseup(WrongCloseupKind::Shape))?;
                Self::new_checked(x, y, w_i32, h_i32)
            }
            _ => Err(ZoomError::UnsupportedAction),
        }
    }

    /// Converts this [`ZoomBox`] into a [`skystrike_core::ActionCommand::Zoom`].
    pub fn to_action_command(self) -> Result<ActionCommand, ZoomError> {
        if !valid_region(&self) {
            return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
        }
        Ok(ActionCommand::Zoom {
            x: self.x,
            y: self.y,
            w: self.w as u32,
            h: self.h as u32,
        })
    }
}

/// Actual drawn sub-region on the `0.0..=1000.0` full-screen grid after inward pixel rounding.
///
/// Fractional coordinates are intentional so back-projection introduces zero intermediate rounding
/// before the desktop input driver's final pixel conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CropRegion {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl From<ZoomBox> for CropRegion {
    fn from(value: ZoomBox) -> Self {
        Self {
            x: f64::from(value.x),
            y: f64::from(value.y),
            w: f64::from(value.w),
            h: f64::from(value.h),
        }
    }
}

/// Logical or physical display bounds (`width × height`) associated with a captured desktop frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DisplayBounds {
    pub width: u32,
    pub height: u32,
}

impl DisplayBounds {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.width > 0 && self.height > 0
    }
}

/// Combined inward-rounded physical pixel rectangle and its exact `0.0..=1000.0` [`CropRegion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelCropRect {
    pub rect: CaptureRect,
    pub region: CropRegion,
}

/// Extracted `BGRA8888` close-up sub-frame paired with its pixel geometry and normalized [`CropRegion`].
#[derive(Debug, Clone, PartialEq)]
pub struct CroppedBgraCloseup {
    pub rect: CaptureRect,
    pub region: CropRegion,
    pub bounds: DisplayBounds,
    pub bgra: Vec<u8>,
}

/// Declared side-effect classification required on every model desktop tool step (`controls/cost.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepEffect {
    None,
    Pay,
    Delete,
    Run,
    Send,
    Move,
    Agree,
}

impl StepEffect {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "none" => Some(Self::None),
            "pay" => Some(Self::Pay),
            "delete" => Some(Self::Delete),
            "run" => Some(Self::Run),
            "send" => Some(Self::Send),
            "move" => Some(Self::Move),
            "agree" => Some(Self::Agree),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pay => "pay",
            Self::Delete => "delete",
            Self::Run => "run",
            Self::Send => "send",
            Self::Move => "move",
            Self::Agree => "agree",
        }
    }
}

/// Desktop step payload accepted by [`ZoomView::resolve`], [`validate_steps`], and [`translate_step`].
///
/// Coordinates `x, y, w, h` are stored as `f64` so fractional full-screen coordinates produced by
/// [`translate_step`] survive untouched until the desktop driver rounds once to target pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStep {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dy: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<i32>,
    #[serde(rename = "ref", skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect: Option<StepEffect>,
    #[serde(flatten, default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl ModelStep {
    /// Creates a `zoom` request step on the `0..=1000` full-screen grid.
    pub fn zoom(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            action: "zoom".into(),
            x: Some(f64::from(x)),
            y: Some(f64::from(y)),
            w: Some(f64::from(w)),
            h: Some(f64::from(h)),
            text: None,
            dy: None,
            seconds: None,
            ref_id: None,
            effect: Some(StepEffect::None),
            extra: Map::new(),
        }
    }

    /// Creates a point action (`click`, `double_click`, `right_click`, `move`) with `effect`.
    pub fn point(action: impl Into<String>, x: f64, y: f64, effect: StepEffect) -> Self {
        Self {
            action: action.into(),
            x: Some(x),
            y: Some(y),
            w: None,
            h: None,
            text: None,
            dy: None,
            seconds: None,
            ref_id: None,
            effect: Some(effect),
            extra: Map::new(),
        }
    }

    /// Creates a `wait` step with `effect: none`.
    pub fn wait() -> Self {
        Self {
            action: "wait".into(),
            x: None,
            y: None,
            w: None,
            h: None,
            text: None,
            dy: None,
            seconds: None,
            ref_id: None,
            effect: Some(StepEffect::None),
            extra: Map::new(),
        }
    }

    /// Returns `true` when this step mutates desktop state (`*click*`, `type`, `press`, `scroll`, `open`).
    pub fn mutates(&self) -> bool {
        self.action.contains("click")
            || matches!(self.action.as_str(), "type" | "press" | "scroll" | "open")
    }

    /// Returns `true` when this step references a UIA control (`click_control` or `ref` field present).
    pub fn uses_reference(&self) -> bool {
        self.action == "click_control" || self.ref_id.is_some() || self.extra.contains_key("ref")
    }
}

/// Captured close-up result returned by a client's `zoom` handler.
///
/// - `frame`: Fresh overview full-screen inline data URL (`data:image/jpeg;base64,...`) kept local
///   for focus/drift checks and binding; NEVER sent to the model alongside the close-up.
/// - `image`: High-detail close-up crop inline data URL sent to the model.
/// - `region`: Exact `0.0..=1000.0` [`CropRegion`] represented by `image`.
/// - `bounds`: Optional logical/physical [`DisplayBounds`] for sub-pixel rounding checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoomShot {
    pub frame: String,
    pub image: String,
    pub region: CropRegion,
    pub bounds: Option<DisplayBounds>,
}

/// Read snapshot returned by [`ZoomView::read`] and [`AsyncZoomView::read`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewSnapshot {
    /// Inline image data URL (`close-up` during zoom, `full-screen` otherwise).
    pub image: String,
    /// Coordinate-space transition prompt (`""`, [`DETAIL_PROMPT`], [`FULL_PROMPT`], or [`OUTDATED_PROMPT`]).
    pub prompt: String,
    /// Full-screen control hints (always `""` when viewing a close-up so coordinate spaces never mix).
    pub hint: String,
}

/// Result of resolving a model's `steps` batch through [`ZoomView::resolve`].
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedBatch {
    /// Validated close-up inspection request; pass [`ZoomBox`] into the next `view.read(..., Some(box))`.
    Zoom(ZoomBox),
    /// Validated (and, if on a close-up, back-projected) executable desktop steps.
    Steps(Vec<ModelStep>),
}

/// Validates a strongly-typed [`ZoomBox`] against OpenSky's `validRegion` constraints:
/// `x >= 0`, `y >= 0`, `10 <= w <= 500`, `10 <= h <= 500`, `x + w <= 1000`, `y + h <= 1000`.
#[inline]
pub fn valid_region(region: &ZoomBox) -> bool {
    let x = i64::from(region.x);
    let y = i64::from(region.y);
    let w = i64::from(region.w);
    let h = i64::from(region.h);
    x >= 0
        && y >= 0
        && (i64::from(MIN_ZOOM_SPAN)..=i64::from(MAX_ZOOM_SPAN)).contains(&w)
        && (i64::from(MIN_ZOOM_SPAN)..=i64::from(MAX_ZOOM_SPAN)).contains(&h)
        && x + w <= i64::from(NORM_AXIS_MAX)
        && y + h <= i64::from(NORM_AXIS_MAX)
}

#[inline]
fn is_safe_integer_f64(n: f64) -> bool {
    n.is_finite() && n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0
}

/// Validates floating-point `(x, y, w, h)` values against `validRegion`, rejecting `NaN`, `Infinity`,
/// fractional values (such as `1.5`), and out-of-range dimensions.
#[inline]
pub fn valid_region_f64(x: f64, y: f64, w: f64, h: f64) -> bool {
    if ![x, y, w, h].into_iter().all(is_safe_integer_f64) {
        return false;
    }
    valid_region(&ZoomBox {
        x: x as i32,
        y: y as i32,
        w: w as i32,
        h: h as i32,
    })
}

/// Validates an untyped JSON object against `validRegion`, rejecting `null`, stringified numbers
/// (e.g. `"1"`), fractional numbers (`1.5`), missing fields, and out-of-bounds rectangles.
pub fn valid_region_json(value: &Value) -> bool {
    parse_zoom_box_json(value).is_some()
}

fn parse_zoom_box_json(value: &Value) -> Option<ZoomBox> {
    let obj = value.as_object()?;
    let read_int = |key: &str| -> Option<i32> {
        let num = obj.get(key)?.as_f64()?;
        if !is_safe_integer_f64(num) {
            return None;
        }
        if num < f64::from(i32::MIN) || num > f64::from(i32::MAX) {
            return None;
        }
        Some(num as i32)
    };
    let candidate = ZoomBox {
        x: read_int("x")?,
        y: read_int("y")?,
        w: read_int("w")?,
        h: read_int("h")?,
    };
    valid_region(&candidate).then_some(candidate)
}

/// Builds the `desktop` function-calling JSON schema (`desktopTool` in `zoom.js` / `modelTool` in
/// `commands.js`), conditionally enabling `"zoom"` + [`ZOOM_INSTRUCTIONS`] and `"click_control"` + `ref`.
pub fn desktop_tool_schema(supports_zoom: bool, supports_control_refs: bool) -> Value {
    let mut actions: Vec<&str> = vec![
        "open",
        "move",
        "click",
        "double_click",
        "right_click",
        "scroll",
        "press",
        "type",
        "label",
        "box",
        "line",
        "copy_region",
        "record",
        "wait",
    ];
    if supports_zoom {
        actions.push("zoom");
    }
    if supports_control_refs {
        actions.push("click_control");
    }

    let description = if supports_zoom {
        format!("{BASE_DESKTOP_TOOL_DESCRIPTION}{ZOOM_INSTRUCTIONS}")
    } else {
        BASE_DESKTOP_TOOL_DESCRIPTION.to_string()
    };

    let number_prop = serde_json::json!({ "type": "number", "minimum": 0, "maximum": 1000 });
    let mut item_props = Map::new();
    item_props.insert(
        "action".into(),
        serde_json::json!({ "type": "string", "enum": actions }),
    );
    item_props.insert("x".into(), number_prop.clone());
    item_props.insert("y".into(), number_prop.clone());
    item_props.insert("w".into(), number_prop.clone());
    item_props.insert("h".into(), number_prop);
    item_props.insert(
        "text".into(),
        serde_json::json!({
            "type": "string",
            "description": "Literal typing, label, shortcut or app name"
        }),
    );
    item_props.insert(
        "dy".into(),
        serde_json::json!({
            "type": "integer",
            "minimum": -MAX_SCROLL_DELTA,
            "maximum": MAX_SCROLL_DELTA,
            "description": "Scroll by an integer from -3000 to 3000. Positive scrolls down. In a small list, use less than its height so nothing is skipped."
        }),
    );
    item_props.insert(
        "seconds".into(),
        serde_json::json!({
            "type": "number",
            "description": "Recording length, 1\u{2013}15 seconds"
        }),
    );
    item_props.insert(
        "effect".into(),
        serde_json::json!({
            "type": "string",
            "enum": ["none", "pay", "delete", "run", "send", "move", "agree"]
        }),
    );
    if supports_control_refs {
        item_props.insert(
            "ref".into(),
            serde_json::json!({
                "type": "string",
                "description": "Only for click_control. Copy the exact ref from the latest full view. Use that step alone with effect and no coordinates."
            }),
        );
    }

    serde_json::json!({
        "type": "function",
        "name": "desktop",
        "description": description,
        "parameters": {
            "type": "object",
            "required": ["steps"],
            "properties": {
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_STEPS_PER_BATCH,
                    "items": {
                        "type": "object",
                        "required": ["action", "effect"],
                        "properties": Value::Object(item_props)
                    }
                }
            }
        }
    })
}

/// Validates an inline base64 PNG or JPEG data URL (`inline(image)` in `zoom.js`):
/// must match `^data:image/(?:jpeg|png);base64,[a-zA-Z0-9+/]+={0,2}$` with base64 payload length
/// divisible by 4.
pub fn is_valid_inline_image(image: &str) -> bool {
    let payload = match image
        .strip_prefix("data:image/jpeg;base64,")
        .or_else(|| image.strip_prefix("data:image/png;base64,"))
    {
        Some(rest) => rest.as_bytes(),
        None => return false,
    };
    if payload.is_empty() || payload.len() % 4 != 0 {
        return false;
    }
    let pad_count = payload.iter().rev().take_while(|&&b| b == b'=').count();
    if pad_count > 2 {
        return false;
    }
    let body = &payload[..payload.len() - pad_count];
    !body.is_empty()
        && body
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

fn encode_base64_into(bytes: &[u8], out: &mut Vec<u8>) {
    let (chunks, remainder) = bytes.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.extend_from_slice(&[
            BASE64_ALPHABET[((n >> 18) & 0x3F) as usize],
            BASE64_ALPHABET[((n >> 12) & 0x3F) as usize],
            BASE64_ALPHABET[((n >> 6) & 0x3F) as usize],
            BASE64_ALPHABET[(n & 0x3F) as usize],
        ]);
    }
    match remainder {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out.extend_from_slice(&[
                BASE64_ALPHABET[((n >> 18) & 0x3F) as usize],
                BASE64_ALPHABET[((n >> 12) & 0x3F) as usize],
                b'=',
                b'=',
            ]);
        }
        [b0, b1] => {
            let n = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);
            out.extend_from_slice(&[
                BASE64_ALPHABET[((n >> 18) & 0x3F) as usize],
                BASE64_ALPHABET[((n >> 12) & 0x3F) as usize],
                BASE64_ALPHABET[((n >> 6) & 0x3F) as usize],
                b'=',
            ]);
        }
        _ => {}
    }
}

/// Encodes raw bytes as standard RFC-4648 base64 with `=` padding.
pub fn encode_base64(bytes: &[u8]) -> String {
    let out_len = bytes.len().div_ceil(3) * 4;
    let mut out = Vec::with_capacity(out_len);
    encode_base64_into(bytes, &mut out);
    // SAFETY of UTF-8 invariant via safe check: every byte in `out` is ASCII from BASE64_ALPHABET or `=`.
    String::from_utf8(out).unwrap_or_default()
}

/// Formats raw JPEG bytes as an inline `data:image/jpeg;base64,...` data URL.
pub fn encode_jpeg_data_url(jpeg_bytes: &[u8]) -> Result<String, ZoomError> {
    if jpeg_bytes.is_empty() {
        return Err(ZoomError::MissingScreenImage);
    }
    const PREFIX: &[u8] = b"data:image/jpeg;base64,";
    let mut out = Vec::with_capacity(PREFIX.len() + jpeg_bytes.len().div_ceil(3) * 4);
    out.extend_from_slice(PREFIX);
    encode_base64_into(jpeg_bytes, &mut out);
    Ok(String::from_utf8(out).unwrap_or_default())
}

/// Formats raw PNG bytes as an inline `data:image/png;base64,...` data URL.
pub fn encode_png_data_url(png_bytes: &[u8]) -> Result<String, ZoomError> {
    if png_bytes.is_empty() {
        return Err(ZoomError::MissingScreenImage);
    }
    const PREFIX: &[u8] = b"data:image/png;base64,";
    let mut out = Vec::with_capacity(PREFIX.len() + png_bytes.len().div_ceil(3) * 4);
    out.extend_from_slice(PREFIX);
    encode_base64_into(png_bytes, &mut out);
    Ok(String::from_utf8(out).unwrap_or_default())
}

/// Verifies that the actual cropped [`CropRegion`] aligns with the requested [`ZoomBox`] (`matchesCrop`
/// in `zoom.js`).
///
/// Both crop edges round inwards (`ceil` on leading edge, `floor` on trailing edge), each by strictly
/// less than one pixel (`1000.0 / length` normalized units, or `2.0` when `bounds` is unknown).
/// Leading and trailing edges are tested separately because their combined error can approach 2 px.
pub fn matches_crop(
    zoom_box: &ZoomBox,
    region: &CropRegion,
    bounds: Option<DisplayBounds>,
) -> bool {
    let axes = [
        (
            f64::from(zoom_box.x),
            f64::from(zoom_box.w),
            region.x,
            region.w,
            bounds.map(|b| b.width),
        ),
        (
            f64::from(zoom_box.y),
            f64::from(zoom_box.h),
            region.y,
            region.h,
            bounds.map(|b| b.height),
        ),
    ];

    axes.into_iter()
        .all(|(box_start, box_size, edge, span, length)| {
            if length == Some(0) {
                return false;
            }
            if !edge.is_finite() || !span.is_finite() || span <= 0.0 {
                return false;
            }
            let tolerance = match length {
                Some(len) => NORM_AXIS_MAX_F64 / f64::from(len),
                None => 2.0,
            };
            let leading = edge - box_start;
            let trailing = (box_start + box_size) - (edge + span);
            leading >= -CROP_EPSILON
                && leading < tolerance + CROP_EPSILON
                && trailing >= -CROP_EPSILON
                && trailing < tolerance + CROP_EPSILON
        })
}

/// Checks whether a back-projected full-screen normalized coordinate `value` lies strictly inside
/// `[start, start + size)`, including after the desktop input driver rounds to a logical pixel on
/// a scaled / high-DPI display (`inside` in `zoom.js`).
pub fn inside_crop_axis(value: f64, start: f64, size: f64, length: Option<u32>) -> bool {
    if !value.is_finite() || !start.is_finite() || !size.is_finite() || size <= 0.0 {
        return false;
    }
    let Some(len) = length else {
        return value >= start - CROP_EPSILON && value < start + size;
    };
    if len == 0 {
        return false;
    }
    let len_f = f64::from(len);
    let pixel = js_math_round((value * len_f) / NORM_AXIS_MAX_F64);
    pixel >= (start * len_f) / NORM_AXIS_MAX_F64 - CROP_EPSILON
        && pixel < ((start + size) * len_f) / NORM_AXIS_MAX_F64 - CROP_EPSILON
}

/// Projects a single model step from close-up `0..=1000` coordinates back onto full-screen
/// `0.0..=1000.0` fractional coordinates (`translate` in `zoom.js`).
///
/// - `"wait"` is returned unchanged (restoring the full-screen view on the subsequent `read`).
/// - `"box"` and `"line"` annotations scale `(x, y, w, h)` and clamp `(w, h)` to `1000.0 - point.{x,y}`.
/// - `"move"`, `"click"`, `"double_click"`, `"right_click"`, and `"label"` require finite `(x, y)`
///   whose back-projected position passes [`inside_crop_axis`] on both axes.
/// - All other actions (`type`, `press`, `scroll`, `open`, `copy_region`, `record`, etc.) fail with
///   [`ZoomError::UnsupportedAction`].
pub fn translate_step(
    step: &ModelStep,
    crop: &CropRegion,
    bounds: Option<DisplayBounds>,
) -> Result<ModelStep, ZoomError> {
    if step.action == "wait" {
        return Ok(step.clone());
    }
    let is_mark = matches!(step.action.as_str(), "box" | "line");
    let is_point = matches!(
        step.action.as_str(),
        "move" | "click" | "double_click" | "right_click" | "label"
    );
    if !is_mark && !is_point {
        return Err(ZoomError::UnsupportedAction);
    }

    let (Some(sx), Some(sy)) = (step.x, step.y) else {
        return Err(ZoomError::InvalidBoundaryPosition);
    };
    if !sx.is_finite() || !sy.is_finite() {
        return Err(ZoomError::InvalidBoundaryPosition);
    }

    let px = crop.x + (sx * crop.w) / NORM_AXIS_MAX_F64;
    let py = crop.y + (sy * crop.h) / NORM_AXIS_MAX_F64;

    let mut out = step.clone();
    out.x = Some(px);
    out.y = Some(py);

    if is_mark {
        let (Some(sw), Some(sh)) = (step.w, step.h) else {
            return Err(ZoomError::InvalidBoundaryPosition);
        };
        if !sw.is_finite() || !sh.is_finite() {
            return Err(ZoomError::InvalidBoundaryPosition);
        }
        out.w = Some(((sw * crop.w) / NORM_AXIS_MAX_F64).min(NORM_AXIS_MAX_F64 - px));
        out.h = Some(((sh * crop.h) / NORM_AXIS_MAX_F64).min(NORM_AXIS_MAX_F64 - py));
    } else if !inside_crop_axis(px, crop.x, crop.w, bounds.map(|b| b.width))
        || !inside_crop_axis(py, crop.y, crop.h, bounds.map(|b| b.height))
    {
        return Err(ZoomError::InvalidBoundaryPosition);
    }

    Ok(out)
}

/// Projects a `0.0..=1000.0` close-up point `(sub_x, sub_y)` back onto full-screen `0.0..=1000.0`
/// fractional coordinates while enforcing [`inside_crop_axis`].
pub fn back_project_norm1000_point(
    sub_x: f64,
    sub_y: f64,
    crop: &CropRegion,
    bounds: Option<DisplayBounds>,
) -> Result<(f64, f64), ZoomError> {
    if !sub_x.is_finite()
        || !sub_y.is_finite()
        || !(0.0..=NORM_AXIS_MAX_F64).contains(&sub_x)
        || !(0.0..=NORM_AXIS_MAX_F64).contains(&sub_y)
    {
        return Err(ZoomError::InvalidBoundaryPosition);
    }
    let full_x = crop.x + (sub_x * crop.w) / NORM_AXIS_MAX_F64;
    let full_y = crop.y + (sub_y * crop.h) / NORM_AXIS_MAX_F64;
    if !inside_crop_axis(full_x, crop.x, crop.w, bounds.map(|b| b.width))
        || !inside_crop_axis(full_y, crop.y, crop.h, bounds.map(|b| b.height))
    {
        return Err(ZoomError::InvalidBoundaryPosition);
    }
    Ok((full_x, full_y))
}

/// Projects a `0.0..=1000.0` close-up annotation rectangle `(sub_x, sub_y, sub_w, sub_h)` back onto
/// full-screen `0.0..=1000.0` coordinates, clamping `(w, h)` to `[0, 1000]` just like `"box"`/`"line"`.
pub fn back_project_norm1000_rect(
    sub_x: f64,
    sub_y: f64,
    sub_w: f64,
    sub_h: f64,
    crop: &CropRegion,
) -> Result<CropRegion, ZoomError> {
    if ![sub_x, sub_y, sub_w, sub_h].into_iter().all(f64::is_finite)
        || !(0.0..=NORM_AXIS_MAX_F64).contains(&sub_x)
        || !(0.0..=NORM_AXIS_MAX_F64).contains(&sub_y)
        || sub_w <= 0.0
        || sub_h <= 0.0
        || sub_x + sub_w > NORM_AXIS_MAX_F64
        || sub_y + sub_h > NORM_AXIS_MAX_F64
    {
        return Err(ZoomError::InvalidCropRegion);
    }
    let full_x = crop.x + (sub_x * crop.w) / NORM_AXIS_MAX_F64;
    let full_y = crop.y + (sub_y * crop.h) / NORM_AXIS_MAX_F64;
    let full_w = ((sub_w * crop.w) / NORM_AXIS_MAX_F64).min(NORM_AXIS_MAX_F64 - full_x);
    let full_h = ((sub_h * crop.h) / NORM_AXIS_MAX_F64).min(NORM_AXIS_MAX_F64 - full_y);
    if full_w <= 0.0 || full_h <= 0.0 {
        return Err(ZoomError::InvalidCropRegion);
    }
    Ok(CropRegion {
        x: full_x,
        y: full_y,
        w: full_w,
        h: full_h,
    })
}

/// Projects a `0.0..=1000.0` close-up point directly to virtual-desktop physical pixel coordinates
/// `(px, py)` with single-round precision (`origin + round(full_norm * length / 1000)`), refusing
/// points whose rounded pixel lands outside the inspected crop.
pub fn back_project_to_desktop_pixels(
    sub_x: f64,
    sub_y: f64,
    crop: &CropRegion,
    desktop_origin: [i32; 2],
    bounds: DisplayBounds,
) -> Result<(i32, i32), ZoomError> {
    if !bounds.is_valid() {
        return Err(ZoomError::InvalidBoundaryPosition);
    }
    let (full_x, full_y) = back_project_norm1000_point(sub_x, sub_y, crop, Some(bounds))?;
    let rel_px = js_math_round((full_x * f64::from(bounds.width)) / NORM_AXIS_MAX_F64) as i64;
    let rel_py = js_math_round((full_y * f64::from(bounds.height)) / NORM_AXIS_MAX_F64) as i64;
    let px = i64::from(desktop_origin[0]).saturating_add(rel_px);
    let py = i64::from(desktop_origin[1]).saturating_add(rel_py);
    Ok((
        px.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        py.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    ))
}

/// Back-projects a [`skystrike_core::ActionCommand`] authored in close-up `0..=1000` coordinates
/// (`CoordinateSpace::Norm1000`) or close-up pixel coordinates (`CoordinateSpace::Pixels` relative to
/// `cropped_pixel_size`) onto physical desktop pixels (`[origin_x, origin_y] + bounds`).
///
/// Enforces OpenSky's close-up action policy:
/// - Nested `ActionCommand::Zoom` -> [`ZoomError::InvalidCloseup`]`(`[`WrongCloseupKind::Nested`]`)`.
/// - `Click`, `DoubleClick`, `RightClick`, and `Move` -> back-projected with single driver rounding.
/// - `Wait`, `Say`, `AskUser`, and `Done` -> returned unchanged.
/// - All other mutating/non-point commands -> [`ZoomError::UnsupportedAction`].
pub fn back_project_action_command(
    cmd: &ActionCommand,
    crop: &CropRegion,
    desktop_origin: [i32; 2],
    bounds: DisplayBounds,
    input_space: CoordinateSpace,
    cropped_pixel_size: Option<(u32, u32)>,
) -> Result<ActionCommand, ZoomError> {
    if !bounds.is_valid() {
        return Err(ZoomError::InvalidBoundaryPosition);
    }

    let to_sub_norm = |raw_x: i32, raw_y: i32| -> Result<(f64, f64), ZoomError> {
        match input_space {
            CoordinateSpace::Norm1000 => Ok((f64::from(raw_x), f64::from(raw_y))),
            CoordinateSpace::Pixels => {
                let (cw, ch) = cropped_pixel_size.ok_or(ZoomError::InvalidBoundaryPosition)?;
                if cw == 0 || ch == 0 || raw_x < 0 || raw_y < 0 {
                    return Err(ZoomError::InvalidBoundaryPosition);
                }
                let sx = (f64::from(raw_x) * NORM_AXIS_MAX_F64) / f64::from(cw);
                let sy = (f64::from(raw_y) * NORM_AXIS_MAX_F64) / f64::from(ch);
                Ok((sx, sy))
            }
        }
    };

    match cmd {
        ActionCommand::Zoom { .. } => Err(ZoomError::InvalidCloseup(WrongCloseupKind::Nested)),
        ActionCommand::Click {
            x,
            y,
            button,
            count,
        } => {
            let (sx, sy) = to_sub_norm(*x, *y)?;
            let (px, py) = back_project_to_desktop_pixels(sx, sy, crop, desktop_origin, bounds)?;
            Ok(ActionCommand::Click {
                x: px,
                y: py,
                button: *button,
                count: *count,
            })
        }
        ActionCommand::DoubleClick { x, y } => {
            let (sx, sy) = to_sub_norm(*x, *y)?;
            let (px, py) = back_project_to_desktop_pixels(sx, sy, crop, desktop_origin, bounds)?;
            Ok(ActionCommand::DoubleClick { x: px, y: py })
        }
        ActionCommand::RightClick { x, y } => {
            let (sx, sy) = to_sub_norm(*x, *y)?;
            let (px, py) = back_project_to_desktop_pixels(sx, sy, crop, desktop_origin, bounds)?;
            Ok(ActionCommand::RightClick { x: px, y: py })
        }
        ActionCommand::Move { x, y } => {
            let (sx, sy) = to_sub_norm(*x, *y)?;
            let (px, py) = back_project_to_desktop_pixels(sx, sy, crop, desktop_origin, bounds)?;
            Ok(ActionCommand::Move { x: px, y: py })
        }
        ActionCommand::Wait { .. }
        | ActionCommand::Say { .. }
        | ActionCommand::AskUser { .. }
        | ActionCommand::Done { .. } => Ok(cmd.clone()),
        _ => Err(ZoomError::UnsupportedAction),
    }
}

/// Computes the index of the first click step that follows an earlier desktop-mutating step
/// (`nextLook` in `commands.js`), because a click after a screen change requires a fresh screenshot.
pub fn next_look_index(steps: &[ModelStep]) -> usize {
    let mut changes = false;
    for (idx, step) in steps.iter().enumerate() {
        if changes && step.action.contains("click") {
            return idx;
        }
        changes |= step.mutates();
    }
    steps.len()
}

/// Validates a control reference ID against OpenSky's `^c[0-9a-f]{12}-[1-9][0-9]?$` format.
pub fn is_valid_control_ref(ref_id: &str) -> bool {
    let bytes = ref_id.as_bytes();
    if bytes.len() < 15 || bytes.len() > 16 || bytes[0] != b'c' || bytes[13] != b'-' {
        return false;
    }
    if !bytes[1..13]
        .iter()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
    {
        return false;
    }
    let suffix = &bytes[14..];
    (b'1'..=b'9').contains(&suffix[0]) && (suffix.len() == 1 || suffix[1].is_ascii_digit())
}

fn extract_reference_step(steps: &[ModelStep]) -> Result<Option<&ModelStep>, ZoomError> {
    if !steps.iter().any(ModelStep::uses_reference) {
        return Ok(None);
    }
    let [step] = steps else {
        return Err(ZoomError::UnsupportedAction);
    };
    let valid_only_fields = step.x.is_none()
        && step.y.is_none()
        && step.w.is_none()
        && step.h.is_none()
        && step.text.is_none()
        && step.dy.is_none()
        && step.seconds.is_none()
        && step.extra.is_empty();
    let Some(ref_id) = step.ref_id.as_deref() else {
        return Err(ZoomError::UnsupportedAction);
    };
    if step.action != "click_control"
        || !valid_only_fields
        || step.effect.is_none()
        || !is_valid_control_ref(ref_id)
    {
        return Err(ZoomError::UnsupportedAction);
    }
    Ok(Some(step))
}

/// Validates a batch of executable desktop steps (`validate` in `commands.js`).
///
/// Note that `"zoom"` is intentionally rejected here (`Unsupported action`) because `"zoom"` is a
/// view-layer inspection handled exclusively by [`ZoomView::resolve`] and never reaches the executor.
pub fn validate_steps(steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
    if steps.is_empty() || steps.len() > MAX_STEPS_PER_BATCH {
        return Err(ZoomError::InvalidPlan {
            message: format!("Expected 1\u{2013}{MAX_STEPS_PER_BATCH} actions"),
            hint: None,
        });
    }

    for step in steps {
        if step.uses_reference() {
            return Err(ZoomError::UnsupportedAction);
        }
        let a = step.action.as_str();
        if !matches!(
            a,
            "open"
                | "move"
                | "click"
                | "double_click"
                | "right_click"
                | "scroll"
                | "press"
                | "type"
                | "label"
                | "box"
                | "line"
                | "copy_region"
                | "record"
                | "wait"
        ) {
            return Err(ZoomError::InvalidPlan {
                message: "Unsupported action".into(),
                hint: Some(UNSUPPORTED_ACTION_HINT.into()),
            });
        }
        if matches!(a, "open" | "type" | "press" | "label") {
            let valid_text = step
                .text
                .as_deref()
                .is_some_and(|t| !t.is_empty() && t.encode_utf16().count() <= MAX_STEP_TEXT_LEN);
            if !valid_text {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid text".into(),
                    hint: Some(INVALID_TEXT_HINT.into()),
                });
            }
        }
        if a == "scroll"
            && !step
                .dy
                .is_some_and(|dy| (-MAX_SCROLL_DELTA..=MAX_SCROLL_DELTA).contains(&dy))
        {
            return Err(ZoomError::InvalidPlan {
                message: "Invalid scroll amount".into(),
                hint: Some(INVALID_SCROLL_HINT.into()),
            });
        }
        if a == "record"
            && !step
                .seconds
                .is_some_and(|s| (MIN_RECORD_SECONDS..=MAX_RECORD_SECONDS).contains(&s))
        {
            return Err(ZoomError::InvalidPlan {
                message: "Record 1\u{2013}15 seconds".into(),
                hint: Some(INVALID_RECORD_HINT.into()),
            });
        }
        if matches!(a, "move" | "label" | "line" | "box" | "copy_region")
            || step.x.is_some()
            || step.y.is_some()
        {
            let valid_xy = match (step.x, step.y) {
                (Some(x), Some(y)) => {
                    x.is_finite()
                        && y.is_finite()
                        && (0.0..=NORM_AXIS_MAX_F64).contains(&x)
                        && (0.0..=NORM_AXIS_MAX_F64).contains(&y)
                }
                _ => false,
            };
            if !valid_xy {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid position".into(),
                    hint: Some(INVALID_POSITION_HINT.into()),
                });
            }
        }
        if matches!(a, "box" | "line" | "copy_region") {
            if a == "copy_region" && (step.w.is_none() || step.h.is_none()) {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid region".into(),
                    hint: Some(INVALID_POSITION_HINT.into()),
                });
            }
            let x = step.x.unwrap_or(-1.0);
            let y = step.y.unwrap_or(-1.0);
            let valid_wh = match (step.w, step.h) {
                (Some(w), Some(h)) => {
                    w.is_finite()
                        && h.is_finite()
                        && w > 0.0
                        && h > 0.0
                        && x + w <= NORM_AXIS_MAX_F64
                        && y + h <= NORM_AXIS_MAX_F64
                }
                _ => false,
            };
            if !valid_wh {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid region".into(),
                    hint: Some(INVALID_REGION_HINT.into()),
                });
            }
        }
    }

    Ok(steps.to_vec())
}

/// Validates model-supplied tool steps (`validateModel` + `modelSteps` in `commands.js`), requiring
/// a valid [`StepEffect`] on every step and rejecting named coordinate-less clicks unless preceded
/// by an explicit `"move"`.
pub fn validate_model_steps(
    steps: &[ModelStep],
    supports_control_refs: bool,
    has_full_screen_binding: bool,
) -> Result<Vec<ModelStep>, ZoomError> {
    if extract_reference_step(steps)?.is_some() {
        if !supports_control_refs || !has_full_screen_binding {
            return Err(ZoomError::UnsupportedAction);
        }
        return Ok(steps.to_vec());
    }

    let checked = validate_steps(steps)?;
    if checked.iter().any(|s| s.effect.is_none()) {
        return Err(ZoomError::InvalidPlan {
            message: "The model sent an invalid response.".into(),
            hint: Some(INVALID_EFFECT_HINT.into()),
        });
    }

    let end = next_look_index(&checked);
    let mut moved = false;
    for step in &checked[..end] {
        let named = step.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        if step.action.contains("click") && step.x.is_none() && named && !moved {
            return Err(ZoomError::InvalidPlan {
                message: "Invalid position".into(),
                hint: Some(INVALID_POSITION_HINT.into()),
            });
        }
        moved |= step.action == "move";
    }

    Ok(checked)
}

fn parse_non_zoom_step_json(value: &Value) -> Result<ModelStep, ZoomError> {
    let Some(obj) = value.as_object() else {
        return Err(ZoomError::InvalidPlan {
            message: "Unsupported action".into(),
            hint: Some(UNSUPPORTED_ACTION_HINT.into()),
        });
    };
    if obj.contains_key("ref") || obj.get("action").and_then(Value::as_str) == Some("click_control")
    {
        let valid_keys = obj
            .keys()
            .all(|k| matches!(k.as_str(), "action" | "ref" | "effect"));
        let Some(action) = obj.get("action").and_then(Value::as_str) else {
            return Err(ZoomError::UnsupportedAction);
        };
        let Some(ref_str) = obj.get("ref").and_then(Value::as_str) else {
            return Err(ZoomError::UnsupportedAction);
        };
        let Some(effect_str) = obj.get("effect").and_then(Value::as_str) else {
            return Err(ZoomError::UnsupportedAction);
        };
        let Some(effect) = StepEffect::parse(effect_str) else {
            return Err(ZoomError::UnsupportedAction);
        };
        if !valid_keys || action != "click_control" || !is_valid_control_ref(ref_str) {
            return Err(ZoomError::UnsupportedAction);
        }
        return Ok(ModelStep {
            action: action.to_string(),
            x: None,
            y: None,
            w: None,
            h: None,
            text: None,
            dy: None,
            seconds: None,
            ref_id: Some(ref_str.to_string()),
            effect: Some(effect),
            extra: Map::new(),
        });
    }

    let action = obj
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| ZoomError::InvalidPlan {
            message: "Unsupported action".into(),
            hint: Some(UNSUPPORTED_ACTION_HINT.into()),
        })?
        .to_string();

    let read_coord = |key: &str| -> Result<Option<f64>, ZoomError> {
        match obj.get(key) {
            None | Some(Value::Null) => {
                if obj.contains_key(key)
                    && matches!(
                        action.as_str(),
                        "move" | "label" | "line" | "box" | "copy_region"
                    )
                {
                    return Ok(Some(f64::NAN));
                }
                Ok(None)
            }
            Some(v) => v.as_f64().map(Some).ok_or_else(|| ZoomError::InvalidPlan {
                message: if matches!(key, "w" | "h") && action != "copy_region" {
                    "Invalid region".into()
                } else {
                    "Invalid position".into()
                },
                hint: Some(
                    if matches!(key, "w" | "h") && action != "copy_region" {
                        INVALID_REGION_HINT
                    } else {
                        INVALID_POSITION_HINT
                    }
                    .into(),
                ),
            }),
        }
    };

    let x = read_coord("x")?;
    let y = read_coord("y")?;
    let w = read_coord("w")?;
    let h = read_coord("h")?;

    let text = match obj.get("text") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_str() {
            Some(s) => Some(s.to_string()),
            None => {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid text".into(),
                    hint: Some(INVALID_TEXT_HINT.into()),
                });
            }
        },
    };

    let dy = match obj.get("dy") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let Some(n) = v.as_f64().filter(|n| is_safe_integer_f64(*n)) else {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid scroll amount".into(),
                    hint: Some(INVALID_SCROLL_HINT.into()),
                });
            };
            let n_i32 = if n < f64::from(i32::MIN) || n > f64::from(i32::MAX) {
                return Err(ZoomError::InvalidPlan {
                    message: "Invalid scroll amount".into(),
                    hint: Some(INVALID_SCROLL_HINT.into()),
                });
            } else {
                n as i32
            };
            Some(n_i32)
        }
    };

    let seconds = match obj.get("seconds") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let Some(n) = v.as_f64().filter(|n| is_safe_integer_f64(*n)) else {
                return Err(ZoomError::InvalidPlan {
                    message: "Record 1\u{2013}15 seconds".into(),
                    hint: Some(INVALID_RECORD_HINT.into()),
                });
            };
            let n_i32 = if n < f64::from(i32::MIN) || n > f64::from(i32::MAX) {
                return Err(ZoomError::InvalidPlan {
                    message: "Record 1\u{2013}15 seconds".into(),
                    hint: Some(INVALID_RECORD_HINT.into()),
                });
            } else {
                n as i32
            };
            Some(n_i32)
        }
    };

    // Preserve unknown/missing effect as `None` so `validate_steps` runs first and then
    // `validate_model_steps` raises `InvalidEffect` in the exact same order as `commands.js`.
    let effect = obj
        .get("effect")
        .and_then(Value::as_str)
        .and_then(StepEffect::parse);

    let mut extra = Map::new();
    for (k, v) in obj {
        if !matches!(
            k.as_str(),
            "action" | "x" | "y" | "w" | "h" | "text" | "dy" | "seconds" | "ref" | "effect"
        ) {
            extra.insert(k.clone(), v.clone());
        }
    }

    Ok(ModelStep {
        action,
        x,
        y,
        w,
        h,
        text,
        dy,
        seconds,
        ref_id: None,
        effect,
        extra,
    })
}

/// One-use bound frame execution handle produced by [`ZoomClient::bind`] or [`AsyncZoomClient::bind`].
pub trait FrameBinding {
    /// Output returned when steps are dispatched against the bound screen observation.
    type Output;

    /// Maps control-reference steps (`click_control`) to concrete coordinate steps for repeat
    /// comparison without consuming the binding (`run.forComparison` in `guard.js`).
    fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
        Ok(steps.to_vec())
    }

    /// Returns `true` if the most recent `execute` call ended before any mutating input was sent
    /// (`run.unsent` in `guard.js`).
    fn unsent(&self) -> bool {
        false
    }

    /// Dispatches `steps` against this single-use screen observation.
    fn execute(&mut self, steps: &[ModelStep]) -> Result<Self::Output, ZoomError>;
}

impl<F, O> FrameBinding for F
where
    F: FnMut(&[ModelStep]) -> Result<O, ZoomError>,
{
    type Output = O;

    fn execute(&mut self, steps: &[ModelStep]) -> Result<Self::Output, ZoomError> {
        (self)(steps)
    }
}

/// Synchronous desktop capture, observation, and actuator driver backing [`ZoomView`].
pub trait ZoomClient {
    /// Single-use bound frame runner type.
    type Binding: FrameBinding<Output = Self::ActOutput>;
    /// Return value of [`ZoomView::act`].
    type ActOutput;

    /// Whether this client supports close-up `zoom` inspection (`typeof client.zoom === "function"`).
    fn supports_zoom(&self) -> bool {
        true
    }

    /// Whether this client requires explicit one-use frame bindings (`typeof client.bind === "function"`).
    fn uses_binding(&self) -> bool {
        true
    }

    /// Whether this client supports `click_control` UIA references (`supportsReferences(client)`).
    fn supports_control_refs(&self) -> bool {
        false
    }

    /// Captures a full-screen inline `data:image/(jpeg|png);base64,...` frame.
    fn frame(&mut self) -> Result<String, ZoomError>;

    /// Captures a close-up [`ZoomShot`] from `zoom_box`, consuming the `bound` full-screen observation.
    fn zoom(
        &mut self,
        zoom_box: ZoomBox,
        source_frame: &str,
        bound: Option<Self::Binding>,
    ) -> Result<ZoomShot, ZoomError>;

    /// Observes UIA / accessibility hints for `frame`. `share_hints` is `false` on close-ups so
    /// full-screen coordinate hints never leak into a close-up prompt.
    fn observe(&mut self, _frame: &str, _share_hints: bool) -> Result<Option<String>, ZoomError> {
        Ok(None)
    }

    /// Creates a single-use [`FrameBinding`] bound to `frame`. Returning `Ok(None)` aborts with
    /// [`ZoomError::TargetChanged`] (`"Paused · The target changed. Ask again."`).
    fn bind(&mut self, frame: &str) -> Result<Option<Self::Binding>, ZoomError>;
}

/// Synchronous close-up `View` state machine ported 1-for-1 from OpenSky `zoom.js`.
pub struct ZoomView<C: ZoomClient> {
    client: C,
    count: usize,
    region: Option<CropRegion>,
    source: Option<String>,
    bounds: Option<DisplayBounds>,
    run: Option<C::Binding>,
    last: Option<C::Binding>,
}

impl<C: ZoomClient> ZoomView<C> {
    /// Creates a new [`ZoomView`] wrapping `client` with `0` close-ups consumed.
    pub fn new(client: C) -> Self {
        Self {
            client,
            count: 0,
            region: None,
            source: None,
            bounds: None,
            run: None,
            last: None,
        }
    }

    /// Shared reference to the underlying [`ZoomClient`].
    pub fn client(&self) -> &C {
        &self.client
    }

    /// Mutable reference to the underlying [`ZoomClient`].
    pub fn client_mut(&mut self) -> &mut C {
        &mut self.client
    }

    /// Consumes this view and returns the underlying [`ZoomClient`].
    pub fn into_client(self) -> C {
        self.client
    }

    /// Number of close-ups consumed so far in this request (`0..=3`).
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Currently active close-up [`CropRegion`], or `None` when viewing the full screen.
    pub const fn region(&self) -> Option<CropRegion> {
        self.region
    }

    /// Currently active display [`DisplayBounds`] for the close-up, if reported by the driver.
    pub const fn bounds(&self) -> Option<DisplayBounds> {
        self.bounds
    }

    /// Generates the `desktop` tool JSON schema configured for this client's capabilities.
    pub fn desktop_tool(&self) -> Value {
        desktop_tool_schema(
            self.client.supports_zoom(),
            self.client.supports_control_refs() && self.client.uses_binding(),
        )
    }

    /// Whether the most recently dispatched `act` batch ended before any mutating step was sent.
    pub fn unsent(&self) -> bool {
        self.last.as_ref().is_some_and(FrameBinding::unsent)
    }

    /// Normalizes `steps` for repeat-detection comparison via the active binding (`forComparison`).
    pub fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
        match &self.run {
            Some(bound) => bound.for_comparison(steps),
            None => Ok(steps.to_vec()),
        }
    }

    /// Reads the next full-screen frame (`zoom_box == None`) or close-up crop (`zoom_box == Some(box)`).
    ///
    /// Drops the previous single-use binding and cached source image *before* requesting any new
    /// image. If `is_current()` returns `false` at any checkpoint, discards pending state and
    /// returns `Ok(None)`.
    pub fn read(
        &mut self,
        mut is_current: impl FnMut() -> bool,
        mut zoom_box: Option<ZoomBox>,
    ) -> Result<Option<ViewSnapshot>, ZoomError> {
        let bound = self.run.take();
        self.bounds = None;
        let source = self.source.take();
        if !is_current() {
            return Ok(None);
        }

        let mut outdated = false;
        let mut shot_opt: Option<ZoomShot> = None;

        if let Some(requested_box) = zoom_box {
            if !self.client.supports_zoom() {
                return Err(ZoomError::MissingScreenImage);
            }
            let Some(ref src) = source else {
                return Err(ZoomError::MissingScreenImage);
            };
            if !is_valid_inline_image(src) {
                return Err(ZoomError::MissingScreenImage);
            }
            match self.client.zoom(requested_box, src, bound) {
                Ok(shot) => {
                    shot_opt = Some(shot);
                }
                Err(err) if err.is_outdated() => {
                    outdated = true;
                    zoom_box = None;
                }
                Err(err) => return Err(err),
            }
            if !is_current() {
                return Ok(None);
            }
        }

        let (frame, image, next_region) = if let Some(requested_box) = zoom_box {
            let shot = shot_opt.ok_or(ZoomError::MissingScreenImage)?;
            let src = source.as_deref().unwrap_or("");
            if !is_valid_inline_image(&shot.image)
                || !is_valid_inline_image(&shot.frame)
                || shot.image == shot.frame
                || shot.image == src
            {
                return Err(ZoomError::MissingScreenImage);
            }
            self.bounds = shot.bounds;
            if !matches_crop(&requested_box, &shot.region, self.bounds) {
                return Err(ZoomError::InvalidCropRegion);
            }
            (Some(shot.frame), shot.image, Some(shot.region))
        } else {
            let full_frame = self.client.frame()?;
            if !is_current() {
                return Ok(None);
            }
            if (self.client.uses_binding() && full_frame.is_empty())
                || (self.client.supports_zoom() && !is_valid_inline_image(&full_frame))
            {
                return Err(ZoomError::MissingScreenImage);
            }
            (None, full_frame, None)
        };

        let frame_ref = frame.as_deref().unwrap_or(&image);
        let observed_hint = self.client.observe(frame_ref, zoom_box.is_none())?;
        if !is_current() {
            return Ok(None);
        }

        let Some(next_run) = self.client.bind(frame_ref)? else {
            return Err(ZoomError::TargetChanged);
        };
        self.run = Some(next_run);

        if zoom_box.is_none() && self.client.supports_zoom() {
            self.source = Some(image.clone());
        }

        let prompt = if zoom_box.is_some() {
            DETAIL_PROMPT.to_string()
        } else if outdated {
            OUTDATED_PROMPT.to_string()
        } else if self.region.is_some() {
            FULL_PROMPT.to_string()
        } else {
            String::new()
        };

        self.region = next_region;
        let hint = if zoom_box.is_some() {
            String::new()
        } else {
            observed_hint.unwrap_or_default()
        };

        Ok(Some(ViewSnapshot {
            image,
            prompt,
            hint,
        }))
    }

    /// Resolves a strongly-typed model `batch` either into a [`ResolvedBatch::Zoom`] close-up
    /// request or into validated, full-screen-projected [`ResolvedBatch::Steps`].
    pub fn resolve(&mut self, batch: &[ModelStep]) -> Result<ResolvedBatch, ZoomError> {
        if batch.iter().any(|s| s.action == "zoom") {
            return resolve_zoom_steps(
                batch,
                self.region.is_some(),
                &mut self.count,
                self.source.is_some(),
            );
        }
        resolve_non_zoom_steps(
            batch,
            self.client.supports_control_refs() && self.client.uses_binding(),
            self.region.is_none() && self.run.is_some(),
            self.region,
            self.bounds,
        )
    }

    /// Resolves a raw JSON `steps` array directly from a model tool call argument payload, applying
    /// strict ECMAScript type checks (rejecting stringified numbers, extra properties, `null`, etc.).
    pub fn resolve_json(&mut self, batch: &Value) -> Result<ResolvedBatch, ZoomError> {
        let Some(arr) = batch.as_array() else {
            return Err(ZoomError::InvalidPlan {
                message: format!("Expected 1\u{2013}{MAX_STEPS_PER_BATCH} actions"),
                hint: None,
            });
        };

        if arr
            .iter()
            .any(|s| s.get("action").and_then(Value::as_str) == Some("zoom"))
        {
            return resolve_zoom_json(
                arr,
                self.region.is_some(),
                &mut self.count,
                self.source.is_some(),
            );
        }

        if arr.is_empty() || arr.len() > MAX_STEPS_PER_BATCH {
            return Err(ZoomError::InvalidPlan {
                message: format!("Expected 1\u{2013}{MAX_STEPS_PER_BATCH} actions"),
                hint: None,
            });
        }

        let mut parsed = Vec::with_capacity(arr.len());
        for item in arr {
            parsed.push(parse_non_zoom_step_json(item)?);
        }

        resolve_non_zoom_steps(
            &parsed,
            self.client.supports_control_refs() && self.client.uses_binding(),
            self.region.is_none() && self.run.is_some(),
            self.region,
            self.bounds,
        )
    }

    /// Consumes the single-use bound runner and executes `steps` against the observed frame.
    /// Calling `act` a second time without a fresh `read` fails closed with [`ZoomError::TargetChanged`].
    pub fn act(&mut self, steps: &[ModelStep]) -> Result<C::ActOutput, ZoomError> {
        let mut run = self.run.take().ok_or(ZoomError::TargetChanged)?;
        self.source = None;
        let result = run.execute(steps);
        self.last = Some(run);
        result
    }
}

/// Boxed future alias used by [`AsyncFrameBinding`] and [`AsyncZoomClient`].
pub type BoxZoomFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Asynchronous bound frame runner backing [`AsyncZoomClient`] for `tokio` vision provider loops.
pub trait AsyncFrameBinding: Sized {
    type Output;

    fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
        Ok(steps.to_vec())
    }

    fn unsent(&self) -> bool {
        false
    }

    fn execute<'a>(
        self,
        steps: Vec<ModelStep>,
    ) -> BoxZoomFuture<'a, (Self, Result<Self::Output, ZoomError>)>
    where
        Self: 'a;
}

/// Asynchronous desktop capture, observation, and actuator driver backing [`AsyncZoomView`].
pub trait AsyncZoomClient {
    type Binding: AsyncFrameBinding<Output = Self::ActOutput>;
    type ActOutput;

    fn supports_zoom(&self) -> bool {
        true
    }

    fn uses_binding(&self) -> bool {
        true
    }

    fn supports_control_refs(&self) -> bool {
        false
    }

    fn frame(&self) -> BoxZoomFuture<'_, Result<String, ZoomError>>;

    fn zoom<'a>(
        &'a self,
        zoom_box: ZoomBox,
        source_frame: String,
        bound: Option<Self::Binding>,
    ) -> BoxZoomFuture<'a, Result<ZoomShot, ZoomError>>;

    fn observe<'a>(
        &'a self,
        _frame: String,
        _share_hints: bool,
    ) -> BoxZoomFuture<'a, Result<Option<String>, ZoomError>> {
        Box::pin(std::future::ready(Ok(None)))
    }

    fn bind(&self, frame: &str) -> Result<Option<Self::Binding>, ZoomError>;
}

enum AsyncReadPhase<'a> {
    Start {
        zoom_box: Option<ZoomBox>,
    },
    PollingZoom {
        requested_box: ZoomBox,
        source: String,
        fut: BoxZoomFuture<'a, Result<ZoomShot, ZoomError>>,
    },
    PollingFrame {
        outdated: bool,
        fut: BoxZoomFuture<'a, Result<String, ZoomError>>,
    },
    PollingObserve {
        zoom_box: Option<ZoomBox>,
        outdated: bool,
        frame: Option<String>,
        image: String,
        next_region: Option<CropRegion>,
        fut: BoxZoomFuture<'a, Result<Option<String>, ZoomError>>,
    },
    Finished,
}

/// Future returned by [`AsyncZoomView::read`].
pub struct AsyncReadFuture<'a, C: AsyncZoomClient, F> {
    client: &'a C,
    region: &'a mut Option<CropRegion>,
    source: &'a mut Option<String>,
    bounds: &'a mut Option<DisplayBounds>,
    run: &'a mut Option<C::Binding>,
    is_current: F,
    phase: AsyncReadPhase<'a>,
}

impl<'a, C, F> Future for AsyncReadFuture<'a, C, F>
where
    C: AsyncZoomClient,
    F: FnMut() -> bool + Unpin,
{
    type Output = Result<Option<ViewSnapshot>, ZoomError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        loop {
            match std::mem::replace(&mut this.phase, AsyncReadPhase::Finished) {
                AsyncReadPhase::Start { zoom_box } => {
                    let bound = this.run.take();
                    *this.bounds = None;
                    let prev_source = this.source.take();
                    if !(this.is_current)() {
                        return Poll::Ready(Ok(None));
                    }
                    if let Some(requested_box) = zoom_box {
                        if !this.client.supports_zoom() {
                            return Poll::Ready(Err(ZoomError::MissingScreenImage));
                        }
                        let Some(src) = prev_source else {
                            return Poll::Ready(Err(ZoomError::MissingScreenImage));
                        };
                        if !is_valid_inline_image(&src) {
                            return Poll::Ready(Err(ZoomError::MissingScreenImage));
                        }
                        let fut = this.client.zoom(requested_box, src.clone(), bound);
                        this.phase = AsyncReadPhase::PollingZoom {
                            requested_box,
                            source: src,
                            fut,
                        };
                    } else {
                        let fut = this.client.frame();
                        this.phase = AsyncReadPhase::PollingFrame {
                            outdated: false,
                            fut,
                        };
                    }
                }
                AsyncReadPhase::PollingZoom {
                    requested_box,
                    source,
                    mut fut,
                } => match fut.as_mut().poll(cx) {
                    Poll::Pending => {
                        this.phase = AsyncReadPhase::PollingZoom {
                            requested_box,
                            source,
                            fut,
                        };
                        return Poll::Pending;
                    }
                    Poll::Ready(Ok(shot)) => {
                        if !(this.is_current)() {
                            return Poll::Ready(Ok(None));
                        }
                        if !is_valid_inline_image(&shot.image)
                            || !is_valid_inline_image(&shot.frame)
                            || shot.image == shot.frame
                            || shot.image == source
                        {
                            return Poll::Ready(Err(ZoomError::MissingScreenImage));
                        }
                        *this.bounds = shot.bounds;
                        if !matches_crop(&requested_box, &shot.region, *this.bounds) {
                            return Poll::Ready(Err(ZoomError::InvalidCropRegion));
                        }
                        let obs_fut = this.client.observe(shot.frame.clone(), false);
                        this.phase = AsyncReadPhase::PollingObserve {
                            zoom_box: Some(requested_box),
                            outdated: false,
                            frame: Some(shot.frame),
                            image: shot.image,
                            next_region: Some(shot.region),
                            fut: obs_fut,
                        };
                    }
                    Poll::Ready(Err(err)) if err.is_outdated() => {
                        if !(this.is_current)() {
                            return Poll::Ready(Ok(None));
                        }
                        let frame_fut = this.client.frame();
                        this.phase = AsyncReadPhase::PollingFrame {
                            outdated: true,
                            fut: frame_fut,
                        };
                    }
                    Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                },
                AsyncReadPhase::PollingFrame { outdated, mut fut } => match fut.as_mut().poll(cx) {
                    Poll::Pending => {
                        this.phase = AsyncReadPhase::PollingFrame { outdated, fut };
                        return Poll::Pending;
                    }
                    Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                    Poll::Ready(Ok(full_frame)) => {
                        if !(this.is_current)() {
                            return Poll::Ready(Ok(None));
                        }
                        if (this.client.uses_binding() && full_frame.is_empty())
                            || (this.client.supports_zoom() && !is_valid_inline_image(&full_frame))
                        {
                            return Poll::Ready(Err(ZoomError::MissingScreenImage));
                        }
                        let obs_fut = this.client.observe(full_frame.clone(), true);
                        this.phase = AsyncReadPhase::PollingObserve {
                            zoom_box: None,
                            outdated,
                            frame: None,
                            image: full_frame,
                            next_region: None,
                            fut: obs_fut,
                        };
                    }
                },
                AsyncReadPhase::PollingObserve {
                    zoom_box,
                    outdated,
                    frame,
                    image,
                    next_region,
                    mut fut,
                } => match fut.as_mut().poll(cx) {
                    Poll::Pending => {
                        this.phase = AsyncReadPhase::PollingObserve {
                            zoom_box,
                            outdated,
                            frame,
                            image,
                            next_region,
                            fut,
                        };
                        return Poll::Pending;
                    }
                    Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                    Poll::Ready(Ok(observed_hint)) => {
                        if !(this.is_current)() {
                            return Poll::Ready(Ok(None));
                        }
                        let frame_ref = frame.as_deref().unwrap_or(&image);
                        let next_run = match this.client.bind(frame_ref) {
                            Ok(Some(r)) => r,
                            Ok(None) => return Poll::Ready(Err(ZoomError::TargetChanged)),
                            Err(err) => return Poll::Ready(Err(err)),
                        };
                        *this.run = Some(next_run);
                        if zoom_box.is_none() && this.client.supports_zoom() {
                            *this.source = Some(image.clone());
                        }
                        let prompt = if zoom_box.is_some() {
                            DETAIL_PROMPT.to_string()
                        } else if outdated {
                            OUTDATED_PROMPT.to_string()
                        } else if this.region.is_some() {
                            FULL_PROMPT.to_string()
                        } else {
                            String::new()
                        };
                        *this.region = next_region;
                        let hint = if zoom_box.is_some() {
                            String::new()
                        } else {
                            observed_hint.unwrap_or_default()
                        };
                        return Poll::Ready(Ok(Some(ViewSnapshot {
                            image,
                            prompt,
                            hint,
                        })));
                    }
                },
                AsyncReadPhase::Finished => return Poll::Ready(Ok(None)),
            }
        }
    }
}

type AsyncActOutput<'a, C> = BoxZoomFuture<
    'a,
    (
        <C as AsyncZoomClient>::Binding,
        Result<<C as AsyncZoomClient>::ActOutput, ZoomError>,
    ),
>;

/// Future returned by [`AsyncZoomView::act`].
pub struct AsyncActFuture<'a, C: AsyncZoomClient> {
    last: &'a mut Option<C::Binding>,
    fut: Option<AsyncActOutput<'a, C>>,
}

impl<'a, C: AsyncZoomClient> Future for AsyncActFuture<'a, C> {
    type Output = Result<C::ActOutput, ZoomError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let Some(mut fut) = this.fut.take() else {
            return Poll::Ready(Err(ZoomError::TargetChanged));
        };
        match fut.as_mut().poll(cx) {
            Poll::Pending => {
                this.fut = Some(fut);
                Poll::Pending
            }
            Poll::Ready((done_binding, result)) => {
                *this.last = Some(done_binding);
                Poll::Ready(result)
            }
        }
    }
}

/// Asynchronous close-up `View` state machine for streaming/request-response `tokio` providers.
pub struct AsyncZoomView<C: AsyncZoomClient> {
    client: C,
    count: usize,
    region: Option<CropRegion>,
    source: Option<String>,
    bounds: Option<DisplayBounds>,
    run: Option<C::Binding>,
    last: Option<C::Binding>,
}

impl<C: AsyncZoomClient> AsyncZoomView<C> {
    pub fn new(client: C) -> Self {
        Self {
            client,
            count: 0,
            region: None,
            source: None,
            bounds: None,
            run: None,
            last: None,
        }
    }

    pub fn client(&self) -> &C {
        &self.client
    }

    pub fn client_mut(&mut self) -> &mut C {
        &mut self.client
    }

    pub fn into_client(self) -> C {
        self.client
    }

    pub const fn count(&self) -> usize {
        self.count
    }

    pub const fn region(&self) -> Option<CropRegion> {
        self.region
    }

    pub const fn bounds(&self) -> Option<DisplayBounds> {
        self.bounds
    }

    pub fn desktop_tool(&self) -> Value {
        desktop_tool_schema(
            self.client.supports_zoom(),
            self.client.supports_control_refs() && self.client.uses_binding(),
        )
    }

    pub fn unsent(&self) -> bool {
        self.last.as_ref().is_some_and(AsyncFrameBinding::unsent)
    }

    pub fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
        match &self.run {
            Some(bound) => bound.for_comparison(steps),
            None => Ok(steps.to_vec()),
        }
    }

    pub fn read<F>(&mut self, is_current: F, zoom_box: Option<ZoomBox>) -> AsyncReadFuture<'_, C, F>
    where
        F: FnMut() -> bool + Unpin,
    {
        AsyncReadFuture {
            client: &self.client,
            region: &mut self.region,
            source: &mut self.source,
            bounds: &mut self.bounds,
            run: &mut self.run,
            is_current,
            phase: AsyncReadPhase::Start { zoom_box },
        }
    }

    pub fn resolve(&mut self, batch: &[ModelStep]) -> Result<ResolvedBatch, ZoomError> {
        if batch.iter().any(|s| s.action == "zoom") {
            return resolve_zoom_steps(
                batch,
                self.region.is_some(),
                &mut self.count,
                self.source.is_some(),
            );
        }
        resolve_non_zoom_steps(
            batch,
            self.client.supports_control_refs() && self.client.uses_binding(),
            self.region.is_none() && self.run.is_some(),
            self.region,
            self.bounds,
        )
    }

    pub fn resolve_json(&mut self, batch: &Value) -> Result<ResolvedBatch, ZoomError> {
        let Some(arr) = batch.as_array() else {
            return Err(ZoomError::InvalidPlan {
                message: format!("Expected 1\u{2013}{MAX_STEPS_PER_BATCH} actions"),
                hint: None,
            });
        };

        if arr
            .iter()
            .any(|s| s.get("action").and_then(Value::as_str) == Some("zoom"))
        {
            return resolve_zoom_json(
                arr,
                self.region.is_some(),
                &mut self.count,
                self.source.is_some(),
            );
        }

        if arr.is_empty() || arr.len() > MAX_STEPS_PER_BATCH {
            return Err(ZoomError::InvalidPlan {
                message: format!("Expected 1\u{2013}{MAX_STEPS_PER_BATCH} actions"),
                hint: None,
            });
        }

        let mut parsed = Vec::with_capacity(arr.len());
        for item in arr {
            parsed.push(parse_non_zoom_step_json(item)?);
        }

        resolve_non_zoom_steps(
            &parsed,
            self.client.supports_control_refs() && self.client.uses_binding(),
            self.region.is_none() && self.run.is_some(),
            self.region,
            self.bounds,
        )
    }

    pub fn act(&mut self, steps: &[ModelStep]) -> AsyncActFuture<'_, C> {
        let Some(run) = self.run.take() else {
            return AsyncActFuture {
                last: &mut self.last,
                fut: None,
            };
        };
        self.source = None;
        let fut = run.execute(steps.to_vec());
        AsyncActFuture {
            last: &mut self.last,
            fut: Some(fut),
        }
    }
}

fn resolve_zoom_steps(
    batch: &[ModelStep],
    in_closeup: bool,
    count: &mut usize,
    has_source: bool,
) -> Result<ResolvedBatch, ZoomError> {
    if in_closeup {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Nested));
    }
    if *count >= MAX_CLOSEUPS_PER_REQUEST {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Used));
    }
    let [step] = batch else {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    };
    let has_forbidden_fields = step.text.is_some()
        || step.dy.is_some()
        || step.seconds.is_some()
        || step.ref_id.is_some()
        || !step.extra.is_empty();
    let (Some(x), Some(y), Some(w), Some(h)) = (step.x, step.y, step.w, step.h) else {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    };
    if !has_source
        || step.action != "zoom"
        || step.effect != Some(StepEffect::None)
        || has_forbidden_fields
        || !valid_region_f64(x, y, w, h)
    {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    }

    *count += 1;
    Ok(ResolvedBatch::Zoom(ZoomBox {
        x: x as i32,
        y: y as i32,
        w: w as i32,
        h: h as i32,
    }))
}

fn resolve_zoom_json(
    arr: &[Value],
    in_closeup: bool,
    count: &mut usize,
    has_source: bool,
) -> Result<ResolvedBatch, ZoomError> {
    if in_closeup {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Nested));
    }
    if *count >= MAX_CLOSEUPS_PER_REQUEST {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Used));
    }
    let [step_val] = arr else {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    };
    let Some(obj) = step_val.as_object() else {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    };
    let only_allowed_keys = obj
        .keys()
        .all(|k| matches!(k.as_str(), "action" | "x" | "y" | "w" | "h" | "effect"));
    if !has_source
        || !only_allowed_keys
        || obj.get("action").and_then(Value::as_str) != Some("zoom")
        || obj.get("effect").and_then(Value::as_str) != Some("none")
    {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    }
    let Some(zoom_box) = parse_zoom_box_json(step_val) else {
        return Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
    };
    *count += 1;
    Ok(ResolvedBatch::Zoom(zoom_box))
}

fn resolve_non_zoom_steps(
    batch: &[ModelStep],
    supports_control_refs: bool,
    has_full_screen_binding: bool,
    active_region: Option<CropRegion>,
    bounds: Option<DisplayBounds>,
) -> Result<ResolvedBatch, ZoomError> {
    let checked = validate_model_steps(batch, supports_control_refs, has_full_screen_binding)?;
    let Some(crop) = active_region else {
        return Ok(ResolvedBatch::Steps(checked));
    };
    if checked.len() != 1 {
        return Err(ZoomError::UnsupportedAction);
    }
    let translated = translate_step(&checked[0], &crop, bounds)?;
    let validated = validate_steps(&[translated])?;
    Ok(ResolvedBatch::Steps(validated))
}

/// Computes the exact inward-rounded pixel rectangle and normalized `0.0..=1000.0` [`CropRegion`]
/// for `zoom_box` on a `width × height` frame (`detailRect` in `screen-sample.js`).
///
/// Leading edges use `ceil` and trailing edges use `floor` so every pixel included in the close-up
/// lies strictly inside the requested rectangle.
pub fn compute_crop_rect(
    width: u32,
    height: u32,
    zoom_box: &ZoomBox,
) -> Result<PixelCropRect, ZoomError> {
    if width == 0
        || height == 0
        || zoom_box.x < 0
        || zoom_box.y < 0
        || zoom_box.w <= 0
        || zoom_box.h <= 0
    {
        return Err(ZoomError::InvalidCropRegion);
    }
    let w_f = f64::from(width);
    let h_f = f64::from(height);
    let x_f = f64::from(zoom_box.x);
    let y_f = f64::from(zoom_box.y);
    let bw_f = f64::from(zoom_box.w);
    let bh_f = f64::from(zoom_box.h);

    let left_f = ((w_f * x_f) / NORM_AXIS_MAX_F64).ceil();
    let top_f = ((h_f * y_f) / NORM_AXIS_MAX_F64).ceil();
    let right_f = ((w_f * (x_f + bw_f)) / NORM_AXIS_MAX_F64).floor();
    let bottom_f = ((h_f * (y_f + bh_f)) / NORM_AXIS_MAX_F64).floor();

    let wide_f = right_f - left_f;
    let tall_f = bottom_f - top_f;
    if !(wide_f > 0.0
        && tall_f > 0.0
        && left_f >= 0.0
        && top_f >= 0.0
        && left_f + wide_f <= w_f
        && top_f + tall_f <= h_f)
    {
        return Err(ZoomError::InvalidCropRegion);
    }

    let left = left_f as u32;
    let top = top_f as u32;
    let wide = wide_f as u32;
    let tall = tall_f as u32;

    Ok(PixelCropRect {
        rect: CaptureRect {
            x: left as i32,
            y: top as i32,
            width: wide,
            height: tall,
        },
        region: CropRegion {
            x: (f64::from(left) * NORM_AXIS_MAX_F64) / w_f,
            y: (f64::from(top) * NORM_AXIS_MAX_F64) / h_f,
            w: (f64::from(wide) * NORM_AXIS_MAX_F64) / w_f,
            h: (f64::from(tall) * NORM_AXIS_MAX_F64) / h_f,
        },
    })
}

/// Extracts a validated `BGRA8888` close-up sub-frame from a full-desktop `BGRA8888` buffer.
pub fn extract_closeup_bgra(
    frame_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    zoom_box: &ZoomBox,
) -> Result<CroppedBgraCloseup, ZoomError> {
    if !valid_region(zoom_box) {
        return Err(ZoomError::InvalidCropRegion);
    }
    let expected = (frame_w as usize)
        .checked_mul(frame_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(ZoomError::MissingScreenImage)?;
    if frame_w == 0 || frame_h == 0 || frame_bgra.len() < expected {
        return Err(ZoomError::MissingScreenImage);
    }

    let PixelCropRect { rect, region } = compute_crop_rect(frame_w, frame_h, zoom_box)?;
    let src_stride = (frame_w as usize) * 4;
    let dst_stride = (rect.width as usize) * 4;
    let rx = rect.x as usize;
    let ry = rect.y as usize;

    let mut out = Vec::with_capacity(dst_stride * (rect.height as usize));
    let rx_bytes = rx * 4;
    for row in 0..(rect.height as usize) {
        let src_offset = (ry + row) * src_stride + rx_bytes;
        out.extend_from_slice(&frame_bgra[src_offset..src_offset + dst_stride]);
    }

    Ok(CroppedBgraCloseup {
        rect,
        region,
        bounds: DisplayBounds::new(frame_w, frame_h),
        bgra: out,
    })
}

/// Verifies that the requested [`ZoomBox`] region in `live_bgra` has not visually drifted from
/// `baseline_bgra` while the model was thinking (`patchMatches` pre-zoom check in `controls/detail.js`).
///
/// Returns `Err(ZoomError::OutdatedCloseup(_))` when the region changed, allowing [`ZoomView::read`]
/// to recover seamlessly with a fresh full-screen capture and [`OUTDATED_PROMPT`].
pub fn verify_zoom_region_stable(
    baseline_bgra: &[u8],
    live_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    zoom_box: &ZoomBox,
) -> Result<(), ZoomError> {
    let expected = (frame_w as usize)
        .checked_mul(frame_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(ZoomError::MissingScreenImage)?;
    if frame_w == 0 || frame_h == 0 || baseline_bgra.len() < expected || live_bgra.len() < expected
    {
        return Err(ZoomError::MissingScreenImage);
    }

    let PixelCropRect { rect, .. } = compute_crop_rect(frame_w, frame_h, zoom_box)?;
    let cx = rect.x.saturating_add((rect.width / 2) as i32);
    let cy = rect.y.saturating_add((rect.height / 2) as i32);
    if !patch_matches(baseline_bgra, live_bgra, frame_w, frame_h, cx, cy) {
        return Err(ZoomError::OutdatedCloseup(
            PAUSED_TARGET_CHANGED.to_string(),
        ));
    }

    // Also inspect the entire cropped rectangle so changes near the edges of wide close-ups
    // (up to 500x500 norm1000) are detected even when the central 240x108 patch stayed still.
    let area_pixels = (rect.width as usize) * (rect.height as usize);
    let limit = ((area_pixels as f64 * 0.003).ceil() as usize).clamp(78, 640);
    let stride = (frame_w as usize) * 4;
    let rx = rect.x as usize;
    let ry = rect.y as usize;
    let rx_bytes = rx * 4;
    let row_bytes = (rect.width as usize) * 4;
    let mut changed = 0usize;

    for row in 0..(rect.height as usize) {
        let base = (ry + row) * stride + rx_bytes;
        let base_row = &baseline_bgra[base..base + row_bytes];
        let live_row = &live_bgra[base..base + row_bytes];
        if base_row == live_row {
            continue;
        }
        for (b_px, l_px) in base_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(live_row.as_chunks::<4>().0)
        {
            let db = u16::from(b_px[0].abs_diff(l_px[0]));
            let dg = u16::from(b_px[1].abs_diff(l_px[1]));
            let dr = u16::from(b_px[2].abs_diff(l_px[2]));
            if db + dg + dr > 84 {
                changed += 1;
                if changed > limit {
                    return Err(ZoomError::OutdatedCloseup(
                        PAUSED_TARGET_CHANGED.to_string(),
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Proportionally downscales a `BGRA8888` image so `max(width, height) <= max_edge` using `8.8`
/// fixed-point bilinear interpolation (`drawScreen` / `jpeg` in `screen-sample.js` & `detail.js`).
///
/// Images already at or below `max_edge` on both axes are returned at `1:1` native resolution.
pub fn downscale_bgra_max_edge(
    bgra: &[u8],
    width: u32,
    height: u32,
    max_edge: u32,
) -> Result<(Vec<u8>, u32, u32), ZoomError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(ZoomError::MissingScreenImage)?;
    if width == 0 || height == 0 || max_edge == 0 || bgra.len() < expected {
        return Err(ZoomError::MissingScreenImage);
    }

    let longest = width.max(height);
    if longest <= max_edge {
        return Ok((bgra[..expected].to_vec(), width, height));
    }

    let scale = f64::from(max_edge) / f64::from(longest);
    let dst_w = (js_math_round(f64::from(width) * scale) as u32).max(1);
    let dst_h = (js_math_round(f64::from(height) * scale) as u32).max(1);

    let dst_w_usize = dst_w as usize;
    let dst_h_usize = dst_h as usize;
    let dst_stride = dst_w_usize * 4;
    let mut out = vec![0u8; dst_stride * dst_h_usize];
    let src_stride = (width as usize) * 4;
    let max_sx = (width - 1) as usize;
    let max_sy = (height - 1) as usize;

    let mut x_lut = Vec::with_capacity(dst_w_usize);
    for dx in 0..dst_w_usize {
        let sx_fp = (((dx * 2 + 1) * (width as usize) * 128) / dst_w_usize).saturating_sub(128);
        let sx0 = (sx_fp >> 8).min(max_sx);
        let sx1 = (sx0 + 1).min(max_sx);
        let wx = (sx_fp & 0xFF) as u32;
        x_lut.push((sx0 * 4, sx1 * 4, wx, 256 - wx));
    }

    for (dy, dst_row) in out.chunks_exact_mut(dst_stride).enumerate() {
        let sy_fp = (((dy * 2 + 1) * (height as usize) * 128) / dst_h_usize).saturating_sub(128);
        let sy0 = (sy_fp >> 8).min(max_sy);
        let sy1 = (sy0 + 1).min(max_sy);
        let wy = (sy_fp & 0xFF) as u32;
        let iwy = 256 - wy;

        let row0 = &bgra[sy0 * src_stride..(sy0 + 1) * src_stride];
        let row1 = &bgra[sy1 * src_stride..(sy1 + 1) * src_stride];

        for (dst_px, &(x0, x1, wx, iwx)) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(&x_lut) {
            let p00 = &row0[x0..x0 + 4];
            let p10 = &row0[x1..x1 + 4];
            let p01 = &row1[x0..x0 + 4];
            let p11 = &row1[x1..x1 + 4];

            let w00 = iwx * iwy;
            let w10 = wx * iwy;
            let w01 = iwx * wy;
            let w11 = wx * wy;

            for c in 0..4 {
                let acc = u32::from(p00[c]) * w00
                    + u32::from(p10[c]) * w10
                    + u32::from(p01[c]) * w01
                    + u32::from(p11[c]) * w11;
                dst_px[c] = ((acc + 32_768) >> 16) as u8;
            }
        }
    }

    Ok((out, dst_w, dst_h))
}

/// Builds a complete [`ZoomShot`] (`frame` overview at [`OVERVIEW_JPEG_QUALITY`] `0.78`, `image`
/// close-up crop at [`CLOSEUP_JPEG_QUALITY`] `0.92`, both capped to [`MAX_CLOSEUP_EDGE_PX`] `1440`)
/// from a live `BGRA8888` desktop frame, optionally verifying stability against `baseline_bgra`.
pub fn build_zoom_shot_with_encoder<E>(
    baseline_bgra: Option<&[u8]>,
    live_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    zoom_box: &ZoomBox,
    mut encode_jpeg: E,
) -> Result<ZoomShot, ZoomError>
where
    E: FnMut(&[u8], u32, u32, f32) -> Result<Vec<u8>, String>,
{
    if !valid_region(zoom_box) {
        return Err(ZoomError::InvalidCropRegion);
    }
    if let Some(prev) = baseline_bgra {
        verify_zoom_region_stable(prev, live_bgra, frame_w, frame_h, zoom_box)?;
    }

    let cropped = extract_closeup_bgra(live_bgra, frame_w, frame_h, zoom_box)?;
    let ov_jpeg = if frame_w.max(frame_h) <= MAX_CLOSEUP_EDGE_PX {
        let expected = (frame_w as usize) * (frame_h as usize) * 4;
        encode_jpeg(
            &live_bgra[..expected],
            frame_w,
            frame_h,
            OVERVIEW_JPEG_QUALITY,
        )
        .map_err(ZoomError::Client)?
    } else {
        let (ov_bgra, ov_w, ov_h) =
            downscale_bgra_max_edge(live_bgra, frame_w, frame_h, MAX_CLOSEUP_EDGE_PX)?;
        encode_jpeg(&ov_bgra, ov_w, ov_h, OVERVIEW_JPEG_QUALITY).map_err(ZoomError::Client)?
    };
    let cu_jpeg = if cropped.rect.width.max(cropped.rect.height) <= MAX_CLOSEUP_EDGE_PX {
        encode_jpeg(
            &cropped.bgra,
            cropped.rect.width,
            cropped.rect.height,
            CLOSEUP_JPEG_QUALITY,
        )
        .map_err(ZoomError::Client)?
    } else {
        let (cu_bgra, cu_w, cu_h) = downscale_bgra_max_edge(
            &cropped.bgra,
            cropped.rect.width,
            cropped.rect.height,
            MAX_CLOSEUP_EDGE_PX,
        )?;
        encode_jpeg(&cu_bgra, cu_w, cu_h, CLOSEUP_JPEG_QUALITY).map_err(ZoomError::Client)?
    };

    Ok(ZoomShot {
        frame: encode_jpeg_data_url(&ov_jpeg)?,
        image: encode_jpeg_data_url(&cu_jpeg)?,
        region: cropped.region,
        bounds: Some(cropped.bounds),
    })
}

/// Native Windows WIC JPEG [`ZoomShot`] builder encoding overview (`quality = 0.78`) and high-detail
/// close-up (`quality = 0.92`) inline `data:image/jpeg;base64,...` images directly from `BGRA8888`.
#[cfg(windows)]
pub fn build_zoom_shot_wic(
    baseline_bgra: Option<&[u8]>,
    live_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    zoom_box: &ZoomBox,
) -> Result<ZoomShot, ZoomError> {
    let mut bgr_scratch = Vec::new();
    build_zoom_shot_with_encoder(
        baseline_bgra,
        live_bgra,
        frame_w,
        frame_h,
        zoom_box,
        |bgra, w, h, quality| encode_bgra_jpeg_wic_quality(bgra, w, h, quality, &mut bgr_scratch),
    )
}

#[cfg(windows)]
fn encode_bgra_jpeg_wic_quality(
    bgra: &[u8],
    width: u32,
    height: u32,
    quality: f32,
    bgr_buf: &mut Vec<u8>,
) -> Result<Vec<u8>, String> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR,
        IWICBitmapEncoder, IWICImagingFactory, WICBitmapEncoderNoCache,
    };
    use windows::Win32::System::Com::StructuredStorage::{CreateStreamOnHGlobal, PROPBAG2};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
    };
    use windows::Win32::System::Variant::VARIANT;

    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, IStream};

    use windows::core::{GUID, PWSTR};

    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "JPEG dimensions overflow".to_string())?;
    let expected_bgra = px_count
        .checked_mul(4)
        .ok_or_else(|| "BGRA byte length overflow".to_string())?;
    if width == 0 || height == 0 || bgra.len() < expected_bgra {
        return Err("Invalid BGRA dimensions or buffer length for WIC JPEG".into());
    }

    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| format!("WIC factory failed: {e}"))?;
        let stream: IStream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
            .map_err(|e| format!("CreateStreamOnHGlobal failed: {e}"))?;
        let encoder: IWICBitmapEncoder = factory
            .CreateEncoder(&GUID_ContainerFormatJpeg, std::ptr::null())
            .map_err(|e| format!("WIC CreateEncoder failed: {e}"))?;
        encoder
            .Initialize(&stream, WICBitmapEncoderNoCache)
            .map_err(|e| format!("WIC encoder Initialize failed: {e}"))?;

        let mut frame_encode = None;
        let mut prop_bag = None;
        encoder
            .CreateNewFrame(&mut frame_encode, &mut prop_bag)
            .map_err(|e| format!("WIC CreateNewFrame failed: {e}"))?;
        let frame_encode = frame_encode.ok_or("WIC CreateNewFrame returned None")?;

        if let Some(ref bag) = prop_bag {
            let prop_name = windows::core::w!("ImageQuality");
            let prop = PROPBAG2 {
                pstrName: PWSTR(prop_name.as_ptr() as *mut u16),
                ..Default::default()
            };
            let val = VARIANT::from(quality.clamp(0.01, 1.0));
            let _ = bag.Write(1, &prop, &val);
        }

        frame_encode
            .Initialize(prop_bag.as_ref())
            .map_err(|e| format!("WIC frame Initialize failed: {e}"))?;
        frame_encode
            .SetSize(width, height)
            .map_err(|e| format!("WIC SetSize failed: {e}"))?;
        let mut pixel_format: GUID = GUID_WICPixelFormat24bppBGR;
        frame_encode
            .SetPixelFormat(&mut pixel_format)
            .map_err(|e| format!("WIC SetPixelFormat failed: {e}"))?;

        bgr_buf.clear();
        bgr_buf.resize(px_count * 3, 0);
        for (dst, px) in bgr_buf
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(bgra.as_chunks::<4>().0)
        {
            dst[0] = px[0];
            dst[1] = px[1];
            dst[2] = px[2];
        }

        frame_encode
            .WritePixels(height, width * 3, bgr_buf.as_slice())
            .map_err(|e| format!("WIC WritePixels failed: {e}"))?;
        frame_encode
            .Commit()
            .map_err(|e| format!("WIC frame Commit failed: {e}"))?;
        encoder
            .Commit()
            .map_err(|e| format!("WIC encoder Commit failed: {e}"))?;

        let mut stat = STATSTG::default();
        stream
            .Stat(&mut stat, STATFLAG_NONAME)
            .map_err(|e| format!("IStream Stat failed: {e}"))?;
        let len = usize::try_from(stat.cbSize).unwrap_or(0);
        stream
            .Seek(0, STREAM_SEEK_SET, None)
            .map_err(|e| format!("IStream Seek failed: {e}"))?;
        let mut out = vec![0u8; len];
        let mut read = 0u32;
        stream
            .Read(out.as_mut_ptr().cast(), len as u32, Some(&mut read))
            .ok()
            .map_err(|e| format!("IStream Read failed: {e}"))?;
        out.truncate(read as usize);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use serde_json::json;
    use skystrike_core::MouseButton;

    use super::*;

    fn picture(label: &str) -> String {
        encode_jpeg_data_url(label.as_bytes()).expect("non-empty picture")
    }

    const SAMPLE_BOX: ZoomBox = ZoomBox {
        x: 600,
        y: 250,
        w: 200,
        h: 150,
    };

    #[derive(Debug, Default)]
    struct MockLog {
        frames: usize,
        zooms: Vec<(ZoomBox, String, Option<u64>)>,
        observed: Vec<(String, bool)>,
        actions: Vec<(String, Vec<ModelStep>)>,
    }

    struct MockBinding {
        id: u64,
        frame: String,
        log: Rc<RefCell<MockLog>>,
        unsent_flag: bool,
    }

    impl FrameBinding for MockBinding {
        type Output = ();

        fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
            if steps.len() == 1 && steps[0].action == "click_control" {
                return Ok(vec![ModelStep::point(
                    "click",
                    420.0,
                    310.0,
                    steps[0].effect.unwrap_or(StepEffect::None),
                )]);
            }
            Ok(steps.to_vec())
        }

        fn unsent(&self) -> bool {
            self.unsent_flag
        }

        fn execute(&mut self, steps: &[ModelStep]) -> Result<Self::Output, ZoomError> {
            self.log
                .borrow_mut()
                .actions
                .push((self.frame.clone(), steps.to_vec()));
            Ok(())
        }
    }

    type ShotOverride =
        Box<dyn FnMut(ZoomBox, &str, Option<MockBinding>) -> Result<ZoomShot, ZoomError>>;
    type ObserveCallback = Box<dyn FnMut(&str, bool)>;

    struct MockClient {
        log: Rc<RefCell<MockLog>>,
        next_binding_id: u64,
        zoom_enabled: bool,
        control_refs: bool,
        full_img: String,
        updated_img: String,
        closeup_img: String,
        shot_override: Option<ShotOverride>,
        on_observe: Option<ObserveCallback>,
    }

    impl MockClient {
        fn new() -> (Self, Rc<RefCell<MockLog>>) {
            let log = Rc::new(RefCell::new(MockLog::default()));
            (
                Self {
                    log: Rc::clone(&log),
                    next_binding_id: 0,
                    zoom_enabled: true,
                    control_refs: false,
                    full_img: picture("full"),
                    updated_img: picture("same sample as the close-up"),
                    closeup_img: picture("close-up"),
                    shot_override: None,
                    on_observe: None,
                },
                log,
            )
        }
    }

    impl ZoomClient for MockClient {
        type Binding = MockBinding;
        type ActOutput = ();

        fn supports_zoom(&self) -> bool {
            self.zoom_enabled
        }

        fn supports_control_refs(&self) -> bool {
            self.control_refs
        }

        fn frame(&mut self) -> Result<String, ZoomError> {
            self.log.borrow_mut().frames += 1;
            Ok(self.full_img.clone())
        }

        fn zoom(
            &mut self,
            zoom_box: ZoomBox,
            source_frame: &str,
            bound: Option<Self::Binding>,
        ) -> Result<ZoomShot, ZoomError> {
            let bound_id = bound.as_ref().map(|b| b.id);
            self.log
                .borrow_mut()
                .zooms
                .push((zoom_box, source_frame.to_string(), bound_id));
            if let Some(ref mut handler) = self.shot_override {
                return handler(zoom_box, source_frame, bound);
            }
            Ok(ZoomShot {
                frame: self.updated_img.clone(),
                image: self.closeup_img.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            })
        }

        fn observe(&mut self, frame: &str, share_hints: bool) -> Result<Option<String>, ZoomError> {
            self.log
                .borrow_mut()
                .observed
                .push((frame.to_string(), share_hints));
            if let Some(ref mut hook) = self.on_observe {
                hook(frame, share_hints);
            }
            Ok(Some("Full-screen hints".into()))
        }

        fn bind(&mut self, frame: &str) -> Result<Option<Self::Binding>, ZoomError> {
            self.next_binding_id += 1;
            Ok(Some(MockBinding {
                id: self.next_binding_id,
                frame: frame.to_string(),
                log: Rc::clone(&self.log),
                unsent_flag: false,
            }))
        }
    }

    #[test]
    fn valid_region_enforces_exact_bounds_and_integer_types() {
        assert!(valid_region(&ZoomBox {
            x: 990,
            y: 500,
            w: 10,
            h: 500
        }));
        assert!(valid_region(&ZoomBox {
            x: 0,
            y: 0,
            w: 500,
            h: 500
        }));
        assert!(!valid_region(&ZoomBox {
            x: -1,
            y: 0,
            w: 100,
            h: 100
        }));
        assert!(!valid_region(&ZoomBox {
            x: 0,
            y: 0,
            w: 9,
            h: 100
        }));
        assert!(!valid_region(&ZoomBox {
            x: 0,
            y: 0,
            w: 501,
            h: 100
        }));
        assert!(!valid_region(&ZoomBox {
            x: 801,
            y: 0,
            w: 200,
            h: 100
        }));
        assert!(!valid_region(&ZoomBox {
            x: 0,
            y: 851,
            w: 100,
            h: 150
        }));
        assert!(!valid_region_f64(1.5, 10.0, 100.0, 100.0));
        assert!(!valid_region_f64(f64::NAN, 10.0, 100.0, 100.0));
        assert!(!valid_region_json(&Value::Null));
        assert!(!valid_region_json(
            &json!({"x": 0, "y": "1", "w": 100, "h": 100})
        ));
        assert!(!valid_region_json(
            &json!({"x": 1.5, "y": 0, "w": 100, "h": 100})
        ));
        assert!(valid_region_json(
            &json!({"x": 990, "y": 500, "w": 10, "h": 500})
        ));
    }

    #[test]
    fn inline_image_validator_matches_opensky_base64_rules() {
        let valid_jpeg = picture("hello-world");
        let valid_png = encode_png_data_url(b"\x89PNG\r\n\x1a\n").unwrap();
        assert!(is_valid_inline_image(&valid_jpeg));
        assert!(is_valid_inline_image(&valid_png));

        assert!(!is_valid_inline_image(""));
        assert!(!is_valid_inline_image("https://example.org/image.jpg"));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,"));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,AAA"));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,===="));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,A==="));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,A=AA"));
        assert!(!is_valid_inline_image("data:image/gif;base64,AAAA"));
        assert!(!is_valid_inline_image("data:image/jpeg;base64,AAAA\n"));
    }

    #[test]
    fn close_up_binds_matching_full_frame_and_strips_fullscreen_hints() {
        let (client, log) = MockClient::new();
        let full = client.full_img.clone();
        let updated = client.updated_img.clone();
        let closeup = client.closeup_img.clone();
        let mut view = ZoomView::new(client);

        let first = view.read(|| true, None).unwrap().unwrap();
        assert_eq!(first.image, full);
        assert_eq!(first.prompt, "");
        assert_eq!(first.hint, "Full-screen hints");

        let zoom_step = ModelStep::zoom(600, 250, 200, 150);
        let ResolvedBatch::Zoom(zbox) = view.resolve(std::slice::from_ref(&zoom_step)).unwrap()
        else {
            panic!("expected zoom resolution");
        };
        assert_eq!(zbox, SAMPLE_BOX);

        let detail = view.read(|| true, Some(zbox)).unwrap().unwrap();
        assert_eq!(detail.image, closeup);
        assert_eq!(detail.prompt, DETAIL_PROMPT);
        assert_eq!(detail.hint, "");

        let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
        let ResolvedBatch::Steps(mapped) = view.resolve(&[click]).unwrap() else {
            panic!("expected mapped steps");
        };
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].x, Some(700.0));
        assert_eq!(mapped[0].y, Some(280.0));

        view.act(&mapped).unwrap();

        let back_to_full = view.read(|| true, None).unwrap().unwrap();
        assert_eq!(back_to_full.image, full);
        assert_eq!(back_to_full.prompt, FULL_PROMPT);
        assert_eq!(back_to_full.hint, "Full-screen hints");

        let recorded = log.borrow();
        assert_eq!(recorded.frames, 2);
        assert_eq!(recorded.zooms, vec![(SAMPLE_BOX, full, Some(1))]);
        assert_eq!(recorded.observed[1], (updated.clone(), false));
        assert_eq!(recorded.actions.len(), 1);
        assert_eq!(recorded.actions[0].0, updated);
        assert_eq!(recorded.actions[0].1[0].x, Some(700.0));
        assert_eq!(recorded.actions[0].1[0].y, Some(280.0));

        // Executor validator never accepts a raw zoom action.
        assert!(validate_steps(&[zoom_step]).is_err());
    }

    #[test]
    fn zoom_is_opt_in_bounded_read_only_and_rejects_all_malformed_shapes() {
        let (mut unsupported_client, _) = MockClient::new();
        unsupported_client.zoom_enabled = false;
        let mut unsupported_view = ZoomView::new(unsupported_client);
        let schema_no_zoom = unsupported_view.desktop_tool().to_string();
        assert!(!schema_no_zoom.contains("\"zoom\""));
        unsupported_view.read(|| true, None).unwrap();
        assert_eq!(
            unsupported_view.resolve(&[ModelStep::zoom(600, 250, 200, 150)]),
            Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape))
        );

        let (client, _) = MockClient::new();
        let mut view = ZoomView::new(client);
        assert!(view.desktop_tool().to_string().contains("\"zoom\""));
        view.read(|| true, None).unwrap();

        let base_zoom =
            json!({"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "none"});
        let click = json!({"action": "click", "x": 500, "y": 200, "effect": "none"});

        let malformed_batches = vec![
            json!([click, base_zoom]),
            json!([base_zoom, click]),
            json!([base_zoom, base_zoom]),
            json!([{"action": "zoom", "x": -1, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 1.5, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": "1", "w": 200, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 801, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": 851, "w": 200, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": 9, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 501, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": null, "h": 150, "effect": "none"}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "send"}]),
            json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "none", "text": "hidden"}]),
        ];

        for batch in malformed_batches {
            let err = view.resolve_json(&batch).unwrap_err();
            assert_eq!(err, ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
            assert!(err.is_recoverable());
            let prompt = err.plan_again_prompt().unwrap();
            assert!(prompt.contains("w and h between 10 and 500"));
            assert_eq!(view.count(), 0);
        }
    }

    #[test]
    fn enforces_non_nested_and_three_closeup_cap_and_wait_restores_full_view() {
        let (mut client, log) = MockClient::new();
        client.shot_override = Some(Box::new(|_, _, _| {
            Ok(ZoomShot {
                frame: picture("same sample as the close-up"),
                image: picture("close-up"),
                region: CropRegion {
                    x: 600.5,
                    y: 250.0,
                    w: 199.5,
                    h: 150.0,
                },
                bounds: None,
            })
        }));
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();

        let zoom = ModelStep::zoom(600, 250, 200, 150);
        let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
        let wait = ModelStep::wait();

        for round in 0..3 {
            let ResolvedBatch::Zoom(zbox) = view.resolve(std::slice::from_ref(&zoom)).unwrap()
            else {
                panic!("round {round} zoom failed");
            };
            view.read(|| true, Some(zbox)).unwrap();

            // Nested zoom on an active close-up is rejected with Nested hint without consuming budget.
            let nested_err = view.resolve(std::slice::from_ref(&zoom)).unwrap_err();
            assert_eq!(
                nested_err,
                ZoomError::InvalidCloseup(WrongCloseupKind::Nested)
            );
            let nested_prompt = nested_err.plan_again_prompt().unwrap();
            assert!(nested_prompt.contains("already is a close-up"));

            // Subpixel fractional region back-projects without premature rounding (700.25).
            let ResolvedBatch::Steps(mapped) = view.resolve(std::slice::from_ref(&click)).unwrap()
            else {
                panic!("expected click translation");
            };
            assert_eq!(mapped[0].x, Some(700.25));

            // Wait runs and restores the full-screen view on the next read.
            let ResolvedBatch::Steps(wait_steps) =
                view.resolve(std::slice::from_ref(&wait)).unwrap()
            else {
                panic!("expected wait");
            };
            view.act(&wait_steps).unwrap();
            let snap = view.read(|| true, None).unwrap().unwrap();
            assert_eq!(snap.prompt, FULL_PROMPT);

            // On full screen again, coordinates are unmapped.
            let ResolvedBatch::Steps(unmapped) =
                view.resolve(std::slice::from_ref(&click)).unwrap()
            else {
                panic!("expected unmapped click");
            };
            assert_eq!(unmapped[0].x, Some(500.0));
            assert_eq!(unmapped[0].y, Some(200.0));
        }

        // Fourth zoom in the same request is rejected with Used hint.
        let fourth_err = view.resolve(&[zoom]).unwrap_err();
        assert_eq!(
            fourth_err,
            ZoomError::InvalidCloseup(WrongCloseupKind::Used)
        );
        let fourth_prompt = fourth_err.plan_again_prompt().unwrap();
        assert!(fourth_prompt.contains("no close-ups left"));
        assert_eq!(log.borrow().actions.len(), 3);
    }

    #[test]
    fn closeup_allows_only_single_point_or_mark_and_bindings_are_single_use() {
        let (client, log) = MockClient::new();
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();
        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        view.read(|| true, Some(zbox)).unwrap();

        let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
        // Multi-step batch rejected on close-up.
        assert_eq!(
            view.resolve(&[click.clone(), click.clone()]),
            Err(ZoomError::UnsupportedAction)
        );
        // Unplaced click (no x/y) rejected on close-up.
        assert_eq!(
            view.resolve_json(&json!([{"action": "click", "effect": "none"}])),
            Err(ZoomError::InvalidBoundaryPosition)
        );
        // Keyboard typing & copy_region rejected on close-up.
        assert_eq!(
            view.resolve_json(&json!([{"action": "type", "effect": "none", "text": "word"}])),
            Err(ZoomError::UnsupportedAction)
        );
        assert_eq!(
            view.resolve_json(&json!([{"action": "copy_region", "effect": "none", "x": 10, "y": 10, "w": 50, "h": 50}])),
            Err(ZoomError::UnsupportedAction)
        );
        // Right/bottom edge is exclusive (`x == 1000` falls outside crop).
        assert_eq!(
            view.resolve(&[ModelStep::point("click", 1000.0, 200.0, StepEffect::None)]),
            Err(ZoomError::InvalidBoundaryPosition)
        );
        let out_of_range_y =
            view.resolve(&[ModelStep::point("click", 500.0, 1001.0, StepEffect::None)]);
        assert!(out_of_range_y.is_err());

        // Label and Box annotations project cleanly onto full-screen coordinates.
        let ResolvedBatch::Steps(label_steps) = view
            .resolve_json(
                &json!([{"action": "label", "x": 500, "y": 200, "text": "Find", "effect": "none"}]),
            )
            .unwrap()
        else {
            panic!("expected label");
        };
        assert_eq!(label_steps[0].x, Some(700.0));
        assert_eq!(label_steps[0].y, Some(280.0));

        let ResolvedBatch::Steps(box_steps) = view
            .resolve_json(
                &json!([{"action": "box", "x": 0, "y": 200, "w": 500, "h": 300, "effect": "none"}]),
            )
            .unwrap()
        else {
            panic!("expected box");
        };
        assert_eq!(box_steps[0].x, Some(600.0));
        assert_eq!(box_steps[0].y, Some(280.0));
        assert_eq!(box_steps[0].w, Some(100.0));
        assert_eq!(box_steps[0].h, Some(45.0));

        // Corrected plan preserves active close-up and bound frame until `act` consumes it.
        let missing_effect_err = view
            .resolve_json(&json!([{"action": "click", "x": 500, "y": 200}]))
            .unwrap_err();
        assert!(missing_effect_err.is_recoverable());
        let ResolvedBatch::Steps(sensitive) = view
            .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::Delete)])
            .unwrap()
        else {
            panic!("expected sensitive click");
        };
        view.act(&sensitive).unwrap();
        assert_eq!(view.act(&sensitive), Err(ZoomError::TargetChanged));
        assert_eq!(log.borrow().actions.len(), 1);
        assert_eq!(
            log.borrow().actions[0].1[0].effect,
            Some(StepEffect::Delete)
        );
    }

    #[test]
    fn points_rounding_outside_inspected_logical_pixels_are_refused() {
        let (mut client, _) = MockClient::new();
        client.shot_override = Some(Box::new(|_, _, _| {
            Ok(ZoomShot {
                frame: picture("updated"),
                image: picture("closeup"),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: Some(DisplayBounds::new(1280, 720)),
            })
        }));
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();
        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        view.read(|| true, Some(zbox)).unwrap();

        // 799.8 * 1280 / 1000 = 1023.744 -> rounds to pixel 1024, outside [768, 1024).
        let err_x = view
            .resolve(&[ModelStep::point("click", 999.0, 200.0, StepEffect::None)])
            .unwrap_err();
        assert_eq!(err_x, ZoomError::InvalidBoundaryPosition);
        assert!(!err_x.is_recoverable());

        // 399.85 * 720 / 1000 = 287.892 -> rounds to pixel 288, outside [180, 288).
        let err_y = view
            .resolve(&[ModelStep::point("click", 500.0, 999.0, StepEffect::None)])
            .unwrap_err();
        assert_eq!(err_y, ZoomError::InvalidBoundaryPosition);

        // Interior point maps and passes pixel bounds check.
        let ResolvedBatch::Steps(ok) = view
            .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::None)])
            .unwrap()
        else {
            panic!("expected valid interior point");
        };
        assert_eq!(ok[0].x, Some(700.0));
        assert_eq!(ok[0].y, Some(280.0));
    }

    #[test]
    fn missing_stale_or_misaligned_closeups_abort_before_observe_or_bind() {
        let full = picture("full");
        let updated = picture("same sample as the close-up");
        let closeup = picture("close-up");

        let bad_shots: Vec<ZoomShot> = vec![
            ZoomShot {
                image: String::new(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomShot {
                image: closeup.clone(),
                frame: String::new(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomShot {
                image: "https://example.org/image".into(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomShot {
                image: updated.clone(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomShot {
                image: full,
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomShot {
                image: closeup.clone(),
                frame: updated.clone(),
                region: CropRegion {
                    x: 575.0,
                    ..CropRegion::from(SAMPLE_BOX)
                },
                bounds: None,
            },
            ZoomShot {
                image: closeup,
                frame: updated,
                region: CropRegion {
                    h: f64::INFINITY,
                    ..CropRegion::from(SAMPLE_BOX)
                },
                bounds: None,
            },
        ];

        for bad in bad_shots {
            let (mut client, log) = MockClient::new();
            client.shot_override = Some(Box::new(move |_, _, _| Ok(bad.clone())));
            let mut view = ZoomView::new(client);
            view.read(|| true, None).unwrap();
            let ResolvedBatch::Zoom(zbox) = view
                .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
                .unwrap()
            else {
                panic!("expected zoom");
            };
            assert!(view.read(|| true, Some(zbox)).is_err());
            // Only the initial full-screen observation ran; the invalid close-up was never observed.
            assert_eq!(log.borrow().observed.len(), 1);
        }
    }

    #[test]
    fn outdated_closeup_falls_back_to_full_screen_unless_interrupted() {
        // Normal fallback: returns fresh full screen + OUTDATED_PROMPT and unmapped coordinates.
        let (mut client, log) = MockClient::new();
        let full = client.full_img.clone();
        client.shot_override = Some(Box::new(|_, _, _| {
            Err(ZoomError::OutdatedCloseup(PAUSED_TARGET_CHANGED.into()))
        }));
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();
        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        let fallback = view.read(|| true, Some(zbox)).unwrap().unwrap();
        assert_eq!(fallback.image, full);
        assert_eq!(fallback.prompt, OUTDATED_PROMPT);
        assert_eq!(fallback.hint, "Full-screen hints");
        assert!(view.region().is_none());

        let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
        let ResolvedBatch::Steps(steps) = view.resolve(&[click]).unwrap() else {
            panic!("expected full-screen click");
        };
        assert_eq!(steps[0].x, Some(500.0));
        view.act(&steps).unwrap();
        assert_eq!(log.borrow().frames, 2);

        // Interrupted during outdated close-up: takes NO extra full-screen frame.
        let interrupted = Rc::new(RefCell::new(false));
        let flag = Rc::clone(&interrupted);
        let (mut client2, log2) = MockClient::new();
        client2.shot_override = Some(Box::new(move |_, _, _| {
            *flag.borrow_mut() = true;
            Err(ZoomError::OutdatedCloseup("Changed".into()))
        }));
        let mut view2 = ZoomView::new(client2);
        view2.read(|| !*interrupted.borrow(), None).unwrap();
        let ResolvedBatch::Zoom(zbox2) = view2
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        let cancelled = view2.read(|| !*interrupted.borrow(), Some(zbox2)).unwrap();
        assert!(cancelled.is_none());
        assert_eq!(log2.borrow().frames, 1);
    }

    #[test]
    fn compute_crop_rect_and_matches_crop_agree_across_display_resolutions() {
        let resolutions = [
            (1280, 720),
            (1366, 768),
            (1536, 960),
            (1920, 1080),
            (2560, 1440),
            (3440, 1440),
            (3840, 2160),
            (1337, 777),
        ];
        let boxes = [
            ZoomBox {
                x: 0,
                y: 0,
                w: 10,
                h: 10,
            },
            ZoomBox {
                x: 333,
                y: 177,
                w: 111,
                h: 223,
            },
            ZoomBox {
                x: 500,
                y: 500,
                w: 500,
                h: 500,
            },
            ZoomBox {
                x: 990,
                y: 990,
                w: 10,
                h: 10,
            },
        ];

        for (w, h) in resolutions {
            let bounds = DisplayBounds::new(w, h);
            for zbox in boxes {
                let cropped = compute_crop_rect(w, h, &zbox).unwrap();
                assert!(cropped.rect.width > 0 && cropped.rect.height > 0);
                assert!((cropped.rect.x as u32) + cropped.rect.width <= w);
                assert!((cropped.rect.y as u32) + cropped.rect.height <= h);
                assert!(matches_crop(&zbox, &cropped.region, Some(bounds)));
                assert!(matches_crop(&zbox, &cropped.region, None));
            }
        }
    }

    #[test]
    fn bgra_extraction_stability_guard_downscaling_and_action_back_projection() {
        let frame_w = 1920u32;
        let frame_h = 1080u32;
        let mut baseline = vec![32u8; (frame_w * frame_h * 4) as usize];
        // Paint a distinct Strike Orange target inside the zoom box at (1344, 378) -> norm (700, 350).
        for y in 370..390 {
            for x in 1335..1355 {
                let idx = (y * frame_w as usize + x) * 4;
                baseline[idx] = 0x16;
                baseline[idx + 1] = 0x73;
                baseline[idx + 2] = 0xF9;
                baseline[idx + 3] = 0xFF;
            }
        }

        let zbox = ZoomBox::new_checked(600, 250, 200, 200).unwrap();
        let shot = build_zoom_shot_with_encoder(
            Some(&baseline),
            &baseline,
            frame_w,
            frame_h,
            &zbox,
            |bgra, w, h, q| Ok(format!("jpeg:{w}x{h}@{q:.2}:{}", bgra[0]).into_bytes()),
        )
        .unwrap();
        assert!(is_valid_inline_image(&shot.frame));
        assert!(is_valid_inline_image(&shot.image));
        assert_ne!(shot.frame, shot.image);
        assert!(matches_crop(&zbox, &shot.region, shot.bounds));

        // Mutate the zoomed region significantly -> verify_zoom_region_stable returns OutdatedCloseup.
        let mut drifted = baseline.clone();
        for y in 300..360 {
            for x in 1200..1260 {
                let idx = (y * frame_w as usize + x) * 4;
                drifted[idx] = 240;
                drifted[idx + 1] = 240;
                drifted[idx + 2] = 240;
            }
        }
        let drift_err = build_zoom_shot_with_encoder(
            Some(&baseline),
            &drifted,
            frame_w,
            frame_h,
            &zbox,
            |_, w, h, _| Ok(format!("{w}x{h}").into_bytes()),
        )
        .unwrap_err();
        assert!(drift_err.is_outdated());

        // Portrait close-up taller than 1440px downscales longest edge to 1440px.
        let tall_bgra = vec![128u8; (600 * 1800 * 4) as usize];
        let (_, dw, dh) = downscale_bgra_max_edge(&tall_bgra, 600, 1800, 1440).unwrap();
        assert_eq!(dh, 1440);
        assert_eq!(dw, 480);

        // ActionCommand back-projection with negative multi-monitor virtual desktop origin.
        let bounds = DisplayBounds::new(frame_w, frame_h);
        let origin = [-1920, 0];
        let sub_click = ActionCommand::Click {
            x: 500,
            y: 500,
            button: MouseButton::Left,
            count: 1,
        };
        let projected = back_project_action_command(
            &sub_click,
            &shot.region,
            origin,
            bounds,
            CoordinateSpace::Norm1000,
            None,
        )
        .unwrap();
        assert_eq!(
            projected,
            ActionCommand::Click {
                x: -1920 + 1344,
                y: 378,
                button: MouseButton::Left,
                count: 1,
            }
        );

        // Nested ActionCommand::Zoom is refused as WrongCloseupKind::Nested.
        let nested_cmd = zbox.to_action_command().unwrap();
        assert_eq!(
            back_project_action_command(
                &nested_cmd,
                &shot.region,
                origin,
                bounds,
                CoordinateSpace::Norm1000,
                None,
            ),
            Err(ZoomError::InvalidCloseup(WrongCloseupKind::Nested))
        );
    }

    #[cfg(windows)]
    #[test]
    fn wic_closeup_shot_produces_distinct_valid_jpeg_data_urls() {
        let w = 640u32;
        let h = 360u32;
        let mut bgra = vec![24u8; (w * h * 4) as usize];
        for y in 90..180 {
            for x in 320..480 {
                let idx = (y * w as usize + x) * 4;
                bgra[idx] = 0x16;
                bgra[idx + 1] = 0x73;
                bgra[idx + 2] = 0xF9;
                bgra[idx + 3] = 0xFF;
            }
        }
        let zbox = ZoomBox::new_checked(500, 250, 250, 250).unwrap();
        let shot = build_zoom_shot_wic(Some(&bgra), &bgra, w, h, &zbox).unwrap();
        assert!(is_valid_inline_image(&shot.frame));
        assert!(is_valid_inline_image(&shot.image));
        assert_ne!(shot.frame, shot.image);
        assert_eq!(shot.bounds, Some(DisplayBounds::new(w, h)));
        assert!(matches_crop(&zbox, &shot.region, shot.bounds));
    }

    #[test]
    fn async_zoom_view_and_control_refs_for_comparison_and_unsent_work() {
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        fn block_on_ready<F: Future>(fut: F) -> F::Output {
            let mut pinned = pin!(fut);
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            match pinned.as_mut().poll(&mut cx) {
                Poll::Ready(out) => out,
                Poll::Pending => panic!("mock future unexpectedly returned Pending"),
            }
        }

        struct AsyncMockBinding {
            unsent_flag: bool,
            ran: Rc<RefCell<Vec<Vec<ModelStep>>>>,
        }

        impl AsyncFrameBinding for AsyncMockBinding {
            type Output = usize;

            fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
                if steps.len() == 1 && steps[0].action == "click_control" {
                    return Ok(vec![ModelStep::point(
                        "click",
                        512.0,
                        256.0,
                        steps[0].effect.unwrap_or(StepEffect::None),
                    )]);
                }
                Ok(steps.to_vec())
            }

            fn unsent(&self) -> bool {
                self.unsent_flag
            }

            fn execute<'a>(
                self,
                steps: Vec<ModelStep>,
            ) -> BoxZoomFuture<'a, (Self, Result<Self::Output, ZoomError>)>
            where
                Self: 'a,
            {
                let count = steps.len();
                self.ran.borrow_mut().push(steps);
                Box::pin(std::future::ready((self, Ok(count))))
            }
        }

        struct AsyncMockClient {
            ran: Rc<RefCell<Vec<Vec<ModelStep>>>>,
            next_unsent: bool,
        }

        impl AsyncZoomClient for AsyncMockClient {
            type Binding = AsyncMockBinding;
            type ActOutput = usize;

            fn supports_control_refs(&self) -> bool {
                true
            }

            fn frame(&self) -> BoxZoomFuture<'_, Result<String, ZoomError>> {
                Box::pin(std::future::ready(Ok(picture("async-full"))))
            }

            fn zoom<'a>(
                &'a self,
                _zoom_box: ZoomBox,
                _source_frame: String,
                _bound: Option<Self::Binding>,
            ) -> BoxZoomFuture<'a, Result<ZoomShot, ZoomError>> {
                Box::pin(std::future::ready(Ok(ZoomShot {
                    frame: picture("async-updated"),
                    image: picture("async-closeup"),
                    region: CropRegion::from(SAMPLE_BOX),
                    bounds: Some(DisplayBounds::new(1920, 1080)),
                })))
            }

            fn observe<'a>(
                &'a self,
                _frame: String,
                _share_hints: bool,
            ) -> BoxZoomFuture<'a, Result<Option<String>, ZoomError>> {
                Box::pin(std::future::ready(Ok(Some(
                    "c0123456789ab-1 Save button".into(),
                ))))
            }

            fn bind(&self, _frame: &str) -> Result<Option<Self::Binding>, ZoomError> {
                Ok(Some(AsyncMockBinding {
                    unsent_flag: self.next_unsent,
                    ran: Rc::clone(&self.ran),
                }))
            }
        }

        let ran = Rc::new(RefCell::new(Vec::new()));
        let mut view = AsyncZoomView::new(AsyncMockClient {
            ran: Rc::clone(&ran),
            next_unsent: true,
        });
        let tool_schema = view.desktop_tool().to_string();
        assert!(tool_schema.contains("\"click_control\""));

        let snap = block_on_ready(view.read(|| true, None)).unwrap().unwrap();
        assert_eq!(snap.hint, "c0123456789ab-1 Save button");

        // Control reference step resolves on full screen and maps via `for_comparison`.
        let ResolvedBatch::Steps(ref_steps) = view
            .resolve_json(
                &json!([{"action": "click_control", "ref": "c0123456789ab-1", "effect": "none"}]),
            )
            .unwrap()
        else {
            panic!("expected reference step");
        };
        let compared = view.for_comparison(&ref_steps).unwrap();
        assert_eq!(compared[0].action, "click");
        assert_eq!(compared[0].x, Some(512.0));
        assert_eq!(block_on_ready(view.act(&ref_steps)).unwrap(), 1);
        assert!(view.unsent());

        // Refresh full screen, zoom in, and verify `click_control` is rejected on a close-up.
        view.client_mut().next_unsent = false;
        block_on_ready(view.read(|| true, None)).unwrap();
        let ResolvedBatch::Zoom(zbox) = view
            .resolve_json(
                &json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
            )
            .unwrap()
        else {
            panic!("expected async zoom");
        };
        block_on_ready(view.read(|| true, Some(zbox))).unwrap();
        assert_eq!(view.bounds(), Some(DisplayBounds::new(1920, 1080)));
        assert_eq!(
            view.resolve_json(
                &json!([{"action": "click_control", "ref": "c0123456789ab-1", "effect": "none"}])
            ),
            Err(ZoomError::UnsupportedAction)
        );

        let ResolvedBatch::Steps(click_steps) = view
            .resolve_json(&json!([{"action": "click", "x": 500, "y": 200, "effect": "none"}]))
            .unwrap()
        else {
            panic!("expected async click");
        };
        assert_eq!(block_on_ready(view.act(&click_steps)).unwrap(), 1);
        assert!(!view.unsent());
        assert_eq!(ran.borrow().len(), 2);
    }

    #[test]
    fn pixel_space_action_back_projection_and_next_look_helpers() {
        let crop = CropRegion {
            x: 250.0,
            y: 500.0,
            w: 500.0,
            h: 250.0,
        };
        let bounds = DisplayBounds::new(2000, 1000);
        let origin = [0, 0];

        // Pixel-space click at (200, 100) inside a 400x200 close-up -> sub_norm (500, 500)
        // -> full_norm (500, 625) -> desktop pixel (1000, 625).
        let dbl = ActionCommand::DoubleClick { x: 200, y: 100 };
        let mapped_dbl = back_project_action_command(
            &dbl,
            &crop,
            origin,
            bounds,
            CoordinateSpace::Pixels,
            Some((400, 200)),
        )
        .unwrap();
        assert_eq!(mapped_dbl, ActionCommand::DoubleClick { x: 1000, y: 625 });

        let rect = back_project_norm1000_rect(100.0, 200.0, 400.0, 500.0, &crop).unwrap();
        assert_eq!(
            rect,
            CropRegion {
                x: 300.0,
                y: 550.0,
                w: 200.0,
                h: 125.0,
            }
        );

        assert!(is_valid_control_ref("c0123456789ab-1"));
        assert!(is_valid_control_ref("cabcdef012345-99"));
        assert!(!is_valid_control_ref("c0123456789ab-0"));
        assert!(!is_valid_control_ref("c0123456789ab-100"));
        assert!(!is_valid_control_ref("x0123456789ab-1"));

        let batch = vec![
            ModelStep::point("move", 100.0, 100.0, StepEffect::None),
            ModelStep::point("click", 100.0, 100.0, StepEffect::None),
            ModelStep::wait(),
            ModelStep::point("click", 200.0, 200.0, StepEffect::None),
        ];
        assert_eq!(next_look_index(&batch), 3);
    }
}
