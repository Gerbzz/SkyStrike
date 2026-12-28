//! Pure-Rust specification, parser, validator, color palette, lifetime model, and
//! rate-limit budget for Freefall's screen-drawing DSL (`Draw.swift` / `draw.py`).
//!
//! Drawings, ink strokes, and answer cards are purely visual annotations rendered on
//! the click-through overlay — they never synthesize OS input events and are always
//! safe in Guide mode.
//!
//! # Supported Grammar
//!
//! ```text
//! box X Y W H ["label"] | box #N ["label"]
//! highlight X Y W H ["label"] | highlight #N ["label"]
//! circle X Y R ["label"] | circle #N ["label"]
//! ellipse X Y W H ["label"] | ellipse #N ["label"]
//! line X1 Y1 X2 Y2
//! arrow X1 Y1 X2 Y2 ["label"] | arrow #N ["label"]
//! stroke X1 Y1 X2 Y2 ...
//! step K X Y ["label"] | step K #N ["label"]
//! label X Y "text" | label #N "text"
//! card X Y "text" | card #N "text"
//! text X Y "text"
//! pen X Y DX DY [DX DY ...]
//! marker X Y DX DY [DX DY ...]
//! erase @id | erase X Y W H
//! clear
//! answer "markdown" | answer #N "..." | answer X Y "..."
//! ```
//!
//! Options (in any order after geometry/text):
//! `@id` / `id=NAME`, `color=NAME|#RRGGBB[AA]` (or a bare colour name), `keep`,
//! `icon=NAME`, `width=N`, `speed=N|slow|normal|fast`, `straight`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Every drawing verb shape supported by the Freefall overlay specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DrawShape {
    Box,
    Highlight,
    Circle,
    Ellipse,
    Line,
    Arrow,
    Stroke,
    Step,
    Label,
    Card,
    Text,
    Pen,
    Marker,
    Erase,
    Answer,
}

impl DrawShape {
    /// All 15 drawing shapes in specification order.
    pub const ALL: [Self; 15] = [
        Self::Box,
        Self::Highlight,
        Self::Circle,
        Self::Ellipse,
        Self::Line,
        Self::Arrow,
        Self::Stroke,
        Self::Step,
        Self::Label,
        Self::Card,
        Self::Text,
        Self::Pen,
        Self::Marker,
        Self::Erase,
        Self::Answer,
    ];

    /// Canonical lowercase verb name for this shape.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Highlight => "highlight",
            Self::Circle => "circle",
            Self::Ellipse => "ellipse",
            Self::Line => "line",
            Self::Arrow => "arrow",
            Self::Stroke => "stroke",
            Self::Step => "step",
            Self::Label => "label",
            Self::Card => "card",
            Self::Text => "text",
            Self::Pen => "pen",
            Self::Marker => "marker",
            Self::Erase => "erase",
            Self::Answer => "answer",
        }
    }

    /// Parses a canonical lowercase shape verb (`"box"`, `"arrow"`, etc.).
    pub fn from_verb(verb: &str) -> Option<Self> {
        match verb {
            "box" => Some(Self::Box),
            "highlight" => Some(Self::Highlight),
            "circle" => Some(Self::Circle),
            "ellipse" => Some(Self::Ellipse),
            "line" => Some(Self::Line),
            "arrow" => Some(Self::Arrow),
            "stroke" => Some(Self::Stroke),
            "step" => Some(Self::Step),
            "label" => Some(Self::Label),
            "card" => Some(Self::Card),
            "text" => Some(Self::Text),
            "pen" => Some(Self::Pen),
            "marker" => Some(Self::Marker),
            "erase" => Some(Self::Erase),
            "answer" => Some(Self::Answer),
            _ => None,
        }
    }

    /// Parses a shape verb case-insensitively, resolving known aliases (e.g. `rect` -> `Box`).
    pub fn from_verb_or_alias(verb: &str) -> Option<Self> {
        canonical_draw_verb(verb).and_then(Self::from_verb)
    }

    /// Shapes that also accept `#N` (an element reference from the turn's accessibility table).
    pub const fn takes_element(self) -> bool {
        matches!(
            self,
            Self::Box
                | Self::Highlight
                | Self::Circle
                | Self::Ellipse
                | Self::Arrow
                | Self::Step
                | Self::Label
                | Self::Card
                | Self::Answer
        )
    }

    /// Shapes that accept an optional short quoted label.
    pub const fn takes_label(self) -> bool {
        matches!(
            self,
            Self::Box | Self::Highlight | Self::Circle | Self::Ellipse | Self::Arrow | Self::Step
        )
    }

    /// Shapes that require quoted text content.
    pub const fn needs_text(self) -> bool {
        matches!(self, Self::Label | Self::Card | Self::Text | Self::Answer)
    }

    /// Shapes that accept `width=N` (`1..=24` pt).
    pub const fn takes_width(self) -> bool {
        matches!(
            self,
            Self::Line
                | Self::Arrow
                | Self::Stroke
                | Self::Pen
                | Self::Marker
                | Self::Box
                | Self::Highlight
                | Self::Circle
                | Self::Ellipse
        )
    }

    /// Shapes that accept `icon=NAME` (SF Symbol / icon identifier).
    pub const fn takes_icon(self) -> bool {
        matches!(self, Self::Label | Self::Card | Self::Step | Self::Answer)
    }

    /// Shapes whose stroke animates at a configurable speed (`speed=slow|normal|fast|N`).
    pub const fn is_paced(self) -> bool {
        matches!(self, Self::Stroke | Self::Pen | Self::Marker)
    }

    /// Ink drawn at a pace with relative moves, with the companion moving along it.
    pub const fn is_ink(self) -> bool {
        matches!(self, Self::Pen | Self::Marker)
    }

    /// Whether this shape persists until explicitly dismissed or cleared by default.
    pub const fn is_persistent_by_default(self) -> bool {
        matches!(self, Self::Answer)
    }

    /// Exact integer argument count for fixed-arity coordinate shapes, if any.
    pub const fn fixed_num_count(self) -> Option<usize> {
        match self {
            Self::Box | Self::Highlight | Self::Ellipse | Self::Line | Self::Arrow => Some(4),
            Self::Circle => Some(3),
            Self::Label | Self::Card | Self::Text => Some(2),
            Self::Stroke | Self::Step | Self::Pen | Self::Marker | Self::Erase | Self::Answer => {
                None
            }
        }
    }

    /// Canonical usage error message when required geometry or text arguments are missing.
    pub const fn needs_message(self) -> &'static str {
        match self {
            Self::Box => "box needs X Y W H or #N",
            Self::Highlight => "highlight needs X Y W H",
            Self::Ellipse => "ellipse needs X Y W H or #N",
            Self::Circle => "circle needs X Y R",
            Self::Line => "line needs X1 Y1 X2 Y2",
            Self::Arrow => "arrow needs X1 Y1 X2 Y2",
            Self::Label => "label needs X Y \"text\" or #N \"text\"",
            Self::Card => "card needs X Y \"text\" or #N \"text\"",
            Self::Text => "text needs X Y \"text\"",
            Self::Stroke => "stroke needs 2-48 points: X1 Y1 X2 Y2 ...",
            Self::Pen => "pen needs X Y then moves DX DY",
            Self::Marker => "marker needs X Y then moves DX DY",
            Self::Step => "step needs K X Y or K #N",
            Self::Erase => "erase needs @id or X Y W H",
            Self::Answer => {
                "answer needs \"text\" (answer \"...\", answer #N \"...\", answer X Y \"...\")"
            }
        }
    }
}

impl fmt::Display for DrawShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing a [`DrawShape`] from an unknown string.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown draw shape '{0}'")]
pub struct ParseDrawShapeError(pub String);

impl FromStr for DrawShape {
    type Err = ParseDrawShapeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_verb(s).ok_or_else(|| ParseDrawShapeError(s.to_string()))
    }
}

/// Parsed, validated drawing specification ready for placement and overlay rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawSpec {
    pub shape: DrawShape,
    /// Frame pixels as written: `box`/`highlight`/`ellipse`/`erase` `X Y W H`,
    /// `circle` `X Y R`, `line`/`arrow` `X1 Y1 X2 Y2`, `stroke` `X1 Y1 X2 Y2 ...`,
    /// `pen`/`marker` `X Y DX DY ...`, `step`/`label`/`card`/`text`/`answer` `X Y`.
    /// Empty when anchored to `element` or for an unanchored `answer "..."`.
    #[serde(default)]
    pub nums: Vec<i32>,
    /// Optional `#N` element ID (`1..=100_000`) from the turn's UI element table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<u32>,
    /// Step badge number `K` (`1..=99`) for `step K ...`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    /// Label text, or the body text of `label`, `card`, `text`, and `answer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Optional `@id` identifier (`1..=24` `[A-Za-z0-9_-]`) for replacement or erasure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Normalized lowercase named colour or `#rrggbb` / `#rrggbbaa`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// Explicit `keep` option: drawing persists until erased or cleared instead of fading.
    #[serde(default)]
    pub keep: bool,
    /// Optional SF Symbol / icon identifier (`1..=48` `[a-z0-9.]`) for labels, cards, steps, answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    /// Optional stroke width (`1..=24` pt).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Optional animation speed in points per second (`50..=4000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<u32>,
    /// For `arrow`: draw straight instead of curved.
    #[serde(default)]
    pub straight: bool,
}

impl DrawSpec {
    /// Creates an empty [`DrawSpec`] for `shape` with default options.
    pub fn new(shape: DrawShape) -> Self {
        Self {
            shape,
            nums: Vec::new(),
            element: None,
            step: None,
            text: None,
            id: None,
            color: None,
            keep: false,
            icon: None,
            width: None,
            speed: None,
            straight: false,
        }
    }

    /// Builder: sets coordinate numbers.
    pub fn with_nums(mut self, nums: impl Into<Vec<i32>>) -> Self {
        self.nums = nums.into();
        self
    }

    /// Builder: sets element target `#N`.
    pub fn with_element(mut self, element: u32) -> Self {
        self.element = Some(element);
        self
    }

    /// Builder: sets step badge number `K`.
    pub fn with_step(mut self, step: u32) -> Self {
        self.step = Some(step);
        self
    }

    /// Builder: sets label or body text.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }

    /// Builder: sets drawing `@id`.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Builder: sets colour string.
    pub fn with_color(mut self, color: impl Into<String>) -> Self {
        self.color = Some(color.into());
        self
    }

    /// Builder: sets `keep` persistence flag.
    pub fn with_keep(mut self, keep: bool) -> Self {
        self.keep = keep;
        self
    }

    /// Builder: sets icon name.
    pub fn with_icon(mut self, icon: impl Into<String>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    /// Builder: sets stroke width in points.
    pub fn with_width(mut self, width: u32) -> Self {
        self.width = Some(width);
        self
    }

    /// Builder: sets paced ink speed in points per second.
    pub fn with_speed(mut self, speed: u32) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Builder: sets straight arrow flag.
    pub fn with_straight(mut self, straight: bool) -> Self {
        self.straight = straight;
        self
    }

    /// Returns `true` if this drawing stays on screen until dismissed/erased/cleared.
    ///
    /// Answers always persist until dismissed even without an explicit `keep` flag.
    pub const fn effective_keep(&self) -> bool {
        self.keep || self.shape.is_persistent_by_default()
    }

    /// Resolves this spec's colour into sRGB `[0.0..=1.0]` RGBA components (with alpha floor).
    pub fn resolved_color(&self) -> Option<RgbaColor> {
        DrawColor::rgba(self.color.as_deref())
    }

    /// Returns `true` for the v1 legacy ink shapes (`circle`, `arrow`, `highlight`)
    /// carrying only plain coordinates with no options, labels, or element references.
    pub fn is_legacy(&self) -> bool {
        matches!(
            self.shape,
            DrawShape::Circle | DrawShape::Arrow | DrawShape::Highlight
        ) && self.element.is_none()
            && self.step.is_none()
            && self.text.is_none()
            && self.id.is_none()
            && self.color.is_none()
            && !self.keep
            && self.icon.is_none()
            && self.width.is_none()
            && self.speed.is_none()
            && !self.straight
    }

    /// Returns the human-visible text carried by this drawing (label or body text), if any.
    pub fn text_of(&self) -> &str {
        self.text.as_deref().unwrap_or("")
    }

    /// Builds a [`DrawLifetime`] for this drawing starting at `start_secs`.
    pub fn lifetime(&self, start_secs: f64, life_secs: f64, draw_time_secs: f64) -> DrawLifetime {
        DrawLifetime::for_spec(self, start_secs, life_secs, draw_time_secs)
    }

    /// Formats this spec back into its canonical single-line DSL representation
    /// (mirror of `freefall/draw.py:format_line`).
    pub fn format_line(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::with_capacity(
            32 + self.nums.len() * 5 + self.text.as_ref().map_or(0, |t| t.len() + 3),
        );
        out.push_str(self.shape.as_str());
        if self.shape == DrawShape::Step
            && let Some(k) = self.step
        {
            let _ = write!(out, " {k}");
        }
        if let Some(el) = self.element {
            let _ = write!(out, " #{el}");
        } else {
            for n in &self.nums {
                let _ = write!(out, " {n}");
            }
        }
        if let Some(text) = &self.text
            && !text.is_empty()
        {
            out.push(' ');
            push_quoted_dsl_string(&mut out, text);
        }
        if let Some(id) = &self.id {
            out.push_str(" @");
            out.push_str(id);
        }
        if let Some(color) = &self.color {
            out.push_str(" color=");
            out.push_str(color);
        }
        if let Some(icon) = &self.icon {
            out.push_str(" icon=");
            out.push_str(icon);
        }
        if let Some(width) = self.width {
            let _ = write!(out, " width={width}");
        }
        if let Some(speed) = self.speed {
            let _ = write!(out, " speed={speed}");
        }
        if self.straight {
            out.push_str(" straight");
        }
        if self.keep {
            out.push_str(" keep");
        }
        out
    }

    /// Converts a drawing written on the normalized `0..=1000` grid into physical
    /// frame pixels for a `(width, height)` screenshot (mirror of `freefall/draw.py:to_frame`).
    ///
    /// Element-anchored drawings and unanchored answers carry no coordinates and are
    /// returned unchanged. Rejects lines/arrows whose endpoints collapse to one pixel,
    /// or `pen`/`marker` ink paths whose scaled moves all collapse to `(0, 0)`.
    pub fn to_frame_pixels(&self, width: i32, height: i32) -> Result<Self, String> {
        if self.element.is_some() || self.nums.is_empty() {
            return Ok(self.clone());
        }
        if width <= 0 || height <= 0 {
            return Err("frame dimensions must be positive".to_string());
        }
        let mut out = self.clone();
        match self.shape {
            DrawShape::Box | DrawShape::Highlight | DrawShape::Ellipse | DrawShape::Erase
                if self.nums.len() == 4 =>
            {
                let x = grid_to_px(self.nums[0], width);
                let y = grid_to_px(self.nums[1], height);
                let w = grid_len_to_px(self.nums[2], width).min((width - x).max(1));
                let h = grid_len_to_px(self.nums[3], height).min((height - y).max(1));
                out.nums[0] = x;
                out.nums[1] = y;
                out.nums[2] = w;
                out.nums[3] = h;
            }
            DrawShape::Circle if self.nums.len() == 3 => {
                let x = grid_to_px(self.nums[0], width);
                let y = grid_to_px(self.nums[1], height);
                let mean_side =
                    ((f64::from(width) + f64::from(height)) / 2.0).round_ties_even() as i32;
                let r = grid_len_to_px(self.nums[2], mean_side);
                out.nums[0] = x;
                out.nums[1] = y;
                out.nums[2] = r;
            }
            DrawShape::Line | DrawShape::Arrow if self.nums.len() == 4 => {
                let x1 = grid_to_px(self.nums[0], width);
                let y1 = grid_to_px(self.nums[1], height);
                let x2 = grid_to_px(self.nums[2], width);
                let y2 = grid_to_px(self.nums[3], height);
                if (x1, y1) == (x2, y2) {
                    return Err(format!(
                        "{} needs two different points in pixels",
                        self.shape.as_str()
                    ));
                }
                out.nums[0] = x1;
                out.nums[1] = y1;
                out.nums[2] = x2;
                out.nums[3] = y2;
            }
            DrawShape::Stroke => {
                out.nums.truncate(out.nums.len() & !1);
                for pair in out.nums.as_chunks_mut::<2>().0 {
                    pair[0] = grid_to_px(pair[0], width);
                    pair[1] = grid_to_px(pair[1], height);
                }
            }
            DrawShape::Pen | DrawShape::Marker if self.nums.len() >= 4 => {
                // Scale each cumulative endpoint before taking deltas so rounding
                // does not accumulate drift or push the path outside the frame.
                out.nums.truncate(out.nums.len() & !1);
                let mut gx = i64::from(out.nums[0]);
                let mut gy = i64::from(out.nums[1]);
                let mut x = grid_to_px(out.nums[0], width);
                let mut y = grid_to_px(out.nums[1], height);
                out.nums[0] = x;
                out.nums[1] = y;
                let mut any_nonzero = false;
                for pair in out.nums[2..].as_chunks_mut::<2>().0 {
                    gx += i64::from(pair[0]);
                    gy += i64::from(pair[1]);
                    let nx = grid_to_px(
                        gx.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                        width,
                    );
                    let ny = grid_to_px(
                        gy.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                        height,
                    );
                    let dx = nx - x;
                    let dy = ny - y;
                    if dx != 0 || dy != 0 {
                        any_nonzero = true;
                    }
                    pair[0] = dx;
                    pair[1] = dy;
                    x = nx;
                    y = ny;
                }
                if !any_nonzero {
                    return Err(format!(
                        "{} needs a path longer than one pixel",
                        self.shape.as_str()
                    ));
                }
            }
            DrawShape::Step
            | DrawShape::Label
            | DrawShape::Card
            | DrawShape::Text
            | DrawShape::Answer
                if self.nums.len() == 2 =>
            {
                out.nums[0] = grid_to_px(self.nums[0], width);
                out.nums[1] = grid_to_px(self.nums[1], height);
            }
            _ => {}
        }
        Ok(out)
    }
}

/// Limits, presets, named colours, and safety floors for Freefall drawings.
pub struct DrawLimits;

impl DrawLimits {
    pub const MAX_LABEL: usize = 120;
    pub const MAX_TEXT: usize = 120;
    pub const MAX_CARD: usize = 600;
    pub const MAX_ANSWER: usize = 4000;
    pub const MAX_STROKE_POINTS: usize = 48;
    pub const MAX_INK_MOVES: usize = 64;
    pub const MAX_STEP: u32 = 99;
    pub const MAX_WIDTH: u32 = 24;
    pub const MIN_SPEED: u32 = 50;
    pub const MAX_SPEED: u32 = 4000;
    pub const MAX_ELEMENT_ID: u32 = 100_000;
    /// Drawings allowed on screen at once (the oldest non-kept drawing is evicted first).
    pub const MAX_ON_SCREEN: usize = 24;
    /// Kept drawings allowed on screen simultaneously.
    pub const MAX_KEPT: usize = 8;
    /// Default seconds a non-kept drawing stays visible before fading out.
    pub const LIFE_SECS: f64 = 6.0;
    /// Default stroke draw-on duration in seconds for non-ink shapes.
    pub const DEFAULT_DRAW_TIME_SECS: f64 = 0.45;
    /// Fade-in duration in seconds.
    pub const FADE_IN_SECS: f64 = 0.15;
    /// Fade-out duration in seconds after `until_secs`.
    pub const FADE_OUT_SECS: f64 = 0.8;
    /// Lowest permitted alpha byte in `#RRGGBBAA` (`0x40` = 64 / 255 ~= 25.1%).
    pub const MIN_ALPHA: u8 = 0x40;

    /// Named ink pacing presets in points per second.
    pub const SPEED_PRESETS: &'static [(&'static str, u32)] =
        &[("slow", 300), ("normal", 700), ("fast", 1600)];

    /// Accepted named colours (Apple system palette).
    pub const COLORS: &'static [&'static str] = &[
        "red", "orange", "yellow", "green", "mint", "teal", "cyan", "blue", "indigo", "purple",
        "pink", "brown", "gray", "white", "black",
    ];

    /// Icons a drawing may never wear because they impersonate OS chrome.
    pub const REFUSED_ICONS: &'static [&'static str] = &["apple.logo", "applelogo"];

    /// Looks up a speed preset (`slow`, `normal`, `fast`) case-insensitively.
    pub fn speed_preset(name: &str) -> Option<u32> {
        Self::SPEED_PRESETS
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| *v)
    }

    /// Returns `true` if `name` is one of the 15 canonical lowercase colour names.
    pub fn is_named_color(name: &str) -> bool {
        Self::COLORS.contains(&name)
    }

    /// Returns `true` if `icon` is a refused system mark.
    pub fn is_refused_icon(icon: &str) -> bool {
        Self::REFUSED_ICONS.contains(&icon)
    }
}

/// sRGB colour components in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RgbaColor {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl RgbaColor {
    /// Constructs an [`RgbaColor`] from normalized `[0.0, 1.0]` components.
    pub const fn new(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self { r, g, b, a }
    }

    /// Converts to 8-bit `[r, g, b, a]` bytes rounded to nearest.
    pub fn to_u8_rgba(self) -> [u8; 4] {
        [
            (self.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.b.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.a.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }
}

/// Colour resolver for named colours and `#RRGGBB` / `#RRGGBBAA` hex specs.
pub struct DrawColor;

impl DrawColor {
    /// Named palette RGB hex values matching Freefall's `DrawColor.names`.
    pub const NAMED_RGB: &'static [(&'static str, u32)] = &[
        ("red", 0xFF3B30),
        ("orange", 0xFF9500),
        ("yellow", 0xFFCC00),
        ("green", 0x34C759),
        ("mint", 0x00C7BE),
        ("teal", 0x30B0C7),
        ("cyan", 0x32ADE6),
        ("blue", 0x007AFF),
        ("indigo", 0x5856D6),
        ("purple", 0xAF52DE),
        ("pink", 0xFF2D55),
        ("brown", 0xA2845E),
        ("gray", 0x8E8E93),
        ("white", 0xFFFFFF),
        ("black", 0x000000),
    ];

    /// Looks up the packed `0xRRGGBB` hex value for a named colour (case-insensitive).
    pub fn named_hex(name: &str) -> Option<u32> {
        Self::NAMED_RGB
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, rgb)| *rgb)
    }

    /// Parses a named colour or `#RRGGBB` / `#RRGGBBAA` string into normalized sRGB RGBA.
    ///
    /// Enforces [`DrawLimits::MIN_ALPHA`] (`0x40`) even if an unchecked hex colour reaches
    /// the renderer, so overlay marks are never rendered near-invisible.
    pub fn rgba(spec: Option<&str>) -> Option<RgbaColor> {
        let raw = spec?;
        if let Some(rgb) = Self::named_hex(raw) {
            return Some(Self::from_rgb_u32(rgb, 1.0));
        }
        let hex = raw.strip_prefix('#')?;
        match hex.len() {
            6 => {
                let rgb = u32::from_str_radix(hex, 16).ok()?;
                Some(Self::from_rgb_u32(rgb, 1.0))
            }
            8 => {
                let rgba = u32::from_str_radix(hex, 16).ok()?;
                let rgb = rgba >> 8;
                let alpha = ((rgba & 0xFF) as u8).max(DrawLimits::MIN_ALPHA);
                Some(Self::from_rgb_u32(rgb, f64::from(alpha) / 255.0))
            }
            _ => None,
        }
    }

    fn from_rgb_u32(rgb: u32, a: f64) -> RgbaColor {
        RgbaColor {
            r: f64::from((rgb >> 16) & 0xFF) / 255.0,
            g: f64::from((rgb >> 8) & 0xFF) / 255.0,
            b: f64::from(rgb & 0xFF) / 255.0,
            a,
        }
    }
}

/// Lifecycle timing and fade/draw-on interpolation for an active drawing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrawLifetime {
    /// Timestamp (seconds) when the drawing began appearing.
    pub start_secs: f64,
    /// Duration (seconds) over which the stroke animates in.
    pub draw_time_secs: f64,
    /// Timestamp (seconds) when fade-out begins; `f64::INFINITY` when kept.
    pub until_secs: f64,
}

impl DrawLifetime {
    /// Creates a lifetime for `spec` starting at `start_secs`.
    ///
    /// Drawings with `spec.keep == true` or `spec.shape == DrawShape::Answer` persist
    /// indefinitely (`until_secs = f64::INFINITY`) until explicitly erased or cleared.
    pub fn for_spec(spec: &DrawSpec, start_secs: f64, life_secs: f64, draw_time_secs: f64) -> Self {
        let until_secs = if spec.effective_keep() {
            f64::INFINITY
        } else {
            start_secs + draw_time_secs + life_secs
        };
        Self {
            start_secs,
            draw_time_secs,
            until_secs,
        }
    }

    /// Creates a lifetime using the standard Freefall defaults
    /// (`life = 6.0 s`, `draw_time = 0.45 s`).
    pub fn standard(spec: &DrawSpec, start_secs: f64) -> Self {
        Self::for_spec(
            spec,
            start_secs,
            DrawLimits::LIFE_SECS,
            DrawLimits::DEFAULT_DRAW_TIME_SECS,
        )
    }

    /// Returns `true` if this drawing does not auto-expire.
    pub fn is_kept(&self) -> bool {
        self.until_secs.is_infinite() && self.until_secs.is_sign_positive()
    }

    /// Opacity in `[0.0, 1.0]`: fades in over `0.15 s`, holds at `1.0`, then fades out
    /// over `0.8 s` starting at `until_secs` (or stays `1.0` forever when kept).
    pub fn opacity_at(&self, now_secs: f64) -> f64 {
        let in_k = ((now_secs - self.start_secs) / DrawLimits::FADE_IN_SECS).clamp(0.0, 1.0);
        let out_k = if self.is_kept() {
            1.0
        } else {
            ((self.until_secs + DrawLimits::FADE_OUT_SECS - now_secs) / DrawLimits::FADE_OUT_SECS)
                .clamp(0.0, 1.0)
        };
        in_k * out_k
    }

    /// Draw-on stroke progress in `[0.0, 1.0]`.
    ///
    /// Returns `1.0` immediately when `reduce_motion` is enabled or `draw_time_secs <= 0.0`.
    /// Paced shapes (`Pen`, `Marker`, `Stroke`) progress linearly; all other shapes use
    /// cubic ease-out `1 - (1 - u)^3`.
    pub fn progress_at(&self, now_secs: f64, shape: DrawShape, reduce_motion: bool) -> f64 {
        if reduce_motion || self.draw_time_secs <= 0.0 {
            return 1.0;
        }
        let u = ((now_secs - self.start_secs) / self.draw_time_secs).clamp(0.0, 1.0);
        if shape.is_ink() || shape == DrawShape::Stroke {
            u
        } else {
            1.0 - (1.0 - u).powi(3)
        }
    }

    /// Returns `true` once the drawing has completely faded out and can be expired.
    pub fn is_gone_at(&self, now_secs: f64) -> bool {
        now_secs > self.until_secs + DrawLimits::FADE_OUT_SECS
    }
}

/// Result of parsing a draw DSL line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawParseOutcome {
    /// A valid drawing specification (never mutates the OS).
    Draw(DrawSpec),
    /// `clear` command: removes all active overlay drawings.
    ClearInk,
    /// A malformed lowercase draw command rejected with an actionable reason.
    Rejected(String),
}

impl DrawParseOutcome {
    /// Returns the parsed [`DrawSpec`] if this outcome is [`DrawParseOutcome::Draw`].
    pub fn as_draw(&self) -> Option<&DrawSpec> {
        match self {
            Self::Draw(spec) => Some(spec),
            _ => None,
        }
    }

    /// Returns the rejection reason if this outcome is [`DrawParseOutcome::Rejected`].
    pub fn as_rejected(&self) -> Option<&str> {
        match self {
            Self::Rejected(reason) => Some(reason),
            _ => None,
        }
    }
}

/// Human-readable activity log summaries for executed draw commands (mirror of `DrawWords`).
pub struct DrawWords;

impl DrawWords {
    /// Produces a short past-tense summary (e.g. `Highlighted "Save"`, `Showed step 2`).
    pub fn done(spec: &DrawSpec) -> String {
        let prefix = match spec.shape {
            DrawShape::Box | DrawShape::Highlight => "Highlighted",
            DrawShape::Circle | DrawShape::Ellipse => "Circled",
            DrawShape::Line => "Drew a line",
            DrawShape::Arrow => "Drew an arrow",
            DrawShape::Stroke | DrawShape::Pen => "Drew",
            DrawShape::Marker => "Marked",
            DrawShape::Step => "",
            DrawShape::Label | DrawShape::Text => "Labelled",
            DrawShape::Card => return "Showed a note".to_string(),
            DrawShape::Erase => return "Erased a drawing".to_string(),
            DrawShape::Answer => return "Answered".to_string(),
        };
        let truncated = spec.text.as_deref().filter(|t| !t.is_empty()).map(|t| {
            match t.char_indices().nth(40) {
                Some((idx, _)) => &t[..idx],
                None => t,
            }
        });
        if spec.shape == DrawShape::Step {
            let step = spec.step.unwrap_or(1);
            return match truncated {
                Some(t) => format!("Showed step {step} \"{t}\""),
                None => format!("Showed step {step}"),
            };
        }
        match truncated {
            Some(t) => {
                let mut out = String::with_capacity(prefix.len() + t.len() + 3);
                out.push_str(prefix);
                out.push_str(" \"");
                out.push_str(t);
                out.push('"');
                out
            }
            None => prefix.to_string(),
        }
    }
}

/// Brain-side rate limiter and kept-slot tracker for outgoing draw commands
/// (mirror of `freefall/draw.py:DrawBudget`).
#[derive(Debug, Clone, PartialEq)]
pub struct DrawBudget {
    pub per_turn: usize,
    pub per_window: usize,
    pub window_secs: f64,
    pub max_kept: usize,
    pub answers_per_turn: usize,
    times: Vec<f64>,
    turn_count: usize,
    turn_answers: usize,
    kept_named: HashSet<String>,
    kept_anonymous: usize,
}

impl Default for DrawBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawBudget {
    /// Creates a budget with Freefall's standard limits:
    /// 12/turn, 24 per 10 s window, 8 kept drawings, 2 answer cards per turn.
    pub fn new() -> Self {
        Self {
            per_turn: 12,
            per_window: 24,
            window_secs: 10.0,
            max_kept: DrawLimits::MAX_KEPT,
            answers_per_turn: 2,
            times: Vec::new(),
            turn_count: 0,
            turn_answers: 0,
            kept_named: HashSet::new(),
            kept_anonymous: 0,
        }
    }

    /// Resets per-turn counters at the start of a new model turn.
    pub fn new_turn(&mut self) {
        self.turn_count = 0;
        self.turn_answers = 0;
    }

    /// Number of currently tracked kept drawings (named + anonymous).
    pub fn kept_count(&self) -> usize {
        self.kept_named.len() + self.kept_anonymous
    }

    /// Validates and records an outgoing draw command (`None` = `clear`, `Some(spec)` = draw).
    ///
    /// Returns `Ok(())` when allowed (updating counters), or `Err(reason)` when refused.
    pub fn check(&mut self, spec: Option<&DrawSpec>, now_secs: f64) -> Result<(), String> {
        let Some(spec) = spec else {
            // `clear` frees all kept slots immediately.
            self.cleared();
            return Ok(());
        };
        if spec.shape == DrawShape::Erase {
            if let Some(id) = &spec.id {
                self.kept_named.remove(id);
            }
            return Ok(());
        }

        self.times.retain(|&t| now_secs - t < self.window_secs);
        if self.turn_count >= self.per_turn {
            return Err(format!(
                "too many drawings this turn (at most {}); clear or erase first",
                self.per_turn
            ));
        }
        if self.times.len() >= self.per_window {
            return Err(format!(
                "drawing too fast (at most {} in {:.0} s)",
                self.per_window, self.window_secs
            ));
        }
        if spec.shape == DrawShape::Answer && self.turn_answers >= self.answers_per_turn {
            return Err(format!(
                "at most {} answer cards per turn",
                self.answers_per_turn
            ));
        }

        if spec.keep {
            let already_kept = spec
                .id
                .as_deref()
                .is_some_and(|id| self.kept_named.contains(id));
            if !already_kept && self.kept_count() >= self.max_kept {
                return Err(format!(
                    "at most {} kept drawings; erase or clear first",
                    self.max_kept
                ));
            }
            if let Some(id) = &spec.id {
                self.kept_named.insert(id.clone());
            } else {
                self.kept_anonymous += 1;
            }
        } else if let Some(id) = &spec.id {
            // Redrawn with the same @id without `keep`: it fades now.
            self.kept_named.remove(id);
        }

        self.turn_count += 1;
        if spec.shape == DrawShape::Answer {
            self.turn_answers += 1;
        }
        self.times.push(now_secs);
        Ok(())
    }

    /// Called when the user clears all drawings (e.g. via Esc or menu).
    pub fn cleared(&mut self) {
        self.kept_named.clear();
        self.kept_anonymous = 0;
    }

    /// Releases a kept slot if a counted line was subsequently rejected by a gate or client.
    pub fn release(&mut self, spec: &DrawSpec) {
        if !spec.keep || spec.shape == DrawShape::Erase {
            return;
        }
        if let Some(id) = &spec.id {
            self.kept_named.remove(id);
        } else if self.kept_anonymous > 0 {
            self.kept_anonymous -= 1;
        }
    }

    /// Releases kept slots when drawings are dismissed on the overlay.
    pub fn dismissed(&mut self, ids: &[String]) {
        if !ids.is_empty() {
            for id in ids {
                self.kept_named.remove(id);
            }
        } else if self.kept_anonymous > 0 {
            self.kept_anonymous -= 1;
        }
    }
}

/// Overlay feedback events reported back to the planner (mirror of `draw.py:feedback_line`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DrawEventKind {
    Cleared,
    Dismissed,
    Moved,
    Paused,
    Resumed,
}

impl DrawEventKind {
    /// Formats a planner feedback sentence for a client `draw.event`.
    pub fn feedback_line(self, ids: &[&str], by_user: bool) -> String {
        match self {
            Self::Cleared => {
                if by_user {
                    "The user cleared your drawings. Do not draw them again unless asked."
                        .to_string()
                } else {
                    "Your drawings were cleared.".to_string()
                }
            }
            Self::Paused => {
                "The user paused drawing: draw lines are not shown until they turn it back on. Answer with say."
                    .to_string()
            }
            Self::Resumed => "Drawing is back on.".to_string(),
            Self::Dismissed | Self::Moved => {
                let mut names_buf = String::new();
                let names: &str = if ids.is_empty() {
                    "a drawing"
                } else {
                    let cap = ids.iter().map(|id| id.len() + 3).sum();
                    names_buf.reserve(cap);
                    for (i, id) in ids.iter().enumerate() {
                        if i > 0 {
                            names_buf.push_str(", ");
                        }
                        names_buf.push('@');
                        names_buf.push_str(id);
                    }
                    &names_buf
                };
                match self {
                    Self::Dismissed => {
                        if by_user {
                            format!(
                                "The user dismissed {names}. Do not draw it again unless asked."
                            )
                        } else {
                            format!("The client removed {names}.")
                        }
                    }
                    Self::Moved => {
                        format!(
                            "{names} moved with its window or element: the screen changed, look again before clicking."
                        )
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// Stateless parser and validator for Freefall draw DSL lines.
pub struct DrawParser;

impl DrawParser {
    /// Every accepted canonical draw verb (`DrawShape` names + `"clear"`).
    pub const VERBS: &'static [&'static str] = &[
        "box",
        "highlight",
        "circle",
        "ellipse",
        "line",
        "arrow",
        "stroke",
        "step",
        "label",
        "card",
        "text",
        "pen",
        "marker",
        "erase",
        "answer",
        "clear",
    ];

    /// Accepted verb aliases mapped to their canonical draw verb.
    pub const ALIASES: &'static [(&'static str, &'static str)] = &[
        ("rect", "box"),
        ("rectangle", "box"),
        ("oval", "ellipse"),
        ("polyline", "stroke"),
        ("highlighter", "marker"),
        ("badge", "step"),
        ("eraser", "erase"),
        ("callout", "card"),
    ];

    /// Resolves a lowercased verb alias to its canonical verb (or returns `verb` unchanged).
    pub fn resolve_alias(verb: &str) -> &str {
        Self::ALIASES
            .iter()
            .find(|(alias, _)| *alias == verb)
            .map_or(verb, |(_, canonical)| *canonical)
    }

    /// Returns `true` if `verb` (lowercased, already de-aliased) is a draw verb.
    pub fn is_draw_verb(verb: &str) -> bool {
        Self::VERBS.contains(&verb)
    }

    /// Returns `true` if `s` asks the user to enter/provide a credential or verification code.
    ///
    /// Mirror of `DrawParser.asksForSecret` / `draw._ASKS_SECRET`.
    pub fn asks_for_secret(s: &str) -> bool {
        patterns().asks_secret.is_match(s)
    }

    /// Strips markdown links `[text](url)` -> `text` and autolinks `<scheme:...>` -> `scheme:...`.
    ///
    /// Nothing on the overlay is a clickable hyperlink (mirror of `DrawParser.stripLinks`).
    pub fn strip_links(s: &str) -> String {
        let has_md = s.contains("](");
        let has_auto = s.as_bytes().contains(&b'<');
        if !has_md && !has_auto {
            return s.to_string();
        }
        let pats = patterns();
        if has_md && has_auto {
            let pass1 = replace_with_group1(&pats.md_link, s);
            replace_with_group1(&pats.autolink, &pass1)
        } else if has_md {
            replace_with_group1(&pats.md_link, s)
        } else {
            replace_with_group1(&pats.autolink, s)
        }
    }

    /// Splits `rest` on spaces, tabs, newlines, and commas outside single/double quotes.
    ///
    /// Returns `None` if a quoted string is never closed (mirror of `DrawParser.tokens`).
    pub fn tokenize(rest: &str) -> Option<Vec<String>> {
        tokenize_slices(rest).map(|toks| toks.into_iter().map(str::to_string).collect())
    }

    /// Parses one raw DSL line (handling smart quotes, bullets/numbering, backticks,
    /// call syntax `box(10, 10, 50, 20)`, aliases, and optional `ink ` prefix).
    ///
    /// Returns `None` for blank lines, comments, non-draw verbs, and capitalized prose
    /// (e.g. `"Label the field"`, `"Step 1: open settings"`).
    pub fn parse_line(
        line: &str,
        width: Option<i32>,
        height: Option<i32>,
    ) -> Option<DrawParseOutcome> {
        let cleaned = clean_line(line);
        if cleaned.is_empty() || cleaned.starts_with('#') || cleaned.starts_with("//") {
            return None;
        }
        let verb_len = cleaned
            .bytes()
            .take_while(|b| b.is_ascii_alphabetic() || *b == b'_')
            .count();
        if verb_len == 0 {
            return None;
        }
        let verb_word = &cleaned[..verb_len];
        let after_verb = &cleaned[verb_len..];
        if after_verb
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        let mut rest = after_verb.trim_matches(|c| c == ' ' || c == '\t');

        let in_bounds = |x: i32, y: i32| -> bool {
            match (width, height) {
                (Some(w), Some(h)) => x >= 0 && x < w && y >= 0 && y < h,
                _ => x >= 0 && y >= 0,
            }
        };

        let is_ink = verb_word.eq_ignore_ascii_case("ink");
        let verb = if is_ink {
            let sub_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphabetic() || *b == b'_')
                .count();
            let sub_word = &rest[..sub_len];
            let sub_after = &rest[sub_len..];
            let boundary_ok = sub_after
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric());
            let Some(sub_verb) = (sub_len > 0 && boundary_ok)
                .then(|| canonical_draw_verb(sub_word))
                .flatten()
            else {
                return if verb_word.chars().next().is_some_and(|c| c.is_uppercase()) {
                    None
                } else {
                    Some(DrawParseOutcome::Rejected(
                        "ink needs a shape: box, circle, arrow, line, pen, clear...".to_string(),
                    ))
                };
            };
            rest = sub_after.trim_matches(|c| c == ' ' || c == '\t');
            sub_verb
        } else {
            canonical_draw_verb(verb_word)?
        };
        let effective_word = if is_ink { "ink" } else { verb_word };
        Self::parse_verb(verb, effective_word, rest, width, height, in_bounds)
    }

    /// Parses one draw line whose `verb` is already lowercased and de-aliased.
    ///
    /// Mirror of `DrawParser.parse(verb:verbWord:rest:width:height:inBounds:)`.
    /// Returns `None` for prose (e.g. `"Label the field"`).
    pub fn parse_verb<F>(
        verb: &str,
        verb_word: &str,
        rest: &str,
        width: Option<i32>,
        height: Option<i32>,
        in_bounds: F,
    ) -> Option<DrawParseOutcome>
    where
        F: Fn(i32, i32) -> bool,
    {
        let prose_ok = verb_word.chars().next().is_some_and(|c| c.is_uppercase());
        let bad = |reason: String| -> Option<DrawParseOutcome> {
            if prose_ok {
                None
            } else {
                Some(DrawParseOutcome::Rejected(reason))
            }
        };

        if verb == "clear" {
            return if rest.is_empty() {
                Some(DrawParseOutcome::ClearInk)
            } else {
                None
            };
        }

        let shape = DrawShape::from_verb(verb)?;
        let mut owned_answer = String::new();
        let Some(mut toks) = tokenize_slices(rest) else {
            return bad("unterminated quoted string".to_string());
        };

        if shape == DrawShape::Answer
            && let Some(first_tok) = toks.first_mut()
            && let Some(stripped) = first_tok.strip_prefix(':')
        {
            *first_tok = stripped;
            if toks[0].is_empty() {
                toks.remove(0);
            }
        }

        let first = toks.first().copied().unwrap_or("");
        let mut starts = !first.is_empty()
            && (parse_number(first).is_some()
                || parse_element_ref(first).is_some()
                || is_quoted(first)
                || (shape == DrawShape::Erase && first.starts_with('@')));

        if shape == DrawShape::Answer && !toks.is_empty() && !starts && !prose_ok {
            // `answer The menu is at the top` (lowercase verb): the rest is the text.
            let mut body = rest.trim_matches(|c| c == ' ' || c == '\t');
            if let Some(stripped) = body.strip_prefix(':') {
                body = stripped.trim_matches(|c| c == ' ' || c == '\t');
            }
            owned_answer.reserve(body.len() + 2);
            owned_answer.push('"');
            for ch in body.chars() {
                if ch == '"' {
                    owned_answer.push_str("\\\"");
                } else {
                    owned_answer.push(ch);
                }
            }
            owned_answer.push('"');
            toks.clear();
            toks.push(owned_answer.as_str());
            starts = true;
        }

        if !starts {
            return None;
        }

        let mut spec = DrawSpec::new(shape);
        let mut i = 0usize;
        let mut nums: Vec<i32> = Vec::new();

        if shape == DrawShape::Step {
            let Some(k) = parse_number(toks[0]) else {
                return bad(shape.needs_message().to_string());
            };
            if !(1..=DrawLimits::MAX_STEP as i32).contains(&k) {
                return bad(format!("step number must be 1-{}", DrawLimits::MAX_STEP));
            }
            spec.step = Some(k as u32);
            i = 1;
        }

        if i < toks.len()
            && let Some(n) = parse_element_ref(toks[i])
        {
            if !shape.takes_element() {
                return bad(format!("{verb} takes coordinates, not #N"));
            }
            if !(1..=DrawLimits::MAX_ELEMENT_ID).contains(&n) {
                return bad(format!("no element #{n} in the table"));
            }
            spec.element = Some(n);
            i += 1;
        } else {
            while i < toks.len() {
                if let Some(v) = parse_number(toks[i]) {
                    nums.push(v);
                    i += 1;
                } else {
                    break;
                }
            }
        }

        if i < toks.len() && is_quoted(toks[i]) {
            let parsed_text = match parse_text(toks[i], shape) {
                Ok(t) => t,
                Err(reason) => return bad(reason),
            };
            if !(shape.takes_label() || shape.needs_text()) {
                return bad(format!("{verb} takes no text"));
            }
            spec.text = Some(parsed_text);
            i += 1;
        }

        if let Err(reason) = parse_options(&mut spec, &toks[i..]) {
            return bad(reason);
        }

        if shape.needs_text() && spec.text.is_none() {
            return bad(shape.needs_message().to_string());
        }

        if spec.element.is_none()
            && let Err(reason) = validate_geometry(&mut spec, nums, width, height, &in_bounds)
        {
            return bad(reason);
        }

        if spec.text.as_deref() == Some("") {
            spec.text = None;
        }

        Some(DrawParseOutcome::Draw(spec))
    }
}

// ---------------------------------------------------------------------------
// Internal helpers & precompiled regexes
// ---------------------------------------------------------------------------

struct DrawPatterns {
    asks_secret: Regex,
    md_link: Regex,
    autolink: Regex,
}

fn patterns() -> &'static DrawPatterns {
    static PATS: OnceLock<DrawPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static draw regex-automata pattern");
        DrawPatterns {
            asks_secret: rx(
                r"(?i)\b(?:enter|type|give|send|share|tell|provide|paste|input|write|re-?enter|confirm|submit|say|read out|what(?:'s| is))\b[^.\n]{0,30}?\b(?:password|passcode|passphrase|pin|(?:verification|security|one[- ]time|2fa|login|sms|authentication) code)s?\b",
            ),
            md_link: rx(r"\[([^\]\n]*)\]\(([^)\n]*)\)"),
            autolink: rx(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>"),
        }
    })
}

fn replace_with_group1(re: &Regex, input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut last_end = 0usize;
    for caps in re.captures_iter(input) {
        if let Some(whole) = caps.get_match() {
            out.push_str(&input[last_end..whole.start()]);
            if let Some(g1) = caps.get_group(1) {
                out.push_str(&input[g1.range()]);
            }
            last_end = whole.end();
        }
    }
    out.push_str(&input[last_end..]);
    out
}

fn canonical_draw_verb(word: &str) -> Option<&'static str> {
    if word.len() > 11 {
        return None;
    }
    let mut buf = [0u8; 11];
    for (dst, &src) in buf.iter_mut().zip(word.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    let lower = std::str::from_utf8(&buf[..word.len()]).ok()?;
    let resolved = DrawParser::resolve_alias(lower);
    DrawParser::VERBS.iter().copied().find(|&v| v == resolved)
}

fn tokenize_slices(rest: &str) -> Option<Vec<&str>> {
    let bytes = rest.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b',' | b'\n' | b'\r') {
            i += 1;
        }
        if i >= bytes.len() {
            return Some(out);
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q = bytes[i];
            let mut j = i + 1;
            let mut closed = false;
            while j < bytes.len() {
                if bytes[j] == b'\\' {
                    j += 1;
                    if j < bytes.len() {
                        j += rest[j..].chars().next().map_or(0, char::len_utf8);
                    }
                    continue;
                }
                if bytes[j] == q {
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed || j >= bytes.len() {
                return None;
            }
            out.push(&rest[i..=j]);
            i = j + 1;
        } else {
            let mut j = i;
            while j < bytes.len()
                && !matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r' | b',' | b'"' | b'\'')
            {
                j += 1;
            }
            out.push(&rest[i..j]);
            i = j;
        }
    }
    Some(out)
}

fn replace_smart_quotes(s: &str) -> Cow<'_, str> {
    if s.is_ascii()
        || !s.chars().any(|c| {
            matches!(
                c,
                '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2018}' | '\u{2019}'
            )
        })
    {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\u{201C}' | '\u{201D}' | '\u{201E}' => out.push('"'),
            '\u{2018}' | '\u{2019}' => out.push('\''),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

fn clean_line(line: &str) -> Cow<'_, str> {
    let mut s = line.trim_matches(|c| c == ' ' || c == '\t');

    // Strip a leading bullet (`- * • >`) or list number (`1. ` / `1) `), then any wrapping backticks.
    if let Some(rest) = strip_list_prefix(s) {
        s = rest;
    }
    s = s.trim_matches('`').trim_matches(|c| c == ' ' || c == '\t');

    // Call syntax `box(10, 10, 50, 20);` -> `box 10, 10, 50, 20`
    let trimmed_semi = s.strip_suffix(';').unwrap_or(s).trim_end();
    if trimmed_semi.ends_with(')')
        && let Some(open) = trimmed_semi.find('(')
    {
        let prefix = &trimmed_semi[..open];
        if !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_') {
            let inner = &trimmed_semi[open + 1..trimmed_semi.len() - 1];
            let inner_replaced = replace_smart_quotes(inner);
            let mut out = String::with_capacity(prefix.len() + 1 + inner_replaced.len());
            out.push_str(prefix);
            out.push(' ');
            out.push_str(&inner_replaced);
            return Cow::Owned(out);
        }
    }
    replace_smart_quotes(s)
}

fn strip_list_prefix(s: &str) -> Option<&str> {
    // Bullets: `[-*•>]+\s*`
    let first = s.chars().next()?;
    if matches!(first, '-' | '*' | '\u{2022}' | '>') {
        let rest = s.trim_start_matches(['-', '*', '\u{2022}', '>']);
        return Some(rest.trim_start_matches(|c: char| c.is_whitespace()));
    }
    // Numbered list: `\d+[.)]\s+`
    let digit_end = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_end > 0 {
        let after_digits = &s[digit_end..];
        if let Some(after_punct) = after_digits
            .strip_prefix('.')
            .or_else(|| after_digits.strip_prefix(')'))
        {
            let after_ws = after_punct.trim_start_matches(|c: char| c.is_whitespace());
            if after_ws.len() < after_punct.len() {
                return Some(after_ws);
            }
        }
    }
    None
}

fn is_quoted(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() >= 2
        && (bytes[0] == b'"' || bytes[0] == b'\'')
        && bytes[bytes.len() - 1] == bytes[0]
}

fn unquote(text: &str) -> Cow<'_, str> {
    let s = text.trim_matches(|c| c == ' ' || c == '\t');
    if !is_quoted(s) {
        return Cow::Borrowed(s);
    }
    let inner = &s[1..s.len() - 1];
    if !inner.as_bytes().contains(&b'\\') {
        return Cow::Borrowed(inner);
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    c @ ('"' | '\'' | '\\') => out.push(c),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push('\\');
            }
            continue;
        }
        out.push(ch);
    }
    Cow::Owned(out)
}

fn push_quoted_dsl_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn is_number_str(t: &str) -> bool {
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut idx = 0;
    if bytes[idx] == b'-' {
        idx += 1;
    }
    let int_start = idx;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == int_start {
        return false;
    }
    if idx == bytes.len() {
        return true;
    }
    if bytes[idx] != b'.' {
        return false;
    }
    idx += 1;
    let frac_start = idx;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    idx > frac_start && idx == bytes.len()
}

fn parse_number(t: &str) -> Option<i32> {
    if !is_number_str(t) {
        return None;
    }
    if !t.as_bytes().contains(&b'.') {
        return t.parse::<i32>().ok();
    }
    let d: f64 = t.parse().ok()?;
    if !d.is_finite() || d < f64::from(i32::MIN) || d > f64::from(i32::MAX) {
        return None;
    }
    Some(d.round_ties_even() as i32)
}

fn parse_element_ref(t: &str) -> Option<u32> {
    let digits = t.strip_prefix('#')?;
    if digits.is_empty() || digits.len() > 6 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn is_printable(s: &str, allow_newlines: bool) -> bool {
    !s.chars()
        .any(|c| c.is_control() && !(allow_newlines && matches!(c, '\n' | '\t')))
}

fn secret_refusal(shape: DrawShape) -> String {
    format!(
        "{} text asks for a password or code: Freefall never asks for one on screen",
        shape.as_str()
    )
}

fn parse_text(raw: &str, shape: DrawShape) -> Result<String, String> {
    let t = unquote(raw);
    if matches!(shape, DrawShape::Card | DrawShape::Answer) {
        let limit = if shape == DrawShape::Card {
            DrawLimits::MAX_CARD
        } else {
            DrawLimits::MAX_ANSWER
        };
        let s = t.trim();
        if s.is_empty() {
            return Err(format!("{} needs text", shape.as_str()));
        }
        if s.chars().count() > limit {
            return Err(format!("{} text longer than {limit} chars", shape.as_str()));
        }
        if !is_printable(s, true) {
            return Err(format!("{} text has control characters", shape.as_str()));
        }
        let plain = DrawParser::strip_links(s);
        if DrawParser::asks_for_secret(&plain) {
            return Err(secret_refusal(shape));
        }
        return Ok(plain);
    }

    let mut s = String::with_capacity(t.len());
    for (idx, part) in t.split_whitespace().enumerate() {
        if idx > 0 {
            s.push(' ');
        }
        s.push_str(part);
    }
    let limit = if shape == DrawShape::Text {
        DrawLimits::MAX_TEXT
    } else {
        DrawLimits::MAX_LABEL
    };
    if shape.needs_text() && s.is_empty() {
        return Err(format!("{} needs text", shape.as_str()));
    }
    if s.chars().count() > limit || !is_printable(&s, false) {
        return Err(format!(
            "{} text must be 1-{limit} printable chars on one line",
            shape.as_str()
        ));
    }
    if DrawParser::asks_for_secret(&s) {
        return Err(secret_refusal(shape));
    }
    Ok(s)
}

fn is_valid_id(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 24
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_valid_hex_color(c: &str) -> bool {
    let Some(hex) = c.strip_prefix('#') else {
        return false;
    };
    (hex.len() == 6 || hex.len() == 8) && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_valid_icon(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 48
        && value
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.')
}

fn parse_options(spec: &mut DrawSpec, opts: &[&str]) -> Result<(), String> {
    let verb = spec.shape.as_str();
    for &o in opts {
        let (raw_key, value_opt) = match o.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (o, None),
        };
        let eq = value_opt.is_some();
        let value = value_opt.unwrap_or("");

        if o.starts_with('@') || (raw_key.eq_ignore_ascii_case("id") && eq) {
            let name = o.strip_prefix('@').unwrap_or(value);
            if !is_valid_id(name) {
                return Err(format!("bad id '{o}': 1-24 letters, digits, - or _"));
            }
            spec.id = Some(name.to_string());
        } else if raw_key.eq_ignore_ascii_case("keep") && !eq {
            spec.keep = true;
        } else if raw_key.eq_ignore_ascii_case("straight") && !eq && spec.shape == DrawShape::Arrow
        {
            spec.straight = true;
        } else if (raw_key.eq_ignore_ascii_case("color") || raw_key.eq_ignore_ascii_case("colour"))
            && eq
        {
            if let Some(&named) = DrawLimits::COLORS
                .iter()
                .find(|name| name.eq_ignore_ascii_case(value))
            {
                spec.color = Some(named.to_string());
            } else if is_valid_hex_color(value) {
                if value.len() == 9 {
                    let alpha = u8::from_str_radix(&value[7..9], 16).unwrap_or(0);
                    if alpha < DrawLimits::MIN_ALPHA {
                        return Err(format!(
                            "color '{value}' is nearly invisible: alpha at least {:02x}",
                            DrawLimits::MIN_ALPHA
                        ));
                    }
                }
                spec.color = Some(value.to_ascii_lowercase());
            } else {
                return Err(format!(
                    "unknown color '{value}': use a name (red, orange, yellow, green, mint, teal...) or #RRGGBB"
                ));
            }
        } else if !eq
            && let Some(&named) = DrawLimits::COLORS
                .iter()
                .find(|name| name.eq_ignore_ascii_case(raw_key))
        {
            spec.color = Some(named.to_string());
        } else if raw_key.eq_ignore_ascii_case("icon") && eq && spec.shape.takes_icon() {
            if !is_valid_icon(value) {
                return Err(format!(
                    "bad icon '{value}': an SF Symbol name like star.fill"
                ));
            }
            if DrawLimits::is_refused_icon(value) {
                return Err(format!(
                    "icon '{value}' is not allowed: a drawing never wears the system's marks"
                ));
            }
            spec.icon = Some(value.to_string());
        } else if raw_key.eq_ignore_ascii_case("width") && eq && spec.shape.takes_width() {
            let Some(w) = parse_number(value) else {
                return Err(format!("width must be 1-{}", DrawLimits::MAX_WIDTH));
            };
            if !(1..=DrawLimits::MAX_WIDTH as i32).contains(&w) {
                return Err(format!("width must be 1-{}", DrawLimits::MAX_WIDTH));
            }
            spec.width = Some(w as u32);
        } else if raw_key.eq_ignore_ascii_case("speed") && eq && spec.shape.is_paced() {
            let parsed_speed = DrawLimits::speed_preset(value)
                .or_else(|| parse_number(value).and_then(|v| u32::try_from(v).ok()));
            let Some(s) = parsed_speed else {
                return Err(format!(
                    "speed must be slow, normal, fast or {}-{}",
                    DrawLimits::MIN_SPEED,
                    DrawLimits::MAX_SPEED
                ));
            };
            if !(DrawLimits::MIN_SPEED..=DrawLimits::MAX_SPEED).contains(&s) {
                return Err(format!(
                    "speed must be slow, normal, fast or {}-{}",
                    DrawLimits::MIN_SPEED,
                    DrawLimits::MAX_SPEED
                ));
            }
            spec.speed = Some(s);
        } else {
            return Err(format!("unknown {verb} option '{o}'"));
        }
    }
    Ok(())
}

fn validate_geometry<F>(
    spec: &mut DrawSpec,
    nums: Vec<i32>,
    width: Option<i32>,
    height: Option<i32>,
    in_bounds: &F,
) -> Result<(), String>
where
    F: Fn(i32, i32) -> bool,
{
    let shape = spec.shape;
    let verb = shape.as_str();
    let n = nums.len();

    if let Some(expected) = shape.fixed_num_count() {
        if n != expected {
            return Err(shape.needs_message().to_string());
        }
    } else {
        match shape {
            DrawShape::Step => {
                if n != 2 {
                    return Err(shape.needs_message().to_string());
                }
            }
            DrawShape::Stroke => {
                if !n.is_multiple_of(2) || !(4..=2 * DrawLimits::MAX_STROKE_POINTS).contains(&n) {
                    return Err(shape.needs_message().to_string());
                }
            }
            DrawShape::Pen | DrawShape::Marker => {
                if !n.is_multiple_of(2) || !(4..=2 + 2 * DrawLimits::MAX_INK_MOVES).contains(&n) {
                    return Err(format!(
                        "{verb} needs X Y then 1-{} moves DX DY",
                        DrawLimits::MAX_INK_MOVES
                    ));
                }
            }
            DrawShape::Erase => {
                let id_only = n == 0
                    && spec.id.is_some()
                    && spec.color.is_none()
                    && !spec.keep
                    && spec.icon.is_none()
                    && spec.width.is_none()
                    && spec.speed.is_none()
                    && !spec.straight;
                let rect_only = n == 4
                    && spec.id.is_none()
                    && spec.color.is_none()
                    && !spec.keep
                    && spec.icon.is_none()
                    && spec.width.is_none()
                    && spec.speed.is_none()
                    && !spec.straight;
                if !id_only && !rect_only {
                    return Err(shape.needs_message().to_string());
                }
            }
            DrawShape::Answer if n != 0 && n != 2 => {
                return Err(shape.needs_message().to_string());
            }
            _ => {}
        }
    }

    match shape {
        DrawShape::Box | DrawShape::Highlight | DrawShape::Ellipse => {
            check_rect(
                verb, nums[0], nums[1], nums[2], nums[3], width, height, in_bounds,
            )?;
        }
        DrawShape::Erase if n == 4 => {
            check_rect(
                verb, nums[0], nums[1], nums[2], nums[3], width, height, in_bounds,
            )?;
        }
        DrawShape::Circle => {
            let (x, y, r) = (nums[0], nums[1], nums[2]);
            if !in_bounds(x, y) {
                return Err(format!("circle centre {x},{y} outside screenshot"));
            }
            if r <= 0 {
                return Err("circle needs a positive R".to_string());
            }
            if let (Some(w), Some(h)) = (width, height)
                && r > w.max(h)
            {
                return Err("circle R larger than the screenshot".to_string());
            }
        }
        DrawShape::Line | DrawShape::Arrow => {
            let (x1, y1, x2, y2) = (nums[0], nums[1], nums[2], nums[3]);
            if !(in_bounds(x1, y1) && in_bounds(x2, y2)) {
                return Err(format!("{verb} point outside screenshot"));
            }
            if x1 == x2 && y1 == y2 {
                return Err(format!("{verb} needs two different points"));
            }
        }
        DrawShape::Stroke => {
            for pair in nums.as_chunks::<2>().0 {
                if !in_bounds(pair[0], pair[1]) {
                    return Err("stroke point outside screenshot".to_string());
                }
            }
        }
        DrawShape::Pen | DrawShape::Marker => {
            let mut cx = i64::from(nums[0]);
            let mut cy = i64::from(nums[1]);
            if !in_bounds(nums[0], nums[1]) {
                return Err(format!("{verb} start {cx},{cy} outside screenshot"));
            }
            for pair in nums[2..].as_chunks::<2>().0 {
                cx += i64::from(pair[0]);
                cy += i64::from(pair[1]);
                let ok = i32::try_from(cx)
                    .ok()
                    .zip(i32::try_from(cy).ok())
                    .is_some_and(|(px, py)| in_bounds(px, py));
                if !ok {
                    return Err(format!("{verb} runs outside screenshot at {cx},{cy}"));
                }
            }
        }
        _ => {
            if n == 2 && !in_bounds(nums[0], nums[1]) {
                return Err(format!("{verb} {},{} outside screenshot", nums[0], nums[1]));
            }
        }
    }

    spec.nums = nums;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_rect<F>(
    verb: &str,
    x: i32,
    y: i32,
    bw: i32,
    bh: i32,
    width: Option<i32>,
    height: Option<i32>,
    in_bounds: &F,
) -> Result<(), String>
where
    F: Fn(i32, i32) -> bool,
{
    if !in_bounds(x, y) {
        return Err(format!("{verb} corner {x},{y} outside screenshot"));
    }
    if bw <= 0 || bh <= 0 {
        return Err(format!("{verb} needs positive W H"));
    }
    if let (Some(w), Some(h)) = (width, height)
        && (i64::from(x) + i64::from(bw) > i64::from(w)
            || i64::from(y) + i64::from(bh) > i64::from(h))
    {
        return Err(format!("{verb} {x},{y} {bw}x{bh} runs outside screenshot"));
    }
    Ok(())
}

fn grid_to_px(v: i32, size: i32) -> i32 {
    if size <= 1 {
        return 0;
    }
    let scaled = (f64::from(v) * f64::from(size - 1) / 1000.0).round_ties_even() as i32;
    scaled.clamp(0, size - 1)
}

fn grid_len_to_px(v: i32, size: i32) -> i32 {
    let scaled = (f64::from(v) * f64::from(size) / 1000.0).round_ties_even() as i32;
    scaled.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_spec(line: &str) -> Option<DrawSpec> {
        match DrawParser::parse_line(line, Some(128), Some(96)) {
            Some(DrawParseOutcome::Draw(spec)) => Some(spec),
            _ => None,
        }
    }

    fn parse_rejected(line: &str) -> Option<String> {
        match DrawParser::parse_line(line, Some(128), Some(96)) {
            Some(DrawParseOutcome::Rejected(reason)) => Some(reason),
            _ => None,
        }
    }

    #[test]
    fn every_shape_parses() {
        assert_eq!(
            parse_spec(r#"box 10 10 50 20 "Save" @s color=red keep"#),
            Some(
                DrawSpec::new(DrawShape::Box)
                    .with_nums([10, 10, 50, 20])
                    .with_text("Save")
                    .with_id("s")
                    .with_color("red")
                    .with_keep(true)
            )
        );
        assert_eq!(
            parse_spec("rect 1 1 5 5"),
            Some(DrawSpec::new(DrawShape::Box).with_nums([1, 1, 5, 5]))
        );
        assert_eq!(
            parse_spec("highlight 2 3 10 12"),
            Some(DrawSpec::new(DrawShape::Highlight).with_nums([2, 3, 10, 12]))
        );
        assert_eq!(
            parse_spec("circle 40 40 15"),
            Some(DrawSpec::new(DrawShape::Circle).with_nums([40, 40, 15]))
        );
        assert_eq!(
            parse_spec("ellipse 10 10 30 20"),
            Some(DrawSpec::new(DrawShape::Ellipse).with_nums([10, 10, 30, 20]))
        );
        assert_eq!(
            parse_spec("oval 10 10 30 20"),
            Some(DrawSpec::new(DrawShape::Ellipse).with_nums([10, 10, 30, 20]))
        );
        assert_eq!(
            parse_spec("line 0 0 50 50 width=6"),
            Some(
                DrawSpec::new(DrawShape::Line)
                    .with_nums([0, 0, 50, 50])
                    .with_width(6)
            )
        );
        assert_eq!(
            parse_spec(r#"arrow 10 80 40 18 "Go" straight"#),
            Some(
                DrawSpec::new(DrawShape::Arrow)
                    .with_nums([10, 80, 40, 18])
                    .with_text("Go")
                    .with_straight(true)
            )
        );
        assert_eq!(
            parse_spec("stroke 1 1 20 20 40 5 speed=slow"),
            Some(
                DrawSpec::new(DrawShape::Stroke)
                    .with_nums([1, 1, 20, 20, 40, 5])
                    .with_speed(300)
            )
        );
        assert_eq!(
            parse_spec(r#"step 2 40 40 "Then this""#),
            Some(
                DrawSpec::new(DrawShape::Step)
                    .with_nums([40, 40])
                    .with_step(2)
                    .with_text("Then this")
            )
        );
        assert_eq!(
            parse_spec("step 3 #4"),
            Some(DrawSpec::new(DrawShape::Step).with_element(4).with_step(3))
        );
        assert_eq!(
            parse_spec(r#"label 30 30 "Here" icon=star.fill"#),
            Some(
                DrawSpec::new(DrawShape::Label)
                    .with_nums([30, 30])
                    .with_text("Here")
                    .with_icon("star.fill")
            )
        );
        assert_eq!(
            parse_spec(r#"card 30 30 "Line one\nLine two""#)
                .and_then(|s| s.text)
                .as_deref(),
            Some("Line one\nLine two")
        );
        assert_eq!(
            parse_spec(r#"text 10 10 "hi" blue"#),
            Some(
                DrawSpec::new(DrawShape::Text)
                    .with_nums([10, 10])
                    .with_text("hi")
                    .with_color("blue")
            )
        );
        assert_eq!(
            parse_spec("pen 10 10 20 0 0 20 speed=fast width=3"),
            Some(
                DrawSpec::new(DrawShape::Pen)
                    .with_nums([10, 10, 20, 0, 0, 20])
                    .with_width(3)
                    .with_speed(1600)
            )
        );
        assert_eq!(
            parse_spec("highlighter 5 5 40 0"),
            Some(DrawSpec::new(DrawShape::Marker).with_nums([5, 5, 40, 0]))
        );
        assert_eq!(
            parse_spec("erase @s"),
            Some(DrawSpec::new(DrawShape::Erase).with_id("s"))
        );
        assert_eq!(
            parse_spec("erase 0 0 10 10"),
            Some(DrawSpec::new(DrawShape::Erase).with_nums([0, 0, 10, 10]))
        );
        assert_eq!(
            parse_spec(r###"answer "## Steps\n1. Open\n2. Click""###)
                .and_then(|s| s.text)
                .as_deref(),
            Some("## Steps\n1. Open\n2. Click")
        );
        assert_eq!(
            parse_spec(r#"answer #2 "That one""#),
            Some(
                DrawSpec::new(DrawShape::Answer)
                    .with_element(2)
                    .with_text("That one")
            )
        );
        assert_eq!(
            parse_spec("answer the search is at the top")
                .and_then(|s| s.text)
                .as_deref(),
            Some("the search is at the top")
        );
        assert_eq!(
            parse_spec(r#"box #7 "Send" color=#ff3b30cc"#),
            Some(
                DrawSpec::new(DrawShape::Box)
                    .with_element(7)
                    .with_text("Send")
                    .with_color("#ff3b30cc")
            )
        );
        assert_eq!(
            parse_spec("ink box 1 1 5 5"),
            Some(DrawSpec::new(DrawShape::Box).with_nums([1, 1, 5, 5]))
        );
        assert_eq!(
            DrawParser::parse_line("clear", Some(128), Some(96)),
            Some(DrawParseOutcome::ClearInk)
        );
        assert_eq!(
            DrawParser::parse_line("ink clear", Some(128), Some(96)),
            Some(DrawParseOutcome::ClearInk)
        );
    }

    #[test]
    fn lenient_formatting_and_aliases() {
        assert_eq!(
            parse_spec("1. `rectangle(1, 2, 10, 20)`"),
            Some(DrawSpec::new(DrawShape::Box).with_nums([1, 2, 10, 20]))
        );
        assert_eq!(
            parse_spec("- badge 4 #9 \u{201C}Next\u{201D}"),
            Some(
                DrawSpec::new(DrawShape::Step)
                    .with_step(4)
                    .with_element(9)
                    .with_text("Next")
            )
        );
        assert_eq!(
            parse_spec(r#"callout 10 10 "Note" colour=teal id=note_1"#),
            Some(
                DrawSpec::new(DrawShape::Card)
                    .with_nums([10, 10])
                    .with_text("Note")
                    .with_color("teal")
                    .with_id("note_1")
            )
        );
        assert_eq!(
            parse_spec("polyline 1 1 5 5 10 10"),
            Some(DrawSpec::new(DrawShape::Stroke).with_nums([1, 1, 5, 5, 10, 10]))
        );
        assert_eq!(
            parse_spec("eraser @old"),
            Some(DrawSpec::new(DrawShape::Erase).with_id("old"))
        );
        assert_eq!(
            parse_spec("answer: it is in the sidebar")
                .and_then(|s| s.text)
                .as_deref(),
            Some("it is in the sidebar")
        );
    }

    #[test]
    fn links_become_plain_text() {
        assert_eq!(
            parse_spec(
                r#"answer "Open [the docs](https://evil.example/x) or <https://evil.example/y> now""#
            )
            .and_then(|s| s.text)
            .as_deref(),
            Some("Open the docs or https://evil.example/y now")
        );
        assert_eq!(
            parse_spec(r#"card 5 5 "See [here](javascript:alert(1)""#)
                .and_then(|s| s.text)
                .as_deref(),
            Some("See here")
        );
        assert_eq!(
            DrawParser::strip_links("no [link] here (ok)"),
            "no [link] here (ok)"
        );
    }

    #[test]
    fn drawn_words_never_ask_for_a_secret() {
        for line in [
            r#"label 5 5 "Enter your password""#,
            r#"answer "Please type the verification code we sent""#,
            r#"card 5 5 "Confirm your Apple ID passcode here""#,
            r#"text 5 5 "What is your PIN?""#,
            r#"box 1 1 5 5 "Re-enter password""#,
            r#"step 1 5 5 "Paste the 2FA code""#,
        ] {
            let reason =
                parse_rejected(line).unwrap_or_else(|| panic!("expected rejection: {line}"));
            assert!(
                reason.contains("password or code"),
                "{line} -> unexpected reason: {reason}"
            );
        }
        for line in [
            r#"label 5 5 "Password""#,
            r#"answer "Open Settings > Passwords to see saved logins""#,
            r#"box 1 1 5 5 "Password field""#,
            r#"answer "The code is in the README""#,
        ] {
            assert!(
                parse_spec(line).is_some(),
                "expected allowed benign line: {line}"
            );
        }
    }

    #[test]
    fn no_system_marks_and_no_invisible_colours() {
        assert!(
            parse_rejected(r#"label 5 5 "x" icon=apple.logo"#)
                .is_some_and(|r| r.contains("not allowed"))
        );
        assert!(
            parse_rejected(r#"label 5 5 "x" icon=applelogo"#)
                .is_some_and(|r| r.contains("not allowed"))
        );
        assert_eq!(
            parse_spec(r#"label 5 5 "x" icon=lock.fill"#)
                .and_then(|s| s.icon)
                .as_deref(),
            Some("lock.fill")
        );
        assert!(
            parse_rejected("box 1 1 5 5 color=#ff000010")
                .is_some_and(|r| r.contains("nearly invisible"))
        );
        assert_eq!(
            parse_spec("box 1 1 5 5 color=#ff000040")
                .and_then(|s| s.color)
                .as_deref(),
            Some("#ff000040")
        );
        // Whatever reaches the colour resolver is never fainter than MIN_ALPHA.
        let faint = DrawColor::rgba(Some("#ff000001")).expect("hex parses");
        assert!((faint.a - f64::from(DrawLimits::MIN_ALPHA) / 255.0).abs() < 1e-12);
    }

    #[test]
    fn prose_stays_prose() {
        for prose in [
            "Step 1: open settings",
            "Label the field",
            "Line 3 of the file",
            "Text me later",
            "Answer the question",
            "Erase the field",
            "Box it up",
            "Pen the note",
            "Clear the desktop",
            "Ink the paper",
        ] {
            assert_eq!(
                DrawParser::parse_line(prose, Some(128), Some(96)),
                None,
                "expected prose to return None: {prose}"
            );
        }
    }

    #[test]
    fn validation_rejects_invalid_geometry_and_options() {
        assert!(
            parse_rejected("box 100 90 50 20")
                .is_some_and(|r| r.contains("runs outside screenshot"))
        );
        assert!(parse_rejected("box 1 1 0 5").is_some_and(|r| r.contains("positive W H")));
        assert!(
            parse_rejected("pen 120 10 50 0")
                .is_some_and(|r| r.contains("runs outside screenshot at 170,10"))
        );
        assert!(parse_rejected("stroke 1 1").is_some_and(|r| r.contains("2-48 points")));
        assert!(
            parse_rejected("stroke 1 1 200 1").is_some_and(|r| r.contains("outside screenshot"))
        );
        assert!(
            parse_rejected("box 1 1 5 5 frobnicate")
                .is_some_and(|r| r.contains("unknown box option"))
        );
        assert!(
            parse_rejected("box 1 1 5 5 color=chartreuse")
                .is_some_and(|r| r.contains("unknown color"))
        );
        assert!(parse_rejected("box 1 1 5 5 @no!").is_some());
        assert!(parse_rejected("step 0 5 5").is_some_and(|r| r.contains("1-99")));
        assert!(parse_rejected("step 100 5 5").is_some_and(|r| r.contains("1-99")));
        assert!(parse_rejected("line 1 1 1 1").is_some_and(|r| r.contains("two different points")));
        assert!(parse_rejected("line #3").is_some_and(|r| r.contains("not #N")));
        assert!(parse_rejected("box #0").is_some_and(|r| r.contains("no element #0")));
        assert!(parse_rejected("label 5 5").is_some_and(|r| r.contains("label needs")));
        assert!(parse_rejected(&format!("label 5 5 \"{}\"", "x".repeat(121))).is_some());
        assert!(
            parse_rejected(&format!("answer \"{}\"", "x".repeat(4001)))
                .is_some_and(|r| r.contains("4000"))
        );
        assert!(
            parse_rejected(&format!("card 5 5 \"{}\"", "x".repeat(601)))
                .is_some_and(|r| r.contains("600"))
        );
        assert!(parse_rejected("erase 1 1 5 5 @x").is_some_and(|r| r.contains("erase needs")));
        assert_eq!(parse_rejected("width=30 box"), None);
        assert!(
            parse_rejected("line 0 0 5 5 width=30").is_some_and(|r| r.contains("width must be"))
        );
        assert!(parse_rejected("pen 1 1 2 2 speed=9").is_some_and(|r| r.contains("speed must be")));
        assert!(
            parse_rejected("box 1 1 5 5 speed=fast")
                .is_some_and(|r| r.contains("unknown box option"))
        );
        assert!(parse_rejected(r#"label 5 5 "open"#).is_some_and(|r| r.contains("unterminated")));
        assert!(
            parse_rejected(&format!("pen 1 1 {}", "1 0 ".repeat(65)))
                .is_some_and(|r| r.contains("1-64 moves"))
        );
        assert!(parse_rejected("circle 10 10 0").is_some_and(|r| r.contains("positive R")));
        assert!(
            parse_rejected("circle 10 10 200")
                .is_some_and(|r| r.contains("larger than the screenshot"))
        );
    }

    #[test]
    fn colors_and_lifetimes_match_spec() {
        let red = DrawColor::rgba(Some("RED")).expect("named red");
        assert!((red.r - 1.0).abs() < 1e-12);
        assert_eq!(red.to_u8_rgba(), [0xFF, 0x3B, 0x30, 0xFF]);

        let green = DrawColor::rgba(Some("#00ff00")).expect("hex green");
        assert_eq!(green, RgbaColor::new(0.0, 1.0, 0.0, 1.0));

        let blue_half = DrawColor::rgba(Some("#0000ff80")).expect("hex blue alpha");
        assert!((blue_half.b - 1.0).abs() < 1e-12);
        assert!((blue_half.a - 128.0 / 255.0).abs() < 1e-9);

        assert_eq!(DrawColor::rgba(Some("chartreuse")), None);
        assert_eq!(DrawColor::rgba(None), None);

        let box_spec = DrawSpec::new(DrawShape::Box).with_nums([0, 0, 10, 10]);
        let life = DrawLifetime::standard(&box_spec, 10.0);
        assert!(!life.is_kept());
        assert_eq!(life.opacity_at(10.0), 0.0);
        assert_eq!(life.opacity_at(10.2), 1.0);
        assert!(life.opacity_at(life.until_secs + 0.4) > 0.0);
        assert!(life.opacity_at(life.until_secs + 0.4) < 1.0);
        assert_eq!(life.opacity_at(life.until_secs + 0.81), 0.0);
        assert!(life.is_gone_at(life.until_secs + 0.81));

        assert_eq!(life.progress_at(10.0, DrawShape::Box, false), 0.0);
        assert_eq!(life.progress_at(10.45, DrawShape::Box, false), 1.0);
        assert!(life.progress_at(10.1, DrawShape::Box, false) > 0.4);
        assert_eq!(life.progress_at(10.0, DrawShape::Box, true), 1.0);

        // Ink progresses linearly rather than cubic ease-out.
        let pen_spec = DrawSpec::new(DrawShape::Pen).with_nums([0, 0, 10, 0]);
        let pen_life = DrawLifetime::for_spec(&pen_spec, 0.0, 6.0, 2.0);
        assert!((pen_life.progress_at(1.0, DrawShape::Pen, false) - 0.5).abs() < 1e-12);

        // Kept drawings and answers stay visible indefinitely.
        let kept_spec = DrawSpec::new(DrawShape::Box).with_keep(true);
        let kept_life = DrawLifetime::standard(&kept_spec, 0.0);
        assert!(kept_life.is_kept());
        assert_eq!(kept_life.opacity_at(1e6), 1.0);
        assert!(!kept_life.is_gone_at(1e6));

        let ans_spec = DrawSpec::new(DrawShape::Answer).with_text("Done");
        assert!(ans_spec.effective_keep());
        assert!(DrawLifetime::standard(&ans_spec, 0.0).is_kept());
    }

    #[test]
    fn canonical_format_roundtrip_and_grid_scaling() {
        let spec = parse_spec(r#"box 10 10 50 20 "Save" @s color=red width=4 keep"#).unwrap();
        let line = spec.format_line();
        assert_eq!(line, r#"box 10 10 50 20 "Save" @s color=red width=4 keep"#);
        assert_eq!(parse_spec(&line), Some(spec));

        // 0-1000 grid conversion to 1001x1001 frame pixels.
        let grid_arrow = DrawSpec::new(DrawShape::Arrow).with_nums([100, 200, 500, 800]);
        let px_arrow = grid_arrow.to_frame_pixels(1001, 1001).unwrap();
        assert_eq!(px_arrow.nums, vec![100, 200, 500, 800]);

        // Collapsing line endpoints rejected.
        let tiny_line = DrawSpec::new(DrawShape::Line).with_nums([10, 10, 11, 10]);
        assert!(tiny_line.to_frame_pixels(10, 10).is_err());

        // Legacy detection.
        assert!(
            DrawSpec::new(DrawShape::Highlight)
                .with_nums([1, 2, 3, 4])
                .is_legacy()
        );
        assert!(
            !DrawSpec::new(DrawShape::Highlight)
                .with_nums([1, 2, 3, 4])
                .with_color("red")
                .is_legacy()
        );
    }

    #[test]
    fn draw_budget_enforces_turn_window_and_kept_limits() {
        let mut budget = DrawBudget::new();
        let box_spec = DrawSpec::new(DrawShape::Box).with_nums([0, 0, 10, 10]);

        // Fill all 8 kept slots.
        for i in 0..DrawLimits::MAX_KEPT {
            let kept = box_spec.clone().with_id(format!("k{i}")).with_keep(true);
            assert!(budget.check(Some(&kept), 1.0).is_ok());
        }
        assert_eq!(budget.kept_count(), DrawLimits::MAX_KEPT);

        // 9th distinct kept drawing is refused.
        let extra = box_spec.clone().with_id("overflow").with_keep(true);
        assert!(budget.check(Some(&extra), 1.0).is_err());

        // Replacing an existing kept @id succeeds without consuming a new slot.
        let replace = box_spec.clone().with_id("k0").with_keep(true);
        assert!(budget.check(Some(&replace), 1.0).is_ok());
        assert_eq!(budget.kept_count(), DrawLimits::MAX_KEPT);

        // Erasing @k0 frees its slot.
        let erase_k0 = DrawSpec::new(DrawShape::Erase).with_id("k0");
        assert!(budget.check(Some(&erase_k0), 1.0).is_ok());
        assert_eq!(budget.kept_count(), DrawLimits::MAX_KEPT - 1);

        // Clear frees all kept slots.
        assert!(budget.check(None, 2.0).is_ok());
        assert_eq!(budget.kept_count(), 0);

        // Answer cards capped at 2 per turn.
        budget.new_turn();
        let ans = DrawSpec::new(DrawShape::Answer).with_text("hello");
        assert!(budget.check(Some(&ans), 20.0).is_ok());
        assert!(budget.check(Some(&ans), 20.0).is_ok());
        assert!(budget.check(Some(&ans), 20.0).is_err());
    }

    #[test]
    fn history_words_and_feedback_lines() {
        assert_eq!(
            DrawWords::done(&DrawSpec::new(DrawShape::Box).with_text("Save")),
            "Highlighted \"Save\""
        );
        assert_eq!(
            DrawWords::done(&DrawSpec::new(DrawShape::Step).with_step(2)),
            "Showed step 2"
        );
        assert_eq!(
            DrawWords::done(&DrawSpec::new(DrawShape::Answer).with_text("long")),
            "Answered"
        );
        assert!(
            DrawEventKind::Cleared
                .feedback_line(&[], true)
                .contains("Do not draw them again")
        );
        assert!(
            DrawEventKind::Dismissed
                .feedback_line(&["box1"], false)
                .contains("@box1")
        );
    }
}
