//! Pure-Rust clean-room port of Freefall's `OnboardingRender.swift` and `OnboardingArt.swift`.
//!
//! Combines:
//! - **Decorative onboarding sky-band artwork** (`OnboardingArt.swift`): [`SkyChip`],
//!   [`ShareArt`], [`PermissionsArt`], and the scripted `720 x 168` [`PracticeStage`] with
//!   the Strike Orange companion Drop cursor, supporting both live `egui` painting and
//!   headless `tiny-skia` software rasterization.
//! - **Headless 2x onboarding screenshot renderer** (`OnboardingRender.swift`): all 15
//!   canonical onboarding shots rendered in light and dark color schemes (`30` PNGs total at
//!   `1440 x 1400` / 2x Retina) with zero GPU, zero window server, zero brain, zero
//!   microphone, and isolated throwaway state (`ai.freefall.app.onboarding-render` /
//!   `ai.freefall.onboarding-render`).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Shape, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use skystrike_core::ff_disclosure::{
    CHATGPT_PLAN_PROVIDER as CORE_CHATGPT_PLAN_PROVIDER, Consent, RecipientConfig, first_run,
    recipients as disclosure_recipients,
};
use tiny_skia::{
    Color as SkiaColor, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Paint,
    Path as SkiaPath, PathBuilder, Pixmap, Point, Rect as SkiaRect, SpreadMode,
    Stroke as SkiaStroke, StrokeDash, Transform,
};

use crate::buddy::{BuddyMode, drop_shape_path};
use crate::draw_layer::{draw_vector_text, measure_vector_text};
use crate::ff_onboarding::{
    CaptureMode, DemoRunState, GuidePhase, InputMode, ObColors, ObPalette, OnboardingFlow,
    OnboardingPermission, OnboardingState, OnboardingStep, OnboardingTab, PermissionFocus,
    SpeechInstallStatus, SpeechModelOption, hex_to_color32,
};

// ============================================================================
// Constants (OnboardingRender.swift + OnboardingArt.swift)
// ============================================================================

/// Throwaway settings suite name used during headless onboarding rendering.
pub const RENDER_SUITE: &str = "ai.freefall.app.onboarding-render";

/// Throwaway keychain service name so no real user API key is ever read.
pub const KEYCHAIN_SERVICE: &str = "ai.freefall.onboarding-render";

/// Logical width of Freefall's onboarding sheet (`720 pt`).
pub const RENDER_LOGICAL_WIDTH: u32 = 720;

/// Logical height of Freefall's onboarding sheet (`700 pt`).
pub const RENDER_LOGICAL_HEIGHT: u32 = 700;

/// Default pixel scale factor (`2x` => `1440 x 1400` PNG output).
pub const RENDER_SCALE: u32 = 2;

/// Default recommended on-device speech model ID (`LocalSpeechModel.defaultID`).
pub const DEFAULT_SPEECH_MODEL_ID: &str = "parakeet:v3";

/// Provider display name for a ChatGPT plan routed through the Codex CLI.
pub const CHATGPT_PLAN_PROVIDER: &str = CORE_CHATGPT_PLAN_PROVIDER;

/// Default OpenAI model set by [`OnboardingRender::reset`].
pub const DEFAULT_OPENAI_MODEL: &str = "gpt-6-luna";

/// Default Anthropic model set by the `1-agent-manual` shot (`BrainLaunch.swift`).
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-haiku-5-5";

/// Canonical width of the practice stage (`OnboardingArt.swift`).
pub const PRACTICE_STAGE_WIDTH: f32 = 720.0;

/// Canonical height of the practice stage (`OnboardingView.practiceHeight`).
pub const PRACTICE_STAGE_HEIGHT: f32 = 168.0;

// Decorative art palette (always light-surface tokens over the sky band, OnboardingArt.swift).
pub const ART_PAPER_HEX: u32 = 0xFFFFFF;
pub const ART_PAPER_INK_HEX: u32 = 0x15171C;
pub const ART_PAPER_INK2_HEX: u32 = 0x50555F;
pub const ART_PAPER_LINE_HEX: u32 = 0xD5D8DE;
pub const ART_ORANGE_HEX: u32 = 0xC93C12;
pub const ART_OK_GREEN_HEX: u32 = 0x137A50;
pub const ART_SEARCH_BTN_HEX: u32 = 0xEEF0F3;
pub const ART_TRAFFIC_LIGHTS_HEX: [u32; 3] = [0xFF5F57, 0xFEBC2E, 0x28C840];

// ============================================================================
// OnboardingArt.swift — Decorative Sky-Band Artwork Models & Painters
// ============================================================================

/// White capsule chip on the sky band, with an optional selected orange ring and check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkyChip {
    pub text: String,
    pub icon: Option<String>,
    pub on: bool,
}

impl SkyChip {
    pub fn new(text: impl Into<String>, icon: Option<&str>, on: bool) -> Self {
        Self {
            text: text.into(),
            icon: icon.map(str::to_owned),
            on,
        }
    }

    /// Background paper opacity (`1.0` when selected, `0.88` otherwise).
    pub const fn fill_opacity(&self) -> f32 {
        if self.on { 1.0 } else { 0.88 }
    }

    /// Selected border color (`0xC93C12` when selected, `None` otherwise).
    pub const fn stroke_hex(&self) -> Option<u32> {
        if self.on { Some(ART_ORANGE_HEX) } else { None }
    }
}

/// Logical layout geometry for a single redacted background window in [`ShareArt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedactedWindowRect {
    pub offset_x: f32,
    pub offset_y: f32,
    pub width: f32,
    pub height: f32,
    pub opacity: f32,
}

/// Decorative screen-sharing illustration (`ShareArt` in `OnboardingArt.swift`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShareArt {
    pub recipients: Vec<String>,
    pub private_app: Option<String>,
}

impl ShareArt {
    /// Maximum recipient chips shown on the right-hand side (`recipients.prefix(3)`).
    pub const MAX_RECIPIENT_CHIPS: usize = 3;

    /// Canonical mini-window size (`190 x 112`).
    pub const MINI_WINDOW_SIZE: (f32, f32) = (190.0, 112.0);

    /// Skeleton capsule bar widths inside the mini-window (`lines([96, 80, 104, 60])`).
    pub const SKELETON_LINE_WIDTHS: [f32; 4] = [96.0, 80.0, 104.0, 60.0];

    /// Caption displayed in the capsule pill below the mini-window.
    pub fn caption(&self) -> String {
        match &self.private_app {
            Some(app) => format!("Only {app}"),
            None => "Your screen".to_owned(),
        }
    }

    /// Destination chips shown to the right of the dotted transfer arrow.
    pub fn chips(&self) -> Vec<SkyChip> {
        if self.recipients.is_empty() {
            vec![SkyChip::new("This Mac only", Some("desktopcomputer"), true)]
        } else {
            self.recipients
                .iter()
                .take(Self::MAX_RECIPIENT_CHIPS)
                .map(|name| SkyChip::new(name.as_str(), Some("building.2.fill"), false))
                .collect()
        }
    }

    /// Blacked-out windows painted behind the mini-window when Private mode is active.
    const REDACTED_WINDOWS: [RedactedWindowRect; 2] = [
        RedactedWindowRect {
            offset_x: -46.0,
            offset_y: -18.0,
            width: 150.0,
            height: 96.0,
            opacity: 0.82,
        },
        RedactedWindowRect {
            offset_x: 62.0,
            offset_y: 26.0,
            width: 120.0,
            height: 80.0,
            opacity: 0.82,
        },
    ];

    /// Blacked-out windows painted behind the mini-window when Private mode is active.
    pub fn redacted_windows(&self) -> Vec<RedactedWindowRect> {
        if self.private_app.is_some() {
            Self::REDACTED_WINDOWS.to_vec()
        } else {
            Vec::new()
        }
    }

    fn chip_entries(&self) -> ([(&str, bool); Self::MAX_RECIPIENT_CHIPS], usize) {
        let mut entries = [("", false); Self::MAX_RECIPIENT_CHIPS];
        if self.recipients.is_empty() {
            entries[0] = ("This Mac only", true);
            (entries, 1)
        } else {
            let mut count = 0;
            for name in self.recipients.iter().take(Self::MAX_RECIPIENT_CHIPS) {
                entries[count] = (name.as_str(), false);
                count += 1;
            }
            (entries, count)
        }
    }

    /// Paints `ShareArt` into an `egui::Painter` centered inside `rect` (always light-surface cards).
    pub fn paint_egui(&self, painter: &Painter, rect: Rect) {
        let paper = hex_to_color32(ART_PAPER_HEX);
        let ink = hex_to_color32(ART_PAPER_INK_HEX);
        let line = hex_to_color32(ART_PAPER_LINE_HEX);
        let orange = hex_to_color32(ART_ORANGE_HEX);

        let scale = (rect.width() / 560.0)
            .min(rect.height() / 160.0)
            .clamp(0.55, 1.25);
        let center = rect.center();
        let win_center = Pos2::new(center.x - 118.0 * scale, center.y - 6.0 * scale);
        let win_w = Self::MINI_WINDOW_SIZE.0 * scale;
        let win_h = Self::MINI_WINDOW_SIZE.1 * scale;

        if self.private_app.is_some() {
            for redacted in Self::REDACTED_WINDOWS {
                let r_rect = Rect::from_center_size(
                    win_center + Vec2::new(redacted.offset_x * scale, redacted.offset_y * scale),
                    Vec2::new(redacted.width * scale, redacted.height * scale),
                );
                painter.rect_filled(
                    r_rect,
                    CornerRadius::same((10.0 * scale).round() as u8),
                    Color32::from_rgba_unmultiplied(
                        0,
                        0,
                        0,
                        (redacted.opacity * 255.0).round() as u8,
                    ),
                );
            }
        }

        let win_rect = Rect::from_center_size(win_center, Vec2::new(win_w, win_h));
        let win_r = CornerRadius::same((10.0 * scale).round() as u8);
        painter.rect_filled(
            win_rect.translate(Vec2::new(0.0, 8.0 * scale)),
            win_r,
            Color32::from_black_alpha(41),
        );
        painter.rect_filled(win_rect, win_r, paper);

        for (i, hex) in ART_TRAFFIC_LIGHTS_HEX.iter().enumerate() {
            let cx = win_rect.left() + (14.0 + i as f32 * 13.0) * scale;
            let cy = win_rect.top() + 13.0 * scale;
            painter.circle_filled(Pos2::new(cx, cy), 4.0 * scale, hex_to_color32(*hex));
        }

        let sidebar = Rect::from_min_size(
            win_rect.min + Vec2::new(10.0 * scale, 27.0 * scale),
            Vec2::new(56.0 * scale, 72.0 * scale),
        );
        painter.rect_filled(
            sidebar,
            CornerRadius::same((5.0 * scale).round() as u8),
            Color32::from_black_alpha(15),
        );

        let lines_x = sidebar.right() + 8.0 * scale;
        for (i, w) in Self::SKELETON_LINE_WIDTHS.iter().enumerate() {
            let bar = Rect::from_min_size(
                Pos2::new(lines_x, sidebar.top() + i as f32 * 12.0 * scale),
                Vec2::new(*w * scale, 5.0 * scale),
            );
            painter.rect_filled(
                bar,
                CornerRadius::same((2.5 * scale).round().max(1.0) as u8),
                Color32::from_black_alpha(26),
            );
        }

        // Bottom caption capsule ("Only <App>" or "Your screen") at offset y: 64
        let caption: Cow<'_, str> = match &self.private_app {
            Some(app) => Cow::Owned(format!("Only {app}")),
            None => Cow::Borrowed("Your screen"),
        };
        let cap_w = (caption.len() as f32 * 7.0 + 18.0).max(84.0) * scale;
        let cap_rect = Rect::from_center_size(
            Pos2::new(win_center.x, win_center.y + 64.0 * scale),
            Vec2::new(cap_w, 22.0 * scale),
        );
        let cap_r = CornerRadius::same((11.0 * scale).round() as u8);
        painter.rect(
            cap_rect,
            cap_r,
            paper,
            egui::Stroke::new(1.0, line),
            StrokeKind::Inside,
        );
        painter.text(
            cap_rect.center(),
            Align2::CENTER_CENTER,
            caption.as_ref(),
            FontId::proportional(12.0 * scale),
            ink,
        );

        // 5 transfer dots + right triangle arrow
        let dots_x = win_rect.right() + 22.0 * scale;
        for i in 0..5 {
            painter.circle_filled(
                Pos2::new(dots_x + i as f32 * 11.0 * scale, center.y),
                2.5 * scale,
                Color32::from_white_alpha(230),
            );
        }
        let tri_x = dots_x + 5.0 * 11.0 * scale;
        let tri_r = 5.5 * scale;
        painter.add(Shape::convex_polygon(
            vec![
                Pos2::new(tri_x, center.y - tri_r),
                Pos2::new(tri_x + tri_r * 1.4, center.y),
                Pos2::new(tri_x, center.y + tri_r),
            ],
            Color32::WHITE,
            egui::Stroke::NONE,
        ));

        // Right-hand destination SkyChips
        let (chip_buf, chip_count) = self.chip_entries();
        let chips = &chip_buf[..chip_count];
        let chip_x = tri_x + 24.0 * scale;
        let chip_h = 32.0 * scale;
        let gap = 8.0 * scale;
        let total_h = chips.len() as f32 * chip_h + chips.len().saturating_sub(1) as f32 * gap;
        let start_y = center.y - total_h * 0.5 + chip_h * 0.5;
        for (i, &(chip_text, chip_on)) in chips.iter().enumerate() {
            let cy = start_y + i as f32 * (chip_h + gap);
            let w = (chip_text.len() as f32 * 7.6 + 26.0 + if chip_on { 18.0 } else { 0.0 })
                .max(96.0)
                * scale;
            let pill =
                Rect::from_min_size(Pos2::new(chip_x, cy - chip_h * 0.5), Vec2::new(w, chip_h));
            let pill_r = CornerRadius::same((chip_h * 0.5).round() as u8);
            painter.rect_filled(
                pill.translate(Vec2::new(0.0, 3.0 * scale)),
                pill_r,
                Color32::from_black_alpha(31),
            );
            let fill_opacity = if chip_on { 1.0_f32 } else { 0.88_f32 };
            let fill = Color32::from_rgba_unmultiplied(
                255,
                255,
                255,
                (fill_opacity * 255.0).round() as u8,
            );
            let stroke = if chip_on {
                egui::Stroke::new(2.0 * scale, orange)
            } else {
                egui::Stroke::NONE
            };
            painter.rect(pill, pill_r, fill, stroke, StrokeKind::Inside);
            painter.text(
                Pos2::new(pill.left() + 13.0 * scale, pill.center().y),
                Align2::LEFT_CENTER,
                chip_text,
                FontId::proportional(13.0 * scale),
                ink,
            );
            if chip_on {
                let ck = Pos2::new(pill.right() - 14.0 * scale, pill.center().y);
                painter.circle_filled(ck, 6.0 * scale, orange);
                painter.text(
                    ck,
                    Align2::CENTER_CENTER,
                    "v",
                    FontId::proportional(9.0 * scale),
                    Color32::WHITE,
                );
            }
        }
    }

    /// Rasterizes `ShareArt` into a `tiny_skia::Pixmap` inside `(origin_x, origin_y, width, height)`.
    pub fn paint_skia(
        &self,
        pixmap: &mut Pixmap,
        origin_x: f32,
        origin_y: f32,
        width: f32,
        height: f32,
        scale: f32,
    ) {
        let s = scale;
        let cx = origin_x + width * 0.5;
        let cy = origin_y + height * 0.5;
        let win_cx = cx - 118.0;
        let win_cy = cy - 6.0;
        let (win_w, win_h) = Self::MINI_WINDOW_SIZE;

        // Blacked-out windows in Private mode
        if self.private_app.is_some() {
            for redacted in Self::REDACTED_WINDOWS {
                let rx = win_cx + redacted.offset_x - redacted.width * 0.5;
                let ry = win_cy + redacted.offset_y - redacted.height * 0.5;
                skia_fill_round_rect(
                    pixmap,
                    rx * s,
                    ry * s,
                    redacted.width * s,
                    redacted.height * s,
                    10.0 * s,
                    [0, 0, 0, (redacted.opacity * 255.0).round() as u8],
                );
            }
        }

        // Main MiniWindow shadow + surface
        let win_x = win_cx - win_w * 0.5;
        let win_y = win_cy - win_h * 0.5;
        skia_fill_round_rect(
            pixmap,
            win_x * s,
            (win_y + 8.0) * s,
            win_w * s,
            win_h * s,
            10.0 * s,
            [0, 0, 0, 41],
        );
        skia_fill_round_rect(
            pixmap,
            win_x * s,
            win_y * s,
            win_w * s,
            win_h * s,
            10.0 * s,
            hex_rgba(ART_PAPER_HEX, 255),
        );

        // Traffic lights (diameter 8, spacing 5, leading 10, top 9)
        for (i, hex) in ART_TRAFFIC_LIGHTS_HEX.iter().enumerate() {
            let dot_cx = win_x + 14.0 + i as f32 * 13.0;
            let dot_cy = win_y + 13.0;
            skia_fill_circle(pixmap, dot_cx * s, dot_cy * s, 4.0 * s, hex_rgba(*hex, 255));
        }

        // Sidebar + 4 skeleton bars
        let side_x = win_x + 10.0;
        let side_y = win_y + 27.0;
        skia_fill_round_rect(
            pixmap,
            side_x * s,
            side_y * s,
            56.0 * s,
            72.0 * s,
            5.0 * s,
            [0, 0, 0, 15],
        );
        let bar_x = side_x + 56.0 + 8.0;
        for (i, w) in Self::SKELETON_LINE_WIDTHS.iter().enumerate() {
            skia_fill_round_rect(
                pixmap,
                bar_x * s,
                (side_y + i as f32 * 12.0) * s,
                w * s,
                5.0 * s,
                2.5 * s,
                [0, 0, 0, 26],
            );
        }

        // Caption pill below mini window (offset y: 64)
        let caption: Cow<'_, str> = match &self.private_app {
            Some(app) => Cow::Owned(format!("Only {app}")),
            None => Cow::Borrowed("Your screen"),
        };
        let cap_font = 11.0 * s;
        let cap_tw = measure_vector_text(&caption, cap_font);
        let cap_w = (cap_tw + 18.0 * s).max(84.0 * s);
        let cap_h = 22.0 * s;
        let cap_x = win_cx * s - cap_w * 0.5;
        let cap_y = (win_cy + 64.0) * s - cap_h * 0.5;
        skia_fill_round_rect(
            pixmap,
            cap_x,
            cap_y,
            cap_w,
            cap_h,
            cap_h * 0.5,
            hex_rgba(ART_PAPER_HEX, 255),
        );
        skia_stroke_round_rect(
            pixmap,
            cap_x,
            cap_y,
            cap_w,
            cap_h,
            cap_h * 0.5,
            1.0 * s,
            hex_rgba(ART_PAPER_LINE_HEX, 255),
        );
        draw_vector_text(
            pixmap,
            &caption,
            cap_x + (cap_w - cap_tw) * 0.5,
            cap_y + (cap_h - cap_font) * 0.5 + 1.0 * s,
            cap_font,
            hex_rgba(ART_PAPER_INK_HEX, 255),
        );

        // Dotted arrow
        let dots_x = win_x + win_w + 22.0;
        for i in 0..5 {
            skia_fill_circle(
                pixmap,
                (dots_x + i as f32 * 11.0) * s,
                cy * s,
                2.5 * s,
                [255, 255, 255, 230],
            );
        }
        let tri_x = (dots_x + 5.0 * 11.0) * s;
        let tri_r = 5.5 * s;
        let mut pb = PathBuilder::new();
        pb.move_to(tri_x, cy * s - tri_r);
        pb.line_to(tri_x + tri_r * 1.45, cy * s);
        pb.line_to(tri_x, cy * s + tri_r);
        pb.close();
        if let Some(tri) = pb.finish() {
            let paint = skia_paint([255, 255, 255, 255]);
            pixmap.fill_path(&tri, &paint, FillRule::Winding, Transform::identity(), None);
        }

        // Right-hand destination SkyChips
        let (chip_buf, chip_count) = self.chip_entries();
        let chips = &chip_buf[..chip_count];
        let chip_x = (dots_x + 5.0 * 11.0 + 24.0) * s;
        let chip_h = 32.0 * s;
        let gap = 8.0 * s;
        let total_h = chips.len() as f32 * chip_h + chips.len().saturating_sub(1) as f32 * gap;
        let start_y = cy * s - total_h * 0.5;
        let font = 12.0 * s;
        for (i, &(chip_text, chip_on)) in chips.iter().enumerate() {
            let y = start_y + i as f32 * (chip_h + gap);
            let tw = measure_vector_text(chip_text, font);
            let check_w = if chip_on { 18.0 * s } else { 0.0 };
            let w = (tw + 26.0 * s + check_w).max(96.0 * s);
            let r = chip_h * 0.5;
            let fill_opacity = if chip_on { 1.0_f32 } else { 0.88_f32 };
            skia_fill_round_rect(pixmap, chip_x, y + 3.0 * s, w, chip_h, r, [0, 0, 0, 31]);
            skia_fill_round_rect(
                pixmap,
                chip_x,
                y,
                w,
                chip_h,
                r,
                hex_rgba(ART_PAPER_HEX, (fill_opacity * 255.0).round() as u8),
            );
            if chip_on {
                skia_stroke_round_rect(
                    pixmap,
                    chip_x,
                    y,
                    w,
                    chip_h,
                    r,
                    2.0 * s,
                    hex_rgba(ART_ORANGE_HEX, 255),
                );
            }
            draw_vector_text(
                pixmap,
                chip_text,
                chip_x + 13.0 * s,
                y + (chip_h - font) * 0.5 + 1.0 * s,
                font,
                hex_rgba(ART_PAPER_INK_HEX, 255),
            );
            if chip_on {
                let ck_x = chip_x + w - 14.0 * s;
                let ck_y = y + chip_h * 0.5;
                skia_fill_circle(pixmap, ck_x, ck_y, 6.0 * s, hex_rgba(ART_ORANGE_HEX, 255));
                skia_draw_checkmark(pixmap, ck_x, ck_y, 3.0 * s, [255, 255, 255, 255]);
            }
        }
    }
}

/// One permission tile in [`PermissionsArt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermissionTileSpec {
    pub icon: &'static str,
    pub word: &'static str,
    pub granted: bool,
}

/// Three-tile permissions artwork (`PermissionsArt` in `OnboardingArt.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsArt {
    /// `[Accessibility ("Act"), Screen Recording ("See"), Microphone ("Hear")]`.
    pub granted: [bool; 3],
}

impl PermissionsArt {
    pub const TILE_SIZE: f32 = 78.0;
    pub const TILE_SPACING: f32 = 26.0;
    pub const TILE_RADIUS: f32 = 20.0;

    pub const fn new(granted: [bool; 3]) -> Self {
        Self { granted }
    }

    pub fn from_slice(grants: &[bool]) -> Self {
        Self {
            granted: [
                grants.first().copied().unwrap_or(false),
                grants.get(1).copied().unwrap_or(false),
                grants.get(2).copied().unwrap_or(false),
            ],
        }
    }

    pub const fn tiles(&self) -> [PermissionTileSpec; 3] {
        [
            PermissionTileSpec {
                icon: "hand.tap.fill",
                word: "Act",
                granted: self.granted[0],
            },
            PermissionTileSpec {
                icon: "rectangle.dashed.badge.record",
                word: "See",
                granted: self.granted[1],
            },
            PermissionTileSpec {
                icon: "mic.fill",
                word: "Hear",
                granted: self.granted[2],
            },
        ]
    }

    /// Paints `PermissionsArt` into an `egui::Painter` centered inside `rect`.
    pub fn paint_egui(&self, painter: &Painter, rect: Rect) {
        let paper = hex_to_color32(ART_PAPER_HEX);
        let ink = hex_to_color32(ART_PAPER_INK_HEX);
        let ink2 = hex_to_color32(ART_PAPER_INK2_HEX);
        let ok = hex_to_color32(ART_OK_GREEN_HEX);

        let scale = (rect.width() / 360.0)
            .min(rect.height() / 132.0)
            .clamp(0.55, 1.25);
        let tile_sz = Self::TILE_SIZE * scale;
        let gap = Self::TILE_SPACING * scale;
        let total_w = tile_sz * 3.0 + gap * 2.0;
        let left_x = rect.center().x - total_w * 0.5;
        let top_y = rect.center().y - tile_sz * 0.5 - 12.0 * scale;
        let radius = CornerRadius::same((Self::TILE_RADIUS * scale).round() as u8);

        for (i, tile) in self.tiles().into_iter().enumerate() {
            let tx = left_x + i as f32 * (tile_sz + gap);
            let tile_rect = Rect::from_min_size(Pos2::new(tx, top_y), Vec2::splat(tile_sz));

            painter.rect_filled(
                tile_rect.translate(Vec2::new(0.0, 5.0 * scale)),
                radius,
                Color32::from_black_alpha(36),
            );
            painter.rect_filled(tile_rect, radius, paper);

            let glyph = match i {
                0 => "ACT",
                1 => "SEE",
                _ => "MIC",
            };
            painter.text(
                tile_rect.center(),
                Align2::CENTER_CENTER,
                glyph,
                FontId::proportional(17.0 * scale),
                ink,
            );

            // Top-trailing status badge offset (7, -7)
            let badge = Pos2::new(
                tile_rect.right() - 2.0 * scale,
                tile_rect.top() + 2.0 * scale,
            );
            let badge_r = 10.0 * scale;
            painter.circle_filled(badge, badge_r + 2.0 * scale, paper);
            if tile.granted {
                painter.circle_filled(badge, badge_r, ok);
                painter.text(
                    badge,
                    Align2::CENTER_CENTER,
                    "✓",
                    FontId::proportional(11.0 * scale),
                    Color32::WHITE,
                );
            } else {
                painter.circle_stroke(badge, badge_r - 1.0, egui::Stroke::new(1.6 * scale, ink2));
            }

            // Word pill below tile
            let pill = Rect::from_center_size(
                Pos2::new(tile_rect.center().x, tile_rect.bottom() + 19.0 * scale),
                Vec2::new(56.0 * scale, 22.0 * scale),
            );
            painter.rect_filled(
                pill,
                CornerRadius::same((11.0 * scale).round() as u8),
                Color32::from_rgba_unmultiplied(255, 255, 255, 230),
            );
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                tile.word,
                FontId::proportional(13.0 * scale),
                ink,
            );
        }
    }

    /// Rasterizes `PermissionsArt` into a `tiny_skia::Pixmap`.
    pub fn paint_skia(
        &self,
        pixmap: &mut Pixmap,
        origin_x: f32,
        origin_y: f32,
        width: f32,
        height: f32,
        scale: f32,
    ) {
        let s = scale;
        let tile_sz = Self::TILE_SIZE;
        let gap = Self::TILE_SPACING;
        let total_w = tile_sz * 3.0 + gap * 2.0;
        let left_x = origin_x + (width - total_w) * 0.5;
        let top_y = origin_y + (height - tile_sz) * 0.5 - 12.0;

        for (i, tile) in self.tiles().into_iter().enumerate() {
            let tx = left_x + i as f32 * (tile_sz + gap);
            let ty = top_y;

            // Shadow + tile
            skia_fill_round_rect(
                pixmap,
                tx * s,
                (ty + 5.0) * s,
                tile_sz * s,
                tile_sz * s,
                Self::TILE_RADIUS * s,
                [0, 0, 0, 36],
            );
            skia_fill_round_rect(
                pixmap,
                tx * s,
                ty * s,
                tile_sz * s,
                tile_sz * s,
                Self::TILE_RADIUS * s,
                hex_rgba(ART_PAPER_HEX, 255),
            );

            // Center icon badge
            let glyph = match i {
                0 => "ACT",
                1 => "SEE",
                _ => "MIC",
            };
            let g_font = 16.0 * s;
            let g_w = measure_vector_text(glyph, g_font);
            draw_vector_text(
                pixmap,
                glyph,
                (tx + tile_sz * 0.5) * s - g_w * 0.5,
                (ty + tile_sz * 0.5) * s - g_font * 0.45,
                g_font,
                hex_rgba(ART_PAPER_INK_HEX, 255),
            );

            // Top-trailing status badge
            let bx = (tx + tile_sz - 2.0) * s;
            let by = (ty + 2.0) * s;
            let br = 10.0 * s;
            skia_fill_circle(pixmap, bx, by, br + 2.0 * s, hex_rgba(ART_PAPER_HEX, 255));
            if tile.granted {
                skia_fill_circle(pixmap, bx, by, br, hex_rgba(ART_OK_GREEN_HEX, 255));
                skia_draw_checkmark(pixmap, bx, by, 4.8 * s, [255, 255, 255, 255]);
            } else {
                skia_stroke_dashed_circle(
                    pixmap,
                    bx,
                    by,
                    br - 1.5 * s,
                    1.8 * s,
                    hex_rgba(ART_PAPER_INK2_HEX, 255),
                );
            }

            // Word pill below tile
            let w_font = 12.0 * s;
            let w_tw = measure_vector_text(tile.word, w_font);
            let pill_w = (w_tw + 18.0 * s).max(52.0 * s);
            let pill_h = 22.0 * s;
            let pill_x = (tx + tile_sz * 0.5) * s - pill_w * 0.5;
            let pill_y = (ty + tile_sz + 8.0) * s;
            skia_fill_round_rect(
                pixmap,
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                pill_h * 0.5,
                hex_rgba(ART_PAPER_HEX, 230),
            );
            draw_vector_text(
                pixmap,
                tile.word,
                pill_x + (pill_w - w_tw) * 0.5,
                pill_y + (pill_h - w_font) * 0.5 + 1.0 * s,
                w_font,
                hex_rgba(ART_PAPER_INK_HEX, 255),
            );
        }
    }
}

/// The practice directory stage with the Drop performing the scripted search (`PracticeStage`
/// in `OnboardingArt.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticeStage {
    pub phase: GuidePhase,
}

impl PracticeStage {
    /// Directory card rectangle in `720 x 168` stage coordinates: `(x, y, width, height)`.
    pub const CARD: (f32, f32, f32, f32) = (150.0, 22.0, 380.0, 126.0);

    /// Search field click target (`150 + 16 + 150, 22 + 14 + 17 + 10 + 14`).
    pub const FIELD: (f32, f32) = (150.0 + 16.0 + 150.0, 22.0 + 14.0 + 17.0 + 10.0 + 14.0);

    /// Near the Search button's right edge so the Drop does not obscure its label.
    pub const SEARCH: (f32, f32) = (
        150.0 + 16.0 + 230.0 + 8.0 + 66.0,
        22.0 + 14.0 + 17.0 + 10.0 + 20.0,
    );

    /// Idle/asked resting position to the right of the directory card.
    pub const REST: (f32, f32) = (610.0, 116.0);

    /// Speech prompt bubble shown during [`GuidePhase::Asked`].
    pub const PROMPT_TEXT: &'static str = "\u{201C}Search the directory for Jev\u{201D}";

    /// ASCII fallback for vector-stroke rendering where smart quotes are omitted.
    const PROMPT_TEXT_ASCII: &'static str = "\"Search the directory for Jev\"";

    pub const fn new(phase: GuidePhase) -> Self {
        Self { phase }
    }

    pub const fn query(&self) -> &'static str {
        if (self.phase as u8) >= (GuidePhase::Typing as u8) {
            "Jev"
        } else {
            ""
        }
    }

    pub const fn result(&self) -> &'static str {
        if matches!(self.phase, GuidePhase::Done) {
            "Results for Jev: Jev Lindqvist"
        } else {
            "No search yet"
        }
    }

    pub const fn target(&self) -> (f32, f32) {
        match self.phase {
            GuidePhase::Idle | GuidePhase::Asked => Self::REST,
            GuidePhase::ClickField | GuidePhase::Typing => Self::FIELD,
            GuidePhase::PressSearch | GuidePhase::Done => Self::SEARCH,
        }
    }

    /// Top-left offset of the `28 x 28` Drop view so its tip sits directly on [`Self::target`].
    pub const fn drop_offset(&self) -> (f32, f32) {
        let (x, y) = self.target();
        (x - 4.0, y - 4.0)
    }

    /// Floating action pill offset while running (`target + (30, 22)`).
    pub const fn caption_offset(&self) -> (f32, f32) {
        let (x, y) = self.target();
        (x + 30.0, y + 22.0)
    }

    /// Companion [`BuddyMode`] corresponding to the current guide phase.
    pub const fn buddy(&self) -> BuddyMode {
        match self.phase {
            GuidePhase::Idle => BuddyMode::Idle,
            GuidePhase::Asked => BuddyMode::Thinking,
            GuidePhase::ClickField | GuidePhase::Typing | GuidePhase::PressSearch => {
                BuddyMode::Working
            }
            GuidePhase::Done => BuddyMode::Done,
        }
    }

    pub const fn field_highlighted(&self) -> bool {
        matches!(self.phase, GuidePhase::ClickField | GuidePhase::Typing)
    }

    pub const fn search_highlighted(&self) -> bool {
        matches!(self.phase, GuidePhase::PressSearch)
    }

    pub const fn prompt_bubble(&self) -> Option<&'static str> {
        if matches!(self.phase, GuidePhase::Asked) {
            Some(Self::PROMPT_TEXT)
        } else {
            None
        }
    }

    pub const fn running_caption(&self) -> Option<&'static str> {
        if self.phase.running() && !matches!(self.phase, GuidePhase::Asked) {
            Some(self.phase.caption())
        } else {
            None
        }
    }

    /// Paints `PracticeStage` into an `egui::Painter` scaled to fit `rect`.
    pub fn paint_egui(&self, painter: &Painter, rect: Rect) {
        let paper = hex_to_color32(ART_PAPER_HEX);
        let ink = hex_to_color32(ART_PAPER_INK_HEX);
        let ink2 = hex_to_color32(ART_PAPER_INK2_HEX);
        let line = hex_to_color32(ART_PAPER_LINE_HEX);
        let orange = hex_to_color32(ART_ORANGE_HEX);
        let ok = hex_to_color32(ART_OK_GREEN_HEX);
        let btn_fill = hex_to_color32(ART_SEARCH_BTN_HEX);

        let scale = (rect.width() / PRACTICE_STAGE_WIDTH)
            .min(rect.height() / PRACTICE_STAGE_HEIGHT)
            .clamp(0.45, 1.35);
        let origin = Pos2::new(
            rect.center().x - PRACTICE_STAGE_WIDTH * scale * 0.5,
            rect.center().y - PRACTICE_STAGE_HEIGHT * scale * 0.5,
        );
        let pt = |x: f32, y: f32| Pos2::new(origin.x + x * scale, origin.y + y * scale);

        let card = Rect::from_min_size(
            pt(Self::CARD.0, Self::CARD.1),
            Vec2::new(Self::CARD.2 * scale, Self::CARD.3 * scale),
        );
        let card_r = CornerRadius::same((12.0 * scale).round() as u8);
        painter.rect_filled(
            card.translate(Vec2::new(0.0, 10.0 * scale)),
            card_r,
            Color32::from_black_alpha(46),
        );
        painter.rect_filled(card, card_r, paper);

        for (i, hex) in ART_TRAFFIC_LIGHTS_HEX.iter().enumerate() {
            painter.circle_filled(
                pt(Self::CARD.0 + 20.5 + i as f32 * 14.0, Self::CARD.1 + 18.5),
                4.5 * scale,
                hex_to_color32(*hex),
            );
        }
        painter.text(
            pt(Self::CARD.0 + 62.0, Self::CARD.1 + 18.5),
            Align2::LEFT_CENTER,
            "Practice: Directory",
            FontId::proportional(13.0 * scale),
            ink,
        );

        let row_y = Self::CARD.1 + 41.0;
        let field_rect = Rect::from_min_size(
            pt(Self::CARD.0 + 16.0, row_y),
            Vec2::new(230.0 * scale, 28.0 * scale),
        );
        let field_r = CornerRadius::same((7.0 * scale).round() as u8);
        painter.rect(
            field_rect,
            field_r,
            paper,
            egui::Stroke::new(
                if self.field_highlighted() { 2.0 } else { 1.0 } * scale,
                if self.field_highlighted() {
                    orange
                } else {
                    line
                },
            ),
            StrokeKind::Inside,
        );
        let q = self.query();
        painter.text(
            Pos2::new(field_rect.left() + 10.0 * scale, field_rect.center().y),
            Align2::LEFT_CENTER,
            if q.is_empty() { "Search people" } else { q },
            FontId::proportional(13.0 * scale),
            if q.is_empty() { ink2 } else { ink },
        );

        let btn_rect = Rect::from_min_size(
            pt(Self::CARD.0 + 16.0 + 230.0 + 8.0, row_y),
            Vec2::new(76.0 * scale, 28.0 * scale),
        );
        painter.rect(
            btn_rect,
            field_r,
            btn_fill,
            egui::Stroke::new(
                if self.search_highlighted() { 2.0 } else { 1.0 } * scale,
                if self.search_highlighted() {
                    orange
                } else {
                    line
                },
            ),
            StrokeKind::Inside,
        );
        painter.text(
            btn_rect.center(),
            Align2::CENTER_CENTER,
            "Search",
            FontId::proportional(13.0 * scale),
            ink,
        );

        let result_y = row_y + 44.0;
        let mut rx = Self::CARD.0 + 16.0;
        if matches!(self.phase, GuidePhase::Done) {
            let ck = pt(rx + 7.0, result_y);
            painter.circle_filled(ck, 6.5 * scale, ok);
            painter.text(
                ck,
                Align2::CENTER_CENTER,
                "✓",
                FontId::proportional(9.5 * scale),
                Color32::WHITE,
            );
            rx += 20.0;
        }
        painter.text(
            pt(rx, result_y),
            Align2::LEFT_CENTER,
            self.result(),
            FontId::monospace(12.0 * scale),
            ink2,
        );

        if let Some(prompt) = self.prompt_bubble() {
            let p_rect =
                Rect::from_min_size(pt(470.0, 64.0), Vec2::new(220.0 * scale, 32.0 * scale));
            let p_r = CornerRadius::same((16.0 * scale).round() as u8);
            painter.rect_filled(
                p_rect.translate(Vec2::new(0.0, 4.0 * scale)),
                p_r,
                Color32::from_black_alpha(36),
            );
            painter.rect_filled(p_rect, p_r, paper);
            painter.text(
                p_rect.center(),
                Align2::CENTER_CENTER,
                prompt,
                FontId::proportional(12.5 * scale),
                ink,
            );
        }

        // Drop cursor positioned with tip at target
        let (tx, ty) = self.target();
        let tip = pt(tx, ty);
        let r = 12.5 * scale;
        let body_c = tip + Vec2::new(r * 1.1, r * 1.1);
        let perp = Vec2::new(-0.707, 0.707) * (r * 0.78);
        painter.add(Shape::convex_polygon(
            vec![tip, body_c + perp, body_c - perp],
            orange,
            egui::Stroke::NONE,
        ));
        painter.circle_filled(body_c, r, orange);
        if matches!(self.buddy(), BuddyMode::Done) {
            painter.circle_stroke(body_c, r * 1.25, egui::Stroke::new(2.0 * scale, ok));
        }

        if let Some(cap) = self.running_caption() {
            let (cx, cy) = self.caption_offset();
            let c_w = (cap.len() as f32 * 6.8 + 20.0).max(96.0) * scale;
            let c_rect = Rect::from_min_size(pt(cx, cy), Vec2::new(c_w, 26.0 * scale));
            painter.rect_filled(
                c_rect,
                CornerRadius::same((13.0 * scale).round() as u8),
                orange,
            );
            painter.text(
                c_rect.center(),
                Align2::CENTER_CENTER,
                cap,
                FontId::proportional(12.0 * scale),
                Color32::WHITE,
            );
        }
    }

    /// Rasterizes `PracticeStage` into a `tiny_skia::Pixmap` at `(origin_x, origin_y)`.
    pub fn paint_skia(
        &self,
        pixmap: &mut Pixmap,
        origin_x: f32,
        origin_y: f32,
        width: f32,
        height: f32,
        scale: f32,
    ) {
        let s = scale;
        let ox = origin_x + (width - PRACTICE_STAGE_WIDTH) * 0.5;
        let oy = origin_y + (height - PRACTICE_STAGE_HEIGHT) * 0.5;
        let (cx, cy, cw, ch) = Self::CARD;

        // Card shadow + paper surface
        skia_fill_round_rect(
            pixmap,
            (ox + cx) * s,
            (oy + cy + 10.0) * s,
            cw * s,
            ch * s,
            12.0 * s,
            [0, 0, 0, 46],
        );
        skia_fill_round_rect(
            pixmap,
            (ox + cx) * s,
            (oy + cy) * s,
            cw * s,
            ch * s,
            12.0 * s,
            hex_rgba(ART_PAPER_HEX, 255),
        );

        // Traffic lights + "Practice: Directory"
        for (i, hex) in ART_TRAFFIC_LIGHTS_HEX.iter().enumerate() {
            skia_fill_circle(
                pixmap,
                (ox + cx + 20.5 + i as f32 * 14.0) * s,
                (oy + cy + 18.5) * s,
                4.5 * s,
                hex_rgba(*hex, 255),
            );
        }
        draw_vector_text(
            pixmap,
            "Practice: Directory",
            (ox + cx + 62.0) * s,
            (oy + cy + 13.0) * s,
            12.0 * s,
            hex_rgba(ART_PAPER_INK_HEX, 255),
        );

        // Search field
        let row_y = oy + cy + 41.0;
        let fx = ox + cx + 16.0;
        skia_fill_round_rect(
            pixmap,
            fx * s,
            row_y * s,
            230.0 * s,
            28.0 * s,
            7.0 * s,
            hex_rgba(ART_PAPER_HEX, 255),
        );
        skia_stroke_round_rect(
            pixmap,
            fx * s,
            row_y * s,
            230.0 * s,
            28.0 * s,
            7.0 * s,
            if self.field_highlighted() { 2.0 } else { 1.0 } * s,
            hex_rgba(
                if self.field_highlighted() {
                    ART_ORANGE_HEX
                } else {
                    ART_PAPER_LINE_HEX
                },
                255,
            ),
        );
        // Magnifying glass + query text
        skia_stroke_circle(
            pixmap,
            (fx + 14.0) * s,
            (row_y + 13.0) * s,
            3.8 * s,
            1.3 * s,
            hex_rgba(ART_PAPER_INK2_HEX, 255),
        );
        let q = self.query();
        let (field_label, field_col) = if q.is_empty() {
            ("Search people", ART_PAPER_INK2_HEX)
        } else {
            (q, ART_PAPER_INK_HEX)
        };
        draw_vector_text(
            pixmap,
            field_label,
            (fx + 24.0) * s,
            (row_y + 8.5) * s,
            11.5 * s,
            hex_rgba(field_col, 255),
        );

        // Search button
        let bx = fx + 230.0 + 8.0;
        skia_fill_round_rect(
            pixmap,
            bx * s,
            row_y * s,
            76.0 * s,
            28.0 * s,
            7.0 * s,
            hex_rgba(ART_SEARCH_BTN_HEX, 255),
        );
        skia_stroke_round_rect(
            pixmap,
            bx * s,
            row_y * s,
            76.0 * s,
            28.0 * s,
            7.0 * s,
            if self.search_highlighted() { 2.0 } else { 1.0 } * s,
            hex_rgba(
                if self.search_highlighted() {
                    ART_ORANGE_HEX
                } else {
                    ART_PAPER_LINE_HEX
                },
                255,
            ),
        );
        let btn_font = 11.5 * s;
        let btn_tw = measure_vector_text("Search", btn_font);
        draw_vector_text(
            pixmap,
            "Search",
            bx * s + (76.0 * s - btn_tw) * 0.5,
            (row_y + 8.5) * s,
            btn_font,
            hex_rgba(ART_PAPER_INK_HEX, 255),
        );

        // Result line
        let res_y = row_y + 42.0;
        let mut res_x = fx;
        if matches!(self.phase, GuidePhase::Done) {
            skia_fill_circle(
                pixmap,
                (res_x + 7.0) * s,
                (res_y + 5.0) * s,
                6.5 * s,
                hex_rgba(ART_OK_GREEN_HEX, 255),
            );
            skia_draw_checkmark(
                pixmap,
                (res_x + 7.0) * s,
                (res_y + 5.0) * s,
                3.2 * s,
                [255, 255, 255, 255],
            );
            res_x += 20.0;
        }
        draw_vector_text(
            pixmap,
            self.result(),
            res_x * s,
            res_y * s,
            11.0 * s,
            hex_rgba(ART_PAPER_INK2_HEX, 255),
        );

        // Prompt bubble when Asked
        if self.prompt_bubble().is_some() {
            let p_font = 11.5 * s;
            let p_tw = measure_vector_text(Self::PROMPT_TEXT_ASCII, p_font);
            let p_w = p_tw + 24.0 * s;
            let p_h = 32.0 * s;
            let px = (ox + 470.0) * s;
            let py = (oy + 64.0) * s;
            skia_fill_round_rect(pixmap, px, py + 4.0 * s, p_w, p_h, p_h * 0.5, [0, 0, 0, 36]);
            skia_fill_round_rect(
                pixmap,
                px,
                py,
                p_w,
                p_h,
                p_h * 0.5,
                hex_rgba(ART_PAPER_HEX, 255),
            );
            draw_vector_text(
                pixmap,
                Self::PROMPT_TEXT_ASCII,
                px + 12.0 * s,
                py + (p_h - p_font) * 0.5 + 1.0 * s,
                p_font,
                hex_rgba(ART_PAPER_INK_HEX, 255),
            );
        }

        // Drop cursor scaled 1.4x with tip positioned at target
        let (dx, dy) = self.drop_offset();
        paint_skia_drop(pixmap, (ox + dx) * s, (oy + dy) * s, 1.4 * s, self.buddy());

        // Floating orange action pill while running
        if let Some(cap) = self.running_caption() {
            let (cap_x, cap_y) = self.caption_offset();
            let c_font = 11.0 * s;
            let c_tw = measure_vector_text(cap, c_font);
            let c_w = c_tw + 20.0 * s;
            let c_h = 26.0 * s;
            let px = (ox + cap_x) * s;
            let py = (oy + cap_y) * s;
            skia_fill_round_rect(
                pixmap,
                px,
                py,
                c_w,
                c_h,
                c_h * 0.5,
                hex_rgba(ART_ORANGE_HEX, 255),
            );
            draw_vector_text(
                pixmap,
                cap,
                px + 10.0 * s,
                py + (c_h - c_font) * 0.5 + 1.0 * s,
                c_font,
                [255, 255, 255, 255],
            );
        }
    }
}

// ============================================================================
// OnboardingRender.swift — Supporting Domain Models
// ============================================================================

/// Color scheme rendered for every onboarding shot (`ColorScheme.light`, `.dark`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorScheme {
    Light,
    Dark,
}

impl ColorScheme {
    pub const ALL: [Self; 2] = [Self::Light, Self::Dark];

    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    pub const fn is_dark(self) -> bool {
        matches!(self, Self::Dark)
    }
}

/// Installed agent CLIs checked on the Agent onboarding page (`AgentCLI`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentCli {
    Codex,
    Claude,
    Antigravity,
}

impl AgentCli {
    pub const ALL: [Self; 3] = [Self::Codex, Self::Claude, Self::Antigravity];

    pub const fn binary(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "agy",
        }
    }

    pub const fn account_name(self) -> &'static str {
        match self {
            Self::Codex => "ChatGPT",
            Self::Claude => "Claude",
            Self::Antigravity => "Antigravity",
        }
    }

    pub const fn card_line(self) -> &'static str {
        match self {
            Self::Codex => "Your ChatGPT plan through the Codex CLI. No API key.",
            Self::Claude => {
                "Anthropic lets only its own apps use a Claude plan. Add an Anthropic API key instead."
            }
            Self::Antigravity => {
                "Freefall cannot use Antigravity yet. A Gemini API key works today."
            }
        }
    }

    pub const fn button_title(self) -> &'static str {
        match self {
            Self::Codex => "Use ChatGPT",
            Self::Claude => "Add Anthropic key",
            Self::Antigravity => "Add Gemini key",
        }
    }

    /// Direct provider name if this CLI routes without an API key.
    pub const fn direct_provider(self) -> Option<&'static str> {
        match self {
            Self::Codex => Some(CHATGPT_PLAN_PROVIDER),
            Self::Claude | Self::Antigravity => None,
        }
    }
}

/// Sign-in classification for an [`AgentCli`] (`AgentAccount`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentAccount {
    Checking,
    Missing,
    SignedIn,
    ApiKeyOnly,
    SignedOut,
    Unknown,
    TimedOut,
}

impl AgentAccount {
    pub const fn is_signed_in(self) -> bool {
        matches!(self, Self::SignedIn)
    }
}

/// ChatGPT plan status via the Codex CLI (`ChatGPTPlan.SignIn`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatGptSignIn {
    Unchecked,
    #[default]
    Missing,
    ChatGpt,
    ApiKey,
    SignedOut,
    Unknown,
}

impl ChatGptSignIn {
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::ChatGpt)
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::Unchecked => "Checking for the Codex CLI",
            Self::Missing => "Codex CLI not found. Install it, then run codex login in Terminal.",
            Self::ChatGpt => "Codex CLI found, signed in with ChatGPT.",
            Self::ApiKey => {
                "Codex is signed in with an API key, not a ChatGPT plan. Sign in with ChatGPT to use the plan."
            }
            Self::SignedOut => {
                "Codex CLI found but not signed in. Sign in with ChatGPT to use the plan."
            }
            Self::Unknown => "Codex CLI found; could not tell if it is signed in.",
        }
    }
}

/// Result of checking a pasted API key (`KeyCheck.Verdict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCheckVerdict {
    Valid,
    Limited,
    Refused,
    Unreachable,
    NotVerified,
}

impl KeyCheckVerdict {
    pub const fn saves(self) -> bool {
        matches!(self, Self::Valid | Self::Limited | Self::NotVerified)
    }

    pub const fn message(self) -> &'static str {
        match self {
            Self::Valid => "Key checked and saved in the Keychain.",
            Self::Limited => {
                "Key accepted and saved, but the company says it is over its limit or out of credit."
            }
            Self::Refused => "The company refused this key. Check it and paste it again.",
            Self::Unreachable => {
                "Could not check the key (no connection?). Save it anyway, or try again."
            }
            Self::NotVerified => {
                "Saved in the Keychain, not verified: your custom base URL could not confirm the key."
            }
        }
    }
}

/// State of the onboarding API key check (`KeyCheckPhase` in `OnboardingAgentStep.swift`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCheckPhase {
    #[default]
    Idle,
    Checking(u64),
    SaveFailed,
    Done(KeyCheckVerdict),
}

/// Spoken reply engine (`SpeechSettings.Engine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceEngine {
    #[default]
    System,
    OpenAi,
}

/// On-device speech model descriptor (`LocalSpeechModel` in `Protocol.swift` / `SpeechInstall.swift`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalSpeechModel {
    pub id: &'static str,
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
}

impl LocalSpeechModel {
    pub const DEFAULT_ID: &'static str = DEFAULT_SPEECH_MODEL_ID;

    pub const ALL: [Self; 4] = [
        Self {
            id: "parakeet:v3",
            name: "Parakeet v3",
            size: "670 MB",
            note: "Recommended. Accurate and quick, 25 European languages.",
        },
        Self {
            id: "canary:180m-flash",
            name: "Canary 180M Flash",
            size: "580 MB",
            note: "Fastest, but misses more words. English, French, German or Spanish. Uses your Mac's language by default.",
        },
        Self {
            id: "whisper:small",
            name: "Whisper Small",
            size: "250 MB",
            note: "Smallest, 99 languages. About 2 s a sentence on an Intel Mac; weak on single words.",
        },
        Self {
            id: "whisper:turbo",
            name: "Whisper Turbo",
            size: "1.1 GB",
            note: "Accurate, 99 languages. Slow without a recent Mac: about 10 s a sentence on Intel. Uses up to 4 GB of memory.",
        },
    ];

    pub const fn is_default(self) -> bool {
        matches!(self.id.as_bytes(), b"parakeet:v3")
    }

    pub fn named(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.id == id)
    }

    /// Parses one `speech-model status` line (`"<spec> ready"` or `"<spec> missing"`).
    pub fn parse_status_line(line: &str) -> Option<(&'static str, SpeechModelState)> {
        let mut parts = line.split_whitespace();
        let id = parts.next()?;
        let state_str = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let model = Self::named(id)?;
        let state = SpeechModelState::parse_line(state_str)?;
        Some((model.id, state))
    }
}

/// Per-model install state (`SpeechModelState` in `Protocol.swift`).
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
    pub fn parse_line(line: &str) -> Option<Self> {
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next()?;
        let rest = parts.next();
        match kind {
            "unavailable" => Some(Self::Unavailable),
            "missing" => Some(Self::Missing),
            "ready" => Some(Self::Ready),
            "progress" => {
                let p: f64 = rest?.parse().ok()?;
                Some(Self::Downloading(p.clamp(0.0, 1.0)))
            }
            "error" => Some(Self::Failed(
                rest.unwrap_or("The speech model could not be installed.")
                    .to_owned(),
            )),
            _ => None,
        }
    }
}

/// Pure state machine for the on-device speech model installer (`SpeechInstall.swift`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeechInstall {
    states: BTreeMap<String, SpeechModelState>,
    working: Option<String>,
}

impl SpeechInstall {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn states(&self) -> &BTreeMap<String, SpeechModelState> {
        &self.states
    }

    pub fn working(&self) -> Option<&str> {
        self.working.as_deref()
    }

    pub fn state(&self, id: &str) -> SpeechModelState {
        self.states
            .get(id)
            .cloned()
            .unwrap_or(SpeechModelState::Checking)
    }

    pub fn installed(&self) -> Vec<&'static str> {
        LocalSpeechModel::ALL
            .iter()
            .filter(|m| matches!(self.states.get(m.id), Some(SpeechModelState::Ready)))
            .map(|m| m.id)
            .collect()
    }

    pub fn status_line(&mut self, line: &str) {
        let Some((id, state)) = LocalSpeechModel::parse_status_line(line) else {
            return;
        };
        if self.working.as_deref() == Some(id) {
            return;
        }
        self.states.insert(id.to_owned(), state);
    }

    pub fn begin(&mut self, id: &str) -> bool {
        if self.working.is_some()
            || LocalSpeechModel::named(id).is_none()
            || matches!(self.states.get(id), Some(SpeechModelState::Ready))
        {
            return false;
        }
        self.working = Some(id.to_owned());
        self.states
            .insert(id.to_owned(), SpeechModelState::Downloading(0.0));
        true
    }

    pub fn install_line(&mut self, line: &str) {
        let Some(id) = self.working.as_deref() else {
            return;
        };
        let Some(next_state) = SpeechModelState::parse_line(line) else {
            return;
        };
        if let Some(existing) = self.states.get_mut(id) {
            if let (SpeechModelState::Downloading(p), SpeechModelState::Downloading(before)) =
                (&next_state, &*existing)
                && p < before
            {
                return;
            }
            *existing = next_state;
        } else {
            self.states.insert(id.to_owned(), next_state);
        }
    }

    pub fn ended(&mut self) -> Option<String> {
        let id = self.working.take()?;
        match self.states.get(&id) {
            Some(SpeechModelState::Ready) => Some(id),
            Some(SpeechModelState::Failed(_)) => None,
            _ => {
                self.states.insert(
                    id,
                    SpeechModelState::Failed("The download stopped. Try again.".to_owned()),
                );
                None
            }
        }
    }

    pub fn cancel(&mut self) {
        if let Some(id) = self.working.take() {
            self.states.insert(id, SpeechModelState::Missing);
        }
    }

    pub fn removed(&mut self, id: &str) {
        if self.working.as_deref() != Some(id) {
            self.states.insert(id.to_owned(), SpeechModelState::Missing);
        }
    }

    pub fn progress(&self, id: &str) -> Option<f64> {
        match self.states.get(id) {
            Some(SpeechModelState::Downloading(p)) => Some(*p),
            _ => None,
        }
    }
}

// ============================================================================
// Isolated Render App State & Shot Definitions (OnboardingRender.swift)
// ============================================================================

/// Isolated throwaway app state populated by [`OnboardingRender::reset`] and each
/// [`OnboardingShot`] setup closure. Never reads real Keychain items or user settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderAppState {
    pub key_saved: bool,
    pub provider: String,
    pub model: String,
    pub chatgpt_sign_in: ChatGptSignIn,
    pub agent_accounts: BTreeMap<AgentCli, AgentAccount>,
    pub speech_model: String,
    pub capture_mode: CaptureMode,
    pub private_app: String,
    pub mode: InputMode,
    pub voice_on: bool,
    pub voice_engine: VoiceEngine,
    pub voice_local: bool,
    pub confirm_risky: bool,
    pub demo: DemoRunState,
    pub consent: Consent,
}

impl Default for RenderAppState {
    fn default() -> Self {
        let mut s = Self {
            key_saved: false,
            provider: String::new(),
            model: String::new(),
            chatgpt_sign_in: ChatGptSignIn::Missing,
            agent_accounts: BTreeMap::new(),
            speech_model: String::new(),
            capture_mode: CaptureMode::Screen,
            private_app: String::new(),
            mode: InputMode::Background,
            voice_on: false,
            voice_engine: VoiceEngine::System,
            voice_local: false,
            confirm_risky: true,
            demo: DemoRunState::Idle,
            consent: Consent::new(),
        };
        OnboardingRender::reset(&mut s);
        s
    }
}

impl RenderAppState {
    /// Recipients computed via `skystrike_core::ff_disclosure::recipients` matching
    /// `AppState.recipients(includeLive:)`.
    pub fn recipients(&self, include_live: bool) -> Vec<String> {
        let cfg = RecipientConfig {
            provider: &self.provider,
            model: if self.model.is_empty() {
                None
            } else {
                Some(self.model.as_str())
            },
            live_provider: if include_live {
                Some("gemini-live:gemini-live-1")
            } else {
                None
            },
            openai_key: self.key_saved,
            local_base_url: None,
            voice_local: self.voice_local,
            decider: None,
            brain_specs: &[],
        };
        disclosure_recipients(&cfg)
    }

    pub fn disclosure_accepted(&self) -> bool {
        self.consent.covers(&self.recipients(false))
    }

    pub fn shared_app(&self) -> Option<&str> {
        let trimmed = self.private_app.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    pub fn checking_accounts(&self) -> bool {
        self.agent_accounts.is_empty()
            || self
                .agent_accounts
                .values()
                .any(|&a| a == AgentAccount::Checking)
    }

    pub fn signed_in_clis(&self) -> Vec<AgentCli> {
        AgentCli::ALL
            .into_iter()
            .filter(|cli| {
                self.agent_accounts
                    .get(cli)
                    .is_some_and(|acc| acc.is_signed_in())
            })
            .collect()
    }

    /// Mirrors `OnboardingView.showManual` (`OnboardingAgentStep.swift`).
    pub fn show_manual(&self, manual_open: Option<bool>) -> bool {
        manual_open.unwrap_or_else(|| {
            const MANUAL: &[&str] = &[
                "OpenAI",
                "Anthropic",
                "Gemini",
                "OpenRouter",
                "DeepSeek",
                "Local",
            ];
            let no_signed_in = !self.agent_accounts.values().any(|acc| acc.is_signed_in());
            if no_signed_in && !self.checking_accounts() {
                return true;
            }
            let is_manual = MANUAL.contains(&self.provider.as_str());
            let has_key = self.provider == "Local" || self.key_saved;
            is_manual && has_key
        })
    }

    /// Projects this render state + shot metadata into an [`OnboardingState`] for live `egui` previews.
    pub fn to_onboarding_state(&self, shot: &OnboardingShot) -> OnboardingState {
        let recipients = self.recipients(false);
        let disclosure_accepted = self.consent.covers(&recipients);
        let disclosure_text = first_run(&recipients, self.voice_local, false);
        let grants = shot.grants.unwrap_or([true, false, false]);
        let speech_models = LocalSpeechModel::ALL
            .iter()
            .map(|m| SpeechModelOption {
                id: m.id.to_owned(),
                name: m.name.to_owned(),
                size_label: m.size.to_owned(),
                note: m.note.to_owned(),
                is_default: m.is_default(),
                status: match shot.speech.state(m.id) {
                    SpeechModelState::Ready => SpeechInstallStatus::Ready,
                    SpeechModelState::Downloading(p) => SpeechInstallStatus::Downloading(p as f32),
                    SpeechModelState::Failed(why) => SpeechInstallStatus::Failed(why),
                    SpeechModelState::Checking
                    | SpeechModelState::Unavailable
                    | SpeechModelState::Missing => SpeechInstallStatus::Available,
                },
            })
            .collect();
        OnboardingState {
            flow: OnboardingFlow::walked(shot.step),
            is_static: true,
            disclosure_accepted,
            shown_recipients: recipients,
            disclosure_text,
            capture_mode: self.capture_mode,
            private_app: self.private_app.clone(),
            selected_agent: self.provider.clone(),
            has_api_key: self.key_saved,
            selected_speech_model: self.speech_model.clone(),
            speech_models,
            grants: [grants[0], grants[1], grants[2], false],
            guide: shot.guide,
            mode: self.mode,
            confirm_risky: self.confirm_risky,
            demo: self.demo.clone(),
            ..OnboardingState::default()
        }
    }
}

/// One onboarding screenshot configuration (`OnboardingRender.Shot`).
#[derive(Clone)]
pub struct OnboardingShot {
    pub name: String,
    pub step: OnboardingStep,
    pub guide: GuidePhase,
    /// Accessibility, Screen Recording, Microphone; `None` means use host state.
    pub grants: Option<[bool; 3]>,
    /// The speech installer state as shown (no brain is queried).
    pub speech: SpeechInstall,
    pub key_check: KeyCheckPhase,
    pub manual_open: Option<bool>,
    pub setup: fn(&mut RenderAppState),
}

impl std::fmt::Debug for OnboardingShot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnboardingShot")
            .field("name", &self.name)
            .field("step", &self.step)
            .field("guide", &self.guide)
            .field("grants", &self.grants)
            .field("speech", &self.speech)
            .field("key_check", &self.key_check)
            .field("manual_open", &self.manual_open)
            .finish()
    }
}

fn noop_setup(_: &mut RenderAppState) {}

impl OnboardingShot {
    pub fn new(name: impl Into<String>, step: OnboardingStep) -> Self {
        Self {
            name: name.into(),
            step,
            guide: GuidePhase::Idle,
            grants: Some([true, false, false]),
            speech: OnboardingRender::speech(&[], None, 0.0),
            key_check: KeyCheckPhase::Idle,
            manual_open: None,
            setup: noop_setup,
        }
    }

    pub fn with_guide(mut self, guide: GuidePhase) -> Self {
        self.guide = guide;
        self
    }

    pub fn with_grants(mut self, grants: Option<[bool; 3]>) -> Self {
        self.grants = grants;
        self
    }

    pub fn with_speech(mut self, speech: SpeechInstall) -> Self {
        self.speech = speech;
        self
    }

    pub fn with_key_check(mut self, key_check: KeyCheckPhase) -> Self {
        self.key_check = key_check;
        self
    }

    pub fn with_manual_open(mut self, manual_open: Option<bool>) -> Self {
        self.manual_open = manual_open;
        self
    }

    pub fn with_setup(mut self, setup: fn(&mut RenderAppState)) -> Self {
        self.setup = setup;
        self
    }

    /// Resets `state` to first-launch defaults and applies this shot's setup hook.
    pub fn apply_to(&self, state: &mut RenderAppState) {
        OnboardingRender::reset(state);
        (self.setup)(state);
    }

    /// Output PNG filename (`"<shot.name>-<light|dark>.png"`).
    pub fn filename(&self, scheme: ColorScheme) -> String {
        format!("{}-{}.png", self.name, scheme.suffix())
    }
}

/// Errors produced by headless onboarding PNG rendering.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("failed to allocate {width}x{height} software pixmap")]
    PixmapAllocation { width: u32, height: u32 },
    #[error("failed to encode PNG image: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error writing rendered PNG: {0}")]
    Io(#[from] std::io::Error),
}

/// Summary of a batch [`OnboardingRender::run`] execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderReport {
    pub written: Vec<PathBuf>,
    pub failed: Vec<(PathBuf, String)>,
}

impl RenderReport {
    pub fn all_ok(&self) -> bool {
        self.failed.is_empty() && !self.written.is_empty()
    }
}

/// Headless onboarding screenshot catalog and 2x software PNG renderer (`OnboardingRender.swift`).
pub struct OnboardingRender;

impl OnboardingRender {
    pub const SUITE: &'static str = RENDER_SUITE;
    pub const KEYCHAIN_SERVICE: &'static str = KEYCHAIN_SERVICE;

    /// Maps `--shot onboarding-<name>` names (including the legacy seven-page names) to an
    /// [`OnboardingStep`].
    pub fn step_named(name: &str) -> OnboardingStep {
        match name {
            "share" => OnboardingStep::Share,
            "permissions" => OnboardingStep::Permissions,
            "voice" => OnboardingStep::Voice,
            "modes" | "try" | "practice" => OnboardingStep::Practice,
            _ => OnboardingStep::Agent, // "", "agent", "model"
        }
    }

    /// Synthetic CLI account map for the agent page: no CLI process is ever launched.
    pub fn accounts(signed_in: &[AgentCli]) -> BTreeMap<AgentCli, AgentAccount> {
        AgentCli::ALL
            .into_iter()
            .map(|cli| {
                let status = if signed_in.contains(&cli) {
                    AgentAccount::SignedIn
                } else {
                    AgentAccount::Missing
                };
                (cli, status)
            })
            .collect()
    }

    /// Synthetic speech installer state: `ready` models installed, `downloading` at `progress`.
    pub fn speech(ready: &[&str], downloading: Option<&str>, progress: f64) -> SpeechInstall {
        let mut s = SpeechInstall::new();
        for m in LocalSpeechModel::ALL {
            let state = if ready.contains(&m.id) {
                SpeechModelState::Ready
            } else {
                SpeechModelState::Missing
            };
            s.states.insert(m.id.to_owned(), state);
        }
        if let Some(dl) = downloading
            && s.begin(dl)
        {
            let clamped = progress.clamp(0.0, 1.0);
            if let Some(existing) = s.states.get_mut(dl) {
                *existing = SpeechModelState::Downloading(clamped);
            }
        }
        s
    }

    /// Resets `state` to the canonical first-launch shape: OpenAI picked, no key, Live off,
    /// consent given so later steps display their normal state.
    pub fn reset(s: &mut RenderAppState) {
        s.key_saved = false;
        s.provider.clear();
        s.provider.push_str("OpenAI");
        s.model.clear();
        s.model.push_str(DEFAULT_OPENAI_MODEL);
        s.chatgpt_sign_in = ChatGptSignIn::Missing;
        s.agent_accounts = Self::accounts(&[]);
        s.speech_model.clear();
        s.capture_mode = CaptureMode::Screen;
        s.private_app.clear();
        s.mode = InputMode::Background;
        s.voice_on = false;
        s.voice_engine = VoiceEngine::System;
        s.voice_local = false;
        s.confirm_risky = true;
        s.demo = DemoRunState::Idle;
        let recipients = s.recipients(false);
        s.consent = Consent::with_accepted(recipients);
    }

    /// Returns all 15 canonical onboarding shots matching `OnboardingRender.shots`.
    pub fn shots() -> Vec<OnboardingShot> {
        vec![
            OnboardingShot::new("1-agent", OnboardingStep::Agent).with_setup(|s| {
                s.agent_accounts =
                    Self::accounts(&[AgentCli::Codex, AgentCli::Claude, AgentCli::Antigravity]);
                s.chatgpt_sign_in = ChatGptSignIn::ChatGpt;
            }),
            OnboardingShot::new("1-agent-chatgpt", OnboardingStep::Agent).with_setup(|s| {
                s.agent_accounts = Self::accounts(&[AgentCli::Codex, AgentCli::Claude]);
                s.chatgpt_sign_in = ChatGptSignIn::ChatGpt;
                s.provider = CHATGPT_PLAN_PROVIDER.to_owned();
                s.model = "default".to_owned();
            }),
            OnboardingShot::new("1-agent-manual", OnboardingStep::Agent)
                .with_key_check(KeyCheckPhase::Done(KeyCheckVerdict::Refused))
                .with_setup(|s| {
                    s.agent_accounts = Self::accounts(&[]);
                    s.provider = "Anthropic".to_owned();
                    s.model = DEFAULT_ANTHROPIC_MODEL.to_owned();
                }),
            OnboardingShot::new("1-agent-checking", OnboardingStep::Agent).with_setup(|s| {
                s.agent_accounts = AgentCli::ALL
                    .into_iter()
                    .map(|cli| (cli, AgentAccount::Checking))
                    .collect();
            }),
            OnboardingShot::new("1-share", OnboardingStep::Share),
            OnboardingShot::new("1-share-private", OnboardingStep::Share).with_setup(|s| {
                s.capture_mode = CaptureMode::App;
                s.private_app = "Safari".to_owned();
            }),
            OnboardingShot::new("2-permissions", OnboardingStep::Permissions),
            OnboardingShot::new("2-permissions-none", OnboardingStep::Permissions)
                .with_grants(Some([false, false, false])),
            OnboardingShot::new("2-permissions-all", OnboardingStep::Permissions)
                .with_grants(Some([true, true, true])),
            OnboardingShot::new("3-voice", OnboardingStep::Voice),
            OnboardingShot::new("3-voice-downloading", OnboardingStep::Voice).with_speech(
                Self::speech(&["whisper:small"], Some(LocalSpeechModel::DEFAULT_ID), 0.68),
            ),
            OnboardingShot::new("3-voice-ready", OnboardingStep::Voice)
                .with_speech(Self::speech(&[LocalSpeechModel::DEFAULT_ID], None, 0.0))
                .with_setup(|s| {
                    s.speech_model = LocalSpeechModel::DEFAULT_ID.to_owned();
                    s.voice_on = true;
                }),
            OnboardingShot::new("4-practice", OnboardingStep::Practice),
            OnboardingShot::new("4-practice-typing", OnboardingStep::Practice)
                .with_guide(GuidePhase::Typing),
            OnboardingShot::new("4-practice-done", OnboardingStep::Practice)
                .with_guide(GuidePhase::Done),
        ]
    }

    /// Renders a single [`OnboardingShot`] in `scheme` at `scale` (`2` => `1440 x 1400`)
    /// into a software `tiny_skia::Pixmap` with zero GPU or window-server dependency.
    pub fn render_pixmap(
        shot: &OnboardingShot,
        scheme: ColorScheme,
        scale: u32,
    ) -> Result<Pixmap, RenderError> {
        let scale_u32 = scale.max(1);
        let width = RENDER_LOGICAL_WIDTH * scale_u32;
        let height = RENDER_LOGICAL_HEIGHT * scale_u32;
        let mut pixmap =
            Pixmap::new(width, height).ok_or(RenderError::PixmapAllocation { width, height })?;

        let mut state = RenderAppState::default();
        (shot.setup)(&mut state);

        let dark = scheme.is_dark();
        let colors = ObPalette::resolve(dark);
        let flow = OnboardingFlow::walked(shot.step);
        let s = scale_u32 as f32;
        let w = RENDER_LOGICAL_WIDTH as f32;
        let h = RENDER_LOGICAL_HEIGHT as f32;

        // Full-sheet surface background
        pixmap.fill(color32_to_skia(colors.surface));

        // 1. Top bar (brand + 3 step pills)
        let top_bar_h = 56.0;
        render_top_bar(&mut pixmap, &colors, &flow, w, s);

        // 2. Decorative sky hero band (Share: 160, Permissions: 132, Practice: 168; Agent/Voice: 0)
        let hero_h = shot.step.hero_height();
        let mut cursor_y = top_bar_h;
        if hero_h > 0.0 {
            render_sky_band(&mut pixmap, &colors, 0.0, cursor_y, w, hero_h, s);
            match shot.step {
                OnboardingStep::Share => {
                    let art = ShareArt {
                        recipients: state.recipients(false),
                        private_app: if state.capture_mode == CaptureMode::App {
                            state.shared_app().map(str::to_owned)
                        } else {
                            None
                        },
                    };
                    art.paint_skia(&mut pixmap, 0.0, cursor_y, w, hero_h, s);
                }
                OnboardingStep::Permissions => {
                    let art = PermissionsArt::new(shot.grants.unwrap_or([true, false, false]));
                    art.paint_skia(&mut pixmap, 0.0, cursor_y, w, hero_h, s);
                }
                OnboardingStep::Practice => {
                    let stage = PracticeStage::new(shot.guide);
                    stage.paint_skia(&mut pixmap, 0.0, cursor_y, w, hero_h, s);
                }
                OnboardingStep::Agent | OnboardingStep::Voice => {}
            }
            cursor_y += hero_h;
        }

        // 3. Header + step body
        let footer_h = 66.0;
        let body_top = cursor_y + 16.0;
        let body_max_y = h - footer_h - 8.0;
        render_step_content(
            &mut pixmap,
            &colors,
            &state,
            shot,
            40.0,
            body_top,
            w - 80.0,
            body_max_y,
            s,
        );

        // 4. Footer divider + navigation controls
        let divider_y = h - footer_h;
        skia_fill_rect(
            &mut pixmap,
            0.0,
            divider_y * s,
            w * s,
            1.0 * s,
            color32_rgba(colors.line),
        );
        render_footer(
            &mut pixmap,
            &colors,
            &state,
            shot,
            &flow,
            divider_y,
            w,
            footer_h,
            s,
        );

        Ok(pixmap)
    }

    /// Renders a single shot to PNG-encoded bytes.
    pub fn render_shot_png(
        shot: &OnboardingShot,
        scheme: ColorScheme,
        scale: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let pixmap = Self::render_pixmap(shot, scheme, scale)?;
        pixmap_to_png_bytes(&pixmap)
    }

    /// Renders all 15 onboarding shots in both light and dark modes at `2x` (`1440 x 1400`)
    /// into `dir`. Creates `dir` if it does not exist.
    pub fn run(dir: impl AsRef<Path>) -> RenderReport {
        let shots = Self::shots();
        Self::run_shots(dir, &shots, &ColorScheme::ALL, RENDER_SCALE)
    }

    /// Renders the specified `shots` and `schemes` at `scale` into `dir`.
    pub fn run_shots(
        dir: impl AsRef<Path>,
        shots: &[OnboardingShot],
        schemes: &[ColorScheme],
        scale: u32,
    ) -> RenderReport {
        let mut report = RenderReport {
            written: Vec::with_capacity(shots.len().saturating_mul(schemes.len())),
            failed: Vec::new(),
        };
        let out_dir = dir.as_ref();
        if let Err(err) = std::fs::create_dir_all(out_dir) {
            report.failed.push((out_dir.to_path_buf(), err.to_string()));
            return report;
        }

        for shot in shots {
            for &scheme in schemes {
                let path = out_dir.join(shot.filename(scheme));
                match Self::render_shot_png(shot, scheme, scale)
                    .and_then(|bytes| std::fs::write(&path, bytes).map_err(RenderError::Io))
                {
                    Ok(()) => report.written.push(path),
                    Err(err) => report.failed.push((path, err.to_string())),
                }
            }
        }
        report
    }
}

// ============================================================================
// Software Compositing Helpers (Top bar, Sky Band, Step Bodies, Footer, PNG)
// ============================================================================

fn render_top_bar(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    flow: &OnboardingFlow,
    width: f32,
    s: f32,
) {
    let y = 20.0;
    draw_vector_text(
        pixmap,
        "Freefall",
        28.0 * s,
        (y + 4.0) * s,
        15.0 * s,
        color32_rgba(colors.ink),
    );

    // Step pills on the right
    let active_tab = flow.step().tab();
    let mut pill_x = width - 28.0;
    let pill_h = 26.0;
    let pill_font = 11.5 * s;

    for tab in OnboardingTab::ALL.iter().rev() {
        let done = match active_tab {
            Some(curr) => *tab < curr,
            None => true,
        };
        let active = active_tab == Some(*tab);
        let label = if done {
            format!("v {}", tab.name())
        } else {
            format!("{} {}", tab.number(), tab.name())
        };
        let tw = measure_vector_text(&label, pill_font);
        let pill_w = tw / s + 22.0;
        pill_x -= pill_w;

        let (fill, fg, border) = if active {
            (colors.action, colors.action_text, None)
        } else if done {
            (colors.card, colors.ok, Some(colors.ok))
        } else {
            (colors.card, colors.ink2, Some(colors.line))
        };

        skia_fill_round_rect(
            pixmap,
            pill_x * s,
            y * s,
            pill_w * s,
            pill_h * s,
            (pill_h * 0.5) * s,
            color32_rgba(fill),
        );
        if let Some(b) = border {
            skia_stroke_round_rect(
                pixmap,
                pill_x * s,
                y * s,
                pill_w * s,
                pill_h * s,
                (pill_h * 0.5) * s,
                1.0 * s,
                color32_rgba(b),
            );
        }
        draw_vector_text(
            pixmap,
            &label,
            (pill_x + 11.0) * s,
            (y + 7.5) * s,
            pill_font,
            color32_rgba(fg),
        );
        pill_x -= 8.0;
    }
}

fn render_sky_band(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    s: f32,
) {
    let stops = vec![
        GradientStop::new(0.0, color32_to_skia(colors.sky[0])),
        GradientStop::new(0.33, color32_to_skia(colors.sky[1])),
        GradientStop::new(0.67, color32_to_skia(colors.sky[2])),
        GradientStop::new(1.0, color32_to_skia(colors.sky[3])),
    ];
    let mut paint = Paint {
        anti_alias: true,
        ..Paint::default()
    };
    if let Some(shader) = LinearGradient::new(
        Point::from_xy(x * s, y * s),
        Point::from_xy(x * s, (y + height) * s),
        stops,
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        paint.shader = shader;
    } else {
        paint.set_color(color32_to_skia(colors.sky[0]));
    }
    if let Some(rect) = SkiaRect::from_xywh(x * s, y * s, width * s, height * s) {
        let path = PathBuilder::from_rect(rect);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_step_content(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    state: &RenderAppState,
    shot: &OnboardingShot,
    x: f32,
    y: f32,
    width: f32,
    max_y: f32,
    s: f32,
) {
    let grants = shot.grants.unwrap_or([true, false, false]);
    let all_granted = grants.iter().all(|&g| g);
    let (title, subtitle) = match shot.step {
        OnboardingStep::Agent => (
            "Pick your agent",
            "It plans every step. Use an account already on this Mac, or set one up.",
        ),
        OnboardingStep::Share => (
            "What is sent, and to whom",
            "Nothing leaves your Mac until you agree.",
        ),
        OnboardingStep::Permissions if all_granted => (
            "All allowed",
            "It can see, hear and act. Nothing more to do here.",
        ),
        OnboardingStep::Permissions => (
            "Let it see, hear and act",
            "Allowed ones fold away. Each button opens the right page in System Settings.",
        ),
        OnboardingStep::Voice => (
            "Talk to it",
            "Pick a speech model to keep your voice on this Mac. Answers appear written on screen.",
        ),
        OnboardingStep::Practice => (
            "Try it safely",
            "Optional. A practice app, right here; nothing on your Mac is touched.",
        ),
    };

    draw_vector_text(
        pixmap,
        title,
        x * s,
        y * s,
        22.0 * s,
        color32_rgba(colors.ink),
    );
    draw_vector_text(
        pixmap,
        subtitle,
        x * s,
        (y + 30.0) * s,
        12.5 * s,
        color32_rgba(colors.ink2),
    );

    let body_y = y + 58.0;
    match shot.step {
        OnboardingStep::Agent => {
            render_agent_body(pixmap, colors, state, shot, x, body_y, width, max_y, s);
        }
        OnboardingStep::Share => {
            render_share_body(pixmap, colors, state, x, body_y, width, s);
        }
        OnboardingStep::Permissions => {
            render_permissions_body(pixmap, colors, grants, x, body_y, width, s);
        }
        OnboardingStep::Voice => {
            render_voice_body(pixmap, colors, state, shot, x, body_y, width, max_y, s);
        }
        OnboardingStep::Practice => {
            render_practice_body(pixmap, colors, shot.guide, x, body_y, width, s);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_agent_body(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    state: &RenderAppState,
    shot: &OnboardingShot,
    x: f32,
    mut y: f32,
    width: f32,
    max_y: f32,
    s: f32,
) {
    draw_vector_text(
        pixmap,
        "Signed in on this Mac",
        x * s,
        y * s,
        13.5 * s,
        color32_rgba(colors.ink),
    );
    y += 24.0;

    if state.checking_accounts() {
        draw_vector_text(
            pixmap,
            "Looking for agents signed in on this Mac...",
            x * s,
            y * s,
            12.0 * s,
            color32_rgba(colors.ink2),
        );
        y += 28.0;
    } else {
        let clis = state.signed_in_clis();
        if clis.is_empty() {
            draw_vector_text(
                pixmap,
                "No signed-in agent found on this Mac. Set one up below.",
                x * s,
                y * s,
                12.0 * s,
                color32_rgba(colors.ink2),
            );
            y += 28.0;
        } else {
            let row_h = 54.0;
            let card_h = clis.len() as f32 * row_h;
            skia_fill_round_rect(
                pixmap,
                x * s,
                y * s,
                width * s,
                card_h * s,
                14.0 * s,
                color32_rgba(colors.card),
            );
            skia_stroke_round_rect(
                pixmap,
                x * s,
                y * s,
                width * s,
                card_h * s,
                14.0 * s,
                1.0 * s,
                color32_rgba(colors.line),
            );
            for (idx, cli) in clis.iter().enumerate() {
                let ry = y + idx as f32 * row_h;
                if idx > 0 {
                    skia_fill_rect(
                        pixmap,
                        (x + 14.0) * s,
                        ry * s,
                        (width - 28.0) * s,
                        1.0 * s,
                        color32_rgba(colors.line),
                    );
                }
                let selected = cli.direct_provider() == Some(state.provider.as_str());
                skia_fill_round_rect(
                    pixmap,
                    (x + 12.0) * s,
                    (ry + 10.0) * s,
                    34.0 * s,
                    34.0 * s,
                    9.0 * s,
                    color32_rgba(if selected {
                        colors.action
                    } else {
                        colors.surface
                    }),
                );
                draw_vector_text(
                    pixmap,
                    cli.account_name(),
                    (x + 56.0) * s,
                    (ry + 11.0) * s,
                    12.5 * s,
                    color32_rgba(colors.ink),
                );
                draw_vector_text(
                    pixmap,
                    cli.card_line(),
                    (x + 56.0) * s,
                    (ry + 30.0) * s,
                    10.0 * s,
                    color32_rgba(colors.ink2),
                );
                if selected {
                    draw_vector_text(
                        pixmap,
                        "Selected",
                        (x + width - 78.0) * s,
                        (ry + 20.0) * s,
                        11.5 * s,
                        color32_rgba(colors.accent_text),
                    );
                } else {
                    let btn_w = 112.0;
                    skia_fill_round_rect(
                        pixmap,
                        (x + width - btn_w - 12.0) * s,
                        (ry + 13.0) * s,
                        btn_w * s,
                        28.0 * s,
                        8.0 * s,
                        color32_rgba(colors.surface),
                    );
                    skia_stroke_round_rect(
                        pixmap,
                        (x + width - btn_w - 12.0) * s,
                        (ry + 13.0) * s,
                        btn_w * s,
                        28.0 * s,
                        8.0 * s,
                        1.0 * s,
                        color32_rgba(colors.line),
                    );
                    draw_vector_text(
                        pixmap,
                        cli.button_title(),
                        (x + width - btn_w - 2.0) * s,
                        (ry + 21.0) * s,
                        10.5 * s,
                        color32_rgba(colors.ink),
                    );
                }
            }
            y += card_h + 16.0;
        }
    }

    if state.show_manual(shot.manual_open) && y + 120.0 <= max_y {
        draw_vector_text(
            pixmap,
            "Configure manually",
            x * s,
            y * s,
            13.0 * s,
            color32_rgba(colors.ink),
        );
        y += 22.0;
        let card_h = (max_y - y - 10.0).clamp(112.0, 172.0);
        skia_fill_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            card_h * s,
            14.0 * s,
            color32_rgba(colors.card),
        );
        skia_stroke_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            card_h * s,
            14.0 * s,
            1.0 * s,
            color32_rgba(colors.line),
        );

        // Provider segment pills
        let mut sx = x + 14.0;
        let sy = y + 14.0;
        for prov in [
            "OpenAI",
            "Anthropic",
            "Gemini",
            "OpenRouter",
            "DeepSeek",
            "Ollama",
        ] {
            let on = state.provider.eq_ignore_ascii_case(prov)
                || (prov == "Ollama" && state.provider == "Local");
            let pw = measure_vector_text(prov, 10.5 * s) / s + 18.0;
            skia_fill_round_rect(
                pixmap,
                sx * s,
                sy * s,
                pw * s,
                26.0 * s,
                13.0 * s,
                color32_rgba(if on { colors.action } else { colors.surface }),
            );
            draw_vector_text(
                pixmap,
                prov,
                (sx + 9.0) * s,
                (sy + 8.0) * s,
                10.5 * s,
                color32_rgba(if on { colors.action_text } else { colors.ink }),
            );
            sx += pw + 6.0;
        }

        // Static key field lookalike
        let ky = sy + 38.0;
        skia_fill_round_rect(
            pixmap,
            (x + 14.0) * s,
            ky * s,
            340.0 * s,
            28.0 * s,
            6.0 * s,
            color32_rgba(colors.surface),
        );
        skia_stroke_round_rect(
            pixmap,
            (x + 14.0) * s,
            ky * s,
            340.0 * s,
            28.0 * s,
            6.0 * s,
            1.0 * s,
            color32_rgba(colors.line),
        );
        let placeholder = format!("Paste your {} key", state.provider);
        draw_vector_text(
            pixmap,
            &placeholder,
            (x + 24.0) * s,
            (ky + 9.0) * s,
            11.0 * s,
            color32_rgba(colors.ink2),
        );

        // Key check verdict message (e.g. Refused in 1-agent-manual)
        let mut next_y = ky + 38.0;
        if let KeyCheckPhase::Done(verdict) = shot.key_check {
            draw_vector_text(
                pixmap,
                verdict.message(),
                (x + 14.0) * s,
                next_y * s,
                10.5 * s,
                color32_rgba(if verdict.saves() {
                    colors.ok
                } else {
                    colors.ink
                }),
            );
            next_y += 22.0;
        }
        let model_line = format!("Model: {}", state.model);
        draw_vector_text(
            pixmap,
            &model_line,
            (x + 14.0) * s,
            next_y * s,
            11.0 * s,
            color32_rgba(colors.ink2),
        );
    }
}

fn render_share_body(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    state: &RenderAppState,
    x: f32,
    y: f32,
    width: f32,
    s: f32,
) {
    let recipients = state.recipients(false);
    let summary = first_run(&recipients, state.voice_local, false);
    skia_fill_round_rect(
        pixmap,
        x * s,
        y * s,
        width * s,
        74.0 * s,
        14.0 * s,
        color32_rgba(colors.card),
    );
    skia_stroke_round_rect(
        pixmap,
        x * s,
        y * s,
        width * s,
        74.0 * s,
        14.0 * s,
        1.0 * s,
        color32_rgba(colors.line),
    );
    let split_idx = summary
        .char_indices()
        .nth(78)
        .map_or(summary.len(), |(idx, _)| idx);
    draw_vector_text(
        pixmap,
        &summary[..split_idx],
        (x + 14.0) * s,
        (y + 18.0) * s,
        11.0 * s,
        color32_rgba(colors.ink),
    );
    if split_idx < summary.len() {
        let rest = &summary[split_idx..];
        let line2_end = rest
            .char_indices()
            .nth(78)
            .map_or(rest.len(), |(idx, _)| idx);
        draw_vector_text(
            pixmap,
            &rest[..line2_end],
            (x + 14.0) * s,
            (y + 38.0) * s,
            11.0 * s,
            color32_rgba(colors.ink),
        );
    }

    // Whole screen vs Private mode toggle pills
    let seg_y = y + 92.0;
    let is_private = state.capture_mode == CaptureMode::App;
    for (idx, (label, on)) in [
        ("Whole screen", !is_private),
        ("Private (one app)", is_private),
    ]
    .into_iter()
    .enumerate()
    {
        let px = x + idx as f32 * 146.0;
        skia_fill_round_rect(
            pixmap,
            px * s,
            seg_y * s,
            136.0 * s,
            30.0 * s,
            15.0 * s,
            color32_rgba(if on { colors.action } else { colors.card }),
        );
        draw_vector_text(
            pixmap,
            label,
            (px + 14.0) * s,
            (seg_y + 9.0) * s,
            11.0 * s,
            color32_rgba(if on { colors.action_text } else { colors.ink }),
        );
    }

    if is_private {
        let app_label = format!(
            "Shared app: {}",
            state.shared_app().unwrap_or("Pick an app")
        );
        skia_fill_round_rect(
            pixmap,
            (x + 300.0) * s,
            seg_y * s,
            180.0 * s,
            30.0 * s,
            6.0 * s,
            color32_rgba(colors.surface),
        );
        skia_stroke_round_rect(
            pixmap,
            (x + 300.0) * s,
            seg_y * s,
            180.0 * s,
            30.0 * s,
            6.0 * s,
            1.0 * s,
            color32_rgba(colors.line),
        );
        draw_vector_text(
            pixmap,
            &app_label,
            (x + 312.0) * s,
            (seg_y + 9.0) * s,
            11.0 * s,
            color32_rgba(colors.ink),
        );
    }
}

fn render_permissions_body(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    grants: [bool; 3],
    x: f32,
    mut y: f32,
    width: f32,
    s: f32,
) {
    let perms = [
        OnboardingPermission::Accessibility,
        OnboardingPermission::ScreenRecording,
        OnboardingPermission::Microphone,
    ];
    let focuses = PermissionFocus::rows(&grants, &[]);

    for (idx, perm) in perms.into_iter().enumerate() {
        let info = perm.info();
        let focus = focuses[idx];
        let row_h = if focus == PermissionFocus::Current {
            66.0
        } else {
            44.0
        };
        let fill = if focus == PermissionFocus::Current {
            colors.card_on
        } else {
            colors.card
        };
        let border = if focus == PermissionFocus::Current {
            colors.action
        } else {
            colors.line
        };
        skia_fill_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            row_h * s,
            12.0 * s,
            color32_rgba(fill),
        );
        skia_stroke_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            row_h * s,
            12.0 * s,
            if focus == PermissionFocus::Current {
                2.0
            } else {
                1.0
            } * s,
            color32_rgba(border),
        );
        draw_vector_text(
            pixmap,
            info.name,
            (x + 14.0) * s,
            (y + 14.0) * s,
            13.0 * s,
            color32_rgba(colors.ink),
        );
        if focus == PermissionFocus::Current {
            draw_vector_text(
                pixmap,
                info.why,
                (x + 14.0) * s,
                (y + 38.0) * s,
                10.5 * s,
                color32_rgba(colors.ink2),
            );
        }
        let tag = match focus {
            PermissionFocus::Done => ("Allowed", colors.ok),
            PermissionFocus::Current => ("Open Settings", colors.action),
            PermissionFocus::Waiting => ("Not yet", colors.ink2),
        };
        draw_vector_text(
            pixmap,
            tag.0,
            (x + width - 98.0) * s,
            (y + 15.0) * s,
            11.5 * s,
            color32_rgba(tag.1),
        );
        y += row_h + 10.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_voice_body(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    state: &RenderAppState,
    shot: &OnboardingShot,
    x: f32,
    mut y: f32,
    width: f32,
    max_y: f32,
    s: f32,
) {
    for model in LocalSpeechModel::ALL {
        if y + 58.0 > max_y {
            break;
        }
        let m_state = shot.speech.states().get(model.id);
        let in_use =
            state.speech_model == model.id && matches!(m_state, Some(SpeechModelState::Ready));
        let row_h = 54.0;
        skia_fill_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            row_h * s,
            12.0 * s,
            color32_rgba(if in_use { colors.card_on } else { colors.card }),
        );
        skia_stroke_round_rect(
            pixmap,
            x * s,
            y * s,
            width * s,
            row_h * s,
            12.0 * s,
            if in_use { 2.0 } else { 1.0 } * s,
            color32_rgba(if in_use { colors.action } else { colors.line }),
        );
        let title = format!("{} ({})", model.name, model.size);
        draw_vector_text(
            pixmap,
            &title,
            (x + 14.0) * s,
            (y + 11.0) * s,
            12.5 * s,
            color32_rgba(colors.ink),
        );
        let note_end = model
            .note
            .char_indices()
            .nth(64)
            .map_or(model.note.len(), |(idx, _)| idx);
        draw_vector_text(
            pixmap,
            &model.note[..note_end],
            (x + 14.0) * s,
            (y + 31.0) * s,
            10.0 * s,
            color32_rgba(colors.ink2),
        );

        match m_state {
            Some(SpeechModelState::Ready) => {
                let status = if in_use { "In use" } else { "Ready" };
                draw_vector_text(
                    pixmap,
                    status,
                    (x + width - 74.0) * s,
                    (y + 20.0) * s,
                    11.5 * s,
                    color32_rgba(colors.ok),
                );
            }
            Some(SpeechModelState::Downloading(p)) => {
                let bar_w = 110.0;
                let bar_x = x + width - bar_w - 58.0;
                let bar_y = y + 23.0;
                skia_fill_round_rect(
                    pixmap,
                    bar_x * s,
                    bar_y * s,
                    bar_w * s,
                    8.0 * s,
                    4.0 * s,
                    color32_rgba(colors.line),
                );
                skia_fill_round_rect(
                    pixmap,
                    bar_x * s,
                    bar_y * s,
                    (bar_w * p.clamp(0.0, 1.0) as f32) * s,
                    8.0 * s,
                    4.0 * s,
                    color32_rgba(colors.action),
                );
                let pct = format!("{} %", (*p * 100.0) as u32);
                draw_vector_text(
                    pixmap,
                    &pct,
                    (bar_x + bar_w + 10.0) * s,
                    (y + 20.0) * s,
                    11.0 * s,
                    color32_rgba(colors.ink2),
                );
            }
            Some(SpeechModelState::Failed(why)) => {
                draw_vector_text(
                    pixmap,
                    why,
                    (x + width - 110.0) * s,
                    (y + 20.0) * s,
                    10.5 * s,
                    color32_rgba(colors.accent_text),
                );
            }
            None
            | Some(
                SpeechModelState::Missing
                | SpeechModelState::Checking
                | SpeechModelState::Unavailable,
            ) => {
                draw_vector_text(
                    pixmap,
                    "Download",
                    (x + width - 80.0) * s,
                    (y + 20.0) * s,
                    11.5 * s,
                    color32_rgba(colors.accent_text),
                );
            }
        }
        y += row_h + 10.0;
    }

    if y + 24.0 <= max_y {
        let spoken = if state.voice_on {
            "Spoken replies: On"
        } else {
            "Spoken replies: Off"
        };
        draw_vector_text(
            pixmap,
            spoken,
            x * s,
            (y + 4.0) * s,
            11.5 * s,
            color32_rgba(colors.ink2),
        );
    }
}

fn render_practice_body(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    guide: GuidePhase,
    x: f32,
    y: f32,
    width: f32,
    s: f32,
) {
    skia_fill_round_rect(
        pixmap,
        x * s,
        y * s,
        width * s,
        64.0 * s,
        14.0 * s,
        color32_rgba(colors.card),
    );
    skia_stroke_round_rect(
        pixmap,
        x * s,
        y * s,
        width * s,
        64.0 * s,
        14.0 * s,
        1.0 * s,
        color32_rgba(colors.line),
    );
    draw_vector_text(
        pixmap,
        guide.caption(),
        (x + 16.0) * s,
        (y + 24.0) * s,
        12.5 * s,
        color32_rgba(colors.ink),
    );
}

#[allow(clippy::too_many_arguments)]
fn render_footer(
    pixmap: &mut Pixmap,
    colors: &ObColors,
    state: &RenderAppState,
    shot: &OnboardingShot,
    flow: &OnboardingFlow,
    top_y: f32,
    width: f32,
    height: f32,
    s: f32,
) {
    let mid_y = top_y + height * 0.5;
    if flow.can_go_back() {
        draw_vector_text(
            pixmap,
            "Back",
            40.0 * s,
            (mid_y - 6.0) * s,
            13.0 * s,
            color32_rgba(colors.ink2),
        );
    }
    if flow.can_skip() {
        draw_vector_text(
            pixmap,
            "Skip",
            (width - 210.0) * s,
            (mid_y - 6.0) * s,
            13.0 * s,
            color32_rgba(colors.ink2),
        );
    }
    if shot.step == OnboardingStep::Permissions {
        let grants = shot.grants.unwrap_or([true, false, false]);
        let count = grants.iter().filter(|&&g| g).count();
        let note = match count {
            0 => "0 of 3 allowed",
            1 => "1 of 3 allowed",
            2 => "2 of 3 allowed",
            _ => "3 of 3 allowed",
        };
        draw_vector_text(
            pixmap,
            note,
            120.0 * s,
            (mid_y - 6.0) * s,
            12.0 * s,
            color32_rgba(colors.ink2),
        );
    }

    let primary_label = match shot.step {
        OnboardingStep::Share => "I understand",
        OnboardingStep::Practice => "Done",
        _ => "Continue",
    };
    let primary_enabled = match shot.step {
        OnboardingStep::Share => {
            !(state.capture_mode == CaptureMode::App && state.shared_app().is_none())
        }
        _ => true,
    };
    let btn_w = if shot.step == OnboardingStep::Share {
        130.0
    } else {
        106.0
    };
    let btn_h = 38.0;
    let bx = width - 40.0 - btn_w;
    let by = mid_y - btn_h * 0.5;
    let fill = if primary_enabled {
        colors.action
    } else {
        colors.action.linear_multiply(0.45)
    };
    skia_fill_round_rect(
        pixmap,
        bx * s,
        by * s,
        btn_w * s,
        btn_h * s,
        10.0 * s,
        color32_rgba(fill),
    );
    let p_font = 13.0 * s;
    let p_tw = measure_vector_text(primary_label, p_font);
    draw_vector_text(
        pixmap,
        primary_label,
        bx * s + (btn_w * s - p_tw) * 0.5,
        by * s + (btn_h * s - p_font) * 0.5 + 1.0 * s,
        p_font,
        color32_rgba(colors.action_text),
    );
}

// ============================================================================
// Low-Level tiny-skia Primitives & PNG Encoding
// ============================================================================

const fn hex_rgba(hex: u32, alpha: u8) -> [u8; 4] {
    [
        ((hex >> 16) & 0xFF) as u8,
        ((hex >> 8) & 0xFF) as u8,
        (hex & 0xFF) as u8,
        alpha,
    ]
}

const fn color32_rgba(c: Color32) -> [u8; 4] {
    [c.r(), c.g(), c.b(), c.a()]
}

fn color32_to_skia(c: Color32) -> SkiaColor {
    SkiaColor::from_rgba8(c.r(), c.g(), c.b(), c.a())
}

fn skia_paint(rgba: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
    paint.anti_alias = true;
    paint
}

fn skia_fill_rect(pixmap: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4]) {
    if let Some(rect) = SkiaRect::from_xywh(x, y, w, h) {
        let path = PathBuilder::from_rect(rect);
        let paint = skia_paint(rgba);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn skia_round_rect_path(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Option<SkiaPath> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    let k = r * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn skia_fill_round_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    rgba: [u8; 4],
) {
    if let Some(path) = skia_round_rect_path(x, y, w, h, radius) {
        let paint = skia_paint(rgba);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn skia_stroke_round_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    stroke_w: f32,
    rgba: [u8; 4],
) {
    if let Some(path) = skia_round_rect_path(x, y, w, h, radius) {
        let paint = skia_paint(rgba);
        let stroke = SkiaStroke {
            width: stroke_w,
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn skia_fill_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, rgba: [u8; 4]) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        let paint = skia_paint(rgba);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
}

fn skia_stroke_circle(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, stroke_w: f32, rgba: [u8; 4]) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        let paint = skia_paint(rgba);
        let stroke = SkiaStroke {
            width: stroke_w,
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn skia_stroke_dashed_circle(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r: f32,
    stroke_w: f32,
    rgba: [u8; 4],
) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        let paint = skia_paint(rgba);
        let stroke = SkiaStroke {
            width: stroke_w,
            line_cap: LineCap::Round,
            dash: StrokeDash::new(vec![3.5 * stroke_w, 2.5 * stroke_w], 0.0),
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn skia_draw_checkmark(pixmap: &mut Pixmap, cx: f32, cy: f32, size: f32, rgba: [u8; 4]) {
    let mut pb = PathBuilder::new();
    pb.move_to(cx - size * 0.72, cy + size * 0.05);
    pb.line_to(cx - size * 0.12, cy + size * 0.68);
    pb.line_to(cx + size * 0.85, cy - size * 0.58);
    if let Some(path) = pb.finish() {
        let paint = skia_paint(rgba);
        let stroke = SkiaStroke {
            width: (size * 0.42).max(1.4),
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn paint_skia_drop(pixmap: &mut Pixmap, x: f32, y: f32, scale: f32, mood: BuddyMode) {
    let Some(path) = drop_shape_path() else {
        return;
    };
    let xform = Transform::from_translate(x, y).pre_scale(scale, scale);

    // Subtle drop shadow
    let shadow_xform = Transform::from_translate(0.0, 2.5 * scale).pre_concat(xform);
    let shadow_paint = skia_paint([0, 0, 0, 52]);
    pixmap.fill_path(&path, &shadow_paint, FillRule::Winding, shadow_xform, None);

    // Glossy Strike Orange Drop fill
    let body_paint = skia_paint(hex_rgba(ART_ORANGE_HEX, 255));
    pixmap.fill_path(&path, &body_paint, FillRule::Winding, xform, None);

    // Specular highlight dot
    let hl_x = x + 14.0 * scale;
    let hl_y = y + 14.0 * scale;
    skia_fill_circle(pixmap, hl_x, hl_y, 3.2 * scale, [255, 255, 255, 130]);

    // Done emerald ring
    if matches!(mood, BuddyMode::Done) {
        skia_stroke_circle(
            pixmap,
            x + 18.0 * scale,
            y + 18.0 * scale,
            13.5 * scale,
            2.0 * scale,
            hex_rgba(ART_OK_GREEN_HEX, 255),
        );
    }
}

fn pixmap_to_straight_rgba(pixmap: &Pixmap) -> Vec<u8> {
    let mut out = pixmap.data().to_vec();
    for px in out.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 255 {
            continue;
        }
        if a == 0 {
            *px = [0, 0, 0, 0];
        } else {
            let inv_a = 255.0 / f32::from(a);
            px[0] = (f32::from(px[0]) * inv_a).round().clamp(0.0, 255.0) as u8;
            px[1] = (f32::from(px[1]) * inv_a).round().clamp(0.0, 255.0) as u8;
            px[2] = (f32::from(px[2]) * inv_a).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn pixmap_to_png_bytes(pixmap: &Pixmap) -> Result<Vec<u8>, RenderError> {
    let w = pixmap.width();
    let h = pixmap.height();
    let rgba = pixmap_to_straight_rgba(pixmap);
    let img = image::RgbaImage::from_raw(w, h, rgba).ok_or(RenderError::PixmapAllocation {
        width: w,
        height: h,
    })?;
    let mut bytes = Vec::with_capacity(((w as usize).saturating_mul(h as usize) / 16).max(4096));
    img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)?;
    Ok(bytes)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_named_handles_current_and_legacy_names() {
        assert_eq!(OnboardingRender::step_named(""), OnboardingStep::Agent);
        assert_eq!(OnboardingRender::step_named("agent"), OnboardingStep::Agent);
        assert_eq!(OnboardingRender::step_named("model"), OnboardingStep::Agent);
        assert_eq!(
            OnboardingRender::step_named("unknown"),
            OnboardingStep::Agent
        );
        assert_eq!(OnboardingRender::step_named("share"), OnboardingStep::Share);
        assert_eq!(
            OnboardingRender::step_named("permissions"),
            OnboardingStep::Permissions
        );
        assert_eq!(OnboardingRender::step_named("voice"), OnboardingStep::Voice);
        assert_eq!(
            OnboardingRender::step_named("modes"),
            OnboardingStep::Practice
        );
        assert_eq!(
            OnboardingRender::step_named("try"),
            OnboardingStep::Practice
        );
        assert_eq!(
            OnboardingRender::step_named("practice"),
            OnboardingStep::Practice
        );
    }

    #[test]
    fn accounts_marks_signed_in_and_missing_for_all_clis() {
        let map = OnboardingRender::accounts(&[AgentCli::Codex, AgentCli::Antigravity]);
        assert_eq!(map.len(), AgentCli::ALL.len());
        assert_eq!(map.get(&AgentCli::Codex), Some(&AgentAccount::SignedIn));
        assert_eq!(map.get(&AgentCli::Claude), Some(&AgentAccount::Missing));
        assert_eq!(
            map.get(&AgentCli::Antigravity),
            Some(&AgentAccount::SignedIn)
        );
    }

    #[test]
    fn speech_helper_builds_ready_and_downloading_states() {
        let install =
            OnboardingRender::speech(&["whisper:small"], Some(LocalSpeechModel::DEFAULT_ID), 0.68);
        assert_eq!(install.state("whisper:small"), SpeechModelState::Ready);
        assert_eq!(
            install.state("canary:180m-flash"),
            SpeechModelState::Missing
        );
        assert_eq!(install.state("whisper:turbo"), SpeechModelState::Missing);
        assert_eq!(install.progress(LocalSpeechModel::DEFAULT_ID), Some(0.68));
        assert_eq!(install.working(), Some(LocalSpeechModel::DEFAULT_ID));
        assert_eq!(install.installed(), vec!["whisper:small"]);
    }

    #[test]
    fn speech_install_state_machine_enforces_monotonic_progress_and_cancel() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("parakeet:v3"));
        assert!(!s.begin("whisper:small")); // cannot start a second download
        s.install_line("progress 0.50");
        s.install_line("progress 0.20"); // regression ignored
        assert_eq!(s.progress("parakeet:v3"), Some(0.50));
        s.cancel();
        assert_eq!(s.working(), None);
        assert_eq!(s.state("parakeet:v3"), SpeechModelState::Missing);
    }

    #[test]
    fn reset_produces_clean_first_launch_state() {
        let mut s = RenderAppState {
            provider: "Anthropic".to_owned(),
            capture_mode: CaptureMode::App,
            private_app: "Safari".to_owned(),
            voice_on: true,
            key_saved: true,
            ..RenderAppState::default()
        };

        OnboardingRender::reset(&mut s);

        assert!(!s.key_saved);
        assert_eq!(s.provider, "OpenAI");
        assert_eq!(s.model, DEFAULT_OPENAI_MODEL);
        assert_eq!(s.chatgpt_sign_in, ChatGptSignIn::Missing);
        assert!(s.signed_in_clis().is_empty());
        assert_eq!(s.speech_model, "");
        assert_eq!(s.capture_mode, CaptureMode::Screen);
        assert_eq!(s.private_app, "");
        assert_eq!(s.mode, InputMode::Background);
        assert!(!s.voice_on);
        assert_eq!(s.voice_engine, VoiceEngine::System);
        assert!(!s.voice_local);
        assert!(s.confirm_risky);
        assert_eq!(s.demo, DemoRunState::Idle);
        assert!(s.disclosure_accepted());
    }

    #[test]
    fn shots_catalog_matches_all_15_freefall_shots() {
        let shots = OnboardingRender::shots();
        assert_eq!(shots.len(), 15);

        let names: Vec<&str> = shots.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "1-agent",
                "1-agent-chatgpt",
                "1-agent-manual",
                "1-agent-checking",
                "1-share",
                "1-share-private",
                "2-permissions",
                "2-permissions-none",
                "2-permissions-all",
                "3-voice",
                "3-voice-downloading",
                "3-voice-ready",
                "4-practice",
                "4-practice-typing",
                "4-practice-done",
            ]
        );

        // Verify key shot setups
        let mut st = RenderAppState::default();
        shots[1].apply_to(&mut st); // 1-agent-chatgpt
        assert_eq!(st.provider, CHATGPT_PLAN_PROVIDER);
        assert_eq!(st.model, "default");
        assert_eq!(st.chatgpt_sign_in, ChatGptSignIn::ChatGpt);
        assert_eq!(st.signed_in_clis(), vec![AgentCli::Codex, AgentCli::Claude]);

        shots[2].apply_to(&mut st); // 1-agent-manual
        assert_eq!(st.provider, "Anthropic");
        assert_eq!(st.model, DEFAULT_ANTHROPIC_MODEL);
        assert_eq!(
            shots[2].key_check,
            KeyCheckPhase::Done(KeyCheckVerdict::Refused)
        );
        assert!(st.show_manual(shots[2].manual_open));

        shots[3].apply_to(&mut st); // 1-agent-checking
        assert!(st.checking_accounts());

        shots[5].apply_to(&mut st); // 1-share-private
        assert_eq!(st.capture_mode, CaptureMode::App);
        assert_eq!(st.private_app, "Safari");

        shots[11].apply_to(&mut st); // 3-voice-ready
        assert_eq!(st.speech_model, DEFAULT_SPEECH_MODEL_ID);
        assert!(st.voice_on);
        assert_eq!(
            shots[11].speech.state(DEFAULT_SPEECH_MODEL_ID),
            SpeechModelState::Ready
        );
    }

    #[test]
    fn share_art_and_permissions_art_specs_match_swift() {
        let local = ShareArt {
            recipients: Vec::new(),
            private_app: None,
        };
        assert_eq!(local.caption(), "Your screen");
        assert!(local.redacted_windows().is_empty());
        let local_chips = local.chips();
        assert_eq!(local_chips.len(), 1);
        assert_eq!(local_chips[0].text, "This Mac only");
        assert!(local_chips[0].on);
        assert_eq!(local_chips[0].fill_opacity(), 1.0);
        assert_eq!(local_chips[0].stroke_hex(), Some(ART_ORANGE_HEX));

        let priv_art = ShareArt {
            recipients: vec![
                "OpenAI".into(),
                "Anthropic".into(),
                "Google".into(),
                "DeepSeek".into(),
            ],
            private_app: Some("Safari".into()),
        };
        assert_eq!(priv_art.caption(), "Only Safari");
        assert_eq!(priv_art.redacted_windows().len(), 2);
        let chips = priv_art.chips();
        assert_eq!(chips.len(), 3); // prefix(3)
        assert!(!chips[0].on);
        assert_eq!(chips[0].fill_opacity(), 0.88);
        assert_eq!(chips[0].stroke_hex(), None);

        let perms = PermissionsArt::from_slice(&[true, false]);
        let tiles = perms.tiles();
        assert_eq!(tiles[0].word, "Act");
        assert!(tiles[0].granted);
        assert_eq!(tiles[1].word, "See");
        assert!(!tiles[1].granted);
        assert_eq!(tiles[2].word, "Hear");
        assert!(!tiles[2].granted);
    }

    #[test]
    fn practice_stage_geometry_and_phases_match_swift() {
        let idle = PracticeStage::new(GuidePhase::Idle);
        assert_eq!(idle.query(), "");
        assert_eq!(idle.result(), "No search yet");
        assert_eq!(idle.target(), PracticeStage::REST);
        assert_eq!(idle.buddy(), BuddyMode::Idle);
        assert!(idle.prompt_bubble().is_none());
        assert!(idle.running_caption().is_none());

        let asked = PracticeStage::new(GuidePhase::Asked);
        assert_eq!(asked.target(), PracticeStage::REST);
        assert_eq!(asked.buddy(), BuddyMode::Thinking);
        assert_eq!(asked.prompt_bubble(), Some(PracticeStage::PROMPT_TEXT));
        assert!(asked.running_caption().is_none());

        let click = PracticeStage::new(GuidePhase::ClickField);
        assert_eq!(click.target(), PracticeStage::FIELD);
        assert!(click.field_highlighted());
        assert!(!click.search_highlighted());
        assert_eq!(click.buddy(), BuddyMode::Working);
        assert_eq!(click.running_caption(), Some("Clicking the search field"));

        let typing = PracticeStage::new(GuidePhase::Typing);
        assert_eq!(typing.query(), "Jev");
        assert!(typing.field_highlighted());
        assert_eq!(typing.drop_offset(), (312.0, 73.0));

        let search = PracticeStage::new(GuidePhase::PressSearch);
        assert_eq!(search.target(), PracticeStage::SEARCH);
        assert!(search.search_highlighted());

        let done = PracticeStage::new(GuidePhase::Done);
        assert_eq!(done.query(), "Jev");
        assert_eq!(done.result(), "Results for Jev: Jev Lindqvist");
        assert_eq!(done.target(), PracticeStage::SEARCH);
        assert_eq!(done.buddy(), BuddyMode::Done);
        assert!(done.running_caption().is_none());
    }

    #[test]
    fn headless_png_renderer_outputs_valid_light_and_dark_pngs() {
        let shots = OnboardingRender::shots();
        // Verify 2x output dimensions (1440 x 1400) and valid PNG header on light & dark
        let light_png =
            OnboardingRender::render_shot_png(&shots[5], ColorScheme::Light, RENDER_SCALE)
                .expect("light PNG renders");
        let dark_png =
            OnboardingRender::render_shot_png(&shots[5], ColorScheme::Dark, RENDER_SCALE)
                .expect("dark PNG renders");

        assert_eq!(&light_png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&dark_png[..8], b"\x89PNG\r\n\x1a\n");
        assert_ne!(light_png, dark_png);

        let decoded = image::load_from_memory(&light_png).expect("valid PNG image");
        assert_eq!(
            (decoded.width(), decoded.height()),
            (
                RENDER_LOGICAL_WIDTH * RENDER_SCALE,
                RENDER_LOGICAL_HEIGHT * RENDER_SCALE
            )
        );
    }

    #[test]
    fn run_shots_writes_expected_files_to_directory() {
        let tmp = std::env::temp_dir().join(format!(
            "skystrike-onboard-render-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let subset: Vec<OnboardingShot> = OnboardingRender::shots()
            .into_iter()
            .filter(|s| {
                matches!(
                    s.name.as_str(),
                    "1-agent"
                        | "1-share-private"
                        | "2-permissions"
                        | "3-voice-downloading"
                        | "4-practice-done"
                )
            })
            .collect();
        let report = OnboardingRender::run_shots(&tmp, &subset, &ColorScheme::ALL, 1);

        assert!(report.all_ok(), "failures: {:?}", report.failed);
        assert_eq!(report.written.len(), 10);
        for path in &report.written {
            assert!(path.exists(), "missing {}", path.display());
            let bytes = std::fs::read(path).expect("read rendered PNG");
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn to_onboarding_state_maps_speech_grants_and_privacy_fields() {
        let shots = OnboardingRender::shots();
        let mut st = RenderAppState::default();
        shots[10].apply_to(&mut st); // 3-voice-downloading
        let ui_state = st.to_onboarding_state(&shots[10]);
        assert_eq!(ui_state.flow.step(), OnboardingStep::Voice);
        assert!(ui_state.is_static);
        let parakeet = ui_state
            .speech_models
            .iter()
            .find(|m| m.id == DEFAULT_SPEECH_MODEL_ID)
            .expect("parakeet present");
        assert!(matches!(
            parakeet.status,
            SpeechInstallStatus::Downloading(p) if (p - 0.68).abs() < 1e-3
        ));
    }

    #[test]
    fn all_15_shots_render_cleanly_at_1x_without_error() {
        for shot in OnboardingRender::shots() {
            let pm = OnboardingRender::render_pixmap(&shot, ColorScheme::Light, 1)
                .unwrap_or_else(|e| panic!("shot {} failed: {e}", shot.name));
            assert_eq!(pm.width(), RENDER_LOGICAL_WIDTH);
            assert_eq!(pm.height(), RENDER_LOGICAL_HEIGHT);
        }
    }

    #[test]
    fn egui_art_painters_render_headlessly_without_panic() {
        let ctx = egui::Context::default();
        let share = ShareArt {
            recipients: vec!["OpenAI".into()],
            private_app: Some("Safari".into()),
        };
        let perms = PermissionsArt::new([true, false, true]);
        let stage = PracticeStage::new(GuidePhase::Typing);

        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let r1 = Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 160.0));
                share.paint_egui(ui.painter(), r1);
                let r2 = Rect::from_min_size(Pos2::new(0.0, 170.0), Vec2::new(720.0, 132.0));
                perms.paint_egui(ui.painter(), r2);
                let r3 = Rect::from_min_size(Pos2::new(0.0, 310.0), Vec2::new(720.0, 168.0));
                stage.paint_egui(ui.painter(), r3);
            });
        });
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
    }
}
