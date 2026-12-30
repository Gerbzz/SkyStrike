//! Studio HUD 2.0 **Spotify Matte Neutral Dark + PWDS Strike Orange** design system.
//!
//! Strict visual invariants enforced by compile-time constants and unit tests:
//! - **Zero navy, blue, or purple tint** across every dark surface, panel, input, border,
//!   and neutral text token (`r == g == b` on every neutral token):
//!   - `#000000` outer/stage void
//!   - `#121212` primary canvas base
//!   - `#181818` panels & cards
//!   - `#242424` / `#282828` elevated surfaces, inputs & hover states
//!   - `#2A2A2A` / `#333333` hairline & strong borders
//!   - `#FFFFFF` primary text, `#B3B3B3` secondary text, `#727272` muted text
//! - **PWDS Strike Orange everywhere** (replacing Spotify Green completely):
//!   - Primary accent `#F97316`
//!   - Hover `#FB923C`
//!   - Pressed `#EA580C`
//!   - Filled-button ink `#000000` (WCAG AAA `7.49:1` on `#F97316`, `9.28:1` on `#FB923C`)

use eframe::egui::{self, Color32, CornerRadius, Id, Margin, Stroke, Theme};

use crate::theme::{
    Palette, active_fonts_ready, apply_studio_visuals, font_body, font_mono, font_semibold,
};

// ============================================================================
// Exact Hex Token Constants (Zero Navy/Blue/Purple Tint, Zero Spotify Green)
// ============================================================================

/// Outer / stage void (`#000000`).
pub const STAGE_VOID: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
/// Primary canvas base (`#121212`).
pub const CANVAS_BASE: Color32 = Color32::from_rgb(0x12, 0x12, 0x12);
/// Panels and cards (`#181818`).
pub const PANEL_CARD: Color32 = Color32::from_rgb(0x18, 0x18, 0x18);
/// Elevated surfaces and text inputs (`#242424`).
pub const SURFACE_ELEVATED: Color32 = Color32::from_rgb(0x24, 0x24, 0x24);
/// Hover surface fill (`#282828`).
pub const SURFACE_HOVER: Color32 = Color32::from_rgb(0x28, 0x28, 0x28);
/// Active / pressed neutral surface (`#303030`).
pub const SURFACE_ACTIVE: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);
/// Subtle panel/card hairline border (`#2A2A2A`).
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x2A, 0x2A, 0x2A);
/// Strong focus/divider border (`#333333`).
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x33, 0x33, 0x33);
/// Disabled control fill (`#1A1A1A`).
pub const DISABLED_BG: Color32 = Color32::from_rgb(0x1A, 0x1A, 0x1A);
/// Disabled control foreground (`#8A8A8A` — neutral gray passing WCAG AA on `#1A1A1A`).
pub const DISABLED_FG: Color32 = Color32::from_rgb(0x8A, 0x8A, 0x8A);
/// Disabled control border (`#262626`).
pub const DISABLED_BORDER: Color32 = Color32::from_rgb(0x26, 0x26, 0x26);

/// Primary foreground text (`#FFFFFF`).
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
/// Secondary foreground text (`#B3B3B3`).
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xB3, 0xB3, 0xB3);
/// Muted captions & metadata (`#727272`).
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x72, 0x72, 0x72);

/// PWDS Strike Orange primary brand/CTA accent (`#F97316`), replacing Spotify Green everywhere.
pub const STRIKE_ORANGE: Color32 = Color32::from_rgb(0xF9, 0x73, 0x16);
/// PWDS Strike Orange hover / high-contrast accent text (`#FB923C`).
pub const STRIKE_ORANGE_HOVER: Color32 = Color32::from_rgb(0xFB, 0x92, 0x3C);
/// PWDS Strike Orange pressed state (`#EA580C`).
pub const STRIKE_ORANGE_PRESSED: Color32 = Color32::from_rgb(0xEA, 0x58, 0x0C);
/// Pure black ink on filled Strike Orange CTA buttons (`#000000`, WCAG AAA `7.49:1` on `#F97316`).
pub const STRIKE_ORANGE_INK: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
/// Soft translucent orange pill wash (`#F97316` @ 14% alpha).
pub const STRIKE_ORANGE_SOFT: Color32 = Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 36);
/// Text selection fill (`#F97316` @ 28% alpha).
pub const SELECTION_FILL: Color32 = Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 72);

/// Semantic telemetry & alert accents (non-brand diagnostic indicators only).
pub const TELEMETRY_P50: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const TELEMETRY_P95: Color32 = STRIKE_ORANGE;
pub const TELEMETRY_VOLUME_BAR: Color32 = Color32::from_rgb(0x33, 0x33, 0x33);
pub const TELEMETRY_ERROR_BAR: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
pub const STATUS_OK_AMBER_FREE: Color32 = Color32::from_rgb(0xF9, 0x73, 0x16);
pub const STATUS_WARN: Color32 = Color32::from_rgb(0xFB, 0xBF, 0x24);
pub const STATUS_ERROR: Color32 = Color32::from_rgb(0xF8, 0x71, 0x71);
pub const DANGER_FILL: Color32 = Color32::from_rgb(0xDC, 0x26, 0x26);
pub const SHADOW_COLOR: Color32 = Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 140);

/// Complete Studio HUD 2.0 Spotify Matte Neutral Dark + PWDS Strike Orange palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpotifyDarkPalette {
    pub stage_void: Color32,
    pub canvas_base: Color32,
    pub panel_card: Color32,
    pub surface_elevated: Color32,
    pub surface_hover: Color32,
    pub surface_active: Color32,
    pub border_subtle: Color32,
    pub border_strong: Color32,
    pub disabled_bg: Color32,
    pub disabled_fg: Color32,
    pub disabled_border: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub accent_pressed: Color32,
    pub accent_ink: Color32,
    pub accent_soft: Color32,
    pub selection_bg: Color32,
    pub telemetry_p50: Color32,
    pub telemetry_p95: Color32,
    pub telemetry_volume_bar: Color32,
    pub telemetry_error_bar: Color32,
    pub warn_text: Color32,
    pub error_text: Color32,
    pub danger_fill: Color32,
    pub shadow_color: Color32,
}

/// Canonical Spotify Matte Neutral Dark + PWDS Strike Orange constant palette.
pub const SPOTIFY_DARK: SpotifyDarkPalette = SpotifyDarkPalette {
    stage_void: STAGE_VOID,
    canvas_base: CANVAS_BASE,
    panel_card: PANEL_CARD,
    surface_elevated: SURFACE_ELEVATED,
    surface_hover: SURFACE_HOVER,
    surface_active: SURFACE_ACTIVE,
    border_subtle: BORDER_SUBTLE,
    border_strong: BORDER_STRONG,
    disabled_bg: DISABLED_BG,
    disabled_fg: DISABLED_FG,
    disabled_border: DISABLED_BORDER,
    text_primary: TEXT_PRIMARY,
    text_secondary: TEXT_SECONDARY,
    text_muted: TEXT_MUTED,
    accent: STRIKE_ORANGE,
    accent_hover: STRIKE_ORANGE_HOVER,
    accent_pressed: STRIKE_ORANGE_PRESSED,
    accent_ink: STRIKE_ORANGE_INK,
    accent_soft: STRIKE_ORANGE_SOFT,
    selection_bg: SELECTION_FILL,
    telemetry_p50: TELEMETRY_P50,
    telemetry_p95: TELEMETRY_P95,
    telemetry_volume_bar: TELEMETRY_VOLUME_BAR,
    telemetry_error_bar: TELEMETRY_ERROR_BAR,
    warn_text: STATUS_WARN,
    error_text: STATUS_ERROR,
    danger_fill: DANGER_FILL,
    shadow_color: SHADOW_COLOR,
};

impl SpotifyDarkPalette {
    /// Converts this Studio HUD 2.0 palette into the legacy [`Palette`] bridge struct with
    /// pure matte neutral surfaces and PWDS Strike Orange accents everywhere.
    pub const fn to_theme_palette(&self) -> Palette {
        Palette {
            canvas: self.canvas_base,
            panel: self.panel_card,
            surface: self.surface_elevated,
            viewport: self.stage_void,
            control: self.surface_elevated,
            control_hover: self.surface_hover,
            control_active: self.surface_active,
            border: self.border_subtle,
            border_strong: self.border_strong,
            disabled_bg: self.disabled_bg,
            disabled_fg: self.disabled_fg,
            disabled_border: self.disabled_border,
            text: self.text_primary,
            text_secondary: self.text_secondary,
            weak_text: self.text_muted,
            accent: self.accent,
            accent_ink: self.accent_ink,
            accent_text: self.accent_hover,
            accent_soft: self.accent_soft,
            sky_accent: self.accent_hover,
            sky_soft: self.accent_soft,
            ok_dot: STATUS_OK_AMBER_FREE,
            warn_text: self.warn_text,
            error_text: self.error_text,
            danger_fill: self.danger_fill,
            selection_bg: self.selection_bg,
            shadow_color: self.shadow_color,
        }
    }

    /// Returns every strictly achromatic dark surface, border, and neutral text token for
    /// automated chroma/tint audits.
    pub const fn neutral_tokens(&self) -> [(&'static str, Color32); 14] {
        [
            ("stage_void", self.stage_void),
            ("canvas_base", self.canvas_base),
            ("panel_card", self.panel_card),
            ("surface_elevated", self.surface_elevated),
            ("surface_hover", self.surface_hover),
            ("surface_active", self.surface_active),
            ("border_subtle", self.border_subtle),
            ("border_strong", self.border_strong),
            ("disabled_bg", self.disabled_bg),
            ("disabled_fg", self.disabled_fg),
            ("disabled_border", self.disabled_border),
            ("text_primary", self.text_primary),
            ("text_secondary", self.text_secondary),
            ("text_muted", self.text_muted),
        ]
    }
}

/// Drop-in [`Palette`] constant backed by [`SPOTIFY_DARK`].
pub const SPOTIFY_EGUI_PALETTE: Palette = SPOTIFY_DARK.to_theme_palette();

/// Premultiplied/straight RGBA8 tokens for `tiny-skia` overlay chrome matching Studio HUD 2.0
/// (zero navy/blue/purple obsidian tint, zero Spotify Green).
pub mod overlay_tokens {
    pub const STAGE_VOID: [u8; 4] = [0x00, 0x00, 0x00, 0xFF];
    pub const CANVAS_BASE: [u8; 4] = [0x12, 0x12, 0x12, 0xF5];
    pub const PANEL_CARD: [u8; 4] = [0x18, 0x18, 0x18, 0xF2];
    pub const SURFACE_ELEVATED: [u8; 4] = [0x24, 0x24, 0x24, 0xFF];
    pub const SURFACE_HOVER: [u8; 4] = [0x28, 0x28, 0x28, 0xFF];
    pub const BORDER_SUBTLE: [u8; 4] = [0x2A, 0x2A, 0x2A, 0xFF];
    pub const BORDER_STRONG: [u8; 4] = [0x33, 0x33, 0x33, 0xFF];
    pub const TEXT_PRIMARY: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];
    pub const TEXT_SECONDARY: [u8; 4] = [0xB3, 0xB3, 0xB3, 0xFF];
    pub const TEXT_MUTED: [u8; 4] = [0x72, 0x72, 0x72, 0xFF];
    pub const STRIKE_ORANGE: [u8; 4] = [0xF9, 0x73, 0x16, 0xFF];
    pub const STRIKE_ORANGE_HOVER: [u8; 4] = [0xFB, 0x92, 0x3C, 0xFF];
    pub const STRIKE_ORANGE_PRESSED: [u8; 4] = [0xEA, 0x58, 0x0C, 0xFF];
    pub const STRIKE_ORANGE_INK: [u8; 4] = [0x00, 0x00, 0x00, 0xFF];
}

/// Interactive state colors for filled PWDS Strike Orange primary CTA buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrimaryCtaStyle {
    pub fill_idle: Color32,
    pub fill_hover: Color32,
    pub fill_pressed: Color32,
    pub text_ink: Color32,
    pub focus_ring: Color32,
    pub corner_radius: CornerRadius,
}

/// Canonical filled PWDS Strike Orange primary button styling (`#000000` ink on `#F97316`).
pub const fn primary_cta_style() -> PrimaryCtaStyle {
    PrimaryCtaStyle {
        fill_idle: STRIKE_ORANGE,
        fill_hover: STRIKE_ORANGE_HOVER,
        fill_pressed: STRIKE_ORANGE_PRESSED,
        text_ink: STRIKE_ORANGE_INK,
        focus_ring: TEXT_PRIMARY,
        corner_radius: CornerRadius::same(20),
    }
}

/// Renders a Spotify-pill primary CTA button filled with PWDS Strike Orange (`#F97316`),
/// hover `#FB923C`, pressed `#EA580C`, and high-contrast `#000000` ink.
pub fn strike_orange_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let cta = primary_cta_style();
    ui.scope(|ui| {
        let widgets = &mut ui.style_mut().visuals.widgets;
        widgets.inactive.bg_fill = cta.fill_idle;
        widgets.inactive.weak_bg_fill = cta.fill_idle;
        widgets.inactive.bg_stroke = Stroke::NONE;
        widgets.inactive.fg_stroke = Stroke::new(1.0, cta.text_ink);
        widgets.inactive.corner_radius = cta.corner_radius;

        widgets.hovered.bg_fill = cta.fill_hover;
        widgets.hovered.weak_bg_fill = cta.fill_hover;
        widgets.hovered.bg_stroke = Stroke::new(1.0, cta.fill_hover);
        widgets.hovered.fg_stroke = Stroke::new(1.0, cta.text_ink);
        widgets.hovered.corner_radius = cta.corner_radius;

        widgets.active.bg_fill = cta.fill_pressed;
        widgets.active.weak_bg_fill = cta.fill_pressed;
        widgets.active.bg_stroke = Stroke::new(1.0, cta.fill_pressed);
        widgets.active.fg_stroke = Stroke::new(1.0, cta.text_ink);
        widgets.active.corner_radius = cta.corner_radius;

        let font = if active_fonts_ready(ui) {
            font_semibold(13.5)
        } else {
            font_body(13.5)
        };
        let text = egui::RichText::new(label)
            .font(font)
            .strong()
            .color(cta.text_ink);
        ui.add(egui::Button::new(text).corner_radius(cta.corner_radius))
    })
    .inner
}

/// Builds a standalone [`egui::Style`] configured with the Spotify Matte Neutral Dark +
/// PWDS Strike Orange tokens.
pub fn build_spotify_dark_style() -> egui::Style {
    let mut style = egui::Style {
        visuals: egui::Visuals::dark(),
        ..Default::default()
    };
    configure_spotify_dark_style(&mut style, &SPOTIFY_DARK);
    style
}

/// Applies the Spotify Matte Neutral Dark + PWDS Strike Orange palette into `style`.
pub fn configure_spotify_dark_style(style: &mut egui::Style, p: &SpotifyDarkPalette) {
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(14.0, 7.0);
    style.spacing.menu_margin = Margin::same(8);
    style.spacing.window_margin = Margin::same(16);
    style.spacing.scroll = egui::style::ScrollStyle {
        floating: false,
        bar_width: 7.0,
        handle_min_length: 28.0,
        bar_inner_margin: 4.0,
        bar_outer_margin: 2.0,
        ..egui::style::ScrollStyle::solid()
    };

    style
        .text_styles
        .insert(egui::TextStyle::Body, font_body(14.0));
    style
        .text_styles
        .insert(egui::TextStyle::Button, font_semibold(13.5));
    style
        .text_styles
        .insert(egui::TextStyle::Small, font_body(12.0));
    style
        .text_styles
        .insert(egui::TextStyle::Heading, font_semibold(18.0));
    style
        .text_styles
        .insert(egui::TextStyle::Monospace, font_mono(12.5));

    let v = &mut style.visuals;
    v.dark_mode = true;
    v.override_text_color = Some(p.text_primary);
    v.panel_fill = p.panel_card;
    v.window_fill = p.panel_card;
    v.window_stroke = Stroke::new(1.0, p.border_subtle);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = p.stage_void;
    v.faint_bg_color = p.canvas_base;
    v.code_bg_color = p.surface_elevated;
    v.weak_text_color = Some(p.text_muted);
    v.hyperlink_color = p.accent_hover;
    v.warn_fg_color = p.warn_text;
    v.error_fg_color = p.error_text;
    v.selection.bg_fill = p.selection_bg;
    v.selection.stroke = Stroke::new(1.0, p.accent);
    v.text_cursor.stroke = Stroke::new(2.0, p.accent);
    v.disabled_alpha = 0.78;

    v.widgets.noninteractive.bg_fill = p.panel_card;
    v.widgets.noninteractive.weak_bg_fill = p.canvas_base;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    v.widgets.inactive.bg_fill = p.surface_elevated;
    v.widgets.inactive.weak_bg_fill = p.surface_elevated;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    v.widgets.inactive.corner_radius = CornerRadius::same(8);

    v.widgets.hovered.bg_fill = p.surface_hover;
    v.widgets.hovered.weak_bg_fill = p.surface_hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, p.text_primary);
    v.widgets.hovered.corner_radius = CornerRadius::same(8);

    v.widgets.active.bg_fill = p.surface_active;
    v.widgets.active.weak_bg_fill = p.surface_active;
    v.widgets.active.bg_stroke = Stroke::new(1.5, p.accent_pressed);
    v.widgets.active.fg_stroke = Stroke::new(1.5, p.text_primary);
    v.widgets.active.corner_radius = CornerRadius::same(8);

    v.widgets.open.bg_fill = p.surface_hover;
    v.widgets.open.weak_bg_fill = p.surface_hover;
    v.widgets.open.bg_stroke = Stroke::new(1.0, p.border_strong);
    v.widgets.open.fg_stroke = Stroke::new(1.0, p.text_primary);
    v.widgets.open.corner_radius = CornerRadius::same(8);
}

/// Applies Studio HUD 2.0 Spotify Matte Neutral Dark + PWDS Strike Orange visuals to the dark
/// theme of `ctx` once per context (idempotent).
pub fn apply_spotify_dark_visuals(ctx: &egui::Context) {
    let setup_id = Id::new("skystrike-spotify-dark-v050");
    if ctx.data(|d| d.get_temp::<bool>(setup_id)).unwrap_or(false) {
        return;
    }
    // Ensure custom `semibold` / `display` font families are installed before styling text styles.
    apply_studio_visuals(ctx);
    ctx.style_mut_of(Theme::Dark, |style| {
        configure_spotify_dark_style(style, &SPOTIFY_DARK);
    });
    ctx.set_theme(Theme::Dark);
    ctx.data_mut(|d| d.insert_temp(setup_id, true));
}

// ============================================================================
// WCAG 2.1 Luminance, Contrast & Neutrality Verification Helpers
// ============================================================================

/// Computes WCAG 2.1 relative luminance (`0.0..=1.0`) for an sRGB [`Color32`].
pub fn relative_luminance(c: Color32) -> f64 {
    fn channel(v: u8) -> f64 {
        let s = f64::from(v) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
}

/// Computes the WCAG 2.1 contrast ratio (`1.0..=21.0`) between two opaque colors.
pub fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Returns `true` when `c` has zero RGB chroma (`r == g == b`), proving zero navy/blue/purple tint.
pub const fn is_strictly_neutral(c: Color32) -> bool {
    c.r() == c.g() && c.g() == c.b()
}

/// Returns `true` if `c` falls within the banned Spotify Green hue family (`#1DB954`, `#1ED760`,
/// etc.), ensuring PWDS Strike Orange replaces Spotify Green everywhere.
pub fn is_spotify_green(c: Color32) -> bool {
    let (r, g, b) = (c.r(), c.g(), c.b());
    // Detect saturated greens where green clearly dominates both red and blue.
    g >= 0x80 && g > r.saturating_add(40) && g > b.saturating_add(40)
}

/// Returns `true` when contrast meets WCAG 2.1 Level AA for normal text (`>= 4.5:1`).
pub fn meets_wcag_aa(fg: Color32, bg: Color32) -> bool {
    contrast_ratio(fg, bg) >= 4.5
}

/// Returns `true` when contrast meets WCAG 2.1 Level AAA for normal text (`>= 7.0:1`).
pub fn meets_wcag_aaa(fg: Color32, bg: Color32) -> bool {
    contrast_ratio(fg, bg) >= 7.0
}

/// Returns `true` when contrast meets WCAG 2.1 Level AA for non-text UI components (`>= 3.0:1`).
pub fn meets_wcag_ui(fg: Color32, bg: Color32) -> bool {
    contrast_ratio(fg, bg) >= 3.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_spotify_matte_dark_and_strike_orange_hex_tokens() {
        assert_eq!(SPOTIFY_DARK.stage_void, Color32::from_rgb(0x00, 0x00, 0x00));
        assert_eq!(
            SPOTIFY_DARK.canvas_base,
            Color32::from_rgb(0x12, 0x12, 0x12)
        );
        assert_eq!(SPOTIFY_DARK.panel_card, Color32::from_rgb(0x18, 0x18, 0x18));
        assert_eq!(
            SPOTIFY_DARK.surface_elevated,
            Color32::from_rgb(0x24, 0x24, 0x24)
        );
        assert_eq!(
            SPOTIFY_DARK.surface_hover,
            Color32::from_rgb(0x28, 0x28, 0x28)
        );
        assert_eq!(
            SPOTIFY_DARK.border_subtle,
            Color32::from_rgb(0x2A, 0x2A, 0x2A)
        );
        assert_eq!(
            SPOTIFY_DARK.border_strong,
            Color32::from_rgb(0x33, 0x33, 0x33)
        );
        assert_eq!(
            SPOTIFY_DARK.text_primary,
            Color32::from_rgb(0xFF, 0xFF, 0xFF)
        );
        assert_eq!(
            SPOTIFY_DARK.text_secondary,
            Color32::from_rgb(0xB3, 0xB3, 0xB3)
        );
        assert_eq!(SPOTIFY_DARK.text_muted, Color32::from_rgb(0x72, 0x72, 0x72));
        assert_eq!(SPOTIFY_DARK.accent, Color32::from_rgb(0xF9, 0x73, 0x16));
        assert_eq!(
            SPOTIFY_DARK.accent_hover,
            Color32::from_rgb(0xFB, 0x92, 0x3C)
        );
        assert_eq!(
            SPOTIFY_DARK.accent_pressed,
            Color32::from_rgb(0xEA, 0x58, 0x0C)
        );
        assert_eq!(SPOTIFY_DARK.accent_ink, Color32::from_rgb(0x00, 0x00, 0x00));
    }

    #[test]
    fn zero_navy_blue_purple_tint_on_all_dark_neutral_tokens() {
        for (name, color) in SPOTIFY_DARK.neutral_tokens() {
            assert!(
                is_strictly_neutral(color),
                "token '{name}' ({:?}) must be strictly neutral (r == g == b), zero navy/blue/purple tint",
                color
            );
        }

        let overlay_neutrals = [
            overlay_tokens::STAGE_VOID,
            overlay_tokens::CANVAS_BASE,
            overlay_tokens::PANEL_CARD,
            overlay_tokens::SURFACE_ELEVATED,
            overlay_tokens::SURFACE_HOVER,
            overlay_tokens::BORDER_SUBTLE,
            overlay_tokens::BORDER_STRONG,
            overlay_tokens::TEXT_PRIMARY,
            overlay_tokens::TEXT_SECONDARY,
            overlay_tokens::TEXT_MUTED,
        ];
        for rgba in overlay_neutrals {
            assert!(
                rgba[0] == rgba[1] && rgba[1] == rgba[2],
                "overlay neutral {rgba:?} has non-zero color tint"
            );
        }
    }

    #[test]
    fn zero_spotify_green_anywhere_in_palette_or_bridge() {
        // Confirm our detector catches canonical Spotify greens.
        assert!(is_spotify_green(Color32::from_rgb(0x1D, 0xB9, 0x54)));
        assert!(is_spotify_green(Color32::from_rgb(0x1E, 0xD7, 0x60)));

        let all_colors = [
            SPOTIFY_DARK.stage_void,
            SPOTIFY_DARK.canvas_base,
            SPOTIFY_DARK.panel_card,
            SPOTIFY_DARK.surface_elevated,
            SPOTIFY_DARK.surface_hover,
            SPOTIFY_DARK.surface_active,
            SPOTIFY_DARK.border_subtle,
            SPOTIFY_DARK.border_strong,
            SPOTIFY_DARK.text_primary,
            SPOTIFY_DARK.text_secondary,
            SPOTIFY_DARK.text_muted,
            SPOTIFY_DARK.accent,
            SPOTIFY_DARK.accent_hover,
            SPOTIFY_DARK.accent_pressed,
            SPOTIFY_DARK.accent_ink,
            SPOTIFY_DARK.telemetry_p50,
            SPOTIFY_DARK.telemetry_p95,
            SPOTIFY_DARK.telemetry_volume_bar,
            SPOTIFY_DARK.warn_text,
            SPOTIFY_DARK.error_text,
            SPOTIFY_DARK.danger_fill,
            SPOTIFY_EGUI_PALETTE.accent,
            SPOTIFY_EGUI_PALETTE.accent_text,
            SPOTIFY_EGUI_PALETTE.sky_accent,
            SPOTIFY_EGUI_PALETTE.ok_dot,
        ];
        for color in all_colors {
            assert!(
                !is_spotify_green(color),
                "Spotify Green detected in palette token: {color:?}"
            );
        }
    }

    #[test]
    fn wcag_contrast_ratios_verified_across_all_surfaces_and_orange_buttons() {
        // Black ink on filled PWDS Strike Orange primary CTA button: WCAG AAA (>= 7.0:1).
        let orange_btn = contrast_ratio(STRIKE_ORANGE_INK, STRIKE_ORANGE);
        assert!(
            orange_btn >= 7.0,
            "#000000 on #F97316 must pass WCAG AAA (>= 7.0:1), got {orange_btn:.2}"
        );
        // Hover button (#000000 on #FB923C): WCAG AAA (> 9.0:1).
        let orange_hover_btn = contrast_ratio(STRIKE_ORANGE_INK, STRIKE_ORANGE_HOVER);
        assert!(
            orange_hover_btn >= 9.0,
            "#000000 on #FB923C must exceed 9.0:1, got {orange_hover_btn:.2}"
        );
        // Pressed button (#000000 on #EA580C): WCAG AA (>= 4.5:1).
        let orange_pressed_btn = contrast_ratio(STRIKE_ORANGE_INK, STRIKE_ORANGE_PRESSED);
        assert!(
            meets_wcag_aa(STRIKE_ORANGE_INK, STRIKE_ORANGE_PRESSED),
            "#000000 on #EA580C must pass WCAG AA (>= 4.5:1), got {orange_pressed_btn:.2}"
        );

        // White primary & #B3B3B3 secondary text meet WCAG AAA (>= 7.0:1) on all neutral surfaces.
        for (surface_name, bg) in [
            ("stage_void", STAGE_VOID),
            ("canvas_base", CANVAS_BASE),
            ("panel_card", PANEL_CARD),
            ("surface_elevated", SURFACE_ELEVATED),
            ("surface_hover", SURFACE_HOVER),
        ] {
            let p_ratio = contrast_ratio(TEXT_PRIMARY, bg);
            assert!(
                meets_wcag_aaa(TEXT_PRIMARY, bg),
                "primary text on {surface_name}: {p_ratio:.2} < 7.0"
            );
            let s_ratio = contrast_ratio(TEXT_SECONDARY, bg);
            assert!(
                meets_wcag_aaa(TEXT_SECONDARY, bg),
                "secondary text on {surface_name}: {s_ratio:.2} < 7.0"
            );
            let muted_ratio = contrast_ratio(TEXT_MUTED, bg);
            assert!(
                meets_wcag_ui(TEXT_MUTED, bg),
                "muted text on {surface_name}: {muted_ratio:.2} < 3.0"
            );
        }

        // Strike Orange text/indicators pass WCAG AA (>= 4.5:1) on dark canvases and cards.
        for (surface_name, bg) in [
            ("stage_void", STAGE_VOID),
            ("canvas_base", CANVAS_BASE),
            ("panel_card", PANEL_CARD),
            ("surface_elevated", SURFACE_ELEVATED),
            ("surface_hover", SURFACE_HOVER),
        ] {
            let ratio = contrast_ratio(STRIKE_ORANGE, bg);
            assert!(
                meets_wcag_aa(STRIKE_ORANGE, bg),
                "Strike Orange on {surface_name}: {ratio:.2} < 4.5"
            );
        }

        // Hover Strike Orange text on panel passes WCAG AAA (>= 7.8:1).
        let accent_text_panel = contrast_ratio(STRIKE_ORANGE_HOVER, PANEL_CARD);
        assert!(
            accent_text_panel >= 7.8,
            "#FB923C on #181818 should exceed 7.8:1, got {accent_text_panel:.2}"
        );

        // Disabled foreground passes WCAG AA on disabled background.
        assert!(meets_wcag_aa(DISABLED_FG, DISABLED_BG));
        // Status error/warn text pass WCAG AA on panel card.
        assert!(meets_wcag_aa(STATUS_WARN, PANEL_CARD));
        assert!(meets_wcag_aa(STATUS_ERROR, PANEL_CARD));
        assert!(meets_wcag_aa(TEXT_PRIMARY, DANGER_FILL));
    }

    #[test]
    fn apply_spotify_dark_visuals_sets_neutral_dark_surfaces_and_orange_accent() {
        let ctx = egui::Context::default();
        apply_spotify_dark_visuals(&ctx);
        // Calling a second time is idempotent.
        apply_spotify_dark_visuals(&ctx);

        let visuals = ctx.style_of(Theme::Dark).visuals.clone();
        assert!(visuals.dark_mode);
        assert_eq!(visuals.extreme_bg_color, STAGE_VOID);
        assert_eq!(visuals.faint_bg_color, CANVAS_BASE);
        assert_eq!(visuals.panel_fill, PANEL_CARD);
        assert_eq!(visuals.window_fill, PANEL_CARD);
        assert_eq!(visuals.widgets.inactive.bg_fill, SURFACE_ELEVATED);
        assert_eq!(visuals.widgets.hovered.bg_fill, SURFACE_HOVER);
        assert_eq!(visuals.widgets.hovered.bg_stroke.color, STRIKE_ORANGE);
        assert_eq!(visuals.selection.stroke.color, STRIKE_ORANGE);
        assert_eq!(visuals.text_cursor.stroke.color, STRIKE_ORANGE);

        let mut rendered = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = strike_orange_button(ui, "Run");
            rendered = true;
        });
        out.textures_delta.clear();
        assert!(rendered);
    }

    #[test]
    fn strike_orange_button_works_without_font_init_and_white_ink_fails_wcag() {
        // Prove mathematically why #000000 ink (7.49:1 AAA) is mandatory over #FFFFFF (2.80:1).
        assert!(contrast_ratio(TEXT_PRIMARY, STRIKE_ORANGE) < 3.0);
        assert!(contrast_ratio(STRIKE_ORANGE_INK, STRIKE_ORANGE) > 7.45);

        // Even on an unconfigured egui::Context, `strike_orange_button` falls back safely.
        let raw_ctx = egui::Context::default();
        let mut ok = false;
        let mut out = raw_ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = strike_orange_button(ui, "Execute");
            ok = true;
        });
        out.textures_delta.clear();
        assert!(ok);
    }
}
