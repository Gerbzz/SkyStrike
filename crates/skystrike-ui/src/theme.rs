use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Theme};
use serde::{Deserialize, Serialize};

/// Persisted UI theme preference matching `NoteStrike` PWDS Strike Studio conventions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    #[default]
    Dark,
    Light,
    System,
}

pub fn theme_preference(choice: ThemeChoice) -> egui::ThemePreference {
    match choice {
        ThemeChoice::System => egui::ThemePreference::System,
        ThemeChoice::Light => egui::ThemePreference::Light,
        ThemeChoice::Dark => egui::ThemePreference::Dark,
    }
}

/// Cohesive PWDS 2026 Strike Studio color tokens.
///
/// Dark Studio uses:
/// - `#111318` canvas
/// - `#181b22` chrome/panels
/// - `#20242e` elevated surfaces
/// - `#0c0e13` optical viewport
/// - `#f97316` Strike orange primary accent with `#0b0d11` obsidian ink
/// - `#f3f5f8` / `#b0b8c6` / `#8b95a7` WCAG AA-verified text hierarchy
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub viewport: Color32,
    pub control: Color32,
    pub control_hover: Color32,
    pub control_active: Color32,
    pub border: Color32,
    pub text: Color32,
    pub text_secondary: Color32,
    pub weak_text: Color32,
    pub accent: Color32,
    pub accent_ink: Color32,
    pub accent_text: Color32,
    pub accent_soft: Color32,
    pub ok_dot: Color32,
    pub warn_text: Color32,
    pub error_text: Color32,
    pub selection_bg: Color32,
}

pub const DARK: Palette = Palette {
    canvas: Color32::from_rgb(0x11, 0x13, 0x18),
    panel: Color32::from_rgb(0x18, 0x1B, 0x22),
    surface: Color32::from_rgb(0x20, 0x24, 0x2E),
    viewport: Color32::from_rgb(0x0C, 0x0E, 0x13),
    control: Color32::from_rgb(0x23, 0x29, 0x36),
    control_hover: Color32::from_rgb(0x2C, 0x33, 0x44),
    control_active: Color32::from_rgb(0x34, 0x3D, 0x52),
    border: Color32::from_rgb(0x2A, 0x30, 0x3D),
    text: Color32::from_rgb(0xF3, 0xF5, 0xF8),
    text_secondary: Color32::from_rgb(0xB0, 0xB8, 0xC6),
    weak_text: Color32::from_rgb(0x8B, 0x95, 0xA7),
    accent: Color32::from_rgb(0xF9, 0x73, 0x16),
    accent_ink: Color32::from_rgb(0x0B, 0x0D, 0x11),
    accent_text: Color32::from_rgb(0xFB, 0x92, 0x3C),
    accent_soft: Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 40),
    ok_dot: Color32::from_rgb(0x22, 0xC5, 0x5E),
    warn_text: Color32::from_rgb(0xFB, 0xBF, 0x24),
    error_text: Color32::from_rgb(0xF8, 0x71, 0x71),
    selection_bg: Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 76),
};

pub const LIGHT: Palette = Palette {
    canvas: Color32::WHITE,
    panel: Color32::from_rgb(0xF3, 0xF4, 0xF6),
    surface: Color32::WHITE,
    viewport: Color32::from_rgb(0x0C, 0x0E, 0x13),
    control: Color32::from_rgb(0xE5, 0xE7, 0xEB),
    control_hover: Color32::from_rgb(0xD1, 0xD5, 0xDB),
    control_active: Color32::from_rgb(0xC4, 0xC9, 0xD4),
    border: Color32::from_rgb(0xD1, 0xD5, 0xDB),
    text: Color32::from_rgb(0x11, 0x18, 0x27),
    text_secondary: Color32::from_rgb(0x33, 0x41, 0x55),
    weak_text: Color32::from_rgb(0x47, 0x55, 0x69),
    accent: Color32::from_rgb(0xEA, 0x58, 0x0C),
    accent_ink: Color32::WHITE,
    accent_text: Color32::from_rgb(0x9A, 0x34, 0x12),
    accent_soft: Color32::from_rgba_unmultiplied_const(0xEA, 0x58, 0x0C, 28),
    ok_dot: Color32::from_rgb(0x14, 0x7A, 0x38),
    warn_text: Color32::from_rgb(0x9A, 0x34, 0x12),
    error_text: Color32::from_rgb(0xB9, 0x1C, 0x1C),
    selection_bg: Color32::from_rgba_unmultiplied_const(0xEA, 0x58, 0x0C, 54),
};

pub mod palette {
    use super::*;

    pub fn for_theme(theme: Theme) -> &'static Palette {
        for_dark(theme == Theme::Dark)
    }

    pub fn for_dark(dark: bool) -> &'static Palette {
        if dark { &DARK } else { &LIGHT }
    }
}

/// Applies PWDS 2026 Dark-Studio & Light visuals to an `egui::Context`.
pub fn apply_studio_visuals(ctx: &egui::Context) {
    install_system_fonts(ctx);
    for theme in [Theme::Light, Theme::Dark] {
        let p = palette::for_theme(theme);
        ctx.style_mut_of(theme, |style| {
            style.spacing.item_spacing = egui::vec2(8.0, 6.0);
            style.spacing.button_padding = egui::vec2(10.0, 5.0);
            style.spacing.menu_margin = Margin::same(8);
            style.spacing.window_margin = Margin::same(16);
            style
                .text_styles
                .insert(egui::TextStyle::Body, egui::FontId::proportional(13.5));
            style
                .text_styles
                .insert(egui::TextStyle::Button, egui::FontId::proportional(13.0));
            style
                .text_styles
                .insert(egui::TextStyle::Small, egui::FontId::proportional(11.5));
            style
                .text_styles
                .insert(egui::TextStyle::Heading, egui::FontId::proportional(18.0));
            style
                .text_styles
                .insert(egui::TextStyle::Monospace, egui::FontId::monospace(12.5));

            let v = &mut style.visuals;
            v.panel_fill = p.panel;
            v.window_fill = p.surface;
            v.window_stroke = Stroke::new(1.0, p.border);
            v.window_corner_radius = CornerRadius::same(8);
            v.menu_corner_radius = CornerRadius::same(6);
            v.extreme_bg_color = p.canvas;
            v.faint_bg_color = p.surface;
            v.code_bg_color = p.control;
            v.weak_text_color = Some(p.weak_text);
            v.hyperlink_color = p.accent_text;
            v.warn_fg_color = p.warn_text;
            v.error_fg_color = p.error_text;
            v.selection.bg_fill = p.selection_bg;
            v.selection.stroke = Stroke::new(1.0, p.accent);
            v.text_cursor.stroke = Stroke::new(2.0, p.accent);

            v.widgets.noninteractive.bg_fill = p.panel;
            v.widgets.noninteractive.weak_bg_fill = p.panel;
            v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
            v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
            v.widgets.noninteractive.corner_radius = CornerRadius::same(5);

            v.widgets.inactive.bg_fill = p.control;
            v.widgets.inactive.weak_bg_fill = p.control;
            v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
            v.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
            v.widgets.inactive.corner_radius = CornerRadius::same(5);

            v.widgets.hovered.bg_fill = p.control_hover;
            v.widgets.hovered.weak_bg_fill = p.control_hover;
            v.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
            v.widgets.hovered.fg_stroke = Stroke::new(1.2, p.text);
            v.widgets.hovered.corner_radius = CornerRadius::same(5);

            v.widgets.active.bg_fill = p.control_active;
            v.widgets.active.weak_bg_fill = p.control_active;
            v.widgets.active.bg_stroke = Stroke::new(1.2, p.accent);
            v.widgets.active.fg_stroke = Stroke::new(1.5, p.text);
            v.widgets.active.corner_radius = CornerRadius::same(5);
        });
    }
}

type FontCandidates = [(&'static str, &'static [&'static str], egui::FontFamily); 2];

#[cfg(windows)]
const SYSTEM_FONTS: FontCandidates = [
    (
        "system-ui",
        &["C:\\Windows\\Fonts\\segoeui.ttf"],
        egui::FontFamily::Proportional,
    ),
    (
        "system-mono",
        &[
            "C:\\Windows\\Fonts\\CascadiaMono.ttf",
            "C:\\Windows\\Fonts\\consola.ttf",
        ],
        egui::FontFamily::Monospace,
    ),
];

#[cfg(not(windows))]
const SYSTEM_FONTS: FontCandidates = [
    (
        "system-ui",
        &["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
        egui::FontFamily::Proportional,
    ),
    (
        "system-mono",
        &["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
        egui::FontFamily::Monospace,
    ),
];

fn install_system_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut changed = false;
    for (name, paths, family) in SYSTEM_FONTS {
        if let Some(bytes) = paths.iter().find_map(|p| std::fs::read(p).ok()) {
            fonts
                .font_data
                .insert(name.into(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, name.into());
            changed = true;
        }
    }
    if changed {
        ctx.set_fonts(fonts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(c: Color32) -> f64 {
        let lin = |v: u8| {
            let s = f64::from(v) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }

    fn contrast(a: Color32, b: Color32) -> f64 {
        let (x, y) = (luminance(a), luminance(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }

    #[test]
    fn both_themes_meet_wcag_aa_contrast() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        for theme in [Theme::Light, Theme::Dark] {
            let v = ctx.style_of(theme).visuals.clone();
            let p = palette::for_theme(theme);
            let text_pairs = [
                ("primary text on canvas", p.text, p.canvas),
                ("primary text on panel", p.text, p.panel),
                ("primary text on surface", p.text, p.surface),
                ("secondary text on surface", p.text_secondary, p.surface),
                ("weak text on canvas", p.weak_text, p.canvas),
                ("weak text on panel", p.weak_text, p.panel),
                ("weak text on surface", p.weak_text, p.surface),
                ("accent text on panel", p.accent_text, p.panel),
                ("accent text on surface", p.accent_text, p.surface),
                ("accent ink on accent button", p.accent_ink, p.accent),
                ("ok status dot on surface", p.ok_dot, p.surface),
                ("warn text on panel", v.warn_fg_color, p.panel),
                ("error text on surface", v.error_fg_color, p.surface),
                ("button text on control", p.text, p.control),
            ];
            for (what, fg, bg) in text_pairs {
                let ratio = contrast(fg, bg);
                assert!(ratio >= 4.5, "{theme:?}: {what} contrast {ratio:.2} < 4.5");
            }
            let ui_pairs = [
                ("strike accent on canvas", p.accent, p.canvas),
                ("strike accent on panel", p.accent, p.panel),
                ("strike accent on viewport", p.accent, p.viewport),
            ];
            for (what, fg, bg) in ui_pairs {
                let ratio = contrast(fg, bg);
                assert!(ratio >= 3.0, "{theme:?}: {what} contrast {ratio:.2} < 3.0");
            }
        }
    }
}
