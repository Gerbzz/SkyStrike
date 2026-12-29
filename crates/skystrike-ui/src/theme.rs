use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Id, Margin, Stroke, Theme};
use serde::{Deserialize, Serialize};

/// Persisted UI theme preference matching PWDS Strike Studio conventions.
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
/// Unified across both Workspace and Settings so every surface shares one intentional tonal ramp:
/// - Dark Studio: `#0e1015` obsidian canvas, `#151821` chrome/panels, `#1c202c` elevated surfaces,
///   `#f97316` Strike Orange primary accent with `#0b0d11` obsidian ink, and `#38bdf8` telemetry sky.
/// - Light Studio: `#f3f1ec` warm stone canvas, `#eae6de` chrome/panels, `#fcfbf8` ivory elevated
///   surfaces, `#c2410c` burnt Strike Orange with white ink, and `#0369a1` telemetry sky.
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
    pub border_strong: Color32,
    pub disabled_bg: Color32,
    pub disabled_fg: Color32,
    pub disabled_border: Color32,
    pub text: Color32,
    pub text_secondary: Color32,
    pub weak_text: Color32,
    pub accent: Color32,
    pub accent_ink: Color32,
    pub accent_text: Color32,
    pub accent_soft: Color32,
    pub sky_accent: Color32,
    pub sky_soft: Color32,
    pub ok_dot: Color32,
    pub warn_text: Color32,
    pub error_text: Color32,
    pub danger_fill: Color32,
    pub selection_bg: Color32,
    pub shadow_color: Color32,
}

pub const DARK: Palette = Palette {
    canvas: Color32::from_rgb(0x0E, 0x10, 0x15),
    panel: Color32::from_rgb(0x15, 0x18, 0x21),
    surface: Color32::from_rgb(0x1C, 0x20, 0x2C),
    viewport: Color32::from_rgb(0x0A, 0x0C, 0x10),
    control: Color32::from_rgb(0x24, 0x29, 0x37),
    control_hover: Color32::from_rgb(0x2D, 0x33, 0x45),
    control_active: Color32::from_rgb(0x36, 0x3E, 0x52),
    border: Color32::from_rgb(0x2B, 0x31, 0x40),
    border_strong: Color32::from_rgb(0x3F, 0x48, 0x5E),
    disabled_bg: Color32::from_rgb(0x1A, 0x1E, 0x28),
    disabled_fg: Color32::from_rgb(0x8D, 0x97, 0xAB),
    disabled_border: Color32::from_rgb(0x29, 0x2F, 0x3E),
    text: Color32::from_rgb(0xF3, 0xF4, 0xF7),
    text_secondary: Color32::from_rgb(0xB6, 0xBE, 0xCC),
    weak_text: Color32::from_rgb(0x92, 0x9C, 0xB0),
    accent: Color32::from_rgb(0xF9, 0x73, 0x16),
    accent_ink: Color32::from_rgb(0x0B, 0x0D, 0x11),
    accent_text: Color32::from_rgb(0xFB, 0x92, 0x3C),
    accent_soft: Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 34),
    sky_accent: Color32::from_rgb(0x38, 0xBD, 0xF8),
    sky_soft: Color32::from_rgba_unmultiplied_const(0x38, 0xBD, 0xF8, 32),
    ok_dot: Color32::from_rgb(0x22, 0xC5, 0x5E),
    warn_text: Color32::from_rgb(0xFB, 0xBF, 0x24),
    error_text: Color32::from_rgb(0xF8, 0x71, 0x71),
    danger_fill: Color32::from_rgb(0xDC, 0x26, 0x26),
    selection_bg: Color32::from_rgba_unmultiplied_const(0xF9, 0x73, 0x16, 72),
    shadow_color: Color32::from_rgba_unmultiplied_const(0x00, 0x00, 0x00, 118),
};

pub const LIGHT: Palette = Palette {
    canvas: Color32::from_rgb(0xF3, 0xF1, 0xEC),
    panel: Color32::from_rgb(0xEA, 0xE6, 0xDE),
    surface: Color32::from_rgb(0xFC, 0xFB, 0xF8),
    viewport: Color32::from_rgb(0x0C, 0x0E, 0x13),
    control: Color32::from_rgb(0xE2, 0xDD, 0xD3),
    control_hover: Color32::from_rgb(0xD6, 0xD0, 0xC4),
    control_active: Color32::from_rgb(0xC8, 0xC1, 0xB4),
    border: Color32::from_rgb(0xCD, 0xC7, 0xBC),
    border_strong: Color32::from_rgb(0x9E, 0x97, 0x8B),
    disabled_bg: Color32::from_rgb(0xE5, 0xE0, 0xD7),
    disabled_fg: Color32::from_rgb(0x4A, 0x52, 0x60),
    disabled_border: Color32::from_rgb(0xCF, 0xC9, 0xBE),
    text: Color32::from_rgb(0x14, 0x18, 0x21),
    text_secondary: Color32::from_rgb(0x33, 0x3C, 0x4D),
    weak_text: Color32::from_rgb(0x47, 0x52, 0x63),
    accent: Color32::from_rgb(0xC2, 0x41, 0x0C),
    accent_ink: Color32::WHITE,
    accent_text: Color32::from_rgb(0x9A, 0x34, 0x12),
    accent_soft: Color32::from_rgba_unmultiplied_const(0xC2, 0x41, 0x0C, 22),
    sky_accent: Color32::from_rgb(0x03, 0x69, 0xA1),
    sky_soft: Color32::from_rgba_unmultiplied_const(0x03, 0x69, 0xA1, 20),
    ok_dot: Color32::from_rgb(0x12, 0x6E, 0x32),
    warn_text: Color32::from_rgb(0x92, 0x40, 0x0E),
    error_text: Color32::from_rgb(0xB9, 0x1C, 0x1C),
    danger_fill: Color32::from_rgb(0xB9, 0x1C, 0x1C),
    selection_bg: Color32::from_rgba_unmultiplied_const(0xC2, 0x41, 0x0C, 50),
    shadow_color: Color32::from_rgba_unmultiplied_const(0x14, 0x18, 0x21, 34),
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

/// PWDS 2026 Strike Companion ("The Drop") & Screen-Drawing Overlay design tokens
/// for 100% pure-Rust `tiny-skia` rendering.
pub mod companion {
    /// Glossy PWDS Strike Orange gradient stops (`#ff7e29` -> `#f97316` -> `#c2410c`).
    pub const STRIKE_ORANGE_HI: [u8; 4] = [0xFF, 0x7E, 0x29, 0xFF];
    pub const STRIKE_ORANGE: [u8; 4] = [0xF9, 0x73, 0x16, 0xFF];
    pub const STRIKE_ORANGE_DEEP: [u8; 4] = [0xC2, 0x41, 0x0C, 0xFF];

    /// Telemetry sky highlight (`#38bdf8`).
    pub const SKY_ACCENT: [u8; 4] = [0x38, 0xBD, 0xF8, 0xFF];

    /// Paused / hold amber gradient stops.
    pub const HOLD_HI: [u8; 4] = [0xFD, 0xD8, 0x5D, 0xFF];
    pub const HOLD: [u8; 4] = [0xF2, 0xA6, 0x00, 0xFF];
    pub const HOLD_DEEP: [u8; 4] = [0xC9, 0x7E, 0x00, 0xFF];

    /// Error rose-red gradient stops.
    pub const ERROR_HI: [u8; 4] = [0xFB, 0x71, 0x85, 0xFF];
    pub const ERROR: [u8; 4] = [0xE3, 0x36, 0x5A, 0xFF];
    pub const ERROR_DEEP: [u8; 4] = [0xB9, 0x1C, 0x3C, 0xFF];

    /// Done / landed emerald ring & status dot (`#22c55e`).
    pub const LANDED_EMERALD: [u8; 4] = [0x22, 0xC5, 0x5E, 0xFF];

    /// Floating obsidian-glass pill surface & ink tokens (`#0d1017`).
    pub const OBSIDIAN_GLASS: [u8; 4] = [0x0D, 0x10, 0x17, 0xEB];
    pub const OBSIDIAN_BORDER: [u8; 4] = [0xF9, 0x73, 0x16, 0x99];
    pub const OBSIDIAN_TEXT: [u8; 4] = [0xF3, 0xF5, 0xF8, 0xFF];
    pub const DARK_HALO: [u8; 4] = [0x0B, 0x0D, 0x11, 0x80];
    pub const SHIMMER_GOLD: [u8; 4] = [0xFF, 0xE6, 0xB3, 0xCC];

    /// Drop geometry: circle `r = 11` centered at `(18, 18)` tangent to pointer tip `(3, 3)`.
    pub const DROP_RADIUS: f32 = 11.0;
    pub const DROP_CENTER: (f32, f32) = (18.0, 18.0);
    pub const DROP_TIP: (f32, f32) = (3.0, 3.0);

    /// Companion motion & timing constants.
    pub const BREATH_PERIOD_S: f64 = 3.6;
    pub const SHIMMER_PERIOD_S: f64 = 1.1;
    pub const TRAIL_SAMPLES: usize = 6;
    pub const TRAIL_STEP_S: f64 = 0.028;
    pub const MAX_TILT_DEG: f32 = 28.0;
    pub const MIN_FLIGHT_S: f64 = 0.22;
    pub const MAX_FLIGHT_S: f64 = 0.55;
    pub const CLICK_RIPPLE_DURATION_S: f64 = 0.55;
    pub const DONE_BURST_DURATION_S: f64 = 0.65;

    /// Timed screen-drawing animation defaults.
    pub const DEFAULT_ANNOTATION_DURATION_S: f64 = 14.0;
    pub const ANNOTATION_DRAW_IN_S: f64 = 0.35;
    pub const ANNOTATION_FADE_OUT_S: f64 = 0.40;
}

pub fn font_display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(Arc::from("display")))
}

pub fn font_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(Arc::from("semibold")))
}

pub fn font_body(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn font_mono(size: f32) -> FontId {
    FontId::monospace(size)
}

/// Returns `true` when custom `semibold` and `display` font families are active in the current pass.
pub fn active_fonts_ready(ui: &egui::Ui) -> bool {
    ui.fonts(|f| {
        let families = &f.definitions().families;
        families.contains_key(&FontFamily::Name(Arc::from("semibold")))
            && families.contains_key(&FontFamily::Name(Arc::from("display")))
    })
}

/// Applies PWDS 2026 Dark-Studio & Light visuals and system typography once per `egui::Context`.
pub fn apply_studio_visuals(ctx: &egui::Context) {
    let setup_id = Id::new("skystrike-studio-visuals-v030");
    let already_applied = ctx.data(|d| d.get_temp::<bool>(setup_id)).unwrap_or(false);
    if already_applied {
        return;
    }

    install_system_fonts(ctx);
    for theme in [Theme::Light, Theme::Dark] {
        let p = palette::for_theme(theme);
        ctx.style_mut_of(theme, |style| {
            style.spacing.item_spacing = egui::vec2(8.0, 8.0);
            style.spacing.button_padding = egui::vec2(12.0, 6.0);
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
            v.panel_fill = p.panel;
            v.window_fill = p.surface;
            v.window_stroke = Stroke::new(1.0, p.border);
            v.window_corner_radius = CornerRadius::same(12);
            v.menu_corner_radius = CornerRadius::same(8);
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
            v.disabled_alpha = 0.78;

            v.widgets.noninteractive.bg_fill = p.panel;
            v.widgets.noninteractive.weak_bg_fill = p.panel;
            v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
            v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
            v.widgets.noninteractive.corner_radius = CornerRadius::same(8);

            v.widgets.inactive.bg_fill = p.control;
            v.widgets.inactive.weak_bg_fill = p.control;
            v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
            v.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
            v.widgets.inactive.corner_radius = CornerRadius::same(8);

            v.widgets.hovered.bg_fill = p.control_hover;
            v.widgets.hovered.weak_bg_fill = p.control_hover;
            v.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
            v.widgets.hovered.fg_stroke = Stroke::new(1.2, p.text);
            v.widgets.hovered.corner_radius = CornerRadius::same(8);

            v.widgets.active.bg_fill = p.control_active;
            v.widgets.active.weak_bg_fill = p.control_active;
            v.widgets.active.bg_stroke = Stroke::new(1.2, p.accent);
            v.widgets.active.fg_stroke = Stroke::new(1.5, p.text);
            v.widgets.active.corner_radius = CornerRadius::same(8);
        });
    }
    ctx.data_mut(|d| d.insert_temp(setup_id, true));
}

#[derive(Clone)]
struct FontCandidate {
    name: &'static str,
    paths: &'static [&'static str],
    family_name: Option<&'static str>,
    base_family: egui::FontFamily,
}

#[cfg(windows)]
const SYSTEM_FONTS: &[FontCandidate] = &[
    FontCandidate {
        name: "system-ui-regular",
        paths: &["C:\\Windows\\Fonts\\segoeui.ttf"],
        family_name: None,
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-ui-semibold",
        paths: &[
            "C:\\Windows\\Fonts\\seguisb.ttf",
            "C:\\Windows\\Fonts\\segoeuib.ttf",
            "C:\\Windows\\Fonts\\segoeui.ttf",
        ],
        family_name: Some("semibold"),
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-ui-bold",
        paths: &[
            "C:\\Windows\\Fonts\\segoeuib.ttf",
            "C:\\Windows\\Fonts\\seguisb.ttf",
            "C:\\Windows\\Fonts\\segoeui.ttf",
        ],
        family_name: Some("display"),
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-mono",
        paths: &[
            "C:\\Windows\\Fonts\\CascadiaMono.ttf",
            "C:\\Windows\\Fonts\\consola.ttf",
        ],
        family_name: None,
        base_family: egui::FontFamily::Monospace,
    },
];

#[cfg(not(windows))]
const SYSTEM_FONTS: &[FontCandidate] = &[
    FontCandidate {
        name: "system-ui-regular",
        paths: &["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
        family_name: None,
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-ui-semibold",
        paths: &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        family_name: Some("semibold"),
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-ui-bold",
        paths: &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        family_name: Some("display"),
        base_family: egui::FontFamily::Proportional,
    },
    FontCandidate {
        name: "system-mono",
        paths: &["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
        family_name: None,
        base_family: egui::FontFamily::Monospace,
    },
];

fn install_system_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let default_prop = fonts
        .families
        .get(&egui::FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();

    for spec in SYSTEM_FONTS {
        if let Some(bytes) = spec.paths.iter().find_map(|p| std::fs::read(p).ok()) {
            fonts.font_data.insert(
                spec.name.into(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            let target_family = match spec.family_name {
                Some(custom) => egui::FontFamily::Name(Arc::from(custom)),
                None => spec.base_family.clone(),
            };
            let list = fonts.families.entry(target_family).or_default();
            if spec.family_name.is_some() && list.is_empty() {
                list.extend(default_prop.iter().cloned());
            }
            list.insert(0, spec.name.into());
        } else if let Some(custom) = spec.family_name {
            fonts
                .families
                .entry(egui::FontFamily::Name(Arc::from(custom)))
                .or_insert_with(|| default_prop.clone());
        }
    }
    ctx.set_fonts(fonts);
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
                (
                    "disabled text on disabled fill",
                    p.disabled_fg,
                    p.disabled_bg,
                ),
                ("accent text on panel", p.accent_text, p.panel),
                ("accent text on surface", p.accent_text, p.surface),
                (
                    "accent ink on accent button and mic orb",
                    p.accent_ink,
                    p.accent,
                ),
                ("sky accent on canvas", p.sky_accent, p.canvas),
                ("sky accent on panel", p.sky_accent, p.panel),
                ("sky accent on surface", p.sky_accent, p.surface),
                ("ok status dot on panel", p.ok_dot, p.panel),
                ("ok status dot on surface", p.ok_dot, p.surface),
                ("warn text on panel", v.warn_fg_color, p.panel),
                ("error text on surface", v.error_fg_color, p.surface),
                ("white text on danger button", Color32::WHITE, p.danger_fill),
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

    #[test]
    fn custom_display_and_semibold_families_exist_in_font_definitions() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let style = ctx.global_style();
        assert!(style.text_styles[&egui::TextStyle::Body].size >= 14.0);
        assert!(style.text_styles[&egui::TextStyle::Heading].size >= 18.0);
        assert_eq!(
            font_display(22.0).family,
            FontFamily::Name(Arc::from("display"))
        );
        assert_eq!(
            font_semibold(16.0).family,
            FontFamily::Name(Arc::from("semibold"))
        );

        let mut frame_rendered = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            assert!(active_fonts_ready(ui));
            frame_rendered = true;
        });
        out.textures_delta.clear();
        assert!(frame_rendered);
    }
}
