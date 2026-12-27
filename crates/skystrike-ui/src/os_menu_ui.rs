//! Tray/menu-bar popup menu widget ported from OpenSky's `app/menu.js` and `app/menu.css`.
//!
//! Pure-Rust `egui` implementation aligned with `design/COMPONENTS.md` (`#menu`) and
//! [`crate::os_presence::MenuPopupPayload`]:
//! - Platform-adaptive corner radii matching OpenSky `setPlatform()` (rounded on macOS,
//!   crisp corners on Windows and Linux).
//! - Header showing a vector app icon (`32×32`), title, and live status line with a `7×7`
//!   semantic dot (`Ready` / `Busy` / `Warn`).
//! - Action rows (`32 px` min height, optional right-aligned shortcut hint, `.fix` amber
//!   remediation styling) and `1 px` horizontal separators.
//! - Full keyboard navigation matching `menu.js`: `ArrowDown`/`ArrowUp` wrap-around,
//!   `Home`/`End`, `Escape` dismissal, `Enter`/`Space` activation, and case-insensitive
//!   single-character type-ahead starting immediately after the currently focused item.
//! - Measured height reporting via [`MenuEvent::Resize`] so host shells can size the
//!   popup window cleanly without clipping.

use egui::{
    Color32, CornerRadius, CursorIcon, Event, FontId, Id, Key, Margin, Order, Pos2, Rect, Sense,
    Shadow, Stroke, StrokeKind, Ui, Vec2, WidgetInfo, WidgetType,
};
use serde::{Deserialize, Serialize};

use crate::os_presence::{
    MENU_WIDTH, MenuEntry, MenuPopupPayload, PresencePlatform, PresenceStatusKind,
};
use crate::theme::{font_body, font_semibold, palette};

/// Default menu title shown in the header.
pub const DEFAULT_APP_NAME: &str = "SkyStrike";

/// Standard tray / menu-bar popup width in logical pixels (`#menu { width: 250px }`).
pub const POPUP_MENU_WIDTH: f32 = MENU_WIDTH as f32;

/// Narrower Dock / taskbar menu width from `design/COMPONENTS.md`.
pub const DOCK_MENU_WIDTH: f32 = 216.0;

/// Outer container padding (`#menu { padding: 6px }`).
pub const MENU_PADDING: f32 = 6.0;

/// Minimum height of a menu action row (`#menu button { min-height: 32px }`).
pub const MENU_ITEM_HEIGHT: f32 = 32.0;

/// Horizontal padding inside a menu action row (`padding: 0 10px`).
pub const MENU_ITEM_PAD_X: f32 = 10.0;

/// Square size of the header icon (`32×32`).
pub const MENU_ICON_SIZE: f32 = 32.0;

/// Diameter of the status dot next to the state line (`7×7`).
pub const MENU_STATUS_DOT_SIZE: f32 = 7.0;

/// Bottom margin below a remediation `.fix` button (`margin-bottom: 4px`).
pub const MENU_FIX_MARGIN_BOTTOM: f32 = 4.0;

/// Horizontal inset for `<hr>` separators (`margin: 6px 10px`).
pub const MENU_DIVIDER_MARGIN_X: f32 = 10.0;

/// Vertical margin above and below `<hr>` separators (`margin: 6px 10px`).
pub const MENU_DIVIDER_MARGIN_Y: f32 = 6.0;

/// Top padding inside `<header>` (`padding: 8px 9px 11px`).
pub const MENU_HEADER_PAD_TOP: f32 = 8.0;

/// Horizontal padding inside `<header>` (`padding: 8px 9px 11px`).
pub const MENU_HEADER_PAD_X: f32 = 9.0;

/// Bottom padding inside `<header>` (`padding: 8px 9px 11px`).
pub const MENU_HEADER_PAD_BOTTOM: f32 = 11.0;

/// Gap between icon and title/status text column in `<header>`.
pub const MENU_HEADER_GAP: f32 = 10.0;

/// Gap between the status dot and status text inside `<header> small`.
pub const MENU_HEADER_STATUS_GAP: f32 = 6.0;

/// Minimum breathing room between an item label and its right-aligned shortcut hint.
pub const MENU_ROW_MIN_HINT_GAP: f32 = 12.0;

/// Margin kept between a floating popup menu and the edges of the viewport.
pub const MENU_SCREEN_EDGE_MARGIN: f32 = 10.0;

/// Platform-dependent corner radii mirroring OpenSky's `tokens.css` and `setPlatform()`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MenuCornerRadii {
    /// Outer menu surface corner radius (`--radius-tile`: 14 macOS, 8 Windows/Linux).
    pub tile: f32,
    /// Inner row button and header icon corner radius (`--radius-control`: 10 macOS, 6 Windows/Linux).
    pub control: f32,
}

impl MenuCornerRadii {
    /// macOS rounded corner tokens.
    pub const MAC: Self = Self {
        tile: 14.0,
        control: 10.0,
    };

    /// Windows and Linux crisper corner tokens (`.win` override in `tokens.css`).
    pub const NON_MAC: Self = Self {
        tile: 8.0,
        control: 6.0,
    };

    /// Returns the corner radii matching OpenSky's `setPlatform(platform)` rule.
    #[must_use]
    pub const fn for_platform(platform: PresencePlatform) -> Self {
        if platform.is_mac() {
            Self::MAC
        } else {
            Self::NON_MAC
        }
    }
}

/// Returns `true` when `platform` uses OpenSky's rounded macOS geometry.
#[must_use]
pub const fn platform_uses_rounded_corners(platform: PresencePlatform) -> bool {
    platform.is_mac()
}

/// Blends `fg` over `bg` at `weight` in `[0.0, 1.0]` (matching CSS `color-mix(in srgb, fg p%, bg)`).
#[must_use]
pub fn color_mix_srgb(fg: Color32, bg: Color32, weight: f32) -> Color32 {
    let w = weight.clamp(0.0, 1.0);
    let inv = 1.0 - w;
    let mix = |a: u8, b: u8| -> u8 { (f32::from(a) * w + f32::from(b) * inv).round() as u8 };
    Color32::from_rgba_unmultiplied(
        mix(fg.r(), bg.r()),
        mix(fg.g(), bg.g()),
        mix(fg.b(), bg.b()),
        mix(fg.a(), bg.a()),
    )
}

/// Resolved visual tokens for rendering the popup menu in Dark or Light Studio themes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenuTokens {
    pub surface_fill: Color32,
    pub border: Color32,
    pub text: Color32,
    pub text_secondary: Color32,
    pub hint_text: Color32,
    pub accent: Color32,
    pub accent_ink: Color32,
    pub ok_dot: Color32,
    pub busy_dot: Color32,
    pub warn: Color32,
    pub fix_fill: Color32,
    pub divider: Color32,
    pub shadow: Shadow,
    pub radii: MenuCornerRadii,
}

impl MenuTokens {
    /// Resolves PWDS 2026 palette colors paired with OpenSky's platform corner tokens.
    ///
    /// When `reduced_transparency` is `true`, the menu surface uses an opaque fill
    /// matching OpenSky's `prefers-reduced-transparency` / `prefers-contrast: more` rule.
    #[must_use]
    pub fn resolve(dark: bool, platform: PresencePlatform, reduced_transparency: bool) -> Self {
        let p = palette::for_dark(dark);
        let surface_fill = if dark && !reduced_transparency {
            Color32::from_rgba_unmultiplied(p.surface.r(), p.surface.g(), p.surface.b(), 245)
        } else {
            p.surface
        };
        let fix_fill = color_mix_srgb(p.warn_text, p.surface, 0.15);
        let shadow = if dark {
            Shadow {
                offset: [0, 8],
                blur: 24,
                spread: 0,
                color: Color32::from_black_alpha(120),
            }
        } else {
            Shadow {
                offset: [0, 6],
                blur: 18,
                spread: 0,
                color: Color32::from_black_alpha(45),
            }
        };

        Self {
            surface_fill,
            border: p.border,
            text: p.text,
            text_secondary: p.text_secondary,
            hint_text: p.weak_text,
            accent: p.accent,
            accent_ink: p.accent_ink,
            ok_dot: p.ok_dot,
            busy_dot: p.sky_accent,
            warn: p.warn_text,
            fix_fill,
            divider: p.border,
            shadow,
            radii: MenuCornerRadii::for_platform(platform),
        }
    }

    /// Returns the semantic dot color for a [`PresenceStatusKind`].
    #[must_use]
    pub const fn status_dot_color(&self, kind: PresenceStatusKind) -> Color32 {
        match kind {
            PresenceStatusKind::Ready => self.ok_dot,
            PresenceStatusKind::Busy => self.busy_dot,
            PresenceStatusKind::Warn => self.warn,
        }
    }
}

/// Configuration controlling menu layout, theme, and dismissal behavior.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuConfig {
    /// Application title displayed in bold in the header.
    pub app_name: String,
    /// Outer menu width in logical pixels (`250` for tray/menu bar, `216` for Dock/taskbar).
    pub width: f32,
    /// Whether to use Dark Studio (`true`) or Light Studio (`false`) colors.
    pub dark: bool,
    /// Forces a fully opaque surface fill (for reduced transparency / high contrast).
    pub reduced_transparency: bool,
    /// When using [`show_menu_at`], emit [`MenuEvent::Dismiss`] on pointer click outside.
    pub dismiss_on_outside_click: bool,
    /// Optional explicit `egui::Id` seed for the floating menu area.
    pub id_salt: String,
}

impl Default for MenuConfig {
    fn default() -> Self {
        Self::popup()
    }
}

impl MenuConfig {
    /// Standard `250 px` menu-bar / system-tray popup configuration.
    #[must_use]
    pub fn popup() -> Self {
        Self {
            app_name: DEFAULT_APP_NAME.to_owned(),
            width: POPUP_MENU_WIDTH,
            dark: true,
            reduced_transparency: false,
            dismiss_on_outside_click: true,
            id_salt: "skystrike-os-menu".to_owned(),
        }
    }

    /// Compact `216 px` Dock / taskbar popup configuration.
    #[must_use]
    pub fn dock() -> Self {
        Self {
            width: DOCK_MENU_WIDTH,
            ..Self::popup()
        }
    }
}

/// Direction for linear menu keyboard navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavDirection {
    Next,
    Prev,
    Home,
    End,
}

/// Result of applying a keyboard interaction to [`MenuState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuKeyAction {
    /// No change to focus or selection.
    None,
    /// Focus moved to the action item at this 0-based action index (separators excluded).
    Focus(usize),
    /// User pressed `Enter` or `Space` on the focused item.
    Activate(String),
    /// User pressed `Escape` to dismiss the menu.
    Dismiss,
}

/// Events emitted by the menu view to its host shell (mirroring `menuBridge`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MenuEvent {
    /// User selected an offered menu action id (`menuBridge.choose(id)`).
    Choose(String),
    /// User dismissed the menu with `Escape` or outside click (`menuBridge.choose("")`).
    Dismiss,
    /// Measured outer menu height changed (`menuBridge.size(offsetHeight)`).
    Resize(u32),
}

/// Borrowed view of a single actionable menu entry (excluding separators).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuItemView<'a> {
    /// 0-based index among actionable (non-separator) entries.
    pub action_index: usize,
    pub id: &'a str,
    pub label: &'a str,
    pub hint: Option<&'a str>,
    pub fix: bool,
}

/// Output returned after rendering a single `egui` frame of the menu.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuRenderOutput {
    pub events: Vec<MenuEvent>,
    pub menu_rect: Rect,
    pub measured_height: u32,
    pub focused_index: Option<usize>,
    pub chosen_id: Option<String>,
    pub dismissed: bool,
}

/// State backing the OpenSky-style popup menu widget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuState {
    pub platform: PresencePlatform,
    pub state_text: String,
    pub kind: PresenceStatusKind,
    pub items: Vec<MenuEntry>,
    /// Index into the actionable (non-separator) items currently focused by keyboard or pointer.
    pub focused_index: Option<usize>,
    /// Last outer height reported via [`MenuEvent::Resize`].
    pub last_reported_height: Option<u32>,
    /// Whether the popup menu is currently visible/active.
    pub open: bool,
    /// Optional cached bounds from the last rendered frame (not serialized).
    #[serde(skip)]
    pub menu_rect: Option<Rect>,
}

impl Default for MenuState {
    fn default() -> Self {
        Self::new(PresencePlatform::current())
    }
}

impl MenuState {
    /// Creates an empty menu state targeting `platform`.
    #[must_use]
    pub fn new(platform: PresencePlatform) -> Self {
        Self {
            platform,
            state_text: "Ready".to_owned(),
            kind: PresenceStatusKind::Ready,
            items: Vec::new(),
            focused_index: None,
            last_reported_height: None,
            open: false,
            menu_rect: None,
        }
    }

    /// Constructs a ready-to-render menu state directly from a [`MenuPopupPayload`].
    #[must_use]
    pub fn from_payload(payload: MenuPopupPayload) -> Self {
        let mut state = Self::new(payload.platform);
        state.apply_payload(payload);
        state
    }

    /// Replaces the menu contents from a fresh payload (matching `menuBridge.items(...)`).
    ///
    /// Resets keyboard focus and clears the cached height so the next render emits a new
    /// [`MenuEvent::Resize`] measurement.
    pub fn apply_payload(&mut self, payload: MenuPopupPayload) {
        self.platform = payload.platform;
        self.state_text = payload.state_text;
        self.kind = payload.kind;
        self.items = payload.items;
        self.focused_index = None;
        self.last_reported_height = None;
        self.open = true;
    }

    /// Iterates over actionable (non-separator) entries in display order.
    pub fn action_items(&self) -> impl Iterator<Item = MenuItemView<'_>> {
        let mut action_index = 0;
        self.items.iter().filter_map(move |entry| match entry {
            MenuEntry::Action {
                id,
                label,
                hint,
                fix,
            } => {
                let view = MenuItemView {
                    action_index,
                    id: id.as_str(),
                    label: label.as_str(),
                    hint: hint.as_deref(),
                    fix: *fix,
                };
                action_index += 1;
                Some(view)
            }
            MenuEntry::Separator => None,
        })
    }

    /// Total number of actionable (non-separator) items.
    #[must_use]
    pub fn action_count(&self) -> usize {
        self.items
            .iter()
            .filter(|entry| !entry.is_separator())
            .count()
    }

    /// Returns the currently focused actionable item, if any.
    #[must_use]
    pub fn focused_action(&self) -> Option<MenuItemView<'_>> {
        let target = self.focused_index?;
        self.action_items().find(|item| item.action_index == target)
    }

    /// Sets focus to an action index if it is in bounds, or clears focus when `None`.
    pub fn set_focus(&mut self, index: Option<usize>) {
        let count = self.action_count();
        self.focused_index = index.filter(|&i| i < count);
    }

    /// Returns the action id of the currently focused item, if any.
    #[must_use]
    pub fn choose_focused(&mut self) -> Option<String> {
        let id = self.focused_action()?.id.to_owned();
        self.open = false;
        Some(id)
    }

    /// Dismisses the menu and clears focus.
    pub fn dismiss(&mut self) {
        self.open = false;
        self.focused_index = None;
    }

    /// Moves focus using `direction` (`ArrowDown`/`ArrowUp`/`Home`/`End`) with wrap-around.
    pub fn handle_nav_key(&mut self, direction: NavDirection) -> MenuKeyAction {
        let count = self.action_count();
        match navigate_index(self.focused_index, count, direction) {
            Some(next) => {
                self.focused_index = Some(next);
                MenuKeyAction::Focus(next)
            }
            None => MenuKeyAction::None,
        }
    }

    /// Focuses the next item whose text begins with `ch` (case-insensitive, excluding `' '`),
    /// wrapping from after the current focus back around through the current focus.
    pub fn handle_typeahead(&mut self, ch: char) -> MenuKeyAction {
        if ch == ' ' || ch.is_control() {
            return MenuKeyAction::None;
        }
        let texts: Vec<String> = self
            .action_items()
            .map(|item| {
                if item.label.is_empty() {
                    item.hint.unwrap_or("").to_owned()
                } else {
                    item.label.to_owned()
                }
            })
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        match find_typeahead_match(&refs, self.focused_index, ch) {
            Some(next) => {
                self.focused_index = Some(next);
                MenuKeyAction::Focus(next)
            }
            None => MenuKeyAction::None,
        }
    }

    /// Processes a single named key (matching `menu.js`'s `document.onkeydown` handler).
    ///
    /// Recognized navigation keys: `"Escape"`, `"ArrowDown"`, `"ArrowUp"`, `"Home"`, `"End"`,
    /// `"Enter"`, and `" "`. Any other single non-space printable character runs type-ahead.
    pub fn handle_key_str(&mut self, key: &str) -> MenuKeyAction {
        match key {
            "Escape" => {
                self.dismiss();
                MenuKeyAction::Dismiss
            }
            "ArrowDown" => self.handle_nav_key(NavDirection::Next),
            "ArrowUp" => self.handle_nav_key(NavDirection::Prev),
            "Home" => self.handle_nav_key(NavDirection::Home),
            "End" => self.handle_nav_key(NavDirection::End),
            "Enter" | " " => match self.choose_focused() {
                Some(id) => MenuKeyAction::Activate(id),
                None => MenuKeyAction::None,
            },
            s => {
                let mut chars = s.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    self.handle_typeahead(ch)
                } else {
                    MenuKeyAction::None
                }
            }
        }
    }

    /// Estimates the outer menu height in logical pixels before the first layout pass.
    #[must_use]
    pub fn estimated_height(&self) -> u32 {
        estimate_menu_height(&self.items)
    }

    /// Records a measured menu height and returns `Some(ceil_px)` when it differs from the
    /// last reported value.
    pub fn record_measured_height(&mut self, height: f32) -> Option<u32> {
        if !height.is_finite() || height <= 0.0 {
            return None;
        }
        let rounded = height.ceil() as u32;
        if self.last_reported_height == Some(rounded) {
            None
        } else {
            self.last_reported_height = Some(rounded);
            Some(rounded)
        }
    }
}

/// Computes the next focused index matching `opensky/app/menu.js` wrap-around semantics.
///
/// - `Next` (`ArrowDown`): `(now + 1) % count`, or `0` when nothing is focused.
/// - `Prev` (`ArrowUp`): `count - 1` when nothing is focused or at `0`, otherwise `now - 1`.
/// - `Home`: `0`.
/// - `End`: `count - 1`.
#[must_use]
pub fn navigate_index(
    current: Option<usize>,
    count: usize,
    direction: NavDirection,
) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let idx = match direction {
        NavDirection::Next => match current {
            Some(now) if now < count => (now + 1) % count,
            _ => 0,
        },
        NavDirection::Prev => match current {
            Some(now) if now > 0 && now < count => now - 1,
            _ => count - 1,
        },
        NavDirection::Home => 0,
        NavDirection::End => count - 1,
    };
    Some(idx)
}

/// Finds the next item index starting with `ch` (case-insensitive), searching strictly after
/// `current` and wrapping around through `current`.
#[must_use]
pub fn find_typeahead_match(labels: &[&str], current: Option<usize>, ch: char) -> Option<usize> {
    if labels.is_empty() || ch == ' ' || ch.is_control() {
        return None;
    }
    let needle = ch.to_lowercase().collect::<String>();
    let start = match current {
        Some(now) if now < labels.len() => now + 1,
        _ => 0,
    };
    let len = labels.len();
    for offset in 0..len {
        let idx = (start + offset) % len;
        if labels[idx].to_lowercase().starts_with(&needle) {
            return Some(idx);
        }
    }
    None
}

/// Estimates the outer height of a rendered `#menu` container in logical pixels.
#[must_use]
pub fn estimate_menu_height(items: &[MenuEntry]) -> u32 {
    let header_height = MENU_HEADER_PAD_TOP + 36.0 + MENU_HEADER_PAD_BOTTOM;
    let body_height: f32 = items
        .iter()
        .map(|entry| match entry {
            MenuEntry::Separator => MENU_DIVIDER_MARGIN_Y * 2.0 + 1.0,
            MenuEntry::Action { fix: true, .. } => MENU_ITEM_HEIGHT + MENU_FIX_MARGIN_BOTTOM,
            MenuEntry::Action { fix: false, .. } => MENU_ITEM_HEIGHT,
        })
        .sum();
    // 2 px accounts for the 1 px top/bottom container border stroke.
    (MENU_PADDING * 2.0 + header_height + body_height + 2.0).ceil() as u32
}

/// Clamps a floating popup menu top-left origin so it stays `margin` pixels inside `viewport`.
#[must_use]
pub fn clamp_menu_origin(pos: Pos2, size: Vec2, viewport: Rect, margin: f32) -> Pos2 {
    let min_x = viewport.left() + margin;
    let max_x = (viewport.right() - margin - size.x).max(min_x);
    let min_y = viewport.top() + margin;
    let max_y = (viewport.bottom() - margin - size.y).max(min_y);
    Pos2::new(pos.x.clamp(min_x, max_x), pos.y.clamp(min_y, max_y))
}

/// Renders the OpenSky-style popup menu inside the given `Ui` container.
///
/// Handles keyboard navigation (`Escape`, `ArrowUp`, `ArrowDown`, `Home`, `End`, `Enter`,
/// `Space`, and single-letter type-ahead), pointer clicks, `.fix` amber styling, shortcut
/// hints, and height change reporting via [`MenuEvent::Resize`].
pub fn show_menu(ui: &mut Ui, state: &mut MenuState, config: &MenuConfig) -> MenuRenderOutput {
    let tokens = MenuTokens::resolve(config.dark, state.platform, config.reduced_transparency);
    let mut events = Vec::new();
    let mut chosen_id = None;
    let mut dismissed = false;

    process_egui_keyboard_events(ui.ctx(), state, &mut events, &mut chosen_id, &mut dismissed);

    let outer_width = config.width.max(160.0);
    let border_width = 1.0;
    let inner_width = (outer_width - MENU_PADDING * 2.0 - border_width * 2.0).max(120.0);

    let frame = egui::Frame::new()
        .fill(tokens.surface_fill)
        .stroke(Stroke::new(border_width, tokens.border))
        .corner_radius(CornerRadius::same(tokens.radii.tile.round() as u8))
        .inner_margin(Margin::same(MENU_PADDING.round() as i8))
        .shadow(tokens.shadow);

    let pointer_moved = ui.input(|i| i.pointer.delta() != Vec2::ZERO);

    let frame_resp = frame.show(ui, |ui| {
        ui.set_width(inner_width);
        ui.spacing_mut().item_spacing = Vec2::ZERO;

        render_header(ui, &config.app_name, &state.state_text, state.kind, &tokens);

        let mut action_index = 0usize;
        for entry in &state.items {
            match entry {
                MenuEntry::Separator => render_divider(ui, &tokens),
                MenuEntry::Action {
                    id,
                    label,
                    hint,
                    fix,
                } => {
                    let is_focused = state.focused_index == Some(action_index);
                    let row =
                        render_menu_item(ui, label, hint.as_deref(), *fix, is_focused, &tokens);
                    if row.hovered() && pointer_moved {
                        state.focused_index = Some(action_index);
                    }
                    if row.clicked() && chosen_id.is_none() && !dismissed {
                        chosen_id = Some(id.clone());
                        events.push(MenuEvent::Choose(id.clone()));
                    }
                    if *fix {
                        ui.add_space(MENU_FIX_MARGIN_BOTTOM);
                    }
                    action_index += 1;
                }
            }
        }
    });

    if chosen_id.is_some() {
        state.open = false;
    }

    let menu_rect = frame_resp.response.rect;
    state.menu_rect = Some(menu_rect);

    let measured_height = menu_rect.height().ceil().max(1.0) as u32;
    if let Some(reported) = state.record_measured_height(menu_rect.height()) {
        events.push(MenuEvent::Resize(reported));
    }

    MenuRenderOutput {
        events,
        menu_rect,
        measured_height,
        focused_index: state.focused_index,
        chosen_id,
        dismissed,
    }
}

/// Renders the menu inside a floating foreground `egui::Area` anchored at `desired_pos`,
/// clamping it [`MENU_SCREEN_EDGE_MARGIN`] pixels inside the viewport.
///
/// Returns `None` when `state.open` is `false`.
pub fn show_menu_at(
    ctx: &egui::Context,
    desired_pos: Pos2,
    state: &mut MenuState,
    config: &MenuConfig,
) -> Option<MenuRenderOutput> {
    if !state.open {
        state.menu_rect = None;
        return None;
    }

    let est_size = Vec2::new(config.width, state.estimated_height() as f32);
    let clamped = clamp_menu_origin(
        desired_pos,
        est_size,
        ctx.content_rect(),
        MENU_SCREEN_EDGE_MARGIN,
    );

    let mut output = egui::Area::new(Id::new(&config.id_salt))
        .fixed_pos(clamped)
        .movable(false)
        .fade_in(false)
        .order(Order::Foreground)
        .show(ctx, |ui| show_menu(ui, state, config))
        .inner;

    if config.dismiss_on_outside_click
        && state.open
        && !output.dismissed
        && output.chosen_id.is_none()
    {
        let clicked_outside = ctx.input(|i| {
            i.pointer.any_pressed()
                && i.pointer
                    .interact_pos()
                    .is_some_and(|pos| !output.menu_rect.contains(pos))
        });
        if clicked_outside {
            state.dismiss();
            output.dismissed = true;
            output.focused_index = None;
            output.events.push(MenuEvent::Dismiss);
        }
    }

    Some(output)
}

fn process_egui_keyboard_events(
    ctx: &egui::Context,
    state: &mut MenuState,
    events: &mut Vec<MenuEvent>,
    chosen_id: &mut Option<String>,
    dismissed: &mut bool,
) {
    let raw_events: Vec<Event> = ctx.input(|i| i.events.clone());
    for event in raw_events {
        if *dismissed || chosen_id.is_some() {
            break;
        }
        match event {
            Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } => {
                // Ignore modified chords (Ctrl/Cmd/Alt shortcuts belong to the host).
                if modifiers.command || modifiers.ctrl || modifiers.alt {
                    continue;
                }
                let action = match key {
                    Key::Escape => state.handle_key_str("Escape"),
                    Key::ArrowDown => state.handle_key_str("ArrowDown"),
                    Key::ArrowUp => state.handle_key_str("ArrowUp"),
                    Key::Home => state.handle_key_str("Home"),
                    Key::End => state.handle_key_str("End"),
                    Key::Enter => state.handle_key_str("Enter"),
                    Key::Space => state.handle_key_str(" "),
                    _ => MenuKeyAction::None,
                };
                match action {
                    MenuKeyAction::Dismiss => {
                        *dismissed = true;
                        events.push(MenuEvent::Dismiss);
                    }
                    MenuKeyAction::Activate(id) => {
                        *chosen_id = Some(id.clone());
                        events.push(MenuEvent::Choose(id));
                    }
                    MenuKeyAction::Focus(_) | MenuKeyAction::None => {}
                }
            }
            Event::Text(text) => {
                // Handle single printable non-space characters for type-ahead matching.
                let mut chars = text.chars();
                if let (Some(ch), None) = (chars.next(), chars.next()) {
                    state.handle_typeahead(ch);
                }
            }
            _ => {}
        }
    }
}

fn render_header(
    ui: &mut Ui,
    app_name: &str,
    state_text: &str,
    kind: PresenceStatusKind,
    tokens: &MenuTokens,
) {
    let width = ui.available_width().max(120.0);
    let height = MENU_HEADER_PAD_TOP + 36.0 + MENU_HEADER_PAD_BOTTOM;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    response.widget_info(|| {
        WidgetInfo::labeled(
            WidgetType::Label,
            ui.is_enabled(),
            format!("{app_name}, {state_text}"),
        )
    });

    let content_left = rect.left() + MENU_HEADER_PAD_X;
    let content_top = rect.top() + MENU_HEADER_PAD_TOP;
    let content_height = height - MENU_HEADER_PAD_TOP - MENU_HEADER_PAD_BOTTOM;
    let center_y = content_top + content_height * 0.5;

    // App icon (32x32 vector mark, rounded by platform control radius).
    let icon_rect = Rect::from_center_size(
        Pos2::new(content_left + MENU_ICON_SIZE * 0.5, center_y),
        Vec2::splat(MENU_ICON_SIZE),
    );
    paint_app_icon(ui.painter(), icon_rect, tokens);

    // Title and live status line.
    let text_left = icon_rect.right() + MENU_HEADER_GAP;
    let text_max_w = (rect.right() - MENU_HEADER_PAD_X - text_left).max(40.0);

    paint_singleline_text(
        ui,
        Pos2::new(text_left, center_y - 8.5),
        text_max_w,
        app_name,
        font_semibold(14.0),
        tokens.text,
    );

    let dot_radius = MENU_STATUS_DOT_SIZE * 0.5;
    let dot_center = Pos2::new(text_left + dot_radius, center_y + 9.0);
    ui.painter()
        .circle_filled(dot_center, dot_radius, tokens.status_dot_color(kind));

    let status_left = dot_center.x + dot_radius + MENU_HEADER_STATUS_GAP;
    let status_max_w = (rect.right() - MENU_HEADER_PAD_X - status_left).max(24.0);
    paint_singleline_text(
        ui,
        Pos2::new(status_left, center_y + 9.0),
        status_max_w,
        state_text,
        font_body(13.0),
        tokens.text_secondary,
    );
}

fn render_divider(ui: &mut Ui, tokens: &MenuTokens) {
    let width = ui.available_width().max(40.0);
    let height = MENU_DIVIDER_MARGIN_Y * 2.0 + 1.0;
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let y = rect.center().y;
    let left = rect.left() + MENU_DIVIDER_MARGIN_X;
    let right = (rect.right() - MENU_DIVIDER_MARGIN_X).max(left);
    ui.painter()
        .hline(left..=right, y, Stroke::new(1.0, tokens.divider));
}

fn render_menu_item(
    ui: &mut Ui,
    label: &str,
    hint: Option<&str>,
    fix: bool,
    is_focused: bool,
    tokens: &MenuTokens,
) -> egui::Response {
    let width = ui.available_width().max(80.0);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, MENU_ITEM_HEIGHT), Sense::click());
    let a11y_label = match hint.filter(|h| !h.is_empty()) {
        Some(h) => format!("{label} ({h})"),
        None => label.to_owned(),
    };
    response.widget_info(|| {
        WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), a11y_label.clone())
    });
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    let active = response.hovered() || is_focused || response.has_focus();
    let (bg, fg, hint_fg) = if active {
        (tokens.accent, tokens.accent_ink, tokens.accent_ink)
    } else if fix {
        (tokens.fix_fill, tokens.warn, tokens.warn)
    } else {
        (Color32::TRANSPARENT, tokens.text, tokens.hint_text)
    };

    if bg != Color32::TRANSPARENT {
        ui.painter().rect(
            rect,
            tokens.radii.control,
            bg,
            Stroke::NONE,
            StrokeKind::Inside,
        );
    }

    let text_left = rect.left() + MENU_ITEM_PAD_X;
    let mut text_right = rect.right() - MENU_ITEM_PAD_X;

    if let Some(hint_str) = hint.filter(|h| !h.is_empty()) {
        let hint_font = font_body(13.0);
        let hint_galley = ui
            .painter()
            .layout_no_wrap(hint_str.to_owned(), hint_font, hint_fg);
        let hint_size = hint_galley.size();
        let hint_pos = Pos2::new(
            text_right - hint_size.x,
            rect.center().y - hint_size.y * 0.5,
        );
        ui.painter().galley(hint_pos, hint_galley, hint_fg);
        text_right -= hint_size.x + MENU_ROW_MIN_HINT_GAP;
    }

    let label_max_w = (text_right - text_left).max(24.0);
    paint_singleline_text(
        ui,
        Pos2::new(text_left, rect.center().y),
        label_max_w,
        label,
        if fix {
            font_semibold(14.0)
        } else {
            font_body(14.0)
        },
        fg,
    );

    response
}

fn paint_app_icon(painter: &egui::Painter, rect: Rect, tokens: &MenuTokens) {
    // Rounded Strike Orange emblem badge with a crisp stylized wing/chevron mark.
    painter.rect(
        rect,
        tokens.radii.control,
        tokens.accent,
        Stroke::new(1.0, Color32::from_white_alpha(36)),
        StrokeKind::Inside,
    );
    let c = rect.center();
    let s = Stroke::new(2.2, tokens.accent_ink);
    let apex = Pos2::new(c.x, c.y - 6.0);
    let left = Pos2::new(c.x - 6.5, c.y + 3.5);
    let right = Pos2::new(c.x + 6.5, c.y + 3.5);
    painter.line_segment([left, apex], s);
    painter.line_segment([apex, right], s);
    painter.circle_filled(Pos2::new(c.x, c.y + 5.5), 1.8, tokens.accent_ink);
}

fn paint_singleline_text(
    ui: &Ui,
    left_center: Pos2,
    max_width: f32,
    text: &str,
    font: FontId,
    color: Color32,
) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap.max_width = max_width.max(12.0);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    let galley = ui.painter().layout_job(job);
    ui.painter().galley(
        Pos2::new(left_center.x, left_center.y - galley.size().y * 0.5),
        galley,
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_presence::{
        FixAction, PresenceLabels, PresenceStateSnapshot, entries as build_entries,
    };
    use crate::theme::apply_studio_visuals;

    fn sample_payload(platform: PresencePlatform) -> MenuPopupPayload {
        let snapshot = PresenceStateSnapshot {
            busy: false,
            listening: Some(false),
            fix: Some(FixAction::new("fix-mic", "Fix microphone access")),
            keys: vec!["Ctrl".to_owned(), "Shift".to_owned(), "Space".to_owned()],
            updates: true,
            update_ready: false,
            settings: true,
            status_text: "Ready".to_owned(),
            status_kind: PresenceStatusKind::Ready,
        };
        let labels = PresenceLabels::for_app_name("SkyStrike");
        MenuPopupPayload {
            platform,
            state_text: snapshot.status_text.clone(),
            kind: snapshot.status_kind,
            items: build_entries(&snapshot, platform, &labels),
        }
    }

    fn key_event(key: Key) -> Event {
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }
    }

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
    fn platform_corner_radii_match_opensky_tokens() {
        let mac = MenuCornerRadii::for_platform(PresencePlatform::MacOs);
        assert_eq!(mac.tile, 14.0);
        assert_eq!(mac.control, 10.0);
        assert!(platform_uses_rounded_corners(PresencePlatform::MacOs));

        for non_mac in [PresencePlatform::Windows, PresencePlatform::Linux] {
            let radii = MenuCornerRadii::for_platform(non_mac);
            assert_eq!(radii.tile, 8.0);
            assert_eq!(radii.control, 6.0);
            assert!(!platform_uses_rounded_corners(non_mac));
        }
    }

    #[test]
    fn tokens_meet_wcag_aa_contrast_in_both_themes() {
        for dark in [true, false] {
            let t = MenuTokens::resolve(dark, PresencePlatform::Windows, true);
            assert!(contrast(t.text, t.surface_fill) >= 4.5);
            assert!(contrast(t.text_secondary, t.surface_fill) >= 4.5);
            assert!(contrast(t.hint_text, t.surface_fill) >= 4.5);
            assert!(contrast(t.accent_ink, t.accent) >= 4.5);
            assert!(contrast(t.warn, t.fix_fill) >= 4.5);
            assert!(
                contrast(
                    t.status_dot_color(PresenceStatusKind::Ready),
                    t.surface_fill
                ) >= 3.0
            );
            assert!(contrast(t.status_dot_color(PresenceStatusKind::Busy), t.surface_fill) >= 3.0);
            assert!(contrast(t.status_dot_color(PresenceStatusKind::Warn), t.surface_fill) >= 3.0);
        }
    }

    #[test]
    fn arrow_home_end_navigation_wraps_around_ignoring_separators() {
        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::Windows));
        let count = state.action_count();
        assert_eq!(count, 6); // fix, show, listen, settings, updates, quit

        // ArrowDown from unfocused goes to 0.
        assert_eq!(state.handle_key_str("ArrowDown"), MenuKeyAction::Focus(0));
        assert_eq!(state.handle_key_str("ArrowDown"), MenuKeyAction::Focus(1));
        assert_eq!(state.handle_key_str("End"), MenuKeyAction::Focus(5));
        // ArrowDown from End wraps to 0.
        assert_eq!(state.handle_key_str("ArrowDown"), MenuKeyAction::Focus(0));
        // ArrowUp from 0 wraps to last.
        assert_eq!(state.handle_key_str("ArrowUp"), MenuKeyAction::Focus(5));
        assert_eq!(state.handle_key_str("Home"), MenuKeyAction::Focus(0));

        // Fresh ArrowUp from unfocused goes to last.
        state.set_focus(None);
        assert_eq!(state.handle_key_str("ArrowUp"), MenuKeyAction::Focus(5));

        // Empty menu never panics or focuses anything.
        let mut empty = MenuState::new(PresencePlatform::Linux);
        assert_eq!(empty.handle_key_str("ArrowDown"), MenuKeyAction::None);
        assert_eq!(empty.handle_key_str("ArrowUp"), MenuKeyAction::None);
        assert_eq!(empty.handle_key_str("Home"), MenuKeyAction::None);
        assert_eq!(empty.handle_key_str("End"), MenuKeyAction::None);
    }

    #[test]
    fn typeahead_cycles_matching_items_and_ignores_space() {
        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::Windows));
        // Labels: [Fix microphone access, Ask SkyStrike, Start listening, Settings…, Check for updates, Quit SkyStrike]
        assert_eq!(state.handle_key_str("s"), MenuKeyAction::Focus(2)); // Start listening
        assert_eq!(state.handle_key_str("s"), MenuKeyAction::Focus(3)); // Settings…
        // Wrap back to first 'S' item.
        assert_eq!(state.handle_key_str("S"), MenuKeyAction::Focus(2));
        // Case-insensitive match on 'q'.
        assert_eq!(state.handle_key_str("q"), MenuKeyAction::Focus(5));
        // No match leaves focus unchanged.
        assert_eq!(state.handle_key_str("z"), MenuKeyAction::None);
        assert_eq!(state.focused_index, Some(5));
        // Space activates the focused item rather than running type-ahead.
        assert_eq!(
            state.handle_key_str(" "),
            MenuKeyAction::Activate("quit".to_owned())
        );
        assert!(!state.open);
    }

    #[test]
    fn escape_dismisses_and_enter_activates_focused_item() {
        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::MacOs));
        assert_eq!(state.handle_key_str("Enter"), MenuKeyAction::None);
        assert!(state.open);

        state.set_focus(Some(1));
        assert_eq!(
            state.handle_key_str("Enter"),
            MenuKeyAction::Activate("show".to_owned())
        );
        assert!(!state.open);

        state.apply_payload(sample_payload(PresencePlatform::MacOs));
        assert!(state.open);
        assert_eq!(state.focused_index, None);
        assert_eq!(state.handle_key_str("Escape"), MenuKeyAction::Dismiss);
        assert!(!state.open);
    }

    #[test]
    fn clamp_menu_origin_keeps_ten_px_margin() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let size = Vec2::new(250.0, 220.0);

        assert_eq!(
            clamp_menu_origin(Pos2::new(-20.0, -10.0), size, viewport, 10.0),
            Pos2::new(10.0, 10.0)
        );
        assert_eq!(
            clamp_menu_origin(Pos2::new(790.0, 590.0), size, viewport, 10.0),
            Pos2::new(540.0, 370.0)
        );
        assert_eq!(
            clamp_menu_origin(Pos2::new(200.0, 150.0), size, viewport, 10.0),
            Pos2::new(200.0, 150.0)
        );
    }

    #[test]
    fn height_reporting_deduplicates_identical_measurements() {
        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::Windows));
        assert_eq!(state.record_measured_height(f32::NAN), None);
        assert_eq!(state.record_measured_height(0.0), None);
        assert_eq!(state.record_measured_height(240.2), Some(241));
        assert_eq!(state.record_measured_height(240.9), None);
        assert_eq!(state.record_measured_height(242.0), Some(242));

        // Applying a new payload clears last_reported_height so it reports again.
        state.apply_payload(sample_payload(PresencePlatform::Windows));
        assert_eq!(state.record_measured_height(242.0), Some(242));
    }

    #[test]
    fn headless_egui_renders_and_handles_keyboard_flow() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::Windows));
        let config = MenuConfig::popup();

        // Pass 1: initial render reports measured height.
        let mut first_out = None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            first_out = Some(show_menu(ui, &mut state, &config));
        });
        out.textures_delta.clear();
        let first = first_out.expect("render output");
        assert!(first.measured_height > 0);
        assert_eq!(first.events, vec![MenuEvent::Resize(first.measured_height)]);
        assert!((first.menu_rect.width() - POPUP_MENU_WIDTH).abs() < 2.0);

        // Pass 2: ArrowDown focuses first row and does not duplicate Resize event.
        let mut nav_input = egui::RawInput::default();
        nav_input.events.push(key_event(Key::ArrowDown));
        let mut second_out = None;
        let mut out = ctx.run_ui(nav_input, |ui| {
            second_out = Some(show_menu(ui, &mut state, &config));
        });
        out.textures_delta.clear();
        let second = second_out.expect("render output");
        assert_eq!(second.focused_index, Some(0));
        assert!(second.events.is_empty());

        // Pass 3: type-ahead "q" moves to Quit, then Enter activates it.
        let mut act_input = egui::RawInput::default();
        act_input.events.push(Event::Text("q".to_owned()));
        act_input.events.push(key_event(Key::Enter));
        let mut third_out = None;
        let mut out = ctx.run_ui(act_input, |ui| {
            third_out = Some(show_menu(ui, &mut state, &config));
        });
        out.textures_delta.clear();
        let third = third_out.expect("render output");
        assert_eq!(third.chosen_id.as_deref(), Some("quit"));
        assert_eq!(third.events, vec![MenuEvent::Choose("quit".to_owned())]);
        assert!(!state.open);
    }

    #[test]
    fn headless_floating_area_dismisses_on_escape_and_outside_click() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = MenuState::from_payload(sample_payload(PresencePlatform::MacOs));
        let config = MenuConfig::dock();

        let open_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(open_input, |ui| {
            let rendered = show_menu_at(ui.ctx(), Pos2::new(600.0, 460.0), &mut state, &config)
                .expect("menu should be open");
            assert!(rendered.menu_rect.right() <= 630.5);
            assert!(rendered.menu_rect.bottom() <= 470.5);
        });
        out.textures_delta.clear();

        // Escape closes floating menu.
        let esc_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
            events: vec![key_event(Key::Escape)],
            ..Default::default()
        };
        let mut dismissed_seen = false;
        let mut out = ctx.run_ui(esc_input, |ui| {
            let rendered = show_menu_at(ui.ctx(), Pos2::new(100.0, 100.0), &mut state, &config)
                .expect("renders dismissal frame");
            dismissed_seen = rendered.dismissed;
            assert!(rendered.events.contains(&MenuEvent::Dismiss));
        });
        out.textures_delta.clear();
        assert!(dismissed_seen);
        assert!(!state.open);

        // Re-open and test outside pointer click dismissal.
        state.apply_payload(sample_payload(PresencePlatform::MacOs));
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
                ..Default::default()
            },
            |ui| {
                let _ = show_menu_at(ui.ctx(), Pos2::new(20.0, 20.0), &mut state, &config);
            },
        );
        out.textures_delta.clear();

        let mut outside_click = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
            ..Default::default()
        };
        outside_click.events.push(Event::PointerButton {
            pos: Pos2::new(500.0, 400.0),
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out = ctx.run_ui(outside_click, |ui| {
            let rendered = show_menu_at(ui.ctx(), Pos2::new(20.0, 20.0), &mut state, &config)
                .expect("renders outside-click frame");
            assert!(rendered.dismissed);
        });
        out.textures_delta.clear();
        assert!(!state.open);
        assert!(show_menu_at(&ctx, Pos2::new(20.0, 20.0), &mut state, &config).is_none());
    }
}
