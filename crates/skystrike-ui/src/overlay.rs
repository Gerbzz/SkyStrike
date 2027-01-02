//! Win32 virtual-desktop `tiny-skia` layered HUD overlay (`UpdateLayeredWindowIndirect`) with
//! dirty vertical-band rasterization, `WDA_EXCLUDEFROMCAPTURE` self-exclusion readback,
//! clickable Stop floating pill + non-clickable (`HTTRANSPARENT`) physical-`F8` confirmation
//! indicator (`WM_NCHITTEST` `HTCLIENT` vs `HTTRANSPARENT`), and `show numbers` UIA badge
//! rendering aligned to `SM_XVIRTUALSCREEN`/`SM_YVIRTUALSCREEN`.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::Instant;

use parking_lot::Mutex;
use skystrike_core::numbers::{BadgeTarget, NumberBadge};
use skystrike_core::region_guard::ScreenRect;
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform};

#[cfg(any(not(windows), feature = "portable-backend"))]
#[cfg_attr(not(windows), allow(unused_imports))]
use crate::portable_backend as skystrike_win;
#[cfg(all(windows, not(feature = "portable-backend")))]
use ::skystrike_win;

use crate::buddy::{BuddyMode, BuddyState, CursorStyle, render_buddy};
use crate::draw_layer::{
    TimedAnnotation, draw_vector_text, measure_vector_text, paint_scaled, render_timed_annotations,
    scale_alpha,
};
use crate::overlay_guard::PriorStop;
use skystrike_core::i18n::{UiMsgKey as Pill, translate};
fn localized(key: Pill) -> &'static str {
    translate(crate::text_measure::locale(), key)
}
fn stop_label() -> String {
    format!("{} Esc×2", localized(Pill::PillStop))
}
fn fit_label(text: &str, space: f32, size: f32) -> f32 {
    (size * space / measure_vector_text(text, size).max(1.)).clamp(7., size)
}
use crate::spotify_theme::overlay_tokens;
use crate::theme::companion;

/// Hold duration before an inactive top-of-monitor caption banner starts fading out (`6.5 s`).
pub const CAPTION_BANNER_HOLD_S: f64 = 6.5;
/// Soft fade-out duration at the end of an inactive caption banner's lifetime (`0.5 s`).
pub const CAPTION_BANNER_FADE_S: f64 = 0.5;
/// Total lifetime of an inactive caption banner before it fades cleanly away (`7.0 s`).
pub const CAPTION_BANNER_LIFETIME_S: f64 = CAPTION_BANNER_HOLD_S + CAPTION_BANNER_FADE_S;

/// Always-on-top translucent dark-glass live caption & reply pill rendered near the top center of
/// the primary monitor. Strictly click-through (`HTTRANSPARENT`), `WS_EX_TOPMOST | WS_EX_NOACTIVATE`,
/// and `WDA_EXCLUDEFROMCAPTURE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayCaptionBanner {
    pub header: String,
    pub text: String,
    pub queue_count: usize,
    pub active: bool,
}

/// Computes the display opacity `0.0..=1.0` for `banner` at `age_s` seconds after its last update:
/// stays crisp (`1.0`) while `active == true`, holds for [`CAPTION_BANNER_HOLD_S`] (`6.5 s`) once
/// `active == false`, then smoothly fades to `0.0` by [`CAPTION_BANNER_LIFETIME_S`] (`7.0 s`).
pub fn caption_banner_opacity(banner: &OverlayCaptionBanner, age_s: f64) -> f32 {
    if banner.header.trim().is_empty() && banner.text.trim().is_empty() && banner.queue_count == 0 {
        return 0.0;
    }
    if banner.active || age_s <= CAPTION_BANNER_HOLD_S {
        return 1.0;
    }
    if age_s >= CAPTION_BANNER_LIFETIME_S {
        return 0.0;
    }
    let remaining = CAPTION_BANNER_LIFETIME_S - age_s;
    (remaining / CAPTION_BANNER_FADE_S).clamp(0.0, 1.0) as f32
}

/// Visual shape rendered onto the layered ink overlay.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayShape {
    Box {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
    },
    Ellipse {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
    },
    Arrow {
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
    },
    Step {
        x: f32,
        y: f32,
        label: String,
    },
}

/// Overlay vector annotation with RGBA8 color and stroke thickness.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayAnnotation {
    pub id: String,
    pub shape: OverlayShape,
    pub color: [u8; 4],
    pub stroke_width: f32,
    pub label: Option<String>,
}

impl OverlayAnnotation {
    /// Creates an annotation using PWDS Strike Orange (`#f97316`).
    pub fn strike_box(id: impl Into<String>, x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Box {
                x,
                y,
                width,
                height,
            },
            color: [0xf9, 0x73, 0x16, 0xe8],
            stroke_width: 2.5,
            label: None,
        }
    }

    pub fn strike_arrow(
        id: impl Into<String>,
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
    ) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Arrow {
                from_x,
                from_y,
                to_x,
                to_y,
            },
            color: [0xf9, 0x73, 0x16, 0xf2],
            stroke_width: 3.0,
            label: None,
        }
    }

    pub fn strike_circle(id: impl Into<String>, cx: f32, cy: f32, radius: f32) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Circle { cx, cy, radius },
            color: [0xf9, 0x73, 0x16, 0xf2],
            stroke_width: 2.5,
            label: None,
        }
    }

    pub fn strike_ellipse(id: impl Into<String>, cx: f32, cy: f32, rx: f32, ry: f32) -> Self {
        Self {
            id: id.into(),
            shape: OverlayShape::Ellipse { cx, cy, rx, ry },
            color: [0xf9, 0x73, 0x16, 0xf2],
            stroke_width: 3.0,
            label: None,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Hit-test results and actions emitted by clickable overlay controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverlayAction {
    None,
    DragBar,
    DialogueNextPage,
    TopBarMoved(i32, i32),
    TopBarReset,
    ToggleTalkClicked,
    StopClicked,
    ConfirmClicked,
    /// A hit alone never submits a turn.
    BadgeHit(usize),
    /// The same displayed target received both down and up.
    BadgeClicked(BadgeTarget),
}

#[cfg(any(windows, test))]
fn cancel_stale_press(pressed: &mut Option<BadgeTarget>, targets: &[BadgeTarget]) -> bool {
    pressed
        .take_if(|target| !targets.contains(target))
        .is_some()
}

#[cfg(any(windows, test))]
fn handle_overlay_button(
    pressed: &mut Option<BadgeTarget>,
    down: bool,
    hit: OverlayAction,
    targets: &[BadgeTarget],
) -> OverlayAction {
    let previous = pressed.take();
    let OverlayAction::BadgeHit(index) = hit else {
        // The Stop pill must remain immediate.
        return if down { hit } else { OverlayAction::None };
    };
    let target = targets.iter().find(|target| target.badge.index == index);
    if down {
        *pressed = target.cloned();
    } else if let Some(previous) = previous
        && Some(&previous) == target
    {
        return OverlayAction::BadgeClicked(previous);
    }
    OverlayAction::None
}

/// Axis-aligned rectangle in overlay-local coordinates for hit-testing clickable regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl HitRect {
    pub fn contains(self, x: i32, y: i32) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }

    pub fn offset(self, dx: i32, dy: i32) -> Self {
        Self {
            left: self.left + dx,
            top: self.top + dy,
            right: self.right + dx,
            bottom: self.bottom + dy,
        }
    }

    #[cfg(windows)]
    fn translated(self, x: i32, y: i32) -> Self {
        self.offset(x, y)
    }

    #[cfg(any(windows, test))]
    fn obscured_by(self, visible: bool, cloaked: bool, bounds: Option<Self>) -> bool {
        // Unknown bounds on a visible window cannot prove clear presentation.
        visible
            && !cloaked
            && bounds.is_none_or(|other| {
                self.left.max(other.left) < self.right.min(other.right)
                    && self.top.max(other.top) < self.bottom.min(other.bottom)
            })
    }
}

/// Queries the primary monitor origin `(0, 0)` and dimensions (`SM_CXSCREEN`, `SM_CYSCREEN`).
pub fn primary_monitor_bounds() -> (i32, i32, u32, u32) {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
        unsafe {
            let w = GetSystemMetrics(SM_CXSCREEN);
            let h = GetSystemMetrics(SM_CYSCREEN);
            if w > 0 && h > 0 {
                return (0, 0, w as u32, h as u32);
            }
        }
    }
    (0, 0, 1920, 1080)
}

/// Resolves the primary monitor rect `(x, y, width, height)` in overlay-local coordinates.
/// When the overlay spans the Windows virtual desktop (including multi-monitor negative origins),
/// anchors cleanly to the primary monitor; in headless custom-sized render tests at `(0, 0)` that
/// fit within the primary monitor, preserves exact canvas bounds `(0, 0, frame_width, frame_height)`.
pub fn primary_monitor_rect_in_frame(
    origin_x: i32,
    origin_y: i32,
    frame_width: u32,
    frame_height: u32,
) -> (f32, f32, f32, f32) {
    let (px, py, pw, ph) = primary_monitor_bounds();
    if pw == 0 || ph == 0 {
        return (0.0, 0.0, frame_width as f32, frame_height as f32);
    }
    let fx0 = i64::from(origin_x);
    let fy0 = i64::from(origin_y);
    let fx1 = fx0 + i64::from(frame_width);
    let fy1 = fy0 + i64::from(frame_height);
    let px0 = i64::from(px);
    let py0 = i64::from(py);
    let px1 = px0 + i64::from(pw);
    let py1 = py0 + i64::from(ph);

    // Full containment: primary monitor sits wholly inside the virtual-desktop overlay frame.
    if fx0 <= px0 && fy0 <= py0 && fx1 >= px1 && fy1 >= py1 {
        return ((px0 - fx0) as f32, (py0 - fy0) as f32, pw as f32, ph as f32);
    }

    // Any single-canvas frame anchored at `(0, 0)` that does not enclose the entire primary
    // monitor cannot be a real multi-monitor virtual desktop (which always contains `[0..pw,
    // 0..ph]`). Preserve exact canvas bounds so headless custom-sized renders and tests match
    // pixel-for-pixel regardless of host display resolution (e.g. 1024x768 CI runners).
    if origin_x == 0 && origin_y == 0 {
        return (0.0, 0.0, frame_width as f32, frame_height as f32);
    }

    // Partial overlap (e.g., dual-monitor negative-origin or multi-monitor test canvas on a
    // differently sized host display): anchor cleanly to the intersected primary-monitor region.
    let ix0 = fx0.max(px0);
    let iy0 = fy0.max(py0);
    let ix1 = fx1.min(px1);
    let iy1 = fy1.min(py1);
    let iw = ix1 - ix0;
    let ih = iy1 - iy0;
    if iw >= 320 && ih >= 200 {
        return ((ix0 - fx0) as f32, (iy0 - fy0) as f32, iw as f32, ih as f32);
    }

    (0.0, 0.0, frame_width as f32, frame_height as f32)
}

/// Queries the Windows virtual-desktop origin and dimensions
/// (`SM_XVIRTUALSCREEN`, `SM_YVIRTUALSCREEN`, `SM_CXVIRTUALSCREEN`, `SM_CYVIRTUALSCREEN`).
pub fn virtual_desktop_bounds() -> (i32, i32, u32, u32) {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
            SM_YVIRTUALSCREEN,
        };
        unsafe {
            let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if w > 0 && h > 0 {
                return (x, y, w as u32, h as u32);
            }
        }
    }
    (0, 0, 1920, 1080)
}

const CONFIRM_PREFIX: &str = "PRESS F8";

fn confirm_width(frame_width: u32) -> i32 {
    ((frame_width as i32 - 32).clamp(236, 760) - 136).max(100)
}

/// Reserve the keyboard hint, separator and padding before fitting drag labels.
pub(crate) fn confirmation_context_capacity(frame_width: u32) -> usize {
    let chars = ((confirm_width(frame_width) - 20) / 7) as usize;
    chars.saturating_sub(CONFIRM_PREFIX.len() + 3)
}

/// An incomplete pill must direct the user to the full banner, never invite
/// approval of a shortened operation or one containing replacement glyphs.
pub fn format_confirm_indicator_label(
    confirmation_context: Option<&str>,
    max_chars: usize,
) -> String {
    let Some(context) = confirmation_context.filter(|s| !s.trim().is_empty()) else {
        return CONFIRM_PREFIX.into();
    };
    const REVIEW: &str = "REVIEW IN SKYSTRIKE";
    if context.chars().count() + CONFIRM_PREFIX.len() + 3 <= max_chars
        && context.chars().all(|c| glyph_rows(c).is_some())
    {
        format!("{CONFIRM_PREFIX} · {context}")
    } else if max_chars >= REVIEW.len() {
        REVIEW.into()
    } else {
        "SEE HUD".into()
    }
}

/// Layout geometry for the floating Stop / physical-F8 indicator pill near the top center of an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PillLayout {
    pub container: HitRect,
    pub stop_button: HitRect,
    pub confirm_button: Option<HitRect>,
}

impl PillLayout {
    pub fn compute(frame_width: u32, show_confirm: bool) -> Option<Self> {
        Self::compute_with_context(frame_width, show_confirm, None)
    }

    pub fn compute_with_context(
        frame_width: u32,
        show_confirm: bool,
        confirmation_context: Option<&str>,
    ) -> Option<Self> {
        if frame_width < 220 {
            return None;
        }
        let total_w = if show_confirm {
            let avail_confirm_w = confirm_width(frame_width);
            let max_chars = ((avail_confirm_w - 20) / 7).max(8) as usize;
            let label = format_confirm_indicator_label(confirmation_context, max_chars);
            let confirm_w = (label.chars().count() as i32 * 7 + 20).clamp(100, avail_confirm_w);
            130 + confirm_w + 6
        } else {
            132
        };
        let left = (frame_width as i32 - total_w) / 2;
        let top = 14;
        let height = 34;
        let container = HitRect {
            left,
            top,
            right: left + total_w,
            bottom: top + height,
        };
        let stop_button = HitRect {
            left: left + 6,
            top: top + 4,
            right: left + 124,
            bottom: top + height - 4,
        };
        let confirm_button = if show_confirm {
            Some(HitRect {
                left: left + 130,
                top: top + 4,
                right: left + total_w - 6,
                bottom: top + height - 4,
            })
        } else {
            None
        };
        Some(Self {
            container,
            stop_button,
            confirm_button,
        })
    }

    /// Anchors the floating control pill cleanly inside `monitor_rect` (`(mon_x, mon_y, mon_w, mon_h)`
    /// in overlay-local coordinates), preventing dual-monitor virtual desktops from splitting the
    /// pill across monitor bezels while preserving exact `(0, 0, width, height)` behavior.
    pub fn compute_in_monitor(
        monitor_rect: (f32, f32, f32, f32),
        show_confirm: bool,
        confirmation_context: Option<&str>,
    ) -> Option<Self> {
        let (mon_x, mon_y, mon_w, _mon_h) = monitor_rect;
        let mw = mon_w.round().max(0.0) as u32;
        let mut pill = Self::compute_with_context(mw, show_confirm, confirmation_context)?;
        let dx = mon_x.round() as i32;
        let dy = mon_y.round() as i32;
        if dx != 0 || dy != 0 {
            pill.container = pill.container.offset(dx, dy);
            pill.stop_button = pill.stop_button.offset(dx, dy);
            pill.confirm_button = pill.confirm_button.map(|r| r.offset(dx, dy));
        }
        Some(pill)
    }

    /// Only the Stop button captures pointer input (`HTCLIENT`); the physical-F8 confirmation
    /// indicator intentionally returns `OverlayAction::None` (`HTTRANSPARENT`) so mouse clicks
    /// pass through and never silently fail.
    pub fn hit_test(self, x: i32, y: i32) -> OverlayAction {
        if self.stop_button.contains(x, y) {
            return OverlayAction::StopClicked;
        }
        OverlayAction::None
    }
}

/// Attached sleek translucent Pokémon-style paged dialogue box rendered directly below (or
/// automatically flipped above when docked near the bottom of a screen) the floating bar.
/// The body stays strictly click-through (`HTTRANSPARENT`); when multi-page, only the compact
/// bottom-right `1/N ▼` button captures clicks (`HTCLIENT -> DialogueNextPage`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReplyDrawerLayout {
    pub rect: HitRect,
    pub lines: Vec<String>,
    pub alpha: f32,
    pub page_index: usize,
    pub total_pages: usize,
    pub page_complete: bool,
    pub next_page_button: Option<HitRect>,
    pub above_bar: bool,
}

/// Layout geometry for the unified always-on-top draggable floating bar (defaulting to
/// `y = mon_y + 14` centered on the primary monitor, or freely dragged anywhere on any monitor),
/// combining a drag grip handle, Talk/Pause + optional Stop/F8 controls, live status dot,
/// phase label, queue badge, inline reply snippet, and Pokémon-style paged dialogue drawer.
#[derive(Debug, Clone, PartialEq)]
pub struct UnifiedTopBarLayout {
    pub container: HitRect,
    pub drag_handle: HitRect,
    pub talk_button: HitRect,
    pub stop_button: Option<HitRect>,
    pub confirm_button: Option<HitRect>,
    pub controls_divider_x: f32,
    pub status_dot_center: (f32, f32),
    pub phase_label: String,
    pub phase_x: f32,
    pub queue_pill: Option<(f32, f32, String)>,
    pub reply_divider_x: Option<f32>,
    pub inline_reply: String,
    pub inline_reply_x: f32,
    pub inline_reply_alpha: f32,
    pub reply_drawer: Option<ReplyDrawerLayout>,
}

impl UnifiedTopBarLayout {
    /// Only the drag grip (`DragBar`), Talk/Pause (`ToggleTalkClicked`), optional Stop
    /// (`StopClicked`), and optional multi-page Pokémon `▼` button (`DialogueNextPage`) capture
    /// pointer input (`HTCLIENT`). The physical-F8 confirmation indicator, status/queue badges,
    /// inline reply text, and dialogue box body strictly return `OverlayAction::None` (`HTTRANSPARENT`).
    pub fn hit_test(&self, x: i32, y: i32) -> OverlayAction {
        if self.drag_handle.contains(x, y) {
            return OverlayAction::DragBar;
        }
        if self.talk_button.contains(x, y) {
            return OverlayAction::ToggleTalkClicked;
        }
        if let Some(stop) = self.stop_button
            && stop.contains(x, y)
        {
            return OverlayAction::StopClicked;
        }
        if let Some(drawer) = &self.reply_drawer
            && let Some(next_btn) = drawer.next_page_button
            && next_btn.contains(x, y)
        {
            return OverlayAction::DialogueNextPage;
        }
        OverlayAction::None
    }
}

const UNIFIED_INLINE_REPLY_MAX_CHARS: usize = 56;
const UNIFIED_DRAWER_MAX_LINES: usize = 3;
const POKEMON_CHARS_PER_SEC: f64 = 72.0;
const POKEMON_PAGE_HOLD_S: f64 = 3.2;

/// Word-wraps the ENTIRE `text` into Pokémon-style dialogue pages of at most `lines_per_page`
/// lines fitting within `max_width` pixels, with ZERO `"..."` ellipsis truncation.
pub fn paginate_vector_text(
    text: &str,
    font_size: f32,
    max_width: f32,
    lines_per_page: usize,
) -> Vec<Vec<String>> {
    let clean = normalize_single_line(text);
    if clean.is_empty() || max_width <= 16.0 || lines_per_page == 0 {
        return Vec::new();
    }
    let mut all_lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in clean.split_whitespace() {
        if current.is_empty() {
            if measure_vector_text(word, font_size) <= max_width {
                current.push_str(word);
            } else {
                // Split extra-long tokens cleanly at character boundaries without ellipsis.
                let mut chunk = String::new();
                for ch in word.chars() {
                    let mut cand = chunk.clone();
                    cand.push(ch);
                    if !chunk.is_empty() && measure_vector_text(&cand, font_size) > max_width {
                        all_lines.push(std::mem::take(&mut chunk));
                    }
                    chunk.push(ch);
                }
                current = chunk;
            }
        } else {
            let candidate = format!("{current} {word}");
            if measure_vector_text(&candidate, font_size) <= max_width {
                current = candidate;
            } else {
                all_lines.push(std::mem::take(&mut current));
                if measure_vector_text(word, font_size) <= max_width {
                    current.push_str(word);
                } else {
                    let mut chunk = String::new();
                    for ch in word.chars() {
                        let mut cand = chunk.clone();
                        cand.push(ch);
                        if !chunk.is_empty() && measure_vector_text(&cand, font_size) > max_width {
                            all_lines.push(std::mem::take(&mut chunk));
                        }
                        chunk.push(ch);
                    }
                    current = chunk;
                }
            }
        }
    }
    if !current.is_empty() {
        all_lines.push(current);
    }
    all_lines
        .chunks(lines_per_page)
        .map(|chunk| chunk.to_vec())
        .collect()
}

fn page_char_count(page: &[String]) -> usize {
    page.iter().map(|l| l.chars().count()).sum()
}

fn page_reveal_seconds(page: &[String]) -> f64 {
    let chars = page_char_count(page).max(1) as f64;
    (chars / POKEMON_CHARS_PER_SEC).clamp(0.45, 2.6)
}

/// A status update may reset the age, but it must never erase and retype
/// the transcript. Keep manual navigation for long replies.
fn resolve_pokemon_dialogue(
    pages: &[Vec<String>],
    age_s: f64,
    manual_page: Option<(usize, f64)>,
) -> (Vec<String>, usize, usize, bool, f64) {
    let total = pages.len();
    if total == 0 {
        return (Vec::new(), 0, 0, true, 0.0);
    }
    let mut elapsed = age_s;
    let mut index = 0;
    let mut extra = 0.;
    for (i, p) in pages.iter().take(total - 1).enumerate() {
        let slot = page_reveal_seconds(p) + POKEMON_PAGE_HOLD_S;
        extra += slot;
        if elapsed >= slot {
            index = i + 1;
        }
        elapsed -= slot;
    }
    if let Some((page, _)) = manual_page {
        index = page % total
    }
    (pages[index].clone(), index, total, true, extra)
}

#[cfg(test)]
#[test]
fn transcript_is_complete_even_when_status_restarts() {
    let pages = vec![vec!["Open the editor and create a shape".to_owned()]];
    for age in [0., 0.02, 0.3, 1., 0.005, 0.4] {
        let (lines, _, _, complete, _) = resolve_pokemon_dialogue(&pages, age, None);
        assert!(complete);
        assert_eq!(lines, pages[0]);
    }
}

fn caption_banner_opacity_with_extra(
    banner: &OverlayCaptionBanner,
    age_s: f64,
    extra_hold_s: f64,
) -> f32 {
    if banner.header.trim().is_empty() && banner.text.trim().is_empty() && banner.queue_count == 0 {
        return 0.0;
    }
    let hold_s = CAPTION_BANNER_HOLD_S + extra_hold_s;
    let lifetime_s = hold_s + CAPTION_BANNER_FADE_S;
    if banner.active || age_s <= hold_s {
        return 1.0;
    }
    if age_s >= lifetime_s {
        return 0.0;
    }
    let remaining = lifetime_s - age_s;
    (remaining / CAPTION_BANNER_FADE_S).clamp(0.0, 1.0) as f32
}

fn resolve_top_bar_phase_label(
    banner: Option<(&OverlayCaptionBanner, f32)>,
    listening: bool,
    active: bool,
    status_label: &str,
) -> String {
    if let Some((b, opacity)) = banner
        && (b.active || opacity > 0.002)
    {
        let hdr = normalize_single_line(&b.header);
        if !hdr.is_empty() && !hdr.eq_ignore_ascii_case("skystrike") {
            return hdr;
        }
    }
    let upper = status_label.trim().to_ascii_uppercase();
    match upper.as_str() {
        "VERIFYING" | "VERIFY" => localized(Pill::PhaseChecking).into(),
        "THINKING" | "PLANNING" => localized(Pill::PhaseThinking).into(),
        "WORKING" | "RUN" | "RUNNING" | "ACTING" => String::from("Working"),
        "LISTENING" => localized(Pill::PillListening).into(),
        "SPEAKING" => String::from("Speaking"),
        "CONFIRM" => String::from("Confirm"),
        _ if listening => localized(Pill::PillListening).into(),
        _ if active => String::from("Working"),
        _ => localized(Pill::PillReady).into(),
    }
}

/// Word-wraps `text` into at most `max_lines` crisp lines fitting within `max_width` pixels
/// according to [`measure_vector_text`], appending `"..."` on the final line if clipped.
pub fn wrap_vector_text(
    text: &str,
    font_size: f32,
    max_width: f32,
    max_lines: usize,
) -> Vec<String> {
    let clean = normalize_single_line(text);
    if clean.is_empty() || max_width <= 16.0 || max_lines == 0 {
        return Vec::new();
    }
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }

    let mut lines: Vec<String> = Vec::with_capacity(max_lines);
    let mut idx = 0usize;
    while idx < words.len() && lines.len() < max_lines {
        let is_last = lines.len() + 1 == max_lines;
        if is_last {
            let remainder = words[idx..].join(" ");
            let fitted = truncate_vector_text(&remainder, font_size, max_width);
            if !fitted.is_empty() {
                lines.push(fitted);
            }
            break;
        }

        let mut line = String::new();
        while idx < words.len() {
            let word = words[idx];
            if line.is_empty() {
                if measure_vector_text(word, font_size) <= max_width {
                    line.push_str(word);
                    idx += 1;
                } else {
                    let fitted = truncate_vector_text(word, font_size, max_width);
                    if !fitted.is_empty() {
                        line = fitted;
                    }
                    idx += 1;
                    break;
                }
            } else {
                let candidate = format!("{line} {word}");
                if measure_vector_text(&candidate, font_size) <= max_width {
                    line = candidate;
                    idx += 1;
                } else {
                    break;
                }
            }
        }
        if !line.is_empty() {
            lines.push(line);
        }
    }
    lines
}

/// Computes the unified always-on-top interactive top-of-monitor bar layout anchored at
/// `y = mon_y + 14` on the primary monitor (`monitor_rect`).
#[allow(clippy::too_many_arguments)]
pub fn compute_unified_top_bar_layout(
    monitor_rect: (f32, f32, f32, f32),
    listening: bool,
    active: bool,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    status_label: &str,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
) -> Option<UnifiedTopBarLayout> {
    compute_unified_top_bar_layout_ex(
        monitor_rect,
        monitor_rect,
        None,
        None,
        listening,
        active,
        show_pill,
        show_confirm,
        confirmation_context,
        status_label,
        caption_banner,
    )
}

/// Extended floating-bar layout supporting free-form dragging anywhere inside `frame_bounds`
/// (`custom_anchor` in overlay-local coordinates), smart above/below Pokémon dialogue flip,
/// and static, paginated captions with zero `"..."` ellipsis clipping.
#[allow(clippy::too_many_arguments)]
pub fn compute_unified_top_bar_layout_ex(
    monitor_rect: (f32, f32, f32, f32),
    frame_bounds: (f32, f32, f32, f32),
    custom_anchor: Option<(i32, i32)>,
    manual_page: Option<(usize, f64)>,
    listening: bool,
    active: bool,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    status_label: &str,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
) -> Option<UnifiedTopBarLayout> {
    let (mon_x, mon_y, mon_w, mon_h) = monitor_rect;
    let (fb_x, fb_y, fb_w, fb_h) = frame_bounds;
    if mon_w < 220.0 || mon_h < 60.0 || fb_w < 220.0 || fb_h < 60.0 {
        return None;
    }

    let height = 38;
    let max_bar_w = (mon_w.min(fb_w) - 24.).min(if show_confirm { 1180. } else { 500. });

    // Pre-paginate the reply text so multi-page Pokémon replies extend hold lifetime cleanly
    // before fading out (leaving single-page replies at exact `CAPTION_BANNER_LIFETIME_S`).
    let drawer_fs = 12.4_f32;
    let max_drawer_w = (mon_w.min(fb_w) - 24.0).min(540.0);
    let drawer_pad_x = 18.0_f32;
    let drawer_accent_pad = 8.0_f32;
    let drawer_text_max_w = (max_drawer_w - drawer_pad_x * 2.0 - drawer_accent_pad).max(120.0);

    let raw_banner_text = caption_banner
        .map(|(b, _)| normalize_single_line(&b.text))
        .unwrap_or_default();
    let banner_age_s = caption_banner.map_or(0.0, |(_, age)| age);
    let paginated_pages = if raw_banner_text.is_empty() {
        Vec::new()
    } else {
        paginate_vector_text(
            &raw_banner_text,
            drawer_fs,
            drawer_text_max_w,
            UNIFIED_DRAWER_MAX_LINES,
        )
    };
    let (pokemon_lines, pokemon_page_idx, pokemon_total_pages, pokemon_page_complete, extra_hold_s) =
        resolve_pokemon_dialogue(&paginated_pages, banner_age_s, manual_page);
    let effective_extra_hold = if manual_page.is_some() {
        extra_hold_s.max(8.0)
    } else {
        extra_hold_s
    };

    let banner_with_alpha = caption_banner.map(|(b, age_s)| {
        (
            b,
            caption_banner_opacity_with_extra(b, age_s, effective_extra_hold),
        )
    });
    let banner_alpha = banner_with_alpha.map_or(0.0, |(_, a)| a);
    let body_raw = if banner_alpha > 0.002 {
        raw_banner_text
    } else {
        String::new()
    };

    let pad_l = 6.0_f32;
    let pad_r = 12.0_f32;
    let btn_gap = 6.0_f32;
    let grip_w = 16.0_f32;
    // Reserve space for Stop and the complete physical approval hint before
    // fitting any secondary status. The talk hit target stays in the same slot.
    let tight = max_bar_w < if show_confirm { 365. } else { 280. };
    let icon_only = show_confirm && max_bar_w < 260.;
    let talk_w = if icon_only {
        28.
    } else if tight {
        56.
    } else {
        72.
    };
    let show_stop = active || show_pill;
    let stop_w = if icon_only {
        40.
    } else if tight {
        56.
    } else {
        88.
    };

    let mut cursor = pad_l;
    let grip_rel = (cursor, cursor + grip_w);
    cursor += grip_w + 4.0;

    let talk_rel = (cursor, cursor + talk_w);
    cursor += talk_w;

    let stop_rel = if show_stop {
        cursor += btn_gap;
        let start = cursor;
        cursor += stop_w;
        Some((start, cursor))
    } else {
        None
    };

    let confirm_rel = if show_confirm {
        cursor += btn_gap;
        let min_status_tail = if tight { pad_r } else { 88.0 };
        let max_confirm_cap = confirm_width(mon_w.round().max(0.0) as u32) as f32;
        let avail_confirm_w =
            (max_bar_w - cursor - min_status_tail).clamp(78.0, max_confirm_cap.max(100.0)) as i32;
        let max_chars = ((avail_confirm_w - 20) / 7).max(8) as usize;
        let label = format_confirm_indicator_label(confirmation_context, max_chars);
        let confirm_w = (label.chars().count() as i32 * 7 + 20).clamp(78, avail_confirm_w) as f32;
        let start = cursor;
        cursor += confirm_w;
        Some((start, cursor))
    } else {
        None
    };

    // Hairline separator between interactive buttons and live status/reply readout
    cursor += 10.0;
    let controls_divider_rel = cursor;
    cursor += 1.5 + 10.0;

    let dot_cx_rel = cursor + 3.5;
    cursor += 13.5;

    let phase_fs = 12.6_f32;
    let queue_fs = 11.0_f32;
    let body_fs = 12.6_f32;

    let phase_raw = resolve_top_bar_phase_label(banner_with_alpha, listening, active, status_label);
    let max_phase_w = (max_bar_w - cursor - pad_r).clamp(0.0, 140.0);
    let phase_label = truncate_vector_text(&phase_raw, phase_fs, max_phase_w);
    let phase_x_rel = cursor;
    cursor += measure_vector_text(&phase_label, phase_fs);

    let queue_label = banner_with_alpha
        .filter(|(b, a)| b.queue_count > 0 && (b.active || *a > 0.002))
        .map(|(b, _)| format!("Queue · {}", b.queue_count));
    let queue_rel = if let Some(lbl) = queue_label {
        let qw = measure_vector_text(&lbl, queue_fs) + 16.0;
        if cursor + 9.0 + qw + pad_r <= max_bar_w {
            cursor += 9.0;
            let qx = cursor;
            cursor += qw;
            Some((qx, qw, lbl))
        } else {
            None
        }
    } else {
        None
    };

    let mut reply_divider_rel = None;
    let mut inline_reply_x_rel = cursor;
    let mut inline_reply = String::new();
    let mut needs_drawer = false;

    if !body_raw.is_empty() && banner_alpha > 0.002 {
        let divider_gap = 10.0_f32;
        let remaining_inline = max_bar_w - (cursor + divider_gap * 2.0 + 1.5 + pad_r);
        let full_body_w = measure_vector_text(&body_raw, body_fs);
        if body_raw.chars().count() <= UNIFIED_INLINE_REPLY_MAX_CHARS
            && full_body_w <= remaining_inline
            && remaining_inline >= 48.0
        {
            cursor += divider_gap;
            reply_divider_rel = Some(cursor);
            cursor += 1.5 + divider_gap;
            inline_reply_x_rel = cursor;
            cursor += full_body_w;
            inline_reply = body_raw.clone();
        } else {
            needs_drawer = true;
        }
    }

    // Avoid moving the microphone and Stop as short phase labels change.
    let minimum = if show_stop { 296.0_f32 } else { 204.0_f32 };
    let bar_w = (cursor + pad_r).max(minimum).min(max_bar_w);
    let bar_w_i = bar_w.round() as i32;
    let (left, top) = if let Some((ax, ay)) = custom_anchor {
        let min_x = fb_x.round() as i32 + 8;
        let max_x = ((fb_x + fb_w).round() as i32 - bar_w_i - 8).max(min_x);
        let min_y = fb_y.round() as i32 + 8;
        let max_y = ((fb_y + fb_h).round() as i32 - height - 8).max(min_y);
        (ax.clamp(min_x, max_x), ay.clamp(min_y, max_y))
    } else {
        let top = mon_y.round() as i32 + 14;
        let left_f = (mon_x + (mon_w - bar_w) * 0.5).clamp(
            mon_x + 12.0,
            (mon_x + mon_w - bar_w - 12.0).max(mon_x + 12.0),
        );
        (left_f.round() as i32, top)
    };
    let btn_top = top + 5;
    let btn_bottom = top + height - 5;

    let container = HitRect {
        left,
        top,
        right: left + bar_w_i,
        bottom: top + height,
    };
    let drag_handle = HitRect {
        left: left + grip_rel.0.round() as i32,
        top: btn_top,
        right: left + grip_rel.1.round() as i32,
        bottom: btn_bottom,
    };
    let talk_button = HitRect {
        left: left + talk_rel.0.round() as i32,
        top: btn_top,
        right: left + talk_rel.1.round() as i32,
        bottom: btn_bottom,
    };
    let stop_button = stop_rel.map(|(l, r)| HitRect {
        left: left + l.round() as i32,
        top: btn_top,
        right: left + r.round() as i32,
        bottom: btn_bottom,
    });
    let confirm_button = confirm_rel.map(|(l, r)| HitRect {
        left: left + l.round() as i32,
        top: btn_top,
        right: left + r.round() as i32,
        bottom: btn_bottom,
    });

    let reply_drawer = if needs_drawer && banner_alpha > 0.002 && !pokemon_lines.is_empty() {
        // Compute stable width from the full active page so the box never jitters while typing.
        let full_page = &paginated_pages[pokemon_page_idx.min(paginated_pages.len() - 1)];
        let widest_line = full_page
            .iter()
            .map(|l| measure_vector_text(l, drawer_fs))
            .fold(0.0_f32, f32::max);
        let min_drawer_w = bar_w.min(max_drawer_w).min(380.0);
        let extra_footer_h = if pokemon_total_pages > 1 {
            20.0_f32
        } else {
            0.0
        };
        let drawer_w = (widest_line + drawer_pad_x * 2.0 + drawer_accent_pad)
            .clamp(min_drawer_w, max_drawer_w);
        let line_h = 18.0_f32;
        let drawer_h =
            (full_page.len().max(1) as f32 * line_h + 18.0 + extra_footer_h).round() as i32;
        let bounds_left = if custom_anchor.is_some() { fb_x } else { mon_x };
        let bounds_top = if custom_anchor.is_some() { fb_y } else { mon_y };
        let bounds_w = if custom_anchor.is_some() { fb_w } else { mon_w };
        let bounds_h = if custom_anchor.is_some() { fb_h } else { mon_h };
        let bounds_bottom = (bounds_top + bounds_h).round() as i32;

        let below_top = container.bottom + 6;
        let above_bar = below_top + drawer_h > bounds_bottom - 10
            && container.top - 6 - drawer_h >= bounds_top.round() as i32 + 6;
        let drawer_top = if above_bar {
            container.top - 6 - drawer_h
        } else {
            below_top
        };

        let center_x = (container.left + container.right) as f32 * 0.5;
        let drawer_left_f = (center_x - drawer_w * 0.5).clamp(
            bounds_left + 12.0,
            (bounds_left + bounds_w - drawer_w - 12.0).max(bounds_left + 12.0),
        );
        let drawer_left = drawer_left_f.round() as i32;
        let drawer_w_i = drawer_w.round() as i32;
        let drawer_rect = HitRect {
            left: drawer_left,
            top: drawer_top,
            right: drawer_left + drawer_w_i,
            bottom: drawer_top + drawer_h,
        };
        let next_page_button = (pokemon_total_pages > 1).then_some(HitRect {
            left: (drawer_rect.right - 66).max(drawer_rect.left + 8),
            top: (drawer_rect.bottom - 24).max(drawer_rect.top + 4),
            right: drawer_rect.right - 8,
            bottom: drawer_rect.bottom - 4,
        });
        Some(ReplyDrawerLayout {
            rect: drawer_rect,
            lines: pokemon_lines,
            alpha: banner_alpha,
            page_index: pokemon_page_idx,
            total_pages: pokemon_total_pages,
            page_complete: pokemon_page_complete,
            next_page_button,
            above_bar,
        })
    } else {
        None
    };

    Some(UnifiedTopBarLayout {
        container,
        drag_handle,
        talk_button,
        stop_button,
        confirm_button,
        controls_divider_x: left as f32 + controls_divider_rel,
        status_dot_center: (left as f32 + dot_cx_rel, top as f32 + height as f32 * 0.5),
        phase_label,
        phase_x: left as f32 + phase_x_rel,
        queue_pill: queue_rel.map(|(qx, qw, lbl)| (left as f32 + qx, qw, lbl)),
        reply_divider_x: reply_divider_rel.map(|dx| left as f32 + dx),
        inline_reply,
        inline_reply_x: left as f32 + inline_reply_x_rel,
        inline_reply_alpha: banner_alpha,
        reply_drawer,
    })
}

/// Hit-tests clickable regions (`WM_NCHITTEST` `HTCLIENT` vs `HTTRANSPARENT`) in overlay-local
/// coordinates when the virtual desktop origin is `(0, 0)`.
pub fn hit_test_overlay(
    frame_width: u32,
    show_pill: bool,
    show_confirm: bool,
    badges: &[NumberBadge],
    x: i32,
    y: i32,
) -> OverlayAction {
    hit_test_scene(
        frame_width,
        u32::MAX / 2,
        0,
        0,
        show_pill,
        show_confirm,
        None,
        badges,
        x,
        y,
    )
}

/// Hit-tests clickable regions (`WM_NCHITTEST` `HTCLIENT` vs `HTTRANSPARENT`) in overlay-local
/// coordinates aligned to the Windows virtual-desktop origin `(origin_x, origin_y)`.
#[allow(clippy::too_many_arguments)]
pub fn hit_test_scene(
    frame_width: u32,
    frame_height: u32,
    origin_x: i32,
    origin_y: i32,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    badges: &[NumberBadge],
    x: i32,
    y: i32,
) -> OverlayAction {
    if show_pill {
        let monitor_rect =
            primary_monitor_rect_in_frame(origin_x, origin_y, frame_width, frame_height);
        if let Some(pill) =
            PillLayout::compute_in_monitor(monitor_rect, show_confirm, confirmation_context)
        {
            let action = pill.hit_test(x, y);
            if action != OverlayAction::None {
                return action;
            }
        }
    }
    hit_test_badges(frame_width, frame_height, origin_x, origin_y, badges, x, y)
}

fn hit_test_badges(
    frame_width: u32,
    frame_height: u32,
    origin_x: i32,
    origin_y: i32,
    badges: &[NumberBadge],
    x: i32,
    y: i32,
) -> OverlayAction {
    for badge in badges {
        let Some([bx, by, bw, bh]) =
            badge_rect_in_frame(badge, origin_x, origin_y, frame_width, frame_height)
        else {
            continue;
        };
        let rect = HitRect {
            left: bx,
            top: by,
            right: bx + bw,
            bottom: by + bh,
        };
        if rect.contains(x, y) {
            return OverlayAction::BadgeHit(badge.index);
        }
    }
    OverlayAction::None
}

/// Hit-tests clickable regions for a full [`OverlaySceneState`] at `now_instant` (supporting both
/// the unified always-on-top interactive top bar and the legacy Stop/F8 pill + UIA badges).
pub fn hit_test_scene_state_at(
    state: &OverlaySceneState,
    now_instant: Instant,
    x: i32,
    y: i32,
) -> OverlayAction {
    if state.top_bar_always_visible {
        let monitor_rect = primary_monitor_rect_in_frame(
            state.origin_x,
            state.origin_y,
            state.width,
            state.height,
        );
        let banner = state.caption_banner.as_ref().map(|(b, updated_at)| {
            (
                b,
                now_instant
                    .saturating_duration_since(*updated_at)
                    .as_secs_f64(),
            )
        });
        let custom_anchor = state.top_bar_pos.map(|(sx, sy)| {
            (
                sx.saturating_sub(state.origin_x),
                sy.saturating_sub(state.origin_y),
            )
        });
        let manual_page = state.dialogue_manual_page.map(|(idx, started)| {
            (
                idx,
                now_instant.saturating_duration_since(started).as_secs_f64(),
            )
        });
        if let Some(top_bar) = compute_unified_top_bar_layout_ex(
            monitor_rect,
            (0.0, 0.0, state.width as f32, state.height as f32),
            custom_anchor,
            manual_page,
            state.top_bar_listening,
            state.top_bar_active,
            state.show_pill,
            state.show_confirm,
            state.confirmation_context.as_deref(),
            &state.status_label,
            banner,
        ) {
            let action = top_bar.hit_test(x, y);
            if action != OverlayAction::None {
                return action;
            }
        }
        return hit_test_badges(
            state.width,
            state.height,
            state.origin_x,
            state.origin_y,
            &state.badges,
            x,
            y,
        );
    }

    hit_test_scene(
        state.width,
        state.height,
        state.origin_x,
        state.origin_y,
        state.show_pill,
        state.show_confirm,
        state.confirmation_context.as_deref(),
        &state.badges,
        x,
        y,
    )
}

/// Hit-tests clickable regions for a full [`OverlaySceneState`] at `Instant::now()`.
pub fn hit_test_scene_state(state: &OverlaySceneState, x: i32, y: i32) -> OverlayAction {
    hit_test_scene_state_at(state, Instant::now(), x, y)
}

fn badge_rect_in_frame(
    badge: &NumberBadge,
    origin_x: i32,
    origin_y: i32,
    frame_width: u32,
    frame_height: u32,
) -> Option<[i32; 4]> {
    let digits = badge.index.checked_ilog10().unwrap_or(0) as i32 + 1;
    let width = (digits * 8 + 10).max(24);
    let height = 20;
    let local_bx = badge.badge_x.saturating_sub(origin_x);
    let local_by = badge.badge_y.saturating_sub(origin_y);
    let fw = frame_width.min(i32::MAX as u32) as i32;
    let fh = frame_height.min(i32::MAX as u32) as i32;
    if local_bx < -(width / 2)
        || local_by < -(height / 2)
        || local_bx.saturating_sub(width / 2) >= fw
        || local_by.saturating_sub(height / 2) >= fh
    {
        return None;
    }
    let max_x = (fw - width - 2).max(2);
    let max_y = (fh - height - 2).max(2);
    let x = (local_bx - width / 2).clamp(2, max_x);
    let y = (local_by - height / 2).clamp(2, max_y);
    Some([x, y, width, height])
}

/// Dirty row range determined between previous and current overlay pixmap frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirtyBand {
    Identical,
    Rows { top: u32, bottom: u32 },
    Full,
}

/// Computes the smallest contiguous vertical row band `[top, bottom)` differing between `prev`
/// and `next` RGBA frames (both `width * height * 4` bytes).
pub fn compute_dirty_band(prev: Option<&[u8]>, next: &[u8], width: u32, height: u32) -> DirtyBand {
    let expected = width as usize * height as usize * 4;
    if expected == 0 || next.len() != expected {
        return DirtyBand::Identical;
    }
    let Some(prev_bytes) = prev else {
        return DirtyBand::Full;
    };
    if prev_bytes.len() != expected {
        return DirtyBand::Full;
    }
    if prev_bytes == next {
        return DirtyBand::Identical;
    }

    let stride = width as usize * 4;
    let mut top = height;
    let mut bottom = 0u32;
    for row in 0..height {
        let start = row as usize * stride;
        let end = start + stride;
        if prev_bytes[start..end] != next[start..end] {
            if row < top {
                top = row;
            }
            bottom = row + 1;
        }
    }
    if top >= bottom {
        DirtyBand::Identical
    } else if top == 0 && bottom == height {
        DirtyBand::Full
    } else {
        DirtyBand::Rows { top, bottom }
    }
}

/// Converts premultiplied RGBA bytes (`tiny-skia`) into top-down Win32 premultiplied BGRA DIB
/// bytes over rows `[top_row..bottom_row)`.
pub fn rgba_to_bgra_band(
    rgba: &[u8],
    bgra_out: &mut [u8],
    width: u32,
    top_row: u32,
    bottom_row: u32,
) {
    let stride = width as usize * 4;
    let start_row = top_row as usize;
    let end_row = bottom_row as usize;
    for row in start_row..end_row {
        let row_off = row * stride;
        if row_off + stride > rgba.len() || row_off + stride > bgra_out.len() {
            break;
        }
        let src = &rgba[row_off..row_off + stride];
        let dst = &mut bgra_out[row_off..row_off + stride];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
            d[3] = s[3];
        }
    }
}

/// Renders all overlay shapes, optional `show numbers` badges, and the floating Stop/F8
/// indicator pill into a fresh premultiplied RGBA `tiny_skia::Pixmap`.
pub fn render_annotations_pixmap(
    width: u32,
    height: u32,
    annotations: &[OverlayAnnotation],
    badges: &[NumberBadge],
    show_pill: bool,
    show_confirm: bool,
    active_status: &str,
) -> Option<Pixmap> {
    render_scene_pixmap(
        width,
        height,
        0,
        0,
        annotations,
        badges,
        show_pill,
        show_confirm,
        None,
        active_status,
    )
}

/// Renders all overlay shapes, `show numbers` badges, and the floating Stop / physical-F8
/// indicator pill in overlay-local pixels shifted from the Windows virtual-desktop origin
/// `(origin_x, origin_y)`.
#[allow(clippy::too_many_arguments)]
pub fn render_scene_pixmap(
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    badges: &[NumberBadge],
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
) -> Option<Pixmap> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut pixmap = Pixmap::new(width, height)?;

    for ann in annotations {
        draw_annotation(&mut pixmap, ann, origin_x, origin_y);
    }

    for badge in badges {
        draw_number_badge(&mut pixmap, badge, origin_x, origin_y, width, height);
    }

    if show_pill {
        let monitor_rect = primary_monitor_rect_in_frame(origin_x, origin_y, width, height);
        if let Some(pill) =
            PillLayout::compute_in_monitor(monitor_rect, show_confirm, confirmation_context)
        {
            draw_control_pill(&mut pixmap, pill, confirmation_context, active_status);
        }
    }

    Some(pixmap)
}

/// Clears and renders the complete live overlay frame (including the unified always-on-top
/// interactive top-of-monitor bar when `top_bar_always_visible` is `true`) into an existing
/// reusable `Pixmap`, returning the rendered [`UnifiedTopBarLayout`] when active so hit-testing
/// matches presented pixels 1:1.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_with_top_bar_into(
    pixmap: &mut Pixmap,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
    top_bar_always_visible: bool,
    top_bar_listening: bool,
    top_bar_active: bool,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) -> Option<UnifiedTopBarLayout> {
    let width = pixmap.width();
    let height = pixmap.height();
    pixmap.data_mut().fill(0);

    for ann in annotations {
        draw_annotation(pixmap, ann, origin_x, origin_y);
    }

    render_timed_annotations(pixmap, timed_annotations, (origin_x, origin_y), now_s);

    for badge in badges {
        draw_number_badge(pixmap, badge, origin_x, origin_y, width, height);
    }

    render_buddy(pixmap, buddy, (origin_x, origin_y), now_s);

    let monitor_rect = primary_monitor_rect_in_frame(origin_x, origin_y, width, height);
    if top_bar_always_visible {
        if let Some(layout) = compute_unified_top_bar_layout_ex(
            monitor_rect,
            (0.0, 0.0, width as f32, height as f32),
            None,
            None,
            top_bar_listening,
            top_bar_active,
            show_pill,
            show_confirm,
            confirmation_context,
            active_status,
            caption_banner,
        ) {
            let banner_active = caption_banner.is_some_and(|(b, _)| b.active);
            draw_unified_top_bar(
                pixmap,
                &layout,
                top_bar_listening,
                top_bar_active || show_pill || banner_active,
                confirmation_context,
                banner_active,
                now_s,
            );
            return Some(layout);
        }
        return None;
    }

    let active_pill = if show_pill {
        PillLayout::compute_in_monitor(monitor_rect, show_confirm, confirmation_context)
    } else {
        None
    };
    if let Some(pill) = active_pill {
        draw_control_pill(pixmap, pill, confirmation_context, active_status);
    }

    if let Some((banner, age_s)) = caption_banner {
        let opacity = caption_banner_opacity(banner, age_s);
        if opacity > 0.002 {
            draw_caption_banner_in_monitor(
                pixmap,
                monitor_rect,
                banner,
                opacity,
                active_pill.map(|p| p.container),
            );
        }
    }
    None
}

/// Extended scene renderer passing custom dragged bar position and manual Pokémon page state.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_with_top_bar_ex_into(
    pixmap: &mut Pixmap,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
    top_bar_always_visible: bool,
    top_bar_pos: Option<(i32, i32)>,
    manual_page: Option<(usize, f64)>,
    top_bar_listening: bool,
    top_bar_active: bool,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) -> Option<UnifiedTopBarLayout> {
    let width = pixmap.width();
    let height = pixmap.height();
    pixmap.data_mut().fill(0);

    for ann in annotations {
        draw_annotation(pixmap, ann, origin_x, origin_y);
    }
    render_timed_annotations(pixmap, timed_annotations, (origin_x, origin_y), now_s);
    for badge in badges {
        draw_number_badge(pixmap, badge, origin_x, origin_y, width, height);
    }
    render_buddy(pixmap, buddy, (origin_x, origin_y), now_s);

    let monitor_rect = primary_monitor_rect_in_frame(origin_x, origin_y, width, height);
    if top_bar_always_visible {
        let custom_anchor =
            top_bar_pos.map(|(sx, sy)| (sx.saturating_sub(origin_x), sy.saturating_sub(origin_y)));
        if let Some(layout) = compute_unified_top_bar_layout_ex(
            monitor_rect,
            (0.0, 0.0, width as f32, height as f32),
            custom_anchor,
            manual_page,
            top_bar_listening,
            top_bar_active,
            show_pill,
            show_confirm,
            confirmation_context,
            active_status,
            caption_banner,
        ) {
            let banner_active = caption_banner.is_some_and(|(b, _)| b.active);
            draw_unified_top_bar(
                pixmap,
                &layout,
                top_bar_listening,
                top_bar_active || show_pill || banner_active,
                confirmation_context,
                banner_active,
                now_s,
            );
            return Some(layout);
        }
        return None;
    }

    let active_pill = if show_pill {
        PillLayout::compute_in_monitor(monitor_rect, show_confirm, confirmation_context)
    } else {
        None
    };
    if let Some(pill) = active_pill {
        draw_control_pill(pixmap, pill, confirmation_context, active_status);
    }
    if let Some((banner, age_s)) = caption_banner {
        let opacity = caption_banner_opacity(banner, age_s);
        if opacity > 0.002 {
            draw_caption_banner_in_monitor(
                pixmap,
                monitor_rect,
                banner,
                opacity,
                active_pill.map(|p| p.container),
            );
        }
    }
    None
}

/// Clears and renders the complete live overlay frame into an existing reusable `Pixmap`,
/// eliminating per-frame full-desktop heap allocation & zero-page churn on the 60 Hz animation loop.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_into(
    pixmap: &mut Pixmap,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) {
    let _ = render_full_scene_with_top_bar_into(
        pixmap,
        origin_x,
        origin_y,
        annotations,
        timed_annotations,
        badges,
        buddy,
        caption_banner,
        false,
        false,
        false,
        show_pill,
        show_confirm,
        confirmation_context,
        active_status,
        now_s,
    );
}

/// Renders the complete live overlay frame including static annotations, animated timed
/// screen-drawing annotations, UIA number badges, the living Drop companion cursor, and the
/// floating Stop / physical-F8 control pill.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_pixmap(
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) -> Option<Pixmap> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut pixmap = Pixmap::new(width, height)?;
    render_full_scene_into(
        &mut pixmap,
        origin_x,
        origin_y,
        annotations,
        timed_annotations,
        badges,
        buddy,
        None,
        show_pill,
        show_confirm,
        confirmation_context,
        active_status,
        now_s,
    );
    Some(pixmap)
}

/// Renders the complete live overlay frame including an optional always-on-top live caption &
/// reply banner at `age_s` seconds after its last update.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_with_caption_pixmap(
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) -> Option<Pixmap> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut pixmap = Pixmap::new(width, height)?;
    render_full_scene_into(
        &mut pixmap,
        origin_x,
        origin_y,
        annotations,
        timed_annotations,
        badges,
        buddy,
        caption_banner,
        show_pill,
        show_confirm,
        confirmation_context,
        active_status,
        now_s,
    );
    Some(pixmap)
}

/// Renders a complete live overlay frame with the unified always-on-top interactive top bar
/// enabled into a fresh premultiplied RGBA `Pixmap`.
#[allow(clippy::too_many_arguments)]
pub fn render_full_scene_with_top_bar_pixmap(
    width: u32,
    height: u32,
    origin_x: i32,
    origin_y: i32,
    annotations: &[OverlayAnnotation],
    timed_annotations: &[TimedAnnotation],
    badges: &[NumberBadge],
    buddy: &BuddyState,
    caption_banner: Option<(&OverlayCaptionBanner, f64)>,
    top_bar_listening: bool,
    top_bar_active: bool,
    show_pill: bool,
    show_confirm: bool,
    confirmation_context: Option<&str>,
    active_status: &str,
    now_s: f64,
) -> Option<Pixmap> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut pixmap = Pixmap::new(width, height)?;
    render_full_scene_with_top_bar_into(
        &mut pixmap,
        origin_x,
        origin_y,
        annotations,
        timed_annotations,
        badges,
        buddy,
        caption_banner,
        true,
        top_bar_listening,
        top_bar_active,
        show_pill,
        show_confirm,
        confirmation_context,
        active_status,
        now_s,
    );
    Some(pixmap)
}

fn paint_rgba(color: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(color[0], color[1], color[2], color[3]);
    paint.anti_alias = true;
    paint
}

fn rounded_rect_path(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    radius: f32,
) -> Option<tiny_skia::Path> {
    if width <= 0.5 || height <= 0.5 {
        return None;
    }
    let r = radius.clamp(0.0, (width * 0.5).min(height * 0.5));
    if r <= 0.25 {
        return Rect::from_xywh(x, y, width, height).map(PathBuilder::from_rect);
    }
    let k = 0.552_284_8 * r;
    let right = x + width;
    let bottom = y + height;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(right - r, y);
    pb.cubic_to(right - r + k, y, right, y + r - k, right, y + r);
    pb.line_to(right, bottom - r);
    pb.cubic_to(
        right,
        bottom - r + k,
        right - r + k,
        bottom,
        right - r,
        bottom,
    );
    pb.line_to(x + r, bottom);
    pb.cubic_to(x + r - k, bottom, x, bottom - r + k, x, bottom - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn draw_annotation(pixmap: &mut Pixmap, ann: &OverlayAnnotation, origin_x: i32, origin_y: i32) {
    let ox = origin_x as f32;
    let oy = origin_y as f32;
    let stroke = Stroke {
        width: ann.stroke_width.max(1.5),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    let halo_stroke = Stroke {
        width: ann.stroke_width.max(1.5) + 2.5,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    let halo_paint = paint_rgba([0x00, 0x00, 0x00, 0xb8]);
    let edge_paint = paint_rgba(ann.color);
    let fill_color = [
        ann.color[0],
        ann.color[1],
        ann.color[2],
        (ann.color[3] / 12).max(14),
    ];
    let fill_paint = paint_rgba(fill_color);

    match &ann.shape {
        OverlayShape::Box {
            x,
            y,
            width,
            height,
        } => {
            if *width <= 1.0 || *height <= 1.0 {
                return;
            }
            let lx = *x - ox;
            let ly = *y - oy;
            if let Some(fill_path) = rounded_rect_path(lx, ly, *width, *height, 8.0) {
                pixmap.fill_path(
                    &fill_path,
                    &fill_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if *width >= 32.0 && *height >= 24.0 {
                let leg = 14.0_f32.min(*width * 0.3).min(*height * 0.35);
                let mut pb = PathBuilder::new();
                let r = lx + *width;
                let b = ly + *height;
                // Top-left bracket
                pb.move_to(lx, ly + leg);
                pb.line_to(lx, ly);
                pb.line_to(lx + leg, ly);
                // Top-right bracket
                pb.move_to(r - leg, ly);
                pb.line_to(r, ly);
                pb.line_to(r, ly + leg);
                // Bottom-right bracket
                pb.move_to(r, b - leg);
                pb.line_to(r, b);
                pb.line_to(r - leg, b);
                // Bottom-left bracket
                pb.move_to(lx + leg, b);
                pb.line_to(lx, b);
                pb.line_to(lx, b - leg);
                if let Some(brackets) = pb.finish() {
                    pixmap.stroke_path(
                        &brackets,
                        &halo_paint,
                        &halo_stroke,
                        Transform::identity(),
                        None,
                    );
                    pixmap.stroke_path(
                        &brackets,
                        &edge_paint,
                        &stroke,
                        Transform::identity(),
                        None,
                    );
                }
            } else if let Some(path) = rounded_rect_path(lx, ly, *width, *height, 6.0) {
                pixmap.stroke_path(
                    &path,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&path, &edge_paint, &stroke, Transform::identity(), None);
            }
        }
        OverlayShape::Circle { cx, cy, radius } => {
            if *radius <= 1.0 {
                return;
            }
            let lcx = *cx - ox;
            let lcy = *cy - oy;
            if let Some(path) = PathBuilder::from_circle(lcx, lcy, *radius) {
                pixmap.fill_path(
                    &path,
                    &fill_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(
                    &path,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&path, &edge_paint, &stroke, Transform::identity(), None);
            }
            if let Some(dot) = PathBuilder::from_circle(lcx, lcy, 3.0) {
                pixmap.fill_path(
                    &dot,
                    &edge_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }
        OverlayShape::Ellipse { cx, cy, rx, ry } => {
            if *rx <= 1.0 || *ry <= 1.0 {
                return;
            }
            let lcx = *cx - ox;
            let lcy = *cy - oy;
            let kx = *rx * 0.552_284_8;
            let ky = *ry * 0.552_284_8;
            let mut pb = PathBuilder::new();
            pb.move_to(lcx, lcy - *ry);
            pb.cubic_to(lcx + kx, lcy - *ry, lcx + *rx, lcy - ky, lcx + *rx, lcy);
            pb.cubic_to(lcx + *rx, lcy + ky, lcx + kx, lcy + *ry, lcx, lcy + *ry);
            pb.cubic_to(lcx - kx, lcy + *ry, lcx - *rx, lcy + ky, lcx - *rx, lcy);
            pb.cubic_to(lcx - *rx, lcy - ky, lcx - kx, lcy - *ry, lcx, lcy - *ry);
            pb.close();
            if let Some(path) = pb.finish() {
                pixmap.fill_path(
                    &path,
                    &fill_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(
                    &path,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&path, &edge_paint, &stroke, Transform::identity(), None);
            }
        }
        OverlayShape::Arrow {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let lfx = *from_x - ox;
            let lfy = *from_y - oy;
            let ltx = *to_x - ox;
            let lty = *to_y - oy;
            let mut pb = PathBuilder::new();
            pb.move_to(lfx, lfy);
            pb.line_to(ltx, lty);
            if let Some(shaft) = pb.finish() {
                pixmap.stroke_path(
                    &shaft,
                    &halo_paint,
                    &halo_stroke,
                    Transform::identity(),
                    None,
                );
                pixmap.stroke_path(&shaft, &edge_paint, &stroke, Transform::identity(), None);
            }

            let dx = ltx - lfx;
            let dy = lty - lfy;
            let len = (dx * dx + dy * dy).sqrt();
            if len > 2.0 {
                let ux = dx / len;
                let uy = dy / len;
                let px = -uy;
                let py = ux;
                let head_len = 13.0;
                let head_half = 6.0;
                let bx = ltx - ux * head_len;
                let by = lty - uy * head_len;
                let mut head = PathBuilder::new();
                head.move_to(ltx, lty);
                head.line_to(bx + px * head_half, by + py * head_half);
                head.line_to(bx - px * head_half, by - py * head_half);
                head.close();
                if let Some(tri) = head.finish() {
                    pixmap.fill_path(
                        &tri,
                        &edge_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        OverlayShape::Step { x, y, label } => {
            let lx = *x - ox;
            let ly = *y - oy;
            if let Some(circle) = PathBuilder::from_circle(lx, ly, 12.0) {
                pixmap.fill_path(
                    &circle,
                    &edge_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            draw_bitmap_text(
                pixmap,
                label,
                (lx as i32) - (label.len() as i32 * 3),
                (ly as i32) - 4,
                overlay_tokens::STRIKE_ORANGE_INK,
            );
        }
    }
}

fn draw_number_badge(
    pixmap: &mut Pixmap,
    badge: &NumberBadge,
    origin_x: i32,
    origin_y: i32,
    frame_width: u32,
    frame_height: u32,
) {
    let Some([x, y, w, h]) =
        badge_rect_in_frame(badge, origin_x, origin_y, frame_width, frame_height)
    else {
        return;
    };
    let Some(path) = rounded_rect_path(x as f32, y as f32, w as f32, h as f32, 6.0) else {
        return;
    };
    let bg = paint_rgba(overlay_tokens::CANVAS_BASE);
    let border = paint_rgba(overlay_tokens::STRIKE_ORANGE);
    pixmap.fill_path(&path, &bg, FillRule::Winding, Transform::identity(), None);
    let stroke = Stroke {
        width: 1.5,
        ..Default::default()
    };
    pixmap.stroke_path(&path, &border, &stroke, Transform::identity(), None);
    draw_bitmap_text(
        pixmap,
        &badge.index.to_string(),
        x + 6,
        y + 6,
        overlay_tokens::TEXT_PRIMARY,
    );
}

fn draw_control_pill(
    pixmap: &mut Pixmap,
    pill: PillLayout,
    confirmation_context: Option<&str>,
    _status: &str,
) {
    let container_w = (pill.container.right - pill.container.left) as f32;
    let container_h = (pill.container.bottom - pill.container.top) as f32;
    if let Some(bg_path) = rounded_rect_path(
        pill.container.left as f32,
        pill.container.top as f32,
        container_w,
        container_h,
        container_h * 0.5,
    ) {
        let shell_paint = paint_rgba(overlay_tokens::PANEL_CARD);
        let border_paint = paint_rgba(overlay_tokens::BORDER_STRONG);
        pixmap.fill_path(
            &bg_path,
            &shell_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        let stroke = Stroke {
            width: 1.2,
            ..Default::default()
        };
        pixmap.stroke_path(
            &bg_path,
            &border_paint,
            &stroke,
            Transform::identity(),
            None,
        );
    }

    let stop_h = (pill.stop_button.bottom - pill.stop_button.top) as f32;
    if let Some(stop_path) = rounded_rect_path(
        pill.stop_button.left as f32,
        pill.stop_button.top as f32,
        (pill.stop_button.right - pill.stop_button.left) as f32,
        stop_h,
        stop_h * 0.5,
    ) {
        let stop_paint = paint_rgba([0xdc, 0x26, 0x26, 0xf5]);
        pixmap.fill_path(
            &stop_path,
            &stop_paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        let text = stop_label();
        let width = (pill.stop_button.right - pill.stop_button.left) as f32;
        let size = fit_label(&text, width - 8., 11.);
        draw_vector_text(
            pixmap,
            &text,
            pill.stop_button.left as f32 + (width - measure_vector_text(&text, size)) * 0.5,
            pill.stop_button.top as f32 + (stop_h - size) * 0.5,
            size,
            [0xff, 0xff, 0xff, 0xff],
        );
    }

    if let Some(confirm) = pill.confirm_button {
        let c_w = (confirm.right - confirm.left) as f32;
        let c_h = (confirm.bottom - confirm.top) as f32;
        if let Some(c_path) =
            rounded_rect_path(confirm.left as f32, confirm.top as f32, c_w, c_h, c_h * 0.5)
        {
            let c_paint = paint_rgba([0xf9, 0x73, 0x16, 0xf8]);
            pixmap.fill_path(
                &c_path,
                &c_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            let max_chars = ((confirm.right - confirm.left - 20) / 7).max(8) as usize;
            let label = format_confirm_indicator_label(confirmation_context, max_chars);
            draw_bitmap_text(
                pixmap,
                &label,
                confirm.left + 10,
                confirm.top + 9,
                overlay_tokens::STRIKE_ORANGE_INK,
            );
        }
    }
}

fn normalize_single_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn truncate_vector_text(text: &str, font_size: f32, max_width: f32) -> String {
    if text.is_empty() || max_width <= 8.0 {
        return String::new();
    }
    if measure_vector_text(text, font_size) <= max_width {
        return text.to_owned();
    }
    let ellipsis = "...";
    let ellipsis_w = measure_vector_text(ellipsis, font_size);
    if ellipsis_w >= max_width {
        return String::new();
    }
    let budget = max_width - ellipsis_w;
    let mut best_byte_end = 0usize;
    for (idx, ch) in text.char_indices() {
        let next_end = idx + ch.len_utf8();
        let candidate = text[..next_end].trim_end();
        if measure_vector_text(candidate, font_size) <= budget {
            best_byte_end = candidate.len();
        } else {
            break;
        }
    }
    if best_byte_end == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(best_byte_end + ellipsis.len());
    out.push_str(&text[..best_byte_end]);
    out.push_str(ellipsis);
    out
}

struct CaptionBannerLayout {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    header_text: String,
    header_x: f32,
    queue_pill: Option<(f32, f32, String)>,
    divider_x: Option<f32>,
    body_text: String,
    body_x: f32,
}

fn layout_caption_banner(
    monitor_rect: (f32, f32, f32, f32),
    banner: &OverlayCaptionBanner,
    avoid_control_pill: Option<HitRect>,
) -> Option<CaptionBannerLayout> {
    let (mon_x, mon_y, mon_w, mon_h) = monitor_rect;
    if mon_w < 120.0 || mon_h < 60.0 {
        return None;
    }

    let header_raw = normalize_single_line(&banner.header);
    let header_base = if header_raw.is_empty() {
        String::from("SkyStrike")
    } else {
        header_raw
    };
    let body_raw = normalize_single_line(&banner.text);

    let header_fs = 13.0_f32;
    let queue_fs = 11.2_f32;
    let body_fs = 12.8_f32;
    let pill_h = 36.0_f32;
    let max_pill_w = (mon_w - 40.0).clamp(160.0, 920.0);

    let pad_left = 14.0_f32;
    let dot_span = 14.0_f32;
    let pad_right = 16.0_f32;

    let queue_label = (banner.queue_count > 0).then(|| format!("Queue · {}", banner.queue_count));
    let queue_pill_w = queue_label
        .as_deref()
        .map(|lbl| measure_vector_text(lbl, queue_fs) + 16.0);

    let max_header_w = (max_pill_w * 0.34).clamp(64.0, 200.0);
    let header_text = truncate_vector_text(&header_base, header_fs, max_header_w);
    let header_w = measure_vector_text(&header_text, header_fs);

    let mut cursor = pad_left + dot_span;
    let header_x_rel = cursor;
    cursor += header_w;

    let queue_rel = if let (Some(lbl), Some(qw)) = (queue_label, queue_pill_w) {
        cursor += 10.0;
        let qx = cursor;
        cursor += qw;
        Some((qx, qw, lbl))
    } else {
        None
    };

    let mut divider_rel = None;
    let mut body_x_rel = cursor;
    let mut body_text = String::new();
    if !body_raw.is_empty() {
        let divider_gap = 12.0_f32;
        let remaining_for_body = max_pill_w - (cursor + divider_gap * 2.0 + 1.5 + pad_right);
        if remaining_for_body >= 36.0 {
            let fitted = truncate_vector_text(&body_raw, body_fs, remaining_for_body);
            if !fitted.is_empty() {
                cursor += divider_gap;
                divider_rel = Some(cursor);
                cursor += 1.5 + divider_gap;
                body_x_rel = cursor;
                cursor += measure_vector_text(&fitted, body_fs);
                body_text = fitted;
            }
        }
    }

    let pill_w = (cursor + pad_right).clamp(112.0, max_pill_w);
    let x = (mon_x + (mon_w - pill_w) * 0.5).clamp(
        mon_x + 12.0,
        (mon_x + mon_w - pill_w - 12.0).max(mon_x + 12.0),
    );
    let mut y = mon_y + 18.0;

    // Never visually collide with the top-center Stop / physical-F8 control pill when active.
    if let Some(ctrl) = avoid_control_pill {
        let horiz_overlap = x < ctrl.right as f32 + 6.0 && (x + pill_w) > ctrl.left as f32 - 6.0;
        let vert_overlap = y < ctrl.bottom as f32 + 4.0 && (y + pill_h) > ctrl.top as f32 - 4.0;
        if horiz_overlap && vert_overlap {
            let stacked_y = ctrl.bottom as f32 + 8.0;
            let max_y = (mon_y + mon_h - pill_h - 8.0).max(mon_y + 8.0);
            y = stacked_y.min(max_y);
        }
    }

    Some(CaptionBannerLayout {
        x,
        y,
        w: pill_w,
        h: pill_h,
        header_text,
        header_x: x + header_x_rel,
        queue_pill: queue_rel.map(|(qx, qw, lbl)| (x + qx, qw, lbl)),
        divider_x: divider_rel.map(|dx| x + dx),
        body_text,
        body_x: x + body_x_rel,
    })
}

/// Computes the top-of-monitor live caption banner rectangle `(x, y, width, height)` in
/// overlay-local coordinates, centered at `y = primary_monitor_top + 18 px` (or stacked cleanly
/// below the Stop/F8 pill when `avoid_control_pill` overlaps).
pub fn compute_caption_banner_rect(
    origin_x: i32,
    origin_y: i32,
    frame_width: u32,
    frame_height: u32,
    banner: &OverlayCaptionBanner,
    avoid_control_pill: Option<HitRect>,
) -> Option<(f32, f32, f32, f32)> {
    let monitor_rect = primary_monitor_rect_in_frame(origin_x, origin_y, frame_width, frame_height);
    let layout = layout_caption_banner(monitor_rect, banner, avoid_control_pill)?;
    Some((layout.x, layout.y, layout.w, layout.h))
}

fn draw_caption_banner_in_monitor(
    pixmap: &mut Pixmap,
    monitor_rect: (f32, f32, f32, f32),
    banner: &OverlayCaptionBanner,
    alpha: f32,
    avoid_control_pill: Option<HitRect>,
) {
    let Some(layout) = layout_caption_banner(monitor_rect, banner, avoid_control_pill) else {
        return;
    };
    let x = layout.x;
    let y = layout.y;
    let w = layout.w;
    let h = layout.h;
    let radius = h * 0.5;

    // 1. Soft dark drop shadow for clean legibility over bright apps & dark games alike
    if let Some(shadow) = rounded_rect_path(x - 1.5, y + 3.0, w + 3.0, h + 1.5, radius + 1.5) {
        let sp = paint_scaled([0x00, 0x00, 0x00, 0x7A], alpha);
        pixmap.fill_path(&shadow, &sp, FillRule::Winding, Transform::identity(), None);
    }

    // 2. Matte neutral dark pill body + subtle upper specular sheen + crisp accent border
    if let Some(pill) = rounded_rect_path(x, y, w, h, radius) {
        let bg = paint_scaled(overlay_tokens::PANEL_CARD, alpha);
        pixmap.fill_path(&pill, &bg, FillRule::Winding, Transform::identity(), None);

        if let Some(sheen) = rounded_rect_path(x + 2.0, y + 1.5, w - 4.0, h * 0.44, radius * 0.55) {
            let sheen_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x10], alpha);
            pixmap.fill_path(
                &sheen,
                &sheen_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }

        let border_color = if banner.active {
            [0xF9, 0x73, 0x16, 0xB8]
        } else {
            [0x33, 0x33, 0x33, 0xD8]
        };
        let border = paint_scaled(border_color, alpha);
        let stroke = Stroke {
            width: 1.35,
            ..Default::default()
        };
        pixmap.stroke_path(&pill, &border, &stroke, Transform::identity(), None);
    }

    // 3. Glowing Strike Orange status dot
    let dot_cx = x + 16.5;
    let dot_cy = y + h * 0.5;
    let dot_col = if banner.active {
        companion::STRIKE_ORANGE
    } else {
        [0xF9, 0x73, 0x16, 0xCC]
    };
    if let Some(glow) = PathBuilder::from_circle(dot_cx, dot_cy, 6.4) {
        let gp = paint_scaled([dot_col[0], dot_col[1], dot_col[2], 0x48], alpha);
        pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
    }
    if let Some(dot) = PathBuilder::from_circle(dot_cx, dot_cy, 3.6) {
        let dp = paint_scaled(dot_col, alpha);
        pixmap.fill_path(&dot, &dp, FillRule::Winding, Transform::identity(), None);
    }

    // 4. Crisp header text ("SkyStrike" or active phase header)
    let header_fs = 13.0_f32;
    let header_y = y + (h - header_fs) * 0.5 + 0.5;
    draw_vector_text(
        pixmap,
        &layout.header_text,
        layout.header_x,
        header_y,
        header_fs,
        scale_alpha(overlay_tokens::TEXT_PRIMARY, alpha),
    );

    // 5. Optional compact `Queue · N` pill when tasks are queued
    if let Some((qx, qw, q_label)) = &layout.queue_pill {
        let qh = 22.0_f32;
        let qy = y + (h - qh) * 0.5;
        if let Some(qpath) = rounded_rect_path(*qx, qy, *qw, qh, qh * 0.5) {
            let qbg = paint_scaled([0xF9, 0x73, 0x16, 0x38], alpha);
            pixmap.fill_path(&qpath, &qbg, FillRule::Winding, Transform::identity(), None);
            let qborder = paint_scaled([0xF9, 0x73, 0x16, 0xCC], alpha);
            let qstroke = Stroke {
                width: 1.0,
                ..Default::default()
            };
            pixmap.stroke_path(&qpath, &qborder, &qstroke, Transform::identity(), None);
        }
        let qfs = 11.2_f32;
        draw_vector_text(
            pixmap,
            q_label,
            *qx + 8.0,
            qy + (qh - qfs) * 0.5 + 0.5,
            qfs,
            scale_alpha([0xFF, 0xED, 0xD5, 0xFF], alpha),
        );
    }

    // 6. Hairline divider + live transcript / thinking / reply caption text
    if let Some(dx) = layout.divider_x {
        let mut pb = PathBuilder::new();
        pb.move_to(dx, y + 9.0);
        pb.line_to(dx, y + h - 9.0);
        if let Some(line) = pb.finish() {
            let div_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x34], alpha);
            let div_stroke = Stroke {
                width: 1.2,
                line_cap: LineCap::Round,
                ..Default::default()
            };
            pixmap.stroke_path(&line, &div_paint, &div_stroke, Transform::identity(), None);
        }
    }
    if !layout.body_text.is_empty() {
        let body_fs = 12.8_f32;
        let body_y = y + (h - body_fs) * 0.5 + 0.5;
        draw_vector_text(
            pixmap,
            &layout.body_text,
            layout.body_x,
            body_y,
            body_fs,
            scale_alpha(overlay_tokens::TEXT_SECONDARY, alpha),
        );
    }
}

fn draw_unified_top_bar(
    pixmap: &mut Pixmap,
    layout: &UnifiedTopBarLayout,
    listening: bool,
    active: bool,
    confirmation_context: Option<&str>,
    banner_active: bool,
    now_s: f64,
) {
    let x = layout.container.left as f32;
    let y = layout.container.top as f32;
    let w = (layout.container.right - layout.container.left) as f32;
    let h = (layout.container.bottom - layout.container.top) as f32;
    let radius = h * 0.5;

    // 1. Soft dark drop shadow for crisp separation on bright or dark desktops
    if let Some(shadow) = rounded_rect_path(x - 1.5, y + 3.0, w + 3.0, h + 1.5, radius + 1.5) {
        let sp = paint_rgba([0x00, 0x00, 0x00, 0x82]);
        pixmap.fill_path(&shadow, &sp, FillRule::Winding, Transform::identity(), None);
    }

    // 2. Unified Spotify Matte Neutral Dark top bar body + upper sheen + phase-aware rim border
    if let Some(shell) = rounded_rect_path(x, y, w, h, radius) {
        let bg = paint_rgba(overlay_tokens::PANEL_CARD);
        pixmap.fill_path(&shell, &bg, FillRule::Winding, Transform::identity(), None);

        if let Some(sheen) = rounded_rect_path(x + 2.5, y + 1.5, w - 5.0, h * 0.44, radius * 0.55) {
            let sheen_paint = paint_rgba([0xFF, 0xFF, 0xFF, 0x12]);
            pixmap.fill_path(
                &sheen,
                &sheen_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }

        let border_color = if listening {
            [0xF5, 0x9E, 0x0B, 0xC8]
        } else if active {
            [0xF9, 0x73, 0x16, 0xC8]
        } else {
            [0x33, 0x33, 0x33, 0xE0]
        };
        let border = paint_rgba(border_color);
        let stroke = Stroke {
            width: 1.35,
            ..Default::default()
        };
        pixmap.stroke_path(&shell, &border, &stroke, Transform::identity(), None);
    }

    // 2b. Left 6-dot drag grip handle (HTCLIENT -> DragBar; double-click resets to top-center)
    {
        let gx = (layout.drag_handle.left + layout.drag_handle.right) as f32 * 0.5;
        let gy = (layout.drag_handle.top + layout.drag_handle.bottom) as f32 * 0.5;
        let dot_paint = paint_rgba([0xB3, 0xB3, 0xB3, 0xB8]);
        for dx in [-2.6_f32, 2.6_f32] {
            for dy in [-5.2_f32, 0.0_f32, 5.2_f32] {
                if let Some(dot) = PathBuilder::from_circle(gx + dx, gy + dy, 1.25) {
                    pixmap.fill_path(
                        &dot,
                        &dot_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
    }

    // 3. Left interactive TALK / PAUSE pill button (HTCLIENT -> ToggleTalkClicked)
    {
        let bx = layout.talk_button.left as f32;
        let by = layout.talk_button.top as f32;
        let bw = (layout.talk_button.right - layout.talk_button.left) as f32;
        let bh = (layout.talk_button.bottom - layout.talk_button.top) as f32;
        let br = bh * 0.5;
        let (glow_col, fill_col, label) = if listening {
            (
                [0xF5, 0x9E, 0x0B, 0x44],
                [0xF5, 0x9E, 0x0B, 0xF8],
                localized(Pill::PillPause),
            )
        } else {
            (
                [0xF9, 0x73, 0x16, 0x46],
                [0xF9, 0x73, 0x16, 0xF8],
                if crate::text_measure::locale() == skystrike_core::i18n::Locale::En {
                    "TALK"
                } else {
                    localized(Pill::PillResume)
                },
            )
        };
        if let Some(glow) = rounded_rect_path(bx - 1.5, by - 1.0, bw + 3.0, bh + 2.0, br + 1.0) {
            let gp = paint_rgba(glow_col);
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(btn) = rounded_rect_path(bx, by, bw, bh, br) {
            let fp = paint_rgba(fill_col);
            pixmap.fill_path(&btn, &fp, FillRule::Winding, Transform::identity(), None);
            if let Some(hi) = rounded_rect_path(bx + 2.0, by + 1.2, bw - 4.0, bh * 0.42, br * 0.6) {
                let hp = paint_rgba([0xFF, 0xFF, 0xFF, 0x26]);
                pixmap.fill_path(&hi, &hp, FillRule::Winding, Transform::identity(), None);
            }
        }

        let ink = overlay_tokens::STRIKE_ORANGE_INK;
        let ink_paint = paint_rgba(ink);
        let cy = by + bh * 0.5;
        let label = if bw < 40. { "" } else { label };
        let label_fs = fit_label(label, bw - 23., 11.6);
        let label_w = measure_vector_text(label, label_fs);
        let icon_w = 9.0_f32;
        let icon_gap = if label.is_empty() { 0.0 } else { 6.0 };
        let content_x = bx + (bw - (icon_w + icon_gap + label_w)) * 0.5;

        if listening {
            // Two crisp vertical pause bars
            if let Some(bar1) = rounded_rect_path(content_x, cy - 4.8, 2.8, 9.6, 1.0) {
                pixmap.fill_path(
                    &bar1,
                    &ink_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
            if let Some(bar2) = rounded_rect_path(content_x + 5.6, cy - 4.8, 2.8, 9.6, 1.0) {
                pixmap.fill_path(
                    &bar2,
                    &ink_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        } else {
            // Crisp play triangle icon
            let mut tri = PathBuilder::new();
            tri.move_to(content_x + 0.5, cy - 4.8);
            tri.line_to(content_x + 8.8, cy);
            tri.line_to(content_x + 0.5, cy + 4.8);
            tri.close();
            if let Some(path) = tri.finish() {
                pixmap.fill_path(
                    &path,
                    &ink_paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }

        draw_vector_text(
            pixmap,
            label,
            content_x + icon_w + icon_gap,
            by + (bh - label_fs) * 0.5 + 0.4,
            label_fs,
            ink,
        );
    }

    // 4. Optional crimson STOP ESCx2 pill button (HTCLIENT -> StopClicked)
    if let Some(stop) = layout.stop_button {
        let sx = stop.left as f32;
        let sy = stop.top as f32;
        let sw = (stop.right - stop.left) as f32;
        let sh = (stop.bottom - stop.top) as f32;
        let sr = sh * 0.5;
        if let Some(spath) = rounded_rect_path(sx, sy, sw, sh, sr) {
            let sp = paint_rgba([0xDC, 0x26, 0x26, 0xF6]);
            pixmap.fill_path(&spath, &sp, FillRule::Winding, Transform::identity(), None);
            if let Some(hi) = rounded_rect_path(sx + 2.0, sy + 1.2, sw - 4.0, sh * 0.4, sr * 0.6) {
                let hp = paint_rgba([0xFF, 0xFF, 0xFF, 0x18]);
                pixmap.fill_path(&hi, &hp, FillRule::Winding, Transform::identity(), None);
            }
            let sb = paint_rgba([0xF8, 0x71, 0x71, 0x88]);
            let stroke = Stroke {
                width: 1.0,
                ..Default::default()
            };
            pixmap.stroke_path(&spath, &sb, &stroke, Transform::identity(), None);
        }
        let stop_label = &if sw < 70. {
            localized(Pill::PillStop).to_owned()
        } else {
            stop_label()
        };
        let stop_fs = fit_label(stop_label, sw - 10., 11.2);
        let stop_tw = measure_vector_text(stop_label, stop_fs);
        draw_vector_text(
            pixmap,
            stop_label,
            sx + (sw - stop_tw) * 0.5,
            sy + (sh - stop_fs) * 0.5 + 0.4,
            stop_fs,
            [0xFF, 0xFF, 0xFF, 0xFF],
        );
    }

    // 5. Optional orange non-clickable PRESS F8 confirmation badge (HTTRANSPARENT)
    if let Some(confirm) = layout.confirm_button {
        let cx = confirm.left as f32;
        let cy = confirm.top as f32;
        let cw = (confirm.right - confirm.left) as f32;
        let ch = (confirm.bottom - confirm.top) as f32;
        if let Some(cpath) = rounded_rect_path(cx, cy, cw, ch, ch * 0.5) {
            let cp = paint_rgba([0xF9, 0x73, 0x16, 0xF8]);
            pixmap.fill_path(&cpath, &cp, FillRule::Winding, Transform::identity(), None);
            let max_chars = ((confirm.right - confirm.left - 20) / 7).max(8) as usize;
            let label = format_confirm_indicator_label(confirmation_context, max_chars);
            draw_bitmap_text(
                pixmap,
                &label,
                confirm.left + 10,
                confirm.top + ((confirm.bottom - confirm.top - 7) / 2).max(1),
                overlay_tokens::STRIKE_ORANGE_INK,
            );
        }
    }

    // 6. Hairline divider between interactive controls and live status/reply readout
    if !layout.phase_label.is_empty() {
        let mut pb = PathBuilder::new();
        pb.move_to(layout.controls_divider_x, y + 9.0);
        pb.line_to(layout.controls_divider_x, y + h - 9.0);
        if let Some(line) = pb.finish() {
            let dp = paint_rgba([0xFF, 0xFF, 0xFF, 0x2E]);
            let ds = Stroke {
                width: 1.2,
                line_cap: LineCap::Round,
                ..Default::default()
            };
            pixmap.stroke_path(&line, &dp, &ds, Transform::identity(), None);
        }
    }

    // 7. Phase status dot + phase label
    if !layout.phase_label.is_empty() {
        let (dot_cx, dot_cy) = layout.status_dot_center;
        let dot_col = if listening {
            [0xF5, 0x9E, 0x0B, 0xFF]
        } else if active {
            companion::STRIKE_ORANGE
        } else {
            overlay_tokens::STRIKE_ORANGE
        };
        if let Some(glow) = PathBuilder::from_circle(dot_cx, dot_cy, 6.2) {
            let gp = paint_rgba([dot_col[0], dot_col[1], dot_col[2], 0x48]);
            pixmap.fill_path(&glow, &gp, FillRule::Winding, Transform::identity(), None);
        }
        if let Some(dot) = PathBuilder::from_circle(dot_cx, dot_cy, 3.5) {
            let dp = paint_rgba(dot_col);
            pixmap.fill_path(&dot, &dp, FillRule::Winding, Transform::identity(), None);
        }

        let phase_fs = 12.6_f32;
        draw_vector_text(
            pixmap,
            &layout.phase_label,
            layout.phase_x,
            y + (h - phase_fs) * 0.5 + 0.5,
            phase_fs,
            overlay_tokens::TEXT_PRIMARY,
        );
    }

    // 8. Optional Queue · N badge
    if let Some((qx, qw, q_label)) = &layout.queue_pill {
        let qh = 22.0_f32;
        let qy = y + (h - qh) * 0.5;
        if let Some(qpath) = rounded_rect_path(*qx, qy, *qw, qh, qh * 0.5) {
            let qbg = paint_rgba([0xF9, 0x73, 0x16, 0x38]);
            pixmap.fill_path(&qpath, &qbg, FillRule::Winding, Transform::identity(), None);
            let qborder = paint_rgba([0xF9, 0x73, 0x16, 0xCC]);
            let qstroke = Stroke {
                width: 1.0,
                ..Default::default()
            };
            pixmap.stroke_path(&qpath, &qborder, &qstroke, Transform::identity(), None);
        }
        let qfs = 11.0_f32;
        draw_vector_text(
            pixmap,
            q_label,
            *qx + 8.0,
            qy + (qh - qfs) * 0.5 + 0.5,
            qfs,
            [0xFF, 0xED, 0xD5, 0xFF],
        );
    }

    // 9. Optional inline reply hairline divider + short live SkyStrike reply text
    if let Some(dx) = layout.reply_divider_x
        && layout.inline_reply_alpha > 0.002
    {
        let mut pb = PathBuilder::new();
        pb.move_to(dx, y + 9.5);
        pb.line_to(dx, y + h - 9.5);
        if let Some(line) = pb.finish() {
            let dp = paint_scaled([0xFF, 0xFF, 0xFF, 0x34], layout.inline_reply_alpha);
            let ds = Stroke {
                width: 1.2,
                line_cap: LineCap::Round,
                ..Default::default()
            };
            pixmap.stroke_path(&line, &dp, &ds, Transform::identity(), None);
        }
    }
    if !layout.inline_reply.is_empty() && layout.inline_reply_alpha > 0.002 {
        let body_fs = 12.6_f32;
        draw_vector_text(
            pixmap,
            &layout.inline_reply,
            layout.inline_reply_x,
            y + (h - body_fs) * 0.5 + 0.5,
            body_fs,
            scale_alpha(overlay_tokens::TEXT_SECONDARY, layout.inline_reply_alpha),
        );
    }

    // 10. Optional attached sleek Pokémon-style paged dialogue box (auto-flips above when near bottom)
    if let Some(drawer) = &layout.reply_drawer
        && drawer.alpha > 0.002
    {
        draw_reply_drawer(pixmap, drawer, banner_active, now_s);
    }
}

fn draw_reply_drawer(pixmap: &mut Pixmap, drawer: &ReplyDrawerLayout, active: bool, now_s: f64) {
    let alpha = drawer.alpha;
    let x = drawer.rect.left as f32;
    let y = drawer.rect.top as f32;
    let w = (drawer.rect.right - drawer.rect.left) as f32;
    let h = (drawer.rect.bottom - drawer.rect.top) as f32;
    let radius = 14.0_f32.min(h * 0.45);

    if let Some(shadow) = rounded_rect_path(x - 1.5, y + 2.5, w + 3.0, h + 1.5, radius + 1.5) {
        let sp = paint_scaled([0x00, 0x00, 0x00, 0x6E], alpha);
        pixmap.fill_path(&shadow, &sp, FillRule::Winding, Transform::identity(), None);
    }

    if let Some(panel) = rounded_rect_path(x, y, w, h, radius) {
        let bg = paint_scaled(overlay_tokens::PANEL_CARD, alpha);
        pixmap.fill_path(&panel, &bg, FillRule::Winding, Transform::identity(), None);

        if let Some(sheen) = rounded_rect_path(
            x + 2.0,
            y + 1.5,
            w - 4.0,
            (h * 0.30).min(18.0),
            radius * 0.6,
        ) {
            let sheen_paint = paint_scaled([0xFF, 0xFF, 0xFF, 0x0D], alpha);
            pixmap.fill_path(
                &sheen,
                &sheen_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }

        let border_col = if active || drawer.total_pages > 1 {
            [0xF9, 0x73, 0x16, 0xAA]
        } else {
            [0x33, 0x33, 0x33, 0xCC]
        };
        let border = paint_scaled(border_col, alpha);
        let stroke = Stroke {
            width: 1.25,
            ..Default::default()
        };
        pixmap.stroke_path(&panel, &border, &stroke, Transform::identity(), None);
    }

    // Subtle left Strike Orange accent rail inside the Pokémon dialogue frame
    if let Some(rail) = rounded_rect_path(x + 10.0, y + 9.0, 2.4, (h - 18.0).max(8.0), 1.2) {
        let rp = paint_scaled([0xF9, 0x73, 0x16, 0xD8], alpha);
        pixmap.fill_path(&rail, &rp, FillRule::Winding, Transform::identity(), None);
    }

    let drawer_fs = 12.4_f32;
    let line_h = 18.0_f32;
    let text_x = x + 20.0;
    let text_col = scale_alpha(overlay_tokens::TEXT_PRIMARY, alpha);
    for (idx, line) in drawer.lines.iter().enumerate() {
        let line_y = y + 9.0 + idx as f32 * line_h + (line_h - drawer_fs) * 0.5;
        draw_vector_text(pixmap, line, text_x, line_y, drawer_fs, text_col);
    }

    // Pokémon-style page badge + bouncing Strike Orange ▼ triangle when multi-page!
    if drawer.total_pages > 1
        && let Some(btn) = drawer.next_page_button
    {
        let bx = btn.left as f32;
        let by = btn.top as f32;
        let bw = (btn.right - btn.left) as f32;
        let bh = (btn.bottom - btn.top) as f32;
        if let Some(pill) = rounded_rect_path(bx, by, bw, bh, bh * 0.5) {
            let pbg = paint_scaled([0xF9, 0x73, 0x16, 0x2E], alpha);
            pixmap.fill_path(&pill, &pbg, FillRule::Winding, Transform::identity(), None);
            let pborder = paint_scaled([0xF9, 0x73, 0x16, 0xB8], alpha);
            let ps = Stroke {
                width: 1.0,
                ..Default::default()
            };
            pixmap.stroke_path(&pill, &pborder, &ps, Transform::identity(), None);
        }
        let page_lbl = format!("{}/{}", drawer.page_index + 1, drawer.total_pages);
        let pfs = 10.6_f32;
        draw_vector_text(
            pixmap,
            &page_lbl,
            bx + 9.0,
            by + (bh - pfs) * 0.5 + 0.4,
            pfs,
            scale_alpha([0xFF, 0xED, 0xD5, 0xFF], alpha),
        );

        // Classic bouncing Pokémon ▼ prompt triangle
        let bob = (now_s * 6.8).sin() as f32 * 2.0;
        let tx = bx + bw - 13.5;
        let ty = by + bh * 0.5 - 2.4 + bob;
        let mut tri = PathBuilder::new();
        tri.move_to(tx - 4.4, ty);
        tri.line_to(tx + 4.4, ty);
        tri.line_to(tx, ty + 5.6);
        tri.close();
        if let Some(path) = tri.finish() {
            let tp = paint_scaled([0xF9, 0x73, 0x16, 0xFF], alpha);
            pixmap.fill_path(&path, &tp, FillRule::Winding, Transform::identity(), None);
        }
    }
}

const QUESTION_MARK: [u8; 7] = [0x0e, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04];

// Drag labels are checked before UIA whitespace is normalized to spaces.
pub(crate) fn supports_label(label: &str) -> bool {
    label
        .chars()
        .all(|ch| ch.is_whitespace() || glyph_rows(ch).is_some())
}

/// Compact 5x7 bitmap font for overlay badges and pill labels.
fn glyph_rows(ch: char) -> Option<[u8; 7]> {
    Some(match ch {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        // Case is part of the approved payload, including in escape sequences.
        'a' => [0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e],
        'c' => [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e],
        'd' => [0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f],
        'e' => [0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e],
        'f' => [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0f, 0x11, 0x11, 0x0f, 0x01, 0x0e],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0c],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'm' => [0x00, 0x00, 0x1a, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e],
        'p' => [0x00, 0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10],
        'q' => [0x00, 0x0d, 0x13, 0x11, 0x0f, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0f, 0x10, 0x0e, 0x01, 0x1e],
        't' => [0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a],
        'x' => [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e],
        'z' => [0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x02, 0x01],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '·' => [0x00, 0x00, 0x04, 0x0e, 0x04, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '#' => [0x0a, 0x1f, 0x0a, 0x0a, 0x1f, 0x0a, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
        ']' => [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '"' => [0x0a, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => QUESTION_MARK,
        '&' => [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d],
        '=' => [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        ' ' => [0; 7],
        _ => return None,
    })
}

fn draw_bitmap_text(pixmap: &mut Pixmap, text: &str, x: i32, y: i32, color: [u8; 4]) {
    if !text.is_ascii() && crate::text_measure::draw(pixmap, text, x as f32, y as f32, 10., color) {
        return;
    }
    let paint = paint_rgba(color);
    let mut cursor_x = x;
    for ch in text.chars() {
        let rows = glyph_rows(ch).unwrap_or(QUESTION_MARK);
        for (ry, bits) in rows.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 == 1
                    && let Some(rect) =
                        Rect::from_xywh((cursor_x + col) as f32, (y + ry as i32) as f32, 1.0, 1.0)
                {
                    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
                }
            }
        }
        cursor_x += 7;
    }
}

/// Shared overlay scene state replicated to the native Win32 layered window thread.
#[derive(Debug, Clone)]
pub struct OverlaySceneState {
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: u32,
    pub height: u32,
    pub annotations: Vec<OverlayAnnotation>,
    pub timed_annotations: Vec<TimedAnnotation>,
    pub badges: Vec<NumberBadge>,
    pub badge_targets: Vec<BadgeTarget>,
    pub buddy: BuddyState,
    pub caption_banner: Option<(OverlayCaptionBanner, Instant)>,
    pub top_bar_always_visible: bool,
    pub top_bar_pos: Option<(i32, i32)>,
    pub dialogue_manual_page: Option<(usize, Instant)>,
    pub top_bar_listening: bool,
    pub top_bar_active: bool,
    pub show_pill: bool,
    pub show_confirm: bool,
    pub prompt_id: Option<u64>,
    pub confirmation_context: Option<String>,
    pub status_label: String,
    pub capture_excluded: bool,
}

impl Default for OverlaySceneState {
    fn default() -> Self {
        Self {
            origin_x: 0,
            origin_y: 0,
            width: 1920,
            height: 1080,
            annotations: Vec::new(),
            timed_annotations: Vec::new(),
            badges: Vec::new(),
            badge_targets: Vec::new(),
            buddy: BuddyState::default(),
            caption_banner: None,
            top_bar_always_visible: false,
            top_bar_pos: None,
            dialogue_manual_page: None,
            top_bar_listening: false,
            top_bar_active: false,
            show_pill: false,
            show_confirm: false,
            prompt_id: None,
            confirmation_context: None,
            status_label: String::from("READY"),
            capture_excluded: false,
        }
    }
}

impl OverlaySceneState {
    fn complete_prompt(&self) -> Option<(u64, HitRect)> {
        let id = self.prompt_id.filter(|&id| id != 0)?;
        let context = self.confirmation_context.as_deref()?;
        if !self.show_pill || !self.show_confirm || context.trim().is_empty() {
            return None;
        }
        let monitor_rect =
            primary_monitor_rect_in_frame(self.origin_x, self.origin_y, self.width, self.height);
        let (container, button) = if self.top_bar_always_visible {
            let layout = compute_unified_top_bar_layout(
                monitor_rect,
                self.top_bar_listening,
                self.top_bar_active,
                self.show_pill,
                true,
                Some(context),
                &self.status_label,
                self.caption_banner.as_ref().map(|(b, _)| (b, 0.0)),
            )?;
            (layout.container, layout.confirm_button?)
        } else {
            let pill = PillLayout::compute_in_monitor(monitor_rect, true, Some(context))?;
            (pill.container, pill.confirm_button?)
        };
        let limit = ((button.right - button.left - 20) / 7) as usize;
        let label = format_confirm_indicator_label(Some(context), limit);
        (container.left >= 0
            && container.right <= self.width as i32
            && container.bottom <= self.height as i32
            && label == format!("{CONFIRM_PREFIX} · {context}"))
        .then_some((id, container))
    }

    fn badge_generation(&self) -> Option<u64> {
        let generation = self.badge_targets.first()?.snapshot_generation;
        // A monitor change can leave old positions outside the new frame.
        // Use the same clipping rule as the renderer and hit test.
        (generation != 0
            && self.badge_targets.len() == self.badges.len()
            && self.badge_targets.iter().zip(&self.badges).all(|(t, b)| {
                t.snapshot_generation == generation
                    && &t.badge == b
                    && badge_rect_in_frame(b, self.origin_x, self.origin_y, self.width, self.height)
                        .is_some()
            }))
        .then_some(generation)
    }

    /// Computes the next animation timer interval (ms), or `None` when completely idle/hidden
    /// so the overlay thread blocks at 0% CPU in `GetMessageW`.
    #[cfg(test)]
    pub(crate) fn desired_animation_timer_ms(&self, now_s: f64) -> Option<u32> {
        self.desired_animation_timer_ms_at(now_s, Instant::now())
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn desired_animation_timer_ms_at(
        &self,
        now_s: f64,
        now_instant: Instant,
    ) -> Option<u32> {
        let mut best_ms: Option<u32> = self.buddy.desired_tick_ms(now_s);
        let mut fold_ms = |ms: u32| {
            best_ms = Some(match best_ms {
                Some(cur) => cur.min(ms),
                None => ms,
            });
        };

        if self
            .timed_annotations
            .iter()
            .any(|item| item.needs_fast_tick(now_s))
        {
            fold_ms(16);
        } else {
            for item in &self.timed_annotations {
                if !item.is_expired(now_s) {
                    let wait = item.seconds_until_fade_start(now_s);
                    fold_ms(((wait * 1000.0).ceil() as u32).clamp(16, 60_000));
                }
            }
        }

        if let Some((banner, updated_at)) = &self.caption_banner
            && !(banner.header.trim().is_empty()
                && banner.text.trim().is_empty()
                && banner.queue_count == 0)
        {
            let age_s = now_instant
                .saturating_duration_since(*updated_at)
                .as_secs_f64();
            let text_len = banner.text.chars().count();
            let is_drawer =
                self.top_bar_always_visible && text_len > UNIFIED_INLINE_REPLY_MAX_CHARS;
            let approx_pages = if is_drawer {
                (text_len / 160).saturating_add(1).min(8)
            } else {
                1
            };
            let extra_hold = if approx_pages > 1 {
                (approx_pages - 1) as f64 * (1.8 + POKEMON_PAGE_HOLD_S) + 2.0
            } else {
                0.0
            };
            let hold_s = CAPTION_BANNER_HOLD_S + extra_hold;
            let lifetime_s = hold_s + CAPTION_BANNER_FADE_S;

            if is_drawer {
                let manual_typing = self.dialogue_manual_page.is_some_and(|(_, started)| {
                    now_instant.saturating_duration_since(started).as_secs_f64() < 2.2
                });
                let still_visible = banner.active || age_s < lifetime_s;
                if still_visible && (manual_typing || approx_pages > 1 || age_s < 2.6) {
                    fold_ms(33);
                }
            }
            if !banner.active && age_s < lifetime_s {
                if age_s >= hold_s - 0.04 {
                    fold_ms(16);
                } else {
                    let wait = (hold_s - age_s).max(0.0);
                    fold_ms(((wait * 1000.0).ceil() as u32).clamp(16, 60_000));
                }
            }
        }

        best_ms
    }
}

type ActionWaker = Arc<dyn Fn() + Send + Sync>;

/// Converts an overlay-local [`HitRect`] into a [`ScreenRect`] for [`PriorStop`] tracking.
fn hit_rect_to_screen_rect(rect: HitRect) -> Option<ScreenRect> {
    let width = rect.right.saturating_sub(rect.left);
    let height = rect.bottom.saturating_sub(rect.top);
    if width <= 0 || height <= 0 {
        None
    } else {
        Some(ScreenRect {
            x: rect.left,
            y: rect.top,
            width: width as u32,
            height: height as u32,
        })
    }
}

/// Extracts the active Stop-button rectangle (in overlay-local coordinates) for a presented scene.
pub fn active_stop_rect_in_scene(
    st: &OverlaySceneState,
    rendered_top_bar: Option<&UnifiedTopBarLayout>,
) -> Option<ScreenRect> {
    if st.top_bar_always_visible {
        return rendered_top_bar
            .and_then(|bar| bar.stop_button)
            .and_then(hit_rect_to_screen_rect);
    }
    if st.show_pill {
        let monitor_rect =
            primary_monitor_rect_in_frame(st.origin_x, st.origin_y, st.width, st.height);
        return PillLayout::compute_in_monitor(
            monitor_rect,
            st.show_confirm,
            st.confirmation_context.as_deref(),
        )
        .and_then(|pill| hit_rect_to_screen_rect(pill.stop_button));
    }
    None
}

/// Hit-tests a presented overlay scene and falls back to the 8-entry `250 ms` [`PriorStop`] ring
/// so in-flight clicks targeting a Stop button displaced by a DPI or layout shift still stop safely.
pub fn hit_test_presented_with_prior_stop(
    st: &OverlaySceneState,
    rendered_top_bar: Option<&UnifiedTopBarLayout>,
    prior_stop: &PriorStop,
    local_x: i32,
    local_y: i32,
    now_ms: u64,
) -> OverlayAction {
    let direct = if st.top_bar_always_visible {
        if let Some(bar) = rendered_top_bar {
            let action = bar.hit_test(local_x, local_y);
            if action != OverlayAction::None {
                action
            } else {
                hit_test_badges(
                    st.width,
                    st.height,
                    st.origin_x,
                    st.origin_y,
                    &st.badges,
                    local_x,
                    local_y,
                )
            }
        } else {
            hit_test_badges(
                st.width,
                st.height,
                st.origin_x,
                st.origin_y,
                &st.badges,
                local_x,
                local_y,
            )
        }
    } else {
        hit_test_scene(
            st.width,
            st.height,
            st.origin_x,
            st.origin_y,
            st.show_pill,
            st.show_confirm,
            st.confirmation_context.as_deref(),
            &st.badges,
            local_x,
            local_y,
        )
    };
    if direct != OverlayAction::None {
        return direct;
    }
    if prior_stop.hit_test(local_x, local_y, now_ms).is_stop() {
        return OverlayAction::StopClicked;
    }
    OverlayAction::None
}

/// Handle to a running or headless SkyStrike per-monitor click-through layered overlay session.
pub struct OverlaySession {
    state: Arc<Mutex<OverlaySceneState>>,
    displayed: Arc<Mutex<OverlaySceneState>>,
    prior_stop: Arc<Mutex<PriorStop>>,
    actions: Arc<Mutex<Vec<OverlayAction>>>,
    action_waker: Arc<Mutex<Option<ActionWaker>>>,
    has_action_waker: AtomicBool,
    shutdown: Arc<AtomicBool>,
    redraw_count: Arc<AtomicU64>,
    started_at: Instant,
    #[cfg(windows)]
    worker_done: Arc<AtomicBool>,
    #[cfg(windows)]
    redraw_hwnd: Arc<Mutex<Option<isize>>>,
    #[cfg(windows)]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl OverlaySession {
    /// Starts an overlay session. If `spawn_native_window` is true on Windows, creates a real
    /// click-through `WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`
    /// window backed by `UpdateLayeredWindowIndirect` and verified `WDA_EXCLUDEFROMCAPTURE`.
    pub fn start(width: u32, height: u32, spawn_native_window: bool) -> Self {
        let started_at = Instant::now();
        let state = Arc::new(Mutex::new(OverlaySceneState {
            width: width.max(1),
            height: height.max(1),
            ..Default::default()
        }));
        let actions = Arc::new(Mutex::new(Vec::new()));
        let action_waker: Arc<Mutex<Option<ActionWaker>>> = Arc::new(Mutex::new(None));
        let displayed = Arc::new(Mutex::new(OverlaySceneState::default()));
        let prior_stop = Arc::new(Mutex::new(PriorStop::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let redraw_count = Arc::new(AtomicU64::new(0));

        #[cfg(windows)]
        {
            let redraw_hwnd = Arc::new(Mutex::new(None));
            let worker_done = Arc::new(AtomicBool::new(!spawn_native_window));
            let thread = if spawn_native_window {
                let s = Arc::clone(&state);
                let shown = Arc::clone(&displayed);
                let ps = Arc::clone(&prior_stop);
                let a = Arc::clone(&actions);
                let waker = Arc::clone(&action_waker);
                let stop = Arc::clone(&shutdown);
                let h = Arc::clone(&redraw_hwnd);
                let done = Arc::clone(&worker_done);
                Some(std::thread::spawn(move || {
                    win_layered::run_layered_overlay_thread(
                        s, shown, ps, a, waker, stop, h, started_at,
                    );
                    done.store(true, Ordering::Release);
                }))
            } else {
                None
            };
            Self {
                state,
                displayed,
                prior_stop,
                actions,
                action_waker,
                has_action_waker: AtomicBool::new(false),
                shutdown,
                redraw_count,
                started_at,
                worker_done,
                redraw_hwnd,
                thread,
            }
        }

        #[cfg(not(windows))]
        {
            let _ = spawn_native_window;
            Self {
                state,
                displayed,
                prior_stop,
                actions,
                action_waker,
                has_action_waker: AtomicBool::new(false),
                shutdown,
                redraw_count,
                started_at,
            }
        }
    }

    /// Returns a clone of the 8-entry `250 ms` displaced Stop-button guard ring.
    pub fn prior_stop_snapshot(&self) -> PriorStop {
        self.prior_stop.lock().clone()
    }

    fn now_s(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    /// Starts an overlay session initialized to the Windows virtual desktop bounds
    /// (`SM_XVIRTUALSCREEN`, `SM_YVIRTUALSCREEN`, `SM_CXVIRTUALSCREEN`, `SM_CYVIRTUALSCREEN`).
    pub fn start_virtual(spawn_native_window: bool) -> Self {
        let (ox, oy, w, h) = virtual_desktop_bounds();
        let session = Self::start(w, h, spawn_native_window);
        session.set_virtual_origin(ox, oy);
        session
    }

    fn visible_scene(&self) -> Option<parking_lot::MutexGuard<'_, OverlaySceneState>> {
        if self.shutdown.load(Ordering::Acquire) {
            return None;
        }
        #[cfg(windows)]
        {
            use windows::Win32::{Foundation::HWND, UI::WindowsAndMessaging::IsWindowVisible};
            let raw = (*self.redraw_hwnd.lock())?;
            if !unsafe { IsWindowVisible(HWND(raw as _)) }.as_bool() {
                return None;
            }
        }
        Some(self.displayed.lock())
    }

    /// Only a successfully presented native scene can authorize bare numbers.
    pub fn displayed_badge_generation(&self) -> Option<u64> {
        self.visible_scene()?.badge_generation()
    }

    pub(crate) fn displayed_confirmation(&self) -> Option<u64> {
        let scene = self.visible_scene()?;
        let (id, pill) = scene.complete_prompt()?;
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::HWND;
            let hwnd = HWND((*self.redraw_hwnd.lock())? as _);
            let region = pill.translated(scene.origin_x, scene.origin_y);
            let bounds = win_layered::window_bounds(hwnd)?;
            if bounds.left != scene.origin_x
                || bounds.top != scene.origin_y
                || bounds.right < region.right
                || bounds.bottom < region.bottom
                || !win_layered::unobscured(hwnd, region, None)
            {
                return None;
            }
        }
        #[cfg(not(windows))]
        let _ = pill;
        Some(id)
    }

    #[cfg(windows)]
    pub(crate) fn banner_unobscured(
        &self,
        hwnd: windows::Win32::Foundation::HWND,
        banner: HitRect,
    ) -> bool {
        use windows::Win32::Foundation::HWND;
        // Our own layered window spans the entire desktop. Only its pill
        // occupies that region, not the transparent backdrop.
        let overlay = self.redraw_hwnd.lock().map(|raw| HWND(raw as _));
        if let Some(overlay) = overlay {
            if hwnd == overlay {
                return false;
            }
            let scene = self.displayed.lock();
            let monitor_rect = primary_monitor_rect_in_frame(
                scene.origin_x,
                scene.origin_y,
                scene.width,
                scene.height,
            );
            let top_container = if scene.top_bar_always_visible {
                compute_unified_top_bar_layout(
                    monitor_rect,
                    scene.top_bar_listening,
                    scene.top_bar_active,
                    scene.show_pill,
                    scene.show_confirm,
                    scene.confirmation_context.as_deref(),
                    &scene.status_label,
                    scene.caption_banner.as_ref().map(|(b, _)| (b, 0.0)),
                )
                .map(|l| l.container)
            } else if scene.show_pill {
                PillLayout::compute_in_monitor(
                    monitor_rect,
                    scene.show_confirm,
                    scene.confirmation_context.as_deref(),
                )
                .map(|p| p.container)
            } else {
                None
            };
            if let Some(container) = top_container
                && banner.obscured_by(
                    true,
                    false,
                    Some(container.translated(scene.origin_x, scene.origin_y)),
                )
            {
                return false;
            }
        }
        win_layered::unobscured(hwnd, banner, overlay)
    }

    /// Update all visible layers together, without rasterizing an unchanged desktop.
    pub fn sync_scene(
        &self,
        annotations: &[OverlayAnnotation],
        badges: &[NumberBadge],
        targets: &[BadgeTarget],
        show_pill: bool,
        show_confirm: bool,
        confirmation_context: Option<&str>,
    ) {
        // Unbound indicators may be drawn but cannot acknowledge a live prompt.
        self.sync_prompt_scene(
            annotations,
            badges,
            targets,
            show_pill,
            show_confirm.then_some(0),
            confirmation_context,
        );
    }

    pub(crate) fn sync_prompt_scene(
        &self,
        annotations: &[OverlayAnnotation],
        badges: &[NumberBadge],
        targets: &[BadgeTarget],
        show_pill: bool,
        prompt_id: Option<u64>,
        confirmation_context: Option<&str>,
    ) {
        let mut state = self.state.lock();
        let show_confirm = prompt_id.is_some();
        if state.annotations == annotations
            && state.badges == badges
            && state.badge_targets == targets
            && state.show_pill == show_pill
            && state.show_confirm == show_confirm
            && state.prompt_id == prompt_id
            && state.confirmation_context.as_deref() == confirmation_context
        {
            return;
        }
        state.annotations = annotations.to_vec();
        state.badges = badges.to_vec();
        state.badge_targets = targets.to_vec();
        state.show_confirm = show_confirm;
        state.prompt_id = prompt_id;
        state.confirmation_context = confirmation_context.map(str::to_owned);
        state.show_pill = show_pill;
        drop(state);
        self.notify_redraw();
    }

    pub fn set_virtual_origin(&self, origin_x: i32, origin_y: i32) {
        let mut state = self.state.lock();
        if state.origin_x == origin_x && state.origin_y == origin_y {
            return;
        }
        state.origin_x = origin_x;
        state.origin_y = origin_y;
        drop(state);
        self.notify_redraw();
    }

    pub fn set_confirmation_context(&self, confirmation_context: Option<String>) {
        let mut state = self.state.lock();
        if state.prompt_id.is_none() && state.confirmation_context == confirmation_context {
            return;
        }
        state.prompt_id = None;
        state.confirmation_context = confirmation_context;
        drop(state);
        self.notify_redraw();
    }

    pub fn set_annotations(&self, annotations: Vec<OverlayAnnotation>) {
        let mut state = self.state.lock();
        if state.annotations == annotations {
            return;
        }
        state.annotations = annotations;
        drop(state);
        self.notify_redraw();
    }

    pub fn set_badges(&self, badges: Vec<NumberBadge>) {
        let mut state = self.state.lock();
        if state.badges == badges && state.badge_targets.is_empty() {
            return;
        }
        state.badges = badges;
        state.badge_targets.clear();
        drop(state);
        self.notify_redraw();
    }

    pub fn set_confirm_visible(&self, visible: bool) {
        let mut state = self.state.lock();
        if state.show_confirm == visible {
            return;
        }
        state.show_confirm = visible;
        drop(state);
        self.notify_redraw();
    }

    /// Sets the living companion cursor's mode and optional floating caption pill text.
    /// Pass `BuddyMode::Hidden` to hide the companion and drop back to 0% idle CPU.
    pub fn set_buddy_mode(&self, mode: BuddyMode, caption: Option<String>) {
        let now_s = self.now_s();
        let mut state = self.state.lock();
        let mode_unchanged = match (state.buddy.mode, mode) {
            (BuddyMode::Listening { mic_level: a }, BuddyMode::Listening { mic_level: b }) => {
                (a - b).abs() < 0.005
            }
            (a, b) => a == b,
        };
        if mode_unchanged && state.buddy.caption == caption {
            return;
        }
        if state.buddy.born_s == 0.0 && mode.is_visible() {
            state.buddy.born_s = now_s;
        }
        state.buddy.set_mode(mode, caption, now_s);
        drop(state);
        self.notify_redraw();
    }

    /// Selects the visual cursor silhouette style rendered by the companion cursor.
    pub fn set_cursor_style(&self, style: CursorStyle) {
        let mut state = self.state.lock();
        if state.buddy.style == style {
            return;
        }
        state.buddy.style = style;
        drop(state);
        self.notify_redraw();
    }

    /// Configures the unified always-on-top interactive top-of-monitor control bar on the primary
    /// monitor. When `always_visible` is `true`, keeps the Talk/Pause + status bar visible even
    /// after `StopAll` while skipping redundant redraws when unchanged.
    pub fn set_top_bar_controls(&self, always_visible: bool, listening: bool, active: bool) {
        let mut state = self.state.lock();
        if state.top_bar_always_visible == always_visible
            && state.top_bar_listening == listening
            && state.top_bar_active == active
        {
            return;
        }
        state.top_bar_always_visible = always_visible;
        state.top_bar_listening = listening;
        state.top_bar_active = active;
        drop(state);
        self.notify_redraw();
    }

    /// Returns `(always_visible, listening, active)` for the unified top-of-monitor bar.
    pub fn top_bar_controls(&self) -> (bool, bool, bool) {
        let st = self.state.lock();
        (
            st.top_bar_always_visible,
            st.top_bar_listening,
            st.top_bar_active,
        )
    }

    /// Installs a one-time wake callback invoked immediately whenever the native overlay queues
    /// a user click (`ToggleTalkClicked`, `StopClicked`, `BadgeClicked`), waking an idle UI loop
    /// with 0% idle polling CPU.
    pub fn set_action_waker_if_unset<F>(&self, waker: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if self.has_action_waker.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.action_waker.lock();
        if guard.is_none() {
            *guard = Some(Arc::new(waker));
            self.has_action_waker.store(true, Ordering::Release);
        }
    }

    /// Sets or resets the persisted screen position `(x, y)` of the draggable floating bar.
    pub fn set_top_bar_pos(&self, pos: Option<(i32, i32)>) {
        let mut state = self.state.lock();
        if state.top_bar_pos == pos {
            return;
        }
        state.top_bar_pos = pos;
        drop(state);
        self.notify_redraw();
    }

    /// Updates the always-on-top top-of-monitor live caption & reply banner.
    /// Skips redundant redraws when the banner contents are unchanged so faded banners never
    /// reset their auto-fade timer when callers resync identical state.
    pub fn set_caption_banner(&self, banner: Option<OverlayCaptionBanner>) {
        let mut state = self.state.lock();
        let current = state.caption_banner.as_ref().map(|(b, _)| b);
        if current == banner.as_ref() {
            return;
        }
        let text_changed =
            current.map(|b| b.text.as_str()) != banner.as_ref().map(|b| b.text.as_str());
        if text_changed {
            state.dialogue_manual_page = None;
        }
        state.caption_banner = banner.map(|b| (b, Instant::now()));
        drop(state);
        self.notify_redraw();
    }

    /// Returns a snapshot of the currently configured top-of-monitor caption banner.
    pub fn caption_banner(&self) -> Option<OverlayCaptionBanner> {
        self.state
            .lock()
            .caption_banner
            .as_ref()
            .map(|(b, _)| b.clone())
    }

    /// Launches a smooth upward-arcing quadratic Bezier flight for the companion cursor to `(x, y)`.
    pub fn fly_buddy_to(&self, x: f32, y: f32, caption: Option<String>) {
        let now_s = self.now_s();
        let mut state = self.state.lock();
        if state.buddy.born_s == 0.0 {
            state.buddy.born_s = now_s;
        }
        state.buddy.fly_to(x, y, caption, now_s);
        drop(state);
        self.notify_redraw();
    }

    /// Triggers an expanding Strike Orange click shockwave ripple at global screen coordinates `(x, y)`.
    pub fn trigger_buddy_click(&self, x: f32, y: f32) {
        let now_s = self.now_s();
        self.state.lock().buddy.trigger_click(x, y, now_s);
        self.notify_redraw();
    }

    /// Displays animated progressive screen-drawing annotations (curved glowing arrows, hand-drawn
    /// circles/ellipses, highlight boxes, and callout pills) for `duration_s` seconds (defaults to
    /// `14.0 s` if `duration_s <= 0.0`).
    pub fn show_timed_annotations(&self, annotations: Vec<OverlayAnnotation>, duration_s: f64) {
        let now_s = self.now_s();
        let lifetime = if duration_s > 0.0 {
            duration_s
        } else {
            crate::draw_layer::DEFAULT_ANNOTATION_DURATION_S
        };
        let mut state = self.state.lock();
        state.timed_annotations.retain(|a| !a.is_expired(now_s));
        for ann in annotations {
            state
                .timed_annotations
                .retain(|existing| existing.annotation.id != ann.id);
            state
                .timed_annotations
                .push(TimedAnnotation::new(ann, now_s, lifetime));
        }
        drop(state);
        self.notify_redraw();
    }

    /// Clears all static and timed screen-drawing annotations immediately.
    pub fn clear_annotations(&self) {
        let mut state = self.state.lock();
        if state.annotations.is_empty() && state.timed_annotations.is_empty() {
            return;
        }
        state.annotations.clear();
        state.timed_annotations.clear();
        drop(state);
        self.notify_redraw();
    }

    /// Returns a snapshot of the current companion cursor state.
    pub fn buddy_state(&self) -> BuddyState {
        self.state.lock().buddy.clone()
    }

    /// Returns the number of currently active (non-expired) timed annotations.
    pub fn active_timed_annotation_count(&self) -> usize {
        let now_s = self.now_s();
        self.state
            .lock()
            .timed_annotations
            .iter()
            .filter(|a| !a.is_expired(now_s))
            .count()
    }

    pub fn drain_actions(&self) -> Vec<OverlayAction> {
        let mut guard = self.actions.lock();
        std::mem::take(&mut *guard)
    }

    pub fn is_capture_excluded(&self) -> bool {
        self.state.lock().capture_excluded
    }

    /// Renders a local snapshot pixmap for previewing or offline verification.
    pub fn render_snapshot(&self) -> Option<Pixmap> {
        let now_s = self.now_s();
        let now_instant = Instant::now();
        let st = self.state.lock();
        if st.width == 0 || st.height == 0 {
            return None;
        }
        let banner = st.caption_banner.as_ref().map(|(b, updated_at)| {
            (
                b,
                now_instant
                    .saturating_duration_since(*updated_at)
                    .as_secs_f64(),
            )
        });
        let manual_page = st.dialogue_manual_page.map(|(idx, started)| {
            (
                idx,
                now_instant.saturating_duration_since(started).as_secs_f64(),
            )
        });
        let mut pixmap = Pixmap::new(st.width, st.height)?;
        render_full_scene_with_top_bar_ex_into(
            &mut pixmap,
            st.origin_x,
            st.origin_y,
            &st.annotations,
            &st.timed_annotations,
            &st.badges,
            &st.buddy,
            banner,
            st.top_bar_always_visible,
            st.top_bar_pos,
            manual_page,
            st.top_bar_listening,
            st.top_bar_active,
            st.show_pill,
            st.show_confirm,
            st.confirmation_context.as_deref(),
            &st.status_label,
            now_s,
        );
        Some(pixmap)
    }

    #[cfg(test)]
    fn redraw_count(&self) -> u64 {
        self.redraw_count.load(Ordering::Relaxed)
    }

    fn notify_redraw(&self) {
        self.redraw_count.fetch_add(1, Ordering::Relaxed);
        #[cfg(windows)]
        if let Some(raw_hwnd) = *self.redraw_hwnd.lock() {
            use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
            use windows::Win32::UI::WindowsAndMessaging::PostMessageW;
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(raw_hwnd as *mut core::ffi::c_void)),
                    win_layered::WM_SKY_REDRAW,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

impl OverlaySession {
    pub fn signal_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        #[cfg(windows)]
        if self.thread.is_some()
            && let Some(raw_hwnd) = *self.redraw_hwnd.lock()
        {
            use windows::Win32::{
                Foundation::{HWND, LPARAM, WPARAM},
                UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE},
            };
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(raw_hwnd as *mut core::ffi::c_void)),
                    WM_CLOSE,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
    pub fn wait_until(&mut self, deadline: std::time::Instant) {
        #[cfg(not(windows))]
        let _ = deadline;
        #[cfg(windows)]
        if let Some(handle) = self.thread.take() {
            while !self.worker_done.load(Ordering::Acquire) || !handle.is_finished() {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    return;
                }
                std::thread::sleep(remaining.min(std::time::Duration::from_millis(2)));
            }
            let _ = handle.join();
        }
    }
}
impl Drop for OverlaySession {
    fn drop(&mut self) {
        self.signal_shutdown();
        self.wait_until(std::time::Instant::now() + std::time::Duration::from_millis(250));
    }
}

#[cfg(windows)]
mod win_layered {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
        CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC,
        HBITMAP, HDC, HGDIOBJ, ReleaseDC, SelectObject,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Input::KeyboardAndMouse::{GetCapture, ReleaseCapture, SetCapture};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWLP_USERDATA,
        GetMessageW, GetWindowLongPtrW, HTCLIENT, HTTRANSPARENT, HWND_TOPMOST, KillTimer, MSG,
        PostMessageW, PostQuitMessage, RegisterClassExW, SW_SHOWNOACTIVATE, SWP_NOACTIVATE,
        SWP_SHOWWINDOW, SetTimer, SetWindowLongPtrW, SetWindowPos, ShowWindow, TranslateMessage,
        ULW_ALPHA, UPDATELAYEREDWINDOWINFO, UpdateLayeredWindow, UpdateLayeredWindowIndirect,
        WM_APP, WM_CANCELMODE, WM_CAPTURECHANGED, WM_CLOSE, WM_DESTROY, WM_DISPLAYCHANGE,
        WM_DPICHANGED, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_NCHITTEST, WM_TIMER,
        WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };
    use windows::core::PCWSTR;

    pub const WM_SKY_REDRAW: u32 = WM_APP + 11;
    const ANIM_TIMER_ID: usize = 0x534B_0001;

    pub(super) fn window_bounds(hwnd: HWND) -> Option<HitRect> {
        use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;
        let mut rect = RECT::default();
        unsafe { GetWindowRect(hwnd, &mut rect) }.ok()?;
        Some(HitRect {
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
        })
    }

    fn cloaked(hwnd: HWND) -> Option<bool> {
        use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute};
        let mut value = 0u32;
        unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                std::ptr::from_mut(&mut value).cast(),
                size_of::<u32>() as u32,
            )
        }
        .ok()?;
        Some(value != 0)
    }

    pub(super) fn unobscured(hwnd: HWND, region: HitRect, transparent_layer: Option<HWND>) -> bool {
        use windows::Win32::{
            Graphics::Gdi::{
                GetMonitorInfoW, MONITOR_DEFAULTTONULL, MONITORINFO, MonitorFromPoint,
            },
            UI::WindowsAndMessaging::{
                GW_HWNDPREV, GetTopWindow, GetWindow, IsIconic, IsWindowVisible,
            },
        };
        let visible = |h| unsafe { IsWindowVisible(h).as_bool() && !IsIconic(h).as_bool() };
        if !visible(hwnd) || cloaked(hwnd) != Some(false) {
            return false;
        }
        // A virtual desktop can contain gaps between physical monitors.
        let mut x = region.left;
        while x < region.right {
            let monitor =
                unsafe { MonitorFromPoint(POINT { x, y: region.top }, MONITOR_DEFAULTTONULL) };
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if !unsafe { GetMonitorInfoW(monitor, &mut info) }.as_bool()
                || info.rcMonitor.bottom < region.bottom
                || info.rcMonitor.right <= x
            {
                return false;
            }
            x = info.rcMonitor.right;
        }

        // Hit testing misses click-through windows. Bound the walk in case
        // the z-order changes and verify that we actually reached the top.
        let mut current = hwnd;
        for _ in 0..512 {
            let Ok(above) = (unsafe { GetWindow(current, GW_HWNDPREV) }) else {
                return unsafe { GetTopWindow(None) }.ok() == Some(current);
            };
            current = above;
            if Some(above) == transparent_layer {
                continue;
            }
            let shown = visible(above);
            let hidden = shown && cloaked(above) == Some(true);
            let bounds = (shown && !hidden).then(|| window_bounds(above)).flatten();
            if region.obscured_by(shown, hidden, bounds) {
                return false;
            }
        }
        false
    }

    struct BarDragState {
        grab_dx: i32,
        grab_dy: i32,
        moved: bool,
    }

    struct HostContext {
        state: Arc<Mutex<OverlaySceneState>>,
        live_state: Arc<Mutex<OverlaySceneState>>,
        rendered_top_bar: Mutex<Option<UnifiedTopBarLayout>>,
        prior_stop: Arc<Mutex<PriorStop>>,
        started_at: Instant,
        pressed_badge: Mutex<Option<BadgeTarget>>,
        bar_drag: Mutex<Option<BarDragState>>,
        last_grip_click: Mutex<Option<Instant>>,
        actions: Arc<Mutex<Vec<OverlayAction>>>,
        action_waker: Arc<Mutex<Option<ActionWaker>>>,
    }

    struct DibSurface {
        mem_dc: HDC,
        dib: HBITMAP,
        prev_obj: HGDIOBJ,
        bits: *mut u8,
        byte_len: usize,
        width: u32,
        height: u32,
    }

    impl DibSurface {
        fn new(width: u32, height: u32) -> Result<Self, String> {
            let byte_len = width as usize * height as usize * 4;
            unsafe {
                let screen_dc = GetDC(None);
                let mem_dc = CreateCompatibleDC(Some(screen_dc));
                let _ = ReleaseDC(None, screen_dc);
                if mem_dc.0.is_null() {
                    return Err("CreateCompatibleDC failed".into());
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: width as i32,
                        biHeight: -(height as i32),
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..zeroed()
                    },
                    bmiColors: [zeroed()],
                };
                let mut raw_bits: *mut c_void = std::ptr::null_mut();
                let dib =
                    CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut raw_bits, None, 0)
                        .map_err(|e| {
                            let _ = DeleteDC(mem_dc);
                            format!("CreateDIBSection failed: {e}")
                        })?;
                if raw_bits.is_null() {
                    let _ = DeleteObject(dib.into());
                    let _ = DeleteDC(mem_dc);
                    return Err("CreateDIBSection returned null pixel buffer".into());
                }
                let prev_obj = SelectObject(mem_dc, dib.into());
                let bits = raw_bits.cast::<u8>();
                std::ptr::write_bytes(bits, 0, byte_len);
                Ok(Self {
                    mem_dc,
                    dib,
                    prev_obj,
                    bits,
                    byte_len,
                    width,
                    height,
                })
            }
        }

        fn as_bytes_mut(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.bits, self.byte_len) }
        }
    }

    impl Drop for DibSurface {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_dc.0.is_null() {
                    if !self.prev_obj.0.is_null() {
                        let _ = SelectObject(self.mem_dc, self.prev_obj);
                    }
                    let _ = DeleteDC(self.mem_dc);
                }
                if !self.dib.0.is_null() {
                    let _ = DeleteObject(self.dib.into());
                }
            }
        }
    }

    fn signed_lo_word(val: usize) -> i32 {
        ((val & 0xffff) as u16) as i16 as i32
    }

    fn signed_hi_word(val: usize) -> i32 {
        (((val >> 16) & 0xffff) as u16) as i16 as i32
    }

    fn hit_test_presented(
        st: &OverlaySceneState,
        rendered_top_bar: Option<&UnifiedTopBarLayout>,
        prior_stop: &PriorStop,
        local_x: i32,
        local_y: i32,
        now_ms: u64,
    ) -> OverlayAction {
        hit_test_presented_with_prior_stop(
            st,
            rendered_top_bar,
            prior_stop,
            local_x,
            local_y,
            now_ms,
        )
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ctx_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const HostContext };
        match msg {
            WM_NCHITTEST => {
                if !ctx_ptr.is_null() {
                    let ctx = unsafe { &*ctx_ptr };
                    let st = ctx.state.lock();
                    let top_bar = ctx.rendered_top_bar.lock();
                    let prior_stop = ctx.prior_stop.lock();
                    let now_ms = ctx.started_at.elapsed().as_millis() as u64;
                    let local_x = signed_lo_word(lparam.0 as usize).saturating_sub(st.origin_x);
                    let local_y = signed_hi_word(lparam.0 as usize).saturating_sub(st.origin_y);
                    if hit_test_presented(
                        &st,
                        top_bar.as_ref(),
                        &prior_stop,
                        local_x,
                        local_y,
                        now_ms,
                    ) != OverlayAction::None
                    {
                        return LRESULT(HTCLIENT as isize);
                    }
                }
                LRESULT(HTTRANSPARENT as isize)
            }
            WM_CAPTURECHANGED | WM_CANCELMODE => {
                if let Some(ctx) = unsafe { ctx_ptr.as_ref() } {
                    ctx.pressed_badge.lock().take();
                    ctx.bar_drag.lock().take();
                }
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            WM_MOUSEMOVE => {
                if !ctx_ptr.is_null() {
                    let ctx = unsafe { &*ctx_ptr };
                    let drag = ctx.bar_drag.lock().as_mut().map(|d| {
                        d.moved = true;
                        (d.grab_dx, d.grab_dy)
                    });
                    if let Some((grab_dx, grab_dy)) = drag {
                        let local_x = signed_lo_word(lparam.0 as usize);
                        let local_y = signed_hi_word(lparam.0 as usize);
                        let mut live = ctx.live_state.lock();
                        let screen_x = live
                            .origin_x
                            .saturating_add(local_x.saturating_sub(grab_dx));
                        let screen_y = live
                            .origin_y
                            .saturating_add(local_y.saturating_sub(grab_dy));
                        live.top_bar_pos = Some((screen_x, screen_y));
                        drop(live);
                        unsafe {
                            let _ = PostMessageW(Some(hwnd), WM_SKY_REDRAW, WPARAM(0), LPARAM(0));
                        }
                        return LRESULT(0);
                    }
                }
                LRESULT(0)
            }
            WM_LBUTTONDOWN | WM_LBUTTONUP => {
                if !ctx_ptr.is_null() {
                    let ctx = unsafe { &*ctx_ptr };
                    let local_x = signed_lo_word(lparam.0 as usize);
                    let local_y = signed_hi_word(lparam.0 as usize);
                    let down = msg == WM_LBUTTONDOWN;
                    if !down {
                        let finished_drag = ctx.bar_drag.lock().take();
                        if let Some(drag) = finished_drag {
                            if unsafe { GetCapture() } == hwnd {
                                let _ = unsafe { ReleaseCapture() };
                            }
                            if drag.moved {
                                let pos = ctx.live_state.lock().top_bar_pos;
                                if let Some((sx, sy)) = pos {
                                    ctx.actions.lock().push(OverlayAction::TopBarMoved(sx, sy));
                                    if let Some(wake) = ctx.action_waker.lock().clone() {
                                        wake();
                                    }
                                }
                            } else {
                                // Double-clicking the grip resets the floating bar cleanly back to top-center.
                                let now = Instant::now();
                                let mut last = ctx.last_grip_click.lock();
                                let is_double = last.is_some_and(|prev| {
                                    now.saturating_duration_since(prev)
                                        <= std::time::Duration::from_millis(380)
                                });
                                if is_double {
                                    *last = None;
                                    ctx.live_state.lock().top_bar_pos = None;
                                    ctx.actions.lock().push(OverlayAction::TopBarReset);
                                    unsafe {
                                        let _ = PostMessageW(
                                            Some(hwnd),
                                            WM_SKY_REDRAW,
                                            WPARAM(0),
                                            LPARAM(0),
                                        );
                                    }
                                    if let Some(wake) = ctx.action_waker.lock().clone() {
                                        wake();
                                    }
                                } else {
                                    *last = Some(now);
                                }
                            }
                            return LRESULT(0);
                        }
                    }

                    let (action, capture, start_drag) = {
                        let st = ctx.state.lock();
                        let top_bar = ctx.rendered_top_bar.lock();
                        let prior_stop = ctx.prior_stop.lock();
                        let now_ms = ctx.started_at.elapsed().as_millis() as u64;
                        let hit = hit_test_presented(
                            &st,
                            top_bar.as_ref(),
                            &prior_stop,
                            local_x,
                            local_y,
                            now_ms,
                        );
                        if down && hit == OverlayAction::DragBar {
                            let drag_info = top_bar.as_ref().map(|bar| BarDragState {
                                grab_dx: local_x.saturating_sub(bar.container.left),
                                grab_dy: local_y.saturating_sub(bar.container.top),
                                moved: false,
                            });
                            (OverlayAction::None, drag_info.is_some(), drag_info)
                        } else if down && hit == OverlayAction::DialogueNextPage {
                            if let Some(drawer) =
                                top_bar.as_ref().and_then(|b| b.reply_drawer.as_ref())
                                && drawer.total_pages > 1
                            {
                                let next_page = (drawer.page_index + 1) % drawer.total_pages;
                                let mut live = ctx.live_state.lock();
                                live.dialogue_manual_page = Some((next_page, Instant::now()));
                                if let Some((_, ts)) = &mut live.caption_banner {
                                    *ts = Instant::now();
                                }
                                drop(live);
                                unsafe {
                                    let _ = PostMessageW(
                                        Some(hwnd),
                                        WM_SKY_REDRAW,
                                        WPARAM(0),
                                        LPARAM(0),
                                    );
                                }
                            }
                            (OverlayAction::None, false, None)
                        } else {
                            let mut pressed = ctx.pressed_badge.lock();
                            let action =
                                handle_overlay_button(&mut pressed, down, hit, &st.badge_targets);
                            (action, pressed.is_some(), None)
                        }
                    };
                    if let Some(drag_info) = start_drag {
                        *ctx.bar_drag.lock() = Some(drag_info);
                    }
                    // Capture loss may synchronously re-enter this window procedure.
                    // Never hold the scene or press lock across these calls.
                    if capture {
                        unsafe { SetCapture(hwnd) };
                        if unsafe { GetCapture() } != hwnd {
                            ctx.pressed_badge.lock().take();
                            ctx.bar_drag.lock().take();
                        }
                    } else if unsafe { GetCapture() } == hwnd {
                        let _ = unsafe { ReleaseCapture() };
                    }
                    if action != OverlayAction::None {
                        ctx.actions.lock().push(action);
                        let waker = ctx.action_waker.lock().clone();
                        if let Some(wake) = waker {
                            wake();
                        }
                        return LRESULT(0);
                    }
                }
                LRESULT(0)
            }
            WM_DISPLAYCHANGE | WM_DPICHANGED => {
                unsafe {
                    // WPARAM(1) signals the loop to re-query virtual_desktop_bounds().
                    let _ = PostMessageW(Some(hwnd), WM_SKY_REDRAW, WPARAM(1), LPARAM(0));
                }
                LRESULT(0)
            }
            WM_CLOSE => {
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
                LRESULT(0)
            }
            WM_DESTROY => {
                unsafe {
                    PostQuitMessage(0);
                }
                LRESULT(0)
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_layered_overlay_thread(
        state: Arc<Mutex<OverlaySceneState>>,
        displayed: Arc<Mutex<OverlaySceneState>>,
        prior_stop: Arc<Mutex<PriorStop>>,
        actions: Arc<Mutex<Vec<OverlayAction>>>,
        action_waker: Arc<Mutex<Option<ActionWaker>>>,
        shutdown: Arc<AtomicBool>,
        redraw_hwnd: Arc<Mutex<Option<isize>>>,
        started_at: Instant,
    ) {
        let (mut vx, mut vy, raw_vw, raw_vh) = virtual_desktop_bounds();
        let mut vw = raw_vw.max(640);
        let mut vh = raw_vh.max(480);

        {
            let mut st = state.lock();
            st.origin_x = vx;
            st.origin_y = vy;
            st.width = vw;
            st.height = vh;
        }

        let class_name: Vec<u16> = "SkyStrikeInkOverlayClass\0".encode_utf16().collect();
        let window_name: Vec<u16> = "SkyStrike Overlay\0".encode_utf16().collect();
        let hmodule = match unsafe { GetModuleHandleW(None) } {
            Ok(h) => h,
            Err(_) => return,
        };
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wnd_proc),
            hInstance: HINSTANCE(hmodule.0),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..unsafe { zeroed() }
        };
        let _ = unsafe { RegisterClassExW(&wc) };

        let hwnd = match unsafe {
            CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                PCWSTR(class_name.as_ptr()),
                PCWSTR(window_name.as_ptr()),
                WS_POPUP,
                vx,
                vy,
                vw as i32,
                vh as i32,
                None,
                None,
                Some(HINSTANCE(hmodule.0)),
                None,
            )
        } {
            Ok(h) => h,
            Err(_) => return,
        };

        // Hit-test only the last successfully presented image. The producer
        // can publish another scene while a redraw is still in the queue.
        let host = Box::new(HostContext {
            state: Arc::clone(&displayed),
            live_state: Arc::clone(&state),
            rendered_top_bar: Mutex::new(None),
            prior_stop,
            started_at,
            pressed_badge: Mutex::new(None),
            bar_drag: Mutex::new(None),
            last_grip_click: Mutex::new(None),
            actions,
            action_waker,
        });
        let host_ptr = std::ptr::from_ref(host.as_ref());
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, host_ptr as isize);
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                vx,
                vy,
                vw as i32,
                vh as i32,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }

        let allow_capture = std::env::var("SKYSTRIKE_ALLOW_OVERLAY_CAPTURE")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);
        let excluded = if allow_capture {
            false
        } else {
            skystrike_win::capture::apply_and_verify_capture_exclusion(hwnd.0 as isize)
        };
        state.lock().capture_excluded = excluded;
        *redraw_hwnd.lock() = Some(hwnd.0 as isize);

        let mut dib = match DibSurface::new(vw, vh) {
            Ok(d) => d,
            Err(_) => {
                unsafe {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(hwnd);
                }
                return;
            }
        };
        let Some(mut frame_pixmap) = Pixmap::new(vw, vh) else {
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(hwnd);
            }
            return;
        };
        let mut prev_rgba: Vec<u8> = Vec::new();
        let mut has_prev_rgba = false;
        let mut active_timer_ms: Option<u32> = None;
        let sync_timer = |hwnd: HWND, desired: Option<u32>, active: &mut Option<u32>| {
            if *active == desired {
                return;
            }
            unsafe {
                match desired {
                    Some(ms) => {
                        let _ = SetTimer(Some(hwnd), ANIM_TIMER_ID, ms, None);
                    }
                    None => {
                        let _ = KillTimer(Some(hwnd), ANIM_TIMER_ID);
                    }
                }
            }
            *active = desired;
        };

        let initial_next_ms = present_scene(
            hwnd,
            &state,
            &host,
            &mut dib,
            &mut frame_pixmap,
            &mut prev_rgba,
            &mut has_prev_rgba,
            vx,
            vy,
            started_at.elapsed().as_secs_f64(),
        );
        sync_timer(hwnd, initial_next_ms, &mut active_timer_ms);

        let mut msg: MSG = unsafe { zeroed() };
        while !shutdown.load(Ordering::Relaxed) {
            let r = unsafe { GetMessageW(&mut msg, None, 0, 0) };
            if r.0 <= 0 {
                break;
            }
            let is_anim_tick = msg.message == WM_TIMER && msg.wParam.0 == ANIM_TIMER_ID;
            if msg.message == WM_SKY_REDRAW || is_anim_tick {
                if msg.message == WM_SKY_REDRAW && msg.wParam.0 != 0 {
                    let (nx, ny, nw_raw, nh_raw) = virtual_desktop_bounds();
                    let nw = nw_raw.max(640);
                    let nh = nh_raw.max(480);
                    if (nx, ny, nw, nh) != (vx, vy, vw, vh)
                        && let (Ok(new_dib), Some(new_pix)) =
                            (DibSurface::new(nw, nh), Pixmap::new(nw, nh))
                    {
                        vx = nx;
                        vy = ny;
                        vw = nw;
                        vh = nh;
                        dib = new_dib;
                        frame_pixmap = new_pix;
                        has_prev_rgba = false;
                        {
                            let mut st = state.lock();
                            st.origin_x = vx;
                            st.origin_y = vy;
                            st.width = vw;
                            st.height = vh;
                        }
                        unsafe {
                            let _ = SetWindowPos(
                                hwnd,
                                Some(HWND_TOPMOST),
                                vx,
                                vy,
                                vw as i32,
                                vh as i32,
                                SWP_NOACTIVATE | SWP_SHOWWINDOW,
                            );
                        }
                    }
                }
                let next_ms = present_scene(
                    hwnd,
                    &state,
                    &host,
                    &mut dib,
                    &mut frame_pixmap,
                    &mut prev_rgba,
                    &mut has_prev_rgba,
                    vx,
                    vy,
                    started_at.elapsed().as_secs_f64(),
                );
                sync_timer(hwnd, next_ms, &mut active_timer_ms);
                continue;
            }
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        sync_timer(hwnd, None, &mut active_timer_ms);
        *redraw_hwnd.lock() = None;
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn present_scene(
        hwnd: HWND,
        state: &Arc<Mutex<OverlaySceneState>>,
        host: &HostContext,
        dib: &mut DibSurface,
        frame_pixmap: &mut Pixmap,
        prev_rgba: &mut Vec<u8>,
        has_prev_rgba: &mut bool,
        offset_x: i32,
        offset_y: i32,
        now_s: f64,
    ) -> Option<u32> {
        let now_instant = Instant::now();
        let (st, next_timer_ms) = {
            let mut guard = state.lock();
            guard.buddy.advance(now_s);
            guard
                .timed_annotations
                .retain(|item| !item.is_expired(now_s));
            let next_ms = guard.desired_animation_timer_ms_at(now_s, now_instant);
            (guard.clone(), next_ms)
        };
        if frame_pixmap.width() != dib.width || frame_pixmap.height() != dib.height {
            let Some(resized) = Pixmap::new(dib.width, dib.height) else {
                return next_timer_ms;
            };
            *frame_pixmap = resized;
            *has_prev_rgba = false;
        }
        let banner_with_age = st.caption_banner.as_ref().map(|(b, updated_at)| {
            (
                b,
                now_instant
                    .saturating_duration_since(*updated_at)
                    .as_secs_f64(),
            )
        });
        let manual_page = st.dialogue_manual_page.map(|(idx, started)| {
            (
                idx,
                now_instant.saturating_duration_since(started).as_secs_f64(),
            )
        });
        let rendered_top_bar = render_full_scene_with_top_bar_ex_into(
            frame_pixmap,
            offset_x,
            offset_y,
            &st.annotations,
            &st.timed_annotations,
            &st.badges,
            &st.buddy,
            banner_with_age,
            st.top_bar_always_visible,
            st.top_bar_pos,
            manual_page,
            st.top_bar_listening,
            st.top_bar_active,
            st.show_pill,
            st.show_confirm,
            st.confirmation_context.as_deref(),
            &st.status_label,
            now_s,
        );

        let rgba = frame_pixmap.data();
        // A control can change even if the rendered badge pixels do not.
        // Never revive a cancelled press when an old scene reappears.
        let presented = |scene: OverlaySceneState, top_bar: Option<UnifiedTopBarLayout>| {
            let cancelled = {
                let mut displayed = host.state.lock();
                let mut shown_top_bar = host.rendered_top_bar.lock();
                let next_stop = active_stop_rect_in_scene(&scene, top_bar.as_ref());
                let now_ms = host.started_at.elapsed().as_millis() as u64;
                host.prior_stop.lock().update_stop_rect(next_stop, now_ms);
                let cancelled =
                    cancel_stale_press(&mut host.pressed_badge.lock(), &scene.badge_targets);
                *displayed = scene;
                *shown_top_bar = top_bar;
                cancelled
            };
            if cancelled && unsafe { GetCapture() } == hwnd {
                let _ = unsafe { ReleaseCapture() };
            }
        };
        // A repeated action can have identical pixels but a different prompt
        // ID. Require a successful presentation for the new ID as well.
        let prev_slice = (*has_prev_rgba).then_some(prev_rgba.as_slice());
        let band = if st.prompt_id.is_some() && st.prompt_id != host.state.lock().prompt_id {
            DirtyBand::Full
        } else {
            compute_dirty_band(prev_slice, rgba, dib.width, dib.height)
        };
        let (top_row, bottom_row, dirty_rect) = match band {
            DirtyBand::Identical => {
                presented(st, rendered_top_bar);
                return next_timer_ms;
            }
            DirtyBand::Full => (0, dib.height, None),
            DirtyBand::Rows { top, bottom } => (
                top,
                bottom,
                Some(RECT {
                    left: 0,
                    top: top as i32,
                    right: dib.width as i32,
                    bottom: bottom as i32,
                }),
            ),
        };

        let dib_width = dib.width;
        rgba_to_bgra_band(rgba, dib.as_bytes_mut(), dib_width, top_row, bottom_row);

        let sync_prev_band = |prev: &mut Vec<u8>, has_prev: &mut bool| {
            if !*has_prev || prev.len() != rgba.len() {
                prev.resize(rgba.len(), 0);
                prev.copy_from_slice(rgba);
                *has_prev = true;
            } else {
                let stride = dib_width as usize * 4;
                let start = top_row as usize * stride;
                let end = (bottom_row as usize * stride)
                    .min(rgba.len())
                    .min(prev.len());
                prev[start..end].copy_from_slice(&rgba[start..end]);
            }
        };

        let pt_dst = POINT {
            x: offset_x,
            y: offset_y,
        };
        let size = SIZE {
            cx: dib.width as i32,
            cy: dib.height as i32,
        };
        let pt_src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };

        unsafe {
            if let Some(dirty) = dirty_rect {
                let info = UPDATELAYEREDWINDOWINFO {
                    cbSize: size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
                    hdcDst: HDC::default(),
                    pptDst: &pt_dst,
                    psize: &size,
                    hdcSrc: dib.mem_dc,
                    pptSrc: &pt_src,
                    crKey: windows::Win32::Foundation::COLORREF(0),
                    pblend: &blend,
                    dwFlags: ULW_ALPHA,
                    prcDirty: &dirty,
                };
                if UpdateLayeredWindowIndirect(hwnd, &info).as_bool() {
                    sync_prev_band(prev_rgba, has_prev_rgba);
                    presented(st, rendered_top_bar);
                    return next_timer_ms;
                }
            }
            if UpdateLayeredWindow(
                hwnd,
                None,
                Some(&pt_dst),
                Some(&size),
                Some(dib.mem_dc),
                Some(&pt_src),
                windows::Win32::Foundation::COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
            .is_ok()
            {
                sync_prev_band(prev_rgba, has_prev_rgba);
                presented(st, rendered_top_bar);
            } else {
                *has_prev_rgba = false;
            }
        }
        next_timer_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_only_shm_change_cancels_a_pressed_badge() {
        use super::skystrike_win::uia_worker::{from_compact_nodes, to_compact_nodes};
        use skyproto::shm::UiaShmArena;
        use skystrike_core::{UiElement, numbers::NumbersIndex};
        let arena =
            UiaShmArena::create_or_open(&format!("Local\\BadgeState-{}", std::process::id()))
                .unwrap();
        let mut el = UiElement {
            runtime_id: vec![42, 7],
            name: "Autosave".into(),
            control_type: "CheckBox".into(),
            bounds: [120, 80, 200, 130],
            is_enabled: true,
            is_password: false,
            is_checked: Some(false),
            is_selected: None,
            is_expanded: None,
        };
        let publish = |el: &UiElement| {
            let generation = arena
                .publish_nodes(8, &to_compact_nodes(std::slice::from_ref(el)))
                .unwrap();
            let snapshot = arena.read_snapshot().unwrap();
            let elements = from_compact_nodes(&snapshot.nodes);
            assert_eq!(snapshot.generation, generation);
            assert_eq!(elements, std::slice::from_ref(el));
            NumbersIndex::build_in_virtual_desktop(&elements, 0, 0, 800, 600, generation)
                .badge_target(1)
                .unwrap()
        };
        let before = publish(&el);
        let mut pressed = None;
        let hit = OverlayAction::BadgeHit(1);
        handle_overlay_button(
            &mut pressed,
            true,
            hit.clone(),
            std::slice::from_ref(&before),
        );
        assert_eq!(pressed.as_ref(), Some(&before));
        assert!(!cancel_stale_press(&mut pressed, &[publish(&el)]));
        el.is_checked = Some(true);
        let after = publish(&el);
        assert_eq!(after.snapshot_generation, before.snapshot_generation + 1);
        assert!(cancel_stale_press(
            &mut pressed,
            std::slice::from_ref(&after)
        ));
        assert_eq!(
            handle_overlay_button(&mut pressed, false, hit, &[after]),
            OverlayAction::None
        );
        let mut generation = before.snapshot_generation + 1;
        for value in [Some(false), Some(true), None] {
            el.is_selected = value;
            generation += 1;
            assert_eq!(publish(&el).snapshot_generation, generation);
            el.is_expanded = value;
            generation += 1;
            assert_eq!(publish(&el).snapshot_generation, generation);
        }
    }

    #[test]
    fn only_visible_uncloaked_overlap_obscures_a_confirmation() {
        let pill = HitRect {
            left: -60,
            top: 14,
            right: 120,
            bottom: 48,
        };
        let mut above = HitRect {
            left: 119,
            top: 47,
            right: 300,
            bottom: 120,
        };
        assert!(pill.obscured_by(true, false, Some(above)));
        assert!(!pill.obscured_by(false, false, Some(pill)));
        assert!(!pill.obscured_by(true, true, Some(pill)));
        assert!(pill.obscured_by(true, false, None));
        above.left = 120;
        assert!(!pill.obscured_by(true, false, Some(above)));
        above.left += 80;
        assert!(!pill.obscured_by(true, false, Some(above)));
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an interactive Windows desktop with DWM"]
    fn topmost_window_blocks_native_confirmation_until_uncovered() {
        use std::time::{Duration, Instant};
        use windows::{
            Win32::{
                Foundation::HWND,
                Graphics::Gdi::UpdateWindow,
                UI::WindowsAndMessaging::{
                    CreateWindowExW, DestroyWindow, HWND_TOPMOST, SWP_NOACTIVATE, SWP_SHOWWINDOW,
                    SetWindowPos, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
                    WS_EX_TRANSPARENT, WS_POPUP,
                },
            },
            core::w,
        };
        struct Cover(HWND);
        impl Drop for Cover {
            fn drop(&mut self) {
                let _ = unsafe { DestroyWindow(self.0) };
            }
        }

        let overlay = OverlaySession::start_virtual(true);
        overlay.sync_prompt_scene(&[], &[], &[], true, Some(42), Some("drag Report -> Delete"));
        let deadline = Instant::now() + Duration::from_secs(10);
        while overlay.displayed_confirmation() != Some(42) {
            assert!(
                Instant::now() < deadline,
                "The test pill never became visible"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let pill = {
            let scene = overlay.displayed.lock();
            scene
                .complete_prompt()
                .unwrap()
                .1
                .translated(scene.origin_x, scene.origin_y)
        };
        let cover = Cover(unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT,
                w!("STATIC"),
                w!("Review occlusion fixture"),
                WS_POPUP,
                pill.left,
                pill.top,
                pill.right - pill.left,
                pill.bottom - pill.top,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        });
        let move_cover = |y| unsafe {
            SetWindowPos(
                cover.0,
                Some(HWND_TOPMOST),
                pill.left,
                y,
                pill.right - pill.left,
                pill.bottom - pill.top,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            .unwrap();
            let _ = UpdateWindow(cover.0);
        };
        move_cover(pill.top);
        assert_eq!(overlay.displayed_confirmation(), None);
        move_cover(pill.bottom + 1);
        assert_eq!(overlay.displayed_confirmation(), Some(42));
        move_cover(pill.bottom - 1);
        assert_eq!(overlay.displayed_confirmation(), None);
        drop(cover);
        assert_eq!(overlay.displayed_confirmation(), Some(42));
    }

    #[test]
    fn typing_pill_preserves_case_spaces_and_escapes_or_defers_to_the_hud() {
        let mut bitmaps = std::collections::HashSet::new();
        for ch in (' '..='~').chain(['·']) {
            if let Some(rows) = glyph_rows(ch) {
                assert!(bitmaps.insert(rows), "ambiguous bitmap for {ch}");
            }
        }
        let mut scene = OverlaySceneState {
            width: 1280,
            height: 800,
            show_pill: true,
            show_confirm: true,
            prompt_id: Some(7),
            ..Default::default()
        };
        for target in [
            r#"type "rm -rf  /\n" into "Box""#,
            r#"type "echo\tOk" into #1 "Field""#,
        ] {
            scene.confirmation_context = Some(target.into());
            assert_eq!(scene.complete_prompt().unwrap().0, 7);
            assert_eq!(
                format_confirm_indicator_label(Some(target), 86),
                format!("PRESS F8 · {target}")
            );
            // The last available column is reviewable. One extra character
            // must revoke the pill's ability to acknowledge this prompt.
            let padding = confirmation_context_capacity(scene.width) - target.chars().count();
            let exact = target.replace("type \"", &format!("type \"{}", "x".repeat(padding)));
            assert_eq!(
                format_confirm_indicator_label(Some(&exact), 86)
                    .chars()
                    .count(),
                86
            );
            scene.confirmation_context = Some(exact.clone());
            assert_eq!(scene.complete_prompt().unwrap().0, 7);
            let long = exact.replacen("type \"", "type \"x", 1);
            assert_eq!(
                format_confirm_indicator_label(Some(&long), 86),
                "REVIEW IN SKYSTRIKE"
            );
            scene.confirmation_context = Some(long);
            assert_eq!(scene.complete_prompt(), None);
        }
    }

    #[test]
    fn only_a_presented_untruncated_pill_can_acknowledge_its_own_prompt() {
        let overlay = OverlaySession::start(640, 480, false);
        let target = "drag Report -> Delete";
        overlay.sync_prompt_scene(&[], &[], &[], true, Some(1), Some(target));
        assert_eq!(overlay.displayed_confirmation(), None);
        let mut scene = overlay.state.lock().clone();
        assert_eq!(scene.complete_prompt().unwrap().0, 1);
        overlay.sync_prompt_scene(&[], &[], &[], true, Some(2), Some(target));
        assert_eq!(overlay.state.lock().complete_prompt().unwrap().0, 2);
        assert_eq!(scene.complete_prompt().unwrap().0, 1);
        for text in ["x".repeat(90), "Delete résumé".into(), String::new()] {
            scene.confirmation_context = Some(text);
            assert_eq!(scene.complete_prompt(), None);
        }
        scene.confirmation_context = Some(target.into());
        scene.height = 20;
        assert_eq!(scene.complete_prompt(), None);
    }

    #[test]
    fn matched_badge_release_submits_after_the_physical_hook_without_takeover() {
        use super::skystrike_win::hooks::SafetyHookState;
        use skystrike_core::{UiElement, numbers::NumbersIndex};
        let element = UiElement {
            runtime_id: vec![3, 22],
            name: "Open".into(),
            control_type: "Button".into(),
            bounds: [120, 80, 200, 130],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        };
        let index = NumbersIndex::build_in_virtual_desktop(&[element], 0, 0, 800, 600, 9);
        let target = index.badge_target(1).unwrap();
        let targets = std::slice::from_ref(&target);
        let overlay = OverlaySession::start(800, 600, false);
        overlay.sync_scene(&[], &index.badges, targets, false, false, None);
        let mut scene = overlay.state.lock().clone();
        assert_eq!(scene.badge_generation(), Some(9));
        scene.origin_x = 1920;
        assert_eq!(scene.badge_generation(), None, "off-screen badge");
        assert_eq!(
            overlay.displayed_badge_generation(),
            None,
            "queued scene is not displayed"
        );
        let hooks = SafetyHookState::new();
        let mut pressed = None;
        let hit = OverlayAction::BadgeHit(1);
        // Low-level hooks run before Windows delivers each button message.
        assert!(!hooks.record_physical_input());
        assert_eq!(
            handle_overlay_button(&mut pressed, true, hit.clone(), targets),
            OverlayAction::None
        );
        let refreshed = index.badge_target(1).unwrap();
        assert!(!cancel_stale_press(
            &mut pressed,
            std::slice::from_ref(&refreshed)
        ));
        assert!(!hooks.record_physical_input());
        assert_eq!(
            handle_overlay_button(&mut pressed, false, hit.clone(), targets),
            OverlayAction::BadgeClicked(target.clone())
        );
        let turn = hooks.begin_input_turn(false);
        assert_eq!(turn, hooks.turn_cancel_gen());
        assert!(!hooks.take_physical_takeover());
        assert!(
            hooks.record_physical_input(),
            "subsequent physical input must still cancel"
        );
        assert!(hooks.take_physical_takeover());
        let mut replacement = target.clone();
        replacement.snapshot_generation += 1;
        handle_overlay_button(&mut pressed, true, hit.clone(), targets);
        assert!(cancel_stale_press(
            &mut pressed,
            std::slice::from_ref(&replacement)
        ));
        assert_eq!(
            handle_overlay_button(&mut pressed, false, hit.clone(), targets),
            OverlayAction::None
        );
        for (release, scene) in [
            (OverlayAction::None, targets),
            (hit.clone(), std::slice::from_ref(&replacement)),
        ] {
            handle_overlay_button(&mut pressed, true, hit.clone(), targets);
            assert_eq!(
                handle_overlay_button(&mut pressed, false, release, scene),
                OverlayAction::None
            );
            assert_eq!(
                handle_overlay_button(&mut pressed, false, hit.clone(), targets),
                OverlayAction::None
            );
        }
    }

    #[test]
    fn dirty_band_skips_identical_and_detects_changed_rows() {
        let mut a = vec![0u8; 40 * 20 * 4];
        let b = a.clone();
        assert_eq!(
            compute_dirty_band(Some(&a), &b, 40, 20),
            DirtyBand::Identical
        );

        // Mutate rows 5..8 only
        a[5 * 40 * 4] = 255;
        a[7 * 40 * 4 + 12] = 128;
        assert_eq!(
            compute_dirty_band(Some(&b), &a, 40, 20),
            DirtyBand::Rows { top: 5, bottom: 8 }
        );
    }

    #[test]
    fn rgba_to_bgra_swaps_red_and_blue_within_band() {
        let rgba = vec![
            10, 20, 30, 255, 40, 50, 60, 200, // row 0
            70, 80, 90, 255, 11, 22, 33, 255, // row 1
        ];
        let mut bgra = vec![0u8; rgba.len()];
        rgba_to_bgra_band(&rgba, &mut bgra, 2, 1, 2);
        assert_eq!(&bgra[..8], &[0; 8]);
        assert_eq!(&bgra[8..12], &[90, 80, 70, 255]);
        assert_eq!(&bgra[12..16], &[33, 22, 11, 255]);
    }

    #[test]
    fn pill_hit_test_is_click_through_outside_and_on_physical_f8_indicator() {
        let ctx = Some("Notepad · Delete");
        let pill = PillLayout::compute_with_context(1280, true, ctx).unwrap();
        let stop_x = (pill.stop_button.left + pill.stop_button.right) / 2;
        let stop_y = (pill.stop_button.top + pill.stop_button.bottom) / 2;
        assert_eq!(
            hit_test_scene(1280, 720, 0, 0, true, true, ctx, &[], stop_x, stop_y),
            OverlayAction::StopClicked
        );

        // The physical-F8 confirmation indicator must be non-clickable (HTTRANSPARENT -> None).
        let confirm = pill.confirm_button.unwrap();
        let cx = (confirm.left + confirm.right) / 2;
        let cy = (confirm.top + confirm.bottom) / 2;
        assert_eq!(
            hit_test_scene(1280, 720, 0, 0, true, true, ctx, &[], cx, cy),
            OverlayAction::None
        );

        // Anywhere outside Stop or badges is click-through (`None` -> `HTTRANSPARENT`).
        assert_eq!(
            hit_test_scene(1280, 720, 0, 0, true, true, ctx, &[], 50, 500),
            OverlayAction::None
        );
    }

    #[test]
    fn confirm_indicator_label_includes_physical_f8_and_target_context() {
        assert_eq!(format_confirm_indicator_label(None, 32), "PRESS F8");
        assert_eq!(
            format_confirm_indicator_label(Some("Notepad · Click Delete"), 48),
            "PRESS F8 · Notepad · Click Delete"
        );
        let redirect = format_confirm_indicator_label(
            Some("Very Long Application Title · Click Permanently Delete Account"),
            24,
        );
        assert_eq!(redirect, "REVIEW IN SKYSTRIKE");
    }

    #[test]
    fn virtual_desktop_negative_coordinates_align_rendering_and_badge_hit_testing() {
        let origin_x = -1920;
        let origin_y = -120;
        let width = 3840;
        let height = 1200;
        let annotations = vec![OverlayAnnotation::strike_box(
            "neg-box", -600.0, 120.0, 140.0, 48.0,
        )];
        let badges = vec![NumberBadge {
            index: 7,
            element_id: 7,
            badge_x: -500,
            badge_y: 180,
            target_x: -500,
            target_y: 200,
            label: "Send".into(),
        }];

        // Screen (-500, 180) maps to overlay-local (1420, 300).
        assert_eq!(
            hit_test_scene(
                width,
                height,
                origin_x,
                origin_y,
                true,
                true,
                Some("Mail · Click Send"),
                &badges,
                1420,
                300,
            ),
            OverlayAction::BadgeHit(7)
        );
        // Unshifted screen coordinate must not erroneously hit the shifted badge.
        assert_eq!(
            hit_test_scene(
                width,
                height,
                origin_x,
                origin_y,
                true,
                true,
                Some("Mail · Click Send"),
                &badges,
                20,
                180,
            ),
            OverlayAction::None
        );

        let pixmap = render_scene_pixmap(
            width,
            height,
            origin_x,
            origin_y,
            &annotations,
            &badges,
            true,
            true,
            Some("Mail · Click Send"),
            "CONFIRM",
        )
        .expect("virtual desktop pixmap");
        // Check pixels around overlay-local (-600 - (-1920) = 1320, 120 - (-120) = 240).
        let mut lit_in_target_region = 0usize;
        for y in 236..292 {
            for x in 1316..1464 {
                let idx = (y * width as usize + x) * 4;
                if pixmap.data()[idx + 3] > 0 {
                    lit_in_target_region += 1;
                }
            }
        }
        assert!(
            lit_in_target_region > 100,
            "expected shifted annotation pixels in local region, found {lit_in_target_region}"
        );
    }

    #[test]
    fn tiny_skia_renders_annotations_and_badges() {
        let annotations = vec![
            OverlayAnnotation::strike_box("b1", 24.0, 40.0, 120.0, 44.0),
            OverlayAnnotation::strike_arrow("a1", 200.0, 200.0, 320.0, 260.0),
            OverlayAnnotation::strike_circle("c1", 400.0, 180.0, 24.0),
        ];
        let badges = vec![NumberBadge {
            index: 1,
            element_id: 1,
            badge_x: 125,
            badge_y: 132,
            target_x: 125,
            target_y: 154,
            label: "Submit".into(),
        }];
        let pixmap = render_annotations_pixmap(640, 360, &annotations, &badges, true, true, "RUN")
            .expect("pixmap");
        let non_zero_pixels = pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 0)
            .count();
        assert!(
            non_zero_pixels > 500,
            "rendered pixel count was {non_zero_pixels}"
        );
    }

    #[test]
    fn overlay_session_buddy_and_timed_annotations_lifecycle_and_idle_timer() {
        let session = OverlaySession::start(640, 360, false);
        assert_eq!(
            session.state.lock().desired_animation_timer_ms(0.0),
            None,
            "hidden buddy with no timed annotations must idle at 0% CPU"
        );

        session.set_buddy_mode(
            BuddyMode::Listening { mic_level: 0.6 },
            Some("Listening...".into()),
        );
        assert_eq!(
            session.state.lock().desired_animation_timer_ms(0.1),
            Some(16)
        );

        session.fly_buddy_to(320.0, 200.0, Some("Clicking...".into()));
        assert!(session.buddy_state().flight.is_some());
        session.trigger_buddy_click(320.0, 200.0);

        let arrow = OverlayAnnotation::strike_arrow("ask-1", 100.0, 120.0, 320.0, 200.0)
            .with_label("You mean this?");
        session.show_timed_annotations(vec![arrow], 14.0);
        assert_eq!(session.active_timed_annotation_count(), 1);

        let snap = session
            .render_snapshot()
            .expect("snapshot with buddy + arrow");
        let lit = snap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count();
        assert!(lit > 300, "expected buddy + timed arrow pixels, got {lit}");

        session.clear_annotations();
        assert_eq!(session.active_timed_annotation_count(), 0);

        session.set_buddy_mode(BuddyMode::Hidden, None);
        assert_eq!(
            session.state.lock().desired_animation_timer_ms(10.0),
            None,
            "returning to Hidden + cleared annotations must stop animation timer"
        );
    }

    #[test]
    fn caption_banner_renders_top_center_stays_click_through_and_auto_fades() {
        let active_banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: "Drawing a smiling sun in MS Paint with smooth strokes...".into(),
            queue_count: 2,
            active: true,
        };
        let settled_banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: "Done! I painted the sun on your canvas.".into(),
            queue_count: 0,
            active: false,
        };

        // Active banner stays full opacity regardless of age.
        assert_eq!(caption_banner_opacity(&active_banner, 0.0), 1.0);
        assert_eq!(caption_banner_opacity(&active_banner, 30.0), 1.0);

        // Inactive banner holds full opacity until ~6.5 s, fades smoothly to 0 by 7.0 s.
        assert_eq!(caption_banner_opacity(&settled_banner, 0.0), 1.0);
        assert_eq!(caption_banner_opacity(&settled_banner, 6.0), 1.0);
        let mid_fade = caption_banner_opacity(&settled_banner, 6.75);
        assert!(
            (0.4..=0.6).contains(&mid_fade),
            "expected ~0.5 mid-fade opacity at 6.75 s, got {mid_fade}"
        );
        assert_eq!(caption_banner_opacity(&settled_banner, 7.0), 0.0);
        assert_eq!(caption_banner_opacity(&settled_banner, 12.0), 0.0);

        // Default scene has no caption banner and renders zero pixels.
        assert!(OverlaySceneState::default().caption_banner.is_none());
        let empty = render_full_scene_with_caption_pixmap(
            960,
            540,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            None,
            false,
            false,
            None,
            "READY",
            0.0,
        )
        .unwrap();
        assert_eq!(
            empty
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 0)
                .count(),
            0
        );

        // Top-of-monitor placement centers horizontally at y = 18 px on headless canvas.
        let (bx, by, bw, bh) =
            compute_caption_banner_rect(0, 0, 960, 540, &active_banner, None).unwrap();
        assert!((by - 18.0).abs() < 0.01, "expected y=18, got {by}");
        assert!(
            ((bx + bw * 0.5) - 480.0).abs() < 1.0,
            "banner must be centered horizontally: x={bx}, w={bw}"
        );
        assert!(bh >= 32.0 && bw >= 200.0);

        // Strictly click-through (HTTRANSPARENT -> OverlayAction::None) across the banner rect!
        assert_eq!(
            hit_test_scene(
                960,
                540,
                0,
                0,
                false,
                false,
                None,
                &[],
                (bx + bw * 0.5) as i32,
                (by + bh * 0.5) as i32,
            ),
            OverlayAction::None
        );

        // Render active banner (with Queue · 2 pill) and confirm crisp pixels in top band.
        let pix_active = render_full_scene_with_caption_pixmap(
            960,
            540,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            Some((&active_banner, 0.0)),
            false,
            false,
            None,
            "WORKING",
            0.0,
        )
        .unwrap();
        let top_lit: usize = (10..70)
            .flat_map(|y| (0..960).map(move |x| (y * 960 + x) * 4))
            .filter(|&idx| pix_active.data()[idx + 3] > 0)
            .count();
        assert!(
            top_lit > 1200,
            "expected rich caption pill pixels in top band, got {top_lit}"
        );

        // Render expired inactive banner (age = 7.5 s) -> zero pixels drawn!
        let pix_expired = render_full_scene_with_caption_pixmap(
            960,
            540,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            Some((&settled_banner, 7.5)),
            false,
            false,
            None,
            "READY",
            0.0,
        )
        .unwrap();
        assert_eq!(
            pix_expired
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 0)
                .count(),
            0,
            "expired inactive caption banner must render zero pixels"
        );

        // Verify animation timer schedules a low-CPU wake during hold, 16 ms during fade, None after expiry.
        let base = Instant::now();
        let mut scene = OverlaySceneState {
            caption_banner: Some((settled_banner.clone(), base)),
            ..Default::default()
        };
        let hold_wake = scene
            .desired_animation_timer_ms_at(0.0, base + std::time::Duration::from_secs(1))
            .expect("should schedule wake before fade starts");
        assert!(
            hold_wake >= 5000,
            "expected long low-CPU wake during hold, got {hold_wake} ms"
        );
        assert_eq!(
            scene.desired_animation_timer_ms_at(0.0, base + std::time::Duration::from_millis(6700)),
            Some(16),
            "expected 16 ms fade-out ticks near 6.7 s"
        );
        assert_eq!(
            scene.desired_animation_timer_ms_at(0.0, base + std::time::Duration::from_secs(8)),
            None,
            "expected None timer once banner has fully faded"
        );
        scene.caption_banner = Some((active_banner, base));
        assert_eq!(
            scene.desired_animation_timer_ms_at(0.0, base + std::time::Duration::from_secs(10)),
            None,
            "active static caption banner alone should not spin CPU timer"
        );
    }

    #[test]
    fn caption_banner_truncates_very_long_text_and_stacks_cleanly_below_control_pill() {
        let long_banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: "A very long spoken reply that keeps going ".repeat(12),
            queue_count: 3,
            active: true,
        };
        let pill = PillLayout::compute_with_context(800, false, None).unwrap();
        let (bx, by, bw, bh) =
            compute_caption_banner_rect(0, 0, 800, 480, &long_banner, Some(pill.container))
                .unwrap();
        assert!(
            bx >= 12.0 && bx + bw <= 788.1,
            "banner escaped canvas width"
        );
        assert!(
            by >= pill.container.bottom as f32 + 7.5,
            "banner should stack cleanly below active Stop pill: by={by}, pill_bottom={}",
            pill.container.bottom
        );
        assert!(by + bh <= 472.0);
    }

    #[test]
    fn overlay_session_equality_guards_dedup_redundant_redraws_and_reuse_pixmap() {
        let session = OverlaySession::start(640, 360, false);
        assert_eq!(session.redraw_count(), 0);

        // 1. set_annotations equality guard
        let anns = vec![OverlayAnnotation::strike_box("b1", 10.0, 20.0, 80.0, 40.0)];
        session.set_annotations(anns.clone());
        assert_eq!(session.redraw_count(), 1);
        session.set_annotations(anns);
        assert_eq!(
            session.redraw_count(),
            1,
            "identical set_annotations must skip redundant redraw"
        );

        // 2. set_badges equality guard
        let badges = vec![NumberBadge {
            index: 1,
            element_id: 1,
            badge_x: 100,
            badge_y: 100,
            target_x: 100,
            target_y: 100,
            label: "Save".into(),
        }];
        session.set_badges(badges.clone());
        assert_eq!(session.redraw_count(), 2);
        session.set_badges(badges);
        assert_eq!(
            session.redraw_count(),
            2,
            "identical set_badges must skip redundant redraw"
        );

        // 3. set_confirm_visible equality guard
        session.set_confirm_visible(false);
        assert_eq!(session.redraw_count(), 2);
        session.set_confirm_visible(true);
        assert_eq!(session.redraw_count(), 3);
        session.set_confirm_visible(true);
        assert_eq!(
            session.redraw_count(),
            3,
            "identical set_confirm_visible must skip redundant redraw"
        );

        // 4. set_buddy_mode equality guard (including Listening float tolerance)
        session.set_buddy_mode(BuddyMode::Thinking, Some("Thinking...".into()));
        assert_eq!(session.redraw_count(), 4);
        session.set_buddy_mode(BuddyMode::Thinking, Some("Thinking...".into()));
        assert_eq!(
            session.redraw_count(),
            4,
            "identical set_buddy_mode must skip redundant redraw"
        );
        session.set_buddy_mode(BuddyMode::Listening { mic_level: 0.500 }, None);
        assert_eq!(session.redraw_count(), 5);
        session.set_buddy_mode(BuddyMode::Listening { mic_level: 0.501 }, None);
        assert_eq!(
            session.redraw_count(),
            5,
            "sub-0.005 mic_level jitter must skip redundant redraw"
        );

        // 5. set_cursor_style equality guard
        session.set_cursor_style(CursorStyle::default());
        assert_eq!(session.redraw_count(), 5);
        session.set_cursor_style(CursorStyle::CometCore);
        assert_eq!(session.redraw_count(), 6);
        assert_eq!(session.buddy_state().style, CursorStyle::CometCore);
        session.set_cursor_style(CursorStyle::CometCore);
        assert_eq!(
            session.redraw_count(),
            6,
            "identical set_cursor_style must skip redundant redraw"
        );

        // 6. set_caption_banner equality guard + render_snapshot integration
        let banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: "Heard: open Blender".into(),
            queue_count: 1,
            active: true,
        };
        session.set_caption_banner(Some(banner.clone()));
        assert_eq!(session.redraw_count(), 7);
        assert_eq!(session.caption_banner(), Some(banner.clone()));
        session.set_caption_banner(Some(banner.clone()));
        assert_eq!(
            session.redraw_count(),
            7,
            "identical set_caption_banner must skip redundant redraw"
        );

        let snap = session.render_snapshot().expect("snapshot with caption");
        let lit = snap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count();
        assert!(lit > 1000);

        // 7. Reusing a persistent Pixmap via render_full_scene_into clears prior frame cleanly
        let mut reusable = Pixmap::new(320, 180).unwrap();
        render_full_scene_into(
            &mut reusable,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            Some((&banner, 0.0)),
            false,
            false,
            None,
            "READY",
            0.0,
        );
        assert!(
            reusable
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[3] > 0)
        );
        render_full_scene_into(
            &mut reusable,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            None,
            false,
            false,
            None,
            "READY",
            0.0,
        );
        assert!(
            reusable
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 0),
            "reusable pixmap must clear cleanly to transparent when scene empties"
        );
    }

    #[test]
    fn compact_hud_keeps_controls_inside_every_supported_monitor() {
        for width in [220., 260., 280., 320., 390., 768., 1280.] {
            for confirm in [false, true] {
                let layout = compute_unified_top_bar_layout(
                    (0., 0., width, 480.),
                    true,
                    true,
                    true,
                    confirm,
                    Some("An intentionally oversized request that should stay reviewable"),
                    "THINKING",
                    None,
                )
                .unwrap();
                let bar = layout.container;
                assert!(bar.left >= 0 && bar.right <= width as i32);
                let stop = layout.stop_button.unwrap();
                assert!(layout.talk_button.right < stop.left && stop.right <= bar.right);
                assert_eq!(
                    layout.hit_test(stop.left + 2, stop.top + 2),
                    OverlayAction::StopClicked
                );
                assert_eq!(layout.confirm_button.is_some(), confirm);
                if let Some(badge) = layout.confirm_button {
                    assert!(badge.left > stop.right && badge.right <= bar.right);
                    assert_eq!(
                        layout.hit_test(badge.left + 3, badge.top + 2),
                        OverlayAction::None
                    );
                }
            }
        }
    }

    #[test]
    fn unified_top_bar_hit_tests_talk_and_stop_while_f8_status_and_drawer_stay_click_through() {
        let ctx = Some("Notepad · Delete");
        let long_banner = OverlayCaptionBanner {
            header: "Working".into(),
            text: "Opening the selected browser tab, scrolling to the pricing table, and highlighting the annual enterprise plan for you right now.".into(),
            queue_count: 2,
            active: true,
        };
        let mon = (0.0, 0.0, 1280.0, 720.0);
        let layout = compute_unified_top_bar_layout(
            mon,
            false, // !listening -> TALK
            true,  // active -> STOP ESCx2 shown
            true,
            true,
            ctx,
            "WORKING",
            Some((&long_banner, 0.0)),
        )
        .expect("unified top bar layout");

        assert_eq!(
            layout.container.top, 14,
            "top bar must anchor at y = mon_y + 14"
        );
        assert_eq!(layout.phase_label, "Working");
        assert!(layout.queue_pill.is_some(), "expected Queue · 2 pill");

        // (a) Left interactive TALK button returns ToggleTalkClicked (HTCLIENT)
        let talk_cx = (layout.talk_button.left + layout.talk_button.right) / 2;
        let talk_cy = (layout.talk_button.top + layout.talk_button.bottom) / 2;
        assert_eq!(
            layout.hit_test(talk_cx, talk_cy),
            OverlayAction::ToggleTalkClicked
        );
        let mut pressed = None;
        assert_eq!(
            handle_overlay_button(&mut pressed, true, OverlayAction::ToggleTalkClicked, &[]),
            OverlayAction::ToggleTalkClicked
        );
        assert_eq!(
            handle_overlay_button(&mut pressed, false, OverlayAction::ToggleTalkClicked, &[]),
            OverlayAction::None
        );

        // (b) Crimson STOP ESCx2 sits right beside TALK/PAUSE and returns StopClicked (HTCLIENT)
        let stop = layout.stop_button.expect("stop button when active");
        assert!(
            stop.left > layout.talk_button.right && stop.left - layout.talk_button.right <= 10,
            "STOP must sit right beside TALK: talk_right={}, stop_left={}",
            layout.talk_button.right,
            stop.left
        );
        let stop_cx = (stop.left + stop.right) / 2;
        let stop_cy = (stop.top + stop.bottom) / 2;
        assert_eq!(
            layout.hit_test(stop_cx, stop_cy),
            OverlayAction::StopClicked
        );

        // (c) Physical-F8 indicator, status/phase readout, and attached reply drawer are strictly HTTRANSPARENT
        let confirm = layout
            .confirm_button
            .expect("confirm button when show_confirm");
        assert_eq!(
            layout.hit_test(
                (confirm.left + confirm.right) / 2,
                (confirm.top + confirm.bottom) / 2
            ),
            OverlayAction::None,
            "PRESS F8 indicator must stay HTTRANSPARENT"
        );
        assert_eq!(
            layout.hit_test(
                layout.phase_x as i32 + 12,
                (layout.container.top + layout.container.bottom) / 2
            ),
            OverlayAction::None,
            "status/phase area must stay HTTRANSPARENT"
        );
        let drawer = layout
            .reply_drawer
            .as_ref()
            .expect("long reply (> 56 chars) must produce an attached reply drawer");
        assert!(
            (2..=3).contains(&drawer.lines.len()),
            "expected 2..=3 wrapped drawer lines, got {:?}",
            drawer.lines
        );
        assert_eq!(
            layout.hit_test(
                (drawer.rect.left + drawer.rect.right) / 2,
                (drawer.rect.top + drawer.rect.bottom) / 2
            ),
            OverlayAction::None,
            "attached reply drawer must stay strictly HTTRANSPARENT"
        );

        // Also verify full OverlaySceneState hit-testing with Pause state (`listening = true`)
        let state = OverlaySceneState {
            width: 1280,
            height: 720,
            top_bar_always_visible: true,
            top_bar_listening: true,
            top_bar_active: false,
            show_pill: false,
            show_confirm: false,
            caption_banner: Some((
                OverlayCaptionBanner {
                    header: "Listening".into(),
                    text: "Heard: open settings".into(),
                    queue_count: 0,
                    active: true,
                },
                Instant::now(),
            )),
            ..Default::default()
        };
        let listening_layout = compute_unified_top_bar_layout(
            mon,
            true,
            false,
            false,
            false,
            None,
            "READY",
            state.caption_banner.as_ref().map(|(b, _)| (b, 0.0)),
        )
        .unwrap();
        assert_eq!(listening_layout.phase_label, "Listening");
        assert!(
            listening_layout.stop_button.is_none(),
            "STOP hides when idle and show_pill == false"
        );
        assert_eq!(listening_layout.inline_reply, "Heard: open settings");
        assert!(listening_layout.reply_drawer.is_none());
        assert_eq!(
            hit_test_scene_state(
                &state,
                (listening_layout.talk_button.left + listening_layout.talk_button.right) / 2,
                (listening_layout.talk_button.top + listening_layout.talk_button.bottom) / 2,
            ),
            OverlayAction::ToggleTalkClicked
        );
        assert_eq!(
            hit_test_scene_state(
                &state,
                listening_layout.inline_reply_x as i32 + 16,
                (listening_layout.container.top + listening_layout.container.bottom) / 2,
            ),
            OverlayAction::None,
            "inline reply text must remain strictly HTTRANSPARENT"
        );
    }

    #[test]
    fn dual_monitor_negative_origin_anchors_pill_and_unified_top_bar_on_primary_monitor() {
        let origin_x = -1920;
        let origin_y = -120;
        let width = 3840;
        let height = 1200;

        let monitor_rect = primary_monitor_rect_in_frame(origin_x, origin_y, width, height);
        assert!(
            (monitor_rect.0 - 1920.0).abs() < 1.0 && (monitor_rect.1 - 120.0).abs() < 1.0,
            "expected primary monitor local origin at (1920, 120), got {monitor_rect:?}"
        );
        assert!(
            monitor_rect.2 >= 640.0 && monitor_rect.2 <= 1920.0,
            "expected primary monitor width in 640..=1920, got {monitor_rect:?}"
        );

        let mon_left = monitor_rect.0 as i32;
        let mon_right = (monitor_rect.0 + monitor_rect.2) as i32;
        let mon_top = monitor_rect.1 as i32;
        let mon_mid_x = (mon_left + mon_right) / 2;

        // Legacy PillLayout anchored inside primary monitor (not split across x = 1920 seam!)
        let pill = PillLayout::compute_in_monitor(monitor_rect, false, None).unwrap();
        assert_eq!(pill.container.top, mon_top + 14);
        assert!(
            pill.container.left >= mon_left && pill.container.right <= mon_right,
            "PillLayout must stay inside primary monitor [{mon_left}..{mon_right}), got {:?}",
            pill.container
        );
        assert!(
            (((pill.container.left + pill.container.right) / 2) - mon_mid_x).abs() <= 2,
            "PillLayout must be centered on primary monitor"
        );
        assert_eq!(
            hit_test_scene(
                width,
                height,
                origin_x,
                origin_y,
                true,
                false,
                None,
                &[],
                (pill.stop_button.left + pill.stop_button.right) / 2,
                (pill.stop_button.top + pill.stop_button.bottom) / 2,
            ),
            OverlayAction::StopClicked
        );

        // Unified top bar anchored cleanly at y = mon_y + 14 on the primary monitor
        let bar = compute_unified_top_bar_layout(
            monitor_rect,
            false,
            true,
            true,
            false,
            None,
            "WORKING",
            None,
        )
        .unwrap();
        assert_eq!(bar.container.top, mon_top + 14);
        assert!(
            bar.container.left >= mon_left && bar.container.right <= mon_right,
            "UnifiedTopBarLayout must stay inside primary monitor [{mon_left}..{mon_right}), got {:?}",
            bar.container
        );
        assert!(
            (((bar.container.left + bar.container.right) / 2) - mon_mid_x).abs() <= 2,
            "UnifiedTopBarLayout must be centered on primary monitor"
        );
    }

    #[test]
    fn unified_top_bar_renders_multiline_drawer_and_stays_visible_after_reply_fades() {
        let settled_long_banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: "Done! I updated the spreadsheet totals, formatted the currency column, and highlighted the three highest-growth quarters in green so you can review them immediately.".into(),
            queue_count: 0,
            active: false,
        };

        // At age 0.0 s: both unified top bar AND attached multi-line reply drawer render cleanly.
        let layout_fresh = compute_unified_top_bar_layout(
            (0.0, 0.0, 1280.0, 720.0),
            false,
            false,
            false,
            false,
            None,
            "READY",
            Some((&settled_long_banner, 0.0)),
        )
        .unwrap();
        let drawer = layout_fresh
            .reply_drawer
            .as_ref()
            .expect("multi-line reply drawer must appear for >56-char reply");
        assert!(drawer.lines.len() >= 2 && drawer.lines.len() <= 3);
        assert!(drawer.rect.top >= layout_fresh.container.bottom + 4);
        let bar_center = (layout_fresh.container.left + layout_fresh.container.right) / 2;
        let drawer_center = (drawer.rect.left + drawer.rect.right) / 2;
        assert!(
            (bar_center - drawer_center).abs() <= 2,
            "drawer must be centered under top bar: bar_center={bar_center}, drawer_center={drawer_center}"
        );

        let pix_fresh = render_full_scene_with_top_bar_pixmap(
            1280,
            720,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            Some((&settled_long_banner, 0.0)),
            false,
            false,
            false,
            false,
            None,
            "READY",
            0.0,
        )
        .unwrap();
        let drawer_lit: usize = (drawer.rect.top as usize..drawer.rect.bottom as usize)
            .flat_map(|y| {
                (drawer.rect.left as usize..drawer.rect.right as usize)
                    .map(move |x| (y * 1280 + x) * 4)
            })
            .filter(|&idx| pix_fresh.data()[idx + 3] > 0)
            .count();
        assert!(
            drawer_lit > 2000,
            "expected rendered reply drawer pixels, got {drawer_lit}"
        );

        // After CAPTION_BANNER_LIFETIME_S (e.g. 8.0 s, post-StopAll idle):
        // reply drawer gently fades out completely, while unified top bar controls STAY VISIBLE!
        let pix_expired = render_full_scene_with_top_bar_pixmap(
            1280,
            720,
            0,
            0,
            &[],
            &[],
            &[],
            &BuddyState::default(),
            Some((&settled_long_banner, CAPTION_BANNER_LIFETIME_S + 1.0)),
            false,
            false,
            false,
            false,
            None,
            "READY",
            0.0,
        )
        .unwrap();
        let top_bar_lit: usize = (12..56)
            .flat_map(|y| (0..1280).map(move |x| (y * 1280 + x) * 4))
            .filter(|&idx| pix_expired.data()[idx + 3] > 0)
            .count();
        assert!(
            top_bar_lit > 2500,
            "unified top bar must never hide/fade after StopAll when always_visible == true; got {top_bar_lit}"
        );
        let drawer_after_fade: usize = (drawer.rect.top as usize..drawer.rect.bottom as usize)
            .flat_map(|y| {
                (drawer.rect.left as usize..drawer.rect.right as usize)
                    .map(move |x| (y * 1280 + x) * 4)
            })
            .filter(|&idx| pix_expired.data()[idx + 3] > 0)
            .count();
        assert_eq!(
            drawer_after_fade, 0,
            "inactive reply drawer must fade cleanly to 0 pixels after CAPTION_BANNER_LIFETIME_S"
        );

        // Verify OverlaySession::set_top_bar_controls equality guard + render_snapshot
        let session = OverlaySession::start(960, 540, false);
        assert_eq!(session.top_bar_controls(), (false, false, false));
        session.set_top_bar_controls(true, false, false);
        assert_eq!(session.redraw_count(), 1);
        assert_eq!(session.top_bar_controls(), (true, false, false));
        session.set_top_bar_controls(true, false, false);
        assert_eq!(
            session.redraw_count(),
            1,
            "identical set_top_bar_controls must skip redundant redraw"
        );
        session.set_top_bar_controls(true, true, false);
        assert_eq!(session.redraw_count(), 2);
        let snap = session.render_snapshot().expect("snapshot with top bar");
        let snap_top_lit: usize = (12..56)
            .flat_map(|y| (0..960).map(move |x| (y * 960 + x) * 4))
            .filter(|&idx| snap.data()[idx + 3] > 0)
            .count();
        assert!(snap_top_lit > 2500);
    }

    #[test]
    fn pokemon_dialogue_paginates_without_ellipsis_and_draggable_bar_flips_drawer_above_bottom() {
        let long_reply = "SkyStrike finished analyzing all four quarters in Excel, updated every formula cell, verified the chart labels, switched over to Paint, selected the Brush tool, sketched the dog's head, floppy ears, snout, body, four legs, and wagging tail, and confirmed the entire scene cleanly without dropping a single stroke or cutting off any text with an ellipsis.";
        let pages = paginate_vector_text(long_reply, 12.4, 520.0, 3);
        assert!(
            pages.len() >= 2,
            "long reply should span multiple Pokémon pages, got {} page(s)",
            pages.len()
        );
        let joined: String = pages
            .iter()
            .flat_map(|p| p.iter())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            !joined.contains("..."),
            "Pokémon pagination must never emit ellipsis"
        );
        assert!(
            joined.contains("cutting off any text with an ellipsis."),
            "last page must retain final words cleanly: {joined}"
        );

        let banner = OverlayCaptionBanner {
            header: "SkyStrike".into(),
            text: long_reply.into(),
            queue_count: 0,
            active: true,
        };
        // Dragged near the bottom-left corner of the screen -> bar moves there, grip is draggable,
        // Pokémon dialogue box flips ABOVE the bar, and next-page ▼ button is clickable!
        let bottom_layout = compute_unified_top_bar_layout_ex(
            (0.0, 0.0, 1280.0, 720.0),
            (0.0, 0.0, 1280.0, 720.0),
            Some((24, 670)),
            Some((1, 0.0)),
            false,
            true,
            false,
            false,
            None,
            "READY",
            Some((&banner, 0.0)),
        )
        .unwrap();
        assert_eq!(bottom_layout.container.left, 24);
        assert!(bottom_layout.container.top >= 660);
        assert_eq!(
            bottom_layout.hit_test(
                (bottom_layout.drag_handle.left + bottom_layout.drag_handle.right) / 2,
                (bottom_layout.drag_handle.top + bottom_layout.drag_handle.bottom) / 2,
            ),
            OverlayAction::DragBar
        );
        let drawer = bottom_layout
            .reply_drawer
            .as_ref()
            .expect("multi-page Pokémon dialogue drawer");
        assert!(
            drawer.above_bar,
            "drawer must flip above bar when docked near bottom"
        );
        assert!(drawer.rect.bottom <= bottom_layout.container.top);
        assert_eq!(drawer.page_index, 1);
        assert!(drawer.total_pages >= 2);
        let next_btn = drawer
            .next_page_button
            .expect("multi-page drawer must expose clickable ▼ page button");
        assert_eq!(
            bottom_layout.hit_test(
                (next_btn.left + next_btn.right) / 2,
                (next_btn.top + next_btn.bottom) / 2,
            ),
            OverlayAction::DialogueNextPage
        );
    }

    #[test]
    fn prior_stop_catches_in_flight_click_after_stop_button_displaces() {
        let mut state = OverlaySceneState {
            width: 1280,
            height: 720,
            top_bar_always_visible: true,
            top_bar_active: true,
            show_pill: true,
            status_label: "DRIVING".into(),
            ..Default::default()
        };
        let bar_a = compute_unified_top_bar_layout_ex(
            (0.0, 0.0, 1280.0, 720.0),
            (0.0, 0.0, 1280.0, 720.0),
            Some((120, 20)),
            None,
            false,
            true,
            true,
            false,
            None,
            "DRIVING",
            None,
        )
        .unwrap();
        let stop_a = active_stop_rect_in_scene(&state, Some(&bar_a))
            .expect("stop rect should exist when show_pill is active");
        let click_x = stop_a.x + (stop_a.width / 2) as i32;
        let click_y = stop_a.y + (stop_a.height / 2) as i32;

        let mut prior_stop = PriorStop::new();
        prior_stop.update_stop_rect(Some(stop_a), 1_000);

        // Layout shifts far right on DPI/drag update; old Stop coordinates are now outside the bar.
        state.top_bar_pos = Some((700, 20));
        let bar_b = compute_unified_top_bar_layout_ex(
            (0.0, 0.0, 1280.0, 720.0),
            (0.0, 0.0, 1280.0, 720.0),
            Some((700, 20)),
            None,
            false,
            true,
            true,
            false,
            None,
            "DRIVING",
            None,
        )
        .unwrap();
        let stop_b = active_stop_rect_in_scene(&state, Some(&bar_b)).unwrap();
        prior_stop.update_stop_rect(Some(stop_b), 1_050);

        // Within 250 ms of displacement, clicking the old Stop position still triggers StopClicked!
        assert_eq!(
            hit_test_presented_with_prior_stop(
                &state,
                Some(&bar_b),
                &prior_stop,
                click_x,
                click_y,
                1_200
            ),
            OverlayAction::StopClicked
        );
        // After 250 ms TTL expires, the old Stop rect becomes click-through again.
        assert_eq!(
            hit_test_presented_with_prior_stop(
                &state,
                Some(&bar_b),
                &prior_stop,
                click_x,
                click_y,
                1_350
            ),
            OverlayAction::None
        );
    }
}
