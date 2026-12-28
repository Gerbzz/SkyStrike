//! Freefall-inspired floating Answer, Confirmation ("You mean this?"), Note, and Companion Notice
//! cards rewritten in pure Rust `egui` with PWDS 2026 Dark-Studio translucent obsidian glass.
//!
//! Clean-room port of Freefall's `DrawLayer.swift` (`AnswerCard`, `NoteCard`, `CardButton`,
//! `DrawMetrics`, `DrawRenderer.connector`), `DrawGeometry.swift` (`OverlayGeometry.placeCard`,
//! `DrawGeometry.edgePoint`, `AnswerBlock`), `BuddyViews.swift` / `BuddyModel.swift`
//! (`ConfirmPill` arming & hover-paused countdown), and `CompanionNotice.swift`
//! (`CompanionNotice`, `ReconnectPolicy`).
//!
//! Security & UX invariants preserved from Freefall:
//! - Every card carries a provenance badge ("SkyStrike" / custom brand) so AI overlays never
//!   masquerade as native OS alerts.
//! - Markdown links (`[label](url)`, `<https://...>`) are neutralized into plain text before
//!   rendering so model output can never open a URL in one click past the safety gate.
//! - Credential-phishing text detection (`asks_for_secret`) lets callers refuse or flag prompts
//!   that ask the user to type/share passwords or verification codes.
//! - Destructive confirmations enforce anti-accidental-click arming (`APPROVE_SETTLE_SECS` +
//!   `POINTER_REST_SECS`), pause countdown while hovered, and immediately honor `Esc` / Cancel.

use std::borrow::Cow;
use std::time::Duration;

use egui::text::{LayoutJob, TextFormat};
use egui::{
    Align, Color32, CornerRadius, FontId, Id, Key, LayerId, Layout, Margin, Order, Pos2, Rect,
    RichText, ScrollArea, Sense, Shadow, Shape, Stroke, StrokeKind, Ui, Vec2,
};

use crate::theme::Palette;
use crate::theme::{font_body, font_mono, font_semibold, palette};

// ---------------------------------------------------------------------------
// Layout & Animation Metrics (mirrors DrawMetrics / DrawItem / BuddyModel)
// ---------------------------------------------------------------------------

/// Default width of a compact glass note card (points).
pub const NOTE_CARD_WIDTH: f32 = 264.0;
/// Default width of a full floating AI answer card (points).
pub const ANSWER_CARD_WIDTH: f32 = 384.0;
/// Maximum height of an answer card before its body scrolls (points).
pub const ANSWER_CARD_MAX_HEIGHT: f32 = 420.0;
/// Default width of a "You mean this?" / action confirmation card (points).
pub const CONFIRM_CARD_WIDTH: f32 = 344.0;
/// Default width of a companion status/error notice card (points).
pub const NOTICE_CARD_WIDTH: f32 = 356.0;
/// Corner radius for Answer, Confirm, and Notice floating glass cards.
pub const CARD_CORNER_RADIUS: u8 = 14;
/// Corner radius for compact Note callout cards.
pub const NOTE_CORNER_RADIUS: u8 = 10;
/// Safe display margin when clamping floating cards (points).
pub const DEFAULT_CARD_MARGIN: f32 = 16.0;
/// Top safe inset (menu bar / title bar clearance) when clamping cards (points).
pub const DEFAULT_TOP_INSET: f32 = 40.0;
/// Gap between a pointed element rect and its anchored floating card (points).
pub const ANCHOR_GAP: f32 = 14.0;
/// Minimum connector length below which the dashed line is omitted (points).
pub const MIN_CONNECTOR_DISTANCE: f32 = 12.0;

/// Entrance fade-in duration (seconds).
pub const CARD_FADE_IN_SECS: f64 = 0.15;
/// Exit fade-out duration (seconds).
pub const CARD_FADE_OUT_SECS: f64 = 0.80;
/// Entrance scale animation duration (seconds).
pub const CARD_ENTRANCE_SECS: f64 = 0.24;
/// Duration to display the "Copied" confirmation state on the copy pill (seconds).
pub const COPIED_FEEDBACK_SECS: f64 = 2.2;

/// Minimum time a confirmation card must be visible before an approval counts (seconds).
pub const APPROVE_SETTLE_SECS: f64 = 1.0;
/// Minimum time the user's pointer must rest on an armed confirmation card (seconds).
pub const POINTER_REST_SECS: f64 = 0.8;

/// Maximum character length of the single-line overlay summary in `CompanionNotice`.
pub const NOTICE_SHORT_LIMIT: usize = 40;

// ---------------------------------------------------------------------------
// PWDS 2026 Dark-Studio Glass Surface Tokens
// ---------------------------------------------------------------------------

/// Visual tokens for floating glass cards, harmonized with `crate::theme::Palette`.
#[derive(Debug, Clone, Copy)]
pub struct CardVisuals {
    /// Primary obsidian glass surface (`#0d1017` translucent in dark mode).
    pub surface_bg: Color32,
    /// Elevated inner well / callout strip (`#131722` translucent in dark mode).
    pub elevated_bg: Color32,
    /// Sunken code-block well (`#090b10` in dark mode).
    pub sunken_bg: Color32,
    /// Crisp rim stroke around the glass card.
    pub border: Color32,
    /// Subtle hairline divider inside cards.
    pub hairline: Color32,
    /// Primary high-contrast ink (`#f3f5f8` in dark mode).
    pub ink: Color32,
    /// Secondary readable ink (`#b0b8c6` in dark mode).
    pub ink_secondary: Color32,
    /// Muted caption ink (`#8b95a7` in dark mode).
    pub ink_muted: Color32,
    /// Strike Orange primary accent (`#f97316` in dark mode).
    pub accent: Color32,
    /// Ink drawn on top of solid Strike Orange controls (`#0b0d11` in dark mode).
    pub accent_ink: Color32,
    /// Soft translucent Strike Orange highlight.
    pub accent_soft: Color32,
    /// Telemetry sky accent (`#38bdf8` in dark mode).
    pub sky: Color32,
    /// Confirmation / waiting amber accent (`#fbbf24` in dark mode).
    pub hold: Color32,
    /// Error / cutaway crimson accent (`#f87171` in dark mode).
    pub error: Color32,
    /// Danger button fill (`#dc2626` in dark mode).
    pub danger_fill: Color32,
    /// Success / copied emerald accent (`#22c55e` in dark mode).
    pub ok: Color32,
    /// Neutral capsule button idle fill.
    pub pill_bg: Color32,
    /// Neutral capsule button hover fill.
    pub pill_hover: Color32,
    /// Card outer shadow.
    pub shadow: Shadow,
}

impl CardVisuals {
    /// Builds PWDS 2026 Dark-Studio (or Light-Studio) floating glass visuals.
    ///
    /// When `solid_surface` is `true` (Reduce Transparency / Increase Contrast accessibility),
    /// translucent glass switches to opaque high-contrast surfaces with stronger borders.
    pub fn from_palette(p: &Palette, dark: bool, solid_surface: bool) -> Self {
        if dark {
            let surface_bg = if solid_surface {
                Color32::from_rgb(0x0D, 0x10, 0x17)
            } else {
                Color32::from_rgba_unmultiplied(0x0D, 0x10, 0x17, 236)
            };
            let elevated_bg = if solid_surface {
                Color32::from_rgb(0x13, 0x17, 0x22)
            } else {
                Color32::from_rgba_unmultiplied(0x13, 0x17, 0x22, 242)
            };
            let sunken_bg = Color32::from_rgb(0x09, 0x0B, 0x10);
            let border = if solid_surface {
                Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 96)
            } else {
                Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 26)
            };
            Self {
                surface_bg,
                elevated_bg,
                sunken_bg,
                border,
                hairline: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 18),
                ink: p.text,
                ink_secondary: p.text_secondary,
                ink_muted: p.weak_text,
                accent: p.accent,
                accent_ink: p.accent_ink,
                accent_soft: p.accent_soft,
                sky: p.sky_accent,
                hold: p.warn_text,
                error: p.error_text,
                danger_fill: p.danger_fill,
                ok: p.ok_dot,
                pill_bg: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 16),
                pill_hover: Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 32),
                shadow: Shadow {
                    offset: [0, 8],
                    blur: 22,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0, 0, 0, 128),
                },
            }
        } else {
            let surface_bg = if solid_surface {
                Color32::WHITE
            } else {
                Color32::from_rgba_unmultiplied(0xFC, 0xFD, 0xFF, 242)
            };
            let elevated_bg = Color32::from_rgb(0xF3, 0xF4, 0xF6);
            let sunken_bg = Color32::from_rgb(0xEB, 0xEE, 0xF3);
            let border = if solid_surface {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 96)
            } else {
                Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 32)
            };
            Self {
                surface_bg,
                elevated_bg,
                sunken_bg,
                border,
                hairline: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 22),
                ink: p.text,
                ink_secondary: p.text_secondary,
                ink_muted: p.weak_text,
                accent: p.accent,
                accent_ink: p.accent_ink,
                accent_soft: p.accent_soft,
                sky: p.sky_accent,
                hold: p.warn_text,
                error: p.error_text,
                danger_fill: p.danger_fill,
                ok: p.ok_dot,
                pill_bg: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 15),
                pill_hover: Color32::from_rgba_unmultiplied(0x11, 0x18, 0x27, 28),
                shadow: Shadow {
                    offset: [0, 6],
                    blur: 18,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0, 0, 0, 48),
                },
            }
        }
    }

    /// Convenience helper using the active `egui::Ui` theme.
    pub fn for_ui(ui: &Ui, solid_surface: bool) -> Self {
        let dark = ui.visuals().dark_mode;
        Self::from_palette(palette::for_dark(dark), dark, solid_surface)
    }
}

// ---------------------------------------------------------------------------
// CompanionNotice & ReconnectPolicy (mirrors CompanionNotice.swift)
// ---------------------------------------------------------------------------

/// Visual severity for companion notices rendered on floating cards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NoticeSeverity {
    #[default]
    Info,
    Warning,
    Error,
    Success,
}

/// Companion status or failure message in two sizes: a crisp single-line summary
/// that fits a 40-character overlay pill, and a full explanation for the floating card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionNotice {
    /// At most `NOTICE_SHORT_LIMIT` characters, plain words, never cut mid-word.
    pub short: String,
    /// Complete human-readable explanation and next step for the floating card.
    pub full: String,
    /// Severity used to tint the card accent rail and header badge.
    pub severity: NoticeSeverity,
}

const KEY_STEP: &str = "Re-enter the key in Settings > AI & Providers.";
const QUOTA_STEP: &str = "Wait a minute or pick another model.";
const SLOW_STEP: &str = "Try again, or pick a faster model.";
const NETWORK_STEP: &str = "Check your connection or proxy, then try again.";

impl CompanionNotice {
    /// Creates a notice, fitting `short` cleanly within `NOTICE_SHORT_LIMIT`.
    pub fn new(short: impl AsRef<str>, full: impl Into<String>, severity: NoticeSeverity) -> Self {
        Self {
            short: Self::fit(short.as_ref(), NOTICE_SHORT_LIMIT),
            full: full.into(),
            severity,
        }
    }

    /// Fits `text` onto a single line within `limit` characters: whole words, then `"…"`.
    pub fn fit(text: &str, limit: usize) -> String {
        let mut total_chars = 0usize;
        let mut total_bytes = 0usize;
        for (word_count, word) in text.split_whitespace().enumerate() {
            if word_count > 0 {
                total_chars += 1;
                total_bytes += 1;
            }
            total_chars += word.chars().count();
            total_bytes += word.len();
        }
        if total_chars <= limit {
            let mut out = String::with_capacity(total_bytes);
            for (idx, word) in text.split_whitespace().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                out.push_str(word);
            }
            return out;
        }
        if limit <= 1 {
            return if limit == 1 {
                "…".to_string()
            } else {
                String::new()
            };
        }

        let mut out = String::with_capacity(total_bytes.min(limit.saturating_mul(4)) + 3);
        let mut out_len = 0usize;
        let mut first_word: Option<&str> = None;
        for word in text.split_whitespace() {
            if first_word.is_none() {
                first_word = Some(word);
            }
            let w_len = word.chars().count();
            let candidate_len = if out.is_empty() {
                w_len
            } else {
                out_len + 1 + w_len
            };
            if candidate_len > limit - 1 {
                break;
            }
            if !out.is_empty() {
                out.push(' ');
                out_len += 1;
            }
            out.push_str(word);
            out_len += w_len;
        }

        if out.is_empty()
            && let Some(word) = first_word
        {
            out.extend(word.chars().take(limit - 1));
        }
        while out.ends_with([',', ';', ':', '-']) {
            out.pop();
        }
        out.push('…');
        out
    }

    /// Builds a plain-English notice from a structured engine `error` event.
    /// Short messages pass through verbatim; longer ones map by error code while preserving
    /// full diagnostics and actionable next steps in `full`.
    pub fn from_error(code: &str, message: &str) -> Self {
        let msg = message.trim();
        if !msg.is_empty() && msg.chars().count() <= NOTICE_SHORT_LIMIT {
            return Self::new(msg, Self::with_next_step(msg, code), NoticeSeverity::Error);
        }
        let lower = msg.to_lowercase();
        let short = match code {
            "timeout" => "Took too long, so I stopped",
            "stuck" => {
                if lower.contains("same text was typed") {
                    "Typed the same text again, so I stopped"
                } else {
                    "Stuck on the same step, so I stopped"
                }
            }
            "max_turns" => "Ran out of steps before finishing",
            "unverified" => "Done, but I could not confirm it",
            "instant" => "That command did not run",
            "insert" => "Insert did not run",
            "agent_acting" => "Another agent is acting",
            "acting_lock" => "Cannot create the acting lock",
            "audio" | "audio_busy" | "audio_empty" => "I could not hear that",
            "capture_start" => "Screen capture stopped",
            _ => Self::model_problem(&lower)
                .map(|(s, _)| s)
                .unwrap_or("That did not work"),
        };
        let body = if msg.is_empty() { short } else { msg };
        Self::new(
            short,
            Self::with_next_step(body, code),
            NoticeSeverity::Error,
        )
    }

    fn model_problem(lower: &str) -> Option<(&'static str, &'static str)> {
        if lower.contains("401")
            || lower.contains("403")
            || lower.contains("api key")
            || lower.contains("unauthorized")
        {
            Some(("The model refused the key", KEY_STEP))
        } else if lower.contains("429") || lower.contains("quota") || lower.contains("rate limit") {
            Some(("The model is busy or out of quota", QUOTA_STEP))
        } else if lower.contains("timed out")
            || lower.contains("took longer")
            || lower.contains("timeout")
        {
            Some(("The model took too long", SLOW_STEP))
        } else if lower.contains("connect")
            || lower.contains("network")
            || lower.contains("offline")
        {
            Some(("Could not reach the model", NETWORK_STEP))
        } else {
            None
        }
    }

    fn with_next_step(full: &str, code: &str) -> String {
        const NAMED_CODES: &[&str] = &[
            "timeout",
            "stuck",
            "max_turns",
            "unverified",
            "instant",
            "insert",
            "agent_acting",
            "acting_lock",
            "audio",
            "audio_busy",
            "audio_empty",
            "capture_start",
        ];
        if NAMED_CODES.contains(&code) {
            return full.to_string();
        }
        let Some((_, step)) = Self::model_problem(&full.to_lowercase()) else {
            return full.to_string();
        };
        const KNOWN_HINTS: &[&str] = &[
            KEY_STEP,
            QUOTA_STEP,
            SLOW_STEP,
            NETWORK_STEP,
            "Re-enter the key",
            "Wait a minute",
            "Try again in a minute",
            "Check your connection",
        ];
        if KNOWN_HINTS.iter().any(|hint| full.contains(hint)) {
            return full.to_string();
        }
        if full.ends_with('.') {
            format!("{full} {step}")
        } else {
            format!("{full}. {step}")
        }
    }

    /// Lost connection to the brain/engine; automatic reconnect in progress.
    pub fn reconnecting(reason: &str, attempt: usize, total: usize) -> Self {
        let why = reason.trim();
        let why_clause = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Lost the brain. Reconnecting",
            format!(
                "SkyStrike lost its connection to the brain{why_clause}. \
                 It is reconnecting by itself (try {attempt} of {total}). \
                 Nothing runs until it is back."
            ),
            NoticeSeverity::Warning,
        )
    }

    /// Connection recovered after an outage.
    pub fn reconnected() -> Self {
        Self::new(
            "Back online",
            "SkyStrike is connected to the brain again. A task that was running when the \
             connection dropped was stopped; ask again to run it.",
            NoticeSeverity::Success,
        )
    }

    /// All automatic reconnect attempts exhausted; user decides next action.
    pub fn gave_up(reason: &str, tries: usize) -> Self {
        let why = reason.trim();
        let why_clause = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Can't reach the brain",
            format!(
                "SkyStrike could not reach the brain after {tries} tries{why_clause}. \
                 Check Settings > AI & Providers, or ask again to try once more."
            ),
            NoticeSeverity::Error,
        )
    }

    /// Live voice streaming was refused because local-only speech privacy is enabled.
    pub fn live_refused(local_model_name: Option<&str>, local_only_switch: bool) -> Self {
        const WHY: &str = " Live streams your voice to its model.";
        if let Some(model) = local_model_name {
            let full = if local_only_switch {
                format!(
                    "To use Live, in Settings > Voice & Models choose Cloud for Speech \
                     recognition and turn off Keep voice local.{WHY}"
                )
            } else {
                format!(
                    "To use Live, choose Cloud instead of {model} in Settings > Voice & Models > \
                     Speech recognition.{WHY}"
                )
            };
            return Self::new(
                format!("{model} is picked: Live is off"),
                full,
                NoticeSeverity::Info,
            );
        }
        if local_only_switch {
            return Self::new(
                "Voice stays local: Live is off",
                format!(
                    "To use Live, turn off Keep voice local in Settings > Voice & Models.{WHY}"
                ),
                NoticeSeverity::Info,
            );
        }
        Self::new(
            "The brain keeps voice local: Live is off",
            "To use Live, enable a cloud STT provider in Settings > Voice & Models. \
             If you just changed it, try again in a moment.",
            NoticeSeverity::Info,
        )
    }
}

/// Exponential backoff reconnect schedule matching `CompanionNotice.swift`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReconnectPolicy {
    pub delays_secs: Vec<f64>,
}

impl Default for ReconnectPolicy {
    fn default() -> Self {
        Self {
            delays_secs: vec![0.5, 1.0, 2.0, 4.0, 8.0],
        }
    }
}

impl ReconnectPolicy {
    pub fn new(delays_secs: Vec<f64>) -> Self {
        Self { delays_secs }
    }

    pub fn tries(&self) -> usize {
        self.delays_secs.len()
    }

    /// Seconds before 1-based `attempt`, or `None` once every retry is exhausted.
    pub fn delay_before(&self, attempt: usize) -> Option<f64> {
        if attempt >= 1 && attempt <= self.delays_secs.len() {
            Some(self.delays_secs[attempt - 1])
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Safe Markdown Subset & Inline Span Parser (mirrors AnswerBlock + Draw.swift)
// ---------------------------------------------------------------------------

/// Structured block in an AI answer card (headings, paragraphs, bullets, numbered steps,
/// fenced code blocks, and horizontal rules).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerBlock {
    Heading { level: u8, text: String },
    Paragraph(String),
    Bullet(String),
    Numbered { n: u32, text: String },
    Code(String),
    Rule,
}

impl AnswerBlock {
    /// Parses a concise Markdown subset into structured blocks.
    pub fn parse(text: &str) -> Vec<Self> {
        let mut out = Vec::new();
        let mut para: Vec<&str> = Vec::new();
        let mut code: Option<Vec<&str>> = None;

        let flush_para = |para: &mut Vec<&str>, out: &mut Vec<Self>| {
            if !para.is_empty() {
                out.push(Self::Paragraph(para.join(" ")));
                para.clear();
            }
        };

        for raw in text
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
        {
            let line = raw.trim();
            if line.starts_with("```") {
                if let Some(lines) = code.take() {
                    out.push(Self::Code(lines.join("\n")));
                } else {
                    flush_para(&mut para, &mut out);
                    code = Some(Vec::new());
                }
                continue;
            }
            if let Some(lines) = code.as_mut() {
                lines.push(raw);
                continue;
            }
            if line.is_empty() {
                flush_para(&mut para, &mut out);
                continue;
            }
            if let Some((level, body)) = parse_heading_line(line) {
                flush_para(&mut para, &mut out);
                out.push(Self::Heading {
                    level,
                    text: body.to_string(),
                });
            } else if line == "---" || line == "***" {
                flush_para(&mut para, &mut out);
                out.push(Self::Rule);
            } else if let Some(body) = parse_bullet_line(line) {
                flush_para(&mut para, &mut out);
                out.push(Self::Bullet(body.to_string()));
            } else if let Some((n, body)) = parse_numbered_line(line) {
                flush_para(&mut para, &mut out);
                out.push(Self::Numbered {
                    n,
                    text: body.to_string(),
                });
            } else {
                para.push(line);
            }
        }

        if let Some(lines) = code.take() {
            out.push(Self::Code(lines.join("\n")));
        }
        flush_para(&mut para, &mut out);
        out
    }

    /// Plain text copied to the clipboard when the user clicks the Copy button.
    pub fn plain(text: &str) -> String {
        text.trim().to_string()
    }
}

fn parse_heading_line(line: &str) -> Option<(u8, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=3).contains(&hashes) {
        let rest = &line[hashes..];
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.len() < rest.len() && !trimmed.is_empty() {
            return Some((hashes as u8, trimmed));
        }
    }
    None
}

fn parse_bullet_line(line: &str) -> Option<&str> {
    let rest = line
        .strip_prefix('-')
        .or_else(|| line.strip_prefix('*'))
        .or_else(|| line.strip_prefix('•'))?;
    let trimmed = rest.trim_start_matches([' ', '\t']);
    if trimmed.len() < rest.len() && !trimmed.is_empty() {
        Some(trimmed)
    } else {
        None
    }
}

fn parse_numbered_line(line: &str) -> Option<(u32, &str)> {
    let digits = line.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=3).contains(&digits) {
        return None;
    }
    let after_digits = &line[digits..];
    let after_sep = after_digits
        .strip_prefix('.')
        .or_else(|| after_digits.strip_prefix(')'))?;
    let trimmed = after_sep.trim_start_matches([' ', '\t']);
    if trimmed.len() < after_sep.len() && !trimmed.is_empty() {
        let n = line[..digits].parse::<u32>().ok()?;
        Some((n, trimmed))
    } else {
        None
    }
}

/// Strips markdown `[label](url)` and `<scheme:address>` links into plain text so
/// nothing on an AI answer card is ever a live clickable hyperlink.
pub fn strip_markdown_links(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        // `[label](url)` -> `label`
        if bytes[i] == b'['
            && let Some(close_bracket) = find_char_on_line(input, i + 1, b']')
            && close_bracket + 1 < bytes.len()
            && bytes[close_bracket + 1] == b'('
            && let Some(close_paren) = find_char_on_line(input, close_bracket + 2, b')')
        {
            out.push_str(&input[i + 1..close_bracket]);
            i = close_paren + 1;
            continue;
        }
        // `<scheme:target>` -> `scheme:target`
        if bytes[i] == b'<'
            && let Some(close_angle) = find_char_on_line(input, i + 1, b'>')
        {
            let inner = &input[i + 1..close_angle];
            if is_autolink_scheme(inner) {
                out.push_str(inner);
                i = close_angle + 1;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn find_char_on_line(s: &str, start: usize, target: u8) -> Option<usize> {
    for (offset, &b) in s.as_bytes()[start..].iter().enumerate() {
        if b == b'\n' {
            return None;
        }
        if b == target {
            return Some(start + offset);
        }
    }
    None
}

fn is_autolink_scheme(inner: &str) -> bool {
    if inner.contains(char::is_whitespace) {
        return false;
    }
    let Some(colon) = inner.find(':') else {
        return false;
    };
    if colon == 0 {
        return false;
    }
    let scheme = &inner[..colon];
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

/// Inline styled run produced from safe Markdown text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineSpan {
    Plain(String),
    Bold(String),
    Italic(String),
    Code(String),
}

/// Parses inline `**bold**`, `*italic*`, and `` `code` `` after stripping any hyperlinks.
pub fn parse_inline_spans(raw: &str) -> Vec<InlineSpan> {
    let text: Cow<'_, str> = if raw.contains('[') || raw.contains('<') {
        Cow::Owned(strip_markdown_links(raw))
    } else {
        Cow::Borrowed(raw)
    };
    let mut spans = Vec::new();
    let mut plain = String::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    let flush_plain = |plain: &mut String, spans: &mut Vec<InlineSpan>| {
        if !plain.is_empty() {
            spans.push(InlineSpan::Plain(std::mem::take(plain)));
        }
    };

    while i < bytes.len() {
        if bytes[i] == b'`'
            && let Some(end) = text[i + 1..].find('`').map(|rel| i + 1 + rel)
            && end > i + 1
        {
            flush_plain(&mut plain, &mut spans);
            spans.push(InlineSpan::Code(text[i + 1..end].to_string()));
            i = end + 1;
            continue;
        }
        if i + 1 < bytes.len()
            && bytes[i] == b'*'
            && bytes[i + 1] == b'*'
            && let Some(end) = text[i + 2..].find("**").map(|rel| i + 2 + rel)
            && end > i + 2
        {
            flush_plain(&mut plain, &mut spans);
            spans.push(InlineSpan::Bold(text[i + 2..end].to_string()));
            i = end + 2;
            continue;
        }
        if bytes[i] == b'*'
            && let Some(end) = text[i + 1..].find('*').map(|rel| i + 1 + rel)
            && end > i + 1
            && !text[i + 1..end].starts_with(' ')
        {
            flush_plain(&mut plain, &mut spans);
            spans.push(InlineSpan::Italic(text[i + 1..end].to_string()));
            i = end + 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or('\0');
        plain.push(ch);
        i += ch.len_utf8();
    }

    flush_plain(&mut plain, &mut spans);
    spans
}

/// Detects text that asks the user to type, paste, or reveal a password, PIN, or 2FA code
/// (clean-room port of `DrawParser.asksForSecret`).
pub fn asks_for_secret(text: &str) -> bool {
    const VERBS: &[&str] = &[
        "enter", "type", "give", "send", "share", "tell", "provide", "paste", "input", "write",
        "reenter", "re-enter", "confirm", "submit", "say", "read out", "what's", "what is",
    ];
    const SECRET_NOUNS: &[&str] = &[
        "password",
        "passwords",
        "passcode",
        "passcodes",
        "passphrase",
        "passphrases",
        "pin",
        "pins",
        "verification code",
        "security code",
        "one-time code",
        "one time code",
        "2fa code",
        "login code",
        "sms code",
        "authentication code",
    ];

    let lower = text.to_lowercase();
    for sentence in lower.split(['.', '\n']) {
        for verb in VERBS {
            let mut search_from = 0;
            while let Some(rel) = sentence[search_from..].find(verb) {
                let start = search_from + rel;
                let end = start + verb.len();
                let left_ok = start == 0
                    || !sentence[..start]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_alphanumeric());
                let right_ok = end == sentence.len()
                    || !sentence[end..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_alphanumeric());
                if left_ok && right_ok {
                    let window_end = sentence[end..]
                        .char_indices()
                        .nth(48)
                        .map(|(idx, _)| end + idx)
                        .unwrap_or(sentence.len());
                    let tail = &sentence[end..window_end];
                    for noun in SECRET_NOUNS {
                        if contains_whole_phrase(tail, noun) {
                            return true;
                        }
                    }
                }
                search_from = end;
            }
        }
    }
    false
}

fn contains_whole_phrase(haystack: &str, phrase: &str) -> bool {
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(phrase) {
        let start = from + rel;
        let end = start + phrase.len();
        let left_ok = start == 0
            || !haystack[..start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric());
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        from = end;
    }
    false
}

// ---------------------------------------------------------------------------
// Anchor Geometry & Connector Painting (mirrors DrawGeometry + DrawLayer)
// ---------------------------------------------------------------------------

/// Point where the segment from `from` to `center` intersects the border of `rect`.
pub fn edge_point(rect: Rect, from: Pos2, center: Pos2) -> Pos2 {
    let dx = from.x - center.x;
    let dy = from.y - center.y;
    if dx == 0.0 && dy == 0.0 {
        return center;
    }
    let tx = if dx == 0.0 {
        f32::INFINITY
    } else {
        (rect.width() * 0.5) / dx.abs()
    };
    let ty = if dy == 0.0 {
        f32::INFINITY
    } else {
        (rect.height() * 0.5) / dy.abs()
    };
    let t = tx.min(ty).min(1.0);
    Pos2::new(center.x + dx * t, center.y + dy * t)
}

/// Places a floating card of `size` near `anchor` inside `bounds` with safe margins:
/// tries right of anchor, then left, then below, then above; with no anchor it docks to
/// the top-right corner of the safe area, then clamps cleanly inside `bounds`.
pub fn place_card(
    size: Vec2,
    anchor: Option<Rect>,
    _pointer: Pos2,
    bounds: Rect,
    margin: f32,
    top_inset: f32,
) -> Rect {
    let area = Rect::from_min_max(
        Pos2::new(bounds.left() + margin, bounds.top() + top_inset),
        Pos2::new(
            (bounds.right() - margin).max(bounds.left() + margin),
            (bounds.bottom() - margin).max(bounds.top() + top_inset),
        ),
    );

    let mut rect = if let Some(a) = anchor {
        let right = Rect::from_min_size(Pos2::new(a.right() + ANCHOR_GAP, a.top()), size);
        let left = Rect::from_min_size(Pos2::new(a.left() - ANCHOR_GAP - size.x, a.top()), size);
        let below = Rect::from_min_size(Pos2::new(a.left(), a.bottom() + ANCHOR_GAP), size);
        let above = Rect::from_min_size(Pos2::new(a.left(), a.top() - ANCHOR_GAP - size.y), size);

        [right, left, below, above]
            .into_iter()
            .find(|cand| {
                cand.left() >= area.left()
                    && cand.right() <= area.right()
                    && cand.top() >= area.top()
                    && cand.bottom() <= area.bottom()
            })
            .or_else(|| {
                [right, left, below].into_iter().find(|cand| {
                    cand.left() >= area.left()
                        && cand.right() <= area.right()
                        && cand.top() >= area.top()
                })
            })
            .unwrap_or(right)
    } else {
        Rect::from_min_size(Pos2::new(area.right() - size.x, area.top()), size)
    };

    let max_x = (area.right() - size.x).max(area.left());
    let max_y = (area.bottom() - size.y).max(area.top());
    let clamped_x = rect.left().clamp(area.left(), max_x);
    let clamped_y = rect.top().clamp(area.top(), max_y);
    rect = Rect::from_min_size(Pos2::new(clamped_x, clamped_y), size);
    rect
}

/// Estimates an answer card's height before the first layout measurement so initial placement
/// near bottom screen edges avoids jumping.
pub fn estimate_answer_size(text: &str) -> Vec2 {
    let chars_per_line = 46usize;
    let mut lines = 0usize;
    let mut breaks = 0usize;
    for raw in text.lines() {
        breaks += 1;
        let len = raw.chars().count().max(1);
        lines += len.div_ceil(chars_per_line);
    }
    let lines = lines.max(1);
    let est_h =
        (lines as f32 * 18.5 + breaks as f32 * 5.0 + 76.0).clamp(96.0, ANSWER_CARD_MAX_HEIGHT);
    Vec2::new(ANSWER_CARD_WIDTH, est_h)
}

/// Estimates a compact note card's size before initial layout measurement.
pub fn estimate_note_size(text: &str) -> Vec2 {
    let chars_per_line = 30usize;
    let lines = text
        .lines()
        .map(|l| l.chars().count().max(1).div_ceil(chars_per_line))
        .sum::<usize>()
        .max(1);
    let est_h = (lines as f32 * 17.5 + 48.0).clamp(64.0, 260.0);
    Vec2::new(NOTE_CARD_WIDTH, est_h)
}

/// Paints Freefall's thin dashed connector (`[4, 4]`, 1.5px) from the card's closest edge
/// to the anchored element border, terminated by a 6px accent dot with a soft halo.
pub fn paint_anchor_connector(
    painter: &egui::Painter,
    card_rect: Rect,
    target: Rect,
    accent: Color32,
    opacity: f32,
) {
    let from = edge_point(card_rect, target.center(), card_rect.center());
    let expanded_target = target.expand(4.0);
    let to = edge_point(expanded_target, from, target.center());
    if from.distance(to) <= MIN_CONNECTOR_DISTANCE {
        return;
    }

    let alpha = (opacity.clamp(0.0, 1.0) * 0.85).clamp(0.0, 1.0);
    let line_color = accent.linear_multiply(alpha);
    let halo_color = accent.linear_multiply(alpha * 0.28);

    let dashes = Shape::dashed_line(&[from, to], Stroke::new(1.5, line_color), 4.0, 4.0);
    painter.extend(dashes);
    painter.circle_filled(to, 5.5, halo_color);
    painter.circle_filled(to, 3.0, accent.linear_multiply(opacity.clamp(0.0, 1.0)));
}

// ---------------------------------------------------------------------------
// Card Models, Confirmation Arming & Actions
// ---------------------------------------------------------------------------

/// Visual emphasis for custom footer action buttons on floating cards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardButtonStyle {
    Primary,
    #[default]
    Secondary,
    Ghost,
    Danger,
}

/// Interactive button displayed in a floating card's action footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardActionButton {
    pub id: String,
    pub label: String,
    pub style: CardButtonStyle,
    pub enabled: bool,
}

impl CardActionButton {
    pub fn primary(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            style: CardButtonStyle::Primary,
            enabled: true,
        }
    }

    pub fn secondary(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            style: CardButtonStyle::Secondary,
            enabled: true,
        }
    }

    pub fn ghost(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            style: CardButtonStyle::Ghost,
            enabled: true,
        }
    }

    pub fn danger(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            style: CardButtonStyle::Danger,
            enabled: true,
        }
    }
}

/// Interactive state for a floating confirmation / disambiguation card ("You mean this?").
///
/// Mirrors Freefall's `BuddyModel.Confirm`:
/// - Hovering the card pauses the countdown so the user can read calmly.
/// - When `require_arming` is `true`, approval requires both `APPROVE_SETTLE_SECS` since
///   appearance and `POINTER_REST_SECS` of genuine user pointer rest on the card.
/// - Cancelling or hitting `Esc` is always immediate; timing out always resolves as cancel.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfirmState {
    pub confirm_id: String,
    /// Card question heading (e.g. `"You mean this?"` or `"Confirm action"`).
    pub title: String,
    /// Concise description of the target element or action (e.g. `"Click 'Send Invoice'"`).
    pub summary: String,
    /// Optional subtle target metadata (e.g. `"Button · Chrome · (640, 312)"`).
    pub detail: Option<String>,
    /// Total countdown duration in seconds (minimum 1.0s when > 0; 0 disables auto-timeout).
    pub total_secs: f64,
    /// Monotonic timestamp when confirmation appeared.
    pub started_at: f64,
    /// Accumulated seconds spent paused while hovered.
    pub paused_secs: f64,
    /// Timestamp when pointer entered the confirmation card.
    pub hover_started_at: Option<f64>,
    /// Timestamp when genuine user pointer came to rest on the card.
    pub rest_started_at: Option<f64>,
    /// Whether Freefall's settle + pointer-rest arming gate applies to the approve button.
    pub require_arming: bool,
    /// Label for the primary confirmation button.
    pub approve_label: String,
    /// Label for the cancel button.
    pub cancel_label: String,
    /// Optional third button for disambiguation (e.g. `"Not this"` / `"Pick another"`).
    pub alternative_label: Option<String>,
}

impl ConfirmState {
    /// Creates a `"You mean this?"` element disambiguation confirmation anchored near a target.
    pub fn you_mean_this(
        confirm_id: impl Into<String>,
        summary: impl Into<String>,
        detail: Option<String>,
        countdown_secs: f64,
        now: f64,
    ) -> Self {
        Self {
            confirm_id: confirm_id.into(),
            title: "You mean this?".to_string(),
            summary: summary.into(),
            detail,
            total_secs: countdown_secs.max(0.0),
            started_at: now,
            paused_secs: 0.0,
            hover_started_at: None,
            rest_started_at: None,
            require_arming: false,
            approve_label: "Yes, this one".to_string(),
            cancel_label: "Cancel".to_string(),
            alternative_label: Some("Not this".to_string()),
        }
    }

    /// Creates a safety-gated action confirmation with Freefall's settle + pointer-rest arming.
    pub fn gated_action(
        confirm_id: impl Into<String>,
        summary: impl Into<String>,
        countdown_secs: f64,
        now: f64,
    ) -> Self {
        Self {
            confirm_id: confirm_id.into(),
            title: "Confirm action".to_string(),
            summary: summary.into(),
            detail: None,
            total_secs: countdown_secs.max(1.0),
            started_at: now,
            paused_secs: 0.0,
            hover_started_at: None,
            rest_started_at: None,
            require_arming: true,
            approve_label: "Now".to_string(),
            cancel_label: "Cancel".to_string(),
            alternative_label: None,
        }
    }

    /// Remaining countdown seconds at `now`, accounting for hover pauses.
    pub fn remaining(&self, now: f64) -> f64 {
        if self.total_secs <= 0.0 {
            return f64::INFINITY;
        }
        let active_pause = self
            .hover_started_at
            .map(|h| (now - h).max(0.0))
            .unwrap_or(0.0);
        let elapsed = (now - self.started_at - self.paused_secs - active_pause).max(0.0);
        (self.total_secs - elapsed).max(0.0)
    }

    /// Fraction of countdown remaining in `0.0..=1.0`.
    pub fn progress(&self, now: f64) -> f32 {
        if self.total_secs <= 0.0 {
            return 1.0;
        }
        (self.remaining(now) / self.total_secs).clamp(0.0, 1.0) as f32
    }

    /// Whether the countdown has reached zero (always resolves as cancel/decline).
    pub fn is_expired(&self, now: f64) -> bool {
        self.total_secs > 0.0 && self.remaining(now) <= 0.0
    }

    /// Whether hovering is currently pausing the countdown.
    pub fn is_hovering(&self) -> bool {
        self.hover_started_at.is_some()
    }

    /// Whether an approval click counts at `now`.
    pub fn is_armed(&self, now: f64) -> bool {
        if !self.require_arming {
            return true;
        }
        let settled = (now - self.started_at) >= APPROVE_SETTLE_SECS;
        let rested = self
            .rest_started_at
            .is_some_and(|rest| (now - rest) >= POINTER_REST_SECS);
        settled && rested
    }

    /// Explains why an armed approval is currently blocked, or `None` when armed.
    pub fn arming_refusal(&self, now: f64, injected: bool) -> Option<&'static str> {
        if !self.require_arming {
            return None;
        }
        if injected {
            return Some("Input was posted by automation");
        }
        if (now - self.started_at) < APPROVE_SETTLE_SECS {
            return Some("Waiting for confirmation card to settle");
        }
        match self.rest_started_at {
            None => Some("Move pointer onto card to arm"),
            Some(rest) if (now - rest) < POINTER_REST_SECS => Some("Hold pointer briefly to arm"),
            Some(_) => None,
        }
    }

    /// Updates hover pause and pointer-rest tracking. An injected pointer move resets
    /// `rest_started_at` so automated cursor movement can never arm a confirmation.
    pub fn update_hover(&mut self, inside: bool, now: f64, injected: bool) {
        if inside {
            if self.hover_started_at.is_none() {
                self.hover_started_at = Some(now);
            }
            if injected {
                self.rest_started_at = None;
            } else if self.rest_started_at.is_none() {
                self.rest_started_at = Some(now);
            }
        } else {
            if let Some(h) = self.hover_started_at.take() {
                self.paused_secs += (now - h).max(0.0);
            }
            self.rest_started_at = None;
        }
    }
}

/// Variant of floating overlay card.
#[derive(Debug, Clone, PartialEq)]
pub enum AnswerCardKind {
    /// Full concise AI reply card with structured Markdown blocks, Copy, and Dismiss.
    Answer {
        title: Option<String>,
        markdown: String,
    },
    /// Floating confirmation / element disambiguation card ("You mean this?").
    Confirm(ConfirmState),
    /// Compact anchored glass callout note with a 3px accent rail.
    Note { text: String },
    /// Companion notice card displaying `CompanionNotice` short + full diagnostic details.
    Notice(CompanionNotice),
}

/// Complete state of a single floating answer / confirmation / note / notice card.
#[derive(Debug, Clone, PartialEq)]
pub struct AnswerCardState {
    pub id: String,
    pub kind: AnswerCardKind,
    /// Optional target UI element rectangle (viewport coordinates) to anchor near & connect to.
    pub anchor: Option<Rect>,
    /// Optional override accent color (defaults to Strike Orange or notice/confirm semantic tint).
    pub accent: Option<Color32>,
    /// Provenance label in header (`"SkyStrike"` by default).
    pub brand_label: String,
    /// Custom footer action buttons (e.g. `"Point again"`, `"Retry"`, `"Open Settings"`).
    pub actions: Vec<CardActionButton>,
    /// Timestamp of last clipboard copy for showing transient `"Copied"` feedback.
    pub copied_at: Option<f64>,
    /// Creation timestamp (seconds) driving fade-in and entrance scale.
    pub created_at: f64,
    /// Optional expiration timestamp when fade-out begins (`None` = sticky until dismissed).
    pub until: Option<f64>,
    /// Disables entrance scale animation when accessibility Reduce Motion is active.
    pub reduce_motion: bool,
    /// Uses opaque high-contrast surface instead of translucent obsidian glass.
    pub solid_surface: bool,
    /// When `true`, clicking the body of an Answer/Note card dismisses it (Freefall default
    /// for pure read-only cards without footer actions).
    pub dismiss_on_body_click: bool,
    /// Most recently rendered bounding rectangle (used for Win32 click-through hit routing).
    pub last_rect: Option<Rect>,
}

impl AnswerCardState {
    /// Creates a sticky AI answer card anchored optionally near a pointed element.
    pub fn answer(
        id: impl Into<String>,
        markdown: impl Into<String>,
        anchor: Option<Rect>,
        now: f64,
    ) -> Self {
        Self {
            id: id.into(),
            kind: AnswerCardKind::Answer {
                title: None,
                markdown: markdown.into(),
            },
            anchor,
            accent: None,
            brand_label: "SkyStrike".to_string(),
            actions: Vec::new(),
            copied_at: None,
            created_at: now,
            until: None,
            reduce_motion: false,
            solid_surface: false,
            dismiss_on_body_click: false,
            last_rect: None,
        }
    }

    /// Creates a floating `"You mean this?"` confirmation card anchored near the pointed element.
    pub fn confirm(id: impl Into<String>, confirm: ConfirmState, anchor: Option<Rect>) -> Self {
        let created_at = confirm.started_at;
        Self {
            id: id.into(),
            kind: AnswerCardKind::Confirm(confirm),
            anchor,
            accent: None,
            brand_label: "SkyStrike".to_string(),
            actions: Vec::new(),
            copied_at: None,
            created_at,
            until: None,
            reduce_motion: false,
            solid_surface: false,
            dismiss_on_body_click: false,
            last_rect: None,
        }
    }

    /// Creates a compact glass callout note anchored near an element.
    pub fn note(
        id: impl Into<String>,
        text: impl Into<String>,
        anchor: Option<Rect>,
        now: f64,
        lifetime_secs: Option<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            kind: AnswerCardKind::Note { text: text.into() },
            anchor,
            accent: None,
            brand_label: "SkyStrike".to_string(),
            actions: Vec::new(),
            copied_at: None,
            created_at: now,
            until: lifetime_secs.map(|life| now + life),
            reduce_motion: false,
            solid_surface: false,
            dismiss_on_body_click: true,
            last_rect: None,
        }
    }

    /// Creates a companion status/error notice card from a `CompanionNotice`.
    pub fn notice(
        id: impl Into<String>,
        notice: CompanionNotice,
        anchor: Option<Rect>,
        now: f64,
    ) -> Self {
        Self {
            id: id.into(),
            kind: AnswerCardKind::Notice(notice),
            anchor,
            accent: None,
            brand_label: "SkyStrike".to_string(),
            actions: Vec::new(),
            copied_at: None,
            created_at: now,
            until: None,
            reduce_motion: false,
            solid_surface: false,
            dismiss_on_body_click: false,
            last_rect: None,
        }
    }

    /// Attaches a custom header title for an `Answer` card.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        if let AnswerCardKind::Answer {
            title: ref mut slot,
            ..
        } = self.kind
        {
            *slot = Some(title.into());
        }
        self
    }

    /// Overrides the card's accent color.
    pub fn with_accent(mut self, color: Color32) -> Self {
        self.accent = Some(color);
        self
    }

    /// Appends a footer action button.
    pub fn with_action(mut self, button: CardActionButton) -> Self {
        self.actions.push(button);
        self
    }

    /// Returns the card's current opacity (`0.0..=1.0`) at `now`.
    pub fn opacity(&self, now: f64) -> f32 {
        let in_k = ((now - self.created_at) / CARD_FADE_IN_SECS).clamp(0.0, 1.0);
        let out_k = match self.until {
            None => 1.0,
            Some(until) => {
                ((until + CARD_FADE_OUT_SECS - now) / CARD_FADE_OUT_SECS).clamp(0.0, 1.0)
            }
        };
        (in_k * out_k) as f32
    }

    /// Returns the subtle entrance scale factor (`0.96..=1.0`, or `1.0` with Reduce Motion).
    pub fn entrance_scale(&self, now: f64) -> f32 {
        if self.reduce_motion {
            return 1.0;
        }
        let u = ((now - self.created_at) / CARD_ENTRANCE_SECS).clamp(0.0, 1.0);
        let eased = 1.0 - (1.0 - u).powi(3);
        (0.96 + 0.04 * eased) as f32
    }

    /// Returns `true` once the card has fully faded out.
    pub fn is_gone(&self, now: f64) -> bool {
        self.until
            .is_some_and(|until| now > until + CARD_FADE_OUT_SECS)
    }

    /// Returns `true` if the "Copied" feedback pill should currently show a checkmark.
    pub fn is_copied_active(&self, now: f64) -> bool {
        self.copied_at
            .is_some_and(|t| now >= t && (now - t) < COPIED_FEEDBACK_SECS)
    }

    /// Returns the copyable plain text payload of the card, if applicable.
    pub fn copyable_text(&self) -> Option<String> {
        match &self.kind {
            AnswerCardKind::Answer { markdown, .. } => Some(AnswerBlock::plain(markdown)),
            AnswerCardKind::Notice(n) => Some(n.full.clone()),
            AnswerCardKind::Note { text } => Some(text.trim().to_string()),
            AnswerCardKind::Confirm(_) => None,
        }
    }

    /// Returns `true` if the card's text triggers the credential-phishing safety guard.
    pub fn triggers_secret_guard(&self) -> bool {
        match &self.kind {
            AnswerCardKind::Answer { markdown, .. } => asks_for_secret(markdown),
            AnswerCardKind::Note { text } => asks_for_secret(text),
            AnswerCardKind::Confirm(c) => asks_for_secret(&c.summary),
            AnswerCardKind::Notice(_) => false,
        }
    }

    fn effective_accent(&self, v: &CardVisuals) -> Color32 {
        if let Some(c) = self.accent {
            return c;
        }
        match &self.kind {
            AnswerCardKind::Answer { .. } | AnswerCardKind::Note { .. } => v.accent,
            AnswerCardKind::Confirm(c) => {
                if c.require_arming {
                    v.hold
                } else {
                    v.accent
                }
            }
            AnswerCardKind::Notice(n) => match n.severity {
                NoticeSeverity::Info => v.sky,
                NoticeSeverity::Warning => v.hold,
                NoticeSeverity::Error => v.error,
                NoticeSeverity::Success => v.ok,
            },
        }
    }

    fn estimated_size(&self) -> Vec2 {
        if let Some(rect) = self.last_rect {
            return rect.size();
        }
        match &self.kind {
            AnswerCardKind::Answer { markdown, .. } => estimate_answer_size(markdown),
            AnswerCardKind::Confirm(_) => Vec2::new(CONFIRM_CARD_WIDTH, 168.0),
            AnswerCardKind::Note { text } => estimate_note_size(text),
            AnswerCardKind::Notice(n) => {
                let mut sz = estimate_answer_size(&n.full);
                sz.x = NOTICE_CARD_WIDTH;
                sz.y = sz.y.clamp(112.0, 280.0);
                sz
            }
        }
    }
}

/// User interaction or lifecycle outcome emitted from rendering a floating card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerCardAction {
    None,
    Dismissed {
        id: String,
        by_escape: bool,
    },
    Copied {
        id: String,
        text: String,
    },
    Confirmed {
        id: String,
        confirm_id: String,
    },
    Cancelled {
        id: String,
        confirm_id: String,
        timed_out: bool,
    },
    AlternativeChosen {
        id: String,
        confirm_id: String,
    },
    CustomAction {
        id: String,
        action_id: String,
    },
}

impl AnswerCardAction {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

// ---------------------------------------------------------------------------
// Public Rendering Entry Points
// ---------------------------------------------------------------------------

/// Renders a single floating card anchored near `state.anchor` inside `bounds`,
/// drawing its dashed target connector, handling `Esc` dismissal, updating `state.last_rect`,
/// and returning any user or timer action.
pub fn show_floating_answer_card(
    ctx: &egui::Context,
    state: &mut AnswerCardState,
    bounds: Rect,
    pointer: Pos2,
    now: f64,
) -> AnswerCardAction {
    if state.is_gone(now) {
        return AnswerCardAction::None;
    }

    // Check confirmation timeout before painting so an expired card never lingers.
    if let AnswerCardKind::Confirm(ref confirm) = state.kind
        && confirm.is_expired(now)
    {
        return AnswerCardAction::Cancelled {
            id: state.id.clone(),
            confirm_id: confirm.confirm_id.clone(),
            timed_out: true,
        };
    }

    // Escape immediately dismisses or cancels the active floating card.
    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        return match &state.kind {
            AnswerCardKind::Confirm(c) => AnswerCardAction::Cancelled {
                id: state.id.clone(),
                confirm_id: c.confirm_id.clone(),
                timed_out: false,
            },
            _ => AnswerCardAction::Dismissed {
                id: state.id.clone(),
                by_escape: true,
            },
        };
    }

    let opacity = state.opacity(now);
    let est_size = state.estimated_size();
    let (margin, top_inset) = match state.kind {
        AnswerCardKind::Note { .. } => (8.0, 8.0),
        _ => (DEFAULT_CARD_MARGIN, DEFAULT_TOP_INSET),
    };
    let placed = place_card(est_size, state.anchor, pointer, bounds, margin, top_inset);
    let scale = state.entrance_scale(now);
    let lift_y = if state.reduce_motion {
        0.0
    } else {
        (1.0 - scale) * 60.0
    };
    let pos = Pos2::new(placed.left(), placed.top() + lift_y);

    // Paint the dashed anchor connector on a non-interactive foreground layer behind the card.
    if let Some(target) = state.anchor {
        let dark = ctx.global_style().visuals.dark_mode;
        let visuals = CardVisuals::from_palette(palette::for_dark(dark), dark, state.solid_surface);
        let accent = state.effective_accent(&visuals);
        let connector_rect = state
            .last_rect
            .map(|r| Rect::from_min_size(pos, r.size()))
            .unwrap_or(placed);
        let painter = ctx.layer_painter(LayerId::new(
            Order::Foreground,
            Id::new(("ff_answer_connector", &state.id)),
        ));
        paint_anchor_connector(&painter, connector_rect, target, accent, opacity);
    }

    let mut action = AnswerCardAction::None;
    let area = egui::Area::new(Id::new(("ff_answer_card", &state.id)))
        .fixed_pos(pos)
        .fade_in(false)
        .movable(false)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            action = show_answer_card_inline(ui, state, now);
        });

    let measured = area.response.rect;
    state.last_rect = Some(measured);

    // Keep animating smoothly during entrance, fade-out, countdown, or copied-badge reset.
    let needs_tick = (now - state.created_at) < CARD_ENTRANCE_SECS
        || state.until.is_some_and(|u| now >= u && !state.is_gone(now))
        || state.is_copied_active(now)
        || matches!(state.kind, AnswerCardKind::Confirm(ref c) if c.total_secs > 0.0);
    if needs_tick {
        ctx.request_repaint_after(Duration::from_millis(16));
    }

    action
}

/// Renders a stack of floating cards, pruning any fully faded cards and returning all
/// non-empty actions triggered during this frame.
pub fn show_answer_card_stack(
    ctx: &egui::Context,
    cards: &mut Vec<AnswerCardState>,
    bounds: Rect,
    pointer: Pos2,
    now: f64,
) -> Vec<AnswerCardAction> {
    cards.retain(|c| !c.is_gone(now));
    let mut actions = Vec::new();
    for card in cards.iter_mut() {
        let act = show_floating_answer_card(ctx, card, bounds, pointer, now);
        if !act.is_none() {
            actions.push(act);
        }
    }
    actions
}

/// Renders the card inline inside an existing `egui::Ui` (used by `show_floating_answer_card`,
/// embedded HUD previews, and headless unit tests).
pub fn show_answer_card_inline(
    ui: &mut Ui,
    state: &mut AnswerCardState,
    now: f64,
) -> AnswerCardAction {
    let opacity = state.opacity(now);
    if opacity <= 0.001 {
        return AnswerCardAction::None;
    }

    let v = CardVisuals::for_ui(ui, state.solid_surface);
    let accent = state.effective_accent(&v);
    let is_note = matches!(state.kind, AnswerCardKind::Note { .. });
    let corner = if is_note {
        CornerRadius::same(NOTE_CORNER_RADIUS)
    } else {
        CornerRadius::same(CARD_CORNER_RADIUS)
    };
    let card_width = match &state.kind {
        AnswerCardKind::Answer { .. } => ANSWER_CARD_WIDTH,
        AnswerCardKind::Confirm(_) => CONFIRM_CARD_WIDTH,
        AnswerCardKind::Note { .. } => NOTE_CARD_WIDTH,
        AnswerCardKind::Notice(_) => NOTICE_CARD_WIDTH,
    };

    let stroke_width = if state.solid_surface { 1.5 } else { 1.0 };
    let mut action = AnswerCardAction::None;
    let mut body_clicked = false;
    let mut hover_inside = false;

    let copied_active = state.is_copied_active(now);

    ui.scope(|ui| {
        ui.multiply_opacity(opacity);

        let frame_resp = egui::Frame::new()
            .fill(v.surface_bg)
            .stroke(Stroke::new(stroke_width, v.border))
            .corner_radius(corner)
            .shadow(v.shadow)
            .inner_margin(Margin {
                left: if is_note { 16 } else { 14 },
                right: 14,
                top: 11,
                bottom: 12,
            })
            .show(ui, |ui| {
                ui.set_width((card_width - 28.0).max(160.0));
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);

                match &state.kind {
                    AnswerCardKind::Answer { title, markdown } => {
                        let secret_flag = asks_for_secret(markdown);
                        action = render_answer_card(
                            ui,
                            &v,
                            accent,
                            &state.id,
                            &state.brand_label,
                            title.as_deref(),
                            markdown,
                            copied_active,
                            secret_flag,
                            &state.actions,
                        );
                    }
                    AnswerCardKind::Confirm(confirm) => {
                        action = render_confirm_card(
                            ui,
                            &v,
                            accent,
                            &state.id,
                            &state.brand_label,
                            confirm,
                            now,
                        );
                    }
                    AnswerCardKind::Note { text } => {
                        action = render_note_card(
                            ui,
                            &v,
                            accent,
                            &state.id,
                            &state.brand_label,
                            text,
                            &state.actions,
                        );
                    }
                    AnswerCardKind::Notice(notice) => {
                        action = render_notice_card(
                            ui,
                            &v,
                            accent,
                            &state.id,
                            &state.brand_label,
                            notice,
                            copied_active,
                            &state.actions,
                        );
                    }
                }
            });

        let card_rect = frame_resp.response.rect;
        state.last_rect = Some(card_rect);

        // Paint the crisp left accent rail on compact Note and Notice cards (mirrors NoteCard).
        if matches!(
            state.kind,
            AnswerCardKind::Note { .. } | AnswerCardKind::Notice(_)
        ) {
            let rail = Rect::from_min_max(
                Pos2::new(card_rect.left() + 4.0, card_rect.top() + 9.0),
                Pos2::new(card_rect.left() + 7.0, card_rect.bottom() - 9.0),
            );
            ui.painter()
                .rect_filled(rail, CornerRadius::same(2), accent);
        }

        // Paint a subtle top accent shimmer hairline on Answer & Confirm cards.
        if matches!(
            state.kind,
            AnswerCardKind::Answer { .. } | AnswerCardKind::Confirm(_)
        ) {
            let top_bar = Rect::from_min_max(
                Pos2::new(card_rect.left() + 18.0, card_rect.top() + 0.5),
                Pos2::new(card_rect.right() - 18.0, card_rect.top() + 2.0),
            );
            ui.painter()
                .rect_filled(top_bar, CornerRadius::same(1), accent.linear_multiply(0.55));
        }

        // Track hover for confirmation countdown pause & arming.
        hover_inside = ui.rect_contains_pointer(card_rect);

        // Optional tap-body-to-dismiss for read-only cards when no inner button fired.
        if state.dismiss_on_body_click && action.is_none() && state.actions.is_empty() {
            let click_resp = ui.interact(
                card_rect,
                Id::new(("ff_card_body_click", &state.id)),
                Sense::click(),
            );
            if click_resp.clicked() {
                body_clicked = true;
            }
        }
    });

    // Apply post-render state updates cleanly.
    if let AnswerCardKind::Confirm(ref mut confirm) = state.kind {
        confirm.update_hover(hover_inside, now, false);
    }

    if let AnswerCardAction::Copied { ref text, .. } = action {
        state.copied_at = Some(now);
        ui.ctx().copy_text(text.clone());
    }

    if body_clicked && action.is_none() {
        return AnswerCardAction::Dismissed {
            id: state.id.clone(),
            by_escape: false,
        };
    }

    action
}

// ---------------------------------------------------------------------------
// Internal Variant Renderers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn render_answer_card(
    ui: &mut Ui,
    v: &CardVisuals,
    accent: Color32,
    card_id: &str,
    brand: &str,
    title: Option<&str>,
    markdown: &str,
    copied_active: bool,
    secret_guard_triggered: bool,
    actions: &[CardActionButton],
) -> AnswerCardAction {
    let mut action = AnswerCardAction::None;

    // Header row: Provenance mark + brand + Copy + Close capsules.
    ui.horizontal(|ui| {
        paint_brand_mark(ui, brand, accent, v.accent_ink);
        ui.label(
            RichText::new(brand)
                .font(font_semibold(11.5))
                .color(v.ink_secondary),
        );
        if let Some(t) = title {
            ui.label(RichText::new("·").font(font_body(11.5)).color(v.ink_muted));
            ui.label(
                RichText::new(t)
                    .font(font_semibold(11.5))
                    .color(v.ink_muted),
            );
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if capsule_icon_button(ui, v, "✕", "Dismiss (Esc)").clicked() {
                action = AnswerCardAction::Dismissed {
                    id: card_id.to_string(),
                    by_escape: false,
                };
            }
            let (copy_label, copy_tint) = if copied_active {
                ("✓ Copied", Some(v.ok))
            } else {
                ("Copy", None)
            };
            if capsule_pill_button(ui, v, copy_label, copy_tint, "Copy answer text").clicked() {
                action = AnswerCardAction::Copied {
                    id: card_id.to_string(),
                    text: AnswerBlock::plain(markdown),
                };
            }
        });
    });

    paint_hairline(ui, v.hairline);

    if secret_guard_triggered {
        render_secret_guard_banner(ui, v);
    }

    // Scrollable Markdown block list.
    let scroll_max = (ANSWER_CARD_MAX_HEIGHT - 88.0).max(120.0);
    ScrollArea::vertical()
        .id_salt(("ff_answer_scroll", card_id))
        .max_height(scroll_max)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 7.0);
            let blocks = AnswerBlock::parse(markdown);
            if blocks.is_empty() {
                ui.label(
                    RichText::new("No response text.")
                        .font(font_body(13.0))
                        .color(v.ink_muted),
                );
            } else {
                for block in &blocks {
                    render_answer_block(ui, v, accent, block);
                }
            }
        });

    if !actions.is_empty() {
        paint_hairline(ui, v.hairline);
        if let Some(act) = render_action_footer(ui, v, card_id, actions) {
            action = act;
        }
    }

    action
}

fn render_confirm_card(
    ui: &mut Ui,
    v: &CardVisuals,
    accent: Color32,
    card_id: &str,
    brand: &str,
    confirm: &ConfirmState,
    now: f64,
) -> AnswerCardAction {
    let mut action = AnswerCardAction::None;
    let remaining = confirm.remaining(now);
    let secs = if remaining.is_finite() {
        remaining.ceil().max(0.0) as u32
    } else {
        0
    };
    let armed = confirm.is_armed(now);

    // Header: provenance badge + title ("You mean this?") + countdown ring + close button.
    ui.horizontal(|ui| {
        paint_brand_mark(ui, brand, accent, v.accent_ink);
        ui.label(
            RichText::new(&confirm.title)
                .font(font_semibold(13.5))
                .color(v.ink),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if capsule_icon_button(ui, v, "✕", "Cancel (Esc)").clicked() {
                action = AnswerCardAction::Cancelled {
                    id: card_id.to_string(),
                    confirm_id: confirm.confirm_id.clone(),
                    timed_out: false,
                };
            }
            if confirm.total_secs > 0.0 {
                paint_countdown_ring(
                    ui,
                    v,
                    accent,
                    confirm.progress(now),
                    secs,
                    confirm.is_hovering(),
                );
            }
        });
    });

    // Elevated target callout strip.
    let strip_resp = egui::Frame::new()
        .fill(v.elevated_bg)
        .stroke(Stroke::new(1.0, v.hairline))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin {
            left: 12,
            right: 10,
            top: 8,
            bottom: 8,
        })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(&confirm.summary)
                    .font(font_semibold(13.0))
                    .color(v.ink),
            );
            if let Some(detail) = &confirm.detail {
                ui.label(
                    RichText::new(detail)
                        .font(font_body(11.5))
                        .color(v.ink_muted),
                );
            }
        });

    let strip_rect = strip_resp.response.rect;
    let strip_bar = Rect::from_min_max(
        Pos2::new(strip_rect.left() + 3.0, strip_rect.top() + 6.0),
        Pos2::new(strip_rect.left() + 5.5, strip_rect.bottom() - 6.0),
    );
    ui.painter()
        .rect_filled(strip_bar, CornerRadius::same(2), accent);

    // Subtle status line: countdown state or arming prompt.
    let status_text = if let Some(refusal) = confirm.arming_refusal(now, false) {
        refusal.to_string()
    } else if confirm.total_secs > 0.0 {
        if confirm.is_hovering() {
            format!("Paused ({secs} s left) · click to decide")
        } else {
            format!("Auto-cancels in {secs} s · Esc to cancel")
        }
    } else {
        "Press Esc to cancel".to_string()
    };
    ui.label(
        RichText::new(status_text)
            .font(font_body(11.0))
            .color(v.ink_muted),
    );

    // Action bar: primary confirm + optional alternative + immediate Cancel.
    ui.horizontal(|ui| {
        let approve_alpha = if armed { 1.0 } else { 0.40 };
        let approve_resp = ui.scope(|ui| {
            ui.multiply_opacity(approve_alpha);
            styled_action_button(
                ui,
                v,
                &confirm.approve_label,
                CardButtonStyle::Primary,
                true,
            )
        });
        if approve_resp.inner.clicked() && armed {
            action = AnswerCardAction::Confirmed {
                id: card_id.to_string(),
                confirm_id: confirm.confirm_id.clone(),
            };
        }

        if let Some(alt_label) = &confirm.alternative_label
            && styled_action_button(ui, v, alt_label, CardButtonStyle::Secondary, true).clicked()
        {
            action = AnswerCardAction::AlternativeChosen {
                id: card_id.to_string(),
                confirm_id: confirm.confirm_id.clone(),
            };
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if styled_action_button(ui, v, &confirm.cancel_label, CardButtonStyle::Ghost, true)
                .clicked()
            {
                action = AnswerCardAction::Cancelled {
                    id: card_id.to_string(),
                    confirm_id: confirm.confirm_id.clone(),
                    timed_out: false,
                };
            }
        });
    });

    action
}

fn render_note_card(
    ui: &mut Ui,
    v: &CardVisuals,
    accent: Color32,
    card_id: &str,
    brand: &str,
    text: &str,
    actions: &[CardActionButton],
) -> AnswerCardAction {
    let mut action = AnswerCardAction::None;

    ui.horizontal(|ui| {
        paint_brand_mark(ui, brand, accent, v.accent_ink);
        ui.label(
            RichText::new(brand)
                .font(font_semibold(11.0))
                .color(v.ink_secondary),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if capsule_icon_button(ui, v, "✕", "Dismiss (Esc)").clicked() {
                action = AnswerCardAction::Dismissed {
                    id: card_id.to_string(),
                    by_escape: false,
                };
            }
        });
    });

    let safe_text: Cow<'_, str> = if text.contains('[') || text.contains('<') {
        Cow::Owned(strip_markdown_links(text))
    } else {
        Cow::Borrowed(text)
    };
    ui.label(
        RichText::new(safe_text.as_ref())
            .font(font_body(12.5))
            .color(v.ink),
    );

    if !actions.is_empty() {
        paint_hairline(ui, v.hairline);
        if let Some(act) = render_action_footer(ui, v, card_id, actions) {
            action = act;
        }
    }

    action
}

#[allow(clippy::too_many_arguments)]
fn render_notice_card(
    ui: &mut Ui,
    v: &CardVisuals,
    accent: Color32,
    card_id: &str,
    brand: &str,
    notice: &CompanionNotice,
    copied_active: bool,
    actions: &[CardActionButton],
) -> AnswerCardAction {
    let mut action = AnswerCardAction::None;

    let severity_tag = match notice.severity {
        NoticeSeverity::Info => "Notice",
        NoticeSeverity::Warning => "Reconnect",
        NoticeSeverity::Error => "Issue",
        NoticeSeverity::Success => "Online",
    };

    ui.horizontal(|ui| {
        paint_brand_mark(ui, brand, accent, v.accent_ink);
        ui.label(
            RichText::new(brand)
                .font(font_semibold(11.5))
                .color(v.ink_secondary),
        );
        ui.label(
            RichText::new(severity_tag)
                .font(font_semibold(10.5))
                .color(accent),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if capsule_icon_button(ui, v, "✕", "Dismiss (Esc)").clicked() {
                action = AnswerCardAction::Dismissed {
                    id: card_id.to_string(),
                    by_escape: false,
                };
            }
            let (copy_label, copy_tint) = if copied_active {
                ("✓ Copied", Some(v.ok))
            } else {
                ("Copy", None)
            };
            if capsule_pill_button(ui, v, copy_label, copy_tint, "Copy notice details").clicked() {
                action = AnswerCardAction::Copied {
                    id: card_id.to_string(),
                    text: notice.full.clone(),
                };
            }
        });
    });

    ui.label(
        RichText::new(&notice.short)
            .font(font_semibold(13.5))
            .color(v.ink),
    );
    ui.label(
        RichText::new(&notice.full)
            .font(font_body(12.5))
            .color(v.ink_secondary),
    );

    if !actions.is_empty() {
        paint_hairline(ui, v.hairline);
        if let Some(act) = render_action_footer(ui, v, card_id, actions) {
            action = act;
        }
    }

    action
}

// ---------------------------------------------------------------------------
// Markdown Block & Micro-Control Helpers
// ---------------------------------------------------------------------------

fn render_answer_block(ui: &mut Ui, v: &CardVisuals, accent: Color32, block: &AnswerBlock) {
    match block {
        AnswerBlock::Heading { level, text } => {
            let size = if *level <= 1 { 15.0 } else { 13.5 };
            ui.add_space(2.0);
            let job = build_inline_job(text, font_semibold(size), size, v, true);
            ui.label(job);
        }
        AnswerBlock::Paragraph(text) => {
            let job = build_inline_job(text, font_body(13.0), 13.0, v, false);
            ui.label(job);
        }
        AnswerBlock::Bullet(text) => {
            ui.horizontal_top(|ui| {
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 18.0), Sense::hover());
                ui.painter().circle_filled(
                    Pos2::new(dot_rect.center().x, dot_rect.top() + 9.0),
                    2.6,
                    accent,
                );
                let job = build_inline_job(text, font_body(13.0), 13.0, v, false);
                ui.label(job);
            });
        }
        AnswerBlock::Numbered { n, text } => {
            ui.horizontal_top(|ui| {
                let (badge_rect, _) = ui.allocate_exact_size(Vec2::new(18.0, 18.0), Sense::hover());
                let center = badge_rect.center();
                ui.painter().circle_filled(center, 9.0, accent);
                ui.painter().text(
                    center,
                    egui::Align2::CENTER_CENTER,
                    n.to_string(),
                    font_semibold(10.5),
                    v.accent_ink,
                );
                let job = build_inline_job(text, font_body(13.0), 13.0, v, false);
                ui.label(job);
            });
        }
        AnswerBlock::Code(code) => {
            egui::Frame::new()
                .fill(v.sunken_bg)
                .stroke(Stroke::new(1.0, v.hairline))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(code).font(font_mono(11.5)).color(v.ink));
                });
        }
        AnswerBlock::Rule => {
            paint_hairline(ui, v.hairline);
        }
    }
}

fn build_inline_job(
    text: &str,
    base_font: FontId,
    base_size: f32,
    v: &CardVisuals,
    base_bold: bool,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    let spans = parse_inline_spans(text);
    for span in spans {
        match span {
            InlineSpan::Plain(s) => {
                job.append(&s, 0.0, TextFormat::simple(base_font.clone(), v.ink));
            }
            InlineSpan::Bold(s) => {
                job.append(&s, 0.0, TextFormat::simple(font_semibold(base_size), v.ink));
            }
            InlineSpan::Italic(s) => {
                let mut fmt = TextFormat::simple(
                    if base_bold {
                        font_semibold(base_size)
                    } else {
                        base_font.clone()
                    },
                    v.ink_secondary,
                );
                fmt.italics = true;
                job.append(&s, 0.0, fmt);
            }
            InlineSpan::Code(s) => {
                let mut fmt = TextFormat::simple(font_mono((base_size - 1.0).max(11.0)), v.ink);
                fmt.background = v.elevated_bg;
                let mut padded = String::with_capacity(s.len() + 2);
                padded.push(' ');
                padded.push_str(&s);
                padded.push(' ');
                job.append(&padded, 0.0, fmt);
            }
        }
    }
    job
}

fn render_secret_guard_banner(ui: &mut Ui, v: &CardVisuals) {
    egui::Frame::new()
        .fill(v.hold.linear_multiply(0.16))
        .stroke(Stroke::new(1.0, v.hold.linear_multiply(0.45)))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(
                    "Safety note: SkyStrike never asks you to type passwords or codes on screen.",
                )
                .font(font_semibold(11.0))
                .color(v.hold),
            );
        });
}

fn render_action_footer(
    ui: &mut Ui,
    v: &CardVisuals,
    card_id: &str,
    actions: &[CardActionButton],
) -> Option<AnswerCardAction> {
    let mut triggered = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
        for btn in actions {
            if styled_action_button(ui, v, &btn.label, btn.style, btn.enabled).clicked() {
                triggered = Some(AnswerCardAction::CustomAction {
                    id: card_id.to_string(),
                    action_id: btn.id.clone(),
                });
            }
        }
    });
    triggered
}

/// Paints the small circular provenance disc (`"S"` / `"F"`) matching Freefall's mark.
fn paint_brand_mark(ui: &mut Ui, brand: &str, disc: Color32, ink: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
    let center = rect.center();
    ui.painter().circle_filled(center, 7.5, disc);
    let mut buf = [0u8; 4];
    let initial = brand
        .chars()
        .next()
        .unwrap_or('S')
        .to_ascii_uppercase()
        .encode_utf8(&mut buf);
    ui.painter().text(
        center,
        egui::Align2::CENTER_CENTER,
        initial,
        font_semibold(9.5),
        ink,
    );
}

/// Paints a circular countdown ring with centered tabular seconds digit (mirrors `ConfirmPill`).
fn paint_countdown_ring(
    ui: &mut Ui,
    v: &CardVisuals,
    accent: Color32,
    progress: f32,
    secs: u32,
    hovering: bool,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
    let center = rect.center();
    let radius = 10.0;
    let painter = ui.painter();

    let track_color = if hovering {
        accent.linear_multiply(0.28)
    } else {
        v.pill_bg
    };
    painter.circle_stroke(center, radius, Stroke::new(2.2, track_color));

    let clamped = progress.clamp(0.0, 1.0);
    if clamped > 0.005 {
        let steps = ((clamped * 36.0).ceil() as usize).max(2);
        let start_angle = -std::f32::consts::FRAC_PI_2;
        let sweep = std::f32::consts::TAU * clamped;
        let pts: Vec<Pos2> = (0..=steps)
            .map(|i| {
                let a = start_angle + sweep * (i as f32 / steps as f32);
                Pos2::new(center.x + radius * a.cos(), center.y + radius * a.sin())
            })
            .collect();
        painter.add(Shape::line(pts, Stroke::new(2.2, accent)));
    }

    painter.text(
        center,
        egui::Align2::CENTER_CENTER,
        secs.to_string(),
        font_mono(10.0),
        v.ink,
    );
}

fn paint_hairline(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.left(), rect.center().y),
            Pos2::new(rect.right(), rect.center().y),
        ],
        Stroke::new(1.0, color),
    );
}

fn capsule_pill_button(
    ui: &mut Ui,
    v: &CardVisuals,
    label: &str,
    tint: Option<Color32>,
    tooltip: &str,
) -> egui::Response {
    let text_color = tint.unwrap_or(v.ink_secondary);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_semibold(11.0), text_color);
    let desired = Vec2::new((galley.size().x + 16.0).max(40.0), 22.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let fill = if resp.hovered() {
        v.pill_hover
    } else {
        v.pill_bg
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(11),
        fill,
        Stroke::new(0.75, v.hairline),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_semibold(11.0),
        text_color,
    );
    resp.on_hover_text(tooltip)
}

fn capsule_icon_button(ui: &mut Ui, v: &CardVisuals, glyph: &str, tooltip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
    let fill = if resp.hovered() {
        v.pill_hover
    } else {
        v.pill_bg
    };
    let fg = if resp.hovered() {
        v.ink
    } else {
        v.ink_secondary
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(11),
        fill,
        Stroke::new(0.75, v.hairline),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        glyph,
        font_semibold(10.5),
        fg,
    );
    resp.on_hover_text(tooltip)
}

fn styled_action_button(
    ui: &mut Ui,
    v: &CardVisuals,
    label: &str,
    style: CardButtonStyle,
    enabled: bool,
) -> egui::Response {
    let (fill, hover_fill, fg, stroke) = match style {
        CardButtonStyle::Primary => (
            v.accent,
            v.accent.linear_multiply(1.08),
            v.accent_ink,
            Stroke::NONE,
        ),
        CardButtonStyle::Secondary => (
            v.elevated_bg,
            v.pill_hover,
            v.ink,
            Stroke::new(1.0, v.border),
        ),
        CardButtonStyle::Ghost => (
            Color32::TRANSPARENT,
            v.pill_bg,
            v.ink_secondary,
            Stroke::new(1.0, v.hairline),
        ),
        CardButtonStyle::Danger => (
            v.danger_fill,
            v.danger_fill.linear_multiply(1.1),
            Color32::WHITE,
            Stroke::NONE,
        ),
    };

    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_semibold(12.0), fg);
    let desired = Vec2::new((galley.size().x + 22.0).max(64.0), 28.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(desired, sense);
    let bg = if !enabled {
        fill.linear_multiply(0.45)
    } else if resp.hovered() {
        hover_fill
    } else {
        fill
    };
    let text_col = if enabled {
        fg
    } else {
        fg.linear_multiply(0.55)
    };
    ui.painter()
        .rect(rect, CornerRadius::same(8), bg, stroke, StrokeKind::Inside);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_semibold(12.0),
        text_col,
    );
    resp
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use crate::theme::{DARK, LIGHT};

    #[test]
    fn companion_notice_fit_respects_word_boundaries_and_limit() {
        assert_eq!(CompanionNotice::fit("Short line", 40), "Short line");
        assert_eq!(
            CompanionNotice::fit("Line one\n\n   line   two", 40),
            "Line one line two"
        );
        let fitted = CompanionNotice::fit(
            "This is a very long error message that exceeds forty characters easily",
            40,
        );
        assert!(fitted.chars().count() <= 40);
        assert!(fitted.ends_with('…'));
        assert!(!fitted.contains("charac"));

        // Trailing punctuation stripped before ellipsis.
        let punct = CompanionNotice::fit("Connection dropped, retrying soon afterwards", 20);
        assert_eq!(punct, "Connection dropped…");

        // Single huge word falls back to hard prefix + ellipsis.
        let word = CompanionNotice::fit("supercalifragilisticexpialidocious", 12);
        assert_eq!(word.chars().count(), 12);
        assert!(word.ends_with('…'));
    }

    #[test]
    fn companion_notice_error_codes_and_model_next_steps() {
        let short_pass = CompanionNotice::from_error("other", "Mic muted");
        assert_eq!(short_pass.short, "Mic muted");
        assert_eq!(short_pass.full, "Mic muted");

        let timeout = CompanionNotice::from_error(
            "timeout",
            "The action timed out after waiting forty-five seconds for the window to appear",
        );
        assert_eq!(timeout.short, "Took too long, so I stopped");
        assert!(!timeout.full.contains(SLOW_STEP));

        let stuck_same = CompanionNotice::from_error(
            "stuck",
            "Aborted because the same text was typed repeatedly into the composer field",
        );
        assert_eq!(stuck_same.short, "Typed the same text again, so I stopped");

        let stuck_other = CompanionNotice::from_error(
            "stuck",
            "No visible progress after three retries on the same dialog box",
        );
        assert_eq!(stuck_other.short, "Stuck on the same step, so I stopped");

        let key_err = CompanionNotice::from_error(
            "provider",
            "HTTP 401 unauthorized: API key rejected by endpoint during completion request",
        );
        assert_eq!(key_err.short, "The model refused the key");
        assert!(key_err.full.ends_with(KEY_STEP));

        // Do not duplicate next step when the backend already included it.
        let dedup = CompanionNotice::from_error(
            "provider",
            "HTTP 429 rate limit hit on primary route. Wait a minute before sending another request.",
        );
        assert_eq!(dedup.short, "The model is busy or out of quota");
        assert!(!dedup.full.ends_with(QUOTA_STEP));

        let audio = CompanionNotice::from_error(
            "audio_empty",
            "Captured audio buffer contained silence across the entire recording window",
        );
        assert_eq!(audio.short, "I could not hear that");
    }

    #[test]
    fn companion_notice_connection_and_live_refused_variants() {
        let recon = CompanionNotice::reconnecting("socket reset", 2, 5);
        assert_eq!(recon.short, "Lost the brain. Reconnecting");
        assert!(recon.full.contains("(socket reset)"));
        assert!(recon.full.contains("try 2 of 5"));
        assert_eq!(recon.severity, NoticeSeverity::Warning);

        let back = CompanionNotice::reconnected();
        assert_eq!(back.short, "Back online");
        assert_eq!(back.severity, NoticeSeverity::Success);

        let gave = CompanionNotice::gave_up("connection refused", 5);
        assert_eq!(gave.short, "Can't reach the brain");
        assert!(gave.full.contains("5 tries"));
        assert_eq!(gave.severity, NoticeSeverity::Error);

        let live_both = CompanionNotice::live_refused(Some("Parakeet V3"), true);
        assert!(live_both.short.contains("Parakeet V3"));
        assert!(live_both.full.contains("Keep voice local"));

        let live_local = CompanionNotice::live_refused(None, true);
        assert_eq!(live_local.short, "Voice stays local: Live is off");

        let live_brain = CompanionNotice::live_refused(None, false);
        assert!(live_brain.short.contains("Live is off"));
    }

    #[test]
    fn reconnect_policy_schedule_matches_freefall_backoff() {
        let policy = ReconnectPolicy::default();
        assert_eq!(policy.tries(), 5);
        assert_eq!(policy.delay_before(0), None);
        assert_eq!(policy.delay_before(1), Some(0.5));
        assert_eq!(policy.delay_before(5), Some(8.0));
        assert_eq!(policy.delay_before(6), None);
    }

    #[test]
    fn answer_block_parses_markdown_subset_and_strips_links() {
        let md = "# Quick Fix\r\n\
First line\r\n\
second line.\r\n\
\r\n\
- Bullet [click here](https://evil.example)\r\n\
1. Open <https://settings.example>\r\n\
---\r\n\
```rust\r\n\
let x = 42;\r\n\
```\r\n";

        let blocks = AnswerBlock::parse(md);
        assert_eq!(
            blocks,
            vec![
                AnswerBlock::Heading {
                    level: 1,
                    text: "Quick Fix".into()
                },
                AnswerBlock::Paragraph("First line second line.".into()),
                AnswerBlock::Bullet("Bullet [click here](https://evil.example)".into()),
                AnswerBlock::Numbered {
                    n: 1,
                    text: "Open <https://settings.example>".into()
                },
                AnswerBlock::Rule,
                AnswerBlock::Code("let x = 42;".into()),
            ]
        );

        assert_eq!(
            strip_markdown_links("See [docs](https://example.com) or <mailto:a@b.com>"),
            "See docs or mailto:a@b.com"
        );

        let spans = parse_inline_spans("Press **Save** or `Ctrl+S` in *Settings*");
        assert_eq!(
            spans,
            vec![
                InlineSpan::Plain("Press ".into()),
                InlineSpan::Bold("Save".into()),
                InlineSpan::Plain(" or ".into()),
                InlineSpan::Code("Ctrl+S".into()),
                InlineSpan::Plain(" in ".into()),
                InlineSpan::Italic("Settings".into()),
            ]
        );
    }

    #[test]
    fn secret_guard_flags_credential_prompts_only() {
        assert!(asks_for_secret("Please enter your password now."));
        assert!(asks_for_secret("Type the 2fa code into the box."));
        assert!(asks_for_secret("Share your verification code to continue."));
        assert!(!asks_for_secret(
            "Click the Save button in the top-right corner."
        ));
        assert!(!asks_for_secret(
            "Password manager window was redacted automatically."
        ));
    }

    #[test]
    fn place_card_anchors_right_left_below_and_clamps() {
        let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let card = Vec2::new(300.0, 140.0);

        // Room on the right -> places right of target.
        let left_anchor = Rect::from_min_size(Pos2::new(100.0, 120.0), Vec2::new(80.0, 32.0));
        let r1 = place_card(card, Some(left_anchor), Pos2::ZERO, bounds, 16.0, 40.0);
        assert!((r1.left() - (left_anchor.right() + ANCHOR_GAP)).abs() < 0.01);
        assert!((r1.top() - left_anchor.top()).abs() < 0.01);

        // Anchor near right edge -> flips to left of target.
        let right_anchor = Rect::from_min_size(Pos2::new(1120.0, 120.0), Vec2::new(100.0, 32.0));
        let r2 = place_card(card, Some(right_anchor), Pos2::ZERO, bounds, 16.0, 40.0);
        assert!((r2.right() - (right_anchor.left() - ANCHOR_GAP)).abs() < 0.01);

        // No anchor -> docks to top-right safe area.
        let r3 = place_card(card, None, Pos2::ZERO, bounds, 16.0, 40.0);
        assert!((r3.right() - (bounds.right() - 16.0)).abs() < 0.01);
        assert!((r3.top() - 40.0).abs() < 0.01);

        // Edge point stays strictly on rect perimeter.
        let ep = edge_point(r1, left_anchor.center(), r1.center());
        assert!((ep.x - r1.left()).abs() < 0.01);
    }

    #[test]
    fn confirm_state_hover_pauses_countdown_and_enforces_arming() {
        let mut c = ConfirmState::gated_action("c1", "Send email to team", 5.0, 10.0);
        assert!(!c.is_armed(10.5));
        assert!((c.remaining(11.0) - 4.0).abs() < 1e-6);

        // Hover pauses countdown and starts rest timer.
        c.update_hover(true, 11.0, false);
        assert!(c.is_hovering());
        assert!((c.remaining(12.5) - 4.0).abs() < 1e-6);
        assert!(c.is_armed(11.9));

        // An injected move resets rest timer and disarms.
        c.update_hover(true, 12.5, true);
        assert!(!c.is_armed(12.6));

        // Leaving resumes countdown without losing paused duration.
        c.update_hover(false, 13.0, false);
        assert!(!c.is_hovering());
        assert!((c.remaining(14.0) - 3.0).abs() < 1e-6);
        assert!(c.is_expired(18.0));
    }

    #[test]
    fn card_animation_opacity_and_reduce_motion() {
        let mut card = AnswerCardState::note("n1", "Pointed here", None, 10.0, Some(6.0));
        assert!((card.opacity(10.0) - 0.0).abs() < 1e-4);
        assert!((card.opacity(10.15) - 1.0).abs() < 1e-4);
        assert!((card.opacity(16.0) - 1.0).abs() < 1e-4);
        assert!((card.opacity(16.4) - 0.5).abs() < 1e-3);
        assert!(card.is_gone(16.85));

        assert!(card.entrance_scale(10.0) < 1.0);
        assert!((card.entrance_scale(10.3) - 1.0).abs() < 1e-4);
        card.reduce_motion = true;
        assert!((card.entrance_scale(10.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn headless_egui_renders_all_four_card_variants_and_handles_escape() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let anchor = Some(Rect::from_min_size(
            Pos2::new(220.0, 180.0),
            Vec2::new(120.0, 34.0),
        ));

        let mut answer = AnswerCardState::answer(
            "ans-1",
            "## Export ready\n1. Click **Export**\n2. Pick `PNG` format",
            anchor,
            1.0,
        )
        .with_title("Guide")
        .with_action(CardActionButton::primary("point_again", "Point again"));

        let mut confirm = AnswerCardState::confirm(
            "cfm-1",
            ConfirmState::you_mean_this(
                "req-7",
                "Click 'Export PNG' button",
                Some("Button · Studio · (280, 197)".into()),
                5.0,
                1.0,
            ),
            anchor,
        );

        let mut note =
            AnswerCardState::note("note-1", "Settings live here.", anchor, 1.0, Some(6.0));
        let mut notice = AnswerCardState::notice(
            "notice-1",
            CompanionNotice::reconnecting("pipe closed", 1, 5),
            None,
            1.0,
        );

        let mut raw = egui::RawInput {
            screen_rect: Some(bounds),
            ..Default::default()
        };

        let mut out = ctx.run_ui(raw.clone(), |ui| {
            let a1 = show_floating_answer_card(ui.ctx(), &mut answer, bounds, Pos2::ZERO, 1.5);
            let a2 = show_floating_answer_card(ui.ctx(), &mut confirm, bounds, Pos2::ZERO, 1.5);
            let a3 = show_floating_answer_card(ui.ctx(), &mut note, bounds, Pos2::ZERO, 1.5);
            let a4 = show_floating_answer_card(ui.ctx(), &mut notice, bounds, Pos2::ZERO, 1.5);
            assert!(a1.is_none());
            assert!(a2.is_none());
            assert!(a3.is_none());
            assert!(a4.is_none());
        });
        out.textures_delta.clear();

        let ans_rect = answer.last_rect.expect("answer rect measured");
        let cfm_rect = confirm.last_rect.expect("confirm rect measured");
        let note_rect = note.last_rect.expect("note rect measured");
        let notice_rect = notice.last_rect.expect("notice rect measured");
        assert!(ans_rect.width() >= 300.0 && ans_rect.height() > 60.0);
        assert!(cfm_rect.width() >= 280.0 && cfm_rect.height() > 80.0);
        assert!(note_rect.width() >= 200.0 && note_rect.height() > 40.0);
        assert!(notice_rect.width() >= 280.0 && notice_rect.height() > 70.0);

        // Pressing Escape cancels confirm and dismisses answer card.
        raw.events.push(egui::Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut esc_confirm = AnswerCardAction::None;
        let mut esc_answer = AnswerCardAction::None;
        let mut out2 = ctx.run_ui(raw, |ui| {
            esc_confirm =
                show_floating_answer_card(ui.ctx(), &mut confirm, bounds, Pos2::ZERO, 2.0);
            esc_answer = show_floating_answer_card(ui.ctx(), &mut answer, bounds, Pos2::ZERO, 2.0);
        });
        out2.textures_delta.clear();

        assert_eq!(
            esc_confirm,
            AnswerCardAction::Cancelled {
                id: "cfm-1".into(),
                confirm_id: "req-7".into(),
                timed_out: false
            }
        );
        assert_eq!(
            esc_answer,
            AnswerCardAction::Dismissed {
                id: "ans-1".into(),
                by_escape: true
            }
        );
    }

    #[test]
    fn obsidian_glass_visuals_keep_high_contrast() {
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
        fn ratio(a: Color32, b: Color32) -> f64 {
            let (x, y) = (luminance(a), luminance(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        }

        let dark_v = CardVisuals::from_palette(&DARK, true, true);
        assert!(ratio(dark_v.ink, dark_v.surface_bg) >= 12.0);
        assert!(ratio(dark_v.ink_secondary, dark_v.surface_bg) >= 7.0);
        assert!(ratio(dark_v.accent_ink, dark_v.accent) >= 6.0);

        let light_v = CardVisuals::from_palette(&LIGHT, false, true);
        assert!(ratio(light_v.ink, light_v.surface_bg) >= 12.0);
        assert!(ratio(light_v.accent_ink, light_v.accent) >= 4.5);
    }
}
