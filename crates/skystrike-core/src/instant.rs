use std::sync::OnceLock;

use regex_automata::meta::Regex;

use crate::types::{ActionCommand, MediaAction, MouseButton, SnapDirection};

/// Repeat window (`15.0 s`) matching `freefall/instant.py` for `"again"` / `"a little more"`.
pub const REPEAT_WINDOW_SECS: f64 = 15.0;
/// Standard Windows notch delta (`120` per wheel notch).
pub const NOTCH_DELTA: i32 = 120;
const DEFAULT_NOTCHES: i32 = 3;
const MAX_NOTCHES: i32 = 30;

/// Context tracked across turns for zero-LLM fast-path resolution.
#[derive(Debug, Clone, Default)]
pub struct InstantContext {
    pub active_app: Option<String>,
    /// Sampled at command time in virtual desktop coordinates.
    pub cursor_pos: Option<(i32, i32)>,
    pub last_scroll: Option<(f64, i32, i32)>,
    pub now_secs: f64,
}

struct InstantPatterns {
    polite_prefix: Regex,
    polite_suffix: Regex,
    scroll: Regex,
    page_scroll: Regex,
    page_key: Regex,
    another_page: Regex,
    again: Regex,
    tab_nav: Regex,
    tab_num: Regex,
    window_cmd: Regex,
    zoom: Regex,
    click: Regex,
    press_chord: Regex,
    type_cmd: Regex,
    open_cmd: Regex,
    stop: Regex,
    undo: Regex,
    redo: Regex,
    shortcut: Regex,
}

fn patterns() -> &'static InstantPatterns {
    static PATS: OnceLock<InstantPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static instant regex-automata pattern");
        InstantPatterns {
            polite_prefix: rx(
                r"(?i)^(?:please\s+|hey\s+skystrike[,\s]+|skystrike[,\s]+|can\s+you\s+|could\s+you\s+)+",
            ),
            polite_suffix: rx(r"(?i)\s+please[.!]*$"),
            scroll: rx(
                r"(?i)^(?:scroll|desplazar|desplaza|faire\s+défiler|scrollen)\s+(up|down|arriba|abajo|haut|bas|hoch|runter)(?:\s+(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?)?$",
            ),
            page_scroll: rx(
                r"(?i)^(?:scroll|go|move)\s+(up|down)\s+(?:by\s+)?(?:(half)\s+(?:a\s+|of\s+a\s+)?|(a|one|two|three|four|five|\d{1,2})\s+(?:full\s+|whole\s+|entire\s+)?)(?:page|screen)s?$",
            ),
            page_key: rx(r"(?i)^page\s+(up|down)$"),
            another_page: rx(r"(?i)^(?:another|one\s+more|next)\s+(?:full\s+)?(?:page|screen)$|^another(?:\s+one)?$"),
            again: rx(
                r"(?i)^(?:(again|once\s+more|one\s+more\s+time|keep\s+going|keep\s+scrolling|scroll\s+more|otra\s+vez|encore)|((?:a\s+)?(?:little|tiny|bit)(?:\s+bit)?\s+more|un\s+poco\s+m[aá]s))$",
            ),
            tab_nav: rx(
                r"(?i)^(?:(?:open(?:\s+up)?|go\s+to|switch\s+to)\s+)?(?:a\s+|the\s+)?(?:(reopen)(?:\s+(?:the\s+|my\s+)?(?:last\s+)?closed)?|(next|previous|prev|new|close))\s+(?:browser\s+)?tab$|^nueva\s+pesta[nñ]a$|^n[aä]chster\s+tab$|^nouvel\s+onglet$",
            ),
            tab_num: rx(r"(?i)^(?:(?:go|switch)\s+to\s+)?tab\s+([1-9])$"),
            window_cmd: rx(
                r"(?i)^(?:(minimize|maximize)(?:\s+(?:the|this|active|current))?\s+window|(switch)\s+windows?|snap(?:\s+(?:the|this))?\s+window\s+(left|right))$",
            ),
            zoom: rx(
                r"(?i)^zoom\s+(in|out|reset)$|^reset\s+zoom$|^acercar$|^alejar$|^heranzoomen$|^herauszoomen$",
            ),
            click: rx(r"(?i)^(?:(double|right)[\s-]+)?click(?:\s+(?:here|there|it|that))?$"),
            press_chord: rx(r"(?i)^(?:press|hit|hotkey)\s+([a-z0-9_+ -]{1,40})$"),
            type_cmd: rx(r#"(?i)^type\s+"?(.+?)"?$"#),
            open_cmd: rx(
                r"(?i)^(?:open(?:\s+up)?|launch|switch\s+to|abrir|ouvrir|[oö]ffnen)\s+(?:the\s+|my\s+)?([a-z0-9 ._'&/-]{1,60})$",
            ),
            stop: rx(
                r"(?i)^(?:stop|cancel|abort|never\s*mind|halt|wait|freeze|shut\s+up|quiet|parar|detener|arr[eê]ter|stopp|停止|やめて)$",
            ),
            undo: rx(r"(?i)^(?:undo(?:\s+(?:that|it|this))?|deshac(?:er|e)|annuler|r[uü]ckg[aä]ngig|元に戻す)$"),
            redo: rx(r"(?i)^(?:redo(?:\s+(?:that|it|this))?|rehacer|r[eé]tablir|wiederherstellen)$"),
            shortcut: rx(
                r"(?i)^(?P<kind>find|find\s+text|search|find\s+(?:on|in)\s+(?:this\s+|the\s+)?page|go\s+back|back|go\s+forward|hard\s+(?:reload|refresh)(?:\s+(?:the\s+)?page)?|reload|refresh(?:\s+page)?|(?:(?:focus|select)\s+)?(?:the\s+)?address\s+bar|copy(?:\s+that)?|paste(?:\s+it)?|cut(?:\s+that)?|select\s+all|save(?:\s+file)?|(?:mute|unmute)(?:\s+(?:the\s+)?(?:volume|audio|sound))?|volume\s+(?:up|down)|(?:turn|bump)\s+(?:(?:the\s+)?volume\s+(?:up|down)|(?:up|down)\s+(?:the\s+)?volume)|(?:increase|raise|decrease|lower)\s+(?:the\s+)?volume|play(?:[\s/-]+pause)?|pause|next\s+(?:track|song)|(?:previous|prev)\s+(?:track|song))$",
            ),
        }
    })
}

/// Ensures the precompiled `regex-automata` DFA/meta engine is initialized up front (`0 ms` runtime jitter).
pub fn warmup_instant_grammar() {
    let _ = patterns();
}

fn is_browser(app: Option<&str>) -> bool {
    let Some(name) = app else {
        return false;
    };
    let lower = name.trim().to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    matches!(
        stem,
        "chrome" | "msedge" | "edge" | "firefox" | "brave" | "arc" | "vivaldi" | "opera" | "zen"
    )
}

fn is_explorer(app: Option<&str>) -> bool {
    let Some(name) = app else {
        return false;
    };
    let lower = name.trim().to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    stem == "explorer"
}

fn strip_suffix_ascii_ci<'a>(s: &'a str, suffix: &str) -> &'a str {
    let Some(split) = s.len().checked_sub(suffix.len()) else {
        return s;
    };
    if s.is_char_boundary(split) && s[split..].eq_ignore_ascii_case(suffix) {
        &s[..split]
    } else {
        s
    }
}

/// Maps common spoken Windows application names to direct `ShellExecuteExW` targets
/// (App Paths executables, System32 executables, or registered URI protocols).
fn canonical_launch_target(lower: &str) -> Option<&'static str> {
    match lower {
        "google chrome" | "chrome" | "chrome browser" => Some("chrome"),
        "microsoft edge" | "ms edge" | "msedge" | "edge" => Some("msedge"),
        "mozilla firefox" | "firefox" => Some("firefox"),
        "discord" => Some("discord:"),
        "windows notepad" => Some("notepad"),
        "spotify" => Some("spotify:"),
        "file explorer" | "windows explorer" | "explorer" => Some("explorer"),
        "terminal" | "windows terminal" | "wt" => Some("wt"),
        "calculator" | "calc" => Some("calc"),
        "settings" | "windows settings" | "system settings" => Some("ms-settings:"),
        "steam" => Some("steam:"),
        "vscode" | "vs code" | "visual studio code" | "code" => Some("code"),
        _ => None,
    }
}

pub(crate) fn trim_command(input: &str) -> &str {
    let punctuation = |c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '.' | '!'
                    | '?'
                    | ','
                    | ';'
                    | '"'
                    | '\''
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '«'
                    | '»'
                    | '…'
                    | '。'
                    | '！'
                    | '？'
            )
    };
    let trimmed = input.trim_end_matches(punctuation);
    let start = trimmed.trim_start_matches(punctuation);
    // Keep the decimal point in a bare ".5" even inside quotes or a polite
    // wrapper. Dropping it would turn malformed input into a valid badge.
    let offset = trimmed.len() - start.len();
    if start.starts_with(|c: char| c.is_ascii_digit()) && trimmed[..offset].ends_with('.') {
        &trimmed[offset - 1..]
    } else {
        start
    }
}

fn strip_polite(input: &str, pats: &InstantPatterns) -> String {
    let mut s = input.trim();
    if let Some(m) = pats.polite_prefix.find(s) {
        s = s[m.end()..].trim();
    }
    // Punctuation in a dictation payload is data.
    if pats.type_cmd.is_match(s) {
        return s.to_owned();
    }
    s = trim_command(s);
    if let Some(m) = pats.polite_prefix.find(s) {
        s = trim_command(&s[m.end()..]);
    }
    if let Some(m) = pats.polite_suffix.find(s) {
        s = trim_command(&s[..m.start()]);
    }
    s.to_owned()
}

pub(crate) fn clean_command(input: &str) -> String {
    strip_polite(input, patterns())
}

/// Use the exact same complete-utterance match for barge-in and instant Stop.
/// This check does not depend on a previous command, focus, or the active model.
pub fn is_stop_command(text: &str) -> bool {
    let pats = patterns();
    pats.stop.is_match(&strip_polite(text, pats))
}

/// A missing cursor must not turn an instant click into a planner request.
pub fn is_cursor_click(text: &str) -> bool {
    let pats = patterns();
    pats.click.is_match(&strip_polite(text, pats))
}

/// Returns `true` when `(text, cmd)` is an unambiguous standalone instant command
/// that is safe to dispatch immediately at the 260 ms `ShortcutPauseReached` pause.
///
/// Allows scrolls, tab navigation, app launches/switches, media/volume controls,
/// window snaps, undo/redo/copy/paste/cut/select-all/save/find, zoom, refresh, and
/// back/forward, while rejecting bare or potentially incomplete phrases such as
/// `"click"`, `"double click"`, `"right click"`, `"type ..."`, `"press ..."`, or
/// `"search"` where the speaker may continue with a target or payload.
pub fn is_fast_shortcut_safe(text: &str, cmd: &ActionCommand) -> bool {
    let raw = text.trim();
    if raw.is_empty() {
        return false;
    }
    let pats = patterns();
    let clean = strip_polite(raw, pats);
    if clean.is_empty() {
        return false;
    }
    let lower = clean.to_ascii_lowercase();
    let first_word = lower.split_whitespace().next().unwrap_or_default();
    if matches!(
        first_word,
        "click" | "double" | "right" | "type" | "press" | "hit" | "hotkey" | "search"
    ) || lower.starts_with("double-click")
        || lower.starts_with("right-click")
    {
        return false;
    }

    match cmd {
        ActionCommand::Scroll { .. }
        | ActionCommand::WindowSnap { .. }
        | ActionCommand::MediaKey { .. }
        | ActionCommand::ToggleMute
        | ActionCommand::LaunchApp { .. }
        | ActionCommand::OpenUrl { .. }
        | ActionCommand::FocusWindow { .. }
        | ActionCommand::Done { .. } => true,
        ActionCommand::Press { combo } => {
            let norm = combo.to_ascii_lowercase();
            matches!(
                norm.as_str(),
                "ctrl+tab"
                    | "ctrl+shift+tab"
                    | "ctrl+t"
                    | "ctrl+w"
                    | "ctrl+shift+t"
                    | "ctrl+1"
                    | "ctrl+2"
                    | "ctrl+3"
                    | "ctrl+4"
                    | "ctrl+5"
                    | "ctrl+6"
                    | "ctrl+7"
                    | "ctrl+8"
                    | "ctrl+9"
                    | "pageup"
                    | "pagedown"
                    | "alt+tab"
                    | "ctrl+z"
                    | "ctrl+y"
                    | "ctrl+c"
                    | "ctrl+v"
                    | "ctrl+x"
                    | "ctrl+a"
                    | "ctrl+s"
                    | "ctrl+f"
                    | "ctrl+r"
                    | "ctrl+shift+r"
                    | "ctrl+l"
                    | "alt+left"
                    | "alt+right"
                    | "ctrl+equal"
                    | "ctrl+="
                    | "ctrl+minus"
                    | "ctrl+-"
                    | "ctrl+0"
                    | "volume_up"
                    | "volume_down"
                    | "volume_mute"
            )
        }
        // Never fast-dispatch clicks, typing, or other non-shortcut actions at 260 ms.
        _ => false,
    }
}

/// Precompiled `<10 µs` zero-LLM fast-path grammar (`instant.match`).
///
/// Covers multilingual `scroll`, `tab`, `zoom`, `press`, `type`, `open`, `click`,
/// `undo`/`redo`, `stop`, and `again` without invoking any LLM or screenshot.
pub fn match_instant(text: &str, ctx: &InstantContext) -> Option<ActionCommand> {
    let raw = text.trim();
    if raw.is_empty() {
        return None;
    }

    let pats = patterns();
    let clean = strip_polite(raw, pats);
    if clean.is_empty() {
        return None;
    }

    if pats.stop.is_match(&clean) {
        return Some(ActionCommand::Done {
            summary: "Stopped.".into(),
        });
    }

    if pats.undo.is_match(&clean) {
        return Some(ActionCommand::Press {
            combo: "ctrl+z".into(),
        });
    }

    if pats.redo.is_match(&clean) {
        return Some(ActionCommand::Press {
            combo: "ctrl+y".into(),
        });
    }

    let mut caps = pats.scroll.create_captures();
    pats.scroll.captures(&clean, &mut caps);
    if caps.is_match() {
        let dir = caps
            .get_group(1)
            .map(|sp| clean[sp.range()].to_ascii_lowercase())?;
        let notches = caps
            .get_group(2)
            .and_then(|sp| clean[sp.range()].parse::<i32>().ok())
            .unwrap_or(DEFAULT_NOTCHES)
            .clamp(1, MAX_NOTCHES);
        let sign = match dir.as_str() {
            "up" | "arriba" | "haut" | "hoch" => 1,
            _ => -1,
        };
        return Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: sign * notches * NOTCH_DELTA,
        });
    }

    let mut caps = pats.page_scroll.create_captures();
    pats.page_scroll.captures(&clean, &mut caps);
    if caps.is_match() {
        let dir = caps
            .get_group(1)
            .map(|sp| clean[sp.range()].to_ascii_lowercase())?;
        let pages_x2 = if caps.get_group(2).is_some() {
            1
        } else if let Some(sp) = caps.get_group(3) {
            match clean[sp.range()].to_ascii_lowercase().as_str() {
                "a" | "one" => 2,
                "two" => 4,
                "three" => 6,
                "four" => 8,
                "five" => 10,
                n => n.parse::<i32>().ok().unwrap_or(1).clamp(1, 10) * 2,
            }
        } else {
            2
        };
        let sign = if dir == "up" { 1 } else { -1 };
        // Approximate 1 page as 6 notches * 120 = 720 wheel units (half = 360).
        return Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: sign * pages_x2 * 3 * NOTCH_DELTA,
        });
    }

    let mut caps = pats.page_key.create_captures();
    pats.page_key.captures(&clean, &mut caps);
    if caps.is_match() {
        let dir = caps
            .get_group(1)
            .map(|sp| clean[sp.range()].to_ascii_lowercase())?;
        return Some(ActionCommand::Press {
            combo: if dir == "up" {
                "pageup".into()
            } else {
                "pagedown".into()
            },
        });
    }

    if pats.another_page.is_match(&clean) {
        if let Some((ts, dx, dy)) = ctx.last_scroll
            && (ctx.now_secs - ts) <= REPEAT_WINDOW_SECS
        {
            return Some(ActionCommand::Scroll {
                x: None,
                y: None,
                dx,
                dy,
            });
        }
        return Some(ActionCommand::Press {
            combo: "pagedown".into(),
        });
    }

    let mut caps = pats.again.create_captures();
    pats.again.captures(&clean, &mut caps);
    if caps.is_match()
        && let Some((ts, dx, dy)) = ctx.last_scroll
        && (ctx.now_secs - ts) <= REPEAT_WINDOW_SECS
    {
        let scale = if caps.get_group(2).is_some() {
            0.5
        } else {
            1.0
        };
        return Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: ((dx as f64) * scale).round() as i32,
            dy: ((dy as f64) * scale).round() as i32,
        });
    }

    let mut caps = pats.tab_nav.create_captures();
    pats.tab_nav.captures(&clean, &mut caps);
    if caps.is_match() {
        let combo = if caps.get_group(1).is_some() {
            "ctrl+shift+t"
        } else if let Some(sp) = caps.get_group(2) {
            match clean[sp.range()].to_ascii_lowercase().as_str() {
                "next" => "ctrl+tab",
                "previous" | "prev" => "ctrl+shift+tab",
                "new" => "ctrl+t",
                "close" => "ctrl+w",
                _ => "ctrl+tab",
            }
        } else if clean.to_ascii_lowercase().contains("pesta")
            || clean.to_ascii_lowercase().contains("onglet")
        {
            "ctrl+t"
        } else {
            "ctrl+tab"
        };
        return Some(ActionCommand::Press {
            combo: combo.into(),
        });
    }

    let mut caps = pats.tab_num.create_captures();
    pats.tab_num.captures(&clean, &mut caps);
    if caps.is_match() {
        let n = &clean[caps.get_group(1)?.range()];
        return Some(ActionCommand::Press {
            combo: format!("ctrl+{n}"),
        });
    }

    let mut caps = pats.window_cmd.create_captures();
    pats.window_cmd.captures(&clean, &mut caps);
    if caps.is_match() {
        if let Some(sp) = caps.get_group(1) {
            let direction = if clean[sp.range()].eq_ignore_ascii_case("minimize") {
                SnapDirection::Minimize
            } else {
                SnapDirection::Maximize
            };
            return Some(ActionCommand::WindowSnap { direction });
        }
        if caps.get_group(2).is_some() {
            return Some(ActionCommand::Press {
                combo: "alt+tab".into(),
            });
        }
        if let Some(sp) = caps.get_group(3) {
            let direction = if clean[sp.range()].eq_ignore_ascii_case("left") {
                SnapDirection::Left
            } else {
                SnapDirection::Right
            };
            return Some(ActionCommand::WindowSnap { direction });
        }
    }

    let mut caps = pats.zoom.create_captures();
    pats.zoom.captures(&clean, &mut caps);
    if caps.is_match() {
        let lower = clean.to_ascii_lowercase();
        let combo = if let Some(sp) = caps.get_group(1) {
            match clean[sp.range()].to_ascii_lowercase().as_str() {
                "in" => "ctrl+equal",
                "out" => "ctrl+minus",
                _ => "ctrl+0",
            }
        } else if lower.contains("reset") {
            "ctrl+0"
        } else if lower.contains("acercar") || lower.contains("heranzoomen") {
            "ctrl+equal"
        } else {
            "ctrl+minus"
        };
        return Some(ActionCommand::Press {
            combo: combo.into(),
        });
    }

    if let Some((verb, rest)) = clean.split_once(char::is_whitespace)
        && (verb.eq_ignore_ascii_case("type") || verb.eq_ignore_ascii_case("click"))
        && crate::parser::looks_like_element(rest)
    {
        return crate::parser::parse_action_line(&clean)
            .ok()
            .filter(|action| {
                matches!(
                    action,
                    ActionCommand::TypeElement { .. } | ActionCommand::ClickElement { .. }
                )
            });
    }

    let mut caps = pats.click.create_captures();
    pats.click.captures(&clean, &mut caps);
    if caps.is_match() {
        let (x, y) = ctx.cursor_pos.filter(|pos| *pos != (0, 0))?;
        return match caps
            .get_group(1)
            .map(|sp| clean[sp.range()].to_ascii_lowercase())
            .as_deref()
        {
            Some("double") => Some(ActionCommand::DoubleClick { x, y }),
            Some("right") => Some(ActionCommand::RightClick { x, y }),
            _ => Some(ActionCommand::Click {
                x,
                y,
                button: MouseButton::Left,
                count: 1,
            }),
        };
    }

    let mut caps = pats.press_chord.create_captures();
    pats.press_chord.captures(&clean, &mut caps);
    if caps.is_match() {
        let raw_combo = &clean[caps.get_group(1)?.range()];
        let combo = if raw_combo.contains('+') {
            raw_combo.to_owned()
        } else {
            raw_combo.split_whitespace().collect::<Vec<_>>().join("+")
        };
        if let Ok(norm) = crate::parser::normalize_combo(&combo) {
            return Some(ActionCommand::Press { combo: norm });
        }
    }

    let mut caps = pats.type_cmd.create_captures();
    pats.type_cmd.captures(&clean, &mut caps);
    if caps.is_match() {
        let body = clean[caps.get_group(1)?.range()].trim();
        let lower = body.to_ascii_lowercase();
        if !lower.starts_with("a ") && !lower.starts_with("an ") && !lower.starts_with("the ") {
            return crate::parser::parse_action_line(&clean).ok();
        }
    }

    let mut caps = pats.shortcut.create_captures();
    pats.shortcut.captures(&clean, &mut caps);
    if caps.is_match() {
        let lower = clean.to_ascii_lowercase();
        let words: Vec<&str> = lower.split_whitespace().collect();
        if matches!(words.as_slice(), ["find"] | ["find", "text"] | ["search"]) {
            return Some(ActionCommand::Press {
                combo: "Ctrl+F".into(),
            });
        }
        if words.first() == Some(&"find") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+f".into(),
            });
        }
        if words.contains(&"back") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "alt+left".into(),
            });
        }
        if words.contains(&"forward") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "alt+right".into(),
            });
        }
        if words.first() == Some(&"hard") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+shift+r".into(),
            });
        }
        if matches!(words.first(), Some(&"reload" | &"refresh")) {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+r".into(),
            });
        }
        if words.contains(&"address") {
            return (is_browser(ctx.active_app.as_deref())
                || is_explorer(ctx.active_app.as_deref()))
            .then(|| ActionCommand::Press {
                combo: "ctrl+l".into(),
            });
        }
        if words.first() == Some(&"copy") {
            return Some(ActionCommand::Press {
                combo: "ctrl+c".into(),
            });
        }
        if words.first() == Some(&"paste") {
            return Some(ActionCommand::Press {
                combo: "ctrl+v".into(),
            });
        }
        if words.first() == Some(&"cut") {
            return Some(ActionCommand::Press {
                combo: "ctrl+x".into(),
            });
        }
        if matches!(words.as_slice(), ["select", "all"]) {
            return Some(ActionCommand::Press {
                combo: "ctrl+a".into(),
            });
        }
        if words.first() == Some(&"save") {
            return Some(ActionCommand::Press {
                combo: "ctrl+s".into(),
            });
        }
        if words.first() == Some(&"mute") {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Mute,
            });
        }
        if words.first() == Some(&"unmute") {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Unmute,
            });
        }
        if words.contains(&"volume") {
            let combo = if words
                .iter()
                .any(|w| matches!(*w, "up" | "increase" | "raise"))
            {
                "volume_up"
            } else {
                "volume_down"
            };
            return Some(ActionCommand::Press {
                combo: combo.into(),
            });
        }
        if matches!(
            words.as_slice(),
            ["play"] | ["pause"] | ["play", "pause"] | ["play-pause"] | ["play/pause"]
        ) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::PlayPause,
            });
        }
        if matches!(words.as_slice(), ["next", "track" | "song"]) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Next,
            });
        }
        if matches!(words.as_slice(), ["previous" | "prev", "track" | "song"]) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Prev,
            });
        }
    }

    let mut caps = pats.open_cmd.create_captures();
    pats.open_cmd.captures(&clean, &mut caps);
    if caps.is_match() {
        let raw_target = clean[caps.get_group(1)?.range()].trim();
        let target =
            strip_suffix_ascii_ci(strip_suffix_ascii_ci(raw_target, " app"), " folder").trim();
        let lower = target
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect::<Vec<_>>()
            .join(" ");
        let disallowed = ["tab", "window", "it", "this", "that"];
        if crate::parser::single_launch_target(target)
            && !target
                .split_whitespace()
                .any(|w| disallowed.contains(&w.to_ascii_lowercase().as_str()))
        {
            if clean
                .split_whitespace()
                .next()?
                .eq_ignore_ascii_case("switch")
            {
                return Some(ActionCommand::FocusWindow {
                    title: target.into(),
                });
            }
            return match lower.as_str() {
                "youtube" => Some(ActionCommand::OpenUrl {
                    url: "https://www.youtube.com".into(),
                }),
                "gmail" | "mail" => Some(ActionCommand::OpenUrl {
                    url: "https://mail.google.com".into(),
                }),
                "github" => Some(ActionCommand::OpenUrl {
                    url: "https://github.com".into(),
                }),
                _ => {
                    let launch_target = canonical_launch_target(&lower)
                        .map(str::to_owned)
                        .unwrap_or_else(|| target.to_string());
                    Some(ActionCommand::LaunchApp {
                        target: launch_target,
                    })
                }
            };
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_never_turns_a_sentence_into_a_stop() {
        let ctx = InstantContext::default();
        for s in [
            "Stop.",
            "stop!",
            "cancel?",
            " ‘Stop;’ ",
            "\"STOP.\"",
            "“Please stop, please!”",
            "«Stop…»",
            "Hey SkyStrike, quiet.",
            "wait!",
        ] {
            assert!(is_stop_command(s), "{s}");
            assert_eq!(
                match_instant(s, &ctx),
                Some(ActionCommand::Done {
                    summary: "Stopped.".into()
                }),
                "{s}"
            );
        }
        for s in [
            "Stop sending emails to Bob",
            "Stop. Keep typing",
            "cancel my meeting?",
            "please stop by",
        ] {
            assert!(!is_stop_command(s), "{s}");
            assert_eq!(match_instant(s, &ctx), None, "{s}");
        }
        for s in ["wait 1000", "please type 'Stop.'"] {
            assert!(!is_stop_command(s), "{s}");
            assert!(
                !matches!(match_instant(s, &ctx), Some(ActionCommand::Done { .. })),
                "{s}"
            );
        }
        assert!(matches!(
            match_instant("Scroll down.", &ctx),
            Some(ActionCommand::Scroll { dy: -360, .. })
        ));
        assert_eq!(
            match_instant("type \"Stop!\"", &ctx),
            Some(ActionCommand::Type {
                text: "Stop!".into()
            })
        );
    }

    #[test]
    fn matches_multilingual_shortcuts_and_repeat_window() {
        warmup_instant_grammar();
        let mut ctx = InstantContext {
            active_app: Some("msedge.exe".into()),
            last_scroll: Some((10.0, 0, -360)),
            now_secs: 15.0,
            cursor_pos: None,
        };

        assert_eq!(
            match_instant("please scroll down 2", &ctx),
            Some(ActionCommand::Scroll {
                x: None,
                y: None,
                dx: 0,
                dy: -240
            })
        );
        assert_eq!(
            match_instant("a little more", &ctx),
            Some(ActionCommand::Scroll {
                x: None,
                y: None,
                dx: 0,
                dy: -180
            })
        );
        ctx.now_secs = 30.0;
        assert_eq!(match_instant("again", &ctx), None);

        assert_eq!(
            match_instant("nueva pestaña", &ctx),
            Some(ActionCommand::Press {
                combo: "ctrl+t".into()
            })
        );
        assert_eq!(
            match_instant("zoom in", &ctx),
            Some(ActionCommand::Press {
                combo: "ctrl+equal".into()
            })
        );
        assert_eq!(
            match_instant("click #4", &ctx),
            Some(ActionCommand::ClickElement { id: 4 })
        );
        assert_eq!(
            match_instant("停止", &ctx),
            Some(ActionCommand::Done {
                summary: "Stopped.".into()
            })
        );
        assert_eq!(
            match_instant("deshacer", &ctx),
            Some(ActionCommand::Press {
                combo: "ctrl+z".into()
            })
        );
        assert_eq!(
            match_instant("open Notepad", &ctx),
            Some(ActionCommand::LaunchApp {
                target: "Notepad".into()
            })
        );
        // Browser-only shortcut is suppressed outside browsers.
        ctx.active_app = Some("notepad.exe".into());
        assert_eq!(match_instant("reload page", &ctx), None);
    }

    #[test]
    fn skips_tasky_phrases_for_llm_planner() {
        let ctx = InstantContext::default();
        assert_eq!(
            match_instant("open settings and enable dark mode", &ctx),
            None
        );
        assert_eq!(match_instant("type a reply to Anna", &ctx), None);
        assert_eq!(match_instant("what is on my screen?", &ctx), None);
    }

    #[test]
    fn cursor_clicks_and_targeted_dictation_do_not_guess() {
        let mut ctx = InstantContext::default();
        for pos in [None, Some((0, 0))] {
            ctx.cursor_pos = pos;
            for click in ["click here", "right click", "double click there"] {
                assert_eq!(match_instant(click, &ctx), None);
            }
        }
        ctx.cursor_pos = Some((-45, 230));
        assert!(matches!(
            match_instant("click here", &ctx),
            Some(ActionCommand::Click { x: -45, y: 230, .. })
        ));
        assert_eq!(
            match_instant("type #7 hello", &ctx),
            Some(ActionCommand::TypeElement {
                id: 7,
                text: "hello".into()
            })
        );
        assert_eq!(
            match_instant("please click #123", &ctx),
            Some(ActionCommand::ClickElement { id: 123 })
        );
        assert_eq!(match_instant("type #0 hi", &ctx), None);
        for invalid in [
            "type #-1 hello",
            "type # 7 hello",
            "type #7",
            "type #7x hello",
        ] {
            assert_eq!(match_instant(invalid, &ctx), None);
        }
        assert_eq!(
            match_instant(&format!("type {}", "x".repeat(2001)), &ctx),
            None
        );
        assert!(matches!(
            match_instant("type {ENTER}", &ctx),
            Some(ActionCommand::Press { .. })
        ));
    }

    #[test]
    fn find_is_a_desktop_shortcut_and_switch_and_mute_are_explicit() {
        for app in [None, Some("notepad.exe"), Some("chrome.exe")] {
            let ctx = InstantContext {
                active_app: app.map(str::to_owned),
                ..Default::default()
            };
            for phrase in ["find", "Find text.", "search"] {
                assert_eq!(
                    match_instant(phrase, &ctx),
                    Some(ActionCommand::Press {
                        combo: "Ctrl+F".into()
                    })
                );
            }
            assert_eq!(
                match_instant("switch to Notepad", &ctx),
                Some(ActionCommand::FocusWindow {
                    title: "Notepad".into()
                })
            );
            assert_eq!(
                match_instant("open Notepad", &ctx),
                Some(ActionCommand::LaunchApp {
                    target: "Notepad".into()
                })
            );
            for (phrase, action) in [
                ("mute", crate::MediaAction::Mute),
                ("unmute", crate::MediaAction::Unmute),
            ] {
                assert_eq!(
                    match_instant(phrase, &ctx),
                    Some(ActionCommand::MediaKey { action })
                );
            }
        }
    }

    #[test]
    fn matches_direct_app_launch_fast_paths_cleanly() {
        let ctx = InstantContext::default();
        for (phrase, expected_target) in [
            ("open google chrome", "chrome"),
            ("Please open Google Chrome.", "chrome"),
            ("open chrome", "chrome"),
            ("launch chrome", "chrome"),
            ("open up chrome", "chrome"),
            ("open discord", "discord:"),
            ("open Discord App", "discord:"),
            ("open notepad", "notepad"),
            ("open Notepad", "Notepad"),
            ("open spotify", "spotify:"),
            ("open file explorer", "explorer"),
            ("open explorer", "explorer"),
            ("open terminal", "wt"),
            ("open windows terminal", "wt"),
            ("open calculator", "calc"),
            ("open settings", "ms-settings:"),
            ("open edge", "msedge"),
            ("open microsoft edge", "msedge"),
            ("open firefox", "firefox"),
            ("open steam", "steam:"),
            ("open vscode", "code"),
            ("open vs code", "code"),
            ("open visual studio code", "code"),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::LaunchApp {
                    target: expected_target.into()
                }),
                "{phrase}"
            );
        }
        // Window focus preserves spoken title rather than rewriting to URI schemes.
        assert_eq!(
            match_instant("switch to Discord", &ctx),
            Some(ActionCommand::FocusWindow {
                title: "Discord".into()
            })
        );
    }

    #[test]
    fn matches_browser_window_and_media_shortcuts() {
        let chrome_ctx = InstantContext {
            active_app: Some("chrome.exe".into()),
            ..Default::default()
        };
        let explorer_ctx = InstantContext {
            active_app: Some("explorer.exe".into()),
            ..Default::default()
        };
        let notepad_ctx = InstantContext {
            active_app: Some("notepad.exe".into()),
            ..Default::default()
        };
        let default_ctx = InstantContext::default();

        for phrase in [
            "reopen closed tab",
            "reopen the closed tab",
            "reopen last closed tab",
            "reopen tab",
        ] {
            assert_eq!(
                match_instant(phrase, &default_ctx),
                Some(ActionCommand::Press {
                    combo: "ctrl+shift+t".into()
                }),
                "{phrase}"
            );
        }

        for phrase in ["hard refresh", "hard refresh page", "hard reload"] {
            assert_eq!(
                match_instant(phrase, &chrome_ctx),
                Some(ActionCommand::Press {
                    combo: "ctrl+shift+r".into()
                }),
                "{phrase}"
            );
            assert_eq!(match_instant(phrase, &notepad_ctx), None, "{phrase}");
            assert_eq!(match_instant(phrase, &default_ctx), None, "{phrase}");
        }

        for phrase in ["focus address bar", "focus the address bar", "address bar"] {
            assert_eq!(
                match_instant(phrase, &chrome_ctx),
                Some(ActionCommand::Press {
                    combo: "ctrl+l".into()
                }),
                "{phrase}"
            );
            assert_eq!(
                match_instant(phrase, &explorer_ctx),
                Some(ActionCommand::Press {
                    combo: "ctrl+l".into()
                }),
                "{phrase}"
            );
            assert_eq!(match_instant(phrase, &notepad_ctx), None, "{phrase}");
            assert_eq!(match_instant(phrase, &default_ctx), None, "{phrase}");
        }

        for (phrase, expected) in [
            (
                "minimize window",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Minimize,
                },
            ),
            (
                "minimize the window",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Minimize,
                },
            ),
            (
                "maximize window",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Maximize,
                },
            ),
            (
                "maximize this window",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Maximize,
                },
            ),
            (
                "snap window left",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Left,
                },
            ),
            (
                "snap window right",
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Right,
                },
            ),
            (
                "switch window",
                ActionCommand::Press {
                    combo: "alt+tab".into(),
                },
            ),
            (
                "switch windows",
                ActionCommand::Press {
                    combo: "alt+tab".into(),
                },
            ),
            (
                "mute volume",
                ActionCommand::MediaKey {
                    action: MediaAction::Mute,
                },
            ),
            (
                "mute",
                ActionCommand::MediaKey {
                    action: MediaAction::Mute,
                },
            ),
            (
                "unmute",
                ActionCommand::MediaKey {
                    action: MediaAction::Unmute,
                },
            ),
            (
                "unmute volume",
                ActionCommand::MediaKey {
                    action: MediaAction::Unmute,
                },
            ),
            (
                "volume up",
                ActionCommand::Press {
                    combo: "volume_up".into(),
                },
            ),
            (
                "turn up the volume",
                ActionCommand::Press {
                    combo: "volume_up".into(),
                },
            ),
            (
                "raise volume",
                ActionCommand::Press {
                    combo: "volume_up".into(),
                },
            ),
            (
                "volume down",
                ActionCommand::Press {
                    combo: "volume_down".into(),
                },
            ),
            (
                "turn volume down",
                ActionCommand::Press {
                    combo: "volume_down".into(),
                },
            ),
            (
                "lower the volume",
                ActionCommand::Press {
                    combo: "volume_down".into(),
                },
            ),
        ] {
            assert_eq!(
                match_instant(phrase, &default_ctx),
                Some(expected),
                "{phrase}"
            );
        }
    }

    #[test]
    fn never_hijacks_compound_or_multi_step_commands() {
        let chrome_ctx = InstantContext {
            active_app: Some("chrome.exe".into()),
            ..Default::default()
        };
        for phrase in [
            "open chrome and search for path of exile builds",
            "open google chrome and go to youtube",
            "open discord then message blue",
            "open notepad to write a note",
            "open spotify for focus music",
            "open discord on second monitor",
            "open chrome search rust docs",
            "open discord message blue",
            "message blue on discord",
            "search for path of exile builds",
            "can you start the SkyStrike app?",
            "reopen closed tab and scroll down",
            "hard refresh then click login",
            "focus address bar and type github",
            "minimize window and open spotify",
            "maximize window on monitor two",
            "switch window to discord",
            "mute volume and pause spotify",
            "volume up for spotify",
            "volume down on discord",
            "launch chrome and open settings",
            "copy and paste",
            "copy to clipboard",
            "paste on discord",
            "cut and paste",
            "undo then redo",
            "redo for me",
            "select all and delete",
            "save file to desktop",
            "save for later",
            "find message from blue",
            "find with regex",
            "zoom in on the chart",
            "zoom out and scroll down",
            "reset zoom on chrome",
            "play music on spotify",
            "play and pause",
            "pause for a second",
            "pause video on youtube",
            "next track on spotify",
            "next song with bass",
            "previous track then pause",
            "previous song for me",
        ] {
            assert_eq!(match_instant(phrase, &chrome_ctx), None, "{phrase}");
        }
    }

    #[test]
    fn matches_standalone_editing_zoom_and_media_playback_shortcuts() {
        let ctx = InstantContext::default();
        for (phrase, expected) in [
            (
                "copy",
                ActionCommand::Press {
                    combo: "ctrl+c".into(),
                },
            ),
            (
                "paste",
                ActionCommand::Press {
                    combo: "ctrl+v".into(),
                },
            ),
            (
                "cut",
                ActionCommand::Press {
                    combo: "ctrl+x".into(),
                },
            ),
            (
                "undo",
                ActionCommand::Press {
                    combo: "ctrl+z".into(),
                },
            ),
            (
                "redo",
                ActionCommand::Press {
                    combo: "ctrl+y".into(),
                },
            ),
            (
                "select all",
                ActionCommand::Press {
                    combo: "ctrl+a".into(),
                },
            ),
            (
                "save",
                ActionCommand::Press {
                    combo: "ctrl+s".into(),
                },
            ),
            (
                "save file",
                ActionCommand::Press {
                    combo: "ctrl+s".into(),
                },
            ),
            (
                "find",
                ActionCommand::Press {
                    combo: "Ctrl+F".into(),
                },
            ),
            (
                "zoom in",
                ActionCommand::Press {
                    combo: "ctrl+equal".into(),
                },
            ),
            (
                "zoom out",
                ActionCommand::Press {
                    combo: "ctrl+minus".into(),
                },
            ),
            (
                "reset zoom",
                ActionCommand::Press {
                    combo: "ctrl+0".into(),
                },
            ),
            (
                "zoom reset",
                ActionCommand::Press {
                    combo: "ctrl+0".into(),
                },
            ),
            (
                "play",
                ActionCommand::MediaKey {
                    action: MediaAction::PlayPause,
                },
            ),
            (
                "pause",
                ActionCommand::MediaKey {
                    action: MediaAction::PlayPause,
                },
            ),
            (
                "play pause",
                ActionCommand::MediaKey {
                    action: MediaAction::PlayPause,
                },
            ),
            (
                "next track",
                ActionCommand::MediaKey {
                    action: MediaAction::Next,
                },
            ),
            (
                "next song",
                ActionCommand::MediaKey {
                    action: MediaAction::Next,
                },
            ),
            (
                "previous track",
                ActionCommand::MediaKey {
                    action: MediaAction::Prev,
                },
            ),
            (
                "previous song",
                ActionCommand::MediaKey {
                    action: MediaAction::Prev,
                },
            ),
            (
                "prev track",
                ActionCommand::MediaKey {
                    action: MediaAction::Prev,
                },
            ),
            (
                "prev song",
                ActionCommand::MediaKey {
                    action: MediaAction::Prev,
                },
            ),
        ] {
            assert_eq!(match_instant(phrase, &ctx), Some(expected), "{phrase}");
        }
    }

    #[test]
    fn fast_shortcut_safety_allows_unambiguous_and_blocks_incomplete_verbs() {
        let chrome_ctx = InstantContext {
            active_app: Some("chrome.exe".into()),
            cursor_pos: Some((500, 500)),
            ..Default::default()
        };

        for safe_phrase in [
            "open google chrome",
            "Please open Discord.",
            "scroll down",
            "scroll up 2",
            "next tab",
            "previous tab",
            "new tab",
            "close tab",
            "reopen closed tab",
            "tab 2",
            "undo",
            "redo",
            "copy",
            "paste",
            "cut",
            "select all",
            "save",
            "save file",
            "find",
            "refresh",
            "hard refresh",
            "go back",
            "go forward",
            "zoom in",
            "zoom out",
            "reset zoom",
            "play",
            "pause",
            "play pause",
            "next track",
            "next song",
            "previous track",
            "previous song",
            "mute",
            "unmute",
            "volume up",
            "volume down",
            "snap window left",
            "minimize window",
            "maximize window",
            "switch windows",
            "switch to Discord",
            "stop",
        ] {
            let cmd = match_instant(safe_phrase, &chrome_ctx)
                .unwrap_or_else(|| panic!("expected instant match for {safe_phrase}"));
            assert!(
                is_fast_shortcut_safe(safe_phrase, &cmd),
                "expected fast-shortcut-safe: {safe_phrase} -> {cmd:?}"
            );
        }

        for deferred_phrase in [
            "click",
            "Please click.",
            "click here",
            "double click",
            "right click",
            "click #4",
            "type hello",
            "type {ENTER}",
            "press enter",
            "press ctrl+c",
            "hit ctrl+v",
            "hotkey ctrl+s",
            "search",
        ] {
            let cmd = match_instant(deferred_phrase, &chrome_ctx)
                .unwrap_or_else(|| panic!("expected instant match for {deferred_phrase}"));
            assert!(
                !is_fast_shortcut_safe(deferred_phrase, &cmd),
                "expected deferred (not fast-shortcut-safe): {deferred_phrase} -> {cmd:?}"
            );
        }

        // Empty text and non-shortcut commands always fail closed.
        assert!(!is_fast_shortcut_safe(
            "",
            &ActionCommand::LaunchApp {
                target: "chrome".into()
            }
        ));
        assert!(!is_fast_shortcut_safe(
            "close window",
            &ActionCommand::CloseWindow {
                title: "Chrome".into()
            }
        ));
    }
}
