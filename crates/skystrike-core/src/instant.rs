use std::sync::OnceLock;

use regex_automata::{meta::Regex, util::captures::Captures};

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
    scroll_edge: Regex,
    page_scroll: Regex,
    page_key: Regex,
    another_page: Regex,
    again: Regex,
    tab_nav: Regex,
    tab_num: Regex,
    window_cmd: Regex,
    monitor_cmd: Regex,
    volume_pct: Regex,
    zoom: Regex,
    click: Regex,
    press_chord: Regex,
    type_cmd: Regex,
    search_web_cmd: Regex,
    open_cmd: Regex,
    close_app_cmd: Regex,
    stop: Regex,
    abandon_tail: Regex,
    pivot_prefix: Regex,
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
                r"(?i)^(?:hey\s+sky[\s-]?strike[,.!?:\s]+|sky[\s-]?strike[,.!?:\s]+|hey[,\s]+|hi[,\s]+|yo[,\s]+|okay[,\s]+|ok[,\s]+|alright[,\s]+|please[,\s]+|can\s+you\s+|could\s+you\s+|would\s+you\s+|will\s+you\s+|go\s+ahead\s+and\s+|just\s+)+",
            ),
            polite_suffix: rx(
                r"(?i)(?:[,\s]+(?:please|for\s+me|right\s+now|now|real\s+quick|quickly|thanks|thank\s+you|buddy))+[.!?]*$",
            ),
            scroll: rx(
                r"(?i)^(?:(?:slowly|gently|slightly|quickly|fast|smoothly|smooth|auto)\s+)?(?:(?:keep\s+|start\s+|auto[\s-]+|smooth[\s-]+)?scrolling|(?:auto[\s-]+|smooth[\s-]+)?scroll|desplazar|desplaza|faire\s+défiler|scrollen)\s+(?:way\s+|all\s+the\s+way\s+)?(up|down|left|right|arriba|abajo|haut|bas|hoch|runter)(?:\s+(?:(slowly|slow|gently|smoothly|smooth|continuously)|(slightly|a\s+tiny\s+bit|tiny\s+bit)|(a\s+(?:little(?:\s+bit)?|bit)|more)|(a\s+lot|a\s+bunch|fast|quickly|far|way\s+(?:down|up))|(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?))?(?:\s+(?:on\s+(?:this|the)\s+(?:page|screen|window|tab)|in\s+(?:this|the)\s+(?:window|tab|app|page)|(?:in|on)\s+(?:my\s+|the\s+)?[a-z0-9._-]{2,28}|here))?$",
            ),
            scroll_edge: rx(
                r"^(?:scroll|go|move|jump)(?: (?:the|this) (?:page|screen|list|document))? (?:(?:all the way )?(?:(up|down),? (?:all the way )?)?(?:to (?:the )?)?(?:very )?(top|bottom)(?: of (?:the |this )?(?:page|screen|list|document|website))?|all the way (?:back )?(up|down)|(up|down),? all the way)$",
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
                r"(?i)^(?:(?:open(?:\s+up)?|go\s+to|switch\s+to)\s+)?(?:a\s+|the\s+)?(?:(reopen)(?:\s+(?:the\s+|my\s+)?(?:last\s+)?closed)?|(next|previous|prev|last|new)|(close)(?:\s+(?:this|the|current))?)\s+(?:browser\s+)?tab$|^nueva\s+pesta[nñ]a$|^n[aä]chster\s+tab$|^nouvel\s+onglet$",
            ),
            tab_num: rx(r"(?i)^(?:(?:go|switch)\s+to\s+)?tab\s+([1-9])$"),
            window_cmd: rx(
                r"(?i)^(?:(minimize|maximize)(?:\s+(?:(?:the|this|active|current)\s+window|it|window))?|(switch)\s+windows?|snap(?:\s+(?:the|this))?(?:\s+window)?\s+(left|right))$",
            ),
            monitor_cmd: rx(
                r"(?i)^(?:(?:switch|go|move|look)\s+(?:to|at)\s+)?(?:monitor|display|screen)\s+([1-8]|one|two|three|four)$",
            ),
            volume_pct: rx(
                r"(?i)^(?:set\s+(?:the\s+)?)?(?:turn\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$",
            ),
            zoom: rx(
                r"(?i)^zoom\s+(in|out|reset)(?:\s+(?:a\s+(?:little(?:\s+bit)?|bit)|slightly))?$|^reset\s+zoom$|^actual\s+size$|^acercar$|^alejar$|^heranzoomen$|^herauszoomen$",
            ),
            click: rx(r"(?i)^(?:(double|right)[\s-]+)?click(?:\s+(?:here|there|it|that))?$"),
            press_chord: rx(r"(?i)^(?:press|hit|hotkey)\s+([a-z0-9_+ -]{1,40})$"),
            type_cmd: rx(r#"(?i)^type\s+"?(.+?)"?$"#),
            search_web_cmd: rx(
                r"(?i)^(?:(search\s+youtube\s+for|youtube)|(google|search\s+google\s+for|look\s+up|search\s+the\s+web\s+for))\s+(.+)$",
            ),
            open_cmd: rx(
                r"(?i)^(?:open(?:\s+up)?|launch|pull\s+up|fire\s+up|start\s+up|switch\s+to|focus(?:\s+on)?|bring\s+up|abrir|ouvrir|[oö]ffnen)\s+(?:the\s+|my\s+)?([a-z0-9 ._'&/-]{1,60})$",
            ),
            close_app_cmd: rx(
                r"(?i)^(?:close(?:\s+out(?:\s+of)?)?|exit(?:\s+out(?:\s+of)?)?|quit)\s+(?:the\s+|my\s+)?([a-z0-9 ._'&-]{2,48})$",
            ),
            stop: rx(
                r"(?i)^(?:stop(?:\s+(?:(?:auto[\s-]+)?scrolling|painting|drawing|working|running|doing\s+(?:that|this|it)|that|it|everything|all|now))?|pause(?:\s+(?:auto[\s-]+)?scrolling)|cancel(?:\s+(?:that|this|it|everything|all))?|abort|never\s*mind|forget(?:\s+(?:it|that|this|about\s+it))?|scratch\s+that|drop\s+it|quit\s+(?:that|it|painting|drawing)|(?:i\s+)?don'?t\s+(?:want\s+to\s+[a-z]+(?:\s+[a-z]+){0,3}\s+anymore|do\s+(?:that|this|it)\s+anymore|bother)|halt|wait|freeze|shut\s+up|quiet|that'?s\s+enough|parar|detener|arr[eê]ter|stopp|停止|やめて)$",
            ),
            abandon_tail: rx(
                r"(?i)(?:[,\s]+(?:i\s+)?don'?t\s+(?:want\s+to\s+.*|do\s+(?:that|this|it)\s+anymore|bother.*)|[,\s]+never\s*mind\b.*|[,\s]+forget\s+(?:it|that|this)\b.*|[,\s]+stop\s+(?:painting|drawing|doing\s+(?:that|this|it))\b.*)$",
            ),
            pivot_prefix: rx(
                r"(?i)^(?:stop(?:\s+(?:painting|drawing|doing\s+(?:that|this|it)|that|it|working))?|cancel(?:\s+(?:that|this|it))?|never\s*mind|forget(?:\s+(?:it|that|this|about\s+it))?|scratch\s+that|actually|instead)[,.\s]+(?:and\s+|just\s+|please\s+|can\s+you\s+|could\s+you\s+)?(.+)$",
            ),
            undo: rx(r"(?i)^(?:undo(?:\s+(?:that|it|this|last))?|deshac(?:er|e)|annuler|r[uü]ckg[aä]ngig|元に戻す)$"),
            redo: rx(r"(?i)^(?:redo(?:\s+(?:that|it|this))?|rehacer|r[eé]tablir|wiederherstellen)$"),
            shortcut: rx(
                r"(?i)^(?P<kind>find|find\s+text|search|find\s+(?:on|in)\s+(?:this\s+|the\s+)?page|go\s+back|back|go\s+forward|forward|hard\s+(?:reload|refresh)(?:\s+(?:the\s+)?page)?|reload(?:\s+page)?|refresh(?:\s+(?:the\s+)?page)?|(?:(?:focus|select)\s+)?(?:the\s+)?address\s+bar|copy(?:\s+(?:that|this|it))?|paste(?:\s+(?:it|that|here))?|cut(?:\s+(?:that|this|it))?|select\s+(?:all|everything)|save(?:\s+(?:file|this|it))?|(?:open\s+)?new\s+window|(?:open\s+)?(?:incognito|private\s+window)|(?:open\s+)?(?:browser\s+)?history|(?:open\s+)?downloads|bookmark(?:\s+(?:this|page|this\s+page))?|(?:toggle\s+|exit\s+)?full\s*screen|(?:take\s+(?:a\s+)?)?screenshot|(?:open\s+)?snipping\s+tool|(?:mute|unmute)(?:\s+(?:the\s+)?(?:volume|audio|sound))?|volume\s+(?:up|down)|louder|quieter|turn\s+it\s+(?:up|down)|(?:turn|bump)\s+(?:(?:the\s+)?volume\s+(?:up|down)|(?:up|down)\s+(?:the\s+)?volume)|(?:increase|raise|decrease|lower)\s+(?:the\s+)?volume|play(?:\s+(?:music|video))?|play[\s/-]+pause|pause(?:\s+(?:the\s+)?(?:video|music))?|resume(?:\s+(?:the\s+)?(?:video|music))?|(?:next|skip)\s+(?:track|song|video)|skip|(?:previous|prev|last)\s+(?:track|song)|escape|backspace)$",
            ),
        }
    })
}

/// Ensures the precompiled `regex-automata` DFA/meta engine is initialized up front (`0 ms` runtime jitter).
pub fn warmup_instant_grammar() {
    let _ = patterns();
}

pub fn is_browser_app(name: &str) -> bool {
    is_browser(Some(name))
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
        "google" | "google chrome" | "chrome" | "chrome browser" | "google browser" => {
            Some("chrome")
        }
        "microsoft edge" | "ms edge" | "msedge" | "edge" => Some("msedge"),
        "mozilla firefox" | "firefox" => Some("firefox"),
        "discord" | "dis cord" => Some("discord:"),
        "windows notepad" | "microsoft notepad" | "note pad" => Some("notepad"),
        "microsoft paint"
        | "microsoft windows paint"
        | "windows paint"
        | "ms paint"
        | "m s paint"
        | "micro soft paint"
        | "microsoftpaint" => Some("mspaint"),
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

fn bare_domain_url(lower: &str) -> Option<String> {
    const TLDS: &[&str] = &[".com", ".org", ".net", ".io", ".gg", ".tv", ".ai", ".dev"];
    if lower.contains(char::is_whitespace) || !TLDS.iter().any(|tld| lower.ends_with(tld)) {
        return None;
    }
    let candidate = format!("https://{lower}");
    crate::safety::validate_open_url(&candidate)
        .ok()
        .map(|()| candidate)
}

pub fn encode_query_component(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let trimmed = input.trim();
    let mut out = String::with_capacity(trimmed.len().saturating_mul(2));
    for b in trimmed.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

fn validated_open_url(url: String) -> Option<ActionCommand> {
    crate::safety::validate_open_url(&url)
        .ok()
        .map(|()| ActionCommand::OpenUrl { url })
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
    if s.get(..3).is_some_and(|h| h.eq_ignore_ascii_case("go "))
        && s[3..].split_whitespace().next().is_some_and(|word| {
            matches!(
                word.to_ascii_lowercase().as_str(),
                "scroll" | "click" | "tap"
            )
        })
    {
        s = s[3..].trim_start();
    }
    // Punctuation in a dictation payload is data.
    if pats.type_cmd.is_match(s) {
        return s.to_owned();
    }
    s = trim_command(s);
    if let Some(m) = pats.polite_prefix.find(s) {
        s = trim_command(&s[m.end()..]);
    }
    while let Some(m) = pats.polite_suffix.find(s) {
        s = trim_command(&s[..m.start()]);
    }
    // Strip spoken hesitation fillers ("uh", "um", "umm", "uhh", "er", "hmm") outside dictation
    // payloads so phrases like "Can you scroll down in uh Gmail?" resolve cleanly.
    let mut cleaned = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        let bare = word.trim_matches(|c: char| matches!(c, ',' | '.' | '?' | '!'));
        if matches!(
            bare.to_ascii_lowercase().as_str(),
            "uh" | "uhh" | "um" | "umm" | "er" | "hmm"
        ) {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        cleaned.push_str(word);
    }
    if cleaned.is_empty() {
        s.to_owned()
    } else {
        trim_command(&cleaned).to_owned()
    }
}

pub fn clean_command(input: &str) -> String {
    strip_polite(input, patterns())
}

/// Only the short, unquoted "type in …" voice shortcut is subject to
/// recognizer-added sentence punctuation. Typed and quoted data stay literal.
pub fn spoken_shortcut(raw: &str) -> &str {
    let Some(without_stop) = raw.strip_suffix('.') else {
        return raw;
    };
    let clean = clean_command(without_stop);
    let Some(payload) = clean
        .get(8..)
        .filter(|_| clean[..8].eq_ignore_ascii_case("type in "))
    else {
        return raw;
    };
    if (1..=6).contains(&payload.split_whitespace().count())
        && payload.chars().all(|c| c.is_alphabetic() || c == ' ')
    {
        without_stop
    } else {
        raw
    }
}

/// Use the exact same complete-utterance match for barge-in and instant Stop.
/// This check does not depend on a previous command, focus, or the active model.
pub fn is_stop_command(text: &str) -> bool {
    let pats = patterns();
    stop_utterance(&strip_polite(text, pats), pats)
}

// Spoken interruptions often arrive punctuated or repeated. Match a *whole*
// interruption, never a substring of dictation, a title, or a longer instruction.
fn stop_utterance(clean: &str, pats: &InstantPatterns) -> bool {
    if matches!(
        clean.to_ascii_lowercase().as_str(),
        "stop scrolling down"
            | "stop scrolling up"
            | "stop the scroll"
            | "pause the scroll"
            | "stop the scrolling"
    ) {
        return true;
    }
    if pats.stop.is_match(clean) {
        return true;
    }
    let mut words = clean
        .split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’')
        .filter(|s| !s.is_empty())
        .peekable();
    let mut stopped = false;
    let mut negatives = 0;
    while let Some(word) = words.next() {
        match word.to_ascii_lowercase().as_str() {
            "no" | "nope" => negatives += 1,
            "stop" | "cancel" | "abort" | "halt" | "enough" | "wait" => stopped = true,
            "hey" | "please" | "just" | "now" | "okay" | "ok" | "oh" | "skystrike" | "whoa"
            | "woah" | "actually" | "immediately" => {}
            "sky"
                if words
                    .next_if(|w| w.eq_ignore_ascii_case("strike"))
                    .is_some() => {}
            "it" | "that" | "this" | "everything" | "drawing" | "painting" | "scrolling"
            | "working" | "doing" | "all" | "right" | "there"
                if stopped => {}
            _ => return false,
        }
    }
    stopped || negatives >= 2
}

/// Action to take when a spoken/typed utterance arrives while SkyStrike is busy executing a task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreemptIntent {
    /// Cancel the running task and clear any queued follow-ups without starting a new task.
    StopOnly,
    /// Immediately abort the running task, discard stale queued tasks, and execute the replacement
    /// command right now (e.g. `"close out of paint i don't want to paint anymore"` -> `"close out of paint"`).
    PreemptAndRun(String),
}

fn canonical_close_window_title(raw_target: &str) -> Option<String> {
    let target =
        strip_suffix_ascii_ci(strip_suffix_ascii_ci(raw_target.trim(), " app"), " window").trim();
    if target.is_empty() {
        return None;
    }
    let lower = target
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ");
    let disallowed = ["tab", "window", "it", "this", "that"];
    if !crate::parser::single_launch_target(target)
        || target
            .split_whitespace()
            .any(|w| disallowed.contains(&w.to_ascii_lowercase().as_str()))
    {
        return None;
    }
    let mapped = match lower.as_str() {
        "paint" | "ms paint" | "microsoft paint" | "mspaint" => "Paint",
        "chrome" | "google chrome" | "google" => "Chrome",
        "edge" | "microsoft edge" | "msedge" => "Edge",
        "firefox" | "mozilla firefox" => "Firefox",
        "blender" => "Blender",
        "discord" | "dis cord" => "Discord",
        "notepad" | "windows notepad" => "Notepad",
        "spotify" => "Spotify",
        "steam" => "Steam",
        "vscode" | "vs code" | "visual studio code" => "Visual Studio Code",
        _ => target,
    };
    Some(mapped.to_owned())
}

/// Detects whether an incoming utterance while SkyStrike is busy should immediately cancel/preempt
/// the active task instead of waiting behind it in the FIFO queue.
pub fn detect_busy_preemption(text: &str, active_app: Option<&str>) -> Option<PreemptIntent> {
    let pats = patterns();
    let clean = strip_polite(text, pats);
    if clean.is_empty() {
        return None;
    }
    if stop_utterance(&clean, pats) {
        return Some(PreemptIntent::StopOnly);
    }
    // 1. Trailing abandonment clause (e.g. "close out of paint i don't want to paint anymore").
    if let Some(m) = pats.abandon_tail.find(&clean) {
        let head = clean[..m.start()]
            .trim()
            .trim_end_matches([',', '.', ';', '!', '?'])
            .trim();
        if head.is_empty() || stop_utterance(head, pats) {
            return Some(PreemptIntent::StopOnly);
        }
        return Some(PreemptIntent::PreemptAndRun(head.to_owned()));
    }
    // 2. Leading cancellation/pivot preamble (e.g. "stop painting and open chrome",
    //    "never mind, close paint", "cancel that, search weather").
    if let Some(caps) = try_captures(&pats.pivot_prefix, &clean) {
        let rest = clean[caps.get_group(1)?.range()].trim();
        if rest.is_empty() || pats.stop.is_match(rest) {
            return Some(PreemptIntent::StopOnly);
        }
        return Some(PreemptIntent::PreemptAndRun(rest.to_owned()));
    }
    // 3. Direct request to close/exit an app while busy (especially the app being driven, e.g.
    //    "close out of paint" while SkyStrike is mid-drawing in Paint).
    if let Some(caps) = try_captures(&pats.close_app_cmd, &clean) {
        let raw_target = clean[caps.get_group(1)?.range()].trim();
        if let Some(title) = canonical_close_window_title(raw_target) {
            let _ = active_app;
            return Some(PreemptIntent::PreemptAndRun(format!("close {title}")));
        }
    }
    None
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
        "click"
            | "double"
            | "right"
            | "type"
            | "press"
            | "hit"
            | "hotkey"
            | "search"
            | "google"
            | "youtube"
    ) || lower.starts_with("double-click")
        || lower.starts_with("right-click")
        || lower.starts_with("look up ")
    {
        return false;
    }

    match cmd {
        ActionCommand::Scroll { .. }
        | ActionCommand::AutoScroll { .. }
        | ActionCommand::WindowSnap { .. }
        | ActionCommand::MediaKey { .. }
        | ActionCommand::SetVolume { .. }
        | ActionCommand::ToggleMute
        | ActionCommand::SwitchMonitor { .. }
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
                    | "ctrl+n"
                    | "ctrl+shift+n"
                    | "ctrl+h"
                    | "ctrl+j"
                    | "ctrl+d"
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
                    | "home"
                    | "end"
                    | "f11"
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

// Match only complete page navigation. A named item, negation, or second
// action must not become a keypress. Repeated clauses must agree on direction.
fn scroll_intent(text: &str) -> &str {
    for prefix in [
        "i want you to ",
        "i want to ",
        "i need you to ",
        "i need to ",
        "let's ",
    ] {
        if let Some(verb) = text.strip_prefix(prefix) {
            return verb;
        }
    }
    text
}

pub fn page_edge_key(clean: &str) -> Option<&'static str> {
    let lower = clean.to_ascii_lowercase();
    let (previous, command) = if let Some((prev, next)) = lower.split_once(['?', '!', '.']) {
        let direction = match prev.trim() {
            "scroll down" | "scroll down more" => "down",
            "scroll up" | "scroll up more" => "up",
            _ => return None,
        };
        (Some(direction), next.trim())
    } else {
        (None, lower.as_str())
    };
    let command = scroll_intent(command);
    let caps = try_captures(&patterns().scroll_edge, command)?;
    let group = |i| caps.get_group(i).map(|p| &command[p.range()]);
    let edge = group(2).or_else(|| group(3)).or_else(|| group(4))?;
    let up = matches!(edge, "top" | "up");
    if [previous, group(1)]
        .into_iter()
        .flatten()
        .any(|dir| (dir == "up") != up)
    {
        return None;
    }
    Some(if up { "home" } else { "end" })
}

/// Direct desktop navigation. A short request can start a cancellable stream.
/// Embedded plan steps, CLI commands, and page/amount requests stay finite.
pub fn desktop_scroll(text: &str, ctx: &InstantContext) -> Option<ActionCommand> {
    let clean = clean_command(text).to_ascii_lowercase();
    let s = scroll_intent(&clean);
    let recent = ctx.last_scroll.and_then(|(ts, dx, dy)| {
        (dx == 0 && dy != 0 && (0.0..REPEAT_WINDOW_SECS).contains(&(ctx.now_secs - ts)))
            .then_some(dy.signum())
    });
    if matches!(
        s,
        "scroll a little more" | "scroll a bit more" | "a little more" | "a bit more"
    ) {
        return Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: recent? * 200,
        });
    }
    // Anchor every word. No substring matching, named targets, negation,
    // quoted text, or conditional instructions such as "until you see X".
    static GLIDE: OnceLock<Regex> = OnceLock::new();
    let glide = GLIDE.get_or_init(|| Regex::new(concat!(
        r"^(?:(slowly|slow|smoothly|gently|fast|faster|quickly|continuously|constantly|nonstop) )?",
        r"(?:(?:keep |start |continue |keep on |auto[ -]|smooth[ -])?scroll(?:ing)?|keep going)",
        r"(?: (?:this|the) (?:page|web ?page|screen|list|window|document))?",
        r"(?: (?:back )?(up|down))?",
        r"(?: (?:here|(?:in|on) (?:this|the) (?:page|web ?page|window|screen|tab|document)))?",
        r"(?:,? (slowly|slow|smoothly|gently|fast|faster|quickly|continuously|constantly|nonstop|non-stop))?",
        r"(?:,? (?:a little at a time|a bit at a time|bit by bit|in steps|in increments|step by step|a little bit at a time))?",
        r"(?:,? (?:until|till|til) i (?:say|tell you to|ask you to) stop)?$"
    )).expect("valid desktop scroll pattern"));
    let caps = try_captures(glide, s)?;
    let group = |i| caps.get_group(i).map(|sp| &s[sp.range()]);
    let sign = match group(2) {
        Some("down") => -1,
        Some("up") => 1,
        None if s.starts_with("keep ") || s.starts_with("continue ") => recent?,
        _ => return None,
    };
    // Full wheel detents separated by a reading pause. Speed controls
    // the interval, so no partial wheel input accumulates during the pause.
    let interval_ms = match group(3).or(group(1)) {
        Some("slow" | "slowly" | "gently") => 1400,
        Some("fast" | "faster" | "quickly") => 450,
        _ => 800,
    };
    Some(ActionCommand::AutoScroll {
        dy_per_tick: sign * NOTCH_DELTA,
        interval_ms,
    })
}

fn spoken_wheel_request(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let lower = scroll_intent(&lower);
    if !lower.starts_with("scroll ") && !lower.starts_with("go ") {
        return None;
    }
    let words: Vec<_> = lower.split_whitespace().collect();
    let (direction, tail) = match words.as_slice() {
        [
            "scroll",
            "the",
            "page" | "screen" | "window" | "list",
            d,
            rest @ ..,
        ] => (*d, rest),
        ["scroll", "a", "little" | "bit", d] => (*d, &["a", "bit"][..]),
        ["scroll", "back", d, rest @ ..] | ["scroll", d, rest @ ..] => (*d, rest),
        ["go", d, "a", "little" | "bit"] | ["go", "a", "little" | "bit", d]
            if matches!(*d, "up" | "down") =>
        {
            (*d, &["a", "bit"][..])
        }
        _ => return None,
    };
    if !matches!(direction, "up" | "down" | "left" | "right") {
        return None;
    }
    let amount = match tail {
        [] | ["again"] => "".into(),
        ["more"] | ["some", "more"] | ["even", "more"] | ["further"] | ["farther"] => {
            " a lot".into()
        }
        ["a", "bit" | "little"]
        | ["a", "little" | "bit", "more"]
        | ["a", "little", "bit", "more"]
        | ["just", "a", "bit" | "little"] => " a bit".into(),
        ["once"] => " 1".into(),
        ["twice"] => " 2".into(),
        [
            n,
            "times" | "time" | "notches" | "clicks" | "steps" | "lines",
        ]
        | [
            "by" | "another",
            n,
            "times" | "notches" | "clicks" | "steps" | "lines",
        ] => {
            let count = match *n {
                "one" => 1,
                "two" => 2,
                "three" => 3,
                "four" => 4,
                "five" => 5,
                "six" => 6,
                "seven" => 7,
                "eight" => 8,
                "nine" => 9,
                "ten" => 10,
                _ => n.parse::<u8>().ok()?,
            };
            if count == 0 {
                return None;
            }
            format!(" {count}")
        }
        _ => return None,
    };
    Some(format!("scroll {direction}{amount}"))
}

#[inline]
fn try_captures(rx: &Regex, text: &str) -> Option<Captures> {
    if !rx.is_match(text) {
        return None;
    }
    let mut caps = rx.create_captures();
    rx.captures(text, &mut caps);
    caps.is_match().then_some(caps)
}

/// Precompiled local command grammar (`instant.match`).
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

    if stop_utterance(&clean, pats) {
        return Some(ActionCommand::Done {
            summary: "Stopped.".into(),
        });
    }

    if is_browser(ctx.active_app.as_deref()) {
        let normalized = clean.to_ascii_lowercase();
        let combo = match normalized.as_str() {
            "take me back a tab" | "go back one tab" | "one tab left" => "ctrl+shift+tab",
            "take me forward a tab" | "go forward one tab" | "one tab right" => "ctrl+tab",
            "go back a page" | "take me back a page" => "alt+left",
            "go forward a page" | "take me forward a page" => "alt+right",
            _ => "",
        };
        if !combo.is_empty() {
            return Some(ActionCommand::Press {
                combo: combo.to_string(),
            });
        }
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

    if let Some(key) = page_edge_key(&clean) {
        return Some(ActionCommand::Press { combo: key.into() });
    }

    // Normalize only complete, bounded wheel requests. Leave named destinations,
    // negations, "until" conditions and multi-step commands to the planner.
    let spoken = spoken_wheel_request(&clean);
    if let Some(caps) = try_captures(&pats.scroll, spoken.as_deref().unwrap_or(&clean)) {
        let clean = spoken.as_deref().unwrap_or(&clean);
        let dir = caps
            .get_group(1)
            .map(|sp| clean[sp.range()].to_ascii_lowercase())?;
        let lower_clean = clean.to_ascii_lowercase();
        let wants_smooth_auto = caps.get_group(2).is_some()
            || lower_clean.starts_with("slowly ")
            || lower_clean.starts_with("gently ")
            || lower_clean.starts_with("smoothly ")
            || lower_clean.starts_with("smooth ")
            || lower_clean.starts_with("auto scroll")
            || lower_clean.starts_with("auto-scroll")
            || lower_clean.starts_with("keep scrolling");
        let leading_slight = lower_clean.starts_with("slightly ");
        let leading_fast = lower_clean.starts_with("quickly ")
            || lower_clean.starts_with("fast ")
            || lower_clean.contains(" way ");
        if matches!(dir.as_str(), "left" | "right") {
            let notches = if wants_smooth_auto || caps.get_group(3).is_some() || leading_slight {
                1
            } else if caps.get_group(4).is_some() {
                2
            } else if caps.get_group(5).is_some() || leading_fast {
                8
            } else {
                caps.get_group(6)
                    .and_then(|sp| clean[sp.range()].parse::<i32>().ok())
                    .unwrap_or(DEFAULT_NOTCHES)
                    .clamp(1, MAX_NOTCHES)
            };
            let sign = if dir == "right" { 1 } else { -1 };
            return Some(ActionCommand::Scroll {
                x: None,
                y: None,
                dx: sign * notches * NOTCH_DELTA,
                dy: 0,
            });
        }
        let sign = match dir.as_str() {
            "up" | "arriba" | "haut" | "hoch" => 1,
            _ => -1,
        };
        if wants_smooth_auto {
            // Smooth 30 FPS micro-wheel glide until the user says "stop" or presses Escx2.
            return Some(ActionCommand::AutoScroll {
                dy_per_tick: sign * 24,
                interval_ms: 33,
            });
        }
        let default = if is_browser(ctx.active_app.as_deref()) {
            5
        } else {
            DEFAULT_NOTCHES
        };
        let notches = if caps.get_group(3).is_some() || leading_slight {
            1
        } else if caps.get_group(4).is_some() {
            2
        } else if caps.get_group(5).is_some() || leading_fast {
            8
        } else {
            caps.get_group(6)
                .and_then(|sp| clean[sp.range()].parse::<i32>().ok())
                .unwrap_or(default)
                .clamp(1, MAX_NOTCHES)
        };
        return Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: sign * notches * NOTCH_DELTA,
        });
    }

    if let Some(caps) = try_captures(&pats.volume_pct, &clean)
        && let Some(sp) = caps.get_group(1)
        && let Ok(pct) = clean[sp.range()].parse::<u8>()
        && pct <= 100
    {
        return Some(ActionCommand::SetVolume { percent: pct });
    }

    if let Some(caps) = try_captures(&pats.monitor_cmd, &clean)
        && let Some(sp) = caps.get_group(1)
    {
        let idx = match clean[sp.range()].to_ascii_lowercase().as_str() {
            "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            n => n.parse::<u8>().unwrap_or(1),
        };
        if (1..=8).contains(&idx) {
            return Some(ActionCommand::SwitchMonitor { index: idx });
        }
    }

    if let Some(caps) = try_captures(&pats.page_scroll, &clean) {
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

    if let Some(caps) = try_captures(&pats.page_key, &clean) {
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

    if let Some((ts, dx, dy)) = ctx.last_scroll
        && (ctx.now_secs - ts) <= REPEAT_WINDOW_SECS
        && let Some(caps) = try_captures(&pats.again, &clean)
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

    if let Some(caps) = try_captures(&pats.tab_nav, &clean) {
        let combo = if caps.get_group(1).is_some() {
            "ctrl+shift+t"
        } else if caps.get_group(3).is_some() {
            "ctrl+w"
        } else if let Some(sp) = caps.get_group(2) {
            match clean[sp.range()].to_ascii_lowercase().as_str() {
                "next" => "ctrl+tab",
                "previous" | "prev" | "last" => "ctrl+shift+tab",
                "new" => "ctrl+t",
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

    if let Some(caps) = try_captures(&pats.tab_num, &clean) {
        let n = &clean[caps.get_group(1)?.range()];
        return Some(ActionCommand::Press {
            combo: format!("ctrl+{n}"),
        });
    }

    if let Some(caps) = try_captures(&pats.window_cmd, &clean) {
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

    if let Some(caps) = try_captures(&pats.zoom, &clean) {
        let lower = clean.to_ascii_lowercase();
        let combo = if let Some(sp) = caps.get_group(1) {
            match clean[sp.range()].to_ascii_lowercase().as_str() {
                "in" => "ctrl+equal",
                "out" => "ctrl+minus",
                _ => "ctrl+0",
            }
        } else if lower.contains("reset") || lower.contains("actual size") {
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

    if let Some(caps) = try_captures(&pats.click, &clean) {
        let (x, y) = ctx.cursor_pos?;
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

    if let Some(caps) = try_captures(&pats.press_chord, &clean) {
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

    if let Some(caps) = try_captures(&pats.type_cmd, &clean) {
        let body = clean[caps.get_group(1)?.range()].trim();
        let lower = body.to_ascii_lowercase();
        // Only the unquoted spoken preposition is syntax. Quoted text is literal.
        if let Some(rest) = clean.get(5..).map(str::trim_start)
            && rest.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("in "))
        {
            let literal = rest[3..].trim();
            if literal.is_empty()
                || literal
                    .trim_end_matches(['.', '?', '!'])
                    .eq_ignore_ascii_case("notepad")
                || canonical_launch_target(
                    &literal
                        .trim_end_matches(['.', '?', '!'])
                        .to_ascii_lowercase(),
                )
                .is_some()
                || ["the ", "my ", "this ", "that "]
                    .iter()
                    .any(|p| literal.to_ascii_lowercase().starts_with(p))
            {
                return None;
            }
            let parsed = crate::parser::parse_action_line(&format!("type {literal}")).ok()?;
            return matches!(parsed, ActionCommand::Type { .. }).then_some(parsed);
        }
        if !lower.starts_with("a ") && !lower.starts_with("an ") && !lower.starts_with("the ") {
            return crate::parser::parse_action_line(&clean).ok();
        }
    }

    // Parse only a complete single destination. Never guess an address from prose.
    let lower = clean.to_ascii_lowercase();
    for prefix in [
        "go to ",
        "navigate to ",
        "visit ",
        "take me to ",
        "open ",
        "open up ",
    ] {
        if !lower.starts_with(prefix) {
            continue;
        }
        let dest = clean[prefix.len()..].trim();
        if dest.is_empty() || dest.contains(char::is_control) {
            return None;
        }
        let spoken = dest.to_ascii_lowercase();
        if spoken.starts_with("https://") {
            return validated_open_url(dest.to_owned());
        }
        if spoken.contains("://") {
            return None;
        }
        if spoken.contains(" dot ") && !spoken.contains(['/', '?', '#']) {
            return bare_domain_url(&spoken.replace(" dot ", ".")).and_then(validated_open_url);
        }
        let host = spoken.split(['/', '?', '#']).next().unwrap_or_default();
        if bare_domain_url(host).is_some() && !dest.contains(char::is_whitespace) {
            return validated_open_url(format!("https://{dest}"));
        }
    }
    if let Some(caps) = try_captures(&pats.search_web_cmd, &clean)
        && let Some(query_span) = caps.get_group(3)
    {
        let query = clean[query_span.range()].trim();
        // A follow-up instruction is not part of the text the user meant to send to a search engine.
        let q = query.to_ascii_lowercase();
        if [
            "this",
            "that",
            "it",
            "this on google",
            "that on google",
            "it on google",
        ]
        .contains(&q.as_str())
            || q.contains(" then ")
            || q.contains([';', '\n'])
            || q.contains(". ")
            || [" and ", ", "].iter().any(|sep| {
                q.split(sep).skip(1).any(|part| {
                    matches!(
                        part.split_whitespace().next(),
                        Some(
                            "click"
                                | "go"
                                | "scroll"
                                | "find"
                                | "show"
                                | "open"
                                | "compare"
                                | "check"
                                | "tell"
                                | "look"
                                | "read"
                                | "download"
                                | "summarize"
                                | "give"
                                | "get"
                                | "pick"
                                | "send"
                                | "use"
                                | "choose"
                                | "select"
                                | "report"
                                | "write"
                                | "stop"
                        )
                    )
                })
            })
            || crate::memory_store::contains_sensitive_memory(query)
        {
            return None;
        }
        if !query.is_empty() {
            let encoded = encode_query_component(query);
            if !encoded.is_empty() {
                let url = if caps.get_group(1).is_some() {
                    format!("https://www.youtube.com/results?search_query={encoded}")
                } else {
                    format!("https://www.google.com/search?q={encoded}")
                };
                return validated_open_url(url);
            }
        }
    }

    if pats.shortcut.is_match(&clean) {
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
        if words.contains(&"select") && words.iter().any(|w| matches!(*w, "all" | "everything")) {
            return Some(ActionCommand::Press {
                combo: "ctrl+a".into(),
            });
        }
        if words.first() == Some(&"save") {
            return Some(ActionCommand::Press {
                combo: "ctrl+s".into(),
            });
        }
        if words.contains(&"incognito") || words.contains(&"private") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+shift+n".into(),
            });
        }
        if words.ends_with(&["new", "window"]) {
            return Some(ActionCommand::Press {
                combo: "ctrl+n".into(),
            });
        }
        if words.contains(&"history") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+h".into(),
            });
        }
        if words.contains(&"downloads") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+j".into(),
            });
        }
        if words.first() == Some(&"bookmark") {
            return is_browser(ctx.active_app.as_deref()).then(|| ActionCommand::Press {
                combo: "ctrl+d".into(),
            });
        }
        if lower.contains("fullscreen") || lower.contains("full screen") {
            return Some(ActionCommand::Press {
                combo: "f11".into(),
            });
        }
        if lower.contains("screenshot") || lower.contains("snipping tool") {
            return Some(ActionCommand::Press {
                combo: "win+shift+s".into(),
            });
        }
        if words.as_slice() == ["escape"] {
            return Some(ActionCommand::Press {
                combo: "esc".into(),
            });
        }
        if words.as_slice() == ["backspace"] {
            return Some(ActionCommand::Press {
                combo: "backspace".into(),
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
        if words.contains(&"volume")
            || words.as_slice() == ["louder"]
            || words.as_slice() == ["quieter"]
            || lower.starts_with("turn it ")
        {
            let combo = if words
                .iter()
                .any(|w| matches!(*w, "up" | "increase" | "raise" | "louder"))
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
            words.first(),
            Some(&"play" | &"pause" | &"resume" | &"play-pause" | &"play/pause")
        ) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::PlayPause,
            });
        }
        if matches!(words.first(), Some(&"next" | &"skip")) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Next,
            });
        }
        if matches!(words.first(), Some(&"previous" | &"prev" | &"last")) {
            return Some(ActionCommand::MediaKey {
                action: MediaAction::Prev,
            });
        }
    }

    if let Some(caps) = try_captures(&pats.close_app_cmd, &clean) {
        let raw_target = clean[caps.get_group(1)?.range()].trim();
        if let Some(title) = canonical_close_window_title(raw_target) {
            return Some(ActionCommand::CloseWindow { title });
        }
    }

    // Bare “start” is also a task verb. Only consume it for a recognized app name.
    if let Some(name) = clean.to_ascii_lowercase().strip_prefix("start ") {
        let name = name
            .strip_prefix("the ")
            .or_else(|| name.strip_prefix("my "))
            .unwrap_or(name);
        let name = name.strip_suffix(" app").unwrap_or(name);
        if let Some(target) = match name {
            "paint" | "mspaint" => Some("mspaint"),
            "notepad" => Some("notepad"),
            "blender" => Some("blender"),
            _ => canonical_launch_target(name),
        } {
            return Some(ActionCommand::LaunchApp {
                target: target.into(),
            });
        }
    }
    if let Some(caps) = try_captures(&pats.open_cmd, &clean) {
        let raw_target = clean[caps.get_group(1)?.range()].trim();
        let target = strip_suffix_ascii_ci(
            strip_suffix_ascii_ci(strip_suffix_ascii_ci(raw_target, " application"), " app"),
            " folder",
        )
        .trim();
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
            let lead = clean.split_whitespace().next()?.to_ascii_lowercase();
            if matches!(lead.as_str(), "switch" | "focus" | "bring") {
                return Some(ActionCommand::FocusWindow {
                    title: target.into(),
                });
            }
            return match lower.as_str() {
                "youtube" => validated_open_url("https://www.youtube.com".into()),
                "gmail" | "mail" => validated_open_url("https://mail.google.com".into()),
                "google docs" | "docs" => validated_open_url("https://docs.google.com".into()),
                "google drive" | "drive" => validated_open_url("https://drive.google.com".into()),
                "google sheets" | "sheets" => {
                    validated_open_url("https://sheets.google.com".into())
                }
                "google calendar" | "calendar" => {
                    validated_open_url("https://calendar.google.com".into())
                }
                "google maps" | "maps" => validated_open_url("https://maps.google.com".into()),
                "gemini" => validated_open_url("https://gemini.google.com".into()),
                "github" => validated_open_url("https://github.com".into()),
                "reddit" => validated_open_url("https://www.reddit.com".into()),
                "twitch" => validated_open_url("https://www.twitch.tv".into()),
                "twitter" | "x" => validated_open_url("https://x.com".into()),
                "chatgpt" => validated_open_url("https://chatgpt.com".into()),
                "claude" => validated_open_url("https://claude.ai".into()),
                "notion" => validated_open_url("https://www.notion.so".into()),
                "figma" => validated_open_url("https://www.figma.com".into()),
                "amazon" => validated_open_url("https://www.amazon.com".into()),
                "netflix" => validated_open_url("https://www.netflix.com".into()),
                "linkedin" => validated_open_url("https://www.linkedin.com".into()),
                "instagram" => validated_open_url("https://www.instagram.com".into()),
                "facebook" => validated_open_url("https://www.facebook.com".into()),
                "tiktok" => validated_open_url("https://www.tiktok.com".into()),
                "wikipedia" => validated_open_url("https://en.wikipedia.org".into()),
                "whatsapp" => validated_open_url("https://web.whatsapp.com".into()),
                _ => {
                    if let Some(url) = bare_domain_url(&lower) {
                        return Some(ActionCommand::OpenUrl { url });
                    }
                    if lower.starts_with('.') {
                        return None;
                    }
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

/// Splits an unambiguous leading live clause (e.g. `"Hey, open up Chrome and search for Path of Exile"`)
/// so Act-While-Talking streaming can execute the opening navigation/scroll immediately while returning
/// the remaining clause (`"search for Path of Exile"`) for downstream parsing/planning.
pub fn split_leading_live_clause(
    text: &str,
    ctx: &InstantContext,
) -> Option<(ActionCommand, String)> {
    const DELIMS: &[&str] = &[
        ", and then ",
        " and then ",
        ", then ",
        ", and ",
        " then ",
        " and ",
        ", ",
    ];

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let pats = patterns();
    let body = match pats.polite_prefix.find(trimmed) {
        Some(m) => trimmed[m.end()..].trim(),
        None => trimmed,
    };
    if body.is_empty() {
        return None;
    }

    let body_lower = body.to_ascii_lowercase();
    if body_lower.starts_with("type ")
        || body_lower.starts_with("google ")
        || body_lower.starts_with("search ")
        || body_lower.starts_with("look up ")
        || body_lower.starts_with("youtube ")
    {
        return None;
    }

    let (leading, remainder) = body.char_indices().skip(1).find_map(|(idx, ch)| {
        // Speech recognizers may insert a full stop between two imperatives.
        // Do not split filenames, URLs, dictation or arbitrary trailing prose.
        if matches!(ch, '.' | '!' | ';') && body[idx + 1..].starts_with(char::is_whitespace) {
            let lead = body[..idx].trim();
            let mut rem = body[idx + 1..].trim();
            for link in ["and then ", "and ", "then "] {
                if rem
                    .get(..link.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(link))
                {
                    rem = rem[link.len()..].trim_start();
                    break;
                }
            }
            if matches!(
                rem.split_whitespace().next()?.to_ascii_lowercase().as_str(),
                "draw"
                    | "sketch"
                    | "doodle"
                    | "create"
                    | "make"
                    | "type"
                    | "write"
                    | "scroll"
                    | "search"
                    | "find"
                    | "show"
            ) && rem.split_whitespace().nth(1).is_some()
                && matches!(
                    match_instant(lead, ctx),
                    Some(ActionCommand::LaunchApp { .. } | ActionCommand::FocusWindow { .. })
                )
            {
                return Some((lead, rem));
            }
        }
        let delim = DELIMS.iter().find(|d| {
            body.get(idx..idx + d.len())
                .is_some_and(|slice| slice.eq_ignore_ascii_case(d))
        })?;
        let lead = body[..idx].trim();
        let rem = body[idx + delim.len()..].trim();
        (!lead.is_empty() && rem.chars().count() >= 2).then_some((lead, rem))
    })?;

    let cmd = match_instant(leading, ctx)?;
    if !is_fast_shortcut_safe(leading, &cmd) {
        return None;
    }
    if !matches!(
        cmd,
        ActionCommand::LaunchApp { .. }
            | ActionCommand::OpenUrl { .. }
            | ActionCommand::FocusWindow { .. }
            | ActionCommand::Scroll { .. }
            | ActionCommand::WindowSnap { .. }
    ) {
        return None;
    }
    Some((cmd, remainder.to_owned()))
}

// ---------------------------------------------------------------------------
// ALT-2: Zero-LLM Semantic UI Target Matcher (<1 ms over hot UIA elements)
// ---------------------------------------------------------------------------

/// Intent verb for zero-LLM semantic UI element targeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTargetVerb {
    /// Read-only visual callout/circle (`DrawCircle` / `PointAt`); never clicks.
    Point,
    /// Direct single-target safe click (destructive/password labels fail closed).
    Click,
}

/// Parsed semantic UI target query from a spoken utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiTargetQuery {
    pub verb: UiTargetVerb,
    pub target_phrase: String,
    pub confirm_followup: bool,
}

/// High-confidence resolved UI element ready for HUD highlight or safe click.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedUiTarget {
    pub verb: UiTargetVerb,
    pub element: crate::UiElement,
    pub score: f32,
    pub margin: f32,
    pub caption: String,
}

/// Minimum top-1 confidence score required to accept a zero-LLM UI target match.
const UI_TARGET_MIN_SCORE: f32 = 0.72;
/// Minimum score gap over top-2 candidate required to avoid ambiguous matches.
const UI_TARGET_MIN_MARGIN: f32 = 0.14;

/// Labels that `UiTargetVerb::Click` must NEVER auto-match so they always flow
/// through normal SafetyGate / LLM confirmation. `UiTargetVerb::Point` may circle them.
const DESTRUCTIVE_CLICK_TERMS: &[&str] = &[
    "delete",
    "remove",
    "send",
    "submit",
    "buy",
    "purchase",
    "pay",
    "format",
    "shutdown",
    "shut down",
    "uninstall",
    "erase",
    "clear all",
    "sign out",
    "log out",
    "logout",
];

struct UiTargetPatterns {
    confirm_click: Regex,
    point_query: Regex,
    press_button: Regex,
    click_query: Regex,
}

fn ui_target_patterns() -> &'static UiTargetPatterns {
    static PATS: OnceLock<UiTargetPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ui target regex pattern");
        UiTargetPatterns {
            confirm_click: rx(
                r"(?i)^(?:(?:yes|yeah|yep)[,\s]+)?(?:(?:click|tap)\s+(?:it|that\s+one|that)|that\s+one)$|^(?:yes|yeah|yep)$",
            ),
            point_query: rx(
                r"(?i)^(?:do\s+you\s+see\s+that|you\s+see\s+that|see\s+that|where\s+is\s+(?:the\s+)?|where's\s+(?:the\s+)?|show\s+me\s+(?:the\s+)?|circle\s+(?:the\s+)?|highlight\s+(?:the\s+)?|point\s+to\s+(?:the\s+)?|point\s+at\s+(?:the\s+)?)(.+)$",
            ),
            press_button: rx(r"(?i)^press\s+the\s+(.+?)\s+button$"),
            click_query: rx(r"(?i)^(?:click\s+on|click|tap\s+on|tap)\s+(?:the\s+)?(.+)$"),
        }
    })
}

/// Returns `true` when `transcript` is a short affirmative follow-up intended
/// to confirm a pending deictic `"This one?"` circle (e.g. `"yes"`, `"yeah"`,
/// `"yep"`, `"that one"`, `"click it"`, `"yes click it"`, `"click that one"`).
///
/// Kept separate from [`parse_ui_target_query`] so bare affirmatives never
/// interfere with normal turns when no deictic target is pending.
pub fn is_deictic_confirm_click(transcript: &str) -> bool {
    let raw = transcript.trim();
    if raw.is_empty() {
        return false;
    }
    let clean = strip_polite(raw, patterns());
    if clean.is_empty() {
        return false;
    }
    ui_target_patterns().confirm_click.is_match(&clean)
}

fn is_rejected_target_phrase(phrase: &str, verb: UiTargetVerb) -> bool {
    let trimmed = phrase.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return true;
    }
    let norm = normalize_ui_text(trimmed);
    if norm.is_empty() {
        return true;
    }
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.is_empty() {
        return true;
    }
    // Reject compound/multi-step sentences.
    if words
        .iter()
        .any(|w| matches!(*w, "and" | "then" | "type" | "after"))
    {
        return true;
    }
    if verb == UiTargetVerb::Click {
        // Reject generic pronouns / deictic placeholders.
        if matches!(
            norm.as_str(),
            "it" | "that"
                | "this"
                | "here"
                | "there"
                | "that one"
                | "this one"
                | "one"
                | "me"
                | "them"
                | "something"
                | "anything"
        ) {
            return true;
        }
        // Reject numeric badge references such as "click 5", "click #5", "click number 5".
        if words.iter().all(|w| w.bytes().all(|b| b.is_ascii_digit())) {
            return true;
        }
        if words.len() == 2
            && matches!(words[0], "number" | "badge" | "item" | "no")
            && words[1].bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

fn strip_leading_article(phrase: &str) -> &str {
    let trimmed = phrase.trim();
    for prefix in ["the ", "that ", "this ", "a ", "an "] {
        if trimmed.len() >= prefix.len() && trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
            return trimmed[prefix.len()..].trim();
        }
    }
    trimmed
}

/// Parses natural pointing/highlighting or single-target click utterances into a
/// [`UiTargetQuery`] for zero-LLM element resolution.
///
/// Bare deictic confirmations (`"yes"`, `"click it"`, `"that one"`) intentionally
/// return `None` here; check [`is_deictic_confirm_click`] only when a `"This one?"`
/// circle is already pending.
pub fn parse_ui_target_query(transcript: &str) -> Option<UiTargetQuery> {
    let raw = transcript.trim();
    if raw.is_empty() {
        return None;
    }
    let clean = strip_polite(raw, patterns());
    if clean.is_empty() {
        return None;
    }
    let pats = ui_target_patterns();

    if let Some(caps) = try_captures(&pats.point_query, &clean)
        && let Some(sp) = caps.get_group(1)
    {
        let phrase = strip_leading_article(&clean[sp.range()]);
        if !is_rejected_target_phrase(phrase, UiTargetVerb::Point) {
            return Some(UiTargetQuery {
                verb: UiTargetVerb::Point,
                target_phrase: phrase.to_owned(),
                confirm_followup: false,
            });
        }
        return None;
    }

    if let Some(caps) = try_captures(&pats.press_button, &clean)
        && let Some(sp) = caps.get_group(1)
    {
        let phrase = clean[sp.range()].trim();
        if !is_rejected_target_phrase(phrase, UiTargetVerb::Click) {
            return Some(UiTargetQuery {
                verb: UiTargetVerb::Click,
                target_phrase: phrase.to_owned(),
                confirm_followup: false,
            });
        }
        return None;
    }

    if let Some(caps) = try_captures(&pats.click_query, &clean)
        && let Some(sp) = caps.get_group(1)
    {
        let phrase = clean[sp.range()].trim();
        if !is_rejected_target_phrase(phrase, UiTargetVerb::Click) {
            return Some(UiTargetQuery {
                verb: UiTargetVerb::Click,
                target_phrase: phrase.to_owned(),
                confirm_followup: false,
            });
        }
        return None;
    }

    None
}

fn normalize_ui_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for c in input.chars() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn is_destructive_label(text: &str) -> bool {
    let norm = normalize_ui_text(text);
    if norm.is_empty() {
        return false;
    }
    let padded = format!(" {norm} ");
    DESTRUCTIVE_CLICK_TERMS.iter().any(|term| {
        let needle = format!(" {term} ");
        padded.contains(&needle)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoleClass {
    Any,
    Input,
    Interactive,
}

struct SynonymSpec {
    role_class: RoleClass,
    is_search_bar: bool,
    strict_input_role: bool,
    aliases: &'static [&'static str],
    keywords: &'static [&'static str],
}

const SYNONYMS: &[SynonymSpec] = &[
    SynonymSpec {
        role_class: RoleClass::Input,
        is_search_bar: true,
        strict_input_role: true,
        aliases: &[
            "search bar",
            "search box",
            "search field",
            "search input",
            "address bar",
            "url bar",
            "location bar",
            "omnibox",
            "address and search bar",
        ],
        keywords: &[
            "search", "address", "url", "find", "query", "omnibox", "location",
        ],
    },
    SynonymSpec {
        role_class: RoleClass::Input,
        is_search_bar: true,
        strict_input_role: false,
        aliases: &["search"],
        keywords: &["search", "address", "url", "find", "query"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "back",
            "back button",
            "go back",
            "navigate back",
            "previous page",
        ],
        keywords: &["back"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "forward",
            "forward button",
            "go forward",
            "navigate forward",
            "next page",
        ],
        keywords: &["forward"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "refresh",
            "reload",
            "refresh button",
            "reload button",
            "reload page",
            "reload this page",
            "refresh page",
        ],
        keywords: &["refresh", "reload"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["close", "close button", "dismiss", "exit"],
        keywords: &["close"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["minimize", "minimize button", "minimise"],
        keywords: &["minimize", "minimise"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["maximize", "maximize button", "maximise"],
        keywords: &["maximize", "maximise"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["new tab", "new tab button", "open new tab", "add tab"],
        keywords: &["new tab"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "settings",
            "settings button",
            "preferences",
            "gear",
            "options",
        ],
        keywords: &["settings", "preferences", "options"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "menu",
            "menu button",
            "more options",
            "more actions",
            "hamburger",
        ],
        keywords: &["menu", "more options", "more actions"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["send", "send button", "send message"],
        keywords: &["send"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["play", "play button", "play video", "play music"],
        keywords: &["play"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["pause", "pause button", "pause video", "pause music"],
        keywords: &["pause"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["mute", "mute button", "toggle mute", "unmute"],
        keywords: &["mute", "unmute"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["share", "share button", "share this"],
        keywords: &["share"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "bookmarks",
            "bookmark",
            "bookmarks button",
            "favorites",
            "favourites",
        ],
        keywords: &[
            "bookmark",
            "bookmarks",
            "favorite",
            "favorites",
            "favourites",
        ],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["extensions", "extension", "extensions button", "add ons"],
        keywords: &["extension", "extensions"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &[
            "profile",
            "profile button",
            "account",
            "avatar",
            "your profile",
        ],
        keywords: &["profile", "account", "avatar"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["downloads", "downloads button", "show downloads"],
        keywords: &["downloads"],
    },
    SynonymSpec {
        role_class: RoleClass::Interactive,
        is_search_bar: false,
        strict_input_role: false,
        aliases: &["history", "history button", "browsing history"],
        keywords: &["history"],
    },
];

fn strip_role_suffix(norm: &str) -> (&str, RoleClass) {
    for (suffix, role) in [
        (" button", RoleClass::Interactive),
        (" btn", RoleClass::Interactive),
        (" icon", RoleClass::Interactive),
        (" link", RoleClass::Interactive),
        (" tab", RoleClass::Interactive),
        (" menu item", RoleClass::Interactive),
        (" item", RoleClass::Interactive),
        (" box", RoleClass::Input),
        (" field", RoleClass::Input),
        (" input", RoleClass::Input),
        (" bar", RoleClass::Input),
    ] {
        if let Some(stem) = norm.strip_suffix(suffix) {
            let trimmed = stem.trim();
            if !trimmed.is_empty() {
                return (trimmed, role);
            }
        }
    }
    (norm, RoleClass::Any)
}

fn find_synonym(norm: &str, core: &str) -> Option<&'static SynonymSpec> {
    SYNONYMS.iter().find(|spec| {
        spec.aliases
            .iter()
            .any(|alias| *alias == norm || *alias == core)
    })
}

fn is_input_role(control_type: &str) -> bool {
    let lower = control_type.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "edit" | "combobox" | "combo box" | "searchbox" | "search box"
    )
}

fn is_chrome_interactive_role(control_type: &str) -> bool {
    let lower = control_type.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "button" | "menuitem" | "menu item" | "tabitem" | "tab item" | "hyperlink" | "link"
    )
}

fn is_general_interactive_role(control_type: &str) -> bool {
    is_input_role(control_type)
        || is_chrome_interactive_role(control_type)
        || matches!(
            control_type.trim().to_ascii_lowercase().as_str(),
            "checkbox" | "radiobutton" | "listitem" | "treeitem" | "splitbutton" | "togglebutton"
        )
}

fn contains_whole_phrase(haystack_padded: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let needle = format!(" {phrase} ");
    haystack_padded.contains(&needle)
}

fn score_element_candidate(
    el: &crate::UiElement,
    query_norm: &str,
    query_core: &str,
    query_tokens: &[&str],
    role_hint: RoleClass,
    synonym: Option<&SynonymSpec>,
    top_band_bottom: i32,
) -> f32 {
    let elem_norm = normalize_ui_text(&el.name);
    let elem_core = strip_role_suffix(&elem_norm).0;
    let elem_tokens: Vec<&str> = elem_norm.split_whitespace().collect();
    let elem_padded = if elem_norm.is_empty() {
        String::new()
    } else {
        format!(" {elem_norm} ")
    };

    let elem_is_input = is_input_role(&el.control_type);
    let elem_is_chrome = is_chrome_interactive_role(&el.control_type);
    let elem_is_interactive = is_general_interactive_role(&el.control_type);
    let in_top_band = el.bounds[1] <= top_band_bottom;

    let mut name_score = 0.0_f32;
    let mut matched_by_synonym = false;

    if !elem_norm.is_empty() {
        if elem_norm == query_norm {
            name_score = 0.76;
        } else if !query_core.is_empty() && elem_core == query_core {
            name_score = 0.75;
        } else if let Some(spec) = synonym
            && spec
                .aliases
                .iter()
                .any(|alias| *alias == elem_norm || *alias == elem_core)
        {
            name_score = 0.73;
            matched_by_synonym = true;
        } else if !query_core.is_empty() && contains_whole_phrase(&elem_padded, query_core) {
            let mut matched_count = query_core.split_whitespace().count();
            if let Some(spec) = synonym {
                let extra = elem_tokens
                    .iter()
                    .filter(|t| {
                        !query_core.split_whitespace().any(|q| q == **t)
                            && spec.keywords.contains(t)
                    })
                    .count();
                matched_count += extra;
            }
            let ratio = (matched_count as f32 / elem_tokens.len().max(1) as f32).min(1.0);
            name_score = 0.50 + 0.18 * ratio;
        } else if let Some(spec) = synonym {
            let alias_hit = spec
                .aliases
                .iter()
                .filter(|alias| contains_whole_phrase(&elem_padded, alias))
                .max_by_key(|a| a.len());
            if let Some(alias) = alias_hit {
                let ratio = (alias.split_whitespace().count() as f32
                    / elem_tokens.len().max(1) as f32)
                    .min(1.0);
                name_score = 0.50 + 0.18 * ratio;
                matched_by_synonym = true;
            } else {
                let kw_hits = spec
                    .keywords
                    .iter()
                    .filter(|kw| contains_whole_phrase(&elem_padded, kw))
                    .count();
                if kw_hits > 0 {
                    let ratio = (kw_hits as f32 / elem_tokens.len().max(1) as f32).min(1.0);
                    name_score = if spec.is_search_bar && elem_is_input {
                        0.48 + 0.10 * ratio
                    } else {
                        0.46 + 0.10 * ratio
                    };
                    matched_by_synonym = true;
                }
            }
        }

        if name_score == 0.0
            && elem_norm.len() >= 3
            && !query_core.is_empty()
            && contains_whole_phrase(&format!(" {query_core} "), &elem_norm)
        {
            let ratio = (elem_tokens.len() as f32 / query_tokens.len().max(1) as f32).min(1.0);
            name_score = 0.42 + 0.16 * ratio;
        }

        if name_score == 0.0 && !query_tokens.is_empty() && !elem_tokens.is_empty() {
            let inter = query_tokens
                .iter()
                .filter(|qt| elem_tokens.iter().any(|et| et == *qt))
                .count();
            if inter > 0 {
                let union = query_tokens.len() + elem_tokens.len() - inter;
                let jaccard = inter as f32 / union.max(1) as f32;
                let q_cov = inter as f32 / query_tokens.len().max(1) as f32;
                name_score = 0.26 * jaccard + 0.28 * q_cov;
            } else if elem_norm.contains(query_core) && query_core.len() >= 3 {
                let ratio = (query_core.len() as f32 / elem_norm.len().max(1) as f32).min(1.0);
                name_score = 0.36 + 0.14 * ratio;
            }
        }
    } else if let Some(spec) = synonym
        && spec.is_search_bar
        && elem_is_input
        && in_top_band
    {
        // Unnamed top-band Edit/ComboBox/SearchBox can match a browser search/address bar query.
        name_score = 0.48;
        matched_by_synonym = true;
    }

    if name_score <= 0.0 {
        return 0.0;
    }

    let role_bonus = if let Some(spec) = synonym {
        match spec.role_class {
            RoleClass::Input => {
                if elem_is_input {
                    0.16
                } else if spec.strict_input_role {
                    -0.18
                } else {
                    0.0
                }
            }
            RoleClass::Interactive => {
                if elem_is_chrome {
                    0.16
                } else if elem_is_interactive && !matched_by_synonym {
                    0.10
                } else {
                    0.0
                }
            }
            RoleClass::Any => {
                if elem_is_interactive {
                    0.12
                } else {
                    0.0
                }
            }
        }
    } else {
        match role_hint {
            RoleClass::Input => {
                if elem_is_input {
                    0.16
                } else {
                    -0.12
                }
            }
            RoleClass::Interactive => {
                if elem_is_chrome {
                    0.16
                } else if elem_is_interactive {
                    0.08
                } else {
                    0.0
                }
            }
            RoleClass::Any => {
                if elem_is_interactive {
                    0.12
                } else {
                    0.0
                }
            }
        }
    };

    let top_bar_prior = if synonym.is_some_and(|s| s.is_search_bar) && elem_is_input && in_top_band
    {
        0.08
    } else {
        0.0
    };

    (name_score + role_bonus + top_bar_prior).max(0.0)
}

fn format_target_caption(verb: UiTargetVerb, el: &crate::UiElement) -> String {
    let raw_name = el.name.trim();
    let short_name = if raw_name.chars().count() > 40 {
        let mut s: String = raw_name.chars().take(37).collect();
        s.push_str("...");
        s
    } else {
        raw_name.to_owned()
    };
    match verb {
        UiTargetVerb::Point => {
            if short_name.is_empty() {
                "This one?".into()
            } else {
                format!("This one? ({short_name})")
            }
        }
        UiTargetVerb::Click => {
            if short_name.is_empty() {
                "Click".into()
            } else {
                short_name
            }
        }
    }
}

/// Resolves a [`UiTargetQuery`] against hot UIA `elements` using zero-LLM fuzzy
/// scoring, universal role synonyms, and a fail-closed confidence/margin gate.
///
/// Requires `top1_score >= 0.72` AND `(top1_score - top2_score) >= 0.14` (unless
/// only one candidate scored above zero). For [`UiTargetVerb::Click`], password
/// elements and destructive labels always return `None`.
pub fn resolve_ui_target_from_elements(
    query: &UiTargetQuery,
    elements: &[crate::UiElement],
) -> Option<ResolvedUiTarget> {
    if query.confirm_followup {
        return None;
    }
    let query_norm = normalize_ui_text(&query.target_phrase);
    if query_norm.is_empty() {
        return None;
    }
    // Fail closed if the click query itself names a destructive action.
    if query.verb == UiTargetVerb::Click && is_destructive_label(&query_norm) {
        return None;
    }

    let (query_core, role_hint) = strip_role_suffix(&query_norm);
    let query_tokens: Vec<&str> = query_core.split_whitespace().collect();
    let synonym = find_synonym(&query_norm, query_core);

    let eligible: Vec<&crate::UiElement> = elements
        .iter()
        .filter(|el| {
            let w = el.bounds[2].saturating_sub(el.bounds[0]);
            let h = el.bounds[3].saturating_sub(el.bounds[1]);
            el.is_enabled
                && w > 0
                && h > 0
                && (query.verb != UiTargetVerb::Click || !el.is_password)
        })
        .collect();
    if eligible.is_empty() {
        return None;
    }

    let min_top = eligible.iter().map(|e| e.bounds[1]).min().unwrap_or(0);
    let max_bottom = eligible
        .iter()
        .map(|e| e.bounds[3])
        .max()
        .unwrap_or(min_top);
    let span = max_bottom.saturating_sub(min_top).max(600);
    let top_band_bottom = min_top.saturating_add(((span as i64 * 18) / 100).min(200) as i32);

    let mut scored: Vec<(f32, &crate::UiElement)> = eligible
        .into_iter()
        .filter_map(|el| {
            let score = score_element_candidate(
                el,
                &query_norm,
                query_core,
                &query_tokens,
                role_hint,
                synonym,
                top_band_bottom,
            );
            (score > 0.0).then_some((score, el))
        })
        .collect();

    if scored.is_empty() {
        return None;
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (top1_raw, top1_el) = scored[0];
    let top1_score = top1_raw.min(1.0);
    let margin = if scored.len() > 1 {
        top1_raw - scored[1].0
    } else {
        top1_score
    };

    if top1_score < UI_TARGET_MIN_SCORE {
        return None;
    }
    if scored.len() > 1 && margin < UI_TARGET_MIN_MARGIN {
        return None;
    }
    // Check destructive label on the winning element AFTER ranking so a destructive
    // winner never falls through to a weaker non-destructive sibling.
    if query.verb == UiTargetVerb::Click && is_destructive_label(&top1_el.name) {
        return None;
    }

    let caption = format_target_caption(query.verb, top1_el);
    Some(ResolvedUiTarget {
        verb: query.verb,
        element: top1_el.clone(),
        score: top1_score,
        margin,
        caption,
    })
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
            "No, no, no, stop!",
            "No no stop drawing",
            "wait wait wait",
            "STOP! Stop. Stop!",
            "no-no-no… STOP, please",
            "Hey Sky Strike, no, no, just stop it right now.",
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
            "don’t stop drawing",
            "the bus stop",
            "draw a stop sign",
            "no stop signs",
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
        let mut ctx = InstantContext {
            cursor_pos: None,
            ..Default::default()
        };
        for click in ["click here", "right click", "double click there"] {
            assert_eq!(match_instant(click, &ctx), None);
        }
        // Top-left primary monitor pixel `(0, 0)` is a valid cursor coordinate.
        ctx.cursor_pos = Some((0, 0));
        assert_eq!(
            match_instant("click here", &ctx),
            Some(ActionCommand::Click {
                x: 0,
                y: 0,
                button: MouseButton::Left,
                count: 1,
            })
        );
        assert_eq!(
            match_instant("right click", &ctx),
            Some(ActionCommand::RightClick { x: 0, y: 0 })
        );
        assert_eq!(
            match_instant("double click there", &ctx),
            Some(ActionCommand::DoubleClick { x: 0, y: 0 })
        );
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
    fn voice_preposition_is_distinct_from_an_explicit_payload() {
        assert_eq!(
            spoken_shortcut("Type in hello from Gerbs."),
            "Type in hello from Gerbs"
        );
        for raw in [
            "type \"hello.\"",
            "type in \"hello.\"",
            "Type an entire thought.",
            "type in https://example.org.",
            "type in a.b.c.",
            "type in 0.25.",
            "stop.",
        ] {
            assert_eq!(spoken_shortcut(raw), raw);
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
            ("Could you pull up Discord?", "discord:"),
            ("fire up calculator", "calc"),
            ("start up Spotify", "spotify:"),
            ("open Discord App", "discord:"),
            (
                "Hey Sky Strike, can you open up the Dis Cord application for me?",
                "discord:",
            ),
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

    #[test]
    fn polite_wrappers_and_aliases_match_naturally() {
        let ctx = InstantContext::default();
        assert_eq!(
            match_instant("Hey, can you open up Google Chrome for me?", &ctx),
            Some(ActionCommand::LaunchApp {
                target: "chrome".into()
            })
        );
        for phrase in [
            "open up Google",
            "open google",
            "open google browser",
            "open chrome browser",
            "Hi, could you open Google Chrome right now?",
            "Yo, just open Google real quick!",
            "OK, would you open up Google Chrome, thanks!",
            "Okay, will you go ahead and open Chrome, thank you?",
            "Alright, hey SkyStrike, open Chrome, buddy.",
            "SkyStrike, open Google quickly please?",
            "Hey, please just go ahead and open up Google Chrome for me, thanks!",
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::LaunchApp {
                    target: "chrome".into()
                }),
                "{phrase}"
            );
        }

        // Trailing "for me" now resolves standalone editing/media commands.
        assert_eq!(
            match_instant("redo for me", &ctx),
            Some(ActionCommand::Press {
                combo: "ctrl+y".into()
            })
        );
        assert_eq!(
            match_instant("previous song for me", &ctx),
            Some(ActionCommand::MediaKey {
                action: MediaAction::Prev
            })
        );
        assert_eq!(
            match_instant("Hey, stop for me. Thanks!", &ctx),
            Some(ActionCommand::Done {
                summary: "Stopped.".into()
            })
        );

        // Dictation payloads keep polite/punctuation words intact.
        assert_eq!(
            match_instant("Hey, please type \"please thanks buddy!\"", &ctx),
            Some(ActionCommand::Type {
                text: "please thanks buddy!".into()
            })
        );

        // Unknown apps pass through cleanly for dynamic AppIndex fuzzy matching.
        for (phrase, expected) in [
            ("open up Blender", "Blender"),
            ("open obs", "obs"),
            ("open photoshop", "photoshop"),
            ("open path of exile", "path of exile"),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::LaunchApp {
                    target: expected.into()
                }),
                "{phrase}"
            );
        }
    }

    #[test]
    fn matches_websites_domains_and_web_searches() {
        let ctx = InstantContext::default();
        for (phrase, expected_url) in [
            ("open youtube", "https://www.youtube.com"),
            ("open gmail", "https://mail.google.com"),
            ("open mail", "https://mail.google.com"),
            ("open github", "https://github.com"),
            ("open reddit", "https://www.reddit.com"),
            ("open twitch", "https://www.twitch.tv"),
            ("open twitter", "https://x.com"),
            ("open x", "https://x.com"),
            ("open chatgpt", "https://chatgpt.com"),
            ("open amazon", "https://www.amazon.com"),
            ("open netflix", "https://www.netflix.com"),
            ("open reddit.com", "https://reddit.com"),
            ("open maxroll.gg", "https://maxroll.gg"),
            ("open docs.dev", "https://docs.dev"),
            ("open rust-lang.org", "https://rust-lang.org"),
            ("open example.net", "https://example.net"),
            ("open linear.io", "https://linear.io"),
            ("open kick.tv", "https://kick.tv"),
            ("open openai.ai", "https://openai.ai"),
            (
                "google path of exile 2",
                "https://www.google.com/search?q=path+of+exile+2",
            ),
            (
                "search google for rust async",
                "https://www.google.com/search?q=rust+async",
            ),
            (
                "look up tokio spawn",
                "https://www.google.com/search?q=tokio+spawn",
            ),
            (
                "search the web for C++ & Rust?",
                "https://www.google.com/search?q=C%2B%2B+%26+Rust",
            ),
            ("google café", "https://www.google.com/search?q=caf%C3%A9"),
            (
                "search youtube for rust tutorial",
                "https://www.youtube.com/results?search_query=rust+tutorial",
            ),
            (
                "youtube lo-fi beats",
                "https://www.youtube.com/results?search_query=lo-fi+beats",
            ),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::OpenUrl {
                    url: expected_url.into()
                }),
                "{phrase}"
            );
        }

        // Bare "search" stays Ctrl+F and bare "google" / "youtube" never emit empty searches.
        assert_eq!(
            match_instant("search", &ctx),
            Some(ActionCommand::Press {
                combo: "Ctrl+F".into()
            })
        );
        assert_eq!(match_instant("google", &ctx), None);
        assert_eq!(match_instant("youtube", &ctx), None);
        assert_eq!(match_instant("search google for", &ctx), None);
        assert_eq!(match_instant("look up", &ctx), None);
        assert_eq!(match_instant("open .com", &ctx), None);
        // Switching to a website name still focuses the window.
        assert_eq!(
            match_instant("switch to reddit", &ctx),
            Some(ActionCommand::FocusWindow {
                title: "reddit".into()
            })
        );

        // Fast-shortcut safety: navigation/apps fire at 260 ms, searches wait for full query.
        for safe in [
            "open up Google Chrome for me",
            "open reddit.com",
            "open youtube",
        ] {
            let cmd = match_instant(safe, &ctx).expect("match");
            assert!(is_fast_shortcut_safe(safe, &cmd), "{safe}");
        }
        for deferred in [
            "search google for rust async",
            "search youtube for rust tutorial",
            "search the web for weather",
            "google path of exile 2",
            "look up tokio spawn",
            "youtube lo-fi beats",
        ] {
            let cmd = match_instant(deferred, &ctx).expect("match");
            assert!(!is_fast_shortcut_safe(deferred, &cmd), "{deferred}");
        }
    }

    #[test]
    fn spoken_wheel_is_bounded_and_rejects_compounds() {
        let ctx = InstantContext::default();
        for (phrase, dy) in [
            ("Scroll down twice.", -240),
            ("scroll the page down three times", -360),
            ("scroll back up a little more", 240),
            ("scroll a bit down", -240),
            ("scroll up another two notches", 240),
            ("go down a little", -240),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::Scroll {
                    x: None,
                    y: None,
                    dx: 0,
                    dy
                }),
                "{phrase}"
            );
        }
        for phrase in [
            "scroll down until you see dogs",
            "scroll down and click agree",
            "scroll up three pages then left",
            "do not scroll down",
            "scroll down in another app",
        ] {
            assert!(spoken_wheel_request(phrase).is_none(), "{phrase}");
        }
    }
    #[test]
    fn browser_scroll_extent_recognizes_whole_utterances() {
        let ctx = InstantContext {
            active_app: Some("chrome.exe".into()),
            ..Default::default()
        };
        for (request, key) in [
            ("scroll down to the bottom", "end"),
            ("Can you scroll down all the way to the bottom?", "end"),
            (
                "I want to scroll down all the way to the bottom of this page.",
                "end",
            ),
            ("Scroll the page all the way down", "end"),
            ("scroll down, all the way", "end"),
            ("Go all the way down to the very bottom", "end"),
            ("Please scroll up to the top of the page", "home"),
            ("Scroll all the way back up", "home"),
            ("Scroll up all the way to the top", "home"),
            (
                "Can you scroll down more? I want to scroll down all the way to the bottom.",
                "end",
            ),
        ] {
            let cmd = ActionCommand::Press { combo: key.into() };
            assert_eq!(match_instant(request, &ctx), Some(cmd.clone()), "{request}");
            assert!(is_fast_shortcut_safe(request, &cmd));
        }
        for phrase in [
            "scroll down to comments",
            "scroll down to the bottom row",
            "do not scroll to the bottom",
            "scroll up to the bottom",
            "scroll down and click save",
            "scroll down until you find the bottom",
            "scroll down more? I want to scroll up to the top",
            "scroll to the bottom and send",
        ] {
            assert_eq!(match_instant(phrase, &ctx), None, "{phrase}");
        }
        for (phrase, dy) in [
            ("scroll down", -600),
            ("can you scroll down more?", -960),
            ("scroll down some more", -960),
            ("I want to scroll up", 600),
            ("scroll down a little more", -240),
            ("scroll down two notches", -240),
        ] {
            assert!(
                matches!(match_instant(phrase,&ctx), Some(ActionCommand::Scroll{dy:y,..}) if y==dy),
                "{phrase}"
            );
        }
    }
    #[test]
    fn matches_natural_scroll_and_tab_phrasing() {
        let ctx = InstantContext::default();
        for (phrase, expected_dy) in [
            ("scroll down slowly", -24),
            ("slowly scroll down", -24),
            ("scroll up slowly", 24),
            ("scroll down gently", -24),
            ("auto scroll down", -24),
            ("keep scrolling down", -24),
            ("Can you scroll down slowly in uh Gmail?", -24),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::AutoScroll {
                    dy_per_tick: expected_dy,
                    interval_ms: 33,
                }),
                "{phrase}"
            );
        }
        assert!(is_stop_command("stop scrolling"));
        assert!(is_stop_command("pause scrolling"));
        for (phrase, expected_dy) in [
            ("scroll down slightly", -120),
            ("scroll down a tiny bit", -120),
            ("scroll down a little", -240),
            ("scroll down a bit", -240),
            ("scroll down a little bit", -240),
            ("scroll up a little", 240),
            ("scroll up a bit", 240),
            ("scroll down a lot", -960),
            ("scroll down fast", -960),
            ("scroll way down", -960),
            ("scroll up a lot", 960),
            ("scroll down", -360),
            ("Can you scroll down in uh Gmail?", -360),
            ("scroll down on this page", -360),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::Scroll {
                    x: None,
                    y: None,
                    dx: 0,
                    dy: expected_dy
                }),
                "{phrase}"
            );
        }

        assert_eq!(
            match_instant("scroll left slowly", &ctx),
            Some(ActionCommand::Scroll {
                x: None,
                y: None,
                dx: -120,
                dy: 0
            })
        );
        assert_eq!(
            match_instant("scroll to the bottom", &ctx),
            Some(ActionCommand::Press {
                combo: "end".into()
            })
        );
        assert_eq!(
            match_instant("scroll all the way up", &ctx),
            Some(ActionCommand::Press {
                combo: "home".into()
            })
        );
        assert_eq!(
            match_instant("set volume to 50%", &ctx),
            Some(ActionCommand::SetVolume { percent: 50 })
        );
        assert_eq!(
            match_instant("maximize", &ctx),
            Some(ActionCommand::WindowSnap {
                direction: SnapDirection::Maximize
            })
        );
        assert_eq!(
            match_instant("focus blender", &ctx),
            Some(ActionCommand::FocusWindow {
                title: "blender".into()
            })
        );
        assert_eq!(
            match_instant("switch to monitor 2", &ctx),
            Some(ActionCommand::SwitchMonitor { index: 2 })
        );
        assert_eq!(
            match_instant("louder", &ctx),
            Some(ActionCommand::Press {
                combo: "volume_up".into()
            })
        );
        assert_eq!(
            match_instant("pause the video", &ctx),
            Some(ActionCommand::MediaKey {
                action: MediaAction::PlayPause
            })
        );
        assert_eq!(
            match_instant("fullscreen", &ctx),
            Some(ActionCommand::Press {
                combo: "f11".into()
            })
        );

        for phrase in ["close tab", "close this tab", "close the tab"] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::Press {
                    combo: "ctrl+w".into()
                }),
                "{phrase}"
            );
        }
    }

    #[test]
    fn split_leading_live_clause_handles_streaming_clauses_safely() {
        let ctx = InstantContext::default();
        assert_eq!(
            split_leading_live_clause("Hey, open up Chrome and search for Path of Exile", &ctx),
            Some((
                ActionCommand::LaunchApp {
                    target: "chrome".into()
                },
                "search for Path of Exile".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("open up Blender, then click New", &ctx),
            Some((
                ActionCommand::LaunchApp {
                    target: "Blender".into()
                },
                "click New".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("open up Chrome, and then search for rust", &ctx),
            Some((
                ActionCommand::LaunchApp {
                    target: "chrome".into()
                },
                "search for rust".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("scroll down and click login", &ctx),
            Some((
                ActionCommand::Scroll {
                    x: None,
                    y: None,
                    dx: 0,
                    dy: -360
                },
                "click login".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("open reddit.com and scroll down", &ctx),
            Some((
                ActionCommand::OpenUrl {
                    url: "https://reddit.com".into()
                },
                "scroll down".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("switch to Discord and send hello", &ctx),
            Some((
                ActionCommand::FocusWindow {
                    title: "Discord".into()
                },
                "send hello".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("Open Chrome AND search for cats and dogs", &ctx),
            Some((
                ActionCommand::LaunchApp {
                    target: "chrome".into()
                },
                "search for cats and dogs".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("open up Chrome for me, click New", &ctx),
            Some((
                ActionCommand::LaunchApp {
                    target: "chrome".into()
                },
                "click New".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("maximize window and draw a house", &ctx),
            Some((
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Maximize
                },
                "draw a house".into()
            ))
        );
        assert_eq!(
            split_leading_live_clause("snap window left, then open notes", &ctx),
            Some((
                ActionCommand::WindowSnap {
                    direction: SnapDirection::Left
                },
                "open notes".into()
            ))
        );

        // Negative cases: never split dictation, web searches, short remainders, or non-navigation commands.
        for blocked in [
            "",
            "type hello and world",
            "Hey, type hello and world",
            "google cats and dogs",
            "Hey, google cats and dogs",
            "search google for cats and dogs",
            "look up cats and dogs",
            "youtube cats and dogs",
            "open chrome and a",
            "open chrome and ",
            "copy and paste",
            "close tab and open settings",
            "stop, and open chrome",
            "hello, open chrome and click new",
        ] {
            assert_eq!(split_leading_live_clause(blocked, &ctx), None, "{blocked}");
        }
    }

    fn make_el(name: &str, control_type: &str, bounds: [i32; 4]) -> crate::UiElement {
        crate::UiElement {
            runtime_id: vec![],
            name: name.into(),
            control_type: control_type.into(),
            bounds,
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }
    }

    #[test]
    fn browser_voice_navigation_is_a_single_validated_destination() {
        let ctx = InstantContext::default();
        for (phrase, url) in [
            ("go to example.com", "https://example.com"),
            (
                "Hey SkyStrike. Can you go to example dot org?",
                "https://example.org",
            ),
            (
                "navigate to https://example.org/UpperCase?A=Test",
                "https://example.org/UpperCase?A=Test",
            ),
            ("open example.com/Case", "https://example.com/Case"),
            ("go to https://example.com/help", "https://example.com/help"),
        ] {
            assert_eq!(
                match_instant(phrase, &ctx),
                Some(ActionCommand::OpenUrl { url: url.into() }),
                "{phrase}"
            );
        }
        for phrase in [
            "go to http://example.com",
            "go to https://me@example.org",
            "go to 127.0.0.1",
            "go to https://localhost",
            "go to example.org then click something",
            "google cats and then open the first result",
            "search Google for keycaps and compare the results",
            "look up this on google",
            "don't go to example.com",
            "research this on Google",
        ] {
            assert!(
                !matches!(
                    match_instant(phrase, &ctx),
                    Some(ActionCommand::OpenUrl { .. })
                ),
                "{phrase}"
            );
        }
    }
    #[test]
    fn spoken_type_in_keeps_the_payload_and_quotes_are_literal() {
        let ctx = InstantContext::default();
        for (spoken, expected) in [
            ("Type in hello from Gerbs", "hello from Gerbs"),
            ("type \"in the morning.\"", "in the morning."),
            ("type in \"An Example!\"", "An Example!"),
        ] {
            assert_eq!(
                match_instant(spoken, &ctx),
                Some(ActionCommand::Type {
                    text: expected.into()
                })
            );
        }
        assert!(match_instant("type in the password box", &ctx).is_none());
    }
    #[test]
    fn browser_voice_scroll_preserves_whole_request() {
        let ctx = InstantContext::default();
        for (text, dy) in [
            ("Go scroll down", -360),
            ("Hey SkyStrike. Can you scroll up?", 360),
            ("Go ahead and scroll back up", 360),
            ("Sky Strike, go scroll the page down twice.", -240),
        ] {
            assert!(
                matches!(match_instant(text,&ctx),Some(ActionCommand::Scroll{dy:y,..}) if y==dy),
                "{text}"
            );
        }
        for text in [
            "go scroll down then click download",
            "don't go scroll up",
            "scroll up until you see options",
        ] {
            assert!(match_instant(text, &ctx).is_none(), "{text}");
        }
    }
    #[test]
    fn browser_voice_download_button_is_not_the_downloads_toolbar() {
        let toolbar = make_el("Downloads", "Button", [5, 5, 60, 30]);
        let page = make_el("Download", "Button", [55, 320, 160, 350]);
        let q = parse_ui_target_query("Click the download button").unwrap();
        assert!(
            resolve_ui_target_from_elements(&q, std::slice::from_ref(&toolbar)).is_none(),
            "singular matched toolbar"
        );
        assert_eq!(
            resolve_ui_target_from_elements(&q, &[toolbar.clone(), page.clone()])
                .unwrap()
                .element,
            page
        );
        assert!(resolve_ui_target_from_elements(&q, &[page.clone(), page.clone()]).is_none());
        let q = parse_ui_target_query("click downloads").unwrap();
        assert_eq!(
            resolve_ui_target_from_elements(&q, &[toolbar.clone(), page])
                .unwrap()
                .element,
            toolbar
        );
    }

    #[test]
    fn parses_point_and_click_ui_target_queries() {
        for (phrase, expected_target) in [
            ("hey you see that search bar?", "search bar"),
            ("do you see that search bar?", "search bar"),
            ("see that refresh button?", "refresh button"),
            ("where is the settings button?", "settings button"),
            ("where's the address bar?", "address bar"),
            ("show me the bookmarks button", "bookmarks button"),
            ("circle the search bar", "search bar"),
            ("highlight the back button", "back button"),
            ("point to the new tab button", "new tab button"),
            ("point at the mute button", "mute button"),
        ] {
            assert_eq!(
                parse_ui_target_query(phrase),
                Some(UiTargetQuery {
                    verb: UiTargetVerb::Point,
                    target_phrase: expected_target.into(),
                    confirm_followup: false,
                }),
                "{phrase}"
            );
        }

        for (phrase, expected_target) in [
            ("click the settings button", "settings button"),
            ("click on the back button", "back button"),
            ("click refresh", "refresh"),
            ("tap downloads", "downloads"),
            ("press the Settings button", "Settings"),
        ] {
            assert_eq!(
                parse_ui_target_query(phrase),
                Some(UiTargetQuery {
                    verb: UiTargetVerb::Click,
                    target_phrase: expected_target.into(),
                    confirm_followup: false,
                }),
                "{phrase}"
            );
        }

        // Reject compound sentences, pronouns, number badges, and bare confirm follow-ups.
        for rejected in [
            "",
            "click it",
            "click that",
            "click here",
            "click that one",
            "click 5",
            "click #4",
            "click number 3",
            "click the settings button and scroll down",
            "click search then type hello",
            "click refresh after it loads",
            "press enter",
            "yes",
            "yeah",
            "yep",
            "that one",
            "yes click it",
            "you see that?",
        ] {
            assert_eq!(parse_ui_target_query(rejected), None, "{rejected}");
        }
    }

    #[test]
    fn recognizes_deictic_confirm_click_followups() {
        for ok in [
            "yes",
            "Yes.",
            "yeah",
            "yep!",
            "that one",
            "click it",
            "yes click it",
            "yes, click it!",
            "click that one",
            "hey, yeah",
            "yes please",
        ] {
            assert!(is_deictic_confirm_click(ok), "{ok}");
        }
        for nope in [
            "",
            "no",
            "nope",
            "cancel",
            "maybe",
            "not that one",
            "yes delete it",
            "click the settings button",
            "yes and scroll down",
        ] {
            assert!(!is_deictic_confirm_click(nope), "{nope}");
        }
    }

    #[test]
    fn resolves_search_bar_and_role_synonyms_over_hot_uia() {
        let browser_elements = vec![
            make_el("Back", "Button", [12, 48, 44, 80]),
            make_el("Forward", "Button", [48, 48, 80, 80]),
            make_el("Reload", "Button", [84, 48, 116, 80]),
            make_el("Address and search bar", "Edit", [130, 48, 920, 80]),
            make_el("Search", "Button", [924, 48, 960, 80]),
            make_el("Settings", "Button", [970, 48, 1002, 80]),
            make_el("Search comments", "Edit", [130, 680, 600, 720]),
        ];

        let q = parse_ui_target_query("hey you see that search bar?").unwrap();
        let resolved = resolve_ui_target_from_elements(&q, &browser_elements).expect("search bar");
        assert_eq!(resolved.verb, UiTargetVerb::Point);
        assert_eq!(resolved.element.name, "Address and search bar");
        assert!(resolved.score >= 0.72, "score={}", resolved.score);
        assert!(resolved.margin >= 0.14, "margin={}", resolved.margin);

        let q = parse_ui_target_query("circle the search bar").unwrap();
        let resolved = resolve_ui_target_from_elements(&q, &browser_elements).expect("circle");
        assert_eq!(resolved.element.name, "Address and search bar");

        let q = parse_ui_target_query("click the settings button").unwrap();
        let resolved = resolve_ui_target_from_elements(&q, &browser_elements).expect("settings");
        assert_eq!(resolved.verb, UiTargetVerb::Click);
        assert_eq!(resolved.element.name, "Settings");
        assert!(resolved.score >= 0.72);
        assert!(resolved.margin >= 0.14);

        let q = parse_ui_target_query("click refresh").unwrap();
        let resolved = resolve_ui_target_from_elements(&q, &browser_elements).expect("refresh");
        assert_eq!(resolved.element.name, "Reload");
    }

    #[test]
    fn fails_closed_on_destructive_clicks_ambiguity_passwords_and_disabled() {
        let elements = vec![
            make_el("Delete", "Button", [100, 100, 180, 132]),
            make_el("Delete draft", "Button", [200, 100, 300, 132]),
            make_el("Buy Now", "Button", [320, 100, 420, 132]),
            make_el("Sign out", "MenuItem", [440, 100, 520, 132]),
            make_el("Display settings", "Button", [540, 100, 680, 132]),
            make_el("Open", "Button", [100, 200, 160, 232]),
            make_el("Open", "Button", [200, 200, 260, 232]),
            crate::UiElement {
                runtime_id: vec![],
                name: "Secret".into(),
                control_type: "Edit".into(),
                bounds: [100, 300, 260, 332],
                is_enabled: true,
                is_password: true,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            crate::UiElement {
                runtime_id: vec![],
                name: "DisabledBtn".into(),
                control_type: "Button".into(),
                bounds: [100, 400, 200, 432],
                is_enabled: false,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
            make_el("ZeroBounds", "Button", [100, 500, 100, 532]),
        ];

        // Destructive Click queries must abstain (return None).
        for cmd in ["click delete", "click the buy now button", "click sign out"] {
            let q = parse_ui_target_query(cmd).unwrap();
            assert_eq!(
                resolve_ui_target_from_elements(&q, &elements),
                None,
                "{cmd}"
            );
        }

        // Point CAN circle destructive targets safely.
        let q = parse_ui_target_query("circle the delete button").unwrap();
        let resolved = resolve_ui_target_from_elements(&q, &elements).expect("circle delete");
        assert_eq!(resolved.verb, UiTargetVerb::Point);
        assert_eq!(resolved.element.name, "Delete");

        // "Display settings" must NOT falsely trip the "pay" destructive rule.
        let q = parse_ui_target_query("click display settings").unwrap();
        assert_eq!(
            resolve_ui_target_from_elements(&q, &elements)
                .expect("display settings")
                .element
                .name,
            "Display settings"
        );

        // Duplicate/ambiguous buttons must abstain (margin < 0.14).
        let q = parse_ui_target_query("click open").unwrap();
        assert_eq!(resolve_ui_target_from_elements(&q, &elements), None);

        // Password fields are blocked for Click, allowed for Point.
        let q_click = parse_ui_target_query("click secret").unwrap();
        assert_eq!(resolve_ui_target_from_elements(&q_click, &elements), None);
        let q_point = parse_ui_target_query("circle secret").unwrap();
        assert_eq!(
            resolve_ui_target_from_elements(&q_point, &elements)
                .expect("point secret")
                .element
                .name,
            "Secret"
        );

        // Disabled and zero-bounds elements are never matched.
        for cmd in ["circle disabledbtn", "circle zerobounds"] {
            let q = parse_ui_target_query(cmd).unwrap();
            assert_eq!(
                resolve_ui_target_from_elements(&q, &elements),
                None,
                "{cmd}"
            );
        }

        // confirm_followup query never resolves against elements directly.
        let follow = UiTargetQuery {
            verb: UiTargetVerb::Click,
            target_phrase: String::new(),
            confirm_followup: true,
        };
        assert_eq!(resolve_ui_target_from_elements(&follow, &elements), None);
    }

    #[test]
    fn voice_preemption_and_close_out_of_app_cancel_busy_tasks_immediately() {
        let ctx = InstantContext::default();
        assert_eq!(
            match_instant("close out of paint", &ctx),
            Some(ActionCommand::CloseWindow {
                title: "Paint".into()
            })
        );
        assert_eq!(
            match_instant("hey can you exit blender please", &ctx),
            Some(ActionCommand::CloseWindow {
                title: "Blender".into()
            })
        );
        assert_eq!(
            match_instant("take a screenshot", &ctx),
            Some(ActionCommand::Press {
                combo: "win+shift+s".into()
            })
        );
        assert_eq!(
            match_instant("take a screenshot and put it on paint", &ctx),
            None
        );

        assert!(is_stop_command("stop painting"));
        assert!(is_stop_command("i don't want to paint anymore"));
        assert!(is_stop_command("forget it"));
        assert!(is_stop_command("cancel that"));

        assert_eq!(
            detect_busy_preemption(
                "close out of paint i don't want to paint anymore",
                Some("mspaint.exe")
            ),
            Some(PreemptIntent::PreemptAndRun("close out of paint".into()))
        );
        assert_eq!(
            detect_busy_preemption("stop painting and open chrome", Some("mspaint.exe")),
            Some(PreemptIntent::PreemptAndRun("open chrome".into()))
        );
        assert_eq!(
            detect_busy_preemption("close out of paint", Some("mspaint.exe")),
            Some(PreemptIntent::PreemptAndRun("close Paint".into()))
        );
        assert_eq!(
            detect_busy_preemption("never mind, open discord", Some("mspaint.exe")),
            Some(PreemptIntent::PreemptAndRun("open discord".into()))
        );
        assert_eq!(
            detect_busy_preemption("i don't want to paint anymore", Some("mspaint.exe")),
            Some(PreemptIntent::StopOnly)
        );
        // Normal follow-up commands stay queued rather than preempting.
        assert_eq!(
            detect_busy_preemption("open chrome", Some("mspaint.exe")),
            None
        );
    }
    #[test]
    fn direct_glide_is_a_whole_instruction_only() {
        let ctx = InstantContext::default();
        for t in [
            "Scroll down.",
            "Hey SkyStrike, can you scroll down?",
            "keep scrolling down",
            "Scroll down, until I say stop.",
            "continuously scroll down on this page",
            "Scroll down a little bit at a time until I say stop",
            "Scroll down in steps",
            "start scrolling down",
            "scroll the page down",
            "I want you to scroll down continuously until I tell you to stop",
        ] {
            assert!(!is_stop_command(t), "{t}");
            assert!(
                matches!(
                    desktop_scroll(t, &ctx),
                    Some(ActionCommand::AutoScroll {
                        dy_per_tick: -120,
                        interval_ms: 800
                    })
                ),
                "{t}"
            );
        }
        for t in [
            "Don't scroll down",
            "scroll down and click",
            "scroll down until you see it",
            "scroll down once",
            "scroll down two pages",
            "scroll down all the way to the bottom",
            "scroll down more",
            "stop scrolling",
            "type scroll down",
            "keep going",
            "scroll up in gmail",
            "a little more",
            "scroll down a bit",
            "scroll up then stop",
        ] {
            assert!(desktop_scroll(t, &ctx).is_none(), "{t}");
        }
        assert!(matches!(
            desktop_scroll("scroll up slowly", &ctx),
            Some(ActionCommand::AutoScroll {
                dy_per_tick: 120,
                interval_ms: 1400
            })
        ));
        assert!(matches!(
            match_instant("scroll down once", &ctx),
            Some(ActionCommand::Scroll { dy: -120, .. })
        ));
        let mut recent = InstantContext {
            now_secs: 24.99,
            last_scroll: Some((10.0, 0, -360)),
            ..ctx
        };
        assert!(matches!(
            desktop_scroll("scroll a little more", &recent),
            Some(ActionCommand::Scroll { dy: -200, .. })
        ));
        assert!(matches!(
            desktop_scroll("keep going", &recent),
            Some(ActionCommand::AutoScroll {
                dy_per_tick: -120,
                interval_ms: 800
            })
        ));
        recent.now_secs = 25.;
        assert!(desktop_scroll("keep going", &recent).is_none());
    }
}
