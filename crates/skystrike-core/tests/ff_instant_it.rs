//! Pure-Rust integration tests for `skystrike_core::ff_instant` verified against
//! `freefall/tests/test_instant.py`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use skystrike_core::ff_instant::{
    BROWSER_ONLY_SHORTCUTS, ClickButton, DEFAULT_NOTCHES, DisplayGeometry, FrameGeometry,
    INVALID_URL_MSG, InstantError, Intent, IntentKind, LINK_REFUSED_MSG, MAX_LINK_CHARS,
    MAX_NOTCHES, MAX_OPEN_CHARS, MAX_PAGES, MAX_TYPE_CHARS, MatchOptions, NOTCH_PX, PAGE_FRACTION,
    PATH_REFUSED_MSG, Platform, REPEAT_WINDOW_S, instant_link, is_browser, link_error,
    match_intent, normalize_key, normalize_key_for_platform, parse_combo, parse_combo_for_platform,
    plan, pointer_in_frame, quote, warmup,
};

fn opts_for(platform: Platform) -> MatchOptions<'static> {
    MatchOptions {
        platform: Some(platform),
        ..Default::default()
    }
}

fn browser_opts<'a>(platform: Platform, app: &'a str) -> MatchOptions<'a> {
    MatchOptions {
        platform: Some(platform),
        app: Some(app),
        ..Default::default()
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after UNIX_EPOCH")
            .as_nanos();
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!(
            "skystrike_ff_instant_it_{label}_{pid}_{nanos}_{seq}"
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn constants_and_platform_parsing_match_freefall_contract() {
    warmup();
    warmup();

    assert_eq!(REPEAT_WINDOW_S, 15.0);
    assert_eq!(NOTCH_PX, 120);
    assert_eq!(DEFAULT_NOTCHES, 3);
    assert_eq!(MAX_NOTCHES, 30);
    assert_eq!(MAX_OPEN_CHARS, 60);
    assert_eq!(MAX_LINK_CHARS, 200);
    assert_eq!(MAX_TYPE_CHARS, 2_000);
    assert_eq!(PAGE_FRACTION, 0.85);
    assert_eq!(MAX_PAGES, 10);
    assert_eq!(
        BROWSER_ONLY_SHORTCUTS,
        &["find", "back", "forward", "reload", "new_tab"]
    );

    assert_eq!(Platform::MacOs.as_str(), "macos");
    assert_eq!(Platform::Windows.as_str(), "windows");
    assert_eq!(Platform::Linux.as_str(), "linux");

    assert_eq!(Platform::from_str("macos"), Ok(Platform::MacOs));
    assert_eq!(Platform::from_str("windows"), Ok(Platform::Windows));
    assert_eq!(Platform::from_str("linux"), Ok(Platform::Linux));
    assert_eq!(
        Platform::from_str("MacOs"),
        Err(InstantError::UnknownPlatform("MacOs".to_owned()))
    );
    assert_eq!(
        Platform::from_str("freebsd"),
        Err(InstantError::UnknownPlatform("freebsd".to_owned()))
    );

    let local = Platform::local();
    assert_eq!(Platform::from_str(local.as_str()), Ok(local));
    assert_eq!(ClickButton::default(), ClickButton::Left);
}

#[test]
fn grammar_matches_all_freefall_reference_cases() {
    let mac = opts_for(Platform::MacOs);

    let cases: &[(&str, Intent)] = &[
        ("scroll down", Intent::scroll_px(0, 360)),
        ("Scroll up 5", Intent::scroll_px(0, -600)),
        ("scroll down by 2 notches", Intent::scroll_px(0, 240)),
        ("scroll down a bit", Intent::scroll_px(0, 120)),
        ("scroll up a lot", Intent::scroll_px(0, -960)),
        ("please scroll down.", Intent::scroll_px(0, 360)),
        ("Scroll down a full page", Intent::scroll_pages(1.0)),
        ("scroll down a page", Intent::scroll_pages(1.0)),
        ("scroll up one whole screen", Intent::scroll_pages(-1.0)),
        ("scroll down 2 pages", Intent::scroll_pages(2.0)),
        ("scroll down three pages", Intent::scroll_pages(3.0)),
        ("scroll up half a page", Intent::scroll_pages(-0.5)),
        ("page down", Intent::scroll_pages(1.0)),
        ("Page up.", Intent::scroll_pages(-1.0)),
        ("Another page, please", Intent::scroll_pages(1.0)),
        ("one more page", Intent::scroll_pages(1.0)),
        ("next tab", Intent::press(["control", "tab"])),
        (
            "go to the previous tab",
            Intent::press(["control", "shift", "tab"]),
        ),
        ("zoom in", Intent::press(["cmd", "="])),
        ("zoom out", Intent::press(["cmd", "-"])),
        ("press cmd+t", Intent::press(["cmd", "t"])),
        ("press\tcmd+t", Intent::press(["cmd", "t"])),
        ("press\u{00a0}cmd+t", Intent::press(["cmd", "t"])),
        (
            "press command shift t",
            Intent::press(["cmd", "shift", "t"]),
        ),
        ("press return", Intent::press(["return"])),
        ("click", Intent::click(ClickButton::Left, 1)),
        ("double click", Intent::click(ClickButton::Left, 2)),
        ("double\tclick", Intent::click(ClickButton::Left, 2)),
        ("right-click here", Intent::click(ClickButton::Right, 1)),
        ("right\u{00a0}click", Intent::click(ClickButton::Right, 1)),
        ("double  click", Intent::click(ClickButton::Left, 2)),
        ("right  click", Intent::click(ClickButton::Right, 1)),
        (
            "double\u{00a0}\u{00a0}click",
            Intent::click(ClickButton::Left, 2),
        ),
        ("right \t click", Intent::click(ClickButton::Right, 1)),
        ("double \u{00a0} click", Intent::click(ClickButton::Left, 2)),
        ("right\u{2003}click", Intent::click(ClickButton::Right, 1)),
        ("type hello world", Intent::type_text("hello world")),
        (
            r#"type "see you at 5, ok""#,
            Intent::type_text("see you at 5, ok"),
        ),
        ("type\thello", Intent::type_text("hello")),
        ("type\u{00a0}hello", Intent::type_text("hello")),
        ("open Safari", Intent::open("Safari", false)),
        ("open\tSafari", Intent::open("Safari", false)),
        ("open\u{00a0}Safari", Intent::open("Safari", false)),
        (
            "open the Downloads folder",
            Intent::open("Downloads", false),
        ),
        (
            "open System Settings",
            Intent::open("System Settings", false),
        ),
        ("open ~/Projects", Intent::open("~/Projects", false)),
    ];

    for (text, expected) in cases {
        assert_eq!(
            match_intent(text, &mac).as_ref(),
            Some(expected),
            "input: {text:?}"
        );
    }

    // Polite wrappers and additional scroll/click/type phrasings.
    assert_eq!(
        match_intent("hey freefall, can you scroll down more, please!", &mac),
        Some(Intent::scroll_px(0, DEFAULT_NOTCHES * NOTCH_PX))
    );
    assert_eq!(
        match_intent("could you scroll up a little bit", &mac),
        Some(Intent::scroll_px(0, -NOTCH_PX))
    );
    assert_eq!(
        match_intent("scroll down 4 steps", &mac),
        Some(Intent::scroll_px(0, 4 * NOTCH_PX))
    );
    assert_eq!(
        match_intent("scroll up 3 lines", &mac),
        Some(Intent::scroll_px(0, -3 * NOTCH_PX))
    );
    assert_eq!(
        match_intent("scroll down 30 times", &mac),
        Some(Intent::scroll_px(0, MAX_NOTCHES * NOTCH_PX))
    );
    assert_eq!(
        match_intent("click there", &mac),
        Some(Intent::click(ClickButton::Left, 1))
    );
    assert_eq!(
        match_intent("double-click that", &mac),
        Some(Intent::click(ClickButton::Left, 2))
    );
    assert_eq!(
        match_intent("type “smart quoted”", &mac),
        Some(Intent::type_text("smart quoted"))
    );
    assert_eq!(
        match_intent("type 'single quoted'", &mac),
        Some(Intent::type_text("single quoted"))
    );
}

#[test]
fn grammar_rejects_compound_tasky_and_boundary_inputs() {
    let opts = MatchOptions::default();

    for text in [
        "find the cheapest flight to Lisbon",
        "open settings and turn on dark mode",
        "open the file in Preview",
        "type a reply to Anna",
        "type thanks, see you then",
        "press the blue button",
        "scroll down and click buy",
        "scroll down 500",
        "scroll down 0",
        "scroll down 31",
        "scroll down 0 pages",
        "scroll down 11 pages",
        "click the Send button",
        "again",
        "a little more",
        "another",
        "another one",
        "scroll down 40 pages",
        "scroll down a page and click the link",
        "go to the next page of results",
        "another tab",
        "open tab",
        "open window",
        "open it",
        "open this",
        "open that",
        "open up",
        "open new tab",
        "open a new tab",
        "open one two three four five",
        "press a b c d e f",
        "type \"\"",
        "type 'hello\nworld'",
        "scroll down\nscroll up",
        "",
        "   ",
        "type",
        "open",
        "press",
    ] {
        assert_eq!(match_intent(text, &opts), None, "must reject: {text:?}");
    }

    // Open name boundary: 60 chars accepted, 61 chars rejected.
    let ok_name = "A".repeat(MAX_OPEN_CHARS);
    assert_eq!(
        match_intent(&format!("open {ok_name}"), &opts),
        Some(Intent::open(ok_name, false))
    );
    let too_long_name = "A".repeat(MAX_OPEN_CHARS + 1);
    assert_eq!(match_intent(&format!("open {too_long_name}"), &opts), None);

    // Type length boundary: 2000 chars accepted, 2001 chars rejected.
    let ok_body = "x".repeat(MAX_TYPE_CHARS);
    assert_eq!(
        match_intent(&format!("type \"{ok_body}\""), &opts),
        Some(Intent::type_text(ok_body))
    );
    let too_long_body = "x".repeat(MAX_TYPE_CHARS + 1);
    assert_eq!(
        match_intent(&format!("type \"{too_long_body}\""), &opts),
        None
    );

    // Non-printable / invisible Unicode characters in `type` are rejected.
    for bad in [
        "type \"hi\x07\"",
        "type \"hi\u{200b}there\"",
        "type \"a\u{00a0}b\"",
    ] {
        assert_eq!(match_intent(bad, &opts), None, "must reject: {bad:?}");
    }
}

#[test]
fn strip_only_separators_of_trailing_words_and_padded_requests_are_fast() {
    let opts = opts_for(Platform::MacOs);

    for gap in [" \t\u{00a0}".to_owned(), " ".repeat(600)] {
        assert_eq!(
            match_intent(&format!("open my Rain  Notes{gap}APP,{gap}Please.!"), &opts),
            Some(Intent::open("Rain  Notes", false))
        );
        assert_eq!(
            match_intent(
                &format!("open the Downloads{gap}folder{gap}application"),
                &opts
            ),
            Some(Intent::open("Downloads", false))
        );
        assert_eq!(
            match_intent(&format!("press the ctrl+t{gap}keys{gap}please"), &opts),
            Some(Intent::press(["control", "t"]))
        );
        assert_eq!(
            match_intent(&format!("type \"hello  there\"{gap}please"), &opts),
            Some(Intent::type_text("hello  there"))
        );
        assert_eq!(
            match_intent(&format!("scroll down,,{gap}please!"), &opts),
            None
        );
    }

    // Padded 1900-space requests must complete well within the 50 ms Freefall budget.
    warmup();
    let big_gap = " ".repeat(1900);
    let mut best_ms = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        assert_eq!(
            match_intent(&format!("type \"A{big_gap}B\""), &opts),
            Some(Intent::type_text(format!("A{big_gap}B")))
        );
        assert_eq!(
            match_intent(&format!("press ctrl{big_gap}t"), &opts),
            Some(Intent::press(["control", "t"]))
        );
        assert_eq!(
            match_intent(&format!("open Downloads{big_gap}folder"), &opts),
            Some(Intent::open("Downloads", false))
        );
        assert_eq!(
            match_intent(&format!("open Notes{big_gap}and type hello"), &opts),
            None
        );
        assert_eq!(
            match_intent(&format!("scroll down,{big_gap}please continue"), &opts),
            None
        );
        best_ms = best_ms.min(start.elapsed().as_secs_f64() * 1000.0);
    }
    assert!(
        best_ms < 50.0,
        "padded matching took {best_ms:.2} ms (budget < 50 ms)"
    );
}

#[test]
fn repeat_window_boundaries_and_scaling_math() {
    let last = Some((100.0, 0, 360));

    let again = match_intent(
        "again",
        &MatchOptions {
            last_scroll: last,
            now: Some(114.9),
            ..Default::default()
        },
    )
    .expect("within 15s window");
    assert_eq!(again.kind, IntentKind::Repeat);
    assert_eq!(again.scale, 1.0);
    assert_eq!(
        plan(&again, 200, 100, None).unwrap(),
        vec!["scroll 100 50 0 360"]
    );

    // Exact 15.0 s boundary is inclusive; 15.1 s and negative dt are rejected.
    assert!(
        match_intent(
            "again",
            &MatchOptions {
                last_scroll: last,
                now: Some(115.0),
                ..Default::default()
            }
        )
        .is_some()
    );
    assert_eq!(
        match_intent(
            "again",
            &MatchOptions {
                last_scroll: last,
                now: Some(115.1),
                ..Default::default()
            }
        ),
        None
    );
    assert_eq!(
        match_intent(
            "again",
            &MatchOptions {
                last_scroll: last,
                now: Some(99.9),
                ..Default::default()
            }
        ),
        None
    );
    assert_eq!(
        match_intent(
            "again",
            &MatchOptions {
                last_scroll: Some((100.0, 0, 0)),
                now: Some(101.0),
                ..Default::default()
            }
        ),
        None
    );
    assert_eq!(
        match_intent(
            "again",
            &MatchOptions {
                last_scroll: last,
                now: None,
                ..Default::default()
            }
        ),
        None
    );

    // Full-scale repeat variants.
    for phrase in [
        "once more",
        "one more time",
        "keep going",
        "keep scrolling",
        "scroll more",
        "more",
    ] {
        let rep = match_intent(
            phrase,
            &MatchOptions {
                last_scroll: Some((0.0, 0, -120)),
                now: Some(3.0),
                ..Default::default()
            },
        )
        .unwrap_or_else(|| panic!("expected repeat for {phrase:?}"));
        assert_eq!(rep.kind, IntentKind::Repeat);
        assert_eq!(rep.dy, -120);
        assert_eq!(rep.scale, 1.0);
    }

    // Half-scale repeat variants.
    for phrase in [
        "a little more",
        "little more",
        "a tiny bit more",
        "a bit more",
        "a wee bit more",
    ] {
        let more = match_intent(
            phrase,
            &MatchOptions {
                last_scroll: last,
                now: Some(101.0),
                ..Default::default()
            },
        )
        .unwrap_or_else(|| panic!("expected half-scale repeat for {phrase:?}"));
        assert_eq!(more.kind, IntentKind::Repeat);
        assert_eq!(more.scale, 0.5);
        assert_eq!(
            plan(&more, 200, 100, None).unwrap(),
            vec!["scroll 100 50 0 180"]
        );
    }

    // Half of a 40 px line stays clamped to 40 px in the same direction (vertical and horizontal).
    let neg_min = match_intent(
        "a bit more",
        &MatchOptions {
            last_scroll: Some((0.0, 0, -40)),
            now: Some(1.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        plan(&neg_min, 10, 10, None).unwrap(),
        vec!["scroll 5 5 0 -40"]
    );

    let horiz = match_intent(
        "a little more",
        &MatchOptions {
            last_scroll: Some((10.0, -50, 0)),
            now: Some(12.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        plan(&horiz, 100, 100, None).unwrap(),
        vec!["scroll 50 50 -40 0"]
    );
}

#[test]
fn page_scrolling_and_another_page_repeat_semantics() {
    let opts = opts_for(Platform::MacOs);

    let page = match_intent("Scroll down a full page", &opts).unwrap();
    assert_eq!(page.dy, 0);
    assert_eq!(page.pages, 1.0);
    assert_eq!(
        plan(&page, 1280, 800, None).unwrap(),
        vec!["scroll 640 400 0 680"]
    );
    assert_eq!(
        plan(
            &match_intent("scroll up 2 pages", &opts).unwrap(),
            1280,
            800,
            None
        )
        .unwrap(),
        vec!["scroll 640 400 0 -1360"]
    );
    assert_eq!(
        plan(
            &match_intent("scroll down half a page", &opts).unwrap(),
            1280,
            800,
            Some((10, 20))
        )
        .unwrap(),
        vec!["scroll 10 20 0 340"]
    );

    // Additional page-scroll phrasings (`go`/`move`, `half of a`, `four`/`five`/`10`, `entire`).
    assert_eq!(
        match_intent("go down half of a screen", &opts),
        Some(Intent::scroll_pages(0.5))
    );
    assert_eq!(
        match_intent("move up four entire pages", &opts),
        Some(Intent::scroll_pages(-4.0))
    );
    assert_eq!(
        match_intent("scroll down five pages", &opts),
        Some(Intent::scroll_pages(5.0))
    );
    assert_eq!(
        match_intent("scroll up by 10 screens", &opts),
        Some(Intent::scroll_pages(-10.0))
    );

    // Tiny frame height still clamps page scroll to at least one NOTCH_PX (120).
    assert_eq!(
        plan(&Intent::scroll_pages(1.0), 100, 50, None).unwrap(),
        vec!["scroll 50 25 0 120"]
    );
    assert_eq!(
        plan(&Intent::scroll_pages(-0.5), 100, 50, None).unwrap(),
        vec!["scroll 50 25 0 -120"]
    );

    // Within 15s of a scroll, "Another page, please" and "another one" repeat it.
    let up = match_intent(
        "Another page, please",
        &MatchOptions {
            last_scroll: Some((100.0, 0, -680)),
            now: Some(105.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(up.kind, IntentKind::Repeat);
    assert_eq!(
        plan(&up, 1280, 800, None).unwrap(),
        vec!["scroll 640 400 0 -680"]
    );

    let another_one = match_intent(
        "another one",
        &MatchOptions {
            last_scroll: Some((100.0, 0, 680)),
            now: Some(101.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(another_one.kind, IntentKind::Repeat);

    // After 15s: "another page" falls back to 1 page down; "another one" returns None.
    let late = match_intent(
        "another page",
        &MatchOptions {
            last_scroll: Some((100.0, 0, -680)),
            now: Some(130.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(late, Intent::scroll_pages(1.0));

    assert_eq!(
        match_intent(
            "another one",
            &MatchOptions {
                last_scroll: Some((100.0, 0, 680)),
                now: Some(130.0),
                ..Default::default()
            }
        ),
        None
    );
}

#[test]
fn platform_specific_zoom_tabs_and_key_normalization() {
    for (platform, zoom_in, zoom_out) in [
        (Platform::MacOs, ["cmd", "="], ["cmd", "-"]),
        (Platform::Windows, ["control", "="], ["control", "-"]),
        (Platform::Linux, ["control", "="], ["control", "-"]),
    ] {
        let opts = opts_for(platform);
        assert_eq!(match_intent("zoom in", &opts), Some(Intent::press(zoom_in)));
        assert_eq!(
            match_intent("zoom out", &opts),
            Some(Intent::press(zoom_out))
        );
        assert_eq!(
            match_intent("switch to the next tab", &opts),
            Some(Intent::press(["control", "tab"]))
        );
        assert_eq!(
            match_intent("prev tab", &opts),
            Some(Intent::press(["control", "shift", "tab"]))
        );
    }

    // Platform-specific `delete` mapping: macOS/Linux keep `delete`, Windows maps to `forwarddelete`.
    assert_eq!(
        normalize_key_for_platform("delete", Platform::MacOs),
        Some("delete".to_owned())
    );
    assert_eq!(
        normalize_key_for_platform("delete", Platform::Linux),
        Some("delete".to_owned())
    );
    assert_eq!(
        normalize_key_for_platform("delete", Platform::Windows),
        Some("forwarddelete".to_owned())
    );
    assert_eq!(
        match_intent("press the delete key", &opts_for(Platform::Windows)),
        Some(Intent::press(["forwarddelete"]))
    );
    assert_eq!(
        match_intent("press the delete key", &opts_for(Platform::MacOs)),
        Some(Intent::press(["delete"]))
    );

    // Key aliases and chords.
    for (raw, expected) in [
        ("⌘", "cmd"),
        ("Super", "cmd"),
        ("win", "cmd"),
        ("opt", "option"),
        ("⌥", "option"),
        ("alt", "option"),
        ("ctl", "control"),
        ("⌃", "control"),
        ("⇧", "shift"),
        ("↩", "return"),
        ("enter", "return"),
        ("esc", "escape"),
        ("backspace", "delete"),
        ("bksp", "delete"),
        ("del", "forwarddelete"),
        ("pgup", "pageup"),
        ("page_down", "pagedown"),
        ("arrowleft", "left"),
        ("spacebar", "space"),
        ("minus", "-"),
        ("equals", "="),
        ("plus", "+"),
        ("backtick", "`"),
        ("rightwin", "rightcmd"),
        ("rightalt", "rightoption"),
        ("rightctrl", "rightcontrol"),
    ] {
        assert_eq!(
            normalize_key_for_platform(raw, Platform::MacOs).as_deref(),
            Some(expected),
            "alias {raw:?}"
        );
    }

    assert_eq!(
        parse_combo_for_platform("cmd++", Platform::MacOs),
        Some(vec!["cmd".to_owned(), "+".to_owned()])
    );
    assert_eq!(
        parse_combo_for_platform("ctrl + shift + t", Platform::Windows),
        Some(vec![
            "control".to_owned(),
            "shift".to_owned(),
            "t".to_owned()
        ])
    );
    assert_eq!(parse_combo_for_platform("", Platform::MacOs), None);
    assert_eq!(parse_combo_for_platform("+", Platform::MacOs), None);
    assert_eq!(parse_combo_for_platform("cmd++t", Platform::MacOs), None);
    assert_eq!(
        parse_combo_for_platform("cmd+unknown", Platform::MacOs),
        None
    );

    // Local platform wrappers agree with explicit Platform::local().
    let local = Platform::local();
    assert_eq!(
        normalize_key("delete"),
        normalize_key_for_platform("delete", local)
    );
    assert_eq!(
        parse_combo("ctrl+delete"),
        parse_combo_for_platform("ctrl+delete", local)
    );
}

#[test]
fn browser_detection_and_browser_gated_shortcuts_english_and_spanish() {
    for app in [
        "Safari",
        "Safari Technology Preview",
        "Google Chrome",
        "Google Chrome Canary",
        "chrome.exe",
        "Chromium",
        "Firefox",
        "Firefox Developer Edition",
        "Microsoft Edge",
        "msedge.exe",
        "Arc",
        "Brave",
        "Brave Browser",
        "Opera",
        "Vivaldi",
        "Orion",
        "Zen",
        "Zen Browser",
        "Tor Browser",
        "Mullvad Browser",
        "mullvad browser.exe",
        "LibreWolf",
        "Floorp",
        "Waterfox",
    ] {
        assert!(is_browser(Some(app)), "expected browser: {app:?}");
    }

    for app in [
        Some("Tor"),
        Some("Tor Browser Launcher"),
        Some("Mullvad"),
        Some("Mullvad VPN"),
        Some("Xcode"),
        Some("Mail"),
        Some("Visual Studio Code"),
        Some("Code"),
        Some("code.exe"),
        Some("Cursor"),
        Some("Finder"),
        Some("Arcade"),
        Some(""),
        None,
    ] {
        assert!(!is_browser(app), "expected non-browser: {app:?}");
    }

    // Browser-only shortcuts on macOS vs Windows/Linux.
    let safari = browser_opts(Platform::MacOs, "Safari");
    let edge_win = browser_opts(Platform::Windows, "msedge.exe");
    let ff_linux = browser_opts(Platform::Linux, "Firefox");

    for (phrase, mac_keys, non_mac_keys) in [
        ("find", ["cmd", "f"], ["control", "f"]),
        ("Open the find bar.", ["cmd", "f"], ["control", "f"]),
        ("search this page", ["cmd", "f"], ["control", "f"]),
        ("go back", ["cmd", "["], ["alt", "left"]),
        ("go back a page", ["cmd", "["], ["alt", "left"]),
        ("go forward", ["cmd", "]"], ["alt", "right"]),
        ("reload", ["cmd", "r"], ["control", "r"]),
        ("refresh this page", ["cmd", "r"], ["control", "r"]),
        ("open a new tab", ["cmd", "t"], ["control", "t"]),
        // Spanish NFC & NFD decomposed accents and inverted punctuation.
        ("¡Atrás!", ["cmd", "["], ["alt", "left"]),
        ("Atra\u{0301}s", ["cmd", "["], ["alt", "left"]),
        ("volver atrás", ["cmd", "["], ["alt", "left"]),
        ("regresar", ["cmd", "["], ["alt", "left"]),
        ("ir adelante", ["cmd", "]"], ["alt", "right"]),
        ("avanzar", ["cmd", "]"], ["alt", "right"]),
        ("Recarga la pa\u{0301}gina", ["cmd", "r"], ["control", "r"]),
        ("actualizar esta página", ["cmd", "r"], ["control", "r"]),
        ("Nueva pestan\u{0303}a", ["cmd", "t"], ["control", "t"]),
        ("abre una nueva pestaña", ["cmd", "t"], ["control", "t"]),
        (
            "buscar en esta pa\u{0301}gina",
            ["cmd", "f"],
            ["control", "f"],
        ),
        ("abre la barra de búsqueda", ["cmd", "f"], ["control", "f"]),
    ] {
        assert_eq!(
            match_intent(phrase, &safari),
            Some(Intent::press(mac_keys)),
            "macOS browser: {phrase:?}"
        );
        assert_eq!(
            match_intent(phrase, &edge_win),
            Some(Intent::press(non_mac_keys)),
            "Windows browser: {phrase:?}"
        );
        assert_eq!(
            match_intent(phrase, &ff_linux),
            Some(Intent::press(non_mac_keys)),
            "Linux browser: {phrase:?}"
        );
    }

    // Non-browser apps reject browser-only shortcuts and never fall through to `open`.
    let vscode = browser_opts(Platform::MacOs, "Visual Studio Code");
    let no_app = opts_for(Platform::MacOs);
    for opts in [&vscode, &no_app] {
        for phrase in [
            "Open the find bar.",
            "find",
            "go back",
            "go forward",
            "reload",
            "refresh",
            "new tab",
            "atrás",
        ] {
            assert_eq!(match_intent(phrase, opts), None, "{phrase:?}");
        }
    }

    // Undo works globally across browser, non-browser, and unknown app.
    for (opts, keys) in [
        (&vscode, ["cmd", "z"]),
        (&no_app, ["cmd", "z"]),
        (&edge_win, ["control", "z"]),
        (&ff_linux, ["control", "z"]),
    ] {
        for phrase in ["undo", "undo that", "deshacer", "deshacer eso"] {
            assert_eq!(
                match_intent(phrase, opts),
                Some(Intent::press(keys)),
                "{phrase:?}"
            );
        }
    }

    // Quoted words never trigger shortcuts; bare "forward" is not a shortcut; typed text is un-normalized.
    assert_eq!(match_intent("\"undo\"", &safari), None);
    assert_eq!(match_intent("“go back”", &safari), None);
    assert_eq!(match_intent("'reload'", &safari), None);
    assert_eq!(match_intent("forward", &safari), None);
    assert_eq!(match_intent("¡Deshaz eso!", &safari), None);

    for body in ["\u{2126}", "R = 4.7 k\u{2126}", "atra\u{0301}s"] {
        assert_eq!(
            match_intent(&format!("type {body}"), &safari),
            Some(Intent::type_text(body))
        );
        assert_eq!(
            match_intent(&format!("type \"{body}\""), &safari),
            Some(Intent::type_text(body))
        );
    }
}

#[test]
fn switch_to_app_and_not_an_app_filtering() {
    let opts = opts_for(Platform::MacOs);

    assert_eq!(
        match_intent("switch to Safari", &opts),
        Some(Intent::open("Safari", true))
    );
    assert_eq!(
        match_intent("please switch to Visual Studio Code", &opts),
        Some(Intent::open("Visual Studio Code", true))
    );
    assert_eq!(
        match_intent("switch to the next tab", &opts),
        Some(Intent::press(["control", "tab"]))
    );

    for rejected in [
        "switch to dark mode",
        "switch to light theme",
        "switch to incognito",
        "switch to the other window",
        "switch to fullscreen",
        "switch to dry-run",
        "switch to profile",
        "switch to example.com",
        "switch to ~/Projects",
    ] {
        assert_eq!(
            match_intent(rejected, &opts),
            None,
            "must reject: {rejected:?}"
        );
    }
}

#[test]
fn open_links_tld_gating_trailing_period_and_validation() {
    let opts = opts_for(Platform::MacOs);

    // instant_link direct checks.
    assert_eq!(
        instant_link("example.com"),
        Some("https://example.com".to_owned())
    );
    assert_eq!(
        instant_link("sub.example.co.uk:8443/docs?a=1#top"),
        Some("https://sub.example.co.uk:8443/docs?a=1#top".to_owned())
    );
    assert_eq!(
        instant_link("https://example.com/a"),
        Some("https://example.com/a".to_owned())
    );
    assert_eq!(
        instant_link("mailto:ada@example.com"),
        Some("mailto:ada@example.com".to_owned())
    );
    assert_eq!(instant_link("foo.notatld"), None);
    assert_eq!(instant_link("com.apple.Safari"), None);
    assert_eq!(instant_link("org.mozilla.firefox"), None);
    assert_eq!(instant_link("io.github.tool"), None);
    assert_eq!(instant_link("Notes.app"), None);
    assert_eq!(instant_link("report.pdf"), None);
    assert_eq!(instant_link("zoom.us"), None);
    assert_eq!(instant_link("draw.io"), None);
    assert_eq!(instant_link("battle.net"), None);

    // Dictated trailing period behavior in `open`.
    assert_eq!(
        match_intent("open example.com", &opts),
        Some(Intent::open("https://example.com", false))
    );
    assert_eq!(
        match_intent("Open Amazon.com.", &opts),
        Some(Intent::open("https://Amazon.com", false))
    );
    assert_eq!(
        match_intent("Open Notes.", &opts),
        Some(Intent::open("Notes", false))
    );
    assert_eq!(
        match_intent("open zoom.us", &opts),
        Some(Intent::open("zoom.us", false))
    );
    assert_eq!(
        match_intent("open Nonexistent App", &opts),
        Some(Intent::open("Nonexistent", false))
    );
    assert_eq!(
        match_intent("open YouTube", &opts),
        Some(Intent::open("YouTube", false))
    );

    // link_error validation: allowed targets.
    for ok in [
        "Safari",
        "~",
        "~/Projects",
        "~\\Documents",
        "http://example.com",
        "https://example.com/path?a=1&b=2#frag",
        "https://[::1]:8080/status",
        "https://[2001:db8::1]/",
        "mailto:ada@example.com",
        "mailto:ada@example.com?subject=Hello%20World&body=Hi",
    ] {
        assert_eq!(link_error(ok), None, "expected valid: {ok:?}");
    }

    // Disallowed URI schemes.
    for refused in ["file:///etc/passwd", "javascript:alert(1)", "ftp://host/a"] {
        assert_eq!(
            link_error(refused),
            Some(LINK_REFUSED_MSG),
            "expected scheme refused: {refused:?}"
        );
    }

    // Disallowed UNC / device / executable paths.
    for refused in [
        r"\\server\share",
        "//server/share",
        r"\/server/share",
        r"/\server/share",
        "~/setup.exe",
        "~/setup.exe. ",
        "~/script.ps1",
        "~/shortcut.lnk",
    ] {
        assert_eq!(
            link_error(refused),
            Some(PATH_REFUSED_MSG),
            "expected path refused: {refused:?}"
        );
    }

    // Malformed HTTP/HTTPS/mailto URLs.
    for invalid in [
        "https://example.com/has space",
        "https://example.com/<tag>",
        "https://example.com/%2",
        "https://example.com/%ZZ",
        "https://example.com/%00",
        "https://example.com/%0a",
        "https:/missing-slash",
        "https://",
        "https://user@example.com/",
        "https://example%20.com/",
        "https://example.com:",
        "https://example.com:0/",
        "https://example.com:99999/",
        "https://example.com:abc/",
        "https://[unclosed/",
        "https://[]/",
        "https://[::1]extra/",
        "mailto://ada@example.com",
        "mailto:ada@example.com#frag",
        "mailto:not-an-address",
        "mailto:ada@example.com?bare",
        "mailto:ada@example.com?cc=evil@example.com",
    ] {
        assert_eq!(
            link_error(invalid),
            Some(INVALID_URL_MSG),
            "expected invalid URL: {invalid:?}"
        );
    }
}

#[test]
fn plan_command_formatting_quoting_and_error_paths() {
    let mac = opts_for(Platform::MacOs);

    let expected = [
        ("scroll down", "scroll 320 200 0 360"),
        ("next tab", "press control+tab"),
        ("zoom in", "press cmd+="),
        ("press cmd+t", "press cmd+t"),
        ("type hi", r#"type "hi""#),
        ("open Safari", r#"open "Safari""#),
    ];
    for (input, line) in expected {
        let intent = match_intent(input, &mac).unwrap();
        assert_eq!(plan(&intent, 640, 400, None).unwrap(), vec![line]);
    }

    // Scrolls land at valid pointer, or fall back to center when out-of-frame.
    let scroll_up = match_intent("scroll up", &mac).unwrap();
    assert_eq!(
        plan(&scroll_up, 640, 400, Some((5, 6))).unwrap(),
        vec!["scroll 5 6 0 -360"]
    );
    assert_eq!(
        plan(&scroll_up, 640, 400, Some((640, 200))).unwrap(),
        vec!["scroll 320 200 0 -360"]
    );

    // Clicks require a valid in-frame pointer.
    let click = match_intent("click", &mac).unwrap();
    assert_eq!(
        plan(&click, 640, 400, Some((10, 20))).unwrap(),
        vec!["click 10 20"]
    );
    assert_eq!(
        plan(
            &match_intent("right click", &mac).unwrap(),
            640,
            400,
            Some((10, 20))
        )
        .unwrap(),
        vec!["click 10 20 right"]
    );
    assert_eq!(
        plan(
            &match_intent("double click", &mac).unwrap(),
            640,
            400,
            Some((10, 20))
        )
        .unwrap(),
        vec!["double 10 20"]
    );
    for bad_ptr in [
        None,
        Some((-1, 0)),
        Some((0, -1)),
        Some((640, 20)),
        Some((20, 400)),
    ] {
        assert_eq!(
            plan(&click, 640, 400, bad_ptr),
            Err(InstantError::PointerOutsideFrame),
            "pointer: {bad_ptr:?}"
        );
    }

    // Zero or negative frame dimensions return NoScreenFrame.
    assert_eq!(
        plan(&click, 0, 400, Some((0, 0))),
        Err(InstantError::NoScreenFrame)
    );
    assert_eq!(
        plan(&scroll_up, 640, -1, None),
        Err(InstantError::NoScreenFrame)
    );

    // Open validation and length cap in plan().
    let bad_scheme = Intent::open("file:///etc/passwd", false);
    assert_eq!(
        plan(&bad_scheme, 640, 400, None),
        Err(InstantError::InvalidLink(LINK_REFUSED_MSG.to_owned()))
    );

    let max_link = format!("https://example.com/{}", "a".repeat(MAX_LINK_CHARS - 20));
    assert_eq!(max_link.chars().count(), MAX_LINK_CHARS);
    assert!(plan(&Intent::open(max_link, false), 640, 400, None).is_ok());

    let over_link = format!("https://example.com/{}", "a".repeat(MAX_LINK_CHARS - 19));
    assert_eq!(
        plan(&Intent::open(over_link, false), 640, 400, None),
        Err(InstantError::OpenAddressTooLong(MAX_LINK_CHARS))
    );

    // quote() escaping matches Freefall's line command parser.
    assert_eq!(quote("a\\b\"c\nd\te"), "\"a\\\\b\\\"c\\nd\\te\"");
}

#[test]
fn pointer_in_frame_projects_display_and_region_and_rejects_invalid_geometry() {
    let mut displays = HashMap::new();
    displays.insert(
        7,
        DisplayGeometry {
            origin: [100.0, 50.0],
            width_pt: 64.0,
            height_pt: 48.0,
        },
    );
    let frame = FrameGeometry {
        width: 128,
        height: 96,
        display: Some(7),
        region: None,
    };

    assert_eq!(
        pointer_in_frame(100.0, 50.0, &frame, &displays),
        Some((0, 0))
    );
    assert_eq!(
        pointer_in_frame(110.0, 60.0, &frame, &displays),
        Some((20, 20))
    );
    assert_eq!(pointer_in_frame(99.0, 60.0, &frame, &displays), None);
    assert_eq!(pointer_in_frame(164.0, 60.0, &frame, &displays), None);
    assert_eq!(pointer_in_frame(110.0, 98.0, &frame, &displays), None);
    assert_eq!(pointer_in_frame(110.0, 60.0, &frame, &HashMap::new()), None);
    assert_eq!(pointer_in_frame(f64::NAN, 1.0, &frame, &displays), None);
    assert_eq!(
        pointer_in_frame(110.0, f64::INFINITY, &frame, &displays),
        None
    );

    // Region overrides display bounds.
    let cropped = FrameGeometry {
        width: 128,
        height: 96,
        display: Some(7),
        region: Some([0.0, 0.0, 256.0, 192.0]),
    };
    assert_eq!(
        pointer_in_frame(128.0, 96.0, &cropped, &displays),
        Some((64, 48))
    );

    // Non-finite or non-positive region/display dimensions return None.
    let bad_region = FrameGeometry {
        width: 100,
        height: 100,
        display: None,
        region: Some([0.0, 0.0, f64::INFINITY, 100.0]),
    };
    assert_eq!(
        pointer_in_frame(10.0, 10.0, &bad_region, &HashMap::new()),
        None
    );

    let zero_region = FrameGeometry {
        width: 100,
        height: 100,
        display: None,
        region: Some([0.0, 0.0, 0.0, 100.0]),
    };
    assert_eq!(
        pointer_in_frame(0.0, 10.0, &zero_region, &HashMap::new()),
        None
    );
}

#[test]
fn open_folder_phrase_home_resolution_and_security_guards() {
    // Without `home`, folder phrases stay plain names.
    assert_eq!(
        match_intent("open my Projects folder", &MatchOptions::default()),
        Some(Intent::open("Projects", false))
    );

    let tmp = TempDirGuard::new("home_folders");
    let home = tmp.path.join("home");
    for dir in [
        "Projects",
        "side projects",
        "Downloads",
        "Applications",
        ".ssh",
    ] {
        std::fs::create_dir_all(home.join(dir)).expect("create home subdir");
    }
    std::fs::write(home.join("notes"), "a file, not a folder").expect("write notes file");

    let outside = tmp.path.join("outside");
    std::fs::create_dir_all(&outside).expect("create outside dir");
    #[cfg(unix)]
    let symlink_created = std::os::unix::fs::symlink(&outside, home.join("elsewhere")).is_ok();
    #[cfg(windows)]
    let symlink_created =
        std::os::windows::fs::symlink_dir(&outside, home.join("elsewhere")).is_ok();

    let opts = MatchOptions {
        home: Some(&home),
        ..Default::default()
    };

    for (said, opens) in [
        ("Open my Projects folder", "~/Projects"),
        ("open the projects folder.", "~/Projects"),
        ("please open PROJECTS folder", "~/Projects"),
        ("open my Side Projects folder", "~/side projects"),
        ("open my Invoices folder", "Invoices"),
        ("open my notes folder", "notes"),
        ("open my Downloads folder", "Downloads"),
        ("open the Applications folder", "Applications"),
        ("open my Safari", "Safari"),
        ("open my Projects", "Projects"),
        ("open ../Projects folder", "../Projects"),
        ("open Projects/.. folder", "Projects/.."),
        ("open side/projects folder", "side/projects"),
        ("open my .ssh folder", ".ssh"),
    ] {
        assert_eq!(
            match_intent(said, &opts),
            Some(Intent::open(opens, false)),
            "phrase: {said:?}"
        );
    }

    if symlink_created {
        assert_eq!(
            match_intent("open my elsewhere folder", &opts),
            Some(Intent::open("elsewhere", false))
        );
    }
}
