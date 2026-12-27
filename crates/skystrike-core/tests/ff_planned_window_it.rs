//! Integration tests for `skystrike_core::ff_planned_window`, ported from
//! Freefall's `tests/test_cli_refocus_planned.py` (public #3172).

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use skystrike_core::ff_planned_window::{
    ActivationMethod, Binding, BoundRefocusContext, BoundRefocusRefusal, ForegroundLock,
    ForegroundLockPlan, IN_WINDOW_KEYS, IN_WINDOW_SHORTCUTS, LookOutcome, NON_ACTING_VERBS,
    PLANNED_CLOSED, PLANNED_IS_TERMINAL, PLANNED_REPLACED, PlannedWindow, Platform, REFOCUS_POLL,
    REFOCUS_TIMEOUT, TARGET_NOT_IN_FRONT, TransientSurfaceKind, Window, WindowFocusBackend,
    WindowRef, bring_window_to_front, bring_window_to_front_with_sleep, classify_transient_bundle,
    classify_transient_executable, format_window_label, is_left_click_action, is_mutating_action,
    keeps_window_action, keeps_window_verb, normalize_key_token, parse_key_combo,
    press_combo_keeps_window, press_keys_keep_window, sanitize_prompt_label, sends_keys_action,
    type_text_keeps_window, verify_bound_refocus,
};
use skystrike_core::{
    ActionCommand, CoordinateSpace, MediaAction, MouseButton, SnapDirection, WindowIdentity,
    WindowInfo,
};

const BROWSER_PID: u32 = 100;
const TERMINAL_PID: u32 = 200;
const SEARCH_PID: u32 = 300;
const FLYOUT_PID: u32 = 400;
const OTHER_PID: u32 = 500;
const CHARMAP_PID: u32 = 600;

const BROWSER_WIN: WindowRef = WindowRef::new(11, BROWSER_PID);
const BROWSER_WIN_2: WindowRef = WindowRef::new(12, BROWSER_PID);
const BROWSER_DIALOG: WindowRef = WindowRef::new(13, BROWSER_PID);
const TERMINAL_WIN: WindowRef = WindowRef::new(21, TERMINAL_PID);
const SEARCH_WIN: WindowRef = WindowRef::new(31, SEARCH_PID);
const FLYOUT_WIN: WindowRef = WindowRef::new(41, FLYOUT_PID);
const OTHER_WIN: WindowRef = WindowRef::new(51, OTHER_PID);
const CHARMAP_WIN: WindowRef = WindowRef::new(61, CHARMAP_PID);

#[derive(Default)]
struct ScriptedFocusBackend {
    front: Option<WindowRef>,
    pending_reads: VecDeque<Option<WindowRef>>,
    alive: HashSet<WindowRef>,
    activate_returns: bool,
    activate_brings_front: bool,
    open_returns: bool,
    open_brings_front: bool,
    activated: Vec<WindowRef>,
    opened_pids: Vec<u32>,
}

impl ScriptedFocusBackend {
    fn new(front: Option<WindowRef>, alive: &[WindowRef]) -> Self {
        Self {
            front,
            pending_reads: VecDeque::new(),
            alive: alive.iter().copied().collect(),
            activate_returns: true,
            activate_brings_front: true,
            open_returns: false,
            open_brings_front: false,
            activated: Vec::new(),
            opened_pids: Vec::new(),
        }
    }
}

impl WindowFocusBackend for ScriptedFocusBackend {
    fn front_window(&mut self) -> Option<WindowRef> {
        if let Some(next) = self.pending_reads.pop_front() {
            return next;
        }
        self.front
    }

    fn window_alive(&mut self, window: WindowRef) -> bool {
        self.alive.contains(&window)
    }

    fn activate_window(&mut self, window: WindowRef) -> bool {
        self.activated.push(window);
        if !self.activate_returns || !self.alive.contains(&window) {
            return false;
        }
        if self.activate_brings_front {
            self.front = Some(window);
        }
        true
    }

    fn open_app(&mut self, pid: u32) -> bool {
        self.opened_pids.push(pid);
        if !self.open_returns {
            return false;
        }
        if self.open_brings_front
            && let Some(&win) = self.alive.iter().find(|w| w.pid == pid)
        {
            self.front = Some(win);
        }
        true
    }
}

#[test]
fn window_ref_conversions_and_same_process() {
    let from_tuple: Window = (42_isize, BROWSER_PID).into();
    assert_eq!(from_tuple, WindowRef::new(42, BROWSER_PID));
    assert!(from_tuple.same_process(BROWSER_WIN));
    assert!(!from_tuple.same_process(TERMINAL_WIN));

    let identity = WindowIdentity {
        hwnd: 0x10,
        pid: BROWSER_PID,
        creation_time_100ns: 123_456,
    };
    assert_eq!(WindowRef::from(identity), WindowRef::new(0x10, BROWSER_PID));
    assert_eq!(
        WindowRef::from(&identity),
        WindowRef::new(0x10, BROWSER_PID)
    );

    let info = WindowInfo {
        hwnd: 0x20,
        pid: TERMINAL_PID,
        start_time: 999,
        title: "Windows PowerShell".into(),
        process_name: "WindowsTerminal.exe".into(),
        bounds: [0, 0, 800, 400],
        is_foreground: true,
    };
    assert_eq!(WindowRef::from(&info), WindowRef::new(0x20, TERMINAL_PID));
}

#[test]
fn platform_parsing_and_shortcut_modifiers() {
    assert_eq!(Platform::default(), Platform::Windows);
    assert_eq!(Platform::Windows.shortcut_modifier(), "control");
    assert_eq!(Platform::Linux.shortcut_modifier(), "control");
    assert_eq!(Platform::MacOs.shortcut_modifier(), "cmd");

    for raw in ["macos", "MacOS", " darwin ", "OSX", "mac"] {
        assert_eq!(Platform::parse(raw), Platform::MacOs, "raw={raw:?}");
    }
    for raw in ["linux", "LINUX", " x11 ", "Wayland"] {
        assert_eq!(Platform::parse(raw), Platform::Linux, "raw={raw:?}");
    }
    for raw in ["windows", "win32", "", "freebsd", "unknown"] {
        assert_eq!(Platform::parse(raw), Platform::Windows, "raw={raw:?}");
    }
}

#[test]
fn transient_surface_kind_parsing_and_classifiers() {
    assert_eq!(
        TransientSurfaceKind::parse("search"),
        Some(TransientSurfaceKind::Search)
    );
    assert_eq!(
        TransientSurfaceKind::parse(" MENU "),
        Some(TransientSurfaceKind::Menu)
    );
    assert_eq!(
        TransientSurfaceKind::parse("Popup"),
        Some(TransientSurfaceKind::Popup)
    );
    assert_eq!(TransientSurfaceKind::parse("dialog"), None);
    assert_eq!(TransientSurfaceKind::parse(""), None);

    assert_eq!(TransientSurfaceKind::Search.as_str(), "search");
    assert_eq!(TransientSurfaceKind::Menu.as_str(), "menu");
    assert_eq!(TransientSurfaceKind::Popup.as_str(), "popup");
    assert_eq!(
        TransientSurfaceKind::Search.closed_noun(),
        "Start-menu or app search"
    );
    assert_eq!(TransientSurfaceKind::Menu.closed_noun(), "menu");
    assert_eq!(TransientSurfaceKind::Popup.closed_noun(), "popup");

    for exe in [
        "SearchHost.exe",
        r"C:\Windows\SystemApps\SearchHost.exe",
        "c:/windows/systemapps/searchapp.exe",
        "SEARCHUI.EXE",
        "StartMenuExperienceHost.exe",
    ] {
        assert_eq!(
            classify_transient_executable(exe),
            Some(TransientSurfaceKind::Search),
            "exe={exe}"
        );
    }
    assert_eq!(
        classify_transient_executable(r"C:\Windows\SystemApps\ShellExperienceHost.exe"),
        Some(TransientSurfaceKind::Popup)
    );
    for normal_exe in ["msedge.exe", "windowsterminal.exe", "charmap.exe", ""] {
        assert_eq!(classify_transient_executable(normal_exe), None);
    }

    assert_eq!(
        classify_transient_bundle("com.apple.Spotlight"),
        Some(TransientSurfaceKind::Search)
    );
    assert_eq!(
        classify_transient_bundle("  COM.APPLE.CONTROLCENTER "),
        Some(TransientSurfaceKind::Menu)
    );
    assert_eq!(
        classify_transient_bundle("com.apple.notificationcenterui"),
        Some(TransientSurfaceKind::Popup)
    );
    assert_eq!(classify_transient_bundle("com.google.Chrome"), None);
}

#[test]
fn key_token_normalization_and_combo_parsing() {
    let cases = [
        ("command", "cmd"),
        ("META", "cmd"),
        ("super", "cmd"),
        ("win", "cmd"),
        ("\u{2318}", "cmd"),
        ("RightWin", "rightcmd"),
        ("rightalt", "rightoption"),
        ("rightctrl", "rightcontrol"),
        ("alt", "option"),
        ("opt", "option"),
        ("\u{2325}", "option"),
        ("ctrl", "control"),
        ("ctl", "control"),
        ("\u{2303}", "control"),
        ("\u{21e7}", "shift"),
        ("enter", "return"),
        ("ret", "return"),
        ("\u{21a9}", "return"),
        ("esc", "escape"),
        ("backspace", "delete"),
        ("bksp", "delete"),
        ("del", "forwarddelete"),
        ("pgup", "pageup"),
        ("page_up", "pageup"),
        ("pgdn", "pagedown"),
        ("page_down", "pagedown"),
        ("arrowleft", "left"),
        ("arrowright", "right"),
        ("arrowup", "up"),
        ("arrowdown", "down"),
        ("spacebar", "space"),
        ("minus", "-"),
        ("equal", "="),
        ("equals", "="),
        ("comma", ","),
        ("period", "."),
        ("slash", "/"),
        ("backslash", "\\"),
        ("semicolon", ";"),
        ("quote", "'"),
        ("backtick", "`"),
        ("grave", "`"),
        ("plus", "+"),
        ("f5", "f5"),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            normalize_key_token(raw).as_deref(),
            Some(expected),
            "raw={raw:?}"
        );
    }
    assert_eq!(normalize_key_token(""), None);
    assert_eq!(normalize_key_token("   "), None);

    assert_eq!(
        parse_key_combo(" Ctrl + Shift + L "),
        Some(vec!["control".into(), "shift".into(), "l".into()])
    );
    assert_eq!(
        parse_key_combo("cmd++"),
        Some(vec!["cmd".into(), "+".into()])
    );
    for malformed in ["", "   ", "+", "ctrl+", "+a", "ctrl++a"] {
        assert_eq!(parse_key_combo(malformed), None, "malformed={malformed:?}");
    }
}

#[test]
fn keeps_window_matches_freefall_parametrized_matrix() {
    assert!(type_text_keeps_window("freefall"));
    assert!(type_text_keeps_window(""));
    assert!(!type_text_keeps_window("a\nb"));
    assert!(!type_text_keeps_window("a\rb"));
    assert!(!type_text_keeps_window("line\r\n"));

    let action_cases = [
        (
            ActionCommand::Type {
                text: "freefall".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Type {
                text: "a\nb".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "control+l".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "control+l".into(),
            },
            Platform::Linux,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "cmd+l".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "cmd+l".into(),
            },
            Platform::MacOs,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "control+a".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "control+s".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "control+shift+l".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "shift+left".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "backspace".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "tab".into(),
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Press {
                combo: "return".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "escape".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "option+tab".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "cmd".into(),
            },
            Platform::Windows,
            false,
        ),
        (
            ActionCommand::Press {
                combo: "space".into(),
            },
            Platform::Windows,
            false,
        ),
        (ActionCommand::Wait { ms: 500 }, Platform::Windows, true),
        (
            ActionCommand::Scroll {
                x: Some(10),
                y: Some(10),
                dx: 0,
                dy: 3,
            },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Move { x: 10, y: 20 },
            Platform::Windows,
            true,
        ),
        (
            ActionCommand::Drag {
                x1: 1,
                y1: 1,
                x2: 5,
                y2: 5,
            },
            Platform::Windows,
            false,
        ),
    ];

    for (cmd, platform, expected) in action_cases {
        assert_eq!(
            keeps_window_action(&cmd, platform),
            expected,
            "cmd={cmd:?}, platform={platform:?}"
        );
    }

    // Verb-level parity checks (including Freefall's `hold` verb).
    assert!(keeps_window_verb(
        "type",
        Some("freefall"),
        None,
        Platform::Windows
    ));
    assert!(!keeps_window_verb(
        "type",
        Some("a\nb"),
        None,
        Platform::Windows
    ));
    assert!(keeps_window_verb(
        "press",
        None,
        Some(&["control", "l"]),
        Platform::Windows
    ));
    assert!(!keeps_window_verb(
        "press",
        None,
        Some(&["cmd", "l"]),
        Platform::Windows
    ));
    assert!(keeps_window_verb(
        "press",
        None,
        Some(&["cmd", "l"]),
        Platform::MacOs
    ));
    assert!(!keeps_window_verb("press", None, None, Platform::Windows));
    assert!(keeps_window_verb("move", None, None, Platform::Windows));
    assert!(keeps_window_verb("scroll", None, None, Platform::Windows));
    assert!(!keeps_window_verb(
        "hold",
        None,
        Some(&["shift"]),
        Platform::Windows
    ));
    assert!(!keeps_window_verb("drag", None, None, Platform::Windows));
    assert!(!keeps_window_verb("click", None, None, Platform::Windows));
    for verb in NON_ACTING_VERBS {
        assert!(
            keeps_window_verb(verb, None, None, Platform::Windows),
            "verb={verb}"
        );
    }
}

#[test]
fn keeps_window_action_and_predicates_cover_all_variants() {
    let keep_commands = [
        ActionCommand::Move { x: 1, y: 2 },
        ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -1,
        },
        ActionCommand::Wait { ms: 100 },
        ActionCommand::Say { text: "hi".into() },
        ActionCommand::DrawArrow {
            x: 1,
            y: 2,
            from_x: None,
            from_y: None,
            label: None,
            space: CoordinateSpace::Pixels,
        },
        ActionCommand::DrawCircle {
            x: 1,
            y: 2,
            width: 10,
            height: 10,
            label: None,
            space: CoordinateSpace::Pixels,
        },
        ActionCommand::DrawBox {
            x: 1,
            y: 2,
            width: 10,
            height: 10,
            label: None,
            space: CoordinateSpace::Pixels,
        },
        ActionCommand::PointAt {
            x: 1,
            y: 2,
            label: None,
            space: CoordinateSpace::Pixels,
        },
        ActionCommand::Done {
            summary: "ok".into(),
        },
        ActionCommand::Zoom {
            x: 0,
            y: 0,
            w: 100,
            h: 100,
        },
        ActionCommand::Look {
            reason: "check".into(),
        },
        ActionCommand::ClipboardRead,
        ActionCommand::ExpectWindow {
            title: "Edge".into(),
            timeout_ms: 1000,
        },
        ActionCommand::ExpectText {
            text: "ok".into(),
            timeout_ms: 1000,
        },
        ActionCommand::ExpectGone {
            text: "loading".into(),
            timeout_ms: 1000,
        },
        ActionCommand::ExpectChange { timeout_ms: 1000 },
    ];
    for cmd in &keep_commands {
        assert!(keeps_window_action(cmd, Platform::Windows), "cmd={cmd:?}");
    }

    let drop_commands = [
        ActionCommand::Click {
            x: 10,
            y: 10,
            button: MouseButton::Left,
            count: 1,
        },
        ActionCommand::Click {
            x: 10,
            y: 10,
            button: MouseButton::Right,
            count: 1,
        },
        ActionCommand::Click {
            x: 10,
            y: 10,
            button: MouseButton::Middle,
            count: 1,
        },
        ActionCommand::DoubleClick { x: 10, y: 10 },
        ActionCommand::RightClick { x: 10, y: 10 },
        ActionCommand::Drag {
            x1: 0,
            y1: 0,
            x2: 10,
            y2: 10,
        },
        ActionCommand::ClickElement { id: 1 },
        ActionCommand::TypeElement {
            id: 1,
            text: "hi".into(),
        },
        ActionCommand::InvokeElement {
            name: "Submit".into(),
        },
        ActionCommand::FocusWindow {
            title: "Edge".into(),
        },
        ActionCommand::CloseWindow {
            title: "Edge".into(),
        },
        ActionCommand::OpenUrl {
            url: "https://example.com".into(),
        },
        ActionCommand::LaunchApp {
            target: "notepad.exe".into(),
        },
        ActionCommand::ClipboardWrite { text: "abc".into() },
        ActionCommand::SetVolume { percent: 50 },
        ActionCommand::ToggleMute,
        ActionCommand::MediaKey {
            action: MediaAction::PlayPause,
        },
        ActionCommand::WindowSnap {
            direction: SnapDirection::Left,
        },
        ActionCommand::RunPowershellSafe {
            script: "Get-Date".into(),
        },
        ActionCommand::AskUser {
            question: "Proceed?".into(),
        },
    ];
    for cmd in &drop_commands {
        assert!(!keeps_window_action(cmd, Platform::Windows), "cmd={cmd:?}");
    }

    // Left-click classification
    assert!(is_left_click_action(&ActionCommand::Click {
        x: 0,
        y: 0,
        button: MouseButton::Left,
        count: 1,
    }));
    assert!(is_left_click_action(&ActionCommand::DoubleClick {
        x: 0,
        y: 0,
    }));
    assert!(!is_left_click_action(&ActionCommand::Click {
        x: 0,
        y: 0,
        button: MouseButton::Right,
        count: 1,
    }));
    assert!(!is_left_click_action(&ActionCommand::Click {
        x: 0,
        y: 0,
        button: MouseButton::Middle,
        count: 1,
    }));
    assert!(!is_left_click_action(&ActionCommand::RightClick {
        x: 0,
        y: 0,
    }));
    assert!(!is_left_click_action(&ActionCommand::ClickElement {
        id: 1,
    }));

    // Keyboard injection classification
    assert!(sends_keys_action(&ActionCommand::Type {
        text: "abc".into(),
    }));
    assert!(sends_keys_action(&ActionCommand::Press {
        combo: "return".into(),
    }));
    assert!(sends_keys_action(&ActionCommand::TypeElement {
        id: 1,
        text: "abc".into(),
    }));
    assert!(!sends_keys_action(&ActionCommand::Click {
        x: 0,
        y: 0,
        button: MouseButton::Left,
        count: 1,
    }));

    // Mutating vs read-only classification
    assert!(is_mutating_action(&ActionCommand::Scroll {
        x: None,
        y: None,
        dx: 0,
        dy: 1,
    }));
    assert!(is_mutating_action(&ActionCommand::Type {
        text: "x".into(),
    }));
    assert!(!is_mutating_action(&ActionCommand::Move { x: 1, y: 2 }));
    assert!(!is_mutating_action(&ActionCommand::ClipboardRead));
    assert!(!is_mutating_action(&ActionCommand::Wait { ms: 10 }));
    assert!(!is_mutating_action(&ActionCommand::AskUser {
        question: "ok?".into(),
    }));
    assert!(!is_mutating_action(&ActionCommand::Done {
        summary: "done".into(),
    }));
}

#[test]
fn press_keys_keep_window_edge_cases() {
    let empty: &[&str] = &[];
    assert!(!press_keys_keep_window(empty, Platform::Windows));
    assert!(!press_keys_keep_window(&[""], Platform::Windows));
    assert!(!press_keys_keep_window(&["shift"], Platform::Windows));
    assert!(!press_keys_keep_window(
        &["ctrl", "control"],
        Platform::Windows
    ));
    assert!(!press_keys_keep_window(
        &["control", "left"],
        Platform::Windows
    ));
    assert!(press_keys_keep_window(
        &["shift", "left", "right"],
        Platform::Windows
    ));
    assert!(!press_combo_keeps_window("cmd+o", Platform::MacOs));
    assert!(!press_combo_keeps_window("cmd+space", Platform::MacOs));

    for key in IN_WINDOW_KEYS {
        assert!(
            press_keys_keep_window(&[*key], Platform::Windows),
            "key={key}"
        );
        assert!(
            press_keys_keep_window(&["shift", *key], Platform::MacOs),
            "shift+{key}"
        );
    }

    for shortcut in IN_WINDOW_SHORTCUTS {
        assert!(press_combo_keeps_window(
            &format!("control+{shortcut}"),
            Platform::Windows
        ));
        assert!(press_combo_keeps_window(
            &format!("control+{shortcut}"),
            Platform::Linux
        ));
        assert!(!press_combo_keeps_window(
            &format!("control+{shortcut}"),
            Platform::MacOs
        ));
        assert!(press_combo_keeps_window(
            &format!("cmd+{shortcut}"),
            Platform::MacOs
        ));
        assert!(!press_combo_keeps_window(
            &format!("cmd+{shortcut}"),
            Platform::Windows
        ));
        assert!(!press_combo_keeps_window(
            &format!("cmd+{shortcut}"),
            Platform::Linux
        ));
    }
}

#[test]
fn planned_window_lifecycle_and_at_prompt_states() {
    let mut planned = PlannedWindow::new();
    assert_eq!(planned.window(), None);
    assert!(!planned.seen());
    assert!(!planned.is_proven());
    assert_eq!(planned.at_prompt(Some(TERMINAL_WIN), None), None);

    // Click lands on browser, not yet proven in front.
    planned.clicked(Some(BROWSER_WIN));
    assert_eq!(planned.window(), Some(BROWSER_WIN));
    assert!(!planned.seen());
    assert!(!planned.is_proven());
    assert_eq!(planned.at_prompt(Some(TERMINAL_WIN), None), None);

    // First keyboard line sees browser in front -> binding becomes proven.
    assert_eq!(
        planned.look(Some(BROWSER_WIN)),
        LookOutcome::Confirmed(BROWSER_WIN)
    );
    assert!(planned.seen());
    assert!(planned.is_proven());

    // Three cases from Freefall #3172: terminal, closing surface of another app
    // (Start search / flyout popup), or another app's ordinary window (Character Map).
    assert_eq!(
        planned.at_prompt(Some(TERMINAL_WIN), None),
        Some(Binding::new(BROWSER_WIN))
    );
    assert_eq!(
        planned.at_prompt(Some(SEARCH_WIN), Some(TransientSurfaceKind::Search)),
        Some(Binding::new(BROWSER_WIN))
    );
    assert_eq!(
        planned.at_prompt(Some(FLYOUT_WIN), Some(TransientSurfaceKind::Popup)),
        Some(Binding::new(BROWSER_WIN))
    );
    assert_eq!(
        planned.at_prompt(Some(CHARMAP_WIN), None),
        Some(Binding::new(BROWSER_WIN))
    );
    assert_eq!(
        planned.at_prompt(Some(BROWSER_WIN), None),
        Some(Binding::new(BROWSER_WIN))
    );

    // Planned app's own transient surfaces (menu, popup, search) -> None so prompt record stands.
    for kind in [
        TransientSurfaceKind::Menu,
        TransientSurfaceKind::Popup,
        TransientSurfaceKind::Search,
    ] {
        assert_eq!(planned.at_prompt(Some(BROWSER_WIN), Some(kind)), None);
        assert_eq!(planned.at_prompt(Some(BROWSER_WIN_2), Some(kind)), None);
    }

    // Another normal window or dialog of the planned app -> replaced binding.
    assert_eq!(
        planned.at_prompt(Some(BROWSER_WIN_2), None),
        Some(Binding::replaced(BROWSER_WIN))
    );
    assert_eq!(
        planned.at_prompt(Some(BROWSER_DIALOG), None),
        Some(Binding::replaced(BROWSER_WIN))
    );

    // Unreadable foreground -> None.
    assert_eq!(planned.at_prompt(None, None), None);
}

#[test]
fn planned_window_drops_on_drift_window_changing_commands_and_takeover() {
    let mut planned = PlannedWindow::new();
    assert_eq!(planned.look(Some(BROWSER_WIN)), LookOutcome::Unbound);

    // Drift to another app during `look` drops binding.
    planned.clicked(Some(BROWSER_WIN));
    assert_eq!(
        planned.look(Some(OTHER_WIN)),
        LookOutcome::Drifted {
            expected: BROWSER_WIN,
            actual: Some(OTHER_WIN),
        }
    );
    assert_eq!(planned.window(), None);
    assert!(!planned.seen());

    // Unreadable foreground during `look` drops binding.
    planned.clicked(Some(BROWSER_WIN));
    assert_eq!(
        planned.look(None),
        LookOutcome::Drifted {
            expected: BROWSER_WIN,
            actual: None,
        }
    );
    assert_eq!(planned.window(), None);

    // Re-clicking resets proof until `look` confirms again.
    planned.clicked(Some(BROWSER_WIN));
    planned.look(Some(BROWSER_WIN));
    assert!(planned.is_proven());
    planned.clicked(Some(BROWSER_WIN));
    assert!(!planned.is_proven());
    assert_eq!(planned.at_prompt(Some(TERMINAL_WIN), None), None);

    // User takeover (`drop_binding` / `clear`) drops proven binding.
    planned.look(Some(BROWSER_WIN));
    assert!(planned.is_proven());
    planned.drop_binding();
    assert_eq!(planned.window(), None);
    assert!(!planned.seen());

    // Unproven batches from Freefall's `test_without_a_proven_planned_window_the_refocus_is_as_before`:
    // cmd+o, newline in type, escape, option+tab all drop the binding.
    let dropping_actions = [
        ActionCommand::Press {
            combo: "cmd+o".into(),
        },
        ActionCommand::Type {
            text: "a\nb".into(),
        },
        ActionCommand::Press {
            combo: "escape".into(),
        },
        ActionCommand::Press {
            combo: "option+tab".into(),
        },
        ActionCommand::Press {
            combo: "return".into(),
        },
    ];
    for cmd in dropping_actions {
        planned.clicked(Some(BROWSER_WIN));
        planned.look(Some(BROWSER_WIN));
        planned.ran(&cmd, Platform::MacOs);
        assert_eq!(planned.window(), None, "cmd={cmd:?} must drop binding");
    }

    // `ran_verb` keeps on in-window verbs and drops on `hold` / `open`.
    planned.clicked(Some(BROWSER_WIN));
    planned.look(Some(BROWSER_WIN));
    planned.ran_verb("type", Some("freefall"), None, Platform::Windows);
    planned.ran_verb("wait", None, None, Platform::Windows);
    assert!(planned.is_proven());
    planned.ran_verb("hold", None, Some(&["shift"]), Platform::Windows);
    assert_eq!(planned.window(), None);
}

#[test]
fn record_execution_handles_left_clicks_and_mutating_failures() {
    let mut planned = PlannedWindow::new();

    // Approved left click binds window (unproven).
    planned.record_execution(
        &ActionCommand::Click {
            x: 10,
            y: 10,
            button: MouseButton::Left,
            count: 1,
        },
        true,
        Some(BROWSER_WIN),
        Platform::Windows,
    );
    assert_eq!(planned.window(), Some(BROWSER_WIN));
    assert!(!planned.is_proven());

    planned.look(Some(BROWSER_WIN));
    assert!(planned.is_proven());

    // Failed non-mutating command leaves proven binding intact.
    planned.record_execution(
        &ActionCommand::ExpectText {
            text: "done".into(),
            timeout_ms: 100,
        },
        false,
        None,
        Platform::Windows,
    );
    assert!(planned.is_proven());

    // Successful in-window shortcut preserves proven binding.
    planned.record_execution(
        &ActionCommand::Press {
            combo: "control+l".into(),
        },
        true,
        None,
        Platform::Windows,
    );
    assert!(planned.is_proven());

    // Failed mutating command drops binding.
    planned.record_execution(
        &ActionCommand::Type {
            text: "freefall".into(),
        },
        false,
        None,
        Platform::Windows,
    );
    assert_eq!(planned.window(), None);

    // DoubleClick binds like a left click; RightClick drops.
    planned.record_execution(
        &ActionCommand::DoubleClick { x: 10, y: 10 },
        true,
        Some(BROWSER_WIN),
        Platform::Windows,
    );
    assert_eq!(planned.window(), Some(BROWSER_WIN));

    planned.record_execution(
        &ActionCommand::RightClick { x: 10, y: 10 },
        true,
        Some(OTHER_WIN),
        Platform::Windows,
    );
    assert_eq!(planned.window(), None);

    // Click on taskbar / desktop (`clicked_window = None`) leaves unbound.
    planned.record_execution(
        &ActionCommand::Click {
            x: 100,
            y: 820,
            button: MouseButton::Left,
            count: 1,
        },
        true,
        None,
        Platform::Windows,
    );
    assert_eq!(planned.window(), None);
}

#[test]
fn verify_bound_refocus_guards_messages_codes_and_precedence() {
    // 1. AnsweredInUnknown has highest precedence (even if target is closed or replaced).
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::replaced(TERMINAL_WIN),
        answered_in_pid: None,
        prompt_front_pid: Some(TERMINAL_PID),
        window_alive: false,
        current_front: None,
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::AnsweredInUnknown);
    assert_eq!(err.result_code(), "answered_in_unknown");
    assert_eq!(err.to_string(), TARGET_NOT_IN_FRONT);

    // 2. TargetIsTerminal precedes PlannedWindowReplaced / Closed.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::replaced(TERMINAL_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(TERMINAL_PID),
        window_alive: false,
        current_front: Some(TERMINAL_WIN),
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::TargetIsTerminal);
    assert_eq!(err.result_code(), "target_is_terminal");
    assert_eq!(err.to_string(), PLANNED_IS_TERMINAL);

    // 3. PlannedWindowReplaced (from binding) precedes PlannedWindowClosed.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::replaced(BROWSER_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(BROWSER_PID),
        window_alive: false,
        current_front: Some(BROWSER_WIN_2),
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::PlannedWindowReplaced);
    assert_eq!(err.result_code(), "planned_window_replaced");
    assert_eq!(err.to_string(), PLANNED_REPLACED);

    // 4. PlannedWindowClosed precedes current_front checks.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::new(BROWSER_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(TERMINAL_PID),
        window_alive: false,
        current_front: Some(OTHER_WIN),
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::PlannedWindowClosed);
    assert_eq!(err.result_code(), "planned_window_closed");
    assert_eq!(err.to_string(), PLANNED_CLOSED);

    // 5. Unreadable current_front -> OtherAppInFront { actual: None }.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::new(BROWSER_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(TERMINAL_PID),
        window_alive: true,
        current_front: None,
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::OtherAppInFront { actual: None });
    assert_eq!(err.result_code(), "other_app_in_front");
    assert_eq!(err.to_string(), TARGET_NOT_IN_FRONT);

    // 6. Another window of planned app came forward after prompt -> PlannedWindowReplaced.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::new(BROWSER_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(TERMINAL_PID),
        window_alive: true,
        current_front: Some(BROWSER_DIALOG),
    })
    .unwrap_err();
    assert_eq!(err, BoundRefocusRefusal::PlannedWindowReplaced);

    // 7. Unrelated third app in front after answer -> OtherAppInFront { actual: Some(..) }.
    let err = verify_bound_refocus(&BoundRefocusContext {
        binding: Binding::new(BROWSER_WIN),
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(SEARCH_PID),
        window_alive: true,
        current_front: Some(OTHER_WIN),
    })
    .unwrap_err();
    assert_eq!(
        err,
        BoundRefocusRefusal::OtherAppInFront {
            actual: Some(OTHER_WIN),
        }
    );

    // 8. ActivationFailed / MovedBeforeSend / ProcessIdentityChanged codes and display.
    assert_eq!(
        BoundRefocusRefusal::ActivationFailed.result_code(),
        "not_in_front"
    );
    assert_eq!(
        BoundRefocusRefusal::ActivationFailed.to_string(),
        TARGET_NOT_IN_FRONT
    );
    let moved = BoundRefocusRefusal::MovedBeforeSend {
        expected: BROWSER_WIN,
        actual: Some(OTHER_WIN),
    };
    assert_eq!(moved.result_code(), "moved_before_send");
    assert_eq!(moved.to_string(), TARGET_NOT_IN_FRONT);
    let reused = BoundRefocusRefusal::ProcessIdentityChanged {
        expected_creation_time_100ns: 1,
        actual_creation_time_100ns: 2,
    };
    assert_eq!(reused.result_code(), "process_identity_changed");
    assert_eq!(reused.to_string(), TARGET_NOT_IN_FRONT);

    // 9. Happy paths: AlreadyInFront and NeedsActivation (terminal or prompt_front_pid).
    assert_eq!(
        verify_bound_refocus(&BoundRefocusContext {
            binding: Binding::new(BROWSER_WIN),
            answered_in_pid: Some(TERMINAL_PID),
            prompt_front_pid: Some(BROWSER_PID),
            window_alive: true,
            current_front: Some(BROWSER_WIN),
        }),
        Ok(ForegroundLockPlan::AlreadyInFront(BROWSER_WIN))
    );
    assert_eq!(
        verify_bound_refocus(&BoundRefocusContext {
            binding: Binding::new(BROWSER_WIN),
            answered_in_pid: Some(TERMINAL_PID),
            prompt_front_pid: Some(CHARMAP_PID),
            window_alive: true,
            current_front: Some(TERMINAL_WIN),
        }),
        Ok(ForegroundLockPlan::NeedsActivation(BROWSER_WIN))
    );
    assert_eq!(
        verify_bound_refocus(&BoundRefocusContext {
            binding: Binding::new(BROWSER_WIN),
            answered_in_pid: Some(TERMINAL_PID),
            prompt_front_pid: Some(CHARMAP_PID),
            window_alive: true,
            current_front: Some(CHARMAP_WIN),
        }),
        Ok(ForegroundLockPlan::NeedsActivation(BROWSER_WIN))
    );
}

#[test]
fn bring_window_to_front_polling_fallback_and_zero_poll() {
    assert_eq!(REFOCUS_TIMEOUT, Duration::from_secs(1));
    assert_eq!(REFOCUS_POLL, Duration::from_millis(50));
    assert_eq!(ActivationMethod::Already.as_str(), "already");
    assert_eq!(ActivationMethod::Activate.as_str(), "activate");
    assert_eq!(ActivationMethod::Open.as_str(), "open");

    // 1. Already in front returns immediately via default wrapper (no activation, no sleep).
    let mut backend = ScriptedFocusBackend::new(Some(BROWSER_WIN), &[BROWSER_WIN, TERMINAL_WIN]);
    assert_eq!(
        bring_window_to_front(&mut backend, BROWSER_WIN),
        Some(ActivationMethod::Already)
    );
    assert!(backend.activated.is_empty());
    assert!(backend.opened_pids.is_empty());

    // 2. Closed window returns None without calling activate_window.
    backend.front = Some(TERMINAL_WIN);
    assert_eq!(
        bring_window_to_front_with_sleep(
            &mut backend,
            BROWSER_WIN_2,
            REFOCUS_TIMEOUT,
            REFOCUS_POLL,
            |_| panic!("must not sleep for closed window"),
        ),
        None
    );
    assert!(backend.activated.is_empty());

    // 3. Delayed readback succeeds on the 3rd poll.
    backend.pending_reads = VecDeque::from([
        Some(TERMINAL_WIN), // initial check before activate
        Some(TERMINAL_WIN), // poll 1
        Some(TERMINAL_WIN), // poll 2
        Some(BROWSER_WIN),  // poll 3
    ]);
    let mut sleeps = 0_usize;
    assert_eq!(
        bring_window_to_front_with_sleep(
            &mut backend,
            BROWSER_WIN,
            Duration::from_millis(250),
            Duration::from_millis(50),
            |_| sleeps += 1,
        ),
        Some(ActivationMethod::Activate)
    );
    assert_eq!(sleeps, 3);
    assert_eq!(backend.activated, vec![BROWSER_WIN]);

    // 4. activate_window returns true but never comes forward -> falls back to open_app.
    let mut fallback_backend =
        ScriptedFocusBackend::new(Some(TERMINAL_WIN), &[BROWSER_WIN, TERMINAL_WIN]);
    fallback_backend.activate_returns = true;
    fallback_backend.activate_brings_front = false;
    fallback_backend.open_returns = true;
    fallback_backend.open_brings_front = true;
    let mut sleeps = 0_usize;
    assert_eq!(
        bring_window_to_front_with_sleep(
            &mut fallback_backend,
            BROWSER_WIN,
            Duration::from_millis(100),
            Duration::from_millis(50),
            |_| sleeps += 1,
        ),
        Some(ActivationMethod::Open)
    );
    assert_eq!(sleeps, 3); // 2 failed activate polls + 1 succeeding open_app poll
    assert_eq!(fallback_backend.activated, vec![BROWSER_WIN]);
    assert_eq!(fallback_backend.opened_pids, vec![BROWSER_PID]);

    // 5. Zero poll duration still performs 1 readback attempt and returns None when both fail.
    let mut failing = ScriptedFocusBackend::new(Some(TERMINAL_WIN), &[BROWSER_WIN, TERMINAL_WIN]);
    failing.activate_returns = true;
    failing.activate_brings_front = false;
    failing.open_returns = false;
    let mut sleeps = 0_usize;
    assert_eq!(
        bring_window_to_front_with_sleep(
            &mut failing,
            BROWSER_WIN,
            Duration::from_millis(100),
            Duration::ZERO,
            |_| sleeps += 1,
        ),
        None
    );
    assert_eq!(sleeps, 1);
}

#[test]
fn foreground_lock_detects_move_before_send_and_pid_reuse() {
    // Plain lock without creation_time_100ns ignores creation time changes.
    let plain_lock = ForegroundLock::new(BROWSER_WIN);
    assert_eq!(plain_lock.creation_time_100ns, None);
    assert_eq!(plain_lock.verify_still_in_front(Some(BROWSER_WIN)), Ok(()));
    assert_eq!(
        plain_lock.verify_still_in_front(None),
        Err(BoundRefocusRefusal::MovedBeforeSend {
            expected: BROWSER_WIN,
            actual: None,
        })
    );
    for interloper in [OTHER_WIN, SEARCH_WIN] {
        assert_eq!(
            plain_lock.verify_still_in_front(Some(interloper)),
            Err(BoundRefocusRefusal::MovedBeforeSend {
                expected: BROWSER_WIN,
                actual: Some(interloper),
            })
        );
    }

    let id = WindowIdentity {
        hwnd: BROWSER_WIN.window_id,
        pid: BROWSER_WIN.pid,
        creation_time_100ns: 100_000,
    };
    assert_eq!(plain_lock.verify_identity_still_in_front(Some(id)), Ok(()));

    // Identity-bound lock rejects HWND+PID reuse with a different creation_time_100ns.
    let strict_lock = ForegroundLock::from_identity(id);
    assert_eq!(strict_lock.creation_time_100ns, Some(100_000));
    assert_eq!(strict_lock.verify_identity_still_in_front(Some(id)), Ok(()));
    assert_eq!(
        strict_lock.verify_identity_still_in_front(None),
        Err(BoundRefocusRefusal::MovedBeforeSend {
            expected: BROWSER_WIN,
            actual: None,
        })
    );
    assert_eq!(
        strict_lock.verify_identity_still_in_front(Some(WindowIdentity {
            hwnd: OTHER_WIN.window_id,
            pid: OTHER_WIN.pid,
            creation_time_100ns: 100_000,
        })),
        Err(BoundRefocusRefusal::MovedBeforeSend {
            expected: BROWSER_WIN,
            actual: Some(OTHER_WIN),
        })
    );
    assert_eq!(
        strict_lock.verify_identity_still_in_front(Some(WindowIdentity {
            creation_time_100ns: 200_000,
            ..id
        })),
        Err(BoundRefocusRefusal::ProcessIdentityChanged {
            expected_creation_time_100ns: 100_000,
            actual_creation_time_100ns: 200_000,
        })
    );
}

#[test]
fn end_to_end_character_map_and_reporters_runs_never_misroute_keys() {
    // Regression (PR 857): click lands on browser, type "freefall" proves browser,
    // Character Map comes forward before the confirmation prompt, user answers in terminal.
    // The approved Return activates ONLY the browser and never Character Map.
    let mut planned = PlannedWindow::new();
    planned.record_execution(
        &ActionCommand::Click {
            x: 900,
            y: 500,
            button: MouseButton::Left,
            count: 1,
        },
        true,
        Some(BROWSER_WIN),
        Platform::Windows,
    );
    assert_eq!(
        planned.look(Some(BROWSER_WIN)),
        LookOutcome::Confirmed(BROWSER_WIN)
    );
    planned.record_execution(
        &ActionCommand::Type {
            text: "freefall".into(),
        },
        true,
        None,
        Platform::Windows,
    );

    let binding = planned
        .at_prompt(Some(CHARMAP_WIN), None)
        .expect("proven browser binding must survive Character Map coming forward");
    assert_eq!(binding, Binding::new(BROWSER_WIN));

    let plan = verify_bound_refocus(&BoundRefocusContext {
        binding,
        answered_in_pid: Some(TERMINAL_PID),
        prompt_front_pid: Some(CHARMAP_PID),
        window_alive: true,
        current_front: Some(TERMINAL_WIN),
    })
    .expect("refocus back to browser must be planned");
    assert_eq!(plan, ForegroundLockPlan::NeedsActivation(BROWSER_WIN));

    let mut backend = ScriptedFocusBackend::new(
        Some(TERMINAL_WIN),
        &[BROWSER_WIN, TERMINAL_WIN, CHARMAP_WIN],
    );
    assert_eq!(
        bring_window_to_front_with_sleep(
            &mut backend,
            BROWSER_WIN,
            REFOCUS_TIMEOUT,
            REFOCUS_POLL,
            |_| {},
        ),
        Some(ActivationMethod::Activate)
    );
    assert_eq!(backend.activated, vec![BROWSER_WIN]);
    assert!(!backend.activated.contains(&CHARMAP_WIN));

    let lock = ForegroundLock::new(BROWSER_WIN);
    assert_eq!(lock.verify_still_in_front(backend.front_window()), Ok(()));

    // Reporter's click-on-terminal run: click landed on terminal, type proved terminal -> refused.
    let mut term_planned = PlannedWindow::new();
    term_planned.clicked(Some(TERMINAL_WIN));
    term_planned.look(Some(TERMINAL_WIN));
    let term_binding = term_planned
        .at_prompt(Some(TERMINAL_WIN), None)
        .expect("terminal binding recorded");
    assert_eq!(
        verify_bound_refocus(&BoundRefocusContext {
            binding: term_binding,
            answered_in_pid: Some(TERMINAL_PID),
            prompt_front_pid: Some(TERMINAL_PID),
            window_alive: true,
            current_front: Some(TERMINAL_WIN),
        }),
        Err(BoundRefocusRefusal::TargetIsTerminal)
    );
}

#[test]
fn prompt_label_sanitization_and_window_label_formatting() {
    assert_eq!(
        sanitize_prompt_label("Untitled - Notepad", 60),
        "Untitled - Notepad"
    );
    assert_eq!(sanitize_prompt_label("a\tb\nc\x1bd", 60), "a b c d");
    assert_eq!(
        sanitize_prompt_label(&"x".repeat(80), 60),
        format!("{}\u{2026}", "x".repeat(59))
    );
    assert_eq!(sanitize_prompt_label("", 60), "");
    assert_eq!(sanitize_prompt_label("hello", 0), "");
    assert_eq!(sanitize_prompt_label("hello", 1), "h");

    // Windows names the app by executable (`bundle_id`) when `app_name` is None.
    assert_eq!(
        format_window_label(
            None,
            Some("msedge.exe"),
            Some("Freefall - Microsoft Edge"),
            60,
        ),
        Some("msedge.exe, Freefall - Microsoft Edge".into())
    );
    // `app_name` takes precedence over `bundle_id`.
    assert_eq!(
        format_window_label(
            Some("Chrome"),
            Some("com.google.Chrome"),
            Some("Inbox\t-\nMail"),
            60,
        ),
        Some("Chrome, Inbox - Mail".into())
    );
    // Empty/whitespace title becomes "untitled window".
    assert_eq!(
        format_window_label(Some("Terminal"), None, Some("   \n\t "), 60),
        Some("Terminal, untitled window".into())
    );
    // Unreadable title or missing app name -> None (cannot be bound).
    assert_eq!(format_window_label(Some("Chrome"), None, None, 60), None);
    assert_eq!(
        format_window_label(Some("   "), Some("  "), Some("Title"), 60),
        None
    );
    assert_eq!(format_window_label(None, None, Some("Title"), 60), None);
}
