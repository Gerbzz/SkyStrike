//! Integration tests for `skystrike_core::ff_companion` and
//! `skystrike_core::ff_pill_place`, porting Freefall's companion, notice,
//! system shortcut, confirm pill, speech bubble, activity indicator, flight,
//! pill placement, pill slot, command box, and panel fit test suites.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde::de::value::{Error as DeValueError, MapDeserializer};
use skystrike_core::ff_companion::{
    AnnounceThrottle, AnswerText, AudioInputDevice, BubbleStyle, CompanionBubble, CompanionEvent,
    CompanionInk, CompanionMachine, CompanionNotice, CompanionSettings, CompanionState,
    ConfirmPrompt, ConfirmSource, FlightPlan, FlightSpeed, IndicatorKind, MicrophoneChoice,
    Modifier, Point2D, ReconnectPolicy, Rect2D, Shortcut, ShortcutRules, SymbolicHotKeyEntry,
    SystemShortcuts, WireLimits, is_control_or_format, prefix_scalars,
};
use skystrike_core::ff_pill_place::{
    BUDDY_PILL_GAP, COMMAND_BOX_RESERVE, CommandBox, CommandBoxPresentation, CoordinateOrientation,
    DEFAULT_FIT_TOLERANCE, DEFAULT_FLOATING_GAP, DEFAULT_PILL_SIZE, PILL_DROP, PILL_MARGIN,
    PanelFitCoordinator, PillPlacement, Point, Rect, Screen, ShortcutRef, Size, TIP_NEAR_PADDING,
};

// ============================================================================
// Shared test fixtures
// ============================================================================

/// 1440x900 main display (Quartz top-down): 25 pt menu bar, 70 pt Dock.
fn pill_main_screen() -> Screen {
    Screen::new(
        Rect::new(0.0, 0.0, 1440.0, 900.0),
        Rect::new(0.0, 25.0, 1440.0, 805.0),
    )
}

const CONFIRM_PILL: Size = Size::new(330.0, 34.0);

fn pill_on_screen(rect: Rect, screen: Screen) -> bool {
    screen
        .visible
        .inset_by(PILL_MARGIN - 0.001, PILL_MARGIN - 0.001)
        .contains_rect(rect)
}

/// 14-inch MacBook Pro screen (AppKit bottom-up): notch spans x 680..832.
fn mbp14_screen() -> Rect {
    Rect::new(0.0, 0.0, 1512.0, 982.0)
}

fn mbp14_left() -> Rect {
    Rect::new(0.0, 950.0, 680.0, 32.0)
}

fn mbp14_right() -> Rect {
    Rect::new(832.0, 950.0, 680.0, 32.0)
}

/// 1920x1080 display (AppKit bottom-up): 25 pt menu bar, 70 pt Dock.
fn full_hd() -> Screen {
    Screen::new(
        Rect::new(0.0, 0.0, 1920.0, 1080.0),
        Rect::new(0.0, 70.0, 1920.0, 985.0),
    )
}

/// Notched 14-inch MacBook Pro (AppKit bottom-up).
fn notched_mbp() -> Screen {
    Screen::new(mbp14_screen(), Rect::new(0.0, 60.0, 1512.0, 890.0))
}

/// 2560x1440 display stacked above 1920x1080 main (AppKit bottom-up).
fn above_display() -> Screen {
    Screen::new(
        Rect::new(-320.0, 1080.0, 2560.0, 1440.0),
        Rect::new(-320.0, 1080.0, 2560.0, 1415.0),
    )
}

fn floating_rect(size: Size, visible: Rect) -> Rect {
    Rect::from_origin_size(CommandBox::floating_origin(size, visible), size)
}

fn hot_key_entry(enabled: bool, key_code: u16, flags: u64) -> SymbolicHotKeyEntry {
    SymbolicHotKeyEntry {
        enabled,
        key_code: Some(key_code),
        flags: Some(flags),
    }
}

// ============================================================================
// 1. WireLimits, Unicode Scalars & AnswerText (CompanionTests + test_companion)
// ============================================================================

#[test]
fn answer_text_for_insert_collapses_whitespace_and_strips_control_format() {
    assert_eq!(AnswerText::for_insert("  \n\t "), None);
    assert_eq!(
        AnswerText::for_insert("At 3 pm.\n\nBring  slides.\tThanks").as_deref(),
        Some("At 3 pm. Bring slides. Thanks")
    );
    // Bidi override (U+202E), zero-width space (U+200B), ESC (0x1B), BEL (0x07) stripped.
    assert_eq!(
        AnswerText::for_insert("pay\u{202E}moc.evil \u{200B}now\u{001B}[2J\u{0007}\n\tok")
            .as_deref(),
        Some("paymoc.evil now[2J ok")
    );
    assert_eq!(AnswerText::for_insert("\u{200B}\u{202E} \u{0000}"), None);
}

#[test]
fn answer_text_type_line_escapes_and_for_copy_preserves_newlines() {
    let line = AnswerText::type_line(r#"Say "hi" \ bye"#).expect("non-empty type_line");
    assert_eq!(line, r#"type "Say \"hi\" \\ bye""#);
    assert_eq!(AnswerText::type_line("   \n\u{200B}  "), None);

    assert_eq!(
        AnswerText::for_copy("  Line one\nLine two \n").as_deref(),
        Some("Line one\nLine two")
    );
    assert_eq!(AnswerText::for_copy(" \n\t "), None);
}

#[test]
fn answer_text_and_prefix_scalars_count_unicode_scalars_not_graphemes() {
    assert_eq!(WireLimits::TYPE_CHARS, 2_000);
    assert_eq!(WireLimits::MEMORY_CHARS, 2_000);
    assert_eq!(prefix_scalars("abc", 5), "abc");
    assert_eq!(prefix_scalars("abc", 2), "ab");
    assert_eq!(prefix_scalars("abc", 0), "");

    // Thumbs-up + medium skin tone = 1 grapheme cluster, 2 Unicode scalars.
    let thumb = "\u{1F44D}\u{1F3FD}";
    assert_eq!(thumb.chars().count(), 2);
    let repeated = thumb.repeat(1_500); // 3,000 Unicode scalars
    let inserted = AnswerText::for_insert(&repeated).expect("non-empty emoji insert");
    assert_eq!(inserted.chars().count(), WireLimits::TYPE_CHARS);

    // Family emoji (7 scalars) truncated on scalar boundaries cleanly.
    let family = "👨‍👩‍👧‍👦";
    assert_eq!(family.chars().count(), 7);
    let capped = prefix_scalars(&family.repeat(400), WireLimits::MEMORY_CHARS);
    assert_eq!(capped.chars().count(), WireLimits::MEMORY_CHARS);
}

#[test]
fn is_control_or_format_covers_cc_and_cf_ranges() {
    // Cc controls
    assert!(is_control_or_format('\u{0000}'));
    assert!(is_control_or_format('\u{0007}'));
    assert!(is_control_or_format('\u{001B}'));
    assert!(is_control_or_format('\u{007F}'));
    // Cf format characters: soft hyphen, ZWSP, LRM/RLM, bidi overrides, BOM, tag chars
    for c in [
        '\u{00AD}',
        '\u{061C}',
        '\u{200B}',
        '\u{200F}',
        '\u{202E}',
        '\u{2060}',
        '\u{FEFF}',
        '\u{E0001}',
        '\u{E007F}',
    ] {
        assert!(
            is_control_or_format(c),
            "expected Cf for U+{:04X}",
            c as u32
        );
    }
    // Normal printable ASCII, space, and emoji are not control/format.
    for c in ['a', 'Z', ' ', '0', 'é', '🚀'] {
        assert!(
            !is_control_or_format(c),
            "unexpected control/format for {c:?}"
        );
    }
}

// ============================================================================
// 2. MicrophoneChoice (CompanionTests)
// ============================================================================

#[test]
fn microphone_choice_resolves_connected_and_falls_back_to_default() {
    let devices = vec![
        AudioInputDevice::new(41, "BuiltIn", "MacBook Pro Microphone"),
        AudioInputDevice::new(77, "USB-1", "Studio Mic"),
    ];

    assert_eq!(MicrophoneChoice::resolve(None, &devices), None);
    assert_eq!(
        MicrophoneChoice::resolve(Some("USB-1"), &devices).map(|d| d.id),
        Some(77)
    );
    assert_eq!(MicrophoneChoice::resolve(Some("gone"), &devices), None);

    assert_eq!(MicrophoneChoice::label(None, &devices), "System default");
    assert_eq!(
        MicrophoneChoice::label(Some("USB-1"), &devices),
        "Studio Mic"
    );
    assert!(MicrophoneChoice::label(Some("gone"), &devices).contains("system default"));
    assert!(MicrophoneChoice::label(Some("USB-1"), &[]).contains("system default"));
}

// ============================================================================
// 3. Shortcuts, ShortcutRules & SystemShortcuts
// ============================================================================

#[test]
fn shortcut_parse_combo_aliases_carbon_modifiers_display_and_words() {
    let talk = Shortcut::parse_combo("ctrl+space").expect("ctrl+space");
    assert_eq!(talk, Shortcut::default_talk());
    assert_eq!(talk.display(), "⌃Space");
    assert_eq!(talk.words(), "Control and Space");
    assert_eq!(talk.carbon_modifiers(), 0x1000);

    let all_mods = Shortcut::parse_combo("cmd+shift+option+control+a").expect("all mods");
    assert_eq!(all_mods.carbon_modifiers(), 0x1B00);
    assert_eq!(all_mods.display(), "⌃⌥⇧⌘A");
    assert_eq!(all_mods.words(), "Control, Option, Shift, Command and A");

    let opt_cmd_k = Shortcut::parse_combo("cmd+option+k").expect("cmd+option+k");
    assert_eq!(opt_cmd_k.display(), "⌥⌘K");
    assert_eq!(opt_cmd_k.words(), "Option, Command and K");

    // Trailing literal '+' key (`cmd++`).
    let cmd_plus = Shortcut::parse_combo("cmd++").expect("cmd++");
    assert_eq!(cmd_plus.key_code, 24);
    assert!(cmd_plus.modifiers.contains(&Modifier::Cmd));

    // Invalid combos: empty, lone '+', modifier-only, two keys, fn modifier.
    assert_eq!(Shortcut::parse_combo(""), None);
    assert_eq!(Shortcut::parse_combo("+"), None);
    assert_eq!(Shortcut::parse_combo("cmd+shift"), None);
    assert_eq!(Shortcut::parse_combo("a+b"), None);
    assert_eq!(Shortcut::parse_combo("fn+space"), None);

    // Raw flags extraction & unknown key code fallback display.
    let flags_mods = Shortcut::modifiers_from_flags(0x0004_0000 | 0x0010_0000);
    assert_eq!(
        flags_mods,
        BTreeSet::from([Modifier::Control, Modifier::Cmd])
    );
    assert_eq!(Shortcut::new(200, [Modifier::Cmd]).display(), "⌘Key 200");
    assert_eq!(Shortcut::new(105, []).display(), "F13");
    assert_eq!(Shortcut::new(105, []).words(), "F13");
}

#[test]
fn shortcut_rules_refuse_system_shortcuts_escape_and_plain_keys() {
    for combo in [
        "cmd+space",
        "cmd+tab",
        "shift+cmd+4",
        "cmd+q",
        "control+cmd+q",
        "cmd+c",
        "cmd+v",
        "control+up",
        "control+cmd+space",
        "cmd+w",
    ] {
        let s = Shortcut::parse_combo(combo).unwrap_or_else(|| panic!("parse {combo}"));
        let conflict = ShortcutRules::conflict(&s, None)
            .unwrap_or_else(|| panic!("expected conflict for {combo}"));
        assert!(conflict.blocking, "{combo} should be blocking");
        assert!(
            conflict.message.contains("macOS"),
            "{combo} message: {}",
            conflict.message
        );
        assert!(!ShortcutRules::allowed(&s, None), "{combo} must be refused");
    }

    let spotlight = Shortcut::parse_combo("cmd+space").unwrap();
    assert_eq!(
        ShortcutRules::conflict(&spotlight, None).unwrap().message,
        "⌘Space is used by macOS for Spotlight."
    );

    // Escape (plain or modified) is always reserved.
    let esc = Shortcut::parse_combo("escape").unwrap();
    assert!(ShortcutRules::conflict(&esc, None).unwrap().blocking);
    let ctrl_esc = Shortcut::parse_combo("control+escape").unwrap();
    assert!(
        ShortcutRules::conflict(&ctrl_esc, None)
            .unwrap()
            .message
            .contains("Esc twice")
    );

    // Plain typing keys and Shift-only keys are refused; function keys need no modifier.
    assert!(
        ShortcutRules::conflict(&Shortcut::parse_combo("k").unwrap(), None)
            .unwrap()
            .blocking
    );
    assert!(
        ShortcutRules::conflict(&Shortcut::parse_combo("shift+k").unwrap(), None)
            .unwrap()
            .blocking
    );
    let f13 = Shortcut::new(105, []);
    assert!(f13.is_function_key());
    assert!(ShortcutRules::allowed(&f13, None));
}

#[test]
fn shortcut_rules_talk_stop_and_multi_shortcut_uniqueness() {
    let k = Shortcut::parse_combo("option+cmd+k").unwrap();
    assert_eq!(
        ShortcutRules::conflict(&k, Some(&k)).unwrap().message,
        "Talk and stop need different shortcuts."
    );
    assert!(ShortcutRules::allowed(&k, Some(&Shortcut::default_talk())));

    let dup = ShortcutRules::conflict_many(&Shortcut::default_talk(), &[Shortcut::default_talk()])
        .expect("duplicate Freefall shortcut");
    assert!(dup.blocking);
    assert!(dup.message.contains("already a Freefall shortcut"));
    assert!(!ShortcutRules::allowed_many(
        &Shortcut::new(Shortcut::ESCAPE_KEY_CODE, [Modifier::Control]),
        &[]
    ));
    assert!(!ShortcutRules::allowed_many(
        &Shortcut::parse_combo("cmd+space").unwrap(),
        &[]
    ));
}

#[test]
fn shortcut_rules_default_talk_warning_and_default_open_safety() {
    // Default talk (⌃Space) warns non-blockingly and stays allowed.
    let talk_conflict = ShortcutRules::conflict(&Shortcut::default_talk(), None).unwrap();
    assert!(!talk_conflict.blocking);
    assert!(talk_conflict.message.contains("input source"));
    assert!(ShortcutRules::allowed(&Shortcut::default_talk(), None));

    let custom = Shortcut::parse_combo("control+option+cmd+.").unwrap();
    assert_eq!(ShortcutRules::conflict(&custom, None), None);
    assert_eq!(custom.display(), "⌃⌥⌘.");

    // Default open (⇧⌘Space) has no conflicts and never collides with talk or VoiceOver.
    let open = Shortcut::default_open();
    assert_eq!(open.display(), "⇧⌘Space");
    assert_eq!(ShortcutRules::conflict(&open, None), None);
    assert_ne!(open, Shortcut::default_talk());
    assert_ne!(open, SystemShortcuts::fallback_talk());
    assert!(
        !open
            .modifiers
            .is_superset(&BTreeSet::from([Modifier::Control, Modifier::Option]))
    );
    assert!(ShortcutRules::allowed_many(
        &open,
        &[Shortcut::default_talk()]
    ));
}

#[test]
fn system_shortcuts_input_source_table_defaults_disabled_and_moved() {
    let ctrl_space = Shortcut::new(Shortcut::SPACE_KEY_CODE, [Modifier::Control]);
    let ctrl_opt_space = Shortcut::new(
        Shortcut::SPACE_KEY_CODE,
        [Modifier::Control, Modifier::Option],
    );

    // Explicit table with entries 60 and 61 enabled.
    let mut table = BTreeMap::new();
    table.insert("60".to_string(), hot_key_entry(true, 49, 262_144));
    table.insert("61".to_string(), hot_key_entry(true, 49, 786_432));
    assert_eq!(
        SystemShortcuts::input_source_shortcuts(Some(&table)),
        vec![ctrl_space.clone(), ctrl_opt_space.clone()]
    );

    // Missing table or empty map falls back to macOS defaults.
    assert!(SystemShortcuts::input_source_shortcuts(None).contains(&ctrl_space));
    let empty = BTreeMap::new();
    assert!(SystemShortcuts::input_source_shortcuts(Some(&empty)).contains(&ctrl_space));

    // Disabled or moved entry 60 is not held.
    let mut disabled = BTreeMap::new();
    disabled.insert("60".to_string(), hot_key_entry(false, 49, 262_144));
    assert!(!SystemShortcuts::holds(&ctrl_space, Some(&disabled), 3));

    let mut moved = BTreeMap::new();
    moved.insert("60".to_string(), hot_key_entry(true, 49, 1_048_576)); // Cmd+Space
    assert!(!SystemShortcuts::holds(&ctrl_space, Some(&moved), 3));

    // Single keyboard layout never holds ⌃Space; multi-layout switches to ⌃⇧Space.
    assert!(!SystemShortcuts::holds(&ctrl_space, None, 1));
    assert_eq!(
        SystemShortcuts::default_talk(None, 1),
        Shortcut::default_talk()
    );
    let multi_talk = SystemShortcuts::default_talk(None, 2);
    assert_eq!(multi_talk, SystemShortcuts::fallback_talk());
    assert_eq!(multi_talk.display(), "⌃⇧Space");
    assert!(ShortcutRules::allowed(&multi_talk, None));
    assert_eq!(ShortcutRules::conflict(&multi_talk, None), None);
    assert!(!SystemShortcuts::holds(&multi_talk, None, 2));

    assert!(SystemShortcuts::moved_note(&ctrl_space, &multi_talk).contains("⌃⇧Space"));
    assert!(SystemShortcuts::note(&ctrl_space).contains("switches the keyboard input source"));

    // Default open is never held regardless of keyboard layout count.
    for sources in [1, 2, 5] {
        assert!(!SystemShortcuts::holds(
            &Shortcut::default_open(),
            None,
            sources
        ));
        assert_ne!(
            SystemShortcuts::default_talk(None, sources),
            Shortcut::default_open()
        );
    }
}

#[test]
fn companion_settings_resolve_for_host_migrates_once_and_respects_user_choice() {
    let ctrl_space = Shortcut::default_talk();
    let fallback = SystemShortcuts::fallback_talk();

    // Fresh install on multi-layout host: uses fallback without `moved` or `should_persist`.
    let fresh1 = CompanionSettings::resolve_for_host(None, false, None, 2);
    assert_eq!(fresh1.settings.talk, fallback);
    assert!(!fresh1.moved);
    assert!(!fresh1.should_persist);
    // Repeated fresh launch keeps fallback (regression).
    let fresh2 = CompanionSettings::resolve_for_host(None, false, None, 2);
    assert_eq!(fresh2.settings.talk, fallback);
    assert!(!fresh2.moved);

    // Saved ⌃Space on multi-layout host migrates once, preserving other settings and dropping clashing stop.
    let saved = CompanionSettings {
        talk: ctrl_space.clone(),
        stop: Some(fallback.clone()),
        open: Some(Shortcut::default_open()),
        microphone_uid: Some("USB-1".to_string()),
        memory_enabled: false,
    };
    let migrated = CompanionSettings::resolve_for_host(Some(saved), false, None, 5);
    assert!(migrated.moved);
    assert!(migrated.should_persist);
    assert_eq!(migrated.settings.talk, fallback);
    assert_eq!(migrated.settings.stop, None);
    assert_eq!(migrated.settings.microphone_uid.as_deref(), Some("USB-1"));
    assert!(!migrated.settings.memory_enabled);

    // Once already moved, user intentionally re-picking ⌃Space keeps it.
    let intentional = CompanionSettings::default();
    let kept = CompanionSettings::resolve_for_host(Some(intentional), true, None, 5);
    assert_eq!(kept.settings.talk, ctrl_space);
    assert!(!kept.moved);
    assert!(!kept.should_persist);

    // Saved ⌃Space on single-keyboard host stays put.
    let single =
        CompanionSettings::resolve_for_host(Some(CompanionSettings::default()), false, None, 1);
    assert_eq!(single.settings.talk, ctrl_space);
    assert!(!single.moved);

    // Saved custom shortcut is untouched on multi-layout host.
    let custom_talk = Shortcut::new(40, [Modifier::Option, Modifier::Cmd]);
    let custom = CompanionSettings {
        talk: custom_talk.clone(),
        ..CompanionSettings::default()
    };
    let custom_res = CompanionSettings::resolve_for_host(Some(custom), false, None, 5);
    assert_eq!(custom_res.settings.talk, custom_talk);
    assert!(!custom_res.moved);
}

#[test]
fn companion_settings_sanitize_and_deserialize_open_missing_vs_explicit_null() {
    // Defaults match Freefall contract.
    let def = CompanionSettings::default();
    assert_eq!(def.talk, Shortcut::default_talk());
    assert_eq!(def.stop, None);
    assert_eq!(def.open, Some(Shortcut::default_open()));
    assert_eq!(def.microphone_uid, None);
    assert!(def.memory_enabled);

    // Sanitize drops unsafe talk (reverts to default_talk) and clashing stop/open.
    let mut s = CompanionSettings {
        talk: Shortcut::parse_combo("cmd+space").unwrap(),
        stop: Some(Shortcut::new(Shortcut::ESCAPE_KEY_CODE, [])),
        open: Some(Shortcut::default_talk()),
        microphone_uid: Some("USB-1".to_string()),
        memory_enabled: false,
    };
    s.sanitize();
    assert_eq!(s.talk, Shortcut::default_talk());
    assert_eq!(s.stop, None);
    assert_eq!(s.open, None);
    assert!(!s.memory_enabled);

    // Talk equal to open: talk wins, open is dropped.
    let mut clash = CompanionSettings {
        talk: Shortcut::default_open(),
        open: Some(Shortcut::default_open()),
        ..CompanionSettings::default()
    };
    clash.sanitize();
    assert_eq!(clash.talk, Shortcut::default_open());
    assert_eq!(clash.open, None);

    // Deserialize without `open` key -> defaults to Some(Shortcut::default_open()).
    let missing_open: Vec<(&str, bool)> = vec![("memoryEnabled", false)];
    let de: MapDeserializer<_, DeValueError> = MapDeserializer::new(missing_open.into_iter());
    let decoded = CompanionSettings::deserialize(de).expect("deserialize missing open");
    assert_eq!(decoded.open, Some(Shortcut::default_open()));
    assert_eq!(decoded.talk, Shortcut::default_talk());
    assert!(!decoded.memory_enabled);

    // Deserialize with explicit `"open": null` -> stays None.
    let explicit_null: Vec<(&str, ())> = vec![("open", ())];
    let de2: MapDeserializer<_, DeValueError> = MapDeserializer::new(explicit_null.into_iter());
    let decoded2 = CompanionSettings::deserialize(de2).expect("deserialize null open");
    assert_eq!(decoded2.open, None);

    // Deserialize with microphoneUID only keeps defaults for talk and memoryEnabled.
    let mic_only: Vec<(&str, &str)> = vec![("microphoneUID", "USB-1")];
    let de3: MapDeserializer<_, DeValueError> = MapDeserializer::new(mic_only.into_iter());
    let decoded3 = CompanionSettings::deserialize(de3).expect("deserialize mic only");
    assert_eq!(decoded3.microphone_uid.as_deref(), Some("USB-1"));
    assert_eq!(decoded3.talk, Shortcut::default_talk());
    assert!(decoded3.memory_enabled);
}

// ============================================================================
// 4. CompanionNotice & ReconnectPolicy (CompanionNoticeTests)
// ============================================================================

#[test]
fn companion_notice_fit_preserves_whole_words_and_trims_dangling_punctuation() {
    let long = "Task failed: ProviderError: HTTP 429 from generativelanguage.googleapis.com: RESOURCE_EXHAUSTED";
    let fitted = CompanionNotice::fit(long, CompanionNotice::LIMIT);
    assert!(fitted.chars().count() <= CompanionNotice::LIMIT);
    assert_eq!(fitted, "Task failed: ProviderError: HTTP 429…");

    assert_eq!(
        CompanionNotice::fit("Blocked for safety", CompanionNotice::LIMIT),
        "Blocked for safety"
    );
    assert_eq!(
        CompanionNotice::fit("two\nlines   and  spaces", CompanionNotice::LIMIT),
        "two lines and spaces"
    );
    assert_eq!(
        CompanionNotice::fit(&"x".repeat(60), CompanionNotice::LIMIT)
            .chars()
            .count(),
        CompanionNotice::LIMIT
    );
    assert_eq!(
        CompanionNotice::fit(
            "Stopped because the window closed, and then something else",
            CompanionNotice::LIMIT
        ),
        "Stopped because the window closed, and…"
    );
    // No dangling comma before ellipsis.
    assert_eq!(
        CompanionNotice::fit(
            "Stopped because the window had closed, then more",
            CompanionNotice::LIMIT
        ),
        "Stopped because the window had closed…"
    );
    // Edge limits 0 and 1.
    assert_eq!(CompanionNotice::fit("hello", 0), "");
    assert_eq!(CompanionNotice::fit("hello", 1), "…");
}

#[test]
fn companion_notice_error_codes_fit_forty_chars_and_retype_stuck_distinction() {
    let long = "detail ".repeat(30);
    for code in [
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
        "task",
        "error",
        "something_new",
    ] {
        let n = CompanionNotice::error(code, &long);
        assert!(
            n.short.chars().count() <= CompanionNotice::LIMIT,
            "{code}: {}",
            n.short
        );
        assert!(!n.short.is_empty());
        assert_eq!(n.full, long.trim());
    }

    // Retype stuck vs generic stuck.
    let retype = "Stopped: the same text was typed in 2 turns in a row without finishing the task, so it was not typed a third time (the field may now hold it twice). Check the field.";
    let n_retype = CompanionNotice::error("stuck", retype);
    assert_eq!(n_retype.short, "Typed the same text again, so I stopped");
    assert!(n_retype.short.chars().count() <= CompanionNotice::LIMIT);
    assert_eq!(n_retype.full, retype);

    let other_stuck = "Stopped: the same actions kept repeating without progress";
    assert_eq!(
        CompanionNotice::error("stuck", other_stuck).short,
        "Stuck on the same step, so I stopped"
    );

    // Short error passes through unchanged.
    let short_err = CompanionNotice::error("audio_empty", "No audio: hold the talk keys");
    assert_eq!(short_err.short, "No audio: hold the talk keys");
    assert_eq!(short_err.full, short_err.short);
}

#[test]
fn companion_notice_model_errors_append_next_step_without_duplication() {
    let quota = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached";
    let q = CompanionNotice::error("task", quota);
    assert_eq!(q.short, "The model is busy or out of quota");
    assert_eq!(
        q.full,
        format!("{quota}. Wait a minute or pick another model.")
    );

    let key = "Task failed: ProviderError: HTTP 401 from api.example.com: invalid api key provided [redacted]";
    let k = CompanionNotice::error("task", key);
    assert_eq!(k.short, "The model refused the key");
    assert_eq!(
        k.full,
        format!("{key}. Re-enter the key in Settings > Models.")
    );

    let slow = "Task failed: ProviderError: the Codex turn took longer than 120 s, so it was stopped by Freefall";
    let s = CompanionNotice::error("task", slow);
    assert_eq!(s.short, "The model took too long");
    assert!(s.full.ends_with("Try again, or pick a faster model."));

    let net = "Task failed: ConnectError: could not connect to api.example.com";
    let net_notice = CompanionNotice::error("task", net);
    assert_eq!(net_notice.short, "Could not reach the model");
    assert!(
        net_notice
            .full
            .ends_with("Check your connection or proxy, then try again.")
    );

    // Brain already included guidance -> not duplicated.
    let brain = "Model call failed (gemini): Wait a minute or pick another model. (the model call failed after one retry: HTTP 429)";
    assert_eq!(CompanionNotice::error("task", brain).full, brain);

    // Short model error still gets next step.
    assert_eq!(
        CompanionNotice::error("task", "HTTP 401").full,
        "HTTP 401. Re-enter the key in Settings > Models."
    );

    // Named non-model error codes keep their exact words.
    let stopped = "Task exceeded its time limit";
    assert_eq!(CompanionNotice::error("timeout", stopped).full, stopped);
    assert_eq!(
        CompanionNotice::error("task", "Blocked for safety").full,
        "Blocked for safety"
    );
}

#[test]
fn companion_notice_connection_lifecycle_and_reconnect_policy() {
    let r = CompanionNotice::reconnecting("The network connection was lost.", 2, 5);
    assert_eq!(r.short, "Lost the brain. Reconnecting");
    assert!(r.short.chars().count() <= CompanionNotice::LIMIT);
    assert!(r.full.contains("The network connection was lost."));
    assert!(r.full.contains("try 2 of 5"));

    let g = CompanionNotice::gave_up("Could not connect to the server.", 5);
    assert_eq!(g.short, "Can't reach the brain");
    assert!(g.full.contains("after 5 tries"));
    assert!(g.full.contains("Settings > Brain"));

    let back = CompanionNotice::reconnected();
    assert_eq!(back.short, "Back online");

    let policy = ReconnectPolicy::default();
    assert_eq!(policy.tries(), 5);
    let schedule: Vec<f64> = (1..=5).filter_map(|i| policy.delay_before(i)).collect();
    assert_eq!(schedule, vec![0.5, 1.0, 2.0, 4.0, 8.0]);
    assert_eq!(policy.delay_before(0), None);
    assert_eq!(policy.delay_before(6), None);
}

#[test]
fn companion_notice_live_refused_matrix_for_local_models_and_whisper_server() {
    let models: [Option<&str>; 4] = [
        Some("Parakeet v3"),
        Some("Whisper Small"),
        Some("Moonshine Base"),
        None,
    ];
    for model in models {
        for whisper_server in [true, false] {
            let n = CompanionNotice::live_refused(model, whisper_server);
            assert!(
                n.short.ends_with(": Live is off"),
                "model={model:?} server={whisper_server}: {}",
                n.short
            );
            assert!(n.short.chars().count() <= CompanionNotice::LIMIT);
            assert!(n.full.starts_with("To use Live, "));
            assert!(n.full.chars().count() <= 200, "full too long: {}", n.full);
            if let Some(name) = model {
                assert!(n.short.starts_with(name));
                assert!(n.full.contains("choose Cloud"));
            }
        }
    }
}

// ============================================================================
// 5. CompanionState, IndicatorKind & SpeechBubble
// ============================================================================

#[test]
fn companion_state_labels_acting_flags_and_indicator_kind_matrix() {
    // Round-trip labels and words.
    for (label, expected) in [
        ("Listening", CompanionState::Listening),
        ("Thinking", CompanionState::Thinking),
        ("Working", CompanionState::Working),
        ("Paused", CompanionState::Paused),
        ("Waiting for you", CompanionState::Waiting),
        ("Error", CompanionState::Error),
        ("Done", CompanionState::Done),
        ("Unknown", CompanionState::Idle),
    ] {
        let parsed = CompanionState::from_label(label);
        assert_eq!(parsed, expected);
        if expected != CompanionState::Idle {
            assert_eq!(parsed.word(), label);
        } else {
            assert_eq!(parsed.word(), "");
        }
    }

    // Acting states show Pill when companion is on, Capsule when off.
    for s in [
        CompanionState::Thinking,
        CompanionState::Working,
        CompanionState::Waiting,
        CompanionState::Paused,
    ] {
        assert!(s.is_acting());
        assert_eq!(IndicatorKind::resolve(s, true, false), IndicatorKind::Pill);
        assert_eq!(
            IndicatorKind::resolve(s, false, false),
            IndicatorKind::Capsule
        );
    }

    // Terminal dwell states show Capsule when companion is off; Idle shows None.
    assert!(CompanionState::Done.is_terminal_dwell());
    assert!(CompanionState::Error.is_terminal_dwell());
    assert_eq!(
        IndicatorKind::resolve(CompanionState::Done, false, false),
        IndicatorKind::Capsule
    );
    assert_eq!(
        IndicatorKind::resolve(CompanionState::Error, false, false),
        IndicatorKind::Capsule
    );
    assert_eq!(
        IndicatorKind::resolve(CompanionState::Idle, false, false),
        IndicatorKind::None
    );
    // Confirmation pending always shows an indicator even in Idle with companion off.
    assert_eq!(
        IndicatorKind::resolve(CompanionState::Idle, false, true),
        IndicatorKind::Capsule
    );
    assert_eq!(
        IndicatorKind::resolve(CompanionState::Idle, true, true),
        IndicatorKind::Pill
    );
}

#[test]
fn speech_bubble_before_start_regression_and_transcript_never_expires() {
    // Regression #210: frame timestamp before bubble start clamps to 0 visible chars.
    let say = CompanionBubble::new("Working on it", BubbleStyle::Say, 100.0, false);
    assert_eq!(say.visible_chars(99.9), 0);
    assert_eq!(say.visible_text(99.9), "");
    assert_eq!(say.opacity(99.9), 1.0);
    assert!(!say.expired(99.9));

    // Types on then expires after dwell + fade.
    let done = CompanionBubble::new("Done already", BubbleStyle::Say, 100.0, false);
    assert_eq!(done.visible_chars(100.0), 0);
    assert_eq!(done.visible_chars(101.0), done.text.chars().count());
    assert_eq!(done.visible_text(101.0), "Done already");
    assert!(!done.expired(100.0));
    assert!(done.expired(130.0));

    // Transcript bubble shows its whole text even before start and never expires.
    let tr = CompanionBubble::new("open Chrome", BubbleStyle::Transcript, 100.0, false);
    assert_eq!(tr.visible_chars(99.0), tr.text.chars().count());
    assert_eq!(tr.visible_text(99.0), "open Chrome");
    assert!(!tr.expired(10_000.0));
    assert_eq!(tr.opacity(10_000.0), 1.0);
}

#[test]
fn speech_bubble_streamed_partial_grows_smoothly_and_withdraw_preserves_complete() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    m.say_partial("It says", 100.0);
    assert!(m.bubble.as_ref().unwrap().partial);
    assert_eq!(m.bubble.as_ref().unwrap().start, 100.0);

    let shown = m.bubble.as_ref().unwrap().visible_chars(100.1);
    assert!(shown > 0);

    // Extending partial keeps visible character count smooth (no restart/jump).
    m.say_partial("It says No search", 100.1);
    assert_eq!(m.bubble.as_ref().unwrap().visible_chars(100.1), shown);

    // Completing with full line keeps start < now and matches whole-line dwell/fade.
    m.say("It says No search yet.", 100.2);
    let b = m.bubble.clone().unwrap();
    assert_eq!(b.text, "It says No search yet.");
    assert!(!b.partial);
    assert!(b.start < 100.2);

    let whole = CompanionBubble::new(&b.text, BubbleStyle::Say, 0.0, false);
    let typed = CompanionBubble::MAX_TYPE_ON
        .min(CompanionBubble::BASE_CHAR_INTERVAL * (b.text.chars().count() as f64));
    assert_eq!(
        b.visible_chars(b.start + typed + 0.001),
        b.text.chars().count()
    );
    assert_eq!(b.expired(b.start + 10.0), whole.expired(10.0));
    assert!((b.opacity(b.start + typed + 3.5) - whole.opacity(typed + 3.5)).abs() < 1e-9);

    // Partial stays opaque until PARTIAL_LIMIT, then expires.
    let partial = CompanionBubble::new("It says", BubbleStyle::Say, 100.0, true);
    assert!(!partial.expired(110.0));
    assert_eq!(partial.opacity(110.0), 1.0);
    assert!(partial.expired(100.0 + CompanionBubble::PARTIAL_LIMIT + 1.0));

    // Withdraw clears partial but keeps a complete say bubble.
    m.say_partial("I will delete", 200.0);
    m.withdraw_partial_say();
    assert!(m.bubble.is_none());
    m.say("Done.", 201.0);
    m.withdraw_partial_say();
    assert_eq!(m.bubble.as_ref().map(|b| b.text.as_str()), Some("Done."));

    // Non-prefix say starts a fresh bubble at `now`.
    m.say_partial("It says", 300.0);
    m.say("Something else.", 300.5);
    assert_eq!(m.bubble.as_ref().unwrap().start, 300.5);
    assert_eq!(m.bubble.as_ref().unwrap().text, "Something else.");
    m.say_partial("Next", 301.0);
    assert_eq!(m.bubble.as_ref().unwrap().start, 301.0);
}

// ============================================================================
// 6. ConfirmPrompt & ConfirmPill Guards (ConfirmPillTests)
// ============================================================================

#[test]
fn confirm_pill_ignores_first_second_and_injected_input_across_all_sources() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m.request_confirm("c1", "Press Send", 10.0, 100.0);
    m.hover_confirm(true, None, 100.0);

    // 0.9 s after appear (< 1.0 s settle): ignored.
    let early = m.answer_confirm(true, ConfirmSource::Click, None, 100.9);
    assert!(matches!(
        early.as_slice(),
        [CompanionEvent::ConfirmApprovalIgnored {
            id,
            source: ConfirmSource::Click,
            reason
        }] if id == "c1" && reason.contains("less than 1 s")
    ));
    assert!(m.confirm.is_some());

    // At 1.0 s with 1.0 s rest: approved.
    let ok = m.answer_confirm(true, ConfirmSource::Click, None, 101.0);
    assert!(m.confirm.is_none());
    assert!(ok.iter().any(|e| matches!(
        e,
        CompanionEvent::ConfirmResolved {
            id,
            approved: true,
            source: ConfirmSource::Click
        } if id == "c1"
    )));

    // Injected input never approves from any source, while denial still counts immediately.
    for reason in [
        "the event was posted by Freefall",
        "Freefall was posting input",
    ] {
        let mut m2 = CompanionMachine::new(Point2D::ZERO, 0.0);
        let _ = m2.request_confirm("c1", "Press Send", 10.0, 100.0);
        for source in [
            ConfirmSource::Click,
            ConfirmSource::Key,
            ConfirmSource::Accessibility,
            ConfirmSource::Program,
        ] {
            let ev = m2.answer_confirm(true, source, Some(reason), 105.0);
            assert!(matches!(
                ev.as_slice(),
                [CompanionEvent::ConfirmApprovalIgnored { reason: r, .. }] if r == reason
            ));
        }
        assert!(m2.confirm.is_some());

        let denied = m2.answer_confirm(false, ConfirmSource::Key, Some(reason), 105.0);
        assert!(m2.confirm.is_none());
        assert!(denied.iter().any(|e| matches!(
            e,
            CompanionEvent::ConfirmResolved {
                approved: false,
                source: ConfirmSource::Key,
                ..
            }
        )));
    }
}

#[test]
fn confirm_pill_requires_pointer_rest_for_click_and_key_but_not_accessibility() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m.request_confirm("c1", "Press Send", 10.0, 100.0);

    // Click at 101.6 without ever resting on the pill -> refused.
    let no_rest = m.answer_confirm(true, ConfirmSource::Click, None, 101.6);
    assert!(matches!(
        no_rest.as_slice(),
        [CompanionEvent::ConfirmApprovalIgnored { reason, .. }]
            if reason == "the pointer was not resting on the pill"
    ));

    // Rest starts at 101.6; click and key at 101.9 (0.3 s < 0.8 s) -> refused.
    m.hover_confirm(true, None, 101.6);
    for src in [ConfirmSource::Click, ConfirmSource::Key] {
        let short_rest = m.answer_confirm(true, src, None, 101.9);
        assert!(matches!(
            short_rest.as_slice(),
            [CompanionEvent::ConfirmApprovalIgnored { reason, .. }]
                if reason.contains("less than 0.8 s")
        ));
    }

    // At 102.4 (0.8 s rest) -> approved.
    let approved = m.answer_confirm(true, ConfirmSource::Click, None, 102.4);
    assert!(m.confirm.is_none());
    assert!(approved.iter().any(|e| matches!(
        e,
        CompanionEvent::ConfirmResolved {
            approved: true,
            source: ConfirmSource::Click,
            ..
        }
    )));

    // Accessibility action needs settle (1.0 s) but no pointer rest.
    let mut m_ax = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m_ax.request_confirm("c2", "Send", 10.0, 100.0);
    let ax_ok = m_ax.answer_confirm(true, ConfirmSource::Accessibility, None, 101.0);
    assert!(m_ax.confirm.is_none());
    assert!(ax_ok.iter().any(|e| matches!(
        e,
        CompanionEvent::ConfirmResolved {
            id,
            approved: true,
            source: ConfirmSource::Accessibility
        } if id == "c2"
    )));
    assert_eq!(
        ConfirmSource::Accessibility.as_str(),
        "accessibility action"
    );
}

#[test]
fn confirm_pill_hover_pauses_countdown_and_pointer_poll_or_injected_resets_rest() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m.request_confirm("c1", "Press Send", 10.0, 100.0);

    // Fast move off pill detected via pointer_polled(false) clears rest.
    m.hover_confirm(true, None, 101.0);
    assert!(m.confirm.as_ref().unwrap().armed(102.0));
    m.pointer_polled(true, 102.0);
    assert!(m.confirm.as_ref().unwrap().armed(102.0));
    m.pointer_polled(false, 102.0);
    m.hover_confirm(true, None, 102.1);
    let immediate = m.answer_confirm(true, ConfirmSource::Click, None, 102.1);
    assert!(matches!(
        immediate.as_slice(),
        [CompanionEvent::ConfirmApprovalIgnored { reason, .. }]
            if reason.contains("less than 0.8 s")
    ));

    // Injected pointer move pauses countdown (hover_start set) but never starts rest.
    let mut m2 = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m2.request_confirm("c1", "Press Send", 10.0, 100.0);
    m2.hover_confirm(true, Some("Freefall was posting input"), 101.0);
    assert_eq!(m2.confirm.as_ref().unwrap().rest_start, None);
    assert_eq!(m2.confirm.as_ref().unwrap().hover_start, Some(101.0));
    assert!((m2.confirm.as_ref().unwrap().remaining(105.0) - 9.0).abs() < 1e-6);
    assert!(!m2.confirm.as_ref().unwrap().armed(105.0));

    // User rest interrupted by injected move resets rest_start to None.
    m2.hover_confirm(false, None, 105.0);
    m2.hover_confirm(true, None, 106.0);
    m2.hover_confirm(true, Some("the event was posted by Freefall"), 106.5);
    assert_eq!(m2.confirm.as_ref().unwrap().rest_start, None);
    assert!(!m2.confirm.as_ref().unwrap().armed(107.0));

    // Next user move starts fresh 0.8 s rest.
    m2.hover_confirm(true, None, 107.1);
    assert!(m2.confirm.as_ref().unwrap().armed(107.9));
}

#[test]
fn confirm_pill_denials_and_timeout_never_wait_for_settle_or_rest() {
    for source in [
        ConfirmSource::Click,
        ConfirmSource::Key,
        ConfirmSource::Program,
    ] {
        let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
        let _ = m.request_confirm("c1", "Press Send", 10.0, 100.0);
        let ev = m.answer_confirm(false, source, None, 100.0);
        assert!(m.confirm.is_none());
        assert_eq!(m.state, CompanionState::Idle);
        assert!(ev.iter().any(|e| matches!(
            e,
            CompanionEvent::ConfirmResolved {
                approved: false,
                source: s,
                ..
            } if *s == source
        )));
    }

    // Countdown timeout automatically denies via Program source.
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    let _ = m.request_confirm("c1", "Press Send", 10.0, 100.0);
    let ev = m.advance(Point2D::ZERO, 110.1);
    assert!(m.confirm.is_none());
    assert_eq!(m.state, CompanionState::Idle);
    assert!(ev.iter().any(|e| matches!(
        e,
        CompanionEvent::ConfirmResolved {
            approved: false,
            source: ConfirmSource::Program,
            ..
        }
    )));
    // ConfirmPrompt::new enforces minimum 1.0 s countdown.
    let short_prompt = ConfirmPrompt::new("c0", "Quick", 0.2, 50.0);
    assert_eq!(short_prompt.total, 1.0);
}

#[test]
fn confirm_leaving_waiting_state_declines_pending_prompt_and_cancels_preview() {
    let mut m = CompanionMachine::new(Point2D::new(10.0, 20.0), 0.0);
    let _ = m.preview_to(Point2D::new(900.0, 500.0), 1.0);
    assert!(m.previewing);

    let _ = m.request_confirm("k1", "click 900 500", 10.0, 1.1);
    assert_eq!(m.state, CompanionState::Waiting);

    // Transitioning away from Waiting declines pending confirmation cleanly and cancels preview.
    let ev = m.set_state(CompanionState::Idle, None, 1.5);
    assert!(m.confirm.is_none());
    assert!(!m.previewing);
    assert!(ev.iter().any(|e| matches!(
        e,
        CompanionEvent::ConfirmResolved {
            id,
            approved: false,
            source: ConfirmSource::Program
        } if id == "k1"
    )));
}

// ============================================================================
// 7. FlightPlan, CompanionMachine Physics, Ink & Lifecycle
// ============================================================================

#[test]
fn flight_plan_arc_speeds_tilt_clamp_and_trail_samples() {
    let from = Point2D::new(100.0, 400.0);
    let to = Point2D::new(900.0, 400.0);

    let slow = FlightPlan::plan(from, to, 10.0, FlightSpeed::Slow);
    let normal = FlightPlan::plan(from, to, 10.0, FlightSpeed::Normal);
    let fast = FlightPlan::plan(from, to, 10.0, FlightSpeed::Fast);

    assert!(slow.duration > normal.duration);
    assert!(normal.duration > fast.duration);
    // Upward arc in top-down coordinates means control.y < midpoint.y.
    assert!(normal.control.y < 400.0);

    // Endpoints match exact start and end; midpoint lifts upward and tilts within MAX_TILT.
    let (p0, tilt0, scale0) = normal.pose(10.0);
    assert_eq!(p0, from);
    assert_eq!(tilt0, 0.0);
    assert_eq!(scale0, 1.0);

    let mid_t = 10.0 + normal.duration * 0.5;
    let (pm, tilt_m, scale_m) = normal.pose(mid_t);
    assert!(pm.y < 400.0);
    assert!(tilt_m.abs() <= FlightPlan::MAX_TILT);
    assert!((scale_m - 1.12).abs() < 1e-6);

    let trail = normal.trail(mid_t);
    assert!(!trail.is_empty());
    assert!(trail.len() <= FlightPlan::TRAIL_SAMPLES);
    // Trail dots shrink and fade from newest to oldest.
    for w in trail.windows(2) {
        assert!(w[0].size > w[1].size);
        assert!(w[0].alpha > w[1].alpha);
    }

    // Finished flight yields empty trail and lands on `to`.
    let end_t = 10.0 + normal.duration;
    assert!(normal.finished(end_t));
    assert!(normal.trail(end_t).is_empty());
    assert_eq!(normal.pose(end_t).0, to);
}

#[test]
fn companion_machine_fly_landing_ripple_reduce_motion_and_preview_cancel() {
    let mut m = CompanionMachine::new(Point2D::new(50.0, 60.0), 0.0);
    let target = Point2D::new(900.0, 500.0);

    // Preview flight lands without emitting a click ripple.
    let _ = m.preview_to(target, 1.0);
    assert!(m.previewing);
    let ev_preview = m.advance(Point2D::new(50.0, 60.0), 5.0);
    assert!(
        !ev_preview
            .iter()
            .any(|e| matches!(e, CompanionEvent::ClickRipple { .. }))
    );
    assert!((m.pose.tip.x - target.x).abs() < 1e-6);

    // Cancelling preview glides back home without ripple.
    m.cancel_preview(Point2D::new(50.0, 60.0), 5.1);
    assert!(!m.previewing);
    let ev_home = m.advance(Point2D::new(50.0, 60.0), 8.0);
    assert!(
        !ev_home
            .iter()
            .any(|e| matches!(e, CompanionEvent::ClickRipple { .. }))
    );
    assert!((m.pose.tip.x - (50.0 + CompanionMachine::REST_OFFSET.x)).abs() < 1e-6);

    // Real action flight emits ClickRipple on landing and LandingReady after 50 ms.
    let ev_start = m.fly_to(target, Some(77), 10.0);
    assert_eq!(ev_start, vec![CompanionEvent::AnimationStarted]);
    let ev_land = m.advance(Point2D::ZERO, 13.0);
    assert!(
        ev_land
            .iter()
            .any(|e| matches!(e, CompanionEvent::ClickRipple { at } if *at == target))
    );
    assert!(
        ev_land
            .iter()
            .any(|e| matches!(e, CompanionEvent::LandingReady { token: 77 }))
    );

    // Reduce motion jumps immediately and fires LandingReady after 150 ms.
    m.reduce_motion = true;
    let _ = m.fly_to(Point2D::new(200.0, 300.0), Some(88), 20.0);
    assert_eq!(m.pose.tip, Point2D::new(200.0, 300.0));
    let before = m.advance(Point2D::ZERO, 20.1);
    assert!(
        !before
            .iter()
            .any(|e| matches!(e, CompanionEvent::LandingReady { .. }))
    );
    let after = m.advance(Point2D::ZERO, 20.16);
    assert!(
        after
            .iter()
            .any(|e| matches!(e, CompanionEvent::LandingReady { token: 88 }))
    );
}

#[test]
fn companion_machine_state_dwell_error_shake_breathing_and_mic_envelope() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);
    assert!(!m.wants_fast_steps());

    // Error state triggers shake for 0.4 s and resets to Idle after 4.0 s dwell.
    let _ = m.show_error("Something went wrong during execution", 1.0);
    assert_eq!(m.state, CompanionState::Error);
    assert!(m.label_text.chars().count() <= CompanionNotice::LIMIT);
    assert!(m.wants_fast_steps());

    let _ = m.advance(Point2D::ZERO, 1.05);
    assert!(m.pose.shake.abs() > 0.0);
    let _ = m.advance(Point2D::ZERO, 1.45);
    assert_eq!(m.pose.shake, 0.0);

    // Still Error at 4.9 s, returns to Idle after 5.0 s.
    let _ = m.advance(Point2D::ZERO, 4.9);
    assert_eq!(m.state, CompanionState::Error);
    let _ = m.advance(Point2D::ZERO, 5.1);
    assert_eq!(m.state, CompanionState::Idle);
    assert_eq!(m.label_text, "");

    // Idle breathing starts BREATH_DELAY (2.0 s) after returning to Idle.
    let _ = m.advance(Point2D::ZERO, 6.5);
    assert_eq!(m.pose.breath, 0.0);
    let _ = m.advance(Point2D::ZERO, 8.0);
    assert!(m.pose.breath > 0.0);

    // Mic envelope ignores quiet floor, attacks quickly, and decays back to zero.
    assert!(!m.set_mic_level(CompanionMachine::QUIET_LEVEL * 0.5));
    assert!(m.set_mic_level(0.9));
    assert!(!m.set_mic_level(0.8)); // already awake
    let _ = m.advance(Point2D::ZERO, 8.05);
    assert!(m.mic_level > 0.5);
    assert!(!m.set_mic_level(0.0));
    for step in 1..=50 {
        let _ = m.advance(Point2D::ZERO, 8.05 + (step as f64) * 0.05);
    }
    assert_eq!(m.mic_level, 0.0);
}

#[test]
fn companion_machine_trace_point_to_hold_ink_cap_and_announce_throttle() {
    let mut m = CompanionMachine::new(Point2D::ZERO, 0.0);

    // point_to sets hold_until past flight duration.
    let _ = m.point_to(Point2D::new(300.0, 200.0), 2.5, 1.0);
    assert!(m.hold_until.unwrap() > 3.5);

    // trace flies to start, traces polyline, then finishes at end point.
    let delay = m.trace(
        vec![
            Point2D::new(100.0, 100.0),
            Point2D::new(200.0, 100.0),
            Point2D::new(200.0, 200.0),
        ],
        1.0,
        10.0,
    );
    assert!(delay > 0.0);
    let _ = m.advance(Point2D::ZERO, 10.0 + delay + 0.5);
    assert!((m.pose.tip.x - 200.0).abs() < 1e-6);
    assert!((m.pose.tip.y - 100.0).abs() < 1e-6);
    let _ = m.advance(Point2D::ZERO, 10.0 + delay + 1.05);
    assert!((m.pose.tip.y - 200.0).abs() < 1e-6);

    // Ink cap keeps only newest 24 items; opacity fades over last `fade` seconds.
    for i in 0..30u64 {
        m.draw_ink(CompanionInk {
            id: i,
            shape: "rect".to_string(),
            rect: Rect2D::new(0.0, 0.0, 50.0, 20.0),
            color_hex: 0x00FFAA,
            until: 20.0,
            text: None,
            end: None,
            clip: None,
            fade: 1.0,
        });
    }
    assert_eq!(m.ink.len(), CompanionMachine::MAX_INK_ITEMS);
    assert_eq!(m.ink.first().unwrap().id, 6);
    assert!((m.ink.first().unwrap().opacity(19.5) - 0.5).abs() < 1e-6);

    m.clear_ink();
    assert!(m.ink.is_empty());
    assert!(m.hold_until.is_none());

    // AnnounceThrottle enforces 1.5 s minimum interval unless high_priority is set.
    let mut throttle = AnnounceThrottle::default();
    assert!(throttle.should_announce(1.0, false));
    assert!(!throttle.should_announce(2.0, false));
    assert!(throttle.should_announce(2.0, true));
    assert!(!throttle.should_announce(3.0, false));
    assert!(throttle.should_announce(3.6, false));
}

// ============================================================================
// 8. PillPlacement & PillSlot (PillPlacementTests + PillSlotTests)
// ============================================================================

#[test]
fn pill_placement_middle_edges_bottom_flip_corners_and_oversized() {
    let main = pill_main_screen();

    // Middle field: pill sits centered below buddy body.
    let mid = Point::new(700.0, 400.0);
    let body = PillPlacement::body_center_from_tip(mid);
    assert_eq!(
        PillPlacement::center(body, CONFIRM_PILL, main.visible),
        Point::new(713.0, 413.0 + BUDDY_PILL_GAP + 15.0)
    );
    assert_eq!(PILL_DROP, BUDDY_PILL_GAP + 15.0);

    // Right edge: clamps inside with PILL_MARGIN so Cancel/Now remain reachable.
    let right_edge =
        PillPlacement::frame_for_tip(Point::new(1410.0, 400.0), CONFIRM_PILL, main.visible);
    assert!(pill_on_screen(right_edge, main));
    assert_eq!(right_edge.max_x(), 1440.0 - PILL_MARGIN);

    // Bottom edge above Dock: flips above buddy body so it never covers buddy.
    let bottom = Point::new(700.0, 815.0);
    let flipped = PillPlacement::frame_for_tip(bottom, CONFIRM_PILL, main.visible);
    assert!(pill_on_screen(flipped, main));
    assert!(flipped.max_y() < PillPlacement::body_center_from_tip(bottom).y);

    // Bottom-right corner, partly off-screen, and tiny corner windows all stay on screen.
    for tip in [
        Point::new(1425.0, 820.0),
        Point::new(1436.0, 300.0),
        Point::new(500.0, 880.0),
        Point::new(-30.0, 10.0),
        Point::new(1380.0, 790.0),
        Point::new(60.0, 30.0),
    ] {
        let r = PillPlacement::frame_for_tip(tip, CONFIRM_PILL, main.visible);
        assert!(pill_on_screen(r, main), "tip {tip:?} produced {r:?}");
    }

    // Pill wider than narrow screen keeps right edge (Cancel/Now) in bounds.
    let narrow = Screen::new(
        Rect::new(0.0, 0.0, 300.0, 400.0),
        Rect::new(0.0, 25.0, 300.0, 375.0),
    );
    let wide = PillPlacement::frame_for_tip(
        Point::new(20.0, 100.0),
        Size::new(500.0, 34.0),
        narrow.visible,
    );
    assert_eq!(wide.max_x(), 300.0 - PILL_MARGIN);

    // Pill taller than visible area pins top edge; degenerate area falls back to visible center.
    let short_vis = Rect::new(0.0, 25.0, 400.0, 40.0);
    let tall = PillPlacement::frame(Point::new(200.0, 45.0), Size::new(200.0, 80.0), short_vis);
    assert_eq!(tall.min_y(), short_vis.min_y() + PILL_MARGIN);

    let tiny = Rect::new(10.0, 20.0, 10.0, 10.0);
    assert_eq!(
        PillPlacement::center(Point::new(500.0, 500.0), DEFAULT_PILL_SIZE, tiny),
        tiny.center()
    );
}

#[test]
fn pill_placement_multi_monitor_ownership_boundary_and_quartz_appkit_roundtrip() {
    let main = pill_main_screen();
    let right = Screen::new(
        Rect::new(1440.0, 0.0, 1920.0, 1080.0),
        Rect::new(1440.0, 25.0, 1920.0, 1055.0),
    );
    let screens = [main, right];

    // Near right edge of main -> owned by main, does not spill onto right display.
    let near = Point::new(1430.0, 500.0);
    let placed = PillPlacement::place_on_screens(near, CONFIRM_PILL, &screens).unwrap();
    assert_eq!(placed.screen_index, 0);
    assert!(pill_on_screen(placed.frame, main));
    assert!(placed.frame.max_x() <= 1440.0);

    // Shared seam x = 1440 -> first listed display wins.
    assert_eq!(
        PillPlacement::owner(Point::new(1440.0, 500.0), &screens),
        Some(0)
    );

    // Target on right display near bottom-left -> owned by right display, stays inside it.
    let other = Point::new(1445.0, 1070.0);
    let placed_right = PillPlacement::place_on_screens(other, CONFIRM_PILL, &screens).unwrap();
    assert_eq!(placed_right.screen_index, 1);
    assert!(pill_on_screen(placed_right.frame, right));

    // Off every display -> nearest wins; empty screens -> None.
    assert_eq!(
        PillPlacement::owner(Point::new(3400.0, 500.0), &screens),
        Some(1)
    );
    assert_eq!(
        PillPlacement::owner(Point::new(-40.0, 500.0), &screens),
        Some(0)
    );
    assert_eq!(PillPlacement::owner(Point::ZERO, &[]), None);
    assert_eq!(
        PillPlacement::place_on_screens(Point::ZERO, CONFIRM_PILL, &[]),
        None
    );

    // Quartz <-> AppKit conversion involution.
    let above_ak = Rect::new(-200.0, 900.0, 1920.0, 1055.0);
    let above_q = PillPlacement::quartz_from_appkit(above_ak, 900.0);
    assert_eq!(above_q, Rect::new(-200.0, -1055.0, 1920.0, 1055.0));
    assert_eq!(PillPlacement::appkit_from_quartz(above_q, 900.0), above_ak);

    let primary_ak = Rect::new(0.0, 70.0, 1440.0, 805.0);
    assert_eq!(
        PillPlacement::quartz_from_appkit(primary_ak, 900.0),
        main.visible
    );
}

#[test]
fn pill_slot_draws_confirmation_when_buddy_hidden_or_off_screen() {
    // Public #3211: active confirmation is always drawn on the owning screen.
    for (visible, near) in [(true, true), (false, true), (true, false), (false, false)] {
        assert!(PillPlacement::draws_pill(visible, true, near, true));
    }
    // Passive label follows buddy visibility and tip proximity.
    assert!(PillPlacement::draws_pill(true, false, true, true));
    assert!(!PillPlacement::draws_pill(false, false, true, true));
    assert!(!PillPlacement::draws_pill(true, false, false, true));
    // Non-owning screen never draws the pill.
    assert!(!PillPlacement::draws_pill(true, true, true, false));

    // Proximity padding check around screen bounds.
    let screen_size = Size::new(1440.0, 900.0);
    assert!(PillPlacement::is_tip_near_screen(
        Point::new(-TIP_NEAR_PADDING + 1.0, 100.0),
        screen_size
    ));
    assert!(!PillPlacement::is_tip_near_screen(
        Point::new(-TIP_NEAR_PADDING - 1.0, 100.0),
        screen_size
    ));

    // Far off-screen tip still places confirmation inside nearest display's visible frame.
    let main = Screen::new(
        Rect::new(0.0, 0.0, 1440.0, 900.0),
        Rect::new(0.0, 25.0, 1440.0, 800.0),
    );
    let side = Screen::new(
        Rect::new(1440.0, 0.0, 1920.0, 1080.0),
        Rect::new(1440.0, 25.0, 1920.0, 1055.0),
    );
    let placed = PillPlacement::place_on_screens(
        Point::new(-4000.0, 6000.0),
        Size::new(420.0, 34.0),
        &[main, side],
    )
    .unwrap();
    assert_eq!(placed.screen_index, 0);
    assert!(main.visible.contains_rect(placed.frame));
}

// ============================================================================
// 9. CommandBox & PanelFitCoordinator (CommandBoxTests + CommandPanelFitTests)
// ============================================================================

#[test]
fn command_box_notch_extraction_and_presentation_rules() {
    let screen = mbp14_screen();
    let notch = CommandBox::notch(Some(mbp14_left()), Some(mbp14_right()));
    assert_eq!(notch, Some(Rect::new(680.0, 950.0, 152.0, 32.0)));
    assert_eq!(CommandBox::notch(None, None), None);
    assert_eq!(CommandBox::notch(Some(Rect::ZERO), Some(Rect::ZERO)), None);
    assert_eq!(
        CommandBox::notch(Some(mbp14_right()), Some(mbp14_left())),
        None
    );

    let clear = Rect::new(1200.0, 952.0, 24.0, 24.0);
    let under_notch = Rect::new(760.0, 952.0, 24.0, 24.0);
    assert_eq!(
        CommandBox::presentation(Some(clear), true, Some(screen), notch),
        CommandBoxPresentation::Popover
    );
    assert_eq!(
        CommandBox::presentation(Some(under_notch), true, Some(screen), notch),
        CommandBoxPresentation::Floating
    );
    assert_eq!(
        CommandBox::presentation(Some(clear), false, Some(screen), notch),
        CommandBoxPresentation::Floating
    );
    assert_eq!(
        CommandBox::presentation(None, true, Some(screen), notch),
        CommandBoxPresentation::Floating
    );
    assert_eq!(
        CommandBox::presentation(Some(Rect::ZERO), true, Some(screen), notch),
        CommandBoxPresentation::Floating
    );
    assert_eq!(
        CommandBox::presentation(
            Some(Rect::new(-40.0, 952.0, 24.0, 24.0)),
            true,
            Some(screen),
            notch
        ),
        CommandBoxPresentation::Floating
    );
    assert_eq!(
        CommandBox::presentation(Some(under_notch), true, Some(screen), None),
        CommandBoxPresentation::Popover
    );
}

#[test]
fn command_box_1080p_notched_and_stacked_multi_display_clamping() {
    // 1080p display (#1007)
    let v = full_hd().visible;
    assert_eq!(CommandBox::max_height(v), 937.0);
    assert_eq!(
        floating_rect(Size::new(360.0, 608.0), v),
        Rect::new(780.0, 435.0, 360.0, 608.0)
    );
    let tallest = floating_rect(Size::new(360.0, CommandBox::max_height(v)), v);
    assert!(CommandBox::fits(tallest, v));
    assert_eq!(tallest.max_y(), v.max_y() - DEFAULT_FLOATING_GAP);

    let under_menu = Rect::new(1500.0, 1080.0 - 700.0, 360.0, 700.0);
    assert!(!CommandBox::fits(under_menu, v));
    let moved = CommandBox::clamped(under_menu, v);
    assert_eq!(moved, Rect::new(1500.0, 1055.0 - 700.0, 360.0, 700.0));
    assert!(CommandBox::fits(moved, v));

    // Oversized height shrinks from bottom so ask field stays at top.
    let huge = CommandBox::clamped(Rect::new(780.0, 0.0, 360.0, 1200.0), v);
    assert_eq!(huge, Rect::new(780.0, 70.0, 360.0, 985.0));

    // Notched 14-inch MBP (#854)
    let nv = notched_mbp().visible;
    let notch = CommandBox::notch(Some(mbp14_left()), Some(mbp14_right())).unwrap();
    assert_eq!(CommandBox::max_height(nv), 842.0);
    let nbox = floating_rect(Size::new(360.0, CommandBox::max_height(nv)), nv);
    assert!(CommandBox::fits(nbox, nv) && !nbox.intersects(notch));
    assert_eq!(nbox, Rect::new(576.0, 96.0, 360.0, 842.0));

    // Second display stacked above main: pointer resolves display, falls back to primary.
    let main = full_hd();
    let above = above_display();
    let screens = [main, above];
    assert_eq!(
        CommandBox::visible_frame_at(Point::new(100.0, 2000.0), &screens),
        Some(above.visible)
    );
    assert_eq!(
        CommandBox::visible_frame_at(Point::new(500.0, 500.0), &screens),
        Some(main.visible)
    );
    assert_eq!(
        CommandBox::visible_frame_at(Point::new(5000.0, 5000.0), &screens),
        Some(main.visible)
    );
    assert_eq!(CommandBox::visible_frame_at(Point::ZERO, &[]), None);

    // Backing-scale fit tolerance (default 1.0 pt): 0.5 pt passes, 2.0 pt fails.
    assert_eq!(DEFAULT_FIT_TOLERANCE, 1.0);
    let av = above.visible;
    let abox = floating_rect(Size::new(360.0, 608.0), av);
    assert!(CommandBox::fits(
        abox.offset_by(0.0, av.max_y() - abox.max_y() + 0.5),
        av
    ));
    assert!(!CommandBox::fits(
        abox.offset_by(0.0, av.max_y() - abox.max_y() + 2.0),
        av
    ));
}

#[test]
fn command_box_top_down_matches_appkit_and_move_only_preserves_top_edge() {
    let primary_h = 1080.0;
    let v_ak = full_hd().visible;
    let v_td = PillPlacement::quartz_from_appkit(v_ak, primary_h);

    let size = Size::new(360.0, 608.0);
    let rect_ak = Rect::from_origin_size(CommandBox::floating_origin(size, v_ak), size);
    let rect_td = Rect::from_origin_size(CommandBox::floating_origin_top_down(size, v_td), size);
    assert_eq!(
        rect_td,
        PillPlacement::quartz_from_appkit(rect_ak, primary_h)
    );

    // Move-only origin keeps top edge pinned when taller than visible frame, without resizing.
    let short = Rect::new(-1512.0, 100.0, 1512.0, 640.0);
    let tall_ak = Rect::new(
        short.max_x() - 100.0,
        short.min_y() - 300.0,
        360.0,
        short.height + 200.0,
    );
    let o_ak = CommandBox::move_only_origin(tall_ak, short);
    assert_eq!(o_ak.y + tall_ak.height, short.max_y());
    assert_eq!(o_ak.x, short.max_x() - 360.0);

    let tall_td = Rect::new(
        v_td.max_x() - 100.0,
        v_td.min_y() + 250.0,
        360.0,
        v_td.height + 200.0,
    );
    let o_td = CommandBox::move_only_origin_top_down(tall_td, v_td);
    assert_eq!(o_td, Point::new(v_td.max_x() - 360.0, v_td.min_y()));
}

#[test]
fn command_box_open_shortcut_problem_with_companion_settings_and_panel_fit_coordinator() {
    // Wire CompanionSettings shortcuts into CommandBox::open_shortcut_problem.
    let settings = CompanionSettings::default();
    let talk_ref = ShortcutRef::from_display(settings.talk.display());
    let open_ref = ShortcutRef::from_display(settings.open.as_ref().unwrap().display());
    assert_eq!(
        CommandBox::open_shortcut_problem(Some(&open_ref), &talk_ref, None, false, true),
        None
    );
    assert_eq!(
        CommandBox::open_shortcut_problem(None, &talk_ref, None, true, false),
        None
    );
    assert!(
        CommandBox::open_shortcut_problem(Some(&open_ref), &open_ref, None, false, true)
            .unwrap()
            .contains("is your talk shortcut")
    );
    assert!(
        CommandBox::open_shortcut_problem(Some(&open_ref), &talk_ref, Some(&open_ref), false, true)
            .unwrap()
            .contains("is your stop shortcut")
    );
    assert!(
        CommandBox::open_shortcut_problem(Some(&open_ref), &talk_ref, None, true, true)
            .unwrap()
            .contains("switches the keyboard input source")
    );
    assert!(
        CommandBox::open_shortcut_problem(Some(&open_ref), &talk_ref, None, false, false)
            .unwrap()
            .contains("already used by another app")
    );

    // PanelFitCoordinator (#2672): coalesces resizes, defers during drag, settles cleanly.
    let tall = Rect::new(0.0, 0.0, 1920.0, 985.0);
    let short = Rect::new(-1512.0, 100.0, 1512.0, 640.0);
    let mut fit = PanelFitCoordinator::new(tall, CoordinateOrientation::BottomUp);
    assert_eq!(fit.limit(), tall.height - COMMAND_BOX_RESERVE);

    assert!(fit.schedule_fit());
    assert!(!fit.schedule_fit());
    assert!(fit.is_pending());

    let straddling = Rect::new(short.min_x() - 100.0, short.min_y() + 20.0, 360.0, 500.0);
    let dragging = fit.run_pass(straddling, short, true);
    assert_eq!(dragging.new_max_height, Some(CommandBox::max_height(short)));
    assert_eq!(dragging.move_to_origin, None);
    assert_eq!(
        dragging.retry_after_secs,
        Some(PanelFitCoordinator::DRAG_RETRY_SECS)
    );
    assert!(fit.is_pending());

    let released = fit.run_pass(straddling, short, false);
    assert_eq!(released.new_max_height, None);
    let new_origin = released.move_to_origin.expect("moved inside short screen");
    assert!(!fit.is_pending());

    let settled_rect = Rect::from_origin_size(new_origin, straddling.size());
    assert!(CommandBox::fits(settled_rect, short));
    let quiet = fit.run_pass(settled_rect, short, false);
    assert_eq!(quiet.new_max_height, None);
    assert_eq!(quiet.move_to_origin, None);
    assert_eq!(quiet.retry_after_secs, None);
    assert_eq!(fit.passes(), 3);
}

// ============================================================================
// 10. Cross-Module Integration (`ff_companion` + `ff_pill_place`)
// ============================================================================

#[test]
fn companion_machine_confirm_and_pose_drive_pill_placement_end_to_end() {
    let main = pill_main_screen();
    let right = Screen::new(
        Rect::new(1440.0, 0.0, 1920.0, 1080.0),
        Rect::new(1440.0, 25.0, 1920.0, 1055.0),
    );
    let screens = [main, right];

    // Hide buddy ("Show the buddy" off) and park it near the bottom-right edge of main.
    let mut machine = CompanionMachine::new(Point2D::new(1410.0, 815.0), 0.0);
    machine.visible = false;
    machine.reduce_motion = true;
    let _ = machine.fly_to(Point2D::new(1410.0, 815.0), None, 1.0);
    assert_eq!(machine.indicator_kind(), IndicatorKind::None);

    // Passive label does not draw while buddy is hidden.
    let tip = Point::new(machine.pose.tip.x, machine.pose.tip.y);
    let owner = PillPlacement::owner(tip, &screens).unwrap();
    assert_eq!(owner, 0);
    assert!(!PillPlacement::draws_pill(
        machine.visible,
        machine.confirm.is_some(),
        PillPlacement::is_tip_near_screen(tip, main.bounds.size()),
        true,
    ));

    // Confirmation request arrives: indicator switches to Capsule, pill draws even with buddy hidden,
    // and placement flips above buddy and clamps inside main display's visible frame.
    let _ = machine.request_confirm("k1", "Send message", 10.0, 2.0);
    assert_eq!(machine.indicator_kind(), IndicatorKind::Capsule);
    assert!(PillPlacement::draws_pill(
        machine.visible,
        machine.confirm.is_some(),
        false,
        true,
    ));
    let placed = PillPlacement::place_on_screens(tip, CONFIRM_PILL, &screens).unwrap();
    assert_eq!(placed.screen_index, 0);
    assert!(pill_on_screen(placed.frame, main));
    assert!(placed.frame.max_x() <= main.visible.max_x() - PILL_MARGIN + 1e-6);

    // Answering the confirmation returns indicator to None and stops drawing pill for hidden buddy.
    let _ = machine.answer_confirm(false, ConfirmSource::Key, None, 2.5);
    assert_eq!(machine.indicator_kind(), IndicatorKind::None);
    assert!(!PillPlacement::draws_pill(
        machine.visible,
        machine.confirm.is_some(),
        true,
        true,
    ));
}
