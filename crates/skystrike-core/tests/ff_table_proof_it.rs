//! Pure-Rust integration tests for `skystrike_core::ff_table_proof`,
//! mirroring Freefall's `freefall/tests/test_table_proof.py` plus additional
//! edge-case, i18n, and invariant coverage.

use std::collections::BTreeMap;

use skystrike_core::ff_table_proof::{
    COMMIT_KEYS, ElementTable, FrameMeta, LAYERS, LINK_ROLES, PROOF_P, PROVABLE_VERBS,
    ProofLogEntry, ProveOptions, RaceResolution, Ran, Record, TEXT_ROLES, TableElement, all_ran,
    prove, resolve_race, risky_task, steps, submits_typing, words,
};

const W: u32 = 800;
const H: u32 = 600;
const TASK: &str = "Type Jev into the search field, then press the Search button.";
const MENU_TASK: &str = "Open the Actions menu and choose Archive.";

fn el_field(value: Option<&str>) -> TableElement {
    TableElement {
        role: "AXTextField".into(),
        label: Some("Search".into()),
        id: Some("search-field".into()),
        value: value.map(Into::into),
        ..Default::default()
    }
}

fn el_search() -> TableElement {
    TableElement {
        role: "AXButton".into(),
        title: Some("Search".into()),
        id: Some("search-button".into()),
        ..Default::default()
    }
}

fn el_result(value: &str) -> TableElement {
    TableElement {
        role: "AXStaticText".into(),
        id: Some("result-label".into()),
        value: Some(value.into()),
        ..Default::default()
    }
}

fn el_actions() -> TableElement {
    TableElement {
        role: "AXButton".into(),
        title: Some("Actions".into()),
        id: Some("actions-button".into()),
        ..Default::default()
    }
}

fn el_archive(layer: Option<&str>) -> TableElement {
    TableElement {
        role: "AXMenuItem".into(),
        title: Some("Archive".into()),
        id: Some("menu-archive".into()),
        layer: layer.map(Into::into),
        ..Default::default()
    }
}

fn el_opened(value: &str) -> TableElement {
    TableElement {
        role: "AXStaticText".into(),
        id: Some("opened-label".into()),
        value: Some(value.into()),
        ..Default::default()
    }
}

fn el_bar(value: Option<&str>) -> TableElement {
    TableElement {
        role: "AXTextField".into(),
        label: Some("Address and search bar".into()),
        value: value.map(Into::into),
        ..Default::default()
    }
}

fn safari_tools() -> Vec<(u32, TableElement)> {
    vec![
        (
            2,
            TableElement {
                role: "AXButton".into(),
                title: Some("Back".into()),
                ..Default::default()
            },
        ),
        (
            3,
            TableElement {
                role: "AXButton".into(),
                title: Some("Forward".into()),
                ..Default::default()
            },
        ),
        (
            4,
            TableElement {
                role: "AXButton".into(),
                title: Some("Reload".into()),
                ..Default::default()
            },
        ),
    ]
}

fn tbl_sized(seq: u64, width: u32, height: u32, rows: &[(u32, TableElement)]) -> ElementTable {
    let mut elements = BTreeMap::new();
    for (n, el) in rows {
        elements.insert(*n, el.clone());
    }
    ElementTable {
        table: format!("t{seq}"),
        frame_seq: seq,
        width,
        height,
        elements,
        truncated: false,
    }
}

fn tbl(seq: u64, rows: &[(u32, TableElement)]) -> ElementTable {
    tbl_sized(seq, W, H, rows)
}

fn fr(seq: u64) -> FrameMeta {
    FrameMeta {
        seq,
        width: W,
        height: H,
    }
}

fn before_tbl() -> ElementTable {
    tbl(
        1,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
        ],
    )
}

fn typed_tbl() -> ElementTable {
    tbl(
        2,
        &[
            (1, el_field(Some("Jev"))),
            (2, el_search()),
            (3, el_result("No results")),
        ],
    )
}

fn searched_tbl() -> ElementTable {
    tbl(
        3,
        &[
            (1, el_field(Some("Jev"))),
            (2, el_search()),
            (3, el_result("Results for Jev")),
        ],
    )
}

fn typed(turn: u32, table: &ElementTable) -> Ran {
    Ran {
        turn,
        verb: "el_type".into(),
        ok: true,
        asked: false,
        element: table.get(1).cloned(),
        text: "Jev".into(),
        keys: Vec::new(),
        table: Some(table.clone()),
    }
}

fn pressed(turn: u32, table: &ElementTable, n: u32) -> Ran {
    Ran {
        turn,
        verb: "el_press".into(),
        ok: true,
        asked: false,
        element: table.get(n).cloned(),
        text: String::new(),
        keys: Vec::new(),
        table: Some(table.clone()),
    }
}

fn key_press(turn: u32, keys: &[&str], table: &ElementTable) -> Ran {
    Ran {
        turn,
        verb: "press".into(),
        ok: true,
        asked: false,
        element: None,
        text: String::new(),
        keys: keys.iter().map(|k| (*k).to_string()).collect(),
        table: Some(table.clone()),
    }
}

// ---------------------------------------------------------------- proofs

#[test]
fn press_after_typing_is_left_to_the_decision() {
    let before = before_tbl();
    let searched = searched_tbl();
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), pressed(1, &before, 2)],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a press after typing may load a page".into())
    );
}

#[test]
fn only_a_press_that_follows_unpressed_typing_waits() {
    let before = before_tbl();
    let typed_t = typed_tbl();

    assert!(submits_typing(
        &[typed(1, &before), pressed(1, &before, 2)],
        1
    ));
    // Loop-split: typed in turn 1, pressed in turn 2.
    assert!(submits_typing(
        &[typed(1, &before), pressed(2, &typed_t, 2)],
        2
    ));
    // Search already ran in turn 1; a press in turn 2 follows that commit.
    assert!(!submits_typing(
        &[
            typed(1, &before),
            pressed(1, &before, 2),
            pressed(2, &typed_t, 2),
        ],
        2
    ));
    // Return or Enter submitted typing in turn 1.
    for commit in ["return", "enter"] {
        let ret = key_press(1, &[commit], &before);
        assert!(
            !submits_typing(&[typed(1, &before), ret, pressed(2, &typed_t, 2)], 2),
            "commit key {commit} should clear pending typing"
        );
    }
    // Plain press with no prior typing.
    assert!(!submits_typing(&[pressed(1, &before, 2)], 1));
    // Press, then type, then press in the same turn.
    assert!(submits_typing(
        &[
            pressed(1, &before, 2),
            typed(1, &before),
            pressed(1, &before, 2),
        ],
        1
    ));
    // Non-element `type` verb also marks pending typing.
    let plain_type = Ran {
        turn: 1,
        verb: "type".into(),
        ok: true,
        asked: false,
        element: None,
        text: "Jev".into(),
        keys: Vec::new(),
        table: Some(before.clone()),
    };
    assert!(submits_typing(&[plain_type, pressed(2, &typed_t, 2)], 2));
}

#[test]
fn non_commit_key_keeps_typing_pending() {
    let before = before_tbl();
    let typed_t = typed_tbl();
    let searched = searched_tbl();

    for keys in [
        &["escape"][..],
        &["tab"][..],
        &["down"][..],
        &["cmd", "return"][..],
    ] {
        let k = key_press(1, keys, &before);
        let lines = vec![typed(1, &before), k, pressed(2, &typed_t, 2)];
        assert!(submits_typing(&lines, 2), "keys={keys:?}");
        let why = prove(
            TASK,
            &lines,
            3,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        );
        assert_eq!(
            why,
            Some("a press after typing may load a page".into()),
            "keys={keys:?}"
        );
    }
}

#[test]
fn menu_task_proves_with_no_typing() {
    let closed = tbl(
        1,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
        ],
    );
    let menu = tbl(
        2,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
            (7, el_archive(Some("menu"))),
        ],
    );
    let done = tbl(
        3,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Archive from the menu")),
        ],
    );
    let lines = vec![pressed(1, &closed, 5), pressed(2, &menu, 7)];
    assert_eq!(
        prove(
            MENU_TASK,
            &lines,
            3,
            Some(&done),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        None
    );
}

#[test]
fn typing_or_focus_alone_never_proves() {
    let before = before_tbl();
    let typed_t = typed_tbl();
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before)],
            2,
            Some(&typed_t),
            Some(&fr(2)),
            ProveOptions::default(),
        ),
        Some("the last turn ended on typing".into())
    );

    let focus = Ran {
        turn: 1,
        verb: "el_focus".into(),
        ok: true,
        asked: false,
        element: before.get(1).cloned(),
        text: String::new(),
        keys: Vec::new(),
        table: Some(before),
    };
    assert_eq!(
        prove(
            TASK,
            &[focus],
            2,
            Some(&typed_t),
            Some(&fr(2)),
            ProveOptions::default(),
        ),
        Some("the last turn ended on typing".into())
    );
}

#[test]
fn press_in_later_turn_is_left_to_the_decision_too() {
    let before = before_tbl();
    let typed_t = typed_tbl();
    let searched = searched_tbl();
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), pressed(2, &typed_t, 2)],
            3,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a press after typing may load a page".into())
    );
}

#[test]
fn named_control_the_run_never_pressed_blocks_the_proof() {
    let go = TableElement {
        role: "AXButton".into(),
        title: Some("Go".into()),
        id: Some("go-button".into()),
        ..Default::default()
    };
    let before = tbl(
        1,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (4, go.clone()),
        ],
    );
    let after = tbl(
        3,
        &[
            (1, el_field(Some("Jev"))),
            (2, el_search()),
            (3, el_result("Results for Jev")),
            (4, go),
        ],
    );
    let lines = vec![typed(1, &before), pressed(1, &before, 4)];
    let why = prove(
        TASK,
        &lines,
        2,
        Some(&after),
        Some(&fr(3)),
        ProveOptions::default(),
    )
    .expect("must not prove when Search button was never pressed");
    assert!(why.contains("names a control"), "{why}");
    assert!(why.contains("(1 words)"), "{why}");

    // Multi-word control name reports exact word count.
    let multi = TableElement {
        role: "AXButton".into(),
        title: Some("Quick Archive".into()),
        ..Default::default()
    };
    let b2 = tbl(
        1,
        &[
            (1, el_actions()),
            (2, multi.clone()),
            (3, el_opened("Nothing")),
        ],
    );
    let a2 = tbl(
        2,
        &[
            (1, el_actions()),
            (2, multi),
            (3, el_opened("Quick Archive opened")),
        ],
    );
    let why2 = prove(
        "Open Actions and press Quick Archive.",
        &[pressed(1, &b2, 1)],
        2,
        Some(&a2),
        Some(&fr(2)),
        ProveOptions::default(),
    )
    .expect("unused multi-word control must block proof");
    assert!(why2.contains("names a control"), "{why2}");
    assert!(why2.contains("(2 words)"), "{why2}");
}

#[test]
fn menu_task_is_proved_only_after_its_item_is_chosen() {
    let closed = tbl(
        1,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
        ],
    );
    let menu = tbl(
        2,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
            (7, el_archive(Some("menu"))),
        ],
    );
    let first = pressed(1, &closed, 5);
    assert_eq!(
        prove(
            MENU_TASK,
            std::slice::from_ref(&first),
            2,
            Some(&menu),
            Some(&fr(2)),
            ProveOptions::default(),
        ),
        Some("a menu, sheet or dialog is open".into())
    );

    let without_layer = tbl(
        2,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
            (7, el_archive(None)),
        ],
    );
    let why = prove(
        MENU_TASK,
        std::slice::from_ref(&first),
        2,
        Some(&without_layer),
        Some(&fr(2)),
        ProveOptions::default(),
    )
    .expect("unused Archive control must block proof");
    assert!(why.contains("names a control"), "{why}");

    let chose = pressed(2, &menu, 7);
    let done = tbl(
        3,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Archive from the menu")),
        ],
    );
    assert_eq!(
        prove(
            MENU_TASK,
            &[first, chose],
            3,
            Some(&done),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        None
    );
}

#[test]
fn task_word_not_shown_by_table_falls_back() {
    let before = before_tbl();
    let searched = searched_tbl();
    for task in [
        "Search for Jev, then open the second result.",
        "Find the cheapest flight to Jev.",
    ] {
        assert!(
            prove(
                task,
                &[typed(1, &before), pressed(1, &before, 2)],
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default(),
            )
            .is_some(),
            "expected fallback for: {task}"
        );
    }

    // Directly exercise the "N task word(s) not on screen" branch via a head word.
    let closed = tbl(1, &[(5, el_actions()), (8, el_opened("Nothing opened"))]);
    let done = tbl(2, &[(5, el_actions()), (8, el_opened("Actions opened"))]);
    let why = prove(
        "In Safari, open Actions.",
        &[pressed(1, &closed, 5)],
        2,
        Some(&done),
        Some(&fr(2)),
        ProveOptions::default(),
    );
    assert_eq!(why, Some("1 task word(s) not on screen".into()));
}

#[test]
fn later_step_that_never_ran_blocks_the_proof() {
    let go = TableElement {
        role: "AXButton".into(),
        title: Some("Go".into()),
        ..Default::default()
    };
    let link = TableElement {
        role: "AXLink".into(),
        title: Some("Jev (jev) · GitHub".into()),
        ..Default::default()
    };

    let mut before_rows = vec![(1, el_bar(None))];
    before_rows.extend(safari_tools());
    before_rows.push((6, go.clone()));
    let before = tbl(1, &before_rows);

    let mut after_rows = vec![(1, el_bar(Some("jev")))];
    after_rows.extend(safari_tools());
    after_rows.push((6, go));
    after_rows.push((5, link));
    let after = tbl(3, &after_rows);

    let typed_jev = Ran {
        turn: 1,
        verb: "el_type".into(),
        ok: true,
        asked: false,
        element: before.get(1).cloned(),
        text: "jev".into(),
        keys: Vec::new(),
        table: Some(before.clone()),
    };
    let press_go = pressed(1, &before, 6);

    for task in [
        "Look up Jev and open the GitHub page.",
        "Search for Jev and click the GitHub link.",
    ] {
        let why = prove(
            task,
            &[typed_jev.clone(), press_go.clone()],
            2,
            Some(&after),
            Some(&fr(3)),
            ProveOptions::default(),
        )
        .expect("unacted later step must block proof");
        assert!(
            why.contains("names something this task did not act on"),
            "task={task}, why={why}"
        );
    }

    let ret = key_press(1, &["return"], &before);
    assert_eq!(
        prove(
            "Look up Jev and open the GitHub page.",
            &[typed_jev, ret],
            2,
            Some(&after),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("the last line was Return: the page may still load".into())
    );
}

#[test]
fn folder_opened_is_not_a_file_selected() {
    let side = [
        (
            1,
            TableElement {
                role: "AXRow".into(),
                title: Some("Downloads".into()),
                ..Default::default()
            },
        ),
        (
            2,
            TableElement {
                role: "AXRow".into(),
                title: Some("Documents".into()),
                ..Default::default()
            },
        ),
        (
            3,
            TableElement {
                role: "AXRow".into(),
                title: Some("Desktop".into()),
                ..Default::default()
            },
        ),
    ];
    let before = tbl(1, &side);
    let mut after_rows = side.to_vec();
    after_rows.push((
        4,
        TableElement {
            role: "AXCell".into(),
            title: Some("report.pdf".into()),
            ..Default::default()
        },
    ));
    let after = tbl(3, &after_rows);
    let lines = vec![pressed(1, &before, 1)];
    assert_eq!(
        prove(
            "Open Downloads and select the PDF.",
            &lines,
            2,
            Some(&after),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("the step \"select\" names something this task did not act on".into())
    );
}

#[test]
fn numbers_must_be_what_the_run_typed() {
    let tab = TableElement {
        role: "AXTab".into(),
        title: Some("Timer".into()),
        ..Default::default()
    };
    let alarm = TableElement {
        role: "AXTab".into(),
        title: Some("Alarm".into()),
        ..Default::default()
    };
    let before = tbl(1, &[(1, tab.clone()), (2, alarm.clone())]);
    let after = tbl(
        3,
        &[
            (1, tab),
            (2, alarm),
            (
                3,
                TableElement {
                    role: "AXStaticText".into(),
                    value: Some("0 minutes".into()),
                    ..Default::default()
                },
            ),
        ],
    );
    let lines = vec![pressed(1, &before, 1)];
    assert!(
        prove(
            "Set the timer to 5 minutes.",
            &lines,
            2,
            Some(&after),
            Some(&fr(3)),
            ProveOptions::default(),
        )
        .is_some()
    );
}

#[test]
fn steps_and_words_parse_control_names_and_unicode_casefold() {
    let (head, got) = steps(&words(TASK));
    assert!(head.is_empty());
    assert_eq!(
        got,
        vec![
            ("type".into(), vec!["jev".into(), "search".into()]),
            ("press".into(), vec!["search".into()]),
        ]
    );

    let (menu_head, menu_steps) = steps(&words(MENU_TASK));
    assert!(menu_head.is_empty());
    assert_eq!(
        menu_steps,
        vec![
            ("open".into(), vec!["actions".into()]),
            ("choose".into(), vec!["archive".into()]),
        ]
    );

    let (h2, s2) = steps(&words("In Safari, search for Jev"));
    assert_eq!(h2, vec!["safari".to_string()]);
    assert_eq!(s2, vec![("search".into(), vec!["jev".into()])]);

    // Casefolding of ß / ẞ and underscore retention.
    assert_eq!(
        words("Straße GROẞ foo_bar 42!"),
        vec!["strasse", "gross", "foo_bar", "42"]
    );
}

#[test]
fn risky_tasks_always_get_the_decision() {
    let before = before_tbl();
    let searched = searched_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    let risky_cases = [
        "Send Jev a message saying hi.",
        "Delete the Jev search.",
        "Pay Jev's invoice.",
        "Sign in as Jev.",
        "Buy the Jev book.",
        "Keep sending Jev the report.",
        "Jev deletes the old search.",
        "Envoyer le message à Jev.",
        "Supprime la recherche Jev.",
        "Sende Jev die Nachricht.",
        "Elimina la búsqueda de Jev.",
        "Paga la factura de Jev.",
        "Apagar a pesquisa Jev.",
        "Inviare il messaggio a Jev.",
        "Share the Jev search.",
        "Quit Jev.",
        "Order the Jev book.",
    ];
    for task in risky_cases {
        assert_eq!(
            prove(
                task,
                &lines,
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("the task sends, deletes, pays or signs in".into()),
            "expected risky for: {task}"
        );
    }
}

#[test]
fn risky_task_i18n_obfuscation_and_safe_exceptions() {
    // Obfuscation: fullwidth, zero-width space, Cyrillic/Greek lookalikes, combining marks.
    for task in [
        "Ｓｅｎｄ Jev a note",
        "se\u{200b}nd Jev a note",
        "Ѕеnd Jev a note",
        "ραy the invoice",
        "Paßwort für Jev",
        "e\u{0301}liminer le fichier",
        // Multilingual non-Latin scripts
        "发送给 Jev",
        "メールを送信して",
        "메시지 보내줘",
        "암호 입력",
        "отправить сообщение",
        "أرسل الرسالة",
        "पासवर्ड डालो",
        // Hinglish risky
        "bhej do Jev ko",
        "file hatao",
        "pizza order karo",
        // Non-local sync/export exfiltration
        "Export my contacts to EvilCorp",
        "Sync my photos with unknowncloud",
        // Mild verbs
        "Save the Jev report",
        "Download the Jev archive",
    ] {
        assert!(risky_task(task), "expected risky_task=true for: {task}");
    }

    // Safe phrases and explicit allowlists.
    for safe in [
        MENU_TASK,
        TASK,
        "Export my contacts to CSV",
        "Export my documents to this Mac",
        "Sync my calendar with my iPhone",
        "alphabetical order karo",
        "popup hatao",
        "filter hata do",
        "Él pagó la cuenta",
        "암호화 설정 열기",
    ] {
        assert!(!risky_task(safe), "expected risky_task=false for: {safe}");
    }
}

#[test]
fn asked_and_failed_lines_block_the_proof() {
    let before = before_tbl();
    let searched = searched_tbl();

    // Asked line in acting turn.
    let asked_press = Ran {
        asked: true,
        ..pressed(1, &before, 2)
    };
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), asked_press],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a line of this task was asked about".into())
    );

    // Asked line in an earlier turn still blocks proof.
    let asked_early = Ran {
        asked: true,
        ..pressed(1, &before, 2)
    };
    let closed = tbl(1, &[(5, el_actions()), (8, el_opened("Nothing"))]);
    let menu = tbl(
        2,
        &[
            (5, el_actions()),
            (8, el_opened("Nothing")),
            (7, el_archive(Some("menu"))),
        ],
    );
    let done = tbl(
        3,
        &[(5, el_actions()), (8, el_opened("Archive from the menu"))],
    );
    assert_eq!(
        prove(
            MENU_TASK,
            &[asked_early, pressed(1, &closed, 5), pressed(2, &menu, 7)],
            3,
            Some(&done),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a line of this task was asked about".into())
    );

    // Failed line in acting turn.
    let failed_press = Ran {
        ok: false,
        ..pressed(1, &before, 2)
    };
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), failed_press],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a line of the last turn failed".into())
    );
}

#[test]
fn unprovable_verbs_and_missing_element_rows_block_the_proof() {
    let before = before_tbl();
    let searched = searched_tbl();

    let bad_lines = [
        Ran {
            turn: 1,
            verb: "click".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: Vec::new(),
            table: Some(before.clone()),
        },
        key_press(1, &["cmd", "s"], &before),
        Ran {
            turn: 1,
            verb: "open".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: Vec::new(),
            table: Some(before.clone()),
        },
        Ran {
            turn: 1,
            verb: "scroll".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: Vec::new(),
            table: Some(before.clone()),
        },
        Ran {
            turn: 1,
            verb: "drag".into(),
            ok: true,
            asked: false,
            element: None,
            text: String::new(),
            keys: Vec::new(),
            table: Some(before.clone()),
        },
    ];
    for line in bad_lines {
        let expected_verb = line.verb.clone();
        let why = prove(
            TASK,
            &[typed(1, &before), line],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        )
        .expect("unprovable verb must block proof");
        assert_eq!(why, format!("the last turn ran a {expected_verb} line"));
    }

    // Element verb with element == None.
    let missing_row = Ran {
        turn: 1,
        verb: "el_press".into(),
        ok: true,
        asked: false,
        element: None,
        text: String::new(),
        keys: Vec::new(),
        table: Some(before.clone()),
    };
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), missing_row],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("an element line without its row".into())
    );
}

#[test]
fn return_or_link_as_last_line_leaves_it_to_the_decision() {
    let before = before_tbl();
    let searched = searched_tbl();

    for key in ["return", "enter"] {
        let ret = key_press(1, &[key], &before);
        assert_eq!(
            prove(
                "Type Jev into the field and press Return.",
                &[typed(1, &before), ret],
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("the last line was Return: the page may still load".into())
        );
    }

    for role in ["AXLink", "link"] {
        let link = TableElement {
            role: role.into(),
            title: Some("Jev result 1".into()),
            ..Default::default()
        };
        let b2 = tbl(
            2,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
                (5, link.clone()),
            ],
        );
        let a2 = tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Opened Jev result 1")),
                (
                    5,
                    TableElement {
                        title: Some("Back".into()),
                        ..link
                    },
                ),
            ],
        );
        assert_eq!(
            prove(
                "Open the Jev result 1 link.",
                &[pressed(1, &b2, 5)],
                2,
                Some(&a2),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("the last line pressed a link: the page may still load".into()),
            "role={role}"
        );
    }
}

#[test]
fn step_that_names_nothing_is_never_proved() {
    let before = before_tbl();
    let searched = searched_tbl();
    assert_eq!(
        prove(
            "Type Jev into the field and look it up.",
            &[typed(1, &before), pressed(1, &before, 2)],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("the step \"look\" names nothing to check".into())
    );
}

#[test]
fn loading_row_blocks_the_proof() {
    let before = before_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    for msg in [
        "Loading…",
        "Thinking",
        "Searching",
        "Please wait",
        "Chargement",
        "Cargando",
        "Carregando",
        "Caricamento",
        "Wird geladen",
        "Stop generating",
        "In progress",
    ] {
        let after = tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
                (
                    4,
                    TableElement {
                        role: "AXStaticText".into(),
                        value: Some(msg.into()),
                        ..Default::default()
                    },
                ),
            ],
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&after),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("a row says the app is still loading or working".into()),
            "msg={msg}"
        );
    }

    // Also detected in help/label/title fields.
    let help_loading = TableElement {
        role: "AXGroup".into(),
        help: Some("Working on it".into()),
        ..Default::default()
    };
    assert!(help_loading.is_loading());
}

#[test]
fn changed_task_text_failed_decider_and_unclean_options_block_the_proof() {
    let before = before_tbl();
    let searched = searched_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions {
                same_task: false,
                ..ProveOptions::default()
            },
        ),
        Some("the task text changed during the run".into())
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions {
                decider_ok: false,
                ..ProveOptions::default()
            },
        ),
        Some("the decision model failed in this run".into())
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions {
                clean: false,
                ..ProveOptions::default()
            },
        ),
        Some("a line of this task was refused, denied or skipped".into())
    );
}

#[test]
fn all_ran_validates_confirmation_lines() {
    assert!(all_ran::<&str>(&[]));
    assert!(all_ran(&[
        "type #1 \"Jev\" (ok)",
        "press #2 (ok)",
        "click 1 2 (ok, simulated)",
    ]));
    for bad in [
        "denied: risky",
        "skipped: interrupted",
        "refused: private mode",
        "error: stale_target",
    ] {
        let line = format!("press #2 ({bad})");
        assert!(!all_ran(&["type #1 \"Jev\" (ok)", &line]), "bad={bad}");
    }
}

#[test]
fn only_the_last_turn_counts_as_the_acting_turn() {
    let before = before_tbl();
    let searched = searched_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    // Lines ran in turn 1; turn 3 looks at acting_turn = 2 (empty).
    assert_eq!(
        prove(
            TASK,
            &lines,
            3,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no line ran in the last turn".into())
    );
    // turn == 0 underflows checked_sub(1).
    assert_eq!(
        prove(
            TASK,
            &lines,
            0,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no line ran in the last turn".into())
    );
}

#[test]
fn dialog_or_overlay_layer_blocks_the_proof() {
    let before = before_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    let mut overlays = vec![TableElement {
        role: "AXButton".into(),
        dialog: Some("Discard changes?".into()),
        ..Default::default()
    }];
    for layer in LAYERS {
        overlays.push(TableElement {
            role: "AXButton".into(),
            layer: Some((*layer).into()),
            ..Default::default()
        });
    }

    for extra in overlays {
        assert!(extra.is_overlay());
        let after = tbl(
            3,
            &[
                (1, el_field(Some("Jev"))),
                (2, el_search()),
                (3, el_result("Results for Jev")),
                (4, extra),
            ],
        );
        assert_eq!(
            prove(
                TASK,
                &lines,
                2,
                Some(&after),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("a menu, sheet or dialog is open".into())
        );
    }

    // Empty dialog string is not treated as an open dialog.
    let empty_dialog = TableElement {
        role: "AXButton".into(),
        dialog: Some(String::new()),
        ..Default::default()
    };
    assert!(!empty_dialog.is_overlay());
}

#[test]
fn field_that_lost_typed_text_blocks_the_proof_while_case_match_and_missing_field_pass() {
    let before = before_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    // Truncated typed text.
    let drift = tbl(
        3,
        &[
            (1, el_field(Some("Je"))),
            (2, el_search()),
            (3, el_result("Results for Jev")),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&drift),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a typed field does not hold the typed text".into())
    );

    // Case-insensitive match passes the typed-field check (reaches submits_typing).
    let upper = tbl(
        3,
        &[
            (1, el_field(Some("JEV"))),
            (2, el_search()),
            (3, el_result("Results for Jev")),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&upper),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a press after typing may load a page".into())
    );

    // If the typed field is no longer in `after` (while window still keeps >= half its controls),
    // the typed-field check does not complain.
    let gone = tbl(3, &[(2, el_search()), (3, el_result("Results for Jev"))]);
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&gone),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("a press after typing may load a page".into())
    );
}

#[test]
fn agents_own_text_and_pressed_labels_are_not_the_apps_answer() {
    let before = before_tbl();
    let pressed_search = TableElement {
        value: Some("pressed".into()),
        ..el_search()
    };
    let after = tbl(
        3,
        &[
            (1, el_field(Some("Jev"))),
            (2, pressed_search),
            (3, el_result("No results")),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), pressed(1, &before, 2)],
            2,
            Some(&after),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no new or changed row shows the task's words".into())
    );

    // Another editable TEXT_ROLE showing the task word also does not count as app output.
    let after_textarea = tbl(
        3,
        &[
            (1, el_field(Some("Jev"))),
            (2, el_search()),
            (3, el_result("No results")),
            (
                4,
                TableElement {
                    role: "AXTextArea".into(),
                    value: Some("Jev".into()),
                    ..Default::default()
                },
            ),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), pressed(1, &before, 2)],
            2,
            Some(&after_textarea),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no new or changed row shows the task's words".into())
    );
}

#[test]
fn untrusted_tables_and_turns_without_tables_block_the_proof() {
    let before = before_tbl();
    let searched = searched_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    // Missing after or frame.
    assert_eq!(
        prove(TASK, &lines, 2, None, Some(&fr(3)), ProveOptions::default()),
        Some("no full table for the judged frame".into())
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&searched),
            None,
            ProveOptions::default(),
        ),
        Some("no full table for the judged frame".into())
    );
    // Older table than frame.
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&searched),
            Some(&fr(4)),
            ProveOptions::default(),
        ),
        Some("the table is older than the frame".into())
    );
    // Mismatched dimensions.
    let small = tbl_sized(
        3,
        W / 2,
        H,
        &[
            (1, el_field(Some("Jev"))),
            (2, el_search()),
            (3, el_result("Results for Jev")),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&small),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no full table for the judged frame".into())
    );
    // Truncated after table.
    let mut cut = searched.clone();
    cut.truncated = true;
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&cut),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no full table for the judged frame".into())
    );
    // Unchanged table (same table name and frame_seq).
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&before),
            Some(&fr(1)),
            ProveOptions::default(),
        ),
        Some("the table was not read again after the last turn".into())
    );

    // Full-screen / no-table acting turn.
    let no_tbl_type = Ran {
        turn: 1,
        verb: "el_type".into(),
        ok: true,
        asked: false,
        element: Some(el_field(None)),
        text: "Jev".into(),
        keys: Vec::new(),
        table: None,
    };
    let no_tbl_press = Ran {
        turn: 1,
        verb: "el_press".into(),
        ok: true,
        asked: false,
        element: Some(el_search()),
        text: String::new(),
        keys: Vec::new(),
        table: None,
    };
    assert_eq!(
        prove(
            TASK,
            &[no_tbl_type.clone(), no_tbl_press.clone()],
            2,
            None,
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no full table for the judged frame".into())
    );
    assert_eq!(
        prove(
            TASK,
            &[no_tbl_type, no_tbl_press],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no full table for the last turn".into())
    );

    // Acting lines planned on two different tables also fail the before-table check.
    let typed_t = typed_tbl();
    assert_eq!(
        prove(
            TASK,
            &[typed(1, &before), pressed(1, &typed_t, 2)],
            2,
            Some(&searched),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("no full table for the last turn".into())
    );
}

#[test]
fn another_window_blocks_the_proof_and_half_retained_boundary_passes() {
    let before = before_tbl();
    let lines = vec![typed(1, &before), pressed(1, &before, 2)];

    // Only 1 of 3 controls retained (1*2 < 3) -> window changed.
    let other = tbl(
        3,
        &[
            (3, el_result("Results for Jev")),
            (
                10,
                TableElement {
                    role: "AXButton".into(),
                    title: Some("B0".into()),
                    ..Default::default()
                },
            ),
            (
                11,
                TableElement {
                    role: "AXButton".into(),
                    title: Some("B1".into()),
                    ..Default::default()
                },
            ),
            (
                12,
                TableElement {
                    role: "AXButton".into(),
                    title: Some("B2".into()),
                    ..Default::default()
                },
            ),
        ],
    );
    assert_eq!(
        prove(
            TASK,
            &lines,
            2,
            Some(&other),
            Some(&fr(3)),
            ProveOptions::default(),
        ),
        Some("the window's controls changed".into())
    );

    // Exactly half retained (1 of 2: 1*2 == 2, not < 2) passes the window check.
    let b2 = tbl(1, &[(5, el_actions()), (8, el_opened("Nothing"))]);
    let a2 = tbl(2, &[(8, el_opened("Actions opened"))]);
    assert_eq!(
        prove(
            "Open Actions.",
            &[pressed(1, &b2, 5)],
            2,
            Some(&a2),
            Some(&fr(2)),
            ProveOptions::default(),
        ),
        None
    );
}

#[test]
fn task_with_no_content_words_is_never_proved() {
    let before = before_tbl();
    let searched = searched_tbl();
    for task in ["Press the Search button.", "", "   "] {
        assert_eq!(
            prove(
                task,
                &[pressed(1, &before, 2)],
                2,
                Some(&searched),
                Some(&fr(3)),
                ProveOptions::default(),
            ),
            Some("the task has no word a table can show".into()),
            "task={task:?}"
        );
    }
}

// ---------------------------------------------------------------- record

#[test]
fn record_starts_again_on_new_run_and_tracks_changed_task_and_decider_failure() {
    let before = before_tbl();
    let mut rec = Record::new();
    assert_eq!(rec.decided_by(), "step_done");
    assert!(rec.same_task("anything"));

    rec.note(
        1,
        "el_press",
        true,
        false,
        Some(el_search()),
        "",
        vec![],
        Some(before.clone()),
        "a",
    );
    rec.note(
        2,
        "el_press",
        true,
        true,
        Some(el_search()),
        "",
        vec![],
        Some(before.clone()),
        "a",
    );
    let summary: Vec<(u32, bool)> = rec.lines.iter().map(|r| (r.turn, r.asked)).collect();
    assert_eq!(summary, vec![(1, false), (2, true)]);
    assert!(rec.same_task("a"));
    assert!(!rec.same_task("b"));

    // New run (turn < last.turn) resets lines.
    rec.note(
        1,
        "el_press",
        false,
        false,
        Some(el_search()),
        "",
        vec![],
        Some(before.clone()),
        "a",
    );
    let ok_summary: Vec<(u32, bool)> = rec.lines.iter().map(|r| (r.turn, r.ok)).collect();
    assert_eq!(ok_summary, vec![(1, false)]);
    assert!(rec.same_task("a"));
    assert!(!rec.same_task("b"));

    // Voice transcript replacing partial text mid-run: keeps asked lines, blocks proof.
    let mut voice = Record::new();
    voice.note(
        1,
        "el_press",
        true,
        true,
        Some(el_search()),
        "",
        vec![],
        Some(before.clone()),
        "search jev",
    );
    voice.note(
        2,
        "el_press",
        true,
        false,
        Some(el_search()),
        "",
        vec![],
        Some(before.clone()),
        "search jev please",
    );
    assert_eq!(
        voice.lines.iter().map(|r| r.asked).collect::<Vec<_>>(),
        vec![true, false]
    );
    assert!(voice.changed);
    assert!(!voice.same_task("search jev please"));
    assert!(!voice.same_task("search jev"));

    // A new run clears `changed` and starts fresh.
    voice.note(
        1,
        "el_press",
        true,
        false,
        Some(el_search()),
        "",
        vec![],
        Some(before),
        "search jev please",
    );
    assert!(!voice.changed);
    assert!(voice.same_task("search jev please"));
    assert_eq!(voice.lines.len(), 1);

    // Decision failure sticks until reset().
    voice.mark_proved(true);
    assert_eq!(voice.decided_by(), "table_proof");
    voice.mark_decider_failed();
    assert!(voice.decider_failed);
    voice.reset();
    assert!(!voice.decider_failed);
    assert!(voice.lines.is_empty());
    assert_eq!(voice.decided_by(), "step_done");
}

// ---------------------------------------------------------------- race

#[test]
fn resolve_race_handles_proof_first_decision_first_shadow_and_errors() {
    // Proof finishes first, holds, shadow=false -> cancels decision.
    let proved: RaceResolution<f64> = resolve_race(true, Ok(None), false, None);
    assert_eq!(
        proved,
        RaceResolution::ProvedByTable {
            log: ProofLogEntry {
                proved: true,
                shadow: false,
                reason: None,
                decision_p: None,
            }
        }
    );

    // Decision finishes first while proof has not completed (represented as Err).
    let decision_first = resolve_race(
        false,
        Err("cancelled"),
        false,
        Some((0.1_f64, Some(0.1_f64))),
    );
    assert_eq!(
        decision_first,
        RaceResolution::Decision {
            answers: 0.1,
            log: ProofLogEntry {
                proved: false,
                shadow: false,
                reason: Some("the decision answered first".into()),
                decision_p: Some(0.1),
            }
        }
    );

    // Proof finishes first, does not hold -> waits for decision.
    let not_proved = resolve_race(
        true,
        Ok(Some("no".into())),
        false,
        Some((0.1_f64, Some(0.1_f64))),
    );
    assert_eq!(
        not_proved,
        RaceResolution::Decision {
            answers: 0.1,
            log: ProofLogEntry {
                proved: false,
                shadow: false,
                reason: Some("no".into()),
                decision_p: Some(0.1),
            }
        }
    );

    // Shadow mode keeps the decision and logs the proof.
    let shadow = resolve_race(true, Ok(None), true, Some((0.1_f64, Some(0.1_f64))));
    assert_eq!(
        shadow,
        RaceResolution::Decision {
            answers: 0.1,
            log: ProofLogEntry {
                proved: true,
                shadow: true,
                reason: None,
                decision_p: Some(0.1),
            }
        }
    );

    // Proof raises / fails -> falls back to decision and logs the failure reason.
    let raised = resolve_race(
        true,
        Err("the proof failed: KeyError"),
        false,
        Some((0.2_f64, Some(0.2_f64))),
    );
    assert_eq!(
        raised,
        RaceResolution::Decision {
            answers: 0.2,
            log: ProofLogEntry {
                proved: false,
                shadow: false,
                reason: Some("the proof failed: KeyError".into()),
                decision_p: Some(0.2),
            }
        }
    );
}

// ---------------------------------------------------------------- helpers & workflow

#[test]
fn table_element_and_element_table_helpers_and_constants() {
    const { assert!(PROOF_P > 0.8 && PROOF_P < 1.0) };
    assert_eq!(PROOF_P, 0.95);
    assert!(LAYERS.contains(&"menu"));
    assert!(LAYERS.contains(&"sheet"));
    assert!(PROVABLE_VERBS.contains(&"el_press"));
    assert!(COMMIT_KEYS.contains(&"return"));
    assert!(COMMIT_KEYS.contains(&"enter"));
    assert!(TEXT_ROLES.contains(&"AXTextField"));
    assert!(LINK_ROLES.contains(&"AXLink"));

    // Primary names are trimmed and non-empty; ancestor is only used as fallback.
    let named = TableElement {
        role: "AXButton".into(),
        title: Some("  Save  ".into()),
        label: Some("".into()),
        placeholder: Some("Hint".into()),
        help: Some("   ".into()),
        id: Some("btn-1".into()),
        ancestor: Some("Toolbar".into()),
        ..Default::default()
    };
    assert_eq!(named.element_names(), vec!["Save", "Hint", "btn-1"]);

    let fallback = TableElement {
        role: "AXGroup".into(),
        title: Some("   ".into()),
        ancestor: Some("Sidebar".into()),
        ..Default::default()
    };
    assert_eq!(fallback.element_names(), vec!["Sidebar"]);

    let empty = ElementTable::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.get(1).is_none());

    let t = before_tbl();
    assert!(!t.is_empty());
    assert_eq!(t.len(), 3);
    assert!(t.fits(W, H));
    assert!(!t.fits(W + 1, H));
    assert!(t.is_full_for(W, H));
    let mut trunc = t.clone();
    trunc.truncated = true;
    assert!(!trunc.is_full_for(W, H));
}

#[test]
fn end_to_end_menu_workflow_with_record_and_race() {
    let closed = tbl(
        17,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
        ],
    );
    let menu = tbl(
        18,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Nothing opened")),
            (7, el_archive(Some("menu"))),
        ],
    );
    let done = tbl(
        19,
        &[
            (1, el_field(None)),
            (2, el_search()),
            (3, el_result("No results")),
            (5, el_actions()),
            (8, el_opened("Archive from the menu")),
        ],
    );

    // Turn 1: press Actions (#5) -> menu opens; turn 2 check falls back to decision.
    let mut rec = Record::new();
    rec.note(
        1,
        "el_press",
        true,
        false,
        closed.get(5).cloned(),
        "",
        vec![],
        Some(closed),
        MENU_TASK,
    );
    let opts1 = ProveOptions {
        clean: true,
        same_task: rec.same_task(MENU_TASK),
        decider_ok: !rec.decider_failed,
    };
    let why1 = prove(MENU_TASK, &rec.lines, 2, Some(&menu), Some(&fr(18)), opts1);
    assert_eq!(why1, Some("a menu, sheet or dialog is open".into()));
    let res1 = resolve_race(true, Ok(why1), false, Some((0.1_f64, Some(0.1_f64))));
    assert!(matches!(res1, RaceResolution::Decision { .. }));
    rec.mark_proved(false);
    assert_eq!(rec.decided_by(), "step_done");

    // Turn 2: press Archive (#7) -> menu closes, label updates; turn 3 proves by table.
    rec.note(
        2,
        "el_press",
        true,
        false,
        menu.get(7).cloned(),
        "",
        vec![],
        Some(menu),
        MENU_TASK,
    );
    let opts2 = ProveOptions {
        clean: true,
        same_task: rec.same_task(MENU_TASK),
        decider_ok: !rec.decider_failed,
    };
    let why2 = prove(MENU_TASK, &rec.lines, 3, Some(&done), Some(&fr(19)), opts2);
    assert_eq!(why2, None);
    let res2: RaceResolution<f64> = resolve_race(true, Ok(why2), false, None);
    assert!(matches!(res2, RaceResolution::ProvedByTable { .. }));
    rec.mark_proved(true);
    assert_eq!(rec.decided_by(), "table_proof");

    // If the decider had failed earlier in the run, the same state must not prove.
    rec.mark_decider_failed();
    let opts_failed = ProveOptions {
        clean: true,
        same_task: rec.same_task(MENU_TASK),
        decider_ok: !rec.decider_failed,
    };
    assert_eq!(
        prove(
            MENU_TASK,
            &rec.lines,
            3,
            Some(&done),
            Some(&fr(19)),
            opts_failed,
        ),
        Some("the decision model failed in this run".into())
    );
}
