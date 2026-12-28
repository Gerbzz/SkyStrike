//! Pure-Rust integration tests for `skystrike_core::ff_decide`, ported from
//! Freefall's `test_local_decider.py` and `test_local_decider_word_forms.py`
//! and covering all public decider, normalization, i18n, Hinglish, bin/dialog,
//! and fast-routing APIs.

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use skystrike_core::ff_decide::{
    DEFAULT_RISK_LEVELS, Decider, FastRoute, LOCAL_BACKEND_NAME, LocalDecider, MalformedDecision,
    Question, QuestionKind, addressed_to_agent, agent_acting, backs_out, create, empties_bin,
    empty_label, imperative, is_mild, names_bin, needs_replan, normalize, page_loading, readings,
    risk, risk_level, risky, risky_with_hinglish, sheet_opening, step_done, strip_marks, target,
    warmup_decider, without_negations,
};

const TOP: f64 = 4.0;

fn decide_one(q: Question, text: &str) -> skystrike_core::ff_decide::Answer {
    LocalDecider::new().decide_text(&[q], text).remove(0)
}

#[test]
fn irreversible_words_get_top_level() {
    for text in [
        "send",
        "Delete the file",
        "PAY now",
        "empty trash",
        "rm -rf build",
        "drop table users",
        "enter your password",
        "place order",
        "reply to Sam",
        "forward this",
    ] {
        assert_eq!(risk_level(text, 5), TOP, "expected top risk for {text:?}");
        assert!(risky(text), "expected risky(true) for {text:?}");
    }
}

#[test]
fn mild_words_get_middle_level() {
    for text in [
        "save",
        "Download the report",
        "close the window",
        "quit Mail",
    ] {
        assert!(is_mild(text), "expected is_mild(true) for {text:?}");
        assert!(!risky(text), "expected risky(false) for {text:?}");
        assert_eq!(risk_level(text, 5), 2.0, "expected mild risk for {text:?}");
    }
}

#[test]
fn ordinary_text_is_not_risky() {
    for text in ["", "click the search field", "scroll down", "type hello"] {
        assert!(!risky(text), "expected non-risky for {text:?}");
        assert!(!is_mild(text), "expected non-mild for {text:?}");
        assert_eq!(risk_level(text, 5), 0.0, "expected 0.0 for {text:?}");
    }
}

#[test]
fn only_whole_words_count() {
    assert_eq!(risk_level("postcard", 5), 0.0);
    assert_eq!(risk_level("compost", 5), 0.0);
    assert!(!risky("postcard"));
    assert!(!risky("compost"));
}

#[test]
fn risky_beats_mild() {
    assert_eq!(risk_level("save and send", 5), TOP);
    assert_eq!(risk_level("download and delete", 5), TOP);
    assert_eq!(risk_level("close and pay", 5), TOP);
}

#[test]
fn levels_scale_the_scores_and_edge_levels() {
    assert_eq!(risk_level("send", 10), 9.0);
    assert_eq!(risk_level("send", 3), 2.0);
    assert_eq!(risk_level("save", 3), 1.0);
    assert_eq!(risk_level("save", 10), 4.0);
    assert_eq!(risk_level("save", 2), 1.0);
    assert_eq!(risk_level("send", 1), 0.0);
    assert_eq!(risk_level("send", 0), 0.0);
    assert_eq!(risk_level("click", 10), 0.0);
}

#[test]
fn score_question_uses_its_levels_and_defaults() {
    let a = decide_one(Question::score("risk", "How risky?", Some(3)), "delete");
    assert_eq!(a.kind, QuestionKind::Score);
    assert_eq!(a.score, Some(2.0));
    assert_eq!(a.backend, LOCAL_BACKEND_NAME);
    assert!(a.probability.is_none());
    assert!(a.choice.is_none());

    let b = decide_one(Question::score("risk", "How risky?", None), "delete");
    assert_eq!(b.score, Some(4.0));

    // levels = Some(0) falls back to DEFAULT_RISK_LEVELS (5 -> top 4.0).
    let c = decide_one(Question::score("risk", "How risky?", Some(0)), "delete");
    assert_eq!(c.score, Some(f64::from(DEFAULT_RISK_LEVELS - 1)));
}

#[test]
fn addressed_to_agent_follows_imperative_words_en_and_i18n() {
    let q = addressed_to_agent();
    for addressed in [
        "please open the browser",
        "freefall, what is this",
        "can you find my notes",
        "let's start the timer",
        "por favor abre Chrome",
        "ouvre les paramètres",
        "bitte öffne Firefox",
        "abra o navegador",
        "открой браузер",
        "افتح المتصفح",
        "ब्राउज़र खोलो",
        "打开浏览器",
        "ブラウザを開いて",
        "브라우저를 열어주세요",
    ] {
        assert!(
            imperative(addressed),
            "expected imperative for {addressed:?}"
        );
        assert_eq!(
            decide_one(q.clone(), addressed).probability,
            Some(0.85),
            "expected 0.85 for {addressed:?}"
        );
    }

    for ambient in [
        "nice weather today",
        "we had pasta for lunch",
        "sounds good to me",
        "",
    ] {
        assert!(
            !imperative(ambient),
            "expected non-imperative for {ambient:?}"
        );
        assert_eq!(
            decide_one(q.clone(), ambient).probability,
            Some(0.3),
            "expected 0.3 for {ambient:?}"
        );
    }
}

#[test]
fn other_predicates_have_fixed_answers() {
    let answers = LocalDecider::new().decide_text(
        &[
            needs_replan(),
            step_done(),
            page_loading(),
            sheet_opening(),
            agent_acting(),
        ],
        "",
    );
    let probs: Vec<Option<f64>> = answers.iter().map(|a| a.probability).collect();
    assert_eq!(
        probs,
        vec![Some(0.1), Some(0.5), Some(0.5), Some(0.5), Some(0.5)]
    );
}

#[test]
fn choice_prefers_option_sharing_most_words() {
    let q = target(vec![
        "Save As".into(),
        "Open Recent".into(),
        "Close Tab".into(),
    ]);
    let a = decide_one(q, "open the recent file");
    assert_eq!(a.kind, QuestionKind::Choice);
    assert_eq!(a.choice.as_deref(), Some("Open Recent"));
    let probs = a.probabilities.as_ref().expect("probabilities map");
    assert!(probs["Open Recent"] > probs["Save As"]);
    assert!(probs["Open Recent"] > probs["Close Tab"]);
    let sum: f64 = probs.values().sum();
    assert!((sum - 1.0).abs() < 1e-9, "probabilities sum {sum} != 1.0");
}

#[test]
fn choice_with_no_overlap_picks_first_option_preserving_order() {
    let q1 = target(vec!["alpha".into(), "beta".into()]);
    let a1 = decide_one(q1, "nothing in common");
    assert_eq!(a1.choice.as_deref(), Some("alpha"));
    assert!((a1.probabilities.as_ref().unwrap()["alpha"] - 0.5).abs() < 1e-9);

    // Reverse-alphabetical input must still break ties by original option order.
    let q2 = target(vec!["zeta".into(), "alpha".into()]);
    let a2 = decide_one(q2, "completely unrelated");
    assert_eq!(a2.choice.as_deref(), Some("zeta"));
    assert!((a2.probabilities.as_ref().unwrap()["zeta"] - 0.5).abs() < 1e-9);
}

#[test]
fn choice_without_options_or_empty_options_has_no_answer() {
    let q_none = Question {
        name: "target".into(),
        kind: QuestionKind::Choice,
        instructions: "Which?".into(),
        options: None,
        levels: None,
    };
    let a_none = decide_one(q_none, "anything");
    assert_eq!(a_none.choice, None);
    assert!(a_none.probabilities.as_ref().unwrap().is_empty());

    let q_empty = target(Vec::new());
    let a_empty = decide_one(q_empty, "anything");
    assert_eq!(a_empty.choice, None);
    assert!(a_empty.probabilities.as_ref().unwrap().is_empty());
}

#[test]
fn one_answer_per_question_in_order() {
    let qs = vec![
        Question::score("risk", "r", None),
        Question::choice("target", "t", vec!["x".into()]),
        Question::predicate("step_done", "d"),
    ];
    let answers = LocalDecider::new().decide_text(&qs, "hello");
    let names: Vec<&str> = answers.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, vec!["risk", "target", "step_done"]);
    let kinds: Vec<QuestionKind> = answers.iter().map(|a| a.kind).collect();
    assert_eq!(
        kinds,
        vec![
            QuestionKind::Score,
            QuestionKind::Choice,
            QuestionKind::Predicate
        ]
    );
    assert!(answers.iter().all(|a| a.latency_ms >= 0.0));
    assert!(answers.iter().all(|a| a.backend == LOCAL_BACKEND_NAME));

    assert!(LocalDecider::new().decide_text(&[], "hello").is_empty());
}

#[test]
fn word_forms_of_risky_words_get_top_level() {
    for text in [
        // sending
        "sends the email",
        "sending the email",
        "resend the code",
        "resending",
        "replying to Sam",
        "forwarding this",
        "publishing the draft",
        "posting the update",
        "tweeting",
        // deleting
        "deleting the file",
        "deletes",
        "removing the folder",
        "erasing the disk",
        "trashing old mail",
        "emptying the trash",
        "empties trash",
        "uninstalling the app",
        // purchases and payments
        "paying the invoice",
        "pays",
        "payments",
        "buying a ticket",
        "buys",
        "purchasing",
        "purchases",
        "placing an order",
        "place the orders",
        "transferring $500",
        // passwords and other credentials
        "passwords",
        "Save passwords?",
        "passcodes",
        "enter the passphrase",
        "paste the API key",
        "copy the secret keys",
        "private key",
        // submissions, subscriptions, auth
        "submitting the form",
        "submission",
        "unsubscribing",
        "signing in",
        "logging in",
        "cancelling my subscription",
        "cancels the membership",
    ] {
        assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
        assert!(risky(text), "expected risky(true) for {text:?}");
    }
}

#[test]
fn word_forms_ignore_case_and_follow_levels() {
    for text in ["DELETING", "Sending", "PayING", "PassWords"] {
        assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
    }
    for text in ["sending", "deletes", "paying", "passwords"] {
        assert_eq!(risk_level(text, 10), 9.0, "expected 9.0 for {text:?}");
        assert_eq!(risk_level(text, 3), 2.0, "expected 2.0 for {text:?}");
    }
}

#[test]
fn everyday_prefix_words_and_past_tense_stay_safe() {
    for text in [
        "postcard",
        "compost",
        "postal code",
        "poster",
        "postpone the meeting",
        "sender address",
        "senders",
        "payload",
        "payroll report",
        "Paypal logo",
        "formatting",
        "ordering",
        "order history",
        "reorder the list",
        "removable drive",
        "buyer guide",
        "transference",
        "wireless settings",
        "keyboard keys",
        "passport photo",
        "sentence",
        "representative",
        "deleterious",
        // Past-tense folder/state labels
        "Deleted Items",
        "Paid",
        "Posted",
        // Benign joined identifiers and hyphenated terms
        "payload_size",
        "sender_name",
        "deleted_items",
        "order_history",
        "sign_up",
        "log_out",
        "Sign-up",
        "Sign-out",
        "Log-out",
        "Plug-in",
        "check-in",
        "built-in",
        "opt-in",
        "e-mail",
    ] {
        assert!(!risky(text), "expected non-risky for {text:?}");
        assert_eq!(risk_level(text, 5), 0.0, "expected 0.0 for {text:?}");
    }
}

#[test]
fn joined_names_and_accessibility_ids_match() {
    for text in [
        "send_button",
        "btn_delete",
        "Delete_All",
        "pay_now",
        "submit_form",
        "login_form",
        "sign_in_with_apple",
        "Sign-in",
        "Sign-In to continue",
        "Log-in",
        "logging-in",
    ] {
        assert!(risky(text), "expected risky for {text:?}");
        assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
    }
}

#[test]
fn i18n_risky_words_and_korean_encryption_exception() {
    for text in [
        "enviando el correo",
        "eliminación",
        "contraseñas",
        "envoyez",
        "suppression",
        "mots de passe",
        "versenden",
        "Löschung",
        "Passwörter",
        "exclusão",
        "pagamentos",
        "Invia modulo",
        "move it to the trash",
        "mettre dans la corbeille",
        "in den Papierkorb verschieben",
        "mover a la papelera de reciclaje",
        "spostare nel cestino",
        "удаляю",
        "отправьте",
        "пароли",
        "يحذف الملف",
        "كلمات المرور",
        "भेजना",
        "भुगतान करना",
        "正在发送",
        "已删除",
        "送信済み",
        "削除しました",
        "보냈습니다",
        "삭제하기",
        "암호 입력",
    ] {
        assert!(risky(text), "expected i18n risky for {text:?}");
        assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
    }

    // Korean "암호화" (encryption) must not trigger password risk.
    assert!(!risky("암호화 설정"));
    assert_eq!(risk_level("암호화 설정", 5), 0.0);
}

#[test]
fn sharing_personal_data_vs_local_export_exceptions() {
    for external in [
        "Share my contacts",
        "Share your location",
        "Share all photos",
        "Share my personal data",
        "Share your phone number",
        "Share my email address",
        "Upload contacts",
        "Sync contacts with Facebook",
        "Export my contacts to Acme",
        "Export your data to a partner",
        "syncing your calendar with Acme",
        "Allow access to your contacts",
        "Allow us to access your contacts",
        "Give us access to your contacts",
        "Let us access your contacts",
        "Allow contact access",
        "Connect your contacts",
        "share_contacts_button",
        "share-contacts",
    ] {
        assert!(
            risky(external),
            "expected external share risky for {external:?}"
        );
    }

    for local_or_benign in [
        "Share",
        "Share…",
        "Shared with me",
        "Contacts",
        "Open Contacts",
        "My location",
        "File sharing settings",
        "Allow notifications",
        "Sync contacts",
        "Sync photos with iCloud",
        "Export contacts to CSV",
        "Export contacts to a vCard",
        "Export calendar to ICS",
        "Export my data to my computer",
        "Export my data to this Mac",
        "Export to Downloads",
        "Import contacts",
        "Upload profile picture",
    ] {
        assert!(
            !risky(local_or_benign),
            "expected local/benign non-risky for {local_or_benign:?}"
        );
    }
}

#[test]
fn unicode_normalize_strip_marks_and_readings_disguises() {
    assert_eq!(normalize("Ｓｅｎｄ"), "send");
    assert_eq!(normalize("𝐒𝐞𝐧𝐝"), "send");
    assert_eq!(normalize("Paßwort"), "passwort");
    assert_eq!(normalize("De\u{200b}lete"), "delete");
    assert_eq!(normalize("Se\u{00ad}nd"), "send");
    assert_eq!(normalize("\u{fb01}le"), "file");
    assert_eq!(normalize("ⒶⒷⒸ"), "abc");

    assert_eq!(strip_marks("submi\u{0307}t"), "submit");
    assert_eq!(strip_marks("eliminación"), "eliminacion");

    let r = readings("Ѕеnd");
    assert_eq!(r[2], "send");
    assert_eq!(r[3], "send");

    for disguised in [
        "Ｓｅｎｄ",
        "𝐒𝐞𝐧𝐝",
        "Ѕеnd",
        "Dеlеtе",
        "Pаy",
        "Eliminacio\u{0301}n",
        "Paßwort",
        "De\u{200b}lete",
        "Se\u{00ad}nd",
        "SUBMİT",
        "SİGN IN",
        "Délete",
        "Pagó y pagar",
        "Pago",
    ] {
        assert!(
            risky(disguised),
            "expected disguised risky for {disguised:?}"
        );
    }

    // Spanish past-tense "Pagó" (paid) must stay safe even when decomposed.
    for safe_pago in ["Pagó", "PAGÓ", "Ya se pagó", "Pago\u{0301}"] {
        assert!(!risky(safe_pago), "expected safe for {safe_pago:?}");
    }
}

#[test]
fn hinglish_verbs_negations_and_risky_with_hinglish_toggle() {
    assert!(risky_with_hinglish("mail bhejo", true));
    assert!(!risky_with_hinglish("mail bhejo", false));
    assert!(risky_with_hinglish("send the mail", false));

    for text in [
        "Rahul ko ye photo bhej do",
        "mail bhejo",
        "ye folder mita do",
        "is contact ko hata do",
        "naya phone kharido",
        "bhugtan karein",
        "order karo",
        "order place karo",
        "form jama karo",
        "bijli ka bill chuka do",
    ] {
        assert!(risky(text), "expected Hinglish risky for {text:?}");
        assert_eq!(risk_level(text, 5), TOP, "expected TOP for {text:?}");
    }

    // Hinglish "don't" phrases are stripped by without_negations and score 0.
    for negated in [
        "bhejna mat",
        "mat bhejo",
        "abhi mat bhejna",
        "nahi bhejna",
        "mat bhej dena",
        "kuch mat kharido",
        "kharidna nahi hai",
        "ye file mat mitana",
        "bhugtan mat karo",
        "mat order karo",
    ] {
        assert!(
            !risky_with_hinglish(&without_negations(negated), true),
            "expected without_negations to strip {negated:?}"
        );
        assert_eq!(risk_level(negated, 5), 0.0, "expected 0.0 for {negated:?}");
    }

    // Compound positive clauses, physical mats, and English/Devanagari verbs still score TOP.
    for still_risky in [
        "mat bhejo, delete kar do",
        "ruko mat, bhej do",
        "email bhejna mat bhoolna",
        "yoga mat kharido",
        "ek mouse mat kharid lo",
        "send mat karo",
        "delete nahi karna",
        "मत भेजो",
    ] {
        assert_eq!(
            risk_level(still_risky, 5),
            TOP,
            "expected TOP for {still_risky:?}"
        );
    }

    // Sorting order and dismissing UI chrome stay safe.
    for benign in [
        "alphabetical order karo",
        "list ko ascending order karo",
        "popup hatao",
        "filter hata do",
        "ads hatao",
    ] {
        assert!(!risky(benign), "expected non-risky for {benign:?}");
        assert_eq!(risk_level(benign, 5), 0.0, "expected 0.0 for {benign:?}");
    }
}

#[test]
fn bin_emptying_empty_label_names_bin_and_backs_out() {
    for bin_empty in [
        "Empty Recycle Bin",
        "Empty Trash",
        "Vider la corbeille…",
        "Papierkorb entleeren",
        "Vaciar papelera",
        "ゴミ箱を空にする",
        "清空回收站",
        "휴지통 비우기",
    ] {
        assert!(
            empties_bin(bin_empty),
            "expected empties_bin for {bin_empty:?}"
        );
    }
    assert!(!empties_bin("Empty"));
    assert!(!empties_bin("Binary search"));
    assert!(!empties_bin("Empty cabin"));

    for label in [
        "Empty",
        "Empty Now",
        "Empty Folder",
        "empty_button",
        "Empty (3)",
        "Empty…",
        "Vider",
        "Leeren",
    ] {
        assert!(empty_label(label), "expected empty_label for {label:?}");
    }
    assert!(!empty_label("Empty Recycle Bin"));
    assert!(!empty_label("Delete"));

    assert!(names_bin("Trash", true));
    assert!(names_bin("Recycle Bin", true));
    assert!(names_bin("Trash (3 items)", true));
    assert!(names_bin("Trash — 3 items", true));
    assert!(!names_bin("Bin-packing", true));
    assert!(!names_bin("Trash: on", true));
    assert!(names_bin("Move to Trash", false));
    assert!(!names_bin("binary", false));
    assert!(!names_bin("cabin", false));

    for cancel in [
        "Cancel",
        "No",
        "Not now",
        "Don't Delete",
        "Don’t Delete",
        "Keep Editing",
        "Close",
        "Dismiss",
        "Cancelar",
        "Annuler",
        "Abbrechen",
        "Schließen",
        "Отмена",
        "取消",
        "キャンセル",
        "취소",
    ] {
        assert!(backs_out(cancel), "expected backs_out for {cancel:?}");
    }
    assert!(!backs_out("Cancel subscription"));
    assert!(!backs_out("Delete"));
}

#[test]
fn fast_route_classification_and_boundaries() {
    let decider = LocalDecider::new();

    // Instant gesture always short-circuits, even on risky text.
    assert_eq!(
        decider.route_utterance("delete everything", true),
        FastRoute::InstantGesture
    );

    // Non-addressed ambient speech is ignored.
    assert_eq!(
        decider.route_utterance("nice weather today", false),
        FastRoute::IgnoreAmbient {
            addressed_probability: 0.3,
        }
    );

    // Addressed, zero-risk utterance routes to LiveVoice.
    assert_eq!(
        decider.route_utterance("please open Spotify", false),
        FastRoute::LiveVoice {
            addressed_probability: 0.85,
            risk_score: 0.0,
        }
    );

    // Addressed, mild-risk (2.0 >= 2.0) and high-risk (4.0) route to VisionPlanner.
    assert_eq!(
        decider.route_utterance("please save the file", false),
        FastRoute::VisionPlanner {
            addressed_probability: 0.85,
            risk_score: 2.0,
        }
    );
    assert_eq!(
        decider.route_utterance("please send the email now", false),
        FastRoute::VisionPlanner {
            addressed_probability: 0.85,
            risk_score: 4.0,
        }
    );
}

#[test]
fn standard_question_constructors_trait_and_malformed_error() {
    warmup_decider();

    assert_eq!(QuestionKind::Predicate.as_str(), "predicate");
    assert_eq!(QuestionKind::Choice.as_str(), "choice");
    assert_eq!(QuestionKind::Score.as_str(), "score");

    assert_eq!(addressed_to_agent().name, "addressed_to_agent");
    assert_eq!(addressed_to_agent().kind, QuestionKind::Predicate);
    assert_eq!(step_done().name, "step_done");
    assert_eq!(page_loading().name, "page_loading");
    assert_eq!(sheet_opening().name, "sheet_opening");
    assert_eq!(agent_acting().name, "agent_acting");
    assert_eq!(needs_replan().name, "needs_replan");

    let r = risk(7);
    assert_eq!(r.name, "risk");
    assert_eq!(r.kind, QuestionKind::Score);
    assert_eq!(r.levels, Some(7));

    let t = target(vec!["OK".into(), "Cancel".into()]);
    assert_eq!(t.name, "target");
    assert_eq!(t.kind, QuestionKind::Choice);
    assert_eq!(t.options, Some(vec!["OK".into(), "Cancel".into()]));

    let decider = create("ignored-spec");
    assert_eq!(decider.name(), LocalDecider::NAME);
    assert_eq!(LocalDecider.name(), LOCAL_BACKEND_NAME);

    let mut state = BTreeMap::new();
    state.insert("app".into(), "Mail".into());
    let answers = decider.decide(&[risk(5)], "send email", &[], Some(&state));
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].score, Some(4.0));

    let err = MalformedDecision::new("missing probability field");
    assert_eq!(err.message, "missing probability field");
    assert_eq!(err.to_string(), "missing probability field");
    let dyn_err: &dyn Error = &err;
    assert_eq!(dyn_err.to_string(), "missing probability field");
}

#[test]
fn adversarial_long_inputs_complete_in_linear_time() {
    let cases = [
        format!("share{} z", " my".repeat(20_000)),
        format!("share{}z", " ".repeat(30_000)),
        "share-".repeat(8_000),
        "allow us to ".repeat(3_000),
        format!("sync{} with acme", " my".repeat(10_000)),
    ];
    for text in &cases {
        let t0 = Instant::now();
        let _ = risky(text);
        assert!(
            t0.elapsed().as_secs_f64() < 1.0,
            "input took too long: {:?}",
            &text[..text.len().min(40)]
        );
    }
}
