//! Pure-Rust integration tests for `skystrike_core::os_workflows`, ported against
//! OpenSky's `opensky/test/workflows.test.js` and extended for SkyStrike's UIA & ActionCommand
//! bridges.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use skystrike_core::os_workflows::{
    BoundOsStep, CompiledOsStep, ControlBounds, ControlSnapshot, LearningCommand,
    MAX_CONTROL_NAME_UTF16, MAX_OS_WORKFLOW_STEPS, MAX_SCROLL_DELTA, MAX_UNNAMED_SNAPSHOT_CONTROLS,
    MappedControl, OsUiCondition, OsWorkflowAction, OsWorkflowError, OsWorkflowStore, RawControl,
    RecheckConditions, StoredWorkflow, WAIT_FOR_POLL_MS, WAIT_FOR_TIMEOUT_MS, WAIT_STEP_MS,
    WORKFLOWS_FILENAME, WorkflowLesson, WorkflowOptions, WorkflowReplayGuard, bind_os_workflow,
    bind_os_workflow_map, build_control_map, canonical_control_role, clean_control_name,
    clean_transcript, compile_os_workflow, control_snapshot_from_uia, execute_workflow_command,
    execute_workflow_command_with_tr, find_label, find_label_with_button, hit_control, is_workflow,
    learning_command, manages_workflows, normalize_os_shortcut, parse_local_command,
    replay_os_workflow, resolve_os_app_name, save_workflow_file, validate_os_actions,
    without_command_prefix, without_trailing_punctuation,
};
use skystrike_core::{ActionCommand, MouseButton, UiElement, WindowIdentity};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "skystrike-os-workflows-it-{tag}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp integration test dir");
        Self { path }
    }

    fn workflows_file(&self) -> PathBuf {
        self.path.join(WORKFLOWS_FILENAME)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct MockGuard {
    clock_ms: u64,
    aborted: bool,
    unverified: bool,
    frame_counter: u64,
    no_frame: bool,
    snapshots: VecDeque<Vec<MappedControl>>,
    default_map: Vec<MappedControl>,
    observed: Vec<MappedControl>,
    looked: Option<String>,
    looked_queue: VecDeque<Option<String>>,
    matches_ok: bool,
    abort_on_map: bool,
    abort_on_matches: bool,
    takeover_on_matches: bool,
    takeover_error: Option<String>,
    seen_matches: Vec<(String, Option<bool>)>,
    seen_named_scans: Vec<bool>,
    recheck: Option<RecheckConditions>,
}

impl Default for MockGuard {
    fn default() -> Self {
        Self {
            clock_ms: 0,
            aborted: false,
            unverified: false,
            frame_counter: 0,
            no_frame: false,
            snapshots: VecDeque::new(),
            default_map: Vec::new(),
            observed: Vec::new(),
            looked: None,
            looked_queue: VecDeque::new(),
            matches_ok: true,
            abort_on_map: false,
            abort_on_matches: false,
            takeover_on_matches: false,
            takeover_error: None,
            seen_matches: Vec::new(),
            seen_named_scans: Vec::new(),
            recheck: None,
        }
    }
}

impl WorkflowReplayGuard for MockGuard {
    fn is_aborted(&self) -> bool {
        self.aborted
    }

    fn now_ms(&self) -> u64 {
        self.clock_ms
    }

    fn sleep_ms(&mut self, ms: u64) -> Result<(), OsWorkflowError> {
        if self.aborted {
            return Err(OsWorkflowError::Aborted);
        }
        self.clock_ms += ms;
        Ok(())
    }

    fn check_takeover(&mut self) -> Result<(), OsWorkflowError> {
        if let Some(ref msg) = self.takeover_error {
            return Err(OsWorkflowError::Custom(msg.clone()));
        }
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Option<String>, OsWorkflowError> {
        if self.no_frame {
            return Ok(None);
        }
        self.frame_counter += 1;
        Ok(Some(self.frame_counter.to_string()))
    }

    fn map_controls(&mut self, named: bool) -> Result<Vec<MappedControl>, OsWorkflowError> {
        self.seen_named_scans.push(named);
        if let Some(next_looked) = self.looked_queue.pop_front() {
            self.looked = next_looked;
        }
        if self.abort_on_map {
            self.aborted = true;
        }
        if let Some(next) = self.snapshots.pop_front() {
            Ok(next)
        } else {
            Ok(self.default_map.clone())
        }
    }

    fn looked_window(&mut self) -> Option<String> {
        self.looked.clone()
    }

    fn observe_frame(&mut self, _frame_id: &str, named: bool) -> Result<(), OsWorkflowError> {
        self.observed = self.map_controls(named)?;
        Ok(())
    }

    fn observed_map(&mut self) -> Result<Vec<MappedControl>, OsWorkflowError> {
        Ok(self.observed.clone())
    }

    fn set_recheck_conditions(&mut self, recheck: Option<RecheckConditions>) {
        self.recheck = recheck;
    }

    fn matches_target(&mut self, target: &MappedControl) -> Result<bool, OsWorkflowError> {
        self.seen_matches
            .push((target.window.clone(), target.state));
        if self.abort_on_matches {
            self.aborted = true;
        }
        if self.takeover_on_matches {
            self.takeover_error = Some("Paused \u{00b7} You took control".into());
        }
        Ok(self.matches_ok)
    }

    fn is_unverified(&self) -> bool {
        self.unverified
    }
}

fn button(x: i32) -> MappedControl {
    MappedControl {
        name: "Reports".into(),
        role: "button".into(),
        left: f64::from(x - 4),
        top: 30.0,
        w: 8.0,
        h: 20.0,
        x,
        y: 40,
        window: "main".into(),
        control_id: x.to_string(),
        state: None,
    }
}

fn named_ctrl(name: &str, role: &str, state: Option<bool>, x: i32) -> MappedControl {
    MappedControl {
        name: name.into(),
        role: role.into(),
        state,
        ..button(x)
    }
}

fn run_cmd(
    dir: &Path,
    guard: &mut MockGuard,
    actions: &mut Vec<OsWorkflowAction>,
    text: &str,
    voice: bool,
) -> Result<String, OsWorkflowError> {
    let opts = WorkflowOptions::new(dir).with_voice(voice);
    execute_workflow_command(text, &opts, guard, |_g, act| {
        actions.push(act);
        Ok(())
    })
}

fn json_string_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        for ch in item.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push(']');
    out
}

/// Interactive reader fixture mirroring `reader(t)` in `opensky/test/workflows.test.js`.
struct ReaderFixture {
    page: u32,
    preview: bool,
    replaced_preview: bool,
    events: Vec<&'static str>,
    reviews: Vec<String>,
    aborted: bool,
    takeover_on_next_review: bool,
    stop_on_preview_review: bool,
    replace_on_preview_review: bool,
    clock_ms: u64,
    frame_counter: u64,
    observed: Vec<MappedControl>,
    recheck: Option<RecheckConditions>,
}

impl ReaderFixture {
    fn new() -> Self {
        Self {
            page: 1,
            preview: false,
            replaced_preview: false,
            events: Vec::new(),
            reviews: Vec::new(),
            aborted: false,
            takeover_on_next_review: false,
            stop_on_preview_review: false,
            replace_on_preview_review: false,
            clock_ms: 0,
            frame_counter: 0,
            observed: Vec::new(),
            recheck: None,
        }
    }

    fn snapshot(&self) -> Vec<MappedControl> {
        let mut items = Vec::new();
        for n in 1..=3 {
            items.push(MappedControl {
                name: format!("Page {n}"),
                role: "link".into(),
                left: f64::from(n * 100 - 20),
                top: 10.0,
                w: 40.0,
                h: 24.0,
                x: n * 100,
                y: 22,
                window: "reader".into(),
                control_id: format!("page-{n}"),
                state: None,
            });
        }
        items.push(MappedControl {
            name: "Next".into(),
            role: "button".into(),
            left: 380.0,
            top: 10.0,
            w: 60.0,
            h: 24.0,
            x: 410,
            y: 22,
            window: "reader".into(),
            control_id: "next".into(),
            state: None,
        });
        items.push(MappedControl {
            name: "Preview".into(),
            role: "checkbox".into(),
            left: 480.0,
            top: 10.0,
            w: 80.0,
            h: 24.0,
            x: 520,
            y: 22,
            window: "reader".into(),
            control_id: if self.replaced_preview {
                "replacement".into()
            } else {
                "preview".into()
            },
            state: Some(self.preview),
        });
        items.push(MappedControl {
            name: format!("Current page {}", self.page),
            role: "button".into(),
            left: 600.0,
            top: 10.0,
            w: 160.0,
            h: 34.0,
            x: 680,
            y: 27,
            window: "reader".into(),
            control_id: "current".into(),
            state: None,
        });
        items
    }

    fn click_point(&mut self, x: i32, y: i32) {
        let snap = self.snapshot();
        if let Some(ctrl) = hit_control(&snap, f64::from(x), f64::from(y)) {
            match ctrl.control_id.as_str() {
                "next" => {
                    self.page += 1;
                    self.events.push("next");
                }
                "preview" => {
                    self.preview = !self.preview;
                    self.events.push("preview");
                }
                _ => {}
            }
        }
    }
}

impl WorkflowReplayGuard for ReaderFixture {
    fn is_aborted(&self) -> bool {
        self.aborted
    }

    fn now_ms(&self) -> u64 {
        self.clock_ms
    }

    fn sleep_ms(&mut self, ms: u64) -> Result<(), OsWorkflowError> {
        if self.aborted {
            return Err(OsWorkflowError::Aborted);
        }
        self.clock_ms += ms;
        Ok(())
    }

    fn read_frame(&mut self) -> Result<Option<String>, OsWorkflowError> {
        self.frame_counter += 1;
        Ok(Some(self.frame_counter.to_string()))
    }

    fn map_controls(&mut self, _named: bool) -> Result<Vec<MappedControl>, OsWorkflowError> {
        Ok(self.snapshot())
    }

    fn observe_frame(&mut self, _frame_id: &str, _named: bool) -> Result<(), OsWorkflowError> {
        self.observed = self.snapshot();
        Ok(())
    }

    fn observed_map(&mut self) -> Result<Vec<MappedControl>, OsWorkflowError> {
        Ok(self.observed.clone())
    }

    fn set_recheck_conditions(&mut self, recheck: Option<RecheckConditions>) {
        self.recheck = recheck;
    }

    fn matches_target(&mut self, target: &MappedControl) -> Result<bool, OsWorkflowError> {
        Ok(self
            .snapshot()
            .iter()
            .any(|c| c.control_id == target.control_id && c.window == target.window))
    }
}

fn run_reader_attempt(dir: &Path, app: &mut ReaderFixture) -> Result<String, OsWorkflowError> {
    app.aborted = false;
    let opts = WorkflowOptions::new(dir);
    execute_workflow_command("run workflow read", &opts, app, |g, act| {
        if let OsWorkflowAction::Click {
            x: Some(x),
            y: Some(y),
        } = act
        {
            let snap = g.snapshot();
            let clicked_id = hit_control(&snap, f64::from(x), f64::from(y))
                .map(|c| c.control_id.clone())
                .unwrap_or_default();
            g.reviews.push(clicked_id.clone());

            if g.takeover_on_next_review {
                g.takeover_on_next_review = false;
                return Err(OsWorkflowError::Custom(
                    "Paused \u{00b7} You took control".into(),
                ));
            }
            if clicked_id == "preview" {
                if g.stop_on_preview_review {
                    g.aborted = true;
                } else if g.replace_on_preview_review {
                    g.replaced_preview = true;
                }
            }
            if let Some(recheck) = g.recheck.clone() {
                recheck.verify(g)?;
            }
            g.click_point(x, y);
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// 1..29: Direct ports of every test in `opensky/test/workflows.test.js`
// ---------------------------------------------------------------------------

#[test]
fn definitions_survive_reload_without_persisting_replay_inputs() {
    let tmp = TempDirGuard::new("reload");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    assert_eq!(
        run_cmd(&tmp.path, &mut guard, &mut actions, "list workflows", false).unwrap(),
        "No saved workflows"
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow find-text ["find on page","type {{query}}"]"#,
            false,
        )
        .unwrap(),
        "Saved find-text \u{00b7} query"
    );
    let before = fs::read_to_string(tmp.workflows_file()).unwrap();
    assert!(actions.is_empty());

    assert_eq!(
        run_cmd(&tmp.path, &mut guard, &mut actions, "List workflows.", true).unwrap(),
        "find-text"
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "Run workflow find text with Apples then press Enter.",
            true,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(
        actions,
        vec![
            OsWorkflowAction::Press {
                text: "primary+f".into(),
            },
            OsWorkflowAction::Type {
                text: "Apples then press Enter".into(),
            },
        ]
    );
    assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);

    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow find-text ["scroll down"]"#,
            false,
        ),
        Err(OsWorkflowError::AlreadyExists)
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "delete workflow find-text",
            true,
        ),
        Err(OsWorkflowError::ChangesRequireBar)
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "delete workflow find-text",
            false,
        )
        .unwrap(),
        "Deleted find-text"
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow find-text",
            false,
        ),
        Err(OsWorkflowError::NotFound)
    );
}

#[test]
fn learning_editing_and_discarding_need_the_bar_even_on_a_typo() {
    let tmp = TempDirGuard::new("learning-bar");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    for input in [
        "learn workflow find text",
        "learn workflow",
        "review workflow",
        "please review workflow {oops",
        "cancel workflow",
        "Hey, Open Sky, could you learn workflow a!",
        "Hey SkyStrike, please learn workflow a!",
    ] {
        assert!(is_workflow(input), "expected workflow prefix: {input}");
        assert!(
            manages_workflows(input),
            "expected manages_workflows: {input}"
        );
        assert_eq!(
            run_cmd(&tmp.path, &mut guard, &mut actions, input, true),
            Err(OsWorkflowError::LearningRequiresBar),
            "{input}"
        );
    }
    assert!(actions.is_empty());
    assert!(!tmp.workflows_file().exists());
}

#[test]
fn lesson_keeps_only_local_template_and_replay_binds_new_controls_and_values() {
    let tmp = TempDirGuard::new("lesson");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let cmd = learning_command("Please learn workflow Select View");
    assert_eq!(
        cmd,
        Some(LearningCommand::Learn {
            name: "select-view".into(),
        })
    );
    for bad in ["", "../file", &"a".repeat(49), "8-view", "x !"] {
        assert_eq!(
            learning_command(&format!("learn workflow {bad}")),
            Some(LearningCommand::Invalid),
            "{bad}"
        );
    }
    assert_eq!(learning_command("Explain how I can learn workflows"), None);
    assert_eq!(
        learning_command("review workflow"),
        Some(LearningCommand::Review)
    );
    assert_eq!(
        learning_command("cancel workflow"),
        Some(LearningCommand::Cancel)
    );

    let mut lesson = WorkflowLesson::new("select-view");
    assert_eq!(lesson.name(), "select-view");
    assert_eq!(lesson.draft(), None);
    lesson.add(&[
        OsWorkflowAction::Click {
            x: Some(121),
            y: Some(87),
        },
        OsWorkflowAction::Type {
            text: "private input".into(),
        },
    ]);
    lesson.add(&[
        OsWorkflowAction::Click {
            x: Some(311),
            y: Some(504),
        },
        OsWorkflowAction::Type {
            text: "private second input".into(),
        },
    ]);
    let draft = lesson.draft().unwrap();
    assert_eq!(
        draft,
        r#"save workflow select-view ["click {{control}}","type {{text}}","click {{control2}}","type {{text2}}"]"#
    );
    let debug_repr = format!("{lesson:?}");
    assert!(!debug_repr.contains("private"));
    assert!(!debug_repr.contains("121"));
    assert!(!debug_repr.contains("311"));
    assert!(!tmp.workflows_file().exists());

    let edited = draft
        .replace("select-view", "my-report")
        .replace("{{text}}", "{{query}}");
    let draft_opts = WorkflowOptions::new(&tmp.path).with_draft(true);
    execute_workflow_command(&edited, &draft_opts, &mut guard, |_g, act| {
        actions.push(act);
        Ok(())
    })
    .unwrap();

    let saved = fs::read_to_string(tmp.workflows_file()).unwrap();
    assert!(!saved.contains("private"));
    assert!(!saved.contains("121"));
    assert!(!saved.contains("311"));
    assert!(actions.is_empty());

    let replay = r#"run workflow my-report {"control":"Reports","query":"press enter","control2":"Search","text2":"new value"}"#;
    guard.default_map = vec![button(42), button(72)];
    assert_eq!(
        run_cmd(&tmp.path, &mut guard, &mut actions, replay, false),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert!(actions.is_empty());

    guard.default_map = vec![button(42), named_ctrl("Search", "button", None, 820)];
    assert_eq!(
        run_cmd(&tmp.path, &mut guard, &mut actions, replay, false).unwrap(),
        "Workflow complete"
    );
    assert_eq!(
        actions,
        vec![
            OsWorkflowAction::Click {
                x: Some(42),
                y: Some(40),
            },
            OsWorkflowAction::Type {
                text: "press enter".into(),
            },
            OsWorkflowAction::Click {
                x: Some(820),
                y: Some(40),
            },
            OsWorkflowAction::Type {
                text: "new value".into(),
            },
        ]
    );
    assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), saved);
}

#[test]
fn safe_shortcuts_launches_waits_and_scrolls_survive_round_trip() {
    let tmp = TempDirGuard::new("roundtrip");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let mut lesson = WorkflowLesson::new("travel");
    let steps = vec![
        parse_local_command("open browser").unwrap(),
        OsWorkflowAction::Wait,
        parse_local_command("find on page").unwrap(),
        OsWorkflowAction::Type {
            text: "original".into(),
        },
        parse_local_command("press enter").unwrap(),
        parse_local_command("scroll up 212").unwrap(),
        parse_local_command("scroll down").unwrap(),
        parse_local_command("press tab").unwrap(),
    ];
    lesson.add(&steps);
    let draft = lesson.draft().unwrap();
    run_cmd(&tmp.path, &mut guard, &mut actions, &draft, false).unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        "run workflow travel with new text",
        false,
    )
    .unwrap();

    let expected: Vec<OsWorkflowAction> = steps
        .into_iter()
        .filter(|s| *s != OsWorkflowAction::Wait)
        .map(|s| match s {
            OsWorkflowAction::Type { .. } => OsWorkflowAction::Type {
                text: "new text".into(),
            },
            other => other,
        })
        .collect();
    assert_eq!(actions, expected);
    assert_eq!(guard.clock_ms, WAIT_STEP_MS);
}

#[test]
fn saved_press_next_and_prior_mean_pagedown_and_pageup() {
    let tmp = TempDirGuard::new("next-prior");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow reading ["press next","press prior"]"#,
        false,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        "run workflow reading",
        false,
    )
    .unwrap();
    assert_eq!(
        actions,
        vec![
            OsWorkflowAction::Press {
                text: "pagedown".into(),
            },
            OsWorkflowAction::Press {
                text: "pageup".into(),
            },
        ]
    );
}

#[test]
fn failed_partial_unsafe_or_overlong_lesson_cannot_become_draft() {
    let first = parse_local_command("new tab").unwrap();
    let unsupported_cases = vec![
        OsWorkflowAction::CopyRegion {
            x: 0,
            y: 0,
            w: 100,
            h: 100,
        },
        OsWorkflowAction::Press { text: "1".into() },
        OsWorkflowAction::Press { text: "a".into() },
        OsWorkflowAction::Scroll {
            dy: 600,
            x: Some(123),
            y: Some(456),
        },
        OsWorkflowAction::Scroll {
            dy: MAX_SCROLL_DELTA + 1,
            x: None,
            y: None,
        },
        OsWorkflowAction::Open {
            text: "unknown private app".into(),
        },
        OsWorkflowAction::Label {
            text: "private".into(),
            x: 500,
            y: 400,
        },
        OsWorkflowAction::DoubleClick {
            x: Some(10),
            y: Some(20),
        },
        OsWorkflowAction::Record { seconds: 5 },
    ];

    for bad in unsupported_cases {
        let mut lesson = WorkflowLesson::new("sample");
        lesson.add(&[first.clone(), bad, first.clone()]);
        lesson.add(std::slice::from_ref(&first));
        assert!(lesson.is_failed());
        assert_eq!(lesson.draft(), None);
        assert!(lesson.lines().is_empty());
        assert!(!format!("{lesson:?}").contains("private"));
    }

    let mut lesson = WorkflowLesson::new("sample");
    lesson.add(&[OsWorkflowAction::Wait]);
    assert_eq!(lesson.draft(), None);
    let fill = vec![first.clone(); MAX_OS_WORKFLOW_STEPS - 1];
    lesson.add(&fill);
    assert!(lesson.draft().is_some());
    lesson.add(std::slice::from_ref(&first));
    assert!(lesson.is_failed());
    assert_eq!(lesson.draft(), None);
}

#[test]
fn draft_edit_is_save_only_never_run_deletion_or_overwrite() {
    let tmp = TempDirGuard::new("draft-only");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow sample ["new tab"]"#,
        false,
    )
    .unwrap();
    let before = fs::read_to_string(tmp.workflows_file()).unwrap();
    let draft_opts = WorkflowOptions::new(&tmp.path).with_draft(true);

    for edit in [
        "run workflow sample",
        "list workflows",
        "delete workflow sample",
        "save workflow new [",
        r#"save workflow sample ["press enter"]"#,
        r#"save workflow new ["type private"]"#,
        r#"save workflow new ["new tab","unknown"]"#,
    ] {
        let res = execute_workflow_command(edit, &draft_opts, &mut guard, |_g, act| {
            actions.push(act);
            Ok(())
        });
        assert!(res.is_err(), "{edit}");
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);
        assert!(actions.is_empty());
    }
}

#[test]
fn bad_definitions_and_missing_or_extra_inputs_fail_before_first_action() {
    let tmp = TempDirGuard::new("validation");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let overlong_steps = vec!["wait"; MAX_OS_WORKFLOW_STEPS + 1];
    let overlong = format!(
        "save workflow sample {}",
        json_string_array(&overlong_steps)
    );
    for text in [
        "save workflow ../notes []",
        "save workflow sample [",
        r#"save workflow sample ["zoom in","unknown"]"#,
        r#"save workflow sample ["type store me"]"#,
        r#"save workflow sample ["type {{bad name}}"]"#,
        r#"save workflow sample ["press {{key}}"]"#,
        r#"save workflow sample ["scroll down 4000"]"#,
        overlong.as_str(),
    ] {
        assert!(is_workflow(text), "{text}");
        assert!(
            run_cmd(&tmp.path, &mut guard, &mut actions, text, false).is_err(),
            "{text}"
        );
    }
    assert!(!is_workflow("Explain how to run workflow examples"));
    assert!(!tmp.workflows_file().exists());

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow sample ["new tab","type {{one}}","type {{two}}"]"#,
        false,
    )
    .unwrap();

    for suffix in [
        "",
        " with yes",
        r#" {"one":"x","two":3}"#,
        r#" {"one":"x","two":"y","z":"a"}"#,
        r#" {"one":"x","__proto__":"z"}"#,
    ] {
        let cmd = format!("run workflow sample{suffix}");
        assert!(
            run_cmd(&tmp.path, &mut guard, &mut actions, &cmd, false).is_err(),
            "{cmd}"
        );
    }
    assert!(actions.is_empty());

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"run workflow sample {"one":"{{two}}","two":"click"}"#,
        false,
    )
    .unwrap();
    assert_eq!(
        actions[1..],
        [
            OsWorkflowAction::Type {
                text: "{{two}}".into(),
            },
            OsWorkflowAction::Type {
                text: "click".into(),
            },
        ]
    );

    fs::write(tmp.workflows_file(), "{").unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "delete workflow sample",
            false,
        ),
        Err(OsWorkflowError::InvalidJson)
    );
    assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), "{");
}

#[test]
fn control_name_must_fit_96_chars_at_save_and_bind_time() {
    let tmp = TempDirGuard::new("len96");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let label = format!("{}April", "Report ".repeat(13));
    assert_eq!(label.encode_utf16().count(), MAX_CONTROL_NAME_UTF16);
    guard.default_map = vec![named_ctrl(&label, "button", None, 100)];

    for verb in ["click", "expect", "wait for"] {
        let name = verb.replace(' ', "-");
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!(r#"save workflow {name} ["{verb} {label}"]"#),
            false,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!("run workflow {name}"),
                false,
            )
            .unwrap(),
            "Workflow complete"
        );
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!(r#"save workflow by-{name} ["new tab","{verb} {{{{target}}}}"]"#),
            false,
        )
        .unwrap();
        let before = fs::read_to_string(tmp.workflows_file()).unwrap();

        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!(r#"save workflow invalid ["{verb} {label}!"]"#),
                false,
            ),
            Err(OsWorkflowError::InvalidControlNameLength)
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!("run workflow by-{name} with {label}!"),
                false,
            ),
            Err(OsWorkflowError::InvalidControlNameLength)
        );
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);
    }
    assert_eq!(
        actions,
        vec![OsWorkflowAction::Click {
            x: Some(100),
            y: Some(40),
        }]
    );
}

#[test]
fn fresh_run_after_manual_next_cannot_advance_past_selected_page() {
    let tmp = TempDirGuard::new("advance-page");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow advance ["expect selected Page 1","click Next","expect selected Page 2"]"#,
        false,
    )
    .unwrap();

    let page_snapshot = |selected_page: i32| -> Vec<MappedControl> {
        vec![
            named_ctrl("Page 1", "tab", Some(selected_page == 1), 100),
            named_ctrl("Page 2", "tab", Some(selected_page == 2), 200),
            named_ctrl("Page 3", "tab", Some(selected_page == 3), 300),
            named_ctrl("Next", "button", None, 400),
        ]
    };

    guard.snapshots = VecDeque::from([page_snapshot(1), page_snapshot(1), page_snapshot(2)]);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow advance",
            false,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(
        std::mem::take(&mut actions),
        vec![OsWorkflowAction::Click {
            x: Some(400),
            y: Some(40),
        }]
    );

    // Already on Page 2 after a manual click: refuses to advance past Page 2.
    guard.snapshots = VecDeque::from([page_snapshot(2)]);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow advance",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert!(actions.is_empty());
}

#[test]
fn after_takeover_replay_advances_only_if_reader_is_still_on_page_1() {
    for manual in [false, true] {
        let tmp = TempDirGuard::new(if manual {
            "takeover-manual"
        } else {
            "takeover-retry"
        });
        let mut app = ReaderFixture::new();
        let opts = WorkflowOptions::new(&tmp.path);
        execute_workflow_command(
            r#"save workflow read ["expect Current page 1","click Next","expect Current page 2","expect unchecked Preview","click Preview","expect checked Preview"]"#,
            &opts,
            &mut app,
            |_g, _act| Ok(()),
        )
        .unwrap();

        app.takeover_on_next_review = true;
        let err = run_reader_attempt(&tmp.path, &mut app).unwrap_err();
        assert!(err.to_string().contains("took control"), "{err}");
        assert_eq!(app.page, 1);
        assert!(!app.preview);
        assert!(app.events.is_empty());

        if manual {
            app.click_point(410, 22);
            assert_eq!(
                run_reader_attempt(&tmp.path, &mut app),
                Err(OsWorkflowError::ExpectedOneMatchingControl)
            );
            assert_eq!(app.reviews, vec!["next".to_string()]);
            assert_eq!(app.page, 2);
            assert!(!app.preview);
            assert_eq!(app.events, vec!["next"]);
        } else {
            assert_eq!(
                run_reader_attempt(&tmp.path, &mut app).unwrap(),
                "Workflow complete"
            );
            assert_eq!(
                app.reviews,
                vec![
                    "next".to_string(),
                    "next".to_string(),
                    "preview".to_string()
                ]
            );
            assert_eq!(app.page, 2);
            assert!(app.preview);
            assert_eq!(app.events, vec!["next", "preview"]);
        }
    }
}

#[test]
fn stop_or_replaced_control_during_second_review_leaves_first_click_intact() {
    for stop in [true, false] {
        let tmp = TempDirGuard::new(if stop {
            "second-review-stop"
        } else {
            "second-review-replace"
        });
        let mut app = ReaderFixture::new();
        let opts = WorkflowOptions::new(&tmp.path);
        execute_workflow_command(
            r#"save workflow read ["expect Current page 1","click Next","expect Current page 2","expect unchecked Preview","click Preview","expect checked Preview"]"#,
            &opts,
            &mut app,
            |_g, _act| Ok(()),
        )
        .unwrap();

        if stop {
            app.stop_on_preview_review = true;
        } else {
            app.replace_on_preview_review = true;
        }

        let err = run_reader_attempt(&tmp.path, &mut app).unwrap_err();
        if stop {
            assert_eq!(err, OsWorkflowError::Aborted);
        } else {
            assert_eq!(err, OsWorkflowError::TargetChanged);
        }
        assert_eq!(
            run_reader_attempt(&tmp.path, &mut app),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert_eq!(app.reviews, vec!["next".to_string(), "preview".to_string()]);
        assert_eq!(app.page, 2);
        assert!(!app.preview);
        assert_eq!(app.events, vec!["next"]);
    }
}

#[test]
fn each_state_requires_one_control_of_right_kind_with_explicit_boolean() {
    let tmp = TempDirGuard::new("states");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    for (role, yes, no) in [
        ("tab", "selected", "unselected"),
        ("radio", "selected", "unselected"),
        ("checkbox", "checked", "unchecked"),
        ("switch", "checked", "unchecked"),
        ("menuitem", "expanded", "collapsed"),
    ] {
        for (word, expected) in [(yes, true), (no, false)] {
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!(r#"save workflow sample ["expect {word} Preview","scroll down"]"#),
                false,
            )
            .unwrap();
            let right = named_ctrl("Preview", role, Some(expected), 100);
            let bad_lists = vec![
                vec![named_ctrl("Preview", role, Some(!expected), 100)],
                vec![named_ctrl("Preview", role, None, 100)],
                vec![named_ctrl("Preview", "button", Some(expected), 100)],
                vec![
                    right.clone(),
                    named_ctrl("Preview", role, Some(!expected), 200),
                ],
                vec![right.clone(), named_ctrl("Preview", "button", None, 200)],
                vec![named_ctrl(
                    &format!("{word} Preview"),
                    role,
                    Some(expected),
                    100,
                )],
            ];
            for list in bad_lists {
                guard.default_map = list;
                assert_eq!(
                    run_cmd(
                        &tmp.path,
                        &mut guard,
                        &mut actions,
                        "run workflow sample",
                        false,
                    ),
                    Err(OsWorkflowError::ExpectedOneMatchingControl)
                );
                assert!(actions.is_empty());
            }

            guard.default_map = vec![right];
            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    "run workflow sample",
                    false,
                )
                .unwrap(),
                "Workflow complete"
            );
            assert_eq!(actions.drain(..).count(), 1);
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "delete workflow sample",
                false,
            )
            .unwrap();
        }
    }
}

#[test]
fn existing_labels_explicit_names_and_input_values_keep_literal_meaning() {
    let tmp = TempDirGuard::new("literal-labels");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    fs::write(
        tmp.workflows_file(),
        r#"{"old":["expect Selected photos"]}"#,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow literal ["expect named Selected photos"]"#,
        false,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow parameter ["expect {{label}}"]"#,
        false,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow selected ["expect selected {{label}}"]"#,
        false,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow click ["click Selected photos"]"#,
        false,
    )
    .unwrap();

    let before = fs::read_to_string(tmp.workflows_file()).unwrap();
    guard.default_map = vec![named_ctrl("Selected photos", "button", None, 200)];
    for suffix in ["old", "literal", "parameter with Selected photos", "click"] {
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!("run workflow {suffix}"),
                false,
            )
            .unwrap(),
            "Workflow complete"
        );
    }
    assert_eq!(
        actions,
        vec![OsWorkflowAction::Click {
            x: Some(200),
            y: Some(40),
        }]
    );

    guard.default_map = vec![named_ctrl("Travel", "tab", Some(true), 120)];
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow parameter with selected Travel",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow selected with Travel",
            true,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);

    guard.default_map = vec![named_ctrl("photos", "tab", Some(true), 120)];
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow old",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow literal",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
}

#[test]
fn broken_condition_later_in_workflow_fails_before_first_step() {
    let tmp = TempDirGuard::new("broken-cond");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let over96 = format!("expect checked {}", "a".repeat(97));
    for cond in [
        "expect selected",
        "expect named",
        "wait for expanded {{bad key}}",
        over96.as_str(),
    ] {
        let payload = json_string_array(&["scroll down", cond]);
        assert!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!("save workflow bad {payload}"),
                false,
            )
            .is_err(),
            "{cond}"
        );
    }

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow bound ["scroll down","expect checked {{item}}"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!("run workflow bound with {}", "a".repeat(97)),
            false,
        ),
        Err(OsWorkflowError::InvalidControlNameLength)
    );

    fs::write(
        tmp.workflows_file(),
        r#"{"bad":{"version":3,"steps":["scroll down"]}}"#,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow bad",
            false,
        ),
        Err(OsWorkflowError::InvalidStepCount)
    );
    assert!(actions.is_empty());
}

#[test]
fn wait_for_state_follows_original_window_and_checks_fresh_target() {
    let tmp = TempDirGuard::new("wait-state-window");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let off = named_ctrl("Wi-Fi", "switch", Some(false), 130);
    let on = named_ctrl("Wi-Fi", "switch", Some(true), 130);
    let mut replacement = on.clone();
    replacement.window = "other".into();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow connect ["wait for checked Wi-Fi","scroll down"]"#,
        false,
    )
    .unwrap();

    guard.snapshots = VecDeque::from([
        vec![off.clone()],
        vec![replacement],
        vec![off],
        vec![on.clone()],
        vec![on],
    ]);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow connect",
            false,
        ),
        Err(OsWorkflowError::ActiveWindowChanged)
    );
    assert!(actions.is_empty());

    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow connect",
            false,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(guard.seen_matches, vec![("main".to_string(), Some(true))]);
    assert_eq!(actions.len(), 1);
}

#[test]
fn stale_replaced_or_lost_prerequisite_blocks_following_step() {
    let tmp = TempDirGuard::new("prereq-lost");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let preview = named_ctrl("Preview", "checkbox", Some(true), 200);
    let export_btn = named_ctrl("Export", "button", None, 320);
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow publish ["expect checked Preview","click Export"]"#,
        false,
    )
    .unwrap();

    let mutations = vec![
        vec![],
        vec![named_ctrl("Preview", "checkbox", Some(false), 200)],
        vec![named_ctrl("Preview", "checkbox", Some(true), 240)],
        vec![named_ctrl("Preview", "switch", Some(true), 200)],
        vec![
            preview.clone(),
            named_ctrl("Preview", "checkbox", Some(false), 240),
        ],
    ];
    for mut second in mutations {
        second.push(export_btn.clone());
        guard.snapshots = VecDeque::from([vec![preview.clone(), export_btn.clone()], second]);
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow publish",
                false,
            ),
            Err(OsWorkflowError::TargetChanged)
        );
        assert!(actions.is_empty());
    }

    guard.default_map = vec![preview, export_btn];
    guard.matches_ok = false;
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow publish",
            false,
        ),
        Err(OsWorkflowError::TargetChanged)
    );
    assert!(actions.is_empty());
}

#[test]
fn empty_first_scan_still_binds_state_wait_to_active_window() {
    let tmp = TempDirGuard::new("empty-first-scan");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let mut replacement = named_ctrl("Preview", "checkbox", Some(false), 240);
    replacement.window = "replacement".into();
    guard.snapshots = VecDeque::from([vec![], vec![replacement]]);
    guard.looked_queue = VecDeque::from([Some("main".into()), Some("replacement".into())]);

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow inspect ["wait for unchecked Preview","scroll down"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow inspect",
            false,
        ),
        Err(OsWorkflowError::ActiveWindowChanged)
    );
    assert!(actions.is_empty());
}

#[test]
fn state_change_after_resolution_blocks_action_via_recheck_conditions() {
    let tmp = TempDirGuard::new("post-res-recheck");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow review ["expect selected Page 1","scroll down"]"#,
        false,
    )
    .unwrap();

    let selected_tab = named_ctrl("Page 1", "tab", Some(true), 80);
    let unselected_tab = named_ctrl("Page 1", "tab", Some(false), 80);
    guard.snapshots = VecDeque::from([
        vec![selected_tab.clone()],
        vec![selected_tab],
        vec![unselected_tab],
    ]);

    let opts = WorkflowOptions::new(&tmp.path);
    let res = execute_workflow_command("run workflow review", &opts, &mut guard, |g, act| {
        if let Some(recheck) = g.recheck.clone() {
            recheck.verify(g)?;
        }
        actions.push(act);
        Ok(())
    });
    assert_eq!(res, Err(OsWorkflowError::TargetChanged));
    assert!(actions.is_empty());
}

#[test]
fn stop_or_takeover_during_state_check_prevents_any_later_input() {
    let tmp = TempDirGuard::new("stop-takeover-state");
    let mut actions = Vec::new();

    for stop in [true, false] {
        let mut guard = MockGuard {
            default_map: vec![named_ctrl("File", "menuitem", Some(true), 200)],
            abort_on_matches: stop,
            takeover_on_matches: !stop,
            ..Default::default()
        };
        let wf = if stop { "pub-stop" } else { "pub-takeover" };
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!(r#"save workflow {wf} ["expect expanded File","scroll down"]"#),
            false,
        )
        .unwrap();
        let err = run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!("run workflow {wf}"),
            false,
        )
        .unwrap_err();
        if stop {
            assert_eq!(err, OsWorkflowError::Aborted);
        } else {
            assert!(err.to_string().contains("took control"));
        }
        assert!(actions.is_empty());
    }
}

#[test]
fn replay_waits_for_delayed_control_and_resolves_click_again_after_movement() {
    let tmp = TempDirGuard::new("delayed-movement");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    guard.snapshots = VecDeque::from([vec![], vec![button(80)], vec![button(100)]]);
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow choose ["wait for {{label}}","click {{label}}"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow choose with reports",
            false,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(
        actions,
        vec![OsWorkflowAction::Click {
            x: Some(100),
            y: Some(40),
        }]
    );
    assert!(guard.snapshots.is_empty());
    assert!(guard.clock_ms >= WAIT_FOR_POLL_MS);
}

#[test]
fn matching_name_in_replacement_window_cannot_satisfy_checked_click() {
    let tmp = TempDirGuard::new("replacement-win");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let mut other = button(100);
    other.window = "second".into();
    guard.snapshots = VecDeque::from([vec![button(80)], vec![other]]);

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow select ["expect Reports","click Reports"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow select",
            false,
        ),
        Err(OsWorkflowError::ActiveWindowChanged)
    );
    assert!(actions.is_empty());
}

#[test]
fn later_condition_cannot_rebind_window_selected_by_first() {
    let tmp = TempDirGuard::new("no-rebind-window");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    let mut other = button(100);
    other.window = "replacement".into();

    for condition in ["wait for Reports", "expect Reports"] {
        guard.seen_matches.clear();
        guard.snapshots =
            VecDeque::from([vec![button(80)], vec![other.clone()], vec![other.clone()]]);
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!(r#"save workflow select ["expect Reports","{condition}","click Reports"]"#),
            false,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow select",
                false,
            ),
            Err(OsWorkflowError::ActiveWindowChanged)
        );
        assert_eq!(guard.seen_matches, vec![("main".to_string(), None)]);
        assert!(actions.is_empty());
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "delete workflow select",
            false,
        )
        .unwrap();
    }
}

#[test]
fn duplicate_overlapping_missing_and_stale_targets_stop_replay() {
    let tmp = TempDirGuard::new("dup-overlap-stale");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow choose ["click Reports","next tab"]"#,
        false,
    )
    .unwrap();

    let mut overlapping = button(50);
    overlapping.name = "Other".into();
    overlapping.control_id = "other".into();

    for rows in [
        vec![],
        vec![button(50), button(90)],
        vec![button(50), overlapping],
    ] {
        guard.default_map = rows;
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow choose",
                false,
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
    }

    guard.default_map = vec![button(50)];
    guard.matches_ok = false;
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow choose",
            false,
        ),
        Err(OsWorkflowError::TargetChanged)
    );
    assert!(actions.is_empty());
}

#[test]
fn named_workflow_steps_never_infer_uniqueness_from_partial_scan() {
    let tmp = TempDirGuard::new("partial-scan");
    let mut actions = Vec::new();

    let mut raw_controls: Vec<RawControl> = (0..130)
        .map(|i| RawControl {
            id: i.to_string(),
            name: if i == 129 {
                "Save".into()
            } else {
                format!("Item {i}")
            },
            role: "button".into(),
            state: None,
            x: f64::from((i % 20) * 50),
            y: f64::from((i / 20) * 50),
            width: 40.0,
            height: 40.0,
        })
        .collect();
    let bounds = ControlBounds {
        x: 0.0,
        y: 0.0,
        width: 1000.0,
        height: 1000.0,
    };

    raw_controls[0].name = "Save".into();
    let truncated_snap = ControlSnapshot {
        window: "main".into(),
        controls: raw_controls[..64].to_vec(),
        truncated: true,
    };
    assert!(build_control_map(&truncated_snap, bounds, true).is_empty());

    let mut guard = MockGuard::default();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow choose ["expect Save","click Save"]"#,
        false,
    )
    .unwrap();
    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow direct ["click Save"]"#,
        false,
    )
    .unwrap();

    // Truncated scan maps to empty -> both workflows fail.
    guard.default_map = build_control_map(&truncated_snap, bounds, true);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow choose",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow direct",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );

    // Full scan reveals duplicate "Save" -> still fails.
    let full_dup = ControlSnapshot {
        window: "main".into(),
        controls: raw_controls.clone(),
        truncated: false,
    };
    guard.default_map = build_control_map(&full_dup, bounds, true);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow choose",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert!(actions.is_empty());

    // Disambiguated full scan succeeds and clicks item 129 at (470, 320).
    raw_controls[0].name = "Close".into();
    let full_unique = ControlSnapshot {
        window: "main".into(),
        controls: raw_controls,
        truncated: false,
    };
    guard.default_map = build_control_map(&full_unique, bounds, true);
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow choose",
            false,
        )
        .unwrap(),
        "Workflow complete"
    );
    assert_eq!(
        actions,
        vec![OsWorkflowAction::Click {
            x: Some(470),
            y: Some(320),
        }]
    );
    assert!(!guard.seen_named_scans.is_empty());
    assert!(guard.seen_named_scans.iter().all(|&named| named));
}

#[test]
fn stopped_workflow_cannot_resume_when_pending_observation_resolves() {
    let tmp = TempDirGuard::new("stopped-obs");
    let mut guard = MockGuard {
        default_map: vec![button(20)],
        abort_on_map: true,
        ..Default::default()
    };
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow inspect ["click Reports","new tab"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow inspect",
            false,
        ),
        Err(OsWorkflowError::Aborted)
    );
    assert!(actions.is_empty());
}

#[test]
fn takeover_during_pause_or_control_lookup_prevents_later_steps() {
    for step in ["wait", "wait for Reports", "expect Reports"] {
        let tmp = TempDirGuard::new("takeover-step");
        let mut guard = MockGuard {
            default_map: vec![button(100)],
            takeover_error: Some("Paused \u{00b7} You took control".into()),
            ..Default::default()
        };
        let mut actions = Vec::new();

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            &format!(r#"save workflow guarded ["{step}","scroll down"]"#),
            false,
        )
        .unwrap();
        let err = run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow guarded",
            false,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("You took control"),
            "{step}: {err}"
        );
        assert!(actions.is_empty());
    }
}

#[test]
fn failed_check_or_unverified_action_skips_remaining_inputs() {
    let tmp = TempDirGuard::new("unverified");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow inspect ["expect Reports","next tab","zoom in"]"#,
        false,
    )
    .unwrap();
    assert_eq!(
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow inspect",
            false,
        ),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert!(actions.is_empty());

    guard.default_map = vec![button(20)];
    let opts = WorkflowOptions::new(&tmp.path);
    let msg = execute_workflow_command("run workflow inspect", &opts, &mut guard, |g, act| {
        actions.push(act);
        g.unverified = true;
        Ok(())
    })
    .unwrap();
    assert_eq!(msg, "Couldn\u{2019}t confirm the result. Workflow paused.");
    assert_eq!(
        actions,
        vec![OsWorkflowAction::Press {
            text: "ctrl+tab".into(),
        }]
    );
}

#[test]
fn locally_transcribed_voice_workflows_dispatch_and_error_verbatim() {
    let tmp = TempDirGuard::new("voice-verbatim");
    let mut guard = MockGuard::default();
    let mut actions = Vec::new();

    run_cmd(
        &tmp.path,
        &mut guard,
        &mut actions,
        r#"save workflow sample ["type {{value}}"]"#,
        false,
    )
    .unwrap();

    let cases = [
        ("Hey Opensky, please list workflows.", "sample"),
        (
            "Could you run workflow sample with Apples?",
            "Workflow complete",
        ),
        (
            "Hey, Open Sky, can you please run workflow sample with My  File?",
            "Workflow complete",
        ),
        (
            "Please run workflow missing with private input.",
            "Workflow not found.",
        ),
        (
            "Opensky, please delete workflow sample.",
            "Type changes to saved workflows in the bar.",
        ),
        (
            "Hey Opensky, could you save workflow test []?",
            "Type changes to saved workflows in the bar.",
        ),
        (
            "Learn workflow test",
            "Type workflow learning commands in the bar.",
        ),
        (
            "Please review workflow.",
            "Type workflow learning commands in the bar.",
        ),
        (
            "Cancel workflow",
            "Type workflow learning commands in the bar.",
        ),
    ];

    let mut results = Vec::new();
    for (text, _) in cases {
        assert!(is_workflow(text), "must intercept locally: {text}");
        let res = match run_cmd(&tmp.path, &mut guard, &mut actions, text, true) {
            Ok(msg) => msg,
            Err(err) => err.to_string(),
        };
        results.push(res);
    }

    let expected: Vec<String> = cases.iter().map(|(_, exp)| (*exp).to_string()).collect();
    assert_eq!(results, expected);
    assert_eq!(
        actions,
        vec![
            OsWorkflowAction::Type {
                text: "Apples".into(),
            },
            OsWorkflowAction::Type {
                text: "My  File".into(),
            },
        ]
    );
}

// ---------------------------------------------------------------------------
// 30..34: Pure-Rust SkyStrike API & edge-case integration coverage
// ---------------------------------------------------------------------------

#[test]
fn action_command_roundtrip_and_workflow_lesson_from_action_commands() {
    // Coordinate scaling, scroll sign inversion, shortcut translation, and non-recordable actions.
    assert_eq!(
        OsWorkflowAction::Open {
            text: "browser".into(),
        }
        .to_action_command(1920, 1080, None),
        Some(ActionCommand::OpenUrl {
            url: "https://www.google.com".into(),
        })
    );
    assert_eq!(
        OsWorkflowAction::Open {
            text: "notepad".into(),
        }
        .to_action_command(1920, 1080, None),
        Some(ActionCommand::LaunchApp {
            target: "notepad".into(),
        })
    );
    assert_eq!(
        OsWorkflowAction::Click {
            x: Some(500),
            y: Some(250),
        }
        .to_action_command(1920, 1080, None),
        Some(ActionCommand::Click {
            x: 960,
            y: 270,
            button: MouseButton::Left,
            count: 1,
        })
    );
    assert_eq!(
        OsWorkflowAction::Click { x: None, y: None }.to_action_command(1920, 1080, Some((12, 34))),
        Some(ActionCommand::Click {
            x: 12,
            y: 34,
            button: MouseButton::Left,
            count: 1,
        })
    );
    assert_eq!(
        OsWorkflowAction::Click { x: None, y: None }.to_action_command(1920, 1080, None),
        None
    );
    assert_eq!(
        OsWorkflowAction::Scroll {
            dy: 600,
            x: None,
            y: None,
        }
        .to_action_command(1920, 1080, None),
        Some(ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -600,
        })
    );
    assert_eq!(
        OsWorkflowAction::Press {
            text: "primary+shift+escape".into(),
        }
        .to_action_command(1920, 1080, None),
        Some(ActionCommand::Press {
            combo: "ctrl+shift+esc".into(),
        })
    );
    assert_eq!(
        OsWorkflowAction::Wait.to_action_command(1920, 1080, None),
        Some(ActionCommand::Wait { ms: WAIT_STEP_MS })
    );
    assert_eq!(
        OsWorkflowAction::Record { seconds: 5 }.to_action_command(1920, 1080, None),
        None
    );

    // Reverse conversion & `WorkflowLesson::add_action_commands`.
    let mut lesson = WorkflowLesson::new("from-cmds");
    lesson.add_action_commands(&[
        ActionCommand::OpenUrl {
            url: "https://www.google.com".into(),
        },
        ActionCommand::Press {
            combo: "ctrl+f".into(),
        },
        ActionCommand::Type {
            text: "secret query".into(),
        },
        ActionCommand::Scroll {
            x: None,
            y: None,
            dx: 0,
            dy: -200,
        },
    ]);
    assert!(!lesson.is_failed());
    assert_eq!(
        lesson.draft().as_deref(),
        Some(
            r#"save workflow from-cmds ["open browser","find on page","type {{text}}","scroll down 200"]"#
        )
    );

    assert_eq!(
        OsWorkflowAction::from_action_command(&ActionCommand::Press {
            combo: "ctrl+t".into(),
        }),
        Some(OsWorkflowAction::Press {
            text: "primary+t".into(),
        })
    );
    assert_eq!(
        OsWorkflowAction::from_action_command(&ActionCommand::OpenUrl {
            url: "https://example.com".into(),
        }),
        None
    );
}

#[test]
fn transcript_cleaning_prefix_stripping_and_trailing_with_ellipsis_guard() {
    assert_eq!(
        without_command_prefix("Hey, Open Sky, can you please run workflow a"),
        "run workflow a"
    );
    assert_eq!(
        without_command_prefix("Hey SkyStrike, could you list workflows"),
        "list workflows"
    );
    assert_eq!(
        without_trailing_punctuation("hello world。！？."),
        "hello world"
    );

    // Literal period shortcut is preserved by `clean_transcript`.
    assert_eq!(clean_transcript("press ctrl+."), "press ctrl+.");
    // Trailing ellipsis after `with` is preserved so `with` is not merged into the workflow name.
    assert_eq!(
        clean_transcript("run workflow sample with..."),
        "run workflow sample with..."
    );
    // Normal trailing punctuation is stripped.
    assert_eq!(clean_transcript("List workflows!"), "List workflows");
}

#[test]
fn local_command_parser_shortcuts_aliases_multilingual_and_validator() {
    assert_eq!(resolve_os_app_name("Google Chrome"), "chrome");
    assert_eq!(resolve_os_app_name("Visual Studio Code"), "vscode");
    assert_eq!(resolve_os_app_name("File Explorer"), "files");
    assert_eq!(resolve_os_app_name("Safari.app"), "browser");

    assert_eq!(
        normalize_os_shortcut("Cmd + Shift + Esc"),
        "primary+shift+escape"
    );
    assert_eq!(normalize_os_shortcut("Ctrl + Return"), "ctrl+enter");
    assert_eq!(normalize_os_shortcut("Ctrl + + a"), "ctrl++a");

    // Multilingual phrasebook & CJK commands.
    assert_eq!(
        parse_local_command("打开Google Chrome。"),
        Some(OsWorkflowAction::Open {
            text: "chrome".into(),
        })
    );
    assert_eq!(
        parse_local_command("按下向右键"),
        Some(OsWorkflowAction::Press {
            text: "right".into(),
        })
    );
    assert_eq!(
        parse_local_command("向上滚动"),
        Some(OsWorkflowAction::Scroll {
            dy: -600,
            x: None,
            y: None,
        })
    );
    assert_eq!(
        parse_local_command("電卓を開く"),
        Some(OsWorkflowAction::Open {
            text: "calculator".into(),
        })
    );
    assert_eq!(
        parse_local_command("switch to tab 3"),
        Some(OsWorkflowAction::Press {
            text: "primary+3".into(),
        })
    );

    // Validator edge cases.
    assert_eq!(
        validate_os_actions(&[]),
        Err(OsWorkflowError::InvalidStepCount)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Type {
            text: String::new()
        }]),
        Err(OsWorkflowError::InvalidText)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Open {
            text: "not-a-known-app".into(),
        }]),
        Err(OsWorkflowError::UnsupportedApp)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Press {
            text: "ctrl++a".into(),
        }]),
        Err(OsWorkflowError::UnsupportedShortcut)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Scroll {
            dy: MAX_SCROLL_DELTA + 1,
            x: None,
            y: None,
        }]),
        Err(OsWorkflowError::InvalidScrollAmount)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Record { seconds: 16 }]),
        Err(OsWorkflowError::InvalidRecordDuration)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::Click {
            x: Some(500),
            y: None,
        }]),
        Err(OsWorkflowError::InvalidPosition)
    );
    assert_eq!(
        validate_os_actions(&[OsWorkflowAction::CopyRegion {
            x: 900,
            y: 900,
            w: 200,
            h: 50,
        }]),
        Err(OsWorkflowError::InvalidRegion)
    );
}

#[test]
fn control_map_role_normalization_secret_redaction_listitem_preference_and_uia_bridge() {
    assert_eq!(canonical_control_role("SplitButton"), Some("button"));
    assert_eq!(canonical_control_role("Hyperlink"), Some("link"));
    assert_eq!(canonical_control_role("TabItem"), Some("tab"));
    assert_eq!(canonical_control_role("RadioButton"), Some("radio"));
    assert_eq!(canonical_control_role("ToggleSwitch"), Some("switch"));
    assert_eq!(canonical_control_role("Document"), None);

    for secret in [
        "sk-live-123456",
        "ghp_abcdef123456",
        "xoxb-secret-token",
        "Bearer eyJhbGci",
        "user@example.com",
        "https://internal.corp",
        "Enter password",
        "OTP 123 456",
        "Spoof\u{202E}Save",
    ] {
        assert_eq!(clean_control_name(secret), "", "{secret}");
    }
    assert_eq!(clean_control_name("  Save   Draft  "), "Save Draft");

    // Concrete button inside an enclosing `listitem` wins both `hit_control` and `find_label`.
    let row = MappedControl {
        name: "Export".into(),
        role: "listitem".into(),
        left: 0.0,
        top: 0.0,
        w: 200.0,
        h: 60.0,
        x: 100,
        y: 30,
        window: "main".into(),
        control_id: "row-1".into(),
        state: None,
    };
    let btn = MappedControl {
        name: "Export".into(),
        role: "button".into(),
        left: 80.0,
        top: 10.0,
        w: 40.0,
        h: 40.0,
        x: 100,
        y: 30,
        window: "main".into(),
        control_id: "btn-1".into(),
        state: None,
    };
    let items = [row, btn];
    assert_eq!(
        hit_control(&items, 100.0, 30.0).unwrap().control_id,
        "btn-1"
    );
    assert_eq!(find_label(&items, "Export").unwrap().control_id, "btn-1");
    assert_eq!(
        find_label_with_button(&items, "Export button", Some("Export"))
            .unwrap()
            .control_id,
        "btn-1"
    );

    // Unnamed snapshot caps at `MAX_UNNAMED_SNAPSHOT_CONTROLS` (128).
    let many_raw: Vec<RawControl> = (0..150)
        .map(|i| RawControl {
            id: i.to_string(),
            name: format!("Btn {i}"),
            role: "button".into(),
            state: None,
            x: f64::from((i % 20) * 40),
            y: f64::from((i / 20) * 40),
            width: 30.0,
            height: 30.0,
        })
        .collect();
    let bounds = ControlBounds {
        x: 0.0,
        y: 0.0,
        width: 1000.0,
        height: 1000.0,
    };
    let snap = ControlSnapshot {
        window: "main".into(),
        controls: many_raw,
        truncated: false,
    };
    assert_eq!(
        build_control_map(&snap, bounds, false).len(),
        MAX_UNNAMED_SNAPSHOT_CONTROLS
    );

    // UIA bridge skips disabled/password/empty-runtime-id elements and redacts secrets.
    let win = WindowIdentity {
        hwnd: 0x2000,
        pid: 777,
        creation_time_100ns: 12345,
    };
    let uia = vec![
        UiElement {
            runtime_id: vec![1, 1],
            name: "Auto-Save".into(),
            control_type: "CheckBox".into(),
            bounds: [10, 10, 110, 50],
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: Some(true),
            is_expanded: None,
        },
        UiElement {
            runtime_id: vec![1, 2],
            name: "Secret".into(),
            control_type: "Button".into(),
            bounds: [120, 10, 220, 50],
            is_enabled: true,
            is_password: true,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
        UiElement {
            runtime_id: vec![1, 3],
            name: "Disabled".into(),
            control_type: "Button".into(),
            bounds: [240, 10, 340, 50],
            is_enabled: false,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        },
    ];
    assert!(OsUiCondition::Checked.satisfied_by_uia(&uia[0]));
    assert!(!OsUiCondition::Unchecked.satisfied_by_uia(&uia[0]));
    let uia_snap = control_snapshot_from_uia(win, &uia, false);
    assert_eq!(uia_snap.window, "hwnd:8192:pid:777:t:12345");
    assert_eq!(uia_snap.controls.len(), 1);
    let mapped = build_control_map(&uia_snap, bounds, true);
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].name, "Auto-Save");
    assert!(OsUiCondition::Checked.satisfied_by(&mapped[0]));
}

#[test]
fn stored_workflow_v1_v2_store_persistence_binding_and_timeout() {
    let tmp = TempDirGuard::new("store-and-timeout");

    // V1 keeps "Selected photos" literal; V2 parses `selected` as a state condition.
    let v1 = StoredWorkflow::V1(vec!["expect Selected photos".into()]);
    let c1 = v1.compile().unwrap();
    assert!(!c1.uses_states);
    assert_eq!(
        c1.steps,
        vec![CompiledOsStep::Expect {
            text: "Selected photos".into(),
            field: None,
            condition: None,
        }]
    );

    let v2 = StoredWorkflow::V2 {
        steps: vec!["expect selected photos".into()],
    };
    let c2 = v2.compile().unwrap();
    assert!(c2.uses_states);
    assert_eq!(
        c2.steps,
        vec![CompiledOsStep::Expect {
            text: "photos".into(),
            field: None,
            condition: Some(OsUiCondition::Selected),
        }]
    );

    // Direct `compile_os_workflow`, `bind_os_workflow`, `bind_os_workflow_map`, and `OsWorkflowStore`.
    let compiled = compile_os_workflow(&["new tab".into(), "type {{q}}".into()], true).unwrap();
    assert_eq!(compiled.fields, vec!["q".to_string()]);
    let bound = bind_os_workflow(&compiled, None, Some("rust")).unwrap();
    assert_eq!(
        bound,
        vec![
            BoundOsStep::Action(OsWorkflowAction::Press {
                text: "primary+t".into(),
            }),
            BoundOsStep::Action(OsWorkflowAction::Type {
                text: "rust".into(),
            }),
        ]
    );
    let mut map = HashMap::new();
    map.insert("q".into(), "cargo".into());
    let bound_map = bind_os_workflow_map(&compiled, &map).unwrap();
    assert_eq!(
        bound_map[1],
        BoundOsStep::Action(OsWorkflowAction::Type {
            text: "cargo".into(),
        })
    );

    let mut store = OsWorkflowStore::default();
    store
        .insert_compiled("zeta".into(), vec!["new tab".into()], false)
        .unwrap();
    store
        .insert_compiled("alpha".into(), vec!["expect checked Box".into()], true)
        .unwrap();
    assert_eq!(store.sorted_names(), vec!["alpha", "zeta"]);
    assert!(store.contains("alpha"));
    store.save_to_dir(&tmp.path).unwrap();

    let reloaded = OsWorkflowStore::load_from_dir(&tmp.path).unwrap();
    assert_eq!(reloaded.sorted_names(), vec!["alpha", "zeta"]);
    assert!(reloaded.compile_entry("alpha").unwrap().uses_states);
    assert!(!reloaded.compile_entry("zeta").unwrap().uses_states);

    // Custom localization formatter & delete extra-args rejection.
    let mut guard = MockGuard::default();
    let opts = WorkflowOptions::new(&tmp.path);
    let custom_msg = execute_workflow_command_with_tr(
        r#"save workflow custom ["new tab"]"#,
        &opts,
        &mut guard,
        |_g, _act| Ok(()),
        |title| format!("Stored({title})"),
    )
    .unwrap();
    assert_eq!(custom_msg, "Stored(custom)");

    assert_eq!(
        execute_workflow_command(
            "delete workflow custom with extra",
            &opts,
            &mut guard,
            |_g, _act| Ok(()),
        ),
        Err(OsWorkflowError::DeleteTakesOnlyName)
    );

    // `wait for` times out deterministically via virtual clock without real sleeping.
    let timeout_steps = vec![BoundOsStep::WaitFor {
        text: "NeverAppears".into(),
        condition: None,
    }];
    let mut timeout_guard = MockGuard::default();
    assert_eq!(
        replay_os_workflow(&timeout_steps, &mut timeout_guard, |_g, _act| Ok(())),
        Err(OsWorkflowError::ExpectedOneMatchingControl)
    );
    assert!(timeout_guard.clock_ms >= WAIT_FOR_TIMEOUT_MS);

    // Atomic file save helper smoke check.
    let extra_file = tmp.path.join("nested").join("atomic.json");
    save_workflow_file(&extra_file, b"{}").unwrap();
    assert_eq!(fs::read_to_string(&extra_file).unwrap(), "{}");
    assert!(OsWorkflowStore::from_json_str("[]").is_err());
    assert!(
        OsWorkflowStore::from_json_str("{}")
            .unwrap()
            .sorted_names()
            .is_empty()
    );
}
