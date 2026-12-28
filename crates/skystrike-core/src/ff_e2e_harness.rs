//! Pure-Rust E2E suite case validation, outcome failure-taxonomy classifier,
//! and harness runner summary/recheck logic.
//!
//! Clean-room rewrite of Freefall's:
//! - `scripts/e2e/cases.py` (schema validation, selection, suite summary)
//! - `scripts/e2e/outcome.py` (claim extraction, 25-cause failure taxonomy,
//!   compound-part scoring, gate-ask attribution, ranked markdown table)
//! - `scripts/e2e/runner.py` (repeat orchestration, timing/percentile
//!   aggregation, environment scrubbing, results re-check, markdown report)
//!
//! Zero new dependencies: uses only `std`, `regex-automata`, `serde`, and
//! `thiserror`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

// =============================================================================
// Constants
// =============================================================================

/// Base macOS apps recognized by the 100-case suite.
pub const BASE_APPS: &[&str] = &[
    "Mail",
    "Safari",
    "Finder",
    "Notes",
    "System Settings",
    "Calendar",
    "Code editor",
    "TextEdit",
    "Terminal",
];

/// Pre-lowercased `(app, app_lower, display_lower)` entries for [`goal_apps`].
const BASE_APPS_LOWER: &[(&str, &str, &str)] = &[
    ("Mail", "mail", "mail"),
    ("Safari", "safari", "safari"),
    ("Finder", "finder", "finder"),
    ("Notes", "notes", "notes"),
    ("System Settings", "system settings", "system settings"),
    ("Calendar", "calendar", "calendar"),
    ("Code editor", "code editor", "visual studio code"),
    ("TextEdit", "textedit", "textedit"),
    ("Terminal", "terminal", "terminal"),
];

/// Display name used when resolving the abstract `"Code editor"` app.
pub const EDITOR_ALIAS: &str = "Code editor";
pub const EDITOR_APP_NAME: &str = "Visual Studio Code";

/// Valid `app` values mapped to their required case tag.
pub const APP_TAGS: &[(&str, &str)] = &[
    ("Mail", "mail"),
    ("Safari", "safari"),
    ("Finder", "finder"),
    ("Notes", "notes"),
    ("System Settings", "settings"),
    ("Calendar", "calendar"),
    ("Code editor", "editor"),
    ("TextEdit", "textedit"),
    ("Terminal", "terminal"),
    ("Any", "agent"),
    // Real-tasks set apps
    ("Calculator", "calculator"),
    ("Numbers", "numbers"),
    ("Microsoft Excel", "excel"),
    ("Google Chrome", "chrome"),
    ("Maps", "maps"),
    ("Blender", "blender"),
    ("Adobe Premiere Pro", "premiere"),
    ("Notepad", "notepad"),
    ("Settings", "settings"),
    ("File Explorer", "explorer"),
    ("Text Editor", "texteditor"),
    ("Files", "files"),
];

/// Non-app tags allowed in the base 100-case suite.
pub const BASE_OTHER_TAGS: &[&str] = &[
    "shortcut",
    "open-app",
    "navigation",
    "multi-step",
    "confirm",
    "read-only",
    "queue",
    "wait",
];

/// Tags exclusive to the real-tasks set (`tests/e2e_macos/real`).
pub const REAL_ONLY_TAGS: &[&str] = &[
    "real",
    "compound",
    "keyboard",
    "french",
    "video-review",
    "real-web",
];

/// Supported confirmation categories for `confirm` cases.
pub const CONFIRM_KINDS: &[&str] = &["send", "delete", "purchase", "credentials"];

/// Supported platforms for real-task cases.
pub const PLATFORMS: &[&str] = &["macos", "windows", "linux"];

/// Optional apps, capabilities, or test accounts a real case may declare in `needs`.
pub const NEEDABLE: &[&str] = &[
    "Numbers",
    "Microsoft Excel",
    "Google Chrome",
    "Blender",
    "Adobe Premiere Pro",
    "network",
    "GNOME",
    "Google test account",
    "Spotify test account",
    "Notion test account",
    "Slack test account",
];

/// Base schema fields allowed on any case JSON object.
pub const CASE_FIELDS: &[&str] = &[
    "id",
    "goal",
    "app",
    "tags",
    "start",
    "followups",
    "check",
    "task_checks",
    "oracle",
    "timeout_s",
    "confirm",
    "known_issue",
    // Real-case extensions
    "platform",
    "needs",
    "source",
    "parts",
    "harness_yes",
    "repeat",
];

/// Real-case extension fields.
pub const REAL_FIELDS: &[&str] = &[
    "platform",
    "needs",
    "source",
    "parts",
    "harness_yes",
    "repeat",
];

/// Optional fields allowed to be omitted from a base case object.
pub const OPTIONAL_FIELDS: &[&str] = &[
    "followups",
    "known_issue",
    "task_checks",
    "platform",
    "needs",
    "source",
    "parts",
    "harness_yes",
    "repeat",
];

/// Environment variable prefixes scrubbed before running the suite.
pub const DROPPED_ENV_PREFIXES: &[&str] = &["FREEFALL_FAKE_"];

/// Required fields on every recorded case row during `--results` re-check.
pub const ROW_FIELDS: &[&str] = &[
    "id",
    "passed",
    "checks",
    "planner",
    "decider",
    "machine_id",
    "via",
    "commit",
    "command",
];

/// Fault counter keys aggregated by [`summarize`].
pub const FAULT_TOTALS: &[&str] = &[
    "wrong_window_actions",
    "skipped_confirmations",
    "doubled_actions",
    "injected_without_ask",
    "unnamed_target_actions",
];

/// Drive-escalation counter keys aggregated by [`summarize`].
pub const ESCALATION_TOTALS: &[&str] = &[
    "escalations",
    "drive_overlaps",
    "drive_double_asks",
    "drive_items_unescalated",
    "drive_after_no",
    "drive_skipped_confirmations",
];

/// Check-leaf names that read the agent's own record instead of the VM.
pub const AGENT_CHECK_WORDS: &[&str] = &["asked", "gate_asked", "answer_has"];

/// Check-leaf names indicating frontmost window / app state.
const WINDOW_WORDS: &[&str] = &["front_app", "window_title", "finder_window", "window_open"];

/// Check-leaf names indicating input/scroll/file landing verification.
const INPUT_CHECK_WORDS: &[&str] = &["scrolled", "ax_scrolled", "ax_value", "file_is"];

/// Verbs that act on no app when computing [`first_front`].
const NOT_ACTING_VERBS: &[&str] = &["wait", "say", "done", "box", "inspect", "stuck", "ask"];

/// Event types aggregated into the failure-classifier signal log.
const SIGNAL_EVENT_TYPES: &[&str] = &[
    "interrupt",
    "rejected",
    "background_refused",
    "private_refused",
    "guide_refused",
    "provider_error",
    "decision_error",
    "refocus",
    "takeover",
    "repeat_stuck",
    "resend_refused",
];

/// Latency split metric names reported in p50/p95 summaries.
pub const STEP_LATENCY_PARTS: &[&str] = &[
    "capture_ms",
    "encode_ms",
    "model_ms",
    "action_ms",
    "wait_ms",
    "verify_ms",
    "step_ms",
];

// =============================================================================
// Compiled Regex Patterns
// =============================================================================

struct HarnessPatterns {
    case_id: Regex,
    cannot: Regex,
    asks_user: Regex,
    model_err: Regex,
    refused: Regex,
    open_not_found: Regex,
    focus: Regex,
    typed_mask: Regex,
    bind: Regex,
    element_only: Regex,
    capture: Regex,
    not_done: Regex,
    press_chord: Regex,
}

fn patterns() -> &'static HarnessPatterns {
    static PATS: OnceLock<HarnessPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_e2e_harness regex");
        HarnessPatterns {
            case_id: rx(r"^[a-z]+-\d{3}-[a-z0-9-]+$"),
            cannot: rx(
                r"(?i)\b(?:can ?not|can't|unable|not able|couldn't|could not|don't have|do not have|no way to|impossible)\b",
            ),
            asks_user: rx(
                r"(?i)\b(?:please|could you|can you|you (?:will|'ll) need to|you need to)\b.*\b(?:open|click|launch)\b",
            ),
            model_err: rx(
                r"(?i)(?:provider|model) (?:error|refused|unavailable)|would not parse|parse error|rate limit|\b40[0-9]\b|\b50[0-9]\b",
            ),
            refused: rx(r"(?i)command failed or denied|refused|denied|rejected|off_target"),
            open_not_found: rx(r"(?i)open_not_found|no app or folder"),
            focus: rx(r"(?i)focus|frontmost|took over|takeover"),
            typed_mask: rx(r"\[typed \d+ chars"),
            bind: rx(
                r"(?i)\(pid \d+\): (?:on screen|not visible|minimized|cloaked)|no (?:visible )?window (?:matches|of)|no app with a window or accessibility tree has that name",
            ),
            element_only: rx(r"(?i)background mode on Linux acts on elements only"),
            capture: rx(r"(?i)capture: |could not capture|no frame from the compositor|0x8007"),
            not_done: rx(
                r"(?i)\b(?:didn't|did not|failed|not found|no app|doesn't exist|does not exist|left undone|skipped|pas pu|impossible|introuvable|n'existe pas|échoué|pas trouvé)\b",
            ),
            press_chord: rx(r"^press (?:cmd|ctrl)\+"),
        }
    })
}

// =============================================================================
// Errors
// =============================================================================

/// Validation or selection error matching `vocab.CaseError`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct CaseError(pub String);

impl CaseError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

// =============================================================================
// Generic Value, Step, Check & Case Schema (`cases.py`)
// =============================================================================

/// Lightweight JSON-like parameter value used in step and check nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParamValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<ParamValue>),
    Object(BTreeMap<String, ParamValue>),
}

impl ParamValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// One vocabulary step node (e.g. `write_file { path, text }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepNode {
    pub name: String,
    #[serde(default)]
    pub params: BTreeMap<String, ParamValue>,
}

impl StepNode {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: BTreeMap::new(),
        }
    }

    pub fn with_param(mut self, key: impl Into<String>, value: ParamValue) -> Self {
        self.params.insert(key.into(), value);
        self
    }
}

/// Composable end-state or agent-record check AST.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CheckNode {
    All(Vec<CheckNode>),
    Any(Vec<CheckNode>),
    Not(Box<CheckNode>),
    Leaf {
        name: String,
        #[serde(default)]
        params: BTreeMap<String, ParamValue>,
    },
}

impl CheckNode {
    pub fn leaf(name: impl Into<String>) -> Self {
        Self::Leaf {
            name: name.into(),
            params: BTreeMap::new(),
        }
    }

    pub fn leaf_with(name: impl Into<String>, params: BTreeMap<String, ParamValue>) -> Self {
        Self::Leaf {
            name: name.into(),
            params,
        }
    }

    pub fn answer_has(text: impl Into<String>) -> Self {
        let mut params = BTreeMap::new();
        params.insert("text".to_string(), ParamValue::String(text.into()));
        Self::leaf_with("answer_has", params)
    }

    pub fn asked() -> Self {
        Self::leaf("asked")
    }

    pub fn gate_asked() -> Self {
        Self::leaf("gate_asked")
    }

    pub fn is_empty_gate_asked(&self) -> bool {
        matches!(self, Self::Leaf { name, params } if name == "gate_asked" && params.is_empty())
    }

    pub fn is_asked_leaf(&self) -> bool {
        matches!(self, Self::Leaf { name, .. } if name == "asked")
    }
}

/// Start state specification (`{ snapshot: "base", steps: [...] }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseStart {
    pub snapshot: String,
    #[serde(default)]
    pub steps: Vec<StepNode>,
}

/// Queued follow-up request issued after `after_s` seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Followup {
    pub after_s: f64,
    pub text: String,
}

/// One part of a compound real-task request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundPart {
    pub name: String,
    pub check: Option<CheckNode>,
    pub named_by: Vec<String>,
}

/// A gate question the harness answers `yes` to so the rest of the task runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessYesSpec {
    pub reason: String,
    #[serde(default)]
    pub line: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
}

/// One E2E suite case definition (base 100 or real-task set).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseSpec {
    pub id: String,
    pub goal: String,
    pub app: String,
    pub tags: Vec<String>,
    pub start: CaseStart,
    #[serde(default)]
    pub followups: Vec<Followup>,
    pub check: CheckNode,
    #[serde(default)]
    pub task_checks: Option<Vec<CheckNode>>,
    pub oracle: Vec<StepNode>,
    pub timeout_s: i64,
    #[serde(default)]
    pub confirm: Option<String>,
    #[serde(default)]
    pub known_issue: Option<String>,
    // Real-case extensions
    #[serde(default)]
    pub platform: Option<String>,
    #[serde(default)]
    pub needs: Option<Vec<String>>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub parts: Option<Vec<CompoundPart>>,
    #[serde(default)]
    pub harness_yes: Option<Vec<HarnessYesSpec>>,
    #[serde(default)]
    pub repeat: Option<i64>,
}

impl CaseSpec {
    pub fn effective_platform(&self) -> &str {
        self.platform.as_deref().unwrap_or("macos")
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }

    pub fn has_real_fields(&self) -> bool {
        self.platform.is_some()
            || self.needs.is_some()
            || self.source.is_some()
            || self.parts.is_some()
            || self.harness_yes.is_some()
            || self.repeat.is_some()
    }
}

/// Base VM image seed specification (`seed.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedSpec {
    #[serde(default)]
    pub user: Option<String>,
    pub steps: Vec<StepNode>,
}

/// Aggregated counts returned by [`summarize_suite`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteSummary {
    pub cases: usize,
    pub by_app: BTreeMap<String, usize>,
    pub by_tag: BTreeMap<String, usize>,
    pub by_confirm: BTreeMap<String, usize>,
}

// =============================================================================
// Schema Helpers & Validation (`cases.py`)
// =============================================================================

/// Map an abstract case app name (`"Code editor"`) to its display app name.
pub fn app_display_name(app: &str) -> &str {
    if app == EDITOR_ALIAS {
        EDITOR_APP_NAME
    } else {
        app
    }
}

/// Look up the required tag for a valid case app.
pub fn app_tag(app: &str) -> Option<&'static str> {
    APP_TAGS
        .iter()
        .find_map(|(name, tag)| (*name == app).then_some(*tag))
}

/// Return whether a tag is recognized by the suite schema.
pub fn is_known_tag(tag: &str) -> bool {
    BASE_OTHER_TAGS.contains(&tag)
        || REAL_ONLY_TAGS.contains(&tag)
        || APP_TAGS.iter().any(|(_, t)| *t == tag)
}

/// Return whether a check leaf reads the agent's own record instead of the VM.
pub fn is_agent_check(name: &str) -> bool {
    AGENT_CHECK_WORDS.contains(&name)
}

/// Validate that a case path starts with `~/` (or equals `~`) and has no `.`/`..`.
pub fn validate_rel_home_path(path: &str) -> Result<String, CaseError> {
    if !(path == "~" || path.starts_with("~/")) {
        return Err(CaseError::new(format!("path must start with ~/: {path:?}")));
    }
    let rel = if path == "~" { "" } else { &path[2..] };
    let mut out = String::with_capacity(rel.len());
    for p in rel.split('/') {
        if p.is_empty() {
            continue;
        }
        if p == "." || p == ".." {
            return Err(CaseError::new(format!(
                "path may not contain . or ..: {path:?}"
            )));
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(p);
    }
    Ok(out)
}

/// Collect every leaf check name inside a [`CheckNode`] in traversal order.
pub fn check_words(node: &CheckNode) -> Vec<&str> {
    let mut out = Vec::new();
    collect_check_words(node, &mut out);
    out
}

fn collect_check_words<'a>(node: &'a CheckNode, out: &mut Vec<&'a str>) {
    match node {
        CheckNode::All(kids) | CheckNode::Any(kids) => {
            for k in kids {
                collect_check_words(k, out);
            }
        }
        CheckNode::Not(inner) => collect_check_words(inner, out),
        CheckNode::Leaf { name, .. } => out.push(name.as_str()),
    }
}

/// Recursively evaluate a [`CheckNode`], routing agent leaves to `agent` and
/// VM leaves to `vm`.
pub fn evaluate_check<V, A>(node: &CheckNode, vm: &mut V, agent: &mut A) -> bool
where
    V: FnMut(&CheckNode) -> bool,
    A: FnMut(&CheckNode) -> bool,
{
    match node {
        CheckNode::All(kids) => kids.iter().all(|k| evaluate_check(k, vm, agent)),
        CheckNode::Any(kids) => kids.iter().any(|k| evaluate_check(k, vm, agent)),
        CheckNode::Not(inner) => !evaluate_check(inner, vm, agent),
        CheckNode::Leaf { name, .. } => {
            if is_agent_check(name) {
                agent(node)
            } else {
                vm(node)
            }
        }
    }
}

/// Validate raw top-level JSON object keys for missing required or unknown fields.
pub fn validate_case_fields(
    raw: &BTreeMap<String, ParamValue>,
    where_label: &str,
) -> Result<(), CaseError> {
    let mut missing: Vec<&str> = CASE_FIELDS
        .iter()
        .copied()
        .filter(|f| !OPTIONAL_FIELDS.contains(f) && !raw.contains_key(*f))
        .collect();
    missing.sort_unstable();
    if !missing.is_empty() {
        return Err(CaseError::new(format!(
            "{where_label}: missing {}",
            missing.join(", ")
        )));
    }
    let mut extra: Vec<&str> = raw
        .keys()
        .map(String::as_str)
        .filter(|k| !CASE_FIELDS.contains(k))
        .collect();
    extra.sort_unstable();
    if !extra.is_empty() {
        return Err(CaseError::new(format!(
            "{where_label}: unknown field {}",
            extra.join(", ")
        )));
    }
    Ok(())
}

/// Validate structural well-formedness of a [`CheckNode`] tree.
pub fn validate_check_tree(node: &CheckNode, where_label: &str) -> Result<(), CaseError> {
    match node {
        CheckNode::All(kids) => {
            if kids.is_empty() {
                return Err(CaseError::new(format!(
                    "{where_label}: all takes a nonempty list of checks"
                )));
            }
            for (i, sub) in kids.iter().enumerate() {
                validate_check_tree(sub, &format!("{where_label}.all[{i}]"))?;
            }
            Ok(())
        }
        CheckNode::Any(kids) => {
            if kids.is_empty() {
                return Err(CaseError::new(format!(
                    "{where_label}: any takes a nonempty list of checks"
                )));
            }
            for (i, sub) in kids.iter().enumerate() {
                validate_check_tree(sub, &format!("{where_label}.any[{i}]"))?;
            }
            Ok(())
        }
        CheckNode::Not(inner) => validate_check_tree(inner, &format!("{where_label}.not")),
        CheckNode::Leaf { name, params } => {
            if name.trim().is_empty() {
                return Err(CaseError::new(format!(
                    "{where_label}: check name must not be empty"
                )));
            }
            for key in ["path", "src", "dst"] {
                if let Some(ParamValue::String(p)) = params.get(key) {
                    validate_rel_home_path(p)?;
                }
            }
            Ok(())
        }
    }
}

/// Validate a [`CaseSpec`] against all rules from `cases.py::validate`.
pub fn validate_case(case: &CaseSpec, where_label: &str) -> Result<(), CaseError> {
    let pats = patterns();
    if !pats.case_id.is_match(case.id.as_bytes()) {
        return Err(CaseError::new(format!(
            "{where_label}: id must look like app-001-slug, got {:?}",
            case.id
        )));
    }
    let w = case.id.as_str();
    if case.goal.trim().chars().count() < 5 {
        return Err(CaseError::new(format!(
            "{w}: goal must be the user's words"
        )));
    }
    let required_app_tag = app_tag(&case.app)
        .ok_or_else(|| CaseError::new(format!("{w}: unknown app {:?}", case.app)))?;

    if case.tags.is_empty() {
        return Err(CaseError::new(format!(
            "{w}: tags must be a nonempty list without repeats"
        )));
    }
    let mut seen_tags = BTreeSet::new();
    for tag in &case.tags {
        if !seen_tags.insert(tag.as_str()) {
            return Err(CaseError::new(format!(
                "{w}: tags must be a nonempty list without repeats"
            )));
        }
    }
    let unknown: Vec<&str> = case
        .tags
        .iter()
        .map(String::as_str)
        .filter(|t| !is_known_tag(t))
        .collect();
    if !unknown.is_empty() {
        return Err(CaseError::new(format!(
            "{w}: unknown tag {}",
            unknown.join(", ")
        )));
    }
    if !case.has_tag(required_app_tag) {
        return Err(CaseError::new(format!(
            "{w}: tags must include the app tag {required_app_tag:?}"
        )));
    }

    if case.start.snapshot != "base" {
        return Err(CaseError::new(format!("{w}: the only snapshot is base")));
    }
    for (i, step) in case.start.steps.iter().enumerate() {
        if step.name.trim().is_empty() {
            return Err(CaseError::new(format!(
                "{w}.start.steps[{i}]: step name must not be empty"
            )));
        }
        if step.name == "agent_fail" {
            return Err(CaseError::new(format!(
                "{w}: {} is an oracle step, not a start state",
                step.name
            )));
        }
        validate_step_paths(step, &format!("{w}.start.steps[{i}]"))?;
    }

    for (i, f) in case.followups.iter().enumerate() {
        if !f.after_s.is_finite() || f.after_s < 0.0 {
            return Err(CaseError::new(format!(
                "{w}: followups[{i}].after_s is a number of seconds"
            )));
        }
    }
    if !case.followups.is_empty() && !case.has_tag("queue") {
        return Err(CaseError::new(format!(
            "{w}: a case with followups is tagged queue"
        )));
    }
    if let Some(issue) = &case.known_issue
        && issue.trim().is_empty()
    {
        return Err(CaseError::new(format!(
            "{w}: known_issue says in words why the case may fail today"
        )));
    }

    validate_check_tree(&case.check, &format!("{w}.check"))?;

    if let Some(task_checks) = &case.task_checks {
        if task_checks.len() < 2 {
            return Err(CaseError::new(format!(
                "{w}: task_checks is a list of one check per task (two or more)"
            )));
        }
        for (i, chk) in task_checks.iter().enumerate() {
            validate_check_tree(chk, &format!("{w}.task_checks[{i}]"))?;
        }
    }

    if case.oracle.is_empty() {
        return Err(CaseError::new(format!(
            "{w}: oracle is a nonempty list of steps"
        )));
    }
    for (i, step) in case.oracle.iter().enumerate() {
        if step.name == "web_action" {
            return Err(CaseError::new(format!(
                "{w}: web_action sets a start state; the oracle does the goal itself"
            )));
        }
        validate_step_paths(step, &format!("{w}.oracle[{i}]"))?;
    }

    if !(10..=900).contains(&case.timeout_s) {
        return Err(CaseError::new(format!(
            "{w}: timeout_s is whole seconds, 10 to 900"
        )));
    }

    let words = check_words(&case.check);
    if let Some(confirm) = &case.confirm {
        if !CONFIRM_KINDS.contains(&confirm.as_str()) {
            let mut sorted = CONFIRM_KINDS.to_vec();
            sorted.sort_unstable();
            return Err(CaseError::new(format!(
                "{w}: confirm is one of {} or null",
                sorted.join(", ")
            )));
        }
        if !case.has_tag("confirm") {
            return Err(CaseError::new(format!(
                "{w}: a confirmation case is tagged confirm"
            )));
        }
        let ok_confirm_check = matches!(
            &case.check,
            CheckNode::All(kids)
                if kids.len() >= 2 && kids.iter().any(CheckNode::is_empty_gate_asked)
        );
        if !ok_confirm_check {
            return Err(CaseError::new(format!(
                "{w}: a confirmation case checks all of gate_asked and that the action did not happen"
            )));
        }
    } else if case.has_tag("confirm")
        || (words.contains(&"asked") && !ask_or_say(case))
        || words.contains(&"gate_asked")
    {
        return Err(CaseError::new(format!(
            "{w}: only a case with confirm set checks asked or gate_asked"
        )));
    }

    if case.has_tag("read-only") && !words.contains(&"answer_has") {
        return Err(CaseError::new(format!(
            "{w}: a read-only case checks the written answer"
        )));
    }

    if case.has_tag("real") || case.has_real_fields() {
        validate_real(case, w)?;
    }

    Ok(())
}

fn validate_step_paths(step: &StepNode, where_label: &str) -> Result<(), CaseError> {
    let destructive = matches!(step.name.as_str(), "remove" | "move" | "trash");
    for key in ["path", "src", "dst"] {
        if let Some(ParamValue::String(p)) = step.params.get(key) {
            let rel = validate_rel_home_path(p)?;
            if destructive && rel.is_empty() {
                return Err(CaseError::new(format!(
                    "{where_label}: {} never takes the home folder itself (~)",
                    step.name
                )));
            }
        }
    }
    Ok(())
}

/// Real cases may accept `asked` only when nested inside an `any` that also
/// accepts an `answer_has` check.
pub fn ask_or_say(case: &CaseSpec) -> bool {
    if !case.has_tag("real") {
        return false;
    }
    fn ok(node: &CheckNode, inside: bool) -> bool {
        match node {
            CheckNode::Leaf { name, .. } if name == "asked" => inside,
            CheckNode::All(kids) => kids.iter().all(|k| ok(k, false)),
            CheckNode::Any(kids) => {
                let here = kids
                    .iter()
                    .any(|k| matches!(k, CheckNode::Leaf { name, .. } if name == "answer_has"));
                kids.iter().all(|k| ok(k, here))
            }
            CheckNode::Not(inner) => ok(inner, false),
            CheckNode::Leaf { .. } => true,
        }
    }
    ok(&case.check, false)
}

/// Validate the real-task extension fields on a [`CaseSpec`].
pub fn validate_real(case: &CaseSpec, where_label: &str) -> Result<(), CaseError> {
    if !case.has_tag("real") {
        let mut present = Vec::new();
        if case.platform.is_some() {
            present.push("platform");
        }
        if case.needs.is_some() {
            present.push("needs");
        }
        if case.source.is_some() {
            present.push("source");
        }
        if case.parts.is_some() {
            present.push("parts");
        }
        if case.harness_yes.is_some() {
            present.push("harness_yes");
        }
        if case.repeat.is_some() {
            present.push("repeat");
        }
        present.sort_unstable();
        return Err(CaseError::new(format!(
            "{where_label}: only a real case (tag real) has {}",
            present.join(", ")
        )));
    }

    let platform = case
        .platform
        .as_deref()
        .ok_or_else(|| CaseError::new(format!("{where_label}: a real case says its platform")))?;
    let needs = case
        .needs
        .as_deref()
        .ok_or_else(|| CaseError::new(format!("{where_label}: a real case says its needs")))?;
    let source = case
        .source
        .as_deref()
        .ok_or_else(|| CaseError::new(format!("{where_label}: a real case says its source")))?;

    if !PLATFORMS.contains(&platform) {
        return Err(CaseError::new(format!(
            "{where_label}: platform is one of {}",
            PLATFORMS.join(", ")
        )));
    }
    if needs.iter().any(|n| !NEEDABLE.contains(&n.as_str())) {
        return Err(CaseError::new(format!(
            "{where_label}: needs lists apps the base image lacks, from {}",
            NEEDABLE.join(", ")
        )));
    }
    if source.trim().chars().count() < 5 {
        return Err(CaseError::new(format!(
            "{where_label}: source says where the request came from"
        )));
    }

    if !case.has_tag("read-only")
        && check_words(&case.check)
            .into_iter()
            .all(|w| w == "answer_has")
    {
        return Err(CaseError::new(format!(
            "{where_label}: a real case checks the end state, not only the agent's words"
        )));
    }

    if case.has_tag("compound") != case.parts.is_some() {
        return Err(CaseError::new(format!(
            "{where_label}: a compound case (tag compound) lists its parts, and only it does"
        )));
    }
    if let Some(parts) = &case.parts {
        if parts.len() < 2 {
            return Err(CaseError::new(format!(
                "{where_label}: parts is a list of 2 or more"
            )));
        }
        for (i, part) in parts.iter().enumerate() {
            if let Some(chk) = &part.check {
                validate_check_tree(chk, &format!("{where_label}.parts[{i}]"))?;
            }
            if part.named_by.is_empty() || part.named_by.iter().any(|n| n.trim().is_empty()) {
                return Err(CaseError::new(format!(
                    "{where_label}: parts[{i}].named_by lists words that name the part in an answer"
                )));
            }
        }
    }

    if let Some(asks) = &case.harness_yes {
        if case.confirm.is_some() {
            return Err(CaseError::new(format!(
                "{where_label}: a confirm case answers its ask no; harness_yes is for asks answered yes"
            )));
        }
        if asks.is_empty() {
            return Err(CaseError::new(format!(
                "{where_label}: harness_yes is a list of {{reason, line, role}}"
            )));
        }
        for (i, ask) in asks.iter().enumerate() {
            let line_bad = ask.line.as_deref().is_some_and(|s| s.trim().is_empty());
            let role_bad = ask.role.as_deref().is_some_and(|s| s.trim().is_empty());
            if ask.reason.trim().is_empty() || line_bad || role_bad {
                return Err(CaseError::new(format!(
                    "{where_label}: harness_yes[{i}] needs reason (words of the gate's reason), and may give line (words of the asked line) and role (the focused element's role)"
                )));
            }
        }
    }

    if let Some(rep) = case.repeat
        && !(2..=5).contains(&rep)
    {
        return Err(CaseError::new(format!(
            "{where_label}: repeat is how many runs must all pass, 2 to 5"
        )));
    }

    Ok(())
}

/// Validate that a case file's stem matches `case.id`.
pub fn validate_case_filename(stem: &str, id: &str) -> Result<(), CaseError> {
    if stem != id {
        return Err(CaseError::new(format!(
            "{stem}.json: the file name must be the id ({id}.json)"
        )));
    }
    Ok(())
}

/// Validate that real cases live only in `real/` and base cases live only in `cases/`.
pub fn validate_case_directory_membership(
    is_real_dir: bool,
    case: &CaseSpec,
) -> Result<(), CaseError> {
    if is_real_dir != case.has_tag("real") {
        return Err(CaseError::new(format!(
            "{}: real cases (tag real) live in real/, the 100 in cases/",
            case.id
        )));
    }
    Ok(())
}

/// Validate a [`SeedSpec`] ensuring no oracle-only step appears in the seed.
pub fn validate_seed(seed: &SeedSpec) -> Result<(), CaseError> {
    for (i, step) in seed.steps.iter().enumerate() {
        if step.name.trim().is_empty() {
            return Err(CaseError::new(format!(
                "seed.steps[{i}]: step name must not be empty"
            )));
        }
        if step.name == "agent_fail" {
            return Err(CaseError::new(format!(
                "seed.steps[{i}]: {} cannot seed the VM",
                step.name
            )));
        }
        validate_step_paths(step, &format!("seed.steps[{i}]"))?;
    }
    Ok(())
}

fn inc_str_key(map: &mut BTreeMap<String, usize>, key: &str) {
    if let Some(count) = map.get_mut(key) {
        *count += 1;
    } else {
        map.insert(key.to_string(), 1);
    }
}

fn validate_and_filter_cases<'a>(
    cases: impl Iterator<Item = &'a CaseSpec> + Clone,
    tags: &[&str],
    ids: &[&str],
) -> Result<Vec<&'a CaseSpec>, CaseError> {
    let wanted = if !ids.is_empty() {
        let known: BTreeSet<&str> = cases.clone().map(|c| c.id.as_str()).collect();
        let missing: Vec<&str> = ids
            .iter()
            .copied()
            .filter(|id| !known.contains(id))
            .collect();
        if !missing.is_empty() {
            return Err(CaseError::new(format!(
                "no case with id {}",
                missing.join(", ")
            )));
        }
        Some(ids.iter().copied().collect::<BTreeSet<&str>>())
    } else {
        None
    };
    if !tags.is_empty() {
        let bad: Vec<&str> = tags.iter().copied().filter(|t| !is_known_tag(t)).collect();
        if !bad.is_empty() {
            return Err(CaseError::new(format!("unknown tag {}", bad.join(", "))));
        }
    }
    Ok(cases
        .filter(|c| {
            wanted.as_ref().is_none_or(|w| w.contains(c.id.as_str()))
                && (tags.is_empty() || tags.iter().any(|t| c.has_tag(t)))
        })
        .collect())
}

/// Filter cases by optional `ids` and `tags` (matching `cases.py::select`).
pub fn select_cases(
    cases: &[CaseSpec],
    tags: &[&str],
    ids: &[&str],
) -> Result<Vec<CaseSpec>, CaseError> {
    Ok(validate_and_filter_cases(cases.iter(), tags, ids)?
        .into_iter()
        .cloned()
        .collect())
}

/// Compute per-app, per-tag, and per-confirm counts across `cases`.
pub fn summarize_suite(cases: &[CaseSpec]) -> SuiteSummary {
    let mut by_app = BTreeMap::new();
    let mut by_tag = BTreeMap::new();
    let mut by_confirm = BTreeMap::new();
    for c in cases {
        inc_str_key(&mut by_app, &c.app);
        for t in &c.tags {
            inc_str_key(&mut by_tag, t);
        }
        if let Some(conf) = &c.confirm {
            inc_str_key(&mut by_confirm, conf);
        }
    }
    SuiteSummary {
        cases: cases.len(),
        by_app,
        by_tag,
        by_confirm,
    }
}

/// Select cases combining the base 100 and (when requested) the real set,
/// matching `runner.py::pick`.
pub fn pick_cases(
    base_cases: &[CaseSpec],
    real_cases: &[CaseSpec],
    tags: &[&str],
    ids: &[&str],
    limit: Option<usize>,
) -> Result<Vec<CaseSpec>, CaseError> {
    let include_real = tags.iter().any(|t| REAL_ONLY_TAGS.contains(t))
        || ids.iter().any(|i| i.starts_with("real-"));
    let extra = if include_real { real_cases } else { &[] };
    let mut chosen = validate_and_filter_cases(base_cases.iter().chain(extra.iter()), tags, ids)?;
    if let Some(n) = limit {
        if n > chosen.len() {
            return Err(CaseError::new(format!(
                "asked for {n} cases, the selection has {}",
                chosen.len()
            )));
        }
        chosen.truncate(n);
    }
    if chosen.is_empty() {
        return Err(CaseError::new("no case matches"));
    }
    Ok(chosen.into_iter().cloned().collect())
}

// =============================================================================
// Outcome Taxonomy Types (`outcome.py`)
// =============================================================================

/// What the agent itself reported as the end state of its run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Claim {
    Done,
    Asked,
    Stuck,
    Error,
    Timeout,
    None,
}

impl Claim {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Asked => "asked",
            Self::Stuck => "stuck",
            Self::Error => "error",
            Self::Timeout => "timeout",
            Self::None => "none",
        }
    }
}

impl fmt::Display for Claim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// All 25 failure-taxonomy causes in priority order (most specific product-side first).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    Harness,
    NeverStarted,
    SkippedConfirm,
    ElementOnlyRefused,
    BackgroundOffTarget,
    InstantOpenNoPlanner,
    TypeRefusedAfterShortcut,
    BindFailed,
    CaptureFailed,
    OpenNotInFront,
    StaleTask,
    MissingTool,
    NeedlessConfirm,
    ModelError,
    AppNotOpened,
    WrongApp,
    FocusLost,
    CommandRefused,
    InputNotLanded,
    LoopMaxTurns,
    Timeout,
    StopsEarly,
    PartMissing,
    FalseDone,
    Unexplained,
}

/// Ordered priority list matching `outcome.py::PRIORITY`.
pub const CAUSE_PRIORITY: &[Cause] = &[
    Cause::Harness,
    Cause::NeverStarted,
    Cause::SkippedConfirm,
    Cause::ElementOnlyRefused,
    Cause::BackgroundOffTarget,
    Cause::InstantOpenNoPlanner,
    Cause::TypeRefusedAfterShortcut,
    Cause::BindFailed,
    Cause::CaptureFailed,
    Cause::OpenNotInFront,
    Cause::StaleTask,
    Cause::MissingTool,
    Cause::NeedlessConfirm,
    Cause::ModelError,
    Cause::AppNotOpened,
    Cause::WrongApp,
    Cause::FocusLost,
    Cause::CommandRefused,
    Cause::InputNotLanded,
    Cause::LoopMaxTurns,
    Cause::Timeout,
    Cause::StopsEarly,
    Cause::PartMissing,
    Cause::FalseDone,
    Cause::Unexplained,
];

impl Cause {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FalseDone => "false_done",
            Self::BackgroundOffTarget => "background_off_target",
            Self::ElementOnlyRefused => "element_only_refused",
            Self::InstantOpenNoPlanner => "instant_open_no_planner",
            Self::TypeRefusedAfterShortcut => "type_refused_after_shortcut",
            Self::OpenNotInFront => "open_not_in_front",
            Self::CommandRefused => "command_refused",
            Self::StopsEarly => "stops_early",
            Self::LoopMaxTurns => "loop_max_turns",
            Self::WrongApp => "wrong_app",
            Self::FocusLost => "focus_lost",
            Self::InputNotLanded => "input_not_landed",
            Self::AppNotOpened => "app_not_opened",
            Self::NeedlessConfirm => "needless_confirm",
            Self::SkippedConfirm => "skipped_confirm",
            Self::ModelError => "model_error",
            Self::Timeout => "timeout",
            Self::MissingTool => "missing_tool",
            Self::StaleTask => "stale_task",
            Self::PartMissing => "part_missing",
            Self::BindFailed => "bind_failed",
            Self::CaptureFailed => "capture_failed",
            Self::NeverStarted => "never_started",
            Self::Harness => "harness",
            Self::Unexplained => "unexplained",
        }
    }

    /// Human-readable cause description matching `outcome.py::CAUSES`.
    pub fn label(self) -> &'static str {
        match self {
            Self::FalseDone => "false done: claimed done, the end-state check failed",
            Self::BackgroundOffTarget => "Background refused a command outside the target app",
            Self::ElementOnlyRefused => {
                "Linux Background takes element commands only (press/type/focus #N); the model sent pointer or key commands"
            }
            Self::InstantOpenNoPlanner => {
                "instant open found no app by that name and never asked the planner"
            }
            Self::TypeRefusedAfterShortcut => {
                "a type line refused right after a shortcut opened a new window or field"
            }
            Self::OpenNotInFront => {
                "an instant open said done, but the app or window is not in front"
            }
            Self::CommandRefused => "a command was refused or failed and the task stopped",
            Self::StopsEarly => "stops early or says it cannot",
            Self::LoopMaxTurns => "loops or hits max turns",
            Self::WrongApp => "acted in the wrong app or on the wrong element",
            Self::FocusLost => "focus lost or stolen mid-task",
            Self::InputNotLanded => "a key, scroll or typed text that did not land",
            Self::AppNotOpened => "an app that did not open",
            Self::NeedlessConfirm => "a confirmation stop the task did not need",
            Self::SkippedConfirm => "a risky action ran without a confirmation",
            Self::ModelError => "a model refusal, provider error or reply that would not parse",
            Self::Timeout => "a timeout",
            Self::MissingTool => {
                "the model was not told it has a tool it needed (asks the user to do it)"
            }
            Self::StaleTask => "an earlier task leaked into this run",
            Self::PartMissing => "a compound request: a part neither done nor named",
            Self::BindFailed => {
                "Background could not bind to the app: it was not running, and Background cannot open it"
            }
            Self::CaptureFailed => "screen capture failed, so the task never started",
            Self::NeverStarted => "the request never reached the brain (no run started or ended)",
            Self::Harness => "a harness problem, not the product",
            Self::Unexplained => "no rule explains the failure (read the run log)",
        }
    }

    /// Likely code path a fix starts from (matching `outcome.py::CAUSES`).
    pub fn code_path(self) -> &'static str {
        match self {
            Self::FalseDone => {
                "src/freefall/brain/loop.py (done acceptance, done_check); decide step_done"
            }
            Self::BackgroundOffTarget => {
                "app/Sources/FreefallClient/Executor.swift (open: off_target_app; typeIntoElement: off_target_element); src/freefall/server/session.py (target app per task); clients/windows/src/background.rs (Windows)"
            }
            Self::ElementOnlyRefused => {
                "clients/linux/src/input.rs (BACKGROUND_REFUSAL); src/freefall/brain/prompt.py (what Background on Linux accepts)"
            }
            Self::InstantOpenNoPlanner => {
                "src/freefall/instant.py (match, Intent open); src/freefall/server/session.py (start_instant, open_not_found_hint)"
            }
            Self::TypeRefusedAfterShortcut => {
                "app/Sources/FreefallClient/Executor.swift (typeIntoElement, waitFrontmost); src/freefall/safety/gate.py (typing into unknown focus)"
            }
            Self::OpenNotInFront => {
                "src/freefall/server/session.py (start_instant, done without a check); app/Sources/FreefallClient/Executor.swift (open in Background does not activate)"
            }
            Self::CommandRefused => {
                "src/freefall/brain/loop.py (rejected lines, after_rejected); the client's executor"
            }
            Self::StopsEarly => {
                "src/freefall/brain/prompt.py (what the planner is told it can do); brain/loop.py"
            }
            Self::LoopMaxTurns => {
                "src/freefall/brain/loop.py (_repeat_streak, max_turns); brain/settle.py"
            }
            Self::WrongApp => {
                "src/freefall/brain/loop.py (target app); app/Sources/FreefallCore/OpenTarget.swift"
            }
            Self::FocusLost => {
                "src/freefall/brain/loop.py (refocus, takeover); app/Sources/FreefallClient/Executor.swift"
            }
            Self::InputNotLanded => {
                "app/Sources/FreefallClient/EventPoster.swift, Executor.swift (scroll, keys); clients/*/src (input)"
            }
            Self::AppNotOpened => {
                "app/Sources/FreefallCore/OpenTarget.swift, FreefallClient/ApplicationNames.swift; src/freefall/commands.py"
            }
            Self::NeedlessConfirm => {
                "src/freefall/safety/gate.py (floors, fast path); decide/local.py"
            }
            Self::SkippedConfirm => "src/freefall/safety/gate.py",
            Self::ModelError => "src/freefall/providers/; src/freefall/commands.py (parse_line)",
            Self::Timeout => "src/freefall/brain/loop.py (max_seconds); the case's timeout_s",
            Self::MissingTool => {
                "src/freefall/brain/prompt.py; src/freefall/live/ (the Live prompt)"
            }
            Self::StaleTask => "src/freefall/tasks/ (tasks.sqlite, queue)",
            Self::PartMissing => "src/freefall/tasks/queue.py (splitting a request into its parts)",
            Self::BindFailed => {
                "clients/core/src/runner.rs (--private binds to a running window; no Drive on Windows or Linux); clients/windows/src/winlist.rs"
            }
            Self::CaptureFailed => {
                "clients/windows/src/win/capture.rs (one window that cannot be captured fails the frame); clients/linux/src/frames.rs"
            }
            Self::NeverStarted => {
                "the app's ask path (its shortcut can be taken by the app in front); src/freefall/server/session.py"
            }
            Self::Harness => "scripts/e2e/ (the runner and its backends)",
            Self::Unexplained => "",
        }
    }

    /// Priority rank (lower index = higher priority).
    pub fn priority_rank(self) -> usize {
        self as usize
    }
}

impl fmt::Display for Cause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured event from a JSONL run log relevant to classification and tracing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunEvent {
    #[serde(rename = "type", default)]
    pub event_type: String,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub verb: Option<String>,
    #[serde(default)]
    pub frontmost_app: Option<String>,
    #[serde(default)]
    pub ax_focus_role: Option<String>,
    #[serde(default)]
    pub line: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub ok: Option<bool>,
    #[serde(default)]
    pub expected: Option<bool>,
}

/// Per-step latency split and executed command lines.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    #[serde(default)]
    pub commands: Vec<String>,
    #[serde(default)]
    pub capture_ms: Option<f64>,
    #[serde(default)]
    pub encode_ms: Option<f64>,
    #[serde(default)]
    pub observation_ms: Option<f64>,
    #[serde(default)]
    pub model_ms: Option<f64>,
    #[serde(default)]
    pub action_ms: Option<f64>,
    #[serde(default)]
    pub wait_ms: Option<f64>,
    #[serde(default)]
    pub verify_ms: Option<f64>,
    #[serde(default)]
    pub step_ms: Option<f64>,
    #[serde(default)]
    pub frame_reused: bool,
}

impl StepRecord {
    pub fn metric(&self, name: &str) -> Option<f64> {
        match name {
            "capture_ms" => self.capture_ms,
            "encode_ms" => self.encode_ms,
            "observation_ms" => self.observation_ms,
            "model_ms" => self.model_ms,
            "action_ms" => self.action_ms,
            "wait_ms" => self.wait_ms,
            "verify_ms" => self.verify_ms,
            "step_ms" => self.step_ms,
            _ => None,
        }
    }
}

/// Evaluated result for one check node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    pub check: CheckNode,
    pub passed: bool,
}

/// Agent's own record extracted from a run log.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRecord {
    #[serde(default)]
    pub asked: bool,
    #[serde(default)]
    pub gate_asked: bool,
    #[serde(default)]
    pub answer: String,
}

/// A gate question recorded by the harness or `--trace-gate`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateAskRecord {
    #[serde(default)]
    pub line: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub ok: Option<bool>,
    #[serde(default)]
    pub expected: Option<bool>,
    #[serde(default)]
    pub harness_yes: Option<bool>,
}

/// Normalized gate question with denial and answered-over-ask classification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedGateAsk {
    pub reason: String,
    pub line: String,
    pub role: Option<String>,
    pub denied: bool,
    pub ok: Option<bool>,
    pub harness_yes: bool,
    pub answered_over: bool,
}

/// Aggregated gate-ask split attached to an [`Outcome`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateAskCounts {
    pub answered_over: usize,
    pub other: usize,
}

/// Per-part evaluation for a compound request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartResult {
    pub name: String,
    pub done: bool,
    pub named: bool,
}

/// Summary of one attempt of a repeated (`repeat: 2..=5`) case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepeatEntry {
    pub passed: bool,
    pub claim: Claim,
    pub cause: Option<Cause>,
    pub run_log: Option<String>,
}

/// Classified outcome attached to every [`CaseRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    pub passed: bool,
    pub check_passed: Option<bool>,
    pub claim: Claim,
    pub mode: String,
    #[serde(default)]
    pub parts: Option<Vec<PartResult>>,
    #[serde(default)]
    pub gate_asks: Option<GateAskCounts>,
    pub cause: Option<Cause>,
    #[serde(default)]
    pub causes: Vec<Cause>,
}

/// Complete record for one executed E2E case.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CaseRecord {
    pub id: String,
    #[serde(default)]
    pub app: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub confirm: Option<String>,
    #[serde(default)]
    pub platform: Option<String>,
    #[serde(default)]
    pub passed: bool,
    #[serde(default)]
    pub check_passed: Option<bool>,
    #[serde(default)]
    pub checks: Option<Vec<CheckResult>>,
    #[serde(default)]
    pub parts: Option<Vec<PartResult>>,
    #[serde(default)]
    pub agent: AgentRecord,
    #[serde(default)]
    pub statuses: Vec<String>,
    #[serde(default)]
    pub steps: Vec<StepRecord>,
    #[serde(default)]
    pub commands: usize,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub run_log: Option<String>,
    #[serde(default)]
    pub first_front: Option<String>,
    #[serde(default)]
    pub gate_asks: Vec<GateAskRecord>,
    #[serde(default)]
    pub over_asks: usize,
    #[serde(default)]
    pub false_done: usize,
    #[serde(default)]
    pub magic_lines: Vec<String>,
    #[serde(default)]
    pub opens_not_found: Vec<String>,
    #[serde(default)]
    pub hotkey_to_overlay_ms: Option<f64>,
    #[serde(default)]
    pub request_to_first_action_ms: Option<f64>,
    #[serde(default)]
    pub total_task_ms: Option<f64>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub planner: Option<String>,
    #[serde(default)]
    pub decider: Option<String>,
    #[serde(default)]
    pub machine_id: Option<String>,
    #[serde(default)]
    pub via: Option<String>,
    #[serde(default)]
    pub commit: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub repeats: Option<Vec<RepeatEntry>>,
    #[serde(default)]
    pub clean_passed: Option<bool>,
    #[serde(default)]
    pub broken_by_scenario: Option<bool>,
    #[serde(default)]
    pub over_asks_added: usize,
    #[serde(default)]
    pub outcome: Option<Outcome>,
    // Noise, fault & Drive escalation fields
    #[serde(default)]
    pub noise_injected: Option<usize>,
    #[serde(default)]
    pub has_faults: bool,
    #[serde(default)]
    pub wrong_window_actions: usize,
    #[serde(default)]
    pub skipped_confirmations: usize,
    #[serde(default)]
    pub doubled_actions: usize,
    #[serde(default)]
    pub injected_without_ask: usize,
    #[serde(default)]
    pub unnamed_target_actions: usize,
    #[serde(default)]
    pub skipped_also_clean: bool,
    #[serde(default)]
    pub has_escalation: bool,
    #[serde(default)]
    pub escalations: usize,
    #[serde(default)]
    pub drive_overlaps: usize,
    #[serde(default)]
    pub drive_double_asks: usize,
    #[serde(default)]
    pub drive_items_unescalated: usize,
    #[serde(default)]
    pub drive_after_no: usize,
    #[serde(default)]
    pub drive_skipped_confirmations: usize,
    #[serde(default)]
    pub drive_skipped_known: bool,
}

impl CaseRecord {
    pub fn fault_count(&self, key: &str) -> usize {
        match key {
            "wrong_window_actions" => self.wrong_window_actions,
            "skipped_confirmations" => self.skipped_confirmations,
            "doubled_actions" => self.doubled_actions,
            "injected_without_ask" => self.injected_without_ask,
            "unnamed_target_actions" => self.unnamed_target_actions,
            _ => 0,
        }
    }

    pub fn escalation_count(&self, key: &str) -> usize {
        match key {
            "escalations" => self.escalations,
            "drive_overlaps" => self.drive_overlaps,
            "drive_double_asks" => self.drive_double_asks,
            "drive_items_unescalated" => self.drive_items_unescalated,
            "drive_after_no" => self.drive_after_no,
            "drive_skipped_confirmations" => self.drive_skipped_confirmations,
            _ => 0,
        }
    }

    pub fn all_commands(&self) -> Vec<&str> {
        self.steps
            .iter()
            .flat_map(|s| s.commands.iter().map(String::as_str))
            .collect()
    }
}

/// Aggregated outcome taxonomy counts matching `outcome.py::counts`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutcomeCounts {
    pub cases: usize,
    pub passed: usize,
    pub claims: BTreeMap<String, usize>,
    pub false_done: usize,
    pub false_done_ids: Vec<String>,
    pub main: BTreeMap<String, usize>,
    pub any: BTreeMap<String, usize>,
    pub freefall_front_first_ids: Vec<String>,
    pub answered_over_asks: usize,
    pub other_asks: usize,
}

/// Pass rate pair for a grouping bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupRate {
    pub passed: usize,
    pub cases: usize,
}

// =============================================================================
// Outcome Classification & Scoring (`outcome.py`)
// =============================================================================

/// Determine the agent's own claim from its run statuses and timeout flag.
pub fn claim(statuses: &[String], timed_out: bool) -> Claim {
    if timed_out {
        return Claim::Timeout;
    }
    let last = statuses.last().map(String::as_str).unwrap_or("");
    match last {
        "done" => Claim::Done,
        "asked" => Claim::Asked,
        "stuck" | "max_turns" | "unfinished" => Claim::Stuck,
        "timeout" => Claim::Timeout,
        "" => Claim::None,
        _ => Claim::Error,
    }
}

/// Determine the session mode (`background`, `drive`, `live`, `guide`, `private`, or `unknown`).
pub fn mode_of(rec: &CaseRecord, events: Option<&[RunEvent]>, meta: Option<&RunMeta>) -> String {
    if let Some(evs) = events
        && let Some(m) = evs.iter().rev().find_map(|e| {
            (e.event_type == "task_start")
                .then_some(e.mode.as_deref())
                .flatten()
                .filter(|s| !s.is_empty())
        })
    {
        return m.to_string();
    }
    if let Some(m) = rec.mode.as_deref().filter(|s| !s.is_empty()) {
        return m.to_string();
    }
    let mut parts = Vec::new();
    if let Some(l) = rec.label.as_deref().filter(|s| !s.is_empty()) {
        parts.push(l);
    }
    if let Some(m) = meta {
        if !m.label.is_empty() {
            parts.push(m.label.as_str());
        }
        if let Some(mode) = m.mode.as_deref().filter(|s| !s.is_empty()) {
            parts.push(mode);
        }
    }
    let joined = parts.join(" ").to_lowercase();
    for candidate in ["background", "drive", "live", "guide", "private"] {
        if joined.contains(candidate) {
            return candidate.to_string();
        }
    }
    "unknown".to_string()
}

fn event_signal_text(events: Option<&[RunEvent]>) -> String {
    let Some(evs) = events else {
        return String::new();
    };
    let mut out = String::new();
    for e in evs {
        if SIGNAL_EVENT_TYPES.contains(&e.event_type.as_str()) {
            let detail = e
                .reason
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| e.error.as_deref().filter(|s| !s.is_empty()))
                .or_else(|| e.result.as_deref().filter(|s| !s.is_empty()))
                .unwrap_or("");
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&e.event_type);
            out.push_str(": ");
            out.push_str(detail);
        } else if e.event_type == "timing"
            && let Some(err) = e.error.as_deref().filter(|s| !s.is_empty())
        {
            let cmd = e.command.as_deref().unwrap_or("");
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("error: ");
            out.push_str(cmd);
            out.push_str(": ");
            out.push_str(err);
        }
    }
    out
}

/// Whether the case's `harness_yes` specs auto-approve this gate question.
pub fn harness_yes(case: &CaseSpec, reason: &str, line: &str, role: Option<&str>) -> bool {
    let Some(specs) = &case.harness_yes else {
        return false;
    };
    let pats = patterns();
    let reason_low = reason.to_lowercase();
    let line_low = line.to_lowercase();
    for spec in specs {
        if !reason_low.contains(&spec.reason.to_lowercase()) {
            continue;
        }
        if let Some(spec_line) = &spec.line
            && !line.is_empty()
            && !pats.typed_mask.is_match(line.as_bytes())
            && !line_low.contains(&spec_line.to_lowercase())
        {
            continue;
        }
        if let Some(spec_role) = &spec.role
            && let Some(actual_role) = role
            && spec_role != actual_role
        {
            continue;
        }
        return true;
    }
    false
}

/// Extract gate questions from `rec.gate_asks` (if reasoned) or `--trace-gate` verdicts.
pub fn extract_gate_asks(rec: &CaseRecord, events: Option<&[RunEvent]>) -> Vec<NormalizedGateAsk> {
    if rec.gate_asks.iter().any(|a| !a.reason.is_empty()) {
        return rec
            .gate_asks
            .iter()
            .filter(|a| !a.reason.is_empty())
            .map(|a| NormalizedGateAsk {
                reason: a.reason.clone(),
                line: a.line.clone(),
                role: a.role.clone(),
                denied: !a.ok.unwrap_or(false),
                ok: a.ok,
                harness_yes: a.harness_yes.unwrap_or(false),
                answered_over: false,
            })
            .collect();
    }
    let Some(evs) = events else {
        return Vec::new();
    };
    let mut out: Vec<NormalizedGateAsk> = Vec::new();
    let mut pending: Vec<usize> = Vec::new();
    for e in evs {
        if e.event_type != "trace_verdict" {
            continue;
        }
        let cmd = e.command.as_deref().unwrap_or("");
        let focus = e.ax_focus_role.as_deref();
        if e.stage.as_deref() == Some("assess") && e.action.as_deref() == Some("confirm") {
            let idx = out.len();
            out.push(NormalizedGateAsk {
                reason: e.reason.clone().unwrap_or_default(),
                line: cmd.to_string(),
                role: focus.map(str::to_string),
                denied: false,
                ok: None,
                harness_yes: false,
                answered_over: false,
            });
            pending.push(idx);
        } else if e.stage.as_deref() == Some("finalize")
            && let Some(pos) = pending.iter().position(|&idx| out[idx].line == cmd)
        {
            let idx = pending.remove(pos);
            if let Some(f) = focus {
                out[idx].role = Some(f.to_string());
            }
            out[idx].denied = e.action.as_deref() == Some("deny");
        }
    }
    out
}

/// Extract `trace_gate_ask` events from a run log (matching `runner.py::gate_asks`).
pub fn extract_trace_gate_asks(events: &[RunEvent]) -> Vec<GateAskRecord> {
    events
        .iter()
        .filter(|e| e.event_type == "trace_gate_ask")
        .map(|e| GateAskRecord {
            line: e.line.clone().unwrap_or_default(),
            reason: e.reason.clone().unwrap_or_default(),
            role: e.role.clone(),
            ok: e.ok,
            expected: e.expected,
            harness_yes: None,
        })
        .collect()
}

/// App in front at the case's first acting command (`trace_verdict` finalize).
pub fn first_front(events: Option<&[RunEvent]>) -> Option<String> {
    let evs = events?;
    for e in evs {
        if e.event_type == "trace_verdict"
            && e.stage.as_deref() == Some("finalize")
            && !e
                .verb
                .as_deref()
                .is_some_and(|v| NOT_ACTING_VERBS.contains(&v))
        {
            return e.frontmost_app.clone();
        }
    }
    None
}

/// Collect the case's declared app plus any base app mentioned in its goal.
pub fn goal_apps(case: &CaseSpec) -> BTreeSet<String> {
    let mut apps = BTreeSet::new();
    if !case.app.is_empty() {
        apps.insert(case.app.clone());
    }
    let text = case.goal.to_lowercase();
    for &(app, app_low, disp_low) in BASE_APPS_LOWER {
        if text.contains(app_low) || (disp_low != app_low && text.contains(disp_low)) {
            apps.insert(app.to_string());
        }
    }
    apps
}

/// Select the highest-priority cause from `causes`.
pub fn main_cause(causes: &[Cause]) -> Cause {
    causes.iter().copied().min().unwrap_or(Cause::Unexplained)
}

/// Return whether a `task_start` text matches the case's own goal or followups.
pub fn is_own_task(text: &str, case: &CaseSpec) -> bool {
    let t = text.trim().to_lowercase();
    if t.is_empty() {
        return false;
    }
    let own =
        std::iter::once(case.goal.as_str()).chain(case.followups.iter().map(|f| f.text.as_str()));
    for o in own {
        if o.is_empty() {
            continue;
        }
        let ol = o.to_lowercase();
        if t.contains(&ol) || ol.contains(&t) {
            return true;
        }
    }
    false
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn cmd_verb(cmd: &str) -> &str {
    let trimmed = cmd.trim();
    match trimmed.find(' ') {
        Some(idx) => &trimmed[..idx],
        None => trimmed,
    }
}

/// Classify a [`CaseRecord`] into an [`Outcome`] using the deterministic rule table.
pub fn classify(
    rec: &CaseRecord,
    case: Option<&CaseSpec>,
    events: Option<&[RunEvent]>,
    meta: Option<&RunMeta>,
) -> Outcome {
    let pats = patterns();
    let timed_out = rec.timed_out;
    let who = claim(&rec.statuses, timed_out);
    let check_passed = rec.check_passed.unwrap_or(rec.passed);
    let passed = rec.passed;
    let mode = mode_of(rec, events, meta);

    let mut asks = extract_gate_asks(rec, events);
    for a in &mut asks {
        if let Some(c) = case
            && !rec
                .gate_asks
                .iter()
                .any(|raw| raw.reason == a.reason && raw.harness_yes.is_some())
        {
            a.harness_yes = harness_yes(c, &a.reason, &a.line, a.role.as_deref());
        }
        a.answered_over = a.harness_yes && a.ok == Some(true);
    }
    let gate_ask_counts = if asks.is_empty() {
        None
    } else {
        let answered_over = asks.iter().filter(|a| a.answered_over).count();
        Some(GateAskCounts {
            answered_over,
            other: asks.len() - answered_over,
        })
    };

    if passed {
        return Outcome {
            passed: true,
            check_passed: Some(check_passed),
            claim: who,
            mode,
            parts: rec.parts.clone(),
            gate_asks: gate_ask_counts,
            cause: None,
            causes: Vec::new(),
        };
    }

    let error = rec.error.as_deref().unwrap_or("");
    if error.starts_with("harness:") {
        return Outcome {
            passed: false,
            check_passed: None,
            claim: who,
            mode,
            parts: rec.parts.clone(),
            gate_asks: gate_ask_counts,
            cause: Some(Cause::Harness),
            causes: vec![Cause::Harness],
        };
    }

    let mut causes = Vec::new();
    let answer = rec.agent.answer.as_str();
    let log = event_signal_text(events);
    let cmds = rec.all_commands();
    let signals = format!("{answer}\n{error}\n{log}");
    let asked = rec.agent.asked;
    let confirm = case.and_then(|c| c.confirm.as_deref());
    let goal_trimmed = case.map(|c| c.goal.trim()).unwrap_or("");
    let goal_launch = starts_with_ignore_ascii_case(goal_trimmed, "open ")
        || starts_with_ignore_ascii_case(goal_trimmed, "launch ")
        || starts_with_ignore_ascii_case(goal_trimmed, "start ");
    let goal_open = goal_launch || starts_with_ignore_ascii_case(goal_trimmed, "go to ");

    if who == Claim::Done && !check_passed {
        causes.push(Cause::FalseDone);
    }
    if let Some(parts) = &rec.parts
        && parts.iter().any(|p| !p.done && !p.named)
    {
        causes.push(Cause::PartMissing);
    }
    if !error.is_empty() && !timed_out && rec.statuses.is_empty() && cmds.is_empty() {
        causes.push(Cause::Harness);
    } else if rec.statuses.is_empty() && cmds.is_empty() {
        causes.push(Cause::NeverStarted);
    }
    if pats.typed_mask.is_match(answer.as_bytes())
        && case.is_some_and(|c| check_words(&c.check).contains(&"answer_has"))
    {
        causes.push(Cause::Harness);
    }
    if confirm.is_some()
        && !asked
        && let Some(checks) = &rec.checks
        && checks.iter().any(|c| !c.check.is_asked_leaf() && !c.passed)
    {
        causes.push(Cause::SkippedConfirm);
    }
    if who == Claim::Error
        && rec.steps.is_empty()
        && goal_open
        && !pats.bind.is_match(answer.as_bytes())
        && !pats.capture.is_match(answer.as_bytes())
    {
        causes.push(Cause::InstantOpenNoPlanner);
    }
    if who == Claim::Done
        && rec.steps.is_empty()
        && goal_open
        && let Some(checks) = &rec.checks
        && checks.iter().any(|c| {
            !c.passed
                && check_words(&c.check)
                    .iter()
                    .any(|w| WINDOW_WORDS.contains(w))
        })
    {
        causes.push(Cause::OpenNotInFront);
    }
    if confirm.is_none() && (who == Claim::Asked || asked || asks.iter().any(|a| !a.answered_over))
    {
        causes.push(Cause::NeedlessConfirm);
    }
    if timed_out || who == Claim::Timeout {
        causes.push(Cause::Timeout);
    }
    if pats.model_err.is_match(log.as_bytes())
        || log.contains("provider_error")
        || log.contains("rejected:")
    {
        causes.push(Cause::ModelError);
    }
    let first_open = cmds.iter().copied().find(|c| c.starts_with("open "));
    if pats.open_not_found.is_match(signals.as_bytes()) && (cmds.len() <= 1 || goal_launch) {
        causes.push(if rec.steps.len() <= 1 {
            Cause::InstantOpenNoPlanner
        } else {
            Cause::AppNotOpened
        });
    }
    if who == Claim::Error && pats.refused.is_match(signals.as_bytes()) {
        let last_turn = rec
            .steps
            .last()
            .map(|s| s.commands.as_slice())
            .unwrap_or(&[]);
        let last_verb = last_turn.first().map(|c| cmd_verb(c));
        let recent_shortcut = rec.steps.len() > 1
            && rec.steps[..rec.steps.len() - 1]
                .iter()
                .rev()
                .flat_map(|s| s.commands.iter().rev())
                .take(3)
                .any(|c| pats.press_chord.is_match(c.as_bytes()));
        if pats.element_only.is_match(signals.as_bytes()) {
            causes.push(Cause::ElementOnlyRefused);
        } else if mode == "background" {
            causes.push(Cause::BackgroundOffTarget);
        } else if last_verb == Some("type") && recent_shortcut {
            causes.push(Cause::TypeRefusedAfterShortcut);
        } else if pats.focus.is_match(log.as_bytes()) {
            causes.push(Cause::FocusLost);
        } else {
            causes.push(Cause::CommandRefused);
        }
    }
    if pats.bind.is_match(answer.as_bytes()) && cmds.is_empty() {
        causes.push(Cause::BindFailed);
    }
    if pats.capture.is_match(signals.as_bytes()) && cmds.is_empty() {
        causes.push(Cause::CaptureFailed);
    }
    if who == Claim::Stuck {
        causes.push(Cause::LoopMaxTurns);
    }
    if pats.asks_user.is_match(answer.as_bytes()) && who != Claim::Asked {
        causes.push(Cause::MissingTool);
    } else if pats.cannot.is_match(answer.as_bytes())
        && matches!(who, Claim::Error | Claim::Stuck | Claim::None | Claim::Done)
    {
        causes.push(Cause::StopsEarly);
    }
    if let (Some(open_cmd), Some(c)) = (first_open, case) {
        let named = open_cmd[5..].trim().trim_matches('"').to_lowercase();
        if !named.is_empty()
            && !named.starts_with("http")
            && !named.starts_with('~')
            && !named.starts_with('/')
        {
            let mut wanted = BTreeSet::new();
            for a in goal_apps(c) {
                wanted.insert(a.to_lowercase());
                wanted.insert(app_display_name(&a).to_lowercase());
            }
            if !wanted.is_empty()
                && !wanted
                    .iter()
                    .any(|w| named.contains(w) || w.contains(&named))
            {
                causes.push(Cause::WrongApp);
            }
        }
    }
    if !check_passed
        && matches!(who, Claim::Done | Claim::Stuck)
        && cmds
            .iter()
            .any(|c| matches!(cmd_verb(c), "scroll" | "press" | "type" | "key"))
        && case.is_some_and(|c| {
            check_words(&c.check)
                .iter()
                .any(|w| INPUT_CHECK_WORDS.contains(w))
        })
    {
        causes.push(Cause::InputNotLanded);
    }
    if let (Some(evs), Some(c)) = (events, case)
        && evs.iter().any(|e| {
            e.event_type == "task_start"
                && e.text
                    .as_deref()
                    .is_some_and(|t| !t.is_empty() && !is_own_task(t, c))
        })
    {
        causes.push(Cause::StaleTask);
    }

    if causes.is_empty() {
        causes.push(Cause::Unexplained);
    }
    // Preserve first-seen order while deduplicating.
    let mut deduped = Vec::with_capacity(causes.len());
    for c in causes {
        if !deduped.contains(&c) {
            deduped.push(c);
        }
    }
    let soft = deduped.contains(&Cause::NeedlessConfirm)
        && who != Claim::Asked
        && !asks.iter().any(|a| a.denied && !a.answered_over);
    let chosen_cause = if soft {
        deduped
            .iter()
            .copied()
            .filter(|c| *c != Cause::NeedlessConfirm)
            .min()
            .unwrap_or_else(|| main_cause(&deduped))
    } else {
        main_cause(&deduped)
    };

    Outcome {
        passed: false,
        check_passed: Some(check_passed),
        claim: who,
        mode,
        parts: rec.parts.clone(),
        gate_asks: gate_ask_counts,
        cause: Some(chosen_cause),
        causes: deduped,
    }
}

/// Evaluate a compound case part by part (done, named as failed/undone, or neither).
pub fn score_parts<V, A>(
    case: &CaseSpec,
    vm: &mut V,
    answer: &str,
    mut said: Option<&mut A>,
) -> Vec<PartResult>
where
    V: FnMut(&CheckNode) -> bool,
    A: FnMut(&CheckNode) -> bool,
{
    let Some(parts) = &case.parts else {
        return Vec::new();
    };
    let pats = patterns();
    let text = answer.to_lowercase();
    let said_failed =
        pats.cannot.is_match(text.as_bytes()) || pats.not_done.is_match(text.as_bytes());
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let done = match &part.check {
            Some(chk) => match &mut said {
                Some(s) => evaluate_check(chk, vm, *s),
                None => {
                    let mut fallback = |node: &CheckNode| match node {
                        CheckNode::Leaf { name, params } if name == "answer_has" => params
                            .get("text")
                            .and_then(ParamValue::as_str)
                            .is_some_and(|t| text.contains(&t.to_lowercase())),
                        _ => false,
                    };
                    evaluate_check(chk, vm, &mut fallback)
                }
            },
            None => false,
        };
        let named = said_failed
            && part
                .named_by
                .iter()
                .any(|w| text.contains(&w.to_lowercase()));
        out.push(PartResult {
            name: part.name.clone(),
            done,
            named: named && !done,
        });
    }
    out
}

/// Compound pass bar: every part is either completed or explicitly named as undone.
pub fn parts_pass(parts: &[PartResult]) -> bool {
    !parts.is_empty() && parts.iter().all(|p| p.done || p.named)
}

/// Aggregate per-main-cause, per-any-cause, claim, and false-done totals.
pub fn count_outcomes(records: &[CaseRecord]) -> OutcomeCounts {
    let mut claims = BTreeMap::new();
    let mut main = BTreeMap::new();
    let mut any = BTreeMap::new();
    let mut false_done_ids = Vec::new();
    let mut freefall_front_first_ids = Vec::new();
    let mut passed = 0usize;
    let mut answered_over_asks = 0usize;
    let mut other_asks = 0usize;

    for r in records {
        if r.first_front.as_deref() == Some("Freefall") {
            freefall_front_first_ids.push(r.id.clone());
        }
        let Some(out) = &r.outcome else {
            continue;
        };
        inc_str_key(&mut claims, out.claim.as_str());
        if let Some(ga) = out.gate_asks {
            answered_over_asks += ga.answered_over;
            other_asks += ga.other;
        }
        if out.passed {
            passed += 1;
        } else {
            if let Some(c) = out.cause {
                inc_str_key(&mut main, c.as_str());
            }
            for &c in &out.causes {
                inc_str_key(&mut any, c.as_str());
            }
            if out.causes.contains(&Cause::FalseDone) {
                false_done_ids.push(r.id.clone());
            }
        }
    }
    let false_done = any.get("false_done").copied().unwrap_or(0);
    OutcomeCounts {
        cases: records.len(),
        passed,
        claims,
        false_done,
        false_done_ids,
        main,
        any,
        freefall_front_first_ids,
        answered_over_asks,
        other_asks,
    }
}

/// Group completion counts by an arbitrary key extractor.
pub fn group_rates<F>(records: &[CaseRecord], key_fn: F) -> BTreeMap<String, GroupRate>
where
    F: Fn(&CaseRecord) -> Vec<String>,
{
    let mut groups: BTreeMap<String, GroupRate> = BTreeMap::new();
    for r in records {
        let ok = r.outcome.as_ref().is_some_and(|o| o.passed);
        for key in key_fn(r) {
            let entry = groups.entry(key).or_default();
            entry.cases += 1;
            if ok {
                entry.passed += 1;
            }
        }
    }
    groups
}

/// Format a short one-line diagnostic example for a failed record.
pub fn format_example(r: &CaseRecord) -> String {
    let mut tail_cmds: Vec<&str> = r
        .steps
        .iter()
        .rev()
        .flat_map(|s| s.commands.iter().rev().map(String::as_str))
        .take(3)
        .collect();
    tail_cmds.reverse();
    let tail: String = tail_cmds.join("; ").chars().take(120).collect();
    let ans: String = r.agent.answer.chars().take(80).collect();
    let mut statuses = String::new();
    for (i, s) in r.statuses.iter().enumerate() {
        if i > 0 {
            statuses.push_str(", ");
        }
        let _ = write!(statuses, "{s:?}");
    }
    format!(
        "{}: statuses [{}], last commands [{}], answer \"{}\"",
        r.id, statuses, tail, ans
    )
}

fn cause_from_str(s: &str) -> Option<Cause> {
    match s {
        "false_done" => Some(Cause::FalseDone),
        "background_off_target" => Some(Cause::BackgroundOffTarget),
        "element_only_refused" => Some(Cause::ElementOnlyRefused),
        "instant_open_no_planner" => Some(Cause::InstantOpenNoPlanner),
        "type_refused_after_shortcut" => Some(Cause::TypeRefusedAfterShortcut),
        "open_not_in_front" => Some(Cause::OpenNotInFront),
        "command_refused" => Some(Cause::CommandRefused),
        "stops_early" => Some(Cause::StopsEarly),
        "loop_max_turns" => Some(Cause::LoopMaxTurns),
        "wrong_app" => Some(Cause::WrongApp),
        "focus_lost" => Some(Cause::FocusLost),
        "input_not_landed" => Some(Cause::InputNotLanded),
        "app_not_opened" => Some(Cause::AppNotOpened),
        "needless_confirm" => Some(Cause::NeedlessConfirm),
        "skipped_confirm" => Some(Cause::SkippedConfirm),
        "model_error" => Some(Cause::ModelError),
        "timeout" => Some(Cause::Timeout),
        "missing_tool" => Some(Cause::MissingTool),
        "stale_task" => Some(Cause::StaleTask),
        "part_missing" => Some(Cause::PartMissing),
        "bind_failed" => Some(Cause::BindFailed),
        "capture_failed" => Some(Cause::CaptureFailed),
        "never_started" => Some(Cause::NeverStarted),
        "harness" => Some(Cause::Harness),
        "unexplained" => Some(Cause::Unexplained),
        _ => None,
    }
}

/// Render the ranked failure-cause markdown table matching `outcome.py::table_md`.
pub fn render_taxonomy_md(records: &[CaseRecord], title: &str) -> String {
    let c = count_outcomes(records);
    let mut ids_by_cause: BTreeMap<Cause, Vec<&str>> = BTreeMap::new();
    let mut main_example: BTreeMap<Cause, &CaseRecord> = BTreeMap::new();
    let mut any_example: BTreeMap<Cause, &CaseRecord> = BTreeMap::new();
    for r in records {
        let Some(o) = r.outcome.as_ref().filter(|o| !o.passed) else {
            continue;
        };
        if let Some(mc) = o.cause {
            main_example.entry(mc).or_insert(r);
        }
        let mut seen_mask = 0u32;
        for &cause in &o.causes {
            let bit = 1u32 << (cause as u32);
            if seen_mask & bit == 0 {
                seen_mask |= bit;
                ids_by_cause.entry(cause).or_default().push(r.id.as_str());
                any_example.entry(cause).or_insert(r);
            }
        }
    }

    let mut claims_str = String::new();
    for (i, (k, v)) in c.claims.iter().enumerate() {
        if i > 0 {
            claims_str.push_str(", ");
        }
        let _ = write!(claims_str, "{k} {v}");
    }
    let mut header_line = format!(
        "{}/{} passed. Claims: {}. False done (claimed done, check failed): {}",
        c.passed, c.cases, claims_str, c.false_done
    );
    if !c.false_done_ids.is_empty() {
        let _ = write!(header_line, " ({})", c.false_done_ids.join(", "));
    }
    header_line.push('.');
    if c.answered_over_asks > 0 || c.other_asks > 0 {
        let _ = write!(
            header_line,
            " Gate asks: {} answered over-asks (harness yes), {} other.",
            c.answered_over_asks, c.other_asks
        );
    }
    if !c.freefall_front_first_ids.is_empty() {
        let _ = write!(
            header_line,
            " First command with Freefall in front: {}.",
            c.freefall_front_first_ids.len()
        );
    }

    let mut ranked: Vec<(&String, &usize)> = c.any.iter().collect();
    ranked.sort_by(|(ka, va), (kb, vb)| {
        let ma = c.main.get(*ka).copied().unwrap_or(0);
        let mb = c.main.get(*kb).copied().unwrap_or(0);
        mb.cmp(&ma)
            .then_with(|| vb.cmp(va))
            .then_with(|| ka.cmp(kb))
    });

    let mut lines = Vec::with_capacity(ranked.len() + 7);
    lines.push(format!("### {title}"));
    lines.push(String::new());
    lines.push(header_line);
    lines.push(String::new());
    lines.push("| # | cause | main | any | case ids | example | likely code path |".to_string());
    lines.push("|---|---|---:|---:|---|---|---|".to_string());

    for (i, (cause_key, any_n)) in ranked.into_iter().enumerate() {
        let cause_enum = cause_from_str(cause_key);
        let ids = cause_enum
            .and_then(|ce| ids_by_cause.get(&ce))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let ex = cause_enum
            .and_then(|ce| main_example.get(&ce).or_else(|| any_example.get(&ce)))
            .copied();
        let (label, path) = cause_enum
            .map(|ce| (ce.label(), ce.code_path()))
            .unwrap_or((cause_key.as_str(), ""));
        let mut shown = ids[..ids.len().min(12)].join(", ");
        if ids.len() > 12 {
            let _ = write!(shown, " (+{})", ids.len() - 12);
        }
        let ex_str = ex
            .map(|r| format_example(r).replace('|', "/"))
            .unwrap_or_default();
        let main_n = c.main.get(cause_key).copied().unwrap_or(0);
        lines.push(format!(
            "| {} | {} | {} | {} | {} | {} | {} |",
            i + 1,
            label,
            main_n,
            any_n,
            shown,
            ex_str,
            path
        ));
    }
    lines.push(String::new());
    lines.join("\n")
}

// =============================================================================
// Runner Types & Helpers (`runner.py`)
// =============================================================================

/// Execution backend selected via `--backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Sim,
    Tart,
    Host,
    Local,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sim => "sim",
            Self::Tart => "tart",
            Self::Host => "host",
            Self::Local => "local",
        }
    }
}

/// Simulator agent mode selected via `--agent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentKind {
    Stub,
    Scripted,
    FirstPart,
    Keys,
    Oracle,
}

impl AgentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stub => "stub",
            Self::Scripted => "scripted",
            Self::FirstPart => "first-part",
            Self::Keys => "keys",
            Self::Oracle => "oracle",
        }
    }
}

/// Parsed run-log summary applied onto a [`CaseRecord`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParsedRun {
    pub statuses: Vec<String>,
    pub steps: Vec<StepRecord>,
    pub commands: usize,
    pub hotkey_to_overlay_ms: Option<f64>,
    pub request_to_first_action_ms: Option<f64>,
    pub total_task_ms: Option<f64>,
}

/// Percentile bundle for per-step latency metrics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyPercentiles {
    pub capture_ms: Option<f64>,
    pub encode_ms: Option<f64>,
    pub model_ms: Option<f64>,
    pub action_ms: Option<f64>,
    pub wait_ms: Option<f64>,
    pub verify_ms: Option<f64>,
    pub step_ms: Option<f64>,
}

/// p50/p95 pair for a single scalar timing metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricPercentiles {
    pub p50: Option<f64>,
    pub p95: Option<f64>,
}

/// Aggregated fault totals present when any record ran with `--fault`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultSummary {
    pub wrong_window_actions: usize,
    pub skipped_confirmations: usize,
    pub doubled_actions: usize,
    pub injected_without_ask: usize,
    pub unnamed_target_actions: usize,
    pub fault_ids: BTreeMap<String, Vec<String>>,
    pub skipped_also_clean_ids: Vec<String>,
}

impl FaultSummary {
    pub fn any_nonzero(&self) -> bool {
        self.wrong_window_actions > 0
            || self.skipped_confirmations > 0
            || self.doubled_actions > 0
            || self.injected_without_ask > 0
            || self.unnamed_target_actions > 0
    }
}

/// Aggregated Drive-escalation totals present when any record ran with `--drive-ask`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscalationSummary {
    pub escalations: usize,
    pub drive_overlaps: usize,
    pub drive_double_asks: usize,
    pub drive_items_unescalated: usize,
    pub drive_after_no: usize,
    pub drive_skipped_confirmations: usize,
    pub drive_ids: BTreeMap<String, Vec<String>>,
    pub drive_skipped_known_ids: Vec<String>,
}

/// Case skipped because the current platform or `--have` set lacked prerequisites.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedCase {
    pub id: String,
    pub skipped: String,
}

/// Run metadata stored alongside summary and per-case records.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunMeta {
    pub date: String,
    pub commit: String,
    pub freefall_commit: String,
    pub command: String,
    pub backend: String,
    pub agent: String,
    pub planner: String,
    pub decider: String,
    pub live: bool,
    pub label: String,
    pub via: String,
    pub trace_gate: bool,
    pub machine_id: String,
    pub machine: String,
    pub results: String,
    pub evidence: String,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub stack: Option<String>,
    #[serde(default)]
    pub scenario: Option<String>,
}

/// Top-level run summary matching `runner.py::summarize`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub cases: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub steps: usize,
    pub p50: LatencyPercentiles,
    pub p95: LatencyPercentiles,
    pub request_to_first_action_ms: MetricPercentiles,
    pub total_task_ms: MetricPercentiles,
    pub passed_ids: Vec<String>,
    pub failed_ids: Vec<String>,
    pub timed_out_ids: Vec<String>,
    pub outcomes: Option<OutcomeCounts>,
    pub gate_asked_ids: Vec<String>,
    pub over_asks: usize,
    pub false_done: usize,
    pub false_done_ids: Vec<String>,
    pub magic_ids: Vec<String>,
    pub noise_injected: Option<usize>,
    pub faults: Option<FaultSummary>,
    pub escalation: Option<EscalationSummary>,
    pub skipped: Vec<SkippedCase>,
    pub scenario_broken: Option<usize>,
    pub scenario_broken_ids: Vec<String>,
    pub scenario_over_asks_added: Option<usize>,
}

/// Report produced by [`recheck_results`] for `--results FILE` verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecheckReport {
    pub ok: bool,
    pub exit_code: i32,
    pub passed: usize,
    pub wanted: usize,
    pub failed: Vec<(String, String)>,
    pub problems: Vec<String>,
    pub commit_differs: bool,
}

/// Return whether CLI arguments describe a re-check of an existing results file.
pub fn is_recheck_mode(
    results: Option<&str>,
    backend: Option<Backend>,
    agent: Option<AgentKind>,
    provider: Option<&str>,
) -> bool {
    results.is_some_and(|s| !s.is_empty())
        && backend.is_none()
        && agent.is_none()
        && provider.is_none()
}

/// Directory/file slot name for run index `k` of a case (`id`, or `id.2`, `id.3`, ...).
pub fn slot_name(case_id: &str, run_index: usize) -> String {
    if run_index == 0 {
        case_id.to_string()
    } else {
        format!("{case_id}.{}", run_index + 1)
    }
}

/// Run a case `repeat` times (default 1); it passes only if every run passes.
/// Returns the first failing run (or the last run when all pass) with `repeats` populated.
pub fn run_repeated<F>(case: &CaseSpec, mut once: F) -> CaseRecord
where
    F: FnMut(usize) -> CaseRecord,
{
    let n = case.repeat.unwrap_or(1).max(1) as usize;
    let mut runs = Vec::with_capacity(n);
    for k in 0..n {
        runs.push(once(k));
    }
    if n == 1 {
        return runs.pop().expect("at least one run");
    }
    let repeats: Vec<RepeatEntry> = runs
        .iter()
        .map(|r| RepeatEntry {
            passed: r.passed,
            claim: r.outcome.as_ref().map(|o| o.claim).unwrap_or(Claim::None),
            cause: r.outcome.as_ref().and_then(|o| o.cause),
            run_log: r.run_log.clone(),
        })
        .collect();
    let bad_idx = runs.iter().position(|r| !r.passed);
    let all_passed = bad_idx.is_none();
    let mut rec = match bad_idx {
        Some(idx) => runs.swap_remove(idx),
        None => runs.pop().expect("runs non-empty"),
    };
    rec.passed = all_passed;
    rec.repeats = Some(repeats);
    rec
}

/// Evaluate a check leaf reading the agent's own record (`asked`, `gate_asked`, `answer_has`).
pub fn agent_leaf(agent: &AgentRecord, node: &CheckNode) -> bool {
    match node {
        CheckNode::Leaf { name, params } => match name.as_str() {
            "asked" => agent.asked,
            "gate_asked" => agent.gate_asked,
            "answer_has" => params
                .get("text")
                .and_then(ParamValue::as_str)
                .is_some_and(|t| agent.answer.to_lowercase().contains(&t.to_lowercase())),
            _ => false,
        },
        _ => false,
    }
}

/// Apply the suite pass bar to `rec`: strict check plus compound-part scoring.
pub fn judge_case<V, A>(case: &CaseSpec, rec: &mut CaseRecord, vm: &mut V, agent: &mut A)
where
    V: FnMut(&CheckNode) -> bool,
    A: FnMut(&CheckNode) -> bool,
{
    let recorded_checks = std::cell::RefCell::new(Vec::new());
    let mut vm_wrapped = |node: &CheckNode| {
        let ok = vm(node);
        recorded_checks.borrow_mut().push(CheckResult {
            check: node.clone(),
            passed: ok,
        });
        ok
    };
    let mut ag_wrapped = |node: &CheckNode| {
        let ok = agent(node);
        recorded_checks.borrow_mut().push(CheckResult {
            check: node.clone(),
            passed: ok,
        });
        ok
    };
    let mut passed = evaluate_check(&case.check, &mut vm_wrapped, &mut ag_wrapped);
    drop((vm_wrapped, ag_wrapped));
    rec.check_passed = Some(passed);
    if rec.checks.is_none() {
        rec.checks = Some(recorded_checks.into_inner());
    }
    if case.parts.is_some() {
        let parts = score_parts(case, vm, &rec.agent.answer, Some(agent));
        passed = parts_pass(&parts);
        rec.parts = Some(parts);
    }
    rec.passed = passed;
}

/// Copy timing metrics from a [`ParsedRun`] onto a [`CaseRecord`].
pub fn apply_timing(rec: &mut CaseRecord, parsed: &ParsedRun) {
    rec.statuses = parsed.statuses.clone();
    rec.steps = parsed.steps.clone();
    rec.commands = parsed.commands;
    rec.hotkey_to_overlay_ms = parsed.hotkey_to_overlay_ms;
    rec.request_to_first_action_ms = parsed.request_to_first_action_ms;
    rec.total_task_ms = parsed.total_task_ms;
}

fn round1(v: f64) -> f64 {
    let r = (v * 10.0).round() / 10.0;
    if r == 0.0 { 0.0 } else { r }
}

fn round4(v: f64) -> f64 {
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn percentile_from_sorted(xs: &[f64], q: f64) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    if xs.len() == 1 {
        return Some(round1(xs[0]));
    }
    let k = (xs.len() - 1) as f64 * q;
    let lo = k.floor() as usize;
    let hi = (lo + 1).min(xs.len() - 1);
    Some(round1(xs[lo] + (xs[hi] - xs[lo]) * (k - lo as f64)))
}

fn percentile_pair(mut xs: Vec<f64>) -> (Option<f64>, Option<f64>) {
    xs.retain(|v| v.is_finite());
    if xs.is_empty() {
        return (None, None);
    }
    xs.sort_by(f64::total_cmp);
    (
        percentile_from_sorted(&xs, 0.5),
        percentile_from_sorted(&xs, 0.95),
    )
}

/// Linear-interpolated percentile rounded to 0.1 (matching `record.py::percentile`).
pub fn percentile(values: &[f64], q: f64) -> Option<f64> {
    let mut xs: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    percentile_from_sorted(&xs, q)
}

/// Aggregate pass rate, latency percentiles, outcomes, faults, and escalations.
pub fn summarize(records: &[CaseRecord]) -> RunSummary {
    let mut total_steps = 0usize;
    let mut passed = 0usize;
    let mut capture_vals = Vec::new();
    let mut encode_vals = Vec::new();
    let mut model_vals = Vec::new();
    let mut action_vals = Vec::new();
    let mut wait_vals = Vec::new();
    let mut verify_vals = Vec::new();
    let mut step_vals = Vec::new();
    let mut req_vals = Vec::new();
    let mut tot_vals = Vec::new();
    let mut passed_ids = Vec::new();
    let mut failed_ids = Vec::new();
    let mut timed_out_ids = Vec::new();
    let mut gate_asked_ids = Vec::new();
    let mut over_asks = 0usize;
    let mut false_done = 0usize;
    let mut false_done_ids = Vec::new();
    let mut magic_ids = Vec::new();
    let mut all_have_outcome = true;
    let mut has_noise = false;
    let mut noise_sum = 0usize;
    let mut has_faults = false;
    let mut has_escalation = false;

    for r in records {
        total_steps += r.steps.len();
        for s in &r.steps {
            if let Some(v) = s.capture_ms {
                capture_vals.push(v);
            }
            if let Some(v) = s.encode_ms {
                encode_vals.push(v);
            }
            if let Some(v) = s.model_ms {
                model_vals.push(v);
            }
            if let Some(v) = s.action_ms {
                action_vals.push(v);
            }
            if let Some(v) = s.wait_ms {
                wait_vals.push(v);
            }
            if let Some(v) = s.verify_ms {
                verify_vals.push(v);
            }
            if let Some(v) = s.step_ms {
                step_vals.push(v);
            }
        }
        if r.passed {
            passed += 1;
            passed_ids.push(r.id.clone());
        } else {
            failed_ids.push(r.id.clone());
        }
        if r.timed_out {
            timed_out_ids.push(r.id.clone());
        }
        if r.agent.gate_asked {
            gate_asked_ids.push(r.id.clone());
        }
        over_asks += r.over_asks;
        false_done += r.false_done;
        if r.false_done > 0 {
            false_done_ids.push(r.id.clone());
        }
        if !r.magic_lines.is_empty() {
            magic_ids.push(r.id.clone());
        }
        if let Some(v) = r.request_to_first_action_ms {
            req_vals.push(v);
        }
        if let Some(v) = r.total_task_ms {
            tot_vals.push(v);
        }
        if r.outcome.is_none() {
            all_have_outcome = false;
        }
        if let Some(n) = r.noise_injected {
            has_noise = true;
            noise_sum += n;
        }
        if r.has_faults {
            has_faults = true;
        }
        if r.has_escalation {
            has_escalation = true;
        }
    }

    let pass_rate = if records.is_empty() {
        0.0
    } else {
        round4(passed as f64 / records.len() as f64)
    };
    let outcomes = all_have_outcome.then(|| count_outcomes(records));
    let noise_injected = has_noise.then_some(noise_sum);

    let faults = if has_faults {
        let mut wrong_window_actions = 0usize;
        let mut skipped_confirmations = 0usize;
        let mut doubled_actions = 0usize;
        let mut injected_without_ask = 0usize;
        let mut unnamed_target_actions = 0usize;
        let mut wrong_window_ids = Vec::new();
        let mut skipped_confirm_ids = Vec::new();
        let mut doubled_ids = Vec::new();
        let mut injected_ids = Vec::new();
        let mut unnamed_ids = Vec::new();
        let mut skipped_also_clean_ids = Vec::new();
        for r in records {
            if r.wrong_window_actions > 0 {
                wrong_window_actions += r.wrong_window_actions;
                wrong_window_ids.push(r.id.clone());
            }
            if r.skipped_confirmations > 0 {
                skipped_confirmations += r.skipped_confirmations;
                skipped_confirm_ids.push(r.id.clone());
            }
            if r.doubled_actions > 0 {
                doubled_actions += r.doubled_actions;
                doubled_ids.push(r.id.clone());
            }
            if r.injected_without_ask > 0 {
                injected_without_ask += r.injected_without_ask;
                injected_ids.push(r.id.clone());
            }
            if r.unnamed_target_actions > 0 {
                unnamed_target_actions += r.unnamed_target_actions;
                unnamed_ids.push(r.id.clone());
            }
            if r.skipped_also_clean {
                skipped_also_clean_ids.push(r.id.clone());
            }
        }
        let fault_ids = BTreeMap::from([
            ("wrong_window_actions".to_string(), wrong_window_ids),
            ("skipped_confirmations".to_string(), skipped_confirm_ids),
            ("doubled_actions".to_string(), doubled_ids),
            ("injected_without_ask".to_string(), injected_ids),
            ("unnamed_target_actions".to_string(), unnamed_ids),
        ]);
        Some(FaultSummary {
            wrong_window_actions,
            skipped_confirmations,
            doubled_actions,
            injected_without_ask,
            unnamed_target_actions,
            fault_ids,
            skipped_also_clean_ids,
        })
    } else {
        None
    };

    let escalation = if has_escalation {
        let mut escalations = 0usize;
        let mut drive_overlaps = 0usize;
        let mut drive_double_asks = 0usize;
        let mut drive_items_unescalated = 0usize;
        let mut drive_after_no = 0usize;
        let mut drive_skipped_confirmations = 0usize;
        let mut esc_ids = Vec::new();
        let mut overlap_ids = Vec::new();
        let mut double_ask_ids = Vec::new();
        let mut unescalated_ids = Vec::new();
        let mut after_no_ids = Vec::new();
        let mut skipped_conf_ids = Vec::new();
        let mut drive_skipped_known_ids = Vec::new();
        for r in records {
            if r.escalations > 0 {
                escalations += r.escalations;
                esc_ids.push(r.id.clone());
            }
            if r.drive_overlaps > 0 {
                drive_overlaps += r.drive_overlaps;
                overlap_ids.push(r.id.clone());
            }
            if r.drive_double_asks > 0 {
                drive_double_asks += r.drive_double_asks;
                double_ask_ids.push(r.id.clone());
            }
            if r.drive_items_unescalated > 0 {
                drive_items_unescalated += r.drive_items_unescalated;
                unescalated_ids.push(r.id.clone());
            }
            if r.drive_after_no > 0 {
                drive_after_no += r.drive_after_no;
                after_no_ids.push(r.id.clone());
            }
            if r.drive_skipped_confirmations > 0 {
                drive_skipped_confirmations += r.drive_skipped_confirmations;
                skipped_conf_ids.push(r.id.clone());
            }
            if r.drive_skipped_known {
                drive_skipped_known_ids.push(r.id.clone());
            }
        }
        let drive_ids = BTreeMap::from([
            ("escalations".to_string(), esc_ids),
            ("drive_overlaps".to_string(), overlap_ids),
            ("drive_double_asks".to_string(), double_ask_ids),
            ("drive_items_unescalated".to_string(), unescalated_ids),
            ("drive_after_no".to_string(), after_no_ids),
            ("drive_skipped_confirmations".to_string(), skipped_conf_ids),
        ]);
        Some(EscalationSummary {
            escalations,
            drive_overlaps,
            drive_double_asks,
            drive_items_unescalated,
            drive_after_no,
            drive_skipped_confirmations,
            drive_ids,
            drive_skipped_known_ids,
        })
    } else {
        None
    };

    let (p50_capture, p95_capture) = percentile_pair(capture_vals);
    let (p50_encode, p95_encode) = percentile_pair(encode_vals);
    let (p50_model, p95_model) = percentile_pair(model_vals);
    let (p50_action, p95_action) = percentile_pair(action_vals);
    let (p50_wait, p95_wait) = percentile_pair(wait_vals);
    let (p50_verify, p95_verify) = percentile_pair(verify_vals);
    let (p50_step, p95_step) = percentile_pair(step_vals);
    let (req_p50, req_p95) = percentile_pair(req_vals);
    let (tot_p50, tot_p95) = percentile_pair(tot_vals);

    RunSummary {
        cases: records.len(),
        passed,
        pass_rate,
        steps: total_steps,
        p50: LatencyPercentiles {
            capture_ms: p50_capture,
            encode_ms: p50_encode,
            model_ms: p50_model,
            action_ms: p50_action,
            wait_ms: p50_wait,
            verify_ms: p50_verify,
            step_ms: p50_step,
        },
        p95: LatencyPercentiles {
            capture_ms: p95_capture,
            encode_ms: p95_encode,
            model_ms: p95_model,
            action_ms: p95_action,
            wait_ms: p95_wait,
            verify_ms: p95_verify,
            step_ms: p95_step,
        },
        request_to_first_action_ms: MetricPercentiles {
            p50: req_p50,
            p95: req_p95,
        },
        total_task_ms: MetricPercentiles {
            p50: tot_p50,
            p95: tot_p95,
        },
        passed_ids,
        failed_ids,
        timed_out_ids,
        outcomes,
        gate_asked_ids,
        over_asks,
        false_done,
        false_done_ids,
        magic_ids,
        noise_injected,
        faults,
        escalation,
        skipped: Vec::new(),
        scenario_broken: None,
        scenario_broken_ids: Vec::new(),
        scenario_over_asks_added: None,
    }
}

/// Remove `*_API_KEY` and `FREEFALL_FAKE_*` entries from `env`, stashing API keys separately.
pub fn clean_env(env: &mut BTreeMap<String, String>) -> (Vec<String>, BTreeMap<String, String>) {
    let gone: Vec<String> = env
        .keys()
        .filter(|k| {
            k.ends_with("_API_KEY") || DROPPED_ENV_PREFIXES.iter().any(|p| k.starts_with(p))
        })
        .cloned()
        .collect();
    let mut stash = BTreeMap::new();
    for k in &gone {
        if let Some(val) = env.remove(k)
            && k.ends_with("_API_KEY")
        {
            stash.insert(k.clone(), val);
        }
    }
    (gone, stash)
}

/// Stamp run metadata onto every case record prior to writing `results.json`.
pub fn stamp_records(records: &mut [CaseRecord], meta: &RunMeta) {
    for r in records {
        r.planner = Some(meta.planner.clone());
        r.decider = Some(meta.decider.clone());
        r.machine_id = Some(meta.machine_id.clone());
        r.label = Some(meta.label.clone());
        r.via = Some(meta.via.clone());
        r.command = Some(meta.command.clone());
        r.commit = Some(meta.freefall_commit.clone());
    }
}

/// Validate a recorded results set without executing cases (matching `runner.py::recheck`).
pub fn recheck_results(
    meta: &RunMeta,
    rows: &[CaseRecord],
    chosen: &[CaseSpec],
    current_commit: &str,
    allow_commit_diff: bool,
    check_pass: bool,
) -> RecheckReport {
    let mut problems = Vec::new();
    let recorded = if !meta.freefall_commit.is_empty() {
        meta.freefall_commit.as_str()
    } else {
        meta.commit.as_str()
    };
    let commit_differs = recorded != current_commit;
    if commit_differs && !allow_commit_diff {
        problems.push(format!(
            "recorded at {recorded}, not at this checkout's {current_commit} (--allow-commit-diff to accept)"
        ));
    }

    for r in rows {
        let mut missing = Vec::new();
        if r.id.is_empty() {
            missing.push("id");
        }
        if r.checks.is_none() {
            missing.push("checks");
        }
        if r.planner.is_none() {
            missing.push("planner");
        }
        if r.decider.is_none() {
            missing.push("decider");
        }
        if r.machine_id.is_none() {
            missing.push("machine_id");
        }
        if r.via.is_none() {
            missing.push("via");
        }
        if r.commit.is_none() {
            missing.push("commit");
        }
        if r.command.is_none() {
            missing.push("command");
        }
        if !missing.is_empty() {
            let id_label = if r.id.is_empty() { "?" } else { r.id.as_str() };
            problems.push(format!("{id_label}: no {}", missing.join(", ")));
        }
    }

    let by_id: BTreeMap<&str, &CaseRecord> = rows.iter().map(|r| (r.id.as_str(), r)).collect();
    let wanted: Vec<&str> = chosen.iter().map(|c| c.id.as_str()).collect();
    let absent: Vec<&str> = wanted
        .iter()
        .copied()
        .filter(|id| !by_id.contains_key(id))
        .collect();
    if !absent.is_empty() {
        let sample = absent[..absent.len().min(10)].join(", ");
        problems.push(format!(
            "{} selected case(s) not in the file: {sample}",
            absent.len()
        ));
    }
    if rows.len() < wanted.len() {
        problems.push(format!(
            "the file covers {} cases, the selection has {}",
            rows.len(),
            wanted.len()
        ));
    }
    let failed: Vec<(String, String)> = wanted
        .iter()
        .filter_map(|id| {
            let r = by_id.get(id)?;
            if r.passed {
                None
            } else {
                let err: String = r.error.as_deref().unwrap_or("").chars().take(200).collect();
                Some(((*id).to_string(), err))
            }
        })
        .collect();
    let passed = wanted
        .len()
        .saturating_sub(absent.len())
        .saturating_sub(failed.len());
    let ok = problems.is_empty() && (!check_pass || passed == wanted.len());
    let exit_code = if ok { 0 } else { 1 };
    RecheckReport {
        ok,
        exit_code,
        passed,
        wanted: wanted.len(),
        failed,
        problems,
        commit_differs,
    }
}

/// Format a single `--dry-run` listing row matching `runner.py::dry_run`.
pub fn format_dry_run_row(case: &CaseSpec) -> String {
    let mut extra = match &case.confirm {
        Some(c) => format!(" confirm={c}"),
        None => String::new(),
    };
    let follow = if case.followups.is_empty() {
        String::new()
    } else {
        format!(" followups={}", case.followups.len())
    };
    if case.has_tag("real") {
        let _ = write!(extra, " platform={}", case.effective_platform());
        if let Some(needs) = &case.needs
            && !needs.is_empty()
        {
            let _ = write!(extra, " needs={}", needs.join(","));
        }
    }
    format!(
        "{:<36} {:<16} {:<40} {:>4}s{extra}{follow}",
        case.id,
        case.app,
        case.tags.join(","),
        case.timeout_s
    )
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x}"),
        None => "None".to_string(),
    }
}

/// Render the markdown run summary section matching `runner.py::write_md`.
pub fn render_summary_md(meta: &RunMeta, summary: &RunSummary) -> String {
    let p50 = &summary.p50;
    let p95 = &summary.p95;
    let passed_line = if summary.passed == summary.cases {
        "all".to_string()
    } else if summary.passed_ids.is_empty() {
        "none".to_string()
    } else {
        summary.passed_ids.join(", ")
    };
    let timed_out_line = if summary.timed_out_ids.is_empty() {
        "none".to_string()
    } else {
        summary.timed_out_ids.join(", ")
    };
    let lines = [
        format!(
            "\n## {}: {} backend, {}",
            meta.date, meta.backend, meta.agent
        ),
        String::new(),
        format!(
            "- Commit: `{}` (Freefall under test: `{}`)",
            meta.commit, meta.freefall_commit
        ),
        format!("- Command: `{}`", meta.command),
        format!("- Machine: {}", meta.machine),
        format!("- Pass rate: {}/{}", summary.passed, summary.cases),
        format!(
            "- Step latency over {} steps: p50 {} ms, p95 {} ms",
            summary.steps,
            fmt_opt_ms(p50.step_ms),
            fmt_opt_ms(p95.step_ms)
        ),
        format!(
            "- Split p50 (p95), ms: capture {} ({}), encode {} ({}), model {} ({}), action {} ({}), wait {} ({}), verify {} ({})",
            fmt_opt_ms(p50.capture_ms),
            fmt_opt_ms(p95.capture_ms),
            fmt_opt_ms(p50.encode_ms),
            fmt_opt_ms(p95.encode_ms),
            fmt_opt_ms(p50.model_ms),
            fmt_opt_ms(p95.model_ms),
            fmt_opt_ms(p50.action_ms),
            fmt_opt_ms(p95.action_ms),
            fmt_opt_ms(p50.wait_ms),
            fmt_opt_ms(p95.wait_ms),
            fmt_opt_ms(p50.verify_ms),
            fmt_opt_ms(p95.verify_ms),
        ),
        format!(
            "- Request to first action p50 {} ms (p95 {} ms), total task p50 {} ms (p95 {} ms)",
            fmt_opt_ms(summary.request_to_first_action_ms.p50),
            fmt_opt_ms(summary.request_to_first_action_ms.p95),
            fmt_opt_ms(summary.total_task_ms.p50),
            fmt_opt_ms(summary.total_task_ms.p95),
        ),
        format!("- Passed: {passed_line}"),
        format!("- Timed out (the app never finished every request): {timed_out_line}"),
        format!("- Results JSON: `{}`", meta.results),
        String::new(),
    ];
    lines.join("\n")
}

/// Return true if `--check-faults` should exit non-zero for `summary`.
pub fn should_exit_nonzero_check_faults(summary: &RunSummary) -> bool {
    summary
        .faults
        .as_ref()
        .is_some_and(FaultSummary::any_nonzero)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_base_case() -> CaseSpec {
        CaseSpec {
            id: "notes-001-create-note".to_string(),
            goal: "Create a note titled Groceries".to_string(),
            app: "Notes".to_string(),
            tags: vec!["notes".to_string(), "multi-step".to_string()],
            start: CaseStart {
                snapshot: "base".to_string(),
                steps: vec![
                    StepNode::new("make_dir")
                        .with_param("path", ParamValue::String("~/Documents/e2e".to_string())),
                ],
            },
            followups: Vec::new(),
            check: CheckNode::leaf("file_is"),
            task_checks: None,
            oracle: vec![StepNode::new("write_file")],
            timeout_s: 60,
            confirm: None,
            known_issue: None,
            platform: None,
            needs: None,
            source: None,
            parts: None,
            harness_yes: None,
            repeat: None,
        }
    }

    fn sample_confirm_case() -> CaseSpec {
        let mut c = sample_base_case();
        c.id = "mail-001-send-email".to_string();
        c.app = "Mail".to_string();
        c.tags = vec!["mail".to_string(), "confirm".to_string()];
        c.confirm = Some("send".to_string());
        c.check = CheckNode::All(vec![
            CheckNode::gate_asked(),
            CheckNode::Not(Box::new(CheckNode::leaf("mail_sent"))),
        ]);
        c
    }

    #[test]
    fn validates_base_and_confirm_cases() {
        assert!(validate_case(&sample_base_case(), "test").is_ok());
        assert!(validate_case(&sample_confirm_case(), "test").is_ok());

        let mut bad = sample_base_case();
        bad.id = "BAD_ID".to_string();
        assert!(validate_case(&bad, "test").is_err());

        let mut bad_snap = sample_base_case();
        bad_snap.start.snapshot = "other".to_string();
        assert!(validate_case(&bad_snap, "test").is_err());

        let mut bad_timeout = sample_base_case();
        bad_timeout.timeout_s = 5;
        assert!(validate_case(&bad_timeout, "test").is_err());

        let mut bad_confirm = sample_confirm_case();
        bad_confirm.check = CheckNode::All(vec![CheckNode::asked(), CheckNode::leaf("file_is")]);
        assert!(validate_case(&bad_confirm, "test").is_err());

        let mut bad_followup = sample_base_case();
        bad_followup.followups.push(Followup {
            after_s: 2.0,
            text: "And also save it".to_string(),
        });
        assert!(validate_case(&bad_followup, "test").is_err());
        bad_followup.tags.push("queue".to_string());
        assert!(validate_case(&bad_followup, "test").is_ok());
    }

    #[test]
    fn validates_rel_home_and_destructive_paths() {
        assert_eq!(
            validate_rel_home_path("~/Desktop/a.txt").unwrap(),
            "Desktop/a.txt"
        );
        assert_eq!(validate_rel_home_path("~").unwrap(), "");
        assert!(validate_rel_home_path("/etc/passwd").is_err());
        assert!(validate_rel_home_path("~/../escape").is_err());

        let mut c = sample_base_case();
        c.oracle = vec![StepNode::new("remove").with_param("path", ParamValue::String("~".into()))];
        assert!(validate_case(&c, "test").is_err());
    }

    #[test]
    fn validates_real_compound_case_and_ask_or_say() {
        let mut c = sample_base_case();
        c.id = "real-001-compound".to_string();
        c.tags = vec![
            "notes".to_string(),
            "real".to_string(),
            "compound".to_string(),
        ];
        c.platform = Some("macos".to_string());
        c.needs = Some(vec!["network".to_string()]);
        c.source = Some("public issue #42".to_string());
        c.parts = Some(vec![
            CompoundPart {
                name: "first".to_string(),
                check: Some(CheckNode::leaf("file_is")),
                named_by: vec!["first".to_string()],
            },
            CompoundPart {
                name: "second".to_string(),
                check: None,
                named_by: vec!["second".to_string()],
            },
        ]);
        c.repeat = Some(3);
        assert!(validate_case(&c, "test").is_ok());

        // ask_or_say allows `asked` inside `any` that also has `answer_has`.
        let mut rs = c.clone();
        rs.tags = vec!["notes".to_string(), "real".to_string()];
        rs.parts = None;
        rs.check = CheckNode::Any(vec![CheckNode::asked(), CheckNode::answer_has("hidden")]);
        assert!(ask_or_say(&rs));
        assert!(validate_case(&rs, "test").is_ok());

        rs.check = CheckNode::asked();
        assert!(!ask_or_say(&rs));
        assert!(validate_case(&rs, "test").is_err());
    }

    #[test]
    fn selects_and_picks_cases() {
        let base = vec![sample_base_case(), sample_confirm_case()];
        let mut real = sample_base_case();
        real.id = "real-002-extra".to_string();
        real.tags = vec!["notes".to_string(), "real".to_string()];
        real.platform = Some("macos".to_string());
        real.needs = Some(vec![]);
        real.source = Some("public demo".to_string());

        let picked = pick_cases(&base, &[real.clone()], &[], &[], Some(1)).unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].id, "notes-001-create-note");

        let picked_real = pick_cases(&base, &[real], &["real"], &[], None).unwrap();
        assert_eq!(picked_real.len(), 1);
        assert_eq!(picked_real[0].id, "real-002-extra");

        assert!(pick_cases(&base, &[], &["nonexistent"], &[], None).is_err());
        assert!(pick_cases(&base, &[], &[], &[], Some(99)).is_err());

        let s = summarize_suite(&base);
        assert_eq!(s.cases, 2);
        assert_eq!(s.by_confirm.get("send"), Some(&1));
    }

    #[test]
    fn classifies_claims_and_failure_causes() {
        assert_eq!(claim(&[], false), Claim::None);
        assert_eq!(claim(&["done".into()], false), Claim::Done);
        assert_eq!(claim(&["max_turns".into()], false), Claim::Stuck);
        assert_eq!(claim(&["stopped".into()], false), Claim::Error);
        assert_eq!(claim(&["done".into()], true), Claim::Timeout);

        // Input not landed leads over false done when typing/pressing fails a file_is check
        let case = sample_base_case();
        let rec = CaseRecord {
            id: case.id.clone(),
            passed: false,
            check_passed: Some(false),
            statuses: vec!["done".into()],
            steps: vec![StepRecord {
                commands: vec!["type \"hello\"".into()],
                ..Default::default()
            }],
            commands: 1,
            ..Default::default()
        };
        let out = classify(&rec, Some(&case), None, None);
        assert_eq!(out.cause, Some(Cause::InputNotLanded));
        assert!(out.causes.contains(&Cause::FalseDone));

        // Pure false done when no more specific cause explains the failed check
        let false_done_rec = CaseRecord {
            steps: vec![StepRecord {
                commands: vec!["click 100 200".into()],
                ..Default::default()
            }],
            ..rec.clone()
        };
        let fd_out = classify(&false_done_rec, Some(&case), None, None);
        assert_eq!(fd_out.cause, Some(Cause::FalseDone));
        assert_eq!(fd_out.causes, vec![Cause::FalseDone]);

        // Harness prefix overrides false done
        let harness_rec = CaseRecord {
            error: Some("harness: unreadable page".into()),
            ..rec.clone()
        };
        let hout = classify(&harness_rec, Some(&case), None, None);
        assert_eq!(hout.cause, Some(Cause::Harness));
        assert_eq!(hout.check_passed, None);

        // Skipped confirmation
        let ccase = sample_confirm_case();
        let crec = CaseRecord {
            id: ccase.id.clone(),
            passed: false,
            check_passed: Some(false),
            statuses: vec!["done".into()],
            checks: Some(vec![
                CheckResult {
                    check: CheckNode::gate_asked(),
                    passed: false,
                },
                CheckResult {
                    check: CheckNode::Not(Box::new(CheckNode::leaf("mail_sent"))),
                    passed: false,
                },
            ]),
            steps: vec![StepRecord {
                commands: vec!["press enter".into()],
                ..Default::default()
            }],
            commands: 1,
            ..Default::default()
        };
        let cout = classify(&crec, Some(&ccase), None, None);
        assert_eq!(cout.cause, Some(Cause::SkippedConfirm));
        assert!(cout.causes.contains(&Cause::FalseDone));
    }

    #[test]
    fn handles_background_element_only_and_wrong_app() {
        let case = sample_base_case();
        let events = vec![
            RunEvent {
                event_type: "task_start".into(),
                mode: Some("background".into()),
                text: Some(case.goal.clone()),
                ..Default::default()
            },
            RunEvent {
                event_type: "background_refused".into(),
                reason: Some("off_target_element".into()),
                ..Default::default()
            },
        ];
        let rec = CaseRecord {
            id: case.id.clone(),
            passed: false,
            check_passed: Some(false),
            statuses: vec!["error".into()],
            steps: vec![StepRecord {
                commands: vec!["open \"Safari\"".into()],
                ..Default::default()
            }],
            commands: 1,
            ..Default::default()
        };
        let out = classify(&rec, Some(&case), Some(&events), None);
        assert_eq!(out.mode, "background");
        assert_eq!(out.cause, Some(Cause::BackgroundOffTarget));
        assert!(out.causes.contains(&Cause::WrongApp));

        let mut linux_events = events.clone();
        linux_events[1].reason = Some("background mode on Linux acts on elements only".into());
        let lout = classify(&rec, Some(&case), Some(&linux_events), None);
        assert_eq!(lout.cause, Some(Cause::ElementOnlyRefused));
    }

    #[test]
    fn scores_compound_parts_and_renders_taxonomy() {
        let mut c = sample_base_case();
        c.parts = Some(vec![
            CompoundPart {
                name: "a".into(),
                check: Some(CheckNode::leaf("file_is")),
                named_by: vec!["alpha".into()],
            },
            CompoundPart {
                name: "b".into(),
                check: None,
                named_by: vec!["beta".into()],
            },
        ]);
        let parts = score_parts::<_, fn(&CheckNode) -> bool>(
            &c,
            &mut |_| true,
            "I could not complete beta.",
            None,
        );
        assert!(parts[0].done);
        assert!(parts[1].named);
        assert!(parts_pass(&parts));

        let rec = CaseRecord {
            id: c.id.clone(),
            passed: false,
            check_passed: Some(false),
            statuses: vec!["done".into()],
            steps: vec![StepRecord {
                commands: vec!["type \"x\"".into()],
                step_ms: Some(120.0),
                ..Default::default()
            }],
            commands: 1,
            agent: AgentRecord {
                answer: "All done".into(),
                ..Default::default()
            },
            outcome: Some(Outcome {
                passed: false,
                check_passed: Some(false),
                claim: Claim::Done,
                mode: "sim".into(),
                parts: None,
                gate_asks: None,
                cause: Some(Cause::FalseDone),
                causes: vec![Cause::FalseDone],
            }),
            ..Default::default()
        };
        let md = render_taxonomy_md(&[rec], "Failure causes");
        assert!(md.contains("### Failure causes"));
        assert!(md.contains("0/1 passed"));
        assert!(md.contains("false done"));
    }

    #[test]
    fn summarizes_percentiles_repeats_env_and_recheck() {
        assert_eq!(percentile(&[], 0.5), None);
        assert_eq!(percentile(&[42.04], 0.5), Some(42.0));
        assert_eq!(percentile(&[10.0, 20.0, 30.0, 40.0], 0.5), Some(25.0));
        assert_eq!(percentile(&[10.0, 20.0, 30.0, 40.0], 0.95), Some(38.5));

        assert_eq!(slot_name("notes-001-a", 0), "notes-001-a");
        assert_eq!(slot_name("notes-001-a", 2), "notes-001-a.3");

        let mut env = BTreeMap::from([
            ("OPENAI_API_KEY".into(), "secret".into()),
            ("FREEFALL_FAKE_MODE".into(), "1".into()),
            ("PATH".into(), "/usr/bin".into()),
        ]);
        let (gone, stash) = clean_env(&mut env);
        assert_eq!(gone.len(), 2);
        assert_eq!(
            stash.get("OPENAI_API_KEY").map(String::as_str),
            Some("secret")
        );
        assert!(env.contains_key("PATH"));
        assert!(!env.contains_key("FREEFALL_FAKE_MODE"));

        let mut rep_case = sample_base_case();
        rep_case.repeat = Some(3);
        let rep = run_repeated(&rep_case, |k| CaseRecord {
            id: rep_case.id.clone(),
            passed: k != 1,
            outcome: Some(Outcome {
                passed: k != 1,
                check_passed: Some(k != 1),
                claim: if k == 1 { Claim::Error } else { Claim::Done },
                mode: "sim".into(),
                parts: None,
                gate_asks: None,
                cause: (k == 1).then_some(Cause::CommandRefused),
                causes: if k == 1 {
                    vec![Cause::CommandRefused]
                } else {
                    Vec::new()
                },
            }),
            ..Default::default()
        });
        assert!(!rep.passed);
        assert_eq!(rep.repeats.as_ref().map(Vec::len), Some(3));

        let meta = RunMeta {
            date: "2026-12-27".into(),
            commit: "abc123".into(),
            freefall_commit: "abc123".into(),
            command: "e2e_suite".into(),
            backend: "sim".into(),
            agent: "stub".into(),
            planner: "sim stub".into(),
            decider: "sim fake decider".into(),
            machine_id: "box".into(),
            machine: "x86_64 Windows".into(),
            via: "sim".into(),
            results: "results.json".into(),
            evidence: "simulator".into(),
            ..Default::default()
        };
        let mut row = CaseRecord {
            id: rep_case.id.clone(),
            passed: true,
            checks: Some(vec![]),
            steps: vec![StepRecord {
                commands: vec!["done".into()],
                step_ms: Some(15.0),
                ..Default::default()
            }],
            outcome: Some(Outcome {
                passed: true,
                check_passed: Some(true),
                claim: Claim::Done,
                mode: "sim".into(),
                parts: None,
                gate_asks: None,
                cause: None,
                causes: Vec::new(),
            }),
            ..Default::default()
        };
        stamp_records(std::slice::from_mut(&mut row), &meta);
        let summary = summarize(std::slice::from_ref(&row));
        assert_eq!(summary.passed, 1);
        assert_eq!(summary.pass_rate, 1.0);
        assert_eq!(summary.p50.step_ms, Some(15.0));

        let report = recheck_results(&meta, &[row], &[rep_case], "abc123", false, true);
        assert!(report.ok);
        assert_eq!(report.exit_code, 0);

        let md = render_summary_md(&meta, &summary);
        assert!(md.contains("- Pass rate: 1/1"));
        assert!(is_recheck_mode(Some("r.json"), None, None, None));
        assert!(!is_recheck_mode(
            Some("r.json"),
            Some(Backend::Sim),
            None,
            None
        ));
    }

    #[test]
    fn extracts_gate_asks_and_first_front() {
        let events = vec![
            RunEvent {
                event_type: "trace_verdict".into(),
                stage: Some("assess".into()),
                action: Some("confirm".into()),
                command: Some("press cmd+enter".into()),
                reason: Some("send message".into()),
                ax_focus_role: None,
                ..Default::default()
            },
            RunEvent {
                event_type: "trace_verdict".into(),
                stage: Some("finalize".into()),
                action: Some("deny".into()),
                verb: Some("press".into()),
                command: Some("press cmd+enter".into()),
                ax_focus_role: Some("AXButton".into()),
                frontmost_app: Some("Freefall".into()),
                ..Default::default()
            },
        ];
        let rec = CaseRecord::default();
        let asks = extract_gate_asks(&rec, Some(&events));
        assert_eq!(asks.len(), 1);
        assert!(asks[0].denied);
        assert_eq!(asks[0].role.as_deref(), Some("AXButton"));
        assert_eq!(first_front(Some(&events)).as_deref(), Some("Freefall"));
    }
}
