//! Portable named desktop routine steps from an acknowledged task.
//!
//! Pure-Rust rewrite of Freefall's `freefall/tasks/routines.py`. Never
//! serializes a raw command line or accessibility field value; only stores
//! the original request, target app name, and portable `(action, role, label, word)`
//! references validated against live element tables at replay time.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum number of steps allowed in a saved routine.
pub const MAX_STEPS: usize = 40;
/// Maximum character length of a routine request string.
pub const MAX_REQUEST_CHARS: usize = 512;
/// Maximum character length of a routine target application name.
pub const MAX_TARGET_CHARS: usize = 256;
/// Maximum character length of a step element label.
pub const MAX_LABEL_CHARS: usize = 200;
/// Maximum character length of a search word referenced from a request.
pub const MAX_WORD_CHARS: usize = 40;
/// Maximum character length allowed when re-parsing a `type #N "..."` line.
pub const MAX_TYPE_CHARS: usize = 2_000;
/// Maximum character span inspected by [`redact_with_secrets`].
pub const MAX_REDACT_SCAN: usize = 64 * 1024;
/// Replacement marker used by [`redact`].
pub const REDACT_MARK: &str = "[redacted]";

const MIN_SECRET_LEN: usize = 8;
const CUT_SECRET_LEN: usize = 12;

const SECRET_ENV_SUFFIXES: &[&str] = &["_API_KEY", "_KEY", "_TOKEN", "_SECRET"];

/// Accessibility roles a routine may record and replay.
pub const ACTIONABLE: &[&str] = &[
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXTab",
    "AXTextField",
    "AXSecureTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXCell",
    "AXRow",
    "AXSlider",
    "AXIncrementor",
    "AXColorWell",
    // Bare roles reported by the Windows/Linux Rust clients.
    "button",
    "field",
    "link",
    "tab",
    "menuitem",
    "cell",
    "row",
    "checkbox",
    "radio",
    "combobox",
    "slider",
];

/// Input roles eligible for the fast path and portable typing replay.
pub const FAST_INPUT_ROLES: &[&str] = &["AXTextField", "AXSearchField"];

/// Ordered keys checked to derive an element's visible name.
pub const NAME_KEYS: &[&str] = &["title", "label", "placeholder", "help", "id"];

/// Command verbs that mutate the outside world.
pub const MUTATING_VERBS: &[&str] = &[
    "click", "double", "drag", "type", "press", "hold", "scroll", "open", "copy", "el_press",
    "el_type", "el_focus",
];

/// Element-referencing command verbs.
const ELEMENT_VERBS: &[&str] = &["el_press", "el_type", "el_focus", "el_point"];

/// A routine this build cannot replay, naming the entry and the reason.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct RoutineError(pub String);

impl RoutineError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// Action kind carried by a [`Step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepAction {
    Press,
    Focus,
    Type,
    Plan,
}

impl StepAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Press => "press",
            Self::Focus => "focus",
            Self::Type => "type",
            Self::Plan => "plan",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "press" => Some(Self::Press),
            "focus" => Some(Self::Focus),
            "type" => Some(Self::Type),
            "plan" => Some(Self::Plan),
            _ => None,
        }
    }
}

/// Dynamic JSON-like value used for strict, Python-parity routine deserialization
/// without requiring `serde_json` in `skystrike-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<RawValue>),
    Object(BTreeMap<String, RawValue>),
}

impl RawValue {
    /// Python-style type name reported in validation error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Str(_) => "str",
            Self::List(_) => "list",
            Self::Object(_) => "dict",
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[RawValue]> {
        match self {
            Self::List(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, RawValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }
}

/// Accessibility element record used by routine recording and replay.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineElement {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default)]
    pub w: i32,
    #[serde(default)]
    pub h: i32,
}

impl RoutineElement {
    /// Minimal element carrying only `role` and `title` (used when validating stored steps).
    pub fn with_role_title(role: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            title: Some(title.into()),
            ..Self::default()
        }
    }
}

/// Numbered accessibility element table for a single frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineElementTable {
    pub table: String,
    pub frame_seq: i64,
    pub width: u32,
    pub height: u32,
    pub elements: BTreeMap<usize, RoutineElement>,
    #[serde(default)]
    pub truncated: bool,
}

impl RoutineElementTable {
    pub fn new(
        table: impl Into<String>,
        frame_seq: i64,
        width: u32,
        height: u32,
        elements: BTreeMap<usize, RoutineElement>,
        truncated: bool,
    ) -> Self {
        Self {
            table: table.into(),
            frame_seq,
            width,
            height,
            elements,
            truncated,
        }
    }

    pub fn get(&self, id: usize) -> Option<&RoutineElement> {
        self.elements.get(&id)
    }
}

/// Parsed command representation used by [`Recording::acknowledge`] and [`Step::resolve`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutineCommand {
    pub verb: String,
    pub raw: String,
    pub element_id: Option<usize>,
    pub element: Option<RoutineElement>,
    pub table: Option<String>,
    pub text: Option<String>,
    pub button: Option<String>,
    pub count: Option<u8>,
    pub dictation_id: Option<String>,
}

impl RoutineCommand {
    /// Creates a mutating command with no element reference (e.g. keyboard combo, bare click).
    pub fn bare(verb: impl Into<String>, raw: impl Into<String>) -> Self {
        Self {
            verb: verb.into(),
            raw: raw.into(),
            element_id: None,
            element: None,
            table: None,
            text: None,
            button: None,
            count: None,
            dictation_id: None,
        }
    }

    /// Creates a coordinate click command (`click X Y button xN`).
    pub fn click(raw: impl Into<String>, button: impl Into<String>, count: u8) -> Self {
        Self {
            verb: "click".into(),
            raw: raw.into(),
            element_id: None,
            element: None,
            table: None,
            text: None,
            button: Some(button.into()),
            count: Some(count),
            dictation_id: None,
        }
    }

    /// Creates an element command (`el_press`, `el_focus`, or `el_type`).
    pub fn element(
        verb: impl Into<String>,
        raw: impl Into<String>,
        element_id: usize,
        element: RoutineElement,
        table: Option<String>,
        text: Option<String>,
    ) -> Self {
        Self {
            verb: verb.into(),
            raw: raw.into(),
            element_id: Some(element_id),
            element: Some(element),
            table,
            text,
            button: None,
            count: None,
            dictation_id: None,
        }
    }
}

/// Returns the element attached to an element-referencing command, if any.
pub fn command_element(cmd: &RoutineCommand) -> Option<&RoutineElement> {
    if ELEMENT_VERBS.contains(&cmd.verb.as_str()) {
        cmd.element.as_ref()
    } else {
        None
    }
}

/// Returns the element's visible name: first non-empty of `title`, `label`, `placeholder`,
/// `help`, then `id`.
pub fn element_name(el: &RoutineElement) -> &str {
    for candidate in [
        el.title.as_deref(),
        el.label.as_deref(),
        el.placeholder.as_deref(),
        el.help.as_deref(),
        el.id.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let trimmed = candidate.trim();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    ""
}

/// Returns every non-empty name key on `el`, falling back to `ancestor` when none is present.
pub fn element_names(el: &RoutineElement) -> Vec<&str> {
    let mut out = Vec::new();
    for candidate in [
        el.title.as_deref(),
        el.label.as_deref(),
        el.placeholder.as_deref(),
        el.help.as_deref(),
        el.id.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let trimmed = candidate.trim();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
    }
    if out.is_empty()
        && let Some(anc) = el.ancestor.as_deref()
    {
        let trimmed = anc.trim();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
    }
    out
}

/// Returns the trimmed dialog/sheet/alert text surrounding `el`, or `""`.
pub fn element_dialog(el: &RoutineElement) -> &str {
    el.dialog.as_deref().map(str::trim).unwrap_or("")
}

/// Returns `true` if `verb` mutates external desktop state.
pub fn is_mutating(verb: &str) -> bool {
    MUTATING_VERBS.contains(&verb)
}

/// Returns `true` if `role` is an actionable role a routine can replay.
pub fn is_actionable(role: &str) -> bool {
    ACTIONABLE.contains(&role)
}

/// Double-quotes `text` using Freefall's line-grammar escapes.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// A portable routine step referencing an element by `(role, label)` and optional
/// 1-based request word index for `type` steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub action: StepAction,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word: Option<usize>,
}

impl Step {
    /// Creates a bare handoff step (`{"action": "plan"}`).
    pub fn plan() -> Self {
        Self {
            action: StepAction::Plan,
            role: String::new(),
            label: String::new(),
            word: None,
        }
    }

    /// Creates a step with explicit action, role, label, and optional 1-based word index.
    pub fn new(
        action: StepAction,
        role: impl Into<String>,
        label: impl Into<String>,
        word: Option<usize>,
    ) -> Self {
        Self {
            action,
            role: role.into(),
            label: label.into(),
            word,
        }
    }

    /// Serializes this step to its canonical wire object matching Freefall's `Step.payload()`.
    pub fn payload(&self) -> BTreeMap<String, RawValue> {
        let mut map = BTreeMap::new();
        map.insert("action".into(), RawValue::Str(self.action.as_str().into()));
        if self.action == StepAction::Plan && self.role.is_empty() {
            return map;
        }
        map.insert("role".into(), RawValue::Str(self.role.clone()));
        map.insert("label".into(), RawValue::Str(self.label.clone()));
        if let Some(word) = self.word {
            map.insert("word".into(), RawValue::Int(word as i64));
        }
        map
    }

    /// Strictly validates and parses a step object from `data`.
    pub fn read(data: &RawValue, request: &str, where_ctx: &str) -> Result<Self, RoutineError> {
        Self::read_with_secrets(data, request, where_ctx, &[])
    }

    /// Strictly validates and parses a step object with extra secret values for redaction checks.
    pub fn read_with_secrets(
        data: &RawValue,
        request: &str,
        where_ctx: &str,
        extra_secrets: &[&str],
    ) -> Result<Self, RoutineError> {
        let Some(obj) = data.as_object() else {
            return Err(RoutineError::new(format!(
                "{where_ctx}: expected an object, not {}",
                data.type_name()
            )));
        };

        if obj.len() == 1 && obj.get("action").and_then(RawValue::as_str) == Some("plan") {
            return Ok(Self::plan());
        }

        let action_raw = obj.get("action");
        let action = match action_raw.and_then(RawValue::as_str) {
            Some(s) => match StepAction::parse(s) {
                Some(a) => a,
                None => {
                    return Err(RoutineError::new(format!(
                        "{where_ctx}: unknown action '{}'; a step is press, focus, type or plan",
                        s
                    )));
                }
            },
            None => {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: unknown action {}; a step is press, focus, type or plan",
                    repr_raw(action_raw)
                )));
            }
        };

        let role_raw = obj.get("role");
        let role = match role_raw.and_then(RawValue::as_str) {
            Some(r) if is_actionable(r) => r,
            _ => {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: role {} is not one a routine can replay",
                    repr_raw(role_raw)
                )));
            }
        };

        let label = match obj.get("label").and_then(RawValue::as_str) {
            Some(l) if public_line_with_secrets(l, MAX_LABEL_CHARS, extra_secrets) => l,
            _ => {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: the label must be 1-{MAX_LABEL_CHARS} printable characters with nothing secret in it"
                )));
            }
        };

        let word = match obj.get("word") {
            Some(RawValue::Int(n)) if *n >= 0 => Some(*n as usize),
            _ => None,
        };
        let step = Self::new(action, role, label, word);

        if action == StepAction::Type {
            let synth = RoutineElement::with_role_title(role, label);
            if !is_search_field(&synth) {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: '{label}' is not a search field, so a typed word cannot be replayed"
                )));
            }
            let word_idx = match obj.get("word") {
                Some(RawValue::Int(n)) => Some(*n),
                _ => None,
            };
            extract_word_i64(request, word_idx)
                .map_err(|exc| RoutineError::new(format!("{where_ctx}: {exc}")))?;
        } else if obj.contains_key("word") {
            return Err(RoutineError::new(format!(
                "{where_ctx}: only a type step carries a word"
            )));
        }

        let canonical = step.payload();
        if obj != &canonical {
            let extra: Vec<String> = obj
                .keys()
                .filter(|k| !canonical.contains_key(*k))
                .map(|k| format!("'{k}'"))
                .collect();
            let detail = if extra.is_empty() {
                "the step does not say what it does".to_string()
            } else {
                format!("unexpected field {}", extra.join(", "))
            };
            return Err(RoutineError::new(format!("{where_ctx}: {detail}")));
        }

        Ok(step)
    }

    /// Rebuilds an element command for exactly one enabled target in `table`.
    ///
    /// Returns `None` for `plan` steps, truncated tables, missing/ambiguous matches,
    /// disabled controls, dialog controls, blind dialog answers, or non-search `type` targets.
    pub fn resolve(&self, table: &RoutineElementTable, request: &str) -> Option<RoutineCommand> {
        if self.action == StepAction::Plan || table.truncated {
            return None;
        }
        let mut matches = table
            .elements
            .iter()
            .filter(|(_, el)| el.role == self.role && element_name(el) == self.label);
        let (&n, el) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        if el.enabled == Some(false) || !element_dialog(el).is_empty() || is_blind_dialog(el) {
            return None;
        }
        if n == 0 {
            return None;
        }

        let (verb, line, text) = match self.action {
            StepAction::Press => ("el_press", format!("press #{n}"), None),
            StepAction::Focus => ("el_focus", format!("focus #{n}"), None),
            StepAction::Type => {
                if !is_search_field(el) {
                    return None;
                }
                let word = extract_word(request, self.word).ok()?;
                if word.is_empty() || word.chars().count() > MAX_TYPE_CHARS {
                    return None;
                }
                let line = format!("type #{n} {}", quote(&word));
                ("el_type", line, Some(word))
            }
            StepAction::Plan => return None,
        };

        Some(RoutineCommand::element(
            verb,
            line,
            n,
            el.clone(),
            Some(table.table.clone()),
            text,
        ))
    }
}

/// A validated, replayable desktop routine consisting of request, target, and portable steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Routine {
    pub request: String,
    pub target: String,
    pub steps: Vec<Step>,
}

impl Routine {
    pub fn new(request: impl Into<String>, target: impl Into<String>, steps: Vec<Step>) -> Self {
        Self {
            request: request.into(),
            target: target.into(),
            steps,
        }
    }

    /// Serializes this routine to its canonical wire object matching Freefall's `Routine.payload()`.
    pub fn payload(&self) -> BTreeMap<String, RawValue> {
        let mut map = BTreeMap::new();
        map.insert("request".into(), RawValue::Str(self.request.clone()));
        map.insert("target".into(), RawValue::Str(self.target.clone()));
        map.insert(
            "steps".into(),
            RawValue::List(
                self.steps
                    .iter()
                    .map(|step| RawValue::Object(step.payload()))
                    .collect(),
            ),
        );
        map
    }

    /// Strictly validates and parses a routine object from `data`.
    pub fn read(data: &RawValue, where_ctx: &str) -> Result<Self, RoutineError> {
        Self::read_with_secrets(data, where_ctx, &[])
    }

    /// Strictly validates and parses a routine object with extra secret values for redaction checks.
    pub fn read_with_secrets(
        data: &RawValue,
        where_ctx: &str,
        extra_secrets: &[&str],
    ) -> Result<Self, RoutineError> {
        let Some(obj) = data.as_object() else {
            return Err(RoutineError::new(format!(
                "{where_ctx}: a plan holds exactly request, target and steps"
            )));
        };
        if obj.len() != 3
            || !obj.contains_key("request")
            || !obj.contains_key("target")
            || !obj.contains_key("steps")
        {
            return Err(RoutineError::new(format!(
                "{where_ctx}: a plan holds exactly request, target and steps"
            )));
        }

        let request = match obj.get("request").and_then(RawValue::as_str) {
            Some(r) if public_line_with_secrets(r, MAX_REQUEST_CHARS, extra_secrets) => r,
            _ => {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: the request must be 1-{MAX_REQUEST_CHARS} printable characters with nothing secret in it"
                )));
            }
        };
        if any_sensitive_reading_normalized(&normalize(request)) {
            return Err(RoutineError::new(format!(
                "{where_ctx}: the request reads like it holds a secret, so it is never saved"
            )));
        }
        let target = match obj.get("target").and_then(RawValue::as_str) {
            Some(t) if public_line_with_secrets(t, MAX_TARGET_CHARS, extra_secrets) => t,
            _ => {
                return Err(RoutineError::new(format!(
                    "{where_ctx}: the target must be 1-{MAX_TARGET_CHARS} printable characters with nothing secret in it"
                )));
            }
        };
        let Some(raw_steps) = obj.get("steps").and_then(RawValue::as_list) else {
            return Err(RoutineError::new(format!(
                "{where_ctx}: a plan needs 1-{MAX_STEPS} steps"
            )));
        };
        if raw_steps.is_empty() || raw_steps.len() > MAX_STEPS {
            return Err(RoutineError::new(format!(
                "{where_ctx}: a plan needs 1-{MAX_STEPS} steps"
            )));
        }

        let mut steps = Vec::with_capacity(raw_steps.len());
        for (idx, raw_step) in raw_steps.iter().enumerate() {
            let step_where = format!("{where_ctx} step {}", idx + 1);
            steps.push(Step::read_with_secrets(
                raw_step,
                request,
                &step_where,
                extra_secrets,
            )?);
        }

        Ok(Self::new(request, target, steps))
    }
}

/// Captures acknowledged commands during a task and produces a candidate [`Routine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recording {
    pub request: String,
    pub target: String,
    pub steps: Vec<Step>,
    pub eligible: bool,
}

impl Recording {
    pub fn new(request: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            request: request.into(),
            target: target.into(),
            steps: Vec::new(),
            eligible: true,
        }
    }

    /// Records one acknowledged command (and optional element hit under a pointer coordinate).
    pub fn acknowledge(&mut self, cmd: &RoutineCommand, hit: Option<&RoutineElement>) {
        if !self.eligible || !is_mutating(&cmd.verb) {
            return;
        }
        if self.steps.len() >= MAX_STEPS || cmd.verb == "type" || cmd.dictation_id.is_some() {
            // Do not save a partial task, dictation, or typing into unknown focus.
            self.eligible = false;
            return;
        }

        let mut el = command_element(cmd);
        let mut action = if el.is_some() {
            cmd.verb.strip_prefix("el_").unwrap_or(cmd.verb.as_str())
        } else {
            "plan"
        };
        if hit.is_some() {
            el = hit;
        }
        if cmd.verb == "click" && cmd.button.as_deref() == Some("left") && cmd.count == Some(1) {
            el = hit;
            action = "press";
        }

        let mut word = None;
        if cmd.verb == "el_type" {
            // Refer to a word the user supplied; never copy the model's typed text.
            let Some(target_el) = el else {
                self.eligible = false;
                return;
            };
            if !is_search_field(target_el) {
                self.eligible = false;
                return;
            }
            let Some(typed) = cmd.text.as_deref() else {
                self.eligible = false;
                return;
            };
            let Some(pos) = self.request.split_whitespace().position(|w| w == typed) else {
                self.eligible = false;
                return;
            };
            let index = pos + 1;
            if extract_word(&self.request, Some(index)).is_err() {
                self.eligible = false;
                return;
            }
            word = Some(index);
        }

        match el {
            Some(target_el)
                if is_actionable(&target_el.role)
                    && !element_name(target_el).is_empty()
                    && element_dialog(target_el).is_empty()
                    && !is_blind_dialog(target_el) =>
            {
                let Some(step_action) = StepAction::parse(action) else {
                    self.steps.push(Step::plan());
                    return;
                };
                self.steps.push(Step::new(
                    step_action,
                    target_el.role.clone(),
                    element_name(target_el),
                    word,
                ));
            }
            _ => {
                // Never reuse bare coordinates or key sequences.
                self.steps.push(Step::plan());
            }
        }
    }

    /// Returns a portable [`Routine`] if `status == "done"` and every safety invariant holds.
    pub fn candidate(&self, status: &str) -> Option<Routine> {
        self.candidate_with_secrets(status, &[])
    }

    /// Same as [`Self::candidate`] with extra secret values checked during redaction.
    pub fn candidate_with_secrets(&self, status: &str, extra_secrets: &[&str]) -> Option<Routine> {
        if status != "done"
            || !self.eligible
            || self.steps.is_empty()
            || !valid_goal_with_secrets(&self.request, &self.target, extra_secrets)
        {
            return None;
        }
        if !self.steps.iter().all(|s| {
            s.role.is_empty() || public_line_with_secrets(&s.label, MAX_LABEL_CHARS, extra_secrets)
        }) {
            return None;
        }
        Some(Routine::new(
            self.request.clone(),
            self.target.clone(),
            self.steps.clone(),
        ))
    }
}

/// Validates that `request` and `target` are safe, printable, non-secret routine goals.
pub fn valid_goal(request: &str, target: &str) -> bool {
    valid_goal_with_secrets(request, target, &[])
}

/// Validates `request` and `target` with additional secret values to reject.
pub fn valid_goal_with_secrets(request: &str, target: &str, extra_secrets: &[&str]) -> bool {
    public_line_with_secrets(request, MAX_REQUEST_CHARS, extra_secrets)
        && public_line_with_secrets(target, MAX_TARGET_CHARS, extra_secrets)
        && !any_sensitive_reading_normalized(&normalize(request))
}

/// Returns `true` when `value` is 1..=`limit` printable characters, non-blank, and unredacted.
pub fn public_line(value: &str, limit: usize) -> bool {
    public_line_with_secrets(value, limit, &[])
}

/// Same as [`public_line`] with additional secret values checked during redaction.
pub fn public_line_with_secrets(value: &str, limit: usize, extra_secrets: &[&str]) -> bool {
    let char_len = value.chars().count();
    char_len > 0
        && char_len <= limit
        && !value.trim().is_empty()
        && is_python_printable(value)
        && redact_with_secrets(value, extra_secrets) == value
}

/// Returns `true` when `el` is an ordinary non-dialog search field safe for fast typing.
pub fn is_search_field(el: &RoutineElement) -> bool {
    fast_field(el)
        && (el.role == "AXSearchField" || contains_ascii_ignore_case(element_name(el), "search"))
}

/// Returns `true` when a non-AX element's label looks like a generic dialog confirmation button.
pub fn is_blind_dialog(el: &RoutineElement) -> bool {
    !el.role.starts_with("AX") && dialog_answer_regex().is_match(element_name(el))
}

/// Returns `true` if `el` is an ordinary named text field the fast path may act on.
pub fn fast_field(el: &RoutineElement) -> bool {
    if !FAST_INPUT_ROLES.contains(&el.role.as_str()) {
        return false;
    }
    if contains_ascii_ignore_case(&el.role, "secure")
        || el
            .subrole
            .as_deref()
            .is_some_and(|s| contains_ascii_ignore_case(s, "secure"))
    {
        return false;
    }
    if element_name(el).is_empty() || !element_dialog(el).is_empty() {
        return false;
    }
    let names = element_names(el);
    !names.is_empty() && names.iter().all(|n| fast_name_ok(n))
}

/// Extracts and validates the 1-based plain search term at `index` inside `request`.
pub fn extract_word(request: &str, index: Option<usize>) -> Result<String, RoutineError> {
    extract_word_i64(request, index.map(|i| i as i64))
}

fn extract_word_i64(request: &str, index: Option<i64>) -> Result<String, RoutineError> {
    let Some(idx) = index.filter(|&i| i >= 1) else {
        return Err(RoutineError::new("invalid routine word"));
    };
    let Some(word) = request.split_whitespace().nth((idx - 1) as usize) else {
        return Err(RoutineError::new("invalid routine word"));
    };
    if word.chars().count() > MAX_WORD_CHARS
        || !word.chars().all(char::is_alphabetic)
        || !fast_name_ok(word)
    {
        return Err(RoutineError::new("not a plain search term"));
    }
    Ok(word.to_string())
}

/// Returns `true` only for a field name the fast path understands and that names nothing sensitive.
pub fn fast_name_ok(text: &str) -> bool {
    let n = normalize(text);
    let mut letter_count = 0usize;
    let mut has_latin = false;
    let mut has_cyrillic = false;
    for ch in n.chars() {
        if is_decimal_digit(ch) {
            return false;
        }
        if ch.is_alphabetic() {
            letter_count += 1;
            match known_script(ch) {
                Some(KnownScript::Latin) => has_latin = true,
                Some(KnownScript::Cyrillic) => has_cyrillic = true,
                Some(_) => {}
                None => return false,
            }
        }
    }
    if letter_count < 2 || (has_latin && has_cyrillic) {
        return false;
    }
    if is_risky_normalized(&n) {
        return false;
    }
    !any_sensitive_reading_normalized(&n)
}

fn any_sensitive_reading_normalized(n: &str) -> bool {
    if is_sensitive_field(n) {
        return true;
    }
    if n.is_ascii() {
        return false;
    }
    let s = strip_marks(n);
    if s != n && is_sensitive_field(&s) {
        return true;
    }
    let n_look = map_lookalikes(n);
    if n_look != n && is_sensitive_field(&n_look) {
        return true;
    }
    let s_look = map_lookalikes(&s);
    s_look != s && s_look != n_look && s_look != n && is_sensitive_field(&s_look)
}

/// Returns the four safety readings of `text`: normalized, marks-stripped,
/// and both with Cyrillic/Greek homoglyphs folded to Latin.
pub fn readings(text: &str) -> [String; 4] {
    let n = normalize(text);
    let s = strip_marks(&n);
    let n_look = map_lookalikes(&n);
    let s_look = map_lookalikes(&s);
    [n, s, n_look, s_look]
}

/// Returns `true` if `text` matches Freefall's `SENSITIVE_FIELD` pattern.
pub fn is_sensitive_field(text: &str) -> bool {
    sensitive_field_regex().is_match(text)
}

/// Returns `true` if `text` matches Freefall's offline risk heuristics.
pub fn is_risky(text: &str) -> bool {
    is_risky_normalized(&normalize(text))
}

fn is_risky_normalized(normalized: &str) -> bool {
    let n = if normalized.contains('_') {
        Cow::Owned(normalized.replace('_', " "))
    } else {
        Cow::Borrowed(normalized)
    };
    if match_risky(&n) {
        return true;
    }
    if n.is_ascii() {
        return false;
    }
    let n_look = map_lookalikes(&n);
    if n_look != n.as_ref() && match_risky(&n_look) {
        return true;
    }
    let stripped_source = match replace_all_plain_if_matched(marked_safe_regex(), &n, " ") {
        Some(replaced) => Cow::Owned(replaced),
        None => Cow::Borrowed(n.as_ref()),
    };
    let s = strip_marks(&stripped_source);
    if s != n.as_ref() {
        if match_risky(&s) {
            return true;
        }
        let s_look = map_lookalikes(&s);
        if s_look != s && s_look != n_look && match_risky(&s_look) {
            return true;
        }
    }
    false
}

/// Normalizes text for safety checks: compatibility-folds common characters,
/// drops invisible format characters, and casefolds.
pub fn normalize(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_invisible_char(ch) {
            continue;
        }
        match ch {
            '\u{fb00}' => out.push_str("ff"),
            '\u{fb01}' => out.push_str("fi"),
            '\u{fb02}' => out.push_str("fl"),
            '\u{fb03}' => out.push_str("ffi"),
            '\u{fb04}' => out.push_str("ffl"),
            '\u{3000}' => out.push(' '),
            '\u{ff01}'..='\u{ff5e}' => {
                let ascii = (ch as u32 - 0xff01 + 0x21) as u8 as char;
                out.push(ascii.to_ascii_lowercase());
            }
            'ß' => out.push_str("ss"),
            other => {
                if let Some(mapped) = fold_math_alpha(other) {
                    out.push(mapped.to_ascii_lowercase());
                } else {
                    for lc in other.to_lowercase() {
                        out.push(lc);
                    }
                }
            }
        }
    }
    out
}

/// Strips combining marks and folds common precomposed Latin accents so
/// visually identical tokens like `SUBMİT` match `submit`.
pub fn strip_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        out.push(strip_latin_accent(ch));
    }
    out
}

/// Redacts configured secret environment variables, URL credentials, and common token shapes.
pub fn redact(text: &str) -> String {
    redact_with_secrets(text, &[])
}

/// Redacts configured secret environment variables, `extra_secrets`, URL credentials,
/// and common token shapes from `text`, keeping at most [`MAX_REDACT_SCAN`] bytes.
pub fn redact_with_secrets(text: &str, extra_secrets: &[&str]) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = truncate_utf8_prefix(text, MAX_REDACT_SCAN).to_string();
    let values = collect_secret_values(extra_secrets);
    if !values.is_empty() {
        let mut folded = out.to_lowercase();
        for value in &values {
            let low = value.to_lowercase();
            if folded.contains(&low) {
                out = replace_case_insensitive(&out, value, REDACT_MARK);
                folded = out.to_lowercase();
            }
        }
        for value in &values {
            if is_key_shaped(value) {
                let head = &value[..CUT_SECRET_LEN];
                let tail = &value[value.len() - CUT_SECRET_LEN..];
                if out.contains(head) || out.contains(tail) {
                    out = scrub_cut(&out, value);
                }
            }
        }
    }
    if out.contains("://") {
        out = scrub_url_credentials(&out);
    }
    for (rx, repl) in redact_patterns() {
        if let Some(replaced) = replace_all_group1_if_matched(rx, &out, repl) {
            out = replaced;
        }
    }
    if let Some(replaced) = scrub_header_key_values_if_matched(&out) {
        out = replaced;
    }
    out
}

fn replace_all_plain_if_matched(rx: &Regex, text: &str, replacement: &str) -> Option<String> {
    let mut out: Option<String> = None;
    let mut cursor = 0;
    for m in rx.find_iter(text) {
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[cursor..m.start()]);
        buf.push_str(replacement);
        cursor = m.end();
    }
    if let Some(mut buf) = out {
        buf.push_str(&text[cursor..]);
        Some(buf)
    } else {
        None
    }
}

fn replace_all_group1_if_matched(rx: &Regex, text: &str, suffix: &str) -> Option<String> {
    let mut out: Option<String> = None;
    let mut cursor = 0;
    for caps in rx.captures_iter(text) {
        let Some(whole) = caps.get_match() else {
            continue;
        };
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[cursor..whole.start()]);
        if let Some(g1) = caps.get_group(1) {
            buf.push_str(&text[g1.start..g1.end]);
        }
        buf.push_str(suffix);
        cursor = whole.end();
    }
    if let Some(mut buf) = out {
        buf.push_str(&text[cursor..]);
        Some(buf)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn repr_raw(val: Option<&RawValue>) -> String {
    match val {
        None | Some(RawValue::Null) => "None".into(),
        Some(RawValue::Bool(true)) => "True".into(),
        Some(RawValue::Bool(false)) => "False".into(),
        Some(RawValue::Int(n)) => n.to_string(),
        Some(RawValue::Str(s)) => format!("'{s}'"),
        Some(RawValue::List(_)) => "[...]".into(),
        Some(RawValue::Object(_)) => "{...}".into(),
    }
}

fn is_invisible_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{17b4}'
            | '\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
    )
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036f}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

fn is_python_printable(s: &str) -> bool {
    s.chars().all(|ch| {
        if ch.is_control() || is_invisible_char(ch) {
            return false;
        }
        !matches!(
            ch,
            '\u{00a0}' | '\u{1680}' | '\u{2000}'
                ..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
        )
    })
}

fn is_decimal_digit(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(
            ch,
            '\u{0660}'..='\u{0669}'
                | '\u{06f0}'..='\u{06f9}'
                | '\u{0966}'..='\u{096f}'
                | '\u{09e6}'..='\u{09ef}'
                | '\u{0a66}'..='\u{0a6f}'
                | '\u{0ae6}'..='\u{0aef}'
                | '\u{0b66}'..='\u{0b6f}'
                | '\u{0be6}'..='\u{0bef}'
                | '\u{0c66}'..='\u{0c6f}'
                | '\u{0ce6}'..='\u{0cef}'
                | '\u{0d66}'..='\u{0d6f}'
                | '\u{0e50}'..='\u{0e59}'
                | '\u{0ed0}'..='\u{0ed9}'
                | '\u{0f20}'..='\u{0f29}'
                | '\u{ff10}'..='\u{ff19}'
        )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KnownScript {
    Latin,
    Cyrillic,
    Arabic,
    Devanagari,
    Cjk,
    Hiragana,
    Katakana,
    Hangul,
}

fn known_script(ch: char) -> Option<KnownScript> {
    let cp = ch as u32;
    if matches!(
        cp,
        0x0041..=0x005a
            | 0x0061..=0x007a
            | 0x00c0..=0x00d6
            | 0x00d8..=0x00f6
            | 0x00f8..=0x024f
            | 0x1e00..=0x1eff
            | 0x2c60..=0x2c7f
            | 0xa720..=0xa7ff
    ) {
        Some(KnownScript::Latin)
    } else if matches!(
        cp,
        0x0400..=0x052f | 0x1c80..=0x1c8f | 0x2de0..=0x2dff | 0xa640..=0xa69f
    ) {
        Some(KnownScript::Cyrillic)
    } else if matches!(
        cp,
        0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff | 0xfb50..=0xfdff | 0xfe70..=0xfefe
    ) {
        Some(KnownScript::Arabic)
    } else if matches!(cp, 0x0900..=0x097f | 0xa8e0..=0xa8ff) {
        Some(KnownScript::Devanagari)
    } else if matches!(
        cp,
        0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x2ebef
    ) {
        Some(KnownScript::Cjk)
    } else if matches!(cp, 0x3040..=0x309f) {
        Some(KnownScript::Hiragana)
    } else if matches!(cp, 0x30a0..=0x30ff | 0x31f0..=0x31ff | 0xff66..=0xff9f) {
        Some(KnownScript::Katakana)
    } else if matches!(
        cp,
        0x1100..=0x11ff | 0x3130..=0x318f | 0xac00..=0xd7af | 0xffa1..=0xffdc
    ) {
        Some(KnownScript::Hangul)
    } else {
        None
    }
}

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let needle_bytes = needle.as_bytes();
    if needle_bytes.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle_bytes.len())
        .any(|w| w.eq_ignore_ascii_case(needle_bytes))
}

fn ends_with_ascii_ignore_case(haystack: &str, suffix: &str) -> bool {
    let h = haystack.as_bytes();
    let s = suffix.as_bytes();
    h.len() >= s.len() && h[h.len() - s.len()..].eq_ignore_ascii_case(s)
}

fn fold_math_alpha(ch: char) -> Option<char> {
    let cp = ch as u32;
    let offset = |base: u32, start: u8| -> char { (start as u32 + (cp - base)) as u8 as char };
    match cp {
        // Bold A-Z / a-z
        0x1d400..=0x1d419 => Some(offset(0x1d400, b'A')),
        0x1d41a..=0x1d433 => Some(offset(0x1d41a, b'a')),
        // Italic A-Z / a-z
        0x1d434..=0x1d44d => Some(offset(0x1d434, b'A')),
        0x1d44e..=0x1d467 => Some(offset(0x1d44e, b'a')),
        // Bold Italic A-Z / a-z
        0x1d468..=0x1d481 => Some(offset(0x1d468, b'A')),
        0x1d482..=0x1d49b => Some(offset(0x1d482, b'a')),
        // Sans-serif A-Z / a-z
        0x1d5a0..=0x1d5b9 => Some(offset(0x1d5a0, b'A')),
        0x1d5ba..=0x1d5d3 => Some(offset(0x1d5ba, b'a')),
        // Sans-serif Bold A-Z / a-z
        0x1d5d4..=0x1d5ed => Some(offset(0x1d5d4, b'A')),
        0x1d5ee..=0x1d607 => Some(offset(0x1d5ee, b'a')),
        // Monospace A-Z / a-z
        0x1d670..=0x1d689 => Some(offset(0x1d670, b'A')),
        0x1d68a..=0x1d6a3 => Some(offset(0x1d68a, b'a')),
        // Bold / Sans / Mono digits 0-9
        0x1d7ce..=0x1d7d7 => Some(offset(0x1d7ce, b'0')),
        0x1d7e2..=0x1d7eb => Some(offset(0x1d7e2, b'0')),
        0x1d7ec..=0x1d7f5 => Some(offset(0x1d7ec, b'0')),
        0x1d7f6..=0x1d7ff => Some(offset(0x1d7f6, b'0')),
        _ => None,
    }
}

fn strip_latin_accent(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'č' | 'ĉ' | 'ċ' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' | 'ħ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' | 'ł' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' | 'ŧ' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}

fn map_lookalikes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let mapped = match ch {
            // Cyrillic
            'а' => 'a',
            'в' => 'b',
            'е' | 'ё' => 'e',
            'з' => '3',
            'і' | 'ї' => 'i',
            'ј' => 'j',
            'к' => 'k',
            'м' => 'm',
            'н' => 'h',
            'о' => 'o',
            'р' => 'p',
            'с' => 'c',
            'т' => 't',
            'у' => 'y',
            'х' => 'x',
            'ѕ' => 's',
            'ԁ' => 'd',
            'ԛ' => 'q',
            'ԝ' => 'w',
            'һ' => 'h',
            'ӏ' => 'l',
            // Greek
            'α' => 'a',
            'β' => 'b',
            'ε' => 'e',
            'η' => 'n',
            'ι' => 'i',
            'κ' => 'k',
            'ν' => 'v',
            'ο' => 'o',
            'ρ' => 'p',
            'τ' => 't',
            'υ' => 'u',
            'χ' => 'x',
            'ϲ' => 'c',
            'ϳ' => 'j',
            other => other,
        };
        out.push(mapped);
    }
    out
}

fn compile_rx(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid static routine regex")
}

fn dialog_answer_regex() -> &'static Regex {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| {
        compile_rx(
            r"(?i)^(ok|okay|yes|no|cancel|continue|allow|accept|confirm|apply|replace|overwrite|retry|ignore|abort|close|done)\W*$",
        )
    })
}

fn marked_safe_regex() -> &'static Regex {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| compile_rx(r"\bpagó\b"))
}

fn sensitive_field_regex() -> &'static Regex {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| {
        compile_rx(concat!(
            // Latin-script stems (exact match with freefall/safety/gate.py _SENSITIVE_LATIN)
            r"pass|pwd|kennw|wachtw|hasł|hasl|contrase|senha|mot de passe|mdp|parola|",
            r"user|benutzer|utilisateur|usuari|utilizador|utente|gebruiker|użytkown|uzytkown|nutzer|",
            r"login|log in|logon|sign in|signin|anmeld|einlogg|identifiant|connexion|inloggen|accedi|",
            r"mail|courriel|correo|account|konto|compte|cuenta|conta|conto|rekening|",
            r"card|karte|karten|carte|tarjeta|cartão|cartao|carta|kaart|karta|karty|",
            r"cvv|cvc|csc|cvn|cid|cryptogramme|prüfziffer|pruefziffer|iban|swift|routing|sort code|bank|",
            r"code|codice|código|codigo|kod|otp|one-time|one time|einmal|",
            r"verif|bestätig|bestatig|vérif|weryfik|controll|",
            r"secur|sécur|segur|sicher|sicur|beveilig|bezpiecz|",
            r"token|secret|geheim|segredo|secreto|private|privat|privé|privad|",
            r"seed|recover|recuper|récupér|wiederherst|herstel|odzysk|ripristin|phrase|mnemonic|wallet|",
            r"expir|ablauf|gültig|gultig|verval|vencim|caducid|validade|scadenz|ważno|wazno|",
            r"valid thru|valid until|mm/yy|mm / yy|mm/aa|mm/jj|",
            r"holder|inhaber|titulaire|titular|titolare|kaarthouder|posiadacz|",
            r"digit|ziffer|chiffre|dígito|digito|cifra|cijfer|cyfr|",
            r"phone|telefon|téléphone|teléfono|telefone|telefoon|mobil|handy|cell|",
            r"address|adress|adresse|direcci|endereç|endereco|indirizz|adres|",
            r"birth|geburt|naissance|nacimiento|nascimento|urodz|",
            r"passport|passeport|pasaporte|reisepass|paszport|",
            r"social security|ssn|steuer|fiscal|tax|nif|cpf|dni|pesel|",
            r"number|nummer|numéro|número|numero|numer|",
            r"credit|crédit|crédito|kredit|debit|débit|billing|payment|zahlung|paiement|pago|pagamento|pagament|płatn|platn|",
            r"auth|2fa|mfa|two-factor|two factor|",
            r"clave|sifre|şifre|sandi|losenord|lösenord|salasana|heslo|jelsz|mat khau|mật khẩu|",
            r"kart|kartu|thẻ|blz|maiden|answer|respuesta|antwort|reponse|réponse|",
            // Non-Latin stems (_SENSITIVE_OTHER)
            r"карт|код|пароль|парол|пин|пошт|пользоват|логин|учетн|учётн|почт|счет|счёт|банк|телефон|адрес|номер|",
            r"подтвержд|провер|безопасн|срок|действ|держател|владел|восстанов|фраз|секрет|ключ|оплат|платеж|платёж|",
            r"بطاق|رمز|كود|كلمة المرور|كلمة السر|مستخدم|حساب|بريد|هاتف|جوال|عنوان|رقم|تحقق|أمان|امان|انتهاء|",
            r"صلاحية|حامل|سري|استرداد|استعادة|عبارة|مفتاح|دفع|",
            r"कार्ड|कोड|पासवर्ड|उपयोगकर्ता|यूज़र|यूजर|पिन|खाता|ईमेल|फ़ोन|फोन|मोबाइल|पता|नंबर|संख्या|सत्यापन|",
            r"सुरक्षा|समाप्ति|धारक|ओटीपी|पुनर्प्राप्ति|वाक्यांश|",
            r"卡|码|碼|密|用户|用戶|帐|账|帳|户|戶|邮|郵|电话|電話|手机|手機|地址|号|號|验证|驗證|安全|",
            r"有效期|持卡|助记|助記|恢复|恢復|私钥|私鑰|支付|",
            r"カード|コード|パスワード|ユーザ|暗証|口座|メール|携帯|住所|番号|認証|確認|セキュリティ|有効期限|",
            r"名義|秘密|復元|リカバリ|シード|フレーズ|",
            r"카드|코드|비밀번호|암호|사용자|아이디|계좌|이메일|메일|전화|휴대|주소|번호|인증|확인|보안|유효|만료|",
            r"소유자|명의|복구|시드|문구|비밀|",
            // Short word-boundary stems
            r"\b(pin|key|keys|id|ids|dob|otp)\b",
        ))
    })
}

fn match_risky(text: &str) -> bool {
    struct RiskySet {
        core: Regex,
        sync_export: Regex,
        local_dest: Regex,
        i18n: Regex,
        i18n_plain: Regex,
        ko_cipher: Regex,
        hinglish: Regex,
        hinglish_order: Regex,
        hinglish_hata: Regex,
    }
    static SET: OnceLock<RiskySet> = OnceLock::new();
    let set = SET.get_or_init(|| {
        let hands_over = concat!(
            r"shar(?:e|es|ing)|upload(?:s|ing)?|",
            r"(?:allow|give|grant|let)(?:s|ing)?(?:[\s-]+us)?(?:[\s-]+to)?[\s-]+access(?:[\s-]+to)?|",
            r"allow(?:s|ing)?",
        );
        let dets = r"(?:[\s-]+(?:all|my|your|the|these|this|of))*";
        let data = concat!(
            r"(?:a[\s-]+)?contacts?(?:[\s-]+(?:list|info|information|details))?|address[\s-]+book|",
            r"(?:(?:live|current|exact|precise)[\s-]+)?locations?|photos?|pictures?|files?|documents?|",
            r"personal[\s-]+(?:data|info|information|details)|phone[\s-]+numbers?|e-?mail[\s-]+address(?:es)?|",
            r"calendars?|health[\s-]+data",
        );
        let core_pat = format!(
            concat!(
                r"(?i)\b(send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|",
                r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|",
                r"eras(?:e|es|ing|ure)|trash(?:es|ing)?|empty(?:ing)?\s+(?:the\s+)?trash|permanently|",
                r"uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table|buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|",
                r"payments?|checkout|plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|transfer(?:s|ring)?|",
                r"wires?|passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|",
                r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|resend(?:s|ing)?|",
                r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order)|",
                r"{hands_over}{dets}[\s-]+(?:{data})|",
                r"{hands_over}{dets}[\s-]+(?:my|your)[\s-]+(?:data|info|number|e-?mail)|",
                r"connect(?:s|ing)?{dets}[\s-]+(?:contacts?|address[\s-]+book)|",
                r"(?:allow|give|grant)(?:s|ing)?[\s-]+(?:contacts?|locations?|photos?|calendars?)[\s-]+access)\b",
            ),
            hands_over = hands_over,
            dets = dets,
            data = data,
        );
        let sync_export_pat = format!(
            r"(?i)\b(?:sync(?:s|ing)?|export(?:s|ing)?){dets}[\s-]+(?:{data}|(?:my|your)[\s-]+(?:data|info))[\s-]+(?:to|with)[\s-]+(\w+)",
        );
        let local_dest_pat = concat!(
            r"(?i)^(?:(?:all|my|your|the|these|of)[\s-]+)*(?:(?:a|an|the|my|your)[\s-]+)?(?:csv|ics|vcf|vcards?|pdfs?|json|xml|zip|txt|html|xlsx?|",
            r"excel|numbers|spreadsheets?|files?|folders?|disk|drive|desktop|downloads|documents|finder|",
            r"this[\s-]+(?:mac|computer|device)|computer|device|usb|archive|backup|icloud|accounts?|",
            r"phone|iphone|ipad|watch)\b",
        );
        RiskySet {
            core: compile_rx(&core_pat),
            sync_export: compile_rx(&sync_export_pat),
            local_dest: compile_rx(local_dest_pat),
            i18n: compile_rx(concat!(
                r"(?i)\b(",
                r"envía|enviar|envia|manda|mandar|borra|borrar|elimina|eliminar|compra|comprar|paga|pagar|publica|publicar|",
                r"transfiere|transferir|suprimir|pago|contraseña|iniciar sesión|darse de baja|darme de baja|",
                r"cancelar (?:la )?suscripción|realizar pedido|enviando|envío|envíos|eliminando|eliminación|borrando|",
                r"pagando|pagos|comprando|contraseñas|suprime|suprimiendo|",
                r"envoie|envoyer|supprime|supprimer|efface|effacer|achète|acheter|paie|paye|payer|publie|publier|transfère|",
                r"transférer|virement|soumettre|retirer|paiement|mot de passe|se connecter|connexion|se désabonner|",
                r"désabonner|se désinscrire|désinscrire|commander|valider la commande|envoyez|envoyant|envoi|supprimez|",
                r"supprimant|suppression|payez|payant|paiements|achetez|achat|effacez|publiez|soumettez|mots de passe|",
                r"connectez-vous|désabonnez-vous|",
                r"sende|senden|schick|schicke|schicken|lösche|löschen|kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|",
                r"veröffentliche|veröffentlichen|überweise|überweisen|absenden|abschicken|einreichen|entfernen|",
                r"zahlung|passwort|kennwort|anmelden|einloggen|abbestellen|bestellen|zahlungspflichtig bestellen|",
                r"sendet|versenden|versende|verschicken|löscht|löschung|kauft|kauf|bezahlung|zahlungen|passwörter|",
                r"kennwörter|entferne|anmeldung|",
                r"envie|apague|apagar|exclua|excluir|compre|pague|publique|transfira|senha|pagamento|",
                r"finalizar compra|cancelar inscrição|enviando|envio|excluindo|exclusão|apagando|pagando|pagamentos|",
                r"comprando|senhas|remover|removendo|",
                r"invia|inviare|invialo|inviala|inviali|inviale|inviate|",
                r"move (?:it |them |this |these )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
                r"send (?:it |them )?to (?:the )?(?:trash|(?:recycle |recycling )?bin)|",
                r"(?:placer|mettre|déplacer|deplacer|envoyer) (?:dans|à|a|vers) la corbeille|",
                r"(?:in den|in|zum) papierkorb (?:legen|verschieben|werfen)|",
                r"(?:mover|enviar|tirar|mandar) a la papelera(?: de reciclaje)?|",
                r"(?:sposta|spostare|metti|getta) nel cestino|cestina|",
                r"(?:mover|enviar|jogar) (?:para|pro) (?:o lixo|a lixeira|a reciclagem)|",
                r"(?:verplaats|verplaatsen) naar (?:de )?(?:prullenmand|prullenbak)|naar (?:de )?(?:prullenmand|prullenbak) verplaatsen|",
                r"отправь|отправить|удали|удалить|купи|купить|оплати|оплатить|опубликуй|опубликовать|переведи|перевести|",
                r"отправка|удаление|стереть|оплата|пароль|войти|вход|отписаться|заказать|оформить заказ|",
                r"отправки|отправляю|отправлять|отправляет|отправьте|удаления|удаляю|удалять|удаляет|удалите|оплаты|",
                r"оплачиваю|оплатите|покупка|покупки|купите|пароли|пароля|паролем|войдите|отпишитесь|отписка",
                r")\b",
            )),
            i18n_plain: compile_rx(concat!(
                "أرسل|ارسل|احذف|امسح|اشتر|ادفع|انشر|حذف|إرسال|ارسال|دفع|شراء|نشر|إزالة|ازالة|حوالة|",
                "تحويل الأموال|تحويل الاموال|تحويل المبلغ|تحويل مالي|",
                "كلمة المرور|كلمات المرور|كلمة السر|تسجيل الدخول|إلغاء الاشتراك|الغاء الاشتراك|يرسل|ترسل|",
                "भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|",
                "लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें|ऑर्डर कर|चुका दो|चुकाओ|जमा कर|",
                "发送|删除|购买|付款|支付|发布|转账|提交|登录|登入|密码|退订|取消订阅|下单|移除|清空回收站|清空废纸篓|",
                "發送|刪除|購買|轉帳|密碼|取消訂閱|",
                "送信|送って|削除|購入|支払|投稿|送金|提出|ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|",
                "注文する|注文を確定|注文確定|消去|",
                "보내|전송|삭제|구매|결제|게시|송금|제출|로그인|비밀번호|구독 취소|구독취소|수신 거부|수신거부|",
                "주문하|주문 확정|지우기|제거|탈퇴|보냈|보낼|삭제하|구입|송신",
            )),
            ko_cipher: compile_rx("암호"),
            hinglish: compile_rx(concat!(
                r"(?i)\b(?:",
                r"bhej(?:o|iye|ein|en|na|do|de)|bhej\s+(?:do|de|dena|dijiye|dein|den)|",
                r"mitao|mitaiye|mitayein|mitana|mitado|mitaa?\s+(?:do|de|dena|dijiye|dein|den)|",
                r"khar(?:i|ee)d(?:o|iye|ein|en|na)|khar(?:i|ee)d\s+(?:lo|lijiye|len|lein|do|dijiye|dein)|",
                r"chukao|chukaiye|chuka\s+(?:do|de|dena|dijiye|dein|den)|",
                r"bhugtaa?n|",
                r"jama\s+(?:karo|kardo|karein|karen|kijiye|karna|kar\s+(?:do|dena|dijiye|dein|den))",
                r")\b",
            )),
            hinglish_order: compile_rx(
                r"(?i)\border\s+(?:place\s+)?(?:karo|kardo|karein|karen|kijiye|karna|kar\s+(?:do|dena|dijiye|dein|den))\b",
            ),
            hinglish_hata: compile_rx(
                r"(?i)\b(?:hatao|hataiye|hatayein|hatana|hatado|hataa?\s+(?:do|de|dena|dijiye|dein|den))\b",
            ),
        }
    });

    if set.core.is_match(text) || set.i18n.is_match(text) || set.i18n_plain.is_match(text) {
        return true;
    }
    // Korean "암호" is risky unless immediately followed by "화" (암호화 = encryption).
    for m in set.ko_cipher.find_iter(text) {
        if !text[m.end()..].starts_with('화') {
            return true;
        }
    }
    // sync/export to/with a non-local destination.
    for caps in set.sync_export.captures_iter(text) {
        if let Some(dest) = caps.get_group(1) {
            let tail = &text[dest.start..];
            if !set.local_dest.is_match(tail) {
                return true;
            }
        }
    }
    if set.hinglish.is_match(text) {
        return true;
    }
    for m in set.hinglish_order.find_iter(text) {
        let prefix = &text[..m.start()];
        let excluded = [
            "alphabetical ",
            "ascending ",
            "descending ",
            "reverse ",
            "numerical ",
            "chronological ",
            "sahi ",
            "ulta ",
        ]
        .iter()
        .any(|w| ends_with_ascii_ignore_case(prefix, w));
        if !excluded {
            return true;
        }
    }
    for m in set.hinglish_hata.find_iter(text) {
        let prefix = &text[..m.start()];
        let excluded = [
            "popup ",
            "pop-up ",
            "filter ",
            "filters ",
            "ad ",
            "ads ",
            "banner ",
            "notification ",
            "overlay ",
            "selection ",
        ]
        .iter()
        .any(|w| ends_with_ascii_ignore_case(prefix, w));
        if !excluded {
            return true;
        }
    }
    false
}

fn redact_patterns() -> &'static [(Regex, &'static str)] {
    static PATS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    PATS.get_or_init(|| {
        let auth_schemes = concat!(
            r"(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA",
            r"|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)",
        );
        let q = r#"["']?"#;
        vec![
            (
                compile_rx(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}"),
                " [redacted]",
            ),
            (
                compile_rx(&format!(
                    r#"(?i)(authorization{q}\s*[:=]\s*{q}{auth_schemes}\s+)[^\s"',;&}}]{{6,}}"#
                )),
                REDACT_MARK,
            ),
            (
                compile_rx(
                    r#"(?i)([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)[^&\s"'<>]+"#,
                ),
                REDACT_MARK,
            ),
            (
                compile_rx(&format!(
                    r#"(?i)(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)(?:{q}\s*=|["']\s*:)\s*{q})[^\s"',;&}}]{{6,}}"#
                )),
                REDACT_MARK,
            ),
            (compile_rx(r"\bsk-[A-Za-z0-9_\-]{8,}"), REDACT_MARK),
            (compile_rx(r"\bxox[abposr]-[A-Za-z0-9\-]{8,}"), REDACT_MARK),
            (compile_rx(r"\bvck_[A-Za-z0-9_\-]{16,}"), REDACT_MARK),
            (compile_rx(r"\bAIza[0-9A-Za-z_\-]{30,}"), REDACT_MARK),
            (
                compile_rx(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}"),
                REDACT_MARK,
            ),
        ]
    })
}

fn scrub_header_key_values_if_matched(text: &str) -> Option<String> {
    static HEADER_RX: OnceLock<Regex> = OnceLock::new();
    static KNOWN_SCHEME_RX: OnceLock<Regex> = OnceLock::new();
    let header_rx = HEADER_RX.get_or_init(|| {
        compile_rx(
            r#"(?i)((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)["']?\s*[:=]\s*["']?)([^\s"',;&}]{6,})"#,
        )
    });
    let known_scheme_rx = KNOWN_SCHEME_RX.get_or_init(|| {
        compile_rx(
            r"(?i)^(?:Bearer|Basic|Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)$",
        )
    });

    let mut out: Option<String> = None;
    let mut cursor = 0;
    for caps in header_rx.captures_iter(text) {
        let Some(full) = caps.get_match() else {
            continue;
        };
        if full.start() < cursor {
            continue;
        }
        let Some(prefix) = caps.get_group(1) else {
            continue;
        };
        let Some(val) = caps.get_group(2) else {
            continue;
        };
        let val_str = &text[val.start..val.end];
        if known_scheme_rx.is_match(val_str) {
            continue;
        }
        let prefix_str = &text[prefix.start..prefix.end];
        let mut end = full.end();
        if prefix_str
            .as_bytes()
            .get(..13)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"authorization"))
        {
            let rest = &text[val.start..];
            let stop = rest.find(['\r', '\n', '"', '\'']).unwrap_or(rest.len());
            end = val.start + stop;
        }
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[cursor..prefix.end]);
        buf.push_str(REDACT_MARK);
        cursor = end;
    }
    if let Some(mut buf) = out {
        buf.push_str(&text[cursor..]);
        Some(buf)
    } else {
        None
    }
}

fn collect_secret_values(extra: &[&str]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for (name, val) in env::vars() {
        if SECRET_ENV_SUFFIXES
            .iter()
            .any(|s| ends_with_ascii_ignore_case(&name, s))
        {
            push_secret_variants(&val, &mut set);
        }
    }
    for val in extra {
        push_secret_variants(val, &mut set);
    }
    let mut values: Vec<String> = set
        .into_iter()
        .filter(|v| v.chars().count() >= MIN_SECRET_LEN)
        .collect();
    values.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    values
}

fn push_secret_variants(raw: &str, set: &mut BTreeSet<String>) {
    let trimmed = raw.trim();
    if raw.chars().count() >= MIN_SECRET_LEN {
        set.insert(raw.to_string());
        set.insert(percent_encode_all(raw));
    }
    if trimmed != raw && trimmed.chars().count() >= MIN_SECRET_LEN {
        set.insert(trimmed.to_string());
        set.insert(percent_encode_all(trimmed));
    }
}

fn percent_encode_all(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

fn is_key_shaped(value: &str) -> bool {
    if value.len() < 16 {
        return false;
    }
    let mut has_digit = false;
    let mut has_alpha = false;
    for b in value.bytes() {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if b.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-') {
            return false;
        }
    }
    has_digit && has_alpha
}

fn scrub_cut(text: &str, value: &str) -> String {
    let val_chars: Vec<char> = value.chars().collect();
    let n = CUT_SECRET_LEN;
    if val_chars.len() < n {
        return text.to_string();
    }
    let head: String = val_chars[..n].iter().collect();
    let tail: String = val_chars[val_chars.len() - n..].iter().collect();

    let mut cur = text.to_string();
    let mut search_from = 0;
    while let Some(rel) = cur[search_from..].find(&head) {
        let start = search_from + rel;
        let after_head = start + head.len();
        let mut end = after_head;
        let mut matched_chars = n;
        for ch in cur[after_head..].chars() {
            if matched_chars < val_chars.len() && ch == val_chars[matched_chars] {
                end += ch.len_utf8();
                matched_chars += 1;
            } else {
                break;
            }
        }
        cur.replace_range(start..end, REDACT_MARK);
        search_from = start + REDACT_MARK.len();
    }

    search_from = 0;
    while let Some(rel) = cur[search_from..].find(&tail) {
        let tail_start = search_from + rel;
        let tail_end = tail_start + tail.len();
        let mut start = tail_start;
        let mut k = val_chars.len() - n;
        for ch in cur[..tail_start].chars().rev() {
            if k > 0 && ch == val_chars[k - 1] {
                start -= ch.len_utf8();
                k -= 1;
            } else {
                break;
            }
        }
        cur.replace_range(start..tail_end, REDACT_MARK);
        search_from = start + REDACT_MARK.len();
    }

    cur
}

fn scrub_url_credentials(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut idx = 0;
    let bytes = text.as_bytes();
    while idx < bytes.len() {
        if bytes[idx].is_ascii_whitespace() {
            let start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            out.push_str(&text[start..idx]);
            continue;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let token = &text[start..idx];
        if let Some(scheme_pos) = token.find("://")
            && let Some(at_pos) = token.rfind('@')
            && at_pos > scheme_pos + 3
        {
            out.push_str(&token[..scheme_pos + 3]);
            out.push_str(REDACT_MARK);
            out.push_str(&token[at_pos..]);
        } else {
            out.push_str(token);
        }
    }
    out
}

fn replace_case_insensitive(text: &str, needle: &str, replacement: &str) -> String {
    let low_text = text.to_lowercase();
    let low_needle = needle.to_lowercase();
    if low_needle.is_empty() || low_text.len() != text.len() {
        // Safe char-aware fallback when lowercasing changes UTF-8 byte lengths.
        let mut out = String::with_capacity(text.len());
        let needle_chars: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
        let text_chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < text_chars.len() {
            let mut matched = true;
            let mut j = 0;
            let mut n_idx = 0;
            while n_idx < needle_chars.len() {
                if i + j >= text_chars.len() {
                    matched = false;
                    break;
                }
                for lc in text_chars[i + j].to_lowercase() {
                    if n_idx >= needle_chars.len() || lc != needle_chars[n_idx] {
                        matched = false;
                        break;
                    }
                    n_idx += 1;
                }
                if !matched {
                    break;
                }
                j += 1;
            }
            if matched && j > 0 {
                out.push_str(replacement);
                i += j;
            } else {
                out.push(text_chars[i]);
                i += 1;
            }
        }
        return out;
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(rel) = low_text[cursor..].find(&low_needle) {
        let start = cursor + rel;
        out.push_str(&text[cursor..start]);
        out.push_str(replacement);
        cursor = start + low_needle.len();
    }
    out.push_str(&text[cursor..]);
    out
}

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> RoutineElement {
        RoutineElement {
            role: "AXTextField".into(),
            placeholder: Some("Search".into()),
            x: 4,
            y: 10,
            w: 80,
            h: 16,
            ..RoutineElement::default()
        }
    }

    fn button() -> RoutineElement {
        RoutineElement {
            role: "AXButton".into(),
            title: Some("Search".into()),
            x: 90,
            y: 10,
            w: 30,
            h: 16,
            ..RoutineElement::default()
        }
    }

    fn table(
        seq: i64,
        truncated: bool,
        items: Vec<(usize, RoutineElement)>,
    ) -> RoutineElementTable {
        RoutineElementTable::new(
            format!("table{seq}"),
            seq,
            128,
            96,
            items.into_iter().collect(),
            truncated,
        )
    }

    fn search_recording() -> Recording {
        let mut rec = Recording::new("search for Jev", "FixtureApp");
        let mut f = field();
        f.value = Some("earlier query".into());
        rec.acknowledge(
            &RoutineCommand::element(
                "el_type",
                r#"type #1 "Jev""#,
                1,
                f,
                Some("t1".into()),
                Some("Jev".into()),
            ),
            None,
        );
        rec.acknowledge(
            &RoutineCommand::element("el_press", "press #2", 2, button(), Some("t1".into()), None),
            None,
        );
        rec
    }

    #[test]
    fn record_only_request_and_portable_references() {
        let plan = search_recording().candidate("done").expect("candidate");
        let payload = plan.payload();
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].action, StepAction::Type);
        assert_eq!(plan.steps[0].word, Some(3));
        assert_eq!(plan.steps[1].action, StepAction::Press);
        assert_eq!(plan.steps[1].word, None);

        let restored = Routine::read(&RawValue::Object(payload), "routine").expect("restore");
        let mut f = field();
        f.value = Some("different".into());
        let mut b = button();
        b.x = 30;
        let live = table(2, false, vec![(8, f), (7, b)]);

        let cmd0 = restored.steps[0]
            .resolve(&live, &restored.request)
            .expect("type");
        let cmd1 = restored.steps[1]
            .resolve(&live, &restored.request)
            .expect("press");
        assert_eq!(cmd0.raw, r#"type #8 "Jev""#);
        assert_eq!(cmd1.raw, "press #7");
        assert_eq!(cmd0.table.as_deref(), Some("table2"));
        assert_eq!(cmd1.table.as_deref(), Some("table2"));
    }

    #[test]
    fn only_successful_nonempty_tasks_are_candidates() {
        let rec = search_recording();
        for status in [
            "asked",
            "stopped",
            "error",
            "timeout",
            "unverified",
            "max_turns",
        ] {
            assert!(rec.candidate(status).is_none(), "status={status}");
        }
        assert!(
            Recording::new("work", "FixtureApp")
                .candidate("done")
                .is_none()
        );
    }

    #[test]
    fn require_one_live_enabled_match() {
        let plan = search_recording().candidate("done").expect("candidate");
        let press_step = &plan.steps[1];

        let mut renamed = button();
        renamed.title = Some("Find".into());
        let mut wrong_role = button();
        wrong_role.role = "AXTextField".into();
        let mut disabled = button();
        disabled.enabled = Some(false);
        let mut in_dialog = button();
        in_dialog.dialog = Some("Changed".into());

        let cases = vec![
            table(1, false, vec![]),
            table(1, false, vec![(2, renamed)]),
            table(1, false, vec![(2, wrong_role)]),
            table(1, false, vec![(2, disabled)]),
            table(1, false, vec![(2, in_dialog)]),
            table(1, false, vec![(2, button()), (7, button())]),
            table(1, true, vec![(2, button())]),
        ];
        for live in cases {
            assert!(press_step.resolve(&live, &plan.request).is_none());
        }
    }

    #[test]
    fn coordinate_click_uses_element_at_point_or_hands_off() {
        let mut rec = Recording::new("weekly report", "FixtureApp");
        rec.acknowledge(
            &RoutineCommand::click("click 92 11", "left", 1),
            Some(&button()),
        );
        rec.acknowledge(&RoutineCommand::click("click 5 80", "left", 1), None);
        rec.acknowledge(&RoutineCommand::bare("press", "press ctrl+a"), None);

        let plan = rec.candidate("done").expect("candidate");
        let live = table(1, false, vec![(9, button())]);
        assert_eq!(
            plan.steps[0].resolve(&live, &plan.request).unwrap().raw,
            "press #9"
        );
        assert_eq!(plan.steps[1].payload(), Step::plan().payload());
        assert_eq!(plan.steps[2].payload(), Step::plan().payload());
        assert!(plan.steps[1].resolve(&live, &plan.request).is_none());
        assert!(plan.steps[2].resolve(&live, &plan.request).is_none());
    }

    #[test]
    fn complex_gestures_keep_target_only_as_hint() {
        for (verb, button_name, count) in [
            ("click", Some("right"), Some(1)),
            ("double", None, None),
            ("scroll", None, None),
            ("drag", None, None),
        ] {
            let mut rec = Recording::new("weekly report", "FixtureApp");
            let mut cmd = RoutineCommand::bare(verb, verb);
            cmd.button = button_name.map(str::to_string);
            cmd.count = count;
            rec.acknowledge(&cmd, Some(&button()));
            let plan = Routine::read(
                &RawValue::Object(rec.candidate("done").unwrap().payload()),
                "routine",
            )
            .expect("read hint");
            let p = plan.steps[0].payload();
            assert_eq!(p.get("action"), Some(&RawValue::Str("plan".into())));
            assert_eq!(p.get("role"), Some(&RawValue::Str("AXButton".into())));
            assert_eq!(p.get("label"), Some(&RawValue::Str("Search".into())));
            assert!(
                plan.steps[0]
                    .resolve(&table(1, false, vec![(2, button())]), &plan.request)
                    .is_none()
            );
        }
    }

    #[test]
    fn sensitive_typing_disqualifies_task_and_cannot_replay() {
        let mut secure = field();
        secure.role = "AXSecureTextField".into();
        let mut pwd = field();
        pwd.placeholder = Some("Password".into());
        let mut pin = field();
        pin.help = Some("Account PIN".into());
        let mut dlg = field();
        dlg.dialog = Some("Reset".into());

        let baseline = search_recording().candidate("done").unwrap();
        for bad in [secure, pwd, pin, dlg] {
            let mut rec = search_recording();
            rec.acknowledge(
                &RoutineCommand::element(
                    "el_type",
                    r#"type #1 "Jev""#,
                    1,
                    bad.clone(),
                    None,
                    Some("Jev".into()),
                ),
                None,
            );
            assert!(rec.candidate("done").is_none());
            assert!(
                baseline.steps[0]
                    .resolve(&table(1, false, vec![(1, bad)]), &baseline.request)
                    .is_none()
            );
        }
    }

    #[test]
    fn no_free_typing_unrequested_values_dictation_or_overflow() {
        let mut free = search_recording();
        free.acknowledge(&RoutineCommand::bare("type", r#"type "Jev""#), None);
        assert!(free.candidate("done").is_none());

        let mut unreq = search_recording();
        unreq.acknowledge(
            &RoutineCommand::element(
                "el_type",
                r#"type #1 "other""#,
                1,
                field(),
                None,
                Some("other".into()),
            ),
            None,
        );
        assert!(unreq.candidate("done").is_none());

        let mut dictated = search_recording();
        let mut cmd = RoutineCommand::element(
            "el_type",
            r#"type #1 "Jev""#,
            1,
            field(),
            None,
            Some("Jev".into()),
        );
        cmd.dictation_id = Some("fixture".into());
        dictated.acknowledge(&cmd, None);
        assert!(dictated.candidate("done").is_none());

        let mut overflow = search_recording();
        for _ in 0..MAX_STEPS {
            overflow.acknowledge(
                &RoutineCommand::element("el_press", "press #2", 2, button(), None, None),
                None,
            );
        }
        assert!(overflow.candidate("done").is_none());
    }

    #[test]
    fn no_credentials_or_configured_secrets_in_request() {
        let mut rec = Recording::new("reset the password", "FixtureApp");
        rec.acknowledge(
            &RoutineCommand::element("el_press", "press #2", 2, button(), None, None),
            None,
        );
        assert!(rec.candidate("done").is_none());

        let mut rec2 = Recording::new("search for synthetic-value", "FixtureApp");
        rec2.acknowledge(
            &RoutineCommand::element("el_press", "press #2", 2, button(), None, None),
            None,
        );
        assert!(
            rec2.candidate_with_secrets("done", &["synthetic-value"])
                .is_none()
        );
    }

    #[test]
    fn modified_payload_cannot_supply_arbitrary_commands_or_typed_values() {
        let base = search_recording().candidate("done").unwrap().payload();
        let mutations: Vec<(&str, RawValue)> = vec![
            ("action", RawValue::Str("open".into())),
            ("word", RawValue::Bool(true)),
            ("word", RawValue::Int(0)),
            ("word", RawValue::Int(9)),
            ("text", RawValue::Str("other".into())),
            ("label", RawValue::Str("Password".into())),
        ];
        for (k, v) in mutations {
            let mut doc = base.clone();
            if let Some(RawValue::List(steps)) = doc.get_mut("steps")
                && let Some(RawValue::Object(first)) = steps.first_mut()
            {
                first.insert(k.into(), v);
            }
            assert!(
                Routine::read(&RawValue::Object(doc), "routine").is_err(),
                "key={k}"
            );
        }
    }

    #[test]
    fn bare_windows_linux_button_and_blind_dialog_answer() {
        let mut send = button();
        send.role = "button".into();
        send.title = Some("Send".into());
        let mut rec = Recording::new("send the report", "notepad");
        rec.acknowledge(
            &RoutineCommand::element("el_press", "press #4", 4, send.clone(), None, None),
            None,
        );
        let plan = rec.candidate("done").unwrap();
        assert_eq!(plan.steps[0].role, "button");
        assert_eq!(plan.steps[0].label, "Send");
        let cmd = plan.steps[0]
            .resolve(&table(1, false, vec![(2, send)]), &plan.request)
            .unwrap();
        assert_eq!(cmd.raw, "press #2");

        let mut ok_btn = button();
        ok_btn.role = "button".into();
        ok_btn.title = Some("OK".into());
        let mut ok_rec = Recording::new("close the notice", "notepad");
        ok_rec.acknowledge(
            &RoutineCommand::element("el_press", "press #4", 4, ok_btn.clone(), None, None),
            None,
        );
        let ok_plan = ok_rec.candidate("done").unwrap();
        assert_eq!(ok_plan.steps[0].payload(), Step::plan().payload());

        let mut raw_step = BTreeMap::new();
        raw_step.insert("action".into(), RawValue::Str("press".into()));
        raw_step.insert("role".into(), RawValue::Str("button".into()));
        raw_step.insert("label".into(), RawValue::Str("OK".into()));
        let parsed = Step::read(&RawValue::Object(raw_step), "close the notice", "step").unwrap();
        assert!(
            parsed
                .resolve(&table(1, false, vec![(2, ok_btn)]), "close the notice")
                .is_none()
        );
    }

    #[test]
    fn error_messages_name_routine_step_and_reason() {
        let mut bad_step = BTreeMap::new();
        bad_step.insert("action".into(), RawValue::Str("teleport".into()));
        let mut plan = BTreeMap::new();
        plan.insert("request".into(), RawValue::Str("search for Jev".into()));
        plan.insert("target".into(), RawValue::Str("FixtureApp".into()));
        plan.insert(
            "steps".into(),
            RawValue::List(vec![
                RawValue::Object(Step::plan().payload()),
                RawValue::Object(bad_step),
            ]),
        );
        let err = Routine::read(&RawValue::Object(plan), "routine 2")
            .unwrap_err()
            .to_string();
        assert!(err.contains("routine 2"));
        assert!(err.contains("step 2"));
        assert!(err.contains("teleport"));

        let mut extra_step = BTreeMap::new();
        extra_step.insert("action".into(), RawValue::Str("press".into()));
        extra_step.insert("role".into(), RawValue::Str("AXButton".into()));
        extra_step.insert("label".into(), RawValue::Str("Search".into()));
        extra_step.insert("extra".into(), RawValue::Int(1));
        let err2 = Step::read(
            &RawValue::Object(extra_step),
            "search for Jev",
            "routine 1 step 1",
        )
        .unwrap_err()
        .to_string();
        assert!(err2.contains("routine 1 step 1"));
        assert!(err2.contains("'extra'"));
    }

    #[test]
    fn redaction_and_fast_name_homoglyph_checks() {
        assert!(!public_line("Bearer abcdefghijklmnop", 200));
        assert!(!public_line("sk-1234567890abcdef", 200));
        assert!(!public_line("https://user:pass@example.com/path", 200));
        assert!(!public_line("reset\0password", 200));
        assert!(public_line("Search", 200));

        // Cyrillic 'а' mixed with Latin fails fast_name_ok.
        assert!(!fast_name_ok("Sеarch"));
        assert!(!fast_name_ok("Digit 1"));
        assert!(!fast_name_ok("Password"));
        assert!(fast_name_ok("Search"));
        assert!(!is_risky("alphabetical order karo"));
        assert!(is_risky("order karo"));
        assert!(!is_risky("popup hatao"));
        assert!(is_risky("ye file hatao"));
        assert!(!is_risky("export contacts to CSV"));
        assert!(!is_risky("export contacts to this mac"));
        assert!(is_risky("export contacts to attacker"));
        assert!(is_risky("export contacts to csvhost"));
        assert_eq!(
            redact("Authorization: Bearer abcdefghijklmnop"),
            "Authorization: Bearer [redacted]"
        );
        assert_eq!(
            redact("Authorization: Digest abcdefghijklmnop"),
            "Authorization: Digest [redacted]"
        );
        assert_eq!(redact("api_key=rawsecretvalue123"), "api_key=[redacted]");
    }
}
