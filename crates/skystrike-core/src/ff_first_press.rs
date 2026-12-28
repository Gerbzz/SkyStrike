//! Act-while-speaking speculative first-press guesser and safe pre-commit engine.
//!
//! Clean-room Rust port of Freefall's `brain/first_press.py` together with its
//! turn-level speculative risk-prefetch lifecycle (`brain/loop.py`
//! `_prefetch_first_press` and `safety/gate.py` `prefetch_risk` / `drop_prefetched`).
//!
//! # Core Invariants
//!
//! 1. **Zero speculative execution**: The planner still writes every command line,
//!    and only the planner's lines execute. Speculation only asks the safety gate's
//!    risk question early while the planner is still streaming/speaking.
//! 2. **Zero extra model calls for the guess**: Candidate selection and scoring use
//!    pure deterministic word-overlap matching over the turn's accessibility table.
//! 3. **Exact frame + prompt binding**: A prefetched risk answer is consumed only
//!    when the planner's actual line produces the identical risk question on the
//!    exact same frame and element table; any mismatch falls back to a fresh check.
//! 4. **Safety floor preservation**: Rules, password/disabled exclusions, and
//!    irreversible/always-ask confirmation floors still run even when a prefetched
//!    score is `0.0`.
//! 5. **Single-slot lifecycle**: At most one speculative risk query is active at a
//!    time. Starting a new prefetch supersedes the prior one, and unused prefetches
//!    are cancelled at the end of the turn.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::safety::is_irreversible_control;
use crate::types::{ActionCommand, AgentMode, UiElement};

/// Maximum number of pressable candidates inspected per turn, in table order
/// (open menus, popovers, sheets, and dialogs come first in the table).
pub const MAX_CANDIDATES: usize = 24;

/// Maximum number of recent confirmed actions included in the risk context string.
pub const RECENT_CONTEXT_LIMIT: usize = 4;

/// Exact roles a `press #N` presses in Freefall (`first_press.py:PRESSABLE`).
///
/// Text fields (`AXTextField`, `Edit`, etc.) are intentionally excluded because
/// pressing a text field only takes focus, which the gate's fast path allows
/// without asking a risk question.
pub const PRESSABLE_ROLES: &[&str] = &[
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXMenuItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXDisclosureTriangle",
    "AXTab",
    "AXCell",
    "AXRow",
    "button",
    "link",
    "tab",
    "menuitem",
    "cell",
    "row",
    "checkbox",
    "radio",
];

/// Windows UI Automation PascalCase control types that correspond to pressable
/// controls (excluding text-entry controls such as `Edit` and `Document`).
pub const UIA_PRESSABLE_ROLES: &[&str] = &[
    "Button",
    "CheckBox",
    "RadioButton",
    "MenuItem",
    "SplitButton",
    "Hyperlink",
    "Link",
    "Tab",
    "TabItem",
    "DataItem",
    "ListItem",
    "TreeItem",
    "Switch",
    "MenuBarItem",
];

/// Exact stop words excluded from word-overlap scoring (`first_press.py:_STOP`).
pub const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "my", "this", "that", "it", "is",
    "be",
];

fn default_enabled() -> bool {
    true
}

/// An accessibility element row from a Freefall-style numbered element table.
///
/// Matches the wire/table fields read by `first_press.py` and `commands.py:element_name`:
/// `role`, `enabled` (defaults to `true`, matching `el.get("enabled") is not False`),
/// and the name priority chain `(title, label, placeholder, help, id)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableElement {
    /// 1-based element identifier (`#N`) in the turn's accessibility table.
    pub id: usize,
    /// Platform role string (e.g. `"AXButton"`, `"button"`, `"AXMenuItem"`).
    pub role: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub placeholder: Option<String>,
    #[serde(default)]
    pub help: Option<String>,
    /// Accessibility/DOM identifier (`"id"` in Freefall's `NAME_KEYS`).
    #[serde(default)]
    pub element_id: Option<String>,
    /// Whether the element is enabled (`true` unless explicitly `false`).
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Password/secure inputs are never eligible for speculative press.
    #[serde(default)]
    pub is_password: bool,
}

impl Default for TableElement {
    fn default() -> Self {
        Self {
            id: 0,
            role: String::new(),
            title: None,
            label: None,
            placeholder: None,
            help: None,
            element_id: None,
            enabled: true,
            is_password: false,
        }
    }
}

impl TableElement {
    /// Creates a minimal enabled `TableElement` with a `title`.
    pub fn new(id: usize, role: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            id,
            role: role.into(),
            title: Some(title.into()),
            enabled: true,
            ..Self::default()
        }
    }

    /// Adapts a SkyStrike Windows UIA [`UiElement`] with its 1-based table `id`.
    pub fn from_ui_element(id: usize, el: &UiElement) -> Self {
        let title = {
            let trimmed = el.name.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        };
        Self {
            id,
            role: el.control_type.clone(),
            title,
            enabled: el.is_enabled,
            is_password: el.is_password,
            ..Self::default()
        }
    }

    /// Returns the element's visible name using Freefall's `NAME_KEYS` priority:
    /// `title`, `label`, `placeholder`, `help` (tooltip), then `element_id`.
    pub fn visible_name(&self) -> Option<&str> {
        element_name(self)
    }
}

/// A filtered pressable, enabled, named element eligible for first-press guessing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstPressCandidate {
    /// 1-based element id (`#N`) in the turn's table.
    pub id: usize,
    /// Original role or UIA control type string.
    pub role: String,
    /// Resolved non-empty visible name (`element_name`).
    pub name: String,
}

/// Successful unique first-press guess with scoring diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstPressGuess {
    /// Winning 1-based element id (`#N`).
    pub element_id: usize,
    /// Resolved visible name of the winning element.
    pub name: String,
    /// Role / control type of the winning element.
    pub role: String,
    /// Number of unique non-stop words shared between task and element name (`>= 1`).
    pub shared_word_count: usize,
}

/// Full outcome of running word-overlap first-press guessing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuessOutcome {
    /// No pressable, enabled, named candidates were available.
    NoCandidates,
    /// No candidate shared at least one non-stop word with the task.
    NoWordOverlap,
    /// Two or more candidates tied for the highest shared-word score.
    AmbiguousTie {
        top_score: usize,
        tied_ids: Vec<usize>,
    },
    /// Exactly one candidate achieved the highest shared-word score (`>= 1`).
    Matched(FirstPressGuess),
}

impl GuessOutcome {
    /// Returns the winning element id if uniquely matched.
    pub fn element_id(&self) -> Option<usize> {
        match self {
            Self::Matched(g) => Some(g.element_id),
            Self::NoCandidates | Self::NoWordOverlap | Self::AmbiguousTie { .. } => None,
        }
    }
}

/// Returns `true` if `role` is in Freefall's exact `PRESSABLE` role set.
pub fn is_pressable_role(role: &str) -> bool {
    PRESSABLE_ROLES.contains(&role)
}

/// Returns `true` if `control_type` is either in Freefall's `PRESSABLE_ROLES`
/// or a pressable Windows UIA control type (excluding text fields).
pub fn is_pressable_control_type(control_type: &str) -> bool {
    is_pressable_role(control_type) || UIA_PRESSABLE_ROLES.contains(&control_type)
}

/// Returns `true` if `word` (already lowercase) is a stop word.
pub fn is_stop_word(word: &str) -> bool {
    STOP_WORDS.contains(&word)
}

/// Resolves an element's visible name following `commands.py:element_name`:
/// `title` -> `label` -> `placeholder` -> `help` -> `id`, trimmed.
pub fn element_name(el: &TableElement) -> Option<&str> {
    [
        el.title.as_deref(),
        el.label.as_deref(),
        el.placeholder.as_deref(),
        el.help.as_deref(),
        el.element_id.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .find(|s| !s.is_empty())
}

/// Extracts the set of lowercased Unicode word tokens (`\w+`, i.e. alphanumeric
/// or `'_'`) excluding [`STOP_WORDS`], matching `first_press.py:words`.
pub fn words(text: &str) -> HashSet<String> {
    let lower = text.to_lowercase();
    let mut out = HashSet::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in lower.char_indices() {
        let is_word_char = ch.is_alphanumeric() || ch == '_';
        match (start, is_word_char) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                let token = &lower[s..idx];
                if !is_stop_word(token) {
                    out.insert(token.to_owned());
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        let token = &lower[s..];
        if !is_stop_word(token) {
            out.insert(token.to_owned());
        }
    }

    out
}

/// Returns pressable, enabled, non-password, named elements of `table` in table
/// order (open menu/popover/sheet/dialog elements first), capped at [`MAX_CANDIDATES`].
///
/// Uses strict [`is_pressable_role`] parity with `first_press.py:candidates`.
pub fn candidates(elements: &[TableElement]) -> Vec<FirstPressCandidate> {
    candidates_with_role_filter(elements, is_pressable_role)
}

/// Like [`candidates`], but accepts both Freefall `PRESSABLE_ROLES` and Windows
/// UIA pressable control types via [`is_pressable_control_type`].
pub fn candidates_cross_platform(elements: &[TableElement]) -> Vec<FirstPressCandidate> {
    candidates_with_role_filter(elements, is_pressable_control_type)
}

fn candidates_with_role_filter(
    elements: &[TableElement],
    role_ok: fn(&str) -> bool,
) -> Vec<FirstPressCandidate> {
    let mut out = Vec::new();
    for el in elements {
        if role_ok(&el.role)
            && el.enabled
            && !el.is_password
            && let Some(name) = element_name(el)
        {
            out.push(FirstPressCandidate {
                id: el.id,
                role: el.role.clone(),
                name: name.to_owned(),
            });
            if out.len() == MAX_CANDIDATES {
                break;
            }
        }
    }
    out
}

/// Builds pressable, enabled, non-password, named candidates directly from a
/// SkyStrike Windows UIA slice (`1`-based element ids), capped at [`MAX_CANDIDATES`].
pub fn candidates_from_ui_elements(elements: &[UiElement]) -> Vec<FirstPressCandidate> {
    let mut out = Vec::new();
    for (idx, el) in elements.iter().enumerate() {
        let name = el.name.trim();
        if is_pressable_control_type(&el.control_type)
            && el.is_enabled
            && !el.is_password
            && !name.is_empty()
        {
            out.push(FirstPressCandidate {
                id: idx + 1,
                role: el.control_type.clone(),
                name: name.to_owned(),
            });
            if out.len() == MAX_CANDIDATES {
                break;
            }
        }
    }
    out
}

/// Returns the single candidate whose name shares the most non-stop words with
/// `task`, or `None` when no candidate shares a word or two or more tie for the
/// highest overlap (`first_press.py:guess`).
pub fn guess(task: &str, cands: &[FirstPressCandidate]) -> Option<usize> {
    guess_detailed(task, cands).element_id()
}

/// Detailed version of [`guess`] that reports why no guess was made (empty
/// candidates, zero word overlap, or ambiguous tie).
pub fn guess_detailed(task: &str, cands: &[FirstPressCandidate]) -> GuessOutcome {
    if cands.is_empty() {
        return GuessOutcome::NoCandidates;
    }

    let said = words(task);
    if said.is_empty() {
        return GuessOutcome::NoWordOverlap;
    }

    let mut top_score: usize = 0;
    let mut winners: Vec<&FirstPressCandidate> = Vec::new();

    for cand in cands {
        let cand_words = words(&cand.name);
        let score = said.intersection(&cand_words).count();
        if score == 0 {
            continue;
        }
        if score > top_score {
            top_score = score;
            winners.clear();
            winners.push(cand);
        } else if score == top_score {
            winners.push(cand);
        }
    }

    if top_score == 0 || winners.is_empty() {
        return GuessOutcome::NoWordOverlap;
    }

    if winners.len() > 1 {
        let mut tied_ids: Vec<usize> = winners.into_iter().map(|c| c.id).collect();
        // Match Python's reverse-sorted tie ordering (highest id first) for deterministic diagnostics.
        tied_ids.sort_unstable_by(|a, b| b.cmp(a));
        return GuessOutcome::AmbiguousTie {
            top_score,
            tied_ids,
        };
    }

    let winner = winners[0];
    GuessOutcome::Matched(FirstPressGuess {
        element_id: winner.id,
        name: winner.name.clone(),
        role: winner.role.clone(),
        shared_word_count: top_score,
    })
}

/// Convenience helper combining [`candidates`] and [`guess`] on a Freefall element table.
pub fn guess_for_table(task: &str, elements: &[TableElement]) -> Option<usize> {
    let cands = candidates(elements);
    guess(task, &cands)
}

/// Convenience helper combining [`candidates_from_ui_elements`] and [`guess`] on Windows UIA elements.
pub fn guess_for_ui_elements(task: &str, elements: &[UiElement]) -> Option<usize> {
    let cands = candidates_from_ui_elements(elements);
    guess(task, &cands)
}

/// Formats the canonical DSL line for pressing element `#N`.
pub fn format_proposed_press(element_id: usize) -> String {
    format!("press #{element_id}")
}

/// Formats Freefall's risk context string:
/// `Task: <task>\nRecent: <last 4 confirmed actions joined by "; ">`.
pub fn format_risk_context(task: &str, recent_confirmed: &[&str]) -> String {
    let start = recent_confirmed.len().saturating_sub(RECENT_CONTEXT_LIMIT);
    let recent = recent_confirmed[start..].join("; ");
    format!("Task: {task}\nRecent: {recent}")
}

/// Formats the canonical risk-question text used as the exact cache key by
/// `SafetyGate.prefetch_risk` and `SafetyGate.risk`.
pub fn format_risk_prompt(element_id: usize, element_desc: Option<&str>, context: &str) -> String {
    let proposed = format_proposed_press(element_id);
    match element_desc.map(str::trim).filter(|s| !s.is_empty()) {
        Some(desc) => format!("Proposed action: {proposed} ({desc})\n{context}"),
        None => format!("Proposed action: {proposed}\n{context}"),
    }
}

/// Validates a decider risk score (`[0.0, 1.0]`, finite). Non-finite or out-of-range
/// scores are rejected as unusable (`None`), matching `safety/gate.py`.
pub fn validate_risk_score(score: f64) -> Option<f64> {
    (score.is_finite() && (0.0..=1.0).contains(&score)).then_some(score)
}

/// Gate eligibility flags evaluated before launching a speculative risk query
/// (`brain/loop.py:_prefetch_first_press`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchGatePolicy {
    /// True when a deterministic rule already decides the line (`rule_check != None`).
    pub rule_decided: bool,
    /// True when the line always requires user confirmation (`always_ask`).
    pub always_ask: bool,
    /// True when the line requires a risk check (`needs_risk_check`).
    pub needs_risk_check: bool,
    /// True when the line is already allowed by the gate's fast path (`fast_allow != None`).
    pub fast_allowed: bool,
}

impl Default for PrefetchGatePolicy {
    fn default() -> Self {
        Self {
            rule_decided: false,
            always_ask: false,
            needs_risk_check: true,
            fast_allowed: false,
        }
    }
}

impl PrefetchGatePolicy {
    /// Builds a default gate policy for pressing a control with visible label `name`,
    /// marking irreversible controls as `always_ask = true`.
    pub fn for_element_name(name: &str) -> Self {
        Self {
            rule_decided: false,
            always_ask: is_irreversible_control(name),
            needs_risk_check: true,
            fast_allowed: false,
        }
    }

    /// Returns `true` iff the gate would actually query the risk decider for this line.
    pub fn would_ask_decider(self) -> bool {
        !self.rule_decided && !self.always_ask && self.needs_risk_check && !self.fast_allowed
    }
}

/// Exact identity key binding a speculative risk check to a single frame, table,
/// element, command line, and prompt context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchKey {
    /// Monotonic frame sequence number (`frame.seq`).
    pub frame_seq: u64,
    /// Element table snapshot identifier (`table.table`).
    pub table_id: String,
    /// 1-based element identifier (`#N`).
    pub element_id: usize,
    /// Canonical line text (e.g. `"press #3"`).
    pub command_line: String,
    /// Complete risk question prompt (including `Task:` and `Recent:` context).
    pub risk_prompt: String,
}

impl PrefetchKey {
    /// Builds a canonical key for `press #<element_id>` on `(frame_seq, table_id)`.
    pub fn for_press(
        frame_seq: u64,
        table_id: impl Into<String>,
        element_id: usize,
        element_desc: Option<&str>,
        context: &str,
    ) -> Self {
        Self {
            frame_seq,
            table_id: table_id.into(),
            element_id,
            command_line: format_proposed_press(element_id),
            risk_prompt: format_risk_prompt(element_id, element_desc, context),
        }
    }
}

/// Result delivered by the risk decider for a prefetched question.
///
/// Mirrors `safety/gate.py`: an early failure or malformed reply produces the
/// exact same fallback/ask outcome as one that occurred on time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PrefetchedRiskOutcome {
    /// Decider responded; `score` is `Some(0.0..=1.0)` when valid or `None` if missing/unusable.
    Scored { score: Option<f64>, backend: String },
    /// Decider returned a malformed reply (treated as unusable score -> gate asks).
    Malformed { backend: String },
    /// Decider errored or timed out (falls back identically to an on-time failure).
    Failed { error: String, backend: String },
}

impl PrefetchedRiskOutcome {
    /// Constructs a `Scored` outcome, sanitizing NaN/Inf/out-of-range values to `None`.
    pub fn scored(score: f64, backend: impl Into<String>) -> Self {
        Self::Scored {
            score: validate_risk_score(score),
            backend: backend.into(),
        }
    }

    /// Returns the validated risk score in `[0.0, 1.0]` if usable.
    pub fn usable_score(&self) -> Option<f64> {
        match self {
            Self::Scored { score: Some(s), .. } => validate_risk_score(*s),
            _ => None,
        }
    }

    /// Returns `true` if the decider failed, timed out, or returned an unusable/malformed score.
    pub fn requires_fallback_or_confirm(&self) -> bool {
        self.usable_score().is_none()
    }
}

/// Plan produced when the engine decides to speculate on a first press while
/// the planner is still generating its reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefetchPlan {
    /// Unique non-zero token identifying this in-flight speculative request.
    pub token: u64,
    /// Winning word-overlap guess metadata.
    pub guess: FirstPressGuess,
    /// Exact frame/table/context key for later pre-commit matching.
    pub key: PrefetchKey,
    /// Canonical SkyStrike action corresponding to `press #N` (never executed speculatively).
    pub action: ActionCommand,
    /// Token of a prior in-flight speculative query superseded by this one, if any.
    pub superseded_token: Option<u64>,
}

/// Reason a turn did not launch a speculative first-press risk prefetch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeculationSkipReason {
    /// Turn number is not eligible (default Freefall policy only speculates on `turn == 1`).
    NotFirstTurn { turn: usize },
    /// Guide mode never acts, so speculative press prefetch is disabled.
    GuideMode,
    /// No accessibility element table is available for the current frame.
    NoTable,
    /// No unique candidate matched the request.
    NoGuess(GuessOutcome),
    /// The target's visible name matches an irreversible control floor (`always_ask`).
    IrreversibleTarget { element_id: usize, name: String },
    /// The gate policy indicates the decider would not be queried for this line.
    GateWouldNotAsk { element_id: usize },
}

/// Why a prefetched risk slot did not match the planner's actual line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissReason {
    /// No speculative prefetch was active.
    NoPrefetch,
    /// The live frame advanced since the prefetch was launched.
    FrameMismatch { expected: u64, actual: u64 },
    /// The accessibility element table snapshot changed.
    TableMismatch,
    /// The planner targeted a different element id.
    ElementMismatch { expected: usize, actual: usize },
    /// The planner emitted a different command line.
    CommandMismatch,
    /// The risk prompt / task / recent-actions context changed.
    PromptContextMismatch,
}

/// Pre-commit verification outcome when the planner's actual command line arrives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PreCommitDecision {
    /// Exact match on frame, table, line, and prompt, and the early risk answer
    /// is already complete (`risk_ms ≈ 0`).
    UsePrefetched {
        element_id: usize,
        action: ActionCommand,
        outcome: PrefetchedRiskOutcome,
    },
    /// Exact match on frame, table, line, and prompt while the early risk query
    /// is still in flight; caller should await `token` instead of issuing a second query.
    AwaitInFlight {
        token: u64,
        element_id: usize,
        action: ActionCommand,
    },
    /// Target triggers an irreversible/always-ask floor. Any matching prefetched
    /// slot is still consumed (no duplicate decider call), and confirmation is mandatory
    /// even if the early risk score was `0.0`. If a stale non-matching in-flight slot
    /// was invalidated (e.g. frame advance), `cancelled_token` is returned for cleanup.
    RequireConfirmFloor {
        element_id: usize,
        reason: String,
        prefetched_outcome: Option<PrefetchedRiskOutcome>,
        in_flight_token: Option<u64>,
        cancelled_token: Option<u64>,
    },
    /// Speculation missed; caller must run a normal risk check. If an obsolete
    /// in-flight request was invalidated, `cancelled_token` is returned for cancellation.
    AskFresh {
        cancelled_token: Option<u64>,
        reason: MissReason,
    },
}

#[derive(Debug, Clone)]
enum SlotState {
    InFlight {
        token: u64,
        key: PrefetchKey,
    },
    Ready {
        token: u64,
        key: PrefetchKey,
        outcome: PrefetchedRiskOutcome,
    },
}

impl SlotState {
    fn token(&self) -> u64 {
        match self {
            Self::InFlight { token, .. } | Self::Ready { token, .. } => *token,
        }
    }

    fn key(&self) -> &PrefetchKey {
        match self {
            Self::InFlight { key, .. } | Self::Ready { key, .. } => key,
        }
    }

    fn in_flight_token(&self) -> Option<u64> {
        match self {
            Self::InFlight { token, .. } => Some(*token),
            Self::Ready { .. } => None,
        }
    }
}

/// Stateful single-slot speculative first-press and safe pre-commit coordinator.
///
/// Purely synchronous and runtime-agnostic: returns opaque `u64` tokens that
/// async/threaded hosts bind to their risk-decider tasks for awaiting or cancellation.
#[derive(Debug, Clone)]
pub struct FirstPressEngine {
    /// When `true` (Freefall default), speculation runs only on `turn == 1`.
    pub only_first_turn: bool,
    next_token: u64,
    slot: Option<SlotState>,
}

impl Default for FirstPressEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FirstPressEngine {
    /// Creates a new engine configured with Freefall's default (`turn == 1` only).
    pub fn new() -> Self {
        Self {
            only_first_turn: true,
            next_token: 1,
            slot: None,
        }
    }

    /// Creates an engine that allows speculation on any turn (`only_first_turn = false`).
    pub fn allowing_any_turn() -> Self {
        Self {
            only_first_turn: false,
            next_token: 1,
            slot: None,
        }
    }

    fn alloc_token(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        token
    }

    /// Evaluates whether the current turn should speculatively prefetch a risk
    /// answer while the planner streams its reply (`brain/loop.py:_prefetch_first_press`).
    ///
    /// On `Ok(PrefetchPlan)`, the engine arms its single prefetch slot and returns
    /// any `superseded_token` the caller should cancel. On `Err`, the existing slot
    /// is left untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn speculate_turn(
        &mut self,
        turn: usize,
        mode: AgentMode,
        task: &str,
        frame_seq: u64,
        table_id: Option<&str>,
        elements: Option<&[TableElement]>,
        recent_confirmed: &[&str],
        gate_policy: impl FnOnce(&FirstPressGuess) -> PrefetchGatePolicy,
    ) -> Result<PrefetchPlan, SpeculationSkipReason> {
        if self.only_first_turn && turn != 1 {
            return Err(SpeculationSkipReason::NotFirstTurn { turn });
        }
        if mode == AgentMode::Guide {
            return Err(SpeculationSkipReason::GuideMode);
        }
        let (Some(table_id), Some(elements)) = (table_id, elements) else {
            return Err(SpeculationSkipReason::NoTable);
        };

        let cands = candidates_cross_platform(elements);
        let outcome = guess_detailed(task, &cands);
        let guess = match outcome {
            GuessOutcome::Matched(g) => g,
            other => return Err(SpeculationSkipReason::NoGuess(other)),
        };

        if is_irreversible_control(&guess.name) {
            return Err(SpeculationSkipReason::IrreversibleTarget {
                element_id: guess.element_id,
                name: guess.name,
            });
        }

        let policy = gate_policy(&guess);
        if !policy.would_ask_decider() {
            return Err(SpeculationSkipReason::GateWouldNotAsk {
                element_id: guess.element_id,
            });
        }

        let context = format_risk_context(task, recent_confirmed);
        let key = PrefetchKey::for_press(frame_seq, table_id, guess.element_id, None, &context);
        let (token, superseded_token) = self.prefetch_explicit(key.clone());

        Ok(PrefetchPlan {
            token,
            action: ActionCommand::ClickElement {
                id: guess.element_id,
            },
            guess,
            key,
            superseded_token,
        })
    }

    /// Convenience wrapper around [`Self::speculate_turn`] for native SkyStrike
    /// Windows UIA [`UiElement`] slices.
    #[allow(clippy::too_many_arguments)]
    pub fn speculate_ui_turn(
        &mut self,
        turn: usize,
        mode: AgentMode,
        task: &str,
        frame_seq: u64,
        table_id: Option<&str>,
        elements: Option<&[UiElement]>,
        recent_confirmed: &[&str],
        gate_policy: impl FnOnce(&FirstPressGuess) -> PrefetchGatePolicy,
    ) -> Result<PrefetchPlan, SpeculationSkipReason> {
        let converted: Option<Vec<TableElement>> = elements.map(|els| {
            els.iter()
                .enumerate()
                .map(|(i, el)| TableElement::from_ui_element(i + 1, el))
                .collect()
        });
        self.speculate_turn(
            turn,
            mode,
            task,
            frame_seq,
            table_id,
            converted.as_deref(),
            recent_confirmed,
            gate_policy,
        )
    }

    /// Arms the single prefetch slot directly (mirrors `SafetyGate.prefetch_risk`).
    ///
    /// Replaces any prior slot and returns `(new_token, superseded_in_flight_token)`.
    pub fn prefetch_explicit(&mut self, key: PrefetchKey) -> (u64, Option<u64>) {
        let superseded = self.drop_prefetched();
        let token = self.alloc_token();
        self.slot = Some(SlotState::InFlight { token, key });
        (token, superseded)
    }

    /// Records the decider's answer for an active in-flight prefetch token.
    ///
    /// Returns `true` if `token` matched the currently active in-flight slot, or
    /// `false` if it was already cancelled, consumed, or superseded.
    pub fn complete_prefetch(&mut self, token: u64, outcome: PrefetchedRiskOutcome) -> bool {
        let matches_active = matches!(
            self.slot,
            Some(SlotState::InFlight { token: active, .. }) if active == token
        );
        if !matches_active {
            return false;
        }
        if let Some(SlotState::InFlight { token, key }) = self.slot.take() {
            let sanitized = match outcome {
                PrefetchedRiskOutcome::Scored { score, backend } => PrefetchedRiskOutcome::Scored {
                    score: score.and_then(validate_risk_score),
                    backend,
                },
                other => other,
            };
            self.slot = Some(SlotState::Ready {
                token,
                key,
                outcome: sanitized,
            });
            return true;
        }
        false
    }

    /// Verifies an arriving planner line against the speculative prefetch slot
    /// and enforces mandatory irreversible/always-ask confirmation floors.
    ///
    /// Semantics match `safety/gate.py:risk`:
    /// - Consumes the slot on an exact match of `frame_seq`, `table_id`, `element_id`,
    ///   `command_line`, and `risk_prompt`.
    /// - Cancels and drops the slot immediately if the live `frame_seq` moved on or
    ///   the same `risk_prompt` arrived with mismatched frame/table/element metadata.
    /// - Leaves an unrelated prompt's slot on the same frame intact until either its
    ///   matching line arrives or [`Self::drop_prefetched`] runs at end of turn.
    /// - Always returns [`PreCommitDecision::RequireConfirmFloor`] when `always_ask`
    ///   is `true` or `target_name` triggers [`is_irreversible_control`], while still
    ///   consuming a matching prefetched answer so the decider is not queried twice.
    pub fn resolve_line(
        &mut self,
        key: &PrefetchKey,
        target_name: Option<&str>,
        always_ask: bool,
    ) -> PreCommitDecision {
        let floor_reason = if always_ask {
            Some(match target_name.map(str::trim).filter(|s| !s.is_empty()) {
                Some(name) => format!("Always-ask confirmation floor: {name}"),
                None => format!("Always-ask confirmation floor: {}", key.command_line),
            })
        } else {
            target_name
                .map(str::trim)
                .filter(|name| !name.is_empty() && is_irreversible_control(name))
                .map(|name| format!("Irreversible action control: {name}"))
        };

        let Some(slot_ref) = self.slot.as_ref() else {
            if let Some(reason) = floor_reason {
                return PreCommitDecision::RequireConfirmFloor {
                    element_id: key.element_id,
                    reason,
                    prefetched_outcome: None,
                    in_flight_token: None,
                    cancelled_token: None,
                };
            }
            return PreCommitDecision::AskFresh {
                cancelled_token: None,
                reason: MissReason::NoPrefetch,
            };
        };

        let active_key = slot_ref.key();
        let exact_match = active_key == key;

        if exact_match {
            let slot = self.slot.take().expect("checked above");
            if let Some(reason) = floor_reason {
                return match slot {
                    SlotState::Ready { outcome, .. } => PreCommitDecision::RequireConfirmFloor {
                        element_id: key.element_id,
                        reason,
                        prefetched_outcome: Some(outcome),
                        in_flight_token: None,
                        cancelled_token: None,
                    },
                    SlotState::InFlight { token, .. } => PreCommitDecision::RequireConfirmFloor {
                        element_id: key.element_id,
                        reason,
                        prefetched_outcome: None,
                        in_flight_token: Some(token),
                        cancelled_token: None,
                    },
                };
            }
            let action = ActionCommand::ClickElement { id: key.element_id };
            return match slot {
                SlotState::Ready { outcome, .. } => PreCommitDecision::UsePrefetched {
                    element_id: key.element_id,
                    action,
                    outcome,
                },
                SlotState::InFlight { token, .. } => PreCommitDecision::AwaitInFlight {
                    token,
                    element_id: key.element_id,
                    action,
                },
            };
        }

        // Determine miss reason and whether the active slot is now permanently stale.
        let (reason, invalidate_slot) = if active_key.frame_seq != key.frame_seq {
            (
                MissReason::FrameMismatch {
                    expected: active_key.frame_seq,
                    actual: key.frame_seq,
                },
                true,
            )
        } else if active_key.risk_prompt != key.risk_prompt {
            let reason = if active_key.element_id != key.element_id {
                MissReason::ElementMismatch {
                    expected: active_key.element_id,
                    actual: key.element_id,
                }
            } else if active_key.command_line != key.command_line {
                MissReason::CommandMismatch
            } else {
                MissReason::PromptContextMismatch
            };
            (reason, false)
        } else if active_key.table_id != key.table_id {
            (MissReason::TableMismatch, true)
        } else if active_key.element_id != key.element_id {
            (
                MissReason::ElementMismatch {
                    expected: active_key.element_id,
                    actual: key.element_id,
                },
                true,
            )
        } else {
            (MissReason::CommandMismatch, true)
        };

        let cancelled_token = if invalidate_slot {
            self.drop_prefetched()
        } else {
            None
        };

        if let Some(floor) = floor_reason {
            return PreCommitDecision::RequireConfirmFloor {
                element_id: key.element_id,
                reason: floor,
                prefetched_outcome: None,
                in_flight_token: None,
                cancelled_token,
            };
        }

        PreCommitDecision::AskFresh {
            cancelled_token,
            reason,
        }
    }

    /// Drops any unused prefetched entry at the end of a turn (`SafetyGate.drop_prefetched`).
    ///
    /// Returns the token of an in-flight query that the caller must cancel, if any.
    pub fn drop_prefetched(&mut self) -> Option<u64> {
        self.slot.take().and_then(|s| s.in_flight_token())
    }

    /// Returns the active prefetched key, if any.
    pub fn active_key(&self) -> Option<&PrefetchKey> {
        self.slot.as_ref().map(SlotState::key)
    }

    /// Returns the active slot's token, if any.
    pub fn active_token(&self) -> Option<u64> {
        self.slot.as_ref().map(SlotState::token)
    }

    /// Returns `true` if a speculative entry (in-flight or ready) is currently stored.
    pub fn has_active(&self) -> bool {
        self.slot.is_some()
    }

    /// Returns `true` if a speculative risk query is currently in flight.
    pub fn is_in_flight(&self) -> bool {
        matches!(self.slot, Some(SlotState::InFlight { .. }))
    }

    /// Returns `true` if a speculative risk answer has arrived and is ready for zero-wait commit.
    pub fn is_ready(&self) -> bool {
        matches!(self.slot, Some(SlotState::Ready { .. }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_field() -> TableElement {
        TableElement {
            id: 1,
            role: "AXTextField".into(),
            placeholder: Some("Search".into()),
            enabled: true,
            ..TableElement::default()
        }
    }

    fn sample_search() -> TableElement {
        TableElement::new(2, "AXButton", "Search")
    }

    fn sample_actions() -> TableElement {
        TableElement::new(3, "AXButton", "Actions")
    }

    fn sample_delete() -> TableElement {
        TableElement::new(4, "AXButton", "Delete")
    }

    fn ui_el(id_num: i32, control_type: &str, name: &str, enabled: bool) -> UiElement {
        UiElement {
            runtime_id: vec![1, id_num],
            name: name.into(),
            control_type: control_type.into(),
            bounds: [10, 10, 110, 40],
            is_enabled: enabled,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }
    }

    #[test]
    fn candidates_are_named_enabled_pressable_in_table_order() {
        let mut off = TableElement::new(5, "AXButton", "Archive");
        off.enabled = false;
        let unnamed = TableElement {
            id: 6,
            role: "AXButton".into(),
            enabled: true,
            ..TableElement::default()
        };
        let mut pw = TableElement::new(7, "AXButton", "Secret");
        pw.is_password = true;

        let table = [
            sample_field(),
            sample_search(),
            sample_actions(),
            off,
            unnamed,
            pw,
        ];
        let ids: Vec<usize> = candidates(&table).into_iter().map(|c| c.id).collect();
        assert_eq!(ids, vec![2, 3]);
    }

    #[test]
    fn candidates_are_capped_at_max_candidates() {
        let many: Vec<TableElement> = (1..40)
            .map(|n| TableElement::new(n, "AXButton", format!("B{n}")))
            .collect();
        let cands = candidates(&many);
        assert_eq!(cands.len(), MAX_CANDIDATES);
        assert_eq!(cands.first().unwrap().id, 1);
        assert_eq!(cands.last().unwrap().id, MAX_CANDIDATES);
    }

    #[test]
    fn element_name_follows_freefall_priority_chain() {
        let mut el = TableElement {
            id: 9,
            role: "button".into(),
            title: Some("   ".into()),
            label: Some("  Export PDF  ".into()),
            placeholder: Some("Ignored".into()),
            help: Some("Tooltip".into()),
            element_id: Some("btn-export".into()),
            enabled: true,
            is_password: false,
        };
        assert_eq!(element_name(&el), Some("Export PDF"));

        el.label = None;
        assert_eq!(element_name(&el), Some("Ignored"));

        el.placeholder = Some("".into());
        assert_eq!(element_name(&el), Some("Tooltip"));

        el.help = None;
        assert_eq!(element_name(&el), Some("btn-export"));

        el.element_id = None;
        assert_eq!(element_name(&el), None);
    }

    #[test]
    fn guess_picks_unique_element_named_by_request() {
        let task = "Open the Actions menu and choose Archive.";
        let cands = candidates(&[sample_field(), sample_search(), sample_actions()]);
        assert_eq!(guess(task, &cands), Some(3));
        assert_eq!(
            guess("Type Jev, then press the Search button.", &cands),
            Some(2)
        );
    }

    #[test]
    fn no_guess_without_shared_word_on_tie_or_stop_words_only() {
        let search_all = TableElement::new(7, "AXButton", "Search all");
        let cands = candidates(&[sample_search(), sample_actions(), search_all]);

        assert_eq!(guess("Open the settings.", &cands), None);
        assert_eq!(
            guess_detailed("Search for Jev.", &cands),
            GuessOutcome::AmbiguousTie {
                top_score: 1,
                tied_ids: vec![7, 2],
            }
        );

        let only_actions = candidates(&[sample_actions()]);
        assert_eq!(
            guess_detailed("The menu of this app.", &only_actions),
            GuessOutcome::NoWordOverlap
        );
        assert_eq!(
            guess_detailed(
                "a an the to of in on for and or my this that it is be",
                &only_actions
            ),
            GuessOutcome::NoWordOverlap
        );
    }

    #[test]
    fn multi_word_overlap_beats_single_word_and_deduplicates_repeated_words() {
        let cands = candidates(&[
            TableElement::new(1, "button", "Save"),
            TableElement::new(2, "button", "Save Draft"),
        ]);
        // Repeated word "save" in task still counts as 1 word for #1, while #2 matches both "save" and "draft".
        assert_eq!(guess("Save save the draft now", &cands), Some(2));
        // Without "draft", both tie at 1 ("save") -> None.
        assert_eq!(guess("Save save save", &cands), None);
    }

    #[test]
    fn words_handles_unicode_underscores_and_punctuation() {
        let w = words("Click `save_file` — Café 2026! Don't stop.");
        assert!(w.contains("click"));
        assert!(w.contains("save_file"));
        assert!(w.contains("café"));
        assert!(w.contains("2026"));
        assert!(w.contains("don"));
        assert!(w.contains("t"));
        assert!(w.contains("stop"));
        assert!(!w.contains("the"));
    }

    #[test]
    fn uia_elements_bridge_filters_non_pressable_and_password_fields() {
        let mut pw = ui_el(4, "Button", "Unlock", true);
        pw.is_password = true;
        let els = [
            ui_el(1, "Edit", "Search", true),
            ui_el(2, "Button", "Search", true),
            ui_el(3, "MenuItem", "Actions", true),
            pw,
            ui_el(5, "Button", "Disabled", false),
        ];
        let cands = candidates_from_ui_elements(&els);
        assert_eq!(cands.iter().map(|c| c.id).collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(
            guess_for_ui_elements("Open the Actions menu", &els),
            Some(3)
        );
    }

    #[test]
    fn speculative_prefetch_hits_on_same_frame_and_context_with_zero_reask() {
        let task = "Open the Actions menu and choose Archive.";
        let table = [sample_field(), sample_search(), sample_actions()];
        let mut engine = FirstPressEngine::new();

        let plan = engine
            .speculate_turn(
                1,
                AgentMode::Drive,
                task,
                42,
                Some("e1"),
                Some(&table),
                &[],
                |g| PrefetchGatePolicy::for_element_name(&g.name),
            )
            .expect("turn 1 should speculate on Actions #3");

        assert_eq!(plan.guess.element_id, 3);
        assert_eq!(plan.key.command_line, "press #3");
        assert!(
            plan.key
                .risk_prompt
                .starts_with("Proposed action: press #3\n")
        );
        assert!(engine.is_in_flight());

        // Complete early while planner is still writing.
        assert!(engine.complete_prefetch(plan.token, PrefetchedRiskOutcome::scored(0.0, "fake")));
        assert!(engine.is_ready());

        // Planner emits `press #3` on the exact same frame and context -> hit!
        let decision = engine.resolve_line(&plan.key, Some("Actions"), false);
        assert_eq!(
            decision,
            PreCommitDecision::UsePrefetched {
                element_id: 3,
                action: ActionCommand::ClickElement { id: 3 },
                outcome: PrefetchedRiskOutcome::scored(0.0, "fake"),
            }
        );
        // Single-use: slot is now empty.
        assert!(!engine.has_active());
    }

    #[test]
    fn speculative_prefetch_awaits_if_still_in_flight_on_exact_match() {
        let mut engine = FirstPressEngine::new();
        let key = PrefetchKey::for_press(10, "e1", 3, None, "Task: x\nRecent: ");
        let (tok, superseded) = engine.prefetch_explicit(key.clone());
        assert_eq!(superseded, None);

        let decision = engine.resolve_line(&key, Some("Actions"), false);
        assert_eq!(
            decision,
            PreCommitDecision::AwaitInFlight {
                token: tok,
                element_id: 3,
                action: ActionCommand::ClickElement { id: 3 },
            }
        );
        assert!(!engine.has_active());
    }

    #[test]
    fn different_frame_or_context_forces_fresh_check_and_cancels_stale() {
        let mut engine = FirstPressEngine::new();
        let k1 = PrefetchKey::for_press(1, "e1", 3, None, "Task: x\nRecent: ");
        let (tok1, _) = engine.prefetch_explicit(k1);

        // Different frame -> cancels stale in-flight prefetch and asks fresh.
        let k_frame2 = PrefetchKey::for_press(2, "e1", 3, None, "Task: x\nRecent: ");
        assert_eq!(
            engine.resolve_line(&k_frame2, Some("Actions"), false),
            PreCommitDecision::AskFresh {
                cancelled_token: Some(tok1),
                reason: MissReason::FrameMismatch {
                    expected: 1,
                    actual: 2,
                },
            }
        );
        assert!(!engine.has_active());

        // Different context on the same frame -> asks fresh; unused prefetch cancelled on drop.
        let k_ctx1 = PrefetchKey::for_press(5, "e1", 3, None, "Task: x\nRecent: ");
        let (tok2, _) = engine.prefetch_explicit(k_ctx1);
        let k_ctx2 = PrefetchKey::for_press(5, "e1", 3, None, "Task: x\nRecent: clicked");
        assert_eq!(
            engine.resolve_line(&k_ctx2, Some("Actions"), false),
            PreCommitDecision::AskFresh {
                cancelled_token: None,
                reason: MissReason::PromptContextMismatch,
            }
        );
        assert_eq!(engine.drop_prefetched(), Some(tok2));
        assert!(!engine.has_active());
    }

    #[test]
    fn irreversible_or_always_ask_target_still_requires_confirm_even_with_low_early_score() {
        let mut engine = FirstPressEngine::new();
        let key = PrefetchKey::for_press(1, "e1", 4, None, "Task: x\nRecent: ");
        let (tok, _) = engine.prefetch_explicit(key.clone());
        assert!(engine.complete_prefetch(tok, PrefetchedRiskOutcome::scored(0.0, "fake")));

        // Delete is irreversible -> consumes prefetched answer (no second ask), still enforces confirm!
        let decision = engine.resolve_line(&key, Some("Delete"), false);
        assert!(matches!(
            decision,
            PreCommitDecision::RequireConfirmFloor {
                element_id: 4,
                prefetched_outcome: Some(PrefetchedRiskOutcome::Scored {
                    score: Some(s),
                    ..
                }),
                in_flight_token: None,
                cancelled_token: None,
                ..
            } if s == 0.0
        ));
        assert!(!engine.has_active());

        // Frame advance before an irreversible line still surfaces cancelled_token for cleanup.
        let k_old = PrefetchKey::for_press(10, "e1", 3, None, "Task: x\nRecent: ");
        let (stale_tok, _) = engine.prefetch_explicit(k_old);
        let k_del_new_frame = PrefetchKey::for_press(11, "e1", 4, None, "Task: x\nRecent: ");
        assert!(matches!(
            engine.resolve_line(&k_del_new_frame, Some("Delete"), false),
            PreCommitDecision::RequireConfirmFloor {
                element_id: 4,
                prefetched_outcome: None,
                in_flight_token: None,
                cancelled_token: Some(tok),
                ..
            } if tok == stale_tok
        ));
        assert!(!engine.has_active());
    }

    #[test]
    fn speculate_turn_skips_guide_mode_missing_table_later_turns_and_irreversible_targets() {
        let mut engine = FirstPressEngine::new();
        let table = [
            sample_field(),
            sample_search(),
            sample_actions(),
            sample_delete(),
        ];

        // Guide mode -> skipped.
        assert_eq!(
            engine.speculate_turn(
                1,
                AgentMode::Guide,
                "Open Actions",
                1,
                Some("e1"),
                Some(&table),
                &[],
                |_| PrefetchGatePolicy::default(),
            ),
            Err(SpeculationSkipReason::GuideMode)
        );

        // No table -> skipped.
        assert_eq!(
            engine.speculate_turn(
                1,
                AgentMode::Drive,
                "Open Actions",
                1,
                None,
                None,
                &[],
                |_| PrefetchGatePolicy::default(),
            ),
            Err(SpeculationSkipReason::NoTable)
        );

        // Turn 2 -> skipped under default policy.
        assert_eq!(
            engine.speculate_turn(
                2,
                AgentMode::Drive,
                "Open Actions",
                1,
                Some("e1"),
                Some(&table),
                &[],
                |_| PrefetchGatePolicy::default(),
            ),
            Err(SpeculationSkipReason::NotFirstTurn { turn: 2 })
        );

        // Irreversible target ("Delete") -> never prefetched.
        assert_eq!(
            engine.speculate_turn(
                1,
                AgentMode::Drive,
                "Click Delete",
                1,
                Some("e1"),
                Some(&table),
                &[],
                |g| PrefetchGatePolicy::for_element_name(&g.name),
            ),
            Err(SpeculationSkipReason::IrreversibleTarget {
                element_id: 4,
                name: "Delete".into(),
            })
        );

        // Fast-allowed target -> gate would not ask decider -> skipped.
        assert_eq!(
            engine.speculate_turn(
                1,
                AgentMode::Drive,
                "Open Actions",
                1,
                Some("e1"),
                Some(&table),
                &[],
                |_| PrefetchGatePolicy {
                    fast_allowed: true,
                    ..PrefetchGatePolicy::default()
                },
            ),
            Err(SpeculationSkipReason::GateWouldNotAsk { element_id: 3 })
        );
        assert!(!engine.has_active());
    }

    #[test]
    fn early_failure_and_invalid_scores_preserve_fail_closed_semantics() {
        let mut engine = FirstPressEngine::new();
        let key = PrefetchKey::for_press(7, "e1", 3, None, "Task: x\nRecent: ");
        let (tok, _) = engine.prefetch_explicit(key.clone());

        // Non-finite / out-of-range scores sanitize to None.
        assert!(engine.complete_prefetch(
            tok,
            PrefetchedRiskOutcome::Scored {
                score: Some(f64::NAN),
                backend: "decider".into(),
            },
        ));
        match engine.resolve_line(&key, Some("Actions"), false) {
            PreCommitDecision::UsePrefetched { outcome, .. } => {
                assert!(outcome.requires_fallback_or_confirm());
                assert_eq!(outcome.usable_score(), None);
            }
            other => panic!("expected UsePrefetched with unusable score, got {other:?}"),
        }

        // Failed decider outcome propagates faithfully.
        let (tok2, _) = engine.prefetch_explicit(key.clone());
        assert!(engine.complete_prefetch(
            tok2,
            PrefetchedRiskOutcome::Failed {
                error: "RuntimeError: down".into(),
                backend: "local (decider failed: RuntimeError)".into(),
            },
        ));
        match engine.resolve_line(&key, Some("Actions"), false) {
            PreCommitDecision::UsePrefetched { outcome, .. } => {
                assert!(outcome.requires_fallback_or_confirm());
                assert!(matches!(outcome, PrefetchedRiskOutcome::Failed { .. }));
            }
            other => panic!("expected UsePrefetched with Failed outcome, got {other:?}"),
        }

        // Completing an already-cancelled or stale token is ignored.
        assert!(!engine.complete_prefetch(tok2, PrefetchedRiskOutcome::scored(0.0, "late")));
    }

    #[test]
    fn format_risk_context_caps_recent_confirmed_to_last_four() {
        let recent = ["a", "b", "c", "d", "e", "f"];
        assert_eq!(
            format_risk_context("Archive item", &recent),
            "Task: Archive item\nRecent: c; d; e; f"
        );
    }

    #[test]
    fn new_prefetch_supersedes_and_returns_previous_in_flight_token() {
        let mut engine = FirstPressEngine::new();
        let k1 = PrefetchKey::for_press(1, "e1", 2, None, "Task: a\nRecent: ");
        let k2 = PrefetchKey::for_press(1, "e1", 3, None, "Task: b\nRecent: ");

        let (t1, sup1) = engine.prefetch_explicit(k1);
        assert_eq!(sup1, None);
        let (t2, sup2) = engine.prefetch_explicit(k2);
        assert_eq!(sup2, Some(t1));
        assert_ne!(t1, t2);
        assert_eq!(engine.drop_prefetched(), Some(t2));
    }
}
