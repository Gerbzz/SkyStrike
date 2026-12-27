//! Indexed accessibility element table, compact LLM context formatter,
//! and client-side stale-target verification.
//!
//! Clean-room pure-Rust implementation of Freefall's `elements.py` (brain-side
//! `ax.elements` wire validation, sanitization, compact prompt formatting, and
//! frame-synchronized store) and `ElementTable.swift` (client-side priority
//! ordering, numbering, ring-buffer table store, and pre-action stale checks).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::CoordinateSpace;

/// Maximum number of elements carried in a prompt table.
pub const MAX_ELEMENTS: usize = 150;

/// Maximum number of raw elements accepted on the wire before outright refusal.
pub const MAX_WIRE_ELEMENTS: usize = 300;

/// Maximum length (in Unicode scalar values) of any cleaned text field.
pub const MAX_TEXT: usize = 200;

/// Maximum length (in Unicode scalar values) of a cleaned role string.
pub const MAX_ROLE_LEN: usize = 64;

/// Maximum length (in Unicode scalar values) of a table identifier.
pub const MAX_TABLE_ID_LEN: usize = 64;

/// Maximum length of names and values rendered in prompt element lines.
pub const PROMPT_VALUE_CHARS: usize = 60;

/// Maximum length of element names rendered in `state_text`.
pub const STATE_NAME_CHARS: usize = 40;

/// Maximum length of element names rendered in `describe`.
pub const DESCRIBE_NAME_CHARS: usize = 80;

/// Default element cap for `ElementTable::state_text`.
pub const DEFAULT_STATE_LIMIT: usize = 40;

/// Default ring-buffer capacity for `ClientElementTableStore`.
pub const DEFAULT_TABLE_STORE_CAPACITY: usize = 8;

/// Rounding tolerance (in points) when checking if an element's frame moved.
pub const STALE_FRAME_TOLERANCE: f64 = 1.0;

/// Password / secure field roles whose text attributes are stripped so secrets
/// never reach the model or safety logs.
pub const SECURE_ROLES: &[&str] = &["AXSecureTextField", "password text", "password"];

/// Overlay layers listed ahead of background controls so the model targets
/// what is visually on top.
pub const LAYERS: &[&str] = &["menu", "popover", "sheet", "dialog"];

/// Roles considered directly actionable (macOS AX roles plus cross-platform
/// Windows/Linux UIA/AT-SPI normalized control names).
pub const ACTIONABLE_ROLES: &[&str] = &[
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

/// Returns `true` if `role` is a password / secure input role.
pub fn is_secure_role(role: &str) -> bool {
    SECURE_ROLES.contains(&role)
}

/// Returns `true` if `role` is an actionable control role.
pub fn is_actionable_role(role: &str) -> bool {
    ACTIONABLE_ROLES.contains(&role)
}

/// Overlay layer an element sits in above the main window content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElementLayer {
    Menu,
    Popover,
    Sheet,
    Dialog,
}

impl ElementLayer {
    /// Parses a wire layer name (`"menu"`, `"popover"`, `"sheet"`, `"dialog"`).
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "menu" => Some(Self::Menu),
            "popover" => Some(Self::Popover),
            "sheet" => Some(Self::Sheet),
            "dialog" => Some(Self::Dialog),
            _ => None,
        }
    }

    /// Canonical lowercase wire / prompt representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Menu => "menu",
            Self::Popover => "popover",
            Self::Sheet => "sheet",
            Self::Dialog => "dialog",
        }
    }
}

impl fmt::Display for ElementLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validation errors returned when parsing an `ax.elements` wire payload.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ElementTableError {
    #[error("invalid element table id")]
    InvalidTableId,
    #[error("invalid element table frame_seq")]
    InvalidFrameSeq,
    #[error("invalid element table frame size")]
    InvalidFrameSize,
    #[error("invalid or oversized element list")]
    InvalidOrOversizedElements,
    #[error("invalid or oversized offscreen element list")]
    InvalidOrOversizedOffscreen,
    #[error("invalid element id: {n}")]
    InvalidElementId { n: i64 },
    #[error("duplicate element id: #{n}")]
    DuplicateElementId { n: u32 },
    #[error("invalid element: {reason}")]
    InvalidElement { reason: &'static str },
}

/// Raw accessibility element as transmitted on the `ax.elements` wire contract
/// (mirrors Freefall's `AXElementInfo`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WireElement {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// 1-based element table id (`ax.elements` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<i64>,
    /// `Some(false)` when disabled; omitted (`None`) when enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Accessibility help text / tooltip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// Nearest named ancestor for an otherwise unnamed element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestor: Option<String>,
    /// Title and text of the dialog, sheet, or alert containing this element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    /// Open overlay layer (`"menu"`, `"popover"`, `"sheet"`, `"dialog"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
}

/// Raw `ax.elements` wire payload (either a full table or an `unchanged: true`
/// heartbeat advancing `frame_seq`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WireElementTable {
    pub table: String,
    pub frame_seq: i64,
    /// `[width, height]` of the frame that element rects belong to.
    pub frame: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<Vec<WireElement>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offscreen: Option<Vec<WireElement>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unchanged: Option<bool>,
}

/// Validated, sanitized accessibility element stored inside an [`ElementTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedElement {
    pub role: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ancestor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<ElementLayer>,
    #[serde(default)]
    pub offscreen: bool,
}

impl IndexedElement {
    /// Center point `(cx, cy)` in frame pixels (`x + w / 2`, `y + h / 2`).
    pub fn center(&self) -> (i32, i32) {
        let cx = i64::from(self.x) + i64::from(self.w) / 2;
        let cy = i64::from(self.y) + i64::from(self.h) / 2;
        (cx as i32, cy as i32)
    }

    /// Center point mapped into `space` (`Pixels` or `Norm1000`).
    pub fn center_in_space(&self, space: CoordinateSpace, width: u32, height: u32) -> (i32, i32) {
        let (cx, cy) = self.center();
        match space {
            CoordinateSpace::Pixels => (cx, cy),
            CoordinateSpace::Norm1000 => {
                let w = f64::from(width.max(1));
                let h = f64::from(height.max(1));
                let nx = (f64::from(cx) * 1000.0 / w).round_ties_even() as i32;
                let ny = (f64::from(cy) * 1000.0 / h).round_ties_even() as i32;
                (nx, ny)
            }
        }
    }

    /// Normalized role name (`"AXButton"` -> `"button"`, `"AXTextField"` -> `"textfield"`).
    pub fn normalized_role(&self) -> String {
        let stripped = self.role.strip_prefix("AX").unwrap_or(&self.role);
        let lowered = stripped.to_lowercase();
        if lowered.is_empty() {
            "element".to_owned()
        } else {
            lowered
        }
    }

    /// Primary visible name: first non-empty among `title`, `label`,
    /// `placeholder`, `help` (tooltip), then `id`.
    pub fn visible_name(&self) -> Option<&str> {
        [
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.help.as_deref(),
            self.id.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|s| !s.is_empty())
    }

    /// Every name the element goes by (for safety-gate name matching): all of
    /// `title`, `label`, `placeholder`, `help`, `id`, falling back to `ancestor`
    /// when the element has no name of its own.
    pub fn all_names(&self) -> Vec<&str> {
        let mut out: Vec<&str> = [
            self.title.as_deref(),
            self.label.as_deref(),
            self.placeholder.as_deref(),
            self.help.as_deref(),
            self.id.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

        if out.is_empty()
            && let Some(ancestor) = self.ancestor.as_deref().map(str::trim)
            && !ancestor.is_empty()
        {
            out.push(ancestor);
        }
        out
    }

    /// Human-readable description: `button "Send"`, or `button in "Toolbar"`
    /// when unnamed with an ancestor, or just `button`.
    pub fn describe(&self) -> String {
        let role = self.normalized_role();
        if let Some(name) = self.visible_name() {
            return format!(
                "{role} {}",
                quote_text(truncate_chars(name, DESCRIBE_NAME_CHARS))
            );
        }
        if let Some(ancestor) = self.ancestor.as_deref().map(str::trim)
            && !ancestor.is_empty()
        {
            return format!(
                "{role} in {}",
                quote_text(truncate_chars(ancestor, DESCRIBE_NAME_CHARS))
            );
        }
        role
    }

    /// Dialog, sheet, or alert text surrounding the element, or `""`.
    pub fn dialog_text(&self) -> &str {
        self.dialog.as_deref().map(str::trim).unwrap_or("")
    }

    /// Returns `true` if this element has a password / secure role.
    pub fn is_secure(&self) -> bool {
        is_secure_role(&self.role)
    }

    /// Returns `true` if this element has an actionable role.
    pub fn is_actionable(&self) -> bool {
        is_actionable_role(&self.role)
    }
}

/// Validated, numbered element table for a specific frame size and sequence.
///
/// Preserves the client's priority ordering (overlay layers first, then enabled
/// actionable controls, disabled controls, and static text/images) while
/// offering `O(1)` lookup by element id `#n`.
#[derive(Debug, Clone)]
pub struct ElementTable {
    pub table: String,
    pub frame_seq: u32,
    pub width: u32,
    pub height: u32,
    entries: Vec<(u32, IndexedElement)>,
    index: HashMap<u32, usize>,
    pub truncated: bool,
    pub received_at: Instant,
    /// Offscreen elements (scrolled/collapsed out of view). Retained for
    /// safety-gate name checks only; never emitted into prompt lines.
    pub offscreen: Vec<IndexedElement>,
}

impl PartialEq for ElementTable {
    fn eq(&self, other: &Self) -> bool {
        self.table == other.table
            && self.frame_seq == other.frame_seq
            && self.width == other.width
            && self.height == other.height
            && self.entries == other.entries
            && self.truncated == other.truncated
            && self.offscreen == other.offscreen
    }
}

impl Eq for ElementTable {}

impl ElementTable {
    /// Constructs a new `ElementTable` from already-validated entries.
    pub fn new(
        table: String,
        frame_seq: u32,
        width: u32,
        height: u32,
        entries: Vec<(u32, IndexedElement)>,
        truncated: bool,
        offscreen: Vec<IndexedElement>,
    ) -> Self {
        let mut index = HashMap::with_capacity(entries.len());
        for (pos, (n, _)) in entries.iter().enumerate() {
            index.insert(*n, pos);
        }
        Self {
            table,
            frame_seq,
            width,
            height,
            entries,
            index,
            truncated,
            received_at: Instant::now(),
            offscreen,
        }
    }

    /// Looks up element `#n` in `O(1)`.
    pub fn get(&self, n: u32) -> Option<&IndexedElement> {
        self.index.get(&n).map(|&pos| &self.entries[pos].1)
    }

    /// Number of visible elements in this table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has no visible elements.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates `(id, element)` pairs in client priority order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &IndexedElement)> {
        self.entries.iter().map(|(n, el)| (*n, el))
    }

    /// Returns `true` when this table's coordinate dimensions match `(width, height)`.
    pub fn fits(&self, width: u32, height: u32) -> bool {
        self.width == width && self.height == height
    }

    /// Compact LLM prompt lines: `#2 button "Search" @734,144`.
    ///
    /// Coordinates are the element's center in `space` (`Pixels` or `Norm1000`)
    /// so the model can correlate element ids with the screenshot.
    pub fn lines(&self, space: CoordinateSpace, limit: usize) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len().min(limit));
        for (n, el) in self.entries.iter().take(limit) {
            let (cx, cy) = el.center_in_space(space, self.width, self.height);
            let name = el.visible_name();
            let mut line = format!("#{n} {}", el.normalized_role());
            if let Some(name) = name {
                line.push(' ');
                line.push_str(&quote_text(truncate_chars(name, PROMPT_VALUE_CHARS)));
            }
            if let Some(value) = el.value.as_deref()
                && !value.is_empty()
                && Some(value) != name
            {
                line.push_str(" = ");
                line.push_str(&quote_text(truncate_chars(value, PROMPT_VALUE_CHARS)));
            }
            if !el.enabled {
                line.push_str(" (disabled)");
            }
            if let Some(layer) = el.layer {
                line.push_str(&format!(" (in open {layer})"));
            }
            line.push_str(&format!(" @{cx},{cy}"));
            out.push(line);
        }
        out
    }

    /// Joins [`Self::lines`] into a newline-delimited LLM prompt context block.
    pub fn format_context(&self, space: CoordinateSpace, limit: usize) -> String {
        self.lines(space, limit).join("\n")
    }

    /// Compact semicolon-separated summary of element names and values for
    /// decision questions (`"App state ..."`).
    pub fn state_text(&self, limit: usize) -> String {
        let mut parts = Vec::new();
        for (_, el) in self.entries.iter().take(limit) {
            let name = el.visible_name();
            let value = el.value.as_deref().filter(|v| !v.is_empty());
            if name.is_none() && value.is_none() {
                continue;
            }
            let mut s = match name {
                Some(n) => format!(
                    "{} {}",
                    el.normalized_role(),
                    quote_text(truncate_chars(n, STATE_NAME_CHARS))
                ),
                None => el.normalized_role(),
            };
            if let Some(v) = value
                && Some(v) != name
            {
                s.push_str(" = ");
                s.push_str(&quote_text(truncate_chars(v, PROMPT_VALUE_CHARS)));
            }
            parts.push(s);
        }
        parts.join("; ")
    }
}

/// Validates and parses an `ax.elements` wire payload into an [`ElementTable`].
///
/// Drops elements whose center lies outside `[0, width) x [0, height)` and caps
/// both visible and offscreen lists at [`MAX_ELEMENTS`] while preserving the
/// client's priority order.
pub fn parse_table(data: &WireElementTable) -> Result<ElementTable, ElementTableError> {
    if !is_valid_table_id(&data.table) {
        return Err(ElementTableError::InvalidTableId);
    }
    let seq =
        validate_non_negative_i32(data.frame_seq).ok_or(ElementTableError::InvalidFrameSeq)?;
    if data.frame.len() != 2 {
        return Err(ElementTableError::InvalidFrameSize);
    }
    let width = validate_positive_i32(data.frame[0]).ok_or(ElementTableError::InvalidFrameSize)?;
    let height = validate_positive_i32(data.frame[1]).ok_or(ElementTableError::InvalidFrameSize)?;

    let els = data
        .elements
        .as_deref()
        .ok_or(ElementTableError::InvalidOrOversizedElements)?;
    if els.len() > MAX_WIRE_ELEMENTS {
        return Err(ElementTableError::InvalidOrOversizedElements);
    }

    let hidden = data.offscreen.as_deref().unwrap_or(&[]);
    if hidden.len() > MAX_WIRE_ELEMENTS {
        return Err(ElementTableError::InvalidOrOversizedOffscreen);
    }

    let mut out = Vec::with_capacity(els.len().min(MAX_ELEMENTS));
    let mut seen = HashSet::with_capacity(els.len().min(MAX_ELEMENTS));

    for wire in els {
        let raw_n = wire.n.ok_or(ElementTableError::InvalidElement {
            reason: "missing n",
        })?;
        let n =
            validate_positive_i32(raw_n).ok_or(ElementTableError::InvalidElementId { n: raw_n })?;
        if !seen.insert(n) {
            return Err(ElementTableError::DuplicateElementId { n });
        }
        if let Some(el) = parse_element(wire, width, height, false)? {
            out.push((n, el));
            if out.len() >= MAX_ELEMENTS {
                break;
            }
        }
    }

    let capped = out.len() >= MAX_ELEMENTS && els.len() > out.len();

    let mut offscreen = Vec::with_capacity(hidden.len().min(MAX_ELEMENTS));
    for wire in hidden {
        if let Some(el) = parse_element(wire, width, height, true)? {
            offscreen.push(el);
            if offscreen.len() >= MAX_ELEMENTS {
                break;
            }
        }
    }

    let truncated = data.truncated == Some(true) || capped;
    Ok(ElementTable::new(
        data.table.clone(),
        seq,
        width,
        height,
        out,
        truncated,
        offscreen,
    ))
}

fn parse_element(
    wire: &WireElement,
    frame_w: u32,
    frame_h: u32,
    offscreen: bool,
) -> Result<Option<IndexedElement>, ElementTableError> {
    let raw_role = clean_text(&wire.role).ok_or(ElementTableError::InvalidElement {
        reason: "empty role",
    })?;
    if wire.w <= 0 || wire.h <= 0 {
        return Ok(None);
    }
    let cx = i64::from(wire.x) + i64::from(wire.w) / 2;
    let cy = i64::from(wire.y) + i64::from(wire.h) / 2;
    if !(0 <= cx && cx < i64::from(frame_w) && 0 <= cy && cy < i64::from(frame_h)) {
        return Ok(None);
    }

    let secure = is_secure_role(&raw_role);
    let role = truncate_chars(&raw_role, MAX_ROLE_LEN).to_owned();

    // Password / secure fields are listed by role and frame only; any text
    // fields sent by the client are stripped.
    let clean_opt = |opt: &Option<String>| -> Option<String> {
        if secure {
            None
        } else {
            opt.as_deref().and_then(clean_text)
        }
    };

    Ok(Some(IndexedElement {
        role,
        x: wire.x,
        y: wire.y,
        w: wire.w,
        h: wire.h,
        title: clean_opt(&wire.title),
        label: clean_opt(&wire.label),
        placeholder: clean_opt(&wire.placeholder),
        id: clean_opt(&wire.id),
        value: clean_opt(&wire.value),
        help: clean_opt(&wire.help),
        ancestor: clean_opt(&wire.ancestor),
        dialog: clean_opt(&wire.dialog),
        enabled: wire.enabled != Some(false),
        layer: wire.layer.as_deref().and_then(ElementLayer::parse),
        offscreen,
    }))
}

/// Result of feeding a [`WireElementTable`] into an [`ElementStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveOutcome {
    /// A full element table was validated and stored.
    Replaced,
    /// An `unchanged: true` update matched the current table and advanced `frame_seq`.
    UnchangedAdvanced,
    /// An `unchanged: true` update did not match the current table and was ignored.
    UnchangedIgnored,
}

/// Brain-side holder for the newest [`ElementTable`] from the client.
#[derive(Debug, Default)]
pub struct ElementStore {
    latest: Option<ElementTable>,
    received: u64,
    generation: u64,
}

impl ElementStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the current table unconditionally.
    pub fn put(&mut self, table: ElementTable) {
        self.latest = Some(table);
        self.received += 1;
        self.generation += 1;
    }

    /// Processes an `ax.elements` wire payload (either full table or
    /// `unchanged: true` heartbeat).
    pub fn receive(
        &mut self,
        data: &WireElementTable,
    ) -> Result<ReceiveOutcome, ElementTableError> {
        if data.unchanged == Some(true) {
            if let Some(current) = self.latest.as_mut()
                && data.table == current.table
                && let Some(seq) = validate_non_negative_i32(data.frame_seq)
                && data.frame.len() == 2
                && data.frame[0] == i64::from(current.width)
                && data.frame[1] == i64::from(current.height)
            {
                current.frame_seq = current.frame_seq.max(seq);
                self.received += 1;
                return Ok(ReceiveOutcome::UnchangedAdvanced);
            }
            return Ok(ReceiveOutcome::UnchangedIgnored);
        }
        let table = parse_table(data)?;
        self.put(table);
        Ok(ReceiveOutcome::Replaced)
    }

    /// Drops the latest table (e.g., on disconnect or target switch).
    pub fn clear(&mut self) {
        self.latest = None;
    }

    /// Returns the newest table, regardless of frame size.
    pub fn latest(&self) -> Option<&ElementTable> {
        self.latest.as_ref()
    }

    /// Returns the newest table only if its dimensions match `(width, height)`.
    pub fn for_frame(&self, width: u32, height: u32) -> Option<&ElementTable> {
        self.latest.as_ref().filter(|t| t.fits(width, height))
    }

    /// Total number of accepted updates (full tables + matching `unchanged` heartbeats).
    pub fn received(&self) -> u64 {
        self.received
    }

    /// Monotonic counter incremented only when table contents are replaced
    /// (not on `unchanged` heartbeats).
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// Thread-safe, condition-variable-backed [`ElementStore`] supporting bounded
/// waits for frame-synchronized tables (`wait_for`) and content replacements
/// (`next_table`), matching `elements.py::ElementStore` without requiring async.
#[derive(Debug, Default)]
pub struct SyncElementStore {
    inner: Mutex<ElementStore>,
    changed: Condvar,
    replaced: Condvar,
}

impl SyncElementStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&self, table: ElementTable) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.put(table);
        self.changed.notify_all();
        self.replaced.notify_all();
    }

    pub fn receive(&self, data: &WireElementTable) -> Result<ReceiveOutcome, ElementTableError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = guard.receive(data)?;
        match outcome {
            ReceiveOutcome::Replaced => {
                self.changed.notify_all();
                self.replaced.notify_all();
            }
            ReceiveOutcome::UnchangedAdvanced => {
                self.changed.notify_all();
            }
            ReceiveOutcome::UnchangedIgnored => {}
        }
        Ok(outcome)
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn latest(&self) -> Option<ElementTable> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.latest().cloned()
    }

    pub fn for_frame(&self, width: u32, height: u32) -> Option<ElementTable> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.for_frame(width, height).cloned()
    }

    pub fn received(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.received()
    }

    pub fn generation(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.generation()
    }

    /// Waits up to `timeout` for a table whose `frame_seq >= seq` (when at
    /// least one table has been received), returning it only if it fits
    /// `(width, height)`.
    pub fn wait_for(
        &self,
        seq: u32,
        width: u32,
        height: u32,
        timeout: Duration,
    ) -> Option<ElementTable> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(t) = guard.latest()
                && t.frame_seq >= seq
            {
                break;
            }
            if guard.received() == 0 {
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (new_guard, wait_res) = self
                .changed
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = new_guard;
            if wait_res.timed_out() {
                break;
            }
        }
        guard.for_frame(width, height).cloned()
    }

    /// Waits for new table contents whose `generation > previous_generation`.
    /// `unchanged` heartbeats do not wake this waiter.
    pub fn next_table(
        &self,
        previous_generation: u64,
        timeout: Duration,
    ) -> Option<(u64, ElementTable)> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.generation() > previous_generation
                && let Some(t) = guard.latest()
            {
                return Some((guard.generation(), t.clone()));
            }
            let remaining = deadline.checked_duration_since(Instant::now())?;
            if remaining.is_zero() {
                return None;
            }
            let (new_guard, wait_res) = self
                .replaced
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = new_guard;
            if wait_res.timed_out() {
                if guard.generation() > previous_generation
                    && let Some(t) = guard.latest()
                {
                    return Some((guard.generation(), t.clone()));
                }
                return None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Client-side snapshot, stale-target check, ordering, and ring-buffer store
// (mirrors FreefallCore/ElementTable.swift)
// ---------------------------------------------------------------------------

/// Pure-value snapshot of an accessibility element taken when listed in an
/// `ax.elements` table and re-read right before acting on it.
///
/// Note: `value` (typed text or label text) is intentionally excluded from
/// `name` so typing into a field does not make the field stale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementSnapshot {
    pub role: String,
    pub name: String,
    /// `[x, y, w, h]` in global screen points, or `None` if unreadable.
    pub frame: Option<[f64; 4]>,
    pub enabled: bool,
    pub pid: i32,
}

impl ElementSnapshot {
    pub fn new(
        role: impl Into<String>,
        name: impl Into<String>,
        frame: [f64; 4],
        enabled: bool,
        pid: i32,
    ) -> Self {
        Self {
            role: role.into(),
            name: name.into(),
            frame: Some(frame),
            enabled,
            pid,
        }
    }

    pub fn without_frame(
        role: impl Into<String>,
        name: impl Into<String>,
        enabled: bool,
        pid: i32,
    ) -> Self {
        Self {
            role: role.into(),
            name: name.into(),
            frame: None,
            enabled,
            pid,
        }
    }

    /// Center `(x, y)` in global points, if `frame` is known.
    pub fn center(&self) -> Option<(f64, f64)> {
        let [x, y, w, h] = self.frame?;
        Some((x + w / 2.0, y + h / 2.0))
    }
}

/// Reason why a target element is stale (`stale_target`) when re-checked
/// right before acting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum StaleReason {
    #[error("element gone")]
    ElementGone,
    #[error("element in another process")]
    ProcessChanged,
    #[error("role changed")]
    RoleChanged,
    #[error("label changed")]
    LabelChanged,
    #[error("frame unknown")]
    FrameUnknown,
    #[error("frame changed")]
    FrameChanged,
}

/// Compares the snapshot recorded when the table was built (`then`) against
/// a fresh re-read (`now`). Returns `None` if the element still matches, or
/// `Some(StaleReason)` explaining why the action must be refused.
pub fn check_element_changed(
    then: &ElementSnapshot,
    now: Option<&ElementSnapshot>,
) -> Option<StaleReason> {
    let now = match now {
        Some(s) => s,
        None => return Some(StaleReason::ElementGone),
    };
    if now.pid != then.pid {
        return Some(StaleReason::ProcessChanged);
    }
    if now.role != then.role {
        return Some(StaleReason::RoleChanged);
    }
    if now.name != then.name {
        return Some(StaleReason::LabelChanged);
    }
    let (Some(then_frame), Some(now_frame)) = (then.frame, now.frame) else {
        return Some(StaleReason::FrameUnknown);
    };
    for i in 0..4 {
        let diff = (now_frame[i] - then_frame[i]).abs();
        if diff.is_nan() || diff > STALE_FRAME_TOLERANCE {
            return Some(StaleReason::FrameChanged);
        }
    }
    None
}

/// One client-side listed element: wire info, actionability flag, stale-check
/// snapshot, and platform-specific accessibility handle `Ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementEntry<Ref> {
    pub info: WireElement,
    pub actionable: bool,
    pub snapshot: ElementSnapshot,
    pub handle: Ref,
}

impl<Ref> ElementEntry<Ref> {
    pub fn new(
        info: WireElement,
        actionable: bool,
        snapshot: ElementSnapshot,
        handle: Ref,
    ) -> Self {
        Self {
            info,
            actionable,
            snapshot,
            handle,
        }
    }
}

/// Priority-sorts, caps, and numbers client-side elements from `1`.
///
/// Ordering matches `ElementOrdering.numbered` in `ElementTable.swift`:
/// 1. Overlay layers (`menu`, `popover`, `sheet`, `dialog`) come before base
///    window elements so a cap never drops what is visually on top.
/// 2. Within each layer tier: enabled actionable controls (0), disabled
///    actionable controls (1), then non-actionable text/images (2).
/// 3. Within each group: reading order `(y / 8, x, original_index)`.
///
/// Sets `info.n = Some(1..=len)` and `info.enabled = None` when enabled or
/// `Some(false)` when disabled. Returns `(numbered_entries, truncated)`.
pub fn number_elements<Ref>(
    items: Vec<ElementEntry<Ref>>,
    limit: usize,
) -> (Vec<ElementEntry<Ref>>, bool) {
    let original_len = items.len();
    let mut indexed: Vec<(usize, ElementEntry<Ref>)> = items.into_iter().enumerate().collect();
    indexed.sort_by_key(|(offset, entry)| {
        let layer_rank: u8 = if entry.info.layer.is_none() { 3 } else { 0 };
        let action_rank: u8 = if entry.actionable {
            if entry.snapshot.enabled { 0 } else { 1 }
        } else {
            2
        };
        (
            layer_rank + action_rank,
            entry.info.y / 8,
            entry.info.x,
            *offset,
        )
    });

    let mut out: Vec<ElementEntry<Ref>> = indexed
        .into_iter()
        .take(limit)
        .map(|(_, entry)| entry)
        .collect();

    for (i, entry) in out.iter_mut().enumerate() {
        entry.info.n = Some((i + 1) as i64);
        entry.info.enabled = if entry.snapshot.enabled {
            None
        } else {
            Some(false)
        };
    }

    let truncated = original_len > out.len();
    (out, truncated)
}

/// Returns `true` when two numbered entry lists have identical wire info
/// (meaning the brain's current table still holds and an `unchanged: true`
/// update can be sent instead of a full table).
pub fn same_element_table<Ref>(a: &[ElementEntry<Ref>], b: &[ElementEntry<Ref>]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.info == y.info)
}

/// Client-side ring buffer of the last `capacity` numbered tables, so commands
/// written against a table from a moment ago still resolve before re-checking.
#[derive(Debug, Clone)]
pub struct ClientElementTableStore<Ref> {
    capacity: usize,
    order: VecDeque<String>,
    tables: HashMap<String, HashMap<u32, ElementEntry<Ref>>>,
    counter: u64,
}

impl<Ref> Default for ClientElementTableStore<Ref> {
    fn default() -> Self {
        Self::new(DEFAULT_TABLE_STORE_CAPACITY)
    }
}

impl<Ref> ClientElementTableStore<Ref> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::with_capacity(capacity),
            tables: HashMap::with_capacity(capacity),
            counter: 0,
        }
    }

    /// Stores a numbered table and returns its generated id (`"e1"`, `"e2"`, ...).
    pub fn add(&mut self, entries: Vec<ElementEntry<Ref>>) -> String {
        self.counter += 1;
        let id = format!("e{}", self.counter);
        let mut by_n = HashMap::with_capacity(entries.len());
        for entry in entries {
            if let Some(n) = entry.info.n.and_then(validate_positive_i32) {
                by_n.insert(n, entry);
            }
        }
        self.tables.insert(id.clone(), by_n);
        self.order.push_back(id.clone());
        while self.order.len() > self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.tables.remove(&evicted);
            }
        }
        id
    }

    /// Returns the most recently stored table id, if any.
    pub fn latest(&self) -> Option<&str> {
        self.order.back().map(String::as_str)
    }

    /// Looks up element `#n` in table `table_id`.
    pub fn lookup(&self, table_id: &str, n: u32) -> Option<&ElementEntry<Ref>> {
        self.tables.get(table_id)?.get(&n)
    }

    /// Clears all retained tables (preserving the monotonic id counter).
    pub fn remove_all(&mut self) {
        self.tables.clear();
        self.order.clear();
    }

    /// Number of currently retained tables.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` if no tables are currently stored.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Iterates retained table ids from oldest to newest.
    pub fn table_ids(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(String::as_str)
    }
}

// ---------------------------------------------------------------------------
// Text sanitization, quoting, and Unicode helpers
// ---------------------------------------------------------------------------

/// Cleans untrusted accessibility text into a single line of printable text,
/// capped at [`MAX_TEXT`] Unicode scalar values.
///
/// Unicode format characters (`Cf` — zero-width spaces/joiners, soft hyphens,
/// direction marks, BOM) are dropped rather than replaced with spaces so
/// `"Se\u{200B}nd"` reads as `"Send"` for the safety gate instead of `"Se nd"`.
pub fn clean_text(input: &str) -> Option<String> {
    let mut cleaned = String::with_capacity(input.len());
    for ch in input.chars() {
        if is_printable_char(ch) {
            cleaned.push(ch);
        } else if !is_unicode_format_char(ch) {
            cleaned.push(' ');
        }
    }

    let mut collapsed = String::with_capacity(cleaned.len());
    let mut char_count = 0usize;
    for word in cleaned.split_whitespace() {
        if !collapsed.is_empty() {
            if char_count >= MAX_TEXT {
                break;
            }
            collapsed.push(' ');
            char_count += 1;
        }
        for ch in word.chars() {
            if char_count >= MAX_TEXT {
                break;
            }
            collapsed.push(ch);
            char_count += 1;
        }
        if char_count >= MAX_TEXT {
            break;
        }
    }

    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

/// Wraps `text` in double quotes, escaping `\`, `"`, `\n`, and `\t` to match
/// Freefall's line-command grammar (`commands.py::quote`).
pub fn quote_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Returns a prefix of `s` containing at most `max_chars` Unicode scalar values.
pub fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn is_valid_table_id(id: &str) -> bool {
    let mut count = 0usize;
    for ch in id.chars() {
        count += 1;
        if count > MAX_TABLE_ID_LEN || !is_printable_char(ch) {
            return false;
        }
    }
    count > 0
}

fn validate_non_negative_i32(v: i64) -> Option<u32> {
    if (0..=i64::from(i32::MAX)).contains(&v) {
        Some(v as u32)
    } else {
        None
    }
}

fn validate_positive_i32(v: i64) -> Option<u32> {
    if (1..=i64::from(i32::MAX)).contains(&v) {
        Some(v as u32)
    } else {
        None
    }
}

/// Matches Python `str.isprintable()` semantics for sanitization: ASCII space
/// is printable, while control chars, Unicode `Cf` format chars, and all other
/// whitespace/separators are not.
fn is_printable_char(ch: char) -> bool {
    if ch == ' ' {
        return true;
    }
    !ch.is_control() && !ch.is_whitespace() && !is_unicode_format_char(ch)
}

/// Returns `true` for Unicode General Category `Cf` (Format) code points,
/// including zero-width spaces/joiners, soft hyphens, bidi overrides/isolates,
/// and BOM.
fn is_unicode_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn wire_el(n: i64, role: &str, x: i32, y: i32, w: i32, h: i32) -> WireElement {
        WireElement {
            role: role.to_owned(),
            x,
            y,
            w,
            h,
            n: Some(n),
            ..WireElement::default()
        }
    }

    fn wire_table(elements: Vec<WireElement>) -> WireElementTable {
        WireElementTable {
            table: "e1".to_owned(),
            frame_seq: 10,
            frame: vec![1000, 500],
            elements: Some(elements),
            offscreen: None,
            truncated: None,
            unchanged: None,
        }
    }

    #[test]
    fn clean_text_drops_format_chars_and_collapses_whitespace() {
        assert_eq!(clean_text("Se\u{200B}nd"), Some("Send".to_owned()));
        assert_eq!(
            clean_text("  De\u{00AD}le\u{200D}te\n\t Now  "),
            Some("Delete Now".to_owned())
        );
        assert_eq!(clean_text("\u{200B}\u{FEFF} \n\t "), None);
        let long = "a".repeat(250);
        assert_eq!(clean_text(&long).unwrap().chars().count(), MAX_TEXT);
    }

    #[test]
    fn quote_text_escapes_special_chars() {
        assert_eq!(quote_text(r#"a"b\c"#), r#""a\"b\\c""#);
        assert_eq!(quote_text("line1\nline2\tend"), r#""line1\nline2\tend""#);
    }

    #[test]
    fn parse_table_drops_off_frame_and_redacts_secure_fields() {
        let mut pw = wire_el(1, "AXSecureTextField", 10, 10, 100, 30);
        pw.title = Some("Password".to_owned());
        pw.value = Some("s3cr3t!".to_owned());
        pw.placeholder = Some("Enter password".to_owned());
        pw.enabled = Some(false);

        let mut btn = wire_el(2, "AXButton", 700, 130, 68, 28);
        btn.title = Some("Search".to_owned());
        btn.layer = Some("popover".to_owned());

        // Center at (1050, 10) -> outside 1000x500 frame, must be dropped.
        let outside = wire_el(3, "AXButton", 1000, 0, 100, 20);
        // Zero width -> must be dropped.
        let zero_w = wire_el(4, "AXButton", 10, 10, 0, 20);

        let mut hidden = wire_el(99, "AXButton", 50, 50, 40, 20);
        hidden.n = None;
        hidden.title = Some("Delete Account".to_owned());

        let mut payload = wire_table(vec![pw, btn, outside, zero_w]);
        payload.offscreen = Some(vec![hidden]);

        let table = parse_table(&payload).expect("table should parse");
        assert_eq!(table.len(), 2);
        assert!(table.fits(1000, 500));
        assert!(!table.fits(1920, 1080));
        assert!(table.get(3).is_none());
        assert!(table.get(4).is_none());

        // Secure field has all text fields stripped, but role/frame/enabled preserved.
        let el1 = table.get(1).unwrap();
        assert!(el1.is_secure());
        assert!(el1.title.is_none());
        assert!(el1.value.is_none());
        assert!(el1.placeholder.is_none());
        assert!(!el1.enabled);

        // Regular button keeps name and layer.
        let el2 = table.get(2).unwrap();
        assert_eq!(el2.visible_name(), Some("Search"));
        assert_eq!(el2.layer, Some(ElementLayer::Popover));
        assert_eq!(el2.center(), (734, 144));

        // Offscreen element preserved for safety gate, not in prompt lines.
        assert_eq!(table.offscreen.len(), 1);
        assert!(table.offscreen[0].offscreen);
        assert_eq!(table.offscreen[0].visible_name(), Some("Delete Account"));
    }

    #[test]
    fn lines_and_state_text_match_compact_llm_format() {
        let mut search = wire_el(2, "AXButton", 700, 130, 68, 28);
        search.title = Some("Search".to_owned());

        let mut input = wire_el(7, "AXTextField", 100, 200, 200, 40);
        input.placeholder = Some("Recipient".to_owned());
        input.value = Some("Jev".to_owned());

        let mut disabled_menu = wire_el(9, "AXMenuItem", 400, 100, 100, 20);
        disabled_menu.label = Some("Export".to_owned());
        disabled_menu.enabled = Some(false);
        disabled_menu.layer = Some("menu".to_owned());

        let table = parse_table(&wire_table(vec![search, input, disabled_menu])).unwrap();

        let px_lines = table.lines(CoordinateSpace::Pixels, MAX_ELEMENTS);
        assert_eq!(
            px_lines,
            vec![
                r#"#2 button "Search" @734,144"#,
                r#"#7 textfield "Recipient" = "Jev" @200,220"#,
                r#"#9 menuitem "Export" (disabled) (in open menu) @450,110"#,
            ]
        );

        let norm_lines = table.lines(CoordinateSpace::Norm1000, MAX_ELEMENTS);
        assert_eq!(
            norm_lines,
            vec![
                r#"#2 button "Search" @734,288"#,
                r#"#7 textfield "Recipient" = "Jev" @200,440"#,
                r#"#9 menuitem "Export" (disabled) (in open menu) @450,220"#,
            ]
        );

        assert_eq!(
            table.state_text(DEFAULT_STATE_LIMIT),
            r#"button "Search"; textfield "Recipient" = "Jev"; menuitem "Export""#
        );
    }

    #[test]
    fn parse_table_rejects_malformed_and_oversized_payloads() {
        let mut bad_id = wire_table(vec![]);
        bad_id.table = "bad\nid".to_owned();
        assert_eq!(parse_table(&bad_id), Err(ElementTableError::InvalidTableId));

        let mut bad_seq = wire_table(vec![]);
        bad_seq.frame_seq = -1;
        assert_eq!(
            parse_table(&bad_seq),
            Err(ElementTableError::InvalidFrameSeq)
        );

        let mut bad_frame = wire_table(vec![]);
        bad_frame.frame = vec![0, 500];
        assert_eq!(
            parse_table(&bad_frame),
            Err(ElementTableError::InvalidFrameSize)
        );

        let dup = wire_table(vec![
            wire_el(1, "button", 10, 10, 20, 20),
            wire_el(1, "button", 40, 10, 20, 20),
        ]);
        assert_eq!(
            parse_table(&dup),
            Err(ElementTableError::DuplicateElementId { n: 1 })
        );

        let oversized: Vec<WireElement> = (1..=(MAX_WIRE_ELEMENTS as i64 + 1))
            .map(|n| wire_el(n, "button", 10, 10, 20, 20))
            .collect();
        assert_eq!(
            parse_table(&wire_table(oversized)),
            Err(ElementTableError::InvalidOrOversizedElements)
        );
    }

    #[test]
    fn parse_table_caps_at_max_elements_and_sets_truncated() {
        let els: Vec<WireElement> = (1..=200)
            .map(|n| wire_el(n, "button", 10, 10, 20, 20))
            .collect();
        let table = parse_table(&wire_table(els)).unwrap();
        assert_eq!(table.len(), MAX_ELEMENTS);
        assert!(table.truncated);
    }

    #[test]
    fn element_describe_and_all_names_fallback_to_ancestor() {
        let mut unnamed = wire_el(1, "AXButton", 10, 10, 20, 20);
        unnamed.ancestor = Some("Message actions".to_owned());
        unnamed.dialog = Some("Delete draft?".to_owned());
        let table = parse_table(&wire_table(vec![unnamed])).unwrap();
        let el = table.get(1).unwrap();

        assert_eq!(el.visible_name(), None);
        assert_eq!(el.all_names(), vec!["Message actions"]);
        assert_eq!(el.describe(), r#"button in "Message actions""#);
        assert_eq!(el.dialog_text(), "Delete draft?");
    }

    #[test]
    fn element_store_handles_unchanged_heartbeats() {
        let mut store = ElementStore::new();
        let full = wire_table(vec![wire_el(1, "button", 10, 10, 20, 20)]);
        assert_eq!(store.receive(&full).unwrap(), ReceiveOutcome::Replaced);
        assert_eq!(store.received(), 1);
        assert_eq!(store.generation(), 1);

        let unchanged = WireElementTable {
            table: "e1".to_owned(),
            frame_seq: 15,
            frame: vec![1000, 500],
            unchanged: Some(true),
            ..WireElementTable::default()
        };
        assert_eq!(
            store.receive(&unchanged).unwrap(),
            ReceiveOutcome::UnchangedAdvanced
        );
        assert_eq!(store.latest().unwrap().frame_seq, 15);
        assert_eq!(store.received(), 2);
        assert_eq!(store.generation(), 1);

        let mismatched = WireElementTable {
            table: "e99".to_owned(),
            frame_seq: 20,
            frame: vec![1000, 500],
            unchanged: Some(true),
            ..WireElementTable::default()
        };
        assert_eq!(
            store.receive(&mismatched).unwrap(),
            ReceiveOutcome::UnchangedIgnored
        );
        assert_eq!(store.latest().unwrap().frame_seq, 15);
    }

    #[test]
    fn sync_element_store_wait_for_wakes_on_frame_seq() {
        let store = Arc::new(SyncElementStore::new());
        store
            .receive(&wire_table(vec![wire_el(1, "button", 10, 10, 20, 20)]))
            .unwrap();

        let producer = Arc::clone(&store);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let update = WireElementTable {
                table: "e1".to_owned(),
                frame_seq: 12,
                frame: vec![1000, 500],
                unchanged: Some(true),
                ..WireElementTable::default()
            };
            producer.receive(&update).unwrap();
        });

        let table = store
            .wait_for(12, 1000, 500, Duration::from_millis(500))
            .expect("should wake when frame_seq reaches 12");
        assert_eq!(table.frame_seq, 12);
        handle.join().unwrap();
    }

    #[test]
    fn stale_check_detects_all_drift_reasons_and_respects_tolerance() {
        let then = ElementSnapshot::new("AXButton", "Send", [100.0, 200.0, 80.0, 30.0], true, 42);
        assert_eq!(then.center(), Some((140.0, 215.0)));

        // Within 1.0 pt rounding tolerance -> not stale.
        let within = ElementSnapshot::new(
            "AXButton",
            "Send",
            [100.5, 199.2, 80.9, 30.0],
            false, // enabled change is not a stale identity mismatch
            42,
        );
        assert_eq!(check_element_changed(&then, Some(&within)), None);

        assert_eq!(
            check_element_changed(&then, None),
            Some(StaleReason::ElementGone)
        );
        assert_eq!(
            check_element_changed(
                &then,
                Some(&ElementSnapshot::new(
                    "AXButton",
                    "Send",
                    [100.0, 200.0, 80.0, 30.0],
                    true,
                    99
                ))
            ),
            Some(StaleReason::ProcessChanged)
        );
        assert_eq!(
            check_element_changed(
                &then,
                Some(&ElementSnapshot::new(
                    "AXLink",
                    "Send",
                    [100.0, 200.0, 80.0, 30.0],
                    true,
                    42
                ))
            ),
            Some(StaleReason::RoleChanged)
        );
        assert_eq!(
            check_element_changed(
                &then,
                Some(&ElementSnapshot::new(
                    "AXButton",
                    "Delete",
                    [100.0, 200.0, 80.0, 30.0],
                    true,
                    42
                ))
            ),
            Some(StaleReason::LabelChanged)
        );
        assert_eq!(
            check_element_changed(
                &then,
                Some(&ElementSnapshot::without_frame(
                    "AXButton", "Send", true, 42
                ))
            ),
            Some(StaleReason::FrameUnknown)
        );
        assert_eq!(
            check_element_changed(
                &then,
                Some(&ElementSnapshot::new(
                    "AXButton",
                    "Send",
                    [101.5, 200.0, 80.0, 30.0],
                    true,
                    42
                ))
            ),
            Some(StaleReason::FrameChanged)
        );
    }

    #[test]
    fn number_elements_prioritizes_layers_then_actionable_reading_order() {
        let make_entry = |role: &str,
                          title: &str,
                          x: i32,
                          y: i32,
                          layer: Option<&str>,
                          actionable: bool,
                          enabled: bool| {
            let info = WireElement {
                role: role.to_owned(),
                title: Some(title.to_owned()),
                x,
                y,
                w: 50,
                h: 20,
                layer: layer.map(str::to_owned),
                ..WireElement::default()
            };
            let snap = ElementSnapshot::new(
                role,
                title,
                [f64::from(x), f64::from(y), 50.0, 20.0],
                enabled,
                1,
            );
            ElementEntry::new(info, actionable, snap, title.to_owned())
        };

        let items = vec![
            make_entry("AXStaticText", "BaseText", 10, 10, None, false, true),
            make_entry("AXButton", "BaseDisabled", 20, 10, None, true, false),
            make_entry("AXButton", "BaseEnabled", 30, 10, None, true, true),
            make_entry("AXMenuItem", "MenuItem", 100, 100, Some("menu"), true, true),
        ];

        let (numbered, truncated) = number_elements(items, 3);
        assert!(truncated);
        assert_eq!(numbered.len(), 3);
        assert_eq!(numbered[0].handle, "MenuItem");
        assert_eq!(numbered[0].info.n, Some(1));
        assert_eq!(numbered[0].info.enabled, None);

        assert_eq!(numbered[1].handle, "BaseEnabled");
        assert_eq!(numbered[1].info.n, Some(2));
        assert_eq!(numbered[1].info.enabled, None);

        assert_eq!(numbered[2].handle, "BaseDisabled");
        assert_eq!(numbered[2].info.n, Some(3));
        assert_eq!(numbered[2].info.enabled, Some(false));

        assert!(same_element_table(&numbered, &numbered));
    }

    #[test]
    fn client_table_store_ring_buffer_evicts_oldest() {
        let mut store = ClientElementTableStore::new(2);
        let mk = |name: &str| {
            let mut info = wire_el(1, "button", 10, 10, 20, 20);
            info.title = Some(name.to_owned());
            let snap = ElementSnapshot::new("button", name, [10.0, 10.0, 20.0, 20.0], true, 1);
            vec![ElementEntry::new(info, true, snap, name.to_owned())]
        };

        let id1 = store.add(mk("One"));
        let id2 = store.add(mk("Two"));
        let id3 = store.add(mk("Three"));

        assert_eq!(id1, "e1");
        assert_eq!(id2, "e2");
        assert_eq!(id3, "e3");
        assert_eq!(store.len(), 2);
        assert_eq!(store.latest(), Some("e3"));
        assert!(store.lookup("e1", 1).is_none());
        assert_eq!(store.lookup("e2", 1).unwrap().handle, "Two");
        assert_eq!(store.lookup("e3", 1).unwrap().handle, "Three");

        store.remove_all();
        assert!(store.is_empty());
        assert_eq!(store.latest(), None);
    }
}
