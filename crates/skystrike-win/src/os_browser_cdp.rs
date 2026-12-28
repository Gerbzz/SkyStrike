//! Isolated HTTPS browser session manager and Chrome DevTools Protocol (CDP)
//! isolated-world control locator/committer.
//!
//! Clean-room pure-Rust port of OpenSky's `app/browser/index.js` and
//! `app/browser/control.js`, reusing validated URL/label/error-code primitives
//! from `skystrike_core::os_browser_cmds`.
//!
//! Security invariants:
//! - Only fixed [`BrowserErrorCode`] errors ever cross into the command bar;
//!   raw browser exceptions, URLs, field contents, and page text never leak.
//! - Sessions are ephemeral (`browser-<id>`, never `persist:`), disable cache,
//!   block all permissions, pop-ups, downloads, sub-frames, and cross-origin
//!   requests/navigations, and append a strict CSP lockdown to main-frame
//!   responses while preserving site-supplied policies.
//! - Controls are located in a private CDP isolated world (`"Opensky controls"`).
//!   Parameters are sent as CDP data arguments, never interpolated into source
//!   text. Replacement text for `type` actions is only sent on `commit` after
//!   explicit human approval.
//! - Sensitive fields (password/code/pin/card/cvv/cvc/secret/token/otp/
//!   verification or non-default `autocomplete`), hidden/inert/aria-hidden
//!   subtrees, nested input values inside labels, read-only fields, masked
//!   inputs, ambiguous matches, and cross-origin/download links are rejected.
//! - Click actions capture a small `<= 240×108` preview crop before approval
//!   and require an identical frame plus unchanged control state before the
//!   single, non-replayed `commit`.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::{Notify, broadcast};

use crate::WinError;
pub use skystrike_core::os_browser_cmds::{
    BrowserErrorCode, MAX_CONTROL_NAME_LEN, MAX_FIELD_TEXT_LEN, MAX_URL_LEN, browser_url,
    clean_name,
};

/// Object-safe boxed `Send` future used by the browser/CDP abstraction traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Default overall timeout for `open` and `perform` operations (`30 s`).
pub const OPERATION_TIMEOUT_MS: u64 = 30_000;

/// Maximum time to wait for a target control to appear and settle across two
/// successive frames (`1,500 ms`).
pub const CONTROL_READY_TIMEOUT_MS: u64 = 1_500;

/// Maximum time to wait for post-commit state confirmation (`450 ms`).
pub const CONFIRM_TIMEOUT_MS: u64 = 450;

/// Validity window forwarded to the isolated world on `commit` (`500 ms`).
pub const COMMIT_VALIDITY_WINDOW_MS: u64 = 500;

/// Name of the private CDP isolated world holding live DOM references.
pub const ISOLATED_WORLD_NAME: &str = "Opensky controls";

/// Chrome DevTools Protocol version requested on attach.
pub const CDP_PROTOCOL_VERSION: &str = "1.3";

/// Maximum number of candidate scope containers inspected in one search.
pub const MAX_GROUPS: usize = 500;

/// Maximum number of `<option>` elements inspected inside a `<select>`.
pub const MAX_OPTIONS: usize = 500;

/// Maximum number of candidate control nodes inspected inside a scope.
pub const MAX_NODES: usize = 2_000;

/// Maximum number of text nodes traversed while computing a single label.
pub const MAX_LABEL_TEXT_NODES: usize = 256;

/// Minimum control width/height in CSS pixels required to consider a match.
pub const MIN_CONTROL_SIZE_PX: f64 = 3.0;

/// Maximum width in CSS/content pixels of a click approval preview crop.
pub const PREVIEW_MAX_WIDTH: u32 = 240;

/// Maximum height in CSS/content pixels of a click approval preview crop.
pub const PREVIEW_MAX_HEIGHT: u32 = 108;

/// Coordinate scale (thousandths) used for normalized click approval previews.
pub const PREVIEW_GRID_SCALE: f64 = 1_000.0;

/// Mandatory CSP lockdown appended to every main-frame response while keeping
/// the site's own policy intact.
pub const CSP_LOCKDOWN_DIRECTIVE: &str = "frame-src 'none'; worker-src 'none'; object-src 'none'; base-uri 'self'; form-action 'self'; connect-src 'self'";

/// WebRTC IP handling policy enforcing non-proxied UDP suppression.
pub const WEBRTC_IP_HANDLING_POLICY: &str = "disable_non_proxied_udp";

/// DOM events captured on `window` that invalidate an in-flight control lookup.
pub const INVALIDATE_DOM_EVENTS: &[&str] = &[
    "keydown",
    "pointerdown",
    "wheel",
    "input",
    "change",
    "scroll",
    "paste",
    "drop",
    "pagehide",
];

/// `<input>` types treated as clickable buttons/toggles instead of text fields.
pub const BUTTON_INPUT_TYPES: &[&str] = &["button", "submit", "reset", "checkbox", "radio"];

/// Editable input types permitted for `type` actions.
pub const SAFE_TEXT_INPUT_TYPES: &[&str] = &["text", "search", "textarea"];

/// Exact isolated-world function declaration from OpenSky `app/browser/control.js`.
///
/// Sent to Chromium via CDP `Runtime.callFunctionOn` with `action`, `name`,
/// `origin`, `scope`, and `choice` passed strictly as CDP data `arguments`
/// (never interpolated into JavaScript source text).
pub const LOCATE_CONTROL_SCRIPT: &str = r##"function locate(action, name, origin, scope, choice) {
  const normalize = (s) =>
    s.trim().replace(/\s+/gu, " ").normalize().toLowerCase();
  const wanted = normalize(name);
  const inside = scope && normalize(scope);
  const optionName = choice && normalize(choice);
  const buttons =
    "[type=button], [type=submit], [type=reset], [type=checkbox], [type=radio]";
  const selector = {
    type: `input:not(${buttons}), textarea`,
    select: "select",
    click: `button, a[href], input:is(${buttons}), [role=button], [role=link], [role=menuitem]`,
  }[action];
  const visible = (el) =>
    el instanceof HTMLElement &&
    el.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  const unavailable = "[contenteditable],[inert],[aria-hidden=true i]";
  function kind(el) {
    if (el.closest(unavailable)) return;
    if (
      el instanceof HTMLInputElement ||
      el instanceof HTMLTextAreaElement ||
      el instanceof HTMLSelectElement
    ) {
      const type = el.type;
      if (action === "click") {
        if (["button", "submit", "reset"].includes(type)) return "button";
        if (["checkbox", "radio"].includes(type)) return type;
        return;
      }
      if (
        !["", "on", "off"].includes(el.autocomplete) ||
        /pass(word|code)?|pin\b|card|\bcc-|cvv|cvc|secret|token|one.time|\botp\b|verification/i.test(
          el.name + " " + el.id + " " + name,
        )
      )
        return;
      if (action === "select")
        return type === "select-one" && el.size <= 1 ? "select" : undefined;
      if (
        !["text", "search", "textarea"].includes(type) ||
        el.readOnly ||
        getComputedStyle(el).webkitTextSecurity !== "none"
      )
        return;
      return "field";
    }
    if (el instanceof HTMLAnchorElement) {
      if (
        el.origin !== origin ||
        el.hasAttribute("download") ||
        (el.target && el.target !== "_self")
      )
        return;
      return "link";
    }
    if (el instanceof HTMLButtonElement || el.getAttribute("role") === "button")
      return "button";
    if (el.getAttribute("role") === "link") return "link";
    if (el.getAttribute("role") === "menuitem") return "menuitem";
  }

  function labelText(el) {
    if (!el) return "";
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    const parts = [];
    let n = 0;
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      if (++n > 256) throw Error();
      if (
        node.parentElement.closest(
          "textarea,input,select,[contenteditable],script,style,[hidden],[aria-hidden=true i]",
        )
      )
        continue;
      parts.push(node.data);
    }
    return parts.join(" ");
  }
  function label(el, group = false) {
    const ref = el.getAttribute("aria-labelledby")?.trim();
    if (ref)
      return ref
        .split(/\s+/)
        .map((id) => labelText(document.getElementById(id)))
        .join(" ");
    const aria = el.getAttribute("aria-label");
    if (aria) return aria;
    if (group) {
      const headers = el.querySelectorAll(
        ":scope > :is(legend, h1, h2, h3, h4, h5, h6, [role=heading], th[scope=row], [role=rowheader])",
      );
      return headers.length === 1 && visible(headers[0])
        ? labelText(headers[0])
        : "";
    }
    if (el.labels?.length) return Array.from(el.labels, labelText).join(" ");
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)
      return el.placeholder;
    return labelText(el);
  }

  function activeRoot() {
    let root = document;
    for (const el of document.querySelectorAll(
      "dialog:modal, [aria-modal=true i]:is(dialog, [role=dialog], [role=alertdialog])",
    )) {
      if (!visible(el)) continue;
      if (!root.contains(el)) return null;
      root = el;
    }
    return root;
  }
  const root = activeRoot();
  if (!root) return null;
  function container() {
    if (!scope) return root;
    const groups = root.querySelectorAll(
      "section, article, form, fieldset, tr, dialog, [role=region], [role=group], [role=row], [role=dialog], [role=alertdialog]",
    );
    if (groups.length > 500) return null;
    let match;
    for (const el of root === document ? groups : [root, ...groups]) {
      if (!visible(el) || el.closest(unavailable)) continue;
      if (normalize(label(el, true)) !== inside) continue;
      if (match) return null;
      match = el;
    }
    return match;
  }

  function optionFor(el) {
    if (el.options.length > 500) return null;
    let match;
    for (const option of el.options) {
      if (normalize(option.label) !== optionName) continue;
      if (
        match ||
        option.matches(":disabled") ||
        option.closest("[hidden],[aria-disabled=true i],[aria-hidden=true i]")
      )
        return null;
      for (let node = option; node && node !== el; node = node.parentElement) {
        const style = getComputedStyle(node);
        if (
          style.display === "none" ||
          style.visibility !== "visible" ||
          style.opacity === "0"
        )
          return null;
      }
      match = option;
    }
    return match;
  }

  function stateOf(el, role) {
    if (role === "select") return el.selectedIndex;
    if (role === "checkbox" || role === "radio") return el.checked;
    if (role === "button" || role === "menuitem") {
      const expanded = el.getAttribute("aria-expanded");
      if (expanded === "true" || expanded === "false")
        return expanded === "true";
    }
  }

  const focus = document.activeElement;
  const address = location.href;
  let stale = false;
  function find() {
    if (
      stale ||
      location.origin !== origin ||
      location.href !== address ||
      document.activeElement !== focus ||
      window !== top ||
      document.visibilityState !== "visible" ||
      activeRoot() !== root
    )
      return null;
    const group = container();
    if (!group) return group;
    const nodes = group.querySelectorAll(selector);
    if (nodes.length > 2000) return null;
    let result;
    for (const el of nodes) {
      if (!visible(el) || normalize(label(el)) !== wanted) continue;
      const { x, y, width, height } = el.getBoundingClientRect();
      if (
        width < 3 ||
        height < 3 ||
        x + width <= 0 ||
        y + height <= 0 ||
        x >= innerWidth ||
        y >= innerHeight
      )
        continue;
      const role = kind(el);
      if (!role || result) return null;
      const option = action === "select" ? optionFor(el) : undefined;
      if (option === null) return null;
      const hit = document.elementFromPoint(x + width / 2, y + height / 2);
      const ready =
        !el.matches(":disabled") &&
        !el.closest("[aria-disabled=true i], [aria-busy=true i]") &&
        x >= 0 &&
        y >= 0 &&
        x + width <= innerWidth &&
        y + height <= innerHeight &&
        !!hit &&
        el.contains(hit) &&
        hit.closest(selector) === el &&
        (action !== "select" || !!option);
      result = {
        el,
        group,
        option,
        ready,
        state: stateOf(el, role),
        info: {
          role,
          x,
          y,
          width,
          height,
          viewportWidth: innerWidth,
          viewportHeight: innerHeight,
        },
      };
    }
    return result;
  }

  const invalidate = () => {
    stale = true;
  };
  const events = [
    "keydown",
    "pointerdown",
    "wheel",
    "input",
    "change",
    "scroll",
    "paste",
    "drop",
    "pagehide",
  ];
  for (const type of events) window.addEventListener(type, invalidate, true);
  const observer = new MutationObserver(invalidate);
  let target, cancelWait;
  const timer = setTimeout(release, 30000);
  function release() {
    clearTimeout(timer);
    stale = true;
    cancelWait?.();
    observer.disconnect();
    for (const type of events)
      window.removeEventListener(type, invalidate, true);
  }
  function same(a, b) {
    return (
      a?.ready &&
      b?.ready &&
      a.el === b.el &&
      a.group === b.group &&
      a.option === b.option &&
      a.state === b.state &&
      Object.keys(a.info).every((k) => a.info[k] === b.info[k])
    );
  }

  function waitFrames(ms, probe) {
    return new Promise((resolve) => {
      let frame;
      const timeout = setTimeout(() => finish(null), ms);
      function finish(result) {
        clearTimeout(timeout);
        cancelAnimationFrame(frame);
        cancelWait = undefined;
        resolve(result);
      }
      function inspect() {
        let result;
        try {
          result = probe();
        } catch {
          return finish(null);
        }
        if (result !== undefined) return finish(result);
        frame = requestAnimationFrame(inspect);
      }
      cancelWait = () => finish(null);
      frame = requestAnimationFrame(inspect);
    });
  }

  function ready() {
    let last;
    return waitFrames(1500, () => {
      const now = find();
      if (
        now === null ||
        (last &&
          (now?.el !== last.el ||
            now.group !== last.group ||
            (last.option && last.option !== now.option)))
      )
        return null;
      if (same(last, now)) {
        target = now;
        observer.observe(target.el, {
          attributes: true,
          childList: true,
          characterData: true,
          subtree: true,
        });
        for (let a = target.el.parentElement; a; a = a.parentElement)
          observer.observe(a, { attributes: true, childList: true });
        return target.info;
      }
      last = now;
    });
  }

  async function confirm(check) {
    let matched = false;
    const confirmed = await waitFrames(450, () => {
      if (!target.el.isConnected) return false;
      const now = check();
      if (now && matched) return true;
      matched = now;
    });
    return confirmed === true ? true : "unconfirmed";
  }

  return {
    ready,
    release,
    current() {
      return !!target && same(target, find());
    },
    commit(text, until) {
      if (!this.current() || Date.now() > until) return false;
      release();
      const { el, option, state, info } = target;
      if (action === "click") {
        HTMLElement.prototype.click.call(el);
        if (typeof state === "boolean") {
          const expected = info.role === "radio" || !state;
          return confirm(() => stateOf(el, info.role) === expected);
        }
      } else if (action === "select") {
        if (!option || text !== choice) return false;
        const selected = () =>
          el.isConnected &&
          el.options[el.selectedIndex] === option &&
          normalize(option.label) === optionName;
        if (selected()) return confirm(selected);
        el.selectedIndex = option.index;
        el.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
        if (!selected()) return "unconfirmed";
        el.dispatchEvent(new Event("change", { bubbles: true }));
        return confirm(selected);
      } else {
        if (el.maxLength >= 0 && text.length > el.maxLength) return false;
        if (el instanceof HTMLInputElement && /[\r\n]/.test(text)) return false;
        const proto =
          el instanceof HTMLInputElement
            ? HTMLInputElement.prototype
            : HTMLTextAreaElement.prototype;
        Object.getOwnPropertyDescriptor(proto, "value").set.call(el, text);
        el.dispatchEvent(
          new InputEvent("input", {
            bubbles: true,
            inputType: "insertReplacementText",
          }),
        );
      }
      return true;
    },
  };
}"##;

// ---------------------------------------------------------------------------
// Fixed Error Boundary
// ---------------------------------------------------------------------------

/// Sanitized browser error carrying only a fixed [`BrowserErrorCode`].
///
/// Display output is always `"Browser action stopped"` so Chromium errors, URLs,
/// field values, or page-controlled text never cross the boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("Browser action stopped")]
pub struct BrowserError {
    pub code: BrowserErrorCode,
}

impl BrowserError {
    #[inline]
    pub const fn new(code: BrowserErrorCode) -> Self {
        Self { code }
    }

    #[inline]
    pub const fn code(self) -> BrowserErrorCode {
        self.code
    }

    /// Fixed user-facing message associated with this error code.
    #[inline]
    pub const fn fixed_message(self) -> &'static str {
        self.code.message()
    }
}

impl From<BrowserErrorCode> for BrowserError {
    #[inline]
    fn from(code: BrowserErrorCode) -> Self {
        Self::new(code)
    }
}

impl From<BrowserError> for WinError {
    fn from(err: BrowserError) -> Self {
        match err.code {
            BrowserErrorCode::Cancelled | BrowserErrorCode::Changed => {
                WinError::Aborted(err.code.message().to_string())
            }
            _ => WinError::Os(err.code.message().to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// URL & Origin Validation
// ---------------------------------------------------------------------------

/// Extract the canonical `https://host[:port]` origin from a validated HTTPS URL.
///
/// Port `:443` is omitted because [`browser_url`] canonicalizes default HTTPS ports.
pub fn url_origin(raw: &str) -> Option<String> {
    let mut canonical = browser_url(raw)?;
    let rest = canonical.strip_prefix("https://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    if authority_end == 0 {
        return None;
    }
    canonical.truncate("https://".len() + authority_end);
    Some(canonical)
}

/// Return `true` only when `raw` is a valid credential-free `https://` URL
/// whose canonical origin exactly matches `origin` (scheme, hostname, and port).
pub fn same_origin(raw: &str, origin: &str) -> bool {
    let Some(candidate) = url_origin(raw) else {
        return false;
    };
    if candidate != origin {
        return false;
    }
    url_origin(origin).as_deref() == Some(origin)
}

/// Generate a unique ephemeral (non-persistent) session partition identifier.
///
/// Always starts with `"browser-"` and never `"persist:"`.
pub fn ephemeral_partition_id() -> String {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("browser-{nanos:x}-{seq}")
}

// ---------------------------------------------------------------------------
// Actions, Step Validation & Control Metadata
// ---------------------------------------------------------------------------

/// Browser interaction action supported by the isolated controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BrowserAction {
    Click,
    Type,
    Select,
}

impl BrowserAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Type => "type",
            Self::Select => "select",
        }
    }

    pub fn from_str_exact(s: &str) -> Option<Self> {
        match s {
            "click" => Some(Self::Click),
            "type" => Some(Self::Type),
            "select" => Some(Self::Select),
            _ => None,
        }
    }
}

impl fmt::Display for BrowserAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Semantic control role returned by the isolated-world locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ControlRole {
    Button,
    Checkbox,
    Radio,
    Field,
    Select,
    Link,
    Menuitem,
}

impl ControlRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Checkbox => "checkbox",
            Self::Radio => "radio",
            Self::Field => "field",
            Self::Select => "select",
            Self::Link => "link",
            Self::Menuitem => "menuitem",
        }
    }

    pub fn from_str_exact(s: &str) -> Option<Self> {
        match s {
            "button" => Some(Self::Button),
            "checkbox" => Some(Self::Checkbox),
            "radio" => Some(Self::Radio),
            "field" => Some(Self::Field),
            "select" => Some(Self::Select),
            "link" => Some(Self::Link),
            "menuitem" => Some(Self::Menuitem),
            _ => None,
        }
    }
}

/// Raw action step submitted to [`BrowserController::perform`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserStepRequest {
    pub action: String,
    pub name: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
}

/// Validated browser step guaranteed to satisfy OpenSky's input boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedBrowserStep {
    pub action: BrowserAction,
    pub name: String,
    pub text: Option<String>,
    pub scope: Option<String>,
}

/// Validate a raw [`BrowserStepRequest`] against OpenSky's `perform()` rules.
///
/// Rejects invalid actions, unsafe or oversized names/scopes, unexpected text
/// on `click`, missing/blank/oversized/`\0`/`\r`-bearing text on `type` or
/// `select`, and unsafe option labels on `select`.
pub fn validate_step(step: &BrowserStepRequest) -> Result<ValidatedBrowserStep, BrowserError> {
    let action = BrowserAction::from_str_exact(&step.action)
        .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;

    if clean_name(&step.name).is_none() {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }

    if let Some(scope) = &step.scope
        && clean_name(scope).is_none()
    {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }

    match action {
        BrowserAction::Click => {
            if step.text.is_some() {
                return Err(BrowserError::new(BrowserErrorCode::Refused));
            }
        }
        BrowserAction::Type => {
            let text = step
                .text
                .as_deref()
                .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;
            if !is_valid_field_text(text) {
                return Err(BrowserError::new(BrowserErrorCode::Refused));
            }
        }
        BrowserAction::Select => {
            let text = step
                .text
                .as_deref()
                .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;
            if clean_name(text).is_none() || !is_valid_field_text(text) {
                return Err(BrowserError::new(BrowserErrorCode::Refused));
            }
        }
    }

    Ok(ValidatedBrowserStep {
        action,
        name: step.name.clone(),
        text: step.text.clone(),
        scope: step.scope.clone(),
    })
}

fn is_valid_field_text(text: &str) -> bool {
    !text.trim().is_empty()
        && utf16_len_le(text, MAX_FIELD_TEXT_LEN)
        && !text.contains('\0')
        && !text.contains('\r')
}

fn utf16_len_le(s: &str, max: usize) -> bool {
    if s.len() <= max {
        return true;
    }
    if s.len() > max.saturating_mul(3) {
        return false;
    }
    let mut count = 0usize;
    for ch in s.chars() {
        count += ch.len_utf16();
        if count > max {
            return false;
        }
    }
    true
}

/// Geometry and viewport metadata emitted by `locate().ready()`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlInfo {
    pub role: ControlRole,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub viewport_width: f64,
    pub viewport_height: f64,
}

impl ControlInfo {
    /// Returns `true` when all geometric fields are finite and positive where required.
    pub fn is_finite_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.viewport_width.is_finite()
            && self.viewport_height.is_finite()
            && self.width >= MIN_CONTROL_SIZE_PX
            && self.height >= MIN_CONTROL_SIZE_PX
            && self.viewport_width > 0.0
            && self.viewport_height > 0.0
    }
}

/// Outcome returned by `commit()` inside the isolated world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitOutcome {
    Confirmed,
    Unconfirmed,
    Changed,
}

impl CommitOutcome {
    /// Decode the JSON value returned by `Runtime.callFunctionOn` for `commit()`.
    pub fn from_cdp_value(value: &Value) -> Self {
        match value {
            Value::Bool(true) => Self::Confirmed,
            Value::String(s) if s == "unconfirmed" => Self::Unconfirmed,
            _ => Self::Changed,
        }
    }
}

// ---------------------------------------------------------------------------
// Hardened Session & Window Security Policy
// ---------------------------------------------------------------------------

/// Browser window/web-contents security flags mirroring `windowFor()` in `index.js`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPreferencesPolicy {
    pub show: bool,
    pub auto_hide_menu_bar: bool,
    pub fullscreenable: bool,
    pub cache: bool,
    pub sandbox: bool,
    pub context_isolation: bool,
    pub node_integration: bool,
    pub node_integration_in_worker: bool,
    pub node_integration_in_sub_frames: bool,
    pub webview_tag: bool,
    pub dev_tools: bool,
    pub navigate_on_drag_drop: bool,
    pub disable_dialogs: bool,
    pub spellcheck: bool,
    pub background_throttling: bool,
    pub web_security: bool,
    pub allow_running_insecure_content: bool,
    pub preload: Option<String>,
    pub webrtc_ip_handling_policy: String,
    pub allow_permissions: bool,
    pub allow_device_permissions: bool,
    pub allow_display_media: bool,
    pub allow_downloads: bool,
    pub allow_popups: bool,
    pub allow_webview_attach: bool,
    pub allow_prevent_unload: bool,
    pub allow_http_login_prompt: bool,
    pub allow_client_cert_selection: bool,
    pub allow_bluetooth_selection: bool,
    pub allow_page_title_updates: bool,
}

impl WebPreferencesPolicy {
    /// Default hardened policy applied to every isolated browser window.
    pub fn hardened() -> Self {
        Self {
            show: false,
            auto_hide_menu_bar: true,
            fullscreenable: false,
            cache: false,
            sandbox: true,
            context_isolation: true,
            node_integration: false,
            node_integration_in_worker: false,
            node_integration_in_sub_frames: false,
            webview_tag: false,
            dev_tools: false,
            navigate_on_drag_drop: false,
            disable_dialogs: true,
            spellcheck: false,
            background_throttling: false,
            web_security: true,
            allow_running_insecure_content: false,
            preload: None,
            webrtc_ip_handling_policy: WEBRTC_IP_HANDLING_POLICY.to_string(),
            allow_permissions: false,
            allow_device_permissions: false,
            allow_display_media: false,
            allow_downloads: false,
            allow_popups: false,
            allow_webview_attach: false,
            allow_prevent_unload: false,
            allow_http_login_prompt: false,
            allow_client_cert_selection: false,
            allow_bluetooth_selection: false,
            allow_page_title_updates: false,
        }
    }

    /// Returns `true` if every mandatory isolation invariant holds.
    pub fn is_hardened(&self) -> bool {
        !self.cache
            && self.sandbox
            && self.context_isolation
            && self.web_security
            && self.disable_dialogs
            && !self.node_integration
            && !self.node_integration_in_worker
            && !self.node_integration_in_sub_frames
            && !self.webview_tag
            && !self.dev_tools
            && !self.navigate_on_drag_drop
            && !self.allow_running_insecure_content
            && self.preload.is_none()
            && !self.allow_permissions
            && !self.allow_device_permissions
            && !self.allow_display_media
            && !self.allow_downloads
            && !self.allow_popups
            && !self.allow_webview_attach
            && !self.allow_prevent_unload
            && self.webrtc_ip_handling_policy == WEBRTC_IP_HANDLING_POLICY
    }
}

impl Default for WebPreferencesPolicy {
    fn default() -> Self {
        Self::hardened()
    }
}

/// Determine whether a network request should be cancelled for `origin`.
///
/// Blocks all sub-frame loads and any non-same-origin or non-HTTPS request.
#[inline]
pub fn should_block_request(url: &str, resource_type: &str, origin: &str) -> bool {
    resource_type == "subFrame" || !same_origin(url, origin)
}

/// Determine whether a navigation or redirect event should be allowed.
#[inline]
pub fn should_allow_navigation(url: &str, is_main_frame: bool, origin: &str) -> bool {
    is_main_frame && same_origin(url, origin)
}

/// Append OpenSky's mandatory [`CSP_LOCKDOWN_DIRECTIVE`] to main-frame
/// response headers while preserving any existing `Content-Security-Policy`.
///
/// Returns `true` when headers were modified.
pub fn apply_csp_lockdown(
    resource_type: &str,
    headers: &mut BTreeMap<String, Vec<String>>,
) -> bool {
    if resource_type != "mainFrame" {
        return false;
    }
    if let Some((_, values)) = headers
        .iter_mut()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-security-policy"))
    {
        values.push(CSP_LOCKDOWN_DIRECTIVE.to_string());
    } else {
        headers.insert(
            "Content-Security-Policy".to_string(),
            vec![CSP_LOCKDOWN_DIRECTIVE.to_string()],
        );
    }
    true
}

// ---------------------------------------------------------------------------
// Click Approval Preview Crop & Normalization
// ---------------------------------------------------------------------------

/// Integer pixel crop rectangle inside the browser window content bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewArea {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Window content size used to map CSS viewport coordinates to capture pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentBounds {
    pub width: u32,
    pub height: u32,
}

/// Normalized click preview sent to the local human approval UI.
///
/// `x`, `y`, `w`, and `h` are thousandths (`0..=1000`) relative to the small
/// cropped region around the target control.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewResult {
    pub frame: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[inline]
fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// Compute the `<= 240×108` capture crop rectangle and scaled center/size for a
/// click target box inside `content`.
pub fn compute_preview_area(
    info: &ControlInfo,
    content: ContentBounds,
) -> Result<(PreviewArea, f64, f64, f64, f64), BrowserError> {
    if content.width == 0 || content.height == 0 || !info.is_finite_valid() {
        return Err(BrowserError::new(BrowserErrorCode::Changed));
    }
    let cw = f64::from(content.width);
    let ch = f64::from(content.height);
    let sx = cw / info.viewport_width;
    let sy = ch / info.viewport_height;
    let cx = (info.x + info.width / 2.0) * sx;
    let cy = (info.y + info.height / 2.0) * sy;

    let w_u32 = content.width.min(PREVIEW_MAX_WIDTH);
    let h_u32 = content.height.min(PREVIEW_MAX_HEIGHT);
    let w = f64::from(w_u32);
    let h = f64::from(h_u32);

    let area_x = js_round(cx - w / 2.0)
        .max(0.0)
        .min((content.width - w_u32) as f64) as u32;
    let area_y = js_round(cy - h / 2.0)
        .max(0.0)
        .min((content.height - h_u32) as f64) as u32;

    Ok((
        PreviewArea {
            x: area_x,
            y: area_y,
            width: w_u32,
            height: h_u32,
        },
        cx,
        cy,
        sx,
        sy,
    ))
}

/// Assemble the normalized [`PreviewResult`] from a non-empty captured data URL.
pub fn build_preview_result(
    info: &ControlInfo,
    content: ContentBounds,
    data_url: String,
) -> Result<PreviewResult, BrowserError> {
    if data_url.is_empty() {
        return Err(BrowserError::new(BrowserErrorCode::Changed));
    }
    let (area, cx, cy, sx, sy) = compute_preview_area(info, content)?;
    let w = f64::from(area.width);
    let h = f64::from(area.height);
    Ok(PreviewResult {
        frame: data_url,
        x: js_round((PREVIEW_GRID_SCALE * (cx - f64::from(area.x))) / w) as i32,
        y: js_round((PREVIEW_GRID_SCALE * (cy - f64::from(area.y))) / h) as i32,
        w: js_round((PREVIEW_GRID_SCALE * info.width * sx) / w) as i32,
        h: js_round((PREVIEW_GRID_SCALE * info.height * sy) / h) as i32,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Mirror of `control.js` Matching & Safety Rules
// ---------------------------------------------------------------------------

/// Normalize text the same way as `control.js`:
/// trim, collapse Unicode whitespace runs to single ASCII space, lowercase.
pub fn normalize_control_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, part) in s.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        for ch in part.chars().flat_map(char::to_lowercase) {
            out.push(ch);
        }
    }
    out
}

fn normalized_control_text_eq(raw: &str, normalized_wanted: &str) -> bool {
    let mut wanted_chars = normalized_wanted.chars();
    for (idx, part) in raw.split_whitespace().enumerate() {
        if idx > 0 && wanted_chars.next() != Some(' ') {
            return false;
        }
        for ch in part.chars().flat_map(char::to_lowercase) {
            if wanted_chars.next() != Some(ch) {
                return false;
            }
        }
    }
    wanted_chars.next().is_none()
}

#[inline]
fn is_js_word_char(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'_'
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn contains_word_boundary_end_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    for i in 0..=(haystack.len() - needle.len()) {
        if haystack[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            let after_ok = match haystack.get(i + needle.len()) {
                None => true,
                Some(&b) => !is_js_word_char(b),
            };
            if after_ok {
                return true;
            }
        }
    }
    false
}

fn contains_word_boundary_start_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    for i in 0..=(haystack.len() - needle.len()) {
        let before_ok = match i.checked_sub(1).and_then(|j| haystack.get(j)) {
            None => true,
            Some(&b) => !is_js_word_char(b),
        };
        if before_ok && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
}

fn contains_word_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if haystack.len() < needle.len() {
        return false;
    }
    for i in 0..=(haystack.len() - needle.len()) {
        let before_ok = match i.checked_sub(1).and_then(|j| haystack.get(j)) {
            None => true,
            Some(&b) => !is_js_word_char(b),
        };
        let after_ok = match haystack.get(i + needle.len()) {
            None => true,
            Some(&b) => !is_js_word_char(b),
        };
        if before_ok && after_ok && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
}

fn contains_one_dot_time_ci(haystack: &str) -> bool {
    let bytes = haystack.as_bytes();
    // "one" (3 bytes) + any single char except '\r'/'\n' (>= 1 byte) + "time" (4 bytes) >= 8 bytes
    if bytes.len() < 8 {
        return false;
    }
    for i in 0..=(bytes.len() - 8) {
        if bytes[i..i + 3].eq_ignore_ascii_case(b"one") {
            let mut rest = haystack[i + 3..].chars();
            if let Some(sep) = rest.next()
                && !matches!(sep, '\r' | '\n')
                && rest.as_str().len() >= 4
                && rest.as_str().as_bytes()[..4].eq_ignore_ascii_case(b"time")
            {
                return true;
            }
        }
    }
    false
}

#[inline]
fn ends_with_ascii_ci(s: &str, suffix: &[u8]) -> bool {
    let b = s.as_bytes();
    b.len() >= suffix.len() && b[b.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

#[inline]
fn starts_with_ascii_ci(s: &str, prefix: &[u8]) -> bool {
    let b = s.as_bytes();
    b.len() >= prefix.len() && b[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Exact port of the sensitive-field regex in `control.js`:
/// `/pass(word|code)?|pin\b|card|\bcc-|cvv|cvc|secret|token|one.time|\botp\b|verification/i`
pub fn is_sensitive_field_label(haystack: &str) -> bool {
    let bytes = haystack.as_bytes();
    contains_ascii_ci(bytes, b"pass")
        || contains_word_boundary_end_ci(bytes, b"pin")
        || contains_ascii_ci(bytes, b"card")
        || contains_word_boundary_start_ci(bytes, b"cc-")
        || contains_ascii_ci(bytes, b"cvv")
        || contains_ascii_ci(bytes, b"cvc")
        || contains_ascii_ci(bytes, b"secret")
        || contains_ascii_ci(bytes, b"token")
        || contains_one_dot_time_ci(haystack)
        || contains_word_ci(bytes, b"otp")
        || contains_ascii_ci(bytes, b"verification")
}

/// Check whether an input/select field must be skipped because of its
/// `autocomplete` attribute or sensitive `name` / `id` / requested label.
pub fn is_sensitive_input(
    autocomplete: &str,
    element_name: &str,
    element_id: &str,
    requested_name: &str,
) -> bool {
    if !matches!(autocomplete, "" | "on" | "off") {
        return true;
    }
    is_sensitive_field_label(element_name)
        || is_sensitive_field_label(element_id)
        || is_sensitive_field_label(requested_name)
        || (ends_with_ascii_ci(element_name, b"one") && starts_with_ascii_ci(element_id, b"time"))
        || (ends_with_ascii_ci(element_id, b"one") && starts_with_ascii_ci(requested_name, b"time"))
}

/// HTML element category tracked by the pure-Rust `control.js` snapshot model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomTag {
    Input,
    Textarea,
    Select,
    Button,
    Anchor,
    Dialog,
    Group,
    Other,
}

/// Computed CSS visibility properties inspected for `<option>` and text inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct DomStyle {
    pub display_none: bool,
    pub visibility_visible: bool,
    pub opacity_zero: bool,
    pub webkit_text_security_none: bool,
}

impl Default for DomStyle {
    fn default() -> Self {
        Self {
            display_none: false,
            visibility_visible: true,
            opacity_zero: false,
            webkit_text_security_none: true,
        }
    }
}

/// `<option>` element descriptor inside a `<select>` control.
#[derive(Debug, Clone, PartialEq)]
pub struct DomOption {
    pub index: usize,
    pub label: String,
    pub disabled: bool,
    pub hidden_or_aria_hidden_or_disabled: bool,
    /// Styles from the `<option>` itself up to (excluding) its `<select>`.
    pub ancestor_styles: Vec<DomStyle>,
}

/// Bounding rectangle in CSS viewport coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Snapshot node used by [`locate_in_snapshot`] to enforce `control.js` rules
/// directly in pure Rust unit/integration tests and offline audits.
#[derive(Debug, Clone, PartialEq)]
pub struct DomNode {
    pub node_id: u64,
    pub tag: DomTag,
    pub input_type: String,
    pub role_attr: Option<String>,
    pub visible: bool,
    pub inside_unavailable: bool,
    pub disabled: bool,
    pub inside_disabled_or_busy: bool,
    pub read_only: bool,
    pub autocomplete: String,
    pub name_attr: String,
    pub id_attr: String,
    pub label: String,
    pub size: usize,
    pub max_length: Option<usize>,
    pub anchor_origin: Option<String>,
    pub has_download: bool,
    pub target_attr: Option<String>,
    pub rect: DomRect,
    pub style: DomStyle,
    /// Whether `document.elementFromPoint(center)` resolves to this control.
    pub hit_test_self: bool,
    /// Whether this node is a visible modal dialog (`dialog:modal` or `[aria-modal=true]`).
    pub is_modal: bool,
    /// Ancestor node IDs from root down to parent (used for modal containment and scoping).
    pub ancestors: Vec<u64>,
    pub options: Vec<DomOption>,
    pub selected_index: Option<usize>,
    pub checked: Option<bool>,
    pub aria_expanded: Option<bool>,
}

/// Page snapshot evaluated by [`locate_in_snapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct DomSnapshot {
    pub origin: String,
    pub href: String,
    pub active_element_id: Option<u64>,
    pub is_top_frame: bool,
    pub visibility_visible: bool,
    pub viewport_width: f64,
    pub viewport_height: f64,
    pub stale: bool,
    pub nodes: Vec<DomNode>,
}

/// Result of locating a single control in a [`DomSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct LocatedControl {
    pub node_id: u64,
    pub group_id: Option<u64>,
    pub option_index: Option<usize>,
    pub ready: bool,
    pub state: Option<ControlState>,
    pub info: ControlInfo,
}

/// Observable pre-commit control state checked for two-frame stability and
/// post-commit confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlState {
    SelectedIndex(usize),
    Toggle(bool),
}

/// Three-valued discovery outcome matching `control.js`:
/// - `NotYet`: nothing matched yet (keep waiting for another frame)
/// - `UnsafeOrAmbiguous`: unsafe/ambiguous/stale state (stop discovery immediately)
/// - `Found(LocatedControl)`: unique match found (may still have `ready == false`)
#[derive(Debug, Clone, PartialEq)]
pub enum LocateOutcome {
    NotYet,
    UnsafeOrAmbiguous,
    Found(LocatedControl),
}

/// Classify a DOM node into its interactive [`ControlRole`] for `action`.
pub fn classify_control_kind(
    node: &DomNode,
    action: BrowserAction,
    requested_name: &str,
    origin: &str,
) -> Option<ControlRole> {
    if node.inside_unavailable {
        return None;
    }
    match node.tag {
        DomTag::Input | DomTag::Textarea | DomTag::Select => {
            let ty = node.input_type.as_str();
            if action == BrowserAction::Click {
                return match ty {
                    "button" | "submit" | "reset" => Some(ControlRole::Button),
                    "checkbox" => Some(ControlRole::Checkbox),
                    "radio" => Some(ControlRole::Radio),
                    _ => None,
                };
            }
            if is_sensitive_input(
                &node.autocomplete,
                &node.name_attr,
                &node.id_attr,
                requested_name,
            ) {
                return None;
            }
            if action == BrowserAction::Select {
                return (ty == "select-one" && node.size <= 1).then_some(ControlRole::Select);
            }
            if !SAFE_TEXT_INPUT_TYPES.contains(&ty)
                || node.read_only
                || !node.style.webkit_text_security_none
            {
                return None;
            }
            Some(ControlRole::Field)
        }
        DomTag::Anchor => {
            if action != BrowserAction::Click {
                return None;
            }
            if node.anchor_origin.as_deref() != Some(origin)
                || node.has_download
                || matches!(node.target_attr.as_deref(), Some(t) if !t.is_empty() && t != "_self")
            {
                return None;
            }
            Some(ControlRole::Link)
        }
        DomTag::Button => (action == BrowserAction::Click).then_some(ControlRole::Button),
        _ => {
            if action != BrowserAction::Click {
                return None;
            }
            match node.role_attr.as_deref() {
                Some("button") => Some(ControlRole::Button),
                Some("link") => Some(ControlRole::Link),
                Some("menuitem") => Some(ControlRole::Menuitem),
                _ => None,
            }
        }
    }
}

/// Error returned by [`active_modal_root`] when unrelated visible modals make
/// the scope ambiguous.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmbiguousModalError;

/// Resolve the innermost visible modal dialog root.
///
/// Returns `Ok(None)` when no modal dialog is visible (document root),
/// `Ok(Some(node_id))` when nested modals have a unique innermost dialog, and
/// `Err(AmbiguousModalError)` when two unrelated visible modals make the scope
/// ambiguous.
pub fn active_modal_root(nodes: &[DomNode]) -> Result<Option<u64>, AmbiguousModalError> {
    let mut root: Option<u64> = None;
    for node in nodes {
        if !node.is_modal || !node.visible {
            continue;
        }
        if let Some(current_root) = root
            && !node.ancestors.contains(&current_root)
        {
            return Err(AmbiguousModalError);
        }
        root = Some(node.node_id);
    }
    Ok(root)
}

fn node_matches_selector(node: &DomNode, action: BrowserAction) -> bool {
    match action {
        BrowserAction::Type => {
            node.tag == DomTag::Textarea
                || (node.tag == DomTag::Input
                    && !BUTTON_INPUT_TYPES.contains(&node.input_type.as_str()))
        }
        BrowserAction::Select => node.tag == DomTag::Select,
        BrowserAction::Click => {
            node.tag == DomTag::Button
                || node.tag == DomTag::Anchor
                || (node.tag == DomTag::Input
                    && BUTTON_INPUT_TYPES.contains(&node.input_type.as_str()))
                || matches!(
                    node.role_attr.as_deref(),
                    Some("button" | "link" | "menuitem")
                )
        }
    }
}

fn node_is_group(node: &DomNode) -> bool {
    node.tag == DomTag::Group
        || node.tag == DomTag::Dialog
        || matches!(
            node.role_attr.as_deref(),
            Some("region" | "group" | "row" | "dialog" | "alertdialog")
        )
}

fn option_for(node: &DomNode, wanted_option: &str) -> Result<Option<usize>, ()> {
    if node.options.len() > MAX_OPTIONS {
        return Err(());
    }
    let mut matched: Option<usize> = None;
    for opt in &node.options {
        if !normalized_control_text_eq(&opt.label, wanted_option) {
            continue;
        }
        if matched.is_some() || opt.disabled || opt.hidden_or_aria_hidden_or_disabled {
            return Err(());
        }
        if opt
            .ancestor_styles
            .iter()
            .any(|s| s.display_none || !s.visibility_visible || s.opacity_zero)
        {
            return Err(());
        }
        matched = Some(opt.index);
    }
    Ok(matched)
}

fn state_of(node: &DomNode, role: ControlRole) -> Option<ControlState> {
    match role {
        ControlRole::Select => node.selected_index.map(ControlState::SelectedIndex),
        ControlRole::Checkbox | ControlRole::Radio => node.checked.map(ControlState::Toggle),
        ControlRole::Button | ControlRole::Menuitem => node.aria_expanded.map(ControlState::Toggle),
        ControlRole::Field | ControlRole::Link => None,
    }
}

/// Expected document state checked by [`locate_in_snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedSnapshot<'a> {
    pub origin: &'a str,
    pub href: &'a str,
    pub active_element: Option<u64>,
    pub modal_root: Option<u64>,
}

/// Evaluate OpenSky's `control.js` `find()` rules on a pure-Rust [`DomSnapshot`].
pub fn locate_in_snapshot(
    snapshot: &DomSnapshot,
    expected: ExpectedSnapshot<'_>,
    action: BrowserAction,
    name: &str,
    scope: Option<&str>,
    choice: Option<&str>,
) -> LocateOutcome {
    let ExpectedSnapshot {
        origin: expected_origin,
        href: expected_href,
        active_element: expected_active_element,
        modal_root: expected_modal_root,
    } = expected;
    if snapshot.stale
        || snapshot.origin != expected_origin
        || snapshot.href != expected_href
        || snapshot.active_element_id != expected_active_element
        || !snapshot.is_top_frame
        || !snapshot.visibility_visible
    {
        return LocateOutcome::UnsafeOrAmbiguous;
    }

    let modal_root = match active_modal_root(&snapshot.nodes) {
        Ok(r) => r,
        Err(AmbiguousModalError) => return LocateOutcome::UnsafeOrAmbiguous,
    };
    if modal_root != expected_modal_root {
        return LocateOutcome::UnsafeOrAmbiguous;
    }

    let in_root = |node: &DomNode| match modal_root {
        None => true,
        Some(root_id) => node.node_id == root_id || node.ancestors.contains(&root_id),
    };

    let group_id = if let Some(scope_name) = scope {
        let wanted_scope = normalize_control_text(scope_name);
        let mut group_count = 0usize;
        let mut found_group: Option<u64> = None;
        for g in snapshot
            .nodes
            .iter()
            .filter(|n| in_root(n) && node_is_group(n))
        {
            group_count += 1;
            if group_count > MAX_GROUPS {
                return LocateOutcome::UnsafeOrAmbiguous;
            }
            if !g.visible || g.inside_unavailable {
                continue;
            }
            if !normalized_control_text_eq(&g.label, &wanted_scope) {
                continue;
            }
            if found_group.is_some() {
                return LocateOutcome::UnsafeOrAmbiguous;
            }
            found_group = Some(g.node_id);
        }
        match found_group {
            Some(id) => Some(id),
            None => return LocateOutcome::NotYet,
        }
    } else {
        modal_root
    };

    let in_group = |node: &DomNode| match group_id {
        None => true,
        Some(gid) => node.ancestors.contains(&gid),
    };

    let wanted = normalize_control_text(name);
    let wanted_option = choice.map(normalize_control_text);
    let mut candidate_count = 0usize;
    let mut found: Option<LocatedControl> = None;

    for el in snapshot
        .nodes
        .iter()
        .filter(|n| in_group(n) && node_matches_selector(n, action))
    {
        candidate_count += 1;
        if candidate_count > MAX_NODES {
            return LocateOutcome::UnsafeOrAmbiguous;
        }
        if !el.visible || !normalized_control_text_eq(&el.label, &wanted) {
            continue;
        }
        let r = el.rect;
        if r.width < MIN_CONTROL_SIZE_PX
            || r.height < MIN_CONTROL_SIZE_PX
            || r.x + r.width <= 0.0
            || r.y + r.height <= 0.0
            || r.x >= snapshot.viewport_width
            || r.y >= snapshot.viewport_height
        {
            continue;
        }
        let role = match classify_control_kind(el, action, name, expected_origin) {
            Some(role) => role,
            None => return LocateOutcome::UnsafeOrAmbiguous,
        };
        if found.is_some() {
            return LocateOutcome::UnsafeOrAmbiguous;
        }
        let option_index = if action == BrowserAction::Select {
            let opt_name = match wanted_option.as_deref() {
                Some(s) => s,
                None => return LocateOutcome::UnsafeOrAmbiguous,
            };
            match option_for(el, opt_name) {
                Ok(idx) => idx,
                Err(()) => return LocateOutcome::UnsafeOrAmbiguous,
            }
        } else {
            None
        };
        let ready = !el.disabled
            && !el.inside_disabled_or_busy
            && r.x >= 0.0
            && r.y >= 0.0
            && r.x + r.width <= snapshot.viewport_width
            && r.y + r.height <= snapshot.viewport_height
            && el.hit_test_self
            && (action != BrowserAction::Select || option_index.is_some());

        found = Some(LocatedControl {
            node_id: el.node_id,
            group_id,
            option_index,
            ready,
            state: state_of(el, role),
            info: ControlInfo {
                role,
                x: r.x,
                y: r.y,
                width: r.width,
                height: r.height,
                viewport_width: snapshot.viewport_width,
                viewport_height: snapshot.viewport_height,
            },
        });
    }

    match found {
        Some(ctrl) => LocateOutcome::Found(ctrl),
        None => LocateOutcome::NotYet,
    }
}

/// Two-frame stability comparator mirroring `same(a, b)` in `control.js`.
pub fn same_control_match(a: &LocatedControl, b: &LocatedControl) -> bool {
    a.ready
        && b.ready
        && a.node_id == b.node_id
        && a.group_id == b.group_id
        && a.option_index == b.option_index
        && a.state == b.state
        && a.info == b.info
}

/// Error returned by [`collect_label_text`] when a label exceeds
/// `MAX_LABEL_TEXT_NODES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabelTextLimitError;

/// Validate replacement text immediately before dispatching a `type` commit.
///
/// Mirrors `commit()` checks in `control.js`: enforces `maxLength` (when set)
/// and rejects `\r`/`\n` for single-line `<input>` elements.
pub fn validate_commit_text(tag: DomTag, max_length: Option<usize>, text: &str) -> bool {
    if let Some(max) = max_length
        && !utf16_len_le(text, max)
    {
        return false;
    }
    !(tag == DomTag::Input && (text.contains('\r') || text.contains('\n')))
}

/// Pure text-node label collector enforcing the `256`-node ceiling from `control.js`.
pub fn collect_label_text<'a>(
    parts: impl IntoIterator<Item = (&'a str, bool)>,
) -> Result<String, LabelTextLimitError> {
    let mut out = String::new();
    let mut visited = 0usize;
    let mut has_part = false;
    for (data, excluded) in parts {
        visited += 1;
        if visited > MAX_LABEL_TEXT_NODES {
            return Err(LabelTextLimitError);
        }
        if !excluded {
            if has_part {
                out.push(' ');
            }
            out.push_str(data);
            has_part = true;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Cooperative Cancellation Token (AbortController Equivalent)
// ---------------------------------------------------------------------------

/// Cloneable cancellation token carrying an atomic [`BrowserErrorCode`] reason.
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: Arc<CancelState>,
}

#[derive(Default)]
struct CancelState {
    reason: AtomicU8,
    notify: Notify,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn already_cancelled(code: BrowserErrorCode) -> Self {
        let token = Self::new();
        token.cancel_with(code);
        token
    }

    #[inline]
    pub fn cancel(&self) {
        self.cancel_with(BrowserErrorCode::Cancelled);
    }

    pub fn cancel_with(&self, code: BrowserErrorCode) {
        let encoded = encode_error_code(code);
        if self
            .inner
            .reason
            .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.inner.notify.notify_waiters();
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.reason.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub fn reason(&self) -> Option<BrowserErrorCode> {
        decode_error_code(self.inner.reason.load(Ordering::Acquire))
    }

    pub fn throw_if_cancelled(&self) -> Result<(), BrowserError> {
        if let Some(code) = self.reason() {
            Err(BrowserError::new(code))
        } else {
            Ok(())
        }
    }

    pub async fn cancelled(&self) -> BrowserErrorCode {
        if let Some(code) = self.reason() {
            return code;
        }
        let notified = self.inner.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if let Some(code) = self.reason() {
            return code;
        }
        notified.await;
        self.reason().unwrap_or(BrowserErrorCode::Cancelled)
    }
}

const fn encode_error_code(code: BrowserErrorCode) -> u8 {
    match code {
        BrowserErrorCode::Missing => 1,
        BrowserErrorCode::Ambiguous => 2,
        BrowserErrorCode::Changed => 3,
        BrowserErrorCode::Unconfirmed => 4,
        BrowserErrorCode::Refused => 5,
        BrowserErrorCode::Load => 6,
        BrowserErrorCode::Cancelled => 7,
    }
}

const fn decode_error_code(val: u8) -> Option<BrowserErrorCode> {
    match val {
        1 => Some(BrowserErrorCode::Missing),
        2 => Some(BrowserErrorCode::Ambiguous),
        3 => Some(BrowserErrorCode::Changed),
        4 => Some(BrowserErrorCode::Unconfirmed),
        5 => Some(BrowserErrorCode::Refused),
        6 => Some(BrowserErrorCode::Load),
        7 => Some(BrowserErrorCode::Cancelled),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// CDP Client Trait & Isolated-World Control Handle
// ---------------------------------------------------------------------------

/// Minimal Chrome DevTools Protocol client scoped to one web contents instance.
pub trait CdpClient: Send + Sync {
    fn is_attached(&self) -> bool;
    fn attach(&self, protocol_version: &str) -> Result<(), BrowserError>;
    fn detach(&self);
    fn send_command(
        &self,
        method: &'static str,
        params: Value,
    ) -> BoxFuture<'_, Result<Value, BrowserError>>;
}

/// Handle to a single `locate()` object living inside a private CDP isolated world.
pub struct CdpControlHandle {
    client: Arc<dyn CdpClient>,
    object_id: String,
    released: AtomicBool,
}

impl CdpControlHandle {
    /// Create the private isolated world and instantiate `locate()` with data
    /// arguments (never interpolated source text).
    ///
    /// For `type` actions, replacement text is NEVER sent here; only `select`
    /// sends its option label as the search `choice`.
    pub async fn locate(
        client: Arc<dyn CdpClient>,
        step: &ValidatedBrowserStep,
        origin: &str,
        op_token: &CancelToken,
        caller_signal: Option<&CancelToken>,
        deadline: tokio::time::Instant,
    ) -> Result<Self, BrowserError> {
        let frame_tree = race_wait(
            client.send_command("Page.getFrameTree", json!({})),
            op_token,
            caller_signal,
            deadline,
            BrowserErrorCode::Changed,
        )
        .await??;

        let frame_id = frame_tree
            .pointer("/frameTree/frame/id")
            .and_then(Value::as_str)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;

        let world = race_wait(
            client.send_command(
                "Page.createIsolatedWorld",
                json!({
                    "frameId": frame_id,
                    "worldName": ISOLATED_WORLD_NAME,
                }),
            ),
            op_token,
            caller_signal,
            deadline,
            BrowserErrorCode::Changed,
        )
        .await??;

        let execution_context_id = world
            .get("executionContextId")
            .cloned()
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;

        let choice_arg = if step.action == BrowserAction::Select {
            step.text.as_deref()
        } else {
            None
        };

        let call_args = json!([
            { "value": step.action.as_str() },
            { "value": step.name },
            { "value": origin },
            { "value": step.scope },
            { "value": choice_arg },
        ]);

        let response = race_wait(
            client.send_command(
                "Runtime.callFunctionOn",
                json!({
                    "executionContextId": execution_context_id,
                    "functionDeclaration": LOCATE_CONTROL_SCRIPT,
                    "arguments": call_args,
                }),
            ),
            op_token,
            caller_signal,
            deadline,
            BrowserErrorCode::Changed,
        )
        .await??;

        let result = response
            .get("result")
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Ambiguous))?;
        if result.get("subtype").and_then(Value::as_str) == Some("error") {
            return Err(BrowserError::new(BrowserErrorCode::Ambiguous));
        }
        let object_id = result
            .get("objectId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Ambiguous))?
            .to_string();

        Ok(Self {
            client,
            object_id,
            released: AtomicBool::new(false),
        })
    }

    async fn call(
        &self,
        function_declaration: &'static str,
        values: Vec<Value>,
        op_token: &CancelToken,
        caller_signal: Option<&CancelToken>,
        deadline: tokio::time::Instant,
    ) -> Result<Value, BrowserError> {
        let arguments: Vec<Value> = values.into_iter().map(|v| json!({ "value": v })).collect();
        let mut answer = race_wait(
            self.client.send_command(
                "Runtime.callFunctionOn",
                json!({
                    "objectId": self.object_id,
                    "functionDeclaration": function_declaration,
                    "arguments": arguments,
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
            ),
            op_token,
            caller_signal,
            deadline,
            BrowserErrorCode::Changed,
        )
        .await??;

        if answer.get("exceptionDetails").is_some_and(|v| !v.is_null()) {
            return Err(BrowserError::new(BrowserErrorCode::Changed));
        }
        Ok(answer
            .pointer_mut("/result/value")
            .map(Value::take)
            .unwrap_or(Value::Null))
    }

    pub async fn ready(
        &self,
        op_token: &CancelToken,
        caller_signal: Option<&CancelToken>,
        deadline: tokio::time::Instant,
    ) -> Result<Option<ControlInfo>, BrowserError> {
        let value = self
            .call(
                "function () { return this.ready(); }",
                Vec::new(),
                op_token,
                caller_signal,
                deadline,
            )
            .await?;
        if value.is_null() {
            return Ok(None);
        }
        let info: ControlInfo = serde_json::from_value(value)
            .map_err(|_| BrowserError::new(BrowserErrorCode::Changed))?;
        if !info.is_finite_valid() {
            return Err(BrowserError::new(BrowserErrorCode::Changed));
        }
        Ok(Some(info))
    }

    pub async fn current(
        &self,
        op_token: &CancelToken,
        caller_signal: Option<&CancelToken>,
        deadline: tokio::time::Instant,
    ) -> Result<bool, BrowserError> {
        let value = self
            .call(
                "function () { return this.current(); }",
                Vec::new(),
                op_token,
                caller_signal,
                deadline,
            )
            .await?;
        Ok(value == Value::Bool(true))
    }

    pub async fn commit(
        &self,
        text: Option<&str>,
        op_token: &CancelToken,
        caller_signal: Option<&CancelToken>,
        deadline: tokio::time::Instant,
    ) -> Result<CommitOutcome, BrowserError> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let until_ms = now_ms.saturating_add(COMMIT_VALIDITY_WINDOW_MS);
        let value = self
            .call(
                "function (words, until) { return this.commit(words, until); }",
                vec![
                    text.map_or(Value::Null, |t| Value::String(t.to_string())),
                    json!(until_ms),
                ],
                op_token,
                caller_signal,
                deadline,
            )
            .await?;
        Ok(CommitOutcome::from_cdp_value(&value))
    }

    pub async fn release(&self) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = self
            .client
            .send_command(
                "Runtime.callFunctionOn",
                json!({
                    "objectId": self.object_id,
                    "functionDeclaration": "function () { this.release(); }",
                    "arguments": [],
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
            )
            .await;
    }
}

// ---------------------------------------------------------------------------
// Browser Host / Window / Event Abstraction
// ---------------------------------------------------------------------------

/// Events emitted by the isolated browser window / web contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowEvent {
    BeforeInput,
    BeforeMouseDown,
    BeforeMouseWheel,
    BeforeMouseMove,
    DidStartNavigation,
    DidNavigateInPage,
    DidNavigate { url: String },
    RenderProcessGone,
    Closed,
}

impl WindowEvent {
    /// Returns `true` for events that invalidate an active `perform()` run.
    pub const fn invalidates_active_action(&self) -> bool {
        matches!(
            self,
            Self::BeforeInput
                | Self::BeforeMouseDown
                | Self::BeforeMouseWheel
                | Self::DidStartNavigation
                | Self::DidNavigateInPage
                | Self::RenderProcessGone
        )
    }
}

/// Ephemeral isolated window backing one HTTPS origin.
pub trait BrowserWindow: Send + Sync {
    fn partition_id(&self) -> &str;
    fn origin(&self) -> &str;
    fn policy(&self) -> &WebPreferencesPolicy;
    fn is_destroyed(&self) -> bool;
    fn is_visible(&self) -> bool;
    fn is_minimized(&self) -> bool;
    fn is_loading_main_frame(&self) -> bool;
    fn current_url(&self) -> String;
    fn content_bounds(&self) -> ContentBounds;
    fn show(&self);
    fn destroy(&self);
    fn load_url(&self, url: &str) -> BoxFuture<'_, Result<(), BrowserError>>;
    fn capture_page(&self, area: PreviewArea) -> BoxFuture<'_, Result<String, BrowserError>>;
    fn cdp(&self) -> Arc<dyn CdpClient>;
    fn subscribe_events(&self) -> broadcast::Receiver<WindowEvent>;
}

/// Factory creating hardened single-origin isolated browser windows.
pub trait BrowserHost: Send + Sync {
    fn create_window(
        &self,
        origin: String,
        partition_id: String,
        policy: WebPreferencesPolicy,
    ) -> Result<Arc<dyn BrowserWindow>, BrowserError>;
}

/// Data presented to the local human approval callback for a validated action.
#[derive(Clone)]
pub struct BrowserApprovalRequest {
    pub action: BrowserAction,
    pub name: String,
    pub scope: Option<String>,
    pub text: Option<String>,
    pub role: ControlRole,
    pub origin: String,
    pub signal: CancelToken,
    pub preview: Option<PreviewResult>,
}

/// Callback checking whether the browser action is still allowed to proceed.
/// Returning `false` aborts immediately with [`BrowserErrorCode::Cancelled`].
pub type CheckFn = Arc<dyn Fn() -> BoxFuture<'static, bool> + Send + Sync>;

/// Local human approval callback. Only returning `true` permits `commit()`.
pub type ApproveFn = Arc<dyn Fn(BrowserApprovalRequest) -> BoxFuture<'static, bool> + Send + Sync>;

// ---------------------------------------------------------------------------
// Isolated Browser Controller (`createBrowser` Port)
// ---------------------------------------------------------------------------

struct ActiveTab {
    id: u64,
    origin: String,
    window: Arc<dyn BrowserWindow>,
}

struct PendingGuard {
    slot: Arc<Mutex<Option<CancelToken>>>,
    token: CancelToken,
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(&cur.inner, &self.token.inner))
        {
            *guard = None;
        }
    }
}

struct CdpAttachGuard {
    cdp: Arc<dyn CdpClient>,
    window: Arc<dyn BrowserWindow>,
    attached: bool,
}

impl Drop for CdpAttachGuard {
    fn drop(&mut self) {
        if self.attached && !self.window.is_destroyed() && self.cdp.is_attached() {
            self.cdp.detach();
        }
    }
}

/// Manages at most one isolated HTTPS browser window and serializes all
/// `open` / `perform` operations with strict cancellation and timeout fences.
pub struct BrowserController {
    host: Arc<dyn BrowserHost>,
    current: Arc<Mutex<Option<ActiveTab>>>,
    pending: Arc<Mutex<Option<CancelToken>>>,
    next_tab_id: AtomicU64,
    operation_timeout: Duration,
}

impl BrowserController {
    pub fn new(host: Arc<dyn BrowserHost>) -> Self {
        Self {
            host,
            current: Arc::new(Mutex::new(None)),
            pending: Arc::new(Mutex::new(None)),
            next_tab_id: AtomicU64::new(1),
            operation_timeout: Duration::from_millis(OPERATION_TIMEOUT_MS),
        }
    }

    pub fn with_operation_timeout(mut self, timeout: Duration) -> Self {
        self.operation_timeout = timeout;
        self
    }

    /// Return `true` when an isolated browser window exists and is not destroyed.
    pub fn is_open(&self) -> bool {
        let guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().is_some_and(|tab| !tab.window.is_destroyed())
    }

    /// Abort any in-flight `open` or `perform` operation with [`BrowserErrorCode::Cancelled`].
    pub fn cancel(&self) {
        let token = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(t) = token {
            t.cancel_with(BrowserErrorCode::Cancelled);
        }
    }

    /// Cancel any pending operation, destroy the active window, and clear state.
    pub fn close(&self) {
        self.cancel();
        let tab = self
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(t) = tab
            && !t.window.is_destroyed()
        {
            t.window.destroy();
        }
    }

    fn begin_operation(
        &self,
        caller_signal: Option<&CancelToken>,
    ) -> Result<(CancelToken, PendingGuard, tokio::time::Instant), BrowserError> {
        if let Some(sig) = caller_signal {
            sig.throw_if_cancelled()?;
        }
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }
        let op_token = CancelToken::new();
        *guard = Some(op_token.clone());
        let deadline = tokio::time::Instant::now() + self.operation_timeout;
        Ok((
            op_token.clone(),
            PendingGuard {
                slot: Arc::clone(&self.pending),
                token: op_token,
            },
            deadline,
        ))
    }

    /// Open a validated credential-free HTTPS URL inside a fresh ephemeral window.
    pub async fn open(
        &self,
        raw_url: &str,
        caller_signal: Option<&CancelToken>,
    ) -> Result<(), BrowserError> {
        if let Some(sig) = caller_signal {
            sig.throw_if_cancelled()?;
        }
        let url =
            browser_url(raw_url).ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;
        if self.is_open() {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }
        let origin =
            url_origin(&url).ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;

        let (op_token, _pending_guard, deadline) = self.begin_operation(caller_signal)?;
        let policy = WebPreferencesPolicy::hardened();
        if !policy.is_hardened() {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }
        let partition = ephemeral_partition_id();
        if partition.starts_with("persist:") {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }

        let window = self
            .host
            .create_window(origin.clone(), partition, policy)
            .map_err(|_| BrowserError::new(BrowserErrorCode::Load))?;

        let tab_id = self.next_tab_id.fetch_add(1, Ordering::Relaxed);
        {
            let mut guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(ActiveTab {
                id: tab_id,
                origin: origin.clone(),
                window: Arc::clone(&window),
            });
        }

        // Watch window close/cross-origin events while loading.
        let mut rx = window.subscribe_events();
        let current_ref = Arc::clone(&self.current);
        let pending_ref = Arc::clone(&self.pending);
        let win_watch = Arc::clone(&window);
        let origin_watch = origin.clone();
        let watcher = tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(WindowEvent::Closed) => {
                        let was_current = {
                            let mut guard = current_ref.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.as_ref().is_some_and(|t| t.id == tab_id) {
                                *guard = None;
                                true
                            } else {
                                false
                            }
                        };
                        if was_current
                            && let Some(t) = pending_ref
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone()
                        {
                            t.cancel_with(BrowserErrorCode::Cancelled);
                        }
                        break;
                    }
                    Ok(WindowEvent::DidNavigate { url }) => {
                        if !same_origin(&url, &origin_watch) && !win_watch.is_destroyed() {
                            win_watch.destroy();
                            break;
                        }
                    }
                    Ok(_) => continue,
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        let load_res = race_wait(
            window.load_url(&url),
            &op_token,
            caller_signal,
            deadline,
            BrowserErrorCode::Load,
        )
        .await;

        let outcome = match load_res {
            Ok(Ok(())) => {
                if let Some(sig) = caller_signal {
                    sig.throw_if_cancelled()?;
                }
                op_token.throw_if_cancelled()?;
                let still_current = {
                    let guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
                    guard.as_ref().is_some_and(|t| t.id == tab_id)
                };
                if !still_current || !same_origin(&window.current_url(), &origin) {
                    Err(BrowserError::new(BrowserErrorCode::Load))
                } else {
                    window.show();
                    Ok(())
                }
            }
            Ok(Err(_)) => {
                if let Some(code) = caller_signal.and_then(CancelToken::reason) {
                    Err(BrowserError::new(code))
                } else if let Some(code) = op_token.reason() {
                    Err(BrowserError::new(code))
                } else {
                    Err(BrowserError::new(BrowserErrorCode::Load))
                }
            }
            Err(err) => Err(err),
        };

        if outcome.is_err() {
            watcher.abort();
            {
                let mut guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
                if guard.as_ref().is_some_and(|t| t.id == tab_id) {
                    *guard = None;
                }
            }
            if !window.is_destroyed() {
                window.destroy();
            }
        }

        outcome
    }

    /// Execute one validated, human-approved control interaction in the open tab.
    pub async fn perform(
        &self,
        step: BrowserStepRequest,
        caller_signal: Option<&CancelToken>,
        check: CheckFn,
        approve: ApproveFn,
    ) -> Result<(), BrowserError> {
        let (tab_id, origin, window) = {
            let guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
            let tab = guard
                .as_ref()
                .filter(|t| !t.window.is_destroyed())
                .ok_or_else(|| BrowserError::new(BrowserErrorCode::Missing))?;
            (tab.id, tab.origin.clone(), Arc::clone(&tab.window))
        };

        let validated = validate_step(&step)?;
        let (op_token, _pending_guard, deadline) = self.begin_operation(caller_signal)?;

        let cdp = window.cdp();
        if cdp.is_attached() {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }

        let started_url = window.current_url();
        let mut rx = window.subscribe_events();
        let sync_rx = Mutex::new(rx.resubscribe());
        let op_watch = op_token.clone();
        let win_watch = Arc::clone(&window);
        let origin_watch = origin.clone();
        let watcher = tokio::spawn(async move {
            loop {
                match rx.recv().await {
                    Ok(ev) if ev.invalidates_active_action() => {
                        op_watch.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Ok(WindowEvent::DidNavigate { url }) => {
                        if !same_origin(&url, &origin_watch) && !win_watch.is_destroyed() {
                            win_watch.destroy();
                        }
                        op_watch.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Ok(WindowEvent::Closed) => {
                        op_watch.cancel_with(BrowserErrorCode::Cancelled);
                        break;
                    }
                    Ok(_) => continue,
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        op_watch.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        let drain_events = || {
            let mut guard = sync_rx.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match guard.try_recv() {
                    Ok(ev) if ev.invalidates_active_action() => {
                        op_token.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Ok(WindowEvent::DidNavigate { url }) => {
                        if !same_origin(&url, &origin) && !window.is_destroyed() {
                            window.destroy();
                        }
                        op_token.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Ok(WindowEvent::Closed) => {
                        op_token.cancel_with(BrowserErrorCode::Cancelled);
                        break;
                    }
                    Ok(_) => continue,
                    Err(broadcast::error::TryRecvError::Lagged(_)) => {
                        op_token.cancel_with(BrowserErrorCode::Changed);
                        break;
                    }
                    Err(broadcast::error::TryRecvError::Empty)
                    | Err(broadcast::error::TryRecvError::Closed) => break,
                }
            }
        };

        let validate_state = || -> Result<(), BrowserError> {
            if let Some(sig) = caller_signal {
                sig.throw_if_cancelled()?;
            }
            drain_events();
            op_token.throw_if_cancelled()?;
            let still_current = {
                let guard = self.current.lock().unwrap_or_else(|e| e.into_inner());
                guard.as_ref().is_some_and(|t| t.id == tab_id)
            };
            if !still_current
                || window.is_destroyed()
                || !window.is_visible()
                || window.is_minimized()
                || window.is_loading_main_frame()
                || window.current_url() != started_url
                || !same_origin(&started_url, &origin)
            {
                return Err(BrowserError::new(BrowserErrorCode::Changed));
            }
            Ok(())
        };

        let mut attach_guard = CdpAttachGuard {
            cdp: Arc::clone(&cdp),
            window: Arc::clone(&window),
            attached: false,
        };
        let mut control_handle: Option<Arc<CdpControlHandle>> = None;

        let result = async {
            // Initial checkpoint before touching CDP.
            validate_state()?;
            let ok = race_wait(
                (check)(),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?;
            if !ok {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }
            validate_state()?;

            if cdp.is_attached() {
                return Err(BrowserError::new(BrowserErrorCode::Refused));
            }

            cdp.attach(CDP_PROTOCOL_VERSION)?;
            attach_guard.attached = true;

            let control = Arc::new(
                CdpControlHandle::locate(
                    Arc::clone(&cdp),
                    &validated,
                    &origin,
                    &op_token,
                    caller_signal,
                    deadline,
                )
                .await?,
            );
            control_handle = Some(Arc::clone(&control));

            let maybe_info = control.ready(&op_token, caller_signal, deadline).await?;
            validate_state()?;
            if !race_wait(
                (check)(),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?
            {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }
            validate_state()?;

            let info = maybe_info.ok_or_else(|| BrowserError::new(BrowserErrorCode::Ambiguous))?;

            let preview = if validated.action == BrowserAction::Click {
                let content = window.content_bounds();
                let (area, _, _, _, _) = compute_preview_area(&info, content)?;
                let data_url = race_wait(
                    window.capture_page(area),
                    &op_token,
                    caller_signal,
                    deadline,
                    BrowserErrorCode::Changed,
                )
                .await??;
                Some(build_preview_result(&info, content, data_url)?)
            } else {
                None
            };

            if !control.current(&op_token, caller_signal, deadline).await? {
                return Err(BrowserError::new(BrowserErrorCode::Changed));
            }

            validate_state()?;
            if !race_wait(
                (check)(),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?
            {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }
            validate_state()?;

            let approval_req = BrowserApprovalRequest {
                action: validated.action,
                name: validated.name,
                scope: validated.scope,
                text: validated.text.clone(),
                role: info.role,
                origin: origin.clone(),
                signal: op_token.clone(),
                preview: preview.clone(),
            };
            let approved = race_wait(
                (approve)(approval_req),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?;
            if let Some(sig) = caller_signal {
                sig.throw_if_cancelled()?;
            }
            drain_events();
            op_token.throw_if_cancelled()?;
            if !approved {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }

            validate_state()?;
            if !race_wait(
                (check)(),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?
            {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }
            validate_state()?;

            if let Some(initial_preview) = preview {
                let content = window.content_bounds();
                let (area, _, _, _, _) = compute_preview_area(&info, content)?;
                let latest_frame = race_wait(
                    window.capture_page(area),
                    &op_token,
                    caller_signal,
                    deadline,
                    BrowserErrorCode::Changed,
                )
                .await??;
                if latest_frame.is_empty() || latest_frame != initial_preview.frame {
                    return Err(BrowserError::new(BrowserErrorCode::Changed));
                }
            }

            validate_state()?;
            if !race_wait(
                (check)(),
                &op_token,
                caller_signal,
                deadline,
                BrowserErrorCode::Changed,
            )
            .await?
            {
                return Err(BrowserError::new(BrowserErrorCode::Cancelled));
            }
            // No extra await between this final synchronous validation and dispatch.
            validate_state()?;

            let outcome = control
                .commit(
                    validated.text.as_deref(),
                    &op_token,
                    caller_signal,
                    deadline,
                )
                .await?;
            match outcome {
                CommitOutcome::Confirmed => Ok(()),
                CommitOutcome::Unconfirmed => Err(BrowserError::new(BrowserErrorCode::Unconfirmed)),
                CommitOutcome::Changed => Err(BrowserError::new(BrowserErrorCode::Changed)),
            }
        }
        .await;

        watcher.abort();
        if attach_guard.attached && !window.is_destroyed() && cdp.is_attached() {
            if let Some(ctrl) = control_handle.take() {
                ctrl.release().await;
            }
            cdp.detach();
            attach_guard.attached = false;
        }
        result
    }
}

async fn race_wait<T, F>(
    fut: F,
    op_token: &CancelToken,
    caller_signal: Option<&CancelToken>,
    deadline: tokio::time::Instant,
    timeout_code: BrowserErrorCode,
) -> Result<T, BrowserError>
where
    F: Future<Output = T>,
{
    if let Some(sig) = caller_signal {
        sig.throw_if_cancelled()?;
    }
    op_token.throw_if_cancelled()?;

    if let Some(sig) = caller_signal {
        tokio::select! {
            biased;
            code = op_token.cancelled() => Err(BrowserError::new(code)),
            code = sig.cancelled() => Err(BrowserError::new(code)),
            _ = tokio::time::sleep_until(deadline) => Err(BrowserError::new(timeout_code)),
            val = fut => {
                sig.throw_if_cancelled()?;
                op_token.throw_if_cancelled()?;
                Ok(val)
            }
        }
    } else {
        tokio::select! {
            biased;
            code = op_token.cancelled() => Err(BrowserError::new(code)),
            _ = tokio::time::sleep_until(deadline) => Err(BrowserError::new(timeout_code)),
            val = fut => {
                op_token.throw_if_cancelled()?;
                Ok(val)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct MockCdpState {
        attached: bool,
        attach_count: usize,
        detach_count: usize,
        commands: Vec<(&'static str, Value)>,
        ready_response: Option<Value>,
        current_response: bool,
        commit_response: Value,
        locate_error: bool,
    }

    struct MockCdp {
        state: Mutex<MockCdpState>,
    }

    impl MockCdp {
        fn new(
            ready_response: Option<Value>,
            current_response: bool,
            commit_response: Value,
        ) -> Self {
            Self {
                state: Mutex::new(MockCdpState {
                    ready_response,
                    current_response,
                    commit_response,
                    ..Default::default()
                }),
            }
        }
    }

    impl CdpClient for MockCdp {
        fn is_attached(&self) -> bool {
            self.state.lock().unwrap().attached
        }

        fn attach(&self, protocol_version: &str) -> Result<(), BrowserError> {
            assert_eq!(protocol_version, CDP_PROTOCOL_VERSION);
            let mut st = self.state.lock().unwrap();
            st.attached = true;
            st.attach_count += 1;
            Ok(())
        }

        fn detach(&self) {
            let mut st = self.state.lock().unwrap();
            st.attached = false;
            st.detach_count += 1;
        }

        fn send_command(
            &self,
            method: &'static str,
            params: Value,
        ) -> BoxFuture<'_, Result<Value, BrowserError>> {
            let reply = {
                let mut st = self.state.lock().unwrap();
                st.commands.push((method, params.clone()));
                match method {
                    "Page.getFrameTree" => Ok(json!({ "frameTree": { "frame": { "id": "F1" } } })),
                    "Page.createIsolatedWorld" => Ok(json!({ "executionContextId": 42 })),
                    "Runtime.callFunctionOn" => {
                        if params.get("executionContextId").is_some() {
                            if st.locate_error {
                                Ok(json!({ "result": { "subtype": "error" } }))
                            } else {
                                Ok(json!({ "result": { "objectId": "obj-1" } }))
                            }
                        } else {
                            let decl = params
                                .get("functionDeclaration")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if decl.contains("this.ready()") {
                                let v = st.ready_response.clone().unwrap_or(Value::Null);
                                Ok(json!({ "result": { "value": v } }))
                            } else if decl.contains("this.current()") {
                                Ok(json!({ "result": { "value": st.current_response } }))
                            } else if decl.contains("this.commit(") {
                                Ok(json!({ "result": { "value": st.commit_response.clone() } }))
                            } else {
                                Ok(json!({ "result": { "value": Value::Null } }))
                            }
                        }
                    }
                    _ => Err(BrowserError::new(BrowserErrorCode::Changed)),
                }
            };
            Box::pin(async move { reply })
        }
    }

    struct MockWindow {
        partition: String,
        origin: String,
        policy: WebPreferencesPolicy,
        destroyed: AtomicBool,
        visible: AtomicBool,
        minimized: AtomicBool,
        loading: AtomicBool,
        url: Mutex<String>,
        frames: Mutex<Vec<String>>,
        load_gate: Mutex<Option<Arc<Notify>>>,
        load_error: Mutex<Option<BrowserError>>,
        disposed: Mutex<Vec<&'static str>>,
        cdp: Arc<MockCdp>,
        tx: broadcast::Sender<WindowEvent>,
    }

    impl MockWindow {
        fn new(
            origin: String,
            partition: String,
            policy: WebPreferencesPolicy,
            cdp: Arc<MockCdp>,
        ) -> Self {
            let (tx, _) = broadcast::channel(32);
            Self {
                url: Mutex::new(format!("{origin}/")),
                partition,
                origin,
                policy,
                destroyed: AtomicBool::new(false),
                visible: AtomicBool::new(false),
                minimized: AtomicBool::new(false),
                loading: AtomicBool::new(false),
                frames: Mutex::new(vec!["data:image/png;base64,AAA".to_string()]),
                load_gate: Mutex::new(None),
                load_error: Mutex::new(None),
                disposed: Mutex::new(Vec::new()),
                cdp,
                tx,
            }
        }
    }

    impl BrowserWindow for MockWindow {
        fn partition_id(&self) -> &str {
            &self.partition
        }

        fn origin(&self) -> &str {
            &self.origin
        }

        fn policy(&self) -> &WebPreferencesPolicy {
            &self.policy
        }

        fn is_destroyed(&self) -> bool {
            self.destroyed.load(Ordering::Acquire)
        }

        fn is_visible(&self) -> bool {
            self.visible.load(Ordering::Acquire)
        }

        fn is_minimized(&self) -> bool {
            self.minimized.load(Ordering::Acquire)
        }

        fn is_loading_main_frame(&self) -> bool {
            self.loading.load(Ordering::Acquire)
        }

        fn current_url(&self) -> String {
            self.url.lock().unwrap().clone()
        }

        fn content_bounds(&self) -> ContentBounds {
            ContentBounds {
                width: 800,
                height: 600,
            }
        }

        fn show(&self) {
            self.visible.store(true, Ordering::Release);
        }

        fn destroy(&self) {
            if !self.destroyed.swap(true, Ordering::AcqRel) {
                let mut d = self.disposed.lock().unwrap();
                d.push("connections");
                d.push("data");
                let _ = self.tx.send(WindowEvent::Closed);
            }
        }

        fn load_url(&self, _url: &str) -> BoxFuture<'_, Result<(), BrowserError>> {
            let gate = self.load_gate.lock().unwrap().clone();
            let err = *self.load_error.lock().unwrap();
            Box::pin(async move {
                if let Some(n) = gate {
                    n.notified().await;
                }
                if let Some(e) = err {
                    return Err(e);
                }
                Ok(())
            })
        }

        fn capture_page(&self, _area: PreviewArea) -> BoxFuture<'_, Result<String, BrowserError>> {
            let frame = {
                let mut frames = self.frames.lock().unwrap();
                if frames.len() > 1 {
                    frames.remove(0)
                } else {
                    frames.first().cloned().unwrap_or_default()
                }
            };
            Box::pin(async move { Ok(frame) })
        }

        fn cdp(&self) -> Arc<dyn CdpClient> {
            Arc::clone(&self.cdp) as Arc<dyn CdpClient>
        }

        fn subscribe_events(&self) -> broadcast::Receiver<WindowEvent> {
            self.tx.subscribe()
        }
    }

    struct MockHost {
        last_window: Mutex<Option<Arc<MockWindow>>>,
        next_cdp: Mutex<Option<Arc<MockCdp>>>,
        load_gate: Mutex<Option<Arc<Notify>>>,
        load_error: Mutex<Option<BrowserError>>,
    }

    impl MockHost {
        fn new(cdp: Arc<MockCdp>) -> Self {
            Self {
                last_window: Mutex::new(None),
                next_cdp: Mutex::new(Some(cdp)),
                load_gate: Mutex::new(None),
                load_error: Mutex::new(None),
            }
        }
    }

    impl BrowserHost for MockHost {
        fn create_window(
            &self,
            origin: String,
            partition_id: String,
            policy: WebPreferencesPolicy,
        ) -> Result<Arc<dyn BrowserWindow>, BrowserError> {
            let cdp = self
                .next_cdp
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| Arc::new(MockCdp::new(None, true, Value::Bool(true))));
            let win = Arc::new(MockWindow::new(origin, partition_id, policy, cdp));
            *win.load_gate.lock().unwrap() = self.load_gate.lock().unwrap().clone();
            *win.load_error.lock().unwrap() = *self.load_error.lock().unwrap();
            *self.last_window.lock().unwrap() = Some(Arc::clone(&win));
            Ok(win)
        }
    }

    fn click_info() -> Value {
        json!({
            "role": "button",
            "x": 100.0,
            "y": 50.0,
            "width": 80.0,
            "height": 32.0,
            "viewportWidth": 800.0,
            "viewportHeight": 600.0,
        })
    }

    fn check_true() -> CheckFn {
        Arc::new(|| Box::pin(async { true }))
    }

    fn approve_true() -> ApproveFn {
        Arc::new(|_| Box::pin(async { true }))
    }

    fn base_node(id: u64, tag: DomTag, label: &str) -> DomNode {
        DomNode {
            node_id: id,
            tag,
            input_type: match tag {
                DomTag::Input => "text".to_string(),
                DomTag::Textarea => "textarea".to_string(),
                DomTag::Select => "select-one".to_string(),
                _ => String::new(),
            },
            role_attr: None,
            visible: true,
            inside_unavailable: false,
            disabled: false,
            inside_disabled_or_busy: false,
            read_only: false,
            autocomplete: String::new(),
            name_attr: String::new(),
            id_attr: String::new(),
            label: label.to_string(),
            size: 1,
            max_length: None,
            anchor_origin: Some("https://example.org".to_string()),
            has_download: false,
            target_attr: None,
            rect: DomRect {
                x: 20.0,
                y: 20.0,
                width: 100.0,
                height: 30.0,
            },
            style: DomStyle::default(),
            hit_test_self: true,
            is_modal: false,
            ancestors: Vec::new(),
            options: Vec::new(),
            selected_index: None,
            checked: None,
            aria_expanded: None,
        }
    }

    #[test]
    fn accepts_explicit_https_urls_and_checks_same_origin() {
        assert_eq!(
            browser_url("https://EXAMPLE.org/Guide?a=b#topic"),
            Some("https://example.org/Guide?a=b#topic".to_string())
        );
        for bad in [
            "https:example.org",
            "http://example.org",
            "https://name:private@example.org",
            "https://@example.org",
            "data:text/html,hi",
            "file:///tmp/example",
            "javascript:alert(1)",
            "https://example.org/\nnext",
            "https://example.org\\@evil.test",
            "https://example.org/ remove",
        ] {
            assert_eq!(browser_url(bad), None, "expected reject for {bad}");
        }
        let long = format!("https://{}", "a".repeat(5000));
        assert_eq!(browser_url(&long), None);

        assert!(same_origin(
            "https://example.org/doc",
            "https://example.org"
        ));
        assert!(!same_origin(
            "https://example.org.evil.invalid/",
            "https://example.org"
        ));
        assert!(!same_origin(
            "https://example.org:8000",
            "https://example.org"
        ));
        assert!(!same_origin("http://example.org", "https://example.org"));
        assert!(!same_origin(
            "https://person@example.org",
            "https://example.org"
        ));
        assert!(!same_origin("file:///tmp", "https://example.org"));
        assert!(!same_origin("mailto:sample", "https://example.org"));
    }

    #[test]
    fn session_policy_and_csp_lockdown_are_hardened() {
        let policy = WebPreferencesPolicy::hardened();
        assert!(policy.is_hardened());
        assert!(!ephemeral_partition_id().starts_with("persist:"));
        assert!(should_block_request(
            "https://example.org/sub",
            "subFrame",
            "https://example.org"
        ));
        assert!(should_block_request(
            "https://evil.org/x",
            "xhr",
            "https://example.org"
        ));
        assert!(!should_block_request(
            "https://example.org/x",
            "xhr",
            "https://example.org"
        ));
        assert!(should_allow_navigation(
            "https://example.org/a",
            true,
            "https://example.org"
        ));
        assert!(!should_allow_navigation(
            "https://example.org/a",
            false,
            "https://example.org"
        ));
        assert!(!should_allow_navigation(
            "https://evil.org/a",
            true,
            "https://example.org"
        ));

        let mut headers = BTreeMap::new();
        headers.insert(
            "content-security-policy".to_string(),
            vec!["script-src 'none'".to_string()],
        );
        assert!(!apply_csp_lockdown("xhr", &mut headers));
        assert!(apply_csp_lockdown("mainFrame", &mut headers));
        let csp = &headers["content-security-policy"];
        assert_eq!(csp[0], "script-src 'none'");
        assert!(csp[1].contains("frame-src 'none'"));
        assert!(csp[1].contains("worker-src 'none'"));
        assert!(csp[1].contains("connect-src 'self'"));
    }

    #[tokio::test]
    async fn no_implicit_open_and_invalid_requests_rejected() {
        let cdp = Arc::new(MockCdp::new(Some(click_info()), true, Value::Bool(true)));
        let host = Arc::new(MockHost::new(cdp));
        let controller = BrowserController::new(host);

        assert!(!controller.is_open());
        assert_eq!(
            controller
                .open("file:///tmp/file", None)
                .await
                .unwrap_err()
                .code,
            BrowserErrorCode::Refused
        );
        let aborted = CancelToken::already_cancelled(BrowserErrorCode::Cancelled);
        assert_eq!(
            controller
                .open("https://example.com", Some(&aborted))
                .await
                .unwrap_err()
                .code,
            BrowserErrorCode::Cancelled
        );

        let approved = Arc::new(AtomicBool::new(false));
        let approved_ref = Arc::clone(&approved);
        let err = controller
            .perform(
                BrowserStepRequest {
                    action: "click".to_string(),
                    name: "Continue".to_string(),
                    text: None,
                    scope: None,
                },
                None,
                check_true(),
                Arc::new(move |_| {
                    approved_ref.store(true, Ordering::Release);
                    Box::pin(async { true })
                }),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Missing);
        assert!(!approved.load(Ordering::Acquire));
        controller.cancel();
        controller.close();
        assert!(!controller.is_open());
    }

    #[tokio::test]
    async fn cancel_while_opening_prevents_show_and_disposes_session() {
        let cdp = Arc::new(MockCdp::new(Some(click_info()), true, Value::Bool(true)));
        let host = Arc::new(MockHost::new(cdp));
        let gate = Arc::new(Notify::new());
        *host.load_gate.lock().unwrap() = Some(Arc::clone(&gate));
        let controller = Arc::new(BrowserController::new(
            Arc::clone(&host) as Arc<dyn BrowserHost>
        ));
        let signal = CancelToken::new();

        let ctrl_task = Arc::clone(&controller);
        let sig_task = signal.clone();
        let handle = tokio::spawn(async move {
            ctrl_task
                .open("https://example.org/", Some(&sig_task))
                .await
        });

        tokio::task::yield_now().await;
        signal.cancel();
        let err = handle.await.unwrap().unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Cancelled);
        gate.notify_waiters();
        tokio::task::yield_now().await;

        let win = host.last_window.lock().unwrap().clone().unwrap();
        assert!(!win.is_visible());
        assert!(!controller.is_open());
        assert_eq!(*win.disposed.lock().unwrap(), vec!["connections", "data"]);
    }

    #[tokio::test]
    async fn load_errors_never_echo_urls_or_page_text() {
        let cdp = Arc::new(MockCdp::new(None, true, Value::Bool(true)));
        let host = Arc::new(MockHost::new(cdp));
        *host.load_error.lock().unwrap() = Some(BrowserError::new(BrowserErrorCode::Load));
        let controller = BrowserController::new(host);

        let err = controller
            .open("https://example.org/sample?private=example", None)
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Load);
        assert!(!err.to_string().contains("example"));
        assert!(!controller.is_open());
    }

    #[tokio::test]
    async fn invalid_steps_and_stale_checks_never_attach_cdp() {
        let cdp = Arc::new(MockCdp::new(Some(click_info()), true, Value::Bool(true)));
        let host = Arc::new(MockHost::new(Arc::clone(&cdp)));
        let controller = BrowserController::new(Arc::clone(&host) as Arc<dyn BrowserHost>);
        controller.open("https://example.org", None).await.unwrap();

        let reviews = Arc::new(AtomicUsize::new(0));
        let rev_clone = Arc::clone(&reviews);
        let approve: ApproveFn = Arc::new(move |_| {
            rev_clone.fetch_add(1, Ordering::Relaxed);
            Box::pin(async { true })
        });

        let bad_steps = [
            ("eval", "Save", None, None),
            ("type", "Token", Some("word"), None),
            ("click", " ", None, None),
            ("type", "Search", Some(""), None),
            ("click", "Confirm", Some("word"), None),
            ("click", "Confirm", None, Some("")),
            ("select", "Month", Some("user@example.org"), None),
            ("select", "Month", None, None),
        ];
        for (action, name, text, scope) in bad_steps {
            let err = controller
                .perform(
                    BrowserStepRequest {
                        action: action.to_string(),
                        name: name.to_string(),
                        text: text.map(str::to_string),
                        scope: scope.map(str::to_string),
                    },
                    None,
                    check_true(),
                    Arc::clone(&approve),
                )
                .await
                .unwrap_err();
            assert_eq!(err.code, BrowserErrorCode::Refused, "case {action}/{name}");
        }

        let valid = BrowserStepRequest {
            action: "click".to_string(),
            name: "Send".to_string(),
            text: None,
            scope: None,
        };
        let err = controller
            .perform(
                valid.clone(),
                None,
                Arc::new(|| Box::pin(async { false })),
                Arc::clone(&approve),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Cancelled);

        let win = host.last_window.lock().unwrap().clone().unwrap();
        let tx = win.tx.clone();
        let err = controller
            .perform(
                valid,
                None,
                Arc::new(move || {
                    let _ = tx.send(WindowEvent::BeforeInput);
                    Box::pin(async { true })
                }),
                Arc::clone(&approve),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Changed);

        assert_eq!(cdp.state.lock().unwrap().attach_count, 0);
        assert_eq!(reviews.load(Ordering::Relaxed), 0);
        controller.close();
    }

    #[tokio::test]
    async fn click_happy_path_type_secret_isolation_and_frame_drift() {
        // Click happy path verifies preview crop, attach, and detach.
        let cdp = Arc::new(MockCdp::new(Some(click_info()), true, Value::Bool(true)));
        let host = Arc::new(MockHost::new(Arc::clone(&cdp)));
        let controller = BrowserController::new(Arc::clone(&host) as Arc<dyn BrowserHost>);
        controller.open("https://example.org", None).await.unwrap();

        let saw_preview = Arc::new(AtomicBool::new(false));
        let saw_ref = Arc::clone(&saw_preview);
        controller
            .perform(
                BrowserStepRequest {
                    action: "click".to_string(),
                    name: "Find".to_string(),
                    text: None,
                    scope: None,
                },
                None,
                check_true(),
                Arc::new(move |req| {
                    if let Some(p) = req.preview {
                        saw_ref.store(
                            !p.frame.is_empty() && p.x == 500 && p.y == 500,
                            Ordering::Release,
                        );
                    }
                    Box::pin(async { true })
                }),
            )
            .await
            .unwrap();
        assert!(saw_preview.load(Ordering::Acquire));
        assert_eq!(cdp.state.lock().unwrap().attach_count, 1);
        assert_eq!(cdp.state.lock().unwrap().detach_count, 1);
        assert!(!cdp.is_attached());

        // Type action never passes replacement text during locate().
        controller
            .perform(
                BrowserStepRequest {
                    action: "type".to_string(),
                    name: "Search".to_string(),
                    text: Some("ferry tickets".to_string()),
                    scope: None,
                },
                None,
                check_true(),
                approve_true(),
            )
            .await
            .unwrap();
        let locate_call = cdp
            .state
            .lock()
            .unwrap()
            .commands
            .iter()
            .rev()
            .find(|(m, p)| *m == "Runtime.callFunctionOn" && p.get("executionContextId").is_some())
            .cloned()
            .unwrap();
        let locate_args = locate_call.1["arguments"].as_array().unwrap();
        assert!(locate_args[4]["value"].is_null());

        // Frame drift between approval and commit fails closed with Changed.
        let win = host.last_window.lock().unwrap().clone().unwrap();
        *win.frames.lock().unwrap() = vec![
            "data:image/png;base64,FRAME1".to_string(),
            "data:image/png;base64,FRAME2".to_string(),
        ];
        let err = controller
            .perform(
                BrowserStepRequest {
                    action: "click".to_string(),
                    name: "Find".to_string(),
                    text: None,
                    scope: None,
                },
                None,
                check_true(),
                approve_true(),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Changed);

        // Unconfirmed commit propagates cleanly.
        *win.frames.lock().unwrap() = vec!["data:image/png;base64,SAME".to_string()];
        cdp.state.lock().unwrap().commit_response = Value::String("unconfirmed".to_string());
        let err = controller
            .perform(
                BrowserStepRequest {
                    action: "click".to_string(),
                    name: "Find".to_string(),
                    text: None,
                    scope: None,
                },
                None,
                check_true(),
                approve_true(),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, BrowserErrorCode::Unconfirmed);
    }

    #[test]
    fn control_js_sensitive_field_and_snapshot_invariants() {
        for sensitive in [
            "password",
            "passcode",
            "loginPass",
            "pin",
            "cardNumber",
            "cc-number",
            "cvv",
            "cvc",
            "client_secret",
            "api_token",
            "one-time",
            "one time",
            "otp",
            "verification",
        ] {
            assert!(is_sensitive_field_label(sensitive), "missed {sensitive}");
        }
        assert!(!is_sensitive_field_label("Search tickets"));
        assert!(!is_sensitive_field_label("opinion"));
        assert!(!is_sensitive_field_label("account-label"));
        assert!(is_sensitive_input("current-password", "", "", "Email"));
        assert!(!is_sensitive_input("off", "q", "search", "Search"));

        // Modal dialog scoping: nested modal picks innermost; unrelated modals -> ambiguous.
        let mut m1 = base_node(1, DomTag::Dialog, "Outer");
        m1.is_modal = true;
        let mut m2 = base_node(2, DomTag::Dialog, "Inner");
        m2.is_modal = true;
        m2.ancestors = vec![1];
        assert_eq!(active_modal_root(&[m1.clone(), m2]), Ok(Some(2)));

        let mut m3 = base_node(3, DomTag::Dialog, "Unrelated");
        m3.is_modal = true;
        assert_eq!(active_modal_root(&[m1, m3]), Err(AmbiguousModalError));

        // Unique button match inside named scope.
        let group_a = base_node(10, DomTag::Group, "May");
        let mut edit_a = base_node(11, DomTag::Button, "Edit");
        edit_a.ancestors = vec![10];
        let group_b = base_node(20, DomTag::Group, "June");
        let mut edit_b = base_node(21, DomTag::Button, "Edit");
        edit_b.ancestors = vec![20];
        let snap = DomSnapshot {
            origin: "https://example.org".to_string(),
            href: "https://example.org/".to_string(),
            active_element_id: None,
            is_top_frame: true,
            visibility_visible: true,
            viewport_width: 800.0,
            viewport_height: 600.0,
            stale: false,
            nodes: vec![group_a, edit_a.clone(), group_b, edit_b],
        };
        let expected_snap = ExpectedSnapshot {
            origin: "https://example.org",
            href: "https://example.org/",
            active_element: None,
            modal_root: None,
        };
        assert_eq!(
            locate_in_snapshot(
                &snap,
                expected_snap,
                BrowserAction::Click,
                "edit",
                None,
                None,
            ),
            LocateOutcome::UnsafeOrAmbiguous
        );
        let found = locate_in_snapshot(
            &snap,
            expected_snap,
            BrowserAction::Click,
            "edit",
            Some("may"),
            None,
        );
        let LocateOutcome::Found(ctrl) = found else {
            panic!("expected unique scoped control");
        };
        assert_eq!(ctrl.node_id, 11);
        assert!(ctrl.ready);
        assert!(same_control_match(&ctrl, &ctrl));

        // Cross-origin anchor rejected.
        let mut link = base_node(30, DomTag::Anchor, "Docs");
        link.anchor_origin = Some("https://evil.org".to_string());
        assert_eq!(
            classify_control_kind(&link, BrowserAction::Click, "Docs", "https://example.org"),
            None
        );

        // Select option validation rejects hidden/disabled/duplicate options.
        let mut sel = base_node(40, DomTag::Select, "Sort");
        sel.options = vec![
            DomOption {
                index: 0,
                label: "Newest".to_string(),
                disabled: false,
                hidden_or_aria_hidden_or_disabled: false,
                ancestor_styles: vec![DomStyle::default()],
            },
            DomOption {
                index: 1,
                label: "Oldest".to_string(),
                disabled: false,
                hidden_or_aria_hidden_or_disabled: false,
                ancestor_styles: vec![DomStyle {
                    opacity_zero: true,
                    ..DomStyle::default()
                }],
            },
        ];
        assert!(option_for(&sel, "newest").is_ok());
        assert!(option_for(&sel, "oldest").is_err());

        // Commit text checks.
        assert!(!validate_commit_text(DomTag::Input, Some(5), "123456"));
        assert!(!validate_commit_text(DomTag::Input, None, "a\nb"));
        assert!(validate_commit_text(DomTag::Textarea, None, "a\nb"));
        assert_eq!(
            collect_label_text([("Hello", false), ("secret", true)]),
            Ok("Hello".to_string())
        );
        assert!(collect_label_text((0..=MAX_LABEL_TEXT_NODES).map(|_| ("x", false))).is_err());
    }

    #[test]
    fn preview_crop_clamps_and_rejects_empty_frame() {
        let info = ControlInfo {
            role: ControlRole::Button,
            x: 10.0,
            y: 5.0,
            width: 40.0,
            height: 20.0,
            viewport_width: 800.0,
            viewport_height: 600.0,
        };
        let content = ContentBounds {
            width: 800,
            height: 600,
        };
        let res =
            build_preview_result(&info, content, "data:image/png;base64,OK".to_string()).unwrap();
        // Centered box near top-left clamps crop origin to (0, 0) with 240x108 region.
        assert_eq!(res.x, 125); // (30 / 240) * 1000
        assert_eq!(res.y, 139); // (15 / 108) * 1000
        assert_eq!(res.w, 167); // (40 / 240) * 1000
        assert_eq!(res.h, 185); // (20 / 108) * 1000
        assert_eq!(
            build_preview_result(&info, content, String::new())
                .unwrap_err()
                .code,
            BrowserErrorCode::Changed
        );
    }
}
