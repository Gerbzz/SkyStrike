//! Bounded LRU multi-session CDP browser pool ([`BrowserSessionPool`]),
//! multi-tab same-origin manager (`BTreeMap<TabId, ActiveTab>`), Chrome/Edge
//! Windows Registry `App Paths` discovery, ephemeral `--user-data-dir` launcher
//! under [`ContainedProcess`] Job-Object containment, extended CDP actions
//! (`Scroll`, `ScrollToText`, `GoBack`, `Refresh`, non-mutating
//! `ListSelectOptions <= 500`), event-driven CDP download tracker with FIPS
//! 180-4 SHA-256 verification, and per-turn pre-dispatch batch short-circuit.
//!
//! Security invariants:
//! - Every tab and navigation is constrained by [`same_origin`] and hardened
//!   [`WebPreferencesPolicy`] (reusing [`crate::os_browser_cdp`]).
//! - Browser executables are discovered via Windows Registry `App Paths` or
//!   standard install paths (never via untrusted `PATH`), launched with an
//!   ephemeral `--user-data-dir`, `--remote-debugging-address=127.0.0.1`,
//!   `--remote-debugging-port=0`, `NO_PROXY=127.0.0.1,localhost,::1`, and a
//!   kill-on-close Win32 Job Object ([`ContainedProcess`]).
//! - [`RejectionReason`] exposes only fixed, non-UI-leaked telemetry codes and
//!   never leaks raw DOM text, URLs, or Chromium exception strings.
//! - [`BrowserBatchTurn`] tracks `browser_batch_aborted` and short-circuits
//!   subsequent dependent actions BEFORE dispatch once an indexed action fails
//!   with a pre-dispatch rejection (`ElementNotFound`, `NoCopyableText`,
//!   `InvalidOptionIndex`).

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio_tungstenite::tungstenite::Message;

use crate::contained_process::{
    ContainedCommand, ContainedProcess, ContainedProcessError, validate_program_path,
};
use crate::os_browser_cdp::{
    BoxFuture, BrowserError, BrowserErrorCode, CdpClient, LOCATE_CONTROL_SCRIPT, MAX_OPTIONS,
    WebPreferencesPolicy, same_origin, url_origin,
};
use skystrike_core::file_ops::SafePath;
#[cfg(test)]
use skystrike_core::ledger::json_codec::sha256_hex;
#[path = "verified_download.rs"]
mod verified_download;
use skystrike_core::os_browser_cmds::{browser_url, clean_name};
pub use verified_download::{download_verified, download_with_check};

/// Default maximum concurrent browser sessions retained in [`BrowserSessionPool`].
pub const DEFAULT_MAX_SESSIONS: usize = 8;

/// Default maximum tabs permitted per [`BrowserSession`].
pub const DEFAULT_MAX_TABS_PER_SESSION: usize = 16;

/// Maximum `<option>` entries returned by non-mutating `ListSelectOptions`.
pub const MAX_SELECT_OPTIONS: usize = MAX_OPTIONS;

/// Default maximum downloaded file size verified on disk (`256 MiB`).
pub const DEFAULT_MAX_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum bytes retained from Chromium's crash/stderr tail when startup fails.
pub const MAX_CRASH_LOG_TAIL_BYTES: usize = 4096;

/// Loopback `NO_PROXY` isolation value injected into launched browser processes.
pub const LOCAL_NO_PROXY: &str = "127.0.0.1,localhost,::1";

/// Isolated-world helper enumerating a native `<select>` element's options
/// **without focusing or clicking** the control (strictly non-mutating, `<= 500`).
pub const LIST_SELECT_OPTIONS_SCRIPT: &str = r##"function listSelectOptions(name, origin, scope, maxOptions) {
  if (location.origin !== origin || window !== top) return { rejection: "cross_origin_blocked" };
  const normalize = (s) => s.trim().replace(/\s+/gu, " ").normalize().toLowerCase();
  const wanted = normalize(name);
  const inside = scope ? normalize(scope) : null;
  const visible = (el) =>
    el instanceof HTMLElement &&
    el.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  const unavailable = "[contenteditable],[inert],[aria-hidden=true i]";
  function labelText(el) {
    if (!el) return "";
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    const parts = [];
    let n = 0;
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      if (++n > 256) break;
      if (node.parentElement.closest("textarea,input,select,[contenteditable],script,style,[hidden],[aria-hidden=true i]"))
        continue;
      parts.push(node.data);
    }
    return parts.join(" ");
  }
  function label(el) {
    const ref = el.getAttribute("aria-labelledby")?.trim();
    if (ref) return ref.split(/\s+/).map((id) => labelText(document.getElementById(id))).join(" ");
    const aria = el.getAttribute("aria-label");
    if (aria) return aria;
    if (el.labels?.length) return Array.from(el.labels, labelText).join(" ");
    return labelText(el);
  }
  let root = document;
  if (inside) {
    let found = null;
    for (const g of document.querySelectorAll("section,article,form,fieldset,tr,dialog,[role=region],[role=group],[role=dialog]")) {
      if (!visible(g) || g.closest(unavailable)) continue;
      if (normalize(label(g)) === inside) {
        if (found) return { rejection: "element_not_found" };
        found = g;
      }
    }
    if (!found) return { rejection: "element_not_found" };
    root = found;
  }
  let match = null;
  for (const el of root.querySelectorAll("select")) {
    if (!visible(el) || el.closest(unavailable)) continue;
    if (normalize(label(el)) !== wanted) continue;
    if (match) return { rejection: "element_not_found" };
    match = el;
  }
  if (!match) return { rejection: "element_not_found" };
  if (match.options.length > maxOptions) return { rejection: "policy_blocked" };
  const options = [];
  for (let i = 0; i < match.options.length; i++) {
    const opt = match.options[i];
    options.push({
      index: i,
      label: opt.label || opt.textContent || "",
      value: opt.value || "",
      selected: !!opt.selected,
      disabled: !!opt.disabled,
    });
  }
  return { type: "select", source: "target", options };
}"##;

/// Isolated-world script for `ScrollToText` (data argument only, never string-interpolated).
pub const SCROLL_TO_TEXT_SCRIPT: &str = r##"function scrollToText(needle, origin) {
  if (location.origin !== origin || window !== top) return { found: false, rejection: "cross_origin_blocked" };
  const target = needle.trim().toLowerCase();
  if (!target) return { found: false, rejection: "element_not_found" };
  const walk = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let visited = 0;
  for (let node = walk.nextNode(); node && visited < 5000; node = walk.nextNode()) {
    visited++;
    const parent = node.parentElement;
    if (!parent || parent.closest("script,style,noscript,[hidden],[aria-hidden=true i]")) continue;
    if (node.data && node.data.toLowerCase().includes(target)) {
      parent.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
      const rect = parent.getBoundingClientRect();
      return { found: true, x: rect.x, y: rect.y };
    }
  }
  return { found: false, rejection: "element_not_found" };
}"##;

/// Isolated-world script for relative `Scroll { dx, dy }`.
pub const SCROLL_BY_SCRIPT: &str = r##"function scrollByDelta(dx, dy, origin) {
  if (location.origin !== origin || window !== top) return { ok: false, rejection: "cross_origin_blocked" };
  window.scrollBy({ left: dx, top: dy, behavior: "instant" });
  return { ok: true, scrollX: window.scrollX, scrollY: window.scrollY };
}"##;

/// Isolated-world script executing real indexed DOM interactions (`click_index`,
/// `input_index`, `select_option_index`, `copy_element_text`, `paste_element_text`)
/// against real Chrome/Edge pages with strict same-origin top-frame enforcement.
pub const INDEXED_DOM_ACTION_SCRIPT: &str = r##"function skyStrikeIndexedDomAction(kind, index, origin, text, optionIndex) {
  if (location.origin !== origin || window !== top) return { rejection: "cross_origin_blocked" };
  const visible = (el) =>
    el instanceof HTMLElement &&
    el.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  const unavailable = "[inert],[aria-hidden=true i]";
  const selector = "a[href],button,input:not([type=hidden]),textarea,select,[role=button],[role=link],[role=checkbox],[role=radio],[role=switch],[role=tab],[role=textbox],[role=combobox],[tabindex]:not([tabindex='-1'])";
  const controls = [];
  for (const el of document.querySelectorAll(selector)) {
    if (!visible(el) || el.closest(unavailable)) continue;
    controls.push(el);
  }
  const el = controls[index];
  if (!el) return { rejection: "element_not_found" };
  if (el.disabled || el.getAttribute("aria-disabled") === "true") {
    return { rejection: "policy_blocked" };
  }
  if (kind === "click_index") {
    el.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
    el.focus();
    el.click();
    return { ok: true, index, tag: el.tagName.toLowerCase() };
  }
  if (kind === "input_index") {
    if (el instanceof HTMLInputElement && el.type === "password") {
      return { rejection: "policy_blocked" };
    }
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      const proto = el instanceof HTMLInputElement ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      el.focus();
      if (setter) setter.call(el, text ?? "");
      else el.value = text ?? "";
      el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertReplacementText" }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
      return { ok: true, index };
    }
    return { rejection: "policy_blocked" };
  }
  if (kind === "select_option_index") {
    if (!(el instanceof HTMLSelectElement)) return { rejection: "invalid_option_index" };
    const optIdx = Number(optionIndex);
    if (!Number.isInteger(optIdx) || optIdx < 0 || optIdx >= el.options.length) {
      return { rejection: "invalid_option_index" };
    }
    if (el.options[optIdx].disabled) return { rejection: "policy_blocked" };
    el.selectedIndex = optIdx;
    el.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    return { ok: true, index, selectedIndex: optIdx, label: el.options[optIdx].label || el.options[optIdx].textContent || "" };
  }
  if (kind === "copy_element_text") {
    if (el instanceof HTMLInputElement && el.type === "password") {
      return { rejection: "policy_blocked" };
    }
    const copied = (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)
      ? (el.value || "")
      : (el.innerText || el.textContent || "").trim();
    if (!copied) return { rejection: "no_copyable_text" };
    return { ok: true, index, text: copied };
  }
  if (kind === "paste_element_text") {
    if (el instanceof HTMLInputElement && el.type === "password") {
      return { rejection: "policy_blocked" };
    }
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      el.focus();
      el.dispatchEvent(new Event("paste", { bubbles: true }));
      return { ok: true, index };
    }
    return { rejection: "policy_blocked" };
  }
  return { rejection: "policy_blocked" };
}"##;

// ============================================================================
// Telemetry RejectionReason & Errors (Zero Raw DOM/URL Leakage)
// ============================================================================

/// Non-UI-leaked telemetry code for definite pre-dispatch browser rejections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    ElementNotFound,
    NoCopyableText,
    InvalidOptionIndex,
    CrossOriginBlocked,
    InvalidUrl,
    PolicyBlocked,
    SessionNotFound,
    TabNotFound,
}

impl RejectionReason {
    /// Returns `true` for indexed-element rejections that establish the requested
    /// action was NOT dispatched and should short-circuit dependent batch steps.
    #[inline]
    pub const fn triggers_batch_short_circuit(self) -> bool {
        matches!(
            self,
            Self::ElementNotFound | Self::NoCopyableText | Self::InvalidOptionIndex
        )
    }

    /// Fixed safe guidance message (never includes page text, DOM attributes, or URLs).
    pub const fn fixed_guidance(self) -> &'static str {
        match self {
            Self::ElementNotFound => {
                "Target control was not found. Refresh page state before retrying."
            }
            Self::NoCopyableText => {
                "Target control has no copyable text. Clipboard was not modified."
            }
            Self::InvalidOptionIndex => {
                "Requested select option index is invalid. List select options first."
            }
            Self::CrossOriginBlocked => {
                "Cross-origin navigation or tab creation was blocked by same-origin policy."
            }
            Self::InvalidUrl => "Only credential-free https:// URLs are permitted.",
            Self::PolicyBlocked => "Browser action was blocked by hardened security policy.",
            Self::SessionNotFound => "Browser session does not exist or was evicted.",
            Self::TabNotFound => "Requested browser tab was not found in this session.",
        }
    }
}

/// Errors returned by [`BrowserSessionPool`], [`BrowserSession`], and [`BrowserProcessLauncher`].
#[derive(Debug, Error)]
pub enum BrowserPoolError {
    #[error("browser action rejected ({reason:?}): {}", .reason.fixed_guidance())]
    Rejected { reason: RejectionReason },
    #[error("browser error: {0}")]
    Browser(#[from] BrowserError),
    #[error("process launch/containment failed: {0}")]
    Process(#[from] ContainedProcessError),
    #[error("Chromium/Edge executable not found")]
    BrowserBinaryNotFound,
    #[error("browser exited before CDP became ready (exit_code={exit_code:?}): {crash_log_tail}")]
    StartupCrashed {
        exit_code: Option<u32>,
        crash_log_tail: String,
    },
    #[error("browser CDP endpoint did not become ready within {} ms", .0.as_millis())]
    StartupTimeout(Duration),
    #[error("download `{guid}` verification failed: {reason}")]
    DownloadInvalid { guid: String, reason: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl BrowserPoolError {
    /// Extracts the structured [`RejectionReason`] if this error is a pre-dispatch rejection.
    pub const fn rejection_reason(&self) -> Option<RejectionReason> {
        match self {
            Self::Rejected { reason } => Some(*reason),
            _ => None,
        }
    }
}

// ============================================================================
// Chrome / Edge Windows Registry Discovery & Ephemeral Launcher
// ============================================================================

/// Discovered Chromium-family browser flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserKind {
    Chrome,
    Edge,
    Brave,
    Custom,
}

/// Verified local browser binary located via Windows Registry `App Paths` or standard install dirs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredBrowser {
    pub kind: BrowserKind,
    pub executable: PathBuf,
    pub source: String,
}

/// Parses a Windows Registry `App Paths` default value (stripping outer quotes
/// and trailing whitespace) into a candidate executable path.
pub fn parse_registry_executable_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed)
        .trim();
    if unquoted.is_empty() || unquoted.contains('\0') {
        return None;
    }
    let path = PathBuf::from(unquoted);
    if !path.is_absolute() {
        return None;
    }
    let ext = path.extension()?.to_str()?;
    if !ext.eq_ignore_ascii_case("exe") {
        return None;
    }
    Some(path)
}

fn verify_browser_exe(path: &Path) -> bool {
    if validate_program_path(path.as_os_str()).is_err() {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.file_type().is_symlink() {
        return false;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return false;
        }
    }
    true
}

/// Discovers installed Chromium-family browsers (Chrome, Edge, Brave) via
/// Windows Registry `App Paths` (`HKCU` then `HKLM`), falling back to standard
/// Program Files / LocalAppData install paths (never consulting `PATH`).
pub fn discover_chromium_binaries() -> Vec<DiscoveredBrowser> {
    let mut found = Vec::new();
    let mut seen_lower: Vec<String> = Vec::new();

    let mut push_if_valid = |kind: BrowserKind, candidate: PathBuf, source: &str| {
        if !verify_browser_exe(&candidate) {
            return;
        }
        let key = candidate.to_string_lossy().to_ascii_lowercase();
        if !seen_lower.contains(&key) {
            seen_lower.push(key);
            found.push(DiscoveredBrowser {
                kind,
                executable: candidate,
                source: source.to_owned(),
            });
        }
    };

    #[cfg(windows)]
    {
        const REG_KEYS: &[(BrowserKind, &str)] = &[
            (
                BrowserKind::Chrome,
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe",
            ),
            (
                BrowserKind::Edge,
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe",
            ),
            (
                BrowserKind::Brave,
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\brave.exe",
            ),
        ];

        for &(kind, subkey) in REG_KEYS {
            for (hive_name, raw) in query_registry_app_path(subkey) {
                if let Some(exe) = parse_registry_executable_path(&raw) {
                    push_if_valid(kind, exe, hive_name);
                }
            }
        }

        // Standard non-PATH Windows install locations as deterministic fallbacks.
        let program_files = std::env::var_os("ProgramFiles").map(PathBuf::from);
        let program_files_x86 = std::env::var_os("ProgramFiles(x86)").map(PathBuf::from);
        let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);

        for root in [program_files, program_files_x86, local_app_data]
            .into_iter()
            .flatten()
        {
            push_if_valid(
                BrowserKind::Chrome,
                root.join(r"Google\Chrome\Application\chrome.exe"),
                "standard_dir",
            );
            push_if_valid(
                BrowserKind::Edge,
                root.join(r"Microsoft\Edge\Application\msedge.exe"),
                "standard_dir",
            );
            push_if_valid(
                BrowserKind::Brave,
                root.join(r"BraveSoftware\Brave-Browser\Application\brave.exe"),
                "standard_dir",
            );
        }
    }

    let _ = &mut push_if_valid;
    found
}

#[cfg(windows)]
fn query_registry_app_path(subkey: &str) -> Vec<(&'static str, String)> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ, REG_EXPAND_SZ, REG_SZ,
        REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::core::PCWSTR;

    let mut subkey_wide: Vec<u16> = std::ffi::OsStr::new(subkey).encode_wide().collect();
    subkey_wide.push(0);

    let mut out = Vec::new();
    for (hive_name, hive) in [
        ("hkcu_app_paths", HKEY_CURRENT_USER),
        ("hklm_app_paths", HKEY_LOCAL_MACHINE),
    ] {
        let mut hkey = HKEY::default();
        // SAFETY: `subkey_wide` is NUL-terminated UTF-16; handle is closed below.
        let open = unsafe {
            RegOpenKeyExW(
                hive,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                KEY_READ,
                &mut hkey,
            )
        };
        if open != ERROR_SUCCESS {
            continue;
        }
        let mut value_type = REG_VALUE_TYPE::default();
        let mut byte_len: u32 = 0;
        let query_len = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR::null(),
                None,
                Some(&mut value_type),
                None,
                Some(&mut byte_len),
            )
        };
        if query_len == ERROR_SUCCESS
            && byte_len > 0
            && byte_len <= 65_536
            && (value_type == REG_SZ || value_type == REG_EXPAND_SZ)
        {
            let mut buf = vec![0u8; byte_len as usize];
            let query_val = unsafe {
                RegQueryValueExW(
                    hkey,
                    PCWSTR::null(),
                    None,
                    Some(&mut value_type),
                    Some(buf.as_mut_ptr()),
                    Some(&mut byte_len),
                )
            };
            if query_val == ERROR_SUCCESS {
                let u16_len = (byte_len as usize) / 2;
                let mut wide = Vec::with_capacity(u16_len);
                for chunk in buf[..u16_len * 2].as_chunks::<2>().0 {
                    wide.push(u16::from_le_bytes(*chunk));
                }
                while wide.last() == Some(&0) {
                    wide.pop();
                }
                let val = String::from_utf16_lossy(&wide);
                if !val.trim().is_empty() {
                    out.push((hive_name, val));
                }
            }
        }
        // SAFETY: `hkey` was opened by `RegOpenKeyExW`.
        unsafe {
            let _ = RegCloseKey(hkey);
        }
    }
    out
}

/// Metadata parsed from Chromium's loopback `/json/version` endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpVersionInfo {
    pub port: u16,
    pub browser: String,
    pub protocol_version: String,
    pub web_socket_debugger_url: String,
}

/// Configuration for [`BrowserProcessLauncher`].
#[derive(Debug, Clone)]
pub struct BrowserLaunchConfig {
    pub executable: Option<PathBuf>,
    pub headless: bool,
    pub startup_timeout: Duration,
    pub extra_args: Vec<String>,
    pub temp_parent_dir: Option<PathBuf>,
}

impl Default for BrowserLaunchConfig {
    fn default() -> Self {
        Self {
            executable: None,
            headless: true,
            startup_timeout: Duration::from_secs(15),
            extra_args: Vec::new(),
            temp_parent_dir: None,
        }
    }
}

/// Ephemeral Chromium/Edge launcher backed by [`ContainedProcess`] (Job Object).
///
/// Dropping [`LaunchedBrowser`] immediately terminates the entire browser
/// process tree (browser + GPU + renderer + utility processes) and deletes the
/// temporary `--user-data-dir`.
pub struct LaunchedBrowser {
    process: ContainedProcess,
    user_data_dir: PathBuf,
    cdp_version: CdpVersionInfo,
    executable: PathBuf,
}

impl LaunchedBrowser {
    #[inline]
    pub fn pid(&self) -> u32 {
        self.process.pid()
    }

    #[inline]
    pub fn user_data_dir(&self) -> &Path {
        &self.user_data_dir
    }

    #[inline]
    pub fn cdp_version(&self) -> &CdpVersionInfo {
        &self.cdp_version
    }

    #[inline]
    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Explicitly terminates the browser Job Object immediately.
    pub fn terminate(&self) {
        let _ = self.process.terminate_tree();
    }
}

impl Drop for LaunchedBrowser {
    fn drop(&mut self) {
        let _ = self.process.terminate_tree();
        // Best-effort cleanup of the ephemeral profile directory.
        let _ = fs::remove_dir_all(&self.user_data_dir);
    }
}

/// Pure-Rust Chromium/Edge process launcher enforcing ephemeral profiles,
/// `127.0.0.1:0` CDP binding, `LOCAL_NO_PROXY` isolation, and exit-aware readiness.
pub struct BrowserProcessLauncher;

impl BrowserProcessLauncher {
    /// Builds the hardened Chromium command-line arguments for `user_data_dir`.
    pub fn build_launch_args(
        user_data_dir: &Path,
        headless: bool,
        extra_args: &[String],
    ) -> Vec<OsString> {
        let mut args = vec![
            OsString::from(format!("--user-data-dir={}", user_data_dir.display())),
            OsString::from("--remote-debugging-address=127.0.0.1"),
            OsString::from("--remote-debugging-port=0"),
            OsString::from("--no-first-run"),
            OsString::from("--no-default-browser-check"),
            OsString::from("--disable-background-networking"),
            OsString::from("--disable-sync"),
            OsString::from("--disable-extensions"),
            OsString::from("--disable-component-update"),
            OsString::from("--disable-default-apps"),
            OsString::from("--mute-audio"),
            OsString::from("--metrics-recording-only"),
        ];
        if headless {
            args.push(OsString::from("--headless=new"));
            args.push(OsString::from("--disable-gpu"));
        }
        for arg in extra_args {
            // Never allow callers to override `--user-data-dir` or bind CDP off loopback.
            let lower = arg.to_ascii_lowercase();
            if lower.starts_with("--user-data-dir")
                || lower.starts_with("--remote-debugging-address")
                || lower.starts_with("--remote-debugging-port")
            {
                continue;
            }
            args.push(OsString::from(arg));
        }
        args.push(OsString::from("about:blank"));
        args
    }

    /// Launches Chrome or Edge under a kill-on-close [`ContainedProcess`] Job
    /// Object and waits for exit-aware `/json/version` readiness.
    pub async fn launch(config: BrowserLaunchConfig) -> Result<LaunchedBrowser, BrowserPoolError> {
        let executable = match config.executable {
            Some(p) if verify_browser_exe(&p) => p,
            Some(_) => return Err(BrowserPoolError::BrowserBinaryNotFound),
            None => discover_chromium_binaries()
                .into_iter()
                .next()
                .map(|b| b.executable)
                .ok_or(BrowserPoolError::BrowserBinaryNotFound)?,
        };

        let user_data_dir = create_ephemeral_profile_dir(config.temp_parent_dir.as_deref())?;
        let args = Self::build_launch_args(&user_data_dir, config.headless, &config.extra_args);

        let mut cmd = ContainedCommand::new(&executable);
        cmd.args(&args)
            .env("NO_PROXY", LOCAL_NO_PROXY)
            .env("no_proxy", LOCAL_NO_PROXY)
            .capture_stderr(true);

        let mut process = match ContainedProcess::spawn(&cmd) {
            Ok(proc) => proc,
            Err(err) => {
                let _ = fs::remove_dir_all(&user_data_dir);
                return Err(BrowserPoolError::Process(err));
            }
        };

        let mut stderr_pipe = process.take_stderr();
        let mut stderr_buf = Vec::new();
        let deadline = Instant::now() + config.startup_timeout;

        let active_port_file = user_data_dir.join("DevToolsActivePort");
        let mut discovered_port: Option<u16> = None;

        while Instant::now() < deadline {
            if let Some(pipe) = stderr_pipe.as_mut() {
                let _ = process.drain_pipe_nonblocking(pipe, &mut stderr_buf);
                trim_tail_in_place(&mut stderr_buf, MAX_CRASH_LOG_TAIL_BYTES);
            }

            // Exit-aware check: fail immediately with crash log tail if Chromium died.
            if let Ok(Some(exit)) = process.try_wait() {
                if let Some(pipe) = stderr_pipe.as_mut() {
                    let _ = process.drain_pipe_nonblocking(pipe, &mut stderr_buf);
                }
                let tail = tail_utf8_lossy(&stderr_buf, MAX_CRASH_LOG_TAIL_BYTES);
                let _ = fs::remove_dir_all(&user_data_dir);
                return Err(BrowserPoolError::StartupCrashed {
                    exit_code: Some(exit.exit_code),
                    crash_log_tail: tail,
                });
            }

            if discovered_port.is_none()
                && let Ok(raw) = fs::read_to_string(&active_port_file)
                && let Some(port) = parse_devtools_active_port(&raw)
            {
                discovered_port = Some(port);
            }

            if let Some(port) = discovered_port
                && let Ok(version) = probe_cdp_json_version(port, Duration::from_millis(500)).await
            {
                return Ok(LaunchedBrowser {
                    process,
                    user_data_dir,
                    cdp_version: version,
                    executable,
                });
            }

            tokio::time::sleep(Duration::from_millis(40)).await;
        }

        let _ = process.terminate_tree();
        drop(process);
        let _ = fs::remove_dir_all(&user_data_dir);
        Err(BrowserPoolError::StartupTimeout(config.startup_timeout))
    }
}

/// Parses Chromium's `<user_data_dir>/DevToolsActivePort` first line (`<port>\n/devtools/...`).
pub fn parse_devtools_active_port(contents: &str) -> Option<u16> {
    let first = contents.lines().next()?.trim();
    let port: u16 = first.parse().ok()?;
    (port > 0).then_some(port)
}

/// Pure-Rust loopback HTTP/1.1 `GET /json/version` probe (zero external HTTP crate).
pub async fn probe_cdp_json_version(
    port: u16,
    timeout: Duration,
) -> Result<CdpVersionInfo, BrowserPoolError> {
    let fut = async move {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await?;
        let req = format!(
            "GET /json/version HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await?;
        stream.flush().await?;

        let mut declared_end = None;
        let mut buf = Vec::with_capacity(2048);
        let mut chunk = [0u8; 1024];
        loop {
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() > 64 * 1024 {
                return Err(BrowserPoolError::Io(std::io::ErrorKind::InvalidData.into()));
            }
            // Chromium's discovery endpoint may keep HTTP/1.1 open, even when
            // the client asked for close. Finish at the exact declared length.
            if let Some(end) = buf.windows(4).position(|s| s == b"\r\n\r\n") {
                let headers = std::str::from_utf8(&buf[..end])
                    .map_err(|_| std::io::ErrorKind::InvalidData)
                    .map_err(std::io::Error::from)?;
                let mut length = None;
                for line in headers.lines().skip(1) {
                    if let Some((key, val)) = line.split_once(':') {
                        if key.eq_ignore_ascii_case("transfer-encoding") {
                            return Err(BrowserPoolError::Io(
                                std::io::ErrorKind::InvalidData.into(),
                            ));
                        }
                        if key.eq_ignore_ascii_case("content-length") {
                            let n = val
                                .trim()
                                .parse::<usize>()
                                .ok()
                                .filter(|n| *n <= 64 * 1024)
                                .ok_or_else(|| {
                                    std::io::Error::from(std::io::ErrorKind::InvalidData)
                                })?;
                            if length.replace(n).is_some() {
                                return Err(BrowserPoolError::Io(
                                    std::io::ErrorKind::InvalidData.into(),
                                ));
                            }
                        }
                    }
                }
                if let Some(n) = length {
                    declared_end = Some(end + 4 + n);
                    if buf.len() > end + 4 + n {
                        return Err(BrowserPoolError::Io(std::io::ErrorKind::InvalidData.into()));
                    }
                    if buf.len() == end + 4 + n {
                        break;
                    }
                }
            }
        }

        if declared_end.is_some_and(|n| n != buf.len()) {
            return Err(BrowserPoolError::Io(
                std::io::ErrorKind::UnexpectedEof.into(),
            ));
        }
        parse_http_json_version(&buf, port)
    };

    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| BrowserPoolError::StartupTimeout(timeout))?
}

fn parse_http_json_version(raw: &[u8], port: u16) -> Result<CdpVersionInfo, BrowserPoolError> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            BrowserPoolError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "malformed HTTP response from CDP /json/version",
            ))
        })?;
    let headers = std::str::from_utf8(&raw[..header_end]).unwrap_or("");
    let status_line = headers.lines().next().unwrap_or("");
    let status_ok = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .is_some_and(|code| (200..300).contains(&code));
    if !status_ok {
        return Err(BrowserPoolError::Io(std::io::Error::other(format!(
            "non-2xx CDP /json/version status: {status_line}"
        ))));
    }

    let body = &raw[header_end + 4..];
    let val: Value = serde_json::from_slice(body).map_err(|e| {
        BrowserPoolError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    })?;
    let ws_url = val
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if ws_url.is_empty() {
        return Err(BrowserPoolError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "missing webSocketDebuggerUrl in /json/version",
        )));
    }
    Ok(CdpVersionInfo {
        port,
        browser: val
            .get("Browser")
            .and_then(Value::as_str)
            .unwrap_or("Chromium")
            .to_owned(),
        protocol_version: val
            .get("Protocol-Version")
            .and_then(Value::as_str)
            .unwrap_or("1.3")
            .to_owned(),
        web_socket_debugger_url: ws_url,
    })
}

fn create_ephemeral_profile_dir(parent: Option<&Path>) -> Result<PathBuf, std::io::Error> {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base = parent
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!(
        "skystrike-browser-{}-{seq}-{nanos:x}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn trim_tail_in_place(buf: &mut Vec<u8>, max_len: usize) {
    if buf.len() > max_len {
        let drop_n = buf.len() - max_len;
        buf.drain(..drop_n);
    }
}

fn tail_utf8_lossy(buf: &[u8], max_len: usize) -> String {
    let slice = if buf.len() > max_len {
        &buf[buf.len() - max_len..]
    } else {
        buf
    };
    String::from_utf8_lossy(slice).into_owned()
}

// ============================================================================
// Event-Driven CDP Download Tracker (SHA-256 Verified)
// ============================================================================

/// CDP `Browser.downloadWillBegin` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadWillBeginEvent {
    pub guid: String,
    pub url: String,
    pub suggested_filename: String,
}

/// CDP `Browser.downloadProgress` terminal/in-progress state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    InProgress,
    Completed,
    Canceled,
    Failed,
}

/// CDP `Browser.downloadProgress` event payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadProgressEvent {
    pub guid: String,
    pub state: DownloadState,
    pub received_bytes: u64,
    pub total_bytes: u64,
    pub file_path: Option<PathBuf>,
}

/// Serializable download status record (contains zero internal task handles).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadRecord {
    pub guid: String,
    pub url: String,
    pub suggested_filename: String,
    pub state: DownloadState,
    pub received_bytes: u64,
    pub total_bytes: u64,
    pub file_path: Option<PathBuf>,
    pub sha256: Option<String>,
    pub error: Option<String>,
}

/// Event-driven CDP download bridge enforcing `same_origin`, [`SafePath`]
/// filenames, partial-extension exclusion (`.crdownload`/`.part`/`.tmp`), byte
/// ceiling, and FIPS 180-4 SHA-256 verification on completion.
#[derive(Debug, Default)]
pub struct DownloadTracker {
    records: BTreeMap<String, DownloadRecord>,
    max_download_bytes: u64,
}

impl DownloadTracker {
    pub fn new(max_download_bytes: u64) -> Self {
        Self {
            records: BTreeMap::new(),
            max_download_bytes,
        }
    }

    /// Handles `Browser.downloadWillBegin`, enforcing same-origin and [`SafePath`] filename validation.
    pub fn on_download_will_begin(
        &mut self,
        event: DownloadWillBeginEvent,
        allowed_origin: &str,
    ) -> Result<(), BrowserPoolError> {
        if !same_origin(&event.url, allowed_origin) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked,
            });
        }
        // Validate suggested filename as a single safe path component (no slashes or NTFS names).
        if event.suggested_filename.contains('/')
            || event.suggested_filename.contains('\\')
            || SafePath::parse(&event.suggested_filename).is_err()
        {
            return Err(BrowserPoolError::DownloadInvalid {
                guid: event.guid,
                reason: "unsafe suggested download filename".into(),
            });
        }
        let rec = DownloadRecord {
            guid: event.guid.clone(),
            url: event.url,
            suggested_filename: event.suggested_filename,
            state: DownloadState::InProgress,
            received_bytes: 0,
            total_bytes: 0,
            file_path: None,
            sha256: None,
            error: None,
        };
        self.records.insert(event.guid, rec);
        Ok(())
    }

    /// Handles `Browser.downloadProgress`, verifying completed files on disk with
    /// SHA-256 and rejecting temporary partial suffixes (`.crdownload`, `.part`, `.tmp`).
    pub fn on_download_progress(
        &mut self,
        event: DownloadProgressEvent,
    ) -> Result<DownloadRecord, BrowserPoolError> {
        let Some(rec) = self.records.get_mut(&event.guid) else {
            return Err(BrowserPoolError::DownloadInvalid {
                guid: event.guid,
                reason: "unknown download guid".into(),
            });
        };

        rec.received_bytes = event.received_bytes;
        rec.total_bytes = event.total_bytes;

        match event.state {
            DownloadState::InProgress => {
                rec.state = DownloadState::InProgress;
            }
            DownloadState::Canceled => {
                rec.state = DownloadState::Canceled;
                rec.error = Some("download canceled".into());
            }
            DownloadState::Failed => {
                rec.state = DownloadState::Failed;
                rec.error = Some("download failed".into());
            }
            DownloadState::Completed => {
                let Some(path) = event.file_path else {
                    rec.state = DownloadState::Failed;
                    rec.error = Some("missing completed download file path".into());
                    return Err(BrowserPoolError::DownloadInvalid {
                        guid: event.guid,
                        reason: "completed download missing file_path".into(),
                    });
                };
                if is_partial_download_path(&path) {
                    rec.state = DownloadState::Failed;
                    rec.error = Some("partial download file cannot be reported completed".into());
                    return Err(BrowserPoolError::DownloadInvalid {
                        guid: event.guid,
                        reason: "partial download extension rejected".into(),
                    });
                }
                let meta =
                    fs::symlink_metadata(&path).map_err(|e| BrowserPoolError::DownloadInvalid {
                        guid: event.guid.clone(),
                        reason: format!("cannot stat downloaded file: {e}"),
                    })?;
                if !meta.is_file() || is_symlink_or_reparse(&meta) {
                    rec.state = DownloadState::Failed;
                    rec.error = Some("downloaded target is not a regular file".into());
                    return Err(BrowserPoolError::DownloadInvalid {
                        guid: event.guid,
                        reason: "downloaded target is a symlink, reparse point, or directory"
                            .into(),
                    });
                }
                if meta.len() > self.max_download_bytes {
                    rec.state = DownloadState::Failed;
                    rec.error = Some("downloaded file exceeded byte ceiling".into());
                    return Err(BrowserPoolError::DownloadInvalid {
                        guid: event.guid,
                        reason: format!(
                            "file size {} exceeds limit {}",
                            meta.len(),
                            self.max_download_bytes
                        ),
                    });
                }
                let (len, digest) = skystrike_core::transfer::hash_copy(
                    &path,
                    self.max_download_bytes,
                    std::io::sink(),
                )?;
                rec.state = DownloadState::Completed;
                rec.received_bytes = len;
                rec.total_bytes = len;
                rec.file_path = Some(path);
                rec.sha256 = Some(digest);
                rec.error = None;
            }
        }

        Ok(rec.clone())
    }

    pub fn get(&self, guid: &str) -> Option<&DownloadRecord> {
        self.records.get(guid)
    }

    pub fn list(&self) -> Vec<DownloadRecord> {
        self.records.values().cloned().collect()
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

fn is_partial_download_path(path: &Path) -> bool {
    let lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    lower.ends_with(".crdownload") || lower.ends_with(".part") || lower.ends_with(".tmp")
}

// ============================================================================
// Multi-Tab Session & Extended CDP Actions
// ============================================================================

/// Unique browser session identifier inside [`BrowserSessionPool`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

/// Unique tab identifier (`targetId`) inside a [`BrowserSession`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TabId(pub String);

/// One `<option>` entry returned by non-mutating `ListSelectOptions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectOptionEntry {
    pub index: usize,
    pub label: String,
    pub value: String,
    pub selected: bool,
    pub disabled: bool,
}

/// Active tab state tracked inside a session's `BTreeMap<TabId, ActiveTab>`.
pub struct ActiveTab {
    pub id: TabId,
    pub origin: String,
    pub current_url: String,
    pub title: String,
    pub policy: WebPreferencesPolicy,
    pub cdp: Arc<dyn CdpClient>,
    pub created_epoch_ms: u64,
}

/// Read-only serializable summary of an [`ActiveTab`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TabSummary {
    pub tab_id: TabId,
    pub origin: String,
    pub current_url: String,
    pub title: String,
    pub is_active: bool,
}

/// Extended CDP actions executable on a [`BrowserSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PoolBrowserAction {
    Navigate {
        url: String,
    },
    CreateTab {
        url: String,
    },
    SwitchTab {
        tab_id: TabId,
    },
    CloseTab {
        tab_id: TabId,
    },
    Scroll {
        dx: i32,
        dy: i32,
    },
    ScrollToText {
        text: String,
    },
    GoBack,
    Refresh {
        ignore_cache: bool,
    },
    ListSelectOptions {
        name: String,
        scope: Option<String>,
    },
    /// Semantic named-control actions resolved via `os_browser_cdp::LOCATE_CONTROL_SCRIPT`.
    ClickNamed {
        name: String,
        scope: Option<String>,
    },
    TypeNamed {
        name: String,
        text: String,
        scope: Option<String>,
    },
    SelectNamed {
        name: String,
        option: String,
        scope: Option<String>,
    },
    /// Indexed element action (triggers batch short-circuit on pre-dispatch rejection).
    ClickIndex {
        index: u32,
    },
    InputIndex {
        index: u32,
        text: String,
    },
    SelectOptionIndex {
        index: u32,
        option_index: String,
    },
    CopyElementText {
        index: u32,
    },
    PasteElementText {
        index: u32,
    },
}

impl PoolBrowserAction {
    /// Returns `true` for indexed DOM actions whose pre-dispatch rejection
    /// invalidates downstream batch actions proposed in the same model turn.
    #[inline]
    pub const fn is_indexed_action(&self) -> bool {
        matches!(
            self,
            Self::ClickIndex { .. }
                | Self::InputIndex { .. }
                | Self::SelectOptionIndex { .. }
                | Self::CopyElementText { .. }
                | Self::PasteElementText { .. }
        )
    }
}

/// Outcome returned by [`BrowserSession::execute_action`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolActionResult {
    pub ok: bool,
    pub active_tab_id: Option<TabId>,
    pub output: Value,
    pub rejection: Option<RejectionReason>,
}

/// Asynchronous factory creating per-tab [`CdpClient`] transports for a [`BrowserSession`].
pub trait TabCdpFactory: Send + Sync {
    fn open_tab_cdp(
        &self,
        target_id: &str,
    ) -> BoxFuture<'_, Result<Arc<dyn CdpClient>, BrowserError>>;
}

/// A single isolated same-origin multi-tab browser session.
pub struct BrowserSession {
    id: SessionId,
    allowed_origin: String,
    policy: WebPreferencesPolicy,
    max_tabs: usize,
    browser_cdp: Arc<dyn CdpClient>,
    tab_factory: Arc<dyn TabCdpFactory>,
    tabs: BTreeMap<TabId, ActiveTab>,
    active_tab_id: Option<TabId>,
    downloads: DownloadTracker,
    launched_process: Option<LaunchedBrowser>,
    next_fallback_tab: AtomicU64,
}

impl BrowserSession {
    /// Creates a new same-origin multi-tab session locked to `initial_url`'s canonical HTTPS origin.
    pub fn new(
        id: SessionId,
        initial_url: &str,
        browser_cdp: Arc<dyn CdpClient>,
        tab_factory: Arc<dyn TabCdpFactory>,
        max_tabs: usize,
    ) -> Result<Self, BrowserPoolError> {
        let canonical = browser_url(initial_url).ok_or(BrowserPoolError::Rejected {
            reason: RejectionReason::InvalidUrl,
        })?;
        let origin = url_origin(&canonical).ok_or(BrowserPoolError::Rejected {
            reason: RejectionReason::InvalidUrl,
        })?;
        let policy = WebPreferencesPolicy::hardened();
        if !policy.is_hardened() {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        Ok(Self {
            id,
            allowed_origin: origin,
            policy,
            max_tabs: max_tabs.max(1),
            browser_cdp,
            tab_factory,
            tabs: BTreeMap::new(),
            active_tab_id: None,
            downloads: DownloadTracker::new(DEFAULT_MAX_DOWNLOAD_BYTES),
            launched_process: None,
            next_fallback_tab: AtomicU64::new(1),
        })
    }

    /// Attaches a [`LaunchedBrowser`] Job Object so shutting down or evicting
    /// this session terminates the underlying Chromium process tree.
    pub fn attach_launched_browser(&mut self, browser: LaunchedBrowser) {
        self.launched_process = Some(browser);
    }

    #[inline]
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    #[inline]
    pub fn allowed_origin(&self) -> &str {
        &self.allowed_origin
    }

    #[inline]
    pub fn active_tab_id(&self) -> Option<&TabId> {
        self.active_tab_id.as_ref()
    }

    #[inline]
    pub fn tab_count(&self) -> usize {
        self.tabs.len()
    }

    /// Returns serializable summaries of all open tabs in deterministic `TabId` order.
    pub fn list_tabs(&self) -> Vec<TabSummary> {
        self.tabs
            .values()
            .map(|t| TabSummary {
                tab_id: t.id.clone(),
                origin: t.origin.clone(),
                current_url: t.current_url.clone(),
                title: t.title.clone(),
                is_active: self.active_tab_id.as_ref() == Some(&t.id),
            })
            .collect()
    }

    /// Enforces `https://` canonicalization + strict `same_origin` guard.
    pub fn validate_same_origin_url(&self, raw_url: &str) -> Result<String, BrowserPoolError> {
        let canonical = browser_url(raw_url).ok_or(BrowserPoolError::Rejected {
            reason: RejectionReason::InvalidUrl,
        })?;
        if !same_origin(&canonical, &self.allowed_origin) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked,
            });
        }
        Ok(canonical)
    }

    /// Creates a new tab constrained to `self.allowed_origin`, registers it in
    /// `BTreeMap<TabId, ActiveTab>`, and switches focus to it.
    pub async fn create_tab(&mut self, raw_url: &str) -> Result<TabId, BrowserPoolError> {
        let canonical = self.validate_same_origin_url(raw_url)?;
        if self.tabs.len() >= self.max_tabs {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }

        let reply = self
            .browser_cdp
            .send_command("Target.createTarget", json!({ "url": canonical }))
            .await?;

        let target_id = reply
            .get("targetId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                let seq = self.next_fallback_tab.fetch_add(1, Ordering::Relaxed);
                format!("tab-{}-{seq}", self.id.0)
            });

        let tab_cdp = self.tab_factory.open_tab_cdp(&target_id).await?;
        let tab_id = TabId(target_id);
        let tab = ActiveTab {
            id: tab_id.clone(),
            origin: self.allowed_origin.clone(),
            current_url: canonical,
            title: String::new(),
            policy: self.policy.clone(),
            cdp: tab_cdp,
            created_epoch_ms: now_epoch_ms(),
        };
        self.tabs.insert(tab_id.clone(), tab);
        self.active_tab_id = Some(tab_id.clone());
        Ok(tab_id)
    }

    /// Switches active focus to an existing tab in `self.tabs`.
    pub async fn switch_tab(&mut self, tab_id: &TabId) -> Result<(), BrowserPoolError> {
        let Some(tab) = self.tabs.get(tab_id) else {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::TabNotFound,
            });
        };
        let _ = self
            .browser_cdp
            .send_command("Target.activateTarget", json!({ "targetId": tab_id.0 }))
            .await?;
        let _ = tab.cdp.send_command("Page.bringToFront", json!({})).await;
        self.active_tab_id = Some(tab_id.clone());
        Ok(())
    }

    /// Closes a specific tab via CDP `Target.closeTarget` and removes it from `self.tabs`.
    pub async fn close_tab(&mut self, tab_id: &TabId) -> Result<(), BrowserPoolError> {
        if !self.tabs.contains_key(tab_id) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::TabNotFound,
            });
        }
        let _ = self
            .browser_cdp
            .send_command("Target.closeTarget", json!({ "targetId": tab_id.0 }))
            .await;
        if let Some(removed) = self.tabs.remove(tab_id)
            && removed.cdp.is_attached()
        {
            removed.cdp.detach();
        }
        if self.active_tab_id.as_ref() == Some(tab_id) {
            self.active_tab_id = self.tabs.keys().next().cloned();
        }
        Ok(())
    }

    /// Navigates the active tab to a validated same-origin HTTPS URL.
    pub async fn navigate(&mut self, raw_url: &str) -> Result<(), BrowserPoolError> {
        let canonical = self.validate_same_origin_url(raw_url)?;
        let tab = self.active_tab_mut()?;
        tab.cdp
            .send_command("Page.navigate", json!({ "url": canonical }))
            .await?;
        tab.current_url = canonical;
        Ok(())
    }

    /// Scrolls the active tab viewport by `(dx, dy)` CSS pixels inside an isolated world.
    pub async fn scroll(&self, dx: i32, dy: i32) -> Result<Value, BrowserPoolError> {
        let tab = self.active_tab()?;
        let val = self
            .eval_isolated(
                tab,
                SCROLL_BY_SCRIPT,
                vec![json!(dx), json!(dy), json!(tab.origin)],
            )
            .await?;
        if let Some(rej) = parse_rejection_field(&val) {
            return Err(BrowserPoolError::Rejected { reason: rej });
        }
        Ok(val)
    }

    /// Scrolls the active tab to the first visible element containing `text`.
    pub async fn scroll_to_text(&self, text: &str) -> Result<Value, BrowserPoolError> {
        if text.trim().is_empty() || text.contains('\0') {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::ElementNotFound,
            });
        }
        let tab = self.active_tab()?;
        let val = self
            .eval_isolated(
                tab,
                SCROLL_TO_TEXT_SCRIPT,
                vec![json!(text), json!(tab.origin)],
            )
            .await?;
        if let Some(rej) = parse_rejection_field(&val) {
            return Err(BrowserPoolError::Rejected { reason: rej });
        }
        if val.get("found").and_then(Value::as_bool) != Some(true) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::ElementNotFound,
            });
        }
        Ok(val)
    }

    /// Navigates back one history entry after verifying the previous entry stays `same_origin`.
    pub async fn go_back(&mut self) -> Result<String, BrowserPoolError> {
        let allowed_origin = self.allowed_origin.clone();
        let tab = self.active_tab_mut()?;
        let hist = tab
            .cdp
            .send_command("Page.getNavigationHistory", json!({}))
            .await?;
        let current_idx = hist
            .get("currentIndex")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let entries = hist
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        if current_idx == 0 || current_idx >= entries.len() {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        let prev = &entries[current_idx - 1];
        let prev_id = prev
            .get("id")
            .and_then(Value::as_i64)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        let prev_url = prev
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        if !same_origin(prev_url, &allowed_origin) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked,
            });
        }
        tab.cdp
            .send_command("Page.navigateToHistoryEntry", json!({ "entryId": prev_id }))
            .await?;
        tab.current_url = prev_url.to_owned();
        Ok(tab.current_url.clone())
    }

    /// Reloads the active tab via CDP `Page.reload`.
    pub async fn refresh(&self, ignore_cache: bool) -> Result<(), BrowserPoolError> {
        let tab = self.active_tab()?;
        tab.cdp
            .send_command("Page.reload", json!({ "ignoreCache": ignore_cache }))
            .await?;
        Ok(())
    }

    /// Lists options of a native `<select>` control (`<= 500`) without focusing
    /// or mutating page state.
    pub async fn list_select_options(
        &self,
        name: &str,
        scope: Option<&str>,
    ) -> Result<Vec<SelectOptionEntry>, BrowserPoolError> {
        if clean_name(name).is_none() {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        if let Some(s) = scope
            && clean_name(s).is_none()
        {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        let tab = self.active_tab()?;
        let val = self
            .eval_isolated(
                tab,
                LIST_SELECT_OPTIONS_SCRIPT,
                vec![
                    json!(name),
                    json!(tab.origin),
                    scope.map_or(Value::Null, |s| json!(s)),
                    json!(MAX_SELECT_OPTIONS),
                ],
            )
            .await?;
        if let Some(rej) = parse_rejection_field(&val) {
            return Err(BrowserPoolError::Rejected { reason: rej });
        }
        if val.get("type").and_then(Value::as_str) != Some("select")
            || val.get("source").and_then(Value::as_str) != Some("target")
        {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::ElementNotFound,
            });
        }
        let raw_opts =
            val.get("options")
                .and_then(Value::as_array)
                .ok_or(BrowserPoolError::Rejected {
                    reason: RejectionReason::ElementNotFound,
                })?;
        if raw_opts.len() > MAX_SELECT_OPTIONS {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }

        let mut options = Vec::with_capacity(raw_opts.len());
        for (pos, item) in raw_opts.iter().enumerate() {
            let entry: SelectOptionEntry =
                serde_json::from_value(item.clone()).map_err(|_| BrowserPoolError::Rejected {
                    reason: RejectionReason::ElementNotFound,
                })?;
            if entry.index != pos {
                return Err(BrowserPoolError::Rejected {
                    reason: RejectionReason::PolicyBlocked,
                });
            }
            options.push(entry);
        }
        Ok(options)
    }

    /// Dispatches an indexed DOM action (`click_index`, `input_index`, `select_option_index`,
    /// `copy_element_text`, `paste_element_text`) and surfaces definite pre-dispatch
    /// rejections without leaking DOM internals.
    pub async fn execute_action(
        &mut self,
        action: PoolBrowserAction,
    ) -> Result<PoolActionResult, BrowserPoolError> {
        match action {
            PoolBrowserAction::Navigate { url } => {
                self.navigate(&url).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "navigated": true }),
                    rejection: None,
                })
            }
            PoolBrowserAction::CreateTab { url } => {
                let id = self.create_tab(&url).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: Some(id.clone()),
                    output: json!({ "tab_id": id }),
                    rejection: None,
                })
            }
            PoolBrowserAction::SwitchTab { tab_id } => {
                self.switch_tab(&tab_id).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "switched": true }),
                    rejection: None,
                })
            }
            PoolBrowserAction::CloseTab { tab_id } => {
                self.close_tab(&tab_id).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "closed": true }),
                    rejection: None,
                })
            }
            PoolBrowserAction::Scroll { dx, dy } => {
                let out = self.scroll(dx, dy).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: out,
                    rejection: None,
                })
            }
            PoolBrowserAction::ScrollToText { text } => {
                let out = self.scroll_to_text(&text).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: out,
                    rejection: None,
                })
            }
            PoolBrowserAction::GoBack => {
                let _ = self.go_back().await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "went_back": true }),
                    rejection: None,
                })
            }
            PoolBrowserAction::Refresh { ignore_cache } => {
                self.refresh(ignore_cache).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "refreshed": true }),
                    rejection: None,
                })
            }
            PoolBrowserAction::ListSelectOptions { name, scope } => {
                let opts = self.list_select_options(&name, scope.as_deref()).await?;
                Ok(PoolActionResult {
                    ok: true,
                    active_tab_id: self.active_tab_id.clone(),
                    output: json!({ "options": opts }),
                    rejection: None,
                })
            }
            PoolBrowserAction::ClickNamed { name, scope } => {
                self.dispatch_named_isolated("click", &name, scope.as_deref(), None)
                    .await
            }
            PoolBrowserAction::TypeNamed { name, text, scope } => {
                self.dispatch_named_isolated("type", &name, scope.as_deref(), Some(&text))
                    .await
            }
            PoolBrowserAction::SelectNamed {
                name,
                option,
                scope,
            } => {
                self.dispatch_named_isolated("select", &name, scope.as_deref(), Some(&option))
                    .await
            }
            PoolBrowserAction::ClickIndex { index } => {
                self.dispatch_indexed_isolated("click_index", index, None, None)
                    .await
            }
            PoolBrowserAction::InputIndex { index, text } => {
                self.dispatch_indexed_isolated("input_index", index, Some(&text), None)
                    .await
            }
            PoolBrowserAction::SelectOptionIndex {
                index,
                option_index,
            } => {
                // Reject non-ASCII-decimal option indices BEFORE touching the DOM
                // so ARIA comboboxes are never clicked/opened on malformed labels.
                if option_index.is_empty()
                    || !option_index.is_ascii()
                    || !option_index.bytes().all(|b| b.is_ascii_digit())
                {
                    return Err(BrowserPoolError::Rejected {
                        reason: RejectionReason::InvalidOptionIndex,
                    });
                }
                self.dispatch_indexed_isolated(
                    "select_option_index",
                    index,
                    None,
                    Some(&option_index),
                )
                .await
            }
            PoolBrowserAction::CopyElementText { index } => {
                self.dispatch_indexed_isolated("copy_element_text", index, None, None)
                    .await
            }
            PoolBrowserAction::PasteElementText { index } => {
                self.dispatch_indexed_isolated("paste_element_text", index, None, None)
                    .await
            }
        }
    }

    /// Feeds a CDP `Browser.downloadWillBegin` event into this session's download tracker.
    pub fn on_download_will_begin(
        &mut self,
        event: DownloadWillBeginEvent,
    ) -> Result<(), BrowserPoolError> {
        self.downloads
            .on_download_will_begin(event, &self.allowed_origin)
    }

    /// Feeds a CDP `Browser.downloadProgress` event into this session's download tracker.
    pub fn on_download_progress(
        &mut self,
        event: DownloadProgressEvent,
    ) -> Result<DownloadRecord, BrowserPoolError> {
        self.downloads.on_download_progress(event)
    }

    pub fn download_status(&self, guid: &str) -> Option<&DownloadRecord> {
        self.downloads.get(guid)
    }

    pub fn list_downloads(&self) -> Vec<DownloadRecord> {
        self.downloads.list()
    }

    /// Shuts down all open tabs and terminates any attached [`LaunchedBrowser`] Job Object.
    pub async fn shutdown(&mut self) {
        let tab_ids: Vec<TabId> = self.tabs.keys().cloned().collect();
        for tab_id in tab_ids {
            let _ = self.close_tab(&tab_id).await;
        }
        if let Some(browser) = self.launched_process.take() {
            browser.terminate();
            drop(browser);
        }
        if self.browser_cdp.is_attached() {
            self.browser_cdp.detach();
        }
    }

    fn active_tab(&self) -> Result<&ActiveTab, BrowserPoolError> {
        let Some(id) = self.active_tab_id.as_ref() else {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::TabNotFound,
            });
        };
        self.tabs.get(id).ok_or(BrowserPoolError::Rejected {
            reason: RejectionReason::TabNotFound,
        })
    }

    fn active_tab_mut(&mut self) -> Result<&mut ActiveTab, BrowserPoolError> {
        let Some(id) = self.active_tab_id.as_ref() else {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::TabNotFound,
            });
        };
        self.tabs.get_mut(id).ok_or(BrowserPoolError::Rejected {
            reason: RejectionReason::TabNotFound,
        })
    }

    async fn dispatch_indexed_isolated(
        &self,
        kind: &'static str,
        index: u32,
        text: Option<&str>,
        option_index: Option<&str>,
    ) -> Result<PoolActionResult, BrowserPoolError> {
        let tab = self.active_tab()?;
        let reply = self
            .eval_isolated(
                tab,
                INDEXED_DOM_ACTION_SCRIPT,
                vec![
                    json!(kind),
                    json!(index),
                    json!(tab.origin),
                    text.map_or(Value::Null, |t| json!(t)),
                    option_index.map_or(Value::Null, |o| json!(o)),
                ],
            )
            .await?;
        if let Some(rej) = parse_rejection_field(&reply) {
            return Err(BrowserPoolError::Rejected { reason: rej });
        }
        Ok(PoolActionResult {
            ok: true,
            active_tab_id: self.active_tab_id.clone(),
            output: reply,
            rejection: None,
        })
    }

    async fn dispatch_named_isolated(
        &self,
        action: &'static str,
        name: &str,
        scope: Option<&str>,
        text: Option<&str>,
    ) -> Result<PoolActionResult, BrowserPoolError> {
        if clean_name(name).is_none() {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        if let Some(s) = scope
            && clean_name(s).is_none()
        {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::PolicyBlocked,
            });
        }
        let tab = self.active_tab()?;
        let frame_tree = tab.cdp.send_command("Page.getFrameTree", json!({})).await?;
        let frame_id = frame_tree
            .pointer("/frameTree/frame/id")
            .and_then(Value::as_str)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        let world = tab
            .cdp
            .send_command(
                "Page.createIsolatedWorld",
                json!({
                    "frameId": frame_id,
                    "worldName": "SkyStrike controls",
                }),
            )
            .await?;
        let ctx_id = world
            .get("executionContextId")
            .cloned()
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;

        let choice = if action == "select" { text } else { None };
        let locate_resp = tab
            .cdp
            .send_command(
                "Runtime.callFunctionOn",
                json!({
                    "executionContextId": ctx_id,
                    "functionDeclaration": LOCATE_CONTROL_SCRIPT,
                    "arguments": [
                        { "value": action },
                        { "value": name },
                        { "value": tab.origin },
                        { "value": scope },
                        { "value": choice },
                    ],
                }),
            )
            .await?;
        if locate_resp
            .get("exceptionDetails")
            .is_some_and(|v| !v.is_null())
        {
            return Err(BrowserPoolError::Browser(BrowserError::new(
                BrowserErrorCode::Changed,
            )));
        }
        let obj_id = locate_resp
            .pointer("/result/objectId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(BrowserPoolError::Rejected {
                reason: RejectionReason::ElementNotFound,
            })?
            .to_owned();

        let until_ms = now_epoch_ms().saturating_add(15_000);
        let commit_res = tab
            .cdp
            .send_command(
                "Runtime.callFunctionOn",
                json!({
                    "objectId": obj_id,
                    "functionDeclaration": "async function (words, until) { try { const info = await this.ready(); if (!info) return { rejection: 'element_not_found' }; const ok = await this.commit(words, until); if (ok === true) return { ok: true, control: info }; return { rejection: 'element_not_found' }; } finally { this.release(); } }",
                    "arguments": [
                        { "value": text },
                        { "value": until_ms },
                    ],
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
            )
            .await;
        // Always release the Chromium remote object handle even if commit errored.
        let _ = tab
            .cdp
            .send_command("Runtime.releaseObject", json!({ "objectId": obj_id }))
            .await;
        let commit_resp = commit_res?;
        if commit_resp
            .get("exceptionDetails")
            .is_some_and(|v| !v.is_null())
        {
            return Err(BrowserPoolError::Browser(BrowserError::new(
                BrowserErrorCode::Changed,
            )));
        }
        let value = commit_resp
            .pointer("/result/value")
            .cloned()
            .unwrap_or(Value::Null);
        if let Some(rej) = parse_rejection_field(&value) {
            return Err(BrowserPoolError::Rejected { reason: rej });
        }
        if value.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::ElementNotFound,
            });
        }
        Ok(PoolActionResult {
            ok: true,
            active_tab_id: self.active_tab_id.clone(),
            output: value,
            rejection: None,
        })
    }

    /// Semantic read, including rendered controls above and below the viewport.
    /// The isolated world and pinned origin are checked again on each observation.
    pub async fn outline(&self, query: &str) -> Result<Vec<Value>, BrowserPoolError> {
        self.read_outline(query, Value::Null).await
    }
    /// Wait inside the original isolated world. Navigation destroys the world,
    /// and a fresh read must re-check the origin. Never retry an effect.
    pub async fn initial_outline(&self) -> Result<Vec<Value>, BrowserPoolError> {
        self.read_outline("", json!({"mode":"any","ms":730})).await
    }
    pub async fn changed_outline(&self, before: &[Value]) -> Result<Vec<Value>, BrowserPoolError> {
        self.read_outline("", json!({"mode":"change","ms":230,"previous":before}))
            .await
    }
    /// Only exact, visible, re-filtered labels count. Timed-out or hidden labels
    /// must never authorize following steps, even if the page contains them.
    pub async fn wait_for_label(&self, label: &str) -> Result<Vec<Value>, BrowserPoolError> {
        let query = label.trim();
        let invalid = || BrowserError::new(BrowserErrorCode::Changed);
        if query.is_empty()
            || query.chars().count() > 128
            || query.chars().any(char::is_control)
            || skystrike_core::memory_store::contains_sensitive_memory(query)
        {
            return Err(invalid().into());
        }
        let rows = tokio::time::timeout(
            Duration::from_millis(2300),
            self.read_outline(query, json!({"mode":"label","ms":1800})),
        )
        .await
        .map_err(|_| invalid())??;
        if !rows.iter().any(|r| {
            r[2] == "visible"
                && r[1]
                    .as_str()
                    .is_some_and(|s| s.to_lowercase() == query.to_lowercase())
        }) {
            return Err(invalid().into());
        }
        Ok(rows)
    }
    async fn read_outline(&self, query: &str, wait: Value) -> Result<Vec<Value>, BrowserPoolError> {
        let tab = self.active_tab()?;
        let raw = self
            .eval_isolated(
                tab,
                include_str!("outline.js"),
                vec![
                    json!(tab.origin),
                    json!(query.chars().take(128).collect::<String>()),
                    wait,
                ],
            )
            .await?;
        let rows = raw
            .as_array()
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        let mut seen = std::collections::HashSet::new();
        let mut left = 2200usize;
        let mut out = Vec::new();
        for row in rows.iter().take(32) {
            let Some(label) = row["label"].as_str() else {
                continue;
            };
            if label.len() > left
                || !seen.insert(label)
                || label.chars().any(char::is_control)
                || skystrike_core::memory_store::contains_sensitive_memory(label)
            {
                continue;
            }
            left -= label.len();
            out.push(json!([row["role"], label, row["where"], row["screens"]]));
            if out.len() >= 18 {
                break;
            }
        }
        Ok(out)
    }

    async fn eval_isolated(
        &self,
        tab: &ActiveTab,
        function_declaration: &'static str,
        args: Vec<Value>,
    ) -> Result<Value, BrowserPoolError> {
        let frame_tree = tab.cdp.send_command("Page.getFrameTree", json!({})).await?;
        let frame_id = frame_tree
            .pointer("/frameTree/frame/id")
            .and_then(Value::as_str)
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        let world = tab
            .cdp
            .send_command(
                "Page.createIsolatedWorld",
                json!({
                    "frameId": frame_id,
                    "worldName": "SkyStrike controls",
                }),
            )
            .await?;
        let ctx_id = world
            .get("executionContextId")
            .cloned()
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Changed))?;
        let arguments: Vec<Value> = args.into_iter().map(|v| json!({ "value": v })).collect();
        let mut resp = tab
            .cdp
            .send_command(
                "Runtime.callFunctionOn",
                json!({
                    "executionContextId": ctx_id,
                    "functionDeclaration": function_declaration,
                    "arguments": arguments,
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
            )
            .await?;
        if resp.get("exceptionDetails").is_some_and(|v| !v.is_null()) {
            return Err(BrowserPoolError::Browser(BrowserError::new(
                BrowserErrorCode::Changed,
            )));
        }
        Ok(resp
            .pointer_mut("/result/value")
            .map(Value::take)
            .unwrap_or(Value::Null))
    }
}

fn parse_rejection_field(val: &Value) -> Option<RejectionReason> {
    match val.get("rejection").and_then(Value::as_str)? {
        "element_not_found" => Some(RejectionReason::ElementNotFound),
        "no_copyable_text" => Some(RejectionReason::NoCopyableText),
        "invalid_option_index" => Some(RejectionReason::InvalidOptionIndex),
        "cross_origin_blocked" => Some(RejectionReason::CrossOriginBlocked),
        "invalid_url" => Some(RejectionReason::InvalidUrl),
        "policy_blocked" => Some(RejectionReason::PolicyBlocked),
        "session_not_found" => Some(RejectionReason::SessionNotFound),
        "tab_not_found" => Some(RejectionReason::TabNotFound),
        _ => None,
    }
}

// ============================================================================
// Pre-Dispatch Batch Short-Circuit (`BrowserBatchTurn`)
// ============================================================================

/// Outcome for one step inside a [`BrowserBatchTurn`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BatchStepOutcome {
    Executed(PoolActionResult),
    RejectedPreDispatch {
        reason: RejectionReason,
        guidance: &'static str,
    },
    /// Short-circuited BEFORE dispatch because an earlier indexed browser
    /// action in the same model turn was rejected.
    AbortedByPriorRejection {
        prior_reason: RejectionReason,
        guidance: &'static str,
    },
    Failed {
        message: String,
    },
}

/// Per-turn batch executor enforcing NOCA's `browser_batch_aborted` pre-dispatch
/// short-circuit invariant: once an indexed action fails with a definite
/// pre-dispatch rejection (`element_not_found`, `no_copyable_text`,
/// `invalid_option_index`), all remaining actions in the turn abort immediately
/// without touching CDP.
#[derive(Debug, Default, Clone)]
pub struct BrowserBatchTurn {
    browser_batch_aborted: bool,
    abort_reason: Option<RejectionReason>,
}

impl BrowserBatchTurn {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub const fn is_aborted(&self) -> bool {
        self.browser_batch_aborted
    }

    #[inline]
    pub const fn abort_reason(&self) -> Option<RejectionReason> {
        self.abort_reason
    }

    /// Resets per-turn short-circuit state for a fresh model turn.
    pub fn reset(&mut self) {
        self.browser_batch_aborted = false;
        self.abort_reason = None;
    }

    /// Executes a batch of browser actions sequentially on `session`, short-circuiting
    /// all subsequent steps BEFORE dispatch upon any pre-dispatch indexed rejection.
    pub async fn execute_batch(
        &mut self,
        session: &mut BrowserSession,
        actions: Vec<PoolBrowserAction>,
    ) -> Vec<BatchStepOutcome> {
        let mut results = Vec::with_capacity(actions.len());
        for action in actions {
            if self.browser_batch_aborted {
                let prior = self
                    .abort_reason
                    .unwrap_or(RejectionReason::ElementNotFound);
                results.push(BatchStepOutcome::AbortedByPriorRejection {
                    prior_reason: prior,
                    guidance: "Not executed because an earlier browser action was rejected. Refresh state before continuing.",
                });
                continue;
            }

            let is_indexed = action.is_indexed_action();
            match session.execute_action(action).await {
                Ok(res) => results.push(BatchStepOutcome::Executed(res)),
                Err(BrowserPoolError::Rejected { reason }) => {
                    if is_indexed && reason.triggers_batch_short_circuit() {
                        self.browser_batch_aborted = true;
                        self.abort_reason = Some(reason);
                    }
                    results.push(BatchStepOutcome::RejectedPreDispatch {
                        reason,
                        guidance: reason.fixed_guidance(),
                    });
                }
                Err(err) => {
                    results.push(BatchStepOutcome::Failed {
                        message: err.to_string(),
                    });
                }
            }
        }
        results
    }
}

// ============================================================================
// Bounded LRU `BrowserSessionPool`
// ============================================================================

struct PoolSlot {
    session: Arc<AsyncMutex<BrowserSession>>,
    last_used_seq: u64,
}

/// Bounded LRU pool of isolated multi-tab [`BrowserSession`]s with collision-free
/// session IDs and RAII shutdown cleanup.
pub struct BrowserSessionPool {
    max_sessions: usize,
    max_tabs_per_session: usize,
    slots: StdMutex<BTreeMap<SessionId, PoolSlot>>,
    lru_clock: AtomicU64,
    id_seq: AtomicU64,
}

impl BrowserSessionPool {
    /// Creates a bounded LRU pool holding at most `max_sessions` concurrent sessions.
    pub fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            max_tabs_per_session: DEFAULT_MAX_TABS_PER_SESSION,
            slots: StdMutex::new(BTreeMap::new()),
            lru_clock: AtomicU64::new(1),
            id_seq: AtomicU64::new(1),
        }
    }

    pub fn with_max_tabs_per_session(mut self, max_tabs: usize) -> Self {
        self.max_tabs_per_session = max_tabs.max(1);
        self
    }

    #[inline]
    pub const fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    pub fn active_count(&self) -> usize {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn list_session_ids(&self) -> Vec<SessionId> {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    /// Generates a collision-free numeric-monotonic session ID (immune to
    /// same-second/same-microsecond timestamp collisions).
    pub fn next_session_id(&self) -> SessionId {
        let micros = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros())
            .unwrap_or(0);
        let seq = self.id_seq.fetch_add(1, Ordering::Relaxed);
        SessionId(format!("bsess-{micros}-{seq}"))
    }

    /// Creates a new same-origin session (evicting and cleanly shutting down the
    /// least-recently-used session if the pool is at capacity) and opens its
    /// initial tab at `initial_url`.
    pub async fn create_session(
        &self,
        initial_url: &str,
        browser_cdp: Arc<dyn CdpClient>,
        tab_factory: Arc<dyn TabCdpFactory>,
    ) -> Result<(SessionId, TabId), BrowserPoolError> {
        let session_id = self.next_session_id();
        let mut session = BrowserSession::new(
            session_id.clone(),
            initial_url,
            browser_cdp,
            tab_factory,
            self.max_tabs_per_session,
        )?;
        let initial_tab = session.create_tab(initial_url).await?;

        // Evict LRU session if pool is full (perform async shutdown outside map lock).
        let evicted = {
            let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let evicted_slot = if guard.len() >= self.max_sessions {
                let lru_key = guard
                    .iter()
                    .min_by_key(|(_, slot)| slot.last_used_seq)
                    .map(|(k, _)| k.clone());
                lru_key.and_then(|k| guard.remove(&k))
            } else {
                None
            };

            let stamp = self.lru_clock.fetch_add(1, Ordering::Relaxed);
            guard.insert(
                session_id.clone(),
                PoolSlot {
                    session: Arc::new(AsyncMutex::new(session)),
                    last_used_seq: stamp,
                },
            );
            evicted_slot
        };

        if let Some(old) = evicted {
            let mut guard = old.session.lock().await;
            guard.shutdown().await;
        }

        Ok((session_id, initial_tab))
    }

    /// Looks up a session and updates its LRU recency stamp.
    pub fn get_session(
        &self,
        session_id: &SessionId,
    ) -> Result<Arc<AsyncMutex<BrowserSession>>, BrowserPoolError> {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = guard.get_mut(session_id) else {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::SessionNotFound,
            });
        };
        slot.last_used_seq = self.lru_clock.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::clone(&slot.session))
    }

    /// Removes and cleanly shuts down one session.
    pub async fn close_session(&self, session_id: &SessionId) -> Result<(), BrowserPoolError> {
        let slot = {
            self.slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(session_id)
        };
        let Some(slot) = slot else {
            return Err(BrowserPoolError::Rejected {
                reason: RejectionReason::SessionNotFound,
            });
        };
        let mut guard = slot.session.lock().await;
        guard.shutdown().await;
        Ok(())
    }

    /// Cleanly shuts down and removes every active session in the pool.
    pub async fn shutdown_all(&self) {
        let drained: Vec<PoolSlot> = {
            let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<SessionId> = guard.keys().cloned().collect();
            keys.into_iter().filter_map(|k| guard.remove(&k)).collect()
        };
        for slot in drained {
            let mut guard = slot.session.lock().await;
            guard.shutdown().await;
        }
    }
}

impl Default for BrowserSessionPool {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_SESSIONS)
    }
}

impl Drop for BrowserSessionPool {
    fn drop(&mut self) {
        // Synchronous best-effort cleanup of any remaining launched browser Job Objects
        // if caller dropped the pool without calling `shutdown_all().await`.
        let slots = self.slots.get_mut().unwrap_or_else(|e| e.into_inner());
        for slot in slots.values() {
            if let Ok(mut guard) = slot.session.try_lock() {
                if let Some(browser) = guard.launched_process.take() {
                    browser.terminate();
                    drop(browser);
                }
                if guard.browser_cdp.is_attached() {
                    guard.browser_cdp.detach();
                }
            }
        }
        slots.clear();
    }
}

// ============================================================================
// Pure-Rust Loopback WebSocket CDP Transport (`WsCdpClient` + `WsTabCdpFactory`)
// ============================================================================

type WsSink = futures_util::stream::SplitSink<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    Message,
>;
type PendingCdpMap = Arc<StdMutex<HashMap<u64, oneshot::Sender<Result<Value, BrowserError>>>>>;

struct WsCdpInner {
    attached: AtomicBool,
    next_id: AtomicU64,
    tx: AsyncMutex<Option<WsSink>>,
    pending: PendingCdpMap,
    reader_task: StdMutex<Option<tokio::task::JoinHandle<()>>>,
}

/// Live RFC 6455 loopback WebSocket [`CdpClient`] driving launched Chromium/Edge instances.
pub struct WsCdpClient {
    frames: tokio::sync::broadcast::Sender<Arc<CompositorFrame>>,
    downloads: tokio::sync::broadcast::Sender<Value>,
    inner: Arc<WsCdpInner>,
}

/// Validates a Chromium DevTools Protocol WebSocket URI strictly against RFC 3986
/// loopback-only rules so userinfo SSRF (`ws://127.0.0.1:9222@attacker.example/...`),
/// path traversal, non-loopback hosts, and non-`/devtools/` endpoints fail closed.
pub fn validate_loopback_cdp_ws_url(ws_url: &str) -> Result<(), BrowserError> {
    if ws_url.is_empty()
        || ws_url.len() > 2048
        || ws_url
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '\\' | '?' | '#'))
    {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }
    let rest = ws_url
        .strip_prefix("ws://")
        .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;
    let (authority, path_after_slash) = rest
        .split_once('/')
        .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?;
    if authority.is_empty() || authority.contains('@') {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }
    let (host, port_str) = if let Some(after_v6) = authority.strip_prefix("[::1]:") {
        ("[::1]", after_v6)
    } else {
        authority
            .rsplit_once(':')
            .ok_or_else(|| BrowserError::new(BrowserErrorCode::Refused))?
    };
    let host_ok = host == "127.0.0.1" || host == "[::1]" || host.eq_ignore_ascii_case("localhost");
    if !host_ok
        || port_str.is_empty()
        || !port_str.bytes().all(|b| b.is_ascii_digit())
        || port_str.parse::<u16>().map_or(true, |p| p == 0)
    {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }
    if !path_after_slash.starts_with("devtools/") {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }
    for seg in path_after_slash.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains('@') || seg.contains('%') {
            return Err(BrowserError::new(BrowserErrorCode::Refused));
        }
    }
    Ok(())
}

/// Validates a Chromium CDP `targetId` strictly before interpolating it into a
/// `/devtools/page/<target_id>` WebSocket path.
pub fn validate_cdp_target_id(target_id: &str) -> Result<(), BrowserError> {
    if target_id.is_empty()
        || target_id.len() > 128
        || !target_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(BrowserError::new(BrowserErrorCode::Refused));
    }
    Ok(())
}

impl WsCdpClient {
    /// Connects strictly to a validated loopback `ws://127.0.0.1:<port>/devtools/...` CDP endpoint.
    pub async fn connect(ws_url: &str) -> Result<Arc<Self>, BrowserError> {
        validate_loopback_cdp_ws_url(ws_url)?;
        let (ws_stream, _) = tokio_tungstenite::connect_async(ws_url)
            .await
            .map_err(|_| BrowserError::new(BrowserErrorCode::Changed))?;
        let (sink, mut stream) = ws_stream.split();
        let pending: PendingCdpMap = Arc::new(StdMutex::new(HashMap::new()));
        let pending_reader = Arc::clone(&pending);
        let (downloads, _) = tokio::sync::broadcast::channel(64);
        let (frames, _) = tokio::sync::broadcast::channel(4);
        let video = frames.clone();
        let events = downloads.clone();

        let reader = tokio::spawn(async move {
            while let Some(item) = stream.next().await {
                match item {
                    Ok(Message::Text(txt)) => {
                        let Ok(mut val) = serde_json::from_str::<Value>(&txt) else {
                            continue;
                        };
                        if val["method"] == "Page.screencastFrame" && val.get("id").is_none() {
                            if video.receiver_count() > 0
                                && let Some(frame) =
                                    CompositorFrame::from_event(val["params"].take())
                            {
                                let _ = video.send(Arc::new(frame));
                            }
                            continue;
                        }
                        if val.get("id").is_none()
                            && matches!(
                                val["method"].as_str(),
                                Some("Browser.downloadWillBegin" | "Browser.downloadProgress")
                            )
                        {
                            if txt.len() <= 16384 {
                                let _ = events.send(val);
                            }
                            continue;
                        }
                        if let Some(id) = val.get("id").and_then(Value::as_u64)
                            && let Some(tx) = pending_reader
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&id)
                        {
                            if val.get("error").is_some() {
                                let _ = tx.send(Err(BrowserError::new(BrowserErrorCode::Changed)));
                            } else {
                                let result = val["result"].take();
                                let _ = tx.send(Ok(result));
                            }
                        }
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }
            let mut guard = pending_reader.lock().unwrap_or_else(|e| e.into_inner());
            for (_, tx) in guard.drain() {
                let _ = tx.send(Err(BrowserError::new(BrowserErrorCode::Changed)));
            }
        });

        Ok(Arc::new(Self {
            frames,
            downloads,
            inner: Arc::new(WsCdpInner {
                attached: AtomicBool::new(true),
                next_id: AtomicU64::new(1),
                tx: AsyncMutex::new(Some(sink)),
                pending,
                reader_task: StdMutex::new(Some(reader)),
            }),
        }))
    }
}

impl CdpClient for WsCdpClient {
    fn is_attached(&self) -> bool {
        self.inner.attached.load(Ordering::Acquire)
    }

    fn attach(&self, _protocol_version: &str) -> Result<(), BrowserError> {
        self.inner.attached.store(true, Ordering::Release);
        Ok(())
    }

    fn detach(&self) {
        self.inner.attached.store(false, Ordering::Release);
        if let Some(handle) = self
            .inner
            .reader_task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.abort();
        }
        let mut guard = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        for (_, tx) in guard.drain() {
            let _ = tx.send(Err(BrowserError::new(BrowserErrorCode::Changed)));
        }
    }

    fn send_command(
        &self,
        method: &'static str,
        params: Value,
    ) -> BoxFuture<'_, Result<Value, BrowserError>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if !inner.attached.load(Ordering::Acquire) {
                return Err(BrowserError::new(BrowserErrorCode::Changed));
            }
            let id = inner.next_id.fetch_add(1, Ordering::Relaxed);
            let (resp_tx, resp_rx) = oneshot::channel();
            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id, resp_tx);

            let payload = json!({
                "id": id,
                "method": method,
                "params": params,
            })
            .to_string();

            {
                let mut sink_guard = inner.tx.lock().await;
                let Some(sink) = sink_guard.as_mut() else {
                    inner
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id);
                    return Err(BrowserError::new(BrowserErrorCode::Changed));
                };
                if sink.send(Message::Text(payload.into())).await.is_err() {
                    inner
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id);
                    return Err(BrowserError::new(BrowserErrorCode::Changed));
                }
            }

            match tokio::time::timeout(Duration::from_secs(15), resp_rx).await {
                Ok(Ok(res)) => res,
                _ => {
                    inner
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id);
                    Err(BrowserError::new(BrowserErrorCode::Load))
                }
            }
        })
    }
}

/// Optional, in-memory stream for a dedicated disposable target. It never
/// attaches to the user's browser, starts on normal tabs or saves frames.
#[derive(Debug)]
pub struct CompositorFrame {
    session: u64,
    received: Instant,
    timestamp: f64,
    pub jpeg_base64: String,
}
impl CompositorFrame {
    fn from_event(mut params: Value) -> Option<Self> {
        let session = params["sessionId"].as_u64()?;
        let timestamp = params["metadata"]["timestamp"].as_f64()?;
        let Value::String(jpeg_base64) = params["data"].take() else {
            return None;
        };
        if !(1..=4_000_000).contains(&jpeg_base64.len())
            || !timestamp.is_finite()
            || timestamp <= 0.
        {
            return None;
        }
        Some(Self {
            session,
            received: Instant::now(),
            timestamp,
            jpeg_base64,
        })
    }
    fn fresh(&self, after: Instant, last: f64, now: f64) -> bool {
        // Chromium reports compositor ticks in a different clock domain. Order
        // them within that domain and bound the local handoff with Instant.
        self.received > after
            && self.received.elapsed() <= Duration::from_millis(150)
            && self.timestamp > last
            && (now - self.timestamp).abs() <= 0.15
    }
}
pub struct TabFrames {
    channel: tokio::sync::broadcast::Receiver<Arc<CompositorFrame>>,
    tab: Arc<WsCdpClient>,
    last: f64,
}
impl TabFrames {
    pub async fn start(tab: Arc<WsCdpClient>) -> Result<Self, BrowserError> {
        let channel = tab.frames.subscribe();
        tab.send_command(
            "Page.startScreencast",
            json!({"format":"jpeg","quality":80,"everyNthFrame":1}),
        )
        .await?;
        Ok(Self {
            channel,
            tab,
            last: 0.,
        })
    }
    /// Reject old frames rather than guessing whether input changed the scene.
    /// The caller still has to verify the target, dimensions and actual receipt.
    pub async fn next_after(&mut self, after: Instant) -> Option<Arc<CompositorFrame>> {
        tokio::time::timeout(Duration::from_millis(85), async {
            loop {
                let frame = self.channel.recv().await.ok()?;
                self.tab
                    .send_command(
                        "Page.screencastFrameAck",
                        json!({"sessionId":frame.session}),
                    )
                    .await
                    .ok()?;
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .ok()?
                    .as_secs_f64();
                let fresh = frame.fresh(after, self.last, now);
                self.last = self.last.max(frame.timestamp);
                if fresh {
                    return Some(frame);
                }
            }
        })
        .await
        .ok()
        .flatten()
    }
    pub async fn stop(self) -> Result<(), BrowserError> {
        self.tab
            .send_command("Page.stopScreencast", json!({}))
            .await
            .map(|_| ())
    }
}
#[cfg(test)]
#[test]
fn compositor_requires_new_frame_with_sane_capture_time() {
    let event = json!({"sessionId":3,"data":"abc","metadata":{"timestamp":123.45}});
    let frame = CompositorFrame::from_event(event).unwrap();
    let early = frame.received - Duration::from_millis(10);
    assert!(frame.fresh(early, 123.44, 123.46));
    assert!(!frame.fresh(frame.received, 123.44, 123.46));
    assert!(!frame.fresh(early, 123.45, 123.46));
    assert!(!frame.fresh(early, 123.44, 123.22));
    assert!(!frame.fresh(early, 123.44, 123.65));
    assert!(CompositorFrame::from_event(json!({"sessionId":2,"data":"test"})).is_none());
}
/// Pure-async per-tab CDP WebSocket factory (never calls `block_in_place` or nested `block_on`).
pub struct WsTabCdpFactory {
    pub port: u16,
}

impl WsTabCdpFactory {
    pub const fn new(port: u16) -> Self {
        Self { port }
    }
}

impl WsTabCdpFactory {
    pub async fn open_dedicated_tab(
        &self,
        target_id: &str,
    ) -> Result<Arc<WsCdpClient>, BrowserError> {
        validate_cdp_target_id(target_id)?;
        WsCdpClient::connect(&format!(
            "ws://127.0.0.1:{}/devtools/page/{target_id}",
            self.port
        ))
        .await
    }
}
impl TabCdpFactory for WsTabCdpFactory {
    fn open_tab_cdp(
        &self,
        target_id: &str,
    ) -> BoxFuture<'_, Result<Arc<dyn CdpClient>, BrowserError>> {
        let target_id = target_id.to_owned();
        Box::pin(async move {
            let client = self.open_dedicated_tab(&target_id).await?;
            Ok(client as Arc<dyn CdpClient>)
        })
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os_browser_cdp::BoxFuture;
    use std::sync::atomic::AtomicUsize;

    struct MockPoolCdp {
        attached: StdMutex<bool>,
        commands: StdMutex<Vec<(String, Value)>>,
        next_target: AtomicUsize,
        select_options_resp: StdMutex<Value>,
        scroll_to_text_found: StdMutex<bool>,
        missing_indices: StdMutex<Vec<u32>>,
        history: StdMutex<Vec<(i64, String)>>,
        history_index: StdMutex<usize>,
        fail_locate_exception: StdMutex<bool>,
        fail_commit_exception: StdMutex<bool>,
    }

    impl MockPoolCdp {
        fn new() -> Self {
            Self {
                attached: StdMutex::new(true),
                commands: StdMutex::new(Vec::new()),
                next_target: AtomicUsize::new(1),
                select_options_resp: StdMutex::new(json!({
                    "type": "select",
                    "source": "target",
                    "options": [
                        { "index": 0, "label": "Red", "value": "r", "selected": true, "disabled": false },
                        { "index": 1, "label": "Blue", "value": "b", "selected": false, "disabled": false },
                    ]
                })),
                scroll_to_text_found: StdMutex::new(true),
                missing_indices: StdMutex::new(Vec::new()),
                history: StdMutex::new(vec![
                    (10, "https://example.com/page1".to_owned()),
                    (11, "https://example.com/page2".to_owned()),
                ]),
                history_index: StdMutex::new(1),
                fail_locate_exception: StdMutex::new(false),
                fail_commit_exception: StdMutex::new(false),
            }
        }

        fn command_names(&self) -> Vec<String> {
            self.commands
                .lock()
                .unwrap()
                .iter()
                .map(|(m, _)| m.clone())
                .collect()
        }
    }

    impl CdpClient for MockPoolCdp {
        fn is_attached(&self) -> bool {
            *self.attached.lock().unwrap()
        }

        fn attach(&self, _protocol_version: &str) -> Result<(), BrowserError> {
            *self.attached.lock().unwrap() = true;
            Ok(())
        }

        fn detach(&self) {
            *self.attached.lock().unwrap() = false;
        }

        fn send_command(
            &self,
            method: &'static str,
            params: Value,
        ) -> BoxFuture<'_, Result<Value, BrowserError>> {
            self.commands
                .lock()
                .unwrap()
                .push((method.to_owned(), params.clone()));

            let reply = match method {
                "Target.createTarget" => {
                    let n = self.next_target.fetch_add(1, Ordering::Relaxed);
                    Ok(json!({ "targetId": format!("target-{n}") }))
                }
                "Target.activateTarget"
                | "Target.closeTarget"
                | "Page.bringToFront"
                | "Page.navigate"
                | "Page.reload"
                | "Page.navigateToHistoryEntry" => Ok(json!({})),
                "Page.getFrameTree" => Ok(json!({ "frameTree": { "frame": { "id": "F-main" } } })),
                "Page.createIsolatedWorld" => Ok(json!({ "executionContextId": 99 })),
                "Page.getNavigationHistory" => {
                    let idx = *self.history_index.lock().unwrap();
                    let entries: Vec<Value> = self
                        .history
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|(id, url)| json!({ "id": id, "url": url }))
                        .collect();
                    Ok(json!({ "currentIndex": idx, "entries": entries }))
                }
                "Runtime.callFunctionOn" => {
                    let decl = params
                        .get("functionDeclaration")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if decl.contains("listSelectOptions") {
                        let resp = self.select_options_resp.lock().unwrap().clone();
                        Ok(json!({ "result": { "value": resp } }))
                    } else if decl.contains("scrollToText") {
                        let found = *self.scroll_to_text_found.lock().unwrap();
                        if found {
                            Ok(
                                json!({ "result": { "value": { "found": true, "x": 10, "y": 420 } } }),
                            )
                        } else {
                            Ok(
                                json!({ "result": { "value": { "found": false, "rejection": "element_not_found" } } }),
                            )
                        }
                    } else if decl.contains("scrollByDelta") {
                        Ok(
                            json!({ "result": { "value": { "ok": true, "scrollX": 0, "scrollY": 500 } } }),
                        )
                    } else if decl.contains("skyStrikeIndexedDomAction") {
                        let idx = params
                            .pointer("/arguments/1/value")
                            .and_then(Value::as_u64)
                            .unwrap_or(0) as u32;
                        if self.missing_indices.lock().unwrap().contains(&idx) {
                            Ok(
                                json!({ "result": { "value": { "rejection": "element_not_found" } } }),
                            )
                        } else {
                            Ok(json!({ "result": { "value": { "ok": true, "index": idx } } }))
                        }
                    } else if decl.contains("function locate(") {
                        if *self.fail_locate_exception.lock().unwrap() {
                            Ok(json!({
                                "result": { "type": "object", "subtype": "error" },
                                "exceptionDetails": { "text": "Uncaught Error: locate boom" }
                            }))
                        } else {
                            Ok(json!({ "result": { "objectId": "obj-located-1" } }))
                        }
                    } else if params.get("objectId").and_then(Value::as_str)
                        == Some("obj-located-1")
                    {
                        if *self.fail_commit_exception.lock().unwrap() {
                            Ok(json!({
                                "result": { "type": "object", "subtype": "error" },
                                "exceptionDetails": { "text": "Uncaught Error: commit boom" }
                            }))
                        } else if !decl.contains("async function")
                            || !decl.contains("await this.ready()")
                            || !decl.contains("await this.commit(")
                            || !decl.contains("finally")
                            || !decl.contains("this.release()")
                            || params.get("awaitPromise").and_then(Value::as_bool) != Some(true)
                        {
                            // Mirror real Chromium failure if ready()/commit() Promises are not awaited!
                            Ok(
                                json!({ "result": { "value": { "rejection": "element_not_found" } } }),
                            )
                        } else {
                            Ok(
                                json!({ "result": { "value": { "ok": true, "control": { "role": "button", "name": "Sign In" } } } }),
                            )
                        }
                    } else {
                        Ok(json!({ "result": { "value": Value::Null } }))
                    }
                }
                "Runtime.releaseObject" => Ok(json!({})),
                _ => Ok(json!({})),
            };
            Box::pin(async move { reply })
        }
    }

    struct MockFactory {
        shared: Arc<MockPoolCdp>,
    }

    impl TabCdpFactory for MockFactory {
        fn open_tab_cdp(
            &self,
            _target_id: &str,
        ) -> BoxFuture<'_, Result<Arc<dyn CdpClient>, BrowserError>> {
            let shared = Arc::clone(&self.shared) as Arc<dyn CdpClient>;
            Box::pin(async move { Ok(shared) })
        }
    }

    #[tokio::test]
    async fn pool_enforces_lru_eviction_and_unique_session_ids() {
        let pool = BrowserSessionPool::new(2);
        let cdp1 = Arc::new(MockPoolCdp::new());
        let cdp2 = Arc::new(MockPoolCdp::new());
        let cdp3 = Arc::new(MockPoolCdp::new());

        let (s1, _) = pool
            .create_session(
                "https://a.example.com",
                Arc::clone(&cdp1) as Arc<dyn CdpClient>,
                Arc::new(MockFactory {
                    shared: Arc::clone(&cdp1),
                }),
            )
            .await
            .unwrap();
        let (s2, _) = pool
            .create_session(
                "https://b.example.com",
                Arc::clone(&cdp2) as Arc<dyn CdpClient>,
                Arc::new(MockFactory {
                    shared: Arc::clone(&cdp2),
                }),
            )
            .await
            .unwrap();
        assert_ne!(s1, s2);
        assert_eq!(pool.active_count(), 2);

        // Touch s1 so s2 becomes the least-recently-used session.
        let _ = pool.get_session(&s1).unwrap();

        // Creating s3 must evict s2 (NOT s1) and detach s2's CDP cleanly.
        let (s3, _) = pool
            .create_session(
                "https://c.example.com",
                Arc::clone(&cdp3) as Arc<dyn CdpClient>,
                Arc::new(MockFactory {
                    shared: Arc::clone(&cdp3),
                }),
            )
            .await
            .unwrap();
        assert_eq!(pool.active_count(), 2);
        assert!(pool.get_session(&s1).is_ok());
        assert!(pool.get_session(&s3).is_ok());
        assert!(matches!(
            pool.get_session(&s2),
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::SessionNotFound
            })
        ));
        assert!(!cdp2.is_attached(), "evicted session must be shut down");

        pool.shutdown_all().await;
        assert_eq!(pool.active_count(), 0);
        assert!(!cdp1.is_attached());
        assert!(!cdp3.is_attached());
    }

    #[tokio::test]
    async fn multi_tab_same_origin_guard_extended_cdp_actions_and_select_list() {
        let pool = BrowserSessionPool::new(4);
        let cdp = Arc::new(MockPoolCdp::new());
        let factory = Arc::new(MockFactory {
            shared: Arc::clone(&cdp),
        });

        let (sid, t1) = pool
            .create_session(
                "https://example.com/home",
                Arc::clone(&cdp) as Arc<dyn CdpClient>,
                factory,
            )
            .await
            .unwrap();

        let sess_arc = pool.get_session(&sid).unwrap();
        let mut sess = sess_arc.lock().await;

        // Open 2 more same-origin tabs (3 total).
        let t2 = sess
            .create_tab("https://example.com/settings")
            .await
            .unwrap();
        let t3 = sess
            .create_tab("https://example.com/profile")
            .await
            .unwrap();
        assert_eq!(sess.tab_count(), 3);
        assert_eq!(sess.active_tab_id(), Some(&t3));

        // Cross-origin tab creation & navigation MUST be blocked before CDP dispatch.
        assert!(matches!(
            sess.create_tab("https://evil.example.org/phish").await,
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked
            })
        ));
        assert!(matches!(
            sess.navigate("https://evil.example.org/").await,
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked
            })
        ));
        assert!(matches!(
            sess.navigate("http://example.com/insecure").await,
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::InvalidUrl
            })
        ));

        // Switch and close tabs.
        sess.switch_tab(&t2).await.unwrap();
        assert_eq!(sess.active_tab_id(), Some(&t2));
        sess.close_tab(&t3).await.unwrap();
        assert_eq!(sess.tab_count(), 2);
        assert_eq!(sess.active_tab_id(), Some(&t2));

        // Scroll, ScrollToText, GoBack (same-origin verified), Refresh, ListSelectOptions.
        sess.scroll(0, 500).await.unwrap();
        sess.scroll_to_text("Pricing").await.unwrap();
        let back_url = sess.go_back().await.unwrap();
        assert_eq!(back_url, "https://example.com/page1");
        sess.refresh(true).await.unwrap();

        let opts = sess.list_select_options("Color", None).await.unwrap();
        assert_eq!(opts.len(), 2);
        assert_eq!(opts[0].label, "Red");
        assert_eq!(opts[1].label, "Blue");

        // Ensure GoBack blocks cross-origin history entry.
        *cdp.history.lock().unwrap() = vec![
            (10, "https://other.org/bounce".to_owned()),
            (11, "https://example.com/page2".to_owned()),
        ];
        assert!(matches!(
            sess.go_back().await,
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked
            })
        ));

        // Clean up.
        let _ = t1;
        sess.shutdown().await;
    }

    #[tokio::test]
    async fn batch_turn_short_circuits_dependent_actions_on_element_not_found() {
        let cdp = Arc::new(MockPoolCdp::new());
        cdp.missing_indices.lock().unwrap().push(7);
        let factory = Arc::new(MockFactory {
            shared: Arc::clone(&cdp),
        });

        let mut sess = BrowserSession::new(
            SessionId("s-batch".into()),
            "https://example.com/",
            Arc::clone(&cdp) as Arc<dyn CdpClient>,
            factory,
            4,
        )
        .unwrap();
        sess.create_tab("https://example.com/").await.unwrap();
        cdp.commands.lock().unwrap().clear();

        let mut batch = BrowserBatchTurn::new();
        let outcomes = batch
            .execute_batch(
                &mut sess,
                vec![
                    PoolBrowserAction::ClickIndex { index: 7 }, // fails with element_not_found
                    PoolBrowserAction::InputIndex {
                        index: 8,
                        text: "dependent".into(),
                    }, // MUST be short-circuited before CDP dispatch!
                    PoolBrowserAction::ClickIndex { index: 9 }, // MUST also be short-circuited!
                ],
            )
            .await;

        assert!(batch.is_aborted());
        assert_eq!(batch.abort_reason(), Some(RejectionReason::ElementNotFound));
        assert_eq!(outcomes.len(), 3);
        assert!(matches!(
            outcomes[0],
            BatchStepOutcome::RejectedPreDispatch {
                reason: RejectionReason::ElementNotFound,
                ..
            }
        ));
        assert!(matches!(
            outcomes[1],
            BatchStepOutcome::AbortedByPriorRejection {
                prior_reason: RejectionReason::ElementNotFound,
                ..
            }
        ));
        assert!(matches!(
            outcomes[2],
            BatchStepOutcome::AbortedByPriorRejection {
                prior_reason: RejectionReason::ElementNotFound,
                ..
            }
        ));
        // Only the first action ever reached CDP (via real isolated-world CDP calls, never fictitious SkyStrike.* methods)!
        assert_eq!(
            cdp.command_names(),
            vec![
                "Page.getFrameTree",
                "Page.createIsolatedWorld",
                "Runtime.callFunctionOn"
            ]
        );
    }

    #[test]
    fn async_tab_factory_and_named_control_actions_work_via_block_on_without_panic() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let pool = BrowserSessionPool::new(2);
        let cdp = Arc::new(MockPoolCdp::new());
        let factory = Arc::new(MockFactory {
            shared: Arc::clone(&cdp),
        });

        // Invoking create_session via block_on from a non-worker OS thread must NEVER panic.
        let (sid, _) = rt
            .block_on(pool.create_session(
                "https://example.com/",
                Arc::clone(&cdp) as Arc<dyn CdpClient>,
                factory,
            ))
            .unwrap();

        let sess_arc = pool.get_session(&sid).unwrap();
        let res = rt
            .block_on(async {
                let mut sess = sess_arc.lock().await;
                let click = sess
                    .execute_action(PoolBrowserAction::ClickNamed {
                        name: "Sign In".into(),
                        scope: None,
                    })
                    .await?;
                let sel = sess
                    .execute_action(PoolBrowserAction::SelectNamed {
                        name: "Country".into(),
                        option: "United States".into(),
                        scope: None,
                    })
                    .await?;
                Ok::<_, BrowserPoolError>((click, sel))
            })
            .unwrap();
        assert!(res.0.ok);
        assert!(res.1.ok);

        // Verify named control dispatch uses async/await + try/finally release AND releases objectId!
        let cmds = cdp.commands.lock().unwrap().clone();
        let commit_calls: Vec<&Value> = cmds
            .iter()
            .filter(|(m, p)| {
                m == "Runtime.callFunctionOn"
                    && p.get("objectId").and_then(Value::as_str) == Some("obj-located-1")
            })
            .map(|(_, p)| p)
            .collect();
        assert_eq!(
            commit_calls.len(),
            2,
            "expected ClickNamed + SelectNamed commits"
        );
        for call in &commit_calls {
            let decl = call["functionDeclaration"].as_str().unwrap_or("");
            assert!(
                decl.contains("async function"),
                "must be async function: {decl}"
            );
            assert!(
                decl.contains("await this.ready()"),
                "must await ready(): {decl}"
            );
            assert!(
                decl.contains("await this.commit("),
                "must await commit(): {decl}"
            );
            assert!(
                decl.contains("finally") && decl.contains("this.release()"),
                "must release in finally: {decl}"
            );
            assert_eq!(call["awaitPromise"], Value::Bool(true));
        }

        let release_calls: Vec<&Value> = cmds
            .iter()
            .filter(|(m, _)| m == "Runtime.releaseObject")
            .map(|(_, p)| p)
            .collect();
        assert_eq!(
            release_calls.len(),
            2,
            "must release remote objectId after each named action"
        );
        assert!(
            release_calls
                .iter()
                .all(|p| p["objectId"] == "obj-located-1")
        );

        // Verify exceptionDetails on commit fails closed AND still calls Runtime.releaseObject!
        cdp.commands.lock().unwrap().clear();
        *cdp.fail_commit_exception.lock().unwrap() = true;
        let commit_err = rt
            .block_on(async {
                let mut sess = sess_arc.lock().await;
                sess.execute_action(PoolBrowserAction::ClickNamed {
                    name: "Sign In".into(),
                    scope: None,
                })
                .await
            })
            .unwrap_err();
        assert!(matches!(
            commit_err,
            BrowserPoolError::Browser(err) if err.code == BrowserErrorCode::Changed
        ));
        assert!(
            cdp.command_names()
                .iter()
                .any(|m| m == "Runtime.releaseObject"),
            "must still release objectId when commit throws exceptionDetails"
        );
        *cdp.fail_commit_exception.lock().unwrap() = false;

        // Verify exceptionDetails on locate fails closed cleanly.
        *cdp.fail_locate_exception.lock().unwrap() = true;
        let locate_err = rt
            .block_on(async {
                let mut sess = sess_arc.lock().await;
                sess.execute_action(PoolBrowserAction::ClickNamed {
                    name: "Sign In".into(),
                    scope: None,
                })
                .await
            })
            .unwrap_err();
        assert!(matches!(
            locate_err,
            BrowserPoolError::Browser(err) if err.code == BrowserErrorCode::Changed
        ));
    }

    #[tokio::test]
    async fn download_tracker_verifies_sha256_and_rejects_partial_or_cross_origin() {
        let dir = std::env::temp_dir().join(format!("skystrike_browser_dl_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("report.pdf");
        fs::write(&file_path, b"PDF-CONTENT-123").unwrap();

        let mut tracker = DownloadTracker::new(1024 * 1024);

        // Cross-origin download blocked.
        assert!(matches!(
            tracker.on_download_will_begin(
                DownloadWillBeginEvent {
                    guid: "g-bad".into(),
                    url: "https://evil.org/payload.bin".into(),
                    suggested_filename: "payload.bin".into(),
                },
                "https://example.com"
            ),
            Err(BrowserPoolError::Rejected {
                reason: RejectionReason::CrossOriginBlocked
            })
        ));

        // NTFS reserved filename blocked.
        assert!(matches!(
            tracker.on_download_will_begin(
                DownloadWillBeginEvent {
                    guid: "g-ntfs".into(),
                    url: "https://example.com/con.txt".into(),
                    suggested_filename: "CON.txt".into(),
                },
                "https://example.com"
            ),
            Err(BrowserPoolError::DownloadInvalid { .. })
        ));

        // Valid same-origin download.
        tracker
            .on_download_will_begin(
                DownloadWillBeginEvent {
                    guid: "g-1".into(),
                    url: "https://example.com/files/report.pdf".into(),
                    suggested_filename: "report.pdf".into(),
                },
                "https://example.com",
            )
            .unwrap();

        // Partial `.crdownload` rejected as Completed.
        assert!(matches!(
            tracker.on_download_progress(DownloadProgressEvent {
                guid: "g-1".into(),
                state: DownloadState::Completed,
                received_bytes: 15,
                total_bytes: 15,
                file_path: Some(dir.join("report.pdf.crdownload")),
            }),
            Err(BrowserPoolError::DownloadInvalid { .. })
        ));

        // Real completed file gets exact FIPS 180-4 SHA-256 verification.
        let done = tracker
            .on_download_progress(DownloadProgressEvent {
                guid: "g-1".into(),
                state: DownloadState::Completed,
                received_bytes: 15,
                total_bytes: 15,
                file_path: Some(file_path),
            })
            .unwrap();
        assert_eq!(done.state, DownloadState::Completed);
        assert_eq!(
            done.sha256.as_deref(),
            Some(sha256_hex(b"PDF-CONTENT-123").as_str())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    #[ignore = "Launches an ephemeral headless Chromium with synthetic page only"]
    async fn isolated_page_outline_scroll_and_recheck() {
        let browser = BrowserProcessLauncher::launch(BrowserLaunchConfig {
            extra_args: vec![
                "--host-resolver-rules=MAP * ~NOTFOUND".into(),
                "--no-proxy-server".into(),
            ],
            ..Default::default()
        })
        .await
        .unwrap();
        let v = browser.cdp_version();
        let c = WsCdpClient::connect(&v.web_socket_debugger_url)
            .await
            .unwrap();
        let t = c
            .send_command("Target.createTarget", json!({"url":"about:blank"}))
            .await
            .unwrap();
        let id = TabId(t["targetId"].as_str().unwrap().to_string());
        let factory = Arc::new(WsTabCdpFactory::new(v.port));
        let tab = factory.open_tab_cdp(&id.0).await.unwrap();
        tab.send_command("Runtime.evaluate",json!({"expression":r#"document.body.innerHTML='<button>Export project</button><input type=password value=hidden><p hidden>Private</p><main style="height:4000px">Notes</main>';scrollTo(0,1800)"#})).await.unwrap();
        let mut s = BrowserSession::new(
            SessionId("fixture".into()),
            "https://example.org",
            c,
            factory,
            1,
        )
        .unwrap();
        // A blank page has a null origin. Bind just this in-memory fixture directly
        // to its private tab so a real HTTPS site is never contacted.
        s.tabs.insert(
            id.clone(),
            ActiveTab {
                id: id.clone(),
                origin: "null".into(),
                current_url: "about:blank".into(),
                title: String::new(),
                policy: s.policy.clone(),
                cdp: tab,
                created_epoch_ms: now_epoch_ms(),
            },
        );
        s.active_tab_id = Some(id.clone());
        // Scroll intent is parsed by the production grammar. Deliver the same
        // detents/keys to this private page via CDP, never the user's desktop.
        let page = s.tabs.get(&id).unwrap().cdp.clone();
        page.send_command("Runtime.evaluate", json!({"expression":"scrollTo(0,0)"}))
            .await
            .unwrap();
        let ctx = skystrike_core::instant::InstantContext {
            active_app: Some("chrome.exe".into()),
            ..Default::default()
        };
        let mut before = 0;
        let mut first = 0;
        for (request, which) in [
            ("Scroll down", 0),
            ("Can you scroll down more?", 1),
            ("I want to scroll down all the way to the bottom.", 2),
            ("scroll up to the top", 3),
        ] {
            // Chrome can report the final scrollY before releasing its animated
            // key scroll. Require a real scrollend before testing a reversal.
            page.send_command("Runtime.evaluate",json!({"expression":"window.settled=false;addEventListener('scrollend',()=>{window.settled=true},{once:true})"})).await.unwrap();
            let start = Instant::now();
            let cmd = skystrike_core::instant::match_instant(request, &ctx).unwrap();
            match cmd {
                skystrike_core::ActionCommand::Press { combo } => {
                    let (key, code) = match combo.as_str() {
                        "end" => ("End", 35),
                        "home" => ("Home", 36),
                        _ => panic!("wrong key"),
                    };
                    for kind in ["rawKeyDown", "keyUp"] {
                        page.send_command("Input.dispatchKeyEvent",json!({"type":kind,"key":key,"code":key,"windowsVirtualKeyCode":code,"nativeVirtualKeyCode":code})).await.unwrap();
                    }
                }
                skystrike_core::ActionCommand::Scroll {
                    dy,
                    dx: 0,
                    x: None,
                    y: None,
                } => {
                    // Model a 100 CSS-pixel browser detent. Assert actual scrollY.
                    assert_eq!(dy % 120, 0);
                    page.send_command("Input.dispatchMouseEvent",json!({"type":"mouseWheel","x":250,"y":200,"deltaX":0,"deltaY":-dy/120*100})).await.unwrap();
                }
                _ => panic!("wrong command"),
            }
            loop {
                let result=page.send_command("Runtime.evaluate",json!({"expression":"[scrollY,document.scrollingElement.scrollHeight-innerHeight,window.settled]","returnByValue":true})).await.unwrap();
                let values = &result["result"]["value"];
                let y = values[0].as_f64().unwrap().round() as i32;
                let bottom = values[1].as_f64().unwrap().round() as i32;
                let arrived = match which {
                    0 => y >= 500,
                    1 => y - before >= 800,
                    2 => y == bottom && y > before,
                    _ => y == 0,
                };
                if arrived && values[2].as_bool() == Some(true) {
                    if which == 0 {
                        first = y;
                    }
                    if which == 1 {
                        assert!(y - before > first);
                    }
                    println!(
                        "Browser intent {request:?} from {before} to {y}, bottom {bottom}, {:.1} ms",
                        start.elapsed().as_secs_f64() * 1000.
                    );
                    before = y;
                    break;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(3),
                    "Incomplete {request} at {y} of {bottom}, sample {values}"
                );
                tokio::time::sleep(Duration::from_millis(12)).await;
            }
        }
        page.send_command("Runtime.evaluate", json!({"expression":"scrollTo(0,1800)"}))
            .await
            .unwrap();
        let rows = s.outline("export").await.unwrap();
        assert_eq!(rows[0][2], "above");
        assert!(!json!(rows).to_string().contains("Private"));
        assert!(!json!(rows).to_string().contains("hidden"));
        assert_eq!(
            s.scroll_to_text("Export project").await.unwrap()["found"],
            true
        );
        assert_eq!(s.outline("export").await.unwrap()[0][2], "visible");
        let receiver = s.tabs.get(&id).unwrap().cdp.clone();
        receiver.send_command("Runtime.evaluate",json!({"expression":r#"window.hits=0;const exportBtn=document.querySelector("button"); exportBtn.onclick=()=>{hits++;setTimeout(()=>{const h=document.createElement("h2");h.innerText="Prepared report";h.style.position="fixed";h.style.bottom="0";document.body.append(h)},90)}"#})).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        let prior = s.outline("").await.unwrap();
        let start = std::time::Instant::now();
        s.dispatch_named_isolated("click", "Export project", None, None)
            .await
            .unwrap();
        let changed = s.changed_outline(&prior).await.unwrap();
        assert!(
            changed
                .iter()
                .any(|r| r[1] == "Prepared report" && r[2] == "visible")
        );
        println!(
            "click to new rendered label {:.1}ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        receiver.send_command("Runtime.evaluate",json!({"expression":r#"setTimeout(()=>{document.querySelector('h2').innerText="Archive ready"},125)"#})).await.unwrap();
        let start = std::time::Instant::now();
        let rows = s.wait_for_label("Archive ready").await.unwrap();
        assert_eq!(rows[0][1], "Archive ready");
        println!(
            "delayed exact wait {:.1}ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        assert!(s.wait_for_label(" ").await.is_err());
        assert!(s.wait_for_label("Private").await.is_err());
        assert!(s.wait_for_label("Archive").await.is_err());
        let hits = receiver
            .send_command(
                "Runtime.evaluate",
                json!({"expression":"window.hits","returnByValue":true}),
            )
            .await
            .unwrap();
        assert_eq!(hits["result"]["value"], 1);
        // Duplicate names are common in search results. Count actual deliveries
        // inside a private, unnetworked renderer, independent of planner claims.
        receiver.send_command("Runtime.evaluate",json!({"expression":r#"window.picks=[];document.body.innerHTML=`<section><h2>North</h2><button>Details</button></section><section><h2>South</h2><button>Details</button></section>`; document.querySelectorAll("button").forEach(b=>b.onclick=()=>{picks.push(b.previousElementSibling.textContent);b.innerText="Reading";});scrollTo(0,0)"#})).await.unwrap();
        let ambiguous = s
            .dispatch_named_isolated("click", "Details", None, None)
            .await;
        assert!(!ambiguous.is_ok_and(|r| r.ok));
        let start = std::time::Instant::now();
        let (name, scope) =
            skystrike_core::browser_commands::scoped_target("in South > Details").unwrap();
        let hit = s
            .dispatch_named_isolated("click", name, scope, None)
            .await
            .unwrap();
        assert!(hit.ok);
        let actual = receiver
            .send_command(
                "Runtime.evaluate",
                json!({"expression":"window.picks","returnByValue":true}),
            )
            .await
            .unwrap();
        assert_eq!(actual["result"]["value"], json!(["South"]));
        println!(
            "Scoped control, actual deliveries [South], elapsed {:.1}ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        s.tabs.get_mut(&id).unwrap().origin = "https://example.org".into();
        assert!(s.outline("export").await.is_err());
        assert!(s.wait_for_label("Archive ready").await.is_err());
        browser.terminate();
    }

    #[tokio::test]
    async fn probe_completes_before_chromium_closes_the_socket() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0; 1024];
            let _ = sock.read(&mut buf).await.unwrap();
            let body = format!(
                r#"{{"webSocketDebuggerUrl":"ws://127.0.0.1:{port}/devtools/browser/test"}}"#
            );
            sock.write_all(
                format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", body.len()).as_bytes(),
            )
            .await
            .unwrap();
            tokio::task::yield_now().await;
            sock.write_all(body.as_bytes()).await.unwrap();
            let _ = sock.read(&mut buf).await;
        });
        assert_eq!(
            probe_cdp_json_version(port, Duration::from_millis(500))
                .await
                .unwrap()
                .port,
            port
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn cdp_json_version_probe_and_launcher_helpers_work_on_loopback() {
        // Start a tiny mock loopback HTTP /json/version listener.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 512];
            let _ = sock.read(&mut req_buf).await;
            let body = r#"{"Browser":"Chrome/134.0","Protocol-Version":"1.3","webSocketDebuggerUrl":"ws://127.0.0.1/devtools/browser/abc"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let ver = probe_cdp_json_version(port, Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(ver.port, port);
        assert_eq!(ver.browser, "Chrome/134.0");
        assert_eq!(
            ver.web_socket_debugger_url,
            "ws://127.0.0.1/devtools/browser/abc"
        );
        server.await.unwrap();

        // Registry path parsing & DevToolsActivePort parsing.
        assert_eq!(
            parse_registry_executable_path(
                r#" "C:\Program Files\Google\Chrome\Application\chrome.exe" "#
            ),
            Some(PathBuf::from(
                r"C:\Program Files\Google\Chrome\Application\chrome.exe"
            ))
        );
        assert_eq!(parse_registry_executable_path("relative.exe"), None);
        assert_eq!(parse_registry_executable_path(r"C:\bad\tool.bat"), None);
        assert_eq!(
            parse_devtools_active_port("54321\n/devtools/browser/1234\n"),
            Some(54321)
        );

        // Launcher refuses extra_args trying to hijack --user-data-dir or CDP bind address.
        let args = BrowserProcessLauncher::build_launch_args(
            Path::new(r"C:\Temp\ephemeral"),
            true,
            &[
                "--remote-debugging-address=0.0.0.0".into(),
                "--user-data-dir=C:\\Hijack".into(),
                "--window-size=1280,800".into(),
            ],
        );
        let rendered: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            rendered
                .iter()
                .any(|a| a == "--remote-debugging-address=127.0.0.1")
        );
        assert!(!rendered.iter().any(|a| a.contains("0.0.0.0")));
        assert!(!rendered.iter().any(|a| a.contains("Hijack")));
        assert!(rendered.iter().any(|a| a == "--window-size=1280,800"));

        // Registry discovery never panics and only returns verified regular .exe files.
        for discovered in discover_chromium_binaries() {
            assert!(discovered.executable.is_file());
            assert!(
                discovered
                    .executable
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
            );
        }
    }

    #[tokio::test]
    async fn select_option_validation_rejects_non_decimal_and_over_500_options_pre_dispatch() {
        let cdp = Arc::new(MockPoolCdp::new());
        let factory = Arc::new(MockFactory {
            shared: Arc::clone(&cdp),
        });
        let mut sess = BrowserSession::new(
            SessionId("s-select".into()),
            "https://example.com/",
            Arc::clone(&cdp) as Arc<dyn CdpClient>,
            factory,
            4,
        )
        .unwrap();
        sess.create_tab("https://example.com/").await.unwrap();
        cdp.commands.lock().unwrap().clear();

        // Non-ASCII-decimal option indices must reject BEFORE calling CDP (never focus/click ARIA comboboxes).
        for bad_idx in ["Ave", "", "-1", "1.0", " 1", "１"] {
            let err = sess
                .execute_action(PoolBrowserAction::SelectOptionIndex {
                    index: 3,
                    option_index: bad_idx.to_owned(),
                })
                .await
                .unwrap_err();
            assert_eq!(
                err.rejection_reason(),
                Some(RejectionReason::InvalidOptionIndex),
                "bad_idx={bad_idx:?}"
            );
        }
        assert!(
            cdp.command_names().is_empty(),
            "malformed option_index must never dispatch CDP commands"
        );

        // Enforce `<= 500` options ceiling on `list_select_options`.
        let too_many: Vec<Value> = (0..501)
            .map(|i| {
                json!({
                    "index": i,
                    "label": format!("Opt {i}"),
                    "value": format!("v{i}"),
                    "selected": i == 0,
                    "disabled": false,
                })
            })
            .collect();
        *cdp.select_options_resp.lock().unwrap() = json!({
            "type": "select",
            "source": "target",
            "options": too_many,
        });
        let err = sess.list_select_options("Country", None).await.unwrap_err();
        assert_eq!(err.rejection_reason(), Some(RejectionReason::PolicyBlocked));
    }

    #[tokio::test]
    async fn ws_cdp_uri_and_target_id_reject_userinfo_ssrf_and_path_injection() {
        for bad_url in [
            "ws://127.0.0.1:9222@attacker.example/devtools/browser/1",
            "ws://localhost:9222@169.254.169.254/devtools/page/1",
            "ws://127.0.0.1:9222/devtools/page/../../etc/passwd",
            "ws://127.0.0.1:0/devtools/browser/1",
            "ws://127.0.0.1:9222/not-devtools/page/1",
            "ws://127.0.0.1:9222/devtools/page/abc?x=1",
            "ws://127.0.0.1:9222/devtools/page/abc#frag",
            "ws://127.0.0.1:9222/devtools/page/a%2fb",
            "wss://127.0.0.1:9222/devtools/browser/1",
            "ws://192.168.1.5:9222/devtools/browser/1",
        ] {
            assert_eq!(
                validate_loopback_cdp_ws_url(bad_url).unwrap_err().code,
                BrowserErrorCode::Refused,
                "must refuse SSRF/malformed ws_url={bad_url}"
            );
            assert_eq!(
                WsCdpClient::connect(bad_url).await.err().unwrap().code,
                BrowserErrorCode::Refused
            );
        }

        for ok_url in [
            "ws://127.0.0.1:9222/devtools/browser/abc-123_XYZ",
            "ws://localhost:9222/devtools/page/TARGET_01",
            "ws://[::1]:9222/devtools/page/TARGET-02",
        ] {
            assert!(
                validate_loopback_cdp_ws_url(ok_url).is_ok(),
                "must accept valid loopback ws_url={ok_url}"
            );
        }

        let factory = WsTabCdpFactory::new(9222);
        for bad_target in [
            "",
            "../admin",
            "abc@evil.example",
            "tab/sub",
            "tab\\sub",
            "tab?foo=bar",
            "tab#frag",
            "tab%2f1",
            "tab..1",
        ] {
            assert_eq!(
                validate_cdp_target_id(bad_target).unwrap_err().code,
                BrowserErrorCode::Refused,
                "must refuse bad target_id={bad_target:?}"
            );
            assert_eq!(
                factory.open_tab_cdp(bad_target).await.err().unwrap().code,
                BrowserErrorCode::Refused
            );
        }
        assert!(validate_cdp_target_id("A1B2C3-target_99").is_ok());
    }
}
