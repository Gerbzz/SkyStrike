//! Two-phase policy admission, declarative boundaries, exact `i128` Liang-Barsky
//! segment-vs-rect region firewall, monotonic protected-entry latch, and BiDi/control guards.
//!
//! Security invariants:
//! - [`PolicyGate::admit`] binds a [`BoundDecision`] to an exact policy revision,
//!   step identifier, target identity, and deadline; [`PolicyGate::recheck_on`]
//!   re-evaluates live evidence immediately before dispatch and never weakens a prior deny.
//! - [`RegionMap`] pins each configured display's identity and resolution on first
//!   observation and tests every pointer/drag trajectory using overflow-free `i128`
//!   Liang-Barsky half-open clipping.
//! - [`ProtectedEntries`] latches any protected/password entry probe monotonically in
//!   microseconds and requires a strictly newer authoritative clear probe on the exact
//!   same window before unblocking keyboard/text input.
//! - [`prohibited_identity_char`] rejects C0/C1 control characters and Unicode BiDi
//!   formatting overrides/isolates across application IDs, window titles, and hosts.

use std::sync::OnceLock;
use std::time::Instant;

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::types::WindowIdentity as CoreWindowIdentity;

/// Built-in password manager executable stems protected when `protect_password_managers` is enabled.
const DEFAULT_PASSWORD_MANAGERS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepass",
    "keepassxc",
    "dashlane",
    "lastpass",
    "enpass",
    "nordpass",
    "protonpass",
    "roboform",
    "keeper",
    "keychain",
];

/// Returns `true` for control characters and Unicode BiDi directionality/isolate controls
/// that can spoof application identities, URL hosts, or display labels.
pub const fn prohibited_identity_char(c: char) -> bool {
    matches!(
        c,
        '\u{0000}'..='\u{001f}'
            | '\u{007f}'..='\u{009f}'
            | '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
    )
}

/// Validates and trims an identity string, rejecting empty values or BiDi/control spoofing.
pub fn verified_identity(value: &str) -> Option<&str> {
    if value.chars().any(prohibited_identity_char) {
        return None;
    }
    let trimmed = value.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Normalizes a Windows executable path or name to its lowercase stem without `.exe`.
pub fn normalize_windows_app_id(raw: &str) -> Option<String> {
    let clean = verified_identity(raw)?;
    let leaf = clean.rsplit(['\\', '/']).next().unwrap_or(clean).trim();
    if leaf.is_empty() {
        return None;
    }
    let lower = leaf.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    (!stem.is_empty()).then(|| stem.to_owned())
}

/// Returns `true` if `app` matches a known password manager stem.
pub fn is_password_manager_app(app: &str) -> bool {
    normalize_windows_app_id(app)
        .is_some_and(|stem| DEFAULT_PASSWORD_MANAGERS.iter().any(|&pm| pm == stem))
}

/// Platform-aware exact application identifier matching (case-insensitive stem match on Windows).
pub fn matches_app_id(platform: EntryPlatform, rule: &str, candidate: &str) -> bool {
    let (Some(rule), Some(candidate)) = (verified_identity(rule), verified_identity(candidate))
    else {
        return false;
    };
    match platform {
        EntryPlatform::Windows => {
            normalize_windows_app_id(rule) == normalize_windows_app_id(candidate)
        }
        EntryPlatform::MacOs | EntryPlatform::Linux => rule == candidate,
    }
}

/// Shell surface classification distinguishing ordinary windows from desktop/taskbar chrome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSurface {
    Application,
    Desktop,
    PrimaryTaskbar,
    Unverified,
}

impl WindowSurface {
    /// Classifies a Win32 window from its executable name and class name.
    /// `explorer.exe` alone never proves an ordinary application surface.
    pub fn from_window_class(app: Option<&str>, class: Option<&str>) -> Self {
        let is_shell = app
            .is_some_and(|id| normalize_windows_app_id(id).is_some_and(|stem| stem == "explorer"));
        match class {
            Some("Progman" | "WorkerW") if is_shell => Self::Desktop,
            Some("Shell_TrayWnd") if is_shell => Self::PrimaryTaskbar,
            Some("CabinetWClass" | "ExploreWClass") => Self::Application,
            Some("Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd") => {
                Self::Unverified
            }
            _ if is_shell => Self::Unverified,
            _ => Self::Application,
        }
    }
}

/// Stable action classes recognized in `[boundaries]` configuration rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionClass {
    ReadOnly,
    Move,
    Click,
    Drag,
    Scroll,
    Key,
    Text,
    Hold,
    FocusWindow,
    LaunchApp,
    OpenUrl,
    StillExport,
}

impl ActionClass {
    /// Returns `true` when this action class may appear in user `blocked_actions` rules.
    pub const fn is_public_rule(self) -> bool {
        !matches!(self, Self::ReadOnly)
    }

    /// Returns `true` when this action emits pointer coordinates subject to [`RegionMap`].
    pub const fn targets_point(self) -> bool {
        matches!(self, Self::Move | Self::Click | Self::Drag | Self::Scroll)
    }
}

/// Physical pixel rectangle `[x, x + width) × [y, y + height)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl ScreenRect {
    /// Validates non-zero extent and ensures the last inclusive pixel does not overflow `i32`.
    pub fn is_valid(self) -> bool {
        self.width > 0
            && self.height > 0
            && self.x.checked_add_unsigned(self.width - 1).is_some()
            && self.y.checked_add_unsigned(self.height - 1).is_some()
    }

    /// Exact half-open point containment `[x, x + width) × [y, y + height)`.
    pub fn contains(self, px: i32, py: i32) -> bool {
        self.width > 0
            && self.height > 0
            && px >= self.x
            && py >= self.y
            && px.abs_diff(self.x) < self.width
            && py.abs_diff(self.y) < self.height
    }

    /// Exact overflow-free `i128` Liang-Barsky segment-vs-rect intersection against the
    /// half-open rectangle `[x, x + width) × [y, y + height)`.
    ///
    /// Uses a common positive denominator `scale = |dx|.max(1) * |dy|.max(1)` in `i128`
    /// with lexical tie-breakers `(-1, 0, +1)` for strict upper/lower bounds so:
    /// - Zero floating-point rounding error.
    /// - Zero overflow across full `i32::MIN..=i32::MAX` coordinates and `u32::MAX` extents.
    /// - Grazing an exclusive right/bottom edge does not produce a false intersection.
    pub fn intersects_segment(self, from: (i32, i32), to: (i32, i32)) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let dx = i128::from(to.0) - i128::from(from.0);
        let dy = i128::from(to.1) - i128::from(from.1);
        let scale = dx.abs().max(1) * dy.abs().max(1);
        let (mut enter, mut leave) = ((0i128, 0i8), (scale, 0i8));

        for (start, delta, origin, size) in [
            (from.0, dx, self.x, self.width),
            (from.1, dy, self.y, self.height),
        ] {
            let lo = i128::from(origin) - i128::from(start);
            let hi = lo + i128::from(size);
            if delta == 0 {
                if lo > 0 || hi <= 0 {
                    return false;
                }
                continue;
            }
            let unit = scale / delta;
            if delta > 0 {
                enter = enter.max((lo * unit, 0));
                leave = leave.min((hi * unit, -1));
            } else {
                enter = enter.max((hi * unit, 1));
                leave = leave.min((lo * unit, 0));
            }
        }
        enter <= leave
    }
}

/// Physical monitor description used by [`RegionMap`] to anchor blocked rectangles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayMonitor {
    pub id: String,
    pub bounds: ScreenRect,
    pub primary: bool,
}

/// Declarative rectangular exclusion on a named display (or `"primary"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockedRegion {
    pub display: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl BlockedRegion {
    /// Validates display identifier and non-overflowing pixel geometry.
    pub fn validate(&self) -> Result<(), PolicyConfigError> {
        if self.display.trim().is_empty()
            || self.display.trim() != self.display
            || self.display.chars().any(prohibited_identity_char)
        {
            return Err(PolicyConfigError::InvalidRegion(
                "display identifier is empty, untrimmed, or contains prohibited characters".into(),
            ));
        }
        if self.width == 0
            || self.height == 0
            || self.x.checked_add(self.width).is_none()
            || self.y.checked_add(self.height).is_none()
        {
            return Err(PolicyConfigError::InvalidRegion(
                "blocked region dimensions are zero or overflow u32".into(),
            ));
        }
        Ok(())
    }
}

/// Configuration validation errors for [`BoundariesConfig`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PolicyConfigError {
    #[error("invalid application identifier: {0}")]
    InvalidAppId(String),
    #[error("invalid blocked action rule: {0}")]
    InvalidAction(String),
    #[error("invalid blocked region: {0}")]
    InvalidRegion(String),
    #[error("invalid allowed URL host: {0}")]
    InvalidUrlHost(String),
}

fn deserialize_app_ids<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    let mut ids = Vec::<String>::deserialize(deserializer)?;
    for id in &mut ids {
        // Trim ordinary spaces while keeping control/BiDi characters visible to validation.
        let trimmed = id.trim_matches(|c: char| c.is_whitespace() && !prohibited_identity_char(c));
        if trimmed.len() != id.len() {
            *id = trimmed.to_owned();
        }
    }
    Ok(ids)
}

/// Declarative safety boundaries governing observation and actuation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BoundariesConfig {
    #[serde(deserialize_with = "deserialize_app_ids")]
    pub private_apps: Vec<String>,
    #[serde(deserialize_with = "deserialize_app_ids")]
    pub blocked_apps: Vec<String>,
    pub blocked_regions: Vec<BlockedRegion>,
    #[serde(deserialize_with = "deserialize_app_ids")]
    pub only_apps: Vec<String>,
    pub open_url_hosts: Vec<String>,
    pub blocked_actions: Vec<ActionClass>,
    pub protect_password_managers: bool,
}

impl Default for BoundariesConfig {
    fn default() -> Self {
        Self {
            private_apps: Vec::new(),
            blocked_apps: Vec::new(),
            blocked_regions: Vec::new(),
            only_apps: Vec::new(),
            open_url_hosts: Vec::new(),
            blocked_actions: Vec::new(),
            protect_password_managers: true,
        }
    }
}

impl BoundariesConfig {
    /// Validates every rule in the configuration, failing closed on wildcards,
    /// BiDi/control characters, invalid hosts, or degenerate regions.
    pub fn validate(&self) -> Result<(), PolicyConfigError> {
        for id in self
            .private_apps
            .iter()
            .chain(&self.blocked_apps)
            .chain(&self.only_apps)
        {
            validate_app_id(id)?;
        }
        for action in &self.blocked_actions {
            if !action.is_public_rule() {
                return Err(PolicyConfigError::InvalidAction(format!(
                    "{action:?} cannot be placed in blocked_actions"
                )));
            }
        }
        for region in &self.blocked_regions {
            region.validate()?;
        }
        for host in &self.open_url_hosts {
            validate_url_host(host)?;
        }
        Ok(())
    }
}

/// Validates a literal application identifier (rejecting globs, regex anchors, and BiDi/controls).
pub fn validate_app_id(id: &str) -> Result<(), PolicyConfigError> {
    if id.is_empty()
        || id.trim() != id
        || id.contains(['*', '?'])
        || id.starts_with('^')
        || id.ends_with('$')
        || id.chars().any(prohibited_identity_char)
    {
        return Err(PolicyConfigError::InvalidAppId(
            "expected a literal non-empty application identifier without wildcards or control chars"
                .into(),
        ));
    }
    Ok(())
}

/// Validates an allowed URL host entry (ASCII DNS hostname, no scheme/path/control/BiDi).
pub fn validate_url_host(host: &str) -> Result<(), PolicyConfigError> {
    if host.is_empty()
        || host.trim() != host
        || host.len() > 253
        || host.chars().any(prohibited_identity_char)
        || host.contains(['/', '\\', ':', '?', '#', '@', '*', ' '])
    {
        return Err(PolicyConfigError::InvalidUrlHost(
            "expected a plain DNS host without scheme, port, wildcard, or control chars".into(),
        ));
    }
    if host.split('.').any(|label| {
        label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    }) {
        return Err(PolicyConfigError::InvalidUrlHost(
            "invalid DNS host label".into(),
        ));
    }
    Ok(())
}

/// Extracts and validates the host from an `http://` or `https://` URL without external URL crates.
pub fn extract_http_url_host(url: &str) -> Option<String> {
    if url.trim() != url || url.chars().any(prohibited_identity_char) {
        return None;
    }
    let (scheme, rest) = url.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return None;
    }
    let host = match authority.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => h,
        Some(_) => return None,
        None => authority,
    };
    validate_url_host(host).ok()?;
    Some(host.to_ascii_lowercase())
}

/// Segment-vs-rect firewall anchoring each [`BlockedRegion`] to its original display identity and size.
#[derive(Debug, Default)]
pub struct RegionMap {
    rules: Vec<(BlockedRegion, OnceLock<DisplayMonitor>)>,
}

impl RegionMap {
    pub fn new(rules: &[BlockedRegion]) -> Self {
        Self {
            rules: rules
                .iter()
                .cloned()
                .map(|rule| (rule, OnceLock::new()))
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Pins display identities from an initial monitor topology snapshot.
    pub fn bind(&self, monitors: &[DisplayMonitor]) {
        for (rule, pinned) in &self.rules {
            if pinned.get().is_none()
                && let Some(found) = find_unique_display(rule, monitors)
            {
                let _ = pinned.set(found.clone());
            }
        }
    }

    /// Checks whether the pointer segment `from -> to` enters any blocked region or crosses
    /// an unresolved/reconfigured protected display footprint.
    pub fn check(
        &self,
        monitors: &[DisplayMonitor],
        from: (i32, i32),
        to: (i32, i32),
    ) -> Result<(), PolicyReason> {
        for (rule, pinned) in &self.rules {
            let current = find_unique_display(rule, monitors);
            let resolved = current.and_then(|monitor| {
                let original = pinned.get_or_init(|| monitor.clone());
                if original.id != monitor.id
                    || original.bounds.width != monitor.bounds.width
                    || original.bounds.height != monitor.bounds.height
                {
                    return None;
                }
                resolve_region_on_display(rule, monitor.bounds)
            });

            let Some(blocked_rect) = resolved else {
                // Fail closed if the segment touches either the original display footprint,
                // the current display footprint, or if the rule was never anchored at all.
                if pinned
                    .get()
                    .is_none_or(|orig| orig.bounds.intersects_segment(from, to))
                    || current.is_some_and(|cur| cur.bounds.intersects_segment(from, to))
                {
                    return Err(PolicyReason::BoundaryUnresolved);
                }
                continue;
            };

            if blocked_rect.intersects_segment(from, to) {
                return Err(PolicyReason::RegionBlocked);
            }
        }
        Ok(())
    }
}

fn find_unique_display<'a>(
    rule: &BlockedRegion,
    monitors: &'a [DisplayMonitor],
) -> Option<&'a DisplayMonitor> {
    let mut matches = monitors.iter().filter(|m| {
        if rule.display == "primary" {
            m.primary
        } else {
            m.id == rule.display
        }
    });
    let first = matches.next()?;
    (matches.next().is_none() && verified_identity(&first.id).is_some()).then_some(first)
}

fn resolve_region_on_display(rule: &BlockedRegion, bounds: ScreenRect) -> Option<ScreenRect> {
    if !bounds.is_valid()
        || rule.width == 0
        || rule.height == 0
        || rule.x.checked_add(rule.width)? > bounds.width
        || rule.y.checked_add(rule.height)? > bounds.height
    {
        return None;
    }
    Some(ScreenRect {
        x: bounds.x.checked_add_unsigned(rule.x)?,
        y: bounds.y.checked_add_unsigned(rule.y)?,
        width: rule.width,
        height: rule.height,
    })
}

/// Platform identifier for application matching and entry probe provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryPlatform {
    Windows,
    MacOs,
    Linux,
}

impl Default for EntryPlatform {
    fn default() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Linux
        }
    }
}

/// Accessibility source backing a focused-entry protection probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrySource {
    Uia,
    Ax,
    AtSpi,
}

impl EntryPlatform {
    pub const fn expected_source(self) -> EntrySource {
        match self {
            Self::Windows => EntrySource::Uia,
            Self::MacOs => EntrySource::Ax,
            Self::Linux => EntrySource::AtSpi,
        }
    }
}

/// Result of probing whether the currently focused control is a password/protected entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryState {
    Clear,
    Protected,
    UnknownFocus,
    Unavailable,
}

/// Window descriptor used in policy requests and protected-entry latches.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyWindow {
    pub id: String,
    pub app: Option<String>,
    pub process_id: Option<u32>,
    pub creation_time_100ns: Option<u64>,
}

impl PolicyWindow {
    pub fn from_core(identity: CoreWindowIdentity, app: Option<String>) -> Self {
        Self {
            id: format!("{:#x}", identity.hwnd),
            app,
            process_id: Some(identity.pid),
            creation_time_100ns: Some(identity.creation_time_100ns),
        }
    }

    /// Returns the verified application name only if both window ID and app pass BiDi/control checks.
    pub fn verified_app(&self) -> Option<&str> {
        verified_identity(&self.id)?;
        verified_identity(self.app.as_deref()?)
    }
}

/// Timestamped focused-entry probe sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryEvidence {
    pub source: EntrySource,
    pub state: EntryState,
    pub window: Option<PolicyWindow>,
    pub sampled_mono_us: u64,
    pub degraded_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProtectedRecord {
    binding_id: u64,
    window: Option<PolicyWindow>,
    latched_mono_us: u64,
}

/// Monotonic microsecond latch for detected protected/password text fields.
///
/// Once a window on a surface binding reports `EntryState::Protected` at timestamp `t`,
/// no stale (`<= t`), degraded, wrong-source, or mismatched-window sample can clear it.
#[derive(Debug, Clone, Default)]
pub struct ProtectedEntries {
    records: Vec<ProtectedRecord>,
}

impl ProtectedEntries {
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonically latches protection for `(binding_id, window)` at `sampled_mono_us`.
    pub fn remember_protected(
        &mut self,
        binding_id: u64,
        window: Option<PolicyWindow>,
        sampled_mono_us: u64,
    ) {
        if let Some(existing) = self
            .records
            .iter_mut()
            .find(|r| r.binding_id == binding_id && r.window == window)
        {
            existing.latched_mono_us = existing.latched_mono_us.max(sampled_mono_us);
        } else {
            self.records.push(ProtectedRecord {
                binding_id,
                window,
                latched_mono_us: sampled_mono_us,
            });
        }
    }

    /// Returns the latched timestamp in microseconds if `(binding_id, window)` is currently protected.
    pub fn latched_at(&self, binding_id: u64, window: Option<&PolicyWindow>) -> Option<u64> {
        self.records
            .iter()
            .find(|r| r.binding_id == binding_id && r.window.as_ref() == window)
            .map(|r| r.latched_mono_us)
    }

    /// Evaluates entry evidence against the monotonic latch, recording positive protection
    /// even for non-text actions and clearing a latch only on strictly newer clear evidence.
    pub fn check_and_update(
        &mut self,
        platform: EntryPlatform,
        binding_id: u64,
        foreground: Option<&PolicyWindow>,
        evidence: Option<&EntryEvidence>,
        requires_entry_check: bool,
    ) -> Result<(), PolicyReason> {
        let positive = evidence.filter(|e| e.state == EntryState::Protected);
        if !requires_entry_check && positive.is_none() {
            return Ok(());
        }

        let target_window = match evidence {
            Some(e) if positive.is_some() || e.window.is_some() => e.window.as_ref(),
            _ => foreground,
        };

        if let Some(sample) = positive {
            self.remember_protected(binding_id, target_window.cloned(), sample.sampled_mono_us);
            return if requires_entry_check {
                Err(PolicyReason::ProtectedEntry)
            } else {
                Ok(())
            };
        }

        let prior_idx = self.records.iter().position(|r| {
            r.binding_id == binding_id
                && (r.window.as_ref() == target_window || r.window.as_ref() == foreground)
        });

        let expected_source = platform.expected_source();
        let authoritative_clear = evidence.filter(|e| {
            e.source == expected_source
                && e.state == EntryState::Clear
                && e.degraded_reason.is_none()
                && e.window.as_ref() == foreground
                && e.window
                    .as_ref()
                    .is_some_and(|w| verified_identity(&w.id).is_some())
        });

        if let Some(clear) = authoritative_clear {
            if let Some(idx) = prior_idx {
                if clear.sampled_mono_us <= self.records[idx].latched_mono_us {
                    return Err(PolicyReason::ProtectedEntry);
                }
                self.records.swap_remove(idx);
            }
            return Ok(());
        }

        if prior_idx.is_some() {
            return Err(PolicyReason::ProtectedEntry);
        }
        Ok(())
    }
}

/// Denial reason returned by [`PolicyGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyReason {
    AppNotAllowed,
    RegionBlocked,
    BoundaryUnresolved,
    UrlHostNotAllowed,
    ActionNotAllowed,
    IdentityUnavailable,
    ProtectedEntry,
    EntryEvidenceRequired,
    Expired,
}

/// Result of local boundary admission or recheck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryDecision {
    Allow,
    Deny(PolicyReason),
}

impl BoundaryDecision {
    /// Fail-closed monoid: any `Deny` dominates `Allow`.
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Deny(r), _) | (_, Self::Deny(r)) => Self::Deny(r),
            (Self::Allow, Self::Allow) => Self::Allow,
        }
    }
}

/// Structural refusal when [`PolicyGate::recheck_on`] detects drift between admission and dispatch.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum RecheckRefusal {
    #[error("policy revision, step identity, or deadline went stale")]
    StaleContext,
    #[error("target window, surface binding, or action drifted since admission")]
    StaleTarget,
}

/// Action envelope submitted to [`PolicyGate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyAction {
    /// Cleanup/stop/release actions always bypass policy restrictions.
    CleanupBypass,
    /// Read-only observation or wait.
    ReadOnly,
    Move {
        to: (i32, i32),
    },
    Click {
        at: (i32, i32),
    },
    Drag {
        from: (i32, i32),
        to: (i32, i32),
    },
    Scroll {
        at: (i32, i32),
    },
    Key {
        combo: String,
        writes_text_entry: bool,
    },
    Text,
    Hold {
        point: Option<(i32, i32)>,
        writes_text_entry: bool,
    },
    FocusWindow,
    LaunchApp {
        target: String,
    },
    OpenUrl {
        url: String,
    },
    StillExport,
}

impl PolicyAction {
    pub const fn class(&self) -> Option<ActionClass> {
        Some(match self {
            Self::CleanupBypass => return None,
            Self::ReadOnly => ActionClass::ReadOnly,
            Self::Move { .. } => ActionClass::Move,
            Self::Click { .. } => ActionClass::Click,
            Self::Drag { .. } => ActionClass::Drag,
            Self::Scroll { .. } => ActionClass::Scroll,
            Self::Key { .. } => ActionClass::Key,
            Self::Text => ActionClass::Text,
            Self::Hold { .. } => ActionClass::Hold,
            Self::FocusWindow => ActionClass::FocusWindow,
            Self::LaunchApp { .. } => ActionClass::LaunchApp,
            Self::OpenUrl { .. } => ActionClass::OpenUrl,
            Self::StillExport => ActionClass::StillExport,
        })
    }

    pub const fn bypasses_policy(&self) -> bool {
        self.class().is_none()
    }

    pub const fn requires_entry_check(&self) -> bool {
        match self {
            Self::Text => true,
            Self::Key {
                writes_text_entry, ..
            }
            | Self::Hold {
                writes_text_entry, ..
            } => *writes_text_entry,
            _ => false,
        }
    }

    pub const fn anchor_point(&self) -> Option<(i32, i32)> {
        match *self {
            Self::Move { to } => Some(to),
            Self::Click { at } | Self::Scroll { at } => Some(at),
            Self::Drag { from, .. } => Some(from),
            Self::Hold { point, .. } => point,
            _ => None,
        }
    }

    pub const fn drag_end(&self) -> Option<(i32, i32)> {
        match *self {
            Self::Drag { to, .. } => Some(to),
            _ => None,
        }
    }
}

/// Target provenance bound to a [`PolicyRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyTarget {
    pub surface_id: u64,
    pub binding_id: u64,
    pub foreground: Option<PolicyWindow>,
    pub hit: Option<PolicyWindow>,
    pub destination: Option<PolicyWindow>,
}

/// Single step submitted for admission and pre-dispatch recheck.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyRequest {
    pub step_id: u64,
    pub action: PolicyAction,
    pub target: PolicyTarget,
    pub entry: Option<EntryEvidence>,
    pub expires_at: Instant,
}

/// Live pointer and monitor geometry supplied when checking [`RegionMap`].
#[derive(Debug, Clone, Copy)]
pub struct RegionCheckContext<'a> {
    pub regions: &'a RegionMap,
    pub monitors: &'a [DisplayMonitor],
    pub pointer_start: Option<(i32, i32)>,
}

/// Session-scoped policy state surviving across proposals and policy revisions.
#[derive(Debug, Default)]
pub struct PolicyState {
    pub platform: EntryPlatform,
    pub denied_apps: Vec<String>,
    pub denied_actions: Vec<ActionClass>,
    pub protected_entries: ProtectedEntries,
}

impl PolicyState {
    pub fn for_platform(platform: EntryPlatform) -> Self {
        Self {
            platform,
            ..Self::default()
        }
    }
}

/// Immutable admission receipt bound to a specific step, target, deadline, and policy revision.
#[must_use]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundDecision {
    request: PolicyRequest,
    revision: u64,
    decision: BoundaryDecision,
}

impl BoundDecision {
    pub fn request(&self) -> &PolicyRequest {
        &self.request
    }

    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub const fn expires_at(&self) -> Instant {
        self.request.expires_at
    }

    /// Evaluates the decision at `now`, combining expiration for non-bypass actions.
    pub fn decision_at(&self, now: Instant) -> BoundaryDecision {
        if !self.request.action.bypasses_policy() && now >= self.request.expires_at {
            self.decision
                .combine(BoundaryDecision::Deny(PolicyReason::Expired))
        } else {
            self.decision
        }
    }

    /// Evaluates the decision at `Instant::now()`.
    pub fn decision(&self) -> BoundaryDecision {
        self.decision_at(Instant::now())
    }
}

/// Two-phase boundary enforcement gate (`admit` -> `recheck_on`).
#[derive(Debug, Clone)]
pub struct PolicyGate {
    pub settings: BoundariesConfig,
    pub revision: u64,
}

impl PolicyGate {
    pub fn new(settings: BoundariesConfig, revision: u64) -> Result<Self, PolicyConfigError> {
        settings.validate()?;
        Ok(Self { settings, revision })
    }

    pub fn has_app_rules(&self, state: &PolicyState) -> bool {
        !self.settings.only_apps.is_empty()
            || !self.settings.private_apps.is_empty()
            || !self.settings.blocked_apps.is_empty()
            || !state.denied_apps.is_empty()
    }

    /// Returns `true` if `app` is permitted by `private_apps`, `blocked_apps`, `only_apps`,
    /// and password-manager rules.
    pub fn permits_app(&self, state: &PolicyState, app: &str) -> bool {
        let Some(clean) = verified_identity(app) else {
            return false;
        };
        if self.denies_app(state, clean) {
            return false;
        }
        self.settings.only_apps.is_empty()
            || self
                .settings
                .only_apps
                .iter()
                .any(|rule| matches_app_id(state.platform, rule, clean))
    }

    fn denies_app(&self, state: &PolicyState, app: &str) -> bool {
        if self.settings.protect_password_managers && is_password_manager_app(app) {
            return true;
        }
        self.settings
            .blocked_apps
            .iter()
            .chain(&self.settings.private_apps)
            .chain(&state.denied_apps)
            .any(|rule| matches_app_id(state.platform, rule, app))
    }

    /// Phase 1: Admits a proposed step and binds the resulting [`BoundDecision`].
    pub fn admit(
        &self,
        state: &mut PolicyState,
        request: PolicyRequest,
        region_ctx: Option<RegionCheckContext<'_>>,
    ) -> BoundDecision {
        self.admit_at(state, request, region_ctx, Instant::now())
    }

    /// Deterministic time-injected variant of [`Self::admit`].
    pub fn admit_at(
        &self,
        state: &mut PolicyState,
        request: PolicyRequest,
        region_ctx: Option<RegionCheckContext<'_>>,
        now: Instant,
    ) -> BoundDecision {
        let decision = match request.action.class() {
            None => BoundaryDecision::Allow,
            Some(class) => self
                .evaluate_local(state, &request, class, region_ctx, now)
                .unwrap_or_else(BoundaryDecision::Deny),
        };
        BoundDecision {
            request,
            revision: self.revision,
            decision,
        }
    }

    /// Phase 2: Re-verifies the bound decision against live pre-dispatch evidence.
    ///
    /// Rejects stale revisions/deadlines (`StaleContext`), drifted targets (`StaleTarget`),
    /// and re-runs local checks (including newly latched protected entries and live regions).
    pub fn recheck_on(
        &self,
        state: &mut PolicyState,
        bound: &BoundDecision,
        live: &PolicyRequest,
        region_ctx: Option<RegionCheckContext<'_>>,
        now: Instant,
    ) -> Result<BoundaryDecision, RecheckRefusal> {
        let Some(class) = live.action.class() else {
            return Ok(BoundaryDecision::Allow);
        };
        let original = &bound.request;
        if self.revision != bound.revision
            || original.step_id != live.step_id
            || original.action.class() != Some(class)
            || original.expires_at != live.expires_at
            || now >= original.expires_at
        {
            return Err(RecheckRefusal::StaleContext);
        }
        if original.target != live.target || original.action != live.action {
            return Err(RecheckRefusal::StaleTarget);
        }

        let live_decision = match self.evaluate_local(state, live, class, region_ctx, now) {
            Ok(d) => d,
            Err(reason) => return Ok(BoundaryDecision::Deny(reason)),
        };

        if let Some(entry) = &live.entry
            && entry.window.is_some()
            && entry.window != live.target.foreground
        {
            return Err(RecheckRefusal::StaleTarget);
        }
        Ok(bound.decision.combine(live_decision))
    }

    fn evaluate_local(
        &self,
        state: &mut PolicyState,
        request: &PolicyRequest,
        class: ActionClass,
        region_ctx: Option<RegionCheckContext<'_>>,
        now: Instant,
    ) -> Result<BoundaryDecision, PolicyReason> {
        if now >= request.expires_at {
            return Err(PolicyReason::Expired);
        }

        // Always update the protected-entry latch before short-circuiting on identity rules.
        let entry_check = state.protected_entries.check_and_update(
            state.platform,
            request.target.binding_id,
            request.target.foreground.as_ref(),
            request.entry.as_ref(),
            request.action.requires_entry_check(),
        );

        let mut url_host: Option<String> = None;
        let mut apps: [Option<&str>; 2] = [None, None];

        if let PolicyAction::OpenUrl { url } = &request.action {
            url_host = Some(extract_http_url_host(url).ok_or(PolicyReason::IdentityUnavailable)?);
        } else if self.has_app_rules(state) || self.settings.protect_password_managers {
            let require_proven = self.has_app_rules(state);
            apps[0] = primary_app_for_request(request);
            if class == ActionClass::Drag {
                apps[1] = request
                    .target
                    .destination
                    .as_ref()
                    .and_then(PolicyWindow::verified_app);
            }
            if require_proven
                && (apps[0].is_none() || (class == ActionClass::Drag && apps[1].is_none()))
            {
                return Err(PolicyReason::IdentityUnavailable);
            }
        }

        entry_check?;

        if !self.settings.blocked_regions.is_empty() && request.action.anchor_point().is_some() {
            let ctx = region_ctx.ok_or(PolicyReason::BoundaryUnresolved)?;
            let target = request
                .action
                .anchor_point()
                .ok_or(PolicyReason::BoundaryUnresolved)?;
            let start = ctx.pointer_start.ok_or(PolicyReason::BoundaryUnresolved)?;
            ctx.regions.check(ctx.monitors, start, target)?;
            if let Some(end) = request.action.drag_end() {
                ctx.regions.check(ctx.monitors, target, end)?;
            }
        }

        for app in apps.into_iter().flatten() {
            if self.denies_app(state, app) {
                return Err(PolicyReason::AppNotAllowed);
            }
        }

        if self.settings.blocked_actions.contains(&class) || state.denied_actions.contains(&class) {
            return Err(PolicyReason::ActionNotAllowed);
        }

        if !self.settings.only_apps.is_empty() {
            for app in apps.into_iter().flatten() {
                let allowed = self.settings.only_apps.iter().any(|rule| {
                    if class == ActionClass::LaunchApp {
                        rule == app
                    } else {
                        matches_app_id(state.platform, rule, app)
                    }
                });
                if !allowed {
                    return Err(PolicyReason::AppNotAllowed);
                }
            }
        }

        if let Some(host) = url_host
            && !self.settings.open_url_hosts.is_empty()
            && !self
                .settings
                .open_url_hosts
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(&host))
        {
            return Err(PolicyReason::UrlHostNotAllowed);
        }

        Ok(BoundaryDecision::Allow)
    }
}

fn primary_app_for_request(request: &PolicyRequest) -> Option<&str> {
    match &request.action {
        PolicyAction::LaunchApp { target } => verified_identity(target),
        PolicyAction::OpenUrl { .. } => None,
        PolicyAction::FocusWindow => request
            .target
            .destination
            .as_ref()
            .and_then(PolicyWindow::verified_app),
        action if action.anchor_point().is_some() => request
            .target
            .hit
            .as_ref()
            .and_then(PolicyWindow::verified_app),
        _ => request
            .target
            .foreground
            .as_ref()
            .and_then(PolicyWindow::verified_app),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn win(id: &str, app: &str) -> PolicyWindow {
        PolicyWindow {
            id: id.into(),
            app: Some(app.into()),
            process_id: Some(42),
            creation_time_100ns: Some(9_000),
        }
    }

    fn monitor(id: &str, x: i32, y: i32, width: u32, height: u32, primary: bool) -> DisplayMonitor {
        DisplayMonitor {
            id: id.into(),
            bounds: ScreenRect {
                x,
                y,
                width,
                height,
            },
            primary,
        }
    }

    #[test]
    fn prohibited_identity_char_blocks_bidi_and_control_spoofing() {
        for ch in [
            '\0', '\n', '\r', '\t', '\u{001b}', '\u{007f}', '\u{061c}', '\u{200e}', '\u{200f}',
            '\u{202a}', '\u{202b}', '\u{202c}', '\u{202d}', '\u{202e}', '\u{2066}', '\u{2067}',
            '\u{2068}', '\u{2069}',
        ] {
            assert!(prohibited_identity_char(ch), "expected {ch:?} prohibited");
            let spoofed = format!("notepad{ch}.exe");
            assert_eq!(verified_identity(&spoofed), None);
            assert!(validate_app_id(&spoofed).is_err());
        }
        assert_eq!(verified_identity("notepad.exe"), Some("notepad.exe"));
        assert!(validate_app_id("notepad*").is_err());
        assert!(validate_app_id("^notepad$").is_err());
    }

    #[test]
    fn window_surface_classifies_explorer_chrome_safely() {
        assert_eq!(
            WindowSurface::from_window_class(Some("explorer.exe"), Some("Progman")),
            WindowSurface::Desktop
        );
        assert_eq!(
            WindowSurface::from_window_class(Some("EXPLORER.EXE"), Some("Shell_TrayWnd")),
            WindowSurface::PrimaryTaskbar
        );
        assert_eq!(
            WindowSurface::from_window_class(Some("explorer.exe"), Some("CabinetWClass")),
            WindowSurface::Application
        );
        assert_eq!(
            WindowSurface::from_window_class(Some("explorer.exe"), Some("UnknownHostClass")),
            WindowSurface::Unverified
        );
        assert_eq!(
            WindowSurface::from_window_class(Some("spoof.exe"), Some("Shell_TrayWnd")),
            WindowSurface::Unverified
        );
    }

    #[test]
    fn i128_liang_barsky_exact_and_overflow_free_at_i32_extremes() {
        let rect = ScreenRect {
            x: 100,
            y: 100,
            width: 50,
            height: 50,
        };
        // Direct hit and crossing.
        assert!(rect.intersects_segment((0, 0), (200, 200)));
        assert!(rect.intersects_segment((200, 200), (0, 0)));
        assert!(rect.intersects_segment((100, 100), (100, 100)));
        // Half-open upper edge (150) is strictly excluded.
        assert!(!rect.intersects_segment((150, 100), (150, 150)));
        assert!(!rect.intersects_segment((100, 150), (150, 150)));
        assert!(!rect.intersects_segment((150, 150), (200, 200)));
        // Diagonal grazing only the exclusive corner (150, 100) does NOT intersect.
        assert!(!rect.intersects_segment((149, 99), (151, 101)));
        // Diagonal entering pixel (149, 100) DOES intersect.
        assert!(rect.intersects_segment((150, 100), (149, 100)));
        // Parallel outside segment misses.
        assert!(!rect.intersects_segment((0, 99), (500, 99)));
        // Extreme i32 coordinates must never overflow.
        let extreme = ScreenRect {
            x: -10,
            y: -10,
            width: 20,
            height: 20,
        };
        assert!(extreme.intersects_segment((i32::MIN, i32::MIN), (i32::MAX, i32::MAX)));
        assert!(!extreme.intersects_segment((i32::MIN, i32::MAX), (i32::MIN + 5, i32::MAX)));
        let huge = ScreenRect {
            x: i32::MIN,
            y: i32::MIN,
            width: u32::MAX,
            height: u32::MAX,
        };
        assert!(huge.intersects_segment((0, 0), (10, 10)));
        assert!(!huge.intersects_segment((i32::MAX, 0), (i32::MAX, 10)));
    }

    #[test]
    fn region_map_pins_display_and_fails_closed_on_resize_or_replacement() {
        let rule = BlockedRegion {
            display: "primary".into(),
            x: 100,
            y: 100,
            width: 200,
            height: 200,
        };
        rule.validate().unwrap();
        let map = RegionMap::new(&[rule]);
        let mon_a = monitor("DISPLAY1", 0, 0, 1920, 1080, true);
        let mon_b = monitor("DISPLAY2", 1920, 0, 1920, 1080, false);
        map.bind(&[mon_a.clone(), mon_b.clone()]);

        // Segment crossing blocked rect is denied.
        assert_eq!(
            map.check(&[mon_a.clone(), mon_b.clone()], (50, 150), (350, 150)),
            Err(PolicyReason::RegionBlocked)
        );
        // Segment outside blocked rect passes.
        assert_eq!(
            map.check(&[mon_a.clone(), mon_b.clone()], (10, 10), (90, 90)),
            Ok(())
        );
        // Resized primary monitor fails closed on paths touching that display.
        let resized_a = monitor("DISPLAY1", 0, 0, 2560, 1440, true);
        assert_eq!(
            map.check(&[resized_a.clone(), mon_b.clone()], (10, 10), (90, 90)),
            Err(PolicyReason::BoundaryUnresolved)
        );
        // Unrelated display path outside both old and new primary footprints stays usable.
        let mon_b_far = monitor("DISPLAY2", 3000, 0, 1920, 1080, false);
        assert_eq!(
            map.check(&[resized_a, mon_b_far], (3100, 100), (3200, 200)),
            Ok(())
        );
    }

    #[test]
    fn protected_entries_latch_is_monotonic_and_requires_strictly_newer_clear() {
        let mut entries = ProtectedEntries::new();
        let w = win("0x100", "notepad.exe");
        let protected = EntryEvidence {
            source: EntrySource::Uia,
            state: EntryState::Protected,
            window: Some(w.clone()),
            sampled_mono_us: 1_000,
            degraded_reason: None,
        };

        // Even a non-text action records a positive protection sample.
        assert_eq!(
            entries.check_and_update(EntryPlatform::Windows, 1, Some(&w), Some(&protected), false),
            Ok(())
        );
        assert_eq!(entries.latched_at(1, Some(&w)), Some(1_000));

        // Text input with equal-or-older clear timestamp stays blocked.
        let stale_clear = EntryEvidence {
            source: EntrySource::Uia,
            state: EntryState::Clear,
            window: Some(w.clone()),
            sampled_mono_us: 1_000,
            degraded_reason: None,
        };
        assert_eq!(
            entries.check_and_update(
                EntryPlatform::Windows,
                1,
                Some(&w),
                Some(&stale_clear),
                true
            ),
            Err(PolicyReason::ProtectedEntry)
        );

        // Wrong source cannot clear the latch.
        let wrong_source = EntryEvidence {
            source: EntrySource::AtSpi,
            state: EntryState::Clear,
            window: Some(w.clone()),
            sampled_mono_us: 2_000,
            degraded_reason: None,
        };
        assert_eq!(
            entries.check_and_update(
                EntryPlatform::Windows,
                1,
                Some(&w),
                Some(&wrong_source),
                true
            ),
            Err(PolicyReason::ProtectedEntry)
        );

        // Strictly newer authoritative clear on the same window clears the latch.
        let fresh_clear = EntryEvidence {
            source: EntrySource::Uia,
            state: EntryState::Clear,
            window: Some(w.clone()),
            sampled_mono_us: 1_001,
            degraded_reason: None,
        };
        assert_eq!(
            entries.check_and_update(
                EntryPlatform::Windows,
                1,
                Some(&w),
                Some(&fresh_clear),
                true
            ),
            Ok(())
        );
        assert_eq!(entries.latched_at(1, Some(&w)), None);
    }

    #[test]
    fn policy_gate_admit_and_recheck_enforces_all_boundaries() {
        let now = Instant::now();
        let config = BoundariesConfig {
            private_apps: vec!["Signal.exe".into()],
            blocked_apps: vec!["cmd.exe".into()],
            only_apps: vec!["notepad.exe".into(), "code.exe".into()],
            open_url_hosts: vec!["docs.rs".into()],
            blocked_actions: vec![ActionClass::StillExport],
            blocked_regions: vec![BlockedRegion {
                display: "primary".into(),
                x: 500,
                y: 500,
                width: 100,
                height: 100,
            }],
            protect_password_managers: true,
        };
        let gate = PolicyGate::new(config.clone(), 7).unwrap();
        let regions = RegionMap::new(&config.blocked_regions);
        let monitors = vec![monitor("DISPLAY1", 0, 0, 1920, 1080, true)];
        let mut state = PolicyState::for_platform(EntryPlatform::Windows);

        let allowed_req = PolicyRequest {
            step_id: 1,
            action: PolicyAction::Click { at: (200, 200) },
            target: PolicyTarget {
                surface_id: 1,
                binding_id: 1,
                foreground: Some(win("0x1", "NOTEPAD.EXE")),
                hit: Some(win("0x1", "NOTEPAD.EXE")),
                destination: None,
            },
            entry: None,
            expires_at: now + Duration::from_secs(1),
        };
        let ctx = RegionCheckContext {
            regions: &regions,
            monitors: &monitors,
            pointer_start: Some((100, 100)),
        };

        let bound = gate.admit_at(&mut state, allowed_req.clone(), Some(ctx), now);
        assert_eq!(bound.decision_at(now), BoundaryDecision::Allow);

        // Recheck succeeds with identical live target before expiry.
        assert_eq!(
            gate.recheck_on(
                &mut state,
                &bound,
                &allowed_req,
                Some(ctx),
                now + Duration::from_millis(50)
            ),
            Ok(BoundaryDecision::Allow)
        );

        // Recheck rejects target drift (window changed).
        let mut drifted = allowed_req.clone();
        drifted.target.hit = Some(win("0x2", "notepad.exe"));
        assert_eq!(
            gate.recheck_on(&mut state, &bound, &drifted, Some(ctx), now),
            Err(RecheckRefusal::StaleTarget)
        );

        // Recheck rejects expired deadline.
        assert_eq!(
            gate.recheck_on(
                &mut state,
                &bound,
                &allowed_req,
                Some(ctx),
                now + Duration::from_secs(2)
            ),
            Err(RecheckRefusal::StaleContext)
        );

        // Private app denied.
        let mut private_req = allowed_req.clone();
        private_req.target.hit = Some(win("0x3", "signal.exe"));
        assert_eq!(
            gate.admit_at(&mut state, private_req, Some(ctx), now)
                .decision_at(now),
            BoundaryDecision::Deny(PolicyReason::AppNotAllowed)
        );

        // Drag whose path slices through the blocked region is denied.
        let drag_req = PolicyRequest {
            step_id: 2,
            action: PolicyAction::Drag {
                from: (450, 550),
                to: (650, 550),
            },
            target: PolicyTarget {
                surface_id: 1,
                binding_id: 1,
                foreground: Some(win("0x1", "code.exe")),
                hit: Some(win("0x1", "code.exe")),
                destination: Some(win("0x1", "code.exe")),
            },
            entry: None,
            expires_at: now + Duration::from_secs(1),
        };
        assert_eq!(
            gate.admit_at(&mut state, drag_req, Some(ctx), now)
                .decision_at(now),
            BoundaryDecision::Deny(PolicyReason::RegionBlocked)
        );

        // URL host allowlist enforces exact DNS host and blocks disallowed domains.
        let ok_url = PolicyRequest {
            step_id: 3,
            action: PolicyAction::OpenUrl {
                url: "https://docs.rs/serde".into(),
            },
            target: allowed_req.target.clone(),
            entry: None,
            expires_at: now + Duration::from_secs(1),
        };
        assert_eq!(
            gate.admit_at(&mut state, ok_url, None, now)
                .decision_at(now),
            BoundaryDecision::Allow
        );
        let bad_url = PolicyRequest {
            step_id: 4,
            action: PolicyAction::OpenUrl {
                url: "https://evil.example/phish".into(),
            },
            target: allowed_req.target.clone(),
            entry: None,
            expires_at: now + Duration::from_secs(1),
        };
        assert_eq!(
            gate.admit_at(&mut state, bad_url, None, now)
                .decision_at(now),
            BoundaryDecision::Deny(PolicyReason::UrlHostNotAllowed)
        );

        // Blocked action denied; cleanup bypasses all policy checks.
        let export_req = PolicyRequest {
            step_id: 5,
            action: PolicyAction::StillExport,
            target: allowed_req.target.clone(),
            entry: None,
            expires_at: now + Duration::from_secs(1),
        };
        assert_eq!(
            gate.admit_at(&mut state, export_req, None, now)
                .decision_at(now),
            BoundaryDecision::Deny(PolicyReason::ActionNotAllowed)
        );
        let cleanup_req = PolicyRequest {
            step_id: 6,
            action: PolicyAction::CleanupBypass,
            target: allowed_req.target,
            entry: None,
            expires_at: now,
        };
        assert_eq!(
            gate.admit_at(&mut state, cleanup_req, None, now + Duration::from_secs(10))
                .decision_at(now + Duration::from_secs(10)),
            BoundaryDecision::Allow
        );
    }

    #[test]
    fn recheck_picks_up_late_protected_entry_and_never_weakens_initial_deny() {
        let now = Instant::now();
        let gate = PolicyGate::new(BoundariesConfig::default(), 1).unwrap();
        let mut state = PolicyState::for_platform(EntryPlatform::Windows);
        let w = win("0x55", "notepad.exe");
        let text_req = PolicyRequest {
            step_id: 10,
            action: PolicyAction::Text,
            target: PolicyTarget {
                surface_id: 1,
                binding_id: 9,
                foreground: Some(w.clone()),
                hit: None,
                destination: None,
            },
            entry: Some(EntryEvidence {
                source: EntrySource::Uia,
                state: EntryState::Clear,
                window: Some(w.clone()),
                sampled_mono_us: 100,
                degraded_reason: None,
            }),
            expires_at: now + Duration::from_secs(1),
        };

        let bound = gate.admit_at(&mut state, text_req.clone(), None, now);
        assert_eq!(bound.decision_at(now), BoundaryDecision::Allow);

        // Another probe detects a password field at t=500 before dispatch.
        state
            .protected_entries
            .remember_protected(9, Some(w.clone()), 500);

        // Recheck against the stale t=100 clear evidence MUST deny with ProtectedEntry.
        assert_eq!(
            gate.recheck_on(&mut state, &bound, &text_req, None, now),
            Ok(BoundaryDecision::Deny(PolicyReason::ProtectedEntry))
        );

        // An initially denied decision can never become Allow on recheck even after clear evidence.
        let denied_bound = gate.admit_at(&mut state, text_req.clone(), None, now);
        assert_eq!(
            denied_bound.decision_at(now),
            BoundaryDecision::Deny(PolicyReason::ProtectedEntry)
        );
        let mut cleared_live = text_req;
        cleared_live.entry = Some(EntryEvidence {
            source: EntrySource::Uia,
            state: EntryState::Clear,
            window: Some(w),
            sampled_mono_us: 900,
            degraded_reason: None,
        });
        assert_eq!(
            gate.recheck_on(&mut state, &denied_bound, &cleared_live, None, now),
            Ok(BoundaryDecision::Deny(PolicyReason::ProtectedEntry))
        );
    }

    #[test]
    fn boundaries_config_validation_rejects_readonly_action_and_overflow_regions() {
        let mut cfg = BoundariesConfig::default();
        cfg.blocked_actions.push(ActionClass::ReadOnly);
        assert!(matches!(
            cfg.validate(),
            Err(PolicyConfigError::InvalidAction(_))
        ));

        let bad_region = BlockedRegion {
            display: "primary".into(),
            x: u32::MAX,
            y: 0,
            width: 10,
            height: 10,
        };
        assert!(matches!(
            bad_region.validate(),
            Err(PolicyConfigError::InvalidRegion(_))
        ));
    }
}
