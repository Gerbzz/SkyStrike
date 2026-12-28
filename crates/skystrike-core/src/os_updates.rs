//! GitHub Releases update discovery, manifest verification, self-install detection,
//! and quiet/manual update lifecycle coordination.
//!
//! Clean-room pure-Rust port of `opensky/app/updates.js`.
//!
//! # Security Properties
//! - Only strictly newer `MAJOR.MINOR.PATCH` releases (no drafts, no prereleases,
//!   no downgrades, no leading zeros, no unexpected asset names) are ever selected.
//! - Release page and generic feed URLs are always constructed from the configured
//!   GitHub repository rather than trusting renderer- or payload-supplied URLs.
//! - Auto-updater manifests are verified against the selected target filename (plus
//!   the macOS `.dmg` sibling when updating a `.zip` target) and strict 512-bit
//!   base64 SHA-512 digests before downloading.

use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default GitHub `owner/repo` slug used by OpenSky releases.
pub const DEFAULT_REPOSITORY: &str = "saadkamal/opensky";

/// Default human-facing GitHub Releases page URL.
pub const GITHUB_RELEASES_URL: &str = "https://github.com/saadkamal/opensky/releases";

/// Default GitHub Releases API catalog URL (`per_page=30`).
pub const GITHUB_CATALOG_URL: &str =
    "https://api.github.com/repos/saadkamal/opensky/releases?per_page=30";

/// Milliseconds in one day (`24 * 60 * 60 * 1000`), used for recurring update checks.
pub const DAY_MS: u64 = 24 * 60 * 60 * 1000;

/// Delay in milliseconds before the first automatic quiet check after launch (30 seconds).
pub const LAUNCH_CHECK_DELAY_MS: u64 = 30_000;

/// HTTP request timeout in milliseconds for GitHub Releases catalog queries (12 seconds).
pub const REQUEST_TIMEOUT_MS: u64 = 12_000;

/// HTTP `Accept` header sent to the GitHub Releases API.
pub const ACCEPT_GITHUB_JSON: &str = "application/vnd.github+json";

/// HTTP `User-Agent` header sent to the GitHub Releases API.
pub const USER_AGENT: &str = "Opensky-update-check";

/// Release asset filename prefix (`"Opensky-"`).
pub const ASSET_PREFIX: &str = "Opensky-";

/// Windows uninstaller filename checked beside the executable to detect an installed copy.
pub const WINDOWS_UNINSTALLER: &str = "Uninstall Opensky.exe";

const MAX_VERSION_DIGITS: usize = 8;

/// Errors returned by update discovery, manifest verification, and update lifecycle operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UpdateError {
    /// Release catalog data or current version string was invalid.
    #[error("Unexpected release data.")]
    UnexpectedReleaseData,

    /// Version string did not match strict `MAJOR.MINOR.PATCH` (up to 8 digits per component).
    #[error("Invalid semantic version: {0}")]
    InvalidVersion(String),

    /// Auto-updater manifest did not match the selected release target or had an invalid SHA-512.
    #[error("The update manifest does not match the release.")]
    ManifestMismatch,

    /// GitHub Releases API request failed or returned a non-OK status.
    #[error("Cannot reach GitHub Releases: {0}")]
    CatalogUnreachable(String),

    /// Auto-updater engine reported no update available for the selected feed URL.
    #[error("Update unavailable")]
    UpdateUnavailable,

    /// Auto-updater engine failed to download the update payload.
    #[error("Download failed: {0}")]
    DownloadFailed(String),

    /// Opening the external release URL in the system browser failed.
    #[error("Failed to open external URL: {0}")]
    OpenExternalFailed(String),
}

// ---------------------------------------------------------------------------
// Strict Semantic Version (MAJOR.MINOR.PATCH)
// ---------------------------------------------------------------------------

/// Strict `MAJOR.MINOR.PATCH` semantic version matching
/// `/^(0|[1-9]\d{0,7})\.(0|[1-9]\d{0,7})\.(0|[1-9]\d{0,7})$/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl Version {
    /// Constructs a [`Version`] directly from numeric components.
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parses a strict `MAJOR.MINOR.PATCH` string (no whitespace, no `v` prefix,
    /// no leading zeros, no prerelease/build suffix, at most 8 digits per segment).
    pub fn parse(input: &str) -> Result<Self, UpdateError> {
        let mut parts = input.split('.');
        let major = parse_version_segment(parts.next(), input)?;
        let minor = parse_version_segment(parts.next(), input)?;
        let patch = parse_version_segment(parts.next(), input)?;
        if parts.next().is_some() {
            return Err(UpdateError::InvalidVersion(input.to_owned()));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// Parses a `vMAJOR.MINOR.PATCH` GitHub release tag.
    #[must_use]
    pub fn parse_tag(tag: &str) -> Option<Self> {
        let rest = tag.strip_prefix('v')?;
        Self::parse(rest).ok()
    }

    /// Returns `true` iff `self` is strictly greater than `other`.
    #[must_use]
    pub const fn is_newer_than(self, other: Self) -> bool {
        if self.major != other.major {
            return self.major > other.major;
        }
        if self.minor != other.minor {
            return self.minor > other.minor;
        }
        self.patch > other.patch
    }
}

fn parse_version_segment(segment: Option<&str>, full: &str) -> Result<u32, UpdateError> {
    let seg = segment.ok_or_else(|| UpdateError::InvalidVersion(full.to_owned()))?;
    if seg.is_empty()
        || seg.len() > MAX_VERSION_DIGITS
        || !seg.bytes().all(|b| b.is_ascii_digit())
        || (seg.len() > 1 && seg.starts_with('0'))
    {
        return Err(UpdateError::InvalidVersion(full.to_owned()));
    }
    seg.parse::<u32>()
        .map_err(|_| UpdateError::InvalidVersion(full.to_owned()))
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl FromStr for Version {
    type Err = UpdateError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Returns `true` if `version` strictly matches `MAJOR.MINOR.PATCH`.
#[must_use]
pub fn is_valid_version(version: &str) -> bool {
    Version::parse(version).is_ok()
}

/// Returns `true` iff both `candidate` and `current` are valid strict versions and
/// `candidate > current`.
#[must_use]
pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (Version::parse(candidate), Version::parse(current)) {
        (Ok(after), Ok(before)) => after.is_newer_than(before),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Release Catalog Selection (`find_update`)
// ---------------------------------------------------------------------------

/// A single asset attached to a GitHub release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    #[serde(default)]
    pub state: Option<String>,
}

impl ReleaseAsset {
    /// Creates an uploaded release asset with the given filename.
    #[must_use]
    pub fn uploaded(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            state: Some("uploaded".to_owned()),
        }
    }

    /// Returns `true` when GitHub reports `state == "uploaded"`.
    #[must_use]
    pub fn is_uploaded(&self) -> bool {
        self.state.as_deref() == Some("uploaded")
    }
}

/// A GitHub Releases API record inspected by [`find_update`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseRecord {
    pub tag_name: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub assets: Vec<ReleaseAsset>,
}

/// A selected update candidate returned by [`find_update`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCandidate {
    /// Strict `MAJOR.MINOR.PATCH` version string (without leading `v`).
    pub version: String,
    /// Primary platform installer/archive asset filename.
    pub file: String,
    /// `true` iff both `file` and the platform's updater metadata YAML are uploaded.
    pub automatic: bool,
}

impl UpdateCandidate {
    /// Parses [`Self::version`] into a [`Version`].
    #[must_use]
    pub fn semver(&self) -> Option<Version> {
        Version::parse(&self.version).ok()
    }
}

/// Expected asset filenames for a specific `(version, platform, arch)` tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PlatformTargets {
    primary: String,
    manual: Option<String>,
    metadata: Cow<'static, str>,
}

fn platform_targets(version: &str, platform: &str, arch: &str) -> Option<PlatformTargets> {
    match platform {
        "darwin" | "macos" => Some(PlatformTargets {
            primary: format!("{ASSET_PREFIX}{version}-mac-{arch}.zip"),
            manual: Some(format!("{ASSET_PREFIX}{version}-mac-{arch}.dmg")),
            metadata: Cow::Borrowed("latest-mac.yml"),
        }),
        "win32" | "windows" => Some(PlatformTargets {
            primary: format!("{ASSET_PREFIX}{version}-win-{arch}-Setup.exe"),
            manual: None,
            metadata: Cow::Borrowed("latest.yml"),
        }),
        "linux" => {
            let metadata = if arch == "x64" {
                Cow::Borrowed("latest-linux.yml")
            } else {
                Cow::Owned(format!("latest-linux-{arch}.yml"))
            };
            Some(PlatformTargets {
                primary: format!("{ASSET_PREFIX}{version}-linux-{arch}.AppImage"),
                manual: Some(format!("{ASSET_PREFIX}{version}-linux-{arch}.tar.gz")),
                metadata,
            })
        }
        _ => None,
    }
}

/// Finds the highest strictly newer, published, non-prerelease GitHub release with an
/// uploaded asset matching `platform` and `arch`.
///
/// Mirrors `findUpdate(releases, current, platform, arch)` from `opensky/app/updates.js`:
/// - Returns [`UpdateError::UnexpectedReleaseData`] if `current` is not a strict `MAJOR.MINOR.PATCH`.
/// - Scans all releases because the newest release may target only one OS.
/// - Never offers a draft, prerelease, downgrade, same version, or differently named asset.
/// - Marks `automatic = true` only when both the primary asset and its updater metadata file
///   are uploaded.
pub fn find_update(
    releases: &[ReleaseRecord],
    current: &str,
    platform: &str,
    arch: &str,
) -> Result<Option<UpdateCandidate>, UpdateError> {
    let current_ver = Version::parse(current).map_err(|_| UpdateError::UnexpectedReleaseData)?;
    if !matches!(platform, "darwin" | "macos" | "win32" | "windows" | "linux") {
        return Ok(None);
    }
    let mut best: Option<(Version, UpdateCandidate)> = None;

    for release in releases {
        if release.draft || release.prerelease {
            continue;
        }
        let Some(version) = Version::parse_tag(&release.tag_name) else {
            continue;
        };
        let baseline = best.as_ref().map_or(current_ver, |(v, _)| *v);
        if !version.is_newer_than(baseline) {
            continue;
        }

        let version_str = version.to_string();
        let Some(targets) = platform_targets(&version_str, platform, arch) else {
            continue;
        };

        let mut has_primary = false;
        let mut has_manual = false;
        let mut has_metadata = false;
        for asset in &release.assets {
            if !asset.is_uploaded() {
                continue;
            }
            let name = asset.name.as_str();
            if name == targets.primary {
                has_primary = true;
            } else if targets.manual.as_deref() == Some(name) {
                has_manual = true;
            } else if name == targets.metadata.as_ref() {
                has_metadata = true;
            }
            if has_primary && has_metadata {
                break;
            }
        }
        if !has_primary && !has_manual {
            continue;
        }

        let automatic = has_primary && has_metadata;
        best = Some((
            version,
            UpdateCandidate {
                version: version_str,
                file: targets.primary,
                automatic,
            },
        ));
    }

    Ok(best.map(|(_, candidate)| candidate))
}

// ---------------------------------------------------------------------------
// Manifest Verification (`verify_manifest`)
// ---------------------------------------------------------------------------

/// A single file entry inside an `electron-updater` release manifest (`latest*.yml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    pub url: String,
    pub sha512: String,
}

/// Parsed `electron-updater` update info manifest verified before downloading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateManifest {
    pub version: String,
    pub files: Vec<ManifestFile>,
}

/// Returns `true` iff `digest` matches `/^[a-zA-Z0-9+/]{86}==$/` (standard base64 SHA-512).
#[must_use]
pub fn is_valid_sha512_base64(digest: &str) -> bool {
    let bytes = digest.as_bytes();
    if bytes.len() != 88 || &bytes[86..] != b"==" {
        return false;
    }
    bytes[..86]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

/// Verifies that `info` matches `target` before downloading any update artifact.
///
/// Mirrors `verifyManifest(info, target)` from `opensky/app/updates.js`:
/// - `info.version` must equal `target.version`.
/// - `info.files` must contain at least one entry whose `url` equals `target.file`.
/// - Every entry in `info.files` must reference either `target.file` or (for `.zip` targets)
///   its `.dmg` sibling, and must carry a valid base64 SHA-512 digest.
pub fn verify_manifest(info: &UpdateManifest, target: &UpdateCandidate) -> Result<(), UpdateError> {
    if info.version != target.version {
        return Err(UpdateError::ManifestMismatch);
    }
    let zip_stem = target.file.strip_suffix(".zip");
    let mut found_target = false;

    for file in &info.files {
        let is_target = file.url == target.file;
        let is_dmg_sibling =
            zip_stem.is_some_and(|stem| file.url.strip_suffix(".dmg") == Some(stem));
        if (!is_target && !is_dmg_sibling) || !is_valid_sha512_base64(&file.sha512) {
            return Err(UpdateError::ManifestMismatch);
        }
        if is_target {
            found_target = true;
        }
    }
    if !found_target {
        return Err(UpdateError::ManifestMismatch);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Self-Install Capability Check (`installs_itself`)
// ---------------------------------------------------------------------------

/// Runtime environment snapshot used to determine whether this copy can replace itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallEnv {
    /// Platform identifier (`"darwin"`, `"win32"`, `"linux"`, or Rust OS names).
    pub platform: String,
    /// Path to the currently running executable.
    pub exec_path: PathBuf,
    /// Value of the `APPIMAGE` environment variable on Linux, if set and non-empty.
    pub appimage: Option<PathBuf>,
}

impl InstallEnv {
    /// Captures the current process's platform, executable path, and `APPIMAGE` variable.
    #[must_use]
    pub fn current() -> Self {
        let platform = current_node_platform().to_owned();
        let exec_path = std::env::current_exe().unwrap_or_default();
        let appimage = std::env::var_os("APPIMAGE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self {
            platform,
            exec_path,
            appimage,
        }
    }
}

/// Returns the Node/Electron platform name (`"win32"`, `"darwin"`, `"linux"`) for the
/// current compilation target.
#[must_use]
pub const fn current_node_platform() -> &'static str {
    if cfg!(target_os = "windows") {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    }
}

/// Returns the Node/Electron architecture name (`"x64"`, `"arm64"`, …) for the
/// current compilation target.
#[must_use]
pub const fn current_node_arch() -> &'static str {
    match std::env::consts::ARCH.as_bytes() {
        b"x86_64" => "x64",
        b"aarch64" => "arm64",
        _ => std::env::consts::ARCH,
    }
}

/// Determines whether this copy can replace itself in place using live filesystem checks.
///
/// Mirrors `installsItself()` from `opensky/app/updates.js`:
/// - macOS: refuses `/Volumes/...` disk images and `/AppTranslocation/...` paths.
/// - Windows: requires `Uninstall Opensky.exe` beside the executable.
/// - Linux: requires `APPIMAGE` to be set and its parent directory to be writable.
#[must_use]
pub fn installs_itself(env: &InstallEnv) -> bool {
    installs_itself_with(env, |path| path.exists(), is_dir_writable)
}

/// Dependency-injected variant of [`installs_itself`] for deterministic unit testing.
#[must_use]
pub fn installs_itself_with<E, W>(env: &InstallEnv, exists: E, writable: W) -> bool
where
    E: FnOnce(&Path) -> bool,
    W: FnOnce(&Path) -> bool,
{
    match env.platform.as_str() {
        "darwin" | "macos" => {
            let text = env.exec_path.to_string_lossy();
            !text.starts_with("/Volumes/") && !text.contains("/AppTranslocation/")
        }
        "win32" | "windows" => {
            let dir = env.exec_path.parent().unwrap_or_else(|| Path::new(""));
            exists(&dir.join(WINDOWS_UNINSTALLER))
        }
        _ => {
            let Some(appimage) = env.appimage.as_deref() else {
                return false;
            };
            if appimage.as_os_str().is_empty() {
                return false;
            }
            let dir = appimage.parent().unwrap_or_else(|| Path::new(""));
            writable(dir)
        }
    }
}

fn is_dir_writable(dir: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(dir) else {
        return false;
    };
    !(!meta.is_dir() || meta.permissions().readonly())
}

// ---------------------------------------------------------------------------
// Updates Lifecycle Coordinator (`Updates`)
// ---------------------------------------------------------------------------

/// Replaces `{key}` placeholders in `template` using `values`.
#[must_use]
pub fn format_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = template.to_owned();
    for (key, value) in values {
        let placeholder = format!("{{{key}}}");
        out = out.replace(&placeholder, value);
    }
    out
}

/// Clamps and rounds a raw download progress percentage into `0..=100`, rejecting NaN/Inf.
#[must_use]
pub fn clamp_progress_percent(percent: f64) -> Option<u8> {
    if !percent.is_finite() {
        return None;
    }
    let rounded = percent.round().clamp(0.0, 100.0);
    Some(rounded as u8)
}

/// Request specification produced by [`Updates::latest`] for fetching GitHub Releases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogRequest {
    pub url: String,
    pub accept: String,
    pub user_agent: String,
    pub redirect_error: bool,
    pub timeout_ms: u64,
}

impl Default for CatalogRequest {
    fn default() -> Self {
        Self {
            url: GITHUB_CATALOG_URL.to_owned(),
            accept: ACCEPT_GITHUB_JSON.to_owned(),
            user_agent: USER_AGENT.to_owned(),
            redirect_error: true,
            timeout_ms: REQUEST_TIMEOUT_MS,
        }
    }
}

/// User confirmation dialog request passed to [`UpdateHost::ask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmPrompt {
    pub title: String,
    pub text: String,
    pub action: Option<String>,
}

/// Active timer plan returned by [`Updates::schedule`] when automatic checks are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulePlan {
    pub launch_delay_ms: u64,
    pub interval_ms: u64,
}

/// Configuration applied once when initializing the auto-updater engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdaterEngineConfig {
    pub auto_download: bool,
    pub auto_install_on_app_quit: bool,
    pub allow_downgrade: bool,
    pub allow_prerelease: bool,
    pub disable_differential_download: bool,
}

/// Generic feed URL descriptor passed to [`UpdaterEngine::set_feed_url`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenericFeedUrl {
    pub provider: String,
    pub url: String,
    pub use_multiple_range_request: bool,
}

/// Result returned by [`UpdaterEngine::check_for_updates`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineCheckResult {
    pub is_update_available: bool,
    pub update_info: Option<UpdateManifest>,
}

/// Host environment callbacks required by [`Updates`].
pub trait UpdateHost {
    /// Translates and interpolates a UI string. Defaults to English template substitution.
    fn translate(&self, text: &str, values: &[(&str, &str)]) -> String {
        format_template(text, values)
    }

    /// Fetches the GitHub Releases catalog JSON array.
    fn fetch_releases(
        &mut self,
        request: &CatalogRequest,
    ) -> Result<Vec<ReleaseRecord>, UpdateError>;

    /// Presents a confirmation or informational dialog and returns `true` if accepted.
    fn ask(&mut self, prompt: &ConfirmPrompt) -> bool;

    /// Opens `url` in the user's default browser.
    fn open_external(&mut self, url: &str) -> Result<(), UpdateError>;

    /// Returns `true` when an active session or task prevents restarting.
    fn is_busy(&self) -> bool;

    /// Hook invoked right before `quit_and_install` restarts the app.
    fn before_restart(&mut self) {}

    /// Reports update progress text (and optional `0..=100` percentage when non-quiet).
    fn on_progress(&mut self, _text: &str, _percent: Option<u8>) {}

    /// Notifies the UI that the pending bar offer changed.
    fn on_offered(&mut self, _offer: Option<&UpdateCandidate>) {}

    /// Notifies the host that a Linux AppImage filename changed during update.
    fn on_renamed(&mut self, _file: &str) {}

    /// Returns `true` if this installation can replace itself in place.
    fn installs_itself(&self) -> bool {
        installs_itself(&InstallEnv::current())
    }
}

/// Abstraction over the platform auto-updater backend (`electron-updater` in OpenSky).
pub trait UpdaterEngine {
    /// Applies one-time safety and download configuration to the engine.
    fn configure(&mut self, config: &UpdaterEngineConfig);

    /// Updates `autoInstallOnAppQuit` when the user toggles automatic updates.
    fn set_auto_install_on_app_quit(&mut self, enabled: bool);

    /// Points the generic feed at a specific release tag download directory.
    fn set_feed_url(&mut self, feed: &GenericFeedUrl);

    /// Fetches and parses the release manifest (`latest*.yml`) from the configured feed.
    fn check_for_updates(&mut self) -> Result<EngineCheckResult, UpdateError>;

    /// Downloads the verified update payload, invoking `on_progress` with raw percentages.
    fn download_update(&mut self, on_progress: &mut dyn FnMut(f64)) -> Result<(), UpdateError>;

    /// Quits the application and installs the downloaded update.
    fn quit_and_install(&mut self);
}

/// Static configuration for constructing an [`Updates`] coordinator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdatesConfig {
    pub current_version: String,
    pub is_packaged: bool,
    pub platform: String,
    pub arch: String,
    pub repository: String,
}

impl UpdatesConfig {
    /// Creates a configuration for `current_version` on the current host platform/arch
    /// targeting [`DEFAULT_REPOSITORY`].
    #[must_use]
    pub fn new(current_version: impl Into<String>, is_packaged: bool) -> Self {
        Self {
            current_version: current_version.into(),
            is_packaged,
            platform: current_node_platform().to_owned(),
            arch: current_node_arch().to_owned(),
            repository: DEFAULT_REPOSITORY.to_owned(),
        }
    }

    /// Returns the GitHub Releases index URL for [`Self::repository`].
    #[must_use]
    pub fn github_releases_url(&self) -> String {
        format!("https://github.com/{}/releases", self.repository)
    }

    /// Returns the GitHub Releases API catalog URL for [`Self::repository`].
    #[must_use]
    pub fn github_catalog_url(&self) -> String {
        format!(
            "https://api.github.com/repos/{}/releases?per_page=30",
            self.repository
        )
    }
}

/// Stateful coordinator managing scheduled quiet checks, manual checks, downloads,
/// offers, and safe restarts. Mirrors `class Updates` in `opensky/app/updates.js`.
#[derive(Debug)]
pub struct Updates<H, E> {
    config: UpdatesConfig,
    host: H,
    engine: E,
    enabled: bool,
    checking: bool,
    quiet: bool,
    offer: Option<UpdateCandidate>,
    ready: Option<UpdateCandidate>,
    getting: Option<String>,
    percent: Option<u8>,
    schedule_plan: Option<SchedulePlan>,
    updater_initialized: bool,
}

impl<H, E> Updates<H, E> {
    /// Creates a new [`Updates`] coordinator with the given config, host, and engine.
    #[must_use]
    pub fn new(config: UpdatesConfig, host: H, engine: E) -> Self {
        Self {
            config,
            host,
            engine,
            enabled: false,
            checking: false,
            quiet: false,
            offer: None,
            ready: None,
            getting: None,
            percent: None,
            schedule_plan: None,
            updater_initialized: false,
        }
    }

    /// Returns a reference to the underlying [`UpdatesConfig`].
    #[must_use]
    pub const fn config(&self) -> &UpdatesConfig {
        &self.config
    }

    /// Returns a reference to the host implementation.
    #[must_use]
    pub const fn host(&self) -> &H {
        &self.host
    }

    /// Returns a mutable reference to the host implementation.
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.host
    }

    /// Returns a reference to the updater engine.
    #[must_use]
    pub const fn engine(&self) -> &E {
        &self.engine
    }

    /// Returns a mutable reference to the updater engine.
    pub fn engine_mut(&mut self) -> &mut E {
        &mut self.engine
    }

    /// Returns whether automatic daily checks are currently enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns whether an update check is currently in flight.
    #[must_use]
    pub const fn is_checking(&self) -> bool {
        self.checking
    }

    /// Returns whether the active check is running quietly in the background.
    #[must_use]
    pub const fn is_quiet(&self) -> bool {
        self.quiet
    }

    /// Returns the currently proposed update offer shown in the bar, if any.
    #[must_use]
    pub const fn offer(&self) -> Option<&UpdateCandidate> {
        self.offer.as_ref()
    }

    /// Returns the downloaded update ready to install on restart, if any.
    #[must_use]
    pub const fn ready(&self) -> Option<&UpdateCandidate> {
        self.ready.as_ref()
    }

    /// Returns the active timer schedule plan, if automatic checks are scheduled.
    #[must_use]
    pub const fn schedule_plan(&self) -> Option<SchedulePlan> {
        self.schedule_plan
    }

    /// Returns `true` if the user has not yet been asked about automatic update checks
    /// (`choice` is `None`) and the app is packaged.
    #[must_use]
    pub const fn should_tell(&self, choice: Option<bool>) -> bool {
        choice.is_none() && self.config.is_packaged
    }

    /// Dismisses the currently displayed update offer without clearing a downloaded update.
    pub fn later(&mut self) {
        self.offer = None;
    }

    /// Computes the GitHub release page URL for `update` (or the base releases page when `None`).
    #[must_use]
    pub fn page_url(&self, update: Option<&UpdateCandidate>) -> String {
        let base = self.config.github_releases_url();
        match update {
            Some(u) => format!("{base}/tag/v{}", u.version),
            None => base,
        }
    }

    /// Stops any active update check timers. A downloaded update still installs on quit.
    pub fn close(&mut self) {
        self.schedule_plan = None;
    }
}

impl<H: UpdateHost, E: UpdaterEngine> Updates<H, E> {
    /// Schedules or cancels automatic daily update checks based on the saved user choice.
    ///
    /// Only `Some(true)` on a packaged build activates the 30-second launch check and
    /// 24-hour recurring interval.
    pub fn schedule(&mut self, choice: Option<bool>) -> Option<SchedulePlan> {
        self.close();
        self.enabled = choice == Some(true) && self.config.is_packaged;
        if self.updater_initialized {
            self.engine.set_auto_install_on_app_quit(self.enabled);
        }
        if !self.enabled {
            return None;
        }
        let plan = SchedulePlan {
            launch_delay_ms: LAUNCH_CHECK_DELAY_MS,
            interval_ms: DAY_MS,
        };
        self.schedule_plan = Some(plan);
        Some(plan)
    }

    /// Stores `update` as the current bar offer and notifies the host.
    pub fn propose(&mut self, update: Option<UpdateCandidate>) {
        self.offer = update;
        self.host.on_offered(self.offer.as_ref());
    }

    /// Opens the GitHub Releases page for `update` (or the releases index when `None`).
    pub fn open_release_page(
        &mut self,
        update: Option<&UpdateCandidate>,
    ) -> Result<(), UpdateError> {
        let url = self.page_url(update);
        self.host.open_external(&url)
    }

    /// Opens the GitHub Releases page for the currently offered update (or the releases index).
    pub fn open_offered_page(&mut self) -> Result<(), UpdateError> {
        let url = self.page_url(self.offer.as_ref());
        self.host.open_external(&url)
    }

    /// Queries the GitHub Releases API and selects the newest compatible release.
    pub fn latest(&mut self) -> Result<Option<UpdateCandidate>, UpdateError> {
        let request = CatalogRequest {
            url: self.config.github_catalog_url(),
            ..CatalogRequest::default()
        };
        let releases = self.host.fetch_releases(&request)?;
        find_update(
            &releases,
            &self.config.current_version,
            &self.config.platform,
            &self.config.arch,
        )
    }

    /// Shows a confirmation or informational dialog, returning `true` only when `action`
    /// is `Some` and the user accepted.
    pub fn confirm(&mut self, title: &str, text: &str, action: Option<&str>) -> bool {
        let prompt = ConfirmPrompt {
            title: title.to_owned(),
            text: text.to_owned(),
            action: action.map(|a| self.host.translate(a, &[])),
        };
        let accepted = self.host.ask(&prompt);
        action.is_some() && accepted
    }

    /// Returns `true` when the build is packaged, the release supports automatic updates,
    /// and this installation can replace itself in place.
    pub fn can_install(&self, update: &UpdateCandidate) -> bool {
        self.config.is_packaged && update.automatic && self.host.installs_itself()
    }

    /// Promotes an in-flight quiet check into a visible manual check, replaying current
    /// progress to the host. Returns `true` if a quiet check was promoted.
    pub fn promote_quiet_check(&mut self) -> bool {
        if !self.checking || !self.quiet {
            return false;
        }
        self.quiet = false;
        if self.getting.is_none() {
            let msg = self.host.translate("Checking for updates…", &[]);
            self.host.on_progress(&msg, None);
            return true;
        }
        let previous = self.percent;
        self.report(0);
        if let Some(p) = previous
            && p != 0
        {
            self.report(p);
        }
        true
    }

    /// Runs either a manual (`manual = true`) or quiet daily (`manual = false`) update check.
    ///
    /// Mirrors `Updates.prototype.check(manual = true)` in `opensky/app/updates.js`.
    pub fn check(&mut self, manual: bool) {
        if self.checking {
            if manual && self.quiet {
                self.promote_quiet_check();
            }
            return;
        }
        self.checking = true;
        self.quiet = !manual;
        if manual {
            let msg = self.host.translate("Checking for updates…", &[]);
            self.host.on_progress(&msg, None);
        }

        let result = self.run_check_inner();
        if result.is_err() && !self.quiet {
            self.failure();
        }

        self.checking = false;
        self.getting = None;
        self.host.on_progress("", None);
    }

    fn run_check_inner(&mut self) -> Result<(), UpdateError> {
        let update = match self.ready.clone() {
            Some(ready) => Some(ready),
            None => self.latest()?,
        };

        if self.quiet {
            let Some(u) = update.as_ref() else {
                return Ok(());
            };
            if !self.enabled {
                return Ok(());
            }
            if self.ready.is_none() {
                if !self.can_install(u) {
                    self.propose(Some(u.clone()));
                    return Ok(());
                }
                self.download(u)?;
                if self.quiet && !self.enabled {
                    return Ok(());
                }
                self.ready = Some(u.clone());
            }
            if self.quiet {
                self.propose(Some(u.clone()));
                return Ok(());
            }
        }

        // Manual check replaces any offer that is still waiting.
        self.offer = None;

        let Some(update) = update else {
            let title = self.host.translate("Opensky is up to date", &[]);
            let text = self.host.translate(
                "You’re running {version}. No newer compatible download is available.",
                &[("version", &self.config.current_version)],
            );
            self.confirm(&title, &text, None);
            return Ok(());
        };

        if self.ready.is_none() {
            let can_install = self.can_install(&update);
            let title = self.host.translate(
                "Opensky {version} is available",
                &[("version", &update.version)],
            );
            let body_template = if can_install {
                "Current version {version}. Download the update now? You’ll choose when to restart."
            } else {
                "Current version {version}. Open the release page to update this installation manually."
            };
            let text = self
                .host
                .translate(body_template, &[("version", &self.config.current_version)]);
            let action = if can_install {
                "Download update"
            } else {
                "View release"
            };
            if !self.confirm(&title, &text, Some(action)) {
                return Ok(());
            }
            if !can_install {
                self.open_release_page(Some(&update))?;
                return Ok(());
            }
            self.download(&update)?;
            self.ready = Some(update.clone());
        }

        if self.host.is_busy() {
            let title = self.host.translate("Update downloaded", &[]);
            let text = self.host.translate(
                "Stop what Opensky is doing, then check for updates again to restart.",
                &[],
            );
            self.confirm(&title, &text, None);
            return Ok(());
        }

        let title = self.host.translate(
            "Opensky {version} is ready",
            &[("version", &update.version)],
        );
        let text = self
            .host
            .translate("It restarts in a few seconds and keeps your settings.", &[]);
        if self.confirm(&title, &text, Some("Restart")) {
            // An updater error can clear the download while the dialog is open.
            if self.ready.as_ref() != Some(&update) {
                return Ok(());
            }
            self.restart();
        }
        Ok(())
    }

    /// Restarts the application to install [`Self::ready`], unless a session is active.
    pub fn restart(&mut self) {
        if self.ready.is_none() {
            return;
        }
        if self.host.is_busy() {
            let title = self.host.translate("A session is active", &[]);
            let text = self
                .host
                .translate("Stop the session before restarting.", &[]);
            self.confirm(&title, &text, None);
            return;
        }
        self.quiet = false;
        self.host.before_restart();
        self.engine.quit_and_install();
    }

    /// Displays the update failure prompt and opens the GitHub Releases page if requested.
    pub fn failure(&mut self) {
        let title = self.host.translate("Couldn’t complete the update", &[]);
        let text = self.host.translate(
            "Check your connection or download a release from GitHub.",
            &[],
        );
        if self.confirm(&title, &text, Some("View releases")) {
            let _ = self.open_release_page(None);
        }
    }

    /// Emits download progress for [`Self::getting`]. Quiet checks omit the numeric percent.
    pub fn report(&mut self, percent: u8) {
        self.percent = Some(percent);
        let version = self.getting.as_deref().unwrap_or("");
        let text = self
            .host
            .translate("Getting Opensky {version}", &[("version", version)]);
        if self.quiet {
            self.host.on_progress(&text, None);
        } else {
            self.host.on_progress(&text, Some(percent));
        }
    }

    /// Handles a raw `download-progress` percentage emitted by the updater engine.
    pub fn on_download_progress(&mut self, raw_percent: f64) {
        if let Some(clamped) = clamp_progress_percent(raw_percent) {
            self.report(clamped);
        }
    }

    /// Handles an `appimage-filename-updated` event emitted by the updater engine on Linux.
    pub fn on_appimage_filename_updated(&mut self, file: &str) {
        self.host.on_renamed(file);
    }

    /// Handles an asynchronous `error` event from the updater engine (e.g., Squirrel
    /// rejecting a signature after `quit_and_install`).
    pub fn on_engine_error(&mut self) {
        if self.ready.is_none() {
            return;
        }
        self.ready = None;
        if self.offer.is_some() {
            self.propose(None);
        }
        if !self.quiet {
            self.failure();
        }
    }

    /// Configures the engine if needed, verifies the release manifest, and downloads `update`.
    pub fn download(&mut self, update: &UpdateCandidate) -> Result<(), UpdateError> {
        if !self.updater_initialized {
            self.engine.configure(&UpdaterEngineConfig {
                auto_download: false,
                auto_install_on_app_quit: self.enabled,
                allow_downgrade: false,
                allow_prerelease: false,
                disable_differential_download: true,
            });
            self.updater_initialized = true;
        }

        let feed = GenericFeedUrl {
            provider: "generic".to_owned(),
            url: format!(
                "{}/download/v{}/",
                self.config.github_releases_url(),
                update.version
            ),
            use_multiple_range_request: false,
        };
        self.engine.set_feed_url(&feed);

        let check = self.engine.check_for_updates()?;
        if !check.is_update_available {
            return Err(UpdateError::UpdateUnavailable);
        }
        let manifest = check
            .update_info
            .as_ref()
            .ok_or(UpdateError::ManifestMismatch)?;
        verify_manifest(manifest, update)?;

        self.getting = Some(update.version.clone());
        self.report(0);

        let mut latest_percent = self.percent;
        let quiet = self.quiet;
        let version = update.version.clone();
        let host = &mut self.host;
        self.engine.download_update(&mut |raw_pct| {
            if let Some(clamped) = clamp_progress_percent(raw_pct) {
                latest_percent = Some(clamped);
                let text = host.translate("Getting Opensky {version}", &[("version", &version)]);
                if quiet {
                    host.on_progress(&text, None);
                } else {
                    host.on_progress(&text, Some(clamped));
                }
            }
        })?;
        self.percent = latest_percent;

        self.host.on_progress("", None);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_SHA512: &str =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/ABCDEFGHIJKLMNOPQRSTUV==";

    fn release(tag: &str, assets: &[(&str, &str)]) -> ReleaseRecord {
        ReleaseRecord {
            tag_name: tag.to_owned(),
            draft: false,
            prerelease: false,
            assets: assets
                .iter()
                .map(|(name, state)| ReleaseAsset {
                    name: (*name).to_owned(),
                    state: Some((*state).to_owned()),
                })
                .collect(),
        }
    }

    // -----------------------------------------------------------------------
    // Version parsing & comparison
    // -----------------------------------------------------------------------

    #[test]
    fn version_parsing_enforces_strict_semver() {
        assert_eq!(Version::parse("0.0.0"), Ok(Version::new(0, 0, 0)));
        assert_eq!(Version::parse("1.2.3"), Ok(Version::new(1, 2, 3)));
        assert_eq!(
            Version::parse("99999999.10.0"),
            Ok(Version::new(99_999_999, 10, 0))
        );

        for invalid in [
            "",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-beta.1",
            "1.2.3+build",
            " 1.2.3",
            "1.2.3 ",
            "100000000.0.0",
            "a.b.c",
        ] {
            assert!(!is_valid_version(invalid), "should reject {invalid:?}");
        }
    }

    #[test]
    fn is_newer_compares_numeric_components() {
        assert!(is_newer("1.2.4", "1.2.3"));
        assert!(is_newer("1.10.0", "1.9.9"));
        assert!(is_newer("2.0.0", "1.99.99"));
        assert!(!is_newer("1.2.3", "1.2.3"));
        assert!(!is_newer("1.2.2", "1.2.3"));
        assert!(!is_newer("1.2.3-rc1", "1.2.2"));
    }

    // -----------------------------------------------------------------------
    // find_update
    // -----------------------------------------------------------------------

    #[test]
    fn find_update_selects_windows_automatic_release() {
        let releases = vec![
            release(
                "v1.3.0",
                &[
                    ("Opensky-1.3.0-mac-arm64.zip", "uploaded"),
                    ("latest-mac.yml", "uploaded"),
                ],
            ),
            release(
                "v1.2.0",
                &[
                    ("Opensky-1.2.0-win-x64-Setup.exe", "uploaded"),
                    ("latest.yml", "uploaded"),
                ],
            ),
        ];
        let found = find_update(&releases, "1.1.0", "win32", "x64")
            .unwrap()
            .expect("should select v1.2.0 for win32");
        assert_eq!(found.version, "1.2.0");
        assert_eq!(found.file, "Opensky-1.2.0-win-x64-Setup.exe");
        assert!(found.automatic);
    }

    #[test]
    fn find_update_handles_macos_manual_dmg_and_linux_arch_metadata() {
        let releases = vec![release(
            "v2.0.0",
            &[
                ("Opensky-2.0.0-mac-arm64.dmg", "uploaded"),
                ("Opensky-2.0.0-linux-arm64.AppImage", "uploaded"),
                ("latest-linux-arm64.yml", "uploaded"),
                ("Opensky-2.0.0-linux-x64.tar.gz", "uploaded"),
            ],
        )];

        let mac = find_update(&releases, "1.0.0", "darwin", "arm64")
            .unwrap()
            .unwrap();
        assert_eq!(mac.file, "Opensky-2.0.0-mac-arm64.zip");
        assert!(!mac.automatic);

        let linux_arm = find_update(&releases, "1.0.0", "linux", "arm64")
            .unwrap()
            .unwrap();
        assert_eq!(linux_arm.file, "Opensky-2.0.0-linux-arm64.AppImage");
        assert!(linux_arm.automatic);

        let linux_x64 = find_update(&releases, "1.0.0", "linux", "x64")
            .unwrap()
            .unwrap();
        assert_eq!(linux_x64.file, "Opensky-2.0.0-linux-x64.AppImage");
        assert!(!linux_x64.automatic);
    }

    #[test]
    fn find_update_skips_drafts_prereleases_downgrades_and_unloaded_assets() {
        let mut draft = release(
            "v3.0.0",
            &[
                ("Opensky-3.0.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        );
        draft.draft = true;

        let mut pre = release(
            "v2.5.0",
            &[
                ("Opensky-2.5.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        );
        pre.prerelease = true;

        let starter = release("v2.0.0", &[("Opensky-2.0.0-win-x64-Setup.exe", "starter")]);

        let same = release(
            "v1.5.0",
            &[
                ("Opensky-1.5.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        );

        let found = find_update(&[draft, pre, starter, same], "1.5.0", "win32", "x64").unwrap();
        assert_eq!(found, None);

        let err = find_update(&[], "not-a-version", "win32", "x64").unwrap_err();
        assert_eq!(err, UpdateError::UnexpectedReleaseData);
    }

    // -----------------------------------------------------------------------
    // verify_manifest
    // -----------------------------------------------------------------------

    #[test]
    fn verify_manifest_accepts_primary_and_macos_dmg_sibling() {
        let target = UpdateCandidate {
            version: "1.4.0".to_owned(),
            file: "Opensky-1.4.0-mac-arm64.zip".to_owned(),
            automatic: true,
        };
        let manifest = UpdateManifest {
            version: "1.4.0".to_owned(),
            files: vec![
                ManifestFile {
                    url: "Opensky-1.4.0-mac-arm64.zip".to_owned(),
                    sha512: VALID_SHA512.to_owned(),
                },
                ManifestFile {
                    url: "Opensky-1.4.0-mac-arm64.dmg".to_owned(),
                    sha512: VALID_SHA512.to_owned(),
                },
            ],
        };
        assert_eq!(verify_manifest(&manifest, &target), Ok(()));
    }

    #[test]
    fn verify_manifest_rejects_mismatches_and_bad_sha512() {
        let target = UpdateCandidate {
            version: "1.4.0".to_owned(),
            file: "Opensky-1.4.0-win-x64-Setup.exe".to_owned(),
            automatic: true,
        };

        let wrong_version = UpdateManifest {
            version: "1.4.1".to_owned(),
            files: vec![ManifestFile {
                url: target.file.clone(),
                sha512: VALID_SHA512.to_owned(),
            }],
        };
        assert_eq!(
            verify_manifest(&wrong_version, &target),
            Err(UpdateError::ManifestMismatch)
        );

        let extra_file = UpdateManifest {
            version: "1.4.0".to_owned(),
            files: vec![
                ManifestFile {
                    url: target.file.clone(),
                    sha512: VALID_SHA512.to_owned(),
                },
                ManifestFile {
                    url: "evil.exe".to_owned(),
                    sha512: VALID_SHA512.to_owned(),
                },
            ],
        };
        assert_eq!(
            verify_manifest(&extra_file, &target),
            Err(UpdateError::ManifestMismatch)
        );

        let bad_hash = UpdateManifest {
            version: "1.4.0".to_owned(),
            files: vec![ManifestFile {
                url: target.file.clone(),
                sha512: "short==".to_owned(),
            }],
        };
        assert_eq!(
            verify_manifest(&bad_hash, &target),
            Err(UpdateError::ManifestMismatch)
        );
    }

    // -----------------------------------------------------------------------
    // installs_itself_with
    // -----------------------------------------------------------------------

    #[test]
    fn installs_itself_checks_platform_rules() {
        let mac_ok = InstallEnv {
            platform: "darwin".to_owned(),
            exec_path: PathBuf::from("/Applications/Opensky.app/Contents/MacOS/Opensky"),
            appimage: None,
        };
        assert!(installs_itself_with(&mac_ok, |_| false, |_| false));

        let mac_dmg = InstallEnv {
            platform: "darwin".to_owned(),
            exec_path: PathBuf::from("/Volumes/Opensky/Opensky.app/Contents/MacOS/Opensky"),
            appimage: None,
        };
        assert!(!installs_itself_with(&mac_dmg, |_| true, |_| true));

        let mac_translocated = InstallEnv {
            platform: "darwin".to_owned(),
            exec_path: PathBuf::from(
                "/private/var/folders/xx/AppTranslocation/abc/d/Opensky.app/Contents/MacOS/Opensky",
            ),
            appimage: None,
        };
        assert!(!installs_itself_with(&mac_translocated, |_| true, |_| true));

        let win = InstallEnv {
            platform: "win32".to_owned(),
            exec_path: PathBuf::from(r"C:\Program Files\Opensky\Opensky.exe"),
            appimage: None,
        };
        assert!(installs_itself_with(
            &win,
            |p| p.ends_with(WINDOWS_UNINSTALLER),
            |_| false
        ));
        assert!(!installs_itself_with(&win, |_| false, |_| true));

        let linux = InstallEnv {
            platform: "linux".to_owned(),
            exec_path: PathBuf::from("/tmp/.mount_opensky/opensky"),
            appimage: Some(PathBuf::from("/home/user/Apps/Opensky.AppImage")),
        };
        assert!(installs_itself_with(
            &linux,
            |_| false,
            |dir| dir == Path::new("/home/user/Apps")
        ));
        assert!(!installs_itself_with(&linux, |_| false, |_| false));

        let linux_no_env = InstallEnv {
            platform: "linux".to_owned(),
            exec_path: PathBuf::from("/usr/bin/opensky"),
            appimage: None,
        };
        assert!(!installs_itself_with(&linux_no_env, |_| true, |_| true));
    }

    // -----------------------------------------------------------------------
    // Updates coordinator tests
    // -----------------------------------------------------------------------

    struct MockHost {
        releases: Result<Vec<ReleaseRecord>, UpdateError>,
        ask_responses: Vec<bool>,
        prompts: Vec<ConfirmPrompt>,
        opened_urls: Vec<String>,
        progress_events: Vec<(String, Option<u8>)>,
        offered_events: Vec<Option<UpdateCandidate>>,
        renamed_files: Vec<String>,
        busy: bool,
        installs: bool,
        before_restart_count: usize,
    }

    impl Default for MockHost {
        fn default() -> Self {
            Self {
                releases: Ok(Vec::new()),
                ask_responses: Vec::new(),
                prompts: Vec::new(),
                opened_urls: Vec::new(),
                progress_events: Vec::new(),
                offered_events: Vec::new(),
                renamed_files: Vec::new(),
                busy: false,
                installs: false,
                before_restart_count: 0,
            }
        }
    }

    impl MockHost {
        fn new(releases: Vec<ReleaseRecord>) -> Self {
            Self {
                releases: Ok(releases),
                installs: true,
                ..Self::default()
            }
        }
    }

    impl UpdateHost for MockHost {
        fn fetch_releases(
            &mut self,
            _request: &CatalogRequest,
        ) -> Result<Vec<ReleaseRecord>, UpdateError> {
            self.releases.clone()
        }

        fn ask(&mut self, prompt: &ConfirmPrompt) -> bool {
            self.prompts.push(prompt.clone());
            if self.ask_responses.is_empty() {
                false
            } else {
                self.ask_responses.remove(0)
            }
        }

        fn open_external(&mut self, url: &str) -> Result<(), UpdateError> {
            self.opened_urls.push(url.to_owned());
            Ok(())
        }

        fn is_busy(&self) -> bool {
            self.busy
        }

        fn before_restart(&mut self) {
            self.before_restart_count += 1;
        }

        fn on_progress(&mut self, text: &str, percent: Option<u8>) {
            self.progress_events.push((text.to_owned(), percent));
        }

        fn on_offered(&mut self, offer: Option<&UpdateCandidate>) {
            self.offered_events.push(offer.cloned());
        }

        fn on_renamed(&mut self, file: &str) {
            self.renamed_files.push(file.to_owned());
        }

        fn installs_itself(&self) -> bool {
            self.installs
        }
    }

    #[derive(Default)]
    struct MockEngine {
        config: Option<UpdaterEngineConfig>,
        auto_install_on_quit: Option<bool>,
        feeds: Vec<GenericFeedUrl>,
        check_result: Option<Result<EngineCheckResult, UpdateError>>,
        progress_samples: Vec<f64>,
        download_error: Option<UpdateError>,
        quit_and_install_count: usize,
    }

    impl UpdaterEngine for MockEngine {
        fn configure(&mut self, config: &UpdaterEngineConfig) {
            self.config = Some(*config);
            self.auto_install_on_quit = Some(config.auto_install_on_app_quit);
        }

        fn set_auto_install_on_app_quit(&mut self, enabled: bool) {
            self.auto_install_on_quit = Some(enabled);
        }

        fn set_feed_url(&mut self, feed: &GenericFeedUrl) {
            self.feeds.push(feed.clone());
        }

        fn check_for_updates(&mut self) -> Result<EngineCheckResult, UpdateError> {
            self.check_result
                .clone()
                .unwrap_or(Err(UpdateError::UpdateUnavailable))
        }

        fn download_update(&mut self, on_progress: &mut dyn FnMut(f64)) -> Result<(), UpdateError> {
            for &pct in &self.progress_samples {
                on_progress(pct);
            }
            if let Some(err) = &self.download_error {
                return Err(err.clone());
            }
            Ok(())
        }

        fn quit_and_install(&mut self) {
            self.quit_and_install_count += 1;
        }
    }

    fn make_win_updates(
        releases: Vec<ReleaseRecord>,
        manifest_version: &str,
        manifest_file: &str,
    ) -> Updates<MockHost, MockEngine> {
        let config = UpdatesConfig {
            current_version: "1.0.0".to_owned(),
            is_packaged: true,
            platform: "win32".to_owned(),
            arch: "x64".to_owned(),
            repository: DEFAULT_REPOSITORY.to_owned(),
        };
        let host = MockHost::new(releases);
        let engine = MockEngine {
            check_result: Some(Ok(EngineCheckResult {
                is_update_available: true,
                update_info: Some(UpdateManifest {
                    version: manifest_version.to_owned(),
                    files: vec![ManifestFile {
                        url: manifest_file.to_owned(),
                        sha512: VALID_SHA512.to_owned(),
                    }],
                }),
            })),
            progress_samples: vec![12.4, f64::NAN, 100.2],
            ..MockEngine::default()
        };
        Updates::new(config, host, engine)
    }

    #[test]
    fn schedule_and_should_tell_respect_packaged_flag() {
        let mut updates = make_win_updates(vec![], "1.1.0", "Opensky-1.1.0-win-x64-Setup.exe");
        assert!(updates.should_tell(None));
        assert!(!updates.should_tell(Some(true)));
        assert!(!updates.should_tell(Some(false)));

        let plan = updates.schedule(Some(true)).expect("should schedule");
        assert_eq!(plan.launch_delay_ms, LAUNCH_CHECK_DELAY_MS);
        assert_eq!(plan.interval_ms, DAY_MS);
        assert!(updates.is_enabled());

        assert_eq!(updates.schedule(Some(false)), None);
        assert!(!updates.is_enabled());
    }

    #[test]
    fn quiet_check_downloads_and_proposes_offer_silently() {
        let releases = vec![release(
            "v1.1.0",
            &[
                ("Opensky-1.1.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        )];
        let mut updates = make_win_updates(releases, "1.1.0", "Opensky-1.1.0-win-x64-Setup.exe");
        updates.schedule(Some(true));
        updates.check(false);

        assert!(updates.host().prompts.is_empty());
        assert_eq!(updates.ready().map(|u| u.version.as_str()), Some("1.1.0"));
        assert_eq!(updates.offer().map(|u| u.version.as_str()), Some("1.1.0"));
        assert_eq!(updates.host().offered_events.len(), 1);
        // Quiet progress never includes numeric percent.
        assert!(
            updates
                .host()
                .progress_events
                .iter()
                .all(|(_, pct)| pct.is_none())
        );
        assert_eq!(
            updates.engine().config,
            Some(UpdaterEngineConfig {
                auto_download: false,
                auto_install_on_app_quit: true,
                allow_downgrade: false,
                allow_prerelease: false,
                disable_differential_download: true,
            })
        );
    }

    #[test]
    fn manual_check_downloads_and_restarts_when_accepted() {
        let releases = vec![release(
            "v1.1.0",
            &[
                ("Opensky-1.1.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        )];
        let mut updates = make_win_updates(releases, "1.1.0", "Opensky-1.1.0-win-x64-Setup.exe");
        updates.host_mut().ask_responses = vec![true, true];
        updates.check(true);

        assert_eq!(updates.host().prompts.len(), 2);
        assert_eq!(
            updates.host().prompts[0].title,
            "Opensky 1.1.0 is available"
        );
        assert_eq!(updates.host().prompts[1].title, "Opensky 1.1.0 is ready");
        assert_eq!(updates.host().before_restart_count, 1);
        assert_eq!(updates.engine().quit_and_install_count, 1);
        assert!(
            updates
                .host()
                .progress_events
                .iter()
                .any(|(text, pct)| text == "Getting Opensky 1.1.0" && *pct == Some(12))
        );
        assert!(
            updates
                .host()
                .progress_events
                .iter()
                .any(|(text, pct)| text == "Getting Opensky 1.1.0" && *pct == Some(100))
        );
    }

    #[test]
    fn manual_check_opens_release_page_when_not_self_installable() {
        let releases = vec![release(
            "v1.2.0",
            &[
                ("Opensky-1.2.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        )];
        let mut updates = make_win_updates(releases, "1.2.0", "Opensky-1.2.0-win-x64-Setup.exe");
        updates.host_mut().installs = false;
        updates.host_mut().ask_responses = vec![true];
        updates.check(true);

        assert_eq!(
            updates.host().opened_urls,
            vec!["https://github.com/saadkamal/opensky/releases/tag/v1.2.0"]
        );
        assert!(updates.ready().is_none());
    }

    #[test]
    fn busy_session_blocks_restart_and_engine_error_clears_ready() {
        let releases = vec![release(
            "v1.1.0",
            &[
                ("Opensky-1.1.0-win-x64-Setup.exe", "uploaded"),
                ("latest.yml", "uploaded"),
            ],
        )];
        let mut updates = make_win_updates(releases, "1.1.0", "Opensky-1.1.0-win-x64-Setup.exe");
        updates.schedule(Some(true));
        updates.check(false);

        updates.host_mut().busy = true;
        updates.restart();
        assert_eq!(updates.engine().quit_and_install_count, 0);
        assert_eq!(
            updates.host().prompts.last().unwrap().title,
            "A session is active"
        );

        // Engine error clears both ready and offer.
        updates.on_engine_error();
        assert!(updates.ready().is_none());
        assert!(updates.offer().is_none());
    }

    #[test]
    fn manual_failure_offers_releases_index_page() {
        let mut updates = make_win_updates(vec![], "1.1.0", "Opensky-1.1.0-win-x64-Setup.exe");
        updates.host_mut().releases = Err(UpdateError::CatalogUnreachable("offline".to_owned()));
        updates.host_mut().ask_responses = vec![true];
        updates.check(true);

        assert_eq!(updates.host().prompts.len(), 1);
        assert_eq!(
            updates.host().prompts[0].title,
            "Couldn’t complete the update"
        );
        assert_eq!(
            updates.host().opened_urls,
            vec!["https://github.com/saadkamal/opensky/releases"]
        );
    }

    #[test]
    fn clamp_progress_percent_handles_edge_values() {
        assert_eq!(clamp_progress_percent(f64::NAN), None);
        assert_eq!(clamp_progress_percent(f64::INFINITY), None);
        assert_eq!(clamp_progress_percent(-5.0), Some(0));
        assert_eq!(clamp_progress_percent(42.6), Some(43));
        assert_eq!(clamp_progress_percent(150.0), Some(100));
    }
}
