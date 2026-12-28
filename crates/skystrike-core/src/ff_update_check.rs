//! GitHub Releases SemVer update checker, manifest verifier, and update lifecycle coordinator
//! for `Gerbzz/SkyStrike`.
//!
//! Clean-room pure-Rust rewrite combining:
//! - Freefall's `UpdateCheck.swift` (strict SemVer comparison, CLI JSON outcome & progress
//!   parsing, daily opt-in check gating, post-check UI action routing, and active-task install
//!   gating), and
//! - Opensky's `updates.js` (GitHub Releases catalog selection with OS/arch asset matching,
//!   anti-downgrade / anti-prerelease enforcement, SHA-512 updater manifest verification,
//!   self-install capability detection, and quiet-vs-manual update coordination).
//!
//! # Security Properties
//! - Only strictly newer `MAJOR.MINOR.PATCH` releases (no leading zeros, no prereleases, no
//!   drafts, no downgrades, no same-version reinstalls) are ever offered.
//! - Release page and download URLs are synthesized from [`UpdateFeed`] rather than trusting
//!   arbitrary renderer- or payload-supplied URLs, and [`UpdateFeed::validate_url`] pins every
//!   request and redirect to HTTPS on approved GitHub hosts (or loopback for local test feeds).
//! - Both schema-1 signed manifests (`skystrike-update.json`) and electron-updater SHA-512
//!   manifests (`latest*.yml`) are validated strictly before any download or restart.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default GitHub `owner/repo` slug for SkyStrike releases.
pub const DEFAULT_REPOSITORY: &str = "Gerbzz/SkyStrike";

/// Default filename prefix for SkyStrike release assets.
pub const DEFAULT_ASSET_PREFIX: &str = "SkyStrike";

/// Default GitHub REST API origin.
pub const GITHUB_API_BASE: &str = "https://api.github.com";

/// Default GitHub web/download origin.
pub const GITHUB_DOWNLOAD_BASE: &str = "https://github.com";

/// Canonical human-facing GitHub Releases page for `Gerbzz/SkyStrike`.
pub const GITHUB_RELEASES_URL: &str = "https://github.com/Gerbzz/SkyStrike/releases";

/// Canonical GitHub Releases API catalog endpoint for `Gerbzz/SkyStrike`.
pub const GITHUB_RELEASES_API_URL: &str =
    "https://api.github.com/repos/Gerbzz/SkyStrike/releases?per_page=30";

/// HTTP `Accept` header sent to the GitHub Releases REST API.
pub const ACCEPT_GITHUB_JSON: &str = "application/vnd.github+json";

/// HTTP `User-Agent` header sent on update checks (contains no user or machine identifier).
pub const USER_AGENT: &str = "SkyStrike-update-check";

/// Signed update manifest asset filename.
pub const MANIFEST_NAME: &str = "skystrike-update.json";

/// Detached Ed25519 signature asset filename for [`MANIFEST_NAME`].
pub const SIGNATURE_NAME: &str = "skystrike-update.json.sig";

/// Approved GitHub hosts for release catalog queries, manifests, and binary redirects.
pub const ALLOWED_GITHUB_HOSTS: &[&str] = &[
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

/// Minimum interval between automatic daily update checks (24 hours).
pub const DAILY_CHECK_INTERVAL_SECS: u64 = 24 * 60 * 60;

/// Startup delay before the first automatic quiet check (30 seconds).
pub const LAUNCH_CHECK_DELAY_SECS: u64 = 30;

/// Default HTTP request timeout in seconds.
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 12;

/// Default CLI update-check subprocess timeout in seconds.
pub const DEFAULT_CHECK_TIMEOUT_SECS: u64 = 60;

/// Default update download timeout in seconds (30 minutes).
pub const DEFAULT_DOWNLOAD_TIMEOUT_SECS: u64 = 1800;

/// Hard byte ceiling for the GitHub Releases API response (4 MiB).
pub const MAX_API_BYTES: usize = 4 * 1024 * 1024;

/// Hard byte ceiling for a signed manifest JSON file (64 KiB).
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;

/// Hard byte ceiling for a detached signature file (4 KiB).
pub const MAX_SIGNATURE_BYTES: usize = 4 * 1024;

/// Hard byte ceiling for a single release installer asset (2 GiB).
pub const MAX_ASSET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum number of HTTP redirects followed while fetching an asset.
pub const MAX_REDIRECTS: usize = 5;

/// User-facing fallback message when update checker output cannot be parsed.
pub const UNREADABLE_ANSWER: &str =
    "SkyStrike could not read the update check's answer. Try again later.";

/// User-facing message displayed when a restart is requested while a task is active.
pub const STOP_TASK_FIRST: &str =
    "Stop the current task first. SkyStrike restarts to install the update.";

const MAX_SEMVER_DIGITS: usize = 8;
const MAX_JSON_DEPTH: usize = 64;

/// Structured error returned by update parsing, validation, and selection routines.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UpdateError {
    /// A version string did not match strict `MAJOR.MINOR.PATCH`.
    #[error("'{0}' is not a valid semantic version like 1.2.3")]
    InvalidVersion(String),

    /// A URL string was malformed or missing a host/scheme.
    #[error("malformed update URL: {0}")]
    InvalidUrl(String),

    /// A request or redirect targeted a disallowed scheme, host, or credentialed URL.
    #[error("refused update URL '{url}': {reason}")]
    DisallowedHost { url: String, reason: String },

    /// JSON input failed lexical or syntactic parsing.
    #[error("invalid JSON payload: {0}")]
    InvalidJson(String),

    /// GitHub Releases payload was not a JSON array or had an unexpected structure.
    #[error("unexpected release data: {0}")]
    UnexpectedReleaseData(String),

    /// Auto-updater manifest did not match the selected release target or had invalid SHA-512.
    #[error("the update manifest does not match the release: {0}")]
    ManifestMismatch(String),

    /// Signed update manifest failed schema or field validation.
    #[error("the update manifest is not valid: {0}")]
    InvalidManifest(String),

    /// A candidate version was not strictly newer than the running version.
    #[error("refused non-newer update {candidate} (current is {current})")]
    DowngradeRefused { current: String, candidate: String },

    /// Non-200 HTTP status returned by GitHub Releases.
    #[error("{message} (HTTP {status})")]
    HttpStatus { status: u16, message: String },

    /// Unknown or unsupported OS/architecture combination.
    #[error("unsupported platform: {0}")]
    UnsupportedPlatform(String),
}

// ---------------------------------------------------------------------------
// Strict SemVer
// ---------------------------------------------------------------------------

/// Strict `MAJOR.MINOR.PATCH` semantic version (no `v` prefix, no leading zeros, no suffix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl SemVer {
    /// Constructs a [`SemVer`] directly from numeric components.
    #[inline]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parses a strict `MAJOR.MINOR.PATCH` version string (trimming surrounding whitespace).
    ///
    /// Rejects `v` prefixes, prerelease suffixes, build metadata, leading zeros (`01`), empty
    /// segments, non-ASCII digits, and segments exceeding 8 digits.
    pub fn parse(text: &str) -> Result<Self, UpdateError> {
        let trimmed = text.trim();
        let mut parts = trimmed.split('.');
        let major = parse_semver_part(parts.next(), text)?;
        let minor = parse_semver_part(parts.next(), text)?;
        let patch = parse_semver_part(parts.next(), text)?;
        if parts.next().is_some() {
            return Err(UpdateError::InvalidVersion(text.to_string()));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// Parses a release tag formatted strictly as `vMAJOR.MINOR.PATCH`.
    ///
    /// Unlike [`SemVer::parse`], surrounding whitespace inside the tag is rejected.
    pub fn parse_tag(tag: &str) -> Option<Self> {
        let rest = tag.strip_prefix('v')?;
        if rest != rest.trim() {
            return None;
        }
        Self::parse(rest).ok()
    }

    /// Formats this version as a GitHub release tag (`vMAJOR.MINOR.PATCH`).
    pub fn tag(self) -> String {
        format!("v{self}")
    }

    /// Returns `true` iff `self` is strictly greater than `current`.
    #[inline]
    pub const fn is_newer_than(self, current: Self) -> bool {
        if self.major != current.major {
            return self.major > current.major;
        }
        if self.minor != current.minor {
            return self.minor > current.minor;
        }
        self.patch > current.patch
    }
}

fn parse_semver_part(part: Option<&str>, full: &str) -> Result<u32, UpdateError> {
    let p = part.ok_or_else(|| UpdateError::InvalidVersion(full.to_string()))?;
    if p.is_empty()
        || p.len() > MAX_SEMVER_DIGITS
        || !p.bytes().all(|b| b.is_ascii_digit())
        || (p.len() > 1 && p.starts_with('0'))
    {
        return Err(UpdateError::InvalidVersion(full.to_string()));
    }
    p.parse::<u32>()
        .map_err(|_| UpdateError::InvalidVersion(full.to_string()))
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl FromStr for SemVer {
    type Err = UpdateError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Returns `true` only when both `candidate` and `current` are valid `MAJOR.MINOR.PATCH`
/// versions and `candidate > current`. Never allows a downgrade or same-version reinstall.
pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (SemVer::parse(candidate), SemVer::parse(current)) {
        (Ok(cand), Ok(curr)) => cand > curr,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Target Platform & Expected Asset Naming
// ---------------------------------------------------------------------------

/// Supported desktop OS and CPU architecture targets for release asset resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TargetPlatform {
    WindowsX64,
    WindowsArm64,
    MacosArm64,
    MacosX64,
    LinuxX64,
    LinuxArm64,
}

/// Expected release filenames for a specific platform and version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformAssetPattern {
    /// Primary installer or auto-updatable archive filename.
    pub primary_file: String,
    /// Manual download fallback filename (e.g. `.dmg` on macOS, `.tar.gz` on Linux).
    pub manual_file: String,
    /// Auto-updater metadata filename (e.g. `latest.yml`, `latest-mac.yml`).
    pub metadata_file: String,
}

impl TargetPlatform {
    /// Detects the compiled host's [`TargetPlatform`] via `std::env::consts`.
    pub fn current() -> Option<Self> {
        Self::from_os_arch(std::env::consts::OS, std::env::consts::ARCH)
    }

    /// Maps Rust (`windows`, `macos`, `linux`, `x86_64`, `aarch64`) or Node/Electron
    /// (`win32`, `darwin`, `linux`, `x64`, `arm64`) platform pairs into a [`TargetPlatform`].
    pub fn from_os_arch(os: &str, arch: &str) -> Option<Self> {
        let os_t = os.trim();
        let arch_t = arch.trim();
        let is_x64 = arch_t.eq_ignore_ascii_case("x86_64")
            || arch_t.eq_ignore_ascii_case("x64")
            || arch_t.eq_ignore_ascii_case("amd64");
        let is_arm64 =
            arch_t.eq_ignore_ascii_case("aarch64") || arch_t.eq_ignore_ascii_case("arm64");
        if os_t.eq_ignore_ascii_case("windows") || os_t.eq_ignore_ascii_case("win32") {
            if is_x64 {
                Some(Self::WindowsX64)
            } else if is_arm64 {
                Some(Self::WindowsArm64)
            } else {
                None
            }
        } else if os_t.eq_ignore_ascii_case("macos") || os_t.eq_ignore_ascii_case("darwin") {
            if is_arm64 {
                Some(Self::MacosArm64)
            } else if is_x64 {
                Some(Self::MacosX64)
            } else {
                None
            }
        } else if os_t.eq_ignore_ascii_case("linux") {
            if is_x64 {
                Some(Self::LinuxX64)
            } else if is_arm64 {
                Some(Self::LinuxArm64)
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Canonical Freefall/SkyStrike platform identifier used in CLI flags and signed manifests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsX64 => "windows-x64",
            Self::WindowsArm64 => "windows-arm64",
            Self::MacosArm64 => "macos-arm64",
            Self::MacosX64 => "macos-x64",
            Self::LinuxX64 => "linux-x86_64",
            Self::LinuxArm64 => "linux-arm64",
        }
    }

    /// Short OS identifier used in release artifact names (`win`, `mac`, `linux`).
    pub const fn os_key(self) -> &'static str {
        match self {
            Self::WindowsX64 | Self::WindowsArm64 => "win",
            Self::MacosArm64 | Self::MacosX64 => "mac",
            Self::LinuxX64 | Self::LinuxArm64 => "linux",
        }
    }

    /// Short architecture identifier used in release artifact names (`x64`, `arm64`).
    pub const fn arch_key(self) -> &'static str {
        match self {
            Self::WindowsX64 | Self::MacosX64 | Self::LinuxX64 => "x64",
            Self::WindowsArm64 | Self::MacosArm64 | Self::LinuxArm64 => "arm64",
        }
    }

    /// Returns the expected primary, manual, and metadata filenames for `prefix` and `version`.
    pub fn expected_assets(self, prefix: &str, version: SemVer) -> PlatformAssetPattern {
        let arch = self.arch_key();
        let stem = format!("{prefix}-{version}");
        match self {
            Self::WindowsX64 | Self::WindowsArm64 => {
                let primary = format!("{stem}-win-{arch}-Setup.exe");
                PlatformAssetPattern {
                    manual_file: primary.clone(),
                    primary_file: primary,
                    metadata_file: "latest.yml".to_string(),
                }
            }
            Self::MacosArm64 | Self::MacosX64 => PlatformAssetPattern {
                primary_file: format!("{stem}-mac-{arch}.zip"),
                manual_file: format!("{stem}-mac-{arch}.dmg"),
                metadata_file: "latest-mac.yml".to_string(),
            },
            Self::LinuxX64 => PlatformAssetPattern {
                primary_file: format!("{stem}-linux-x64.AppImage"),
                manual_file: format!("{stem}-linux-x64.tar.gz"),
                metadata_file: "latest-linux.yml".to_string(),
            },
            Self::LinuxArm64 => PlatformAssetPattern {
                primary_file: format!("{stem}-linux-arm64.AppImage"),
                manual_file: format!("{stem}-linux-arm64.tar.gz"),
                metadata_file: "latest-linux-arm64.yml".to_string(),
            },
        }
    }
}

impl fmt::Display for TargetPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Update Feed & URL Pinning
// ---------------------------------------------------------------------------

/// Configuration for the GitHub Releases feed and its allowed hosts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateFeed {
    /// GitHub `owner/repo` slug (defaults to `Gerbzz/SkyStrike`).
    pub repo: String,
    /// REST API base URL (defaults to `https://api.github.com`).
    pub api_base: String,
    /// Web and release asset download base URL (defaults to `https://github.com`).
    pub download_base: String,
    /// Lowercase host (or `host:port`) allowlist enforced on every request and redirect.
    pub allowed_hosts: Vec<String>,
    /// When `true`, only `https://` URLs are permitted.
    pub require_https: bool,
    /// Number of releases requested per API page (clamped to `1..=100`).
    pub per_page: u8,
    /// Release asset filename prefix (defaults to `"SkyStrike"`).
    pub asset_prefix: String,
}

impl Default for UpdateFeed {
    fn default() -> Self {
        Self::for_repo(DEFAULT_REPOSITORY)
    }
}

impl UpdateFeed {
    /// Creates a standard HTTPS GitHub Releases feed for `repo` (e.g. `"Gerbzz/SkyStrike"`).
    pub fn for_repo(repo: impl Into<String>) -> Self {
        Self {
            repo: repo.into(),
            api_base: GITHUB_API_BASE.to_string(),
            download_base: GITHUB_DOWNLOAD_BASE.to_string(),
            allowed_hosts: ALLOWED_GITHUB_HOSTS
                .iter()
                .map(|h| (*h).to_string())
                .collect(),
            require_https: true,
            per_page: 30,
            asset_prefix: DEFAULT_ASSET_PREFIX.to_string(),
        }
    }

    /// Overrides the asset filename prefix (builder-style).
    pub fn with_asset_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.asset_prefix = prefix.into();
        self
    }

    /// Creates a loopback-only HTTP test feed (e.g. `http://127.0.0.1:8080`).
    ///
    /// Refuses any non-loopback host, missing port, or unexpected scheme.
    pub fn loopback(base_url: &str, repo: impl Into<String>) -> Result<Self, UpdateError> {
        let trimmed = base_url.trim_end_matches('/');
        let parsed = parse_url_parts(trimmed)?;
        if parsed.scheme != "http"
            || !parsed.userinfo.is_empty()
            || parsed.port.is_none()
            || !is_loopback_host(&parsed.host)
        {
            return Err(UpdateError::DisallowedHost {
                url: base_url.to_string(),
                reason: "loopback test feed must be http://<loopback>:<port>".to_string(),
            });
        }
        let netloc = parsed.netloc();
        let root = format!("http://{netloc}");
        Ok(Self {
            repo: repo.into(),
            api_base: format!("{root}/api"),
            download_base: root,
            allowed_hosts: vec![netloc],
            require_https: false,
            per_page: 30,
            asset_prefix: DEFAULT_ASSET_PREFIX.to_string(),
        })
    }

    /// URL of the GitHub Releases API catalog endpoint.
    pub fn releases_api_url(&self) -> String {
        let count = self.per_page.clamp(1, 100);
        format!(
            "{}/repos/{}/releases?per_page={count}",
            self.api_base.trim_end_matches('/'),
            self.repo
        )
    }

    /// URL of the human-readable releases index page.
    pub fn releases_page_url(&self) -> String {
        format!(
            "{}/{}/releases",
            self.download_base.trim_end_matches('/'),
            self.repo
        )
    }

    /// URL of a specific release tag page (`.../releases/tag/vX.Y.Z`).
    pub fn release_tag_url(&self, version: SemVer) -> String {
        format!("{}/tag/{}", self.releases_page_url(), version.tag())
    }

    /// Direct download URL for a named asset under `tag`.
    pub fn asset_download_url(&self, tag: &str, asset_name: &str) -> String {
        format!(
            "{}/{}/releases/download/{tag}/{asset_name}",
            self.download_base.trim_end_matches('/'),
            self.repo
        )
    }

    /// Generic updater feed base URL (`.../releases/download/vX.Y.Z/`).
    pub fn generic_feed_url(&self, version: SemVer) -> String {
        format!(
            "{}/{}/releases/download/{}/",
            self.download_base.trim_end_matches('/'),
            self.repo,
            version.tag()
        )
    }

    /// Returns the minimal privacy-preserving headers sent to the GitHub Releases API.
    pub const fn request_headers(&self) -> [(&'static str, &'static str); 2] {
        [("Accept", ACCEPT_GITHUB_JSON), ("User-Agent", USER_AGENT)]
    }

    /// Validates that `url` uses the required scheme, carries no credentials, and targets an
    /// approved host in [`UpdateFeed::allowed_hosts`].
    pub fn validate_url(&self, url: &str) -> Result<(), UpdateError> {
        let parsed = parse_url_parts(url)?;
        let expected_scheme = if self.require_https { "https" } else { "http" };
        if parsed.scheme != expected_scheme {
            return Err(UpdateError::DisallowedHost {
                url: url.to_string(),
                reason: format!("scheme must be {expected_scheme}"),
            });
        }
        if !parsed.userinfo.is_empty() {
            return Err(UpdateError::DisallowedHost {
                url: url.to_string(),
                reason: "embedded URL credentials are forbidden".to_string(),
            });
        }
        let netloc = parsed.netloc();
        if !self
            .allowed_hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(&netloc))
        {
            return Err(UpdateError::DisallowedHost {
                url: url.to_string(),
                reason: format!("host '{netloc}' is not in the update host allowlist"),
            });
        }
        Ok(())
    }
}

/// Converts a non-200 GitHub HTTP status into a plain-language message for the user.
pub fn http_status_message(status: u16) -> String {
    match status {
        404 => "The release or one of its files was not found on GitHub.".to_string(),
        403 | 429 => "GitHub is limiting requests right now. Try again in an hour.".to_string(),
        code => format!("GitHub answered {code}. Try again later."),
    }
}

// ---------------------------------------------------------------------------
// GitHub Releases Data Model & Selection
// ---------------------------------------------------------------------------

/// A single asset attached to a GitHub Release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHubReleaseAsset {
    pub name: String,
    #[serde(default)]
    pub state: Option<String>,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub browser_download_url: Option<String>,
    /// Optional digest string returned by GitHub (e.g. `"sha256:<64-hex>"`).
    #[serde(default)]
    pub digest: Option<String>,
}

impl GitHubReleaseAsset {
    /// Returns `true` when GitHub reports this asset as fully `"uploaded"`.
    pub fn is_uploaded(&self) -> bool {
        self.state.as_deref() == Some("uploaded")
    }

    /// Extracts a validated 64-char hex SHA-256 digest if GitHub provided `"sha256:<hex>"`.
    pub fn sha256_hex(&self) -> Option<String> {
        let raw = self.digest.as_deref()?;
        let hex = raw.strip_prefix("sha256:").unwrap_or(raw);
        if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            Some(hex.to_ascii_lowercase())
        } else {
            None
        }
    }
}

/// A single release entry from `GET /repos/{owner}/{repo}/releases`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHubRelease {
    pub tag_name: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub html_url: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub assets: Vec<GitHubReleaseAsset>,
}

/// A selected, strictly newer release compatible with the target platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseCandidate {
    pub version: SemVer,
    pub tag: String,
    /// Primary auto-update installer/archive filename for this platform.
    pub file: String,
    /// Manual fallback filename for this platform.
    pub manual_file: String,
    /// The actual uploaded filename matched in the GitHub release.
    pub selected_file: String,
    /// Byte size reported by GitHub for `selected_file`.
    pub selected_size: u64,
    /// Optional validated SHA-256 digest if reported by GitHub for `selected_file`.
    pub selected_sha256: Option<String>,
    /// `true` iff both `file` and the platform's updater metadata file are uploaded.
    pub automatic: bool,
    /// Synthesized canonical GitHub release page URL.
    pub release_url: String,
    /// Synthesized canonical GitHub asset download URL.
    pub download_url: String,
    /// Optional ISO-8601 publication timestamp from the release.
    pub published_at: Option<String>,
}

/// Finds the highest strictly newer, published, non-prerelease GitHub release with an uploaded
/// asset matching `platform` and `feed.asset_prefix`.
///
/// Mirrors `opensky/app/updates.js`'s `findUpdate`:
/// - Scans all releases because the newest tag may target a different OS.
/// - Skips drafts, prereleases, tags not formatted as `vMAJOR.MINOR.PATCH`, versions `<= current`,
///   and assets whose `state` is not `"uploaded"`.
/// - Synthesizes `release_url` and `download_url` exclusively from `feed`.
pub fn find_update(
    releases: &[GitHubRelease],
    current: &str,
    platform: TargetPlatform,
    feed: &UpdateFeed,
) -> Result<Option<ReleaseCandidate>, UpdateError> {
    let current_ver = SemVer::parse(current)?;
    let mut best: Option<ReleaseCandidate> = None;

    for release in releases {
        if release.draft || release.prerelease {
            continue;
        }
        let Some(version) = SemVer::parse_tag(&release.tag_name) else {
            continue;
        };
        let baseline = best.as_ref().map_or(current_ver, |b| b.version);
        if !version.is_newer_than(baseline) {
            continue;
        }

        let pattern = platform.expected_assets(&feed.asset_prefix, version);
        let mut primary_asset: Option<&GitHubReleaseAsset> = None;
        let mut manual_asset: Option<&GitHubReleaseAsset> = None;
        let mut has_metadata = false;
        for asset in &release.assets {
            if !asset.is_uploaded() || asset.name.is_empty() {
                continue;
            }
            let name = asset.name.as_str();
            if name == pattern.primary_file {
                primary_asset = Some(asset);
            }
            if name == pattern.manual_file {
                manual_asset = Some(asset);
            }
            if name == pattern.metadata_file {
                has_metadata = true;
            }
        }

        let Some(chosen) = primary_asset.or(manual_asset) else {
            continue;
        };

        let automatic = primary_asset.is_some() && has_metadata;
        let tag = version.tag();
        let download_url = feed.asset_download_url(&tag, &chosen.name);

        best = Some(ReleaseCandidate {
            version,
            tag,
            file: pattern.primary_file,
            manual_file: pattern.manual_file,
            selected_file: chosen.name.clone(),
            selected_size: chosen.size,
            selected_sha256: chosen.sha256_hex(),
            automatic,
            release_url: feed.release_tag_url(version),
            download_url,
            published_at: release.published_at.clone(),
        });
    }

    Ok(best)
}

/// Picks the newest published (non-draft, non-prerelease) release strictly newer than `current`
/// that contains both `manifest_name` and `signature_name`.
///
/// Mirrors Freefall's `pick_release` for Ed25519-signed release manifests.
pub fn pick_signed_release<'a>(
    releases: &'a [GitHubRelease],
    current: SemVer,
    manifest_name: &str,
    signature_name: &str,
) -> Option<&'a GitHubRelease> {
    let mut best: Option<(&'a GitHubRelease, SemVer)> = None;
    for release in releases {
        if release.draft || release.prerelease {
            continue;
        }
        let Some(version) = SemVer::parse_tag(&release.tag_name) else {
            continue;
        };
        let baseline = best.map_or(current, |(_, v)| v);
        if !version.is_newer_than(baseline) {
            continue;
        }
        let mut has_manifest = false;
        let mut has_sig = false;
        for asset in &release.assets {
            if asset.name == manifest_name {
                has_manifest = true;
            } else if asset.name == signature_name {
                has_sig = true;
            }
        }
        if has_manifest && has_sig {
            best = Some((release, version));
        }
    }
    best.map(|(r, _)| r)
}

/// Parses raw GitHub Releases API JSON (`[{ ... }, ...]`) into [`Vec<GitHubRelease>`] without
/// external JSON dependencies.
pub fn parse_github_releases_json(json: &str) -> Result<Vec<GitHubRelease>, UpdateError> {
    if json.len() > MAX_API_BYTES {
        return Err(UpdateError::UnexpectedReleaseData(
            "release catalog exceeded maximum allowed size".to_string(),
        ));
    }
    let root = parse_json(json)?;
    let items = root.as_array().ok_or_else(|| {
        UpdateError::UnexpectedReleaseData("expected top-level JSON array of releases".to_string())
    })?;

    let mut releases = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(tag_name) = obj.get("tag_name").and_then(JsonValue::as_str) else {
            continue;
        };
        let draft = obj
            .get("draft")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let prerelease = obj
            .get("prerelease")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let html_url = obj
            .get("html_url")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned);
        let published_at = obj
            .get("published_at")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned);
        let body = obj
            .get("body")
            .and_then(JsonValue::as_str)
            .map(ToOwned::to_owned);

        let assets = if let Some(raw_assets) = obj.get("assets").and_then(JsonValue::as_array) {
            let mut assets = Vec::with_capacity(raw_assets.len());
            for raw_asset in raw_assets {
                let Some(aobj) = raw_asset.as_object() else {
                    continue;
                };
                let Some(name) = aobj.get("name").and_then(JsonValue::as_str) else {
                    continue;
                };
                let state = aobj
                    .get("state")
                    .and_then(JsonValue::as_str)
                    .map(ToOwned::to_owned);
                let size = aobj.get("size").and_then(JsonValue::as_u64).unwrap_or(0);
                let browser_download_url = aobj
                    .get("browser_download_url")
                    .and_then(JsonValue::as_str)
                    .map(ToOwned::to_owned);
                let digest = aobj
                    .get("digest")
                    .and_then(JsonValue::as_str)
                    .map(ToOwned::to_owned);
                assets.push(GitHubReleaseAsset {
                    name: name.to_owned(),
                    state,
                    size,
                    browser_download_url,
                    digest,
                });
            }
            assets
        } else {
            Vec::new()
        };

        releases.push(GitHubRelease {
            tag_name: tag_name.to_owned(),
            draft,
            prerelease,
            html_url,
            published_at,
            body,
            assets,
        });
    }

    Ok(releases)
}

// ---------------------------------------------------------------------------
// Manifest Verification (Opensky SHA-512 & Freefall Signed Schema-1)
// ---------------------------------------------------------------------------

/// A file entry inside an auto-updater metadata manifest (`latest.yml` / `latest-mac.yml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFileEntry {
    pub url: String,
    pub sha512: String,
}

/// Parsed auto-updater metadata manifest verified against a [`ReleaseCandidate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdaterManifestInfo {
    pub version: String,
    pub files: Vec<ManifestFileEntry>,
}

/// Validates that `info` matches `target` and every referenced file carries a valid base64
/// SHA-512 hash (`^[A-Za-z0-9+/]{86}==$`).
///
/// Mirrors `verifyManifest` from `opensky/app/updates.js`.
pub fn verify_manifest(
    info: &UpdaterManifestInfo,
    target: &ReleaseCandidate,
) -> Result<(), UpdateError> {
    let expected_version = target.version.to_string();
    if info.version != expected_version {
        return Err(UpdateError::ManifestMismatch(format!(
            "manifest version '{}' does not match release '{}'",
            info.version, expected_version
        )));
    }
    if info.files.is_empty() {
        return Err(UpdateError::ManifestMismatch(
            "manifest contains no files".to_string(),
        ));
    }
    if !info.files.iter().any(|f| f.url == target.file) {
        return Err(UpdateError::ManifestMismatch(format!(
            "manifest is missing expected target file '{}'",
            target.file
        )));
    }

    let dmg_alt = target
        .file
        .strip_suffix(".zip")
        .map(|stem| format!("{stem}.dmg"));

    for entry in &info.files {
        let url_ok =
            entry.url == target.file || dmg_alt.as_deref().is_some_and(|alt| entry.url == alt);
        if !url_ok {
            return Err(UpdateError::ManifestMismatch(format!(
                "manifest lists unexpected file '{}'",
                entry.url
            )));
        }
        if !is_valid_sha512_base64(&entry.sha512) {
            return Err(UpdateError::ManifestMismatch(format!(
                "manifest entry '{}' has invalid SHA-512 digest",
                entry.url
            )));
        }
    }

    Ok(())
}

/// Verified installer asset metadata from a signed manifest or helper JSON answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateAsset {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    #[serde(default)]
    pub team_id: Option<String>,
    #[serde(default)]
    pub publisher: Option<String>,
    #[serde(default)]
    pub download_url: Option<String>,
}

/// Validated schema-1 signed update manifest (`skystrike-update.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedManifest {
    pub version: SemVer,
    pub tag: String,
    pub published: String,
    pub notes_url: String,
    pub assets: BTreeMap<String, UpdateAsset>,
}

/// Parses and strictly validates a schema-1 signed update manifest JSON payload.
///
/// Enforces exact top-level and per-platform keys, valid `SemVer` matching `v{version}`, safe
/// asset names, lowercase 64-hex SHA-256 digests, positive size `<= MAX_ASSET_BYTES`, and valid
/// Apple `team_id` / Windows `publisher` metadata.
pub fn parse_signed_manifest(raw: &[u8]) -> Result<SignedManifest, UpdateError> {
    if raw.len() > MAX_MANIFEST_BYTES {
        return Err(UpdateError::InvalidManifest(
            "manifest exceeds maximum allowed size".to_string(),
        ));
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| UpdateError::InvalidManifest("manifest is not valid UTF-8".to_string()))?;
    let root = parse_json(text)
        .map_err(|_| UpdateError::InvalidManifest("manifest is not valid JSON".to_string()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| UpdateError::InvalidManifest("manifest root must be an object".into()))?;

    const EXPECTED_TOP_KEYS: &[&str] = &[
        "schema",
        "version",
        "tag",
        "published",
        "notes_url",
        "assets",
    ];
    if obj.len() != EXPECTED_TOP_KEYS.len()
        || !EXPECTED_TOP_KEYS.iter().all(|k| obj.contains_key(*k))
    {
        return Err(UpdateError::InvalidManifest(
            "unexpected top-level manifest fields".to_string(),
        ));
    }

    match obj.get("schema").and_then(JsonValue::as_u64) {
        Some(1) => {}
        _ => {
            return Err(UpdateError::InvalidManifest(
                "unsupported manifest schema (expected 1)".to_string(),
            ));
        }
    }

    let version_str = obj
        .get("version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| UpdateError::InvalidManifest("version must be a string".to_string()))?;
    if version_str != version_str.trim() {
        return Err(UpdateError::InvalidManifest(
            "version must not contain surrounding whitespace".to_string(),
        ));
    }
    let version = SemVer::parse(version_str)
        .map_err(|_| UpdateError::InvalidManifest(format!("invalid version '{version_str}'")))?;

    let tag = obj
        .get("tag")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| UpdateError::InvalidManifest("tag must be a string".to_string()))?;
    if tag.strip_prefix('v') != Some(version_str) {
        return Err(UpdateError::InvalidManifest(format!(
            "tag '{tag}' does not match version '{version}'"
        )));
    }

    let published = obj
        .get("published")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| UpdateError::InvalidManifest("published must be a string".to_string()))?
        .to_string();
    let notes_url = obj
        .get("notes_url")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| UpdateError::InvalidManifest("notes_url must be a string".to_string()))?
        .to_string();

    let assets_obj = obj
        .get("assets")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| UpdateError::InvalidManifest("assets must be an object".to_string()))?;

    let mut assets = BTreeMap::new();
    for (plat, val) in assets_obj {
        let allowed_keys: &[&str] = match plat.as_str() {
            "macos-arm64" | "macos-x64" => &["name", "sha256", "size", "team_id"],
            "windows-x64" | "windows-arm64" => &["name", "sha256", "size", "publisher"],
            "linux-x86_64" | "linux-arm64" => &["name", "sha256", "size"],
            _ => {
                return Err(UpdateError::InvalidManifest(format!(
                    "unsupported manifest asset platform '{plat}'"
                )));
            }
        };
        let aobj = val.as_object().ok_or_else(|| {
            UpdateError::InvalidManifest(format!("asset entry '{plat}' must be an object"))
        })?;
        if aobj.len() != allowed_keys.len() || !allowed_keys.iter().all(|k| aobj.contains_key(*k)) {
            return Err(UpdateError::InvalidManifest(format!(
                "unexpected fields in asset '{plat}'"
            )));
        }

        let name = aobj
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                UpdateError::InvalidManifest(format!("missing asset name for {plat}"))
            })?;
        if !is_valid_asset_name(name) {
            return Err(UpdateError::InvalidManifest(format!(
                "invalid asset name '{name}'"
            )));
        }

        let sha256 = aobj
            .get("sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| UpdateError::InvalidManifest(format!("missing sha256 for {name}")))?;
        if !is_valid_sha256_hex(sha256) {
            return Err(UpdateError::InvalidManifest(format!(
                "invalid sha256 for '{name}'"
            )));
        }

        let size = aobj
            .get("size")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| UpdateError::InvalidManifest(format!("invalid size for '{name}'")))?;
        if size == 0 || size > MAX_ASSET_BYTES {
            return Err(UpdateError::InvalidManifest(format!(
                "size out of bounds for '{name}'"
            )));
        }

        let team_id = match aobj.get("team_id") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Str(s)) if is_valid_team_id(s) => Some(s.clone()),
            _ => {
                return Err(UpdateError::InvalidManifest(format!(
                    "invalid team_id for '{name}'"
                )));
            }
        };

        let publisher = match aobj.get("publisher") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Str(s)) if !s.is_empty() && s.len() <= 200 => Some(s.clone()),
            _ => {
                return Err(UpdateError::InvalidManifest(format!(
                    "invalid publisher for '{name}'"
                )));
            }
        };

        assets.insert(
            plat.clone(),
            UpdateAsset {
                name: name.to_string(),
                size,
                sha256: sha256.to_string(),
                team_id,
                publisher,
                download_url: None,
            },
        );
    }

    Ok(SignedManifest {
        version,
        tag: tag.to_string(),
        published,
        notes_url,
        assets,
    })
}

// ---------------------------------------------------------------------------
// UpdateCheck.swift Outcomes, Progress, Triggers & Install Gate
// ---------------------------------------------------------------------------

/// A verified newer release (from `check`), or a verified file on disk (from `download`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateOffer {
    pub current: String,
    pub version: String,
    pub tag: String,
    pub notes_url: Option<String>,
    pub releases_url: Option<String>,
    pub asset: UpdateAsset,
    pub path: Option<String>,
    #[serde(default)]
    pub automatic: bool,
}

/// Outcome of a single update check or download operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpdateOutcome {
    Available(UpdateOffer),
    Downloaded(UpdateOffer),
    UpToDate(String),
    /// This build ships no update verification key: nothing can be verified, nothing was asked.
    NoKey {
        message: String,
        releases_url: Option<String>,
    },
    NoBuild(String),
    Failed {
        message: String,
        releases_url: Option<String>,
    },
}

/// Download byte progress reported on stderr (`{"progress": N, "total": M}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub done: u64,
    pub total: u64,
}

impl DownloadProgress {
    /// Returns the clamped completion percentage (`0..=100`), rounded to the nearest integer.
    pub fn percent(self) -> u8 {
        if self.total == 0 {
            return 0;
        }
        let num = u128::from(self.done).saturating_mul(100);
        let den = u128::from(self.total);
        let rounded = (num + den / 2) / den;
        rounded.min(100) as u8
    }
}

/// Parses the single JSON answer line emitted by an updater CLI (`update check|download --json`).
///
/// Mirrors `UpdateCheck.parse(_:current:)`:
/// - Selects the last newline-delimited line starting with `{`.
/// - Refuses malformed JSON, invalid tags/hashes/sizes, non-newer versions, and downloaded
///   entries without an absolute path.
pub fn parse_outcome(data: &[u8], current: &str) -> UpdateOutcome {
    let text = String::from_utf8_lossy(data);
    let Some(line) = text
        .lines()
        .rev()
        .map(|l| l.trim_end_matches('\r'))
        .find(|l| l.starts_with('{'))
    else {
        return UpdateOutcome::Failed {
            message: UNREADABLE_ANSWER.to_string(),
            releases_url: None,
        };
    };

    let Ok(root) = parse_json(line) else {
        return UpdateOutcome::Failed {
            message: UNREADABLE_ANSWER.to_string(),
            releases_url: None,
        };
    };
    let Some(obj) = root.as_object() else {
        return UpdateOutcome::Failed {
            message: UNREADABLE_ANSWER.to_string(),
            releases_url: None,
        };
    };

    let releases_url = obj
        .get("releases_url")
        .and_then(JsonValue::as_str)
        .and_then(sanitize_http_url);

    let Some(status) = obj.get("status").and_then(JsonValue::as_str) else {
        return UpdateOutcome::Failed {
            message: UNREADABLE_ANSWER.to_string(),
            releases_url,
        };
    };

    match status {
        "up_to_date" => UpdateOutcome::UpToDate(
            obj.get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or("SkyStrike is up to date.")
                .to_string(),
        ),
        "no_key" => UpdateOutcome::NoKey {
            message: obj
                .get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or("This build cannot verify updates.")
                .to_string(),
            releases_url,
        },
        "no_build" => UpdateOutcome::NoBuild(
            obj.get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or("There is no build for this platform.")
                .to_string(),
        ),
        "error" => UpdateOutcome::Failed {
            message: obj
                .get("error")
                .and_then(JsonValue::as_str)
                .unwrap_or(UNREADABLE_ANSWER)
                .to_string(),
            releases_url,
        },
        "available" | "downloaded" => {
            let Some(version) = obj.get("version").and_then(JsonValue::as_str) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };
            let Some(tag) = obj.get("tag").and_then(JsonValue::as_str) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };
            let Some(asset_obj) = obj.get("asset").and_then(JsonValue::as_object) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };
            let Some(asset_name) = asset_obj.get("name").and_then(JsonValue::as_str) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };
            let Some(asset_size) = asset_obj.get("size").and_then(JsonValue::as_u64) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };
            let Some(asset_sha256) = asset_obj.get("sha256").and_then(JsonValue::as_str) else {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            };

            if version != version.trim()
                || tag.strip_prefix('v') != Some(version)
                || asset_name.is_empty()
                || asset_size == 0
                || asset_size > MAX_ASSET_BYTES
                || asset_sha256.len() != 64
                || !asset_sha256.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                };
            }

            if !is_newer(version, current) {
                return UpdateOutcome::Failed {
                    message: format!(
                        "The update would not be newer than {current}, so it was refused."
                    ),
                    releases_url,
                };
            }

            let notes_url = obj
                .get("notes_url")
                .and_then(JsonValue::as_str)
                .and_then(sanitize_http_url);
            let path = obj
                .get("path")
                .and_then(JsonValue::as_str)
                .map(ToOwned::to_owned);
            let team_id = asset_obj
                .get("team_id")
                .and_then(JsonValue::as_str)
                .map(ToOwned::to_owned);
            let publisher = asset_obj
                .get("publisher")
                .and_then(JsonValue::as_str)
                .map(ToOwned::to_owned);
            let download_url = asset_obj
                .get("download_url")
                .and_then(JsonValue::as_str)
                .and_then(sanitize_http_url);
            let automatic = obj
                .get("automatic")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);

            let offer = UpdateOffer {
                current: current.to_string(),
                version: version.to_string(),
                tag: tag.to_string(),
                notes_url,
                releases_url: releases_url.clone(),
                asset: UpdateAsset {
                    name: asset_name.to_string(),
                    size: asset_size,
                    sha256: asset_sha256.to_ascii_lowercase(),
                    team_id,
                    publisher,
                    download_url,
                },
                path: path.clone(),
                automatic,
            };

            if status == "available" {
                return UpdateOutcome::Available(offer);
            }

            match path.as_deref() {
                Some(p) if is_absolute_download_path(p) => UpdateOutcome::Downloaded(offer),
                _ => UpdateOutcome::Failed {
                    message: UNREADABLE_ANSWER.to_string(),
                    releases_url,
                },
            }
        }
        _ => UpdateOutcome::Failed {
            message: UNREADABLE_ANSWER.to_string(),
            releases_url,
        },
    }
}

/// Parses a single stderr progress JSON line: `{"progress": N, "total": M}`.
pub fn parse_progress(line: &str) -> Option<DownloadProgress> {
    let root = parse_json(line).ok()?;
    let obj = root.as_object()?;
    let done = obj.get("progress")?.as_u64()?;
    let total = obj.get("total")?.as_u64()?;
    if total == 0 {
        return None;
    }
    Some(DownloadProgress { done, total })
}

/// Builds CLI arguments for an update check command.
pub fn check_arguments(current: &str, platform: TargetPlatform) -> Vec<String> {
    vec![
        "update".to_string(),
        "check".to_string(),
        "--json".to_string(),
        "--current".to_string(),
        current.to_string(),
        "--platform".to_string(),
        platform.as_str().to_string(),
    ]
}

/// Builds CLI arguments for an update download command.
pub fn download_arguments(current: &str, to_dir: &str, platform: TargetPlatform) -> Vec<String> {
    vec![
        "update".to_string(),
        "download".to_string(),
        "--json".to_string(),
        "--progress".to_string(),
        "--current".to_string(),
        current.to_string(),
        "--platform".to_string(),
        platform.as_str().to_string(),
        "--to".to_string(),
        to_dir.to_string(),
    ]
}

/// What initiated an update check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckTrigger {
    /// Explicit user click ("Check for Updates...").
    User,
    /// Opt-in daily background check.
    Daily,
}

/// Decides whether an update check should hit GitHub now.
///
/// - [`CheckTrigger::User`] always checks.
/// - [`CheckTrigger::Daily`] checks only when `daily_opt_in` is `true`, and either no prior
///   check has occurred, at least 24 hours have elapsed, or the wall clock moved backwards.
pub fn should_check(
    trigger: CheckTrigger,
    daily_opt_in: bool,
    last_check_epoch_secs: Option<u64>,
    now_epoch_secs: u64,
) -> bool {
    match trigger {
        CheckTrigger::User => true,
        CheckTrigger::Daily => {
            if !daily_opt_in {
                return false;
            }
            let Some(last) = last_check_epoch_secs else {
                return true;
            };
            now_epoch_secs < last
                || now_epoch_secs.saturating_sub(last) >= DAILY_CHECK_INTERVAL_SECS
        }
    }
}

/// Convenience wrapper around [`should_check`] accepting [`SystemTime`].
pub fn should_check_system_time(
    trigger: CheckTrigger,
    daily_opt_in: bool,
    last_check: Option<SystemTime>,
    now: SystemTime,
) -> bool {
    let to_secs = |t: SystemTime| {
        t.duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    };
    should_check(trigger, daily_opt_in, last_check.map(to_secs), to_secs(now))
}

/// UI follow-up action determined from an [`UpdateOutcome`] and [`CheckTrigger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NextAction {
    AskToDownload,
    NotifyOnly,
    TellUser(String),
    StayQuiet,
}

/// Routes an [`UpdateOutcome`] to the appropriate UI action.
///
/// Mirrors `UpdateCheck.next(after:trigger:)`: daily checks never show error/up-to-date dialogs
/// and only notify when an update is available.
pub fn next_action(outcome: &UpdateOutcome, trigger: CheckTrigger) -> NextAction {
    match (outcome, trigger) {
        (UpdateOutcome::Available(_), CheckTrigger::User) => NextAction::AskToDownload,
        (UpdateOutcome::Available(_), CheckTrigger::Daily) => NextAction::NotifyOnly,
        (UpdateOutcome::Downloaded(_), _) => NextAction::AskToDownload,
        (UpdateOutcome::UpToDate(m), CheckTrigger::User)
        | (UpdateOutcome::NoBuild(m), CheckTrigger::User)
        | (UpdateOutcome::Failed { message: m, .. }, CheckTrigger::User)
        | (UpdateOutcome::NoKey { message: m, .. }, CheckTrigger::User) => {
            NextAction::TellUser(m.clone())
        }
        _ => NextAction::StayQuiet,
    }
}

/// Guard determining whether the app may restart to install a downloaded update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstallGate {
    Ready,
    WaitForTask(String),
}

/// Refuses to restart while an agent task is actively running.
pub fn install_gate(task_running: bool) -> InstallGate {
    if task_running {
        InstallGate::WaitForTask(STOP_TASK_FIRST.to_string())
    } else {
        InstallGate::Ready
    }
}

// ---------------------------------------------------------------------------
// Self-Install Capability Detection (opensky `installsItself`)
// ---------------------------------------------------------------------------

/// Pure environment snapshot used to determine whether the running binary can replace itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfInstallContext {
    pub platform: TargetPlatform,
    pub exec_path: String,
    /// On Windows, whether `Uninstall <AppName>.exe` exists beside `exec_path`.
    pub uninstaller_exists: bool,
    /// On Linux, the `APPIMAGE` environment variable value if running from an AppImage.
    pub appimage_path: Option<String>,
    /// On Linux, whether the directory containing `appimage_path` is writable.
    pub appimage_dir_writable: bool,
}

/// Returns the expected Windows uninstaller path beside `exec_path`.
pub fn windows_uninstaller_path(exec_path: &Path, app_name: &str) -> PathBuf {
    let dir = exec_path.parent().unwrap_or_else(|| Path::new(""));
    dir.join(format!("Uninstall {app_name}.exe"))
}

/// Determines whether the current installation can update itself in place.
///
/// Mirrors `installsItself` from `opensky/app/updates.js`:
/// - macOS: cannot self-update when launched from `/Volumes/` (mounted DMG) or
///   `/AppTranslocation/` (Gatekeeper quarantine).
/// - Windows: requires the NSIS/Setup uninstaller beside the executable (portable archives link
///   to the release page instead).
/// - Linux: requires running from an AppImage in a writable directory.
pub fn can_install_itself(ctx: &SelfInstallContext) -> bool {
    match ctx.platform {
        TargetPlatform::MacosArm64 | TargetPlatform::MacosX64 => {
            !ctx.exec_path.starts_with("/Volumes/") && !ctx.exec_path.contains("/AppTranslocation/")
        }
        TargetPlatform::WindowsX64 | TargetPlatform::WindowsArm64 => ctx.uninstaller_exists,
        TargetPlatform::LinuxX64 | TargetPlatform::LinuxArm64 => {
            ctx.appimage_path.as_deref().is_some_and(|p| !p.is_empty()) && ctx.appimage_dir_writable
        }
    }
}

/// Probes the live OS environment to check whether this SkyStrike binary can self-install.
pub fn can_install_itself_live(app_name: &str) -> bool {
    let Some(platform) = TargetPlatform::current() else {
        return false;
    };
    let exec_path_buf = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return false,
    };
    let uninstaller_exists = windows_uninstaller_path(&exec_path_buf, app_name).is_file();
    let appimage_path = std::env::var("APPIMAGE").ok().filter(|s| !s.is_empty());
    let appimage_dir_writable = appimage_path
        .as_deref()
        .and_then(|p| Path::new(p).parent())
        .is_some_and(|dir| {
            std::fs::metadata(dir)
                .map(|m| m.is_dir() && !m.permissions().readonly())
                .unwrap_or(false)
        });

    can_install_itself(&SelfInstallContext {
        platform,
        exec_path: exec_path_buf.to_string_lossy().into_owned(),
        uninstaller_exists,
        appimage_path,
        appimage_dir_writable,
    })
}

// ---------------------------------------------------------------------------
// Stateful Update Coordinator (opensky `Updates` + Freefall gating)
// ---------------------------------------------------------------------------

/// Timer schedule plan returned by [`UpdateCoordinator::schedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulePlan {
    pub enabled: bool,
    pub auto_install_on_quit: bool,
    pub initial_delay_secs: Option<u64>,
    pub interval_secs: Option<u64>,
}

/// Result of attempting to start an update check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckStartDisposition {
    /// No check was running; proceed to query GitHub Releases.
    Proceed,
    /// A check is already running and this caller does not need to take over.
    AlreadyInFlight,
    /// A manual user check joined an in-flight quiet daily check, upgrading it to interactive.
    JoinedInFlight { downloading: Option<(SemVer, u8)> },
}

/// Resolution after comparing GitHub Releases against the coordinator's state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckResolution {
    /// Stay silent (quiet daily check found nothing or auto-checks were disabled mid-flight).
    StayQuiet,
    /// Manual check confirmed no newer compatible release exists.
    UpToDate { current: SemVer },
    /// Quiet check found an update that cannot self-install; surface a passive banner offer.
    ProposeManual(ReleaseCandidate),
    /// Quiet check found a self-installable update; start background download.
    BeginAutoDownload(ReleaseCandidate),
    /// Quiet check already has a downloaded update ready; surface a passive restart offer.
    ProposeRestart(ReleaseCandidate),
    /// Manual check found a self-installable update; ask the user to download.
    PromptDownload(ReleaseCandidate),
    /// Manual check found an update that must be installed manually; offer the release page.
    PromptManualRelease(ReleaseCandidate),
    /// Manual check found an already-downloaded update ready to restart and install.
    ReadyToInstall(ReleaseCandidate),
}

/// Progress banner payload formatted for UI display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressReport {
    pub message: String,
    /// Present for interactive checks; `None` for quiet background downloads.
    pub percent: Option<u8>,
}

/// Pure, deterministic state machine coordinating manual & daily GitHub Releases updates.
#[derive(Debug, Clone)]
pub struct UpdateCoordinator {
    current: SemVer,
    platform: TargetPlatform,
    feed: UpdateFeed,
    is_packaged: bool,
    daily_opt_in: Option<bool>,
    enabled: bool,
    last_check_epoch_secs: Option<u64>,
    checking: bool,
    quiet: bool,
    downloading_version: Option<SemVer>,
    download_percent: u8,
    offer: Option<ReleaseCandidate>,
    ready: Option<ReleaseCandidate>,
}

impl UpdateCoordinator {
    /// Creates a new coordinator for `current`, `platform`, and `feed`.
    pub fn new(
        current: SemVer,
        platform: TargetPlatform,
        feed: UpdateFeed,
        is_packaged: bool,
    ) -> Self {
        Self {
            current,
            platform,
            feed,
            is_packaged,
            daily_opt_in: None,
            enabled: false,
            last_check_epoch_secs: None,
            checking: false,
            quiet: false,
            downloading_version: None,
            download_percent: 0,
            offer: None,
            ready: None,
        }
    }

    pub const fn current_version(&self) -> SemVer {
        self.current
    }

    pub const fn platform(&self) -> TargetPlatform {
        self.platform
    }

    pub fn feed(&self) -> &UpdateFeed {
        &self.feed
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub const fn is_checking(&self) -> bool {
        self.checking
    }

    pub fn current_offer(&self) -> Option<&ReleaseCandidate> {
        self.offer.as_ref()
    }

    pub fn ready_update(&self) -> Option<&ReleaseCandidate> {
        self.ready.as_ref()
    }

    /// Updates the user's daily-check opt-in preference and computes the timer schedule plan.
    ///
    /// Only an explicit `Some(true)` on a packaged build enables automatic checks.
    pub fn schedule(&mut self, opt_in: Option<bool>) -> SchedulePlan {
        self.daily_opt_in = opt_in;
        self.enabled = opt_in == Some(true) && self.is_packaged;
        if self.enabled {
            SchedulePlan {
                enabled: true,
                auto_install_on_quit: true,
                initial_delay_secs: Some(LAUNCH_CHECK_DELAY_SECS),
                interval_secs: Some(DAILY_CHECK_INTERVAL_SECS),
            }
        } else {
            SchedulePlan {
                enabled: false,
                auto_install_on_quit: false,
                initial_delay_secs: None,
                interval_secs: None,
            }
        }
    }

    /// Returns `true` when the app should ask the user whether to enable daily update checks
    /// (preference unset and running a packaged build).
    pub const fn should_tell_about_updates(&self) -> bool {
        self.daily_opt_in.is_none() && self.is_packaged
    }

    /// Checks whether a `trigger` should initiate a network request at `now_epoch_secs`.
    pub fn should_check_now(&self, trigger: CheckTrigger, now_epoch_secs: u64) -> bool {
        should_check(
            trigger,
            self.enabled,
            self.last_check_epoch_secs,
            now_epoch_secs,
        )
    }

    /// Attempts to begin an update check.
    ///
    /// If a quiet daily check is already running and the user explicitly clicks "Check for
    /// Updates...", this upgrades the in-flight check to interactive instead of starting a second
    /// concurrent request.
    pub fn begin_check(&mut self, trigger: CheckTrigger) -> CheckStartDisposition {
        let manual = trigger == CheckTrigger::User;
        if self.checking {
            if !manual || !self.quiet {
                return CheckStartDisposition::AlreadyInFlight;
            }
            self.quiet = false;
            return CheckStartDisposition::JoinedInFlight {
                downloading: self
                    .downloading_version
                    .map(|ver| (ver, self.download_percent)),
            };
        }
        self.checking = true;
        self.quiet = !manual;
        CheckStartDisposition::Proceed
    }

    /// Resolves an active check given fetched `releases`, the current timestamp, and whether
    /// this installation can self-install.
    pub fn resolve_releases(
        &mut self,
        releases: &[GitHubRelease],
        now_epoch_secs: u64,
        self_install: bool,
    ) -> Result<CheckResolution, UpdateError> {
        self.last_check_epoch_secs = Some(now_epoch_secs);
        let candidate = if let Some(ready) = self.ready.clone() {
            Some(ready)
        } else {
            find_update(
                releases,
                &self.current.to_string(),
                self.platform,
                &self.feed,
            )?
        };

        if self.quiet {
            if !self.enabled {
                return Ok(CheckResolution::StayQuiet);
            }
            let Some(update) = candidate else {
                return Ok(CheckResolution::StayQuiet);
            };
            if self.ready.is_some() {
                self.offer = Some(update.clone());
                return Ok(CheckResolution::ProposeRestart(update));
            }
            if !self.can_install(&update, self_install) {
                self.offer = Some(update.clone());
                return Ok(CheckResolution::ProposeManual(update));
            }
            return Ok(CheckResolution::BeginAutoDownload(update));
        }

        // Manual check replaces any stale passive offer.
        self.offer = None;
        let Some(update) = candidate else {
            return Ok(CheckResolution::UpToDate {
                current: self.current,
            });
        };
        if self.ready.is_some() {
            return Ok(CheckResolution::ReadyToInstall(update));
        }
        if self.can_install(&update, self_install) {
            Ok(CheckResolution::PromptDownload(update))
        } else {
            Ok(CheckResolution::PromptManualRelease(update))
        }
    }

    /// Returns `true` iff this build is packaged, the release supports automatic updates, and the
    /// local installation can replace itself.
    pub const fn can_install(&self, candidate: &ReleaseCandidate, self_install: bool) -> bool {
        self.is_packaged && candidate.automatic && self_install
    }

    /// Marks the start of a download for `version`.
    pub fn mark_download_started(&mut self, version: SemVer) {
        self.downloading_version = Some(version);
        self.download_percent = 0;
    }

    /// Updates byte progress and returns a formatted UI [`ProgressReport`].
    pub fn record_download_progress(&mut self, done: u64, total: u64) -> Option<ProgressReport> {
        let version = self.downloading_version?;
        if total == 0 {
            return None;
        }
        let pct = DownloadProgress { done, total }.percent();
        self.download_percent = pct;
        let message = format!("Getting {} {version}", self.feed.asset_prefix);
        Some(ProgressReport {
            message,
            percent: if self.quiet { None } else { Some(pct) },
        })
    }

    /// Records that `candidate` finished downloading and passed integrity verification.
    pub fn mark_download_complete(&mut self, candidate: ReleaseCandidate) {
        self.downloading_version = None;
        self.download_percent = 100;
        if self.quiet && !self.enabled {
            return;
        }
        self.ready = Some(candidate.clone());
        if self.quiet {
            self.offer = Some(candidate);
        }
    }

    /// Clears a downloaded or in-flight update after a download or signature error.
    pub fn mark_download_failed(&mut self) {
        self.downloading_version = None;
        self.download_percent = 0;
        self.ready = None;
        self.offer = None;
    }

    /// Marks the active check cycle complete (typically called in a `finally`/cleanup path).
    pub fn finish_check(&mut self) {
        self.checking = false;
        self.downloading_version = None;
    }

    /// Dismisses any passive status-bar offer (user chose "Later").
    pub fn dismiss_offer(&mut self) {
        self.offer = None;
    }

    /// Checks whether a downloaded update is ready and no active task blocks a restart.
    pub fn can_restart(
        &self,
        task_running: bool,
    ) -> Result<Option<&ReleaseCandidate>, InstallGate> {
        let Some(ready) = self.ready.as_ref() else {
            return Ok(None);
        };
        match install_gate(task_running) {
            InstallGate::Ready => Ok(Some(ready)),
            wait @ InstallGate::WaitForTask(_) => Err(wait),
        }
    }

    /// Returns the GitHub Releases page URL for `candidate` (or the current offer / releases index).
    pub fn release_page_url(&self, candidate: Option<&ReleaseCandidate>) -> String {
        match candidate.or(self.offer.as_ref()) {
            Some(c) => self.feed.release_tag_url(c.version),
            None => self.feed.releases_page_url(),
        }
    }
}

// ---------------------------------------------------------------------------
// Validators & URL Parsing Helpers
// ---------------------------------------------------------------------------

/// Returns `true` iff `s` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Returns `true` iff `s` matches `^[A-Za-z0-9+/]{86}==$` (standard base64 SHA-512).
pub fn is_valid_sha512_base64(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 88 || &bytes[86..] != b"==" {
        return false;
    }
    bytes[..86]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

/// Returns `true` iff `name` matches `[A-Za-z0-9][A-Za-z0-9._-]{0,127}` and contains no `".."`.
pub fn is_valid_asset_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || name.contains("..") {
        return false;
    }
    bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Returns `true` iff `team_id` is a 10-character uppercase alphanumeric Apple Team ID.
pub fn is_valid_team_id(team_id: &str) -> bool {
    team_id.len() == 10
        && team_id
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

fn is_absolute_download_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') {
        return false;
    }
    if path.starts_with('/') {
        return true;
    }
    let bytes = path.as_bytes();
    // Windows drive-letter absolute path: `C:\...` or `C:/...`
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    // Windows UNC path: `\\server\share...`
    if let Some(rest) = path.strip_prefix(r"\\") {
        let mut segs = rest.split('\\');
        return segs.next().is_some_and(|s| !s.is_empty())
            && segs.next().is_some_and(|s| !s.is_empty());
    }
    false
}

fn sanitize_http_url(raw: &str) -> Option<String> {
    let parsed = parse_url_parts(raw).ok()?;
    if !matches!(parsed.scheme.as_str(), "https" | "http") || !parsed.userinfo.is_empty() {
        return None;
    }
    Some(raw.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UrlParts {
    scheme: String,
    userinfo: String,
    host: String,
    port: Option<u16>,
}

impl UrlParts {
    fn netloc(&self) -> String {
        match self.port {
            Some(p) if self.host.contains(':') => format!("[{}]:{p}", self.host),
            Some(p) => format!("{}:{p}", self.host),
            None if self.host.contains(':') => format!("[{}]", self.host),
            None => self.host.clone(),
        }
    }
}

fn parse_url_parts(url: &str) -> Result<UrlParts, UpdateError> {
    if url.is_empty()
        || url
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '\\' | '"' | '<' | '>'))
    {
        return Err(UpdateError::InvalidUrl(url.to_string()));
    }
    let (scheme_raw, rest) = url
        .split_once("://")
        .ok_or_else(|| UpdateError::InvalidUrl(url.to_string()))?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+')
    {
        return Err(UpdateError::InvalidUrl(url.to_string()));
    }

    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err(UpdateError::InvalidUrl(url.to_string()));
    }

    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((u, hp)) => (u.to_string(), hp),
        None => (String::new(), authority),
    };

    let (host, port) = if let Some(after_open) = hostport.strip_prefix('[') {
        let (ipv6, tail) = after_open
            .split_once(']')
            .ok_or_else(|| UpdateError::InvalidUrl(url.to_string()))?;
        let port = if tail.is_empty() {
            None
        } else if let Some(port_str) = tail.strip_prefix(':') {
            Some(
                port_str
                    .parse::<u16>()
                    .map_err(|_| UpdateError::InvalidUrl(url.to_string()))?,
            )
        } else {
            return Err(UpdateError::InvalidUrl(url.to_string()));
        };
        (ipv6.to_ascii_lowercase(), port)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| UpdateError::InvalidUrl(url.to_string()))?;
        (h.to_ascii_lowercase(), Some(port))
    } else {
        (hostport.to_ascii_lowercase(), None)
    };

    if host.is_empty() {
        return Err(UpdateError::InvalidUrl(url.to_string()));
    }

    Ok(UrlParts {
        scheme,
        userinfo,
        host,
        port,
    })
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Minimal RFC 8259 Pure-Rust JSON Parser (zero external crate dependencies)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Float,
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }
}

fn parse_json(input: &str) -> Result<JsonValue, UpdateError> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(UpdateError::InvalidJson(format!(
            "trailing characters at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, UpdateError> {
        let b = self
            .peek()
            .ok_or_else(|| UpdateError::InvalidJson("unexpected end of input".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, UpdateError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| UpdateError::InvalidJson("unexpected end of input".to_string()))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.consume_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.consume_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.consume_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(UpdateError::InvalidJson(format!(
                "unexpected byte 0x{other:02x} at position {}",
                self.pos
            ))),
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, UpdateError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(UpdateError::InvalidJson(format!(
                "expected '{}' at position {}",
                String::from_utf8_lossy(lit),
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, UpdateError> {
        self.enter_container()?;
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(UpdateError::InvalidJson(format!(
                    "expected object key at position {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(UpdateError::InvalidJson(format!(
                    "expected ':' after key at position {}",
                    self.pos
                )));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => break,
                _ => {
                    return Err(UpdateError::InvalidJson(format!(
                        "expected ',' or '}}' at position {}",
                        self.pos
                    )));
                }
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> Result<JsonValue, UpdateError> {
        self.enter_container()?;
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => break,
                _ => {
                    return Err(UpdateError::InvalidJson(format!(
                        "expected ',' or ']' at position {}",
                        self.pos
                    )));
                }
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Array(items))
    }

    fn enter_container(&mut self) -> Result<(), UpdateError> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(UpdateError::InvalidJson(
                "maximum JSON nesting depth exceeded".to_string(),
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, UpdateError> {
        if self.next_byte()? != b'"' {
            return Err(UpdateError::InvalidJson("expected '\"'".to_string()));
        }
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.next_byte()?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self
                                .bytes
                                .get(self.pos..)
                                .is_some_and(|rest| rest.starts_with(b"\\u"))
                            {
                                return Err(UpdateError::InvalidJson(
                                    "unpaired UTF-16 high surrogate".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(UpdateError::InvalidJson(
                                    "invalid UTF-16 low surrogate".to_string(),
                                ));
                            }
                            let combined = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                UpdateError::InvalidJson("invalid unicode scalar".to_string())
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(UpdateError::InvalidJson(
                                "unpaired UTF-16 low surrogate".to_string(),
                            ));
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                UpdateError::InvalidJson("invalid unicode escape".to_string())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(UpdateError::InvalidJson(format!(
                            "invalid escape sequence at position {}",
                            self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(UpdateError::InvalidJson(format!(
                    "unescaped control character in string at position {}",
                    self.pos
                )));
            } else {
                let start = self.pos;
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
                    UpdateError::InvalidJson("invalid UTF-8 inside JSON string".to_string())
                })?;
                out.push_str(slice);
            }
        }
        Err(UpdateError::InvalidJson(
            "unterminated JSON string".to_string(),
        ))
    }

    fn parse_hex4(&mut self) -> Result<u16, UpdateError> {
        let slice = self
            .bytes
            .get(self.pos..)
            .and_then(|rest| rest.get(..4))
            .ok_or_else(|| UpdateError::InvalidJson("truncated \\uXXXX escape".to_string()))?;
        let text = std::str::from_utf8(slice)
            .map_err(|_| UpdateError::InvalidJson("invalid \\uXXXX escape".to_string()))?;
        let val = u16::from_str_radix(text, 16)
            .map_err(|_| UpdateError::InvalidJson("invalid hex in \\uXXXX escape".to_string()))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, UpdateError> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };

        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(UpdateError::InvalidJson(
                        "leading zero in JSON number".to_string(),
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(UpdateError::InvalidJson(format!(
                    "invalid number at position {start}"
                )));
            }
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(UpdateError::InvalidJson(
                    "expected digit after decimal point".to_string(),
                ));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(UpdateError::InvalidJson(
                    "expected digit in exponent".to_string(),
                ));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }

        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| UpdateError::InvalidJson("invalid number bytes".to_string()))?;

        if !is_float {
            if !negative && let Ok(u) = slice.parse::<u64>() {
                return Ok(JsonValue::Uint(u));
            }
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
        }

        let f = slice
            .parse::<f64>()
            .map_err(|_| UpdateError::InvalidJson(format!("invalid float '{slice}'")))?;
        if !f.is_finite() {
            return Err(UpdateError::InvalidJson(
                "non-finite JSON number".to_string(),
            ));
        }
        Ok(JsonValue::Float)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sha256() -> String {
        "a".repeat(64)
    }

    fn sample_sha512_b64() -> String {
        format!("{}==", "A".repeat(86))
    }

    fn make_asset(name: &str, state: &str, size: u64) -> GitHubReleaseAsset {
        GitHubReleaseAsset {
            name: name.to_string(),
            state: Some(state.to_string()),
            size,
            browser_download_url: Some(format!(
                "https://github.com/Gerbzz/SkyStrike/releases/download/v0.5.0/{name}"
            )),
            digest: None,
        }
    }

    fn make_release(
        tag: &str,
        draft: bool,
        prerelease: bool,
        assets: Vec<GitHubReleaseAsset>,
    ) -> GitHubRelease {
        GitHubRelease {
            tag_name: tag.to_string(),
            draft,
            prerelease,
            html_url: Some(format!(
                "https://github.com/Gerbzz/SkyStrike/releases/tag/{tag}"
            )),
            published_at: Some("2026-12-20T12:00:00Z".to_string()),
            body: Some("Release notes".to_string()),
            assets,
        }
    }

    #[test]
    fn semver_parsing_and_ordering() {
        assert_eq!(SemVer::parse("0.4.0").unwrap(), SemVer::new(0, 4, 0));
        assert_eq!(
            SemVer::parse(" 1.20.300 \n").unwrap(),
            SemVer::new(1, 20, 300)
        );
        assert_eq!(SemVer::parse("0.0.0").unwrap(), SemVer::new(0, 0, 0));
        assert_eq!(SemVer::parse_tag("v1.2.3"), Some(SemVer::new(1, 2, 3)));
        assert_eq!(SemVer::new(0, 4, 1).tag(), "v0.4.1");

        // Reject malformed versions
        for bad in [
            "",
            "v1.2.3",
            "1.2",
            "1.2.3.4",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-rc1",
            "1.2.3+build",
            "-1.2.3",
            "1.2.123456789", // 9 digits exceeds max 8
            "a.b.c",
        ] {
            assert!(SemVer::parse(bad).is_err(), "expected error for {bad:?}");
        }

        // Strict tag parsing rejects whitespace inside tag
        assert_eq!(SemVer::parse_tag("1.2.3"), None);
        assert_eq!(SemVer::parse_tag("v 1.2.3"), None);
        assert_eq!(SemVer::parse_tag("v1.2.3 "), None);

        // Strict anti-downgrade and anti-same-version comparison
        assert!(is_newer("0.4.1", "0.4.0"));
        assert!(is_newer("1.0.0", "0.99.99"));
        assert!(!is_newer("0.4.0", "0.4.0"));
        assert!(!is_newer("0.3.9", "0.4.0"));
        assert!(!is_newer("v0.5.0", "0.4.0"));
        assert!(!is_newer("0.5.0-beta.1", "0.4.0"));
    }

    #[test]
    fn default_feed_targets_gerbzz_skystrike_and_pins_hosts() {
        let feed = UpdateFeed::default();
        assert_eq!(feed.repo, "Gerbzz/SkyStrike");
        assert_eq!(feed.releases_api_url(), GITHUB_RELEASES_API_URL);
        assert_eq!(feed.releases_page_url(), GITHUB_RELEASES_URL);
        assert_eq!(
            feed.release_tag_url(SemVer::new(0, 5, 0)),
            "https://github.com/Gerbzz/SkyStrike/releases/tag/v0.5.0"
        );
        assert_eq!(
            feed.asset_download_url("v0.5.0", "SkyStrike-0.5.0-win-x64-Setup.exe"),
            "https://github.com/Gerbzz/SkyStrike/releases/download/v0.5.0/SkyStrike-0.5.0-win-x64-Setup.exe"
        );
        assert_eq!(
            feed.generic_feed_url(SemVer::new(0, 5, 0)),
            "https://github.com/Gerbzz/SkyStrike/releases/download/v0.5.0/"
        );

        // Allowed HTTPS GitHub URLs
        let objects_url = "https://objects.githubusercontent.com/github-production-release-asset/1";
        let assets_url = "https://release-assets.githubusercontent.com/file.exe";
        assert!(feed.validate_url(GITHUB_RELEASES_API_URL).is_ok());
        assert!(feed.validate_url(objects_url).is_ok());
        assert!(feed.validate_url(assets_url).is_ok());

        // Disallowed schemes, hosts, ports, and credentials
        let http_url = "http://github.com/Gerbzz/SkyStrike";
        let evil_url = "https://evil.example.com/SkyStrike.exe";
        assert!(feed.validate_url(http_url).is_err());
        assert!(feed.validate_url(evil_url).is_err());
        assert!(feed.validate_url("https://github.com.evil.com/x").is_err());
        assert!(feed.validate_url("https://user:pass@github.com/x").is_err());
        assert!(feed.validate_url("https://github.com:8443/x").is_err());
    }

    #[test]
    fn loopback_feed_allows_only_local_http_with_port() {
        let local = UpdateFeed::loopback("http://127.0.0.1:9911/", DEFAULT_REPOSITORY).unwrap();
        let ok_url = "http://127.0.0.1:9911/api/repos/Gerbzz/SkyStrike/releases";
        let gh_url = "https://github.com/Gerbzz/SkyStrike";
        assert!(local.validate_url(ok_url).is_ok());
        assert!(local.validate_url("http://127.0.0.1:9912/other").is_err());
        assert!(local.validate_url(gh_url).is_err());

        assert!(UpdateFeed::loopback("http://192.168.1.5:8080", DEFAULT_REPOSITORY).is_err());
        assert!(UpdateFeed::loopback("http://127.0.0.1", DEFAULT_REPOSITORY).is_err());
        assert!(UpdateFeed::loopback("https://127.0.0.1:8080", DEFAULT_REPOSITORY).is_err());
    }

    #[test]
    fn find_update_selects_highest_compatible_windows_release() {
        let feed = UpdateFeed::default();
        let releases = vec![
            // Newer tag, but prerelease -> ignored
            make_release(
                "v0.9.0",
                false,
                true,
                vec![
                    make_asset("SkyStrike-0.9.0-win-x64-Setup.exe", "uploaded", 10_000),
                    make_asset("latest.yml", "uploaded", 512),
                ],
            ),
            // Newer tag, but draft -> ignored
            make_release(
                "v0.8.0",
                true,
                false,
                vec![make_asset(
                    "SkyStrike-0.8.0-win-x64-Setup.exe",
                    "uploaded",
                    10_000,
                )],
            ),
            // Newer tag, but macOS-only -> skipped for WindowsX64
            make_release(
                "v0.7.0",
                false,
                false,
                vec![
                    make_asset("SkyStrike-0.7.0-mac-arm64.zip", "uploaded", 10_000),
                    make_asset("latest-mac.yml", "uploaded", 512),
                ],
            ),
            // Compatible Windows release with still-uploading asset -> skipped
            make_release(
                "v0.6.0",
                false,
                false,
                vec![make_asset(
                    "SkyStrike-0.6.0-win-x64-Setup.exe",
                    "starter",
                    10_000,
                )],
            ),
            // Compatible Windows release with auto-updater metadata -> picked!
            make_release(
                "v0.5.0",
                false,
                false,
                vec![
                    GitHubReleaseAsset {
                        digest: Some(format!("sha256:{}", sample_sha256())),
                        ..make_asset("SkyStrike-0.5.0-win-x64-Setup.exe", "uploaded", 42_000)
                    },
                    make_asset("latest.yml", "uploaded", 320),
                ],
            ),
            // Older compatible release -> ignored once 0.5.0 is seen
            make_release(
                "v0.4.1",
                false,
                false,
                vec![make_asset(
                    "SkyStrike-0.4.1-win-x64-Setup.exe",
                    "uploaded",
                    40_000,
                )],
            ),
        ];

        let candidate = find_update(&releases, "0.4.0", TargetPlatform::WindowsX64, &feed)
            .unwrap()
            .expect("should find v0.5.0");
        assert_eq!(candidate.version, SemVer::new(0, 5, 0));
        assert_eq!(candidate.tag, "v0.5.0");
        assert_eq!(candidate.selected_file, "SkyStrike-0.5.0-win-x64-Setup.exe");
        assert_eq!(candidate.selected_size, 42_000);
        assert_eq!(candidate.selected_sha256, Some(sample_sha256()));
        assert!(candidate.automatic);
        assert_eq!(
            candidate.release_url,
            "https://github.com/Gerbzz/SkyStrike/releases/tag/v0.5.0"
        );

        // Same version or newer current version yields None
        assert_eq!(
            find_update(&releases, "0.5.0", TargetPlatform::WindowsX64, &feed).unwrap(),
            None
        );
        // Invalid current version is an error
        let bad = find_update(
            &releases,
            "not-a-version",
            TargetPlatform::WindowsX64,
            &feed,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn find_update_manual_fallback_on_macos_and_linux() {
        let feed = UpdateFeed::default();
        let releases = vec![make_release(
            "v0.6.0",
            false,
            false,
            vec![
                make_asset("SkyStrike-0.6.0-mac-arm64.dmg", "uploaded", 50_000),
                make_asset("SkyStrike-0.6.0-linux-arm64.AppImage", "uploaded", 60_000),
                make_asset("latest-linux-arm64.yml", "uploaded", 300),
            ],
        )];

        // macOS has only .dmg (no .zip / latest-mac.yml) -> manual only
        let mac = find_update(&releases, "0.4.0", TargetPlatform::MacosArm64, &feed)
            .unwrap()
            .unwrap();
        assert_eq!(mac.selected_file, "SkyStrike-0.6.0-mac-arm64.dmg");
        assert!(!mac.automatic);

        // Linux arm64 has AppImage + latest-linux-arm64.yml -> automatic
        let linux = find_update(&releases, "0.4.0", TargetPlatform::LinuxArm64, &feed)
            .unwrap()
            .unwrap();
        assert_eq!(linux.selected_file, "SkyStrike-0.6.0-linux-arm64.AppImage");
        assert!(linux.automatic);
    }

    #[test]
    fn parse_github_releases_json_and_find_update_end_to_end() {
        let raw = r#"[
            {
                "tag_name": "v0.5.2",
                "draft": false,
                "prerelease": false,
                "published_at": "2026-12-27T10:00:00Z",
                "body": "Fixes & \"quotes\" \u2713 \uD83D\uDE80",
                "assets": [
                    {
                        "name": "SkyStrike-0.5.2-win-x64-Setup.exe",
                        "state": "uploaded",
                        "size": 12345678,
                        "browser_download_url": "https://evil.example/ignored.exe"
                    },
                    {
                        "name": "latest.yml",
                        "state": "uploaded",
                        "size": 256
                    }
                ]
            }
        ]"#;

        let releases = parse_github_releases_json(raw).unwrap();
        assert_eq!(releases.len(), 1);
        assert_eq!(releases[0].body.as_deref(), Some("Fixes & \"quotes\" ✓ 🚀"));

        let feed = UpdateFeed::default();
        let candidate = find_update(&releases, "0.4.0", TargetPlatform::WindowsX64, &feed)
            .unwrap()
            .unwrap();
        assert_eq!(candidate.version, SemVer::new(0, 5, 2));
        // Download URL is synthesized from feed, NEVER taken from browser_download_url!
        assert_eq!(
            candidate.download_url,
            "https://github.com/Gerbzz/SkyStrike/releases/download/v0.5.2/SkyStrike-0.5.2-win-x64-Setup.exe"
        );
    }

    #[test]
    fn verify_manifest_checks_version_filenames_and_sha512() {
        let feed = UpdateFeed::default();
        let target = ReleaseCandidate {
            version: SemVer::new(0, 5, 0),
            tag: "v0.5.0".to_string(),
            file: "SkyStrike-0.5.0-mac-arm64.zip".to_string(),
            manual_file: "SkyStrike-0.5.0-mac-arm64.dmg".to_string(),
            selected_file: "SkyStrike-0.5.0-mac-arm64.zip".to_string(),
            selected_size: 1000,
            selected_sha256: None,
            automatic: true,
            release_url: feed.release_tag_url(SemVer::new(0, 5, 0)),
            download_url: feed.asset_download_url("v0.5.0", "SkyStrike-0.5.0-mac-arm64.zip"),
            published_at: None,
        };

        let valid = UpdaterManifestInfo {
            version: "0.5.0".to_string(),
            files: vec![
                ManifestFileEntry {
                    url: "SkyStrike-0.5.0-mac-arm64.zip".to_string(),
                    sha512: sample_sha512_b64(),
                },
                ManifestFileEntry {
                    url: "SkyStrike-0.5.0-mac-arm64.dmg".to_string(),
                    sha512: sample_sha512_b64(),
                },
            ],
        };
        assert!(verify_manifest(&valid, &target).is_ok());

        // Wrong version
        let mut bad_ver = valid.clone();
        bad_ver.version = "0.5.1".to_string();
        assert!(verify_manifest(&bad_ver, &target).is_err());

        // Unexpected extra file
        let mut bad_file = valid.clone();
        bad_file.files.push(ManifestFileEntry {
            url: "malware.exe".to_string(),
            sha512: sample_sha512_b64(),
        });
        assert!(verify_manifest(&bad_file, &target).is_err());

        // Invalid SHA-512
        let mut bad_hash = valid.clone();
        bad_hash.files[0].sha512 = "not-a-sha512".to_string();
        assert!(verify_manifest(&bad_hash, &target).is_err());
    }

    #[test]
    fn parse_signed_manifest_enforces_schema_and_asset_rules() {
        let sha = sample_sha256();
        let raw = format!(
            r#"{{
                "schema": 1,
                "version": "0.5.0",
                "tag": "v0.5.0",
                "published": "2026-12-27T00:00:00Z",
                "notes_url": "https://github.com/Gerbzz/SkyStrike/releases/tag/v0.5.0",
                "assets": {{
                    "windows-x64": {{
                        "name": "SkyStrike-0.5.0-win-x64-Setup.exe",
                        "sha256": "{sha}",
                        "size": 9876543,
                        "publisher": "Gerbzz"
                    }},
                    "macos-arm64": {{
                        "name": "SkyStrike-0.5.0-mac-arm64.dmg",
                        "sha256": "{sha}",
                        "size": 8765432,
                        "team_id": "AB12CD34EF"
                    }}
                }}
            }}"#
        );

        let manifest = parse_signed_manifest(raw.as_bytes()).unwrap();
        assert_eq!(manifest.version, SemVer::new(0, 5, 0));
        assert_eq!(manifest.assets.len(), 2);
        assert_eq!(
            manifest.assets["windows-x64"].publisher.as_deref(),
            Some("Gerbzz")
        );
        assert_eq!(
            manifest.assets["macos-arm64"].team_id.as_deref(),
            Some("AB12CD34EF")
        );

        // Reject path traversal in asset name
        let bad_name = raw.replace("SkyStrike-0.5.0-win-x64-Setup.exe", "foo..bar.exe");
        assert!(parse_signed_manifest(bad_name.as_bytes()).is_err());

        // Reject schema != 1
        let bad_schema = raw.replace("\"schema\": 1", "\"schema\": 2");
        assert!(parse_signed_manifest(bad_schema.as_bytes()).is_err());

        // Reject mismatched tag
        let bad_tag = raw.replace("\"tag\": \"v0.5.0\"", "\"tag\": \"v0.5.1\"");
        assert!(parse_signed_manifest(bad_tag.as_bytes()).is_err());
    }

    #[test]
    fn parse_outcome_and_progress_match_swift_behavior() {
        let sha = sample_sha256();
        let stdout = format!(
            "debug line before json\n{{\"status\":\"available\",\"version\":\"0.5.0\",\"tag\":\"v0.5.0\",\"notes_url\":\"https://github.com/Gerbzz/SkyStrike/releases/tag/v0.5.0\",\"releases_url\":\"https://github.com/Gerbzz/SkyStrike/releases\",\"asset\":{{\"name\":\"SkyStrike-0.5.0-win-x64-Setup.exe\",\"size\":1024,\"sha256\":\"{sha}\",\"publisher\":\"Gerbzz\"}}}}\n"
        );
        let outcome = parse_outcome(stdout.as_bytes(), "0.4.0");
        match &outcome {
            UpdateOutcome::Available(offer) => {
                assert_eq!(offer.version, "0.5.0");
                assert_eq!(offer.tag, "v0.5.0");
                assert_eq!(offer.asset.size, 1024);
                assert_eq!(offer.asset.publisher.as_deref(), Some("Gerbzz"));
            }
            other => panic!("expected Available, got {other:?}"),
        }

        // Downgrade / equal version is refused
        let refused = parse_outcome(stdout.as_bytes(), "0.5.0");
        assert!(matches!(refused, UpdateOutcome::Failed { .. }));

        // Downloaded requires absolute path (supports both Windows and Unix)
        let dl_win = format!(
            r#"{{"status":"downloaded","version":"0.5.0","tag":"v0.5.0","path":"C:\\Users\\Neil\\Downloads\\SkyStrike.exe","asset":{{"name":"SkyStrike.exe","size":1024,"sha256":"{sha}"}}}}"#
        );
        assert!(matches!(
            parse_outcome(dl_win.as_bytes(), "0.4.0"),
            UpdateOutcome::Downloaded(_)
        ));
        let dl_rel = format!(
            r#"{{"status":"downloaded","version":"0.5.0","tag":"v0.5.0","path":"relative\\SkyStrike.exe","asset":{{"name":"SkyStrike.exe","size":1024,"sha256":"{sha}"}}}}"#
        );
        assert!(matches!(
            parse_outcome(dl_rel.as_bytes(), "0.4.0"),
            UpdateOutcome::Failed { .. }
        ));

        // Progress parsing
        let p = parse_progress(r#"{"progress": 250, "total": 1000}"#).unwrap();
        assert_eq!(
            p,
            DownloadProgress {
                done: 250,
                total: 1000
            }
        );
        assert_eq!(p.percent(), 25);
        assert_eq!(parse_progress(r#"{"progress": 10, "total": 0}"#), None);
        assert_eq!(parse_progress("not json"), None);
    }

    #[test]
    fn scheduling_next_action_and_install_gate() {
        let t0 = 1_700_000_000u64;
        // User always checks
        assert!(should_check(CheckTrigger::User, false, Some(t0), t0));
        // Daily requires opt-in
        assert!(!should_check(CheckTrigger::Daily, false, None, t0));
        assert!(should_check(CheckTrigger::Daily, true, None, t0));
        // Within 24h -> false; at 24h -> true; clock went backwards -> true
        assert!(!should_check(
            CheckTrigger::Daily,
            true,
            Some(t0),
            t0 + DAILY_CHECK_INTERVAL_SECS - 1
        ));
        assert!(should_check(
            CheckTrigger::Daily,
            true,
            Some(t0),
            t0 + DAILY_CHECK_INTERVAL_SECS
        ));
        assert!(should_check(CheckTrigger::Daily, true, Some(t0), t0 - 10));

        // NextAction routing
        let up = UpdateOutcome::UpToDate("Up to date.".into());
        assert_eq!(
            next_action(&up, CheckTrigger::User),
            NextAction::TellUser("Up to date.".into())
        );
        assert_eq!(next_action(&up, CheckTrigger::Daily), NextAction::StayQuiet);

        // InstallGate
        assert_eq!(install_gate(false), InstallGate::Ready);
        assert_eq!(
            install_gate(true),
            InstallGate::WaitForTask(STOP_TASK_FIRST.to_string())
        );
    }

    #[test]
    fn self_install_detection_per_platform() {
        assert!(can_install_itself(&SelfInstallContext {
            platform: TargetPlatform::WindowsX64,
            exec_path: r"C:\Program Files\SkyStrike\SkyStrike.exe".into(),
            uninstaller_exists: true,
            appimage_path: None,
            appimage_dir_writable: false,
        }));
        assert!(!can_install_itself(&SelfInstallContext {
            platform: TargetPlatform::WindowsX64,
            exec_path: r"C:\Portable\SkyStrike.exe".into(),
            uninstaller_exists: false,
            appimage_path: None,
            appimage_dir_writable: false,
        }));
        assert!(!can_install_itself(&SelfInstallContext {
            platform: TargetPlatform::MacosArm64,
            exec_path: "/Volumes/SkyStrike/SkyStrike.app/Contents/MacOS/SkyStrike".into(),
            uninstaller_exists: false,
            appimage_path: None,
            appimage_dir_writable: false,
        }));
        assert!(!can_install_itself(&SelfInstallContext {
            platform: TargetPlatform::MacosArm64,
            exec_path: "/private/var/folders/x/AppTranslocation/123/d/SkyStrike.app".into(),
            uninstaller_exists: false,
            appimage_path: None,
            appimage_dir_writable: false,
        }));
        assert!(can_install_itself(&SelfInstallContext {
            platform: TargetPlatform::LinuxX64,
            exec_path: "/tmp/.mount_Sky/skystrike".into(),
            uninstaller_exists: false,
            appimage_path: Some("/home/user/Applications/SkyStrike.AppImage".into()),
            appimage_dir_writable: true,
        }));
    }

    #[test]
    fn coordinator_lifecycle_and_quiet_to_manual_join() {
        let mut coord = UpdateCoordinator::new(
            SemVer::new(0, 4, 0),
            TargetPlatform::WindowsX64,
            UpdateFeed::default(),
            true,
        );
        assert!(coord.should_tell_about_updates());
        let plan = coord.schedule(Some(true));
        assert!(plan.enabled);
        assert_eq!(plan.initial_delay_secs, Some(LAUNCH_CHECK_DELAY_SECS));
        assert!(!coord.should_tell_about_updates());

        // Start a quiet daily check
        assert_eq!(
            coord.begin_check(CheckTrigger::Daily),
            CheckStartDisposition::Proceed
        );
        let releases = vec![make_release(
            "v0.5.0",
            false,
            false,
            vec![
                make_asset("SkyStrike-0.5.0-win-x64-Setup.exe", "uploaded", 5000),
                make_asset("latest.yml", "uploaded", 200),
            ],
        )];
        let res = coord
            .resolve_releases(&releases, 1_700_000_000, true)
            .unwrap();
        let candidate = match res {
            CheckResolution::BeginAutoDownload(c) => c,
            other => panic!("expected BeginAutoDownload, got {other:?}"),
        };

        // Start downloading quietly
        coord.mark_download_started(candidate.version);
        let quiet_prog = coord.record_download_progress(1000, 5000).unwrap();
        assert_eq!(quiet_prog.message, "Getting SkyStrike 0.5.0");
        assert_eq!(quiet_prog.percent, None);

        // User clicks "Check for Updates..." mid-download -> joins & becomes interactive
        assert_eq!(
            coord.begin_check(CheckTrigger::User),
            CheckStartDisposition::JoinedInFlight {
                downloading: Some((SemVer::new(0, 5, 0), 20)),
            }
        );
        let interactive_prog = coord.record_download_progress(3000, 5000).unwrap();
        assert_eq!(interactive_prog.percent, Some(60));

        // Finish download and verify restart gating
        coord.mark_download_complete(candidate.clone());
        coord.finish_check();
        assert_eq!(
            coord.can_restart(true),
            Err(InstallGate::WaitForTask(STOP_TASK_FIRST.to_string()))
        );
        assert_eq!(coord.can_restart(false), Ok(Some(&candidate)));
    }

    #[test]
    fn pick_signed_release_requires_manifest_and_signature() {
        let releases = vec![
            make_release(
                "v0.6.0",
                false,
                false,
                vec![make_asset(MANIFEST_NAME, "uploaded", 1000)],
            ),
            make_release(
                "v0.5.0",
                false,
                false,
                vec![
                    make_asset(MANIFEST_NAME, "uploaded", 1000),
                    make_asset(SIGNATURE_NAME, "uploaded", 128),
                ],
            ),
        ];

        let picked = pick_signed_release(
            &releases,
            SemVer::new(0, 4, 0),
            MANIFEST_NAME,
            SIGNATURE_NAME,
        )
        .unwrap();
        assert_eq!(picked.tag_name, "v0.5.0");
    }

    #[test]
    fn cli_arguments_and_http_status_messages() {
        assert_eq!(
            check_arguments("0.4.0", TargetPlatform::WindowsX64),
            vec![
                "update",
                "check",
                "--json",
                "--current",
                "0.4.0",
                "--platform",
                "windows-x64",
            ]
        );
        assert_eq!(
            download_arguments("0.4.0", r"C:\Temp", TargetPlatform::WindowsX64),
            vec![
                "update",
                "download",
                "--json",
                "--progress",
                "--current",
                "0.4.0",
                "--platform",
                "windows-x64",
                "--to",
                r"C:\Temp",
            ]
        );
        assert!(http_status_message(404).contains("not found"));
        assert!(http_status_message(429).contains("limiting"));
        assert!(http_status_message(503).contains("503"));
    }

    #[test]
    fn parse_outcome_all_status_variants_and_error_cases() {
        assert_eq!(
            parse_outcome(br#"{"status":"up_to_date","message":"All good."}"#, "0.4.0"),
            UpdateOutcome::UpToDate("All good.".to_string())
        );
        assert_eq!(
            parse_outcome(
                br#"{"status":"no_key","message":"Unsigned build.","releases_url":"https://github.com/Gerbzz/SkyStrike/releases"}"#,
                "0.4.0"
            ),
            UpdateOutcome::NoKey {
                message: "Unsigned build.".to_string(),
                releases_url: Some(GITHUB_RELEASES_URL.to_string()),
            }
        );
        assert_eq!(
            parse_outcome(
                br#"{"status":"no_build","message":"No ARM build."}"#,
                "0.4.0"
            ),
            UpdateOutcome::NoBuild("No ARM build.".to_string())
        );
        assert_eq!(
            parse_outcome(
                br#"{"status":"error","error":"Rate limited","releases_url":"https://github.com/Gerbzz/SkyStrike/releases"}"#,
                "0.4.0"
            ),
            UpdateOutcome::Failed {
                message: "Rate limited".to_string(),
                releases_url: Some(GITHUB_RELEASES_URL.to_string()),
            }
        );
        assert!(matches!(
            parse_outcome(b"not json at all", "0.4.0"),
            UpdateOutcome::Failed { .. }
        ));
        assert!(matches!(
            parse_outcome(br#"{"status":"mystery"}"#, "0.4.0"),
            UpdateOutcome::Failed { .. }
        ));
    }

    #[test]
    fn platform_mapping_validators_and_json_edge_cases() {
        assert_eq!(
            TargetPlatform::from_os_arch("win32", "x64"),
            Some(TargetPlatform::WindowsX64)
        );
        assert_eq!(
            TargetPlatform::from_os_arch("windows", "aarch64"),
            Some(TargetPlatform::WindowsArm64)
        );
        assert_eq!(
            TargetPlatform::from_os_arch("darwin", "arm64"),
            Some(TargetPlatform::MacosArm64)
        );
        assert_eq!(
            TargetPlatform::from_os_arch("linux", "x86_64"),
            Some(TargetPlatform::LinuxX64)
        );
        assert_eq!(TargetPlatform::from_os_arch("freebsd", "x64"), None);

        assert!(is_valid_asset_name("SkyStrike-0.5.0-win-x64-Setup.exe"));
        assert!(!is_valid_asset_name("../evil.exe"));
        assert!(!is_valid_asset_name(".hidden"));
        assert!(is_valid_team_id("A1B2C3D4E5"));
        assert!(!is_valid_team_id("a1b2c3d4e5"));
        assert!(is_valid_sha256_hex(&sample_sha256()));
        assert!(!is_valid_sha256_hex(&"A".repeat(64)));
        assert!(is_valid_sha512_base64(&sample_sha512_b64()));
        assert!(!is_valid_sha512_base64("short=="));

        // SystemTime helper
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        assert!(should_check_system_time(
            CheckTrigger::Daily,
            true,
            Some(t),
            t + std::time::Duration::from_secs(DAILY_CHECK_INTERVAL_SECS)
        ));

        // JSON parser edge cases
        assert!(parse_json(r#"{"a": -42, "b": 3.14e-2, "c": null, "d": [true, false]}"#).is_ok());
        assert!(parse_json(r#"{"bad": 01}"#).is_err());
        assert!(parse_json(r#"{"bad": "\uD83D"}"#).is_err());
        assert!(parse_json(r#"{} trailing"#).is_err());
        let deep = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH + 1),
            "]".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(parse_json(&deep).is_err());
    }

    #[test]
    fn coordinator_manual_flows_and_failure_cleanup() {
        let mut coord = UpdateCoordinator::new(
            SemVer::new(0, 4, 0),
            TargetPlatform::WindowsX64,
            UpdateFeed::default(),
            true,
        );
        assert_eq!(coord.release_page_url(None), GITHUB_RELEASES_URL);

        // Manual check with no newer release
        assert_eq!(
            coord.begin_check(CheckTrigger::User),
            CheckStartDisposition::Proceed
        );
        assert_eq!(
            coord.resolve_releases(&[], 1_700_000_000, true).unwrap(),
            CheckResolution::UpToDate {
                current: SemVer::new(0, 4, 0),
            }
        );
        coord.finish_check();

        // Manual check on portable install -> PromptManualRelease
        let releases = vec![make_release(
            "v0.5.0",
            false,
            false,
            vec![
                make_asset("SkyStrike-0.5.0-win-x64-Setup.exe", "uploaded", 5000),
                make_asset("latest.yml", "uploaded", 200),
            ],
        )];
        assert_eq!(
            coord.begin_check(CheckTrigger::User),
            CheckStartDisposition::Proceed
        );
        let res = coord
            .resolve_releases(&releases, 1_700_000_100, false)
            .unwrap();
        let cand = match res {
            CheckResolution::PromptManualRelease(c) => c,
            other => panic!("expected PromptManualRelease, got {other:?}"),
        };
        assert_eq!(
            coord.release_page_url(Some(&cand)),
            "https://github.com/Gerbzz/SkyStrike/releases/tag/v0.5.0"
        );
        coord.mark_download_complete(cand);
        assert!(coord.ready_update().is_some());
        coord.mark_download_failed();
        assert!(coord.ready_update().is_none());
        coord.dismiss_offer();
        assert!(coord.current_offer().is_none());
        coord.finish_check();
    }
}
