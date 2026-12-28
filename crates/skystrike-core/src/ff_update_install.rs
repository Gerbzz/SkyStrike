//! Built-in update installer (signature trust rules, staging, bundle swap,
//! launch/brain health tracking, and rollback) plus the pure-state-machine
//! on-device speech model installer.
//!
//! Clean-room pure-Rust port of Freefall's `UpdateInstall.swift` and
//! `SpeechInstall.swift` (along with the `LocalSpeechModel` and
//! `SpeechModelState` protocol types from `Protocol.swift`).
//!
//! # Security Properties
//! - A running Developer ID build only accepts an update signed by the same
//!   Apple-anchored team ID **and** named by the signed update manifest.
//! - A tampered running build refuses every update regardless of candidate.
//! - Team IDs injected into [`developer_id_requirement`] are restricted to
//!   exactly 10 ASCII uppercase/digit characters via
//!   [`crate::ff_update_check::is_valid_team_id`].
//! - Staging inspects `Freefall.app` with `symlink_metadata` (`lstat`) and
//!   refuses symlinks or plain files, re-verifies the staged bundle immediately
//!   before replacing the running app, and rolls back automatically if the
//!   replacement step fails.
//! - No `unsafe` code and no extra dependencies beyond `std`, `serde`, and
//!   `thiserror`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ff_update_check::{is_newer, is_valid_team_id};

// ---------------------------------------------------------------------------
// Constants — UpdateInstall
// ---------------------------------------------------------------------------

/// User-facing notice shown when installing an ad-hoc signed update.
pub const ADHOC_NOTE: &str = "This build is not notarized. Freefall checked the signed update \
manifest and the download's SHA-256 instead. After the restart, macOS will ask you to allow \
Screen Recording, Accessibility and Microphone again.";

/// User-facing refusal message when the currently running app's signature is invalid.
pub const RUNNING_BROKEN: &str =
    "Your installed Freefall's signature does not verify; reinstall from the releases page.";

/// Consecutive brain startup failures after an update before offering rollback.
pub const FAILURES_BEFORE_ROLLBACK: u32 = 2;

/// Subdirectory inside the profile holding temporary mount points.
pub const UPDATES_DIR_NAME: &str = "Updates";

/// Backup bundle name stored in the profile for rollback.
pub const PREVIOUS_APP_NAME: &str = "Freefall-previous.app";

/// Temporary staged bundle name placed next to the running app.
pub const STAGED_APP_NAME: &str = ".Freefall-update.app";

/// Temporary backup name placed next to the running app during replacement.
pub const BACKUP_APP_NAME: &str = ".Freefall-previous.app";

/// State file stored in the profile across restarts.
pub const STATE_FILE_NAME: &str = "update-state.json";

/// Expected app bundle directory name inside the mounted update image.
pub const APP_BUNDLE_NAME: &str = "Freefall.app";

const MAX_PLIST_DEPTH: usize = 32;
const MAX_JSON_DEPTH: usize = 32;

static MOUNT_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Failure returned by disk-image mounting, staging, install, or rollback.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct UpdateInstallError {
    pub message: String,
}

impl UpdateInstallError {
    /// Constructs a new [`UpdateInstallError`] with a user-facing message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Alias matching Freefall's `UpdateInstall.Failure` name.
pub type Failure = UpdateInstallError;

// ---------------------------------------------------------------------------
// Code Signatures & Trust Rules
// ---------------------------------------------------------------------------

/// Summary of an app bundle's code signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signature {
    pub valid: bool,
    pub team_id: Option<String>,
    pub adhoc: bool,
    pub identifier: Option<String>,
}

impl Signature {
    /// Constructs a signature record.
    pub fn new(
        valid: bool,
        team_id: Option<String>,
        adhoc: bool,
        identifier: Option<String>,
    ) -> Self {
        Self {
            valid,
            team_id,
            adhoc,
            identifier,
        }
    }

    /// Represents a missing or unreadable signature.
    pub const fn unsigned() -> Self {
        Self {
            valid: false,
            team_id: None,
            adhoc: false,
            identifier: None,
        }
    }
}

/// Reads an app bundle's signature. Tests inject a fake implementation.
pub trait SignatureChecking {
    /// Returns the bundle's signature.
    ///
    /// When `team` is `Some(t)`, `valid` must be `true` only if the signature
    /// also chains to Apple as a Developer ID certificate for team `t` (see
    /// [`developer_id_requirement`]). A team ID read from a signature alone
    /// proves nothing: any self-signed certificate can carry one.
    fn signature(&self, bundle: &Path, team: Option<&str>) -> Signature;
}

/// Builds the Apple-anchored designated requirement string for a Developer ID
/// Application certificate belonging to `team`.
///
/// Returns `None` for anything that is not a 10-character uppercase ASCII
/// alphanumeric team ID, preventing requirement-text injection.
pub fn developer_id_requirement(team: &str) -> Option<String> {
    if !is_valid_team_id(team) {
        return None;
    }
    Some(format!(
        "anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] \
         and certificate leaf[subject.OU] = \"{team}\""
    ))
}

/// Default platform signature checker.
///
/// In this pure-Rust crate without macOS `Security.framework` bindings, this
/// fails closed by returning [`Signature::unsigned`]. Platform integrations on
/// macOS can inject a `SecStaticCode`-backed [`SignatureChecking`] impl.
#[derive(Debug, Default, Clone, Copy)]
pub struct SecSignatureChecker;

impl SecSignatureChecker {
    pub const fn new() -> Self {
        Self
    }
}

impl SignatureChecking for SecSignatureChecker {
    fn signature(&self, _bundle: &Path, team: Option<&str>) -> Signature {
        if let Some(t) = team
            && developer_id_requirement(t).is_none()
        {
            return Signature::unsigned();
        }
        Signature::unsigned()
    }
}

/// Outcome of comparing the running and candidate bundle signatures against the
/// signed manifest's team identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Trust {
    /// Update may be staged/installed; `note` is surfaced in the restart prompt.
    Accept { note: Option<String> },
    /// Update must be refused with the given user-facing explanation.
    Refuse(String),
}

/// Evaluates whether `candidate` may replace `running`.
///
/// Rules:
/// - A running build whose own signature does not verify refuses every update.
/// - A candidate whose signature does not verify is refused.
/// - A running Developer ID build (non-empty `team_id`, not `adhoc`) accepts
///   only a non-adhoc candidate with the same `team_id` **and** a matching
///   `manifest_team_id`.
/// - A running ad-hoc build relies on the signed manifest + SHA-256 already
///   verified upstream and attaches [`ADHOC_NOTE`].
pub fn trust(running: &Signature, candidate: &Signature, manifest_team_id: Option<&str>) -> Trust {
    if !running.valid {
        return Trust::Refuse(RUNNING_BROKEN.to_string());
    }
    if !candidate.valid {
        return Trust::Refuse(
            "The downloaded app's code signature is broken, so it was not installed.".to_string(),
        );
    }
    if let Some(team) = running.team_id.as_deref()
        && !team.is_empty()
        && !running.adhoc
    {
        if candidate.team_id.as_deref() != Some(team) || candidate.adhoc {
            let other = candidate.team_id.as_deref().unwrap_or("none");
            return Trust::Refuse(format!(
                "The downloaded app is signed by a different developer ({other}), so it was not installed."
            ));
        }
        if manifest_team_id != Some(team) {
            let other = manifest_team_id.unwrap_or("none");
            return Trust::Refuse(format!(
                "The signed manifest names another developer ({other}), so the update was not installed."
            ));
        }
        return Trust::Accept { note: None };
    }
    Trust::Accept {
        note: Some(ADHOC_NOTE.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Disk Image Mounting
// ---------------------------------------------------------------------------

/// Mounts and detaches update disk images. Tests inject a folder-based fake.
pub trait DiskImageMounting {
    /// Attaches `dmg` at `mount_point`, returning the whole-disk device path
    /// (e.g. `"/dev/disk7"`) when known so [`Self::detach`] can release it even
    /// if the volume has already unmounted.
    fn attach(&self, dmg: &Path, mount_point: &Path) -> Result<Option<String>, UpdateInstallError>;

    /// Detaches `mount_point` (preferring `device` when supplied).
    fn detach(&self, mount_point: &Path, device: Option<&str>);
}

/// macOS `hdiutil` disk image mounter.
///
/// Uses read-only, `-nobrowse`, `-noautoopen`, and `-plist` on macOS. On other
/// platforms [`Self::attach`] returns an error and [`Self::detach`] is a no-op.
#[derive(Debug, Default, Clone, Copy)]
pub struct Hdiutil;

impl Hdiutil {
    pub const fn new() -> Self {
        Self
    }

    /// Extracts the whole-disk entry (e.g. `/dev/disk7`, preferring it over
    /// `/dev/disk7s1`) from `hdiutil attach -plist` XML output.
    pub fn whole_disk_from_plist(plist: &[u8]) -> Option<String> {
        let text = std::str::from_utf8(plist).ok()?;
        let root = parse_plist_root(text)?;
        let entities = root.as_dict()?.get("system-entities")?.as_array()?;
        entities
            .iter()
            .filter_map(|item| item.as_dict()?.get("dev-entry")?.as_string())
            .filter(|entry| entry.starts_with("/dev/disk"))
            .min_by_key(|entry| entry.len())
            .map(ToOwned::to_owned)
    }
}

impl DiskImageMounting for Hdiutil {
    #[cfg(target_os = "macos")]
    fn attach(&self, dmg: &Path, mount_point: &Path) -> Result<Option<String>, UpdateInstallError> {
        use std::process::{Command, Stdio};
        let out = Command::new("/usr/bin/hdiutil")
            .args([
                "attach",
                "-nobrowse",
                "-readonly",
                "-noautoopen",
                "-plist",
                "-mountpoint",
            ])
            .arg(mount_point)
            .arg(dmg)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .map_err(|_| {
                UpdateInstallError::new(
                    "The downloaded disk image could not be opened (hdiutil -1).",
                )
            })?;
        if !out.status.success() {
            let code = out.status.code().unwrap_or(-1);
            return Err(UpdateInstallError::new(format!(
                "The downloaded disk image could not be opened (hdiutil {code})."
            )));
        }
        Ok(Self::whole_disk_from_plist(&out.stdout))
    }

    #[cfg(not(target_os = "macos"))]
    fn attach(
        &self,
        _dmg: &Path,
        _mount_point: &Path,
    ) -> Result<Option<String>, UpdateInstallError> {
        Err(UpdateInstallError::new(
            "The downloaded disk image could not be opened (hdiutil unavailable on this platform).",
        ))
    }

    #[cfg(target_os = "macos")]
    fn detach(&self, mount_point: &Path, device: Option<&str>) {
        use std::process::{Command, Stdio};
        let target = device
            .map(PathBuf::from)
            .unwrap_or_else(|| mount_point.to_path_buf());
        let ok = Command::new("/usr/bin/hdiutil")
            .arg("detach")
            .arg(&target)
            .arg("-quiet")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            let _ = Command::new("/usr/bin/hdiutil")
                .arg("detach")
                .arg(&target)
                .args(["-force", "-quiet"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn detach(&self, _mount_point: &Path, _device: Option<&str>) {}
}

// ---------------------------------------------------------------------------
// Persisted State Across Restart
// ---------------------------------------------------------------------------

/// Contents of `profile/update-state.json`: what was installed over what, and
/// how the new build's brain has behaved since.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateState {
    pub from_version: String,
    pub to_version: String,
    pub app_path: String,
    pub previous_path: String,
    pub launches: u32,
    pub brain_failures: u32,
    pub healthy: bool,
}

impl UpdateState {
    /// Creates a fresh post-install state record.
    pub fn new(
        from_version: impl Into<String>,
        to_version: impl Into<String>,
        app_path: impl Into<String>,
        previous_path: impl Into<String>,
    ) -> Self {
        Self {
            from_version: from_version.into(),
            to_version: to_version.into(),
            app_path: app_path.into(),
            previous_path: previous_path.into(),
            launches: 0,
            brain_failures: 0,
            healthy: false,
        }
    }

    /// Serializes this state as pretty-printed JSON with sorted camelCase keys
    /// matching Freefall's `JSONEncoder` output.
    pub fn to_json_pretty_sorted(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("{\n");
        out.push_str("  \"appPath\": ");
        push_json_string(&mut out, &self.app_path);
        out.push_str(",\n  \"brainFailures\": ");
        let _ = write!(out, "{}", self.brain_failures);
        out.push_str(",\n  \"fromVersion\": ");
        push_json_string(&mut out, &self.from_version);
        out.push_str(",\n  \"healthy\": ");
        out.push_str(if self.healthy { "true" } else { "false" });
        out.push_str(",\n  \"launches\": ");
        let _ = write!(out, "{}", self.launches);
        out.push_str(",\n  \"previousPath\": ");
        push_json_string(&mut out, &self.previous_path);
        out.push_str(",\n  \"toVersion\": ");
        push_json_string(&mut out, &self.to_version);
        out.push_str("\n}\n");
        out
    }

    /// Parses an `update-state.json` payload strictly without `serde_json`.
    pub fn from_json(raw: &str) -> Result<Self, UpdateInstallError> {
        let val = parse_json_root(raw)
            .ok_or_else(|| UpdateInstallError::new("Invalid update-state.json payload."))?;
        let mut obj = match val {
            JsonValue::Object(map) => map,
            _ => {
                return Err(UpdateInstallError::new(
                    "update-state.json must be a JSON object.",
                ));
            }
        };
        fn take_str(
            obj: &mut BTreeMap<String, JsonValue>,
            k: &str,
        ) -> Result<String, UpdateInstallError> {
            match obj.remove(k) {
                Some(JsonValue::String(s)) => Ok(s),
                _ => Err(UpdateInstallError::new(format!(
                    "Missing or invalid string field '{k}' in update-state.json."
                ))),
            }
        }
        fn get_u32(obj: &BTreeMap<String, JsonValue>, k: &str) -> Result<u32, UpdateInstallError> {
            match obj.get(k) {
                Some(JsonValue::Number(n)) => u32::try_from(*n).map_err(|_| {
                    UpdateInstallError::new(format!(
                        "Out-of-range integer field '{k}' in update-state.json."
                    ))
                }),
                _ => Err(UpdateInstallError::new(format!(
                    "Missing or invalid integer field '{k}' in update-state.json."
                ))),
            }
        }
        fn get_bool(
            obj: &BTreeMap<String, JsonValue>,
            k: &str,
        ) -> Result<bool, UpdateInstallError> {
            match obj.get(k) {
                Some(JsonValue::Bool(b)) => Ok(*b),
                _ => Err(UpdateInstallError::new(format!(
                    "Missing or invalid boolean field '{k}' in update-state.json."
                ))),
            }
        }

        Ok(Self {
            from_version: take_str(&mut obj, "fromVersion")?,
            to_version: take_str(&mut obj, "toVersion")?,
            app_path: take_str(&mut obj, "appPath")?,
            previous_path: take_str(&mut obj, "previousPath")?,
            launches: get_u32(&obj, "launches")?,
            brain_failures: get_u32(&obj, "brainFailures")?,
            healthy: get_bool(&obj, "healthy")?,
        })
    }
}

/// Post-update brain health verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Health {
    NothingPending,
    Confirmed,
    Watching {
        failures: u32,
    },
    /// The new build's brain failed twice in a row and the previous bundle exists.
    OfferRollback {
        to: String,
    },
}

/// Bundle metadata read from `Contents/Info.plist`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BundleInfo {
    pub id: Option<String>,
    pub version: Option<String>,
}

/// Result of a successful [`UpdateInstaller::stage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedUpdate {
    pub app: PathBuf,
    pub version: String,
    /// Notice displayed in the "Restart and install?" dialog, if any.
    pub note: Option<String>,
    pub manifest_team_id: Option<String>,
}

// ---------------------------------------------------------------------------
// UpdateInstaller
// ---------------------------------------------------------------------------

/// Stages, verifies, installs, monitors, and rolls back app updates.
///
/// `profile` is the app's own data folder (for example
/// `~/Library/Application Support/Freefall` or a test directory): the temporary
/// mount point, previous bundle backup, and `update-state.json` live there.
#[derive(Debug, Clone)]
pub struct UpdateInstaller<S = SecSignatureChecker, M = Hdiutil> {
    pub profile: PathBuf,
    pub signatures: S,
    pub mounter: M,
}

impl UpdateInstaller<SecSignatureChecker, Hdiutil> {
    /// Creates an installer with default platform signature checking and disk
    /// image mounting.
    pub fn new(profile: impl Into<PathBuf>) -> Self {
        Self {
            profile: profile.into(),
            signatures: SecSignatureChecker::new(),
            mounter: Hdiutil::new(),
        }
    }
}

impl<S: SignatureChecking, M: DiskImageMounting> UpdateInstaller<S, M> {
    /// Creates an installer with injected signature checker and disk image mounter.
    pub fn with_providers(profile: impl Into<PathBuf>, signatures: S, mounter: M) -> Self {
        Self {
            profile: profile.into(),
            signatures,
            mounter,
        }
    }

    pub fn updates_dir(&self) -> PathBuf {
        self.profile.join(UPDATES_DIR_NAME)
    }

    pub fn previous_app(&self) -> PathBuf {
        self.profile.join(PREVIOUS_APP_NAME)
    }

    pub fn state_path(&self) -> PathBuf {
        self.profile.join(STATE_FILE_NAME)
    }

    /// Returns the staging path sitting next to `running_app`.
    pub fn staged_app(running_app: &Path) -> PathBuf {
        parent_or_dot(running_app).join(STAGED_APP_NAME)
    }

    /// Reads `CFBundleIdentifier` and `CFBundleShortVersionString` from the
    /// top-level dictionary of `app/Contents/Info.plist`.
    pub fn bundle_info(app: &Path) -> BundleInfo {
        let plist_path = app.join("Contents").join("Info.plist");
        let Ok(raw) = fs::read_to_string(plist_path) else {
            return BundleInfo::default();
        };
        let Some(root) = parse_plist_root(&raw) else {
            return BundleInfo::default();
        };
        let PlistValue::Dict(mut dict) = root else {
            return BundleInfo::default();
        };
        BundleInfo {
            id: match dict.remove("CFBundleIdentifier") {
                Some(PlistValue::String(s)) => Some(s),
                _ => None,
            },
            version: match dict.remove("CFBundleShortVersionString") {
                Some(PlistValue::String(s)) => Some(s),
                _ => None,
            },
        }
    }

    fn prepare_profile(&self) -> Result<(), UpdateInstallError> {
        let dir = self.updates_dir();
        fs::create_dir_all(&dir).map_err(|e| {
            UpdateInstallError::new(format!("Could not prepare updates directory: {e}"))
        })?;
        set_mode(&dir, 0o700);
        Ok(())
    }

    /// Mounts `dmg`, copies `Freefall.app` next to `running_app` as
    /// `.Freefall-update.app`, detaches, and validates bundle ID, version,
    /// anti-downgrade, and signature trust.
    pub fn stage(
        &self,
        dmg: &Path,
        running_app: &Path,
        expected_version: &str,
        manifest_team_id: Option<&str>,
    ) -> Result<StagedUpdate, UpdateInstallError> {
        self.prepare_profile()?;
        let mount = self
            .updates_dir()
            .join(format!("mount-{}", unique_suffix()));
        fs::create_dir_all(&mount).map_err(|e| {
            UpdateInstallError::new(format!("Could not create update mount directory: {e}"))
        })?;

        let staged = Self::staged_app(running_app);
        if path_exists_no_follow(&staged) {
            remove_path(&staged).map_err(|e| {
                UpdateInstallError::new(format!("Could not clear previous staged app: {e}"))
            })?;
        }

        let copy_result: Result<(), UpdateInstallError> = (|| {
            let device = match self.mounter.attach(dmg, &mount) {
                Ok(dev) => dev,
                Err(err) => {
                    let _ = fs::remove_dir_all(&mount);
                    return Err(err);
                }
            };
            let _guard = MountGuard {
                mounter: &self.mounter,
                mount: &mount,
                device,
            };

            let source = mount.join(APP_BUNDLE_NAME);
            // symlink_metadata does not follow a final symlink (lstat): a link
            // named Freefall.app pointing elsewhere is refused, not copied.
            let Ok(meta) = fs::symlink_metadata(&source) else {
                return Err(UpdateInstallError::new(
                    "The disk image has no Freefall.app, so nothing was installed.",
                ));
            };
            if !meta.file_type().is_dir() {
                return Err(UpdateInstallError::new(
                    "The disk image's Freefall.app is a link or a file, not an app, so nothing was installed.",
                ));
            }
            if let Err(err) = copy_entry(&source, &staged) {
                let _ = remove_path(&staged);
                return Err(UpdateInstallError::new(format!(
                    "Could not copy the new version next to Freefall: {err}"
                )));
            }
            Ok(())
        })();

        if let Err(err) = copy_result {
            let _ = fs::remove_dir_all(&mount);
            return Err(err);
        }

        let note =
            match self.check_with_note(&staged, running_app, expected_version, manifest_team_id) {
                Ok(n) => n,
                Err(err) => {
                    let _ = remove_path(&staged);
                    return Err(err);
                }
            };

        Ok(StagedUpdate {
            app: staged,
            version: expected_version.to_string(),
            note,
            manifest_team_id: manifest_team_id.map(ToOwned::to_owned),
        })
    }

    /// Validates a staged bundle against `running_app`, `expected_version`, and
    /// `manifest_team_id`.
    pub fn check(
        &self,
        staged: &Path,
        running_app: &Path,
        expected_version: &str,
        manifest_team_id: Option<&str>,
    ) -> Result<(), UpdateInstallError> {
        self.check_with_note(staged, running_app, expected_version, manifest_team_id)
            .map(|_| ())
    }

    fn check_with_note(
        &self,
        staged: &Path,
        running_app: &Path,
        expected_version: &str,
        manifest_team_id: Option<&str>,
    ) -> Result<Option<String>, UpdateInstallError> {
        let new_info = Self::bundle_info(staged);
        let old_info = Self::bundle_info(running_app);

        let id_ok = matches!((&new_info.id, &old_info.id), (Some(n), Some(o)) if n == o);
        if !id_ok {
            let shown = new_info.id.as_deref().unwrap_or("no bundle id");
            return Err(UpdateInstallError::new(format!(
                "The downloaded app is not Freefall ({shown}), so it was not installed."
            )));
        }

        if new_info.version.as_deref() != Some(expected_version) {
            let shown = new_info.version.as_deref().unwrap_or("?");
            return Err(UpdateInstallError::new(format!(
                "The downloaded app is version {shown}, not {expected_version}, so it was not installed."
            )));
        }

        if let Some(current) = old_info.version.as_deref()
            && !is_newer(expected_version, current)
        {
            return Err(UpdateInstallError::new(
                "The update would go back to an older version, so it was not installed.",
            ));
        }

        let (running, candidate) = self.signature_pair(running_app, staged);
        match trust(&running, &candidate, manifest_team_id) {
            Trust::Accept { note } => Ok(note),
            Trust::Refuse(why) => Err(UpdateInstallError::new(why)),
        }
    }

    /// Reads the running and staged signatures under the Apple-anchor rule.
    ///
    /// The running app counts as a Developer ID build of team `T` only when its
    /// own signature satisfies the Apple-anchored requirement for `T`; then the
    /// candidate must satisfy that same requirement. Otherwise the running app
    /// has no trusted team (falling back to the ad-hoc manifest + SHA-256 rule).
    pub fn signature_pair(&self, running_app: &Path, staged: &Path) -> (Signature, Signature) {
        let mut running = self.signatures.signature(running_app, None);
        if !running.adhoc {
            let unanchored = running
                .team_id
                .as_deref()
                .is_some_and(|team| !self.signatures.signature(running_app, Some(team)).valid);
            if unanchored {
                running.team_id = None;
            }
        }
        let staged_sig = match running.team_id.as_deref() {
            Some(team) if !running.adhoc => {
                let anchored = self.signatures.signature(staged, Some(team));
                if anchored.valid {
                    anchored
                } else {
                    // Not a Developer ID of our team. Another valid signature keeps its own
                    // team so the refusal names it; our team ID without Apple's anchor is broken.
                    let mut plain = self.signatures.signature(staged, None);
                    if plain.team_id.as_deref() == Some(team) {
                        plain.valid = false;
                    }
                    plain
                }
            }
            _ => self.signatures.signature(staged, None),
        };
        (running, staged_sig)
    }

    /// Swaps `staged` into `running_app`, stores the replaced bundle at
    /// [`Self::previous_app`], and persists `update-state.json`.
    pub fn install(
        &self,
        staged: &StagedUpdate,
        running_app: &Path,
    ) -> Result<UpdateState, UpdateInstallError> {
        self.prepare_profile()?;
        let from_version = Self::bundle_info(running_app)
            .version
            .unwrap_or_else(|| "?".to_string());

        // Re-check right before swapping: the staged copy sat on disk.
        self.check(
            &staged.app,
            running_app,
            &staged.version,
            staged.manifest_team_id.as_deref(),
        )?;

        let previous = self.previous_app();
        if path_exists_no_follow(&previous) {
            remove_path(&previous).map_err(|e| {
                UpdateInstallError::new(format!("Could not remove old backup app: {e}"))
            })?;
        }
        let backup = parent_or_dot(running_app).join(BACKUP_APP_NAME);
        if path_exists_no_follow(&backup) {
            remove_path(&backup).map_err(|e| {
                UpdateInstallError::new(format!("Could not clear temporary backup app: {e}"))
            })?;
        }

        if let Err(err) = replace_item_at(running_app, &staged.app, &backup) {
            return Err(UpdateInstallError::new(format!(
                "Could not replace Freefall ({err}). Nothing was changed."
            )));
        }

        if path_exists_no_follow(&backup) {
            move_entry(&backup, &previous).map_err(|e| {
                UpdateInstallError::new(format!("Could not store previous Freefall backup: {e}"))
            })?;
        }

        let state = UpdateState::new(
            from_version,
            staged.version.clone(),
            running_app.to_string_lossy().into_owned(),
            previous.to_string_lossy().into_owned(),
        );
        self.save(&state)?;
        Ok(state)
    }

    /// Loads `profile/update-state.json` if present and valid.
    pub fn load(&self) -> Option<UpdateState> {
        let raw = fs::read_to_string(self.state_path()).ok()?;
        UpdateState::from_json(&raw).ok()
    }

    /// Atomically writes `profile/update-state.json` (mode `0o600` on Unix).
    pub fn save(&self, state: &UpdateState) -> Result<(), UpdateInstallError> {
        fs::create_dir_all(&self.profile).map_err(|e| {
            UpdateInstallError::new(format!("Could not create profile directory: {e}"))
        })?;
        let target = self.state_path();
        let tmp = self
            .profile
            .join(format!(".{STATE_FILE_NAME}.{}.tmp", unique_suffix()));
        let json = state.to_json_pretty_sorted();
        fs::write(&tmp, json.as_bytes()).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            UpdateInstallError::new(format!("Could not write update state: {e}"))
        })?;
        set_mode(&tmp, 0o600);
        if path_exists_no_follow(&target) {
            // Windows rename may refuse to overwrite an existing file.
            #[cfg(windows)]
            let _ = fs::remove_file(&target);
        }
        if let Err(e) = fs::rename(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(UpdateInstallError::new(format!(
                "Could not commit update state: {e}"
            )));
        }
        set_mode(&target, 0o600);
        Ok(())
    }

    /// Increments the launch counter when the newly installed `version` is
    /// still being monitored.
    pub fn record_launch(&self, version: &str) {
        let Some(mut s) = self.load() else { return };
        if s.to_version != version || s.healthy {
            return;
        }
        s.launches = s.launches.saturating_add(1);
        let _ = self.save(&s);
    }

    /// Records the brain's startup result after an update.
    ///
    /// One healthy start confirms the update permanently. Two consecutive
    /// failures offer rollback while the previous bundle still exists.
    pub fn record_brain(&self, ok: bool, version: &str) -> Health {
        let Some(mut s) = self.load() else {
            return Health::NothingPending;
        };
        if s.to_version != version {
            return Health::NothingPending;
        }
        if s.healthy {
            return Health::Confirmed;
        }
        if ok {
            s.healthy = true;
            s.brain_failures = 0;
            let _ = self.save(&s);
            return Health::Confirmed;
        }
        s.brain_failures = s.brain_failures.saturating_add(1);
        let _ = self.save(&s);
        if s.brain_failures >= FAILURES_BEFORE_ROLLBACK && Path::new(&s.previous_path).exists() {
            Health::OfferRollback { to: s.from_version }
        } else {
            Health::Watching {
                failures: s.brain_failures,
            }
        }
    }

    /// Returns the previous version available for rollback, if eligible.
    pub fn rollback_version(&self) -> Option<String> {
        let s = self.load()?;
        if !s.healthy
            && s.brain_failures >= FAILURES_BEFORE_ROLLBACK
            && Path::new(&s.previous_path).exists()
        {
            Some(s.from_version)
        } else {
            None
        }
    }

    /// Swaps `Freefall-previous.app` back into `running_app`, deletes the
    /// failed build and backup, and clears `update-state.json`.
    pub fn rollback(&self, running_app: &Path) -> Result<(), UpdateInstallError> {
        let Some(s) = self.load() else {
            return Err(UpdateInstallError::new(
                "The previous version is no longer on this Mac.",
            ));
        };
        let previous = PathBuf::from(&s.previous_path);
        if !previous.exists() {
            return Err(UpdateInstallError::new(
                "The previous version is no longer on this Mac.",
            ));
        }

        let staged = Self::staged_app(running_app);
        if path_exists_no_follow(&staged) {
            remove_path(&staged).map_err(|e| {
                UpdateInstallError::new(format!("Could not clear staged rollback bundle: {e}"))
            })?;
        }
        copy_entry(&previous, &staged).map_err(|e| {
            let _ = remove_path(&staged);
            UpdateInstallError::new(format!("Could not prepare rollback bundle: {e}"))
        })?;

        let temp_failed = parent_or_dot(running_app).join(BACKUP_APP_NAME);
        if path_exists_no_follow(&temp_failed) {
            let _ = remove_path(&temp_failed);
        }
        if let Err(err) = replace_item_at(running_app, &staged, &temp_failed) {
            let _ = remove_path(&staged);
            return Err(UpdateInstallError::new(format!(
                "Could not go back ({err}). Nothing was changed."
            )));
        }

        let _ = remove_path(&temp_failed);
        let _ = remove_path(&previous);
        let _ = fs::remove_file(self.state_path());
        Ok(())
    }

    /// Removes the temporary `Updates` directory and any staged bundle copy.
    pub fn clean_downloads(&self, running_app: &Path) {
        let _ = fs::remove_dir_all(self.updates_dir());
        let _ = remove_path(&Self::staged_app(running_app));
    }
}

struct MountGuard<'a, M: DiskImageMounting> {
    mounter: &'a M,
    mount: &'a Path,
    device: Option<String>,
}

impl<M: DiskImageMounting> Drop for MountGuard<'_, M> {
    fn drop(&mut self) {
        self.mounter.detach(self.mount, self.device.as_deref());
        let _ = fs::remove_dir_all(self.mount);
    }
}

// ---------------------------------------------------------------------------
// LocalSpeechModel & SpeechModelState (from Protocol.swift)
// ---------------------------------------------------------------------------

/// Default on-device speech model suggested during onboarding (`local_speech.DEFAULT`).
pub const DEFAULT_SPEECH_MODEL_ID: &str = "parakeet:v3";

/// Default message when `speech-model install` reports `error` with no details.
pub const DEFAULT_INSTALL_ERROR: &str = "The speech model could not be installed.";

/// Default message when `speech-model remove` exits non-zero with no `error ` line.
pub const DEFAULT_REMOVAL_ERROR: &str = "The speech model could not be removed.";

/// Failure message recorded when `speech-model install` exits before printing `ready`.
pub const DOWNLOAD_STOPPED_ERROR: &str = "The download stopped. Try again.";

/// A speech model the brain can run locally (`src/freefall/audio/local_speech.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalSpeechModel {
    pub id: &'static str,
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
}

impl LocalSpeechModel {
    /// Default suggested model identifier (`"parakeet:v3"`).
    pub const DEFAULT_ID: &'static str = DEFAULT_SPEECH_MODEL_ID;

    /// Catalog of supported on-device speech models.
    pub const ALL: &'static [LocalSpeechModel] = &[
        LocalSpeechModel {
            id: "parakeet:v3",
            name: "Parakeet v3",
            size: "670 MB",
            note: "Recommended. Accurate and quick, 25 European languages.",
        },
        LocalSpeechModel {
            id: "canary:180m-flash",
            name: "Canary 180M Flash",
            size: "580 MB",
            note: "Fastest, but misses more words. English, French, German or Spanish. Uses your Mac's language by default.",
        },
        LocalSpeechModel {
            id: "whisper:small",
            name: "Whisper Small",
            size: "250 MB",
            note: "Smallest, 99 languages. About 2 s a sentence on an Intel Mac; weak on single words.",
        },
        LocalSpeechModel {
            id: "whisper:turbo",
            name: "Whisper Turbo",
            size: "1.1 GB",
            note: "Accurate, 99 languages. Slow without a recent Mac: about 10 s a sentence on Intel. Uses up to 4 GB of memory.",
        },
    ];

    /// Returns `true` when this is the default onboarding model.
    pub fn is_default(&self) -> bool {
        self.id == Self::DEFAULT_ID
    }

    /// Looks up a supported model by `--stt` spec, returning `None` if unknown.
    pub fn named(id: Option<&str>) -> Option<&'static LocalSpeechModel> {
        let wanted = id?;
        Self::ALL.iter().find(|m| m.id == wanted)
    }

    /// Parses one `speech-model status` line (`"<spec> ready"` or `"<spec> missing"`).
    pub fn status(line: &str) -> Option<(&'static str, SpeechModelState)> {
        let mut parts = line.split(' ').filter(|s| !s.is_empty());
        let id = parts.next()?;
        let state_word = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let model = Self::named(Some(id))?;
        let state = SpeechModelState::parse_line(state_word)?;
        Some((model.id, state))
    }
}

/// State of a single on-device speech model parsed from `speech-model` output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SpeechModelState {
    Checking,
    Unavailable,
    Missing,
    Ready,
    Downloading(f64),
    Failed(String),
}

impl SpeechModelState {
    /// Parses one line of `freefall speech-model install` output.
    pub fn parse_line(line: &str) -> Option<Self> {
        let trimmed = line.trim_start_matches(' ');
        let mut iter = trimmed.splitn(2, ' ');
        let head = iter.next()?;
        let rest = iter.next().map(|s| s.trim_start_matches(' '));
        match head {
            "unavailable" => Some(Self::Unavailable),
            "missing" => Some(Self::Missing),
            "ready" => Some(Self::Ready),
            "progress" => {
                let raw = rest?;
                if raw.is_empty() {
                    return None;
                }
                let p = raw.parse::<f64>().ok()?;
                if !p.is_finite() {
                    return None;
                }
                Some(Self::Downloading(p.clamp(0.0, 1.0)))
            }
            "error" => {
                let message = match rest {
                    Some(msg) if !msg.is_empty() => msg,
                    _ => DEFAULT_INSTALL_ERROR,
                };
                Some(Self::Failed(message.to_string()))
            }
            _ => None,
        }
    }

    /// Extracts why `freefall speech-model remove` failed, or `None` when it
    /// succeeded.
    pub fn removal_error<S: AsRef<str>>(succeeded: bool, output: &[S]) -> Option<String> {
        if succeeded {
            return None;
        }
        for line in output.iter().rev() {
            let text = line.as_ref();
            if text.starts_with("error ")
                && let Some(Self::Failed(why)) = Self::parse_line(text)
                && !why.is_empty()
            {
                return Some(why);
            }
        }
        Some(DEFAULT_REMOVAL_ERROR.to_string())
    }
}

// ---------------------------------------------------------------------------
// SpeechInstall State Machine
// ---------------------------------------------------------------------------

/// Pure state machine tracking on-device speech model installation, fed by
/// lines from `freefall speech-model` (`status` and `install`).
///
/// Only one model downloads at a time. Progress is monotonic while downloading.
/// Exiting before `ready` records a failure; cancelling resets the model to
/// [`SpeechModelState::Missing`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechInstall {
    states: BTreeMap<String, SpeechModelState>,
    working: Option<String>,
}

impl SpeechInstall {
    /// Creates an idle installer with all models initially `Checking`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the map of known model states.
    pub fn states(&self) -> &BTreeMap<String, SpeechModelState> {
        &self.states
    }

    /// Returns the model currently being downloaded, or `None` when idle.
    pub fn working(&self) -> Option<&str> {
        self.working.as_deref()
    }

    /// Returns the current state for `id`, defaulting to [`SpeechModelState::Checking`].
    pub fn state(&self, id: &str) -> SpeechModelState {
        self.states
            .get(id)
            .cloned()
            .unwrap_or(SpeechModelState::Checking)
    }

    /// Returns the IDs of all supported models currently marked [`SpeechModelState::Ready`].
    pub fn installed(&self) -> Vec<&'static str> {
        LocalSpeechModel::ALL
            .iter()
            .map(|m| m.id)
            .filter(|id| matches!(self.states.get(*id), Some(SpeechModelState::Ready)))
            .collect()
    }

    /// Applies a `speech-model status` line (`"<spec> ready"` or `"<spec> missing"`).
    /// A model currently being downloaded keeps its live progress.
    pub fn status(&mut self, line: &str) {
        let Some((id, state)) = LocalSpeechModel::status(line) else {
            return;
        };
        if self.working.as_deref() == Some(id) {
            return;
        }
        if let Some(slot) = self.states.get_mut(id) {
            *slot = state;
        } else {
            self.states.insert(id.to_string(), state);
        }
    }

    /// Begins downloading `id`.
    ///
    /// Refused while another model is downloading, for an unknown model ID, or
    /// for a model already [`SpeechModelState::Ready`].
    pub fn begin(&mut self, id: &str) -> bool {
        if self.working.is_some()
            || LocalSpeechModel::named(Some(id)).is_none()
            || matches!(self.states.get(id), Some(SpeechModelState::Ready))
        {
            return false;
        }
        self.working = Some(id.to_string());
        if let Some(slot) = self.states.get_mut(id) {
            *slot = SpeechModelState::Downloading(0.0);
        } else {
            self.states
                .insert(id.to_string(), SpeechModelState::Downloading(0.0));
        }
        true
    }

    /// Applies one line of `speech-model install` output to the active download.
    /// Monotonically ignores regressing `progress` values.
    pub fn install(&mut self, line: &str) {
        let Some(id) = self.working.as_deref() else {
            return;
        };
        let Some(next) = SpeechModelState::parse_line(line) else {
            return;
        };
        if let Some(slot) = self.states.get_mut(id) {
            if let (SpeechModelState::Downloading(p), SpeechModelState::Downloading(before)) =
                (&next, &*slot)
                && p < before
            {
                return;
            }
            *slot = next;
        } else {
            self.states.insert(id.to_string(), next);
        }
    }

    /// Marks the active install command as exited.
    ///
    /// Returns the model ID if it reached [`SpeechModelState::Ready`]. If it
    /// had not reached `Ready` or `Failed`, records [`DOWNLOAD_STOPPED_ERROR`].
    pub fn ended(&mut self) -> Option<String> {
        let id = self.working.take()?;
        match self.states.get(&id) {
            Some(SpeechModelState::Ready) => Some(id),
            Some(SpeechModelState::Failed(_)) => None,
            _ => {
                self.states.insert(
                    id,
                    SpeechModelState::Failed(DOWNLOAD_STOPPED_ERROR.to_string()),
                );
                None
            }
        }
    }

    /// Cancels the active download and resets that model back to
    /// [`SpeechModelState::Missing`].
    pub fn cancel(&mut self) {
        let Some(id) = self.working.take() else {
            return;
        };
        self.states.insert(id, SpeechModelState::Missing);
    }

    /// Marks an idle model as removed from disk.
    pub fn removed(&mut self, id: &str) {
        if self.working.as_deref() == Some(id) {
            return;
        }
        if let Some(slot) = self.states.get_mut(id) {
            *slot = SpeechModelState::Missing;
        } else {
            self.states
                .insert(id.to_string(), SpeechModelState::Missing);
        }
    }

    /// Returns progress in `0.0..=1.0` while `id` is downloading.
    pub fn progress(&self, id: &str) -> Option<f64> {
        match self.states.get(id) {
            Some(SpeechModelState::Downloading(p)) => Some(*p),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Filesystem Helpers
// ---------------------------------------------------------------------------

fn parent_or_dot(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

fn path_exists_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

fn remove_path(path: &Path) -> io::Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if meta.file_type().is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    }
}

fn copy_entry(src: &Path, dst: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(src)?;
    let ft = meta.file_type();
    if ft.is_dir() {
        fs::create_dir_all(dst)?;
        #[cfg(unix)]
        {
            let _ = fs::set_permissions(dst, meta.permissions());
        }
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            let child_src = entry.path();
            let child_dst = dst.join(entry.file_name());
            copy_entry(&child_src, &child_dst)?;
        }
        Ok(())
    } else if ft.is_symlink() {
        #[cfg(unix)]
        {
            let link_target = fs::read_link(src)?;
            std::os::unix::fs::symlink(link_target, dst)
        }
        #[cfg(not(unix))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "refusing to copy symbolic link inside bundle",
            ))
        }
    } else {
        fs::copy(src, dst)?;
        #[cfg(unix)]
        {
            let _ = fs::set_permissions(dst, meta.permissions());
        }
        Ok(())
    }
}

fn move_entry(src: &Path, dst: &Path) -> io::Result<()> {
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    // Cross-device fallback (EXDEV): copy then remove source.
    copy_entry(src, dst)?;
    remove_path(src)
}

fn replace_item_at(target: &Path, replacement: &Path, backup: &Path) -> io::Result<()> {
    let had_target = path_exists_no_follow(target);
    if had_target {
        fs::rename(target, backup)?;
    }
    if let Err(err) = fs::rename(replacement, target) {
        if had_target {
            let _ = fs::rename(backup, target);
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(meta) = fs::symlink_metadata(path) {
        let mut perms = meta.permissions();
        perms.set_mode(mode);
        let _ = fs::set_permissions(path, perms);
    }
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: u32) {}

fn unique_suffix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = MOUNT_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:08x}-{:04x}",
        (nanos ^ (nanos >> 32)) as u32,
        seq & 0xffff
    )
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust XML Plist Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum PlistValue {
    Dict(BTreeMap<String, PlistValue>),
    Array(Vec<PlistValue>),
    String(String),
    Other,
}

impl PlistValue {
    fn as_dict(&self) -> Option<&BTreeMap<String, PlistValue>> {
        match self {
            Self::Dict(d) => Some(d),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[PlistValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_string(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
}

fn parse_plist_root(input: &str) -> Option<PlistValue> {
    let mut p = XmlParser {
        input,
        pos: 0,
        depth: 0,
    };
    p.skip_ws_and_prolog();
    let tag = p.read_open_tag()?;
    if tag.name != "plist" || tag.self_closing {
        return None;
    }
    p.skip_ws_and_comments();
    let value = p.parse_value()?;
    p.skip_ws_and_comments();
    let close = p.read_close_tag()?;
    if close != "plist" {
        return None;
    }
    Some(value)
}

struct OpenTag<'a> {
    name: &'a str,
    self_closing: bool,
}

struct XmlParser<'a> {
    input: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> XmlParser<'a> {
    fn rest(&self) -> &'a str {
        &self.input[self.pos..]
    }

    fn skip_ws(&mut self) {
        let len = self
            .rest()
            .bytes()
            .take_while(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            .count();
        self.pos += len;
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            self.skip_ws();
            if self.rest().starts_with("<!--") {
                if let Some(end) = self.rest().find("-->") {
                    self.pos += end + 3;
                    continue;
                }
                self.pos = self.input.len();
            }
            break;
        }
    }

    fn skip_ws_and_prolog(&mut self) {
        loop {
            self.skip_ws_and_comments();
            let rest = self.rest();
            if rest.starts_with("<?") {
                if let Some(end) = rest.find("?>") {
                    self.pos += end + 2;
                    continue;
                }
                break;
            }
            if rest.starts_with("<!DOCTYPE") {
                if let Some(end) = rest.find('>') {
                    self.pos += end + 1;
                    continue;
                }
                break;
            }
            break;
        }
    }

    fn read_open_tag(&mut self) -> Option<OpenTag<'a>> {
        let rest = self.rest();
        if !rest.starts_with('<')
            || rest.starts_with("</")
            || rest.starts_with("<!")
            || rest.starts_with("<?")
        {
            return None;
        }
        let end = rest.find('>')?;
        let inside = rest[1..end].trim();
        let (body, self_closing) = match inside.strip_suffix('/') {
            Some(stripped) => (stripped.trim_end(), true),
            None => (inside, false),
        };
        let name_end = body
            .bytes()
            .position(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            .unwrap_or(body.len());
        let name = &body[..name_end];
        if name.is_empty() {
            return None;
        }
        self.pos += end + 1;
        Some(OpenTag { name, self_closing })
    }

    fn read_close_tag(&mut self) -> Option<&'a str> {
        let rest = self.rest();
        if !rest.starts_with("</") {
            return None;
        }
        let end = rest.find('>')?;
        let name = rest[2..end].trim();
        self.pos += end + 1;
        Some(name)
    }

    fn read_text_until_close(&mut self, tag_name: &str) -> Option<String> {
        let mut out = String::new();
        loop {
            let rest = self.rest();
            if rest.starts_with("</") {
                let close = self.read_close_tag()?;
                return if close == tag_name { Some(out) } else { None };
            }
            if rest.starts_with("<![CDATA[") {
                let end = rest.find("]]>")?;
                out.push_str(&rest[9..end]);
                self.pos += end + 3;
                continue;
            }
            if rest.starts_with("<!--") {
                let end = rest.find("-->")?;
                self.pos += end + 3;
                continue;
            }
            let next_lt = rest.find('<')?;
            let chunk = &rest[..next_lt];
            push_decoded_xml_entities(&mut out, chunk)?;
            self.pos += next_lt;
        }
    }

    fn parse_value(&mut self) -> Option<PlistValue> {
        if self.depth >= MAX_PLIST_DEPTH {
            return None;
        }
        self.skip_ws_and_comments();
        let tag = self.read_open_tag()?;
        self.depth += 1;
        let result = match tag.name {
            "dict" => {
                if tag.self_closing {
                    Some(PlistValue::Dict(BTreeMap::new()))
                } else {
                    let mut map = BTreeMap::new();
                    loop {
                        self.skip_ws_and_comments();
                        if self.rest().starts_with("</") {
                            if self.read_close_tag()? != "dict" {
                                return None;
                            }
                            break Some(PlistValue::Dict(map));
                        }
                        let key_tag = self.read_open_tag()?;
                        if key_tag.name != "key" {
                            return None;
                        }
                        let key = if key_tag.self_closing {
                            String::new()
                        } else {
                            self.read_text_until_close("key")?
                        };
                        let val = self.parse_value()?;
                        map.insert(key, val);
                    }
                }
            }
            "array" => {
                if tag.self_closing {
                    Some(PlistValue::Array(Vec::new()))
                } else {
                    let mut items = Vec::new();
                    loop {
                        self.skip_ws_and_comments();
                        if self.rest().starts_with("</") {
                            if self.read_close_tag()? != "array" {
                                return None;
                            }
                            break Some(PlistValue::Array(items));
                        }
                        items.push(self.parse_value()?);
                    }
                }
            }
            "string" => {
                if tag.self_closing {
                    Some(PlistValue::String(String::new()))
                } else {
                    Some(PlistValue::String(self.read_text_until_close("string")?))
                }
            }
            "true" | "false" => {
                if tag.self_closing {
                    Some(PlistValue::Other)
                } else {
                    self.read_text_until_close(tag.name)?;
                    Some(PlistValue::Other)
                }
            }
            "integer" | "real" | "date" | "data" => {
                if tag.self_closing {
                    Some(PlistValue::Other)
                } else {
                    self.read_text_until_close(tag.name)?;
                    Some(PlistValue::Other)
                }
            }
            _ => None,
        };
        self.depth -= 1;
        result
    }
}

fn push_decoded_xml_entities(out: &mut String, text: &str) -> Option<()> {
    if !text.contains('&') {
        out.push_str(text);
        return Some(());
    }
    out.reserve(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let semi = after.find(';')?;
        let ent = &after[..semi];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            s if s.starts_with("#x") || s.starts_with("#X") => {
                let cp = u32::from_str_radix(&s[2..], 16).ok()?;
                out.push(char::from_u32(cp)?);
            }
            s if s.starts_with('#') => {
                let cp = s[1..].parse::<u32>().ok()?;
                out.push(char::from_u32(cp)?);
            }
            _ => return None,
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Some(())
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust JSON Encoder/Decoder for UpdateState
// ---------------------------------------------------------------------------

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            0x08 => "\\b",
            0x0c => "\\f",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1f => {
                if start < i {
                    out.push_str(&s[start..i]);
                }
                let _ = write!(out, "\\u{:04x}", b);
                start = i + 1;
                continue;
            }
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        out.push_str(esc);
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

#[derive(Debug, Clone)]
enum JsonValue {
    Object(BTreeMap<String, JsonValue>),
    Array,
    String(String),
    Number(u64),
    Bool(bool),
    Null,
}

fn parse_json_root(input: &str) -> Option<JsonValue> {
    let mut p = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return None;
    }
    Some(val)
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

    fn expect(&mut self, b: u8) -> Option<()> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Some(())
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        self.depth += 1;
        let res = match self.peek()? {
            b'{' => self.parse_object(),
            b'[' => self.skip_array().map(|()| JsonValue::Array),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_bytes(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self.expect_bytes(b"false").map(|()| JsonValue::Bool(false)),
            b'n' => self.expect_bytes(b"null").map(|()| JsonValue::Null),
            b'0'..=b'9' => self.parse_uint().map(JsonValue::Number),
            _ => None,
        };
        self.depth -= 1;
        res
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Option<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_object(&mut self) -> Option<JsonValue> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonValue::Object(map));
                }
                _ => return None,
            }
        }
    }

    fn skip_array(&mut self) -> Option<()> {
        self.expect(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(());
        }
        loop {
            let _ = self.parse_value()?;
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn parse_uint(&mut self) -> Option<u64> {
        let start = self.pos;
        if self.peek() == Some(b'0') {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            return Some(0);
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        s.parse::<u64>().ok()
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        let slice = self.bytes.get(self.pos..self.pos + 4)?;
        let s = std::str::from_utf8(slice).ok()?;
        self.pos += 4;
        u16::from_str_radix(s, 16).ok()
    }

    fn parse_string(&mut self) -> Option<String> {
        self.expect(b'"')?;
        let start = self.pos;
        let mut i = start;
        while i < self.bytes.len() {
            let b = self.bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return std::str::from_utf8(&self.bytes[start..i])
                    .ok()
                    .map(ToOwned::to_owned);
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return None;
            }
            i += 1;
        }
        if i == self.bytes.len() {
            return None;
        }
        let mut out = Vec::with_capacity((i - start) + 16);
        out.extend_from_slice(&self.bytes[start..i]);
        self.pos = i;
        loop {
            let b = *self.bytes.get(self.pos)?;
            self.pos += 1;
            match b {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos)?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                self.expect_bytes(b"\\u")?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(combined)?
                            } else {
                                char::from_u32(code as u32)?
                            };
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return None,
                    }
                }
                0x00..=0x1f => return None,
                other => out.push(other),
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

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let path = std::env::temp_dir().join(format!("{prefix}-{}", unique_suffix()));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct FolderMounter;

    impl DiskImageMounting for FolderMounter {
        fn attach(
            &self,
            dmg: &Path,
            mount_point: &Path,
        ) -> Result<Option<String>, UpdateInstallError> {
            let _ = fs::remove_dir_all(mount_point);
            copy_entry(dmg, mount_point).map_err(|e| UpdateInstallError::new(e.to_string()))?;
            Ok(None)
        }

        fn detach(&self, mount_point: &Path, _device: Option<&str>) {
            let _ = fs::remove_dir_all(mount_point);
        }
    }

    struct FileSigner;

    impl SignatureChecking for FileSigner {
        fn signature(&self, bundle: &Path, team: Option<&str>) -> Signature {
            let s = fs::read_to_string(bundle.join("Contents/Resources/sig.txt"))
                .unwrap_or_else(|_| "broken".to_string());
            let parts: Vec<&str> = s.split(' ').filter(|p| !p.is_empty()).collect();
            if parts.first() == Some(&"tampered") && parts.len() == 2 {
                return Signature::new(false, Some(parts[1].to_string()), false, None);
            }
            if !matches!(parts.first(), Some(&"valid") | Some(&"selfsigned")) || parts.len() != 2 {
                return Signature::unsigned();
            }
            if parts[1] == "adhoc" {
                return Signature::new(team.is_none(), None, true, None);
            }
            let anchored = parts[0] == "valid" && team == Some(parts[1]);
            Signature::new(
                team.is_none() || anchored,
                Some(parts[1].to_string()),
                false,
                None,
            )
        }
    }

    fn make_app(url: &Path, version: &str, sig: &str, id: &str) {
        fs::create_dir_all(url.join("Contents/MacOS")).unwrap();
        fs::create_dir_all(url.join("Contents/Resources")).unwrap();
        let plist = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <plist version=\"1.0\"><dict>\n\
             <key>CFBundleIdentifier</key><string>{id}</string>\n\
             <key>CFBundleShortVersionString</key><string>{version}</string>\n\
             <key>CFBundleExecutable</key><string>Freefall</string>\n\
             <key>CFBundlePackageType</key><string>APPL</string>\n\
             </dict></plist>\n"
        );
        fs::write(url.join("Contents/Info.plist"), plist).unwrap();
        let exe = url.join("Contents/MacOS/Freefall");
        fs::write(&exe, format!("#!/bin/sh\necho {version}\n")).unwrap();
        set_mode(&exe, 0o755);
        fs::write(url.join("Contents/Resources/sig.txt"), sig).unwrap();
    }

    fn make_dmg(root: &Path, version: &str, sig: &str, id: &str) -> PathBuf {
        let dir = root.join(format!("dmg-{version}-{}", unique_suffix()));
        make_app(&dir.join(APP_BUNDLE_NAME), version, sig, id);
        dir
    }

    fn make_installer(profile: &Path) -> UpdateInstaller<FileSigner, FolderMounter> {
        UpdateInstaller::with_providers(profile, FileSigner, FolderMounter)
    }

    fn version_of(app: &Path) -> Option<String> {
        UpdateInstaller::<SecSignatureChecker, Hdiutil>::bundle_info(app).version
    }

    fn dir_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn trust_table() {
        let team = Signature::new(true, Some("ABCDE12345".into()), false, None);
        let other = Signature::new(true, Some("ZZZZZ99999".into()), false, None);
        let adhoc = Signature::new(true, None, true, None);

        assert_eq!(
            trust(&team, &team, Some("ABCDE12345")),
            Trust::Accept { note: None }
        );
        match trust(&team, &other, Some("ABCDE12345")) {
            Trust::Refuse(w) => assert!(w.contains("different developer"), "{w}"),
            Trust::Accept { .. } => panic!("other team accepted"),
        }
        match trust(&team, &team, Some("ZZZZZ99999")) {
            Trust::Refuse(w) => {
                assert!(w.contains("signed manifest names another developer"), "{w}")
            }
            Trust::Accept { .. } => panic!("manifest team mismatch accepted"),
        }
        assert!(matches!(trust(&team, &team, None), Trust::Refuse(_)));
        assert!(matches!(
            trust(&team, &adhoc, Some("ABCDE12345")),
            Trust::Refuse(_)
        ));
        assert!(matches!(
            trust(&adhoc, &Signature::unsigned(), None),
            Trust::Refuse(_)
        ));
        assert_eq!(
            trust(&adhoc, &adhoc, None),
            Trust::Accept {
                note: Some(ADHOC_NOTE.to_string())
            }
        );
        assert!(ADHOC_NOTE.contains("not notarized"));
        let tampered = Signature::new(false, Some("ABCDE12345".into()), false, None);
        assert_eq!(
            trust(&tampered, &adhoc, None),
            Trust::Refuse(RUNNING_BROKEN.to_string())
        );
        assert_eq!(
            trust(&tampered, &team, Some("ABCDE12345")),
            Trust::Refuse(RUNNING_BROKEN.to_string())
        );
        assert_eq!(
            RUNNING_BROKEN,
            "Your installed Freefall's signature does not verify; reinstall from the releases page."
        );
    }

    #[test]
    fn swap_then_rollback() {
        let tmp = TempDir::new("ff-upd-swap");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let i = make_installer(&profile);
        let dmg = make_dmg(tmp.path(), "0.3.0", "valid adhoc", "ai.freefall.app");
        let staged = i.stage(&dmg, &running, "0.3.0", None).unwrap();
        assert_eq!(
            staged.app.file_name().and_then(|n| n.to_str()),
            Some(STAGED_APP_NAME)
        );
        assert_eq!(staged.app.parent(), Some(apps.as_path()));
        assert_eq!(staged.note.as_deref(), Some(ADHOC_NOTE));
        assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));

        let state = i.install(&staged, &running).unwrap();
        assert_eq!(version_of(&running).as_deref(), Some("0.3.0"));
        assert_eq!(version_of(&i.previous_app()).as_deref(), Some("0.2.0"));
        assert_eq!(state.from_version, "0.2.0");
        assert_eq!(state.to_version, "0.3.0");
        assert!(!path_exists_no_follow(&staged.app));
        assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);

        i.record_launch("0.3.0");
        assert_eq!(i.load().unwrap().launches, 1);
        assert_eq!(
            i.record_brain(false, "0.3.0"),
            Health::Watching { failures: 1 }
        );
        assert_eq!(i.rollback_version(), None);
        assert_eq!(
            i.record_brain(false, "0.3.0"),
            Health::OfferRollback {
                to: "0.2.0".to_string()
            }
        );
        assert_eq!(i.rollback_version().as_deref(), Some("0.2.0"));

        i.rollback(&running).unwrap();
        assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
        assert!(!path_exists_no_follow(&i.previous_app()));
        assert_eq!(i.load(), None);
        assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);
    }

    #[test]
    fn healthy_brain_confirms_and_no_rollback_is_offered() {
        let tmp = TempDir::new("ff-upd-healthy");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let i = make_installer(&profile);
        let dmg = make_dmg(tmp.path(), "0.3.0", "valid adhoc", "ai.freefall.app");
        let staged = i.stage(&dmg, &running, "0.3.0", None).unwrap();
        i.install(&staged, &running).unwrap();

        assert_eq!(
            i.record_brain(false, "0.3.0"),
            Health::Watching { failures: 1 }
        );
        assert_eq!(i.record_brain(true, "0.3.0"), Health::Confirmed);
        assert_eq!(i.record_brain(false, "0.3.0"), Health::Confirmed);
        assert_eq!(i.rollback_version(), None);
        assert_eq!(i.record_brain(false, "9.9.9"), Health::NothingPending);
        i.record_launch("0.3.0");
        assert_eq!(i.load().unwrap().launches, 0);
    }

    #[test]
    fn different_team_id_refused_and_app_unchanged() {
        let tmp = TempDir::new("ff-upd-team");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid ABCDE12345", "ai.freefall.app");

        let i = make_installer(&profile);
        let bad = make_dmg(tmp.path(), "0.3.0", "valid ZZZZZ99999", "ai.freefall.app");
        assert!(
            i.stage(&bad, &running, "0.3.0", Some("ABCDE12345"))
                .is_err()
        );
        assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
        assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);

        let good = make_dmg(tmp.path(), "0.3.0", "valid ABCDE12345", "ai.freefall.app");
        let staged = i
            .stage(&good, &running, "0.3.0", Some("ABCDE12345"))
            .unwrap();
        assert_eq!(staged.note, None);
    }

    #[test]
    fn other_refusals_leave_app_unchanged() {
        let tmp = TempDir::new("ff-upd-refuse");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let i = make_installer(&profile);
        let cases = [
            (
                make_dmg(tmp.path(), "0.3.0", "broken", "ai.freefall.app"),
                "0.3.0",
                "code signature is broken",
            ),
            (
                make_dmg(tmp.path(), "0.3.0", "valid adhoc", "com.evil.app"),
                "0.3.0",
                "not Freefall",
            ),
            (
                make_dmg(tmp.path(), "0.2.5", "valid adhoc", "ai.freefall.app"),
                "0.3.0",
                "not 0.3.0",
            ),
            (
                make_dmg(tmp.path(), "0.1.0", "valid adhoc", "ai.freefall.app"),
                "0.1.0",
                "older version",
            ),
        ];
        for (d, expected, needle) in cases {
            let err = i.stage(&d, &running, expected, None).unwrap_err();
            assert!(err.message.contains(needle), "{}", err.message);
            assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
            assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);
        }

        let empty = tmp.path().join("empty-dmg");
        fs::create_dir_all(&empty).unwrap();
        let err = i.stage(&empty, &running, "0.3.0", None).unwrap_err();
        assert!(err.message.contains("no Freefall.app"), "{}", err.message);
        assert!(dir_entries(&i.updates_dir()).is_empty());
    }

    #[test]
    fn staged_copy_tampered_before_install_is_refused() {
        let tmp = TempDir::new("ff-upd-tamper-staged");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let i = make_installer(&profile);
        let dmg = make_dmg(tmp.path(), "0.3.0", "valid adhoc", "ai.freefall.app");
        let staged = i.stage(&dmg, &running, "0.3.0", None).unwrap();
        fs::write(staged.app.join("Contents/Resources/sig.txt"), "broken").unwrap();
        assert!(i.install(&staged, &running).is_err());
        assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
    }

    #[test]
    fn developer_id_requirement_is_apple_anchored_and_strict() {
        assert_eq!(
            developer_id_requirement("ABCDE12345").as_deref(),
            Some(
                "anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] \
                 and certificate leaf[subject.OU] = \"ABCDE12345\""
            )
        );
        for bad in [
            "",
            "abcde12345",
            "ABCDE1234",
            "ABCDE123456",
            "ABCDE\"1234",
            "ABCDE 1234",
        ] {
            assert_eq!(developer_id_requirement(bad), None, "{bad}");
        }
        assert!(
            !SecSignatureChecker::new()
                .signature(Path::new("/missing.app"), Some("bad\" or true"))
                .valid
        );
    }

    #[test]
    fn self_signed_team_id_is_not_trusted() {
        let tmp = TempDir::new("ff-upd-selfsigned");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid ABCDE12345", "ai.freefall.app");

        let i = make_installer(&profile);
        let dmg = make_dmg(
            tmp.path(),
            "0.3.0",
            "selfsigned ABCDE12345",
            "ai.freefall.app",
        );
        let err = i
            .stage(&dmg, &running, "0.3.0", Some("ABCDE12345"))
            .unwrap_err();
        assert!(
            err.message.contains("code signature is broken"),
            "{}",
            err.message
        );
        assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
        assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);
    }

    #[test]
    fn running_app_with_unanchored_team_falls_back_to_manifest_rule() {
        let tmp = TempDir::new("ff-upd-unanchored");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(
            &running,
            "0.2.0",
            "selfsigned ABCDE12345",
            "ai.freefall.app",
        );

        let dmg = make_dmg(tmp.path(), "0.3.0", "valid adhoc", "ai.freefall.app");
        let staged = make_installer(&profile)
            .stage(&dmg, &running, "0.3.0", None)
            .unwrap();
        assert_eq!(staged.note.as_deref(), Some(ADHOC_NOTE));
    }

    #[test]
    fn tampered_running_developer_id_app_refuses_even_adhoc_candidate() {
        let tmp = TempDir::new("ff-upd-tampered-run");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "tampered ABCDE12345", "ai.freefall.app");

        let i = make_installer(&profile);
        for sig in ["valid adhoc", "valid ABCDE12345"] {
            let dmg = make_dmg(tmp.path(), "0.3.0", sig, "ai.freefall.app");
            let err = i
                .stage(&dmg, &running, "0.3.0", Some("ABCDE12345"))
                .unwrap_err();
            assert_eq!(err.message, RUNNING_BROKEN);
            assert_eq!(version_of(&running).as_deref(), Some("0.2.0"));
            assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);
        }
    }

    #[test]
    fn file_or_symlink_app_in_image_is_refused() {
        let tmp = TempDir::new("ff-upd-link");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let file_dmg = tmp.path().join("dmg-file");
        fs::create_dir_all(&file_dmg).unwrap();
        fs::write(file_dmg.join(APP_BUNDLE_NAME), "not a bundle").unwrap();
        let err = make_installer(&profile)
            .stage(&file_dmg, &running, "0.3.0", None)
            .unwrap_err();
        assert!(err.message.contains("a link or a file"), "{}", err.message);
        assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);

        #[cfg(unix)]
        {
            let elsewhere = tmp.path().join("elsewhere").join(APP_BUNDLE_NAME);
            make_app(&elsewhere, "0.3.0", "valid adhoc", "ai.freefall.app");
            let link_dmg = tmp.path().join("dmg-link");
            fs::create_dir_all(&link_dmg).unwrap();
            std::os::unix::fs::symlink(&elsewhere, link_dmg.join(APP_BUNDLE_NAME)).unwrap();
            let err = make_installer(&profile)
                .stage(&link_dmg, &running, "0.3.0", None)
                .unwrap_err();
            assert!(err.message.contains("a link or a file"), "{}", err.message);
            assert_eq!(dir_entries(&apps), vec![APP_BUNDLE_NAME]);
        }
    }

    #[test]
    fn whole_disk_from_attach_plist() {
        let plist = br#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0"><dict><key>system-entities</key><array>
        <dict><key>dev-entry</key><string>/dev/disk7</string></dict>
        <dict><key>dev-entry</key><string>/dev/disk7s1</string><key>mount-point</key><string>/m</string></dict>
        </array></dict></plist>"#;
        assert_eq!(
            Hdiutil::whole_disk_from_plist(plist).as_deref(),
            Some("/dev/disk7")
        );
        assert_eq!(Hdiutil::whole_disk_from_plist(b"junk"), None);
    }

    #[test]
    fn bundle_info_ignores_nested_keys_and_handles_entities() {
        let tmp = TempDir::new("ff-upd-plist");
        let app = tmp.path().join("Test.app");
        fs::create_dir_all(app.join("Contents")).unwrap();
        let plist = r#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0"><dict>
            <key>Nested</key><dict>
                <key>CFBundleIdentifier</key><string>com.evil.nested</string>
                <key>CFBundleShortVersionString</key><string>9.9.9</string>
            </dict>
            <key>CFBundleIdentifier</key><string>ai.freefall.app</string>
            <key>CFBundleShortVersionString</key><string>1.2.3</string>
            <key>Flag</key><true/>
        </dict></plist>"#;
        fs::write(app.join("Contents/Info.plist"), plist).unwrap();
        let info = UpdateInstaller::<SecSignatureChecker, Hdiutil>::bundle_info(&app);
        assert_eq!(info.id.as_deref(), Some("ai.freefall.app"));
        assert_eq!(info.version.as_deref(), Some("1.2.3"));
        assert_eq!(
            UpdateInstaller::<SecSignatureChecker, Hdiutil>::bundle_info(&tmp.path().join("nope")),
            BundleInfo::default()
        );
    }

    #[test]
    fn update_state_json_roundtrip_and_strict_parsing() {
        let state = UpdateState {
            from_version: "0.2.0".to_string(),
            to_version: "0.3.0".to_string(),
            app_path: r#"C:\Program Files\SkyStrike\App.exe"#.to_string(),
            previous_path: r#"C:\Users\Neil's Room\prev "1""#.to_string(),
            launches: 2,
            brain_failures: 1,
            healthy: false,
        };
        let encoded = state.to_json_pretty_sorted();
        let decoded = UpdateState::from_json(&encoded).unwrap();
        assert_eq!(decoded, state);
        assert!(UpdateState::from_json("{}").is_err());
        assert!(encoded.find("\"appPath\"").unwrap() < encoded.find("\"brainFailures\"").unwrap());
        assert!(encoded.find("\"previousPath\"").unwrap() < encoded.find("\"toVersion\"").unwrap());
    }

    #[test]
    fn clean_downloads_and_missing_rollback() {
        let tmp = TempDir::new("ff-upd-clean");
        let apps = tmp.path().join("Applications");
        let profile = tmp.path().join("profile");
        let running = apps.join(APP_BUNDLE_NAME);
        fs::create_dir_all(&apps).unwrap();
        make_app(&running, "0.2.0", "valid adhoc", "ai.freefall.app");

        let i = make_installer(&profile);
        let dmg = make_dmg(tmp.path(), "0.3.0", "valid adhoc", "ai.freefall.app");
        let staged = i.stage(&dmg, &running, "0.3.0", None).unwrap();
        assert!(i.updates_dir().exists());
        assert!(staged.app.exists());
        i.clean_downloads(&running);
        assert!(!i.updates_dir().exists());
        assert!(!staged.app.exists());
        assert!(i.rollback(&running).is_err());
    }

    // --- SpeechInstall tests ---

    #[test]
    fn speech_nothing_downloads_until_picked_then_progress_then_ready() {
        let mut s = SpeechInstall::new();
        assert_eq!(s.working(), None);
        for m in LocalSpeechModel::ALL {
            s.status(&format!("{} missing", m.id));
        }
        assert!(s.installed().is_empty());
        assert_eq!(s.state("parakeet:v3"), SpeechModelState::Missing);

        assert!(s.begin("parakeet:v3"));
        assert_eq!(s.progress("parakeet:v3"), Some(0.0));
        assert!(!s.begin("whisper:small"));
        s.install("progress 0.25");
        s.install("progress 0.68");
        s.install("progress 0.5");
        assert_eq!(s.progress("parakeet:v3"), Some(0.68));
        s.status("parakeet:v3 missing");
        assert_eq!(s.progress("parakeet:v3"), Some(0.68));
        s.install("ready");
        assert_eq!(s.ended().as_deref(), Some("parakeet:v3"));
        assert_eq!(s.working(), None);
        assert_eq!(s.installed(), vec!["parakeet:v3"]);
        assert!(!s.begin("parakeet:v3"));
    }

    #[test]
    fn speech_hash_mismatch_fails_and_can_be_retried() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("whisper:small"));
        s.install("progress 0.4");
        s.install(
            "error The downloaded file encoder_model_quantized.onnx is not the expected one. Try again.",
        );
        assert_eq!(s.ended(), None);
        assert_eq!(
            s.state("whisper:small"),
            SpeechModelState::Failed(
                "The downloaded file encoder_model_quantized.onnx is not the expected one. Try again."
                    .to_string()
            )
        );
        assert!(s.begin("whisper:small"));
    }

    #[test]
    fn speech_download_that_stops_early_is_a_failure() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("canary:180m-flash"));
        s.install("progress 0.1");
        assert_eq!(s.ended(), None);
        assert_eq!(
            s.state("canary:180m-flash"),
            SpeechModelState::Failed(DOWNLOAD_STOPPED_ERROR.to_string())
        );
    }

    #[test]
    fn speech_cancel_leaves_the_model_missing() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("whisper:turbo"));
        s.install("progress 0.3");
        s.cancel();
        assert_eq!(s.working(), None);
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);
        assert_eq!(s.ended(), None);
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);
        s.install("ready");
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);
    }

    #[test]
    fn speech_unknown_models_and_lines_are_ignored() {
        let mut s = SpeechInstall::new();
        assert!(!s.begin("whisper:huge"));
        s.status("whisper:huge ready");
        s.status("garbage");
        assert!(s.states().is_empty());
    }

    #[test]
    fn speech_default_and_removal_helpers() {
        assert_eq!(
            LocalSpeechModel::named(Some(LocalSpeechModel::DEFAULT_ID))
                .map(LocalSpeechModel::is_default),
            Some(true)
        );
        assert_eq!(
            LocalSpeechModel::ALL
                .iter()
                .filter(|m| m.is_default())
                .count(),
            1
        );
        assert_eq!(
            SpeechModelState::parse_line("progress 1.5"),
            Some(SpeechModelState::Downloading(1.0))
        );
        assert_eq!(
            SpeechModelState::parse_line("progress -0.2"),
            Some(SpeechModelState::Downloading(0.0))
        );
        assert_eq!(SpeechModelState::parse_line("progress NaN"), None);
        assert_eq!(
            SpeechModelState::removal_error(true, &["error ignored"]),
            None
        );
        assert_eq!(
            SpeechModelState::removal_error(false, &["info", "error locked by process"]).as_deref(),
            Some("locked by process")
        );
        assert_eq!(
            SpeechModelState::removal_error(false, &["something else"]).as_deref(),
            Some(DEFAULT_REMOVAL_ERROR)
        );

        let mut s = SpeechInstall::new();
        s.status("parakeet:v3 ready");
        s.removed("parakeet:v3");
        assert_eq!(s.state("parakeet:v3"), SpeechModelState::Missing);
        assert!(s.begin("parakeet:v3"));
        s.removed("parakeet:v3");
        assert_eq!(s.progress("parakeet:v3"), Some(0.0));
    }
}
