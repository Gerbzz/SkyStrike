//! Clean-room pure-Rust port of Freefall's `ApplicationNames.swift` for Windows.
//!
//! Resolves spoken and planner application names to installed Windows applications
//! using exact tiered matching with strict identity-over-localization precedence and
//! ambiguity refusal:
//!
//! 1. **Exact match (`exact`)**: filename (with or without extension), application
//!    identifier (AUMID / PackageFamilyName / bundle ID), or primary display metadata
//!    ([`NameMatch::Identity`]), followed by translated/localized names
//!    ([`NameMatch::Localized`]). A localized name **never** wins over another app's
//!    identity, and two or more matches at the deciding level resolve to `None`
//!    (ambiguous — looser tiers are never tried).
//! 2. **Curated aliases (`APP_ALIASES`)**: known planner/user synonyms such as
//!    `"vs code"` / `"vscode"` -> `"Visual Studio Code"` and `"system preferences"` ->
//!    `"System Settings"`.
//! 3. **Whole-word filename match (`by_word`)**: every word of the query is a whole
//!    word of one app's filename stem and includes its last non-numeric word (e.g.
//!    `"word"` -> `"Microsoft Word"`, `"settings"` -> `"System Settings"`, `"photoshop"`
//!    -> `"Adobe Photoshop 2025"`, while `"find"` does not match `"Find My"` and short
//!    queries like `"a"` or `"go"` never match).
//! 4. **Fallback search (`windows_fallback_search`)**: safe, bounded Registry `App Paths`
//!    and deep Start Menu lookup, filtered through [`is_standalone`] and matched by
//!    [`exact`] only.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Maximum query length (in Unicode scalar values) accepted by the fallback search.
pub const MAX_SEARCH_QUERY_CHARS: usize = 100;

/// Maximum number of candidates returned by the fallback search.
pub const MAX_SEARCH_RESULTS: usize = 20;

/// Maximum recursion depth for deep Start Menu fallback search.
const MAX_DEEP_SEARCH_DEPTH: usize = 4;

/// Maximum filesystem entries inspected during a single fallback search pass.
const MAX_DEEP_SEARCH_ENTRIES: usize = 1024;

/// Names people and planners use for an app that has another canonical name.
pub const APP_ALIASES: &[(&str, &str)] = &[
    ("vs code", "Visual Studio Code"),
    ("vscode", "Visual Studio Code"),
    ("system preferences", "System Settings"),
    ("windows explorer", "File Explorer"),
    ("ms edge", "Microsoft Edge"),
    ("msedge", "Microsoft Edge"),
    ("wt", "Windows Terminal"),
];

/// Recognized application file extensions on Windows (plus `.app` for cross-platform
/// metadata-bundle tests).
const APP_EXTENSIONS: &[&str] = &["lnk", "exe", "appref-ms", "app"];

/// Raw metadata resource keys that must never match as localized display names.
const IGNORED_METADATA_KEYS: &[&str] = &[
    "cfbundledisplayname",
    "cfbundlename",
    "productname",
    "filedescription",
    "internalname",
];

/// Non-application helper, updater, and uninstaller executables excluded from
/// standalone fallback results.
const NON_STANDALONE_EXECUTABLES: &[&str] = &[
    "uninstall.exe",
    "uninstaller.exe",
    "unins000.exe",
    "unins001.exe",
    "update.exe",
    "updater.exe",
    "crashpad_handler.exe",
    "elevation_service.exe",
    "notification_helper.exe",
    "createdump.exe",
    "chrmstp.exe",
    "setup.exe",
];

/// How a query matched an application candidate.
///
/// - [`NameMatch::Identity`]: matched by filename (with or without extension),
///   application identifier, or primary (non-localized) display metadata.
/// - [`NameMatch::Localized`]: matched only by a translated/localized name from
///   secondary locale metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NameMatch {
    Identity,
    Localized,
}

/// Resolution outcome at a single matching tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hit<T = AppCandidate> {
    /// No candidate matched at this tier.
    None,
    /// Exactly one candidate matched at this tier.
    One(T),
    /// Two or more candidates matched at this tier (refused; never falls through).
    Ambiguous,
}

/// Target resolved by [`installed`] and [`installed_in`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpenTarget {
    /// Local filesystem directory.
    Folder { path: PathBuf },
    /// Installed desktop application executable, Start Menu shortcut, or bundle.
    App { path: PathBuf },
    /// Packaged Microsoft Store / UWP / MSIX application identified by AUMID.
    StoreApp { app_user_model_id: String },
    /// Validated web or `mailto` link with an optional explicit browser target.
    Link {
        url: String,
        browser: Option<PathBuf>,
    },
}

impl OpenTarget {
    /// Returns the filesystem path if this target is [`OpenTarget::App`].
    #[must_use]
    pub fn app_path(&self) -> Option<&Path> {
        match self {
            Self::App { path } => Some(path.as_path()),
            _ => None,
        }
    }

    /// Returns the AUMID if this target is [`OpenTarget::StoreApp`].
    #[must_use]
    pub fn store_aumid(&self) -> Option<&str> {
        match self {
            Self::StoreApp { app_user_model_id } => Some(app_user_model_id.as_str()),
            _ => None,
        }
    }
}

/// OS-neutral metadata snapshot of an installed application candidate.
///
/// All matching and resolution logic operates on [`AppCandidate`] so tests can
/// exercise identity precedence, localization, aliases, word matching, and
/// ambiguity refusal without needing live Windows binaries.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AppCandidate {
    /// Path to the `.lnk`, `.exe`, `.appref-ms`, or `.app` bundle (or
    /// `shell:AppsFolder\<AUMID>` for Store apps).
    pub path: PathBuf,
    /// Optional stable application identifier (Windows AUMID, PackageFamilyName,
    /// App Paths key, or reverse-DNS bundle identifier).
    pub app_id: Option<String>,
    /// Primary (default-locale / identity) display names such as PE `ProductName`,
    /// `FileDescription`, `InternalName`, or `Info.plist` display/bundle name.
    pub display_names: Vec<String>,
    /// Translated display names from secondary locales (e.g. non-primary PE
    /// version-info language tables or MUI resources).
    pub localized_names: Vec<String>,
    /// Optional Microsoft Store / UWP `AppUserModelID` when this candidate represents
    /// a packaged Store application.
    pub store_aumid: Option<String>,
}

impl AppCandidate {
    /// Creates a minimal candidate from a filesystem path with no extra metadata.
    #[must_use]
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            app_id: None,
            display_names: Vec::new(),
            localized_names: Vec::new(),
            store_aumid: None,
        }
    }

    /// Creates a packaged Store/UWP candidate backed by an `AppUserModelID`.
    #[must_use]
    pub fn store_app(
        aumid: impl Into<String>,
        display_name: impl Into<String>,
        localized_names: Vec<String>,
    ) -> Self {
        let aumid = aumid.into();
        let display = display_name.into();
        Self {
            path: PathBuf::from(format!("shell:AppsFolder\\{aumid}")),
            app_id: Some(aumid.clone()),
            display_names: vec![display],
            localized_names,
            store_aumid: Some(aumid),
        }
    }

    /// Converts this candidate into an [`OpenTarget`].
    #[must_use]
    pub fn to_open_target(&self) -> OpenTarget {
        if let Some(aumid) = &self.store_aumid {
            OpenTarget::StoreApp {
                app_user_model_id: aumid.clone(),
            }
        } else {
            OpenTarget::App {
                path: self.path.clone(),
            }
        }
    }

    /// Attaches an application identifier (builder helper).
    #[must_use]
    pub fn with_app_id(mut self, app_id: impl Into<String>) -> Self {
        self.app_id = Some(app_id.into());
        self
    }

    /// Appends a primary (identity) display name (builder helper).
    #[must_use]
    pub fn with_display_name(mut self, name: impl Into<String>) -> Self {
        self.display_names.push(name.into());
        self
    }

    /// Appends a localized display name (builder helper).
    #[must_use]
    pub fn with_localized_name(mut self, name: impl Into<String>) -> Self {
        self.localized_names.push(name.into());
        self
    }
}

/// Looks up a curated alias for `query` (case-insensitive, trimmed).
#[must_use]
pub fn alias_for(query: &str) -> Option<&'static str> {
    let key = query.trim().to_lowercase();
    APP_ALIASES
        .iter()
        .find_map(|&(alias, target)| (alias == key).then_some(target))
}

/// Case-insensitive Unicode equality check matching Swift's `caseInsensitiveCompare`.
#[inline]
fn eq_case_insensitive(lhs: &str, rhs: &str) -> bool {
    if lhs.is_ascii() && rhs.is_ascii() {
        lhs.eq_ignore_ascii_case(rhs)
    } else {
        lhs.to_lowercase() == rhs.to_lowercase()
    }
}

/// Returns `true` when `value` is a usable localized display name rather than an
/// empty string, an unexpanded Windows MUI indirect string (`@...,-123`), or a raw
/// metadata key name.
fn is_valid_localized_value(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.starts_with('@') {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    !IGNORED_METADATA_KEYS.contains(&lower.as_str())
}

/// Exact name match against a single [`AppCandidate`].
///
/// Checks identity names first (filename, filename without extension, `app_id`,
/// primary `display_names`) and only falls back to `localized_names` when no
/// identity name matches. Never performs substring or frontmost-app fallback.
#[must_use]
pub fn match_candidate(query: &str, candidate: &AppCandidate) -> Option<NameMatch> {
    if query.is_empty() {
        return None;
    }

    if let Some(file_name) = candidate.path.file_name().and_then(|s| s.to_str())
        && eq_case_insensitive(file_name, query)
    {
        return Some(NameMatch::Identity);
    }
    if let Some(file_stem) = candidate.path.file_stem().and_then(|s| s.to_str())
        && eq_case_insensitive(file_stem, query)
    {
        return Some(NameMatch::Identity);
    }
    if let Some(app_id) = &candidate.app_id
        && !app_id.is_empty()
        && eq_case_insensitive(app_id, query)
    {
        return Some(NameMatch::Identity);
    }
    if candidate
        .display_names
        .iter()
        .any(|name| !name.trim().is_empty() && eq_case_insensitive(name.trim(), query))
    {
        return Some(NameMatch::Identity);
    }
    if candidate
        .localized_names
        .iter()
        .any(|name| is_valid_localized_value(name) && eq_case_insensitive(name.trim(), query))
    {
        return Some(NameMatch::Localized);
    }
    None
}

/// Convenience boolean wrapper around [`match_candidate`].
#[must_use]
pub fn matches_candidate(query: &str, candidate: &AppCandidate) -> bool {
    match_candidate(query, candidate).is_some()
}

/// Collapses a list of matched items into [`Hit::None`], [`Hit::One`], or
/// [`Hit::Ambiguous`].
#[must_use]
pub fn single<T>(mut items: Vec<T>) -> Hit<T> {
    match items.len() {
        0 => Hit::None,
        1 => Hit::One(items.pop().expect("len == 1")),
        _ => Hit::Ambiguous,
    }
}

/// Tier 1 exact match across `candidates`.
///
/// A localized name never wins over another app's identity: if any candidate matches
/// at [`NameMatch::Identity`], only identity matches are considered. Two or more
/// matches at the deciding level return [`Hit::Ambiguous`].
#[must_use]
pub fn exact<'a>(query: &str, candidates: &'a [AppCandidate]) -> Hit<&'a AppCandidate> {
    let mut identity = Vec::new();
    let mut localized = Vec::new();
    for candidate in candidates {
        match match_candidate(query, candidate) {
            Some(NameMatch::Identity) => identity.push(candidate),
            Some(NameMatch::Localized) => localized.push(candidate),
            None => {}
        }
    }
    if identity.is_empty() {
        single(localized)
    } else {
        single(identity)
    }
}

/// Splits `s` into lowercase whole words delimited by whitespace, `-`, or `_`.
#[must_use]
pub fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| c.is_whitespace() || c == '-' || c == '_')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Tier 3 whole-word filename match.
///
/// Every word of `query` must be a whole word of the candidate's filename stem, and
/// one of them must be its last non-numeric word: `"word"` matches `"Microsoft Word"`,
/// `"settings"` matches `"System Settings"`, and `"photoshop"` matches
/// `"Adobe Photoshop 2025"`, whereas `"find"` does not match `"Find My"` and `"time"`
/// does not match `"Time Machine"`. Short queries (fewer than 3 non-separator
/// characters, e.g. `"a"`, `"go"`) never match by word.
#[must_use]
pub fn by_word<'a>(query: &str, candidates: &'a [AppCandidate]) -> Hit<&'a AppCandidate> {
    let want = words(query);
    let total_chars: usize = want.iter().map(|w| w.chars().count()).sum();
    if want.is_empty() || total_chars < 3 {
        return Hit::None;
    }

    let matched: Vec<&'a AppCandidate> = candidates
        .iter()
        .filter(|candidate| {
            let Some(stem) = candidate.path.file_stem().and_then(|s| s.to_str()) else {
                return false;
            };
            let name_words = words(stem);
            let Some(last) = name_words
                .iter()
                .rev()
                .find(|w| !w.chars().all(char::is_numeric))
            else {
                return false;
            };
            let name_set: HashSet<&str> = name_words.iter().map(String::as_str).collect();
            want.iter().all(|w| name_set.contains(w.as_str())) && want.iter().any(|w| w == last)
        })
        .collect();

    single(matched)
}

/// Returns `true` when `path` is a standalone application entry: has a recognized
/// application extension, is not inside `$Recycle.Bin` / `.Trash`, is not nested
/// inside another `.app` bundle, and is not a helper/uninstaller executable.
#[must_use]
pub fn is_standalone(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let ext_lower = ext.to_ascii_lowercase();
    if !APP_EXTENSIONS.contains(&ext_lower.as_str()) {
        return false;
    }

    if let Some(file_name) = path.file_name().and_then(|n| n.to_str()) {
        let lower_name = file_name.to_ascii_lowercase();
        if NON_STANDALONE_EXECUTABLES.contains(&lower_name.as_str()) {
            return false;
        }
    }

    let components: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();

    if components.iter().any(|part| {
        let lower = part.to_ascii_lowercase();
        lower == "$recycle.bin" || lower == ".trash"
    }) {
        return false;
    }

    // Reject helper bundles nested inside another `.app` bundle.
    if components.len() > 1 {
        for parent in &components[..components.len() - 1] {
            if parent.to_ascii_lowercase().ends_with(".app") {
                return false;
            }
        }
    }

    true
}

/// Validates that `query` is safe for Tier 4 fallback search.
///
/// Mirrors `ApplicationNames.spotlight(_:)`: rejects empty strings, queries longer
/// than [`MAX_SEARCH_QUERY_CHARS`], control characters, and query-language / wildcard
/// metacharacters (`"`, `\`, `*`, `?`, `'`).
#[must_use]
pub fn is_safe_search_query(query: &str) -> bool {
    if query.is_empty() || query.chars().count() > MAX_SEARCH_QUERY_CHARS {
        return false;
    }
    !query
        .chars()
        .any(|c| c.is_control() || matches!(c, '"' | '\\' | '*' | '?' | '\''))
}

/// Returns `true` when a trimmed query string is eligible for application name
/// resolution (non-empty, no path separators, no `~` home prefix, no drive/scheme `:`,
/// and no NUL bytes).
#[must_use]
fn is_valid_app_query(query: &str) -> bool {
    !query.is_empty()
        && !query.starts_with('~')
        && !query.contains('/')
        && !query.contains('\\')
        && !query.contains(':')
        && !query.contains('\0')
}

/// Pure 4-tier resolver operating over pre-collected `candidates` and an injectable
/// Tier 4 fallback `search` closure.
///
/// Resolution order:
/// 1. [`exact`] against `candidates` (`Identity` beats `Localized`; `Ambiguous` -> `None`)
/// 2. [`alias_for`] -> [`exact`] against `candidates` (`Ambiguous` -> `None`)
/// 3. [`by_word`] against `candidates` (`Ambiguous` -> `None`)
/// 4. `search(query)` filtered by [`is_standalone`] -> [`exact`] (`One` only)
pub fn resolve_in_candidates<F>(
    name: &str,
    candidates: &[AppCandidate],
    search: F,
) -> Option<OpenTarget>
where
    F: FnOnce(&str) -> Vec<AppCandidate>,
{
    let query = name.trim();
    if !is_valid_app_query(query) {
        return None;
    }

    match exact(query, candidates) {
        Hit::One(c) => return Some(c.to_open_target()),
        Hit::Ambiguous => return None,
        Hit::None => {}
    }

    if let Some(other) = alias_for(query) {
        match exact(other, candidates) {
            Hit::One(c) => return Some(c.to_open_target()),
            Hit::Ambiguous => return None,
            Hit::None => {}
        }
    }

    match by_word(query, candidates) {
        Hit::One(c) => return Some(c.to_open_target()),
        Hit::Ambiguous => return None,
        Hit::None => {}
    }

    let standalone: Vec<AppCandidate> = search(query)
        .into_iter()
        .filter(|c| c.store_aumid.is_some() || is_standalone(&c.path))
        .collect();
    if let Hit::One(c) = exact(query, &standalone) {
        return Some(c.to_open_target());
    }

    None
}

/// Resolves `name` to a single installed application in `directories` (and one
/// subfolder level below each), with an injectable Tier 4 fallback `search`.
///
/// Mirrors `ApplicationNames.installed(_:directories:search:)`.
pub fn installed_in<F>(name: &str, directories: &[PathBuf], search: F) -> Option<OpenTarget>
where
    F: FnOnce(&str) -> Vec<AppCandidate>,
{
    let query = name.trim();
    if !is_valid_app_query(query) {
        return None;
    }
    let apps = candidates_in(directories);
    resolve_in_candidates(query, &apps, search)
}

/// Resolves `name` to an installed Windows application using the standard Windows
/// application directories and [`windows_fallback_search`].
///
/// Mirrors `ApplicationNames.installed(_:)`.
#[must_use]
pub fn installed(name: &str) -> Option<OpenTarget> {
    let dirs = default_app_directories();
    installed_in(name, &dirs, windows_fallback_search)
}

/// Builds the standard Windows application directories from explicit environment
/// values so directory selection is deterministic and testable.
///
/// Order mirrors priority: machine-wide Start Menu `Programs`, per-user Start Menu
/// `Programs`, `ProgramFiles`, `ProgramFiles(x86)`, and `LOCALAPPDATA\Programs`.
#[must_use]
pub fn default_app_directories_from_env(
    program_data: Option<&str>,
    app_data: Option<&str>,
    program_files: Option<&str>,
    program_files_x86: Option<&str>,
    local_app_data: Option<&str>,
) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |path: PathBuf| {
        let key = normalize_dedup_key(&path);
        if !dirs
            .iter()
            .any(|existing| normalize_dedup_key(existing) == key)
        {
            dirs.push(path);
        }
    };

    if let Some(pd) = program_data.filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(pd)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Some(ad) = app_data.filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(ad)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Some(pf) = program_files.filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(pf));
    }
    if let Some(pf86) = program_files_x86.filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(pf86));
    }
    if let Some(lad) = local_app_data.filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(lad).join("Programs"));
    }

    dirs
}

/// Standard Windows application directories derived from the current process
/// environment.
#[must_use]
pub fn default_app_directories() -> Vec<PathBuf> {
    let pd = std::env::var("ProgramData").ok();
    let ad = std::env::var("APPDATA").ok();
    let pf = std::env::var("ProgramFiles").ok();
    let pf86 = std::env::var("ProgramFiles(x86)").ok();
    let lad = std::env::var("LOCALAPPDATA").ok();
    default_app_directories_from_env(
        pd.as_deref(),
        ad.as_deref(),
        pf.as_deref(),
        pf86.as_deref(),
        lad.as_deref(),
    )
}

/// Safe roots searched by the Tier 4 deep Start Menu / program fallback.
///
/// Never includes Downloads, Temp, mounted removable media, or build output.
#[must_use]
pub fn search_roots_from_env(
    program_data: Option<&str>,
    app_data: Option<&str>,
    local_app_data: Option<&str>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push_unique = |path: PathBuf| {
        let key = normalize_dedup_key(&path);
        if !roots
            .iter()
            .any(|existing| normalize_dedup_key(existing) == key)
        {
            roots.push(path);
        }
    };

    if let Some(pd) = program_data.filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(pd)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Some(ad) = app_data.filter(|s| !s.is_empty()) {
        push_unique(
            PathBuf::from(ad)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs"),
        );
    }
    if let Some(lad) = local_app_data.filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(lad).join("Programs"));
    }

    roots
}

/// Safe Tier 4 fallback search roots from the current process environment.
#[must_use]
pub fn search_roots() -> Vec<PathBuf> {
    let pd = std::env::var("ProgramData").ok();
    let ad = std::env::var("APPDATA").ok();
    let lad = std::env::var("LOCALAPPDATA").ok();
    search_roots_from_env(pd.as_deref(), ad.as_deref(), lad.as_deref())
}

/// Discovers application candidates in each directory and in its subfolders one
/// level down, deduplicating by canonicalized path.
///
/// Mirrors `ApplicationNames.candidates(in:)`.
#[must_use]
pub fn candidates_in(directories: &[PathBuf]) -> Vec<AppCandidate> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    let mut add = |path: PathBuf| {
        let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let key = normalize_dedup_key(&canonical);
        if seen.insert(key) {
            out.push(candidate_from_disk(path));
        }
    };

    for dir in directories {
        for entry in list_visible_entries(dir) {
            if is_app_entry(&entry) {
                add(entry);
            } else if entry.is_dir() {
                for inner in list_visible_entries(&entry) {
                    if is_app_entry(&inner) {
                        add(inner);
                    }
                }
            }
        }
    }

    out
}

/// Builds an [`AppCandidate`] from a discovered filesystem entry, enriching `.exe`
/// files with PE version-resource display and localized names on Windows.
fn candidate_from_disk(path: PathBuf) -> AppCandidate {
    let mut candidate = AppCandidate::from_path(path.clone());
    let is_exe = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"));
    if is_exe {
        let (display, localized) = extract_pe_version_names(&path);
        candidate.display_names = display;
        candidate.localized_names = localized;
    }
    candidate
}

/// Returns `true` when `path` has a recognized application extension (`.lnk`, `.exe`,
/// `.appref-ms`, or `.app`).
fn is_app_entry(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| APP_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// Lists non-hidden entries in `dir`, ignoring unreadable directories.
fn list_visible_entries(dir: &Path) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.starts_with('.')
        {
            continue;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
            if let Ok(meta) = entry.metadata()
                && (meta.file_attributes() & FILE_ATTRIBUTE_HIDDEN) != 0
            {
                continue;
            }
        }
        entries.push(path);
    }
    entries.sort();
    entries
}

/// Normalizes a path into a canonical lowercase deduplication key.
fn normalize_dedup_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = strip_verbatim_drive_prefix(&raw);
    stripped
        .chars()
        .map(|c| if c == '/' { '\\' } else { c })
        .collect::<String>()
        .trim_end_matches('\\')
        .to_lowercase()
}

/// Strips `\\?\` when followed by a local Windows drive prefix (`X:\`).
fn strip_verbatim_drive_prefix(path: &str) -> &str {
    let bytes = path.as_bytes();
    if bytes.len() >= 7
        && &bytes[0..4] == b"\\\\?\\"
        && bytes[4].is_ascii_alphabetic()
        && bytes[5] == b':'
        && (bytes[6] == b'\\' || bytes[6] == b'/')
    {
        &path[4..]
    } else {
        path
    }
}

/// Expands `%VAR%` environment placeholders inside a Windows registry path string.
#[must_use]
pub fn expand_env_vars_in_path(raw: &str) -> String {
    expand_env_vars_with(raw, |key| std::env::var(key).ok())
}

/// Testable `%VAR%` expander with an injectable lookup function.
pub fn expand_env_vars_with<F>(raw: &str, mut lookup: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];
        if let Some(end) = after_start.find('%') {
            let var_name = &after_start[..end];
            if !var_name.is_empty()
                && var_name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'(' | b')'))
                && let Some(val) = lookup(var_name)
            {
                out.push_str(&val);
                rest = &after_start[end + 1..];
                continue;
            }
            out.push('%');
            out.push_str(var_name);
            out.push('%');
            rest = &after_start[end + 1..];
        } else {
            out.push_str(&rest[start..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Tier 4 Windows fallback search (Windows counterpart to macOS Spotlight `mdfind`).
///
/// Queries:
/// 1. Windows Registry `App Paths` (`HKCU` and `HKLM`) for exact executable keys.
/// 2. Bounded recursive walk of [`search_roots`] (Start Menu `Programs` and
///    `LOCALAPPDATA\Programs`) up to depth 4, capped at [`MAX_SEARCH_RESULTS`].
#[must_use]
pub fn windows_fallback_search(query: &str) -> Vec<AppCandidate> {
    if !is_safe_search_query(query) {
        return Vec::new();
    }

    let mut seen = HashSet::new();
    let mut results = Vec::new();

    for candidate in registry_app_paths_lookup(query) {
        if results.len() >= MAX_SEARCH_RESULTS {
            return results;
        }
        let canonical =
            fs::canonicalize(&candidate.path).unwrap_or_else(|_| candidate.path.clone());
        if seen.insert(normalize_dedup_key(&canonical)) {
            results.push(candidate);
        }
    }

    let roots = search_roots();
    let mut visited = 0usize;
    for root in roots {
        if results.len() >= MAX_SEARCH_RESULTS || visited >= MAX_DEEP_SEARCH_ENTRIES {
            break;
        }
        deep_search_dir(&root, query, 0, &mut visited, &mut seen, &mut results);
    }

    results
}

fn deep_search_dir(
    dir: &Path,
    query: &str,
    depth: usize,
    visited: &mut usize,
    seen: &mut HashSet<String>,
    results: &mut Vec<AppCandidate>,
) {
    if depth > MAX_DEEP_SEARCH_DEPTH
        || results.len() >= MAX_SEARCH_RESULTS
        || *visited >= MAX_DEEP_SEARCH_ENTRIES
    {
        return;
    }

    for entry in list_visible_entries(dir) {
        if results.len() >= MAX_SEARCH_RESULTS || *visited >= MAX_DEEP_SEARCH_ENTRIES {
            return;
        }
        *visited += 1;

        if is_app_entry(&entry) {
            let candidate = candidate_from_disk(entry);
            if matches_candidate(query, &candidate) {
                let canonical =
                    fs::canonicalize(&candidate.path).unwrap_or_else(|_| candidate.path.clone());
                if seen.insert(normalize_dedup_key(&canonical)) {
                    results.push(candidate);
                }
            }
        } else if entry.is_dir() && depth < MAX_DEEP_SEARCH_DEPTH {
            deep_search_dir(&entry, query, depth + 1, visited, seen, results);
        }
    }
}

/// Looks up `query` (or `query.exe`) in `HKCU` and `HKLM`
/// `SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths`.
#[cfg(windows)]
fn registry_app_paths_lookup(query: &str) -> Vec<AppCandidate> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ, REG_EXPAND_SZ, REG_SZ,
        REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::core::PCWSTR;

    let subkey_name = if query.to_ascii_lowercase().ends_with(".exe") {
        query.to_owned()
    } else {
        format!("{query}.exe")
    };
    let subkey_path =
        format!("SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{subkey_name}");
    let subkey_wide: Vec<u16> = subkey_path
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut out = Vec::new();
    for root in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut hkey = HKEY::default();
        let open_err = unsafe {
            RegOpenKeyExW(
                root,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                KEY_READ,
                &mut hkey,
            )
        };
        if open_err != ERROR_SUCCESS {
            continue;
        }

        let value = read_reg_default_string(hkey);
        unsafe {
            let _ = RegCloseKey(hkey);
        }

        if let Some(raw_path) = value {
            let trimmed = raw_path.trim().trim_matches('"');
            let expanded = expand_env_vars_in_path(trimmed);
            let path = PathBuf::from(expanded);
            if path.is_file() {
                let mut candidate = candidate_from_disk(path);
                if candidate.app_id.is_none() {
                    candidate.app_id = Some(subkey_name.clone());
                }
                out.push(candidate);
            }
        }
    }
    return out;

    fn read_reg_default_string(hkey: HKEY) -> Option<String> {
        let mut value_type = REG_VALUE_TYPE::default();
        let mut byte_len: u32 = 0;
        let query_len_err = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR::null(),
                None,
                Some(&mut value_type),
                None,
                Some(&mut byte_len),
            )
        };
        if query_len_err != ERROR_SUCCESS || byte_len == 0 || byte_len > 65_536 {
            return None;
        }
        if value_type != REG_SZ && value_type != REG_EXPAND_SZ {
            return None;
        }
        let mut buf = vec![0u8; byte_len as usize];
        let query_err = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR::null(),
                None,
                Some(&mut value_type),
                Some(buf.as_mut_ptr()),
                Some(&mut byte_len),
            )
        };
        if query_err != ERROR_SUCCESS {
            return None;
        }
        let u16_len = (byte_len as usize) / 2;
        let mut wide = Vec::with_capacity(u16_len);
        for chunk in buf[..u16_len * 2].as_chunks::<2>().0 {
            wide.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        while wide.last() == Some(&0) {
            wide.pop();
        }
        let s = String::from_utf16_lossy(&wide);
        if s.trim().is_empty() { None } else { Some(s) }
    }
}

#[cfg(not(windows))]
fn registry_app_paths_lookup(_query: &str) -> Vec<AppCandidate> {
    Vec::new()
}

/// Extracts `(display_names, localized_names)` from a Windows PE executable's
/// `VS_VERSION_INFO` resource (`ProductName`, `FileDescription`, `InternalName`).
///
/// The first translation table (and neutral/US-English `0x0000` / `0x0409`) is
/// classified as primary [`NameMatch::Identity`] `display_names`; additional
/// language tables are classified as [`NameMatch::Localized`] `localized_names`.
#[cfg(windows)]
#[must_use]
pub fn extract_pe_version_names(path: &Path) -> (Vec<String>, Vec<String>) {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "version")]
    unsafe extern "system" {
        fn GetFileVersionInfoSizeW(lptstr_filename: *const u16, lpdw_handle: *mut u32) -> u32;
        fn GetFileVersionInfoW(
            lptstr_filename: *const u16,
            dw_handle: u32,
            dw_len: u32,
            lp_data: *mut c_void,
        ) -> i32;
        fn VerQueryValueW(
            p_block: *const c_void,
            lp_sub_block: *const u16,
            lplp_buffer: *mut *mut c_void,
            pu_len: *mut u32,
        ) -> i32;
    }

    let wide_path: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut handle: u32 = 0;
    let size = unsafe { GetFileVersionInfoSizeW(wide_path.as_ptr(), &mut handle) };
    if size == 0 || size > 4 * 1024 * 1024 {
        return (Vec::new(), Vec::new());
    }

    let mut buffer = vec![0u8; size as usize];
    let ok = unsafe {
        GetFileVersionInfoW(
            wide_path.as_ptr(),
            0,
            size,
            buffer.as_mut_ptr().cast::<c_void>(),
        )
    };
    if ok == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut translations: Vec<(u16, u16)> = Vec::new();
    let trans_query: Vec<u16> = "\\VarFileInfo\\Translation"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut trans_ptr: *mut c_void = std::ptr::null_mut();
    let mut trans_bytes: u32 = 0;
    let has_trans = unsafe {
        VerQueryValueW(
            buffer.as_ptr().cast::<c_void>(),
            trans_query.as_ptr(),
            &mut trans_ptr,
            &mut trans_bytes,
        )
    };
    if has_trans != 0 && !trans_ptr.is_null() && trans_bytes >= 4 {
        let pair_count = (trans_bytes as usize) / 4;
        let raw_u16 =
            unsafe { std::slice::from_raw_parts(trans_ptr.cast::<u16>(), pair_count * 2) };
        for pair in raw_u16.as_chunks::<2>().0 {
            translations.push((pair[0], pair[1]));
        }
    }
    if translations.is_empty() {
        translations.push((0x0409, 0x04B0));
    }

    let mut display_names: Vec<String> = Vec::new();
    let mut localized_names: Vec<String> = Vec::new();
    let keys = ["ProductName", "FileDescription", "InternalName"];

    for (idx, &(lang, codepage)) in translations.iter().enumerate() {
        let is_primary = idx == 0 || lang == 0x0409 || lang == 0x0000;
        for key in keys {
            let sub = format!("\\StringFileInfo\\{lang:04x}{codepage:04x}\\{key}");
            let sub_wide: Vec<u16> = sub.encode_utf16().chain(std::iter::once(0)).collect();
            let mut val_ptr: *mut c_void = std::ptr::null_mut();
            let mut val_len: u32 = 0;
            let found = unsafe {
                VerQueryValueW(
                    buffer.as_ptr().cast::<c_void>(),
                    sub_wide.as_ptr(),
                    &mut val_ptr,
                    &mut val_len,
                )
            };
            if found == 0 || val_ptr.is_null() || val_len == 0 {
                continue;
            }
            let slice =
                unsafe { std::slice::from_raw_parts(val_ptr.cast::<u16>(), val_len as usize) };
            let trimmed_u16 = match slice.iter().position(|&c| c == 0) {
                Some(nul) => &slice[..nul],
                None => slice,
            };
            let value = String::from_utf16_lossy(trimmed_u16).trim().to_owned();
            if !is_valid_localized_value(&value) {
                continue;
            }
            let target = if is_primary {
                &mut display_names
            } else {
                &mut localized_names
            };
            if !target
                .iter()
                .any(|existing| eq_case_insensitive(existing, &value))
            {
                target.push(value);
            }
        }
    }

    (display_names, localized_names)
}

#[cfg(not(windows))]
#[must_use]
pub fn extract_pe_version_names(_path: &Path) -> (Vec<String>, Vec<String>) {
    (Vec::new(), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_ff_app_names_{prefix}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_dummy_file(dir: &Path, relative: &str) -> PathBuf {
        let path = dir.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&path, b"dummy").expect("write dummy file");
        path
    }

    #[test]
    fn exact_localized_name_resolves_only_one_candidate() {
        let localized = "Δ42 Tools";
        let first = AppCandidate::from_path(r"C:\Program Files\Alpha\App1.exe")
            .with_app_id("example.first")
            .with_display_name("First App")
            .with_localized_name(localized);
        let second = AppCandidate::from_path(r"C:\Program Files\Beta\App2.exe")
            .with_app_id("example.second")
            .with_display_name("Second App")
            .with_localized_name(localized);

        let one = vec![first.clone()];
        // Leading/trailing whitespace + Unicode case folding.
        assert_eq!(
            resolve_in_candidates("  δ42 tools  ", &one, |_| Vec::new()),
            Some(OpenTarget::App {
                path: first.path.clone()
            })
        );
        // Word matching only inspects filename stem, never localized names.
        assert_eq!(resolve_in_candidates("Tools", &one, |_| Vec::new()), None);
        // Raw metadata keys never match.
        assert_eq!(
            resolve_in_candidates("CFBundleDisplayName", &one, |_| Vec::new()),
            None
        );
        // Path separators are rejected.
        assert_eq!(
            resolve_in_candidates(&format!("../{localized}"), &one, |_| Vec::new()),
            None
        );
        assert_eq!(
            resolve_in_candidates(&format!(r"..\{localized}"), &one, |_| Vec::new()),
            None
        );

        // Two candidates sharing the same localized name are ambiguous.
        let both = vec![first.clone(), second];
        assert_eq!(
            resolve_in_candidates(localized, &both, |_| Vec::new()),
            None
        );
        // App ID still resolves uniquely to the first candidate.
        assert_eq!(
            resolve_in_candidates("example.first", &both, |_| Vec::new()),
            Some(OpenTarget::App {
                path: first.path.clone()
            })
        );
    }

    #[test]
    fn localized_name_never_beats_another_apps_identity() {
        let alpha = AppCandidate::from_path(r"C:\Apps\Alpha.exe")
            .with_app_id("example.alpha")
            .with_display_name("Alpha Writer");
        let beta1 = AppCandidate::from_path(r"C:\Apps\Beta1.exe").with_localized_name("Alpha");
        let beta2 =
            AppCandidate::from_path(r"C:\Apps\Beta2.exe").with_localized_name("example.alpha");
        let beta3 =
            AppCandidate::from_path(r"C:\Apps\Beta3.exe").with_localized_name("Alpha Writer");

        let apps = vec![alpha.clone(), beta1, beta2.clone(), beta3];
        for query in [
            "Alpha",
            "alpha.exe",
            "example.alpha",
            "EXAMPLE.ALPHA",
            "Alpha Writer",
        ] {
            assert_eq!(
                resolve_in_candidates(query, &apps, |_| Vec::new()),
                Some(OpenTarget::App {
                    path: alpha.path.clone()
                }),
                "query={query}"
            );
        }

        assert_eq!(
            match_candidate("example.alpha", &alpha),
            Some(NameMatch::Identity)
        );
        assert_eq!(
            match_candidate("example.alpha", &beta2),
            Some(NameMatch::Localized)
        );
    }

    #[test]
    fn ambiguous_identity_is_refused_not_handed_to_translation() {
        let gamma1 = AppCandidate::from_path(r"C:\One\Gamma.exe");
        let gamma2 = AppCandidate::from_path(r"C:\Two\Gamma.exe");
        let delta = AppCandidate::from_path(r"C:\One\Delta.exe").with_localized_name("Gamma");

        let apps = vec![gamma1, gamma2, delta];
        assert_eq!(exact("Gamma", &apps), Hit::Ambiguous);
        assert_eq!(resolve_in_candidates("Gamma", &apps, |_| Vec::new()), None);
    }

    #[test]
    fn aliases_resolve_tier_two_and_respect_ambiguity() {
        let vscode = AppCandidate::from_path(r"C:\StartMenu\Visual Studio Code.lnk");
        let settings = AppCandidate::from_path(r"C:\StartMenu\System Settings.lnk");
        let apps = vec![vscode.clone(), settings.clone()];

        assert_eq!(
            resolve_in_candidates("vs code", &apps, |_| Vec::new()),
            Some(OpenTarget::App {
                path: vscode.path.clone()
            })
        );
        assert_eq!(
            resolve_in_candidates("VSCODE", &apps, |_| Vec::new()),
            Some(OpenTarget::App {
                path: vscode.path.clone()
            })
        );
        assert_eq!(
            resolve_in_candidates("system preferences", &apps, |_| Vec::new()),
            Some(OpenTarget::App {
                path: settings.path.clone()
            })
        );

        // Two Visual Studio Code installs make the alias ambiguous and refuse fallback.
        let dup = AppCandidate::from_path(r"C:\Other\Visual Studio Code.lnk");
        let fallback_called = std::cell::Cell::new(false);
        let res = resolve_in_candidates("vscode", &[vscode, dup], |_| {
            fallback_called.set(true);
            vec![AppCandidate::from_path(
                r"C:\Fallback\Visual Studio Code.exe",
            )]
        });
        assert_eq!(res, None);
        assert!(!fallback_called.get());
    }

    #[test]
    fn by_word_matches_whole_words_including_last_non_numeric_word() {
        let word = AppCandidate::from_path(r"C:\StartMenu\Microsoft Word.lnk");
        let settings = AppCandidate::from_path(r"C:\StartMenu\System Settings.lnk");
        let find_my = AppCandidate::from_path(r"C:\StartMenu\Find My.lnk");
        let time_machine = AppCandidate::from_path(r"C:\StartMenu\Time Machine.lnk");
        let photoshop = AppCandidate::from_path(r"C:\StartMenu\Adobe Photoshop 2025.lnk");
        let go_app = AppCandidate::from_path(r"C:\StartMenu\Quick Go.lnk");

        let apps = vec![
            word.clone(),
            settings.clone(),
            find_my,
            time_machine,
            photoshop.clone(),
            go_app,
        ];

        assert_eq!(by_word("word", &apps), Hit::One(&word));
        assert_eq!(by_word("settings", &apps), Hit::One(&settings));
        assert_eq!(by_word("photoshop", &apps), Hit::One(&photoshop));
        assert_eq!(by_word("adobe photoshop", &apps), Hit::One(&photoshop));

        // First word only (missing last non-numeric word) must not match.
        assert_eq!(by_word("find", &apps), Hit::None);
        assert_eq!(by_word("time", &apps), Hit::None);
        assert_eq!(by_word("microsoft", &apps), Hit::None);

        // Short queries (< 3 chars) never match by word.
        assert_eq!(by_word("go", &apps), Hit::None);
        assert_eq!(by_word("a", &apps), Hit::None);

        // Ambiguous by-word returns Ambiguous.
        let word2 = AppCandidate::from_path(r"C:\StartMenu\Free Word.lnk");
        assert_eq!(by_word("word", &[word, word2]), Hit::Ambiguous);
    }

    #[test]
    fn tier_four_fallback_filters_non_standalone_and_requires_exact_match() {
        let trash_app = AppCandidate::from_path(r"C:\$Recycle.Bin\S-1-5-21\Blender.exe");
        let nested_helper =
            AppCandidate::from_path(r"C:\Apps\Outer.app\Contents\Helpers\Blender.app");
        let uninstaller = AppCandidate::from_path(r"C:\Apps\Blender\uninstall.exe");
        let real_app = AppCandidate::from_path(r"C:\Program Files\Blender\Blender.exe");

        let found = resolve_in_candidates("Blender", &[], |_| {
            vec![
                trash_app.clone(),
                nested_helper.clone(),
                uninstaller.clone(),
                real_app.clone(),
            ]
        });
        assert_eq!(
            found,
            Some(OpenTarget::App {
                path: real_app.path.clone()
            })
        );

        // Only non-standalone hits -> None.
        let none = resolve_in_candidates("Blender", &[], |_| {
            vec![trash_app, nested_helper, uninstaller]
        });
        assert_eq!(none, None);
    }

    #[test]
    fn candidates_in_scans_top_level_and_one_subfolder_deduplicated() {
        let root = temp_dir("scan");
        let top = write_dummy_file(&root, "Notepad.lnk");
        let one_down = write_dummy_file(&root, r"Office\Microsoft Word.lnk");
        let two_down = write_dummy_file(&root, r"Deep\Sub\HiddenDeep.lnk");
        let dotfile = write_dummy_file(&root, ".hidden.exe");

        // Passing root twice (and Office explicitly) must deduplicate.
        let office_dir = root.join("Office");
        let found = candidates_in(&[root.clone(), root.clone(), office_dir]);
        let names: Vec<String> = found
            .iter()
            .filter_map(|c| {
                c.path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_owned)
            })
            .collect();

        assert!(names.contains(&"Notepad.lnk".to_owned()));
        assert!(names.contains(&"Microsoft Word.lnk".to_owned()));
        assert!(!names.contains(&"HiddenDeep.lnk".to_owned()));
        assert!(!names.contains(&".hidden.exe".to_owned()));
        assert_eq!(
            names
                .iter()
                .filter(|n| n.as_str() == "Microsoft Word.lnk")
                .count(),
            1
        );

        let resolved = installed_in("word", std::slice::from_ref(&root), |_| Vec::new());
        assert_eq!(
            resolved.and_then(|t| t.app_path().and_then(|p| fs::canonicalize(p).ok())),
            fs::canonicalize(&one_down).ok()
        );
        assert_eq!(
            installed_in("Notepad", std::slice::from_ref(&root), |_| Vec::new())
                .and_then(|t| t.app_path().and_then(|p| fs::canonicalize(p).ok())),
            fs::canonicalize(&top).ok()
        );

        let _ = (two_down, dotfile);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn standalone_and_safe_search_query_guards() {
        assert!(is_standalone(Path::new(r"C:\Program Files\App\App.exe")));
        assert!(is_standalone(Path::new(r"C:\StartMenu\Slack.lnk")));
        assert!(!is_standalone(Path::new(r"C:\$Recycle.Bin\Slack.lnk")));
        assert!(!is_standalone(Path::new(r"C:\Users\me\.Trash\Slack.app")));
        assert!(!is_standalone(Path::new(
            r"C:\Apps\Main.app\Contents\Helper.app"
        )));
        assert!(!is_standalone(Path::new(
            r"C:\Program Files\App\uninstall.exe"
        )));
        assert!(!is_standalone(Path::new(
            r"C:\Program Files\App\readme.txt"
        )));

        assert!(is_safe_search_query("Visual Studio Code"));
        assert!(is_safe_search_query("Partagé"));
        assert!(!is_safe_search_query(""));
        assert!(!is_safe_search_query(
            &"a".repeat(MAX_SEARCH_QUERY_CHARS + 1)
        ));
        assert!(!is_safe_search_query("foo*bar"));
        assert!(!is_safe_search_query("foo?bar"));
        assert!(!is_safe_search_query(r#"foo"bar"#));
        assert!(!is_safe_search_query("foo'bar"));
        assert!(!is_safe_search_query(r"foo\bar"));
        assert!(!is_safe_search_query("foo\nbar"));
    }

    #[test]
    fn store_app_and_env_helpers_work() {
        let teams = AppCandidate::store_app(
            "MSTeams_8wekyb3d8bbwe!MSTeams",
            "Microsoft Teams",
            vec!["Équipes".to_owned()],
        );
        assert_eq!(
            resolve_in_candidates("Équipes", std::slice::from_ref(&teams), |_| Vec::new()),
            Some(OpenTarget::StoreApp {
                app_user_model_id: "MSTeams_8wekyb3d8bbwe!MSTeams".to_owned()
            })
        );
        assert_eq!(
            resolve_in_candidates("MSTeams_8wekyb3d8bbwe!MSTeams", &[teams], |_| Vec::new()),
            Some(OpenTarget::StoreApp {
                app_user_model_id: "MSTeams_8wekyb3d8bbwe!MSTeams".to_owned()
            })
        );

        let expanded = expand_env_vars_with(r"%ProgramFiles%\App\app.exe", |k| {
            (k == "ProgramFiles").then(|| r"C:\Program Files".to_owned())
        });
        assert_eq!(expanded, r"C:\Program Files\App\app.exe");

        let dirs = default_app_directories_from_env(
            Some(r"C:\ProgramData"),
            Some(r"C:\Users\Alice\AppData\Roaming"),
            Some(r"C:\Program Files"),
            Some(r"C:\Program Files (x86)"),
            Some(r"C:\Users\Alice\AppData\Local"),
        );
        assert_eq!(dirs.len(), 5);
        assert!(dirs[0].ends_with(r"Start Menu\Programs"));
        assert!(dirs[4].ends_with("Programs"));
    }

    #[test]
    fn mui_indirect_strings_are_ignored_in_localized_names() {
        let cand = AppCandidate::from_path(r"C:\Apps\Calc.exe")
            .with_localized_name("@%SystemRoot%\\System32\\calc.exe,-101");
        assert_eq!(
            match_candidate("@%SystemRoot%\\System32\\calc.exe,-101", &cand),
            None
        );
        assert_eq!(match_candidate("Calc", &cand), Some(NameMatch::Identity));
    }
}
