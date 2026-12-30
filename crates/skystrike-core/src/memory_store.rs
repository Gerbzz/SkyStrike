//! Profile-scoped persistent memory with a strict 1,500-character cap,
//! optimistic Compare-And-Swap (`MemoryRevision`), atomic symlink-safe writes,
//! and regex + Shannon-entropy secret scanning.
//!
//! Security & durability invariants:
//! - Memory files are strictly scoped under `<config_dir>/memory/<profile>.md`
//!   (requiring an absolute `config_dir` without `..` traversal) and never probe
//!   the current working directory.
//! - Every read and write rejects symlinks and Windows NTFS reparse points on
//!   the memory directory, lock file, and target file.
//! - Writes serialize under an exclusive profile lock file (`<profile>.md.lock`),
//!   verify `expected == actual` [`MemoryRevision`], write to a unique sibling
//!   temp file (`create_new`), `sync_all()`, and atomically replace the target.
//! - [`contains_sensitive_memory`] combines precompiled `regex-automata` rules
//!   (AWS, OpenAI, Anthropic, GitHub, JWT, PEM private keys, provider prefixes,
//!   Bearer/Basic auth, URL credentials, and password/secret key-value pairs)
//!   with Shannon-entropy scanning to block secret exfiltration into durable
//!   memory while preserving benign notes and environment variable names.

use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::authority::{StrikeError, serde_decimal};
use crate::ledger::json_codec::sha256;

/// Hard character limit for durable profile memory (`1,500` Unicode scalar values).
pub const MAX_MEMORY_CHARS: usize = 1_500;

/// Maximum byte length of a [`MemoryProfileId`].
pub const MAX_PROFILE_ID_LEN: usize = 48;

/// Minimum length of an opaque token eligible for Shannon-entropy secret detection.
pub const HIGH_ENTROPY_MIN_LEN: usize = 24;

/// Minimum Shannon entropy (bits/char) for mixed-class opaque tokens.
pub const HIGH_ENTROPY_MIXED_BITS: f64 = 3.8;

/// Minimum length of a pure-hex token eligible for Shannon-entropy secret detection.
pub const HIGH_ENTROPY_HEX_MIN_LEN: usize = 32;

/// Minimum Shannon entropy (bits/char) for pure-hex opaque tokens.
pub const HIGH_ENTROPY_HEX_BITS: f64 = 3.3;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validated single-segment memory profile identifier (`[A-Za-z0-9_-]{1..=48}`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct MemoryProfileId(String);

impl MemoryProfileId {
    /// Parses and validates a profile identifier.
    pub fn parse(raw: &str) -> Result<Self, MemoryError> {
        if !(1..=MAX_PROFILE_ID_LEN).contains(&raw.len())
            || !raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            || contains_sensitive_memory(raw)
        {
            return Err(MemoryError::InvalidProfileId(raw.to_owned()));
        }
        Ok(Self(raw.to_owned()))
    }

    /// Returns the validated profile name string.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for MemoryProfileId {
    fn default() -> Self {
        Self("default".to_owned())
    }
}

impl fmt::Display for MemoryProfileId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for MemoryProfileId {
    type Error = MemoryError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<MemoryProfileId> for String {
    fn from(value: MemoryProfileId) -> Self {
        value.0
    }
}

impl FromStr for MemoryProfileId {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Deterministic optimistic concurrency token for Compare-And-Swap memory updates.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct MemoryRevision(#[serde(with = "serde_decimal")] pub u64);

impl MemoryRevision {
    /// Revision representing an absent / uninitialized memory file.
    pub const EMPTY: Self = Self(0);

    /// Returns the raw numeric revision value.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for MemoryRevision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Immutable profile-scoped memory snapshot.
///
/// `Debug` intentionally omits `text` so durable reference data is never leaked
/// into operational diagnostic logs.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub profile: MemoryProfileId,
    pub revision: MemoryRevision,
    pub text: String,
}

impl fmt::Debug for MemorySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemorySnapshot")
            .field("profile", &self.profile)
            .field("revision", &self.revision)
            .field("char_len", &self.text.chars().count())
            .finish_non_exhaustive()
    }
}

/// Configuration for optional profile-scoped durable memory.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    pub enabled: bool,
    pub profile: MemoryProfileId,
    /// Explicit reload snapshot for the opening turn; never persisted in settings.
    #[serde(skip)]
    pub snapshot: Option<MemorySnapshot>,
}

/// Classification of sensitive material blocked by [`contains_sensitive_memory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensitiveCategory {
    AwsKey,
    OpenAiKey,
    AnthropicKey,
    GitHubToken,
    JwtToken,
    PemPrivateKey,
    PasswordOrSecretAssignment,
    BearerOrBasicAuth,
    UrlCredentials,
    ProviderTokenPrefix,
    HighEntropySecret,
}

/// Metadata describing why a candidate memory payload was rejected.
///
/// Intentionally carries no raw matched secret slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SensitiveFinding {
    pub category: SensitiveCategory,
    pub rule: &'static str,
    /// 1-based line number where the sensitive pattern was detected.
    pub line: usize,
}

/// Errors returned by [`MemoryStore`] validation, CAS updates, and atomic I/O.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("invalid memory config directory: {0}")]
    InvalidConfigDir(String),

    #[error("invalid memory profile id '{0}'")]
    InvalidProfileId(String),

    #[error("memory exceeds {limit} characters (got {chars})")]
    TooLong { chars: usize, limit: usize },

    #[error("invalid memory content: {0}")]
    InvalidContent(String),

    #[error(
        "memory rejected due to sensitive content ({:?}, rule '{}', line {})",
        .0.category,
        .0.rule,
        .0.line
    )]
    SensitiveContent(SensitiveFinding),

    #[error("memory revision conflict: expected {expected}, actual {actual}")]
    RevisionConflict {
        expected: MemoryRevision,
        actual: MemoryRevision,
    },

    #[error("refusing symlink or reparse point at '{}'", .0.display())]
    SymlinkRejected(PathBuf),

    #[error("invalid memory line index {index} (line count: {count})")]
    InvalidLineIndex { index: usize, count: usize },

    #[error("invalid memory entry: {0}")]
    InvalidEntry(String),

    #[error("memory I/O error at '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

impl From<MemoryError> for StrikeError {
    fn from(err: MemoryError) -> Self {
        match err {
            MemoryError::InvalidConfigDir(reason)
            | MemoryError::InvalidProfileId(reason)
            | MemoryError::InvalidContent(reason)
            | MemoryError::InvalidEntry(reason) => Self::ValidationFailed {
                field: "memory".into(),
                reason,
            },
            MemoryError::TooLong { chars, limit } => Self::BudgetExceeded {
                metric: "memory_chars".into(),
                requested: chars as u64,
                limit: limit as u64,
            },
            MemoryError::SensitiveContent(finding) => Self::PolicyRefused {
                category: "sensitive_memory".into(),
                reason: format!(
                    "blocked {:?} ({}) at line {}",
                    finding.category, finding.rule, finding.line
                ),
            },
            MemoryError::RevisionConflict { expected, actual } => Self::RevisionConflict {
                entity: "memory".into(),
                id: "profile".into(),
                expected_revision: expected.as_u64(),
                actual_revision: actual.as_u64(),
            },
            MemoryError::SymlinkRejected(path) => Self::PolicyRefused {
                category: "filesystem".into(),
                reason: format!("symlink or reparse point rejected at '{}'", path.display()),
            },
            MemoryError::InvalidLineIndex { index, count } => Self::ValidationFailed {
                field: "line_index".into(),
                reason: format!("index {index} out of bounds for {count} lines"),
            },
            MemoryError::Io { path, source } => Self::StorageIo {
                operation: format!("memory_io({})", path.display()),
                detail: source.to_string(),
            },
        }
    }
}

// ============================================================================
// Regex + Entropy Secret Scanning
// ============================================================================

struct SecretPatterns {
    pem_private_key: Regex,
    aws_access_key: Regex,
    aws_secret_assign: Regex,
    anthropic_key: Regex,
    openai_key: Regex,
    github_token: Regex,
    jwt_full: Regex,
    jwt_header_token: Regex,
    provider_prefix: Regex,
    bearer_or_basic: Regex,
    url_credentials: Regex,
}

fn secret_patterns() -> &'static SecretPatterns {
    static PATTERNS: OnceLock<SecretPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static secret scanner regex");
        SecretPatterns {
            pem_private_key: rx(
                r"(?i)-----\s*BEGIN\s+(?:[A-Z0-9 ]*\s+)?PRIVATE\s+KEY(?:\s+BLOCK)?\s*-----",
            ),
            aws_access_key: rx(
                r"(?:^|[^A-Za-z0-9_])(?:AKIA|ASIA|ABIA|ACCA|AGPA|AIDA|AIPA|ANPA|ANVA|AROA|A3T[A-Z0-9])[A-Z0-9]{16}(?:[^A-Za-z0-9_]|$)",
            ),
            aws_secret_assign: rx(
                r#"(?i)(?:^|[^A-Za-z0-9_])(?:aws_secret_access_key|aws_session_token|aws_access_key_id)\s*[:=]\s*['"]?[A-Za-z0-9/+=_-]{16,}"#,
            ),
            anthropic_key: rx(
                r"(?:^|[^A-Za-z0-9_-])sk-ant-(?:api\d{2}-|admin\d{2}-|sid\d{2}-)?[A-Za-z0-9_-]{16,}",
            ),
            openai_key: rx(
                r"(?:^|[^A-Za-z0-9_-])sk-(?:proj-|svcacct-|admin-|none-)?[A-Za-z0-9_-]{16,}",
            ),
            github_token: rx(
                r"(?:^|[^A-Za-z0-9_])(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,})",
            ),
            jwt_full: rx(
                r"(?:^|[^A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}",
            ),
            jwt_header_token: rx(r"(?:^|[^A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{16,}"),
            provider_prefix: rx(
                r"(?:^|[^A-Za-z0-9_])(?:(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{12,}|xox[bpoars]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{30,}|hf_[A-Za-z0-9]{16,}|npm_[A-Za-z0-9]{16,}|pypi-[A-Za-z0-9_-]{16,}|sq0csp-[A-Za-z0-9_-]{16,}|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,})",
            ),
            bearer_or_basic: rx(
                r"(?i)(?:^|[^A-Za-z0-9_])(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}",
            ),
            url_credentials: rx(
                r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]{1,64}:[^/\s@]{1,128}@[^\s/]+",
            ),
        }
    })
}

/// Sensitive key identifiers whose non-empty `=` or `:` assignments are blocked.
const SENSITIVE_ASSIGNMENT_KEYS: &[&str] = &[
    "password",
    "passwd",
    "passphrase",
    "pwd",
    "secret",
    "api_key",
    "apikey",
    "token",
    "access_token",
    "auth_token",
    "authorization",
    "refresh_token",
    "private_key",
    "client_secret",
    "signing_key",
    "master_key",
    "db_password",
    "database_password",
    "smtp_password",
    "aws_secret_access_key",
    "aws_session_token",
];

/// Computes the Shannon entropy (in bits per byte) of `text`.
pub fn shannon_entropy(text: &str) -> f64 {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let len = bytes.len() as f64;
    let mut entropy = 0.0;
    for &count in &counts {
        if count > 0 {
            let p = f64::from(count) / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// Returns `true` if `text` matches any known credential format, password/secret
/// assignment, PEM private key, JWT, or high-entropy opaque secret token.
pub fn contains_sensitive_memory(text: &str) -> bool {
    scan_sensitive_memory(text).is_some()
}

/// Scans `text` for sensitive credentials and returns the first [`SensitiveFinding`]
/// without exposing the matched secret payload.
pub fn scan_sensitive_memory(text: &str) -> Option<SensitiveFinding> {
    let pats = secret_patterns();

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;

        if pats.pem_private_key.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::PemPrivateKey,
                rule: "pem_private_key_header",
                line: line_no,
            });
        }
        if pats.aws_access_key.is_match(line) || pats.aws_secret_assign.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::AwsKey,
                rule: "aws_credential",
                line: line_no,
            });
        }
        if pats.anthropic_key.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::AnthropicKey,
                rule: "anthropic_api_key",
                line: line_no,
            });
        }
        if pats.openai_key.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::OpenAiKey,
                rule: "openai_api_key",
                line: line_no,
            });
        }
        if pats.github_token.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::GitHubToken,
                rule: "github_token",
                line: line_no,
            });
        }
        if pats.jwt_full.is_match(line) || pats.jwt_header_token.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::JwtToken,
                rule: "jwt_token",
                line: line_no,
            });
        }
        if pats.provider_prefix.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::ProviderTokenPrefix,
                rule: "provider_secret_prefix",
                line: line_no,
            });
        }
        if pats.url_credentials.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::UrlCredentials,
                rule: "url_embedded_credentials",
                line: line_no,
            });
        }
        if pats.bearer_or_basic.is_match(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::BearerOrBasicAuth,
                rule: "http_auth_header",
                line: line_no,
            });
        }
        if has_sensitive_assignment(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::PasswordOrSecretAssignment,
                rule: "sensitive_key_value_assignment",
                line: line_no,
            });
        }
        if has_high_entropy_token(line) {
            return Some(SensitiveFinding {
                category: SensitiveCategory::HighEntropySecret,
                rule: "high_entropy_opaque_token",
                line: line_no,
            });
        }
    }

    None
}

fn has_sensitive_assignment(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    for (pos, sep) in lower.match_indices(['=', ':']) {
        // Ignore URL scheme separators like `https://`.
        if sep == ":" && lower[pos + 1..].starts_with("//") {
            continue;
        }
        let value = line[pos + 1..].trim_start();
        if value.is_empty()
            || value.starts_with("\"\"")
            || value.starts_with("''")
            || value.starts_with("<")
        {
            continue;
        }
        let key = lower[..pos]
            .trim_end()
            .trim_end_matches(['\'', '"', '`'])
            .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .next()
            .unwrap_or_default();
        if SENSITIVE_ASSIGNMENT_KEYS.contains(&key) {
            return true;
        }
    }
    false
}

fn has_high_entropy_token(line: &str) -> bool {
    for raw in line.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '=' | ':'
                    | ','
                    | ';'
                    | '"'
                    | '\''
                    | '`'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '<'
                    | '>'
                    | '?'
                    | '&'
            )
    }) {
        let token = raw.trim_matches(|c: char| matches!(c, '.' | '!' | '*'));
        if token.len() < HIGH_ENTROPY_MIN_LEN {
            continue;
        }
        // Skip filesystem paths, URLs, standard UUIDs, and pure uppercase/snake env names.
        if token.contains('\\')
            || token.starts_with("http://")
            || token.starts_with("https://")
            || looks_like_unix_path(token)
            || is_standard_uuid(token)
            || is_env_var_identifier(token)
        {
            continue;
        }
        if !token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'_' | b'-'))
        {
            continue;
        }

        // Pure hexadecimal secret (e.g. 128-bit+ API hex key or SHA-like bearer token).
        if token.len() >= HIGH_ENTROPY_HEX_MIN_LEN && token.bytes().all(|b| b.is_ascii_hexdigit()) {
            let has_digit = token.bytes().any(|b| b.is_ascii_digit());
            let has_hex_alpha = token.bytes().any(|b| b.is_ascii_alphabetic());
            if has_digit && has_hex_alpha && shannon_entropy(token) >= HIGH_ENTROPY_HEX_BITS {
                return true;
            }
            continue;
        }

        let has_lower = token.bytes().any(|b| b.is_ascii_lowercase());
        let has_upper = token.bytes().any(|b| b.is_ascii_uppercase());
        let has_digit = token.bytes().any(|b| b.is_ascii_digit());
        let has_symbol = token
            .bytes()
            .any(|b| matches!(b, b'+' | b'/' | b'=' | b'_' | b'-'));
        let class_count = usize::from(has_lower)
            + usize::from(has_upper)
            + usize::from(has_digit)
            + usize::from(has_symbol);

        // Require at least 3 character classes (with at least one digit) to avoid
        // flagging natural CamelCase or hyphenated identifiers.
        if class_count >= 3 && has_digit && shannon_entropy(token) >= HIGH_ENTROPY_MIXED_BITS {
            return true;
        }
    }
    false
}

fn looks_like_unix_path(token: &str) -> bool {
    if !token.starts_with('/') {
        return false;
    }
    // Unix filesystem paths have multiple short alphabetic segments (e.g. /usr/local/bin/foo),
    // whereas base64 secrets rarely start with '/' followed by lowercase path segments.
    let segs: Vec<&str> = token.split('/').filter(|s| !s.is_empty()).collect();
    segs.len() >= 2
        && segs.iter().all(|s| {
            s.len() <= 24
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-' || b == b'_')
        })
}

fn is_standard_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return false;
    }
    b.iter()
        .enumerate()
        .all(|(i, &ch)| matches!(i, 8 | 13 | 18 | 23) || ch.is_ascii_hexdigit())
}

fn is_env_var_identifier(s: &str) -> bool {
    s.bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

// ============================================================================
// Profile-Scoped MemoryStore with CAS & Atomic Writes
// ============================================================================

/// Profile-scoped durable memory store enforcing the 1,500-char cap,
/// [`MemoryRevision`] CAS, symlink/reparse rejection, exclusive file locking,
/// atomic replacement, and [`contains_sensitive_memory`] screening.
#[derive(Debug, Clone)]
pub struct MemoryStore {
    profile: MemoryProfileId,
    path: PathBuf,
}

impl MemoryStore {
    /// Hard character limit matching [`MAX_MEMORY_CHARS`].
    pub const MAX_CHARS: usize = MAX_MEMORY_CHARS;

    /// Constructs a store at `<config_dir>/memory/<profile>.md`.
    ///
    /// Rejects relative paths and `..` traversal components.
    pub fn new(
        config_dir: impl AsRef<Path>,
        profile: MemoryProfileId,
    ) -> Result<Self, MemoryError> {
        let root = config_dir.as_ref();
        if !root.is_absolute() || root.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(MemoryError::InvalidConfigDir(
                "config_dir must be an absolute path without '..' components".into(),
            ));
        }
        let path = root.join("memory").join(format!("{}.md", profile.as_str()));
        Ok(Self { profile, path })
    }

    /// Profile owned by this store.
    #[inline]
    pub fn profile(&self) -> &MemoryProfileId {
        &self.profile
    }

    /// Target markdown path `<config_dir>/memory/<profile>.md`.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Validates candidate memory text against char budget, NUL bytes, and secret scanning.
    pub fn validate(text: &str) -> Result<(), MemoryError> {
        if text.contains('\0') {
            return Err(MemoryError::InvalidContent(
                "memory text must not contain NUL bytes".into(),
            ));
        }
        let chars = text.chars().count();
        if chars > Self::MAX_CHARS {
            return Err(MemoryError::TooLong {
                chars,
                limit: Self::MAX_CHARS,
            });
        }
        if let Some(finding) = scan_sensitive_memory(text) {
            return Err(MemoryError::SensitiveContent(finding));
        }
        Ok(())
    }

    /// Loads the current memory snapshot under the profile lock.
    ///
    /// Returns an empty snapshot with [`MemoryRevision::EMPTY`] when the file
    /// does not yet exist.
    pub fn load(&self) -> Result<MemorySnapshot, MemoryError> {
        let _lock = self.acquire_lock()?;
        self.read_locked()
    }

    /// Atomically replaces the profile memory iff the live revision matches `expected`.
    ///
    /// Validates content before taking the lock so invalid or secret-bearing
    /// writes fail fast without touching disk.
    pub fn replace(
        &self,
        expected: MemoryRevision,
        text: &str,
    ) -> Result<MemorySnapshot, MemoryError> {
        Self::validate(text)?;
        let _lock = self.acquire_lock()?;
        let current = self.read_locked()?;
        if current.revision != expected {
            return Err(MemoryError::RevisionConflict {
                expected,
                actual: current.revision,
            });
        }
        self.atomic_write(text)?;
        self.read_locked()
    }

    /// Appends a single non-empty line to durable memory using CAS.
    pub fn append(&self, entry: &str) -> Result<MemorySnapshot, MemoryError> {
        if entry.trim().is_empty() || entry.contains(['\r', '\n']) {
            return Err(MemoryError::InvalidEntry(
                "memory entry must be a single non-empty line".into(),
            ));
        }
        let current = self.load()?;
        let mut lines: Vec<&str> = current.text.lines().collect();
        lines.push(entry);
        let next = lines.join("\n");
        self.replace(current.revision, &next)
    }

    /// Removes the line at `index` (0-based), optionally guarding against `expected` revision.
    pub fn forget(
        &self,
        expected: Option<MemoryRevision>,
        index: usize,
    ) -> Result<MemorySnapshot, MemoryError> {
        let current = self.load()?;
        if let Some(exp) = expected
            && exp != current.revision
        {
            return Err(MemoryError::RevisionConflict {
                expected: exp,
                actual: current.revision,
            });
        }
        let mut lines: Vec<&str> = current.text.lines().collect();
        if index >= lines.len() {
            return Err(MemoryError::InvalidLineIndex {
                index,
                count: lines.len(),
            });
        }
        lines.remove(index);
        let next = lines.join("\n");
        self.replace(current.revision, &next)
    }

    /// Clears the profile memory content to empty string using CAS.
    pub fn clear(&self, expected: MemoryRevision) -> Result<MemorySnapshot, MemoryError> {
        self.replace(expected, "")
    }

    /// Runs `editor` against an isolated sibling draft copy without holding the
    /// profile lock, then validates and CAS-commits any edits.
    ///
    /// On validation error or CAS conflict, preserves the draft file on disk so
    /// user edits are not lost and returns the draft path alongside the error.
    pub fn edit_with<F>(&self, editor: F) -> Result<MemorySnapshot, (MemoryError, Option<PathBuf>)>
    where
        F: FnOnce(&Path) -> io::Result<()>,
    {
        let snapshot = self.load().map_err(|e| (e, None))?;
        let draft = self
            .write_sibling_copy(&snapshot.text, "draft.md")
            .map_err(|e| (e, None))?;

        if let Err(io_err) = editor(&draft) {
            return Err((
                MemoryError::Io {
                    path: draft.clone(),
                    source: io_err,
                },
                Some(draft),
            ));
        }

        let edited = match read_bounded_file(&draft) {
            Ok(Some((text, _))) => text,
            Ok(None) => {
                return Err((
                    MemoryError::Io {
                        path: draft,
                        source: io::Error::from(io::ErrorKind::NotFound),
                    },
                    None,
                ));
            }
            Err(err) => return Err((err, Some(draft))),
        };

        if edited == snapshot.text {
            let _ = fs::remove_file(&draft);
            return Ok(snapshot);
        }

        match self.replace(snapshot.revision, &edited) {
            Ok(saved) => {
                let _ = fs::remove_file(&draft);
                Ok(saved)
            }
            Err(err) => Err((err, Some(draft))),
        }
    }

    fn lock_path(&self) -> PathBuf {
        let name = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("memory.md");
        self.path.with_file_name(format!("{name}.lock"))
    }

    fn acquire_lock(&self) -> Result<File, MemoryError> {
        let dir = self.path.parent().ok_or_else(|| {
            MemoryError::InvalidConfigDir("memory file path has no parent directory".into())
        })?;
        if let Some(root) = dir.parent() {
            reject_symlink_or_reparse(root)?;
        }
        reject_symlink_or_reparse(dir)?;
        if !dir.exists() {
            fs::create_dir_all(dir).map_err(|source| MemoryError::Io {
                path: dir.to_path_buf(),
                source,
            })?;
            restrict_dir_permissions(dir);
        }
        reject_symlink_or_reparse(dir)?;

        let lock_path = self.lock_path();
        reject_symlink_or_reparse(&lock_path)?;
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|source| MemoryError::Io {
                path: lock_path.clone(),
                source,
            })?;
        lock_file.lock().map_err(|source| MemoryError::Io {
            path: lock_path,
            source,
        })?;
        Ok(lock_file)
    }

    fn read_locked(&self) -> Result<MemorySnapshot, MemoryError> {
        reject_symlink_or_reparse(&self.path)?;
        match read_bounded_file(&self.path)? {
            Some((text, meta)) => {
                let revision = compute_revision(&self.profile, &text, &meta);
                Ok(MemorySnapshot {
                    profile: self.profile.clone(),
                    revision,
                    text,
                })
            }
            None => Ok(MemorySnapshot {
                profile: self.profile.clone(),
                revision: MemoryRevision::EMPTY,
                text: String::new(),
            }),
        }
    }

    fn write_sibling_copy(&self, text: &str, suffix: &str) -> Result<PathBuf, MemoryError> {
        let dir = self.path.parent().ok_or_else(|| {
            MemoryError::InvalidConfigDir("memory path has no parent directory".into())
        })?;
        reject_symlink_or_reparse(dir)?;
        if !dir.exists() {
            fs::create_dir_all(dir).map_err(|source| MemoryError::Io {
                path: dir.to_path_buf(),
                source,
            })?;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = dir.join(format!(
            ".{}.{}.{}.{}.{suffix}",
            self.profile.as_str(),
            std::process::id(),
            seq,
            nanos
        ));
        reject_symlink_or_reparse(&tmp_path)?;

        let write_res = (|| -> Result<(), MemoryError> {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts.open(&tmp_path).map_err(|source| MemoryError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            file.write_all(text.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|source| MemoryError::Io {
                    path: tmp_path.clone(),
                    source,
                })?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        Ok(tmp_path)
    }

    fn atomic_write(&self, text: &str) -> Result<(), MemoryError> {
        let tmp_path = self.write_sibling_copy(text, "tmp")?;
        if let Err(err) = reject_symlink_or_reparse(&self.path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
        if let Err(source) = fs::rename(&tmp_path, &self.path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(MemoryError::Io {
                path: self.path.clone(),
                source,
            });
        }
        Ok(())
    }
}

fn read_bounded_file(path: &Path) -> Result<Option<(String, Metadata)>, MemoryError> {
    reject_symlink_or_reparse(path)?;
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(MemoryError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let meta = file.metadata().map_err(|source| MemoryError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let max_bytes = (MAX_MEMORY_CHARS * 4 + 1) as u64;
    let mut raw = Vec::new();
    file.take(max_bytes)
        .read_to_end(&mut raw)
        .map_err(|source| MemoryError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let text = String::from_utf8(raw)
        .map_err(|e| MemoryError::InvalidContent(format!("memory file is not valid UTF-8: {e}")))?;
    MemoryStore::validate(&text)?;
    Ok(Some((text, meta)))
}

fn compute_revision(profile: &MemoryProfileId, text: &str, meta: &Metadata) -> MemoryRevision {
    let mut buf = Vec::with_capacity(64 + text.len());
    buf.extend_from_slice(b"skystrike-mem-rev-v1\0");
    buf.extend_from_slice(profile.as_str().as_bytes());
    buf.push(0);
    buf.extend_from_slice(&meta.len().to_le_bytes());
    if let Ok(modified) = meta.modified()
        && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
    {
        buf.extend_from_slice(&dur.as_nanos().to_le_bytes());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        buf.extend_from_slice(&meta.ino().to_le_bytes());
    }
    buf.push(0);
    buf.extend_from_slice(text.as_bytes());

    let digest = sha256(&buf);
    let rev = u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    // Guarantee an existing file never collides with MemoryRevision::EMPTY (0).
    MemoryRevision(if rev == 0 { 1 } else { rev })
}

fn reject_symlink_or_reparse(path: &Path) -> Result<(), MemoryError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || metadata_is_reparse_point(&meta) {
                return Err(MemoryError::SymlinkRejected(path.to_path_buf()));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(MemoryError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

#[cfg(windows)]
fn metadata_is_reparse_point(meta: &Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn metadata_is_reparse_point(_meta: &Metadata) -> bool {
    false
}

#[cfg(unix)]
fn restrict_dir_permissions(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
}

#[cfg(not(unix))]
fn restrict_dir_permissions(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_config_dir(tag: &str) -> PathBuf {
        static DIR_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_memory_store_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn profile_id_validation_rejects_traversal_and_secrets() {
        assert!(MemoryProfileId::parse("default").is_ok());
        assert!(MemoryProfileId::parse("work_profile-01").is_ok());
        assert!(MemoryProfileId::parse("").is_err());
        assert!(MemoryProfileId::parse("../escape").is_err());
        assert!(MemoryProfileId::parse("a/b").is_err());
        assert!(MemoryProfileId::parse("a\\b").is_err());
        assert!(MemoryProfileId::parse("a".repeat(49).as_str()).is_err());
        assert!(MemoryProfileId::parse("AKIAIOSFODNN7EXAMPLE").is_err());
    }

    #[test]
    fn synthetic_secret_corpus_is_100_percent_blocked() {
        let secrets = [
            // AWS keys & assignments
            (
                "aws_akia",
                concat!("My deploy key is AKIA", "IOSFODNN7EXAMPLE for S3"),
            ),
            ("aws_asia", concat!("Temp ASIA", "Q3EG7EXAMPLE1234 token")),
            (
                "aws_secret",
                concat!(
                    "aws_secret_access_key = wJalrXUtnFEMI/",
                    "K7MDENG/bPxRfiCYEXAMPLEKEY"
                ),
            ),
            // OpenAI keys
            (
                "openai_proj",
                concat!(
                    "Use sk-",
                    "proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789 for completion"
                ),
            ),
            (
                "openai_legacy",
                concat!("sk-", "1234567890abcdef1234567890abcdef"),
            ),
            // Anthropic keys
            (
                "anthropic",
                concat!("sk-", "ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-AA"),
            ),
            // GitHub tokens
            (
                "github_pat_classic",
                concat!("ghp", "_1234567890abcdefGHIJ1234567890abcdef"),
            ),
            (
                "github_oauth",
                concat!("gho", "_1234567890abcdefGHIJ1234567890abcdef"),
            ),
            (
                "github_fine",
                concat!("github_", "pat_11AAABBBCCC0123456789_xyzABCdefGHIjklMNOpqr"),
            ),
            // JWT
            (
                "jwt_full",
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            ),
            // PEM private keys
            (
                "pem_rsa",
                concat!(
                    "-----BEGIN RSA ",
                    "PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA ",
                    "PRIVATE KEY-----"
                ),
            ),
            (
                "pem_openssh",
                concat!(
                    "-----BEGIN OPENSSH ",
                    "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH ",
                    "PRIVATE KEY-----"
                ),
            ),
            // Password & secret assignments
            ("password_eq", "password=CorrectHorseBatteryStaple"),
            ("password_colon", "db_password: supersecretvalue"),
            ("api_key_assign", "api_key: my-custom-token-value"),
            ("client_secret", "client_secret = 'very-secret-client'"),
            // Bearer / Basic / URL credentials
            ("bearer", "Authorization: Bearer myOpaqueToken99887766"),
            ("url_cred", "https://admin:hunter2@internal.example.com/api"),
            // Other providers
            ("stripe", concat!("sk_", "live_51H1234567890abcdefABCDEF")),
            (
                "slack",
                concat!("xox", "b-123456789012-123456789012-abcdefghijklmnop"),
            ),
            (
                "google",
                concat!("AIza", "SyD-1234567890abcdefghijklmnopqrstuvwxyz"),
            ),
            ("hf", concat!("hf_", "AbCdEfGhIjKlMnOpQrStUvWxYz")),
            // High-entropy opaque secrets without known prefix
            (
                "entropy_mixed",
                "service credential aB3xK9mPq2vR7wZ4nT8cY6jL1fH5gD0q",
            ),
            (
                "entropy_hex",
                "signing digest 4f9c2a8b1e7d6305f8a1c4e9b2d0736a9c5e1b8f",
            ),
        ];

        for (label, sample) in secrets {
            assert!(
                contains_sensitive_memory(sample),
                "expected sensitive scanner to block '{label}': {sample}"
            );
        }
    }

    #[test]
    fn benign_notes_and_env_references_are_not_false_positives() {
        let benign = [
            "Prefer dark mode and concise responses.",
            "Primary workspace is C:\\Dev\\StrikeSuite\\repos\\SkyStrike.",
            "Linux mirror lives at /usr/local/share/skystrike/config.",
            "Read OPENAI_API_KEY and HF_TOKEN from the OS vault.",
            "Always run cargo clippy --workspace --all-targets -- -D warnings.",
            "Docs URL: https://docs.rs/serde/latest/serde/",
            "Correlation UUID: 550e8400-e29b-41d4-a716-446655440000",
            "password: \"\"",
            "token: ''",
            "AKIA_ENV_NAME_ONLY",
        ];

        for sample in benign {
            assert!(
                scan_sensitive_memory(sample).is_none(),
                "unexpected false positive on benign text: {sample:?} -> {:?}",
                scan_sensitive_memory(sample)
            );
        }
    }

    #[test]
    fn memory_store_enforces_cap_cas_atomic_write_and_profile_isolation() {
        let root = temp_config_dir("cas");
        let work = MemoryStore::new(&root, MemoryProfileId::parse("work").unwrap()).unwrap();
        let personal =
            MemoryStore::new(&root, MemoryProfileId::parse("personal").unwrap()).unwrap();

        let initial = work.load().unwrap();
        assert_eq!(initial.revision, MemoryRevision::EMPTY);
        assert!(initial.text.is_empty());

        // Exact 1,500-char Unicode boundary succeeds; 1,501 fails cleanly.
        let exact_1500 = "界".repeat(MAX_MEMORY_CHARS);
        let saved = work.replace(initial.revision, &exact_1500).unwrap();
        assert_ne!(saved.revision, MemoryRevision::EMPTY);
        assert_eq!(saved.text, exact_1500);

        let too_long = format!("{exact_1500}x");
        assert!(matches!(
            work.replace(saved.revision, &too_long),
            Err(MemoryError::TooLong {
                chars: 1501,
                limit: 1500
            })
        ));

        // Stale CAS revision is rejected without mutating stored content.
        assert!(matches!(
            work.replace(initial.revision, "stale write"),
            Err(MemoryError::RevisionConflict { .. })
        ));
        assert_eq!(work.load().unwrap().text, exact_1500);

        // Fresh CAS revision succeeds and isolates from `personal` profile.
        let updated = work.replace(saved.revision, "Use concise Rust.").unwrap();
        assert_eq!(updated.text, "Use concise Rust.");
        assert!(personal.load().unwrap().text.is_empty());

        // Append & forget round-trip.
        let appended = work.append("Prefer Windows DXGI capture.").unwrap();
        assert_eq!(
            appended.text,
            "Use concise Rust.\nPrefer Windows DXGI capture."
        );
        let forgotten = work.forget(Some(appended.revision), 0).unwrap();
        assert_eq!(forgotten.text, "Prefer Windows DXGI capture.");

        // Secret text is rejected before touching disk; existing file remains intact.
        assert!(matches!(
            work.replace(forgotten.revision, "AKIAIOSFODNN7EXAMPLE"),
            Err(MemoryError::SensitiveContent(_))
        ));
        assert_eq!(work.load().unwrap().text, "Prefer Windows DXGI capture.");

        // Debug representation never leaks memory text.
        let dbg = format!("{forgotten:?}");
        assert!(!dbg.contains("DXGI"));

        // Relative config dir rejected.
        assert!(matches!(
            MemoryStore::new("relative/dir", MemoryProfileId::default()),
            Err(MemoryError::InvalidConfigDir(_))
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn edit_with_preserves_draft_on_cas_conflict() {
        let root = temp_config_dir("edit_conflict");
        let store = MemoryStore::new(&root, MemoryProfileId::default()).unwrap();
        let first = store.replace(MemoryRevision::EMPTY, "line one").unwrap();

        let err = store
            .edit_with(|draft_path| {
                // Simulate concurrent external save while editor is open.
                store
                    .replace(first.revision, "concurrent update")
                    .expect("concurrent update succeeds");
                fs::write(draft_path, "local editor change")
            })
            .expect_err("CAS conflict must fail");

        assert!(matches!(err.0, MemoryError::RevisionConflict { .. }));
        let draft_path = err.1.expect("draft path must be preserved on conflict");
        assert_eq!(
            fs::read_to_string(&draft_path).unwrap(),
            "local editor change"
        );
        assert_eq!(store.load().unwrap().text, "concurrent update");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sensitive_categories_clear_nul_and_strike_error_mapping() {
        use crate::authority::StrikeErrorCode;
        use crate::ledger::json_codec::{from_json_str, to_canonical_json_string};

        assert_eq!(
            scan_sensitive_memory("AKIAIOSFODNN7EXAMPLE").map(|f| f.category),
            Some(SensitiveCategory::AwsKey)
        );
        assert_eq!(
            scan_sensitive_memory("sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789")
                .map(|f| f.category),
            Some(SensitiveCategory::AnthropicKey)
        );
        assert_eq!(
            scan_sensitive_memory("sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789")
                .map(|f| f.category),
            Some(SensitiveCategory::OpenAiKey)
        );
        assert_eq!(
            scan_sensitive_memory("ghp_1234567890abcdefGHIJ1234567890abcdef").map(|f| f.category),
            Some(SensitiveCategory::GitHubToken)
        );
        assert_eq!(
            scan_sensitive_memory(
                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV"
            )
            .map(|f| f.category),
            Some(SensitiveCategory::JwtToken)
        );
        assert_eq!(
            scan_sensitive_memory("-----BEGIN EC PRIVATE KEY-----").map(|f| f.category),
            Some(SensitiveCategory::PemPrivateKey)
        );
        assert_eq!(
            scan_sensitive_memory("password=hunter2").map(|f| f.category),
            Some(SensitiveCategory::PasswordOrSecretAssignment)
        );

        // NUL byte rejected and mapped cleanly into StrikeError.
        let nul_err = MemoryStore::validate("ok\0bad").unwrap_err();
        let strike_err: StrikeError = nul_err.into();
        assert_eq!(strike_err.code(), StrikeErrorCode::ValidationFailed);

        // MemoryConfig skips snapshot on serialization.
        let cfg = MemoryConfig {
            enabled: true,
            profile: MemoryProfileId::parse("ops").unwrap(),
            snapshot: Some(MemorySnapshot {
                profile: MemoryProfileId::parse("ops").unwrap(),
                revision: MemoryRevision(9),
                text: "never serialize me".into(),
            }),
        };
        let encoded = to_canonical_json_string(&cfg).unwrap();
        assert!(!encoded.contains("never serialize me"));
        let decoded: MemoryConfig = from_json_str(&encoded).unwrap();
        assert!(decoded.enabled);
        assert_eq!(decoded.profile.as_str(), "ops");
        assert!(decoded.snapshot.is_none());

        // Clear + forget bounds checks.
        let root = temp_config_dir("clear_bounds");
        let store = MemoryStore::new(&root, MemoryProfileId::default()).unwrap();
        let saved = store.replace(MemoryRevision::EMPTY, "alpha\nbeta").unwrap();
        assert!(matches!(
            store.forget(Some(saved.revision), 5),
            Err(MemoryError::InvalidLineIndex { index: 5, count: 2 })
        ));
        let cleared = store.clear(saved.revision).unwrap();
        assert!(cleared.text.is_empty());
        let _ = fs::remove_dir_all(&root);
    }
}
