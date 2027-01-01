//! Dynamic, zero-hardcoding Windows installed application fuzzy index.
//!
//! Discovers installed applications at runtime using standard Windows OS sources
//! (Start Menu `.lnk` shortcuts, Registry `App Paths`, and generic Windows inbox tools)
//! and resolves natural spoken queries (e.g., `"google"`, `"blender"`, `"vs code"`,
//! `"poe"`, `"blendr"`) to concrete launch targets without any machine-specific paths.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

/// Priority tier for per-user Start Menu `.lnk` shortcuts (`%APPDATA%`).
pub const PRIORITY_START_MENU_USER: u8 = 31;
/// Priority tier for all-users Start Menu `.lnk` shortcuts (`%ProgramData%`).
pub const PRIORITY_START_MENU: u8 = 30;
/// Priority tier for Windows Registry `App Paths` executables.
pub const PRIORITY_APP_PATHS: u8 = 20;
/// Priority tier for standard Windows inbox tools and URIs.
pub const PRIORITY_INBOX: u8 = 10;

/// Minimum fuzzy confidence score required to return a resolved launch target.
pub const MIN_CONFIDENCE_SCORE: u16 = 450;

/// Maximum folder nesting depth scanned inside Start Menu `Programs` directories.
const MAX_START_MENU_DEPTH: usize = 4;

/// Maximum filesystem entries inspected during a single Start Menu scan pass.
const MAX_START_MENU_ENTRIES: usize = 2048;

/// Maximum number of `App Paths` registry subkeys inspected per hive.
#[cfg(windows)]
const MAX_APP_PATHS_KEYS: u32 = 2048;

/// Maximum query length accepted by [`AppIndex::resolve`].
const MAX_QUERY_CHARS: usize = 128;

/// Minimum interval between automatic background rescans on cache miss.
const RESCAN_COOLDOWN: Duration = Duration::from_secs(30);

/// Generic spoken suffixes stripped as a secondary query form when something precedes them.
const TRAILING_FILLER_SUFFIXES: &[&str] = &[" app", " application", " browser", " program"];

/// Small stopwords that should not match as standalone non-leading tokens.
const STOPWORDS: &[&str] = &["of", "the", "and", "for", "in", "to", "a", "an", "on", "by"];

/// An indexed application discovered from Start Menu shortcuts, Registry `App Paths`,
/// or standard Windows inbox utilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedApp {
    pub display_name: String,
    pub norm_name: String,
    pub tokens: Vec<String>,
    pub launch_target: String,
    pub exe_stem: Option<String>,
    pub source_priority: u8,
}

impl IndexedApp {
    /// Builds an [`IndexedApp`] with normalized name and tokenized words derived from
    /// `display_name`.
    #[must_use]
    pub fn new(
        display_name: impl Into<String>,
        launch_target: impl Into<String>,
        exe_stem: Option<String>,
        source_priority: u8,
    ) -> Self {
        let display_name = display_name.into();
        let norm_name = normalize_name(&display_name);
        let tokens = tokenize(&norm_name);
        let exe_stem = exe_stem.and_then(|s| {
            let trimmed = s.trim().to_ascii_lowercase();
            let stripped = trimmed.strip_suffix(".exe").unwrap_or(&trimmed).trim();
            (!stripped.is_empty()).then(|| stripped.to_owned())
        });
        Self {
            display_name,
            norm_name,
            tokens,
            launch_target: launch_target.into(),
            exe_stem,
            source_priority,
        }
    }
}

/// Resolution result returned by [`AppIndex::resolve`] and [`resolve_launch_target`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLaunch {
    pub launch_target: String,
    pub display_name: String,
    pub exe_stem: Option<String>,
}

/// Pure, deterministically testable fuzzy application index.
#[derive(Debug, Clone, Default)]
pub struct AppIndex {
    entries: Vec<IndexedApp>,
    lnk_stem_resolved: Vec<bool>,
}

impl AppIndex {
    /// Constructs an [`AppIndex`] from a list of discovered [`IndexedApp`] entries,
    /// ensuring normalized names/tokens are populated and deduplicating identical
    /// launch targets in favor of higher `source_priority`.
    #[must_use]
    pub fn from_entries(entries: Vec<IndexedApp>) -> Self {
        let mut normalized: Vec<IndexedApp> = entries
            .into_iter()
            .filter_map(|mut entry| {
                if entry.norm_name.is_empty() {
                    entry.norm_name = normalize_name(&entry.display_name);
                }
                if entry.tokens.is_empty() && !entry.norm_name.is_empty() {
                    entry.tokens = tokenize(&entry.norm_name);
                }
                if entry.exe_stem.is_some() {
                    entry.exe_stem = entry.exe_stem.and_then(|s| {
                        let lower = s.trim().to_ascii_lowercase();
                        let stripped = lower.strip_suffix(".exe").unwrap_or(&lower).trim();
                        (!stripped.is_empty()).then(|| stripped.to_owned())
                    });
                }
                if (entry.norm_name.is_empty() && entry.exe_stem.is_none())
                    || entry.launch_target.trim().is_empty()
                {
                    return None;
                }
                Some(entry)
            })
            .collect();

        // Sort higher priority first so deduplication preserves the highest-priority entry
        // for any identical launch target.
        normalized.sort_by(|a, b| {
            b.source_priority
                .cmp(&a.source_priority)
                .then_with(|| a.norm_name.cmp(&b.norm_name))
                .then_with(|| a.launch_target.cmp(&b.launch_target))
        });

        let mut seen_targets = HashSet::with_capacity(normalized.len());
        let mut deduped = Vec::with_capacity(normalized.len());
        for entry in normalized {
            let key = entry.launch_target.to_ascii_lowercase();
            if seen_targets.insert(key) {
                deduped.push(entry);
            }
        }

        let lnk_stem_resolved = vec![false; deduped.len()];
        Self {
            entries: deduped,
            lnk_stem_resolved,
        }
    }

    /// Returns all indexed application entries.
    #[must_use]
    pub fn entries(&self) -> &[IndexedApp] {
        &self.entries
    }

    /// Resolves a user/spoken query to the best matching installed application, or `None`
    /// if the query is invalid or no candidate meets [`MIN_CONFIDENCE_SCORE`].
    #[must_use]
    pub fn resolve(&self, query: &str) -> Option<ResolvedLaunch> {
        self.resolve_entry_index(query).map(|idx| {
            let app = &self.entries[idx];
            ResolvedLaunch {
                launch_target: app.launch_target.clone(),
                display_name: app.display_name.clone(),
                exe_stem: app.exe_stem.clone(),
            }
        })
    }

    fn ranked_entries(&self, query: &str) -> Option<[(u16, usize); 2]> {
        let variants = build_query_variants(query)?;
        let mut top = [(0, usize::MAX); 2];
        for (idx, candidate) in self.entries.iter().enumerate() {
            let mut score = 0;
            for (name, tokens, penalty) in &variants {
                score =
                    score.max(score_candidate(name, tokens, candidate).saturating_sub(*penalty));
                // Spoken publisher names can be absent from a Windows inbox entry.
                // Never throw away arbitrary qualifiers or fuzzy-match a shell.
                if candidate.source_priority == PRIORITY_INBOX
                    && matches!(
                        candidate.exe_stem.as_deref(),
                        Some("mspaint" | "notepad" | "calc" | "explorer" | "taskmgr")
                    )
                    && let Some(rest) = [
                        "microsoft windows ",
                        "microsoft ",
                        "windows ",
                        "ms ",
                        "m s ",
                        "micro soft ",
                    ]
                    .into_iter()
                    .find_map(|p| name.strip_prefix(p))
                    && !rest.is_empty()
                {
                    let exact = rest == candidate.norm_name
                        || rest.replace(' ', "") == candidate.norm_name.replace(' ', "");
                    if exact {
                        score = score.max(990);
                    } else if !rest.contains(' ')
                        && score_word_typo(
                            &rest.chars().collect::<Vec<_>>(),
                            &candidate.norm_name,
                            true,
                        )
                        .is_some()
                    {
                        score = score.max(625);
                    }
                }
            }
            if score < MIN_CONFIDENCE_SCORE {
                continue;
            }
            let better = |(previous, i)| {
                i == usize::MAX || is_better_match(score, candidate, previous, &self.entries[i])
            };
            if better(top[0]) {
                top[1] = top[0];
                top[0] = (score, idx);
            } else if better(top[1]) {
                top[1] = (score, idx);
            }
        }
        (top[0].0 > 0).then_some(top)
    }

    fn resolve_entry_index(&self, query: &str) -> Option<usize> {
        self.ranked_entries(query).map(|pair| pair[0].1)
    }

    // An approximate result is not a license to pick among similar installed apps.
    #[cfg(any(windows, test))]
    fn choice(&self, query: &str) -> Option<(String, String)> {
        let [(score, a), (second, b)] = self.ranked_entries(query)?;
        if second == 0 || score >= 960 || score - second > 25 {
            return None;
        }
        let a = &self.entries[a];
        let b = &self.entries[b];
        if a.norm_name == b.norm_name || (a.exe_stem.is_some() && a.exe_stem == b.exe_stem) {
            return None;
        }
        let variant = |entry: &IndexedApp| {
            entry.tokens.last().is_some_and(|s| {
                matches!(
                    s.as_str(),
                    "launcher" | "canary" | "beta" | "nightly" | "updater" | "uninstaller"
                )
            })
        };
        if !variant(a) && variant(b) {
            return None;
        }
        Some((a.display_name.clone(), b.display_name.clone()))
    }

    fn resolve_with_lnk_state(&self, query: &str) -> Option<(ResolvedLaunch, bool)> {
        let idx = self.resolve_entry_index(query)?;
        let app = &self.entries[idx];
        let needs_lnk_extract = app.exe_stem.is_none()
            && !self.lnk_stem_resolved.get(idx).copied().unwrap_or(false)
            && is_lnk_path(&app.launch_target);
        Some((
            ResolvedLaunch {
                launch_target: app.launch_target.clone(),
                display_name: app.display_name.clone(),
                exe_stem: app.exe_stem.clone(),
            },
            needs_lnk_extract,
        ))
    }

    fn cache_lnk_exe_stem(&mut self, launch_target: &str, exe_stem: Option<String>) {
        let normalized = exe_stem.and_then(|s| {
            let lower = s.trim().to_ascii_lowercase();
            let stripped = lower.strip_suffix(".exe").unwrap_or(&lower).trim();
            (!stripped.is_empty()).then(|| stripped.to_owned())
        });
        if let Some(idx) = self
            .entries
            .iter()
            .position(|entry| entry.launch_target.eq_ignore_ascii_case(launch_target))
        {
            if let Some(slot) = self.lnk_stem_resolved.get_mut(idx) {
                *slot = true;
            }
            if let Some(stem) = normalized {
                self.entries[idx].exe_stem = Some(stem);
            }
        }
    }
}

/// Breaks ties by:
/// 1. Higher confidence score
/// 2. Shorter normalized name (e.g. `"Google Chrome"` over `"Google Chrome Canary"`,
///    `"Blender 4.3"` over `"Blender Launcher"`)
/// 3. Higher `source_priority` (Start Menu `.lnk` > App Paths > inbox)
/// 4. Deterministic lexicographical tie-breaker
fn is_better_match(score_a: u16, a: &IndexedApp, score_b: u16, b: &IndexedApp) -> bool {
    if score_a != score_b {
        return score_a > score_b;
    }
    let len_a = a.norm_name.chars().count();
    let len_b = b.norm_name.chars().count();
    if len_a != len_b {
        return len_a < len_b;
    }
    if a.source_priority != b.source_priority {
        return a.source_priority > b.source_priority;
    }
    if a.norm_name != b.norm_name {
        return a.norm_name < b.norm_name;
    }
    a.launch_target < b.launch_target
}

/// Normalizes an application display name or query string to lowercase whitespace-separated tokens,
/// preserving version dots between digits (e.g. `"Blender 4.3"` -> `"blender 4.3"`) and `+`/`#`.
#[must_use]
pub fn normalize_name(raw: &str) -> String {
    let chars: Vec<char> = raw.trim().to_lowercase().chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;

    for (idx, &ch) in chars.iter().enumerate() {
        let keep_char = ch.is_alphanumeric()
            || matches!(ch, '+' | '#')
            || (ch == '.'
                && idx > 0
                && idx + 1 < chars.len()
                && chars[idx - 1].is_ascii_digit()
                && chars[idx + 1].is_ascii_digit());
        if keep_char {
            out.push(ch);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }

    out.trim().to_owned()
}

/// Splits a normalized string into non-empty whitespace-delimited tokens.
#[must_use]
pub fn tokenize(norm: &str) -> Vec<String> {
    norm.split_whitespace().map(str::to_owned).collect()
}

/// Validates and normalizes a raw query into `(norm_query, tokens, penalty)` variants.
/// Returns `None` for empty, overly long, or dangerous queries.
fn build_query_variants(raw: &str) -> Option<Vec<(String, Vec<String>, u16)>> {
    let trimmed = raw.trim().trim_matches('"').trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_QUERY_CHARS {
        return None;
    }

    const FORBIDDEN: &[char] = &['&', '|', ';', '<', '>', '`', '$', '\r', '\n', '\0'];
    if trimmed
        .chars()
        .any(|c| c.is_control() || FORBIDDEN.contains(&c))
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return None;
    }

    // Strip a trailing `.exe` suffix before normalizing if present (e.g. `"chrome.exe"` -> `"chrome"`).
    let lower_trimmed = trimmed.to_lowercase();
    let without_exe = lower_trimmed
        .strip_suffix(".exe")
        .filter(|prefix| !prefix.trim().is_empty())
        .unwrap_or(&lower_trimmed);

    let primary_norm = normalize_name(without_exe);
    if primary_norm.is_empty() {
        return None;
    }
    let primary_tokens = tokenize(&primary_norm);
    if primary_tokens.is_empty() {
        return None;
    }

    let mut variants = vec![(primary_norm.clone(), primary_tokens, 0u16)];

    for suffix in TRAILING_FILLER_SUFFIXES {
        if let Some(stripped) = primary_norm.strip_suffix(suffix) {
            let stripped = stripped.trim();
            if !stripped.is_empty() && stripped != primary_norm {
                let tokens = tokenize(stripped);
                if !tokens.is_empty() {
                    // Slight 1-point tie-break penalty so an app literally named
                    // "... App" still beats the stripped fallback on exact match.
                    variants.push((stripped.to_owned(), tokens, 1));
                }
            }
        }
    }

    Some(variants)
}

/// Scores how well `(q_norm, q_tokens)` matches `candidate` across Tiers 1..=4.
fn score_candidate(q_norm: &str, q_tokens: &[String], candidate: &IndexedApp) -> u16 {
    let mut best = 0u16;

    // ---- Tier 1: Exact norm_name or exact exe_stem match (score 1000) ----
    if candidate.norm_name == q_norm {
        return 1000;
    }
    if candidate.exe_stem.as_deref() == Some(q_norm) {
        return 1000;
    }

    let q_compact: String = q_norm.chars().filter(|c| !c.is_whitespace()).collect();
    let c_compact: String = candidate
        .norm_name
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if !q_compact.is_empty()
        && (c_compact == q_compact || candidate.exe_stem.as_deref() == Some(q_compact.as_str()))
    {
        return 960;
    }

    let q_char_len = q_compact.chars().count();
    if q_char_len < 2 {
        // Single-character queries only match via exact Tier 1.
        return 0;
    }

    let c_tokens = &candidate.tokens;
    if c_tokens.is_empty() {
        return best;
    }

    // ---- Tier 2: Exact word-prefix or multi-word prefix match (score 800..=900) ----
    if q_tokens.len() <= c_tokens.len()
        && q_tokens
            .iter()
            .zip(c_tokens.iter())
            .all(|(qt, ct)| qt == ct)
    {
        // Multi-word exact leading prefix (e.g. "visual studio" -> "visual studio code")
        // or single-word exact first token (e.g. "google" -> "google chrome", "blender" -> "blender 4.3").
        let score = if q_tokens.len() >= 2 { 900 } else { 880 };
        best = best.max(score);
    }

    // Single-token query matching a prefix of the first token or exe_stem (len >= 3).
    if q_tokens.len() == 1 && q_char_len >= 3 {
        let qt = &q_tokens[0];
        if c_tokens[0].starts_with(qt.as_str()) {
            let ratio = scaled_ratio(qt.chars().count(), c_tokens[0].chars().count(), 45);
            best = best.max(810 + ratio);
        }
        if let Some(stem) = candidate.exe_stem.as_deref()
            && stem.starts_with(qt.as_str())
        {
            let ratio = scaled_ratio(qt.chars().count(), stem.chars().count(), 45);
            best = best.max(810 + ratio);
        }

        // Exact whole-token match on a non-leading token (e.g. "chrome" -> "google chrome",
        // "code" -> "visual studio code", "word" -> "microsoft word").
        if !is_stopword(qt) && (qt.chars().count() >= 3 || c_tokens.len() == 2) {
            let last_non_numeric_idx = c_tokens
                .iter()
                .rposition(|t| !is_version_or_numeric_token(t));
            for (idx, ct) in c_tokens.iter().enumerate().skip(1) {
                if ct == qt {
                    let score = if Some(idx) == last_non_numeric_idx {
                        840
                    } else {
                        810
                    };
                    best = best.max(score);
                }
            }
        }
    }

    if best >= 800 {
        return best;
    }

    // ---- Tier 3: Ordered token-prefix, acronym, and acronym+word matches (score 650..=780) ----
    if let Some(seq_score) = score_ordered_token_match(q_tokens, c_tokens) {
        best = best.max(seq_score);
    }

    if q_tokens.len() == 1 {
        let qt = &q_tokens[0];
        if let Some(acr_score) = score_acronym_match(qt, c_tokens) {
            best = best.max(acr_score);
        }
        if let Some(hybrid_score) = score_compacted_acronym_word(qt, c_tokens) {
            best = best.max(hybrid_score);
        }
    }

    if best >= 650 {
        return best;
    }

    // ---- Tier 4: Substring / non-leading prefix / typo-tolerant match (score 450..=620) ----
    if q_tokens.len() == 1 {
        let qt = &q_tokens[0];
        let qt_len = qt.chars().count();

        // Non-leading token prefix match (e.g. "chr" -> "google chrome").
        if qt_len >= 3 && !is_stopword(qt) {
            for ct in c_tokens.iter().skip(1) {
                if ct.starts_with(qt.as_str()) {
                    let bonus = scaled_ratio(qt_len, ct.chars().count(), 60);
                    best = best.max(550 + bonus);
                }
            }
        }

        // Substring match inside a token, norm_name, or exe_stem (requires >= 4 chars
        // and meaningful token coverage to prevent spurious hits).
        if qt_len >= 4 {
            for (idx, ct) in c_tokens.iter().enumerate() {
                if ct.contains(qt.as_str()) {
                    let ct_len = ct.chars().count();
                    if qt_len * 100 >= ct_len * 45 {
                        let base = if idx == 0 { 540 } else { 515 };
                        let bonus = scaled_ratio(qt_len, ct_len, 60);
                        best = best.max(base + bonus);
                    }
                }
            }
            if let Some(stem) = candidate.exe_stem.as_deref()
                && stem.contains(qt.as_str())
            {
                let stem_len = stem.chars().count();
                if qt_len * 100 >= stem_len * 45 {
                    let bonus = scaled_ratio(qt_len, stem_len, 60);
                    best = best.max(530 + bonus);
                }
            }
        }

        // Typo-tolerant match (Damerau-Levenshtein <= 1 for words >= 4 chars,
        // <= 2 for words >= 7 chars).
        if qt_len >= 4 {
            let qt_chars: Vec<char> = qt.chars().collect();
            for (idx, ct) in c_tokens.iter().enumerate() {
                if let Some(typo_score) = score_word_typo(&qt_chars, ct, idx == 0) {
                    best = best.max(typo_score);
                }
            }
            if let Some(stem) = candidate.exe_stem.as_deref()
                && let Some(typo_score) = score_word_typo(&qt_chars, stem, true)
            {
                best = best.max(typo_score);
            }
            if c_tokens.len() >= 2
                && qt_len >= 7
                && let Some(typo_score) = score_word_typo(&qt_chars, &c_compact, true)
            {
                best = best.max(typo_score.saturating_sub(15));
            }
        }
    } else {
        // Multi-token typo-tolerant match: every query token must match a distinct
        // candidate token in order via exact, prefix (len >= 3), or typo tolerance.
        if let Some(multi_typo) = score_multi_token_typo(q_tokens, c_tokens) {
            best = best.max(multi_typo);
        }
    }

    best
}

/// Scores ordered token-prefix and acronym+token sequences in Tier 3 (`650..=780`).
///
/// Handles:
/// - `"file exp"` -> `["file", "explorer"]` (ordered token prefixes)
/// - `"vs code"` -> `["visual", "studio", "code"]` (`"vs"` matches initials of `["visual", "studio"]`, `"code"` matches `"code"`)
/// - `"poe 2"` -> `["path", "of", "exile", "2"]` (`"poe"` matches initials of `["path", "of", "exile"]`, `"2"` matches `"2"`)
/// - `"path exile"` -> `["path", "of", "exile", "2"]` (in-order subsequence skipping `"of"`)
fn score_ordered_token_match(q_tokens: &[String], c_tokens: &[String]) -> Option<u16> {
    if q_tokens.len() < 2 || c_tokens.is_empty() {
        return None;
    }

    let total_q_chars: usize = q_tokens.iter().map(|t| t.chars().count()).sum();
    if total_q_chars < 3 {
        return None;
    }

    #[derive(Clone, Copy)]
    struct MatchStats {
        exact_tokens: u16,
        prefix_tokens: u16,
        acronym_groups: u16,
        skipped_tokens: u16,
        consumed_end: usize,
    }

    fn search(
        qi: usize,
        ci: usize,
        q_tokens: &[String],
        c_tokens: &[String],
        stats: MatchStats,
        best: &mut Option<u16>,
    ) {
        if qi == q_tokens.len() {
            let trailing_unmatched = c_tokens.len().saturating_sub(stats.consumed_end) as u16;
            let raw: i32 = 775
                - (stats.prefix_tokens as i32) * 12
                - (stats.acronym_groups as i32) * 5
                - (stats.skipped_tokens as i32) * 20
                - (trailing_unmatched as i32) * 8;
            let clamped = raw.clamp(650, 780) as u16;
            if best.is_none_or(|prev| clamped > prev) {
                *best = Some(clamped);
            }
            return;
        }
        if ci >= c_tokens.len() {
            return;
        }

        let qt = &q_tokens[qi];
        let qt_chars: Vec<char> = qt.chars().collect();

        for start in ci..c_tokens.len() {
            let skip_cost = (start - ci) as u16;
            let ct = &c_tokens[start];

            // Option 1: Single candidate token exact or prefix match.
            if ct == qt {
                search(
                    qi + 1,
                    start + 1,
                    q_tokens,
                    c_tokens,
                    MatchStats {
                        exact_tokens: stats.exact_tokens + 1,
                        skipped_tokens: stats.skipped_tokens + skip_cost,
                        consumed_end: start + 1,
                        ..stats
                    },
                    best,
                );
            } else if qt_chars.len() >= 2 && ct.starts_with(qt.as_str()) {
                search(
                    qi + 1,
                    start + 1,
                    q_tokens,
                    c_tokens,
                    MatchStats {
                        prefix_tokens: stats.prefix_tokens + 1,
                        skipped_tokens: stats.skipped_tokens + skip_cost,
                        consumed_end: start + 1,
                        ..stats
                    },
                    best,
                );
            }

            // Option 2: Query token matches initials of `k >= 2` consecutive candidate tokens
            // (e.g. `"vs"` matching `["visual", "studio"]`, `"poe"` matching `["path", "of", "exile"]`).
            let k = qt_chars.len();
            if k >= 2 && start + k <= c_tokens.len() {
                let matches_initials = qt_chars.iter().enumerate().all(|(offset, &ch)| {
                    c_tokens[start + offset]
                        .chars()
                        .next()
                        .is_some_and(|c0| c0 == ch)
                });
                if matches_initials {
                    search(
                        qi + 1,
                        start + k,
                        q_tokens,
                        c_tokens,
                        MatchStats {
                            acronym_groups: stats.acronym_groups + 1,
                            skipped_tokens: stats.skipped_tokens + skip_cost,
                            consumed_end: start + k,
                            ..stats
                        },
                        best,
                    );
                }
            }
        }
    }

    let mut best = None;
    search(
        0,
        0,
        q_tokens,
        c_tokens,
        MatchStats {
            exact_tokens: 0,
            prefix_tokens: 0,
            acronym_groups: 0,
            skipped_tokens: 0,
            consumed_end: 0,
        },
        &mut best,
    );
    best
}

/// Scores a pure single-token acronym query against multi-word candidate initials.
/// E.g., `"poe"` -> `"Path of Exile 2"` (score 760), `"gta"` -> `"Grand Theft Auto V"` (score 720).
fn score_acronym_match(qt: &str, c_tokens: &[String]) -> Option<u16> {
    let q_len = qt.chars().count();
    if q_len < 3 || c_tokens.len() < 2 {
        return None;
    }

    let all_initials: String = c_tokens.iter().filter_map(|t| t.chars().next()).collect();
    let alpha_initials: String = c_tokens
        .iter()
        .filter_map(|t| t.chars().next().filter(|c| c.is_alphabetic()))
        .collect();

    if qt == all_initials {
        return Some(765);
    }
    if qt == alpha_initials {
        return Some(760);
    }
    if all_initials.starts_with(qt) || alpha_initials.starts_with(qt) {
        return Some(720);
    }

    None
}

/// Scores a single-token compacted acronym+word query such as `"vscode"` -> `"Visual Studio Code"`
/// (`'v'` from `"visual"`, `'s'` from `"studio"`, `"code"` exact/prefix of `"code"`).
fn score_compacted_acronym_word(qt: &str, c_tokens: &[String]) -> Option<u16> {
    let q_chars: Vec<char> = qt.chars().collect();
    if q_chars.len() < 4 || c_tokens.len() < 2 {
        return None;
    }

    let mut best: Option<u16> = None;

    // `k` leading tokens matched by their initial character (`1 <= k < c_tokens.len()`),
    // followed by the remaining query suffix matching `c_tokens[k]` (exact or >=3-char prefix).
    for k in 1..c_tokens.len() {
        if q_chars.len() <= k {
            break;
        }
        let initials_ok = (0..k).all(|i| {
            c_tokens[i]
                .chars()
                .next()
                .is_some_and(|c0| c0 == q_chars[i])
        });
        if !initials_ok {
            break;
        }

        let rest: String = q_chars[k..].iter().collect();
        let target_tok = &c_tokens[k];
        let trailing_extra = c_tokens.len().saturating_sub(k + 1) as u16;

        if target_tok == &rest {
            let score = 765u16.saturating_sub(trailing_extra * 10).max(690);
            best = Some(best.map_or(score, |prev| prev.max(score)));
        } else if rest.chars().count() >= 3 && target_tok.starts_with(rest.as_str()) {
            let score = 735u16.saturating_sub(trailing_extra * 10).max(670);
            best = Some(best.map_or(score, |prev| prev.max(score)));
        }
    }

    best
}

/// Scores a single-word typo match using Optimal String Alignment (Damerau-Levenshtein) distance:
/// - `<= 1` for words `>= 4` chars (handles single insert/delete/sub AND adjacent transposition
///   such as `"chorme"` -> `"chrome"`, `"blendr"` -> `"blender"`)
/// - `<= 2` for words `>= 7` chars (both query and target token `>= 7` chars)
fn score_word_typo(q_chars: &[char], target: &str, is_primary_token: bool) -> Option<u16> {
    let t_chars: Vec<char> = target.chars().collect();
    let q_len = q_chars.len();
    let t_len = t_chars.len();
    if q_len < 4 || t_len < 4 {
        return None;
    }

    let max_dist = if q_len >= 7 && t_len >= 7 { 2 } else { 1 };
    let dist = damerau_levenshtein_bounded(q_chars, &t_chars, max_dist);
    if dist == 0 || dist > max_dist {
        return None;
    }

    let first_char_bonus: u16 = if q_chars[0] == t_chars[0] { 20 } else { 0 };
    let primary_bonus: u16 = if is_primary_token { 25 } else { 0 };
    let score = match dist {
        1 => 520 + primary_bonus + first_char_bonus,
        2 => 455 + primary_bonus + first_char_bonus,
        _ => return None,
    };
    Some(score.min(615))
}

/// Scores a multi-token query where one or more tokens contain small typos.
fn score_multi_token_typo(q_tokens: &[String], c_tokens: &[String]) -> Option<u16> {
    if q_tokens.len() < 2 || c_tokens.len() < q_tokens.len() {
        return None;
    }

    let mut ci = 0usize;
    let mut total_score = 0u32;

    for qt in q_tokens {
        let qt_chars: Vec<char> = qt.chars().collect();
        let mut matched = None;
        for (idx, ct) in c_tokens.iter().enumerate().skip(ci) {
            if ct == qt {
                matched = Some((idx, 600u16));
                break;
            }
            if qt_chars.len() >= 3 && ct.starts_with(qt.as_str()) {
                matched = Some((idx, 560u16));
                break;
            }
            if let Some(typo) = score_word_typo(&qt_chars, ct, idx == 0) {
                matched = Some((idx, typo));
                break;
            }
        }
        let (matched_idx, tok_score) = matched?;
        total_score += u32::from(tok_score);
        ci = matched_idx + 1;
    }

    let avg = (total_score / q_tokens.len() as u32) as u16;
    (avg >= MIN_CONFIDENCE_SCORE).then_some(avg.min(615))
}

/// Optimal String Alignment (restricted Damerau-Levenshtein) distance with an early
/// length-difference fast path. Returns a value `> max_dist` if the distance exceeds `max_dist`.
fn damerau_levenshtein_bounded(a: &[char], b: &[char], max_dist: usize) -> usize {
    let m = a.len();
    let n = b.len();
    if m.abs_diff(n) > max_dist {
        return max_dist + 1;
    }
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let cols = n + 1;
    let mut dp = vec![0usize; (m + 1) * cols];
    for i in 0..=m {
        dp[i * cols] = i;
    }
    for (j, cell) in dp.iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }

    for i in 1..=m {
        let mut row_min = usize::MAX;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (dp[(i - 1) * cols + j] + 1)
                .min(dp[i * cols + (j - 1)] + 1)
                .min(dp[(i - 1) * cols + (j - 1)] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(dp[(i - 2) * cols + (j - 2)] + 1);
            }
            dp[i * cols + j] = val;
            row_min = row_min.min(val);
        }
        // Note: a transposition on row `i + 1` can reduce by at most 1 compared to `row_min`,
        // so early-exit only when `row_min > max_dist + 1`.
        if row_min > max_dist + 1 {
            return max_dist + 1;
        }
    }

    dp[m * cols + n]
}

#[inline]
fn scaled_ratio(num: usize, denom: usize, max_bonus: u16) -> u16 {
    if denom == 0 {
        return 0;
    }
    ((num.min(denom) as u32 * u32::from(max_bonus)) / (denom as u32)) as u16
}

#[inline]
fn is_stopword(token: &str) -> bool {
    STOPWORDS.contains(&token)
}

#[inline]
fn is_version_or_numeric_token(token: &str) -> bool {
    !token.is_empty() && token.chars().all(|c| c.is_ascii_digit() || c == '.')
}

/// Returns `true` when a Start Menu shortcut stem represents an uninstaller, help file,
/// documentation, website, manual, or release notes entry that should not be indexed.
#[must_use]
pub fn is_excluded_shortcut_name(stem: &str) -> bool {
    let lower = stem.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    const EXCLUDED_PREFIXES: &[&str] = &[
        "uninstall",
        "help",
        "readme",
        "documentation",
        "website",
        "manual",
        "release notes",
    ];
    if EXCLUDED_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || lower.contains("release notes")
    {
        return true;
    }
    tokenize(&normalize_name(&lower)).iter().any(|tok| {
        matches!(
            tok.as_str(),
            "uninstall" | "uninstaller" | "website" | "homepage"
        )
    })
}

/// Returns `true` when a `.url` Internet Shortcut explicitly targets an `http://` or `https://`
/// web page (such as documentation, FAQs, or support links) rather than a desktop/game launcher
/// URI protocol (`steam://`, `com.epicgames.launcher://`, etc.).
fn url_shortcut_is_web_link(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() == 0 || meta.len() > 8192 {
        return false;
    }
    let Ok(contents) = fs::read_to_string(path) else {
        return false;
    };
    for line in contents.lines() {
        let trimmed = line.trim();
        if let Some((key, value)) = trimmed.split_once('=')
            && key.trim().eq_ignore_ascii_case("url")
        {
            let target = value.trim().to_ascii_lowercase();
            return target.starts_with("http://") || target.starts_with("https://");
        }
    }
    false
}

/// Recursively scans a Start Menu `Programs` directory for `.lnk` and `.url` shortcuts up to
/// [`MAX_START_MENU_DEPTH`], excluding uninstallers, web links, and documentation shortcuts.
pub fn scan_start_menu_dir(root: &Path, priority: u8, out: &mut Vec<IndexedApp>) {
    let mut visited = 0usize;
    scan_start_menu_dir_inner(root, 0, priority, &mut visited, out);
}

fn scan_start_menu_dir_inner(
    dir: &Path,
    depth: usize,
    priority: u8,
    visited: &mut usize,
    out: &mut Vec<IndexedApp>,
) {
    if depth > MAX_START_MENU_DEPTH || *visited >= MAX_START_MENU_ENTRIES {
        return;
    }

    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    for entry in read_dir.flatten() {
        if *visited >= MAX_START_MENU_ENTRIES {
            return;
        }
        *visited += 1;

        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        // Avoid following directory symlinks/junctions to prevent cycles.
        if file_type.is_symlink() {
            continue;
        }

        let path = entry.path();
        if file_type.is_dir() {
            if depth < MAX_START_MENU_DEPTH {
                scan_start_menu_dir_inner(&path, depth + 1, priority, visited, out);
            }
            continue;
        }

        if !file_type.is_file() {
            continue;
        }

        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let is_lnk = ext.eq_ignore_ascii_case("lnk");
        let is_url = ext.eq_ignore_ascii_case("url");
        if !is_lnk && !is_url {
            continue;
        }

        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let display_name = stem.trim();
        if is_excluded_shortcut_name(display_name) {
            continue;
        }
        if is_url && url_shortcut_is_web_link(&path) {
            continue;
        }

        let target = path.to_string_lossy().into_owned();
        let indexed = IndexedApp::new(display_name, target, None, priority);
        if !indexed.norm_name.is_empty() {
            out.push(indexed);
        }
    }
}

/// Scans standard Windows Start Menu `Programs` folders (`%APPDATA%` and `%ProgramData%`).
fn scan_start_menu_apps(out: &mut Vec<IndexedApp>) {
    if let Ok(app_data) = std::env::var("APPDATA")
        && !app_data.trim().is_empty()
    {
        let user_programs = PathBuf::from(app_data)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs");
        scan_start_menu_dir(&user_programs, PRIORITY_START_MENU_USER, out);
    }

    if let Ok(program_data) = std::env::var("ProgramData")
        && !program_data.trim().is_empty()
    {
        let common_programs = PathBuf::from(program_data)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs");
        scan_start_menu_dir(&common_programs, PRIORITY_START_MENU, out);
    }
}

/// Scans `HKCU` and `HKLM` `SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths` for
/// registered executable paths verified to exist on disk.
#[cfg(windows)]
fn scan_app_paths_registry(out: &mut Vec<IndexedApp>) {
    use windows::Win32::Foundation::{ERROR_NO_MORE_ITEMS, ERROR_SUCCESS};
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ, REG_EXPAND_SZ, REG_SZ,
        REG_VALUE_TYPE, RegCloseKey, RegEnumKeyExW, RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::core::{PCWSTR, PWSTR, w};

    let subkey_root = w!("SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths");

    for hive in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut parent = HKEY::default();
        let open_res = unsafe { RegOpenKeyExW(hive, subkey_root, Some(0), KEY_READ, &mut parent) };
        if open_res != ERROR_SUCCESS {
            continue;
        }

        let mut name_buf = [0u16; 260];
        for index in 0..MAX_APP_PATHS_KEYS {
            let mut name_len = name_buf.len() as u32;
            let enum_res = unsafe {
                RegEnumKeyExW(
                    parent,
                    index,
                    Some(PWSTR(name_buf.as_mut_ptr())),
                    &mut name_len,
                    None,
                    None,
                    None,
                    None,
                )
            };
            if enum_res == ERROR_NO_MORE_ITEMS {
                break;
            }
            if enum_res != ERROR_SUCCESS || name_len == 0 {
                continue;
            }

            let subkey_name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
            let subkey_wide: Vec<u16> = subkey_name
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();

            let mut sub_hkey = HKEY::default();
            let sub_open = unsafe {
                RegOpenKeyExW(
                    parent,
                    PCWSTR(subkey_wide.as_ptr()),
                    Some(0),
                    KEY_READ,
                    &mut sub_hkey,
                )
            };
            if sub_open != ERROR_SUCCESS {
                continue;
            }

            let raw_value = read_reg_default_string(sub_hkey);
            unsafe {
                let _ = RegCloseKey(sub_hkey);
            }

            let Some(raw_path) = raw_value else {
                continue;
            };
            let trimmed = raw_path.trim().trim_matches('"').trim();
            if trimmed.is_empty() {
                continue;
            }
            let expanded = crate::ff_app_names::expand_env_vars_in_path(trimmed);
            let exe_path = Path::new(&expanded);
            if !exe_path.is_file() {
                continue;
            }

            let display_stem = subkey_name
                .strip_suffix(".exe")
                .or_else(|| subkey_name.strip_suffix(".EXE"))
                .unwrap_or(&subkey_name)
                .trim();
            if is_excluded_shortcut_name(display_stem) {
                continue;
            }

            let target_stem = exe_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(display_stem)
                .to_ascii_lowercase();

            let indexed = IndexedApp::new(
                display_stem,
                expanded,
                Some(target_stem),
                PRIORITY_APP_PATHS,
            );
            if !indexed.norm_name.is_empty() || indexed.exe_stem.is_some() {
                out.push(indexed);
            }
        }

        unsafe {
            let _ = RegCloseKey(parent);
        }
    }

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
fn scan_app_paths_registry(_out: &mut Vec<IndexedApp>) {}

/// Appends standard, generic Windows inbox utilities and URIs (zero machine-specific paths).
fn append_windows_inbox_tools(out: &mut Vec<IndexedApp>) {
    const INBOX: &[(&str, &str, Option<&str>)] = &[
        ("Notepad", "notepad.exe", Some("notepad")),
        ("Calculator", "calc.exe", Some("calc")),
        ("Paint", "mspaint.exe", Some("mspaint")),
        ("File Explorer", "explorer.exe", Some("explorer")),
        ("Windows Terminal", "wt.exe", Some("wt")),
        ("Task Manager", "taskmgr.exe", Some("taskmgr")),
        ("Command Prompt", "cmd.exe", Some("cmd")),
        ("PowerShell", "powershell.exe", Some("powershell")),
        ("Settings", "ms-settings:", None),
    ];

    for &(display_name, launch_target, exe_stem) in INBOX {
        out.push(IndexedApp::new(
            display_name,
            launch_target,
            exe_stem.map(str::to_owned),
            PRIORITY_INBOX,
        ));
    }
}

/// Dynamically scans installed Windows applications from:
/// 1. Start Menu `.lnk` shortcuts (`%APPDATA%` and `%ProgramData%`, depth `<= 4`)
/// 2. Windows Registry `App Paths` (`HKCU` and `HKLM`)
/// 3. Standard Windows inbox utilities and URIs
#[must_use]
pub fn scan_installed_apps() -> Vec<IndexedApp> {
    let mut apps = Vec::with_capacity(256);
    scan_start_menu_apps(&mut apps);
    scan_app_paths_registry(&mut apps);
    append_windows_inbox_tools(&mut apps);
    apps
}

/// Lazily extracts the target executable stem from a single `.lnk` shortcut file when
/// resolving a launch target, keeping `scan_installed_apps()` free of per-file reads.
fn extract_lnk_exe_stem(lnk_path: &Path) -> Option<String> {
    let meta = fs::metadata(lnk_path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > crate::os_win_apps::MAX_LNK_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(lnk_path).ok()?;
    let parsed = crate::os_win_apps::parse_lnk_bytes(&bytes).ok()?;
    let raw_target = parsed.target_path.or(parsed.env_target_path)?;
    let expanded = crate::ff_app_names::expand_env_vars_in_path(raw_target.trim());
    let target_path = Path::new(&expanded);
    let stem = target_path.file_stem()?.to_str()?.to_ascii_lowercase();

    // Squirrel-packaged apps (e.g. Discord) launch `Update.exe --processStart Discord.exe`.
    if stem == "update"
        && let Some(args) = parsed.arguments.as_deref()
        && let Some(squirrel_stem) = extract_squirrel_process_start_stem(args)
    {
        return Some(squirrel_stem);
    }

    let is_exe = target_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"));
    is_exe.then_some(stem)
}

fn extract_squirrel_process_start_stem(args: &str) -> Option<String> {
    let mut iter = args.split_whitespace();
    while let Some(tok) = iter.next() {
        if tok.eq_ignore_ascii_case("--processStart") {
            let next = iter.next()?.trim_matches('"');
            let stem = Path::new(next).file_stem()?.to_str()?.to_ascii_lowercase();
            if !stem.is_empty() {
                return Some(stem);
            }
        }
    }
    None
}

fn is_lnk_path(launch_target: &str) -> bool {
    Path::new(launch_target)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("lnk"))
}

struct CachedAppIndex {
    index: AppIndex,
    last_scanned: Instant,
}

static GLOBAL_APP_INDEX: OnceLock<RwLock<CachedAppIndex>> = OnceLock::new();

fn global_cache() -> &'static RwLock<CachedAppIndex> {
    GLOBAL_APP_INDEX.get_or_init(|| {
        let started = Instant::now();
        let entries = scan_installed_apps();
        let count = entries.len();
        let index = AppIndex::from_entries(entries);
        let elapsed_ms = started.elapsed().as_millis();
        tracing::debug!(
            raw_count = count,
            indexed_count = index.entries().len(),
            elapsed_ms,
            "Windows app index initialized"
        );
        RwLock::new(CachedAppIndex {
            index,
            last_scanned: Instant::now(),
        })
    })
}

/// Initializes the global installed-app index once. Fast (`< 15 ms` typical) and safe to
/// invoke from a background startup thread.
pub fn warmup_app_index() {
    let _ = global_cache();
}

fn resolve_launch_target_with(
    cache: &RwLock<CachedAppIndex>,
    query: &str,
    scan_fn: impl FnOnce() -> Vec<IndexedApp>,
    extract_lnk_fn: impl FnOnce(&Path) -> Option<String>,
) -> Option<ResolvedLaunch> {
    build_query_variants(query)?;

    let lookup = {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.index.resolve_with_lnk_state(query) {
            Ok(hit)
        } else {
            Err((
                guard.last_scanned,
                guard.last_scanned.elapsed() >= RESCAN_COOLDOWN,
            ))
        }
    };

    let (mut resolved, needs_lnk_extract) = match lookup {
        Ok(hit) => hit,
        Err((_, false)) => return None,
        Err((prev_scanned, true)) => {
            // Run filesystem and registry scanning completely outside the RwLock write guard
            // so concurrent readers are never stalled during the 30 s miss rescan.
            let fresh_index = AppIndex::from_entries(scan_fn());
            let hit = {
                let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
                if guard.last_scanned == prev_scanned
                    && guard.last_scanned.elapsed() >= RESCAN_COOLDOWN
                {
                    guard.index = fresh_index;
                    guard.last_scanned = Instant::now();
                }
                guard.index.resolve_with_lnk_state(query)
            };
            hit?
        }
    };

    if needs_lnk_extract {
        // Resolve the `.lnk` target executable outside any lock and cache the result inside
        // the index so repeated lookups never re-read the shortcut file from disk.
        let extracted = extract_lnk_fn(Path::new(&resolved.launch_target));
        {
            let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
            guard
                .index
                .cache_lnk_exe_stem(&resolved.launch_target, extracted.clone());
        }
        resolved.exe_stem = extracted;
    }

    Some(resolved)
}

/// Resolves a query against the cached global Windows application index.
///
/// Auto-scans on first call if [`warmup_app_index`] has not yet run. On a miss, rescans
/// at most once every 30 seconds outside the write lock in case the user recently installed
/// an application.
#[must_use]
pub fn resolve_launch_target(query: &str) -> Option<ResolvedLaunch> {
    resolve_launch_target_with(
        global_cache(),
        query,
        scan_installed_apps,
        extract_lnk_exe_stem,
    )
}

/// Validate the logical name against the same catalog used for launching.
/// Resolve before crossing the shell boundary. Unresolved phrases must not
/// turn into a raw file, a search, or a second shell attempt.
#[cfg(windows)]
pub(crate) fn lookup_for_launch(query: &str) -> Result<Option<ResolvedLaunch>, String> {
    use skystrike_core::{
        ActionCommand,
        safety::{RiskTier, classify_risk},
    };
    let hit = resolve_launch_target(query);
    let idx = global_cache().read().unwrap_or_else(|e| e.into_inner());
    if let Some((a, b)) = idx.index.choice(query) {
        return Err(format!(
            "Which app did you mean, {a} or {b}? Say the full app name."
        ));
    }
    if let Some(app) = &hit {
        let tier = |target: &str| {
            classify_risk(&ActionCommand::LaunchApp {
                target: target.to_owned(),
            })
            .0
        };
        if tier(query) == RiskTier::Tier1Low
            && (tier(&app.launch_target) != RiskTier::Tier1Low
                || app
                    .exe_stem
                    .as_deref()
                    .is_some_and(|s| tier(s) != RiskTier::Tier1Low))
        {
            return Err("This match requires permission. Use the exact executable name.".into());
        }
    } else if query.contains(char::is_whitespace) {
        return Err(format!(
            "No installed app matched “{query}”. Try the name shown in Start."
        ));
    }
    Ok(hit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_qualifiers_transpositions_and_ambiguous_choices() {
        let index = synthetic_index();
        for name in [
            "Microsoft Paint",
            "Windows Paint",
            "M S Paint",
            "Microsoft Paitn",
            "MS Paint app",
            "Microsoft Note Pad",
            "Microsoft Calculator",
        ] {
            let app = index
                .resolve(name)
                .unwrap_or_else(|| panic!("missed {name}"));
            let expected = if name.contains("Note") {
                "notepad.exe"
            } else if name.contains("Calculator") {
                "calc.exe"
            } else {
                "mspaint.exe"
            };
            assert_eq!(app.launch_target, expected, "{name}");
        }
        assert!(index.resolve("Microsoft Paitn && calc").is_none());
        assert!(index.resolve("Microsoft Paint and open a file").is_none());
        let many = AppIndex::from_entries(vec![
            IndexedApp::new("Sketch Pro", "sketchpro.exe", Some("sketchpro".into()), 30),
            IndexedApp::new("Sketch Max", "sketchmax.exe", Some("sketchmax".into()), 30),
        ]);
        assert!(many.choice("sketch").is_some());
        assert!(many.choice("sketch pro").is_none());
    }

    #[cfg(windows)]
    #[test]
    fn paint_request_resolves_to_installed_executable_without_launching() {
        use skystrike_core::{
            ActionCommand,
            instant::{InstantContext, match_instant},
        };
        warmup_app_index();
        for phrase in [
            "Open Paint.",
            "Open Microsoft Paint.",
            "Can you open up MS Paint?",
            "Launch Windows Paint",
            "Open Microsoft Paitn",
            "Start Paint",
        ] {
            let start = Instant::now();
            let Some(ActionCommand::LaunchApp { target }) =
                match_instant(phrase, &InstantContext::default())
            else {
                panic!("not a launch {phrase}")
            };
            let app = lookup_for_launch(&target)
                .unwrap()
                .expect("installed paint");
            assert_eq!(app.exe_stem.as_deref(), Some("mspaint"), "{phrase}");
            println!(
                "{phrase} resolved to mspaint, elapsed {:?}",
                start.elapsed()
            );
        }
        for phrase in [
            "Open Paint, and draw a dog.",
            "Open Microsoft Paint and draw a dog.",
            "Open Paint. Draw a dog.",
            "Open Paint. And draw a dog.",
            "Open Paint then draw a dog.",
        ] {
            let (ActionCommand::LaunchApp { target }, rest) =
                skystrike_core::instant::split_leading_live_clause(
                    phrase,
                    &InstantContext::default(),
                )
                .unwrap_or_else(|| panic!("lost compound goal {phrase}"))
            else {
                panic!("wrong first action {phrase}")
            };
            assert_eq!(rest.to_ascii_lowercase(), "draw a dog.", "{phrase}");
            let app = lookup_for_launch(&target)
                .unwrap()
                .expect("installed paint");
            assert_eq!(app.exe_stem.as_deref(), Some("mspaint"), "{phrase}");
            println!("{phrase} -> mspaint + {rest}");
        }
        assert!(lookup_for_launch("Completely missing zzzzqxd app").is_err());
        assert!(lookup_for_launch("Command Prompt").is_err());
    }

    fn synthetic_index() -> AppIndex {
        let mut entries = vec![
            IndexedApp::new(
                "Google Chrome",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Google Chrome.lnk",
                None,
                PRIORITY_START_MENU,
            ),
            IndexedApp::new(
                "Google Chrome Canary",
                r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Google Chrome Canary.lnk",
                None,
                PRIORITY_START_MENU_USER,
            ),
            IndexedApp::new(
                "Blender 4.3",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Blender\Blender 4.3.lnk",
                None,
                PRIORITY_START_MENU,
            ),
            IndexedApp::new(
                "Blender Launcher",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Blender\Blender Launcher.lnk",
                None,
                PRIORITY_START_MENU,
            ),
            IndexedApp::new(
                "Visual Studio Code",
                r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Visual Studio Code\Visual Studio Code.lnk",
                None,
                PRIORITY_START_MENU_USER,
            ),
            IndexedApp::new(
                "Path of Exile 2",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Grinding Gear Games\Path of Exile 2.lnk",
                None,
                PRIORITY_START_MENU,
            ),
            IndexedApp::new(
                "Discord",
                r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Discord Inc\Discord.lnk",
                None,
                PRIORITY_START_MENU_USER,
            ),
            IndexedApp::new(
                "OBS Studio",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\OBS Studio\OBS Studio.lnk",
                None,
                PRIORITY_START_MENU,
            ),
            IndexedApp::new(
                "Adobe Photoshop 2025",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Adobe Photoshop 2025.lnk",
                None,
                PRIORITY_START_MENU,
            ),
        ];
        append_windows_inbox_tools(&mut entries);
        AppIndex::from_entries(entries)
    }

    #[test]
    fn resolves_google_to_google_chrome_over_canary() {
        let index = synthetic_index();
        let resolved = index.resolve("google").expect("google should resolve");
        assert_eq!(resolved.display_name, "Google Chrome");
        assert!(resolved.launch_target.ends_with("Google Chrome.lnk"));

        let browser = index
            .resolve("google browser")
            .expect("google browser should resolve");
        assert_eq!(browser.display_name, "Google Chrome");

        let canary = index
            .resolve("google chrome canary")
            .expect("canary should resolve when asked explicitly");
        assert_eq!(canary.display_name, "Google Chrome Canary");
    }

    #[test]
    fn resolves_blender_to_blender_4_3_over_launcher() {
        let index = synthetic_index();
        let resolved = index.resolve("blender").expect("blender should resolve");
        assert_eq!(resolved.display_name, "Blender 4.3");

        let with_app = index
            .resolve("blender app")
            .expect("blender app should resolve");
        assert_eq!(with_app.display_name, "Blender 4.3");
    }

    #[test]
    fn resolves_vs_code_and_vscode_to_visual_studio_code() {
        let index = synthetic_index();
        let spaced = index.resolve("vs code").expect("vs code should resolve");
        assert_eq!(spaced.display_name, "Visual Studio Code");

        let compact = index.resolve("vscode").expect("vscode should resolve");
        assert_eq!(compact.display_name, "Visual Studio Code");

        let prefix = index
            .resolve("visual studio")
            .expect("visual studio should resolve");
        assert_eq!(prefix.display_name, "Visual Studio Code");
    }

    #[test]
    fn resolves_poe_acronym_to_path_of_exile_2() {
        let index = synthetic_index();
        let resolved = index.resolve("poe").expect("poe should resolve");
        assert_eq!(resolved.display_name, "Path of Exile 2");

        let with_num = index.resolve("poe 2").expect("poe 2 should resolve");
        assert_eq!(with_num.display_name, "Path of Exile 2");

        let full_prefix = index
            .resolve("path of exile")
            .expect("path of exile should resolve");
        assert_eq!(full_prefix.display_name, "Path of Exile 2");

        let photoshop = index
            .resolve("photoshop")
            .expect("photoshop should resolve");
        assert_eq!(photoshop.display_name, "Adobe Photoshop 2025");

        let obs = index.resolve("obs").expect("obs should resolve");
        assert_eq!(obs.display_name, "OBS Studio");
    }

    #[test]
    fn resolves_ordered_partial_token_prefixes() {
        let index = synthetic_index();
        let resolved = index.resolve("file exp").expect("file exp should resolve");
        assert_eq!(resolved.display_name, "File Explorer");
        assert_eq!(resolved.launch_target, "explorer.exe");
    }

    #[test]
    fn resolves_single_typo_tolerance_and_transposition() {
        let index = synthetic_index();
        let blendr = index.resolve("blendr").expect("blendr should resolve");
        assert_eq!(blendr.display_name, "Blender 4.3");

        let chorme = index.resolve("chorme").expect("chorme should resolve");
        assert_eq!(chorme.display_name, "Google Chrome");
    }

    #[test]
    fn rejects_gibberish_and_dangerous_queries() {
        let index = synthetic_index();
        assert_eq!(index.resolve("zzzzqxj"), None);
        assert_eq!(index.resolve(""), None);
        assert_eq!(index.resolve("   "), None);
        assert_eq!(index.resolve("notepad & calc"), None);
        assert_eq!(index.resolve("cmd; whoami"), None);
        assert_eq!(index.resolve("..\\evil.exe"), None);
    }

    #[test]
    fn excludes_uninstallers_and_docs_from_start_menu_scan() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "skystrike_app_index_test_{}_{}",
            std::process::id(),
            unique
        ));
        let blender_dir = root.join("Blender");
        fs::create_dir_all(&blender_dir).expect("create temp start menu");

        let files = [
            root.join("Google Chrome.lnk"),
            blender_dir.join("Blender 4.3.lnk"),
            blender_dir.join("Uninstall Blender.lnk"),
            blender_dir.join("Help Manual.lnk"),
            blender_dir.join("Readme.lnk"),
            blender_dir.join("Documentation.lnk"),
            blender_dir.join("Website.lnk"),
            blender_dir.join("Manual.lnk"),
            blender_dir.join("Release Notes.lnk"),
            blender_dir.join("notes.txt"),
        ];
        for path in &files {
            fs::write(path, b"stub").expect("write stub shortcut");
        }

        let mut scanned = Vec::new();
        scan_start_menu_dir(&root, PRIORITY_START_MENU, &mut scanned);
        let _ = fs::remove_dir_all(&root);

        let names: Vec<&str> = scanned.iter().map(|a| a.display_name.as_str()).collect();
        assert!(
            names.contains(&"Google Chrome"),
            "missing Google Chrome: {names:?}"
        );
        assert!(
            names.contains(&"Blender 4.3"),
            "missing Blender 4.3: {names:?}"
        );
        assert_eq!(names.len(), 2, "unexpected entries scanned: {names:?}");
    }

    #[test]
    fn source_priority_breaks_exact_ties() {
        let entries = vec![
            IndexedApp::new(
                "Notepad",
                "notepad.exe",
                Some("notepad".into()),
                PRIORITY_INBOX,
            ),
            IndexedApp::new(
                "Notepad",
                r"C:\Windows\System32\notepad.exe",
                Some("notepad".into()),
                PRIORITY_APP_PATHS,
            ),
            IndexedApp::new(
                "Notepad",
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Accessories\Notepad.lnk",
                None,
                PRIORITY_START_MENU,
            ),
        ];
        let index = AppIndex::from_entries(entries);
        let resolved = index.resolve("notepad").expect("notepad should resolve");
        assert!(resolved.launch_target.ends_with("Notepad.lnk"));
    }

    #[test]
    fn squirrel_process_start_argument_extraction() {
        assert_eq!(
            extract_squirrel_process_start_stem("--processStart Discord.exe"),
            Some("discord".to_string())
        );
        assert_eq!(
            extract_squirrel_process_start_stem("--processStart \"Slack.exe\" --other"),
            Some("slack".to_string())
        );
        assert_eq!(extract_squirrel_process_start_stem("--silent"), None);
    }

    #[cfg(windows)]
    #[test]
    fn real_windows_scan_is_fast_and_discovers_installed_apps() {
        let started = Instant::now();
        let apps = scan_installed_apps();
        let elapsed = started.elapsed();

        assert!(
            !apps.is_empty(),
            "scan_installed_apps() should discover installed apps on Windows"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "scan_installed_apps() took {} ms (budget < 500 ms)",
            elapsed.as_millis()
        );

        let index = AppIndex::from_entries(apps);
        assert!(
            index.resolve("notepad").is_some(),
            "inbox notepad should always resolve"
        );
        assert!(
            index.resolve("zzzzqxj").is_none(),
            "gibberish must never resolve to a random installed app"
        );

        warmup_app_index();
        assert!(resolve_launch_target("notepad").is_some());
        assert!(resolve_launch_target("zzzzqxj").is_none());
    }

    #[test]
    fn scans_steam_and_epic_url_shortcuts_while_excluding_web_links() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "skystrike_app_index_url_test_{}_{}",
            std::process::id(),
            unique
        ));
        let steam_dir = root.join("Steam");
        let epic_dir = root.join("Epic Games");
        fs::create_dir_all(&steam_dir).expect("create steam dir");
        fs::create_dir_all(&epic_dir).expect("create epic dir");

        fs::write(
            steam_dir.join("Path of Exile 2.url"),
            b"[InternetShortcut]\r\nURL=steam://rungameid/2694490\r\n",
        )
        .unwrap();
        fs::write(
            epic_dir.join("Fortnite.url"),
            b"[InternetShortcut]\r\nURL=com.epicgames.launcher://apps/Fortnite?action=launch\r\n",
        )
        .unwrap();
        fs::write(
            steam_dir.join("Steam Support Center.url"),
            b"[InternetShortcut]\r\nURL=https://help.steampowered.com/\r\n",
        )
        .unwrap();
        fs::write(
            root.join("Unity Release Notes.url"),
            b"[InternetShortcut]\r\nURL=https://unity.com/releases\r\n",
        )
        .unwrap();
        fs::write(
            root.join("Blender Website.url"),
            b"[InternetShortcut]\r\nURL=https://blender.org/\r\n",
        )
        .unwrap();

        let mut scanned = Vec::new();
        scan_start_menu_dir(&root, PRIORITY_START_MENU_USER, &mut scanned);
        let _ = fs::remove_dir_all(&root);

        let index = AppIndex::from_entries(scanned);
        let poe = index.resolve("poe 2").expect("Steam .url should resolve");
        assert_eq!(poe.display_name, "Path of Exile 2");
        assert!(poe.launch_target.ends_with("Path of Exile 2.url"));

        let fortnite = index.resolve("fortnite").expect("Epic .url should resolve");
        assert_eq!(fortnite.display_name, "Fortnite");
        assert!(fortnite.launch_target.ends_with("Fortnite.url"));

        assert_eq!(index.resolve("steam support"), None);
        assert_eq!(index.resolve("unity release"), None);
        assert_eq!(index.resolve("blender website"), None);
    }

    #[test]
    fn rescan_runs_outside_rwlock_and_lnk_exe_stem_is_cached_in_index() {
        use std::sync::{Arc, atomic::AtomicUsize, mpsc};

        let initial = AppIndex::from_entries(vec![
            IndexedApp::new(
                "Discord",
                r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Discord.lnk",
                None,
                PRIORITY_START_MENU_USER,
            ),
            IndexedApp::new(
                "Custom Tool",
                r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Custom Tool.lnk",
                None,
                PRIORITY_START_MENU_USER,
            ),
        ]);
        let cache = Arc::new(RwLock::new(CachedAppIndex {
            index: initial,
            last_scanned: Instant::now() - RESCAN_COOLDOWN - Duration::from_secs(1),
        }));

        // 1. First hit extracts `.lnk` exe_stem once; subsequent hits reuse cached stem with zero disk reads.
        let lnk_reads = AtomicUsize::new(0);
        let first = resolve_launch_target_with(
            &cache,
            "discord",
            || panic!("hit must not rescan"),
            |_| {
                lnk_reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Some("discord".into())
            },
        )
        .expect("discord hit");
        assert_eq!(first.exe_stem.as_deref(), Some("discord"));
        assert_eq!(lnk_reads.load(std::sync::atomic::Ordering::SeqCst), 1);

        let second = resolve_launch_target_with(
            &cache,
            "discord",
            || panic!("hit must not rescan"),
            |_| {
                lnk_reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Some("unexpected".into())
            },
        )
        .expect("cached discord hit");
        assert_eq!(second.exe_stem.as_deref(), Some("discord"));
        assert_eq!(lnk_reads.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Negative `.lnk` resolution (None) is also cached so disk is not re-read on repeat hits.
        let neg1 = resolve_launch_target_with(
            &cache,
            "custom tool",
            || panic!("hit must not rescan"),
            |_| {
                lnk_reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                None
            },
        )
        .expect("custom tool hit");
        assert_eq!(neg1.exe_stem, None);
        assert_eq!(lnk_reads.load(std::sync::atomic::Ordering::SeqCst), 2);

        let neg2 = resolve_launch_target_with(
            &cache,
            "custom tool",
            || panic!("hit must not rescan"),
            |_| {
                lnk_reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Some("should_not_read".into())
            },
        )
        .expect("cached negative hit");
        assert_eq!(neg2.exe_stem, None);
        assert_eq!(lnk_reads.load(std::sync::atomic::Ordering::SeqCst), 2);

        // 2. 30 s miss rescan executes `scan_fn` OUTSIDE the RwLock write guard so concurrent
        //    readers can acquire `cache.read()` immediately without stalling.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cache_bg = Arc::clone(&cache);
        let worker = std::thread::spawn(move || {
            resolve_launch_target_with(
                &cache_bg,
                "blender",
                move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    vec![IndexedApp::new(
                        "Blender 4.3",
                        r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Blender 4.3.lnk",
                        Some("blender".into()),
                        PRIORITY_START_MENU,
                    )]
                },
                |_| None,
            )
        });

        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("rescan entered");
        // Must succeed immediately without blocking while scan_fn is paused!
        let reader = cache
            .try_read()
            .expect("RwLock write guard must NOT be held during scan_installed_apps()");
        assert!(reader.index.resolve("discord").is_some());
        drop(reader);

        release_tx.send(()).unwrap();
        let rescanned = worker
            .join()
            .expect("worker panicked")
            .expect("blender should resolve after rescan");
        assert_eq!(rescanned.display_name, "Blender 4.3");
        assert_eq!(rescanned.exe_stem.as_deref(), Some("blender"));
    }
}
