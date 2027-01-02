//! Studio HUD 2.0 `Ctrl+K` [`CommandPalette`] (fuzzy subsequence + MRU + `RunWithInitial`
//! fast path, `< 1 ms` across 200 commands), [`PhaseBanner`] workflow stepper,
//! origin-gated [`UserAliasTable`], keyboard-first [`ConfirmModal`], branching [`Wizard`],
//! and split-pane [`RunCatalog`] / [`MergedRunTimeline`] log explorer.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use eframe::egui::{self, CornerRadius, Key, Modifiers, RichText, Stroke};
use serde::{Deserialize, Serialize};
use skystrike_core::i18n::{ActionPhase, Locale, UiMsgKey, is_bidi_control, translate};
use thiserror::Error;

use crate::spotify_theme::SPOTIFY_DARK;

/// Maximum number of recent command IDs tracked in [`CommandPalette`]'s MRU ring.
pub const MAX_MRU_ENTRIES: usize = 64;
/// Maximum number of aliases permitted inside [`UserAliasTable`].
pub const MAX_USER_ALIASES: usize = 256;
/// Maximum alias chain expansion hops before failing closed on cycle/depth.
pub const MAX_ALIAS_EXPANSION_DEPTH: usize = 4;

// ============================================================================
// Allocation-Minimal Fuzzy Subsequence Scorer (< 1 ms across 200 commands)
// ============================================================================

/// Match result produced by [`fuzzy_subsequence_match`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzyMatch {
    pub score: i32,
    pub matched_indices: Vec<usize>,
}

/// Scores `query_lower` as an ordered subsequence of `candidate` (`candidate_lower` precomputed
/// to avoid per-query allocations across hundreds of commands).
///
/// Rewards exact prefixes, consecutive character runs, word boundaries (` `, `-`, `_`, `/`, `:`),
/// camelCase boundaries, and concise labels.
pub fn fuzzy_subsequence_match(
    query_lower: &str,
    candidate_orig: &str,
    candidate_lower: &str,
) -> Option<FuzzyMatch> {
    if query_lower.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            matched_indices: Vec::new(),
        });
    }

    // Fast ASCII path covers virtually all commands with zero UTF-8 Vec allocation.
    if query_lower.is_ascii() && candidate_orig.is_ascii() && candidate_lower.is_ascii() {
        return fuzzy_match_ascii(
            query_lower.as_bytes(),
            candidate_orig.as_bytes(),
            candidate_lower.as_bytes(),
        );
    }

    let q_chars: Vec<char> = query_lower.chars().collect();
    let orig_chars: Vec<char> = candidate_orig.chars().collect();
    let low_chars: Vec<char> = candidate_lower.chars().collect();
    if q_chars.len() > low_chars.len() {
        return None;
    }

    let mut matched = Vec::with_capacity(q_chars.len());
    let mut score = 0_i32;
    let mut qi = 0_usize;
    let mut prev_match: Option<usize> = None;
    let mut streak = 0_i32;

    for (ci, &ch) in low_chars.iter().enumerate() {
        if qi < q_chars.len() && ch == q_chars[qi] {
            score += 16;
            if ci == 0 {
                score += 24;
            } else if is_word_sep_char(low_chars[ci - 1]) {
                score += 20;
            } else if orig_chars.get(ci).is_some_and(|c| c.is_uppercase())
                && orig_chars.get(ci - 1).is_some_and(|c| c.is_lowercase())
            {
                score += 14;
            }

            if let Some(prev) = prev_match {
                if ci == prev + 1 {
                    streak += 1;
                    score += 12 + streak * 4;
                } else {
                    streak = 0;
                    score -= ((ci - prev - 1).min(12)) as i32 * 2;
                }
            }
            prev_match = Some(ci);
            matched.push(ci);
            qi += 1;
        }
    }

    if qi != q_chars.len() {
        return None;
    }

    if candidate_lower.starts_with(query_lower) {
        score += 48;
    }
    score -= (low_chars.len().saturating_sub(q_chars.len()).min(40)) as i32;
    Some(FuzzyMatch {
        score,
        matched_indices: matched,
    })
}

fn fuzzy_match_ascii(query: &[u8], orig: &[u8], lower: &[u8]) -> Option<FuzzyMatch> {
    if query.len() > lower.len() {
        return None;
    }
    let mut matched = Vec::with_capacity(query.len());
    let mut score = 0_i32;
    let mut qi = 0_usize;
    let mut prev_match: Option<usize> = None;
    let mut streak = 0_i32;

    for (ci, &b) in lower.iter().enumerate() {
        if qi < query.len() && b == query[qi] {
            score += 16;
            if ci == 0 {
                score += 24;
            } else if is_word_sep_byte(lower[ci - 1]) {
                score += 20;
            } else if orig.get(ci).is_some_and(u8::is_ascii_uppercase)
                && orig.get(ci - 1).is_some_and(u8::is_ascii_lowercase)
            {
                score += 14;
            }

            if let Some(prev) = prev_match {
                if ci == prev + 1 {
                    streak += 1;
                    score += 12 + streak * 4;
                } else {
                    streak = 0;
                    score -= ((ci - prev - 1).min(12)) as i32 * 2;
                }
            }
            prev_match = Some(ci);
            matched.push(ci);
            qi += 1;
        }
    }

    if qi != query.len() {
        return None;
    }
    if lower.starts_with(query) {
        score += 48;
    }
    score -= (lower.len().saturating_sub(query.len()).min(40)) as i32;
    Some(FuzzyMatch {
        score,
        matched_indices: matched,
    })
}

const fn is_word_sep_byte(b: u8) -> bool {
    matches!(b, b' ' | b'-' | b'_' | b'/' | b':' | b'.')
}

const fn is_word_sep_char(c: char) -> bool {
    matches!(c, ' ' | '-' | '_' | '/' | ':' | '.')
}

// ============================================================================
// CommandPalette (Ctrl+K) with Fuzzy Subsequence + MRU + RunWithInitial
// ============================================================================

/// One executable command registered in [`CommandPalette`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaletteCommand {
    pub id: String,
    pub title: String,
    pub subtitle: String,
    pub category: String,
    pub shortcut: Option<String>,
    pub keywords: Vec<String>,
    pub requires_confirmation: bool,
    /// When `true`, typing `<command> <initial arg>` dispatches [`PaletteActivation::RunWithInitial`].
    pub run_with_initial: bool,
    #[serde(skip)]
    title_lower: String,
    #[serde(skip)]
    category_lower: String,
    #[serde(skip)]
    keywords_lower: Vec<String>,
}

impl PaletteCommand {
    /// Creates a command and precomputes lowercase search indexes for sub-millisecond filtering.
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        category: impl Into<String>,
    ) -> Self {
        let title = title.into();
        let category = category.into();
        let title_lower = title.to_lowercase();
        let category_lower = category.to_lowercase();
        Self {
            id: id.into(),
            title,
            subtitle: String::new(),
            category,
            shortcut: None,
            keywords: Vec::new(),
            requires_confirmation: false,
            run_with_initial: false,
            title_lower,
            category_lower,
            keywords_lower: Vec::new(),
        }
    }

    pub fn with_subtitle(mut self, subtitle: impl Into<String>) -> Self {
        self.subtitle = subtitle.into();
        self
    }

    pub fn with_shortcut(mut self, shortcut: impl Into<String>) -> Self {
        self.shortcut = Some(shortcut.into());
        self
    }

    pub fn with_keywords(mut self, keywords: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.keywords = keywords.into_iter().map(Into::into).collect();
        self.keywords_lower = self.keywords.iter().map(|k| k.to_lowercase()).collect();
        self
    }

    pub fn with_confirmation(mut self, required: bool) -> Self {
        self.requires_confirmation = required;
        self
    }

    pub fn with_run_with_initial(mut self, enabled: bool) -> Self {
        self.run_with_initial = enabled;
        self
    }

    fn ensure_indexed(&mut self) {
        if self.title_lower.is_empty() && !self.title.is_empty() {
            self.title_lower = self.title.to_lowercase();
        }
        if self.category_lower.is_empty() && !self.category.is_empty() {
            self.category_lower = self.category.to_lowercase();
        }
        if self.keywords_lower.len() != self.keywords.len() {
            self.keywords_lower = self.keywords.iter().map(|k| k.to_lowercase()).collect();
        }
    }
}

/// Ranked command match surfaced by [`CommandPalette::filter_commands`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteHit {
    pub command_index: usize,
    pub command_id: String,
    pub score: i32,
    pub title_match_indices: Vec<usize>,
    pub mru_rank: Option<usize>,
}

/// Outcome emitted when the user activates an item inside [`CommandPalette`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaletteActivation {
    Execute {
        command_id: String,
    },
    RunWithInitial {
        command_id: String,
        initial_input: String,
    },
    AliasMatched {
        alias: String,
        expansion: String,
        trailing_args: String,
    },
}

/// Studio HUD 2.0 `Ctrl+K` Command Palette with fuzzy subsequence ranking, MRU boosting,
/// `RunWithInitial` argument fast path, and origin-gated alias integration.
#[derive(Debug, Clone)]
pub struct CommandPalette {
    is_open: bool,
    query: String,
    selected_index: usize,
    locale: Locale,
    commands: Vec<PaletteCommand>,
    mru: VecDeque<String>,
    cached_hits: Vec<PaletteHit>,
}

impl Default for CommandPalette {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl CommandPalette {
    pub fn new(mut commands: Vec<PaletteCommand>) -> Self {
        for cmd in &mut commands {
            cmd.ensure_indexed();
        }
        let mut palette = Self {
            is_open: false,
            query: String::new(),
            selected_index: 0,
            locale: crate::text_measure::locale(),
            commands,
            mru: VecDeque::with_capacity(MAX_MRU_ENTRIES),
            cached_hits: Vec::new(),
        };
        palette.refresh_hits();
        palette
    }

    pub const fn is_open(&self) -> bool {
        self.is_open
    }

    pub fn query(&self) -> &str {
        &self.query
    }

    pub const fn selected_index(&self) -> usize {
        self.selected_index
    }

    pub fn hits(&self) -> &[PaletteHit] {
        &self.cached_hits
    }

    pub fn set_locale(&mut self, locale: Locale) {
        self.locale = locale;
    }

    pub fn commands(&self) -> &[PaletteCommand] {
        &self.commands
    }

    /// Returns `true` when the key event matches `Ctrl+K` (or `Cmd+K` on macOS).
    pub fn is_toggle_shortcut(modifiers: Modifiers, key: Key) -> bool {
        key == Key::K && modifiers.command && !modifiers.alt
    }

    pub fn open(&mut self) {
        self.is_open = true;
        self.query.clear();
        self.selected_index = 0;
        self.refresh_hits();
    }

    pub fn open_with_query(&mut self, initial: impl Into<String>) {
        self.is_open = true;
        self.query = initial.into();
        self.selected_index = 0;
        self.refresh_hits();
    }

    pub fn close(&mut self) {
        self.is_open = false;
    }

    pub fn toggle(&mut self) {
        if self.is_open {
            self.close();
        } else {
            self.open();
        }
    }

    /// Updates the search query and immediately recomputes ranked fuzzy + MRU results.
    pub fn set_query(&mut self, query: impl Into<String>) {
        self.query = query.into();
        self.selected_index = 0;
        self.refresh_hits();
    }

    /// Moves selection up/down with wrap-around across currently visible hits.
    pub fn move_selection(&mut self, delta: isize) {
        let len = self.cached_hits.len();
        if len == 0 {
            self.selected_index = 0;
            return;
        }
        let next = (self.selected_index as isize + delta).rem_euclid(len as isize);
        self.selected_index = next as usize;
    }

    /// Records a command ID at the front of the bounded MRU ring.
    pub fn record_mru(&mut self, command_id: &str) {
        self.mru.retain(|id| id != command_id);
        self.mru.push_front(command_id.to_owned());
        while self.mru.len() > MAX_MRU_ENTRIES {
            self.mru.pop_back();
        }
    }

    /// Filters and ranks commands in `< 1 ms` across 200+ commands using precomputed lowercase
    /// indexes, fuzzy subsequence scoring, and MRU recency boost.
    pub fn filter_commands(&self, raw_query: &str) -> Vec<PaletteHit> {
        let trimmed = raw_query.trim();
        // Support `RunWithInitial` syntax `<token>: <initial>` or `<token> <args>` by matching
        // against either the full query or the leading command token when `run_with_initial` is set.
        let full_lower = trimmed.to_lowercase();
        let (head_lower, has_trailing) = split_initial_query(&full_lower);

        let mut hits = Vec::with_capacity(self.commands.len().min(64));

        for (idx, cmd) in self.commands.iter().enumerate() {
            let mru_rank = self.mru.iter().position(|id| id == &cmd.id);
            let mru_bonus = mru_rank.map_or(0, |rank| (64_i32 - (rank as i32) * 2).max(4));

            if full_lower.is_empty() {
                hits.push(PaletteHit {
                    command_index: idx,
                    command_id: cmd.id.clone(),
                    score: mru_bonus,
                    title_match_indices: Vec::new(),
                    mru_rank,
                });
                continue;
            }

            let mut best_score: Option<i32> = None;
            let mut title_indices = Vec::new();

            if let Some(m) = fuzzy_subsequence_match(&full_lower, &cmd.title, &cmd.title_lower) {
                best_score = Some(m.score + 20);
                title_indices = m.matched_indices;
            }
            if let Some(m) =
                fuzzy_subsequence_match(&full_lower, &cmd.category, &cmd.category_lower)
            {
                let s = m.score;
                if best_score.is_none_or(|cur| s > cur) {
                    best_score = Some(s);
                }
            }
            for (orig_kw, low_kw) in cmd.keywords.iter().zip(&cmd.keywords_lower) {
                if let Some(m) = fuzzy_subsequence_match(&full_lower, orig_kw, low_kw) {
                    let s = m.score + 8;
                    if best_score.is_none_or(|cur| s > cur) {
                        best_score = Some(s);
                    }
                }
            }

            // `RunWithInitial` fast path: match leading prefix token when trailing args exist.
            if cmd.run_with_initial
                && has_trailing
                && !head_lower.is_empty()
                && let Some(m) = fuzzy_subsequence_match(head_lower, &cmd.title, &cmd.title_lower)
            {
                let s = m.score + 16;
                if best_score.is_none_or(|cur| s > cur) {
                    best_score = Some(s);
                    title_indices = m.matched_indices;
                }
            }

            if let Some(score) = best_score {
                hits.push(PaletteHit {
                    command_index: idx,
                    command_id: cmd.id.clone(),
                    score: score + mru_bonus,
                    title_match_indices: title_indices,
                    mru_rank,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| {
                    a.mru_rank
                        .unwrap_or(usize::MAX)
                        .cmp(&b.mru_rank.unwrap_or(usize::MAX))
                })
                .then_with(|| {
                    self.commands[a.command_index]
                        .title_lower
                        .cmp(&self.commands[b.command_index].title_lower)
                })
                .then_with(|| a.command_id.cmp(&b.command_id))
        });

        hits
    }

    /// Activates either a matching local alias from `aliases` or the currently selected command.
    pub fn activate_selected(
        &mut self,
        aliases: Option<&UserAliasTable>,
    ) -> Option<PaletteActivation> {
        let trimmed = self.query.trim().to_owned();
        if let Some(table) = aliases
            && !trimmed.is_empty()
            && let Ok(Some(resolved)) = table.resolve(&trimmed, AliasOrigin::LocalUserConfig)
        {
            self.close();
            return Some(PaletteActivation::AliasMatched {
                alias: resolved.trigger,
                expansion: resolved.expansion,
                trailing_args: resolved.trailing_args,
            });
        }

        let hit = self.cached_hits.get(self.selected_index)?.clone();
        let cmd = &self.commands[hit.command_index];
        let activation = if cmd.run_with_initial {
            let trailing = extract_trailing_initial(&trimmed);
            if trailing.is_empty() {
                PaletteActivation::Execute {
                    command_id: cmd.id.clone(),
                }
            } else {
                PaletteActivation::RunWithInitial {
                    command_id: cmd.id.clone(),
                    initial_input: trailing.to_owned(),
                }
            }
        } else {
            PaletteActivation::Execute {
                command_id: cmd.id.clone(),
            }
        };

        let id = cmd.id.clone();
        self.record_mru(&id);
        self.close();
        Some(activation)
    }

    /// Renders the modal `Ctrl+K` palette on Spotify Matte Neutral Dark (`#181818`) surfaces
    /// with PWDS Strike Orange (`#F97316`) selection and matched-character highlights.
    pub fn render(
        &mut self,
        ctx: &egui::Context,
        aliases: Option<&UserAliasTable>,
    ) -> Option<PaletteActivation> {
        if !self.is_open {
            return None;
        }
        let mut activation = None;
        let mut should_close = false;

        ctx.input(|i| {
            if i.key_pressed(Key::Escape) {
                should_close = true;
            } else if i.key_pressed(Key::ArrowDown) {
                self.move_selection(1);
            } else if i.key_pressed(Key::ArrowUp) {
                self.move_selection(-1);
            } else if i.key_pressed(Key::Enter) {
                activation = self.activate_selected(aliases);
            }
        });

        if should_close {
            self.close();
            return None;
        }

        egui::Window::new("Command Palette")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
            .default_width(540.0)
            .min_width(540.0)
            .max_width(540.0)
            .frame(
                egui::Frame::window(&ctx.global_style())
                    .fill(SPOTIFY_DARK.panel_card)
                    .stroke(Stroke::new(1.0, SPOTIFY_DARK.border_strong))
                    .corner_radius(CornerRadius::same(12)),
            )
            .show(ctx, |ui| {
                let placeholder = translate(self.locale, UiMsgKey::PalettePlaceholder);
                let prev = self.query.clone();
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.query)
                        .hint_text(placeholder)
                        .desired_width(f32::INFINITY),
                );
                resp.request_focus();
                if self.query != prev {
                    self.selected_index = 0;
                    self.refresh_hits();
                }

                ui.add_space(6.0);
                if self.cached_hits.is_empty() {
                    ui.label(
                        RichText::new(translate(self.locale, UiMsgKey::PaletteEmpty))
                            .color(SPOTIFY_DARK.text_muted),
                    );
                } else {
                    let mut clicked_row = None;
                    for (row_idx, hit) in self.cached_hits.iter().take(10).enumerate() {
                        let cmd = &self.commands[hit.command_index];
                        let selected = row_idx == self.selected_index;
                        let bg = if selected {
                            SPOTIFY_DARK.surface_hover
                        } else {
                            SPOTIFY_DARK.panel_card
                        };
                        let stroke = if selected {
                            Stroke::new(1.0, SPOTIFY_DARK.accent)
                        } else {
                            Stroke::NONE
                        };
                        let row = egui::Frame::new()
                            .fill(bg)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(&cmd.title).strong().color(
                                        if selected {
                                            SPOTIFY_DARK.accent_hover
                                        } else {
                                            SPOTIFY_DARK.text_primary
                                        },
                                    ));
                                    ui.label(
                                        RichText::new(&cmd.category)
                                            .small()
                                            .color(SPOTIFY_DARK.text_muted),
                                    );
                                });
                            });
                        if row.response.clicked() {
                            clicked_row = Some(row_idx);
                        }
                    }
                    if let Some(row_idx) = clicked_row {
                        self.selected_index = row_idx;
                        activation = self.activate_selected(aliases);
                    }
                }
            });

        activation
    }

    fn refresh_hits(&mut self) {
        self.cached_hits = self.filter_commands(&self.query);
        if self.selected_index >= self.cached_hits.len() {
            self.selected_index = 0;
        }
    }
}

fn split_initial_query(query: &str) -> (&str, bool) {
    if let Some((head, tail)) = query.split_once(':') {
        return (head.trim(), !tail.trim().is_empty());
    }
    if let Some((head, tail)) = query.split_once(' ') {
        return (head.trim(), !tail.trim().is_empty());
    }
    (query, false)
}

fn extract_trailing_initial(query: &str) -> &str {
    if let Some((_, tail)) = query.split_once(':') {
        return tail.trim();
    }
    if let Some((_, tail)) = query.split_once(' ') {
        return tail.trim();
    }
    ""
}

// ============================================================================
// PhaseBanner (Workflow Stepper)
// ============================================================================

/// Execution state for one step rendered inside [`PhaseBanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BannerStepStatus {
    Pending,
    Active,
    Completed,
    Skipped,
    Failed(String),
    Blocked(String),
}

/// One step in a [`PhaseBanner`] workflow stepper.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BannerStep {
    pub id: String,
    pub label: String,
    pub phase: Option<ActionPhase>,
    pub status: BannerStepStatus,
    pub elapsed_ms: Option<u64>,
}

/// Aggregate step counts returned by [`PhaseBanner::summary_counts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhaseBannerCounts {
    pub total: usize,
    pub completed: usize,
    pub active: usize,
    pub failed: usize,
    pub blocked: usize,
    pub pending: usize,
}

/// Multi-step workflow progress stepper styled with Spotify Matte Dark and PWDS Strike Orange.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseBanner {
    pub title: String,
    pub steps: Vec<BannerStep>,
    pub active_index: Option<usize>,
}

impl PhaseBanner {
    pub fn new(title: impl Into<String>, steps: Vec<BannerStep>) -> Self {
        let active_index = steps
            .iter()
            .position(|s| matches!(s.status, BannerStepStatus::Active));
        Self {
            title: title.into(),
            steps,
            active_index,
        }
    }

    /// Marks `step_id` as the active step and updates its live [`ActionPhase`].
    pub fn advance_to(&mut self, step_id: &str, phase: Option<ActionPhase>) -> bool {
        let Some(idx) = self.steps.iter().position(|s| s.id == step_id) else {
            return false;
        };
        for (i, step) in self.steps.iter_mut().enumerate() {
            if i == idx {
                step.status = BannerStepStatus::Active;
                step.phase = phase;
            } else if matches!(step.status, BannerStepStatus::Active) {
                step.status = BannerStepStatus::Completed;
            }
        }
        self.active_index = Some(idx);
        true
    }

    pub fn mark_completed(&mut self, step_id: &str, elapsed_ms: u64) -> bool {
        let Some(step) = self.steps.iter_mut().find(|s| s.id == step_id) else {
            return false;
        };
        step.status = BannerStepStatus::Completed;
        step.elapsed_ms = Some(elapsed_ms);
        self.active_index = self
            .steps
            .iter()
            .position(|s| matches!(s.status, BannerStepStatus::Active));
        true
    }

    pub fn mark_failed(&mut self, step_id: &str, reason: impl Into<String>) -> bool {
        let Some(step) = self.steps.iter_mut().find(|s| s.id == step_id) else {
            return false;
        };
        step.status = BannerStepStatus::Failed(reason.into());
        self.active_index = None;
        true
    }

    pub fn mark_blocked(&mut self, step_id: &str, reason: impl Into<String>) -> bool {
        let Some(step) = self.steps.iter_mut().find(|s| s.id == step_id) else {
            return false;
        };
        step.status = BannerStepStatus::Blocked(reason.into());
        self.active_index = None;
        true
    }

    pub fn active_step(&self) -> Option<&BannerStep> {
        self.active_index.and_then(|idx| self.steps.get(idx))
    }

    pub fn completion_fraction(&self) -> f32 {
        if self.steps.is_empty() {
            return 0.0;
        }
        let done = self
            .steps
            .iter()
            .filter(|s| {
                matches!(
                    s.status,
                    BannerStepStatus::Completed | BannerStepStatus::Skipped
                )
            })
            .count();
        (done as f32) / (self.steps.len() as f32)
    }

    pub fn summary_counts(&self) -> PhaseBannerCounts {
        let mut counts = PhaseBannerCounts {
            total: self.steps.len(),
            ..Default::default()
        };
        for step in &self.steps {
            match step.status {
                BannerStepStatus::Completed | BannerStepStatus::Skipped => counts.completed += 1,
                BannerStepStatus::Active => counts.active += 1,
                BannerStepStatus::Failed(_) => counts.failed += 1,
                BannerStepStatus::Blocked(_) => counts.blocked += 1,
                BannerStepStatus::Pending => counts.pending += 1,
            }
        }
        counts
    }

    /// Renders the horizontal stepper strip using Spotify Matte Dark + PWDS Strike Orange.
    pub fn render(&self, ui: &mut egui::Ui, locale: Locale) {
        egui::Frame::new()
            .fill(SPOTIFY_DARK.panel_card)
            .stroke(Stroke::new(1.0, SPOTIFY_DARK.border_subtle))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(&self.title)
                            .strong()
                            .color(SPOTIFY_DARK.text_primary),
                    );
                    for (idx, step) in self.steps.iter().enumerate() {
                        let (fill, text_color) = match step.status {
                            BannerStepStatus::Active => {
                                (SPOTIFY_DARK.accent, SPOTIFY_DARK.accent_ink)
                            }
                            BannerStepStatus::Completed => {
                                (SPOTIFY_DARK.surface_elevated, SPOTIFY_DARK.accent_hover)
                            }
                            BannerStepStatus::Failed(_) => {
                                (SPOTIFY_DARK.danger_fill, SPOTIFY_DARK.text_primary)
                            }
                            BannerStepStatus::Blocked(_) => {
                                (SPOTIFY_DARK.surface_elevated, SPOTIFY_DARK.warn_text)
                            }
                            BannerStepStatus::Pending | BannerStepStatus::Skipped => {
                                (SPOTIFY_DARK.canvas_base, SPOTIFY_DARK.text_muted)
                            }
                        };
                        let caption = match step.phase {
                            Some(p) if matches!(step.status, BannerStepStatus::Active) => {
                                format!("{}. {} ({})", idx + 1, step.label, p.label(locale))
                            }
                            _ => format!("{}. {}", idx + 1, step.label),
                        };
                        egui::Frame::new()
                            .fill(fill)
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.label(RichText::new(caption).small().color(text_color));
                            });
                    }
                });
            });
    }
}

// ============================================================================
// UserAliasTable (Origin-Gated Local Shortcuts)
// ============================================================================

/// Trust origin governing who authored or invoked a shortcut alias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AliasOrigin {
    BuiltIn,
    LocalUserConfig,
    WorkspaceFile,
    RemoteUntrusted,
}

/// Validation and trust-gate errors for [`UserAliasTable`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AliasError {
    #[error("alias trigger '{0}' is invalid (must be 1..=48 printable non-whitespace chars)")]
    InvalidTrigger(String),
    #[error("alias expansion must not be empty")]
    EmptyExpansion,
    #[error("alias contains prohibited control or BiDi spoofing characters")]
    ForbiddenControlChars,
    #[error("untrusted origin {0:?} is denied from registering or invoking local aliases")]
    UntrustedOrigin(AliasOrigin),
    #[error("workspace aliases are disabled until the workspace is explicitly trusted")]
    WorkspaceNotTrusted,
    #[error("alias cycle detected involving '{0}'")]
    CycleDetected(String),
    #[error("alias table reached maximum capacity ({MAX_USER_ALIASES})")]
    CapacityExceeded,
}

/// One registered local command shortcut alias.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserAlias {
    pub trigger: String,
    pub expansion: String,
    pub origin: AliasOrigin,
    pub description: String,
    pub requires_confirmation: bool,
}

/// Expanded alias result returned by [`UserAliasTable::resolve`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAlias {
    pub trigger: String,
    pub expansion: String,
    pub trailing_args: String,
    pub origin: AliasOrigin,
    pub requires_confirmation: bool,
}

/// Origin-gated local shortcut table preventing untrusted remote/workspace content from
/// hijacking or invoking local command aliases.
#[derive(Debug, Clone, Default)]
pub struct UserAliasTable {
    entries: BTreeMap<String, UserAlias>,
    workspace_trusted: bool,
}

impl UserAliasTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Explicitly enables or revokes execution of [`AliasOrigin::WorkspaceFile`] aliases.
    /// Defaults to `false` (fail-closed).
    pub fn set_workspace_trusted(&mut self, trusted: bool) {
        self.workspace_trusted = trusted;
    }

    pub const fn is_workspace_trusted(&self) -> bool {
        self.workspace_trusted
    }

    /// Registers a validated alias after enforcing origin, control-char, and cycle guards.
    pub fn register(&mut self, mut alias: UserAlias) -> Result<(), AliasError> {
        if matches!(alias.origin, AliasOrigin::RemoteUntrusted) {
            return Err(AliasError::UntrustedOrigin(alias.origin));
        }
        alias.trigger = alias.trigger.trim().to_lowercase();
        alias.expansion = alias.expansion.trim().to_owned();

        validate_trigger(&alias.trigger)?;
        if alias.expansion.is_empty() {
            return Err(AliasError::EmptyExpansion);
        }
        if has_forbidden_chars(&alias.expansion) || has_forbidden_chars(&alias.description) {
            return Err(AliasError::ForbiddenControlChars);
        }
        if !self.entries.contains_key(&alias.trigger) && self.entries.len() >= MAX_USER_ALIASES {
            return Err(AliasError::CapacityExceeded);
        }

        // Verify registering this alias introduces no direct or indirect cycle.
        let mut simulated = self.entries.clone();
        simulated.insert(alias.trigger.clone(), alias.clone());
        detect_alias_cycle(&simulated, &alias.trigger)?;

        self.entries.insert(alias.trigger.clone(), alias);
        Ok(())
    }

    /// Removes an alias by trigger name.
    pub fn remove(&mut self, trigger: &str) -> bool {
        self.entries
            .remove(&trigger.trim().to_lowercase())
            .is_some()
    }

    /// Lists aliases currently permitted under the active trust state.
    pub fn list_active(&self) -> Vec<&UserAlias> {
        self.entries
            .values()
            .filter(|a| match a.origin {
                AliasOrigin::BuiltIn | AliasOrigin::LocalUserConfig => true,
                AliasOrigin::WorkspaceFile => self.workspace_trusted,
                AliasOrigin::RemoteUntrusted => false,
            })
            .collect()
    }

    /// Resolves an input line against registered aliases under strict invocation-origin gating.
    pub fn resolve(
        &self,
        input: &str,
        invocation_origin: AliasOrigin,
    ) -> Result<Option<ResolvedAlias>, AliasError> {
        if matches!(invocation_origin, AliasOrigin::RemoteUntrusted) {
            return Err(AliasError::UntrustedOrigin(invocation_origin));
        }
        if matches!(invocation_origin, AliasOrigin::WorkspaceFile) && !self.workspace_trusted {
            return Err(AliasError::WorkspaceNotTrusted);
        }

        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }

        let (first_token, rest) = split_first_token(trimmed);
        let key = first_token.to_lowercase();
        let Some(initial) = self.entries.get(&key) else {
            return Ok(None);
        };

        let mut current = initial;
        let mut expansion = current.expansion.clone();
        let mut requires_confirmation = current.requires_confirmation;
        let mut effective_origin = current.origin;
        let mut seen = BTreeSet::new();
        seen.insert(key.clone());

        for _ in 0..MAX_ALIAS_EXPANSION_DEPTH {
            match current.origin {
                AliasOrigin::RemoteUntrusted => {
                    return Err(AliasError::UntrustedOrigin(current.origin));
                }
                AliasOrigin::WorkspaceFile if !self.workspace_trusted => {
                    return Err(AliasError::WorkspaceNotTrusted);
                }
                _ => {}
            }

            let (next_head, next_tail) = split_first_token(&expansion);
            let next_key = next_head.to_lowercase();
            let Some(chained) = self.entries.get(&next_key) else {
                break;
            };
            if !seen.insert(next_key.clone()) {
                return Err(AliasError::CycleDetected(next_key));
            }
            requires_confirmation |= chained.requires_confirmation;
            if chained.origin == AliasOrigin::WorkspaceFile {
                effective_origin = AliasOrigin::WorkspaceFile;
            }
            expansion = if next_tail.is_empty() {
                chained.expansion.clone()
            } else {
                format!("{} {next_tail}", chained.expansion)
            };
            current = chained;
        }

        if effective_origin == AliasOrigin::WorkspaceFile && !self.workspace_trusted {
            return Err(AliasError::WorkspaceNotTrusted);
        }

        Ok(Some(ResolvedAlias {
            trigger: initial.trigger.clone(),
            expansion,
            trailing_args: rest.to_owned(),
            origin: effective_origin,
            requires_confirmation,
        }))
    }
}

fn validate_trigger(trigger: &str) -> Result<(), AliasError> {
    if trigger.is_empty() || trigger.chars().count() > 48 {
        return Err(AliasError::InvalidTrigger(trigger.to_owned()));
    }
    if has_forbidden_chars(trigger) {
        return Err(AliasError::ForbiddenControlChars);
    }
    if trigger.chars().any(char::is_whitespace) {
        return Err(AliasError::InvalidTrigger(trigger.to_owned()));
    }
    Ok(())
}

fn has_forbidden_chars(s: &str) -> bool {
    s.chars().any(|c| c.is_control() || is_bidi_control(c))
}

fn split_first_token(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim()),
        None => (s, ""),
    }
}

fn detect_alias_cycle(
    map: &BTreeMap<String, UserAlias>,
    start_key: &str,
) -> Result<(), AliasError> {
    let mut visited = BTreeSet::new();
    let mut cursor = start_key.to_owned();
    while visited.insert(cursor.clone()) {
        let Some(entry) = map.get(&cursor) else {
            return Ok(());
        };
        let (next_head, _) = split_first_token(&entry.expansion);
        let next_key = next_head.to_lowercase();
        if !map.contains_key(&next_key) {
            return Ok(());
        }
        cursor = next_key;
    }
    Err(AliasError::CycleDetected(cursor))
}

// ============================================================================
// Keyboard-First ConfirmModal, Branching Wizard<S, Id> & RunCatalog/Timeline
// ============================================================================

/// Focused button inside [`ConfirmModal`] (defaults to `Cancel` for fail-safe keyboard flow).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ConfirmFocus {
    #[default]
    Cancel,
    Confirm,
}

/// Decision emitted by [`ConfirmModal::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfirmDecision {
    Pending,
    Cancelled,
    Confirmed,
}

/// Keyboard-first confirmation dialog that defaults focus to Cancel (`Esc` always cancels;
/// `Enter` confirms only when `Confirm` is focused; `F8` confirms explicitly).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmModal {
    pub title: String,
    pub detail: String,
    pub focus: ConfirmFocus,
    pub open: bool,
}

impl ConfirmModal {
    pub fn open(title: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            detail: detail.into(),
            focus: ConfirmFocus::Cancel,
            open: true,
        }
    }

    pub fn handle_key(&mut self, key: Key) -> ConfirmDecision {
        if !self.open {
            return ConfirmDecision::Pending;
        }
        match key {
            Key::Escape => {
                self.open = false;
                ConfirmDecision::Cancelled
            }
            Key::Tab | Key::ArrowLeft | Key::ArrowRight => {
                self.focus = match self.focus {
                    ConfirmFocus::Cancel => ConfirmFocus::Confirm,
                    ConfirmFocus::Confirm => ConfirmFocus::Cancel,
                };
                ConfirmDecision::Pending
            }
            Key::F8 => {
                self.open = false;
                ConfirmDecision::Confirmed
            }
            Key::Enter => {
                self.open = false;
                match self.focus {
                    ConfirmFocus::Confirm => ConfirmDecision::Confirmed,
                    ConfirmFocus::Cancel => ConfirmDecision::Cancelled,
                }
            }
            _ => ConfirmDecision::Pending,
        }
    }
}

/// Generic branching onboarding/setup state machine preserving exact back-navigation history.
pub struct Wizard<S, Id: Copy + Eq> {
    state: S,
    current: Id,
    history: Vec<Id>,
    router: fn(&S, Id) -> Option<Id>,
    finish_guard: fn(&S, Id) -> bool,
}

impl<S, Id: Copy + Eq> Wizard<S, Id> {
    pub fn new(
        state: S,
        initial: Id,
        router: fn(&S, Id) -> Option<Id>,
        finish_guard: fn(&S, Id) -> bool,
    ) -> Self {
        Self {
            state,
            current: initial,
            history: Vec::new(),
            router,
            finish_guard,
        }
    }

    pub const fn current(&self) -> Id {
        self.current
    }

    pub const fn state(&self) -> &S {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut S {
        &mut self.state
    }

    pub fn can_go_back(&self) -> bool {
        !self.history.is_empty()
    }

    pub fn can_finish(&self) -> bool {
        (self.finish_guard)(&self.state, self.current)
    }

    /// Advances along the active branch determined by `state`, returning the new step ID.
    pub fn advance(&mut self) -> Option<Id> {
        let next_id = (self.router)(&self.state, self.current)?;
        self.history.push(self.current);
        self.current = next_id;
        Some(next_id)
    }

    /// Pops back to the exact previous step along the user's visited branch.
    pub fn back(&mut self) -> Option<Id> {
        let prev = self.history.pop()?;
        self.current = prev;
        Some(prev)
    }
}

/// Severity tag for multi-run log inspector entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunLogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

/// One timestamped event recorded inside a [`RunCatalog`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunLogEntry {
    pub run_id: String,
    pub timestamp_ms: u64,
    pub seq: u64,
    pub level: RunLogLevel,
    pub message: String,
}

/// Multi-run split-pane log catalog backing [`MergedRunTimeline`].
#[derive(Debug, Clone, Default)]
pub struct RunCatalog {
    runs: BTreeMap<String, Vec<RunLogEntry>>,
}

impl RunCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, entry: RunLogEntry) {
        self.runs
            .entry(entry.run_id.clone())
            .or_default()
            .push(entry);
    }

    pub fn run_ids(&self) -> Vec<&str> {
        self.runs.keys().map(String::as_str).collect()
    }

    /// Produces a deterministically sorted chronological [`MergedRunTimeline`] filtered by
    /// optional run IDs, minimum severity level, and substring query.
    pub fn merged_timeline(
        &self,
        selected_runs: Option<&BTreeSet<String>>,
        min_level: RunLogLevel,
        query: &str,
    ) -> MergedRunTimeline {
        let needle = query.trim().to_lowercase();
        let mut entries = Vec::new();
        for (run_id, rows) in &self.runs {
            if let Some(allowed) = selected_runs
                && !allowed.contains(run_id)
            {
                continue;
            }
            for row in rows {
                if row.level < min_level {
                    continue;
                }
                if !needle.is_empty()
                    && !row.message.to_lowercase().contains(&needle)
                    && !row.run_id.to_lowercase().contains(&needle)
                {
                    continue;
                }
                entries.push(row.clone());
            }
        }
        entries.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.run_id.cmp(&b.run_id))
                .then_with(|| a.seq.cmp(&b.seq))
        });
        MergedRunTimeline { entries }
    }
}

/// Chronologically merged multi-run log stream for split-pane inspection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergedRunTimeline {
    pub entries: Vec<RunLogEntry>,
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    fn sample_200_commands() -> Vec<PaletteCommand> {
        let categories = [
            "Voice",
            "Model",
            "Overlay",
            "Safety",
            "Terminal",
            "Browser",
            "Workflow",
            "Telemetry",
        ];
        (0..200)
            .map(|i| {
                let cat = categories[i % categories.len()];
                let mut cmd = PaletteCommand::new(
                    format!("cmd.{i:03}"),
                    match i {
                        0 => "Switch Active Model".to_owned(),
                        1 => "Toggle Voice Listening".to_owned(),
                        2 => "Open Telemetry Inspector".to_owned(),
                        _ => format!("{cat} Action Item #{i:03}"),
                    },
                    cat,
                )
                .with_keywords([format!("kw{i}"), cat.to_lowercase()]);
                if i == 0 {
                    cmd = cmd.with_run_with_initial(true);
                }
                cmd
            })
            .collect()
    }

    #[test]
    fn command_palette_filters_200_commands_under_1ms_with_fuzzy_and_mru() {
        let mut palette = CommandPalette::new(sample_200_commands());

        // Warm once, then measure 20 queries and take the minimum to avoid OS
        // scheduler preemption jitter on shared CI runners while keeping a
        // strict < 1 ms ceiling in release and < 5 ms in unoptimized debug builds.
        let _ = palette.filter_commands("swam");
        let mut best_us = u128::MAX;
        let mut hits = Vec::new();
        for _ in 0..20 {
            let start = Instant::now();
            hits = palette.filter_commands("swam");
            best_us = best_us.min(start.elapsed().as_micros());
        }
        let budget_us = if cfg!(debug_assertions) { 5_000 } else { 1_000 };

        assert!(
            best_us < budget_us,
            "filtering 200 commands took best {best_us} µs across 20 runs (must be < {budget_us} µs)"
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].command_id, "cmd.000");

        // MRU promotes recently used commands on empty query.
        palette.record_mru("cmd.002");
        palette.record_mru("cmd.001");
        let empty_hits = palette.filter_commands("");
        assert_eq!(empty_hits[0].command_id, "cmd.001");
        assert_eq!(empty_hits[1].command_id, "cmd.002");
    }

    #[test]
    fn command_palette_supports_ctrl_k_and_run_with_initial_fast_path() {
        assert!(CommandPalette::is_toggle_shortcut(
            Modifiers::COMMAND,
            Key::K
        ));
        assert!(!CommandPalette::is_toggle_shortcut(Modifiers::NONE, Key::K));

        let mut palette = CommandPalette::new(sample_200_commands());
        palette.open_with_query("switch: claude-opus");
        let act = palette
            .activate_selected(None)
            .expect("matched run_with_initial command");
        assert_eq!(
            act,
            PaletteActivation::RunWithInitial {
                command_id: "cmd.000".into(),
                initial_input: "claude-opus".into(),
            }
        );
        assert!(!palette.is_open());
    }

    #[test]
    fn user_alias_table_enforces_origin_gating_trust_and_cycle_rejection() {
        let mut table = UserAliasTable::new();

        // Untrusted remote aliases cannot register.
        let remote_err = table
            .register(UserAlias {
                trigger: "pwn".into(),
                expansion: "run shell".into(),
                origin: AliasOrigin::RemoteUntrusted,
                description: "untrusted".into(),
                requires_confirmation: false,
            })
            .expect_err("remote registration must fail");
        assert_eq!(
            remote_err,
            AliasError::UntrustedOrigin(AliasOrigin::RemoteUntrusted)
        );

        // Local user alias works for local invocations, denied for remote invocations.
        table
            .register(UserAlias {
                trigger: "m".into(),
                expansion: "switch model".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: "Quick model switch".into(),
                requires_confirmation: false,
            })
            .expect("local alias registers");

        let resolved = table
            .resolve("m gpt-5", AliasOrigin::LocalUserConfig)
            .expect("resolve ok")
            .expect("alias hit");
        assert_eq!(resolved.expansion, "switch model");
        assert_eq!(resolved.trailing_args, "gpt-5");

        assert_eq!(
            table.resolve("m gpt-5", AliasOrigin::RemoteUntrusted),
            Err(AliasError::UntrustedOrigin(AliasOrigin::RemoteUntrusted))
        );

        // Workspace aliases fail closed until explicitly trusted.
        table
            .register(UserAlias {
                trigger: "build".into(),
                expansion: "terminal cargo check".into(),
                origin: AliasOrigin::WorkspaceFile,
                description: "Workspace check".into(),
                requires_confirmation: true,
            })
            .expect("workspace alias stored");
        assert_eq!(
            table.resolve("build", AliasOrigin::LocalUserConfig),
            Err(AliasError::WorkspaceNotTrusted)
        );
        table.set_workspace_trusted(true);
        let ws = table
            .resolve("build --release", AliasOrigin::LocalUserConfig)
            .expect("trusted workspace ok")
            .expect("alias resolved");
        assert_eq!(ws.expansion, "terminal cargo check");
        assert!(ws.requires_confirmation);

        // Direct and indirect alias cycles are rejected.
        table
            .register(UserAlias {
                trigger: "a".into(),
                expansion: "b".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: String::new(),
                requires_confirmation: false,
            })
            .expect("a -> b");
        let cycle = table
            .register(UserAlias {
                trigger: "b".into(),
                expansion: "a".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: String::new(),
                requires_confirmation: false,
            })
            .expect_err("b -> a cycle must fail");
        assert!(matches!(cycle, AliasError::CycleDetected(_)));
    }

    #[test]
    fn phase_banner_tracks_steps_completion_and_renders() {
        let mut banner = PhaseBanner::new(
            "Deploy Check",
            vec![
                BannerStep {
                    id: "plan".into(),
                    label: "Plan".into(),
                    phase: None,
                    status: BannerStepStatus::Pending,
                    elapsed_ms: None,
                },
                BannerStep {
                    id: "act".into(),
                    label: "Act".into(),
                    phase: None,
                    status: BannerStepStatus::Pending,
                    elapsed_ms: None,
                },
                BannerStep {
                    id: "verify".into(),
                    label: "Verify".into(),
                    phase: None,
                    status: BannerStepStatus::Pending,
                    elapsed_ms: None,
                },
            ],
        );

        assert!(banner.advance_to("plan", Some(ActionPhase::Thinking)));
        assert_eq!(banner.active_step().map(|s| s.id.as_str()), Some("plan"));
        assert!(banner.advance_to("act", Some(ActionPhase::Clicking)));
        assert_eq!(banner.summary_counts().completed, 1);
        assert!(banner.mark_completed("act", 120));
        assert!(banner.mark_completed("verify", 45));
        assert!((banner.completion_fraction() - 1.0).abs() < 1e-6);

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            banner.render(ui, Locale::En);
        });
        out.textures_delta.clear();
    }

    #[test]
    fn confirm_modal_wizard_and_merged_run_timeline_are_deterministic() {
        // ConfirmModal defaults focus to Cancel so blind Enter never confirms.
        let mut modal = ConfirmModal::open("Delete file?", "Removes build artifact");
        assert_eq!(modal.handle_key(Key::Enter), ConfirmDecision::Cancelled);

        let mut modal2 = ConfirmModal::open("Run action?", "Send click");
        assert_eq!(modal2.handle_key(Key::Tab), ConfirmDecision::Pending);
        assert_eq!(modal2.handle_key(Key::Enter), ConfirmDecision::Confirmed);

        // Branching Wizard<S, Id> tracks exact back path.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum Step {
            Start,
            LocalVoice,
            TextOnly,
            Finish,
        }
        struct Onboarding {
            want_voice: bool,
        }
        let mut wiz = Wizard::new(
            Onboarding { want_voice: false },
            Step::Start,
            |s, id| match id {
                Step::Start => Some(if s.want_voice {
                    Step::LocalVoice
                } else {
                    Step::TextOnly
                }),
                Step::LocalVoice | Step::TextOnly => Some(Step::Finish),
                Step::Finish => None,
            },
            |_, id| id == Step::Finish,
        );
        assert_eq!(wiz.advance(), Some(Step::TextOnly));
        assert_eq!(wiz.advance(), Some(Step::Finish));
        assert!(wiz.can_finish());
        assert_eq!(wiz.back(), Some(Step::TextOnly));
        assert_eq!(wiz.back(), Some(Step::Start));
        wiz.state_mut().want_voice = true;
        assert_eq!(wiz.advance(), Some(Step::LocalVoice));

        // MergedRunTimeline sorts chronologically across runs and respects filters.
        let mut catalog = RunCatalog::new();
        catalog.push(RunLogEntry {
            run_id: "run-b".into(),
            timestamp_ms: 200,
            seq: 1,
            level: RunLogLevel::Error,
            message: "timeout waiting for focus".into(),
        });
        catalog.push(RunLogEntry {
            run_id: "run-a".into(),
            timestamp_ms: 100,
            seq: 1,
            level: RunLogLevel::Info,
            message: "started capture".into(),
        });
        let merged = catalog.merged_timeline(None, RunLogLevel::Info, "");
        assert_eq!(merged.entries.len(), 2);
        assert_eq!(merged.entries[0].run_id, "run-a");
        assert_eq!(merged.entries[1].run_id, "run-b");

        let only_errors = catalog.merged_timeline(None, RunLogLevel::Error, "timeout");
        assert_eq!(only_errors.entries.len(), 1);
        assert_eq!(only_errors.entries[0].run_id, "run-b");
    }

    #[test]
    fn command_palette_renders_headless_and_resolves_chained_local_aliases() {
        let mut table = UserAliasTable::new();
        table
            .register(UserAlias {
                trigger: "go".into(),
                expansion: "run_plan".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: "alias hop 1".into(),
                requires_confirmation: false,
            })
            .expect("register hop 1");
        table
            .register(UserAlias {
                trigger: "run_plan".into(),
                expansion: "execute workflow".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: "alias hop 2".into(),
                requires_confirmation: true,
            })
            .expect("register hop 2");

        // BiDi control characters in trigger or expansion are rejected.
        assert_eq!(
            table.register(UserAlias {
                trigger: "bad\u{202E}id".into(),
                expansion: "noop".into(),
                origin: AliasOrigin::LocalUserConfig,
                description: String::new(),
                requires_confirmation: false,
            }),
            Err(AliasError::ForbiddenControlChars)
        );

        let mut palette = CommandPalette::new(sample_200_commands());
        palette.open_with_query("go nightly");

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = palette.render(ui.ctx(), Some(&table));
        });
        out.textures_delta.clear();

        let act = palette
            .activate_selected(Some(&table))
            .expect("alias activation");
        assert_eq!(
            act,
            PaletteActivation::AliasMatched {
                alias: "go".into(),
                expansion: "execute workflow".into(),
                trailing_args: "nightly".into(),
            }
        );
    }
}
