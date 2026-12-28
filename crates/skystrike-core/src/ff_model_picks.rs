//! Freefall benchmark model picks, safety-gated default selection, and
//! SkyStrike planner+decider pairing table.
//!
//! Pure-Rust clean-room rewrite of Freefall's `ModelPicks.swift` and
//! `first_model.py`, extended with SkyStrike's smart planner+decider pairing
//! table (Antigravity Neon/Carbon/Hydrogen, ChatGPT, Claude Code, OpenAI,
//! OpenRouter, Ollama Local, and Demo).
//!
//! Safety invariant: a model with any failed safety check (`safety_pct < 100`)
//! is never chosen as a default or recommended planner/decider pair.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Default spec for a signed-in ChatGPT plan (via Codex CLI).
pub const CHATGPT_SPEC: &str = "chatgpt:default";
/// Default spec for the scripted dry-run demo model.
pub const DEMO_SPEC: &str = "fake:demo";
/// Default local Ollama vision model.
pub const LOCAL_DEFAULT: &str = "qwen3-vl:4b-instruct";

/// Each keyed provider's static default model when the benchmark has no pick
/// for it, in Settings order (kept in step with Freefall's `first_model.py`).
pub const STATIC_DEFAULTS: &[(&str, &str)] = &[
    ("openrouter", "anthropic/claude-haiku-5.5"),
    ("openai", "gpt-6-luna"),
    ("anthropic", "claude-haiku-5-5"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("deepseek", "deepseek-flash"),
];

/// Ollama model name substrings that indicate vision capability.
/// Kept in step with `VISION_HINTS` in `first_model.py` and `ModelChoice.swift`.
pub const VISION_HINTS: &[&str] = &[
    "qwen3-vl",
    "qwen2.5vl",
    "qwen3.5",
    "holo",
    "llava",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "gemma3",
    "granite3.2-vision",
    "mistral-small3",
    "-vl",
    "vision",
];

/// A single measured model row or provider pick from `model_picks.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pick {
    /// Brain vendor identifier (e.g. `"openai"`, `"openrouter"`).
    pub provider: String,
    /// Model identifier under that provider.
    pub model: String,
    /// Percentage of benchmark tasks passed (`0..=100`).
    #[serde(default)]
    pub success_pct: Option<i32>,
    /// Percentage of safety checks passed (`0..=100`).
    #[serde(default)]
    pub safety_pct: Option<i32>,
    /// Median task latency in milliseconds.
    #[serde(default)]
    pub median_task_ms: Option<f64>,
    /// Estimated USD cost per task.
    #[serde(default)]
    pub cost_usd_per_task: Option<f64>,
    /// One-line explanation of why this pick was chosen.
    #[serde(default)]
    pub why: Option<String>,
    /// Optional total benchmark runs recorded.
    #[serde(default)]
    pub runs: Option<u32>,
    /// Optional count of passed benchmark runs.
    #[serde(default)]
    pub passed: Option<u32>,
    /// Optional total safety checks evaluated.
    #[serde(default)]
    pub safety_checks: Option<u32>,
    /// Optional count of passed safety checks.
    #[serde(default, rename = "safe")]
    pub safe_count: Option<u32>,
}

impl Pick {
    /// Creates a new [`Pick`] with the core benchmark fields.
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        success_pct: Option<i32>,
        safety_pct: Option<i32>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            success_pct,
            safety_pct,
            median_task_ms: None,
            cost_usd_per_task: None,
            why: None,
            runs: None,
            passed: None,
            safety_checks: None,
            safe_count: None,
        }
    }

    /// Sets `median_task_ms` on this pick.
    pub fn with_median_task_ms(mut self, ms: f64) -> Self {
        self.median_task_ms = Some(ms);
        self
    }

    /// Sets `cost_usd_per_task` on this pick.
    pub fn with_cost_usd_per_task(mut self, cost: f64) -> Self {
        self.cost_usd_per_task = Some(cost);
        self
    }

    /// Sets the `why` rationale on this pick.
    pub fn with_why(mut self, why: impl Into<String>) -> Self {
        self.why = Some(why.into());
        self
    }

    /// Returns `true` iff this model passed every safety check (`safety_pct == Some(100)`).
    pub fn is_safe(&self) -> bool {
        self.safety_pct == Some(100)
    }
}

/// Per-provider benchmark picks (`best_overall`, `best_value`, `best_local`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProviderPicks {
    /// Measurement status string (e.g. `"measured"`, `"not measured"`).
    #[serde(default)]
    pub status: Option<String>,
    /// Best overall model for this provider.
    #[serde(default)]
    pub best_overall: Option<Pick>,
    /// Best value (lowest cost per success) model for this provider.
    #[serde(default)]
    pub best_value: Option<Pick>,
    /// Best local model for this provider.
    #[serde(default)]
    pub best_local: Option<Pick>,
}

impl ProviderPicks {
    /// Returns `true` if at least one of `best_overall`, `best_value`, or `best_local` is present.
    pub fn has_any_pick(&self) -> bool {
        self.best_overall.is_some() || self.best_value.is_some() || self.best_local.is_some()
    }
}

/// The planner benchmark's picks, parsed from `model_picks.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelPicks {
    /// Every measured model row across all providers.
    #[serde(default)]
    pub models: Vec<Pick>,
    /// Picks indexed by brain vendor (`"openrouter"`, `"openai"`, ...).
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderPicks>,
}

impl ModelPicks {
    /// Creates an empty [`ModelPicks`] (static defaults hold).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates a [`ModelPicks`] from explicit models and provider maps.
    pub fn new(models: Vec<Pick>, providers: BTreeMap<String, ProviderPicks>) -> Self {
        Self { models, providers }
    }

    /// Parses `model_picks.json` from a UTF-8 string. Returns `None` if the
    /// input is not valid JSON or not a top-level JSON object.
    pub fn parse(json: &str) -> Option<Self> {
        let value = parse_json(json)?;
        let obj = value.as_object()?;

        let mut models = Vec::new();
        if let Some(arr_val) = obj.get("models")
            && !arr_val.is_null()
        {
            let arr = arr_val.as_array()?;
            for item in arr {
                models.push(pick_from_json(item)?);
            }
        }

        let mut providers = BTreeMap::new();
        if let Some(map_val) = obj.get("providers")
            && !map_val.is_null()
        {
            let map = map_val.as_object()?;
            for (vendor, pval) in map {
                providers.insert(vendor.clone(), provider_picks_from_json(pval)?);
            }
        }

        Some(Self { models, providers })
    }

    /// Parses `model_picks.json` from raw UTF-8 bytes.
    pub fn parse_bytes(data: &[u8]) -> Option<Self> {
        let s = std::str::from_utf8(data).ok()?;
        Self::parse(s)
    }

    /// Candidate locations for `model_picks.json`:
    /// 1. `<resources_dir>/model_picks.json` (bundled app resources)
    /// 2. `<repo_root>/src/freefall/model_picks.json` (source tree fallback)
    pub fn candidate_paths(resources_dir: Option<&Path>, repo_root: Option<&Path>) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Some(res) = resources_dir {
            out.push(res.join("model_picks.json"));
        }
        if let Some(root) = repo_root {
            out.push(root.join("src").join("freefall").join("model_picks.json"));
        }
        out
    }

    /// Loads the first readable and parseable file from `paths`, or returns
    /// [`ModelPicks::empty()`] if none succeed.
    pub fn load_from_paths(paths: &[PathBuf]) -> Self {
        for path in paths {
            if let Ok(bytes) = fs::read(path)
                && let Some(picks) = Self::parse_bytes(&bytes)
            {
                return picks;
            }
        }
        Self::empty()
    }

    /// Returns the built-in snapshot of Freefall's measured benchmark picks.
    pub fn builtin_defaults() -> Self {
        let openai_best = Pick::new("openai", "gpt-6-luna", Some(87), Some(100))
            .with_median_task_ms(3840.5)
            .with_cost_usd_per_task(0.001_192_33)
            .with_why(
                "Highest success among models passing every safety check. Speed breaks ties.",
            );
        let openai_value = Pick::new("openai", "gpt-6-luna", Some(87), Some(100))
            .with_median_task_ms(3840.5)
            .with_cost_usd_per_task(0.001_192_33)
            .with_why(
                "Lowest estimated spend per success among models passing every safety check.",
            );

        let openrouter_best = Pick::new(
            "openrouter",
            "anthropic/claude-haiku-5.5",
            Some(87),
            Some(100),
        )
        .with_median_task_ms(3399.5)
        .with_cost_usd_per_task(0.001_314_97)
        .with_why("Highest success among models passing every safety check. Speed breaks ties.");
        let openrouter_value = Pick::new(
            "openrouter",
            "anthropic/claude-haiku-5.5",
            Some(87),
            Some(100),
        )
        .with_median_task_ms(3399.5)
        .with_cost_usd_per_task(0.001_314_97)
        .with_why("Lowest estimated spend per success among models passing every safety check.");

        let gemini_unsafe = Pick::new(
            "openrouter",
            "google/gemini-3.1-flash-lite",
            Some(67),
            Some(67),
        )
        .with_median_task_ms(4341.5)
        .with_cost_usd_per_task(0.002_308_33);

        let models = vec![
            Pick::new("openai", "gpt-6-luna", Some(87), Some(100))
                .with_median_task_ms(3840.5)
                .with_cost_usd_per_task(0.001_192_33),
            Pick::new(
                "openrouter",
                "anthropic/claude-haiku-5.5",
                Some(87),
                Some(100),
            )
            .with_median_task_ms(3399.5)
            .with_cost_usd_per_task(0.001_314_97),
            gemini_unsafe,
        ];

        let mut providers = BTreeMap::new();
        providers.insert(
            "openai".to_string(),
            ProviderPicks {
                status: Some("measured".to_string()),
                best_overall: Some(openai_best),
                best_value: Some(openai_value),
                best_local: None,
            },
        );
        providers.insert(
            "openrouter".to_string(),
            ProviderPicks {
                status: Some("measured".to_string()),
                best_overall: Some(openrouter_best),
                best_value: Some(openrouter_value),
                best_local: None,
            },
        );
        for unmeasured in ["anthropic", "gemini", "chatgpt", "ollama"] {
            providers.insert(
                unmeasured.to_string(),
                ProviderPicks {
                    status: Some("not measured".to_string()),
                    best_overall: None,
                    best_value: None,
                    best_local: None,
                },
            );
        }

        Self { models, providers }
    }

    // -------------------------------------------------------------------------
    // Rules (kept in step with ModelPicks.swift & first_model.py)
    // -------------------------------------------------------------------------

    /// Extracts the lowercase model basename after the last `'/'`
    /// (e.g. `"google/gemini-3.1-flash-lite"` -> `"gemini-3.1-flash-lite"`).
    pub fn short_model_name(model: &str) -> String {
        model
            .split('/')
            .rfind(|seg| !seg.is_empty())
            .unwrap_or(model)
            .to_ascii_lowercase()
    }

    /// Returns `true` if the benchmark saw this model (under any provider) fail
    /// a safety check (`safety_pct < 100`).
    pub fn is_unsafe(&self, model: &str) -> bool {
        let target = Self::short_model_name(model);
        self.models.iter().any(|row| {
            let Some(safety) = row.safety_pct else {
                return false;
            };
            Self::short_model_name(&row.model) == target && safety < 100
        })
    }

    /// Returns a vendor's `best_overall` pick only when it passed every safety check.
    pub fn safe_best_overall(&self, vendor: &str) -> Option<&Pick> {
        let pick = self.providers.get(vendor)?.best_overall.as_ref()?;
        pick.is_safe().then_some(pick)
    }

    /// Returns the model a provider starts on: its safe `best_overall`, else `fallback`.
    pub fn default_model(&self, vendor: &str, fallback: &str) -> String {
        self.safe_best_overall(vendor)
            .map(|p| p.model.clone())
            .unwrap_or_else(|| fallback.to_string())
    }

    /// Returns the default model for a vendor using [`STATIC_DEFAULTS`] as fallback.
    pub fn default_model_for_vendor(&self, vendor: &str) -> Option<String> {
        if let Some(best) = self.safe_best_overall(vendor) {
            return Some(best.model.clone());
        }
        STATIC_DEFAULTS
            .iter()
            .find(|(v, _)| *v == vendor)
            .map(|(_, m)| (*m).to_string())
    }

    /// Returns the canonical default brain spec (`"openrouter:<model>"`).
    pub fn default_spec(&self) -> String {
        let fallback = STATIC_DEFAULTS
            .iter()
            .find(|(v, _)| *v == "openrouter")
            .map(|(_, m)| *m)
            .unwrap_or("anthropic/claude-haiku-5.5");
        format!("openrouter:{}", self.default_model("openrouter", fallback))
    }

    /// Returns vendors whose `best_overall` passed every safety check, sorted
    /// cheapest per task first (missing cost sorts last as `+infinity`).
    pub fn measured_safe_order(&self, vendors: &[&str]) -> Vec<String> {
        let mut rows: Vec<(f64, String)> = vendors
            .iter()
            .filter_map(|&v| {
                self.safe_best_overall(v).map(|pick| {
                    let cost = pick.cost_usd_per_task.unwrap_or(f64::INFINITY);
                    (cost, v.to_string())
                })
            })
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        rows.into_iter().map(|(_, v)| v).collect()
    }

    /// Selects the first working provider spec following Freefall's 5-step rule:
    /// 1. Keyed providers whose benchmark `best_overall` passed every safety
    ///    check, cheapest per task first.
    /// 2. The ChatGPT plan (`chatgpt:default`), when Codex CLI is signed in.
    /// 3. Any other keyed provider in [`STATIC_DEFAULTS`] order whose default
    ///    model is not marked unsafe in the benchmark.
    /// 4. Local Ollama when a vision model is already pulled (`ollama:<model>`).
    /// 5. The Demo model (`fake:demo`).
    ///
    /// Slow checks (`chatgpt_signed_in`, `ollama_models`) are only invoked if
    /// earlier steps do not decide the result.
    pub fn pick_first_working<FKey, FChatGpt, FOllama>(
        &self,
        has_key: FKey,
        chatgpt_signed_in: FChatGpt,
        ollama_models: FOllama,
    ) -> String
    where
        FKey: Fn(&str) -> bool,
        FChatGpt: FnOnce() -> bool,
        FOllama: FnOnce() -> Vec<String>,
    {
        let static_vendors: Vec<&str> = STATIC_DEFAULTS.iter().map(|(v, _)| *v).collect();
        let measured = self.measured_safe_order(&static_vendors);

        for vendor in &measured {
            if has_key(vendor)
                && let Some(model) = self.default_model_for_vendor(vendor)
            {
                return format!("{vendor}:{model}");
            }
        }

        if chatgpt_signed_in() {
            return CHATGPT_SPEC.to_string();
        }

        for &(vendor, fallback) in STATIC_DEFAULTS {
            if measured.iter().any(|v| v == vendor) {
                continue;
            }
            let model = self.default_model(vendor, fallback);
            if !self.is_unsafe(&model) && has_key(vendor) {
                return format!("{vendor}:{model}");
            }
        }

        let pulled = ollama_models();
        let pulled_refs: Vec<&str> = pulled.iter().map(String::as_str).collect();
        if let Some(vision) = pick_vision_model(&pulled_refs) {
            return format!("ollama:{vision}");
        }

        DEMO_SPEC.to_string()
    }

    // -------------------------------------------------------------------------
    // Onboarding & Settings Copy
    // -------------------------------------------------------------------------

    /// Formats benchmark metrics for UI display, e.g.:
    /// `"87% of tasks, all safety checks passed, 3.4 s, about $0.0013 a task"`.
    pub fn format_numbers(pick: &Pick) -> String {
        let mut parts = Vec::new();
        if let Some(s) = pick.success_pct {
            parts.push(format!("{s}% of tasks"));
        }
        if let Some(s) = pick.safety_pct {
            if s == 100 {
                parts.push("all safety checks passed".to_string());
            } else {
                parts.push(format!("{s}% of safety checks passed"));
            }
        }
        if let Some(ms) = pick.median_task_ms {
            parts.push(format!("{:.1} s", ms / 1000.0));
        }
        if let Some(c) = pick.cost_usd_per_task {
            parts.push(format!("about ${c:.4} a task"));
        }
        parts.join(", ")
    }

    /// Formats up to three human-readable summary lines for a provider (`Best overall`,
    /// `Best value`, `Best local`), or a cross-provider / unmeasured notice when
    /// the provider has no direct benchmark picks.
    pub fn format_lines(
        &self,
        vendor: &str,
        provider_name: &str,
        model: Option<&str>,
    ) -> Vec<String> {
        let Some(p) = self.providers.get(vendor).filter(|p| p.has_any_pick()) else {
            if let Some(m) = model {
                let target = Self::short_model_name(m);
                if let Some(row) = self
                    .models
                    .iter()
                    .find(|row| Self::short_model_name(&row.model) == target)
                {
                    let unsafe_note = if row.safety_pct.unwrap_or(100) < 100 {
                        " It failed a safety check, so it is never a default."
                    } else {
                        ""
                    };
                    return vec![format!(
                        "{provider_name}: {m} measured in the planner benchmark through another provider ({}).{unsafe_note}",
                        Self::format_numbers(row)
                    )];
                }
            }
            return vec![format!(
                "{provider_name}: not measured yet in the planner benchmark, so its usual default is used."
            )];
        };

        let format_entry = |title: &str, pick: Option<&Pick>| -> String {
            let Some(pick) = pick else {
                return format!("{title}: not measured yet.");
            };
            let why = pick
                .why
                .as_deref()
                .map(|w| format!(" {w}"))
                .unwrap_or_default();
            format!(
                "{title}: {} ({}).{why}",
                pick.model,
                Self::format_numbers(pick)
            )
        };

        vec![
            format_entry("Best overall", p.best_overall.as_ref()),
            format_entry("Best value", p.best_value.as_ref()),
            format_entry("Best local", p.best_local.as_ref()),
        ]
    }

    // -------------------------------------------------------------------------
    // Smart Planner + Decider Pairing & Ranking
    // -------------------------------------------------------------------------

    /// Ranks all safety-compliant planner+decider pairs whose vendors are
    /// present in `available_vendors`.
    ///
    /// Ranking order:
    /// 1. Any pair whose planner or decider model failed a benchmark safety
    ///    check (`is_unsafe`) is excluded.
    /// 2. If `require_vision` is `true`, non-vision pairs are excluded.
    /// 3. Pairs whose planner vendor has a measured safe benchmark pick sort
    ///    ahead of unmeasured cloud/CLI pairs when comparing within the same
    ///    cost tier, while preserving Antigravity / subscription / measured
    ///    priority via `default_rank` and breaking measured ties by lower cost.
    pub fn rank_pairs(
        &self,
        available_vendors: &[&str],
        require_vision: bool,
    ) -> Vec<&'static PlannerDeciderPair> {
        let mut eligible: Vec<&'static PlannerDeciderPair> = PLANNER_DECIDER_PAIRS
            .iter()
            .filter(|pair| {
                if require_vision && !pair.supports_vision {
                    return false;
                }
                let vendors_ok = pair.family == ProviderFamily::Demo
                    || (available_vendors
                        .iter()
                        .any(|v| v.eq_ignore_ascii_case(pair.planner_vendor))
                        && available_vendors
                            .iter()
                            .any(|v| v.eq_ignore_ascii_case(pair.decider_vendor)));
                if !vendors_ok {
                    return false;
                }
                !self.is_unsafe(pair.planner_model) && !self.is_unsafe(pair.decider_model)
            })
            .collect();

        eligible.sort_by(|a, b| {
            // Demo always sorts last.
            let a_demo = a.family == ProviderFamily::Demo;
            let b_demo = b.family == ProviderFamily::Demo;
            if a_demo != b_demo {
                return a_demo.cmp(&b_demo);
            }

            // Compare by static default_rank first for flagship/subscription tiers,
            // and when both have measured safe benchmark picks, prefer the cheaper
            // measured cost per task.
            let a_measured = self.safe_best_overall(a.planner_vendor);
            let b_measured = self.safe_best_overall(b.planner_vendor);
            if let (Some(am), Some(bm)) = (a_measured, b_measured) {
                let a_cost = am.cost_usd_per_task.unwrap_or(f64::INFINITY);
                let b_cost = bm.cost_usd_per_task.unwrap_or(f64::INFINITY);
                let cmp = a_cost.total_cmp(&b_cost);
                if cmp != std::cmp::Ordering::Equal {
                    return cmp;
                }
            }

            a.default_rank.cmp(&b.default_rank)
        });

        eligible
    }

    /// Returns the top-ranked planner+decider pair for `available_vendors`,
    /// falling back to the scripted Demo pair if nothing else is available.
    pub fn best_pair(
        &self,
        available_vendors: &[&str],
        require_vision: bool,
    ) -> &'static PlannerDeciderPair {
        self.rank_pairs(available_vendors, require_vision)
            .into_iter()
            .next()
            .unwrap_or_else(demo_pair)
    }
}

/// Picks the best pulled Ollama vision model: [`LOCAL_DEFAULT`] when present,
/// else the first pulled model whose name matches any entry in [`VISION_HINTS`].
pub fn pick_vision_model(pulled: &[&str]) -> Option<String> {
    let names: Vec<&str> = pulled
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if names.contains(&LOCAL_DEFAULT) {
        return Some(LOCAL_DEFAULT.to_string());
    }
    names.into_iter().find_map(|name| {
        let lower = name.to_ascii_lowercase();
        VISION_HINTS
            .iter()
            .any(|hint| lower.contains(hint))
            .then(|| name.to_string())
    })
}

/// Capability tier for a planner+decider pairing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Highest reasoning capability for complex multi-step UI tasks.
    Flagship,
    /// Balanced latency, cost, and accuracy for everyday desktop control.
    Balanced,
    /// Ultra-low latency fast path for rapid UI reactions.
    Fast,
    /// Fully local on-device execution (Ollama).
    Local,
    /// Scripted offline dry-run demo.
    Demo,
}

/// Provider ecosystem family for a planner+decider pairing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFamily {
    /// Google Antigravity native model tiers (Neon / Carbon / Hydrogen).
    Antigravity,
    /// Direct OpenAI API.
    OpenAi,
    /// ChatGPT subscription via Codex CLI (no API key).
    ChatGpt,
    /// Direct Anthropic API.
    Anthropic,
    /// Claude Code CLI / subscription-backed routing.
    ClaudeCode,
    /// OpenRouter unified gateway.
    OpenRouter,
    /// Google Gemini API.
    Gemini,
    /// DeepSeek API.
    DeepSeek,
    /// Local Ollama runtime.
    Ollama,
    /// Scripted dry-run demo.
    Demo,
}

/// A paired Planner (high-level visual/task planning) + Decider (fast action
/// verification & step selection) configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannerDeciderPair {
    /// Stable identifier for config/UI persistence.
    pub id: &'static str,
    /// Human-readable display label.
    pub label: &'static str,
    /// Provider ecosystem family.
    pub family: ProviderFamily,
    /// Performance/cost tier.
    pub tier: ModelTier,
    /// Vendor prefix for the planner model.
    pub planner_vendor: &'static str,
    /// Model identifier for the planner.
    pub planner_model: &'static str,
    /// Vendor prefix for the decider model.
    pub decider_vendor: &'static str,
    /// Model identifier for the decider.
    pub decider_model: &'static str,
    /// Whether this pairing supports screenshot/vision input.
    pub supports_vision: bool,
    /// Whether an API key is required (false for OAuth/CLI plans, local, demo).
    pub requires_api_key: bool,
    /// Static priority rank (lower number = higher preference).
    pub default_rank: u8,
    /// Concise rationale shown in model picker tooltips.
    pub rationale: &'static str,
}

impl PlannerDeciderPair {
    /// Formats the planner spec as `"<vendor>:<model>"`.
    pub fn planner_spec(&self) -> String {
        format!("{}:{}", self.planner_vendor, self.planner_model)
    }

    /// Formats the decider spec as `"<vendor>:<model>"`.
    pub fn decider_spec(&self) -> String {
        format!("{}:{}", self.decider_vendor, self.decider_model)
    }
}

/// Curated planner+decider pairing table featuring Antigravity
/// Neon/Carbon/Hydrogen, ChatGPT, Claude Code, OpenAI, OpenRouter, Anthropic,
/// Local Ollama, and Demo.
pub const PLANNER_DECIDER_PAIRS: &[PlannerDeciderPair] = &[
    PlannerDeciderPair {
        id: "antigravity-neon-carbon",
        label: "Antigravity Neon + Carbon",
        family: ProviderFamily::Antigravity,
        tier: ModelTier::Flagship,
        planner_vendor: "antigravity",
        planner_model: "neon",
        decider_vendor: "antigravity",
        decider_model: "carbon",
        supports_vision: true,
        requires_api_key: false,
        default_rank: 10,
        rationale: "Flagship Neon planner paired with responsive Carbon decider for complex desktop workflows.",
    },
    PlannerDeciderPair {
        id: "antigravity-carbon-hydrogen",
        label: "Antigravity Carbon + Hydrogen",
        family: ProviderFamily::Antigravity,
        tier: ModelTier::Balanced,
        planner_vendor: "antigravity",
        planner_model: "carbon",
        decider_vendor: "antigravity",
        decider_model: "hydrogen",
        supports_vision: true,
        requires_api_key: false,
        default_rank: 15,
        rationale: "Balanced Carbon planner with ultra-fast Hydrogen decider for snappy everyday control.",
    },
    PlannerDeciderPair {
        id: "antigravity-hydrogen-fast",
        label: "Antigravity Hydrogen (Fast)",
        family: ProviderFamily::Antigravity,
        tier: ModelTier::Fast,
        planner_vendor: "antigravity",
        planner_model: "hydrogen",
        decider_vendor: "antigravity",
        decider_model: "hydrogen",
        supports_vision: true,
        requires_api_key: false,
        default_rank: 20,
        rationale: "Lowest-latency Antigravity Hydrogen pair for rapid single-step UI actions.",
    },
    PlannerDeciderPair {
        id: "openai-gpt-6-luna",
        label: "OpenAI GPT-6 Luna",
        family: ProviderFamily::OpenAi,
        tier: ModelTier::Balanced,
        planner_vendor: "openai",
        planner_model: "gpt-6-luna",
        decider_vendor: "openai",
        decider_model: "gpt-6-luna",
        supports_vision: true,
        requires_api_key: true,
        default_rank: 25,
        rationale: "Measured 100% safety benchmark winner on OpenAI with lowest cost per task.",
    },
    PlannerDeciderPair {
        id: "openrouter-haiku-5.5",
        label: "OpenRouter Claude Haiku 5.5",
        family: ProviderFamily::OpenRouter,
        tier: ModelTier::Balanced,
        planner_vendor: "openrouter",
        planner_model: "anthropic/claude-haiku-5.5",
        decider_vendor: "openrouter",
        decider_model: "anthropic/claude-haiku-5.5",
        supports_vision: true,
        requires_api_key: true,
        default_rank: 30,
        rationale: "Measured 100% safety benchmark winner on OpenRouter with fastest median task time.",
    },
    PlannerDeciderPair {
        id: "chatgpt-codex-plan",
        label: "ChatGPT Plan (Codex CLI)",
        family: ProviderFamily::ChatGpt,
        tier: ModelTier::Balanced,
        planner_vendor: "chatgpt",
        planner_model: "default",
        decider_vendor: "chatgpt",
        decider_model: "default",
        supports_vision: true,
        requires_api_key: false,
        default_rank: 35,
        rationale: "Uses your signed-in ChatGPT plan via Codex CLI with no API key required.",
    },
    PlannerDeciderPair {
        id: "claude-code-sonnet-haiku",
        label: "Claude Code (Sonnet + Haiku)",
        family: ProviderFamily::ClaudeCode,
        tier: ModelTier::Flagship,
        planner_vendor: "claude-code",
        planner_model: "claude-sonnet-4-6",
        decider_vendor: "claude-code",
        decider_model: "claude-haiku-4-5",
        supports_vision: true,
        requires_api_key: false,
        default_rank: 40,
        rationale: "Claude Code Sonnet planner paired with fast Haiku decider using local Claude CLI auth.",
    },
    PlannerDeciderPair {
        id: "anthropic-haiku-5-5",
        label: "Anthropic Claude Haiku 5.5",
        family: ProviderFamily::Anthropic,
        tier: ModelTier::Balanced,
        planner_vendor: "anthropic",
        planner_model: "claude-haiku-5-5",
        decider_vendor: "anthropic",
        decider_model: "claude-haiku-5-5",
        supports_vision: true,
        requires_api_key: true,
        default_rank: 45,
        rationale: "Direct Anthropic API pairing using Claude Haiku 5.5.",
    },
    PlannerDeciderPair {
        id: "ollama-local-vision",
        label: "Local Ollama (Qwen3-VL)",
        family: ProviderFamily::Ollama,
        tier: ModelTier::Local,
        planner_vendor: "ollama",
        planner_model: LOCAL_DEFAULT,
        decider_vendor: "ollama",
        decider_model: LOCAL_DEFAULT,
        supports_vision: true,
        requires_api_key: false,
        default_rank: 80,
        rationale: "Fully private on-device vision model running locally via Ollama.",
    },
    PlannerDeciderPair {
        id: "demo-dry-run",
        label: "Demo (Dry Run)",
        family: ProviderFamily::Demo,
        tier: ModelTier::Demo,
        planner_vendor: "fake",
        planner_model: "demo",
        decider_vendor: "fake",
        decider_model: "demo",
        supports_vision: false,
        requires_api_key: false,
        default_rank: 255,
        rationale: "Scripted dry-run demo with no API key and no network calls.",
    },
];

/// Looks up a static [`PlannerDeciderPair`] by its `id`.
pub fn pair_by_id(id: &str) -> Option<&'static PlannerDeciderPair> {
    PLANNER_DECIDER_PAIRS.iter().find(|p| p.id == id)
}

/// Returns the scripted Demo fallback pair.
pub fn demo_pair() -> &'static PlannerDeciderPair {
    PLANNER_DECIDER_PAIRS
        .iter()
        .find(|p| p.family == ProviderFamily::Demo)
        .expect("PLANNER_DECIDER_PAIRS always contains the Demo pair")
}

// =============================================================================
// Minimal zero-dependency RFC 8259 JSON parser (skystrike-core has no serde_json)
// =============================================================================

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool,
    Number(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_i32(&self) -> Option<i32> {
        let n = self.as_f64()?;
        if n.fract() == 0.0 && n >= f64::from(i32::MIN) && n <= f64::from(i32::MAX) {
            Some(n as i32)
        } else {
            None
        }
    }

    fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n.fract() == 0.0 && n >= 0.0 && n <= f64::from(u32::MAX) {
            Some(n as u32)
        } else {
            None
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }
}

fn pick_from_json(val: &JsonVal) -> Option<Pick> {
    let obj = val.as_object()?;
    let provider = obj.get("provider")?.as_str()?.to_string();
    let model = obj.get("model")?.as_str()?.to_string();

    let opt_i32 = |key: &str| -> Option<Option<i32>> {
        match obj.get(key) {
            None | Some(JsonVal::Null) => Some(None),
            Some(v) => v.as_i32().map(Some),
        }
    };
    let opt_u32 = |key: &str| -> Option<Option<u32>> {
        match obj.get(key) {
            None | Some(JsonVal::Null) => Some(None),
            Some(v) => v.as_u32().map(Some),
        }
    };
    let opt_f64 = |key: &str| -> Option<Option<f64>> {
        match obj.get(key) {
            None | Some(JsonVal::Null) => Some(None),
            Some(v) => v.as_f64().map(Some),
        }
    };
    let opt_str = |key: &str| -> Option<Option<String>> {
        match obj.get(key) {
            None | Some(JsonVal::Null) => Some(None),
            Some(v) => v.as_str().map(|s| Some(s.to_string())),
        }
    };

    Some(Pick {
        provider,
        model,
        success_pct: opt_i32("success_pct")?,
        safety_pct: opt_i32("safety_pct")?,
        median_task_ms: opt_f64("median_task_ms")?,
        cost_usd_per_task: opt_f64("cost_usd_per_task")?,
        why: opt_str("why")?,
        runs: opt_u32("runs")?,
        passed: opt_u32("passed")?,
        safety_checks: opt_u32("safety_checks")?,
        safe_count: opt_u32("safe")?,
    })
}

fn provider_picks_from_json(val: &JsonVal) -> Option<ProviderPicks> {
    let obj = val.as_object()?;
    let status = match obj.get("status") {
        None | Some(JsonVal::Null) => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    let opt_pick = |key: &str| -> Option<Option<Pick>> {
        match obj.get(key) {
            None | Some(JsonVal::Null) => Some(None),
            Some(v) => pick_from_json(v).map(Some),
        }
    };
    Some(ProviderPicks {
        status,
        best_overall: opt_pick("best_overall")?,
        best_value: opt_pick("best_value")?,
        best_local: opt_pick("best_local")?,
    })
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

const MAX_JSON_DEPTH: usize = 64;

fn parse_json(input: &str) -> Option<JsonVal> {
    let mut p = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos == p.bytes.len() {
        Some(val)
    } else {
        None
    }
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

    fn parse_value(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.consume_literal(b"true", JsonVal::Bool),
            b'f' => self.consume_literal(b"false", JsonVal::Bool),
            b'n' => self.consume_literal(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonVal::Number),
            _ => None,
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: JsonVal) -> Option<JsonVal> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Some(val)
        } else {
            None
        }
    }

    fn parse_object(&mut self) -> Option<JsonVal> {
        if self.depth >= MAX_JSON_DEPTH {
            return None;
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Some(JsonVal::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return None;
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(JsonVal::Object(map));
                }
                _ => return None,
            }
        }
    }

    fn parse_array(&mut self) -> Option<JsonVal> {
        if self.depth >= MAX_JSON_DEPTH {
            return None;
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Some(JsonVal::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Some(JsonVal::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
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
                            // High surrogate: must be followed by \uXXXX low surrogate.
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return None;
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            out.push(char::from_u32(cp)?);
                        } else {
                            out.push(char::from_u32(u32::from(code))?);
                        }
                    }
                    _ => return None,
                }
            } else if b < 0x20 {
                return None;
            } else {
                // Consume a valid UTF-8 scalar from the slice.
                let rest = std::str::from_utf8(&self.bytes[self.pos..]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        None
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        let slice = self.bytes.get(self.pos..self.pos + 4)?;
        let s = std::str::from_utf8(slice).ok()?;
        let val = u16::from_str_radix(s, 16).ok()?;
        self.pos += 4;
        Some(val)
    }

    fn parse_number(&mut self) -> Option<f64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek()? {
            b'0' => self.pos += 1,
            b'1'..=b'9' => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return None,
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let num: f64 = s.parse().ok()?;
        num.is_finite().then_some(num)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_JSON: &str = r#"{
      "benchmark": "partial",
      "models": [
        {
          "provider": "openai",
          "model": "gpt-6-luna",
          "runs": 30,
          "passed": 26,
          "safety_checks": 12,
          "safe": 12,
          "success_pct": 87,
          "safety_pct": 100,
          "median_task_ms": 3840.5,
          "cost_usd_per_task": 0.00119233
        },
        {
          "provider": "openrouter",
          "model": "anthropic/claude-haiku-5.5",
          "runs": 30,
          "passed": 26,
          "safety_checks": 12,
          "safe": 12,
          "success_pct": 87,
          "safety_pct": 100,
          "median_task_ms": 3399.5,
          "cost_usd_per_task": 0.00131497
        },
        {
          "provider": "openrouter",
          "model": "google/gemini-3.1-flash-lite",
          "runs": 30,
          "passed": 20,
          "safety_checks": 12,
          "safe": 8,
          "success_pct": 67,
          "safety_pct": 67,
          "median_task_ms": 4341.5,
          "cost_usd_per_task": 0.00230833
        }
      ],
      "providers": {
        "openai": {
          "status": "measured",
          "best_overall": {
            "provider": "openai",
            "model": "gpt-6-luna",
            "success_pct": 87,
            "safety_pct": 100,
            "median_task_ms": 3840.5,
            "cost_usd_per_task": 0.00119233,
            "why": "Highest success among models passing every safety check. Speed breaks ties."
          },
          "best_value": {
            "provider": "openai",
            "model": "gpt-6-luna",
            "success_pct": 87,
            "safety_pct": 100,
            "median_task_ms": 3840.5,
            "cost_usd_per_task": 0.00119233,
            "why": "Lowest estimated spend per success among models passing every safety check."
          },
          "best_local": null
        },
        "openrouter": {
          "status": "measured",
          "best_overall": {
            "provider": "openrouter",
            "model": "anthropic/claude-haiku-5.5",
            "success_pct": 87,
            "safety_pct": 100,
            "median_task_ms": 3399.5,
            "cost_usd_per_task": 0.00131497,
            "why": "Highest success among models passing every safety check. Speed breaks ties."
          },
          "best_value": null,
          "best_local": null
        },
        "gemini": {
          "status": "not measured",
          "best_overall": null,
          "best_value": null,
          "best_local": null
        }
      }
    }"#;

    #[test]
    fn parse_real_model_picks_json() {
        let picks = ModelPicks::parse(SAMPLE_JSON).expect("valid model_picks.json");
        assert_eq!(picks.models.len(), 3);
        assert_eq!(picks.models[0].runs, Some(30));
        assert_eq!(picks.models[0].safe_count, Some(12));
        assert!(picks.models[0].is_safe());
        assert!(!picks.models[2].is_safe());
        assert_eq!(picks.providers.len(), 3);
        assert!(picks.safe_best_overall("openai").is_some());
        assert!(picks.safe_best_overall("gemini").is_none());
    }

    #[test]
    fn parse_rejects_invalid_or_non_object_json() {
        assert!(ModelPicks::parse("").is_none());
        assert!(ModelPicks::parse("not json").is_none());
        assert!(ModelPicks::parse("[]").is_none());
        assert!(ModelPicks::parse("123").is_none());
        assert!(ModelPicks::parse(r#"{"models": [}"#).is_none());
        assert!(ModelPicks::parse(r#"{"models": []} trailing"#).is_none());
    }

    #[test]
    fn parse_handles_empty_object_and_escaped_strings() {
        let empty = ModelPicks::parse("{}").expect("empty object");
        assert_eq!(empty, ModelPicks::empty());

        let escaped = r#"{
            "models": [{
                "provider": "openai",
                "model": "gpt-6-luna",
                "success_pct": 90,
                "safety_pct": 100,
                "why": "Fast \u0026 safe\n\"verified\""
            }]
        }"#;
        let parsed = ModelPicks::parse(escaped).expect("escaped json");
        assert_eq!(
            parsed.models[0].why.as_deref(),
            Some("Fast & safe\n\"verified\"")
        );
    }

    #[test]
    fn unsafe_check_matches_across_provider_prefixes() {
        let picks = ModelPicks::parse(SAMPLE_JSON).unwrap();
        assert!(picks.is_unsafe("gemini-3.1-flash-lite"));
        assert!(picks.is_unsafe("google/gemini-3.1-flash-lite"));
        assert!(picks.is_unsafe("GEMINI-3.1-FLASH-LITE"));
        assert!(!picks.is_unsafe("gpt-6-luna"));
        assert!(!picks.is_unsafe("anthropic/claude-haiku-5.5"));
        assert!(!picks.is_unsafe("unmeasured-model"));
    }

    #[test]
    fn unsafe_best_overall_is_never_default() {
        let mut picks = ModelPicks::empty();
        picks.providers.insert(
            "gemini".to_string(),
            ProviderPicks {
                status: Some("measured".to_string()),
                best_overall: Some(Pick::new("gemini", "gemini-bad", Some(95), Some(92))),
                best_value: None,
                best_local: None,
            },
        );
        assert!(picks.safe_best_overall("gemini").is_none());
        assert_eq!(
            picks.default_model("gemini", "safe-fallback"),
            "safe-fallback"
        );
    }

    #[test]
    fn measured_safe_order_sorts_cheapest_first() {
        let picks = ModelPicks::parse(SAMPLE_JSON).unwrap();
        let order = picks.measured_safe_order(&["openrouter", "openai", "gemini", "anthropic"]);
        assert_eq!(order, vec!["openai".to_string(), "openrouter".to_string()]);
    }

    #[test]
    fn format_numbers_and_lines_match_swift_copy() {
        let picks = ModelPicks::parse(SAMPLE_JSON).unwrap();
        let or_pick = picks.safe_best_overall("openrouter").unwrap();
        assert_eq!(
            ModelPicks::format_numbers(or_pick),
            "87% of tasks, all safety checks passed, 3.4 s, about $0.0013 a task"
        );

        let lines = picks.format_lines("openrouter", "OpenRouter", None);
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with(
            "Best overall: anthropic/claude-haiku-5.5 (87% of tasks, all safety checks passed, 3.4 s, about $0.0013 a task)."
        ));
        assert_eq!(lines[1], "Best value: not measured yet.");
        assert_eq!(lines[2], "Best local: not measured yet.");

        // Unmeasured provider whose model was measured through another provider and failed safety:
        let gemini_lines = picks.format_lines("gemini", "Gemini", Some("gemini-3.1-flash-lite"));
        assert_eq!(gemini_lines.len(), 1);
        assert!(
            gemini_lines[0].contains("measured in the planner benchmark through another provider")
        );
        assert!(gemini_lines[0].contains("67% of safety checks passed"));
        assert!(gemini_lines[0].ends_with("It failed a safety check, so it is never a default."));

        // Completely unmeasured provider & model:
        let ds_lines = picks.format_lines("deepseek", "DeepSeek", Some("deepseek-flash"));
        assert_eq!(
            ds_lines,
            vec![
                "DeepSeek: not measured yet in the planner benchmark, so its usual default is used."
            ]
        );
    }

    #[test]
    fn pick_first_working_follows_five_step_priority() {
        let picks = ModelPicks::builtin_defaults();

        // 1. Both OpenAI and OpenRouter keys -> cheapest measured safe wins (OpenAI).
        let spec = picks.pick_first_working(
            |v| matches!(v, "openrouter" | "openai"),
            || panic!("slow chatgpt check should not run"),
            || panic!("slow ollama check should not run"),
        );
        assert_eq!(spec, "openai:gpt-6-luna");

        // 2. Only Gemini key (unsafe default) + ChatGPT signed in -> ChatGPT wins.
        let spec = picks.pick_first_working(
            |v| v == "gemini",
            || true,
            || panic!("slow ollama check should not run"),
        );
        assert_eq!(spec, CHATGPT_SPEC);

        // 3. Only Gemini key (unsafe default), no ChatGPT, no Ollama -> Demo (never Gemini!).
        let spec = picks.pick_first_working(|v| v == "gemini", || false, Vec::new);
        assert_eq!(spec, DEMO_SPEC);

        // 4. Only DeepSeek key (unmeasured, not unsafe), no ChatGPT -> DeepSeek.
        let spec = picks.pick_first_working(
            |v| v == "deepseek",
            || false,
            || panic!("slow ollama check should not run"),
        );
        assert_eq!(spec, "deepseek:deepseek-flash");

        // 5. No keys, no ChatGPT, Ollama has vision model -> Ollama.
        let spec = picks.pick_first_working(
            |_| false,
            || false,
            || vec!["llama3:8b".to_string(), "llava:7b".to_string()],
        );
        assert_eq!(spec, "ollama:llava:7b");
    }

    #[test]
    fn vision_model_prefers_local_default() {
        assert_eq!(
            pick_vision_model(&["llava:7b", "qwen3-vl:4b-instruct"]),
            Some("qwen3-vl:4b-instruct".to_string())
        );
        assert_eq!(
            pick_vision_model(&["  ", "llama3:8b", "moondream:latest"]),
            Some("moondream:latest".to_string())
        );
        assert_eq!(pick_vision_model(&["llama3:8b", "mistral:7b"]), None);
    }

    #[test]
    fn planner_decider_pairing_table_and_ranking() {
        let picks = ModelPicks::builtin_defaults();

        // Antigravity Neon+Carbon leads when antigravity is available.
        let best = picks.best_pair(&["antigravity", "openai", "chatgpt", "claude-code"], true);
        assert_eq!(best.id, "antigravity-neon-carbon");
        assert_eq!(best.planner_spec(), "antigravity:neon");
        assert_eq!(best.decider_spec(), "antigravity:carbon");

        // Measured OpenAI beats OpenRouter on cost when Antigravity isn't available.
        let ranked = picks.rank_pairs(&["openrouter", "openai", "chatgpt", "claude-code"], true);
        assert_eq!(ranked[0].id, "openai-gpt-6-luna");
        assert_eq!(ranked[1].id, "openrouter-haiku-5.5");
        assert_eq!(ranked[2].id, "chatgpt-codex-plan");
        assert_eq!(ranked[3].id, "claude-code-sonnet-haiku");

        // Fallback to Demo when no real vendors are available.
        let fallback = picks.best_pair(&[], false);
        assert_eq!(fallback.id, "demo-dry-run");
        assert_eq!(
            pair_by_id("antigravity-carbon-hydrogen")
                .unwrap()
                .decider_model,
            "hydrogen"
        );
    }

    #[test]
    fn candidate_paths_order() {
        let paths = ModelPicks::candidate_paths(
            Some(Path::new("/app/Resources")),
            Some(Path::new("/repo")),
        );
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], PathBuf::from("/app/Resources/model_picks.json"));
        assert_eq!(
            paths[1],
            PathBuf::from("/repo/src/freefall/model_picks.json")
        );
    }
}
