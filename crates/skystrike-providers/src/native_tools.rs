//! Native JSON Function Calling schemas, multi-provider codecs, atomic batch correction,
//! schema compatibility transforms, model overrides, truncation effort ladders, retry policies,
//! and multi-turn signed thinking / reasoning replay preservation.
//!
//! Covers OpenAI Responses (`/responses`), OpenAI Chat (`/chat/completions`), Anthropic
//! (`/messages`), Gemini (`:generateContent` / `:streamGenerateContent`), Ollama (`/api/chat`),
//! and DeepSeek (`/chat/completions`), while preserving SkyStrike's `<actions>` DSL fallback
//! strictly for subscription CLIs (`ChatGptCodex`, `ClaudeCode`, `GeminiCli`, `AntigravityCli`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::ProviderError;
use crate::json_repair::{JsonRepairError, decode_json_strings_for_tool, parse_json_strict};
use crate::router::{ProviderRoute, ReasoningEffort};

/// Maximum consecutive schema-correction turns permitted for a single tool step before halting.
pub const MAX_SCHEMA_CORRECTIONS: usize = 2;

/// Maximum overlay annotation shapes allowed in a single batched `annotate` tool call.
pub const MAX_ANNOTATE_SHAPES: usize = 16;

/// Maximum sequential steps allowed in a single `action_block` tool call.
pub const MAX_ACTION_BLOCK_STEPS: usize = 3;

/// Summary attached to a fresh atomic batch-rejection feedback receipt.
pub const SCHEMA_CORRECTION_SUMMARY: &str =
    "Previous tool batch rejected. No actions ran. Retry with the declared argument schema.";

/// Notice injected when retrying after an output-token-limit cut-off.
pub const OUTPUT_TRUNCATION_NOTICE: &str = "Your previous response was cut off at the output token limit before completion, so nothing from it executed. Continue concisely: split large writes into smaller chunked tool calls and do not repeat completed work.";

/// HTTP status codes representing transient upstream failures safe to retry.
pub const RETRYABLE_HTTP_STATUSES: &[u16] = &[408, 409, 425, 429, 500, 502, 503, 504, 529];

/// Maximum retries allowed for transient `401` gateway glitches.
pub const AUTH_TRANSIENT_RETRIES: usize = 2;

/// Minimum backoff (seconds) before retrying a transient `401`.
pub const AUTH_TRANSIENT_BACKOFF_SECS: f64 = 15.0;

/// Maximum retries allowed for `content_filter` blocks within one logical request.
pub const CONTENT_FILTER_RETRIES: usize = 2;

const TARGET_MODE_MISMATCH_CODE: &str = "TARGET_MODE_MISMATCH";
const INVALID_TOOL_ARGS_CODE: &str = "INVALID_TOOL_ARGUMENTS";
const FINISH_NOT_STANDALONE_CODE: &str = "FINISH_NOT_STANDALONE";
const DUPLICATE_KEY_CODE: &str = "DUPLICATE_JSON_KEY";
const NON_FINITE_NUMBER_CODE: &str = "NON_FINITE_NUMBER";

/// Native wire dialect selected for tool schemas, response decoding, and multi-turn replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderWireDialect {
    /// OpenAI `/responses` with `store: false` and `reasoning.encrypted_content` replay.
    OpenAiResponses,
    /// OpenAI-compatible `/chat/completions` (`tool_calls` + `extra_content` replay).
    OpenAiChat,
    /// Anthropic `/messages` (`input_schema`, signed `thinking` + `redacted_thinking`).
    Anthropic,
    /// Google Gemini `generateContent` (`functionDeclarations`, `thoughtSignature` parts).
    Gemini,
    /// Ollama native `/api/chat` (object-valued tool arguments + `thinking` replay).
    Ollama,
    /// DeepSeek `/chat/completions` with top-level `thinking` toggle & `reasoning_content` replay.
    DeepSeek,
    /// Subscription CLIs without custom JSON tool schemas; preserves SkyStrike `<actions>` DSL.
    SubscriptionCliFallback,
}

impl ProviderWireDialect {
    /// Selects the wire dialect for a SkyStrike [`ProviderRoute`].
    ///
    /// Subscription CLI routes always retain [`Self::SubscriptionCliFallback`] so zero-API-key
    /// `<actions>` execution never regresses.
    pub const fn from_route(route: ProviderRoute, prefer_responses: bool) -> Self {
        match route {
            ProviderRoute::ChatGptCodex
            | ProviderRoute::ClaudeCode
            | ProviderRoute::GeminiCli
            | ProviderRoute::AntigravityCli => Self::SubscriptionCliFallback,
            ProviderRoute::Anthropic => Self::Anthropic,
            ProviderRoute::Google => Self::Gemini,
            ProviderRoute::Ollama => Self::Ollama,
            ProviderRoute::DeepSeek => Self::DeepSeek,
            ProviderRoute::OpenAi | ProviderRoute::AzureOpenAi if prefer_responses => {
                Self::OpenAiResponses
            }
            ProviderRoute::OpenAi
            | ProviderRoute::AzureOpenAi
            | ProviderRoute::OpenRouter
            | ProviderRoute::VercelGateway
            | ProviderRoute::TrustedRouter
            | ProviderRoute::LmStudio
            | ProviderRoute::Vllm => Self::OpenAiChat,
        }
    }

    /// Returns `true` when this dialect uses native JSON tool calling rather than `<actions>` DSL.
    pub const fn supports_native_json_tools(self) -> bool {
        !matches!(self, Self::SubscriptionCliFallback)
    }
}

/// Motor targeting mode governing whether Brain tool schemas allow raw coordinates or only queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorTargetMode {
    /// Brain emits normalized coordinates directly; text grounder unavailable.
    Direct,
    /// Brain MUST emit semantic `{"query": "..."}` labels only; raw coordinates are rejected.
    Grounded,
    /// Either semantic query or coordinates may be provided.
    #[default]
    Unspecified,
}

/// Schema verbosity profile controlling coordinate representation and annotation tool surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSchemaProfile {
    /// Full object coordinates `{"point":{"x":..,"y":..}}` + standalone drawing tools.
    Full,
    /// Compact `[x,y]` tuples in Direct mode + single 16-shape `annotate` tool (omitting
    /// standalone `circle`/`box`/`arrow`/`label` to save prompt schema tokens every turn).
    #[default]
    Compact,
}

/// Canonical model role used to scope [`ModelCompatibility`] overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    Speech,
    Brain,
    Planner,
    Executor,
    Decide,
    Motor,
    Verify,
    Assessor,
}

/// Coordinate scale advertised to a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateScale {
    /// Normalized `[0, 1]` screen fractions.
    UnitFloat,
    /// Normalized `[0, 1000]` integer thousandths.
    Norm1000,
    /// Physical desktop pixels.
    Pixels,
}

/// Per-model compatibility directives resolved from model family + role overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCompatibility {
    pub coordinate_scale: Option<CoordinateScale>,
    pub flat_actions: bool,
    pub omit_tool_patterns: bool,
    pub strip_additional_properties: bool,
    pub strip_length_limits: bool,
    pub constrained_planner_schema: bool,
    pub repair_json_arguments: bool,
    pub retry_without_patterns: bool,
    pub retry_flat_actions: bool,
    pub parallel_tool_calls: Option<bool>,
    pub force_tool_calls: Option<bool>,
    pub verify_in_place: bool,
}

/// Explicit optional overrides applied on top of auto-detected [`ModelCompatibility`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCompatibilityOverride {
    pub coordinate_scale: Option<CoordinateScale>,
    pub flat_actions: Option<bool>,
    pub omit_tool_patterns: Option<bool>,
    pub strip_additional_properties: Option<bool>,
    pub strip_length_limits: Option<bool>,
    pub constrained_planner_schema: Option<bool>,
    pub repair_json_arguments: Option<bool>,
    pub retry_without_patterns: Option<bool>,
    pub retry_flat_actions: Option<bool>,
    pub parallel_tool_calls: Option<bool>,
    pub force_tool_calls: Option<bool>,
    pub verify_in_place: Option<bool>,
}

/// Per-role [`ModelCompatibility`] override registry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleCompatibilityTable {
    pub defaults: ModelCompatibilityOverride,
    pub per_role: BTreeMap<ModelRole, ModelCompatibilityOverride>,
}

impl RoleCompatibilityTable {
    /// Resolves compatibility for `role`, `dialect`, and `model_id` by combining family
    /// auto-detection, global defaults, and per-role explicit overrides.
    pub fn resolve(
        &self,
        role: ModelRole,
        dialect: ProviderWireDialect,
        model_id: &str,
    ) -> ModelCompatibility {
        let mut resolved = ModelCompatibility::detect(dialect, model_id);
        resolved.apply_override(&self.defaults);
        if let Some(role_override) = self.per_role.get(&role) {
            resolved.apply_override(role_override);
        }
        resolved
    }
}

impl ModelCompatibility {
    /// Auto-detects conservative compatibility flags from provider dialect and model identifier.
    pub fn detect(dialect: ProviderWireDialect, model_id: &str) -> Self {
        let lower = model_id.trim().to_ascii_lowercase();
        let stripped = if lower.contains([':', '?', '#']) {
            lower.as_str()
        } else {
            lower.rsplit('/').next().unwrap_or(lower.as_str())
        };

        let is_gemini = dialect == ProviderWireDialect::Gemini || stripped.contains("gemini");
        let is_nemotron = stripped.contains("nemotron");
        let is_gemma = stripped.starts_with("gemma-");
        let is_qwen_flat = matches!(
            stripped,
            "qwen4-35b-a3b" | "qwen4-35b-a3b-nvfp4" | "qwen3.6-35b-a3b"
        );
        let is_qwen36 = matches!(stripped, "qwen3.6-35b-a3b" | "qwen3.6-27b");
        let is_qwen_family = stripped.starts_with("qwen3")
            || stripped.starts_with("qwen-3")
            || stripped.starts_with("qwen4")
            || stripped.starts_with("qwen-4");
        let is_pattern_limited = matches!(
            stripped,
            "kimi-k3.1-pro" | "deepseek-v4.1-flash-1214" | "glm-5.3-flash"
        );
        let is_deepseek =
            dialect == ProviderWireDialect::DeepSeek || stripped.starts_with("deepseek");
        let is_kimi_or_glm = stripped.starts_with("kimi") || stripped.starts_with("glm");

        let known_open_family =
            is_nemotron || is_gemma || is_qwen_family || is_deepseek || is_kimi_or_glm;

        Self {
            coordinate_scale: if is_nemotron || is_gemma || is_qwen36 {
                Some(CoordinateScale::Norm1000)
            } else {
                None
            },
            flat_actions: is_gemini || is_qwen_flat,
            omit_tool_patterns: is_pattern_limited,
            strip_additional_properties: is_gemini,
            strip_length_limits: is_gemini,
            constrained_planner_schema: is_nemotron
                || is_qwen_flat
                || is_gemma
                || is_pattern_limited,
            repair_json_arguments: known_open_family,
            retry_without_patterns: (is_qwen_family || is_deepseek || is_kimi_or_glm)
                && !is_pattern_limited,
            retry_flat_actions: is_qwen_family && !is_qwen_flat,
            parallel_tool_calls: if is_nemotron { Some(false) } else { None },
            force_tool_calls: None,
            verify_in_place: is_qwen36,
        }
    }

    /// Merges explicit overrides onto `self`.
    pub fn apply_override(&mut self, ov: &ModelCompatibilityOverride) {
        if let Some(v) = ov.coordinate_scale {
            self.coordinate_scale = Some(v);
        }
        if let Some(v) = ov.flat_actions {
            self.flat_actions = v;
        }
        if let Some(v) = ov.omit_tool_patterns {
            self.omit_tool_patterns = v;
        }
        if let Some(v) = ov.strip_additional_properties {
            self.strip_additional_properties = v;
        }
        if let Some(v) = ov.strip_length_limits {
            self.strip_length_limits = v;
        }
        if let Some(v) = ov.constrained_planner_schema {
            self.constrained_planner_schema = v;
        }
        if let Some(v) = ov.repair_json_arguments {
            self.repair_json_arguments = v;
        }
        if let Some(v) = ov.retry_without_patterns {
            self.retry_without_patterns = v;
        }
        if let Some(v) = ov.retry_flat_actions {
            self.retry_flat_actions = v;
        }
        if let Some(v) = ov.parallel_tool_calls {
            self.parallel_tool_calls = Some(v);
        }
        if let Some(v) = ov.force_tool_calls {
            self.force_tool_calls = Some(v);
        }
        if let Some(v) = ov.verify_in_place {
            self.verify_in_place = v;
        }
    }
}

/// Schema fallback action selected when an upstream endpoint rejects advertised tool schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaFallbackMode {
    OmitPatterns,
    FlatActions,
    StripAdditionalProperties,
}

/// Pure JSON Schema compatibility transforms applied to advertised tool declarations
/// without weakening local strict argument validation.
pub struct SchemaCompat;

impl SchemaCompat {
    /// Recursively strips `"additionalProperties"` (rejected by Gemini Schema protobufs).
    pub fn strip_additional_properties(schema: &Value) -> Value {
        strip_keys_recursive(schema, &["additionalProperties"])
    }

    /// Recursively strips `"pattern"` regex constraints for endpoints rejecting schema regexes.
    pub fn strip_patterns(schema: &Value) -> Value {
        strip_keys_recursive(schema, &["pattern"])
    }

    /// Recursively strips nested length bounds (`minLength`, `maxLength`, `minItems`, `maxItems`).
    pub fn strip_length_limits(schema: &Value) -> Value {
        strip_keys_recursive(schema, &["minLength", "maxLength", "minItems", "maxItems"])
    }

    /// Converts distinctly tagged `oneOf` unions with `discriminator.propertyName` into `anyOf`,
    /// and rewrites `const` fields into single-element `enum` arrays where `enum` is absent.
    pub fn normalize_tagged_unions(schema: &Value) -> Value {
        let defs = schema.get("$defs").and_then(Value::as_object);
        normalize_tagged_node(schema, defs)
    }

    /// Flattens a discriminated `oneOf`/`anyOf` action union at `properties.actions.items` into
    /// a single object schema keyed by an `"action"` string enum with merged property definitions,
    /// pruning any `$defs` entries that become unreachable.
    pub fn flatten_action_union(schema: &Value) -> Value {
        let Some(variants) = schema
            .pointer("/properties/actions/items/oneOf")
            .or_else(|| schema.pointer("/properties/actions/items/anyOf"))
            .and_then(Value::as_array)
        else {
            return schema.clone();
        };
        if variants.is_empty() {
            return schema.clone();
        }

        let defs = schema.get("$defs").and_then(Value::as_object);
        let mut action_kinds: Vec<String> = Vec::new();
        let mut seen_kinds: BTreeSet<String> = BTreeSet::new();
        let mut field_forms: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut usage_lines: Vec<String> = Vec::new();

        for raw_variant in variants {
            let variant = resolve_local_def(raw_variant, defs);
            let Some(props) = variant.get("properties").and_then(Value::as_object) else {
                continue;
            };
            let required: BTreeSet<&str> = variant
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();

            let mut variant_labels: Vec<String> = Vec::new();
            let mut variant_fields: Vec<String> = Vec::new();

            for (name, prop_schema) in props {
                if name == "action" {
                    let values = extract_literal_strings(prop_schema);
                    for val in values {
                        if seen_kinds.insert(val.clone()) {
                            action_kinds.push(val.clone());
                        }
                        variant_labels.push(val);
                    }
                    continue;
                }
                field_forms
                    .entry(name.clone())
                    .or_default()
                    .push(prop_schema.clone());
                let suffix = if required.contains(name.as_str()) {
                    "*"
                } else {
                    ""
                };
                variant_fields.push(format!("{name}{suffix}"));
            }

            let label = if variant_labels.is_empty() {
                "action".to_owned()
            } else {
                variant_labels.join("/")
            };
            let field_desc = if variant_fields.is_empty() {
                "no fields".to_owned()
            } else {
                variant_fields.join(", ")
            };
            usage_lines.push(format!("{label}: {field_desc}"));
        }

        let mut merged_props = Map::new();
        merged_props.insert(
            "action".to_owned(),
            json!({
                "type": "string",
                "enum": action_kinds,
            }),
        );
        for (name, forms) in field_forms {
            merged_props.insert(name, merge_property_schemas(&forms));
        }

        let mut flattened = schema.clone();
        if let Some(items_slot) = flattened.pointer_mut("/properties/actions/items") {
            *items_slot = json!({
                "type": "object",
                "properties": Value::Object(merged_props),
                "required": ["action"],
                "description": format!(
                    "One action object. Include only fields for its action (* = required): {}",
                    usage_lines.join("; ")
                ),
            });
        }

        prune_unreachable_defs(&mut flattened);
        flattened
    }

    /// Applies all configured [`ModelCompatibility`] schema transforms to a tool declaration.
    pub fn apply(tool: &Value, compat: &ModelCompatibility) -> Value {
        let mut out = tool.clone();
        if let Some(params) = out.get_mut("parameters") {
            let mut transformed = params.clone();
            if compat.flat_actions {
                transformed = Self::flatten_action_union(&transformed);
            }
            if compat.omit_tool_patterns {
                transformed = Self::strip_patterns(&transformed);
            }
            if compat.strip_additional_properties {
                transformed = Self::strip_additional_properties(&transformed);
            }
            if compat.strip_length_limits {
                transformed = Self::strip_length_limits(&transformed);
            }
            *params = transformed;
        }
        out
    }

    /// Classifies an upstream HTTP `400`/`422` schema error to choose a safe fallback transform.
    pub fn classify_schema_rejection(
        status_code: u16,
        body: &Value,
        compat: &ModelCompatibility,
    ) -> Option<SchemaFallbackMode> {
        if !matches!(status_code, 400 | 422) {
            return None;
        }
        let message = extract_provider_error_text(body);
        let mentions_schema = message.contains("tool schema")
            || message.contains("function schema")
            || message.contains("function.parameters")
            || message.contains("tools[")
            || message.contains("schema for tool")
            || message.contains("schema for function");
        let mentions_unsupported = message.contains("unsupported")
            || message.contains("not supported")
            || message.contains("not allowed")
            || message.contains("not permitted")
            || message.contains("invalid schema")
            || message.contains("invalid tool schema")
            || message.contains("unknown keyword")
            || message.contains("unrecognized keyword");
        if !mentions_schema || !mentions_unsupported {
            return None;
        }

        if message.contains("additionalproperties") {
            return Some(SchemaFallbackMode::StripAdditionalProperties);
        }
        if compat.retry_without_patterns
            && (message.contains("pattern") || message.contains("regex"))
        {
            return Some(SchemaFallbackMode::OmitPatterns);
        }
        if compat.retry_flat_actions
            && (message.contains("computer_action") || message.contains("properties.actions"))
            && (message.contains("oneof")
                || message.contains("anyof")
                || message.contains("discriminator")
                || message.contains("tagged union"))
        {
            return Some(SchemaFallbackMode::FlatActions);
        }
        None
    }
}

fn strip_keys_recursive(value: &Value, banned: &[&str]) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if banned.contains(&k.as_str()) {
                    continue;
                }
                out.insert(k.clone(), strip_keys_recursive(v, banned));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| strip_keys_recursive(v, banned))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn resolve_local_def<'a>(node: &'a Value, defs: Option<&'a Map<String, Value>>) -> &'a Value {
    let mut current = node;
    for _ in 0..16 {
        let Some(ref_str) = current.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(key_raw) = ref_str.strip_prefix("#/$defs/") else {
            break;
        };
        let key = key_raw.replace("~1", "/").replace("~0", "~");
        let Some(next) = defs.and_then(|d| d.get(&key)) else {
            break;
        };
        current = next;
    }
    current
}

fn extract_literal_strings(prop: &Value) -> Vec<String> {
    if let Some(arr) = prop.get("enum").and_then(Value::as_array) {
        return arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
    }
    if let Some(s) = prop.get("const").and_then(Value::as_str) {
        return vec![s.to_owned()];
    }
    Vec::new()
}

fn merge_property_schemas(forms: &[Value]) -> Value {
    let mut unique: Vec<Value> = Vec::new();
    for form in forms {
        if !unique.contains(form) {
            unique.push(form.clone());
        }
    }
    if unique.len() == 1 {
        return unique.remove(0);
    }

    let all_numeric = unique.iter().all(|f| {
        matches!(
            f.get("type").and_then(Value::as_str),
            Some("integer" | "number")
        )
    });
    if all_numeric {
        let any_float = unique
            .iter()
            .any(|f| f.get("type").and_then(Value::as_str) == Some("number"));
        let mut merged = Map::new();
        merged.insert(
            "type".to_owned(),
            Value::String(if any_float { "number" } else { "integer" }.to_owned()),
        );
        let mins: Option<Vec<f64>> = unique
            .iter()
            .map(|f| f.get("minimum").and_then(Value::as_f64))
            .collect();
        if let Some(mins) = mins
            && let Some(min_v) = mins.into_iter().reduce(f64::min)
            && let Some(n) = serde_json::Number::from_f64(min_v)
        {
            merged.insert("minimum".to_owned(), Value::Number(n));
        }
        let maxs: Option<Vec<f64>> = unique
            .iter()
            .map(|f| f.get("maximum").and_then(Value::as_f64))
            .collect();
        if let Some(maxs) = maxs
            && let Some(max_v) = maxs.into_iter().reduce(f64::max)
            && let Some(n) = serde_json::Number::from_f64(max_v)
        {
            merged.insert("maximum".to_owned(), Value::Number(n));
        }
        return Value::Object(merged);
    }

    let mut options: Vec<Value> = Vec::new();
    for form in unique {
        if let Some(arr) = form.get("anyOf").and_then(Value::as_array) {
            for opt in arr {
                let cleaned = strip_keys_recursive(opt, &["title", "default"]);
                if !options.contains(&cleaned) {
                    options.push(cleaned);
                }
            }
        } else {
            let cleaned = strip_keys_recursive(&form, &["title", "default"]);
            if !options.contains(&cleaned) {
                options.push(cleaned);
            }
        }
    }
    json!({ "anyOf": options })
}

fn prune_unreachable_defs(schema: &mut Value) {
    let Some(defs_snapshot) = schema.get("$defs").and_then(Value::as_object).cloned() else {
        return;
    };
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<Value> = Vec::new();

    if let Some(root) = schema.as_object() {
        for (k, v) in root {
            if k != "$defs" {
                stack.push(v.clone());
            }
        }
    }

    while let Some(node) = stack.pop() {
        match node {
            Value::Array(arr) => stack.extend(arr),
            Value::Object(map) => {
                if let Some(ref_str) = map.get("$ref").and_then(Value::as_str)
                    && let Some(raw_key) = ref_str.strip_prefix("#/$defs/")
                {
                    let key = raw_key
                        .split('/')
                        .next()
                        .unwrap_or_default()
                        .replace("~1", "/")
                        .replace("~0", "~");
                    if defs_snapshot.contains_key(&key)
                        && used.insert(key.clone())
                        && let Some(def_val) = defs_snapshot.get(&key)
                    {
                        stack.push(def_val.clone());
                    }
                }
                stack.extend(map.into_values());
            }
            _ => {}
        }
    }

    if let Some(root) = schema.as_object_mut() {
        if used.is_empty() {
            root.remove("$defs");
        } else {
            let kept: Map<String, Value> = defs_snapshot
                .into_iter()
                .filter(|(k, _)| used.contains(k))
                .collect();
            root.insert("$defs".to_owned(), Value::Object(kept));
        }
    }
}

fn normalize_tagged_node(value: &Value, defs: Option<&Map<String, Value>>) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), normalize_tagged_node(v, defs));
            }
            if has_distinct_tagged_one_of(&out, defs)
                && let Some(branches) = out.remove("oneOf")
            {
                out.insert("anyOf".to_owned(), branches);
            }
            if let Some(const_val) = out.get("const").cloned()
                && !out.contains_key("enum")
            {
                out.remove("const");
                out.insert("enum".to_owned(), Value::Array(vec![const_val]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(|v| normalize_tagged_node(v, defs)).collect())
        }
        other => other.clone(),
    }
}

fn has_distinct_tagged_one_of(map: &Map<String, Value>, defs: Option<&Map<String, Value>>) -> bool {
    if map.contains_key("anyOf") {
        return false;
    }
    let Some(prop_name) = map
        .get("discriminator")
        .and_then(|d| d.get("propertyName"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    let Some(branches) = map.get("oneOf").and_then(Value::as_array) else {
        return false;
    };
    if branches.len() < 2 {
        return false;
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for branch in branches {
        let resolved = resolve_local_def(branch, defs);
        let Some(prop) = resolved
            .get("properties")
            .and_then(Value::as_object)
            .and_then(|p| p.get(prop_name))
        else {
            return false;
        };
        let tags = extract_literal_strings(prop);
        if tags.is_empty() {
            return false;
        }
        for tag in tags {
            if !seen.insert(tag) {
                return false;
            }
        }
    }
    true
}

fn extract_provider_error_text(body: &Value) -> String {
    let inner = body.get("error").unwrap_or(body);
    if let Some(raw) = inner.pointer("/metadata/raw").and_then(Value::as_str) {
        return raw
            .chars()
            .take(4096)
            .collect::<String>()
            .to_ascii_lowercase();
    }
    if let Some(obj) = inner.as_object() {
        let mut parts = Vec::new();
        for key in ["message", "param", "detail", "code"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                parts.push(s.chars().take(1024).collect::<String>());
            }
        }
        return parts.join(" ").to_ascii_lowercase();
    }
    inner
        .as_str()
        .map(|s| {
            s.chars()
                .take(4096)
                .collect::<String>()
                .to_ascii_lowercase()
        })
        .unwrap_or_default()
}

/// Builds the canonical native JSON tool declarations for desktop automation.
///
/// When `profile == ToolSchemaProfile::Compact` and `motor != MotorTargetMode::Unspecified`:
/// - `Direct` mode uses ultra-compact `[x, y]` coordinate tuples instead of nested objects.
/// - Standalone `circle`, `box`, `arrow`, and `label` tools are collapsed into the single
///   16-shape `annotate` tool, significantly reducing per-turn schema token overhead.
pub fn desktop_tool_declarations(
    motor: MotorTargetMode,
    profile: ToolSchemaProfile,
    include_hold: bool,
) -> Vec<Value> {
    let compact = profile == ToolSchemaProfile::Compact && motor != MotorTargetMode::Unspecified;
    let coord = json!({ "type": "number", "minimum": 0, "maximum": 1 });
    let point = if compact {
        json!({
            "type": "array",
            "description": "[x,y] screen fraction in [0,1]",
            "items": coord,
            "minItems": 2,
            "maxItems": 2
        })
    } else {
        json!({
            "type": "object",
            "description": "Fraction of screen from top-left (0,0) to bottom-right (1,1).",
            "properties": { "x": coord, "y": coord },
            "required": ["x", "y"],
            "additionalProperties": false
        })
    };

    let target = match (motor, compact) {
        (MotorTargetMode::Direct, true) => point.clone(),
        (MotorTargetMode::Direct, false) => json!({
            "type": "object",
            "description": "Target coordinate in [0,1] screen fractions.",
            "properties": { "point": point },
            "required": ["point"],
            "additionalProperties": false
        }),
        (MotorTargetMode::Grounded, _) => json!({
            "type": "object",
            "description": "Semantic visible control label (2-4 words). Use query only, never coordinates.",
            "properties": { "query": { "type": "string", "minLength": 1 } },
            "required": ["query"],
            "additionalProperties": false
        }),
        (MotorTargetMode::Unspecified, _) => json!({
            "type": "object",
            "description": "Either {\"query\":\"control label\"} or {\"point\":{\"x\":0.5,\"y\":0.5}}.",
            "properties": {
                "query": { "type": "string", "minLength": 1 },
                "point": point
            },
            "additionalProperties": false
        }),
    };

    let rect = json!({
        "type": "object",
        "properties": {
            "x": { "type": "integer" },
            "y": { "type": "integer" },
            "width": { "type": "integer", "minimum": 1 },
            "height": { "type": "integer", "minimum": 1 }
        },
        "required": ["x", "y", "width", "height"],
        "additionalProperties": false
    });

    let func = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false
            }
        })
    };

    let mut tools = vec![
        func(
            "window",
            "Standalone: focus an existing window by title, launch a single installed app by name, or inspect monitor number 1..8. Observe the result before more input.",
            json!({"op":{"type":"string","enum":["focus","launch","monitor"]},"target":{"type":"string","minLength":1,"maxLength":160}}),
            &["op", "target"],
        ),
        func(
            "control",
            "Standalone: activate a current visible numbered control by its one-based id. Supply text only to type in a named editable field.",
            json!({"id":{"type":"integer","minimum":1,"maximum":10000},"text":{"type":"string","maxLength":4096}}),
            &["id"],
        ),
        func(
            "draw_paths",
            "One complete freehand batch only. Supply newline-separated fitted paths with fit then same, coordinates 0..1000. No markup or other actions.",
            json!({"paths":{"type":"string","minLength":1,"maxLength":16384}}),
            &["paths"],
        ),
        func(
            "browser",
            "Standalone step. show opens a URL in the visible default browser. search opens a visible public search (target=query or target=engine and value=query). follow activates a unique current page link by exact label. activate_tab selects a visible horizontal browser tab by its exact title. seek searches the current window by keywords. open starts an isolated browser. scan, wait_for, scroll_to, click, options, type and select use that isolated page. Label or in Group > Label as target. type and select require value. download takes a public URL and known SHA-256. deliver takes a Downloads data filename and new Documents subpath. revolve takes target mm and numeric height/radius pairs in value for a new OBJ. File changes require user review.",
            json!({"op":{"type":"string","enum":["show","search","follow","activate_tab","seek","open","scan","wait_for","scroll_to","click","options","type","select","download","deliver","revolve"]},"target":{"type":"string","minLength":1},"value":{"type":"string"}}),
            &["op", "target"],
        ),
        func(
            "finish",
            "End the task with status completed or blocked and a concise summary. Must be called standalone.",
            json!({
                "status": { "type": "string", "enum": ["completed", "blocked"] },
                "summary": { "type": "string", "minLength": 1 }
            }),
            &["status", "summary"],
        ),
        func(
            "click",
            "Click the target control.",
            json!({
                "target": target,
                "button": { "type": "string", "enum": ["left", "middle", "right"] },
                "count": { "type": "integer", "minimum": 1, "maximum": 3 }
            }),
            &["target"],
        ),
        func(
            "move",
            "Hover the pointer at the target without clicking.",
            json!({ "target": target }),
            &["target"],
        ),
        func(
            "drag",
            "Drag from one target to another.",
            json!({ "from": target, "to": target }),
            &["from", "to"],
        ),
        func(
            "scroll",
            "Scroll in whole wheel ticks (-20..=20; positive up, negative down).",
            json!({
                "target": target,
                "delta": { "type": "integer", "minimum": -20, "maximum": 20 }
            }),
            &["target", "delta"],
        ),
        func(
            "text",
            "Type UTF-8 text into the focused control.",
            json!({ "text": { "type": "string" } }),
            &["text"],
        ),
        func(
            "key",
            "Press a key or chord such as [\"Ctrl\",\"L\"].",
            json!({
                "chord": {
                    "type": "array",
                    "items": { "type": "string", "minLength": 1 },
                    "minItems": 1,
                    "maxItems": 8
                }
            }),
            &["chord"],
        ),
        func(
            "inspect",
            "Capture a fresh desktop screenshot or inspect a target region.",
            json!({ "target": target }),
            &[],
        ),
        func(
            "wait",
            "Wait for a whole number of milliseconds.",
            json!({ "ms": { "type": "integer", "minimum": 0, "maximum": 30000 } }),
            &["ms"],
        ),
        func(
            "annotate",
            "Draw 1 to 16 overlay shapes in one atomic update.",
            json!({
                "shapes": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_ANNOTATE_SHAPES,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "minProperties": 1,
                        "maxProperties": 1,
                        "properties": {
                            "circle": {
                                "type": "object",
                                "properties": {
                                    "center": point,
                                    "radius_px": { "type": "number", "exclusiveMinimum": 0 }
                                },
                                "required": ["center", "radius_px"],
                                "additionalProperties": false
                            },
                            "box": {
                                "type": "object",
                                "properties": { "bounds": rect },
                                "required": ["bounds"],
                                "additionalProperties": false
                            },
                            "arrow": {
                                "type": "object",
                                "properties": { "from": point, "to": point },
                                "required": ["from", "to"],
                                "additionalProperties": false
                            },
                            "label": {
                                "type": "object",
                                "properties": {
                                    "at": point,
                                    "text": { "type": "string", "minLength": 1 }
                                },
                                "required": ["at", "text"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }),
            &["shapes"],
        ),
        func(
            "action_block",
            "Execute 1 to 3 sequential desktop steps atomically.",
            json!({
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_ACTION_BLOCK_STEPS,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "minProperties": 1,
                        "maxProperties": 1,
                        "properties": {
                            "click": {
                                "type": "object",
                                "properties": {
                                    "target": target,
                                    "button": { "type": "string", "enum": ["left", "middle", "right"] },
                                    "count": { "type": "integer", "minimum": 1, "maximum": 3 }
                                },
                                "required": ["target"],
                                "additionalProperties": false
                            },
                            "move": {
                                "type": "object",
                                "properties": { "target": target },
                                "required": ["target"],
                                "additionalProperties": false
                            },
                            "type_text": {
                                "type": "object",
                                "properties": { "text": { "type": "string" } },
                                "required": ["text"],
                                "additionalProperties": false
                            },
                            "press_key": {
                                "type": "object",
                                "properties": {
                                    "chord": {
                                        "type": "array",
                                        "items": { "type": "string" },
                                        "minItems": 1
                                    }
                                },
                                "required": ["chord"],
                                "additionalProperties": false
                            },
                            "scroll": {
                                "type": "object",
                                "properties": {
                                    "target": target,
                                    "delta": { "type": "integer", "minimum": -20, "maximum": 20 }
                                },
                                "required": ["target", "delta"],
                                "additionalProperties": false
                            },
                            "wait": {
                                "type": "object",
                                "properties": { "ms": { "type": "integer", "minimum": 0 } },
                                "required": ["ms"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }),
            &["steps"],
        ),
        func("clear", "Clear all overlay annotations.", json!({}), &[]),
    ];

    if !compact {
        tools.push(func(
            "circle",
            "Draw a single highlight circle. Prefer annotate when drawing multiple shapes.",
            json!({
                "center": point,
                "radius_px": { "type": "number", "exclusiveMinimum": 0 }
            }),
            &["center", "radius_px"],
        ));
        tools.push(func(
            "box",
            "Draw a single highlight rectangle in desktop pixels.",
            json!({ "bounds": rect }),
            &["bounds"],
        ));
        tools.push(func(
            "arrow",
            "Draw a single directional arrow.",
            json!({ "from": point, "to": point }),
            &["from", "to"],
        ));
        tools.push(func(
            "label",
            "Draw a single callout label.",
            json!({
                "at": point,
                "text": { "type": "string", "minLength": 1 }
            }),
            &["at", "text"],
        ));
    }

    if include_hold {
        tools.push(func(
            "hold",
            "Hold a key chord or mouse button for duration_ms.",
            json!({
                "inputs": {
                    "type": "object",
                    "minProperties": 1,
                    "maxProperties": 1,
                    "additionalProperties": false,
                    "properties": {
                        "keys": {
                            "type": "object",
                            "properties": {
                                "keys": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "minItems": 1,
                                    "maxItems": 2
                                }
                            },
                            "required": ["keys"],
                            "additionalProperties": false
                        },
                        "button": {
                            "type": "object",
                            "properties": {
                                "button": { "type": "string", "enum": ["left", "middle", "right"] },
                                "anchor": point
                            },
                            "required": ["button", "anchor"],
                            "additionalProperties": false
                        }
                    }
                },
                "duration_ms": { "type": "integer", "minimum": 1, "maximum": 5000 }
            }),
            &["inputs", "duration_ms"],
        ));
    }

    tools
}

/// Raw function call decoded from any supported provider wire format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON string payload preserved verbatim for signature/audit fidelity.
    pub arguments: String,
    /// Provider-specific auxiliary payload (e.g., Gemini `extra_content` / `functionCall.id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<Value>,
}

/// Validated, normalized tool call ready for dispatch after atomic batch validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedToolCall {
    pub id: String,
    pub original_name: String,
    pub canonical_name: String,
    pub arguments: Value,
    pub repaired_paths: Vec<String>,
}

/// Status of an individual call inside an atomic batch validation receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchReceiptStatus {
    Failed,
    Skipped,
}

/// Per-call feedback payload returned to the model when an entire tool batch is rejected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolBatchReceipt {
    pub call_id: String,
    pub tool_name: String,
    pub status: BatchReceiptStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub error: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl ToolBatchReceipt {
    /// Serializes this receipt into the canonical JSON tool-result payload.
    pub fn to_json_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert(
            "status".to_owned(),
            Value::String(
                match self.status {
                    BatchReceiptStatus::Failed => "failed",
                    BatchReceiptStatus::Skipped => "skipped",
                }
                .to_owned(),
            ),
        );
        if let Some(code) = &self.code {
            obj.insert("code".to_owned(), Value::String(code.clone()));
        }
        obj.insert("error".to_owned(), Value::String(self.error.clone()));
        if let Some(summary) = &self.summary {
            obj.insert("summary".to_owned(), Value::String(summary.clone()));
        }
        Value::Object(obj)
    }
}

/// Atomic batch rejection: ZERO calls in the batch execute; failed calls carry exact error codes
/// and valid sibling calls receive `status: "skipped"` receipts in provider order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedBatch {
    pub first_failed_index: usize,
    pub error_code: String,
    pub error_message: String,
    pub receipts: Vec<ToolBatchReceipt>,
}

/// Tracks consecutive schema-correction retries against [`MAX_SCHEMA_CORRECTIONS`] (`2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SchemaCorrectionTracker {
    consecutive_rejections: usize,
}

impl SchemaCorrectionTracker {
    pub const fn new() -> Self {
        Self {
            consecutive_rejections: 0,
        }
    }

    /// Resets the streak after any valid tool batch or clean completion.
    pub fn reset(&mut self) {
        self.consecutive_rejections = 0;
    }

    /// Current number of consecutive schema rejections.
    pub const fn rejections(&self) -> usize {
        self.consecutive_rejections
    }

    /// Records a batch rejection. Returns `Ok(remaining_corrections)` if a correction turn is
    /// still allowed (`<= MAX_SCHEMA_CORRECTIONS`), or `Err` once corrections are exhausted.
    pub fn record_rejection(&mut self) -> Result<usize, ProviderError> {
        self.consecutive_rejections += 1;
        if self.consecutive_rejections > MAX_SCHEMA_CORRECTIONS {
            return Err(ProviderError::Transport(format!(
                "Schema correction limit exceeded ({MAX_SCHEMA_CORRECTIONS} consecutive retries)"
            )));
        }
        Ok(MAX_SCHEMA_CORRECTIONS - self.consecutive_rejections)
    }
}

/// Canonicalizes common desktop tool aliases without mutating wire call names for replay.
pub fn canonical_tool_name(name: &str) -> &str {
    match name {
        "type_text" | "type" => "text",
        "press_key" | "keypress" => "key",
        "mouse_move" => "move",
        _ => name,
    }
}

struct SingleCallError {
    code: &'static str,
    message: String,
}

/// Atomically validates a batch of provider [`NativeToolCall`]s in provider order.
///
/// If *any* call is invalid, returns `Err(RejectedBatch)` containing a feedback receipt for
/// *every* call in the batch (the invalid calls marked `failed`, and all valid sibling calls
/// marked `skipped`) so no side effects run on partial batches.
pub fn validate_tool_batch(
    calls: &[NativeToolCall],
    declarations: &[Value],
    motor: MotorTargetMode,
    repair_json_strings: bool,
    attach_fresh_summary: bool,
) -> Result<Vec<ValidatedToolCall>, RejectedBatch> {
    let schema_map: BTreeMap<&str, &Value> = declarations
        .iter()
        .filter_map(|decl| decl.get("name").and_then(Value::as_str).map(|n| (n, decl)))
        .collect();

    let mut per_call: Vec<Result<ValidatedToolCall, SingleCallError>> =
        Vec::with_capacity(calls.len());

    for call in calls {
        let res = validate_single_call(call, calls.len(), &schema_map, motor, repair_json_strings);
        per_call.push(res);
    }

    if let Some(first_failed_index) = per_call.iter().position(Result::is_err) {
        let mut receipts = Vec::with_capacity(calls.len());
        for (idx, (call, outcome)) in calls.iter().zip(per_call.iter()).enumerate() {
            let summary =
                (attach_fresh_summary && idx == 0).then(|| SCHEMA_CORRECTION_SUMMARY.to_owned());
            match outcome {
                Err(err) => receipts.push(ToolBatchReceipt {
                    call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    status: BatchReceiptStatus::Failed,
                    code: Some(err.code.to_owned()),
                    error: err.message.clone(),
                    summary,
                }),
                Ok(_) => receipts.push(ToolBatchReceipt {
                    call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    status: BatchReceiptStatus::Skipped,
                    code: None,
                    error: "Skipped due to another invalid call. Retry the corrected batch."
                        .to_owned(),
                    summary,
                }),
            }
        }
        let first_err = per_call[first_failed_index]
            .as_ref()
            .expect_err("indexed error present");
        return Err(RejectedBatch {
            first_failed_index,
            error_code: first_err.code.to_owned(),
            error_message: first_err.message.clone(),
            receipts,
        });
    }

    Ok(per_call.into_iter().filter_map(Result::ok).collect())
}

fn validate_single_call(
    call: &NativeToolCall,
    batch_len: usize,
    schemas: &BTreeMap<&str, &Value>,
    motor: MotorTargetMode,
    repair_json_strings: bool,
) -> Result<ValidatedToolCall, SingleCallError> {
    let canonical = canonical_tool_name(&call.name);
    let Some(decl) = schemas
        .get(canonical)
        .or_else(|| schemas.get(call.name.as_str()))
    else {
        return Err(SingleCallError {
            code: INVALID_TOOL_ARGS_CODE,
            message: format!(
                "Unknown tool `{}`; use a declared function name.",
                call.name
            ),
        });
    };

    if canonical == "finish" && batch_len != 1 {
        return Err(SingleCallError {
            code: FINISH_NOT_STANDALONE_CODE,
            message: "finish must be invoked as a standalone call with no sibling tool calls."
                .to_owned(),
        });
    }

    let raw_parsed = parse_json_strict(&call.arguments).map_err(map_repair_error)?;
    let params_schema = decl.get("parameters").unwrap_or(&Value::Null);

    let (mut args, repaired_paths) = if repair_json_strings {
        let outcome = decode_json_strings_for_tool(&call.name, &raw_parsed, params_schema)
            .map_err(map_repair_error)?;
        (outcome.value, outcome.repaired_paths)
    } else {
        (raw_parsed, Vec::new())
    };

    let Some(obj) = args.as_object_mut() else {
        return Err(SingleCallError {
            code: INVALID_TOOL_ARGS_CODE,
            message: format!("Tool `{}` arguments must be a JSON object.", call.name),
        });
    };

    normalize_call_aliases(canonical, obj)?;

    // Reject undeclared fields when schema defines properties.
    if let Some(declared_props) = params_schema.get("properties").and_then(Value::as_object) {
        for key in obj.keys() {
            if !declared_props.contains_key(key) {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: format!("Unexpected argument `{key}` for tool `{canonical}`."),
                });
            }
        }
    }

    // Verify required fields exist and are non-null.
    if let Some(required) = params_schema.get("required").and_then(Value::as_array) {
        for req in required.iter().filter_map(Value::as_str) {
            if !obj.contains_key(req) || obj.get(req).is_some_and(Value::is_null) {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: format!("Missing required argument `{req}` for tool `{canonical}`."),
                });
            }
        }
    }

    // Enforce Grounded target-mode invariant (no raw coordinates in Brain).
    if motor == MotorTargetMode::Grounded {
        enforce_grounded_target_mode(canonical, &Value::Object(obj.clone()))?;
    }

    // Enforce tool-specific invariants.
    match canonical {
        "window" | "control" | "draw_paths" => {
            let target = obj
                .get("target")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let path = obj.get("paths").and_then(Value::as_str).unwrap_or_default();
            let valid = match canonical {
                "window" => {
                    matches!(obj["op"].as_str(), Some("launch" | "focus" | "monitor"))
                        && !target.trim().is_empty()
                        && target.len() <= 480
                        && !target.chars().any(char::is_control)
                }
                "control" => {
                    motor != MotorTargetMode::Grounded
                        && obj["id"].as_u64().is_some_and(|n| (1..=10000).contains(&n))
                        && obj.get("text").is_none_or(|v| {
                            v.as_str().is_some_and(|s| {
                                !s.is_empty() && s.len() <= 4096 && !s.chars().any(char::is_control)
                            })
                        })
                }
                _ => {
                    motor != MotorTargetMode::Grounded
                        && !path.trim().is_empty()
                        && path.len() <= 16384
                        && path.lines().count() <= 96
                        && path.lines().all(|s| {
                            matches!(
                                s.split_whitespace().next(),
                                Some(
                                    "curve" | "stroke" | "sym" | "loop" | "oval" | "ink" | "mirror"
                                )
                            )
                        })
                        && !path.contains(['<', '>'])
                }
            };
            if batch_len != 1 || !valid {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message:
                        "Expected one bounded desktop step compatible with the targeting mode."
                            .into(),
                });
            }
        }
        "browser" => {
            let op = obj.get("op").and_then(Value::as_str).unwrap_or_default();
            let valid = |s: &Value| {
                s.as_str().is_some_and(|s| {
                    !s.trim().is_empty() && s.len() <= 512 && !s.chars().any(char::is_control)
                })
            };
            let extra = matches!(op, "download" | "deliver" | "revolve" | "type" | "select");
            if batch_len != 1
                || !matches!(
                    op,
                    "show"
                        | "search"
                        | "follow"
                        | "activate_tab"
                        | "open"
                        | "scan"
                        | "wait_for"
                        | "scroll_to"
                        | "click"
                        | "seek"
                        | "options"
                        | "type"
                        | "select"
                        | "download"
                        | "deliver"
                        | "revolve"
                )
                || (op == "wait_for"
                    && obj["target"]
                        .as_str()
                        .is_none_or(|s| s.chars().count() > 128))
                || !obj.get("target").is_some_and(valid)
                || match obj.get("value") {
                    Some(v) => (!extra && op != "search") || !valid(v),
                    None => extra,
                }
            {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: "Use one browser operation with the correct arguments.".into(),
                });
            }
        }
        "annotate" => {
            let Some(shapes) = obj.get("shapes").and_then(Value::as_array) else {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: "annotate.shapes must be a JSON array.".to_owned(),
                });
            };
            if shapes.is_empty() || shapes.len() > MAX_ANNOTATE_SHAPES {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: format!(
                        "annotate.shapes must contain between 1 and {MAX_ANNOTATE_SHAPES} shapes."
                    ),
                });
            }
            for (idx, shape) in shapes.iter().enumerate() {
                let Some(shape_obj) = shape.as_object() else {
                    return Err(SingleCallError {
                        code: INVALID_TOOL_ARGS_CODE,
                        message: format!("annotate.shapes[{idx}] must be an object."),
                    });
                };
                if shape_obj.len() != 1
                    || !shape_obj
                        .keys()
                        .all(|k| matches!(k.as_str(), "circle" | "box" | "arrow" | "label"))
                {
                    return Err(SingleCallError {
                        code: INVALID_TOOL_ARGS_CODE,
                        message: format!(
                            "annotate.shapes[{idx}] must supply exactly one of circle, box, arrow, or label."
                        ),
                    });
                }
            }
        }
        "action_block" => {
            let Some(steps) = obj.get("steps").and_then(Value::as_array) else {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: "action_block.steps must be a JSON array.".to_owned(),
                });
            };
            if steps.is_empty() || steps.len() > MAX_ACTION_BLOCK_STEPS {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: format!(
                        "action_block.steps must contain 1 to {MAX_ACTION_BLOCK_STEPS} steps."
                    ),
                });
            }
        }
        "finish" => {
            let status_ok = matches!(
                obj.get("status").and_then(Value::as_str),
                Some("completed" | "blocked")
            );
            let summary_ok = obj
                .get("summary")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if !status_ok || !summary_ok {
                return Err(SingleCallError {
                    code: INVALID_TOOL_ARGS_CODE,
                    message: "finish requires status in {\"completed\",\"blocked\"} and a non-empty summary."
                        .to_owned(),
                });
            }
        }
        _ => {}
    }

    Ok(ValidatedToolCall {
        id: call.id.clone(),
        original_name: call.name.clone(),
        canonical_name: canonical.to_owned(),
        arguments: args,
        repaired_paths,
    })
}

fn map_repair_error(err: JsonRepairError) -> SingleCallError {
    match err {
        JsonRepairError::DuplicateKey { .. } => SingleCallError {
            code: DUPLICATE_KEY_CODE,
            message: err.to_string(),
        },
        JsonRepairError::NonFiniteNumber { .. } => SingleCallError {
            code: NON_FINITE_NUMBER_CODE,
            message: err.to_string(),
        },
        JsonRepairError::MaxDepthExceeded { .. } | JsonRepairError::MalformedJson(_) => {
            SingleCallError {
                code: INVALID_TOOL_ARGS_CODE,
                message: err.to_string(),
            }
        }
    }
}

fn normalize_call_aliases(
    canonical: &str,
    fields: &mut Map<String, Value>,
) -> Result<(), SingleCallError> {
    let conflict = || SingleCallError {
        code: INVALID_TOOL_ARGS_CODE,
        message: format!("Conflicting argument aliases for tool `{canonical}`."),
    };

    match canonical {
        "key" => {
            if let Some(keys) = fields.remove("keys")
                && fields.insert("chord".to_owned(), keys).is_some()
            {
                return Err(conflict());
            }
            if let Some(single_key) = fields.remove("key") {
                let Some(text) = single_key.as_str() else {
                    return Err(conflict());
                };
                let arr: Vec<Value> = text
                    .split('+')
                    .map(|k| Value::String(k.trim().to_owned()))
                    .collect();
                if fields
                    .insert("chord".to_owned(), Value::Array(arr))
                    .is_some()
                {
                    return Err(conflict());
                }
            }
            if let Some(chord) = fields.get_mut("chord")
                && let Some(text) = chord.as_str()
            {
                *chord = Value::Array(
                    text.split('+')
                        .map(|k| Value::String(k.trim().to_owned()))
                        .collect(),
                );
            }
        }
        "wait" => {
            for alias in ["duration_ms", "milliseconds"] {
                if let Some(v) = fields.remove(alias)
                    && fields.insert("ms".to_owned(), v).is_some()
                {
                    return Err(conflict());
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn enforce_grounded_target_mode(canonical: &str, args: &Value) -> Result<(), SingleCallError> {
    let mismatch = || {
        SingleCallError {
        code: TARGET_MODE_MISMATCH_CODE,
        message: "TARGET_MODE_MISMATCH: Use {\"query\":\"<label>\"} only in Grounded mode; raw coordinates are forbidden.".to_owned(),
    }
    };

    let check_target_value = |val: &Value| -> bool {
        let Some(obj) = val.as_object() else {
            return false;
        };
        if obj.len() != 1 {
            return false;
        }
        let Some(q) = obj.get("query").and_then(Value::as_str) else {
            return false;
        };
        let trimmed = q.trim();
        !trimmed.is_empty()
            && !looks_like_coordinate_pair(trimmed)
            && !looks_like_coord_json(trimmed)
    };

    match canonical {
        "click" | "move" | "scroll" => {
            if !check_target_value(&args["target"]) {
                return Err(mismatch());
            }
        }
        "inspect" => {
            if let Some(t) = args.get("target")
                && !t.is_null()
                && !check_target_value(t)
            {
                return Err(mismatch());
            }
        }
        "drag" => {
            if !check_target_value(&args["from"]) || !check_target_value(&args["to"]) {
                return Err(mismatch());
            }
        }
        "action_block" => {
            if let Some(steps) = args.get("steps").and_then(Value::as_array) {
                for step in steps {
                    for sub in ["click", "move", "scroll"] {
                        if let Some(sub_args) = step.get(sub)
                            && !check_target_value(&sub_args["target"])
                        {
                            return Err(mismatch());
                        }
                    }
                }
            }
        }
        _ => {}
    }

    Ok(())
}

fn looks_like_coordinate_pair(text: &str) -> bool {
    let mut parts = text
        .trim_matches([' ', '(', ')', '[', ']'])
        .split([',', ' '])
        .filter(|s| !s.is_empty());
    let first = parts.next().is_some_and(|s| s.parse::<f64>().is_ok());
    let second = parts.next().is_some_and(|s| s.parse::<f64>().is_ok());
    first && second && parts.next().is_none()
}

fn looks_like_coord_json(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok_and(|v| {
        v.as_object().is_some_and(|o| {
            o.contains_key("x")
                || o.contains_key("y")
                || o.contains_key("point")
                || o.contains_key("bounds")
        })
    })
}

/// Extended reasoning effort tier supporting truncation step-down (`max -> xhigh -> high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EffortLevel {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl EffortLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub const fn from_router_effort(effort: ReasoningEffort) -> Self {
        match effort {
            ReasoningEffort::Low => Self::Low,
            ReasoningEffort::Medium => Self::Medium,
            ReasoningEffort::High => Self::High,
        }
    }
}

/// Deterministic step-down ladder invoked when adaptive thinking hits the output token cap.
///
/// - `Max` retries at `Some(XHigh)`, then `Some(High)`, then `None` (brevity-only fallback).
/// - `XHigh` retries at `Some(High)`, then `None` (brevity-only fallback).
/// - Other levels retry once unchanged (`None`) with [`OUTPUT_TRUNCATION_NOTICE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncationEffortLadder {
    rungs: Vec<Option<EffortLevel>>,
    cursor: usize,
}

impl TruncationEffortLadder {
    /// Constructs a ladder starting from the configured reasoning effort.
    pub fn for_configured(configured: Option<EffortLevel>) -> Self {
        let rungs = match configured {
            Some(EffortLevel::Max) => vec![Some(EffortLevel::XHigh), Some(EffortLevel::High), None],
            Some(EffortLevel::XHigh) => vec![Some(EffortLevel::High), None],
            _ => vec![None],
        };
        Self { rungs, cursor: 0 }
    }

    /// Returns the next effort level to attempt (and the brevity note), or `None` when exhausted.
    pub fn next_retry(&mut self) -> Option<(Option<EffortLevel>, &'static str)> {
        if self.cursor >= self.rungs.len() {
            return None;
        }
        let effort = self.rungs[self.cursor];
        self.cursor += 1;
        Some((effort, OUTPUT_TRUNCATION_NOTICE))
    }

    /// Skips an unsupported effort level after an upstream `400`/`422` rejection and returns
    /// the next rung (falling back to the final brevity-only retry if needed).
    pub fn on_effort_unsupported(
        &mut self,
        status_code: u16,
    ) -> Option<(Option<EffortLevel>, &'static str)> {
        if !matches!(status_code, 400 | 422) {
            return None;
        }
        self.next_retry()
    }

    /// Remaining retry rungs in this ladder.
    pub fn remaining(&self) -> usize {
        self.rungs.len().saturating_sub(self.cursor)
    }
}

/// Terminal finish classification normalized across all provider codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishKind {
    Complete,
    ToolCalls,
    Length,
    Filtered,
    Incomplete,
    Invalid,
}

/// Lightweight conversation turn representation for [`truncation_retry_history`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayTurn {
    pub role: String,
    pub content: String,
    pub is_retry_prompt: bool,
    pub finish_kind: Option<FinishKind>,
}

/// Drops trailing output-truncated responses (`FinishKind::Length`) and intermediate retry prompts,
/// appending [`OUTPUT_TRUNCATION_NOTICE`] to the preceding user request so requests/responses
/// keep alternating cleanly.
pub fn truncation_retry_history(messages: &[ReplayTurn]) -> Vec<ReplayTurn> {
    let mut history = messages.to_vec();
    while let Some(last) = history.last() {
        let trailing_truncated =
            last.role == "assistant" && last.finish_kind == Some(FinishKind::Length);
        let trailing_retry_after_truncated = last.role == "user"
            && last.is_retry_prompt
            && history.len() > 1
            && history[history.len() - 2].role == "assistant"
            && history[history.len() - 2].finish_kind == Some(FinishKind::Length);
        if trailing_truncated || trailing_retry_after_truncated {
            history.pop();
        } else {
            break;
        }
    }

    if let Some(last) = history.last_mut()
        && last.role == "user"
    {
        if !last.content.is_empty() {
            last.content.push('\n');
        }
        last.content.push_str(OUTPUT_TRUNCATION_NOTICE);
    } else {
        history.push(ReplayTurn {
            role: "user".to_owned(),
            content: OUTPUT_TRUNCATION_NOTICE.to_owned(),
            is_retry_prompt: false,
            finish_kind: None,
        });
    }
    history
}

/// Token usage snapshot reported by an upstream model attempt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
}

impl TokenUsage {
    pub fn saturating_add_assign(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
    }

    pub const fn has_values(self) -> bool {
        self.input_tokens > 0 || self.output_tokens > 0 || self.cached_input_tokens > 0
    }
}

/// Classification of an upstream provider failure for [`ModelRetryPolicy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpstreamFailure {
    Http {
        status_code: u16,
        retry_after_secs: Option<u64>,
        router_error_header: Option<String>,
    },
    Timeout,
    Transport,
}

/// Bounded retry policy handling transient HTTP 401/429/5xx failures, `Retry-After`,
/// `content_filter` retries, and discarded-token accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRetryPolicy {
    pub max_retries: usize,
    pub window_seconds: f64,
    pub base_seconds: f64,
    pub max_delay_seconds: f64,
}

impl Default for ModelRetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 4,
            window_seconds: 90.0,
            base_seconds: 2.0,
            max_delay_seconds: 30.0,
        }
    }
}

impl ModelRetryPolicy {
    /// Returns `true` when `failure` represents a transient error safe to retry.
    pub fn is_transient(failure: &UpstreamFailure) -> bool {
        match failure {
            UpstreamFailure::Timeout | UpstreamFailure::Transport => true,
            UpstreamFailure::Http {
                status_code,
                router_error_header,
                ..
            } => {
                if *status_code == 502
                    && router_error_header.as_deref() == Some("response_too_large")
                {
                    return false;
                }
                RETRYABLE_HTTP_STATUSES.contains(status_code)
            }
        }
    }

    /// Computes delay (in seconds) before 1-based `retry_index`, or `None` to stop retrying.
    ///
    /// `jitter_unit` must be in `[0.0, 1.0]` and scales the backoff between `0.5x` and `1.0x`
    /// deterministically so callers and tests can control randomness cleanly.
    pub fn retry_delay_secs(
        &self,
        failure: &UpstreamFailure,
        retry_index: usize,
        elapsed_secs: f64,
        jitter_unit: f64,
    ) -> Option<f64> {
        if retry_index == 0 || retry_index > self.max_retries {
            return None;
        }
        let is_transient_auth = matches!(
            failure,
            UpstreamFailure::Http {
                status_code: 401,
                ..
            }
        );
        if !Self::is_transient(failure)
            && !(is_transient_auth && retry_index <= AUTH_TRANSIENT_RETRIES)
        {
            return None;
        }

        let shift = (retry_index - 1).min(16) as u32;
        let exp = self.base_seconds * f64::from(1u32 << shift);
        let jitter_scale = 0.5 + 0.5 * jitter_unit.clamp(0.0, 1.0);
        let mut delay = exp.min(self.max_delay_seconds) * jitter_scale;

        if is_transient_auth {
            delay = delay.max(AUTH_TRANSIENT_BACKOFF_SECS);
        }
        if let UpstreamFailure::Http {
            retry_after_secs: Some(ra),
            ..
        } = failure
        {
            delay = delay.max(*ra as f64);
        }

        if elapsed_secs + delay <= self.window_seconds {
            Some(delay)
        } else {
            None
        }
    }

    /// Returns `true` when a `content_filter` response may be retried.
    pub fn allow_content_filter_retry(
        &self,
        total_retry_index: usize,
        filtered_retry_index: usize,
        elapsed_secs: f64,
    ) -> bool {
        total_retry_index > 0
            && total_retry_index <= self.max_retries
            && filtered_retry_index > 0
            && filtered_retry_index <= CONTENT_FILTER_RETRIES
            && elapsed_secs < self.window_seconds
    }
}

/// Tracks tokens consumed by discarded `content_filter` attempts so billing/metering stays honest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscardedUsageAccumulator {
    discarded: TokenUsage,
    filtered_attempts: usize,
}

impl DiscardedUsageAccumulator {
    pub fn record_filtered(&mut self, usage: TokenUsage) {
        self.discarded.saturating_add_assign(usage);
        self.filtered_attempts += 1;
    }

    pub const fn filtered_attempts(&self) -> usize {
        self.filtered_attempts
    }

    pub const fn discarded_usage(&self) -> TokenUsage {
        self.discarded
    }

    /// Folds discarded retry tokens into the final kept response's [`TokenUsage`].
    pub fn merge_into_kept(&self, mut kept: TokenUsage) -> TokenUsage {
        kept.saturating_add_assign(self.discarded);
        kept
    }
}

/// Provider-native thinking/reasoning artifact preserved verbatim across multi-turn replays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SignedThinkingBlock {
    /// Anthropic signed `thinking` content block (`signature` MUST be non-empty).
    AnthropicSigned { thinking: String, signature: String },
    /// Anthropic `redacted_thinking` opaque block (`data` preserved verbatim).
    AnthropicRedacted { data: String },
    /// Gemini raw ordered `parts` preserving `{"thought": true, "thoughtSignature": "..."}`.
    GeminiSignedParts { parts: Vec<Value> },
    /// OpenAI Responses `{"type":"reasoning","encrypted_content":...}` output item.
    OpenAiEncryptedReasoning { item: Value },
    /// DeepSeek `reasoning_content` string required on assistant replay in reasoning mode.
    DeepSeekReasoning { reasoning_content: String },
    /// Ollama native `message.thinking` field.
    OllamaThinking { thinking: String },
}

/// Decoded assistant turn retaining text, ordered tool calls, signed thinking artifacts, and usage.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AssistantTurn {
    pub text: String,
    pub calls: Vec<NativeToolCall>,
    pub thinking_blocks: Vec<SignedThinkingBlock>,
    /// Preserves raw provider output ordering (e.g. OpenAI Responses output items).
    pub raw_output_items: Vec<Value>,
    pub finish_kind: Option<FinishKind>,
    pub usage: TokenUsage,
}

/// Multi-provider native JSON tool-calling request/response & multi-turn replay codec.
pub struct NativeToolCodec;

impl NativeToolCodec {
    /// Encodes canonical desktop tool declarations into provider-native wire format.
    ///
    /// Returns `Value::Null` for [`ProviderWireDialect::SubscriptionCliFallback`], signaling
    /// the caller to keep SkyStrike's `<actions>` text DSL.
    pub fn encode_tools(
        dialect: ProviderWireDialect,
        declarations: &[Value],
        compat: &ModelCompatibility,
        anthropic_cache_breakpoint: bool,
    ) -> Value {
        if !dialect.supports_native_json_tools() {
            return Value::Null;
        }

        let mut adapted: Vec<Value> = declarations
            .iter()
            .map(|decl| SchemaCompat::apply(decl, compat))
            .collect();

        match dialect {
            ProviderWireDialect::OpenAiResponses => Value::Array(
                adapted
                    .into_iter()
                    .map(|mut tool| {
                        tool["type"] = json!("function");
                        tool["strict"] = json!(false);
                        tool
                    })
                    .collect(),
            ),
            ProviderWireDialect::OpenAiChat
            | ProviderWireDialect::DeepSeek
            | ProviderWireDialect::Ollama => Value::Array(
                adapted
                    .into_iter()
                    .map(|tool| json!({ "type": "function", "function": tool }))
                    .collect(),
            ),
            ProviderWireDialect::Anthropic => {
                let mut tools: Vec<Value> = adapted
                    .into_iter()
                    .map(|tool| {
                        json!({
                            "name": tool["name"],
                            "description": tool["description"],
                            "input_schema": tool["parameters"],
                        })
                    })
                    .collect();
                if anthropic_cache_breakpoint && let Some(last) = tools.last_mut() {
                    last["cache_control"] = json!({ "type": "ephemeral" });
                }
                Value::Array(tools)
            }
            ProviderWireDialect::Gemini => {
                for tool in &mut adapted {
                    *tool = SchemaCompat::strip_additional_properties(tool);
                }
                json!([{ "functionDeclarations": adapted }])
            }
            ProviderWireDialect::SubscriptionCliFallback => Value::Null,
        }
    }

    /// Builds request-level reasoning/replay configuration headers & body fragments.
    pub fn configure_replay_request(
        dialect: ProviderWireDialect,
        body: &mut Value,
        effort: Option<EffortLevel>,
    ) {
        match dialect {
            ProviderWireDialect::OpenAiResponses => {
                body["store"] = json!(false);
                body["include"] = json!(["reasoning.encrypted_content"]);
                if let Some(level) = effort {
                    body["reasoning"] = json!({ "effort": level.as_str() });
                }
            }
            ProviderWireDialect::OpenAiChat => {
                if let Some(level) = effort {
                    body["reasoning_effort"] = json!(level.as_str());
                }
            }
            ProviderWireDialect::DeepSeek => {
                if let Some(level) = effort {
                    body["thinking"] = json!({ "type": "enabled" });
                    body["reasoning_effort"] = json!(level.as_str());
                } else {
                    body["thinking"] = json!({ "type": "disabled" });
                }
            }
            ProviderWireDialect::Anthropic => {
                if let Some(level) = effort {
                    let budget = match level {
                        EffortLevel::Low => 1024,
                        EffortLevel::Medium => 2048,
                        EffortLevel::High => 4096,
                        EffortLevel::XHigh | EffortLevel::Max => 8192,
                    };
                    body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
                }
            }
            ProviderWireDialect::Gemini => {
                if let Some(level) = effort {
                    let mapped = match level {
                        EffortLevel::Low => "LOW",
                        EffortLevel::Medium => "MEDIUM",
                        EffortLevel::High => "HIGH",
                        EffortLevel::XHigh | EffortLevel::Max => "XHIGH",
                    };
                    body["generationConfig"]["thinkingConfig"] = json!({ "thinkingLevel": mapped });
                }
            }
            ProviderWireDialect::Ollama => {
                if let Some(level) = effort {
                    let mapped = match level {
                        EffortLevel::Low => "low",
                        EffortLevel::Medium => "medium",
                        EffortLevel::High | EffortLevel::XHigh | EffortLevel::Max => "high",
                    };
                    body["think"] = json!(mapped);
                }
            }
            ProviderWireDialect::SubscriptionCliFallback => {}
        }
    }

    /// Parses a complete provider JSON response payload into an [`AssistantTurn`], preserving
    /// signed thinking blocks, `thoughtSignature`, `reasoning.encrypted_content`, and `extra_content`.
    pub fn decode_response(
        dialect: ProviderWireDialect,
        payload: &Value,
    ) -> Result<AssistantTurn, ProviderError> {
        match dialect {
            ProviderWireDialect::OpenAiResponses => decode_openai_responses(payload),
            ProviderWireDialect::OpenAiChat => decode_openai_chat(payload, false),
            ProviderWireDialect::DeepSeek => decode_openai_chat(payload, true),
            ProviderWireDialect::Anthropic => decode_anthropic(payload),
            ProviderWireDialect::Gemini => decode_gemini(payload),
            ProviderWireDialect::Ollama => decode_ollama(payload),
            ProviderWireDialect::SubscriptionCliFallback => Err(ProviderError::Config(
                "Subscription CLI fallback uses <actions> DSL, not native JSON tool decoding"
                    .to_owned(),
            )),
        }
    }

    /// Encodes a prior [`AssistantTurn`] into provider-native replay messages preserving all
    /// signed thinking blocks, `thoughtSignature`, `reasoning.encrypted_content`, and `extra_content`.
    pub fn encode_assistant_replay(
        dialect: ProviderWireDialect,
        turn: &AssistantTurn,
        deepseek_reasoning_required: bool,
    ) -> Result<Vec<Value>, ProviderError> {
        match dialect {
            ProviderWireDialect::OpenAiResponses => {
                if !turn.raw_output_items.is_empty() {
                    return Ok(turn.raw_output_items.clone());
                }
                let mut items = Vec::new();
                for block in &turn.thinking_blocks {
                    if let SignedThinkingBlock::OpenAiEncryptedReasoning { item } = block {
                        items.push(item.clone());
                    }
                }
                if !turn.text.is_empty() {
                    items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": turn.text,
                    }));
                }
                for call in &turn.calls {
                    items.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }));
                }
                Ok(items)
            }
            ProviderWireDialect::OpenAiChat | ProviderWireDialect::DeepSeek => {
                let mut msg = json!({
                    "role": "assistant",
                    "content": turn.text,
                });
                if dialect == ProviderWireDialect::DeepSeek {
                    let reasoning = turn.thinking_blocks.iter().find_map(|b| match b {
                        SignedThinkingBlock::DeepSeekReasoning { reasoning_content } => {
                            Some(reasoning_content.as_str())
                        }
                        _ => None,
                    });
                    if let Some(rc) = reasoning {
                        msg["reasoning_content"] = json!(rc);
                    } else if deepseek_reasoning_required {
                        return Err(ProviderError::Transport(
                            "Missing DeepSeek reasoning_content required for multi-turn replay"
                                .to_owned(),
                        ));
                    }
                }
                if !turn.calls.is_empty() {
                    let tool_calls: Vec<Value> = turn
                        .calls
                        .iter()
                        .map(|call| {
                            let mut part = json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                            });
                            if let Some(extra) = &call.extra_content {
                                part["extra_content"] = extra.clone();
                            }
                            part
                        })
                        .collect();
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                Ok(vec![msg])
            }
            ProviderWireDialect::Anthropic => {
                let mut content = Vec::new();
                for block in &turn.thinking_blocks {
                    match block {
                        SignedThinkingBlock::AnthropicSigned {
                            thinking,
                            signature,
                        } => {
                            if signature.is_empty() {
                                return Err(ProviderError::Transport(
                                    "Incomplete Anthropic thinking block: empty signature"
                                        .to_owned(),
                                ));
                            }
                            content.push(json!({
                                "type": "thinking",
                                "thinking": thinking,
                                "signature": signature,
                            }));
                        }
                        SignedThinkingBlock::AnthropicRedacted { data } => {
                            content.push(json!({
                                "type": "redacted_thinking",
                                "data": data,
                            }));
                        }
                        _ => {}
                    }
                }
                if !turn.text.is_empty() {
                    content.push(json!({ "type": "text", "text": turn.text }));
                }
                for call in &turn.calls {
                    let input = serde_json::from_str::<Value>(&call.arguments)
                        .ok()
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    content.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": input,
                    }));
                }
                Ok(vec![json!({ "role": "assistant", "content": content })])
            }
            ProviderWireDialect::Gemini => {
                if let Some(parts) = turn.thinking_blocks.iter().find_map(|b| match b {
                    SignedThinkingBlock::GeminiSignedParts { parts } => Some(parts.clone()),
                    _ => None,
                }) {
                    return Ok(vec![json!({ "role": "model", "parts": parts })]);
                }
                let mut parts = Vec::new();
                if !turn.text.is_empty() {
                    parts.push(json!({ "text": turn.text }));
                }
                for call in &turn.calls {
                    let args = serde_json::from_str::<Value>(&call.arguments)
                        .unwrap_or_else(|_| json!({}));
                    let mut fc = json!({ "name": call.name, "args": args });
                    if let Some(id) = &call.extra_content {
                        fc["id"] = id.clone();
                    }
                    parts.push(json!({ "functionCall": fc }));
                }
                Ok(vec![json!({ "role": "model", "parts": parts })])
            }
            ProviderWireDialect::Ollama => {
                let mut msg = json!({
                    "role": "assistant",
                    "content": turn.text,
                });
                if let Some(thinking) = turn.thinking_blocks.iter().find_map(|b| match b {
                    SignedThinkingBlock::OllamaThinking { thinking } => Some(thinking),
                    _ => None,
                }) {
                    msg["thinking"] = json!(thinking);
                }
                if !turn.calls.is_empty() {
                    let calls: Vec<Value> = turn
                        .calls
                        .iter()
                        .map(|call| {
                            let args = serde_json::from_str::<Value>(&call.arguments)
                                .unwrap_or_else(|_| json!({}));
                            json!({
                                "function": {
                                    "name": call.name,
                                    "arguments": args,
                                }
                            })
                        })
                        .collect();
                    msg["tool_calls"] = Value::Array(calls);
                }
                Ok(vec![msg])
            }
            ProviderWireDialect::SubscriptionCliFallback => Ok(vec![json!({
                "role": "assistant",
                "content": turn.text,
            })]),
        }
    }

    /// Encodes tool results (including atomic rejection receipts) into provider-native messages.
    pub fn encode_tool_results(
        dialect: ProviderWireDialect,
        results: &[(NativeToolCall, Value)],
    ) -> Vec<Value> {
        match dialect {
            ProviderWireDialect::OpenAiResponses => results
                .iter()
                .map(|(call, result)| {
                    json!({
                        "type": "function_call_output",
                        "call_id": call.id,
                        "output": result.to_string(),
                    })
                })
                .collect(),
            ProviderWireDialect::OpenAiChat | ProviderWireDialect::DeepSeek => results
                .iter()
                .map(|(call, result)| {
                    json!({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result.to_string(),
                    })
                })
                .collect(),
            ProviderWireDialect::Ollama => results
                .iter()
                .map(|(call, result)| {
                    json!({
                        "role": "tool",
                        "tool_name": call.name,
                        "content": result.to_string(),
                    })
                })
                .collect(),
            ProviderWireDialect::Anthropic => {
                let blocks: Vec<Value> = results
                    .iter()
                    .map(|(call, result)| {
                        json!({
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": result.to_string(),
                        })
                    })
                    .collect();
                vec![json!({ "role": "user", "content": blocks })]
            }
            ProviderWireDialect::Gemini => {
                let parts: Vec<Value> = results
                    .iter()
                    .map(|(call, result)| {
                        let mut response = json!({
                            "name": call.name,
                            "response": { "result": result },
                        });
                        if let Some(id) = &call.extra_content {
                            response["id"] = id.clone();
                        }
                        json!({ "functionResponse": response })
                    })
                    .collect();
                vec![json!({ "role": "user", "parts": parts })]
            }
            ProviderWireDialect::SubscriptionCliFallback => Vec::new(),
        }
    }
}

fn decode_openai_responses(payload: &Value) -> Result<AssistantTurn, ProviderError> {
    let mut turn = AssistantTurn::default();
    if let Some(usage) = payload.get("usage") {
        turn.usage = TokenUsage {
            input_tokens: usage["input_tokens"].as_u64().unwrap_or(0),
            output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
            cached_input_tokens: usage
                .pointer("/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        };
    }

    if let Some(outputs) = payload.get("output").and_then(Value::as_array) {
        for item in outputs {
            turn.raw_output_items.push(item.clone());
            match item.get("type").and_then(Value::as_str) {
                Some("reasoning") => {
                    turn.thinking_blocks
                        .push(SignedThinkingBlock::OpenAiEncryptedReasoning { item: item.clone() });
                }
                Some("message") => {
                    if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for part in content {
                            if let Some(text) = part.get("text").and_then(Value::as_str) {
                                turn.text.push_str(text);
                            }
                        }
                    } else if let Some(text) = item.get("content").and_then(Value::as_str) {
                        turn.text.push_str(text);
                    }
                }
                Some("function_call") => {
                    let id = item.get("call_id").and_then(Value::as_str).ok_or_else(|| {
                        ProviderError::Transport("Missing Responses call_id".into())
                    })?;
                    let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
                        ProviderError::Transport("Missing Responses tool name".into())
                    })?;
                    let arguments = item
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}")
                        .to_owned();
                    turn.calls.push(NativeToolCall {
                        id: id.to_owned(),
                        name: name.to_owned(),
                        arguments,
                        extra_content: None,
                    });
                }
                _ => {}
            }
        }
    }

    turn.finish_kind = Some(match payload.get("status").and_then(Value::as_str) {
        Some("incomplete") => match payload
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
        {
            Some("max_output_tokens") => FinishKind::Length,
            Some("content_filter") => FinishKind::Filtered,
            _ => FinishKind::Incomplete,
        },
        Some("completed") if !turn.calls.is_empty() => FinishKind::ToolCalls,
        Some("completed") => FinishKind::Complete,
        _ => FinishKind::Invalid,
    });
    Ok(turn)
}

fn decode_openai_chat(payload: &Value, is_deepseek: bool) -> Result<AssistantTurn, ProviderError> {
    let mut turn = AssistantTurn::default();
    if let Some(usage) = payload.get("usage") {
        turn.usage = TokenUsage {
            input_tokens: usage["prompt_tokens"].as_u64().unwrap_or(0),
            output_tokens: usage["completion_tokens"].as_u64().unwrap_or(0),
            cached_input_tokens: usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        };
    }

    let choice = payload
        .pointer("/choices/0")
        .ok_or_else(|| ProviderError::Transport("Missing choices[0] in chat response".into()))?;
    let message = choice
        .get("message")
        .or_else(|| choice.get("delta"))
        .ok_or_else(|| ProviderError::Transport("Missing message in chat choice".into()))?;

    if let Some(text) = message.get("content").and_then(Value::as_str) {
        turn.text.push_str(text);
    }
    if let Some(rc) = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .or_else(|| message.get("reasoning").and_then(Value::as_str))
        && is_deepseek
    {
        turn.thinking_blocks
            .push(SignedThinkingBlock::DeepSeekReasoning {
                reasoning_content: rc.to_owned(),
            });
    }

    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (idx, part) in calls.iter().enumerate() {
            let id = part
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("call_{idx}"));
            let func = part.get("function").ok_or_else(|| {
                ProviderError::Transport("Missing function object in tool_call".into())
            })?;
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ProviderError::Transport("Missing tool_call function name".into())
                })?;
            let arguments = match func.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(obj @ Value::Object(_)) => obj.to_string(),
                None | Some(Value::Null) => "{}".to_owned(),
                _ => {
                    return Err(ProviderError::Transport(
                        "Invalid tool_call arguments type".into(),
                    ));
                }
            };
            let extra_content = part.get("extra_content").filter(|v| !v.is_null()).cloned();
            turn.calls.push(NativeToolCall {
                id,
                name: name.to_owned(),
                arguments,
                extra_content,
            });
        }
    }

    turn.finish_kind = Some(match choice.get("finish_reason").and_then(Value::as_str) {
        Some("length") => FinishKind::Length,
        Some("content_filter") => FinishKind::Filtered,
        Some("tool_calls") if !turn.calls.is_empty() => FinishKind::ToolCalls,
        Some("stop") if !turn.calls.is_empty() => FinishKind::ToolCalls,
        Some("stop") => FinishKind::Complete,
        _ => FinishKind::Invalid,
    });
    Ok(turn)
}

fn decode_anthropic(payload: &Value) -> Result<AssistantTurn, ProviderError> {
    let mut turn = AssistantTurn::default();
    if let Some(usage) = payload.get("usage") {
        let cached = usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
        let created = usage["cache_creation_input_tokens"].as_u64().unwrap_or(0);
        turn.usage = TokenUsage {
            input_tokens: usage["input_tokens"]
                .as_u64()
                .unwrap_or(0)
                .saturating_add(cached)
                .saturating_add(created),
            output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
            cached_input_tokens: cached,
        };
    }

    let blocks = payload
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ProviderError::Transport("Missing content array in Anthropic reply".into())
        })?;

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    turn.text.push_str(text);
                }
            }
            Some("thinking") => {
                let thinking = block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let signature = block
                    .get("signature")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                if signature.is_empty() {
                    return Err(ProviderError::Transport(
                        "Incomplete Anthropic thinking block: missing signature".to_owned(),
                    ));
                }
                turn.thinking_blocks
                    .push(SignedThinkingBlock::AnthropicSigned {
                        thinking,
                        signature,
                    });
            }
            Some("redacted_thinking") => {
                let data = block
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ProviderError::Transport(
                            "Missing data in Anthropic redacted_thinking".into(),
                        )
                    })?;
                turn.thinking_blocks
                    .push(SignedThinkingBlock::AnthropicRedacted {
                        data: data.to_owned(),
                    });
            }
            Some("tool_use") => {
                let id = block.get("id").and_then(Value::as_str).ok_or_else(|| {
                    ProviderError::Transport("Missing Anthropic tool_use id".into())
                })?;
                let name = block.get("name").and_then(Value::as_str).ok_or_else(|| {
                    ProviderError::Transport("Missing Anthropic tool_use name".into())
                })?;
                let arguments = block
                    .get("input")
                    .map_or_else(|| "{}".to_owned(), Value::to_string);
                turn.calls.push(NativeToolCall {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    arguments,
                    extra_content: None,
                });
            }
            _ => {}
        }
    }

    turn.finish_kind = Some(match payload.get("stop_reason").and_then(Value::as_str) {
        Some("max_tokens" | "model_context_window_exceeded") => FinishKind::Length,
        Some("refusal" | "content_filter") => FinishKind::Filtered,
        Some("pause_turn") => FinishKind::Incomplete,
        Some("tool_use") if !turn.calls.is_empty() => FinishKind::ToolCalls,
        Some("end_turn" | "stop_sequence") => FinishKind::Complete,
        _ => FinishKind::Invalid,
    });
    Ok(turn)
}

fn decode_gemini(payload: &Value) -> Result<AssistantTurn, ProviderError> {
    let mut turn = AssistantTurn::default();
    if let Some(usage) = payload.get("usageMetadata") {
        turn.usage = TokenUsage {
            input_tokens: usage["promptTokenCount"].as_u64().unwrap_or(0),
            output_tokens: usage["candidatesTokenCount"].as_u64().unwrap_or(0),
            cached_input_tokens: usage["cachedContentTokenCount"].as_u64().unwrap_or(0),
        };
    }

    if payload
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
        .is_some()
    {
        turn.finish_kind = Some(FinishKind::Filtered);
        return Ok(turn);
    }

    let candidate = payload
        .pointer("/candidates/0")
        .ok_or_else(|| ProviderError::Transport("Missing candidates[0] in Gemini reply".into()))?;

    let parts = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    for (idx, part) in parts.iter().enumerate() {
        if let Some(fc) = part.get("functionCall") {
            let name = fc.get("name").and_then(Value::as_str).ok_or_else(|| {
                ProviderError::Transport("Missing Gemini functionCall name".into())
            })?;
            let wire_id = fc.get("id").and_then(Value::as_str);
            let arguments = fc
                .get("args")
                .map_or_else(|| "{}".to_owned(), Value::to_string);
            turn.calls.push(NativeToolCall {
                id: wire_id
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("gemini_call_{idx}")),
                name: name.to_owned(),
                arguments,
                extra_content: wire_id.map(|id| json!(id)),
            });
        } else if part.get("thought") != Some(&Value::Bool(true))
            && let Some(text) = part.get("text").and_then(Value::as_str)
        {
            turn.text.push_str(text);
        }
    }

    if !parts.is_empty() {
        turn.thinking_blocks
            .push(SignedThinkingBlock::GeminiSignedParts { parts });
    }

    turn.finish_kind = Some(
        match candidate.get("finishReason").and_then(Value::as_str) {
            Some("MAX_TOKENS") => FinishKind::Length,
            Some(
                "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
                | "IMAGE_SAFETY",
            ) => FinishKind::Filtered,
            Some("MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL") => FinishKind::Invalid,
            Some("STOP") | None if !turn.calls.is_empty() => FinishKind::ToolCalls,
            Some("STOP") | None => FinishKind::Complete,
            _ => FinishKind::Incomplete,
        },
    );
    Ok(turn)
}

fn decode_ollama(payload: &Value) -> Result<AssistantTurn, ProviderError> {
    let mut turn = AssistantTurn {
        usage: TokenUsage {
            input_tokens: payload["prompt_eval_count"].as_u64().unwrap_or(0),
            output_tokens: payload["eval_count"].as_u64().unwrap_or(0),
            cached_input_tokens: 0,
        },
        ..Default::default()
    };

    let msg = payload
        .get("message")
        .ok_or_else(|| ProviderError::Transport("Missing message in Ollama reply".into()))?;
    if let Some(text) = msg.get("content").and_then(Value::as_str) {
        turn.text.push_str(text);
    }
    if let Some(thinking) = msg.get("thinking").and_then(Value::as_str)
        && !thinking.is_empty()
    {
        turn.thinking_blocks
            .push(SignedThinkingBlock::OllamaThinking {
                thinking: thinking.to_owned(),
            });
    }
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for (idx, call) in calls.iter().enumerate() {
            let func = call
                .get("function")
                .ok_or_else(|| ProviderError::Transport("Missing Ollama tool function".into()))?;
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ProviderError::Transport("Missing Ollama tool name".into()))?;
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("ollama_call_{idx}"));
            let arguments = match func.get("arguments") {
                Some(obj @ Value::Object(_)) => obj.to_string(),
                None | Some(Value::Null) => "{}".to_owned(),
                Some(Value::String(s)) => {
                    let parsed = parse_json_strict(s)
                        .map_err(|e| ProviderError::Transport(e.to_string()))?;
                    if !parsed.is_object() {
                        return Err(ProviderError::Transport(
                            "Ollama stringified tool arguments must decode to an object".into(),
                        ));
                    }
                    parsed.to_string()
                }
                _ => {
                    return Err(ProviderError::Transport(
                        "Invalid Ollama tool arguments".into(),
                    ));
                }
            };
            turn.calls.push(NativeToolCall {
                id,
                name: name.to_owned(),
                arguments,
                extra_content: None,
            });
        }
    }

    turn.finish_kind = Some(if payload["done_reason"] == "length" {
        FinishKind::Length
    } else if !turn.calls.is_empty() {
        FinishKind::ToolCalls
    } else if payload["done"] == Value::Bool(true) {
        FinishKind::Complete
    } else {
        FinishKind::Incomplete
    });
    Ok(turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_schema_uses_xy_tuples_and_batches_annotate_saving_significant_bytes() {
        let full =
            desktop_tool_declarations(MotorTargetMode::Direct, ToolSchemaProfile::Full, false);
        let compact =
            desktop_tool_declarations(MotorTargetMode::Direct, ToolSchemaProfile::Compact, false);

        let full_bytes = serde_json::to_string(&full).unwrap().len();
        let compact_bytes = serde_json::to_string(&compact).unwrap().len();
        assert!(
            compact_bytes < full_bytes,
            "compact ({compact_bytes}) must be smaller than full ({full_bytes})"
        );

        let names: Vec<&str> = compact.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"annotate"));
        assert!(!names.contains(&"circle"));
        assert!(!names.contains(&"box"));
        assert!(!names.contains(&"arrow"));
        assert!(!names.contains(&"label"));

        let click = compact.iter().find(|t| t["name"] == "click").unwrap();
        assert_eq!(click["parameters"]["properties"]["target"]["type"], "array");
        assert_eq!(click["parameters"]["properties"]["target"]["minItems"], 2);
        assert_eq!(click["parameters"]["properties"]["target"]["maxItems"], 2);
    }

    #[test]
    fn subscription_clis_preserve_actions_dsl_fallback() {
        for route in [
            ProviderRoute::ChatGptCodex,
            ProviderRoute::ClaudeCode,
            ProviderRoute::GeminiCli,
            ProviderRoute::AntigravityCli,
        ] {
            let dialect = ProviderWireDialect::from_route(route, true);
            assert_eq!(dialect, ProviderWireDialect::SubscriptionCliFallback);
            assert!(!dialect.supports_native_json_tools());
            let encoded = NativeToolCodec::encode_tools(
                dialect,
                &desktop_tool_declarations(
                    MotorTargetMode::Direct,
                    ToolSchemaProfile::Compact,
                    false,
                ),
                &ModelCompatibility::default(),
                false,
            );
            assert!(encoded.is_null());
        }
    }

    #[test]
    fn atomic_batch_rejection_marks_siblings_skipped_and_enforces_max_corrections_2() {
        let decls =
            desktop_tool_declarations(MotorTargetMode::Grounded, ToolSchemaProfile::Compact, false);
        let calls = vec![
            NativeToolCall {
                id: "c1".into(),
                name: "click".into(),
                arguments: r#"{"target":{"query":"Save"}}"#.into(),
                extra_content: None,
            },
            NativeToolCall {
                id: "c2".into(),
                name: "click".into(),
                arguments: r#"{"target":{"point":{"x":0.5,"y":0.5}}}"#.into(),
                extra_content: None,
            },
            NativeToolCall {
                id: "c3".into(),
                name: "wait".into(),
                arguments: r#"{"ms":250}"#.into(),
                extra_content: None,
            },
        ];

        let rejected =
            validate_tool_batch(&calls, &decls, MotorTargetMode::Grounded, true, true).unwrap_err();
        assert_eq!(rejected.first_failed_index, 1);
        assert_eq!(rejected.error_code, TARGET_MODE_MISMATCH_CODE);
        assert_eq!(rejected.receipts.len(), 3);
        assert_eq!(rejected.receipts[0].status, BatchReceiptStatus::Skipped);
        assert_eq!(
            rejected.receipts[0].summary.as_deref(),
            Some(SCHEMA_CORRECTION_SUMMARY)
        );
        assert_eq!(rejected.receipts[1].status, BatchReceiptStatus::Failed);
        assert_eq!(
            rejected.receipts[1].code.as_deref(),
            Some(TARGET_MODE_MISMATCH_CODE)
        );
        assert_eq!(rejected.receipts[2].status, BatchReceiptStatus::Skipped);

        let mut tracker = SchemaCorrectionTracker::new();
        assert_eq!(tracker.record_rejection().unwrap(), 1);
        assert_eq!(tracker.record_rejection().unwrap(), 0);
        assert!(tracker.record_rejection().is_err());
        tracker.reset();
        assert_eq!(tracker.rejections(), 0);
    }

    #[test]
    fn schema_compat_flattens_action_union_strips_patterns_and_additional_properties() {
        let union_schema = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            { "$ref": "#/$defs/ClickAction" },
                            { "$ref": "#/$defs/TypeAction" }
                        ]
                    }
                }
            },
            "$defs": {
                "ClickAction": {
                    "type": "object",
                    "properties": {
                        "action": { "const": "click" },
                        "ref": { "type": "string", "pattern": "^@e[1-9][0-9]*$" },
                        "count": { "type": "integer", "minimum": 1, "maximum": 3 }
                    },
                    "required": ["action", "ref"]
                },
                "TypeAction": {
                    "type": "object",
                    "properties": {
                        "action": { "const": "type_text" },
                        "text": { "type": "string" }
                    },
                    "required": ["action", "text"]
                },
                "UnusedDef": { "type": "string" }
            }
        });

        let flat = SchemaCompat::flatten_action_union(&union_schema);
        let items = flat.pointer("/properties/actions/items").unwrap();
        assert_eq!(items["type"], "object");
        assert_eq!(
            items["properties"]["action"]["enum"],
            json!(["click", "type_text"])
        );
        assert!(flat.get("$defs").is_none());

        let no_patterns = SchemaCompat::strip_patterns(&flat);
        assert!(
            no_patterns
                .pointer("/properties/actions/items/properties/ref/pattern")
                .is_none()
        );

        let no_additional = SchemaCompat::strip_additional_properties(&no_patterns);
        assert!(no_additional.get("additionalProperties").is_none());
    }

    #[test]
    fn role_compatibility_overrides_merge_cleanly() {
        let mut table = RoleCompatibilityTable::default();
        table.per_role.insert(
            ModelRole::Planner,
            ModelCompatibilityOverride {
                parallel_tool_calls: Some(false),
                omit_tool_patterns: Some(true),
                ..Default::default()
            },
        );
        let resolved = table.resolve(
            ModelRole::Planner,
            ProviderWireDialect::OpenAiChat,
            "qwen3.6-35b-a3b",
        );
        assert_eq!(resolved.coordinate_scale, Some(CoordinateScale::Norm1000));
        assert!(resolved.flat_actions);
        assert!(resolved.verify_in_place);
        assert!(resolved.omit_tool_patterns);
        assert_eq!(resolved.parallel_tool_calls, Some(false));
    }

    #[test]
    fn truncation_effort_ladder_and_history_pruning() {
        let mut ladder = TruncationEffortLadder::for_configured(Some(EffortLevel::Max));
        assert_eq!(ladder.next_retry().unwrap().0, Some(EffortLevel::XHigh));
        // Provider rejects xhigh with 400 -> immediately steps to High.
        assert_eq!(
            ladder.on_effort_unsupported(400).unwrap().0,
            Some(EffortLevel::High)
        );
        assert_eq!(ladder.next_retry().unwrap().0, None);
        assert!(ladder.next_retry().is_none());

        let history = vec![
            ReplayTurn {
                role: "user".into(),
                content: "Write the report".into(),
                is_retry_prompt: false,
                finish_kind: None,
            },
            ReplayTurn {
                role: "assistant".into(),
                content: "partial cut off...".into(),
                is_retry_prompt: false,
                finish_kind: Some(FinishKind::Length),
            },
            ReplayTurn {
                role: "user".into(),
                content: "retry invalid args".into(),
                is_retry_prompt: true,
                finish_kind: None,
            },
            ReplayTurn {
                role: "assistant".into(),
                content: "partial again...".into(),
                is_retry_prompt: false,
                finish_kind: Some(FinishKind::Length),
            },
        ];
        let trimmed = truncation_retry_history(&history);
        assert_eq!(trimmed.len(), 1);
        assert_eq!(trimmed[0].role, "user");
        assert!(trimmed[0].content.contains("Write the report"));
        assert!(trimmed[0].content.contains(OUTPUT_TRUNCATION_NOTICE));
    }

    #[test]
    fn retry_policy_handles_401_429_502_limit_and_content_filter_discarded_tokens() {
        let policy = ModelRetryPolicy::default();
        let err_401 = UpstreamFailure::Http {
            status_code: 401,
            retry_after_secs: None,
            router_error_header: None,
        };
        let d1 = policy.retry_delay_secs(&err_401, 1, 0.0, 0.5).unwrap();
        assert!(d1 >= AUTH_TRANSIENT_BACKOFF_SECS);
        assert!(policy.retry_delay_secs(&err_401, 3, 0.0, 0.5).is_none());

        let err_too_large = UpstreamFailure::Http {
            status_code: 502,
            retry_after_secs: None,
            router_error_header: Some("response_too_large".into()),
        };
        assert!(!ModelRetryPolicy::is_transient(&err_too_large));
        assert!(
            policy
                .retry_delay_secs(&err_too_large, 1, 0.0, 0.5)
                .is_none()
        );

        let err_429 = UpstreamFailure::Http {
            status_code: 429,
            retry_after_secs: Some(12),
            router_error_header: None,
        };
        assert_eq!(policy.retry_delay_secs(&err_429, 1, 0.0, 0.0), Some(12.0));

        assert!(policy.allow_content_filter_retry(1, 1, 1.0));
        assert!(policy.allow_content_filter_retry(2, 2, 1.0));
        assert!(!policy.allow_content_filter_retry(3, 3, 1.0));

        let mut acc = DiscardedUsageAccumulator::default();
        acc.record_filtered(TokenUsage {
            input_tokens: 1000,
            output_tokens: 200,
            cached_input_tokens: 500,
        });
        let merged = acc.merge_into_kept(TokenUsage {
            input_tokens: 1000,
            output_tokens: 150,
            cached_input_tokens: 800,
        });
        assert_eq!(merged.input_tokens, 2000);
        assert_eq!(merged.output_tokens, 350);
        assert_eq!(merged.cached_input_tokens, 1300);
    }

    #[test]
    fn multi_turn_replay_preserves_signed_thinking_thought_signature_and_encrypted_reasoning() {
        // 1. Anthropic signed thinking + tool_use
        let anthropic_payload = json!({
            "stop_reason": "tool_use",
            "content": [
                { "type": "thinking", "thinking": "step by step", "signature": "sig_abc123" },
                { "type": "redacted_thinking", "data": "opaque_blob" },
                { "type": "tool_use", "id": "tu_1", "name": "click", "input": {"target": [0.5, 0.5]} }
            ],
            "usage": { "input_tokens": 100, "cache_read_input_tokens": 50, "output_tokens": 20 }
        });
        let a_turn =
            NativeToolCodec::decode_response(ProviderWireDialect::Anthropic, &anthropic_payload)
                .unwrap();
        assert_eq!(a_turn.usage.input_tokens, 150);
        assert_eq!(a_turn.usage.cached_input_tokens, 50);
        let a_replay = NativeToolCodec::encode_assistant_replay(
            ProviderWireDialect::Anthropic,
            &a_turn,
            false,
        )
        .unwrap();
        assert_eq!(a_replay[0]["content"][0]["signature"], "sig_abc123");
        assert_eq!(a_replay[0]["content"][1]["type"], "redacted_thinking");

        // 2. Gemini thoughtSignature + functionCall id
        let gemini_payload = json!({
            "candidates": [{
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        { "thought": true, "thoughtSignature": "gem_sig_999" },
                        { "functionCall": { "id": "fc_7", "name": "inspect", "args": {} } }
                    ]
                }
            }]
        });
        let g_turn =
            NativeToolCodec::decode_response(ProviderWireDialect::Gemini, &gemini_payload).unwrap();
        let g_replay =
            NativeToolCodec::encode_assistant_replay(ProviderWireDialect::Gemini, &g_turn, false)
                .unwrap();
        assert_eq!(g_replay[0]["parts"][0]["thoughtSignature"], "gem_sig_999");
        let g_results = NativeToolCodec::encode_tool_results(
            ProviderWireDialect::Gemini,
            &[(g_turn.calls[0].clone(), json!({"ok": true}))],
        );
        assert_eq!(g_results[0]["parts"][0]["functionResponse"]["id"], "fc_7");

        // 3. OpenAI Responses reasoning.encrypted_content
        let resp_payload = json!({
            "status": "completed",
            "output": [
                { "type": "reasoning", "id": "rs_1", "encrypted_content": "enc_xyz" },
                { "type": "function_call", "call_id": "call_1", "name": "wait", "arguments": "{\"ms\":100}" }
            ]
        });
        let r_turn =
            NativeToolCodec::decode_response(ProviderWireDialect::OpenAiResponses, &resp_payload)
                .unwrap();
        let r_replay = NativeToolCodec::encode_assistant_replay(
            ProviderWireDialect::OpenAiResponses,
            &r_turn,
            false,
        )
        .unwrap();
        assert_eq!(r_replay[0]["encrypted_content"], "enc_xyz");
        assert_eq!(r_replay[1]["call_id"], "call_1");

        // 4. OpenAI Chat extra_content preservation
        let chat_payload = json!({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "tc_1",
                        "type": "function",
                        "extra_content": { "google": { "thought_signature": "sig_compat" } },
                        "function": { "name": "clear", "arguments": "{}" }
                    }]
                }
            }]
        });
        let c_turn =
            NativeToolCodec::decode_response(ProviderWireDialect::OpenAiChat, &chat_payload)
                .unwrap();
        let c_replay = NativeToolCodec::encode_assistant_replay(
            ProviderWireDialect::OpenAiChat,
            &c_turn,
            false,
        )
        .unwrap();
        assert_eq!(
            c_replay[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "sig_compat"
        );
    }

    #[test]
    fn encode_tools_covers_all_dialects_deepseek_guard_and_schema_rejection_detection() {
        let decls =
            desktop_tool_declarations(MotorTargetMode::Direct, ToolSchemaProfile::Compact, false);
        let compat = ModelCompatibility::default();

        let resp_tools = NativeToolCodec::encode_tools(
            ProviderWireDialect::OpenAiResponses,
            &decls,
            &compat,
            false,
        );
        assert_eq!(resp_tools[0]["type"], "function");
        assert_eq!(resp_tools[0]["strict"], false);

        let anth_tools =
            NativeToolCodec::encode_tools(ProviderWireDialect::Anthropic, &decls, &compat, true);
        let anth_arr = anth_tools.as_array().unwrap();
        assert!(anth_arr[0].get("input_schema").is_some());
        assert_eq!(
            anth_arr.last().unwrap()["cache_control"]["type"],
            "ephemeral"
        );

        let gem_tools =
            NativeToolCodec::encode_tools(ProviderWireDialect::Gemini, &decls, &compat, false);
        let gem_json = serde_json::to_string(&gem_tools).unwrap();
        assert!(!gem_json.contains("additionalProperties"));
        assert!(gem_tools[0]["functionDeclarations"].is_array());

        // DeepSeek reasoning mode fails closed when reasoning_content is missing on replay.
        let bare_turn = AssistantTurn {
            text: "ok".into(),
            ..Default::default()
        };
        assert!(
            NativeToolCodec::encode_assistant_replay(
                ProviderWireDialect::DeepSeek,
                &bare_turn,
                true,
            )
            .is_err()
        );

        // Schema rejection classification picks pattern omission vs flat_actions safely.
        let qwen_compat = ModelCompatibility::detect(ProviderWireDialect::OpenAiChat, "qwen3-32b");
        assert_eq!(
            SchemaCompat::classify_schema_rejection(
                400,
                &json!({"error": {"message": "Invalid tool schema: keyword 'pattern' is not supported"}}),
                &qwen_compat,
            ),
            Some(SchemaFallbackMode::OmitPatterns)
        );
        assert_eq!(
            SchemaCompat::classify_schema_rejection(
                422,
                &json!({"error": {"message": "Invalid function schema for computer_action: oneOf is not supported"}}),
                &qwen_compat,
            ),
            Some(SchemaFallbackMode::FlatActions)
        );
    }

    #[test]
    fn batch_validation_rejects_bundled_finish_and_annotate_over_16_shapes() {
        let decls =
            desktop_tool_declarations(MotorTargetMode::Direct, ToolSchemaProfile::Compact, false);
        let bundled_finish = vec![
            NativeToolCall {
                id: "c1".into(),
                name: "wait".into(),
                arguments: r#"{"ms":50}"#.into(),
                extra_content: None,
            },
            NativeToolCall {
                id: "c2".into(),
                name: "finish".into(),
                arguments: r#"{"status":"completed","summary":"done"}"#.into(),
                extra_content: None,
            },
        ];
        let rejected =
            validate_tool_batch(&bundled_finish, &decls, MotorTargetMode::Direct, true, true)
                .unwrap_err();
        assert_eq!(rejected.error_code, FINISH_NOT_STANDALONE_CODE);
        assert_eq!(rejected.receipts[0].status, BatchReceiptStatus::Skipped);
        assert_eq!(rejected.receipts[1].status, BatchReceiptStatus::Failed);

        // 17 shapes exceeds MAX_ANNOTATE_SHAPES (16).
        let seventeen: Vec<Value> = (0..17)
            .map(|_| json!({"circle": {"center": [0.5, 0.5], "radius_px": 10}}))
            .collect();
        let over_annotate = vec![NativeToolCall {
            id: "a1".into(),
            name: "annotate".into(),
            arguments: json!({"shapes": seventeen}).to_string(),
            extra_content: None,
        }];
        let err = validate_tool_batch(&over_annotate, &decls, MotorTargetMode::Direct, true, false)
            .unwrap_err();
        assert_eq!(err.error_code, INVALID_TOOL_ARGS_CODE);
    }
}
