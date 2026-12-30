//! Conservative JSON-string container repair for native tool-calling models.
//!
//! Some tool-calling models serialize structured object/array arguments inside JSON string
//! literals (for example `"actions": "[{\"action\":\"click\"}]"`). This module decodes such
//! stringified containers *only* when the target JSON Schema unambiguously expects an object
//! or array (and never accepts a string), while enforcing strict security invariants:
//!
//! - Nesting depth is strictly bounded to [`MAX_REPAIR_DEPTH`] (`24`).
//! - Duplicate object keys (including Unicode-escaped aliases like `"a"` and `"\u0061"`)
//!   are rejected immediately rather than silently overwritten.
//! - Non-finite numbers (`NaN`, `Infinity`, `-Infinity`, and overflowed floats) are rejected.
//! - Approval-bound MCP tools (`mcp_*`) bypass repair completely so cryptographic argument
//!   hashes and user approvals remain bound to the model's exact raw payload.

use std::fmt;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use thiserror::Error;

/// Maximum recursion depth permitted during conservative JSON string repair.
pub const MAX_REPAIR_DEPTH: usize = 24;

/// Maximum `$ref` / `anyOf` / `oneOf` expansion steps per schema node to prevent cycles.
pub const MAX_SCHEMA_EXPANSION_STEPS: usize = 128;

/// Prefix identifying approval-bound MCP tools whose raw arguments must never be rewritten.
pub const MCP_APPROVAL_PREFIX: &str = "mcp_";

/// Errors returned by strict JSON decoding or conservative argument repair.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum JsonRepairError {
    #[error("duplicate JSON object key `{key}` at `{path}`")]
    DuplicateKey { key: String, path: String },
    #[error("non-finite JSON numeric literal `{token}` is forbidden")]
    NonFiniteNumber { token: String },
    #[error("JSON nesting depth exceeded maximum of {max_depth}")]
    MaxDepthExceeded { max_depth: usize },
    #[error("malformed JSON payload: {0}")]
    MalformedJson(String),
}

/// Outcome of running [`decode_json_strings`] or [`decode_json_strings_for_tool`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepairOutcome {
    /// Resulting JSON arguments (identical to input when no repair occurred or bypassed).
    pub value: Value,
    /// JSONPath-like locations (e.g. `$.actions`, `$.steps[0].params`) where a stringified
    /// container was decoded. Free-form values are never logged here.
    pub repaired_paths: Vec<String>,
    /// `true` when the call targeted an approval-bound `mcp_*` tool and repair was skipped.
    pub bypassed_mcp: bool,
}

impl RepairOutcome {
    /// Returns `true` when at least one stringified JSON container was repaired.
    pub fn was_repaired(&self) -> bool {
        !self.repaired_paths.is_empty()
    }
}

/// Returns `true` when `tool_name` belongs to an approval-bound MCP tool (`mcp_*`).
pub fn is_approval_bound_mcp_tool(tool_name: &str) -> bool {
    let trimmed = tool_name.trim();
    trimmed.len() >= MCP_APPROVAL_PREFIX.len()
        && trimmed
            .get(..MCP_APPROVAL_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(MCP_APPROVAL_PREFIX))
}

/// Parses a JSON document strictly, rejecting duplicate object keys, non-finite numbers
/// (`NaN`/`Inf`/`-Inf`/float overflow), trailing garbage, and excessive nesting depth.
pub fn parse_json_strict(input: &str) -> Result<Value, JsonRepairError> {
    parse_json_strict_with_max_depth(input, MAX_REPAIR_DEPTH)
}

/// Like [`parse_json_strict`], allowing callers to specify a custom maximum nesting depth.
pub fn parse_json_strict_with_max_depth(
    input: &str,
    max_depth: usize,
) -> Result<Value, JsonRepairError> {
    if let Some(token) = find_bare_non_finite_token(input) {
        return Err(JsonRepairError::NonFiniteNumber {
            token: token.to_owned(),
        });
    }

    let mut de = serde_json::Deserializer::from_str(input);
    let seed = StrictValueSeed {
        depth: 0,
        max_depth,
        path: "$".to_owned(),
    };
    let value = match seed.deserialize(&mut de) {
        Ok(value) => value,
        Err(err) => return Err(classify_serde_error(err)),
    };
    de.end().map_err(classify_serde_error)?;
    Ok(value)
}

fn classify_serde_error(err: serde_json::Error) -> JsonRepairError {
    let msg = err.to_string();
    if let Some(rest) = msg.strip_prefix("SKY_DUP_KEY:") {
        let mut parts = rest.split('\x1f');
        if let (Some(path), Some(key)) = (parts.next(), parts.next()) {
            return JsonRepairError::DuplicateKey {
                key: key.to_owned(),
                path: path.to_owned(),
            };
        }
        return JsonRepairError::DuplicateKey {
            key: rest.to_owned(),
            path: "$".to_owned(),
        };
    }
    if let Some(rest) = msg.strip_prefix("SKY_MAX_DEPTH:") {
        let max_depth = rest
            .split(|c: char| c == '\x1f' || c.is_whitespace())
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(MAX_REPAIR_DEPTH);
        return JsonRepairError::MaxDepthExceeded { max_depth };
    }
    if let Some(rest) = msg.strip_prefix("SKY_NON_FINITE:") {
        let token = rest.split('\x1f').next().unwrap_or(rest);
        return JsonRepairError::NonFiniteNumber {
            token: token.to_owned(),
        };
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("number out of range") {
        return JsonRepairError::NonFiniteNumber {
            token: "overflow".to_owned(),
        };
    }
    JsonRepairError::MalformedJson(msg)
}

/// Scans outside JSON string literals for bare `NaN`, `Infinity`, `-Infinity`, `Inf`, `-Inf`.
fn find_bare_non_finite_token(input: &str) -> Option<&str> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }

        if b == b'-' || b == b'+' || b.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let token = &input[start..i];
            if matches!(
                token,
                "NaN"
                    | "+NaN"
                    | "-NaN"
                    | "nan"
                    | "Infinity"
                    | "+Infinity"
                    | "-Infinity"
                    | "infinity"
                    | "-infinity"
                    | "Inf"
                    | "+Inf"
                    | "-Inf"
                    | "inf"
                    | "-inf"
            ) {
                return Some(token);
            }
            continue;
        }

        i += 1;
    }

    None
}

struct StrictValueSeed {
    depth: usize,
    max_depth: usize,
    path: String,
}

impl<'de> DeserializeSeed<'de> for StrictValueSeed {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictValueVisitor {
            depth: self.depth,
            max_depth: self.max_depth,
            path: self.path,
        })
    }
}

struct StrictValueVisitor {
    depth: usize,
    max_depth: usize,
    path: String,
}

impl<'de> Visitor<'de> for StrictValueVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a strict JSON value without duplicate keys or non-finite floats")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Value::Number(Number::from(v)))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Value::Number(Number::from(v)))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if !v.is_finite() {
            return Err(E::custom(format!("SKY_NON_FINITE:{v}\x1f")));
        }
        Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom(format!("SKY_NON_FINITE:{v}\x1f")))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        if self.depth >= self.max_depth {
            return Err(de::Error::custom(format!(
                "SKY_MAX_DEPTH:{}",
                self.max_depth
            )));
        }
        let mut items = Vec::new();
        let mut idx = 0usize;
        while let Some(elem) = seq.next_element_seed(StrictValueSeed {
            depth: self.depth + 1,
            max_depth: self.max_depth,
            path: format!("{}[{idx}]", self.path),
        })? {
            items.push(elem);
            idx += 1;
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        if self.depth >= self.max_depth {
            return Err(de::Error::custom(format!(
                "SKY_MAX_DEPTH:{}",
                self.max_depth
            )));
        }
        let mut obj = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if obj.contains_key(&key) {
                return Err(de::Error::custom(format!(
                    "SKY_DUP_KEY:{}\x1f{}\x1f",
                    self.path, key
                )));
            }
            let child_path = format!("{}.{}", self.path, key);
            let value = map.next_value_seed(StrictValueSeed {
                depth: self.depth + 1,
                max_depth: self.max_depth,
                path: child_path,
            })?;
            obj.insert(key, value);
        }
        Ok(Value::Object(obj))
    }
}

/// Conservatively decodes JSON object/array containers encoded as strings, bypassing
/// approval-bound `mcp_*` tools unconditionally.
pub fn decode_json_strings_for_tool(
    tool_name: &str,
    args: &Value,
    schema: &Value,
) -> Result<RepairOutcome, JsonRepairError> {
    if is_approval_bound_mcp_tool(tool_name) {
        return Ok(RepairOutcome {
            value: args.clone(),
            repaired_paths: Vec::new(),
            bypassed_mcp: true,
        });
    }
    decode_json_strings(args, schema)
}

/// Parses raw JSON tool argument text strictly and applies [`decode_json_strings_for_tool`].
///
/// For approval-bound `mcp_*` tools, the raw JSON is still parsed strictly (rejecting
/// duplicate keys and non-finite numbers) while stringified nested fields are left untouched.
pub fn decode_raw_tool_arguments(
    tool_name: &str,
    raw_json: &str,
    schema: &Value,
) -> Result<RepairOutcome, JsonRepairError> {
    let parsed = parse_json_strict(raw_json)?;
    decode_json_strings_for_tool(tool_name, &parsed, schema)
}

/// Conservatively decodes stringified JSON containers in `args` guided by `schema`.
///
/// Invariants:
/// - Visits only schema-declared object properties and non-tuple array items up to
///   [`MAX_REPAIR_DEPTH`] (`24`).
/// - Never rewrites a string if any resolved schema branch accepts `"string"`.
/// - Never rewrites free-form map entries (`additionalProperties` not `false` or
///   `patternProperties` present).
/// - Rejects duplicate JSON keys and non-finite floats inside any decoded container.
pub fn decode_json_strings(args: &Value, schema: &Value) -> Result<RepairOutcome, JsonRepairError> {
    let root = match args {
        Value::String(raw) => match parse_json_strict(raw) {
            Ok(parsed @ Value::Object(_)) => parsed,
            Ok(_) => {
                return Ok(RepairOutcome {
                    value: args.clone(),
                    repaired_paths: Vec::new(),
                    bypassed_mcp: false,
                });
            }
            Err(
                err @ (JsonRepairError::DuplicateKey { .. }
                | JsonRepairError::NonFiniteNumber { .. }
                | JsonRepairError::MaxDepthExceeded { .. }),
            ) => return Err(err),
            Err(JsonRepairError::MalformedJson(_)) => {
                return Ok(RepairOutcome {
                    value: args.clone(),
                    repaired_paths: Vec::new(),
                    bypassed_mcp: false,
                });
            }
        },
        Value::Object(_) => args.clone(),
        _ => {
            return Ok(RepairOutcome {
                value: args.clone(),
                repaired_paths: Vec::new(),
                bypassed_mcp: false,
            });
        }
    };

    let defs = schema.get("$defs").and_then(Value::as_object);
    let mut repaired_paths = Vec::new();
    let root_was_string = args.is_string();
    if root_was_string {
        repaired_paths.push("$".to_owned());
    }

    let fixed = decode_node(root, &[schema], defs, "$", 0, &mut repaired_paths)?;
    let value = if repaired_paths.is_empty() {
        args.clone()
    } else {
        fixed
    };

    Ok(RepairOutcome {
        value,
        repaired_paths,
        bypassed_mcp: false,
    })
}

fn unescape_json_pointer(segment: &str) -> String {
    segment.replace("~1", "/").replace("~0", "~")
}

/// Resolves local `#/$defs/...` references and `anyOf`/`oneOf` unions up to
/// [`MAX_SCHEMA_EXPANSION_STEPS`]. Returns an empty vector if any branch is unknown or
/// non-local (failing closed so strings are never unexpectedly rewritten).
fn resolve_schema_options<'a>(
    forms: &[&'a Value],
    defs: Option<&'a Map<String, Value>>,
) -> Vec<(Vec<&'a str>, &'a Map<String, Value>)> {
    let mut pending: Vec<&'a Value> = forms.to_vec();
    let mut options: Vec<(Vec<&'a str>, &'a Map<String, Value>)> = Vec::new();

    for _ in 0..MAX_SCHEMA_EXPANSION_STEPS {
        let Some(form) = pending.pop() else {
            return options;
        };
        let Some(obj) = form.as_object() else {
            return Vec::new();
        };

        if let Some(ref_val) = obj.get("$ref") {
            let Some(ref_str) = ref_val.as_str() else {
                return Vec::new();
            };
            let Some(key_raw) = ref_str.strip_prefix("#/$defs/") else {
                return Vec::new();
            };
            let key = unescape_json_pointer(key_raw);
            let Some(target) = defs.and_then(|d| d.get(&key)) else {
                return Vec::new();
            };
            pending.push(target);
        } else if let Some(branches) = obj.get("anyOf").or_else(|| obj.get("oneOf")) {
            let Some(list) = branches.as_array() else {
                return Vec::new();
            };
            if list.is_empty() {
                return Vec::new();
            }
            for branch in list {
                pending.push(branch);
            }
        } else {
            let Some(kind_val) = obj.get("type") else {
                return Vec::new();
            };
            let kinds: Vec<&'a str> = match kind_val {
                Value::String(s) => vec![s.as_str()],
                Value::Array(arr) => {
                    let mut collected = Vec::with_capacity(arr.len());
                    for entry in arr {
                        let Some(s) = entry.as_str() else {
                            return Vec::new();
                        };
                        collected.push(s);
                    }
                    collected
                }
                _ => return Vec::new(),
            };
            if kinds.is_empty() {
                return Vec::new();
            }
            options.push((kinds, obj));
        }
    }

    // Exhausted expansion budget (cyclic or pathological schema): fail closed.
    Vec::new()
}

fn decode_node<'a>(
    mut value: Value,
    forms: &[&'a Value],
    defs: Option<&'a Map<String, Value>>,
    path: &str,
    depth: usize,
    repaired: &mut Vec<String>,
) -> Result<Value, JsonRepairError> {
    if depth > MAX_REPAIR_DEPTH || forms.is_empty() {
        return Ok(value);
    }

    let options = resolve_schema_options(forms, defs);
    if options.is_empty() {
        return Ok(value);
    }

    if let Value::String(ref raw) = value {
        let first_char = raw.trim_start().chars().next();
        let expected_kind = match first_char {
            Some('[') => Some("array"),
            Some('{') => Some("object"),
            _ => None,
        };

        if let Some(expected) = expected_kind {
            let any_accepts_string = options.iter().any(|(kinds, _)| kinds.contains(&"string"));
            let any_accepts_expected = options.iter().any(|(kinds, _)| kinds.contains(&expected));

            if !any_accepts_string && any_accepts_expected {
                let remaining_depth = MAX_REPAIR_DEPTH.saturating_sub(depth);
                match parse_json_strict_with_max_depth(raw, remaining_depth) {
                    Ok(parsed) => {
                        let matches_expected = (expected == "object" && parsed.is_object())
                            || (expected == "array" && parsed.is_array());
                        if matches_expected {
                            value = parsed;
                            repaired.push(path.to_owned());
                        }
                    }
                    Err(
                        err @ (JsonRepairError::DuplicateKey { .. }
                        | JsonRepairError::NonFiniteNumber { .. }
                        | JsonRepairError::MaxDepthExceeded { .. }),
                    ) => return Err(err),
                    Err(JsonRepairError::MalformedJson(_)) => {
                        // Leave malformed fragment untouched for downstream schema validation.
                        return Ok(value);
                    }
                }
            }
        }
    }

    match value {
        Value::Array(items) => {
            let array_schemas: Vec<&Map<String, Value>> = options
                .iter()
                .filter(|(kinds, _)| kinds.contains(&"array"))
                .map(|(_, obj)| *obj)
                .collect();
            if array_schemas.is_empty()
                || array_schemas
                    .iter()
                    .any(|schema| schema.contains_key("prefixItems"))
            {
                return Ok(Value::Array(items));
            }
            let item_forms: Vec<&Value> = array_schemas
                .iter()
                .filter_map(|schema| schema.get("items"))
                .collect();
            if item_forms.len() != array_schemas.len() {
                return Ok(Value::Array(items));
            }

            let mut out = Vec::with_capacity(items.len());
            for (index, item) in items.into_iter().enumerate() {
                let child_path = format!("{path}[{index}]");
                out.push(decode_node(
                    item,
                    &item_forms,
                    defs,
                    &child_path,
                    depth + 1,
                    repaired,
                )?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let object_schemas: Vec<&Map<String, Value>> = options
                .iter()
                .filter(|(kinds, _)| kinds.contains(&"object"))
                .map(|(_, obj)| *obj)
                .collect();
            if object_schemas.is_empty() {
                return Ok(Value::Object(map));
            }

            let mut out = Map::with_capacity(map.len());
            for (key, item) in map {
                let mut fields: Vec<&Value> = Vec::new();
                let mut open_branch = false;
                for obj_schema in &object_schemas {
                    if let Some(prop) = obj_schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .and_then(|props| props.get(&key))
                    {
                        fields.push(prop);
                    } else if obj_schema.get("additionalProperties") != Some(&Value::Bool(false))
                        || obj_schema.contains_key("patternProperties")
                    {
                        open_branch = true;
                        break;
                    }
                }

                if !open_branch && !fields.is_empty() {
                    let child_path = format!("{path}.{key}");
                    let decoded =
                        decode_node(item, &fields, defs, &child_path, depth + 1, repaired)?;
                    out.insert(key, decoded);
                } else {
                    out.insert(key, item);
                }
            }
            Ok(Value::Object(out))
        }
        other => Ok(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_action_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "actions": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/Action" }
                },
                "note": { "type": "string" },
                "metadata": {
                    "type": "object",
                    "additionalProperties": true
                }
            },
            "$defs": {
                "Action": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "action": { "type": "string" },
                        "point": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "x": { "type": "number" },
                                "y": { "type": "number" }
                            }
                        }
                    }
                }
            }
        })
    }

    #[test]
    fn decodes_nested_stringified_containers_and_leaves_strings_untouched() {
        let schema = sample_action_schema();
        let args = json!({
            "actions": "[{\"action\":\"click\",\"point\":\"{\\\"x\\\":120,\\\"y\\\":240}\"}]",
            "note": "{\"literal\":true}",
            "metadata": { "dynamic_key": "{\"freeform\":1}" }
        });

        let outcome = decode_json_strings(&args, &schema).expect("repair succeeds");
        assert!(outcome.was_repaired());
        assert!(!outcome.bypassed_mcp);
        assert_eq!(
            outcome.repaired_paths,
            vec!["$.actions", "$.actions[0].point"]
        );
        assert_eq!(outcome.value["actions"][0]["action"], json!("click"));
        assert_eq!(outcome.value["actions"][0]["point"]["x"], json!(120));
        assert_eq!(outcome.value["actions"][0]["point"]["y"], json!(240));
        // String-typed field stays a string even though it looks like JSON.
        assert_eq!(outcome.value["note"], json!("{\"literal\":true}"));
        // Keys inside free-form open maps (additionalProperties: true) are never rewritten.
        assert_eq!(
            outcome.value["metadata"]["dynamic_key"],
            json!("{\"freeform\":1}")
        );
    }

    #[test]
    fn bypasses_approval_bound_mcp_tools_completely() {
        let schema = sample_action_schema();
        let args = json!({
            "actions": "[{\"action\":\"click\"}]"
        });

        let outcome = decode_json_strings_for_tool("mcp_github_create_issue", &args, &schema)
            .expect("mcp bypass succeeds");
        assert!(outcome.bypassed_mcp);
        assert!(!outcome.was_repaired());
        assert_eq!(outcome.value, args);

        let upper = decode_json_strings_for_tool("MCP_SLACK_POST", &args, &schema)
            .expect("case-insensitive mcp bypass");
        assert!(upper.bypassed_mcp);
        assert_eq!(upper.value, args);
    }

    #[test]
    fn rejects_duplicate_json_keys_including_unicode_escapes() {
        let err = parse_json_strict(r#"{"a": 1, "a": 2}"#).unwrap_err();
        assert_eq!(
            err,
            JsonRepairError::DuplicateKey {
                key: "a".to_owned(),
                path: "$".to_owned()
            }
        );

        let escaped_err = parse_json_strict(r#"{"a": 1, "\u0061": 2}"#).unwrap_err();
        assert_eq!(
            escaped_err,
            JsonRepairError::DuplicateKey {
                key: "a".to_owned(),
                path: "$".to_owned()
            }
        );

        // Duplicate keys hidden inside a stringified container are also rejected.
        let schema = sample_action_schema();
        let args = json!({
            "actions": r#"[{"action":"click","action":"double_click"}]"#
        });
        let nested_err = decode_json_strings(&args, &schema).unwrap_err();
        assert!(matches!(nested_err, JsonRepairError::DuplicateKey { .. }));
    }

    #[test]
    fn rejects_nan_and_infinity_literals_and_float_overflow() {
        for payload in [
            r#"{"x": NaN}"#,
            r#"{"x": Infinity}"#,
            r#"{"x": -Infinity}"#,
            r#"{"x": -Inf}"#,
            r#"{"x": 1e400}"#,
        ] {
            let err = parse_json_strict(payload).unwrap_err();
            assert!(
                matches!(err, JsonRepairError::NonFiniteNumber { .. }),
                "expected NonFiniteNumber for {payload}, got {err:?}"
            );
        }

        // Literal "NaN" inside a quoted JSON string value is valid text, not a bare number.
        let ok = parse_json_strict(r#"{"label": "NaN or Infinity text"}"#).unwrap();
        assert_eq!(ok["label"], json!("NaN or Infinity text"));
    }

    #[test]
    fn enforces_max_depth_24_and_handles_cyclic_schema_refs() {
        let mut deeply_nested = String::new();
        for _ in 0..=MAX_REPAIR_DEPTH {
            deeply_nested.push_str(r#"{"a":"#);
        }
        deeply_nested.push('1');
        for _ in 0..=MAX_REPAIR_DEPTH {
            deeply_nested.push('}');
        }
        let err = parse_json_strict(&deeply_nested).unwrap_err();
        assert_eq!(
            err,
            JsonRepairError::MaxDepthExceeded {
                max_depth: MAX_REPAIR_DEPTH
            }
        );

        // Cyclic $ref must fail closed without hanging or panicking.
        let cyclic_schema = json!({
            "$ref": "#/$defs/Loop",
            "$defs": {
                "Loop": { "$ref": "#/$defs/Loop" }
            }
        });
        let input = json!({"x": "{\"nested\":true}"});
        let outcome = decode_json_strings(&input, &cyclic_schema).unwrap();
        assert!(!outcome.was_repaired());
        assert_eq!(outcome.value, input);
    }

    #[test]
    fn skips_prefix_items_tuples_and_leaves_malformed_fragments_for_validator() {
        let tuple_schema = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "coords": {
                    "type": "array",
                    "prefixItems": [{"type": "number"}, {"type": "number"}]
                },
                "payload": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": { "k": { "type": "string" } }
                }
            }
        });

        let args = json!({
            "coords": ["{\"a\":1}", "2"],
            "payload": "{not valid json"
        });
        let outcome = decode_json_strings(&args, &tuple_schema).unwrap();
        assert!(!outcome.was_repaired());
        assert_eq!(outcome.value, args);
    }
}
