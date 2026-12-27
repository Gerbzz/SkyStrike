//! Classify CLI failures without treating prompts, model replies or traces as errors.
use serde_json::Value;

#[cfg(test)]
pub(crate) const AUTH_CASES: &[(&str, bool)] = &[
    ("timed out after 401 ms", false),
    ("elapsed 403 ms", false),
    ("author name missing", false),
    ("401", false),
    ("403", false),
    ("HTTP 401 Unauthorized", true),
    ("not logged in", true),
    ("not authenticated", true),
    ("status 401", true),
    ("status_code: 403", true),
    ("HTTP/1.1 403", true),
    ("Authentication failed", true),
    ("please sign in", true),
    ("forbidden", true),
];

pub(crate) fn error_diagnostic(event: &Value) -> Option<String> {
    let status = ["status", "status_code", "statusCode", "http_status"]
        .into_iter()
        .find_map(|key| {
            let value = &event[key];
            value
                .as_u64()
                .or_else(|| value.as_str()?.parse().ok())
                .filter(|n| (400..600).contains(n))
        });
    let error = if event["error"] == true {
        event
    } else if !event["error"].is_null() && event["error"] != Value::Bool(false) {
        &event["error"]
    } else if event["item"]["type"] == "error" {
        &event["item"]
    } else if matches!(
        event["type"].as_str(),
        Some("error" | "turn.failed" | "response.failed")
    ) || matches!(event["status"].as_str(), Some("error" | "failed"))
        || event["is_error"] == true
        || status.is_some()
    {
        event
    } else {
        return None;
    };
    let mut fields = Vec::new();
    if let Some(status) = status {
        fields.push(format!("status {status}"));
    }
    if let Some(message) = error.as_str() {
        fields.push(message.to_owned());
    }
    for key in ["code", "status", "status_code", "statusCode", "http_status"] {
        if let Some(value) = error.get(key) {
            if let Some(code) = value.as_u64() {
                fields.push(format!("status {code}"));
            } else if let Some(code) = value.as_str() {
                fields.push(match code.trim() {
                    "401" | "403" => format!("status {code}"),
                    _ => code.to_owned(),
                });
            }
        }
    }
    for key in ["message", "error_description", "error_type", "type"] {
        if let Some(message) = error[key].as_str() {
            fields.push(message.to_owned());
        }
    }
    // Claude also uses result for a terminal error without a separate message.
    if event["is_error"] == true
        && (event["error"].is_null() || event["error"] == false)
        && event["message"].is_null()
        && let Some(message) = event["result"].as_str()
    {
        fields.push(message.to_owned());
    }
    Some(fields.join("\n"))
}

pub(crate) fn process_diagnostic(stdout: &[u8], stderr: &[u8]) -> String {
    let mut diagnostics = Vec::new();
    for (bytes, allow_plain_text) in [(stdout, false), (stderr, true)] {
        if let Ok(event) = serde_json::from_slice::<Value>(bytes) {
            diagnostics.extend(error_diagnostic(&event));
            continue;
        }
        for line in String::from_utf8_lossy(bytes).lines() {
            if line.contains("tungstenite::protocol")
                || line.split_whitespace().any(|word| word == "TRACE")
            {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<Value>(line) {
                diagnostics.extend(error_diagnostic(&event));
            } else if allow_plain_text && !line.trim_start().starts_with('{') {
                diagnostics.push(line.to_owned());
            }
        }
    }
    diagnostics.join("\n")
}

/// Keep word boundaries and status context. Durations and arbitrary CLI
/// output often include numbers that happen to be HTTP status codes.
pub fn auth_failure(diagnostic: &str) -> bool {
    diagnostic.to_ascii_lowercase().lines().any(|line| {
        let words: Vec<_> = line
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .collect();
        (0..words.len()).any(|i| {
            matches!(
                &words[i..],
                [
                    "unauthorized"
                        | "unauthenticated"
                        | "forbidden"
                        | "authentication"
                        | "authenticate",
                    ..
                ] | ["http" | "status" | "statuscode", "401" | "403", ..]
                    | ["status", "code", "401" | "403", ..]
                    | ["http", "1", "0" | "1", "401" | "403", ..]
                    | ["http", "2" | "3", "401" | "403", ..]
                    | ["sign" | "log", "in", ..]
                    | ["not", "logged" | "signed", "in", ..]
                    | ["not", "authenticated", ..]
                    | [
                        "login" | "auth",
                        "required" | "failed" | "error" | "expired",
                        ..
                    ]
                    | ["please", "login", ..]
                    | [
                        "expired" | "invalid" | "missing",
                        "credentials" | "token",
                        ..
                    ]
                    | ["refresh", "token", ..]
                    | ["api", "key", ..]
            )
        })
    })
}

#[test]
fn false_error_flag_is_benign_but_does_not_override_http_failure() {
    assert!(error_diagnostic(&serde_json::json!({"error": false, "status": 200})).is_none());
    let error = error_diagnostic(&serde_json::json!({"error": false, "status_code": 403})).unwrap();
    assert!(auth_failure(&error));
}

#[test]
fn nested_errors_preserve_http_status_and_ignore_unrelated_fields() {
    for json in [
        r#"{"status_code":401,"error":"Access expired"}"#,
        r#"{"status":"403","error":{"message":"Request failed"}}"#,
        r#"{"error":true,"message":"Not logged in"}"#,
        r#"{"type":"result","is_error":true,"result":"Please sign in"}"#,
    ] {
        assert!(
            auth_failure(&process_diagnostic(json.as_bytes(), b"")),
            "{json}"
        );
    }
    let ordinary = br#"{"status_code":200,"type":"message","content":"HTTP 401 Unauthorized"}"#;
    assert!(process_diagnostic(ordinary, ordinary).is_empty());
}
