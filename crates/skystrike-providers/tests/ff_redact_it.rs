//! Pure-Rust integration tests for `skystrike_providers::ff_redact`,
//! ported from and verified against `freefall/tests/test_redact.py` plus
//! full coverage of the privacy guard, password-manager rules, and egress policy.

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::json;
use skystrike_providers::ff_redact::{
    BoxRect, CUT_LEN, DEFAULT_FRAME_GUARD_LIMIT, DEFAULT_KEY_ENVS, DEFAULT_MAX_HELD_SECS,
    DEFAULT_RECT_PAD, EgressConfig, EgressKind, FrameGuard, GrayFrame, LIT, MARK, MAX_LIT_OUTSIDE,
    MAX_SCAN, MIN_SECRET_LEN, PASSWORD_MANAGER_BUNDLE_IDS, PASSWORD_MANAGER_PROCESS_NAMES,
    PrivacyError, RedactingWriter, WindowRect, box_around, check_egress, check_frame,
    configured_secrets, configured_specs, describe_error, disclose_destinations, error_text,
    is_local_spec, is_loopback_host, is_ollama_cloud, is_password_manager_bundle,
    is_password_manager_process, lit_outside, lit_outside_rects, merge_excluded_bundles,
    percent_decode, percent_encode_all, proxy_passwords, redact, redact_provider_text,
    redact_value, remember_env, safe_error, sanitize_rects, screen_stays_local, scrub_long_tokens,
    scrub_urls_to_origin, secret_env_names, split_spec,
};

/// Process-wide lock so env-var mutations never race with `std::env::vars()`
/// reads inside `ff_redact` when `cargo test` runs tests concurrently.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock_env() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// RAII helper that sets/removes environment variables and restores their
/// original values on drop. Must only be constructed while holding `ENV_LOCK`.
struct EnvGuard {
    saved: Vec<(String, Option<String>)>,
}

impl EnvGuard {
    fn new() -> Self {
        Self { saved: Vec::new() }
    }

    fn set(&mut self, key: &str, value: &str) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var(key).ok()));
        }
        // SAFETY: All tests in this binary that read or mutate env vars hold `ENV_LOCK`.
        unsafe {
            std::env::set_var(key, value);
        }
    }

    fn remove(&mut self, key: &str) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var(key).ok()));
        }
        // SAFETY: All tests in this binary that read or mutate env vars hold `ENV_LOCK`.
        unsafe {
            std::env::remove_var(key);
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.saved.iter().rev() {
            // SAFETY: Dropped while caller still holds `ENV_LOCK`.
            unsafe {
                match prev {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

// Synthetic credentials assembled at runtime (mirrors freefall/tests/test_redact.py).
fn synthetic_or_key() -> String {
    format!("sk-or-v1-{}", "0a".repeat(16))
}

fn synthetic_odd_key() -> String {
    ["zz9plural", "z", "alpha", "synthetic", "777"].join("-")
}

fn synthetic_google_key() -> String {
    format!("AIza{}", "S".repeat(35))
}

fn synthetic_jwt() -> String {
    [
        format!("eyJ{}", "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"),
        format!("eyJ{}", "zdWIiOiJ0ZXN0LXN1YmplY3QifQ"),
        "dGVzdHNpZ25hdHVyZWR1bW15".to_string(),
    ]
    .join(".")
}

// ============================================================================
// Core Redaction Tests (aligned with freefall/tests/test_redact.py)
// ============================================================================

#[test]
fn json_message_echoing_configured_key_is_scrubbed() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let or_key = synthetic_or_key();
    env.set("OPENROUTER_API_KEY", &or_key);

    let body = json!({
        "error": {
            "message": format!("Invalid API key: {or_key}"),
            "code": 401
        }
    });
    let out = redact(&body.to_string(), &[]);
    assert!(!out.contains(&or_key));
    assert!(!out.contains("sk-or"));
    assert!(out.contains("Invalid API key"));
    assert!(out.contains(MARK));
}

#[test]
fn plain_text_body_echoing_headers_and_query_is_scrubbed() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let or_key = synthetic_or_key();
    let odd_key = synthetic_odd_key();
    let google_key = synthetic_google_key();
    for name in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "CLAUDE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ] {
        env.remove(name);
    }
    env.set("OPENROUTER_API_KEY", &or_key);
    env.set("OPENAI_COMPATIBLE_API_KEY", &odd_key);

    let body = format!(
        "502 Bad Gateway\nGET /v1/chat?key={google_key}&alt=sse\nAuthorization: Bearer {or_key}\nx-api-key: {odd_key}\n"
    );
    let out = redact(&body, &[]);

    for secret in [&or_key, &odd_key, &google_key] {
        assert!(!out.contains(secret), "leaked secret in: {out}");
    }
    assert!(out.contains("502 Bad Gateway"));
    assert!(out.contains("alt=sse"));
    assert!(out.contains("Bearer [redacted]"));
    assert!(out.contains("key=[redacted]"));
    assert!(out.contains("x-api-key: [redacted]"));
}

#[test]
fn configured_value_without_known_shape_is_scrubbed() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let odd_key = synthetic_odd_key();
    env.set("OPENAI_COMPATIBLE_API_KEY", &odd_key);

    let out = redact(&format!("bad token {odd_key}"), &[]);
    assert!(!out.contains(&odd_key));
    assert_eq!(out, format!("bad token {MARK}"));
}

#[test]
fn key_at_cutoff_is_not_left_half_visible() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let or_key = synthetic_or_key();
    env.set("OPENROUTER_API_KEY", &or_key);

    // Truncated before scrubbing (prefix >= CUT_LEN)
    let cut_prefix = format!("{}{}", "x".repeat(380), &or_key[..CUT_LEN + 2]);
    let out_prefix = describe_error("ProviderError", &cut_prefix, 400, false);
    assert!(out_prefix.chars().count() <= 400);
    assert!(!out_prefix.contains("sk-or"));
    assert!(!out_prefix.contains(&or_key[..CUT_LEN]));

    // Full key at the 400-char cutoff: describe_error scrubs before truncating
    let full_msg = format!("{}{}", "x".repeat(380), or_key);
    let out_full = describe_error("ProviderError", &full_msg, 400, false);
    assert!(out_full.chars().count() <= 400);
    assert!(!out_full.contains("sk-or"));
    assert!(!out_full.contains(&or_key[..CUT_LEN]));
    assert!(out_full.contains(MARK));

    // Truncated suffix >= CUT_LEN
    let cut_suffix = format!("tail ...{}", &or_key[or_key.len() - CUT_LEN - 3..]);
    let out_suffix = redact(&cut_suffix, &[]);
    assert_eq!(out_suffix, format!("tail ...{MARK}"));
}

#[test]
fn redact_shapes_and_custom_remember_env() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let custom_val = ["plain", "value", "without", "shape", "42"].join("-");
    let custom_var = "SKYSTRIKE_TEST_CUSTOM_CLAUDE_ENV";
    env.set(custom_var, &custom_val);
    remember_env(""); // no-op
    remember_env(custom_var);

    assert!(secret_env_names().contains(custom_var));
    assert!(configured_secrets().contains(&custom_val));

    let api_val = "ab".repeat(6);
    let ant_key = format!("sk-ant-api03-{}", "a".repeat(8));
    let body = json!({
        "api_key": api_val,
        "note": format!("{custom_val} {ant_key}")
    });
    let out = redact(&body.to_string(), &[]);
    assert!(!out.contains(&api_val));
    assert!(!out.contains(&custom_val));
    assert!(!out.contains("sk-ant"));
    assert!(out.contains("\"note\""));

    // Ordinary prose and bare scheme names stay intact
    assert_eq!(
        redact("model not found (404), retry later", &[]),
        "model not found (404), retry later"
    );
    assert_eq!(redact("Bearer", &[]), "Bearer");
    assert_eq!(redact("", &[]), "");
}

#[test]
fn authorization_known_schemes_scrub_token_not_scheme() {
    let _lock = lock_env();
    let token = format!("{}{}{}", "abcdef", "1234567890", "secret");
    let schemes = [
        "Bearer",
        "Basic",
        "ApiKey",
        "API-Key",
        "Token",
        "OAuth",
        "Digest",
        "AWS4-HMAC-SHA256",
        "Negotiate",
        "Mutual",
        "Hawk",
        "HOBA",
        "HMAC",
        "MAC",
        "SCRAM-SHA-256",
    ];
    for scheme in schemes {
        let out = redact(
            &format!("upstream said Authorization: {scheme} {token} (401)"),
            &[],
        );
        assert!(
            !out.contains(&token),
            "token leaked for scheme {scheme}: {out}"
        );
        assert!(
            out.contains(&format!("{scheme} {MARK}")),
            "scheme not preserved for {scheme}: {out}"
        );
    }
}

#[test]
fn unknown_authorization_scheme_never_leaves_token() {
    let _lock = lock_env();
    let token = format!("{}{}{}", "abcdef", "1234567890", "secret");
    for scheme in ["CustomScheme", "Foo", "x"] {
        let out = redact(
            &format!("upstream said Authorization: {scheme} {token} (401)"),
            &[],
        );
        assert!(
            !out.contains(&token),
            "token leaked for unknown scheme {scheme}: {out}"
        );
        assert!(out.contains(MARK), "expected MARK for {scheme}: {out}");
    }
}

#[test]
fn jwt_is_scrubbed_and_surrounding_text_kept() {
    let _lock = lock_env();
    let jwt = synthetic_jwt();
    let out = redact(&format!("token rejected: {jwt} retry later"), &[]);
    assert!(!out.contains(&jwt));
    assert_eq!(out, format!("token rejected: {MARK} retry later"));
}

#[test]
fn longest_extra_secret_wins_over_its_prefix() {
    let _lock = lock_env();
    let long = format!("{}{}", "secret", "1234567890");
    let out = redact(&format!("a {long} b"), &[&long[..9], &long]);
    assert!(!out.contains(&long));
    assert!(!out.contains("4567890"));
    assert_eq!(out, format!("a {MARK} b"));
}

#[test]
fn url_credentials_are_scrubbed_whatever_password_holds() {
    let _lock = lock_env();
    let fake_pass = ["synthetic", "proxy", "pass"].join("-");

    let cases = [
        (
            format!("InvalidProxy: socks5h://user:ab/{fake_pass}@127.0.0.1:9"),
            "socks5h://[redacted]@127.0.0.1:9",
        ),
        (
            format!("cannot connect to http://u:p@ss/{fake_pass}@proxy.example:3128 now"),
            "http://[redacted]@proxy.example:3128 now",
        ),
        (
            "https://api.example/v1/models is fine".to_string(),
            "https://api.example/v1/models is fine",
        ),
    ];

    for (text, kept) in cases {
        let out = redact(&text, &[]);
        assert!(out.contains(kept), "expected '{kept}' in '{out}'");
        assert!(!out.contains(&fake_pass), "password leaked in '{out}'");
    }
}

#[test]
fn proxy_passwords_in_use_are_scrubbed_anywhere() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let head = "synthetic";
    let tail = "proxy-pass";
    let raw = format!("{head}/{tail}");
    let encoded = format!("{head}%2F{tail}");
    env.set(
        "SOCKS_PROXY",
        &format!("socks5://user:{encoded}@127.0.0.1:9"),
    );

    let passwords = proxy_passwords();
    assert!(passwords.contains(&raw));
    assert!(passwords.contains(&encoded));

    let out = redact(&format!("auth failed: {raw} and {encoded}"), &[]);
    assert!(!out.contains(tail));
    assert_eq!(out.matches(MARK).count(), 2);
}

#[test]
fn redact_stays_fast_on_long_text_without_spaces() {
    let _lock = lock_env();
    for unit in ["http://a/", "://", "a@", "http://u:p@h/"] {
        let text = unit.repeat(200_000 / unit.len());
        let mut best = Duration::MAX;
        let mut last_out = String::new();
        for _ in 0..3 {
            let start = Instant::now();
            last_out = redact(&text, &[]);
            best = best.min(start.elapsed());
        }
        assert!(
            best < Duration::from_secs(2),
            "redact took {best:?} on repeated '{unit}'"
        );
        assert!(last_out.len() <= text.len());
    }
}

#[test]
fn redact_scans_only_first_64_kb() {
    let _lock = lock_env();
    let input = format!("{}tail", "x".repeat(MAX_SCAN));
    let out = redact(&input, &[]);
    assert_eq!(out.chars().count(), MAX_SCAN);
    assert!(!out.contains("tail"));
}

#[test]
fn ollama_api_key_and_percent_encoded_trimmed_env_variants_are_scrubbed() {
    let _lock = lock_env();
    let mut env = EnvGuard::new();
    let odd_ollama = ["zz9ollama", "synthetic", "777"].join("-");
    env.set("OLLAMA_API_KEY", &format!("  {odd_ollama}/extra  "));
    // Short secret (< MIN_SECRET_LEN) must NOT be scrubbed
    env.set("SKYSTRIKE_SHORT_TEST_SECRET", "tiny123");

    let encoded = percent_encode_all(&format!("{odd_ollama}/extra"));
    let msg = format!("bad key {odd_ollama}/extra and {encoded} keep tiny123");
    let out = redact(&msg, &[]);
    assert!(!out.contains(&odd_ollama));
    assert!(!out.contains(&encoded));
    assert!(out.contains("tiny123"));
    assert_eq!(out.matches(MARK).count(), 2);
    assert_eq!(MIN_SECRET_LEN, 8);
    assert!(DEFAULT_KEY_ENVS.iter().any(|(k, _)| *k == "ollama"));
}

// ============================================================================
// Token Shapes, Query/Header/KV Patterns, Percent Encoding, JSON Walking
// ============================================================================

#[test]
fn percent_encode_and_decode_roundtrip_and_edge_cases() {
    assert_eq!(percent_encode_all("abc-123_4.5~"), "abc-123_4.5~");
    assert_eq!(percent_encode_all("a/b+c=d e"), "a%2Fb%2Bc%3Dd%20e");
    assert_eq!(percent_decode("a%2Fb%2bc%3Dd%20e"), "a/b+c=d e");
    // Malformed percent sequences pass through unchanged
    assert_eq!(percent_decode("100%ZZ%2"), "100%ZZ%2");
}

#[test]
fn known_token_shapes_and_non_matching_short_prefixes() {
    let _lock = lock_env();
    let sk = format!("sk-{}", "Ab12_cd-".repeat(2));
    let slack = format!("xoxp-{}", "9876543210-ab");
    let vercel = format!("vck_{}", "0123456789abcdef");
    let google = synthetic_google_key();

    assert_eq!(redact(&format!("a {sk} b"), &[]), format!("a {MARK} b"));
    assert_eq!(redact(&format!("a {slack} b"), &[]), format!("a {MARK} b"));
    assert_eq!(redact(&format!("a {vercel} b"), &[]), format!("a {MARK} b"));
    assert_eq!(redact(&format!("a {google} b"), &[]), format!("a {MARK} b"));

    // Below minimum length thresholds -> left untouched
    assert_eq!(redact("sk-short", &[]), "sk-short");
    assert_eq!(redact("xoxb-1234567", &[]), "xoxb-1234567");
    assert_eq!(redact("vck_short12345678", &[]), "vck_short12345678");
    assert_eq!(redact("AIzaShortKey", &[]), "AIzaShortKey");
}

#[test]
fn query_header_and_azure_kv_secrets_are_scrubbed_but_prose_survives() {
    let _lock = lock_env();
    let q = "https://s3.example/b?X-Amz-Credential=AKIA123456&X-Amz-Signature=deadbeef9999&ok=1";
    assert_eq!(
        redact(q, &[]),
        "https://s3.example/b?X-Amz-Credential=[redacted]&X-Amz-Signature=[redacted]&ok=1"
    );

    let hdr = r#"{"x-goog-api-key": "goog_val_123456", "access_token": "tok_999888777"}"#;
    assert_eq!(
        redact(hdr, &[]),
        r#"{"x-goog-api-key": "[redacted]", "access_token": "[redacted]"}"#
    );

    let kv = "SharedAccessKey=SecretKey987654321==;SharedAccessSignature=sr%3D123456789";
    assert_eq!(
        redact(kv, &[]),
        "SharedAccessKey=[redacted];SharedAccessSignature=[redacted]"
    );

    let quoted_sig = r#"{"Signature": "abcdef0123456789"}"#;
    assert_eq!(redact(quoted_sig, &[]), r#"{"Signature": "[redacted]"}"#);

    let prose = "signature: expected string but got integer";
    assert_eq!(redact(prose, &[]), prose);
}

#[test]
fn redact_value_walks_nested_json_keys_and_preserves_long_string_tail() {
    let _lock = lock_env();
    let secret = ["Tail", "Secret", "Value", "998877"].join("");
    let long_str = format!("{}suffix_with_{secret}_end", "a".repeat(MAX_SCAN + 10));

    let input = json!({
        secret.clone(): "v",
        "empty": "",
        "nums": [1, 2.5, null, false],
        "long": long_str,
    });
    let out = redact_value(&input, &[&secret]);

    assert_eq!(out[MARK], json!("v"));
    assert_eq!(out["empty"], json!(""));
    assert_eq!(out["nums"], json!([1, 2.5, null, false]));

    let scrubbed_long = out["long"].as_str().unwrap();
    assert!(scrubbed_long.len() > MAX_SCAN);
    assert!(scrubbed_long.ends_with(&format!("suffix_with_{MARK}_end")));
    assert!(!scrubbed_long.contains(&secret));
}

// ============================================================================
// High-Entropy Token Scrubber, URL Origin, Error Helpers, RedactingWriter
// ============================================================================

#[test]
fn scrub_long_tokens_and_redact_provider_text_behavior() {
    let _lock = lock_env();
    let random_tok = "9aB3cD4eF5gH6iJ7kL8m";
    let b64_tok = "Ab3Cd4Ef5Gh6Ij7Kl8Mn+/==";
    let masked_tok = "gsk_ab12****wxyz";
    let req_id = "req_1234567890abcdef1234";
    let gen_id = "gen-1234567890abcdef1234";
    let trace_val = "9aB3cD4eF5gH6iJ7kL8m";

    let msg = format!(
        "err {req_id} {gen_id} request_id={trace_val} trace is '{trace_val}' cf-ray: {trace_val} correlation-id: {trace_val} bad {random_tok} b64 {b64_tok} masked {masked_tok} plain_identifier_word"
    );
    let out = scrub_long_tokens(&msg);
    assert!(out.contains(req_id));
    assert!(out.contains(gen_id));
    assert!(out.contains(&format!("request_id={trace_val}")));
    assert!(out.contains(&format!("trace is '{trace_val}'")));
    assert!(out.contains(&format!("cf-ray: {trace_val}")));
    assert!(out.contains(&format!("correlation-id: {trace_val}")));
    assert!(out.contains("plain_identifier_word"));
    assert!(!out.contains(&format!("bad {random_tok}")));
    assert!(!out.contains(b64_tok));
    assert!(!out.contains("gsk_ab12"));
    assert_eq!(scrub_long_tokens(""), "");

    let combined = redact_provider_text(&format!("Bearer mytoken123456 and {random_tok}"), &[]);
    assert_eq!(combined, format!("Bearer {MARK} and {MARK}"));
}

#[test]
fn scrub_urls_to_origin_handles_ports_ipv6_parens_and_invalid_urls() {
    assert_eq!(scrub_urls_to_origin("no urls here"), "no urls here");
    assert_eq!(
        scrub_urls_to_origin("https://api.example.com:8443/v1/chat?k=1#frag"),
        "https://api.example.com:8443/\u{2026}"
    );
    assert_eq!(
        scrub_urls_to_origin("http://[::1]:11434/v1/models"),
        "http://[::1]:11434/\u{2026}"
    );
    assert_eq!(
        scrub_urls_to_origin("https://example.com/"),
        "https://example.com"
    );
    assert_eq!(
        scrub_urls_to_origin("(see https://example.com/a_(b)/c)."),
        "(see https://example.com/\u{2026})."
    );
    assert_eq!(
        scrub_urls_to_origin("broken https://:99999/x end"),
        "broken [url] end"
    );
}

#[test]
fn error_text_and_safe_error_format_and_scrub() {
    let _lock = lock_env();

    let json_err = error_text("JSONDecodeError", "unexpected EOF", Some("api.test"), 200);
    assert_eq!(
        json_err,
        "JSONDecodeError: the reply was not valid JSON (unexpected EOF) (api.test)"
    );

    // ProviderError omits duplicate prefix in error_text, but safe_error ensures it
    let prov = error_text(
        "ProviderError",
        "bad https://api.test/v1?key=secret123456\n  line2",
        Some("api.test"),
        200,
    );
    assert_eq!(prov, "bad https://api.test/\u{2026} line2");

    let empty_err = error_text("TimeoutError", "   ", None, 200);
    assert_eq!(empty_err, "TimeoutError");

    let safe = safe_error(
        "ProviderError",
        "token 9aB3cD4eF5gH6iJ7kL8m at https://api.test/secret/path",
        Some("api.test"),
        80,
    );
    assert!(safe.starts_with("ProviderError: "));
    assert!(safe.contains("https://api.test/\u{2026}"));
    assert!(!safe.contains("9aB3cD4eF5gH6iJ7kL8m"));
    assert!(safe.chars().count() <= 80);
}

#[test]
fn redacting_writer_scrubs_and_flushes() {
    let _lock = lock_env();
    let mut w = RedactingWriter::new(Vec::new());
    assert_eq!(w.write(b"").unwrap(), 0);
    write!(w, "Authorization: Bearer abcdef123456").unwrap();
    w.flush().unwrap();
    assert_eq!(
        String::from_utf8(w.into_inner()).unwrap(),
        "Authorization: Bearer [redacted]"
    );

    let secret = "WriterSecretValue9876";
    let mut w2 = RedactingWriter::with_extra(Vec::new(), vec![secret.into()]);
    writeln!(w2, "leaked={secret}").unwrap();
    assert_eq!(
        String::from_utf8(w2.into_inner()).unwrap(),
        "leaked=[redacted]\n"
    );
}

// ============================================================================
// Frame Privacy Guard Tests
// ============================================================================

#[test]
fn box_rect_window_rect_and_box_around_validation() {
    assert_eq!(
        BoxRect::new(5, 5, 5, 5).unwrap(),
        BoxRect {
            x0: 5,
            y0: 5,
            x1: 5,
            y1: 5
        }
    );
    assert_eq!(
        BoxRect::new(10, 0, 9, 5),
        Err(PrivacyError::InvalidBox {
            x0: 10,
            y0: 0,
            x1: 9,
            y1: 5
        })
    );
    assert!(BoxRect::new(0, 10, 5, 9).is_err());

    let raw = [
        WindowRect::new(10, 20, 30, 40),
        WindowRect::new(0, 0, 0, 10),
        WindowRect::new(0, 0, 10, -5),
        WindowRect::new(50, 60, 10, 10),
    ];
    let clean = sanitize_rects(&raw);
    assert_eq!(clean.len(), 2);
    assert!(clean[0].is_valid());

    assert_eq!(box_around(&[], 10, 10), Err(PrivacyError::EmptyRects));
    let b = box_around(&clean, 5, 10).unwrap();
    assert_eq!(
        b,
        BoxRect {
            x0: 5,
            y0: 10,
            x1: 65,
            y1: 80
        }
    );
}

#[test]
fn gray_frame_conversions_and_lit_outside_threshold() {
    // Buffer size mismatch errors
    assert!(matches!(
        GrayFrame::from_luma(4, 4, vec![0; 15]),
        Err(PrivacyError::InvalidFrameBuffer {
            expected: 16,
            actual: 15,
            ..
        })
    ));
    assert!(matches!(
        GrayFrame::from_rgb(2, 2, &[0; 11]),
        Err(PrivacyError::InvalidFrameBuffer {
            expected: 12,
            actual: 11,
            ..
        })
    ));
    assert!(matches!(
        GrayFrame::from_rgba(2, 2, &[0; 15]),
        Err(PrivacyError::InvalidFrameBuffer {
            expected: 16,
            actual: 15,
            ..
        })
    ));

    // BT.601 RGB & RGBA luma conversion
    let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let g_rgb = GrayFrame::from_rgb(2, 2, &rgb).unwrap();
    assert_eq!(g_rgb.size(), (2, 2));
    assert_eq!(g_rgb.luma, vec![76, 150, 29, 255]);

    let rgba = [0, 0, 0, 255, 255, 255, 255, 0];
    let g_rgba = GrayFrame::from_rgba(2, 1, &rgba).unwrap();
    assert_eq!(g_rgba.luma, vec![0, 255]);

    // LIT threshold: <= LIT (24) is dark, > LIT (25) is lit
    let dark_outside = GrayFrame::from_luma(4, 4, vec![LIT; 16]).unwrap();
    let box_rect = BoxRect::new(1, 1, 2, 2).unwrap();
    assert_eq!(lit_outside(&dark_outside, box_rect).unwrap(), 0.0);
    assert!(check_frame(&dark_outside, box_rect, MAX_LIT_OUTSIDE).is_ok());

    let mut one_lit = vec![LIT; 16];
    one_lit[0] = LIT + 1;
    let frame_one = GrayFrame::from_luma(4, 4, one_lit).unwrap();
    // 16 total - 4 inside = 12 outside; 1 lit outside => 1/12
    let frac = lit_outside(&frame_one, box_rect).unwrap();
    assert!((frac - 1.0 / 12.0).abs() < 1e-9);
    assert!(matches!(
        check_frame(&frame_one, box_rect, MAX_LIT_OUTSIDE),
        Err(PrivacyError::FrameLeakDetected { .. })
    ));

    // Empty 0x0 frame
    let empty = GrayFrame::from_luma(0, 0, vec![]).unwrap();
    assert_eq!(
        lit_outside(&empty, BoxRect::new(0, 0, 0, 0).unwrap()).unwrap(),
        0.0
    );
    assert_eq!(lit_outside_rects(&empty, &[], DEFAULT_RECT_PAD), 0.0);
}

#[test]
fn frame_guard_learn_fail_closed_any_size_and_log_cap() {
    let t0 = Instant::now();
    let dark = GrayFrame::from_luma(40, 40, vec![0; 40 * 40]).unwrap();

    // `size = None` populates `any_size`
    let rect = WindowRect::new(10, 10, 10, 10);
    let mut guard = FrameGuard::new(Some(&[rect]), None, DEFAULT_FRAME_GUARD_LIMIT);
    assert_eq!(guard.max_held_s, DEFAULT_MAX_HELD_SECS);
    for _ in 0..70 {
        assert!(guard.evaluate_at(&dark, t0));
    }
    assert_eq!(guard.passed, 70);
    // Diagnostic log is capped at 64 entries
    assert_eq!(guard.log.len(), 64);

    // Learning empty rects for a known size fails closed (holds frames instead of using stale rects)
    guard.learn((40, 40), &[]);
    assert!(!guard.evaluate_at(&dark, t0));
    assert_eq!(guard.held, 1);
    assert_eq!(guard.unknown, Some((40, 40)));

    // Re-learning valid rects clears `unknown` and allows frames again
    guard.learn((40, 40), &[rect]);
    assert_eq!(guard.unknown, None);
    assert!(guard.evaluate_at(&dark, t0 + Duration::from_millis(100)));

    // Holding past `max_held_s` trips the guard permanently; subsequent clean frames are blocked
    guard.learn((40, 40), &[]);
    assert!(!guard.evaluate_at(&dark, t0));
    assert!(!guard.held_too_long_at(t0 + Duration::from_secs(1)));
    assert!(!guard.evaluate_at(&dark, t0 + Duration::from_secs(3)));
    assert!(guard.tripped.is_some());
    guard.learn((40, 40), &[rect]);
    assert!(!guard.evaluate_at(&dark, t0 + Duration::from_secs(4)));
    assert_eq!(guard.blocked, 1);
}

// ============================================================================
// Password-Manager Exclusion & Egress Policy Tests
// ============================================================================

#[test]
fn password_manager_rules_and_merge_exclusions() {
    for &bundle in PASSWORD_MANAGER_BUNDLE_IDS {
        assert!(is_password_manager_bundle(bundle));
        assert!(is_password_manager_bundle(&format!(
            "  {}  ",
            bundle.to_uppercase()
        )));
    }
    assert!(!is_password_manager_bundle("com.example.editor"));

    for &proc_name in PASSWORD_MANAGER_PROCESS_NAMES {
        assert!(is_password_manager_process(proc_name));
        assert!(is_password_manager_process(&format!(
            r"C:\Apps\{}",
            proc_name.to_uppercase()
        )));
        assert!(is_password_manager_process(&format!("/opt/{proc_name}")));
    }
    assert!(!is_password_manager_process("calc.exe"));

    let merged = merge_excluded_bundles(
        &["  com.example.bank  ".into(), "".into()],
        &["COM.EXAMPLE.BANK".into(), "com.example.vault".into()],
    );
    assert_eq!(merged.len(), PASSWORD_MANAGER_BUNDLE_IDS.len() + 2);
    assert!(merged.iter().any(|b| b == "com.example.bank"));
    assert!(merged.iter().any(|b| b == "com.example.vault"));
}

#[test]
fn egress_spec_helpers_and_check_egress_rules() {
    assert_eq!(
        split_spec(" OpenAI : gpt-4o "),
        ("openai".into(), "gpt-4o".into())
    );
    assert_eq!(split_spec("local"), ("local".into(), String::new()));

    assert!(is_ollama_cloud("ollama:gemma4:cloud"));
    assert!(is_ollama_cloud("ollama:qwen3-CLOUD"));
    assert!(!is_ollama_cloud("ollama:llama3"));

    assert!(is_loopback_host("localhost"));
    assert!(is_loopback_host("127.0.0.1"));
    assert!(is_loopback_host("127.1.2.3"));
    assert!(is_loopback_host("::1"));
    assert!(is_loopback_host("[::1]"));
    assert!(!is_loopback_host("192.168.1.10"));
    assert!(!is_loopback_host("api.openai.com"));

    let mut cfg = EgressConfig {
        provider: "openai:gpt-4o".into(),
        decider: "local".into(),
        live_provider: "gemini:2.5-flash".into(),
        stt: "whisper-local".into(),
        allowed_providers: vec!["anthropic".into()],
        allowed_deciders: vec!["openai:gpt-4o-mini".into()],
        base_urls: HashMap::new(),
        pointer: None,
        pointer_url: None,
    };

    // Invalid empty or oversized specs
    assert_eq!(
        check_egress(EgressKind::Provider, "   ", &cfg),
        Err(PrivacyError::InvalidSpec {
            kind: "provider".into()
        })
    );
    assert!(matches!(
        check_egress(EgressKind::Decider, &"a".repeat(257), &cfg),
        Err(PrivacyError::InvalidSpec { .. })
    ));

    // Bare vendor allow-list permits any model for that vendor
    assert_eq!(
        check_egress(EgressKind::Provider, "anthropic:claude-sonnet", &cfg).unwrap(),
        "anthropic:claude-sonnet"
    );
    // Local providers are always permitted even if not in allowed_providers
    assert!(check_egress(EgressKind::Provider, "ollama:llama3", &cfg).is_ok());
    assert!(check_egress(EgressKind::Provider, "fake", &cfg).is_ok());

    // Remote unallowed decider reports `allowed_deciders`
    assert!(matches!(
        check_egress(EgressKind::Decider, "anthropic:claude-haiku", &cfg),
        Err(PrivacyError::EgressDenied { ref setting, .. }) if setting == "allowed_deciders"
    ));

    // Structured decider delegates locality check to provider
    assert!(is_local_spec(
        EgressKind::Decider,
        "structured:ollama:llama3",
        &cfg
    ));
    assert!(!is_local_spec(
        EgressKind::Decider,
        "structured:openai:gpt-4o",
        &cfg
    ));
    assert!(!is_local_spec(EgressKind::Decider, "structured:", &cfg));

    // Self-hosted vendor configured on a remote host is NOT local
    cfg.base_urls
        .insert("ollama".into(), "https://gpu.remote.example/v1".into());
    assert!(!is_local_spec(EgressKind::Provider, "ollama:llama3", &cfg));
    assert!(check_egress(EgressKind::Provider, "ollama:llama3", &cfg).is_err());

    // Wildcard allow-list permits any spec
    cfg.allowed_providers.push("*".into());
    assert!(check_egress(EgressKind::Provider, "ollama:gemma4:cloud", &cfg).is_ok());

    // configured_specs includes primary + allowed
    let live_specs = configured_specs(EgressKind::LiveProvider, &cfg);
    assert_eq!(live_specs[0], "gemini:2.5-flash");
    assert!(live_specs.contains(&"anthropic".to_string()));
}

#[test]
fn destination_disclosure_covers_all_local_and_remote_combinations() {
    // 1. Both local
    let mut cfg = EgressConfig {
        provider: "ollama:llama3".into(),
        decider: "heuristic".into(),
        stt: "whisper-local".into(),
        pointer: Some("local-ptr".into()),
        pointer_url: Some("http://127.0.0.1:9000".into()),
        ..Default::default()
    };
    let d1 = disclose_destinations(&cfg);
    assert!(d1.screen_stays_local && d1.voice_stays_local);
    assert!(d1.remote_screen_specs.is_empty() && d1.remote_voice_specs.is_empty());
    assert_eq!(d1.summary, "Screen frames and voice stay on this computer.");

    // 2. Screen local, voice remote
    cfg.stt = "deepgram:nova-2".into();
    let d2 = disclose_destinations(&cfg);
    assert!(d2.screen_stays_local && !d2.voice_stays_local);
    assert_eq!(d2.remote_voice_specs, vec!["deepgram:nova-2"]);
    assert!(d2.summary.contains("voice is sent to: deepgram:nova-2"));

    // 3. Screen remote (remote pointer), voice local
    cfg.stt = "off".into();
    cfg.pointer_url = Some("https://pointer.example/v1".into());
    assert!(!screen_stays_local(&cfg));
    let d3 = disclose_destinations(&cfg);
    assert!(!d3.screen_stays_local && d3.voice_stays_local);
    assert_eq!(d3.remote_screen_specs, vec!["pointer:local-ptr"]);
    assert!(d3.summary.contains("voice stays on this computer"));

    // 4. Both remote
    cfg.provider = "openai:gpt-4o".into();
    cfg.stt = "openai:whisper-1".into();
    let d4 = disclose_destinations(&cfg);
    assert!(!d4.screen_stays_local && !d4.voice_stays_local);
    assert!(
        d4.remote_screen_specs
            .contains(&"openai:gpt-4o".to_string())
    );
    assert_eq!(d4.remote_voice_specs, vec!["openai:whisper-1"]);

    // Empty planners -> screen_stays_local is false
    assert!(!screen_stays_local(&EgressConfig::default()));
}
