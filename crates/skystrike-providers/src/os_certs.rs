//! System root certificate merging and TLS certificate refusal classification.
//!
//! Clean-room Rust port of `opensky/app/certificates.js`:
//! - Merges operating-system trusted CA roots (corporate proxies, antivirus TLS
//!   inspection roots, enterprise Group Policy anchors) alongside the application's
//!   built-in root set without dropping built-in roots or weakening verification.
//!   Connections signed by certificates trusted by neither list still fail.
//! - Keeps error logging strictly sanitized (`"Could not read this computer's certificates."`)
//!   so OS paths or private environment details are never leaked into logs.
//! - Classifies OpenSSL/Node TLS refusal codes (`CERT_UNTRUSTED`, `CERT_HAS_EXPIRED`,
//!   `ERR_TLS_CERT_ALTNAME_INVALID`, etc.) as well as `rustls`/`reqwest` error chains so
//!   callers can distinguish untrusted certificates from offline servers or bad networks.

use std::collections::HashSet;
use std::error::Error as StdError;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use base64::Engine;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::warn;

/// Sanitized warning emitted when system root certificates cannot be read or applied.
///
/// Intentionally static so raw filesystem paths, usernames, or OS error details are
/// never leaked to logs.
pub const CERT_READ_WARNING: &str = "Could not read this computer's certificates.";

/// User-facing template shown when a server responds but its TLS certificate is refused.
pub const UNTRUSTED_SERVER_CERT_TEMPLATE: &str = "Could not verify the {provider} server certificate. Check your device clock or contact your network administrator.";

/// Node/OpenSSL TLS certificate refusal codes indicating the server answered and the
/// network works, so advice about connectivity or server downtime would mislead users.
pub const UNTRUSTED_CERT_CODES: &[&str] = &[
    "CERT_NOT_YET_VALID",
    "CERT_HAS_EXPIRED",
    "CERT_REVOKED",
    "CERT_UNTRUSTED",
    "CERT_REJECTED",
    "CERT_SIGNATURE_FAILURE",
    "DEPTH_ZERO_SELF_SIGNED_CERT",
    "SELF_SIGNED_CERT_IN_CHAIN",
    "UNABLE_TO_GET_ISSUER_CERT",
    "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
    "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
    "ERR_TLS_CERT_ALTNAME_INVALID",
];

const PEM_BEGIN_CERT: &str = "-----BEGIN CERTIFICATE-----";
const PEM_END_CERT: &str = "-----END CERTIFICATE-----";
const MAX_ERROR_CHAIN_DEPTH: usize = 32;

/// Logical certificate store queried by [`trust_system_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CertStore {
    /// The runtime/application's own default CA bundle (`"default"`).
    Default,
    /// The operating system's trusted root CA store (`"system"`).
    System,
}

impl CertStore {
    /// Returns the OpenSky/Node store identifier (`"default"` or `"system"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::System => "system",
        }
    }

    /// Parses a store identifier (`"default"` or `"system"`).
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "default" => Some(Self::Default),
            "system" => Some(Self::System),
            _ => None,
        }
    }
}

impl fmt::Display for CertStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed representation of the 12 TLS certificate refusal codes recognized by OpenSky.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CertRefusalCode {
    CertNotYetValid,
    CertHasExpired,
    CertRevoked,
    CertUntrusted,
    CertRejected,
    CertSignatureFailure,
    DepthZeroSelfSignedCert,
    SelfSignedCertInChain,
    UnableToGetIssuerCert,
    UnableToGetIssuerCertLocally,
    UnableToVerifyLeafSignature,
    ErrTlsCertAltnameInvalid,
}

impl CertRefusalCode {
    /// Returns the canonical OpenSSL/Node error code string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CertNotYetValid => "CERT_NOT_YET_VALID",
            Self::CertHasExpired => "CERT_HAS_EXPIRED",
            Self::CertRevoked => "CERT_REVOKED",
            Self::CertUntrusted => "CERT_UNTRUSTED",
            Self::CertRejected => "CERT_REJECTED",
            Self::CertSignatureFailure => "CERT_SIGNATURE_FAILURE",
            Self::DepthZeroSelfSignedCert => "DEPTH_ZERO_SELF_SIGNED_CERT",
            Self::SelfSignedCertInChain => "SELF_SIGNED_CERT_IN_CHAIN",
            Self::UnableToGetIssuerCert => "UNABLE_TO_GET_ISSUER_CERT",
            Self::UnableToGetIssuerCertLocally => "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
            Self::UnableToVerifyLeafSignature => "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
            Self::ErrTlsCertAltnameInvalid => "ERR_TLS_CERT_ALTNAME_INVALID",
        }
    }

    /// Parses an exact OpenSSL/Node certificate refusal code.
    pub fn parse(code: &str) -> Option<Self> {
        match code {
            "CERT_NOT_YET_VALID" => Some(Self::CertNotYetValid),
            "CERT_HAS_EXPIRED" => Some(Self::CertHasExpired),
            "CERT_REVOKED" => Some(Self::CertRevoked),
            "CERT_UNTRUSTED" => Some(Self::CertUntrusted),
            "CERT_REJECTED" => Some(Self::CertRejected),
            "CERT_SIGNATURE_FAILURE" => Some(Self::CertSignatureFailure),
            "DEPTH_ZERO_SELF_SIGNED_CERT" => Some(Self::DepthZeroSelfSignedCert),
            "SELF_SIGNED_CERT_IN_CHAIN" => Some(Self::SelfSignedCertInChain),
            "UNABLE_TO_GET_ISSUER_CERT" => Some(Self::UnableToGetIssuerCert),
            "UNABLE_TO_GET_ISSUER_CERT_LOCALLY" => Some(Self::UnableToGetIssuerCertLocally),
            "UNABLE_TO_VERIFY_LEAF_SIGNATURE" => Some(Self::UnableToVerifyLeafSignature),
            "ERR_TLS_CERT_ALTNAME_INVALID" => Some(Self::ErrTlsCertAltnameInvalid),
            _ => None,
        }
    }
}

impl fmt::Display for CertRefusalCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors produced when loading, parsing, or applying CA certificates.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CertError {
    /// Failed to read certificates from an OS store or CA bundle.
    #[error("failed to read certificate store: {0}")]
    StoreReadFailed(String),
    /// Failed to install the merged certificate list.
    #[error("failed to apply certificate store: {0}")]
    StoreApplyFailed(String),
    /// Input PEM string contained no valid certificate blocks.
    #[error("invalid PEM certificate data")]
    InvalidPem,
    /// A certificate could not be parsed by the TLS client layer.
    #[error("invalid certificate: {0}")]
    InvalidCertificate(String),
}

impl From<CertError> for crate::ProviderError {
    fn from(err: CertError) -> Self {
        Self::Config(err.to_string())
    }
}

/// Summary returned by [`trust_system_report`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustMergeReport {
    /// Number of newly added unique system certificates.
    pub added: usize,
    /// Total number of unique certificates after the merge attempt.
    pub total: usize,
    /// `true` when the active certificate list was replaced.
    pub updated: bool,
    /// `true` when reading or applying failed and existing defaults were kept.
    pub read_failed: bool,
}

/// Process-wide store of extra system CA certificates registered by [`trust_system`].
#[derive(Debug, Default)]
pub struct SystemCertRegistry {
    certs: RwLock<Vec<String>>,
}

impl SystemCertRegistry {
    /// Creates an empty certificate registry.
    pub const fn new() -> Self {
        Self {
            certs: RwLock::new(Vec::new()),
        }
    }

    /// Returns a cloned snapshot of all registered PEM certificates.
    pub fn snapshot(&self) -> Vec<String> {
        self.certs
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Replaces the stored PEM certificate list.
    pub fn replace(&self, certs: Vec<String>) -> Result<(), CertError> {
        let mut guard = self.certs.write().map_err(|_| {
            CertError::StoreApplyFailed("certificate registry lock poisoned".into())
        })?;
        *guard = certs;
        Ok(())
    }

    /// Clears all registered extra certificates.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.certs.write() {
            guard.clear();
        }
    }

    /// Applies all parseable registered PEM certificates onto a `reqwest::ClientBuilder`.
    ///
    /// Built-in webpki root certificates remain enabled; this only adds the merged
    /// system roots alongside them.
    pub fn apply_to_client_builder(
        &self,
        builder: reqwest::ClientBuilder,
    ) -> reqwest::ClientBuilder {
        let pems = self.snapshot();
        apply_pem_roots(builder, &pems).0
    }
}

fn global_registry() -> &'static SystemCertRegistry {
    static REGISTRY: OnceLock<SystemCertRegistry> = OnceLock::new();
    REGISTRY.get_or_init(SystemCertRegistry::new)
}

/// Deduplicates and merges `default_certs` with `system_certs`, preserving first-seen
/// order (`default_certs` first, then any new unique entries from `system_certs`).
///
/// Returns `None` when `system_certs` contributes no certificates beyond those already
/// present in `default_certs`. Otherwise returns `Some((merged, added))` where `added`
/// is the number of newly added unique system certificates.
pub fn merge_certificates<I1, I2, S1, S2>(
    default_certs: I1,
    system_certs: I2,
) -> Option<(Vec<String>, usize)>
where
    I1: IntoIterator<Item = S1>,
    I2: IntoIterator<Item = S2>,
    S1: Into<String>,
    S2: Into<String>,
{
    let mut seen = HashSet::new();
    let mut merged = Vec::new();

    for cert in default_certs {
        let cert = cert.into();
        if seen.insert(cert.clone()) {
            merged.push(cert);
        }
    }
    let own_unique = merged.len();

    for cert in system_certs {
        let cert = cert.into();
        if seen.insert(cert.clone()) {
            merged.push(cert);
        }
    }

    if merged.len() == own_unique {
        return None;
    }

    let added = merged.len() - own_unique;
    Some((merged, added))
}

/// Clean-room port of OpenSky's `trustSystem({ read, use })` with an injectable warning
/// sink for deterministic testing.
///
/// - Reads [`CertStore::Default`] and [`CertStore::System`].
/// - Deduplicates while keeping the default certificates first.
/// - Does not invoke `apply` when no new certificates were found.
/// - On any read or apply error, keeps the existing defaults intact, emits only the
///   static sanitized [`CERT_READ_WARNING`] (never the underlying error text), and
///   returns `0`.
pub fn trust_system_with<R, U, W, E1, E2>(
    mut read: R,
    mut apply: U,
    mut warn_fn: W,
) -> TrustMergeReport
where
    R: FnMut(CertStore) -> Result<Vec<String>, E1>,
    U: FnMut(Vec<String>) -> Result<(), E2>,
    W: FnMut(&'static str),
{
    let own = match read(CertStore::Default) {
        Ok(list) => list,
        Err(_) => {
            warn_fn(CERT_READ_WARNING);
            return TrustMergeReport {
                read_failed: true,
                ..TrustMergeReport::default()
            };
        }
    };

    let system = match read(CertStore::System) {
        Ok(list) => list,
        Err(_) => {
            warn_fn(CERT_READ_WARNING);
            return TrustMergeReport {
                read_failed: true,
                ..TrustMergeReport::default()
            };
        }
    };

    let own_unique = own.iter().collect::<HashSet<_>>().len();
    let Some((merged, added)) = merge_certificates(own, system) else {
        return TrustMergeReport {
            added: 0,
            total: own_unique,
            updated: false,
            read_failed: false,
        };
    };

    let total = merged.len();
    if apply(merged).is_err() {
        warn_fn(CERT_READ_WARNING);
        return TrustMergeReport {
            added: 0,
            total: own_unique,
            updated: false,
            read_failed: true,
        };
    }

    TrustMergeReport {
        added,
        total,
        updated: true,
        read_failed: false,
    }
}

/// Convenience wrapper over [`trust_system_with`] returning only the count of newly
/// added certificates and logging sanitized warnings through `tracing::warn!`.
pub fn trust_system_with_hooks<R, U, E1, E2>(read: R, apply: U) -> usize
where
    R: FnMut(CertStore) -> Result<Vec<String>, E1>,
    U: FnMut(Vec<String>) -> Result<(), E2>,
{
    trust_system_with(read, apply, |msg| warn!("{msg}")).added
}

/// Loads this computer's trusted root CA certificates and merges them into the
/// process-wide [`SystemCertRegistry`], returning a detailed [`TrustMergeReport`].
///
/// Built-in webpki roots stay enabled in [`apply_trusted_roots`]; only newly discovered
/// system roots are added. Calling this repeatedly is idempotent (`added == 0`).
pub fn trust_system_report() -> TrustMergeReport {
    let registry = global_registry();
    trust_system_with(
        |store| match store {
            CertStore::Default => Ok(registry.snapshot()),
            CertStore::System => read_system_ca_certificates(),
        },
        |all| registry.replace(all),
        |msg| warn!("{msg}"),
    )
}

/// Process-wide clean-room equivalent of `trustSystem()`.
///
/// Merges this computer's trusted root CA certificates into the process-wide registry
/// and returns the number of newly added unique certificates (`0` if unchanged or if
/// reading failed).
pub fn trust_system() -> usize {
    trust_system_report().added
}

/// Returns a snapshot of the PEM certificates currently trusted in the process-wide
/// system certificate registry.
pub fn trusted_system_certificates() -> Vec<String> {
    global_registry().snapshot()
}

/// Applies all currently registered system root certificates to a `reqwest::ClientBuilder`
/// while preserving built-in webpki root certificates.
pub fn apply_trusted_roots(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    global_registry().apply_to_client_builder(builder)
}

/// Parses PEM-encoded root certificates via `reqwest::Certificate::from_pem_bundle` and
/// adds every valid certificate onto `builder`, returning `(builder, applied_count)`.
///
/// Individual malformed PEM blocks are skipped so a single corrupt entry in a local CA
/// store never breaks TLS client construction.
pub fn apply_pem_roots(
    mut builder: reqwest::ClientBuilder,
    pem_certs: &[String],
) -> (reqwest::ClientBuilder, usize) {
    let mut applied = 0usize;
    for pem in pem_certs {
        if let Ok(parsed) = reqwest::Certificate::from_pem_bundle(pem.as_bytes()) {
            for cert in parsed {
                builder = builder.add_root_certificate(cert);
                applied += 1;
            }
        }
    }
    (builder, applied)
}

/// Builds a `reqwest::Client` that trusts both built-in webpki roots and the registered
/// system roots, gracefully falling back to a plain built-in-roots client if `rustls`
/// rejects a legacy or malformed certificate from the local OS store.
pub fn build_http_client_with_trusted_roots<F>(
    configure: F,
) -> Result<reqwest::Client, reqwest::Error>
where
    F: Fn(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
{
    let pems = trusted_system_certificates();
    if pems.is_empty() {
        return configure(reqwest::Client::builder()).build();
    }

    let (builder, applied) = apply_pem_roots(configure(reqwest::Client::builder()), &pems);
    if applied == 0 {
        return builder.build();
    }

    match builder.build() {
        Ok(client) => Ok(client),
        Err(_) => {
            // One or more OS roots may use unsupported legacy encoding/curves;
            // fall back cleanly to built-in roots without leaking OS details.
            warn!("{CERT_READ_WARNING}");
            configure(reqwest::Client::builder()).build()
        }
    }
}

/// Returns `true` when `code` is one of the 12 TLS certificate refusal codes indicating
/// that the server answered over a working network but its certificate was untrusted.
pub fn untrusted(code: &str) -> bool {
    CertRefusalCode::parse(code).is_some()
}

/// Convenience variant of [`untrusted`] accepting an optional error code.
pub fn is_untrusted_code(code: Option<&str>) -> bool {
    code.is_some_and(untrusted)
}

/// Formats OpenSky's standard user-facing untrusted certificate message for `provider`.
pub fn format_untrusted_cert_message(provider: &str) -> String {
    UNTRUSTED_SERVER_CERT_TEMPLATE.replace("{provider}", provider)
}

/// Classifies an OpenSSL, Node, `rustls`, `webpki`, or `reqwest` TLS error message into
/// a [`CertRefusalCode`] if it represents a certificate trust or validation failure.
///
/// Returns `None` for non-certificate failures such as DNS lookup errors, refused
/// sockets, resets, or timeouts.
pub fn classify_tls_error_message(message: &str) -> Option<CertRefusalCode> {
    for &code in UNTRUSTED_CERT_CODES {
        if message.contains(code) {
            return CertRefusalCode::parse(code);
        }
    }

    let lower = message.to_ascii_lowercase();
    let has_cert_context = lower.contains("cert")
        || lower.contains("x509")
        || lower.contains("x.509")
        || lower.contains("issuer")
        || lower.contains("webpki")
        || lower.contains("tls");

    if lower.contains("notvalidforname")
        || lower.contains("altname")
        || lower.contains("hostname mismatch")
        || lower.contains("certificate is not valid for")
    {
        return Some(CertRefusalCode::ErrTlsCertAltnameInvalid);
    }
    if lower.contains("notvalidyet") || (has_cert_context && lower.contains("not yet valid")) {
        return Some(CertRefusalCode::CertNotYetValid);
    }
    if lower.contains("certificateexpired") || (has_cert_context && lower.contains("expired")) {
        return Some(CertRefusalCode::CertHasExpired);
    }
    if lower.contains("certificaterevoked") || (has_cert_context && lower.contains("revoked")) {
        return Some(CertRefusalCode::CertRevoked);
    }
    if lower.contains("badsignature")
        || (has_cert_context
            && (lower.contains("signature failure") || lower.contains("invalid signature")))
    {
        return Some(CertRefusalCode::CertSignatureFailure);
    }
    if lower.contains("self-signed") || lower.contains("self signed") {
        return Some(CertRefusalCode::SelfSignedCertInChain);
    }
    if lower.contains("unknownissuer")
        || lower.contains("unknown issuer")
        || lower.contains("unknown ca")
        || lower.contains("invalid peer certificate")
        || lower.contains("certificate verify failed")
        || lower.contains("certificate not trusted")
        || (has_cert_context && lower.contains("untrusted"))
    {
        return Some(CertRefusalCode::CertUntrusted);
    }

    None
}

/// Returns `true` when `message` describes a TLS certificate trust/validation failure.
pub fn is_untrusted_error_message(message: &str) -> bool {
    classify_tls_error_message(message).is_some()
}

/// Walks an error and its [`StdError::source`] chain (up to 32 levels) to classify any
/// underlying TLS certificate verification failure.
pub fn classify_error_chain(err: &(dyn StdError + 'static)) -> Option<CertRefusalCode> {
    let mut current: Option<&(dyn StdError + 'static)> = Some(err);
    for _ in 0..MAX_ERROR_CHAIN_DEPTH {
        let node = current?;
        if let Some(code) = classify_tls_error_message(&node.to_string()) {
            return Some(code);
        }
        current = node.source();
    }
    None
}

/// Returns `true` when a `reqwest::Error` (or any error in its source chain) failed due
/// to an untrusted or invalid TLS server certificate.
pub fn is_untrusted_reqwest_error(err: &reqwest::Error) -> bool {
    classify_error_chain(err).is_some()
}

/// Encodes raw X.509 DER certificate bytes as canonical 64-column PEM text.
pub fn der_to_pem(der: &[u8]) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(der);
    let mut out = String::with_capacity(
        PEM_BEGIN_CERT.len() + PEM_END_CERT.len() + encoded.len() + encoded.len() / 64 + 4,
    );
    out.push_str(PEM_BEGIN_CERT);
    out.push('\n');
    for chunk in encoded.as_bytes().chunks(64) {
        if let Ok(line) = std::str::from_utf8(chunk) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str(PEM_END_CERT);
    out.push('\n');
    out
}

/// Extracts all normalized `-----BEGIN CERTIFICATE----- ... -----END CERTIFICATE-----`
/// PEM blocks from `pem_bundle`, skipping surrounding comments and malformed blocks.
pub fn extract_pem_certificates(pem_bundle: &str) -> Vec<String> {
    let mut certs = Vec::new();
    let mut in_block = false;
    let mut current = String::new();
    let mut has_body = false;

    for raw_line in pem_bundle.lines() {
        let line = raw_line.trim();
        if line == PEM_BEGIN_CERT {
            in_block = true;
            has_body = false;
            current.clear();
            current.push_str(PEM_BEGIN_CERT);
            current.push('\n');
            continue;
        }
        if !in_block {
            continue;
        }
        if line == PEM_END_CERT {
            if has_body {
                current.push_str(PEM_END_CERT);
                current.push('\n');
                certs.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            in_block = false;
            has_body = false;
            continue;
        }
        if !line.is_empty() {
            has_body = true;
            current.push_str(line);
            current.push('\n');
        }
    }

    certs
}

/// Reads PEM certificates from a single file path.
pub fn read_pem_file(path: &Path) -> Result<Vec<String>, CertError> {
    let text = fs::read_to_string(path)
        .map_err(|e| CertError::StoreReadFailed(format!("failed to read PEM file: {e}")))?;
    Ok(extract_pem_certificates(&text))
}

/// Reads all `.pem` and `.crt` certificate files directly inside `dir`.
pub fn read_pem_dir(dir: &Path) -> Result<Vec<String>, CertError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| CertError::StoreReadFailed(format!("failed to read PEM directory: {e}")))?;
    let mut certs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        if matches!(ext.as_deref(), Some("pem" | "crt" | "cer"))
            && let Ok(found) = read_pem_file(&path)
        {
            certs.extend(found);
        }
    }
    Ok(certs)
}

/// Reads this computer's trusted root CA certificates from the OS store plus any
/// extra certificates configured via `SSL_CERT_FILE` / `SSL_CERT_DIR`.
pub fn read_system_ca_certificates() -> Result<Vec<String>, CertError> {
    let mut certs = platform_certs::read_os_root_certificates()?;

    if let Some(file) = std::env::var_os("SSL_CERT_FILE")
        && !file.is_empty()
        && let Ok(extra) = read_pem_file(Path::new(&file))
    {
        certs.extend(extra);
    }

    if let Some(dir) = std::env::var_os("SSL_CERT_DIR")
        && !dir.is_empty()
        && let Ok(extra) = read_pem_dir(Path::new(&dir))
    {
        certs.extend(extra);
    }

    Ok(certs)
}

#[cfg(windows)]
mod platform_certs {
    use core::ffi::c_void;

    use super::{CertError, der_to_pem};

    const X509_ASN_ENCODING: u32 = 0x0000_0001;

    #[repr(C)]
    struct CertContext {
        dw_cert_encoding_type: u32,
        pb_cert_encoded: *const u8,
        cb_cert_encoded: u32,
        _p_cert_info: *const c_void,
        _h_cert_store: *const c_void,
    }

    #[link(name = "crypt32")]
    unsafe extern "system" {
        fn CertOpenSystemStoreW(hprov: usize, sz_subsystem_protocol: *const u16) -> *mut c_void;
        fn CertEnumCertificatesInStore(
            h_cert_store: *mut c_void,
            p_prev_cert_context: *const CertContext,
        ) -> *const CertContext;
        fn CertFreeCertificateContext(p_cert_context: *const CertContext) -> i32;
        fn CertCloseStore(h_cert_store: *mut c_void, dw_flags: u32) -> i32;
    }

    struct StoreGuard(*mut c_void);

    impl Drop for StoreGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an open HCERTSTORE returned by `CertOpenSystemStoreW`
                // and exclusively owned by this guard.
                unsafe {
                    CertCloseStore(self.0, 0);
                }
            }
        }
    }

    struct ContextGuard(*const CertContext);

    impl ContextGuard {
        fn into_raw(mut self) -> *const CertContext {
            let ptr = self.0;
            self.0 = core::ptr::null();
            ptr
        }
    }

    impl Drop for ContextGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `CertEnumCertificatesInStore` and has
                // not yet been handed back to `CertEnumCertificatesInStore`.
                unsafe {
                    CertFreeCertificateContext(self.0);
                }
            }
        }
    }

    pub(super) fn read_os_root_certificates() -> Result<Vec<String>, CertError> {
        const ROOT_STORE: [u16; 5] = [b'R' as u16, b'O' as u16, b'O' as u16, b'T' as u16, 0];

        // SAFETY: `ROOT_STORE` is a valid NUL-terminated UTF-16 string; `hprov = 0` uses
        // the default cryptographic provider.
        let handle = unsafe { CertOpenSystemStoreW(0, ROOT_STORE.as_ptr()) };
        if handle.is_null() {
            return Err(CertError::StoreReadFailed(
                "CertOpenSystemStoreW(ROOT) returned null".into(),
            ));
        }
        let _store = StoreGuard(handle);

        let mut certs = Vec::new();
        let mut prev: *const CertContext = core::ptr::null();

        loop {
            // SAFETY: `handle` remains open via `_store`, and `prev` is either null or
            // the previous pointer returned by `CertEnumCertificatesInStore`, which
            // releases `prev` as it advances.
            let next = unsafe { CertEnumCertificatesInStore(handle, prev) };
            if next.is_null() {
                break;
            }
            let guard = ContextGuard(next);
            // SAFETY: `next` is a valid non-null `PCCERT_CONTEXT` for the lifetime of `guard`.
            let ctx = unsafe { &*guard.0 };
            if (ctx.dw_cert_encoding_type & X509_ASN_ENCODING) != 0
                && !ctx.pb_cert_encoded.is_null()
                && ctx.cb_cert_encoded > 0
            {
                // SAFETY: `pb_cert_encoded` points to `cb_cert_encoded` valid DER bytes
                // owned by `ctx` while `guard` is alive.
                let der = unsafe {
                    core::slice::from_raw_parts(ctx.pb_cert_encoded, ctx.cb_cert_encoded as usize)
                };
                certs.push(der_to_pem(der));
            }
            prev = guard.into_raw();
        }

        Ok(certs)
    }
}

#[cfg(target_os = "macos")]
mod platform_certs {
    use std::process::Command;

    use super::{CertError, extract_pem_certificates};

    const KEYCHAINS: &[&str] = &[
        "/System/Library/Keychains/SystemRootCertificates.keychain",
        "/Library/Keychains/System.keychain",
    ];

    pub(super) fn read_os_root_certificates() -> Result<Vec<String>, CertError> {
        let mut certs = Vec::new();
        let mut any_ok = false;

        for keychain in KEYCHAINS {
            let output = Command::new("/usr/bin/security")
                .args(["find-certificate", "-a", "-p", keychain])
                .output();
            if let Ok(out) = output
                && out.status.success()
            {
                any_ok = true;
                if let Ok(text) = String::from_utf8(out.stdout) {
                    certs.extend(extract_pem_certificates(&text));
                }
            }
        }

        if !any_ok {
            return Err(CertError::StoreReadFailed(
                "failed to query macOS system keychains".into(),
            ));
        }

        Ok(certs)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform_certs {
    use std::path::Path;

    use super::{CertError, read_pem_dir, read_pem_file};

    const CA_BUNDLE_PATHS: &[&str] = &[
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
        "/etc/pki/tls/cacert.pem",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/etc/ssl/cert.pem",
    ];

    const CA_DIRS: &[&str] = &["/etc/ssl/certs", "/etc/pki/tls/certs"];

    pub(super) fn read_os_root_certificates() -> Result<Vec<String>, CertError> {
        for candidate in CA_BUNDLE_PATHS {
            let path = Path::new(candidate);
            if path.is_file() {
                return read_pem_file(path);
            }
        }

        for candidate in CA_DIRS {
            let path = Path::new(candidate);
            if path.is_dir() {
                return read_pem_dir(path);
            }
        }

        Err(CertError::StoreReadFailed(
            "no system CA bundle or directory found".into(),
        ))
    }
}

#[cfg(not(any(windows, unix)))]
mod platform_certs {
    use super::CertError;

    pub(super) fn read_os_root_certificates() -> Result<Vec<String>, CertError> {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct NestedError {
        msg: &'static str,
        inner: Option<Box<dyn StdError + 'static>>,
    }

    impl fmt::Display for NestedError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.msg)
        }
    }

    impl StdError for NestedError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.inner.as_deref()
        }
    }

    #[test]
    fn keeps_own_certificates_and_adds_system_once() {
        let mut used: Vec<Vec<String>> = Vec::new();
        let mut warnings: Vec<&'static str> = Vec::new();

        let report = trust_system_with(
            |store| -> Result<Vec<String>, &'static str> {
                Ok(match store {
                    CertStore::Default => vec!["a".into(), "b".into()],
                    CertStore::System => vec!["b".into(), "c".into(), "c".into()],
                })
            },
            |all| -> Result<(), &'static str> {
                used.push(all);
                Ok(())
            },
            |msg| warnings.push(msg),
        );

        assert_eq!(report.added, 1);
        assert_eq!(report.total, 3);
        assert!(report.updated);
        assert!(!report.read_failed);
        assert!(warnings.is_empty());
        assert_eq!(used, vec![vec!["a", "b", "c"]]);
    }

    #[test]
    fn changes_nothing_without_another_certificate() {
        let mut warnings: Vec<&'static str> = Vec::new();
        let mut applied = false;

        let report = trust_system_with(
            |_store| -> Result<Vec<String>, &'static str> { Ok(vec!["a".into(), "b".into()]) },
            |_all| -> Result<(), &'static str> {
                applied = true;
                Ok(())
            },
            |msg| warnings.push(msg),
        );

        assert_eq!(report.added, 0);
        assert_eq!(report.total, 2);
        assert!(!report.updated);
        assert!(!report.read_failed);
        assert!(!applied);
        assert!(warnings.is_empty());
    }

    #[test]
    fn read_failure_keeps_defaults_and_sanitizes_warning() {
        let mut warnings: Vec<&'static str> = Vec::new();
        let mut applied = false;

        let report = trust_system_with(
            |store| match store {
                CertStore::Default => Ok(vec!["a".into()]),
                CertStore::System => Err("/Users/someone/private"),
            },
            |_all| -> Result<(), &'static str> {
                applied = true;
                Ok(())
            },
            |msg| warnings.push(msg),
        );

        assert_eq!(report.added, 0);
        assert!(!report.updated);
        assert!(report.read_failed);
        assert!(!applied);
        assert_eq!(warnings, vec![CERT_READ_WARNING]);
        assert!(!warnings[0].contains("someone"));
        assert!(!warnings[0].contains("private"));
    }

    #[test]
    fn default_read_and_apply_failures_emit_sanitized_warning() {
        let mut warnings: Vec<&'static str> = Vec::new();
        let default_fail = trust_system_with(
            |_store| -> Result<Vec<String>, &'static str> { Err("C:\\Users\\secret\\certs") },
            |_all| -> Result<(), &'static str> { Ok(()) },
            |msg| warnings.push(msg),
        );
        assert_eq!(default_fail.added, 0);
        assert!(default_fail.read_failed);
        assert_eq!(warnings, vec![CERT_READ_WARNING]);
        assert!(!warnings[0].contains("secret"));

        warnings.clear();
        let apply_fail = trust_system_with(
            |store| -> Result<Vec<String>, &'static str> {
                Ok(match store {
                    CertStore::Default => vec!["a".into()],
                    CertStore::System => vec!["b".into()],
                })
            },
            |_all| -> Result<(), &'static str> { Err("internal store error with /secret/path") },
            |msg| warnings.push(msg),
        );
        assert_eq!(apply_fail.added, 0);
        assert!(!apply_fail.updated);
        assert!(apply_fail.read_failed);
        assert_eq!(warnings, vec![CERT_READ_WARNING]);
        assert!(!warnings[0].contains("secret"));
    }

    #[test]
    fn recognizes_all_twelve_untrusted_cert_codes() {
        assert_eq!(UNTRUSTED_CERT_CODES.len(), 12);
        for &code in UNTRUSTED_CERT_CODES {
            assert!(untrusted(code), "expected {code} to be untrusted");
            assert!(is_untrusted_code(Some(code)));
            let parsed = CertRefusalCode::parse(code).expect("code must parse");
            assert_eq!(parsed.as_str(), code);
            assert_eq!(parsed.to_string(), code);
        }

        assert!(!is_untrusted_code(None));
        for non_cert in [
            "",
            "ECONNREFUSED",
            "ENOTFOUND",
            "ETIMEDOUT",
            "ECONNRESET",
            "cert_untrusted",
            "UNKNOWN_CODE",
        ] {
            assert!(!untrusted(non_cert), "{non_cert} must not match");
        }
    }

    #[test]
    fn classifies_rustls_and_openssl_error_messages_and_chains() {
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: UnknownIssuer"),
            Some(CertRefusalCode::CertUntrusted)
        );
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: Expired"),
            Some(CertRefusalCode::CertHasExpired)
        );
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: NotValidYet"),
            Some(CertRefusalCode::CertNotYetValid)
        );
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: NotValidForName"),
            Some(CertRefusalCode::ErrTlsCertAltnameInvalid)
        );
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: Revoked"),
            Some(CertRefusalCode::CertRevoked)
        );
        assert_eq!(
            classify_tls_error_message("invalid peer certificate: BadSignature"),
            Some(CertRefusalCode::CertSignatureFailure)
        );
        assert_eq!(
            classify_tls_error_message("self-signed certificate in certificate chain"),
            Some(CertRefusalCode::SelfSignedCertInChain)
        );
        assert_eq!(
            classify_tls_error_message("wrapped DEPTH_ZERO_SELF_SIGNED_CERT error"),
            Some(CertRefusalCode::DepthZeroSelfSignedCert)
        );

        assert_eq!(
            classify_tls_error_message("tcp connect error: connection refused"),
            None
        );
        assert_eq!(
            classify_tls_error_message("dns error: failed to lookup address information"),
            None
        );
        assert_eq!(classify_tls_error_message("operation timed out"), None);
        assert!(!is_untrusted_error_message("HTTP 503 Service Unavailable"));

        let chain = NestedError {
            msg: "error sending request for url (https://localhost:8443/)",
            inner: Some(Box::new(NestedError {
                msg: "client error (Connect)",
                inner: Some(Box::new(NestedError {
                    msg: "invalid peer certificate: UnknownIssuer",
                    inner: None,
                })),
            })),
        };
        assert_eq!(
            classify_error_chain(&chain),
            Some(CertRefusalCode::CertUntrusted)
        );
    }

    #[test]
    fn formats_untrusted_provider_message() {
        assert_eq!(
            format_untrusted_cert_message("localhost"),
            "Could not verify the localhost server certificate. Check your device clock or contact your network administrator."
        );
    }

    #[test]
    fn der_to_pem_and_extract_pem_certificates_round_trip() {
        let der = [0x30u8; 80];
        let pem = der_to_pem(&der);
        assert!(pem.starts_with("-----BEGIN CERTIFICATE-----\n"));
        assert!(pem.ends_with("-----END CERTIFICATE-----\n"));
        for line in pem.lines().skip(1) {
            if line == PEM_END_CERT {
                break;
            }
            assert!(line.len() <= 64);
        }

        let bundle = format!(
            "# comment header\r\n{pem}\r\n-----BEGIN CERTIFICATE-----\r\n-----END CERTIFICATE-----\r\n{pem}"
        );
        let extracted = extract_pem_certificates(&bundle);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0], pem);
        assert_eq!(extracted[1], pem);
    }

    #[test]
    fn apply_pem_roots_skips_invalid_entries_safely() {
        let bad = vec![
            "not a pem".to_string(),
            "-----BEGIN CERTIFICATE-----\n???\n-----END CERTIFICATE-----\n".to_string(),
        ];
        let (builder, applied) = apply_pem_roots(reqwest::Client::builder(), &bad);
        assert_eq!(applied, 0);
        assert!(builder.build().is_ok());
    }

    #[test]
    fn registry_merge_is_idempotent() {
        let reg = SystemCertRegistry::new();
        let first = trust_system_with_hooks(
            |store| -> Result<Vec<String>, CertError> {
                Ok(match store {
                    CertStore::Default => reg.snapshot(),
                    CertStore::System => vec!["cert-1".into(), "cert-2".into(), "cert-1".into()],
                })
            },
            |all| reg.replace(all),
        );
        assert_eq!(first, 2);
        assert_eq!(reg.snapshot(), vec!["cert-1", "cert-2"]);

        let second = trust_system_with_hooks(
            |store| -> Result<Vec<String>, CertError> {
                Ok(match store {
                    CertStore::Default => reg.snapshot(),
                    CertStore::System => vec!["cert-2".into(), "cert-1".into()],
                })
            },
            |all| reg.replace(all),
        );
        assert_eq!(second, 0);
        assert_eq!(reg.snapshot(), vec!["cert-1", "cert-2"]);

        reg.clear();
        assert!(reg.snapshot().is_empty());
    }

    #[test]
    fn cert_store_round_trip() {
        assert_eq!(CertStore::parse("default"), Some(CertStore::Default));
        assert_eq!(CertStore::parse("system"), Some(CertStore::System));
        assert_eq!(CertStore::parse("other"), None);
        assert_eq!(CertStore::Default.to_string(), "default");
        assert_eq!(CertStore::System.to_string(), "system");
    }

    #[cfg(windows)]
    #[test]
    fn windows_system_root_store_reads_valid_pems() {
        let certs = read_system_ca_certificates().expect("Windows ROOT store should be readable");
        for pem in certs.iter().take(5) {
            assert!(pem.starts_with(PEM_BEGIN_CERT));
            assert!(pem.trim_end().ends_with(PEM_END_CERT));
        }
    }
}
