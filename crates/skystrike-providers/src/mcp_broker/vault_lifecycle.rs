//! Versioned DPAPI Credential Vault Lifecycle for SkyStrike v0.5.0.
//!
//! Implements NOCA-grade secret reference governance in pure Rust:
//! - [`CredentialRef`]: Strictly validated versioned secret references
//!   (`sky1:<32-hex-ns>:<family>:<64-hex-sha256>:<32-hex-gen>`). Configuration
//!   files and journals store references only — never raw secrets.
//! - [`GenerationJournal`]: Write-ahead durable lifecycle journal
//!   (`Staging -> Verified -> Deleted`) with mandatory constant-time
//!   read-after-write verification before marking a generation `Verified`.
//! - [`SecretBackend`] + [`DpapiVaultBackend`]: Windows Credential Manager
//!   (`CredWriteW`/`CredReadW`/`CredDeleteW`) for `<= 2560 B` secrets plus
//!   DPAPI `CryptProtectData`/`CryptUnprotectData` encrypted overflow blobs
//!   for larger payloads (e.g., OAuth 2.1 token sets), plus an RAII `probe()`
//!   self-test and an injectable [`InMemorySecretBackend`] for deterministic tests.
//! - [`SecretAuditor`] & CAS [`SecretMigrator`]: Audits config trees for
//!   inline secret literals and migrates them into the vault using encrypted
//!   backups and SHA-256 compare-and-swap before overwriting config files.
//! - [`CredentialConsumerIndex`]: Delete guard blocking retirement of any
//!   credential reference still referenced by an active config or consumer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::ProviderError;
use crate::mcp_broker::{
    atomic_write_private, constant_time_eq, is_symlink_or_reparse, now_epoch_ms, random_hex,
    reject_symlink, sha256_hex,
};

/// Maximum secret payload accepted by [`VaultStore`] (1 MiB).
pub const MAX_VAULT_SECRET_BYTES: usize = 1024 * 1024;

/// Windows Credential Manager per-credential blob limit (2560 bytes).
/// Payloads exceeding this threshold transparently spill to DPAPI-sealed overflow blobs.
pub const WIN_CRED_MAX_BYTES: usize = 2560;

/// Prefix written into migrated raw key files (`SKY1:<CredentialRef>\n`).
pub const KEY_REFERENCE_PREFIX: &str = "SKY1:";

/// Sensitive JSON field names audited and eligible for automatic CAS migration.
const SENSITIVE_FIELD_NAMES: &[&str] = &[
    "authorization",
    "api_key",
    "auth_token",
    "password",
    "client_secret",
    "refresh_token",
    "access_token",
    "private_key",
    "server_private_key",
    "service_auth_token",
    "vnc_password",
];

/// Typed errors returned by the credential vault lifecycle subsystem.
///
/// Error messages deliberately omit raw secret material and backend stderr/bodies.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VaultLifecycleError {
    #[error("credential not found: {0}")]
    Missing(String),
    #[error("credential store unavailable: {0}")]
    BackendUnavailable(String),
    #[error("credential access denied: {0}")]
    AccessDenied(String),
    #[error("credential reference or payload corrupt: {0}")]
    Corrupt(String),
    #[error("credential conflict (CAS mismatch or backend change): {0}")]
    Conflict(String),
    #[error("credential backend unsupported: {0}")]
    Unsupported(String),
    #[error("cannot delete active credential '{reference}'; still referenced by {consumers:?}")]
    ConsumerStillActive {
        reference: String,
        consumers: Vec<String>,
    },
    #[error("filesystem or policy violation: {0}")]
    PolicyRejected(String),
}

impl From<VaultLifecycleError> for ProviderError {
    fn from(err: VaultLifecycleError) -> Self {
        match err {
            VaultLifecycleError::PolicyRejected(msg) | VaultLifecycleError::AccessDenied(msg) => {
                ProviderError::PolicyRejected(msg)
            }
            other => ProviderError::Vault(other.to_string()),
        }
    }
}

/// RAII secret byte buffer that securely wipes its backing storage on drop and
/// never prints raw secret bytes in [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct ZeroizingBytes {
    inner: Vec<u8>,
}

impl ZeroizingBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { inner: bytes }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.inner
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn to_utf8_string(&self) -> Result<String, VaultLifecycleError> {
        String::from_utf8(self.inner.clone())
            .map_err(|_| VaultLifecycleError::Corrupt("secret payload is not valid UTF-8".into()))
    }
}

impl fmt::Debug for ZeroizingBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ZeroizingBytes([REDACTED; {} bytes])", self.inner.len())
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        for b in &mut self.inner {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

// ============================================================================
// Versioned CredentialRef (`sky1:<32-hex-ns>:<family>:<64-hex-sha256>:<32-hex-gen>`)
// ============================================================================

/// Strictly validated versioned credential reference.
///
/// Wire syntax: `sky1:<32-hex-ns>:<family>:<64-hex-sha256>:<32-hex-gen>`
/// - `ns`: 32 lowercase ASCII hex characters identifying the vault store namespace.
/// - `family`: `^[a-z][a-z0-9_-]{0,31}$` (e.g. `mcp-auth`, `oauth-token`, `migration-backup`).
/// - `sha256`: 64 lowercase ASCII hex characters (`SHA-256(resource)`).
/// - `gen`: 32 lowercase ASCII hex characters (128-bit CSPRNG generation).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CredentialRef {
    raw: String,
    namespace: String,
    family: String,
    resource_hash: String,
    generation: String,
}

impl CredentialRef {
    /// Constructs and validates a versioned [`CredentialRef`] from components,
    /// hashing `resource` with FIPS 180-4 SHA-256.
    pub fn new(
        namespace: &str,
        family: &str,
        resource: &str,
        generation: &str,
    ) -> Result<Self, VaultLifecycleError> {
        if !is_lower_hex_exact(namespace, 32) {
            return Err(VaultLifecycleError::Corrupt(
                "namespace must be 32 lowercase hex characters".into(),
            ));
        }
        if !is_valid_family(family) {
            return Err(VaultLifecycleError::Corrupt(format!(
                "invalid credential family '{family}'"
            )));
        }
        if resource.is_empty() {
            return Err(VaultLifecycleError::Corrupt(
                "credential resource identifier cannot be empty".into(),
            ));
        }
        if !is_lower_hex_exact(generation, 32) {
            return Err(VaultLifecycleError::Corrupt(
                "generation must be 32 lowercase hex characters".into(),
            ));
        }
        let resource_hash = sha256_hex(resource.as_bytes());
        let raw = format!("sky1:{namespace}:{family}:{resource_hash}:{generation}");
        Ok(Self {
            raw,
            namespace: namespace.to_owned(),
            family: family.to_owned(),
            resource_hash,
            generation: generation.to_owned(),
        })
    }

    /// Parses and strictly validates `sky1:<ns>:<family>:<sha256>:<gen>`.
    pub fn parse(input: &str) -> Result<Self, VaultLifecycleError> {
        let mut parts = input.split(':');
        let prefix = parts.next();
        let namespace = parts.next();
        let family = parts.next();
        let resource_hash = parts.next();
        let generation = parts.next();
        let extra = parts.next();

        if prefix != Some("sky1") || extra.is_some() {
            return Err(VaultLifecycleError::Corrupt(
                "credential reference must match sky1:<ns>:<family>:<sha256>:<gen>".into(),
            ));
        }
        let (Some(namespace), Some(family), Some(resource_hash), Some(generation)) =
            (namespace, family, resource_hash, generation)
        else {
            return Err(VaultLifecycleError::Corrupt(
                "credential reference is missing required segments".into(),
            ));
        };

        if !is_lower_hex_exact(namespace, 32)
            || !is_valid_family(family)
            || !is_lower_hex_exact(resource_hash, 64)
            || !is_lower_hex_exact(generation, 32)
        {
            return Err(VaultLifecycleError::Corrupt(
                "credential reference segment failed format validation".into(),
            ));
        }

        Ok(Self {
            raw: input.to_owned(),
            namespace: namespace.to_owned(),
            family: family.to_owned(),
            resource_hash: resource_hash.to_owned(),
            generation: generation.to_owned(),
        })
    }

    /// Fast predicate checking whether `input` is a valid versioned [`CredentialRef`].
    pub fn is_valid(input: &str) -> bool {
        Self::parse(input).is_ok()
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn family(&self) -> &str {
        &self.family
    }

    pub fn resource_hash(&self) -> &str {
        &self.resource_hash
    }

    pub fn generation(&self) -> &str {
        &self.generation
    }
}

impl fmt::Display for CredentialRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl fmt::Debug for CredentialRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CredentialRef").field(&self.raw).finish()
    }
}

impl FromStr for CredentialRef {
    type Err = VaultLifecycleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for CredentialRef {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.raw)
    }
}

impl<'de> Deserialize<'de> for CredentialRef {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        CredentialRef::parse(&raw).map_err(serde::de::Error::custom)
    }
}

pub(crate) fn is_lower_hex_exact(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn is_valid_family(family: &str) -> bool {
    let bytes = family.as_bytes();
    if bytes.is_empty() || bytes.len() > 32 {
        return false;
    }
    if !bytes[0].is_ascii_lowercase() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

// ============================================================================
// SecretBackend Trait + DPAPI Backend + Injectable In-Memory Backend
// ============================================================================

/// Pluggable secret storage backend for [`VaultStore`].
pub trait SecretBackend: Send + Sync {
    /// Human-readable backend identifier stored in `credential-store.json`.
    fn backend_name(&self) -> &'static str;

    /// Persists `secret` under `reference`.
    fn create(&self, reference: &CredentialRef, secret: &[u8]) -> Result<(), VaultLifecycleError>;

    /// Reads the secret stored under `reference`.
    fn read(&self, reference: &CredentialRef) -> Result<ZeroizingBytes, VaultLifecycleError>;

    /// Permanently removes the secret stored under `reference`.
    fn delete(&self, reference: &CredentialRef) -> Result<(), VaultLifecycleError>;

    /// Runs a live RAII round-trip self-test (write, constant-time read verify, delete).
    fn probe(&self, namespace: &str) -> Result<(), VaultLifecycleError> {
        let probe_gen =
            random_hex(16).map_err(|e| VaultLifecycleError::BackendUnavailable(e.to_string()))?;
        let probe_ref =
            CredentialRef::new(namespace, "probe", "skystrike-vault-probe", &probe_gen)?;
        let probe_secret =
            random_hex(24).map_err(|e| VaultLifecycleError::BackendUnavailable(e.to_string()))?;

        struct ProbeCleanup<'a, B: SecretBackend + ?Sized> {
            backend: &'a B,
            reference: CredentialRef,
            armed: bool,
        }
        impl<B: SecretBackend + ?Sized> Drop for ProbeCleanup<'_, B> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self.backend.delete(&self.reference);
                }
            }
        }

        self.create(&probe_ref, probe_secret.as_bytes())?;
        let mut cleanup = ProbeCleanup {
            backend: self,
            reference: probe_ref.clone(),
            armed: true,
        };
        let actual = self.read(&probe_ref)?;
        if !constant_time_eq(actual.as_bytes(), probe_secret.as_bytes()) {
            return Err(VaultLifecycleError::Corrupt(
                "vault probe read-after-write mismatch".into(),
            ));
        }
        cleanup.armed = false;
        self.delete(&probe_ref)
    }
}

/// Native Windows DPAPI credential backend:
/// - Secrets `<= 2560` bytes are stored directly in Windows Credential Manager
///   under `SkyStrike/v1/{reference}`.
/// - Secrets `> 2560` bytes (such as full OAuth 2.1 token bundles) are sealed
///   with `CryptProtectData` (`CRYPTPROTECT_UI_FORBIDDEN`) and stored atomically
///   in `<overflow_dir>/<sha256(reference)>.dpapi`.
#[derive(Debug, Clone)]
#[cfg_attr(not(windows), allow(dead_code))]
pub struct DpapiVaultBackend {
    overflow_dir: PathBuf,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl DpapiVaultBackend {
    pub fn new(overflow_dir: impl Into<PathBuf>) -> Self {
        Self {
            overflow_dir: overflow_dir.into(),
        }
    }

    fn cred_target(reference: &CredentialRef) -> String {
        format!("SkyStrike/v1/{}", reference.as_str())
    }

    fn overflow_path(&self, reference: &CredentialRef) -> PathBuf {
        let digest = sha256_hex(reference.as_str().as_bytes());
        self.overflow_dir.join(format!("{digest}.dpapi"))
    }
}

#[cfg(windows)]
mod win_dpapi {
    use super::*;
    use std::ffi::c_void;
    use windows::Win32::Foundation::ERROR_NOT_FOUND;
    use windows::Win32::Security::Credentials::{
        CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree,
        CredReadW, CredWriteW,
    };
    use windows::core::{PCWSTR, PWSTR};

    const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x1;

    #[repr(C)]
    struct CryptDataBlob {
        cb_data: u32,
        pb_data: *mut u8,
    }

    #[link(name = "crypt32")]
    unsafe extern "system" {
        fn CryptProtectData(
            p_data_in: *const CryptDataBlob,
            sz_data_descr: *const u16,
            p_optional_entropy: *const CryptDataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *mut c_void,
            dw_flags: u32,
            p_data_out: *mut CryptDataBlob,
        ) -> i32;

        fn CryptUnprotectData(
            p_data_in: *const CryptDataBlob,
            ppsz_data_descr: *mut *mut u16,
            p_optional_entropy: *const CryptDataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *mut c_void,
            dw_flags: u32,
            p_data_out: *mut CryptDataBlob,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    pub(super) fn protect_blob(
        plaintext: &[u8],
        entropy: &[u8],
    ) -> Result<Vec<u8>, VaultLifecycleError> {
        let len = u32::try_from(plaintext.len())
            .map_err(|_| VaultLifecycleError::Corrupt("secret exceeds DPAPI u32 size".into()))?;
        let entropy_len = u32::try_from(entropy.len())
            .map_err(|_| VaultLifecycleError::Corrupt("entropy exceeds u32 size".into()))?;

        let data_in = CryptDataBlob {
            cb_data: len,
            pb_data: plaintext.as_ptr().cast_mut(),
        };
        let entropy_blob = CryptDataBlob {
            cb_data: entropy_len,
            pb_data: entropy.as_ptr().cast_mut(),
        };
        let mut data_out = CryptDataBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };

        let ok = unsafe {
            CryptProtectData(
                &data_in,
                std::ptr::null(),
                &entropy_blob,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut data_out,
            )
        };
        if ok == 0 || data_out.pb_data.is_null() {
            return Err(VaultLifecycleError::BackendUnavailable(
                "DPAPI CryptProtectData failed".into(),
            ));
        }
        let sealed = unsafe {
            let slice = std::slice::from_raw_parts(data_out.pb_data, data_out.cb_data as usize);
            let out = slice.to_vec();
            let _ = LocalFree(data_out.pb_data.cast());
            out
        };
        Ok(sealed)
    }

    pub(super) fn unprotect_blob(
        ciphertext: &[u8],
        entropy: &[u8],
    ) -> Result<ZeroizingBytes, VaultLifecycleError> {
        let len = u32::try_from(ciphertext.len()).map_err(|_| {
            VaultLifecycleError::Corrupt("ciphertext exceeds DPAPI u32 size".into())
        })?;
        let entropy_len = u32::try_from(entropy.len())
            .map_err(|_| VaultLifecycleError::Corrupt("entropy exceeds u32 size".into()))?;

        let data_in = CryptDataBlob {
            cb_data: len,
            pb_data: ciphertext.as_ptr().cast_mut(),
        };
        let entropy_blob = CryptDataBlob {
            cb_data: entropy_len,
            pb_data: entropy.as_ptr().cast_mut(),
        };
        let mut data_out = CryptDataBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };

        let ok = unsafe {
            CryptUnprotectData(
                &data_in,
                std::ptr::null_mut(),
                &entropy_blob,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut data_out,
            )
        };
        if ok == 0 || data_out.pb_data.is_null() {
            return Err(VaultLifecycleError::Corrupt(
                "DPAPI CryptUnprotectData failed".into(),
            ));
        }
        let plain = unsafe {
            let slice = std::slice::from_raw_parts(data_out.pb_data, data_out.cb_data as usize);
            let out = slice.to_vec();
            for i in 0..data_out.cb_data as usize {
                std::ptr::write_volatile(data_out.pb_data.add(i), 0);
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            let _ = LocalFree(data_out.pb_data.cast());
            out
        };
        Ok(ZeroizingBytes::new(plain))
    }

    pub(super) fn cred_write(
        target: &str,
        user: &str,
        secret: &[u8],
    ) -> Result<(), VaultLifecycleError> {
        let mut target_wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut user_wide: Vec<u16> = user.encode_utf16().chain(std::iter::once(0)).collect();
        let mut blob = secret.to_vec();

        let cred = CREDENTIALW {
            Flags: Default::default(),
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(target_wide.as_mut_ptr()),
            Comment: PWSTR::null(),
            LastWritten: Default::default(),
            CredentialBlobSize: blob.len() as u32,
            CredentialBlob: blob.as_mut_ptr(),
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount: 0,
            Attributes: std::ptr::null_mut(),
            TargetAlias: PWSTR::null(),
            UserName: PWSTR(user_wide.as_mut_ptr()),
        };

        let res = unsafe { CredWriteW(&cred, 0) };
        for b in &mut blob {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        res.map_err(|_| VaultLifecycleError::BackendUnavailable("CredWriteW failed".into()))
    }

    pub(super) fn cred_read(target: &str) -> Result<ZeroizingBytes, VaultLifecycleError> {
        struct CredGuard(*mut CREDENTIALW);
        impl Drop for CredGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe {
                        let cred = &*self.0;
                        if !cred.CredentialBlob.is_null() && cred.CredentialBlobSize > 0 {
                            for i in 0..cred.CredentialBlobSize as usize {
                                std::ptr::write_volatile(cred.CredentialBlob.add(i), 0);
                            }
                            std::sync::atomic::compiler_fence(Ordering::SeqCst);
                        }
                        CredFree(self.0.cast());
                    }
                }
            }
        }

        let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut raw_ptr: *mut CREDENTIALW = std::ptr::null_mut();
        unsafe {
            if let Err(err) =
                CredReadW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None, &mut raw_ptr)
            {
                if err.code() == ERROR_NOT_FOUND.to_hresult() {
                    return Err(VaultLifecycleError::Missing(target.to_owned()));
                }
                return Err(VaultLifecycleError::BackendUnavailable(
                    "CredReadW failed".into(),
                ));
            }
        }
        let _guard = CredGuard(raw_ptr);
        let cred = unsafe { &*raw_ptr };
        if cred.CredentialBlob.is_null() || cred.CredentialBlobSize == 0 {
            return Ok(ZeroizingBytes::new(Vec::new()));
        }
        let slice = unsafe {
            std::slice::from_raw_parts(cred.CredentialBlob, cred.CredentialBlobSize as usize)
        };
        Ok(ZeroizingBytes::new(slice.to_vec()))
    }

    pub(super) fn cred_delete(target: &str) -> Result<(), VaultLifecycleError> {
        let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            match CredDeleteW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None) {
                Ok(()) => Ok(()),
                Err(err) if err.code() == ERROR_NOT_FOUND.to_hresult() => {
                    Err(VaultLifecycleError::Missing(target.to_owned()))
                }
                Err(_) => Err(VaultLifecycleError::BackendUnavailable(
                    "CredDeleteW failed".into(),
                )),
            }
        }
    }
}

impl SecretBackend for DpapiVaultBackend {
    fn backend_name(&self) -> &'static str {
        "windows-dpapi"
    }

    fn create(&self, reference: &CredentialRef, secret: &[u8]) -> Result<(), VaultLifecycleError> {
        if secret.is_empty() || secret.len() > MAX_VAULT_SECRET_BYTES {
            return Err(VaultLifecycleError::Corrupt(
                "secret size out of bounds".into(),
            ));
        }
        #[cfg(windows)]
        {
            if secret.len() <= WIN_CRED_MAX_BYTES {
                win_dpapi::cred_write(&Self::cred_target(reference), reference.family(), secret)
            } else {
                let sealed = win_dpapi::protect_blob(secret, reference.as_str().as_bytes())?;
                let path = self.overflow_path(reference);
                atomic_write_private(&path, &sealed)
                    .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (reference, secret);
            Err(VaultLifecycleError::Unsupported(
                "Windows DPAPI vault requires Windows".into(),
            ))
        }
    }

    fn read(&self, reference: &CredentialRef) -> Result<ZeroizingBytes, VaultLifecycleError> {
        #[cfg(windows)]
        {
            let overflow = self.overflow_path(reference);
            reject_symlink(&overflow)
                .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
            if overflow.exists() {
                let sealed = fs::read(&overflow).map_err(|e| {
                    VaultLifecycleError::BackendUnavailable(format!(
                        "read DPAPI overflow blob: {e}"
                    ))
                })?;
                return win_dpapi::unprotect_blob(&sealed, reference.as_str().as_bytes());
            }
            win_dpapi::cred_read(&Self::cred_target(reference))
        }
        #[cfg(not(windows))]
        {
            let _ = reference;
            Err(VaultLifecycleError::Unsupported(
                "Windows DPAPI vault requires Windows".into(),
            ))
        }
    }

    fn delete(&self, reference: &CredentialRef) -> Result<(), VaultLifecycleError> {
        #[cfg(windows)]
        {
            let overflow = self.overflow_path(reference);
            reject_symlink(&overflow)
                .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
            if overflow.exists() {
                fs::remove_file(&overflow).map_err(|e| {
                    VaultLifecycleError::BackendUnavailable(format!(
                        "remove DPAPI overflow blob: {e}"
                    ))
                })?;
                return Ok(());
            }
            win_dpapi::cred_delete(&Self::cred_target(reference))
        }
        #[cfg(not(windows))]
        {
            let _ = reference;
            Err(VaultLifecycleError::Unsupported(
                "Windows DPAPI vault requires Windows".into(),
            ))
        }
    }
}

/// Thread-safe in-memory [`SecretBackend`] with optional fault injection for
/// deterministic testing of write-ahead staging, read-after-write verification,
/// and crash recovery.
#[derive(Debug, Default)]
pub struct InMemorySecretBackend {
    state: Mutex<InMemoryBackendState>,
}

#[derive(Debug, Default)]
struct InMemoryBackendState {
    entries: BTreeMap<String, Vec<u8>>,
    fail_next_create: bool,
    corrupt_next_read: bool,
    fail_next_delete: bool,
}

impl InMemorySecretBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_fail_next_create(&self, fail: bool) {
        self.state.lock().unwrap().fail_next_create = fail;
    }

    pub fn set_corrupt_next_read(&self, corrupt: bool) {
        self.state.lock().unwrap().corrupt_next_read = corrupt;
    }

    pub fn set_fail_next_delete(&self, fail: bool) {
        self.state.lock().unwrap().fail_next_delete = fail;
    }

    pub fn count(&self) -> usize {
        self.state.lock().unwrap().entries.len()
    }

    pub fn contains(&self, reference: &CredentialRef) -> bool {
        self.state
            .lock()
            .unwrap()
            .entries
            .contains_key(reference.as_str())
    }
}

impl SecretBackend for InMemorySecretBackend {
    fn backend_name(&self) -> &'static str {
        "in-memory"
    }

    fn create(&self, reference: &CredentialRef, secret: &[u8]) -> Result<(), VaultLifecycleError> {
        let mut guard = self.state.lock().unwrap();
        if guard.fail_next_create {
            guard.fail_next_create = false;
            return Err(VaultLifecycleError::BackendUnavailable(
                "injected create failure".into(),
            ));
        }
        guard
            .entries
            .insert(reference.as_str().to_owned(), secret.to_vec());
        Ok(())
    }

    fn read(&self, reference: &CredentialRef) -> Result<ZeroizingBytes, VaultLifecycleError> {
        let mut guard = self.state.lock().unwrap();
        let Some(bytes) = guard.entries.get(reference.as_str()).cloned() else {
            return Err(VaultLifecycleError::Missing(reference.as_str().to_owned()));
        };
        if guard.corrupt_next_read {
            guard.corrupt_next_read = false;
            let mut tampered = bytes;
            if let Some(first) = tampered.first_mut() {
                *first ^= 0xff;
            }
            return Ok(ZeroizingBytes::new(tampered));
        }
        Ok(ZeroizingBytes::new(bytes))
    }

    fn delete(&self, reference: &CredentialRef) -> Result<(), VaultLifecycleError> {
        let mut guard = self.state.lock().unwrap();
        if guard.fail_next_delete {
            guard.fail_next_delete = false;
            return Err(VaultLifecycleError::BackendUnavailable(
                "injected delete failure".into(),
            ));
        }
        if let Some(mut old) = guard.entries.remove(reference.as_str()) {
            for b in &mut old {
                unsafe { std::ptr::write_volatile(b, 0) };
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            Ok(())
        } else {
            Err(VaultLifecycleError::Missing(reference.as_str().to_owned()))
        }
    }
}

// ============================================================================
// Write-Ahead GenerationJournal (`Staging -> Verified -> Deleted`)
// ============================================================================

/// Durable lifecycle state of a secret generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationState {
    /// Intent recorded on disk prior to backend write (or read-after-write did not complete).
    Staging,
    /// Backend write succeeded and constant-time read-after-write matched.
    Verified,
    /// Secret removed from backend after consumer guard verification.
    Deleted,
}

/// One persisted generation journal record (contains references only — zero secret bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub reference: CredentialRef,
    pub state: GenerationState,
    pub updated_at_epoch_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_hint: Option<String>,
}

/// Crash-safe write-ahead journal stored under `<root>/credential-generations/`.
#[derive(Debug, Clone)]
pub struct GenerationJournal {
    dir: PathBuf,
}

impl GenerationJournal {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            dir: root.as_ref().join("credential-generations"),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn record_path(&self, reference: &CredentialRef) -> PathBuf {
        let digest = sha256_hex(reference.as_str().as_bytes());
        self.dir.join(format!("{digest}.json"))
    }

    /// Atomically persists (with fsync) a generation state transition.
    pub fn record(
        &self,
        reference: &CredentialRef,
        state: GenerationState,
        resource_hint: Option<&str>,
    ) -> Result<GenerationRecord, VaultLifecycleError> {
        // Enforce monotonic transitions: Deleted cannot return to Staging/Verified.
        if let Some(existing) = self.get(reference)?
            && existing.state == GenerationState::Deleted
            && state != GenerationState::Deleted
        {
            return Err(VaultLifecycleError::Conflict(format!(
                "cannot transition deleted generation '{}' back to {:?}",
                reference, state
            )));
        }
        let rec = GenerationRecord {
            reference: reference.clone(),
            state,
            updated_at_epoch_ms: now_epoch_ms(),
            resource_hint: resource_hint.map(str::to_owned),
        };
        let bytes = serde_json::to_vec_pretty(&rec)
            .map_err(|e| VaultLifecycleError::Corrupt(format!("encode generation record: {e}")))?;
        let path = self.record_path(reference);
        atomic_write_private(&path, &bytes)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        Ok(rec)
    }

    /// Loads a single generation record by [`CredentialRef`].
    pub fn get(
        &self,
        reference: &CredentialRef,
    ) -> Result<Option<GenerationRecord>, VaultLifecycleError> {
        let path = self.record_path(reference);
        reject_symlink(&path).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        match fs::read(&path) {
            Ok(raw) => {
                let rec: GenerationRecord = serde_json::from_slice(&raw)
                    .map_err(|e| VaultLifecycleError::Corrupt(format!("decode generation: {e}")))?;
                if &rec.reference != reference {
                    return Err(VaultLifecycleError::Corrupt(
                        "generation record reference mismatch".into(),
                    ));
                }
                Ok(Some(rec))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(VaultLifecycleError::BackendUnavailable(format!(
                "read generation record: {err}"
            ))),
        }
    }

    /// Lists all generation records in deterministic sorted order.
    pub fn list(&self) -> Result<Vec<GenerationRecord>, VaultLifecycleError> {
        reject_symlink(&self.dir)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        let entries = match fs::read_dir(&self.dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(VaultLifecycleError::BackendUnavailable(format!(
                    "read generations dir: {err}"
                )));
            }
        };
        let mut records = Vec::new();
        for item in entries {
            let entry = item.map_err(|e| {
                VaultLifecycleError::BackendUnavailable(format!("iterate generations dir: {e}"))
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            reject_symlink(&path)
                .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
            let raw = fs::read(&path).map_err(|e| {
                VaultLifecycleError::BackendUnavailable(format!("read generation file: {e}"))
            })?;
            let rec: GenerationRecord = serde_json::from_slice(&raw).map_err(|e| {
                VaultLifecycleError::Corrupt(format!("corrupt generation JSON: {e}"))
            })?;
            records.push(rec);
        }
        records.sort_by(|a, b| a.reference.cmp(&b.reference));
        Ok(records)
    }

    /// Lists all generation records currently in `state`.
    pub fn list_by_state(
        &self,
        state: GenerationState,
    ) -> Result<Vec<GenerationRecord>, VaultLifecycleError> {
        Ok(self
            .list()?
            .into_iter()
            .filter(|r| r.state == state)
            .collect())
    }
}

// ============================================================================
// VaultStore Configuration & Lifecycle Coordinator
// ============================================================================

/// Persisted vault store metadata (`<root>/credential-store.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultStoreConfig {
    pub version: u32,
    pub backend: String,
    pub namespace: String,
}

/// High-level versioned credential store coordinating [`SecretBackend`] and
/// [`GenerationJournal`] with namespace isolation and read-after-write verification.
pub struct VaultStore<B: SecretBackend> {
    root: PathBuf,
    config: VaultStoreConfig,
    journal: GenerationJournal,
    backend: B,
}

impl<B: SecretBackend> VaultStore<B> {
    /// Initializes a new store or loads an existing `<root>/credential-store.json`.
    ///
    /// Fails closed on backend mismatch, corrupt metadata, or symlink paths.
    pub fn open_or_init(root: impl AsRef<Path>, backend: B) -> Result<Self, VaultLifecycleError> {
        let root = root.as_ref().to_path_buf();
        reject_symlink(&root).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        fs::create_dir_all(&root).map_err(|e| {
            VaultLifecycleError::BackendUnavailable(format!("create vault root: {e}"))
        })?;
        reject_symlink(&root).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;

        let cfg_path = root.join("credential-store.json");
        reject_symlink(&cfg_path)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;

        let config = match fs::read(&cfg_path) {
            Ok(raw) => {
                let loaded: VaultStoreConfig = serde_json::from_slice(&raw).map_err(|e| {
                    VaultLifecycleError::Corrupt(format!("decode credential-store.json: {e}"))
                })?;
                if loaded.version != 1 || !is_lower_hex_exact(&loaded.namespace, 32) {
                    return Err(VaultLifecycleError::Corrupt(
                        "invalid version or namespace in credential-store.json".into(),
                    ));
                }
                if loaded.backend != backend.backend_name() {
                    return Err(VaultLifecycleError::Conflict(format!(
                        "configured backend '{}' does not match requested '{}'",
                        loaded.backend,
                        backend.backend_name()
                    )));
                }
                loaded
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let namespace = random_hex(16)
                    .map_err(|e| VaultLifecycleError::BackendUnavailable(e.to_string()))?;
                let fresh = VaultStoreConfig {
                    version: 1,
                    backend: backend.backend_name().to_owned(),
                    namespace,
                };
                let mut bytes = serde_json::to_vec_pretty(&fresh).map_err(|e| {
                    VaultLifecycleError::Corrupt(format!("encode credential-store.json: {e}"))
                })?;
                bytes.push(b'\n');
                atomic_write_private(&cfg_path, &bytes)
                    .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
                fresh
            }
            Err(err) => {
                return Err(VaultLifecycleError::BackendUnavailable(format!(
                    "read credential-store.json: {err}"
                )));
            }
        };

        let journal = GenerationJournal::new(&root);
        Ok(Self {
            root,
            config,
            journal,
            backend,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config(&self) -> &VaultStoreConfig {
        &self.config
    }

    pub fn namespace(&self) -> &str {
        &self.config.namespace
    }

    pub fn journal(&self) -> &GenerationJournal {
        &self.journal
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Runs the backend RAII self-test probe within this store's namespace.
    pub fn probe(&self) -> Result<(), VaultLifecycleError> {
        self.backend.probe(&self.config.namespace)
    }

    /// Stores a new secret generation using write-ahead staging and mandatory
    /// constant-time read-after-write verification:
    /// `Staging` (disk fsync) -> `backend.create()` -> `backend.read()` + `ct_eq` -> `Verified` (disk fsync).
    pub fn put(
        &self,
        family: &str,
        resource: &str,
        secret: &[u8],
    ) -> Result<CredentialRef, VaultLifecycleError> {
        if secret.is_empty() || secret.len() > MAX_VAULT_SECRET_BYTES {
            return Err(VaultLifecycleError::Corrupt(format!(
                "secret must be 1..={MAX_VAULT_SECRET_BYTES} bytes"
            )));
        }
        let generation =
            random_hex(16).map_err(|e| VaultLifecycleError::BackendUnavailable(e.to_string()))?;
        let reference = CredentialRef::new(&self.config.namespace, family, resource, &generation)?;

        // Write-ahead intent: record Staging BEFORE mutating backend so lost ACKs remain recoverable.
        self.journal
            .record(&reference, GenerationState::Staging, Some(resource))?;

        self.backend.create(&reference, secret)?;

        // Mandatory read-after-write check. Never destroy a staged generation on failure.
        let read_back = self.backend.read(&reference)?;
        if !constant_time_eq(read_back.as_bytes(), secret) {
            return Err(VaultLifecycleError::Corrupt(
                "backend read-after-write verification mismatch; generation left in staging".into(),
            ));
        }

        self.journal
            .record(&reference, GenerationState::Verified, Some(resource))?;
        Ok(reference)
    }

    /// Reads a secret by [`CredentialRef`], enforcing namespace binding and bounds.
    pub fn read(&self, reference: &CredentialRef) -> Result<ZeroizingBytes, VaultLifecycleError> {
        self.ensure_namespace(reference)?;
        let value = self.backend.read(reference)?;
        if value.is_empty() || value.len() > MAX_VAULT_SECRET_BYTES {
            return Err(VaultLifecycleError::Corrupt(
                "stored secret payload failed size bounds check".into(),
            ));
        }
        Ok(value)
    }

    /// Deletes a secret ONLY after verifying via `consumers` that no active
    /// configuration file or runtime consumer still references it.
    pub fn delete_guarded(
        &self,
        reference: &CredentialRef,
        consumers: &CredentialConsumerIndex,
    ) -> Result<(), VaultLifecycleError> {
        self.ensure_namespace(reference)?;
        consumers.assert_deletable(&self.root, reference)?;
        self.backend.delete(reference)?;
        self.journal
            .record(reference, GenerationState::Deleted, None)?;
        Ok(())
    }

    fn ensure_namespace(&self, reference: &CredentialRef) -> Result<(), VaultLifecycleError> {
        if !constant_time_eq(
            reference.namespace().as_bytes(),
            self.config.namespace.as_bytes(),
        ) {
            return Err(VaultLifecycleError::AccessDenied(format!(
                "credential namespace '{}' does not belong to vault namespace '{}'",
                reference.namespace(),
                self.config.namespace
            )));
        }
        Ok(())
    }
}

// ============================================================================
// CredentialConsumerIndex (Delete Guard)
// ============================================================================

/// Delete guard tracking active consumers of [`CredentialRef`] values across
/// both on-disk application configuration trees and live in-memory registrations.
///
/// Recovery journals (`credential-generations/`, `credential-migrations/`) are
/// intentionally excluded because they are audit/recovery records, not active consumers.
#[derive(Debug, Default)]
pub struct CredentialConsumerIndex {
    extra_roots: Vec<PathBuf>,
    live_consumers: BTreeMap<String, BTreeSet<String>>,
}

impl CredentialConsumerIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an additional directory or file path to scan during delete checks.
    pub fn add_scan_root(&mut self, path: impl Into<PathBuf>) {
        self.extra_roots.push(path.into());
    }

    /// Registers an in-memory runtime consumer (e.g. an active MCP server session)
    /// holding `reference`.
    pub fn register_consumer(&mut self, reference: &CredentialRef, consumer_id: impl Into<String>) {
        self.live_consumers
            .entry(reference.as_str().to_owned())
            .or_default()
            .insert(consumer_id.into());
    }

    /// Unregisters a runtime consumer when it stops using `reference`.
    pub fn unregister_consumer(&mut self, reference: &CredentialRef, consumer_id: &str) {
        if let Some(set) = self.live_consumers.get_mut(reference.as_str()) {
            set.remove(consumer_id);
            if set.is_empty() {
                self.live_consumers.remove(reference.as_str());
            }
        }
    }

    /// Finds all active consumers (live registrations + on-disk config files)
    /// currently referencing `reference`.
    pub fn find_consumers(
        &self,
        vault_root: &Path,
        reference: &CredentialRef,
    ) -> Result<Vec<String>, VaultLifecycleError> {
        let mut found = BTreeSet::new();
        if let Some(live) = self.live_consumers.get(reference.as_str()) {
            for c in live {
                found.insert(format!("live:{c}"));
            }
        }

        let needle = reference.as_str().as_bytes();
        let mut roots = vec![vault_root.to_path_buf()];
        roots.extend(self.extra_roots.iter().cloned());

        for root in roots {
            if !root.exists() {
                continue;
            }
            scan_consumers_recursive(&root, needle, &mut found)?;
        }

        Ok(found.into_iter().collect())
    }

    /// Fails closed with [`VaultLifecycleError::ConsumerStillActive`] if any
    /// consumer still references `reference`.
    pub fn assert_deletable(
        &self,
        vault_root: &Path,
        reference: &CredentialRef,
    ) -> Result<(), VaultLifecycleError> {
        let active = self.find_consumers(vault_root, reference)?;
        if !active.is_empty() {
            return Err(VaultLifecycleError::ConsumerStillActive {
                reference: reference.as_str().to_owned(),
                consumers: active,
            });
        }
        Ok(())
    }
}

fn is_ignored_journal_dir(name: &str) -> bool {
    matches!(
        name,
        "credential-generations" | "credential-migrations" | "dpapi-overflow"
    )
}

fn is_consumer_candidate_file(name: &str) -> bool {
    if name == "credential-store.json" || name.contains("credential-migration") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".json")
        || lower.ends_with(".toml")
        || lower.ends_with(".yaml")
        || lower.ends_with(".yml")
        || lower == "key"
        || lower.ends_with(".credential-ref")
        || lower == "api-key-ref"
}

fn scan_consumers_recursive(
    path: &Path,
    needle: &[u8],
    found: &mut BTreeSet<String>,
) -> Result<(), VaultLifecycleError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(VaultLifecycleError::AccessDenied(format!(
                "inspect '{}': {err}",
                path.display()
            )));
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Ok(());
    }
    if meta.is_dir() {
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && is_ignored_journal_dir(name)
        {
            return Ok(());
        }
        let entries = fs::read_dir(path).map_err(|e| {
            VaultLifecycleError::AccessDenied(format!("read dir '{}': {e}", path.display()))
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| {
                VaultLifecycleError::AccessDenied(format!("iterate dir '{}': {e}", path.display()))
            })?;
            scan_consumers_recursive(&entry.path(), needle, found)?;
        }
        return Ok(());
    }
    if !meta.is_file() || meta.len() > MAX_VAULT_SECRET_BYTES as u64 {
        return Ok(());
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(());
    };
    if !is_consumer_candidate_file(name) {
        return Ok(());
    }
    let bytes = fs::read(path).map_err(|e| {
        VaultLifecycleError::AccessDenied(format!("read candidate '{}': {e}", path.display()))
    })?;
    if bytes.windows(needle.len()).any(|w| w == needle) {
        found.insert(path.display().to_string());
    }
    Ok(())
}

// ============================================================================
// SecretAuditor & CAS SecretMigrator
// ============================================================================

/// Audit classification for a single configuration or key file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditFindingKind {
    Absent,
    NoSavedLiteralsDetected,
    ReferencesDetected,
    MigrationRequired,
    UnsafeLink,
    Corrupt,
    InspectionDenied,
}

/// Location of a detected sensitive field (never holds raw secret values).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditFieldHit {
    pub json_pointer: String,
    pub key: String,
    pub is_reference: bool,
}

/// Audit report for one inspected file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditReport {
    pub path: PathBuf,
    pub status: AuditFindingKind,
    pub inline_literals: Vec<AuditFieldHit>,
    pub references: Vec<String>,
}

/// Read-only auditor scanning JSON configuration documents and raw key files
/// for inline secret literals versus versioned [`CredentialRef`] pointers.
#[derive(Debug, Default)]
pub struct SecretAuditor;

impl SecretAuditor {
    pub fn audit_file(path: &Path) -> AuditReport {
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return AuditReport {
                    path: path.to_path_buf(),
                    status: AuditFindingKind::Absent,
                    inline_literals: Vec::new(),
                    references: Vec::new(),
                };
            }
            Err(_) => {
                return AuditReport {
                    path: path.to_path_buf(),
                    status: AuditFindingKind::InspectionDenied,
                    inline_literals: Vec::new(),
                    references: Vec::new(),
                };
            }
        };

        if is_symlink_or_reparse(&meta) {
            return AuditReport {
                path: path.to_path_buf(),
                status: AuditFindingKind::UnsafeLink,
                inline_literals: Vec::new(),
                references: Vec::new(),
            };
        }

        let Ok(raw) = fs::read(path) else {
            return AuditReport {
                path: path.to_path_buf(),
                status: AuditFindingKind::InspectionDenied,
                inline_literals: Vec::new(),
                references: Vec::new(),
            };
        };

        if let Ok(text) = std::str::from_utf8(&raw)
            && let Some(rest) = text.strip_prefix(KEY_REFERENCE_PREFIX)
        {
            let candidate = rest.trim();
            if CredentialRef::is_valid(candidate) {
                return AuditReport {
                    path: path.to_path_buf(),
                    status: AuditFindingKind::ReferencesDetected,
                    inline_literals: Vec::new(),
                    references: vec![candidate.to_owned()],
                };
            }
            return AuditReport {
                path: path.to_path_buf(),
                status: AuditFindingKind::Corrupt,
                inline_literals: Vec::new(),
                references: Vec::new(),
            };
        }

        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name == "api-key" || name == "key" || name.ends_with(".key") || name == "signing.pem" {
            return AuditReport {
                path: path.to_path_buf(),
                status: AuditFindingKind::MigrationRequired,
                inline_literals: vec![AuditFieldHit {
                    json_pointer: "/".into(),
                    key: name,
                    is_reference: false,
                }],
                references: Vec::new(),
            };
        }

        let Ok(doc) = serde_json::from_slice::<Value>(&raw) else {
            return AuditReport {
                path: path.to_path_buf(),
                status: AuditFindingKind::Corrupt,
                inline_literals: Vec::new(),
                references: Vec::new(),
            };
        };

        let mut inline_literals = Vec::new();
        let mut references = Vec::new();
        audit_json_value(&doc, "", &mut inline_literals, &mut references);

        let status = if !inline_literals.is_empty() {
            AuditFindingKind::MigrationRequired
        } else if !references.is_empty() {
            AuditFindingKind::ReferencesDetected
        } else {
            AuditFindingKind::NoSavedLiteralsDetected
        };

        AuditReport {
            path: path.to_path_buf(),
            status,
            inline_literals,
            references,
        }
    }
}

fn is_sensitive_field(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_FIELD_NAMES.iter().any(|&k| k == lower)
}

fn audit_json_value(
    node: &Value,
    pointer: &str,
    literals: &mut Vec<AuditFieldHit>,
    references: &mut Vec<String>,
) {
    match node {
        Value::Object(map) => {
            for (k, v) in map {
                let child_ptr = format!("{pointer}/{k}");
                if let Some(s) = v.as_str() {
                    if CredentialRef::is_valid(s) {
                        references.push(s.to_owned());
                    } else if !s.is_empty() && is_sensitive_field(k) {
                        literals.push(AuditFieldHit {
                            json_pointer: child_ptr.clone(),
                            key: k.clone(),
                            is_reference: false,
                        });
                    }
                } else {
                    audit_json_value(v, &child_ptr, literals, references);
                }
            }
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                audit_json_value(item, &format!("{pointer}/{idx}"), literals, references);
            }
        }
        _ => {}
    }
}

/// Persisted state of a CAS secret migration transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationState {
    DestinationVerified,
    ReferenceCommitted,
}

/// Journal entry stored in `<vault_root>/credential-migrations/<sha256(path)>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationJournalRecord {
    pub source_path: String,
    pub original_sha256: String,
    pub state: MigrationState,
    pub backup_ref: CredentialRef,
    pub migrated_refs: Vec<CredentialRef>,
    pub updated_at_epoch_ms: u64,
}

/// Outcome returned by [`SecretMigrator::migrate_json_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationReport {
    pub changed: bool,
    pub backup_ref: Option<CredentialRef>,
    pub migrated_refs: Vec<CredentialRef>,
}

/// Compare-And-Swap inline secret migrator.
///
/// Replaces inline sensitive fields (e.g. `authorization`, `api_key`, `auth_token`,
/// `password`) inside a JSON config file with `<field>_ref: sky1:...` entries stored
/// in [`VaultStore`], creating an encrypted backup first and verifying the source
/// file SHA-256 hasn't changed concurrently before atomically committing.
pub struct SecretMigrator;

impl SecretMigrator {
    /// Migrates all inline sensitive fields inside JSON file `path` into `vault`.
    ///
    /// If `before_commit_hook` is supplied (used for deterministic CAS concurrency
    /// testing), it runs right before the compare-and-swap re-read.
    pub fn migrate_json_file<B: SecretBackend>(
        vault: &VaultStore<B>,
        path: &Path,
        family: &str,
    ) -> Result<MigrationReport, VaultLifecycleError> {
        Self::migrate_json_file_with_hook(vault, path, family, || {})
    }

    pub fn migrate_json_file_with_hook<B: SecretBackend, F: FnOnce()>(
        vault: &VaultStore<B>,
        path: &Path,
        family: &str,
        before_commit_hook: F,
    ) -> Result<MigrationReport, VaultLifecycleError> {
        reject_symlink(path).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        let original = match fs::read(path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(MigrationReport {
                    changed: false,
                    backup_ref: None,
                    migrated_refs: Vec::new(),
                });
            }
            Err(err) => {
                return Err(VaultLifecycleError::AccessDenied(format!(
                    "read migration target '{}': {err}",
                    path.display()
                )));
            }
        };

        let original_sha256 = sha256_hex(&original);
        let mut doc: Value = serde_json::from_slice(&original).map_err(|e| {
            VaultLifecycleError::Corrupt(format!("parse JSON '{}': {e}", path.display()))
        })?;

        let mut migrated_refs = Vec::new();
        let changed = migrate_json_node(vault, &mut doc, family, "", &mut migrated_refs)?;
        if !changed {
            return Ok(MigrationReport {
                changed: false,
                backup_ref: None,
                migrated_refs: Vec::new(),
            });
        }

        let source_path = path.display().to_string();
        let backup_ref = vault.put("migration-backup", &source_path, &original)?;

        let journal_dir = vault.root().join("credential-migrations");
        let journal_path = journal_dir.join(format!("{}.json", sha256_hex(source_path.as_bytes())));

        let mut record = MigrationJournalRecord {
            source_path: source_path.clone(),
            original_sha256: original_sha256.clone(),
            state: MigrationState::DestinationVerified,
            backup_ref: backup_ref.clone(),
            migrated_refs: migrated_refs.clone(),
            updated_at_epoch_ms: now_epoch_ms(),
        };
        let journal_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| VaultLifecycleError::Corrupt(format!("encode migration journal: {e}")))?;
        atomic_write_private(&journal_path, &journal_bytes)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;

        let mut updated_bytes = serde_json::to_vec_pretty(&doc)
            .map_err(|e| VaultLifecycleError::Corrupt(format!("encode migrated JSON: {e}")))?;
        updated_bytes.push(b'\n');

        // Optional hook for testing concurrent external edits between stage and commit.
        before_commit_hook();

        // CAS verification: re-read source file and verify constant-time SHA-256 match.
        reject_symlink(path).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        let current = fs::read(path).map_err(|e| {
            VaultLifecycleError::Conflict(format!("re-read '{}' during CAS: {e}", path.display()))
        })?;
        let current_sha256 = sha256_hex(&current);
        if !constant_time_eq(current_sha256.as_bytes(), original_sha256.as_bytes()) {
            return Err(VaultLifecycleError::Conflict(format!(
                "concurrent modification detected on '{}' during CAS secret migration",
                path.display()
            )));
        }

        atomic_write_private(path, &updated_bytes)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;

        record.state = MigrationState::ReferenceCommitted;
        record.updated_at_epoch_ms = now_epoch_ms();
        let committed_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| VaultLifecycleError::Corrupt(format!("encode migration journal: {e}")))?;
        atomic_write_private(&journal_path, &committed_bytes)
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;

        Ok(MigrationReport {
            changed: true,
            backup_ref: Some(backup_ref),
            migrated_refs,
        })
    }

    /// Migrates a raw key file (e.g. `api-key` or `key`) in place using CAS,
    /// replacing its raw contents with `SKY1:<CredentialRef>\n`.
    pub fn migrate_key_file<B: SecretBackend>(
        vault: &VaultStore<B>,
        path: &Path,
        family: &str,
    ) -> Result<Option<CredentialRef>, VaultLifecycleError> {
        reject_symlink(path).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        let original = match fs::read(path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(VaultLifecycleError::AccessDenied(format!(
                    "read key file '{}': {err}",
                    path.display()
                )));
            }
        };
        if let Ok(text) = std::str::from_utf8(&original)
            && let Some(rest) = text.strip_prefix(KEY_REFERENCE_PREFIX)
        {
            let existing = CredentialRef::parse(rest.trim())?;
            let _ = vault.read(&existing)?;
            return Ok(Some(existing));
        }
        let original_sha = sha256_hex(&original);
        let reference = vault.put(family, &path.display().to_string(), &original)?;

        reject_symlink(path).map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        let current = fs::read(path)
            .map_err(|e| VaultLifecycleError::Conflict(format!("re-read key file: {e}")))?;
        if !constant_time_eq(sha256_hex(&current).as_bytes(), original_sha.as_bytes()) {
            return Err(VaultLifecycleError::Conflict(
                "concurrent modification detected on key file during CAS migration".into(),
            ));
        }

        let marker = format!("{KEY_REFERENCE_PREFIX}{reference}\n");
        atomic_write_private(path, marker.as_bytes())
            .map_err(|e| VaultLifecycleError::PolicyRejected(e.to_string()))?;
        Ok(Some(reference))
    }
}

fn migrate_json_node<B: SecretBackend>(
    vault: &VaultStore<B>,
    node: &mut Value,
    family: &str,
    pointer: &str,
    migrated: &mut Vec<CredentialRef>,
) -> Result<bool, VaultLifecycleError> {
    match node {
        Value::Object(map) => migrate_json_map(vault, map, family, pointer, migrated),
        Value::Array(items) => {
            let mut changed = false;
            for (idx, item) in items.iter_mut().enumerate() {
                if migrate_json_node(vault, item, family, &format!("{pointer}/{idx}"), migrated)? {
                    changed = true;
                }
            }
            Ok(changed)
        }
        _ => Ok(false),
    }
}

fn migrate_json_map<B: SecretBackend>(
    vault: &VaultStore<B>,
    map: &mut Map<String, Value>,
    family: &str,
    pointer: &str,
    migrated: &mut Vec<CredentialRef>,
) -> Result<bool, VaultLifecycleError> {
    let mut changed = false;
    let keys: Vec<String> = map.keys().cloned().collect();
    let mut replacements: Vec<(String, String, CredentialRef)> = Vec::new();

    for key in keys {
        let child_ptr = format!("{pointer}/{key}");
        let maybe_literal = map.get(&key).and_then(Value::as_str).map(str::to_owned);
        if let Some(literal) = maybe_literal {
            if !literal.is_empty() && is_sensitive_field(&key) && !CredentialRef::is_valid(&literal)
            {
                let ref_key = format!("{key}_ref");
                if map.contains_key(&ref_key) {
                    return Err(VaultLifecycleError::Conflict(format!(
                        "conflicting literal '{key}' and existing '{ref_key}' at '{child_ptr}'"
                    )));
                }
                let reference = vault.put(family, &child_ptr, literal.as_bytes())?;
                migrated.push(reference.clone());
                replacements.push((key, ref_key, reference));
                changed = true;
            }
        } else if let Some(child) = map.get_mut(&key)
            && migrate_json_node(vault, child, family, &child_ptr, migrated)?
        {
            changed = true;
        }
    }

    for (old_key, ref_key, reference) in replacements {
        map.remove(&old_key);
        map.insert(ref_key, Value::String(reference.as_str().to_owned()));
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let n = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-vault-test-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn credential_ref_enforces_strict_versioned_grammar() {
        let ns = "0123456789abcdef0123456789abcdef";
        let generation = "fedcba9876543210fedcba9876543210";
        let cred = CredentialRef::new(ns, "mcp-auth_1", "https://mcp.example/v1", generation)
            .expect("valid ref");
        assert!(cred.as_str().starts_with(&format!("sky1:{ns}:mcp-auth_1:")));
        assert!(cred.as_str().ends_with(&format!(":{generation}")));
        assert_eq!(cred.resource_hash().len(), 64);

        let parsed = CredentialRef::parse(cred.as_str()).expect("roundtrip parse");
        assert_eq!(parsed, cred);

        // Reject malformed references
        for bad in [
            "",
            "ncu1:0123456789abcdef0123456789abcdef:mcp:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef:fedcba9876543210fedcba9876543210",
            "sky1:0123456789ABCDEF0123456789abcdef:mcp:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef:fedcba9876543210fedcba9876543210", // uppercase hex
            "sky1:0123456789abcdef0123456789abcdef:1bad:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef:fedcba9876543210fedcba9876543210", // family starts with digit
            "sky1:0123456789abcdef0123456789abcdef:mcp:short:fedcba9876543210fedcba9876543210",
            "sky1:0123456789abcdef0123456789abcdef:mcp:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef:fedcba9876543210fedcba9876543210:extra",
        ] {
            assert!(!CredentialRef::is_valid(bad), "should reject {bad}");
        }
    }

    #[test]
    fn vault_store_write_ahead_staging_verified_and_read_after_write_failure() {
        let dir = temp_test_dir("journal");
        let vault = VaultStore::open_or_init(&dir, InMemorySecretBackend::new()).expect("init");
        vault.probe().expect("RAII probe self-test");
        assert_eq!(
            vault.backend().count(),
            0,
            "probe must clean up after itself"
        );

        // Normal put transitions Staging -> Verified
        let cred = vault
            .put("mcp-auth", "github/authorization", b"Bearer ghp_secret123")
            .expect("put");
        let rec = vault
            .journal()
            .get(&cred)
            .expect("journal get")
            .expect("record exists");
        assert_eq!(rec.state, GenerationState::Verified);
        assert_eq!(
            vault.read(&cred).expect("read").as_bytes(),
            b"Bearer ghp_secret123"
        );

        // Read-after-write corruption must fail and leave generation in Staging (not Verified!)
        vault.backend().set_corrupt_next_read(true);
        let err = vault
            .put("mcp-auth", "corrupt/resource", b"Bearer raw_token")
            .expect_err("corrupt read-after-write must fail");
        assert!(matches!(err, VaultLifecycleError::Corrupt(_)));

        let staged = vault
            .journal()
            .list_by_state(GenerationState::Staging)
            .expect("list staged");
        assert_eq!(staged.len(), 1, "failed write must preserve Staging record");

        // Cross-namespace access must fail closed
        let foreign_ns = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let foreign = CredentialRef::new(
            foreign_ns,
            "mcp-auth",
            "github/authorization",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        )
        .unwrap();
        assert!(matches!(
            vault.read(&foreign),
            Err(VaultLifecycleError::AccessDenied(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn consumer_index_blocks_deleting_active_reference_and_allows_unreferenced() {
        let dir = temp_test_dir("consumer");
        let vault = VaultStore::open_or_init(&dir, InMemorySecretBackend::new()).expect("init");
        let cred = vault
            .put("mcp-auth", "linear/token", b"lin_api_secret")
            .expect("put");

        // Write an application config referencing `cred`
        let cfg_path = dir.join("mcp-servers.json");
        fs::write(
            &cfg_path,
            format!("{{\"servers\":{{\"linear\":{{\"authorization_ref\":\"{cred}\"}}}}}}"),
        )
        .expect("write config");

        let mut consumers = CredentialConsumerIndex::new();
        // Deleting while referenced on disk MUST fail
        let err = vault
            .delete_guarded(&cred, &consumers)
            .expect_err("must block active disk reference");
        assert!(matches!(
            err,
            VaultLifecycleError::ConsumerStillActive { .. }
        ));
        assert!(vault.backend().contains(&cred));

        // Remove disk reference, add live runtime consumer — MUST still block
        fs::remove_file(&cfg_path).expect("remove config");
        consumers.register_consumer(&cred, "session-42");
        assert!(matches!(
            vault.delete_guarded(&cred, &consumers),
            Err(VaultLifecycleError::ConsumerStillActive { .. })
        ));

        // Unregister live consumer — now delete succeeds (journals do NOT block delete!)
        consumers.unregister_consumer(&cred, "session-42");
        vault
            .delete_guarded(&cred, &consumers)
            .expect("delete succeeds once unreferenced");
        assert!(!vault.backend().contains(&cred));
        assert_eq!(
            vault.journal().get(&cred).unwrap().unwrap().state,
            GenerationState::Deleted
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auditor_and_cas_migrator_migrate_inline_literals_and_abort_on_concurrent_edit() {
        let dir = temp_test_dir("migrate");
        let vault = VaultStore::open_or_init(&dir, InMemorySecretBackend::new()).expect("init");

        let config_path = dir.join("servers.json");
        let initial_json = serde_json::json!({
            "servers": {
                "docs": {
                    "url": "https://docs.example/mcp",
                    "authorization": "Bearer top-secret-value-1"
                }
            }
        });
        fs::write(
            &config_path,
            serde_json::to_vec_pretty(&initial_json).unwrap(),
        )
        .expect("write config");

        let before = SecretAuditor::audit_file(&config_path);
        assert_eq!(before.status, AuditFindingKind::MigrationRequired);
        assert_eq!(before.inline_literals.len(), 1);
        assert_eq!(
            before.inline_literals[0].json_pointer,
            "/servers/docs/authorization"
        );

        // First test CAS abort when another writer edits the file before commit
        let race_path = config_path.clone();
        let cas_err = SecretMigrator::migrate_json_file_with_hook(
            &vault,
            &config_path,
            "mcp-auth",
            move || {
                let mut modified = fs::read_to_string(&race_path).unwrap();
                modified.push('\n');
                fs::write(&race_path, modified).unwrap();
            },
        )
        .expect_err("CAS must abort on concurrent file edit");
        assert!(matches!(cas_err, VaultLifecycleError::Conflict(_)));

        // Re-run cleanly without concurrent mutation
        let report =
            SecretMigrator::migrate_json_file(&vault, &config_path, "mcp-auth").expect("migrate");
        assert!(report.changed);
        assert_eq!(report.migrated_refs.len(), 1);
        assert!(report.backup_ref.is_some());

        let secret = vault
            .read(&report.migrated_refs[0])
            .expect("read migrated secret");
        assert_eq!(secret.as_bytes(), b"Bearer top-secret-value-1");

        let after = SecretAuditor::audit_file(&config_path);
        assert_eq!(after.status, AuditFindingKind::ReferencesDetected);
        assert!(after.inline_literals.is_empty());
        assert_eq!(after.references, vec![report.migrated_refs[0].as_str()]);

        // Raw secret must no longer appear in the config file on disk
        let disk_text = fs::read_to_string(&config_path).unwrap();
        assert!(!disk_text.contains("top-secret-value-1"));
        assert!(disk_text.contains("authorization_ref"));

        // Second migration run is a no-op
        let second =
            SecretMigrator::migrate_json_file(&vault, &config_path, "mcp-auth").expect("noop");
        assert!(!second.changed);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zeroizing_bytes_debug_redacts_secret_payload() {
        let secret = ZeroizingBytes::new(b"sk-super-secret-key".to_vec());
        let formatted = format!("{secret:?}");
        assert!(!formatted.contains("sk-super-secret-key"));
        assert!(formatted.contains("REDACTED"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_dpapi_overflow_encrypts_and_decrypts_payload_over_2560_bytes() {
        let dir = temp_test_dir("dpapi-overflow");
        let overflow_dir = dir.join("dpapi-overflow");
        let backend = DpapiVaultBackend::new(&overflow_dir);
        let vault = VaultStore::open_or_init(&dir, backend).expect("init dpapi vault");

        // >2560-byte secret (typical large OAuth JWT bundle) exercises real CryptProtectData/CryptUnprotectData
        let large_secret = format!("Bearer {}", "A".repeat(3200));
        let cred_ref = vault
            .put("oauth-token", "large-oauth-bundle", large_secret.as_bytes())
            .expect("DPAPI overflow put + read-after-write verify");

        // Ensure ciphertext on disk does NOT contain plaintext
        let overflow_file = overflow_dir.join(format!(
            "{}.dpapi",
            sha256_hex(cred_ref.as_str().as_bytes())
        ));
        let sealed_disk = fs::read(&overflow_file).expect("overflow blob exists");
        assert!(
            !sealed_disk.windows(16).any(|w| w == b"AAAAAAAAAAAAAAAA"),
            "DPAPI overflow file must be encrypted ciphertext, not plaintext"
        );

        let decrypted = vault.read(&cred_ref).expect("DPAPI decrypt");
        assert_eq!(decrypted.as_bytes(), large_secret.as_bytes());

        // Delete removes overflow blob cleanly
        let consumers = CredentialConsumerIndex::new();
        vault
            .delete_guarded(&cred_ref, &consumers)
            .expect("delete DPAPI overflow blob");
        assert!(!overflow_file.exists());
        assert!(matches!(
            vault.read(&cred_ref),
            Err(VaultLifecycleError::Missing(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
