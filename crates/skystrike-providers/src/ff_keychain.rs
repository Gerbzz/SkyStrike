//! Credential draft state, update-first write policy, and generic credential store.
//!
//! Clean-room pure-Rust port of Freefall's `KeychainDraft.swift` and
//! `KeychainWrite.swift`:
//! - [`KeychainDraft`] holds editable credential form state and retains the
//!   user's entered text until persistence succeeds, never submitting blank or
//!   whitespace-only input.
//! - [`KeychainWrite`] enforces the update-first persistence policy so an insert
//!   is attempted only when the credential is missing (`ItemNotFound`), never on
//!   unrelated errors such as denied access or a locked vault.
//! - [`KeychainStore`] manages generic service/account credentials (default
//!   service `ai.freefall.app`, overridable via `FREEFALL_KEYCHAIN_SERVICE`),
//!   backed by DPAPI Windows Credential Manager on Windows via [`PlatformKeychain`]
//!   or an injectable [`KeychainBackend`] such as [`MemoryKeychain`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{Ordering, compiler_fence};

/// Default credential service name matching Freefall's `ai.freefall.app`.
pub const DEFAULT_KEYCHAIN_SERVICE: &str = "ai.freefall.app";

/// Environment variable that overrides the default credential service (e.g. for tests).
pub const KEYCHAIN_SERVICE_ENV: &str = "FREEFALL_KEYCHAIN_SERVICE";

/// Maximum UTF-8 byte length accepted by Windows Credential Manager generic credentials.
pub const MAX_SECRET_BYTES: usize = 2560;

/// macOS Security framework `errSecSuccess` status code.
pub const ERR_SEC_SUCCESS: i32 = 0;

/// macOS Security framework `errSecAuthFailed` status code.
pub const ERR_SEC_AUTH_FAILED: i32 = -25293;

/// macOS Security framework `errSecItemNotFound` status code.
pub const ERR_SEC_ITEM_NOT_FOUND: i32 = -25300;

/// Resolves the credential service name from an optional environment value,
/// falling back to [`DEFAULT_KEYCHAIN_SERVICE`] when unset or empty.
pub fn resolve_service(env_value: Option<&str>) -> String {
    match env_value {
        Some(value) if !value.is_empty() => value.to_owned(),
        _ => DEFAULT_KEYCHAIN_SERVICE.to_owned(),
    }
}

/// Resolves the credential service name from the current process environment
/// (`FREEFALL_KEYCHAIN_SERVICE`, defaulting to `ai.freefall.app`).
pub fn default_service() -> String {
    let from_env = std::env::var(KEYCHAIN_SERVICE_ENV).ok();
    resolve_service(from_env.as_deref())
}

/// Validates a service or account segment so target names remain unambiguous
/// and free of NUL bytes or Credential Manager enumeration wildcards.
fn is_valid_segment(segment: &str) -> bool {
    !segment.is_empty()
        && !segment.contains('\0')
        && !segment.contains('/')
        && !segment.contains('*')
        && !segment.contains('?')
}

/// Builds the canonical Windows Credential Manager target name (`{service}/{account}`).
///
/// Returns `None` if either `service` or `account` is empty or contains `/`, `*`, `?`, or `\0`.
pub fn target_name(service: &str, account: &str) -> Option<String> {
    if !is_valid_segment(service) || !is_valid_segment(account) {
        return None;
    }
    Some(format!("{service}/{account}"))
}

/// Extracts the account name from a `{service}/{account}` target string when
/// it belongs to `service`.
pub fn parse_account_from_target<'a>(service: &str, target: &'a str) -> Option<&'a str> {
    if !is_valid_segment(service) {
        return None;
    }
    let account = target.strip_prefix(service)?.strip_prefix('/')?;
    is_valid_segment(account).then_some(account)
}

/// Volatile-wipes a byte slice in memory so secret material is not left behind.
fn wipe_bytes(bytes: &mut [u8]) {
    for byte in bytes {
        // SAFETY: `byte` is a valid, aligned, exclusively-borrowed mutable reference.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Volatile-wipes a `String`'s UTF-8 buffer and clears its length to zero.
fn wipe_string(secret: &mut String) {
    // SAFETY: Writing ASCII NUL bytes keeps the buffer valid UTF-8, and `clear()`
    // immediately sets the string length to 0.
    unsafe { wipe_bytes(secret.as_bytes_mut()) };
    secret.clear();
}

/// Editable state for a credential form.
///
/// Submitted text is retained on persistence failure so the user can retry
/// without retyping, and is wiped and reset once persistence succeeds.
#[derive(Default, Clone, PartialEq, Eq)]
pub struct KeychainDraft {
    /// Raw user-entered credential text (trimmed before persisting).
    pub value: String,
    replacing: bool,
    save_failed: bool,
}

impl fmt::Debug for KeychainDraft {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeychainDraft")
            .field(
                "value",
                if self.value.is_empty() {
                    &""
                } else {
                    &"[redacted]"
                },
            )
            .field("replacing", &self.replacing)
            .field("save_failed", &self.save_failed)
            .finish()
    }
}

impl KeychainDraft {
    /// Creates an empty draft.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether the draft is currently in replacement mode.
    pub const fn replacing(&self) -> bool {
        self.replacing
    }

    /// Returns whether the most recent persistence attempt failed.
    pub const fn save_failed(&self) -> bool {
        self.save_failed
    }

    /// Returns the draft value with leading and trailing Unicode whitespace removed.
    pub fn trimmed_value(&self) -> &str {
        self.value.trim()
    }

    /// Returns `true` when the draft contains non-whitespace text ready to save.
    pub fn can_save(&self) -> bool {
        !self.trimmed_value().is_empty()
    }

    /// Enters replacement mode and clears any prior failure flag.
    pub fn begin_replacement(&mut self) {
        self.replacing = true;
        self.save_failed = false;
    }

    /// Wipes the draft text and resets all state flags back to default.
    pub fn reset(&mut self) {
        wipe_string(&mut self.value);
        self.replacing = false;
        self.save_failed = false;
    }

    /// Attempts to persist the trimmed value via `persist`.
    ///
    /// - Whitespace-only input returns `false` without invoking `persist` or
    ///   setting `save_failed`.
    /// - If `persist` returns `false`, `save_failed` becomes `true` and the
    ///   draft text and `replacing` state are preserved for retry.
    /// - If `persist` returns `true`, the draft is wiped and reset to empty.
    pub fn save(&mut self, persist: impl FnOnce(&str) -> bool) -> bool {
        let key = self.trimmed_value();
        if key.is_empty() {
            return false;
        }
        if !persist(key) {
            self.save_failed = true;
            return false;
        }
        self.reset();
        true
    }
}

/// Outcome of a low-level credential update or insert operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeychainStatus {
    /// Operation succeeded (`errSecSuccess` / `0`).
    Success,
    /// Target credential does not exist (`errSecItemNotFound` / `-25300`).
    ItemNotFound,
    /// Authentication or authorization failed (`errSecAuthFailed` / `-25293`).
    AuthFailed,
    /// Another platform status code.
    Other(i32),
}

impl KeychainStatus {
    /// Converts a numeric `OSStatus`-style code into a [`KeychainStatus`].
    pub const fn from_os_status(code: i32) -> Self {
        match code {
            ERR_SEC_SUCCESS => Self::Success,
            ERR_SEC_ITEM_NOT_FOUND => Self::ItemNotFound,
            ERR_SEC_AUTH_FAILED => Self::AuthFailed,
            other => Self::Other(other),
        }
    }

    /// Converts this status back into its numeric `OSStatus`-style code.
    pub const fn os_status(self) -> i32 {
        match self {
            Self::Success => ERR_SEC_SUCCESS,
            Self::ItemNotFound => ERR_SEC_ITEM_NOT_FOUND,
            Self::AuthFailed => ERR_SEC_AUTH_FAILED,
            Self::Other(code) => code,
        }
    }

    /// Returns `true` iff this status represents success.
    pub const fn is_success(self) -> bool {
        matches!(self, Self::Success)
    }
}

/// Update-first credential persistence policy matching `KeychainWrite.swift`.
///
/// Tries updating an existing entry first and falls back to inserting only when
/// the update reports [`KeychainStatus::ItemNotFound`]. Any other update failure
/// aborts without attempting an insert.
pub struct KeychainWrite;

impl KeychainWrite {
    /// Runs `update` first; invokes `insert` only if `update` returns
    /// [`KeychainStatus::ItemNotFound`].
    pub fn save(
        update: impl FnOnce() -> KeychainStatus,
        insert: impl FnOnce() -> KeychainStatus,
    ) -> bool {
        match update() {
            KeychainStatus::Success => true,
            KeychainStatus::ItemNotFound => insert().is_success(),
            KeychainStatus::AuthFailed | KeychainStatus::Other(_) => false,
        }
    }

    /// Convenience wrapper accepting raw numeric `OSStatus`-style codes.
    pub fn save_status(update: impl FnOnce() -> i32, insert: impl FnOnce() -> i32) -> bool {
        Self::save(
            || KeychainStatus::from_os_status(update()),
            || KeychainStatus::from_os_status(insert()),
        )
    }
}

/// Storage backend for [`KeychainStore`].
pub trait KeychainBackend {
    /// Saves `value` under `(service, account)`.
    fn save(&self, service: &str, account: &str, value: &str) -> bool;

    /// Reads the saved value for `(service, account)`, if present.
    ///
    /// Intended only for handing credentials to a child/provider process; never
    /// for displaying back in UI.
    fn read(&self, service: &str, account: &str) -> Option<String>;

    /// Returns `true` if a credential exists for `(service, account)`.
    fn has(&self, service: &str, account: &str) -> bool;

    /// Deletes the credential for `(service, account)`, returning `true` if removed.
    fn delete(&self, service: &str, account: &str) -> bool;

    /// Lists account names saved under `service` in sorted ascending order
    /// (never returning secret values).
    fn accounts(&self, service: &str) -> Vec<String>;
}

/// Reads each account in `accounts` using `read`, returning a sorted
/// `account -> value` map while omitting missing and empty values.
pub fn collect_keys<S, F>(
    accounts: impl IntoIterator<Item = S>,
    mut read: F,
) -> BTreeMap<String, String>
where
    S: AsRef<str>,
    F: FnMut(&str) -> Option<String>,
{
    let mut out = BTreeMap::new();
    for account in accounts {
        let name = account.as_ref();
        if let Some(value) = read(name)
            && !value.is_empty()
        {
            out.insert(name.to_owned(), value);
        }
    }
    out
}

/// Thread-safe in-memory [`KeychainBackend`] for deterministic unit tests and
/// dry-run sessions. Wipes stored secrets on overwrite, delete, and drop.
#[derive(Default)]
pub struct MemoryKeychain {
    entries: Mutex<BTreeMap<(String, String), String>>,
}

impl fmt::Debug for MemoryKeychain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.entries.lock().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("MemoryKeychain")
            .field("entries", &count)
            .finish()
    }
}

impl Drop for MemoryKeychain {
    fn drop(&mut self) {
        if let Ok(entries) = self.entries.get_mut() {
            for value in entries.values_mut() {
                wipe_string(value);
            }
            entries.clear();
        }
    }
}

impl MemoryKeychain {
    /// Creates an empty in-memory credential backend.
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates an existing `(service, account)` entry, returning
    /// [`KeychainStatus::ItemNotFound`] if none exists yet.
    pub fn update(&self, service: &str, account: &str, value: &str) -> KeychainStatus {
        if value.len() > MAX_SECRET_BYTES || target_name(service, account).is_none() {
            return KeychainStatus::Other(-1);
        }
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = (service.to_owned(), account.to_owned());
        if let Some(existing) = guard.get_mut(&key) {
            wipe_string(existing);
            existing.push_str(value);
            KeychainStatus::Success
        } else {
            KeychainStatus::ItemNotFound
        }
    }

    /// Inserts a new `(service, account)` entry.
    pub fn insert(&self, service: &str, account: &str, value: &str) -> KeychainStatus {
        if value.len() > MAX_SECRET_BYTES || target_name(service, account).is_none() {
            return KeychainStatus::Other(-1);
        }
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = (service.to_owned(), account.to_owned());
        if let Some(mut old) = guard.insert(key, value.to_owned()) {
            wipe_string(&mut old);
        }
        KeychainStatus::Success
    }
}

impl KeychainBackend for MemoryKeychain {
    fn save(&self, service: &str, account: &str, value: &str) -> bool {
        KeychainWrite::save(
            || self.update(service, account, value),
            || self.insert(service, account, value),
        )
    }

    fn read(&self, service: &str, account: &str) -> Option<String> {
        target_name(service, account)?;
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .get(&(service.to_owned(), account.to_owned()))
            .cloned()
    }

    fn has(&self, service: &str, account: &str) -> bool {
        if target_name(service, account).is_none() {
            return false;
        }
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.contains_key(&(service.to_owned(), account.to_owned()))
    }

    fn delete(&self, service: &str, account: &str) -> bool {
        if target_name(service, account).is_none() {
            return false;
        }
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(mut old) = guard.remove(&(service.to_owned(), account.to_owned())) {
            wipe_string(&mut old);
            true
        } else {
            false
        }
    }

    fn accounts(&self, service: &str) -> Vec<String> {
        if !is_valid_segment(service) {
            return Vec::new();
        }
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .keys()
            .filter(|(svc, _)| svc == service)
            .map(|(_, acct)| acct.clone())
            .collect()
    }
}

/// Platform-native credential backend.
///
/// On Windows, persists generic credentials encrypted via DPAPI in Windows
/// Credential Manager (`{service}/{account}`) and wipes native credential
/// buffers via RAII before freeing. On non-Windows platforms, operations return
/// unavailable (`false` / `None` / empty) so cross-platform builds compile
/// cleanly without extra dependencies.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlatformKeychain;

impl KeychainBackend for PlatformKeychain {
    fn save(&self, service: &str, account: &str, value: &str) -> bool {
        #[cfg(windows)]
        {
            windows_backend::save(service, account, value)
        }
        #[cfg(not(windows))]
        {
            let _ = (service, account, value);
            false
        }
    }

    fn read(&self, service: &str, account: &str) -> Option<String> {
        #[cfg(windows)]
        {
            windows_backend::read(service, account)
        }
        #[cfg(not(windows))]
        {
            let _ = (service, account);
            None
        }
    }

    fn has(&self, service: &str, account: &str) -> bool {
        #[cfg(windows)]
        {
            windows_backend::has(service, account)
        }
        #[cfg(not(windows))]
        {
            let _ = (service, account);
            false
        }
    }

    fn delete(&self, service: &str, account: &str) -> bool {
        #[cfg(windows)]
        {
            windows_backend::delete(service, account)
        }
        #[cfg(not(windows))]
        {
            let _ = (service, account);
            false
        }
    }

    fn accounts(&self, service: &str) -> Vec<String> {
        #[cfg(windows)]
        {
            windows_backend::accounts(service)
        }
        #[cfg(not(windows))]
        {
            let _ = service;
            Vec::new()
        }
    }
}

/// Generic credential store scoped to a service namespace (`ai.freefall.app` by
/// default, or `FREEFALL_KEYCHAIN_SERVICE`), mirroring `KeychainStore` in
/// `KeychainWrite.swift`.
#[derive(Debug, Clone)]
pub struct KeychainStore<B = PlatformKeychain> {
    service: String,
    backend: B,
}

impl Default for KeychainStore<PlatformKeychain> {
    fn default() -> Self {
        Self::from_env()
    }
}

impl KeychainStore<PlatformKeychain> {
    /// Creates a store backed by [`PlatformKeychain`] using the service resolved
    /// from `FREEFALL_KEYCHAIN_SERVICE` (or [`DEFAULT_KEYCHAIN_SERVICE`]).
    pub fn from_env() -> Self {
        Self::new(default_service(), PlatformKeychain)
    }

    /// Creates a store backed by [`PlatformKeychain`] with an explicit service name.
    pub fn with_service(service: impl Into<String>) -> Self {
        Self::new(service, PlatformKeychain)
    }

    /// Alias for [`collect_keys`] mirroring Swift's `KeychainStore.keys(for:read:)`.
    pub fn keys_with<S, F>(
        accounts: impl IntoIterator<Item = S>,
        read: F,
    ) -> BTreeMap<String, String>
    where
        S: AsRef<str>,
        F: FnMut(&str) -> Option<String>,
    {
        collect_keys(accounts, read)
    }
}

impl KeychainStore<MemoryKeychain> {
    /// Creates an isolated in-memory store for the given service name.
    pub fn in_memory(service: impl Into<String>) -> Self {
        Self::new(service, MemoryKeychain::new())
    }
}

impl<B> KeychainStore<B> {
    /// Creates a store bound to `service` and `backend`.
    pub fn new(service: impl Into<String>, backend: B) -> Self {
        Self {
            service: service.into(),
            backend,
        }
    }

    /// Returns the active service namespace.
    pub fn service(&self) -> &str {
        &self.service
    }

    /// Updates the active service namespace (for example, pointing tests at a
    /// throwaway service).
    pub fn set_service(&mut self, service: impl Into<String>) {
        self.service = service.into();
    }

    /// Returns a reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

impl<B: KeychainBackend> KeychainStore<B> {
    /// Saves `value` under `account` in this store's service namespace.
    pub fn save(&self, value: &str, account: &str) -> bool {
        self.backend.save(&self.service, account, value)
    }

    /// Reads the secret stored for `account`, if present.
    pub fn read(&self, account: &str) -> Option<String> {
        self.backend.read(&self.service, account)
    }

    /// Returns `true` if `account` has a saved credential under this service.
    pub fn has(&self, account: &str) -> bool {
        self.backend.has(&self.service, account)
    }

    /// Deletes the saved credential for `account`, returning `true` if removed.
    pub fn delete(&self, account: &str) -> bool {
        self.backend.delete(&self.service, account)
    }

    /// Returns the sorted account names saved under this service (never values).
    pub fn accounts(&self) -> Vec<String> {
        self.backend.accounts(&self.service)
    }

    /// Returns a map of `account -> value` for all requested accounts that are
    /// saved and non-empty.
    pub fn keys<S: AsRef<str>>(
        &self,
        accounts: impl IntoIterator<Item = S>,
    ) -> BTreeMap<String, String> {
        collect_keys(accounts, |account| self.read(account))
    }

    /// Persists a [`KeychainDraft`] to `account`, retaining the draft on failure
    /// and wiping/resetting it on success.
    pub fn save_draft(&self, draft: &mut KeychainDraft, account: &str) -> bool {
        draft.save(|key| self.save(key, account))
    }
}

#[cfg(windows)]
mod windows_backend {
    use std::collections::BTreeSet;
    use std::ptr;

    use windows::Win32::Security::Credentials::{
        CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredEnumerateW,
        CredFree, CredReadW, CredWriteW,
    };
    use windows::core::{PCWSTR, PWSTR};

    use super::{
        MAX_SECRET_BYTES, is_valid_segment, parse_account_from_target, target_name, wipe_bytes,
    };

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn wipe_credential(cred: &CREDENTIALW) {
        if !cred.CredentialBlob.is_null() && cred.CredentialBlobSize > 0 {
            // SAFETY: Windows allocated `CredentialBlob` with `CredentialBlobSize` bytes.
            let blob = unsafe {
                std::slice::from_raw_parts_mut(
                    cred.CredentialBlob,
                    cred.CredentialBlobSize as usize,
                )
            };
            wipe_bytes(blob);
        }
    }

    struct CredGuard(*mut CREDENTIALW);

    impl Drop for CredGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `CredReadW` and is owned by this guard.
                unsafe {
                    wipe_credential(&*self.0);
                    CredFree(self.0.cast());
                }
            }
        }
    }

    struct CredArrayGuard {
        ptr: *mut *mut CREDENTIALW,
        count: usize,
    }

    impl Drop for CredArrayGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` and `self.count` were allocated by `CredEnumerateW`.
                unsafe {
                    let entries = std::slice::from_raw_parts(self.ptr, self.count);
                    for &entry in entries {
                        if !entry.is_null() {
                            wipe_credential(&*entry);
                        }
                    }
                    CredFree(self.ptr.cast());
                }
            }
        }
    }

    pub(super) fn save(service: &str, account: &str, value: &str) -> bool {
        if value.len() > MAX_SECRET_BYTES {
            return false;
        }
        let Some(target) = target_name(service, account) else {
            return false;
        };
        let mut target_wide = to_wide_nul(&target);
        let mut user_wide = to_wide_nul(account);
        let mut blob = value.as_bytes().to_vec();
        let blob_ptr = if blob.is_empty() {
            ptr::null_mut()
        } else {
            blob.as_mut_ptr()
        };

        let cred = CREDENTIALW {
            Flags: Default::default(),
            Type: CRED_TYPE_GENERIC,
            TargetName: PWSTR(target_wide.as_mut_ptr()),
            Comment: PWSTR::null(),
            LastWritten: Default::default(),
            CredentialBlobSize: blob.len() as u32,
            CredentialBlob: blob_ptr,
            Persist: CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount: 0,
            Attributes: ptr::null_mut(),
            TargetAlias: PWSTR::null(),
            UserName: PWSTR(user_wide.as_mut_ptr()),
        };

        // SAFETY: All pointers in `cred` stay valid until `CredWriteW` returns.
        let ok = unsafe { CredWriteW(&cred, 0).is_ok() };
        wipe_bytes(&mut blob);
        ok
    }

    pub(super) fn read(service: &str, account: &str) -> Option<String> {
        let target = target_name(service, account)?;
        let wide = to_wide_nul(&target);
        let mut raw_ptr: *mut CREDENTIALW = ptr::null_mut();

        // SAFETY: `wide` is NUL-terminated UTF-16 and `raw_ptr` is a valid out-pointer.
        unsafe {
            CredReadW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None, &mut raw_ptr).ok()?;
        }
        if raw_ptr.is_null() {
            return None;
        }
        let _guard = CredGuard(raw_ptr);

        // SAFETY: `CredReadW` succeeded and initialized `raw_ptr`.
        let cred = unsafe { &*raw_ptr };
        if cred.CredentialBlob.is_null() || cred.CredentialBlobSize == 0 {
            return Some(String::new());
        }
        // SAFETY: `CredentialBlob` contains `CredentialBlobSize` initialized bytes.
        let slice = unsafe {
            std::slice::from_raw_parts(cred.CredentialBlob, cred.CredentialBlobSize as usize)
        };
        String::from_utf8(slice.to_vec()).ok()
    }

    pub(super) fn has(service: &str, account: &str) -> bool {
        let Some(target) = target_name(service, account) else {
            return false;
        };
        let wide = to_wide_nul(&target);
        let mut raw_ptr: *mut CREDENTIALW = ptr::null_mut();

        // SAFETY: `wide` is NUL-terminated UTF-16 and `raw_ptr` is a valid out-pointer.
        let ok = unsafe {
            CredReadW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None, &mut raw_ptr).is_ok()
        };
        let _guard = CredGuard(raw_ptr);
        ok
    }

    pub(super) fn delete(service: &str, account: &str) -> bool {
        let Some(target) = target_name(service, account) else {
            return false;
        };
        let wide = to_wide_nul(&target);
        // SAFETY: `wide` is NUL-terminated UTF-16.
        unsafe { CredDeleteW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None).is_ok() }
    }

    pub(super) fn accounts(service: &str) -> Vec<String> {
        if !is_valid_segment(service) {
            return Vec::new();
        }
        let filter = format!("{service}/*");
        let filter_wide = to_wide_nul(&filter);
        let mut count: u32 = 0;
        let mut creds: *mut *mut CREDENTIALW = ptr::null_mut();

        // SAFETY: `filter_wide` is NUL-terminated UTF-16 and `count`/`creds` are valid out-pointers.
        let res =
            unsafe { CredEnumerateW(PCWSTR(filter_wide.as_ptr()), None, &mut count, &mut creds) };
        if res.is_err() || creds.is_null() {
            return Vec::new();
        }
        let _guard = CredArrayGuard {
            ptr: creds,
            count: count as usize,
        };

        // SAFETY: `CredEnumerateW` initialized `count` pointers in `creds`.
        let entries = unsafe { std::slice::from_raw_parts(creds, count as usize) };
        let mut names = BTreeSet::new();
        for &entry in entries {
            if entry.is_null() {
                continue;
            }
            // SAFETY: Each non-null element points to a valid `CREDENTIALW`.
            let cred = unsafe { &*entry };
            if cred.Type != CRED_TYPE_GENERIC || cred.TargetName.is_null() {
                continue;
            }
            // SAFETY: `TargetName` is a non-null NUL-terminated UTF-16 string.
            if let Ok(target) = unsafe { cred.TargetName.to_string() }
                && let Some(account) = parse_account_from_target(service, &target)
            {
                names.insert(account.to_owned());
            }
        }
        names.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_key_replacement_keeps_draft_for_retry() {
        let mut draft = KeychainDraft::new();
        draft.begin_replacement();
        draft.value = " example-value ".to_owned();
        assert!(draft.replacing());
        assert!(draft.can_save());

        assert!(!draft.save(|_| false));
        assert!(draft.replacing());
        assert!(draft.save_failed());
        assert_eq!(draft.value, " example-value ");

        let mut written = String::new();
        assert!(draft.save(|key| {
            written = key.to_owned();
            true
        }));
        assert_eq!(written, "example-value");
        assert!(!draft.replacing());
        assert!(!draft.save_failed());
        assert!(draft.value.is_empty());
        assert!(!draft.can_save());
    }

    #[test]
    fn whitespace_is_not_sent_to_keychain() {
        let mut draft = KeychainDraft::new();
        draft.value = " \n\t\r\u{00A0} ".to_owned();
        assert!(!draft.can_save());
        let saved = draft.save(|_| {
            panic!("whitespace-only input reached the save operation");
        });
        assert!(!saved);
        assert!(!draft.save_failed());
    }

    #[test]
    fn begin_replacement_clears_previous_failure_state() {
        let mut draft = KeychainDraft::new();
        draft.value = "sk-test-123".to_owned();
        assert!(!draft.save(|_| false));
        assert!(draft.save_failed());
        assert!(!draft.replacing());

        draft.begin_replacement();
        assert!(draft.replacing());
        assert!(!draft.save_failed());
        assert_eq!(draft.value, "sk-test-123");
    }

    #[test]
    fn draft_debug_redacts_non_empty_secret() {
        let mut draft = KeychainDraft::new();
        let empty_dbg = format!("{draft:?}");
        assert!(!empty_dbg.contains("[redacted]"));

        draft.value = "sk-super-secret-value".to_owned();
        let filled_dbg = format!("{draft:?}");
        assert!(filled_dbg.contains("[redacted]"));
        assert!(!filled_dbg.contains("sk-super-secret-value"));
    }

    #[test]
    fn keychain_insert_only_when_missing() {
        let mut inserts = 0usize;
        assert!(!KeychainWrite::save(
            || KeychainStatus::AuthFailed,
            || {
                inserts += 1;
                KeychainStatus::Success
            },
        ));
        assert!(KeychainWrite::save(
            || KeychainStatus::Success,
            || {
                inserts += 1;
                KeychainStatus::Success
            },
        ));
        assert_eq!(inserts, 0);

        assert!(KeychainWrite::save(
            || KeychainStatus::ItemNotFound,
            || {
                inserts += 1;
                KeychainStatus::Success
            },
        ));
        assert_eq!(inserts, 1);

        assert!(!KeychainWrite::save(
            || KeychainStatus::ItemNotFound,
            || {
                inserts += 1;
                KeychainStatus::AuthFailed
            },
        ));
        assert_eq!(inserts, 2);
    }

    #[test]
    fn keychain_write_numeric_status_codes_match_security_framework() {
        let mut inserts = 0usize;
        assert!(!KeychainWrite::save_status(
            || ERR_SEC_AUTH_FAILED,
            || {
                inserts += 1;
                ERR_SEC_SUCCESS
            },
        ));
        assert!(KeychainWrite::save_status(
            || ERR_SEC_SUCCESS,
            || {
                inserts += 1;
                ERR_SEC_SUCCESS
            },
        ));
        assert_eq!(inserts, 0);
        assert!(KeychainWrite::save_status(
            || ERR_SEC_ITEM_NOT_FOUND,
            || {
                inserts += 1;
                ERR_SEC_SUCCESS
            },
        ));
        assert_eq!(inserts, 1);

        assert_eq!(
            KeychainStatus::from_os_status(ERR_SEC_SUCCESS).os_status(),
            ERR_SEC_SUCCESS
        );
        assert_eq!(
            KeychainStatus::from_os_status(ERR_SEC_ITEM_NOT_FOUND).os_status(),
            ERR_SEC_ITEM_NOT_FOUND
        );
        assert_eq!(
            KeychainStatus::from_os_status(ERR_SEC_AUTH_FAILED).os_status(),
            ERR_SEC_AUTH_FAILED
        );
        assert_eq!(KeychainStatus::from_os_status(-50).os_status(), -50);
    }

    #[test]
    fn keys_skips_missing_and_empty() {
        let out = KeychainStore::keys_with(["A", "B", "C"], |account| match account {
            "A" => Some("x".to_owned()),
            "B" => Some(String::new()),
            _ => None,
        });
        assert_eq!(out, BTreeMap::from([("A".to_owned(), "x".to_owned())]));
    }

    #[test]
    fn memory_store_round_trip_and_service_isolation() {
        let mut store = KeychainStore::in_memory("ai.freefall.test.one");
        let account = "OPENROUTER_API_KEY";

        assert!(!store.has(account));
        assert_eq!(store.read(account), None);
        assert!(store.accounts().is_empty());

        assert!(store.save("sk-or-v1-first", account));
        assert!(store.has(account));
        assert_eq!(store.read(account).as_deref(), Some("sk-or-v1-first"));

        // Overwrite updates in place without duplicating account names.
        assert!(store.save("sk-or-v1-second", account));
        assert_eq!(store.read(account).as_deref(), Some("sk-or-v1-second"));

        assert!(store.save("sk-ant-123", "ANTHROPIC_API_KEY"));
        assert!(store.save("", "EMPTY_KEY"));
        assert_eq!(
            store.accounts(),
            vec![
                "ANTHROPIC_API_KEY".to_owned(),
                "EMPTY_KEY".to_owned(),
                "OPENROUTER_API_KEY".to_owned(),
            ]
        );

        assert_eq!(
            store.keys([account, "OPENAI_API_KEY", "EMPTY_KEY"]),
            BTreeMap::from([(account.to_owned(), "sk-or-v1-second".to_owned())])
        );

        // Switching service isolates keys cleanly.
        store.set_service("ai.freefall.test.two");
        assert!(!store.has(account));
        assert!(store.accounts().is_empty());

        store.set_service("ai.freefall.test.one");
        assert!(store.delete(account));
        assert!(!store.has(account));
        assert!(!store.delete(account));
    }

    #[test]
    fn store_save_draft_persists_and_resets() {
        let store = KeychainStore::in_memory("ai.freefall.test.draft");
        let mut draft = KeychainDraft::new();
        draft.begin_replacement();
        draft.value = "  sk-openai-test  \n".to_owned();

        assert!(store.save_draft(&mut draft, "OPENAI_API_KEY"));
        assert_eq!(
            store.read("OPENAI_API_KEY").as_deref(),
            Some("sk-openai-test")
        );
        assert!(draft.value.is_empty());
        assert!(!draft.replacing());
        assert!(!draft.save_failed());
    }

    #[test]
    fn memory_store_debug_does_not_leak_secrets() {
        let store = KeychainStore::in_memory("ai.freefall.test.debug");
        assert!(store.save("super-secret-token-999", "OPENAI_API_KEY"));
        let dbg = format!("{store:?}");
        assert!(!dbg.contains("super-secret-token-999"));
        assert!(dbg.contains("entries: 1"));
    }

    #[test]
    fn resolve_service_and_target_validation() {
        assert_eq!(resolve_service(None), DEFAULT_KEYCHAIN_SERVICE);
        assert_eq!(resolve_service(Some("")), DEFAULT_KEYCHAIN_SERVICE);
        assert_eq!(
            resolve_service(Some("ai.freefall.custom")),
            "ai.freefall.custom"
        );

        assert_eq!(
            target_name("ai.freefall.app", "OPENAI_API_KEY").as_deref(),
            Some("ai.freefall.app/OPENAI_API_KEY")
        );
        assert_eq!(target_name("", "OPENAI_API_KEY"), None);
        assert_eq!(target_name("ai.freefall.app", ""), None);
        assert_eq!(target_name("ai.freefall/app", "OPENAI_API_KEY"), None);
        assert_eq!(target_name("ai.freefall.app", "OPENAI*KEY"), None);
        assert_eq!(target_name("ai.freefall.app", "OPENAI?KEY"), None);
        assert_eq!(target_name("ai.freefall.app", "OPENAI\0KEY"), None);

        assert_eq!(
            parse_account_from_target("ai.freefall.app", "ai.freefall.app/OPENAI_API_KEY"),
            Some("OPENAI_API_KEY")
        );
        assert_eq!(
            parse_account_from_target("ai.freefall.app", "ai.freefall.app.other/OPENAI_API_KEY"),
            None
        );
        assert_eq!(
            parse_account_from_target("ai.freefall.app", "ai.freefall.app/"),
            None
        );
        assert_eq!(
            parse_account_from_target("ai.freefall.app", "ai.freefall.app/a/b"),
            None
        );

        let store = KeychainStore::in_memory("ai.freefall.test.limits");
        let oversized = "x".repeat(MAX_SECRET_BYTES + 1);
        assert!(!store.save(&oversized, "OPENAI_API_KEY"));
        assert!(!store.save("ok", ""));
    }

    #[cfg(windows)]
    #[test]
    fn windows_credential_manager_round_trip_when_opted_in() {
        if std::env::var("FREEFALL_KEYCHAIN_TESTS").as_deref() != Ok("1") {
            return;
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let service = format!("ai.freefall.test.{}.{nanos}", std::process::id());
        let account = "OPENROUTER_API_KEY";
        let store = KeychainStore::with_service(service);

        struct Cleanup<'a>(&'a KeychainStore<PlatformKeychain>, &'a str);
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                let _ = self.0.delete(self.1);
            }
        }
        let _cleanup = Cleanup(&store, account);

        assert!(!store.has(account));
        assert!(store.save("sk-or-v1-synthetic-roundtrip", account));
        assert!(store.has(account));
        assert_eq!(store.accounts(), vec![account.to_owned()]);
        assert_eq!(
            store.keys([account, "OPENAI_API_KEY"]),
            BTreeMap::from([(
                account.to_owned(),
                "sk-or-v1-synthetic-roundtrip".to_owned()
            )])
        );
        assert!(store.delete(account));
        assert!(!store.has(account));
    }
}
