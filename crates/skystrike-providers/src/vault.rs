use crate::{ProviderError, router::ProviderRoute};

/// One lookup key for memory, Credential Manager and CLI probes. A caller
/// cannot fall back to a global Azure key by omitting part of the destination.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CredentialScope {
    route: ProviderRoute,
    profile: String,
}

impl CredentialScope {
    pub fn new(route: ProviderRoute, base: Option<&str>, deployment: Option<&str>) -> Option<Self> {
        route.env_var_name()?;
        let base = crate::router::http_base(route, base).ok()?;
        let profile = if route == ProviderRoute::AzureOpenAi {
            let url = reqwest::Url::parse(base).ok()?;
            let id = deployment?.trim();
            if url.scheme() != "https" || id.is_empty() || id.chars().any(char::is_control) {
                return None;
            }
            // Credential Manager compares names without regard to case. Encode
            // both case-sensitive parts losslessly, with an unambiguous separator.
            let mut profile = String::from("azure::");
            for byte in url
                .as_str()
                .trim_end_matches('/')
                .bytes()
                .chain([0])
                .chain(id.bytes())
            {
                use std::fmt::Write;
                write!(profile, "{byte:02x}").ok()?;
            }
            profile
        } else {
            if base != route.default_base_url() {
                return None;
            }
            "default".into()
        };
        Some(Self { route, profile })
    }

    pub fn read(&self) -> Option<String> {
        read_secret(self.route.id(), &self.profile)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                if self.route == ProviderRoute::AzureOpenAi {
                    return None;
                }
                std::env::var(self.route.env_var_name()?)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
    }

    pub fn save(&self, key: &str) -> Result<(), ProviderError> {
        write_secret(self.route.id(), &self.profile, key)
    }
    pub fn delete(&self) -> Result<(), ProviderError> {
        delete_secret(self.route.id(), &self.profile)
    }
}

const MAX_SECRET_BYTES: usize = 2560;

/// Canonical Windows Credential Manager target (`SkyStrike/provider/{provider_id}/{profile_id}`).
pub fn target_name(provider_id: &str, profile_id: &str) -> String {
    format!("SkyStrike/provider/{provider_id}/{profile_id}")
}

/// Stores a UTF-8 API secret encrypted with DPAPI in Windows Credential Manager.
pub fn write_secret(
    provider_id: &str,
    profile_id: &str,
    secret: &str,
) -> Result<(), ProviderError> {
    if secret.len() > MAX_SECRET_BYTES {
        return Err(ProviderError::Vault(
            "secret exceeds Windows Credential Manager 2560-byte limit".into(),
        ));
    }

    #[cfg(windows)]
    {
        use windows::Win32::Security::Credentials::{
            CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredWriteW,
        };
        use windows::core::PWSTR;

        let target = target_name(provider_id, profile_id);
        let mut target_wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut user_wide: Vec<u16> = profile_id
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut blob = secret.as_bytes().to_vec();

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
        res.map_err(|e| ProviderError::Vault(format!("CredWriteW: {e}")))
    }
    #[cfg(not(windows))]
    {
        let _ = (provider_id, profile_id);
        Err(ProviderError::Vault(
            "DPAPI Windows Credential Manager requires Windows".into(),
        ))
    }
}

/// Reads a UTF-8 secret from Windows Credential Manager, wiping & freeing native memory via RAII.
pub fn read_secret(provider_id: &str, profile_id: &str) -> Result<String, ProviderError> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::ERROR_NOT_FOUND;
        use windows::Win32::Security::Credentials::{
            CRED_TYPE_GENERIC, CREDENTIALW, CredFree, CredReadW,
        };
        use windows::core::PCWSTR;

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
                        }
                        CredFree(self.0.cast());
                    }
                }
            }
        }

        let target = target_name(provider_id, profile_id);
        let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        let mut raw_ptr: *mut CREDENTIALW = std::ptr::null_mut();

        unsafe {
            if let Err(err) =
                CredReadW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None, &mut raw_ptr)
            {
                if err.code() == ERROR_NOT_FOUND.to_hresult() {
                    return Err(ProviderError::Vault(format!("not found: {target}")));
                }
                return Err(ProviderError::Vault(format!("CredReadW: {err}")));
            }
        }

        let _guard = CredGuard(raw_ptr);
        let cred = unsafe { &*raw_ptr };
        if cred.CredentialBlob.is_null() || cred.CredentialBlobSize == 0 {
            return Ok(String::new());
        }
        let slice = unsafe {
            std::slice::from_raw_parts(cred.CredentialBlob, cred.CredentialBlobSize as usize)
        };
        String::from_utf8(slice.to_vec())
            .map_err(|e| ProviderError::Vault(format!("invalid UTF-8 credential blob: {e}")))
    }
    #[cfg(not(windows))]
    {
        let _ = (provider_id, profile_id);
        Err(ProviderError::Vault(
            "DPAPI Windows Credential Manager requires Windows".into(),
        ))
    }
}

/// Deletes a secret from Windows Credential Manager.
pub fn delete_secret(provider_id: &str, profile_id: &str) -> Result<(), ProviderError> {
    #[cfg(windows)]
    {
        use windows::Win32::Security::Credentials::{CRED_TYPE_GENERIC, CredDeleteW};
        use windows::core::PCWSTR;

        let target = target_name(provider_id, profile_id);
        let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            CredDeleteW(PCWSTR(wide.as_ptr()), CRED_TYPE_GENERIC, None)
                .map_err(|e| ProviderError::Vault(format!("CredDeleteW: {e}")))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (provider_id, profile_id);
        Err(ProviderError::Vault(
            "DPAPI Windows Credential Manager requires Windows".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_vault_target_and_length_guard() {
        assert_eq!(
            target_name("openrouter", "default"),
            "SkyStrike/provider/openrouter/default"
        );
        let oversized = "x".repeat(3000);
        assert!(write_secret("openai", "default", &oversized).is_err());
    }

    #[test]
    fn azure_profiles_normalize_the_origin_and_preserve_deployment_and_path_case() {
        let scope = |base: &str, deployment: &str| {
            CredentialScope::new(ProviderRoute::AzureOpenAi, Some(base), Some(deployment))
        };
        let original = scope("https://ONE.example:443/Api/", "Alpha").unwrap();
        assert_eq!(
            Some(original.clone()),
            scope("https://one.example/Api", "Alpha")
        );
        for (base, id) in [
            ("https://two.example/Api", "Alpha"),
            ("https://one.example/api", "Alpha"),
            ("https://one.example/Api", "alpha"),
        ] {
            assert_ne!(original.profile, scope(base, id).unwrap().profile);
        }
        assert!(scope("https://one.example", "").is_none());
        assert!(scope("http://localhost", "deployment").is_none());
    }
}
