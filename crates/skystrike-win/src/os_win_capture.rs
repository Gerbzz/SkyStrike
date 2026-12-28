//! Clean-room pure-Rust port of OpenSky's Windows programmatic screen-capture
//! privacy/policy registry gate (`opensky/app/windows-capture.js`).
//!
//! Windows stores programmatic graphics-capture permissions in five places:
//! - Group Policy (`HKLM\Software\Policies\Microsoft\Windows\AppPrivacy`,
//!   `LetAppsAccessGraphicsCaptureProgrammatic == 2` means Force Deny).
//! - Capability Access Manager consent store for both machine (`HKLM`) and
//!   current user (`HKCU`), and for both packaged (`...\graphicsCaptureProgrammatic`)
//!   and desktop/unpackaged (`...\graphicsCaptureProgrammatic\NonPackaged`) apps,
//!   where `Value == "Deny"` blocks programmatic screen capture.
//!
//! Security & behavioral guarantees:
//! - **Fail-closed**: if any registry query fails (e.g., `ERROR_ACCESS_DENIED`
//!   or unexpected type), [`captures_off`] returns `true` so callers never bypass
//!   Windows privacy settings on read failure.
//! - **Type-restricted reads**: queries use `RegGetValueW` with
//!   `RRF_RT_REG_SZ | RRF_RT_REG_DWORD` so only strings and 32-bit integers are
//!   accepted.
//! - **Missing keys/values are non-blocking**: `ERROR_FILE_NOT_FOUND` maps to
//!   `Ok(None)` and does not disable capture.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Registry subkey for Windows Capability Access Manager programmatic
/// graphics-capture consent (packaged apps and system-wide toggle).
pub const CONSENT_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\graphicsCaptureProgrammatic";

/// Registry subkey for desktop (unpackaged Win32) programmatic graphics-capture
/// consent.
pub const CONSENT_NON_PACKAGED_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\graphicsCaptureProgrammatic\\NonPackaged";

/// Registry subkey for Windows App Privacy Group Policy overrides.
pub const POLICIES_KEY: &str = "Software\\Policies\\Microsoft\\Windows\\AppPrivacy";

/// Group Policy `REG_DWORD` value name controlling programmatic graphics capture.
pub const POLICY_VALUE_NAME: &str = "LetAppsAccessGraphicsCaptureProgrammatic";

/// Consent Store `REG_SZ` value name (`"Allow"` or `"Deny"`).
pub const CONSENT_VALUE_NAME: &str = "Value";

/// Group Policy `REG_DWORD` value indicating Force Deny (`2`).
pub const POLICY_FORCE_DENY: u32 = 2;

/// Consent Store `REG_SZ` value indicating capture is denied.
pub const CONSENT_DENY: &str = "Deny";

/// Raw Windows `HKEY_CURRENT_USER` predefined handle value (`0x8000_0001`).
pub const HKEY_CURRENT_USER_RAW: u32 = 0x8000_0001;

/// Raw Windows `HKEY_LOCAL_MACHINE` predefined handle value (`0x8000_0002`).
pub const HKEY_LOCAL_MACHINE_RAW: u32 = 0x8000_0002;

/// Win32 `REG_DWORD` registry value type constant (`4`).
const REG_TYPE_DWORD: u32 = 4;

/// Initial stack buffer size in bytes for `RegGetValueW` (matches OpenSky's 128-byte buffer).
#[cfg(windows)]
const INITIAL_BUF_BYTES: usize = 128;

/// Maximum buffer size in bytes accepted when retrying after `ERROR_MORE_DATA`.
#[cfg(windows)]
const MAX_BUF_BYTES: usize = 64 * 1024;

/// Predefined Windows registry hive root queried for capture permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegistryRoot {
    /// `HKEY_CURRENT_USER` (`0x8000_0001`).
    CurrentUser,
    /// `HKEY_LOCAL_MACHINE` (`0x8000_0002`).
    LocalMachine,
}

impl RegistryRoot {
    /// Returns the raw Win32 predefined `HKEY` integer value.
    pub const fn as_raw_u32(self) -> u32 {
        match self {
            Self::CurrentUser => HKEY_CURRENT_USER_RAW,
            Self::LocalMachine => HKEY_LOCAL_MACHINE_RAW,
        }
    }

    /// Converts to the `windows` crate's predefined `HKEY` constant.
    #[cfg(windows)]
    pub const fn to_hkey(self) -> windows::Win32::System::Registry::HKEY {
        match self {
            Self::CurrentUser => windows::Win32::System::Registry::HKEY_CURRENT_USER,
            Self::LocalMachine => windows::Win32::System::Registry::HKEY_LOCAL_MACHINE,
        }
    }
}

/// Typed value returned from a Windows registry query restricted to
/// `RRF_RT_REG_SZ | RRF_RT_REG_DWORD`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegistryValue {
    /// A `REG_DWORD` (32-bit unsigned little-endian integer).
    Dword(u32),
    /// A `REG_SZ` (UTF-16LE string decoded up to the first NUL terminator).
    Sz(String),
}

impl RegistryValue {
    /// Returns the inner `u32` if this value is [`RegistryValue::Dword`].
    pub const fn as_dword(&self) -> Option<u32> {
        match self {
            Self::Dword(v) => Some(*v),
            Self::Sz(_) => None,
        }
    }

    /// Returns the inner string slice if this value is [`RegistryValue::Sz`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Sz(s) => Some(s.as_str()),
            Self::Dword(_) => None,
        }
    }
}

/// Errors that can occur while reading a Windows capture privacy setting.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CaptureSettingError {
    /// `RegGetValueW` returned a non-zero error other than `ERROR_FILE_NOT_FOUND`.
    #[error("Couldn't read a Windows setting (Win32 error {code}).")]
    ReadFailed { code: u32 },
    /// A subkey or value name contained an interior NUL character.
    #[error("Registry key or value name contains an interior NUL character.")]
    InteriorNul,
    /// Registry data did not match the expected binary layout for its type.
    #[error("Couldn't decode Windows setting data.")]
    InvalidData,
    /// Registry queries are only supported on Windows.
    #[error("Windows registry settings are unavailable on this platform.")]
    UnsupportedPlatform,
}

/// Detailed outcome of evaluating Windows programmatic screen-capture settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapturePrivacyStatus {
    /// None of the Windows policy or consent keys deny programmatic capture.
    Allowed,
    /// Blocked by `HKLM\...\AppPrivacy\LetAppsAccessGraphicsCaptureProgrammatic == 2`.
    DeniedByPolicy,
    /// Blocked by a Capability Access Manager ConsentStore `Value == "Deny"`.
    DeniedByConsent {
        root: RegistryRoot,
        non_packaged: bool,
    },
    /// Failed to read one of the Windows settings; treated as denied (fail-closed).
    Unreadable(CaptureSettingError),
}

impl CapturePrivacyStatus {
    /// Returns `true` if programmatic screen capture is disabled or unreadable.
    pub const fn is_off(&self) -> bool {
        !matches!(self, Self::Allowed)
    }
}

/// Encodes a UTF-8 Rust string as a NUL-terminated UTF-16 buffer for Win32 APIs,
/// rejecting strings containing an interior NUL.
fn encode_wide_nul(input: &str) -> Result<Vec<u16>, CaptureSettingError> {
    if input.contains('\0') {
        return Err(CaptureSettingError::InteriorNul);
    }
    let mut wide: Vec<u16> = input.encode_utf16().collect();
    wide.push(0);
    Ok(wide)
}

/// Decodes raw bytes returned by `RegGetValueW` according to `reg_type`.
///
/// Mirrors OpenSky's `stored()`:
/// - `REG_DWORD` (`4`) -> little-endian `u32`.
/// - Otherwise (`REG_SZ`) -> UTF-16LE string truncated at the first NUL unit.
pub fn decode_registry_value(
    reg_type: u32,
    raw: &[u8],
) -> Result<RegistryValue, CaptureSettingError> {
    if reg_type == REG_TYPE_DWORD {
        if raw.len() < 4 {
            return Err(CaptureSettingError::InvalidData);
        }
        let val = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        return Ok(RegistryValue::Dword(val));
    }

    let units: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .take_while(|&u| u != 0)
        .collect();
    Ok(RegistryValue::Sz(String::from_utf16_lossy(&units)))
}

/// Reads a `REG_SZ` or `REG_DWORD` value from the Windows registry.
///
/// Returns:
/// - `Ok(Some(value))` if the value exists and is a `REG_SZ` or `REG_DWORD`.
/// - `Ok(None)` if the key or value does not exist (`ERROR_FILE_NOT_FOUND`).
/// - `Err(_)` if Windows returned any other error (e.g., `ERROR_ACCESS_DENIED`,
///   `ERROR_UNSUPPORTED_TYPE`, or invalid input).
#[cfg(windows)]
pub fn read_registry_value(
    root: RegistryRoot,
    key: &str,
    name: &str,
) -> Result<Option<RegistryValue>, CaptureSettingError> {
    use std::ffi::c_void;
    use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_MORE_DATA, ERROR_SUCCESS};
    use windows::Win32::System::Registry::{
        REG_VALUE_TYPE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows::core::PCWSTR;

    let key_wide = encode_wide_nul(key)?;
    let name_wide = encode_wide_nul(name)?;
    let flags = RRF_RT_REG_SZ | RRF_RT_REG_DWORD;

    let mut reg_type = REG_VALUE_TYPE::default();
    let mut stack_buf = [0u8; INITIAL_BUF_BYTES];
    let mut size = stack_buf.len() as u32;

    let err = unsafe {
        RegGetValueW(
            root.to_hkey(),
            PCWSTR::from_raw(key_wide.as_ptr()),
            PCWSTR::from_raw(name_wide.as_ptr()),
            flags,
            Some(&mut reg_type),
            Some(stack_buf.as_mut_ptr().cast::<c_void>()),
            Some(&mut size),
        )
    };

    if err == ERROR_FILE_NOT_FOUND {
        return Ok(None);
    }

    if err == ERROR_SUCCESS {
        let len = (size as usize).min(stack_buf.len());
        return decode_registry_value(reg_type.0, &stack_buf[..len]).map(Some);
    }

    if err == ERROR_MORE_DATA {
        let needed = size as usize;
        if needed == 0 || needed > MAX_BUF_BYTES {
            return Err(CaptureSettingError::ReadFailed { code: err.0 });
        }
        let mut heap_buf = vec![0u8; needed];
        let mut heap_size = needed as u32;
        let retry_err = unsafe {
            RegGetValueW(
                root.to_hkey(),
                PCWSTR::from_raw(key_wide.as_ptr()),
                PCWSTR::from_raw(name_wide.as_ptr()),
                flags,
                Some(&mut reg_type),
                Some(heap_buf.as_mut_ptr().cast::<c_void>()),
                Some(&mut heap_size),
            )
        };
        if retry_err == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        if retry_err != ERROR_SUCCESS {
            return Err(CaptureSettingError::ReadFailed { code: retry_err.0 });
        }
        let len = (heap_size as usize).min(heap_buf.len());
        return decode_registry_value(reg_type.0, &heap_buf[..len]).map(Some);
    }

    Err(CaptureSettingError::ReadFailed { code: err.0 })
}

/// Non-Windows stub for [`read_registry_value`].
#[cfg(not(windows))]
pub fn read_registry_value(
    _root: RegistryRoot,
    key: &str,
    name: &str,
) -> Result<Option<RegistryValue>, CaptureSettingError> {
    let _ = encode_wide_nul(key)?;
    let _ = encode_wide_nul(name)?;
    Err(CaptureSettingError::UnsupportedPlatform)
}

/// Evaluates all Windows programmatic screen-capture policy and consent keys
/// using a caller-supplied registry reader (for dependency injection in tests).
///
/// Fails closed: any error returned by `read` produces
/// [`CapturePrivacyStatus::Unreadable`], for which [`CapturePrivacyStatus::is_off`]
/// is `true`.
pub fn inspect_capture_privacy_with<F>(mut read: F) -> CapturePrivacyStatus
where
    F: FnMut(RegistryRoot, &str, &str) -> Result<Option<RegistryValue>, CaptureSettingError>,
{
    match read(RegistryRoot::LocalMachine, POLICIES_KEY, POLICY_VALUE_NAME) {
        Ok(Some(RegistryValue::Dword(POLICY_FORCE_DENY))) => {
            return CapturePrivacyStatus::DeniedByPolicy;
        }
        Ok(_) => {}
        Err(err) => return CapturePrivacyStatus::Unreadable(err),
    }

    for root in [RegistryRoot::LocalMachine, RegistryRoot::CurrentUser] {
        for (key, non_packaged) in [(CONSENT_KEY, false), (CONSENT_NON_PACKAGED_KEY, true)] {
            match read(root, key, CONSENT_VALUE_NAME) {
                Ok(Some(RegistryValue::Sz(ref value))) if value == CONSENT_DENY => {
                    return CapturePrivacyStatus::DeniedByConsent { root, non_packaged };
                }
                Ok(_) => {}
                Err(err) => return CapturePrivacyStatus::Unreadable(err),
            }
        }
    }

    CapturePrivacyStatus::Allowed
}

/// Inspects the live Windows registry for programmatic screen-capture privacy
/// and Group Policy restrictions.
pub fn inspect_capture_privacy() -> CapturePrivacyStatus {
    inspect_capture_privacy_with(read_registry_value)
}

/// Returns `true` if Windows programmatic screen capture is turned off by Group
/// Policy or Capability Access Manager consent, or if the registry cannot be read,
/// using a custom reader function.
pub fn captures_off_with<F>(read: F) -> bool
where
    F: FnMut(RegistryRoot, &str, &str) -> Result<Option<RegistryValue>, CaptureSettingError>,
{
    inspect_capture_privacy_with(read).is_off()
}

/// Returns `true` if Windows programmatic screen capture is turned off by Group
/// Policy or Capability Access Manager consent, or if Windows does not allow
/// reading the setting (fail-closed).
pub fn captures_off() -> bool {
    captures_off_with(read_registry_value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_settings_do_not_disable_capture() {
        assert!(!captures_off_with(|_, _, _| Ok(None)));
        assert_eq!(
            inspect_capture_privacy_with(|_, _, _| Ok(None)),
            CapturePrivacyStatus::Allowed
        );
    }

    #[test]
    fn explicit_allow_and_zero_policy_do_not_disable_capture() {
        let reader = |_root: RegistryRoot, _key: &str, name: &str| {
            if name == CONSENT_VALUE_NAME {
                Ok(Some(RegistryValue::Sz("Allow".to_string())))
            } else {
                Ok(Some(RegistryValue::Dword(0)))
            }
        };
        assert!(!captures_off_with(reader));
        assert_eq!(
            inspect_capture_privacy_with(reader),
            CapturePrivacyStatus::Allowed
        );
    }

    #[test]
    fn policy_user_in_control_does_not_disable_capture() {
        let status = inspect_capture_privacy_with(|root, key, name| {
            if root == RegistryRoot::LocalMachine
                && key == POLICIES_KEY
                && name == POLICY_VALUE_NAME
            {
                Ok(Some(RegistryValue::Dword(1)))
            } else {
                Ok(Some(RegistryValue::Sz("Allow".to_string())))
            }
        });
        assert_eq!(status, CapturePrivacyStatus::Allowed);
        assert!(!status.is_off());
    }

    #[test]
    fn each_consent_store_root_and_scope_denies_capture() {
        for root in [RegistryRoot::LocalMachine, RegistryRoot::CurrentUser] {
            for (key, non_packaged) in [(CONSENT_KEY, false), (CONSENT_NON_PACKAGED_KEY, true)] {
                let status = inspect_capture_privacy_with(|at, of, _| {
                    if at == root && of == key {
                        Ok(Some(RegistryValue::Sz(CONSENT_DENY.to_string())))
                    } else {
                        Ok(Some(RegistryValue::Sz("Allow".to_string())))
                    }
                });
                assert_eq!(
                    status,
                    CapturePrivacyStatus::DeniedByConsent { root, non_packaged }
                );
                assert!(status.is_off());
            }
        }
    }

    #[test]
    fn local_machine_policy_force_deny_disables_capture() {
        let status = inspect_capture_privacy_with(|root, _, _| {
            if root == RegistryRoot::LocalMachine {
                Ok(Some(RegistryValue::Dword(POLICY_FORCE_DENY)))
            } else {
                Ok(Some(RegistryValue::Sz("Allow".to_string())))
            }
        });
        assert_eq!(status, CapturePrivacyStatus::DeniedByPolicy);
        assert!(status.is_off());
    }

    #[test]
    fn current_user_policy_value_is_ignored_when_hklm_allows() {
        let status = inspect_capture_privacy_with(|root, key, _| {
            if root == RegistryRoot::CurrentUser && key == POLICIES_KEY {
                Ok(Some(RegistryValue::Dword(POLICY_FORCE_DENY)))
            } else {
                Ok(Some(RegistryValue::Sz("Allow".to_string())))
            }
        });
        assert_eq!(status, CapturePrivacyStatus::Allowed);
    }

    #[test]
    fn read_error_fails_closed() {
        let err = CaptureSettingError::ReadFailed { code: 5 };
        let status = inspect_capture_privacy_with(|_, _, _| Err(err.clone()));
        assert_eq!(status, CapturePrivacyStatus::Unreadable(err));
        assert!(status.is_off());
        assert!(captures_off_with(|_, _, _| {
            Err(CaptureSettingError::ReadFailed { code: 5 })
        }));
    }

    #[test]
    fn decode_dword_and_sz_values() {
        let dword = decode_registry_value(REG_TYPE_DWORD, &10u32.to_le_bytes()).unwrap();
        assert_eq!(dword, RegistryValue::Dword(10));
        assert_eq!(dword.as_dword(), Some(10));
        assert_eq!(dword.as_str(), None);

        assert_eq!(
            decode_registry_value(REG_TYPE_DWORD, &[1, 2, 3]),
            Err(CaptureSettingError::InvalidData)
        );

        let mut utf16_bytes = Vec::new();
        for unit in "Deny\0trailing".encode_utf16() {
            utf16_bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let sz = decode_registry_value(1, &utf16_bytes).unwrap();
        assert_eq!(sz, RegistryValue::Sz("Deny".to_string()));
        assert_eq!(sz.as_str(), Some("Deny"));
        assert_eq!(sz.as_dword(), None);

        let empty = decode_registry_value(1, &[]).unwrap();
        assert_eq!(empty, RegistryValue::Sz(String::new()));
    }

    #[test]
    fn encode_wide_nul_rejects_interior_nul() {
        assert_eq!(
            encode_wide_nul("bad\0key"),
            Err(CaptureSettingError::InteriorNul)
        );
        let ok = encode_wide_nul("Value").unwrap();
        assert_eq!(ok.last(), Some(&0));
        assert_eq!(ok.len(), 6);
    }

    #[test]
    fn raw_hkey_constants_match_win32_values() {
        assert_eq!(RegistryRoot::CurrentUser.as_raw_u32(), 0x8000_0001);
        assert_eq!(RegistryRoot::LocalMachine.as_raw_u32(), 0x8000_0002);
    }

    #[cfg(windows)]
    #[test]
    fn windows_live_registry_reads_current_version_and_missing_values() {
        const VERSION_KEY: &str = "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";

        let build = read_registry_value(RegistryRoot::LocalMachine, VERSION_KEY, "CurrentBuild")
            .expect("CurrentBuild should be readable")
            .expect("CurrentBuild should exist");
        let build_str = build.as_str().expect("CurrentBuild should be REG_SZ");
        assert!(
            build_str.len() >= 5 && build_str.bytes().all(|b| b.is_ascii_digit()),
            "unexpected CurrentBuild value: {build_str:?}"
        );

        let major = read_registry_value(
            RegistryRoot::LocalMachine,
            VERSION_KEY,
            "CurrentMajorVersionNumber",
        )
        .expect("CurrentMajorVersionNumber should be readable")
        .expect("CurrentMajorVersionNumber should exist");
        assert_eq!(major.as_dword(), Some(10));

        let missing_val = read_registry_value(RegistryRoot::LocalMachine, VERSION_KEY, "Not there")
            .expect("missing value should return Ok(None)");
        assert_eq!(missing_val, None);

        let missing_key = read_registry_value(
            RegistryRoot::LocalMachine,
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\None",
            "Value",
        )
        .expect("missing key should return Ok(None)");
        assert_eq!(missing_key, None);
    }
}
