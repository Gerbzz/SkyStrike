//! Windows file and directory trust checks via Win32 security descriptors.
//!
//! Clean-room Rust rewrite of Freefall's `providers/winacl.py`.
//!
//! The POSIX rule for trusted executables is "owned by root or this user,
//! writable by nobody else". On Windows, the same invariant is evaluated from
//! the object's security descriptor:
//! - The owner must be the current user, `SYSTEM`, `Administrators`, or
//!   `TrustedInstaller`.
//! - No access-control entry (ACE) in the DACL may grant any other account a
//!   right to modify, replace, delete, or take ownership of the file (or, for
//!   folders, of children created inside it).
//!
//! Fails closed: an unreadable security descriptor, a `NULL` DACL (which grants
//! everyone full control), or an unknown/object ACE type causes [`trusted`] to
//! return `false`.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Well-known SID for `NT AUTHORITY\SYSTEM`.
pub const SYSTEM: &str = "S-1-5-18";

/// Well-known SID for `BUILTIN\Administrators`.
pub const ADMINISTRATORS: &str = "S-1-5-32-544";

/// Well-known SID for `NT SERVICE\TrustedInstaller`.
pub const TRUSTED_INSTALLER: &str =
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";

/// Well-known SID for `OWNER RIGHTS` (rights granted to whoever owns the object).
pub const OWNER_RIGHTS: &str = "S-1-3-4";

/// Well-known SID for `CREATOR OWNER` (on inherit-only folder ACEs, stands for
/// whoever creates each child, such as in `Program Files`; never another account).
pub const CREATOR_OWNER: &str = "S-1-3-0";

/// Built-in system principals trusted as file/folder owners and writers.
pub const TRUSTED_OWNERS: &[&str] = &[SYSTEM, ADMINISTRATORS, TRUSTED_INSTALLER];

/// Access-mask bits that allow a holder to change or replace a file or its
/// permissions:
/// - `0x0000_0002` (`FILE_WRITE_DATA` / `FILE_ADD_FILE`)
/// - `0x0000_0004` (`FILE_APPEND_DATA` / `FILE_ADD_SUBDIRECTORY`)
/// - `0x0000_0010` (`FILE_WRITE_EA`)
/// - `0x0000_0040` (`FILE_DELETE_CHILD`)
/// - `0x0000_0100` (`FILE_WRITE_ATTRIBUTES`)
/// - `0x0001_0000` (`DELETE`)
/// - `0x0004_0000` (`WRITE_DAC`)
/// - `0x0008_0000` (`WRITE_OWNER`)
/// - `0x1000_0000` (`GENERIC_ALL`)
/// - `0x4000_0000` (`GENERIC_WRITE`)
pub const WRITE_RIGHTS: u32 =
    0x2 | 0x4 | 0x10 | 0x40 | 0x100 | 0x1_0000 | 0x4_0000 | 0x8_0000 | 0x1000_0000 | 0x4000_0000;

/// ACE types that grant access (`ACCESS_ALLOWED_ACE_TYPE`,
/// `ACCESS_ALLOWED_CALLBACK_ACE_TYPE`).
pub const ALLOW_TYPES: &[u8] = &[0, 9];

/// ACE types that deny access (`ACCESS_DENIED_ACE_TYPE`,
/// `ACCESS_DENIED_CALLBACK_ACE_TYPE`).
pub const DENY_TYPES: &[u8] = &[1, 10];

/// `INHERIT_ONLY_ACE` flag: the ACE applies only to child objects, not to the
/// object carrying the DACL.
pub const INHERIT_ONLY: u8 = 0x08;

/// A single decoded Windows Access Control Entry (ACE) from a DACL.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ace {
    /// Win32 `ACE_HEADER.AceType` (e.g. `0` for `ACCESS_ALLOWED_ACE_TYPE`).
    #[serde(rename = "type")]
    pub ace_type: u8,
    /// Win32 `ACE_HEADER.AceFlags` bitmask (e.g. [`INHERIT_ONLY`]).
    pub flags: u8,
    /// Win32 `ACCESS_MASK` bitmask (`0` for unknown/unparsed ACE types).
    pub mask: u32,
    /// String form of the trustee SID (e.g. `"S-1-5-18"`), or empty for
    /// unknown/unparsed ACE types.
    pub sid: String,
}

impl Ace {
    /// Constructs a new [`Ace`].
    #[inline]
    pub fn new(ace_type: u8, flags: u8, mask: u32, sid: impl Into<String>) -> Self {
        Self {
            ace_type,
            flags,
            mask,
            sid: sid.into(),
        }
    }

    /// Returns `true` if the `INHERIT_ONLY_ACE` flag is set.
    #[inline]
    pub const fn is_inherit_only(&self) -> bool {
        (self.flags & INHERIT_ONLY) != 0
    }

    /// Returns `true` if `ace_type` is a recognized allow ACE type.
    #[inline]
    pub fn is_allow(&self) -> bool {
        ALLOW_TYPES.contains(&self.ace_type)
    }

    /// Returns `true` if `ace_type` is a recognized deny ACE type.
    #[inline]
    pub fn is_deny(&self) -> bool {
        DENY_TYPES.contains(&self.ace_type)
    }

    /// Returns `true` if `mask` includes any bit in [`WRITE_RIGHTS`].
    #[inline]
    pub const fn grants_write(&self) -> bool {
        (self.mask & WRITE_RIGHTS) != 0
    }
}

/// Owner SID and DACL entries read from a Windows security descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityDescriptor {
    /// Owner SID in string form (e.g. `"S-1-5-21-..."`).
    pub owner: String,
    /// DACL entries, or `None` when the security descriptor has a `NULL` DACL
    /// (which grants full control to everyone).
    pub aces: Option<Vec<Ace>>,
}

impl SecurityDescriptor {
    /// Evaluates [`trusted`] on this security descriptor for `user`.
    #[inline]
    pub fn is_trusted(&self, user: &str, folder: bool) -> bool {
        trusted(&self.owner, self.aces.as_deref(), user, folder)
    }
}

#[inline]
fn is_allowed_principal(sid: &str, user: &str) -> bool {
    sid == user || TRUSTED_OWNERS.contains(&sid)
}

/// Returns `true` if an object with owner SID `owner` and DACL `aces` is
/// trusted for `user`.
///
/// The object must be owned by `user`, [`SYSTEM`], [`ADMINISTRATORS`], or
/// [`TRUSTED_INSTALLER`], and no ACE may grant anyone else any bit in
/// [`WRITE_RIGHTS`]. Passing `aces = None` represents a `NULL` DACL and always
/// returns `false`.
///
/// When `folder` is `true`, inherit-only entries (`INHERIT_ONLY`) are evaluated
/// too: an entry that lets another account modify children created inside the
/// folder makes executables later placed there replaceable. On those
/// inherit-only entries, [`CREATOR_OWNER`] is permitted because it resolves to
/// the creator of each child rather than another arbitrary account.
pub fn trusted(owner: &str, aces: Option<&[Ace]>, user: &str, folder: bool) -> bool {
    if !is_allowed_principal(owner, user) {
        return false;
    }
    let Some(aces) = aces else {
        return false;
    };
    for ace in aces {
        let inherit_only = ace.is_inherit_only();
        if inherit_only && !folder {
            continue;
        }
        if ace.is_deny() {
            // A deny entry never grants anything.
            continue;
        }
        if !ace.is_allow() {
            // Object or unknown ACE types: fail closed rather than guessing.
            return false;
        }
        if ace.grants_write() {
            let ok = is_allowed_principal(&ace.sid, user)
                || ace.sid == OWNER_RIGHTS
                || (inherit_only && ace.sid == CREATOR_OWNER);
            if !ok {
                return false;
            }
        }
    }
    true
}

/// Returns this process's user SID (`"S-1-5-21-..."`), cached for the lifetime
/// of the process, or `None` on non-Windows platforms or if unreadable.
pub fn current_user() -> Option<String> {
    #[cfg(windows)]
    {
        win32::current_user()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Reads the owner SID and DACL entries of `path`, or returns `None` on
/// non-Windows platforms or if the security descriptor cannot be read (in which
/// case callers must treat the path as untrusted).
pub fn read(path: impl AsRef<Path>) -> Option<SecurityDescriptor> {
    #[cfg(windows)]
    {
        win32::read(path.as_ref())
    }
    #[cfg(not(windows))]
    {
        let _ = path.as_ref();
        None
    }
}

/// Convenience wrapper that reads `path`'s security descriptor and evaluates
/// [`trusted`] against [`current_user`]. Fails closed (`false`) if either call
/// returns `None`.
pub fn is_path_trusted(path: impl AsRef<Path>, folder: bool) -> bool {
    let Some(user) = current_user() else {
        return false;
    };
    let Some(sd) = read(path) else {
        return false;
    };
    sd.is_trusted(&user, folder)
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::sync::OnceLock;

    use super::{ALLOW_TYPES, Ace, DENY_TYPES, SecurityDescriptor};

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER_CLASS: i32 = 1;
    const SE_FILE_OBJECT: i32 = 1;
    const OWNER_SECURITY_INFORMATION: u32 = 0x0000_0001;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertSidToStringSidW(sid: *const c_void, string_sid: *mut *mut u16) -> i32;
        fn GetNamedSecurityInfoW(
            object_name: *const u16,
            object_type: i32,
            security_info: u32,
            ppsid_owner: *mut *mut c_void,
            ppsid_group: *mut *mut c_void,
            pp_dacl: *mut *mut c_void,
            pp_sacl: *mut *mut c_void,
            pp_security_descriptor: *mut *mut c_void,
        ) -> u32;
        fn GetAce(acl: *const c_void, ace_index: u32, p_ace: *mut *mut c_void) -> i32;
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: i32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    struct LocalAllocGuard(*mut c_void);

    impl Drop for LocalAllocGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by a Win32 API that transfers
                // `LocalAlloc` ownership (`ConvertSidToStringSidW` or
                // `GetNamedSecurityInfoW`).
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    struct HandleGuard(*mut c_void);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an open Win32 kernel handle returned by
                // `OpenProcessToken`.
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    /// Converts a Win32 `PSID` to its string form (`"S-1-..."`).
    unsafe fn sid_to_string(psid: *const c_void) -> Option<String> {
        if psid.is_null() {
            return None;
        }
        let mut out: *mut u16 = ptr::null_mut();
        // SAFETY: `psid` is a valid non-null SID pointer and `out` receives a
        // `LocalAlloc`-allocated NUL-terminated UTF-16 string on success.
        let ok = unsafe { ConvertSidToStringSidW(psid, &mut out) };
        if ok == 0 || out.is_null() {
            return None;
        }
        let _guard = LocalAllocGuard(out.cast::<c_void>());
        let mut len = 0usize;
        // SAFETY: `ConvertSidToStringSidW` guarantees a NUL-terminated wide string.
        unsafe {
            while *out.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(out, len);
            String::from_utf16(slice).ok()
        }
    }

    fn query_current_user() -> Option<String> {
        let mut token: *mut c_void = ptr::null_mut();
        // SAFETY: `GetCurrentProcess` returns the current process pseudo-handle
        // and `OpenProcessToken` writes the new token handle into `token`.
        let opened = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) };
        if opened == 0 || token.is_null() {
            return None;
        }
        let _token_guard = HandleGuard(token);

        let mut size: u32 = 0;
        // SAFETY: Querying required buffer length with a null output buffer.
        unsafe {
            GetTokenInformation(token, TOKEN_USER_CLASS, ptr::null_mut(), 0, &mut size);
        }
        if (size as usize) < std::mem::size_of::<*const c_void>() {
            return None;
        }

        let mut buf = vec![0u8; size as usize];
        // SAFETY: `buf` is at least `size` bytes long and receives `TOKEN_USER`,
        // whose first field is `SID_AND_ATTRIBUTES.Sid` (`PSID`).
        let ok = unsafe {
            GetTokenInformation(
                token,
                TOKEN_USER_CLASS,
                buf.as_mut_ptr().cast::<c_void>(),
                size,
                &mut size,
            )
        };
        if ok == 0 {
            return None;
        }
        // SAFETY: `buf.len() >= size_of::<*const c_void>()` was verified above,
        // and `TOKEN_USER` starts with the user's `PSID`.
        let psid = unsafe { ptr::read_unaligned(buf.as_ptr().cast::<*const c_void>()) };
        // SAFETY: `psid` points into `buf`, which stays alive for this call.
        unsafe { sid_to_string(psid) }
    }

    pub(super) fn current_user() -> Option<String> {
        static CACHE: OnceLock<Option<String>> = OnceLock::new();
        CACHE.get_or_init(query_current_user).clone()
    }

    pub(super) fn read(path: &Path) -> Option<SecurityDescriptor> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.is_empty() || wide.contains(&0) {
            return None;
        }
        wide.push(0);

        let mut owner: *mut c_void = ptr::null_mut();
        let mut group: *mut c_void = ptr::null_mut();
        let mut dacl: *mut c_void = ptr::null_mut();
        let mut sacl: *mut c_void = ptr::null_mut();
        let mut sd: *mut c_void = ptr::null_mut();

        // SAFETY: `wide` is NUL-terminated; all out-pointers are valid stack
        // slots. On `ERROR_SUCCESS` (`0`), `sd` owns the allocated security
        // descriptor and must be freed with `LocalFree`.
        let err = unsafe {
            GetNamedSecurityInfoW(
                wide.as_ptr(),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                &mut owner,
                &mut group,
                &mut dacl,
                &mut sacl,
                &mut sd,
            )
        };
        if err != 0 {
            return None;
        }
        let _sd_guard = LocalAllocGuard(sd);

        // SAFETY: `owner` points into `sd`, which is kept alive by `_sd_guard`.
        let owner_sid = unsafe { sid_to_string(owner) }?;
        if dacl.is_null() {
            return Some(SecurityDescriptor {
                owner: owner_sid,
                aces: None,
            });
        }

        // Win32 `ACL` header layout:
        // offset 0: AclRevision (u8)
        // offset 1: Sbz1 (u8)
        // offset 2: AclSize (u16)
        // offset 4: AceCount (u16)
        // SAFETY: `dacl` is a non-null valid `PACL` inside `sd`.
        let count = unsafe { ptr::read_unaligned(dacl.cast::<u8>().add(4).cast::<u16>()) };
        let mut aces = Vec::with_capacity(usize::from(count));

        for i in 0..count {
            let mut ace_ptr: *mut c_void = ptr::null_mut();
            // SAFETY: `dacl` is valid and `i < count`.
            let ok = unsafe { GetAce(dacl, u32::from(i), &mut ace_ptr) };
            if ok == 0 || ace_ptr.is_null() {
                return None;
            }
            let ace_bytes = ace_ptr.cast::<u8>();
            // Win32 `ACE_HEADER` layout:
            // offset 0: AceType (u8)
            // offset 1: AceFlags (u8)
            // offset 2: AceSize (u16)
            // SAFETY: Every ACE returned by `GetAce` starts with `ACE_HEADER`.
            let (ace_type, flags, ace_size) = unsafe {
                (
                    ptr::read_unaligned(ace_bytes),
                    ptr::read_unaligned(ace_bytes.add(1)),
                    ptr::read_unaligned(ace_bytes.add(2).cast::<u16>()),
                )
            };

            if ALLOW_TYPES.contains(&ace_type) || DENY_TYPES.contains(&ace_type) {
                // Standard allow/deny ACE layout:
                // offset 0..4: ACE_HEADER
                // offset 4..8: ACCESS_MASK (u32)
                // offset 8.. : SID
                if ace_size < 8 {
                    return None;
                }
                // SAFETY: Verified `ace_size >= 8`; `mask` is at offset 4 and
                // the embedded `SID` starts at offset 8 inside `sd`.
                let mask = unsafe { ptr::read_unaligned(ace_bytes.add(4).cast::<u32>()) };
                let sid = unsafe { sid_to_string(ace_bytes.add(8).cast::<c_void>()) }?;
                aces.push(Ace {
                    ace_type,
                    flags,
                    mask,
                    sid,
                });
            } else {
                aces.push(Ace {
                    ace_type,
                    flags,
                    mask: 0,
                    sid: String::new(),
                });
            }
        }

        Some(SecurityDescriptor {
            owner: owner_sid,
            aces: Some(aces),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: &str = "S-1-5-21-1111-2222-3333-1001";
    const OTHER: &str = "S-1-5-21-1111-2222-3333-1002";
    const USERS: &str = "S-1-5-32-545";
    const READ_EXECUTE: u32 = 0x0012_00A9;
    const FULL_CONTROL: u32 = 0x001F_01FF;

    fn allow(sid: &str, mask: u32) -> Ace {
        Ace::new(0, 0, mask, sid)
    }

    fn base_aces() -> Vec<Ace> {
        vec![
            allow(SYSTEM, FULL_CONTROL),
            allow(ADMINISTRATORS, FULL_CONTROL),
            allow(USERS, READ_EXECUTE),
        ]
    }

    #[test]
    fn trusted_owners_and_dacl_rules() {
        let mut aces = base_aces();
        aces.push(allow(USER, FULL_CONTROL));

        for owner in [USER, SYSTEM, ADMINISTRATORS, TRUSTED_INSTALLER] {
            assert!(
                trusted(owner, Some(&aces), USER, false),
                "expected owner {owner} to be trusted"
            );
        }

        // Another account owning the file is untrusted.
        assert!(!trusted(OTHER, Some(&base_aces()), USER, false));

        // NULL DACL (everyone has full control) is untrusted.
        assert!(!trusted(USER, None, USER, false));

        // Empty DACL owned by a trusted owner grants nobody write access.
        assert!(trusted(USER, Some(&[]), USER, false));

        // Users or another account with any write right is untrusted.
        for bit in [
            0x2,
            0x4,
            0x10,
            0x40,
            0x100,
            0x1_0000,
            0x4_0000,
            0x8_0000,
            0x1000_0000,
            0x4000_0000,
        ] {
            let mut with_write = base_aces();
            with_write.push(allow(USERS, READ_EXECUTE | bit));
            assert!(
                !trusted(USER, Some(&with_write), USER, false),
                "expected write bit {bit:#x} for Users to fail trust"
            );

            let mut other_write = base_aces();
            other_write.push(allow(OTHER, bit));
            assert!(
                !trusted(USER, Some(&other_write), USER, false),
                "expected write bit {bit:#x} for OTHER to fail trust"
            );
        }

        // Inherit-only on a file, deny entries, and OWNER RIGHTS do not count against trust.
        let mut with_io = base_aces();
        with_io.push(Ace::new(0, INHERIT_ONLY, FULL_CONTROL, USERS));
        assert!(trusted(USER, Some(&with_io), USER, false));

        for deny_type in DENY_TYPES {
            let mut with_deny = base_aces();
            with_deny.push(Ace::new(*deny_type, 0, FULL_CONTROL, USERS));
            assert!(trusted(USER, Some(&with_deny), USER, false));
        }

        let mut with_owner_rights = base_aces();
        with_owner_rights.push(allow(OWNER_RIGHTS, FULL_CONTROL));
        assert!(trusted(USER, Some(&with_owner_rights), USER, false));

        // Callback allow ACE (type 9) is enforced like standard allow ACE.
        let mut cb_other = base_aces();
        cb_other.push(Ace::new(9, 0, 0x2, OTHER));
        assert!(!trusted(USER, Some(&cb_other), USER, false));

        let mut cb_user = base_aces();
        cb_user.push(Ace::new(9, 0, FULL_CONTROL, USER));
        assert!(trusted(USER, Some(&cb_user), USER, false));

        // Unknown / object ACE type fails closed even with mask == 0.
        let mut with_object_ace = base_aces();
        with_object_ace.push(Ace::new(5, 0, 0, ""));
        assert!(!trusted(USER, Some(&with_object_ace), USER, false));

        // Unknown ACE type marked inherit-only is ignored on files, rejected on folders.
        let mut with_io_object = base_aces();
        with_io_object.push(Ace::new(5, INHERIT_ONLY, 0, ""));
        assert!(trusted(USER, Some(&with_io_object), USER, false));
        assert!(!trusted(USER, Some(&with_io_object), USER, true));
    }

    #[test]
    fn folder_inherit_only_and_creator_owner_rules() {
        let base = vec![allow(SYSTEM, FULL_CONTROL), allow(USER, FULL_CONTROL)];
        // (OI)(CI)(IO)(M): Users may modify children created inside the folder.
        let modify_children = Ace::new(0, 0x0B, 0x0013_01BF, USERS);

        let mut aces = base.clone();
        aces.push(modify_children);
        assert!(trusted(USER, Some(&aces), USER, false));
        assert!(!trusted(USER, Some(&aces), USER, true));

        // Program Files pattern: CREATOR OWNER full control on children only,
        // Users read+execute, TrustedInstaller full control.
        let mut program_files = base.clone();
        program_files.push(Ace::new(0, 0x0B, 0x1000_0000, CREATOR_OWNER));
        program_files.push(Ace::new(0, 0x0B, 0xA000_0000, USERS));
        program_files.push(Ace::new(0, 0x0A, 0x1000_0000, TRUSTED_INSTALLER));
        assert!(trusted(TRUSTED_INSTALLER, Some(&program_files), USER, true));

        // CREATOR OWNER without INHERIT_ONLY is not exempted.
        let mut direct_creator_owner = base;
        direct_creator_owner.push(allow(CREATOR_OWNER, 0x2));
        assert!(!trusted(USER, Some(&direct_creator_owner), USER, true));
        assert!(!trusted(USER, Some(&direct_creator_owner), USER, false));
    }

    #[test]
    fn security_descriptor_and_ace_helpers() {
        let ace = Ace::new(0, INHERIT_ONLY, 0x2, USERS);
        assert!(ace.is_inherit_only());
        assert!(ace.is_allow());
        assert!(!ace.is_deny());
        assert!(ace.grants_write());

        let sd = SecurityDescriptor {
            owner: USER.to_string(),
            aces: Some(vec![allow(USER, FULL_CONTROL), allow(USERS, READ_EXECUTE)]),
        };
        assert!(sd.is_trusted(USER, false));
        assert!(sd.is_trusted(USER, true));
        assert!(!sd.is_trusted(OTHER, false));
    }

    #[cfg(windows)]
    #[test]
    fn windows_live_current_user_and_read() {
        let user = current_user().expect("current_user() should return a SID on Windows");
        assert!(user.starts_with("S-1-"), "unexpected SID format: {user}");

        // Non-existent path fails closed.
        assert!(read(r"C:\__skystrike_nonexistent_path_for_winacl_test__").is_none());

        // Path with interior NUL fails closed.
        assert!(read("C:\\bad\0path").is_none());

        // Reading a real file in the temp directory returns the current user's descriptor.
        let path = std::env::temp_dir().join(format!(
            "skystrike_ff_winacl_test_{}.tmp",
            std::process::id()
        ));
        std::fs::write(&path, b"test").expect("write temp file");
        let sd = read(&path);
        let _ = std::fs::remove_file(&path);

        let sd = sd.expect("read() should succeed for temp file");
        assert!(!sd.owner.is_empty());
        assert!(sd.owner.starts_with("S-1-"));
        assert!(sd.aces.is_some());
    }
}
