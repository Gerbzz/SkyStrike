//! A single named semaphore arbitrates cancellation and the final UIA call.
//! Never wait for a possibly hung provider to acknowledge cancellation.
use std::{
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    sync::Arc,
};
use windows::{
    Win32::{
        Foundation::{ERROR_ALREADY_EXISTS, GetLastError, HANDLE, WAIT_OBJECT_0},
        System::{
            Com::CoCreateGuid,
            Threading::{CreateSemaphoreW, WaitForSingleObject},
        },
    },
    core::HSTRING,
};
pub(super) struct PressFence(InvokePermit);
#[derive(Clone)]
pub(super) struct InvokePermit(Arc<OwnedHandle>);
impl PressFence {
    pub(super) fn new() -> Result<Self, String> {
        let id = unsafe { CoCreateGuid() }.map_err(|e| e.to_string())?;
        let name = HSTRING::from(format!(r"Local\SkyStrike.Press.{id:?}"));
        let handle = unsafe { CreateSemaphoreW(None, 1, 1, &name) }.map_err(|e| e.to_string())?;
        let exists = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
        let owned = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        if exists {
            return Err("Unexpected existing UIA permit".into());
        }
        Ok(Self(InvokePermit(Arc::new(owned))))
    }
    pub(super) fn permit(&self) -> InvokePermit {
        self.0.clone()
    }
}
impl Drop for PressFence {
    fn drop(&mut self) {
        let _ = self.0.claim();
    }
}
impl InvokePermit {
    pub(super) fn claim(&self) -> Result<(), String> {
        if unsafe { WaitForSingleObject(HANDLE(self.0.as_raw_handle()), 0) } == WAIT_OBJECT_0 {
            Ok(())
        } else {
            Err("UIA invocation cancelled or consumed".into())
        }
    }
}
#[test]
fn cancelled_waiter_and_duplicate_can_never_invoke() {
    let fence = PressFence::new().unwrap();
    let permit = fence.permit();
    drop(fence);
    assert!(permit.claim().is_err());
    let fence = PressFence::new().unwrap();
    let permit = fence.permit();
    permit.claim().unwrap();
    assert!(permit.claim().is_err());
}
