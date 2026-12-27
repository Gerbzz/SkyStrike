//! Guarded delayed transition for permission onboarding pages.
//!
//! Clean-room Rust port of Freefall's `FreefallClient/PermissionAdvance.swift`:
//! a delayed transition belongs exclusively to the permission page that scheduled it.
//! If the delay fails (e.g. cancelled), cooperative cancellation is observed, the page
//! changes before the delay finishes, or permission is revoked (`None`), the transition
//! must not advance.

/// Coordinates guarded delayed transitions between permission pages.
///
/// Mirrors Swift's caseless `PermissionAdvance` enum: all entry points are associated
/// functions and carry no hidden state.
pub enum PermissionAdvance {}

impl PermissionAdvance {
    /// Returns `true` only when `delay` finishes with `Ok(())` and `current()` still
    /// yields `Some(from)`.
    ///
    /// Mirrors `PermissionAdvance.afterDelay(from:delay:current:)`:
    /// - If `delay()` resolves to `Err(_)`, returns `false` without invoking `current`.
    /// - Otherwise returns `current().as_ref() == Some(&from)`.
    ///
    /// For runtime-agnostic cooperative cancellation (the `!Task.isCancelled` check),
    /// use [`Self::after_delay_with_cancel`].
    pub async fn after_delay<Page, E, DelayFut, DelayFn, CurrentFn>(
        from: Page,
        delay: DelayFn,
        current: CurrentFn,
    ) -> bool
    where
        Page: PartialEq,
        DelayFn: FnOnce() -> DelayFut,
        DelayFut: Future<Output = Result<(), E>>,
        CurrentFn: FnOnce() -> Option<Page>,
    {
        Self::after_delay_with_cancel(from, delay, || false, current).await
    }

    /// Returns `true` only when `delay` finishes with `Ok(())`, `is_cancelled()` is
    /// `false`, and `current()` still yields `Some(from)`.
    ///
    /// Short-circuits in the exact order of Freefall's `PermissionAdvance.afterDelay`:
    /// 1. Await `delay()`; return `false` immediately on `Err(_)`.
    /// 2. Check `!is_cancelled()`; return `false` immediately if cancelled.
    /// 3. Evaluate `current().as_ref() == Some(&from)`.
    pub async fn after_delay_with_cancel<Page, E, DelayFut, DelayFn, CancelFn, CurrentFn>(
        from: Page,
        delay: DelayFn,
        is_cancelled: CancelFn,
        current: CurrentFn,
    ) -> bool
    where
        Page: PartialEq,
        DelayFn: FnOnce() -> DelayFut,
        DelayFut: Future<Output = Result<(), E>>,
        CancelFn: FnOnce() -> bool,
        CurrentFn: FnOnce() -> Option<Page>,
    {
        if delay().await.is_err() {
            return false;
        }
        !is_cancelled() && current().as_ref() == Some(&from)
    }

    /// Synchronous mirror of [`Self::after_delay_with_cancel`] for non-async callers.
    ///
    /// Short-circuits identically: returns `false` if `delay()` yields `Err(_)` or
    /// `is_cancelled()` returns `true` without calling `current()`.
    pub fn after_delay_sync<Page, E, DelayFn, CancelFn, CurrentFn>(
        from: Page,
        delay: DelayFn,
        is_cancelled: CancelFn,
        current: CurrentFn,
    ) -> bool
    where
        Page: PartialEq,
        DelayFn: FnOnce() -> Result<(), E>,
        CancelFn: FnOnce() -> bool,
        CurrentFn: FnOnce() -> Option<Page>,
    {
        if delay().is_err() {
            return false;
        }
        !is_cancelled() && current().as_ref() == Some(&from)
    }

    /// Pure post-delay predicate: returns `true` iff the delay succeeded, the task
    /// was not cancelled, and the active page is still `Some(from)`.
    #[must_use]
    pub fn should_advance<Page: PartialEq>(
        from: &Page,
        delay_ok: bool,
        cancelled: bool,
        current: Option<&Page>,
    ) -> bool {
        delay_ok && !cancelled && current == Some(from)
    }
}

#[cfg(test)]
mod tests {
    use super::PermissionAdvance;
    use std::cell::Cell;
    use std::pin::{Pin, pin};
    use std::task::{Context, Poll, Waker};

    /// Minimal two-stage future: returns `Poll::Pending` once, then runs `on_ready`.
    struct YieldOnce<F> {
        yielded: bool,
        on_ready: Option<F>,
    }

    impl<F> YieldOnce<F> {
        fn new(on_ready: F) -> Self {
            Self {
                yielded: false,
                on_ready: Some(on_ready),
            }
        }
    }

    impl<F, T> Future for YieldOnce<F>
    where
        F: FnOnce() -> T + Unpin,
    {
        type Output = T;

        fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            if !self.yielded {
                self.yielded = true;
                return Poll::Pending;
            }
            let f = self.on_ready.take().expect("YieldOnce polled after Ready");
            Poll::Ready(f())
        }
    }

    fn poll_ready_immediate<Fut: Future>(fut: Fut) -> Fut::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("expected future to complete on first poll"),
        }
    }

    #[test]
    fn pending_permission_advance_does_not_skip_another_page() {
        let approved_page = Cell::new(Some(0));
        let advance = poll_ready_immediate(PermissionAdvance::after_delay(
            0,
            || async {
                approved_page.set(Some(1));
                Ok::<(), ()>(())
            },
            || approved_page.get(),
        ));
        assert!(!advance);
    }

    #[test]
    fn revoked_permission_does_not_advance_the_page() {
        let approved_page = Cell::new(Some(0));
        let advance = poll_ready_immediate(PermissionAdvance::after_delay(
            0,
            || async {
                approved_page.set(None);
                Ok::<(), ()>(())
            },
            || approved_page.get(),
        ));
        assert!(!advance);
    }

    #[test]
    fn still_granted_permission_advances_once_the_delay_finishes() {
        let ok = poll_ready_immediate(PermissionAdvance::after_delay(
            0,
            || async { Ok::<(), &str>(()) },
            || Some(0),
        ));
        assert!(ok);

        let current_called = Cell::new(false);
        let cancelled_err = poll_ready_immediate(PermissionAdvance::after_delay(
            0,
            || async { Err::<(), &str>("cancelled") },
            || {
                current_called.set(true);
                Some(0)
            },
        ));
        assert!(!cancelled_err);
        assert!(!current_called.get());
    }

    #[test]
    fn cancelled_flag_blocks_advance_without_querying_current() {
        let cancelled = Cell::new(false);
        let current_called = Cell::new(false);
        let advance = poll_ready_immediate(PermissionAdvance::after_delay_with_cancel(
            0,
            || async {
                cancelled.set(true);
                Ok::<(), ()>(())
            },
            || cancelled.get(),
            || {
                current_called.set(true);
                Some(0)
            },
        ));
        assert!(!advance);
        assert!(!current_called.get());
    }

    #[test]
    fn multi_poll_delay_checks_page_after_suspension() {
        let page = Cell::new(Some(0));
        let mut fut = pin!(PermissionAdvance::after_delay(
            0,
            || YieldOnce::new(|| Ok::<(), ()>(())),
            || page.get(),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
        page.set(Some(1));
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready(false));

        let still_on_page = Cell::new(Some(2));
        let mut fut = pin!(PermissionAdvance::after_delay(
            2,
            || YieldOnce::new(|| Ok::<(), ()>(())),
            || still_on_page.get(),
        ));
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready(true));

        let revoked = Cell::new(Some(2));
        let mut fut = pin!(PermissionAdvance::after_delay(
            2,
            || YieldOnce::new(|| {
                revoked.set(None);
                Ok::<(), ()>(())
            }),
            || revoked.get(),
        ));
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready(false));
    }

    #[test]
    fn sync_and_should_advance_match_async_semantics() {
        assert!(PermissionAdvance::after_delay_sync(
            "screen".to_owned(),
            || Ok::<(), ()>(()),
            || false,
            || Some("screen".to_owned()),
        ));
        assert!(!PermissionAdvance::after_delay_sync(
            "screen".to_owned(),
            || Ok::<(), ()>(()),
            || false,
            || Some("mic".to_owned()),
        ));
        assert!(!PermissionAdvance::after_delay_sync(
            "screen".to_owned(),
            || Ok::<(), ()>(()),
            || false,
            || None,
        ));

        let current_called = Cell::new(false);
        assert!(!PermissionAdvance::after_delay_sync(
            "screen".to_owned(),
            || Err::<(), &str>("aborted"),
            || false,
            || {
                current_called.set(true);
                Some("screen".to_owned())
            },
        ));
        assert!(!current_called.get());

        assert!(!PermissionAdvance::after_delay_sync(
            "screen".to_owned(),
            || Ok::<(), ()>(()),
            || true,
            || {
                current_called.set(true);
                Some("screen".to_owned())
            },
        ));
        assert!(!current_called.get());

        assert!(PermissionAdvance::should_advance(&1, true, false, Some(&1)));
        assert!(!PermissionAdvance::should_advance(
            &1,
            true,
            false,
            Some(&2)
        ));
        assert!(!PermissionAdvance::should_advance(&1, true, false, None));
        assert!(!PermissionAdvance::should_advance(&1, true, true, Some(&1)));
        assert!(!PermissionAdvance::should_advance(
            &1,
            false,
            false,
            Some(&1)
        ));
    }
}
