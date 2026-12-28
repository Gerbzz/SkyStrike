//! Freefall hardware kill-switch latch and instant abort semantics.
//!
//! Ported from `freefall/src/freefall/safety/killswitch.py`: pressing `Esc`
//! twice within `window_s` (default `1.0 s`) — or calling [`KillSwitch::trigger`]
//! directly — permanently latches the switch for the lifetime of the session.
//!
//! Once tripped, the switch cannot be reset so no background loop can
//! accidentally resume automation after an abort. The hot [`KillSwitch::stopped`]
//! and [`KillSwitch::check`] paths are lock-free (`AtomicBool::load(Acquire)`).

use std::sync::{Arc, Condvar, Mutex, MutexGuard, atomic::AtomicBool, atomic::Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default double-Escape detection window in seconds.
pub const DEFAULT_ESCAPE_WINDOW_S: f64 = 1.0;

/// Default double-Escape detection window as a [`Duration`].
pub const DEFAULT_ESCAPE_WINDOW: Duration = Duration::from_secs(1);

/// Canonical abort reason recorded when two `Esc` presses arrive within the window.
pub const DOUBLE_ESCAPE_REASON: &str = "Esc pressed twice";

/// Error returned by [`KillSwitch::check`] once the kill-switch latch has tripped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("kill switch triggered: {reason}")]
pub struct KillSwitchTriggered {
    /// First reason that latched the kill switch.
    pub reason: String,
}

/// Point-in-time serializable snapshot of a [`KillSwitch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KillSwitchSnapshot {
    /// Configured double-Escape window in seconds.
    pub window_s: f64,
    /// Whether the kill switch is currently latched.
    pub stopped: bool,
    /// First trigger reason, if latched.
    pub reason: Option<String>,
    /// Timestamp (seconds) of the pending first `Esc` press, if armed.
    pub last_esc_s: Option<f64>,
}

#[derive(Debug, Default)]
struct KillSwitchState {
    last_esc_s: Option<f64>,
    last_esc_instant: Option<Instant>,
    reason: Option<String>,
}

/// Thread-safe, one-shot kill-switch latch with double-Escape detection and
/// instant abort signaling.
///
/// Mirrors Freefall's `KillSwitch` class:
/// - `on_escape(t)` detects two `Esc` key-down events with `0 <= t - last <= window_s`.
/// - `trigger(reason)` latches the switch once (first-writer-wins).
/// - `stopped()` performs a lock-free check suitable for tight executor loops.
/// - `wait()` / `wait_timeout()` block until the latch trips, matching `threading.Event`.
#[derive(Debug)]
pub struct KillSwitch {
    window_s: f64,
    stopped: AtomicBool,
    state: Mutex<KillSwitchState>,
    notify: Condvar,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new(DEFAULT_ESCAPE_WINDOW_S)
    }
}

impl KillSwitch {
    /// Creates a new unlatched kill switch with the given double-Escape window in seconds.
    ///
    /// Negative or `NaN` windows disable double-Escape triggering (matching Python's
    /// `0 <= t - last <= window_s` comparison) while keeping [`Self::trigger`] active.
    pub fn new(window_s: f64) -> Self {
        Self {
            window_s,
            stopped: AtomicBool::new(false),
            state: Mutex::new(KillSwitchState::default()),
            notify: Condvar::new(),
        }
    }

    /// Creates a new unlatched kill switch configured from a [`Duration`].
    pub fn with_window(window: Duration) -> Self {
        Self::new(window.as_secs_f64())
    }

    /// Wraps a new default kill switch in an [`Arc`] for sharing across threads.
    pub fn shared(window_s: f64) -> Arc<Self> {
        Arc::new(Self::new(window_s))
    }

    /// Returns the configured double-Escape window in seconds.
    pub fn window_s(&self) -> f64 {
        self.window_s
    }

    /// Feeds an `Esc` key-down timestamp `t` (in seconds) on an external clock.
    ///
    /// Returns `true` if this press completed a double-Escape pair within
    /// `0.0 <= t - last_esc <= window_s` (and clears the armed timestamp).
    ///
    /// If the switch was already latched by another reason, the original reason
    /// is preserved (first-writer-wins), the armed timestamp is cleared, and
    /// `true` is still returned to match Freefall's `KillSwitch.on_escape`.
    pub fn on_escape(&self, t: f64) -> bool {
        let mut state = self.lock_state();
        let paired = match state.last_esc_s {
            Some(prev) => {
                let delta = t - prev;
                delta >= 0.0 && delta <= self.window_s
            }
            None => false,
        };

        if paired {
            state.last_esc_s = None;
            let newly_stopped = self.latch_locked(&mut state, DOUBLE_ESCAPE_REASON.to_owned());
            drop(state);
            if newly_stopped {
                self.notify.notify_all();
            }
            true
        } else {
            state.last_esc_s = Some(t);
            false
        }
    }

    /// Feeds an `Esc` key-down event stamped with a monotonic [`Instant`].
    ///
    /// Uses a separate arm slot from [`Self::on_escape`] so callers never mix
    /// external `f64` timestamps with monotonic clock instants.
    pub fn on_escape_instant(&self, at: Instant) -> bool {
        let mut state = self.lock_state();
        let paired = match state.last_esc_instant {
            Some(prev) => at
                .checked_duration_since(prev)
                .is_some_and(|delta| delta.as_secs_f64() <= self.window_s),
            None => false,
        };

        if paired {
            state.last_esc_instant = None;
            let newly_stopped = self.latch_locked(&mut state, DOUBLE_ESCAPE_REASON.to_owned());
            drop(state);
            if newly_stopped {
                self.notify.notify_all();
            }
            true
        } else {
            state.last_esc_instant = Some(at);
            false
        }
    }

    /// Convenience wrapper calling [`Self::on_escape_instant`] with `Instant::now()`.
    pub fn on_escape_now(&self) -> bool {
        self.on_escape_instant(Instant::now())
    }

    /// Immediately latches the kill switch with `reason` if not already tripped.
    ///
    /// First-writer-wins: returns `true` only for the call that latched the switch,
    /// and `false` if it was already stopped (preserving the earlier reason).
    pub fn trigger(&self, reason: impl Into<String>) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        let mut state = self.lock_state();
        let newly_stopped = self.latch_locked(&mut state, reason.into());
        drop(state);
        if newly_stopped {
            self.notify.notify_all();
        }
        newly_stopped
    }

    /// Returns `true` once the kill switch has been tripped.
    ///
    /// Lock-free (`Ordering::Acquire`), guaranteeing that once `true` is observed,
    /// [`Self::reason`] is guaranteed to return `Some(...)`.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Returns `Ok(())` while unlatched, or `Err(KillSwitchTriggered)` once tripped.
    ///
    /// The unlatched fast path is lock-free and allocation-free.
    pub fn check(&self) -> Result<(), KillSwitchTriggered> {
        if !self.stopped() {
            return Ok(());
        }
        Err(KillSwitchTriggered {
            reason: self.reason().unwrap_or_else(|| "stopped".to_owned()),
        })
    }

    /// Returns the first reason that latched the kill switch, if stopped.
    pub fn reason(&self) -> Option<String> {
        self.lock_state().reason.clone()
    }

    /// Returns the armed `f64` timestamp from the last unpaired [`Self::on_escape`].
    pub fn last_escape_s(&self) -> Option<f64> {
        self.lock_state().last_esc_s
    }

    /// Returns a point-in-time snapshot of the kill-switch state.
    pub fn snapshot(&self) -> KillSwitchSnapshot {
        let state = self.lock_state();
        KillSwitchSnapshot {
            window_s: self.window_s,
            stopped: state.reason.is_some(),
            reason: state.reason.clone(),
            last_esc_s: state.last_esc_s,
        }
    }

    /// Blocks the current thread until the kill switch is latched.
    pub fn wait(&self) {
        if self.stopped() {
            return;
        }
        let mut state = self.lock_state();
        while !self.stopped.load(Ordering::Acquire) {
            state = self
                .notify
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Blocks the current thread until the kill switch is latched or `timeout` elapses.
    ///
    /// Returns `true` if the switch is latched upon return, or `false` on timeout.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.stopped() {
            return true;
        }
        let deadline = match Instant::now().checked_add(timeout) {
            Some(d) => d,
            None => {
                self.wait();
                return true;
            }
        };
        let mut state = self.lock_state();
        while !self.stopped.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, result) = self
                .notify
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = guard;
            if result.timed_out() && !self.stopped.load(Ordering::Acquire) {
                return false;
            }
        }
        true
    }

    /// Recovers gracefully from mutex poisoning: a kill switch must never panic
    /// or refuse to latch because an unrelated thread panicked while holding the lock.
    fn lock_state(&self) -> MutexGuard<'_, KillSwitchState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Atomically latches `state.reason` before publishing `stopped = true` with
    /// `Ordering::Release`. Caller must hold `self.state`.
    fn latch_locked(&self, state: &mut KillSwitchState, reason: String) -> bool {
        if state.reason.is_some() {
            return false;
        }
        state.reason = Some(reason);
        self.stopped.store(true, Ordering::Release);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::thread;

    #[test]
    fn default_starts_unlatched() {
        let ks = KillSwitch::default();
        assert_eq!(ks.window_s(), DEFAULT_ESCAPE_WINDOW_S);
        assert!(!ks.stopped());
        assert_eq!(ks.reason(), None);
        assert_eq!(ks.last_escape_s(), None);
        assert_eq!(ks.check(), Ok(()));
        assert_eq!(
            ks.snapshot(),
            KillSwitchSnapshot {
                window_s: 1.0,
                stopped: false,
                reason: None,
                last_esc_s: None,
            }
        );
    }

    #[test]
    fn with_window_converts_duration() {
        let ks = KillSwitch::with_window(Duration::from_millis(750));
        assert!((ks.window_s() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn single_escape_arms_without_stopping() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.on_escape(10.0));
        assert!(!ks.stopped());
        assert_eq!(ks.reason(), None);
        assert_eq!(ks.last_escape_s(), Some(10.0));
    }

    #[test]
    fn double_escape_within_window_trips_latch() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.on_escape(10.0));
        assert!(ks.on_escape(10.4));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some(DOUBLE_ESCAPE_REASON));
        assert_eq!(ks.last_escape_s(), None);
        assert_eq!(
            ks.check(),
            Err(KillSwitchTriggered {
                reason: DOUBLE_ESCAPE_REASON.to_owned(),
            })
        );
    }

    #[test]
    fn escape_boundaries_are_inclusive() {
        let same_time = KillSwitch::new(1.0);
        assert!(!same_time.on_escape(5.0));
        assert!(same_time.on_escape(5.0));
        assert!(same_time.stopped());

        let exact_window = KillSwitch::new(1.0);
        assert!(!exact_window.on_escape(5.0));
        assert!(exact_window.on_escape(6.0));
        assert!(exact_window.stopped());
    }

    #[test]
    fn escape_outside_window_rearms_for_third_press() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.on_escape(1.0));
        assert!(!ks.on_escape(2.5));
        assert!(!ks.stopped());
        assert_eq!(ks.last_escape_s(), Some(2.5));
        assert!(ks.on_escape(3.2));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some(DOUBLE_ESCAPE_REASON));
    }

    #[test]
    fn non_monotonic_escape_resets_window_start() {
        let ks = KillSwitch::new(1.0);
        assert!(!ks.on_escape(10.0));
        assert!(!ks.on_escape(9.5));
        assert!(!ks.stopped());
        assert_eq!(ks.last_escape_s(), Some(9.5));
        assert!(ks.on_escape(10.0));
        assert!(ks.stopped());
    }

    #[test]
    fn zero_negative_and_nan_windows_match_float_semantics() {
        let zero = KillSwitch::new(0.0);
        assert!(!zero.on_escape(4.0));
        assert!(!zero.on_escape(4.001));
        assert!(zero.on_escape(4.001));
        assert!(zero.stopped());

        let negative = KillSwitch::new(-1.0);
        assert!(!negative.on_escape(1.0));
        assert!(!negative.on_escape(1.0));
        assert!(!negative.stopped());
        assert!(negative.trigger("manual override"));
        assert!(negative.stopped());

        let nan_win = KillSwitch::new(f64::NAN);
        assert!(!nan_win.on_escape(1.0));
        assert!(!nan_win.on_escape(1.0));
        assert!(!nan_win.stopped());

        let nan_t = KillSwitch::new(1.0);
        assert!(!nan_t.on_escape(1.0));
        assert!(!nan_t.on_escape(f64::NAN));
        assert!(!nan_t.stopped());
    }

    #[test]
    fn trigger_is_first_writer_wins_and_never_resets() {
        let ks = KillSwitch::new(1.0);
        assert!(ks.trigger("first reason"));
        assert!(!ks.trigger("second reason"));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some("first reason"));

        // Double-Escape after manual trigger returns true (matching Python) while
        // preserving the original latch reason.
        assert!(!ks.on_escape(0.0));
        assert!(ks.on_escape(0.2));
        assert_eq!(ks.last_escape_s(), None);
        assert_eq!(ks.reason().as_deref(), Some("first reason"));
    }

    #[test]
    fn on_escape_instant_semantics() {
        let ks = KillSwitch::with_window(Duration::from_millis(500));
        let base = Instant::now();

        assert!(!ks.on_escape_instant(base + Duration::from_secs(1)));
        // Earlier instant resets pending arm instead of triggering.
        assert!(!ks.on_escape_instant(base));
        assert!(!ks.stopped());
        // Beyond window re-arms.
        assert!(!ks.on_escape_instant(base + Duration::from_millis(501)));
        assert!(!ks.stopped());
        // Exact inclusive boundary triggers.
        assert!(ks.on_escape_instant(base + Duration::from_millis(1001)));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some(DOUBLE_ESCAPE_REASON));
    }

    #[test]
    fn concurrent_triggers_latch_exactly_once() {
        const THREADS: usize = 16;
        let ks = KillSwitch::shared(1.0);
        let barrier = Arc::new(Barrier::new(THREADS));

        let handles: Vec<_> = (0..THREADS)
            .map(|i| {
                let ks = Arc::clone(&ks);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    let reason = format!("thread-{i}");
                    let won = ks.trigger(reason.clone());
                    assert!(ks.stopped());
                    assert!(ks.reason().is_some());
                    (won, reason)
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winners: Vec<_> = results.iter().filter(|(won, _)| *won).collect();
        assert_eq!(winners.len(), 1);
        assert_eq!(ks.reason().as_deref(), Some(winners[0].1.as_str()));
    }

    #[test]
    fn wait_and_wait_timeout_unblock_on_trigger() {
        let ks = KillSwitch::shared(1.0);
        assert!(!ks.wait_timeout(Duration::from_millis(15)));

        let waiter_ks = Arc::clone(&ks);
        let waiter = thread::spawn(move || {
            waiter_ks.wait();
            waiter_ks.reason()
        });

        let timeout_ks = Arc::clone(&ks);
        let timed_waiter = thread::spawn(move || timeout_ks.wait_timeout(Duration::from_secs(5)));

        thread::sleep(Duration::from_millis(20));
        assert!(ks.trigger("abort now"));

        assert_eq!(waiter.join().unwrap().as_deref(), Some("abort now"));
        assert!(timed_waiter.join().unwrap());
        // Already-latched calls return immediately.
        assert!(ks.wait_timeout(Duration::ZERO));
    }

    #[test]
    fn cross_thread_double_escape_trips_latch() {
        let ks = KillSwitch::shared(1.0);
        let ks_a = Arc::clone(&ks);
        let ks_b = Arc::clone(&ks);

        let first = thread::spawn(move || ks_a.on_escape(42.0));
        assert!(!first.join().unwrap());
        assert!(!ks.stopped());

        let second = thread::spawn(move || ks_b.on_escape(42.5));
        assert!(second.join().unwrap());
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some(DOUBLE_ESCAPE_REASON));
    }

    #[test]
    fn recovers_from_poisoned_mutex() {
        let ks = KillSwitch::shared(1.0);
        let poisoner = Arc::clone(&ks);
        let _ = thread::spawn(move || {
            let _guard = poisoner.state.lock().unwrap();
            panic!("intentional poison test");
        })
        .join();

        assert!(ks.state.is_poisoned());
        assert!(!ks.stopped());
        assert!(!ks.on_escape(1.0));
        assert!(ks.on_escape(1.2));
        assert!(ks.stopped());
        assert_eq!(ks.reason().as_deref(), Some(DOUBLE_ESCAPE_REASON));
        assert!(ks.check().is_err());
    }
}
