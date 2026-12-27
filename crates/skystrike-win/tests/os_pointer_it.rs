//! Integration tests for `skystrike_win::os_pointer`, mirroring OpenSky's
//! `opensky/test/pointer.test.js` and verifying pure-Rust invariants,
//! geometry/grid mapping, cancellation safety, and Win32 null-handle guards.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use skystrike_win::WinError;
use skystrike_win::capture::CaptureRect;
use skystrike_win::os_pointer::{
    AsyncClock, DEFAULT_BORROW_REST_MS, DISPLAY_CHANGED_MSG, DisplayBounds, FREE_POLL_INTERVAL_MS,
    FREE_POLL_LIMIT, GRID_SCALE, MAX_HAND_DELTA_PX, MAX_HAND_DELTA_SQ, OverlayWindow,
    PICTURE_LAG_MS, POST_ACTION_HOLD_MS, Pointer, PointerDriver, PointerError, ScreenDelta,
    ScreenPoint, TARGET_CHANGED_MSG, TimerHandle, TokioClock, UNSEEN_LINGER_MS,
    USER_TOOK_CONTROL_MSG, Unseen, VirtualClock, WDA_EXCLUDE_FROM_CAPTURE_AFFINITY, WHEEL_REST_MS,
    WINDOWS_BLOCKED_INPUT_MSG, Win32OverlayWindow, Win32PointerDriver, compute_hand_delta,
    compute_restored_point, enable_window_capture_exclusion, grid_offset, grid_point,
    grid_point_clamped, is_window_left_out_of_capture, query_monitor_physical_bounds,
    validate_monitor_bounds_match,
};

// ---------------------------------------------------------------------------
// Shared test harnesses
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeskEvent {
    Move(i32, i32),
    Pin(i32, i32),
    Unpin,
    Wait(u64),
    Click(i32, i32),
    Input,
}

struct DeskState {
    at: ScreenPoint,
    log: Vec<DeskEvent>,
    waits: usize,
    pinned: bool,
}

type MoveHook = Box<dyn FnMut(ScreenPoint, &mut DeskState) -> Result<(), String> + Send>;

struct MockDriver {
    state: Arc<Mutex<DeskState>>,
    pressing_fn: Box<dyn Fn(&DeskState) -> bool + Send + Sync>,
    move_hook: Mutex<Option<MoveHook>>,
    record_pins: AtomicBool,
    fail_pin: AtomicBool,
}

impl PointerDriver for MockDriver {
    fn move_to(&self, point: ScreenPoint) -> Result<(), String> {
        let mut hook_guard = self.move_hook.lock().unwrap();
        let mut state = self.state.lock().unwrap();
        if let Some(hook) = hook_guard.as_mut() {
            hook(point, &mut state)
        } else {
            state.at = point;
            state.log.push(DeskEvent::Move(point.x, point.y));
            Ok(())
        }
    }

    fn pressing(&self) -> bool {
        let state = self.state.lock().unwrap();
        (self.pressing_fn)(&state)
    }

    fn pin(&self, point: ScreenPoint) -> Result<(), String> {
        let mut state = self.state.lock().unwrap();
        if self.record_pins.load(Ordering::SeqCst) {
            state.log.push(DeskEvent::Pin(point.x, point.y));
        }
        if self.fail_pin.load(Ordering::SeqCst) {
            return Err(TARGET_CHANGED_MSG.into());
        }
        state.pinned = true;
        Ok(())
    }

    fn unpin(&self) {
        let mut state = self.state.lock().unwrap();
        if self.record_pins.load(Ordering::SeqCst) {
            state.log.push(DeskEvent::Unpin);
        }
        state.pinned = false;
    }
}

struct DeskHarness {
    state: Arc<Mutex<DeskState>>,
    pointer: Pointer<MockDriver, VirtualClock>,
}

impl DeskHarness {
    fn new(
        hand: impl Fn(&mut DeskState, usize) + Send + Sync + 'static,
        pressing: impl Fn(&DeskState) -> bool + Send + Sync + 'static,
        log_waits: bool,
    ) -> Self {
        let state = Arc::new(Mutex::new(DeskState {
            at: ScreenPoint::new(10, 20),
            log: Vec::new(),
            waits: 0,
            pinned: false,
        }));
        let clock_state = Arc::clone(&state);
        let clock = VirtualClock::immediate_with_hook(move |ms| {
            let mut guard = clock_state.lock().unwrap();
            guard.waits += 1;
            let wait_num = guard.waits;
            if log_waits {
                guard.log.push(DeskEvent::Wait(ms));
            }
            hand(&mut guard, wait_num);
        });
        let driver = MockDriver {
            state: Arc::clone(&state),
            pressing_fn: Box::new(pressing),
            move_hook: Mutex::new(None),
            record_pins: AtomicBool::new(false),
            fail_pin: AtomicBool::new(false),
        };
        let cursor_state = Arc::clone(&state);
        let pointer =
            Pointer::with_clock(driver, move || Ok(cursor_state.lock().unwrap().at), clock);
        Self { state, pointer }
    }

    fn cursor(&self) -> ScreenPoint {
        self.state.lock().unwrap().at
    }

    fn waits(&self) -> usize {
        self.state.lock().unwrap().waits
    }

    fn log(&self) -> Vec<DeskEvent> {
        self.state.lock().unwrap().log.clone()
    }
}

fn fine() -> impl Future<Output = Result<(), String>> {
    std::future::ready(Ok(()))
}

const TARGET: ScreenPoint = ScreenPoint::new(500, 300);

#[derive(Debug, Clone, PartialEq, Eq)]
enum UnseenEvent {
    Opacity(u8),
    Wait(u64),
    Read,
}

#[derive(Clone)]
struct MockOverlayWin {
    destroyed: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<UnseenEvent>>>,
}

impl OverlayWindow for MockOverlayWin {
    fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::SeqCst)
    }

    fn set_opacity(&self, opacity: f32) {
        let pct = (opacity * 100.0).round() as u8;
        self.log.lock().unwrap().push(UnseenEvent::Opacity(pct));
    }
}

#[derive(Clone)]
struct LoggingClock {
    inner: VirtualClock,
    log: Arc<Mutex<Vec<UnseenEvent>>>,
}

impl AsyncClock for LoggingClock {
    fn sleep(&self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        let ms = duration.as_millis() as u64;
        self.log.lock().unwrap().push(UnseenEvent::Wait(ms));
        self.inner.sleep(duration)
    }

    fn schedule_timer(
        &self,
        delay: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Box<dyn TimerHandle> {
        self.inner.schedule_timer(delay, callback)
    }
}

type UnseenHarness = (
    Unseen<MockOverlayWin, LoggingClock>,
    VirtualClock,
    Arc<Mutex<Vec<UnseenEvent>>>,
    Arc<AtomicBool>,
);

fn make_unseen_harness(
    left_out: impl Fn() -> bool + Send + Sync + 'static,
    showing: impl Fn() -> bool + Send + Sync + 'static,
    timed: bool,
) -> UnseenHarness {
    let log = Arc::new(Mutex::new(Vec::new()));
    let destroyed = Arc::new(AtomicBool::new(false));
    let vclock = if timed {
        VirtualClock::timed()
    } else {
        VirtualClock::immediate()
    };
    let clock = LoggingClock {
        inner: vclock.clone(),
        log: Arc::clone(&log),
    };
    let win = MockOverlayWin {
        destroyed: Arc::clone(&destroyed),
        log: Arc::clone(&log),
    };
    let unseen = Unseen::with_clock(win, left_out, showing, clock);
    (unseen, vclock, log, destroyed)
}

// ---------------------------------------------------------------------------
// OpenSky pointer.test.js parity tests: Pointer
// ---------------------------------------------------------------------------

#[tokio::test]
async fn click_borrows_mouse_and_puts_it_back() {
    let desk = DeskHarness::new(|_, _| {}, |_| false, false);
    let state = Arc::clone(&desk.state);
    let res = desk
        .pointer
        .borrow(TARGET, fine, |p| async move {
            state.lock().unwrap().log.push(DeskEvent::Click(p.x, p.y));
            Ok("clicked")
        })
        .await;

    assert_eq!(res, Ok("clicked"));
    assert_eq!(
        desk.log(),
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Click(500, 300),
            DeskEvent::Move(10, 20),
        ]
    );
}

#[tokio::test]
async fn borrowed_mouse_rests_for_default_wheel_and_custom_durations() {
    let desk = DeskHarness::new(|_, _| {}, |_| false, true);

    let s1 = Arc::clone(&desk.state);
    desk.pointer
        .borrow(TARGET, fine, |_| async move {
            s1.lock().unwrap().log.push(DeskEvent::Input);
            Ok(())
        })
        .await
        .unwrap();

    let s2 = Arc::clone(&desk.state);
    desk.pointer
        .borrow_for_wheel(TARGET, fine, |_| async move {
            s2.lock().unwrap().log.push(DeskEvent::Input);
            Ok(())
        })
        .await
        .unwrap();

    let s3 = Arc::clone(&desk.state);
    desk.pointer
        .borrow_with_rest(TARGET, 45, fine, |_| async move {
            s3.lock().unwrap().log.push(DeskEvent::Input);
            Ok(())
        })
        .await
        .unwrap();

    let non_moves: Vec<DeskEvent> = desk
        .log()
        .into_iter()
        .filter(|ev| !matches!(ev, DeskEvent::Move(_, _)))
        .collect();
    assert_eq!(
        non_moves,
        vec![
            DeskEvent::Wait(DEFAULT_BORROW_REST_MS),
            DeskEvent::Input,
            DeskEvent::Wait(POST_ACTION_HOLD_MS),
            DeskEvent::Wait(WHEEL_REST_MS),
            DeskEvent::Input,
            DeskEvent::Wait(POST_ACTION_HOLD_MS),
            DeskEvent::Wait(45),
            DeskEvent::Input,
            DeskEvent::Wait(POST_ACTION_HOLD_MS),
        ]
    );
}

#[tokio::test]
async fn moving_hand_does_not_stop_click_and_keeps_its_movement() {
    let desk = DeskHarness::new(
        |state, _| {
            state.at = ScreenPoint::new(state.at.x + 40, state.at.y - 5);
        },
        |_| false,
        false,
    );
    let clicks = Arc::new(Mutex::new(Vec::new()));
    let clicks_ref = Arc::clone(&clicks);
    let state_ref = Arc::clone(&desk.state);

    desk.pointer
        .borrow(TARGET, fine, |p| async move {
            let actual_x = state_ref.lock().unwrap().at.x;
            clicks_ref.lock().unwrap().push((p.x, p.y, actual_x));
            Ok(())
        })
        .await
        .unwrap();

    // Corrective move re-centered the cursor on TARGET before clicking once.
    assert_eq!(*clicks.lock().unwrap(), vec![(500, 300, 500)]);
    // Post-action hand movement (+40, -5) was preserved relative to home (10, 20).
    assert_eq!(desk.cursor(), ScreenPoint::new(50, 15));
}

#[tokio::test]
async fn stop_while_mouse_is_borrowed_sends_no_click_and_gives_it_back() {
    let desk = DeskHarness::new(|_, _| {}, |_| false, false);
    let checks = Arc::new(AtomicUsize::new(0));
    let checks_ref = Arc::clone(&checks);

    let res: Result<(), PointerError> = desk
        .pointer
        .borrow(
            TARGET,
            move || {
                let n = checks_ref.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    if n == 2 {
                        Err("Cancelled".into())
                    } else {
                        Ok(())
                    }
                }
            },
            |_| async { panic!("must not click after cancellation") },
        )
        .await;

    assert_eq!(res, Err(PointerError::CheckFailed("Cancelled".into())));
    assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
}

#[tokio::test]
async fn stop_or_changed_target_during_corrective_move_prevents_input() {
    for reason in ["Cancelled", "target changed"] {
        let desk = DeskHarness::new(
            |state, _| {
                state.at.x += 1;
            },
            |_| false,
            false,
        );
        let stopped = Arc::new(AtomicBool::new(false));
        let stopped_in_move = Arc::clone(&stopped);
        *desk.pointer.driver().move_hook.lock().unwrap() = Some(Box::new(move |pt, state| {
            state.at = pt;
            state.log.push(DeskEvent::Move(pt.x, pt.y));
            if state.log.len() == 2 {
                stopped_in_move.store(true, Ordering::SeqCst);
            }
            Ok(())
        }));

        let reason_owned = reason.to_string();
        let stopped_in_check = Arc::clone(&stopped);
        let res: Result<(), PointerError> = desk
            .pointer
            .borrow(
                TARGET,
                move || {
                    let flag = stopped_in_check.load(Ordering::SeqCst);
                    let msg = reason_owned.clone();
                    async move { if flag { Err(msg) } else { Ok(()) } }
                },
                |_| async { panic!("must not dispatch input") },
            )
            .await;

        assert_eq!(res, Err(PointerError::CheckFailed(reason.into())));
        assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
    }
}

#[tokio::test]
async fn drag_starting_while_pointer_is_borrowed_releases_without_clicking() {
    let desk = DeskHarness::new(|_, _| {}, |state| state.waits > 0, false);
    desk.pointer
        .driver()
        .record_pins
        .store(true, Ordering::SeqCst);

    let res: Result<(), PointerError> = desk
        .pointer
        .borrow(TARGET, fine, |_| async {
            panic!("must not click during user drag")
        })
        .await;

    assert_eq!(res, Err(PointerError::UserTookControl));
    assert_eq!(res.unwrap_err().to_string(), USER_TOOK_CONTROL_MSG);
    assert_eq!(desk.waits(), 1);
    assert_eq!(
        desk.log(),
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Pin(500, 300),
            DeskEvent::Unpin,
            DeskEvent::Move(10, 20),
        ]
    );
}

#[tokio::test]
async fn drag_starting_during_corrective_move_releases_without_clicking() {
    let desk = DeskHarness::new(
        |state, _| {
            state.at.x += 3;
        },
        |state| {
            state
                .log
                .iter()
                .filter(|ev| matches!(ev, DeskEvent::Move(_, _)))
                .count()
                >= 2
        },
        false,
    );
    desk.pointer
        .driver()
        .record_pins
        .store(true, Ordering::SeqCst);

    let res: Result<(), PointerError> = desk
        .pointer
        .borrow(TARGET, fine, |_| async {
            panic!("must not click when drag starts during corrective move")
        })
        .await;

    assert_eq!(res, Err(PointerError::UserTookControl));
    assert!(!desk.state.lock().unwrap().pinned);
    assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
    assert_eq!(
        desk.log(),
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Pin(500, 300),
            DeskEvent::Move(500, 300),
            DeskEvent::Unpin,
            DeskEvent::Move(10, 20),
        ]
    );
}

#[tokio::test]
async fn failed_click_is_not_repeated_and_mouse_still_goes_back() {
    let desk = DeskHarness::new(|_, _| {}, |_| false, false);
    let clicks = Arc::new(AtomicUsize::new(0));
    let clicks_ref = Arc::clone(&clicks);

    let res: Result<(), PointerError> = desk
        .pointer
        .borrow(TARGET, fine, |_| async move {
            clicks_ref.fetch_add(1, Ordering::SeqCst);
            Err("blocked".into())
        })
        .await;

    assert_eq!(res, Err(PointerError::Action("blocked".into())));
    assert_eq!(clicks.load(Ordering::SeqCst), 1);
    assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
}

#[tokio::test]
async fn click_opening_admin_window_still_succeeds_if_restore_move_blocked() {
    let desk = DeskHarness::new(|_, _| {}, |_| false, false);
    let clicks = Arc::new(AtomicUsize::new(0));
    let clicks_in_move = Arc::clone(&clicks);
    *desk.pointer.driver().move_hook.lock().unwrap() = Some(Box::new(move |pt, state| {
        if clicks_in_move.load(Ordering::SeqCst) > 0 {
            return Err(WINDOWS_BLOCKED_INPUT_MSG.into());
        }
        state.at = pt;
        state.log.push(DeskEvent::Move(pt.x, pt.y));
        Ok(())
    }));

    let clicks_in_act = Arc::clone(&clicks);
    desk.pointer
        .borrow(TARGET, fine, |_| async move {
            clicks_in_act.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(clicks.load(Ordering::SeqCst), 1);

    // Without a click, a blocked initial move still propagates the driver error.
    let second = desk
        .pointer
        .borrow(TARGET, fine, |_| async { Ok(()) })
        .await;
    assert_eq!(
        second,
        Err(PointerError::Driver(WINDOWS_BLOCKED_INPUT_MSG.into()))
    );
}

#[tokio::test]
async fn windows_pin_holds_target_and_always_lets_go() {
    for fails in [false, true] {
        let desk = DeskHarness::new(|_, _| {}, |_| false, false);
        desk.pointer
            .driver()
            .record_pins
            .store(true, Ordering::SeqCst);
        let state_ref = Arc::clone(&desk.state);
        let _ = desk
            .pointer
            .borrow(TARGET, fine, move |p| async move {
                state_ref
                    .lock()
                    .unwrap()
                    .log
                    .push(DeskEvent::Click(p.x, p.y));
                if fails { Err("blocked".into()) } else { Ok(()) }
            })
            .await;

        assert_eq!(
            desk.log(),
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Pin(500, 300),
                DeskEvent::Click(500, 300),
                DeskEvent::Unpin,
                DeskEvent::Move(10, 20),
            ]
        );
        assert!(!desk.state.lock().unwrap().pinned);
    }

    // If `pin` itself fails after the initial move, `unpin` and restore still execute.
    let pin_fail = DeskHarness::new(|_, _| {}, |_| false, false);
    pin_fail
        .pointer
        .driver()
        .record_pins
        .store(true, Ordering::SeqCst);
    pin_fail
        .pointer
        .driver()
        .fail_pin
        .store(true, Ordering::SeqCst);

    let err = pin_fail
        .pointer
        .borrow(TARGET, fine, |_| async { Ok(()) })
        .await;
    assert_eq!(err, Err(PointerError::Driver(TARGET_CHANGED_MSG.into())));
    assert_eq!(
        pin_fail.log(),
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Pin(500, 300),
            DeskEvent::Unpin,
            DeskEvent::Move(10, 20),
        ]
    );
}

#[tokio::test]
async fn late_cursor_position_far_or_near_never_throws_mouse_across_screen() {
    for target in [TARGET, ScreenPoint::new(90, 60)] {
        let state = Arc::new(Mutex::new(DeskState {
            at: ScreenPoint::new(10, 20),
            log: Vec::new(),
            waits: 0,
            pinned: false,
        }));
        let driver = MockDriver {
            state: Arc::clone(&state),
            pressing_fn: Box::new(|_| false),
            move_hook: Mutex::new(None),
            record_pins: AtomicBool::new(false),
            fail_pin: AtomicBool::new(false),
        };
        // Stale OS cursor readback always reports the original home coordinate.
        let pointer = Pointer::with_clock(
            driver,
            || Ok(ScreenPoint::new(10, 20)),
            VirtualClock::immediate(),
        );
        pointer
            .borrow(target, fine, |_| async { Ok(()) })
            .await
            .unwrap();

        assert_eq!(
            state.lock().unwrap().log.last().cloned(),
            Some(DeskEvent::Move(10, 20))
        );
    }
}

#[tokio::test]
async fn free_waits_for_drag_to_end_and_gives_up_without_touching_mouse() {
    let desk = DeskHarness::new(|_, _| {}, |state| state.waits < 3, false);
    let state_ref = Arc::clone(&desk.state);
    desk.pointer
        .borrow(TARGET, fine, move |p| async move {
            state_ref
                .lock()
                .unwrap()
                .log
                .push(DeskEvent::Click(p.x, p.y));
            Ok(())
        })
        .await
        .unwrap();
    // 3 drag polls + 1 pre-action rest + 1 post-action hold = 5 waits.
    assert_eq!(desk.waits(), 5);

    let stuck = DeskHarness::new(|_, _| {}, |_| true, false);
    let err: Result<(), PointerError> = stuck
        .pointer
        .borrow(TARGET, fine, |_| async {
            panic!("must not click while drag remains stuck")
        })
        .await;
    assert_eq!(err, Err(PointerError::UserTookControl));
    assert_eq!(stuck.waits(), FREE_POLL_LIMIT);
    assert_eq!(
        stuck.pointer.clock().recorded_sleeps_ms(),
        vec![FREE_POLL_INTERVAL_MS; FREE_POLL_LIMIT]
    );
    assert!(stuck.log().is_empty());
}

#[tokio::test]
async fn free_aborts_immediately_when_check_fails_during_drag_wait() {
    let desk = DeskHarness::new(|_, _| {}, |_| true, false);
    let checks = Arc::new(AtomicUsize::new(0));
    let checks_ref = Arc::clone(&checks);

    let err = desk
        .pointer
        .free(move || {
            let n = checks_ref.fetch_add(1, Ordering::SeqCst) + 1;
            async move {
                if n == 4 {
                    Err("Cancelled".into())
                } else {
                    Ok(())
                }
            }
        })
        .await;

    assert_eq!(err, Err(PointerError::CheckFailed("Cancelled".into())));
    assert_eq!(desk.waits(), 3);
    assert!(desk.log().is_empty());
}

// ---------------------------------------------------------------------------
// OpenSky pointer.test.js parity tests: Unseen
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unseen_fades_pointer_where_windows_cannot_exclude_and_lingers_300ms() {
    // Hidden overlay neither fades nor waits.
    let (hidden, _, hidden_log, _) = make_unseen_harness(|| false, || false, false);
    let hidden_log_ref = Arc::clone(&hidden_log);
    let pic: Result<&str, &str> = hidden
        .read(|| async move {
            hidden_log_ref.lock().unwrap().push(UnseenEvent::Read);
            Ok("picture")
        })
        .await;
    assert_eq!(pic, Ok("picture"));
    assert_eq!(*hidden_log.lock().unwrap(), vec![UnseenEvent::Read]);

    // Destroyed overlay neither fades nor waits.
    let (dead, _, dead_log, dead_flag) = make_unseen_harness(|| false, || true, false);
    dead_flag.store(true, Ordering::SeqCst);
    let dead_log_ref = Arc::clone(&dead_log);
    let pic: Result<&str, &str> = dead
        .read(|| async move {
            dead_log_ref.lock().unwrap().push(UnseenEvent::Read);
            Ok("picture")
        })
        .await;
    assert_eq!(pic, Ok("picture"));
    assert_eq!(*dead_log.lock().unwrap(), vec![UnseenEvent::Read]);

    // Visible Windows 10 overlay (`left_out == false`):
    let (unseen, clock, log, _) = make_unseen_harness(|| false, || true, false);
    let read_pic = || {
        let log_ref = Arc::clone(&log);
        async move {
            log_ref.lock().unwrap().push(UnseenEvent::Read);
            Ok::<&str, &str>("picture")
        }
    };

    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    assert!(unseen.is_faded_out());
    assert_eq!(unseen.active_readers(), 0);
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
        ]
    );

    // A follow-up picture 250 ms later reuses the fade and resets the 300 ms linger timer.
    clock.advance_ms(250);
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    clock.advance_ms(250);
    assert!(unseen.is_faded_out());
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![UnseenEvent::Read]
    );
    clock.advance_ms(50);
    assert!(!unseen.is_faded_out());
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![UnseenEvent::Opacity(100)]
    );

    // `show()` restores immediately (idempotently), cancels linger, and next read fades again.
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    unseen.show();
    unseen.show();
    assert!(!unseen.is_faded_out());
    clock.advance_ms(UNSEEN_LINGER_MS);
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
            UnseenEvent::Opacity(100),
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
        ]
    );
}

#[tokio::test]
async fn unseen_concurrent_reads_share_fade_and_ignore_mid_flight_show() {
    let (unseen, clock, log, _) = make_unseen_harness(|| false, || true, true);

    let mut failed_fut = Box::pin(unseen.read(|| async { Err::<&str, &str>("no screen") }));
    let log_for_ok = Arc::clone(&log);
    let mut ok_fut = Box::pin(unseen.read(|| async move {
        log_for_ok.lock().unwrap().push(UnseenEvent::Read);
        Ok::<&str, &str>("picture")
    }));

    tokio::select! {
        biased;
        _ = &mut failed_fut => panic!("must wait for picture lag"),
        _ = std::future::ready(()) => {}
    }
    tokio::select! {
        biased;
        _ = &mut ok_fut => panic!("must wait for picture lag"),
        _ = std::future::ready(()) => {}
    }

    assert_eq!(unseen.active_readers(), 2);
    unseen.show();
    assert!(unseen.is_faded_out());

    clock.advance_ms(PICTURE_LAG_MS);
    assert_eq!(failed_fut.await, Err("no screen"));
    assert_eq!(unseen.active_readers(), 1);
    assert_eq!(ok_fut.await, Ok("picture"));
    assert_eq!(unseen.active_readers(), 0);

    clock.advance_ms(UNSEEN_LINGER_MS - 1);
    assert!(unseen.is_faded_out());
    clock.advance_ms(1);
    assert!(!unseen.is_faded_out());
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
            UnseenEvent::Opacity(100),
        ]
    );
}

#[tokio::test]
async fn unseen_skips_wait_when_windows_excludes_pointer_except_after_leave() {
    let shown = Arc::new(AtomicBool::new(false));
    let shown_left = Arc::clone(&shown);
    let shown_vis = Arc::clone(&shown);
    let (unseen, _, log, _) = make_unseen_harness(
        move || shown_left.load(Ordering::SeqCst),
        move || shown_vis.load(Ordering::SeqCst),
        false,
    );
    let read_pic = || {
        let log_ref = Arc::clone(&log);
        async move {
            log_ref.lock().unwrap().push(UnseenEvent::Read);
            Ok::<&str, &str>("picture")
        }
    };

    // Initially hidden: `left_out` returns false while hidden and must not be cached.
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    shown.store(true, Ordering::SeqCst);
    for _ in 0..3 {
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    }
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![
            UnseenEvent::Read,
            UnseenEvent::Read,
            UnseenEvent::Read,
            UnseenEvent::Read,
        ]
    );

    // `leave()` forces exactly one `PICTURE_LAG_MS` settle wait on the next capture.
    unseen.leave();
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    assert_eq!(unseen.read(read_pic).await, Ok("picture"));
    assert_eq!(
        std::mem::take(&mut *log.lock().unwrap()),
        vec![
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
            UnseenEvent::Read,
        ]
    );
}

// ---------------------------------------------------------------------------
// Cancellation safety, lifecycle, and coordinate-transform invariants
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pointer_to_screen_mapper_scales_moves_pins_and_restored_point() {
    let state = Arc::new(Mutex::new(DeskState {
        at: ScreenPoint::new(10, 20),
        log: Vec::new(),
        waits: 0,
        pinned: false,
    }));
    let driver = MockDriver {
        state: Arc::clone(&state),
        pressing_fn: Box::new(|_| false),
        move_hook: Mutex::new(Some(Box::new(|screen_pt, st| {
            st.at = ScreenPoint::new(screen_pt.x / 2, screen_pt.y / 2);
            st.log.push(DeskEvent::Move(screen_pt.x, screen_pt.y));
            Ok(())
        }))),
        record_pins: AtomicBool::new(true),
        fail_pin: AtomicBool::new(false),
    };
    let cursor_state = Arc::clone(&state);
    let pointer = Pointer::with_clock(
        driver,
        move || Ok(cursor_state.lock().unwrap().at),
        VirtualClock::immediate(),
    )
    .with_to_screen(|pt| ScreenPoint::new(pt.x * 2, pt.y * 2));

    assert_eq!(pointer.cursor_pos(), Ok(ScreenPoint::new(10, 20)));
    assert_eq!(
        pointer.to_screen_point(ScreenPoint::new(125, 75)),
        ScreenPoint::new(250, 150)
    );

    let cloned = pointer.clone();
    let placed = cloned
        .borrow(ScreenPoint::new(250, 150), fine, |place| async move {
            Ok(place)
        })
        .await
        .unwrap();

    assert_eq!(placed, ScreenPoint::new(500, 300));
    assert_eq!(
        state.lock().unwrap().log,
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Pin(500, 300),
            DeskEvent::Unpin,
            DeskEvent::Move(20, 40),
        ]
    );
}

#[tokio::test]
async fn pointer_cursor_query_error_before_move_fails_without_touching_driver() {
    let state = Arc::new(Mutex::new(DeskState {
        at: ScreenPoint::new(10, 20),
        log: Vec::new(),
        waits: 0,
        pinned: false,
    }));
    let driver = MockDriver {
        state: Arc::clone(&state),
        pressing_fn: Box::new(|_| false),
        move_hook: Mutex::new(None),
        record_pins: AtomicBool::new(true),
        fail_pin: AtomicBool::new(false),
    };
    let pointer = Pointer::with_clock(
        driver,
        || Err(TARGET_CHANGED_MSG.into()),
        VirtualClock::immediate(),
    );

    assert_eq!(
        pointer.cursor_pos(),
        Err(PointerError::Driver(TARGET_CHANGED_MSG.into()))
    );
    let res = pointer.borrow(TARGET, fine, |_| async { Ok(()) }).await;
    assert_eq!(res, Err(PointerError::Driver(TARGET_CHANGED_MSG.into())));
    assert!(state.lock().unwrap().log.is_empty());
}

#[tokio::test]
async fn dropping_borrow_future_mid_await_unpins_and_restores_cursor() {
    let state = Arc::new(Mutex::new(DeskState {
        at: ScreenPoint::new(25, 35),
        log: Vec::new(),
        waits: 0,
        pinned: false,
    }));
    let clock = VirtualClock::timed();
    let driver = MockDriver {
        state: Arc::clone(&state),
        pressing_fn: Box::new(|_| false),
        move_hook: Mutex::new(None),
        record_pins: AtomicBool::new(true),
        fail_pin: AtomicBool::new(false),
    };
    let cursor_state = Arc::clone(&state);
    let pointer = Pointer::with_clock(driver, move || Ok(cursor_state.lock().unwrap().at), clock);

    {
        let mut fut = Box::pin(pointer.borrow(TARGET, fine, |_| async { Ok(()) }));
        tokio::select! {
            biased;
            _ = &mut fut => panic!("timed clock should suspend"),
            _ = std::future::ready(()) => {}
        }
        assert!(state.lock().unwrap().pinned);
        assert_eq!(state.lock().unwrap().at, TARGET);
    }

    let guard = state.lock().unwrap();
    assert!(!guard.pinned);
    assert_eq!(guard.at, ScreenPoint::new(25, 35));
    assert_eq!(
        guard.log,
        vec![
            DeskEvent::Move(500, 300),
            DeskEvent::Pin(500, 300),
            DeskEvent::Unpin,
            DeskEvent::Move(25, 35),
        ]
    );
}

#[tokio::test]
async fn unseen_cancelled_read_decrements_readers_and_restores_opacity() {
    let (unseen, clock, log, _) = make_unseen_harness(|| false, || true, true);

    {
        let mut fut = Box::pin(unseen.read(|| async { Ok::<_, ()>("picture") }));
        tokio::select! {
            biased;
            _ = &mut fut => panic!("timed clock should suspend"),
            _ = std::future::ready(()) => {}
        }
        assert_eq!(unseen.active_readers(), 1);
        assert!(unseen.is_faded_out());
    }

    assert_eq!(unseen.active_readers(), 0);
    clock.advance_ms(UNSEEN_LINGER_MS);
    assert!(!unseen.is_faded_out());
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Opacity(100),
        ]
    );
}

#[tokio::test]
async fn unseen_destroyed_window_during_linger_skips_restore_opacity_call() {
    let (unseen, clock, log, destroyed) = make_unseen_harness(|| false, || true, false);
    let log_ref = Arc::clone(&log);
    let res: Result<(), ()> = unseen
        .read(|| async move {
            log_ref.lock().unwrap().push(UnseenEvent::Read);
            Ok(())
        })
        .await;
    assert_eq!(res, Ok(()));
    assert!(unseen.is_faded_out());

    destroyed.store(true, Ordering::SeqCst);
    clock.advance_ms(UNSEEN_LINGER_MS);
    assert!(!unseen.is_faded_out());
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Wait(PICTURE_LAG_MS),
            UnseenEvent::Read,
        ]
    );
}

#[tokio::test]
async fn tokio_clock_drives_unseen_linger_end_to_end() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let win = MockOverlayWin {
        destroyed: Arc::new(AtomicBool::new(false)),
        log: Arc::clone(&log),
    };
    let unseen = Unseen::with_timings(win, || false, || true, TokioClock::new(), 5, 15);
    let log_read = Arc::clone(&log);
    let out = unseen
        .read(|| async move {
            log_read.lock().unwrap().push(UnseenEvent::Read);
            Ok::<_, ()>(77)
        })
        .await;
    assert_eq!(out, Ok(77));
    assert!(unseen.is_faded_out());

    tokio::time::sleep(Duration::from_millis(60)).await;
    assert!(!unseen.is_faded_out());
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            UnseenEvent::Opacity(0),
            UnseenEvent::Read,
            UnseenEvent::Opacity(100),
        ]
    );
}

// ---------------------------------------------------------------------------
// Pure-Rust geometry, grid mapping, hand delta, bounds validation, & constants
// ---------------------------------------------------------------------------

#[test]
fn constants_and_pointer_error_to_win_error_conversions() {
    assert_eq!(WHEEL_REST_MS, 100);
    assert_eq!(DEFAULT_BORROW_REST_MS, 15);
    assert_eq!(POST_ACTION_HOLD_MS, 30);
    assert_eq!(FREE_POLL_LIMIT, 100);
    assert_eq!(FREE_POLL_INTERVAL_MS, 50);
    assert_eq!(MAX_HAND_DELTA_PX, 200.0);
    assert_eq!(MAX_HAND_DELTA_SQ, 40_000);
    assert_eq!(PICTURE_LAG_MS, 120);
    assert_eq!(UNSEEN_LINGER_MS, 300);
    assert_eq!(GRID_SCALE, 1_000);
    assert_eq!(WDA_EXCLUDE_FROM_CAPTURE_AFFINITY, 0x0000_0011);

    assert!(matches!(
        WinError::from(PointerError::UserTookControl),
        WinError::Aborted(ref msg) if msg == USER_TOOK_CONTROL_MSG
    ));
    assert!(matches!(
        WinError::from(PointerError::CheckFailed("Cancelled".into())),
        WinError::Aborted(ref msg) if msg == "Cancelled"
    ));
    assert!(matches!(
        WinError::from(PointerError::Driver(WINDOWS_BLOCKED_INPUT_MSG.into())),
        WinError::Os(ref msg) if msg == WINDOWS_BLOCKED_INPUT_MSG
    ));
    assert!(matches!(
        WinError::from(PointerError::Action("click failed".into())),
        WinError::Os(ref msg) if msg == "click failed"
    ));
}

#[test]
fn screen_point_delta_and_bounds_geometry_and_serde() {
    let a = ScreenPoint::from((3, 4));
    let b = ScreenPoint::from([6, 8]);
    assert_eq!(<(i32, i32)>::from(a), (3, 4));
    assert_eq!(<[i32; 2]>::from(b), [6, 8]);
    assert_eq!(a.distance_sq(b), 25);
    assert!((a.distance_to(b) - 5.0).abs() < 1e-12);

    let delta = ScreenDelta::new(-3, 4);
    assert_eq!(ScreenDelta::ZERO, ScreenDelta::new(0, 0));
    assert_eq!(delta.hypot_sq(), 25);
    assert!((delta.hypot() - 5.0).abs() < 1e-12);

    let bounds = DisplayBounds::new(-1920, 0, 1920, 1080);
    assert!(bounds.contains(ScreenPoint::new(-1920, 0)));
    assert!(bounds.contains(ScreenPoint::new(-1, 1079)));
    assert!(!bounds.contains(ScreenPoint::new(0, 0)));
    assert!(!bounds.contains(ScreenPoint::new(-1920, 1080)));
    assert!(!DisplayBounds::new(0, 0, 0, 1080).contains(ScreenPoint::new(0, 0)));
    assert!(!DisplayBounds::new(0, 0, 1920, 0).contains(ScreenPoint::new(0, 0)));

    let rect = CaptureRect::from(bounds);
    assert_eq!(DisplayBounds::from(rect), bounds);

    let pt_json = serde_json::to_string(&a).unwrap();
    assert_eq!(serde_json::from_str::<ScreenPoint>(&pt_json).unwrap(), a);
    let bounds_json = serde_json::to_string(&bounds).unwrap();
    assert_eq!(
        serde_json::from_str::<DisplayBounds>(&bounds_json).unwrap(),
        bounds
    );
}

#[test]
fn grid_offset_and_grid_point_edge_cases_and_multi_monitor_bounds() {
    assert_eq!(grid_offset(0, 1920), 0);
    assert_eq!(grid_offset(500, 1920), 960);
    assert_eq!(grid_offset(1000, 1920), 1919);
    assert_eq!(grid_offset(1000, 1), 0);
    assert_eq!(grid_offset(500, 0), 0);
    // Exact half-toward-+inf rounding: (1 * 500 + 500) / 1000 = 1.
    assert_eq!(grid_offset(1, 500), 1);

    let left_monitor = DisplayBounds::new(-2560, -720, 2560, 1440);
    let right_monitor = DisplayBounds::new(0, -720, 1920, 1440);
    for bounds in [left_monitor, right_monitor] {
        assert_eq!(
            grid_point(bounds, ScreenPoint::new(0, 0)),
            ScreenPoint::new(bounds.x, bounds.y)
        );
        assert_eq!(
            grid_point(bounds, ScreenPoint::new(GRID_SCALE, GRID_SCALE)),
            ScreenPoint::new(
                bounds.x + bounds.width as i32 - 1,
                bounds.y + bounds.height as i32 - 1
            )
        );
        for gx in (0..=GRID_SCALE).step_by(25) {
            for gy in (0..=GRID_SCALE).step_by(25) {
                let pt = grid_point(bounds, ScreenPoint::new(gx, gy));
                assert!(
                    bounds.contains(pt),
                    "grid ({gx}, {gy}) escaped {bounds:?} -> {pt:?}"
                );
            }
        }
    }

    // Left monitor's grid 1000 never spills onto right monitor's pixel 0.
    let left_edge = grid_point(left_monitor, ScreenPoint::new(1000, 500));
    assert!(left_monitor.contains(left_edge));
    assert!(!right_monitor.contains(left_edge));

    // Clamped variant keeps out-of-range coordinates inside bounds.
    let primary = DisplayBounds::new(0, 0, 1920, 1080);
    assert_eq!(
        grid_point_clamped(primary, ScreenPoint::new(-500, 2000)),
        ScreenPoint::new(0, 1079)
    );
    assert_eq!(
        grid_point_clamped(primary, ScreenPoint::new(1500, -10)),
        ScreenPoint::new(1919, 0)
    );
}

#[test]
fn hand_delta_and_restored_point_boundaries_and_overflow_safety() {
    let home = ScreenPoint::new(100, 100);
    let target = ScreenPoint::new(500, 300);

    // Exact 200 px Euclidean radius is accepted.
    assert_eq!(
        compute_hand_delta(home, target, ScreenPoint::new(700, 300)),
        ScreenDelta::new(200, 0)
    );
    assert_eq!(
        compute_hand_delta(home, target, ScreenPoint::new(300, 300)),
        ScreenDelta::new(-200, 0)
    );
    assert_eq!(
        compute_hand_delta(home, target, ScreenPoint::new(620, 460)),
        ScreenDelta::new(120, 160)
    );
    assert_eq!(
        compute_restored_point(home, target, ScreenPoint::new(620, 460)),
        ScreenPoint::new(220, 260)
    );

    // > 200 px radius (40,001 > 40,000) is zeroed.
    assert_eq!(
        compute_hand_delta(home, target, ScreenPoint::new(700, 301)),
        ScreenDelta::ZERO
    );
    assert_eq!(
        compute_restored_point(home, target, ScreenPoint::new(700, 301)),
        home
    );

    // Stale `now == home` within 200 px is zeroed.
    assert_eq!(
        compute_hand_delta(home, ScreenPoint::new(150, 140), home),
        ScreenDelta::ZERO
    );

    // Extreme i32 coordinates clamp safely without overflow.
    assert_eq!(
        compute_restored_point(
            ScreenPoint::new(i32::MAX, i32::MIN),
            ScreenPoint::new(0, 0),
            ScreenPoint::new(10, -10),
        ),
        ScreenPoint::new(i32::MAX, i32::MIN)
    );
}

#[test]
fn validate_monitor_bounds_match_tolerance_and_fail_closed_cases() {
    let actual = DisplayBounds::new(-2560, 0, 2560, 1440);

    // 150% DPI -> ceil(1.5) == 2 px tolerance on every edge.
    assert_eq!(
        validate_monitor_bounds_match(DisplayBounds::new(-2558, -2, 2562, 1438), actual, 1.5),
        Ok(actual)
    );
    // 3 px off on any single axis fails closed with DISPLAY_CHANGED_MSG.
    for bad in [
        DisplayBounds::new(-2557, 0, 2560, 1440),
        DisplayBounds::new(-2560, 3, 2560, 1440),
        DisplayBounds::new(-2560, 0, 2563, 1440),
        DisplayBounds::new(-2560, 0, 2560, 1437),
    ] {
        assert_eq!(
            validate_monitor_bounds_match(bad, actual, 1.5),
            Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
        );
    }

    // Invalid scale factors sanitize to 1 px tolerance.
    for scale in [0.0, -2.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            validate_monitor_bounds_match(DisplayBounds::new(-2559, 1, 2561, 1439), actual, scale),
            Ok(actual)
        );
        assert_eq!(
            validate_monitor_bounds_match(DisplayBounds::new(-2558, 0, 2560, 1440), actual, scale),
            Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
        );
    }

    // Zero-dimension monitor fails closed.
    assert_eq!(
        validate_monitor_bounds_match(
            DisplayBounds::new(0, 0, 0, 1080),
            DisplayBounds::new(0, 0, 0, 1080),
            1.0
        ),
        Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
    );
}

#[test]
fn virtual_clock_orders_timers_chronologically_and_honors_cancellation() {
    let clock = VirtualClock::timed();
    let fired = Arc::new(Mutex::new(Vec::new()));

    let f1 = Arc::clone(&fired);
    let _t1 = clock.schedule_timer(
        Duration::from_millis(50),
        Box::new(move || f1.lock().unwrap().push("t50_a")),
    );
    let f2 = Arc::clone(&fired);
    let t_cancel = clock.schedule_timer(
        Duration::from_millis(25),
        Box::new(move || f2.lock().unwrap().push("cancelled")),
    );
    let f3 = Arc::clone(&fired);
    let _t3 = clock.schedule_timer(
        Duration::from_millis(50),
        Box::new(move || f3.lock().unwrap().push("t50_b")),
    );
    let f4 = Arc::clone(&fired);
    let _t4 = clock.schedule_timer(
        Duration::from_millis(10),
        Box::new(move || f4.lock().unwrap().push("t10")),
    );

    t_cancel.cancel();
    clock.advance_ms(100);

    assert_eq!(clock.now_ms(), 100);
    assert_eq!(*fired.lock().unwrap(), vec!["t10", "t50_a", "t50_b"]);
}

#[test]
fn win32_null_hwnd_and_unpinned_driver_guards() {
    let null_win = Win32OverlayWindow::new(0);
    assert_eq!(null_win.hwnd(), 0);
    assert!(null_win.is_destroyed());
    null_win.set_opacity(0.0);
    null_win.set_opacity(1.0);

    assert!(!is_window_left_out_of_capture(0));
    assert!(!enable_window_capture_exclusion(0));

    let driver = Win32PointerDriver::new();
    assert!(!driver.is_pinned());
    driver.unpin();
    assert_eq!(driver.verify_pinned_cursor(ScreenPoint::new(0, 0)), Ok(()));

    assert_eq!(
        query_monitor_physical_bounds(DisplayBounds::new(0, 0, 0, 1080), 1.0),
        Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
    );
}
