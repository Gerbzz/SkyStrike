//! Pure-Rust Wave 2 integration tests for `skystrike_win::os_input_guard` and
//! `skystrike_win::os_target_check`, ported against `opensky/test/input-guard.test.js` and
//! extended with SkyStrike physical-vs-injected takeover and pre-click stability invariants.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
use std::time::Duration;

use skystrike_win::WinError;
use skystrike_win::capture::CaptureRect;
use skystrike_win::hooks::{InputOrigin, SKYSTRIKE_EXTRA_INFO};
use skystrike_win::os_input_guard::{
    ESCAPE_REMAPPER_WINDOW_MS, FOREGROUND_SETTLE_TIMEOUT_MS, GAMEPAD_VK_FIRST, GAMEPAD_VK_LAST,
    GuardActionPhase, HandsAllowance, IDLE_KEYS, InputGuardError, LogicalPoint,
    MOUSEEVENTF_MOVE_VIRTUAL_ABSOLUTE, OsInputGuard, OtherInjectedPolicy, PixelPoint, PointerMode,
    PressCounter, RELEASE_TIMEOUT_MS, StrokeCounter, TakeoverReason, TakeoverVerdict,
    VK_SCAN_END_EXCLUSIVE, VK_SCAN_START, WIN64_INPUT_STRUCT_SIZE, WindowsKeyboard,
    align_windows_pointer, classify_keyboard_hook_event, classify_mouse_hook_event,
    encode_virtual_desktop_step, is_idle_key, is_passing_window_class, mac_text,
    moved_during_action, moved_during_action_str, normalize_windows_newlines, pointer_mode,
    type_windows_text, wait_for_approval_release, wait_for_enter_release, wait_for_foreground,
    wait_for_skystrike_approval_release, watch_movement, windows_click_bytes,
    windows_click_records, windows_click_tagged_bytes, windows_keys, windows_typing,
};
use skystrike_win::os_target_check::{
    BgraFrame, BgraFrameRef, BoundTargetControl, CALM_MAX_POLLS, CALM_SETTLE_TIMEOUT_MS,
    CLICK_PATCH_HEIGHT, CLICK_PATCH_WIDTH, CalmStepOutcome, CalmTargetSettler,
    ControlIdentityCheck, FocusFieldInfo, FocusSnapshot, HoverBaselineCache, KeyAreaDecision,
    LABEL_IDLE_TIMEOUT_MS, LABEL_READ_TIMEOUT_MS, LabelAbortSignal, LabelPool, LabelPoolConfig,
    LabelWorkerFactory, LabelWorkerInstance, LabelWorkerJob, LabelWorkerSink, MovementAnalyzer,
    MovementPoll, NormPoint, NormRect, OCR_END_OF_LINE_FLAG, OcrWord, OcrWordRect, PixelRect,
    PointTargetQuery, PreClickCheckInput, RECHECK_POLL_DELAY_MS, TargetCheckVerdict,
    TargetStaleReason, TargetStepKind, came_forward_spot_area, clean_label_tokens,
    evaluate_lively_surface_safety, evaluate_pre_click_target, inside_control_box,
    is_within_click_landing_zone, left_text_in_area, mask_bgra_local_contrast, match_label,
    parse_point_target, patch_matches_target, place_of_target, resolve_key_area,
    small_change_in_area, snapshot_click_patch_from_frame, validate_label_frame_dimensions,
    wait_until_target_calm_with,
};

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    fn noop(_: *const ()) {}
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VTABLE)
    }
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(fut);
    match Pin::as_mut(&mut fut).poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("deterministic test future unexpectedly returned Pending"),
    }
}

const fn lpt(x: i32, y: i32) -> LogicalPoint {
    LogicalPoint::new(x as f64, y as f64)
}

const fn ppt(x: i32, y: i32) -> PixelPoint {
    PixelPoint::new(x, y)
}

fn make_word(
    text: &str,
    confidence: f32,
    eol: bool,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
) -> OcrWord {
    OcrWord {
        text: text.to_string(),
        confidence,
        flags: if eol { OCR_END_OF_LINE_FLAG } else { 0 },
        rect: OcrWordRect {
            left,
            top,
            right,
            bottom,
        },
    }
}

fn solid_frame(w: u32, h: u32, b: u8, g: u8, r: u8) -> BgraFrame {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in data.as_chunks_mut::<4>().0 {
        px[0] = b;
        px[1] = g;
        px[2] = r;
        px[3] = 255;
    }
    BgraFrame {
        width: w,
        height: h,
        data,
    }
}

fn paint_rect(frame: &mut BgraFrame, x0: u32, y0: u32, w: u32, h: u32, bgra_color: [u8; 4]) {
    for y in y0..(y0 + h).min(frame.height) {
        for x in x0..(x0 + w).min(frame.width) {
            let idx = ((y * frame.width + x) as usize) * 4;
            frame.data[idx..idx + 4].copy_from_slice(&bgra_color);
        }
    }
}

fn run_release_samples(
    mode: ReleaseGateMode,
    samples: &[&[u16]],
    interrupt_at: Option<usize>,
    abort_at: Option<usize>,
) -> (Result<(), InputGuardError>, u64) {
    let index = Cell::new(0usize);
    let elapsed = Cell::new(0u64);
    let aborted = Cell::new(false);

    let held = |key: u16| -> i16 {
        let idx = index.get().min(samples.len() - 1);
        if samples[idx].contains(&key) {
            -32768
        } else {
            0
        }
    };
    let on_abort = || aborted.get();
    let on_interrupt = || Some(index.get()) == interrupt_at;
    let on_ready = || true;
    let on_delay = |ms: u64| {
        elapsed.set(elapsed.get() + ms);
        let next = index.get() + 1;
        index.set(next);
        if Some(next) == abort_at {
            aborted.set(true);
        }
        std::future::ready(())
    };
    let now = || elapsed.get();

    let res = match mode {
        ReleaseGateMode::Approval => block_on_ready(wait_for_approval_release(
            held,
            on_abort,
            on_interrupt,
            on_ready,
            on_delay,
            now,
        )),
        ReleaseGateMode::SkyStrikeApproval => block_on_ready(wait_for_skystrike_approval_release(
            held,
            on_abort,
            on_interrupt,
            on_ready,
            on_delay,
            now,
        )),
        ReleaseGateMode::Enter(custom) => block_on_ready(wait_for_enter_release(
            held,
            custom,
            on_abort,
            on_interrupt,
            on_ready,
            on_delay,
            now,
        )),
    };
    (res, elapsed.get())
}

#[derive(Clone, Copy)]
enum ReleaseGateMode<'a> {
    Approval,
    SkyStrikeApproval,
    Enter(Option<&'a [u16]>),
}

// ---------------------------------------------------------------------------
// Part 1: skystrike_win::os_input_guard (opensky/test/input-guard.test.js)
// ---------------------------------------------------------------------------

#[test]
fn windows_gamepad_state_cannot_masquerade_as_typing_or_mask_real_keys() {
    let held = RefCell::new(BTreeSet::<u16>::new());
    let state = |vk: u16| -> i16 {
        if held.borrow().contains(&vk) {
            -32768
        } else {
            0
        }
    };

    for vk in GAMEPAD_VK_FIRST..=GAMEPAD_VK_LAST {
        held.borrow_mut().insert(vk);
    }
    assert!(!windows_typing(state));
    assert!(windows_keys(state).is_empty());

    // Keys outside the scan range [8..223) must not register as keyboard typing.
    for out_of_range in [1u16, 2, 7, VK_SCAN_END_EXCLUSIVE, 255] {
        held.borrow_mut().insert(out_of_range);
        assert!(!windows_typing(state));
        assert!(windows_keys(state).is_empty());
        held.borrow_mut().remove(&out_of_range);
    }

    for key in [VK_SCAN_START, 13, 16, 27, 65, 0xC0, 0xDB, 0xDE] {
        held.borrow_mut().insert(key);
        assert!(windows_typing(state));
        assert_eq!(windows_keys(state), vec![key]);
        held.borrow_mut().remove(&key);
    }

    // Positive bit-0 ("pressed since last query, now released") is not currently held typing.
    assert!(!windows_typing(|_| 1));
}

#[test]
fn windows_click_carries_exact_position_across_multi_monitor_virtual_desktop() {
    // Two displays side by side, the first left of the primary display.
    let area = [-1920, 0, 4480, 1440];
    for (x, y) in [(0, 0), (-1920, 1439), (1279, 719), (2559, 1)] {
        let events = windows_click_bytes(ppt(x, y), area, 2, 2).expect("valid click encoding");
        assert_eq!(events.len(), 5 * WIN64_INPUT_STRUCT_SIZE);

        let flags: Vec<u32> = (0..5)
            .map(|i| {
                let off = i * WIN64_INPUT_STRUCT_SIZE + 20;
                u32::from_le_bytes(events[off..off + 4].try_into().unwrap())
            })
            .collect();
        assert_eq!(flags, vec![MOUSEEVENTF_MOVE_VIRTUAL_ABSOLUTE, 2, 4, 2, 4]);

        let dx = i32::from_le_bytes(events[8..12].try_into().unwrap());
        let dy = i32::from_le_bytes(events[12..16].try_into().unwrap());
        let decoded_x = ((i64::from(dx) * 4480) / 65_536) as i32 - 1920;
        let decoded_y = ((i64::from(dy) * 1440) / 65_536) as i32;
        assert_eq!((decoded_x, decoded_y), (x, y));

        // Untagged buffer leaves dwExtraInfo zeroed; tagged buffer stamps SKYSTRIKE_EXTRA_INFO.
        for i in 0..5 {
            let off = i * WIN64_INPUT_STRUCT_SIZE + 32;
            let extra = u64::from_le_bytes(events[off..off + 8].try_into().unwrap());
            assert_eq!(extra, 0);
        }
        let tagged =
            windows_click_tagged_bytes(ppt(x, y), area, 2, 2).expect("valid tagged encoding");
        for i in 0..5 {
            let off = i * WIN64_INPUT_STRUCT_SIZE + 32;
            let extra = u64::from_le_bytes(tagged[off..off + 8].try_into().unwrap());
            assert_eq!(extra, SKYSTRIKE_EXTRA_INFO as u64);
        }
    }

    // Right-click (MOUSEEVENTF_RIGHTDOWN = 8 -> RIGHTUP = 16) single click produces 3 records.
    let right_records = windows_click_records(ppt(100, 200), [0, 0, 1920, 1080], 8, 1).unwrap();
    assert_eq!(right_records.len(), 3);
    assert_eq!(right_records[0].dw_flags, MOUSEEVENTF_MOVE_VIRTUAL_ABSOLUTE);
    assert_eq!(right_records[1].dw_flags, 8);
    assert_eq!(right_records[2].dw_flags, 16);
    assert!(
        right_records
            .iter()
            .all(|r| r.dw_extra_info == SKYSTRIKE_EXTRA_INFO)
    );

    // Out-of-bounds, degenerate, or >65536 virtual desktop sizes fail closed with DisplayChanged.
    assert_eq!(
        windows_click_bytes(ppt(2560, 0), area, 2, 1),
        Err(InputGuardError::DisplayChanged)
    );
    assert_eq!(
        windows_click_bytes(ppt(-1921, 0), area, 2, 1),
        Err(InputGuardError::DisplayChanged)
    );
    assert_eq!(
        windows_click_bytes(ppt(0, 1440), area, 2, 1),
        Err(InputGuardError::DisplayChanged)
    );
    assert_eq!(
        encode_virtual_desktop_step(0, 0),
        Err(InputGuardError::DisplayChanged)
    );
    assert_eq!(
        encode_virtual_desktop_step(1, 70_000),
        Err(InputGuardError::DisplayChanged)
    );
}

#[test]
fn windows_types_one_unicode_codepoint_per_turn_and_normalizes_newlines() {
    #[derive(Debug, PartialEq)]
    enum Ev {
        Check,
        Char(char),
        Delay(u64),
    }

    let text = "hello 123\n你好🌐!";
    let events = RefCell::new(Vec::new());
    block_on_ready(type_windows_text(
        text,
        Some(1usize),
        || Some(1usize),
        |_| false,
        |ch| {
            events.borrow_mut().push(Ev::Char(ch));
            std::future::ready(Ok(()))
        },
        || {
            events.borrow_mut().push(Ev::Check);
            std::future::ready(Ok(()))
        },
        |ms| {
            events.borrow_mut().push(Ev::Delay(ms));
            std::future::ready(())
        },
        || 0,
    ))
    .unwrap();

    let expected: Vec<Ev> = text
        .chars()
        .flat_map(|c| [Ev::Check, Ev::Char(c), Ev::Delay(15)])
        .collect();
    assert_eq!(*events.borrow(), expected);

    // Mixed CRLF, CR, and LF collapse to one '\n' per logical line break.
    assert_eq!(normalize_windows_newlines("a\r\nb\rc\n\nd"), "a\nb\nc\n\nd");
    assert_eq!(normalize_windows_newlines("\r\n\r\r\n"), "\n\n\n");

    let typed = RefCell::new(String::new());
    block_on_ready(type_windows_text(
        "a\r\nb\rc\n\nd",
        Some(1usize),
        || Some(1usize),
        |_| false,
        |ch| {
            typed.borrow_mut().push(ch);
            std::future::ready(Ok(()))
        },
        || std::future::ready(Ok(())),
        |_| std::future::ready(()),
        || 0,
    ))
    .unwrap();
    assert_eq!(typed.into_inner(), "a\nb\nc\n\nd");
}

#[test]
fn windows_typing_stops_on_takeover_or_focus_change_and_handles_passing_windows() {
    for err in [InputGuardError::Aborted, InputGuardError::UserTookControl] {
        let typed = RefCell::new(Vec::new());
        let stopped = Cell::new(false);
        let res = block_on_ready(type_windows_text(
            "abc",
            Some(1usize),
            || Some(1usize),
            |_| false,
            |ch| {
                typed.borrow_mut().push(ch);
                std::future::ready(Ok(()))
            },
            || {
                let fail = stopped.get();
                let e = err.clone();
                std::future::ready(if fail { Err(e) } else { Ok(()) })
            },
            |_| {
                stopped.set(true);
                std::future::ready(())
            },
            || 0,
        ));
        assert_eq!(res, Err(err));
        assert_eq!(*typed.borrow(), vec!['a']);
    }

    // Focus moving to another window or disappearing prevents leaking remaining characters.
    for next in [Some(2usize), None] {
        let typed = RefCell::new(Vec::new());
        let active = Cell::new(Some(1usize));
        let clock = Cell::new(0u64);
        let res = block_on_ready(type_windows_text(
            "abc",
            Some(1usize),
            || active.get(),
            |_| false,
            |ch| {
                typed.borrow_mut().push(ch);
                std::future::ready(Ok(()))
            },
            || std::future::ready(Ok(())),
            |ms| {
                clock.set(clock.get() + ms);
                active.set(next);
                std::future::ready(())
            },
            || clock.get(),
        ));
        assert_eq!(res, Err(InputGuardError::TargetChanged));
        assert_eq!(*typed.borrow(), vec!['a']);
    }

    // Missing target or mismatched initial foreground window fails closed before typing/sleeping.
    for target in [None, Some(1usize)] {
        let res = block_on_ready(type_windows_text(
            "abc",
            target,
            || Some(2usize),
            |_| false,
            |_| -> std::future::Ready<Result<(), InputGuardError>> {
                panic!("must not type when target does not own foreground")
            },
            || std::future::ready(Ok(())),
            |_| -> std::future::Ready<()> {
                panic!("must not sleep when target does not own foreground")
            },
            || 0,
        ));
        assert_eq!(res, Err(InputGuardError::TargetChanged));
    }

    // Passing shell/taskbar classes.
    for cls in [
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "NotifyIconOverflowWindow",
        "TopLevelWindowForOverflowXamlIsland",
    ] {
        assert!(is_passing_window_class(cls));
    }
    assert!(!is_passing_window_class("Notepad"));

    // Expected window itself is passing -> returns immediately with 0 ms elapsed.
    let zero_clock = Cell::new(0u64);
    let immediate = block_on_ready(wait_for_foreground(
        || Some(99usize),
        || std::future::ready(Ok(())),
        |ms| {
            zero_clock.set(zero_clock.get() + ms);
            std::future::ready(())
        },
        || zero_clock.get(),
        Some(99usize),
        |w| w == 99,
    ))
    .unwrap();
    assert_eq!(immediate, Some(99usize));
    assert_eq!(zero_clock.get(), 0);

    // Stuck NULL/passing focus times out cleanly at 400 ms.
    let timeout_clock = Cell::new(0u64);
    let timed_out = block_on_ready(wait_for_foreground(
        || None::<usize>,
        || std::future::ready(Ok(())),
        |ms| {
            timeout_clock.set(timeout_clock.get() + ms);
            std::future::ready(())
        },
        || timeout_clock.get(),
        Some(1usize),
        |_| false,
    ))
    .unwrap();
    assert_eq!(timed_out, None);
    assert_eq!(timeout_clock.get(), FOREGROUND_SETTLE_TIMEOUT_MS);

    // Takeover during a passing gap aborts wait_for_foreground immediately.
    let takeover_clock = Cell::new(0u64);
    let interrupted = block_on_ready(wait_for_foreground(
        || Some(99usize),
        || std::future::ready(Err(InputGuardError::UserTookControl)),
        |ms| {
            takeover_clock.set(takeover_clock.get() + ms);
            std::future::ready(())
        },
        || takeover_clock.get(),
        Some(1usize),
        |w| w == 99,
    ));
    assert_eq!(interrupted, Err(InputGuardError::UserTookControl));
}

#[test]
fn approval_skystrike_and_enter_release_gates_enforce_monotonic_lift_and_600ms_timeout() {
    // 1. OpenSky Ctrl+Shift+Enter approval release.
    let chord: &[u16] = &[13, 16, 17, 0xA0, 0xA3];
    let mut seq: Vec<&[u16]> = vec![chord; 12];
    seq.push(&[17, 0xA3]);
    seq.push(&[]);
    let (res, elapsed) = run_release_samples(ReleaseGateMode::Approval, &seq, None, None);
    assert_eq!(res, Ok(()));
    assert!(elapsed > 85);

    let (empty_res, empty_ms) = run_release_samples(ReleaseGateMode::Approval, &[&[]], None, None);
    assert_eq!(empty_res, Ok(()));
    assert_eq!(empty_ms, 0);

    // Rejects mouse buttons, unpermitted keys, fresh modifiers, or re-pressed Enter after lift.
    for key in [1u16, 2, 4, 5, 6, 13, 18, 27, 65, 0xA1, 0xA3] {
        let s2 = [16u16, 17, key];
        let (r, _) = run_release_samples(
            ReleaseGateMode::Approval,
            &[&[13, 16, 17], &[16, 17], &s2, &[]],
            None,
            None,
        );
        assert_eq!(r, Err(InputGuardError::UserTookControl));
    }

    let (int_res, _) = run_release_samples(
        ReleaseGateMode::Approval,
        &[&[16], &[16], &[]],
        Some(1),
        None,
    );
    assert_eq!(int_res, Err(InputGuardError::UserTookControl));

    let (stuck_res, stuck_ms) =
        run_release_samples(ReleaseGateMode::Approval, &[&[13, 16, 17]], None, None);
    assert_eq!(stuck_res, Err(InputGuardError::UserTookControl));
    assert_eq!(stuck_ms, RELEASE_TIMEOUT_MS);

    let (abort_res, _) =
        run_release_samples(ReleaseGateMode::Approval, &[&[13], &[]], None, Some(1));
    assert_eq!(abort_res, Err(InputGuardError::Aborted));

    // 2. SkyStrike hardware F8 (0x77) approval release lifts monotonically, rejects re-press.
    let (f8_ok, f8_ms) = run_release_samples(
        ReleaseGateMode::SkyStrikeApproval,
        &[&[0x77], &[0x77], &[]],
        None,
        None,
    );
    assert_eq!(f8_ok, Ok(()));
    assert!(f8_ms > 0);

    let (f8_repress, _) = run_release_samples(
        ReleaseGateMode::SkyStrikeApproval,
        &[&[0x77, 16], &[16], &[16, 0x77], &[]],
        None,
        None,
    );
    assert_eq!(f8_repress, Err(InputGuardError::UserTookControl));

    // 3. Submitting Enter release alone & with custom trailing fast-typing keys.
    let (enter_ok, enter_ms) = run_release_samples(
        ReleaseGateMode::Enter(None),
        &[&[13], &[13], &[13], &[]],
        None,
        None,
    );
    assert_eq!(enter_ok, Ok(()));
    assert!(enter_ms > 0);

    let (enter_empty, enter_empty_ms) =
        run_release_samples(ReleaseGateMode::Enter(None), &[&[]], None, None);
    assert_eq!(enter_empty, Ok(()));
    assert_eq!(enter_empty_ms, 0);

    for key in [1u16, 2, 4, 5, 6, 16, 17, 18, 27, 65] {
        let s1 = [13u16, key];
        let (r, _) =
            run_release_samples(ReleaseGateMode::Enter(None), &[&[13], &s1, &[]], None, None);
        assert_eq!(r, Err(InputGuardError::UserTookControl));
    }

    let (enter_focus, _) = run_release_samples(
        ReleaseGateMode::Enter(None),
        &[&[13], &[13], &[]],
        Some(2),
        None,
    );
    assert_eq!(enter_focus, Err(InputGuardError::UserTookControl));

    let (enter_abort, _) = run_release_samples(
        ReleaseGateMode::Enter(None),
        &[&[13], &[13], &[]],
        None,
        Some(1),
    );
    assert_eq!(enter_abort, Err(InputGuardError::Aborted));

    let (enter_stuck, enter_stuck_ms) =
        run_release_samples(ReleaseGateMode::Enter(None), &[&[13]], None, None);
    assert_eq!(enter_stuck, Err(InputGuardError::UserTookControl));
    assert_eq!(enter_stuck_ms, RELEASE_TIMEOUT_MS);

    let (trailing_ok, _) = run_release_samples(
        ReleaseGateMode::Enter(Some(&[13, 65])),
        &[&[13, 65], &[13], &[]],
        None,
        None,
    );
    assert_eq!(trailing_ok, Ok(()));
}

#[test]
fn pointer_modes_action_drift_and_controller_stick_drift_invariants() {
    for bad in [
        None,
        Some(""),
        Some("off"),
        Some("constructor"),
        Some("999"),
    ] {
        assert_eq!(pointer_mode(bad, "win32"), PointerMode::Standard);
        assert_eq!(pointer_mode(bad, "windows"), PointerMode::Standard);
        assert_eq!(pointer_mode(bad, "darwin"), PointerMode::Sensitive);
        assert_eq!(pointer_mode(bad, "linux"), PointerMode::Sensitive);
    }
    assert_eq!(
        pointer_mode(Some("controller"), "win32"),
        PointerMode::Controller
    );
    assert_eq!(PointerMode::Sensitive.as_str(), "sensitive");
    assert_eq!(PointerMode::Standard.as_str(), "standard");
    assert_eq!(PointerMode::Controller.as_str(), "controller");

    // Action drift is measured relative to the intended target, including diagonals.
    for (mode_str, mode, limit) in [
        ("sensitive", PointerMode::Sensitive, 5),
        ("standard", PointerMode::Standard, 10),
        ("controller", PointerMode::Controller, 16),
    ] {
        let target = lpt(-20, 80);
        for x in 0..=limit {
            assert!(!moved_during_action(mode, target, lpt(x - 20, 80)));
            assert!(!moved_during_action_str(
                Some(mode_str),
                "win32",
                target,
                lpt(x - 20, 80),
            ));
        }
        assert!(moved_during_action(mode, target, lpt(limit - 20, 81)));
        assert!(moved_during_action(mode, target, lpt(-20, 79 - limit)));
    }

    // Standard tolerates 7..=10 px stick drift while waiting; Sensitive keeps 6 px limit.
    for (mode, limit) in [(PointerMode::Standard, 10), (PointerMode::Sensitive, 6)] {
        let mut moved = watch_movement(mode);
        for i in 0..=limit {
            assert!(!moved.sample(lpt(i, 0), 45.0 * f64::from(i)));
        }
        assert!(moved.sample(lpt(limit + 1, 0), 45.0 * f64::from(limit + 1)));
        assert!(!watch_movement(mode).sample(lpt(300, 0), 0.0));
    }

    // Controller follows slow stick drift up to 64 px total, then trips at 65 px.
    let mut ctrl = watch_movement(PointerMode::Controller);
    for i in 0..=64 {
        assert!(!ctrl.sample(lpt(i, 0), 45.0 * f64::from(i)));
    }
    assert!(ctrl.sample(lpt(65, 0), 45.0 * 65.0));

    // Reset clears origin/anchor cleanly.
    ctrl.reset();
    assert_eq!(ctrl.origin(), None);
    assert_eq!(ctrl.anchor(), None);
    assert!(!ctrl.sample(lpt(500, 500), 1_000.0));
    assert_eq!(ctrl.origin(), Some(lpt(500, 500)));

    // Controller still catches deliberate jumps, sustained rapid movement, and post-stall moves.
    let mut jump = watch_movement(PointerMode::Controller);
    assert!(!jump.sample(lpt(0, 0), 0.0));
    assert!(jump.sample(lpt(17, 0), 10_000.0));

    let mut sustained = watch_movement(PointerMode::Controller);
    assert!(!sustained.sample(lpt(0, 0), 0.0));
    assert!(!sustained.sample(lpt(8, 0), 45.0));
    assert!(!sustained.sample(lpt(16, 0), 90.0));
    assert!(sustained.sample(lpt(24, 0), 135.0));

    let mut stalled = watch_movement(PointerMode::Controller);
    assert!(!stalled.sample(lpt(0, 0), 0.0));
    assert!(!stalled.sample(lpt(16, 0), 10_000.0));
    assert!(stalled.sample(lpt(20, 0), 10_045.0));
}

#[test]
fn align_windows_pointer_retries_tolerated_drift_once_and_fails_closed_on_miss() {
    let target = ppt(-500, 300);
    let moves = RefCell::new(Vec::new());

    align_windows_pointer(
        target,
        target,
        |p| ppt(p.x * 2, p.y * 2),
        || target,
        |p| moves.borrow_mut().push(p),
        None,
    )
    .unwrap();
    assert!(moves.borrow().is_empty());

    align_windows_pointer(
        target,
        ppt(-494, 300),
        |p| ppt(p.x * 2, p.y * 2),
        || target,
        |p| moves.borrow_mut().push(p),
        None,
    )
    .unwrap();
    assert_eq!(*moves.borrow(), vec![ppt(-1000, 600)]);

    assert_eq!(
        align_windows_pointer(
            target,
            ppt(-494, 300),
            |p| ppt(p.x * 2, p.y * 2),
            || ppt(-493, 300),
            |_| {},
            None,
        ),
        Err(InputGuardError::PointerOffTarget)
    );

    for (mode, offset, final_offset, attempts, ok) in [
        (PointerMode::Controller, 1, 0, 2usize, true),
        (PointerMode::Controller, 16, 0, 2, true),
        (PointerMode::Controller, 16, 1, 2, false),
        (PointerMode::Controller, 17, 0, 1, false),
        (PointerMode::Standard, 10, 0, 2, true),
        (PointerMode::Standard, 11, 0, 1, false),
        (PointerMode::Sensitive, 6, 0, 1, false),
    ] {
        let tries = RefCell::new(Vec::new());
        let res = align_windows_pointer(
            target,
            ppt(-499, 300),
            |p| ppt(p.x * 2, p.y * 2),
            || {
                let delta = if tries.borrow().len() == 1 {
                    offset
                } else {
                    final_offset
                };
                ppt(target.x + delta, target.y)
            },
            |p| tries.borrow_mut().push(p),
            Some(mode),
        );
        assert_eq!(res.is_ok(), ok);
        assert_eq!(*tries.borrow(), vec![ppt(-1000, 600); attempts]);
    }
}

#[test]
fn press_counter_stroke_counter_and_windows_keyboard_latching_invariants() {
    // 1. PressCounter: catches bit-0 sub-poll clicks, sustained holds, and ignores keyboard VKs.
    let state = RefCell::new(BTreeMap::<u16, i16>::new());
    let read = |key: u16| -> i16 {
        let mut map = state.borrow_mut();
        let val = *map.get(&key).unwrap_or(&0);
        if (val & 1) != 0 {
            map.insert(key, val & !1);
        }
        val
    };

    let mut presses = PressCounter::new();
    assert_eq!(presses.clicks(read), 0);
    assert!(!presses.is_pressing(read));

    state.borrow_mut().insert(1, 1);
    assert_eq!(presses.clicks(read), 1);
    assert_eq!(presses.clicks(read), 1);

    state.borrow_mut().insert(2, -32767);
    assert!(presses.held(2, read) < 0);
    assert!(presses.is_pressing(read));
    assert_eq!(presses.clicks(read), 2);

    state.borrow_mut().insert(2, 0);
    presses.clicks(read);
    state.borrow_mut().insert(2, -32768);
    assert_eq!(presses.clicks(read), 3);

    state.borrow_mut().insert(13, -32767);
    presses.held(13, read);
    assert_eq!(presses.clicks(read), 3);

    // 2. StrokeCounter: modifiers alone never increment; Ctrl+Shift+Enter counts as 1 stroke.
    let down = RefCell::new(BTreeSet::<u16>::new());
    let read_down = |k: u16| -> i16 {
        if down.borrow().contains(&k) {
            -32768
        } else {
            0
        }
    };
    let mut strokes = StrokeCounter::new();
    assert_eq!(strokes.sample(read_down), 0);

    for key in [17u16, 0xA2, 16, 0xA0, 13] {
        down.borrow_mut().insert(key);
        strokes.sample(read_down);
    }
    assert_eq!(strokes.sample(read_down), 1);

    down.borrow_mut().clear();
    strokes.sample(read_down);
    down.borrow_mut().insert(13);
    down.borrow_mut().insert(65);
    assert_eq!(strokes.sample(read_down), 3);

    // Mouse buttons and gamepad VKs do not increment keyboard strokes.
    down.borrow_mut().insert(1);
    down.borrow_mut().insert(GAMEPAD_VK_FIRST);
    assert_eq!(strokes.sample(read_down), 3);

    // 3. WindowsKeyboard: IDLE_KEYS latching, fresh-press unlatching, and stuck non-idle keys.
    assert_eq!(IDLE_KEYS.len(), 75);
    for excluded in [
        0x1Bu16, 0x2D, 0x2E, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xBA,
    ] {
        assert!(!is_idle_key(excluded));
    }

    let kb_state = RefCell::new(BTreeMap::<u16, i16>::new());
    kb_state.borrow_mut().insert(0x14, -32768); // Caps Lock (idle)
    kb_state.borrow_mut().insert(0x15, -32768); // Hangul (idle)
    kb_state.borrow_mut().insert(17, -32768); // Ctrl (non-idle)

    let mut kb = WindowsKeyboard::new();
    kb.begin(|vk| *kb_state.borrow().get(&vk).unwrap_or(&0));
    assert!(kb.latched_keys().contains(&0x14));
    assert!(kb.latched_keys().contains(&0x15));
    assert!(kb.preexisting_keys().contains(&17));
    assert!(kb.is_stuck(|vk| *kb_state.borrow().get(&vk).unwrap_or(&0)));

    // Lifting Ctrl permanently clears stuck state.
    kb_state.borrow_mut().remove(&17);
    assert!(!kb.is_stuck(|vk| *kb_state.borrow().get(&vk).unwrap_or(&0)));
    assert!(!kb.is_typing(|vk| *kb_state.borrow().get(&vk).unwrap_or(&0)));

    // Fresh press bit on Caps Lock breaks its idle latch immediately.
    kb_state.borrow_mut().insert(0x14, -32767);
    assert!(kb.is_typing(|vk| *kb_state.borrow().get(&vk).unwrap_or(&0)));
}

#[test]
fn os_input_guard_hook_classification_remapper_window_coexistence_and_polling() {
    // LLKHF_EXTENDED (0x01) is physical; LLKHF_INJECTED (0x10) / LOWER_IL (0x02) are injected.
    assert_eq!(classify_keyboard_hook_event(0x01, 0), InputOrigin::Physical);
    assert_eq!(
        classify_keyboard_hook_event(0x10, SKYSTRIKE_EXTRA_INFO),
        InputOrigin::SkyStrike
    );
    assert_eq!(
        classify_keyboard_hook_event(0x02, 0),
        InputOrigin::OtherInjected
    );
    assert_eq!(classify_mouse_hook_event(0x00, 0), InputOrigin::Physical);
    assert_eq!(
        classify_mouse_hook_event(0x01, SKYSTRIKE_EXTRA_INFO),
        InputOrigin::SkyStrike
    );
    assert_eq!(
        classify_mouse_hook_event(0x02, 0),
        InputOrigin::OtherInjected
    );

    // InputGuardError -> WinError mapping.
    assert!(matches!(
        WinError::from(InputGuardError::DisplayChanged),
        WinError::Os(_)
    ));
    assert!(matches!(
        WinError::from(InputGuardError::UserTookControl),
        WinError::Aborted(_)
    ));

    let mut guard = OsInputGuard::new(PointerMode::Standard);
    guard.set_other_injected_policy(OtherInjectedPolicy::TreatAsTakeover);
    guard.begin_turn(|_| 0, &[], Some(lpt(100, 100)), 1_000);
    assert_eq!(guard.phase(), GuardActionPhase::WaitingForModel);

    // SkyStrike Escape arms the 150 ms remapper forwarding window.
    assert_eq!(
        guard.on_kbdll_hook(0x1B, 0x10, SKYSTRIKE_EXTRA_INFO, true, 1_000),
        TakeoverVerdict::OwnInjected
    );
    assert_eq!(
        guard.on_kbdll_hook(0x1B, 0x10, 0, true, 1_000 + ESCAPE_REMAPPER_WINDOW_MS),
        TakeoverVerdict::OwnInjected
    );

    // SkyStrike mouse wheel & clicks never trip takeover.
    assert_eq!(
        guard.on_mouse_wheel_event(InputOrigin::SkyStrike, 120, 1_050),
        TakeoverVerdict::OwnInjected
    );
    assert_eq!(
        guard.on_mouse_button_event(InputOrigin::SkyStrike, 1, true, 1_060),
        TakeoverVerdict::OwnInjected
    );

    // Physical PTT (Right Ctrl) and armed F8 do not trip takeover.
    assert_eq!(
        guard.on_kbdll_hook(0xA3, 0x01, 0, true, 1_070),
        TakeoverVerdict::Clear
    );
    guard.set_f8_approval_armed(true);
    assert_eq!(
        guard.on_kbdll_hook(0x77, 0x00, 0, true, 1_080),
        TakeoverVerdict::Clear
    );

    // Coexistence = true: moving mouse while waiting records pointer_strayed without pausing.
    assert_eq!(
        guard.on_msll_move_hook(ppt(350, 350), 0, 0, 1_090.0),
        TakeoverVerdict::Clear
    );
    assert!(guard.pointer_strayed());

    // After the 150 ms remapper window expires, OtherInjected Escape trips under TreatAsTakeover.
    let late_remapped =
        guard.on_kbdll_hook(0x1B, 0x10, 0, true, 1_000 + ESCAPE_REMAPPER_WINDOW_MS + 1);
    assert_eq!(
        late_remapped,
        TakeoverVerdict::UserTakeover(TakeoverReason::OtherInjectedInput { vk_or_button: 0x1B })
    );
    assert!(late_remapped.is_takeover());
    assert!(late_remapped.should_pause());

    // Coexistence = false: movement while waiting immediately trips PointerMovedWhileWaiting.
    let mut shared_guard = OsInputGuard::new(PointerMode::Standard);
    shared_guard.set_own_pointer_coexistence(false);
    shared_guard.begin_turn(|_| 0, &[], Some(lpt(100, 100)), 0);
    let moved_wait = shared_guard.on_msll_move_hook(ppt(130, 100), 0, 0, 20.0);
    assert!(matches!(
        moved_wait,
        TakeoverVerdict::UserTakeover(TakeoverReason::PointerMovedWhileWaiting { .. })
    ));

    // Active pointer action rejects drift > limit_px, while end_pointer_action re-anchors cleanly.
    let mut action_guard = OsInputGuard::new(PointerMode::Standard);
    action_guard.begin_turn(|_| 0, &[], Some(lpt(50, 50)), 0);
    action_guard.begin_pointer_action(lpt(400, 400));
    assert_eq!(
        action_guard.on_msll_move_hook(ppt(410, 400), 0, 0, 10.0),
        TakeoverVerdict::Clear
    );
    action_guard.end_pointer_action(Some(lpt(50, 50)), 20.0);
    assert_eq!(action_guard.phase(), GuardActionPhase::WaitingForModel);

    // Physical wheel during active phase trips PhysicalMouseWheel; disarm returns to Idle.
    let wheel = action_guard.on_mouse_wheel_event(InputOrigin::Physical, -120, 30);
    assert_eq!(
        wheel,
        TakeoverVerdict::UserTakeover(TakeoverReason::PhysicalMouseWheel { delta: -120 })
    );
    action_guard.disarm();
    assert_eq!(action_guard.phase(), GuardActionPhase::Idle);
    assert_eq!(
        action_guard.on_kbdll_hook(0x41, 0, 0, true, 40),
        TakeoverVerdict::Clear
    );

    // Credited synthetic input vs uncredited polled physical click.
    let polled = RefCell::new(BTreeMap::<u16, i16>::new());
    let read_poll = |key: u16| -> i16 {
        let mut map = polled.borrow_mut();
        let val = *map.get(&key).unwrap_or(&0);
        if (val & 1) != 0 {
            map.insert(key, val & !1);
        }
        val
    };
    let mut poll_guard = OsInputGuard::new(PointerMode::Standard);
    poll_guard.begin_turn(read_poll, &[], None, 100);
    poll_guard.credit_expected_input(1, 0);
    polled.borrow_mut().insert(1, 1);
    assert_eq!(
        poll_guard.poll_key_state(read_poll, HandsAllowance::default(), 120),
        TakeoverVerdict::Clear
    );
    polled.borrow_mut().insert(2, 1);
    assert!(matches!(
        poll_guard.poll_key_state(read_poll, HandsAllowance::default(), 150),
        TakeoverVerdict::UserTakeover(TakeoverReason::PolledInputExceededAllowance { .. })
    ));
}

#[test]
fn mac_text_preserves_graphemes_flags_and_batches_long_prose_losslessly() {
    // Emoji ZWJ family and regional indicator flag stay intact.
    assert_eq!(mac_text("👨‍👩‍👧‍👦"), vec![vec!["👨‍👩‍👧‍👦".to_string()]]);
    assert_eq!(mac_text("🇺🇸"), vec![vec!["🇺🇸".to_string()]]);

    // Combining accent stays attached to its base letter.
    assert_eq!(mac_text("e\u{0301}"), vec![vec!["e\u{0301}".to_string()]]);

    // Long prose (> 60 codepoints) splits into multiple batches and round-trips losslessly.
    let prose =
        "The quick brown fox jumps over the lazy dog and keeps running across the sunny meadow.";
    let batches = mac_text(prose);
    assert!(batches.len() >= 2);
    for batch in &batches {
        let cps: usize = batch.iter().map(|s| s.chars().count()).sum();
        assert!(cps <= 60);
    }
    let joined: String = batches.into_iter().flatten().collect();
    assert_eq!(joined, prose);
}

// ---------------------------------------------------------------------------
// Part 2: skystrike_win::os_target_check
// ---------------------------------------------------------------------------

#[test]
fn match_label_and_clean_label_tokens_enforce_unambiguous_high_confidence_matching() {
    assert_eq!(
        clean_label_tokens("  Save & Close!!  "),
        "save close".to_string()
    );

    // Leading low-confidence icon artifact ("ll" < 0.65) stripped on multi-word line.
    let words = vec![
        make_word("ll", 0.42, false, 90, 100, 96, 120),
        make_word("Copy", 0.92, false, 100, 100, 160, 120),
        make_word("link", 0.89, true, 168, 98, 220, 122),
    ];
    let pt = match_label(&words, "the Copy link button", 1000, 500).expect("unique match");
    assert_eq!(pt, NormPoint { x: 160, y: 220 });
    assert_eq!(pt.to_pixel_point(1000, 500), Some((160, 110)));
    assert_eq!(pt.to_pixel_point(0, 500), None);

    // High-confidence "1" (>= 0.65) is NOT stripped as an artifact.
    let numbered = vec![
        make_word("1", 0.91, false, 10, 10, 20, 30),
        make_word("Save", 0.95, true, 24, 10, 80, 30),
    ];
    assert_eq!(match_label(&numbered, "Save", 1000, 1000), None);
    assert!(match_label(&numbered, "1 Save", 1000, 1000).is_some());

    // Duplicate labels, low confidence (< 0.78), short names (< 2 chars), and non-ASCII fail closed.
    let dup = vec![
        make_word("Save", 0.95, true, 100, 100, 160, 124),
        make_word("Save", 0.94, true, 400, 100, 460, 124),
    ];
    assert_eq!(match_label(&dup, "Save", 1000, 1000), None);

    let low = vec![make_word("Submit", 0.77, true, 100, 100, 180, 124)];
    assert_eq!(match_label(&low, "Submit", 1000, 1000), None);

    let single = vec![make_word("OK", 0.95, true, 100, 100, 140, 124)];
    assert_eq!(match_label(&single, "a button", 1000, 1000), None);
    assert_eq!(match_label(&single, "ÖK", 1000, 1000), None);
    assert_eq!(match_label(&single, "OK", 0, 1000), None);
}

#[test]
fn mask_bgra_local_contrast_and_parse_point_target_edge_cases() {
    assert_eq!(validate_label_frame_dimensions(0, 100), None);
    assert_eq!(validate_label_frame_dimensions(4000, 1001), None);
    assert_eq!(validate_label_frame_dimensions(2000, 2000), Some(4_000_000));

    // White glyph on dark-blue button becomes 0 (ink); dark-blue surface becomes 255.
    let mut colored = solid_frame(64, 32, 180, 70, 20);
    paint_rect(&mut colored, 30, 12, 2, 8, [255, 255, 255, 255]);
    assert!(mask_bgra_local_contrast(
        &mut colored.data,
        colored.width,
        colored.height
    ));
    let ink_idx = ((15 * colored.width + 30) as usize) * 4;
    assert_eq!(&colored.data[ink_idx..ink_idx + 3], &[0, 0, 0]);
    let bg_idx = ((2 * colored.width + 2) as usize) * 4;
    assert_eq!(&colored.data[bg_idx..bg_idx + 3], &[255, 255, 255]);

    // Uniform white surface has local mean >= 165 -> remains 255 everywhere.
    let mut white = solid_frame(32, 32, 250, 250, 250);
    assert!(mask_bgra_local_contrast(
        &mut white.data,
        white.width,
        white.height
    ));
    assert!(
        white
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[..3] == [255, 255, 255])
    );

    // Short buffer returns false.
    let mut short = vec![0u8; 12];
    assert!(!mask_bgra_local_contrast(&mut short, 4, 4));

    // English & Chinese point target parsing.
    assert_eq!(
        parse_point_target("Point to the Save and close, please.", "en", 96),
        Some(PointTargetQuery {
            label: "Save and close".to_string(),
            button_stem: None,
        })
    );
    assert_eq!(
        parse_point_target("highlight Settings please?", "en", 96),
        Some(PointTargetQuery {
            label: "Settings".to_string(),
            button_stem: None,
        })
    );
    assert_eq!(
        parse_point_target("point to Save and click it", "en", 96),
        None
    );
    assert_eq!(
        parse_point_target("point at Submit, then read that", "en", 96),
        None
    );
    assert_eq!(
        parse_point_target("请指出发送按钮。", "zh-Hans", 96),
        Some(PointTargetQuery {
            label: "发送按钮".to_string(),
            button_stem: Some("发送".to_string()),
        })
    );
    assert_eq!(parse_point_target("请指出发送按钮。", "en", 96), None);
    assert_eq!(
        parse_point_target("请指出发送然后点击按钮", "zh-Hans", 96),
        None
    );
    assert_eq!(parse_point_target("point to Settings", "en", 4), None);
}

#[test]
fn label_pool_serializes_aborts_recycles_on_timeout_and_evicts_idle_worker() {
    struct ScriptedFactory {
        spawns: AtomicUsize,
        terminations: Arc<AtomicUsize>,
        seen_jobs: Arc<Mutex<Vec<(usize, u64)>>>,
    }

    struct ScriptedWorker {
        worker_index: usize,
        sink: LabelWorkerSink,
        terminations: Arc<AtomicUsize>,
        seen_jobs: Arc<Mutex<Vec<(usize, u64)>>>,
    }

    impl LabelWorkerInstance for ScriptedWorker {
        fn post_job(&self, job: LabelWorkerJob) -> Result<(), String> {
            self.seen_jobs
                .lock()
                .unwrap()
                .push((self.worker_index, job.id));
            // Worker #1 wedges forever; Worker #2 resolves immediately.
            if self.worker_index >= 2 {
                self.sink.complete(
                    job.id,
                    vec![make_word("Continue", 0.96, true, 200, 100, 300, 140)],
                );
            }
            Ok(())
        }

        fn terminate(&self) {
            self.terminations.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl LabelWorkerFactory for ScriptedFactory {
        fn create_worker(
            &self,
            sink: LabelWorkerSink,
        ) -> Result<Box<dyn LabelWorkerInstance>, String> {
            let idx = self.spawns.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Box::new(ScriptedWorker {
                worker_index: idx,
                sink,
                terminations: Arc::clone(&self.terminations),
                seen_jobs: Arc::clone(&self.seen_jobs),
            }))
        }
    }

    let terminations = Arc::new(AtomicUsize::new(0));
    let seen_jobs = Arc::new(Mutex::new(Vec::new()));
    let factory = Arc::new(ScriptedFactory {
        spawns: AtomicUsize::new(0),
        terminations: Arc::clone(&terminations),
        seen_jobs: Arc::clone(&seen_jobs),
    });
    let pool = LabelPool::new(
        LabelPoolConfig {
            spawn_timer_threads: false,
            ..LabelPoolConfig::default()
        },
        factory,
    );

    let frame = BgraFrame::new(500, 240, vec![0u8; 500 * 240 * 4]).unwrap();

    // Pre-aborted signal returns None immediately without spawning a worker.
    let pre_aborted = LabelAbortSignal::new();
    pre_aborted.abort();
    assert_eq!(
        pool.read_label(frame.clone(), "Continue", Some(&pre_aborted))
            .wait_blocking(),
        None
    );
    assert!(!pool.has_live_worker());

    let fut1 = pool.read_label(frame.clone(), "Continue", None);
    let abort_q = LabelAbortSignal::new();
    let fut2 = pool.read_label(frame.clone(), "Continue", Some(&abort_q));
    abort_q.abort();
    assert_eq!(fut2.wait_blocking(), None);

    pool.advance_clock(Duration::from_millis(200));
    let fut3 = pool.read_label(frame.clone(), "Continue", None);

    // Timeout active job #1 at 700 ms -> Worker #1 terminates, Worker #2 spawns and resolves fut3.
    pool.advance_clock(Duration::from_millis(LABEL_READ_TIMEOUT_MS - 190));
    assert_eq!(fut1.wait_blocking(), None);
    assert_eq!(fut3.wait_blocking(), Some(NormPoint { x: 500, y: 500 }));
    assert_eq!(terminations.load(Ordering::SeqCst), 1);
    assert!(pool.has_live_worker());
    // Queued aborted fut2 never touched any worker.
    assert_eq!(seen_jobs.lock().unwrap().len(), 2);

    // Idle eviction after 120s.
    pool.advance_clock(Duration::from_millis(LABEL_IDLE_TIMEOUT_MS + 10));
    assert!(!pool.has_live_worker());
    assert_eq!(terminations.load(Ordering::SeqCst), 2);
}

#[test]
fn focus_key_area_and_patch_geometry_invariants() {
    let screen = CaptureRect {
        x: 100,
        y: 50,
        width: 1000,
        height: 500,
    };
    let norm = NormRect::from_pixel_box(
        CaptureRect {
            x: 200,
            y: 100,
            width: 200,
            height: 100,
        },
        screen,
    )
    .unwrap();
    assert_eq!(
        norm,
        NormRect {
            x: 100.0,
            y: 100.0,
            w: 200.0,
            h: 200.0,
        }
    );
    assert!(norm.is_within_screen());
    assert!(norm.contains_point(150.0, 150.0));
    assert!(!norm.contains_point(300.0, 150.0));
    assert!(norm.is_still(&NormRect {
        x: 100.9,
        y: 100.0,
        w: 200.0,
        h: 200.0,
    }));
    assert!(!norm.is_still(&NormRect {
        x: 101.0,
        y: 100.0,
        w: 200.0,
        h: 200.0,
    }));

    // resolve_key_area cases.
    assert_eq!(
        resolve_key_area(None, None, false),
        KeyAreaDecision::WholeScreen
    );

    let seen = FocusSnapshot {
        window_id: "hwnd:100".to_string(),
        source_id: Some("src-1".to_string()),
        frame: Some(NormRect {
            x: 100.0,
            y: 100.0,
            w: 600.0,
            h: 600.0,
        }),
        field: Some(FocusFieldInfo {
            id: "edit-1".to_string(),
            rect: NormRect {
                x: 150.0,
                y: 200.0,
                w: 200.0,
                h: 50.0,
            },
        }),
        user_clicks: Some(1),
        user_strokes: Some(2),
    };
    assert!(matches!(
        resolve_key_area(Some(&seen), Some(&seen), false),
        KeyAreaDecision::Region { is_field: true, .. }
    ));
    // When user_touched = true, falls back to window frame region.
    assert!(matches!(
        resolve_key_area(Some(&seen), Some(&seen), true),
        KeyAreaDecision::Region {
            is_field: false,
            ..
        }
    ));
    // Field ID change drifts.
    let mut changed_field = seen.clone();
    changed_field.field.as_mut().unwrap().id = "edit-2".to_string();
    assert_eq!(
        resolve_key_area(Some(&seen), Some(&changed_field), false),
        KeyAreaDecision::FocusDrifted
    );

    // Patch & landing zone geometry.
    assert!(is_within_click_landing_zone((500, 300), (620, 354)));
    assert!(!is_within_click_landing_zone((500, 300), (621, 300)));
    assert!(!is_within_click_landing_zone((500, 300), (500, 355)));

    let click_patch = place_of_target(
        1000,
        500,
        TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
        None,
    )
    .unwrap();
    assert_eq!(
        click_patch,
        PixelRect {
            x: 380,
            y: 196,
            width: CLICK_PATCH_WIDTH,
            height: CLICK_PATCH_HEIGHT,
        }
    );
    assert_eq!(
        place_of_target(1000, 500, TargetStepKind::NonClick, None),
        None
    );

    let trimmed = inside_control_box(
        1000,
        1000,
        NormRect {
            x: 100.0,
            y: 100.0,
            w: 100.0,
            h: 100.0,
        },
    )
    .unwrap();
    assert_eq!(
        trimmed,
        PixelRect {
            x: 115,
            y: 115,
            width: 70,
            height: 70,
        }
    );

    let spot = came_forward_spot_area(1000, 500, 500.0, 500.0).unwrap();
    assert_eq!(spot.w, 40.0);
    assert_eq!(spot.h, 48.0);
}

#[test]
fn patch_matches_left_text_small_change_and_snapshot_click_patch() {
    let old = solid_frame(800, 600, 30, 30, 30);

    // JPEG-like noise (L1 = 84) is ignored by patch_matches_target.
    let mut noisy = old.clone();
    paint_rect(&mut noisy, 350, 260, 100, 80, [58, 58, 58, 255]); // |28|*3 = 84
    assert!(patch_matches_target(
        BgraFrameRef::new(&old.data, old.width, old.height),
        BgraFrameRef::new(&noisy.data, noisy.width, noisy.height),
        TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
        None,
        None,
    ));

    // Real hover glow around (500, 500) fails direct click patch, passes full-screen sparing `beside`.
    let mut glow = old.clone();
    paint_rect(&mut glow, 350, 280, 100, 40, [220, 180, 120, 255]);
    assert!(!patch_matches_target(
        BgraFrameRef::new(&old.data, old.width, old.height),
        BgraFrameRef::new(&glow.data, glow.width, glow.height),
        TargetStepKind::ClickNorm { x: 500.0, y: 500.0 },
        None,
        None,
    ));
    assert!(patch_matches_target(
        BgraFrameRef::new(&old.data, old.width, old.height),
        BgraFrameRef::new(&glow.data, glow.width, glow.height),
        TargetStepKind::NonClick,
        None,
        Some((500.0, 500.0)),
    ));

    // Caret vs typed text detection.
    let area = NormRect {
        x: 200.0,
        y: 300.0,
        w: 400.0,
        h: 120.0,
    };
    let mut caret = old.clone();
    paint_rect(&mut caret, 200, 200, 1, 20, [240, 240, 240, 255]);
    assert!(!left_text_in_area(
        &old.data,
        &caret.data,
        old.width,
        old.height,
        area,
        "hello",
    ));
    assert!(!small_change_in_area(
        &old.data,
        &caret.data,
        old.width,
        old.height,
        Some(area),
        None,
    ));

    let mut typed = old.clone();
    paint_rect(&mut typed, 200, 204, 16, 10, [240, 240, 240, 255]);
    assert!(left_text_in_area(
        &old.data,
        &typed.data,
        old.width,
        old.height,
        area,
        "hello",
    ));
    assert!(small_change_in_area(
        &old.data,
        &typed.data,
        old.width,
        old.height,
        Some(area),
        None,
    ));

    // snapshot_click_patch_from_frame with multi-monitor origin offset.
    let p1 =
        snapshot_click_patch_from_frame(&old.data, old.width, old.height, [-1920, 0], -1520, 300)
            .expect("valid patch");
    let p2 = snapshot_click_patch_from_frame(
        &glow.data,
        glow.width,
        glow.height,
        [-1920, 0],
        -1520,
        300,
    )
    .expect("valid patch");
    assert_eq!(p1.width, CLICK_PATCH_WIDTH);
    assert_eq!(p1.height, CLICK_PATCH_HEIGHT);
    assert!(p1.matches_patch(&p1));
    assert!(!p1.matches_patch(&p2));
}

#[test]
fn movement_analyzer_lively_safety_hover_cache_pre_click_and_calm_settler() {
    // 1. MovementAnalyzer separates animated background from static button interior.
    let step = TargetStepKind::ClickNorm { x: 500.0, y: 500.0 };
    let button_box = NormRect {
        x: 460.0,
        y: 460.0,
        w: 80.0,
        h: 80.0,
    };
    let mut analyzer = MovementAnalyzer::new(step, None, Some(button_box));

    let make_anim = |phase: u8, button_color: [u8; 4]| {
        let mut f = solid_frame(500, 300, 30, 30, 30);
        paint_rect(
            &mut f,
            140,
            105,
            50,
            90,
            [phase, phase.wrapping_mul(3), 255u8.wrapping_sub(phase), 255],
        );
        paint_rect(&mut f, 230, 138, 40, 24, button_color);
        f
    };

    let baseline = make_anim(10, [60, 140, 240, 255]);
    let mut profile = None;
    for p in [10u8, 80, 160, 40, 190, 90, 230] {
        let f = make_anim(p, [60, 140, 240, 255]);
        if let MovementPoll::Lively(prof) = analyzer.observe_frame(&f.data, f.width, f.height) {
            profile = Some(prof);
        }
    }
    let prof = profile.expect("3 lively rounds must yield LivelyMotionProfile");
    assert!(!prof.spot_animates_itself);

    let now_anim = make_anim(210, [60, 140, 240, 255]);
    assert!(evaluate_lively_surface_safety(
        &prof,
        &baseline,
        &now_anim,
        true,
        false,
        true,
        Some(ControlIdentityCheck::Matched),
    ));
    // Late or Changed control check is rejected on lively surface.
    assert!(!evaluate_lively_surface_safety(
        &prof,
        &baseline,
        &now_anim,
        true,
        false,
        true,
        Some(ControlIdentityCheck::Late),
    ));

    // 2. HoverBaselineCache reuses within < 5 thousandths and misses at >= 5.
    let mut hover_cache = HoverBaselineCache::new();
    hover_cache.record(500.0, 500.0, baseline.clone());
    assert!(hover_cache.frame_for(504.9, 495.1).is_some());
    assert!(hover_cache.frame_for(505.0, 500.0).is_none());
    hover_cache.clear();
    assert!(hover_cache.frame_for(500.0, 500.0).is_none());

    // 3. evaluate_pre_click_target verdicts.
    let focus = FocusSnapshot {
        window_id: "hwnd:100".to_string(),
        source_id: None,
        frame: Some(NormRect {
            x: 0.0,
            y: 0.0,
            w: 1000.0,
            h: 1000.0,
        }),
        field: None,
        user_clicks: Some(3),
        user_strokes: Some(5),
    };
    let stateless_ctrl = BoundTargetControl {
        window_id: "hwnd:100".to_string(),
        control_id: "btn-ok".to_string(),
        norm_box: button_box,
        has_boolean_state: false,
        requires_strict_identity: false,
    };
    let stateful_ctrl = BoundTargetControl {
        has_boolean_state: true,
        ..stateless_ctrl.clone()
    };

    // Late helper on stateful control -> LateHelperOnStatefulTarget.
    assert_eq!(
        evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &baseline,
            step,
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&stateful_ctrl),
            control_check: Some(ControlIdentityCheck::Late),
            expected_focus: Some(&focus),
            current_focus: Some(&focus),
            painted_retry_frame: None,
            lively_profile: None,
        }),
        TargetCheckVerdict::Stale(TargetStaleReason::LateHelperOnStatefulTarget)
    );

    // Late helper on stateless control with matching focus + clean pixels -> Stable.
    assert_eq!(
        evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &baseline,
            step,
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&stateless_ctrl),
            control_check: Some(ControlIdentityCheck::Late),
            expected_focus: Some(&focus),
            current_focus: Some(&focus),
            painted_retry_frame: None,
            lively_profile: None,
        }),
        TargetCheckVerdict::Stable
    );

    // Late helper on stateless control with drifted pixels -> LateHelperWithPixelDrift.
    assert_eq!(
        evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &now_anim,
            step,
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&stateless_ctrl),
            control_check: Some(ControlIdentityCheck::Late),
            expected_focus: Some(&focus),
            current_focus: Some(&focus),
            painted_retry_frame: None,
            lively_profile: None,
        }),
        TargetCheckVerdict::Stale(TargetStaleReason::LateHelperWithPixelDrift)
    );

    // User clicks changed between expected_focus and current_focus -> UserInputIntervened.
    let mut user_clicked = focus.clone();
    user_clicked.user_clicks = Some(4);
    assert_eq!(
        evaluate_pre_click_target(&PreClickCheckInput {
            baseline: &baseline,
            current: &baseline,
            step,
            area: None,
            is_ordinary_action: true,
            is_background_mode: false,
            is_plain_click: true,
            target_control: Some(&stateless_ctrl),
            control_check: Some(ControlIdentityCheck::Matched),
            expected_focus: Some(&focus),
            current_focus: Some(&user_clicked),
            painted_retry_frame: None,
            lively_profile: None,
        }),
        TargetCheckVerdict::Stale(TargetStaleReason::UserInputIntervened)
    );

    // Lively profile rescue -> StableLivelySurface.
    let lively_verdict = evaluate_pre_click_target(&PreClickCheckInput {
        baseline: &baseline,
        current: &now_anim,
        step,
        area: None,
        is_ordinary_action: true,
        is_background_mode: false,
        is_plain_click: true,
        target_control: Some(&stateless_ctrl),
        control_check: Some(ControlIdentityCheck::Matched),
        expected_focus: Some(&focus),
        current_focus: Some(&focus),
        painted_retry_frame: None,
        lively_profile: Some(&prof),
    });
    assert_eq!(
        lively_verdict,
        TargetCheckVerdict::StableLivelySurface {
            glowing_button: false,
        }
    );
    assert!(lively_verdict.is_safe_to_click());

    // Brief redraw with recovery -> StableAfterBriefRedraw.
    let painted_verdict = evaluate_pre_click_target(&PreClickCheckInput {
        baseline: &baseline,
        current: &now_anim,
        step,
        area: None,
        is_ordinary_action: true,
        is_background_mode: false,
        is_plain_click: true,
        target_control: Some(&stateless_ctrl),
        control_check: Some(ControlIdentityCheck::Matched),
        expected_focus: Some(&focus),
        current_focus: Some(&focus),
        painted_retry_frame: Some(&baseline),
        lively_profile: None,
    });
    assert_eq!(painted_verdict, TargetCheckVerdict::StableAfterBriefRedraw);

    // 4. CalmTargetSettler and wait_until_target_calm_with.
    let f1 = solid_frame(320, 200, 20, 20, 20);
    let mut f2 = f1.clone();
    paint_rect(&mut f2, 120, 70, 80, 60, [200, 80, 80, 255]);
    let f3 = f2.clone();
    let mut queue = VecDeque::from(vec![f1.clone(), f2, f3.clone()]);
    let mut slept_ms = 0u64;
    let settled = wait_until_target_calm_with(
        step,
        None,
        || queue.pop_front(),
        || true,
        |d| slept_ms += d.as_millis() as u64,
    );
    assert_eq!(settled, Some(f3));
    assert_eq!(slept_ms, 2 * RECHECK_POLL_DELAY_MS);

    // Settler fails closed if user_stayed becomes false or timeout elapses.
    let mut settler = CalmTargetSettler::new(step, None);
    assert_eq!(
        settler.feed_frame(f1.clone(), 0, true),
        CalmStepOutcome::KeepPolling
    );
    assert_eq!(
        settler.feed_frame(f1.clone(), CALM_SETTLE_TIMEOUT_MS, true),
        CalmStepOutcome::TimedOutOrDrifted
    );
    let mut settler2 = CalmTargetSettler::new(step, None);
    assert_eq!(
        settler2.feed_frame(f1, 0, false),
        CalmStepOutcome::TimedOutOrDrifted
    );
    assert_eq!(CALM_MAX_POLLS, 11);
}
