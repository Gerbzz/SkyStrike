//! Measures delivery to a private, hidden test-only window. No desktop injection.
use super::{FREEHAND_STROKE_PX_PER_MS, run_freehand_stroke_points_with};
use skystrike_core::{
    parser::{PlannerResponse, parse_planner_response_in_space},
    types::{ActionCommand, CoordinateSpace},
};
use std::{
    cell::RefCell,
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::{HWND, LPARAM, LRESULT, WPARAM},
        UI::WindowsAndMessaging::*,
    },
    core::w,
};
thread_local! {
 static HITS:RefCell<Vec<(u32,i32,i32)>>=const {RefCell::new(Vec::new())};
}
unsafe extern "system" fn receive(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if msg == WM_MOUSEWHEEL {
        HITS.with_borrow_mut(|hits| hits.push((msg, (wp.0 >> 16) as i16 as i32, 0)));
        LRESULT(0)
    } else if matches!(msg, WM_LBUTTONDOWN | WM_MOUSEMOVE | WM_LBUTTONUP) {
        HITS.with_borrow_mut(|hits| hits.push((msg, (lp.0 & 65535) as i32, (lp.0 >> 16) as i32)));
        LRESULT(0)
    } else {
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }
}
#[tokio::test]
#[ignore = "explicit local canvas timing benchmark"]
async fn drawing_receiver() {
    let fixture = if std::env::var_os("SKYSTRIKE_TEST_CURVES").is_some() {
        include_str!("puppy-curves.actions")
    } else {
        include_str!("puppy.actions")
    };
    let PlannerResponse::Actions(actions) =
        parse_planner_response_in_space(fixture, CoordinateSpace::Norm1000, 1000, 680).unwrap()
    else {
        panic!()
    };
    let actions = if let Some((head, tail)) = fixture.split_once(" fit 0 0 1000 1000 ") {
        // Reuse the canvas in the streamed reply. Require point-for-point equality
        // with the long form before counting actual messages at the receiver.
        let mut short = format!(
            "{head} fit 0 0 1000 1000 {}",
            tail.replace(" fit 0 0 1000 1000 ", " same ")
        );
        if std::env::var_os("SKYSTRIKE_TEST_CURVES").is_some() {
            // Known paired paths of this fixture. Validate the short representation
            // against the independently specified full paths before delivery.
            short = short
                .lines()
                .enumerate()
                .map(|(n, line)| {
                    if [3, 10, 13, 16, 19, 21, 23].contains(&n) {
                        "mirror"
                    } else {
                        line
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
        }
        let mut stream = skystrike_core::parser::IncrementalActionParser::new(
            CoordinateSpace::Norm1000,
            1000,
            680,
        );
        let streamed: Vec<_> = short
            .as_bytes()
            .chunks(7)
            .flat_map(|part| stream.push_delta(std::str::from_utf8(part).unwrap()))
            .collect();
        assert_eq!(streamed, actions);
        let validated =
            parse_planner_response_in_space(&short, CoordinateSpace::Norm1000, 1000, 680).unwrap();
        assert_eq!(validated, PlannerResponse::Actions(streamed.clone()));
        println!(
            "drawing fixture bytes={} compact={} terminal_geometry_match=true",
            fixture.len(),
            short.len()
        );
        streamed
    } else {
        actions
    };
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_NOACTIVATE,
            w!("STATIC"),
            w!("SkyStrike hidden canvas"),
            WS_POPUP,
            0,
            0,
            1000,
            680,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    };
    let original = unsafe { SetWindowLongPtrW(hwnd, GWLP_WNDPROC, receive as *const () as isize) };
    assert_ne!(original, 0);
    let send = |msg, x: i32, y: i32| unsafe {
        SendMessageW(
            hwnd,
            msg,
            Some(WPARAM(usize::from(msg != WM_LBUTTONUP))),
            Some(LPARAM(((y << 16) | x) as isize)),
        );
    };
    let (mut checks, mut moves) = (0, 0);
    let start = Instant::now();
    let mut paths = String::new();
    let mut first_movement = None;
    for action in &actions {
        let ActionCommand::Stroke { points } = action else {
            panic!()
        };
        HITS.with_borrow_mut(Vec::clear);
        send(WM_LBUTTONDOWN, points[0].0, points[0].1);
        let mut expected = vec![(WM_LBUTTONDOWN, points[0].0, points[0].1)];
        run_freehand_stroke_points_with(
            points,
            FREEHAND_STROKE_PX_PER_MS,
            |x, y| {
                assert!((0..1000).contains(&x) && (0..680).contains(&y));
                checks += 1;
                Ok(())
            },
            |x, y| {
                first_movement.get_or_insert(start.elapsed());
                moves += 1;
                expected.push((WM_MOUSEMOVE, x, y));
                send(WM_MOUSEMOVE, x, y);
                Ok(())
            },
            |ms| tokio::time::sleep(Duration::from_millis(ms)),
        )
        .await
        .unwrap();
        let &(x, y) = points.last().unwrap();
        send(WM_LBUTTONUP, x, y);
        expected.push((WM_LBUTTONUP, x, y));
        HITS.with_borrow(|hits| {
            assert_eq!(hits, &expected);
            let mut delivered = hits.iter();
            for &(x, y) in points {
                assert!(
                    delivered.any(|&(_, px, py)| (px, py) == (x, y)),
                    "Lost original vertex"
                );
            }
            for (_, x, y) in hits {
                paths.push_str(&format!("{x},{y} "));
            }
            paths.push('\n');
        });
    }
    let ms = start.elapsed().as_millis();
    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_WNDPROC, original);
        DestroyWindow(hwnd).unwrap();
    }
    assert!(checks >= moves + actions.len());
    println!(
        "Playback only, first delivered motion after {} µs",
        first_movement.unwrap().as_micros()
    );
    println!(
        "strokes={} checks={checks} received_moves={moves} elapsed_ms={ms}",
        actions.len()
    );
    if let Some(file) = std::env::var_os("SKYSTRIKE_CANVAS_TRACE") {
        std::fs::write(file, paths).unwrap();
    }
}

#[tokio::test]
async fn dense_segments_keep_waypoints_and_abort_inside_a_coalesced_segment() {
    let mut received = vec![];
    let mut checked = vec![];
    let res = run_freehand_stroke_points_with(
        &[(0, 0), (2, 1), (3, 1), (11, 1)],
        FREEHAND_STROKE_PX_PER_MS,
        |x, y| {
            checked.push((x, y));
            if x == 7 { Err("pause".into()) } else { Ok(()) }
        },
        |x, y| {
            received.push((x, y));
            Ok(())
        },
        |_| async {},
    )
    .await;
    assert_eq!(res.unwrap_err(), "pause");
    assert_eq!(received, [(2, 1), (3, 1)]);
    assert_eq!(checked.last(), Some(&(7, 1)));
    assert_eq!(checked.len(), 10);
}

#[tokio::test]
async fn deadline_pacing_aborts_before_the_rejected_sample() {
    let mut guards = 0;
    let mut received = Vec::new();
    let result = run_freehand_stroke_points_with(
        &[(0, 0), (32, 0), (32, 32)],
        FREEHAND_STROKE_PX_PER_MS,
        |_, _| {
            guards += 1;
            if guards == 5 {
                return Err("takeover".to_owned());
            }
            Ok(())
        },
        |x, y| {
            received.push((x, y));
            Ok(())
        },
        |_| async {},
    )
    .await;
    assert_eq!(result.unwrap_err(), "takeover");
    assert_eq!(received, [(8, 0), (16, 0), (24, 0), (32, 0)]);
}

/// Deliver only to a private, never-shown control. Global keyboard injection
/// and live foreground handoff are deliberately outside this receiver test.
#[test]
#[ignore = "explicit hidden Windows edit receiver"]
fn private_editor_receiver() {
    use skystrike_core::instant::{InstantContext, match_instant};
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_NOACTIVATE,
            w!("EDIT"),
            w!(""),
            WS_POPUP,
            0,
            0,
            480,
            60,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    };
    assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
    let mut expected = String::new();
    for (phrase, exact, limit) in [
        ("Type in hello from Gerbs", "hello from Gerbs", 1),
        ("type \" — café!\"", " — café!", 32),
    ] {
        let Some(ActionCommand::Type { text }) = match_instant(phrase, &InstantContext::default())
        else {
            panic!("dictation rejected")
        };
        assert_eq!(text, exact);
        for part in super::typing_batches(&text, limit).unwrap() {
            for unit in part.encode_utf16() {
                unsafe {
                    SendMessageW(hwnd, WM_CHAR, Some(WPARAM(unit as usize)), Some(LPARAM(1)));
                }
            }
        }
        expected.push_str(exact);
        let mut got = [0u16; 96];
        let n = unsafe { GetWindowTextW(hwnd, &mut got) };
        assert_eq!(String::from_utf16(&got[..n as usize]).unwrap(), expected);
        println!(
            "Hidden editor confirmed exact text after {} UTF-16 units",
            n
        );
    }
    unsafe { DestroyWindow(hwnd).unwrap() };
}

#[test]
#[ignore = "Uses an invisible Win32 receiver only. No OS input injection."]
fn wheel_receiver() {
    use windows::Win32::UI::Input::KeyboardAndMouse::MOUSEEVENTF_WHEEL;
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_NOACTIVATE,
            w!("STATIC"),
            w!("SkyStrike wheel test"),
            WS_POPUP,
            0,
            0,
            640,
            400,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    };
    assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
    let original = unsafe { SetWindowLongPtrW(hwnd, GWLP_WNDPROC, receive as *const () as isize) };
    assert_ne!(original, 0);
    HITS.with_borrow_mut(Vec::clear);
    let expected = [-120, -120, -120, -36, -36, -36, 120, 120, 120, 36, 36, 36];
    for delta in expected {
        let input = super::mouse_event(MOUSEEVENTF_WHEEL, delta as u32);
        let mouse = unsafe { input.Anonymous.mi };
        assert_eq!(mouse.dwFlags, MOUSEEVENTF_WHEEL);
        assert_eq!(mouse.dwExtraInfo, super::SKYSTRIKE_EXTRA_INFO);
        unsafe {
            SendMessageW(
                hwnd,
                WM_MOUSEWHEEL,
                Some(WPARAM((mouse.mouseData << 16) as usize)),
                Some(LPARAM(0)),
            );
        }
    }
    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_WNDPROC, original);
        DestroyWindow(hwnd).unwrap();
    }
    let got = HITS.with_borrow(|h| h.iter().map(|v| v.1).collect::<Vec<_>>());
    assert_eq!(got, expected);
    println!("Hidden WM_MOUSEWHEEL receiver saw {got:?}");
}
