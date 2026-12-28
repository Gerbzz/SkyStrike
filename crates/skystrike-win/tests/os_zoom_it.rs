//! Integration tests for [`skystrike_win::os_zoom`], mirroring OpenSky's `test/zoom.test.js`
//! and verifying all public close-up state machine, validation, crop geometry, stability,
//! async view, and coordinate back-projection invariants.

use std::cell::RefCell;
use std::future::Future;
use std::pin::pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use serde_json::{Value, json};
use skystrike_core::{ActionCommand, CoordinateSpace, MouseButton};
use skystrike_win::WinError;
use skystrike_win::os_zoom::{
    AsyncFrameBinding, AsyncZoomClient, AsyncZoomView, BASE_DESKTOP_TOOL_DESCRIPTION,
    BoxZoomFuture, CLOSEUP_JPEG_QUALITY, CropRegion, DETAIL_PROMPT, DisplayBounds, FULL_PROMPT,
    FrameBinding, MAX_CLOSEUP_EDGE_PX, MAX_CLOSEUPS_PER_REQUEST, MAX_SCROLL_DELTA,
    MAX_STEPS_PER_BATCH, MAX_ZOOM_SPAN, MIN_RECORD_SECONDS, MIN_ZOOM_SPAN, MISSING_SCREEN_IMAGE,
    ModelStep, NORM_AXIS_MAX, OUTDATED_PROMPT, OVERVIEW_JPEG_QUALITY, PAUSED_TARGET_CHANGED,
    PixelCropRect, ResolvedBatch, StepEffect, WRONG_CLOSEUP_NESTED, WRONG_CLOSEUP_SHAPE,
    WRONG_CLOSEUP_USED, WrongCloseupKind, ZOOM_INSTRUCTIONS, ZoomBox, ZoomClient, ZoomError,
    ZoomShot, ZoomView, back_project_action_command, back_project_norm1000_point,
    back_project_norm1000_rect, back_project_to_desktop_pixels, build_zoom_shot_with_encoder,
    compute_crop_rect, desktop_tool_schema, downscale_bgra_max_edge, encode_base64,
    encode_jpeg_data_url, encode_png_data_url, extract_closeup_bgra, inside_crop_axis,
    is_valid_control_ref, is_valid_inline_image, js_math_round, matches_crop, next_look_index,
    translate_step, valid_region, valid_region_f64, valid_region_json, validate_model_steps,
    validate_steps, verify_zoom_region_stable,
};

fn picture(label: &str) -> String {
    encode_jpeg_data_url(label.as_bytes()).expect("non-empty JPEG data URL")
}

const SAMPLE_BOX: ZoomBox = ZoomBox {
    x: 600,
    y: 250,
    w: 200,
    h: 150,
};

#[derive(Debug, Default)]
struct MockLog {
    frames: usize,
    zooms: Vec<(ZoomBox, String, Option<u64>)>,
    observed: Vec<(String, bool)>,
    binds: Vec<String>,
    actions: Vec<(String, Vec<ModelStep>)>,
}

struct MockBinding {
    id: u64,
    frame: String,
    log: Rc<RefCell<MockLog>>,
    unsent_flag: bool,
}

impl FrameBinding for MockBinding {
    type Output = ();

    fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
        if steps.len() == 1 && steps[0].action == "click_control" {
            return Ok(vec![ModelStep::point(
                "click",
                420.0,
                310.0,
                steps[0].effect.unwrap_or(StepEffect::None),
            )]);
        }
        Ok(steps.to_vec())
    }

    fn unsent(&self) -> bool {
        self.unsent_flag
    }

    fn execute(&mut self, steps: &[ModelStep]) -> Result<Self::Output, ZoomError> {
        self.log
            .borrow_mut()
            .actions
            .push((self.frame.clone(), steps.to_vec()));
        Ok(())
    }
}

type ShotHandler =
    Box<dyn FnMut(ZoomBox, &str, Option<MockBinding>) -> Result<ZoomShot, ZoomError>>;

type ObserveCallback = Box<dyn FnMut(&str, bool)>;

struct MockClient {
    log: Rc<RefCell<MockLog>>,
    next_binding_id: u64,
    zoom_enabled: bool,
    uses_binding_flag: bool,
    control_refs: bool,
    full_img: String,
    updated_img: String,
    closeup_img: String,
    shot_override: Option<ShotHandler>,
    on_frame: Option<Box<dyn FnMut()>>,
    on_observe: Option<ObserveCallback>,
    bind_returns_none: bool,
}

impl MockClient {
    fn new() -> (Self, Rc<RefCell<MockLog>>) {
        let log = Rc::new(RefCell::new(MockLog::default()));
        (
            Self {
                log: Rc::clone(&log),
                next_binding_id: 0,
                zoom_enabled: true,
                uses_binding_flag: true,
                control_refs: false,
                full_img: picture("full"),
                updated_img: picture("same sample as the close-up"),
                closeup_img: picture("close-up"),
                shot_override: None,
                on_frame: None,
                on_observe: None,
                bind_returns_none: false,
            },
            log,
        )
    }
}

impl ZoomClient for MockClient {
    type Binding = MockBinding;
    type ActOutput = ();

    fn supports_zoom(&self) -> bool {
        self.zoom_enabled
    }

    fn uses_binding(&self) -> bool {
        self.uses_binding_flag
    }

    fn supports_control_refs(&self) -> bool {
        self.control_refs
    }

    fn frame(&mut self) -> Result<String, ZoomError> {
        self.log.borrow_mut().frames += 1;
        if let Some(ref mut hook) = self.on_frame {
            hook();
        }
        Ok(self.full_img.clone())
    }

    fn zoom(
        &mut self,
        zoom_box: ZoomBox,
        source_frame: &str,
        bound: Option<Self::Binding>,
    ) -> Result<ZoomShot, ZoomError> {
        let bound_id = bound.as_ref().map(|b| b.id);
        self.log
            .borrow_mut()
            .zooms
            .push((zoom_box, source_frame.to_string(), bound_id));
        if let Some(ref mut handler) = self.shot_override {
            return handler(zoom_box, source_frame, bound);
        }
        Ok(ZoomShot {
            frame: self.updated_img.clone(),
            image: self.closeup_img.clone(),
            region: CropRegion::from(SAMPLE_BOX),
            bounds: None,
        })
    }

    fn observe(&mut self, frame: &str, share_hints: bool) -> Result<Option<String>, ZoomError> {
        self.log
            .borrow_mut()
            .observed
            .push((frame.to_string(), share_hints));
        if let Some(ref mut hook) = self.on_observe {
            hook(frame, share_hints);
        }
        Ok(Some("Full-screen hints".into()))
    }

    fn bind(&mut self, frame: &str) -> Result<Option<Self::Binding>, ZoomError> {
        self.log.borrow_mut().binds.push(frame.to_string());
        if self.bind_returns_none {
            return Ok(None);
        }
        self.next_binding_id += 1;
        Ok(Some(MockBinding {
            id: self.next_binding_id,
            frame: frame.to_string(),
            log: Rc::clone(&self.log),
            unsent_flag: false,
        }))
    }
}

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut pinned = pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("mock future unexpectedly returned Pending"),
    }
}

#[test]
fn model_tools_require_known_effect_on_every_step_before_first_action() {
    let click = json!({"action": "click", "x": 500, "y": 200, "effect": "none"});
    let invalid_steps = [
        json!([click, {"action": "press", "text": "Enter"}]),
        json!([click, {"action": "press", "text": "Enter", "effect": null}]),
        json!([click, {"action": "press", "text": "Enter", "effect": "unknown"}]),
        json!([click, {"action": "press", "text": "Enter", "effect": 0}]),
    ];

    for batch in invalid_steps {
        let (client, log) = MockClient::new();
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();

        let err = view.resolve_json(&batch).unwrap_err();
        assert!(err.is_recoverable());
        assert_eq!(err.to_string(), "The model sent an invalid response.");
        assert!(err.hint().unwrap().contains("effect from the list"));
        let retry = err.plan_again_prompt().unwrap();
        assert!(retry.starts_with("Nothing ran."));
        assert!(log.borrow().actions.is_empty());
    }

    // Built-in command validation does not require a model `effect` field.
    let builtin_scroll = ModelStep {
        action: "scroll".into(),
        x: None,
        y: None,
        w: None,
        h: None,
        text: None,
        dy: Some(300),
        seconds: None,
        ref_id: None,
        effect: None,
        extra: serde_json::Map::new(),
    };
    assert!(validate_steps(&[builtin_scroll]).is_ok());

    for (raw, expected) in [
        ("none", StepEffect::None),
        ("pay", StepEffect::Pay),
        ("delete", StepEffect::Delete),
        ("run", StepEffect::Run),
        ("send", StepEffect::Send),
        ("move", StepEffect::Move),
        ("agree", StepEffect::Agree),
    ] {
        assert_eq!(StepEffect::parse(raw), Some(expected));
        assert_eq!(expected.as_str(), raw);
    }
    assert_eq!(StepEffect::parse("unknown"), None);
}

#[test]
fn closeup_sends_only_closeup_while_desktop_stays_bound_to_matching_full_frame() {
    let (client, log) = MockClient::new();
    let full = client.full_img.clone();
    let updated = client.updated_img.clone();
    let closeup = client.closeup_img.clone();
    let mut view = ZoomView::new(client);

    // Schema exposes zoom when client supports it, and excludes zoom otherwise.
    let tool_with_zoom = view.desktop_tool();
    assert!(tool_with_zoom.to_string().contains("\"zoom\""));
    assert!(
        tool_with_zoom["description"]
            .as_str()
            .unwrap()
            .ends_with(ZOOM_INSTRUCTIONS)
    );
    let base_schema = desktop_tool_schema(false, false);
    assert!(!base_schema.to_string().contains("\"zoom\""));
    assert_eq!(
        base_schema["description"].as_str().unwrap(),
        BASE_DESKTOP_TOOL_DESCRIPTION
    );

    // Initial full-screen read.
    let start = view.read(|| true, None).unwrap().unwrap();
    assert_eq!(start.image, full);
    assert_eq!(start.prompt, "");
    assert_eq!(start.hint, "Full-screen hints");
    assert!(view.region().is_none());

    // Resolve zoom and read close-up.
    let zoom_step = ModelStep::zoom(600, 250, 200, 150);
    let ResolvedBatch::Zoom(zbox) = view.resolve(std::slice::from_ref(&zoom_step)).unwrap() else {
        panic!("expected zoom batch");
    };
    assert_eq!(zbox, SAMPLE_BOX);
    assert_eq!(view.count(), 1);

    let detail = view.read(|| true, Some(zbox)).unwrap().unwrap();
    assert_eq!(detail.image, closeup);
    assert_ne!(detail.image, updated);
    assert_ne!(detail.image, full);
    assert_eq!(detail.prompt, DETAIL_PROMPT);
    assert!(detail.prompt.to_ascii_lowercase().contains("close-up"));
    // Full-screen hints must never leak into the close-up coordinate space.
    assert_eq!(detail.hint, "");
    assert_eq!(view.region(), Some(CropRegion::from(SAMPLE_BOX)));

    // Resolve point click in close-up space -> mapped to full-screen (700, 280) and bound to `updated`.
    let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
    let ResolvedBatch::Steps(mapped) = view.resolve(&[click]).unwrap() else {
        panic!("expected mapped steps");
    };
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].x, Some(700.0));
    assert_eq!(mapped[0].y, Some(280.0));
    view.act(&mapped).unwrap();

    // Next full-screen read restores full-screen prompt and hints.
    let end = view.read(|| true, None).unwrap().unwrap();
    assert_eq!(end.image, full);
    assert_eq!(end.prompt, FULL_PROMPT);
    assert_eq!(end.hint, "Full-screen hints");
    assert!(view.region().is_none());

    let recorded = log.borrow();
    assert_eq!(recorded.frames, 2);
    assert_eq!(recorded.zooms, vec![(SAMPLE_BOX, full, Some(1))]);
    assert_eq!(recorded.observed[1], (updated.clone(), false));
    assert_eq!(recorded.actions.len(), 1);
    assert_eq!(recorded.actions[0].0, updated);
    assert_eq!(recorded.actions[0].1[0].x, Some(700.0));
    assert_eq!(recorded.actions[0].1[0].y, Some(280.0));

    // Executor validator never accepts raw `zoom`.
    let err = validate_steps(&[zoom_step]).unwrap_err();
    assert_eq!(err.to_string(), "Unsupported action");
}

#[test]
fn answer_after_zoom_without_dispatching_any_actions() {
    let (client, log) = MockClient::new();
    let closeup = client.closeup_img.clone();
    let mut view = ZoomView::new(client);

    view.read(|| true, None).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };
    let detail = view.read(|| true, Some(zbox)).unwrap().unwrap();
    assert_eq!(detail.image, closeup);
    assert_eq!(detail.prompt, DETAIL_PROMPT);
    assert_eq!(detail.hint, "");
    assert_eq!(view.count(), 1);
    assert!(log.borrow().actions.is_empty());

    // Returning to full screen without acting still emits FULL_PROMPT.
    let back = view.read(|| true, None).unwrap().unwrap();
    assert_eq!(back.prompt, FULL_PROMPT);
    assert!(view.region().is_none());
    assert!(log.borrow().actions.is_empty());
}

#[test]
fn zoom_is_opt_in_bounded_read_only_and_always_separate_request() {
    // Opt-in: client without zoom hides zoom from tool schema and rejects zoom steps.
    let (mut unsupported_client, _) = MockClient::new();
    unsupported_client.zoom_enabled = false;
    let mut unsupported_view = ZoomView::new(unsupported_client);
    assert_eq!(
        unsupported_view.desktop_tool()["description"]
            .as_str()
            .unwrap(),
        BASE_DESKTOP_TOOL_DESCRIPTION
    );
    unsupported_view.read(|| true, None).unwrap();
    assert_eq!(
        unsupported_view.resolve(&[ModelStep::zoom(600, 250, 200, 150)]),
        Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape))
    );

    // Direct region validators.
    assert!(!valid_region_json(&Value::Null));
    assert!(valid_region(&ZoomBox {
        x: 990,
        y: 500,
        w: MIN_ZOOM_SPAN,
        h: MAX_ZOOM_SPAN,
    }));
    assert!(!valid_region_f64(f64::NAN, 250.0, 200.0, 150.0));
    assert!(!valid_region_f64(f64::INFINITY, 250.0, 200.0, 150.0));
    assert!(!valid_region_f64(1.5, 250.0, 200.0, 150.0));

    let (client, log) = MockClient::new();
    let mut view = ZoomView::new(client);
    view.read(|| true, None).unwrap();

    let zoom = json!({"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "none"});
    let click = json!({"action": "click", "x": 500, "y": 200, "effect": "none"});

    let malformed_batches = vec![
        json!([click, zoom]),
        json!([zoom, click]),
        json!([zoom, zoom]),
        json!([{"action": "zoom", "x": -1, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 1.5, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": "1", "w": 200, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 801, "y": 250, "w": 200, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": 851, "w": 200, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": 9, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 501, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": null, "h": 150, "effect": "none"}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "send"}]),
        json!([{"action": "zoom", "x": 600, "y": 250, "w": 200, "h": 150, "effect": "none", "text": "hidden"}]),
    ];

    for batch in malformed_batches {
        let err = view.resolve_json(&batch).unwrap_err();
        assert_eq!(err, ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
        assert_eq!(err.to_string(), "Invalid region");
        assert!(err.is_recoverable());
        assert_eq!(err.hint(), Some(WRONG_CLOSEUP_SHAPE));
        let prompt = err.plan_again_prompt().unwrap();
        assert!(prompt.contains("Nothing ran."));
        assert!(prompt.contains("w and h between 10 and 500"));
        assert_eq!(view.count(), 0);
    }

    // Typed ModelStep with NaN coordinate is also rejected as Shape without consuming budget.
    let mut nan_zoom = ModelStep::zoom(600, 250, 200, 150);
    nan_zoom.x = Some(f64::NAN);
    assert_eq!(
        view.resolve(&[nan_zoom]),
        Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape))
    );
    assert_eq!(view.count(), 0);
    assert!(log.borrow().zooms.is_empty());
    assert!(log.borrow().actions.is_empty());
}

#[test]
fn recoverable_closeup_corrections_shape_nested_and_budget_cap() {
    // 1) Wide zoom fails once with Shape hint, then corrected zoom succeeds.
    {
        let (client, log) = MockClient::new();
        let full = client.full_img.clone();
        let updated = client.updated_img.clone();
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();

        let wide_err = view
            .resolve(&[ModelStep::zoom(600, 250, 700, 150)])
            .unwrap_err();
        assert_eq!(wide_err, ZoomError::InvalidCloseup(WrongCloseupKind::Shape));
        let msg = wide_err.plan_again_prompt().unwrap();
        assert!(msg.contains("Nothing ran.") && msg.contains("w and h between 10 and 500"));

        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected corrected zoom");
        };
        view.read(|| true, Some(zbox)).unwrap();
        let ResolvedBatch::Steps(steps) = view
            .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::None)])
            .unwrap()
        else {
            panic!("expected mapped click");
        };
        view.act(&steps).unwrap();

        let rec = log.borrow();
        assert_eq!(rec.zooms, vec![(SAMPLE_BOX, full, Some(1))]);
        assert_eq!(rec.actions.len(), 1);
        assert_eq!(rec.actions[0].0, updated);
        assert_eq!(rec.actions[0].1[0].x, Some(700.0));
        assert_eq!(rec.actions[0].1[0].y, Some(280.0));
    }

    // 2) Nested zoom inside an active close-up returns Nested hint and keeps active close-up intact.
    {
        let (client, log) = MockClient::new();
        let updated = client.updated_img.clone();
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();
        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        view.read(|| true, Some(zbox)).unwrap();

        let nested_err = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap_err();
        assert_eq!(
            nested_err,
            ZoomError::InvalidCloseup(WrongCloseupKind::Nested)
        );
        assert_eq!(nested_err.hint(), Some(WRONG_CLOSEUP_NESTED));
        assert!(
            nested_err
                .plan_again_prompt()
                .unwrap()
                .contains("already is a close-up")
        );
        assert_eq!(view.count(), 1);

        let ResolvedBatch::Steps(steps) = view
            .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::None)])
            .unwrap()
        else {
            panic!("expected click after nested rejection");
        };
        view.act(&steps).unwrap();
        assert_eq!(log.borrow().zooms.len(), 1);
        assert_eq!(log.borrow().actions[0].0, updated);
        assert_eq!(log.borrow().actions[0].1[0].x, Some(700.0));
    }

    // 3) Budget cap: 3 close-ups allowed; 4th returns Used hint; full-screen click still works.
    {
        let (client, log) = MockClient::new();
        let full = client.full_img.clone();
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();

        for _ in 0..MAX_CLOSEUPS_PER_REQUEST {
            let ResolvedBatch::Zoom(zbox) = view
                .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
                .unwrap()
            else {
                panic!("expected zoom");
            };
            view.read(|| true, Some(zbox)).unwrap();
            let ResolvedBatch::Steps(wait_steps) = view.resolve(&[ModelStep::wait()]).unwrap()
            else {
                panic!("expected wait");
            };
            view.act(&wait_steps).unwrap();
            view.read(|| true, None).unwrap();
        }
        assert_eq!(view.count(), MAX_CLOSEUPS_PER_REQUEST);

        let used_err = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap_err();
        assert_eq!(used_err, ZoomError::InvalidCloseup(WrongCloseupKind::Used));
        assert_eq!(used_err.hint(), Some(WRONG_CLOSEUP_USED));
        assert!(
            used_err
                .plan_again_prompt()
                .unwrap()
                .contains("no close-ups left")
        );

        let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
        let ResolvedBatch::Steps(unmapped) = view.resolve(&[click]).unwrap() else {
            panic!("expected full-screen click");
        };
        assert_eq!(unmapped[0].x, Some(500.0));
        assert_eq!(unmapped[0].y, Some(200.0));
        view.act(&unmapped).unwrap();

        let rec = log.borrow();
        assert_eq!(rec.zooms.len(), 3);
        assert_eq!(rec.actions.last().unwrap().0, full);
    }
}

#[test]
fn closeup_allows_only_single_point_or_mark_and_bindings_are_single_use() {
    let (client, log) = MockClient::new();
    let updated = client.updated_img.clone();
    let mut view = ZoomView::new(client);

    view.read(|| true, None).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };
    view.read(|| true, Some(zbox)).unwrap();

    let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);

    // Multi-step batches and non-point actions are rejected on close-ups.
    assert_eq!(
        view.resolve(&[click.clone(), click]),
        Err(ZoomError::UnsupportedAction)
    );
    assert_eq!(
        view.resolve_json(&json!([{"action": "click", "effect": "none"}])),
        Err(ZoomError::InvalidBoundaryPosition)
    );
    for unsupported in [
        json!([{"action": "type", "effect": "none", "text": "word"}]),
        json!([{"action": "press", "effect": "none", "text": "Enter"}]),
        json!([{"action": "scroll", "effect": "none", "dy": 120}]),
        json!([{"action": "open", "effect": "none", "text": "notepad"}]),
        json!([{"action": "record", "effect": "none", "seconds": 3}]),
        json!([{"action": "copy_region", "effect": "none", "x": 600, "y": 250, "w": 200, "h": 150}]),
    ] {
        assert_eq!(
            view.resolve_json(&unsupported),
            Err(ZoomError::UnsupportedAction)
        );
    }

    // Exclusive right/bottom boundary and out-of-range coordinates.
    assert_eq!(
        view.resolve(&[ModelStep::point("click", 1000.0, 200.0, StepEffect::None)]),
        Err(ZoomError::InvalidBoundaryPosition)
    );
    assert_eq!(
        view.resolve(&[ModelStep::point("click", 500.0, 1000.0, StepEffect::None)]),
        Err(ZoomError::InvalidBoundaryPosition)
    );
    assert!(
        view.resolve(&[ModelStep::point("click", 500.0, 1001.0, StepEffect::None)])
            .is_err()
    );

    // Allowed point actions (`move`, `double_click`, `right_click`) and marks (`label`, `box`, `line`).
    for action in ["move", "double_click", "right_click"] {
        let ResolvedBatch::Steps(steps) = view
            .resolve(&[ModelStep::point(action, 500.0, 200.0, StepEffect::None)])
            .unwrap()
        else {
            panic!("expected {action}");
        };
        assert_eq!(steps[0].x, Some(700.0));
        assert_eq!(steps[0].y, Some(280.0));
    }

    let ResolvedBatch::Steps(label_steps) = view
        .resolve_json(
            &json!([{"action": "label", "x": 500, "y": 200, "text": "Find", "effect": "none"}]),
        )
        .unwrap()
    else {
        panic!("expected label");
    };
    assert_eq!(label_steps[0].x, Some(700.0));
    assert_eq!(label_steps[0].y, Some(280.0));

    let ResolvedBatch::Steps(box_steps) = view
        .resolve_json(
            &json!([{"action": "box", "x": 0, "y": 200, "w": 500, "h": 300, "effect": "none"}]),
        )
        .unwrap()
    else {
        panic!("expected box");
    };
    assert_eq!(box_steps[0].x, Some(600.0));
    assert_eq!(box_steps[0].y, Some(280.0));
    assert_eq!(box_steps[0].w, Some(100.0));
    assert_eq!(box_steps[0].h, Some(45.0));

    let ResolvedBatch::Steps(line_steps) = view
        .resolve_json(
            &json!([{"action": "line", "x": 250, "y": 500, "w": 500, "h": 200, "effect": "none"}]),
        )
        .unwrap()
    else {
        panic!("expected line");
    };
    assert_eq!(line_steps[0].x, Some(650.0));
    assert_eq!(line_steps[0].y, Some(325.0));
    assert_eq!(line_steps[0].w, Some(100.0));
    assert_eq!(line_steps[0].h, Some(30.0));

    // Sensitive effect is preserved, and the binding is strictly single-use.
    let ResolvedBatch::Steps(sensitive) = view
        .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::Delete)])
        .unwrap()
    else {
        panic!("expected sensitive click");
    };
    view.act(&sensitive).unwrap();
    let second = view.act(&sensitive).unwrap_err();
    assert_eq!(second, ZoomError::TargetChanged);
    assert_eq!(second.to_string(), PAUSED_TARGET_CHANGED);

    let rec = log.borrow();
    assert_eq!(rec.actions.len(), 1);
    assert_eq!(rec.actions[0].0, updated);
    assert_eq!(rec.actions[0].1[0].x, Some(700.0));
    assert_eq!(rec.actions[0].1[0].y, Some(280.0));
    assert_eq!(rec.actions[0].1[0].effect, Some(StepEffect::Delete));
}

#[test]
fn fractional_pixel_rounding_and_wait_restores_full_view() {
    let (mut client, log) = MockClient::new();
    let updated = client.updated_img.clone();
    client.shot_override = Some(Box::new(move |_, _, _| {
        Ok(ZoomShot {
            frame: updated.clone(),
            image: picture("close-up"),
            region: CropRegion {
                x: 600.5,
                y: 250.0,
                w: 199.5,
                h: 150.0,
            },
            bounds: None,
        })
    }));
    let mut view = ZoomView::new(client);
    view.read(|| true, None).unwrap();

    let zoom = ModelStep::zoom(600, 250, 200, 150);
    let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
    let wait = ModelStep::wait();

    for _ in 0..MAX_CLOSEUPS_PER_REQUEST {
        let ResolvedBatch::Zoom(zbox) = view.resolve(std::slice::from_ref(&zoom)).unwrap() else {
            panic!("expected zoom");
        };
        view.read(|| true, Some(zbox)).unwrap();

        let ResolvedBatch::Steps(mapped) = view.resolve(std::slice::from_ref(&click)).unwrap()
        else {
            panic!("expected click");
        };
        assert_eq!(mapped[0].x, Some(700.25));
        assert_eq!(mapped[0].y, Some(280.0));

        let ResolvedBatch::Steps(wait_steps) = view.resolve(std::slice::from_ref(&wait)).unwrap()
        else {
            panic!("expected wait");
        };
        view.act(&wait_steps).unwrap();

        let snap = view.read(|| true, None).unwrap().unwrap();
        assert_eq!(snap.prompt, FULL_PROMPT);

        let ResolvedBatch::Steps(unmapped) = view.resolve(std::slice::from_ref(&click)).unwrap()
        else {
            panic!("expected unmapped click");
        };
        assert_eq!(unmapped[0].x, Some(500.0));
        assert_eq!(unmapped[0].y, Some(200.0));
    }

    assert_eq!(
        view.resolve(&[zoom]),
        Err(ZoomError::InvalidCloseup(WrongCloseupKind::Used))
    );
    assert_eq!(log.borrow().actions.len(), 3);
    assert!(
        log.borrow()
            .actions
            .iter()
            .all(|(_, steps)| steps.len() == 1 && steps[0].action == "wait")
    );
}

#[test]
fn crop_consumes_original_binding_even_with_identical_images() {
    let still_current = Rc::new(RefCell::new(true));
    let flag = Rc::clone(&still_current);
    let (mut client, log) = MockClient::new();
    let full = client.full_img.clone();
    let expected_full = full.clone();

    client.shot_override = Some(Box::new(move |_zbox, src, bound| {
        assert_eq!(src, expected_full);
        assert_eq!(bound.as_ref().map(|b| b.id), Some(1));
        if !*flag.borrow() {
            return Err(ZoomError::TargetChanged);
        }
        panic!("stale observation should have failed");
    }));

    let mut view = ZoomView::new(client);
    view.read(|| true, None).unwrap();

    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };

    // Target drifts before the close-up is captured.
    *still_current.borrow_mut() = false;
    let err = view.read(|| true, Some(zbox)).unwrap_err();
    assert_eq!(err, ZoomError::TargetChanged);
    assert_eq!(err.to_string(), PAUSED_TARGET_CHANGED);
    assert!(log.borrow().actions.is_empty());

    // Original binding was already consumed prior to `zoom`, so `act` cannot run either.
    assert_eq!(
        view.act(&[ModelStep::point("click", 100.0, 100.0, StepEffect::None)]),
        Err(ZoomError::TargetChanged)
    );
}

#[test]
fn points_rounding_outside_inspected_logical_pixels_are_refused() {
    let (mut client, _) = MockClient::new();
    let updated = client.updated_img.clone();
    client.shot_override = Some(Box::new(move |_, _, _| {
        Ok(ZoomShot {
            frame: updated.clone(),
            image: picture("close-up"),
            region: CropRegion::from(SAMPLE_BOX),
            bounds: Some(DisplayBounds::new(1280, 720)),
        })
    }));
    let mut view = ZoomView::new(client);
    view.read(|| true, None).unwrap();

    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };
    view.read(|| true, Some(zbox)).unwrap();
    assert_eq!(view.bounds(), Some(DisplayBounds::new(1280, 720)));

    // 799.8 * 1280 / 1000 = 1023.744 -> rounds to 1024 (outside [768, 1024)).
    let err_x = view
        .resolve(&[ModelStep::point("click", 999.0, 200.0, StepEffect::None)])
        .unwrap_err();
    assert_eq!(err_x, ZoomError::InvalidBoundaryPosition);
    assert!(!err_x.is_recoverable());
    assert_eq!(err_x.to_string(), "Invalid position");

    // 399.85 * 720 / 1000 = 287.892 -> rounds to 288 (outside [180, 288)).
    let err_y = view
        .resolve(&[ModelStep::point("click", 500.0, 999.0, StepEffect::None)])
        .unwrap_err();
    assert_eq!(err_y, ZoomError::InvalidBoundaryPosition);
    assert!(!err_y.is_recoverable());

    // Interior point succeeds.
    let ResolvedBatch::Steps(ok) = view
        .resolve(&[ModelStep::point("click", 500.0, 200.0, StepEffect::None)])
        .unwrap()
    else {
        panic!("expected interior click");
    };
    assert_eq!(ok[0].x, Some(700.0));
    assert_eq!(ok[0].y, Some(280.0));

    // Direct `inside_crop_axis` and `js_math_round` checks.
    assert!(inside_crop_axis(700.0, 600.0, 200.0, None));
    assert!(!inside_crop_axis(800.0, 600.0, 200.0, None));
    assert!(!inside_crop_axis(700.0, 600.0, 200.0, Some(0)));
    assert!(!inside_crop_axis(f64::NAN, 600.0, 200.0, Some(1280)));
    assert!(!inside_crop_axis(700.0, 600.0, 0.0, Some(1280)));

    assert_eq!(js_math_round(0.5), 1.0);
    assert_eq!(js_math_round(2.5), 3.0);
    assert_eq!(js_math_round(-0.5), 0.0);
    assert_eq!(js_math_round(-1.5), -1.0);
    assert_eq!(js_math_round(-1.6), -2.0);
    assert!(js_math_round(f64::NAN).is_nan());
}

#[test]
fn missing_stale_or_misaligned_closeups_abort_before_observe_or_bind() {
    let full = picture("full");
    let updated = picture("same sample as the close-up");
    let closeup = picture("close-up");

    let cases: Vec<(ZoomShot, ZoomError)> = vec![
        (
            ZoomShot {
                image: String::new(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomError::MissingScreenImage,
        ),
        (
            ZoomShot {
                image: closeup.clone(),
                frame: String::new(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomError::MissingScreenImage,
        ),
        (
            ZoomShot {
                image: "https://example.org/image".into(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomError::MissingScreenImage,
        ),
        (
            ZoomShot {
                image: updated.clone(),
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomError::MissingScreenImage,
        ),
        (
            ZoomShot {
                image: full,
                frame: updated.clone(),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: None,
            },
            ZoomError::MissingScreenImage,
        ),
        (
            ZoomShot {
                image: closeup.clone(),
                frame: updated.clone(),
                region: CropRegion {
                    x: 575.0,
                    ..CropRegion::from(SAMPLE_BOX)
                },
                bounds: None,
            },
            ZoomError::InvalidCropRegion,
        ),
        (
            ZoomShot {
                image: closeup.clone(),
                frame: updated.clone(),
                region: CropRegion {
                    h: f64::INFINITY,
                    ..CropRegion::from(SAMPLE_BOX)
                },
                bounds: None,
            },
            ZoomError::InvalidCropRegion,
        ),
        (
            ZoomShot {
                image: closeup,
                frame: updated,
                region: CropRegion::from(SAMPLE_BOX),
                bounds: Some(DisplayBounds::new(0, 720)),
            },
            ZoomError::InvalidCropRegion,
        ),
    ];

    for (bad_shot, expected_err) in cases {
        let (mut client, log) = MockClient::new();
        client.shot_override = Some(Box::new(move |_, _, _| Ok(bad_shot.clone())));
        let mut view = ZoomView::new(client);
        view.read(|| true, None).unwrap();

        let ResolvedBatch::Zoom(zbox) = view
            .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
            .unwrap()
        else {
            panic!("expected zoom");
        };
        let err = view.read(|| true, Some(zbox)).unwrap_err();
        assert_eq!(err, expected_err);
        // Only the initial full-screen observation & bind occurred; invalid close-up aborted early.
        assert_eq!(log.borrow().observed.len(), 1);
        assert_eq!(log.borrow().binds.len(), 1);
        assert!(log.borrow().actions.is_empty());
    }
}

#[test]
fn outdated_closeup_falls_back_to_full_screen_and_unmapped_coords() {
    let (mut client, log) = MockClient::new();
    let full = client.full_img.clone();
    client.shot_override = Some(Box::new(|_, _, _| {
        Err(ZoomError::OutdatedCloseup(PAUSED_TARGET_CHANGED.into()))
    }));
    let mut view = ZoomView::new(client);

    view.read(|| true, None).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };

    let fallback = view.read(|| true, Some(zbox)).unwrap().unwrap();
    assert_eq!(fallback.image, full);
    assert_eq!(fallback.prompt, OUTDATED_PROMPT);
    assert!(fallback.prompt.contains("no close-up"));
    assert!(fallback.prompt.contains("full-screen coordinates"));
    assert_eq!(fallback.hint, "Full-screen hints");
    assert!(view.region().is_none());

    let click = ModelStep::point("click", 500.0, 200.0, StepEffect::None);
    let ResolvedBatch::Steps(steps) = view.resolve(&[click]).unwrap() else {
        panic!("expected full-screen click");
    };
    assert_eq!(steps[0].x, Some(500.0));
    assert_eq!(steps[0].y, Some(200.0));
    view.act(&steps).unwrap();

    let rec = log.borrow();
    assert_eq!(rec.frames, 2);
    assert_eq!(rec.actions.len(), 1);
    assert_eq!(rec.actions[0].0, full);
    assert_eq!(rec.actions[0].1[0].x, Some(500.0));
}

#[test]
fn stop_interrupt_during_outdated_closeup_takes_no_extra_frame() {
    let current = Rc::new(RefCell::new(true));
    let flag = Rc::clone(&current);
    let (mut client, log) = MockClient::new();
    client.shot_override = Some(Box::new(move |_, _, _| {
        *flag.borrow_mut() = false;
        Err(ZoomError::OutdatedCloseup("Changed".into()))
    }));

    let mut view = ZoomView::new(client);
    view.read(|| *current.borrow(), None).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };

    let res = view.read(|| *current.borrow(), Some(zbox)).unwrap();
    assert!(res.is_none());
    assert_eq!(log.borrow().frames, 1);
    assert_eq!(log.borrow().observed.len(), 1);
    assert!(log.borrow().actions.is_empty());
}

#[test]
fn stop_interrupt_during_frame_zoom_or_observe_discards_crop_and_binding() {
    for phase in ["before_read", "frame", "zoom", "observe"] {
        let current = Rc::new(RefCell::new(true));
        let (mut client, log) = MockClient::new();
        let updated = client.updated_img.clone();

        if phase == "frame" {
            let f = Rc::clone(&current);
            client.on_frame = Some(Box::new(move || {
                *f.borrow_mut() = false;
            }));
        } else if phase == "zoom" {
            let f = Rc::clone(&current);
            let u = updated.clone();
            client.shot_override = Some(Box::new(move |_, _, _| {
                *f.borrow_mut() = false;
                Ok(ZoomShot {
                    frame: u.clone(),
                    image: picture("close-up"),
                    region: CropRegion::from(SAMPLE_BOX),
                    bounds: None,
                })
            }));
        } else if phase == "observe" {
            let f = Rc::clone(&current);
            let u = updated.clone();
            client.on_observe = Some(Box::new(move |frame, _share| {
                if frame == u {
                    *f.borrow_mut() = false;
                }
            }));
        }

        let mut view = ZoomView::new(client);
        if phase == "before_read" {
            *current.borrow_mut() = false;
            assert!(view.read(|| *current.borrow(), None).unwrap().is_none());
            assert_eq!(log.borrow().frames, 0);
        } else if phase == "frame" {
            assert!(view.read(|| *current.borrow(), None).unwrap().is_none());
            assert_eq!(log.borrow().frames, 1);
            assert!(log.borrow().observed.is_empty());
        } else {
            view.read(|| *current.borrow(), None).unwrap();
            let ResolvedBatch::Zoom(zbox) = view
                .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
                .unwrap()
            else {
                panic!("expected zoom");
            };
            assert!(
                view.read(|| *current.borrow(), Some(zbox))
                    .unwrap()
                    .is_none()
            );
            assert!(view.region().is_none());
        }

        assert!(log.borrow().actions.is_empty());
        assert_eq!(
            view.act(&[ModelStep::wait()]),
            Err(ZoomError::TargetChanged)
        );
    }
}

#[test]
fn corrected_plan_preserves_closeup_and_bound_frame() {
    let (client, log) = MockClient::new();
    let updated = client.updated_img.clone();
    let mut view = ZoomView::new(client);

    view.read(|| true, None).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };
    view.read(|| true, Some(zbox)).unwrap();

    // First plan omits `effect`: recoverable error, active close-up and bound frame stay intact.
    let err = view
        .resolve_json(&json!([{"action": "click", "x": 500, "y": 200}]))
        .unwrap_err();
    assert!(err.is_recoverable());
    assert!(err.plan_again_prompt().unwrap().starts_with("Nothing ran."));
    assert_eq!(view.region(), Some(CropRegion::from(SAMPLE_BOX)));

    // Corrected plan with `effect: "send"` resolves against the SAME close-up & bound frame.
    let ResolvedBatch::Steps(steps) = view
        .resolve_json(&json!([{"action": "click", "x": 500, "y": 200, "effect": "send"}]))
        .unwrap()
    else {
        panic!("expected corrected click");
    };
    view.act(&steps).unwrap();

    let rec = log.borrow();
    assert_eq!(rec.frames, 1);
    assert_eq!(rec.zooms.len(), 1);
    assert_eq!(rec.actions.len(), 1);
    assert_eq!(rec.actions[0].0, updated);
    assert_eq!(rec.actions[0].1[0].x, Some(700.0));
    assert_eq!(rec.actions[0].1[0].y, Some(280.0));
    assert_eq!(rec.actions[0].1[0].effect, Some(StepEffect::Send));
}

#[test]
fn crop_geometry_and_matches_crop_invariants_across_resolutions() {
    let resolutions = [
        (1280, 720),
        (1366, 768),
        (1536, 960),
        (1920, 1080),
        (2560, 1440),
        (3440, 1440),
        (3840, 2160),
        (1337, 777),
    ];
    let boxes = [
        ZoomBox::new_checked(0, 0, MIN_ZOOM_SPAN, MIN_ZOOM_SPAN).unwrap(),
        ZoomBox::new_checked(333, 177, 111, 223).unwrap(),
        ZoomBox::new_checked(500, 500, MAX_ZOOM_SPAN, MAX_ZOOM_SPAN).unwrap(),
        ZoomBox::new_checked(
            NORM_AXIS_MAX - MIN_ZOOM_SPAN,
            NORM_AXIS_MAX - MIN_ZOOM_SPAN,
            MIN_ZOOM_SPAN,
            MIN_ZOOM_SPAN,
        )
        .unwrap(),
    ];

    for (w, h) in resolutions {
        let bounds = DisplayBounds::new(w, h);
        for zbox in boxes {
            let PixelCropRect { rect, region } = compute_crop_rect(w, h, &zbox).unwrap();
            assert!(rect.width > 0 && rect.height > 0);
            assert!((rect.x as u32) + rect.width <= w);
            assert!((rect.y as u32) + rect.height <= h);
            assert!(matches_crop(&zbox, &region, Some(bounds)));
            assert!(matches_crop(&zbox, &region, None));
        }
    }

    // Invalid inputs to `compute_crop_rect`.
    assert_eq!(
        compute_crop_rect(0, 1080, &SAMPLE_BOX),
        Err(ZoomError::InvalidCropRegion)
    );
    assert_eq!(
        compute_crop_rect(1920, 0, &SAMPLE_BOX),
        Err(ZoomError::InvalidCropRegion)
    );
    assert_eq!(
        compute_crop_rect(
            1920,
            1080,
            &ZoomBox {
                x: -1,
                y: 0,
                w: 100,
                h: 100
            }
        ),
        Err(ZoomError::InvalidCropRegion)
    );

    // `matches_crop` rejects outward expansion (leading < 0) or > 1 pixel inward drift.
    let bounds = Some(DisplayBounds::new(1000, 1000));
    assert!(!matches_crop(
        &SAMPLE_BOX,
        &CropRegion {
            x: 599.5,
            y: 250.0,
            w: 200.5,
            h: 150.0,
        },
        bounds,
    ));
    assert!(!matches_crop(
        &SAMPLE_BOX,
        &CropRegion {
            x: 601.5,
            y: 250.0,
            w: 198.5,
            h: 150.0,
        },
        bounds,
    ));

    // `ZoomBox` <-> `ActionCommand::Zoom` conversions.
    let cmd = SAMPLE_BOX.to_action_command().unwrap();
    assert_eq!(ZoomBox::try_from_action(&cmd).unwrap(), SAMPLE_BOX);
    assert_eq!(
        ZoomBox::try_from_action(&ActionCommand::Wait { ms: 50 }),
        Err(ZoomError::UnsupportedAction)
    );
    assert_eq!(
        ZoomBox::try_from_action(&ActionCommand::Zoom {
            x: 0,
            y: 0,
            w: 5,
            h: 100,
        }),
        Err(ZoomError::InvalidCloseup(WrongCloseupKind::Shape))
    );
}

#[test]
fn bgra_extraction_stability_downscale_and_back_projection_pipeline() {
    let frame_w = 1920u32;
    let frame_h = 1080u32;
    let mut baseline = vec![32u8; (frame_w * frame_h * 4) as usize];
    for y in 370..390 {
        for x in 1335..1355 {
            let idx = (y * frame_w as usize + x) * 4;
            baseline[idx] = 0x16;
            baseline[idx + 1] = 0x73;
            baseline[idx + 2] = 0xF9;
            baseline[idx + 3] = 0xFF;
        }
    }

    let zbox = ZoomBox::new_checked(600, 250, 200, 200).unwrap();
    let extracted = extract_closeup_bgra(&baseline, frame_w, frame_h, &zbox).unwrap();
    assert_eq!(extracted.bounds, DisplayBounds::new(frame_w, frame_h));
    assert_eq!(
        extracted.bgra.len(),
        (extracted.rect.width * extracted.rect.height * 4) as usize
    );

    // Undersized buffer fails closed with MissingScreenImage.
    assert_eq!(
        extract_closeup_bgra(&baseline[..100], frame_w, frame_h, &zbox),
        Err(ZoomError::MissingScreenImage)
    );
    assert_eq!(
        verify_zoom_region_stable(&baseline[..100], &baseline, frame_w, frame_h, &zbox),
        Err(ZoomError::MissingScreenImage)
    );

    // Stable frame encodes overview (0.78) and close-up (0.92).
    let mut seen_qualities = Vec::new();
    let shot = build_zoom_shot_with_encoder(
        Some(&baseline),
        &baseline,
        frame_w,
        frame_h,
        &zbox,
        |bgra, w, h, q| {
            seen_qualities.push((w, h, q));
            Ok(format!("jpeg:{w}x{h}@{q:.2}:{}", bgra[0]).into_bytes())
        },
    )
    .unwrap();
    assert_eq!(seen_qualities.len(), 2);
    assert_eq!(seen_qualities[0].2, OVERVIEW_JPEG_QUALITY);
    assert_eq!(seen_qualities[1].2, CLOSEUP_JPEG_QUALITY);
    assert!(seen_qualities[0].0 <= MAX_CLOSEUP_EDGE_PX);
    assert!(seen_qualities[1].0 <= MAX_CLOSEUP_EDGE_PX);
    assert!(is_valid_inline_image(&shot.frame));
    assert!(is_valid_inline_image(&shot.image));
    assert_ne!(shot.frame, shot.image);
    assert!(matches_crop(&zbox, &shot.region, shot.bounds));

    // Mutate inside the zoom box -> OutdatedCloseup.
    let mut drifted = baseline.clone();
    for y in 280..340 {
        for x in 1180..1240 {
            let idx = (y * frame_w as usize + x) * 4;
            drifted[idx] = 240;
            drifted[idx + 1] = 240;
            drifted[idx + 2] = 240;
        }
    }
    let drift_err =
        verify_zoom_region_stable(&baseline, &drifted, frame_w, frame_h, &zbox).unwrap_err();
    assert!(drift_err.is_outdated());

    // Downscale: no-op when <= max_edge, proportional when > max_edge.
    let small = vec![99u8; (320 * 240 * 4) as usize];
    let (out_small, sw, sh) = downscale_bgra_max_edge(&small, 320, 240, 1440).unwrap();
    assert_eq!((sw, sh), (320, 240));
    assert_eq!(out_small.len(), small.len());

    let tall = vec![128u8; (600 * 1800 * 4) as usize];
    let (_, dw, dh) = downscale_bgra_max_edge(&tall, 600, 1800, MAX_CLOSEUP_EDGE_PX).unwrap();
    assert_eq!((dw, dh), (480, MAX_CLOSEUP_EDGE_PX));

    // Direct point, rect, desktop-pixel, and ActionCommand back-projection.
    let bounds = DisplayBounds::new(frame_w, frame_h);
    let origin = [-1920, 0];
    let (fx, fy) = back_project_norm1000_point(500.0, 500.0, &shot.region, Some(bounds)).unwrap();
    assert!((fx - 700.0).abs() < 1e-6);
    assert!((fy - 350.0).abs() < 1e-6);
    assert_eq!(
        back_project_norm1000_point(-1.0, 500.0, &shot.region, Some(bounds)),
        Err(ZoomError::InvalidBoundaryPosition)
    );

    let (px, py) =
        back_project_to_desktop_pixels(500.0, 500.0, &shot.region, origin, bounds).unwrap();
    assert_eq!((px, py), (-1920 + 1344, 378));

    let sub_rect = back_project_norm1000_rect(100.0, 200.0, 400.0, 500.0, &shot.region).unwrap();
    assert!((sub_rect.x - 620.0).abs() < 1e-6);
    assert!((sub_rect.y - 290.0).abs() < 1e-6);
    assert!((sub_rect.w - 80.0).abs() < 1e-6);
    assert!((sub_rect.h - 100.0).abs() < 1e-6);
    assert_eq!(
        back_project_norm1000_rect(900.0, 0.0, 200.0, 100.0, &shot.region),
        Err(ZoomError::InvalidCropRegion)
    );

    // ActionCommand back-projection in Norm1000 and Pixels spaces.
    let click_cmd = ActionCommand::Click {
        x: 500,
        y: 500,
        button: MouseButton::Left,
        count: 1,
    };
    assert_eq!(
        back_project_action_command(
            &click_cmd,
            &shot.region,
            origin,
            bounds,
            CoordinateSpace::Norm1000,
            None,
        )
        .unwrap(),
        ActionCommand::Click {
            x: -1920 + 1344,
            y: 378,
            button: MouseButton::Left,
            count: 1,
        }
    );

    let right_cmd = ActionCommand::RightClick { x: 200, y: 100 };
    assert_eq!(
        back_project_action_command(
            &right_cmd,
            &CropRegion {
                x: 250.0,
                y: 500.0,
                w: 500.0,
                h: 250.0,
            },
            [0, 0],
            DisplayBounds::new(2000, 1000),
            CoordinateSpace::Pixels,
            Some((400, 200)),
        )
        .unwrap(),
        ActionCommand::RightClick { x: 1000, y: 625 }
    );

    let move_cmd = ActionCommand::Move { x: 500, y: 500 };
    assert_eq!(
        back_project_action_command(
            &move_cmd,
            &shot.region,
            origin,
            bounds,
            CoordinateSpace::Norm1000,
            None,
        )
        .unwrap(),
        ActionCommand::Move {
            x: -1920 + 1344,
            y: 378,
        }
    );

    // Non-spatial pass-through commands, nested Zoom rejection, and unsupported command rejection.
    for passthrough in [
        ActionCommand::Wait { ms: 250 },
        ActionCommand::Say {
            text: "Found it".into(),
        },
        ActionCommand::AskUser {
            question: "Proceed?".into(),
        },
        ActionCommand::Done {
            summary: "Complete".into(),
        },
    ] {
        assert_eq!(
            back_project_action_command(
                &passthrough,
                &shot.region,
                origin,
                bounds,
                CoordinateSpace::Norm1000,
                None,
            )
            .unwrap(),
            passthrough
        );
    }

    assert_eq!(
        back_project_action_command(
            &zbox.to_action_command().unwrap(),
            &shot.region,
            origin,
            bounds,
            CoordinateSpace::Norm1000,
            None,
        ),
        Err(ZoomError::InvalidCloseup(WrongCloseupKind::Nested))
    );
    assert_eq!(
        back_project_action_command(
            &ActionCommand::Type {
                text: "hello".into(),
            },
            &shot.region,
            origin,
            bounds,
            CoordinateSpace::Norm1000,
            None,
        ),
        Err(ZoomError::UnsupportedAction)
    );
}

#[test]
fn async_zoom_view_lifecycle_outdated_fallback_interrupt_and_control_refs() {
    struct AsyncMockBinding {
        unsent_flag: bool,
        ran: Rc<RefCell<Vec<Vec<ModelStep>>>>,
    }

    impl AsyncFrameBinding for AsyncMockBinding {
        type Output = usize;

        fn for_comparison(&self, steps: &[ModelStep]) -> Result<Vec<ModelStep>, ZoomError> {
            if steps.len() == 1 && steps[0].action == "click_control" {
                return Ok(vec![ModelStep::point(
                    "click",
                    512.0,
                    256.0,
                    steps[0].effect.unwrap_or(StepEffect::None),
                )]);
            }
            Ok(steps.to_vec())
        }

        fn unsent(&self) -> bool {
            self.unsent_flag
        }

        fn execute<'a>(
            self,
            steps: Vec<ModelStep>,
        ) -> BoxZoomFuture<'a, (Self, Result<Self::Output, ZoomError>)>
        where
            Self: 'a,
        {
            let count = steps.len();
            self.ran.borrow_mut().push(steps);
            Box::pin(std::future::ready((self, Ok(count))))
        }
    }

    struct AsyncMockClient {
        ran: Rc<RefCell<Vec<Vec<ModelStep>>>>,
        next_unsent: bool,
        next_outdated: bool,
    }

    impl AsyncZoomClient for AsyncMockClient {
        type Binding = AsyncMockBinding;
        type ActOutput = usize;

        fn supports_control_refs(&self) -> bool {
            true
        }

        fn frame(&self) -> BoxZoomFuture<'_, Result<String, ZoomError>> {
            Box::pin(std::future::ready(Ok(picture("async-full"))))
        }

        fn zoom<'a>(
            &'a self,
            _zoom_box: ZoomBox,
            _source_frame: String,
            _bound: Option<Self::Binding>,
        ) -> BoxZoomFuture<'a, Result<ZoomShot, ZoomError>> {
            if self.next_outdated {
                return Box::pin(std::future::ready(Err(ZoomError::OutdatedCloseup(
                    PAUSED_TARGET_CHANGED.into(),
                ))));
            }
            Box::pin(std::future::ready(Ok(ZoomShot {
                frame: picture("async-updated"),
                image: picture("async-closeup"),
                region: CropRegion::from(SAMPLE_BOX),
                bounds: Some(DisplayBounds::new(1920, 1080)),
            })))
        }

        fn observe<'a>(
            &'a self,
            _frame: String,
            _share_hints: bool,
        ) -> BoxZoomFuture<'a, Result<Option<String>, ZoomError>> {
            Box::pin(std::future::ready(Ok(Some(
                "c0123456789ab-1 Save button".into(),
            ))))
        }

        fn bind(&self, _frame: &str) -> Result<Option<Self::Binding>, ZoomError> {
            Ok(Some(AsyncMockBinding {
                unsent_flag: self.next_unsent,
                ran: Rc::clone(&self.ran),
            }))
        }
    }

    let ran = Rc::new(RefCell::new(Vec::new()));
    let mut view = AsyncZoomView::new(AsyncMockClient {
        ran: Rc::clone(&ran),
        next_unsent: true,
        next_outdated: false,
    });

    let schema = view.desktop_tool().to_string();
    assert!(schema.contains("\"zoom\""));
    assert!(schema.contains("\"click_control\""));

    let snap = block_on_ready(view.read(|| true, None)).unwrap().unwrap();
    assert_eq!(snap.hint, "c0123456789ab-1 Save button");

    let ResolvedBatch::Steps(ref_steps) = view
        .resolve_json(
            &json!([{"action": "click_control", "ref": "c0123456789ab-1", "effect": "none"}]),
        )
        .unwrap()
    else {
        panic!("expected click_control");
    };
    let compared = view.for_comparison(&ref_steps).unwrap();
    assert_eq!(compared[0].action, "click");
    assert_eq!(compared[0].x, Some(512.0));
    assert_eq!(block_on_ready(view.act(&ref_steps)).unwrap(), 1);
    assert!(view.unsent());
    // Double act fails closed with TargetChanged.
    assert_eq!(
        block_on_ready(view.act(&ref_steps)),
        Err(ZoomError::TargetChanged)
    );

    // Outdated close-up falls back cleanly to full screen in AsyncZoomView.
    view.client_mut().next_unsent = false;
    view.client_mut().next_outdated = true;
    block_on_ready(view.read(|| true, None)).unwrap();
    let ResolvedBatch::Zoom(zbox) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected zoom");
    };
    let fallback = block_on_ready(view.read(|| true, Some(zbox)))
        .unwrap()
        .unwrap();
    assert_eq!(fallback.prompt, OUTDATED_PROMPT);
    assert!(view.region().is_none());

    // Normal close-up rejects `click_control` and back-projects `click`.
    view.client_mut().next_outdated = false;
    let ResolvedBatch::Zoom(zbox2) = view
        .resolve(&[ModelStep::zoom(600, 250, 200, 150)])
        .unwrap()
    else {
        panic!("expected second zoom");
    };
    let detail = block_on_ready(view.read(|| true, Some(zbox2)))
        .unwrap()
        .unwrap();
    assert_eq!(detail.prompt, DETAIL_PROMPT);
    assert_eq!(detail.hint, "");
    assert_eq!(
        view.resolve_json(
            &json!([{"action": "click_control", "ref": "c0123456789ab-1", "effect": "none"}])
        ),
        Err(ZoomError::UnsupportedAction)
    );
    let ResolvedBatch::Steps(mapped) = view
        .resolve_json(&json!([{"action": "click", "x": 500, "y": 200, "effect": "none"}]))
        .unwrap()
    else {
        panic!("expected mapped async click");
    };
    assert_eq!(block_on_ready(view.act(&mapped)).unwrap(), 1);
    assert!(!view.unsent());
    assert_eq!(ran.borrow().len(), 2);

    // Interrupted read returns Ok(None).
    assert!(block_on_ready(view.read(|| false, None)).unwrap().is_none());
}

#[test]
fn validation_helpers_next_look_encoding_and_win_error_conversion() {
    // Batch length limits.
    assert!(validate_steps(&[]).is_err());
    let nine_waits = vec![ModelStep::wait(); MAX_STEPS_PER_BATCH + 1];
    assert!(validate_steps(&nine_waits).is_err());

    // Scroll & record limits.
    let bad_scroll = ModelStep {
        action: "scroll".into(),
        x: None,
        y: None,
        w: None,
        h: None,
        text: None,
        dy: Some(MAX_SCROLL_DELTA + 1),
        seconds: None,
        ref_id: None,
        effect: Some(StepEffect::None),
        extra: serde_json::Map::new(),
    };
    assert!(validate_steps(&[bad_scroll]).is_err());

    let bad_record = ModelStep {
        action: "record".into(),
        x: None,
        y: None,
        w: None,
        h: None,
        text: None,
        dy: None,
        seconds: Some(MIN_RECORD_SECONDS - 1),
        ref_id: None,
        effect: Some(StepEffect::None),
        extra: serde_json::Map::new(),
    };
    assert!(validate_steps(&[bad_record]).is_err());

    // Named coordinate-less click is rejected unless preceded by `move`.
    let named_click = ModelStep {
        action: "click".into(),
        x: None,
        y: None,
        w: None,
        h: None,
        text: Some("Save".into()),
        dy: None,
        seconds: None,
        ref_id: None,
        effect: Some(StepEffect::None),
        extra: serde_json::Map::new(),
    };
    assert!(validate_model_steps(std::slice::from_ref(&named_click), false, true).is_err());
    let moved_then_click = vec![
        ModelStep::point("move", 200.0, 200.0, StepEffect::None),
        named_click,
    ];
    assert!(validate_model_steps(&moved_then_click, false, true).is_ok());

    // `next_look_index` stops at the first click after a mutating step.
    let batch = vec![
        ModelStep::point("move", 100.0, 100.0, StepEffect::None),
        ModelStep::point("click", 100.0, 100.0, StepEffect::None),
        ModelStep::wait(),
        ModelStep::point("click", 200.0, 200.0, StepEffect::None),
    ];
    assert_eq!(next_look_index(&batch), 3);

    // Control ref syntax validation.
    assert!(is_valid_control_ref("c0123456789ab-1"));
    assert!(is_valid_control_ref("cabcdef012345-99"));
    assert!(!is_valid_control_ref("c0123456789ab-0"));
    assert!(!is_valid_control_ref("c0123456789ab-100"));
    assert!(!is_valid_control_ref("x0123456789ab-1"));
    assert!(!is_valid_control_ref("c0123456789AB-1"));

    // Base64 & inline data URL helpers.
    assert_eq!(encode_base64(b"Man"), "TWFu");
    assert_eq!(encode_base64(b"Ma"), "TWE=");
    assert_eq!(encode_base64(b"M"), "TQ==");
    assert_eq!(
        encode_jpeg_data_url(&[]),
        Err(ZoomError::MissingScreenImage)
    );
    assert_eq!(encode_png_data_url(&[]), Err(ZoomError::MissingScreenImage));
    let png = encode_png_data_url(b"\x89PNG\r\n\x1a\n").unwrap();
    assert!(is_valid_inline_image(&png));
    assert!(!is_valid_inline_image("data:image/gif;base64,AAAA"));
    assert!(!is_valid_inline_image("data:image/jpeg;base64,AAA"));

    // `translate_step` clamps annotation box dimensions to `1000.0 - px`.
    let edge_box = ModelStep {
        action: "box".into(),
        x: Some(500.0),
        y: Some(500.0),
        w: Some(500.0),
        h: Some(500.0),
        text: None,
        dy: None,
        seconds: None,
        ref_id: None,
        effect: Some(StepEffect::None),
        extra: serde_json::Map::new(),
    };
    let translated_box = translate_step(
        &edge_box,
        &CropRegion {
            x: 800.0,
            y: 800.0,
            w: 200.0,
            h: 200.0,
        },
        None,
    )
    .unwrap();
    assert_eq!(translated_box.x, Some(900.0));
    assert_eq!(translated_box.y, Some(900.0));
    assert_eq!(translated_box.w, Some(100.0));
    assert_eq!(translated_box.h, Some(100.0));

    // `ZoomError` -> `WinError` mapping.
    assert!(matches!(
        WinError::from(ZoomError::TargetChanged),
        WinError::Aborted(_)
    ));
    assert!(matches!(
        WinError::from(ZoomError::OutdatedCloseup("changed".into())),
        WinError::Aborted(_)
    ));
    assert!(matches!(
        WinError::from(ZoomError::MissingScreenImage),
        WinError::Os(msg) if msg == MISSING_SCREEN_IMAGE
    ));

    // `bind` returning `Ok(None)` fails closed with `TargetChanged`.
    let (mut client, _) = MockClient::new();
    client.bind_returns_none = true;
    let mut view = ZoomView::new(client);
    assert_eq!(view.read(|| true, None), Err(ZoomError::TargetChanged));
}

#[cfg(windows)]
#[test]
fn wic_closeup_shot_produces_distinct_valid_jpeg_data_urls() {
    use skystrike_win::os_zoom::build_zoom_shot_wic;

    let w = 640u32;
    let h = 360u32;
    let mut bgra = vec![24u8; (w * h * 4) as usize];
    for y in 90..180 {
        for x in 320..480 {
            let idx = (y * w as usize + x) * 4;
            bgra[idx] = 0x16;
            bgra[idx + 1] = 0x73;
            bgra[idx + 2] = 0xF9;
            bgra[idx + 3] = 0xFF;
        }
    }
    let zbox = ZoomBox::new_checked(500, 250, 250, 250).unwrap();
    let shot = build_zoom_shot_wic(Some(&bgra), &bgra, w, h, &zbox).unwrap();
    assert!(is_valid_inline_image(&shot.frame));
    assert!(is_valid_inline_image(&shot.image));
    assert_ne!(shot.frame, shot.image);
    assert_eq!(shot.bounds, Some(DisplayBounds::new(w, h)));
    assert!(matches_crop(&zbox, &shot.region, shot.bounds));
}
