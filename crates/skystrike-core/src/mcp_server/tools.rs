//! Typed tool schemas, strict parameter validators, and backend contracts for all 8
//! SkyStrike inbound MCP tools:
//!
//! 1. `desktop_observe` (`monitor_id`, `roi`, `since_observation_id`, `include_image: false`, `task_reference`)
//! 2. `desktop_act` (single action, 1–3 step `ActionBlock`, `workflow_v1` 1–12 steps + up to 3 checkpoints, `return_observation`, `post_action`)
//! 3. `overlay_annotate` (up to 16 shapes: `circle`, `box`, `normalized_rect`, `arrow`, `label`)
//! 4. `session_status` (capabilities/supervision status + `get_result` long-poll `wait_ms <= 10_000`)
//! 5. `session_resume` (strictly read-only status check; never clears physical pause)
//! 6. `session_stop` (biased priority lane; releases held inputs and flushes audio)
//! 7. `terminal_exec` / `terminal_op` (ConPTY stateful terminal + async poll/cancel + direct file ops)
//! 8. `browser_act` / `browser_observe` (isolated multi-tab CDP browser controller)

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::authority::{ExecutionEpoch, ObservationRef, StepRef, StrikeError, serde_decimal};
use crate::hold::{HoldSpec, MAX_RENEWABLE_HOLD_MS};
use crate::ledger::json_codec::{JsonValue, from_json_value};
use crate::os_browser_cmds::{browser_url, clean_name};
use crate::region_guard::{ScreenRect, prohibited_identity_char};
use crate::safety::{RiskTier, classify_risk};
use crate::types::{ActionCommand, AgentMode, MouseButton, UiElement};

use super::protocol::{
    MAX_QUEUED_BASE64_BYTES, as_object, inject_state_handle_into_tools, jarr, jbool, ji64, jobj,
    jstr, ju64, rpc_error, validate_request_id,
};
use super::workflow::{
    ACTION_BLOCK_MAX_EXPIRY_MS, ACTION_BLOCK_MAX_STEPS, ActionBlock, ActionTarget, BatchOutcome,
    CheckpointFrame, MAX_SCROLL_DELTA, MAX_WORKFLOW_CHECKPOINTS, MAX_WORKFLOW_CHORD_KEYS,
    MAX_WORKFLOW_CLICK_COUNT, MAX_WORKFLOW_STEPS, MAX_WORKFLOW_TEXT_SCALARS, MAX_WORKFLOW_WAIT_MS,
    MIN_SCROLL_DELTA, NormPoint, WorkflowV1, serde_mouse_button,
};

/// Maximum overlay annotation shapes accepted in one `overlay_annotate` call.
pub const MAX_OVERLAY_SHAPES: usize = 16;
/// Hard ceiling for `session_status.wait_ms` long-poll waits (`10 s`).
pub const MAX_SESSION_WAIT_MS: u64 = 10_000;
/// Maximum UIA candidates returned by pixel-free `desktop_observe(task_reference=...)`.
pub const MAX_TASK_REFERENCE_CANDIDATES: usize = 12;
/// Maximum waypoints in a freehand `stroke` action.
pub const MAX_STROKE_POINTS: usize = 64;
/// Maximum inline file write payload accepted by `terminal_exec(op="write_file")` (`1 MiB`).
pub const MAX_TERMINAL_WRITE_BYTES: usize = 1024 * 1024;
/// Maximum label characters inside an overlay annotation shape.
pub const MAX_OVERLAY_LABEL_CHARS: usize = 256;

/// Canonical names of the 8 primary advertised MCP tools.
pub const PRIMARY_TOOL_NAMES: [&str; 8] = [
    "desktop_observe",
    "desktop_act",
    "overlay_annotate",
    "session_status",
    "session_resume",
    "session_stop",
    "terminal_exec",
    "browser_act",
];

// ============================================================================
// Tool Schema Builder (ALL 8 Tools)
// ============================================================================

/// Builds the complete JSON Schema array for all 8 SkyStrike MCP tools.
///
/// When `stateless == true` (`2026-07-28`), injects `state_handle` into every tool schema
/// (optional on `desktop_observe`, required on all other tools).
pub fn all_tool_schemas(stateless: bool) -> JsonValue {
    let dec_id = || jobj([("type", jstr("string")), ("pattern", jstr("^[0-9]+$"))]);
    let non_neg_int = || jobj([("type", jstr("integer")), ("minimum", ju64(0))]);
    let pos_int = || jobj([("type", jstr("integer")), ("minimum", ju64(1))]);
    let norm_point = || {
        jobj([
            ("type", jstr("object")),
            ("additionalProperties", jbool(false)),
            ("required", jarr(vec![jstr("x"), jstr("y")])),
            (
                "properties",
                jobj([
                    (
                        "x",
                        jobj([
                            ("type", jstr("number")),
                            ("minimum", ju64(0)),
                            ("maximum", ju64(1)),
                        ]),
                    ),
                    (
                        "y",
                        jobj([
                            ("type", jstr("number")),
                            ("minimum", ju64(0)),
                            ("maximum", ju64(1)),
                        ]),
                    ),
                ]),
            ),
        ])
    };
    let rect_schema = || {
        jobj([
            ("type", jstr("object")),
            ("additionalProperties", jbool(false)),
            (
                "required",
                jarr(vec![jstr("x"), jstr("y"), jstr("width"), jstr("height")]),
            ),
            (
                "properties",
                jobj([
                    ("x", jobj([("type", jstr("integer"))])),
                    ("y", jobj([("type", jstr("integer"))])),
                    ("width", pos_int()),
                    ("height", pos_int()),
                ]),
            ),
        ])
    };
    let target_schema = || {
        jobj([
            ("type", jstr("object")),
            ("minProperties", ju64(1)),
            ("maxProperties", ju64(1)),
            ("additionalProperties", jbool(false)),
            (
                "properties",
                jobj([
                    ("point", norm_point()),
                    (
                        "query",
                        jobj([("type", jstr("string")), ("minLength", ju64(1))]),
                    ),
                    ("node", non_neg_int()),
                ]),
            ),
        ])
    };
    let source_ref = || {
        jobj([
            ("type", jstr("object")),
            ("additionalProperties", jbool(false)),
            (
                "required",
                jarr(vec![jstr("surface_id"), jstr("observation_id")]),
            ),
            (
                "properties",
                jobj([("surface_id", dec_id()), ("observation_id", dec_id())]),
            ),
        ])
    };
    let elementary_step = |workflow: bool| {
        let click_max = if workflow {
            u64::from(MAX_WORKFLOW_CLICK_COUNT)
        } else {
            255
        };
        let wait_max = if workflow {
            MAX_WORKFLOW_WAIT_MS
        } else {
            ACTION_BLOCK_MAX_EXPIRY_MS
        };
        let mut type_text_props = BTreeMap::new();
        type_text_props.insert("type".to_owned(), jstr("string"));
        type_text_props.insert("minLength".to_owned(), ju64(1));
        if workflow {
            type_text_props.insert(
                "maxLength".to_owned(),
                ju64(MAX_WORKFLOW_TEXT_SCALARS as u64),
            );
        }
        let mut chord_props = BTreeMap::new();
        chord_props.insert("type".to_owned(), jstr("array"));
        chord_props.insert("minItems".to_owned(), ju64(1));
        if workflow {
            chord_props.insert("maxItems".to_owned(), ju64(MAX_WORKFLOW_CHORD_KEYS as u64));
        }
        chord_props.insert("items".to_owned(), jobj([("type", jstr("string"))]));

        jobj([
            ("type", jstr("object")),
            ("minProperties", ju64(1)),
            ("maxProperties", ju64(1)),
            ("additionalProperties", jbool(false)),
            (
                "properties",
                jobj([
                    (
                        "move",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("target")])),
                            ("properties", jobj([("target", target_schema())])),
                        ]),
                    ),
                    (
                        "click",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("target")])),
                            (
                                "properties",
                                jobj([
                                    ("target", target_schema()),
                                    (
                                        "button",
                                        jobj([
                                            ("type", jstr("string")),
                                            (
                                                "enum",
                                                jarr(vec![
                                                    jstr("left"),
                                                    jstr("right"),
                                                    jstr("middle"),
                                                ]),
                                            ),
                                        ]),
                                    ),
                                    (
                                        "count",
                                        jobj([
                                            ("type", jstr("integer")),
                                            ("minimum", ju64(1)),
                                            ("maximum", ju64(click_max)),
                                        ]),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "scroll",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("target"), jstr("delta")])),
                            (
                                "properties",
                                jobj([
                                    ("target", target_schema()),
                                    (
                                        "delta",
                                        jobj([
                                            ("type", jstr("integer")),
                                            ("minimum", ji64(i64::from(MIN_SCROLL_DELTA))),
                                            ("maximum", ji64(i64::from(MAX_SCROLL_DELTA))),
                                        ]),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "type_text",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("text")])),
                            (
                                "properties",
                                jobj([("text", JsonValue::Object(type_text_props))]),
                            ),
                        ]),
                    ),
                    (
                        "press_key",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("chord")])),
                            (
                                "properties",
                                jobj([("chord", JsonValue::Object(chord_props))]),
                            ),
                        ]),
                    ),
                    (
                        "wait",
                        jobj([
                            ("type", jstr("object")),
                            ("additionalProperties", jbool(false)),
                            ("required", jarr(vec![jstr("ms")])),
                            (
                                "properties",
                                jobj([(
                                    "ms",
                                    jobj([
                                        ("type", jstr("integer")),
                                        ("minimum", ju64(0)),
                                        ("maximum", ju64(wait_max)),
                                    ]),
                                )]),
                            ),
                        ]),
                    ),
                ]),
            ),
        ])
    };

    let empty_obj = || {
        jobj([
            ("type", jstr("object")),
            ("properties", jobj([])),
            ("additionalProperties", jbool(false)),
        ])
    };

    // 1. desktop_observe
    let desktop_observe = jobj([
        ("name", jstr("desktop_observe")),
        (
            "description",
            jstr(
                "Capture a HUD-free DXGI JPEG or read pixel-free SHM UIA semantics. Supports monitor_id, virtual-desktop roi crop, since_observation_id unchanged skip, include_image=false, and task_reference candidate search (up to 12 controls).",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                (
                    "properties",
                    jobj([
                        (
                            "monitor_id",
                            jobj([("type", jstr("string")), ("minLength", ju64(1))]),
                        ),
                        ("roi", rect_schema()),
                        (
                            "max_size",
                            jobj([
                                ("type", jstr("array")),
                                ("items", pos_int()),
                                ("minItems", ju64(2)),
                                ("maxItems", ju64(2)),
                            ]),
                        ),
                        ("source", source_ref()),
                        ("since_observation_id", non_neg_int()),
                        (
                            "include_image",
                            jobj([("type", jstr("boolean")), ("default", jbool(true))]),
                        ),
                        (
                            "task_reference",
                            jobj([
                                ("type", jstr("string")),
                                ("minLength", ju64(1)),
                                (
                                    "description",
                                    jstr(
                                        "With include_image=false, search SHM UIA controls by case-insensitive name substring (max 12 candidates).",
                                    ),
                                ),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);

    // 2. desktop_act
    let block_immediate = jobj([
        ("type", jstr("array")),
        ("minItems", ju64(1)),
        ("maxItems", ju64(ACTION_BLOCK_MAX_STEPS as u64)),
        ("items", elementary_step(false)),
    ]);
    let block_timed = jobj([
        ("type", jstr("object")),
        ("additionalProperties", jbool(false)),
        ("required", jarr(vec![jstr("steps"), jstr("timing")])),
        (
            "properties",
            jobj([
                ("steps", block_immediate.clone()),
                (
                    "timing",
                    jobj([
                        ("type", jstr("array")),
                        ("minItems", ju64(1)),
                        ("maxItems", ju64(ACTION_BLOCK_MAX_STEPS as u64)),
                        (
                            "items",
                            jobj([
                                ("type", jstr("object")),
                                ("additionalProperties", jbool(false)),
                                ("required", jarr(vec![jstr("expiry_ms")])),
                                (
                                    "properties",
                                    jobj([
                                        ("offset_ms", non_neg_int()),
                                        (
                                            "expiry_ms",
                                            jobj([
                                                ("type", jstr("integer")),
                                                ("minimum", ju64(1)),
                                                ("maximum", ju64(ACTION_BLOCK_MAX_EXPIRY_MS)),
                                            ]),
                                        ),
                                    ]),
                                ),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);
    let workflow_schema = jobj([
        ("type", jstr("object")),
        ("additionalProperties", jbool(false)),
        ("required", jarr(vec![jstr("steps")])),
        (
            "properties",
            jobj([
                (
                    "steps",
                    jobj([
                        ("type", jstr("array")),
                        ("minItems", ju64(1)),
                        ("maxItems", ju64(MAX_WORKFLOW_STEPS as u64)),
                        ("items", elementary_step(true)),
                    ]),
                ),
                (
                    "checkpoints",
                    jobj([
                        ("type", jstr("array")),
                        ("maxItems", ju64(MAX_WORKFLOW_CHECKPOINTS as u64)),
                        ("uniqueItems", jbool(true)),
                        (
                            "items",
                            jobj([
                                ("type", jstr("integer")),
                                ("minimum", ju64(1)),
                                ("maximum", ju64((MAX_WORKFLOW_STEPS - 1) as u64)),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);
    let single_action_schema = jobj([
        ("type", jstr("object")),
        ("minProperties", ju64(1)),
        ("maxProperties", ju64(1)),
        ("additionalProperties", jbool(false)),
        (
            "properties",
            jobj([
                ("click", jobj([("type", jstr("object"))])),
                ("move", jobj([("type", jstr("object"))])),
                ("drag", jobj([("type", jstr("object"))])),
                ("stroke", jobj([("type", jstr("object"))])),
                ("scroll", jobj([("type", jstr("object"))])),
                ("text", jobj([("type", jstr("string"))])),
                ("key", jobj([("type", jstr("object"))])),
                (
                    "hold",
                    jobj([
                        ("type", jstr("object")),
                        (
                            "description",
                            jstr(format!(
                                "Renewable hold (1..={MAX_RENEWABLE_HOLD_MS} ms). Requires request_id."
                            )),
                        ),
                    ]),
                ),
                ("release", jobj([("type", jstr("object"))])),
                ("release_all", jobj([("type", jstr("object"))])),
                ("begin_turn", empty_obj()),
                ("finish", jobj([("type", jstr("object"))])),
                ("inspect", jobj([("type", jstr("object"))])),
                ("wait", jobj([("type", jstr("object"))])),
            ]),
        ),
    ]);
    let desktop_act = jobj([
        ("name", jstr("desktop_act")),
        (
            "description",
            jstr(
                "Execute a single desktop action, a 1–3 step ActionBlock, a 1–12 step workflow_v1 with up to 3 checkpoint screenshots, or a native semantic_action. Supports request_id idempotency, return_observation, and post_action (automatic|client_managed).",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                (
                    "properties",
                    jobj([
                        ("action", single_action_schema),
                        (
                            "block",
                            jobj([("oneOf", jarr(vec![block_immediate, block_timed]))]),
                        ),
                        ("workflow", workflow_schema),
                        (
                            "semantic_action",
                            jobj([
                                ("type", jstr("object")),
                                ("additionalProperties", jbool(false)),
                                (
                                    "required",
                                    jarr(vec![
                                        jstr("intent"),
                                        jstr("target"),
                                        jstr("expected_effect"),
                                    ]),
                                ),
                                (
                                    "properties",
                                    jobj([
                                        (
                                            "intent",
                                            jobj([
                                                ("type", jstr("string")),
                                                (
                                                    "enum",
                                                    jarr(vec![
                                                        jstr("open_url"),
                                                        jstr("launch_app"),
                                                        jstr("focus_window"),
                                                        jstr("clipboard_paste"),
                                                    ]),
                                                ),
                                            ]),
                                        ),
                                        ("target", jobj([("type", jstr("string"))])),
                                        ("expected_effect", jobj([("type", jstr("string"))])),
                                    ]),
                                ),
                            ]),
                        ),
                        ("request_id", dec_id()),
                        (
                            "coordinates",
                            jobj([
                                ("type", jstr("string")),
                                (
                                    "enum",
                                    jarr(vec![jstr("source_normalized"), jstr("view_normalized")]),
                                ),
                                ("default", jstr("source_normalized")),
                            ]),
                        ),
                        (
                            "post_action",
                            jobj([
                                ("type", jstr("string")),
                                (
                                    "enum",
                                    jarr(vec![jstr("automatic"), jstr("client_managed")]),
                                ),
                                ("default", jstr("automatic")),
                            ]),
                        ),
                        (
                            "return_observation",
                            jobj([("type", jstr("boolean")), ("default", jbool(false))]),
                        ),
                        ("view_correlation", jobj([("type", jstr("string"))])),
                        ("sampled_mono_us", dec_id()),
                        ("envelope", jobj([("type", jstr("object"))])),
                    ]),
                ),
            ]),
        ),
    ]);

    // 3. overlay_annotate
    let shape_schema = jobj([
        ("type", jstr("object")),
        ("minProperties", ju64(1)),
        ("maxProperties", ju64(1)),
        ("additionalProperties", jbool(false)),
        (
            "properties",
            jobj([
                (
                    "circle",
                    jobj([
                        ("type", jstr("object")),
                        ("additionalProperties", jbool(false)),
                        ("required", jarr(vec![jstr("center"), jstr("radius_px")])),
                        (
                            "properties",
                            jobj([
                                ("center", norm_point()),
                                (
                                    "radius_px",
                                    jobj([("type", jstr("number")), ("exclusiveMinimum", ju64(0))]),
                                ),
                                ("label", jobj([("type", jstr("string"))])),
                            ]),
                        ),
                    ]),
                ),
                (
                    "box",
                    jobj([
                        ("type", jstr("object")),
                        ("additionalProperties", jbool(false)),
                        ("required", jarr(vec![jstr("bounds")])),
                        (
                            "properties",
                            jobj([
                                ("bounds", rect_schema()),
                                ("label", jobj([("type", jstr("string"))])),
                            ]),
                        ),
                    ]),
                ),
                (
                    "normalized_rect",
                    jobj([
                        ("type", jstr("object")),
                        ("additionalProperties", jbool(false)),
                        (
                            "required",
                            jarr(vec![jstr("top_left"), jstr("bottom_right")]),
                        ),
                        (
                            "properties",
                            jobj([
                                ("top_left", norm_point()),
                                ("bottom_right", norm_point()),
                                ("label", jobj([("type", jstr("string"))])),
                            ]),
                        ),
                    ]),
                ),
                (
                    "arrow",
                    jobj([
                        ("type", jstr("object")),
                        ("additionalProperties", jbool(false)),
                        ("required", jarr(vec![jstr("from"), jstr("to")])),
                        (
                            "properties",
                            jobj([
                                ("from", norm_point()),
                                ("to", norm_point()),
                                ("label", jobj([("type", jstr("string"))])),
                            ]),
                        ),
                    ]),
                ),
                (
                    "label",
                    jobj([
                        ("type", jstr("object")),
                        ("additionalProperties", jbool(false)),
                        ("required", jarr(vec![jstr("at"), jstr("text")])),
                        (
                            "properties",
                            jobj([
                                ("at", norm_point()),
                                (
                                    "text",
                                    jobj([("type", jstr("string")), ("minLength", ju64(1))]),
                                ),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);
    let overlay_annotate = jobj([
        ("name", jstr("overlay_annotate")),
        (
            "description",
            jstr(
                "Render up to 16 non-interactive Orbital HUD overlay shapes (circle, box, normalized_rect, arrow, label). Safe in Guide mode; pass shapes: [] to clear.",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                ("required", jarr(vec![jstr("shapes")])),
                (
                    "properties",
                    jobj([
                        (
                            "shapes",
                            jobj([
                                ("type", jstr("array")),
                                ("maxItems", ju64(MAX_OVERLAY_SHAPES as u64)),
                                ("items", shape_schema),
                            ]),
                        ),
                        ("base_revision", non_neg_int()),
                        ("request_id", dec_id()),
                        ("envelope", jobj([("type", jstr("object"))])),
                    ]),
                ),
            ]),
        ),
    ]);

    // 4. session_status
    let session_status = jobj([
        ("name", jstr("session_status")),
        (
            "description",
            jstr(
                "Read session state and capabilities, or poll an in-flight request_id via get_result with wait_ms <= 10000.",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                (
                    "properties",
                    jobj([
                        ("get_result", dec_id()),
                        (
                            "wait_ms",
                            jobj([
                                ("type", jstr("integer")),
                                ("minimum", ju64(0)),
                                ("maximum", ju64(MAX_SESSION_WAIT_MS)),
                                ("default", ju64(0)),
                            ]),
                        ),
                        ("take_command", jobj([("type", jstr("boolean"))])),
                        ("request_id", dec_id()),
                    ]),
                ),
            ]),
        ),
    ]);

    // 5. session_resume
    let session_resume = jobj([
        ("name", jstr("session_resume")),
        (
            "description",
            jstr(
                "Strictly read-only check of whether local desktop control has resumed. Cannot clear a physical pause, stop, or F8 confirmation gate.",
            ),
        ),
        ("inputSchema", empty_obj()),
    ]);

    // 6. session_stop
    let session_stop = jobj([
        ("name", jstr("session_stop")),
        (
            "description",
            jstr(
                "Priority-lane emergency stop: halts automation immediately, unwinds all held keys/buttons/modifiers, and flushes voice audio.",
            ),
        ),
        ("inputSchema", empty_obj()),
    ]);

    // 7. terminal_exec (alias: terminal_op)
    let terminal_exec = jobj([
        ("name", jstr("terminal_exec")),
        (
            "description",
            jstr(
                "Run commands or file operations against SkyStrike's ConPTY terminal controller (alias: terminal_op). Supports execute, execute_async, poll, cancel, read_file, write_file, and stat under SafetyGate.",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                (
                    "properties",
                    jobj([
                        (
                            "op",
                            jobj([
                                ("type", jstr("string")),
                                (
                                    "enum",
                                    jarr(vec![
                                        jstr("execute"),
                                        jstr("execute_async"),
                                        jstr("poll"),
                                        jstr("cancel"),
                                        jstr("read_file"),
                                        jstr("write_file"),
                                        jstr("stat"),
                                    ]),
                                ),
                                ("default", jstr("execute")),
                            ]),
                        ),
                        ("session_id", jobj([("type", jstr("string"))])),
                        ("command", jobj([("type", jstr("string"))])),
                        ("cwd", jobj([("type", jstr("string"))])),
                        ("op_id", jobj([("type", jstr("string"))])),
                        ("timeout_ms", pos_int()),
                        ("path", jobj([("type", jstr("string"))])),
                        ("content", jobj([("type", jstr("string"))])),
                        ("request_id", dec_id()),
                    ]),
                ),
            ]),
        ),
    ]);

    // 8. browser_act (alias: browser_observe)
    let browser_act = jobj([
        ("name", jstr("browser_act")),
        (
            "description",
            jstr(
                "Drive or observe SkyStrike's isolated multi-tab CDP browser controller (alias: browser_observe). Supports observe, open (https://), close, click, type, select, scroll, scroll_to_text, go_back, refresh, list_select_options, create_tab, switch_tab, and close_tab.",
            ),
        ),
        (
            "inputSchema",
            jobj([
                ("type", jstr("object")),
                ("additionalProperties", jbool(false)),
                (
                    "properties",
                    jobj([
                        (
                            "op",
                            jobj([
                                ("type", jstr("string")),
                                (
                                    "enum",
                                    jarr(vec![
                                        jstr("observe"),
                                        jstr("open"),
                                        jstr("close"),
                                        jstr("click"),
                                        jstr("type"),
                                        jstr("select"),
                                        jstr("scroll"),
                                        jstr("scroll_to_text"),
                                        jstr("go_back"),
                                        jstr("refresh"),
                                        jstr("list_select_options"),
                                        jstr("create_tab"),
                                        jstr("switch_tab"),
                                        jstr("close_tab"),
                                    ]),
                                ),
                            ]),
                        ),
                        ("session_id", jobj([("type", jstr("string"))])),
                        ("tab_id", jobj([("type", jstr("string"))])),
                        ("url", jobj([("type", jstr("string"))])),
                        ("name", jobj([("type", jstr("string"))])),
                        ("scope", jobj([("type", jstr("string"))])),
                        ("text", jobj([("type", jstr("string"))])),
                        ("dx", jobj([("type", jstr("integer"))])),
                        ("dy", jobj([("type", jstr("integer"))])),
                        ("request_id", dec_id()),
                    ]),
                ),
            ]),
        ),
    ]);

    let mut list = jarr(vec![
        desktop_observe,
        desktop_act,
        overlay_annotate,
        session_status,
        session_resume,
        session_stop,
        terminal_exec,
        browser_act,
    ]);
    if stateless {
        inject_state_handle_into_tools(&mut list);
    }
    list
}

// ============================================================================
// Typed Parameters & Validators for All 8 Tools
// ============================================================================

/// Parameters for `desktop_observe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesktopObserveParams {
    pub monitor_id: Option<String>,
    pub roi: Option<ScreenRect>,
    pub max_size: Option<[u32; 2]>,
    pub source: Option<ObservationRef>,
    pub since_observation_id: Option<u64>,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub task_reference: Option<String>,
}

const fn default_true() -> bool {
    true
}

impl DesktopObserveParams {
    /// Strictly validates `desktop_observe` arguments, refusing explicit `null` selectors.
    pub fn parse(args: &JsonValue) -> Result<Self, JsonValue> {
        let obj = as_object(args).ok_or_else(|| rpc_error(-32602, "Expected arguments object"))?;
        if obj.values().any(|v| matches!(v, JsonValue::Null)) {
            return Err(rpc_error(
                -32602,
                "Omit unused capture options instead of passing null",
            ));
        }
        let parsed: Self = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid desktop_observe params: {e}")))?;

        if let Some(ref_text) = &parsed.task_reference {
            if parsed.include_image {
                return Err(rpc_error(
                    -32602,
                    "task_reference requires include_image=false",
                ));
            }
            if ref_text.trim().is_empty() || ref_text.chars().any(prohibited_identity_char) {
                return Err(rpc_error(
                    -32602,
                    "task_reference must be non-blank without control characters",
                ));
            }
        }
        if parsed.source.is_some()
            && (parsed.roi.is_none()
                || parsed.monitor_id.is_some()
                || parsed.since_observation_id.is_some())
        {
            return Err(rpc_error(
                -32602,
                "A source crop requires roi and forbids monitor_id and since_observation_id",
            ));
        }
        if parsed
            .monitor_id
            .as_deref()
            .is_some_and(|m| m.trim().is_empty() || m.chars().any(prohibited_identity_char))
        {
            return Err(rpc_error(-32602, "Invalid monitor_id"));
        }
        if let Some(roi) = parsed.roi
            && !roi.is_valid()
        {
            return Err(rpc_error(-32602, "Invalid capture roi bounds"));
        }
        if matches!(parsed.max_size, Some([0, _] | [_, 0])) {
            return Err(rpc_error(-32602, "max_size dimensions must be positive"));
        }
        Ok(parsed)
    }
}

/// Coordinate system selector for `desktop_act`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActCoordinateSpace {
    #[default]
    SourceNormalized,
    ViewNormalized,
}

/// Post-action verification behavior for `desktop_act`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostActionMode {
    #[default]
    Automatic,
    ClientManaged,
}

/// Optional causal envelope passed with `desktop_act` / `overlay_annotate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionEnvelope {
    pub session_id: String,
    pub generation_id: u64,
    pub seq: u64,
    pub command_id: String,
    pub observation_id: Option<u64>,
    pub scene_revision: u64,
}

/// Native semantic desktop operation variant inside `desktop_act`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticAction {
    pub intent: SemanticIntent,
    pub target: String,
    pub expected_effect: String,
}

/// Closed set of native OS semantic intents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticIntent {
    OpenUrl,
    LaunchApp,
    FocusWindow,
    ClipboardPaste,
}

fn default_left_button() -> MouseButton {
    MouseButton::Left
}

fn default_one() -> u8 {
    1
}

/// Single action payload inside `desktop_act.action`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SingleAction {
    Click {
        target: ActionTarget,
        #[serde(default = "default_left_button", with = "serde_mouse_button")]
        button: MouseButton,
        #[serde(default = "default_one")]
        count: u8,
    },
    Move {
        target: ActionTarget,
    },
    Drag {
        from: ActionTarget,
        to: ActionTarget,
    },
    Stroke {
        points: Vec<NormPoint>,
    },
    Scroll {
        target: ActionTarget,
        delta: i32,
    },
    Text(String),
    Key {
        chord: Vec<String>,
    },
    Hold(HoldSpec),
    Release {
        step: StepRef,
    },
    ReleaseAll {
        step: StepRef,
    },
    BeginTurn {},
    Finish {
        #[serde(with = "serde_decimal")]
        turn_id: u64,
    },
    Inspect {
        target: Option<ActionTarget>,
    },
    Wait {
        ms: u64,
    },
}

impl SingleAction {
    /// Returns `true` when this action is eligible for `post_action: client_managed`.
    pub const fn allows_client_managed_post(&self) -> bool {
        match self {
            Self::Move { target } | Self::Click { target, .. } | Self::Scroll { target, .. } => {
                target.is_point()
            }
            _ => false,
        }
    }

    /// Returns `true` when this action requires a `request_id` for correlation/idempotency.
    pub const fn requires_request_id(&self) -> bool {
        matches!(
            self,
            Self::Hold(_)
                | Self::Release { .. }
                | Self::ReleaseAll { .. }
                | Self::BeginTurn {}
                | Self::Finish { .. }
        )
    }

    /// Returns `true` when `return_observation: true` is meaningful for this action.
    pub const fn supports_return_observation(&self) -> bool {
        matches!(
            self,
            Self::Click { .. }
                | Self::Move { .. }
                | Self::Drag { .. }
                | Self::Stroke { .. }
                | Self::Scroll { .. }
                | Self::Text(_)
                | Self::Key { .. }
        )
    }

    /// Validates action-specific fields and bounds.
    pub fn validate(&self) -> Result<(), JsonValue> {
        match self {
            Self::Click { target, count, .. } => {
                target
                    .validate("action.click.target")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                if *count == 0 {
                    return Err(rpc_error(-32602, "click count must be >= 1"));
                }
            }
            Self::Move { target } => {
                target
                    .validate("action.move.target")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
            }
            Self::Drag { from, to } => {
                from.validate("action.drag.from")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                to.validate("action.drag.to")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
            }
            Self::Stroke { points } => {
                if points.len() < 2 || points.len() > MAX_STROKE_POINTS {
                    return Err(rpc_error(
                        -32602,
                        format!("stroke requires 2..={MAX_STROKE_POINTS} waypoints"),
                    ));
                }
                for (i, pt) in points.iter().enumerate() {
                    pt.validate(&format!("action.stroke.points[{i}]"))
                        .map_err(|e| rpc_error(-32602, e.to_string()))?;
                }
            }
            Self::Scroll { target, delta } => {
                target
                    .validate("action.scroll.target")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                if *delta == 0 {
                    return Err(rpc_error(-32602, "scroll delta must be non-zero"));
                }
            }
            Self::Text(text) => {
                if text.is_empty() || text.contains('\0') {
                    return Err(rpc_error(
                        -32602,
                        "text must be non-empty without NUL characters",
                    ));
                }
            }
            Self::Key { chord } => {
                if chord.is_empty()
                    || chord
                        .iter()
                        .any(|k| k.trim().is_empty() || k.chars().any(prohibited_identity_char))
                {
                    return Err(rpc_error(
                        -32602,
                        "key chord requires non-blank keys without control characters",
                    ));
                }
            }
            Self::Hold(spec) => {
                if spec.duration_ms.get() > MAX_RENEWABLE_HOLD_MS {
                    return Err(rpc_error(
                        -32602,
                        format!("hold duration_ms exceeds {MAX_RENEWABLE_HOLD_MS} ms"),
                    ));
                }
            }
            Self::Inspect { target: Some(t) } => {
                t.validate("action.inspect.target")
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
            }
            Self::Wait { ms } => {
                if *ms > ACTION_BLOCK_MAX_EXPIRY_MS {
                    return Err(rpc_error(
                        -32602,
                        format!("wait ms must be <= {ACTION_BLOCK_MAX_EXPIRY_MS}"),
                    ));
                }
            }
            Self::Release { .. }
            | Self::ReleaseAll { .. }
            | Self::BeginTurn {}
            | Self::Finish { .. }
            | Self::Inspect { target: None } => {}
        }
        Ok(())
    }
}

/// Discriminated mutation body for `desktop_act`.
#[derive(Debug, Clone, PartialEq)]
pub enum DesktopActBody {
    Single(SingleAction),
    Block(ActionBlock),
    Workflow(Box<WorkflowV1>),
    Semantic(SemanticAction),
}

/// Validated parameters for `desktop_act`.
#[derive(Debug, Clone, PartialEq)]
pub struct DesktopActParams {
    pub body: DesktopActBody,
    pub request_id: Option<String>,
    pub coordinates: ActCoordinateSpace,
    pub post_action: PostActionMode,
    pub return_observation: bool,
    pub view_correlation: Option<String>,
    pub sampled_mono_us: Option<u64>,
    pub envelope: Option<ActionEnvelope>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDesktopActParams {
    action: Option<SingleAction>,
    block: Option<ActionBlock>,
    workflow: Option<Box<WorkflowV1>>,
    semantic_action: Option<SemanticAction>,
    request_id: Option<String>,
    #[serde(default)]
    coordinates: ActCoordinateSpace,
    #[serde(default)]
    post_action: PostActionMode,
    #[serde(default)]
    return_observation: bool,
    view_correlation: Option<String>,
    #[serde(default, with = "serde_decimal::optional")]
    sampled_mono_us: Option<u64>,
    envelope: Option<ActionEnvelope>,
}

impl DesktopActParams {
    /// Parses and validates `desktop_act` arguments, enforcing single-variant selection,
    /// `workflow_v1` invariants, `ActionBlock` bounds, `post_action` rules, and `request_id`.
    pub fn parse(args: &JsonValue) -> Result<Self, JsonValue> {
        let raw: RawDesktopActParams = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid desktop_act params: {e}")))?;

        if let Some(ref req_id) = raw.request_id {
            validate_request_id(req_id)?;
        }

        let variant_count = usize::from(raw.action.is_some())
            + usize::from(raw.block.is_some())
            + usize::from(raw.workflow.is_some())
            + usize::from(raw.semantic_action.is_some());
        if variant_count != 1 {
            return Err(rpc_error(
                -32602,
                "Expected exactly one of action, block, workflow, or semantic_action",
            ));
        }

        let body = if let Some(action) = raw.action {
            action.validate()?;
            if action.requires_request_id() && raw.request_id.is_none() {
                return Err(rpc_error(
                    -32602,
                    "This action requires a decimal string request_id",
                ));
            }
            if raw.post_action == PostActionMode::ClientManaged
                && !action.allows_client_managed_post()
            {
                return Err(rpc_error(
                    -32602,
                    "post_action=client_managed is only allowed for point move, click, or scroll",
                ));
            }
            if raw.return_observation && !action.supports_return_observation() {
                return Err(rpc_error(
                    -32602,
                    "return_observation is not supported for this action variant",
                ));
            }
            DesktopActBody::Single(action)
        } else if let Some(block) = raw.block {
            block
                .validate()
                .map_err(|e| rpc_error(-32602, e.to_string()))?;
            if raw.post_action == PostActionMode::ClientManaged {
                return Err(rpc_error(
                    -32602,
                    "post_action=client_managed is not permitted for action blocks",
                ));
            }
            if raw.return_observation && !block.is_actuating() {
                return Err(rpc_error(
                    -32602,
                    "return_observation requires at least one actuating step in block",
                ));
            }
            DesktopActBody::Block(block)
        } else if let Some(workflow) = raw.workflow {
            if raw.request_id.is_none()
                || raw.coordinates != ActCoordinateSpace::SourceNormalized
                || raw.post_action != PostActionMode::Automatic
            {
                return Err(rpc_error(
                    -32602,
                    "workflow_v1 requires request_id, coordinates=source_normalized, and post_action=automatic",
                ));
            }
            workflow
                .validate()
                .map_err(|e| rpc_error(-32602, e.to_string()))?;
            DesktopActBody::Workflow(workflow)
        } else {
            let sem = raw.semantic_action.expect("variant_count == 1");
            if sem.target.trim().is_empty()
                || sem.target.chars().any(prohibited_identity_char)
                || sem.expected_effect.trim().is_empty()
            {
                return Err(rpc_error(
                    -32602,
                    "semantic_action requires non-blank target and expected_effect",
                ));
            }
            if sem.intent == SemanticIntent::OpenUrl
                && crate::safety::validate_open_url(&sem.target).is_err()
            {
                return Err(rpc_error(
                    -32602,
                    "semantic_action open_url requires a valid external https:// URL",
                ));
            }
            DesktopActBody::Semantic(sem)
        };

        Ok(Self {
            body,
            request_id: raw.request_id,
            coordinates: raw.coordinates,
            post_action: raw.post_action,
            return_observation: raw.return_observation,
            view_correlation: raw.view_correlation,
            sampled_mono_us: raw.sampled_mono_us,
            envelope: raw.envelope,
        })
    }
}

/// Overlay shape primitive accepted by `overlay_annotate` (up to 16 shapes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum OverlayAnnotationShape {
    Circle {
        center: NormPoint,
        radius_px: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Box {
        bounds: ScreenRect,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    NormalizedRect {
        top_left: NormPoint,
        bottom_right: NormPoint,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Arrow {
        from: NormPoint,
        to: NormPoint,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Label {
        at: NormPoint,
        text: String,
    },
}

fn validate_label_text(label: &str, field: &str) -> Result<(), JsonValue> {
    let trimmed = label.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > MAX_OVERLAY_LABEL_CHARS
        || label.chars().any(prohibited_identity_char)
    {
        return Err(rpc_error(
            -32602,
            format!("{field} must be 1..={MAX_OVERLAY_LABEL_CHARS} non-control characters"),
        ));
    }
    Ok(())
}

impl OverlayAnnotationShape {
    /// Validates shape geometry and label safety.
    pub fn validate(&self, idx: usize) -> Result<(), JsonValue> {
        let prefix = format!("shapes[{idx}]");
        match self {
            Self::Circle {
                center,
                radius_px,
                label,
            } => {
                center
                    .validate(&format!("{prefix}.circle.center"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                if !radius_px.is_finite() || *radius_px <= 0.0 || *radius_px > 4096.0 {
                    return Err(rpc_error(
                        -32602,
                        format!("{prefix}.circle.radius_px must be finite in (0, 4096]"),
                    ));
                }
                if let Some(l) = label {
                    validate_label_text(l, &format!("{prefix}.circle.label"))?;
                }
            }
            Self::Box { bounds, label } => {
                if !bounds.is_valid() {
                    return Err(rpc_error(
                        -32602,
                        format!("{prefix}.box.bounds must have positive width and height"),
                    ));
                }
                if let Some(l) = label {
                    validate_label_text(l, &format!("{prefix}.box.label"))?;
                }
            }
            Self::NormalizedRect {
                top_left,
                bottom_right,
                label,
            } => {
                top_left
                    .validate(&format!("{prefix}.normalized_rect.top_left"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                bottom_right
                    .validate(&format!("{prefix}.normalized_rect.bottom_right"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                if top_left.x >= bottom_right.x || top_left.y >= bottom_right.y {
                    return Err(rpc_error(
                        -32602,
                        format!(
                            "{prefix}.normalized_rect requires top_left strictly less than bottom_right"
                        ),
                    ));
                }
                if let Some(l) = label {
                    validate_label_text(l, &format!("{prefix}.normalized_rect.label"))?;
                }
            }
            Self::Arrow { from, to, label } => {
                from.validate(&format!("{prefix}.arrow.from"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                to.validate(&format!("{prefix}.arrow.to"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                if let Some(l) = label {
                    validate_label_text(l, &format!("{prefix}.arrow.label"))?;
                }
            }
            Self::Label { at, text } => {
                at.validate(&format!("{prefix}.label.at"))
                    .map_err(|e| rpc_error(-32602, e.to_string()))?;
                validate_label_text(text, &format!("{prefix}.label.text"))?;
            }
        }
        Ok(())
    }
}

/// Parameters for `overlay_annotate` (up to [`MAX_OVERLAY_SHAPES`] = 16 shapes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayAnnotateParams {
    pub shapes: Vec<OverlayAnnotationShape>,
    pub base_revision: Option<u64>,
    pub request_id: Option<String>,
    pub envelope: Option<ActionEnvelope>,
}

impl OverlayAnnotateParams {
    pub fn parse(args: &JsonValue) -> Result<Self, JsonValue> {
        let parsed: Self = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid overlay_annotate params: {e}")))?;
        if let Some(ref req_id) = parsed.request_id {
            validate_request_id(req_id)?;
        }
        if parsed.shapes.len() > MAX_OVERLAY_SHAPES {
            return Err(rpc_error(
                -32602,
                format!("overlay_annotate accepts at most {MAX_OVERLAY_SHAPES} shapes"),
            ));
        }
        for (i, shape) in parsed.shapes.iter().enumerate() {
            shape.validate(i)?;
        }
        Ok(parsed)
    }
}

/// Validated `session_status` mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionStatusParams {
    Status,
    GetResult { request_id: String, wait_ms: u64 },
    TakeCommand { request_id: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSessionStatusParams {
    get_result: Option<String>,
    wait_ms: Option<u64>,
    take_command: Option<bool>,
    request_id: Option<String>,
}

impl SessionStatusParams {
    pub fn parse(args: &JsonValue) -> Result<Self, JsonValue> {
        let raw: RawSessionStatusParams = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid session_status params: {e}")))?;

        match (
            raw.get_result,
            raw.wait_ms,
            raw.take_command,
            raw.request_id,
        ) {
            (None, None, None, None) => Ok(Self::Status),
            (Some(id), wait_ms, None, None) => {
                validate_request_id(&id)?;
                let wait = wait_ms.unwrap_or(0);
                if wait > MAX_SESSION_WAIT_MS {
                    return Err(rpc_error(
                        -32602,
                        format!("wait_ms must be between 0 and {MAX_SESSION_WAIT_MS}"),
                    ));
                }
                Ok(Self::GetResult {
                    request_id: id,
                    wait_ms: wait,
                })
            }
            (None, Some(_), _, _) => Err(rpc_error(-32602, "wait_ms requires get_result")),
            (None, None, Some(true), Some(req_id)) => {
                validate_request_id(&req_id)?;
                Ok(Self::TakeCommand { request_id: req_id })
            }
            (None, None, Some(false), _) => {
                Err(rpc_error(-32602, "take_command must be true when supplied"))
            }
            (None, None, Some(true), None) => {
                Err(rpc_error(-32602, "take_command requires request_id"))
            }
            _ => Err(rpc_error(
                -32602,
                "Invalid combination of session_status arguments",
            )),
        }
    }
}

/// Validates that `session_resume` / `session_stop` received an empty object `{}`.
pub fn validate_empty_args(args: &JsonValue) -> Result<(), JsonValue> {
    match as_object(args) {
        Some(map) if map.is_empty() => Ok(()),
        _ => Err(rpc_error(-32602, "This tool takes no arguments")),
    }
}

/// Operation kind for `terminal_exec` / `terminal_op`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalOpKind {
    #[default]
    Execute,
    ExecuteAsync,
    Poll,
    Cancel,
    ReadFile,
    WriteFile,
    Stat,
}

/// Validated parameters for `terminal_exec` / `terminal_op`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalOpParams {
    #[serde(default)]
    pub op: TerminalOpKind,
    pub session_id: Option<String>,
    pub command: Option<String>,
    pub cwd: Option<String>,
    pub op_id: Option<String>,
    pub timeout_ms: Option<u64>,
    pub path: Option<String>,
    pub content: Option<String>,
    pub request_id: Option<String>,
}

impl TerminalOpParams {
    pub fn parse(args: &JsonValue) -> Result<Self, JsonValue> {
        let parsed: Self = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid terminal_exec params: {e}")))?;
        if let Some(ref req_id) = parsed.request_id {
            validate_request_id(req_id)?;
        }
        if let Some(ms) = parsed.timeout_ms
            && ms == 0
        {
            return Err(rpc_error(-32602, "timeout_ms must be positive"));
        }
        match parsed.op {
            TerminalOpKind::Execute | TerminalOpKind::ExecuteAsync => {
                let cmd = parsed
                    .command
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "command is required for terminal execute"))?;
                if cmd.trim().is_empty() || cmd.contains('\0') {
                    return Err(rpc_error(
                        -32602,
                        "command must be non-blank without NUL characters",
                    ));
                }
            }
            TerminalOpKind::Poll | TerminalOpKind::Cancel => {
                let op_id = parsed
                    .op_id
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "op_id is required for poll/cancel"))?;
                if op_id.trim().is_empty() || op_id.chars().any(prohibited_identity_char) {
                    return Err(rpc_error(-32602, "invalid op_id"));
                }
            }
            TerminalOpKind::ReadFile | TerminalOpKind::Stat => {
                let path = parsed
                    .path
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "path is required for read_file/stat"))?;
                if path.trim().is_empty() || path.contains('\0') {
                    return Err(rpc_error(-32602, "invalid file path"));
                }
            }
            TerminalOpKind::WriteFile => {
                let path = parsed
                    .path
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "path is required for write_file"))?;
                let content = parsed
                    .content
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "content is required for write_file"))?;
                if path.trim().is_empty() || path.contains('\0') {
                    return Err(rpc_error(-32602, "invalid file path"));
                }
                if content.len() > MAX_TERMINAL_WRITE_BYTES {
                    return Err(rpc_error(
                        -32602,
                        format!("write_file content exceeds {MAX_TERMINAL_WRITE_BYTES} bytes"),
                    ));
                }
            }
        }
        Ok(parsed)
    }
}

/// Evaluates a terminal shell command against [`crate::safety::classify_risk`], blocking
/// `Guide` and `DryRun` modes as well as critical destructive/encoded/piped shell patterns
/// fail-closed unless explicitly confirmed on the local desktop.
pub fn check_terminal_safety(mode: AgentMode, command: &str) -> Result<(), JsonValue> {
    if matches!(mode, AgentMode::Guide | AgentMode::DryRun) {
        return Err(rpc_error(
            -32001,
            format!("Terminal execution is blocked in {mode:?} mode"),
        ));
    }
    let (tier, reason) = classify_risk(&ActionCommand::ClipboardWrite {
        text: command.to_owned(),
    });
    if tier >= RiskTier::Tier3Critical {
        return Err(rpc_error(
            -32001,
            format!("Critical shell command requires desktop F8 confirmation: {reason}"),
        ));
    }
    Ok(())
}

/// Operation kind for `browser_act` / `browser_observe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserOpKind {
    Observe,
    Open,
    Close,
    Click,
    Type,
    Select,
    Scroll,
    ScrollToText,
    GoBack,
    Refresh,
    ListSelectOptions,
    CreateTab,
    SwitchTab,
    CloseTab,
}

/// Validated parameters for `browser_act` / `browser_observe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrowserActParams {
    pub op: BrowserOpKind,
    pub session_id: Option<String>,
    pub tab_id: Option<String>,
    pub url: Option<String>,
    pub name: Option<String>,
    pub scope: Option<String>,
    pub text: Option<String>,
    pub dx: Option<i32>,
    pub dy: Option<i32>,
    pub request_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBrowserActParams {
    op: Option<BrowserOpKind>,
    session_id: Option<String>,
    tab_id: Option<String>,
    url: Option<String>,
    name: Option<String>,
    scope: Option<String>,
    text: Option<String>,
    dx: Option<i32>,
    dy: Option<i32>,
    request_id: Option<String>,
}

impl BrowserActParams {
    /// Parses and validates `browser_act` (or `browser_observe` when `default_observe == true`).
    pub fn parse(args: &JsonValue, default_observe: bool) -> Result<Self, JsonValue> {
        let raw: RawBrowserActParams = from_json_value(args.clone())
            .map_err(|e| rpc_error(-32602, format!("Invalid browser_act params: {e}")))?;
        if let Some(ref req_id) = raw.request_id {
            validate_request_id(req_id)?;
        }
        let op = match (raw.op, default_observe) {
            (Some(op), false) => op,
            (None, true) => BrowserOpKind::Observe,
            (Some(BrowserOpKind::Observe), true) => BrowserOpKind::Observe,
            (Some(_), true) => {
                return Err(rpc_error(
                    -32602,
                    "browser_observe only supports op=observe",
                ));
            }
            (None, false) => {
                return Err(rpc_error(-32602, "browser_act requires an op field"));
            }
        };

        let validated_scope = match raw.scope {
            Some(ref s) => Some(
                clean_name(s)
                    .ok_or_else(|| rpc_error(-32602, "browser scope failed safety validation"))?,
            ),
            None => None,
        };
        let mut validated_url = None;
        let mut validated_name = None;
        let mut validated_text = raw.text.clone();

        match op {
            BrowserOpKind::Open => {
                let raw_url = raw
                    .url
                    .as_deref()
                    .ok_or_else(|| rpc_error(-32602, "browser open requires an https:// url"))?;
                let canonical = browser_url(raw_url).ok_or_else(|| {
                    rpc_error(
                        -32602,
                        "browser open requires a valid external https:// URL",
                    )
                })?;
                validated_url = Some(canonical);
            }
            BrowserOpKind::CreateTab => {
                if let Some(raw_url) = raw.url.as_deref() {
                    let canonical = browser_url(raw_url).ok_or_else(|| {
                        rpc_error(-32602, "create_tab url must be a valid https:// URL")
                    })?;
                    validated_url = Some(canonical);
                }
            }
            BrowserOpKind::Click | BrowserOpKind::ListSelectOptions => {
                let name = raw
                    .name
                    .as_deref()
                    .and_then(clean_name)
                    .ok_or_else(|| rpc_error(-32602, "valid control name is required"))?;
                validated_name = Some(name);
            }
            BrowserOpKind::Type => {
                let name = raw
                    .name
                    .as_deref()
                    .and_then(clean_name)
                    .ok_or_else(|| rpc_error(-32602, "valid field name is required"))?;
                let text = raw
                    .text
                    .as_deref()
                    .filter(|t| !t.trim().is_empty() && !t.contains('\0'))
                    .ok_or_else(|| rpc_error(-32602, "non-empty text is required for type"))?;
                validated_name = Some(name);
                validated_text = Some(text.to_owned());
            }
            BrowserOpKind::Select => {
                let name =
                    raw.name.as_deref().and_then(clean_name).ok_or_else(|| {
                        rpc_error(-32602, "valid select control name is required")
                    })?;
                let option =
                    raw.text.as_deref().and_then(clean_name).ok_or_else(|| {
                        rpc_error(-32602, "valid option text is required for select")
                    })?;
                validated_name = Some(name);
                validated_text = Some(option);
            }
            BrowserOpKind::Scroll => {
                let dx = raw.dx.unwrap_or(0);
                let dy = raw.dy.unwrap_or(0);
                if dx == 0 && dy == 0 {
                    return Err(rpc_error(
                        -32602,
                        "browser scroll requires non-zero dx or dy",
                    ));
                }
            }
            BrowserOpKind::ScrollToText => {
                let text = raw
                    .text
                    .as_deref()
                    .filter(|t| !t.trim().is_empty() && !t.contains('\0'))
                    .ok_or_else(|| {
                        rpc_error(-32602, "non-empty text is required for scroll_to_text")
                    })?;
                validated_text = Some(text.to_owned());
            }
            BrowserOpKind::SwitchTab | BrowserOpKind::CloseTab => {
                let tab = raw
                    .tab_id
                    .as_deref()
                    .filter(|t| !t.trim().is_empty() && !t.chars().any(prohibited_identity_char))
                    .ok_or_else(|| rpc_error(-32602, "valid tab_id is required"))?;
                let _ = tab;
            }
            BrowserOpKind::Observe
            | BrowserOpKind::Close
            | BrowserOpKind::GoBack
            | BrowserOpKind::Refresh => {}
        }

        Ok(Self {
            op,
            session_id: raw.session_id,
            tab_id: raw.tab_id,
            url: validated_url,
            name: validated_name,
            scope: validated_scope,
            text: validated_text,
            dx: raw.dx,
            dy: raw.dy,
            request_id: raw.request_id,
        })
    }
}

// ============================================================================
// UIA Candidate Search (`include_image: false` + `task_reference`, max 12)
// ============================================================================

/// One redacted-safe UIA element candidate returned by pixel-free `desktop_observe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticCandidate {
    pub node_id: u64,
    pub name: String,
    pub control_type: String,
    pub bounds: [i32; 4],
}

/// Bounded candidate list returned for `desktop_observe(include_image=false, task_reference=...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateSearchResult {
    pub task_reference: String,
    pub candidates: Vec<SemanticCandidate>,
    pub total_matches: usize,
    pub ambiguous: bool,
    pub truncated: bool,
}

/// Searches `elements` case-insensitively for `task_reference`, strictly stripping password
/// fields (`is_password == true`) and disabled elements, and capping results at 12 candidates.
pub fn filter_uia_candidates(
    elements: &[UiElement],
    task_reference: &str,
) -> CandidateSearchResult {
    let needle = task_reference.trim().to_ascii_lowercase();
    let mut matches = Vec::new();
    let mut total_matches = 0usize;

    for (idx, el) in elements.iter().enumerate() {
        if el.is_password || !el.is_enabled {
            continue;
        }
        if el.name.to_ascii_lowercase().contains(&needle) {
            total_matches += 1;
            if matches.len() < MAX_TASK_REFERENCE_CANDIDATES {
                matches.push(SemanticCandidate {
                    node_id: (idx + 1) as u64,
                    name: el.name.clone(),
                    control_type: el.control_type.clone(),
                    bounds: el.bounds,
                });
            }
        }
    }

    CandidateSearchResult {
        task_reference: task_reference.trim().to_owned(),
        ambiguous: total_matches > 1,
        truncated: total_matches > MAX_TASK_REFERENCE_CANDIDATES,
        total_matches,
        candidates: matches,
    }
}

// ============================================================================
// Backend Trait & Wire Result Types
// ============================================================================

/// High-level lifecycle state of the SkyStrike session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionLifecycleState {
    Active,
    Paused,
    Reviewing,
    Stopped,
    Terminated,
}

impl SessionLifecycleState {
    /// Returns `true` when desktop control is currently blocked by pause, review, or stop.
    pub const fn is_blocked(self) -> bool {
        !matches!(self, Self::Active)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Reviewing => "reviewing",
            Self::Stopped => "stopped",
            Self::Terminated => "terminated",
        }
    }
}

/// Capabilities advertised by `session_status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilitiesSnapshot {
    pub workflow_v1: bool,
    pub action_block_v1: bool,
    pub semantic_only: bool,
    pub roi_crop: bool,
    pub terminal_controller: bool,
    pub browser_controller: bool,
    pub max_workflow_steps: usize,
    pub max_workflow_checkpoints: usize,
    pub max_overlay_shapes: usize,
    pub max_wait_ms: u64,
    pub base64_budget_bytes: usize,
}

impl Default for HostCapabilitiesSnapshot {
    fn default() -> Self {
        Self {
            workflow_v1: true,
            action_block_v1: true,
            semantic_only: true,
            roi_crop: true,
            terminal_controller: true,
            browser_controller: true,
            max_workflow_steps: MAX_WORKFLOW_STEPS,
            max_workflow_checkpoints: MAX_WORKFLOW_CHECKPOINTS,
            max_overlay_shapes: MAX_OVERLAY_SHAPES,
            max_wait_ms: MAX_SESSION_WAIT_MS,
            base64_budget_bytes: MAX_QUEUED_BASE64_BYTES,
        }
    }
}

/// Point-in-time status returned by [`McpBackend::session_status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub session_id: String,
    pub mode: AgentMode,
    pub state: SessionLifecycleState,
    pub execution_epoch: ExecutionEpoch,
    pub generation_id: u64,
    pub scene_revision: u64,
    pub observation_id: Option<u64>,
    pub held_inputs_count: usize,
    pub capabilities: HostCapabilitiesSnapshot,
}

/// Observation frame returned by [`McpBackend::observe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObserveBackendReply {
    Full {
        observation_id: u64,
        surface_id: u64,
        monitor_id: String,
        bounds: ScreenRect,
        width: u32,
        height: u32,
        cropped: bool,
        active_window_title: Option<String>,
        jpeg_bytes: Vec<u8>,
    },
    Unchanged {
        observation_id: u64,
        surface_id: u64,
    },
    SemanticOnly {
        observation_id: u64,
        sampled_mono_us: u64,
        elements: Vec<UiElement>,
    },
}

/// Result returned by [`McpBackend::act`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActBackendReply {
    pub status: String,
    pub observation_id: Option<u64>,
    pub batch: Option<BatchOutcome>,
    pub checkpoints: Vec<CheckpointFrame>,
    pub post_observation: Option<PostObservationFrame>,
    pub detail: Option<String>,
}

/// Post-action observation frame returned when `return_observation: true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostObservationFrame {
    pub observation_id: u64,
    pub surface_id: u64,
    pub bounds: ScreenRect,
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Vec<u8>,
}

/// Result returned by [`McpBackend::overlay_annotate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayAnnotateResult {
    pub scene_revision: u64,
    pub shape_count: usize,
    pub cleared: bool,
}

/// Result returned by [`McpBackend::terminal_op`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalOpResult {
    pub ok: bool,
    pub op: TerminalOpKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default)]
    pub truncated: bool,
}

/// Result returned by [`McpBackend::browser_act`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserOpResult {
    pub ok: bool,
    pub op: BrowserOpKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tab_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Host abstraction implemented by SkyStrike's desktop/terminal/browser runtime or test doubles.
pub trait McpBackend: Send + Sync {
    /// Returns the current live session snapshot and capabilities.
    fn session_status(&self) -> Result<SessionSnapshot, StrikeError>;

    /// Emergency priority-lane stop: releases all held inputs, flushes audio, bumps epoch.
    fn session_stop(&self) -> Result<SessionSnapshot, StrikeError>;

    /// Captures a DXGI frame, returns unchanged status, or reads SHM UIA elements.
    fn observe(&self, params: &DesktopObserveParams) -> Result<ObserveBackendReply, StrikeError>;

    /// Executes a validated single action, `ActionBlock`, `workflow_v1`, or `semantic_action`.
    fn act(&self, params: &DesktopActParams) -> Result<ActBackendReply, StrikeError>;

    /// Renders up to 16 read-only Orbital HUD overlay shapes (safe in Guide mode).
    fn overlay_annotate(
        &self,
        params: &OverlayAnnotateParams,
    ) -> Result<OverlayAnnotateResult, StrikeError>;

    /// Dispatches a ConPTY terminal or direct file operation.
    fn terminal_op(&self, params: &TerminalOpParams) -> Result<TerminalOpResult, StrikeError>;

    /// Dispatches an isolated multi-tab CDP browser operation.
    fn browser_act(&self, params: &BrowserActParams) -> Result<BrowserOpResult, StrikeError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::json_codec::parse_json_str;

    #[test]
    fn schemas_advertise_all_8_tools_and_stateless_state_handle_injection() {
        let legacy = all_tool_schemas(false);
        let arr = match &legacy {
            JsonValue::Array(items) => items,
            _ => panic!("expected array"),
        };
        assert_eq!(arr.len(), 8);
        let names: Vec<&str> = arr
            .iter()
            .filter_map(|t| t.get("name").and_then(JsonValue::as_str))
            .collect();
        assert_eq!(names, PRIMARY_TOOL_NAMES);

        // Stateless schemas add state_handle to all 8 tools (optional on desktop_observe, required on other 7).
        let stateless = all_tool_schemas(true);
        let s_arr = match &stateless {
            JsonValue::Array(items) => items,
            _ => panic!("expected array"),
        };
        for tool in s_arr {
            let name = tool.get("name").and_then(JsonValue::as_str).unwrap();
            let schema = tool.get("inputSchema").unwrap();
            assert!(
                schema
                    .get("properties")
                    .and_then(|p| p.get("state_handle"))
                    .is_some()
            );
            let req_has_handle = schema
                .get("required")
                .and_then(|r| match r {
                    JsonValue::Array(a) => {
                        Some(a.iter().any(|v| v.as_str() == Some("state_handle")))
                    }
                    _ => None,
                })
                .unwrap_or(false);
            if name == "desktop_observe" {
                assert!(!req_has_handle);
            } else {
                assert!(
                    req_has_handle,
                    "{name} must require state_handle in stateless mode"
                );
            }
        }
    }

    #[test]
    fn desktop_observe_params_enforce_null_roi_and_task_reference_rules() {
        let null_opt = parse_json_str(r#"{"monitor_id":null}"#).unwrap();
        assert!(DesktopObserveParams::parse(&null_opt).is_err());

        let ref_with_img =
            parse_json_str(r#"{"include_image":true,"task_reference":"Save"}"#).unwrap();
        assert!(DesktopObserveParams::parse(&ref_with_img).is_err());

        let ok_ref = parse_json_str(r#"{"include_image":false,"task_reference":"Save"}"#).unwrap();
        let parsed = DesktopObserveParams::parse(&ok_ref).unwrap();
        assert!(!parsed.include_image);
        assert_eq!(parsed.task_reference.as_deref(), Some("Save"));

        let source_without_roi =
            parse_json_str(r#"{"source":{"surface_id":"1","observation_id":"2"}}"#).unwrap();
        assert!(DesktopObserveParams::parse(&source_without_roi).is_err());
    }

    #[test]
    fn overlay_annotate_enforces_16_shape_ceiling_and_validates_geometry() {
        let mut shapes = Vec::new();
        for i in 0..16 {
            shapes.push(jobj([(
                "label",
                jobj([
                    (
                        "at",
                        jobj([("x", JsonValue::Float(0.1)), ("y", JsonValue::Float(0.1))]),
                    ),
                    ("text", jstr(format!("Item {i}"))),
                ]),
            )]));
        }
        let ok_16 = jobj([("shapes", jarr(shapes.clone()))]);
        assert_eq!(
            OverlayAnnotateParams::parse(&ok_16).unwrap().shapes.len(),
            16
        );

        shapes.push(jobj([(
            "label",
            jobj([
                (
                    "at",
                    jobj([("x", JsonValue::Float(0.2)), ("y", JsonValue::Float(0.2))]),
                ),
                ("text", jstr("Overflow")),
            ]),
        )]));
        let too_many = jobj([("shapes", jarr(shapes))]);
        assert!(OverlayAnnotateParams::parse(&too_many).is_err());

        // Inverted normalized_rect rejected.
        let bad_rect = parse_json_str(
            r#"{"shapes":[{"normalized_rect":{"top_left":{"x":0.8,"y":0.5},"bottom_right":{"x":0.2,"y":0.9}}}]}"#,
        )
        .unwrap();
        assert!(OverlayAnnotateParams::parse(&bad_rect).is_err());
    }

    #[test]
    fn session_status_enforces_wait_ms_limit_and_dependency() {
        assert_eq!(
            SessionStatusParams::parse(&jobj([])).unwrap(),
            SessionStatusParams::Status
        );
        let ok_wait = parse_json_str(r#"{"get_result":"12","wait_ms":10000}"#).unwrap();
        assert_eq!(
            SessionStatusParams::parse(&ok_wait).unwrap(),
            SessionStatusParams::GetResult {
                request_id: "12".into(),
                wait_ms: 10_000,
            }
        );
        let over_wait = parse_json_str(r#"{"get_result":"12","wait_ms":10001}"#).unwrap();
        assert!(SessionStatusParams::parse(&over_wait).is_err());

        let orphan_wait = parse_json_str(r#"{"wait_ms":500}"#).unwrap();
        assert!(SessionStatusParams::parse(&orphan_wait).is_err());
    }

    #[test]
    fn uia_candidate_filter_strips_passwords_and_caps_at_12() {
        let mut elements = Vec::new();
        elements.push(UiElement {
            runtime_id: vec![1],
            name: "Save Password".into(),
            control_type: "Edit".into(),
            bounds: [0, 0, 100, 20],
            is_enabled: true,
            is_password: true,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        });
        for i in 0..15 {
            elements.push(UiElement {
                runtime_id: vec![i + 2],
                name: format!("Save Document {i}"),
                control_type: "Button".into(),
                bounds: [0, i * 20, 100, (i + 1) * 20],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            });
        }
        let res = filter_uia_candidates(&elements, "save");
        assert_eq!(res.total_matches, 15);
        assert_eq!(res.candidates.len(), MAX_TASK_REFERENCE_CANDIDATES);
        assert!(res.ambiguous);
        assert!(res.truncated);
        assert!(res.candidates.iter().all(|c| !c.name.contains("Password")));
    }

    #[test]
    fn terminal_and_browser_validators_enforce_safety_and_https_rules() {
        let bad_url = parse_json_str(r#"{"op":"open","url":"http://insecure.example"}"#).unwrap();
        assert!(BrowserActParams::parse(&bad_url, false).is_err());

        let good_url =
            parse_json_str(r#"{"op":"open","url":"HTTPS://Example.COM:443/docs"}"#).unwrap();
        let parsed = BrowserActParams::parse(&good_url, false).unwrap();
        assert_eq!(parsed.url.as_deref(), Some("https://example.com/docs"));

        // browser_observe alias defaults to op=observe.
        let obs = BrowserActParams::parse(&jobj([]), true).unwrap();
        assert_eq!(obs.op, BrowserOpKind::Observe);

        // Critical destructive shell command blocked by SafetyGate.
        assert!(
            check_terminal_safety(AgentMode::Drive, "Remove-Item -Recurse C:\\Windows").is_err()
        );
        assert!(check_terminal_safety(AgentMode::Guide, "dir").is_err());
        assert!(check_terminal_safety(AgentMode::Drive, "cargo test").is_ok());
    }

    #[test]
    fn desktop_act_enforces_post_action_workflow_hold_and_stroke_rules() {
        // Point click allows client_managed post_action.
        let ok_cm = parse_json_str(
            r#"{"action":{"click":{"target":{"point":{"x":0.5,"y":0.5}},"button":"left","count":1}},"post_action":"client_managed"}"#,
        )
        .unwrap();
        assert!(DesktopActParams::parse(&ok_cm).is_ok());

        // Text action rejects client_managed post_action.
        let bad_cm =
            parse_json_str(r#"{"action":{"text":"hello"},"post_action":"client_managed"}"#)
                .unwrap();
        assert!(DesktopActParams::parse(&bad_cm).is_err());

        // Workflow without request_id or with client_managed is rejected.
        let wf_no_id =
            parse_json_str(r#"{"workflow":{"steps":[{"press_key":{"chord":["Enter"]}}]}}"#)
                .unwrap();
        assert!(DesktopActParams::parse(&wf_no_id).is_err());

        // Hold requires request_id and duration <= MAX_RENEWABLE_HOLD_MS.
        let hold_no_id = parse_json_str(
            r#"{"action":{"hold":{"inputs":{"keys":{"keys":["Down"],"modifier":null}},"duration_ms":500}}}"#,
        )
        .unwrap();
        assert!(DesktopActParams::parse(&hold_no_id).is_err());

        let hold_ok = parse_json_str(
            r#"{"request_id":"15","action":{"hold":{"inputs":{"keys":{"keys":["Down"],"modifier":null}},"duration_ms":500}}}"#,
        )
        .unwrap();
        assert!(DesktopActParams::parse(&hold_ok).is_ok());

        // Stroke requires >= 2 waypoints.
        let bad_stroke =
            parse_json_str(r#"{"action":{"stroke":{"points":[{"x":0.1,"y":0.1}]}}}"#).unwrap();
        assert!(DesktopActParams::parse(&bad_stroke).is_err());
    }
}
