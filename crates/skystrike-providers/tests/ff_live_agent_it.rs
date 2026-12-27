//! Integration tests for `skystrike_providers::ff_live_agent`,
//! `skystrike_providers::ff_live_gemini`, and `skystrike_providers::ff_live_openai`,
//! ported from Freefall's live agent test suite (`test_live.py`, `test_live_act_limit.py`,
//! `test_live_draw_limit.py`, `test_live_agent_refs.py`, `test_live_burst.py`,
//! `test_live_duplex.py`, `test_live_verdict_wait.py`, `test_live_pump_send_failures.py`,
//! and `test_openai_live_voice.py`).

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Map, Value, json};
use tokio::sync::Mutex;

use skystrike_providers::ProviderError;
use skystrike_providers::ff_live_agent::{
    self as agent, ACT_LINE_LIMIT, AUDIO_QUEUE_CAPACITY, BARGED_IN, BoxFuture,
    DEFAULT_DUPLEX_MODEL, DRAW_LINE_LIMIT, DelegatedTask, EchoVerdict, ElementResolver,
    FoundElement, GeminiInteractionsBackend, GeminiInteractionsConfig, HEARD_ECHO, HEARD_TAIL,
    InteractionsEventMapper, LiveAgent, LiveAgentConfig, LiveBackend, LiveClock,
    LiveEvent as AgentEvent, LiveSessionHost, LiveUsage as AgentUsage, QUEUED_AFTER_DENY,
    RAW_TOLERANCE_PX, ScreenDecider, ScreenFrame, ToolSpec as AgentToolSpec, TranscriptEcho,
    UNCLEAR, UNHEARD,
};
use skystrike_providers::ff_live_gemini::{
    self as gemini, CancelHandle, ConversationMessage, DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_BASE_URL as GEMINI_DEFAULT_BASE_URL, DEFAULT_LIVE_BACKEND_MODEL,
    DEFAULT_MODEL as GEMINI_DEFAULT_MODEL, GeminiLiveBackend, GeminiLiveProvider,
    LiveEvent as GeminiEvent, LiveEventParser, LiveSessionConfig, LiveSessionState, MediaFrame,
    RESUMPTION_HANDLE_TTL_S, StreamTiming as GeminiTiming, ToolFunctionResponse,
    ToolSpec as GeminiToolSpec, Usage as GeminiUsage,
};
use skystrike_providers::ff_live_openai::{
    self as openai, AUDIO_RATE_HZ, DEFAULT_BURST_FPS, DEFAULT_FUNCTION_CALL_EVENT,
    DEFAULT_KEEP_IMAGES, DEFAULT_MAX_FPS, DEFAULT_MODEL as OPENAI_DEFAULT_MODEL,
    ImageContextBudget, LiveEvent as OpenAiEvent, OpenAIRealtimeBackend, OpenAIRealtimeConfig,
    OpenAIRealtimeTurnClient, PlaybackMatch, RealtimeFrame, RealtimeMessage, RealtimeToolSpec,
};

// ---------------------------------------------------------------------------
// Shared Test Harness for LiveAgent Orchestration
// ---------------------------------------------------------------------------

struct TestClock {
    now: std::sync::Mutex<f64>,
}

impl TestClock {
    fn new(start: f64) -> Arc<Self> {
        Arc::new(Self {
            now: std::sync::Mutex::new(start),
        })
    }

    fn advance(&self, dt: f64) {
        let mut g = self.now.lock().unwrap();
        *g += dt;
    }
}

impl LiveClock for TestClock {
    fn now(&self) -> f64 {
        *self.now.lock().unwrap()
    }
}

struct StubBackend {
    name: String,
    model: String,
    max_fps: f64,
    burst_fps: f64,
    duplex: bool,
    late_transcripts: bool,
    prefers_crops: bool,
    fail_audio: AtomicBool,
    fail_frame: AtomicBool,
    refuse_frame: AtomicBool,
    tool_replies: Mutex<Vec<(String, String, Value)>>,
    sent_texts: Mutex<Vec<String>>,
    sent_frames: Mutex<Vec<(u64, String)>>,
    sent_audio_bytes: AtomicUsize,
    closed: AtomicBool,
}

impl StubBackend {
    fn new(name: &str, model: &str, duplex: bool, late_transcripts: bool) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_string(),
            model: model.to_string(),
            max_fps: 1.0,
            burst_fps: 2.5,
            duplex,
            late_transcripts,
            prefers_crops: false,
            fail_audio: AtomicBool::new(false),
            fail_frame: AtomicBool::new(false),
            refuse_frame: AtomicBool::new(false),
            tool_replies: Mutex::new(Vec::new()),
            sent_texts: Mutex::new(Vec::new()),
            sent_frames: Mutex::new(Vec::new()),
            sent_audio_bytes: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        })
    }

    fn with_fps(mut self, max_fps: f64, burst_fps: f64) -> Self {
        self.max_fps = max_fps;
        self.burst_fps = burst_fps;
        self
    }
}

impl LiveBackend for StubBackend {
    fn name(&self) -> &str {
        &self.name
    }
    fn model(&self) -> &str {
        &self.model
    }
    fn max_fps(&self) -> f64 {
        self.max_fps
    }
    fn burst_fps(&self) -> f64 {
        self.burst_fps
    }
    fn audio_rate(&self) -> u32 {
        16_000
    }
    fn prefers_crops(&self) -> bool {
        self.prefers_crops
    }
    fn full_duplex(&self) -> bool {
        self.duplex
    }
    fn late_user_transcripts(&self) -> bool {
        self.late_transcripts
    }

    fn connect<'a>(
        &'a self,
        _system: &'a str,
        _tools: &'a [AgentToolSpec],
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        Box::pin(async { Ok(()) })
    }

    fn send_audio<'a>(
        &'a self,
        pcm: &'a [u8],
        _rate: u32,
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        let len = pcm.len();
        Box::pin(async move {
            if self.fail_audio.load(Ordering::SeqCst) {
                return Err(ProviderError::Transport("provider socket closed".into()));
            }
            self.sent_audio_bytes.fetch_add(len, Ordering::SeqCst);
            Ok(())
        })
    }

    fn send_frame<'a>(
        &'a self,
        frame: &'a ScreenFrame,
        note: &'a str,
    ) -> BoxFuture<'a, Result<bool, ProviderError>> {
        let seq = frame.seq;
        let owned_note = note.to_string();
        Box::pin(async move {
            if self.fail_frame.load(Ordering::SeqCst) {
                return Err(ProviderError::Transport("provider socket closed".into()));
            }
            if self.refuse_frame.load(Ordering::SeqCst) {
                self.sent_frames.lock().await.push((seq, owned_note));
                return Ok(false);
            }
            self.sent_frames.lock().await.push((seq, owned_note));
            Ok(true)
        })
    }

    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<(), ProviderError>> {
        let owned = text.to_string();
        Box::pin(async move {
            self.sent_texts.lock().await.push(owned);
            Ok(())
        })
    }

    fn send_tool_result<'a>(
        &'a self,
        call_id: &'a str,
        name: &'a str,
        result: &'a Value,
    ) -> BoxFuture<'a, Result<(), ProviderError>> {
        let cid = call_id.to_string();
        let nm = name.to_string();
        let res = result.clone();
        Box::pin(async move {
            self.tool_replies.lock().await.push((cid, nm, res));
            Ok(())
        })
    }

    fn next_event<'a>(&'a self) -> BoxFuture<'a, Option<AgentEvent>> {
        Box::pin(async {
            // Park until cancelled by close().
            tokio::time::sleep(Duration::from_secs(60)).await;
            None
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {
            self.closed.store(true, Ordering::SeqCst);
        })
    }
}

struct StubResolver {
    items: HashMap<String, FoundElement>,
    calls: AtomicUsize,
    delay_ms: u64,
}

impl StubResolver {
    fn new(items: HashMap<String, FoundElement>, delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            items,
            calls: AtomicUsize::new(0),
            delay_ms,
        })
    }
}

impl ElementResolver for StubResolver {
    fn find<'a>(&'a self, target: &'a str, _wait_s: f64) -> BoxFuture<'a, Option<FoundElement>> {
        let key = target.to_string();
        let delay = self.delay_ms;
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            self.items.get(&key).cloned()
        })
    }

    fn stats(&self) -> HashMap<String, u64> {
        let mut m = HashMap::new();
        m.insert(
            "lookups".to_string(),
            self.calls.load(Ordering::SeqCst) as u64,
        );
        m
    }
}

struct StubDecider {
    result: Result<Option<f64>, String>,
}

impl ScreenDecider for StubDecider {
    fn decide_yes_no<'a>(
        &'a self,
        _question: &'a str,
        _frame: &'a ScreenFrame,
    ) -> BoxFuture<'a, Result<Option<f64>, String>> {
        let res = self.result.clone();
        Box::pin(async move { res })
    }
}

struct StubHost {
    events: Mutex<Vec<(String, Value)>>,
    media: Mutex<Vec<(u8, Vec<u8>)>>,
    acted: Mutex<Vec<Vec<String>>>,
    act_responses: Mutex<VecDeque<Vec<String>>>,
    act_delay_ms: u64,
    stop_calls: AtomicUsize,
    live_stop_calls: Mutex<Vec<(bool, Option<String>)>>,
    turn_acquires: AtomicUsize,
    turn_busy: AtomicBool,
    frame: Mutex<Option<ScreenFrame>>,
    next_frames: Mutex<VecDeque<ScreenFrame>>,
}

impl StubHost {
    fn new(act_delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            events: Mutex::new(Vec::new()),
            media: Mutex::new(Vec::new()),
            acted: Mutex::new(Vec::new()),
            act_responses: Mutex::new(VecDeque::new()),
            act_delay_ms,
            stop_calls: AtomicUsize::new(0),
            live_stop_calls: Mutex::new(Vec::new()),
            turn_acquires: AtomicUsize::new(0),
            turn_busy: AtomicBool::new(false),
            frame: Mutex::new(Some(ScreenFrame::new(vec![0xFF, 0xD8], 1280, 720, 1.0, 1))),
            next_frames: Mutex::new(VecDeque::new()),
        })
    }

    async fn push_act_response(&self, resp: Vec<String>) {
        self.act_responses.lock().await.push_back(resp);
    }

    async fn push_frame(&self, frame: ScreenFrame) {
        *self.frame.lock().await = Some(frame.clone());
        self.next_frames.lock().await.push_back(frame);
    }
}

impl LiveSessionHost for StubHost {
    fn emit_event<'a>(&'a self, kind: &'a str, payload: Value) -> BoxFuture<'a, ()> {
        let k = kind.to_string();
        Box::pin(async move {
            self.events.lock().await.push((k, payload));
        })
    }

    fn emit_media<'a>(&'a self, channel: u8, bytes: Vec<u8>) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            self.media.lock().await.push((channel, bytes));
        })
    }

    fn live_act<'a>(&'a self, lines: Vec<String>) -> BoxFuture<'a, Vec<String>> {
        let delay = self.act_delay_ms;
        Box::pin(async move {
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            self.acted.lock().await.push(lines.clone());
            if let Some(resp) = self.act_responses.lock().await.pop_front() {
                resp
            } else {
                lines.into_iter().map(|l| format!("{l} (ok)")).collect()
            }
        })
    }

    fn try_acquire_live_turn(&self) -> bool {
        if !self.turn_busy.swap(true, Ordering::SeqCst) {
            self.turn_acquires.fetch_add(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    fn release_live_turn(&self) {
        self.turn_busy.store(false, Ordering::SeqCst);
    }

    fn newest_frame(&self) -> Option<ScreenFrame> {
        self.frame.try_lock().ok().and_then(|g| g.clone())
    }

    fn wait_for_frame<'a>(
        &'a self,
        after_seq: u64,
        _after_t: Option<f64>,
        _timeout_s: f64,
    ) -> BoxFuture<'a, Option<ScreenFrame>> {
        Box::pin(async move {
            for _ in 0..40 {
                if let Some(f) = self.next_frames.lock().await.pop_front()
                    && f.seq > after_seq
                {
                    return Some(f);
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            None
        })
    }

    fn stop<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {
            self.stop_calls.fetch_add(1, Ordering::SeqCst);
        })
    }

    fn live_stop<'a>(&'a self, disconnected: bool, reason: Option<String>) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            self.live_stop_calls
                .lock()
                .await
                .push((disconnected, reason));
        })
    }

    fn start_delegate<'a>(
        &'a self,
        _text: &'a str,
    ) -> BoxFuture<'a, Result<DelegatedTask, String>> {
        Box::pin(async {
            Ok(DelegatedTask {
                task_id: 99,
                state: "running".to_string(),
                list: Some(vec![99, 100]),
            })
        })
    }

    fn wait_delegate<'a>(&'a self, task_id: u64, _list: Option<Vec<u64>>) -> BoxFuture<'a, String> {
        Box::pin(async move {
            format!("[Freefall note] Delegated task #{task_id} ended (done): completed")
        })
    }

    fn add_task<'a>(&'a self, _text: &'a str) -> BoxFuture<'a, u64> {
        Box::pin(async { 11 })
    }

    fn recent_tasks<'a>(&'a self, _limit: usize) -> BoxFuture<'a, Vec<Value>> {
        Box::pin(async { vec![json!({"id": 11, "state": "pending"})] })
    }
}

fn tone_pcm16(seconds: f64, amp: f64, rate: u32) -> Vec<u8> {
    let n = (seconds * rate as f64) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let s = (amp * 32767.0 * (2.0 * PI * 220.0 * i as f64 / rate as f64).sin()) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn pcm16_from_samples(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn args_map(val: Value) -> Map<String, Value> {
    val.as_object().cloned().unwrap_or_default()
}

async fn settle_tasks() {
    for _ in 0..25 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// ===========================================================================
// 1. ff_live_agent: Prompt, Tools, Usage, Audio, Vision, Action Parsing
// ===========================================================================

#[test]
fn live_prompt_and_default_tools_match_os_and_limits() {
    let win_default = agent::live_prompt(true, false);
    assert!(win_default.contains("Windows PC"));
    assert!(win_default.contains("press ctrl+a"));
    assert!(!win_default.contains("cmd+space"));
    assert!(win_default.contains("Act with tools as soon as the request is clear"));

    let mac_spoken = agent::live_prompt(false, true);
    assert!(mac_spoken.contains("Mac"));
    assert!(mac_spoken.contains("press cmd+a"));
    assert!(mac_spoken.contains("Never press cmd+space or cmd+tab"));
    assert!(mac_spoken.contains("Wait for a clear request directed to you"));

    let tools = agent::default_live_tools();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, vec!["act", "find", "check", "say", "draw", "task"]);

    let act = tools.iter().find(|t| t.name == "act").unwrap();
    assert_eq!(ACT_LINE_LIMIT, 12);
    assert!(
        act.parameters["properties"]["lines"]["description"]
            .as_str()
            .unwrap()
            .contains("at most 12")
    );

    let draw = tools.iter().find(|t| t.name == "draw").unwrap();
    assert_eq!(DRAW_LINE_LIMIT, 12);
    assert!(
        draw.parameters["properties"]["lines"]["description"]
            .as_str()
            .unwrap()
            .contains("at most 12")
    );
}

#[test]
fn live_usage_add_delta_and_cost_pricing() {
    let mut total = AgentUsage::default();
    let u1 = AgentUsage {
        in_text: 500,
        in_audio: 1000,
        in_image: 2000,
        out_text: 50,
        out_audio: 100,
    };
    total.add(&u1);
    assert_eq!(total.total(), 3650);

    let expected_gemini =
        (500.0 * 0.75 + 1000.0 * 3.00 + 2000.0 * 1.00 + 50.0 * 4.50 + 100.0 * 12.00) / 1_000_000.0;
    assert!((total.cost_usd("gemini-4-live") - expected_gemini).abs() < 1e-12);
    assert_eq!(total.cost_usd("unknown-model"), 0.0);
    assert!((AgentUsage::per_minute_usd(DEFAULT_DUPLEX_MODEL) - 0.105).abs() < 1e-12);
    assert_eq!(AgentUsage::per_minute_usd("gpt-realtime-2.1"), 0.0);

    let u2 = AgentUsage {
        in_text: 800,
        in_audio: 900, // lower than u1 -> saturating_sub yields 0
        in_image: 2500,
        out_text: 75,
        out_audio: 100,
    };
    let delta = u2.delta_since(&u1);
    assert_eq!(
        delta,
        AgentUsage {
            in_text: 300,
            in_audio: 0,
            in_image: 500,
            out_text: 25,
            out_audio: 0,
        }
    );
}

#[test]
fn audio_voiced_resample_diff_box_and_redaction() {
    let tone = tone_pcm16(0.1, 0.3, 24_000);
    let silence = vec![0u8; 4800];
    assert!(agent::voiced(&tone, 0.01));
    assert!(!agent::voiced(&silence, 0.01));
    assert!(!agent::voiced(&[0u8], 0.01));

    let resampled = agent::resample_pcm16(&tone, 24_000, 16_000);
    assert!(((resampled.len() / 2) as isize - 1600).abs() <= 1);
    assert_eq!(agent::resample_pcm16(&tone, 24_000, 24_000), tone);
    assert_eq!(agent::resample_pcm16(&tone, 0, 16_000), tone);

    let (w, h) = (320u32, 160u32);
    let base = vec![20u8; (w * h * 3) as usize];
    assert_eq!(
        agent::diff_box_rgb(None, &base, w, h, 24),
        (1.0, Some((0, 0, w, h)))
    );
    assert_eq!(
        agent::diff_box_rgb(Some((&base, w, h)), &base, w, h, 24),
        (0.0, None)
    );
    assert_eq!(
        agent::diff_box_rgb(Some((&base, 160, 80)), &base, w, h, 24),
        (1.0, Some((0, 0, w, h)))
    );

    let mut changed = base.clone();
    for y in 16..48 {
        for x in 16..48 {
            let idx = ((y * w + x) * 3) as usize;
            changed[idx] = 240;
            changed[idx + 1] = 240;
            changed[idx + 2] = 240;
        }
    }
    let (frac, bbox) = agent::diff_box_rgb(Some((&base, w, h)), &changed, w, h, 24);
    assert!(frac > 0.0 && frac < 0.05);
    let (x0, y0, x1, y1) = bbox.unwrap();
    let note = agent::crop_note(x0, y0, x1, y1, w, h);
    assert!(note.contains("320x160"));
    assert!(note.contains(&format!("x={x0} y={y0}")));

    assert_eq!(
        agent::redact_secret("failed with AIzaSecretKey123", &["", "AIzaSecretKey123"]),
        "failed with [REDACTED]"
    );
    assert_eq!(
        agent::redact_quoted_text("type \"my-password\" then press enter"),
        "type \"...\" then press enter"
    );
}

#[test]
fn act_outcome_verb_aliases_and_ref_parsing() {
    assert_eq!(agent::trailing_group("click 10 20 (ok)"), Some("ok"));
    assert_eq!(
        agent::trailing_group("click 10 20 (denied: risk (not confirmed))"),
        Some("denied: risk (not confirmed)")
    );
    assert_eq!(agent::trailing_group("click 10 20"), None);

    assert!(!agent::act_failed("type \"busy\" (ok)"));
    assert!(!agent::act_failed("click 10 20 (pointer done)"));
    assert!(!agent::act_failed("click 10 20 (pointer pressed, held)"));
    assert!(agent::act_failed("click 10 20 (pointer failed)"));
    assert!(agent::act_failed(""));
    assert!(agent::act_failed("no result"));
    assert!(agent::act_failed("denied: button \"Send (ok)\""));
    assert!(agent::act_denied("denied: button \"Send (ok)\""));
    assert!(agent::act_denied("click 10 20 (denied: policy)"));
    assert!(!agent::act_denied("click 10 20 (ok)"));

    assert_eq!(agent::canonical_verb("DoubleClick"), "double");
    assert_eq!(agent::canonical_verb("right_click"), "click");
    assert_eq!(agent::canonical_verb("hover"), "move");
    assert_eq!(agent::canonical_verb("hotkey"), "press");
    assert_eq!(agent::canonical_verb("sleep"), "wait");
    assert_eq!(agent::canonical_verb("finish"), "done");
    assert_eq!(agent::canonical_verb("write"), "type");

    assert_eq!(agent::extract_verb("  - `click` 10 20").unwrap().0, "click");
    assert_eq!(agent::extract_verb("1. hover @\"btn\"").unwrap().0, "move");
    assert_eq!(agent::extract_verb("• sleep 300").unwrap().0, "wait");
    assert!(agent::extract_verb("   12345").is_none());

    assert!(agent::is_pointer_verb("drag"));
    assert!(agent::is_ref_verb("point"));
    assert!(!agent::is_pointer_verb("point"));
    assert!(agent::is_draw_verb("circle"));
    assert!(!agent::is_draw_verb("click"));

    // Boundary check: emails like alice@t1 must NOT match @t1
    assert!(agent::find_refs("type \"alice@t1\"").is_empty());
    assert!(agent::find_refs("type \"bob@t99, hi\"").is_empty());
    let refs = agent::find_refs("drag @\"search field\" @t2");
    assert_eq!(refs.len(), 2);
    assert_eq!(refs[0].target_desc.as_deref(), Some("search field"));
    assert_eq!(refs[1].ref_id.as_deref(), Some("t2"));

    let (_, after) = agent::extract_verb("drag 10, 20 30 40").unwrap();
    assert_eq!(
        agent::extract_pointer_coords("drag", "drag 10, 20 30 40", after).unwrap(),
        vec![(10, 20), (30, 40)]
    );
    assert!(agent::extract_pointer_coords("drag", "drag 10 20", 4).is_err());
}

#[test]
fn transcript_cleaning_multilingual_stop_and_echo_verdicts() {
    assert_eq!(agent::clean_transcript("[BLANK_AUDIO]"), "");
    assert_eq!(
        agent::clean_transcript("(coughing) open Safari"),
        "open Safari"
    );
    assert_eq!(agent::clean_transcript("♪ hello world ♫"), "hello world");
    assert_eq!(agent::word_count("open Safari now"), 3);
    assert_eq!(agent::word_count("停止"), 2);

    // Multilingual stop detection
    for phrase in [
        "Stop.",
        "Hey Freefall, stop please!",
        "stop, stop",
        "cancel that",
        "never mind",
        "arrête",
        "para",
        "abbrechen",
        "توقف",
        "停止",
        "（停止）",
        "止めて",
        "멈춰",
        "стоп",
        "(coughs) stop (2)",
    ] {
        assert!(agent::is_stop(phrase), "expected stop for {phrase:?}");
    }
    for non_stop in ["stop the timer", "don't stop now", "open Safari", ""] {
        assert!(
            !agent::is_stop(non_stop),
            "expected non-stop for {non_stop:?}"
        );
    }

    // Echo vs User vs Tail
    let mut echo = TranscriptEcho::default();
    echo.note("Should I delete the old invoices?", 10.0, true);
    assert_eq!(
        echo.verdict("Should I delete the old invoices?", 11.0),
        EchoVerdict::Echo
    );
    assert!(echo.is_echo("Should I delete the old invoices?", 12.0));
    assert_eq!(echo.verdict("stop", 12.0), EchoVerdict::User);

    // Expired outside window
    assert_eq!(
        echo.verdict(
            "Should I delete the old invoices?",
            10.0 + echo.window() + 2.0
        ),
        EchoVerdict::User
    );

    // Answer starter ("Yes, ...") is treated as user
    let mut echo_ans = TranscriptEcho::default();
    echo_ans.note("Should I delete the old invoices?", 10.0, true);
    assert_eq!(
        echo_ans.verdict("Yes, delete the old invoices", 11.0),
        EchoVerdict::User
    );

    // Tail of a played question is held as Tail; unplayed is User
    let mut echo_tail = TranscriptEcho::default();
    echo_tail.note("Should I delete the old invoices?", 10.0, true);
    assert_eq!(
        echo_tail.verdict("delete the old invoices", 11.0),
        EchoVerdict::Tail
    );
    let mut echo_unplayed = TranscriptEcho::default();
    echo_unplayed.note("Should I delete the old invoices?", 10.0, false);
    assert_eq!(
        echo_unplayed.verdict("delete the old invoices", 11.0),
        EchoVerdict::User
    );

    // Choice ("or") question answered by choosing one option -> User
    let mut echo_or = TranscriptEcho::default();
    echo_or.note(
        "Should I reply to Anna or to Ben about the meeting on Friday?",
        10.0,
        true,
    );
    assert_eq!(
        echo_or.verdict("reply to Ben about the meeting on Friday", 11.0),
        EchoVerdict::User
    );

    echo_or.clear();
    assert_eq!(
        echo_or.verdict("Should I reply to Anna or to Ben", 11.0),
        EchoVerdict::User
    );
}

#[test]
fn interactions_url_create_payload_and_event_mapper() {
    assert_eq!(
        agent::interactions_ws_url("https://generativelanguage.googleapis.com/v1beta"),
        "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
    );
    assert_eq!(
        agent::interactions_ws_url("http://127.0.0.1:8080/v1alpha/"),
        "ws://127.0.0.1:8080/v1alpha/interactions/live"
    );
    assert_eq!(
        agent::interactions_ws_url("wss://custom.example/v1beta/interactions/live"),
        "wss://custom.example/v1beta/interactions/live"
    );

    let tools = agent::default_live_tools();
    let create = agent::build_interaction_create_event(
        DEFAULT_DUPLEX_MODEL,
        "be brief",
        &tools,
        Some("low"),
        Some("Puck"),
    );
    assert_eq!(create["event_type"], "interaction.create");
    assert_eq!(create["model"], DEFAULT_DUPLEX_MODEL);
    assert_eq!(create["store"], false);
    assert_eq!(create["system_instruction"], "be brief");
    assert_eq!(
        create["generation_config"]["audio_config"]["input_stream"],
        "audio/pcm;rate=16000"
    );
    assert_eq!(create["tools"].as_array().unwrap().len(), 6);

    // Backend config validation & text_turns behavior
    assert!(GeminiInteractionsBackend::new(GeminiInteractionsConfig::new("")).is_err());
    let duplex = GeminiInteractionsBackend::new(GeminiInteractionsConfig::new("k")).unwrap();
    assert!(!duplex.text_turns());
    assert!(duplex.full_duplex());
    assert_eq!(duplex.name(), "gemini-duplex:gemini-live-duplex-1");

    let mut live1_cfg = GeminiInteractionsConfig::new("k");
    live1_cfg.model = "models/gemini-live-1".to_string();
    let live1 = GeminiInteractionsBackend::new(live1_cfg).unwrap();
    assert!(live1.text_turns());
    assert!(!live1.full_duplex());
    assert_eq!(live1.model(), "gemini-live-1");

    // Batch frame decoding
    let batch = agent::decode_interaction_frame(
        r#"{"events":[{"event_type":"output.interrupted"},{"event_type":"interaction.completed"}]}"#,
    )
    .unwrap();
    assert_eq!(batch.len(), 2);
    assert!(agent::decode_interaction_frame("{not-json").is_err());

    // Mapper lifecycle: user/model transcript, audio, function_call, step.start, cumulative usage, error redaction, reconnect
    let key = "synthetic-gemini-key-123";
    let mut mapper = InteractionsEventMapper::new(key);

    let (evs, rec) = mapper.map_event(&json!({
        "event_type": "output.transcript.start",
        "transcript_id": "u1",
        "source": "user"
    }));
    assert!(!rec);
    assert_eq!(
        evs,
        vec![AgentEvent::Activity {
            active: true,
            item_id: None
        }]
    );

    // Interim delta skipped
    let (evs, _) = mapper.map_event(&json!({
        "event_type": "output.transcript.delta",
        "transcript_id": "u1",
        "transcription_type": "interim",
        "text": "Op"
    }));
    assert!(evs.is_empty());

    let (evs, _) = mapper.map_event(&json!({
        "event_type": "output.transcript.delta",
        "transcript_id": "u1",
        "text": "Open Safari"
    }));
    assert_eq!(evs.len(), 1);

    let (evs, _) = mapper.map_event(&json!({
        "event_type": "output.transcript.stop",
        "transcript_id": "u1"
    }));
    assert_eq!(evs.len(), 2);
    assert_eq!(
        evs[0],
        AgentEvent::TranscriptIn {
            text: "Open Safari".to_string(),
            final_turn: true,
            item_id: None,
            last_piece: None
        }
    );
    assert_eq!(
        evs[1],
        AgentEvent::Activity {
            active: false,
            item_id: None
        }
    );

    // step.start function_call with malformed JSON string wraps in _raw
    let (evs, _) = mapper.map_event(&json!({
        "event_type": "step.start",
        "step": {
            "type": "function_call",
            "id": "s1",
            "name": "say",
            "arguments": "{broken"
        }
    }));
    match &evs[0] {
        AgentEvent::ToolCall {
            call_id,
            name,
            args,
        } => {
            assert_eq!(call_id, "s1");
            assert_eq!(name, "say");
            assert_eq!(args["_raw"], "{broken");
        }
        other => panic!("expected ToolCall, got {other:?}"),
    }

    // Cumulative usage -> deltas + interaction.completed emits Closed
    let (evs, _) = mapper.map_event(&json!({
        "event_type": "interaction.status_update",
        "usage": {"input_tokens": 100, "output_tokens": 10}
    }));
    assert_eq!(
        evs,
        vec![AgentEvent::Usage(AgentUsage {
            in_text: 100,
            out_text: 10,
            ..Default::default()
        })]
    );
    let (evs, _) = mapper.map_event(&json!({
        "event_type": "interaction.completed",
        "usage": {"input_tokens": 150, "output_tokens": 30}
    }));
    assert_eq!(
        evs,
        vec![
            AgentEvent::Usage(AgentUsage {
                in_text: 50,
                out_text: 20,
                ..Default::default()
            }),
            AgentEvent::Closed
        ]
    );

    // Error redaction
    let (evs, _) = mapper.map_event(&json!({
        "event_type": "error",
        "error": {"code": "RESOURCE_EXHAUSTED", "message": format!("quota for {key}")}
    }));
    assert_eq!(
        evs,
        vec![AgentEvent::Error(
            "RESOURCE_EXHAUSTED: quota for [REDACTED]".to_string()
        )]
    );

    // Reconnection signal
    let (evs, rec) = mapper.map_event(&json!({"event_type": "interaction.requires_reconnection"}));
    assert!(evs.is_empty());
    assert!(rec);
}

// ===========================================================================
// 2. ff_live_agent: LiveAgent Async Orchestration Tests
// ===========================================================================

#[tokio::test]
async fn live_agent_act_batch_limit_refuses_oversized_whole_and_allows_twelve() {
    let clock = TestClock::new(1.0);
    let backend = StubBackend::new("fake:test", "fake", false, false);
    let host = StubHost::new(0);
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.9)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver.clone(),
        decider,
        clock,
        LiveAgentConfig::default(),
    );

    // 13 lines as array -> refused whole, no turn taken, no live_act, no resolver
    let lines_13: Vec<String> = (0..13).map(|_| "press tab".to_string()).collect();
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "over-arr".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": lines_13})),
        })
        .await;
    settle_tasks().await;

    // 13 lines as multiline string -> refused whole
    let multiline_13 = vec!["press tab"; 13].join("\n\n");
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "over-str".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": multiline_13})),
        })
        .await;
    settle_tasks().await;

    // Redelivered oversized call replays cached refusal
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "over-arr".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": vec!["press tab"; 13]})),
        })
        .await;
    settle_tasks().await;

    assert_eq!(host.turn_acquires.load(Ordering::SeqCst), 0);
    assert!(host.acted.lock().await.is_empty());
    assert_eq!(resolver.calls.load(Ordering::SeqCst), 0);

    {
        let replies = backend.tool_replies.lock().await;
        assert_eq!(replies.len(), 3);
        let expected_err = format!("act accepts at most {ACT_LINE_LIMIT} lines. No lines ran.");
        for (_, _, res) in replies.iter() {
            assert_eq!(res["ok"], false);
            assert_eq!(res["done"], json!([]));
            assert_eq!(res["error"], expected_err);
            assert!(!res["error"].as_str().unwrap().contains("13"));
        }
    }

    // Batch at exact limit (12) runs every line
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "ok-12".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": vec!["press tab"; ACT_LINE_LIMIT]})),
        })
        .await;
    settle_tasks().await;

    assert_eq!(host.turn_acquires.load(Ordering::SeqCst), 1);
    assert_eq!(host.acted.lock().await.len(), ACT_LINE_LIMIT);
    let replies = backend.tool_replies.lock().await;
    let last = &replies.last().unwrap().2;
    assert_eq!(last["ok"], true);
    assert_eq!(last["done"].as_array().unwrap().len(), ACT_LINE_LIMIT);
}

#[tokio::test]
async fn live_agent_draw_batch_limit_and_ref_resolution() {
    let clock = TestClock::new(1.0);
    let backend = StubBackend::new("fake:test", "fake", false, false);
    let host = StubHost::new(0);
    let mut items = HashMap::new();
    items.insert(
        "Search button".to_string(),
        FoundElement {
            x: 1200,
            y: 568,
            label: "Search".to_string(),
            via: "ax".to_string(),
        },
    );
    let resolver = StubResolver::new(items, 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.8)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver.clone(),
        decider,
        clock,
        LiveAgentConfig::default(),
    );

    // Oversized draw (13 lines) refuses before resolver or live_act runs
    let mut over = vec!["circle @\"Search button\" 30".to_string()];
    over.extend((0..12).map(|_| "box 1 1 20 20".to_string()));
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "draw-over".to_string(),
            name: "draw".to_string(),
            args: args_map(json!({"lines": over})),
        })
        .await;
    settle_tasks().await;
    assert_eq!(resolver.calls.load(Ordering::SeqCst), 0);
    assert!(host.acted.lock().await.is_empty());
    {
        let replies = backend.tool_replies.lock().await;
        assert_eq!(replies[0].2["ok"], false);
        assert_eq!(
            replies[0].2["error"],
            format!("draw accepts at most {DRAW_LINE_LIMIT} lines. No lines ran.")
        );
    }

    // Non-draw verb rejected
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "draw-bad-verb".to_string(),
            name: "draw".to_string(),
            args: args_map(json!({"lines": ["click 10 20"]})),
        })
        .await;
    settle_tasks().await;
    assert!(
        backend.tool_replies.lock().await[1].2["error"]
            .as_str()
            .unwrap()
            .contains("not a draw line")
    );

    // Valid draw with @"Search button" resolves to coordinates
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "draw-ok".to_string(),
            name: "draw".to_string(),
            args: args_map(json!({"lines": ["circle @\"Search button\" 30", "clear"]})),
        })
        .await;
    settle_tasks().await;
    assert_eq!(backend.tool_replies.lock().await[2].2["ok"], true);
    let acted = host.acted.lock().await;
    assert_eq!(acted[0], vec!["circle 1200 568 30", "clear"]);
}

#[tokio::test]
async fn live_agent_act_target_refs_drag_point_and_raw_coord_rejection() {
    let clock = TestClock::new(1.0);
    let backend = StubBackend::new("fake:test", "fake", false, false);
    let host = StubHost::new(0);
    let mut items = HashMap::new();
    items.insert(
        "search field".to_string(),
        FoundElement {
            x: 1036,
            y: 568,
            label: "Search".to_string(),
            via: "ax".to_string(),
        },
    );
    items.insert(
        "Search button".to_string(),
        FoundElement {
            x: 1200,
            y: 568,
            label: "Search".to_string(),
            via: "ax".to_string(),
        },
    );
    let resolver = StubResolver::new(items, 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.8)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver,
        decider,
        clock,
        LiveAgentConfig::default(),
    );

    // First `find` registers t1
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "f1".to_string(),
            name: "find".to_string(),
            args: args_map(json!({"target": "Search button"})),
        })
        .await;
    settle_tasks().await;
    assert_eq!(backend.tool_replies.lock().await[0].2["ref"], "t1");

    // Text commands keep @t1 and emails verbatim
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "text-refs".to_string(),
            name: "act".to_string(),
            args: args_map(json!({
                "lines": [
                    "type \"alice@t1\"",
                    "type \"ping @t1\"",
                    "point @t1 \"Press here, not @t2\"",
                    "drag @\"search field\" @\"Search button\""
                ]
            })),
        })
        .await;
    settle_tasks().await;

    assert_eq!(backend.tool_replies.lock().await[1].2["ok"], true);
    {
        let acted = host.acted.lock().await;
        assert_eq!(acted[0], vec!["type \"alice@t1\""]);
        assert_eq!(acted[1], vec!["type \"ping @t1\""]);
        assert_eq!(acted[2], vec!["point 1200 568 \"Press here, not @t2\""]);
        assert_eq!(acted[3], vec!["drag 1036 568 1200 568"]);
    }

    // Ungrounded destination coordinates in drag are rejected
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "bad-drag".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["drag @t1 100 100"]})),
        })
        .await;
    settle_tasks().await;
    let err = backend.tool_replies.lock().await[2].2["error"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(err.contains("raw coordinates"), "unexpected error: {err}");

    // Coordinates within RAW_TOLERANCE_PX of a resolved ref are permitted
    let near_x = 1200 + RAW_TOLERANCE_PX;
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "near-click".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": [format!("click {near_x} 568")]})),
        })
        .await;
    settle_tasks().await;
    assert_eq!(backend.tool_replies.lock().await[3].2["ok"], true);
}

#[tokio::test]
async fn live_agent_queued_act_after_denial_is_skipped() {
    let clock = TestClock::new(1.0);
    let backend = StubBackend::new("fake:test", "fake", false, false);
    let host = StubHost::new(60);
    host.push_act_response(vec!["press enter (denied: risk)".to_string()])
        .await;
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.8)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver,
        decider,
        clock,
        LiveAgentConfig::default(),
    );

    // Fire two concurrent `act` calls; first is denied while second waits on act_lock
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "c1".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press enter"]})),
        })
        .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "c2".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press tab"]})),
        })
        .await;

    tokio::time::sleep(Duration::from_millis(140)).await;
    let replies = backend.tool_replies.lock().await;
    assert_eq!(replies.len(), 2);
    let by_id: HashMap<&str, &Value> = replies.iter().map(|(id, _, v)| (id.as_str(), v)).collect();
    assert_eq!(by_id["c1"]["ok"], false);
    assert_eq!(by_id["c2"]["ok"], false);
    assert_eq!(by_id["c2"]["error"], QUEUED_AFTER_DENY);
    assert_eq!(host.acted.lock().await.len(), 1);
}

#[tokio::test]
async fn live_agent_frame_gap_burst_busy_and_idle_pacing() {
    let clock = TestClock::new(10.0);
    let fast_backend = Arc::new(StubBackend {
        name: "openai-realtime:gpt-realtime-2.1".to_string(),
        model: "gpt-realtime-2.1".to_string(),
        max_fps: 1.0,
        burst_fps: 2.5,
        duplex: false,
        late_transcripts: false,
        prefers_crops: true,
        fail_audio: AtomicBool::new(false),
        fail_frame: AtomicBool::new(false),
        refuse_frame: AtomicBool::new(false),
        tool_replies: Mutex::new(Vec::new()),
        sent_texts: Mutex::new(Vec::new()),
        sent_frames: Mutex::new(Vec::new()),
        sent_audio_bytes: AtomicUsize::new(0),
        closed: AtomicBool::new(false),
    });
    let host = StubHost::new(0);
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.8)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        fast_backend,
        resolver.clone(),
        decider.clone(),
        clock.clone(),
        LiveAgentConfig::default(),
    );

    // At rest -> idle_gap_s (3.0)
    assert!((agent.frame_gap().await - 3.0).abs() < 1e-9);

    // Trigger an `act` -> burst rate (1 / 2.5 = 0.4)
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "burst-act".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press tab"]})),
        })
        .await;
    settle_tasks().await;
    assert!((agent.frame_gap().await - 0.4).abs() < 1e-9);

    // After burst_s (2.0) but within busy_hold_s (4.0) -> 1 / max_fps (1.0)
    clock.advance(2.5);
    assert!((agent.frame_gap().await - 1.0).abs() < 1e-9);

    // After busy_hold_s -> back to idle_gap_s (3.0)
    clock.advance(2.5);
    assert!((agent.frame_gap().await - 3.0).abs() < 1e-9);

    // Gemini 1 fps cap never exceeds 1 fps even during burst
    let gem = Arc::new(
        StubBackend {
            name: "gemini-live:gemini-live-1".to_string(),
            model: "gemini-live-1".to_string(),
            max_fps: 1.0,
            burst_fps: 1.0,
            duplex: false,
            late_transcripts: false,
            prefers_crops: false,
            fail_audio: AtomicBool::new(false),
            fail_frame: AtomicBool::new(false),
            refuse_frame: AtomicBool::new(false),
            tool_replies: Mutex::new(Vec::new()),
            sent_texts: Mutex::new(Vec::new()),
            sent_frames: Mutex::new(Vec::new()),
            sent_audio_bytes: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        }
        .with_fps(1.0, 1.0),
    );
    let gem_agent = LiveAgent::new(
        host,
        gem,
        resolver,
        decider,
        clock,
        LiveAgentConfig::default(),
    );
    gem_agent
        .on_event(AgentEvent::ToolCall {
            call_id: "g1".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press tab"]})),
        })
        .await;
    settle_tasks().await;
    assert!((gem_agent.frame_gap().await - 1.0).abs() < 1e-9);
}

#[tokio::test]
async fn live_agent_late_verdict_holds_echo_and_releases_user() {
    const REPLY: &str = "I opened the Downloads folder and sorted it by date for you.";
    let clock = TestClock::new(10.0);
    let backend = StubBackend::new(
        "openai-realtime:gpt-realtime-2.1",
        "gpt-realtime-2.1",
        false,
        true,
    );
    let host = StubHost::new(0);
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.9)),
    });
    let cfg = LiveAgentConfig {
        speak: true,
        ..Default::default()
    };
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver,
        decider,
        clock.clone(),
        cfg,
    );

    // Agent speaks a reply
    agent
        .on_event(AgentEvent::TranscriptOut {
            text: REPLY.to_string(),
        })
        .await;
    agent
        .on_event(AgentEvent::AudioOut {
            audio: vec![1u8; 4800],
        })
        .await;
    agent.on_event(AgentEvent::TurnComplete).await;

    // Speech starts, model immediately emits `act` before transcript arrives
    agent
        .on_event(AgentEvent::Activity {
            active: true,
            item_id: Some("a".to_string()),
        })
        .await;
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "c-echo".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press enter"]})),
        })
        .await;
    settle_tasks().await;
    assert!(host.acted.lock().await.is_empty());

    // Final transcript is the agent's own reply -> refused with HEARD_ECHO
    agent
        .on_event(AgentEvent::TranscriptIn {
            text: REPLY.to_string(),
            final_turn: true,
            item_id: Some("a".to_string()),
            last_piece: None,
        })
        .await;
    settle_tasks().await;
    assert!(host.acted.lock().await.is_empty());
    assert_eq!(backend.tool_replies.lock().await[0].2["error"], HEARD_ECHO);

    // Next speech: genuine user command releases held call
    agent
        .on_event(AgentEvent::Activity {
            active: true,
            item_id: Some("b".to_string()),
        })
        .await;
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "c-user".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press enter"]})),
        })
        .await;
    settle_tasks().await;
    assert!(host.acted.lock().await.is_empty());

    agent
        .on_event(AgentEvent::TranscriptIn {
            text: "delete the old invoices now".to_string(),
            final_turn: true,
            item_id: Some("b".to_string()),
            last_piece: None,
        })
        .await;
    settle_tasks().await;
    assert_eq!(host.acted.lock().await.len(), 1);
    assert_eq!(backend.tool_replies.lock().await[1].2["ok"], true);

    // Failed transcription refuses held call with UNHEARD
    agent
        .on_event(AgentEvent::Activity {
            active: true,
            item_id: Some("c".to_string()),
        })
        .await;
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "c-fail".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press tab"]})),
        })
        .await;
    settle_tasks().await;
    agent
        .on_event(AgentEvent::TranscriptFailed {
            item_id: Some("c".to_string()),
        })
        .await;
    settle_tasks().await;
    assert_eq!(backend.tool_replies.lock().await[2].2["error"], UNHEARD);

    // `check`, `find`, `task status`, `task stop` are never held
    let (_, _, _, held_before, _) = agent.counters().await;
    agent
        .on_event(AgentEvent::Activity {
            active: true,
            item_id: Some("d".to_string()),
        })
        .await;
    for (cid, name, args) in [
        ("nh1", "check", json!({"question": "Is it open?"})),
        ("nh2", "find", json!({"target": "missing"})),
        ("nh3", "task", json!({"op": "status"})),
        ("nh4", "task", json!({"op": "stop"})),
    ] {
        agent
            .on_event(AgentEvent::ToolCall {
                call_id: cid.to_string(),
                name: name.to_string(),
                args: args_map(args),
            })
            .await;
    }
    settle_tasks().await;
    let (_, _, _, held_after, _) = agent.counters().await;
    assert_eq!(held_before, held_after);
}

#[tokio::test]
async fn live_agent_after_echo_noise_and_short_piece_are_refused() {
    const REPLY: &str = "I opened the Downloads folder and sorted it by date for you.";
    for (heard, expected_err) in [
        ("", UNHEARD),
        ("(music)", UNHEARD),
        ("Thank you.", UNCLEAR),
        ("you", UNCLEAR),
    ] {
        let clock = TestClock::new(10.0);
        let backend = StubBackend::new("fake:late", "fake", false, true);
        let host = StubHost::new(0);
        let resolver = StubResolver::new(HashMap::new(), 0);
        let decider = Arc::new(StubDecider {
            result: Ok(Some(0.5)),
        });
        let agent = LiveAgent::new(
            host.clone(),
            backend.clone(),
            resolver,
            decider,
            clock,
            LiveAgentConfig::default(), // speak = false
        );

        agent
            .on_event(AgentEvent::TranscriptOut {
                text: REPLY.to_string(),
            })
            .await;
        agent.on_event(AgentEvent::TurnComplete).await;
        agent
            .on_event(AgentEvent::Activity {
                active: true,
                item_id: None,
            })
            .await;
        agent
            .on_event(AgentEvent::TranscriptIn {
                text: REPLY.to_string(),
                final_turn: true,
                item_id: None,
                last_piece: None,
            })
            .await;

        agent
            .on_event(AgentEvent::Activity {
                active: true,
                item_id: None,
            })
            .await;
        agent
            .on_event(AgentEvent::ToolCall {
                call_id: "c1".to_string(),
                name: "act".to_string(),
                args: args_map(json!({"lines": ["press enter"]})),
            })
            .await;
        agent
            .on_event(AgentEvent::TranscriptIn {
                text: heard.to_string(),
                final_turn: true,
                item_id: None,
                last_piece: None,
            })
            .await;
        settle_tasks().await;

        assert_eq!(
            backend.tool_replies.lock().await[0].2["error"],
            expected_err,
            "case heard={heard:?}"
        );
        assert!(host.acted.lock().await.is_empty());
    }
}

#[tokio::test]
async fn live_agent_spoken_stop_checks_last_piece_and_tool_cancel() {
    let clock = TestClock::new(1.0);
    let backend = StubBackend::new(
        "gemini-duplex:gemini-live-duplex-1",
        DEFAULT_DUPLEX_MODEL,
        true,
        false,
    );
    let host = StubHost::new(150);
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.75)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver,
        decider,
        clock,
        LiveAgentConfig::default(),
    );

    // "stop the timer" is NOT a stop
    agent
        .on_event(AgentEvent::TranscriptIn {
            text: "stop the timer".to_string(),
            final_turn: true,
            item_id: None,
            last_piece: Some("the timer".to_string()),
        })
        .await;
    assert_eq!(host.stop_calls.load(Ordering::SeqCst), 0);

    // "wait stop" with last_piece "stop" triggers spoken_stop
    agent
        .on_event(AgentEvent::TranscriptIn {
            text: "wait stop".to_string(),
            final_turn: true,
            item_id: None,
            last_piece: Some("stop".to_string()),
        })
        .await;
    assert_eq!(host.stop_calls.load(Ordering::SeqCst), 1);

    // Next speech clears heard_stop
    agent
        .on_event(AgentEvent::Activity {
            active: true,
            item_id: None,
        })
        .await;

    // Start slow tool then cancel via Server ToolCancel
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "cancel-me".to_string(),
            name: "act".to_string(),
            args: args_map(json!({"lines": ["press tab"]})),
        })
        .await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    agent
        .on_event(AgentEvent::ToolCancel {
            ids: vec!["cancel-me".to_string()],
        })
        .await;
    settle_tasks().await;
    // Server-cancelled tool does not emit a tool_result back to backend
    assert!(backend.tool_replies.lock().await.is_empty());

    // Delegated task watcher forwards completion note to backend.send_text
    agent
        .on_event(AgentEvent::ToolCall {
            call_id: "del-1".to_string(),
            name: "task".to_string(),
            args: args_map(json!({"op": "delegate", "text": "organize files"})),
        })
        .await;
    settle_tasks().await;
    assert_eq!(backend.tool_replies.lock().await[0].2["task_id"], 99);
    assert!(
        backend
            .sent_texts
            .lock()
            .await
            .iter()
            .any(|t| t.contains("Delegated task #99"))
    );

    // Barge-in constant is non-empty and matches contract
    assert!(BARGED_IN.contains("stopped:"));
    assert!(HEARD_TAIL.contains("refused:"));
}

#[tokio::test]
async fn live_agent_pump_send_failures_and_audio_overrun_summary() {
    // 1. Failed audio send stops Live with explicit reason
    let clock = TestClock::new(0.0);
    let backend = StubBackend::new("fake:test", "fake", false, false);
    backend.fail_audio.store(true, Ordering::SeqCst);
    let host = StubHost::new(0);
    let resolver = StubResolver::new(HashMap::new(), 0);
    let decider = Arc::new(StubDecider {
        result: Ok(Some(0.8)),
    });
    let agent = LiveAgent::new(
        host.clone(),
        backend.clone(),
        resolver.clone(),
        decider.clone(),
        clock.clone(),
        LiveAgentConfig::default(),
    );
    agent.start().await.unwrap();
    agent.feed_audio(tone_pcm16(0.04, 0.3, 24_000)).await;
    settle_tasks().await;
    {
        let stops = host.live_stop_calls.lock().await;
        assert!(stops.iter().any(|(disc, reason)| *disc
            && reason.as_deref() == Some("Live stopped: audio could not be sent")));
    }
    agent.close().await;

    // 2. Refused frame (Ok(false)) is NOT an error and does not stop Live
    let backend2 = StubBackend::new("fake:test", "fake", false, false);
    backend2.refuse_frame.store(true, Ordering::SeqCst);
    let host2 = StubHost::new(0);
    let agent2 = LiveAgent::new(
        host2.clone(),
        backend2.clone(),
        resolver.clone(),
        decider.clone(),
        clock.clone(),
        LiveAgentConfig::default(),
    );
    agent2.start().await.unwrap();
    host2
        .push_frame(ScreenFrame::new(vec![0xFF, 0xD8], 64, 40, 1.0, 2))
        .await;
    settle_tasks().await;
    assert!(!backend2.sent_frames.lock().await.is_empty());
    assert!(host2.live_stop_calls.lock().await.is_empty());
    agent2.close().await;

    // 3. Audio queue overrun is reflected in summary().errors
    let backend3 = StubBackend::new("fake:test", "fake", false, false);
    let host3 = StubHost::new(0);
    let agent3 = LiveAgent::new(
        host3,
        backend3,
        resolver,
        decider,
        clock,
        LiveAgentConfig::default(),
    );
    // Do not start audio pump so channel fills up to AUDIO_QUEUE_CAPACITY
    for _ in 0..(AUDIO_QUEUE_CAPACITY + 2) {
        agent3.feed_audio(vec![0u8; 4]).await;
    }
    let summary = agent3.summary().await;
    assert!(
        summary
            .errors
            .iter()
            .any(|e| e.contains("Dropped 2 chunks"))
    );
}

// ===========================================================================
// 3. ff_live_gemini: Protocol Builders, Parser, Resumption & State
// ===========================================================================

#[test]
fn gemini_ws_url_media_frame_usage_and_redaction() {
    assert_eq!(
        gemini::build_ws_url(""),
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    );
    assert_eq!(
        gemini::build_ws_url("https://generativelanguage.googleapis.com/v1alpha"),
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent"
    );
    assert_eq!(
        gemini::build_ws_url("http://127.0.0.1:9000/v1"),
        "ws://127.0.0.1:9000/ws/google.ai.generativelanguage.v1.GenerativeService.BidiGenerateContent"
    );
    let direct = "wss://proxy.example/ws/BidiGenerateContent?x=1";
    assert_eq!(gemini::build_ws_url(direct), direct);

    let frame = MediaFrame::jpeg(vec![1, 2, 3]).with_dimensions(640, 480);
    assert_eq!(frame.mime_type, "image/jpeg");
    assert_eq!(frame.width, Some(640));
    assert_eq!(frame.base64_data(), BASE64.encode([1, 2, 3]));

    let u = gemini::usage_from(&json!({
        "promptTokensDetails": [
            {"modality": "AUDIO", "tokenCount": 1000},
            {"modality": "IMAGE", "tokenCount": 2000},
            {"modality": "TEXT", "tokenCount": 500}
        ],
        "responseTokenCount": 30,
        "thoughtsTokenCount": 20
    }));
    assert_eq!(
        (u.in_audio, u.in_image, u.in_text, u.out_text),
        (1000, 2000, 500, 50)
    );
    let expected = (1000.0 * 3.0 + 2000.0 * 1.0 + 500.0 * 0.75 + 50.0 * 4.5) / 1e6;
    assert!((u.cost("models/gemini-4-live") - expected).abs() < 1e-12);
    assert_eq!(GeminiUsage::default().cost("unknown-model"), 0.0);

    // Key scrubbing (case-insensitive) & error formatting
    let scrubbed = gemini::stream_error_text(
        &json!({"status": "PERMISSION_DENIED", "message": "bad key AIzaSecretKey99"}),
        "aizasecretkey99",
    );
    assert!(scrubbed.starts_with("PERMISSION_DENIED: bad key "));
    assert!(!scrubbed.to_lowercase().contains("aizasecretkey99"));

    // Decode WS message validation
    assert!(gemini::decode_ws_text("{\"ok\":true}").is_ok());
    assert!(gemini::decode_ws_text("[1,2,3]").is_err());
    assert!(gemini::decode_ws_message(&[0xFF, 0xFE]).is_err());
}

#[test]
fn gemini_setup_and_wire_message_builders() {
    let mut cfg = LiveSessionConfig::for_live_backend(
        Some(300),
        true,
        Some("LOW".to_string()),
        Some("MEDIA_RESOLUTION_LOW".to_string()),
    );
    cfg.compression_trigger_tokens = Some(16_000);
    cfg.compression_target_tokens = Some(8_000);

    let tools = vec![GeminiToolSpec::new(
        "act",
        "Run lines",
        Some(json!({"type": "object"})),
    )];
    let setup = gemini::build_setup_message(
        DEFAULT_LIVE_BACKEND_MODEL,
        &cfg,
        "Be brief",
        &tools,
        Some(256),
        Some("handle_abc"),
    );
    let s = &setup["setup"];
    assert_eq!(s["model"], format!("models/{DEFAULT_LIVE_BACKEND_MODEL}"));
    assert_eq!(s["generationConfig"]["maxOutputTokens"], 256);
    assert_eq!(
        s["generationConfig"]["mediaResolution"],
        "MEDIA_RESOLUTION_LOW"
    );
    assert_eq!(
        s["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "LOW"
    );
    assert_eq!(
        s["tools"][0]["functionDeclarations"][0]["behavior"],
        "NON_BLOCKING"
    );
    assert_eq!(s["sessionResumption"]["handle"], "handle_abc");
    assert_eq!(s["proactivity"]["proactiveVideo"], true);
    assert_eq!(s["contextWindowCompression"]["triggerTokens"], "16000");

    // clientContent places images before last user turn and skips system messages
    let msgs = vec![
        ConversationMessage::system("sys"),
        ConversationMessage::user("first"),
        ConversationMessage::assistant("reply"),
        ConversationMessage::user("second"),
    ];
    let img = MediaFrame::new(vec![9, 8], "image/png");
    let cc = gemini::build_client_content_message(&msgs, true, &[img]).unwrap();
    let turns = cc["clientContent"]["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[1]["role"], "model");
    let last_parts = turns[2]["parts"].as_array().unwrap();
    assert_eq!(last_parts.len(), 2);
    assert_eq!(last_parts[0]["inlineData"]["mimeType"], "image/png");
    assert_eq!(last_parts[1]["text"], "second");
    assert!(gemini::build_client_content_message(&[], false, &[]).is_none());

    // Audio, video, text, toolResponse, cancel builders
    let audio_msg = gemini::build_audio_input_message(&[1, 2], DEFAULT_AUDIO_SAMPLE_RATE);
    assert_eq!(
        audio_msg["realtimeInput"]["audio"]["mimeType"],
        "audio/pcm;rate=16000"
    );
    assert_eq!(
        gemini::build_audio_stream_end_message()["realtimeInput"]["audioStreamEnd"],
        true
    );
    assert_eq!(
        gemini::build_text_input_message("hi")["realtimeInput"]["text"],
        "hi"
    );
    let tr = gemini::build_tool_response_message(&[ToolFunctionResponse::new(
        "c1",
        "act",
        json!({"ok": true}),
    )]);
    assert_eq!(tr["toolResponse"]["functionResponses"][0]["id"], "c1");
    assert!(gemini::build_cancel_message(true)["realtimeInput"]["activityStart"].is_object());
    assert_eq!(
        gemini::build_cancel_message(false)["clientContent"]["turnComplete"],
        false
    );
}

#[test]
fn gemini_live_event_parser_utterance_reassembly_and_interruption() {
    let mut parser = LiveEventParser::new();

    // Multi-piece utterance -> final is whole utterance, last_piece is last non-whitespace piece
    let e1 = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": "hello", "finished": false}}}),
        "",
    );
    assert_eq!(
        e1,
        vec![GeminiEvent::TranscriptIn {
            text: "hello".to_string(),
            final_utterance: false,
            last_piece: None,
        }]
    );
    let e2 = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": " world", "finished": true}}}),
        "",
    );
    assert_eq!(
        e2,
        vec![GeminiEvent::TranscriptIn {
            text: "hello world".to_string(),
            final_utterance: true,
            last_piece: Some(" world".to_string()),
        }]
    );

    // Empty finished closes utterance; duplicate finished emits nothing
    let _ = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": "open"}}}),
        "",
    );
    let _ = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": " mail"}}}),
        "",
    );
    let e3 = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"finished": true}}}),
        "",
    );
    assert_eq!(
        e3,
        vec![GeminiEvent::TranscriptIn {
            text: "open mail".to_string(),
            final_utterance: true,
            last_piece: Some(" mail".to_string()),
        }]
    );
    assert!(
        parser
            .parse_message(
                &json!({"serverContent": {"inputTranscription": {"finished": true}}}),
                ""
            )
            .is_empty()
    );

    // Words before turnComplete stay in caption (turnComplete does NOT reset accumulator)
    let _ = parser.parse_message(&json!({"serverContent": {"interrupted": true}}), "");
    let _ = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": "wait,"}}}),
        "",
    );
    let _ = parser.parse_message(&json!({"serverContent": {"turnComplete": true}}), "");
    let e4 = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": " stop", "finished": true}}}),
        "",
    );
    assert_eq!(
        e4,
        vec![GeminiEvent::TranscriptIn {
            text: "wait, stop".to_string(),
            final_utterance: true,
            last_piece: Some(" stop".to_string()),
        }]
    );

    // ACTIVITY_START resets abandoned partial
    let _ = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": "abandoned"}}}),
        "",
    );
    let act = parser.parse_message(&json!({"voiceActivity": {"type": "ACTIVITY_START"}}), "");
    assert_eq!(act, vec![GeminiEvent::Activity { active: true }]);
    let e5 = parser.parse_message(
        &json!({"serverContent": {"inputTranscription": {"text": "fresh", "finished": true}}}),
        "",
    );
    assert_eq!(
        e5,
        vec![GeminiEvent::TranscriptIn {
            text: "fresh".to_string(),
            final_utterance: true,
            last_piece: Some("fresh".to_string()),
        }]
    );

    // Interrupted frame drops text/outputTranscription but keeps audio; thought parts skipped
    let audio_b64 = BASE64.encode([10u8, 20, 30, 40]);
    let intr = parser.parse_message(
        &json!({
            "serverContent": {
                "interrupted": true,
                "modelTurn": {
                    "parts": [
                        {"thought": true, "text": "secret thought"},
                        {"inlineData": {"data": audio_b64}},
                        {"text": "cut-off tail"}
                    ]
                },
                "outputTranscription": {"text": "cut-off caption"},
                "turnComplete": true,
                "interactionStatus": "IN_PROGRESS"
            }
        }),
        "",
    );
    assert_eq!(
        intr,
        vec![
            GeminiEvent::Interrupted,
            GeminiEvent::AudioOut {
                data: vec![10, 20, 30, 40]
            }
        ]
    );
    assert_eq!(intr[0].kind(), "interrupted");
}

#[test]
fn gemini_session_state_turn_parser_and_constructors() {
    let mut state = LiveSessionState::default();
    state.apply_control_fields(
        &json!({
            "sessionResumptionUpdate": {"resumable": true, "newHandle": "h123"},
            "goAway": {"timeLeft": "30s"},
            "toolCallCancellation": {"ids": ["t1", "t2"]}
        }),
        100.0,
    );
    assert!(state.resumable);
    assert!(state.go_away_received);
    assert_eq!(state.go_away_time_left.as_deref(), Some("30s"));
    assert_eq!(state.cancelled_tool_ids, vec!["t1", "t2"]);
    assert_eq!(
        state.valid_handle(100.0 + RESUMPTION_HANDLE_TTL_S - 1.0),
        Some("h123")
    );
    assert_eq!(state.valid_handle(100.0 + RESUMPTION_HANDLE_TTL_S), None);

    let mut timing = GeminiTiming::new();
    let out = gemini::parse_turn_message(
        &json!({
            "usageMetadata": {"promptTokenCount": 42, "responseTokenCount": 7},
            "serverContent": {
                "inputTranscription": {"text": "hi"},
                "outputTranscription": {"text": "Hello!"},
                "turnComplete": true
            }
        }),
        "key",
        &mut state,
        Some(&mut timing),
    )
    .unwrap();
    assert_eq!(out.input_transcription.as_deref(), Some("hi"));
    assert_eq!(out.text_deltas, vec!["Hello!"]);
    assert!(out.turn_complete);
    assert_eq!(timing.input_tokens, Some(42));
    assert_eq!(timing.output_tokens, Some(7));
    assert!(timing.first_token_ms.is_some());
    assert!(timing.done_ms.is_some());

    // CancelHandle transitions
    let cancel = CancelHandle::new();
    assert!(!cancel.is_cancelled());
    cancel.cancel();
    assert!(cancel.is_cancelled());
    cancel.reset();
    assert!(!cancel.is_cancelled());

    // Constructors & defaults
    assert!(GeminiLiveBackend::with_defaults(None, None, None).is_err());
    let backend =
        GeminiLiveBackend::with_defaults(Some("models/gemini-live-1"), Some("k".into()), None)
            .unwrap();
    assert_eq!(backend.model, "gemini-live-1");
    assert_eq!(backend.name, "gemini-live:gemini-live-1");
    assert_eq!(GeminiLiveBackend::MAX_FPS, 1.0);
    assert_eq!(GeminiLiveBackend::BURST_FPS, 1.0);
    assert_eq!(GeminiLiveBackend::AUDIO_RATE, 16_000);
    const { assert!(!GeminiLiveBackend::PREFERS_CROPS) };

    let provider = GeminiLiveProvider::new(None, None, Some(GEMINI_DEFAULT_BASE_URL), None, true);
    assert_eq!(provider.model, GEMINI_DEFAULT_MODEL);
    assert!(provider.open_session("sys", vec![], None).is_err());
}

// ===========================================================================
// 4. ff_live_openai: URLs, PlaybackMatch, ImageContextBudget, Events & Config
// ===========================================================================

#[test]
fn openai_ws_url_validation_and_request_headers() {
    assert_eq!(
        openai::realtime_ws_url("https://api.openai.com/v1", OPENAI_DEFAULT_MODEL).unwrap(),
        format!("wss://api.openai.com/v1/realtime?model={OPENAI_DEFAULT_MODEL}")
    );
    assert_eq!(
        openai::realtime_ws_url("http://127.0.0.1:8080/v1/", "m").unwrap(),
        "ws://127.0.0.1:8080/v1/realtime?model=m"
    );
    // Remote non-TLS rejected
    assert!(openai::realtime_ws_url("http://api.openai.com/v1", "m").is_err());
    // Credentials or fragment rejected
    assert!(openai::realtime_ws_url("https://user:pass@api.openai.com/v1", "m").is_err());

    let url = openai::realtime_ws_url("wss://api.openai.com/v1", "m").unwrap();
    assert!(openai::build_ws_request(&url, "").is_err());
    let req = openai::build_ws_request(&url, "sk-test-123").unwrap();
    let auth = req.headers().get("authorization").unwrap();
    assert!(auth.is_sensitive());
    assert_eq!(auth.to_str().unwrap(), "Bearer sk-test-123");
}

#[test]
fn openai_playback_match_echo_suppression_and_soft_barge_in() {
    let wave: Vec<i16> = (0..4800)
        .map(|i| {
            let fi = i as f64;
            (12000.0 * (fi * 0.06 + fi * fi * 0.000018).sin() + 3600.0 * (fi * 0.19).sin()) as i16
        })
        .collect();

    let mut pb = PlaybackMatch::new();
    pb.append(&pcm16_from_samples(&wave[..2400]), 10.0);
    pb.append(&pcm16_from_samples(&wave[2400..]), 10.0);

    // Pure echo straddling boundary between two output packets is zeroed
    let echo_samples: Vec<i16> = wave[1967..2927]
        .iter()
        .enumerate()
        .map(|(i, &x)| x / 5 + (i % 23) as i16)
        .collect();
    let echo_bytes = pcm16_from_samples(&echo_samples);
    assert_eq!(pb.filter(&echo_bytes, 10.21), vec![0u8; echo_bytes.len()]);

    // Soft user voice 6, 8, or 10 dB below the echo MUST still pass through
    let voice: Vec<f64> = (0..echo_samples.len())
        .map(|i| (i as f64 * 0.087).sin())
        .collect();
    let echo_power: f64 = echo_samples
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / echo_samples.len() as f64;
    let voice_power: f64 = voice.iter().map(|&v| v * v).sum::<f64>() / voice.len() as f64;

    for below_db in [6.0_f64, 8.0, 10.0] {
        let gain = (echo_power * 10.0_f64.powf(-below_db / 10.0) / voice_power).sqrt();
        let mixed: Vec<i16> = echo_samples
            .iter()
            .zip(voice.iter())
            .map(|(&e, &v)| (e as f64 + gain * v) as i16)
            .collect();
        let mixed_bytes = pcm16_from_samples(&mixed);
        assert_eq!(
            pb.filter(&mixed_bytes, 10.21),
            mixed_bytes,
            "soft barge-in at -{below_db} dB must not be suppressed"
        );
    }

    // Echo window expires and cannot suppress future audio
    assert_eq!(pb.filter(&echo_bytes, 12.0), echo_bytes);
}

#[test]
fn openai_image_context_budget_keeps_full_screen_and_rebases_crops() {
    let full = RealtimeFrame::jpeg(vec![1, 2, 3], 320, 160);
    let crop = RealtimeFrame::jpeg(vec![4, 5], 32, 32).with_crop(json!({"x": 16, "y": 16}));
    assert!(!full.is_crop());
    assert!(crop.is_crop());
    assert!(full.data_url().starts_with("data:image/jpeg;base64,"));

    // Sequence: Full, Crop, Crop, Full, Crop
    for (limit, expected) in [(1usize, "FFFFF"), (2, "FCFFC"), (3, "FCCFC")] {
        let mut budget = ImageContextBudget::new(limit);
        budget.reset_for_new_session();
        assert!(!budget.prefers_crops);
        // Crop before any full frame is rejected
        assert!(budget.plan_frame(&crop, "note").is_none());

        let mut sent = String::new();
        for (i, want_crop) in [false, true, true, false, true].iter().enumerate() {
            let use_crop = *want_crop && budget.prefers_crops;
            let f = if use_crop { &crop } else { &full };
            let payloads = budget
                .plan_frame(f, if use_crop { "crop note" } else { "" })
                .unwrap();
            assert_eq!(payloads[0]["type"], "conversation.item.create");
            sent.push(if use_crop { 'C' } else { 'F' });
            assert!(
                budget.active_ids().len() <= limit,
                "step {i} exceeded limit {limit}"
            );
        }
        assert_eq!(sent, expected, "limit={limit}");
        assert_eq!(budget.frames_sent, 5);
    }
}

#[test]
fn openai_parse_server_event_function_calls_usage_and_cancellation() {
    let mut pb = PlaybackMatch::new();
    let audio_bytes = vec![1u8; 960];
    let audio_ev = openai::parse_server_event(
        &json!({
            "type": "response.output_audio.delta",
            "delta": BASE64.encode(&audio_bytes)
        }),
        DEFAULT_FUNCTION_CALL_EVENT,
        Some(&mut pb),
        1.0,
    );
    assert_eq!(audio_ev, vec![OpenAiEvent::AudioOut { audio: audio_bytes }]);

    // Only completed function_call on response.output_item.done is dispatched
    let incomplete = openai::parse_server_event(
        &json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "status": "incomplete",
                "call_id": "c2",
                "name": "say",
                "arguments": "{\"text\":\"hi\"}"
            }
        }),
        DEFAULT_FUNCTION_CALL_EVENT,
        None,
        1.0,
    );
    assert!(incomplete.is_empty());

    let completed = openai::parse_server_event(
        &json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "status": "completed",
                "call_id": "c1",
                "name": "say",
                "arguments": "{\"text\":\"hello\"}"
            }
        }),
        DEFAULT_FUNCTION_CALL_EVENT,
        None,
        1.0,
    );
    assert_eq!(
        completed,
        vec![OpenAiEvent::ToolCall {
            call_id: "c1".to_string(),
            name: "say".to_string(),
            args: json!({"text": "hello"}),
        }]
    );

    // Qwen-style function_call_event dispatches directly on arguments.done
    let qwen_ev = openai::parse_server_event(
        &json!({
            "type": "response.function_call_arguments.done",
            "call_id": "q1",
            "name": "say",
            "arguments": "{\"text\":\"hi\"}"
        }),
        "response.function_call_arguments.done",
        None,
        1.0,
    );
    assert_eq!(
        qwen_ev,
        vec![OpenAiEvent::ToolCall {
            call_id: "q1".to_string(),
            name: "say".to_string(),
            args: json!({"text": "hi"}),
        }]
    );

    // Speech & transcript events tie item_id
    assert_eq!(
        openai::parse_server_event(
            &json!({"type": "input_audio_buffer.speech_started", "item_id": "u1"}),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.0
        ),
        vec![OpenAiEvent::Activity {
            active: true,
            item_id: Some("u1".to_string()),
        }]
    );
    assert_eq!(
        openai::parse_server_event(
            &json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "u1",
                "transcript": "hi"
            }),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.0
        ),
        vec![OpenAiEvent::TranscriptIn {
            text: "hi".to_string(),
            final_transcript: true,
            item_id: Some("u1".to_string()),
        }]
    );
    assert_eq!(
        openai::parse_server_event(
            &json!({"type": "conversation.item.input_audio_transcription.failed", "item_id": "u2"}),
            DEFAULT_FUNCTION_CALL_EVENT,
            None,
            1.0
        ),
        vec![OpenAiEvent::TranscriptFailed {
            item_id: Some("u2".to_string()),
        }]
    );

    // Cancelled response.done emits [Interrupted, Usage, TurnComplete]
    let done_evs = openai::parse_server_event(
        &json!({
            "type": "response.done",
            "response": {
                "status": "cancelled",
                "usage": {
                    "input_token_details": {"audio_tokens": 10, "image_tokens": 5},
                    "output_token_details": {"text_tokens": 3}
                }
            }
        }),
        DEFAULT_FUNCTION_CALL_EVENT,
        Some(&mut pb),
        1.5,
    );
    assert_eq!(done_evs.len(), 3);
    assert_eq!(done_evs[0], OpenAiEvent::Interrupted);
    match &done_evs[1] {
        OpenAiEvent::Usage(u) => assert_eq!((u.in_audio, u.in_image, u.out_text), (10, 5, 3)),
        other => panic!("expected Usage, got {other:?}"),
    }
    assert_eq!(done_evs[2], OpenAiEvent::TurnComplete);
}

#[test]
fn openai_backend_and_turn_client_session_payloads() {
    assert!(OpenAIRealtimeBackend::new(OpenAIRealtimeConfig::new("")).is_err());

    let text_backend = OpenAIRealtimeBackend::new(OpenAIRealtimeConfig::new("sk-test")).unwrap();
    assert!(text_backend.late_user_transcripts());
    assert!(text_backend.prefers_crops());
    assert_eq!(text_backend.max_fps, DEFAULT_MAX_FPS);
    assert_eq!(text_backend.burst_fps, DEFAULT_BURST_FPS);
    assert_eq!(text_backend.audio_rate, AUDIO_RATE_HZ);
    assert_eq!(DEFAULT_KEEP_IMAGES, 2);

    let no_tx =
        OpenAIRealtimeBackend::new(OpenAIRealtimeConfig::new("sk-test").with_transcribe(None))
            .unwrap();
    assert!(!no_tx.late_user_transcripts());

    let speak_backend = OpenAIRealtimeBackend::new(
        OpenAIRealtimeConfig::new("sk-test")
            .with_speak(true)
            .with_silence_ms(300),
    )
    .unwrap();
    let tools = vec![RealtimeToolSpec::new(
        "act",
        "Run lines",
        json!({"type": "object"}),
    )];
    let update = speak_backend.session_update("system prompt", &tools);
    assert_eq!(update["type"], "session.update");
    assert_eq!(update["session"]["output_modalities"], json!(["audio"]));
    assert_eq!(
        update["session"]["audio"]["input"]["noise_reduction"]["type"],
        "far_field"
    );
    let vad = &update["session"]["audio"]["input"]["turn_detection"];
    assert_eq!(vad["type"], "server_vad");
    assert_eq!(vad["interrupt_response"], true);
    assert_eq!(vad["create_response"], true);
    assert!(vad.get("threshold").is_none());

    let text_update = text_backend.session_update("sys", &tools);
    assert_eq!(text_update["session"]["output_modalities"], json!(["text"]));

    // Single-turn client payload builders
    assert!(OpenAIRealtimeTurnClient::new("", "", "").is_err());
    let turn_client = OpenAIRealtimeTurnClient::new("", "sk-test", "").unwrap();
    assert_eq!(turn_client.model, OPENAI_DEFAULT_MODEL);
    let msgs = vec![
        RealtimeMessage::new("system", "sys1"),
        RealtimeMessage::new("developer", "sys2"),
        RealtimeMessage::new("user", "hello"),
        RealtimeMessage::new("assistant", "world"),
    ];
    let su = OpenAIRealtimeTurnClient::build_session_update(&msgs, &tools, 512);
    assert_eq!(su["session"]["instructions"], "sys1\nsys2");
    assert!(su["session"]["audio"]["input"]["turn_detection"].is_null());
    assert_eq!(su["session"]["max_output_tokens"], 512);

    let frame = RealtimeFrame::jpeg(vec![7, 8], 100, 100);
    let items = OpenAIRealtimeTurnClient::build_item_payloads(&msgs, &[frame]);
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["item"]["content"][0]["type"], "input_text");
    assert_eq!(items[1]["item"]["content"][0]["type"], "output_text");
    assert_eq!(items[2]["item"]["content"][0]["type"], "input_image");
}
