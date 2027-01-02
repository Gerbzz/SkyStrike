//! Short, explicit browser commands share a path for final speech and typed text.
//! Browser pages and model replies never supply a batch-close authorization.
use super::*;
use skystrike_core::instant::{clean_command, is_browser_app};
use skystrike_win::{
    input::{browser_windows, default_browser_name},
    visible_tabs::Review,
};
#[derive(Default)]
pub(super) struct State {
    pub(super) chosen: Option<BoundPrivateWindow>,
    names: Option<Vec<String>>,
    labels: Vec<String>,
    preview: Option<Review>,
    pub(super) approved: Option<Review>,
}
const NAME_HELP: &str =
    "Name the tabs to keep in this window. For example, close all tabs except Calendar and News.";
const CHOOSE: &str =
    "More than one browser window matches. Name the browser or switch to the one you want.";
const NO_MATCH: &str = "No matching open browser window. I didn't open another one.";
fn cleaned(text: &str) -> String {
    let s = clean_command(text).to_lowercase().replace('’', "'");
    let mut rest = s.as_str();
    while let Some(word) = ["okay", "ok", "now", "hey", "skystrike", "please"]
        .into_iter()
        .find(|w| {
            rest.strip_prefix(w)
                .is_some_and(|x| x.starts_with([' ', ',']))
        })
    {
        rest = rest[word.len()..].trim_start_matches([' ', ',']);
    }
    clean_command(rest).to_lowercase()
}
#[derive(Default, PartialEq, Debug)]
struct Open {
    app: Option<&'static str>,
    other: bool,
    existing: bool,
}
fn open(text: &str, context: bool) -> Option<Open> {
    let (verb, noun) = [
        "click on ",
        "switch over to ",
        "switch to ",
        "go back to ",
        "go to ",
        "focus on ",
        "focus ",
        "bring up ",
        "show me ",
        "open up ",
        "open ",
        "pull up ",
        "bring back ",
        "restore ",
        "launch ",
        "show ",
    ]
    .into_iter()
    .find_map(|v| text.strip_prefix(v).map(|n| (v, n)))?;
    let mut result = Open {
        existing: !matches!(
            verb,
            "open up " | "open " | "launch " | "bring up " | "pull up "
        ),
        ..Default::default()
    };
    let mut explicit = false;
    let mut what = noun.trim();
    for prefix in ["the ", "my ", "an ", "a "] {
        if let Some(s) = what.strip_prefix(prefix) {
            what = s;
            break;
        }
    }
    for suffix in [
        " that's already open",
        " that is already open",
        " that's open",
        " that is open",
        " already open",
        " on the taskbar",
        " from the taskbar",
        " at the bottom",
        " on the bottom",
        " down at the bottom",
        " on the bottom of the screen",
    ] {
        if let Some(s) = what.strip_suffix(suffix) {
            result.existing = true;
            explicit = true;
            what = s;
            break;
        }
    }
    for prefix in [
        "other ",
        "existing ",
        "already open ",
        "current ",
        "minimized ",
        "last ",
    ] {
        if let Some(s) = what.strip_prefix(prefix) {
            result.other = prefix == "other ";
            result.existing = true;
            explicit = true;
            what = s;
            break;
        }
    }
    let what = what.strip_suffix(" window").unwrap_or(what);
    if what == "one" && explicit && context && matches!(verb, "go to " | "switch to ") {
        result.other = true;
    }
    result.app = match what {
        "browser" | "web browser" | "default browser" => None,
        "one" if context && explicit => None,
        "chrome" | "google chrome" | "chrome browser" | "google chrome browser" => Some("chrome"),
        "edge" | "ms edge" | "microsoft edge" | "edge browser" => Some("msedge"),
        "firefox" | "mozilla firefox" => Some("firefox"),
        "brave" | "brave browser" => Some("brave"),
        "opera" => Some("opera"),
        "vivaldi" => Some("vivaldi"),
        "zen" => Some("zen"),
        "arc" => Some("arc"),
        _ => return None,
    };
    Some(result)
}
type Window = (BoundPrivateWindow, String);
fn select(
    request: &Open,
    windows: Vec<Window>,
    active: Option<WindowIdentity>,
    default: Option<&str>,
) -> Result<Option<Window>, &'static str> {
    let app = |w: &Window| {
        w.0.process_name
            .to_ascii_lowercase()
            .trim_end_matches(".exe")
            .to_owned()
    };
    let mut matches: Vec<_> = windows
        .into_iter()
        .filter(|w| {
            request.app.is_none_or(|name| app(w) == name)
                && (!request.other || Some(w.0.identity()) != active)
        })
        .collect();
    if matches.len() > 1 {
        if let Some(i) = matches.iter().position(|w| Some(w.0.identity()) == active) {
            return Ok(Some(matches.remove(i)));
        }
        if !request.other
            && let Some(name) = default
        {
            let mut preferred = matches.iter().filter(|w| app(w) == name);
            if let Some(w) = preferred.next()
                && preferred.next().is_none()
            {
                return Ok(Some(w.clone()));
            }
        }
        return Err(CHOOSE);
    }
    match matches.pop() {
        None if request.existing => Err(NO_MATCH),
        other => Ok(other),
    }
}
// A lookup failure must not fall through to a blind Ctrl+W loop.
fn keep(text: &str) -> Option<Result<Vec<String>, &'static str>> {
    let rest = text
        .strip_prefix("close out of ")
        .or_else(|| text.strip_prefix("close out "))
        .or_else(|| text.strip_prefix("close "))?;
    if rest.contains("tabs")
        && [
            " except",
            " except for",
            " apart from",
            " other than",
            " but keep",
            " besides",
        ]
        .iter()
        .any(|s| rest.ends_with(s))
    {
        return Some(Err(NAME_HELP));
    }
    let (before, after) = [
        " except for ",
        " except ",
        " but keep ",
        " other than ",
        " apart from ",
        " besides ",
    ]
    .into_iter()
    .find_map(|s| rest.split_once(s))
    .or_else(|| rest.strip_prefix("all but ").map(|x| ("all tabs", x)))?;
    let before = before.trim_end_matches(',');
    if !before.contains("tabs") && !matches!(before, "everything" | "all" | "the rest") {
        return None;
    }
    if !before.split_whitespace().all(|s| {
        matches!(
            s,
            "all"
                | "of"
                | "the"
                | "my"
                | "these"
                | "open"
                | "browser"
                | "tabs"
                | "in"
                | "this"
                | "window"
                | "other"
                | "everything"
                | "rest"
        )
    }) {
        return Some(Err(NAME_HELP));
    }
    let list = after
        .trim()
        .trim_end_matches(['?', '.', '!'])
        .replace(", and ", ",")
        .replace(" and ", ",")
        .replace(" & ", ",");
    let mut names = vec![];
    for phrase in list.split(',') {
        let s = phrase.trim();
        let s = s
            .strip_suffix(" tab")
            .map(|v| v.strip_prefix("the ").unwrap_or(v))
            .unwrap_or(s)
            .trim_matches(['"', '“', '”'])
            .trim();
        if s.chars().count() < 2
            || s.chars().count() > 96
            || s.ends_with(" and")
            || s.ends_with(" or")
            || s.starts_with("then ")
            || s.contains(" then ")
            || s.contains("except ")
            || matches!(
                s,
                "them"
                    | "the two"
                    | "these"
                    | "this"
                    | "that"
                    | "it"
                    | "those"
                    | "this one"
                    | "current"
                    | "the ones i mentioned"
            )
            || names.iter().any(|x| x == s)
        {
            return Some(Err(NAME_HELP));
        }
        names.push(s.to_owned());
    }
    Some(if names.len() > 8 {
        Err(NAME_HELP)
    } else {
        Ok(names)
    })
}
pub(super) fn batch(cmd: &ActionCommand) -> bool {
    matches!(cmd,ActionCommand::BrowserAct{op,..} if op.trim().eq_ignore_ascii_case("keep_tabs"))
}
fn command() -> ActionCommand {
    ActionCommand::BrowserAct {
        op: "keep_tabs".into(),
        target: "this browser window".into(),
        value: None,
    }
}
impl Session {
    pub(super) fn direct_browser(&mut self, text: &str, direct: bool) -> bool {
        if !self.live
            || self.attached.is_some()
            || self.operator_run.is_some()
            || self.s.private_target.is_some()
        {
            return false;
        }
        let request = cleaned(text);
        if let Some(names) = keep(&request) {
            if !direct || self.s.mode != AgentMode::Drive || self.s.safe_check {
                self.finish(
                    "Closing several tabs requires a fresh Drive request and physical approval."
                        .into(),
                    false,
                );
                return true;
            }
            match names {
                Err(why) => self.finish(why.into(), true),
                Ok(names) => {
                    self.flow.browser.names = Some(names);
                    self.s.turn_log[0].path_summary = "Review tabs in the current window".into();
                    self.plan.push_back(command());
                    self.advance();
                }
            }
            return true;
        }
        if self.s.mode != AgentMode::Drive || self.s.safe_check {
            return false;
        }
        let context = self
            .desktop
            .target
            .as_ref()
            .is_some_and(|t| is_browser_app(&t.process_name))
            || self
                .s
                .turn_log
                .get(1)
                .is_some_and(|turn| open(&cleaned(&turn.transcript), false).is_some());
        let Some(request) = open(&request, context) else {
            return false;
        };
        let result = self.open_browser(request);
        match result {
            Ok(cmd) => {
                self.s.turn_log[0].path_summary = "Browser window selection".into();
                self.s.turn_log[0].latency.fast_path = true;
                self.plan.push_back(cmd);
                self.advance();
            }
            Err(why) => self.finish(why.into(), true),
        }
        true
    }
    fn open_browser(&mut self, request: Open) -> Result<ActionCommand, &'static str> {
        let candidates = browser_windows().map_err(|_| NO_MATCH)?;
        let default = if candidates.len() == 1 || request.app.is_some() {
            None
        } else {
            default_browser_name()
        };
        match select(&request, candidates, self.origin, default.as_deref())? {
            Some((bound, title)) => {
                self.flow.browser.chosen = Some(bound);
                Ok(ActionCommand::FocusWindow { title })
            }
            None => {
                let target = request
                    .app
                    .or(default.as_deref())
                    .ok_or("Which browser should I open?")?;
                Ok(ActionCommand::LaunchApp {
                    target: target.into(),
                })
            }
        }
    }
    fn tab_context(&self) -> Option<WindowIdentity> {
        if self.model_turn
            || !self.live
            || self.s.mode != AgentMode::Drive
            || self.s.safe_check
            || self.attached.is_some()
            || self.operator_run.is_some()
            || self.s.private_target.is_some()
            || self.foreground_protection_state().1
            || self.plan.len() != 1
            || self.plan.front() != Some(&command())
            || self.hooks.is_aborted()
            || self.hooks.physical_takeover_detected()
            || self.hooks.turn_cancel_gen() != self.turn_cancel_gen
        {
            return None;
        }
        let id = self.origin?;
        (capture_foreground_window(std::process::id())
            .is_some_and(|w| target_id(&w) == id && is_browser_app(&w.process_name)))
        .then_some(id)
    }
    pub(super) fn inspect_tabs(&mut self) {
        if !self.prepare_foreground() {
            return;
        }
        let Some((window, names)) = self.tab_context().zip(self.flow.browser.names.take()) else {
            self.cancel_turn(
                "Bring the intended browser window forward and repeat the full request.",
            );
            return;
        };
        self.flow.browser.labels = names.clone();
        self.s.status_message = "Checking tabs in this window…".into();
        let (tx, turn) = (self.events.clone(), self.turn);
        self.task = Some(
            tokio::spawn(async move {
                let result = tokio::time::timeout(
                    Duration::from_secs(3),
                    tokio::task::spawn_blocking(move || Review::inspect(window, &names)),
                )
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_else(|| Err("Browser did not respond. No tabs closed.".into()));
                let _ = tx.send(Event::TabsInspected(turn, result));
            })
            .abort_handle(),
        );
    }
    pub(super) fn review_tabs(&mut self, result: Result<Review, String>) {
        self.task = None;
        let review = match result {
            Ok(r) => r,
            Err(e) => {
                self.cancel_turn(&e);
                return;
            }
        };
        if self.tab_context() != Some(review.window()) {
            self.cancel_turn(DRIFT);
            return;
        }
        if review.close_count() == 0 {
            self.finish(
                "Only the requested tabs are open in this window.".into(),
                true,
            );
            return;
        }
        self.present_tabs(review);
    }
    fn present_tabs(&mut self, review: Review) {
        let Ok(names) = review
            .kept()
            .map(review_literal)
            .collect::<Result<Vec<_>, _>>()
        else {
            self.cancel_turn("Tab names cannot be displayed safely. No tabs closed.");
            return;
        };
        let mut label = format!(
            "Keep {}. Close {} others here.",
            names.join(", "),
            review.close_count()
        );
        // For long titles show every verified user-supplied phrase with its
        // tab number. Never truncate the review or silently drop a kept item.
        if label.chars().count()
            > Confirmation::summary_capacity(None, crate::overlay::virtual_desktop_bounds().2)
            && self.flow.browser.labels.len() == names.len()
            && let Ok(indexed) = review
                .kept_positions()
                .zip(&self.flow.browser.labels)
                .map(|(i, name)| review_literal(name).map(|name| format!("#{i} {name}")))
                .collect::<Result<Vec<_>, _>>()
        {
            label = format!(
                "Keep {}. Close {} others here.",
                indexed.join(", "),
                review.close_count()
            );
        }
        let reason = "Check the tabs to keep. Other tabs may have unsaved work.".to_string();
        let prompt = self
            .desktop
            .gate
            .arm_pending_confirmation(command(), label, reason, self.hooks.f8_approval_seq())
            .map(|p| Confirmation {
                prompt_id: p.id,
                application: None,
                target_summary: p.target_summary.clone(),
                reason: p.reason.clone(),
                is_typing: false,
            })
            .filter(|c| c.fits_overlay(crate::overlay::virtual_desktop_bounds().2))
            .ok_or("The full keep list does not fit. No tabs closed.");
        self.flow.browser.preview = Some(review);
        self.request_confirmation(prompt, [None, None]);
    }
    pub(super) fn approve_tabs(&mut self) -> bool {
        let Some(review) = self.flow.browser.preview.take() else {
            return false;
        };
        if self.tab_context() != Some(review.window())
            || !matches!(
                self.action_policy(&command()),
                SafetyDecision::RequireConfirm {
                    tier: safety::RiskTier::Tier3Critical,
                    ..
                }
            )
        {
            return false;
        }
        self.flow.browser.approved = Some(review);
        true
    }
    pub(super) fn apply_tabs(&mut self, step: String) {
        let Some(review) = self.flow.browser.approved.take() else {
            self.cancel_turn("No tab approval.");
            return;
        };
        let window = review.window();
        if self.tab_context() != Some(window) {
            self.cancel_turn(DRIFT);
            return;
        }
        let injector = WinInputInjector::for_turn(self.hooks.clone(), self.turn_cancel_gen)
            .with_window(window);
        let (tx, turn) = (self.events.clone(), self.turn);
        self.s.status_message = "Closing and checking the reviewed tabs…".into();
        self.task = Some(
            tokio::spawn(async move {
                // Aborting a Tokio task does not interrupt an in-flight COM call.
                // Revoke it independently so a stale worker cannot close the next tab.
                struct Permit(Arc<AtomicBool>);
                impl Drop for Permit {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release)
                    }
                }
                let permit = Permit(Arc::new(AtomicBool::new(true)));
                let active = permit.0.clone();
                let result = tokio::task::spawn_blocking(move || {
                    review.apply(&injector, || active.load(Ordering::Acquire))
                })
                .await
                .unwrap_or_else(|_| Err("Check browser tabs. Verification interrupted.".into()))
                .map(|summary| WaveCActionOutcome {
                    planner_note: summary.clone(),
                    summary,
                    evidence: skystrike_core::assessor::TargetEvidence {
                        observation_id: format!("browser-tabs-{step}"),
                        step_id: step,
                        tool_name: "visible_browser_tabs".into(),
                        artifact_paths: Vec::new(),
                        artifacts_verified_on_disk: false,
                    },
                    async_op: None,
                    resolved_click: None,
                });
                let _ = tx.send(Event::WaveCExecuted(turn, result));
            })
            .abort_handle(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn window(id: isize, process: &str) -> Window {
        (
            BoundPrivateWindow {
                hwnd: id,
                pid: 12,
                creation_time_100ns: 200,
                process_name: process.into(),
            },
            "Identical page name".into(),
        )
    }
    #[tokio::test]
    #[ignore = "requires the disposable Windows desktop from test-visible-tabs.ps1"]
    async fn browser_session_fixture() {
        use skystrike_win::hooks::InputOrigin;
        use std::io::Write;
        use windows::Win32::{
            Foundation::HWND,
            UI::WindowsAndMessaging::{IsIconic, SW_SHOWMINNOACTIVE, ShowWindow},
        };
        let pid: u32 = std::env::var("SKY_TAB_FIXTURE_PID")
            .unwrap()
            .parse()
            .unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(std::env::var("SKY_TAB_FIXTURE_LOG").unwrap())
            .unwrap();
        std::panic::set_hook(Box::new(|p| {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(std::env::var("SKY_TAB_FIXTURE_LOG").unwrap())
                .unwrap();
            writeln!(f, "{p}").unwrap();
        }));
        let mut all = browser_windows().unwrap();
        assert_eq!(all.len(), 1);
        let (bound, title) = all.pop().unwrap();
        assert!(bound.pid == pid && title.starts_with("SkyFixture "));
        writeln!(file, "{}", tools::web::fixture_link_check(bound.identity())).unwrap();
        let id = bound.identity();
        let labels = vec!["Harbor".to_owned(), "Forest".to_owned()];
        let preview = Review::inspect(id, &labels).unwrap();
        assert_eq!(preview.close_count(), 3);
        assert_eq!(
            preview.kept().collect::<Vec<_>>(),
            ["SkyFixture Harbor", "SkyFixture Forest"]
        );
        let mut s = LiveSessionSnapshot::new(std::env::temp_dir(), None, None, false);
        s.tts_muted = true;
        let mut actor = Session::new(s, SafetyHookState::new(), None);
        actor.s.mode = AgentMode::Drive;
        actor.live = true;
        unsafe {
            let _ = ShowWindow(HWND(id.hwnd as _), SW_SHOWMINNOACTIVE);
        }
        tokio::time::sleep(Duration::from_millis(275)).await;
        assert!(unsafe { IsIconic(HWND(id.hwnd as _)) }.as_bool());
        let start = Instant::now();
        let command = actor
            .open_browser(open(&cleaned("open up my browser"), false).unwrap())
            .unwrap();
        assert!(matches!(command, ActionCommand::FocusWindow { .. }));
        let chosen = actor.flow.browser.chosen.take().unwrap();
        assert_eq!(chosen, bound);
        let injector = WinInputInjector::new(actor.hooks.clone()).with_named_window(chosen);
        let result = injector.execute_checked(&command, &[], None, false).await;
        writeln!(file, "Focus {result:?} in {:?}", start.elapsed()).unwrap();
        assert!(!unsafe { IsIconic(HWND(id.hwnd as _)) }.as_bool());
        assert_eq!(browser_windows().unwrap().len(), 1);
        if capture_foreground_window(std::process::id()).map(|w| target_id(&w)) != Some(id) {
            // A non-input desktop has no foreground. Check restore and refusal,
            // then the prompt and a stale approval in isolation. No fake foreground.
            actor.submit(
                "close out of all the browser tabs except Harbor and Forest",
                "Parakeet",
                20.,
            );
            assert!(!actor.model_turn && actor.s.pending_confirmation.is_none());
            assert!(!actor.s.busy && actor.s.turn_log[0].commands_executed == 0);
            assert_eq!(Review::inspect(id, &labels).unwrap().close_count(), 3);
            actor.present_tabs(preview);
            let c = actor.s.pending_confirmation.as_ref().expect("review");
            assert!(
                c.target_summary.contains("Harbor")
                    && c.target_summary.contains("Forest")
                    && c.target_summary.contains("3 others")
            );
            let prompt = c.prompt_id;
            actor.command(LiveSessionCommand::ConfirmationPresented(prompt));
            actor.hooks.handle_physical_f8(InputOrigin::Physical, true);
            actor.hooks.handle_physical_f8(InputOrigin::Physical, false);
            actor.approve();
            actor.approve();
            assert!(actor.flow.browser.approved.is_none());
            assert_eq!(Review::inspect(id, &labels).unwrap().close_count(), 3);
            writeln!(file,"Inactive desktop: restored one window, no foreground claimed, preview correct, stale approval refused.").unwrap();
            writeln!(file, "PASS").unwrap();
            return;
        }
        let start = Instant::now();
        actor.submit(
            "Okay, now close out of all the browser tabs except Harbor and Forest.",
            "Parakeet",
            20.,
        );
        assert!(!actor.model_turn);
        for _ in 0..300 {
            if actor.s.pending_confirmation.is_some() || !actor.s.busy {
                break;
            }
            if let Ok(ev) = actor.rx.try_recv() {
                actor.event(ev);
            }
            actor.tick();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let confirmation = actor.s.pending_confirmation.as_ref().unwrap_or_else(|| {
            panic!(
                "No review: {} {:?}",
                actor.s.status_message, actor.s.turn_log[0].action_summary
            )
        });
        let prompt = confirmation.prompt_id;
        assert!(
            confirmation.target_summary.contains("Harbor")
                && confirmation.target_summary.contains("Forest")
        );
        assert!(confirmation.target_summary.contains("3 others"));
        writeln!(file, "Review in {:?}", start.elapsed()).unwrap();
        assert_eq!(Review::inspect(id, &labels).unwrap().close_count(), 3);
        actor.command(LiveSessionCommand::ConfirmationPresented(prompt));
        let start = Instant::now();
        // In-memory hook edges for the disposable test actor only. No keyboard input.
        actor.hooks.handle_physical_f8(InputOrigin::Physical, true);
        actor.hooks.handle_physical_f8(InputOrigin::Physical, false);
        for _ in 0..360 {
            if !actor.s.busy {
                break;
            }
            actor.tick();
            if let Ok(ev) = actor.rx.try_recv() {
                actor.event(ev);
            }
            tokio::time::sleep(Duration::from_millis(8)).await;
        }
        writeln!(
            file,
            "Result in {:?}: {}",
            start.elapsed(),
            actor.s.turn_log[0].action_summary
        )
        .unwrap();
        assert_eq!(Review::inspect(id, &labels).unwrap().close_count(), 0);
        assert!(!actor.model_turn && !actor.s.busy);
        assert_eq!(actor.s.turn_log[0].commands_executed, 1);
        writeln!(file, "PASS").unwrap();
    }
    #[test]
    fn prefer_open_browser_and_other_window_by_identity() {
        let chrome = window(1, "chrome.exe");
        let second = window(2, "chrome.exe");
        let firefox = window(3, "firefox.exe");
        let active = Some(chrome.0.identity());
        for phrase in [
            "open up my browser",
            "Can you open my browser?",
            "open the web browser",
            "open Chrome",
            "Open up Google Chrome.",
        ] {
            let ask = open(&cleaned(phrase), false).unwrap();
            assert_eq!(
                select(&ask, vec![chrome.clone()], None, Some("msedge")),
                Ok(Some(chrome.clone()))
            );
            assert_eq!(
                select(&ask, vec![second.clone(), chrome.clone()], active, None),
                Ok(Some(chrome.clone()))
            );
            assert_eq!(
                select(&ask, vec![second.clone(), chrome.clone()], None, None),
                Err(CHOOSE)
            );
        }
        for phrase in [
            "go to the other browser",
            "open up the other browser that's already open",
            "switch to the other browser window",
        ] {
            let ask = open(&cleaned(phrase), true).unwrap();
            assert_eq!(
                select(&ask, vec![chrome.clone(), second.clone()], active, None),
                Ok(Some(second.clone()))
            );
            assert_eq!(
                select(&ask, vec![chrome.clone()], active, None),
                Err(NO_MATCH)
            );
            assert_eq!(
                select(
                    &ask,
                    vec![chrome.clone(), second.clone(), firefox.clone()],
                    active,
                    None
                ),
                Err(CHOOSE)
            );
        }
        let ask = open("open my browser", false).unwrap();
        assert_eq!(
            select(&ask, vec![firefox.clone(), chrome], None, Some("firefox")),
            Ok(Some(firefox))
        );
        assert_eq!(select(&ask, vec![], None, None), Ok(None));
        assert!(open("go to the one on the bottom", false).is_none());
        assert!(open("go to the one on the bottom", true).unwrap().existing);
        for s in [
            "open a new browser",
            "open my browser and look for a lamp",
            "don't open chrome",
            "how to open my browser",
            "open paint",
            "open a new tab",
        ] {
            assert!(open(s, false).is_none())
        }
    }
    #[test]
    fn explicit_keep_list_requires_each_label() {
        for s in [
            "Close all tabs except Harbor and Forest.",
            "Okay, now close out of all the browser tabs except for Harbor and Forest.",
            "close all of my tabs but keep Harbor, Forest",
            "close all tabs except the Harbor tab and the Forest tab",
        ] {
            assert_eq!(
                keep(&cleaned(s)),
                Some(Ok(vec!["harbor".into(), "forest".into()])),
                "{s}"
            );
        }
        for s in [
            "close all tabs except them",
            "close all tabs except harbor and harbor",
            "close all tabs except harbor and then quit",
            "close all tabs except ,",
            "close all tabs except forest and",
        ] {
            assert!(keep(&cleaned(s)).is_some_and(|r| r.is_err()), "{s}");
        }
        for s in [
            "how do I close all tabs except work",
            "don't close any tabs except work",
            "close this tab",
            "type close all tabs except forest",
        ] {
            assert!(keep(&cleaned(s)).is_none());
        }
    }
    #[test]
    fn no_automatic_or_private_tab_closure() {
        for mode in [
            safety::PermissionMode::RequestReview,
            safety::PermissionMode::Auto,
            safety::PermissionMode::Turbo,
        ] {
            let gate = safety::SafetyGate::default();
            assert!(matches!(
                gate.evaluate_with_permission(AgentMode::Drive, mode, &command()),
                SafetyDecision::RequireConfirm {
                    tier: safety::RiskTier::Tier3Critical,
                    ..
                }
            ));
            for m in [AgentMode::Guide, AgentMode::Background, AgentMode::DryRun] {
                assert!(matches!(
                    gate.evaluate_with_permission(m, mode, &command()),
                    SafetyDecision::Block { .. }
                ));
            }
        }
    }
    #[tokio::test]
    async fn speech_and_typed_requests_require_explicit_live_review() {
        for source in ["Typed", "Parakeet"] {
            let mut s = LiveSessionSnapshot::new(std::env::temp_dir(), None, None, false);
            s.tts_muted = true;
            let mut actor = Session::new(s, SafetyHookState::new(), None);
            actor.s.mode = AgentMode::Guide;
            actor.live = true;
            actor.submit(
                "close all the browser tabs except Harbor and Forest",
                source,
                12.,
            );
            assert!(!actor.s.busy && !actor.model_turn);
            assert_eq!(actor.s.turn_log[0].commands_executed, 0);
            assert!(
                actor.s.turn_log[0]
                    .action_summary
                    .contains("physical approval")
            );
            assert!(!actor.approve_tabs());
            actor.s.mode = AgentMode::Drive;
            actor.submit_with_badge(
                "close all tabs except Harbor and Forest",
                source,
                1.,
                None,
                false,
            );
            assert!(!actor.s.busy && !actor.model_turn && actor.s.pending_confirmation.is_none());
            assert!(!actor.approve_tabs());
        }
    }
}
