//! Freefall interruptible desktop task queue and priority preemption.
//!
//! Pure-Rust rewrite of `freefall/tasks/queue.py`: strict splitting of numbered
//! and bulleted task lists, CLI `--text` normalization, outcome classification,
//! sequential execution with stop/question/failure preemption, plain-text
//! reporting, and a priority-preemptive [`TaskQueue`] supporting user-typed
//! answers, dismissal before start, and immediate stop.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Maximum number of items accepted when splitting a single text request into a task list.
pub const MAX_ITEMS: usize = 20;

/// Wire status string for a task that completed successfully.
pub const OUTCOME_OK: &str = "done";
/// Wire status string for a task dismissed or finished before it started.
pub const OUTCOME_SKIPPED: &str = "skipped";
/// Wire status string for a task that ended with a question for the user.
pub const OUTCOME_ASKED: &str = "asked";
/// Wire status string for a task stopped by the user or declined confirmation.
pub const OUTCOME_STOPPED: &str = "stopped";
/// Wire status string for a task that failed, errored, timed out, or was refused.
pub const OUTCOME_FAILED: &str = "failed";

struct QueuePatterns {
    item: Regex,
    heading: Regex,
    keep_going: Regex,
}

fn patterns() -> &'static QueuePatterns {
    static PATS: OnceLock<QueuePatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_task_queue regex");
        QueuePatterns {
            item: rx(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(?P<text>\S.*?)\s*$"),
            heading: rx(
                r"(?i)^\s*(?:please[,\s]+)?(?:(?:do|run)\s+(?:these|the following)(?:\s+(?:tasks|things))?|(?:my\s+)?(?:tasks|to-?dos|todo list|to do list))(?:\s+(?:in order|one (?:after|by) (?:another|one)|for me))?\s*:\s*$",
            ),
            keep_going: rx(
                r"(?i)^\s*(?:please[,\s]+)?(?:keep going|continue|carry on|go on|(?:do not|don'?t|never) stop)(?:\s+even)?\s+(?:if|when|on|after)(?:\s+(?:one|a task|any task|one of them|any of them|a step|any|anything|something|it))?\s+(?:fails?|failed|errors?|failures?|goes wrong|is refused|gets refused|refusals?)[\s.!]*$",
            ),
        }
    })
}

/// Split text on Unicode line boundaries matching Python's `str.splitlines()`.
fn python_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        let is_break = matches!(
            ch,
            '\n' | '\r'
                | '\u{000B}'
                | '\u{000C}'
                | '\u{001C}'
                | '\u{001D}'
                | '\u{001E}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            lines.push(&text[start..idx]);
            if ch == '\r'
                && let Some(&(_, '\n')) = chars.peek()
            {
                chars.next();
                start = idx + 2;
            } else {
                start = idx + ch.len_utf8();
            }
        }
    }

    if start < text.len() {
        lines.push(&text[start..]);
    }

    lines
}

/// Classified ending state of a task within a list, derived from a run status string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOutcome {
    /// Task finished (`"done"`).
    Done,
    /// User dismissed or finished the task before it started (`"skipped"`).
    Skipped,
    /// Task paused by asking the user a question (`"asked"`).
    Asked,
    /// Task was stopped by the user or a declined confirmation (`"stopped"`).
    Stopped,
    /// Any other terminal status (`error`, `unverified`, `timeout`, `max_turns`, `refused`, ...).
    Failed,
}

impl TaskOutcome {
    /// Map a raw runner status string into a [`TaskOutcome`].
    pub fn from_status(status: &str) -> Self {
        match status {
            OUTCOME_OK => Self::Done,
            OUTCOME_SKIPPED => Self::Skipped,
            OUTCOME_ASKED => Self::Asked,
            OUTCOME_STOPPED => Self::Stopped,
            _ => Self::Failed,
        }
    }

    /// Return the canonical status string matching `freefall/tasks/queue.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Done => OUTCOME_OK,
            Self::Skipped => OUTCOME_SKIPPED,
            Self::Asked => OUTCOME_ASKED,
            Self::Stopped => OUTCOME_STOPPED,
            Self::Failed => OUTCOME_FAILED,
        }
    }

    /// Whether this outcome counts as successful or intentionally skipped.
    pub const fn is_ok_or_skipped(self) -> bool {
        matches!(self, Self::Done | Self::Skipped)
    }
}

impl fmt::Display for TaskOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for TaskOutcome {
    fn from(status: &str) -> Self {
        Self::from_status(status)
    }
}

/// Return the canonical outcome string (`"done"`, `"skipped"`, `"asked"`, `"stopped"`, or
/// `"failed"`) for a raw run status.
pub fn outcome(status: &str) -> &'static str {
    TaskOutcome::from_status(status).as_str()
}

/// Return `true` if `line` is a standalone list heading such as `"Do these:"` or `"To-dos:"`.
pub fn is_heading(line: &str) -> bool {
    patterns().heading.is_match(line)
}

/// Return `true` if `line` is a standalone keep-going switch such as `"keep going if one fails"`.
pub fn is_keep_going(line: &str) -> bool {
    patterns().keep_going.is_match(line)
}

/// Extract the trimmed task text from a numbered or bulleted list item line.
pub fn parse_item(line: &str) -> Option<&str> {
    let item_re = &patterns().item;
    let mut caps = item_re.create_captures();
    item_re.captures(line, &mut caps);
    caps.get_group_by_name("text")
        .map(|span| &line[span.range()])
}

/// A parsed list of sequential tasks and whether execution continues after a failure.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TaskList {
    /// Ordered task texts to execute one after another.
    pub items: Vec<String>,
    /// Continue past a failed or refused task when `true`.
    pub keep_going: bool,
}

impl TaskList {
    /// Construct a new [`TaskList`].
    pub fn new(items: Vec<String>, keep_going: bool) -> Self {
        Self { items, keep_going }
    }

    /// Number of tasks in the list.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the list contains no tasks.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Split a multi-line request into a [`TaskList`], or return `None` when `text` is a single task.
///
/// Requires between `2` and [`MAX_ITEMS`] numbered or bulleted items, allowing only an optional
/// standalone list heading on the first non-blank line and standalone keep-going lines.
pub fn split(text: &str) -> Option<TaskList> {
    let pats = patterns();
    let mut items = Vec::new();
    let mut keep_going = false;

    let lines: Vec<&str> = python_splitlines(text)
        .into_iter()
        .filter(|ln| !ln.trim().is_empty())
        .collect();

    for (i, line) in lines.iter().enumerate() {
        if let Some(item_text) = parse_item(line) {
            items.push(item_text.to_owned());
        } else if pats.keep_going.is_match(line) {
            keep_going = true;
        } else if i == 0 && pats.heading.is_match(line) {
            continue;
        } else {
            return None;
        }
    }

    if items.len() < 2 || items.len() > MAX_ITEMS {
        return None;
    }

    Some(TaskList { items, keep_going })
}

/// Normalize CLI `--text` arguments (one per task or a single multi-line list) into a [`TaskList`].
///
/// A standalone keep-going entry sets `keep_going = true` when at least two actual tasks remain.
pub fn from_texts<I, S>(texts: I) -> TaskList
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let non_empty: Vec<String> = texts
        .into_iter()
        .map(|s| s.as_ref().to_owned())
        .filter(|s| !s.trim().is_empty())
        .collect();

    if non_empty.len() == 1 {
        let single = &non_empty[0];
        return split(single)
            .unwrap_or_else(|| TaskList::new(vec![single.trim().to_owned()], false));
    }

    let pats = patterns();
    let mut keep = false;
    let mut items = Vec::with_capacity(non_empty.len());
    for entry in non_empty {
        if pats.keep_going.is_match(&entry) {
            keep = true;
        } else {
            items.push(entry.trim().to_owned());
        }
    }

    let keep_going = keep && items.len() > 1;
    TaskList::new(items, keep_going)
}

/// Execution record returned by [`run_list`], [`run_list_async`], or [`TaskQueue::run_all`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ListResult {
    /// `(task_text, outcome)` pairs for tasks that ran (or were skipped) in order.
    pub ran: Vec<(String, TaskOutcome)>,
    /// Tasks that never started because execution stopped early.
    pub not_run: Vec<String>,
    /// Reason execution ended early (`""` when every task ran).
    pub why: String,
}

impl ListResult {
    /// `true` when every task ran (nothing in `not_run`) and each outcome was `Done` or `Skipped`.
    pub fn ok(&self) -> bool {
        self.not_run.is_empty() && self.ran.iter().all(|(_, o)| o.is_ok_or_skipped())
    }

    /// Count of tasks whose outcome is [`TaskOutcome::Done`].
    pub fn done_count(&self) -> usize {
        self.ran
            .iter()
            .filter(|(_, o)| *o == TaskOutcome::Done)
            .count()
    }
}

/// Run each task in `tasks` sequentially via `run_one(index, text)`.
///
/// Ends early on a stop (`stopped()` or [`TaskOutcome::Stopped`]), a question for the user
/// ([`TaskOutcome::Asked`] unless `answers(i + 1)` is `true`), or a failure when
/// `tasks.keep_going` is `false`.
pub fn run_list<F, S, A>(
    tasks: &TaskList,
    mut run_one: F,
    mut stopped: S,
    mut answers: A,
) -> ListResult
where
    F: FnMut(usize, &str) -> String,
    S: FnMut() -> bool,
    A: FnMut(usize) -> bool,
{
    let mut out = ListResult::default();
    for (i, text) in tasks.items.iter().enumerate() {
        if stopped() {
            out.not_run = tasks.items[i..].to_vec();
            out.why = OUTCOME_STOPPED.to_owned();
            break;
        }
        let result = TaskOutcome::from_status(&run_one(i, text));
        out.ran.push((text.clone(), result));
        let rest = &tasks.items[i + 1..];
        if rest.is_empty() {
            break;
        }
        if result == TaskOutcome::Stopped || stopped() {
            out.not_run = rest.to_vec();
            out.why = OUTCOME_STOPPED.to_owned();
            break;
        }
        if result == TaskOutcome::Asked && !answers(i + 1) {
            out.not_run = rest.to_vec();
            out.why = format!("task {} asked you a question", i + 1);
            break;
        }
        if result == TaskOutcome::Failed && !tasks.keep_going {
            out.not_run = rest.to_vec();
            out.why = format!("task {} did not finish", i + 1);
            break;
        }
    }
    out
}

/// Asynchronous counterpart to [`run_list`], matching `freefall.tasks.queue.run_list`.
pub async fn run_list_async<F, Fut, S, A>(
    tasks: &TaskList,
    mut run_one: F,
    mut stopped: S,
    mut answers: A,
) -> ListResult
where
    F: FnMut(usize, &str) -> Fut,
    Fut: Future<Output = String>,
    S: FnMut() -> bool,
    A: FnMut(usize) -> bool,
{
    let mut out = ListResult::default();
    for (i, text) in tasks.items.iter().enumerate() {
        if stopped() {
            out.not_run = tasks.items[i..].to_vec();
            out.why = OUTCOME_STOPPED.to_owned();
            break;
        }
        let result = TaskOutcome::from_status(&run_one(i, text).await);
        out.ran.push((text.clone(), result));
        let rest = &tasks.items[i + 1..];
        if rest.is_empty() {
            break;
        }
        if result == TaskOutcome::Stopped || stopped() {
            out.not_run = rest.to_vec();
            out.why = OUTCOME_STOPPED.to_owned();
            break;
        }
        if result == TaskOutcome::Asked && !answers(i + 1) {
            out.not_run = rest.to_vec();
            out.why = format!("task {} asked you a question", i + 1);
            break;
        }
        if result == TaskOutcome::Failed && !tasks.keep_going {
            out.not_run = rest.to_vec();
            out.why = format!("task {} did not finish", i + 1);
            break;
        }
    }
    out
}

/// Format a single plain-text summary line for the end of a task list run.
pub fn report(result: &ListResult, total: usize) -> String {
    let done = result.done_count();
    let mut head = format!("task list: {done} of {total} done");

    let dismissed: Vec<&str> = result
        .ran
        .iter()
        .filter(|(_, o)| *o == TaskOutcome::Skipped)
        .map(|(t, _)| t.as_str())
        .collect();
    if !dismissed.is_empty() {
        head.push_str(&format!("; dismissed: {}", dismissed.join("; ")));
    }

    if result.not_run.is_empty() {
        let failed: Vec<&str> = result
            .ran
            .iter()
            .filter(|(_, o)| !o.is_ok_or_skipped())
            .map(|(t, _)| t.as_str())
            .collect();
        if !failed.is_empty() {
            head.push_str(&format!("; not finished: {}", failed.join("; ")));
        }
        return head;
    }

    let rest = result.not_run.join("; ");
    if result.why == OUTCOME_STOPPED {
        return format!("{head}; stopped, not started: {rest}");
    }

    let hint = if result.why.ends_with("question") {
        ""
    } else {
        " (add \"keep going if one fails\" to the list to go on)"
    };
    format!(
        "{head}; {}, so these did not start: {rest}. Run them again when ready{hint}",
        result.why
    )
}

/// Scheduling priority for queued desktop tasks.
///
/// Higher variants preempt lower ones while preserving FIFO order within each level.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TaskPriority {
    /// Background or deferred work.
    Low = 0,
    /// Standard sequential task list item.
    #[default]
    Normal = 1,
    /// Urgent task inserted ahead of normal items.
    High = 2,
    /// User-typed request submitted while a task runs; answers a pending question.
    Answer = 3,
    /// Immediate preemption (e.g. emergency interrupt).
    Interrupt = 4,
}

/// A task waiting inside a [`TaskQueue`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedTask {
    /// Monotonic identifier assigned by the owning [`TaskQueue`].
    pub id: u64,
    /// Task instruction text.
    pub text: String,
    /// Scheduling priority.
    pub priority: TaskPriority,
    /// Whether this item represents a user-typed answer to the preceding task's question.
    pub is_answer: bool,
    /// Whether the user dismissed/finished this task before it started.
    pub dismissed: bool,
}

/// Interruptible desktop task queue with stable priority preemption.
///
/// Models Freefall's list execution rules interactively:
/// - FIFO execution within each [`TaskPriority`] tier, with higher tiers preempting lower ones.
/// - [`Self::enqueue_answer`] inserts a user-typed follow-up ahead of remaining normal/high tasks
///   so an [`TaskOutcome::Asked`] result hands off to the answer instead of halting the queue.
/// - [`Self::dismiss`] marks a pending item to emit [`TaskOutcome::Skipped`] without executing.
/// - [`Self::stop`] halts the queue immediately, even when `keep_going` is enabled.
#[derive(Debug, Clone, Default)]
pub struct TaskQueue {
    items: VecDeque<QueuedTask>,
    keep_going: bool,
    stopped: bool,
    stop_reason: Option<String>,
    next_id: u64,
}

impl TaskQueue {
    /// Create an empty [`TaskQueue`].
    pub fn new(keep_going: bool) -> Self {
        Self {
            items: VecDeque::new(),
            keep_going,
            stopped: false,
            stop_reason: None,
            next_id: 1,
        }
    }

    /// Build a [`TaskQueue`] from a parsed [`TaskList`] at [`TaskPriority::Normal`].
    pub fn from_task_list(list: &TaskList) -> Self {
        let mut queue = Self::new(list.keep_going);
        for item in &list.items {
            queue.enqueue(item.clone(), TaskPriority::Normal);
        }
        queue
    }

    /// Build a [`TaskQueue`] directly from CLI `--text` arguments.
    pub fn from_texts<I, S>(texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::from_task_list(&from_texts(texts))
    }

    /// Whether execution continues after a [`TaskOutcome::Failed`] result.
    pub fn keep_going(&self) -> bool {
        self.keep_going
    }

    /// Set whether execution continues after a [`TaskOutcome::Failed`] result.
    pub fn set_keep_going(&mut self, keep_going: bool) {
        self.keep_going = keep_going;
    }

    /// Whether the queue has been stopped.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Optional reason supplied when the queue was stopped.
    pub fn stop_reason(&self) -> Option<&str> {
        self.stop_reason.as_deref()
    }

    /// Number of pending tasks remaining in the queue.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether no pending tasks remain in the queue.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Inspect pending tasks in scheduling order.
    pub fn pending(&self) -> &VecDeque<QueuedTask> {
        &self.items
    }

    /// Insert a task in priority order, preserving FIFO order within the same priority.
    pub fn enqueue(&mut self, text: impl Into<String>, priority: TaskPriority) -> u64 {
        self.insert_task(text.into(), priority, priority == TaskPriority::Answer)
    }

    /// Enqueue a user-typed request that answers a question from the currently running task.
    pub fn enqueue_answer(&mut self, text: impl Into<String>) -> u64 {
        self.insert_task(text.into(), TaskPriority::Answer, true)
    }

    fn insert_task(&mut self, text: String, priority: TaskPriority, is_answer: bool) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let task = QueuedTask {
            id,
            text,
            priority,
            is_answer,
            dismissed: false,
        };
        let pos = self
            .items
            .iter()
            .position(|existing| existing.priority < priority)
            .unwrap_or(self.items.len());
        self.items.insert(pos, task);
        id
    }

    /// Mark a pending task as dismissed so it yields [`TaskOutcome::Skipped`] instead of running.
    ///
    /// Returns `true` if a matching pending task was found.
    pub fn dismiss(&mut self, id: u64) -> bool {
        if let Some(task) = self.items.iter_mut().find(|t| t.id == id) {
            task.dismissed = true;
            return true;
        }
        false
    }

    /// Stop the queue immediately (e.g. Esc twice or declined confirmation).
    pub fn stop(&mut self) {
        self.stop_with_reason(OUTCOME_STOPPED);
    }

    /// Stop the queue immediately with a custom reason string.
    pub fn stop_with_reason(&mut self, reason: impl Into<String>) {
        self.stopped = true;
        self.stop_reason = Some(reason.into());
    }

    /// Clear a prior stop flag so remaining queued work can resume explicitly.
    pub fn clear_stop(&mut self) {
        self.stopped = false;
        self.stop_reason = None;
    }

    /// Remove and return the highest-priority pending task, or `None` if stopped or empty.
    pub fn pop_next(&mut self) -> Option<QueuedTask> {
        if self.stopped {
            return None;
        }
        self.items.pop_front()
    }

    /// Drain all pending task texts in scheduled order.
    pub fn drain_remaining(&mut self) -> Vec<String> {
        self.items.drain(..).map(|t| t.text).collect()
    }

    /// Snapshot pending non-dismissed tasks as a [`TaskList`].
    pub fn to_task_list(&self) -> TaskList {
        let items = self
            .items
            .iter()
            .filter(|t| !t.dismissed)
            .map(|t| t.text.clone())
            .collect();
        TaskList::new(items, self.keep_going)
    }

    /// Execute queued tasks in priority order until complete or preempted.
    ///
    /// `run_one` receives `&mut Self` alongside the popped [`QueuedTask`] so callers may enqueue
    /// user-typed answers (`enqueue_answer`), insert higher-priority work, dismiss pending tasks,
    /// or call `stop()` during execution without borrowing conflicts.
    pub fn run_all<F>(&mut self, mut run_one: F) -> ListResult
    where
        F: FnMut(&mut Self, &QueuedTask) -> String,
    {
        let mut out = ListResult::default();
        let mut index = 0usize;

        while !self.items.is_empty() {
            if self.stopped {
                out.not_run = self.drain_remaining();
                out.why = self
                    .stop_reason
                    .clone()
                    .unwrap_or_else(|| OUTCOME_STOPPED.to_owned());
                break;
            }

            let Some(task) = self.items.pop_front() else {
                break;
            };
            index += 1;

            let result = if task.dismissed {
                TaskOutcome::Skipped
            } else {
                TaskOutcome::from_status(&run_one(self, &task))
            };
            out.ran.push((task.text, result));

            if self.items.is_empty() {
                break;
            }

            if result == TaskOutcome::Stopped || self.stopped {
                out.not_run = self.drain_remaining();
                out.why = self
                    .stop_reason
                    .clone()
                    .unwrap_or_else(|| OUTCOME_STOPPED.to_owned());
                break;
            }

            let next_is_answer = self.items.front().is_some_and(|next| next.is_answer);
            if result == TaskOutcome::Asked && !next_is_answer {
                out.not_run = self.drain_remaining();
                out.why = format!("task {index} asked you a question");
                break;
            }

            if result == TaskOutcome::Failed && !self.keep_going {
                out.not_run = self.drain_remaining();
                out.why = format!("task {index} did not finish");
                break;
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn noop_waker() -> Waker {
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        // SAFETY: vtable functions are no-ops and never dereference the null data pointer.
        unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
    }

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut pinned = std::pin::pin!(fut);
        match Pin::as_mut(&mut pinned).poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("test future unexpectedly returned Pending"),
        }
    }

    #[test]
    fn split_numbered_and_bulleted_lists() {
        let numbered = "1. open Notes and make a note \"milk\"\n2. open Safari at example.com\n";
        assert_eq!(
            split(numbered),
            Some(TaskList::new(
                vec![
                    "open Notes and make a note \"milk\"".into(),
                    "open Safari at example.com".into(),
                ],
                false,
            ))
        );

        let bullets = "- first task\n* second task\n• third task\n";
        assert_eq!(
            split(bullets),
            Some(TaskList::new(
                vec![
                    "first task".into(),
                    "second task".into(),
                    "third task".into()
                ],
                false,
            ))
        );

        let parens = "1) alpha\n12) beta";
        assert_eq!(
            split(parens),
            Some(TaskList::new(vec!["alpha".into(), "beta".into()], false))
        );
    }

    #[test]
    fn split_accepts_heading_and_keep_going_variants() {
        let text = "Please, my to-dos one after another:\n\
                    1. check mail\n\
                    2. open calendar\n\
                    Please don't stop even if one gets refused!";
        assert_eq!(
            split(text),
            Some(TaskList::new(
                vec!["check mail".into(), "open calendar".into()],
                true,
            ))
        );

        let mid_keep = "Do these:\r\n1. one\r\nkeep going if one fails\r\n2. two\r\n";
        assert_eq!(
            split(mid_keep),
            Some(TaskList::new(vec!["one".into(), "two".into()], true))
        );

        assert!(is_heading("Tasks:"));
        assert!(is_heading("Run the following tasks in order:"));
        assert!(is_heading("To do list for me:"));
        assert!(!is_heading("Steps:"));
        assert!(!is_heading("In order:"));
        assert!(!is_heading("Make a note with:"));

        assert!(is_keep_going("keep going if one fails"));
        assert!(is_keep_going("continue even when a task errors."));
        assert!(is_keep_going("never stop after failures!"));
        assert!(is_keep_going("do not stop on refusals"));
        assert!(!is_keep_going("continue fixing the errors"));
    }

    #[test]
    fn split_rejects_non_lists_and_out_of_range_counts() {
        assert_eq!(split(""), None);
        assert_eq!(split("1. only one"), None);
        assert_eq!(split("Steps:\n1. first\n2. second"), None);
        assert_eq!(split("1. first\nDo these:\n2. second"), None);
        assert_eq!(
            split("1. first\n2. second\ncontinue fixing the errors"),
            None
        );
        assert_eq!(split("100. too many digits\n2. second"), None);
        assert_eq!(split("1. \n2. second"), None);
        assert_eq!(split("1. only one\nkeep going if one fails"), None);

        let exactly_max = (1..=MAX_ITEMS)
            .map(|i| format!("{i}. task {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(split(&exactly_max).map(|l| l.len()), Some(MAX_ITEMS));

        let too_many = (1..=MAX_ITEMS + 1)
            .map(|i| format!("{i}. task {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(split(&too_many), None);
    }

    #[test]
    fn from_texts_handles_single_multiple_blank_and_keep_going() {
        assert_eq!(from_texts(["", "   "]), TaskList::new(vec![], false));

        assert_eq!(
            from_texts(["1. alpha\n2. beta\nkeep going if one fails"]),
            TaskList::new(vec!["alpha".into(), "beta".into()], true)
        );

        assert_eq!(
            from_texts(["  single task  "]),
            TaskList::new(vec!["single task".into()], false)
        );

        assert_eq!(
            from_texts(["one", "keep going if one fails"]),
            TaskList::new(vec!["one".into()], false)
        );

        assert_eq!(
            from_texts([" one ", "", "two", "keep going if one fails\n"]),
            TaskList::new(vec!["one".into(), "two".into()], true)
        );

        assert_eq!(
            from_texts(["keep going if one fails", "never stop on errors"]),
            TaskList::new(vec![], false)
        );
    }

    #[test]
    fn outcome_classification_and_display() {
        assert_eq!(outcome("done"), OUTCOME_OK);
        assert_eq!(outcome("skipped"), OUTCOME_SKIPPED);
        assert_eq!(outcome("asked"), OUTCOME_ASKED);
        assert_eq!(outcome("stopped"), OUTCOME_STOPPED);
        for other in ["error", "unverified", "timeout", "max_turns", "refused", ""] {
            assert_eq!(outcome(other), OUTCOME_FAILED);
            assert_eq!(TaskOutcome::from(other), TaskOutcome::Failed);
        }
        assert!(TaskOutcome::Done.is_ok_or_skipped());
        assert!(TaskOutcome::Skipped.is_ok_or_skipped());
        assert!(!TaskOutcome::Asked.is_ok_or_skipped());
        assert_eq!(TaskOutcome::Stopped.to_string(), "stopped");
    }

    #[test]
    fn run_list_stops_on_failure_unless_keep_going() {
        let list = TaskList::new(vec!["a".into(), "b".into(), "c".into()], false);
        let res = run_list(
            &list,
            |i, _| if i == 1 { "error" } else { "done" }.to_owned(),
            || false,
            |_| false,
        );
        assert!(!res.ok());
        assert_eq!(
            res.ran,
            vec![
                ("a".into(), TaskOutcome::Done),
                ("b".into(), TaskOutcome::Failed),
            ]
        );
        assert_eq!(res.not_run, vec!["c".to_owned()]);
        assert_eq!(res.why, "task 2 did not finish");
        assert_eq!(
            report(&res, 3),
            "task list: 1 of 3 done; task 2 did not finish, so these did not start: c. \
             Run them again when ready (add \"keep going if one fails\" to the list to go on)"
        );

        let keep_list = TaskList::new(list.items.clone(), true);
        let res_keep = run_list(
            &keep_list,
            |i, _| if i == 1 { "refused" } else { "done" }.to_owned(),
            || false,
            |_| false,
        );
        assert!(!res_keep.ok());
        assert!(res_keep.not_run.is_empty());
        assert_eq!(res_keep.why, "");
        assert_eq!(
            report(&res_keep, 3),
            "task list: 2 of 3 done; not finished: b"
        );
    }

    #[test]
    fn run_list_handles_stop_even_with_keep_going() {
        let list = TaskList::new(vec!["a".into(), "b".into(), "c".into()], true);
        let stopped_flag = Cell::new(false);
        let res = run_list(
            &list,
            |i, _| {
                if i == 0 {
                    stopped_flag.set(true);
                }
                "done".to_owned()
            },
            || stopped_flag.get(),
            |_| false,
        );
        assert!(!res.ok());
        assert_eq!(res.ran, vec![("a".into(), TaskOutcome::Done)]);
        assert_eq!(res.not_run, vec!["b".to_owned(), "c".to_owned()]);
        assert_eq!(res.why, "stopped");
        assert_eq!(
            report(&res, 3),
            "task list: 1 of 3 done; stopped, not started: b; c"
        );

        let res_before_start = run_list(&list, |_, _| "done".to_owned(), || true, |_| false);
        assert!(res_before_start.ran.is_empty());
        assert_eq!(res_before_start.not_run, list.items);
        assert_eq!(res_before_start.why, "stopped");

        let res_stopped_status = run_list(
            &list,
            |i, _| if i == 0 { "stopped" } else { "done" }.to_owned(),
            || false,
            |_| false,
        );
        assert_eq!(
            res_stopped_status.not_run,
            vec!["b".to_owned(), "c".to_owned()]
        );
        assert_eq!(res_stopped_status.why, "stopped");
    }

    #[test]
    fn run_list_stops_on_question_unless_next_is_answer() {
        let list = TaskList::new(
            vec!["send email".into(), "answer".into(), "next".into()],
            false,
        );
        let res_halt = run_list(
            &list,
            |i, _| if i == 0 { "asked" } else { "done" }.to_owned(),
            || false,
            |_| false,
        );
        assert_eq!(res_halt.why, "task 1 asked you a question");
        assert_eq!(
            res_halt.not_run,
            vec!["answer".to_owned(), "next".to_owned()]
        );
        assert_eq!(
            report(&res_halt, 3),
            "task list: 0 of 3 done; task 1 asked you a question, so these did not start: \
             answer; next. Run them again when ready"
        );

        let res_answered = run_list(
            &list,
            |i, _| if i == 0 { "asked" } else { "done" }.to_owned(),
            || false,
            |idx| idx == 1,
        );
        assert!(res_answered.not_run.is_empty());
        assert_eq!(res_answered.why, "");
        assert_eq!(
            report(&res_answered, 3),
            "task list: 2 of 3 done; not finished: send email"
        );
    }

    #[test]
    fn run_list_async_matches_sync_and_reports_dismissed() {
        let list = TaskList::new(vec!["a".into(), "b".into(), "c".into()], false);
        let res = block_on_ready(run_list_async(
            &list,
            |i, _| async move { if i == 1 { "skipped" } else { "done" }.to_owned() },
            || false,
            |_| false,
        ));
        assert!(res.ok());
        assert_eq!(report(&res, 3), "task list: 2 of 3 done; dismissed: b");

        // Last task failing leaves not_run empty and why blank.
        let res_last = block_on_ready(run_list_async(
            &list,
            |i, _| async move { if i == 2 { "timeout" } else { "done" }.to_owned() },
            || false,
            |_| false,
        ));
        assert!(res_last.not_run.is_empty());
        assert_eq!(res_last.why, "");
        assert_eq!(
            report(&res_last, 3),
            "task list: 2 of 3 done; not finished: c"
        );
    }

    #[test]
    fn task_queue_priority_preemption_answer_and_dismiss() {
        let mut queue = TaskQueue::new(false);
        let id_low = queue.enqueue("low", TaskPriority::Low);
        let id_norm1 = queue.enqueue("norm-1", TaskPriority::Normal);
        let id_norm2 = queue.enqueue("norm-2", TaskPriority::Normal);
        let id_high = queue.enqueue("high", TaskPriority::High);
        let id_int = queue.enqueue("interrupt", TaskPriority::Interrupt);
        assert!(queue.dismiss(id_low));
        assert!(!queue.dismiss(999_999));

        let order: Vec<u64> = queue.pending().iter().map(|t| t.id).collect();
        assert_eq!(order, vec![id_int, id_high, id_norm1, id_norm2, id_low]);

        let res = queue.run_all(|q, task| {
            if task.text == "norm-1" {
                q.enqueue_answer("yes, send it");
                "asked".to_owned()
            } else {
                "done".to_owned()
            }
        });

        assert_eq!(
            res.ran,
            vec![
                ("interrupt".into(), TaskOutcome::Done),
                ("high".into(), TaskOutcome::Done),
                ("norm-1".into(), TaskOutcome::Asked),
                ("yes, send it".into(), TaskOutcome::Done),
                ("norm-2".into(), TaskOutcome::Done),
                ("low".into(), TaskOutcome::Skipped),
            ]
        );
        assert!(res.not_run.is_empty());
        assert_eq!(
            report(&res, 6),
            "task list: 4 of 6 done; dismissed: low; not finished: norm-1"
        );
    }

    #[test]
    fn task_queue_stop_and_resume_behavior() {
        let mut queue =
            TaskQueue::from_texts(["first", "second", "third", "keep going if one fails"]);
        assert!(queue.keep_going());
        queue.stop_with_reason("stopped");
        assert!(queue.is_stopped());
        assert_eq!(queue.stop_reason(), Some("stopped"));
        assert!(queue.pop_next().is_none());

        queue.clear_stop();
        assert!(!queue.is_stopped());
        let res = queue.run_all(|q, task| {
            if task.text == "first" {
                q.stop();
            }
            "done".to_owned()
        });
        assert_eq!(res.ran, vec![("first".into(), TaskOutcome::Done)]);
        assert_eq!(res.not_run, vec!["second".to_owned(), "third".to_owned()]);
        assert_eq!(res.why, "stopped");
    }

    #[test]
    fn python_splitlines_unicode_breaks() {
        let text = "1. one\r\n2. two\r3. three\u{2028}4. four";
        assert_eq!(
            split(text),
            Some(TaskList::new(
                vec!["one".into(), "two".into(), "three".into(), "four".into()],
                false,
            ))
        );
    }
}
