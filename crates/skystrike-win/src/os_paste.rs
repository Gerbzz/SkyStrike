//! OpenSky clipboard-safe fast Unicode paste with automatic clipboard restore.
//!
//! Clean-room Rust port of OpenSky's `app/paste.js` transactional paste protocol
//! paired with a native Win32 clipboard and `SendInput` backend:
//! 1. Snapshot every target clipboard place within a strict per-read deadline;
//!    fail closed before writing anything if any format fails, hangs, or is
//!    unreadable.
//! 2. Write the paste payload alongside a unique per-paste ownership mark
//!    (`application/x-opensky-paste`) so even an identical copy by the user or
//!    another app can be distinguished from our temporary paste entry.
//! 3. Run optional pre-send checks, re-verify clipboard ownership and abort
//!    state immediately before sending the paste shortcut (`Ctrl+V` /
//!    `Shift+Insert`), and enqueue `SKYSTRIKE_EXTRA_INFO`-tagged `SendInput`.
//! 4. Wait for the target application to consume the paste, then restore each
//!    place ONLY if it still carries our exact ownership mark (leaving any newer
//!    copy untouched, and clearing places that began empty).

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::future::Future;
use std::hash::BuildHasher;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use thiserror::Error;
use tracing::{debug, warn};

use crate::WinError;
use crate::hooks::SafetyHookState;

/// Electron OS-clipboard wrapper prefix used by OpenSky on desktop portals.
pub const ELECTRON_OSCLIPBOARD_PREFIX: &str = "electron application/osclipboard;format=\"";

/// Raw format name of the temporary OpenSky ownership mark.
pub const MARK_FORMAT_NAME: &str = "application/x-opensky-paste";

/// Electron-wrapped OpenSky ownership mark format (`paste.js`'s `MARK`).
pub const MARK: &str = "electron application/osclipboard;format=\"application/x-opensky-paste\"";

/// Standard plain-text MIME format key used by the generic clipboard model.
pub const TEXT_PLAIN_FORMAT: &str = "text/plain";

/// Default per-read clipboard deadline (`1,000 ms`, matching `paste.js`'s `LIMIT`).
pub const DEFAULT_CLIPBOARD_TIMEOUT_MS: u64 = 1_000;

/// Default per-read clipboard deadline as a [`Duration`].
pub const DEFAULT_CLIPBOARD_TIMEOUT: Duration = Duration::from_millis(DEFAULT_CLIPBOARD_TIMEOUT_MS);

/// Default pre-send settle delay (`60 ms`, matching OpenSky's `beforeSend` pause).
pub const DEFAULT_BEFORE_SEND_DELAY: Duration = Duration::from_millis(60);

/// Default post-send settle delay (`250 ms`) before restoring the user's clipboard.
pub const DEFAULT_POST_SEND_SETTLE: Duration = Duration::from_millis(250);

/// X11/Wayland/Electron bookkeeping format names stripped during clipboard save.
pub const BOOKKEEPING_FORMAT_NAMES: [&str; 4] =
    ["TARGETS", "TIMESTAMP", "MULTIPLE", "SAVE_TARGETS"];

/// Formats an OS clipboard format name in Electron's `osclipboard` notation.
pub fn raw_osclipboard_format(name: &str) -> String {
    format!("{ELECTRON_OSCLIPBOARD_PREFIX}{name}\"")
}

/// Returns `true` if `format_type` is desktop clipboard bookkeeping metadata
/// rather than user-copied content.
pub fn is_bookkeeping_format(format_type: &str) -> bool {
    format_type
        .strip_prefix(ELECTRON_OSCLIPBOARD_PREFIX)
        .and_then(|rest| rest.strip_suffix('"'))
        .is_some_and(|name| BOOKKEEPING_FORMAT_NAMES.contains(&name))
}

/// Boxed `Send` future alias used to avoid extra macro-crate dependencies.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Serializable map of non-bookkeeping format names to raw payload bytes.
pub type ClipboardRecord = BTreeMap<String, Vec<u8>>;

/// Errors returned by transactional clipboard save, ownership verification, send, or restore.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PasteError {
    #[error("Clipboard timed out")]
    TimedOut,
    #[error("Clipboard contents are unreadable")]
    Unreadable,
    #[error(
        "Couldn't save your clipboard, so nothing was pasted. Copy something else and try again."
    )]
    SaveFailed(String),
    #[error("Clipboard changed. Nothing was pasted.")]
    ClipboardChanged,
    #[error("Couldn't put your clipboard back.")]
    RestoreFailed,
    #[error("aborted: {0}")]
    Aborted(String),
    #[error("paste send failed: {0}")]
    SendFailed(String),
    #[error("Windows clipboard operation failed: {0}")]
    Win32(String),
}

impl From<PasteError> for WinError {
    fn from(err: PasteError) -> Self {
        match err {
            PasteError::Aborted(reason) => WinError::Aborted(reason),
            other => WinError::Os(other.to_string()),
        }
    }
}

/// Cooperative cancellation signal checked across every read, write, pre-send, and send boundary.
#[derive(Clone, Default)]
pub struct PasteAbort {
    checker: Option<Arc<dyn Fn() -> Option<String> + Send + Sync>>,
}

impl std::fmt::Debug for PasteAbort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PasteAbort")
            .field("active_hook", &self.checker.is_some())
            .finish()
    }
}

impl PasteAbort {
    /// Creates a non-cancellable abort handle.
    pub fn none() -> Self {
        Self { checker: None }
    }

    /// Creates an abort handle backed by an [`AtomicBool`].
    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            checker: Some(Arc::new(move || {
                flag.load(Ordering::SeqCst)
                    .then(|| "paste aborted by signal".to_string())
            })),
        }
    }

    /// Creates an abort handle wired to SkyStrike's [`SafetyHookState`] and turn generation.
    pub fn from_safety(safety: Arc<SafetyHookState>, turn_gen: u64) -> Self {
        Self {
            checker: Some(Arc::new(move || {
                if safety.is_aborted() || safety.turn_cancel_gen() != turn_gen {
                    Some(safety.abort_message().to_string())
                } else if safety.is_user_takeover() {
                    Some("aborted by physical user takeover".to_string())
                } else {
                    None
                }
            })),
        }
    }

    /// Creates an abort handle from a custom predicate returning `Some(reason)` when aborted.
    pub fn from_fn(f: impl Fn() -> Option<String> + Send + Sync + 'static) -> Self {
        Self {
            checker: Some(Arc::new(f)),
        }
    }

    /// Returns `true` if cancellation has been triggered.
    pub fn is_aborted(&self) -> bool {
        self.checker.as_ref().is_some_and(|f| f().is_some())
    }

    /// Fails with [`PasteError::Aborted`] if cancellation has been triggered.
    pub fn check(&self) -> Result<(), PasteError> {
        if let Some(reason) = self.checker.as_ref().and_then(|f| f()) {
            return Err(PasteError::Aborted(reason));
        }
        Ok(())
    }
}

type BlobReaderFn = Arc<dyn Fn() -> BoxFuture<'static, Result<Vec<u8>, PasteError>> + Send + Sync>;

#[derive(Clone)]
enum BlobBacking {
    Bytes(Vec<u8>),
    Reader {
        size_hint: Option<usize>,
        read: BlobReaderFn,
    },
}

/// Asynchronous clipboard format payload supporting both eager bytes and deferred/fallible reads.
#[derive(Clone)]
pub struct ClipboardBlob {
    backing: BlobBacking,
}

impl std::fmt::Debug for ClipboardBlob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.backing {
            BlobBacking::Bytes(b) => f
                .debug_struct("ClipboardBlob::Bytes")
                .field("len", &b.len())
                .finish(),
            BlobBacking::Reader { size_hint, .. } => f
                .debug_struct("ClipboardBlob::Reader")
                .field("size_hint", size_hint)
                .finish(),
        }
    }
}

impl ClipboardBlob {
    /// Creates a blob backed by raw bytes.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            backing: BlobBacking::Bytes(bytes.into()),
        }
    }

    /// Creates a blob backed by UTF-8 text bytes.
    pub fn from_text(text: impl Into<String>) -> Self {
        Self::from_bytes(text.into().into_bytes())
    }

    /// Creates a blob backed by an asynchronous reader (used to model lazy or slow formats).
    pub fn with_reader(
        size_hint: Option<usize>,
        reader: impl Fn() -> BoxFuture<'static, Result<Vec<u8>, PasteError>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            backing: BlobBacking::Reader {
                size_hint,
                read: Arc::new(reader),
            },
        }
    }

    /// Returns a known byte length hint if available without executing a deferred reader.
    pub fn len_hint(&self) -> Option<usize> {
        match &self.backing {
            BlobBacking::Bytes(b) => Some(b.len()),
            BlobBacking::Reader { size_hint, .. } => *size_hint,
        }
    }

    /// Reads the raw bytes of this clipboard format payload.
    pub fn bytes(&self) -> BoxFuture<'_, Result<Vec<u8>, PasteError>> {
        match &self.backing {
            BlobBacking::Bytes(b) => {
                let bytes = b.clone();
                Box::pin(async move { Ok(bytes) })
            }
            BlobBacking::Reader { read, .. } => (read)(),
        }
    }

    /// Reads the payload and decodes it as UTF-8 text.
    pub fn text(&self) -> BoxFuture<'_, Result<String, PasteError>> {
        Box::pin(async move {
            let raw = self.bytes().await?;
            String::from_utf8(raw).map_err(|_| PasteError::Unreadable)
        })
    }
}

/// Read-only view of a single clipboard item returned by [`ClipboardPlace::read`].
pub trait ClipboardItemHandle: Send + Sync {
    /// Lists all format keys currently exposed on this clipboard item.
    fn types(&self) -> &[String];

    /// Fetches the payload for `format_type`.
    fn get_type(&self, format_type: &str) -> BoxFuture<'_, Result<ClipboardBlob, PasteError>>;
}

/// Concrete [`ClipboardItemHandle`] backed by an ordered map of format names to [`ClipboardBlob`]s.
#[derive(Debug, Clone)]
pub struct StaticClipboardItem {
    types: Vec<String>,
    entries: BTreeMap<String, ClipboardBlob>,
}

impl StaticClipboardItem {
    /// Constructs a clipboard item from a map of format names to blobs.
    pub fn new(entries: BTreeMap<String, ClipboardBlob>) -> Self {
        let types = entries.keys().cloned().collect();
        Self { types, entries }
    }

    /// Constructs a clipboard item from raw byte records.
    pub fn from_record(record: &ClipboardRecord) -> Self {
        let entries = record
            .iter()
            .map(|(k, v)| (k.clone(), ClipboardBlob::from_bytes(v.clone())))
            .collect();
        Self::new(entries)
    }
}

impl ClipboardItemHandle for StaticClipboardItem {
    fn types(&self) -> &[String] {
        &self.types
    }

    fn get_type(&self, format_type: &str) -> BoxFuture<'_, Result<ClipboardBlob, PasteError>> {
        let found = self.entries.get(format_type).cloned();
        Box::pin(async move { found.ok_or(PasteError::Unreadable) })
    }
}

/// Abstraction over a clipboard selection (e.g. Win32 clipboard, primary selection, or mock).
pub trait ClipboardPlace: Send + Sync {
    /// Reads all items currently present in this clipboard place.
    fn read(&self) -> BoxFuture<'_, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>>;

    /// Replaces the clipboard contents with `items`.
    fn write(&self, items: Vec<ClipboardRecord>) -> BoxFuture<'_, Result<(), PasteError>>;

    /// Empties the clipboard place.
    fn clear(&self) -> BoxFuture<'_, Result<(), PasteError>>;

    /// Optional lock-free ownership precheck (e.g. Win32 `GetClipboardSequenceNumber`).
    ///
    /// Returning `Some(false)` short-circuits [`owns_clipboard`] without opening the clipboard.
    /// Returning `None` falls back to reading [`MARK`] inside [`read`].
    fn fast_owns(&self, _token: &str) -> Option<bool> {
        None
    }
}

/// Monotonic clock abstraction enabling deterministic deadline tests without real sleeps.
pub trait PasteClock: Send + Sync {
    fn now(&self) -> Instant;
}

/// Standard monotonic clock backed by [`Instant::now`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemPasteClock;

impl PasteClock for SystemPasteClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// Enforces `limit` on an asynchronous clipboard read using both a Tokio timeout
/// and a post-completion elapsed-time check (`paste.js`'s `prompt(read, limit)`).
pub async fn prompt_with_timeout<T, F>(limit: Duration, op: F) -> Result<T, PasteError>
where
    F: Future<Output = Result<T, PasteError>>,
{
    prompt_with_clock(limit, &SystemPasteClock, || op).await
}

async fn prompt_with_clock<T, F, Op>(
    limit: Duration,
    clock: &dyn PasteClock,
    op: Op,
) -> Result<T, PasteError>
where
    Op: FnOnce() -> F,
    F: Future<Output = Result<T, PasteError>>,
{
    if limit.is_zero() {
        return Err(PasteError::TimedOut);
    }
    let started = clock.now();
    let fut = op();
    let elapsed_before_poll = clock.now().saturating_duration_since(started);
    if elapsed_before_poll > limit {
        return Err(PasteError::TimedOut);
    }
    let remaining = limit.saturating_sub(elapsed_before_poll);
    let value = tokio::time::timeout(remaining, fut)
        .await
        .map_err(|_| PasteError::TimedOut)??;
    if clock.now().saturating_duration_since(started) > limit {
        return Err(PasteError::TimedOut);
    }
    Ok(value)
}

/// Generates a fresh RFC 4122 UUIDv4 ownership token in pure Rust without external crates.
pub fn generate_paste_token() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let hi = RandomState::new().hash_one((nanos, seq, pid, 0x9E37_79B9_7F4A_7C15_u64));
    let lo = RandomState::new().hash_one((seq.wrapping_mul(0xBF58_476D_1CE4_E5B9), nanos, pid));
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_le_bytes());
    bytes[8..].copy_from_slice(&lo.to_le_bytes());
    // Set UUID version 4 (bits 48..51 = 0100) and RFC 4122 variant (bits 64..65 = 10).
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

/// Saves every format of `place` within `limit`, stripping desktop bookkeeping formats.
///
/// Returns an empty vector only if nothing was copied. Returns [`PasteError::Unreadable`]
/// or [`PasteError::TimedOut`] if any format cannot be read or resolves to zero bytes.
pub async fn save_clipboard(
    place: &dyn ClipboardPlace,
    limit: Duration,
) -> Result<Vec<ClipboardRecord>, PasteError> {
    save_with_clock(place, limit, &SystemPasteClock).await
}

async fn save_with_clock(
    place: &dyn ClipboardPlace,
    limit: Duration,
    clock: &dyn PasteClock,
) -> Result<Vec<ClipboardRecord>, PasteError> {
    let items = prompt_with_clock(limit, clock, || place.read()).await?;
    let mut records = Vec::with_capacity(items.len());
    for item in items {
        let raw_types = item.types();
        let types: Vec<&str> = raw_types
            .iter()
            .map(String::as_str)
            .filter(|t| !is_bookkeeping_format(t))
            .collect();
        if types.is_empty() {
            if !raw_types.is_empty() {
                return Err(PasteError::Unreadable);
            }
            continue;
        }
        let mut record = ClipboardRecord::new();
        let mut total_size = 0usize;
        for format_type in types {
            let blob = prompt_with_clock(limit, clock, || item.get_type(format_type)).await?;
            let data = prompt_with_clock(limit, clock, || blob.bytes()).await?;
            total_size = total_size.saturating_add(data.len());
            record.insert(format_type.to_string(), data);
        }
        if total_size == 0 {
            return Err(PasteError::Unreadable);
        }
        records.push(record);
    }
    Ok(records)
}

/// Checks whether `place` still holds our temporary paste entry identified by `token`.
///
/// A newer copy—even of the exact same text—lacks [`MARK`] with `token` and returns `Ok(false)`.
pub async fn owns_clipboard(
    place: &dyn ClipboardPlace,
    token: &str,
    limit: Duration,
) -> Result<bool, PasteError> {
    owns_with_clock(place, token, limit, &SystemPasteClock).await
}

async fn owns_with_clock(
    place: &dyn ClipboardPlace,
    token: &str,
    limit: Duration,
    clock: &dyn PasteClock,
) -> Result<bool, PasteError> {
    if let Some(false) = place.fast_owns(token) {
        return Ok(false);
    }
    let items = prompt_with_clock(limit, clock, || place.read()).await?;
    let Some(marked) = items.into_iter().find(|item| {
        item.types()
            .iter()
            .any(|t| t == MARK || t == MARK_FORMAT_NAME)
    }) else {
        return Ok(false);
    };
    let mark_key = if marked.types().iter().any(|t| t == MARK) {
        MARK
    } else {
        MARK_FORMAT_NAME
    };
    let blob = prompt_with_clock(limit, clock, || marked.get_type(mark_key)).await?;
    let mark_text = prompt_with_clock(limit, clock, || blob.text()).await?;
    Ok(mark_text == token)
}

/// Asynchronous callback type for `before_send` and `send` hooks in [`PasteOptions`].
pub type PasteCallback<'a> =
    Box<dyn FnMut() -> BoxFuture<'static, Result<(), PasteError>> + Send + 'a>;

/// Configuration for [`paste`], mirroring `opensky/app/paste.js`'s options object.
pub struct PasteOptions<'a> {
    /// Target clipboard places to save, stage, verify, and restore.
    pub places: &'a [Arc<dyn ClipboardPlace>],
    /// Optional asynchronous hook executed after writing the clipboard and before ownership check.
    pub before_send: Option<PasteCallback<'a>>,
    /// Asynchronous hook that triggers the paste keystroke and waits for consumption.
    pub send: PasteCallback<'a>,
    /// Cooperative cancellation handle checked across every boundary.
    pub abort: PasteAbort,
    /// Per-read deadline for save and ownership verification (defaults to `1,000 ms`).
    pub limit: Duration,
}

impl<'a> PasteOptions<'a> {
    /// Constructs [`PasteOptions`] with default `1,000 ms` timeout and no abort/before-send hooks.
    pub fn new(
        places: &'a [Arc<dyn ClipboardPlace>],
        send: impl FnMut() -> BoxFuture<'static, Result<(), PasteError>> + Send + 'a,
    ) -> Self {
        Self {
            places,
            before_send: None,
            send: Box::new(send),
            abort: PasteAbort::none(),
            limit: DEFAULT_CLIPBOARD_TIMEOUT,
        }
    }

    /// Sets the `before_send` callback.
    pub fn with_before_send(
        mut self,
        f: impl FnMut() -> BoxFuture<'static, Result<(), PasteError>> + Send + 'a,
    ) -> Self {
        self.before_send = Some(Box::new(f));
        self
    }

    /// Sets the cooperative abort signal.
    pub fn with_abort(mut self, abort: PasteAbort) -> Self {
        self.abort = abort;
        self
    }

    /// Sets the per-read timeout limit.
    pub fn with_limit(mut self, limit: Duration) -> Self {
        self.limit = limit;
        self
    }
}

/// Summary receipt returned after a transactional clipboard paste completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PasteReceipt {
    /// Unique ownership token generated for this paste transaction.
    pub token: String,
    /// Number of clipboard places saved and processed.
    pub places_count: usize,
    /// Whether at least one place had non-empty prior contents restored.
    pub had_saved_contents: bool,
    /// Total elapsed wall-clock time for the paste transaction.
    pub elapsed: Duration,
}

/// Pastes `text` through every place in `options.places` without losing prior contents.
///
/// Mirrors `opensky/app/paste.js` verbatim:
/// - Writes nothing unless every place is successfully saved within `options.limit`.
/// - Marks every staged paste with [`MARK`] = fresh UUIDv4 `token`.
/// - Verifies ownership across all places right before invoking `options.send`.
/// - Restores only places that still hold our exact `token` (clearing places that started empty).
/// - Preserves any primary `try`-block error (such as [`PasteError::Aborted`]) while still
///   running clipboard recovery; reports [`PasteError::RestoreFailed`] if restore fails after
///   an otherwise successful send.
pub async fn paste(text: &str, options: PasteOptions<'_>) -> Result<PasteReceipt, PasteError> {
    paste_with_clock(text, options, &SystemPasteClock).await
}

async fn paste_with_clock(
    text: &str,
    mut options: PasteOptions<'_>,
    clock: &dyn PasteClock,
) -> Result<PasteReceipt, PasteError> {
    let started = clock.now();
    options.abort.check()?;

    let mut saved: Vec<Vec<ClipboardRecord>> = Vec::with_capacity(options.places.len());
    for place in options.places {
        match save_with_clock(place.as_ref(), options.limit, clock).await {
            Ok(records) => {
                saved.push(records);
                options.abort.check()?;
            }
            Err(err) => {
                options.abort.check()?;
                return Err(PasteError::SaveFailed(err.to_string()));
            }
        }
    }

    let had_saved_contents = saved.iter().any(|records| !records.is_empty());
    let token = generate_paste_token();
    let mut staged = ClipboardRecord::new();
    staged.insert(TEXT_PLAIN_FORMAT.to_string(), text.as_bytes().to_vec());
    staged.insert(MARK.to_string(), token.as_bytes().to_vec());

    let op_result: Result<(), PasteError> = async {
        for place in options.places {
            options.abort.check()?;
            place.write(vec![staged.clone()]).await?;
        }
        options.abort.check()?;
        if let Some(before_send) = options.before_send.as_mut() {
            (before_send)().await?;
        }
        options.abort.check()?;

        let mut all_held = true;
        for place in options.places {
            let owned = owns_with_clock(place.as_ref(), &token, options.limit, clock)
                .await
                .unwrap_or(false);
            all_held &= owned;
        }
        options.abort.check()?;
        if !all_held {
            return Err(PasteError::ClipboardChanged);
        }
        (options.send)().await
    }
    .await;

    let mut restored = true;
    for (place, saved_records) in options.places.iter().zip(saved) {
        match owns_with_clock(place.as_ref(), &token, options.limit, clock).await {
            Ok(true) => {
                let res = if saved_records.is_empty() {
                    place.clear().await
                } else {
                    place.write(saved_records).await
                };
                if res.is_err() {
                    restored = false;
                }
            }
            Ok(false) => {}
            Err(_) => {
                restored = false;
            }
        }
    }

    op_result?;
    if !restored {
        return Err(PasteError::RestoreFailed);
    }

    Ok(PasteReceipt {
        token,
        places_count: options.places.len(),
        had_saved_contents,
        elapsed: clock.now().saturating_duration_since(started),
    })
}

/// Encodes UTF-8 `text` as NUL-terminated UTF-16LE bytes suitable for Windows `CF_UNICODETEXT`.
pub fn encode_cf_unicodetext(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity((text.len() + 1) * 2);
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Decodes raw `CF_UNICODETEXT` UTF-16LE bytes (stopping at the first NUL terminator).
pub fn decode_cf_unicodetext(bytes: &[u8]) -> Result<String, PasteError> {
    if bytes.len() % 2 != 0 {
        return Err(PasteError::Unreadable);
    }
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        let unit = u16::from_le_bytes([chunk[0], chunk[1]]);
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    String::from_utf16(&units).map_err(|_| PasteError::Unreadable)
}

/// Keyboard shortcut emitted to trigger paste inside the active Windows target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PasteShortcut {
    /// Standard `Ctrl+V` (`VK_CONTROL` + `VK_V`).
    #[default]
    CtrlV,
    /// Legacy/terminal `Shift+Insert` (`VK_SHIFT` + `VK_INSERT`).
    ShiftInsert,
    /// Terminal `Ctrl+Shift+V` (`VK_CONTROL` + `VK_SHIFT` + `VK_V`).
    CtrlShiftV,
}

impl PasteShortcut {
    /// Returns the ordered virtual-key chord for this paste shortcut.
    pub fn virtual_keys(self) -> &'static [u16] {
        match self {
            Self::CtrlV => &[0x11, 0x56],            // VK_CONTROL, VK_V
            Self::ShiftInsert => &[0x10, 0x2D],      // VK_SHIFT, VK_INSERT
            Self::CtrlShiftV => &[0x11, 0x10, 0x56], // VK_CONTROL, VK_SHIFT, VK_V
        }
    }
}

/// Configuration for [`paste_unicode_win32`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Win32PasteConfig {
    /// Paste shortcut chord to synthesize after staging the clipboard.
    pub shortcut: PasteShortcut,
    /// Optional Win32 owner window handle (`HWND`) for `OpenClipboard`.
    pub owner_hwnd: Option<isize>,
    /// Per-read/lock clipboard deadline (defaults to `1,000 ms`).
    pub clipboard_timeout: Duration,
    /// Pre-send delay after writing clipboard and before verifying ownership (`60 ms`).
    pub before_send_delay: Duration,
    /// Post-send settle delay allowing the target app to process `WM_PASTE` (`250 ms`).
    pub post_send_settle: Duration,
}

impl Default for Win32PasteConfig {
    fn default() -> Self {
        Self {
            shortcut: PasteShortcut::CtrlV,
            owner_hwnd: None,
            clipboard_timeout: DEFAULT_CLIPBOARD_TIMEOUT,
            before_send_delay: DEFAULT_BEFORE_SEND_DELAY,
            post_send_settle: DEFAULT_POST_SEND_SETTLE,
        }
    }
}

/// Native Windows clipboard & `SendInput` backend.
#[cfg(windows)]
mod win32 {
    use super::*;
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows::Win32::Foundation::{GetLastError, GlobalFree, HGLOBAL, HWND};
    use windows::Win32::System::Memory::{
        GMEM_MOVEABLE, GMEM_ZEROINIT, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
        KEYEVENTF_KEYUP, VIRTUAL_KEY, VK_INSERT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, HWND_MESSAGE, WINDOW_EX_STYLE, WINDOW_STYLE,
    };
    use windows::core::PCWSTR;

    use crate::hooks::{SKYSTRIKE_EXTRA_INFO, send_inputs};

    const CF_BITMAP: u32 = 2;
    const CF_METAFILEPICT: u32 = 3;
    const CF_DIB: u32 = 8;
    const CF_PALETTE: u32 = 9;
    const CF_UNICODETEXT: u32 = 13;
    const CF_ENHMETAFILE: u32 = 14;
    const CF_DIBV5: u32 = 17;
    const REGISTERED_FORMAT_MIN: u32 = 0xC000;

    const WIN32_STD_PREFIX: &str = "win32:std:";
    const WIN32_REG_PREFIX: &str = "win32:reg:";

    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(hWndNewOwner: *mut c_void) -> i32;
        fn CloseClipboard() -> i32;
        fn EmptyClipboard() -> i32;
        fn EnumClipboardFormats(format: u32) -> u32;
        fn GetClipboardData(uFormat: u32) -> *mut c_void;
        fn SetClipboardData(uFormat: u32, hMem: *mut c_void) -> *mut c_void;
        fn GetClipboardFormatNameW(format: u32, lpszFormatName: *mut u16, cchMaxCount: i32) -> i32;
        fn RegisterClipboardFormatW(lpszFormat: *const u16) -> u32;
        fn GetClipboardSequenceNumber() -> u32;
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(s.len() + 1);
        out.extend(s.encode_utf16());
        out.push(0);
        out
    }

    fn mark_format_id() -> Result<u32, PasteError> {
        static MARK_ID: OnceLock<u32> = OnceLock::new();
        if let Some(&id) = MARK_ID.get() {
            return Ok(id);
        }
        let id = register_format(MARK_FORMAT_NAME)?;
        let _ = MARK_ID.set(id);
        Ok(id)
    }

    fn register_format(name: &str) -> Result<u32, PasteError> {
        let wide = to_wide_nul(name);
        let id = unsafe { RegisterClipboardFormatW(wide.as_ptr()) };
        if id == 0 {
            let err = unsafe { GetLastError().0 };
            return Err(PasteError::Win32(format!(
                "RegisterClipboardFormatW({name}) failed ({err})"
            )));
        }
        Ok(id)
    }

    fn format_name(id: u32) -> Result<String, PasteError> {
        let mut buf = [0u16; 256];
        let len = unsafe { GetClipboardFormatNameW(id, buf.as_mut_ptr(), buf.len() as i32) };
        if len <= 0 {
            let err = unsafe { GetLastError().0 };
            return Err(PasteError::Win32(format!(
                "GetClipboardFormatNameW({id}) failed ({err})"
            )));
        }
        Ok(String::from_utf16_lossy(&buf[..len as usize]))
    }

    pub(super) fn encode_win32_key(id: u32, mark_id: u32) -> Result<String, PasteError> {
        if id == mark_id {
            return Ok(MARK.to_string());
        }
        if id < REGISTERED_FORMAT_MIN {
            Ok(format!("{WIN32_STD_PREFIX}{id}"))
        } else {
            Ok(format!("{WIN32_REG_PREFIX}{}", format_name(id)?))
        }
    }

    pub(super) fn decode_win32_key(key: &str, mark_id: u32) -> Result<Option<u32>, PasteError> {
        if key == MARK || key == MARK_FORMAT_NAME {
            return Ok(Some(mark_id));
        }
        if key == TEXT_PLAIN_FORMAT {
            return Ok(Some(CF_UNICODETEXT));
        }
        if let Some(rest) = key.strip_prefix(WIN32_STD_PREFIX) {
            let id = rest
                .parse::<u32>()
                .map_err(|_| PasteError::Win32(format!("invalid Win32 format key '{key}'")))?;
            return Ok(Some(id));
        }
        if let Some(name) = key.strip_prefix(WIN32_REG_PREFIX) {
            return Ok(Some(register_format(name)?));
        }
        Ok(Some(register_format(key)?))
    }

    fn is_non_hglobal_gdi_format(fmt: u32) -> bool {
        matches!(
            fmt,
            CF_BITMAP | CF_METAFILEPICT | CF_PALETTE | CF_ENHMETAFILE
        )
    }

    struct OwnerWindowGuard {
        hwnd: HWND,
        owned: bool,
    }

    impl OwnerWindowGuard {
        fn acquire(explicit: Option<isize>) -> Result<Self, PasteError> {
            if let Some(raw) = explicit.filter(|&h| h != 0) {
                return Ok(Self {
                    hwnd: HWND(raw as *mut c_void),
                    owned: false,
                });
            }
            static CLASS_NAME: OnceLock<Vec<u16>> = OnceLock::new();
            static WINDOW_NAME: OnceLock<Vec<u16>> = OnceLock::new();
            let class_name = CLASS_NAME.get_or_init(|| to_wide_nul("STATIC"));
            let window_name = WINDOW_NAME.get_or_init(|| to_wide_nul("SkyStrikeClipboardOwner"));
            let hwnd = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(window_name.as_ptr()),
                    WINDOW_STYLE(0),
                    0,
                    0,
                    0,
                    0,
                    Some(HWND_MESSAGE),
                    None,
                    None,
                    None,
                )
            }
            .map_err(|e| PasteError::Win32(format!("CreateWindowExW(HWND_MESSAGE) failed: {e}")))?;
            Ok(Self { hwnd, owned: true })
        }
    }

    impl Drop for OwnerWindowGuard {
        fn drop(&mut self) {
            if self.owned {
                let _ = unsafe { DestroyWindow(self.hwnd) };
            }
        }
    }

    struct ClipboardLockGuard;

    impl ClipboardLockGuard {
        fn open(owner: HWND, timeout: Duration) -> Result<Self, PasteError> {
            let deadline = Instant::now() + timeout;
            loop {
                if unsafe { OpenClipboard(owner.0) } != 0 {
                    return Ok(Self);
                }
                if Instant::now() >= deadline {
                    return Err(PasteError::TimedOut);
                }
                std::thread::sleep(Duration::from_millis(2).min(deadline - Instant::now()));
            }
        }
    }

    impl Drop for ClipboardLockGuard {
        fn drop(&mut self) {
            let _ = unsafe { CloseClipboard() };
        }
    }

    fn alloc_hglobal_bytes(bytes: &[u8]) -> Result<HGLOBAL, PasteError> {
        let alloc_len = bytes.len().max(1);
        let hglobal = unsafe { GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, alloc_len) }
            .map_err(|e| PasteError::Win32(format!("GlobalAlloc({alloc_len}) failed: {e}")))?;
        let ptr = unsafe { GlobalLock(hglobal) };
        if ptr.is_null() {
            let _ = unsafe { GlobalFree(Some(hglobal)) };
            return Err(PasteError::Win32("GlobalLock returned null".into()));
        }
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            }
        }
        let _ = unsafe { GlobalUnlock(hglobal) };
        Ok(hglobal)
    }

    fn read_hglobal_bytes(handle: *mut c_void) -> Result<Vec<u8>, PasteError> {
        if handle.is_null() {
            return Err(PasteError::Unreadable);
        }
        let hglobal = HGLOBAL(handle);
        let size = unsafe { GlobalSize(hglobal) };
        if size == 0 {
            return Err(PasteError::Unreadable);
        }
        let ptr = unsafe { GlobalLock(hglobal) };
        if ptr.is_null() {
            return Err(PasteError::Unreadable);
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) }.to_vec();
        let _ = unsafe { GlobalUnlock(hglobal) };
        Ok(bytes)
    }

    fn read_win32_clipboard_sync(
        owner_hwnd: Option<isize>,
        timeout: Duration,
    ) -> Result<Vec<ClipboardRecord>, PasteError> {
        let mark_id = mark_format_id()?;
        let owner = OwnerWindowGuard::acquire(owner_hwnd)?;
        let _lock = ClipboardLockGuard::open(owner.hwnd, timeout)?;

        let mut formats = Vec::new();
        let mut fmt = 0u32;
        loop {
            fmt = unsafe { EnumClipboardFormats(fmt) };
            if fmt == 0 {
                let err = unsafe { GetLastError().0 };
                if err != 0 {
                    return Err(PasteError::Win32(format!(
                        "EnumClipboardFormats failed ({err})"
                    )));
                }
                break;
            }
            formats.push(fmt);
        }

        if formats.is_empty() {
            return Ok(Vec::new());
        }

        let has_dib = formats.iter().any(|&f| f == CF_DIB || f == CF_DIBV5);
        let mut record = ClipboardRecord::new();

        for id in formats {
            if is_non_hglobal_gdi_format(id) {
                // Windows auto-synthesizes CF_BITMAP from CF_DIB / CF_DIBV5; fail closed otherwise.
                if id == CF_BITMAP && has_dib {
                    continue;
                }
                return Err(PasteError::Unreadable);
            }
            let key = encode_win32_key(id, mark_id)?;
            let raw_handle = unsafe { GetClipboardData(id) };
            let mut bytes = read_hglobal_bytes(raw_handle)?;
            if id == mark_id
                && let Some(nul_pos) = bytes.iter().position(|&b| b == 0)
            {
                bytes.truncate(nul_pos);
            }
            record.insert(key, bytes);
        }

        if record.is_empty() {
            return Err(PasteError::Unreadable);
        }
        Ok(vec![record])
    }

    fn write_win32_clipboard_sync(
        owner_hwnd: Option<isize>,
        timeout: Duration,
        items: Vec<ClipboardRecord>,
    ) -> Result<u32, PasteError> {
        let mark_id = mark_format_id()?;
        let owner = OwnerWindowGuard::acquire(owner_hwnd)?;
        let _lock = ClipboardLockGuard::open(owner.hwnd, timeout)?;

        if unsafe { EmptyClipboard() } == 0 {
            let err = unsafe { GetLastError().0 };
            return Err(PasteError::Win32(format!("EmptyClipboard failed ({err})")));
        }

        for record in items {
            for (key, value) in record {
                let Some(fmt_id) = decode_win32_key(&key, mark_id)? else {
                    continue;
                };
                let payload: Vec<u8> = if key == TEXT_PLAIN_FORMAT && fmt_id == CF_UNICODETEXT {
                    let s = std::str::from_utf8(&value).map_err(|_| PasteError::Unreadable)?;
                    encode_cf_unicodetext(s)
                } else if fmt_id == mark_id {
                    let mut buf = value;
                    buf.push(0);
                    buf
                } else {
                    value
                };
                let hglobal = alloc_hglobal_bytes(&payload)?;
                let res = unsafe { SetClipboardData(fmt_id, hglobal.0) };
                if res.is_null() {
                    let err = unsafe { GetLastError().0 };
                    let _ = unsafe { GlobalFree(Some(hglobal)) };
                    return Err(PasteError::Win32(format!(
                        "SetClipboardData({fmt_id}) failed ({err})"
                    )));
                }
            }
        }

        Ok(unsafe { GetClipboardSequenceNumber() })
    }

    fn clear_win32_clipboard_sync(
        owner_hwnd: Option<isize>,
        timeout: Duration,
    ) -> Result<(), PasteError> {
        let owner = OwnerWindowGuard::acquire(owner_hwnd)?;
        let _lock = ClipboardLockGuard::open(owner.hwnd, timeout)?;
        if unsafe { EmptyClipboard() } == 0 {
            let err = unsafe { GetLastError().0 };
            return Err(PasteError::Win32(format!("EmptyClipboard failed ({err})")));
        }
        Ok(())
    }

    /// Native Win32 [`ClipboardPlace`] backed by `user32` clipboard APIs and `GetClipboardSequenceNumber`.
    #[derive(Debug, Default)]
    pub struct Win32ClipboardPlace {
        owner_hwnd: Option<isize>,
        timeout: Duration,
        last_paste_seq: Mutex<Option<u32>>,
    }

    impl Win32ClipboardPlace {
        /// Creates a new Win32 clipboard place.
        pub fn new(owner_hwnd: Option<isize>, timeout: Duration) -> Self {
            Self {
                owner_hwnd,
                timeout,
                last_paste_seq: Mutex::new(None),
            }
        }

        async fn run_blocking<T: Send + 'static>(
            &self,
            task: impl FnOnce() -> Result<T, PasteError> + Send + 'static,
        ) -> Result<T, PasteError> {
            let (tx, rx) = tokio::sync::oneshot::channel();
            std::thread::Builder::new()
                .name("skystrike-clipboard".into())
                .spawn(move || {
                    let _ = tx.send(task());
                })
                .map_err(|e| PasteError::Win32(format!("clipboard worker spawn failed: {e}")))?;
            // Wait slightly past `self.timeout` so `prompt_with_timeout` surfaces `TimedOut` cleanly.
            rx.await
                .map_err(|_| PasteError::Win32("clipboard worker exited unexpectedly".into()))?
        }
    }

    impl ClipboardPlace for Win32ClipboardPlace {
        fn read(&self) -> BoxFuture<'_, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>> {
            let owner_hwnd = self.owner_hwnd;
            let timeout = self.timeout;
            Box::pin(async move {
                let records = self
                    .run_blocking(move || read_win32_clipboard_sync(owner_hwnd, timeout))
                    .await?;
                Ok(records
                    .into_iter()
                    .map(|rec| -> Box<dyn ClipboardItemHandle> {
                        let entries = rec
                            .into_iter()
                            .map(|(k, v)| (k, ClipboardBlob::from_bytes(v)))
                            .collect();
                        Box::new(StaticClipboardItem::new(entries))
                    })
                    .collect())
            })
        }

        fn write(&self, items: Vec<ClipboardRecord>) -> BoxFuture<'_, Result<(), PasteError>> {
            let owner_hwnd = self.owner_hwnd;
            let timeout = self.timeout;
            let is_staged_paste = items.iter().any(|rec| rec.contains_key(MARK));
            Box::pin(async move {
                let seq = self
                    .run_blocking(move || write_win32_clipboard_sync(owner_hwnd, timeout, items))
                    .await?;
                if let Ok(mut guard) = self.last_paste_seq.lock() {
                    *guard = is_staged_paste.then_some(seq);
                }
                Ok(())
            })
        }

        fn clear(&self) -> BoxFuture<'_, Result<(), PasteError>> {
            let owner_hwnd = self.owner_hwnd;
            let timeout = self.timeout;
            Box::pin(async move {
                self.run_blocking(move || clear_win32_clipboard_sync(owner_hwnd, timeout))
                    .await?;
                if let Ok(mut guard) = self.last_paste_seq.lock() {
                    *guard = None;
                }
                Ok(())
            })
        }

        fn fast_owns(&self, _token: &str) -> Option<bool> {
            let expected = self.last_paste_seq.lock().ok().and_then(|g| *g)?;
            let actual = unsafe { GetClipboardSequenceNumber() };
            if actual != expected {
                Some(false)
            } else {
                None
            }
        }
    }

    fn keyboard_input(vk: u16, keyup: bool) -> INPUT {
        let mut flags = KEYBD_EVENT_FLAGS(0);
        if vk == VK_INSERT.0 {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        if keyup {
            flags |= KEYEVENTF_KEYUP;
        }
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    dwFlags: flags,
                    dwExtraInfo: SKYSTRIKE_EXTRA_INFO,
                    ..Default::default()
                },
            },
        }
    }

    /// Builds the ordered key-down and reverse key-up `SendInput` sequence for `shortcut`.
    pub fn build_shortcut_inputs(shortcut: PasteShortcut) -> Vec<INPUT> {
        let vks = shortcut.virtual_keys();
        vks.iter()
            .map(|&vk| keyboard_input(vk, false))
            .chain(vks.iter().rev().map(|&vk| keyboard_input(vk, true)))
            .collect()
    }

    /// Dispatches `shortcut` through `send` and rolls back any held keys in reverse order
    /// if `SendInput` only partially inserts the chord.
    pub fn send_paste_shortcut_with(
        shortcut: PasteShortcut,
        mut send: impl FnMut(&[INPUT]) -> usize,
    ) -> Result<(), PasteError> {
        let inputs = build_shortcut_inputs(shortcut);
        if inputs.is_empty() {
            return Err(PasteError::SendFailed("empty shortcut sequence".into()));
        }
        let sent = send(&inputs);
        if sent == inputs.len() {
            return Ok(());
        }
        let mut held = Vec::new();
        for event in inputs.iter().take(sent) {
            // SAFETY: every event constructed by `build_shortcut_inputs` is `INPUT_KEYBOARD`.
            let ki = unsafe { event.Anonymous.ki };
            if ki.dwFlags.contains(KEYEVENTF_KEYUP) {
                held.pop();
            } else {
                let mut release = *event;
                // SAFETY: every event constructed by `build_shortcut_inputs` is `INPUT_KEYBOARD`.
                unsafe {
                    release.Anonymous.ki.dwFlags |= KEYEVENTF_KEYUP;
                }
                held.push(release);
            }
        }
        let mut emergency_failed = false;
        for release in held.iter().rev() {
            let one = std::slice::from_ref(release);
            if send(one) != 1 && send(one) != 1 {
                emergency_failed = true;
            }
        }
        let suffix = if emergency_failed {
            "; emergency key release also blocked"
        } else {
            ""
        };
        Err(PasteError::SendFailed(format!(
            "SendInput inserted {sent}/{} events{suffix}",
            inputs.len()
        )))
    }

    /// Dispatches a `SKYSTRIKE_EXTRA_INFO`-tagged paste shortcut via Win32 `SendInput`.
    pub fn send_paste_shortcut(shortcut: PasteShortcut) -> Result<(), PasteError> {
        send_paste_shortcut_with(shortcut, send_inputs)
    }
}

#[cfg(windows)]
pub use win32::{
    Win32ClipboardPlace, build_shortcut_inputs, send_paste_shortcut, send_paste_shortcut_with,
};

async fn sleep_checking_abort(duration: Duration, abort: &PasteAbort) -> Result<(), PasteError> {
    if duration.is_zero() {
        return abort.check();
    }
    let deadline = tokio::time::Instant::now() + duration;
    let step = Duration::from_millis(15);
    loop {
        abort.check()?;
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Ok(());
        }
        tokio::time::sleep((deadline - now).min(step)).await;
    }
}

/// Performs a full clipboard-safe fast Unicode paste on Windows using [`Win32ClipboardPlace`]
/// and `SKYSTRIKE_EXTRA_INFO`-tagged `SendInput`, then restores the prior clipboard contents.
pub async fn paste_unicode_win32(
    text: &str,
    config: Win32PasteConfig,
    abort: PasteAbort,
) -> Result<PasteReceipt, PasteError> {
    #[cfg(windows)]
    {
        let place: Arc<dyn ClipboardPlace> = Arc::new(Win32ClipboardPlace::new(
            config.owner_hwnd,
            config.clipboard_timeout,
        ));
        let places = [place];
        let before_abort = abort.clone();
        let before_delay = config.before_send_delay;
        let send_abort = abort.clone();
        let post_settle = config.post_send_settle;
        let shortcut = config.shortcut;

        debug!(
            target: "skystrike_win::os_paste",
            len = text.len(),
            ?shortcut,
            "staging Win32 clipboard-safe Unicode paste"
        );

        let options = PasteOptions::new(&places, move || {
            let send_abort = send_abort.clone();
            Box::pin(async move {
                send_abort.check()?;
                send_paste_shortcut(shortcut)?;
                sleep_checking_abort(post_settle, &send_abort).await
            })
        })
        .with_before_send(move || {
            let before_abort = before_abort.clone();
            Box::pin(async move { sleep_checking_abort(before_delay, &before_abort).await })
        })
        .with_abort(abort)
        .with_limit(config.clipboard_timeout);

        let receipt = paste(text, options).await;
        if let Err(ref err) = receipt {
            warn!(target: "skystrike_win::os_paste", error = %err, "Win32 paste failed");
        }
        receipt
    }
    #[cfg(not(windows))]
    {
        let _ = (text, config, abort);
        Err(PasteError::Win32(
            "Win32 clipboard paste requires Windows".into(),
        ))
    }
}

/// In-memory mock [`ClipboardPlace`] matching OpenSky's `paste.test.js` test harness.
#[derive(Clone, Default)]
pub struct MemoryClipboardPlace {
    inner: Arc<Mutex<MemoryClipboardInner>>,
}

type ClipboardReadOverride = Arc<
    dyn Fn() -> BoxFuture<'static, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>>
        + Send
        + Sync,
>;

#[derive(Default)]
struct MemoryClipboardInner {
    items: Vec<BTreeMap<String, ClipboardBlob>>,
    log: Vec<String>,
    read_override: Option<ClipboardReadOverride>,
    write_fail: Option<PasteError>,
    clear_fail: Option<PasteError>,
}

impl std::fmt::Debug for MemoryClipboardPlace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryClipboardPlace").finish()
    }
}

impl MemoryClipboardPlace {
    /// Creates an empty in-memory clipboard place.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates an in-memory clipboard place pre-populated with a single item.
    pub fn with_text_map(entries: BTreeMap<String, String>) -> Self {
        let blobs: BTreeMap<String, ClipboardBlob> = entries
            .into_iter()
            .map(|(k, v)| (k, ClipboardBlob::from_text(v)))
            .collect();
        Self::with_blobs(blobs)
    }

    /// Creates an in-memory clipboard place pre-populated with format blobs.
    pub fn with_blobs(entries: BTreeMap<String, ClipboardBlob>) -> Self {
        let inner = MemoryClipboardInner {
            items: if entries.is_empty() {
                Vec::new()
            } else {
                vec![entries]
            },
            ..Default::default()
        };
        Self {
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    /// Simulates an external copy onto this clipboard place (does not append to `log`).
    pub fn copy_text_map(&self, entries: BTreeMap<String, String>) {
        let blobs: BTreeMap<String, ClipboardBlob> = entries
            .into_iter()
            .map(|(k, v)| (k, ClipboardBlob::from_text(v)))
            .collect();
        let mut guard = self.inner.lock().unwrap();
        guard.items = if blobs.is_empty() {
            Vec::new()
        } else {
            vec![blobs]
        };
    }

    /// Returns the ordered operation log (`"write"`, `"clear"`).
    pub fn log(&self) -> Vec<String> {
        self.inner.lock().unwrap().log.clone()
    }

    /// Overrides `read()` behavior (for simulating hung/failing/aborting reads in tests).
    pub fn set_read_override(
        &self,
        f: impl Fn() -> BoxFuture<'static, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>>
        + Send
        + Sync
        + 'static,
    ) {
        self.inner.lock().unwrap().read_override = Some(Arc::new(f));
    }

    /// Configures subsequent `write()` calls to fail with `err`.
    pub fn fail_writes_with(&self, err: PasteError) {
        self.inner.lock().unwrap().write_fail = Some(err);
    }

    /// Configures subsequent `clear()` calls to fail with `err`.
    pub fn fail_clears_with(&self, err: PasteError) {
        self.inner.lock().unwrap().clear_fail = Some(err);
    }

    /// Resolves all current items as UTF-8 text maps for test assertions.
    pub async fn contents_text(&self) -> BTreeMap<String, String> {
        let snapshot = self.inner.lock().unwrap().items.clone();
        let mut out = BTreeMap::new();
        for item in snapshot {
            for (k, blob) in item {
                if let Ok(s) = blob.text().await {
                    out.insert(k, s);
                }
            }
        }
        out
    }
}

impl ClipboardPlace for MemoryClipboardPlace {
    fn read(&self) -> BoxFuture<'_, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>> {
        let (override_fn, items) = {
            let guard = self.inner.lock().unwrap();
            (guard.read_override.clone(), guard.items.clone())
        };
        if let Some(f) = override_fn {
            return (f)();
        }
        Box::pin(async move {
            Ok(items
                .into_iter()
                .map(|m| -> Box<dyn ClipboardItemHandle> { Box::new(StaticClipboardItem::new(m)) })
                .collect())
        })
    }

    fn write(&self, items: Vec<ClipboardRecord>) -> BoxFuture<'_, Result<(), PasteError>> {
        let mut guard = self.inner.lock().unwrap();
        let fail = guard.write_fail.clone();
        if fail.is_none() {
            guard.log.push("write".to_string());
            guard.items = items
                .into_iter()
                .map(|rec| {
                    rec.into_iter()
                        .map(|(k, v)| (k, ClipboardBlob::from_bytes(v)))
                        .collect()
                })
                .collect();
        }
        drop(guard);
        Box::pin(async move {
            if let Some(err) = fail {
                return Err(err);
            }
            Ok(())
        })
    }

    fn clear(&self) -> BoxFuture<'_, Result<(), PasteError>> {
        let mut guard = self.inner.lock().unwrap();
        let fail = guard.clear_fail.clone();
        if fail.is_none() {
            guard.log.push("clear".to_string());
            guard.items.clear();
        }
        drop(guard);
        Box::pin(async move {
            if let Some(err) = fail {
                return Err(err);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ManualClock {
        offset_ms: AtomicU64,
        base: Instant,
    }

    impl ManualClock {
        fn new() -> Self {
            Self {
                offset_ms: AtomicU64::new(0),
                base: Instant::now(),
            }
        }

        fn advance_ms(&self, ms: u64) {
            self.offset_ms.fetch_add(ms, Ordering::SeqCst);
        }
    }

    impl PasteClock for ManualClock {
        fn now(&self) -> Instant {
            self.base + Duration::from_millis(self.offset_ms.load(Ordering::SeqCst))
        }
    }

    fn btree(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn bookkeeping_and_mark_constants_match_opensky() {
        assert_eq!(
            MARK,
            "electron application/osclipboard;format=\"application/x-opensky-paste\""
        );
        assert!(is_bookkeeping_format(&raw_osclipboard_format("TARGETS")));
        assert!(is_bookkeeping_format(&raw_osclipboard_format("TIMESTAMP")));
        assert!(is_bookkeeping_format(&raw_osclipboard_format("MULTIPLE")));
        assert!(is_bookkeeping_format(&raw_osclipboard_format(
            "SAVE_TARGETS"
        )));
        assert!(!is_bookkeeping_format(TEXT_PLAIN_FORMAT));
        assert!(!is_bookkeeping_format(MARK));
    }

    #[test]
    fn cf_unicodetext_roundtrip_handles_rtl_emoji_and_embedded_nul() {
        let samples = ["", "hello world", "سلام", "日本語 🚀✨", "line1\r\nline2"];
        for sample in samples {
            let encoded = encode_cf_unicodetext(sample);
            assert_eq!(encoded.len() % 2, 0);
            assert_eq!(&encoded[encoded.len() - 2..], &[0, 0]);
            let decoded = decode_cf_unicodetext(&encoded).unwrap();
            assert_eq!(decoded, sample);
        }
        // Padding after NUL (as from GlobalSize) is ignored.
        let mut padded = encode_cf_unicodetext("abc");
        padded.extend_from_slice(&[0x41, 0x00, 0x00, 0x00]);
        assert_eq!(decode_cf_unicodetext(&padded).unwrap(), "abc");
        assert_eq!(
            decode_cf_unicodetext(&[0x41]).unwrap_err(),
            PasteError::Unreadable
        );
    }

    #[test]
    fn generated_tokens_are_unique_uuid_v4_strings() {
        let a = generate_paste_token();
        let b = generate_paste_token();
        assert_ne!(a, b);
        assert_eq!(a.len(), 36);
        assert_eq!(&a[8..9], "-");
        assert_eq!(&a[13..14], "-");
        assert_eq!(&a[14..15], "4");
        assert_eq!(&a[18..19], "-");
        assert!(matches!(&a[19..20], "8" | "9" | "a" | "b"));
        assert_eq!(&a[23..24], "-");
    }

    #[tokio::test]
    async fn paste_then_restore_every_format_of_both_clipboards() {
        let gnome_files = raw_osclipboard_format("x-special/gnome-copied-files");
        let targets = raw_osclipboard_format("TARGETS");
        let timestamp = raw_osclipboard_format("TIMESTAMP");

        let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[
            ("text/plain", "/tmp/a"),
            ("text/uri-list", "file:///tmp/a"),
            (&gnome_files, "copy\nfile:///tmp/a"),
            (&targets, "list"),
            (&timestamp, ""),
        ])));
        let selection = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
            "text/plain",
            "selected",
        )])));

        let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone(), selection.clone()];
        let seen = Arc::new(Mutex::new(None));
        let seen_c = seen.clone();
        let cb_c = clipboard.clone();
        let sel_c = selection.clone();

        let receipt = paste(
            "سلام",
            PasteOptions::new(&places, move || {
                let seen_c = seen_c.clone();
                let cb_c = cb_c.clone();
                let sel_c = sel_c.clone();
                Box::pin(async move {
                    *seen_c.lock().unwrap() =
                        Some((cb_c.contents_text().await, sel_c.contents_text().await));
                    Ok(())
                })
            })
            .with_limit(Duration::from_millis(50)),
        )
        .await
        .unwrap();

        assert_eq!(receipt.places_count, 2);
        assert!(receipt.had_saved_contents);

        let (seen_cb, seen_sel) = seen.lock().unwrap().clone().unwrap();
        assert_eq!(seen_cb.get("text/plain").map(String::as_str), Some("سلام"));
        assert_eq!(seen_sel.get("text/plain").map(String::as_str), Some("سلام"));

        assert_eq!(
            clipboard.contents_text().await,
            btree(&[
                ("text/plain", "/tmp/a"),
                ("text/uri-list", "file:///tmp/a"),
                (&gnome_files, "copy\nfile:///tmp/a"),
            ])
        );
        assert_eq!(
            selection.contents_text().await,
            btree(&[("text/plain", "selected")])
        );
    }

    #[tokio::test]
    async fn empty_clipboard_is_cleared_again_afterwards() {
        let clipboard = Arc::new(MemoryClipboardPlace::empty());
        let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone()];
        let receipt = paste(
            "سلام",
            PasteOptions::new(&places, || Box::pin(async { Ok(()) })),
        )
        .await
        .unwrap();
        assert!(!receipt.had_saved_contents);
        assert_eq!(clipboard.log(), vec!["write", "clear"]);
        assert!(clipboard.contents_text().await.is_empty());
    }

    #[tokio::test]
    async fn replacement_in_either_selection_before_send_cancels_paste() {
        for changed in [0usize, 1usize] {
            let left = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "left",
            )])));
            let right = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "right",
            )])));
            let target = if changed == 0 {
                left.clone()
            } else {
                right.clone()
            };
            let sent = Arc::new(AtomicBool::new(false));
            let sent_c = sent.clone();
            let places: Vec<Arc<dyn ClipboardPlace>> = vec![left.clone(), right.clone()];

            let err = paste(
                "planned",
                PasteOptions::new(&places, move || {
                    sent_c.store(true, Ordering::SeqCst);
                    Box::pin(async { Ok(()) })
                })
                .with_before_send(move || {
                    let target = target.clone();
                    Box::pin(async move {
                        target.copy_text_map(btree(&[("text/plain", "new copy")]));
                        Ok(())
                    })
                }),
            )
            .await
            .unwrap_err();

            assert_eq!(err, PasteError::ClipboardChanged);
            assert!(!sent.load(Ordering::SeqCst));
            if changed == 0 {
                assert_eq!(
                    left.contents_text().await,
                    btree(&[("text/plain", "new copy")])
                );
                assert_eq!(
                    right.contents_text().await,
                    btree(&[("text/plain", "right")])
                );
            } else {
                assert_eq!(left.contents_text().await, btree(&[("text/plain", "left")]));
                assert_eq!(
                    right.contents_text().await,
                    btree(&[("text/plain", "new copy")])
                );
            }
        }
    }

    #[tokio::test]
    async fn abort_during_read_write_or_check_prevents_further_input_and_restores() {
        for stage in ["read", "write", "check"] {
            let first = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "first",
            )])));
            let second = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "second",
            )])));
            let flag = Arc::new(AtomicBool::new(false));
            let abort = PasteAbort::from_flag(flag.clone());

            if stage == "read" {
                let flag_c = flag.clone();
                second.set_read_override(move || {
                    flag_c.store(true, Ordering::SeqCst);
                    Box::pin(async {
                        Ok(vec![Box::new(StaticClipboardItem::new(
                            [("text/plain".to_string(), ClipboardBlob::from_text("second"))]
                                .into_iter()
                                .collect(),
                        ))
                            as Box<dyn ClipboardItemHandle>])
                    })
                });
            }

            let places: Vec<Arc<dyn ClipboardPlace>> = if stage == "write" {
                // Wrap `first` so writing it triggers the abort flag before `second` is written.
                struct AbortAfterWritePlace {
                    inner: Arc<MemoryClipboardPlace>,
                    flag: Arc<AtomicBool>,
                }
                impl ClipboardPlace for AbortAfterWritePlace {
                    fn read(
                        &self,
                    ) -> BoxFuture<'_, Result<Vec<Box<dyn ClipboardItemHandle>>, PasteError>>
                    {
                        self.inner.read()
                    }
                    fn write(
                        &self,
                        items: Vec<ClipboardRecord>,
                    ) -> BoxFuture<'_, Result<(), PasteError>> {
                        let inner = self.inner.clone();
                        let flag = self.flag.clone();
                        Box::pin(async move {
                            inner.write(items).await?;
                            flag.store(true, Ordering::SeqCst);
                            Ok(())
                        })
                    }
                    fn clear(&self) -> BoxFuture<'_, Result<(), PasteError>> {
                        self.inner.clear()
                    }
                }
                vec![
                    Arc::new(AbortAfterWritePlace {
                        inner: first.clone(),
                        flag: flag.clone(),
                    }),
                    second.clone(),
                ]
            } else {
                vec![first.clone(), second.clone()]
            };

            let sent = Arc::new(AtomicBool::new(false));
            let sent_c = sent.clone();
            let flag_before = flag.clone();
            let err = paste(
                "planned",
                PasteOptions::new(&places, move || {
                    sent_c.store(true, Ordering::SeqCst);
                    Box::pin(async { Ok(()) })
                })
                .with_abort(abort)
                .with_before_send(move || {
                    let flag_before = flag_before.clone();
                    Box::pin(async move {
                        flag_before.store(true, Ordering::SeqCst);
                        Ok(())
                    })
                }),
            )
            .await
            .unwrap_err();

            assert!(
                matches!(err, PasteError::Aborted(_)),
                "stage={stage}: {err}"
            );
            assert!(!sent.load(Ordering::SeqCst));
            if stage == "read" {
                assert!(first.log().is_empty());
            }
            if stage != "check" {
                assert!(second.log().is_empty());
            }
            assert_eq!(
                first.contents_text().await,
                btree(&[("text/plain", "first")])
            );
            assert_eq!(
                second.contents_text().await,
                btree(&[("text/plain", "second")])
            );
        }
    }

    #[tokio::test]
    async fn write_nothing_unless_every_clipboard_can_be_saved() {
        let make_broken = |kind: &str| -> Arc<MemoryClipboardPlace> {
            match kind {
                "read fails" => {
                    let p = MemoryClipboardPlace::empty();
                    p.set_read_override(|| {
                        Box::pin(async { Err(PasteError::Win32("no access".into())) })
                    });
                    Arc::new(p)
                }
                "read hangs" => {
                    let p = MemoryClipboardPlace::empty();
                    p.set_read_override(|| Box::pin(std::future::pending()));
                    Arc::new(p)
                }
                "a format fails" => Arc::new(MemoryClipboardPlace::with_blobs(
                    [
                        ("text/plain".into(), ClipboardBlob::from_text("text")),
                        (
                            "image/png".into(),
                            ClipboardBlob::with_reader(None, || {
                                Box::pin(async { Err(PasteError::Unreadable) })
                            }),
                        ),
                    ]
                    .into_iter()
                    .collect(),
                )),
                "a format hangs" => Arc::new(MemoryClipboardPlace::with_blobs(
                    [(
                        "text/plain".into(),
                        ClipboardBlob::with_reader(None, || Box::pin(std::future::pending())),
                    )]
                    .into_iter()
                    .collect(),
                )),
                "every format is empty" => Arc::new(MemoryClipboardPlace::with_text_map(btree(&[
                    ("text/plain", ""),
                    ("text/html", ""),
                ]))),
                "only bookkeeping is left" => Arc::new(MemoryClipboardPlace::with_text_map(btree(
                    &[(&raw_osclipboard_format("TARGETS"), "list")],
                ))),
                _ => unreachable!(),
            }
        };

        for kind in [
            "read fails",
            "read hangs",
            "a format fails",
            "a format hangs",
            "every format is empty",
            "only bookkeeping is left",
        ] {
            for order in [[0usize, 1], [1, 0]] {
                let healthy = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                    "text/plain",
                    "keep",
                )])));
                let broken = make_broken(kind);
                let pair: [Arc<dyn ClipboardPlace>; 2] = [healthy.clone(), broken.clone()];
                let ordered = [pair[order[0]].clone(), pair[order[1]].clone()];
                let sent = Arc::new(AtomicBool::new(false));
                let sent_c = sent.clone();

                let err = paste(
                    "سلام",
                    PasteOptions::new(&ordered, move || {
                        sent_c.store(true, Ordering::SeqCst);
                        Box::pin(async { Ok(()) })
                    })
                    .with_limit(Duration::from_millis(30)),
                )
                .await
                .unwrap_err();

                assert!(
                    matches!(err, PasteError::SaveFailed(_)),
                    "kind={kind}, err={err}"
                );
                assert!(healthy.log().is_empty(), "kind={kind}");
                assert!(broken.log().is_empty(), "kind={kind}");
                assert!(!sent.load(Ordering::SeqCst), "kind={kind}");
            }
        }
    }

    #[tokio::test]
    async fn leaves_user_copy_made_during_paste_alone_even_with_same_text() {
        for newer in ["new copy", "سلام"] {
            let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "old",
            )])));
            let selection = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "selected",
            )])));
            let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone(), selection.clone()];
            let cb_c = clipboard.clone();
            let newer_s = newer.to_string();

            paste(
                "سلام",
                PasteOptions::new(&places, move || {
                    let cb_c = cb_c.clone();
                    let newer_s = newer_s.clone();
                    Box::pin(async move {
                        cb_c.copy_text_map(btree(&[("text/plain", &newer_s)]));
                        Ok(())
                    })
                }),
            )
            .await
            .unwrap();

            assert_eq!(
                clipboard.contents_text().await,
                btree(&[("text/plain", newer)])
            );
            assert_eq!(clipboard.log(), vec!["write"]);
            assert_eq!(
                selection.contents_text().await,
                btree(&[("text/plain", "selected")])
            );
        }

        let empty = Arc::new(MemoryClipboardPlace::empty());
        let places: Vec<Arc<dyn ClipboardPlace>> = vec![empty.clone()];
        let empty_c = empty.clone();
        paste(
            "سلام",
            PasteOptions::new(&places, move || {
                let empty_c = empty_c.clone();
                Box::pin(async move {
                    empty_c.copy_text_map(btree(&[("text/plain", "new")]));
                    Ok(())
                })
            }),
        )
        .await
        .unwrap();
        assert_eq!(empty.log(), vec!["write"]);
    }

    #[tokio::test]
    async fn restores_after_send_error_and_keeps_original_error() {
        let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
            "text/plain",
            "old",
        )])));
        let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone()];
        let cb_c = clipboard.clone();

        let err = paste(
            "سلام",
            PasteOptions::new(&places, move || {
                let cb_c = cb_c.clone();
                Box::pin(async move {
                    assert!(cb_c.contents_text().await.contains_key(MARK));
                    Err(PasteError::SendFailed("Cancelled".into()))
                })
            }),
        )
        .await
        .unwrap_err();

        assert_eq!(err, PasteError::SendFailed("Cancelled".into()));
        assert_eq!(
            clipboard.contents_text().await,
            btree(&[("text/plain", "old")])
        );
    }

    #[tokio::test]
    async fn reports_failed_ownership_check_after_paste_and_restores_other_selection() {
        let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
            "text/plain",
            "old",
        )])));
        let selection = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
            "text/plain",
            "selected",
        )])));
        let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone(), selection.clone()];
        let cb_c = clipboard.clone();

        let err = paste(
            "سلام",
            PasteOptions::new(&places, move || {
                let cb_c = cb_c.clone();
                Box::pin(async move {
                    cb_c.set_read_override(|| {
                        Box::pin(async { Err(PasteError::Win32("unavailable".into())) })
                    });
                    Ok(())
                })
            }),
        )
        .await
        .unwrap_err();

        assert_eq!(err, PasteError::RestoreFailed);
        assert_eq!(clipboard.log(), vec!["write"]);
        assert_eq!(
            selection.contents_text().await,
            btree(&[("text/plain", "selected")])
        );
    }

    #[tokio::test]
    async fn reports_when_restore_write_or_clear_fails() {
        let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
            "text/plain",
            "old",
        )])));
        let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone()];
        let cb_c = clipboard.clone();
        let err = paste(
            "سلام",
            PasteOptions::new(&places, move || {
                cb_c.fail_writes_with(PasteError::Win32("refused".into()));
                Box::pin(async { Ok(()) })
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err, PasteError::RestoreFailed);

        let empty = Arc::new(MemoryClipboardPlace::empty());
        empty.fail_clears_with(PasteError::Win32("unavailable".into()));
        let empty_places: Vec<Arc<dyn ClipboardPlace>> = vec![empty];
        let err = paste(
            "سلام",
            PasteOptions::new(&empty_places, || Box::pin(async { Ok(()) })),
        )
        .await
        .unwrap_err();
        assert_eq!(err, PasteError::RestoreFailed);
    }

    #[tokio::test]
    async fn every_ownership_read_stage_honors_paste_deadline_before_sending() {
        for slow_stage in ["read", "getType", "text"] {
            let clock = Arc::new(ManualClock::new());
            let clipboard = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "original",
            )])));
            let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone()];
            let sent = Arc::new(AtomicBool::new(false));
            let sent_c = sent.clone();
            let cb_c = clipboard.clone();
            let clock_c = clock.clone();

            let err = paste_with_clock(
                "planned",
                PasteOptions::new(&places, move || {
                    sent_c.store(true, Ordering::SeqCst);
                    Box::pin(async { Ok(()) })
                })
                .with_limit(Duration::from_millis(50))
                .with_before_send(move || {
                    let cb_c = cb_c.clone();
                    let clock_c = clock_c.clone();
                    Box::pin(async move {
                        let inner_cb = cb_c.clone();
                        cb_c.set_read_override(move || {
                            let inner_cb = inner_cb.clone();
                            let clock_c = clock_c.clone();
                            Box::pin(async move {
                                // Restore normal read afterwards for recovery.
                                inner_cb.inner.lock().unwrap().read_override = None;
                                let snapshot = inner_cb.contents_text().await;
                                let token = snapshot.get(MARK).cloned().unwrap_or_default();
                                if slow_stage == "read" {
                                    clock_c.advance_ms(100);
                                }
                                let clock_gt = clock_c.clone();
                                struct SlowItem {
                                    types: Vec<String>,
                                    token: String,
                                    slow_stage: &'static str,
                                    clock: Arc<ManualClock>,
                                }
                                impl ClipboardItemHandle for SlowItem {
                                    fn types(&self) -> &[String] {
                                        &self.types
                                    }
                                    fn get_type(
                                        &self,
                                        _format_type: &str,
                                    ) -> BoxFuture<'_, Result<ClipboardBlob, PasteError>>
                                    {
                                        if self.slow_stage == "getType" {
                                            self.clock.advance_ms(100);
                                        }
                                        let token = self.token.clone();
                                        let slow_text = self.slow_stage == "text";
                                        let clock_txt = self.clock.clone();
                                        Box::pin(async move {
                                            Ok(ClipboardBlob::with_reader(
                                                Some(token.len()),
                                                move || {
                                                    let token = token.clone();
                                                    let clock_txt = clock_txt.clone();
                                                    Box::pin(async move {
                                                        if slow_text {
                                                            clock_txt.advance_ms(100);
                                                        }
                                                        Ok(token.into_bytes())
                                                    })
                                                },
                                            ))
                                        })
                                    }
                                }
                                Ok(vec![Box::new(SlowItem {
                                    types: vec![MARK.to_string()],
                                    token,
                                    slow_stage,
                                    clock: clock_gt,
                                })
                                    as Box<dyn ClipboardItemHandle>])
                            })
                        });
                        Ok(())
                    })
                }),
                clock.as_ref(),
            )
            .await
            .unwrap_err();

            assert_eq!(err, PasteError::ClipboardChanged, "stage={slow_stage}");
            assert!(!sent.load(Ordering::SeqCst));
            assert_eq!(
                clipboard.contents_text().await,
                btree(&[("text/plain", "original")])
            );
        }
    }

    #[tokio::test]
    async fn stalled_paste_mark_during_recovery_leaves_that_clipboard_alone() {
        for stage in ["getType", "text"] {
            let clipboard = Arc::new(MemoryClipboardPlace::empty());
            let selection = Arc::new(MemoryClipboardPlace::with_text_map(btree(&[(
                "text/plain",
                "original",
            )])));
            let places: Vec<Arc<dyn ClipboardPlace>> = vec![clipboard.clone(), selection.clone()];
            let cb_c = clipboard.clone();

            let err = paste(
                "سلام",
                PasteOptions::new(&places, move || {
                    let cb_c = cb_c.clone();
                    Box::pin(async move {
                        cb_c.set_read_override(move || {
                            struct StalledMarkItemWithTypes {
                                types: Vec<String>,
                                stage: &'static str,
                            }
                            impl ClipboardItemHandle for StalledMarkItemWithTypes {
                                fn types(&self) -> &[String] {
                                    &self.types
                                }
                                fn get_type(
                                    &self,
                                    _format_type: &str,
                                ) -> BoxFuture<'_, Result<ClipboardBlob, PasteError>>
                                {
                                    if self.stage == "getType" {
                                        Box::pin(std::future::pending())
                                    } else {
                                        Box::pin(async {
                                            Ok(ClipboardBlob::with_reader(None, || {
                                                Box::pin(std::future::pending())
                                            }))
                                        })
                                    }
                                }
                            }
                            Box::pin(async move {
                                Ok(vec![Box::new(StalledMarkItemWithTypes {
                                    types: vec![MARK.to_string()],
                                    stage,
                                })
                                    as Box<dyn ClipboardItemHandle>])
                            })
                        });
                        Ok(())
                    })
                })
                .with_limit(Duration::from_millis(30)),
            )
            .await
            .unwrap_err();

            assert_eq!(err, PasteError::RestoreFailed, "stage={stage}");
            assert_eq!(clipboard.log(), vec!["write"]);
            assert_eq!(
                selection.contents_text().await,
                btree(&[("text/plain", "original")])
            );
        }
    }

    #[test]
    fn paste_abort_integrates_with_safety_hook_state() {
        let safety = SafetyHookState::new();
        let turn_gen = safety.turn_cancel_gen();
        let abort = PasteAbort::from_safety(safety.clone(), turn_gen);
        assert!(abort.check().is_ok());

        safety.abort_with(crate::hooks::AbortReason::DoubleEsc);
        let err = abort.check().unwrap_err();
        assert!(matches!(err, PasteError::Aborted(_)));
        let win_err: WinError = err.into();
        assert!(matches!(win_err, WinError::Aborted(_)));
    }

    #[cfg(windows)]
    #[test]
    fn shortcut_inputs_and_partial_send_emergency_release() {
        use std::sync::atomic::AtomicUsize;
        use windows::Win32::UI::Input::KeyboardAndMouse::{KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP};

        let ctrl_v = build_shortcut_inputs(PasteShortcut::CtrlV);
        assert_eq!(ctrl_v.len(), 4);
        unsafe {
            assert_eq!(ctrl_v[0].Anonymous.ki.wVk.0, 0x11);
            assert_eq!(ctrl_v[1].Anonymous.ki.wVk.0, 0x56);
            assert!(ctrl_v[2].Anonymous.ki.dwFlags.contains(KEYEVENTF_KEYUP));
            assert_eq!(ctrl_v[2].Anonymous.ki.wVk.0, 0x56);
            assert_eq!(ctrl_v[3].Anonymous.ki.wVk.0, 0x11);
            assert_eq!(
                ctrl_v[0].Anonymous.ki.dwExtraInfo,
                crate::hooks::SKYSTRIKE_EXTRA_INFO
            );
        }

        let shift_ins = build_shortcut_inputs(PasteShortcut::ShiftInsert);
        assert_eq!(shift_ins.len(), 4);
        unsafe {
            assert!(
                shift_ins[1]
                    .Anonymous
                    .ki
                    .dwFlags
                    .contains(KEYEVENTF_EXTENDEDKEY)
            );
            assert!(
                shift_ins[2]
                    .Anonymous
                    .ki
                    .dwFlags
                    .contains(KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP)
            );
        }

        // Simulate partial insertion of only the 2 down events; verify reverse-order keyups fire.
        let calls = AtomicUsize::new(0);
        let mut released_vks = Vec::new();
        let err = send_paste_shortcut_with(PasteShortcut::CtrlV, |events| {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                2
            } else {
                for ev in events {
                    unsafe {
                        assert!(ev.Anonymous.ki.dwFlags.contains(KEYEVENTF_KEYUP));
                        released_vks.push(ev.Anonymous.ki.wVk.0);
                    }
                }
                events.len()
            }
        })
        .unwrap_err();
        assert!(matches!(err, PasteError::SendFailed(_)));
        assert_eq!(released_vks, vec![0x56, 0x11]);
    }
}
