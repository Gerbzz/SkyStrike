//! Pure-Rust capture frame ring buffer, temporal action-ordering checks, and
//! grayscale change gate.
//!
//! Direct port of Freefall's `freefall/capture/ring.py` and
//! `freefall/capture/gate.py` using only `std` and dependencies already
//! declared in `skystrike-win`:
//! - [`FrameRing`] keeps a bounded deque of zero-copy [`Arc<RingFrame>`]
//!   entries (shared JPEG [`Bytes`]), mirrors scalar ring counters
//!   ([`FrameRing::seq`], [`FrameRing::changes`], [`FrameRing::saw_meta`],
//!   [`FrameRing::last_changed_t`]) onto wait-free atomics, and wakes async
//!   waiters via [`tokio::sync::Notify`] without spawning timer tasks.
//! - [`shows_after`] and [`FrameRing::wait_next_after`] /
//!   [`FrameRing::wait_change_after`] preserve Freefall's `captured` /
//!   `client_ts` / `META_GRACE_S` ordering rules for split JPEG + metadata
//!   streams.
//! - [`GrayImage`], [`fit_size`], [`diff_score`], [`moved_rect`], and
//!   [`ChangeGate`] implement the three-stage change gate (byte-exact idle
//!   skip, 96x60 thumbnail mean diff, and 4x4 cell local diff with text-caret
//!   blink suppression).
//!
//! JPEG encoding remains in the platform WIC encoder (`capture` /
//! `ff_win_frame`), as `skystrike-win` does not depend on the `image` crate.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use skystrike_core::CapturedFrame;
use tokio::sync::Notify;
use tokio::time;

use crate::WinError;

/// How long `wait_next_after` and `wait_change_after` wait for a frame's
/// `media.frame.meta` (and its `captured` timestamp) after the JPEG arrives.
pub const META_GRACE_S: f64 = 0.05;

/// Default maximum number of frames retained in [`FrameRing`].
pub const DEFAULT_RING_SIZE: usize = 8;

/// Width (px) of the grayscale thumbnail used by [`ChangeGate`].
pub const THUMB_W: u32 = 96;

/// Height (px) of the grayscale thumbnail used by [`ChangeGate`].
pub const THUMB_H: u32 = 60;

/// Side length (px) of each local-diff reduction cell.
pub const CELL: u32 = 4;

/// Multiplier converting [`ChangeGate::threshold`] into the per-cell and
/// per-pixel local diff threshold (`6.0` at the default `1.5`).
pub const LOCAL_PER_THRESHOLD: f64 = 4.0;

/// Maximum width (px) of a changed bounding box classified as a blinking text caret.
pub const CARET_W: u32 = 4;

/// Maximum height (px) of a changed bounding box classified as a blinking text caret.
pub const CARET_H: u32 = 48;

/// Default thumbnail mean absolute difference threshold (`0..=255`).
pub const DEFAULT_THRESHOLD: f64 = 1.5;

/// Default heartbeat interval (seconds) forcing an unchanged frame to be kept.
pub const DEFAULT_HEARTBEAT_S: f64 = 2.0;

/// Maximum duration clamped by [`sanitize_timeout`] to avoid `Instant` overflow.
const MAX_WAIT_S: f64 = 86_400.0 * 365.0;

/// Global screen-space geometry of a captured display (mirrors Freefall's
/// `DisplayGeometry`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub display_id: u64,
    pub x: f64,
    pub y: f64,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub is_main: bool,
}

impl Default for DisplayGeometry {
    fn default() -> Self {
        Self {
            display_id: 0,
            x: 0.0,
            y: 0.0,
            width_pt: 0.0,
            height_pt: 0.0,
            scale: 2.0,
            is_main: true,
        }
    }
}

/// Metadata attached to a captured [`RingFrame`].
///
/// Mirrors the dictionary keys inspected by `ring.py` and `gate.py`:
/// `meta_received`, `captured`, `client_ts`, and `changed_rect`, plus privacy
/// flags from [`CapturedFrame`] and an arbitrary JSON map for extension keys.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMeta {
    #[serde(default)]
    pub meta_received: bool,
    #[serde(default)]
    pub captured: Option<f64>,
    #[serde(default)]
    pub client_ts: Option<f64>,
    #[serde(default)]
    pub changed_rect: Option<[u32; 4]>,
    #[serde(default)]
    pub secure_desktop_active: bool,
    #[serde(default)]
    pub is_private_mode: bool,
    #[serde(default)]
    pub extra: BTreeMap<String, Value>,
}

impl FrameMeta {
    /// Returns `captured` only when present and finite (matching Python `_finite_time`).
    pub fn finite_captured(&self) -> Option<f64> {
        if let Some(v) = self.captured {
            return finite_time(v);
        }
        self.extra.get("captured").and_then(finite_time_json)
    }

    /// Returns `true` when the `captured` key exists, even if its value is
    /// `null` or non-finite (matching Python `"captured" in f.meta`).
    pub fn has_captured_key(&self) -> bool {
        self.captured.is_some() || self.extra.contains_key("captured")
    }

    /// Returns `client_ts` only when present and finite (matching Python `_finite_time`).
    pub fn finite_client_ts(&self) -> Option<f64> {
        if let Some(v) = self.client_ts {
            return finite_time(v);
        }
        self.extra.get("client_ts").and_then(finite_time_json)
    }
}

/// One captured, JPEG-encoded frame stored in [`FrameRing`].
///
/// Identity (`id`) and sequence number (`seq`) are assigned by [`FrameRing`]
/// upon push so readers can compare frames without pointer-reuse bugs.
/// Metadata lives behind a leaf [`RwLock`] so late `media.frame.meta` updates
/// can mutate a kept frame in place without copying JPEG bytes.
#[derive(Debug)]
pub struct RingFrame {
    /// Unique, monotonically increasing ring-assigned identity (replaces Python `id(f)`).
    pub id: u64,
    /// Shared JPEG payload bytes.
    pub jpeg: Bytes,
    /// Frame width in pixels seen by the model.
    pub width: u32,
    /// Frame height in pixels seen by the model.
    pub height: u32,
    /// Session clock seconds at capture / arrival.
    pub t: f64,
    /// Sequence number assigned on push.
    pub seq: u64,
    /// Optional source display geometry.
    pub display: Option<DisplayGeometry>,
    /// Whether this frame passed the change gate.
    pub changed: bool,
    /// Change score versus the previous kept frame (`0.0..=255.0`).
    pub diff: f64,
    /// Human-readable label (e.g. `"screen 1 of 2 (cursor here)"`).
    pub label: String,
    meta: RwLock<FrameMeta>,
}

impl RingFrame {
    /// Creates a new unqueued [`RingFrame`] with `changed = true`.
    pub fn new(jpeg: impl Into<Bytes>, width: u32, height: u32, t: f64) -> Self {
        Self {
            id: 0,
            jpeg: jpeg.into(),
            width,
            height,
            t,
            seq: 0,
            display: None,
            changed: true,
            diff: 0.0,
            label: String::new(),
            meta: RwLock::new(FrameMeta::default()),
        }
    }

    /// Converts a [`skystrike_core::CapturedFrame`] into a [`RingFrame`],
    /// preserving `secure_desktop_active` and `is_private_mode` metadata flags.
    pub fn from_captured_frame(frame: CapturedFrame, t: f64) -> Self {
        let out = Self::new(frame.jpeg_bytes, frame.width, frame.height, t);
        if frame.secure_desktop_active || frame.is_private_mode {
            out.update_meta(|meta| {
                meta.secure_desktop_active = frame.secure_desktop_active;
                meta.is_private_mode = frame.is_private_mode;
            });
        }
        out
    }

    /// Returns the MIME media type for captured frame bytes.
    pub const fn mime(&self) -> &'static str {
        "image/jpeg"
    }

    /// Returns a cloned snapshot of this frame's metadata.
    pub fn meta_snapshot(&self) -> FrameMeta {
        self.meta.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Mutates this frame's metadata in place.
    ///
    /// Call [`FrameRing::notify`] afterward (or use [`FrameRing::update_meta`])
    /// so waiting readers rescan the ring.
    pub fn update_meta(&self, f: impl FnOnce(&mut FrameMeta)) {
        let mut guard = self.meta.write().unwrap_or_else(|e| e.into_inner());
        f(&mut guard);
    }

    /// Returns whether this frame proves the screen state after `(t, client_t)`.
    pub fn shows_after(&self, t: f64, client_t: Option<f64>) -> bool {
        shows_after(self, t, client_t)
    }
}

/// Filters out `NaN` and `±Inf` timestamps (matching Python `_finite_time`).
#[inline]
pub fn finite_time(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Extracts a finite timestamp from a JSON value, rejecting booleans, strings,
/// nulls, and non-finite numbers (matching Python `_finite_time`).
pub fn finite_time_json(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64().and_then(finite_time),
        _ => None,
    }
}

/// Returns `true` when `frame` shows the screen after an action posted at
/// session time `t` (and optional client clock time `client_t`).
///
/// Mirrors `ring.py::shows_after`:
/// 1. When both `client_t` and finite `meta.captured` are present, judges by
///    `captured > client_t`.
/// 2. Otherwise, when both `client_t` and finite `meta.client_ts` are present
///    and `client_ts < client_t`, rejects the frame (strict `<` preserves
///    coarse-clock ties).
/// 3. Falls back to arrival time `frame.t > t`.
pub fn shows_after(frame: &RingFrame, t: f64, client_t: Option<f64>) -> bool {
    let meta = frame.meta_snapshot();
    shows_after_with_meta(frame, &meta, t, client_t)
}

fn shows_after_with_meta(
    frame: &RingFrame,
    meta: &FrameMeta,
    t: f64,
    client_t: Option<f64>,
) -> bool {
    if let Some(ct) = client_t {
        if let Some(captured) = meta.finite_captured() {
            return captured > ct;
        }
        // `captured` is always <= the frame envelope `client_ts`: a strictly
        // earlier envelope cannot show input posted at `client_t`, even before
        // metadata arrives (public #2082). Strict `<` preserves coarse-clock ties.
        if let Some(client_ts) = meta.finite_client_ts()
            && client_ts < ct
        {
            return false;
        }
    }
    frame.t > t
}

fn sanitize_timeout(timeout_s: f64) -> Duration {
    if !timeout_s.is_finite() || timeout_s <= 0.0 {
        Duration::ZERO
    } else {
        Duration::from_secs_f64(timeout_s.min(MAX_WAIT_S))
    }
}

#[derive(Debug)]
struct RingState {
    frames: VecDeque<Arc<RingFrame>>,
    seq: u64,
    changes: u64,
    last_changed_t: Option<f64>,
    saw_meta: bool,
    next_id: u64,
}

/// Thread-safe bounded ring buffer of timestamped [`RingFrame`] entries with
/// wait-free atomic scalar readers and coalesced async waiting.
///
/// Lock ordering: `state` -> `RingFrame::meta`. `state` is never acquired while
/// holding a frame's `meta` lock, and user predicates always run after `state`
/// has been released.
#[derive(Debug)]
pub struct FrameRing {
    capacity: usize,
    state: RwLock<RingState>,
    notify: Notify,
    seq_atomic: AtomicU64,
    changes_atomic: AtomicU64,
    has_last_changed: AtomicBool,
    last_changed_t_bits: AtomicU64,
    saw_meta_atomic: AtomicBool,
}

impl Default for FrameRing {
    fn default() -> Self {
        Self::new(DEFAULT_RING_SIZE)
    }
}

impl FrameRing {
    /// Creates a new ring buffer retaining at most `size` frames.
    ///
    /// A `size` of `0` is permitted (matching Python `deque(maxlen=0)`):
    /// sequence numbers and change counters still advance and waiters still
    /// wake, while no frames are retained.
    pub fn new(size: usize) -> Self {
        Self {
            capacity: size,
            state: RwLock::new(RingState {
                frames: VecDeque::with_capacity(size),
                seq: 0,
                changes: 0,
                last_changed_t: None,
                saw_meta: false,
                next_id: 0,
            }),
            notify: Notify::new(),
            seq_atomic: AtomicU64::new(0),
            changes_atomic: AtomicU64::new(0),
            has_last_changed: AtomicBool::new(false),
            last_changed_t_bits: AtomicU64::new(0),
            saw_meta_atomic: AtomicBool::new(false),
        }
    }

    /// Maximum number of frames retained by this ring.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of frames currently retained in this ring.
    pub fn len(&self) -> usize {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .frames
            .len()
    }

    /// Returns `true` when no frames are currently retained.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Wait-free latest sequence number assigned by [`push`](Self::push) or
    /// [`push_with_seq`](Self::push_with_seq).
    #[inline]
    pub fn seq(&self) -> u64 {
        self.seq_atomic.load(Ordering::Acquire)
    }

    /// Wait-free count of frames pushed with `changed == true`.
    #[inline]
    pub fn changes(&self) -> u64 {
        self.changes_atomic.load(Ordering::Acquire)
    }

    /// Wait-free timestamp of the most recently pushed frame marked `changed`.
    #[inline]
    pub fn last_changed_t(&self) -> Option<f64> {
        if !self.has_last_changed.load(Ordering::Acquire) {
            return None;
        }
        Some(f64::from_bits(
            self.last_changed_t_bits.load(Ordering::Relaxed),
        ))
    }

    /// Wait-free flag indicating whether any frame in this ring received
    /// `media.frame.meta` (split JPEG + meta stream rather than JPEG-only).
    #[inline]
    pub fn saw_meta(&self) -> bool {
        self.saw_meta_atomic.load(Ordering::Acquire)
    }

    /// Appends `frame`, incrementing the sequence counter by 1, and wakes waiters.
    pub fn push(&self, frame: RingFrame) -> Arc<RingFrame> {
        self.push_inner(frame, None)
    }

    /// Appends `frame` with an explicit sequence number and wakes waiters.
    pub fn push_with_seq(&self, frame: RingFrame, seq: u64) -> Arc<RingFrame> {
        self.push_inner(frame, Some(seq))
    }

    fn push_inner(&self, mut frame: RingFrame, explicit_seq: Option<u64>) -> Arc<RingFrame> {
        let meta_received = frame
            .meta
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .meta_received;
        let changed = frame.changed;
        let frame_t = frame.t;

        let arc = {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            let new_seq = explicit_seq.unwrap_or_else(|| state.seq.wrapping_add(1));
            state.seq = new_seq;
            state.next_id = state.next_id.wrapping_add(1);
            frame.seq = new_seq;
            frame.id = state.next_id;

            let arc = Arc::new(frame);
            if self.capacity > 0 {
                while state.frames.len() >= self.capacity {
                    state.frames.pop_front();
                }
                state.frames.push_back(Arc::clone(&arc));
            }
            if meta_received {
                state.saw_meta = true;
                self.saw_meta_atomic.store(true, Ordering::Release);
            }
            if changed {
                state.last_changed_t = Some(frame_t);
                state.changes = state.changes.wrapping_add(1);
                self.last_changed_t_bits
                    .store(frame_t.to_bits(), Ordering::Relaxed);
                self.has_last_changed.store(true, Ordering::Release);
                self.changes_atomic.store(state.changes, Ordering::Release);
            }
            self.seq_atomic.store(new_seq, Ordering::Release);
            arc
        };

        self.notify.notify_waiters();
        arc
    }

    /// Wakes waiters after a kept frame's metadata was mutated in place.
    pub fn notify(&self) {
        let became_saw_meta = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            if state.saw_meta {
                false
            } else {
                state.frames.iter().any(|f| {
                    f.meta
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .meta_received
                })
            }
        };
        if became_saw_meta {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            state.saw_meta = true;
            self.saw_meta_atomic.store(true, Ordering::Release);
        }
        self.notify.notify_waiters();
    }

    /// Updates metadata of the kept frame matching `seq`, updates `saw_meta`,
    /// and wakes waiters. Returns `false` if no kept frame has that sequence.
    pub fn update_meta(&self, seq: u64, f: impl FnOnce(&mut FrameMeta)) -> bool {
        let target = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            state.frames.iter().rev().find(|fr| fr.seq == seq).cloned()
        };
        let Some(frame) = target else {
            return false;
        };
        let mut saw_meta_now = false;
        frame.update_meta(|meta| {
            f(meta);
            saw_meta_now = meta.meta_received;
        });
        if saw_meta_now && !self.saw_meta() {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            state.saw_meta = true;
            self.saw_meta_atomic.store(true, Ordering::Release);
        }
        self.notify.notify_waiters();
        true
    }

    /// Removes all retained frames without resetting `seq`, `changes`, or
    /// `last_changed_t`.
    pub fn clear(&self) {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        state.frames.clear();
    }

    /// Returns up to the last `n` kept frames, ordered oldest to newest.
    pub fn latest(&self, n: usize) -> Vec<Arc<RingFrame>> {
        if n == 0 {
            return Vec::new();
        }
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let skip = state.frames.len().saturating_sub(n);
        state.frames.iter().skip(skip).cloned().collect()
    }

    /// Non-blocking variant of [`latest`](Self::latest); returns `None` if a
    /// writer currently holds the ring lock.
    pub fn try_latest(&self, n: usize) -> Option<Vec<Arc<RingFrame>>> {
        if n == 0 {
            return Some(Vec::new());
        }
        let state = self.state.try_read().ok()?;
        let skip = state.frames.len().saturating_sub(n);
        Some(state.frames.iter().skip(skip).cloned().collect())
    }

    /// Returns the most recently pushed kept frame, if any.
    pub fn newest(&self) -> Option<Arc<RingFrame>> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .frames
            .back()
            .cloned()
    }

    /// Non-blocking variant of [`newest`](Self::newest); returns `None` if a
    /// writer currently holds the ring lock or the ring is empty.
    pub fn try_newest(&self) -> Option<Arc<RingFrame>> {
        self.state.try_read().ok()?.frames.back().cloned()
    }

    /// Returns the first kept frame marked `changed` with capture time `> t`.
    pub fn changed_after(&self, t: f64) -> Option<Arc<RingFrame>> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        state.frames.iter().find(|f| f.changed && f.t > t).cloned()
    }

    fn snapshot_frames(&self) -> Vec<Arc<RingFrame>> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        state.frames.iter().cloned().collect()
    }

    fn newest_with_saw_meta(&self) -> (Option<Arc<RingFrame>>, bool) {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        (state.frames.back().cloned(), state.saw_meta)
    }

    /// Waits for the first kept frame matching `predicate`, scanning oldest to
    /// newest. Pass `poll_s` for predicates that can flip without a push or
    /// [`notify`](Self::notify).
    pub async fn wait_for<F>(
        &self,
        mut predicate: F,
        timeout_s: f64,
        poll_s: Option<f64>,
    ) -> Option<Arc<RingFrame>>
    where
        F: FnMut(&RingFrame) -> bool,
    {
        let timeout = sanitize_timeout(timeout_s);
        let deadline = time::Instant::now() + timeout;
        let poll = poll_s.map(|p| {
            if !p.is_finite() || p <= 0.0 {
                Duration::ZERO
            } else {
                Duration::from_secs_f64(p.min(MAX_WAIT_S))
            }
        });

        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            if poll.is_none() {
                // Register before scanning so a push/notify cannot slip into the gap.
                notified.as_mut().enable();
            }

            if let Some(frame) = self.snapshot_frames().into_iter().find(|f| predicate(f)) {
                return Some(frame);
            }

            let now = time::Instant::now();
            if now >= deadline {
                return None;
            }

            if let Some(interval) = poll {
                time::sleep(interval.min(deadline - now)).await;
                continue;
            }

            let _ = time::timeout_at(deadline, notified).await;
        }
    }

    /// Waits for any frame to be present in the ring (default 5.0 s in Python).
    pub async fn wait_first(&self, timeout_s: f64) -> Option<Arc<RingFrame>> {
        self.wait_for(|_| true, timeout_s, None).await
    }

    /// Waits for the newest post-input frame, including an unchanged heartbeat.
    ///
    /// Re-checking an `accepted` frame can reuse its legacy grace interval when
    /// the ring has never observed `media.frame.meta`.
    pub async fn wait_next_after(
        &self,
        seq: u64,
        t: f64,
        timeout_s: f64,
        client_t: Option<f64>,
        accepted: Option<&RingFrame>,
    ) -> Option<Arc<RingFrame>> {
        let accepted_id = accepted.map(|f| f.id);
        let timeout = sanitize_timeout(timeout_s);
        let deadline = time::Instant::now() + timeout;
        let meta_grace = Duration::from_secs_f64(META_GRACE_S);
        let mut grace_deadline: Option<time::Instant> = None;
        let mut grace_elapsed = false;

        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let now = time::Instant::now();
            if let Some(gd) = grace_deadline
                && now >= gd
            {
                grace_elapsed = true;
                grace_deadline = None;
            }

            let (newest, saw_meta) = self.newest_with_saw_meta();
            if let Some(f) = newest {
                let meta = f.meta_snapshot();
                if f.seq > seq && shows_after_with_meta(&f, &meta, t, client_t) {
                    if client_t.is_none() || meta.finite_captured().is_some() || meta.meta_received
                    {
                        return Some(f);
                    }
                    if !saw_meta {
                        if accepted_id == Some(f.id) {
                            return Some(f);
                        }
                        // One grace interval for a legacy JPEG-only stream, even if a
                        // newer frame replaces this one before the timer fires.
                        if grace_deadline.is_none() && !grace_elapsed && !timeout.is_zero() {
                            grace_deadline = Some(now + meta_grace);
                        }
                        if grace_elapsed {
                            return Some(f);
                        }
                    }
                }
            }

            if now >= deadline {
                return None;
            }

            let wake_at = match grace_deadline {
                Some(gd) => gd.min(deadline),
                None => deadline,
            };
            let _ = time::timeout_at(wake_at, notified).await;
        }
    }

    /// Waits for the first frame marked `changed` that shows the screen after
    /// an action at session time `t` (and optional client clock `client_t`).
    ///
    /// With `client_t`, a frame whose metadata has not arrived yet waits up to
    /// [`META_GRACE_S`] for `captured`, preventing late pre-input frames from
    /// being accepted in the gap between JPEG and metadata arrival.
    pub async fn wait_change_after(
        &self,
        t: f64,
        timeout_s: f64,
        client_t: Option<f64>,
    ) -> Option<Arc<RingFrame>> {
        let timeout = sanitize_timeout(timeout_s);
        let deadline = time::Instant::now() + timeout;
        let meta_grace = Duration::from_secs_f64(META_GRACE_S);
        let mut seen: HashMap<u64, time::Instant> = HashMap::new();

        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let now = time::Instant::now();
            let mut earliest_grace: Option<time::Instant> = None;

            for f in self.snapshot_frames() {
                if !f.changed {
                    continue;
                }
                let meta = f.meta_snapshot();
                if !shows_after_with_meta(&f, &meta, t, client_t) {
                    continue;
                }
                if client_t.is_none() || meta.has_captured_key() || meta.meta_received {
                    return Some(f);
                }
                let end = *seen.entry(f.id).or_insert_with(|| now + meta_grace);
                if now >= end {
                    return Some(f);
                }
                earliest_grace = Some(match earliest_grace {
                    Some(prev) => prev.min(end),
                    None => end,
                });
            }

            if now >= deadline {
                return None;
            }

            let wake_at = match earliest_grace {
                Some(eg) => eg.min(deadline),
                None => deadline,
            };
            let _ = time::timeout_at(wake_at, notified).await;
        }
    }
}

/// Computes dimensions with the long edge capped at `max_edge`, preserving
/// aspect ratio, never upscaling, and using round-half-to-even to match Python.
pub fn fit_size(width: u32, height: u32, max_edge: u32) -> Result<(u32, u32), WinError> {
    if width == 0 || height == 0 || max_edge == 0 {
        return Err(WinError::Os(
            "fit_size dimensions and max_edge must be positive".into(),
        ));
    }
    let long_edge = width.max(height);
    if long_edge <= max_edge {
        return Ok((width, height));
    }
    let s = f64::from(max_edge) / f64::from(long_edge);
    let w = (f64::from(width) * s).round_ties_even().max(1.0) as u32;
    let h = (f64::from(height) * s).round_ties_even().max(1.0) as u32;
    Ok((w, h))
}

/// Pillow's exact fixed-point ITU-R BT.601 RGB -> L luminance conversion.
#[inline]
fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    ((u32::from(r) * 19_595 + u32::from(g) * 38_470 + u32::from(b) * 7_471 + 0x8000) >> 16) as u8
}

/// Packed 8-bit grayscale image (`width * height` bytes, row-major).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl GrayImage {
    /// Creates a [`GrayImage`] after validating `data.len() == width * height`.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, WinError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| WinError::Os("grayscale frame dimensions overflow".into()))?;
        if data.len() != expected {
            return Err(WinError::Os(format!(
                "grayscale byte length mismatch: expected {expected}, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Creates a solid `width x height` grayscale image filled with `value`.
    pub fn solid(width: u32, height: u32, value: u8) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            data: vec![value; len],
        }
    }

    /// Converts packed 24-bit `RGB888` pixels into grayscale luminance.
    pub fn from_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Self, WinError> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| WinError::Os("RGB frame dimensions overflow".into()))?;
        let expected = pixels
            .checked_mul(3)
            .ok_or_else(|| WinError::Os("RGB frame byte length overflow".into()))?;
        if rgb.len() != expected {
            return Err(WinError::Os(format!(
                "RGB byte length mismatch: expected {expected}, got {}",
                rgb.len()
            )));
        }
        let mut data = Vec::with_capacity(pixels);
        for px in rgb.as_chunks::<3>().0 {
            data.push(rgb_to_luma(px[0], px[1], px[2]));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Converts packed 32-bit `RGBA8888` pixels into grayscale luminance.
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Self, WinError> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| WinError::Os("RGBA frame dimensions overflow".into()))?;
        let expected = pixels
            .checked_mul(4)
            .ok_or_else(|| WinError::Os("RGBA frame byte length overflow".into()))?;
        if rgba.len() != expected {
            return Err(WinError::Os(format!(
                "RGBA byte length mismatch: expected {expected}, got {}",
                rgba.len()
            )));
        }
        let mut data = Vec::with_capacity(pixels);
        for px in rgba.as_chunks::<4>().0 {
            data.push(rgb_to_luma(px[0], px[1], px[2]));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Converts packed 32-bit `BGRA8888` pixels into grayscale luminance.
    pub fn from_bgra(width: u32, height: u32, bgra: &[u8]) -> Result<Self, WinError> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| WinError::Os("BGRA frame dimensions overflow".into()))?;
        let expected = pixels
            .checked_mul(4)
            .ok_or_else(|| WinError::Os("BGRA frame byte length overflow".into()))?;
        if bgra.len() != expected {
            return Err(WinError::Os(format!(
                "BGRA byte length mismatch: expected {expected}, got {}",
                bgra.len()
            )));
        }
        let mut data = Vec::with_capacity(pixels);
        for px in bgra.as_chunks::<4>().0 {
            data.push(rgb_to_luma(px[2], px[1], px[0]));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Resizes using bilinear interpolation with pixel-center mapping
    /// (`src = (dst + 0.5) * src_size / dst_size - 0.5`).
    pub fn resize_bilinear(&self, dst_w: u32, dst_h: u32) -> Self {
        if dst_w == 0 || dst_h == 0 || self.width == 0 || self.height == 0 {
            return Self {
                width: dst_w,
                height: dst_h,
                data: vec![0; (dst_w as usize).saturating_mul(dst_h as usize)],
            };
        }
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let max_x = (sw - 1) as f64;
        let max_y = (sh - 1) as f64;
        let scale_x = sw as f64 / dst_w as f64;
        let scale_y = sh as f64 / dst_h as f64;

        let mut x_samples = Vec::with_capacity(dst_w as usize);
        for dx in 0..dst_w {
            let sx = ((f64::from(dx) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            x_samples.push((x0, x1, sx - x0 as f64));
        }

        let mut data = Vec::with_capacity((dst_w as usize) * (dst_h as usize));
        for dy in 0..dst_h {
            let sy = ((f64::from(dy) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f64;
            let inv_fy = 1.0 - fy;
            let row0 = &self.data[y0 * sw..(y0 + 1) * sw];
            let row1 = &self.data[y1 * sw..(y1 + 1) * sw];

            for &(x0, x1, fx) in &x_samples {
                let inv_fx = 1.0 - fx;
                let top = f64::from(row0[x0]) * inv_fx + f64::from(row0[x1]) * fx;
                let bot = f64::from(row1[x0]) * inv_fx + f64::from(row1[x1]) * fx;
                let val = (top * inv_fy + bot * fy).round().clamp(0.0, 255.0) as u8;
                data.push(val);
            }
        }
        Self {
            width: dst_w,
            height: dst_h,
            data,
        }
    }

    /// Downscales so the longer edge is at most `max_edge`, never upscaling.
    pub fn downscale(&self, max_edge: u32) -> Result<Self, WinError> {
        let (w, h) = fit_size(self.width, self.height, max_edge)?;
        if w == self.width && h == self.height {
            return Ok(self.clone());
        }
        Ok(self.resize_bilinear(w, h))
    }

    /// Returns the `96x60` grayscale thumbnail used by [`ChangeGate`].
    pub fn thumbnail(&self) -> Self {
        self.resize_bilinear(THUMB_W, THUMB_H)
    }

    /// Box-reduces the image by `factor`, averaging each `factor x factor`
    /// cell (matching Pillow's `Image.reduce(factor)`).
    pub fn reduce_cells(&self, factor: u32) -> Self {
        if factor <= 1 || self.width == 0 || self.height == 0 {
            return self.clone();
        }
        let f = factor as usize;
        let sw = self.width as usize;
        let sh = self.height as usize;
        let dw = self.width.div_ceil(factor);
        let dh = self.height.div_ceil(factor);
        let mut data = Vec::with_capacity((dw as usize) * (dh as usize));

        for cy in 0..dh as usize {
            let y0 = cy * f;
            let y1 = (y0 + f).min(sh);
            for cx in 0..dw as usize {
                let x0 = cx * f;
                let x1 = (x0 + f).min(sw);
                let mut sum: u32 = 0;
                let mut count: u32 = 0;
                for y in y0..y1 {
                    let row = &self.data[y * sw + x0..y * sw + x1];
                    for &px in row {
                        sum += u32::from(px);
                    }
                    count += row.len() as u32;
                }
                data.push(((sum + count / 2) / count) as u8);
            }
        }
        Self {
            width: dw,
            height: dh,
            data,
        }
    }
}

/// Mean absolute difference of two grayscale thumbnails (`0.0..=255.0`).
/// Returns `255.0` when `a` is `None` or dimensions differ.
pub fn diff_score(a: Option<&GrayImage>, b: &GrayImage) -> f64 {
    let Some(a) = a else {
        return 255.0;
    };
    if a.width != b.width || a.height != b.height {
        return 255.0;
    }
    if b.data.is_empty() {
        return 0.0;
    }
    let sum: u64 = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&pa, &pb)| u64::from(pa.abs_diff(pb)))
        .sum();
    sum as f64 / b.data.len() as f64
}

fn max_abs_diff(a: &GrayImage, b: &GrayImage) -> u8 {
    a.data
        .iter()
        .zip(&b.data)
        .map(|(&pa, &pb)| pa.abs_diff(pb))
        .max()
        .unwrap_or(0)
}

/// Bounding box `[x, y, w, h]` around the pixels of `b` differing from `a` by
/// strictly more than `level`; returns `None` when none does (or sizes differ).
pub fn moved_rect(a: &GrayImage, b: &GrayImage, level: f64) -> Option<[u32; 4]> {
    if a.width != b.width || a.height != b.height || b.width == 0 || b.height == 0 {
        return None;
    }
    let w = b.width as usize;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for y in 0..b.height {
        let off = y as usize * w;
        let ra = &a.data[off..off + w];
        let rb = &b.data[off..off + w];
        for (x, (&pa, &pb)) in ra.iter().zip(rb).enumerate() {
            if f64::from(pa.abs_diff(pb)) > level {
                let xu = x as u32;
                if xu < min_x {
                    min_x = xu;
                }
                if xu > max_x {
                    max_x = xu;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
                found = true;
            }
        }
    }

    found.then(|| [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
}

/// Result returned by [`ChangeGate::check`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateDecision {
    /// Whether the frame should be kept (`changed || heartbeat`).
    pub keep: bool,
    /// Whether the frame visually changed.
    pub changed: bool,
    /// Mean absolute difference of `96x60` grayscale thumbnails (`0.0..=255.0`).
    pub score: f64,
    /// Changed bounding box `[x, y, w, h]` when `changed`, else `None`.
    pub rect: Option<[u32; 4]>,
}

/// Decides whether to keep a captured frame based on visual difference or
/// elapsed heartbeat (mirrors `freefall/capture/gate.py::ChangeGate`).
///
/// Three checks, cheapest first:
/// 1. Same dimensions and byte-identical gray pixels (when `threshold > 0`):
///    no change, nothing else computed.
/// 2. New dimensions always count as a change; otherwise mean absolute
///    difference of a `96x60` thumbnail reaching `threshold` catches broad
///    changes.
/// 3. Otherwise, the largest `4x4` cell mean difference exceeding
///    `4.0 * threshold` catches small edits (typed character, checkbox, label),
///    suppressing changes that fit inside a [`CARET_W`] x [`CARET_H`] blinking
///    text caret.
#[derive(Debug, Clone)]
pub struct ChangeGate {
    pub threshold: f64,
    pub heartbeat_s: f64,
    pub last_thumb: Option<GrayImage>,
    pub last_kept_t: Option<f64>,
    pub rect: Option<[u32; 4]>,
    last_gray: Option<GrayImage>,
    last_cells: Option<GrayImage>,
}

impl Default for ChangeGate {
    fn default() -> Self {
        Self::new(DEFAULT_THRESHOLD, DEFAULT_HEARTBEAT_S)
    }
}

impl ChangeGate {
    /// Creates a new [`ChangeGate`] with the given thumbnail threshold and
    /// heartbeat interval (seconds).
    pub fn new(threshold: f64, heartbeat_s: f64) -> Self {
        Self {
            threshold,
            heartbeat_s,
            last_thumb: None,
            last_kept_t: None,
            rect: None,
            last_gray: None,
            last_cells: None,
        }
    }

    /// Clears stored baseline state while preserving `threshold` and `heartbeat_s`.
    pub fn reset(&mut self) {
        self.last_thumb = None;
        self.last_kept_t = None;
        self.rect = None;
        self.last_gray = None;
        self.last_cells = None;
    }

    /// Evaluates a grayscale frame captured at session time `t`.
    pub fn check(&mut self, gray: GrayImage, t: f64) -> GateDecision {
        let same_size = self
            .last_gray
            .as_ref()
            .is_some_and(|g| g.width == gray.width && g.height == gray.height);

        let score: f64;
        let mut changed: bool;
        let mut rect: Option<[u32; 4]> = None;
        let th: Option<GrayImage>;
        let mut cells: Option<GrayImage> = None;

        if same_size
            && self.threshold > 0.0
            && self.last_gray.as_ref().is_some_and(|g| g.data == gray.data)
        {
            score = 0.0;
            changed = false;
            th = None;
        } else {
            let thumb = gray.thumbnail();
            score = diff_score(self.last_thumb.as_ref(), &thumb);
            // A new size always counts, even when the thumbnails match (one
            // colour, or the same bytes transposed): it becomes the baseline,
            // so the next frame's cell check runs at the new size.
            changed = score >= self.threshold || !same_size;
            let local = LOCAL_PER_THRESHOLD * self.threshold;

            if changed {
                let full = [0, 0, gray.width, gray.height];
                if !same_size {
                    rect = Some(full);
                } else if let Some(last) = self.last_gray.as_ref() {
                    // threshold 0 keeps every frame: an identical one still has no area.
                    rect = moved_rect(last, &gray, local)
                        .or_else(|| (gray.data != last.data).then_some(full));
                }
            } else if same_size {
                if self.last_cells.is_none()
                    && let Some(last) = self.last_gray.as_ref()
                {
                    self.last_cells = Some(last.reduce_cells(CELL));
                }
                let cur_cells = gray.reduce_cells(CELL);
                if let (Some(last_cells), Some(last_gray)) =
                    (self.last_cells.as_ref(), self.last_gray.as_ref())
                    && f64::from(max_abs_diff(last_cells, &cur_cells)) > local
                {
                    let r = moved_rect(last_gray, &gray, local);
                    let caret = r.is_some_and(|[_, _, w, h]| w <= CARET_W && h <= CARET_H);
                    changed = !caret;
                    rect = r;
                }
                cells = Some(cur_cells);
            }
            th = Some(thumb);
        }

        let heartbeat = self
            .last_kept_t
            .is_none_or(|prev| (t - prev) >= self.heartbeat_s);
        let keep = changed || heartbeat;

        if keep {
            // An identical frame keeps the baseline it already matches.
            if let Some(thumb) = th {
                self.last_thumb = Some(thumb);
                self.last_gray = Some(gray);
                self.last_cells = cells;
            }
            self.last_kept_t = Some(t);
        }
        self.rect = if changed { rect } else { None };
        GateDecision {
            keep,
            changed,
            score,
            rect: self.rect,
        }
    }

    /// Evaluates a packed 24-bit `RGB888` frame captured at session time `t`.
    pub fn check_rgb(
        &mut self,
        width: u32,
        height: u32,
        rgb: &[u8],
        t: f64,
    ) -> Result<GateDecision, WinError> {
        Ok(self.check(GrayImage::from_rgb(width, height, rgb)?, t))
    }

    /// Evaluates a packed 32-bit `RGBA8888` frame captured at session time `t`.
    pub fn check_rgba(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        t: f64,
    ) -> Result<GateDecision, WinError> {
        Ok(self.check(GrayImage::from_rgba(width, height, rgba)?, t))
    }

    /// Evaluates a packed 32-bit `BGRA8888` frame captured at session time `t`.
    pub fn check_bgra(
        &mut self,
        width: u32,
        height: u32,
        bgra: &[u8],
        t: f64,
    ) -> Result<GateDecision, WinError> {
        Ok(self.check(GrayImage::from_bgra(width, height, bgra)?, t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assert_send_sync<T: Send + Sync>() {}

    fn frame(t: f64, changed: bool) -> RingFrame {
        let mut f = RingFrame::new(vec![0xff, 0xd8, 0xff], 16, 9, t);
        f.changed = changed;
        f
    }

    fn frame_with_meta(
        t: f64,
        changed: bool,
        captured: Option<f64>,
        client_ts: Option<f64>,
        meta_received: bool,
    ) -> RingFrame {
        let f = frame(t, changed);
        f.update_meta(|m| {
            m.captured = captured;
            m.client_ts = client_ts;
            m.meta_received = meta_received;
        });
        f
    }

    fn draw_rect(img: &mut GrayImage, x: u32, y: u32, w: u32, h: u32, value: u8) {
        for py in y..(y + h).min(img.height) {
            for px in x..(x + w).min(img.width) {
                img.data[py as usize * img.width as usize + px as usize] = value;
            }
        }
    }

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<FrameRing>();
        assert_send_sync::<RingFrame>();
        assert_send_sync::<FrameMeta>();
        assert_send_sync::<DisplayGeometry>();
        assert_send_sync::<GrayImage>();
        assert_send_sync::<ChangeGate>();
    }

    #[test]
    fn ring_push_evict_and_atomic_counters() {
        let ring = FrameRing::new(3);
        assert_eq!(ring.capacity(), 3);
        assert!(ring.is_empty());
        assert_eq!(ring.seq(), 0);
        assert_eq!(ring.changes(), 0);
        assert_eq!(ring.last_changed_t(), None);
        assert!(!ring.saw_meta());

        let f1 = ring.push(frame(1.0, true));
        let f2 = ring.push(frame(2.0, false));
        let f3 = ring.push(frame(3.0, true));
        let f4 = ring.push_with_seq(frame(4.0, false), 10);

        assert_eq!(f1.seq, 1);
        assert_eq!(f2.seq, 2);
        assert_eq!(f3.seq, 3);
        assert_eq!(f4.seq, 10);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.seq(), 10);
        assert_eq!(ring.changes(), 2);
        assert_eq!(ring.last_changed_t(), Some(3.0));

        assert!(ring.latest(0).is_empty());
        let last2: Vec<u64> = ring.latest(2).iter().map(|f| f.seq).collect();
        assert_eq!(last2, vec![3, 10]);
        assert_eq!(ring.try_latest(1).unwrap()[0].seq, 10);
        assert_eq!(ring.newest().unwrap().seq, 10);
        assert_eq!(ring.try_newest().unwrap().seq, 10);

        // f1 (t=1.0) was evicted, so changed_after(0.0) returns f3 (t=3.0).
        assert_eq!(ring.changed_after(0.0).unwrap().seq, 3);
        assert!(ring.changed_after(3.0).is_none());

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.seq(), 10);
        assert_eq!(ring.changes(), 2);
    }

    #[test]
    fn ring_zero_capacity_still_advances_counters() {
        let ring = FrameRing::new(0);
        let f = ring.push(frame_with_meta(1.5, true, Some(1.4), None, true));
        assert_eq!(f.seq, 1);
        assert!(ring.is_empty());
        assert!(ring.newest().is_none());
        assert_eq!(ring.seq(), 1);
        assert_eq!(ring.changes(), 1);
        assert_eq!(ring.last_changed_t(), Some(1.5));
        assert!(ring.saw_meta());
    }

    #[test]
    fn ring_from_captured_frame_preserves_privacy_flags() {
        let captured = CapturedFrame {
            width: 64,
            height: 32,
            jpeg_bytes: vec![1, 2, 3, 4],
            secure_desktop_active: true,
            is_private_mode: true,
        };
        let rf = RingFrame::from_captured_frame(captured, 2.5);
        assert_eq!(rf.mime(), "image/jpeg");
        assert_eq!(rf.width, 64);
        assert_eq!(rf.height, 32);
        let meta = rf.meta_snapshot();
        assert!(meta.secure_desktop_active);
        assert!(meta.is_private_mode);
    }

    #[test]
    fn finite_time_rejects_non_numbers_and_non_finite() {
        assert_eq!(finite_time(1.5), Some(1.5));
        assert_eq!(finite_time(f64::NAN), None);
        assert_eq!(finite_time(f64::INFINITY), None);
        assert_eq!(finite_time(f64::NEG_INFINITY), None);

        assert_eq!(finite_time_json(&json!(42)), Some(42.0));
        assert_eq!(finite_time_json(&json!(3.25)), Some(3.25));
        assert_eq!(finite_time_json(&json!(true)), None);
        assert_eq!(finite_time_json(&json!(false)), None);
        assert_eq!(finite_time_json(&json!("1.5")), None);
        assert_eq!(finite_time_json(&json!(null)), None);
    }

    #[test]
    fn shows_after_precedence_and_coarse_ties() {
        // Without client_t: compares arrival t.
        let f = frame_with_meta(2.0, true, Some(0.5), Some(0.5), true);
        assert!(shows_after(&f, 1.0, None));
        assert!(!shows_after(&f, 2.0, None));

        // With client_t and finite captured: captured wins even if t > ack.
        assert!(!shows_after(&f, 1.0, Some(0.5)));
        assert!(shows_after(&f, 10.0, Some(0.4)));

        // Non-finite captured falls through to client_ts; strict `<` preserves ties.
        let f2 = frame_with_meta(2.0, true, Some(f64::NAN), Some(5.0), true);
        assert!(!shows_after(&f2, 1.0, Some(5.1)));
        assert!(shows_after(&f2, 1.0, Some(5.0)));

        // Explicit JSON null `captured` counts as key present but non-finite.
        let f3 = frame(2.0, true);
        f3.update_meta(|m| {
            m.extra.insert("captured".into(), Value::Null);
        });
        assert!(f3.meta_snapshot().has_captured_key());
        assert_eq!(f3.meta_snapshot().finite_captured(), None);
        assert!(shows_after(&f3, 1.0, Some(5.0)));
    }

    #[tokio::test]
    async fn wait_first_and_wait_for_wake_on_push() {
        let ring = Arc::new(FrameRing::new(4));
        assert!(ring.wait_first(0.0).await.is_none());

        let r2 = Arc::clone(&ring);
        let producer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            r2.push(frame(1.0, false));
            r2.push(frame(2.0, true));
        });

        let found = ring
            .wait_for(|f| f.changed && f.t > 1.5, 1.0, None)
            .await
            .unwrap();
        assert_eq!(found.seq, 2);
        producer.await.unwrap();
    }

    #[tokio::test]
    async fn wait_for_poll_detects_in_place_update_without_notify() {
        let ring = Arc::new(FrameRing::new(4));
        let f = ring.push(frame(1.0, true));
        let f2 = Arc::clone(&f);
        let updater = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            f2.update_meta(|m| m.captured = Some(9.0));
        });

        let found = ring
            .wait_for(
                |fr| fr.meta_snapshot().finite_captured() == Some(9.0),
                1.0,
                Some(0.005),
            )
            .await
            .unwrap();
        assert_eq!(found.id, f.id);
        updater.await.unwrap();
    }

    #[tokio::test]
    async fn wait_next_after_handles_split_meta_and_legacy_grace() {
        // Split meta stream: waits for metadata rather than accepting bare JPEG.
        let ring = Arc::new(FrameRing::new(4));
        ring.push(frame_with_meta(0.5, true, Some(0.4), None, true));
        assert!(ring.saw_meta());
        let bare = ring.push(frame(1.5, false));
        let r2 = Arc::clone(&ring);
        let seq = bare.seq;
        let updater = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            r2.update_meta(seq, |m| {
                m.captured = Some(1.2);
                m.meta_received = true;
            });
        });

        let got = ring
            .wait_next_after(1, 1.0, 0.5, Some(1.0), Some(&bare))
            .await
            .unwrap();
        assert_eq!(got.seq, seq);
        updater.await.unwrap();

        // Legacy JPEG-only stream: waits META_GRACE_S, then accepts; accepted reuses grace.
        let legacy = FrameRing::new(4);
        let f = legacy.push(frame(2.0, false));
        let start = time::Instant::now();
        let got = legacy
            .wait_next_after(0, 1.0, 0.5, Some(1.0), None)
            .await
            .unwrap();
        assert_eq!(got.id, f.id);
        assert!(start.elapsed() >= Duration::from_millis(35));

        let reused = legacy
            .wait_next_after(0, 1.0, 0.0, Some(1.0), Some(&got))
            .await
            .unwrap();
        assert_eq!(reused.id, got.id);
    }

    #[tokio::test]
    async fn wait_change_after_rejects_late_pre_input_frame() {
        let ring = Arc::new(FrameRing::new(4));
        let late = ring.push(frame(1.5, true));
        let r2 = Arc::clone(&ring);
        let late_seq = late.seq;
        let updater = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            // Arrives after ack, but pixels were captured BEFORE client_t=2.0.
            r2.update_meta(late_seq, |m| {
                m.captured = Some(1.8);
                m.meta_received = true;
            });
            tokio::time::sleep(Duration::from_millis(10)).await;
            r2.push(frame_with_meta(1.6, true, Some(2.2), None, true));
        });

        let got = ring.wait_change_after(1.0, 0.5, Some(2.0)).await.unwrap();
        assert_eq!(got.meta_snapshot().finite_captured(), Some(2.2));
        updater.await.unwrap();

        // Legacy frame with no metadata resolves after META_GRACE_S.
        let legacy = FrameRing::new(4);
        let f = legacy.push(frame(2.0, true));
        let start = time::Instant::now();
        let got = legacy.wait_change_after(1.0, 0.5, Some(1.0)).await.unwrap();
        assert_eq!(got.id, f.id);
        assert!(start.elapsed() >= Duration::from_millis(35));
    }

    #[test]
    fn fit_size_validation_and_rounding() {
        assert!(fit_size(0, 100, 1280).is_err());
        assert!(fit_size(100, 0, 1280).is_err());
        assert!(fit_size(100, 100, 0).is_err());

        // Never upscales.
        assert_eq!(fit_size(800, 600, 1280).unwrap(), (800, 600));
        // Landscape & portrait.
        assert_eq!(fit_size(2560, 1440, 1280).unwrap(), (1280, 720));
        assert_eq!(fit_size(1440, 2560, 1280).unwrap(), (720, 1280));
        // Extreme aspect clamps short side to 1.
        assert_eq!(fit_size(10_000, 1, 100).unwrap(), (100, 1));
        // Round-half-to-even (matches Python round): 5 * (1 / 2) = 2.5 -> 2.
        assert_eq!(fit_size(10, 5, 5).unwrap(), (5, 2));
    }

    #[test]
    fn gray_image_conversions_resize_and_reduce() {
        let rgb = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let rgba = vec![
            255, 0, 0, 128, 0, 255, 0, 128, 0, 0, 255, 128, 255, 255, 255, 255,
        ];
        let bgra = vec![
            0, 0, 255, 128, 0, 255, 0, 128, 255, 0, 0, 128, 255, 255, 255, 255,
        ];
        let g_rgb = GrayImage::from_rgb(2, 2, &rgb).unwrap();
        let g_rgba = GrayImage::from_rgba(2, 2, &rgba).unwrap();
        let g_bgra = GrayImage::from_bgra(2, 2, &bgra).unwrap();
        assert_eq!(g_rgb, g_rgba);
        assert_eq!(g_rgb, g_bgra);
        assert_eq!(g_rgb.data[3], 255);
        assert!(GrayImage::from_rgb(2, 2, &[0u8; 3]).is_err());

        // Non-multiple-of-4 reduce_cells: 5x5 -> 2x2.
        let mut img = GrayImage::solid(5, 5, 0);
        img.data[4 * 5 + 4] = 100;
        let reduced = img.reduce_cells(4);
        assert_eq!((reduced.width, reduced.height), (2, 2));
        assert_eq!(reduced.data, vec![0, 0, 0, 100]);

        let down = GrayImage::solid(200, 100, 77).downscale(100).unwrap();
        assert_eq!((down.width, down.height), (100, 50));
        assert!(down.data.iter().all(|&p| p == 77));
    }

    #[test]
    fn diff_score_and_moved_rect_boundaries() {
        let a = GrayImage::solid(16, 16, 10);
        let mut b = GrayImage::solid(16, 16, 10);
        assert_eq!(diff_score(None, &a), 255.0);
        assert_eq!(diff_score(Some(&a), &b), 0.0);
        assert_eq!(diff_score(Some(&a), &GrayImage::solid(8, 8, 10)), 255.0);
        assert_eq!(moved_rect(&a, &b, 6.0), None);

        // Diff == level is excluded; diff > level is included.
        b.data[0] = 16; // diff = 6 == 6.0
        assert_eq!(moved_rect(&a, &b, 6.0), None);
        b.data[3 * 16 + 5] = 17; // diff = 7 > 6.0
        b.data[7 * 16 + 9] = 20; // diff = 10 > 6.0
        assert_eq!(moved_rect(&a, &b, 6.0), Some([5, 3, 5, 5]));
    }

    #[test]
    fn change_gate_idle_heartbeat_size_caret_and_local_edits() {
        let mut gate = ChangeGate::new(1.5, 2.0);
        let base = GrayImage::solid(128, 80, 20);

        // First frame: kept, changed, full rect.
        let d0 = gate.check(base.clone(), 0.0);
        assert!(d0.keep && d0.changed);
        assert_eq!(d0.score, 255.0);
        assert_eq!(d0.rect, Some([0, 0, 128, 80]));

        // Identical screen before heartbeat: skipped.
        let d1 = gate.check(base.clone(), 1.0);
        assert!(!d1.keep && !d1.changed);
        assert_eq!(d1.score, 0.0);
        assert_eq!(d1.rect, None);

        // Identical screen at heartbeat: kept, unchanged, empty rect.
        let d2 = gate.check(base.clone(), 2.0);
        assert!(d2.keep && !d2.changed);
        assert_eq!(d2.rect, None);

        // Blinking caret (2x20 <= 4x48) is suppressed as no change.
        let mut caret = base.clone();
        draw_rect(&mut caret, 40, 20, 2, 20, 250);
        let d3 = gate.check(caret, 2.5);
        assert!(!d3.keep && !d3.changed);
        assert_eq!(d3.rect, None);

        // Small typed character (6x10: wider than CARET_W) triggers local change.
        let mut typed = base.clone();
        draw_rect(&mut typed, 40, 20, 6, 10, 250);
        let d4 = gate.check(typed.clone(), 2.6);
        assert!(d4.keep && d4.changed);
        assert_eq!(d4.rect, Some([40, 20, 6, 10]));

        // Thin horizontal progress bar (20x2) counts as change.
        let mut bar = typed.clone();
        draw_rect(&mut bar, 10, 60, 20, 2, 250);
        let d5 = gate.check(bar.clone(), 2.7);
        assert!(d5.keep && d5.changed);
        assert_eq!(d5.rect, Some([10, 60, 20, 2]));

        // Tall vertical line (2x50 > CARET_H, subtle diff to stay under
        // thumbnail threshold) counts as a local change.
        let mut vline = bar.clone();
        draw_rect(&mut vline, 80, 10, 2, 50, 40);
        let d6 = gate.check(vline, 2.8);
        assert!(d6.keep && d6.changed);
        assert_eq!(d6.rect, Some([80, 10, 2, 50]));

        // Size change always counts, even for identical solid color.
        let resized = GrayImage::solid(64, 40, 20);
        let d7 = gate.check(resized, 2.9);
        assert!(d7.keep && d7.changed);
        assert_eq!(d7.rect, Some([0, 0, 64, 40]));

        // threshold == 0 keeps identical frames with empty rect.
        let mut zero_gate = ChangeGate::new(0.0, 2.0);
        assert!(zero_gate.check(base.clone(), 0.0).changed);
        let dz = zero_gate.check(base, 0.1);
        assert!(dz.keep && dz.changed);
        assert_eq!(dz.rect, None);

        gate.reset();
        assert!(gate.last_thumb.is_none());
        assert!(gate.last_kept_t.is_none());
        assert!(gate.rect.is_none());
    }
}
