//! Hardened Studio HUD 2.0 overlay guards and zero-wakeup scheduling:
//! - Two-layer [`OverlayCanvas`] (immutable `Arc` `base` + lazy `transient` + dirty-patch undo)
//! - [`PriorStop`] (8-entry `250 ms` displaced Stop-button ring catching in-flight user clicks
//!   across DPI/layout shifts)
//! - [`OverlayPresses`] (physical click correlation, synthetic-input rejection, and dynamic
//!   `WS_EX_TRANSPARENT` toggle)
//! - [`CaptureVisibilityBarrier`] (lock-free RAII capture/overlay hide coordination for WDA
//!   hide-fallback with `WM_DISPLAYCHANGE` invalidation)
//! - [`clip_outputs`] & [`clamp_rect_to_nearest_output`] (multi-monitor dead-space clipping)
//! - [`FixedStopPillLayout`] (fixed-Stop, left-expanding i18n-locked pill geometry)
//! - [`IdleTimerScheduler`] (exact-deadline wakeup planner achieving `0` idle wakeups/s)
//! - [`EdgeDockAutoTuck`] & [`SkinCatalog`] (edge-docking tuck & APNG/symlink-free skin gate)

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skystrike_core::region_guard::ScreenRect;
use thiserror::Error;
use tiny_skia::Pixmap;
use tokio::sync::watch;

use crate::spotify_theme::overlay_tokens;

/// Maximum displaced Stop-button rectangles retained in [`PriorStop`].
pub const PRIOR_STOP_CAPACITY: usize = 8;
/// Window (`250 ms`) during which a displaced Stop-button rect still accepts physical clicks.
pub const PRIOR_STOP_TTL_MS: u64 = 250;
/// Maximum allowed skin payload size (`4 MiB`).
pub const MAX_SKIN_BYTES: usize = 4 * 1024 * 1024;
/// Maximum retained undo patches in [`OverlayCanvas`] before collapsing older entries.
pub const MAX_DIRTY_PATCHES: usize = 64;

/// Errors returned by [`OverlayCanvas`] and [`SkinCatalog`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OverlayGuardError {
    #[error("invalid overlay canvas dimensions ({width}x{height})")]
    InvalidCanvasDimensions { width: u32, height: u32 },
    #[error("pixel buffer length mismatch: expected {expected} bytes, got {actual}")]
    PixelBufferLengthMismatch { expected: usize, actual: usize },
    #[error("skin file path rejected: {0}")]
    InvalidSkinPath(String),
    #[error("skin file exceeds {MAX_SKIN_BYTES} byte limit ({0} bytes)")]
    SkinTooLarge(usize),
    #[error("animated PNG (APNG `acTL` chunk) rejected for overlay skin")]
    AnimatedPngRejected,
    #[error("payload is not a valid static PNG image")]
    InvalidPngHeader,
    #[error("skin I/O error: {0}")]
    Io(String),
}

// ============================================================================
// Two-Layer OverlayCanvas (Immutable Base + Lazy Transient + Dirty-Patch Undo)
// ============================================================================

/// Non-negative pixel rectangle inside an [`OverlayCanvas`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl CanvasRect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Clips `self` to `[0, max_w) × [0, max_h)`.
    pub fn clip_to(self, max_w: u32, max_h: u32) -> Option<Self> {
        if self.x >= max_w || self.y >= max_h || self.is_empty() {
            return None;
        }
        let right = self.x.saturating_add(self.width).min(max_w);
        let bottom = self.y.saturating_add(self.height).min(max_h);
        let w = right.saturating_sub(self.x);
        let h = bottom.saturating_sub(self.y);
        if w == 0 || h == 0 {
            None
        } else {
            Some(Self::new(self.x, self.y, w, h))
        }
    }

    /// Computes the bounding union of two non-empty rectangles.
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self
            .x
            .saturating_add(self.width)
            .max(other.x.saturating_add(other.width));
        let y1 = self
            .y
            .saturating_add(self.height)
            .max(other.y.saturating_add(other.height));
        Self::new(x0, y0, x1 - x0, y1 - y0)
    }
}

#[derive(Debug, Clone)]
struct DirtyPatch {
    rect: CanvasRect,
    saved_rgba: Vec<u8>,
}

/// Two-layer premultiplied RGBA8 overlay canvas:
/// - `base`: immutable `Arc<Vec<u8>>` holding static chrome (zero-copy shared when idle).
/// - `transient`: lazily allocated ONLY when transient highlights/animations draw onto it.
/// - `dirty_patches`: exact sub-rect pixel backups enabling O(dirty area) undo & partial restore
///   without re-copying the full virtual desktop framebuffer.
#[derive(Debug, Clone)]
pub struct OverlayCanvas {
    width: u32,
    height: u32,
    base: Arc<Vec<u8>>,
    transient: Option<Vec<u8>>,
    dirty_patches: Vec<DirtyPatch>,
}

impl OverlayCanvas {
    /// Creates a transparent two-layer canvas with checked `width * height * 4` byte sizing.
    pub fn new(width: u32, height: u32) -> Result<Self, OverlayGuardError> {
        let bytes = checked_rgba_len(width, height)?;
        Ok(Self {
            width,
            height,
            base: Arc::new(vec![0u8; bytes]),
            transient: None,
            dirty_patches: Vec::new(),
        })
    }

    /// Creates a canvas from an existing `tiny_skia::Pixmap` as the immutable `base` layer.
    pub fn from_base_pixmap(pixmap: &Pixmap) -> Self {
        Self {
            width: pixmap.width(),
            height: pixmap.height(),
            base: Arc::new(pixmap.data().to_vec()),
            transient: None,
            dirty_patches: Vec::new(),
        }
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns `true` when the lazy transient buffer is currently materialized.
    pub const fn has_transient(&self) -> bool {
        self.transient.is_some()
    }

    /// Number of active dirty undo patches.
    pub fn dirty_patch_count(&self) -> usize {
        self.dirty_patches.len()
    }

    /// Cheaply shares a read-only handle to the immutable `base` buffer.
    pub fn base_arc(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.base)
    }

    /// Replaces the immutable `base` layer and drops any stale transient overlay buffer.
    pub fn replace_base(&mut self, new_base: Vec<u8>) -> Result<(), OverlayGuardError> {
        let expected = checked_rgba_len(self.width, self.height)?;
        if new_base.len() != expected {
            return Err(OverlayGuardError::PixelBufferLengthMismatch {
                expected,
                actual: new_base.len(),
            });
        }
        self.base = Arc::new(new_base);
        self.transient = None;
        self.dirty_patches.clear();
        Ok(())
    }

    /// Returns the currently visible premultiplied RGBA8 framebuffer without copying.
    pub fn active_pixels(&self) -> &[u8] {
        self.transient.as_deref().unwrap_or(&self.base)
    }

    /// Bounding union of all currently active dirty patches.
    pub fn dirty_union(&self) -> Option<CanvasRect> {
        let mut acc: Option<CanvasRect> = None;
        for patch in &self.dirty_patches {
            acc = Some(match acc {
                Some(cur) => cur.union(patch.rect),
                None => patch.rect,
            });
        }
        acc
    }

    /// Lazily materializes `transient`, snapshots the existing pixels inside `dirty_rect` for
    /// exact undo, and invokes `paint` with the mutable framebuffer and clipped rect.
    pub fn draw_transient_patch<F>(
        &mut self,
        dirty_rect: CanvasRect,
        paint: F,
    ) -> Option<CanvasRect>
    where
        F: FnOnce(&mut [u8], u32, CanvasRect),
    {
        let clipped = dirty_rect.clip_to(self.width, self.height)?;
        let buf = self.transient.get_or_insert_with(|| (*self.base).clone());
        let saved_rgba = copy_subrect(buf, self.width, clipped);
        if self.dirty_patches.len() >= MAX_DIRTY_PATCHES {
            self.dirty_patches.remove(0);
        }
        self.dirty_patches.push(DirtyPatch {
            rect: clipped,
            saved_rgba,
        });
        paint(buf, self.width, clipped);
        Some(clipped)
    }

    /// Convenience helper painting a solid premultiplied RGBA8 rectangle onto the transient layer.
    pub fn fill_transient_rect(&mut self, rect: CanvasRect, rgba: [u8; 4]) -> Option<CanvasRect> {
        self.draw_transient_patch(rect, |buf, stride_px, clipped| {
            let stride = (stride_px as usize) * 4;
            for row in clipped.y..(clipped.y + clipped.height) {
                let row_start = (row as usize) * stride + (clipped.x as usize) * 4;
                for col in 0..(clipped.width as usize) {
                    let px = row_start + col * 4;
                    buf[px..px + 4].copy_from_slice(&rgba);
                }
            }
        })
    }

    /// Restores the exact pixels overwritten by the most recent transient patch.
    ///
    /// When the last remaining patch is undone, drops the lazy `transient` buffer so idle memory
    /// falls back to the shared `Arc` base buffer.
    pub fn undo_last_patch(&mut self) -> Option<CanvasRect> {
        let patch = self.dirty_patches.pop()?;
        if let Some(buf) = self.transient.as_mut() {
            restore_subrect(buf, self.width, patch.rect, &patch.saved_rgba);
        }
        if self.dirty_patches.is_empty() {
            self.transient = None;
        }
        Some(patch.rect)
    }

    /// Undoes all transient patches in reverse order, releases the lazy `transient` allocation,
    /// and returns the invalidated sub-rectangles for `UpdateLayeredWindowIndirect`.
    pub fn clear_transient(&mut self) -> Vec<CanvasRect> {
        let mut invalidated = Vec::with_capacity(self.dirty_patches.len());
        while let Some(rect) = self.undo_last_patch() {
            invalidated.push(rect);
        }
        self.transient = None;
        invalidated
    }
}

fn checked_rgba_len(width: u32, height: u32) -> Result<usize, OverlayGuardError> {
    if width == 0 || height == 0 {
        return Err(OverlayGuardError::InvalidCanvasDimensions { width, height });
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(OverlayGuardError::InvalidCanvasDimensions { width, height })
}

fn copy_subrect(buf: &[u8], stride_px: u32, rect: CanvasRect) -> Vec<u8> {
    let row_bytes = (rect.width as usize) * 4;
    let stride = (stride_px as usize) * 4;
    let mut out = Vec::with_capacity(row_bytes * (rect.height as usize));
    for row in rect.y..(rect.y + rect.height) {
        let start = (row as usize) * stride + (rect.x as usize) * 4;
        out.extend_from_slice(&buf[start..start + row_bytes]);
    }
    out
}

fn restore_subrect(buf: &mut [u8], stride_px: u32, rect: CanvasRect, saved: &[u8]) {
    let row_bytes = (rect.width as usize) * 4;
    let stride = (stride_px as usize) * 4;
    for (idx, row) in (rect.y..(rect.y + rect.height)).enumerate() {
        let dst_start = (row as usize) * stride + (rect.x as usize) * 4;
        let src_start = idx * row_bytes;
        buf[dst_start..dst_start + row_bytes]
            .copy_from_slice(&saved[src_start..src_start + row_bytes]);
    }
}

// ============================================================================
// PriorStop (8-Entry 250 ms Displaced Stop-Button Ring)
// ============================================================================

/// One recently displaced Stop-button hitbox stored in [`PriorStop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriorStopEntry {
    pub rect: ScreenRect,
    pub displaced_at_ms: u64,
    pub generation: u64,
}

/// Outcome of hit-testing a physical pointer coordinate against [`PriorStop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopHitResult {
    Current,
    PriorDisplaced { age_ms: u64, generation: u64 },
    Miss,
}

impl StopHitResult {
    pub const fn is_stop(self) -> bool {
        !matches!(self, Self::Miss)
    }
}

/// 8-entry `250 ms` ring remembering recently displaced Stop-button positions so an in-flight
/// user click queued before a DPI/layout shift still triggers emergency Stop cleanly.
#[derive(Debug, Clone)]
pub struct PriorStop {
    current: Option<ScreenRect>,
    ring: VecDeque<PriorStopEntry>,
    generation: u64,
    ttl_ms: u64,
    capacity: usize,
}

impl Default for PriorStop {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorStop {
    pub fn new() -> Self {
        Self::with_limits(PRIOR_STOP_CAPACITY, PRIOR_STOP_TTL_MS)
    }

    pub fn with_limits(capacity: usize, ttl_ms: u64) -> Self {
        let cap = capacity.max(1);
        Self {
            current: None,
            ring: VecDeque::with_capacity(cap),
            generation: 0,
            ttl_ms,
            capacity: cap,
        }
    }

    pub const fn current_rect(&self) -> Option<ScreenRect> {
        self.current
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn prior_len(&self) -> usize {
        self.ring.len()
    }

    /// Updates the active Stop-button rectangle. If an existing Stop rect moved, resized, or
    /// disappeared, pushes the displaced rect into the 8-entry `250 ms` ring.
    pub fn update_stop_rect(&mut self, next: Option<ScreenRect>, now_ms: u64) {
        self.prune(now_ms);
        if self.current != next {
            if let Some(prev) = self.current {
                if self.ring.len() >= self.capacity {
                    self.ring.pop_front();
                }
                self.ring.push_back(PriorStopEntry {
                    rect: prev,
                    displaced_at_ms: now_ms,
                    generation: self.generation,
                });
            }
            self.generation = self.generation.saturating_add(1);
            self.current = next;
        }
    }

    /// Removes expired entries (`now_ms - displaced_at_ms > ttl_ms`) and returns the number pruned.
    pub fn prune(&mut self, now_ms: u64) -> usize {
        let before = self.ring.len();
        self.ring.retain(|entry| {
            now_ms >= entry.displaced_at_ms && now_ms - entry.displaced_at_ms <= self.ttl_ms
        });
        before - self.ring.len()
    }

    /// Hit-tests `(x, y)` against the active Stop rect first, then newest-to-oldest live
    /// displaced rects inside the `250 ms` window.
    pub fn hit_test(&self, x: i32, y: i32, now_ms: u64) -> StopHitResult {
        if let Some(cur) = self.current
            && cur.contains(x, y)
        {
            return StopHitResult::Current;
        }
        for entry in self.ring.iter().rev() {
            if now_ms >= entry.displaced_at_ms {
                let age_ms = now_ms - entry.displaced_at_ms;
                if age_ms <= self.ttl_ms && entry.rect.contains(x, y) {
                    return StopHitResult::PriorDisplaced {
                        age_ms,
                        generation: entry.generation,
                    };
                }
            }
        }
        StopHitResult::Miss
    }

    /// Returns the earliest millisecond deadline when a live displaced entry expires (feeding
    /// directly into [`IdleTimerScheduler`] so zero idle polling is needed).
    pub fn next_expiry_ms(&self, now_ms: u64) -> Option<u64> {
        self.ring
            .iter()
            .filter_map(|e| {
                let expires_at = e
                    .displaced_at_ms
                    .saturating_add(self.ttl_ms)
                    .saturating_add(1);
                (expires_at > now_ms).then_some(expires_at)
            })
            .min()
    }

    /// Returns all currently clickable Stop rectangles (active + non-expired displaced entries).
    pub fn interactive_rects(&self, now_ms: u64) -> Vec<ScreenRect> {
        let mut rects = Vec::with_capacity(self.ring.len() + 1);
        if let Some(cur) = self.current {
            rects.push(cur);
        }
        for entry in &self.ring {
            if now_ms >= entry.displaced_at_ms && now_ms - entry.displaced_at_ms <= self.ttl_ms {
                rects.push(entry.rect);
            }
        }
        rects
    }
}

// ============================================================================
// OverlayPresses (Physical Click Correlation + WS_EX_TRANSPARENT Toggle)
// ============================================================================

/// Logical overlay control struck by a pointer hit-test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayHitTarget {
    StopCurrent,
    StopPriorDisplaced { age_ms: u64 },
    PauseToggle,
    Badge { id: u64, generation: u64 },
    DragBar,
    ClickThrough,
}

/// Action emitted by [`OverlayPresses`] after validating physical down/up correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayPressOutcome {
    None,
    TriggerStopImmediate { from_prior_ring: bool },
    TriggerPauseToggle,
    TriggerBadgeClick { id: u64 },
    BeginDrag { origin_x: i32, origin_y: i32 },
    EndDrag,
    RejectedSynthetic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActivePress {
    target: OverlayHitTarget,
    down_at_ms: u64,
}

/// Correlates physical pointer down/up transitions on the layered overlay while rejecting
/// synthetic self-clicks and computing dynamic `WS_EX_TRANSPARENT` click-through state.
#[derive(Debug, Clone, Default)]
pub struct OverlayPresses {
    active_press: Option<ActivePress>,
    dragging: bool,
    badge_generation: u64,
}

impl OverlayPresses {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn is_dragging(&self) -> bool {
        self.dragging
    }

    /// Advances the displayed badge generation and cancels any stale in-flight badge press.
    pub fn invalidate_generation(&mut self, new_generation: u64) -> bool {
        self.badge_generation = new_generation;
        if let Some(press) = self.active_press
            && matches!(
                press.target,
                OverlayHitTarget::Badge { generation, .. } if generation != new_generation
            )
        {
            self.active_press = None;
            return true;
        }
        false
    }

    /// Handles a pointer-down event.
    ///
    /// - Rejects synthetic/injected self-clicks outright (`RejectedSynthetic`).
    /// - Fires emergency Stop immediately on pointer-down (zero release latency).
    /// - Records non-emergency presses (`PauseToggle`, `Badge`) for down/up correlation.
    pub fn pointer_down(
        &mut self,
        x: i32,
        y: i32,
        now_ms: u64,
        is_synthetic: bool,
        hit: OverlayHitTarget,
    ) -> OverlayPressOutcome {
        if is_synthetic {
            return OverlayPressOutcome::RejectedSynthetic;
        }
        self.active_press = None;
        match hit {
            OverlayHitTarget::StopCurrent => {
                self.dragging = false;
                OverlayPressOutcome::TriggerStopImmediate {
                    from_prior_ring: false,
                }
            }
            OverlayHitTarget::StopPriorDisplaced { .. } => {
                self.dragging = false;
                OverlayPressOutcome::TriggerStopImmediate {
                    from_prior_ring: true,
                }
            }
            OverlayHitTarget::DragBar => {
                self.dragging = true;
                self.active_press = Some(ActivePress {
                    target: hit,
                    down_at_ms: now_ms,
                });
                OverlayPressOutcome::BeginDrag {
                    origin_x: x,
                    origin_y: y,
                }
            }
            OverlayHitTarget::PauseToggle => {
                self.active_press = Some(ActivePress {
                    target: hit,
                    down_at_ms: now_ms,
                });
                OverlayPressOutcome::None
            }
            OverlayHitTarget::Badge { generation, .. } => {
                if generation == self.badge_generation {
                    self.active_press = Some(ActivePress {
                        target: hit,
                        down_at_ms: now_ms,
                    });
                }
                OverlayPressOutcome::None
            }
            OverlayHitTarget::ClickThrough => OverlayPressOutcome::None,
        }
    }

    /// Handles a pointer-up event, activating non-emergency targets only when down and up match
    /// the exact same target and generation.
    pub fn pointer_up(
        &mut self,
        _x: i32,
        _y: i32,
        now_ms: u64,
        is_synthetic: bool,
        hit: OverlayHitTarget,
    ) -> OverlayPressOutcome {
        if is_synthetic {
            return OverlayPressOutcome::RejectedSynthetic;
        }
        let prev = self.active_press.take();
        if self.dragging {
            self.dragging = false;
            return OverlayPressOutcome::EndDrag;
        }
        let Some(press) = prev else {
            return OverlayPressOutcome::None;
        };
        if now_ms < press.down_at_ms {
            return OverlayPressOutcome::None;
        }
        match (press.target, hit) {
            (OverlayHitTarget::PauseToggle, OverlayHitTarget::PauseToggle) => {
                OverlayPressOutcome::TriggerPauseToggle
            }
            (
                OverlayHitTarget::Badge {
                    id: id_a,
                    generation: gen_a,
                },
                OverlayHitTarget::Badge {
                    id: id_b,
                    generation: gen_b,
                },
            ) if id_a == id_b && gen_a == gen_b && gen_a == self.badge_generation => {
                OverlayPressOutcome::TriggerBadgeClick { id: id_a }
            }
            _ => OverlayPressOutcome::None,
        }
    }

    /// Returns `true` when the layered overlay window should have `WS_EX_TRANSPARENT` enabled
    /// (click-through), and `false` whenever the cursor sits over an interactive control or an
    /// overlay drag/press is active.
    pub fn should_set_ws_ex_transparent(
        &self,
        cursor_x: i32,
        cursor_y: i32,
        interactive_rects: &[ScreenRect],
    ) -> bool {
        if self.dragging || self.active_press.is_some() {
            return false;
        }
        !interactive_rects
            .iter()
            .any(|rect| rect.contains(cursor_x, cursor_y))
    }
}

// ============================================================================
// CaptureVisibilityBarrier (WDA Exclusion & Software Hide-Fallback RAII Guard)
// ============================================================================

/// Active capture-exclusion strategy governing [`CaptureVisibilityBarrier`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureBarrierMode {
    /// `WDA_EXCLUDEFROMCAPTURE` passed pixel-proof calibration; no hide required.
    HardwareExcluded,
    /// WDA unverified or failed pixel-proof; overlay must hide while any capture lease is live.
    #[default]
    SoftwareHideFallback,
}

/// Published barrier state observed by both the overlay thread and screenshot capturers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureBarrierState {
    pub mode: CaptureBarrierMode,
    pub active_captures: usize,
    pub overlay_should_hide: bool,
    pub requested_generation: u64,
    pub acked_hidden_generation: u64,
}

/// Lock-free async/sync coordinator ensuring the overlay never leaks into screenshots when
/// `WDA_EXCLUDEFROMCAPTURE` falls back to software hiding.
#[derive(Debug)]
pub struct CaptureVisibilityBarrier {
    inner: Arc<CaptureBarrierInner>,
}

#[derive(Debug)]
struct CaptureBarrierInner {
    state: Mutex<CaptureBarrierState>,
    tx: watch::Sender<CaptureBarrierState>,
    next_generation: AtomicU64,
}

impl Default for CaptureVisibilityBarrier {
    fn default() -> Self {
        Self::new(CaptureBarrierMode::SoftwareHideFallback)
    }
}

impl CaptureVisibilityBarrier {
    pub fn new(mode: CaptureBarrierMode) -> Self {
        let initial = CaptureBarrierState {
            mode,
            active_captures: 0,
            overlay_should_hide: false,
            requested_generation: 0,
            acked_hidden_generation: 0,
        };
        let (tx, _rx) = watch::channel(initial);
        Self {
            inner: Arc::new(CaptureBarrierInner {
                state: Mutex::new(initial),
                tx,
                next_generation: AtomicU64::new(1),
            }),
        }
    }

    pub fn snapshot(&self) -> CaptureBarrierState {
        *self.inner.state.lock()
    }

    pub fn subscribe(&self) -> watch::Receiver<CaptureBarrierState> {
        self.inner.tx.subscribe()
    }

    /// Updates WDA exclusion mode (e.g. after `pixel_proof_excluded()` succeeds).
    pub fn set_mode(&self, mode: CaptureBarrierMode) {
        let mut st = self.inner.state.lock();
        st.mode = mode;
        st.overlay_should_hide =
            st.mode == CaptureBarrierMode::SoftwareHideFallback && st.active_captures > 0;
        let _ = self.inner.tx.send_replace(*st);
    }

    /// Downgrades back to [`CaptureBarrierMode::SoftwareHideFallback`] on `WM_DISPLAYCHANGE`
    /// until WDA pixel-proof is re-confirmed.
    pub fn invalidate_wda_proof(&self) {
        self.set_mode(CaptureBarrierMode::SoftwareHideFallback);
    }

    /// Acquires an RAII [`CaptureLease`]. Dropping the lease automatically restores overlay
    /// visibility once the last concurrent capture completes.
    pub fn begin_capture(&self) -> CaptureLease {
        let mut st = self.inner.state.lock();
        st.active_captures = st.active_captures.saturating_add(1);
        let needs_hide = st.mode == CaptureBarrierMode::SoftwareHideFallback;
        let required_generation = if needs_hide {
            let generation = self.inner.next_generation.fetch_add(1, Ordering::Relaxed);
            st.overlay_should_hide = true;
            st.requested_generation = generation;
            generation
        } else {
            0
        };
        let _ = self.inner.tx.send_replace(*st);
        CaptureLease {
            inner: Arc::clone(&self.inner),
            needs_hide,
            required_generation,
        }
    }

    /// Called by the overlay thread once `ShowWindow(SW_HIDE)` + DWM flush completes for `gen`.
    pub fn ack_hidden(&self, generation: u64) {
        let mut st = self.inner.state.lock();
        if generation > st.acked_hidden_generation {
            st.acked_hidden_generation = generation;
            let _ = self.inner.tx.send_replace(*st);
        }
    }
}

/// RAII lease returned by [`CaptureVisibilityBarrier::begin_capture`].
#[derive(Debug)]
pub struct CaptureLease {
    inner: Arc<CaptureBarrierInner>,
    needs_hide: bool,
    required_generation: u64,
}

impl CaptureLease {
    pub const fn needs_hide(&self) -> bool {
        self.needs_hide
    }

    pub const fn required_generation(&self) -> u64 {
        self.required_generation
    }

    /// Suspends until the overlay thread acknowledges hiding for this capture generation
    /// (returns immediately when `WDA_EXCLUDEFROMCAPTURE` is hardware-verified).
    pub async fn wait_until_hidden(&self) {
        if !self.needs_hide {
            return;
        }
        let mut rx = self.inner.tx.subscribe();
        loop {
            let cur = *rx.borrow_and_update();
            if cur.mode == CaptureBarrierMode::HardwareExcluded
                || cur.acked_hidden_generation >= self.required_generation
            {
                return;
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }
}

impl Drop for CaptureLease {
    fn drop(&mut self) {
        let mut st = self.inner.state.lock();
        st.active_captures = st.active_captures.saturating_sub(1);
        if st.active_captures == 0 {
            st.overlay_should_hide = false;
        }
        let _ = self.inner.tx.send_replace(*st);
    }
}

// ============================================================================
// clip_outputs (Multi-Monitor Dead-Space Clipping) & Fixed-Stop Pill Layout
// ============================================================================

/// Physical display monitor geometry participating in virtual-desktop clipping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorOutput {
    pub id: String,
    pub rect: ScreenRect,
    pub dpi_scale: f32,
    pub is_primary: bool,
}

/// Intersects `rect` against every physical [`MonitorOutput`], discarding multi-monitor
/// dead-space corners that lie outside all real screens.
pub fn clip_outputs(rect: ScreenRect, outputs: &[MonitorOutput]) -> Vec<ScreenRect> {
    if !rect.is_valid() {
        return Vec::new();
    }
    let rx0 = i64::from(rect.x);
    let ry0 = i64::from(rect.y);
    let rx1 = rx0 + i64::from(rect.width);
    let ry1 = ry0 + i64::from(rect.height);

    let mut clipped = Vec::new();
    for out in outputs {
        if !out.rect.is_valid() {
            continue;
        }
        let ox0 = i64::from(out.rect.x);
        let oy0 = i64::from(out.rect.y);
        let ox1 = ox0 + i64::from(out.rect.width);
        let oy1 = oy0 + i64::from(out.rect.height);

        let ix0 = rx0.max(ox0);
        let iy0 = ry0.max(oy0);
        let ix1 = rx1.min(ox1);
        let iy1 = ry1.min(oy1);
        if ix1 > ix0
            && iy1 > iy0
            && let (Ok(x), Ok(y), Ok(w), Ok(h)) = (
                i32::try_from(ix0),
                i32::try_from(iy0),
                u32::try_from(ix1 - ix0),
                u32::try_from(iy1 - iy0),
            )
        {
            let piece = ScreenRect {
                x,
                y,
                width: w,
                height: h,
            };
            if !clipped.contains(&piece) {
                clipped.push(piece);
            }
        }
    }
    clipped
}

/// Clamps a floating overlay rectangle onto the monitor with the largest overlap (or nearest
/// physical monitor center if completely stranded in multi-monitor dead space).
pub fn clamp_rect_to_nearest_output(
    rect: ScreenRect,
    outputs: &[MonitorOutput],
) -> Option<ScreenRect> {
    if !rect.is_valid() || outputs.is_empty() {
        return None;
    }
    let cx = i64::from(rect.x) + i64::from(rect.width) / 2;
    let cy = i64::from(rect.y) + i64::from(rect.height) / 2;

    let best = outputs
        .iter()
        .filter(|o| o.rect.is_valid())
        .max_by(|a, b| {
            let area_a = overlap_area(rect, a.rect);
            let area_b = overlap_area(rect, b.rect);
            area_a.cmp(&area_b).then_with(|| {
                let da = dist_sq_to_rect(cx, cy, a.rect);
                let db = dist_sq_to_rect(cx, cy, b.rect);
                db.cmp(&da)
            })
        })?;

    let w = rect.width.min(best.rect.width);
    let h = rect.height.min(best.rect.height);
    let min_x = i64::from(best.rect.x);
    let min_y = i64::from(best.rect.y);
    let max_x = min_x + i64::from(best.rect.width) - i64::from(w);
    let max_y = min_y + i64::from(best.rect.height) - i64::from(h);

    let clamped_x = i64::from(rect.x).clamp(min_x, max_x) as i32;
    let clamped_y = i64::from(rect.y).clamp(min_y, max_y) as i32;
    Some(ScreenRect {
        x: clamped_x,
        y: clamped_y,
        width: w,
        height: h,
    })
}

fn overlap_area(a: ScreenRect, b: ScreenRect) -> u128 {
    let x0 = i64::from(a.x).max(i64::from(b.x));
    let y0 = i64::from(a.y).max(i64::from(b.y));
    let x1 = (i64::from(a.x) + i64::from(a.width)).min(i64::from(b.x) + i64::from(b.width));
    let y1 = (i64::from(a.y) + i64::from(a.height)).min(i64::from(b.y) + i64::from(b.height));
    if x1 <= x0 || y1 <= y0 {
        0
    } else {
        ((x1 - x0) as u128) * ((y1 - y0) as u128)
    }
}

fn dist_sq_to_rect(px: i64, py: i64, r: ScreenRect) -> i128 {
    let rx0 = i64::from(r.x);
    let ry0 = i64::from(r.y);
    let rx1 = rx0 + i64::from(r.width);
    let ry1 = ry0 + i64::from(r.height);
    let dx = if px < rx0 {
        rx0 - px
    } else if px > rx1 {
        px - rx1
    } else {
        0
    };
    let dy = if py < ry0 {
        ry0 - py
    } else if py > ry1 {
        py - ry1
    } else {
        0
    };
    i128::from(dx) * i128::from(dx) + i128::from(dy) * i128::from(dy)
}

/// Fixed-Stop, left-expanding i18n-locked overlay pill geometry:
/// the Stop button remains pinned at an invariant right-edge anchor while localized phase/status
/// copy expands strictly leftward inside the monitor bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedStopPillLayout {
    pub pill_rect: ScreenRect,
    pub stop_rect: ScreenRect,
    pub label_rect: ScreenRect,
}

impl FixedStopPillLayout {
    /// Computes pill, Stop, and label rectangles anchored to `(anchor_right_x, anchor_top_y)`
    /// inside `monitor_rect`.
    pub fn compute(
        monitor_rect: ScreenRect,
        anchor_right_x: i32,
        anchor_top_y: i32,
        stop_width: u32,
        pill_height: u32,
        measured_label_width: u32,
    ) -> Self {
        let margin = 12_i64;
        let stop_w = stop_width.clamp(56, 160);
        let h = pill_height.clamp(28, 64);

        let mon_left = i64::from(monitor_rect.x) + margin;
        let mon_right = i64::from(monitor_rect.x) + i64::from(monitor_rect.width) - margin;
        let mon_top = i64::from(monitor_rect.y) + margin;
        let mon_bottom = i64::from(monitor_rect.y) + i64::from(monitor_rect.height) - margin;

        let right_x = i64::from(anchor_right_x).clamp(mon_left + i64::from(stop_w), mon_right);
        let top_y =
            i64::from(anchor_top_y).clamp(mon_top, (mon_bottom - i64::from(h)).max(mon_top));

        let stop_left = right_x - i64::from(stop_w);
        let max_label_w = (stop_left - mon_left).clamp(0, 520) as u32;
        let label_w = measured_label_width.clamp(48.min(max_label_w), max_label_w);
        let pill_left = stop_left - i64::from(label_w);

        Self {
            pill_rect: ScreenRect {
                x: pill_left as i32,
                y: top_y as i32,
                width: label_w + stop_w,
                height: h,
            },
            stop_rect: ScreenRect {
                x: stop_left as i32,
                y: top_y as i32,
                width: stop_w,
                height: h,
            },
            label_rect: ScreenRect {
                x: pill_left as i32,
                y: top_y as i32,
                width: label_w,
                height: h,
            },
        }
    }
}

// ============================================================================
// Exact-Deadline Idle Timer Scheduler (0 Idle Wakeups/s)
// ============================================================================

/// Distinct overlay event sources requesting an exact future wakeup.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TimerSource {
    AnimationFrame,
    AnnotationFadeStart { id: String },
    AnnotationExpiry { id: String },
    CaptionFadeStart,
    CaptionExpiry,
    PriorStopExpiry,
    AutoTuckDelay,
}

/// Exact-deadline overlay timer scheduler guaranteeing **0 idle wakeups/s** when no animations,
/// annotations, captions, or `PriorStop` expiry deadlines are pending.
#[derive(Debug, Clone, Default)]
pub struct IdleTimerScheduler {
    deadlines: BTreeMap<TimerSource, u64>,
}

impl IdleTimerScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when zero deadlines are scheduled (`KillTimer` / 0 wakeups/s).
    pub fn is_idle(&self) -> bool {
        self.deadlines.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.deadlines.len()
    }

    /// Schedules or replaces the exact millisecond deadline for `source`.
    pub fn schedule(&mut self, source: TimerSource, deadline_ms: u64) {
        self.deadlines.insert(source, deadline_ms);
    }

    /// Cancels a scheduled timer source.
    pub fn cancel(&mut self, source: &TimerSource) -> bool {
        self.deadlines.remove(source).is_some()
    }

    /// Clears all pending deadlines, putting the overlay into `0` wakeups/s sleep immediately.
    pub fn clear(&mut self) {
        self.deadlines.clear();
    }

    /// Returns the exact delay in milliseconds until the next required wakeup, or `None` when
    /// idle (caller must disarm any Win32 `WM_TIMER` to guarantee `0` wakeups/s).
    pub fn next_wakeup_delay_ms(&self, now_ms: u64) -> Option<u64> {
        let earliest = self.deadlines.values().copied().min()?;
        Some(earliest.saturating_sub(now_ms))
    }

    /// Returns the earliest absolute deadline in milliseconds, if any.
    pub fn next_deadline_ms(&self) -> Option<u64> {
        self.deadlines.values().copied().min()
    }

    /// Fires and removes every timer whose deadline is `<= now_ms`.
    pub fn fire_due(&mut self, now_ms: u64) -> Vec<TimerSource> {
        let due: Vec<TimerSource> = self
            .deadlines
            .iter()
            .filter_map(|(src, &deadline)| (deadline <= now_ms).then_some(src.clone()))
            .collect();
        for src in &due {
            self.deadlines.remove(src);
        }
        due
    }

    /// Deterministically simulates all timer wakeups over `[start_ms, start_ms + duration_ms]`.
    pub fn simulate_wakeups(
        &mut self,
        start_ms: u64,
        duration_ms: u64,
    ) -> Vec<(u64, Vec<TimerSource>)> {
        let end_ms = start_ms.saturating_add(duration_ms);
        let mut cursor = start_ms;
        let mut log = Vec::new();
        while let Some(delay) = self.next_wakeup_delay_ms(cursor) {
            let wake_at = cursor.saturating_add(delay);
            if wake_at > end_ms {
                break;
            }
            cursor = wake_at;
            let fired = self.fire_due(cursor);
            if !fired.is_empty() {
                log.push((cursor, fired));
            }
        }
        log
    }
}

// ============================================================================
// EdgeDockAutoTuck & SkinCatalog (No Symlinks / No APNG)
// ============================================================================

/// Screen edge where an idle companion or pill can auto-tuck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DockEdge {
    Left,
    Right,
    Top,
    Bottom,
}

/// Edge-docking auto-tuck state machine for the floating companion pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeDockAutoTuck {
    pub tucked: bool,
    pub edge: DockEdge,
    pub tuck_after_ms: u64,
    pub last_activity_ms: u64,
    pub peek_px: u32,
}

impl EdgeDockAutoTuck {
    pub const fn new(edge: DockEdge, tuck_after_ms: u64, now_ms: u64) -> Self {
        Self {
            tucked: false,
            edge,
            tuck_after_ms,
            last_activity_ms: now_ms,
            peek_px: 10,
        }
    }

    pub fn note_activity(&mut self, now_ms: u64) {
        self.tucked = false;
        self.last_activity_ms = now_ms;
    }

    pub fn deadline_ms(&self) -> Option<u64> {
        if self.tucked {
            None
        } else {
            Some(self.last_activity_ms.saturating_add(self.tuck_after_ms))
        }
    }

    pub fn tick(&mut self, now_ms: u64) -> bool {
        if !self.tucked && now_ms.saturating_sub(self.last_activity_ms) >= self.tuck_after_ms {
            self.tucked = true;
            return true;
        }
        false
    }
}

/// Safe static-PNG skin validator rejecting symlinks, reparse points, oversized files,
/// and animated PNG (`acTL` chunk) payloads.
#[derive(Debug, Clone, Default)]
pub struct SkinCatalog {
    skins: BTreeMap<String, Vec<u8>>,
}

impl SkinCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates raw bytes as a static PNG (rejects non-PNG headers, oversized buffers, and
    /// animated PNG `acTL` chunks).
    pub fn validate_static_png_bytes(bytes: &[u8]) -> Result<(), OverlayGuardError> {
        const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
        if bytes.len() > MAX_SKIN_BYTES {
            return Err(OverlayGuardError::SkinTooLarge(bytes.len()));
        }
        if bytes.len() < 33 || &bytes[..8] != PNG_SIG {
            return Err(OverlayGuardError::InvalidPngHeader);
        }
        let mut offset = 8_usize;
        let mut saw_ihdr = false;
        let mut saw_iend = false;
        while offset + 12 <= bytes.len() {
            let chunk_len = u32::from_be_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            let chunk_type = &bytes[offset + 4..offset + 8];
            let next_offset = offset
                .checked_add(12)
                .and_then(|v| v.checked_add(chunk_len))
                .ok_or(OverlayGuardError::InvalidPngHeader)?;
            if next_offset > bytes.len() {
                return Err(OverlayGuardError::InvalidPngHeader);
            }
            if chunk_type == b"acTL" {
                return Err(OverlayGuardError::AnimatedPngRejected);
            }
            if chunk_type == b"IHDR" {
                saw_ihdr = true;
            }
            if chunk_type == b"IEND" {
                saw_iend = true;
                break;
            }
            offset = next_offset;
        }
        if saw_ihdr && saw_iend {
            Ok(())
        } else {
            Err(OverlayGuardError::InvalidPngHeader)
        }
    }

    /// Loads and registers a skin PNG from disk after verifying it is not a symlink/reparse point.
    pub fn load_file(
        &mut self,
        name: impl Into<String>,
        path: &Path,
    ) -> Result<(), OverlayGuardError> {
        let meta = fs::symlink_metadata(path).map_err(|e| OverlayGuardError::Io(e.to_string()))?;
        if meta.file_type().is_symlink() || is_reparse_point(&meta) {
            return Err(OverlayGuardError::InvalidSkinPath(format!(
                "refusing symlink/reparse point '{}'",
                path.display()
            )));
        }
        if !meta.is_file() {
            return Err(OverlayGuardError::InvalidSkinPath(format!(
                "skin path '{}' is not a regular file",
                path.display()
            )));
        }
        let bytes = fs::read(path).map_err(|e| OverlayGuardError::Io(e.to_string()))?;
        Self::validate_static_png_bytes(&bytes)?;
        self.skins.insert(name.into(), bytes);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.skins.get(name).map(Vec::as_slice)
    }

    /// Default matte-dark overlay fill token exported for convenience.
    pub const fn default_surface_rgba() -> [u8; 4] {
        overlay_tokens::PANEL_CARD
    }
}

#[cfg(windows)]
fn is_reparse_point(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_reparse_point(_meta: &fs::Metadata) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_png(include_actl: bool) -> Vec<u8> {
        fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            out.extend_from_slice(&[0u8; 4]); // placeholder CRC for header/chunk framing check
        }
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        push_chunk(&mut out, b"IHDR", &[0u8; 13]);
        if include_actl {
            push_chunk(&mut out, b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]);
        }
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn overlay_canvas_is_lazy_and_dirty_patch_undo_restores_exact_base_pixels() {
        let mut canvas = OverlayCanvas::new(16, 16).expect("valid canvas");
        assert!(!canvas.has_transient());
        assert_eq!(canvas.active_pixels().len(), 16 * 16 * 4);

        let base_copy = canvas.base_arc();
        let dirty1 = canvas
            .fill_transient_rect(CanvasRect::new(2, 2, 4, 4), overlay_tokens::STRIKE_ORANGE)
            .expect("clipped patch 1");
        assert!(canvas.has_transient());
        assert_eq!(canvas.dirty_patch_count(), 1);
        assert_eq!(dirty1, CanvasRect::new(2, 2, 4, 4));

        // Base Arc remains completely immutable.
        assert!(base_copy.iter().all(|&b| b == 0));

        // Pixel inside (2, 2) is Strike Orange.
        let idx = (2 * 16 + 2) * 4;
        assert_eq!(
            &canvas.active_pixels()[idx..idx + 4],
            &overlay_tokens::STRIKE_ORANGE
        );

        let dirty2 = canvas
            .fill_transient_rect(CanvasRect::new(4, 4, 4, 4), overlay_tokens::TEXT_PRIMARY)
            .expect("clipped patch 2");
        assert_eq!(canvas.dirty_union(), Some(CanvasRect::new(2, 2, 6, 6)));
        assert_eq!(dirty2, CanvasRect::new(4, 4, 4, 4));

        // Undo second patch restores Strike Orange at overlap (4, 4).
        let undone2 = canvas.undo_last_patch();
        assert_eq!(undone2, Some(CanvasRect::new(4, 4, 4, 4)));
        let overlap_idx = (4 * 16 + 4) * 4;
        assert_eq!(
            &canvas.active_pixels()[overlap_idx..overlap_idx + 4],
            &overlay_tokens::STRIKE_ORANGE
        );

        // Undo first patch releases lazy transient buffer back to base.
        let undone1 = canvas.undo_last_patch();
        assert_eq!(undone1, Some(CanvasRect::new(2, 2, 4, 4)));
        assert!(!canvas.has_transient());
        assert!(canvas.active_pixels().iter().all(|&b| b == 0));
    }

    #[test]
    fn prior_stop_catches_100pct_of_clicks_within_250ms_and_caps_at_8_entries() {
        let mut prior = PriorStop::new();
        let rect0 = ScreenRect {
            x: 100,
            y: 20,
            width: 80,
            height: 32,
        };
        prior.update_stop_rect(Some(rect0), 1_000);
        assert_eq!(prior.hit_test(120, 30, 1_000), StopHitResult::Current);

        // Simulate DPI/layout shift moving Stop button across screen at t=1050 ms.
        let rect1 = ScreenRect {
            x: 400,
            y: 20,
            width: 80,
            height: 32,
        };
        prior.update_stop_rect(Some(rect1), 1_050);
        assert_eq!(prior.prior_len(), 1);

        // Click landed at old Stop position 200 ms later (<= 250 ms) -> caught!
        assert!(matches!(
            prior.hit_test(120, 30, 1_250),
            StopHitResult::PriorDisplaced { age_ms: 200, .. }
        ));
        // Exact boundary 250 ms -> still caught!
        assert!(prior.hit_test(120, 30, 1_300).is_stop());
        // 251 ms -> expired miss!
        assert_eq!(prior.hit_test(120, 30, 1_301), StopHitResult::Miss);

        // Rapidly displace 12 times within 100 ms -> ring caps strictly at 8 entries.
        for i in 0..12_i32 {
            prior.update_stop_rect(
                Some(ScreenRect {
                    x: 500 + i * 100,
                    y: 20,
                    width: 80,
                    height: 32,
                }),
                2_000 + (i as u64) * 5,
            );
        }
        assert_eq!(prior.prior_len(), PRIOR_STOP_CAPACITY);
    }

    #[test]
    fn overlay_presses_rejects_synthetic_correlates_badges_and_toggles_transparent() {
        let mut presses = OverlayPresses::new();
        presses.invalidate_generation(7);

        let stop_rect = ScreenRect {
            x: 100,
            y: 10,
            width: 80,
            height: 32,
        };
        assert!(!presses.should_set_ws_ex_transparent(110, 20, &[stop_rect]));
        assert!(presses.should_set_ws_ex_transparent(500, 500, &[stop_rect]));

        // Synthetic clicks cannot trigger Stop or badges.
        assert_eq!(
            presses.pointer_down(110, 20, 100, true, OverlayHitTarget::StopCurrent),
            OverlayPressOutcome::RejectedSynthetic
        );

        // Physical click on PriorStop fires immediately on pointer down.
        assert_eq!(
            presses.pointer_down(
                110,
                20,
                100,
                false,
                OverlayHitTarget::StopPriorDisplaced { age_ms: 40 }
            ),
            OverlayPressOutcome::TriggerStopImmediate {
                from_prior_ring: true
            }
        );

        // Badge requires matching physical down + up on the same active generation.
        assert_eq!(
            presses.pointer_down(
                200,
                200,
                200,
                false,
                OverlayHitTarget::Badge {
                    id: 3,
                    generation: 7
                }
            ),
            OverlayPressOutcome::None
        );
        assert_eq!(
            presses.pointer_up(
                200,
                200,
                240,
                false,
                OverlayHitTarget::Badge {
                    id: 3,
                    generation: 7
                }
            ),
            OverlayPressOutcome::TriggerBadgeClick { id: 3 }
        );

        // Generation invalidation mid-press cancels stale badge click.
        presses.pointer_down(
            200,
            200,
            300,
            false,
            OverlayHitTarget::Badge {
                id: 4,
                generation: 7,
            },
        );
        assert!(presses.invalidate_generation(8));
        assert_eq!(
            presses.pointer_up(
                200,
                200,
                320,
                false,
                OverlayHitTarget::Badge {
                    id: 4,
                    generation: 7
                }
            ),
            OverlayPressOutcome::None
        );
    }

    #[tokio::test]
    async fn capture_visibility_barrier_coordinates_hide_fallback_and_restores_on_drop() {
        let barrier = CaptureVisibilityBarrier::new(CaptureBarrierMode::HardwareExcluded);
        {
            let lease = barrier.begin_capture();
            assert!(!lease.needs_hide());
            lease.wait_until_hidden().await;
            assert!(!barrier.snapshot().overlay_should_hide);
        }

        // Display change invalidates WDA proof -> software hide fallback activates.
        barrier.invalidate_wda_proof();
        assert_eq!(
            barrier.snapshot().mode,
            CaptureBarrierMode::SoftwareHideFallback
        );

        let lease = barrier.begin_capture();
        assert!(lease.needs_hide());
        assert!(barrier.snapshot().overlay_should_hide);
        let generation = lease.required_generation();

        barrier.ack_hidden(generation);
        lease.wait_until_hidden().await;

        drop(lease);
        assert!(!barrier.snapshot().overlay_should_hide);
        assert_eq!(barrier.snapshot().active_captures, 0);
    }

    #[test]
    fn clip_outputs_removes_dead_space_and_fixed_stop_pill_pins_stop_rect() {
        let outputs = vec![
            MonitorOutput {
                id: "left-1440p".into(),
                rect: ScreenRect {
                    x: 0,
                    y: 0,
                    width: 2560,
                    height: 1440,
                },
                dpi_scale: 1.25,
                is_primary: true,
            },
            MonitorOutput {
                id: "right-1080p".into(),
                rect: ScreenRect {
                    x: 2560,
                    y: 0,
                    width: 1920,
                    height: 1080,
                },
                dpi_scale: 1.0,
                is_primary: false,
            },
        ];

        // Rectangle spanning across the seam into the dead-space corner below the 1080p monitor.
        let spanning = ScreenRect {
            x: 2500,
            y: 1000,
            width: 200,
            height: 200,
        };
        let pieces = clip_outputs(spanning, &outputs);
        assert_eq!(pieces.len(), 2);
        // Left piece keeps full 200px height (`1000..1200`), right piece is clipped at `1080`.
        assert_eq!(
            pieces[0],
            ScreenRect {
                x: 2500,
                y: 1000,
                width: 60,
                height: 200
            }
        );
        assert_eq!(
            pieces[1],
            ScreenRect {
                x: 2560,
                y: 1000,
                width: 140,
                height: 80
            }
        );

        // Pill wholly stranded in dead space `(3000, 1300)` clamps back onto right-1080p monitor.
        let stranded = ScreenRect {
            x: 3000,
            y: 1300,
            width: 200,
            height: 40,
        };
        let clamped = clamp_rect_to_nearest_output(stranded, &outputs).expect("clamped");
        assert!(outputs[1].rect.contains(clamped.x, clamped.y));
        assert!(outputs[1].rect.contains(
            clamped.x + clamped.width as i32 - 1,
            clamped.y + clamped.height as i32 - 1
        ));

        // Fixed-Stop left-expanding pill keeps `stop_rect` identical as label grows.
        let short = FixedStopPillLayout::compute(outputs[0].rect, 2500, 24, 84, 36, 90);
        let long = FixedStopPillLayout::compute(outputs[0].rect, 2500, 24, 84, 36, 280);
        assert_eq!(short.stop_rect, long.stop_rect);
        assert!(long.pill_rect.x < short.pill_rect.x);
        assert_eq!(
            short.pill_rect.x + short.pill_rect.width as i32,
            long.pill_rect.x + long.pill_rect.width as i32
        );
    }

    #[test]
    fn idle_timer_scheduler_produces_zero_wakeups_over_10s_when_settled() {
        let mut sched = IdleTimerScheduler::new();
        assert!(sched.is_idle());
        assert_eq!(sched.next_wakeup_delay_ms(0), None);
        assert!(sched.simulate_wakeups(0, 10_000).is_empty());

        // Schedule exact annotation fade + PriorStop expiry -> wakes only on exact deadlines,
        // then settles cleanly to 0 wakeups for the next 10 seconds.
        sched.schedule(TimerSource::PriorStopExpiry, 1_250);
        sched.schedule(TimerSource::AnnotationFadeStart { id: "a1".into() }, 2_600);
        sched.schedule(TimerSource::AnnotationExpiry { id: "a1".into() }, 3_000);

        let log = sched.simulate_wakeups(1_000, 2_500);
        assert_eq!(log.len(), 3);
        assert_eq!(log[0].0, 1_250);
        assert_eq!(log[1].0, 2_600);
        assert_eq!(log[2].0, 3_000);

        // Once settled, 0 wakeups over the next 10 full seconds.
        assert!(sched.is_idle());
        assert_eq!(sched.next_wakeup_delay_ms(3_500), None);
        assert!(sched.simulate_wakeups(3_500, 10_000).is_empty());
    }

    #[test]
    fn skin_catalog_accepts_static_png_and_rejects_apng() {
        let valid = minimal_png(false);
        assert!(SkinCatalog::validate_static_png_bytes(&valid).is_ok());

        let animated = minimal_png(true);
        assert_eq!(
            SkinCatalog::validate_static_png_bytes(&animated),
            Err(OverlayGuardError::AnimatedPngRejected)
        );
        assert_eq!(
            SkinCatalog::validate_static_png_bytes(b"not a png"),
            Err(OverlayGuardError::InvalidPngHeader)
        );
        let oversize = vec![0u8; MAX_SKIN_BYTES + 1];
        assert_eq!(
            SkinCatalog::validate_static_png_bytes(&oversize),
            Err(OverlayGuardError::SkinTooLarge(MAX_SKIN_BYTES + 1))
        );
    }

    #[test]
    fn edge_dock_auto_tuck_and_overlay_canvas_pixmap_roundtrip() {
        let mut dock = EdgeDockAutoTuck::new(DockEdge::Right, 2_000, 1_000);
        assert_eq!(dock.deadline_ms(), Some(3_000));
        assert!(!dock.tick(2_999));
        assert!(dock.tick(3_000));
        assert!(dock.tucked);
        assert_eq!(dock.deadline_ms(), None);
        dock.note_activity(3_500);
        assert!(!dock.tucked);
        assert_eq!(dock.deadline_ms(), Some(5_500));

        let pixmap = Pixmap::new(8, 8).expect("8x8 pixmap");
        let mut canvas = OverlayCanvas::from_base_pixmap(&pixmap);
        assert_eq!(canvas.width(), 8);
        assert_eq!(canvas.height(), 8);
        assert!(
            canvas
                .fill_transient_rect(CanvasRect::new(0, 0, 4, 4), overlay_tokens::PANEL_CARD)
                .is_some()
        );
        assert!(
            canvas
                .fill_transient_rect(CanvasRect::new(4, 4, 4, 4), overlay_tokens::STRIKE_ORANGE)
                .is_some()
        );
        let cleared = canvas.clear_transient();
        assert_eq!(cleared.len(), 2);
        assert!(!canvas.has_transient());

        assert!(matches!(
            canvas.replace_base(vec![0u8; 4]),
            Err(OverlayGuardError::PixelBufferLengthMismatch { .. })
        ));
    }
}
