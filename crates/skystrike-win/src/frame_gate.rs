//! Two-phase capture upload gating, zeroize-on-drop pixel buffers, WDA pixel-proof
//! exclusion calibration with automatic hide fallback, and monotonic WGC QPC barriers.
//!
//! Integrity invariants:
//! - [`ZeroizingBuffer`] wipes owned pixel/signature memory with volatile writes and a
//!   `SeqCst` compiler fence on drop so sensitive desktop rasters cannot linger in freed RAM.
//! - [`FrameGate`] separates observation (`observe_admitted`) from baseline promotion
//!   (`commit_sent`), automatically revoking and zeroizing baselines on any [`AdmissionStamp`]
//!   change so identical pixels still trigger a fresh upload after privacy/focus transitions.
//! - [`WdaExclusionProbe`] verifies `WDA_EXCLUDEFROMCAPTURE` using an active 3×1 RGB marker
//!   readback (`pixel_proof_excluded`) invalidated on `WM_DISPLAYCHANGE`, falling back
//!   automatically to overlay hide-and-restore whenever native exclusion cannot be proven.
//! - [`WgcQpcBarrier`] converts Win32 QPC counters to WinRT 100 ns ticks via `u128::div_ceil`
//!   so fractional pre-barrier frames can never pass as fresh.

use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, compiler_fence};

use serde::{Deserialize, Serialize};

use crate::WinError;
use crate::capture::CaptureRect;

/// Downsampled luma signature grid dimensions (`256 × 160` = 40,960 bytes).
pub const SIGNATURE_GRID_WIDTH: usize = 256;
pub const SIGNATURE_GRID_HEIGHT: usize = 160;
const SIGNATURE_TILE_EDGE: usize = 16;
const TILE_COLS: usize = SIGNATURE_GRID_WIDTH / SIGNATURE_TILE_EDGE;
const TILE_ROWS: usize = SIGNATURE_GRID_HEIGHT / SIGNATURE_TILE_EDGE;

/// Distinct 3×1 RGBA calibration marker used by [`WdaExclusionProbe::pixel_proof_excluded`].
/// Chosen with non-repeating, non-black/non-white RGB triples to prevent accidental desktop matches.
pub const CALIBRATION_MARKER_RGBA: [u8; 12] = [
    37, 157, 211, 255, // pixel 0 (canvas layer probe)
    214, 127, 61, 255, // pixel 1 (pill layer probe)
    93, 204, 43, 255, // pixel 2 (panel layer probe)
];

/// D3D11 resource misc flags indicating DRM/protected GPU textures that capture must refuse.
pub const D3D11_MISC_RESTRICTED_CONTENT: u32 = 0x0000_1000;
pub const D3D11_MISC_HW_PROTECTED: u32 = 0x0008_0000;

/// Overwrites `bytes` with zero using volatile stores + `SeqCst` compiler fence so the
/// optimizer cannot eliminate the wipe prior to deallocation.
pub fn volatile_zeroize_slice(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusively borrowed mutable reference.
        unsafe {
            ptr::write_volatile(b, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Zeroizes a `u64` scalar in place using a volatile store + `SeqCst` compiler fence.
fn volatile_zeroize_u64(val: &mut u64) {
    // SAFETY: `val` is a valid exclusively borrowed mutable reference.
    unsafe {
        ptr::write_volatile(val, 0);
    }
    compiler_fence(Ordering::SeqCst);
}

/// Heap byte buffer that wipes its entire backing allocation with volatile zero writes on `Drop`.
///
/// Deliberately redacts raw contents in [`fmt::Debug`].
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ZeroizingBuffer {
    inner: Vec<u8>,
}

impl ZeroizingBuffer {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { inner: bytes }
    }

    pub fn zeroed(len: usize) -> Self {
        Self {
            inner: vec![0u8; len],
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.inner
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.inner
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Explicitly wipes all bytes (including spare capacity) and clears length to 0.
    pub fn zeroize_and_clear(&mut self) {
        let cap = self.inner.capacity();
        if cap > 0 {
            let ptr = self.inner.as_mut_ptr();
            for i in 0..cap {
                // SAFETY: `0..cap` is within the owned `Vec` allocation.
                unsafe {
                    ptr::write_volatile(ptr.add(i), 0);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        self.inner.clear();
    }
}

impl fmt::Debug for ZeroizingBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZeroizingBuffer")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl Drop for ZeroizingBuffer {
    fn drop(&mut self) {
        self.zeroize_and_clear();
    }
}

/// Unique binding reference identifying a capture surface and generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SurfaceBindingRef {
    pub surface_id: u64,
    pub binding_generation: u64,
}

/// Privacy and focus provenance stamp attached to retained capture observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AdmissionStamp {
    pub binding: SurfaceBindingRef,
    pub visibility_revision: u64,
    pub protection_revision: u64,
    pub focus_generation: u64,
}

mod opt_capture_rect_serde {
    use crate::capture::CaptureRect;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct RectRepr {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    }

    pub fn serialize<S: Serializer>(v: &Option<CaptureRect>, s: S) -> Result<S::Ok, S::Error> {
        let repr = v.map(|r| RectRepr {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        });
        repr.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<CaptureRect>, D::Error> {
        let repr = Option::<RectRepr>::deserialize(d)?;
        Ok(repr.map(|r| CaptureRect {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }))
    }
}

/// Lightweight active-window metadata tracked by [`FrameGate`] for OS-level deltas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowMeta {
    pub id: String,
    pub app: Option<String>,
    pub title: String,
    #[serde(with = "opt_capture_rect_serde")]
    pub bounds: Option<CaptureRect>,
}

/// OS metadata deltas between the committed baseline and newly observed frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsDelta {
    pub focus_changed: bool,
    pub title_changed: bool,
    pub geometry_changed: bool,
}

impl OsDelta {
    pub fn between(
        before: Option<&WindowMeta>,
        after: Option<&WindowMeta>,
        geometry_changed: bool,
    ) -> Self {
        Self {
            focus_changed: before.map(|w| (&w.id, &w.app)) != after.map(|w| (&w.id, &w.app)),
            title_changed: before.map(|w| &w.title) != after.map(|w| &w.title),
            geometry_changed: geometry_changed
                || before.and_then(|w| w.bounds) != after.and_then(|w| w.bounds),
        }
    }
}

/// Why [`FrameGate`] decided to upload or suppress a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameReason {
    Initial,
    MonitorChanged,
    GeometryChanged,
    FocusChanged,
    ContentChanged,
    Unchanged,
}

/// Decision returned by [`FrameGate::observe_admitted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameDecision {
    pub reason: FrameReason,
    pub send_frame: bool,
    #[serde(with = "opt_capture_rect_serde")]
    pub dirty_rect: Option<CaptureRect>,
    pub os_delta: OsDelta,
}

/// Input frame descriptor supplied to [`FrameGate`].
#[derive(Debug, Clone)]
pub struct GateFrameInput<'a> {
    pub observation_id: u64,
    pub bounds: CaptureRect,
    pub width: u32,
    pub height: u32,
    /// Tightly packed 32-bit `BGRA8888` pixels (`width * height * 4` bytes).
    pub bgra: &'a [u8],
    pub monitor_topology_hash: u64,
    pub active_window: Option<WindowMeta>,
}

/// Zeroize-on-drop downsampled luminance grid and 64-bit digest.
struct FrameSignature {
    luma: ZeroizingBuffer,
    digest: u64,
}

impl Drop for FrameSignature {
    fn drop(&mut self) {
        volatile_zeroize_u64(&mut self.digest);
    }
}

impl FrameSignature {
    fn from_bgra(bgra: &[u8], width: u32, height: u32) -> Self {
        let mut luma = ZeroizingBuffer::zeroed(SIGNATURE_GRID_WIDTH * SIGNATURE_GRID_HEIGHT);
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if width > 0 && height > 0 && bgra.len() >= expected {
            let stride = (width as usize) * 4;
            let dst = luma.as_mut_slice();
            let x_bins: [(usize, usize); SIGNATURE_GRID_WIDTH] = std::array::from_fn(|gx| {
                let r = grid_bin(gx, SIGNATURE_GRID_WIDTH, width);
                (r.start as usize, r.end as usize)
            });
            for gy in 0..SIGNATURE_GRID_HEIGHT {
                let ys = grid_bin(gy, SIGNATURE_GRID_HEIGHT, height);
                let y_count = ys.len() as u64;
                let mut sums = [[0u64; 3]; SIGNATURE_GRID_WIDTH];
                for y in ys {
                    let row_start = (y as usize) * stride;
                    let row = &bgra[row_start..row_start + stride];
                    for (sum, &(x0, x1)) in sums.iter_mut().zip(&x_bins) {
                        let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
                        for px in row[x0 * 4..x1 * 4].as_chunks::<4>().0 {
                            b += u32::from(px[0]);
                            g += u32::from(px[1]);
                            r += u32::from(px[2]);
                        }
                        sum[0] += u64::from(r);
                        sum[1] += u64::from(g);
                        sum[2] += u64::from(b);
                    }
                }
                for (gx, (&[r, g, b], &(x0, x1))) in sums.iter().zip(&x_bins).enumerate() {
                    let count = ((x1 - x0) as u64) * y_count;
                    dst[gy * SIGNATURE_GRID_WIDTH + gx] =
                        ((77 * r + 150 * g + 29 * b + 128 * count) / (256 * count)) as u8;
                }
            }
        }
        let digest = fnv1a_64(luma.as_slice());
        Self { luma, digest }
    }

    fn dirty_rect(
        &self,
        other: &Self,
        bounds: CaptureRect,
        raster: (u32, u32),
    ) -> Option<CaptureRect> {
        if self.digest == other.digest && self.luma.as_slice() == other.luma.as_slice() {
            return None;
        }
        let (mut left, mut top, mut right, mut bottom) =
            (SIGNATURE_GRID_WIDTH, SIGNATURE_GRID_HEIGHT, 0usize, 0usize);
        for (i, (&a, &b)) in self
            .luma
            .as_slice()
            .iter()
            .zip(other.luma.as_slice().iter())
            .enumerate()
        {
            if a != b {
                let gx = i % SIGNATURE_GRID_WIDTH;
                let gy = i / SIGNATURE_GRID_WIDTH;
                left = left.min(gx);
                top = top.min(gy);
                right = right.max(gx + 1);
                bottom = bottom.max(gy + 1);
            }
        }
        if right <= left || bottom <= top || raster.0 == 0 || raster.1 == 0 {
            return None;
        }
        let project_axis = |lo: usize, hi: usize, size: u32, cells: usize, pixels: u32| {
            let first = (u64::from(grid_bin(lo, cells, pixels).start) * u64::from(size))
                / u64::from(pixels);
            let end = (u64::from(grid_bin(hi - 1, cells, pixels).end) * u64::from(size))
                .div_ceil(u64::from(pixels));
            (first as u32, end.saturating_sub(first).max(1) as u32)
        };
        let (dx, w) = project_axis(left, right, bounds.width, SIGNATURE_GRID_WIDTH, raster.0);
        let (dy, h) = project_axis(top, bottom, bounds.height, SIGNATURE_GRID_HEIGHT, raster.1);
        Some(CaptureRect {
            x: bounds.x.saturating_add_unsigned(dx),
            y: bounds.y.saturating_add_unsigned(dy),
            width: w,
            height: h,
        })
    }
}

fn grid_bin(i: usize, cells: usize, size: u32) -> std::ops::Range<u32> {
    let edge = |n: usize| ((n as u64) * u64::from(size) / (cells as u64)) as u32;
    let start = edge(i);
    start..edge(i + 1).max(start + 1)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct GateScene {
    observation_id: u64,
    bounds: CaptureRect,
    raster: (u32, u32),
    monitor_topology_hash: u64,
    window: Option<WindowMeta>,
    signature: FrameSignature,
}

/// Two-phase capture upload gate with [`AdmissionStamp`] invalidation and zeroize-on-drop baselines.
///
/// Phase 1 (`observe_admitted` / `observe`): stages a candidate scene and computes whether an
/// upload is needed without mutating the acknowledged baseline.
/// Phase 2 (`commit_sent`): promotes `pending` to `committed` ONLY if both `observation_id` and
/// `AdmissionStamp` match the staged upload.
#[derive(Default)]
pub struct FrameGate {
    admission: Option<AdmissionStamp>,
    last_sent_observation_id: Option<u64>,
    committed: Option<GateScene>,
    pending: Option<GateScene>,
}

impl FrameGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Immediately discards and zeroizes both staged and committed baselines.
    pub fn revoke_and_zeroize(&mut self) {
        self.pending = None;
        self.committed = None;
        self.last_sent_observation_id = None;
        self.admission = None;
    }

    pub const fn admission(&self) -> Option<AdmissionStamp> {
        self.admission
    }

    pub const fn last_sent_observation_id(&self) -> Option<u64> {
        self.last_sent_observation_id
    }

    /// Phase 1 (un-stamped local mode): stages `frame` and returns an upload decision.
    pub fn observe(&mut self, frame: &GateFrameInput<'_>) -> FrameDecision {
        self.observe_internal(frame, None)
    }

    /// Phase 1 (admitted mode): stages `frame` bound to `admission`.
    ///
    /// Any change in `binding`, `visibility_revision`, `protection_revision`, or `focus_generation`
    /// revokes & zeroizes all prior baselines and forces `FrameReason::Initial`.
    pub fn observe_admitted(
        &mut self,
        frame: &GateFrameInput<'_>,
        admission: AdmissionStamp,
    ) -> FrameDecision {
        self.observe_internal(frame, Some(admission))
    }

    fn observe_internal(
        &mut self,
        frame: &GateFrameInput<'_>,
        admission: Option<AdmissionStamp>,
    ) -> FrameDecision {
        if self.admission != admission {
            self.revoke_and_zeroize();
            self.admission = admission;
        }
        let next = self.pending.insert(GateScene {
            observation_id: frame.observation_id,
            bounds: frame.bounds,
            raster: (frame.width, frame.height),
            monitor_topology_hash: frame.monitor_topology_hash,
            window: frame.active_window.clone(),
            signature: FrameSignature::from_bgra(frame.bgra, frame.width, frame.height),
        });

        let Some(prev) = &self.committed else {
            return FrameDecision {
                reason: FrameReason::Initial,
                send_frame: true,
                dirty_rect: Some(next.bounds),
                os_delta: OsDelta::default(),
            };
        };

        let geometry = prev.bounds != next.bounds || prev.raster != next.raster;
        let monitor_changed = prev.monitor_topology_hash != next.monitor_topology_hash;
        let os_delta = OsDelta::between(prev.window.as_ref(), next.window.as_ref(), geometry);
        let dirty_rect = if geometry || monitor_changed {
            Some(next.bounds)
        } else {
            prev.signature
                .dirty_rect(&next.signature, next.bounds, next.raster)
        };

        let reason = if monitor_changed {
            FrameReason::MonitorChanged
        } else if os_delta.geometry_changed {
            FrameReason::GeometryChanged
        } else if os_delta.focus_changed || os_delta.title_changed {
            FrameReason::FocusChanged
        } else if dirty_rect.is_some() {
            FrameReason::ContentChanged
        } else {
            FrameReason::Unchanged
        };

        FrameDecision {
            reason,
            send_frame: reason != FrameReason::Unchanged,
            dirty_rect,
            os_delta,
        }
    }

    /// Phase 2: Promotes the staged upload to the committed comparison baseline iff both
    /// `observation_id` and `admission` match. Returns `true` when promotion succeeded.
    pub fn commit_sent(&mut self, observation_id: u64, admission: Option<AdmissionStamp>) -> bool {
        if self.admission != admission {
            return false;
        }
        if self
            .pending
            .as_ref()
            .is_some_and(|scene| scene.observation_id == observation_id)
        {
            self.committed = self.pending.take();
            self.last_sent_observation_id = Some(observation_id);
            true
        } else {
            false
        }
    }

    /// Computes advisory per-tile mean absolute luma motion `[0.0, 1.0]` across the 16×10 tile grid
    /// between `committed` and `pending` scenes (call between `observe_*` and `commit_sent`).
    pub fn tile_luma_motion(&self) -> Option<[[f32; TILE_COLS]; TILE_ROWS]> {
        let before = self.committed.as_ref()?;
        let after = self.pending.as_ref()?;
        if before.bounds != after.bounds
            || before.raster != after.raster
            || before.monitor_topology_hash != after.monitor_topology_hash
        {
            return None;
        }
        let mut tiles = [[0.0f32; TILE_COLS]; TILE_ROWS];
        for (i, (&a, &b)) in before
            .signature
            .luma
            .as_slice()
            .iter()
            .zip(after.signature.luma.as_slice().iter())
            .enumerate()
        {
            let row = (i / SIGNATURE_GRID_WIDTH) / SIGNATURE_TILE_EDGE;
            let col = (i % SIGNATURE_GRID_WIDTH) / SIGNATURE_TILE_EDGE;
            tiles[row][col] += f32::from(a.abs_diff(b));
        }
        let norm = (SIGNATURE_TILE_EDGE * SIGNATURE_TILE_EDGE * 255) as f32;
        for cell in tiles.iter_mut().flatten() {
            *cell /= norm;
        }
        Some(tiles)
    }
}

/// Returns `true` when D3D11 `D3D11_TEXTURE2D_DESC::MiscFlags` marks DRM/protected content.
pub const fn is_protected_d3d11_texture(misc_flags: u32) -> bool {
    (misc_flags & (D3D11_MISC_RESTRICTED_CONTENT | D3D11_MISC_HW_PROTECTED)) != 0
}

/// Detects virtual/mirror display adapters known to silently ignore `WDA_EXCLUDEFROMCAPTURE`.
pub fn is_virtual_or_mirror_adapter(description: &str, device_id: &str) -> bool {
    let desc = description.to_ascii_lowercase();
    let id = device_id.to_ascii_lowercase();
    [
        "basic display",
        "basic render",
        "basicdisplay",
        "kvm",
        "remote display",
        "virtual display",
        "virtio",
        "qemu",
        "qxl",
        "vmware",
        "virtualbox",
        "hyper-v",
        "parallels",
    ]
    .iter()
    .any(|needle| desc.contains(needle))
        || [
            "ven_1af4",
            "ven_1b36",
            "ven_1234&dev_1111",
            "ven_15ad",
            "ven_80ee",
        ]
        .iter()
        .any(|needle| id.contains(needle))
}

/// Atomic epoch retirement guard allowing concurrent capture reads to detect topology/privacy resets.
#[derive(Debug, Default)]
pub struct CaptureEpoch {
    epoch: AtomicU64,
    active_reads: AtomicUsize,
}

impl CaptureEpoch {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(1),
            active_reads: AtomicUsize::new(0),
        }
    }

    /// Starts a tracked capture read bound to the current epoch.
    pub fn begin(&self) -> CaptureReadGuard<'_> {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.active_reads.fetch_add(1, Ordering::AcqRel);
        CaptureReadGuard { owner: self, epoch }
    }

    /// Advances the epoch so all in-flight [`CaptureReadGuard`]s observe `is_retired() == true`.
    pub fn retire(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn current(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn active_reads(&self) -> usize {
        self.active_reads.load(Ordering::Acquire)
    }
}

/// Scoped read handle tied to a [`CaptureEpoch`].
pub struct CaptureReadGuard<'a> {
    owner: &'a CaptureEpoch,
    epoch: u64,
}

impl CaptureReadGuard<'_> {
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn is_retired(&self) -> bool {
        self.owner.epoch.load(Ordering::Acquire) != self.epoch
    }
}

impl Drop for CaptureReadGuard<'_> {
    fn drop(&mut self) {
        self.owner.active_reads.fetch_sub(1, Ordering::Release);
    }
}

/// Active HUD exclusion strategy negotiated by [`WdaExclusionProbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionMode {
    /// Pixel-proof calibration verified that `WDA_EXCLUDEFROMCAPTURE` hides overlays from capture.
    VerifiedWdaNative,
    /// Native WDA exclusion could not be proven; capture pipeline MUST hide overlays around capture.
    FallbackHideOnCapture,
    /// Not yet probed or invalidated by `WM_DISPLAYCHANGE`.
    Unverified,
}

/// Why a capture must take the automatic hide-and-restore fallback path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionFallbackReason {
    AffinityLost,
    ProofMissing,
    TopologyChanged,
    DisplayUnverifiedForWgc,
    CalibrationFailed,
}

/// Summary returned by [`WdaExclusionProbe::pixel_proof_excluded`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WdaProbeResult {
    pub excluded: bool,
    pub mode: ExclusionMode,
    pub topology_revision: u64,
    pub verified_wgc_display_mask: u64,
    pub reason: Option<String>,
}

/// Computes the bitwise-inverted 1×1 RGBA overlay probe pixel for marker slot `index` (`0..3`).
pub const fn inverted_marker_pixel(index: usize) -> [u8; 4] {
    let base = (index % 3) * 4;
    [
        !CALIBRATION_MARKER_RGBA[base],
        !CALIBRATION_MARKER_RGBA[base + 1],
        !CALIBRATION_MARKER_RGBA[base + 2],
        255,
    ]
}

/// Platform/mock abstraction driving the 3×1 RGB calibration protocol for [`WdaExclusionProbe`].
pub trait WdaProbeBackend {
    /// Returns `(topology_revision, display_rects)` for all active outputs.
    fn display_topology(&mut self) -> Result<(u64, Vec<CaptureRect>), WinError>;
    /// Number of overlay HWNDs to test (`1..=3`: e.g. canvas, pill, panel).
    fn overlay_layer_count(&self) -> usize;
    /// Draws the non-excluded 3×1 backing marker at `(rect.x, rect.y)` and flushes DWM.
    fn show_backing_marker(&mut self, rect: CaptureRect, rgba: &[u8; 12]) -> Result<(), WinError>;
    /// Applies `WDA_EXCLUDEFROMCAPTURE`, paints the inverted 1×1 pixel on overlay layer `layer_idx`
    /// at `(x, y)`, shows it topmost without activation, and flushes DWM.
    fn show_excluded_overlay_pixel(
        &mut self,
        layer_idx: usize,
        x: i32,
        y: i32,
        inverted_rgba: [u8; 4],
    ) -> Result<(), WinError>;
    /// Reads back the 3×1 RGBA pixels at `(rect.x, rect.y)` via GDI/DXGI desktop capture.
    fn capture_marker_gdi(&mut self, rect: CaptureRect) -> Result<[u8; 12], WinError>;
    /// Optionally reads back the 3×1 RGBA pixels via WGC for `display_index` (`Ok(None)` if WGC unused).
    fn capture_marker_wgc(
        &mut self,
        display_index: usize,
        rect: CaptureRect,
    ) -> Result<Option<[u8; 12]>, WinError>;
    /// Verifies every overlay layer is visible and reports `GetWindowDisplayAffinity == WDA_EXCLUDEFROMCAPTURE`.
    fn verify_layers_affinity_retained(&mut self) -> bool;
    /// Hides and tears down all temporary calibration surfaces (always called on exit).
    fn teardown_calibration_surfaces(&mut self);
}

/// Pixel-proof `WDA_EXCLUDEFROMCAPTURE` verifier with `WM_DISPLAYCHANGE` invalidation and
/// guaranteed automatic hide-fallback contract.
#[derive(Debug, Clone)]
pub struct WdaExclusionProbe {
    topology_revision: u64,
    proof_revision: u64,
    verified_wgc_display_mask: u64,
    affinity_retained: bool,
    mode: ExclusionMode,
}

impl Default for WdaExclusionProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl WdaExclusionProbe {
    pub const fn new() -> Self {
        Self {
            topology_revision: 0,
            proof_revision: 0,
            verified_wgc_display_mask: 0,
            affinity_retained: false,
            mode: ExclusionMode::Unverified,
        }
    }

    pub const fn mode(&self) -> ExclusionMode {
        self.mode
    }

    pub const fn hide_fallback_required(&self) -> bool {
        !matches!(self.mode, ExclusionMode::VerifiedWdaNative)
    }

    pub const fn proof_revision(&self) -> u64 {
        self.proof_revision
    }

    pub const fn verified_wgc_display_mask(&self) -> u64 {
        self.verified_wgc_display_mask
    }

    /// Invalidates cached pixel proofs on `WM_DISPLAYCHANGE` or display reconfiguration.
    pub fn on_display_change(&mut self, new_topology_revision: u64) {
        self.topology_revision = new_topology_revision;
        self.proof_revision = 0;
        self.verified_wgc_display_mask = 0;
        self.mode = ExclusionMode::FallbackHideOnCapture;
    }

    /// Marks affinity lost (e.g., if `GetWindowDisplayAffinity` readback drops `WDA_EXCLUDEFROMCAPTURE`).
    pub fn on_affinity_lost(&mut self) {
        self.affinity_retained = false;
        self.proof_revision = 0;
        self.mode = ExclusionMode::FallbackHideOnCapture;
    }

    /// Runs the 3×1 RGB marker readback calibration across every active display.
    ///
    /// On ANY failure (backing mismatch, inverted pixel leaking into GDI/DXGI or WGC readback,
    /// affinity drop, or mid-probe topology change), automatically engages
    /// [`ExclusionMode::FallbackHideOnCapture`] and tears down calibration surfaces cleanly.
    pub fn pixel_proof_excluded(&mut self, backend: &mut dyn WdaProbeBackend) -> WdaProbeResult {
        self.proof_revision = 0;
        self.verified_wgc_display_mask = 0;
        self.affinity_retained = false;
        self.mode = ExclusionMode::FallbackHideOnCapture;

        let (initial_rev, displays) = match backend.display_topology() {
            Ok(v) if v.0 != 0 && !v.1.is_empty() => v,
            Ok(_) => {
                return WdaProbeResult {
                    excluded: false,
                    mode: ExclusionMode::FallbackHideOnCapture,
                    topology_revision: 0,
                    verified_wgc_display_mask: 0,
                    reason: Some("empty_or_zero_topology_revision".into()),
                };
            }
            Err(e) => {
                return WdaProbeResult {
                    excluded: false,
                    mode: ExclusionMode::FallbackHideOnCapture,
                    topology_revision: 0,
                    verified_wgc_display_mask: 0,
                    reason: Some(format!("topology_query_failed: {e}")),
                };
            }
        };
        self.topology_revision = initial_rev;

        let layer_count = backend.overlay_layer_count().clamp(1, 3);
        let mut wgc_mask = 0u64;
        let mut failure_reason: Option<String> = None;

        'displays: for (idx, disp) in displays.iter().enumerate() {
            if disp.width < 3 || disp.height < 1 {
                failure_reason = Some(format!("display_{idx}_too_small_for_marker"));
                break;
            }
            let marker_rect = CaptureRect {
                x: disp.x,
                y: disp.y,
                width: 3,
                height: 1,
            };

            if let Err(e) = backend.show_backing_marker(marker_rect, &CALIBRATION_MARKER_RGBA) {
                failure_reason = Some(format!("show_backing_marker_failed: {e}"));
                break;
            }
            match backend.capture_marker_gdi(marker_rect) {
                Ok(px) if px == CALIBRATION_MARKER_RGBA => {}
                Ok(_) => {
                    failure_reason =
                        Some(format!("backing_marker_readback_mismatch_display_{idx}"));
                    break;
                }
                Err(e) => {
                    failure_reason = Some(format!("backing_capture_failed: {e}"));
                    break;
                }
            }

            for layer_idx in 0..layer_count {
                let inv = inverted_marker_pixel(layer_idx);
                if let Err(e) = backend.show_excluded_overlay_pixel(
                    layer_idx,
                    marker_rect.x + layer_idx as i32,
                    marker_rect.y,
                    inv,
                ) {
                    failure_reason = Some(format!("show_overlay_layer_{layer_idx}_failed: {e}"));
                    break 'displays;
                }
            }

            // GDI/DXGI readback MUST still see the original backing marker, never the inverted overlay pixels.
            match backend.capture_marker_gdi(marker_rect) {
                Ok(px) if px == CALIBRATION_MARKER_RGBA => {}
                Ok(_) => {
                    failure_reason = Some(format!("overlay_pixels_leaked_into_gdi_display_{idx}"));
                    break;
                }
                Err(e) => {
                    failure_reason = Some(format!("post_overlay_gdi_capture_failed: {e}"));
                    break;
                }
            }

            // Optional WGC readback proof for this display output.
            match backend.capture_marker_wgc(idx, marker_rect) {
                Ok(Some(px)) if px == CALIBRATION_MARKER_RGBA => {
                    if let Some(bit) = 1u64.checked_shl(idx as u32) {
                        wgc_mask |= bit;
                    } else {
                        failure_reason = Some("display_index_exceeds_mask".into());
                        break;
                    }
                }
                Ok(Some(_)) => {
                    failure_reason = Some(format!("overlay_pixels_leaked_into_wgc_display_{idx}"));
                    break;
                }
                Ok(None) => {}
                Err(e) => {
                    failure_reason = Some(format!("wgc_probe_failed: {e}"));
                    break;
                }
            }

            if !backend.verify_layers_affinity_retained() {
                failure_reason = Some(format!("wda_affinity_not_retained_display_{idx}"));
                break;
            }
        }

        // Always withdraw calibration layers regardless of probe outcome.
        backend.teardown_calibration_surfaces();

        if failure_reason.is_none() {
            match backend.display_topology() {
                Ok((after_rev, _)) if after_rev == initial_rev => {}
                _ => {
                    failure_reason = Some("display_topology_changed_during_calibration".into());
                }
            }
        }

        if let Some(reason) = failure_reason {
            self.mode = ExclusionMode::FallbackHideOnCapture;
            self.affinity_retained = false;
            self.proof_revision = 0;
            self.verified_wgc_display_mask = 0;
            return WdaProbeResult {
                excluded: false,
                mode: self.mode,
                topology_revision: initial_rev,
                verified_wgc_display_mask: 0,
                reason: Some(reason),
            };
        }

        self.affinity_retained = true;
        self.proof_revision = initial_rev;
        self.verified_wgc_display_mask = wgc_mask;
        self.mode = ExclusionMode::VerifiedWdaNative;

        WdaProbeResult {
            excluded: true,
            mode: self.mode,
            topology_revision: initial_rev,
            verified_wgc_display_mask: wgc_mask,
            reason: None,
        }
    }

    /// Checks whether capture on `display_index` can rely on native WDA exclusion without hiding overlays.
    pub fn check_proof(
        &self,
        display_index: u32,
        require_wgc: bool,
    ) -> Result<(), ExclusionFallbackReason> {
        if !self.affinity_retained {
            return Err(ExclusionFallbackReason::AffinityLost);
        }
        if self.proof_revision == 0 {
            return Err(ExclusionFallbackReason::ProofMissing);
        }
        if self.proof_revision != self.topology_revision {
            return Err(ExclusionFallbackReason::TopologyChanged);
        }
        if require_wgc {
            let Some(bit) = 1u64.checked_shl(display_index) else {
                return Err(ExclusionFallbackReason::DisplayUnverifiedForWgc);
            };
            if (self.verified_wgc_display_mask & bit) == 0 {
                return Err(ExclusionFallbackReason::DisplayUnverifiedForWgc);
            }
        }
        Ok(())
    }

    /// Executes `capture` under the automatic exclusion contract:
    /// - If `check_proof` passes, runs `capture` directly with zero overlay flicker.
    /// - Otherwise hides overlays before `capture` and unconditionally restores them on exit
    ///   (including on error or unwind via an RAII drop guard).
    pub fn with_exclusion_contract<T, E>(
        &self,
        display_index: u32,
        require_wgc: bool,
        hide_overlays: impl FnOnce(),
        capture: impl FnOnce() -> Result<T, E>,
        restore_overlays: impl FnOnce(),
    ) -> Result<T, E> {
        if self.check_proof(display_index, require_wgc).is_ok() {
            return capture();
        }
        struct RestoreGuard<F: FnOnce()>(Option<F>);
        impl<F: FnOnce()> Drop for RestoreGuard<F> {
            fn drop(&mut self) {
                if let Some(f) = self.0.take() {
                    f();
                }
            }
        }
        hide_overlays();
        let _restore = RestoreGuard(Some(restore_overlays));
        capture()
    }
}

/// Converts a Win32 `QueryPerformanceCounter` `(counter, frequency)` pair into WinRT `TimeSpan`
/// 100-nanosecond ticks using `u128::div_ceil` so fractional pre-barrier ticks round UP.
pub fn qpc_to_winrt_100ns_ceil(counter: i64, frequency: i64) -> Option<i64> {
    if counter < 0 || frequency <= 0 {
        return None;
    }
    let numerator = (counter as u128).checked_mul(10_000_000)?;
    let ticks = numerator.div_ceil(frequency as u128);
    i64::try_from(ticks).ok()
}

/// Reads the live Win32 QPC `(counter, frequency)` pair.
pub fn query_qpc_now() -> Result<(i64, i64), WinError> {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
            fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
        }
        let mut freq = 0i64;
        let mut counter = 0i64;
        if unsafe { QueryPerformanceFrequency(&mut freq) } == 0 || freq <= 0 {
            return Err(WinError::Os("QueryPerformanceFrequency failed".into()));
        }
        if unsafe { QueryPerformanceCounter(&mut counter) } == 0 || counter < 0 {
            return Err(WinError::Os("QueryPerformanceCounter failed".into()));
        }
        Ok((counter, freq))
    }
    #[cfg(not(windows))]
    {
        Err(WinError::Os("Win32 QPC requires Windows".into()))
    }
}

/// Verdict returned by [`WgcQpcBarrier::check_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameFreshness {
    /// Frame timestamp is strictly at/after the barrier and strictly newer than the prior accepted frame.
    Fresh { frame_ticks_100ns: i64 },
    /// Frame was produced before the QPC barrier acknowledgement and MUST be dropped.
    PreBarrierDrop {
        frame_ticks_100ns: i64,
        barrier_ticks_100ns: i64,
    },
    /// Frame timestamp did not strictly advance past the previous accepted frame (duplicate/reused).
    NonMonotonicDrop {
        frame_ticks_100ns: i64,
        last_accepted_ticks_100ns: i64,
    },
}

/// Monotonic WGC frame freshness barrier backed by `u128::div_ceil` QPC conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgcQpcBarrier {
    barrier_ticks_100ns: i64,
    last_accepted_ticks_100ns: Option<i64>,
    dropped_stale_frames: u64,
    accepted_frames: u64,
}

impl WgcQpcBarrier {
    /// Constructs a barrier from an explicit `(counter, frequency)` QPC reading.
    pub fn from_qpc(counter: i64, frequency: i64) -> Result<Self, WinError> {
        let barrier_ticks_100ns = qpc_to_winrt_100ns_ceil(counter, frequency).ok_or_else(|| {
            WinError::Os(format!(
                "invalid QPC reading (counter={counter}, frequency={frequency})"
            ))
        })?;
        Ok(Self {
            barrier_ticks_100ns,
            last_accepted_ticks_100ns: None,
            dropped_stale_frames: 0,
            accepted_frames: 0,
        })
    }

    /// Captures a fresh live Win32 QPC barrier at the current instant.
    pub fn now() -> Result<Self, WinError> {
        let (counter, freq) = query_qpc_now()?;
        Self::from_qpc(counter, freq)
    }

    pub const fn barrier_ticks_100ns(&self) -> i64 {
        self.barrier_ticks_100ns
    }

    pub const fn last_accepted_ticks_100ns(&self) -> Option<i64> {
        self.last_accepted_ticks_100ns
    }

    pub const fn dropped_stale_frames(&self) -> u64 {
        self.dropped_stale_frames
    }

    pub const fn accepted_frames(&self) -> u64 {
        self.accepted_frames
    }

    /// Monotonically advances the barrier to a newer QPC reading (never moves backward).
    pub fn advance_to_qpc(&mut self, counter: i64, frequency: i64) -> Result<i64, WinError> {
        let next = qpc_to_winrt_100ns_ceil(counter, frequency).ok_or_else(|| {
            WinError::Os(format!(
                "invalid QPC reading (counter={counter}, frequency={frequency})"
            ))
        })?;
        self.barrier_ticks_100ns = self.barrier_ticks_100ns.max(next);
        Ok(self.barrier_ticks_100ns)
    }

    /// Evaluates an incoming WGC `Direct3D11CaptureFrame::SystemRelativeTime` (100 ns ticks).
    ///
    /// Drops any frame with timestamp `< barrier_ticks_100ns` or `<= last_accepted_ticks_100ns`.
    pub fn check_frame(&mut self, frame_ticks_100ns: i64) -> FrameFreshness {
        if frame_ticks_100ns < self.barrier_ticks_100ns {
            self.dropped_stale_frames = self.dropped_stale_frames.saturating_add(1);
            return FrameFreshness::PreBarrierDrop {
                frame_ticks_100ns,
                barrier_ticks_100ns: self.barrier_ticks_100ns,
            };
        }
        if let Some(prev) = self.last_accepted_ticks_100ns
            && frame_ticks_100ns <= prev
        {
            self.dropped_stale_frames = self.dropped_stale_frames.saturating_add(1);
            return FrameFreshness::NonMonotonicDrop {
                frame_ticks_100ns,
                last_accepted_ticks_100ns: prev,
            };
        }
        self.last_accepted_ticks_100ns = Some(frame_ticks_100ns);
        self.accepted_frames = self.accepted_frames.saturating_add(1);
        FrameFreshness::Fresh { frame_ticks_100ns }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn solid_bgra(w: u32, h: u32, bgra: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            out.extend_from_slice(&bgra);
        }
        out
    }

    #[test]
    fn zeroizing_buffer_wipes_bytes_explicitly_and_redacts_debug() {
        let mut buf = ZeroizingBuffer::new(vec![0xAA; 64]);
        let dbg = format!("{buf:?}");
        assert!(!dbg.contains("170"));
        assert!(dbg.contains("len: 64"));
        buf.zeroize_and_clear();
        assert!(buf.is_empty());

        let mut raw = [0xDEu8, 0xAD, 0xBE, 0xEF];
        volatile_zeroize_slice(&mut raw);
        assert_eq!(raw, [0, 0, 0, 0]);
    }

    #[test]
    fn frame_gate_two_phase_commit_and_admission_revocation() {
        let mut gate = FrameGate::new();
        let bgra_a = solid_bgra(64, 64, [10, 20, 30, 255]);
        let bgra_b = solid_bgra(64, 64, [200, 210, 220, 255]);
        let bounds = CaptureRect {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        };
        let stamp_1 = AdmissionStamp {
            binding: SurfaceBindingRef {
                surface_id: 7,
                binding_generation: 1,
            },
            visibility_revision: 1,
            protection_revision: 1,
            focus_generation: 1,
        };
        let frame1 = GateFrameInput {
            observation_id: 1,
            bounds,
            width: 64,
            height: 64,
            bgra: &bgra_a,
            monitor_topology_hash: 0x1111,
            active_window: None,
        };

        // Initial observation requires upload; uncommitted upload must NOT become baseline.
        let d1 = gate.observe_admitted(&frame1, stamp_1);
        assert_eq!(d1.reason, FrameReason::Initial);
        assert!(d1.send_frame);
        assert_eq!(gate.last_sent_observation_id(), None);

        // Wrong stamp or wrong id cannot commit.
        let wrong_stamp = AdmissionStamp {
            protection_revision: 2,
            ..stamp_1
        };
        assert!(!gate.commit_sent(1, Some(wrong_stamp)));
        assert!(!gate.commit_sent(99, Some(stamp_1)));
        assert!(gate.commit_sent(1, Some(stamp_1)));
        assert_eq!(gate.last_sent_observation_id(), Some(1));

        // Identical frame with same stamp is suppressed as Unchanged.
        let mut frame2 = frame1.clone();
        frame2.observation_id = 2;
        let d2 = gate.observe_admitted(&frame2, stamp_1);
        assert_eq!(d2.reason, FrameReason::Unchanged);
        assert!(!d2.send_frame);

        // Changed pixels produce ContentChanged + non-zero tile motion.
        let frame3 = GateFrameInput {
            observation_id: 3,
            bgra: &bgra_b,
            ..frame1.clone()
        };
        let d3 = gate.observe_admitted(&frame3, stamp_1);
        assert_eq!(d3.reason, FrameReason::ContentChanged);
        assert!(d3.send_frame);
        assert!(d3.dirty_rect.is_some());
        let motion = gate.tile_luma_motion().unwrap();
        assert!(motion[0][0] > 0.5);
        assert!(gate.commit_sent(3, Some(stamp_1)));

        // Admission change revokes & zeroizes baseline and forces Initial even on identical pixels.
        let frame4 = GateFrameInput {
            observation_id: 4,
            ..frame3
        };
        let d4 = gate.observe_admitted(&frame4, wrong_stamp);
        assert_eq!(d4.reason, FrameReason::Initial);
        assert!(d4.send_frame);
        assert_eq!(gate.last_sent_observation_id(), None);
    }

    struct MockWdaBackend {
        topology_rev: u64,
        topology_rev_after: u64,
        displays: Vec<CaptureRect>,
        leak_in_gdi: bool,
        leak_in_wgc: bool,
        affinity_ok: bool,
        teardown_count: usize,
        overlays_shown: bool,
    }

    impl WdaProbeBackend for MockWdaBackend {
        fn display_topology(&mut self) -> Result<(u64, Vec<CaptureRect>), WinError> {
            let rev = if self.teardown_count > 0 {
                self.topology_rev_after
            } else {
                self.topology_rev
            };
            Ok((rev, self.displays.clone()))
        }

        fn overlay_layer_count(&self) -> usize {
            3
        }

        fn show_backing_marker(
            &mut self,
            _rect: CaptureRect,
            _rgba: &[u8; 12],
        ) -> Result<(), WinError> {
            self.overlays_shown = false;
            Ok(())
        }

        fn show_excluded_overlay_pixel(
            &mut self,
            _layer_idx: usize,
            _x: i32,
            _y: i32,
            _inverted_rgba: [u8; 4],
        ) -> Result<(), WinError> {
            self.overlays_shown = true;
            Ok(())
        }

        fn capture_marker_gdi(&mut self, _rect: CaptureRect) -> Result<[u8; 12], WinError> {
            if self.overlays_shown && self.leak_in_gdi {
                let mut leaked = CALIBRATION_MARKER_RGBA;
                leaked[0..4].copy_from_slice(&inverted_marker_pixel(0));
                return Ok(leaked);
            }
            Ok(CALIBRATION_MARKER_RGBA)
        }

        fn capture_marker_wgc(
            &mut self,
            _display_index: usize,
            _rect: CaptureRect,
        ) -> Result<Option<[u8; 12]>, WinError> {
            if self.overlays_shown && self.leak_in_wgc {
                let mut leaked = CALIBRATION_MARKER_RGBA;
                leaked[4..8].copy_from_slice(&inverted_marker_pixel(1));
                return Ok(Some(leaked));
            }
            Ok(Some(CALIBRATION_MARKER_RGBA))
        }

        fn verify_layers_affinity_retained(&mut self) -> bool {
            self.affinity_ok
        }

        fn teardown_calibration_surfaces(&mut self) {
            self.teardown_count += 1;
            self.overlays_shown = false;
        }
    }

    #[test]
    fn wda_exclusion_probe_verifies_native_and_triggers_hide_fallback_on_leak_or_display_change() {
        let mut probe = WdaExclusionProbe::new();
        let mut ok_backend = MockWdaBackend {
            topology_rev: 11,
            topology_rev_after: 11,
            displays: vec![CaptureRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }],
            leak_in_gdi: false,
            leak_in_wgc: false,
            affinity_ok: true,
            teardown_count: 0,
            overlays_shown: false,
        };

        let res = probe.pixel_proof_excluded(&mut ok_backend);
        assert!(res.excluded);
        assert_eq!(res.mode, ExclusionMode::VerifiedWdaNative);
        assert_eq!(res.verified_wgc_display_mask, 1);
        assert_eq!(ok_backend.teardown_count, 1);
        assert_eq!(probe.check_proof(0, true), Ok(()));

        // Native proof skips hide/restore completely.
        let hidden = Cell::new(false);
        let restored = Cell::new(false);
        let out: Result<u32, ()> = probe.with_exclusion_contract(
            0,
            true,
            || hidden.set(true),
            || Ok(42),
            || restored.set(true),
        );
        assert_eq!(out, Ok(42));
        assert!(!hidden.get());
        assert!(!restored.get());

        // WM_DISPLAYCHANGE invalidates proof -> engages automatic hide/restore even when capture errors.
        probe.on_display_change(12);
        assert!(probe.hide_fallback_required());
        assert_eq!(
            probe.check_proof(0, false),
            Err(ExclusionFallbackReason::ProofMissing)
        );
        let err_out: Result<(), &'static str> = probe.with_exclusion_contract(
            0,
            false,
            || hidden.set(true),
            || Err("capture_failed"),
            || restored.set(true),
        );
        assert_eq!(err_out, Err("capture_failed"));
        assert!(hidden.get());
        assert!(restored.get());

        // Simulated WDA failure (inverted overlay pixel leaks into GDI) cleanly forces fallback.
        let mut leaky = MockWdaBackend {
            leak_in_gdi: true,
            teardown_count: 0,
            ..ok_backend
        };
        let leak_res = probe.pixel_proof_excluded(&mut leaky);
        assert!(!leak_res.excluded);
        assert_eq!(leak_res.mode, ExclusionMode::FallbackHideOnCapture);
        assert_eq!(leaky.teardown_count, 1);
        assert!(probe.hide_fallback_required());

        // Mid-calibration display topology change fails closed into hide fallback.
        let mut racing = MockWdaBackend {
            topology_rev: 20,
            topology_rev_after: 21,
            leak_in_gdi: false,
            leak_in_wgc: false,
            teardown_count: 0,
            ..leaky
        };
        let race_res = probe.pixel_proof_excluded(&mut racing);
        assert!(!race_res.excluded);
        assert_eq!(race_res.mode, ExclusionMode::FallbackHideOnCapture);
        assert_eq!(racing.teardown_count, 1);

        // WGC leak fails closed even when GDI passes.
        let mut wgc_leaky = MockWdaBackend {
            topology_rev: 22,
            topology_rev_after: 22,
            leak_in_gdi: false,
            leak_in_wgc: true,
            teardown_count: 0,
            ..racing
        };
        let wgc_res = probe.pixel_proof_excluded(&mut wgc_leaky);
        assert!(!wgc_res.excluded);
        assert_eq!(wgc_res.mode, ExclusionMode::FallbackHideOnCapture);
        assert_eq!(wgc_leaky.teardown_count, 1);
    }

    #[test]
    fn wgc_qpc_barrier_rounds_up_fractional_ticks_and_enforces_strict_monotonicity() {
        // 1 tick at 3 MHz = 3.333... WinRT 100ns units -> div_ceil MUST round up to 4!
        assert_eq!(qpc_to_winrt_100ns_ceil(1, 3_000_000), Some(4));
        // Exact multiple: 10 MHz counter == 100ns ticks directly.
        assert_eq!(qpc_to_winrt_100ns_ceil(500, 10_000_000), Some(500));
        // Large counter that would overflow i64 * 10_000_000 succeeds cleanly via u128::div_ceil.
        assert_eq!(
            qpc_to_winrt_100ns_ceil(1_000_000_000_000, 10_000_000),
            Some(1_000_000_000_000)
        );
        // Invalid inputs fail closed.
        assert_eq!(qpc_to_winrt_100ns_ceil(-1, 10_000_000), None);
        assert_eq!(qpc_to_winrt_100ns_ceil(100, 0), None);
        assert_eq!(qpc_to_winrt_100ns_ceil(100, -5), None);

        let mut barrier = WgcQpcBarrier::from_qpc(1, 3_000_000).unwrap();
        assert_eq!(barrier.barrier_ticks_100ns(), 4);

        // Pre-barrier frame (3 < 4) dropped!
        assert_eq!(
            barrier.check_frame(3),
            FrameFreshness::PreBarrierDrop {
                frame_ticks_100ns: 3,
                barrier_ticks_100ns: 4,
            }
        );
        // First frame at barrier (4 >= 4) accepted.
        assert_eq!(
            barrier.check_frame(4),
            FrameFreshness::Fresh {
                frame_ticks_100ns: 4
            }
        );
        // Duplicate timestamp (4 <= 4) rejected as non-monotonic.
        assert_eq!(
            barrier.check_frame(4),
            FrameFreshness::NonMonotonicDrop {
                frame_ticks_100ns: 4,
                last_accepted_ticks_100ns: 4,
            }
        );
        // Newer frame (5 > 4) accepted.
        assert_eq!(
            barrier.check_frame(5),
            FrameFreshness::Fresh {
                frame_ticks_100ns: 5
            }
        );
        assert_eq!(barrier.accepted_frames(), 2);
        assert_eq!(barrier.dropped_stale_frames(), 2);

        // Advancing barrier is strictly monotonic (never moves backward).
        assert_eq!(barrier.advance_to_qpc(0, 10_000_000).unwrap(), 4);
        assert_eq!(barrier.advance_to_qpc(10, 10_000_000).unwrap(), 10);
        assert!(matches!(
            barrier.check_frame(9),
            FrameFreshness::PreBarrierDrop { .. }
        ));
    }

    #[test]
    fn protected_texture_virtual_adapter_and_capture_epoch_helpers() {
        assert!(is_protected_d3d11_texture(D3D11_MISC_RESTRICTED_CONTENT));
        assert!(is_protected_d3d11_texture(D3D11_MISC_HW_PROTECTED));
        assert!(!is_protected_d3d11_texture(0));

        assert!(is_virtual_or_mirror_adapter(
            "Microsoft Basic Display Adapter",
            ""
        ));
        assert!(is_virtual_or_mirror_adapter(
            "GPU",
            "PCI\\VEN_1AF4&DEV_1050"
        ));
        assert!(!is_virtual_or_mirror_adapter(
            "NVIDIA GeForce RTX 4090",
            "PCI\\VEN_10DE&DEV_2684"
        ));

        let epoch = CaptureEpoch::new();
        let g = epoch.begin();
        assert_eq!(epoch.active_reads(), 1);
        assert!(!g.is_retired());
        epoch.retire();
        assert!(g.is_retired());
        drop(g);
        assert_eq!(epoch.active_reads(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn live_win32_qpc_barrier_initializes() {
        let b1 = WgcQpcBarrier::now().expect("QPC available on Windows");
        let b2 = WgcQpcBarrier::now().expect("QPC available on Windows");
        assert!(b2.barrier_ticks_100ns() >= b1.barrier_ticks_100ns());
    }
}
