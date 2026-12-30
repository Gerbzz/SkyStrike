//! 5-Role Routing (`Speech`, `Brain`, `Decide`, `Motor`, `Verify`) and 4-Stage Precision
//! Grounding Cascade:
//!
//! 1. **Stage 1 — SHM UIA Exact/Fuzzy Match (`< 2 ms`, 0 tokens):** Matches enabled, non-password
//!    [`UiElement`] controls within the active ROI, delegating ties to [`Decider::rerank_candidates`].
//! 2. **Stage 2 — ROI-Gated OCR Hit Match:** Triggers automatically when UIA yields `< 4` named
//!    non-container nodes inside the ROI, matching single words and contiguous multi-word spans.
//! 3. **Stage 3 — `GroundingCache`:** Pure-Rust deterministic 64-bit hash + canonical geometry
//!    tuple + exact raw-byte viewport verification (byte-bounded LRU).
//! 4. **Stage 4 — VLM / Local Grounder + `RefineMode::Auto` 2-Pass Coarse-to-Fine 1:1 Zoom Crop:**
//!    Automatically triggers pass-2 1:1 zoom whenever the coarse target is `<= 24 px` (delivered)
//!    or `crowded() >= 4` contrast edges within 48 px, guarded by the **`80 px / 8%` sibling-jump
//!    sanity rejector** and [`Decider::rerank_candidates`] multi-candidate disambiguation.

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use skystrike_core::UiElement;
use skystrike_core::affine::{IntPoint2D, IntRect};

use crate::ProviderError;
use crate::router::ProviderRoute;

/// Default minimum named non-container UIA nodes required before skipping Stage-2 OCR.
pub const DEFAULT_OCR_GATE_MIN_UIA_NODES: usize = 4;

/// Default maximum byte budget for [`GroundingCache`] (32 MiB).
pub const DEFAULT_GROUNDING_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Default maximum LRU entry count for [`GroundingCache`].
pub const DEFAULT_GROUNDING_CACHE_CAPACITY: usize = 8;

/// Maximum target extent (delivered pixels) considered small enough to require 2-pass zoom.
pub const ZOOM_SMALL_TARGET_PX: f64 = 24.0;

/// Minimum local contrast edge transitions within a 48 px scan window to classify a hit as crowded.
pub const CROWDED_EDGE_THRESHOLD: usize = 4;

/// Minimum per-channel RGB delta (`0..=255`) counted as a visual contrast edge by [`RgbaFrame::crowded`].
pub const CROWDED_CONTRAST_DELTA: u8 = 32;

/// Minimum absolute jump threshold (px) for the 2-pass zoom sibling-jump rejector.
pub const MAX_SIBLING_JUMP_PX: f64 = 80.0;

/// Minimum relative jump threshold (`8%` of `min(roi.width, roi.height)`) for the sibling-jump rejector.
pub const MAX_SIBLING_JUMP_FRACTION: f64 = 0.08;

/// Maximum number of ambiguous candidates accepted for reranking.
pub const MAX_GROUNDING_CANDIDATES: usize = 64;

/// Boxed async future alias used by pluggable grounder traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

// ---------------------------------------------------------------------------
// 5-Role Routing & Motor Mode
// ---------------------------------------------------------------------------

/// Five orthogonal cognitive/execution roles in SkyStrike's routing architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleId {
    Speech,
    Brain,
    Decide,
    Motor,
    Verify,
}

impl RoleId {
    pub const ALL: &'static [Self] = &[
        Self::Speech,
        Self::Brain,
        Self::Decide,
        Self::Motor,
        Self::Verify,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Speech => "speech",
            Self::Brain => "brain",
            Self::Decide => "decide",
            Self::Motor => "motor",
            Self::Verify => "verify",
        }
    }
}

/// Controls whether the Brain model emits raw coordinates (`Direct`) or is restricted to
/// semantic target queries resolved by the 4-stage grounder (`Grounded`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorMode {
    /// Brain may emit explicit desktop/normalized coordinates directly.
    #[default]
    Direct,
    /// Brain schemas forbid raw coordinates and must emit semantic `{"query": "..."}` targets.
    Grounded,
}

impl MotorMode {
    pub const fn allows_raw_brain_coordinates(self) -> bool {
        matches!(self, Self::Direct)
    }
}

/// Concrete binding for a single [`RoleId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleRoute {
    /// Built-in or named profile (e.g. `"local"`, `"direct"`, `"os"`, `"disabled"`).
    Named(String),
    /// Explicit provider + model + optional timeout override.
    WithModel {
        provider: ProviderRoute,
        model: String,
        timeout_secs: Option<u64>,
    },
}

/// Complete 5-role routing table + motor grounding mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FiveRoleRouter {
    pub speech: RoleRoute,
    pub brain: RoleRoute,
    pub decide: RoleRoute,
    pub motor: RoleRoute,
    pub verify: RoleRoute,
    pub motor_mode: MotorMode,
}

impl Default for FiveRoleRouter {
    fn default() -> Self {
        Self {
            speech: RoleRoute::Named("local_onnx".into()),
            brain: RoleRoute::Named("disabled".into()),
            decide: RoleRoute::Named("local".into()),
            motor: RoleRoute::Named("direct".into()),
            verify: RoleRoute::Named("os".into()),
            motor_mode: MotorMode::Direct,
        }
    }
}

impl FiveRoleRouter {
    pub fn route_for(&self, role: RoleId) -> &RoleRoute {
        match role {
            RoleId::Speech => &self.speech,
            RoleId::Brain => &self.brain,
            RoleId::Decide => &self.decide,
            RoleId::Motor => &self.motor,
            RoleId::Verify => &self.verify,
        }
    }

    pub fn set_route(&mut self, role: RoleId, route: RoleRoute) {
        match role {
            RoleId::Speech => self.speech = route,
            RoleId::Brain => self.brain = route,
            RoleId::Decide => self.decide = route,
            RoleId::Motor => self.motor = route,
            RoleId::Verify => self.verify = route,
        }
    }

    pub fn with_motor_mode(mut self, mode: MotorMode) -> Self {
        self.motor_mode = mode;
        self
    }

    /// Enforces `MotorMode::Grounded`: rejects raw coordinate fields (`x`, `y`, `x1`, `y1`,
    /// `x2`, `y2`, `coordinate`, `point`) in Brain tool calls and requires a non-empty `query`.
    pub fn validate_brain_tool_args(&self, args: &Value) -> Result<(), ProviderError> {
        if self.motor_mode.allows_raw_brain_coordinates() {
            return Ok(());
        }
        let obj = args.as_object().ok_or_else(|| {
            ProviderError::PolicyRejected(
                "grounded Brain tool arguments must be a JSON object".into(),
            )
        })?;
        for forbidden in ["x", "y", "x1", "y1", "x2", "y2", "coordinate", "point"] {
            if obj.contains_key(forbidden) {
                return Err(ProviderError::PolicyRejected(format!(
                    "MotorMode::Grounded forbids raw coordinate field '{forbidden}' in Brain tool calls; emit a semantic 'query' instead"
                )));
            }
        }
        let has_query = obj
            .get("query")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_query {
            return Err(ProviderError::PolicyRejected(
                "MotorMode::Grounded requires a non-empty semantic 'query' field".into(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Frame, Normalized Point, and Contrast Crowd Detection
// ---------------------------------------------------------------------------

/// Normalized 2D coordinate in `[0.0, 1.0] × [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormPoint {
    pub x: f64,
    pub y: f64,
}

impl NormPoint {
    pub fn new(x: f64, y: f64) -> Result<Self, ProviderError> {
        if !x.is_finite()
            || !y.is_finite()
            || !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
        {
            return Err(ProviderError::Transport(format!(
                "normalized point ({x}, {y}) is outside [0.0, 1.0]"
            )));
        }
        Ok(Self { x, y })
    }

    /// Maps this normalized point inside `rect` to an integer pixel inside `rect`.
    pub fn to_pixel(self, rect: IntRect) -> Result<IntPoint2D, ProviderError> {
        if rect.is_empty() {
            return Err(ProviderError::Config(
                "cannot map normalized point onto empty rectangle".into(),
            ));
        }
        let ox = (self.x * f64::from(rect.width - 1)).round() as i64;
        let oy = (self.y * f64::from(rect.height - 1)).round() as i64;
        Ok(IntPoint2D {
            x: (i64::from(rect.x) + ox) as i32,
            y: (i64::from(rect.y) + oy) as i32,
        })
    }

    /// Maps a pixel inside `rect` to a normalized point in `[0.0, 1.0]`.
    pub fn from_pixel(point: IntPoint2D, rect: IntRect) -> Result<Self, ProviderError> {
        if !rect.contains(point.x, point.y) {
            return Err(ProviderError::Config(
                "pixel lies outside source rectangle".into(),
            ));
        }
        let nx = if rect.width <= 1 {
            0.0
        } else {
            (f64::from(point.x) - f64::from(rect.x)) / f64::from(rect.width - 1)
        };
        let ny = if rect.height <= 1 {
            0.0
        } else {
            (f64::from(point.y) - f64::from(rect.y)) / f64::from(rect.height - 1)
        };
        Self::new(nx, ny)
    }

    /// Re-projects a normalized point from `from` ROI coordinates into `to` enclosing coordinates.
    pub fn project_between(self, from: IntRect, to: IntRect) -> Result<Self, ProviderError> {
        if from.is_empty() || to.is_empty() {
            return Err(ProviderError::Config(
                "cannot project between empty rectangles".into(),
            ));
        }
        if from == to {
            return Ok(self);
        }
        let nx = (f64::from(from.x) - f64::from(to.x) + self.x * f64::from(from.width - 1))
            / f64::from((to.width - 1).max(1));
        let ny = (f64::from(from.y) - f64::from(to.y) + self.y * f64::from(from.height - 1))
            / f64::from((to.height - 1).max(1));
        Self::new(nx.clamp(0.0, 1.0), ny.clamp(0.0, 1.0))
    }
}

/// Zero-dependency RGBA8 image raster owned by the grounding pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaFrame {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, ProviderError> {
        if width == 0 || height == 0 {
            return Err(ProviderError::Config(
                "RGBA frame dimensions must be positive".into(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ProviderError::Config("RGBA frame dimensions overflow".into()))?;
        if pixels.len() != expected {
            return Err(ProviderError::Config(format!(
                "RGBA buffer length {} does not match {}x{}x4 ({expected})",
                pixels.len(),
                width,
                height
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Result<Self, ProviderError> {
        if width == 0 || height == 0 {
            return Err(ProviderError::Config(
                "RGBA frame dimensions must be positive".into(),
            ));
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| ProviderError::Config("RGBA frame dimensions overflow".into()))?;
        let mut pixels = Vec::with_capacity(count * 4);
        for _ in 0..count {
            pixels.extend_from_slice(&rgba);
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        Some([
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ])
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.pixels[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Crops a sub-rectangle expressed in pixel coordinates relative to `frame_origin`.
    pub fn crop_desktop_roi(
        &self,
        frame_bounds: IntRect,
        roi: IntRect,
    ) -> Result<Self, ProviderError> {
        if !frame_bounds.contains_rect(roi) {
            return Err(ProviderError::Config(
                "grounding ROI lies outside observation frame bounds".into(),
            ));
        }
        // Map desktop ROI into frame raster pixels cleanly.
        let scale_x = f64::from(self.width) / f64::from(frame_bounds.width.max(1));
        let scale_y = f64::from(self.height) / f64::from(frame_bounds.height.max(1));
        let x0 = (((i64::from(roi.x) - i64::from(frame_bounds.x)) as f64) * scale_x)
            .floor()
            .clamp(0.0, f64::from(self.width - 1)) as u32;
        let y0 = (((i64::from(roi.y) - i64::from(frame_bounds.y)) as f64) * scale_y)
            .floor()
            .clamp(0.0, f64::from(self.height - 1)) as u32;
        let cw = ((f64::from(roi.width) * scale_x).ceil() as u32)
            .max(1)
            .min(self.width - x0);
        let ch = ((f64::from(roi.height) * scale_y).ceil() as u32)
            .max(1)
            .min(self.height - y0);

        if x0 == 0 && y0 == 0 && cw == self.width && ch == self.height {
            return Ok(self.clone());
        }
        let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 4);
        let stride = (self.width as usize) * 4;
        for row in y0..(y0 + ch) {
            let start = (row as usize) * stride + (x0 as usize) * 4;
            out.extend_from_slice(&self.pixels[start..start + (cw as usize) * 4]);
        }
        Self::new(cw, ch, out)
    }

    /// Counts horizontal and vertical visual contrast transitions (`>= 32` RGB channel delta)
    /// across a 48 px span centered on `point`. Returns `true` when either axis has `>= 4` edges.
    pub fn crowded(&self, point: NormPoint) -> bool {
        let cx = (point.x * f64::from(self.width - 1)).round() as u32;
        let cy = (point.y * f64::from(self.height - 1)).round() as u32;
        let count_edges = |start_x: u32, start_y: u32, dx: u32, dy: u32| -> usize {
            let Some(mut last) = self.pixel(start_x, start_y) else {
                return 0;
            };
            let mut edges = 0usize;
            for step in 1..=48u32 {
                let Some(px) = self.pixel(start_x + step * dx, start_y + step * dy) else {
                    break;
                };
                if (0..3).any(|ch| px[ch].abs_diff(last[ch]) >= CROWDED_CONTRAST_DELTA) {
                    edges += 1;
                }
                last = px;
            }
            edges
        };
        count_edges(cx.saturating_sub(24), cy, 1, 0) >= CROWDED_EDGE_THRESHOLD
            || count_edges(cx, cy.saturating_sub(24), 0, 1) >= CROWDED_EDGE_THRESHOLD
    }
}

// ---------------------------------------------------------------------------
// Stage 3: Deterministic GroundingCache (Hash + Geometry Tuple + Exact Raw Bytes)
// ---------------------------------------------------------------------------

/// Pure-Rust deterministic 64-bit hash with avalanche mixing (zero external crates).
pub fn deterministic_bytes_hash64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET ^ (bytes.len() as u64);
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        h ^= word;
        h = h.wrapping_mul(FNV_PRIME);
        h ^= h >> 33;
    }
    for &b in remainder {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    // SplitMix64 finalizer for clean avalanche across all 64 bits.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Complete geometry tuple hashed and compared verbatim inside [`GroundingCacheKey`] so a hit
/// can never cross monitors, DPI scales, window bounds, or resized rasters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundingGeometryTuple {
    pub observation_bounds: IntRect,
    pub frame_dimensions: (u32, u32),
    pub viewport_dimensions: (u32, u32),
    pub active_window_bounds: Option<IntRect>,
    pub monitor_bounds: Vec<IntRect>,
}

impl GroundingGeometryTuple {
    /// Deterministic big-endian byte encoding (no map-order or float non-determinism).
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.monitor_bounds.len() * 16);
        let push_rect = |buf: &mut Vec<u8>, r: IntRect| {
            buf.extend_from_slice(&r.x.to_be_bytes());
            buf.extend_from_slice(&r.y.to_be_bytes());
            buf.extend_from_slice(&r.width.to_be_bytes());
            buf.extend_from_slice(&r.height.to_be_bytes());
        };
        push_rect(&mut out, self.observation_bounds);
        out.extend_from_slice(&self.frame_dimensions.0.to_be_bytes());
        out.extend_from_slice(&self.frame_dimensions.1.to_be_bytes());
        out.extend_from_slice(&self.viewport_dimensions.0.to_be_bytes());
        out.extend_from_slice(&self.viewport_dimensions.1.to_be_bytes());
        match self.active_window_bounds {
            Some(r) => {
                out.push(1);
                push_rect(&mut out, r);
            }
            None => out.push(0),
        }
        out.extend_from_slice(&(self.monitor_bounds.len() as u32).to_be_bytes());
        for &mon in &self.monitor_bounds {
            push_rect(&mut out, mon);
        }
        out
    }
}

/// Cache key excluding `observation_id` so unchanged frames reuse grounded targets safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundingCacheKey {
    pub digest: u64,
    pub query: String,
    pub roi: IntRect,
    pub geometry_bytes: Vec<u8>,
}

impl GroundingCacheKey {
    pub fn new(
        viewport_bytes: &[u8],
        normalized_query: &str,
        roi: IntRect,
        geometry: &GroundingGeometryTuple,
    ) -> Self {
        Self {
            digest: deterministic_bytes_hash64(viewport_bytes),
            query: normalized_query.to_owned(),
            roi,
            geometry_bytes: geometry.to_canonical_bytes(),
        }
    }
}

/// Cached ROI-relative normalized target point and optional signed desktop bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CachedGrounding {
    pub point: NormPoint,
    pub bounds: Option<IntRect>,
}

struct CacheEntry {
    key: GroundingCacheKey,
    viewport_bytes: Box<[u8]>,
    value: CachedGrounding,
    bytes: usize,
}

/// Byte-budgeted LRU grounding cache verifying hash, geometry tuple, AND exact raw viewport bytes.
pub struct GroundingCache {
    capacity: usize,
    max_bytes: usize,
    retained_bytes: usize,
    entries: VecDeque<CacheEntry>,
}

impl Default for GroundingCache {
    fn default() -> Self {
        Self::with_limits(
            DEFAULT_GROUNDING_CACHE_CAPACITY,
            DEFAULT_GROUNDING_CACHE_MAX_BYTES,
        )
    }
}

impl GroundingCache {
    pub fn new(capacity: usize) -> Self {
        Self::with_limits(capacity, DEFAULT_GROUNDING_CACHE_MAX_BYTES)
    }

    pub fn with_limits(capacity: usize, max_bytes: usize) -> Self {
        Self {
            capacity,
            max_bytes,
            retained_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Looks up a cached target, strictly requiring BOTH key equality (hash + query + ROI +
    /// geometry tuple) AND exact raw-byte equality against `viewport_bytes`.
    pub fn lookup(
        &mut self,
        key: &GroundingCacheKey,
        viewport_bytes: &[u8],
    ) -> Option<CachedGrounding> {
        let index = self
            .entries
            .iter()
            .position(|e| &e.key == key && e.viewport_bytes.as_ref() == viewport_bytes)?;
        let entry = self.entries.remove(index)?;
        let value = entry.value;
        self.entries.push_front(entry);
        Some(value)
    }

    /// Inserts or updates an entry, evicting LRU items whenever capacity or byte budget is exceeded.
    pub fn insert(
        &mut self,
        key: GroundingCacheKey,
        viewport_bytes: &[u8],
        value: CachedGrounding,
    ) {
        let bytes = size_of::<CacheEntry>()
            + key.query.capacity()
            + key.geometry_bytes.capacity()
            + viewport_bytes.len();
        if self.capacity == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(index) = self.entries.iter().position(|entry| entry.key == key)
            && let Some(removed) = self.entries.remove(index)
        {
            self.retained_bytes = self.retained_bytes.saturating_sub(removed.bytes);
        }
        while self.entries.len() >= self.capacity
            || self.retained_bytes > self.max_bytes.saturating_sub(bytes)
        {
            if let Some(evicted) = self.entries.pop_back() {
                self.retained_bytes = self.retained_bytes.saturating_sub(evicted.bytes);
            } else {
                break;
            }
        }
        self.retained_bytes += bytes;
        self.entries.push_front(CacheEntry {
            key,
            viewport_bytes: viewport_bytes.into(),
            value,
            bytes,
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.retained_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// Decider::rerank_candidates
// ---------------------------------------------------------------------------

/// Candidate returned by any grounding stage when multiple plausible controls match a query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingCandidate {
    pub label: String,
    pub point: NormPoint,
    pub bounds: Option<IntRect>,
    pub score: f32,
}

/// Input to [`Decider::rerank_candidates`].
#[derive(Debug, Clone, PartialEq)]
pub struct RerankInput {
    pub query: String,
    pub candidates: Vec<String>,
    pub has_duplicate_labels: bool,
}

impl RerankInput {
    /// Builds a rerank payload from [`GroundingCandidate`]s. When duplicate labels appear
    /// (e.g. two `"Delete"` buttons), enriches every entry with its coordinates and box dimensions
    /// so a visual or spatial decider can disambiguate them reliably.
    pub fn from_candidates(
        query: &str,
        options: &[GroundingCandidate],
        frame_dims: (u32, u32),
    ) -> Self {
        let mut seen = HashSet::new();
        let repeated = options
            .iter()
            .any(|c| !seen.insert(normalize_text(&c.label)));
        let candidates = options
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                if !repeated {
                    c.label.clone()
                } else {
                    let mut desc = format!(
                        "candidate_{idx} {:?} at normalized ({:.3}, {:.3})",
                        c.label, c.point.x, c.point.y
                    );
                    if let Some(b) = c.bounds {
                        desc.push_str(&format!(
                            ", box (x={}, y={}, w={}, h={}) on {}x{} frame",
                            b.x, b.y, b.width, b.height, frame_dims.0, frame_dims.1
                        ));
                    }
                    desc
                }
            })
            .collect();
        Self {
            query: query.to_owned(),
            candidates,
            has_duplicate_labels: repeated,
        }
    }
}

/// Decision emitted by [`Decider::rerank_candidates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankVerdict {
    /// Zero-based index of the uniquely selected candidate.
    Selected { index: usize },
    /// Candidates could not be uniquely disambiguated.
    Uncertain,
}

/// Candidate disambiguation role (`RoleId::Decide`).
pub trait Decider: Send + Sync {
    fn rerank_candidates(&self, input: &RerankInput) -> Result<RerankVerdict, ProviderError>;
}

/// Deterministic zero-token local decider matching exact normalized labels and stripped
/// `"the <label> button"` phrasings while refusing ambiguous ties.
#[derive(Debug, Default, Clone, Copy)]
pub struct LocalDecider;

impl Decider for LocalDecider {
    fn rerank_candidates(&self, input: &RerankInput) -> Result<RerankVerdict, ProviderError> {
        if input.candidates.is_empty() || input.candidates.len() > MAX_GROUNDING_CANDIDATES {
            return Ok(RerankVerdict::Uncertain);
        }
        let query = normalize_text(&input.query);
        if query.is_empty() {
            return Ok(RerankVerdict::Uncertain);
        }
        let subject = strip_ui_filler(&query);

        let mut best_score = 0u8;
        let mut winner = RerankVerdict::Uncertain;

        for (index, raw_label) in input.candidates.iter().enumerate() {
            let label = normalize_text(raw_label);
            if label.is_empty() {
                continue;
            }
            let score = if label == query {
                3
            } else if label == subject {
                2
            } else if !subject.is_empty()
                && label
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .windows(subject.split_whitespace().count())
                    .any(|w| w.join(" ") == subject)
            {
                1
            } else {
                0
            };
            if score == 0 {
                continue;
            }
            if score > best_score {
                best_score = score;
                winner = RerankVerdict::Selected { index };
            } else if score == best_score {
                winner = RerankVerdict::Uncertain;
            }
        }
        Ok(winner)
    }
}

// ---------------------------------------------------------------------------
// Stage 2 OCR & Stage 4 VLM Contracts + 2-Pass Zoom Helpers
// ---------------------------------------------------------------------------

/// Extracted OCR word/span passed into or produced by Stage 2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrWordHit {
    pub text: String,
    /// `[left, top, right, bottom]` in desktop pixels.
    pub bounds: [i32; 4],
    pub line_index: usize,
    pub confidence: f32,
}

/// Pluggable Stage-2 OCR provider (bridged to `skystrike_win::ocr::WinRtOcrEngine` in apps).
pub trait OcrProvider: Send + Sync {
    fn extract_words(
        &self,
        frame: &RgbaFrame,
        frame_bounds: IntRect,
        roi: IntRect,
    ) -> Result<Vec<OcrWordHit>, ProviderError>;
}

/// No-op OCR provider used when OCR is disabled or pre-supplied via observation hints.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopOcrProvider;

impl OcrProvider for NoopOcrProvider {
    fn extract_words(
        &self,
        _frame: &RgbaFrame,
        _frame_bounds: IntRect,
        _roi: IntRect,
    ) -> Result<Vec<OcrWordHit>, ProviderError> {
        Ok(Vec::new())
    }
}

/// 2-pass zoom refinement policy for Stage 4 VLM localization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefineMode {
    Off,
    #[default]
    Auto,
    Always,
}

/// Coordinate scale emitted by a VLM grounder backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundingSpace {
    Pixel,
    Normalized,
    #[default]
    Norm1000,
}

/// Request issued to a Stage-4 VLM or local grounding model.
#[derive(Debug, Clone)]
pub struct VlmLocateRequest {
    pub query: String,
    pub roi: IntRect,
    pub crop_frame: Arc<RgbaFrame>,
    /// Effective delivered dimensions seen by the VLM (may be downscaled from `crop_frame`).
    pub delivered_size: (u32, u32),
    pub requested_space: GroundingSpace,
    pub pass_index: u8,
}

/// Response returned by a Stage-4 VLM grounder backend.
#[derive(Debug, Clone, PartialEq)]
pub enum VlmLocateResponse {
    NotFound,
    Target {
        /// Point normalized `[0.0, 1.0]` inside the request's `roi`.
        point: NormPoint,
        /// Optional signed desktop bounds of the located target.
        bounds: Option<IntRect>,
    },
    Candidates(Vec<GroundingCandidate>),
}

/// Pluggable async Stage-4 VLM / local grounding backend.
pub trait VlmGrounder: Send + Sync {
    fn locate<'a>(
        &'a self,
        req: VlmLocateRequest,
    ) -> BoxFuture<'a, Result<VlmLocateResponse, ProviderError>>;
}

/// Computes whether a coarse Stage-4 hit warrants a second 1:1 zoomed pass under [`RefineMode::Auto`].
///
/// Triggers when the delivered image was downscaled relative to `viewport` AND either:
/// - the target box in delivered pixels is `<= 24 px` wide or tall (or no bounds were returned), AND
/// - the local neighborhood is crowded (`>= 4` contrast edges within 48 px) OR the source is
///   at least `2x` downscaled with a point-only reply.
pub fn needs_zoom_refinement(
    viewport: &RgbaFrame,
    delivered_size: (u32, u32),
    roi: IntRect,
    point: NormPoint,
    bounds: Option<IntRect>,
) -> bool {
    if delivered_size == viewport.dimensions() || roi.is_empty() {
        return false;
    }
    let small_target = bounds.is_none_or(|b| {
        let del_w = f64::from(b.width) * f64::from(delivered_size.0) / f64::from(roi.width);
        let del_h = f64::from(b.height) * f64::from(delivered_size.1) / f64::from(roi.height);
        del_w <= ZOOM_SMALL_TARGET_PX || del_h <= ZOOM_SMALL_TARGET_PX
    });
    let heavily_downscaled =
        viewport.width.max(viewport.height) / 2 >= delivered_size.0.max(delivered_size.1);
    small_target && (viewport.crowded(point) || (bounds.is_none() && heavily_downscaled))
}

/// Computes the tight 1:1 zoom crop rectangle inside `roi` centered around coarse hit `point`.
///
/// When `point.x >= 0.75`, preserves the full horizontal span of `roi` so right-aligned switches
/// and toggles keep their left-side row labels visible during the zoomed second pass.
pub fn compute_zoom_crop_region(roi: IntRect, point: NormPoint) -> Result<IntRect, ProviderError> {
    if roi.is_empty() {
        return Err(ProviderError::Config(
            "cannot compute zoom crop on empty ROI".into(),
        ));
    }
    let radius = (roi.width.min(roi.height).saturating_sub(1)) / 4;
    let side = (2 * radius + 1).min(roi.width).min(roi.height).max(1);
    let clamped_start =
        |origin: i32, extent: u32, center_norm: f64, span: u32| -> Result<i32, ProviderError> {
            let offset = (center_norm * f64::from(extent.saturating_sub(1))).round() as u32;
            let max_off = extent.saturating_sub(span);
            let start_off = offset.saturating_sub(radius).min(max_off);
            origin
                .checked_add_unsigned(start_off)
                .ok_or_else(|| ProviderError::Config("zoom crop coordinate overflow".into()))
        };
    let (x, width) = if point.x >= 0.75 {
        (roi.x, roi.width)
    } else {
        (clamped_start(roi.x, roi.width, point.x, side)?, side)
    };
    let y = clamped_start(roi.y, roi.height, point.y, side)?;
    Ok(IntRect {
        x,
        y,
        width,
        height: side,
    })
}

/// Evaluates whether sufficient latency budget remains for the second zoomed pass.
pub fn can_refine_within_budget(
    mode: RefineMode,
    pass1_elapsed: Duration,
    remaining: Duration,
) -> Result<bool, ProviderError> {
    let min_needed = pass1_elapsed.max(Duration::from_millis(10));
    let enough = remaining >= min_needed;
    match mode {
        RefineMode::Off => Ok(false),
        RefineMode::Always if !enough => Err(ProviderError::Transport(
            "grounding refinement deadline exceeded".into(),
        )),
        RefineMode::Always | RefineMode::Auto => Ok(enough),
    }
}

/// Result of the **`80 px / 8%` sibling-jump sanity rejector** comparing pass-1 and pass-2 hits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiblingJumpCheck {
    pub accepted: bool,
    pub jump_px: f64,
    pub limit_px: f64,
}

/// Checks whether the zoomed pass-2 point jumped too far from the coarse pass-1 hit inside `roi`,
/// guarding against accidentally latching onto an adjacent sibling control.
pub fn check_sibling_jump(roi: IntRect, coarse: NormPoint, refined: NormPoint) -> SiblingJumpCheck {
    let dx = (refined.x - coarse.x) * f64::from(roi.width.saturating_sub(1));
    let dy = (refined.y - coarse.y) * f64::from(roi.height.saturating_sub(1));
    let jump_px = dx.hypot(dy);
    let limit_px =
        MAX_SIBLING_JUMP_PX.max(MAX_SIBLING_JUMP_FRACTION * f64::from(roi.width.min(roi.height)));
    SiblingJumpCheck {
        accepted: jump_px <= limit_px,
        jump_px,
        limit_px,
    }
}

// ---------------------------------------------------------------------------
// 4-Stage Grounder Cascade
// ---------------------------------------------------------------------------

/// Which stage of the 4-stage cascade resolved a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundingStage {
    Uia,
    Ocr,
    Cache,
    VlmSinglePass,
    VlmRefinedZoom,
}

/// Grounding outcome returned by [`Grounder::locate`].
#[derive(Debug, Clone, PartialEq)]
pub enum GroundingOutcome {
    Found {
        stage: GroundingStage,
        point: NormPoint,
        desktop_pixel: IntPoint2D,
        bounds: Option<IntRect>,
        matched_label: Option<String>,
        confidence: f32,
        refined_zoom: bool,
    },
    Ambiguous {
        stage: GroundingStage,
        candidates: Vec<GroundingCandidate>,
    },
    RejectedSiblingJump {
        jump_px: f64,
        limit_px: f64,
    },
    NotFound,
}

/// Observation snapshot supplied to the 4-stage [`Grounder`].
#[derive(Debug, Clone)]
pub struct GroundingObservation {
    pub observation_id: u64,
    pub bounds: IntRect,
    pub frame: Arc<RgbaFrame>,
    /// Delivered VLM resolution (if downscaled from `frame.dimensions()`).
    pub delivered_size: (u32, u32),
    pub active_window_bounds: Option<IntRect>,
    pub monitor_bounds: Vec<IntRect>,
    pub uia_elements: Vec<UiElement>,
    /// Optional pre-extracted OCR words; if empty and ROI gate triggers, [`OcrProvider`] runs.
    pub precomputed_ocr: Vec<OcrWordHit>,
}

/// Configuration for the 4-stage [`Grounder`].
#[derive(Debug, Clone, PartialEq)]
pub struct GrounderConfig {
    pub min_uia_score: f32,
    pub min_uia_margin: f32,
    pub ocr_gate_min_uia_nodes: usize,
    pub min_ocr_score: f32,
    pub refine_mode: RefineMode,
    pub requested_space: GroundingSpace,
    pub cache_capacity: usize,
    pub cache_max_bytes: usize,
    pub budget: Duration,
}

impl Default for GrounderConfig {
    fn default() -> Self {
        Self {
            min_uia_score: 0.72,
            min_uia_margin: 0.08,
            ocr_gate_min_uia_nodes: DEFAULT_OCR_GATE_MIN_UIA_NODES,
            min_ocr_score: 0.75,
            refine_mode: RefineMode::Auto,
            requested_space: GroundingSpace::Norm1000,
            cache_capacity: DEFAULT_GROUNDING_CACHE_CAPACITY,
            cache_max_bytes: DEFAULT_GROUNDING_CACHE_MAX_BYTES,
            budget: Duration::from_secs(5),
        }
    }
}

/// 4-Stage Precision Grounder combining SHM UIA, ROI-gated OCR, exact-byte `GroundingCache`,
/// VLM 2-pass 1:1 zoom with `80 px / 8%` sibling-jump rejection, and [`Decider`] reranking.
pub struct Grounder<O: OcrProvider, V: VlmGrounder, D: Decider> {
    config: GrounderConfig,
    ocr: O,
    vlm: V,
    decider: D,
    cache: Mutex<GroundingCache>,
}

impl<O: OcrProvider, V: VlmGrounder, D: Decider> Grounder<O, V, D> {
    pub fn new(config: GrounderConfig, ocr: O, vlm: V, decider: D) -> Self {
        let cache = GroundingCache::with_limits(config.cache_capacity, config.cache_max_bytes);
        Self {
            config,
            ocr,
            vlm,
            decider,
            cache: Mutex::new(cache),
        }
    }

    pub fn config(&self) -> &GrounderConfig {
        &self.config
    }

    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }

    /// Resolves semantic `query` against `obs` (optionally scoped to `explicit_roi`) through
    /// Stages 1 → 2 → 3 → 4.
    pub async fn locate(
        &self,
        obs: &GroundingObservation,
        query: &str,
        explicit_roi: Option<IntRect>,
    ) -> Result<GroundingOutcome, ProviderError> {
        let query_trimmed = query.trim();
        if query_trimmed.is_empty() {
            return Err(ProviderError::Config(
                "grounding query cannot be empty".into(),
            ));
        }
        let roi = if let Some(r) = explicit_roi {
            obs.bounds
                .intersection(r)
                .ok_or_else(|| ProviderError::Config("explicit ROI outside observation".into()))?
        } else if let Some(win) = obs.active_window_bounds {
            match obs.bounds.intersection(win) {
                Some(visible) => visible,
                None => return Ok(GroundingOutcome::NotFound),
            }
        } else {
            obs.bounds
        };

        // -------------------------------------------------------------------
        // Stage 1: SHM UIA Exact/Fuzzy Match (<2 ms, 0 tokens)
        // -------------------------------------------------------------------
        let uia_candidates = match_uia_elements(&obs.uia_elements, roi, obs.bounds, query_trimmed);
        if let Some(outcome) = self.resolve_ranked_candidates(
            GroundingStage::Uia,
            query_trimmed,
            &uia_candidates,
            obs.bounds,
            obs.frame.dimensions(),
            self.config.min_uia_score,
            self.config.min_uia_margin,
        )? {
            return Ok(outcome);
        }

        // -------------------------------------------------------------------
        // Stage 2: ROI-Gated OCR Hit Match (auto when UIA < 4 named non-container nodes)
        // -------------------------------------------------------------------
        let uia_density = count_named_non_container_uia(&obs.uia_elements, roi);
        if uia_density < self.config.ocr_gate_min_uia_nodes {
            let ocr_words = if !obs.precomputed_ocr.is_empty() {
                obs.precomputed_ocr.clone()
            } else {
                self.ocr.extract_words(&obs.frame, obs.bounds, roi)?
            };
            let ocr_candidates = match_ocr_hits(&ocr_words, roi, obs.bounds, query_trimmed);
            if let Some(outcome) = self.resolve_ranked_candidates(
                GroundingStage::Ocr,
                query_trimmed,
                &ocr_candidates,
                obs.bounds,
                obs.frame.dimensions(),
                self.config.min_ocr_score,
                self.config.min_uia_margin,
            )? {
                return Ok(outcome);
            }
        }

        // -------------------------------------------------------------------
        // Stage 3: GroundingCache (hash + geometry tuple + exact raw-byte verify)
        // -------------------------------------------------------------------
        let viewport = Arc::new(obs.frame.crop_desktop_roi(obs.bounds, roi)?);
        let geometry = GroundingGeometryTuple {
            observation_bounds: obs.bounds,
            frame_dimensions: obs.frame.dimensions(),
            viewport_dimensions: viewport.dimensions(),
            active_window_bounds: obs.active_window_bounds,
            monitor_bounds: obs.monitor_bounds.clone(),
        };
        let norm_query = normalize_text(query_trimmed);
        let cache_key = GroundingCacheKey::new(&viewport.pixels, &norm_query, roi, &geometry);

        let cached_hit = self
            .cache
            .lock()
            .ok()
            .and_then(|mut c| c.lookup(&cache_key, &viewport.pixels));
        if let Some(hit) = cached_hit {
            let full_point = hit.point.project_between(roi, obs.bounds)?;
            let desktop_pixel = full_point.to_pixel(obs.bounds)?;
            return Ok(GroundingOutcome::Found {
                stage: GroundingStage::Cache,
                point: full_point,
                desktop_pixel,
                bounds: hit.bounds,
                matched_label: Some(query_trimmed.to_owned()),
                confidence: 1.0,
                refined_zoom: false,
            });
        }

        // -------------------------------------------------------------------
        // Stage 4: VLM / Local Grounder + Refine::Auto 2-Pass 1:1 Zoom Crop
        // -------------------------------------------------------------------
        let started = Instant::now();
        let deadline = started + self.config.budget;
        let pass1_req = VlmLocateRequest {
            query: query_trimmed.to_owned(),
            roi,
            crop_frame: viewport.clone(),
            delivered_size: obs.delivered_size,
            requested_space: self.config.requested_space,
            pass_index: 1,
        };
        let pass1_reply = self.vlm.locate(pass1_req).await?;

        let (mut roi_point, mut target_bounds) = match pass1_reply {
            VlmLocateResponse::NotFound => return Ok(GroundingOutcome::NotFound),
            VlmLocateResponse::Candidates(mut candidates) => {
                if candidates.is_empty() || self.config.refine_mode == RefineMode::Always {
                    return Ok(GroundingOutcome::NotFound);
                }
                if candidates.len() > MAX_GROUNDING_CANDIDATES {
                    candidates.truncate(MAX_GROUNDING_CANDIDATES);
                }
                // Project ROI-relative candidates into full observation coordinates for reranking.
                for c in &mut candidates {
                    c.point = c.point.project_between(roi, obs.bounds)?;
                }
                let rerank_in = RerankInput::from_candidates(
                    query_trimmed,
                    &candidates,
                    obs.frame.dimensions(),
                );
                return match self.decider.rerank_candidates(&rerank_in)? {
                    RerankVerdict::Selected { index } if index < candidates.len() => {
                        let chosen = &candidates[index];
                        Ok(GroundingOutcome::Found {
                            stage: GroundingStage::VlmSinglePass,
                            point: chosen.point,
                            desktop_pixel: chosen.point.to_pixel(obs.bounds)?,
                            bounds: chosen.bounds,
                            matched_label: Some(chosen.label.clone()),
                            confidence: chosen.score,
                            refined_zoom: false,
                        })
                    }
                    _ => Ok(GroundingOutcome::Ambiguous {
                        stage: GroundingStage::VlmSinglePass,
                        candidates,
                    }),
                };
            }
            VlmLocateResponse::Target { point, bounds } => (point, bounds),
        };

        let mut refined_zoom = false;
        let should_refine = self.config.refine_mode == RefineMode::Always
            || (self.config.refine_mode == RefineMode::Auto
                && needs_zoom_refinement(
                    &viewport,
                    obs.delivered_size,
                    roi,
                    roi_point,
                    target_bounds,
                ));

        if should_refine {
            let now = Instant::now();
            let can_run = can_refine_within_budget(
                self.config.refine_mode,
                now.saturating_duration_since(started),
                deadline.saturating_duration_since(now),
            )?;
            if can_run {
                let zoom_roi = compute_zoom_crop_region(roi, roi_point)?;
                let zoom_crop = Arc::new(obs.frame.crop_desktop_roi(obs.bounds, zoom_roi)?);
                let zoom_dims = zoom_crop.dimensions();
                let pass2_req = VlmLocateRequest {
                    query: query_trimmed.to_owned(),
                    roi: zoom_roi,
                    crop_frame: zoom_crop,
                    // Pass-2 is delivered 1:1 at native zoom-crop resolution.
                    delivered_size: zoom_dims,
                    requested_space: self.config.requested_space,
                    pass_index: 2,
                };
                match self.vlm.locate(pass2_req).await? {
                    VlmLocateResponse::Target {
                        point: zoom_point,
                        bounds: zoom_bounds,
                    } => {
                        let projected = zoom_point.project_between(zoom_roi, roi)?;
                        let jump = check_sibling_jump(roi, roi_point, projected);
                        if !jump.accepted {
                            return Ok(GroundingOutcome::RejectedSiblingJump {
                                jump_px: jump.jump_px,
                                limit_px: jump.limit_px,
                            });
                        }
                        roi_point = projected;
                        target_bounds = zoom_bounds.or(target_bounds);
                        refined_zoom = true;
                    }
                    VlmLocateResponse::NotFound | VlmLocateResponse::Candidates(_) => {
                        return Ok(GroundingOutcome::NotFound);
                    }
                }
            }
        }

        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(
                cache_key,
                &viewport.pixels,
                CachedGrounding {
                    point: roi_point,
                    bounds: target_bounds,
                },
            );
        }

        let full_point = roi_point.project_between(roi, obs.bounds)?;
        let desktop_pixel = full_point.to_pixel(obs.bounds)?;
        Ok(GroundingOutcome::Found {
            stage: if refined_zoom {
                GroundingStage::VlmRefinedZoom
            } else {
                GroundingStage::VlmSinglePass
            },
            point: full_point,
            desktop_pixel,
            bounds: target_bounds,
            matched_label: Some(query_trimmed.to_owned()),
            confidence: if refined_zoom { 0.96 } else { 0.85 },
            refined_zoom,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_ranked_candidates(
        &self,
        stage: GroundingStage,
        query: &str,
        candidates: &[GroundingCandidate],
        obs_bounds: IntRect,
        frame_dims: (u32, u32),
        min_score: f32,
        min_margin: f32,
    ) -> Result<Option<GroundingOutcome>, ProviderError> {
        let viable: Vec<GroundingCandidate> = candidates
            .iter()
            .filter(|c| c.score >= min_score)
            .take(MAX_GROUNDING_CANDIDATES)
            .cloned()
            .collect();
        if viable.is_empty() {
            return Ok(None);
        }
        let clear_winner = viable.len() == 1 || (viable[0].score - viable[1].score) >= min_margin;
        if clear_winner {
            let best = &viable[0];
            return Ok(Some(GroundingOutcome::Found {
                stage,
                point: best.point,
                desktop_pixel: best.point.to_pixel(obs_bounds)?,
                bounds: best.bounds,
                matched_label: Some(best.label.clone()),
                confidence: best.score,
                refined_zoom: false,
            }));
        }

        let rerank_in = RerankInput::from_candidates(query, &viable, frame_dims);
        match self.decider.rerank_candidates(&rerank_in)? {
            RerankVerdict::Selected { index } if index < viable.len() => {
                let chosen = &viable[index];
                Ok(Some(GroundingOutcome::Found {
                    stage,
                    point: chosen.point,
                    desktop_pixel: chosen.point.to_pixel(obs_bounds)?,
                    bounds: chosen.bounds,
                    matched_label: Some(chosen.label.clone()),
                    confidence: chosen.score,
                    refined_zoom: false,
                }))
            }
            _ => Ok(Some(GroundingOutcome::Ambiguous {
                stage,
                candidates: viable,
            })),
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 (UIA) & Stage 2 (OCR) Pure Matchers
// ---------------------------------------------------------------------------

const UIA_CONTAINER_TYPES: &[&str] = &[
    "window",
    "pane",
    "group",
    "document",
    "custom",
    "list",
    "tree",
    "table",
    "scrollbar",
    "toolbar",
    "statusbar",
    "titlebar",
    "menubar",
    "tab",
    "header",
    "other",
];

fn is_container_type(control_type: &str) -> bool {
    let trimmed = control_type.trim();
    trimmed.is_empty()
        || UIA_CONTAINER_TYPES
            .iter()
            .any(|c| trimmed.eq_ignore_ascii_case(c))
}

/// Counts named, non-password, non-container UIA nodes intersecting `roi`.
pub fn count_named_non_container_uia(elements: &[UiElement], roi: IntRect) -> usize {
    elements
        .iter()
        .filter(|el| {
            !el.is_password
                && !el.name.trim().is_empty()
                && !is_container_type(&el.control_type)
                && IntRect::from_ltrb(el.bounds).is_some_and(|r| r.intersection(roi).is_some())
        })
        .count()
}

/// Stage-1 matcher: ranks enabled, non-password UIA elements inside `roi` against `query`.
pub fn match_uia_elements(
    elements: &[UiElement],
    roi: IntRect,
    obs_bounds: IntRect,
    query: &str,
) -> Vec<GroundingCandidate> {
    let norm_query = normalize_text(query);
    if norm_query.is_empty() {
        return Vec::new();
    }
    let subject = strip_ui_filler(&norm_query);
    let mut hits = Vec::new();
    for el in elements {
        if !el.is_enabled || el.is_password || el.name.trim().is_empty() {
            continue;
        }
        let Some(rect) = IntRect::from_ltrb(el.bounds) else {
            continue;
        };
        if rect.intersection(roi).is_none() {
            continue;
        }
        let Some(center) = rect.center() else {
            continue;
        };
        if !obs_bounds.contains(center.x, center.y) {
            continue;
        }
        let score = fuzzy_match_score(&norm_query, &subject, &el.name);
        if score <= 0.0 {
            continue;
        }
        // Slight preference for interactive non-container leaf controls on close ties.
        let adjusted = if is_container_type(&el.control_type) {
            (score - 0.05).max(0.0)
        } else {
            score
        };
        if let Ok(point) = NormPoint::from_pixel(center, obs_bounds) {
            hits.push(GroundingCandidate {
                label: el.name.clone(),
                point,
                bounds: Some(rect),
                score: adjusted,
            });
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits
}

/// Stage-2 matcher: matches single OCR words and contiguous same-line multi-word spans inside `roi`.
pub fn match_ocr_hits(
    words: &[OcrWordHit],
    roi: IntRect,
    obs_bounds: IntRect,
    query: &str,
) -> Vec<GroundingCandidate> {
    let norm_query = normalize_text(query);
    if norm_query.is_empty() {
        return Vec::new();
    }
    let subject = strip_ui_filler(&norm_query);
    let token_count = subject.split_whitespace().count();
    let mut hits = Vec::new();

    // Multi-word sliding window over words sharing the same line_index.
    if token_count > 1 && words.len() >= token_count {
        for win in words.windows(token_count) {
            let line = win[0].line_index;
            if !win.iter().all(|w| w.line_index == line) {
                continue;
            }
            let joined = win
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let score = fuzzy_match_score(&norm_query, &subject, &joined);
            if score <= 0.0 {
                continue;
            }
            let union = win.iter().fold(win[0].bounds, |acc, w| {
                [
                    acc[0].min(w.bounds[0]),
                    acc[1].min(w.bounds[1]),
                    acc[2].max(w.bounds[2]),
                    acc[3].max(w.bounds[3]),
                ]
            });
            if let Some(rect) = IntRect::from_ltrb(union)
                && rect.intersection(roi).is_some()
                && let Some(center) = rect.center()
                && let Ok(point) = NormPoint::from_pixel(center, obs_bounds)
            {
                let avg_conf = win
                    .iter()
                    .map(|w| w.confidence.clamp(0.1, 1.0))
                    .sum::<f32>()
                    / win.len() as f32;
                hits.push(GroundingCandidate {
                    label: joined,
                    point,
                    bounds: Some(rect),
                    score: score * (0.85 + 0.15 * avg_conf),
                });
            }
        }
    }

    for word in words {
        let score = fuzzy_match_score(&norm_query, &subject, &word.text);
        if score <= 0.0 {
            continue;
        }
        if let Some(rect) = IntRect::from_ltrb(word.bounds)
            && rect.intersection(roi).is_some()
            && let Some(center) = rect.center()
            && let Ok(point) = NormPoint::from_pixel(center, obs_bounds)
        {
            hits.push(GroundingCandidate {
                label: word.text.clone(),
                point,
                bounds: Some(rect),
                score: score * (0.85 + 0.15 * word.confidence.clamp(0.1, 1.0)),
            });
        }
    }

    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut deduped: Vec<GroundingCandidate> = Vec::with_capacity(hits.len());
    for cand in hits {
        if !deduped.iter().any(|d| d.bounds == cand.bounds) {
            deduped.push(cand);
        }
    }
    deduped
}

fn normalize_text(s: &str) -> String {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn strip_ui_filler(norm: &str) -> String {
    let mut s = norm;
    for prefix in ["click ", "press ", "select ", "the "] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    for suffix in [" button", " icon", " tab", " link", " menu", " item"] {
        s = s.strip_suffix(suffix).unwrap_or(s);
    }
    s.trim().to_owned()
}

fn fuzzy_match_score(norm_query: &str, subject: &str, raw_label: &str) -> f32 {
    let label = normalize_text(raw_label);
    if label.is_empty() {
        return 0.0;
    }
    if label == norm_query {
        return 1.0;
    }
    if !subject.is_empty() && label == subject {
        return 0.96;
    }
    let needle = if subject.is_empty() {
        norm_query
    } else {
        subject
    };
    if label.starts_with(needle) {
        let ratio = (needle.len() as f32 / label.len() as f32).clamp(0.0, 1.0);
        return 0.80 + 0.14 * ratio;
    }
    if label.contains(needle) {
        let ratio = (needle.len() as f32 / label.len() as f32).clamp(0.0, 1.0);
        return 0.72 + 0.14 * ratio;
    }

    // Token Jaccard + normalized Levenshtein fallback for minor typos.
    let q_tokens: HashSet<&str> = needle.split_whitespace().collect();
    let l_tokens: HashSet<&str> = label.split_whitespace().collect();
    let inter = q_tokens.intersection(&l_tokens).count() as f32;
    let union = q_tokens.union(&l_tokens).count().max(1) as f32;
    let jaccard = inter / union;

    let dist = levenshtein_ascii_or_chars(needle, &label);
    let max_len = needle.chars().count().max(label.chars().count()).max(1);
    let edit_sim = 1.0 - (dist as f32 / max_len as f32);

    let blended = jaccard.max(edit_sim * 0.92);
    if blended >= 0.65 { blended } else { 0.0 }
}

fn levenshtein_ascii_or_chars(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = b_chars.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockOcr {
        words: Vec<OcrWordHit>,
        calls: Arc<AtomicUsize>,
    }

    impl OcrProvider for MockOcr {
        fn extract_words(
            &self,
            _frame: &RgbaFrame,
            _frame_bounds: IntRect,
            _roi: IntRect,
        ) -> Result<Vec<OcrWordHit>, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.words.clone())
        }
    }

    type RecordedPasses = Arc<Mutex<Vec<(u8, IntRect, (u32, u32))>>>;

    struct MockVlm {
        pass1: VlmLocateResponse,
        pass2: Option<VlmLocateResponse>,
        calls: Arc<AtomicUsize>,
        seen_passes: RecordedPasses,
    }

    impl VlmGrounder for MockVlm {
        fn locate<'a>(
            &'a self,
            req: VlmLocateRequest,
        ) -> BoxFuture<'a, Result<VlmLocateResponse, ProviderError>> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut g) = self.seen_passes.lock() {
                g.push((req.pass_index, req.roi, req.delivered_size));
            }
            let reply = if idx == 0 {
                self.pass1.clone()
            } else {
                self.pass2.clone().unwrap_or(VlmLocateResponse::NotFound)
            };
            Box::pin(async move { Ok(reply) })
        }
    }

    fn ui_el(name: &str, control_type: &str, ltrb: [i32; 4]) -> UiElement {
        UiElement {
            runtime_id: vec![1, 2, 3],
            name: name.into(),
            control_type: control_type.into(),
            bounds: ltrb,
            is_enabled: true,
            is_password: false,
            is_selected: None,
            is_checked: None,
            is_expanded: None,
        }
    }

    fn make_crowded_frame(w: u32, h: u32, cx: u32, cy: u32) -> Arc<RgbaFrame> {
        let mut frame = RgbaFrame::solid(w, h, [12, 12, 12, 255]).unwrap();
        // Paint high-contrast alternating vertical bars around (cx, cy) so crowded() == true.
        for offset in [-16i32, -8, 0, 8, 16] {
            let x = (cx as i32 + offset).clamp(0, w as i32 - 1) as u32;
            frame.set_pixel(x, cy, [240, 240, 240, 255]);
        }
        Arc::new(frame)
    }

    #[test]
    fn five_role_router_grounded_mode_forbids_raw_brain_coordinates() {
        let mut router = FiveRoleRouter::default().with_motor_mode(MotorMode::Grounded);
        router.set_route(
            RoleId::Motor,
            RoleRoute::WithModel {
                provider: ProviderRoute::Ollama,
                model: "qwen3-vl:2b-instruct".into(),
                timeout_secs: Some(15),
            },
        );
        assert!(matches!(
            router.route_for(RoleId::Motor),
            RoleRoute::WithModel { .. }
        ));
        assert!(!router.motor_mode.allows_raw_brain_coordinates());

        // Raw coordinate arguments must be rejected in Grounded mode.
        assert!(
            router
                .validate_brain_tool_args(&serde_json::json!({"x": 500, "y": 300}))
                .is_err()
        );
        assert!(
            router
                .validate_brain_tool_args(&serde_json::json!({"query": "Save", "x": 100}))
                .is_err()
        );
        // Semantic query only is admitted.
        assert!(
            router
                .validate_brain_tool_args(&serde_json::json!({"query": "Save button"}))
                .is_ok()
        );

        // Direct mode permits raw coordinates.
        let direct = FiveRoleRouter::default();
        assert!(
            direct
                .validate_brain_tool_args(&serde_json::json!({"x": 500, "y": 300}))
                .is_ok()
        );
    }

    #[test]
    fn grounding_cache_verifies_hash_geometry_and_exact_raw_bytes() {
        let mut cache = GroundingCache::with_limits(2, 4096);
        let roi = IntRect::new(0, 0, 100, 100);
        let geom_a = GroundingGeometryTuple {
            observation_bounds: roi,
            frame_dimensions: (100, 100),
            viewport_dimensions: (100, 100),
            active_window_bounds: Some(roi),
            monitor_bounds: vec![roi],
        };
        let geom_b = GroundingGeometryTuple {
            active_window_bounds: None,
            ..geom_a.clone()
        };
        let hit = CachedGrounding {
            point: NormPoint::new(0.5, 0.5).unwrap(),
            bounds: Some(IntRect::new(40, 40, 20, 20)),
        };

        let key_a = GroundingCacheKey::new(b"frame_v1", "save", roi, &geom_a);
        cache.insert(key_a.clone(), b"frame_v1", hit);

        // Exact raw bytes hit.
        assert_eq!(cache.lookup(&key_a, b"frame_v1"), Some(hit));
        // Altered raw bytes MUST miss even with same key struct!
        assert_eq!(cache.lookup(&key_a, b"frame_v2"), None);
        // Altered geometry tuple MUST miss even with identical raw bytes!
        let key_b = GroundingCacheKey::new(b"frame_v1", "save", roi, &geom_b);
        assert_eq!(cache.lookup(&key_b, b"frame_v1"), None);
    }

    #[tokio::test]
    async fn stage1_uia_resolves_with_zero_ocr_or_vlm_calls() {
        let ocr_calls = Arc::new(AtomicUsize::new(0));
        let vlm_calls = Arc::new(AtomicUsize::new(0));
        let grounder = Grounder::new(
            GrounderConfig::default(),
            MockOcr {
                words: vec![],
                calls: ocr_calls.clone(),
            },
            MockVlm {
                pass1: VlmLocateResponse::NotFound,
                pass2: None,
                calls: vlm_calls.clone(),
                seen_passes: Arc::new(Mutex::new(vec![])),
            },
            LocalDecider,
        );
        let bounds = IntRect::new(0, 0, 1000, 1000);
        let obs = GroundingObservation {
            observation_id: 1,
            bounds,
            frame: Arc::new(RgbaFrame::solid(100, 100, [0, 0, 0, 255]).unwrap()),
            delivered_size: (100, 100),
            active_window_bounds: Some(bounds),
            monitor_bounds: vec![bounds],
            uia_elements: vec![
                ui_el("Cancel", "Button", [100, 900, 200, 940]),
                ui_el("Save Changes", "Button", [800, 900, 920, 940]),
            ],
            precomputed_ocr: vec![],
        };

        let outcome = grounder
            .locate(&obs, "the Save Changes button", None)
            .await
            .unwrap();
        match outcome {
            GroundingOutcome::Found {
                stage,
                desktop_pixel,
                ..
            } => {
                assert_eq!(stage, GroundingStage::Uia);
                // Half-open [800, 920) x [900, 940) -> inclusive pixels [800..=919] x [900..=939].
                assert_eq!(desktop_pixel, IntPoint2D::new(859, 919));
            }
            other => panic!("expected UIA hit, got {other:?}"),
        }
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 0);
        assert_eq!(vlm_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn stage2_ocr_triggers_when_uia_sparse_and_skips_when_dense() {
        let ocr_calls = Arc::new(AtomicUsize::new(0));
        let vlm_calls = Arc::new(AtomicUsize::new(0));
        let grounder = Grounder::new(
            GrounderConfig::default(),
            MockOcr {
                words: vec![
                    OcrWordHit {
                        text: "Export".into(),
                        bounds: [200, 100, 260, 120],
                        line_index: 0,
                        confidence: 0.95,
                    },
                    OcrWordHit {
                        text: "PDF".into(),
                        bounds: [266, 100, 300, 120],
                        line_index: 0,
                        confidence: 0.95,
                    },
                ],
                calls: ocr_calls.clone(),
            },
            MockVlm {
                pass1: VlmLocateResponse::NotFound,
                pass2: None,
                calls: vlm_calls.clone(),
                seen_passes: Arc::new(Mutex::new(vec![])),
            },
            LocalDecider,
        );

        let bounds = IntRect::new(0, 0, 800, 600);
        let sparse_obs = GroundingObservation {
            observation_id: 2,
            bounds,
            frame: Arc::new(RgbaFrame::solid(80, 60, [0, 0, 0, 255]).unwrap()),
            delivered_size: (80, 60),
            active_window_bounds: Some(bounds),
            monitor_bounds: vec![bounds],
            // Only 1 named leaf node (< 4) -> OCR gate triggers!
            uia_elements: vec![
                ui_el("App", "Window", [0, 0, 800, 600]),
                ui_el("Close", "Button", [760, 0, 800, 30]),
            ],
            precomputed_ocr: vec![],
        };

        let out = grounder
            .locate(&sparse_obs, "Export PDF", None)
            .await
            .unwrap();
        match out {
            GroundingOutcome::Found {
                stage,
                desktop_pixel,
                ..
            } => {
                assert_eq!(stage, GroundingStage::Ocr);
                // Half-open union [200, 300) x [100, 120) -> center pixel (249, 109).
                assert_eq!(desktop_pixel, IntPoint2D::new(249, 109));
            }
            other => panic!("expected OCR multi-word hit, got {other:?}"),
        }
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 1);
        assert_eq!(vlm_calls.load(Ordering::SeqCst), 0);

        // Dense UIA (>= 4 named non-container nodes) skips Stage-2 OCR.
        let mut dense_obs = sparse_obs.clone();
        dense_obs.uia_elements.extend([
            ui_el("File", "MenuItem", [10, 0, 40, 20]),
            ui_el("Edit", "MenuItem", [50, 0, 80, 20]),
            ui_el("Help", "MenuItem", [90, 0, 120, 20]),
        ]);
        let _ = grounder
            .locate(&dense_obs, "Export PDF", None)
            .await
            .unwrap();
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 1);
        assert_eq!(vlm_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stage4_auto_two_pass_zoom_refines_small_crowded_target_and_caches() {
        let vlm_calls = Arc::new(AtomicUsize::new(0));
        let seen_passes = Arc::new(Mutex::new(Vec::new()));
        let bounds = IntRect::new(0, 0, 400, 400);
        // Coarse hit at (0.5, 0.5) => (200, 200) with small 12x12 box in downscaled 200x200 view.
        let frame = make_crowded_frame(400, 400, 200, 200);
        let grounder = Grounder::new(
            GrounderConfig::default(),
            NoopOcrProvider,
            MockVlm {
                pass1: VlmLocateResponse::Target {
                    point: NormPoint::new(0.5, 0.5).unwrap(),
                    bounds: Some(IntRect::new(194, 194, 12, 12)),
                },
                pass2: Some(VlmLocateResponse::Target {
                    // Slight refinement within zoom crop -> ~10 px shift, well under 80 px limit.
                    point: NormPoint::new(0.55, 0.52).unwrap(),
                    bounds: Some(IntRect::new(204, 198, 12, 12)),
                }),
                calls: vlm_calls.clone(),
                seen_passes: seen_passes.clone(),
            },
            LocalDecider,
        );

        let obs = GroundingObservation {
            observation_id: 10,
            bounds,
            frame,
            delivered_size: (200, 200),
            active_window_bounds: Some(bounds),
            monitor_bounds: vec![bounds],
            uia_elements: vec![],
            precomputed_ocr: vec![],
        };

        let first = grounder.locate(&obs, "tiny gear icon", None).await.unwrap();
        match first {
            GroundingOutcome::Found {
                stage,
                refined_zoom,
                ..
            } => {
                assert_eq!(stage, GroundingStage::VlmRefinedZoom);
                assert!(refined_zoom);
            }
            other => panic!("expected VlmRefinedZoom, got {other:?}"),
        }
        assert_eq!(vlm_calls.load(Ordering::SeqCst), 2);
        let passes = seen_passes.lock().unwrap().clone();
        assert_eq!(passes[0].0, 1);
        assert_eq!(passes[1].0, 2);
        // Pass-2 zoom crop must be delivered 1:1 with its crop dimensions.
        assert_eq!(passes[1].2, (passes[1].1.width, passes[1].1.height));

        // Second lookup on identical frame bytes MUST hit Stage 3 GroundingCache (0 new VLM calls)!
        let second = grounder.locate(&obs, "tiny gear icon", None).await.unwrap();
        assert!(matches!(
            second,
            GroundingOutcome::Found {
                stage: GroundingStage::Cache,
                ..
            }
        ));
        assert_eq!(vlm_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stage4_sibling_jump_rejector_blocks_large_zoom_jump() {
        let bounds = IntRect::new(0, 0, 2000, 1200);
        // 8% of min(2000, 1200) = 96 px (> 80 px). Zoom crop radius = (1200-1)/4 = 299 -> side = 599.
        let frame = make_crowded_frame(2000, 1200, 1000, 600);
        let grounder = Grounder::new(
            GrounderConfig::default(),
            NoopOcrProvider,
            MockVlm {
                pass1: VlmLocateResponse::Target {
                    point: NormPoint::new(0.5, 0.5).unwrap(),
                    bounds: Some(IntRect::new(995, 595, 10, 10)),
                },
                pass2: Some(VlmLocateResponse::Target {
                    // Jump all the way to the corner of the 599x599 zoom crop (~420 px jump!).
                    point: NormPoint::new(0.0, 0.0).unwrap(),
                    bounds: None,
                }),
                calls: Arc::new(AtomicUsize::new(0)),
                seen_passes: Arc::new(Mutex::new(vec![])),
            },
            LocalDecider,
        );
        let obs = GroundingObservation {
            observation_id: 11,
            bounds,
            frame,
            delivered_size: (1000, 600),
            active_window_bounds: Some(bounds),
            monitor_bounds: vec![bounds],
            uia_elements: vec![],
            precomputed_ocr: vec![],
        };

        let out = grounder
            .locate(&obs, "small delete icon", None)
            .await
            .unwrap();
        match out {
            GroundingOutcome::RejectedSiblingJump { jump_px, limit_px } => {
                assert!((limit_px - 96.0).abs() < 1e-6);
                assert!(jump_px > limit_px);
            }
            other => panic!("expected RejectedSiblingJump, got {other:?}"),
        }
    }

    #[test]
    fn decider_reranks_unique_label_and_annotates_duplicate_labels() {
        let decider = LocalDecider;
        let opts = vec![
            GroundingCandidate {
                label: "Save Draft".into(),
                point: NormPoint::new(0.2, 0.5).unwrap(),
                bounds: Some(IntRect::new(10, 40, 80, 20)),
                score: 0.85,
            },
            GroundingCandidate {
                label: "Save".into(),
                point: NormPoint::new(0.8, 0.5).unwrap(),
                bounds: Some(IntRect::new(200, 40, 60, 20)),
                score: 0.85,
            },
        ];
        let input = RerankInput::from_candidates("the Save button", &opts, (400, 200));
        assert!(!input.has_duplicate_labels);
        assert_eq!(
            decider.rerank_candidates(&input).unwrap(),
            RerankVerdict::Selected { index: 1 }
        );

        let dups = vec![
            GroundingCandidate {
                label: "Delete".into(),
                point: NormPoint::new(0.2, 0.2).unwrap(),
                bounds: Some(IntRect::new(10, 10, 40, 20)),
                score: 0.9,
            },
            GroundingCandidate {
                label: "Delete".into(),
                point: NormPoint::new(0.8, 0.8).unwrap(),
                bounds: Some(IntRect::new(300, 160, 40, 20)),
                score: 0.9,
            },
        ];
        let dup_input = RerankInput::from_candidates("Delete", &dups, (400, 200));
        assert!(dup_input.has_duplicate_labels);
        assert!(dup_input.candidates[0].contains("candidate_0"));
        assert!(dup_input.candidates[1].contains("box (x=300"));
        assert_eq!(
            decider.rerank_candidates(&dup_input).unwrap(),
            RerankVerdict::Uncertain
        );
    }

    #[test]
    fn zoom_crop_preserves_right_edge_row_labels() {
        let roi = IntRect::new(-80, 10, 200, 120);
        let right_switch = NormPoint::new(0.85, 0.5).unwrap();
        let strip = compute_zoom_crop_region(roi, right_switch).unwrap();
        assert_eq!((strip.x, strip.width), (roi.x, roi.width));
    }
}
