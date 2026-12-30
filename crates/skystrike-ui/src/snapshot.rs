//! Lock-free immutable [`Arc<RuntimeSnapshot>`] publisher (`tokio::sync::watch`),
//! dual-lane critical/best-effort channels, dual-axis [`CompositeTelemetryChart`],
//! origin-attributed [`ConfigNode`] provenance tree, and [`FleetGridView`] (`1×1`/`2×2`/`3×3`
//! paginated multi-target tile layout with stale-frame `render_nonce` guard).
//!
//! Design invariants:
//! - **Zero render-thread mutex contention:** UI render ticks borrow an immutable
//!   `Arc<RuntimeSnapshot>` straight out of [`SnapshotSubscriber`] via `tokio::sync::watch`.
//! - **Priority-first command delivery:** [`DualLaneReceiver`] always drains critical control
//!   commands (`StopAll`, `EmergencyRelease`, `PauseSession`, confirmations, `Shutdown`) ahead
//!   of high-volume best-effort UI commands via biased polling / `tokio::select! { biased; ... }`.
//! - **Stale-frame immunity:** [`FleetGridView`] increments a monotonic `render_nonce` on every
//!   layout/page switch and rejects delayed tile frames carrying an older nonce or revision.

use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use eframe::egui::{self, CornerRadius, Pos2, Rect, Stroke, Vec2};
use serde::{Deserialize, Serialize};
use skystrike_core::{
    AgentMode,
    i18n::{ActionPhase, Locale},
    safety::PermissionMode,
    telemetry_ledger::{
        MetricBucketSample, TELEMETRY_WINDOW_SECS, TelemetrySnapshot, WindowAggregate,
    },
};
use thiserror::Error;
use tokio::sync::{mpsc, watch};

use crate::session::LiveSessionSnapshot;
use crate::spotify_theme::SPOTIFY_DARK;

/// Default capacity for the critical control command lane.
pub const DEFAULT_CRITICAL_LANE_CAPACITY: usize = 64;
/// Default capacity for the best-effort UI command lane.
pub const DEFAULT_BEST_EFFORT_LANE_CAPACITY: usize = 128;

// ============================================================================
// Lock-Free Immutable Arc<RuntimeSnapshot> Publisher (tokio::sync::watch)
// ============================================================================

/// Errors emitted by [`SnapshotPublisher`] / [`SnapshotSubscriber`] and dual-lane channels.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    #[error("snapshot publisher closed")]
    PublisherClosed,
    #[error("critical command lane is full")]
    CriticalLaneFull,
    #[error("command receiver closed")]
    ReceiverClosed,
}

/// Immutable, cheaply cloneable Studio HUD 2.0 runtime state published lock-free via
/// `tokio::sync::watch<Arc<RuntimeSnapshot>>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeSnapshot {
    pub revision: u64,
    pub published_at_ms: u64,
    pub mode: AgentMode,
    pub permission: PermissionMode,
    pub locale: Locale,
    pub action_phase: Option<ActionPhase>,
    pub busy: bool,
    pub listening: bool,
    pub speaking: bool,
    pub paused: bool,
    pub protected_paused: bool,
    pub status_message: String,
    pub active_model_label: String,
    pub target_window_summary: Option<String>,
    pub voice_caption: Option<String>,
    pub vu_level_rms: f32,
    pub session_cost_display: String,
    pub queued_task_count: usize,
    pub active_step: u32,
    pub total_steps: u32,
    pub telemetry: TelemetrySnapshot,
}

impl Default for RuntimeSnapshot {
    fn default() -> Self {
        Self {
            revision: 0,
            published_at_ms: 0,
            mode: AgentMode::Guide,
            permission: PermissionMode::default(),
            locale: Locale::En,
            action_phase: None,
            busy: false,
            listening: false,
            speaking: false,
            paused: false,
            protected_paused: false,
            status_message: "Ready".to_owned(),
            active_model_label: String::new(),
            target_window_summary: None,
            voice_caption: None,
            vu_level_rms: 0.0,
            session_cost_display: "$0.000000".to_owned(),
            queued_task_count: 0,
            active_step: 0,
            total_steps: 0,
            telemetry: empty_telemetry_snapshot(),
        }
    }
}

impl RuntimeSnapshot {
    /// Projects an existing [`LiveSessionSnapshot`] into an immutable [`RuntimeSnapshot`]
    /// suitable for lock-free watch publication.
    pub fn from_live_snapshot(
        live: &LiveSessionSnapshot,
        revision: u64,
        published_at_ms: u64,
        locale: Locale,
        action_phase: Option<ActionPhase>,
        telemetry: TelemetrySnapshot,
    ) -> Self {
        let completed = live
            .active_plan_steps
            .iter()
            .filter(|s| s.completed)
            .count() as u32;
        let total = live.active_plan_steps.len() as u32;
        let active_model_label = live
            .settings
            .active_model
            .model_id
            .clone()
            .unwrap_or_default();
        let voice_caption = if live.last_transcript.is_empty() {
            None
        } else {
            Some(live.last_transcript.clone())
        };
        Self {
            revision,
            published_at_ms,
            mode: live.mode,
            permission: live.permission,
            locale,
            action_phase,
            busy: live.busy,
            listening: live.listening,
            speaking: live.speaking,
            paused: false,
            protected_paused: false,
            status_message: live.status_message.clone(),
            active_model_label,
            target_window_summary: live.target_window_summary.clone(),
            voice_caption,
            vu_level_rms: live.vu_level_rms,
            session_cost_display: live.session_cost_display.clone(),
            queued_task_count: live.queued_tasks.len(),
            active_step: completed,
            total_steps: total,
            telemetry,
        }
    }
}

/// Constructs an empty 64-second [`TelemetrySnapshot`].
pub fn empty_telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        window_secs: TELEMETRY_WINDOW_SECS,
        overall: WindowAggregate::default(),
        buckets: Vec::new(),
        route_buckets: BTreeMap::new(),
        provider_stats: BTreeMap::new(),
        recent: Vec::new(),
    }
}

/// Single-writer / multi-reader lock-free publisher of immutable `Arc<RuntimeSnapshot>` state.
#[derive(Debug)]
pub struct SnapshotPublisher {
    tx: watch::Sender<Arc<RuntimeSnapshot>>,
    next_revision: AtomicU64,
}

impl SnapshotPublisher {
    /// Creates a publisher initialized with `initial` at revision `1` and returns an initial
    /// [`SnapshotSubscriber`].
    pub fn new(mut initial: RuntimeSnapshot) -> (Self, SnapshotSubscriber) {
        initial.revision = 1;
        let (tx, rx) = watch::channel(Arc::new(initial));
        let publisher = Self {
            tx,
            next_revision: AtomicU64::new(2),
        };
        (publisher, SnapshotSubscriber { rx })
    }

    /// Creates an additional independent subscriber starting from the latest snapshot.
    pub fn subscribe(&self) -> SnapshotSubscriber {
        SnapshotSubscriber {
            rx: self.tx.subscribe(),
        }
    }

    /// Publishes a replacement snapshot stamped with the next strictly monotonic revision.
    ///
    /// Never blocks or fails even when zero subscribers are currently attached.
    pub fn publish(&self, mut snapshot: RuntimeSnapshot) -> u64 {
        let rev = self.next_revision.fetch_add(1, Ordering::Relaxed);
        snapshot.revision = rev;
        let _ = self.tx.send_replace(Arc::new(snapshot));
        rev
    }

    /// Clones the latest snapshot, applies `mutate`, stamps the next revision, and publishes it.
    pub fn update<F>(&self, mutate: F) -> Arc<RuntimeSnapshot>
    where
        F: FnOnce(&mut RuntimeSnapshot),
    {
        let mut draft = (**self.tx.borrow()).clone();
        mutate(&mut draft);
        let rev = self.next_revision.fetch_add(1, Ordering::Relaxed);
        draft.revision = rev;
        let arc = Arc::new(draft);
        let _ = self.tx.send_replace(Arc::clone(&arc));
        arc
    }

    /// Returns a cheap `Arc` clone of the most recently published snapshot.
    pub fn current(&self) -> Arc<RuntimeSnapshot> {
        Arc::clone(&*self.tx.borrow())
    }

    /// Number of currently live subscribers.
    pub fn subscriber_count(&self) -> usize {
        self.tx.receiver_count()
    }
}

/// Render-thread subscriber reading immutable [`Arc<RuntimeSnapshot>`] values with zero mutexes.
#[derive(Debug, Clone)]
pub struct SnapshotSubscriber {
    rx: watch::Receiver<Arc<RuntimeSnapshot>>,
}

impl SnapshotSubscriber {
    /// Returns the latest snapshot without mutating the watch's change marker.
    pub fn latest(&self) -> Arc<RuntimeSnapshot> {
        Arc::clone(&*self.rx.borrow())
    }

    /// Returns the latest snapshot and marks it seen so [`Self::has_changed`] resets to `false`.
    pub fn latest_and_mark_seen(&mut self) -> Arc<RuntimeSnapshot> {
        Arc::clone(&*self.rx.borrow_and_update())
    }

    /// Returns `true` if a newer snapshot was published since the last seen update.
    pub fn has_changed(&self) -> bool {
        self.rx.has_changed().unwrap_or(false)
    }

    /// Suspends asynchronously until a newer snapshot revision is published.
    pub async fn wait_changed(&mut self) -> Result<Arc<RuntimeSnapshot>, SnapshotError> {
        self.rx
            .changed()
            .await
            .map_err(|_| SnapshotError::PublisherClosed)?;
        Ok(Arc::clone(&*self.rx.borrow_and_update()))
    }
}

// ============================================================================
// Dual-Lane Critical / Best-Effort Command Channels
// ============================================================================

/// High-priority safety and lifecycle commands that must bypass best-effort traffic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CriticalCommand {
    StopAll,
    EmergencyRelease,
    PauseSession,
    ResumeSession,
    ApproveConfirmation(u64),
    CancelConfirmation(u64),
    Shutdown,
    CustomCritical(String),
}

/// Ordinary UI intents that may shed load cleanly under backpressure without stalling rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BestEffortCommand {
    SubmitText(String),
    SelectModel { route: String, model_id: String },
    SetMode(AgentMode),
    SetLocale(Locale),
    RefreshTelemetry,
    FocusFleetTarget(String),
    UiHint(String),
}

/// Result of attempting a non-blocking send onto the best-effort lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BestEffortSendResult {
    Queued,
    DroppedFull,
    Closed,
}

/// Dequeued message tagged by its priority lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaneMessage {
    Critical(CriticalCommand),
    BestEffort(BestEffortCommand),
}

/// Counters exposing dual-lane send and shed metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaneMetrics {
    pub critical_sent: u64,
    pub best_effort_sent: u64,
    pub best_effort_dropped: u64,
}

#[derive(Debug, Default)]
struct LaneCounters {
    critical_sent: AtomicU64,
    best_effort_sent: AtomicU64,
    best_effort_dropped: AtomicU64,
}

/// Cloneable dual-lane sender separating urgent safety commands from best-effort HUD intents.
#[derive(Debug, Clone)]
pub struct DualLaneSender {
    critical_tx: mpsc::Sender<CriticalCommand>,
    best_effort_tx: mpsc::Sender<BestEffortCommand>,
    counters: Arc<LaneCounters>,
}

impl DualLaneSender {
    /// Enqueues a critical command asynchronously, waiting for capacity if needed.
    pub async fn send_critical(&self, cmd: CriticalCommand) -> Result<(), SnapshotError> {
        self.critical_tx
            .send(cmd)
            .await
            .map_err(|_| SnapshotError::ReceiverClosed)?;
        self.counters.critical_sent.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Enqueues a critical command without blocking.
    pub fn try_send_critical(&self, cmd: CriticalCommand) -> Result<(), SnapshotError> {
        match self.critical_tx.try_send(cmd) {
            Ok(()) => {
                self.counters.critical_sent.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => Err(SnapshotError::CriticalLaneFull),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(SnapshotError::ReceiverClosed),
        }
    }

    /// Non-blocking best-effort send that sheds newest traffic cleanly when full.
    pub fn try_send_best_effort(&self, cmd: BestEffortCommand) -> BestEffortSendResult {
        match self.best_effort_tx.try_send(cmd) {
            Ok(()) => {
                self.counters
                    .best_effort_sent
                    .fetch_add(1, Ordering::Relaxed);
                BestEffortSendResult::Queued
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.counters
                    .best_effort_dropped
                    .fetch_add(1, Ordering::Relaxed);
                BestEffortSendResult::DroppedFull
            }
            Err(mpsc::error::TrySendError::Closed(_)) => BestEffortSendResult::Closed,
        }
    }

    /// Returns atomic counters for critical sends, best-effort sends, and dropped best-effort messages.
    pub fn metrics(&self) -> LaneMetrics {
        LaneMetrics {
            critical_sent: self.counters.critical_sent.load(Ordering::Relaxed),
            best_effort_sent: self.counters.best_effort_sent.load(Ordering::Relaxed),
            best_effort_dropped: self.counters.best_effort_dropped.load(Ordering::Relaxed),
        }
    }
}

/// Priority-biased receiver that always drains [`CriticalCommand`]s ahead of [`BestEffortCommand`]s.
#[derive(Debug)]
pub struct DualLaneReceiver {
    critical_rx: mpsc::Receiver<CriticalCommand>,
    best_effort_rx: mpsc::Receiver<BestEffortCommand>,
}

impl DualLaneReceiver {
    /// Non-blocking dequeue strictly prioritizing the critical lane.
    pub fn try_recv(&mut self) -> Option<LaneMessage> {
        if let Ok(cmd) = self.critical_rx.try_recv() {
            return Some(LaneMessage::Critical(cmd));
        }
        if let Ok(cmd) = self.best_effort_rx.try_recv() {
            return Some(LaneMessage::BestEffort(cmd));
        }
        None
    }

    /// Asynchronously receives the next message using `tokio::select! { biased; ... }` so
    /// critical commands always preempt queued best-effort work.
    pub async fn recv(&mut self) -> Option<LaneMessage> {
        tokio::select! {
            biased;
            crit = self.critical_rx.recv() => {
                match crit {
                    Some(cmd) => Some(LaneMessage::Critical(cmd)),
                    None => self.best_effort_rx.recv().await.map(LaneMessage::BestEffort),
                }
            }
            best = self.best_effort_rx.recv() => {
                match best {
                    Some(cmd) => Some(LaneMessage::BestEffort(cmd)),
                    None => self.critical_rx.recv().await.map(LaneMessage::Critical),
                }
            }
        }
    }
}

/// Creates a paired [`DualLaneSender`] and [`DualLaneReceiver`] with explicit lane capacities.
pub fn dual_lane_channel(
    critical_cap: usize,
    best_effort_cap: usize,
) -> (DualLaneSender, DualLaneReceiver) {
    let (critical_tx, critical_rx) = mpsc::channel(critical_cap.max(1));
    let (best_effort_tx, best_effort_rx) = mpsc::channel(best_effort_cap.max(1));
    (
        DualLaneSender {
            critical_tx,
            best_effort_tx,
            counters: Arc::new(LaneCounters::default()),
        },
        DualLaneReceiver {
            critical_rx,
            best_effort_rx,
        },
    )
}

// ============================================================================
// CompositeTelemetryChart (Dual-Axis P50/P95 Sparklines + Volume Bars)
// ============================================================================

/// Single 1-second aligned telemetry sample plotted by [`CompositeTelemetryChart`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryChartPoint {
    pub epoch_s: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub req_s: f64,
    pub count: u64,
    pub errors: u64,
    pub err_pct: f64,
}

/// One pre-projected request volume bar inside a chart rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeBar {
    pub rect: Rect,
    pub has_errors: bool,
    pub count: u64,
}

/// Precomputed deterministic chart geometry separating math from GPU painting.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryChartGeometry {
    pub plot_rect: Rect,
    pub volume_bars: Vec<VolumeBar>,
    pub p50_line: Vec<Pos2>,
    pub p95_line: Vec<Pos2>,
    pub left_axis_max_label: String,
    pub right_axis_max_label: String,
}

/// Dual-axis composite chart rendering 64-second rolling request volume bars alongside
/// P50 (white) and P95 (PWDS Strike Orange `#F97316`) latency sparklines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeTelemetryChart {
    pub window_secs: usize,
    pub points: Vec<TelemetryChartPoint>,
    pub max_latency_ms: f64,
    pub max_volume: f64,
    pub overall: WindowAggregate,
}

impl CompositeTelemetryChart {
    /// Builds a dense `window_secs` timeline anchored at `now_epoch_s` from a [`TelemetrySnapshot`],
    /// zero-filling quiet seconds so bars and sparklines stay temporally aligned.
    pub fn from_snapshot(snapshot: &TelemetrySnapshot, now_epoch_s: u64) -> Self {
        let window_secs = usize::try_from(snapshot.window_secs.clamp(1, 300)).unwrap_or(64);
        Self::from_samples(
            &snapshot.buckets,
            snapshot.overall.clone(),
            window_secs,
            now_epoch_s,
        )
    }

    /// Builds a chart from raw [`MetricBucketSample`] entries.
    pub fn from_samples(
        samples: &[MetricBucketSample],
        overall: WindowAggregate,
        window_secs: usize,
        now_epoch_s: u64,
    ) -> Self {
        let window = window_secs.max(1);
        let start_s = now_epoch_s.saturating_sub((window - 1) as u64);
        let by_sec: BTreeMap<u64, &MetricBucketSample> =
            samples.iter().map(|s| (s.bucket_epoch_s, s)).collect();

        let mut points = Vec::with_capacity(window);
        let mut max_latency_ms = 10.0_f64;
        let mut max_volume = 1.0_f64;

        for offset in 0..window {
            let sec = start_s.saturating_add(offset as u64);
            let pt = if let Some(sample) = by_sec.get(&sec) {
                TelemetryChartPoint {
                    epoch_s: sec,
                    p50_ms: sample.p50_ms.max(0.0),
                    p95_ms: sample.p95_ms.max(sample.p50_ms.max(0.0)),
                    req_s: sample.req_s.max(0.0),
                    count: sample.count,
                    errors: sample.errors,
                    err_pct: sample.err_pct.clamp(0.0, 100.0),
                }
            } else {
                TelemetryChartPoint {
                    epoch_s: sec,
                    ..Default::default()
                }
            };
            max_latency_ms = max_latency_ms.max(pt.p95_ms * 1.15);
            max_volume = max_volume.max((pt.count as f64) * 1.15);
            points.push(pt);
        }

        Self {
            window_secs: window,
            points,
            max_latency_ms,
            max_volume,
            overall,
        }
    }

    /// Projects volume bars and dual-axis latency polylines deterministically inside `bounds`.
    pub fn compute_geometry(&self, bounds: Rect) -> TelemetryChartGeometry {
        let pad_x = 10.0_f32;
        let pad_top = 18.0_f32;
        let pad_bottom = 14.0_f32;
        let plot_rect = Rect::from_min_max(
            Pos2::new(
                (bounds.min.x + pad_x).min(bounds.max.x),
                (bounds.min.y + pad_top).min(bounds.max.y),
            ),
            Pos2::new(
                (bounds.max.x - pad_x).max(bounds.min.x),
                (bounds.max.y - pad_bottom).max(bounds.min.y),
            ),
        );

        let n = self.points.len().max(1);
        let plot_w = plot_rect.width().max(1.0);
        let plot_h = plot_rect.height().max(1.0);
        let slot_w = plot_w / (n as f32);
        let bar_w = (slot_w * 0.68).max(1.0);

        let mut volume_bars = Vec::with_capacity(self.points.len());
        let mut p50_line = Vec::with_capacity(self.points.len());
        let mut p95_line = Vec::with_capacity(self.points.len());

        for (i, pt) in self.points.iter().enumerate() {
            let cx = plot_rect.min.x + (i as f32 + 0.5) * slot_w;

            let vol_frac = ((pt.count as f64) / self.max_volume.max(1.0)).clamp(0.0, 1.0) as f32;
            let bar_h = (vol_frac * plot_h).max(if pt.count > 0 { 2.0 } else { 0.0 });
            if bar_h > 0.0 {
                volume_bars.push(VolumeBar {
                    rect: Rect::from_min_max(
                        Pos2::new(cx - bar_w * 0.5, plot_rect.max.y - bar_h),
                        Pos2::new(cx + bar_w * 0.5, plot_rect.max.y),
                    ),
                    has_errors: pt.errors > 0,
                    count: pt.count,
                });
            }

            let p50_frac = (pt.p50_ms / self.max_latency_ms.max(1.0)).clamp(0.0, 1.0) as f32;
            let p95_frac = (pt.p95_ms / self.max_latency_ms.max(1.0)).clamp(0.0, 1.0) as f32;
            p50_line.push(Pos2::new(cx, plot_rect.max.y - p50_frac * plot_h));
            p95_line.push(Pos2::new(cx, plot_rect.max.y - p95_frac * plot_h));
        }

        TelemetryChartGeometry {
            plot_rect,
            volume_bars,
            p50_line,
            p95_line,
            left_axis_max_label: format!("{:.0} ms", self.max_latency_ms),
            right_axis_max_label: format!("{:.0} req/s", self.max_volume),
        }
    }

    /// Paints the dual-axis chart using Spotify Matte Neutral Dark (`#181818`) surfaces and
    /// PWDS Strike Orange (`#F97316`) P95 latency traces.
    pub fn render(&self, ui: &mut egui::Ui, desired_size: Vec2) -> egui::Response {
        let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
        if ui.is_rect_visible(rect) {
            let painter = ui.painter();
            let geom = self.compute_geometry(rect);

            painter.rect(
                rect,
                CornerRadius::same(8),
                SPOTIFY_DARK.panel_card,
                Stroke::new(1.0, SPOTIFY_DARK.border_subtle),
                egui::StrokeKind::Inside,
            );

            // Subtle horizontal reference gridlines (25%, 50%, 75%).
            for frac in [0.25_f32, 0.50, 0.75] {
                let y = geom.plot_rect.max.y - geom.plot_rect.height() * frac;
                painter.line_segment(
                    [
                        Pos2::new(geom.plot_rect.min.x, y),
                        Pos2::new(geom.plot_rect.max.x, y),
                    ],
                    Stroke::new(1.0, SPOTIFY_DARK.border_subtle),
                );
            }

            // Right-axis request volume bars.
            for bar in &geom.volume_bars {
                let fill = if bar.has_errors {
                    SPOTIFY_DARK.telemetry_error_bar
                } else {
                    SPOTIFY_DARK.telemetry_volume_bar
                };
                painter.rect_filled(bar.rect, CornerRadius::same(2), fill);
            }

            // Left-axis P50 (crisp white) and P95 (PWDS Strike Orange) sparklines.
            if geom.p50_line.len() >= 2 {
                painter.add(egui::Shape::line(
                    geom.p50_line,
                    Stroke::new(1.5, SPOTIFY_DARK.telemetry_p50),
                ));
            }
            if geom.p95_line.len() >= 2 {
                painter.add(egui::Shape::line(
                    geom.p95_line,
                    Stroke::new(2.0, SPOTIFY_DARK.telemetry_p95),
                ));
            }

            // Compact dual-axis top labels.
            let label_font = egui::FontId::monospace(10.5);
            painter.text(
                Pos2::new(rect.min.x + 10.0, rect.min.y + 4.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "P95 {:.0}ms · P50 {:.0}ms (max {})",
                    self.overall.p95_ms, self.overall.p50_ms, geom.left_axis_max_label
                ),
                label_font.clone(),
                SPOTIFY_DARK.text_secondary,
            );
            painter.text(
                Pos2::new(rect.max.x - 10.0, rect.min.y + 4.0),
                egui::Align2::RIGHT_TOP,
                format!(
                    "{:.2} req/s · err {:.1}%",
                    self.overall.req_s, self.overall.err_pct
                ),
                label_font,
                SPOTIFY_DARK.accent_hover,
            );
        }
        response
    }
}

// ============================================================================
// ConfigNode (Origin-Attributed Provenance Tree)
// ============================================================================

/// Provenance source of a configuration value, ordered from lowest to highest precedence.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigOrigin {
    Default,
    SystemPolicy,
    UserFile(String),
    ProjectFile(String),
    EnvVar(String),
    CliFlag(String),
    RuntimeOverride,
}

impl ConfigOrigin {
    /// Numeric precedence rank used to decide whether a new entry overrides or is shadowed.
    pub const fn precedence(&self) -> u8 {
        match self {
            Self::Default => 0,
            Self::SystemPolicy => 1,
            Self::UserFile(_) => 2,
            Self::ProjectFile(_) => 3,
            Self::EnvVar(_) => 4,
            Self::CliFlag(_) => 5,
            Self::RuntimeOverride => 6,
        }
    }

    /// Compact human-readable badge text for settings provenance display.
    pub fn badge_label(&self) -> String {
        match self {
            Self::Default => "default".to_owned(),
            Self::SystemPolicy => "policy".to_owned(),
            Self::UserFile(path) => format!("user:{path}"),
            Self::ProjectFile(path) => format!("project:{path}"),
            Self::EnvVar(var) => format!("env:{var}"),
            Self::CliFlag(flag) => format!("cli:{flag}"),
            Self::RuntimeOverride => "runtime".to_owned(),
        }
    }
}

/// Typed leaf value stored inside a [`ConfigNode`], supporting explicit secret redaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<String>),
    SecretRedacted,
    Null,
}

impl ConfigValue {
    /// Formats the value safely for display (never exposes raw secret payloads).
    pub fn display_value(&self) -> String {
        match self {
            Self::Bool(v) => v.to_string(),
            Self::Int(v) => v.to_string(),
            Self::Float(v) => format!("{v:.3}"),
            Self::Text(v) => v.clone(),
            Self::List(items) => format!("[{}]", items.join(", ")),
            Self::SecretRedacted => "••••••••".to_owned(),
            Self::Null => "null".to_owned(),
        }
    }
}

/// Previous lower-precedence value preserved on a [`ConfigNode`] for audit/debugging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowedValue {
    pub value: ConfigValue,
    pub origin: ConfigOrigin,
}

/// Diff category produced by [`ConfigNode::diff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConfigDiffEntry {
    Added {
        path: String,
        value: ConfigValue,
        origin: ConfigOrigin,
    },
    Removed {
        path: String,
        old_value: ConfigValue,
        old_origin: ConfigOrigin,
    },
    Changed {
        path: String,
        old_value: ConfigValue,
        new_value: ConfigValue,
        old_origin: ConfigOrigin,
        new_origin: ConfigOrigin,
    },
}

/// Hierarchical, origin-attributed configuration provenance tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigNode {
    pub key: String,
    pub full_path: String,
    pub value: Option<ConfigValue>,
    pub origin: ConfigOrigin,
    pub shadowed: Vec<ShadowedValue>,
    pub description: String,
    pub children: BTreeMap<String, ConfigNode>,
}

impl ConfigNode {
    /// Creates an empty root [`ConfigNode`].
    pub fn new_root() -> Self {
        Self {
            key: String::new(),
            full_path: String::new(),
            value: None,
            origin: ConfigOrigin::Default,
            shadowed: Vec::new(),
            description: String::new(),
            children: BTreeMap::new(),
        }
    }

    /// Inserts or updates a dot-delimited leaf path (e.g. `"voice.vad.threshold"`), enforcing
    /// [`ConfigOrigin::precedence`] and preserving shadowed lower-precedence assignments.
    pub fn set_entry(
        &mut self,
        dot_path: &str,
        value: ConfigValue,
        origin: ConfigOrigin,
        description: impl Into<String>,
    ) {
        let segments: Vec<&str> = dot_path
            .split('.')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if segments.is_empty() {
            return;
        }
        let desc = description.into();
        let mut cursor = self;
        let mut built_path = String::new();

        for (idx, seg) in segments.iter().enumerate() {
            if !built_path.is_empty() {
                built_path.push('.');
            }
            built_path.push_str(seg);
            let is_leaf = idx + 1 == segments.len();

            cursor = cursor
                .children
                .entry((*seg).to_owned())
                .or_insert_with(|| ConfigNode {
                    key: (*seg).to_owned(),
                    full_path: built_path.clone(),
                    value: None,
                    origin: ConfigOrigin::Default,
                    shadowed: Vec::new(),
                    description: String::new(),
                    children: BTreeMap::new(),
                });

            if is_leaf {
                if !desc.is_empty() {
                    cursor.description = desc.clone();
                }
                match &cursor.value {
                    None => {
                        cursor.value = Some(value.clone());
                        cursor.origin = origin.clone();
                    }
                    Some(existing_val) => {
                        if origin.precedence() >= cursor.origin.precedence() {
                            cursor.shadowed.push(ShadowedValue {
                                value: existing_val.clone(),
                                origin: cursor.origin.clone(),
                            });
                            cursor.value = Some(value.clone());
                            cursor.origin = origin.clone();
                        } else {
                            cursor.shadowed.push(ShadowedValue {
                                value: value.clone(),
                                origin: origin.clone(),
                            });
                        }
                    }
                }
            }
        }
    }

    /// Looks up a node by dot-delimited path.
    pub fn get(&self, dot_path: &str) -> Option<&Self> {
        let mut cursor = self;
        for seg in dot_path.split('.').map(str::trim).filter(|s| !s.is_empty()) {
            cursor = cursor.children.get(seg)?;
        }
        Some(cursor)
    }

    /// Flattens all leaf nodes in deterministic lexicographical key order.
    pub fn flatten_leaves(&self) -> Vec<&Self> {
        let mut out = Vec::new();
        self.collect_leaves(&mut out);
        out
    }

    fn collect_leaves<'a>(&'a self, out: &mut Vec<&'a Self>) {
        if self.value.is_some() {
            out.push(self);
        }
        for child in self.children.values() {
            child.collect_leaves(out);
        }
    }

    /// Returns a pruned copy of the tree containing only branches whose path, description,
    /// value, or origin matches `query` (case-insensitive).
    pub fn filter(&self, query: &str) -> Option<Self> {
        let needle = query.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return Some(self.clone());
        }
        let self_matches = self.value.is_some()
            && (self.full_path.to_ascii_lowercase().contains(&needle)
                || self.description.to_ascii_lowercase().contains(&needle)
                || self
                    .origin
                    .badge_label()
                    .to_ascii_lowercase()
                    .contains(&needle)
                || self
                    .value
                    .as_ref()
                    .is_some_and(|v| v.display_value().to_ascii_lowercase().contains(&needle)));

        let mut filtered_children = BTreeMap::new();
        for (k, child) in &self.children {
            if let Some(kept) = child.filter(&needle) {
                filtered_children.insert(k.clone(), kept);
            }
        }

        if self_matches || !filtered_children.is_empty() {
            Some(Self {
                key: self.key.clone(),
                full_path: self.full_path.clone(),
                value: if self_matches {
                    self.value.clone()
                } else {
                    None
                },
                origin: self.origin.clone(),
                shadowed: if self_matches {
                    self.shadowed.clone()
                } else {
                    Vec::new()
                },
                description: self.description.clone(),
                children: filtered_children,
            })
        } else {
            None
        }
    }

    /// Computes a deterministic leaf-level diff from `self` to `other`.
    pub fn diff(&self, other: &Self) -> Vec<ConfigDiffEntry> {
        let old_leaves: BTreeMap<&str, &Self> = self
            .flatten_leaves()
            .into_iter()
            .map(|n| (n.full_path.as_str(), n))
            .collect();
        let new_leaves: BTreeMap<&str, &Self> = other
            .flatten_leaves()
            .into_iter()
            .map(|n| (n.full_path.as_str(), n))
            .collect();

        let mut diffs = Vec::new();
        for (path, old_node) in &old_leaves {
            let Some(old_val) = &old_node.value else {
                continue;
            };
            match new_leaves.get(path) {
                None => diffs.push(ConfigDiffEntry::Removed {
                    path: (*path).to_owned(),
                    old_value: old_val.clone(),
                    old_origin: old_node.origin.clone(),
                }),
                Some(new_node) => {
                    if let Some(new_val) = &new_node.value
                        && (new_val != old_val || new_node.origin != old_node.origin)
                    {
                        diffs.push(ConfigDiffEntry::Changed {
                            path: (*path).to_owned(),
                            old_value: old_val.clone(),
                            new_value: new_val.clone(),
                            old_origin: old_node.origin.clone(),
                            new_origin: new_node.origin.clone(),
                        });
                    }
                }
            }
        }
        for (path, new_node) in &new_leaves {
            if !old_leaves.contains_key(path)
                && let Some(new_val) = &new_node.value
            {
                diffs.push(ConfigDiffEntry::Added {
                    path: (*path).to_owned(),
                    value: new_val.clone(),
                    origin: new_node.origin.clone(),
                });
            }
        }
        diffs
    }
}

// ============================================================================
// FleetGridView (1x1 / 2x2 / 3x3 Paginated Multi-Target Wall + render_nonce)
// ============================================================================

/// Multi-target fleet grid geometry presets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FleetLayout {
    Single1x1,
    #[default]
    Quad2x2,
    Grid3x3,
}

impl FleetLayout {
    pub const fn cols(self) -> usize {
        match self {
            Self::Single1x1 => 1,
            Self::Quad2x2 => 2,
            Self::Grid3x3 => 3,
        }
    }

    pub const fn rows(self) -> usize {
        self.cols()
    }

    pub const fn page_size(self) -> usize {
        self.cols() * self.rows()
    }
}

/// Live connectivity and safety status of one target tile in [`FleetGridView`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FleetTargetStatus {
    #[default]
    Idle,
    Active,
    Paused,
    Protected,
    Error,
    Disconnected,
}

/// Metadata and stale-frame guard state for one remote or local target tile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetTile {
    pub target_id: String,
    pub display_name: String,
    pub status: FleetTargetStatus,
    pub action_phase: Option<ActionPhase>,
    pub latency_ms: f64,
    pub fps: f32,
    pub last_frame_revision: u64,
    pub render_nonce: u64,
    pub aspect_ratio: f32,
}

impl FleetTile {
    pub fn new(target_id: impl Into<String>, display_name: impl Into<String>) -> Self {
        Self {
            target_id: target_id.into(),
            display_name: display_name.into(),
            status: FleetTargetStatus::Idle,
            action_phase: None,
            latency_ms: 0.0,
            fps: 0.0,
            last_frame_revision: 0,
            render_nonce: 0,
            aspect_ratio: 16.0 / 9.0,
        }
    }
}

/// Paginated `1×1` / `2×2` / `3×3` multi-target tile wall with a monotonic `render_nonce`
/// guard that rejects delayed async frame decodes belonging to a superseded page or layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetGridView {
    layout: FleetLayout,
    page: usize,
    tiles: Vec<FleetTile>,
    selected_target_id: Option<String>,
    render_nonce: u64,
}

impl Default for FleetGridView {
    fn default() -> Self {
        Self::new(FleetLayout::Quad2x2)
    }
}

impl FleetGridView {
    pub fn new(layout: FleetLayout) -> Self {
        Self {
            layout,
            page: 0,
            tiles: Vec::new(),
            selected_target_id: None,
            render_nonce: 1,
        }
    }

    pub const fn layout(&self) -> FleetLayout {
        self.layout
    }

    pub const fn page(&self) -> usize {
        self.page
    }

    /// Current monotonic `render_nonce` stamped onto outgoing tile-render requests.
    pub const fn render_nonce(&self) -> u64 {
        self.render_nonce
    }

    pub fn selected_target_id(&self) -> Option<&str> {
        self.selected_target_id.as_deref()
    }

    pub fn total_tiles(&self) -> usize {
        self.tiles.len()
    }

    /// Total number of pages (always at least `1`).
    pub fn page_count(&self) -> usize {
        let size = self.layout.page_size();
        self.tiles.len().div_ceil(size).max(1)
    }

    /// Replaces or appends a tile without invalidating the active page unless new layout demands it.
    pub fn upsert_tile(&mut self, tile: FleetTile) {
        if let Some(existing) = self
            .tiles
            .iter_mut()
            .find(|t| t.target_id == tile.target_id)
        {
            *existing = tile;
        } else {
            self.tiles.push(tile);
        }
        self.clamp_page();
    }

    /// Removes a target tile by ID and bumps `render_nonce` if the visible page changed.
    pub fn remove_tile(&mut self, target_id: &str) -> bool {
        let before = self.tiles.len();
        self.tiles.retain(|t| t.target_id != target_id);
        if self.tiles.len() != before {
            if self.selected_target_id.as_deref() == Some(target_id) {
                self.selected_target_id = None;
            }
            self.clamp_page();
            self.bump_nonce();
            true
        } else {
            false
        }
    }

    /// Switches layout (`1×1`, `2×2`, or `3×3`), bumps `render_nonce`, and keeps the selected
    /// target visible on its new page when present.
    pub fn set_layout(&mut self, layout: FleetLayout) {
        if self.layout == layout {
            return;
        }
        self.layout = layout;
        if let Some(sel_id) = &self.selected_target_id
            && let Some(idx) = self.tiles.iter().position(|t| &t.target_id == sel_id)
        {
            self.page = idx / self.layout.page_size();
        }
        self.clamp_page();
        self.bump_nonce();
    }

    /// Navigates to an explicit zero-based page index, clamping to valid bounds and bumping
    /// `render_nonce` whenever the page changes.
    pub fn set_page(&mut self, page: usize) {
        let clamped = page.min(self.page_count().saturating_sub(1));
        if clamped != self.page {
            self.page = clamped;
            self.bump_nonce();
        }
    }

    /// Advances to the next page (clamped at the final page).
    pub fn next_page(&mut self) {
        self.set_page(self.page.saturating_add(1));
    }

    /// Moves to the previous page (clamped at page 0).
    pub fn prev_page(&mut self) {
        self.set_page(self.page.saturating_sub(1));
    }

    /// Selects `target_id` and jumps to the page containing it (bumping `render_nonce` if paged).
    pub fn select_target(&mut self, target_id: &str) -> bool {
        let Some(idx) = self.tiles.iter().position(|t| t.target_id == target_id) else {
            return false;
        };
        self.selected_target_id = Some(target_id.to_owned());
        let target_page = idx / self.layout.page_size();
        self.set_page(target_page);
        true
    }

    /// Slice of tiles visible on the active page.
    pub fn visible_tiles(&self) -> &[FleetTile] {
        let size = self.layout.page_size();
        let start = self.page.saturating_mul(size);
        if start >= self.tiles.len() {
            return &[];
        }
        let end = (start + size).min(self.tiles.len());
        &self.tiles[start..end]
    }

    /// Accepts an incoming decoded frame only if `nonce == self.render_nonce`, the tile is on
    /// the currently visible page, and `frame_revision > tile.last_frame_revision`.
    pub fn accept_frame(&mut self, target_id: &str, nonce: u64, frame_revision: u64) -> bool {
        if nonce != self.render_nonce {
            return false;
        }
        let size = self.layout.page_size();
        let start = self.page.saturating_mul(size);
        let end = (start + size).min(self.tiles.len());
        if start >= end {
            return false;
        }
        let Some(tile) = self.tiles[start..end]
            .iter_mut()
            .find(|t| t.target_id == target_id)
        else {
            return false;
        };
        if frame_revision <= tile.last_frame_revision {
            return false;
        }
        tile.last_frame_revision = frame_revision;
        tile.render_nonce = nonce;
        true
    }

    /// Computes non-overlapping tile rectangles inside `bounds` separated by `gap` pixels.
    pub fn compute_tile_rects(&self, bounds: Rect, gap: f32) -> Vec<(String, Rect)> {
        let cols = self.layout.cols() as f32;
        let rows = self.layout.rows() as f32;
        let gap = gap.max(0.0);
        let cell_w = ((bounds.width() - gap * (cols - 1.0)) / cols).max(1.0);
        let cell_h = ((bounds.height() - gap * (rows - 1.0)) / rows).max(1.0);

        self.visible_tiles()
            .iter()
            .enumerate()
            .map(|(idx, tile)| {
                let col = (idx % self.layout.cols()) as f32;
                let row = (idx / self.layout.cols()) as f32;
                let min = Pos2::new(
                    bounds.min.x + col * (cell_w + gap),
                    bounds.min.y + row * (cell_h + gap),
                );
                let rect = Rect::from_min_size(min, Vec2::new(cell_w, cell_h));
                (tile.target_id.clone(), rect)
            })
            .collect()
    }

    fn clamp_page(&mut self) {
        let max_page = self.page_count().saturating_sub(1);
        if self.page > max_page {
            self.page = max_page;
        }
    }

    fn bump_nonce(&mut self) {
        self.render_nonce = self.render_nonce.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::telemetry_ledger::{TelemetryRequestRecord, TelemetryRing};

    #[tokio::test]
    async fn snapshot_publisher_is_lock_free_monotonic_and_notifies_subscribers() {
        let (publisher, mut sub1) = SnapshotPublisher::new(RuntimeSnapshot::default());
        let sub2 = publisher.subscribe();
        assert_eq!(publisher.subscriber_count(), 2);
        assert_eq!(sub1.latest().revision, 1);

        let rev2 = publisher.publish(RuntimeSnapshot {
            status_message: "Running".into(),
            busy: true,
            action_phase: Some(ActionPhase::Locating),
            ..Default::default()
        });
        assert_eq!(rev2, 2);
        assert!(sub1.has_changed());

        let updated = sub1.wait_changed().await.expect("watch notification");
        assert_eq!(updated.revision, 2);
        assert_eq!(updated.action_phase, Some(ActionPhase::Locating));
        assert!(!sub1.has_changed());

        let rev3_arc = publisher.update(|snap| {
            snap.status_message = "Done".into();
            snap.busy = false;
        });
        assert_eq!(rev3_arc.revision, 3);
        assert_eq!(sub2.latest().revision, 3);
        assert_eq!(sub2.latest().status_message, "Done");
    }

    #[tokio::test]
    async fn dual_lane_channels_prioritize_critical_and_shed_full_best_effort() {
        let (tx, mut rx) = dual_lane_channel(4, 2);

        assert_eq!(
            tx.try_send_best_effort(BestEffortCommand::RefreshTelemetry),
            BestEffortSendResult::Queued
        );
        assert_eq!(
            tx.try_send_best_effort(BestEffortCommand::UiHint("hover".into())),
            BestEffortSendResult::Queued
        );
        // Best-effort lane is full -> drops cleanly without blocking.
        assert_eq!(
            tx.try_send_best_effort(BestEffortCommand::UiHint("overflow".into())),
            BestEffortSendResult::DroppedFull
        );

        // Critical lane remains unblocked and jumps ahead of already-queued best-effort messages.
        tx.try_send_critical(CriticalCommand::StopAll)
            .expect("critical lane accepts stop");

        assert_eq!(
            rx.recv().await,
            Some(LaneMessage::Critical(CriticalCommand::StopAll))
        );
        assert_eq!(
            rx.recv().await,
            Some(LaneMessage::BestEffort(BestEffortCommand::RefreshTelemetry))
        );
        assert_eq!(
            rx.recv().await,
            Some(LaneMessage::BestEffort(BestEffortCommand::UiHint(
                "hover".into()
            )))
        );

        let m = tx.metrics();
        assert_eq!(m.critical_sent, 1);
        assert_eq!(m.best_effort_sent, 2);
        assert_eq!(m.best_effort_dropped, 1);
    }

    #[test]
    fn composite_telemetry_chart_projects_64s_bars_and_sparklines() {
        let ring = TelemetryRing::new();
        let now_ms = 1_700_000_064_000_u64;
        for i in 0..8_u64 {
            ring.record(TelemetryRequestRecord {
                timestamp_ms: now_ms - i * 1_000,
                method: "POST".into(),
                path: "/v1/responses".into(),
                route_alias: "brain".into(),
                model: "gpt-5".into(),
                provider: "openai".into(),
                latency_ms: 40 + i * 25,
                status_code: if i == 2 { 500 } else { 200 },
            });
        }
        let snap = ring.snapshot_at(now_ms);
        let chart = CompositeTelemetryChart::from_snapshot(&snap, now_ms / 1_000);
        assert_eq!(chart.points.len(), 64);

        let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 120.0));
        let geom = chart.compute_geometry(bounds);
        assert_eq!(geom.p50_line.len(), 64);
        assert_eq!(geom.p95_line.len(), 64);
        assert_eq!(geom.volume_bars.len(), 8);
        assert_eq!(geom.volume_bars.iter().filter(|b| b.has_errors).count(), 1);
        // P95 point y is always <= P50 point y (screen Y grows downward, P95 >= P50).
        for (p50, p95) in geom.p50_line.iter().zip(&geom.p95_line) {
            assert!(p95.y <= p50.y + 0.01);
        }

        // Verify egui painting runs cleanly headless.
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = chart.render(ui, Vec2::new(360.0, 110.0));
        });
        out.textures_delta.clear();
    }

    #[test]
    fn config_node_tracks_precedence_shadowing_filtering_and_diff() {
        let mut root = ConfigNode::new_root();
        root.set_entry(
            "voice.vad.threshold",
            ConfigValue::Float(0.5),
            ConfigOrigin::Default,
            "VAD speech probability threshold",
        );
        root.set_entry(
            "voice.vad.threshold",
            ConfigValue::Float(0.65),
            ConfigOrigin::EnvVar("SKYSTRIKE_VAD_THRESHOLD".into()),
            "",
        );
        // Lower precedence write is recorded as shadowed without overwriting EnvVar.
        root.set_entry(
            "voice.vad.threshold",
            ConfigValue::Float(0.45),
            ConfigOrigin::UserFile("settings.json".into()),
            "",
        );
        root.set_entry(
            "providers.openai.api_key",
            ConfigValue::SecretRedacted,
            ConfigOrigin::UserFile("vault".into()),
            "Encrypted credential reference",
        );

        let node = root.get("voice.vad.threshold").expect("leaf exists");
        assert_eq!(node.value, Some(ConfigValue::Float(0.65)));
        assert_eq!(
            node.origin,
            ConfigOrigin::EnvVar("SKYSTRIKE_VAD_THRESHOLD".into())
        );
        assert_eq!(node.shadowed.len(), 2);

        let secret_node = root.get("providers.openai.api_key").expect("secret leaf");
        assert_eq!(
            secret_node.value.as_ref().expect("val").display_value(),
            "••••••••"
        );

        let filtered = root.filter("vad").expect("filter match");
        assert_eq!(filtered.flatten_leaves().len(), 1);

        let mut next = root.clone();
        next.set_entry(
            "voice.vad.threshold",
            ConfigValue::Float(0.75),
            ConfigOrigin::RuntimeOverride,
            "",
        );
        next.set_entry(
            "ui.locale",
            ConfigValue::Text("ja".into()),
            ConfigOrigin::CliFlag("--locale".into()),
            "Active HUD locale",
        );
        let diffs = root.diff(&next);
        assert_eq!(diffs.len(), 2);
    }

    #[test]
    fn fleet_grid_view_paginates_layouts_and_blocks_stale_render_nonces() {
        let mut grid = FleetGridView::new(FleetLayout::Quad2x2);
        for i in 1..=10 {
            grid.upsert_tile(FleetTile::new(format!("vm-{i}"), format!("Target {i}")));
        }
        assert_eq!(grid.page_count(), 3);
        assert_eq!(grid.visible_tiles().len(), 4);

        let nonce0 = grid.render_nonce();
        assert!(grid.accept_frame("vm-1", nonce0, 1));
        // Duplicate or older frame revision rejected.
        assert!(!grid.accept_frame("vm-1", nonce0, 1));
        // Off-page tile rejected.
        assert!(!grid.accept_frame("vm-6", nonce0, 1));

        grid.next_page();
        let nonce1 = grid.render_nonce();
        assert!(nonce1 > nonce0);
        // Delayed frame from previous page with stale nonce is rejected even if revision is higher.
        assert!(!grid.accept_frame("vm-5", nonce0, 99));
        assert!(grid.accept_frame("vm-5", nonce1, 2));

        // Layout switch to 3x3 bumps nonce and places up to 9 tiles on page 0.
        grid.select_target("vm-5");
        grid.set_layout(FleetLayout::Grid3x3);
        let nonce2 = grid.render_nonce();
        assert!(nonce2 > nonce1);
        assert_eq!(grid.page(), 0);
        assert_eq!(grid.visible_tiles().len(), 9);
        assert_eq!(grid.page_count(), 2);

        let rects = grid.compute_tile_rects(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(920.0, 620.0)),
            10.0,
        );
        assert_eq!(rects.len(), 9);
        // Verify non-overlapping layout.
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                assert!(!rects[i].1.intersects(rects[j].1));
            }
        }
    }

    #[test]
    fn fleet_grid_view_1x1_and_remove_tile_clamps_page_and_bumps_nonce() {
        let mut grid = FleetGridView::new(FleetLayout::Single1x1);
        grid.upsert_tile(FleetTile::new("a", "Alpha"));
        grid.upsert_tile(FleetTile::new("b", "Beta"));
        assert_eq!(grid.page_count(), 2);
        grid.next_page();
        assert_eq!(grid.page(), 1);
        assert_eq!(grid.visible_tiles()[0].target_id, "b");

        let before_nonce = grid.render_nonce();
        assert!(grid.remove_tile("b"));
        assert!(grid.render_nonce() > before_nonce);
        assert_eq!(grid.page(), 0);
        assert_eq!(grid.visible_tiles().len(), 1);
        assert_eq!(grid.visible_tiles()[0].target_id, "a");
        assert!(!grid.accept_frame("b", grid.render_nonce(), 10));
    }

    #[test]
    fn runtime_snapshot_serde_roundtrip_and_zero_subscriber_publish() {
        let (publisher, sub) = SnapshotPublisher::new(RuntimeSnapshot::default());
        drop(sub);
        assert_eq!(publisher.subscriber_count(), 0);

        let rev = publisher.publish(RuntimeSnapshot {
            published_at_ms: 1_700_000_000_000,
            mode: AgentMode::Drive,
            locale: Locale::Ja,
            action_phase: Some(ActionPhase::Clicking),
            busy: true,
            voice_caption: Some("click submit".into()),
            queued_task_count: 2,
            ..Default::default()
        });
        assert_eq!(rev, 2);

        let current = publisher.current();
        let json = serde_json::to_string(&*current).expect("serialize RuntimeSnapshot");
        let decoded: RuntimeSnapshot =
            serde_json::from_str(&json).expect("deserialize RuntimeSnapshot");
        assert_eq!(decoded, *current);
    }
}
