//! `skystrike-ui`: Studio HUD 2.0 (Spotify Matte Neutral Dark + PWDS Strike Orange) `eframe`/`egui`
//! Voice Companion HUD, `Ctrl+K` `CommandPalette`, lock-free `Arc<RuntimeSnapshot>` watch channel,
//! hardened zero-wakeup overlay guards (`PriorStop`, `OverlayCanvas`, `CaptureVisibilityBarrier`),
//! and cross-OS / Win32 per-monitor `tiny-skia` click-through overlay.

mod action_journal;
mod attached_overlay;
pub mod buddy;
mod connections;
mod controller_plan;
pub mod draw_layer;
pub mod hud;
mod inspector;
mod operator_tasks;
pub mod overlay;
pub mod overlay_guard;
pub mod palette;
#[cfg(any(not(windows), feature = "portable-backend"))]
pub mod portable_backend;
pub mod reflex;
mod scout;
pub mod session;
pub mod session_wave_c;
pub mod snapshot;
pub mod spotify_theme;
mod text_measure;
pub mod theme;

pub use buddy::{BuddyFlight, BuddyMode, BuddyState, render_buddy};
pub use draw_layer::{
    DEFAULT_ANNOTATION_DURATION_S, TimedAnnotation, arrow_control, compute_callout_rect,
    head_angle, head_corners, render_timed_annotation, render_timed_annotations,
};
pub use hud::{HudLaunchConfig, SkyStrikeApp, StudioView, window_icon};
pub use overlay::{OverlayAction, OverlayAnnotation, OverlaySession, OverlayShape};
pub use overlay_guard::{
    CanvasRect, CaptureBarrierMode, CaptureBarrierState, CaptureLease, CaptureVisibilityBarrier,
    DockEdge, EdgeDockAutoTuck, FixedStopPillLayout, IdleTimerScheduler, MonitorOutput,
    OverlayCanvas, OverlayGuardError, OverlayHitTarget, OverlayPressOutcome, OverlayPresses,
    PriorStop, PriorStopEntry, SkinCatalog, StopHitResult, TimerSource,
};
pub use palette::{
    AliasError, AliasOrigin, BannerStep, BannerStepStatus, CommandPalette, ConfirmDecision,
    ConfirmFocus, ConfirmModal, FuzzyMatch, MergedRunTimeline, PaletteActivation, PaletteCommand,
    PaletteHit, PhaseBanner, PhaseBannerCounts, ResolvedAlias, RunCatalog, RunLogEntry,
    RunLogLevel, UserAlias, UserAliasTable, Wizard,
};
pub use session::{
    LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, McpServerConfig, SavedWorkflow,
    SessionTurnRecord, TurnLatencyMetrics, UserSettings, VoiceSetupState, default_settings_path,
    humanize_command, initial_voice_setup_state, load_user_settings_from, save_user_settings_to,
};
pub use snapshot::{
    BestEffortCommand, BestEffortSendResult, CompositeTelemetryChart, ConfigDiffEntry, ConfigNode,
    ConfigOrigin, ConfigValue, CriticalCommand, DualLaneReceiver, DualLaneSender, FleetGridView,
    FleetLayout, FleetTargetStatus, FleetTile, LaneMessage, LaneMetrics, RuntimeSnapshot,
    ShadowedValue, SnapshotError, SnapshotPublisher, SnapshotSubscriber, TelemetryChartGeometry,
    TelemetryChartPoint, VolumeBar, dual_lane_channel,
};
pub use spotify_theme::{
    SPOTIFY_DARK, SPOTIFY_EGUI_PALETTE, SpotifyDarkPalette, apply_spotify_dark_visuals,
    build_spotify_dark_style, configure_spotify_dark_style, primary_cta_style,
    strike_orange_button,
};
pub use theme::{Palette, ThemeChoice, palette as theme_palette};
