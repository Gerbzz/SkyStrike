//! `skystrike-ui`: PWDS 2026 Dark-Studio `eframe`/`egui` single-screen Voice Companion HUD
//! and Win32 per-monitor `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay.

pub mod buddy;
pub mod draw_layer;
pub mod hud;
pub mod overlay;
pub mod session;
pub mod theme;

pub use buddy::{BuddyFlight, BuddyMode, BuddyState, render_buddy};
pub use draw_layer::{
    DEFAULT_ANNOTATION_DURATION_S, TimedAnnotation, arrow_control, compute_callout_rect,
    head_angle, head_corners, render_timed_annotation, render_timed_annotations,
};
pub use hud::{HudLaunchConfig, SkyStrikeApp, StudioView, window_icon};
pub use overlay::{OverlayAction, OverlayAnnotation, OverlaySession, OverlayShape};
pub use session::{
    LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, McpServerConfig, SavedWorkflow,
    SessionTurnRecord, TurnLatencyMetrics, UserSettings, VoiceSetupState, default_settings_path,
    humanize_command, initial_voice_setup_state, load_user_settings_from, save_user_settings_to,
};
pub use theme::{Palette, ThemeChoice, palette};
