//! `skystrike-ui`: PWDS 2026 Dark-Studio `eframe`/`egui` single-screen Voice Companion HUD
//! and Win32 per-monitor `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay.

pub mod hud;
pub mod overlay;
pub mod session;
pub mod theme;

pub use hud::{HudLaunchConfig, SkyStrikeApp, StudioView, window_icon};
pub use overlay::{OverlayAction, OverlayAnnotation, OverlaySession, OverlayShape};
pub use session::{
    LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, SessionTurnRecord,
    TurnLatencyMetrics, UserSettings, VoiceSetupState, default_settings_path, humanize_command,
    initial_voice_setup_state, load_user_settings_from, save_user_settings_to,
};
pub use theme::{Palette, ThemeChoice, palette};
