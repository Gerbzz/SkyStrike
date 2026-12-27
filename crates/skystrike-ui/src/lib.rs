//! `skystrike-ui`: PWDS 2026 Dark-Studio `eframe`/`egui` single-screen Voice Companion HUD
//! and Win32 per-monitor `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay.

pub mod buddy;
pub mod draw_layer;
pub mod ff_activity;
pub mod ff_agent_step;
pub mod ff_answer_card;
pub mod ff_app_state;
pub mod ff_box_focus;
pub mod ff_coach;
pub mod ff_command_panel;
pub mod ff_components;
pub mod ff_demo_stage;
pub mod ff_draw_overlay;
pub mod ff_draw_shots;
pub mod ff_history;
pub mod ff_model_picker;
pub mod ff_notices;
pub mod ff_onboard_render;
pub mod ff_onboarding;
pub mod ff_popover_view;
pub mod ff_selftest_ui;
pub mod ff_settings;
pub mod ff_share_view;
pub mod ff_shortcut_rec;
pub mod ff_sky_backdrop;
pub mod ff_speech_panel;
pub mod ff_update_ui;
pub mod ff_view_state;
pub mod hud;
pub mod os_bar_bounds;
pub mod os_bar_ui;
pub mod os_helper_ui;
pub mod os_label_place;
pub mod os_menu_ui;
pub mod os_presence;
pub mod os_review_ui;
pub mod os_setup_ui;
pub mod os_sky;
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
    LiveSessionCommand, LiveSessionHandle, LiveSessionSnapshot, SessionTurnRecord,
    TurnLatencyMetrics, UserSettings, VoiceSetupState, default_settings_path, humanize_command,
    initial_voice_setup_state, load_user_settings_from, save_user_settings_to,
};
pub use theme::{Palette, ThemeChoice, palette};
