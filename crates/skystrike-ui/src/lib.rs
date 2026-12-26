//! `skystrike-ui`: PWDS 2026 Dark-Studio `eframe`/`egui` HUD and Win32 per-monitor
//! `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay.

pub mod hud;
pub mod overlay;
pub mod theme;

pub use hud::{SkyStrikeApp, StudioView, window_icon};
pub use overlay::{OverlayAction, OverlayAnnotation, OverlaySession, OverlayShape};
pub use theme::{Palette, ThemeChoice, palette};
