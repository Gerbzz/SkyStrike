//! `skystrike-core`: Streaming DSL parser, `<10 µs` precompiled `instant.match` fast paths,
//! `SafetyGate` + concurrent speculative `prefetch_risk`, `patchMatches` drift guard,
//! UIA delta diffing, parameterized `{{field}}` workflows, and `show numbers` badge indexing.

pub mod instant;
pub mod numbers;
pub mod parser;
pub mod patch;
pub mod safety;
pub mod types;
pub mod uia_diff;
pub mod workflows;

pub use types::{
    ActionCommand, AgentMode, CapturedFrame, CoordinateSpace, MediaAction, MouseButton,
    SnapDirection, UiElement, WindowIdentity, WindowInfo,
};
