//! `skystrike-core`: Streaming DSL parser, `<10 µs` precompiled `instant.match` fast paths,
//! `SafetyGate` + concurrent speculative `prefetch_risk`, `patchMatches` drift guard,
//! UIA delta diffing, parameterized `{{field}}` workflows, `show numbers` badge indexing,
//! Wave A control-plane/safety/logging/signing primitives, Wave B inbound MCP server,
//! coding-agent `connect`/`SKILL.md` configurator, bounded terminal output, shell-free file ops,
//! Wave C precision affine geometry, evidence-cited `TaskDag` + `VerifierJob` + `Assessor`,
//! `ReplaySpan` + `ContextCompactor` + secret-scanned `MemoryStore` + privacy handovers,
//! daily sharded telemetry ledgers, grounding/liveness benchmark suites, and Wave D
//! compile-time 9-locale `i18n`, OS-agnostic `tray`, cross-platform `DesktopBackend`
//! (`linux_backend` + `macos_backend`), and self-removal-safe `os_service`.

pub mod affine;
pub mod assessor;
pub mod authority;
/// Common machine-readable diagnostics for all controller frontends.
pub mod errors {
    pub use crate::authority::{Retryability, StrikeError, StrikeErrorCode};
}
pub mod bench_suite;
#[path = "os_browser_cmds.rs"]
pub mod browser_commands;
pub mod compaction;
pub mod conformance;
pub mod connect;
pub mod context_privacy;
pub mod desktop_backend;
pub mod file_ops;
pub mod handoff;
pub mod hold;
pub mod i18n;
pub mod instant;
pub mod ledger;
pub mod linux_backend;
pub mod logging;
pub mod macos_backend;
pub mod mcp_server;
pub mod memory_store;
pub mod numbers;
pub mod op_journal;
pub use browser_commands as os_browser_cmds;
pub mod os_service;
pub mod parser;
pub mod patch;
pub mod region_guard;
pub mod replay_span;
pub mod safety;
pub mod scheduler;
pub mod session_events;
pub mod signing;
pub mod task_dag;
pub mod telemetry_ledger;
pub mod terminal_output;
pub mod transfer;
pub mod tray;
pub mod types;
pub mod uia_diff;
pub mod verifier;
pub mod workflows;

pub use desktop_backend::{
    AccessibilityQuery, AccessibilitySnapshot, BackendCapabilities, BackendError, CaptureRequest,
    CaptureTarget, DesktopBackend, DesktopFrame, DisplayEnvSnapshot, DisplayProbe,
    DisplayProbeReport, FrameMoveRect, FramePixelFormat, HeadlessBackend, InputReceipt,
    KeyboardEvent, MonitorDescriptor, NativeBackend, OcrRequest, OcrResult, OcrWord, PlatformKind,
    PointerEvent, PtyReadChunk, PtySessionId, PtySpawnSpec,
};
pub use i18n::{
    ActionPhase, I18nError, Locale, TextDirection, UiMsgKey, VoiceLine, VoiceLineView, format_msg,
    format_msg_lossy, translate,
};
pub use linux_backend::{LinuxBackend, LinuxBackendConfig, LinuxDisplayServer};
pub use macos_backend::{MacOsBackend, MacOsPermissionStatus};
pub use os_service::{
    Launchd, NativeServiceBackend, RestartPolicy, ServiceBackend, ServiceBackendKind, ServiceError,
    ServicePlan, ServiceScope, ServiceSpec, ServiceState, ServiceStatus, ServiceStep, SystemdUser,
    UninstallMode, WindowsTaskScheduler,
};
pub use tray::{
    MockTrayHost, MonotonicMenuIds, NoopTrayHost, OwnWindows, OwnedWindowGuard, ShowPlace,
    TrayAction, TrayActionBus, TrayActionReceiver, TrayAvailability, TrayAvailabilityChannel,
    TrayAvailabilityWatcher, TrayError, TrayHost, TrayIndicator, TrayLabels, TrayMenuEntry,
    TrayMenuSnapshot, TraySnapshot, TrayVisibilityController,
};

pub use affine::{
    Affine2D, FieldState, IntPoint2D, IntRect, LookTable, ObservationViewport, Point2D,
    RegionAnchor, SemanticCapacitySlots, SemanticTruncation, ViewRegion,
};
pub use assessor::{
    AssessmentSubmission, Assessor, AssessorDecision, AsyncOperationState, AsyncOperationStatus,
    CompletionGap, EvidenceCitation, FinishCall, FinishStatus, RequirementAssessment,
    RequirementStatus, StepCompletionStatus, StepEvidenceRecord, TargetEvidence,
};
pub use authority::{
    Authority, DispatchDisposition, ExecutionEpoch, GrantLease, GrantOwner, StrikeError,
};
pub use bench_suite::{
    BenchStatus, CallTrace, GroundingBench, GroundingCase, GroundingPrediction, LiveGui20Probe,
    MotionTrace, StreamLivenessProbe,
};
pub use compaction::{
    ArchiveManifest, CompactionMessage, ContextCompactor, MessagePart, StepLedger,
};
pub use connect::{
    ConnectError, ConnectOutcome, ConnectReport, HostClient, SkillInstallOutcome, SkillStatus,
    SkillTarget, SkillUninstallOutcome,
};
pub use context_privacy::{
    CapabilityRole, ContextHandover, PrivacyScope, PromptContext, ScreenTruthFact, SessionContext,
};
pub use file_ops::{FileOps, FileOpsError, SafePath};
pub use hold::{ControlTimeline, InputLedger, MotionRing};
pub use logging::{
    LogConfig, LogFilter, LogFormat, LogLevel, LogRecord, OperationalLayer, OperationalLogger,
};
pub use mcp_server::{McpBackend, McpProtocolState, McpServer, OutboundFrame};
pub use memory_store::{
    MemoryConfig, MemoryError, MemoryProfileId, MemoryRevision, MemorySnapshot, MemoryStore,
    contains_sensitive_memory, scan_sensitive_memory,
};
pub use parser::{
    SYSTEM_AUTOMATION_PROMPT, VISUAL_VERIFIER_PROMPT, VerifierVerdict, parse_verifier_verdict,
};
pub use region_guard::{BoundariesConfig, BoundaryDecision, PolicyGate};
pub use replay_span::{
    BudgetAction, ContextCapabilities, HttpProjection, ProjectionKey, ProviderCacheConfig, Replay,
    ReplaySpan,
};
pub use signing::{KeyStatus, PinnedKey, RELEASE_SIGNING_KEYS, ReleaseSignature, TrustAnchor};
pub use task_dag::{
    DagError, PlanLifecycle, PlanStep, ResourceLockSet, SkillLibrary, StepProfile, TaskDag,
    TurnOutcome,
};
pub use telemetry_ledger::{HistoryRecord, HistoryStamp, JsonlLedger, TelemetryRing, UsageRecord};
pub use terminal_output::{BoundedOutput, SentinelFramingParser};
pub use types::{
    ActionCommand, AgentMode, CapturedFrame, CoordinateSpace, MediaAction, MouseButton,
    SnapDirection, UiElement, WindowIdentity, WindowInfo,
};
pub use verifier::{
    DeferredCapture, Expectation, ExpectationMode, OsPredicate, SemanticAssertion, SemanticDiff,
    VerificationReceipt, VerifierJob, VerifierJobStatus, VisualDiff,
};
