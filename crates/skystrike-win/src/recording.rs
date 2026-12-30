//! Pure-Rust Windows Media Foundation H.264 + lazy AAC MP4 operator recording
//! with **`ProtectedPaused` black `CleanPoint` keyframe + PCM silence zeroing**,
//! sparse 128×128 [`TileSnapshot`] HUD exposure latching, [`RecordingVoiceGuard`],
//! and same-filesystem [`RecordingFile`] staging.
//!
//! Privacy & engineering invariants:
//! - Loads `mfplat.dll` and `mfreadwrite.dll` dynamically via
//!   `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)` — zero external
//!   `ffmpeg` binaries, zero Python/Node sidecars, immune to DLL-planting.
//! - Entering `ProtectedPaused` immediately replaces outgoing video pixels with
//!   a pure-black BGRA frame, suppresses HUD compositing, stamps
//!   `MFSampleExtension_CleanPoint = 1` + `MFSampleExtension_Discontinuity = 1`,
//!   forces an H.264 IDR keyframe via `ICodecAPI(CODECAPI_AVEncVideoForceKeyFrame)`,
//!   and replaces outgoing audio PCM with volatile-zeroed silence.
//! - [`HudRecordingLatch`] tracks 128×128 sparse premultiplied RGBA [`TileSnapshot`]
//!   tiles and permanently latches any transient HUD exposure during clean
//!   (`include_hud = false`) recordings so leaked HUD frames fail closed with
//!   [`RecordingErrorCode::CleanUnsupported`].
//! - [`RecordingVoiceGuard`] suppresses live voice captions on all registered
//!   HUD displays (with synchronous ack handshake) before frame 0 without hiding Stop.
//! - [`RecordingFile`] stages `.part.mp4` files inside a born-private directory
//!   on the **same filesystem** as the final `.mp4` so publication is a single
//!   fsynced atomic `rename` with UTC collision suffixes and disk quota enforcement.

use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::{oneshot, watch};

use crate::capture::CaptureRect;
use crate::frame_gate::volatile_zeroize_slice;
use crate::private_fs::Win32SecurityOps;

/// Canonical audio sample rate expected by [`Mp4Recorder`] (`48 kHz` mono PCM16).
pub const RECORDING_AUDIO_RATE_HZ: u32 = 48_000;
/// Default video capture / encode frame rate (`30 fps`).
pub const DEFAULT_RECORDING_FPS: u32 = 30;
/// Media Foundation 100-nanosecond tick count per second.
pub const MF_TICKS_PER_SECOND: i64 = 10_000_000;
/// Edge length (in physical pixels) of one sparse HUD recording tile (`128 × 128`).
pub const RECORDING_TILE_EDGE: usize = 128;
/// Default synchronous timeout waiting for HUD displays to acknowledge voice suppression.
pub const DEFAULT_VOICE_GUARD_ACK_TIMEOUT: Duration = Duration::from_millis(250);

/// One heap-allocated `128 × 128` premultiplied RGBA8 tile (`64 KiB`).
pub type RecordingTile = Arc<[u8; RECORDING_TILE_EDGE * RECORDING_TILE_EDGE * 4]>;

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Core Recording Types, State Machine & Errors
// ============================================================================

/// High-level lifecycle state of the operator screen recording subsystem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingState {
    #[default]
    Idle,
    Recording,
    /// Privacy pause active (e.g. password/private window focused): pure-black
    /// `CleanPoint` video keyframes + zeroed PCM silence emitted.
    ProtectedPaused,
    Stopping,
    Unavailable,
    Failed,
}

/// Typed failure codes surfaced by [`RecordingError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingErrorCode {
    CleanUnsupported,
    DiskFull,
    AlreadyActive,
    NotActive,
    EncoderFailed,
    PermissionDenied,
    IoError,
    Unavailable,
}

/// Structured recording error preserving both machine-readable code and diagnostic detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingError {
    pub code: RecordingErrorCode,
    pub detail: String,
}

impl RecordingError {
    pub fn new(code: RecordingErrorCode, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for RecordingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.detail)
    }
}

impl std::error::Error for RecordingError {}

/// User-configurable settings for local operator MP4 recording.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingSettings {
    pub output_dir: Option<PathBuf>,
    /// When `false`, guarantees a clean recording with zero SkyStrike HUD pixels.
    pub include_hud: bool,
    /// Optional disk usage cap (MiB) across all files in `output_dir`.
    pub max_disk_mb: Option<u64>,
    pub fps: u32,
    pub prefer_hardware: bool,
    pub capture_audio: bool,
}

impl Default for RecordingSettings {
    fn default() -> Self {
        Self {
            output_dir: None,
            include_hud: true,
            max_disk_mb: None,
            fps: DEFAULT_RECORDING_FPS,
            prefer_hardware: true,
            capture_audio: true,
        }
    }
}

impl RecordingSettings {
    pub fn resolved_dir(&self) -> Option<PathBuf> {
        self.output_dir
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
            .cloned()
    }
}

/// Snapshot published over `tokio::sync::watch` by [`RecordingController`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingStatus {
    pub state: RecordingState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_file: Option<String>,
    #[serde(default)]
    pub has_audio: bool,
    #[serde(default)]
    pub include_hud: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<RecordingErrorCode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

impl RecordingStatus {
    pub const fn is_active(&self) -> bool {
        matches!(
            self.state,
            RecordingState::Recording | RecordingState::ProtectedPaused | RecordingState::Stopping
        )
    }

    pub fn formatted_elapsed(&self) -> String {
        let secs = self.elapsed_secs.unwrap_or(0);
        let hours = secs / 3600;
        let mins = (secs % 3600) / 60;
        let rem = secs % 60;
        if hours > 0 {
            format!("{hours}:{mins:02}:{rem:02}")
        } else {
            format!("{mins:02}:{rem:02}")
        }
    }
}

/// Parameters passed to [`RecordingBackend::start`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingStartRequest {
    pub settings: RecordingSettings,
    pub monitor_id: Option<String>,
}

/// Summary returned when an [`ActiveRecordingSession`] finishes cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingOutcome {
    pub file: PathBuf,
    pub elapsed_secs: u64,
    pub has_audio: bool,
    pub encoder: String,
    pub frames_written: u64,
    pub protected_black_keyframes: u64,
    pub protected_silence_samples: u64,
}

/// Timestamped 48 kHz mono PCM16 chunk delivered from an upstream audio mixer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioPcmChunk {
    pub start_sample_48k: u64,
    pub samples: Vec<i16>,
}

/// Nonblocking audio chunk source consumed by [`WinMp4RecordingBackend`].
///
/// Decouples `skystrike-win` from `skystrike-voice` so the top-level app can wire
/// `skystrike_voice::mixer::AudioMixer` directly into [`RecordingController`].
pub trait RecordingAudioSource: Send + Sync {
    /// Drains any newly available 48 kHz mono PCM chunks up to `now_ns`.
    /// When `protected_paused` is `true`, the source should zero/silence its state;
    /// [`Mp4Recorder`] also enforces hard silence zeroing as defense in depth.
    fn drain_chunks(
        &self,
        now_ns: u64,
        flushing: bool,
        protected_paused: bool,
    ) -> Vec<AudioPcmChunk>;

    /// Detaches any underlying audio tap subscription when recording stops.
    fn detach(&self) {}
}

/// Handle to one live recording session.
pub trait ActiveRecordingSession: Send {
    /// Toggles `ProtectedPaused` live on the running recorder thread.
    fn set_protected_paused(&self, paused: bool);

    /// Stops recording, finalizes the MP4 container, and returns the outcome.
    fn stop(self: Box<Self>) -> Result<RecordingOutcome, RecordingError>;
}

/// Platform/mock backend trait driven by [`RecordingController`].
pub trait RecordingBackend: Send + Sync {
    fn probe(&self, settings: &RecordingSettings) -> Result<String, RecordingError>;

    fn start(
        &self,
        req: RecordingStartRequest,
        temp_path: PathBuf,
        audio: Option<Arc<dyn RecordingAudioSource>>,
        status_tx: watch::Sender<RecordingStatus>,
    ) -> Result<Box<dyn ActiveRecordingSession>, RecordingError>;
}

// ============================================================================
// Same-Filesystem RecordingFile Staging + Disk Quota
// ============================================================================

fn map_io_error(error: io::Error) -> RecordingError {
    let code = match error.kind() {
        io::ErrorKind::StorageFull => RecordingErrorCode::DiskFull,
        io::ErrorKind::PermissionDenied => RecordingErrorCode::PermissionDenied,
        _ => {
            #[cfg(windows)]
            if matches!(error.raw_os_error(), Some(112 | 39)) {
                return RecordingError::new(RecordingErrorCode::DiskFull, error.to_string());
            }
            RecordingErrorCode::IoError
        }
    };
    RecordingError::new(code, error.to_string())
}

/// Formats UTC `SystemTime` into `YYYYMMDD-HHMMSS` using pure-Rust civil calendar math.
pub fn format_utc_recording_stamp(time: SystemTime) -> String {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut days = secs / 86_400;
    let mut year = 1970u32;
    let feb = loop {
        let leap =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let year_days = if leap { 366 } else { 365 };
        if days < year_days {
            break if leap { 29 } else { 28 };
        }
        days -= year_days;
        year += 1;
    };
    let mut month = 1u32;
    for month_len in [31u64, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if days < month_len {
            break;
        }
        days -= month_len;
        month += 1;
    }
    format!(
        "{year:04}{month:02}{:02}-{:02}{:02}{:02}",
        days + 1,
        (secs / 3600) % 24,
        (secs / 60) % 60,
        secs % 60
    )
}

/// Crash-safe same-filesystem staging handle for an in-progress `.part.mp4` movie.
///
/// The temporary file and any native audio/mux sidecars live in the exact same
/// directory as the final `.mp4` so `finalize()` is always an atomic same-FS rename.
#[derive(Debug)]
pub struct RecordingFile {
    dir: PathBuf,
    stem: String,
    temp: PathBuf,
}

impl RecordingFile {
    /// Creates the born-private output directory, verifies disk quota, probes
    /// writeability without leaving a pre-existing file, and returns the staging handle.
    pub fn prepare(settings: &RecordingSettings, time: SystemTime) -> Result<Self, RecordingError> {
        let dir = settings.resolved_dir().ok_or_else(|| {
            RecordingError::new(
                RecordingErrorCode::IoError,
                "No recording directory configured",
            )
        })?;

        #[cfg(windows)]
        {
            Win32SecurityOps::create_private_dir(&dir).map_err(|e| match e {
                crate::private_fs::PrivateFsError::PermissionDenied(m) => {
                    RecordingError::new(RecordingErrorCode::PermissionDenied, m)
                }
                crate::private_fs::PrivateFsError::ReparsePointRejected(m) => {
                    RecordingError::new(RecordingErrorCode::PermissionDenied, m)
                }
                other => RecordingError::new(RecordingErrorCode::IoError, other.to_string()),
            })?;
        }
        #[cfg(not(windows))]
        {
            fs::create_dir_all(&dir).map_err(map_io_error)?;
        }

        let stem = format!("skystrike-{}", format_utc_recording_stamp(time));
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".{stem}-{}-{seq}.part.mp4", std::process::id()));
        let staged = Self { dir, stem, temp };
        staged.check_limit(settings.max_disk_mb)?;

        // Probe create+delete access on the exact staging directory without leaving
        // a pre-existing file behind (Media Foundation requires a fresh output path).
        File::create_new(&staged.temp).map_err(map_io_error)?;
        fs::remove_file(&staged.temp).map_err(map_io_error)?;
        Ok(staged)
    }

    /// Directory containing both the staged `.part.mp4` and the published `.mp4`.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Path to the in-progress `.part.mp4` file on the same filesystem.
    pub fn temp_path(&self) -> &Path {
        &self.temp
    }

    /// Verifies total regular-file bytes in `self.dir` (including active `.part.mp4`
    /// and any `.audio.mp4`/`.mux.mp4` sidecars) have not reached `max_disk_mb`.
    /// Never deletes prior finished movies.
    pub fn check_limit(&self, max_disk_mb: Option<u64>) -> Result<(), RecordingError> {
        let Some(limit_mb) = max_disk_mb else {
            return Ok(());
        };
        let mut total_bytes = 0u64;
        for entry in fs::read_dir(&self.dir).map_err(map_io_error)? {
            let meta = entry.and_then(|e| e.metadata()).map_err(map_io_error)?;
            if meta.is_file() {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
        if total_bytes >= limit_mb.saturating_mul(1024 * 1024) {
            return Err(RecordingError::new(
                RecordingErrorCode::DiskFull,
                format!("Recording directory reached its {limit_mb} MiB disk quota"),
            ));
        }
        Ok(())
    }

    /// Fsyncs the staged `.part.mp4` and atomically renames it to `<stem>.mp4`
    /// (or `<stem>-2.mp4`, `<stem>-3.mp4`, ... on timestamp collision) on the same FS.
    pub fn finalize(self) -> Result<PathBuf, RecordingError> {
        File::options()
            .write(true)
            .open(&self.temp)
            .and_then(|file| file.sync_all())
            .map_err(map_io_error)?;

        let mut target = self.dir.join(format!("{}.mp4", self.stem));
        let mut suffix = 2u32;
        while target.try_exists().map_err(map_io_error)? {
            target = self.dir.join(format!("{}-{suffix}.mp4", self.stem));
            suffix = suffix.saturating_add(1);
        }
        fs::rename(&self.temp, &target).map_err(map_io_error)?;
        Ok(target)
    }

    /// Discards the unfinished `.part.mp4` file cleanly without disturbing other files.
    pub fn discard(&self) {
        let _ = fs::remove_file(&self.temp);
    }
}

// ============================================================================
// TileSnapshot (128x128 Sparse HUD Grid) & Exposure Latch
// ============================================================================

/// Capture exclusion status of SkyStrike's native overlay windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudExclusion {
    /// Every HUD/overlay window is pixel-proof excluded from capture (`WDA_EXCLUDEFROMCAPTURE`).
    All,
    /// Trusted chrome excluded, passive annotations visible in capture.
    TrustedOnly,
    /// No windows excluded (HUD is directly captured by OS).
    None,
    /// Partial/inconsistent exclusion across windows — unsafe for clean recording.
    Mixed,
}

impl HudExclusion {
    /// Verifies exclusion only after all three HUD surfaces read back `WDA_EXCLUDEFROMCAPTURE`.
    pub fn verify(affinity: [bool; 3], pixels_excluded: impl FnOnce() -> bool) -> Self {
        match affinity {
            [true, true, true] if pixels_excluded() => Self::All,
            [false, false, false] => Self::None,
            _ => Self::Mixed,
        }
    }
}

/// Premultiplied RGBA8 raster surface (`width * height * 4` bytes) used for HUD layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaSurface {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaSurface {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, RecordingError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                RecordingError::new(RecordingErrorCode::IoError, "surface size overflow")
            })?;
        if pixels.len() != expected {
            return Err(RecordingError::new(
                RecordingErrorCode::IoError,
                format!(
                    "RgbaSurface length mismatch: expected {expected} bytes, got {}",
                    pixels.len()
                ),
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn zeroed(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            pixels: vec![0u8; len],
        }
    }
}

/// Sparse row-major grid of `128 × 128` premultiplied RGBA8 HUD tiles anchored at `workspace`.
///
/// Transparent tiles are stored as `None` (zero heap allocation), and unchanged tiles
/// share their immutable `Arc` across frames within the same `(workspace, layout_generation)`.
#[derive(Clone)]
pub struct TileSnapshot {
    pub workspace: CaptureRect,
    pub layout_generation: u64,
    pub tiles: Arc<[Option<RecordingTile>]>,
}

impl TileSnapshot {
    /// Grid dimensions `(columns, rows)` covering `workspace`.
    pub fn grid_dims(&self) -> (usize, usize) {
        (
            (self.workspace.width as usize).div_ceil(RECORDING_TILE_EDGE),
            (self.workspace.height as usize).div_ceil(RECORDING_TILE_EDGE),
        )
    }

    /// Number of non-empty allocated 128×128 tiles.
    pub fn occupied_tile_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.is_some()).count()
    }
}

impl fmt::Debug for TileSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TileSnapshot")
            .field("workspace", &self.workspace)
            .field("layout_generation", &self.layout_generation)
            .field("tile_count", &self.tiles.len())
            .field("occupied_tiles", &self.occupied_tile_count())
            .finish()
    }
}

/// Immutable retained HUD snapshot composited onto operator video frames when `include_hud = true`.
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub workspace: CaptureRect,
    pub pill: Option<(CaptureRect, RgbaSurface)>,
    pub panel: Option<(CaptureRect, RgbaSurface)>,
    pub canvas: Option<(CaptureRect, RgbaSurface)>,
    pub tiles: Option<TileSnapshot>,
}

#[derive(Default)]
struct LatchInner {
    exclusion: Option<HudExclusion>,
    snapshot: Option<Arc<HudSnapshot>>,
    recording: bool,
    clean_recording: bool,
    /// Latched `true` whenever a non-`All` exclusion occurs during an active recording.
    /// Cannot be cleared retroactively by hiding the overlay before the next frame read.
    exposed: bool,
}

/// HUD pixel retention & clean-recording exposure latch.
///
/// Use [`HudRecordingLatch::global()`] for process-wide production recording, or
/// [`HudRecordingLatch::new()`] for isolated parallel-safe unit tests.
pub struct HudRecordingLatch {
    inner: Mutex<LatchInner>,
}

impl Default for HudRecordingLatch {
    fn default() -> Self {
        Self {
            inner: Mutex::new(LatchInner::default()),
        }
    }
}

impl HudRecordingLatch {
    /// Creates an isolated latch instance.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Process-wide singleton latch shared between HUD rendering and recording.
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: std::sync::LazyLock<Arc<HudRecordingLatch>> =
            std::sync::LazyLock::new(HudRecordingLatch::new);
        &GLOBAL
    }

    /// Returns `Some(true)` iff exclusion is verified as [`HudExclusion::All`].
    pub fn overlay_excluded(&self) -> Option<bool> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exclusion
            .map(|e| e == HudExclusion::All)
    }

    /// Returns `true` while an active clean (`include_hud = false`) recording is running.
    pub fn is_clean_recording(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clean_recording
    }

    /// Returns `true` if transient HUD exposure has been latched during the current recording.
    pub fn is_exposed_latched(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).exposed
    }

    /// Current retained HUD snapshot (always `None` when not recording or clean-recording).
    pub fn current(&self) -> Option<Arc<HudSnapshot>> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .clone()
    }

    /// Begins recording and latches initial exposure state immediately.
    pub fn begin_recording(self: &Arc<Self>, include_hud: bool) -> HudRecordingGuard {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.recording = true;
        g.clean_recording = !include_hud;
        g.exposed = g.exclusion.is_some_and(|e| e != HudExclusion::All);
        HudRecordingGuard {
            latch: Arc::clone(self),
        }
    }

    /// Verifies capture exclusion at probe, start, and after every video frame read.
    pub fn for_recording(
        &self,
        include_hud: bool,
    ) -> Result<Option<Arc<HudSnapshot>>, RecordingError> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match g.exclusion {
            Some(HudExclusion::Mixed) => Err(RecordingError::new(
                RecordingErrorCode::CleanUnsupported,
                "Windows cannot verify capture exclusion for every SkyStrike HUD window",
            )),
            Some(HudExclusion::All | HudExclusion::TrustedOnly) if include_hud => {
                Ok(g.snapshot.clone())
            }
            _ if !include_hud
                && (g.exposed || g.exclusion.is_some_and(|e| e != HudExclusion::All)) =>
            {
                Err(RecordingError::new(
                    RecordingErrorCode::CleanUnsupported,
                    "Clean recording requires verified capture exclusion and zero exposed HUD layers",
                ))
            }
            _ => Ok(None),
        }
    }

    /// Builds a sparse 128×128 [`TileSnapshot`] from an RGBA8 canvas surface, reusing
    /// untouched `Arc` tiles from the last published snapshot when `damage` is provided.
    ///
    /// Returns `None` when not recording or when `clean_recording` is active.
    pub fn build_recording_tiles(
        &self,
        workspace: CaptureRect,
        layout_generation: u64,
        canvas: Option<&RgbaSurface>,
        damage: Option<&[CaptureRect]>,
    ) -> Option<TileSnapshot> {
        let previous = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !g.recording || g.clean_recording {
                return None;
            }
            g.snapshot.as_ref().and_then(|s| s.tiles.clone())
        };
        let previous = previous.filter(|grid| {
            grid.workspace == workspace && grid.layout_generation == layout_generation
        });
        if matches!(damage, Some([])) && previous.is_some() {
            return previous;
        }
        let cols = (workspace.width as usize).div_ceil(RECORDING_TILE_EDGE);
        let rows = (workspace.height as usize).div_ceil(RECORDING_TILE_EDGE);
        let mut tiles = vec![None; cols * rows];
        if let Some(surface) = canvas {
            for (idx, slot) in tiles.iter_mut().enumerate() {
                let tx = (idx % cols) * RECORDING_TILE_EDGE;
                let ty = (idx / cols) * RECORDING_TILE_EDGE;
                let tile_rect = CaptureRect {
                    x: tx as i32,
                    y: ty as i32,
                    width: RECORDING_TILE_EDGE as u32,
                    height: RECORDING_TILE_EDGE as u32,
                };
                if let (Some(old), Some(patches)) = (&previous, damage)
                    && !patches.iter().any(|&p| rects_intersect(p, tile_rect))
                {
                    *slot = old.tiles[idx].clone();
                } else {
                    *slot = extract_sparse_tile(surface, tx, ty);
                }
            }
        }
        Some(TileSnapshot {
            workspace,
            layout_generation,
            tiles: tiles.into(),
        })
    }

    /// Publishes an updated exclusion status and optional retained HUD surfaces/tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_tiles(
        &self,
        workspace: CaptureRect,
        exclusion: HudExclusion,
        pill: Option<(CaptureRect, &RgbaSurface)>,
        panel: Option<(CaptureRect, &RgbaSurface)>,
        clear_panel: bool,
        canvas: Option<(CaptureRect, &RgbaSurface)>,
        tiles: Option<TileSnapshot>,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.exclusion = Some(exclusion);
        if !g.recording {
            return;
        }
        // Latch exposure permanently for this recording before returning on clean_recording!
        g.exposed |= exclusion != HudExclusion::All;
        if g.clean_recording {
            return;
        }
        if g.snapshot
            .as_ref()
            .is_some_and(|s| s.workspace != workspace)
        {
            g.snapshot = None;
        }
        let next = Arc::make_mut(g.snapshot.get_or_insert_with(|| {
            Arc::new(HudSnapshot {
                workspace,
                pill: None,
                panel: None,
                canvas: None,
                tiles: None,
            })
        }));
        if let Some((bounds, surf)) = pill {
            next.pill = Some((bounds, surf.clone()));
        }
        if clear_panel {
            next.panel = None;
        } else if let Some((bounds, surf)) = panel {
            next.panel = Some((bounds, surf.clone()));
        }
        if let Some(tile_grid) = tiles.filter(|t| t.workspace == workspace) {
            next.tiles = Some(tile_grid);
            next.canvas = None;
        } else if let Some((bounds, surf)) = canvas {
            next.tiles = None;
            next.canvas = Some((bounds, surf.clone()));
        }
    }

    /// Clears exclusion and retained snapshot without clearing an active `exposed` latch.
    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.exclusion = None;
        g.snapshot = None;
    }
}

/// RAII guard balancing [`HudRecordingLatch::begin_recording`].
#[must_use]
pub struct HudRecordingGuard {
    latch: Arc<HudRecordingLatch>,
}

impl Drop for HudRecordingGuard {
    fn drop(&mut self) {
        let mut g = self.latch.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.recording = false;
        g.clean_recording = false;
        g.exposed = false;
        g.snapshot = None;
    }
}

fn rects_intersect(a: CaptureRect, b: CaptureRect) -> bool {
    let a_right = i64::from(a.x) + i64::from(a.width);
    let a_bottom = i64::from(a.y) + i64::from(a.height);
    let b_right = i64::from(b.x) + i64::from(b.width);
    let b_bottom = i64::from(b.y) + i64::from(b.height);
    i64::from(a.x) < b_right
        && a_right > i64::from(b.x)
        && i64::from(a.y) < b_bottom
        && a_bottom > i64::from(b.y)
}

fn extract_sparse_tile(surface: &RgbaSurface, x: usize, y: usize) -> Option<RecordingTile> {
    let stride = surface.width as usize;
    let height_total = surface.height as usize;
    if x >= stride || y >= height_total {
        return None;
    }
    let copy_w = (stride - x).min(RECORDING_TILE_EDGE) * 4;
    let copy_h = (height_total - y).min(RECORDING_TILE_EDGE);
    let row_slice = |row: usize| -> &[u8] {
        let start = ((y + row) * stride + x) * 4;
        &surface.pixels[start..start + copy_w]
    };
    let first_non_empty = (0..copy_h).find(|&row| row_slice(row).iter().any(|&b| b != 0))?;
    let mut tile = Arc::new([0u8; RECORDING_TILE_EDGE * RECORDING_TILE_EDGE * 4]);
    let dst = Arc::get_mut(&mut tile).expect("fresh Arc is unique");
    for row in first_non_empty..copy_h {
        let offset = row * RECORDING_TILE_EDGE * 4;
        dst[offset..offset + copy_w].copy_from_slice(row_slice(row));
    }
    Some(tile)
}

/// Composites sparse 128×128 premultiplied RGBA8 tiles onto a top-down BGRA8888 target buffer.
pub fn composite_tiles_onto_bgra(dst_bgra: &mut [u8], area: CaptureRect, tiles: &TileSnapshot) {
    let (cols, rows) = tiles.grid_dims();
    if tiles.tiles.len() != cols * rows {
        return;
    }
    let dx = i64::from(tiles.workspace.x) - i64::from(area.x);
    let dy = i64::from(tiles.workspace.y) - i64::from(area.y);
    for (idx, maybe_tile) in tiles.tiles.iter().enumerate() {
        let Some(tile) = maybe_tile else {
            continue;
        };
        let tx = ((idx % cols) * RECORDING_TILE_EDGE) as i64;
        let ty = ((idx / cols) * RECORDING_TILE_EDGE) as i64;
        let left = tx.max(-dx);
        let top = ty.max(-dy);
        let right = (tx + RECORDING_TILE_EDGE as i64)
            .min(i64::from(tiles.workspace.width))
            .min(i64::from(area.width) - dx);
        let bottom = (ty + RECORDING_TILE_EDGE as i64)
            .min(i64::from(tiles.workspace.height))
            .min(i64::from(area.height) - dy);
        if left >= right || top >= bottom {
            continue;
        }
        let row_bytes = (right - left) as usize * 4;
        for row in top..bottom {
            let src_off = ((row - ty) as usize * RECORDING_TILE_EDGE + (left - tx) as usize) * 4;
            let dst_off = ((row + dy) * i64::from(area.width) + left + dx) as usize * 4;
            blend_premul_rgba_over_bgra(
                &mut dst_bgra[dst_off..dst_off + row_bytes],
                &tile[src_off..src_off + row_bytes],
            );
        }
    }
}

/// Composites an immutable [`HudSnapshot`] (sparse tiles or canvas below pill and panel)
/// onto a top-down BGRA8888 video frame clipped to `area` (supporting negative monitor origins).
pub fn composite_hud_onto_bgra(dst_bgra: &mut [u8], area: CaptureRect, hud: &HudSnapshot) {
    let Some(required_dst) = (area.width as usize)
        .checked_mul(area.height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return;
    };
    if dst_bgra.len() < required_dst {
        return;
    }
    if let Some(tile_grid) = &hud.tiles
        && tile_grid.workspace == hud.workspace
        && hud.canvas.is_none()
    {
        composite_tiles_onto_bgra(dst_bgra, area, tile_grid);
    }
    for (bounds, surface) in [&hud.canvas, &hud.pill, &hud.panel].into_iter().flatten() {
        let dx = i64::from(bounds.x) - i64::from(area.x);
        let dy = i64::from(bounds.y) - i64::from(area.y);
        let left = dx.max(0);
        let right = (dx + i64::from(surface.width)).min(i64::from(area.width));
        if right <= left {
            continue;
        }
        let bottom = (dy + i64::from(surface.height)).min(i64::from(area.height));
        let row_bytes = (right - left) as usize * 4;
        for y in dy.max(0)..bottom {
            let src_off = ((y - dy) * i64::from(surface.width) + left - dx) as usize * 4;
            let dst_off = (y * i64::from(area.width) + left) as usize * 4;
            if dst_off.saturating_add(row_bytes) > dst_bgra.len()
                || src_off.saturating_add(row_bytes) > surface.pixels.len()
            {
                continue;
            }
            blend_premul_rgba_over_bgra(
                &mut dst_bgra[dst_off..dst_off + row_bytes],
                &surface.pixels[src_off..src_off + row_bytes],
            );
        }
    }
}

fn blend_premul_rgba_over_bgra(dst_bgra: &mut [u8], src_rgba: &[u8]) {
    for (out, &[r, g, b, a]) in dst_bgra
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src_rgba.as_chunks::<4>().0)
    {
        if a == 0 {
            continue;
        }
        let inv = u16::from(255 - a);
        out[0] = b.saturating_add(((u16::from(out[0]) * inv + 127) / 255) as u8);
        out[1] = g.saturating_add(((u16::from(out[1]) * inv + 127) / 255) as u8);
        out[2] = r.saturating_add(((u16::from(out[2]) * inv + 127) / 255) as u8);
        out[3] = 255;
    }
}

// ============================================================================
// RecordingVoiceGuard (Pre-Frame Voice Caption Suppression Handshake)
// ============================================================================

/// Callback sent to a registered HUD display asking it to commit a voice-caption-free
/// pill surface before the first recorded video frame without hiding Stop.
pub struct SuppressVoiceRequest {
    ack: mpsc::SyncSender<Result<(), String>>,
}

impl SuppressVoiceRequest {
    /// Acknowledges that voice transcript captions have been cleared from the HUD surface.
    pub fn acknowledge(self) {
        let _ = self.ack.send(Ok(()));
    }

    /// Rejects suppression with an error message (fails recording startup closed).
    pub fn reject(self, reason: impl Into<String>) {
        let _ = self.ack.send(Err(reason.into()));
    }
}

/// Registry coordinating [`RecordingVoiceGuard`] across all live HUD displays.
pub struct VoiceGuardRegistry {
    displays: Mutex<Vec<Weak<mpsc::Sender<SuppressVoiceRequest>>>>,
    active_recordings: AtomicUsize,
}

impl Default for VoiceGuardRegistry {
    fn default() -> Self {
        Self {
            displays: Mutex::new(Vec::new()),
            active_recordings: AtomicUsize::new(0),
        }
    }
}

impl VoiceGuardRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: std::sync::LazyLock<Arc<VoiceGuardRegistry>> =
            std::sync::LazyLock::new(VoiceGuardRegistry::new);
        &GLOBAL
    }

    /// Registers a HUD display channel that will receive [`SuppressVoiceRequest`] whenever
    /// recording starts. Dropped display senders are pruned automatically.
    pub fn register_display(&self, sender: Weak<mpsc::Sender<SuppressVoiceRequest>>) {
        let mut guard = self.displays.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(sender);
    }

    /// Returns `true` whenever at least one [`RecordingVoiceGuard`] is currently held.
    pub fn is_voice_suppressed(&self) -> bool {
        self.active_recordings.load(Ordering::Acquire) > 0
    }
}

/// RAII guard suppressing HUD voice transcript captions for the entire recording lifetime
/// (including HUDs launched mid-recording) while keeping the Stop control interactive.
#[must_use]
pub struct RecordingVoiceGuard {
    registry: Arc<VoiceGuardRegistry>,
}

impl RecordingVoiceGuard {
    /// Acquires suppression on the global [`VoiceGuardRegistry`] with the default 250 ms ack timeout.
    pub fn acquire() -> Result<Self, RecordingError> {
        Self::acquire_in(
            Arc::clone(VoiceGuardRegistry::global()),
            DEFAULT_VOICE_GUARD_ACK_TIMEOUT,
        )
    }

    /// Acquires suppression on a specific [`VoiceGuardRegistry`] with a custom timeout.
    pub fn acquire_in(
        registry: Arc<VoiceGuardRegistry>,
        timeout: Duration,
    ) -> Result<Self, RecordingError> {
        registry.active_recordings.fetch_add(1, Ordering::AcqRel);
        let guard = Self {
            registry: Arc::clone(&registry),
        };
        let displays = {
            let mut list = registry.displays.lock().unwrap_or_else(|e| e.into_inner());
            list.retain(|w| w.strong_count() > 0);
            list.clone()
        };
        for weak in displays {
            let Some(tx) = weak.upgrade() else {
                continue;
            };
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            let refused = |detail: &str| {
                RecordingError::new(
                    RecordingErrorCode::CleanUnsupported,
                    format!("Voice transcript suppression was not acknowledged: {detail}"),
                )
            };
            tx.send(SuppressVoiceRequest { ack: ack_tx })
                .map_err(|_| refused("HUD display channel disconnected"))?;
            match ack_rx.recv_timeout(timeout) {
                Ok(Ok(())) => {}
                Ok(Err(reason)) => return Err(refused(&reason)),
                Err(_) => return Err(refused("acknowledgement timed out")),
            }
        }
        Ok(guard)
    }

    /// Returns `true` if voice captions are suppressed in the backing registry.
    pub fn is_suppressed(&self) -> bool {
        self.registry.is_voice_suppressed()
    }
}

impl Drop for RecordingVoiceGuard {
    fn drop(&mut self) {
        self.registry
            .active_recordings
            .fetch_sub(1, Ordering::Release);
    }
}

// ============================================================================
// Pure-Rust Windows Media Foundation Mp4Recorder (H.264 + Lazy AAC + Mux)
// ============================================================================

/// Configuration for direct [`Mp4Recorder`] construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp4RecorderConfig {
    pub area: CaptureRect,
    pub fps: u32,
    pub prefer_hardware: bool,
    pub bitrate_bps: Option<u32>,
}

impl Mp4RecorderConfig {
    /// Normalizes dimensions to even positive integers (required by H.264 YUV 4:2:0).
    pub fn even_area(&self) -> Result<CaptureRect, RecordingError> {
        let width = self.area.width & !1;
        let height = self.area.height & !1;
        if width == 0 || height == 0 {
            return Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Invalid even video dimensions for H.264 encoding",
            ));
        }
        Ok(CaptureRect {
            width,
            height,
            ..self.area
        })
    }

    pub fn effective_fps(&self) -> u32 {
        self.fps.clamp(1, 120)
    }

    pub fn effective_bitrate(&self, width: u32, height: u32) -> u32 {
        self.bitrate_bps.unwrap_or_else(|| {
            width
                .saturating_mul(height)
                .saturating_mul(3)
                .clamp(2_000_000, 24_000_000)
        })
    }
}

/// Statistics returned by [`Mp4Recorder::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp4RecorderOutcome {
    pub file: PathBuf,
    pub encoder: String,
    pub acceleration: String,
    pub has_audio: bool,
    pub frames_written: u64,
    pub protected_black_keyframes: u64,
    pub audio_samples_written: u64,
    pub protected_silence_samples: u64,
}

/// Converts a 48 kHz audio sample index into Media Foundation 100 ns units.
pub const fn audio_sample_to_mf_time(sample_index: u64) -> i64 {
    ((sample_index as u128 * MF_TICKS_PER_SECOND as u128) / RECORDING_AUDIO_RATE_HZ as u128) as i64
}

/// Pure-Rust Windows Media Foundation H.264 + lazy AAC MP4 encoder/muxer.
///
/// Guarantees privacy during `ProtectedPaused`:
/// - Never encodes caller pixels or HUD while `ProtectedPaused`; substitutes pure black
///   BGRA (`[0, 0, 0, 255]`), stamps `MFSampleExtension_CleanPoint = 1` +
///   `MFSampleExtension_Discontinuity = 1`, and triggers `CODECAPI_AVEncVideoForceKeyFrame`.
/// - Never encodes caller PCM while `ProtectedPaused`; substitutes volatile-zeroed PCM16 silence.
pub struct Mp4Recorder {
    #[cfg(windows)]
    inner: win_mf::NativeMp4Recorder,
    #[cfg(not(windows))]
    _unsupported: (),
}

impl Mp4Recorder {
    /// Probes whether Windows Media Foundation (`mfplat.dll` + `mfreadwrite.dll`) is available.
    pub fn probe_media_foundation() -> Result<String, RecordingError> {
        #[cfg(windows)]
        {
            win_mf::probe_dlls()?;
            Ok("Media Foundation H.264".into())
        }
        #[cfg(not(windows))]
        {
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation requires Windows",
            ))
        }
    }

    /// Opens a fresh H.264 `IMFSinkWriter` at `output_path` (which must not yet exist).
    pub fn open(output_path: PathBuf, config: Mp4RecorderConfig) -> Result<Self, RecordingError> {
        #[cfg(windows)]
        {
            let inner = win_mf::NativeMp4Recorder::open(output_path, config)?;
            Ok(Self { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = (output_path, config);
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation requires Windows",
            ))
        }
    }

    /// Returns whether the active H.264 encoder MFT is hardware-accelerated or software fallback.
    pub fn acceleration(&self) -> &str {
        #[cfg(windows)]
        {
            self.inner.acceleration()
        }
        #[cfg(not(windows))]
        {
            "unavailable"
        }
    }

    /// Returns `true` while `ProtectedPaused` privacy masking is active.
    pub fn is_protected_paused(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.is_protected_paused()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Transitions into or out of `ProtectedPaused`.
    ///
    /// Both entering and leaving `ProtectedPaused` arm a forced H.264 `CleanPoint` IDR keyframe
    /// so scrubbing never blends protected and unprotected GOP references.
    pub fn set_protected_paused(&mut self, paused: bool) {
        #[cfg(windows)]
        {
            self.inner.set_protected_paused(paused);
        }
        #[cfg(not(windows))]
        {
            let _ = paused;
        }
    }

    /// Writes one top-down BGRA8888 video frame (`even_width * even_height * 4` bytes).
    ///
    /// When `ProtectedPaused` is active, `bgra` and `hud` are ignored completely and a
    /// pure-black `CleanPoint` keyframe is written instead.
    pub fn write_video_frame(
        &mut self,
        bgra: &[u8],
        pts_100ns: i64,
        duration_100ns: i64,
        hud: Option<&HudSnapshot>,
    ) -> Result<(), RecordingError> {
        #[cfg(windows)]
        {
            self.inner
                .write_video_frame(bgra, pts_100ns, duration_100ns, hud)
        }
        #[cfg(not(windows))]
        {
            let _ = (bgra, pts_100ns, duration_100ns, hud);
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation requires Windows",
            ))
        }
    }

    /// Writes one 48 kHz mono PCM16 chunk to the lazy AAC sidecar track.
    ///
    /// When `ProtectedPaused` is active, `pcm` is ignored completely and pure-zero silence
    /// of identical length is written (once the audio track has started).
    pub fn write_audio_pcm(
        &mut self,
        start_sample_48k: u64,
        pcm: &[i16],
    ) -> Result<(), RecordingError> {
        #[cfg(windows)]
        {
            self.inner.write_audio_pcm(start_sample_48k, pcm)
        }
        #[cfg(not(windows))]
        {
            let _ = (start_sample_48k, pcm);
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation requires Windows",
            ))
        }
    }

    /// Finalizes the H.264 stream and performs zero-reencode `IMFSourceReader` passthrough
    /// muxing if an AAC audio track was created. Preserves the finished video if muxing fails.
    pub fn finish(self) -> Result<Mp4RecorderOutcome, RecordingError> {
        #[cfg(windows)]
        {
            self.inner.finish()
        }
        #[cfg(not(windows))]
        {
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation requires Windows",
            ))
        }
    }
}

/// Summary produced by [`inspect_mp4_tracks`] using native Media Foundation decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoFrameInfo {
    pub pts_100ns: i64,
    pub clean_point: bool,
    pub max_luma_channel: u8,
    pub mean_luma_channel: u8,
}

/// Decoded audio summary from [`inspect_mp4_tracks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAudioChunkInfo {
    pub pts_100ns: i64,
    pub sample_count: usize,
    pub peak_abs: i16,
}

/// Full Media Foundation decode inspection report for a generated MP4 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp4Inspection {
    pub has_video: bool,
    pub has_audio: bool,
    pub video_frames: Vec<DecodedVideoFrameInfo>,
    pub audio_chunks: Vec<DecodedAudioChunkInfo>,
}

/// Inspects an `.mp4` file by decoding its H.264 video frames to RGB32 and AAC audio
/// frames to 48 kHz mono PCM16 using native Windows Media Foundation `IMFSourceReader`.
pub fn inspect_mp4_tracks(path: &Path) -> Result<Mp4Inspection, RecordingError> {
    #[cfg(windows)]
    {
        win_mf::inspect_mp4(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Err(RecordingError::new(
            RecordingErrorCode::Unavailable,
            "MP4 Media Foundation inspection requires Windows",
        ))
    }
}

// ============================================================================
// Windows Media Foundation COM/DLL Backend Implementation
// ============================================================================

#[cfg(windows)]
mod win_mf {
    use std::ffi::{CStr, c_void};
    use std::fs;
    use std::io;
    use std::marker::PhantomData;
    use std::mem::{size_of, size_of_val};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::ptr::null_mut;
    use std::sync::atomic::Ordering;

    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleDC,
        CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, HBITMAP, HDC,
        HGDIOBJ, ReleaseDC, SRCCOPY, SelectObject,
    };
    use windows::Win32::System::Com::{
        COINIT_MULTITHREADED, CoIncrementMTAUsage, CoInitializeEx, CoUninitialize,
    };
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    use windows::Win32::System::Variant::VARIANT;
    use windows::core::{GUID, IUnknown_Vtbl, PCSTR, PCWSTR, w};

    use super::{
        DecodedAudioChunkInfo, DecodedVideoFrameInfo, HudSnapshot, Mp4Inspection,
        Mp4RecorderConfig, Mp4RecorderOutcome, NEXT_TEMP_SEQ, RECORDING_AUDIO_RATE_HZ,
        RecordingError, RecordingErrorCode as Code, audio_sample_to_mf_time,
        composite_hud_onto_bgra,
    };
    use crate::capture::CaptureRect;
    use crate::frame_gate::volatile_zeroize_slice;

    type Raw = *mut c_void;
    type Out = *mut Raw;
    type Key = *const GUID;
    type Action = unsafe extern "system" fn(Raw) -> i32;
    type Get = unsafe extern "system" fn(Raw, Out) -> i32;

    // SDK-verified Media Foundation GUIDs (Windows 11 SDK 10.0.26100.0).
    const MF_VERSION: u32 = 0x0002_0070;
    const MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS: u128 = 0xa634a91c_822b_41b9_a494_4de4643612b0;
    const MF_MT_MAJOR_TYPE: u128 = 0x48eba18e_f8c9_4687_bf11_0a74c9f96a8f;
    const MF_MT_SUBTYPE: u128 = 0xf7e34c9a_42e8_4714_b74b_cb29d72c35e5;
    const MF_MT_FRAME_SIZE: u128 = 0x1652c33d_d6b2_4012_b834_72030849a37d;
    const MF_MT_FRAME_RATE: u128 = 0xc459a2e8_3d2c_4e44_b132_fee5156c7bb0;
    const MF_MT_PIXEL_ASPECT_RATIO: u128 = 0xc6376a1e_8d0a_4027_be45_6d9a0ad39bb6;
    const MF_MT_INTERLACE_MODE: u128 = 0xe2724bb8_e676_4806_b4b2_a8d6efb44ccd;
    const MF_MT_AVG_BITRATE: u128 = 0x20332624_fb0d_4d9e_bd0d_cbf6786c102e;
    const MF_MT_DEFAULT_STRIDE: u128 = 0x644b4e48_1e02_4516_b0eb_c01ca9d49ac6;
    const MF_MT_AUDIO_NUM_CHANNELS: u128 = 0x37e48bf5_645e_4c5b_89de_ada9e29b696a;
    const MF_MT_AUDIO_SAMPLES_PER_SECOND: u128 = 0x5faeeae7_0290_4c31_9e8a_c534f68d9dba;
    const MF_MT_AUDIO_BITS_PER_SAMPLE: u128 = 0xf2deb57f_40fa_4764_aa33_ed4f2d1ff669;
    const MF_MT_AUDIO_AVG_BYTES_PER_SECOND: u128 = 0x1aab75c8_cfef_451c_ab95_ac034b8e1731;
    const MF_MT_AUDIO_BLOCK_ALIGNMENT: u128 = 0x322de230_9eeb_43bd_ab7a_ff412251541d;

    /// `MFSampleExtension_CleanPoint` (`mfapi.h`: `{9cdf01d8-a0f0-43ba-b077-eaa06cbd728a}`).
    const MF_SAMPLE_EXTENSION_CLEAN_POINT: u128 = 0x9cdf01d8_a0f0_43ba_b077_eaa06cbd728a;
    /// `MFSampleExtension_Discontinuity` (`mfapi.h`: `{9cdf01d9-a0f0-43ba-b077-eaa06cbd728a}`).
    const MF_SAMPLE_EXTENSION_DISCONTINUITY: u128 = 0x9cdf01d9_a0f0_43ba_b077_eaa06cbd728a;
    /// `IID_IMFSinkWriterEx` (`mfreadwrite.h`).
    const IID_IMF_SINK_WRITER_EX: u128 = 0x588d72ab_5bc1_496a_8714_b70617141b25;
    /// `MFT_CATEGORY_VIDEO_ENCODER`.
    const MFT_CATEGORY_VIDEO_ENCODER: u128 = 0xf79eac7d_e545_4387_bdee_d647d7bde42a;
    /// `MFT_ENUM_HARDWARE_URL_Attribute`.
    const MFT_ENUM_HARDWARE_URL_ATTRIBUTE: u128 = 0x2fb866ac_b078_4942_ab6c_003d05cda674;
    /// `IID_ICodecAPI` (`strmif.h`: `{901db4c7-31ce-41a2-85dc-8fa0bf41b8da}`).
    const IID_ICODEC_API: u128 = 0x901db4c7_31ce_41a2_85dc_8fa0bf41b8da;
    /// `CODECAPI_AVEncVideoForceKeyFrame` (`codecapi.h`: `{398c1b98-8353-475a-9ef2-8f265d260345}`).
    const CODECAPI_AVENC_VIDEO_FORCE_KEY_FRAME: u128 = 0x398c1b98_8353_475a_9ef2_8f265d260345;
    /// `MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING` (`mfreadwrite.h`: `{fb394f3d-ccf1-42ee-bbb3-f9b845d5681d}`).
    const MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING: u128 = 0xfb394f3d_ccf1_42ee_bbb3_f9b845d5681d;

    const MF_SOURCE_READER_FIRST_VIDEO_STREAM: u32 = 0xFFFF_FFFC;
    const MF_SOURCE_READER_FIRST_AUDIO_STREAM: u32 = 0xFFFF_FFFD;
    const MF_SOURCE_READERF_ERROR: u32 = 0x0000_0001;
    const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;
    const MF_E_ATTRIBUTENOTFOUND: u32 = 0xC00D_36E6;

    fn mf_error(operation: &'static str, hr: i32) -> RecordingError {
        let code = match hr as u32 {
            0x8007_0005 | 0x887A_002B | 0x887A_0026 | 0x887A_0028 => Code::PermissionDenied,
            0x8007_0070 | 0x8003_0070 => Code::DiskFull,
            _ => Code::EncoderFailed,
        };
        RecordingError::new(
            code,
            format!("{operation} failed (HRESULT {:#010x})", hr as u32),
        )
    }

    fn check(hr: i32, operation: &'static str) -> Result<(), RecordingError> {
        if hr < 0 {
            Err(mf_error(operation, hr))
        } else {
            Ok(())
        }
    }

    fn wide_path(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain([0]).collect()
    }

    /// Thread-scoped MTA initializer pinning process-wide MTA usage once.
    pub(super) struct ComScope(bool, PhantomData<*mut ()>);

    impl ComScope {
        pub(super) fn enter() -> Result<Self, RecordingError> {
            static MTA_PIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let _ = MTA_PIN.get_or_init(|| {
                // SAFETY: Keeps process-wide MTA active across short-lived recorder/test threads.
                unsafe { CoIncrementMTAUsage() }
                    .map(|cookie| cookie.0 as usize)
                    .unwrap_or(0)
            });
            // SAFETY: Balanced with `CoUninitialize` in `Drop` when `CoInitializeEx` succeeded.
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            // `RPC_E_CHANGED_MODE` (0x80010106) means this thread already runs STA; MF works in both.
            if hr.is_ok() {
                Ok(Self(true, PhantomData))
            } else if hr.0 as u32 == 0x8001_0106 {
                Ok(Self(false, PhantomData))
            } else {
                Err(RecordingError::new(
                    Code::Unavailable,
                    format!("CoInitializeEx failed: {hr}"),
                ))
            }
        }
    }

    impl Drop for ComScope {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: Matches successful `CoInitializeEx` on this exact thread.
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    /// Safe `System32`-pinned Win32 DLL wrapper (`LOAD_LIBRARY_SEARCH_SYSTEM32`).
    struct SystemLibrary(HMODULE);

    impl SystemLibrary {
        fn load(name: PCWSTR) -> Result<Self, RecordingError> {
            // SAFETY: Loads system DLL exclusively from System32.
            let handle = unsafe { LoadLibraryExW(name, None, LOAD_LIBRARY_SEARCH_SYSTEM32) }
                .map_err(|e| {
                    RecordingError::new(Code::Unavailable, format!("LoadLibraryExW: {e}"))
                })?;
            Ok(Self(handle))
        }

        unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Result<T, RecordingError> {
            let addr = unsafe { GetProcAddress(self.0, PCSTR(name.as_ptr().cast())) }.ok_or_else(
                || {
                    RecordingError::new(
                        Code::Unavailable,
                        format!("Missing Media Foundation export {}", name.to_string_lossy()),
                    )
                },
            )?;
            Ok(unsafe { std::mem::transmute_copy(&addr) })
        }
    }

    impl Drop for SystemLibrary {
        fn drop(&mut self) {
            // SAFETY: `self.0` was opened via `LoadLibraryExW`.
            unsafe {
                let _ = FreeLibrary(self.0);
            }
        }
    }

    pub(super) fn probe_dlls() -> Result<(), RecordingError> {
        let _plat = SystemLibrary::load(w!("mfplat.dll"))?;
        let _rw = SystemLibrary::load(w!("mfreadwrite.dll"))?;
        Ok(())
    }

    /// Owned COM interface pointer backed by an SDK-verified vtable prefix `V`.
    struct Com<V>(Raw, PhantomData<V>);

    impl<V> Com<V> {
        unsafe fn from_raw(ptr: Raw) -> Self {
            Self(ptr, PhantomData)
        }

        fn new(name: &'static str, init: impl FnOnce(Out) -> i32) -> Result<Self, RecordingError> {
            let mut ptr = null_mut();
            check(init(&mut ptr), name)?;
            if ptr.is_null() {
                return Err(RecordingError::new(
                    Code::Unavailable,
                    format!("{name} returned null COM interface"),
                ));
            }
            Ok(Self(ptr, PhantomData))
        }

        fn vtbl(&self) -> &V {
            // SAFETY: `self.0` is a valid non-null COM object whose first word points to `V`.
            unsafe { &**self.0.cast::<*const V>() }
        }

        fn query<T>(&self, iid: GUID) -> Result<Com<T>, RecordingError> {
            let unknown = unsafe { &**self.0.cast::<*const IUnknown_Vtbl>() };
            Com::new("QueryInterface", |out| unsafe {
                (unknown.QueryInterface)(self.0, &iid, out).0
            })
        }
    }

    impl<V> Drop for Com<V> {
        fn drop(&mut self) {
            // SAFETY: Owns exactly one COM reference count.
            unsafe {
                let unknown = &**self.0.cast::<*const IUnknown_Vtbl>();
                (unknown.Release)(self.0);
            }
        }
    }

    // Verified against Windows SDK 10.0.26100.0 `mfobjects.h`, `mfreadwrite.h`, `mftransform.h`, `strmif.h`.
    #[repr(C)]
    struct AttributesVtbl {
        base: IUnknown_Vtbl,
        get_item_to_compare: [usize; 4],
        get_u32: unsafe extern "system" fn(Raw, Key, *mut u32) -> i32,
        get_u64: unsafe extern "system" fn(Raw, Key, *mut u64) -> i32,
        get_double: usize,
        get_guid: unsafe extern "system" fn(Raw, Key, *mut GUID) -> i32,
        string_length: unsafe extern "system" fn(Raw, Key, *mut u32) -> i32,
        get_string_to_delete_all: [usize; 9],
        set_u32: unsafe extern "system" fn(Raw, Key, u32) -> i32,
        set_u64: unsafe extern "system" fn(Raw, Key, u64) -> i32,
        set_double: usize,
        set_guid: unsafe extern "system" fn(Raw, Key, Key) -> i32,
        remaining: [usize; 8],
    }

    #[repr(C)]
    struct SampleVtbl {
        attributes: AttributesVtbl,
        get_flags: usize,
        set_flags: usize,
        get_time: unsafe extern "system" fn(Raw, *mut i64) -> i32,
        set_time: unsafe extern "system" fn(Raw, i64) -> i32,
        get_duration: unsafe extern "system" fn(Raw, *mut i64) -> i32,
        set_duration: unsafe extern "system" fn(Raw, i64) -> i32,
        get_buffer_count: usize,
        get_buffer_by_index: usize,
        convert_to_contiguous_buffer: unsafe extern "system" fn(Raw, Out) -> i32,
        add_buffer: unsafe extern "system" fn(Raw, Raw) -> i32,
    }

    #[repr(C)]
    struct BufferVtbl {
        base: IUnknown_Vtbl,
        lock: unsafe extern "system" fn(Raw, *mut *mut u8, *mut u32, *mut u32) -> i32,
        unlock: Action,
        get_current_length: unsafe extern "system" fn(Raw, *mut u32) -> i32,
        set_current_length: unsafe extern "system" fn(Raw, u32) -> i32,
    }

    #[repr(C)]
    struct SinkWriterVtbl {
        base: IUnknown_Vtbl,
        add_stream: unsafe extern "system" fn(Raw, Raw, *mut u32) -> i32,
        set_input_media_type: unsafe extern "system" fn(Raw, u32, Raw, Raw) -> i32,
        begin_writing: Action,
        write_sample: unsafe extern "system" fn(Raw, u32, Raw) -> i32,
        tick_to_flush: [usize; 4],
        finalize: Action,
        service_and_stats: [usize; 2],
    }

    #[repr(C)]
    struct SinkWriterExVtbl {
        base: SinkWriterVtbl,
        get_transform_for_stream: unsafe extern "system" fn(Raw, u32, u32, *mut GUID, Out) -> i32,
    }

    #[repr(C)]
    struct TransformVtbl {
        base: IUnknown_Vtbl,
        stream_info: [usize; 5],
        get_attributes: Get,
    }

    #[repr(C)]
    struct CodecApiVtbl {
        base: IUnknown_Vtbl,
        query_methods: [usize; 6],
        set_value: unsafe extern "system" fn(Raw, Key, *const VARIANT) -> i32,
    }

    #[repr(C)]
    struct SourceReaderVtbl {
        base: IUnknown_Vtbl,
        get_stream_selection: usize,
        set_stream_selection: unsafe extern "system" fn(Raw, u32, i32) -> i32,
        get_native_media_type: usize,
        get_current_media_type: unsafe extern "system" fn(Raw, u32, Out) -> i32,
        set_current_media_type: unsafe extern "system" fn(Raw, u32, *mut u32, Raw) -> i32,
        set_current_position: usize,
        read_sample:
            unsafe extern "system" fn(Raw, u32, u32, *mut u32, *mut u32, *mut i64, Out) -> i32,
    }

    struct MfRuntime {
        // Drop order after `Drop::drop` (`MFShutdown`):
        // 1. `_rw` (`FreeLibrary(mfreadwrite.dll)`)
        // 2. `_plat` (`FreeLibrary(mfplat.dll)`)
        // 3. `_com` (`CoUninitialize()`)
        // Exact LIFO reverse of `MfRuntime::start`.
        _rw: SystemLibrary,
        _plat: SystemLibrary,
        _com: ComScope,
        shutdown: unsafe extern "system" fn() -> i32,
        create_media_type: unsafe extern "system" fn(Out) -> i32,
        create_attributes: unsafe extern "system" fn(Out, u32) -> i32,
        create_memory_buffer: unsafe extern "system" fn(u32, Out) -> i32,
        create_sample: unsafe extern "system" fn(Out) -> i32,
        create_sink_writer: unsafe extern "system" fn(*const u16, Raw, Raw, Out) -> i32,
        create_source_reader: unsafe extern "system" fn(*const u16, Raw, Out) -> i32,
    }

    impl MfRuntime {
        fn start() -> Result<Self, RecordingError> {
            let com = ComScope::enter()?;
            let plat = SystemLibrary::load(w!("mfplat.dll"))?;
            let rw = SystemLibrary::load(w!("mfreadwrite.dll"))?;
            // SAFETY: Export signatures match Windows SDK `mfapi.h` and `mfreadwrite.h`.
            unsafe {
                let startup: unsafe extern "system" fn(u32, u32) -> i32 =
                    plat.symbol(c"MFStartup")?;
                let shutdown = plat.symbol(c"MFShutdown")?;
                let create_media_type = plat.symbol(c"MFCreateMediaType")?;
                let create_attributes = plat.symbol(c"MFCreateAttributes")?;
                let create_memory_buffer = plat.symbol(c"MFCreateMemoryBuffer")?;
                let create_sample = plat.symbol(c"MFCreateSample")?;
                let create_sink_writer = rw.symbol(c"MFCreateSinkWriterFromURL")?;
                let create_source_reader = rw.symbol(c"MFCreateSourceReaderFromURL")?;
                check(startup(MF_VERSION, 0), "MFStartup")?;
                Ok(Self {
                    _rw: rw,
                    _plat: plat,
                    _com: com,
                    shutdown,
                    create_media_type,
                    create_attributes,
                    create_memory_buffer,
                    create_sample,
                    create_sink_writer,
                    create_source_reader,
                })
            }
        }

        fn sink_writer(
            &self,
            path: &Path,
            hardware: bool,
        ) -> Result<Com<SinkWriterVtbl>, RecordingError> {
            let attrs = Com::<AttributesVtbl>::new("MFCreateAttributes", |out| unsafe {
                (self.create_attributes)(out, 1)
            })?;
            attrs.set_u32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, u32::from(hardware))?;
            let wide = wide_path(path);
            Com::new("MFCreateSinkWriterFromURL", |out| unsafe {
                (self.create_sink_writer)(wide.as_ptr(), null_mut(), attrs.0, out)
            })
        }

        fn source_reader(&self, path: &Path) -> Result<Com<SourceReaderVtbl>, RecordingError> {
            let wide = wide_path(path);
            Com::new("MFCreateSourceReaderFromURL", |out| unsafe {
                (self.create_source_reader)(wide.as_ptr(), null_mut(), out)
            })
        }

        fn source_reader_with_video_processing(
            &self,
            path: &Path,
        ) -> Result<Com<SourceReaderVtbl>, RecordingError> {
            let attrs = Com::<AttributesVtbl>::new("MFCreateAttributes", |out| unsafe {
                (self.create_attributes)(out, 1)
            })?;
            attrs.set_u32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)?;
            let wide = wide_path(path);
            Com::new(
                "MFCreateSourceReaderFromURL(video_processing)",
                |out| unsafe { (self.create_source_reader)(wide.as_ptr(), attrs.0, out) },
            )
        }

        fn media_type(
            &self,
            major: u32,
            subtype: u32,
        ) -> Result<Com<AttributesVtbl>, RecordingError> {
            let mt = Com::<AttributesVtbl>::new("MFCreateMediaType", |out| unsafe {
                (self.create_media_type)(out)
            })?;
            for (key, fourcc) in [(MF_MT_MAJOR_TYPE, major), (MF_MT_SUBTYPE, subtype)] {
                let value =
                    GUID::from_u128((u128::from(fourcc) << 96) | 0x0000_0010_8000_00aa_0038_9b71);
                check(
                    unsafe { (mt.vtbl().set_guid)(mt.0, &GUID::from_u128(key), &value) },
                    "IMFMediaType::SetGUID",
                )?;
            }
            Ok(mt)
        }

        fn video_type(
            &self,
            width: u32,
            height: u32,
            fps: u32,
            bitrate: u32,
            compressed_h264: bool,
        ) -> Result<Com<AttributesVtbl>, RecordingError> {
            // MFMediaType_Video ('vids') / MFVideoFormat_H264 ('H264') or MFVideoFormat_RGB32 (22).
            let mt =
                self.media_type(0x7364_6976, if compressed_h264 { 0x3436_3248 } else { 22 })?;
            mt.set_ratio(MF_MT_FRAME_SIZE, width, height)?;
            mt.set_ratio(MF_MT_FRAME_RATE, fps, 1)?;
            mt.set_ratio(MF_MT_PIXEL_ASPECT_RATIO, 1, 1)?;
            mt.set_u32(MF_MT_INTERLACE_MODE, 2)?; // progressive
            if compressed_h264 {
                mt.set_u32(MF_MT_AVG_BITRATE, bitrate)?;
            } else {
                // Positive stride denotes top-down BGRA32.
                mt.set_u32(MF_MT_DEFAULT_STRIDE, width * 4)?;
            }
            Ok(mt)
        }

        fn audio_type(&self, compressed_aac: bool) -> Result<Com<AttributesVtbl>, RecordingError> {
            // MFMediaType_Audio ('auds') / MFAudioFormat_AAC (0x1610) or MFAudioFormat_PCM (1).
            let mt = self.media_type(0x7364_7561, if compressed_aac { 0x1610 } else { 1 })?;
            mt.set_u32(MF_MT_AUDIO_NUM_CHANNELS, 1)?; // mono
            mt.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, RECORDING_AUDIO_RATE_HZ)?;
            mt.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16)?;
            mt.set_u32(
                MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
                if compressed_aac {
                    12_000
                } else {
                    RECORDING_AUDIO_RATE_HZ * 2
                },
            )?;
            if !compressed_aac {
                mt.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, 2)?;
            }
            Ok(mt)
        }

        fn build_sample(
            &self,
            bytes: &[u8],
            pts_100ns: i64,
            duration_100ns: i64,
            hud: Option<(CaptureRect, &HudSnapshot)>,
            clean_point: bool,
            discontinuity: bool,
        ) -> Result<Com<SampleVtbl>, RecordingError> {
            if let Some((area, _)) = hud {
                let expected = (area.width as usize)
                    .checked_mul(area.height as usize)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| {
                        RecordingError::new(
                            Code::EncoderFailed,
                            "HUD composite capture area dimensions overflowed",
                        )
                    })?;
                if bytes.len() < expected {
                    return Err(RecordingError::new(
                        Code::EncoderFailed,
                        format!(
                            "HUD composite frame buffer too small: need {expected} bytes, got {}",
                            bytes.len()
                        ),
                    ));
                }
            }
            let len = u32::try_from(bytes.len())
                .map_err(|e| RecordingError::new(Code::Unavailable, e.to_string()))?;
            let buffer = Com::<BufferVtbl>::new("MFCreateMemoryBuffer", |out| unsafe {
                (self.create_memory_buffer)(len, out)
            })?;
            let sample = Com::<SampleVtbl>::new("MFCreateSample", |out| unsafe {
                (self.create_sample)(out)
            })?;
            let mut ptr = null_mut();
            let mut max_len = 0u32;
            // SAFETY: Locks freshly created `IMFMediaBuffer` and verifies non-null pointer & capacity.
            unsafe {
                check(
                    (buffer.vtbl().lock)(buffer.0, &mut ptr, &mut max_len, null_mut()),
                    "IMFMediaBuffer::Lock",
                )?;
                if ptr.is_null() || (max_len as usize) < bytes.len() {
                    let _ = (buffer.vtbl().unlock)(buffer.0);
                    return Err(RecordingError::new(
                        Code::EncoderFailed,
                        format!(
                            "IMFMediaBuffer::Lock returned invalid buffer (null={}, max_len={}, need={})",
                            ptr.is_null(),
                            max_len,
                            bytes.len()
                        ),
                    ));
                }
                if !bytes.is_empty() {
                    let dst = std::slice::from_raw_parts_mut(ptr, bytes.len());
                    dst.copy_from_slice(bytes);
                    if let Some((area, hud_snap)) = hud {
                        composite_hud_onto_bgra(dst, area, hud_snap);
                    }
                }
                check((buffer.vtbl().unlock)(buffer.0), "IMFMediaBuffer::Unlock")?;
                check(
                    (buffer.vtbl().set_current_length)(buffer.0, len),
                    "IMFMediaBuffer::SetCurrentLength",
                )?;
                check(
                    (sample.vtbl().add_buffer)(sample.0, buffer.0),
                    "IMFSample::AddBuffer",
                )?;
                check(
                    (sample.vtbl().set_time)(sample.0, pts_100ns),
                    "IMFSample::SetSampleTime",
                )?;
                check(
                    (sample.vtbl().set_duration)(sample.0, duration_100ns),
                    "IMFSample::SetSampleDuration",
                )?;
                if clean_point {
                    check(
                        (sample.vtbl().attributes.set_u32)(
                            sample.0,
                            &GUID::from_u128(MF_SAMPLE_EXTENSION_CLEAN_POINT),
                            1,
                        ),
                        "IMFSample::SetUINT32(CleanPoint)",
                    )?;
                }
                if discontinuity {
                    check(
                        (sample.vtbl().attributes.set_u32)(
                            sample.0,
                            &GUID::from_u128(MF_SAMPLE_EXTENSION_DISCONTINUITY),
                            1,
                        ),
                        "IMFSample::SetUINT32(Discontinuity)",
                    )?;
                }
            }
            Ok(sample)
        }
    }

    impl Drop for MfRuntime {
        fn drop(&mut self) {
            // SAFETY: Paired exclusively with successful `MFStartup` in `MfRuntime::start`.
            unsafe {
                let _ = (self.shutdown)();
            }
        }
    }

    impl Com<AttributesVtbl> {
        fn set_u32(&self, key: u128, val: u32) -> Result<(), RecordingError> {
            check(
                unsafe { (self.vtbl().set_u32)(self.0, &GUID::from_u128(key), val) },
                "IMFAttributes::SetUINT32",
            )
        }

        fn set_ratio(&self, key: u128, hi: u32, lo: u32) -> Result<(), RecordingError> {
            let packed = (u64::from(hi) << 32) | u64::from(lo);
            check(
                unsafe { (self.vtbl().set_u64)(self.0, &GUID::from_u128(key), packed) },
                "IMFAttributes::SetUINT64",
            )
        }
    }

    impl Com<SinkWriterVtbl> {
        fn add_configured_stream(
            &self,
            output: &Com<AttributesVtbl>,
            input: &Com<AttributesVtbl>,
        ) -> Result<u32, RecordingError> {
            let mut stream = 0u32;
            unsafe {
                check(
                    (self.vtbl().add_stream)(self.0, output.0, &mut stream),
                    "IMFSinkWriter::AddStream",
                )?;
                check(
                    (self.vtbl().set_input_media_type)(self.0, stream, input.0, null_mut()),
                    "IMFSinkWriter::SetInputMediaType",
                )?;
            }
            Ok(stream)
        }

        fn begin(&self) -> Result<(), RecordingError> {
            check(
                unsafe { (self.vtbl().begin_writing)(self.0) },
                "IMFSinkWriter::BeginWriting",
            )
        }

        fn write(&self, stream: u32, sample: &Com<SampleVtbl>) -> Result<(), RecordingError> {
            check(
                unsafe { (self.vtbl().write_sample)(self.0, stream, sample.0) },
                "IMFSinkWriter::WriteSample",
            )
        }

        fn finish(self) -> Result<(), RecordingError> {
            check(
                unsafe { (self.vtbl().finalize)(self.0) },
                "IMFSinkWriter::Finalize",
            )
        }

        fn find_video_encoder_transform(
            &self,
            stream: u32,
        ) -> Result<Com<TransformVtbl>, RecordingError> {
            let ex = self.query::<SinkWriterExVtbl>(GUID::from_u128(IID_IMF_SINK_WRITER_EX))?;
            let target_cat = GUID::from_u128(MFT_CATEGORY_VIDEO_ENCODER);
            let mut index = 0u32;
            loop {
                let mut category = GUID::default();
                let transform = Com::<TransformVtbl>::new("GetTransformForStream", |out| unsafe {
                    (ex.vtbl().get_transform_for_stream)(ex.0, stream, index, &mut category, out)
                })?;
                if category == target_cat {
                    return Ok(transform);
                }
                index = index.saturating_add(1);
                if index > 16 {
                    return Err(RecordingError::new(
                        Code::EncoderFailed,
                        "Video encoder MFT not found in IMFSinkWriter transform chain",
                    ));
                }
            }
        }

        fn probe_acceleration(&self, stream: u32) -> &'static str {
            let Ok(transform) = self.find_video_encoder_transform(stream) else {
                return "acceleration unconfirmed";
            };
            let Ok(attrs) =
                Com::<AttributesVtbl>::new("IMFTransform::GetAttributes", |out| unsafe {
                    (transform.vtbl().get_attributes)(transform.0, out)
                })
            else {
                return "acceleration unconfirmed";
            };
            let hw_guid = GUID::from_u128(MFT_ENUM_HARDWARE_URL_ATTRIBUTE);
            let mut len = 0u32;
            let hr = unsafe { (attrs.vtbl().string_length)(attrs.0, &hw_guid, &mut len) };
            if hr as u32 == MF_E_ATTRIBUTENOTFOUND {
                "software fallback"
            } else if hr >= 0 && len > 0 {
                "hardware"
            } else {
                "acceleration unconfirmed"
            }
        }

        /// Requests an immediate H.264 IDR keyframe from the video encoder MFT via `ICodecAPI`.
        fn request_force_keyframe(&self, stream: u32) -> bool {
            let Ok(transform) = self.find_video_encoder_transform(stream) else {
                return false;
            };
            let Ok(codec_api) = transform.query::<CodecApiVtbl>(GUID::from_u128(IID_ICODEC_API))
            else {
                return false;
            };
            let val = VARIANT::from(1u32);
            let key = GUID::from_u128(CODECAPI_AVENC_VIDEO_FORCE_KEY_FRAME);
            // SAFETY: `val` is a valid `VT_UI4` VARIANT owned for the duration of `SetValue`.
            let hr = unsafe { (codec_api.vtbl().set_value)(codec_api.0, &key, &val) };
            hr >= 0
        }
    }

    struct LazyAudioTrack {
        writer: Com<SinkWriterVtbl>,
        stream: u32,
        first_sample_48k: u64,
        sidecar_path: PathBuf,
    }

    impl LazyAudioTrack {
        fn start(
            mf: &MfRuntime,
            sidecar_path: PathBuf,
            first_sample_48k: u64,
        ) -> Result<Self, RecordingError> {
            let writer = mf.sink_writer(&sidecar_path, false)?;
            let out_mt = mf.audio_type(true)?;
            let in_mt = mf.audio_type(false)?;
            let stream = writer.add_configured_stream(&out_mt, &in_mt)?;
            writer.begin()?;
            Ok(Self {
                writer,
                stream,
                first_sample_48k,
                sidecar_path,
            })
        }

        fn write(
            &self,
            mf: &MfRuntime,
            start_sample: u64,
            pcm: &[i16],
        ) -> Result<(), RecordingError> {
            if pcm.is_empty() {
                return Ok(());
            }
            let rel_start = start_sample.saturating_sub(self.first_sample_48k);
            let pts = audio_sample_to_mf_time(rel_start);
            let end = audio_sample_to_mf_time(rel_start.saturating_add(pcm.len() as u64));
            let dur = (end - pts).max(1);
            // SAFETY: `i16` native little-endian bytes match `MFAudioFormat_PCM` 16-bit LE.
            let bytes =
                unsafe { std::slice::from_raw_parts(pcm.as_ptr().cast::<u8>(), size_of_val(pcm)) };
            let sample = mf.build_sample(bytes, pts, dur, None, false, false)?;
            self.writer.write(self.stream, &sample)
        }
    }

    struct PassthroughTrack {
        reader: Com<SourceReaderVtbl>,
        out_stream: u32,
        offset_100ns: i64,
    }

    impl PassthroughTrack {
        fn open(
            mf: &MfRuntime,
            writer: &Com<SinkWriterVtbl>,
            path: &Path,
            offset_100ns: i64,
        ) -> Result<Self, RecordingError> {
            let reader = mf.source_reader(path)?;
            let mt =
                Com::<AttributesVtbl>::new("IMFSourceReader::GetCurrentMediaType", |out| unsafe {
                    (reader.vtbl().get_current_media_type)(reader.0, 0, out)
                })?;
            // Passing the identical compressed media type for both output and input engages
            // zero-reencode bitstream passthrough muxing in `IMFSinkWriter`.
            let out_stream = writer.add_configured_stream(&mt, &mt)?;
            Ok(Self {
                reader,
                out_stream,
                offset_100ns,
            })
        }

        fn next_sample(&self) -> Result<Option<(i64, Com<SampleVtbl>)>, RecordingError> {
            loop {
                let mut flags = 0u32;
                let mut pts = 0i64;
                let mut ptr = null_mut();
                check(
                    unsafe {
                        (self.reader.vtbl().read_sample)(
                            self.reader.0,
                            0,
                            0,
                            null_mut(),
                            &mut flags,
                            &mut pts,
                            &mut ptr,
                        )
                    },
                    "IMFSourceReader::ReadSample",
                )?;
                if !ptr.is_null() {
                    // SAFETY: `ReadSample` transferred an owned `IMFSample` reference.
                    let sample = unsafe { Com::<SampleVtbl>::from_raw(ptr) };
                    if self.offset_100ns != 0 {
                        pts = pts.saturating_add(self.offset_100ns);
                        check(
                            unsafe { (sample.vtbl().set_time)(sample.0, pts) },
                            "IMFSample::SetSampleTime(mux)",
                        )?;
                    }
                    return Ok(Some((pts, sample)));
                }
                if flags & MF_SOURCE_READERF_ERROR != 0 {
                    return Err(RecordingError::new(
                        Code::EncoderFailed,
                        "MP4 passthrough track read error",
                    ));
                }
                if flags & MF_SOURCE_READERF_ENDOFSTREAM != 0 {
                    return Ok(None);
                }
            }
        }
    }

    fn mux_passthrough(
        mf: &MfRuntime,
        video_path: &Path,
        audio_path: &Path,
        audio_offset_100ns: i64,
        mux_path: &Path,
    ) -> Result<(), RecordingError> {
        let writer = mf.sink_writer(mux_path, false)?;
        let video = PassthroughTrack::open(mf, &writer, video_path, 0)?;
        let audio = PassthroughTrack::open(mf, &writer, audio_path, audio_offset_100ns)?;
        writer.begin()?;

        let mut next_v = video.next_sample()?;
        let mut next_a = audio.next_sample()?;
        if next_v.is_none() || next_a.is_none() {
            return Err(RecordingError::new(
                Code::EncoderFailed,
                "Cannot mux empty H.264 or AAC track",
            ));
        }

        while next_v.is_some() || next_a.is_some() {
            let take_audio = match (&next_v, &next_a) {
                (Some((tv, _)), Some((ta, _))) => ta < tv,
                (None, Some(_)) => true,
                _ => false,
            };
            if take_audio {
                let (_, sample) = next_a.take().expect("checked Some");
                writer.write(audio.out_stream, &sample)?;
                next_a = audio.next_sample()?;
            } else {
                let (_, sample) = next_v.take().expect("checked Some");
                writer.write(video.out_stream, &sample)?;
                next_v = video.next_sample()?;
            }
        }
        writer.finish()
    }

    pub(super) struct NativeMp4Recorder {
        output_path: PathBuf,
        area: CaptureRect,
        video_writer: Com<SinkWriterVtbl>,
        video_stream: u32,
        acceleration: String,
        audio: Option<LazyAudioTrack>,
        black_bgra: Vec<u8>,
        protected_paused: bool,
        pending_clean_point: bool,
        pending_discontinuity: bool,
        frames_written: u64,
        protected_black_keyframes: u64,
        audio_samples_written: u64,
        protected_silence_samples: u64,
        // CRITICAL: MUST remain the LAST field so `video_writer` and `audio` release
        // all Media Foundation COM interfaces BEFORE `MfRuntime` invokes `MFShutdown`,
        // unloads `mfreadwrite.dll`/`mfplat.dll`, and calls `CoUninitialize`.
        mf: MfRuntime,
    }

    impl NativeMp4Recorder {
        pub(super) fn open(
            output_path: PathBuf,
            config: Mp4RecorderConfig,
        ) -> Result<Self, RecordingError> {
            let area = config.even_area()?;
            let fps = config.effective_fps();
            let bitrate = config.effective_bitrate(area.width, area.height);
            let abs_path = std::path::absolute(&output_path)
                .map_err(|e| RecordingError::new(Code::IoError, e.to_string()))?;
            if abs_path
                .try_exists()
                .map_err(|e| RecordingError::new(Code::IoError, e.to_string()))?
            {
                return Err(RecordingError::new(
                    Code::IoError,
                    "MP4 output path already exists",
                ));
            }

            let mf = MfRuntime::start()?;
            let out_mt = mf.video_type(area.width, area.height, fps, bitrate, true)?;
            let in_mt = mf.video_type(area.width, area.height, fps, bitrate, false)?;

            let (video_writer, video_stream, acceleration) = if config.prefer_hardware {
                match mf.sink_writer(&abs_path, true).and_then(|w| {
                    let s = w.add_configured_stream(&out_mt, &in_mt)?;
                    w.begin()?;
                    let accel = w.probe_acceleration(s).to_owned();
                    Ok((w, s, accel))
                }) {
                    Ok(ok) => ok,
                    Err(e) if e.code == Code::EncoderFailed => {
                        let _ = fs::remove_file(&abs_path);
                        let w = mf.sink_writer(&abs_path, false)?;
                        let s = w.add_configured_stream(&out_mt, &in_mt)?;
                        w.begin()?;
                        (w, s, "software fallback".into())
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let w = mf.sink_writer(&abs_path, false)?;
                let s = w.add_configured_stream(&out_mt, &in_mt)?;
                w.begin()?;
                (w, s, "software".into())
            };

            // Pre-allocate opaque pure-black BGRA buffer ([0, 0, 0, 255] per pixel).
            let pixel_count = (area.width as usize) * (area.height as usize);
            let mut black_bgra = vec![0u8; pixel_count * 4];
            for px in black_bgra.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }

            Ok(Self {
                output_path: abs_path,
                area,
                video_writer,
                video_stream,
                acceleration,
                audio: None,
                black_bgra,
                protected_paused: false,
                pending_clean_point: false,
                pending_discontinuity: false,
                frames_written: 0,
                protected_black_keyframes: 0,
                audio_samples_written: 0,
                protected_silence_samples: 0,
                mf,
            })
        }

        pub(super) fn acceleration(&self) -> &str {
            &self.acceleration
        }

        pub(super) fn is_protected_paused(&self) -> bool {
            self.protected_paused
        }

        pub(super) fn set_protected_paused(&mut self, paused: bool) {
            if self.protected_paused != paused {
                self.protected_paused = paused;
                self.pending_clean_point = true;
                self.pending_discontinuity = true;
            }
        }

        pub(super) fn write_video_frame(
            &mut self,
            bgra: &[u8],
            pts_100ns: i64,
            duration_100ns: i64,
            hud: Option<&HudSnapshot>,
        ) -> Result<(), RecordingError> {
            let expected = self.black_bgra.len();
            if !self.protected_paused && bgra.len() != expected {
                return Err(RecordingError::new(
                    Code::EncoderFailed,
                    format!(
                        "Video frame byte length mismatch: expected {expected}, got {}",
                        bgra.len()
                    ),
                ));
            }
            let force_clean = self.protected_paused || self.pending_clean_point;
            let discontinuity = self.pending_discontinuity;
            if force_clean {
                let _ = self.video_writer.request_force_keyframe(self.video_stream);
            }

            let sample = if self.protected_paused {
                // Hard privacy boundary: NEVER touch caller pixels or HUD while ProtectedPaused.
                self.mf.build_sample(
                    &self.black_bgra,
                    pts_100ns,
                    duration_100ns,
                    None,
                    true,
                    discontinuity,
                )?
            } else {
                let hud_arg = hud.map(|h| (self.area, h));
                self.mf.build_sample(
                    bgra,
                    pts_100ns,
                    duration_100ns,
                    hud_arg,
                    force_clean,
                    discontinuity,
                )?
            };

            self.video_writer.write(self.video_stream, &sample)?;
            self.frames_written = self.frames_written.saturating_add(1);
            if self.protected_paused {
                self.protected_black_keyframes = self.protected_black_keyframes.saturating_add(1);
            }
            self.pending_clean_point = false;
            self.pending_discontinuity = false;
            Ok(())
        }

        pub(super) fn write_audio_pcm(
            &mut self,
            start_sample_48k: u64,
            pcm: &[i16],
        ) -> Result<(), RecordingError> {
            if pcm.is_empty() {
                return Ok(());
            }
            if self.protected_paused {
                // Hard privacy boundary: never start an audio track on silence alone, and
                // if active, write pure zeroed PCM silence (ignoring caller PCM completely).
                if let Some(track) = &self.audio {
                    let mut silence = vec![0i16; pcm.len()];
                    track.write(&self.mf, start_sample_48k, &silence)?;
                    // SAFETY: Volatile zeroing keeps defense-in-depth parity with scratch cleanup.
                    let raw = unsafe {
                        std::slice::from_raw_parts_mut(
                            silence.as_mut_ptr().cast::<u8>(),
                            size_of_val(silence.as_slice()),
                        )
                    };
                    volatile_zeroize_slice(raw);
                    self.audio_samples_written =
                        self.audio_samples_written.saturating_add(pcm.len() as u64);
                    self.protected_silence_samples = self
                        .protected_silence_samples
                        .saturating_add(pcm.len() as u64);
                }
                return Ok(());
            }

            if self.audio.is_none() {
                let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let sidecar = self
                    .output_path
                    .with_extension(format!("p{}-{seq}.audio.mp4", std::process::id()));
                let track = LazyAudioTrack::start(&self.mf, sidecar, start_sample_48k)?;
                self.audio = Some(track);
            }
            if let Some(track) = &self.audio {
                track.write(&self.mf, start_sample_48k, pcm)?;
                self.audio_samples_written =
                    self.audio_samples_written.saturating_add(pcm.len() as u64);
            }
            Ok(())
        }

        pub(super) fn finish(self) -> Result<Mp4RecorderOutcome, RecordingError> {
            let Self {
                mf,
                output_path,
                video_writer,
                acceleration,
                audio,
                frames_written,
                protected_black_keyframes,
                audio_samples_written,
                protected_silence_samples,
                ..
            } = self;

            video_writer.finish()?;

            let mut has_audio = false;
            if let Some(track) = audio {
                let sidecar_audio = track.sidecar_path.clone();
                let first_sample = track.first_sample_48k;
                let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let mux_path =
                    output_path.with_extension(format!("p{}-{seq}.mux.mp4", std::process::id()));
                let mux_res = track.writer.finish().and_then(|()| {
                    mux_passthrough(
                        &mf,
                        &output_path,
                        &sidecar_audio,
                        audio_sample_to_mf_time(first_sample),
                        &mux_path,
                    )?;
                    fs::rename(&mux_path, &output_path)
                        .map_err(|e| RecordingError::new(Code::IoError, e.to_string()))
                });
                let _ = fs::remove_file(&sidecar_audio);
                let _ = fs::remove_file(&mux_path);
                match mux_res {
                    Ok(()) => has_audio = true,
                    Err(err) => {
                        tracing::warn!(error = %err, "mp4_audio_mux_failed_keeping_video_only");
                    }
                }
            }

            let encoder = format!("Media Foundation H.264 ({acceleration})");
            Ok(Mp4RecorderOutcome {
                file: output_path,
                encoder,
                acceleration,
                has_audio,
                frames_written,
                protected_black_keyframes,
                audio_samples_written,
                protected_silence_samples,
            })
        }
    }

    /// Persistent top-down GDI DIB capture helper for standalone Win32 recording fallback.
    pub(super) struct GdiDibCapture {
        screen: HDC,
        dc: HDC,
        bitmap: HBITMAP,
        old: HGDIOBJ,
        bits: Raw,
    }

    impl GdiDibCapture {
        pub(super) fn new(area: CaptureRect) -> Result<Self, RecordingError> {
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: area.width as i32,
                    biHeight: -(area.height as i32), // top-down
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            // SAFETY: Allocates compatible DC and top-down 32-bpp DIB section released in `Drop`.
            unsafe {
                let screen = GetDC(None);
                if screen.is_invalid() {
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        io::Error::last_os_error().to_string(),
                    ));
                }
                let dc = CreateCompatibleDC(Some(screen));
                if dc.is_invalid() {
                    let _ = ReleaseDC(None, screen);
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        io::Error::last_os_error().to_string(),
                    ));
                }
                let mut bits = null_mut();
                let Ok(bitmap) =
                    CreateDIBSection(Some(screen), &info, DIB_RGB_COLORS, &mut bits, None, 0)
                else {
                    let _ = DeleteDC(dc);
                    let _ = ReleaseDC(None, screen);
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        io::Error::last_os_error().to_string(),
                    ));
                };
                if bitmap.is_invalid() || bits.is_null() {
                    let _ = DeleteObject(HGDIOBJ(bitmap.0));
                    let _ = DeleteDC(dc);
                    let _ = ReleaseDC(None, screen);
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        "CreateDIBSection returned invalid handle or null pixel pointer",
                    ));
                }
                let old = SelectObject(dc, HGDIOBJ(bitmap.0));
                if old.is_invalid() {
                    let _ = DeleteObject(HGDIOBJ(bitmap.0));
                    let _ = DeleteDC(dc);
                    let _ = ReleaseDC(None, screen);
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        "SelectObject failed for GDI recording DIB",
                    ));
                }
                Ok(Self {
                    screen,
                    dc,
                    bitmap,
                    old,
                    bits,
                })
            }
        }

        pub(super) fn read_into(
            &self,
            area: CaptureRect,
            dst_bgra: &mut [u8],
        ) -> Result<(), RecordingError> {
            let expected = (area.width as usize) * (area.height as usize) * 4;
            if dst_bgra.len() != expected {
                return Err(RecordingError::new(
                    Code::IoError,
                    "GDI capture destination buffer size mismatch",
                ));
            }
            // SAFETY: `self.bits` owns `area.width * area.height * 4` bytes of top-down BGRA32.
            unsafe {
                BitBlt(
                    self.dc,
                    0,
                    0,
                    area.width as i32,
                    area.height as i32,
                    Some(self.screen),
                    area.x,
                    area.y,
                    SRCCOPY | CAPTUREBLT,
                )
                .map_err(|e| RecordingError::new(Code::Unavailable, format!("BitBlt: {e}")))?;
                if !GdiFlush().as_bool() {
                    return Err(RecordingError::new(
                        Code::Unavailable,
                        io::Error::last_os_error().to_string(),
                    ));
                }
                std::ptr::copy_nonoverlapping(
                    self.bits.cast::<u8>(),
                    dst_bgra.as_mut_ptr(),
                    expected,
                );
            }
            Ok(())
        }
    }

    impl Drop for GdiDibCapture {
        fn drop(&mut self) {
            // SAFETY: Restores previous bitmap and releases GDI objects in reverse acquisition order.
            unsafe {
                if !self.old.is_invalid() {
                    let _ = SelectObject(self.dc, self.old);
                }
                if !self.bitmap.is_invalid() {
                    let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
                }
                if !self.dc.is_invalid() {
                    let _ = DeleteDC(self.dc);
                }
                if !self.screen.is_invalid() {
                    let _ = ReleaseDC(None, self.screen);
                }
            }
        }
    }

    /// Native Media Foundation decoder inspecting H.264 video frames + AAC audio chunks.
    pub(super) fn inspect_mp4(path: &Path) -> Result<Mp4Inspection, RecordingError> {
        let mf = MfRuntime::start()?;
        let abs = std::path::absolute(path)
            .map_err(|e| RecordingError::new(Code::IoError, e.to_string()))?;

        // 1. Inspect decoded RGB32 luma per frame (with video processing enabled for NV12 -> RGB32).
        let mut video_frames = Vec::new();
        let mut has_video = false;
        {
            let reader = mf.source_reader_with_video_processing(&abs)?;
            let rgb32 = mf.media_type(0x7364_6976, 22)?; // MFMediaType_Video / RGB32
            let set_hr = unsafe {
                (reader.vtbl().set_current_media_type)(
                    reader.0,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    null_mut(),
                    rgb32.0,
                )
            };
            if set_hr >= 0 {
                has_video = true;
                loop {
                    let mut flags = 0u32;
                    let mut pts = 0i64;
                    let mut ptr = null_mut();
                    check(
                        unsafe {
                            (reader.vtbl().read_sample)(
                                reader.0,
                                MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                                0,
                                null_mut(),
                                &mut flags,
                                &mut pts,
                                &mut ptr,
                            )
                        },
                        "ReadSample(video)",
                    )?;
                    if !ptr.is_null() {
                        let sample = unsafe { Com::<SampleVtbl>::from_raw(ptr) };
                        let mut clean_val = 0u32;
                        let clean_hr = unsafe {
                            (sample.vtbl().attributes.get_u32)(
                                sample.0,
                                &GUID::from_u128(MF_SAMPLE_EXTENSION_CLEAN_POINT),
                                &mut clean_val,
                            )
                        };
                        let clean_point = clean_hr >= 0 && clean_val != 0;

                        let buf =
                            Com::<BufferVtbl>::new("ConvertToContiguousBuffer", |out| unsafe {
                                (sample.vtbl().convert_to_contiguous_buffer)(sample.0, out)
                            })?;
                        let mut data_ptr = null_mut();
                        let mut cur_len = 0u32;
                        unsafe {
                            check(
                                (buf.vtbl().lock)(buf.0, &mut data_ptr, null_mut(), &mut cur_len),
                                "IMFMediaBuffer::Lock(inspect)",
                            )?;
                            let slice = if cur_len == 0 {
                                &[]
                            } else if data_ptr.is_null() {
                                let _ = (buf.vtbl().unlock)(buf.0);
                                return Err(RecordingError::new(
                                    Code::EncoderFailed,
                                    "IMFMediaBuffer::Lock(inspect) returned null pointer for non-empty buffer",
                                ));
                            } else {
                                std::slice::from_raw_parts(data_ptr, cur_len as usize)
                            };
                            let mut max_ch = 0u8;
                            let mut sum: u64 = 0;
                            let mut count: u64 = 0;
                            for px in slice.as_chunks::<4>().0 {
                                let m = px[0].max(px[1]).max(px[2]);
                                if m > max_ch {
                                    max_ch = m;
                                }
                                sum += u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
                                count += 3;
                            }
                            let _ = (buf.vtbl().unlock)(buf.0);
                            video_frames.push(DecodedVideoFrameInfo {
                                pts_100ns: pts,
                                clean_point,
                                max_luma_channel: max_ch,
                                mean_luma_channel: sum.checked_div(count).unwrap_or(0) as u8,
                            });
                        }
                    }
                    if flags & MF_SOURCE_READERF_ENDOFSTREAM != 0 {
                        break;
                    }
                    if flags & MF_SOURCE_READERF_ERROR != 0 {
                        return Err(RecordingError::new(
                            Code::EncoderFailed,
                            "Video decode inspection error",
                        ));
                    }
                }
            }
        }

        // 2. Inspect decoded PCM16 audio chunks (if an AAC audio track exists).
        let mut audio_chunks = Vec::new();
        let mut has_audio = false;
        {
            let reader = mf.source_reader(&abs)?;
            let pcm_mt = mf.audio_type(false)?;
            let set_hr = unsafe {
                (reader.vtbl().set_current_media_type)(
                    reader.0,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    null_mut(),
                    pcm_mt.0,
                )
            };
            if set_hr >= 0 {
                has_audio = true;
                loop {
                    let mut flags = 0u32;
                    let mut pts = 0i64;
                    let mut ptr = null_mut();
                    check(
                        unsafe {
                            (reader.vtbl().read_sample)(
                                reader.0,
                                MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                                0,
                                null_mut(),
                                &mut flags,
                                &mut pts,
                                &mut ptr,
                            )
                        },
                        "ReadSample(audio)",
                    )?;
                    if !ptr.is_null() {
                        let sample = unsafe { Com::<SampleVtbl>::from_raw(ptr) };
                        let buf =
                            Com::<BufferVtbl>::new("ConvertToContiguousBuffer", |out| unsafe {
                                (sample.vtbl().convert_to_contiguous_buffer)(sample.0, out)
                            })?;
                        let mut data_ptr = null_mut();
                        let mut cur_len = 0u32;
                        unsafe {
                            check(
                                (buf.vtbl().lock)(buf.0, &mut data_ptr, null_mut(), &mut cur_len),
                                "IMFMediaBuffer::Lock(inspect_audio)",
                            )?;
                            let slice = if cur_len == 0 {
                                &[]
                            } else if data_ptr.is_null() {
                                let _ = (buf.vtbl().unlock)(buf.0);
                                return Err(RecordingError::new(
                                    Code::EncoderFailed,
                                    "IMFMediaBuffer::Lock(inspect_audio) returned null pointer for non-empty buffer",
                                ));
                            } else {
                                std::slice::from_raw_parts(data_ptr, cur_len as usize)
                            };
                            let mut peak = 0i16;
                            let mut count = 0usize;
                            for &pair in slice.as_chunks::<2>().0 {
                                let s = i16::from_le_bytes(pair);
                                let abs_val = s.saturating_abs();
                                if abs_val > peak {
                                    peak = abs_val;
                                }
                                count += 1;
                            }
                            let _ = (buf.vtbl().unlock)(buf.0);
                            audio_chunks.push(DecodedAudioChunkInfo {
                                pts_100ns: pts,
                                sample_count: count,
                                peak_abs: peak,
                            });
                        }
                    }
                    if flags & MF_SOURCE_READERF_ENDOFSTREAM != 0 {
                        break;
                    }
                    if flags & MF_SOURCE_READERF_ERROR != 0 {
                        return Err(RecordingError::new(
                            Code::EncoderFailed,
                            "Audio decode inspection error",
                        ));
                    }
                }
            }
        }

        // Also check compressed-stream CleanPoint flags directly (some decoders strip sample
        // attributes after H.264 decode, whereas the compressed MP4 sample table preserves them).
        if has_video {
            let reader = mf.source_reader(&abs)?;
            let mut idx = 0usize;
            loop {
                let mut flags = 0u32;
                let mut pts = 0i64;
                let mut ptr = null_mut();
                let hr = unsafe {
                    (reader.vtbl().read_sample)(
                        reader.0,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        null_mut(),
                        &mut flags,
                        &mut pts,
                        &mut ptr,
                    )
                };
                if hr < 0 {
                    break;
                }
                if !ptr.is_null() {
                    let sample = unsafe { Com::<SampleVtbl>::from_raw(ptr) };
                    let mut clean_val = 0u32;
                    let clean_hr = unsafe {
                        (sample.vtbl().attributes.get_u32)(
                            sample.0,
                            &GUID::from_u128(MF_SAMPLE_EXTENSION_CLEAN_POINT),
                            &mut clean_val,
                        )
                    };
                    if clean_hr >= 0
                        && clean_val != 0
                        && let Some(frame) = video_frames.get_mut(idx)
                    {
                        frame.clean_point = true;
                    }
                    idx += 1;
                }
                if flags & (MF_SOURCE_READERF_ENDOFSTREAM | MF_SOURCE_READERF_ERROR) != 0 {
                    break;
                }
            }
        }

        Ok(Mp4Inspection {
            has_video,
            has_audio,
            video_frames,
            audio_chunks,
        })
    }
}

// ============================================================================
// Live Windows Desktop Recording Backend (WinMp4RecordingBackend)
// ============================================================================

/// Live Windows Media Foundation desktop recorder implementing [`RecordingBackend`].
#[derive(Clone)]
pub struct WinMp4RecordingBackend {
    hud_latch: Arc<HudRecordingLatch>,
    voice_registry: Arc<VoiceGuardRegistry>,
}

impl Default for WinMp4RecordingBackend {
    fn default() -> Self {
        Self {
            hud_latch: Arc::clone(HudRecordingLatch::global()),
            voice_registry: Arc::clone(VoiceGuardRegistry::global()),
        }
    }
}

impl WinMp4RecordingBackend {
    pub fn with_hooks(
        hud_latch: Arc<HudRecordingLatch>,
        voice_registry: Arc<VoiceGuardRegistry>,
    ) -> Self {
        Self {
            hud_latch,
            voice_registry,
        }
    }
}

#[cfg(windows)]
struct WinSession {
    stop_tx: mpsc::Sender<()>,
    protected_paused: Arc<AtomicBool>,
    worker: thread::JoinHandle<Result<RecordingOutcome, RecordingError>>,
}

#[cfg(windows)]
impl ActiveRecordingSession for WinSession {
    fn set_protected_paused(&self, paused: bool) {
        self.protected_paused.store(paused, Ordering::Release);
    }

    fn stop(self: Box<Self>) -> Result<RecordingOutcome, RecordingError> {
        let _ = self.stop_tx.send(());
        self.worker.join().map_err(|_| {
            RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows recording worker panicked",
            )
        })?
    }
}

impl RecordingBackend for WinMp4RecordingBackend {
    fn probe(&self, settings: &RecordingSettings) -> Result<String, RecordingError> {
        self.hud_latch.for_recording(settings.include_hud)?;
        Mp4Recorder::probe_media_foundation()
    }

    fn start(
        &self,
        req: RecordingStartRequest,
        temp_path: PathBuf,
        audio: Option<Arc<dyn RecordingAudioSource>>,
        status_tx: watch::Sender<RecordingStatus>,
    ) -> Result<Box<dyn ActiveRecordingSession>, RecordingError> {
        #[cfg(not(windows))]
        {
            let _ = (req, temp_path, audio, status_tx);
            Err(RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Windows Media Foundation recording requires Windows",
            ))
        }
        #[cfg(windows)]
        {
            self.hud_latch.for_recording(req.settings.include_hud)?;
            // Suppress HUD voice captions synchronously BEFORE frame 0.
            let voice_guard = RecordingVoiceGuard::acquire_in(
                Arc::clone(&self.voice_registry),
                DEFAULT_VOICE_GUARD_ACK_TIMEOUT,
            )?;
            let (stop_tx, stop_rx) = mpsc::channel();
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let protected_flag = Arc::new(AtomicBool::new(false));
            let worker_protected = Arc::clone(&protected_flag);
            let hud_latch = Arc::clone(&self.hud_latch);

            let worker = thread::Builder::new()
                .name("skystrike-recording-mf".into())
                .spawn(move || {
                    let _voice = voice_guard;
                    let include_hud = req.settings.include_hud;
                    let _hud_guard = hud_latch.begin_recording(include_hud);
                    let res = hud_latch.for_recording(include_hud).and_then(|_| {
                        run_win_capture_loop(
                            req,
                            temp_path,
                            audio,
                            &hud_latch,
                            &status_tx,
                            worker_protected,
                            stop_rx,
                            ready_tx,
                        )
                    });
                    if let Err(err) = &res {
                        status_tx.send_modify(|s| {
                            s.error_code = Some(err.code);
                            s.error_detail = Some(err.detail.clone());
                        });
                    }
                    res
                })
                .map_err(|e| RecordingError::new(RecordingErrorCode::Unavailable, e.to_string()))?;

            let session = Box::new(WinSession {
                stop_tx,
                protected_paused: protected_flag,
                worker,
            });
            if ready_rx.recv().is_err() {
                session.stop()?;
                return Err(RecordingError::new(
                    RecordingErrorCode::Unavailable,
                    "Windows recording thread exited before frame 0",
                ));
            }
            Ok(session)
        }
    }
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn run_win_capture_loop(
    req: RecordingStartRequest,
    file: PathBuf,
    audio: Option<Arc<dyn RecordingAudioSource>>,
    hud_latch: &HudRecordingLatch,
    status: &watch::Sender<RecordingStatus>,
    protected_flag: Arc<AtomicBool>,
    stop_rx: mpsc::Receiver<()>,
    ready_tx: mpsc::SyncSender<()>,
) -> Result<RecordingOutcome, RecordingError> {
    let _dpi = crate::preflight::PhysicalPixels::enter()
        .map_err(|e| RecordingError::new(RecordingErrorCode::Unavailable, e.to_string()))?;
    let displays = crate::ff_win_displays::list_displays()
        .map_err(|e| RecordingError::new(RecordingErrorCode::Unavailable, e.to_string()))?;
    let display = displays
        .into_iter()
        .find(|d| {
            req.monitor_id.as_ref().map_or(d.is_main, |id| {
                id == &d.device_name || id == &d.display_id.to_string()
            })
        })
        .ok_or_else(|| {
            RecordingError::new(
                RecordingErrorCode::Unavailable,
                "Requested recording monitor is unavailable",
            )
        })?;
    let monitor_rect = CaptureRect {
        x: display.bounds_px[0],
        y: display.bounds_px[1],
        width: (display.bounds_px[2] - display.bounds_px[0]).max(0) as u32,
        height: (display.bounds_px[3] - display.bounds_px[1]).max(0) as u32,
    };
    let config = Mp4RecorderConfig {
        area: monitor_rect,
        fps: req.settings.fps,
        prefer_hardware: req.settings.prefer_hardware,
        bitrate_bps: None,
    };
    let area = config.even_area()?;
    let fps = config.effective_fps();
    let frame_dur_100ns = MF_TICKS_PER_SECOND / i64::from(fps);
    let frame_period = Duration::from_secs(1) / fps;

    let capture = win_mf::GdiDibCapture::new(area)?;
    let mut pixels = vec![0u8; (area.width as usize) * (area.height as usize) * 4];
    let mut recorder = Mp4Recorder::open(file.clone(), config)?;
    let encoder_label = format!(
        "Win32 GDI / Media Foundation H.264 ({})",
        recorder.acceleration()
    );

    let include_hud = req.settings.include_hud;
    let start = Instant::now();
    let mut first = true;
    let mut stopping = false;
    let mut last_protected = false;

    let loop_res = (|| -> Result<(), RecordingError> {
        loop {
            let protected_now = protected_flag.load(Ordering::Acquire);
            if protected_now != last_protected {
                recorder.set_protected_paused(protected_now);
                last_protected = protected_now;
                status.send_modify(|s| {
                    if s.is_active() && s.state != RecordingState::Stopping {
                        s.state = if protected_now {
                            RecordingState::ProtectedPaused
                        } else {
                            RecordingState::Recording
                        };
                    }
                });
            }

            if !stopping {
                let pts_100ns = if first {
                    0
                } else {
                    (start.elapsed().as_nanos() / 100) as i64
                };
                let snapshot = hud_latch.for_recording(include_hud)?;
                if !protected_now {
                    capture.read_into(area, &mut pixels)?;
                } else {
                    volatile_zeroize_slice(&mut pixels);
                }
                recorder.write_video_frame(
                    &pixels,
                    pts_100ns,
                    frame_dur_100ns,
                    snapshot.as_deref(),
                )?;
                if first {
                    first = false;
                    status.send_modify(|s| {
                        s.state = if protected_now {
                            RecordingState::ProtectedPaused
                        } else {
                            RecordingState::Recording
                        };
                        s.encoder = Some(encoder_label.clone());
                        s.has_audio = false;
                        s.error_code = None;
                        s.error_detail = None;
                    });
                    let _ = ready_tx.send(());
                }
            }

            if req.settings.capture_audio
                && let Some(src) = &audio
            {
                let now_ns = start.elapsed().as_nanos() as u64;
                let chunks = src.drain_chunks(now_ns, stopping, protected_now);
                for chunk in chunks {
                    recorder.write_audio_pcm(chunk.start_sample_48k, &chunk.samples)?;
                    if !protected_now && !status.borrow().has_audio {
                        status.send_modify(|s| s.has_audio = true);
                    }
                }
            }

            if stopping {
                return Ok(());
            }

            let elapsed = start.elapsed();
            let rem = elapsed.as_nanos() % frame_period.as_nanos();
            let wait = frame_period.saturating_sub(Duration::from_nanos(rem as u64));
            stopping = !matches!(
                stop_rx.recv_timeout(wait),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) || status.borrow().state == RecordingState::Stopping;
        }
    })();

    volatile_zeroize_slice(&mut pixels);
    drop(capture);
    let elapsed_secs = start.elapsed().as_secs();
    let finalized = recorder.finish();

    match (finalized, loop_res) {
        (Ok(outcome), Ok(())) => Ok(RecordingOutcome {
            file,
            elapsed_secs,
            has_audio: outcome.has_audio,
            encoder: encoder_label,
            frames_written: outcome.frames_written,
            protected_black_keyframes: outcome.protected_black_keyframes,
            protected_silence_samples: outcome.protected_silence_samples,
        }),
        (Ok(_), Err(err)) => Err(err),
        (Err(fin_err), _) => Err(fin_err),
    }
}

// ============================================================================
// Blocking RecordingController Coordinator + Deterministic Fake Backend
// ============================================================================

type Reply = oneshot::Sender<Result<RecordingStatus, RecordingError>>;

enum ControllerCmd {
    Start(Reply),
    Stop(Reply),
    SetProtectedPaused(bool),
}

struct Coordinator {
    settings: Mutex<RecordingSettings>,
    monitor_id: Option<String>,
    audio: Option<Arc<dyn RecordingAudioSource>>,
    backend: Arc<dyn RecordingBackend>,
    status: watch::Sender<RecordingStatus>,
}

struct ActiveSessionState {
    session: Box<dyn ActiveRecordingSession>,
    file: RecordingFile,
    started: Instant,
}

/// Async-friendly handle supervising an isolated blocking operator recording thread.
///
/// Dropping the last clone cleanly stops and finalizes any active recording.
#[derive(Clone)]
pub struct RecordingController {
    commands: mpsc::Sender<ControllerCmd>,
    status: watch::Receiver<RecordingStatus>,
    worker: Arc<Coordinator>,
}

impl RecordingController {
    pub fn new(
        settings: RecordingSettings,
        monitor_id: Option<String>,
        audio: Option<Arc<dyn RecordingAudioSource>>,
    ) -> Self {
        Self::with_backend(
            settings,
            monitor_id,
            audio,
            Arc::new(WinMp4RecordingBackend::default()),
        )
    }

    pub fn with_backend(
        settings: RecordingSettings,
        monitor_id: Option<String>,
        audio: Option<Arc<dyn RecordingAudioSource>>,
        backend: Arc<dyn RecordingBackend>,
    ) -> Self {
        let (status_tx, status_rx) = watch::channel(RecordingStatus {
            output_dir: settings.resolved_dir().map(|p| p.display().to_string()),
            include_hud: settings.include_hud,
            ..Default::default()
        });
        let worker = Arc::new(Coordinator {
            settings: Mutex::new(settings),
            monitor_id,
            audio,
            backend,
            status: status_tx,
        });
        let (commands, rx) = mpsc::channel();
        let coord = Arc::clone(&worker);
        if let Err(err) = thread::Builder::new()
            .name("skystrike-recording".into())
            .spawn(move || coord.run(rx))
        {
            worker.fail(&RecordingError::new(
                RecordingErrorCode::Unavailable,
                err.to_string(),
            ));
        }
        Self {
            commands,
            status: status_rx,
            worker,
        }
    }

    pub fn status(&self) -> RecordingStatus {
        self.status.borrow().clone()
    }

    pub fn probe(&self) -> Result<String, RecordingError> {
        let settings = self
            .worker
            .settings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        self.worker.backend.probe(&settings)
    }

    pub fn subscribe(&self) -> watch::Receiver<RecordingStatus> {
        self.worker.status.subscribe()
    }

    pub fn update_settings(&self, settings: RecordingSettings) {
        *self
            .worker
            .settings
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = settings.clone();
        self.worker.status.send_if_modified(|s| {
            if s.is_active() {
                return false;
            }
            let dir = settings.resolved_dir().map(|p| p.display().to_string());
            if s.output_dir == dir && s.include_hud == settings.include_hud {
                return false;
            }
            s.output_dir = dir;
            s.include_hud = settings.include_hud;
            true
        });
    }

    pub fn set_protected_paused(&self, paused: bool) {
        let _ = self
            .commands
            .send(ControllerCmd::SetProtectedPaused(paused));
    }

    pub async fn start(&self) -> Result<RecordingStatus, RecordingError> {
        if self.status.borrow().is_active() {
            return Err(RecordingError::new(
                RecordingErrorCode::AlreadyActive,
                "Recording already active",
            ));
        }
        let (tx, rx) = oneshot::channel();
        let _ = self.commands.send(ControllerCmd::Start(tx));
        rx.await.map_err(|_| {
            RecordingError::new(RecordingErrorCode::Unavailable, "Recording worker stopped")
        })?
    }

    pub async fn stop(&self) -> Result<RecordingStatus, RecordingError> {
        let (tx, rx) = oneshot::channel();
        let _ = self.commands.send(ControllerCmd::Stop(tx));
        rx.await.map_err(|_| {
            RecordingError::new(RecordingErrorCode::Unavailable, "Recording worker stopped")
        })?
    }

    pub async fn shutdown(&self) {
        let _ = self.stop().await;
    }
}

impl Coordinator {
    fn run(&self, rx: mpsc::Receiver<ControllerCmd>) {
        for cmd in &rx {
            match cmd {
                ControllerCmd::SetProtectedPaused(_) => {}
                ControllerCmd::Stop(reply) => {
                    let _ = reply.send(Err(RecordingError::new(
                        RecordingErrorCode::NotActive,
                        "No active recording",
                    )));
                }
                ControllerCmd::Start(reply) => match self.begin() {
                    Ok(active) => {
                        let _ = reply.send(Ok(self.status.borrow().clone()));
                        self.record_loop(active, &rx);
                    }
                    Err(err) => {
                        self.fail(&err);
                        let _ = reply.send(Err(err));
                    }
                },
            }
        }
    }

    fn begin(&self) -> Result<ActiveSessionState, RecordingError> {
        let settings = self
            .settings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let encoder = self.backend.probe(&settings)?;
        let file = RecordingFile::prepare(&settings, SystemTime::now())?;
        let req = RecordingStartRequest {
            settings: settings.clone(),
            monitor_id: self.monitor_id.clone(),
        };
        let session = self
            .backend
            .start(
                req,
                file.temp_path().to_owned(),
                self.audio.clone(),
                self.status.clone(),
            )
            .inspect_err(|_| {
                if let Some(src) = &self.audio {
                    src.detach();
                }
                file.discard();
            })?;
        self.status.send_if_modified(|s| {
            let dir = settings.resolved_dir().map(|p| p.display().to_string());
            if !s.is_active() {
                s.state = RecordingState::Recording;
                s.encoder = Some(encoder);
                s.has_audio = false;
                s.error_code = None;
                s.error_detail = None;
            }
            s.elapsed_secs = Some(0);
            s.output_dir = dir;
            s.include_hud = settings.include_hud;
            true
        });
        Ok(ActiveSessionState {
            session,
            file,
            started: Instant::now(),
        })
    }

    fn record_loop(&self, active: ActiveSessionState, rx: &mpsc::Receiver<ControllerCmd>) {
        let mut next_tick = Duration::from_secs(1);
        loop {
            match rx.recv_timeout(next_tick.saturating_sub(active.started.elapsed())) {
                Ok(ControllerCmd::Start(reply)) => {
                    let _ = reply.send(Err(RecordingError::new(
                        RecordingErrorCode::AlreadyActive,
                        "Recording already active",
                    )));
                }
                Ok(ControllerCmd::SetProtectedPaused(paused)) => {
                    active.session.set_protected_paused(paused);
                    self.status.send_modify(|s| {
                        if s.is_active() && s.state != RecordingState::Stopping {
                            s.state = if paused {
                                RecordingState::ProtectedPaused
                            } else {
                                RecordingState::Recording
                            };
                        }
                    });
                }
                Ok(ControllerCmd::Stop(reply)) => {
                    let _ = reply.send(self.finish(active, None));
                    return;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let _ = self.finish(active, None);
                    return;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let limit = self
                        .settings
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .max_disk_mb;
                    let limit_err = active.file.check_limit(limit).err();
                    if limit_err.is_some() || self.status.borrow().error_code.is_some() {
                        let _ = self.finish(active, limit_err);
                        return;
                    }
                    let elapsed = active.started.elapsed().as_secs();
                    next_tick = Duration::from_secs(elapsed + 1);
                    self.status
                        .send_if_modified(|s| s.elapsed_secs.replace(elapsed) != Some(elapsed));
                }
            }
        }
    }

    fn fail(&self, err: &RecordingError) {
        self.status.send_modify(|s| {
            s.state = match err.code {
                RecordingErrorCode::Unavailable
                | RecordingErrorCode::CleanUnsupported
                | RecordingErrorCode::PermissionDenied => RecordingState::Unavailable,
                _ => RecordingState::Failed,
            };
            s.elapsed_secs = None;
            s.error_code = Some(err.code);
            s.error_detail = Some(err.detail.clone());
        });
    }

    fn finish(
        &self,
        active: ActiveSessionState,
        reason: Option<RecordingError>,
    ) -> Result<RecordingStatus, RecordingError> {
        let reason = reason.or_else(|| {
            let st = self.status.borrow();
            st.error_code
                .map(|code| RecordingError::new(code, st.error_detail.clone().unwrap_or_default()))
        });
        self.status
            .send_modify(|s| s.state = RecordingState::Stopping);
        if let Some(src) = &self.audio {
            src.detach();
        }
        let outcome = active.session.stop();
        let clean_prefix = !self.status.borrow().include_hud
            && outcome
                .as_ref()
                .is_err_and(|e| e.code == RecordingErrorCode::CleanUnsupported);
        let published = if outcome.is_ok() || clean_prefix {
            Some(active.file.finalize().inspect_err(|e| self.fail(e))?)
        } else {
            active.file.discard();
            None
        };
        let settings = self
            .settings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        self.status.send_modify(|s| {
            s.elapsed_secs = None;
            s.output_dir = settings.resolved_dir().map(|p| p.display().to_string());
            s.include_hud = settings.include_hud;
            if let Some(path) = published {
                s.last_file = Some(path.display().to_string());
            }
            if let Ok(ok) = &outcome {
                s.has_audio = ok.has_audio;
                s.encoder = Some(ok.encoder.clone());
            }
            s.state = if outcome.is_err()
                || reason
                    .as_ref()
                    .is_some_and(|e| e.code != RecordingErrorCode::DiskFull)
            {
                RecordingState::Failed
            } else {
                RecordingState::Idle
            };
            let err = outcome.as_ref().err().or(reason.as_ref());
            s.error_code = err.map(|e| e.code);
            s.error_detail = err.map(|e| e.detail.clone());
        });
        outcome.map(|_| self.status.borrow().clone())
    }
}

/// Deterministic mock [`RecordingBackend`] for controller lifecycle tests.
#[derive(Clone)]
pub struct FakeRecordingBackend {
    inner: Arc<Mutex<FakeBackendState>>,
}

#[derive(Clone)]
struct FakeBackendState {
    probe: Result<String, RecordingError>,
    start_error: Option<RecordingError>,
    stop_error: Option<RecordingError>,
    has_audio: bool,
    protected_pause: bool,
    encoder: String,
}

impl Default for FakeRecordingBackend {
    fn default() -> Self {
        Self::new("fake-mf-h264")
    }
}

impl FakeRecordingBackend {
    pub fn new(encoder: impl Into<String>) -> Self {
        let encoder = encoder.into();
        Self {
            inner: Arc::new(Mutex::new(FakeBackendState {
                probe: Ok(encoder.clone()),
                start_error: None,
                stop_error: None,
                has_audio: false,
                protected_pause: false,
                encoder,
            })),
        }
    }

    pub fn with_audio(self, has_audio: bool) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_audio = has_audio;
        self
    }

    pub fn with_stop_error(self, code: RecordingErrorCode, detail: impl Into<String>) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stop_error = Some(RecordingError::new(code, detail));
        self
    }
}

struct FakeSession {
    temp_path: PathBuf,
    encoder: String,
    has_audio: bool,
    stop_error: Option<RecordingError>,
    protected: Arc<AtomicBool>,
    started: Instant,
}

impl ActiveRecordingSession for FakeSession {
    fn set_protected_paused(&self, paused: bool) {
        self.protected.store(paused, Ordering::Release);
    }

    fn stop(self: Box<Self>) -> Result<RecordingOutcome, RecordingError> {
        if let Some(err) = self.stop_error {
            return Err(err);
        }
        Ok(RecordingOutcome {
            file: self.temp_path,
            elapsed_secs: self.started.elapsed().as_secs(),
            has_audio: self.has_audio,
            encoder: self.encoder,
            frames_written: 1,
            protected_black_keyframes: u64::from(self.protected.load(Ordering::Acquire)),
            protected_silence_samples: 0,
        })
    }
}

impl RecordingBackend for FakeRecordingBackend {
    fn probe(&self, _settings: &RecordingSettings) -> Result<String, RecordingError> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .probe
            .clone()
    }

    fn start(
        &self,
        req: RecordingStartRequest,
        temp_path: PathBuf,
        _audio: Option<Arc<dyn RecordingAudioSource>>,
        status_tx: watch::Sender<RecordingStatus>,
    ) -> Result<Box<dyn ActiveRecordingSession>, RecordingError> {
        let cfg = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(err) = cfg.start_error {
            return Err(err);
        }
        fs::write(&temp_path, b"skystrike-fake-mp4").map_err(map_io_error)?;
        let _ = status_tx.send(RecordingStatus {
            state: if cfg.protected_pause {
                RecordingState::ProtectedPaused
            } else {
                RecordingState::Recording
            },
            elapsed_secs: Some(0),
            output_dir: req.settings.resolved_dir().map(|p| p.display().to_string()),
            last_file: None,
            has_audio: cfg.has_audio,
            include_hud: req.settings.include_hud,
            encoder: Some(cfg.encoder.clone()),
            error_code: None,
            error_detail: None,
        });
        Ok(Box::new(FakeSession {
            temp_path,
            encoder: cfg.encoder,
            has_audio: cfg.has_audio,
            stop_error: cfg.stop_error,
            protected: Arc::new(AtomicBool::new(cfg.protected_pause)),
            started: Instant::now(),
        }))
    }
}

// ============================================================================
// Deterministic Unit & Native Media Foundation Decode-Inspection Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_dir(tag: &str) -> PathBuf {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-d3-rec-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn recording_file_stages_on_same_fs_with_utc_collision_suffixes_and_quota() {
        let dir = unique_test_dir("staging");
        let mut settings = RecordingSettings {
            output_dir: Some(dir.clone()),
            ..Default::default()
        };
        // 2000-02-29 12:34:56 UTC (leap day).
        let when = UNIX_EPOCH + Duration::from_secs(951_827_696);
        for suffix in ["", "-2", "-3"] {
            let staged = RecordingFile::prepare(&settings, when).unwrap();
            assert_eq!(staged.temp_path().parent().unwrap(), dir.as_path());
            let name = staged.temp_path().file_name().unwrap().to_string_lossy();
            assert!(name.starts_with(".skystrike-20000229-123456-"));
            assert!(name.ends_with(".part.mp4"));

            fs::write(staged.temp_path(), format!("payload{suffix}")).unwrap();
            let final_path = staged.finalize().unwrap();
            assert_eq!(
                final_path,
                dir.join(format!("skystrike-20000229-123456{suffix}.mp4"))
            );
            assert_eq!(
                fs::read_to_string(&final_path).unwrap(),
                format!("payload{suffix}")
            );
        }

        // Disk quota counts existing movies + active sidecars without deleting anything.
        let big = dir.join("prior.mp4");
        fs::write(&big, vec![9u8; 1024 * 1024 - 128]).unwrap();
        settings.max_disk_mb = Some(1);
        let staged = RecordingFile::prepare(&settings, when).unwrap();
        fs::write(staged.temp_path(), [1u8; 128]).unwrap();
        assert_eq!(
            staged.check_limit(Some(1)).unwrap_err().code,
            RecordingErrorCode::DiskFull
        );
        staged.discard();
        assert!(big.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tile_snapshot_128x128_sparse_damage_sharing_and_clean_exposure_latch() {
        let latch = HudRecordingLatch::new();
        let workspace = CaptureRect {
            x: -305,
            y: 28,
            width: 259,
            height: 129,
        };
        let mut canvas = RgbaSurface::zeroed(workspace.width, workspace.height);
        let idx = |x: usize, y: usize| (y * workspace.width as usize + x) * 4;
        canvas.pixels[idx(127, 127)..idx(127, 127) + 8]
            .copy_from_slice(&[5, 6, 0, 10, 0, 0, 255, 255]);
        canvas.pixels[idx(258, 128)..idx(258, 128) + 4].copy_from_slice(&[128, 0, 0, 128]);

        // Not recording -> builds no tiles and retains no snapshot.
        assert!(
            latch
                .build_recording_tiles(workspace, 1, Some(&canvas), None)
                .is_none()
        );

        // Start HUD-included recording.
        let guard = latch.begin_recording(true);
        let first = latch
            .build_recording_tiles(workspace, 1, Some(&canvas), Some(&[]))
            .unwrap();
        assert_eq!(first.grid_dims(), (3, 2));
        assert_eq!(first.tiles.len(), 6);
        // Only tiles (0,0), (1,0), and (2,1) have non-zero pixels!
        assert_eq!(first.occupied_tile_count(), 3);
        latch.update_with_tiles(
            workspace,
            HudExclusion::All,
            None,
            None,
            true,
            None,
            Some(first.clone()),
        );

        // Empty damage reuses the exact Arc tile slice.
        let unchanged = latch
            .build_recording_tiles(workspace, 1, Some(&canvas), Some(&[]))
            .unwrap();
        assert!(Arc::ptr_eq(&first.tiles, &unchanged.tiles));

        // Partial damage on tile (0,0) and (1,0) reuses untouched tile (2,1) via Arc::ptr_eq.
        canvas.pixels[idx(127, 127)..idx(127, 127) + 8].fill(0);
        let dmg = [CaptureRect {
            x: 127,
            y: 127,
            width: 2,
            height: 1,
        }];
        let next = latch
            .build_recording_tiles(workspace, 1, Some(&canvas), Some(&dmg))
            .unwrap();
        assert!(next.tiles[0].is_none() && next.tiles[1].is_none());
        assert!(Arc::ptr_eq(
            first.tiles[5].as_ref().unwrap(),
            next.tiles[5].as_ref().unwrap()
        ));
        drop(guard);
        assert!(latch.current().is_none());

        // Clean recording (`include_hud = false`) permanently latches transient exposure
        // even if exclusion later returns to `All` and `clear()` is called.
        let clean_guard = latch.begin_recording(false);
        assert!(latch.is_clean_recording());
        assert!(
            latch
                .build_recording_tiles(workspace, 1, Some(&canvas), None)
                .is_none()
        );
        latch.update_with_tiles(workspace, HudExclusion::All, None, None, false, None, None);
        assert!(latch.for_recording(false).unwrap().is_none());
        latch.update_with_tiles(
            workspace,
            HudExclusion::TrustedOnly,
            None,
            None,
            false,
            None,
            None,
        );
        latch.update_with_tiles(workspace, HudExclusion::All, None, None, false, None, None);
        latch.clear();
        assert!(latch.is_exposed_latched());
        assert_eq!(
            latch.for_recording(false).unwrap_err().code,
            RecordingErrorCode::CleanUnsupported
        );
        drop(clean_guard);
    }

    #[test]
    fn hud_compositing_clips_negative_monitor_origins_without_accumulating_paint() {
        let workspace = CaptureRect {
            x: -129,
            y: -1,
            width: 129,
            height: 1,
        };
        let area = CaptureRect {
            x: -2,
            y: -1,
            width: 2,
            height: 1,
        };
        let mut tile = [0u8; RECORDING_TILE_EDGE * RECORDING_TILE_EDGE * 4];
        tile[..4].copy_from_slice(&[128, 0, 0, 128]); // premul red (RGBA) at workspace x=128 -> global x=-1
        let pill = RgbaSurface::new(1, 1, vec![0, 128, 0, 128]).unwrap(); // premul green over red

        let hud = HudSnapshot {
            workspace,
            tiles: Some(TileSnapshot {
                workspace,
                layout_generation: 1,
                tiles: Arc::from([None, Some(Arc::new(tile))]),
            }),
            canvas: None,
            pill: Some((
                CaptureRect {
                    x: -1,
                    y: -1,
                    width: 1,
                    height: 1,
                },
                pill,
            )),
            panel: None,
        };

        let source = [0u8, 0, 0, 255, 0, 0, 0, 255];
        for _ in 0..2 {
            let mut sink = source;
            composite_hud_onto_bgra(&mut sink, area, &hud);
            // Pixel 0 at x=-2 untouched; pixel 1 at x=-1 has premul green over premul red -> BGRA [0, 128, 64, 255].
            assert_eq!(&sink[..4], &[0, 0, 0, 255]);
            assert_eq!(&sink[4..], &[0, 128, 64, 255]);
        }
    }

    #[test]
    fn recording_voice_guard_requires_display_ack_and_releases_on_drop() {
        let reg = VoiceGuardRegistry::new();
        assert!(!reg.is_voice_suppressed());

        let (tx, rx) = mpsc::channel();
        let tx = Arc::new(tx);
        reg.register_display(Arc::downgrade(&tx));

        let acker = thread::spawn(move || {
            let req = rx.recv().unwrap();
            req.acknowledge();
        });
        let guard = RecordingVoiceGuard::acquire_in(Arc::clone(&reg), Duration::from_millis(200))
            .expect("acknowledged display should allow recording");
        acker.join().unwrap();
        assert!(reg.is_voice_suppressed());
        assert!(guard.is_suppressed());
        drop(guard);
        assert!(!reg.is_voice_suppressed());
        // Release the first display before registering the second rejecting display.
        drop(tx);

        // Refusing display fails closed with CleanUnsupported and decrements counter.
        let (tx2, rx2) = mpsc::channel();
        let tx2 = Arc::new(tx2);
        reg.register_display(Arc::downgrade(&tx2));
        let rejecter = thread::spawn(move || {
            if let Ok(req) = rx2.recv_timeout(Duration::from_secs(2)) {
                req.reject("busy");
            }
        });
        let err = RecordingVoiceGuard::acquire_in(Arc::clone(&reg), Duration::from_millis(200))
            .err()
            .expect("rejected display must fail closed");
        rejecter.join().unwrap();
        assert_eq!(err.code, RecordingErrorCode::CleanUnsupported);
        assert!(!reg.is_voice_suppressed());
        drop(tx2);
    }

    #[tokio::test]
    async fn recording_controller_lifecycle_and_protected_pause_transition() {
        let dir = unique_test_dir("ctrl");
        let settings = RecordingSettings {
            output_dir: Some(dir.clone()),
            ..Default::default()
        };
        let controller = RecordingController::with_backend(
            settings,
            None,
            None,
            Arc::new(FakeRecordingBackend::new("mf-test").with_audio(true)),
        );
        let mut events = controller.subscribe();
        assert_eq!(controller.status().state, RecordingState::Idle);
        assert_eq!(
            controller.stop().await.unwrap_err().code,
            RecordingErrorCode::NotActive
        );

        let started = controller.start().await.unwrap();
        assert_eq!(started.state, RecordingState::Recording);
        controller.set_protected_paused(true);
        tokio::time::timeout(
            Duration::from_secs(2),
            events.wait_for(|s| s.state == RecordingState::ProtectedPaused),
        )
        .await
        .unwrap()
        .unwrap();

        let stopped = controller.stop().await.unwrap();
        assert_eq!(stopped.state, RecordingState::Idle);
        assert!(stopped.has_audio);
        let final_path = PathBuf::from(stopped.last_file.unwrap());
        assert_eq!(final_path.parent().unwrap(), dir.as_path());
        assert_eq!(fs::read(&final_path).unwrap(), b"skystrike-fake-mp4");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn media_foundation_mp4_encodes_h264_aac_and_inserts_black_cleanpoint_plus_silence_on_protected_paused()
     {
        let dir = unique_test_dir("mf-e2e");
        fs::create_dir_all(&dir).unwrap();
        let mp4_path = dir.join("privacy_verify.mp4");

        let width = 160u32;
        let height = 96u32;
        let fps = 30u32;
        let frame_dur = MF_TICKS_PER_SECOND / i64::from(fps);

        let mut recorder = Mp4Recorder::open(
            mp4_path.clone(),
            Mp4RecorderConfig {
                area: CaptureRect {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                fps,
                prefer_hardware: true,
                bitrate_bps: Some(1_000_000),
            },
        )
        .expect("Media Foundation H.264 sink must initialize on Windows");

        // Bright cyan-white frame (BGRA: [240, 220, 200, 255]).
        let mut bright_frame = vec![0u8; (width * height * 4) as usize];
        for px in bright_frame.as_chunks_mut::<4>().0 {
            *px = [240, 220, 200, 255];
        }
        // Loud 440 Hz tone (amplitude ~12_000) for active intervals, and loud sentinel tone
        // passed during ProtectedPaused to prove Mp4Recorder ignores caller PCM completely!
        let make_tone = |offset: usize, len: usize| -> Vec<i16> {
            (0..len)
                .map(|i| {
                    let t = ((offset + i) as f64) / f64::from(RECORDING_AUDIO_RATE_HZ);
                    ((t * 440.0 * std::f64::consts::TAU).sin() * 12_000.0) as i16
                })
                .collect()
        };

        let samples_per_frame = (RECORDING_AUDIO_RATE_HZ / fps) as usize; // 1600 samples = 33.33 ms
        let mut audio_cursor = 0u64;

        // Phase 1: 6 active bright frames + loud 440 Hz audio (0..200 ms).
        for f in 0..6i64 {
            recorder
                .write_video_frame(&bright_frame, f * frame_dur, frame_dur, None)
                .unwrap();
            let tone = make_tone(audio_cursor as usize, samples_per_frame);
            recorder.write_audio_pcm(audio_cursor, &tone).unwrap();
            audio_cursor += samples_per_frame as u64;
        }

        // Phase 2: Enter ProtectedPaused for 12 frames (200..600 ms).
        // Pass bright pixels and loud audio to prove hard privacy zeroing blocks both!
        recorder.set_protected_paused(true);
        assert!(recorder.is_protected_paused());
        for f in 6..18i64 {
            recorder
                .write_video_frame(&bright_frame, f * frame_dur, frame_dur, None)
                .unwrap();
            let forbidden_tone = make_tone(audio_cursor as usize, samples_per_frame);
            recorder
                .write_audio_pcm(audio_cursor, &forbidden_tone)
                .unwrap();
            audio_cursor += samples_per_frame as u64;
        }

        // Phase 3: Resume active recording for 6 frames (600..800 ms).
        recorder.set_protected_paused(false);
        assert!(!recorder.is_protected_paused());
        for f in 18..24i64 {
            recorder
                .write_video_frame(&bright_frame, f * frame_dur, frame_dur, None)
                .unwrap();
            let tone = make_tone(audio_cursor as usize, samples_per_frame);
            recorder.write_audio_pcm(audio_cursor, &tone).unwrap();
            audio_cursor += samples_per_frame as u64;
        }

        let outcome = recorder
            .finish()
            .expect("MP4 finalize + AAC mux must succeed");
        assert!(outcome.has_audio, "AAC audio track must be muxed cleanly");
        assert_eq!(outcome.frames_written, 24);
        assert_eq!(outcome.protected_black_keyframes, 12);
        assert_eq!(
            outcome.protected_silence_samples,
            (12 * samples_per_frame) as u64
        );

        let bytes = fs::read(&mp4_path).unwrap();
        assert!(bytes.len() > 1024, "MP4 output must be non-trivial");
        assert!(
            bytes.windows(4).any(|w| w == b"ftyp"),
            "MP4 must contain ISO BMFF ftyp box"
        );
        assert!(
            bytes.windows(4).any(|w| w == b"moov"),
            "MP4 must contain finalized moov atom"
        );

        // Native Media Foundation decode inspection!
        let inspection =
            inspect_mp4_tracks(&mp4_path).expect("IMFSourceReader decode must succeed");
        assert!(inspection.has_video);
        assert!(inspection.has_audio);
        assert!(
            inspection.video_frames.len() >= 20,
            "expected decoded H.264 frames, got {}",
            inspection.video_frames.len()
        );

        // Verify bright active frame at start, pure-black CleanPoint keyframe in protected span,
        // and bright resumed frame at end.
        let active_start = &inspection.video_frames[1];
        assert!(
            active_start.mean_luma_channel > 150,
            "active start frame should decode bright, got {}",
            active_start.mean_luma_channel
        );

        let protected_frames: Vec<&DecodedVideoFrameInfo> = inspection
            .video_frames
            .iter()
            .filter(|f| f.pts_100ns >= 6 * frame_dur && f.pts_100ns < 18 * frame_dur)
            .collect();
        assert!(
            !protected_frames.is_empty(),
            "must decode frames inside ProtectedPaused window"
        );
        assert!(
            protected_frames.iter().all(|f| f.mean_luma_channel <= 16),
            "every ProtectedPaused frame must decode black: {protected_frames:?}"
        );
        assert!(
            protected_frames.iter().any(|f| f.clean_point),
            "ProtectedPaused interval must contain an explicit CleanPoint keyframe: {protected_frames:?}"
        );

        let resumed_end = inspection.video_frames.last().unwrap();
        assert!(
            resumed_end.mean_luma_channel > 150,
            "resumed frame should decode bright again, got {}",
            resumed_end.mean_luma_channel
        );

        // Verify audio chunks: active audio is loud (> 1500), while middle of ProtectedPaused
        // (well inside the AAC frame window: 300..520 ms) decodes silent (< 128).
        let active_peak = inspection
            .audio_chunks
            .iter()
            .filter(|c| c.pts_100ns < 180 * 10_000)
            .map(|c| c.peak_abs)
            .max()
            .unwrap_or(0);
        assert!(
            active_peak > 1_500,
            "active AAC audio should decode loud tone, got peak {active_peak}"
        );
        let protected_mid_chunks: Vec<&DecodedAudioChunkInfo> = inspection
            .audio_chunks
            .iter()
            .filter(|c| c.pts_100ns >= 300 * 10_000 && c.pts_100ns <= 500 * 10_000)
            .collect();
        assert!(
            !protected_mid_chunks.is_empty(),
            "must decode AAC chunks inside ProtectedPaused span"
        );
        for chunk in &protected_mid_chunks {
            assert!(
                chunk.peak_abs <= 128,
                "ProtectedPaused AAC chunk must decode silent, got {chunk:?}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn mp4_recorder_drop_without_finish_releases_com_before_mf_shutdown() {
        let dir =
            std::env::temp_dir().join(format!("skystrike_rec_early_drop_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mp4_path = dir.join("early_drop.mp4");
        let recorder = Mp4Recorder::open(
            mp4_path,
            Mp4RecorderConfig {
                area: CaptureRect {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 64,
                },
                fps: 30,
                prefer_hardware: false,
                bitrate_bps: Some(500_000),
            },
        )
        .expect("Media Foundation recorder must open cleanly");
        // Intentionally drop WITHOUT calling finish() to verify LIFO COM -> MFShutdown -> FreeLibrary -> CoUninitialize drop order.
        drop(recorder);
        let _ = fs::remove_dir_all(&dir);
    }
}
