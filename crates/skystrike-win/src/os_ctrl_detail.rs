//! Clean-room pure-Rust port of OpenSky's `app/controls/detail.js`.
//!
//! Binds a captured screen frame to a specific display topology, review generation, and single-use
//! observation guard shared between action execution (`act`) and close-up `zoom` inspection:
//! - [`resize_target_dimensions`], [`jpeg_data_url`], [`jpeg_data_url_with_encoder`], and
//!   [`compositor_detail`] / [`compositor_detail_with_encoder`] scale overview frames (`78`, max
//!   edge `1440 px`) and inward-snapped close-up crops (`92`, max edge `1440 px`) into inline
//!   `data:image/jpeg;base64,...` data URLs.
//! - [`display_key`] delegates to [`DisplayKeyInfo::display_key`] for the canonical
//!   `id/scaleFactor/rotation/x/y/width/height` identity string.
//! - [`bind_screen`] returns a [`BoundScreen`] whose [`BoundScreen::act`] and [`BoundScreen::zoom`]
//!   methods share a single one-use observation token (`AtomicBool`) so a late close-up request can
//!   never reuse a newer screen, even one with identical pixels.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};

use thiserror::Error;

use crate::WinError;
use crate::os_screen_sample::{
    DisplayKeyInfo, MilliBox, RenderedSample, SampleFrame, ScreenSampleError, detail_rect,
    draw_screen_dimensions, encode_sample_jpeg,
};
use crate::os_zoom::{
    CropRegion, DisplayBounds, MAX_CLOSEUP_EDGE_PX, ModelStep, PAUSED_TARGET_CHANGED,
    WrongCloseupKind, ZoomBox, ZoomError, ZoomShot, downscale_bgra_max_edge, encode_jpeg_data_url,
    valid_region,
};

/// Standard pause message emitted when the bound frame, display, or review state changed.
pub const TARGET_CHANGED: &str = PAUSED_TARGET_CHANGED;

/// Default JPEG quality (`78`) used for overview frames (`jpeg(img, quality = 78, edge = 1440)`).
pub const DEFAULT_JPEG_QUALITY: u8 = 78;

/// High-detail JPEG quality (`92`) used for close-up crops (`compositorDetail`).
pub const DETAIL_JPEG_QUALITY: u8 = 92;

/// Default maximum longer-edge dimension (`1440 px`) for encoded overview and close-up frames.
pub const DEFAULT_MAX_EDGE_PX: u32 = MAX_CLOSEUP_EDGE_PX;

/// Errors returned by detail frame encoding and [`BoundScreen`] operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DetailError {
    /// Bound observation was already consumed, invalidated, or the display/review state changed.
    #[error("{TARGET_CHANGED}")]
    TargetChanged,
    /// Target area pixels changed between the bound overview frame and the newly captured zoom
    /// shot (`Object.assign(Error(changed), { outdated: true })`).
    #[error("{TARGET_CHANGED}")]
    OutdatedTarget,
    /// Requested zoom or crop region failed validation.
    #[error("Invalid region")]
    InvalidRegion,
    /// Frame resize or JPEG encoding failed.
    #[error("JPEG encoding failed: {0}")]
    EncodeFailed(String),
    /// Downstream action or media capture failure.
    #[error("{0}")]
    ActionFailed(String),
}

impl DetailError {
    /// Returns `true` when this error marks an outdated close-up (`error.outdated === true`).
    #[inline]
    pub const fn is_outdated(&self) -> bool {
        matches!(self, Self::OutdatedTarget)
    }

    /// Returns `true` for both [`Self::TargetChanged`] and [`Self::OutdatedTarget`].
    #[inline]
    pub const fn is_target_changed(&self) -> bool {
        matches!(self, Self::TargetChanged | Self::OutdatedTarget)
    }
}

impl From<DetailError> for WinError {
    fn from(err: DetailError) -> Self {
        match err {
            DetailError::TargetChanged | DetailError::OutdatedTarget => {
                WinError::Aborted(err.to_string())
            }
            DetailError::InvalidRegion
            | DetailError::EncodeFailed(_)
            | DetailError::ActionFailed(_) => WinError::Os(err.to_string()),
        }
    }
}

impl From<DetailError> for ZoomError {
    fn from(err: DetailError) -> Self {
        match err {
            DetailError::TargetChanged => ZoomError::TargetChanged,
            DetailError::OutdatedTarget => ZoomError::OutdatedCloseup(TARGET_CHANGED.to_string()),
            DetailError::InvalidRegion => ZoomError::InvalidCloseup(WrongCloseupKind::Shape),
            DetailError::EncodeFailed(msg) | DetailError::ActionFailed(msg) => {
                ZoomError::Client(msg)
            }
        }
    }
}

impl From<ScreenSampleError> for DetailError {
    fn from(err: ScreenSampleError) -> Self {
        match err {
            ScreenSampleError::InvalidRegion => DetailError::InvalidRegion,
            ScreenSampleError::TargetChanged => DetailError::TargetChanged,
            ScreenSampleError::InvalidDimensions(msg) | ScreenSampleError::EncodeFailed(msg) => {
                DetailError::EncodeFailed(msg)
            }
            ScreenSampleError::MissingScreenImage => DetailError::EncodeFailed(err.to_string()),
        }
    }
}

/// Overview frame, close-up crop, and exact inward-snapped region produced by
/// [`compositor_detail`] / [`compositor_detail_with_encoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompositorDetail {
    /// Inline JPEG data URL of the full frame (`quality = 78`, `max_edge = 1440`).
    pub frame: String,
    /// Inline JPEG data URL of the cropped detail region (`quality = 92`, `max_edge = 1440`).
    pub image: String,
    /// Exact normalized `0.0..=1000.0` region matching the inward-snapped crop pixels.
    pub region: CropRegion,
}

/// Formats the canonical OpenSky display identity key `id/scaleFactor/rotation/x/y/width/height`.
#[inline]
pub fn display_key(info: &DisplayKeyInfo) -> String {
    info.display_key()
}

/// Computes target `(width, height)` after capping the longer edge at `edge` pixels while
/// preserving aspect ratio (`width >= height ? { width: edge } : { height: edge }`).
pub fn resize_target_dimensions(
    width: u32,
    height: u32,
    edge: u32,
) -> Result<(u32, u32), DetailError> {
    draw_screen_dimensions(width, height, edge).map_err(DetailError::from)
}

/// Downscales `img` if its longer edge exceeds `edge`, encodes it to JPEG via `encoder`, and
/// wraps the result in a `data:image/jpeg;base64,...` data URL.
pub fn jpeg_data_url_with_encoder<E>(
    img: &SampleFrame,
    quality: u8,
    edge: u32,
    encoder: E,
) -> Result<String, DetailError>
where
    E: FnOnce(&SampleFrame, u8) -> Result<Vec<u8>, String>,
{
    if edge == 0 {
        return Err(DetailError::EncodeFailed(
            "max edge must be non-zero".into(),
        ));
    }
    let expected = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| DetailError::EncodeFailed("frame byte size overflow".into()))?;
    if img.width == 0 || img.height == 0 || img.bgra.len() != expected {
        return Err(DetailError::EncodeFailed(
            "invalid image dimensions or BGRA buffer length".into(),
        ));
    }

    let clamped_quality = quality.clamp(1, 100);
    let owned;
    let target = if img.width.max(img.height) > edge {
        let (bgra, width, height) = downscale_bgra_max_edge(&img.bgra, img.width, img.height, edge)
            .map_err(|e| DetailError::EncodeFailed(e.to_string()))?;
        owned = SampleFrame {
            width,
            height,
            bgra,
        };
        &owned
    } else {
        img
    };

    let bytes = encoder(target, clamped_quality).map_err(DetailError::EncodeFailed)?;
    encode_jpeg_data_url(&bytes).map_err(|_| DetailError::EncodeFailed("empty JPEG output".into()))
}

/// Downscales `img` to `edge` and encodes it using WIC (`encode_sample_jpeg`) as a
/// `data:image/jpeg;base64,...` data URL.
pub fn jpeg_data_url(img: &SampleFrame, quality: u8, edge: u32) -> Result<String, DetailError> {
    jpeg_data_url_with_encoder(img, quality, edge, |frame, q| {
        let sample = RenderedSample {
            frame: frame.clone(),
            digest: 0,
            jpeg_quality: f32::from(q) / 100.0,
            detail: q >= DETAIL_JPEG_QUALITY,
        };
        encode_sample_jpeg(&sample).map_err(|e| e.to_string())
    })
}

/// Encodes `img` using OpenSky's default overview parameters (`quality = 78`, `edge = 1440`).
pub fn jpeg_default(img: &SampleFrame) -> Result<String, DetailError> {
    jpeg_data_url(img, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_EDGE_PX)
}

/// Produces the paired overview (`quality = 78`) and inward-snapped close-up (`quality = 92`)
/// data URLs from a single compositor frame using a caller-supplied JPEG encoder.
pub fn compositor_detail_with_encoder<E>(
    img: &SampleFrame,
    box_region: MilliBox,
    mut encoder: E,
) -> Result<CompositorDetail, DetailError>
where
    E: FnMut(&SampleFrame, u8) -> Result<Vec<u8>, String>,
{
    let detail = detail_rect(img.width, img.height, box_region)?;
    let cropped = img.crop(detail.rect)?;
    let frame =
        jpeg_data_url_with_encoder(img, DEFAULT_JPEG_QUALITY, DEFAULT_MAX_EDGE_PX, |f, q| {
            encoder(f, q)
        })?;
    let image = jpeg_data_url_with_encoder(
        &cropped,
        DETAIL_JPEG_QUALITY,
        DEFAULT_MAX_EDGE_PX,
        |f, q| encoder(f, q),
    )?;
    Ok(CompositorDetail {
        frame,
        image,
        region: CropRegion {
            x: detail.region.x,
            y: detail.region.y,
            w: detail.region.w,
            h: detail.region.h,
        },
    })
}

/// Produces the paired overview (`quality = 78`) and inward-snapped close-up (`quality = 92`)
/// data URLs from a single compositor frame using WIC JPEG encoding.
pub fn compositor_detail(
    img: &SampleFrame,
    box_region: MilliBox,
) -> Result<CompositorDetail, DetailError> {
    compositor_detail_with_encoder(img, box_region, |frame, q| {
        let sample = RenderedSample {
            frame: frame.clone(),
            digest: 0,
            jpeg_quality: f32::from(q) / 100.0,
            detail: q >= DETAIL_JPEG_QUALITY,
        };
        encode_sample_jpeg(&sample).map_err(|e| e.to_string())
    })
}

/// Host capabilities injected into [`bind_screen`], mirroring the dependencies passed to
/// `bindScreen(frame, { guard, act, shared, display, reviewing, reviewCount, media, patchMatches })`.
pub trait DetailHost {
    /// Snapshot of physical input state captured before awaiting close-up media.
    type Hands;
    /// Output returned by [`Self::act`].
    type ActOutput;

    /// Verifies that `frame` is still the current observation allowed by the input guard.
    fn ensure_current(&self, frame: &str) -> Result<(), DetailError>;

    /// Returns the currently shared display topology.
    fn shared_display(&self) -> DisplayKeyInfo;

    /// Returns `true` while a user-approval review is active.
    fn reviewing(&self) -> bool;

    /// Returns the monotonic review counter snapshot used to detect reviews that started and ended
    /// while a close-up request was in flight.
    fn review_count(&self) -> u64;

    /// Snapshots the user's current input state before awaiting [`Self::media_zoom`].
    fn hands(&self) -> Self::Hands;

    /// Records the newly verified overview frame and its pre-capture `hands` snapshot.
    fn saw(&self, frame: &str, hands: Self::Hands);

    /// Returns `true` if `zoom_box` still matches between `frame` and `next_frame` for a
    /// non-mutating `{ action: "wait" }` verification.
    fn patch_matches(&self, frame: &str, next_frame: &str, zoom_box: ZoomBox) -> bool;

    /// Executes `steps` with `local_only = false`, invoking `check` before mutating desktop state.
    fn act(
        &self,
        steps: &[ModelStep],
        local_only: bool,
        check: &dyn Fn() -> Result<(), DetailError>,
    ) -> Result<Self::ActOutput, DetailError>;

    /// Captures a fresh close-up zoom shot for `zoom_box` (`media("zoom", box)`).
    fn media_zoom(&self, zoom_box: ZoomBox) -> impl Future<Output = Result<ZoomShot, DetailError>>;
}

/// One-use screen binding returned by [`bind_screen`].
///
/// Both [`Self::act`] and [`Self::zoom`] consume the same `AtomicBool` observation flag so a late
/// close-up request can never access a newer screen, even one with identical pixels.
pub struct BoundScreen<H> {
    frame: String,
    display: DisplayKeyInfo,
    display_key: String,
    reviews: u64,
    consumed: AtomicBool,
    host: H,
}

impl<H: DetailHost> BoundScreen<H> {
    /// Returns the bound overview frame data URL.
    #[inline]
    pub fn frame(&self) -> &str {
        &self.frame
    }

    /// Returns the display topology that produced [`Self::frame`].
    #[inline]
    pub const fn display(&self) -> &DisplayKeyInfo {
        &self.display
    }

    /// Returns the canonical display key captured when binding.
    #[inline]
    pub fn display_key(&self) -> &str {
        &self.display_key
    }

    /// Returns the review generation captured when binding.
    #[inline]
    pub const fn review_count(&self) -> u64 {
        self.reviews
    }

    /// Returns `true` once either [`Self::act`] or [`Self::zoom`] has consumed this binding.
    #[inline]
    pub fn is_consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    /// Consumes the single-use observation token.
    #[inline]
    fn consume(&self) -> Result<(), DetailError> {
        if self.consumed.swap(true, Ordering::AcqRel) {
            Err(DetailError::TargetChanged)
        } else {
            Ok(())
        }
    }

    /// Verifies that the guard still considers `frame` current and the shared display key matches.
    fn ensure_display(&self) -> Result<(), DetailError> {
        self.host.ensure_current(&self.frame)?;
        if display_key(&self.host.shared_display()) != self.display_key {
            return Err(DetailError::TargetChanged);
        }
        Ok(())
    }

    /// Verifies display continuity and that no review is active or occurred since binding.
    fn ensure_zoom_ready(&self) -> Result<(), DetailError> {
        self.ensure_display()?;
        if self.host.reviewing() || self.host.review_count() != self.reviews {
            return Err(DetailError::TargetChanged);
        }
        Ok(())
    }

    /// Consumes the one-use observation and dispatches `steps` via `host.act(steps, false, &check)`.
    pub fn act(&self, steps: &[ModelStep]) -> Result<H::ActOutput, DetailError> {
        self.consume()?;
        let check = || self.ensure_display();
        check()?;
        self.host.act(steps, false, &check)
    }

    /// Consumes the one-use observation and captures a verified close-up zoom shot.
    ///
    /// Checks display identity and review generation both before and after awaiting
    /// [`DetailHost::media_zoom`], rejects invalid regions, verifies `shot.image` is non-empty,
    /// returns [`DetailError::OutdatedTarget`] if `patch_matches` fails, records `guard.saw`, and
    /// stamps the bound display's `{ width, height }` onto the returned [`ZoomShot`].
    pub async fn zoom(&self, zoom_box: ZoomBox) -> Result<ZoomShot, DetailError> {
        self.consume()?;
        self.ensure_zoom_ready()?;
        if !valid_region(&zoom_box) {
            return Err(DetailError::InvalidRegion);
        }
        let hands = self.host.hands();
        let mut shot = self.host.media_zoom(zoom_box).await?;
        self.ensure_zoom_ready()?;
        if shot.image.is_empty() {
            return Err(DetailError::TargetChanged);
        }
        if !self.host.patch_matches(&self.frame, &shot.frame, zoom_box) {
            return Err(DetailError::OutdatedTarget);
        }
        self.host.saw(&shot.frame, hands);
        shot.bounds = Some(DisplayBounds::new(self.display.width, self.display.height));
        Ok(shot)
    }
}

/// Binds `frame` and an optional captured `display` (defaulting to `host.shared_display()`) into a
/// single-use [`BoundScreen`] guarding both action execution and close-up `zoom`.
pub fn bind_screen<H: DetailHost>(
    frame: impl Into<String>,
    display: Option<DisplayKeyInfo>,
    host: H,
) -> BoundScreen<H> {
    let display = display.unwrap_or_else(|| host.shared_display());
    let key = display_key(&display);
    let reviews = host.review_count();
    BoundScreen {
        frame: frame.into(),
        display,
        display_key: key,
        reviews,
        consumed: AtomicBool::new(false),
        host,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn display(
        id: i64,
        scale_milli: u32,
        rotation: u32,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> DisplayKeyInfo {
        DisplayKeyInfo {
            id,
            scale_factor_milli: scale_milli,
            rotation_deg: rotation,
            x,
            y,
            width: w,
            height: h,
        }
    }

    fn noop_waker() -> Waker {
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        fn noop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        // SAFETY: vtable functions never dereference the null data pointer.
        unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
    }

    fn poll_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = Box::pin(fut);
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("expected test future to complete immediately"),
        }
    }

    fn sample_shot(frame: &str, image: &str) -> ZoomShot {
        ZoomShot {
            frame: frame.to_string(),
            image: image.to_string(),
            region: CropRegion {
                x: 100.0,
                y: 200.0,
                w: 300.0,
                h: 250.0,
            },
            bounds: Some(DisplayBounds::new(999, 888)),
        }
    }

    type MutateAfterMediaCb = Box<dyn Fn(&MockState)>;

    struct MockState {
        current_ok: Cell<bool>,
        shared: Cell<DisplayKeyInfo>,
        reviewing: Cell<bool>,
        review_count: Cell<u64>,
        hands_token: Cell<u64>,
        patch_ok: Cell<bool>,
        act_local_only: RefCell<Vec<bool>>,
        act_check_twice: Cell<bool>,
        saw_log: RefCell<Vec<(String, u64)>>,
        media_calls: Cell<usize>,
        media_result: RefCell<Result<ZoomShot, DetailError>>,
        mutate_after_media: RefCell<Option<MutateAfterMediaCb>>,
    }

    impl MockState {
        fn new(d: DisplayKeyInfo) -> Rc<Self> {
            Rc::new(Self {
                current_ok: Cell::new(true),
                shared: Cell::new(d),
                reviewing: Cell::new(false),
                review_count: Cell::new(0),
                hands_token: Cell::new(42),
                patch_ok: Cell::new(true),
                act_local_only: RefCell::new(Vec::new()),
                act_check_twice: Cell::new(false),
                saw_log: RefCell::new(Vec::new()),
                media_calls: Cell::new(0),
                media_result: RefCell::new(Ok(sample_shot(
                    "data:image/jpeg;base64,BBBB",
                    "data:image/jpeg;base64,CCCC",
                ))),
                mutate_after_media: RefCell::new(None),
            })
        }
    }

    struct MockHost {
        state: Rc<MockState>,
    }

    impl DetailHost for MockHost {
        type Hands = u64;
        type ActOutput = usize;

        fn ensure_current(&self, _frame: &str) -> Result<(), DetailError> {
            if self.state.current_ok.get() {
                Ok(())
            } else {
                Err(DetailError::TargetChanged)
            }
        }

        fn shared_display(&self) -> DisplayKeyInfo {
            self.state.shared.get()
        }

        fn reviewing(&self) -> bool {
            self.state.reviewing.get()
        }

        fn review_count(&self) -> u64 {
            self.state.review_count.get()
        }

        fn hands(&self) -> Self::Hands {
            self.state.hands_token.get()
        }

        fn saw(&self, frame: &str, hands: Self::Hands) {
            self.state
                .saw_log
                .borrow_mut()
                .push((frame.to_string(), hands));
        }

        fn patch_matches(&self, _frame: &str, _next_frame: &str, _zoom_box: ZoomBox) -> bool {
            self.state.patch_ok.get()
        }

        fn act(
            &self,
            steps: &[ModelStep],
            local_only: bool,
            check: &dyn Fn() -> Result<(), DetailError>,
        ) -> Result<Self::ActOutput, DetailError> {
            self.state.act_local_only.borrow_mut().push(local_only);
            if self.state.act_check_twice.get() {
                check()?;
            }
            Ok(steps.len())
        }

        fn media_zoom(
            &self,
            _zoom_box: ZoomBox,
        ) -> impl Future<Output = Result<ZoomShot, DetailError>> {
            self.state.media_calls.set(self.state.media_calls.get() + 1);
            let res = self.state.media_result.borrow().clone();
            if let Some(hook) = self.state.mutate_after_media.borrow_mut().take() {
                hook(&self.state);
            }
            async move { res }
        }
    }

    fn valid_box() -> ZoomBox {
        ZoomBox {
            x: 100,
            y: 200,
            w: 300,
            h: 250,
        }
    }

    #[test]
    fn display_key_matches_opensky_format() {
        let d = display(7, 1500, 90, -1920, 0, 1920, 1080);
        assert_eq!(display_key(&d), "7/1.5/90/-1920/0/1920/1080");
        let d_int = display(1, 2000, 0, 0, 0, 2560, 1440);
        assert_eq!(display_key(&d_int), "1/2/0/0/0/2560/1440");
    }

    #[test]
    fn resize_dimensions_caps_longer_edge_only() {
        assert_eq!(
            resize_target_dimensions(1200, 800, 1440).unwrap(),
            (1200, 800)
        );
        assert_eq!(
            resize_target_dimensions(2880, 1620, 1440).unwrap(),
            (1440, 810)
        );
        assert_eq!(
            resize_target_dimensions(1080, 2160, 1440).unwrap(),
            (720, 1440)
        );
        assert!(resize_target_dimensions(100, 100, 0).is_err());
    }

    #[test]
    fn jpeg_data_url_downscales_and_clamps_quality() {
        let frame = SampleFrame::solid(2000, 1000, [10, 20, 30, 255]).unwrap();
        let seen = RefCell::new((0u32, 0u32, 0u8));
        let url = jpeg_data_url_with_encoder(&frame, 78, 1000, |img, q| {
            *seen.borrow_mut() = (img.width, img.height, q);
            Ok(vec![0xFF, 0xD8, 0xFF, 0xD9])
        })
        .unwrap();
        assert_eq!(*seen.borrow(), (1000, 500, 78));
        assert_eq!(url, "data:image/jpeg;base64,/9j/2Q==");
    }

    #[test]
    fn jpeg_data_url_rejects_empty_encoded_bytes() {
        let frame = SampleFrame::solid(8, 8, [0, 0, 0, 255]).unwrap();
        let err = jpeg_data_url_with_encoder(&frame, 78, 1440, |_, _| Ok(Vec::new())).unwrap_err();
        assert!(matches!(err, DetailError::EncodeFailed(_)));
    }

    #[test]
    fn compositor_detail_encodes_overview_78_and_crop_92() {
        let frame = SampleFrame::solid(1000, 500, [40, 50, 60, 255]).unwrap();
        let calls = RefCell::new(Vec::<(u32, u32, u8)>::new());
        let box_region = MilliBox::new(100.5, 200.5, 300.0, 200.0);

        let detail = compositor_detail_with_encoder(&frame, box_region, |img, q| {
            calls.borrow_mut().push((img.width, img.height, q));
            Ok(vec![q, 1, 2])
        })
        .unwrap();

        let recorded = calls.borrow();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0], (1000, 500, DEFAULT_JPEG_QUALITY));
        // x: ceil(100.5)=101, right: floor(400.5)=400 -> w=299
        // y: ceil(100.25)=101, bottom: floor(200.25)=200 -> h=99
        assert_eq!(recorded[1], (299, 99, DETAIL_JPEG_QUALITY));
        assert!(detail.frame.starts_with("data:image/jpeg;base64,"));
        assert!(detail.image.starts_with("data:image/jpeg;base64,"));
        assert!((detail.region.x - 101.0).abs() < 1e-9);
        assert!((detail.region.w - 299.0).abs() < 1e-9);
        assert!((detail.region.y - 202.0).abs() < 1e-9);
        assert!((detail.region.h - 198.0).abs() < 1e-9);
    }

    #[test]
    fn act_passes_false_local_only_and_consumes_shared_binding() {
        let d = display(1, 1000, 0, 0, 0, 1920, 1080);
        let state = MockState::new(d);
        state.act_check_twice.set(true);
        let bound = bind_screen(
            "frame-1",
            None,
            MockHost {
                state: state.clone(),
            },
        );

        let out = bound.act(&[ModelStep::wait()]).unwrap();
        assert_eq!(out, 1);
        assert_eq!(*state.act_local_only.borrow(), vec![false]);
        assert!(bound.is_consumed());

        // Same one-use observation blocks a subsequent zoom or act.
        assert_eq!(
            poll_ready(bound.zoom(valid_box())),
            Err(DetailError::TargetChanged)
        );
        assert_eq!(
            bound.act(&[ModelStep::wait()]),
            Err(DetailError::TargetChanged)
        );
        assert_eq!(state.media_calls.get(), 0);
    }

    #[test]
    fn act_succeeds_even_when_reviewing_but_rejects_display_switch() {
        let d1 = display(1, 1000, 0, 0, 0, 1920, 1080);
        let d2 = display(2, 1000, 0, 1920, 0, 1920, 1080);
        let state = MockState::new(d1);
        state.reviewing.set(true);
        let bound_ok = bind_screen(
            "frame-1",
            Some(d1),
            MockHost {
                state: state.clone(),
            },
        );
        assert_eq!(bound_ok.act(&[ModelStep::wait()]), Ok(1));

        let state2 = MockState::new(d1);
        let bound_moved = bind_screen(
            "frame-2",
            Some(d1),
            MockHost {
                state: state2.clone(),
            },
        );
        state2.shared.set(d2);
        assert_eq!(
            bound_moved.act(&[ModelStep::wait()]),
            Err(DetailError::TargetChanged)
        );
    }

    #[test]
    fn zoom_succeeds_records_saw_and_overwrites_bounds_from_bound_display() {
        let d = display(3, 1250, 0, 0, 0, 1536, 864);
        let state = MockState::new(d);
        let bound = bind_screen(
            "frame-1",
            Some(d),
            MockHost {
                state: state.clone(),
            },
        );

        let shot = poll_ready(bound.zoom(valid_box())).unwrap();
        assert_eq!(shot.bounds, Some(DisplayBounds::new(1536, 864)));
        assert_eq!(
            *state.saw_log.borrow(),
            vec![("data:image/jpeg;base64,BBBB".to_string(), 42)]
        );
        assert!(bound.is_consumed());
        // Follow-up act cannot reuse the observation consumed by zoom.
        assert_eq!(
            bound.act(&[ModelStep::wait()]),
            Err(DetailError::TargetChanged)
        );
    }

    #[test]
    fn zoom_rejects_invalid_region_after_consuming_observation() {
        let d = display(1, 1000, 0, 0, 0, 1920, 1080);
        let state = MockState::new(d);
        let bound = bind_screen(
            "frame-1",
            None,
            MockHost {
                state: state.clone(),
            },
        );

        let tiny = ZoomBox {
            x: 10,
            y: 10,
            w: 5,
            h: 50,
        };
        assert_eq!(
            poll_ready(bound.zoom(tiny)),
            Err(DetailError::InvalidRegion)
        );
        assert!(bound.is_consumed());
        assert_eq!(state.media_calls.get(), 0);
    }

    #[test]
    fn zoom_rejects_review_active_or_review_count_change_before_and_after_media() {
        let d = display(1, 1000, 0, 0, 0, 1920, 1080);

        // Active review before capture.
        let s1 = MockState::new(d);
        s1.reviewing.set(true);
        let b1 = bind_screen("f", None, MockHost { state: s1.clone() });
        assert_eq!(
            poll_ready(b1.zoom(valid_box())),
            Err(DetailError::TargetChanged)
        );
        assert_eq!(s1.media_calls.get(), 0);

        // Review started and finished while awaiting media (reviewing == false, count incremented).
        let s2 = MockState::new(d);
        *s2.mutate_after_media.borrow_mut() = Some(Box::new(|st| {
            st.review_count.set(st.review_count.get() + 1);
        }));
        let b2 = bind_screen("f", None, MockHost { state: s2.clone() });
        assert_eq!(
            poll_ready(b2.zoom(valid_box())),
            Err(DetailError::TargetChanged)
        );
        assert_eq!(s2.media_calls.get(), 1);
        assert!(s2.saw_log.borrow().is_empty());
    }

    #[test]
    fn zoom_rejects_display_change_during_media_capture() {
        let d1 = display(1, 1000, 0, 0, 0, 1920, 1080);
        let d2 = display(1, 1250, 0, 0, 0, 1920, 1080);
        let state = MockState::new(d1);
        *state.mutate_after_media.borrow_mut() = Some(Box::new(move |st| {
            st.shared.set(d2);
        }));
        let bound = bind_screen(
            "f",
            Some(d1),
            MockHost {
                state: state.clone(),
            },
        );
        assert_eq!(
            poll_ready(bound.zoom(valid_box())),
            Err(DetailError::TargetChanged)
        );
        assert!(state.saw_log.borrow().is_empty());
    }

    #[test]
    fn zoom_rejects_missing_image_and_marks_patch_mismatch_outdated() {
        let d = display(1, 1000, 0, 0, 0, 1920, 1080);

        let s_empty = MockState::new(d);
        *s_empty.media_result.borrow_mut() = Ok(sample_shot("data:image/jpeg;base64,BBBB", ""));
        let b_empty = bind_screen(
            "f",
            None,
            MockHost {
                state: s_empty.clone(),
            },
        );
        let err = poll_ready(b_empty.zoom(valid_box())).unwrap_err();
        assert_eq!(err, DetailError::TargetChanged);
        assert!(!err.is_outdated());
        assert!(s_empty.saw_log.borrow().is_empty());

        let s_diff = MockState::new(d);
        s_diff.patch_ok.set(false);
        let b_diff = bind_screen(
            "f",
            None,
            MockHost {
                state: s_diff.clone(),
            },
        );
        let err = poll_ready(b_diff.zoom(valid_box())).unwrap_err();
        assert_eq!(err, DetailError::OutdatedTarget);
        assert!(err.is_outdated());
        assert!(err.is_target_changed());
        assert_eq!(err.to_string(), TARGET_CHANGED);
        assert!(s_diff.saw_log.borrow().is_empty());
        let zoom_err: ZoomError = err.into();
        assert!(zoom_err.is_outdated());
    }
}
