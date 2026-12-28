//! Native `Windows.Graphics.Capture` screen/window capture and WIC JPEG encoder.
//!
//! Clean-room Rust 2024 port of Freefall's `win/capture.rs` and `win/jpeg.rs`
//! integrated with `skystrike_core::ff_c_session::Capture`,
//! `skystrike_core::ff_c_privacy::black_out`, `crate::ff_win_frame`, and
//! `crate::ff_win_winlist`.
//!
//! - **Full screen** (default): one persistent `GraphicsCaptureItem` per chosen
//!   monitor, cropped to `CapturePlan::region` with pre- and post-grab password
//!   manager black-out.
//! - **Private mode** (opt-in): one persistent `GraphicsCaptureItem` per
//!   top-level window of the bound `(pid, start_time)` app instance, composited
//!   bottom-to-top onto opaque black. Missing windows or mid-read ownership
//!   changes fail closed (never falling back to the full monitor).
//! - **Persistent sessions**: streams stay open between frames so Windows keeps
//!   its yellow capture border visible for the full run.
//! - **WIC JPEG**: encodes 24-bit BGR scanlines directly through the built-in
//!   Windows Imaging Component (`IWICImagingFactory`) at [`QUALITY`] (`0.7`)
//!   with zero third-party encoder dependencies.

use std::time::Duration;

use skystrike_core::ff_c_session::DisplayInfo;

/// Default WIC JPEG compression quality (matches the macOS client's frames).
pub const QUALITY: f32 = 0.7;

/// Maximum wait for the first frame of a newly opened or restarted capture stream.
pub const FIRST_FRAME_WAIT: Duration = Duration::from_secs(2);

/// Number of buffers in each free-threaded `Direct3D11CaptureFramePool`.
///
/// One frame waiting to be read, one being read, and one free for the next to
/// arrive in; with fewer, a frame arriving during a readback is dropped.
pub const FRAME_POOL_BUFFERS: i32 = 3;

/// Error returned when a capture stream emits no frame before its deadline.
pub const NO_FRAME: &str = "capture: Windows.Graphics.Capture sent no frame";

/// Windows `CapabilityAccessManager` capability checked before starting WGC.
pub const CONSENT_CAPABILITY: &str = "graphicsCaptureProgrammatic";

/// Computes the intersection of two `[x, y, width, height]` rectangles,
/// returning `None` when they do not overlap with positive area.
pub fn intersect_rect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// Returns `true` when a `ConsentStore` registry `Value` string explicitly
/// denies access (`"Deny"`, case-insensitive, whitespace trimmed).
pub fn consent_value_denied(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("Deny"))
}

/// Returns `true` when `bytes` begins with a valid JPEG Start-Of-Image marker
/// (`0xFF, 0xD8`) and has at least 4 bytes.
pub fn is_valid_jpeg_header(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[..2] == [0xFF, 0xD8]
}

/// Returns the stream-table key for a 1-based monitor display index (`-display`).
///
/// Negative keys reserve monitor streams in the same `HashMap<isize, Stream>`
/// that keys window streams by positive `HWND`.
pub fn monitor_stream_key(display: u32) -> isize {
    -(display as isize)
}

/// Sorts enumerated monitor records with the primary display first, then
/// left-to-right (`left`), then top-to-bottom (`top`).
pub fn sort_monitor_entries<T>(entries: &mut [(T, bool, [i32; 4])]) {
    entries.sort_by_key(|(_, primary, rect)| (!*primary, rect[0], rect[1]));
}

/// Converts sorted monitor rectangles (`[left, top, right, bottom]` in physical
/// pixels) into 1-based [`DisplayInfo`] entries.
///
/// Under per-monitor DPI awareness on Windows, points equal physical pixels so
/// `scale` is `1.0`.
pub fn build_display_infos(rects: &[[i32; 4]]) -> Vec<DisplayInfo> {
    rects
        .iter()
        .enumerate()
        .map(|(i, r)| DisplayInfo {
            id: i as u32 + 1,
            width_pt: f64::from(r[2] - r[0]),
            height_pt: f64::from(r[3] - r[1]),
            scale: 1.0,
            origin: [f64::from(r[0]), f64::from(r[1])],
        })
        .collect()
}

/// Returns `[x, y, width, height]` bounds for a 1-based display index, or
/// `None` if `display == 0` or out of range.
pub fn display_bounds_for(rects: &[[i32; 4]], display: u32) -> Option<[f64; 4]> {
    let r = rects.get(display.checked_sub(1)? as usize)?;
    Some([
        f64::from(r[0]),
        f64::from(r[1]),
        f64::from(r[2] - r[0]),
        f64::from(r[3] - r[1]),
    ])
}

/// Intersects each target window `(hwnd, full_rect)` in bottom-to-top paint
/// order with every permitted `keep` rectangle, yielding
/// `(hwnd, full_rect, keep_part)` triples.
pub fn select_private_window_parts(
    order: &[(isize, [f64; 4])],
    keep: &[[f64; 4]],
) -> Vec<(isize, [f64; 4], [f64; 4])> {
    let mut wanted = Vec::new();
    for &(hwnd, rect) in order {
        for &k in keep {
            if let Some(part) = intersect_rect(rect, k) {
                wanted.push((hwnd, rect, part));
            }
        }
    }
    wanted
}

/// Deduplicates window handles in paint order and identifies the main window
/// (the one with the largest bounding-box area).
pub fn unique_window_order(wanted: &[(isize, [f64; 4], [f64; 4])]) -> (Vec<isize>, Option<isize>) {
    let mut hwnds = Vec::new();
    for &(h, _, _) in wanted {
        if !hwnds.contains(&h) {
            hwnds.push(h);
        }
    }
    let main = wanted
        .iter()
        .max_by(|a, b| (a.1[2] * a.1[3]).total_cmp(&(b.1[2] * b.1[3])))
        .map(|w| w.0);
    (hwnds, main)
}

/// Computes the exact readable byte span of a mapped D3D11 staging texture.
///
/// D3D11 guarantees `row_pitch` bytes for every row except the last, which may
/// end immediately after its `width * 4` pixel bytes; never claim more than
/// `row_pitch * (height - 1) + width * 4`.
pub fn readback_byte_len(width: u32, height: u32, row_pitch: usize) -> Option<usize> {
    let row = (width as usize).checked_mul(4)?;
    if height == 0 || row == 0 || row_pitch < row {
        return None;
    }
    row_pitch.checked_mul(height as usize - 1)?.checked_add(row)
}

/// Returns `false` only when Windows records `"Deny"` for a privacy consent
/// capability under `CapabilityAccessManager\ConsentStore` (machine, user, or
/// user `NonPackaged`). Missing or unreadable values default to allowed.
pub fn consent_allows(capability: &str) -> bool {
    #[cfg(windows)]
    {
        win_impl::consent_allows_win(capability)
    }
    #[cfg(not(windows))]
    {
        let _ = capability;
        true
    }
}

#[cfg(windows)]
mod win_impl {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::mem::{ManuallyDrop, size_of};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use skystrike_core::ff_c_privacy::black_out;
    use skystrike_core::ff_c_session::{
        Capture, CapturePlan, DisplayInfo, Frame, TargetBinding, WindowInfo,
    };
    use windows::Foundation::TypedEventHandler;
    use windows::Graphics::Capture::{
        Direct3D11CaptureFrame, Direct3D11CaptureFramePool, GraphicsCaptureItem,
        GraphicsCaptureSession,
    };
    use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
    use windows::Graphics::DirectX::DirectXPixelFormat;
    use windows::Graphics::SizeInt32;
    use windows::Win32::Foundation::{HGLOBAL, HMODULE, HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
        D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::IDXGIDevice;
    use windows::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO,
    };
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat24bppBGR,
        IWICBitmapFrameEncode, IWICImagingFactory, WICBitmapEncoderNoCache,
    };
    use windows::Win32::System::Com::StructuredStorage::{
        CreateStreamOnHGlobal, IPropertyBag2, PROPBAG2,
    };
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, CoCreateInstance, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
    };
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows::Win32::System::RemoteDesktop::ProcessIdToSessionId;
    use windows::Win32::System::Threading::GetCurrentProcessId;
    use windows::Win32::System::Variant::{VARIANT, VARIANT_0, VARIANT_0_0, VARIANT_0_0_0, VT_R4};
    use windows::Win32::System::WinRT::Direct3D11::{
        CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
    };
    use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
    use windows::Win32::UI::WindowsAndMessaging::MONITORINFOF_PRIMARY;
    use windows::core::{BOOL, GUID, IInspectable, Interface, PCWSTR, PWSTR, w};

    use super::{
        CONSENT_CAPABILITY, FIRST_FRAME_WAIT, FRAME_POOL_BUFFERS, NO_FRAME, QUALITY,
        build_display_infos, consent_value_denied, display_bounds_for, is_valid_jpeg_header,
        monitor_stream_key, readback_byte_len, select_private_window_parts, sort_monitor_entries,
        unique_window_order,
    };
    use crate::ff_win_frame::{self, Bgra, WindowRead, to_bgr24};
    use crate::ff_win_winlist;

    const FORMAT: DirectXPixelFormat = DirectXPixelFormat::B8G8R8A8UIntNormalized;

    fn capture_err(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("capture: {what}: {e}")
    }

    fn jpeg_err(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("jpeg: {what}: {e}")
    }

    fn hwnd_from_raw(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    fn to_winlist_binding(target: TargetBinding) -> ff_win_winlist::TargetBinding {
        ff_win_winlist::TargetBinding {
            pid: target.pid,
            start_time: target.start_time,
        }
    }

    fn from_winlist_window(info: ff_win_winlist::WindowInfo) -> WindowInfo {
        WindowInfo {
            owner: TargetBinding {
                pid: info.owner.pid,
                start_time: info.owner.start_time,
            },
            rect: info.rect,
            on_screen: info.on_screen,
        }
    }

    /// Reads Windows `CapabilityAccessManager\ConsentStore` registry keys for
    /// `capability`, returning `false` only when `"Deny"` is explicitly stored.
    pub fn consent_allows_win(capability: &str) -> bool {
        let base = format!(
            "Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\{capability}"
        );
        let read = |root: HKEY, key: &str| -> Option<String> {
            let key_wide: Vec<u16> = key.encode_utf16().chain(std::iter::once(0)).collect();
            let mut buf = [0u16; 32];
            let mut len = (buf.len() * 2) as u32;
            // SAFETY: NUL-terminated UTF-16 subkey and valid stack output buffer.
            unsafe {
                RegGetValueW(
                    root,
                    PCWSTR(key_wide.as_ptr()),
                    w!("Value"),
                    RRF_RT_REG_SZ,
                    None,
                    Some(buf.as_mut_ptr().cast()),
                    Some(&mut len),
                )
            }
            .ok()
            .ok()?;
            let n = (len as usize / 2).saturating_sub(1).min(buf.len());
            Some(String::from_utf16_lossy(&buf[..n]))
        };
        let machine = read(HKEY_LOCAL_MACHINE, &base);
        let user = read(HKEY_CURRENT_USER, &base);
        let non_packaged = read(HKEY_CURRENT_USER, &format!("{base}\\NonPackaged"));
        !(consent_value_denied(machine.as_deref())
            || consent_value_denied(user.as_deref())
            || consent_value_denied(non_packaged.as_deref()))
    }

    /// JPEG encoder backed by the Windows Imaging Component (`IWICImagingFactory`).
    pub struct Jpeg {
        factory: IWICImagingFactory,
    }

    impl Jpeg {
        /// Creates a WIC imaging factory on the current COM-initialized thread.
        pub fn new() -> Result<Jpeg, String> {
            // SAFETY: COM is initialized on the calling thread; `CoCreateInstance`
            // returns an owned COM pointer released on drop.
            let factory =
                unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
                    .map_err(jpeg_err("factory"))?;
            Ok(Jpeg { factory })
        }

        /// Encodes `img` to JPEG bytes at the default [`QUALITY`] (`0.7`).
        pub fn encode(&self, img: &Bgra) -> Result<Vec<u8>, String> {
            self.encode_with_quality(img, QUALITY)
        }

        /// Encodes `img` to JPEG bytes at `quality` (clamped to `0.0..=1.0`).
        pub fn encode_with_quality(&self, img: &Bgra, quality: f32) -> Result<Vec<u8>, String> {
            let quality = quality.clamp(0.0, 1.0);
            let (stride, rows) = to_bgr24(img);
            // SAFETY: every COM pointer is owned and released on drop; buffers
            // and UTF-16 literals outlive every Win32 call that borrows them.
            unsafe {
                let stream =
                    CreateStreamOnHGlobal(HGLOBAL::default(), true).map_err(jpeg_err("stream"))?;
                let encoder = self
                    .factory
                    .CreateEncoder(&GUID_ContainerFormatJpeg, std::ptr::null())
                    .map_err(jpeg_err("encoder"))?;
                encoder
                    .Initialize(&stream, WICBitmapEncoderNoCache)
                    .map_err(jpeg_err("init"))?;
                let mut frame: Option<IWICBitmapFrameEncode> = None;
                let mut props: Option<IPropertyBag2> = None;
                encoder
                    .CreateNewFrame(&mut frame, &mut props)
                    .map_err(jpeg_err("frame"))?;
                let frame = frame.ok_or("jpeg: no frame")?;
                if let Some(props) = &props {
                    let name = w!("ImageQuality");
                    let bag = PROPBAG2 {
                        pstrName: PWSTR(name.as_ptr() as *mut u16),
                        ..Default::default()
                    };
                    let value = VARIANT {
                        Anonymous: VARIANT_0 {
                            Anonymous: ManuallyDrop::new(VARIANT_0_0 {
                                vt: VT_R4,
                                Anonymous: VARIANT_0_0_0 { fltVal: quality },
                                ..Default::default()
                            }),
                        },
                    };
                    props.Write(1, &bag, &value).map_err(jpeg_err("quality"))?;
                }
                frame
                    .Initialize(props.as_ref())
                    .map_err(jpeg_err("frame init"))?;
                frame
                    .SetSize(img.width, img.height)
                    .map_err(jpeg_err("size"))?;
                let mut format: GUID = GUID_WICPixelFormat24bppBGR;
                frame
                    .SetPixelFormat(&mut format)
                    .map_err(jpeg_err("format"))?;
                if format != GUID_WICPixelFormat24bppBGR {
                    return Err("jpeg: encoder refused 24-bit BGR".into());
                }
                frame
                    .WritePixels(img.height, stride, &rows)
                    .map_err(jpeg_err("pixels"))?;
                frame.Commit().map_err(jpeg_err("frame commit"))?;
                encoder.Commit().map_err(jpeg_err("commit"))?;

                let mut stat = STATSTG::default();
                stream
                    .Stat(&mut stat, STATFLAG_NONAME)
                    .map_err(jpeg_err("stat"))?;
                let len_u32 = u32::try_from(stat.cbSize).map_err(|_| "jpeg: too large")?;
                let len = usize::try_from(len_u32).map_err(|_| "jpeg: too large")?;
                stream
                    .Seek(0, STREAM_SEEK_SET, None)
                    .map_err(jpeg_err("seek"))?;
                let mut out = vec![0u8; len];
                let mut read = 0u32;
                stream
                    .Read(out.as_mut_ptr().cast(), len_u32, Some(&mut read))
                    .ok()
                    .map_err(jpeg_err("read"))?;
                out.truncate(read as usize);
                if !is_valid_jpeg_header(&out) {
                    return Err("jpeg: encoder wrote no JPEG".into());
                }
                Ok(out)
            }
        }
    }

    struct D3d {
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        winrt: IDirect3DDevice,
    }

    impl D3d {
        fn new() -> Result<D3d, String> {
            let mut device: Option<ID3D11Device> = None;
            let mut context: Option<ID3D11DeviceContext> = None;
            // SAFETY: out pointers are valid stack locals for the duration of the call.
            unsafe {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            }
            .map_err(capture_err("D3D11 device"))?;
            let device = device.ok_or("capture: no D3D11 device")?;
            let context = context.ok_or("capture: no D3D11 context")?;
            // Frame pools are free-threaded: Windows writes from its capture
            // thread while we copy and map on the immediate context.
            let guard: ID3D11Multithread =
                context.cast().map_err(capture_err("D3D11 multithread"))?;
            // SAFETY: valid D3D11 multithread interface; sets thread-protection flag.
            let _ = unsafe { guard.SetMultithreadProtected(true) };
            let dxgi: IDXGIDevice = device.cast().map_err(capture_err("DXGI device"))?;
            // SAFETY: valid DXGI device owned by `device`.
            let winrt: IDirect3DDevice = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi) }
                .and_then(|i| i.cast())
                .map_err(capture_err("WinRT device"))?;
            Ok(D3d {
                device,
                context,
                winrt,
            })
        }

        fn read(&self, texture: &ID3D11Texture2D, size: SizeInt32) -> Result<Bgra, String> {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            // SAFETY: staging texture is created, copied, mapped, read, and
            // unmapped synchronously on this thread.
            unsafe {
                texture.GetDesc(&mut desc);
                desc.Usage = D3D11_USAGE_STAGING;
                desc.BindFlags = 0;
                desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                desc.MiscFlags = 0;
                let mut staging: Option<ID3D11Texture2D> = None;
                self.device
                    .CreateTexture2D(&desc, None, Some(&mut staging))
                    .map_err(capture_err("staging texture"))?;
                let staging = staging.ok_or("capture: no staging texture")?;
                self.context.CopyResource(&staging, texture);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                self.context
                    .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                    .map_err(capture_err("map"))?;
                let w = (size.Width.max(1) as u32).min(desc.Width);
                let h = (size.Height.max(1) as u32).min(desc.Height);
                let pitch = mapped.RowPitch as usize;
                let img = if mapped.pData.is_null() {
                    Err("capture: short texture readback".into())
                } else if let Some(len) = readback_byte_len(w, h, pitch) {
                    let bytes = std::slice::from_raw_parts(mapped.pData as *const u8, len);
                    Bgra::from_rows(w, h, pitch, bytes)
                } else {
                    Err("capture: short texture readback".into())
                };
                self.context.Unmap(&staging, 0);
                img
            }
        }
    }

    /// The newest frame Windows has sent that nobody has read yet.
    type Newest = Arc<Mutex<Option<Direct3D11CaptureFrame>>>;

    /// A started capture: its frame pool, its session, and where its frames land.
    type Running = (Direct3D11CaptureFramePool, GraphicsCaptureSession, Newest);

    /// One open capture stream: an item (monitor or window), its frame pool and
    /// session, and the last decoded frame (Windows only emits frames on change).
    struct Stream {
        item: GraphicsCaptureItem,
        pool: Direct3D11CaptureFramePool,
        session: GraphicsCaptureSession,
        newest: Newest,
        size: SizeInt32,
        last: Option<Bgra>,
        /// The running capture has sent no frame yet.
        waiting: bool,
        /// The content size the capture was last restarted for.
        regrown: Option<SizeInt32>,
    }

    impl Stream {
        fn open(d3d: &D3d, item: GraphicsCaptureItem) -> Result<Stream, String> {
            let size = item.Size().map_err(capture_err("item size"))?;
            let (pool, session, newest) = Self::start(d3d, &item, size)?;
            Ok(Stream {
                item,
                pool,
                session,
                newest,
                size,
                last: None,
                waiting: true,
                regrown: None,
            })
        }

        fn start(
            d3d: &D3d,
            item: &GraphicsCaptureItem,
            size: SizeInt32,
        ) -> Result<Running, String> {
            let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
                &d3d.winrt,
                FORMAT,
                FRAME_POOL_BUFFERS,
                size,
            )
            .map_err(capture_err("frame pool"))?;
            // Drain arriving frames immediately on Windows' capture thread so
            // full buffers never drop the latest state.
            let newest = Newest::default();
            let slot = newest.clone();
            pool.FrameArrived(
                &TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
                    move |pool, _| {
                        if let Some(pool) = pool.as_ref() {
                            while let Ok(f) = pool.TryGetNextFrame() {
                                if let Some(old) = slot
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .replace(f)
                                {
                                    let _ = old.Close();
                                }
                            }
                        }
                        Ok(())
                    },
                ),
            )
            .map_err(capture_err("frame handler"))?;
            let session = pool
                .CreateCaptureSession(item)
                .map_err(capture_err("session"))?;
            session.StartCapture().map_err(capture_err("start"))?;
            Ok((pool, session, newest))
        }

        fn take(&self) -> Option<Direct3D11CaptureFrame> {
            self.newest
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
        }

        /// Reads the newest frame into `last`, waiting up to [`FIRST_FRAME_WAIT`]
        /// for the first frame and restarting once per regrown content size.
        fn update(&mut self, d3d: &D3d) -> Result<(), String> {
            let mut deadline = Instant::now()
                + if self.last.is_none() {
                    FIRST_FRAME_WAIT
                } else {
                    Duration::ZERO
                };
            loop {
                if let Some(f) = self.take() {
                    let read = Self::read(d3d, &f);
                    let _ = f.Close();
                    if let Some((img, content)) = read? {
                        self.last = Some(img);
                        self.waiting = false;
                        let cut_off = ff_win_frame::cut_off(
                            [content.Width, content.Height],
                            [self.size.Width, self.size.Height],
                        );
                        if cut_off && self.regrown != Some(content) {
                            // Close the old session before starting the resized
                            // one: on Windows 10, two concurrent sessions on
                            // the same item can stall without sending a frame.
                            self.close();
                            self.last = None;
                            self.regrown = Some(content);
                            let (pool, session, newest) = Self::start(d3d, &self.item, content)?;
                            (self.pool, self.session, self.newest, self.size) =
                                (pool, session, newest, content);
                            self.waiting = true;
                            deadline = Instant::now() + FIRST_FRAME_WAIT;
                        }
                    }
                }
                if (self.last.is_some() && !self.waiting) || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if self.last.is_none() {
                return Err(NO_FRAME.into());
            }
            Ok(())
        }

        fn read(
            d3d: &D3d,
            f: &Direct3D11CaptureFrame,
        ) -> Result<Option<(Bgra, SizeInt32)>, String> {
            let content = f.ContentSize().map_err(capture_err("content size"))?;
            if !ff_win_frame::has_pixels(content.Width, content.Height) {
                return Ok(None);
            }
            let surface = f.Surface().map_err(capture_err("surface"))?;
            let access: IDirect3DDxgiInterfaceAccess =
                surface.cast().map_err(capture_err("surface access"))?;
            // SAFETY: the WinRT surface wraps a D3D11 texture on our device.
            let texture: ID3D11Texture2D =
                unsafe { access.GetInterface() }.map_err(capture_err("texture"))?;
            Ok(Some((d3d.read(&texture, content)?, content)))
        }

        fn close(&self) {
            let _ = self.session.Close();
            let _ = self.pool.Close();
            if let Some(f) = self.take() {
                let _ = f.Close();
            }
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            self.close();
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Monitor {
        handle: HMONITOR,
        /// `[left, top, right, bottom]` in physical pixels.
        rect: [i32; 4],
    }

    unsafe extern "system" fn collect_monitor(
        m: HMONITOR,
        _: HDC,
        _: *mut RECT,
        lparam: LPARAM,
    ) -> BOOL {
        // SAFETY: `lparam` points to the caller's `Vec<(HMONITOR, bool, [i32; 4])>`
        // alive for the duration of `EnumDisplayMonitors`.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<(HMONITOR, bool, [i32; 4])>) };
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: valid monitor handle from enumeration and sized `MONITORINFO`.
        if unsafe { GetMonitorInfoW(m, &mut info) }.as_bool() {
            let r = info.rcMonitor;
            out.push((
                m,
                info.dwFlags & MONITORINFOF_PRIMARY != 0,
                [r.left, r.top, r.right, r.bottom],
            ));
        }
        BOOL(1)
    }

    fn monitors() -> Vec<Monitor> {
        let mut found: Vec<(HMONITOR, bool, [i32; 4])> = Vec::new();
        // SAFETY: `collect_monitor` only pushes into `found`, which outlives the call.
        let _ = unsafe {
            EnumDisplayMonitors(
                None,
                None,
                Some(collect_monitor),
                LPARAM((&raw mut found) as isize),
            )
        };
        sort_monitor_entries(&mut found);
        found
            .into_iter()
            .map(|(handle, _, rect)| Monitor { handle, rect })
            .collect()
    }

    /// Persistent `Windows.Graphics.Capture` + WIC JPEG capture backend.
    pub struct WinCapture {
        d3d: D3d,
        jpeg: Jpeg,
        monitors: Vec<Monitor>,
        /// Open streams: monitors keyed by `-(display id)`, windows by `HWND`.
        streams: HashMap<isize, Stream>,
        /// Private mode: bound app instance. `None` for full-screen mode.
        target: Option<TargetBinding>,
    }

    impl WinCapture {
        /// Validates WGC availability (session, privacy consent, `IsSupported`),
        /// enumerates displays, and initializes D3D11 + WIC JPEG.
        pub fn new(target: Option<TargetBinding>) -> Result<WinCapture, String> {
            let mut session = 0u32;
            // SAFETY: out-parameter query for the current process's session id.
            let session = unsafe { ProcessIdToSessionId(GetCurrentProcessId(), &mut session) }
                .ok()
                .map(|_| session);
            let supported = GraphicsCaptureSession::IsSupported()
                .map_err(|e| format!("{} ({:#010x})", e.message(), e.code().0));
            let consent = consent_allows_win(CONSENT_CAPABILITY);
            if let Some(why) = ff_win_frame::capture_unavailable(session, consent, supported) {
                return Err(why);
            }
            let monitors = monitors();
            if monitors.is_empty() {
                return Err("capture: no monitor".into());
            }
            Ok(WinCapture {
                d3d: D3d::new()?,
                jpeg: Jpeg::new()?,
                monitors,
                streams: HashMap::new(),
                target,
            })
        }

        /// Returns the Private-mode target binding, or `None` in full-screen mode.
        pub fn target(&self) -> Option<TargetBinding> {
            self.target
        }

        /// Returns the number of currently open monitor and window capture streams.
        pub fn active_stream_count(&self) -> usize {
            self.streams.len()
        }

        fn interop() -> Result<IGraphicsCaptureItemInterop, String> {
            windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
                .map_err(capture_err("interop"))
        }

        fn refresh_layout(&mut self) {
            let fresh = monitors();
            if fresh.is_empty() {
                return;
            }
            let old_pairs: Vec<(isize, [i32; 4])> = self
                .monitors
                .iter()
                .map(|m| (m.handle.0 as isize, m.rect))
                .collect();
            let new_pairs: Vec<(isize, [i32; 4])> = fresh
                .iter()
                .map(|m| (m.handle.0 as isize, m.rect))
                .collect();
            for key in ff_win_winlist::stale_monitor_keys(&old_pairs, &new_pairs) {
                self.streams.remove(&key);
            }
            self.monitors = fresh;
        }

        fn monitor_stream(&mut self, display: u32) -> Result<(&Bgra, [i32; 4]), String> {
            self.refresh_layout();
            let m = *self
                .monitors
                .get(display.wrapping_sub(1) as usize)
                .ok_or("capture: unknown display")?;
            let key = monitor_stream_key(display);
            if !self.streams.contains_key(&key) {
                // SAFETY: monitor handle obtained from `EnumDisplayMonitors`.
                let item: GraphicsCaptureItem =
                    unsafe { Self::interop()?.CreateForMonitor(m.handle) }
                        .map_err(capture_err("monitor item"))?;
                self.streams.insert(key, Stream::open(&self.d3d, item)?);
            }
            let img = self.latest(key)?;
            Ok((img, m.rect))
        }

        fn latest(&mut self, key: isize) -> Result<&Bgra, String> {
            let d3d = &self.d3d;
            let stream = self.streams.get_mut(&key).ok_or(NO_FRAME)?;
            if let Err(e) = stream.update(d3d) {
                self.streams.remove(&key);
                return Err(e);
            }
            self.streams
                .get(&key)
                .and_then(|s| s.last.as_ref())
                .ok_or_else(|| NO_FRAME.into())
        }

        fn window_image(&mut self, hwnd: isize) -> Result<&Bgra, String> {
            if !self.streams.contains_key(&hwnd) {
                // SAFETY: top-level window handle verified by the caller.
                let item: GraphicsCaptureItem =
                    unsafe { Self::interop()?.CreateForWindow(hwnd_from_raw(hwnd)) }
                        .map_err(capture_err("window item"))?;
                self.streams.insert(hwnd, Stream::open(&self.d3d, item)?);
            }
            self.latest(hwnd)
        }

        fn encode(&self, img: Bgra, owner: Option<TargetBinding>) -> Result<Frame, String> {
            let img = ff_win_frame::fit(img, ff_win_frame::MAX_EDGE);
            Ok(Frame {
                jpeg: self.jpeg.encode(&img)?,
                width: img.width,
                height: img.height,
                owner,
            })
        }
    }

    impl Capture for WinCapture {
        fn refresh(&mut self) {
            self.refresh_layout();
        }

        fn displays(&self) -> Vec<DisplayInfo> {
            let rects: Vec<[i32; 4]> = self.monitors.iter().map(|m| m.rect).collect();
            build_display_infos(&rects)
        }

        fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
            let rects: Vec<[i32; 4]> = self.monitors.iter().map(|m| m.rect).collect();
            display_bounds_for(&rects, display)
        }

        fn windows(&self) -> Vec<WindowInfo> {
            ff_win_winlist::windows_win()
                .into_iter()
                .map(|(_, w)| from_winlist_window(w))
                .collect()
        }

        fn grab(&mut self, display: u32, plan: &CapturePlan) -> Result<Frame, String> {
            let Some(keep) = &plan.keep else {
                let (img, rect) = self.monitor_stream(display)?;
                let mut img =
                    ff_win_frame::crop(img, [f64::from(rect[0]), f64::from(rect[1])], plan.region)?;
                let hide = plan.hidden_after_grab(|| {
                    ff_win_winlist::password_manager_windows_for_win(plan.target_pid)
                });
                black_out(&mut img.data, img.width, img.height, 4, plan.region, &hide);
                return self.encode(img, None);
            };

            let target = self
                .target
                .ok_or("capture: Private mode without a bound target")?;
            let windows = ff_win_winlist::windows_win();
            let order = ff_win_winlist::shared_windows(
                ff_win_winlist::paint_order(&windows, to_winlist_binding(target)),
                ff_win_winlist::class_name_win,
            );
            for &(hwnd, _) in &order {
                let (pid, _) = ff_win_winlist::owner_of_win(hwnd);
                if pid != target.pid
                    || ff_win_winlist::start_time_win(pid) != Some(target.start_time)
                {
                    return Err("capture: a window changed owner".into());
                }
            }
            let wanted = select_private_window_parts(&order, keep);
            if wanted.is_empty() {
                return Err("capture: no window of the target app on screen".into());
            }

            let live: Vec<isize> = wanted.iter().map(|(h, _, _)| *h).collect();
            self.streams.retain(|k, _| *k < 0 || live.contains(k));

            let (hwnds, main) = unique_window_order(&wanted);
            let read = ff_win_frame::read_windows(&hwnds, main, |hwnd| {
                if !self.streams.contains_key(&hwnd) {
                    // SAFETY: top-level window handle of the bound target, checked above.
                    let item: Result<GraphicsCaptureItem, _> =
                        unsafe { Self::interop()?.CreateForWindow(hwnd_from_raw(hwnd)) };
                    match item {
                        Ok(item) => {
                            let stream = Stream::open(&self.d3d, item)?;
                            self.streams.insert(hwnd, stream);
                        }
                        Err(e) => {
                            return Ok(WindowRead::Refused(capture_err("window item")(e)));
                        }
                    }
                }
                let img = self.window_image(hwnd)?.clone();
                let (pid, _) = ff_win_winlist::owner_of_win(hwnd);
                if pid != target.pid
                    || ff_win_winlist::start_time_win(pid) != Some(target.start_time)
                {
                    self.streams.remove(&hwnd);
                    return Ok(WindowRead::Dropped);
                }
                Ok(WindowRead::Pixels(img))
            })?;
            if read.iter().all(|(_, img)| img.is_none()) {
                return Err("capture: no window of the target app on screen".into());
            }
            let mut img = ff_win_frame::composite_windows(plan.region, &wanted, &read);
            let hide = plan.hidden_after_grab(|| {
                ff_win_winlist::password_manager_windows_for_win(plan.target_pid)
            });
            black_out(&mut img.data, img.width, img.height, 4, plan.region, &hide);
            self.encode(img, Some(target))
        }

        fn password_manager_windows(&self) -> Vec<[f64; 4]> {
            ff_win_winlist::password_manager_windows_win()
        }

        fn password_manager_windows_for(&self, target_pid: Option<u32>) -> Vec<[f64; 4]> {
            ff_win_winlist::password_manager_windows_for_win(target_pid)
        }
    }
}

#[cfg(not(windows))]
mod win_impl {
    use skystrike_core::ff_c_session::{
        Capture, CapturePlan, DisplayInfo, Frame, TargetBinding, WindowInfo,
    };

    use crate::ff_win_frame::Bgra;

    /// Stub WIC JPEG encoder on non-Windows targets.
    pub struct Jpeg;

    impl Jpeg {
        pub fn new() -> Result<Jpeg, String> {
            Err("jpeg: Windows Imaging Component requires Windows".into())
        }

        pub fn encode(&self, _img: &Bgra) -> Result<Vec<u8>, String> {
            Err("jpeg: Windows Imaging Component requires Windows".into())
        }

        pub fn encode_with_quality(&self, _img: &Bgra, _quality: f32) -> Result<Vec<u8>, String> {
            Err("jpeg: Windows Imaging Component requires Windows".into())
        }
    }

    /// Stub `Windows.Graphics.Capture` backend on non-Windows targets.
    pub struct WinCapture {
        target: Option<TargetBinding>,
    }

    impl WinCapture {
        pub fn new(_target: Option<TargetBinding>) -> Result<WinCapture, String> {
            Err("capture: Windows.Graphics.Capture requires Windows".into())
        }

        pub fn target(&self) -> Option<TargetBinding> {
            self.target
        }

        pub fn active_stream_count(&self) -> usize {
            0
        }
    }

    impl Capture for WinCapture {
        fn displays(&self) -> Vec<DisplayInfo> {
            Vec::new()
        }

        fn display_bounds(&self, _display: u32) -> Option<[f64; 4]> {
            None
        }

        fn windows(&self) -> Vec<WindowInfo> {
            Vec::new()
        }

        fn grab(&mut self, _display: u32, _plan: &CapturePlan) -> Result<Frame, String> {
            Err("capture: Windows.Graphics.Capture requires Windows".into())
        }
    }
}

pub use win_impl::{Jpeg, WinCapture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersect_rect_handles_overlap_touching_and_negative_origins() {
        assert_eq!(
            intersect_rect([0.0, 0.0, 100.0, 100.0], [50.0, 25.0, 100.0, 50.0]),
            Some([50.0, 25.0, 50.0, 50.0])
        );
        assert_eq!(
            intersect_rect(
                [-1920.0, -100.0, 1920.0, 1080.0],
                [-500.0, 0.0, 800.0, 600.0]
            ),
            Some([-500.0, 0.0, 500.0, 600.0])
        );
        // Touching edges have zero area.
        assert_eq!(
            intersect_rect([0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 10.0, 10.0]),
            None
        );
        // Disjoint rectangles.
        assert_eq!(
            intersect_rect([0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 10.0, 10.0]),
            None
        );
    }

    #[test]
    fn consent_value_denied_only_rejects_explicit_deny() {
        assert!(!consent_value_denied(None));
        assert!(!consent_value_denied(Some("")));
        assert!(!consent_value_denied(Some("Allow")));
        assert!(consent_value_denied(Some("Deny")));
        assert!(consent_value_denied(Some("  deny \n")));
        assert!(consent_value_denied(Some("DENY")));
    }

    #[test]
    fn jpeg_header_validation_checks_soi_marker_and_minimum_length() {
        assert!(!is_valid_jpeg_header(&[]));
        assert!(!is_valid_jpeg_header(&[0xFF, 0xD8]));
        assert!(!is_valid_jpeg_header(&[0xFF, 0xD8, 0xFF]));
        assert!(!is_valid_jpeg_header(&[0x89, 0x50, 0x4E, 0x47]));
        assert!(is_valid_jpeg_header(&[0xFF, 0xD8, 0xFF, 0xE0]));
    }

    #[test]
    fn monitor_stream_key_is_negative_display_id() {
        assert_eq!(monitor_stream_key(1), -1);
        assert_eq!(monitor_stream_key(2), -2);
        assert_eq!(monitor_stream_key(4), -4);
    }

    #[test]
    fn sort_monitor_entries_places_primary_first_then_left_then_top() {
        let mut entries = vec![
            ("left_bottom", false, [-1920, 500, 0, 1580]),
            ("right", false, [2560, 0, 4480, 1080]),
            ("primary", true, [0, 0, 2560, 1440]),
            ("left_top", false, [-1920, -200, 0, 500]),
        ];
        sort_monitor_entries(&mut entries);
        let names: Vec<&str> = entries.into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(names, vec!["primary", "left_top", "left_bottom", "right"]);
    }

    #[test]
    fn build_display_infos_and_bounds_use_one_based_indices() {
        let rects = [[0, 0, 2560, 1440], [-1920, 100, 0, 1180]];
        let infos = build_display_infos(&rects);
        assert_eq!(infos.len(), 2);
        assert_eq!(
            infos[0],
            DisplayInfo {
                id: 1,
                width_pt: 2560.0,
                height_pt: 1440.0,
                scale: 1.0,
                origin: [0.0, 0.0],
            }
        );
        assert_eq!(
            infos[1],
            DisplayInfo {
                id: 2,
                width_pt: 1920.0,
                height_pt: 1080.0,
                scale: 1.0,
                origin: [-1920.0, 100.0],
            }
        );
        assert_eq!(display_bounds_for(&rects, 0), None);
        assert_eq!(
            display_bounds_for(&rects, 1),
            Some([0.0, 0.0, 2560.0, 1440.0])
        );
        assert_eq!(
            display_bounds_for(&rects, 2),
            Some([-1920.0, 100.0, 1920.0, 1080.0])
        );
        assert_eq!(display_bounds_for(&rects, 3), None);
    }

    #[test]
    fn private_window_parts_and_unique_order_preserve_paint_order_and_pick_largest_main() {
        let order = [
            (10, [0.0, 0.0, 200.0, 100.0]),
            (20, [50.0, 50.0, 800.0, 600.0]),
            (30, [900.0, 900.0, 100.0, 100.0]),
        ];
        let keep = [[0.0, 0.0, 150.0, 150.0], [100.0, 100.0, 300.0, 300.0]];
        let wanted = select_private_window_parts(&order, &keep);
        assert_eq!(wanted.len(), 3);
        assert_eq!(wanted[0].0, 10);
        assert_eq!(wanted[0].2, [0.0, 0.0, 150.0, 100.0]);
        assert_eq!(wanted[1].0, 20);
        assert_eq!(wanted[1].2, [50.0, 50.0, 100.0, 100.0]);
        assert_eq!(wanted[2].0, 20);
        assert_eq!(wanted[2].2, [100.0, 100.0, 300.0, 300.0]);

        let (hwnds, main) = unique_window_order(&wanted);
        assert_eq!(hwnds, vec![10, 20]);
        assert_eq!(main, Some(20));

        assert_eq!(unique_window_order(&[]), (Vec::new(), None));
    }

    #[test]
    fn readback_byte_len_handles_tight_padded_and_invalid_textures() {
        assert_eq!(readback_byte_len(2, 1, 8), Some(8));
        assert_eq!(readback_byte_len(2, 2, 16), Some(24));
        assert_eq!(readback_byte_len(2, 3, 16), Some(40));
        assert_eq!(readback_byte_len(0, 4, 16), None);
        assert_eq!(readback_byte_len(4, 0, 16), None);
        assert_eq!(readback_byte_len(4, 2, 12), None);
        assert_eq!(readback_byte_len(4, u32::MAX, usize::MAX), None);
    }

    #[cfg(windows)]
    #[test]
    fn wic_jpeg_encodes_solid_bgra_frame_with_valid_markers() {
        use crate::ff_win_frame::Bgra;
        use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
        use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};

        // SAFETY: initialize COM for this test thread (ignore if already initialized).
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        assert!(
            hr.is_ok() || hr == RPC_E_CHANGED_MODE,
            "COM init failed: {hr:?}"
        );

        let jpeg = Jpeg::new().expect("WIC factory should initialize on Windows");
        let mut frame = Bgra::black(16, 12);
        for px in frame.data.as_chunks_mut::<4>().0 {
            px[0] = 64;
            px[1] = 128;
            px[2] = 192;
            px[3] = 255;
        }
        let encoded = jpeg.encode(&frame).expect("WIC JPEG encode should succeed");
        assert!(is_valid_jpeg_header(&encoded));
        assert_eq!(&encoded[encoded.len() - 2..], &[0xFF, 0xD9]);

        let low_q = jpeg
            .encode_with_quality(&frame, 0.2)
            .expect("low-quality encode should succeed");
        assert!(is_valid_jpeg_header(&low_q));
    }

    #[cfg(windows)]
    #[test]
    fn consent_allows_returns_without_panicking_for_unknown_capability() {
        assert!(consent_allows("skystrikeNonexistentTestCapability"));
    }
}
