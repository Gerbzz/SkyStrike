use serde::{Deserialize, Serialize};

/// Process identity pinned by `(pid, process_start_time)` (`GetProcessTimes`) so a recycled PID
/// never hijacks a `--private APP` session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetBinding {
    pub pid: u32,
    pub start_time: u64,
}

const FRAME_HOST_IMAGE: &str = "ApplicationFrameHost.exe";
const TERMINAL_IMAGE: &str = "WindowsTerminal";

fn exe_stem(path: &str) -> &str {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    match file.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("exe") => stem,
        _ => file,
    }
}

/// Validates `--private APP` target names, refusing multi-tenant hosts (`WindowsTerminal`,
/// `ApplicationFrameHost`) that host tabs/frames belonging to unrelated programs.
pub fn validate_private_target_name(name: &str) -> Result<(), String> {
    let stem = exe_stem(name.trim());
    if stem.is_empty() {
        return Err("Empty --private target application name".into());
    }
    if stem.eq_ignore_ascii_case(TERMINAL_IMAGE) {
        return Err(
            "Private mode cannot bind WindowsTerminal.exe (multi-tenant tabs); run the shell in conhost.exe and target the shell directly.".into(),
        );
    }
    if stem.eq_ignore_ascii_case(exe_stem(FRAME_HOST_IMAGE)) {
        return Err(
            "Private mode cannot bind ApplicationFrameHost.exe; name the Store app itself (e.g. CalculatorApp).".into(),
        );
    }
    Ok(())
}

/// Matches a window executable path against `--private APP` stem.
pub fn matches_private_exe(image_path: &str, target_name: &str) -> bool {
    let want = exe_stem(target_name.trim());
    !want.is_empty() && exe_stem(image_path).eq_ignore_ascii_case(want)
}

/// Windows Graphics Capture `--private APP` HWND capture controller with persistent staging
/// texture reuse (eliminating Freefall's per-frame `CreateTexture2D` allocation).
pub struct WgcPrivateCapture {
    target_name: String,
    binding: Option<TargetBinding>,
    #[cfg(windows)]
    d3d: Option<WgcD3d>,
}

#[cfg(windows)]
struct WgcD3d {
    device: windows::Win32::Graphics::Direct3D11::ID3D11Device,
    context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext,
    winrt: windows::Graphics::DirectX::Direct3D11::IDirect3DDevice,
    staging: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D>,
    staging_w: u32,
    staging_h: u32,
    bgra_buf: Vec<u8>,
    scaled_buf: Vec<u8>,
    bgr_buf: Vec<u8>,
}

impl WgcPrivateCapture {
    pub fn new(target_name: impl Into<String>) -> Result<Self, String> {
        let target_name = target_name.into();
        validate_private_target_name(&target_name)?;
        Ok(Self {
            target_name,
            binding: None,
            #[cfg(windows)]
            d3d: None,
        })
    }

    pub fn target_name(&self) -> &str {
        &self.target_name
    }

    pub fn binding(&self) -> Option<TargetBinding> {
        self.binding
    }

    /// Captures all visible Z-order HWNDs belonging to the bound `--private APP` instance,
    /// composites them onto a black canvas, blacks out password rects, and encodes WIC JPEG.
    pub fn capture_private_frame(&mut self) -> Result<skystrike_core::CapturedFrame, String> {
        #[cfg(windows)]
        {
            self.capture_private_win()
        }
        #[cfg(not(windows))]
        {
            Err("Windows.Graphics.Capture private mode requires Windows".into())
        }
    }

    #[cfg(windows)]
    fn ensure_d3d(&mut self) -> Result<(), String> {
        if self.d3d.is_some() {
            return Ok(());
        }
        use windows::Win32::Foundation::HMODULE;
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice,
            ID3D11Multithread,
        };
        use windows::Win32::Graphics::Dxgi::IDXGIDevice;
        use windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11DeviceFromDXGIDevice;
        use windows::core::Interface;

        unsafe {
            let mut device = None;
            let mut context = None;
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
            .map_err(|e| format!("WGC D3D11CreateDevice: {e}"))?;
            let device = device.ok_or("WGC: no D3D11 device")?;
            let context = context.ok_or("WGC: no D3D11 context")?;
            let mt: ID3D11Multithread = context.cast().map_err(|e| format!("Multithread: {e}"))?;
            let _ = mt.SetMultithreadProtected(true);
            let dxgi: IDXGIDevice = device.cast().map_err(|e| format!("IDXGIDevice: {e}"))?;
            let winrt = CreateDirect3D11DeviceFromDXGIDevice(&dxgi)
                .and_then(|i| i.cast())
                .map_err(|e| format!("CreateDirect3D11DeviceFromDXGIDevice: {e}"))?;

            self.d3d = Some(WgcD3d {
                device,
                context,
                winrt,
                staging: None,
                staging_w: 0,
                staging_h: 0,
                bgra_buf: Vec::new(),
                scaled_buf: Vec::new(),
                bgr_buf: Vec::new(),
            });
        }
        Ok(())
    }

    #[cfg(windows)]
    fn capture_private_win(&mut self) -> Result<skystrike_core::CapturedFrame, String> {
        use std::sync::mpsc;
        use std::time::Duration;
        use windows::Foundation::TypedEventHandler;
        use windows::Graphics::Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem};
        use windows::Graphics::DirectX::DirectXPixelFormat;
        use windows::Win32::Foundation::{FILETIME, HWND, LPARAM, RECT};
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_STAGING, ID3D11Texture2D,
        };
        use windows::Win32::Graphics::Dwm::{
            DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
        };
        use windows::Win32::System::Threading::{
            GetProcessTimes, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
            QueryFullProcessImageNameW,
        };
        use windows::Win32::System::WinRT::Direct3D11::IDirect3DDxgiInterfaceAccess;
        use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumWindows, GetWindowRect, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        };
        use windows::core::{BOOL, Interface, PWSTR};

        self.ensure_d3d()?;
        let target_name = self.target_name.clone();

        struct WinCandidate {
            hwnd: isize,
            pid: u32,
            start_time: u64,
            exe: String,
            rect: [i32; 4],
        }

        let mut windows_list: Vec<WinCandidate> = Vec::new();
        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let list = unsafe { &mut *(lparam.0 as *mut Vec<WinCandidate>) };
            unsafe {
                if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
                    return BOOL(1);
                }
                let mut cloaked = 0u32;
                let _ = DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_CLOAKED,
                    (&mut cloaked as *mut u32).cast(),
                    std::mem::size_of::<u32>() as u32,
                );
                if cloaked != 0 {
                    return BOOL(1);
                }
                let mut r = RECT::default();
                if DwmGetWindowAttribute(
                    hwnd,
                    DWMWA_EXTENDED_FRAME_BOUNDS,
                    (&mut r as *mut RECT).cast(),
                    std::mem::size_of::<RECT>() as u32,
                )
                .is_err()
                    && GetWindowRect(hwnd, &mut r).is_err()
                {
                    return BOOL(1);
                }
                if r.right <= r.left || r.bottom <= r.top {
                    return BOOL(1);
                }
                let mut pid = 0u32;
                GetWindowThreadProcessId(hwnd, Some(&mut pid));
                if pid == 0 {
                    return BOOL(1);
                }
                if let Ok(proc_h) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                    let mut ctime = FILETIME::default();
                    let mut etime = FILETIME::default();
                    let mut ktime = FILETIME::default();
                    let mut utime = FILETIME::default();
                    let start_time =
                        if GetProcessTimes(proc_h, &mut ctime, &mut etime, &mut ktime, &mut utime)
                            .is_ok()
                        {
                            ((ctime.dwHighDateTime as u64) << 32) | (ctime.dwLowDateTime as u64)
                        } else {
                            0
                        };
                    let mut buf = [0u16; 260];
                    let mut len = buf.len() as u32;
                    let exe = if QueryFullProcessImageNameW(
                        proc_h,
                        PROCESS_NAME_WIN32,
                        PWSTR(buf.as_mut_ptr()),
                        &mut len,
                    )
                    .is_ok()
                    {
                        String::from_utf16_lossy(&buf[..len as usize])
                    } else {
                        String::new()
                    };
                    let _ = windows::Win32::Foundation::CloseHandle(proc_h);
                    list.push(WinCandidate {
                        hwnd: hwnd.0 as isize,
                        pid,
                        start_time,
                        exe,
                        rect: [r.left, r.top, r.right, r.bottom],
                    });
                }
            }
            BOOL(1)
        }

        unsafe {
            let _ = EnumWindows(
                Some(enum_proc),
                LPARAM(&mut windows_list as *mut Vec<WinCandidate> as isize),
            );
        }

        let chosen = if let Some(b) = self.binding {
            windows_list
                .into_iter()
                .find(|w| w.pid == b.pid && w.start_time == b.start_time)
        } else {
            windows_list
                .into_iter()
                .find(|w| matches_private_exe(&w.exe, &target_name))
        }
        .ok_or_else(|| format!("No visible window found for --private {target_name}"))?;

        self.binding = Some(TargetBinding {
            pid: chosen.pid,
            start_time: chosen.start_time,
        });

        let interop: IGraphicsCaptureItemInterop =
            windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
                .map_err(|e| format!("WGC interop factory: {e}"))?;
        let item: GraphicsCaptureItem =
            unsafe { interop.CreateForWindow(HWND(chosen.hwnd as *mut std::ffi::c_void)) }
                .map_err(|e| format!("WGC CreateForWindow: {e}"))?;
        let size = item.Size().map_err(|e| format!("WGC Size: {e}"))?;
        let d3d = self.d3d.as_mut().ok_or("WGC D3D uninitialized")?;

        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &d3d.winrt,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            size,
        )
        .map_err(|e| format!("WGC CreateFreeThreaded: {e}"))?;
        let session = pool
            .CreateCaptureSession(&item)
            .map_err(|e| format!("WGC CreateCaptureSession: {e}"))?;

        let (tx, rx) = mpsc::sync_channel(4);
        pool.FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, _>::new(
            move |sender, _| {
                if let Some(pool_ref) = sender.as_ref()
                    && let Ok(frame) = pool_ref.TryGetNextFrame()
                {
                    let _ = tx.try_send(frame);
                }
                Ok(())
            },
        ))
        .map_err(|e| format!("WGC FrameArrived: {e}"))?;

        let mut qpc_barrier = crate::frame_gate::WgcQpcBarrier::now()
            .map_err(|e| format!("WGC QPC barrier init failed: {e}"))?;
        session
            .StartCapture()
            .map_err(|e| format!("WGC StartCapture: {e}"))?;

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let frame = loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                let _ = session.Close();
                let _ = pool.Close();
                return Err(
                    "WGC private capture timed out waiting for a post-barrier fresh frame".into(),
                );
            }
            let candidate = match rx.recv_timeout(remaining) {
                Ok(f) => f,
                Err(_) => {
                    let _ = session.Close();
                    let _ = pool.Close();
                    return Err(
                        "WGC private capture timed out waiting for a post-barrier fresh frame"
                            .into(),
                    );
                }
            };
            let ts = match candidate.SystemRelativeTime() {
                Ok(ts) => ts,
                Err(e) => {
                    drop(candidate);
                    let _ = session.Close();
                    let _ = pool.Close();
                    return Err(format!("WGC SystemRelativeTime unavailable: {e}"));
                }
            };
            if matches!(
                qpc_barrier.check_frame(ts.Duration),
                crate::frame_gate::FrameFreshness::Fresh { .. }
            ) {
                break candidate;
            }
            // Drop stale pre-barrier / non-monotonic frame immediately so its pool slot returns.
            drop(candidate);
        };
        let surface = frame.Surface().map_err(|e| format!("WGC Surface: {e}"))?;
        let access: IDirect3DDxgiInterfaceAccess = surface
            .cast()
            .map_err(|e| format!("WGC interface access: {e}"))?;
        let tex: ID3D11Texture2D =
            unsafe { access.GetInterface() }.map_err(|e| format!("WGC GetInterface: {e}"))?;

        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { tex.GetDesc(&mut desc) };
        if crate::frame_gate::is_protected_d3d11_texture(desc.MiscFlags) {
            let _ = session.Close();
            let _ = pool.Close();
            return Err("WGC refused DRM/protected D3D11 texture".into());
        }
        let width = (size.Width.max(1) as u32).min(desc.Width);
        let height = (size.Height.max(1) as u32).min(desc.Height);

        if d3d.staging.is_none() || d3d.staging_w != width || d3d.staging_h != height {
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            desc.MiscFlags = 0;
            let mut staging = None;
            unsafe { d3d.device.CreateTexture2D(&desc, None, Some(&mut staging)) }
                .map_err(|e| format!("WGC staging texture: {e}"))?;
            d3d.staging = staging;
            d3d.staging_w = width;
            d3d.staging_h = height;
        }

        let staging = d3d.staging.as_ref().ok_or("WGC missing staging")?;
        unsafe {
            d3d.context.CopyResource(staging, &tex);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            d3d.context
                .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| format!("WGC Map: {e}"))?;
            let row_bytes = (width as usize) * 4;
            d3d.bgra_buf.resize(row_bytes * (height as usize), 0);
            let base = mapped.pData as *const u8;
            let pitch = mapped.RowPitch as usize;
            for y in 0..(height as usize) {
                let src = std::slice::from_raw_parts(base.add(y * pitch), row_bytes);
                let dst = &mut d3d.bgra_buf[y * row_bytes..(y + 1) * row_bytes];
                dst.copy_from_slice(src);
            }
            d3d.context.Unmap(staging, 0);
        }

        let _ = session.Close();
        let _ = pool.Close();

        let pm_rects = crate::capture::visible_password_manager_rects_win()
            .inspect_err(|_| d3d.bgra_buf.clear())?;
        let origin = [chosen.rect[0], chosen.rect[1]];
        let local_pm: Vec<[i32; 4]> = pm_rects
            .into_iter()
            .map(|r| {
                [
                    r[0] - origin[0],
                    r[1] - origin[1],
                    r[2] - origin[0],
                    r[3] - origin[1],
                ]
            })
            .collect();
        crate::capture::redact_password_rects(&mut d3d.bgra_buf, width, height, &local_pm);

        let jpeg_bytes = crate::capture::encode_bgra_jpeg_wic(
            &d3d.bgra_buf,
            width,
            height,
            &mut d3d.scaled_buf,
            &mut d3d.bgr_buf,
        )?;

        Ok(skystrike_core::CapturedFrame {
            width,
            height,
            jpeg_bytes,
            secure_desktop_active: false,
            is_private_mode: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_multi_tenant_private_targets() {
        assert!(validate_private_target_name("WindowsTerminal.exe").is_err());
        assert!(validate_private_target_name("ApplicationFrameHost").is_err());
        assert!(validate_private_target_name("notepad.exe").is_ok());
        assert!(matches_private_exe(
            r"C:\Windows\System32\notepad.exe",
            "Notepad"
        ));
    }
}
