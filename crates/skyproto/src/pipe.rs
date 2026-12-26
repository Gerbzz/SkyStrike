use serde::{Deserialize, Serialize};

use crate::ProtoError;

/// Canonical control-plane named pipe path for a given process ID.
pub fn control_pipe_name(pid: u32) -> String {
    format!(r"\\.\pipe\skystrike-ctrl-{pid}")
}

/// Control messages exchanged over `\\.\pipe\skystrike-ctrl-<pid>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlRequest {
    Ping,
    Snapshot { hwnd: Option<i64> },
    Shutdown,
}

/// Control responses returned by the `--uia-worker` or sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlResponse {
    Pong { pid: u32 },
    SnapshotReady { generation: u64, node_count: u32 },
    AckShutdown,
    Error(String),
}

pub fn encode_control_request(req: &ControlRequest) -> Result<Vec<u8>, ProtoError> {
    let body = postcard::to_allocvec(req).map_err(|e| ProtoError::Codec(e.to_string()))?;
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&(body.len() as u32).to_le_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

pub fn decode_control_request(bytes: &[u8]) -> Result<ControlRequest, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

pub fn encode_control_response(resp: &ControlResponse) -> Result<Vec<u8>, ProtoError> {
    let body = postcard::to_allocvec(resp).map_err(|e| ProtoError::Codec(e.to_string()))?;
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&(body.len() as u32).to_le_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

pub fn decode_control_response(bytes: &[u8]) -> Result<ControlResponse, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

#[cfg(windows)]
mod win_pipe {
    use super::*;
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, GetLastError, HANDLE,
        INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ, FILE_GENERIC_WRITE, FILE_SHARE_NONE,
        FlushFileBuffers, OPEN_EXISTING, PIPE_ACCESS_DUPLEX, ReadFile, WriteFile,
    };
    use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_MESSAGE,
        PIPE_TYPE_MESSAGE, PIPE_WAIT,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::PCWSTR;

    pub struct OverlappedPipeServer {
        handle: HANDLE,
    }

    // SAFETY: Owns a single Win32 named-pipe HANDLE guarded by `&mut self` calls.
    unsafe impl Send for OverlappedPipeServer {}

    impl OverlappedPipeServer {
        pub fn create(pipe_name: &str) -> Result<Self, ProtoError> {
            let wide: Vec<u16> = pipe_name.encode_utf16().chain(std::iter::once(0)).collect();
            let open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED;
            let pipe_mode = PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT;
            let handle = unsafe {
                CreateNamedPipeW(
                    PCWSTR(wide.as_ptr()),
                    open_mode,
                    pipe_mode,
                    1,
                    65536,
                    65536,
                    0,
                    None,
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(ProtoError::Ipc(format!(
                    "CreateNamedPipeW({pipe_name}) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(Self { handle })
        }

        pub fn wait_for_client(&mut self, timeout_ms: u32) -> Result<(), ProtoError> {
            let event = unsafe { CreateEventW(None, true, false, None) }
                .map_err(|e| ProtoError::Ipc(format!("CreateEventW failed: {e}")))?;
            let mut ov = OVERLAPPED {
                hEvent: event,
                ..Default::default()
            };
            let res = unsafe { ConnectNamedPipe(self.handle, Some(&mut ov)) };
            let wait_res = match res {
                Ok(()) => Ok(()),
                Err(_) => {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_PIPE_CONNECTED {
                        Ok(())
                    } else if err == ERROR_IO_PENDING {
                        let w = unsafe { WaitForSingleObject(event, timeout_ms) };
                        if w == WAIT_OBJECT_0 {
                            let mut transferred = 0u32;
                            unsafe {
                                GetOverlappedResult(self.handle, &ov, &mut transferred, false)
                            }
                            .map_err(|e| ProtoError::Ipc(format!("GetOverlappedResult: {e}")))
                        } else {
                            unsafe {
                                let _ = CancelIoEx(self.handle, Some(&ov));
                            }
                            Err(ProtoError::Ipc("Named pipe client wait timed out".into()))
                        }
                    } else {
                        Err(ProtoError::Ipc(format!("ConnectNamedPipe failed: {err:?}")))
                    }
                }
            };
            unsafe {
                let _ = CloseHandle(event);
            }
            wait_res
        }

        pub fn read_message(&mut self, timeout_ms: u32) -> Result<Vec<u8>, ProtoError> {
            read_overlapped(self.handle, timeout_ms)
        }

        pub fn write_message(&mut self, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
            write_overlapped(self.handle, data, timeout_ms)
        }

        pub fn disconnect(&mut self) {
            unsafe {
                let _ = FlushFileBuffers(self.handle);
                let _ = DisconnectNamedPipe(self.handle);
            }
        }
    }

    impl Drop for OverlappedPipeServer {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    pub struct OverlappedPipeClient {
        handle: HANDLE,
    }

    // SAFETY: Owns a single Win32 client pipe HANDLE accessed via `&mut self`.
    unsafe impl Send for OverlappedPipeClient {}

    impl OverlappedPipeClient {
        pub fn connect(pipe_name: &str) -> Result<Self, ProtoError> {
            let wide: Vec<u16> = pipe_name.encode_utf16().chain(std::iter::once(0)).collect();
            let handle = unsafe {
                CreateFileW(
                    PCWSTR(wide.as_ptr()),
                    (FILE_GENERIC_READ | FILE_GENERIC_WRITE).0,
                    FILE_SHARE_NONE,
                    None,
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    None,
                )
            }
            .map_err(|e| ProtoError::Ipc(format!("CreateFileW({pipe_name}) failed: {e}")))?;
            Ok(Self { handle })
        }

        pub fn exchange(
            &mut self,
            req: &ControlRequest,
            timeout_ms: u32,
        ) -> Result<ControlResponse, ProtoError> {
            let out = encode_control_request(req)?;
            write_overlapped(self.handle, &out, timeout_ms)?;
            let raw = read_overlapped(self.handle, timeout_ms)?;
            if raw.len() < 4 {
                return Err(ProtoError::BufferTooSmall {
                    expected: 4,
                    actual: raw.len(),
                });
            }
            let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            if raw.len() < 4 + len {
                return Err(ProtoError::BufferTooSmall {
                    expected: 4 + len,
                    actual: raw.len(),
                });
            }
            decode_control_response(&raw[4..4 + len])
        }
    }

    impl Drop for OverlappedPipeClient {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    fn read_overlapped(handle: HANDLE, timeout_ms: u32) -> Result<Vec<u8>, ProtoError> {
        let event = unsafe { CreateEventW(None, true, false, None) }
            .map_err(|e| ProtoError::Ipc(format!("CreateEventW failed: {e}")))?;
        let mut ov = OVERLAPPED {
            hEvent: event,
            ..Default::default()
        };
        let mut buf = vec![0u8; 65536];
        let mut bytes_read = 0u32;
        let res = unsafe { ReadFile(handle, Some(&mut buf), Some(&mut bytes_read), Some(&mut ov)) };
        let result = match res {
            Ok(()) => {
                buf.truncate(bytes_read as usize);
                Ok(buf)
            }
            Err(_) => {
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    let w = unsafe { WaitForSingleObject(event, timeout_ms) };
                    if w == WAIT_OBJECT_0 {
                        let mut transferred = 0u32;
                        unsafe { GetOverlappedResult(handle, &ov, &mut transferred, false) }
                            .map_err(|e| ProtoError::Ipc(format!("Read Overlapped: {e}")))?;
                        buf.truncate(transferred as usize);
                        Ok(buf)
                    } else {
                        unsafe {
                            let _ = CancelIoEx(handle, Some(&ov));
                        }
                        Err(ProtoError::Ipc(format!(
                            "Named pipe read timed out after {timeout_ms} ms"
                        )))
                    }
                } else {
                    Err(ProtoError::Ipc(format!("ReadFile failed: {err:?}")))
                }
            }
        };
        unsafe {
            let _ = CloseHandle(event);
        }
        result
    }

    fn write_overlapped(handle: HANDLE, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
        let event = unsafe { CreateEventW(None, true, false, None) }
            .map_err(|e| ProtoError::Ipc(format!("CreateEventW failed: {e}")))?;
        let mut ov = OVERLAPPED {
            hEvent: event,
            ..Default::default()
        };
        let mut written = 0u32;
        let res = unsafe { WriteFile(handle, Some(data), Some(&mut written), Some(&mut ov)) };
        let result = match res {
            Ok(()) => Ok(()),
            Err(_) => {
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    let w = unsafe { WaitForSingleObject(event, timeout_ms) };
                    if w == WAIT_OBJECT_0 {
                        let mut transferred = 0u32;
                        unsafe { GetOverlappedResult(handle, &ov, &mut transferred, false) }
                            .map_err(|e| ProtoError::Ipc(format!("Write Overlapped: {e}")))
                    } else {
                        unsafe {
                            let _ = CancelIoEx(handle, Some(&ov));
                        }
                        Err(ProtoError::Ipc(format!(
                            "Named pipe write timed out after {timeout_ms} ms"
                        )))
                    }
                } else {
                    Err(ProtoError::Ipc(format!("WriteFile failed: {err:?}")))
                }
            }
        };
        unsafe {
            let _ = CloseHandle(event);
        }
        result
    }
}

#[cfg(windows)]
pub use win_pipe::{OverlappedPipeClient, OverlappedPipeServer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_pipe_name_and_codec_roundtrip() {
        let name = control_pipe_name(4242);
        assert_eq!(name, r"\\.\pipe\skystrike-ctrl-4242");

        let req_bytes =
            encode_control_request(&ControlRequest::Snapshot { hwnd: Some(0x1234) }).unwrap();
        let req_len =
            u32::from_le_bytes([req_bytes[0], req_bytes[1], req_bytes[2], req_bytes[3]]) as usize;
        assert_eq!(
            decode_control_request(&req_bytes[4..4 + req_len]).unwrap(),
            ControlRequest::Snapshot { hwnd: Some(0x1234) }
        );

        let resp_bytes = encode_control_response(&ControlResponse::SnapshotReady {
            generation: 7,
            node_count: 19,
        })
        .unwrap();
        let resp_len =
            u32::from_le_bytes([resp_bytes[0], resp_bytes[1], resp_bytes[2], resp_bytes[3]])
                as usize;
        assert_eq!(
            decode_control_response(&resp_bytes[4..4 + resp_len]).unwrap(),
            ControlResponse::SnapshotReady {
                generation: 7,
                node_count: 19
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn overlapped_named_pipe_loopback_roundtrip() {
        let pipe = control_pipe_name(std::process::id());
        let mut server = OverlappedPipeServer::create(&pipe).unwrap();
        let pipe_client = pipe.clone();

        let handle = std::thread::spawn(move || {
            let mut client = OverlappedPipeClient::connect(&pipe_client).unwrap();
            client.exchange(&ControlRequest::Ping, 1100).unwrap()
        });

        server.wait_for_client(1100).unwrap();
        let raw = server.read_message(1100).unwrap();
        let req = decode_control_request(&raw[4..]).unwrap();
        assert_eq!(req, ControlRequest::Ping);
        let reply = encode_control_response(&ControlResponse::Pong {
            pid: std::process::id(),
        })
        .unwrap();
        server.write_message(&reply, 1100).unwrap();
        let resp = handle.join().unwrap();
        server.disconnect();

        assert_eq!(
            resp,
            ControlResponse::Pong {
                pid: std::process::id()
            }
        );
    }
}
