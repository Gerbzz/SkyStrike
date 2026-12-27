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
    SnapshotFor { hwnd: Option<i64>, request_id: u64 },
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
    use std::cell::UnsafeCell;
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, HANDLE,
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

    /// One operation owns its event and stable OVERLAPPED address. The calling
    /// pipe worker keeps its heap buffer alive through finish(), even on timeout.
    struct Operation {
        event: HANDLE,
        // The kernel can still be mutating Internal/InternalHigh while we
        // inspect the event. Never borrow the in-flight OVERLAPPED as &T.
        state: Box<UnsafeCell<OVERLAPPED>>,
    }

    impl Operation {
        fn new() -> Result<Self, ProtoError> {
            let event = unsafe { CreateEventW(None, true, false, None) }
                .map_err(|e| ProtoError::Ipc(format!("CreateEventW failed: {e}")))?;
            Ok(Self {
                event,
                state: Box::new(UnsafeCell::new(OVERLAPPED {
                    hEvent: event,
                    ..Default::default()
                })),
            })
        }

        fn finish(
            &self,
            handle: HANDLE,
            submitted: windows::core::Result<()>,
            timeout_ms: u32,
        ) -> Result<u32, ProtoError> {
            let mut timed_out = false;
            if let Err(e) = submitted {
                if e.code() != ERROR_IO_PENDING.to_hresult() {
                    return Err(ProtoError::Ipc(format!("Pipe I/O submission failed: {e}")));
                }
                if unsafe { WaitForSingleObject(self.event, timeout_ms) } != WAIT_OBJECT_0 {
                    // CancelIoEx merely requests cancellation. Even ERROR_NOT_FOUND
                    // may mean that a completion just won the race. Always drain.
                    timed_out = true;
                    let _ = unsafe { CancelIoEx(handle, Some(self.state.get())) };
                }
            }
            let mut transferred = 0;
            loop {
                // The pipe's exclusive borrow, operation, manual-reset event
                // and heap buffer all outlive this blocking completion wait.
                let result = unsafe {
                    GetOverlappedResult(handle, self.state.get(), &mut transferred, true)
                };
                if matches!(&result, Err(e) if e.code() == ERROR_IO_INCOMPLETE.to_hresult()
                    || e.code() == ERROR_IO_PENDING.to_hresult())
                {
                    continue;
                }
                if timed_out {
                    return Err(ProtoError::Ipc(format!(
                        "Named pipe operation timed out after {timeout_ms} ms"
                    )));
                }
                return result
                    .map(|_| transferred)
                    .map_err(|e| ProtoError::Ipc(format!("Pipe I/O failed: {e}")));
            }
        }
    }

    impl Drop for Operation {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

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
            let op = Operation::new()?;
            let submitted = unsafe { ConnectNamedPipe(self.handle, Some(op.state.get())) };
            if matches!(&submitted, Err(e) if e.code()==ERROR_PIPE_CONNECTED.to_hresult()) {
                return Ok(());
            }
            op.finish(self.handle, submitted, timeout_ms).map(|_| ())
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
            if raw.len() - 4 != len {
                return Err(ProtoError::Ipc("Invalid pipe response length".into()));
            }
            decode_control_response(&raw[4..])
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
        let op = Operation::new()?;
        let mut buf = vec![0u8; 65536];
        let submitted = unsafe { ReadFile(handle, Some(&mut buf), None, Some(op.state.get())) };
        let read = op.finish(handle, submitted, timeout_ms)?;
        buf.truncate(read as usize);
        Ok(buf)
    }

    fn write_overlapped(handle: HANDLE, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
        let op = Operation::new()?;
        let buf = data.to_vec().into_boxed_slice();
        let submitted = unsafe { WriteFile(handle, Some(&buf), None, Some(op.state.get())) };
        let written = op.finish(handle, submitted, timeout_ms)?;
        if written as usize != buf.len() {
            return Err(ProtoError::Ipc("Incomplete named pipe write".into()));
        }
        Ok(())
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

    #[cfg(windows)]
    #[test]
    fn cancelled_connect_read_and_write_drain_before_reuse_or_drop() {
        let name = format!("{}-cancel", control_pipe_name(std::process::id()));
        let mut server = OverlappedPipeServer::create(&name).unwrap();
        assert!(
            server
                .wait_for_client(1)
                .unwrap_err()
                .to_string()
                .contains("timed out")
        );
        let client = OverlappedPipeClient::connect(&name).unwrap();
        server.wait_for_client(500).unwrap();
        for _ in 0..4 {
            assert!(
                server
                    .read_message(1)
                    .unwrap_err()
                    .to_string()
                    .contains("timed out")
            );
        }
        let error = server.write_message(&vec![1; 1024 * 1024], 1).unwrap_err();
        assert!(error.to_string().contains("timed out"), "{error}");
        drop(client);
    }
}
