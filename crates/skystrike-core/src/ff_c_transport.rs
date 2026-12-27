//! Low-latency loopback WebSocket transport, Windows-safe socket reader pipe,
//! timeout guard, and in-memory test pair.
//!
//! Clean-room pure-Rust port of Freefall's `clients/core/src/transport.rs`
//! using only `std` (RFC 6455 client & server framing and handshake built in,
//! zero external dependencies, zero `unsafe`).
//!
//! Connects only over plain `ws://` to a local loopback address (`127.0.0.1`,
//! `::1`, or `localhost`) and never sets `SO_RCVTIMEO` on the socket so
//! Windows never hits `WSA_IO_PENDING` (os error 997) after a read timeout.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Required WebSocket path for local brain sessions.
pub const SESSION_PATH: &str = "/v1/session";

/// Chunks the reader thread may hand over before it waits for `recv` to catch
/// up (at most 64 KiB each), so a busy brain is held back by TCP, not memory.
pub const PIPE_CHUNKS: usize = 64;

/// Maximum bytes read per socket syscall by the reader thread.
pub const PIPE_CHUNK_SIZE: usize = 64 * 1024;

/// A write that cannot finish for this long means the brain has stopped
/// reading (a wedged planner, a full socket buffer). Long enough to ride out
/// a slow planner turn, short enough that a wedged brain does not hang the
/// client forever with nothing on screen and no way out but Ctrl-C.
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum single WebSocket frame or reassembled message payload accepted (64 MiB).
pub const MAX_FRAME_SIZE: usize = 64 * 1024 * 1024;

/// Maximum HTTP upgrade handshake header block accepted (16 KiB).
pub const MAX_HANDSHAKE_HEADER_BYTES: usize = 16 * 1024;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const OP_CONT: u8 = 0x0;
const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;

/// One message received from a [`Transport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Incoming {
    Text(String),
    Binary(Vec<u8>),
    Closed,
}

/// Bidirectional framed message transport between the client and brain.
pub trait Transport {
    fn send_text(&mut self, text: String) -> Result<(), String>;
    fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String>;
    /// `None` when nothing arrived within `timeout`.
    fn recv(&mut self, timeout: Duration) -> Result<Option<Incoming>, String>;
    /// The reason the brain gave when it closed the connection, if any.
    fn close_reason(&self) -> Option<String> {
        None
    }
}

fn parse_ws_url(url: &str) -> Result<(SocketAddr, &str, String), String> {
    let rest = url
        .strip_prefix("ws://")
        .ok_or("only ws:// to a local brain is supported")?;
    let (authority, path) = rest
        .split_once('/')
        .map(|(a, p)| (a, format!("/{p}")))
        .unwrap_or((rest, String::new()));
    if path != SESSION_PATH {
        return Err(format!("brain URL must end in {SESSION_PATH}"));
    }
    if authority.contains('@') {
        return Err("no credentials in the brain URL".into());
    }
    let addrs: Vec<SocketAddr> = authority
        .to_socket_addrs()
        .map_err(|e| format!("bad brain address: {e}"))?
        .collect();
    let addr = addrs.first().copied().ok_or("bad brain address")?;
    if !addrs.iter().all(|a| a.ip().is_loopback()) {
        return Err("the brain must be on this machine (loopback)".into());
    }
    Ok((addr, authority, path))
}

/// Parse `ws://HOST:PORT/v1/session` and refuse anything that is not loopback.
pub fn loopback_addr(url: &str) -> Result<SocketAddr, String> {
    parse_ws_url(url).map(|(addr, _, _)| addr)
}

/// `timeout` from now, or a year from now when that would overflow.
pub fn deadline_after(timeout: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(timeout)
        .or_else(|| now.checked_add(Duration::from_secs(365 * 24 * 3600)))
        .unwrap_or(now)
}

/// Format an HTTP status error returned during a WebSocket upgrade.
///
/// A plain HTTP answer means something else owns the port (Docker Desktop on
/// 8765 in Freefall issue 1048): name that instead of a bare HTTP status.
fn non_brain_http_error(addr: SocketAddr, status: u16) -> String {
    format!(
        "something other than a Freefall brain answered on {addr} (HTTP {status}). \
         Another program may own that port: start the brain with --port and pass --brain with the same port."
    )
}

/// A write that timed out means the brain is not reading: say so, rather
/// than the bare OS error, and end the session instead of hanging.
fn classify_write_error(e: io::Error) -> String {
    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
        return "the brain stopped reading (write timed out)".into();
    }
    e.to_string()
}

/// The reader thread is gone without saying why (it always sends one last
/// message before it exits), so the stream cannot be trusted to have ended.
fn reader_gone() -> io::Error {
    io::Error::other("stopped without an end of stream")
}

/// The brain socket's bytes, read by a thread of their own.
///
/// The socket is never polled with a read timeout (`SO_RCVTIMEO`). On Windows a
/// blocking recv that times out leaves the socket in an indeterminate state,
/// and a later call failed with `WSA_IO_PENDING` ("Overlapped I/O operation is
/// in progress", os error 997), which ended the session. Instead one thread
/// blocks in `read` with no timeout and hands each chunk over a channel;
/// `recv` waits on the channel for at most its timeout. Writes stay blocking
/// writes on the socket, as before. Dropping the pipe shuts the socket down;
/// the thread ends when the brain closes its end (on Windows, a shutdown does
/// not wake a read that is already blocked, so a brain that hangs with the
/// socket open keeps one parked thread until it closes or exits).
struct Pipe {
    tcp: TcpStream,
    rx: Receiver<io::Result<Vec<u8>>>,
    buf: Vec<u8>,
    pos: usize,
    /// The reader thread stopped: end of stream, or the error in `err`.
    done: bool,
    /// The reader's error, handed to the next read once.
    err: Option<io::Error>,
    /// While set (the handshake), reads wait for data until this instant.
    block_until: Option<Instant>,
}

impl Pipe {
    fn new(tcp: TcpStream) -> io::Result<Pipe> {
        let mut reader = tcp.try_clone()?;
        let (tx, rx) = mpsc::sync_channel(PIPE_CHUNKS);
        std::thread::Builder::new()
            .name("brain-socket-reader".into())
            .spawn(move || {
                let mut chunk = vec![0u8; PIPE_CHUNK_SIZE];
                loop {
                    let (msg, last) = match reader.read(&mut chunk) {
                        Ok(0) => (Ok(Vec::new()), true),
                        Ok(n) => (Ok(chunk[..n].to_vec()), false),
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(e) => (Err(e), true),
                    };
                    if tx.send(msg).is_err() || last {
                        return; // the transport is gone, or the socket is done
                    }
                }
            })?;
        Ok(Pipe {
            tcp,
            rx,
            buf: Vec::new(),
            pos: 0,
            done: false,
            err: None,
            block_until: None,
        })
    }

    /// Wait up to `timeout` for bytes (or the end of the stream) to read.
    fn wait(&mut self, timeout: Duration) {
        if self.pos < self.buf.len() || self.done {
            return;
        }
        match self.rx.recv_timeout(timeout) {
            Ok(next) => self.take(next),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => self.take(Err(reader_gone())),
        }
    }

    fn take(&mut self, next: io::Result<Vec<u8>>) {
        match next {
            Ok(bytes) if bytes.is_empty() => self.done = true,
            Ok(bytes) => {
                self.buf = bytes;
                self.pos = 0;
            }
            Err(e) => {
                self.done = true;
                // A socket timeout here must never read as "no data yet": those
                // kinds become Other. Every other kind is kept (a reset after a
                // close still reads as the connection closing).
                let kind = match e.kind() {
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {
                        ErrorKind::Other
                    }
                    kind => kind,
                };
                self.err = Some(io::Error::new(kind, format!("brain socket reader: {e}")));
            }
        }
    }
}

impl Read for Pipe {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        if self.pos >= self.buf.len() && !self.done {
            let next = match self.block_until {
                Some(until) => self
                    .rx
                    .recv_timeout(until.saturating_duration_since(Instant::now()))
                    .map_err(|e| match e {
                        RecvTimeoutError::Timeout => Some(io::Error::from(ErrorKind::TimedOut)),
                        RecvTimeoutError::Disconnected => None,
                    }),
                None => self.rx.try_recv().map_err(|e| match e {
                    TryRecvError::Empty => Some(io::Error::from(ErrorKind::WouldBlock)),
                    TryRecvError::Disconnected => None,
                }),
            };
            match next {
                Ok(next) => self.take(next),
                Err(None) => self.take(Err(reader_gone())),
                Err(Some(e)) => return Err(e),
            }
            if let Some(e) = self.err.take() {
                return Err(e);
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Write for Pipe {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.tcp.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.tcp.flush()
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        // Wakes the reader thread out of its blocking read so it can exit.
        let _ = self.tcp.shutdown(Shutdown::Both);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Client,
    Server,
}

struct MaskRng {
    state: u64,
}

impl MaskRng {
    fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let s1 = RandomState::new().hash_one((seq, now_ns));
        let s2 = RandomState::new().hash_one((Instant::now(), seq.rotate_left(17)));
        Self {
            state: s1 ^ s2.rotate_left(31) ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_mask(&mut self) -> [u8; 4] {
        (self.next_u64() as u32).to_ne_bytes()
    }

    fn next_nonce16(&mut self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.next_u64().to_le_bytes());
        out[8..].copy_from_slice(&self.next_u64().to_le_bytes());
        out
    }
}

/// Pure-Rust SHA-1 (FIPS 180-4) used exclusively for RFC 6455
/// `Sec-WebSocket-Accept` handshake validation.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut digest = [0u8; 20];
    digest[0..4].copy_from_slice(&h0.to_be_bytes());
    digest[4..8].copy_from_slice(&h1.to_be_bytes());
    digest[8..12].copy_from_slice(&h2.to_be_bytes());
    digest[12..16].copy_from_slice(&h3.to_be_bytes());
    digest[16..20].copy_from_slice(&h4.to_be_bytes());
    digest
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, remainder) = input.as_chunks::<3>();
    for c in chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    match remainder {
        [b0] => {
            let n = (*b0 as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            let n = ((*b0 as u32) << 16) | ((*b1 as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Computes the RFC 6455 §1.3 `Sec-WebSocket-Accept` header value for `key`.
pub fn ws_accept_key(key: &str) -> String {
    let mut buf = Vec::with_capacity(key.len() + WS_GUID.len());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&buf))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|idx| idx + 4)
}

fn read_http_head(pipe: &mut Pipe) -> Result<(String, Vec<u8>), String> {
    let mut raw = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(end) = find_header_end(&raw) {
            let head = std::str::from_utf8(&raw[..end - 4])
                .map_err(|_| "handshake failed: invalid UTF-8 in HTTP headers".to_string())?
                .to_owned();
            let leftover = raw[end..].to_vec();
            return Ok((head, leftover));
        }
        if raw.len() >= MAX_HANDSHAKE_HEADER_BYTES {
            return Err("handshake failed: HTTP headers exceed limit".into());
        }
        match pipe.read(&mut chunk) {
            Ok(0) => return Err("handshake failed: connection closed before HTTP response".into()),
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("handshake failed: {e}")),
        }
    }
}

fn parse_http_headers(head: &str) -> (&str, Vec<(String, String)>) {
    let mut lines = head.split("\r\n");
    let first_line = lines.next().unwrap_or("");
    let mut headers = Vec::new();
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), val.trim().to_owned()));
        }
    }
    (first_line, headers)
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

fn header_has_token(value: &str, token: &str) -> bool {
    value
        .split(',')
        .any(|part| part.trim().eq_ignore_ascii_case(token))
}

fn client_handshake(
    pipe: &mut Pipe,
    addr: SocketAddr,
    authority: &str,
    path: &str,
    rng: &mut MaskRng,
) -> Result<Vec<u8>, String> {
    let key = base64_encode(&rng.next_nonce16());
    let expected_accept = ws_accept_key(&key);
    let request = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: {authority}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         \r\n"
    );
    pipe.write_all(request.as_bytes())
        .and_then(|()| pipe.flush())
        .map_err(|e| format!("handshake failed: {e}"))?;

    let (head, leftover) = read_http_head(pipe)?;
    let (status_line, headers) = parse_http_headers(&head);
    let mut parts = status_line.split_ascii_whitespace();
    let version = parts.next().unwrap_or("");
    let status_str = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(format!(
            "handshake failed: malformed HTTP response line '{status_line}'"
        ));
    }
    let status: u16 = status_str
        .parse()
        .map_err(|_| format!("handshake failed: invalid HTTP status '{status_str}'"))?;
    if status != 101 {
        return Err(non_brain_http_error(addr, status));
    }
    let upgrade = find_header(&headers, "upgrade").unwrap_or("");
    if !upgrade.eq_ignore_ascii_case("websocket") {
        return Err(format!(
            "handshake failed: unexpected Upgrade header '{upgrade}'"
        ));
    }
    let connection = find_header(&headers, "connection").unwrap_or("");
    if !header_has_token(connection, "upgrade") {
        return Err(format!(
            "handshake failed: missing Upgrade token in Connection header '{connection}'"
        ));
    }
    let accept = find_header(&headers, "sec-websocket-accept").unwrap_or("");
    if accept != expected_accept {
        return Err("handshake failed: Sec-WebSocket-Accept mismatch".into());
    }
    Ok(leftover)
}

fn server_handshake(pipe: &mut Pipe) -> Result<Vec<u8>, String> {
    let (head, leftover) = read_http_head(pipe)?;
    let (req_line, headers) = parse_http_headers(&head);
    let mut parts = req_line.split_ascii_whitespace();
    let method = parts.next().unwrap_or("");
    if !method.eq_ignore_ascii_case("GET") {
        return Err(format!(
            "handshake failed: expected GET request, got '{method}'"
        ));
    }
    let key = find_header(&headers, "sec-websocket-key")
        .filter(|k| !k.is_empty())
        .ok_or_else(|| "handshake failed: missing Sec-WebSocket-Key".to_string())?;
    let accept = ws_accept_key(key);
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accept}\r\n\
         \r\n"
    );
    pipe.write_all(response.as_bytes())
        .and_then(|()| pipe.flush())
        .map_err(|e| format!("handshake failed: {e}"))?;
    Ok(leftover)
}

#[derive(Debug)]
struct RawFrame {
    fin: bool,
    opcode: u8,
    payload: Vec<u8>,
}

fn encode_frame(opcode: u8, fin: bool, payload: &[u8], mask: Option<[u8; 4]>) -> Vec<u8> {
    let len = payload.len();
    let extra_len = if len <= 125 {
        0
    } else if len <= u16::MAX as usize {
        2
    } else {
        8
    };
    let mask_len = if mask.is_some() { 4 } else { 0 };
    let mut out = Vec::with_capacity(2 + extra_len + mask_len + len);

    let b0 = (if fin { 0x80 } else { 0 }) | (opcode & 0x0F);
    let mask_bit = if mask.is_some() { 0x80 } else { 0 };
    out.push(b0);
    if len <= 125 {
        out.push(mask_bit | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(mask_bit | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(mask_bit | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    if let Some(m) = mask {
        out.extend_from_slice(&m);
        for (i, &b) in payload.iter().enumerate() {
            out.push(b ^ m[i & 3]);
        }
    } else {
        out.extend_from_slice(payload);
    }
    out
}

/// Low-latency RFC 6455 WebSocket transport backed by [`Pipe`].
pub struct WsTransport {
    pipe: Pipe,
    role: Role,
    rng: MaskRng,
    read_buf: Vec<u8>,
    read_pos: usize,
    frag_opcode: Option<u8>,
    frag_buf: Vec<u8>,
    close_reason: Option<String>,
    close_sent: bool,
    closed: bool,
}

impl WsTransport {
    /// Connect to a local loopback WebSocket brain using [`WRITE_TIMEOUT`].
    pub fn connect(url: &str, timeout: Duration) -> Result<Self, String> {
        Self::connect_with(url, timeout, WRITE_TIMEOUT)
    }

    /// Connect with a custom `write_timeout` bounding one frame write (tests use a short one).
    pub fn connect_with(
        url: &str,
        timeout: Duration,
        write_timeout: Duration,
    ) -> Result<Self, String> {
        let (addr, authority, path) = parse_ws_url(url)?;
        let stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("cannot reach the brain: {e}"))?;
        stream.set_nodelay(true).ok();
        // Writes stay blocking writes on the socket, bounded by SO_SNDTIMEO; a
        // write that times out ends the session (see `classify_write_error`).
        // Reads never use a socket timeout: the reader thread in `Pipe` waits instead.
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        let mut pipe = Pipe::new(stream).map_err(|e| e.to_string())?;
        pipe.block_until = Some(deadline_after(timeout));
        let mut rng = MaskRng::new();
        let leftover = client_handshake(&mut pipe, addr, authority, &path, &mut rng)?;
        pipe.block_until = None;
        Ok(WsTransport {
            pipe,
            role: Role::Client,
            rng,
            read_buf: leftover,
            read_pos: 0,
            frag_opcode: None,
            frag_buf: Vec::new(),
            close_reason: None,
            close_sent: false,
            closed: false,
        })
    }

    /// Accept an inbound RFC 6455 WebSocket connection on an already-accepted TCP socket.
    pub fn accept(stream: TcpStream, timeout: Duration) -> Result<Self, String> {
        Self::accept_with(stream, timeout, WRITE_TIMEOUT)
    }

    /// Accept an inbound RFC 6455 WebSocket connection with an explicit `write_timeout`.
    pub fn accept_with(
        stream: TcpStream,
        timeout: Duration,
        write_timeout: Duration,
    ) -> Result<Self, String> {
        stream.set_nodelay(true).ok();
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| e.to_string())?;
        let mut pipe = Pipe::new(stream).map_err(|e| e.to_string())?;
        pipe.block_until = Some(deadline_after(timeout));
        let leftover = server_handshake(&mut pipe)?;
        pipe.block_until = None;
        Ok(WsTransport {
            pipe,
            role: Role::Server,
            rng: MaskRng::new(),
            read_buf: leftover,
            read_pos: 0,
            frag_opcode: None,
            frag_buf: Vec::new(),
            close_reason: None,
            close_sent: false,
            closed: false,
        })
    }

    /// Send an RFC 6455 Close frame with an optional status code and UTF-8 reason.
    pub fn close(&mut self, code: Option<u16>, reason: Option<&str>) -> Result<(), String> {
        if self.close_sent {
            return Ok(());
        }
        self.close_sent = true;
        let mut payload = Vec::new();
        if let Some(reason_text) = reason {
            let status = code.unwrap_or(1000);
            payload.extend_from_slice(&status.to_be_bytes());
            let mut end = reason_text.len().min(123);
            while !reason_text.is_char_boundary(end) {
                end -= 1;
            }
            payload.extend_from_slice(&reason_text.as_bytes()[..end]);
        } else if let Some(status) = code {
            payload.extend_from_slice(&status.to_be_bytes());
        }
        self.write_frame(OP_CLOSE, true, &payload)
    }

    /// Send an RFC 6455 Ping control frame (payload at most 125 bytes).
    pub fn send_ping(&mut self, payload: &[u8]) -> Result<(), String> {
        if payload.len() > 125 {
            return Err("ping payload exceeds 125 bytes".into());
        }
        self.write_frame(OP_PING, true, payload)
    }

    fn write_frame(&mut self, opcode: u8, fin: bool, payload: &[u8]) -> Result<(), String> {
        let mask = match self.role {
            Role::Client => Some(self.rng.next_mask()),
            Role::Server => None,
        };
        let frame = encode_frame(opcode, fin, payload, mask);
        self.pipe
            .write_all(&frame)
            .and_then(|()| self.pipe.flush())
            .map_err(classify_write_error)
    }

    fn try_decode_frame(&mut self) -> Result<Option<RawFrame>, String> {
        let avail = &self.read_buf[self.read_pos..];
        if avail.len() < 2 {
            return Ok(None);
        }
        let b0 = avail[0];
        let b1 = avail[1];
        let fin = (b0 & 0x80) != 0;
        let rsv = b0 & 0x70;
        let opcode = b0 & 0x0F;
        if rsv != 0 {
            return Err("protocol error: non-zero RSV bits".into());
        }
        let masked = (b1 & 0x80) != 0;
        match self.role {
            Role::Client if masked => {
                return Err("protocol error: server frame must not be masked".into());
            }
            Role::Server if !masked => {
                return Err("protocol error: client frame must be masked".into());
            }
            _ => {}
        }

        let len7 = (b1 & 0x7F) as usize;
        let (payload_len, hdr_len) = match len7 {
            0..=125 => (len7, 2usize),
            126 => {
                if avail.len() < 4 {
                    return Ok(None);
                }
                let n = u16::from_be_bytes([avail[2], avail[3]]) as usize;
                (n, 4usize)
            }
            _ => {
                if avail.len() < 10 {
                    return Ok(None);
                }
                let raw = u64::from_be_bytes([
                    avail[2], avail[3], avail[4], avail[5], avail[6], avail[7], avail[8], avail[9],
                ]);
                if (raw >> 63) != 0 {
                    return Err("protocol error: 64-bit frame length has MSB set".into());
                }
                let n = usize::try_from(raw)
                    .map_err(|_| "protocol error: frame length overflows usize".to_string())?;
                (n, 10usize)
            }
        };

        if opcode >= 0x8 {
            if !fin {
                return Err("protocol error: fragmented control frame".into());
            }
            if payload_len > 125 {
                return Err("protocol error: control frame payload exceeds 125 bytes".into());
            }
        }
        if payload_len > MAX_FRAME_SIZE {
            return Err(format!(
                "protocol error: frame size {payload_len} exceeds limit {MAX_FRAME_SIZE}"
            ));
        }

        let mask_len = if masked { 4usize } else { 0usize };
        let total_len = hdr_len
            .checked_add(mask_len)
            .and_then(|v| v.checked_add(payload_len))
            .ok_or_else(|| "protocol error: frame length overflow".to_string())?;
        if avail.len() < total_len {
            return Ok(None);
        }

        let payload_start = hdr_len + mask_len;
        let mut payload = avail[payload_start..total_len].to_vec();
        if masked {
            let mask = [
                avail[hdr_len],
                avail[hdr_len + 1],
                avail[hdr_len + 2],
                avail[hdr_len + 3],
            ];
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= mask[i & 3];
            }
        }

        self.read_pos += total_len;
        if self.read_pos == self.read_buf.len() {
            self.read_buf.clear();
            self.read_pos = 0;
        } else if self.read_pos >= PIPE_CHUNK_SIZE {
            self.read_buf.drain(..self.read_pos);
            self.read_pos = 0;
        }

        Ok(Some(RawFrame {
            fin,
            opcode,
            payload,
        }))
    }

    fn handle_frame(&mut self, frame: RawFrame) -> Result<Option<Incoming>, String> {
        match frame.opcode {
            OP_TEXT | OP_BINARY => {
                if self.frag_opcode.is_some() {
                    return Err(
                        "protocol error: data frame received during fragmented message".into(),
                    );
                }
                if frame.fin {
                    if frame.opcode == OP_TEXT {
                        let text = String::from_utf8(frame.payload)
                            .map_err(|_| "protocol error: invalid UTF-8 in text frame")?;
                        Ok(Some(Incoming::Text(text)))
                    } else {
                        Ok(Some(Incoming::Binary(frame.payload)))
                    }
                } else {
                    self.frag_opcode = Some(frame.opcode);
                    self.frag_buf = frame.payload;
                    Ok(None)
                }
            }
            OP_CONT => {
                let Some(orig_op) = self.frag_opcode else {
                    return Err("protocol error: unexpected continuation frame".into());
                };
                if self.frag_buf.len().saturating_add(frame.payload.len()) > MAX_FRAME_SIZE {
                    return Err("protocol error: fragmented message exceeds maximum size".into());
                }
                self.frag_buf.extend_from_slice(&frame.payload);
                if frame.fin {
                    self.frag_opcode = None;
                    let full = std::mem::take(&mut self.frag_buf);
                    if orig_op == OP_TEXT {
                        let text = String::from_utf8(full)
                            .map_err(|_| "protocol error: invalid UTF-8 in text frame")?;
                        Ok(Some(Incoming::Text(text)))
                    } else {
                        Ok(Some(Incoming::Binary(full)))
                    }
                } else {
                    Ok(None)
                }
            }
            OP_PING => {
                // Reply with a Pong carrying the identical payload (RFC 6455 §5.5.3).
                let _ = self.write_frame(OP_PONG, true, &frame.payload);
                Ok(None)
            }
            OP_PONG => Ok(None),
            OP_CLOSE => {
                if frame.payload.len() == 1 {
                    return Err("protocol error: 1-byte close frame payload".into());
                }
                if frame.payload.len() >= 2 {
                    let reason = std::str::from_utf8(&frame.payload[2..])
                        .map_err(|_| "protocol error: invalid UTF-8 in close reason")?;
                    if !reason.is_empty() {
                        self.close_reason = Some(reason.to_owned());
                    }
                }
                if !self.close_sent {
                    self.close_sent = true;
                    let echo = if frame.payload.len() >= 2 {
                        &frame.payload[..2]
                    } else {
                        &[]
                    };
                    let _ = self.write_frame(OP_CLOSE, true, echo);
                }
                self.closed = true;
                Ok(Some(Incoming::Closed))
            }
            other => Err(format!("protocol error: unknown opcode 0x{other:x}")),
        }
    }
}

#[cfg(test)]
impl WsTransport {
    fn socket_read_timeout(&self) -> Option<Duration> {
        self.pipe.tcp.read_timeout().unwrap()
    }

    fn socket_write_timeout(&self) -> Option<Duration> {
        self.pipe.tcp.write_timeout().unwrap()
    }

    fn socket_nodelay(&self) -> bool {
        self.pipe.tcp.nodelay().unwrap()
    }
}

impl Transport for WsTransport {
    fn send_text(&mut self, text: String) -> Result<(), String> {
        if self.closed {
            return Err("connection closed".into());
        }
        self.write_frame(OP_TEXT, true, text.as_bytes())
    }

    fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        if self.closed {
            return Err("connection closed".into());
        }
        self.write_frame(OP_BINARY, true, &bytes)
    }

    fn recv(&mut self, timeout: Duration) -> Result<Option<Incoming>, String> {
        if self.closed {
            return Ok(Some(Incoming::Closed));
        }
        // At least 1 ms, as when recv waited with SO_RCVTIMEO: bytes the brain
        // already sent still get read by a zero-timeout recv.
        let deadline = deadline_after(timeout.max(Duration::from_millis(1)));
        let mut scratch = [0u8; 16 * 1024];
        loop {
            if let Some(frame) = self.try_decode_frame()? {
                if let Some(msg) = self.handle_frame(frame)? {
                    return Ok(Some(msg));
                }
                continue;
            }
            match self.pipe.read(&mut scratch) {
                Ok(0) => {
                    self.closed = true;
                    return Ok(Some(Incoming::Closed));
                }
                Ok(n) => {
                    self.read_buf.extend_from_slice(&scratch[..n]);
                    continue;
                }
                // Only the pipe says WouldBlock (nothing buffered yet); a timeout
                // from the socket itself is an error, not "nothing arrived".
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Ok(None);
                    }
                    self.pipe.wait(left);
                    continue;
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn close_reason(&self) -> Option<String> {
        self.close_reason.clone()
    }
}

/// One end of an in-memory connection.
pub struct MemTransport {
    tx: Sender<Incoming>,
    rx: Receiver<Incoming>,
}

/// Returns `(client end, brain end)` connected in memory for deterministic tests.
pub fn mem_pair() -> (MemTransport, MemTransport) {
    let (a_tx, a_rx) = mpsc::channel();
    let (b_tx, b_rx) = mpsc::channel();
    (
        MemTransport { tx: a_tx, rx: b_rx },
        MemTransport { tx: b_tx, rx: a_rx },
    )
}

impl Transport for MemTransport {
    fn send_text(&mut self, text: String) -> Result<(), String> {
        self.tx
            .send(Incoming::Text(text))
            .map_err(|_| "peer gone".into())
    }

    fn send_binary(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        self.tx
            .send(Incoming::Binary(bytes))
            .map_err(|_| "peer gone".into())
    }

    fn recv(&mut self, timeout: Duration) -> Result<Option<Incoming>, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(m) => Ok(Some(m)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Ok(Some(Incoming::Closed)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc6455_accept_key_matches_spec_vector() {
        // RFC 6455 §1.3 canonical opening handshake example.
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn only_loopback_brains() {
        assert!(loopback_addr("ws://127.0.0.1:8765/v1/session").is_ok());
        assert!(loopback_addr("ws://[::1]:8765/v1/session").is_ok());
        assert!(loopback_addr("ws://10.0.0.2:8765/v1/session").is_err());
        assert!(loopback_addr("ws://8.8.8.8:80/v1/session").is_err());
        assert!(loopback_addr("wss://127.0.0.1:8765/v1/session").is_err());
        assert!(loopback_addr("ws://127.0.0.1:8765/other").is_err());
        let with_credentials = format!("ws://user{}127.0.0.1:8765/v1/session", '@');
        assert!(loopback_addr(&with_credentials).is_err());
    }

    #[test]
    fn a_plain_http_answer_names_the_likely_port_owner() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
        });
        let url = format!("ws://127.0.0.1:{port}/v1/session");
        let error = match WsTransport::connect(&url, Duration::from_secs(5)) {
            Ok(_) => panic!("a plain HTTP answer is not a brain"),
            Err(e) => e,
        };
        server.join().unwrap();
        assert!(
            error.contains("something other than a Freefall brain"),
            "{error}"
        );
        assert!(error.contains("404"), "{error}");
        assert!(error.contains("--port"), "{error}");
    }

    /// A pipe whose reader thread is replaced by `feed`: what it sends is what
    /// the reader would have handed over.
    fn pipe_fed_by(feed: impl FnOnce(std::sync::mpsc::SyncSender<io::Result<Vec<u8>>>)) -> Pipe {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let tcp = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(PIPE_CHUNKS);
        feed(tx);
        Pipe {
            tcp,
            rx,
            buf: Vec::new(),
            pos: 0,
            done: false,
            err: None,
            block_until: None,
        }
    }

    #[test]
    fn a_reader_error_is_never_mistaken_for_a_timeout() {
        // A read timeout from the socket itself must end the session, not be
        // taken by `recv` as "nothing yet" and waited on forever.
        for kind in [
            ErrorKind::TimedOut,
            ErrorKind::WouldBlock,
            ErrorKind::Interrupted,
        ] {
            let mut pipe = pipe_fed_by(|tx| tx.send(Err(io::Error::from(kind))).unwrap());
            pipe.wait(Duration::from_millis(100));
            let e = pipe.read(&mut [0u8; 8]).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::Other, "{kind:?}");
            assert!(e.to_string().starts_with("brain socket reader:"), "{e}");
        }
        // Any other kind is kept, so the transport still reads a reset after a
        // close as the connection closing.
        let mut pipe = pipe_fed_by(|tx| {
            tx.send(Err(io::Error::from(ErrorKind::ConnectionReset)))
                .unwrap()
        });
        pipe.wait(Duration::from_millis(100));
        let e = pipe.read(&mut [0u8; 8]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ConnectionReset);
        assert!(e.to_string().starts_with("brain socket reader:"), "{e}");
    }

    #[test]
    fn a_reader_that_stops_without_a_word_is_an_error_not_a_clean_end() {
        let mut pipe = pipe_fed_by(drop);
        let e = pipe.read(&mut [0u8; 8]).unwrap_err();
        assert!(e.to_string().contains("brain socket reader"), "{e}");
        let mut waited = pipe_fed_by(drop);
        waited.wait(Duration::from_millis(100));
        assert!(waited.read(&mut [0u8; 8]).is_err());
    }

    #[test]
    fn a_clean_end_of_stream_reads_as_zero_bytes() {
        let mut pipe = pipe_fed_by(|tx| tx.send(Ok(Vec::new())).unwrap());
        pipe.wait(Duration::from_millis(100));
        assert_eq!(pipe.read(&mut [0u8; 8]).unwrap(), 0);
    }

    #[test]
    fn the_reader_queue_is_bounded() {
        // Backpressure: a brain that floods the socket waits on TCP, not on memory.
        let (tx, _rx) = std::sync::mpsc::sync_channel::<io::Result<Vec<u8>>>(PIPE_CHUNKS);
        for _ in 0..PIPE_CHUNKS {
            tx.try_send(Ok(vec![0])).unwrap();
        }
        assert!(tx.try_send(Ok(vec![0])).is_err());
    }

    #[test]
    fn a_huge_timeout_does_not_overflow() {
        assert!(deadline_after(Duration::MAX) > Instant::now());
    }

    #[test]
    fn write_timeout_errors_are_classified_clearly() {
        assert_eq!(
            classify_write_error(io::Error::from(ErrorKind::TimedOut)),
            "the brain stopped reading (write timed out)"
        );
        assert_eq!(
            classify_write_error(io::Error::from(ErrorKind::WouldBlock)),
            "the brain stopped reading (write timed out)"
        );
        let broken = classify_write_error(io::Error::new(ErrorKind::BrokenPipe, "broken pipe"));
        assert!(broken.contains("broken pipe"), "{broken}");
    }

    /// A brain on a loopback port that runs `serve` on the accepted WebSocket.
    fn brain<F>(serve: F) -> (String, std::thread::JoinHandle<()>)
    where
        F: FnOnce(WsTransport) + Send + 'static,
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}{SESSION_PATH}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            let ws = WsTransport::accept(s, Duration::from_secs(5)).unwrap();
            serve(ws);
        });
        (url, handle)
    }

    #[test]
    fn ws_never_polls_with_a_socket_read_timeout() {
        // On Windows a blocking recv that hits SO_RCVTIMEO leaves the socket in an
        // indeterminate state; it later failed with WSA_IO_PENDING (os error 997).
        let (url, brain) = brain(|mut ws| {
            ws.send_text("hello".into()).unwrap();
            let _ = ws.recv(Duration::from_secs(5));
        });
        let mut t =
            WsTransport::connect_with(&url, Duration::from_secs(5), Duration::from_millis(500))
                .unwrap();
        assert_eq!(t.socket_read_timeout(), None);
        assert_eq!(t.socket_write_timeout(), Some(Duration::from_millis(500)));
        assert!(t.socket_nodelay());
        assert_eq!(
            t.recv(Duration::from_secs(5)).unwrap(),
            Some(Incoming::Text("hello".into()))
        );
        assert_eq!(t.recv(Duration::from_millis(20)).unwrap(), None);
        assert_eq!(t.socket_read_timeout(), None);
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn ws_messages_survive_many_short_timeouts() {
        // Halfway, the brain waits until the client has timed out on an empty
        // socket at least once (a signal, with a 10 s guard), so the timeouts
        // this test is about always happen; the 30 ms pauses alone could all
        // pass unseen while a busy runner kept the client off the CPU.
        let (timed_out_tx, timed_out_rx) = std::sync::mpsc::channel::<()>();
        let (url, brain) = brain(move |mut ws| {
            for n in 0..200 {
                ws.send_text(format!("m{n}")).unwrap();
                if n % 50 == 0 {
                    std::thread::sleep(Duration::from_millis(30));
                }
                if n == 100 {
                    let _ = timed_out_rx.recv_timeout(Duration::from_secs(10));
                }
            }
            ws.send_binary(vec![9u8; 200_000]).unwrap();
            // Echo what the client sends, then close.
            match ws.recv(Duration::from_secs(5)).unwrap() {
                Some(Incoming::Text(s)) => ws.send_text(s).unwrap(),
                other => panic!("expected echo text, got {other:?}"),
            }
            ws.close(Some(1000), None).unwrap();
            while !matches!(
                ws.recv(Duration::from_secs(2)),
                Ok(Some(Incoming::Closed)) | Err(_)
            ) {}
        });
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        let mut texts = Vec::new();
        let mut binary = None;
        let mut timeouts = 0;
        let deadline = Instant::now() + Duration::from_secs(10);
        while binary.is_none() && Instant::now() < deadline {
            match t.recv(Duration::from_millis(1)).unwrap() {
                Some(Incoming::Text(s)) => texts.push(s),
                Some(Incoming::Binary(b)) => binary = Some(b),
                Some(Incoming::Closed) => panic!("closed early"),
                None => {
                    timeouts += 1;
                    let _ = timed_out_tx.send(());
                }
            }
        }
        assert_eq!(texts, (0..200).map(|n| format!("m{n}")).collect::<Vec<_>>());
        assert_eq!(binary.unwrap().len(), 200_000);
        assert!(timeouts > 0, "short timeouts happened in between");
        t.send_text("ping me".into()).unwrap();
        assert_eq!(
            t.recv(Duration::from_secs(5)).unwrap(),
            Some(Incoming::Text("ping me".into()))
        );
        assert_eq!(
            t.recv(Duration::from_secs(5)).unwrap(),
            Some(Incoming::Closed)
        );
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn ws_timeout_waits_about_as_long_as_asked() {
        let (url, brain) = brain(|mut ws| {
            std::thread::sleep(Duration::from_millis(1000));
            ws.send_text("late".into()).unwrap();
            let _ = ws.recv(Duration::from_secs(5));
        });
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        let start = Instant::now();
        assert_eq!(t.recv(Duration::from_millis(100)).unwrap(), None);
        let waited = start.elapsed();
        // The message comes 1 s in: the wide upper bound leaves room for a
        // busy CI runner and still shows recv returned at its own timeout.
        assert!(
            waited >= Duration::from_millis(90) && waited < Duration::from_millis(800),
            "{waited:?}"
        );
        // Woken by the message, not by the end of the timeout.
        let start = Instant::now();
        assert_eq!(
            t.recv(Duration::from_secs(10)).unwrap(),
            Some(Incoming::Text("late".into()))
        );
        assert!(start.elapsed() < Duration::from_secs(5));
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn ws_a_zero_timeout_still_reads_what_the_brain_already_sent() {
        // Like the old SO_RCVTIMEO path (at least 1 ms), recv(ZERO) gives the
        // socket a moment: a message the brain has sent is not left behind.
        const N: usize = 200;
        let (ack_tx, ack_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (url, brain) = brain(move |mut ws| {
            for i in 0..N {
                go_rx.recv().unwrap();
                ws.send_text(format!("m{i}")).unwrap();
                ack_tx.send(()).unwrap();
            }
            let _ = ws.close(Some(1000), None);
            while !matches!(
                ws.recv(Duration::from_secs(2)),
                Ok(Some(Incoming::Closed)) | Err(_)
            ) {}
        });
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        let mut missed = 0;
        for i in 0..N {
            go_tx.send(()).unwrap();
            ack_rx.recv().unwrap();
            std::thread::sleep(Duration::from_micros(200));
            match t.recv(Duration::ZERO).unwrap() {
                Some(Incoming::Text(m)) => assert_eq!(m, format!("m{i}")),
                None => {
                    missed += 1;
                    let late = t.recv(Duration::from_secs(5)).unwrap();
                    assert_eq!(late, Some(Incoming::Text(format!("m{i}"))));
                }
                other => panic!("{other:?}"),
            }
        }
        // A loaded runner can deschedule either thread past the 1 ms moment, so
        // a few late reads are allowed (each was still read, in order, above).
        // A recv(ZERO) that never waits leaves many more behind.
        assert!(
            missed <= N / 20,
            "recv(ZERO) left {missed} of {N} sent messages behind"
        );
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn ws_brain_that_goes_away_reads_as_closed_or_error() {
        let (url, brain) = brain(drop);
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        brain.join().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match t.recv(Duration::from_millis(50)) {
                Ok(Some(Incoming::Closed)) | Err(_) => break,
                Ok(other) => assert!(Instant::now() < deadline, "still {other:?}"),
            }
        }
    }

    #[test]
    fn ws_close_reason_and_interleaved_ping_and_fragmentation() {
        let (url, brain) = brain(|mut ws| {
            // Fragmented text message with an interleaved Ping control frame.
            ws.write_frame(OP_TEXT, false, b"hello ").unwrap();
            ws.send_ping(b"heartbeat").unwrap();
            ws.write_frame(OP_CONT, true, b"skystrike").unwrap();
            // Send close frame with explicit reason.
            ws.close(Some(1000), Some("session superseded")).unwrap();
            // Drain client's automatic Pong and Close echo.
            while !matches!(
                ws.recv(Duration::from_secs(2)),
                Ok(Some(Incoming::Closed)) | Err(_)
            ) {}
        });
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(
            t.recv(Duration::from_secs(5)).unwrap(),
            Some(Incoming::Text("hello skystrike".into()))
        );
        assert_eq!(
            t.recv(Duration::from_secs(5)).unwrap(),
            Some(Incoming::Closed)
        );
        assert_eq!(t.close_reason().as_deref(), Some("session superseded"));
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn ws_rejects_invalid_utf8_in_text_frame() {
        let (url, brain) = brain(|mut ws| {
            ws.write_frame(OP_TEXT, true, &[0xFF, 0xFE]).unwrap();
            let _ = ws.recv(Duration::from_millis(200));
        });
        let mut t = WsTransport::connect(&url, Duration::from_secs(5)).unwrap();
        let err = t.recv(Duration::from_secs(5)).unwrap_err();
        assert!(err.contains("UTF-8"), "{err}");
        drop(t);
        brain.join().unwrap();
    }

    #[test]
    fn mem_transport_round_trip_and_disconnect() {
        let (mut client, mut server) = mem_pair();
        assert_eq!(client.close_reason(), None);
        assert_eq!(client.recv(Duration::from_millis(10)).unwrap(), None);

        client.send_text("hello".into()).unwrap();
        client.send_binary(vec![1, 2, 3, 4]).unwrap();
        assert_eq!(
            server.recv(Duration::from_secs(1)).unwrap(),
            Some(Incoming::Text("hello".into()))
        );
        assert_eq!(
            server.recv(Duration::from_secs(1)).unwrap(),
            Some(Incoming::Binary(vec![1, 2, 3, 4]))
        );

        drop(server);
        assert_eq!(
            client.recv(Duration::from_secs(1)).unwrap(),
            Some(Incoming::Closed)
        );
        assert!(client.send_text("after close".into()).is_err());
        assert!(client.send_binary(vec![0]).is_err());
    }
}
