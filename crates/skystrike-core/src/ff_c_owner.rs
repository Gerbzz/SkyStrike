//! The owner proof handshake, brain port probe, and SHA-256 / HMAC-SHA256 helpers
//! shared between a launcher-started brain and a client.
//!
//! Clean-room pure-Rust port of Freefall's `clients/core/src/owner.rs` (matching the
//! macOS app's `BrainLaunch.ownerProof` and the brain's `server/__init__.py`):
//! whoever starts the brain gives it a fresh random token in `FREEFALL_OWNER_TOKEN`.
//! The client sends a fresh nonce and `HMAC-SHA256(token, "freefall owner app\n" + nonce)`
//! in `session.create`; the brain answers
//! `HMAC-SHA256(token, "freefall owner brain\n" + nonce)` in `session.created`.
//! The token itself never crosses the socket, and a program that only holds the port
//! cannot answer.
//!
//! Self-contained using only `std` (OS CSPRNG via `BCryptGenRandom` on Windows /
//! `/dev/urandom` on Unix, plus a minimal RFC 6455 WebSocket probe client).

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// The environment variable the brain reads its owner token from (and the launcher sets).
pub const TOKEN_ENV: &str = "FREEFALL_OWNER_TOKEN";

/// The environment variable naming the brain URL the launcher started that brain on:
/// the token only proves a brain at this exact address.
pub const BRAIN_ENV: &str = "FREEFALL_OWNER_BRAIN";

/// Minimum byte length accepted for an owner token read from the environment.
pub const MIN_TOKEN_LEN: usize = 32;

/// WebSocket path used for brain sessions (`ws://<addr>/v1/session`).
pub const SESSION_PATH: &str = "/v1/session";

/// WebSocket path probed to distinguish a Freefall brain from another program
/// holding the same port (`ws://<addr>/v1/freefall-probe`).
pub const PROBE_PATH: &str = "/v1/freefall-probe";

/// RFC 6455 close status code `1008` (Policy Violation) returned by a Freefall
/// brain on [`PROBE_PATH`] before any session exists.
pub const POLICY_CLOSE_CODE: u16 = 1008;

/// The number of consecutive ports tried after the asked port when another
/// program holds it (e.g. `8766..=8775` for `8765`, matching the Mac app).
pub const MORE_PORTS: u16 = 10;

/// RFC 6455 Section 1.3 WebSocket handshake GUID.
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Upper bound on HTTP upgrade response headers read during [`listener`] probing.
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Which side of the owner proof handshake is proving possession of the token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    App,
    Brain,
}

impl Role {
    /// Domain-separation prefix prepended to the nonce before HMAC-SHA256.
    pub const fn label(self) -> &'static [u8] {
        match self {
            Self::App => b"freefall owner app\n",
            Self::Brain => b"freefall owner brain\n",
        }
    }
}

/// A client-side owner proof challenge for one `session.create` / `session.created`
/// exchange.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerHandshake {
    /// Fresh 64-hex-digit nonce sent in `session.create`.
    pub nonce: String,
    /// Client proof `HMAC-SHA256(token, "freefall owner app\n" + nonce)` sent in `session.create`.
    pub app_proof: String,
    /// Expected brain proof `HMAC-SHA256(token, "freefall owner brain\n" + nonce)` in `session.created`.
    pub expected_brain_proof: String,
}

impl OwnerHandshake {
    /// Generates a fresh random nonce and derives both the client proof and
    /// expected brain proof for `token`.
    pub fn new(token: &str) -> Result<Self, String> {
        let nonce = random_hex()?;
        Ok(Self::with_nonce(token, nonce))
    }

    /// Builds an [`OwnerHandshake`] from an explicit `nonce` (deterministic for tests).
    pub fn with_nonce(token: &str, nonce: impl Into<String>) -> Self {
        let nonce = nonce.into();
        let app_proof = proof(token, Role::App, &nonce);
        let expected_brain_proof = proof(token, Role::Brain, &nonce);
        Self {
            nonce,
            app_proof,
            expected_brain_proof,
        }
    }

    /// Verifies the brain's returned `owner_proof` in constant time.
    pub fn verify_brain(&self, brain_proof: Option<&str>) -> bool {
        brain_proof.is_some_and(|p| matches(p, &self.expected_brain_proof))
    }
}

/// 32 cryptographically random bytes as 64 lowercase hex digits: a token or a nonce.
pub fn random_hex() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    fill_os_random(&mut bytes)
        .map_err(|e| format!("no random bytes for the brain's owner token: {e}"))?;
    Ok(hex(&bytes))
}

/// `HMAC-SHA256(token, role.label() + nonce)` as 64 lowercase hex digits.
pub fn proof(token: &str, role: Role, nonce: &str) -> String {
    let label = role.label();
    let mut message = Vec::with_capacity(label.len() + nonce.len());
    message.extend_from_slice(label);
    message.extend_from_slice(nonce.as_bytes());
    hex(&hmac_sha256(token.as_bytes(), &message))
}

/// Whether two proofs are equal, in time that does not depend on where they differ.
pub fn matches(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// The token the launcher gave this client for `brain`, from the process
/// environment. Returns `None` when no brain was started, the token is shorter
/// than [`MIN_TOKEN_LEN`], or it was started at a different URL.
pub fn from_env(brain: &str) -> Option<String> {
    from_env_with(brain, |key| std::env::var(key).ok())
}

/// Testable variant of [`from_env`] accepting an explicit environment lookup closure.
pub fn from_env_with<F>(brain: &str, mut get: F) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    let token = get(TOKEN_ENV).filter(|t| t.len() >= MIN_TOKEN_LEN)?;
    let url = get(BRAIN_ENV)?;
    (url == brain).then_some(token)
}

/// What listens at a brain address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Listener {
    Nothing,
    /// A Freefall brain: it upgrades `/v1/freefall-probe` and closes it with
    /// `1008` (Policy Violation) before any session exists (`server/__init__.py`
    /// `websocket`). No session, key, or frame is involved.
    Freefall,
    /// Any other program (another app holding the port).
    Other,
}

/// Probe `addr`: connect within `timeout`, then complete the WebSocket probe
/// handshake and read the close frame within `timeout` more, however much the
/// program there sends.
pub fn listener(addr: SocketAddr, timeout: Duration) -> Listener {
    let Ok(stream) = TcpStream::connect_timeout(&addr, timeout) else {
        return Listener::Nothing;
    };
    let deadline = Instant::now().checked_add(timeout);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    probe_stream(stream, addr, deadline)
}

/// Where this launch's brain goes, for the address the client was given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    /// Start our brain here. `moved`: the asked port was held by another
    /// program, and this note says so.
    Start {
        addr: SocketAddr,
        moved: Option<String>,
    },
    /// A Freefall brain someone else runs answers at the asked address: use
    /// it, unverified.
    Use(SocketAddr),
}

/// Pick the place for `asked` with `probe` ([`listener`] outside tests).
pub fn place(asked: SocketAddr, probe: &dyn Fn(SocketAddr) -> Listener) -> Result<Place, String> {
    match probe(asked) {
        Listener::Nothing => {
            return Ok(Place::Start {
                addr: asked,
                moved: None,
            });
        }
        Listener::Freefall => return Ok(Place::Use(asked)),
        Listener::Other => {}
    }
    let last = asked.port().saturating_add(MORE_PORTS);
    if let Some(first) = asked.port().checked_add(1) {
        for port in first..=last {
            let addr = SocketAddr::new(asked.ip(), port);
            if probe(addr) == Listener::Nothing {
                let moved = format!(
                    "Port {} is used by another program (not a Freefall brain), so Freefall's brain listens on {port} this time.",
                    asked.port()
                );
                return Ok(Place::Start {
                    addr,
                    moved: Some(moved),
                });
            }
        }
    }
    let p = asked.port();
    let which = if cfg!(windows) {
        format!("netstat -ano | findstr :{p}")
    } else {
        format!("ss -ltnp | grep :{p}")
    };
    Err(format!(
        "Port {p} is used by another program (not a Freefall brain), and so are ports {} to {last}. \
         Close the program using port {p} (see which one with: {which}), then start Freefall again.",
        p.saturating_add(1)
    ))
}

/// The brain WebSocket session URL for `addr`.
pub fn url(addr: SocketAddr) -> String {
    format!("ws://{addr}{SESSION_PATH}")
}

/// SHA-256 of `data` as 64 lowercase hex digits (also names the Linux client's
/// saved portal tokens, one file per `--private` name).
pub fn sha256_hex(data: &[u8]) -> String {
    hex(&sha256(data))
}

/// Computes `HMAC-SHA256(key, message)` per RFC 2104 / RFC 4231.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&sha256(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + message.len());
    inner.extend(block.iter().map(|b| b ^ 0x36));
    inner.extend_from_slice(message);
    let mut outer = Vec::with_capacity(64 + 32);
    outer.extend(block.iter().map(|b| b ^ 0x5c));
    outer.extend_from_slice(&sha256(&inner));
    sha256(&outer)
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(windows)]
fn fill_os_random(buf: &mut [u8]) -> Result<(), String> {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    let len =
        u32::try_from(buf.len()).map_err(|_| "random buffer length exceeds u32::MAX".to_owned())?;
    // SAFETY: `buf` is a valid mutable slice of `len` bytes; passing a null
    // algorithm handle with `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is documented by
    // the Win32 CNG API (`BCryptGenRandom`).
    let status = unsafe {
        BCryptGenRandom(
            core::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status >= 0 {
        Ok(())
    } else {
        Err(format!(
            "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
            status as u32
        ))
    }
}

#[cfg(unix)]
fn fill_os_random(buf: &mut [u8]) -> Result<(), String> {
    let mut file = std::fs::File::open("/dev/urandom").map_err(|e| e.to_string())?;
    file.read_exact(buf).map_err(|e| e.to_string())
}

#[cfg(not(any(windows, unix)))]
fn fill_os_random(_buf: &mut [u8]) -> Result<(), String> {
    Err("unsupported platform for OS randomness".to_owned())
}

// ---------------------------------------------------------------------------
// Minimal RFC 6455 WebSocket probe client (used solely by `listener`)
// ---------------------------------------------------------------------------

fn remaining(deadline: Option<Instant>) -> Option<Duration> {
    match deadline {
        Some(d) => {
            let left = d.saturating_duration_since(Instant::now());
            (!left.is_zero()).then_some(left)
        }
        None => Some(Duration::from_secs(60)),
    }
}

struct DeadlineReader {
    stream: TcpStream,
    deadline: Option<Instant>,
    buf: Vec<u8>,
    pos: usize,
}

impl DeadlineReader {
    fn new(stream: TcpStream, deadline: Option<Instant>, leftover: Vec<u8>) -> Self {
        Self {
            stream,
            deadline,
            buf: leftover,
            pos: 0,
        }
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) -> bool {
        if self.pos < self.buf.len() {
            let avail = &self.buf[self.pos..];
            let take = avail.len().min(dst.len());
            dst[..take].copy_from_slice(&avail[..take]);
            self.pos += take;
            dst = &mut dst[take..];
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
        }
        while !dst.is_empty() {
            let Some(left) = remaining(self.deadline) else {
                return false;
            };
            if self.stream.set_read_timeout(Some(left)).is_err() {
                return false;
            }
            match self.stream.read(dst) {
                Ok(0) => return false,
                Ok(n) => dst = &mut dst[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        true
    }

    fn discard_exact(&mut self, mut count: u64) -> bool {
        if self.pos < self.buf.len() {
            let avail = (self.buf.len() - self.pos) as u64;
            let take = avail.min(count) as usize;
            self.pos += take;
            count -= take as u64;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
        }
        let mut scratch = [0u8; 4096];
        while count > 0 {
            let chunk = count.min(scratch.len() as u64) as usize;
            if !self.read_exact(&mut scratch[..chunk]) {
                return false;
            }
            count -= chunk as u64;
        }
        true
    }
}

fn write_all_deadline(stream: &mut TcpStream, mut data: &[u8], deadline: Option<Instant>) -> bool {
    while !data.is_empty() {
        let Some(left) = remaining(deadline) else {
            return false;
        };
        if stream.set_write_timeout(Some(left)).is_err() {
            return false;
        }
        match stream.write(data) {
            Ok(0) => return false,
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}

fn read_http_headers(
    stream: &mut TcpStream,
    deadline: Option<Instant>,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut raw = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(end) = find_header_end(&raw) {
            let leftover = raw.split_off(end);
            return Some((raw, leftover));
        }
        if raw.len() >= MAX_HTTP_HEADER_BYTES {
            return None;
        }
        let left = remaining(deadline)?;
        stream.set_read_timeout(Some(left)).ok()?;
        let max_read = (MAX_HTTP_HEADER_BYTES - raw.len()).min(chunk.len());
        match stream.read(&mut chunk[..max_read]) {
            Ok(0) => return None,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn validate_upgrade_response(header_bytes: &[u8], expected_accept: &str) -> bool {
    let Ok(text) = std::str::from_utf8(header_bytes) else {
        return false;
    };
    let mut lines = text.split("\r\n");
    let Some(status_line) = lines.next() else {
        return false;
    };
    let mut status_parts = status_line.split_ascii_whitespace();
    let Some(version) = status_parts.next() else {
        return false;
    };
    let Some(code) = status_parts.next() else {
        return false;
    };
    if !version.starts_with("HTTP/1.") || code != "101" {
        return false;
    }

    let mut has_upgrade = false;
    let mut has_connection = false;
    let mut has_accept = false;

    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        if name.eq_ignore_ascii_case("upgrade") {
            if value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"))
            {
                has_upgrade = true;
            }
        } else if name.eq_ignore_ascii_case("connection") {
            if value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
            {
                has_connection = true;
            }
        } else if name.eq_ignore_ascii_case("sec-websocket-accept") && value == expected_accept {
            has_accept = true;
        }
    }

    has_upgrade && has_connection && has_accept
}

fn probe_stream(mut stream: TcpStream, addr: SocketAddr, deadline: Option<Instant>) -> Listener {
    let mut nonce_bytes = [0u8; 16];
    if fill_os_random(&mut nonce_bytes).is_err() {
        nonce_bytes = *b"freefallprobe01!";
    }
    let ws_key = base64_encode(&nonce_bytes);
    let expected_accept = ws_accept_key(&ws_key);

    let request = format!(
        "GET {PROBE_PATH} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {ws_key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         \r\n"
    );
    if !write_all_deadline(&mut stream, request.as_bytes(), deadline) {
        return Listener::Other;
    }

    let Some((header_bytes, leftover)) = read_http_headers(&mut stream, deadline) else {
        return Listener::Other;
    };
    if !validate_upgrade_response(&header_bytes, &expected_accept) {
        return Listener::Other;
    }

    let mut reader = DeadlineReader::new(stream, deadline, leftover);
    loop {
        let mut head = [0u8; 2];
        if !reader.read_exact(&mut head) {
            return Listener::Other;
        }
        let fin = (head[0] & 0x80) != 0;
        let rsv = head[0] & 0x70;
        let opcode = head[0] & 0x0f;
        let masked = (head[1] & 0x80) != 0;
        let len7 = head[1] & 0x7f;

        // Server-to-client frames must be unmasked with zero RSV bits (RFC 6455).
        if rsv != 0 || masked {
            return Listener::Other;
        }

        let payload_len: u64 = match len7 {
            0..=125 => u64::from(len7),
            126 => {
                let mut ext = [0u8; 2];
                if !reader.read_exact(&mut ext) {
                    return Listener::Other;
                }
                u64::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                if !reader.read_exact(&mut ext) {
                    return Listener::Other;
                }
                let n = u64::from_be_bytes(ext);
                if (n >> 63) != 0 {
                    return Listener::Other;
                }
                n
            }
            _ => unreachable!(),
        };

        match opcode {
            // Close frame (RFC 6455 Section 5.5.1)
            0x08 => {
                if !fin || payload_len > 125 {
                    return Listener::Other;
                }
                let len = payload_len as usize;
                let mut payload = [0u8; 125];
                if !reader.read_exact(&mut payload[..len]) {
                    return Listener::Other;
                }
                if len >= 2 && u16::from_be_bytes([payload[0], payload[1]]) == POLICY_CLOSE_CODE {
                    return Listener::Freefall;
                }
                return Listener::Other;
            }
            // Ping / Pong control frames
            0x09 | 0x0a => {
                if !fin || payload_len > 125 || !reader.discard_exact(payload_len) {
                    return Listener::Other;
                }
            }
            // Continuation, Text, Binary data frames
            0x00..=0x02 => {
                if !reader.discard_exact(payload_len) {
                    return Listener::Other;
                }
            }
            // Reserved opcodes
            _ => return Listener::Other,
        }
    }
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value for a client `Sec-WebSocket-Key`.
fn ws_accept_key(ws_key: &str) -> String {
    let mut input = Vec::with_capacity(ws_key.len() + WS_GUID.len());
    input.extend_from_slice(ws_key.as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&input))
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// FIPS 180-4 SHA-1 used exclusively for RFC 6455 `Sec-WebSocket-Accept` verification.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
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
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;

    // Computed with the brain's own owner_proof (server/__init__.py).
    const PY_APP: &str = "414478ee5e3b3849c5c20943ae231d5df63f434a806eda17eb925f534425b349";
    const PY_BRAIN: &str = "7347298f512ba4252d77c5c7b308848cf08b82624d70ba197e0e83f342a32351";

    fn addr(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    /// Reads an HTTP request up to `\r\n\r\n` and extracts the `Sec-WebSocket-Key` header.
    fn accept_ws_probe(stream: &mut TcpStream) -> Option<(String, String)> {
        let mut raw = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            let n = stream.read(&mut buf).ok()?;
            if n == 0 {
                return None;
            }
            raw.extend_from_slice(&buf[..n]);
            if find_header_end(&raw).is_some() {
                break;
            }
        }
        let text = std::str::from_utf8(&raw).ok()?;
        let mut lines = text.split("\r\n");
        let req_line = lines.next()?.to_owned();
        let mut key = None;
        for line in lines {
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("sec-websocket-key")
            {
                key = Some(val.trim().to_owned());
            }
        }
        Some((req_line, key?))
    }

    fn ws_upgrade_response(key: &str) -> String {
        let accept = ws_accept_key(key);
        format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             \r\n"
        )
    }

    fn ws_close_frame(code: Option<u16>, reason: &str) -> Vec<u8> {
        let mut payload = Vec::new();
        if let Some(c) = code {
            payload.extend_from_slice(&c.to_be_bytes());
            payload.extend_from_slice(reason.as_bytes());
        }
        let mut frame = Vec::with_capacity(2 + payload.len());
        frame.push(0x88); // FIN + Close
        frame.push(payload.len() as u8);
        frame.extend_from_slice(&payload);
        frame
    }

    fn ws_text_frame(text: &str) -> Vec<u8> {
        let bytes = text.as_bytes();
        let mut frame = Vec::with_capacity(2 + bytes.len());
        frame.push(0x81); // FIN + Text
        frame.push(bytes.len() as u8);
        frame.extend_from_slice(bytes);
        frame
    }

    #[test]
    fn sha256_and_hmac_match_the_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // RFC 4231 test cases 2 and 6 (a key longer than the 64-byte block).
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            hex(&hmac_sha256(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn sha1_and_ws_accept_match_rfc6455_vector() {
        assert_eq!(
            hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn proofs_are_the_brains_proofs() {
        // Python: hmac.new(b"t" * 32, b"freefall owner app\n" + b"n" * 32, sha256).hexdigest()
        let token = "t".repeat(32);
        let nonce = "n".repeat(32);
        let app = proof(&token, Role::App, &nonce);
        let brain = proof(&token, Role::Brain, &nonce);
        assert_eq!(app, PY_APP);
        assert_eq!(brain, PY_BRAIN);
        assert!(matches(&app, PY_APP));
        assert!(!matches(&app, &brain));
        assert!(!matches(&app, "short"));
        assert!(!matches("", PY_APP));
        assert!(matches("", ""));
    }

    #[test]
    fn owner_handshake_verifies_only_matching_brain_proof() {
        let token = "t".repeat(32);
        let nonce = "n".repeat(32);
        let hs = OwnerHandshake::with_nonce(&token, nonce);
        assert_eq!(hs.app_proof, PY_APP);
        assert_eq!(hs.expected_brain_proof, PY_BRAIN);
        assert!(hs.verify_brain(Some(PY_BRAIN)));
        assert!(!hs.verify_brain(Some(PY_APP)));
        assert!(!hs.verify_brain(None));

        let fresh = OwnerHandshake::new(&token).unwrap();
        assert_eq!(fresh.nonce.len(), 64);
        let expected = proof(&token, Role::Brain, &fresh.nonce);
        assert!(fresh.verify_brain(Some(&expected)));
    }

    #[test]
    fn random_hex_is_fresh_and_long_enough_for_the_brain() {
        let a = random_hex().unwrap();
        let b = random_hex().unwrap();
        assert_eq!(a.len(), 64);
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(a, b);
    }

    #[test]
    fn from_env_with_enforces_token_length_and_exact_brain_url() {
        let brain = "ws://127.0.0.1:8765/v1/session";
        let valid_token = "a".repeat(32);
        let short_token = "a".repeat(31);

        let mut env = HashMap::new();
        assert_eq!(from_env_with(brain, |k| env.get(k).cloned()), None);

        env.insert(TOKEN_ENV, valid_token.clone());
        assert_eq!(from_env_with(brain, |k| env.get(k).cloned()), None);

        env.insert(BRAIN_ENV, "ws://127.0.0.1:8766/v1/session".to_owned());
        assert_eq!(from_env_with(brain, |k| env.get(k).cloned()), None);

        env.insert(BRAIN_ENV, brain.to_owned());
        assert_eq!(
            from_env_with(brain, |k| env.get(k).cloned()),
            Some(valid_token)
        );

        env.insert(TOKEN_ENV, short_token);
        assert_eq!(from_env_with(brain, |k| env.get(k).cloned()), None);
    }

    #[test]
    fn another_program_on_the_port_moves_our_brain_to_the_next_free_one() {
        let free = |a: SocketAddr| {
            if a.port() == 8765 {
                Listener::Nothing
            } else {
                Listener::Other
            }
        };
        assert_eq!(
            place(addr(8765), &free),
            Ok(Place::Start {
                addr: addr(8765),
                moved: None
            })
        );
        let freefall = |_: SocketAddr| Listener::Freefall;
        assert_eq!(place(addr(8765), &freefall), Ok(Place::Use(addr(8765))));
        // 8765 is another program, 8766 a Freefall brain we cannot prove: skip both.
        let busy = |a: SocketAddr| match a.port() {
            8765 => Listener::Other,
            8766 => Listener::Freefall,
            _ => Listener::Nothing,
        };
        match place(addr(8765), &busy).unwrap() {
            Place::Start {
                addr: a,
                moved: Some(note),
            } => {
                assert_eq!(a, addr(8767));
                assert!(
                    note.contains("Port 8765 is used by another program") && note.contains("8767"),
                    "{note}"
                );
            }
            other => panic!("{other:?}"),
        }
        let full = |_: SocketAddr| Listener::Other;
        let err = place(addr(8765), &full).unwrap_err();
        assert!(err.contains("8766 to 8775"), "{err}");
        assert_eq!(url(addr(8767)), "ws://127.0.0.1:8767/v1/session");
    }

    #[test]
    fn place_handles_max_port_without_overflow() {
        let full = |_: SocketAddr| Listener::Other;
        let err = place(addr(u16::MAX), &full).unwrap_err();
        assert!(err.contains("65535"), "{err}");
    }

    #[test]
    fn the_probe_tells_a_freefall_brain_from_another_program_and_an_empty_port() {
        let wait = Duration::from_secs(2);
        let empty = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        assert_eq!(listener(empty, wait), Listener::Nothing);

        // A program that answers HTTP but is no WebSocket brain.
        let other = TcpListener::bind("127.0.0.1:0").unwrap();
        let other_addr = other.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = other.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n");
        });
        assert_eq!(listener(other_addr, wait), Listener::Other);
        t.join().unwrap();

        // A brain: upgrades `/v1/freefall-probe`, then closes it with 1008.
        let brain = TcpListener::bind("127.0.0.1:0").unwrap();
        let brain_addr = brain.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = brain.accept().unwrap();
            let (req_line, key) = accept_ws_probe(&mut s).unwrap();
            assert!(
                req_line.starts_with("GET /v1/freefall-probe HTTP/1.1"),
                "{req_line}"
            );
            let mut resp = ws_upgrade_response(&key).into_bytes();
            resp.extend_from_slice(&ws_close_frame(
                Some(POLICY_CLOSE_CODE),
                "expected /v1/session",
            ));
            let _ = s.write_all(&resp);
            let _ = s.flush();
        });
        assert_eq!(listener(brain_addr, wait), Listener::Freefall);
        t.join().unwrap();
    }

    #[test]
    fn probe_handles_data_frames_before_policy_close_and_rejects_other_close_codes() {
        let wait = Duration::from_secs(2);

        // Text frame followed by 1008 Close still identifies as Freefall.
        let brain = TcpListener::bind("127.0.0.1:0").unwrap();
        let brain_addr = brain.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = brain.accept().unwrap();
            let (_, key) = accept_ws_probe(&mut s).unwrap();
            let _ = s.write_all(ws_upgrade_response(&key).as_bytes());
            let _ = s.write_all(&ws_text_frame("hello"));
            let _ = s.write_all(&ws_close_frame(Some(POLICY_CLOSE_CODE), "policy"));
        });
        assert_eq!(listener(brain_addr, wait), Listener::Freefall);
        t.join().unwrap();

        // Normal close (1000) is NOT a Freefall brain.
        let normal = TcpListener::bind("127.0.0.1:0").unwrap();
        let normal_addr = normal.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = normal.accept().unwrap();
            let (_, key) = accept_ws_probe(&mut s).unwrap();
            let _ = s.write_all(ws_upgrade_response(&key).as_bytes());
            let _ = s.write_all(&ws_close_frame(Some(1000), "bye"));
        });
        assert_eq!(listener(normal_addr, wait), Listener::Other);
        t.join().unwrap();

        // Empty close frame (no status code) is NOT a Freefall brain.
        let no_code = TcpListener::bind("127.0.0.1:0").unwrap();
        let no_code_addr = no_code.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = no_code.accept().unwrap();
            let (_, key) = accept_ws_probe(&mut s).unwrap();
            let _ = s.write_all(ws_upgrade_response(&key).as_bytes());
            let _ = s.write_all(&ws_close_frame(None, ""));
        });
        assert_eq!(listener(no_code_addr, wait), Listener::Other);
        t.join().unwrap();

        // Wrong Sec-WebSocket-Accept is rejected as Other.
        let bad_accept = TcpListener::bind("127.0.0.1:0").unwrap();
        let bad_accept_addr = bad_accept.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let (mut s, _) = bad_accept.accept().unwrap();
            let _ = accept_ws_probe(&mut s);
            let resp = "HTTP/1.1 101 Switching Protocols\r\n\
                        Upgrade: websocket\r\n\
                        Connection: Upgrade\r\n\
                        Sec-WebSocket-Accept: invalid==\r\n\
                        \r\n";
            let _ = s.write_all(resp.as_bytes());
            let _ = s.write_all(&ws_close_frame(Some(POLICY_CLOSE_CODE), "spoof"));
        });
        assert_eq!(listener(bad_accept_addr, wait), Listener::Other);
        t.join().unwrap();
    }

    #[test]
    fn probe_times_out_cleanly_on_silent_server() {
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let silent_addr = silent.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let t = std::thread::spawn(move || {
            let (_s, _) = silent.accept().unwrap();
            let _ = rx.recv_timeout(Duration::from_secs(3));
        });
        let started = Instant::now();
        assert_eq!(
            listener(silent_addr, Duration::from_millis(120)),
            Listener::Other
        );
        assert!(started.elapsed() < Duration::from_secs(2));
        let _ = tx.send(());
        t.join().unwrap();
    }
}
