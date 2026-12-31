//! `skyproto`: Ultra-low-latency 4-lane binary transport & zero-copy Windows IPC fabric.
//!
//! Provides:
//! - Fixed 24-byte `#[repr(C, packed)]` [`frame::SkyProtoFrameHeader`] wire framing (0-alloc).
//! - 64x64 dirty-rect tile packetization ([`tiles`]) and `postcard` binary UIA delta codecs ([`uia_codec`]).
//! - Zero-copy Windows Shared-Memory SPSC ring buffer & double-buffered UIA arena ([`shm`]).
//! - `OVERLAPPED` Named Pipe (`\\.\pipe\skystrike-ctrl-<pid>`) control plane ([`pipe`]).
//! - Hardened Win32 SDDL pipe/SHM security, 25 ms/75 ms control watchdog, atomic `FrameBudget`,
//!   and `HandoffIsolation` drain barrier ([`security`]).
//! - 4-lane multiplexed `quinn` QUIC transport, binary `tokio-tungstenite` adapter, and `120 s`
//!   HTTP keep-alive pool with `finish_later()` SSE socket drain ([`transport`]).
//! - Pure-Rust X.509 DER SPKI extraction, constant-time `PinnedPeerVerifier` QUIC mTLS, and
//!   zero-packet UDP route-table local IP probing ([`mtls`]).

pub mod frame;
pub mod mtls;
pub mod pipe;
pub mod security;
pub mod shm;
pub mod tiles;
pub mod transport;
pub mod uia_codec;
pub mod visual_receiver;
pub mod webrtc;

pub use mtls::{
    MtlsError, PinnedPeerVerifier, RouteProbeResult, RouteScope, SpkiPin,
    build_pinned_quic_mtls_client_config, build_pinned_quic_mtls_server_config, extract_spki_der,
    probe_outbound_local_ip, probe_preferred_lan_ip,
};

use thiserror::Error;

/// Errors returned by `skyproto` framing, codecs, IPC, and transport layers.
#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("buffer too small: expected at least {expected} bytes, got {actual}")]
    BufferTooSmall { expected: usize, actual: usize },
    #[error("invalid SkyProto magic bytes: {0:?}")]
    InvalidMagic([u8; 2]),
    #[error("unsupported SkyProto version: {0}")]
    UnsupportedVersion(u8),
    #[error("invalid SkyProto lane id: {0}")]
    InvalidLane(u8),
    #[error("payload length mismatch: header declares {declared}, available {available}")]
    PayloadLengthMismatch { declared: usize, available: usize },
    #[error("postcard codec error: {0}")]
    Codec(String),
    #[error("invalid image or rect dimensions: {0}")]
    InvalidDimensions(String),
    #[error("shared-memory / IPC error: {0}")]
    Ipc(String),
    #[error("transport error: {0}")]
    Transport(String),
}
