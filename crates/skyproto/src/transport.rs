use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Connection, Endpoint, RecvStream, SendStream, ServerConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio::sync::Mutex;
use tokio_tungstenite::tungstenite::Message;

use crate::ProtoError;
use crate::frame::{
    FrameFlags, Lane, SKYPROTO_HEADER_LEN, SkyProtoFrameHeader, cancel_frame_bytes, decode_frame,
    encode_frame_into,
};

/// Default keep-alive connection expiry (120 seconds) matching `SkyProto` spec.
pub const HTTP_KEEPALIVE_SECS: u64 = 120;
/// Default remote read timeout (60 seconds).
pub const HTTP_REMOTE_READ_TIMEOUT_SECS: u64 = 60;
/// Extended local loopback read timeout (300 seconds) for Ollama/LM Studio/vLLM.
pub const HTTP_LOCAL_READ_TIMEOUT_SECS: u64 = 300;
/// Background SSE drain ceiling (1,000 ms) so warm TLS sockets return to the pool.
pub const SSE_DRAIN_MS: u64 = 1000;

#[allow(deprecated)]
fn ring_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

/// Install the `ring` crypto provider once across the process for `quinn` & `rustls`.
pub fn ensure_crypto_provider() {
    let _ = ring_provider().install_default();
}

/// 4-lane multiplexed `SkyProto` QUIC session over a single `quinn::Connection`.
pub struct SkyProtoQuicSession {
    conn: Connection,
}

impl SkyProtoQuicSession {
    pub fn new(conn: Connection) -> Self {
        Self { conn }
    }

    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Lane 0 (Voice): sends a 20 ms Opus/PCM16 frame as an unreliable QUIC datagram when
    /// negotiated, falling back cleanly to a prioritized unidirectional stream.
    pub async fn send_voice_frame(
        &self,
        seq: u32,
        qpc_us: u64,
        vad_meta: u32,
        payload: &[u8],
    ) -> Result<(), ProtoError> {
        let mut packet = Vec::with_capacity(SKYPROTO_HEADER_LEN + payload.len());
        encode_frame_into(
            Lane::Voice,
            FrameFlags::NONE,
            seq,
            qpc_us,
            vad_meta,
            payload,
            &mut packet,
        )?;
        match self.conn.send_datagram(Bytes::from(packet.clone())) {
            Ok(()) => Ok(()),
            Err(_) => self.send_uni_bytes(&packet).await,
        }
    }

    /// Lane 1 (Visual): sends dirty-tile or ROI visual frame bytes on a dedicated uni-stream.
    pub async fn send_visual_frame(
        &self,
        flags: FrameFlags,
        seq: u32,
        qpc_us: u64,
        tile_count: u32,
        payload: &[u8],
    ) -> Result<(), ProtoError> {
        let mut packet = Vec::with_capacity(SKYPROTO_HEADER_LEN + payload.len());
        encode_frame_into(
            Lane::Visual,
            flags,
            seq,
            qpc_us,
            tile_count,
            payload,
            &mut packet,
        )?;
        self.send_uni_bytes(&packet).await
    }

    /// Write an ordered sparse update to the visual lane. A fallback is returned
    /// to the caller so it can send a fresh keyframe instead of an empty delta.
    pub async fn send_tile_update(
        &self,
        seq: u32,
        qpc_us: u64,
        packet: &crate::tiles::TilePacket,
    ) -> Result<bool, ProtoError> {
        if packet.full_frame_fallback {
            return Ok(false);
        }
        let bytes = crate::tiles::encode_tile_packet(packet)?;
        self.send_visual_frame(
            FrameFlags::DELTA,
            seq,
            qpc_us,
            packet.dirty_tiles.len() as u32,
            &bytes,
        )
        .await?;
        Ok(true)
    }

    pub async fn send_cursor_shape(
        &self,
        seq: u32,
        qpc_us: u64,
        cursor: &crate::tiles::CursorShape,
    ) -> Result<(), ProtoError> {
        self.send_visual_frame(FrameFlags::CURSOR, seq, qpc_us, 0, &cursor.encode()?)
            .await
    }
    pub async fn send_fence(
        &self,
        seq: u32,
        qpc_us: u64,
        fence: &crate::tiles::FenceMessage,
    ) -> Result<(), ProtoError> {
        self.send_visual_frame(FrameFlags::FENCE, seq, qpc_us, 0, &fence.encode()?)
            .await
    }

    /// Lane 2 (UIA): sends compact Postcard binary UIA DOM delta bytes on a dedicated uni-stream.
    pub async fn send_uia_frame(
        &self,
        flags: FrameFlags,
        seq: u32,
        qpc_us: u64,
        uia_gen: u32,
        payload: &[u8],
    ) -> Result<(), ProtoError> {
        let mut packet = Vec::with_capacity(SKYPROTO_HEADER_LEN + payload.len());
        encode_frame_into(Lane::Uia, flags, seq, qpc_us, uia_gen, payload, &mut packet)?;
        self.send_uni_bytes(&packet).await
    }

    /// Lane 3 (Action): opens a reliable bidirectional stream for pipelined action dispatch + ack.
    pub async fn open_action_stream(&self) -> Result<(SendStream, RecvStream), ProtoError> {
        self.conn
            .open_bi()
            .await
            .map_err(|e| ProtoError::Transport(format!("open_bi failed: {e}")))
    }

    /// Priority-0 CancelFrame preemption signal (4 bytes).
    pub async fn send_preempt_cancel(&self) -> Result<(), ProtoError> {
        let cancel = cancel_frame_bytes();
        let _ = self.conn.send_datagram(Bytes::copy_from_slice(&cancel));
        let mut send = self
            .conn
            .open_uni()
            .await
            .map_err(|e| ProtoError::Transport(format!("preempt open_uni failed: {e}")))?;
        send.write_all(&cancel)
            .await
            .map_err(|e| ProtoError::Transport(format!("preempt write failed: {e}")))?;
        send.finish()
            .map_err(|e| ProtoError::Transport(format!("preempt finish failed: {e}")))?;
        Ok(())
    }

    async fn send_uni_bytes(&self, bytes: &[u8]) -> Result<(), ProtoError> {
        let mut send = self
            .conn
            .open_uni()
            .await
            .map_err(|e| ProtoError::Transport(format!("open_uni failed: {e}")))?;
        send.write_all(bytes)
            .await
            .map_err(|e| ProtoError::Transport(format!("uni write_all failed: {e}")))?;
        send.finish()
            .map_err(|e| ProtoError::Transport(format!("uni finish failed: {e}")))?;
        Ok(())
    }

    /// Reads one complete SkyProto frame from an accepted unidirectional QUIC stream.
    pub async fn recv_uni_frame(
        mut recv: RecvStream,
    ) -> Result<(SkyProtoFrameHeader, Vec<u8>), ProtoError> {
        let mut buf = crate::tiles::CompactRecvBuf::default();
        let mut packet = None;
        while let Some(chunk) = recv
            .read_chunk(65536, true)
            .await
            .map_err(|e| ProtoError::Transport(e.to_string()))?
        {
            if packet.is_some() {
                return Err(ProtoError::Transport("Extra data after QUIC frame".into()));
            }
            buf.push_slice(&chunk.bytes)?;
            packet = crate::visual_receiver::next_packet(&mut buf)?;
        }
        packet
            .filter(|_| buf.is_empty())
            .ok_or_else(|| ProtoError::Transport("Truncated or concatenated QUIC frame".into()))
    }
}

/// Builds a QUIC server `Endpoint` with TLS 1.3 (`rustls` + `ring`) and `h3`/`skyproto-1` ALPN.
pub fn bind_quic_server(
    addr: SocketAddr,
    certs: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> Result<Endpoint, ProtoError> {
    ensure_crypto_provider();
    let mut tls_config = rustls::ServerConfig::builder_with_provider(Arc::new(ring_provider()))
        .with_safe_default_protocol_versions()
        .map_err(|e| ProtoError::Transport(format!("TLS protocol config failed: {e}")))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| ProtoError::Transport(format!("TLS cert config failed: {e}")))?;
    tls_config.alpn_protocols = vec![b"skyproto-1".to_vec(), b"h3".to_vec()];
    tls_config.max_early_data_size = u32::MAX;

    let quic_server = QuicServerConfig::try_from(tls_config)
        .map_err(|e| ProtoError::Transport(format!("QuicServerConfig failed: {e}")))?;
    let mut server_cfg = ServerConfig::with_crypto(Arc::new(quic_server));
    let mut transport = quinn::TransportConfig::default();
    transport.max_idle_timeout(Some(
        Duration::from_secs(HTTP_KEEPALIVE_SECS)
            .try_into()
            .map_err(|e| ProtoError::Transport(format!("idle timeout: {e}")))?,
    ));
    transport.datagram_receive_buffer_size(Some(65536));
    server_cfg.transport_config(Arc::new(transport));

    Endpoint::server(server_cfg, addr)
        .map_err(|e| ProtoError::Transport(format!("Endpoint::server failed: {e}")))
}

/// Builds a QUIC client `Endpoint` configured for 0-RTT & SkyProto ALPN.
pub fn create_quic_client(
    bind_addr: SocketAddr,
    trusted_roots: rustls::RootCertStore,
) -> Result<Endpoint, ProtoError> {
    ensure_crypto_provider();
    let mut tls_config = rustls::ClientConfig::builder_with_provider(Arc::new(ring_provider()))
        .with_safe_default_protocol_versions()
        .map_err(|e| ProtoError::Transport(format!("TLS client config failed: {e}")))?
        .with_root_certificates(trusted_roots)
        .with_no_client_auth();
    tls_config.alpn_protocols = vec![b"skyproto-1".to_vec(), b"h3".to_vec()];
    tls_config.enable_early_data = true;

    let quic_client = QuicClientConfig::try_from(tls_config)
        .map_err(|e| ProtoError::Transport(format!("QuicClientConfig failed: {e}")))?;
    let mut endpoint = Endpoint::client(bind_addr)
        .map_err(|e| ProtoError::Transport(format!("Endpoint::client failed: {e}")))?;
    endpoint.set_default_client_config(ClientConfig::new(Arc::new(quic_client)));
    Ok(endpoint)
}

/// Raw binary WebSocket lane adapter (`tokio-tungstenite`) sending zero-Base64 `SkyProto` frames.
pub struct BinaryWsLane {
    sink: futures_util::stream::SplitSink<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        Message,
    >,
    stream: futures_util::stream::SplitStream<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    >,
}

impl BinaryWsLane {
    /// Connects to a WebSocket endpoint using pure-Rust `rustls` webpki roots.
    pub async fn connect(url: &str) -> Result<Self, ProtoError> {
        ensure_crypto_provider();
        let (ws, _) = tokio_tungstenite::connect_async(url)
            .await
            .map_err(|e| ProtoError::Transport(format!("WebSocket connect failed: {e}")))?;
        let (sink, stream) = ws.split();
        Ok(Self { sink, stream })
    }

    /// Packs and sends a raw binary `SkyProto` frame with 0% Base64 overhead.
    pub async fn send_frame(
        &mut self,
        lane: Lane,
        flags: FrameFlags,
        seq: u32,
        qpc_us: u64,
        meta_u32: u32,
        payload: &[u8],
    ) -> Result<(), ProtoError> {
        let mut raw = Vec::with_capacity(SKYPROTO_HEADER_LEN + payload.len());
        encode_frame_into(lane, flags, seq, qpc_us, meta_u32, payload, &mut raw)?;
        self.sink
            .send(Message::Binary(Bytes::from(raw)))
            .await
            .map_err(|e| ProtoError::Transport(format!("WebSocket send failed: {e}")))
    }

    /// Reads the next binary `SkyProto` frame from the WebSocket stream.
    pub async fn recv_frame(
        &mut self,
    ) -> Result<Option<(SkyProtoFrameHeader, Vec<u8>)>, ProtoError> {
        while let Some(item) = self.stream.next().await {
            let msg = item.map_err(|e| ProtoError::Transport(format!("WebSocket recv: {e}")))?;
            if let Message::Binary(bytes) = msg {
                let (hdr, body) = decode_frame(&bytes)?;
                return Ok(Some((hdr, body.to_vec())));
            }
        }
        Ok(None)
    }
}

/// Returns `true` when `url` targets a loopback address (`127.0.0.1`, `localhost`, `[::1]`).
pub fn is_loopback_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    let without_scheme = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .or_else(|| lower.strip_prefix("wss://"))
        .or_else(|| lower.strip_prefix("ws://"))
        .unwrap_or(&lower);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// Extracts `scheme://host[:port]` origin key for keep-alive pool partitioning.
pub fn url_origin(url: &str) -> String {
    let trimmed = url.trim();
    if let Some(pos) = trimmed.find("://") {
        let scheme = &trimmed[..pos];
        let rest = &trimmed[pos + 3..];
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        format!("{}://{}", scheme.to_ascii_lowercase(), authority)
    } else {
        trimmed.to_string()
    }
}

/// Persistent `120 s` HTTP keep-alive connection pool with `HEAD` pre-warming and `finish_later()`
/// background SSE socket draining.
#[derive(Clone, Default)]
pub struct HttpKeepAlivePool {
    clients: Arc<Mutex<HashMap<String, reqwest::Client>>>,
}

impl HttpKeepAlivePool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns (or initializes) a keep-alive `reqwest::Client` partitioned by origin.
    /// Loopback targets automatically disable system proxies and extend read timeout to `300 s`.
    pub async fn client_for(&self, url: &str) -> Result<reqwest::Client, ProtoError> {
        let origin = url_origin(url);
        let mut guard = self.clients.lock().await;
        if let Some(existing) = guard.get(&origin) {
            return Ok(existing.clone());
        }
        let loopback = is_loopback_url(url);
        let read_timeout = if loopback {
            Duration::from_secs(HTTP_LOCAL_READ_TIMEOUT_SECS)
        } else {
            Duration::from_secs(HTTP_REMOTE_READ_TIMEOUT_SECS)
        };
        let mut builder = reqwest::Client::builder()
            .user_agent("SkyStrike/0.2 SkyProto/1")
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(read_timeout)
            .pool_idle_timeout(Duration::from_secs(HTTP_KEEPALIVE_SECS))
            .pool_max_idle_per_host(10)
            .tcp_nodelay(true);
        if loopback {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| ProtoError::Transport(format!("reqwest client build: {e}")))?;
        guard.insert(origin, client.clone());
        Ok(client)
    }

    /// Pre-warms DNS + TCP + TLS for remote HTTPS origins via a lightweight `HEAD` request
    /// without transmitting any prompt or screenshot data.
    pub async fn warm(&self, base_url: &str) -> bool {
        if !base_url.trim().to_ascii_lowercase().starts_with("https://")
            || is_loopback_url(base_url)
        {
            return false;
        }
        let Ok(client) = self.client_for(base_url).await else {
            return false;
        };
        let root = format!("{}/", url_origin(base_url));
        tokio::time::timeout(Duration::from_secs(5), client.head(root).send())
            .await
            .is_ok()
    }

    /// Drains the trailing HTTP chunk terminator on an early-finished SSE `Response` in a
    /// background task (`<= 1,000 ms`) so the warm TLS socket returns cleanly to the pool.
    pub fn finish_later(mut resp: reqwest::Response) {
        tokio::spawn(async move {
            let _ = tokio::time::timeout(Duration::from_millis(SSE_DRAIN_MS), async {
                while let Ok(Some(_)) = resp.chunk().await {}
            })
            .await;
        });
    }
}

#[cfg(test)]
use rustls::pki_types::{ServerName, UnixTime};

/// Optional loopback TLS skip verifier used exclusively in unit tests.
#[cfg(test)]
#[derive(Debug)]
struct TestInsecureVerifier(Arc<rustls::crypto::CryptoProvider>);

#[cfg(test)]
impl rustls::client::danger::ServerCertVerifier for TestInsecureVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    #[test]
    fn url_origin_and_loopback_detection() {
        assert!(is_loopback_url(
            "http://127.0.0.1:11434/v1/chat/completions"
        ));
        assert!(is_loopback_url("http://localhost:8000/inference"));
        assert!(is_loopback_url("http://[::1]:1234/v1"));
        assert!(!is_loopback_url("https://api.openai.com/v1/responses"));
        assert_eq!(
            url_origin("https://openrouter.ai/api/v1/chat/completions"),
            "https://openrouter.ai"
        );
    }

    #[tokio::test]
    async fn quic_four_lane_loopback_roundtrip() {
        ensure_crypto_provider();
        let certified = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let cert_der = CertificateDer::from(certified.cert);
        let key_der = PrivateKeyDer::try_from(certified.signing_key.serialize_der()).unwrap();

        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let server_ep = bind_quic_server(bind_addr, vec![cert_der], key_der).unwrap();
        let server_addr = server_ep.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            let incoming = server_ep.accept().await.unwrap();
            let conn = incoming.await.unwrap();
            let mut received = Vec::new();
            let mut receiver = crate::visual_receiver::VisualReceiver::default();
            let mut replies = 0;
            for _ in 0..4 {
                let uni = conn.accept_uni().await.unwrap();
                let (hdr, raw) = SkyProtoQuicSession::recv_uni_frame(uni).await.unwrap();
                if hdr.lane().unwrap() == Lane::Visual {
                    receiver
                        .receive(
                            hdr,
                            &raw,
                            |_| Ok(()),
                            |reply| {
                                assert!(!reply.is_request());
                                replies += 1;
                                Ok(())
                            },
                        )
                        .unwrap();
                }
                received.push((hdr, raw));
            }
            assert_eq!(replies, 1);
            received.into_iter()
        });

        let mut tls_client = rustls::ClientConfig::builder_with_provider(Arc::new(ring_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(TestInsecureVerifier(Arc::new(
                ring_provider(),
            ))))
            .with_no_client_auth();
        tls_client.alpn_protocols = vec![b"skyproto-1".to_vec()];
        let quic_client = QuicClientConfig::try_from(tls_client).unwrap();
        let mut client_ep =
            Endpoint::client(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        client_ep.set_default_client_config(ClientConfig::new(Arc::new(quic_client)));

        let conn = client_ep
            .connect(server_addr, "localhost")
            .unwrap()
            .await
            .unwrap();
        let session = SkyProtoQuicSession::new(conn);
        session
            .send_uia_frame(FrameFlags::DELTA, 99, 123_456, 7, b"uia-delta-bytes")
            .await
            .unwrap();

        use crate::tiles::*;
        let packet = packetize_compressed_tiles(
            &vec![13; 128 * 64 * 4],
            128,
            64,
            &[DirtyRect {
                x: 0,
                y: 0,
                w: 8,
                h: 8,
            }],
            &[],
            0.6,
        )
        .unwrap();
        assert!(
            session
                .send_tile_update(100, 123457, &packet)
                .await
                .unwrap()
        );
        let cursor =
            CursorShape::new(2, 2, 0, 0, CursorPixelFormat::Bgra8, vec![21; 16], true).unwrap();
        session
            .send_cursor_shape(101, 123458, &cursor)
            .await
            .unwrap();
        let fence = FenceMessage::request(FenceFlags::BLOCK_BEFORE, b"sync".to_vec()).unwrap();
        session.send_fence(102, 123459, &fence).await.unwrap();
        let mut frames = tokio::time::timeout(std::time::Duration::from_secs(4), server_task)
            .await
            .unwrap()
            .unwrap();
        let (hdr, body) = frames.next().unwrap();
        assert_eq!(hdr.lane().unwrap(), Lane::Uia);
        assert_eq!(hdr.seq_num(), 99);
        assert_eq!(hdr.meta(), 7);
        assert_eq!(body, b"uia-delta-bytes");
        let (hdr, body) = frames.next().unwrap();
        assert_eq!(hdr.seq_num(), 100);
        assert!(hdr.flags_typed().contains(FrameFlags::DELTA));
        let mut frame = vec![0; 128 * 64 * 4];
        apply_tile_packet(&mut frame, 128, 64, &decode_tile_packet(&body).unwrap()).unwrap();
        assert_eq!(frame[0], 13);
        let (hdr, body) = frames.next().unwrap();
        assert_eq!(hdr.seq_num(), 101);
        assert!(hdr.flags_typed().contains(FrameFlags::CURSOR));
        assert_eq!(CursorShape::decode(&body).unwrap(), cursor);
        let (hdr, body) = frames.next().unwrap();
        assert_eq!(hdr.seq_num(), 102);
        assert!(hdr.flags_typed().contains(FrameFlags::FENCE));
        assert_eq!(FenceMessage::decode(&body).unwrap(), fence);

        client_ep.wait_idle().await;
    }
}
