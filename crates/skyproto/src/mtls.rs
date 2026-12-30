//! Pure-Rust SPKI pin generation, constant-time [`PinnedPeerVerifier`] (for both
//! client-side server pinning and server-side mTLS client pinning over `rustls`/QUIC),
//! and zero-packet UDP route-table local IP probing.
//!
//! Security invariants:
//! - RFC 5280 ASN.1 DER parser strictly extracts the raw `SubjectPublicKeyInfo` TLV
//!   bytes from X.509 certificates while rejecting non-canonical DER lengths, trailing
//!   garbage, or truncated structures.
//! - Pure-Rust FIPS 180-4 SHA-256 computes RFC 7469 `pin-sha256` digests with zero
//!   extra crate dependencies.
//! - [`PinnedPeerVerifier`] compares candidate SPKI hashes against **every** pinned
//!   digest using constant-time bitwise XOR accumulation without short-circuiting,
//!   and still enforces full TLS 1.2 / TLS 1.3 handshake signature verification via
//!   `rustls::crypto::ring`.
//! - [`probe_outbound_local_ip`] queries the OS kernel routing table via unconnected
//!   UDP `connect()` + `local_addr()`, transmitting **zero** network packets.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::sync::Arc;

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, SignatureScheme};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ProtoError;
use crate::transport::ensure_crypto_provider;

// ============================================================================
// Errors & SPKI Pin Representation
// ============================================================================

/// Errors produced by SPKI parsing, pin verification, mTLS config, or route probing.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MtlsError {
    #[error("invalid X.509 DER certificate: {0}")]
    InvalidCertificateDer(String),
    #[error("invalid SPKI pin encoding: {0}")]
    InvalidPinFormat(String),
    #[error("pinned peer verifier requires at least one SPKI pin")]
    EmptyPinSet,
    #[error("peer certificate SPKI pin mismatch (observed {observed})")]
    SpkiPinMismatch { observed: String },
    #[error("TLS / QUIC mTLS configuration error: {0}")]
    TlsConfig(String),
    #[error("UDP route-table IP probe failed: {0}")]
    RouteProbe(String),
}

impl From<MtlsError> for ProtoError {
    fn from(value: MtlsError) -> Self {
        ProtoError::Transport(value.to_string())
    }
}

/// 32-byte SHA-256 hash of a DER-encoded X.509 `SubjectPublicKeyInfo` (`RFC 7469`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpkiPin(pub [u8; 32]);

impl SpkiPin {
    /// Constructs a pin directly from raw SHA-256 digest bytes.
    pub const fn from_bytes(digest: [u8; 32]) -> Self {
        Self(digest)
    }

    /// Extracts `SubjectPublicKeyInfo` from an X.509 DER certificate and hashes it with SHA-256.
    pub fn from_certificate_der(cert_der: &[u8]) -> Result<Self, MtlsError> {
        let spki = extract_spki_der(cert_der)?;
        Ok(Self(sha256(spki)))
    }

    /// Computes a pin directly from DER-encoded `SubjectPublicKeyInfo` bytes.
    pub fn from_spki_der(spki_der: &[u8]) -> Result<Self, MtlsError> {
        if spki_der.len() < 4 || spki_der[0] != 0x30 {
            return Err(MtlsError::InvalidCertificateDer(
                "SPKI must begin with ASN.1 SEQUENCE tag 0x30".into(),
            ));
        }
        Ok(Self(sha256(spki_der)))
    }

    /// Returns the raw 32-byte digest.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats as lowercase `sha256:<64-hex>`.
    pub fn to_hex_string(&self) -> String {
        let mut s = String::with_capacity(7 + 64);
        s.push_str("sha256:");
        for &b in &self.0 {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    /// Formats as RFC 7469 `pin-sha256="<base64>"`.
    pub fn to_rfc7469_string(&self) -> String {
        format!("pin-sha256=\"{}\"", base64_encode_std(&self.0))
    }

    /// Parses either `sha256:<64-hex>`, bare `<64-hex>`, or RFC 7469 `pin-sha256="<base64>"`.
    pub fn parse(raw: &str) -> Result<Self, MtlsError> {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("pin-sha256=") {
            let b64 = rest.trim().trim_matches('"');
            let bytes = base64_decode_std(b64)
                .map_err(|e| MtlsError::InvalidPinFormat(format!("invalid base64 pin: {e}")))?;
            if bytes.len() != 32 {
                return Err(MtlsError::InvalidPinFormat(format!(
                    "expected 32 decoded bytes, got {}",
                    bytes.len()
                )));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&bytes);
            return Ok(Self(arr));
        }
        let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
        if hex.len() != 64 {
            return Err(MtlsError::InvalidPinFormat(format!(
                "expected 64 hex chars, got {}",
                hex.len()
            )));
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = decode_hex_nibble(hex.as_bytes()[i * 2])?;
            let lo = decode_hex_nibble(hex.as_bytes()[i * 2 + 1])?;
            *slot = (hi << 4) | lo;
        }
        Ok(Self(out))
    }

    /// Constant-time 32-byte digest comparison (immune to prefix-timing side channels).
    #[inline(never)]
    pub fn ct_eq(&self, other: &Self) -> bool {
        ct_eq_32(&self.0, &other.0)
    }
}

impl fmt::Debug for SpkiPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex_string())
    }
}

impl fmt::Display for SpkiPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex_string())
    }
}

/// Constant-time 32-byte equality using `std::hint::black_box` to prevent early-exit optimization.
#[inline(never)]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= std::hint::black_box(a[i] ^ b[i]);
    }
    std::hint::black_box(diff) == 0
}

// ============================================================================
// Pure-Rust RFC 5280 ASN.1 DER X.509 SPKI Extractor
// ============================================================================

#[allow(deprecated)]
fn ring_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

/// Decoded ASN.1 DER Tag-Length-Value slice.
struct DerTlv<'a> {
    tag: u8,
    full: &'a [u8],
    value: &'a [u8],
    rest: &'a [u8],
}

/// Reads a single strict DER TLV element.
fn parse_der_tlv(input: &[u8]) -> Result<DerTlv<'_>, MtlsError> {
    if input.len() < 2 {
        return Err(MtlsError::InvalidCertificateDer("truncated DER TLV".into()));
    }
    let tag = input[0];
    let len_byte = input[1];
    let (header_len, value_len) = if (len_byte & 0x80) == 0 {
        (2usize, len_byte as usize)
    } else {
        let num_octets = (len_byte & 0x7F) as usize;
        if num_octets == 0 || num_octets > 4 {
            return Err(MtlsError::InvalidCertificateDer(
                "indefinite or oversized DER length encoding".into(),
            ));
        }
        if input.len() < 2 + num_octets {
            return Err(MtlsError::InvalidCertificateDer(
                "truncated DER long-form length".into(),
            ));
        }
        // Reject non-canonical leading zero byte in DER length.
        if input[2] == 0 {
            return Err(MtlsError::InvalidCertificateDer(
                "non-canonical DER length leading zero".into(),
            ));
        }
        let mut len = 0usize;
        for &b in &input[2..2 + num_octets] {
            len = (len << 8) | (b as usize);
        }
        // Reject long form when short form (< 128) would have sufficed.
        if len < 128 {
            return Err(MtlsError::InvalidCertificateDer(
                "non-minimal DER length encoding".into(),
            ));
        }
        (2 + num_octets, len)
    };
    let total = header_len
        .checked_add(value_len)
        .ok_or_else(|| MtlsError::InvalidCertificateDer("DER length overflow".into()))?;
    if input.len() < total {
        return Err(MtlsError::InvalidCertificateDer(format!(
            "DER value truncated: declared {total}, available {}",
            input.len()
        )));
    }
    Ok(DerTlv {
        tag,
        full: &input[..total],
        value: &input[header_len..total],
        rest: &input[total..],
    })
}

/// Parses an ASN.1 DER `Time` (`UTCTime` `0x17` or `GeneralizedTime` `0x18`, UTC `Z`)
/// into seconds since Unix epoch (`1970-01-01T00:00:00Z`).
fn parse_x509_time_unix(tlv: &DerTlv<'_>) -> Result<u64, MtlsError> {
    let s = std::str::from_utf8(tlv.value).map_err(|_| {
        MtlsError::InvalidCertificateDer("X.509 validity timestamp is not valid ASCII/UTF-8".into())
    })?;
    let bytes = s.as_bytes();
    let parse_2 = |idx: usize| -> Result<u32, MtlsError> {
        let a = bytes
            .get(idx)
            .copied()
            .and_then(|c| c.is_ascii_digit().then_some((c - b'0') as u32));
        let b = bytes
            .get(idx + 1)
            .copied()
            .and_then(|c| c.is_ascii_digit().then_some((c - b'0') as u32));
        match (a, b) {
            (Some(hi), Some(lo)) => Ok(hi * 10 + lo),
            _ => Err(MtlsError::InvalidCertificateDer(
                "non-digit in X.509 validity timestamp".into(),
            )),
        }
    };
    let (year, month, day, hour, min, sec) = match tlv.tag {
        0x17 => {
            // UTCTime: YYMMDDHHMMSSZ (RFC 5280 §4.1.2.5.1: 50..=99 -> 1950..1999, 00..=49 -> 2000..2049)
            if bytes.len() != 13 || bytes[12] != b'Z' {
                return Err(MtlsError::InvalidCertificateDer(format!(
                    "malformed X.509 UTCTime '{s}'"
                )));
            }
            let yy = parse_2(0)?;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (
                year as i64,
                parse_2(2)?,
                parse_2(4)?,
                parse_2(6)?,
                parse_2(8)?,
                parse_2(10)?,
            )
        }
        0x18 => {
            // GeneralizedTime: YYYYMMDDHHMMSSZ (RFC 5280 §4.1.2.5.2)
            if bytes.len() != 15 || bytes[14] != b'Z' {
                return Err(MtlsError::InvalidCertificateDer(format!(
                    "malformed X.509 GeneralizedTime '{s}'"
                )));
            }
            let year = i64::from(parse_2(0)? * 100 + parse_2(2)?);
            (
                year,
                parse_2(4)?,
                parse_2(6)?,
                parse_2(8)?,
                parse_2(10)?,
                parse_2(12)?,
            )
        }
        other => {
            return Err(MtlsError::InvalidCertificateDer(format!(
                "unsupported X.509 Time tag 0x{other:02X}"
            )));
        }
    };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return Err(MtlsError::InvalidCertificateDer(format!(
            "out-of-range X.509 validity timestamp '{s}'"
        )));
    }
    // Howard Hinnant's civil-from-days inverse: days since 1970-01-01.
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    if days < 0 {
        return Ok(0);
    }
    let total_secs = (days as u64)
        .saturating_mul(86_400)
        .saturating_add(u64::from(hour) * 3_600)
        .saturating_add(u64::from(min) * 60)
        .saturating_add(u64::from(sec.min(59)));
    Ok(total_secs)
}

/// Strictly parses an X.509 v1/v2/v3 DER certificate and returns `(spki_der, not_before_unix, not_after_unix)`.
pub fn extract_cert_spki_and_validity(cert_der: &[u8]) -> Result<(&[u8], u64, u64), MtlsError> {
    // Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    let cert = parse_der_tlv(cert_der)?;
    if cert.tag != 0x30 {
        return Err(MtlsError::InvalidCertificateDer(format!(
            "Certificate outer tag must be SEQUENCE (0x30), got 0x{:02X}",
            cert.tag
        )));
    }
    if !cert.rest.is_empty() {
        return Err(MtlsError::InvalidCertificateDer(
            "unexpected trailing bytes after X.509 Certificate SEQUENCE".into(),
        ));
    }

    // TBSCertificate ::= SEQUENCE { ... }
    let tbs = parse_der_tlv(cert.value)?;
    if tbs.tag != 0x30 {
        return Err(MtlsError::InvalidCertificateDer(format!(
            "TBSCertificate tag must be SEQUENCE (0x30), got 0x{:02X}",
            tbs.tag
        )));
    }
    let mut cursor = tbs.value;

    // Field 0 (optional): version [0] EXPLICIT Version (tag 0xA0)
    if let Some(&0xA0) = cursor.first() {
        cursor = parse_der_tlv(cursor)?.rest;
    }

    // Field 1: serialNumber INTEGER (0x02)
    let serial = parse_der_tlv(cursor)?;
    if serial.tag != 0x02 {
        return Err(MtlsError::InvalidCertificateDer(
            "TBSCertificate.serialNumber must be INTEGER (0x02)".into(),
        ));
    }
    cursor = serial.rest;

    // Field 2: signature AlgorithmIdentifier SEQUENCE (0x30)
    // Field 3: issuer Name SEQUENCE (0x30)
    // Field 4: validity Validity SEQUENCE (0x30)
    // Field 5: subject Name SEQUENCE (0x30)
    let mut validity_slice: Option<&[u8]> = None;
    for field_name in ["signature", "issuer", "validity", "subject"] {
        let field = parse_der_tlv(cursor)?;
        if field.tag != 0x30 {
            return Err(MtlsError::InvalidCertificateDer(format!(
                "TBSCertificate.{field_name} must be SEQUENCE (0x30), got 0x{:02X}",
                field.tag
            )));
        }
        if field_name == "validity" {
            validity_slice = Some(field.value);
        }
        cursor = field.rest;
    }

    let val_bytes = validity_slice.ok_or_else(|| {
        MtlsError::InvalidCertificateDer("missing TBSCertificate.validity".into())
    })?;
    let nb_tlv = parse_der_tlv(val_bytes)?;
    let na_tlv = parse_der_tlv(nb_tlv.rest)?;
    let not_before = parse_x509_time_unix(&nb_tlv)?;
    let not_after = parse_x509_time_unix(&na_tlv)?;
    if not_after < not_before {
        return Err(MtlsError::InvalidCertificateDer(
            "X.509 validity notAfter precedes notBefore".into(),
        ));
    }

    // Field 6: subjectPublicKeyInfo SEQUENCE (0x30) -> return exact TLV slice!
    let spki = parse_der_tlv(cursor)?;
    if spki.tag != 0x30 || spki.value.is_empty() {
        return Err(MtlsError::InvalidCertificateDer(
            "TBSCertificate.subjectPublicKeyInfo must be a non-empty SEQUENCE".into(),
        ));
    }
    Ok((spki.full, not_before, not_after))
}

/// Strictly parses an X.509 v1/v2/v3 DER certificate and returns the exact raw DER TLV bytes
/// of `TBSCertificate.subjectPublicKeyInfo`.
pub fn extract_spki_der(cert_der: &[u8]) -> Result<&[u8], MtlsError> {
    extract_cert_spki_and_validity(cert_der).map(|(spki, _, _)| spki)
}

// ============================================================================
// Constant-Time PinnedPeerVerifier (`ServerCertVerifier` + `ClientCertVerifier`)
// ============================================================================

/// Constant-time SPKI-pinned `rustls` certificate verifier supporting BOTH:
/// - Client verifying a server's pinned SPKI (`ServerCertVerifier`), and
/// - Server verifying a mutual-TLS client's pinned SPKI (`ClientCertVerifier`).
///
/// Supports pin rotation by accepting a non-empty set of allowed [`SpkiPin`]s and
/// evaluating every entry in constant time without short-circuiting.
#[derive(Debug, Clone)]
pub struct PinnedPeerVerifier {
    allowed_pins: Vec<SpkiPin>,
    crypto_provider: Arc<rustls::crypto::CryptoProvider>,
    hint_subjects: Vec<DistinguishedName>,
}

impl PinnedPeerVerifier {
    /// Creates a new constant-time verifier enforcing membership in `allowed_pins`.
    pub fn new(allowed_pins: Vec<SpkiPin>) -> Result<Self, MtlsError> {
        if allowed_pins.is_empty() {
            return Err(MtlsError::EmptyPinSet);
        }
        Ok(Self {
            allowed_pins,
            crypto_provider: Arc::new(ring_provider()),
            hint_subjects: Vec::new(),
        })
    }

    /// Convenience constructor for pinning a single [`SpkiPin`].
    pub fn single(pin: SpkiPin) -> Self {
        Self {
            allowed_pins: vec![pin],
            crypto_provider: Arc::new(ring_provider()),
            hint_subjects: Vec::new(),
        }
    }

    /// Returns the configured pin set.
    pub fn pins(&self) -> &[SpkiPin] {
        &self.allowed_pins
    }

    /// Verifies `cert_der` against every configured pin in constant time (never short-circuiting).
    #[inline(never)]
    pub fn verify_cert_der(&self, cert_der: &CertificateDer<'_>) -> Result<SpkiPin, MtlsError> {
        let observed = SpkiPin::from_certificate_der(cert_der.as_ref())?;
        let mut matched = 0u8;
        for allowed in &self.allowed_pins {
            let eq = u8::from(observed.ct_eq(allowed));
            matched |= std::hint::black_box(eq);
        }
        if std::hint::black_box(matched) != 0 {
            Ok(observed)
        } else {
            Err(MtlsError::SpkiPinMismatch {
                observed: observed.to_hex_string(),
            })
        }
    }

    fn verify_cert_for_rustls(
        &self,
        end_entity: &CertificateDer<'_>,
        now: UnixTime,
    ) -> Result<(), rustls::Error> {
        let (_, not_before, not_after) = extract_cert_spki_and_validity(end_entity.as_ref())
            .map_err(|err| {
                let cert_err = match err {
                    MtlsError::InvalidCertificateDer(_) => CertificateError::BadEncoding,
                    _ => CertificateError::Other(rustls::OtherError(Arc::new(err))),
                };
                rustls::Error::InvalidCertificate(cert_err)
            })?;
        let now_secs = now.as_secs();
        if now_secs < not_before {
            return Err(rustls::Error::InvalidCertificate(
                CertificateError::NotValidYet,
            ));
        }
        if now_secs > not_after {
            return Err(rustls::Error::InvalidCertificate(CertificateError::Expired));
        }
        self.verify_cert_der(end_entity).map(|_| ()).map_err(|err| {
            let cert_err = match err {
                MtlsError::InvalidCertificateDer(_) => CertificateError::BadEncoding,
                _ => CertificateError::Other(rustls::OtherError(Arc::new(err))),
            };
            rustls::Error::InvalidCertificate(cert_err)
        })
    }
}

impl ServerCertVerifier for PinnedPeerVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        self.verify_cert_for_rustls(end_entity, now)?;
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.crypto_provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.crypto_provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.crypto_provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

impl ClientCertVerifier for PinnedPeerVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &self.hint_subjects
    }

    fn offer_client_auth(&self) -> bool {
        true
    }

    fn client_auth_mandatory(&self) -> bool {
        true
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        self.verify_cert_for_rustls(end_entity, now)?;
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.crypto_provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.crypto_provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.crypto_provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Builds a mutually-authenticated `quinn::ServerConfig` enforcing pinned client SPKIs.
pub fn build_pinned_quic_mtls_server_config(
    server_certs: Vec<CertificateDer<'static>>,
    server_key: PrivateKeyDer<'static>,
    allowed_client_pins: Vec<SpkiPin>,
) -> Result<quinn::ServerConfig, MtlsError> {
    ensure_crypto_provider();
    let provider = Arc::new(ring_provider());
    let client_verifier = Arc::new(PinnedPeerVerifier::new(allowed_client_pins)?);
    let mut tls = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| MtlsError::TlsConfig(e.to_string()))?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(server_certs, server_key)
        .map_err(|e| MtlsError::TlsConfig(e.to_string()))?;
    tls.alpn_protocols = vec![b"skyproto-1".to_vec(), b"h3".to_vec()];
    let quic_server = QuicServerConfig::try_from(tls)
        .map_err(|e| MtlsError::TlsConfig(format!("QuicServerConfig: {e}")))?;
    Ok(quinn::ServerConfig::with_crypto(Arc::new(quic_server)))
}

/// Builds a `quinn::ClientConfig` presenting a client mTLS certificate and enforcing pinned server SPKIs.
pub fn build_pinned_quic_mtls_client_config(
    client_certs: Vec<CertificateDer<'static>>,
    client_key: PrivateKeyDer<'static>,
    allowed_server_pins: Vec<SpkiPin>,
) -> Result<quinn::ClientConfig, MtlsError> {
    ensure_crypto_provider();
    let provider = Arc::new(ring_provider());
    let server_verifier = Arc::new(PinnedPeerVerifier::new(allowed_server_pins)?);
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| MtlsError::TlsConfig(e.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(server_verifier)
        .with_client_auth_cert(client_certs, client_key)
        .map_err(|e| MtlsError::TlsConfig(e.to_string()))?;
    tls.alpn_protocols = vec![b"skyproto-1".to_vec(), b"h3".to_vec()];
    let quic_client = QuicClientConfig::try_from(tls)
        .map_err(|e| MtlsError::TlsConfig(format!("QuicClientConfig: {e}")))?;
    Ok(quinn::ClientConfig::new(Arc::new(quic_client)))
}

// ============================================================================
// Zero-Packet UDP Route-Table Local IP Probe
// ============================================================================

/// Routing scope classification for a discovered local outbound IP address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteScope {
    Loopback,
    LinkLocal,
    LanPrivate,
    PublicRoutable,
    Unspecified,
}

/// Result of a zero-packet OS routing-table IP probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteProbeResult {
    pub local_ip: IpAddr,
    pub probe_target: SocketAddr,
    pub scope: RouteScope,
    /// Strictly `0`: `UdpSocket::connect` queries the kernel FIB without transmitting packets.
    pub packets_sent: u32,
}

/// Classifies an [`IpAddr`] into its routing scope (RFC 1918, CGNAT, ULA, link-local, loopback, public).
pub fn classify_ip_scope(ip: IpAddr) -> RouteScope {
    match ip {
        IpAddr::V4(v4) => {
            if v4.is_unspecified() {
                RouteScope::Unspecified
            } else if v4.is_loopback() {
                RouteScope::Loopback
            } else if v4.is_link_local() {
                RouteScope::LinkLocal
            } else if v4.is_private()
                || (v4.octets()[0] == 100 && (64..=127).contains(&v4.octets()[1]))
            {
                RouteScope::LanPrivate
            } else {
                RouteScope::PublicRoutable
            }
        }
        IpAddr::V6(v6) => {
            if v6.is_unspecified() {
                RouteScope::Unspecified
            } else if v6.is_loopback() {
                RouteScope::Loopback
            } else if (v6.segments()[0] & 0xFFC0) == 0xFE80 {
                RouteScope::LinkLocal
            } else if (v6.segments()[0] & 0xFE00) == 0xFC00 {
                RouteScope::LanPrivate
            } else {
                RouteScope::PublicRoutable
            }
        }
    }
}

/// Queries the host OS kernel route table to determine the outbound local [`IpAddr`] that
/// would reach `target`, transmitting **zero** UDP packets over the wire.
pub fn probe_outbound_local_ip(target: SocketAddr) -> Result<RouteProbeResult, MtlsError> {
    let bind_addr = match target {
        SocketAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        SocketAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
    };
    let sock = UdpSocket::bind(bind_addr)
        .map_err(|e| MtlsError::RouteProbe(format!("UDP bind({bind_addr}) failed: {e}")))?;
    // Calling `connect()` on a UDP socket performs only a kernel routing lookup;
    // zero packets are transmitted until `send()` is called (which we never call).
    sock.connect(target)
        .map_err(|e| MtlsError::RouteProbe(format!("UDP route connect({target}) failed: {e}")))?;
    let local_ip = sock
        .local_addr()
        .map_err(|e| MtlsError::RouteProbe(format!("UDP local_addr failed: {e}")))?
        .ip();
    Ok(RouteProbeResult {
        local_ip,
        probe_target: target,
        scope: classify_ip_scope(local_ip),
        packets_sent: 0,
    })
}

/// Discovers the preferred outbound local IP via zero-packet UDP route lookup against
/// RFC 5737 documentation/route targets, falling back cleanly to loopback when offline.
pub fn probe_preferred_lan_ip() -> Result<RouteProbeResult, MtlsError> {
    let candidates = [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 9),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1)), 80),
        SocketAddr::new(
            IpAddr::V6(Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1)),
            9,
        ),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9),
    ];
    let mut last_err = None;
    for target in candidates {
        match probe_outbound_local_ip(target) {
            Ok(res) if !res.local_ip.is_unspecified() => return Ok(res),
            Ok(_) => {}
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| MtlsError::RouteProbe("no reachable route candidates".into())))
}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 & RFC 4648 Base64 Helpers
// ============================================================================

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external dependencies, zero `unsafe`).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    };

    let (full_blocks, rem) = data.as_chunks::<64>();
    for blk in full_blocks {
        compress(&mut state, blk);
    }

    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn decode_hex_nibble(b: u8) -> Result<u8, MtlsError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(MtlsError::InvalidPinFormat(format!(
            "invalid hex character '{}'",
            b as char
        ))),
    }
}

fn base64_encode_std(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for c in chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn base64_decode_std(input: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("length must be a multiple of 4");
    }
    let val = |b: u8| -> Result<u8, &'static str> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err("invalid base64 byte"),
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("invalid base64 padding");
        }
    }
    Ok(out)
}

// ============================================================================
// Unit Tests (including Live QUIC mTLS Loopback Verification)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{FrameFlags, Lane};
    use crate::transport::SkyProtoQuicSession;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            SpkiPin::from_bytes(sha256(b"")).to_hex_string(),
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            SpkiPin::from_bytes(sha256(b"abc")).to_hex_string(),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            SpkiPin::from_bytes(sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            ))
            .to_hex_string(),
            "sha256:248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn spki_pin_roundtrips_hex_and_rfc7469_and_rejects_corrupt_der() {
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let cert_der = CertificateDer::from(cert.cert);
        let pin = SpkiPin::from_certificate_der(cert_der.as_ref()).unwrap();

        let from_hex = SpkiPin::parse(&pin.to_hex_string()).unwrap();
        let from_rfc = SpkiPin::parse(&pin.to_rfc7469_string()).unwrap();
        assert!(pin.ct_eq(&from_hex));
        assert!(pin.ct_eq(&from_rfc));

        let mut flipped = pin.0;
        flipped[31] ^= 0x01;
        assert!(!pin.ct_eq(&SpkiPin::from_bytes(flipped)));

        // Non-canonical DER / truncated cert must fail closed.
        assert!(extract_spki_der(&[0x30, 0x80, 0x00, 0x00]).is_err());
        assert!(extract_spki_der(&[0x30, 0x81, 0x05, 0x01, 0x02, 0x03, 0x04, 0x05]).is_err());
        assert!(extract_spki_der(&cert_der.as_ref()[..16]).is_err());
    }

    #[test]
    fn udp_zero_packet_route_table_probe_returns_local_ip_with_zero_packets() {
        let loopback =
            probe_outbound_local_ip(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9)).unwrap();
        assert_eq!(loopback.local_ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(loopback.scope, RouteScope::Loopback);
        assert_eq!(loopback.packets_sent, 0);

        let preferred = probe_preferred_lan_ip().unwrap();
        assert!(!preferred.local_ip.is_unspecified());
        assert_eq!(preferred.packets_sent, 0);

        assert_eq!(
            classify_ip_scope(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))),
            RouteScope::LanPrivate
        );
        assert_eq!(
            classify_ip_scope(IpAddr::V4(Ipv4Addr::new(100, 64, 0, 5))),
            RouteScope::LanPrivate
        );
        assert_eq!(
            classify_ip_scope(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))),
            RouteScope::PublicRoutable
        );
    }

    fn gen_ephemeral_ecdsa_cert(
        cn: &str,
    ) -> (CertificateDer<'static>, PrivateKeyDer<'static>, SpkiPin) {
        let certified = rcgen::generate_simple_self_signed(vec![cn.into()]).unwrap();
        let cert_der = CertificateDer::from(certified.cert);
        let key_der = PrivateKeyDer::try_from(certified.signing_key.serialize_der()).unwrap();
        let pin = SpkiPin::from_certificate_der(cert_der.as_ref()).unwrap();
        (cert_der, key_der, pin)
    }

    #[tokio::test]
    async fn quic_mtls_loopback_accepts_matching_spki_and_rejects_mismatch() {
        ensure_crypto_provider();
        let (srv_cert, srv_key, srv_pin) = gen_ephemeral_ecdsa_cert("localhost");
        let (cli_cert, cli_key, cli_pin) = gen_ephemeral_ecdsa_cert("client.skystrike.local");
        let (rogue_cert, rogue_key, rogue_pin) = gen_ephemeral_ecdsa_cert("rogue.local");
        assert_ne!(srv_pin, rogue_pin);
        assert_ne!(cli_pin, rogue_pin);

        // 1. Valid mTLS QUIC loopback: both server and client SPKI pins match!
        let server_cfg = build_pinned_quic_mtls_server_config(
            vec![srv_cert.clone()],
            srv_key.clone_key(),
            vec![cli_pin],
        )
        .unwrap();
        let server_ep = quinn::Endpoint::server(
            server_cfg,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        )
        .unwrap();
        let server_addr = server_ep.local_addr().unwrap();

        let server_task = tokio::spawn({
            let ep = server_ep.clone();
            async move {
                let incoming = ep.accept().await.unwrap();
                let conn = incoming.await.unwrap();
                let uni = conn.accept_uni().await.unwrap();
                SkyProtoQuicSession::recv_uni_frame(uni).await.unwrap()
            }
        });

        let ok_client_cfg = build_pinned_quic_mtls_client_config(
            vec![cli_cert.clone()],
            cli_key.clone_key(),
            vec![srv_pin],
        )
        .unwrap();
        let mut client_ep =
            quinn::Endpoint::client(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        client_ep.set_default_client_config(ok_client_cfg);

        let conn = client_ep
            .connect(server_addr, "localhost")
            .unwrap()
            .await
            .expect("pinned mTLS handshake must succeed");
        let session = SkyProtoQuicSession::new(conn);
        session
            .send_visual_frame(FrameFlags::KEYFRAME, 1, 777, 1, b"pinned-mtls-ok")
            .await
            .unwrap();

        let (hdr, body) = server_task.await.unwrap();
        assert_eq!(hdr.lane().unwrap(), Lane::Visual);
        assert_eq!(body, b"pinned-mtls-ok");

        // 2. Mismatched server SPKI pin MUST be rejected by client!
        let server_accept_wrong_srv = tokio::spawn({
            let ep = server_ep.clone();
            async move {
                if let Some(inc) = ep.accept().await {
                    let _ = inc.await;
                }
            }
        });
        let wrong_srv_cfg = build_pinned_quic_mtls_client_config(
            vec![cli_cert],
            cli_key,
            vec![rogue_pin], // Wrong server SPKI pin!
        )
        .unwrap();
        client_ep.set_default_client_config(wrong_srv_cfg);
        let bad_srv_res = client_ep.connect(server_addr, "localhost").unwrap().await;
        assert!(
            bad_srv_res.is_err(),
            "client MUST reject server with mismatched SPKI pin"
        );
        let _ = server_accept_wrong_srv.await;

        // 3. Mismatched client SPKI pin MUST be rejected by mTLS server!
        let server_reject_rogue_cli = tokio::spawn({
            let ep = server_ep.clone();
            async move {
                let inc = ep.accept().await.unwrap();
                inc.await.is_err()
            }
        });
        let rogue_cli_cfg = build_pinned_quic_mtls_client_config(
            vec![rogue_cert],
            rogue_key,
            vec![srv_pin], // Client trusts server, but server does NOT pin rogue client!
        )
        .unwrap();
        client_ep.set_default_client_config(rogue_cli_cfg);
        let rogue_res = client_ep.connect(server_addr, "localhost").unwrap().await;
        let server_rejected = server_reject_rogue_cli.await.unwrap();
        assert!(
            rogue_res.is_err() || server_rejected,
            "mTLS server MUST reject client with unpinned SPKI"
        );

        server_ep.close(0u32.into(), b"done");
        client_ep.wait_idle().await;
    }

    #[test]
    fn pinned_peer_verifier_enforces_x509_not_before_and_not_after_validity() {
        let certified = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let cert_der = CertificateDer::from(certified.cert.der().to_vec());
        let pin = SpkiPin::from_certificate_der(cert_der.as_ref()).unwrap();
        let (_, not_before, not_after) = extract_cert_spki_and_validity(cert_der.as_ref()).unwrap();
        assert!(not_after > not_before);

        let verifier = PinnedPeerVerifier::new(vec![pin]).unwrap();
        // Inside validity window succeeds.
        let valid_now = UnixTime::since_unix_epoch(std::time::Duration::from_secs(
            not_before.saturating_add(10),
        ));
        assert!(
            verifier
                .verify_cert_for_rustls(&cert_der, valid_now)
                .is_ok()
        );

        // Before `notBefore` is rejected as NotValidYet even when SPKI pin matches!
        let too_early = UnixTime::since_unix_epoch(std::time::Duration::from_secs(
            not_before.saturating_sub(60),
        ));
        assert!(matches!(
            verifier.verify_cert_for_rustls(&cert_der, too_early),
            Err(rustls::Error::InvalidCertificate(
                CertificateError::NotValidYet
            ))
        ));

        // After `notAfter` is rejected as Expired even when SPKI pin matches!
        let expired = UnixTime::since_unix_epoch(std::time::Duration::from_secs(
            not_after.saturating_add(60),
        ));
        assert!(matches!(
            verifier.verify_cert_for_rustls(&cert_der, expired),
            Err(rustls::Error::InvalidCertificate(CertificateError::Expired))
        ));
    }
}
