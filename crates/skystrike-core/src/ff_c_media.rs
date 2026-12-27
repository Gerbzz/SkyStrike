//! Binary media frames: `[1 byte kind][8 bytes float64 ts][4 bytes uint32 seq][payload]`,
//! header big endian (Python `struct` format `>BdI`, 13 bytes).
//!
//! Ported from Freefall's `clients/core/src/media.rs`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Fixed wire size of a binary media frame header in bytes (`>BdI`: `u8` + `f64` + `u32`).
pub const HEADER_BYTES: usize = 13;

/// PCM16 mono audio sample rate in Hz used by [`MediaKind::AudioIn`] and [`MediaKind::VoiceOut`].
pub const PCM_SAMPLE_RATE_HZ: u32 = 24_000;

/// Channel count for PCM16 audio frames (`1` = mono).
pub const PCM_CHANNELS: u16 = 1;

/// Sample width in bytes for signed 16-bit linear PCM audio frames.
pub const PCM_BYTES_PER_SAMPLE: usize = 2;

/// Discriminant byte identifying the payload kind of a binary media frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MediaKind {
    /// Client -> brain JPEG screen frame.
    ScreenFrame = 1,
    /// Client -> brain PCM16 24 kHz mono audio.
    AudioIn = 2,
    /// Brain -> client PCM16 24 kHz mono agent voice.
    VoiceOut = 3,
}

impl MediaKind {
    /// Converts a raw wire discriminant byte into a [`MediaKind`], returning `None` if unknown.
    pub const fn from_byte(b: u8) -> Option<MediaKind> {
        match b {
            1 => Some(MediaKind::ScreenFrame),
            2 => Some(MediaKind::AudioIn),
            3 => Some(MediaKind::VoiceOut),
            _ => None,
        }
    }

    /// Returns the 1-byte wire discriminant for this media kind.
    pub const fn as_byte(self) -> u8 {
        self as u8
    }

    /// Returns `true` if this media kind carries PCM16 audio (`AudioIn` or `VoiceOut`).
    pub const fn is_audio(self) -> bool {
        matches!(self, MediaKind::AudioIn | MediaKind::VoiceOut)
    }

    /// Returns `true` if this media kind carries a screen frame image (`ScreenFrame`).
    pub const fn is_video(self) -> bool {
        matches!(self, MediaKind::ScreenFrame)
    }
}

impl From<MediaKind> for u8 {
    fn from(kind: MediaKind) -> Self {
        kind.as_byte()
    }
}

impl TryFrom<u8> for MediaKind {
    type Error = MediaFrameError;

    fn try_from(byte: u8) -> Result<Self, Self::Error> {
        MediaKind::from_byte(byte).ok_or(MediaFrameError::UnknownKind { byte })
    }
}

/// Errors produced when decoding or validating a binary media frame.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum MediaFrameError {
    /// Wire buffer contained fewer than [`HEADER_BYTES`] (13) bytes.
    #[error("short media frame")]
    ShortFrame { len: usize },
    /// Leading kind byte did not match any known [`MediaKind`].
    #[error("unknown media kind")]
    UnknownKind { byte: u8 },
    /// Timestamp was `NaN`, infinite, or negative.
    #[error("invalid media timestamp")]
    InvalidTimestamp { ts: f64 },
}

/// Decoded 13-byte big-endian header (`>BdI`) of a binary media frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MediaHeader {
    pub kind: MediaKind,
    /// Non-negative finite timestamp in seconds.
    pub ts: f64,
    /// Sequence number of the frame.
    pub seq: u32,
}

impl MediaHeader {
    /// Constructs a new [`MediaHeader`].
    pub const fn new(kind: MediaKind, ts: f64, seq: u32) -> Self {
        Self { kind, ts, seq }
    }

    /// Returns `true` if `ts` is finite and non-negative (`!ts.is_nan() && ts.is_finite() && ts >= 0.0`).
    pub fn is_valid_timestamp(ts: f64) -> bool {
        ts.is_finite() && ts >= 0.0
    }

    /// Encodes this header into its 13-byte big-endian wire representation (`>BdI`).
    pub fn to_bytes(self) -> [u8; HEADER_BYTES] {
        encode_header(self.kind, self.ts, self.seq)
    }

    /// Decodes and validates a 13-byte big-endian header from the start of `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MediaFrameError> {
        let header: [u8; HEADER_BYTES] = bytes
            .get(..HEADER_BYTES)
            .and_then(|slice| slice.try_into().ok())
            .ok_or(MediaFrameError::ShortFrame { len: bytes.len() })?;

        let kind = MediaKind::try_from(header[0])?;
        let ts = f64::from_be_bytes([
            header[1], header[2], header[3], header[4], header[5], header[6], header[7], header[8],
        ]);
        let seq = u32::from_be_bytes([header[9], header[10], header[11], header[12]]);

        if !Self::is_valid_timestamp(ts) {
            return Err(MediaFrameError::InvalidTimestamp { ts });
        }

        Ok(Self { kind, ts, seq })
    }
}

/// Borrowed view of a binary media frame (`header` + `payload`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MediaFrame<'a> {
    pub header: MediaHeader,
    pub payload: &'a [u8],
}

impl<'a> MediaFrame<'a> {
    /// Constructs a new borrowed [`MediaFrame`].
    pub const fn new(kind: MediaKind, ts: f64, seq: u32, payload: &'a [u8]) -> Self {
        Self {
            header: MediaHeader::new(kind, ts, seq),
            payload,
        }
    }

    /// Encodes this frame into a newly allocated wire buffer.
    pub fn encode(&self) -> Vec<u8> {
        encode(
            self.header.kind,
            self.header.ts,
            self.header.seq,
            self.payload,
        )
    }

    /// Validates the timestamp and encodes this frame into a newly allocated wire buffer.
    pub fn try_encode(&self) -> Result<Vec<u8>, MediaFrameError> {
        try_encode(
            self.header.kind,
            self.header.ts,
            self.header.seq,
            self.payload,
        )
    }

    /// Appends this wire-encoded frame into `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        encode_into(
            self.header.kind,
            self.header.ts,
            self.header.seq,
            self.payload,
            out,
        );
    }

    /// Decodes and validates a borrowed media frame from raw wire bytes.
    pub fn decode(frame: &'a [u8]) -> Result<Self, MediaFrameError> {
        decode_typed(frame)
    }

    /// Total wire length in bytes (`HEADER_BYTES + payload.len()`).
    pub const fn wire_len(&self) -> usize {
        HEADER_BYTES + self.payload.len()
    }
}

/// Encodes the 13-byte big-endian header (`>BdI`) without allocating.
pub fn encode_header(kind: MediaKind, ts: f64, seq: u32) -> [u8; HEADER_BYTES] {
    let mut header = [0u8; HEADER_BYTES];
    header[0] = kind as u8;
    header[1..9].copy_from_slice(&ts.to_be_bytes());
    header[9..13].copy_from_slice(&seq.to_be_bytes());
    header
}

/// Appends a wire-encoded binary media frame (`[header][payload]`) into `out`.
pub fn encode_into(kind: MediaKind, ts: f64, seq: u32, payload: &[u8], out: &mut Vec<u8>) {
    out.reserve(HEADER_BYTES + payload.len());
    out.extend_from_slice(&encode_header(kind, ts, seq));
    out.extend_from_slice(payload);
}

/// Encodes a binary media frame: `[1 byte kind][8 bytes be f64 ts][4 bytes be u32 seq][payload]`.
pub fn encode(kind: MediaKind, ts: f64, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
    encode_into(kind, ts, seq, payload, &mut out);
    out
}

/// Validates that `ts` is finite and non-negative, then encodes a binary media frame.
pub fn try_encode(
    kind: MediaKind,
    ts: f64,
    seq: u32,
    payload: &[u8],
) -> Result<Vec<u8>, MediaFrameError> {
    if !MediaHeader::is_valid_timestamp(ts) {
        return Err(MediaFrameError::InvalidTimestamp { ts });
    }
    Ok(encode(kind, ts, seq, payload))
}

/// Decodes and validates a binary media frame into a typed [`MediaFrame`].
pub fn decode_typed(frame: &[u8]) -> Result<MediaFrame<'_>, MediaFrameError> {
    let header = MediaHeader::from_bytes(frame)?;
    Ok(MediaFrame {
        header,
        payload: &frame[HEADER_BYTES..],
    })
}

/// Decodes and validates a binary media frame into `(kind, ts, seq, payload)`.
///
/// Preserves the exact Freefall wire signature and error strings (`"short media frame"`,
/// `"unknown media kind"`, `"invalid media timestamp"`).
pub fn decode(frame: &[u8]) -> Result<(MediaKind, f64, u32, &[u8]), String> {
    let decoded = decode_typed(frame).map_err(|err| err.to_string())?;
    Ok((
        decoded.header.kind,
        decoded.header.ts,
        decoded.header.seq,
        decoded.payload,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_matches_python_struct_layout() {
        let f = encode(MediaKind::ScreenFrame, 0.5, 17, b"jpeg");
        // struct.pack(">BdI", 1, 0.5, 17) in Python
        assert_eq!(&f[..13], &[1, 0x3f, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17]);
        let (k, ts, seq, p) = decode(&f).unwrap();
        assert_eq!(
            (k, ts, seq, p),
            (MediaKind::ScreenFrame, 0.5, 17, &b"jpeg"[..])
        );
        assert!(decode(&f[..5]).is_err());
        assert!(decode(&encode(MediaKind::VoiceOut, f64::NAN, 1, b"")).is_err());
    }

    #[test]
    fn all_media_kinds_round_trip() {
        let cases = [
            (
                MediaKind::ScreenFrame,
                1u8,
                false,
                true,
                &b"\xff\xd8\xff"[..],
            ),
            (
                MediaKind::AudioIn,
                2u8,
                true,
                false,
                &b"\x00\x01\xfe\xff"[..],
            ),
            (
                MediaKind::VoiceOut,
                3u8,
                true,
                false,
                &b"\x10\x20\x30\x40"[..],
            ),
        ];

        for (idx, (kind, byte, is_audio, is_video, payload)) in cases.into_iter().enumerate() {
            assert_eq!(kind.as_byte(), byte);
            assert_eq!(u8::from(kind), byte);
            assert_eq!(MediaKind::from_byte(byte), Some(kind));
            assert_eq!(MediaKind::try_from(byte), Ok(kind));
            assert_eq!(kind.is_audio(), is_audio);
            assert_eq!(kind.is_video(), is_video);

            let ts = (idx as f64) * 1.25;
            let seq = (idx as u32) + 100;
            let wire = encode(kind, ts, seq, payload);
            assert_eq!(wire.len(), HEADER_BYTES + payload.len());
            assert_eq!(wire[0], byte);

            let (dk, dts, dseq, dpayload) = decode(&wire).unwrap();
            assert_eq!((dk, dts, dseq, dpayload), (kind, ts, seq, payload));
        }
    }

    #[test]
    fn unknown_media_kind_bytes_rejected() {
        for b in 0u8..=u8::MAX {
            let expected = match b {
                1 => Some(MediaKind::ScreenFrame),
                2 => Some(MediaKind::AudioIn),
                3 => Some(MediaKind::VoiceOut),
                _ => None,
            };
            assert_eq!(MediaKind::from_byte(b), expected);

            if expected.is_none() {
                assert_eq!(
                    MediaKind::try_from(b),
                    Err(MediaFrameError::UnknownKind { byte: b })
                );
                let mut raw = [0u8; HEADER_BYTES];
                raw[0] = b;
                assert_eq!(
                    decode_typed(&raw),
                    Err(MediaFrameError::UnknownKind { byte: b })
                );
                assert_eq!(decode(&raw), Err("unknown media kind".to_string()));
            }
        }
    }

    #[test]
    fn short_frames_rejected() {
        let valid = encode(MediaKind::ScreenFrame, 1.0, 42, b"payload");
        for len in 0..HEADER_BYTES {
            let slice = &valid[..len];
            assert_eq!(
                decode_typed(slice),
                Err(MediaFrameError::ShortFrame { len })
            );
            assert_eq!(decode(slice), Err("short media frame".to_string()));
        }
    }

    #[test]
    fn empty_and_large_payloads_round_trip() {
        let empty = encode(MediaKind::AudioIn, 0.0, 0, b"");
        assert_eq!(empty.len(), HEADER_BYTES);
        let frame = MediaFrame::decode(&empty).unwrap();
        assert_eq!(frame.header, MediaHeader::new(MediaKind::AudioIn, 0.0, 0));
        assert!(frame.payload.is_empty());
        assert_eq!(frame.wire_len(), HEADER_BYTES);

        let big_payload: Vec<u8> = (0..65_536u32).map(|i| (i & 0xff) as u8).collect();
        let big_wire = encode(
            MediaKind::ScreenFrame,
            1_700_000_000.125,
            u32::MAX,
            &big_payload,
        );
        assert_eq!(big_wire.len(), HEADER_BYTES + big_payload.len());
        let decoded = decode_typed(&big_wire).unwrap();
        assert_eq!(decoded.header.kind, MediaKind::ScreenFrame);
        assert_eq!(decoded.header.ts, 1_700_000_000.125);
        assert_eq!(decoded.header.seq, u32::MAX);
        assert_eq!(decoded.payload, big_payload.as_slice());
    }

    #[test]
    fn timestamp_validation_edge_cases() {
        let valid_ts = [0.0, -0.0, f64::MIN_POSITIVE, 0.5, 1e9, f64::MAX];
        for ts in valid_ts {
            assert!(MediaHeader::is_valid_timestamp(ts));
            let wire = encode(MediaKind::VoiceOut, ts, 7, b"ok");
            let decoded = decode_typed(&wire).unwrap();
            assert_eq!(decoded.header.ts.to_bits(), ts.to_bits());
        }

        let invalid_ts = [
            -f64::MIN_POSITIVE,
            -0.001,
            -1.0,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for ts in invalid_ts {
            assert!(!MediaHeader::is_valid_timestamp(ts));
            let wire = encode(MediaKind::VoiceOut, ts, 7, b"bad");
            match decode_typed(&wire) {
                Err(MediaFrameError::InvalidTimestamp { ts: got }) => {
                    assert_eq!(got.to_bits(), ts.to_bits());
                }
                other => panic!("expected InvalidTimestamp for {ts:?}, got {other:?}"),
            }
            assert_eq!(decode(&wire), Err("invalid media timestamp".to_string()));
        }
    }

    #[test]
    fn error_precedence_matches_freefall() {
        // Short frame with invalid kind byte -> ShortFrame takes precedence.
        assert_eq!(
            decode_typed(&[99u8; 4]),
            Err(MediaFrameError::ShortFrame { len: 4 })
        );

        // Full header with invalid kind byte AND NaN timestamp -> UnknownKind takes precedence.
        let mut raw = encode(MediaKind::ScreenFrame, f64::NAN, 1, b"");
        raw[0] = 99;
        assert_eq!(
            decode_typed(&raw),
            Err(MediaFrameError::UnknownKind { byte: 99 })
        );
        assert_eq!(decode(&raw), Err("unknown media kind".to_string()));
    }

    #[test]
    fn big_endian_seq_and_ts_byte_order() {
        let header = encode_header(MediaKind::AudioIn, 1.5, 0x0102_0304);
        // 1.5 in IEEE 754 f64 big-endian is 0x3ff8_0000_0000_0000
        let expected = [2, 0x3f, 0xf8, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4];
        assert_eq!(header, expected);
        let parsed = MediaHeader::from_bytes(&header).unwrap();
        assert_eq!(
            parsed,
            MediaHeader::new(MediaKind::AudioIn, 1.5, 0x0102_0304)
        );
    }

    #[test]
    fn encode_into_and_frame_helpers() {
        let frame = MediaFrame::new(MediaKind::VoiceOut, 42.25, 9, b"pcm16");
        let mut buf = vec![0xaa, 0xbb];
        frame.encode_into(&mut buf);
        assert_eq!(buf.len(), 2 + frame.wire_len());
        assert_eq!(&buf[..2], &[0xaa, 0xbb]);

        let decoded = MediaFrame::decode(&buf[2..]).unwrap();
        assert_eq!(decoded, frame);
        assert_eq!(frame.encode(), &buf[2..]);
        assert_eq!(frame.try_encode().unwrap(), &buf[2..]);
    }

    #[test]
    fn try_encode_validates_timestamp() {
        assert!(try_encode(MediaKind::ScreenFrame, 0.0, 0, b"a").is_ok());
        assert!(matches!(
            try_encode(MediaKind::ScreenFrame, -1.0, 0, b"a"),
            Err(MediaFrameError::InvalidTimestamp { .. })
        ));
        assert!(matches!(
            try_encode(MediaKind::ScreenFrame, f64::NAN, 0, b"a"),
            Err(MediaFrameError::InvalidTimestamp { .. })
        ));
        assert!(matches!(
            try_encode(MediaKind::ScreenFrame, f64::INFINITY, 0, b"a"),
            Err(MediaFrameError::InvalidTimestamp { .. })
        ));

        let bad_frame = MediaFrame::new(MediaKind::AudioIn, -0.5, 3, b"x");
        assert!(matches!(
            bad_frame.try_encode(),
            Err(MediaFrameError::InvalidTimestamp { .. })
        ));
    }

    #[test]
    fn pcm_audio_constants_match_protocol_spec() {
        assert_eq!(HEADER_BYTES, 13);
        assert_eq!(PCM_SAMPLE_RATE_HZ, 24_000);
        assert_eq!(PCM_CHANNELS, 1);
        assert_eq!(PCM_BYTES_PER_SAMPLE, 2);
    }
}
