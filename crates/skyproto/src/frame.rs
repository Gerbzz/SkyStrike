use crate::ProtoError;

/// Fixed 2-byte magic identifier `"SK"` (`0x53, 0x4B`).
pub const SKYPROTO_MAGIC: [u8; 2] = *b"SK";
/// Current SkyProto wire protocol version.
pub const SKYPROTO_VERSION: u8 = 1;
/// Exact serialized byte length of [`SkyProtoFrameHeader`].
pub const SKYPROTO_HEADER_LEN: usize = 24;

/// Four prioritized logical lanes in every SkyProto session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Lane {
    /// Stream 0: Full-duplex voice audio (20 ms Opus / PCM16) & barge-in flush.
    Voice = 0,
    /// Stream 1: Dirty-rect 64x64 visual tiles / ROI JPEG / H.264 frames.
    Visual = 1,
    /// Stream 2: Compact Postcard binary UIA DOM deltas.
    Uia = 2,
    /// Stream 3: Pipelined action commands, speculative risk, and P0 preempt/cancel.
    Action = 3,
}

impl Lane {
    /// Decodes a 4-bit lane identifier (`0..=3`).
    pub const fn from_u8(v: u8) -> Result<Self, ProtoError> {
        match v {
            0 => Ok(Self::Voice),
            1 => Ok(Self::Visual),
            2 => Ok(Self::Uia),
            3 => Ok(Self::Action),
            _ => Err(ProtoError::InvalidLane(v)),
        }
    }

    /// Strict scheduler priority rank (`0` = highest).
    pub const fn priority_rank(self, flags: FrameFlags) -> u8 {
        if flags.contains(FrameFlags::PREEMPT) {
            return 0;
        }
        match self {
            Self::Action | Self::Voice => 1,
            Self::Uia => 2,
            Self::Visual => 3,
        }
    }
}

/// Bitflags carried in [`SkyProtoFrameHeader::flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameFlags(pub u8);

impl FrameFlags {
    pub const NONE: Self = Self(0);
    pub const KEYFRAME: Self = Self(1 << 0);
    pub const DELTA: Self = Self(1 << 1);
    pub const PREEMPT: Self = Self(1 << 2);
    pub const REDACTED_PII: Self = Self(1 << 3);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Fixed 24-byte zero-allocation SkyProto wire frame header.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkyProtoFrameHeader {
    pub magic: [u8; 2],
    /// Upper 4 bits: protocol version; lower 4 bits: lane (`0..=3`).
    pub version_lane: u8,
    pub flags: u8,
    pub seq: u32,
    pub qpc_us: u64,
    pub meta_u32: u32,
    pub payload_len: u32,
}

const _: () = assert!(std::mem::size_of::<SkyProtoFrameHeader>() == SKYPROTO_HEADER_LEN);

impl SkyProtoFrameHeader {
    /// Constructs a validated frame header for `lane`.
    pub const fn new(
        lane: Lane,
        flags: FrameFlags,
        seq: u32,
        qpc_us: u64,
        meta_u32: u32,
        payload_len: u32,
    ) -> Self {
        Self {
            magic: SKYPROTO_MAGIC,
            version_lane: ((SKYPROTO_VERSION & 0x0F) << 4) | ((lane as u8) & 0x0F),
            flags: flags.0,
            seq,
            qpc_us,
            meta_u32,
            payload_len,
        }
    }

    /// Protocol version nibble (`1`).
    pub const fn version(self) -> u8 {
        self.version_lane >> 4
    }

    /// Decodes the lane nibble (`0..=3`).
    pub const fn lane(self) -> Result<Lane, ProtoError> {
        Lane::from_u8(self.version_lane & 0x0F)
    }

    /// Typed frame flags.
    pub const fn flags_typed(self) -> FrameFlags {
        FrameFlags(self.flags)
    }

    /// Sequence number (copied by value to avoid unaligned field references).
    pub const fn seq_num(self) -> u32 {
        self.seq
    }

    /// Windows `QueryPerformanceCounter` timestamp in microseconds.
    pub const fn timestamp_qpc_us(self) -> u64 {
        self.qpc_us
    }

    /// Lane-specific metadata word.
    pub const fn meta(self) -> u32 {
        self.meta_u32
    }

    /// Payload byte length following the 24-byte header.
    pub const fn payload_size(self) -> u32 {
        self.payload_len
    }

    /// Encodes the header into a fixed 24-byte stack buffer with zero heap allocations.
    pub fn encode_into(&self, out: &mut [u8; SKYPROTO_HEADER_LEN]) {
        out[0..2].copy_from_slice(&self.magic);
        out[2] = self.version_lane;
        out[3] = self.flags;
        let seq = self.seq;
        let qpc_us = self.qpc_us;
        let meta = self.meta_u32;
        let len = self.payload_len;
        out[4..8].copy_from_slice(&seq.to_le_bytes());
        out[8..16].copy_from_slice(&qpc_us.to_le_bytes());
        out[16..20].copy_from_slice(&meta.to_le_bytes());
        out[20..24].copy_from_slice(&len.to_le_bytes());
    }

    /// Encodes the header to an owned 24-byte array.
    pub fn to_bytes(&self) -> [u8; SKYPROTO_HEADER_LEN] {
        let mut buf = [0u8; SKYPROTO_HEADER_LEN];
        self.encode_into(&mut buf);
        buf
    }

    /// Zero-allocation decode from a byte slice of at least 24 bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < SKYPROTO_HEADER_LEN {
            return Err(ProtoError::BufferTooSmall {
                expected: SKYPROTO_HEADER_LEN,
                actual: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1]];
        if magic != SKYPROTO_MAGIC {
            return Err(ProtoError::InvalidMagic(magic));
        }
        let version_lane = bytes[2];
        let version = version_lane >> 4;
        if version != SKYPROTO_VERSION {
            return Err(ProtoError::UnsupportedVersion(version));
        }
        let _ = Lane::from_u8(version_lane & 0x0F)?;
        let flags = bytes[3];
        let seq = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let qpc_us = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let meta_u32 = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let payload_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);

        Ok(Self {
            magic,
            version_lane,
            flags,
            seq,
            qpc_us,
            meta_u32,
            payload_len,
        })
    }
}

/// Writes `header` + `payload` directly into `out` (reusing existing capacity).
pub fn encode_frame_into(
    lane: Lane,
    flags: FrameFlags,
    seq: u32,
    qpc_us: u64,
    meta_u32: u32,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<SkyProtoFrameHeader, ProtoError> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| ProtoError::InvalidDimensions("payload exceeds u32::MAX".into()))?;
    let header = SkyProtoFrameHeader::new(lane, flags, seq, qpc_us, meta_u32, payload_len);
    out.clear();
    out.reserve(SKYPROTO_HEADER_LEN + payload.len());
    let mut raw = [0u8; SKYPROTO_HEADER_LEN];
    header.encode_into(&mut raw);
    out.extend_from_slice(&raw);
    out.extend_from_slice(payload);
    Ok(header)
}

/// Zero-copy decode of a complete `[header(24B)][payload]` slice.
pub fn decode_frame(bytes: &[u8]) -> Result<(SkyProtoFrameHeader, &[u8]), ProtoError> {
    let header = SkyProtoFrameHeader::decode(bytes)?;
    let declared = header.payload_size() as usize;
    let available = bytes.len() - SKYPROTO_HEADER_LEN;
    if available < declared {
        return Err(ProtoError::PayloadLengthMismatch {
            declared,
            available,
        });
    }
    Ok((
        header,
        &bytes[SKYPROTO_HEADER_LEN..SKYPROTO_HEADER_LEN + declared],
    ))
}

/// Priority-0 4-byte preempt/cancel signal (`"SK"`, v1 Action lane, PREEMPT flag, reserved=0).
pub const fn cancel_frame_bytes() -> [u8; 4] {
    [
        SKYPROTO_MAGIC[0],
        SKYPROTO_MAGIC[1],
        ((SKYPROTO_VERSION & 0x0F) << 4) | (Lane::Action as u8),
        FrameFlags::PREEMPT.0,
    ]
}

/// Returns `true` when `bytes` begins with a Priority-0 `SkyProto` cancel header.
pub fn is_cancel_frame(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && bytes[0..2] == SKYPROTO_MAGIC
        && (bytes[2] >> 4) == SKYPROTO_VERSION
        && (bytes[3] & FrameFlags::PREEMPT.0) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_size_is_exactly_24_bytes() {
        assert_eq!(std::mem::size_of::<SkyProtoFrameHeader>(), 24);
    }

    #[test]
    fn header_roundtrip_all_lanes_and_flags() {
        let flags = FrameFlags::KEYFRAME
            .union(FrameFlags::DELTA)
            .union(FrameFlags::REDACTED_PII);
        for lane in [Lane::Voice, Lane::Visual, Lane::Uia, Lane::Action] {
            let hdr = SkyProtoFrameHeader::new(
                lane,
                flags,
                0xDEAD_BEEF,
                0x0123_4567_89AB_CDEF,
                42,
                148_000,
            );
            let mut raw = [0u8; 24];
            hdr.encode_into(&mut raw);
            let decoded = SkyProtoFrameHeader::decode(&raw).expect("valid decode");
            assert_eq!(decoded.version(), SKYPROTO_VERSION);
            assert_eq!(decoded.lane().unwrap(), lane);
            assert_eq!(decoded.flags_typed(), flags);
            assert_eq!(decoded.seq_num(), 0xDEAD_BEEF);
            assert_eq!(decoded.timestamp_qpc_us(), 0x0123_4567_89AB_CDEF);
            assert_eq!(decoded.meta(), 42);
            assert_eq!(decoded.payload_size(), 148_000);
        }
    }

    #[test]
    fn frame_encode_decode_zero_alloc_buffer_reuse() {
        let mut buf = Vec::with_capacity(256);
        let payload = b"skyproto-test-payload";
        encode_frame_into(
            Lane::Visual,
            FrameFlags::DELTA.union(FrameFlags::REDACTED_PII),
            7,
            999_123,
            3,
            payload,
            &mut buf,
        )
        .unwrap();
        assert_eq!(buf.len(), 24 + payload.len());
        let (hdr, body) = decode_frame(&buf).unwrap();
        assert_eq!(hdr.lane().unwrap(), Lane::Visual);
        assert_eq!(hdr.meta(), 3);
        assert_eq!(body, payload);
    }

    #[test]
    fn rejects_bad_magic_and_truncated_payload() {
        let mut bad =
            SkyProtoFrameHeader::new(Lane::Voice, FrameFlags::NONE, 1, 1, 0, 10).to_bytes();
        bad[0] = b'X';
        assert!(matches!(
            SkyProtoFrameHeader::decode(&bad),
            Err(ProtoError::InvalidMagic(_))
        ));

        let valid = SkyProtoFrameHeader::new(Lane::Voice, FrameFlags::NONE, 1, 1, 0, 64).to_bytes();
        assert!(matches!(
            decode_frame(&valid),
            Err(ProtoError::PayloadLengthMismatch {
                declared: 64,
                available: 0
            })
        ));
    }

    #[test]
    fn cancel_frame_has_priority_0() {
        let cancel = cancel_frame_bytes();
        assert!(is_cancel_frame(&cancel));
        assert_eq!(Lane::Action.priority_rank(FrameFlags::PREEMPT), 0);
        assert_eq!(Lane::Visual.priority_rank(FrameFlags::KEYFRAME), 3);
    }
}
