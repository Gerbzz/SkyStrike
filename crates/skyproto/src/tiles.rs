use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::ProtoError;
pub use crate::frame::FrameFlags;

/// Default tile dimension (64x64 pixels) for Stream 1 dirty-rect visual transport.
pub const TILE_SIZE: u32 = 64;

/// Hard security ceiling on any single decoded tile edge (pixels) to prevent remote OOM bombs.
pub const MAX_TILE_DIM: u16 = 1024;

/// Hard security ceiling on pixel count per single decoded tile (`1024 × 1024 = 4 MiB` BGRA).
pub const MAX_TILE_PIXELS: usize = (MAX_TILE_DIM as usize) * (MAX_TILE_DIM as usize);

/// Default ROI area fraction (`<= 30%`) below which incremental tiles/diff_box are preferred.
pub const DEFAULT_ROI_AREA_THRESHOLD: f32 = 0.30;

/// Maximum opaque payload bytes permitted inside an RFB-style [`FenceMessage`].
pub const MAX_FENCE_PAYLOAD_LEN: usize = 64;

/// Maximum allowed dimension (width or height) for an out-of-band [`CursorShape`] sprite.
pub const MAX_CURSOR_DIM: u16 = 256;

/// Default receive-buffer capacity ceiling (`16 MiB`) for [`CompactRecvBuf`].
pub const DEFAULT_COMPACT_RECV_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Default backing capacity (`64 KiB`) above which [`CompactRecvBuf`] compacts at `<= 1/8` utilization.
pub const DEFAULT_COMPACT_THRESHOLD_BYTES: usize = 64 * 1024;

// ============================================================================
// FrameFlags::FENCE + RFB-Style Fence Barriers
// ============================================================================

impl FrameFlags {
    /// Synchronization fence barrier carried in `SkyProtoFrameHeader::flags` (`bit 4`).
    pub const FENCE: Self = Self(1 << 4);
    /// A standalone cursor sprite, never part of the framebuffer baseline.
    pub const CURSOR: Self = Self(1 << 5);
}

/// Fine-grained barrier flags carried inside a [`FenceMessage`] payload
/// (`BlockBefore | BlockAfter | SyncNext | Request`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FenceFlags(pub u32);

impl FenceFlags {
    pub const NONE: Self = Self(0);
    /// All prior messages must be processed before responding to this fence.
    pub const BLOCK_BEFORE: Self = Self(1 << 0);
    /// All subsequent messages must wait until this fence completes.
    pub const BLOCK_AFTER: Self = Self(1 << 1);
    /// Synchronize immediately after the next full frame update.
    pub const SYNC_NEXT: Self = Self(1 << 2);
    /// Marks a fence request (`1`) vs a fence reply (`0`).
    pub const REQUEST: Self = Self(1 << 31);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Wire-level synchronization fence packet (`flags: u32 LE | len: u8 | payload[..<=64]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FenceMessage {
    pub flags: FenceFlags,
    pub payload: Vec<u8>,
}

impl FenceMessage {
    /// Constructs a validated fence request carrying up to 64 opaque correlation bytes.
    pub fn request(flags: FenceFlags, payload: Vec<u8>) -> Result<Self, ProtoError> {
        if payload.len() > MAX_FENCE_PAYLOAD_LEN {
            return Err(ProtoError::InvalidDimensions(format!(
                "fence payload exceeds {MAX_FENCE_PAYLOAD_LEN} bytes"
            )));
        }
        Ok(Self {
            flags: flags.union(FenceFlags::REQUEST),
            payload,
        })
    }

    /// Creates the matching reply echoing the opaque payload with `REQUEST` cleared.
    pub fn make_reply(&self) -> Self {
        Self {
            flags: self.flags.without(FenceFlags::REQUEST),
            payload: self.payload.clone(),
        }
    }

    pub const fn is_request(&self) -> bool {
        self.flags.contains(FenceFlags::REQUEST)
    }

    /// Encodes into `[flags: u32 LE][payload_len: u8][payload...]`.
    pub fn encode(&self) -> Result<Vec<u8>, ProtoError> {
        if self.payload.len() > MAX_FENCE_PAYLOAD_LEN {
            return Err(ProtoError::InvalidDimensions(format!(
                "fence payload exceeds {MAX_FENCE_PAYLOAD_LEN} bytes"
            )));
        }
        let mut out = Vec::with_capacity(5 + self.payload.len());
        out.extend_from_slice(&self.flags.0.to_le_bytes());
        out.push(self.payload.len() as u8);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Decodes a [`FenceMessage`] from its wire representation.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < 5 {
            return Err(ProtoError::BufferTooSmall {
                expected: 5,
                actual: bytes.len(),
            });
        }
        let flags = FenceFlags(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        let len = bytes[4] as usize;
        if len > MAX_FENCE_PAYLOAD_LEN {
            return Err(ProtoError::InvalidDimensions(format!(
                "fence payload length {len} exceeds {MAX_FENCE_PAYLOAD_LEN}"
            )));
        }
        if bytes.len() < 5 + len {
            return Err(ProtoError::BufferTooSmall {
                expected: 5 + len,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            flags,
            payload: bytes[5..5 + len].to_vec(),
        })
    }
}

// ============================================================================
// Dirty Rects, CopyRect (DXGI MoveRects), and ZPaletteRle Lossless Tile Codec
// ============================================================================

/// Pixel rectangle in frame-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl DirtyRect {
    /// Clamps `self` to `[0..frame_w, 0..frame_h]`. Returns `None` if empty.
    pub fn clamp_to_frame(self, frame_w: u32, frame_h: u32) -> Option<Self> {
        if self.w <= 0 || self.h <= 0 || frame_w == 0 || frame_h == 0 {
            return None;
        }
        let x0 = self.x.clamp(0, frame_w as i32);
        let y0 = self.y.clamp(0, frame_h as i32);
        let x1 = self.x.saturating_add(self.w).clamp(0, frame_w as i32);
        let y1 = self.y.saturating_add(self.h).clamp(0, frame_h as i32);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Self {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        })
    }

    pub fn area(self) -> u64 {
        (self.w.max(0) as u64) * (self.h.max(0) as u64)
    }

    pub fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self
            .x
            .saturating_add(self.w)
            .max(other.x.saturating_add(other.w));
        let y1 = self
            .y
            .saturating_add(self.h)
            .max(other.y.saturating_add(other.h));
        Self {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }
}

/// Wire encoding of an individual tile payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TileEncoding {
    RawBgra = 0,
    WebP = 1,
    Jpeg = 2,
    H264 = 3,
    /// Overlap-safe screen-to-screen rectangle copy (wired to DXGI `GetFrameMoveRects`).
    CopyRect = 4,
    /// Pure-Rust lossless indexed-palette + RLE + LZ77 codec optimized for IDE/terminal UI tiles.
    ZPaletteRle = 5,
}

/// Single 64x64-aligned (edge-clamped) dirty tile or `CopyRect` move instruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyTile {
    pub tile_x: u16,
    pub tile_y: u16,
    pub width: u16,
    pub height: u16,
    pub encoding: TileEncoding,
    pub payload: Vec<u8>,
}

/// Stream 1 packet carrying sparse dirty tiles, `CopyRect` scrolls, or a full-frame fallback indicator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePacket {
    pub frame_width: u32,
    pub frame_height: u32,
    pub total_tiles: u32,
    pub dirty_tiles: Vec<DirtyTile>,
    pub diff_box: Option<DirtyRect>,
    pub full_frame_fallback: bool,
}

/// Overlap-safe framebuffer copy descriptor mapping 1:1 to DXGI `DXGI_OUTDUPL_MOVE_RECT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyRectOp {
    pub src_x: i32,
    pub src_y: i32,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
}

impl CopyRectOp {
    /// Serializes into a compact 24-byte wire payload (`6 × 4B LE`).
    pub fn encode_payload(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(&self.src_x.to_le_bytes());
        out.extend_from_slice(&self.src_y.to_le_bytes());
        out.extend_from_slice(&self.dst_x.to_le_bytes());
        out.extend_from_slice(&self.dst_y.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out
    }

    /// Decodes a 24-byte [`CopyRectOp`] payload.
    pub fn decode_payload(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < 24 {
            return Err(ProtoError::BufferTooSmall {
                expected: 24,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            src_x: i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            src_y: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            dst_x: i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            dst_y: i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            width: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            height: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }

    /// Wraps this copy operation into a [`DirtyTile`] with [`TileEncoding::CopyRect`].
    pub fn into_tile(self) -> DirtyTile {
        DirtyTile {
            tile_x: (self.dst_x.max(0) as u32 / TILE_SIZE).min(u16::MAX as u32) as u16,
            tile_y: (self.dst_y.max(0) as u32 / TILE_SIZE).min(u16::MAX as u32) as u16,
            width: self.width.min(u16::MAX as u32) as u16,
            height: self.height.min(u16::MAX as u32) as u16,
            encoding: TileEncoding::CopyRect,
            payload: self.encode_payload(),
        }
    }
}

/// Applies a [`CopyRectOp`] directly onto an in-place BGRA framebuffer, safely handling
/// overlapping vertical and horizontal scroll regions without intermediate full-frame copies.
pub fn apply_copy_rect(
    frame_bgra: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    op: CopyRectOp,
) -> Result<(), ProtoError> {
    if op.width == 0 || op.height == 0 {
        return Ok(());
    }
    let expected = (frame_w as usize)
        .checked_mul(frame_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ProtoError::InvalidDimensions("frame byte size overflow".into()))?;
    if frame_bgra.len() < expected {
        return Err(ProtoError::BufferTooSmall {
            expected,
            actual: frame_bgra.len(),
        });
    }
    if op.src_x < 0
        || op.src_y < 0
        || op.dst_x < 0
        || op.dst_y < 0
        || (op.src_x as u32).saturating_add(op.width) > frame_w
        || (op.src_y as u32).saturating_add(op.height) > frame_h
        || (op.dst_x as u32).saturating_add(op.width) > frame_w
        || (op.dst_y as u32).saturating_add(op.height) > frame_h
    {
        return Err(ProtoError::InvalidDimensions(format!(
            "CopyRect {op:?} exceeds {frame_w}x{frame_h} framebuffer"
        )));
    }
    if op.src_x == op.dst_x && op.src_y == op.dst_y {
        return Ok(());
    }

    let stride = (frame_w as usize) * 4;
    let row_bytes = (op.width as usize) * 4;
    let copy_row = |buf: &mut [u8], row: u32| {
        let sy = (op.src_y as u32 + row) as usize;
        let dy = (op.dst_y as u32 + row) as usize;
        let src_off = sy * stride + (op.src_x as usize) * 4;
        let dst_off = dy * stride + (op.dst_x as usize) * 4;
        buf.copy_within(src_off..src_off + row_bytes, dst_off);
    };

    if op.dst_y > op.src_y {
        for row in (0..op.height).rev() {
            copy_row(frame_bgra, row);
        }
    } else {
        for row in 0..op.height {
            copy_row(frame_bgra, row);
        }
    }
    Ok(())
}

// ---- Pure-Rust ZPaletteRle Lossless Codec ----

const ZPR_MODE_RAW: u8 = 0x00;
const ZPR_MODE_SOLID: u8 = 0x01;
const ZPR_MODE_PALETTE_LZ: u8 = 0x02;
const ZPR_MODE_TRUECOLOR_RLE: u8 = 0x03;

/// Encodes a tightly packed BGRA tile (`width * height * 4` bytes) with lossless `ZPaletteRle`.
///
/// Automatically picks:
/// - `Solid` (5 bytes) for uniform background tiles,
/// - `Palette + RLE + LZ77` for UI/IDE/terminal tiles (`<= 256` distinct colors),
/// - `TrueColor RLE` for gradient/photo tiles (`> 256` colors),
/// - `Raw` passthrough (`+1 byte` worst-case ceiling) for incompressible noise.
pub fn encode_zpalette_rle(bgra: &[u8], width: u16, height: u16) -> Result<Vec<u8>, ProtoError> {
    let pixel_count = (width as usize) * (height as usize);
    let expected = pixel_count * 4;
    if pixel_count == 0 {
        return Err(ProtoError::InvalidDimensions(
            "tile width and height must be non-zero".into(),
        ));
    }
    if bgra.len() != expected {
        return Err(ProtoError::BufferTooSmall {
            expected,
            actual: bgra.len(),
        });
    }

    // Pass 1: discover palette (up to 256 unique BGRA colors).
    let mut palette: Vec<[u8; 4]> = Vec::with_capacity(64);
    let mut color_to_idx: HashMap<u32, u8> = HashMap::with_capacity(64);
    let mut palette_overflow = false;
    let mut indices = Vec::with_capacity(pixel_count);

    for px in bgra.as_chunks::<4>().0 {
        let key = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
        if let Some(&idx) = color_to_idx.get(&key) {
            indices.push(idx);
        } else if palette.len() < 256 {
            let idx = palette.len() as u8;
            palette.push([px[0], px[1], px[2], px[3]]);
            color_to_idx.insert(key, idx);
            indices.push(idx);
        } else {
            palette_overflow = true;
            break;
        }
    }

    if !palette_overflow && palette.len() == 1 {
        let c = palette[0];
        return Ok(vec![ZPR_MODE_SOLID, c[0], c[1], c[2], c[3]]);
    }

    let candidate = if !palette_overflow {
        encode_indexed_rle_lz(&palette, &indices, width as usize)
    } else {
        encode_truecolor_rle(bgra)
    };

    if candidate.len() < bgra.len() + 1 {
        Ok(candidate)
    } else {
        let mut raw = Vec::with_capacity(bgra.len() + 1);
        raw.push(ZPR_MODE_RAW);
        raw.extend_from_slice(bgra);
        Ok(raw)
    }
}

fn encode_indexed_rle_lz(palette: &[[u8; 4]], indices: &[u8], row_width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + palette.len() * 4 + indices.len() / 2);
    out.push(ZPR_MODE_PALETTE_LZ);
    out.push((palette.len() - 1) as u8);
    for c in palette {
        out.extend_from_slice(c);
    }

    let n = indices.len();
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    // Candidate back-reference distances tailored for 2D UI tiles (same row / 1..4 rows up).
    let candidate_dists: [usize; 5] = [
        row_width.max(1),
        row_width.saturating_mul(2).max(1),
        row_width.saturating_mul(3).max(1),
        row_width.saturating_mul(4).max(1),
        8,
    ];

    let flush_literals = |out: &mut Vec<u8>, start: usize, end: usize| {
        let mut s = start;
        while s < end {
            let chunk = (end - s).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&indices[s..s + chunk]);
            s += chunk;
        }
    };

    while pos < n {
        // 1. Measure identical-index RLE run length.
        let b0 = indices[pos];
        let mut run = 1usize;
        while pos + run < n && indices[pos + run] == b0 && run < u16::MAX as usize {
            run += 1;
        }

        // 2. Measure best LZ77 match across row-aligned distances (min 4 bytes to beat 3-byte token).
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if run < 4 && pos >= 4 {
            for &dist in &candidate_dists {
                if dist == 0 || dist > pos || dist > u16::MAX as usize {
                    continue;
                }
                let mut mlen = 0usize;
                let max_len = (n - pos).min(66);
                while mlen < max_len && indices[pos - dist + mlen] == indices[pos + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                }
            }
        }

        if run >= 3 && run >= best_len {
            flush_literals(&mut out, lit_start, pos);
            if run <= 64 {
                out.push(0x80 | ((run - 2) as u8));
                out.push(b0);
            } else {
                out.push(0xBF);
                out.extend_from_slice(&(run as u16).to_le_bytes());
                out.push(b0);
            }
            pos += run;
            lit_start = pos;
        } else if best_len >= 4 {
            flush_literals(&mut out, lit_start, pos);
            out.push(0xC0 | ((best_len - 3) as u8));
            out.extend_from_slice(&(best_dist as u16).to_le_bytes());
            pos += best_len;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }
    flush_literals(&mut out, lit_start, n);
    out
}

fn encode_truecolor_rle(bgra: &[u8]) -> Vec<u8> {
    let px_count = bgra.len() / 4;
    let mut out = Vec::with_capacity(1 + bgra.len() / 2);
    out.push(ZPR_MODE_TRUECOLOR_RLE);
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    let flush_lits = |out: &mut Vec<u8>, start: usize, end: usize| {
        let mut s = start;
        while s < end {
            let chunk = (end - s).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&bgra[s * 4..(s + chunk) * 4]);
            s += chunk;
        }
    };

    while pos < px_count {
        let p0 = &bgra[pos * 4..pos * 4 + 4];
        let mut run = 1usize;
        while pos + run < px_count
            && &bgra[(pos + run) * 4..(pos + run) * 4 + 4] == p0
            && run < u16::MAX as usize
        {
            run += 1;
        }
        if run >= 2 {
            flush_lits(&mut out, lit_start, pos);
            if run <= 128 {
                out.push(0x80 | ((run - 2) as u8));
                out.extend_from_slice(p0);
            } else {
                out.push(0xFF);
                out.extend_from_slice(&(run as u16).to_le_bytes());
                out.extend_from_slice(p0);
            }
            pos += run;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }
    flush_lits(&mut out, lit_start, px_count);
    out
}

/// Decodes a `ZPaletteRle` payload back into exact `width * height * 4` BGRA bytes.
///
/// Enforces hard tile dimension and pixel-budget caps (`MAX_TILE_DIM`, `MAX_TILE_PIXELS`)
/// with checked arithmetic BEFORE allocating so malformed remote packets can never trigger
/// multi-gigabyte OOM bombs.
pub fn decode_zpalette_rle(payload: &[u8], width: u16, height: u16) -> Result<Vec<u8>, ProtoError> {
    if width == 0 || height == 0 {
        return Err(ProtoError::InvalidDimensions(
            "tile width and height must be non-zero".into(),
        ));
    }
    if width > MAX_TILE_DIM || height > MAX_TILE_DIM {
        return Err(ProtoError::InvalidDimensions(format!(
            "tile dimensions {width}x{height} exceed security cap {MAX_TILE_DIM}x{MAX_TILE_DIM}"
        )));
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ProtoError::InvalidDimensions("tile pixel count overflow".into()))?;
    if pixel_count > MAX_TILE_PIXELS {
        return Err(ProtoError::InvalidDimensions(format!(
            "tile pixel count {pixel_count} exceeds security cap {MAX_TILE_PIXELS}"
        )));
    }
    let expected = pixel_count
        .checked_mul(4)
        .ok_or_else(|| ProtoError::InvalidDimensions("tile byte size overflow".into()))?;
    let (&mode, rest) = payload.split_first().ok_or(ProtoError::BufferTooSmall {
        expected: 1,
        actual: 0,
    })?;

    match mode {
        ZPR_MODE_RAW => {
            if rest.len() != expected {
                return Err(ProtoError::PayloadLengthMismatch {
                    declared: expected,
                    available: rest.len(),
                });
            }
            Ok(rest.to_vec())
        }
        ZPR_MODE_SOLID => {
            if rest.len() < 4 {
                return Err(ProtoError::BufferTooSmall {
                    expected: 5,
                    actual: payload.len(),
                });
            }
            let c = [rest[0], rest[1], rest[2], rest[3]];
            let mut out = Vec::with_capacity(expected);
            for _ in 0..pixel_count {
                out.extend_from_slice(&c);
            }
            Ok(out)
        }
        ZPR_MODE_PALETTE_LZ => {
            if rest.is_empty() {
                return Err(ProtoError::BufferTooSmall {
                    expected: 2,
                    actual: payload.len(),
                });
            }
            let pal_len = (rest[0] as usize) + 1;
            let pal_bytes = pal_len * 4;
            if rest.len() < 1 + pal_bytes {
                return Err(ProtoError::BufferTooSmall {
                    expected: 2 + pal_bytes,
                    actual: payload.len(),
                });
            }
            let pal_slice = &rest[1..1 + pal_bytes];
            let stream = &rest[1 + pal_bytes..];

            let mut indices = Vec::with_capacity(pixel_count);
            let mut off = 0usize;
            while off < stream.len() {
                let tag = stream[off];
                off += 1;
                if tag < 0x80 {
                    let count = (tag as usize) + 1;
                    if off + count > stream.len() || indices.len() + count > pixel_count {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle literal run out of bounds".into(),
                        ));
                    }
                    indices.extend_from_slice(&stream[off..off + count]);
                    off += count;
                } else if tag < 0xBF {
                    let count = ((tag & 0x3F) as usize) + 2;
                    if off >= stream.len() || indices.len() + count > pixel_count {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle short RLE run out of bounds".into(),
                        ));
                    }
                    let idx = stream[off];
                    off += 1;
                    indices.resize(indices.len() + count, idx);
                } else if tag == 0xBF {
                    if off + 3 > stream.len() {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle extended RLE truncated".into(),
                        ));
                    }
                    let count = u16::from_le_bytes([stream[off], stream[off + 1]]) as usize;
                    let idx = stream[off + 2];
                    off += 3;
                    if count == 0 || indices.len() + count > pixel_count {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle extended RLE length invalid".into(),
                        ));
                    }
                    indices.resize(indices.len() + count, idx);
                } else {
                    let len = ((tag & 0x3F) as usize) + 3;
                    if off + 2 > stream.len() {
                        return Err(ProtoError::Codec("ZPaletteRle LZ77 token truncated".into()));
                    }
                    let dist = u16::from_le_bytes([stream[off], stream[off + 1]]) as usize;
                    off += 2;
                    if dist == 0 || dist > indices.len() || indices.len() + len > pixel_count {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle LZ77 back-reference out of bounds".into(),
                        ));
                    }
                    for _ in 0..len {
                        let b = indices[indices.len() - dist];
                        indices.push(b);
                    }
                }
            }
            if indices.len() != pixel_count {
                return Err(ProtoError::PayloadLengthMismatch {
                    declared: pixel_count,
                    available: indices.len(),
                });
            }
            let mut out = Vec::with_capacity(expected);
            for idx in indices {
                let i = idx as usize;
                if i >= pal_len {
                    return Err(ProtoError::Codec(format!(
                        "ZPaletteRle palette index {i} >= palette size {pal_len}"
                    )));
                }
                out.extend_from_slice(&pal_slice[i * 4..i * 4 + 4]);
            }
            Ok(out)
        }
        ZPR_MODE_TRUECOLOR_RLE => {
            let mut out = Vec::with_capacity(expected);
            let mut off = 0usize;
            while off < rest.len() {
                let tag = rest[off];
                off += 1;
                if tag < 0x80 {
                    let count = (tag as usize) + 1;
                    let bytes = count * 4;
                    if off + bytes > rest.len() || out.len() + bytes > expected {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle truecolor literal out of bounds".into(),
                        ));
                    }
                    out.extend_from_slice(&rest[off..off + bytes]);
                    off += bytes;
                } else if tag < 0xFF {
                    let count = ((tag & 0x7F) as usize) + 2;
                    if off + 4 > rest.len() || out.len() + count * 4 > expected {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle truecolor RLE out of bounds".into(),
                        ));
                    }
                    let px = &rest[off..off + 4];
                    off += 4;
                    for _ in 0..count {
                        out.extend_from_slice(px);
                    }
                } else {
                    if off + 6 > rest.len() {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle truecolor extended RLE truncated".into(),
                        ));
                    }
                    let count = u16::from_le_bytes([rest[off], rest[off + 1]]) as usize;
                    let px = &rest[off + 2..off + 6];
                    off += 6;
                    if count == 0 || out.len() + count * 4 > expected {
                        return Err(ProtoError::Codec(
                            "ZPaletteRle truecolor extended RLE invalid".into(),
                        ));
                    }
                    for _ in 0..count {
                        out.extend_from_slice(px);
                    }
                }
            }
            if out.len() != expected {
                return Err(ProtoError::PayloadLengthMismatch {
                    declared: expected,
                    available: out.len(),
                });
            }
            Ok(out)
        }
        other => Err(ProtoError::Codec(format!(
            "unknown ZPaletteRle mode byte 0x{other:02X}"
        ))),
    }
}

/// Snaps `dirty_rects` onto a 64x64 grid, deduplicates overlapping tiles, extracts raw BGRA tile
/// slabs, and computes the merged `diff_box`. Sets `full_frame_fallback = true` when the changed
/// tile area exceeds `roi_area_threshold` of the full frame.
pub fn packetize_dirty_tiles(
    bgra: &[u8],
    width: u32,
    height: u32,
    dirty_rects: &[DirtyRect],
    roi_area_threshold: f32,
) -> Result<TilePacket, ProtoError> {
    packetize_tiles_internal(
        bgra,
        width,
        height,
        dirty_rects,
        &[],
        roi_area_threshold,
        false,
    )
}

/// Builds a bandwidth-crushing [`TilePacket`] combining [`TileEncoding::CopyRect`] moves
/// (emitted FIRST so scrolls shift existing framebuffer content) followed by lossless
/// [`TileEncoding::ZPaletteRle`] dirty tiles for newly exposed/mutated 64×64 regions.
pub fn packetize_compressed_tiles(
    bgra: &[u8],
    width: u32,
    height: u32,
    dirty_rects: &[DirtyRect],
    move_rects: &[CopyRectOp],
    roi_area_threshold: f32,
) -> Result<TilePacket, ProtoError> {
    packetize_tiles_internal(
        bgra,
        width,
        height,
        dirty_rects,
        move_rects,
        roi_area_threshold,
        true,
    )
}

fn packetize_tiles_internal(
    bgra: &[u8],
    width: u32,
    height: u32,
    dirty_rects: &[DirtyRect],
    move_rects: &[CopyRectOp],
    roi_area_threshold: f32,
    use_zpalette_rle: bool,
) -> Result<TilePacket, ProtoError> {
    if width == 0 || height == 0 {
        return Err(ProtoError::InvalidDimensions(
            "frame width and height must be non-zero".into(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ProtoError::InvalidDimensions("frame byte size overflow".into()))?;
    if bgra.len() < expected {
        return Err(ProtoError::BufferTooSmall {
            expected,
            actual: bgra.len(),
        });
    }

    let tiles_x = width.div_ceil(TILE_SIZE);
    let tiles_y = height.div_ceil(TILE_SIZE);
    let total_tiles = tiles_x.saturating_mul(tiles_y);

    let mut coords: BTreeSet<(u16, u16)> = BTreeSet::new();
    let mut merged_box: Option<DirtyRect> = None;

    for rect in dirty_rects {
        let Some(clamped) = rect.clamp_to_frame(width, height) else {
            continue;
        };
        merged_box = Some(match merged_box {
            Some(existing) => existing.union(clamped),
            None => clamped,
        });
        let tx0 = (clamped.x as u32) / TILE_SIZE;
        let ty0 = (clamped.y as u32) / TILE_SIZE;
        let tx1 = ((clamped.x as u32 + clamped.w as u32) - 1) / TILE_SIZE;
        let ty1 = ((clamped.y as u32 + clamped.h as u32) - 1) / TILE_SIZE;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                coords.insert((tx as u16, ty as u16));
            }
        }
    }

    let total_area = (width as f64) * (height as f64);
    let changed_tile_area = coords
        .iter()
        .map(|&(tx, ty)| {
            let px = (tx as u32) * TILE_SIZE;
            let py = (ty as u32) * TILE_SIZE;
            let tw = (width - px).min(TILE_SIZE) as u64;
            let th = (height - py).min(TILE_SIZE) as u64;
            tw * th
        })
        .sum::<u64>() as f64;

    let ratio = if total_area > 0.0 {
        (changed_tile_area / total_area) as f32
    } else {
        1.0
    };
    let full_frame_fallback = ratio > roi_area_threshold;

    let stride = (width as usize) * 4;
    let mut dirty_tiles = Vec::with_capacity(move_rects.len() + coords.len());

    // Emit CopyRect moves strictly BEFORE dirty-tile overlays.
    for &mv in move_rects {
        dirty_tiles.push(mv.into_tile());
        let dst_rect = DirtyRect {
            x: mv.dst_x,
            y: mv.dst_y,
            w: mv.width as i32,
            h: mv.height as i32,
        };
        if let Some(clamped) = dst_rect.clamp_to_frame(width, height) {
            merged_box = Some(match merged_box {
                Some(existing) => existing.union(clamped),
                None => clamped,
            });
        }
    }

    let mut scratch = Vec::with_capacity((TILE_SIZE as usize) * (TILE_SIZE as usize) * 4);
    for (tx, ty) in coords {
        let px = (tx as u32) * TILE_SIZE;
        let py = (ty as u32) * TILE_SIZE;
        let tw = (width - px).min(TILE_SIZE);
        let th = (height - py).min(TILE_SIZE);
        let row_bytes = (tw as usize) * 4;
        scratch.clear();
        for row in 0..th {
            let offset = ((py + row) as usize) * stride + (px as usize) * 4;
            scratch.extend_from_slice(&bgra[offset..offset + row_bytes]);
        }
        let (encoding, payload) = if use_zpalette_rle {
            let encoded = encode_zpalette_rle(&scratch, tw as u16, th as u16)?;
            (TileEncoding::ZPaletteRle, encoded)
        } else {
            (TileEncoding::RawBgra, scratch.clone())
        };
        dirty_tiles.push(DirtyTile {
            tile_x: tx,
            tile_y: ty,
            width: tw as u16,
            height: th as u16,
            encoding,
            payload,
        });
    }

    Ok(TilePacket {
        frame_width: width,
        frame_height: height,
        total_tiles,
        dirty_tiles,
        diff_box: merged_box,
        full_frame_fallback,
    })
}

/// Applies every tile in `packet` (`CopyRect`, `RawBgra`, and `ZPaletteRle`) in order onto
/// `frame_bgra`, reconstructing the exact post-frame framebuffer.
pub fn apply_tile_packet(
    frame_bgra: &mut [u8],
    width: u32,
    height: u32,
    packet: &TilePacket,
) -> Result<(), ProtoError> {
    if packet.frame_width != width || packet.frame_height != height {
        return Err(ProtoError::InvalidDimensions(format!(
            "packet {}x{} does not match target framebuffer {}x{}",
            packet.frame_width, packet.frame_height, width, height
        )));
    }
    let stride = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| ProtoError::InvalidDimensions("framebuffer stride overflow".into()))?;
    let required_frame_bytes = stride
        .checked_mul(height as usize)
        .ok_or_else(|| ProtoError::InvalidDimensions("framebuffer size overflow".into()))?;
    if frame_bgra.len() < required_frame_bytes {
        return Err(ProtoError::BufferTooSmall {
            expected: required_frame_bytes,
            actual: frame_bgra.len(),
        });
    }
    for tile in &packet.dirty_tiles {
        match tile.encoding {
            TileEncoding::CopyRect => {
                let op = CopyRectOp::decode_payload(&tile.payload)?;
                apply_copy_rect(frame_bgra, width, height, op)?;
            }
            TileEncoding::RawBgra | TileEncoding::ZPaletteRle => {
                // Validate tile geometry and bounds strictly BEFORE decoding or allocating.
                if tile.width == 0 || tile.height == 0 {
                    return Err(ProtoError::InvalidDimensions(
                        "tile width and height must be non-zero".into(),
                    ));
                }
                let px = u32::from(tile.tile_x)
                    .checked_mul(TILE_SIZE)
                    .ok_or_else(|| {
                        ProtoError::InvalidDimensions("tile X offset overflow".into())
                    })?;
                let py = u32::from(tile.tile_y)
                    .checked_mul(TILE_SIZE)
                    .ok_or_else(|| {
                        ProtoError::InvalidDimensions("tile Y offset overflow".into())
                    })?;
                let tw = u32::from(tile.width);
                let th = u32::from(tile.height);
                let end_x = px.checked_add(tw).ok_or_else(|| {
                    ProtoError::InvalidDimensions("tile right edge overflow".into())
                })?;
                let end_y = py.checked_add(th).ok_or_else(|| {
                    ProtoError::InvalidDimensions("tile bottom edge overflow".into())
                })?;
                if end_x > width || end_y > height {
                    return Err(ProtoError::InvalidDimensions(format!(
                        "tile ({px},{py}) {tw}x{th} exceeds {width}x{height}"
                    )));
                }
                let raw_owned;
                let pixels: &[u8] = match tile.encoding {
                    TileEncoding::RawBgra => &tile.payload,
                    TileEncoding::ZPaletteRle => {
                        raw_owned = decode_zpalette_rle(&tile.payload, tile.width, tile.height)?;
                        &raw_owned
                    }
                    _ => unreachable!(),
                };
                let row_bytes = (tw as usize) * 4;
                let expected_tile_bytes = row_bytes.checked_mul(th as usize).ok_or_else(|| {
                    ProtoError::InvalidDimensions("tile payload size overflow".into())
                })?;
                if pixels.len() != expected_tile_bytes {
                    return Err(ProtoError::PayloadLengthMismatch {
                        declared: expected_tile_bytes,
                        available: pixels.len(),
                    });
                }
                for row in 0..th {
                    let dst_off = ((py + row) as usize) * stride + (px as usize) * 4;
                    let src_off = (row as usize) * row_bytes;
                    frame_bgra[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&pixels[src_off..src_off + row_bytes]);
                }
            }
            other => {
                return Err(ProtoError::Codec(format!(
                    "apply_tile_packet does not decode external codec {other:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Serializes a [`TilePacket`] using compact binary `postcard`.
pub fn encode_tile_packet(packet: &TilePacket) -> Result<Vec<u8>, ProtoError> {
    postcard::to_allocvec(packet).map_err(|e| ProtoError::Codec(e.to_string()))
}

/// Deserializes a [`TilePacket`] from `postcard` bytes.
pub fn decode_tile_packet(bytes: &[u8]) -> Result<TilePacket, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

// ============================================================================
// CompactRecvBuf (1/8-Utilization Compaction + rQwait Atomic Rollback)
// ============================================================================

/// Saved cursor bookmark returned by [`CompactRecvBuf::checkpoint`] for `rQwait` rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecvCheckpoint {
    head: usize,
}

/// Incremental parser return signal distinguishing partial-packet wait from fatal errors.
#[derive(Debug)]
pub enum RecvWaitError {
    /// Not enough bytes available yet; roll back to checkpoint and wait for more network data.
    NeedMoreData { needed: usize },
    /// Fatal protocol framing error.
    Fatal(ProtoError),
}

/// Zero-fragmentation streaming receive queue featuring:
/// - **1/8-utilization automatic compaction** (reclaims consumed prefix & shrinks oversized
///   backing buffers once `unread_len * 8 <= capacity`), and
/// - **Atomic `rQwait` rollback** so partial multi-field wire messages cleanly restore the
///   read cursor without double-buffering.
#[derive(Debug, Clone)]
pub struct CompactRecvBuf {
    buf: Vec<u8>,
    head: usize,
    max_capacity: usize,
    compaction_threshold: usize,
    compactions: u64,
}

impl Default for CompactRecvBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactRecvBuf {
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_COMPACT_RECV_MAX_BYTES,
            DEFAULT_COMPACT_THRESHOLD_BYTES,
        )
    }

    pub fn with_limits(max_capacity: usize, compaction_threshold: usize) -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
            max_capacity: max_capacity.max(256),
            compaction_threshold: compaction_threshold.max(256),
            compactions: 0,
        }
    }

    /// Number of unread bytes currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn backing_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Total number of compaction passes performed.
    #[inline]
    pub fn compactions(&self) -> u64 {
        self.compactions
    }

    /// Contiguous slice of all unread bytes.
    #[inline]
    pub fn unread(&self) -> &[u8] {
        &self.buf[self.head..]
    }

    /// Appends newly arrived bytes from the socket, compacting first if needed to stay under `max_capacity`.
    pub fn push_slice(&mut self, data: &[u8]) -> Result<(), ProtoError> {
        let new_unread = self.len().saturating_add(data.len());
        if new_unread > self.max_capacity {
            return Err(ProtoError::InvalidDimensions(format!(
                "CompactRecvBuf limit exceeded: {new_unread} > {}",
                self.max_capacity
            )));
        }
        if self.head > 0 && self.buf.len().saturating_add(data.len()) > self.max_capacity {
            self.compact_now();
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Captures the current read cursor for `rQwait` atomic rollback.
    #[inline]
    pub fn checkpoint(&self) -> RecvCheckpoint {
        RecvCheckpoint { head: self.head }
    }

    /// Restores the read cursor to `cp` (must not be called across a compaction).
    #[inline]
    pub fn rollback(&mut self, cp: RecvCheckpoint) {
        self.head = cp.head.min(self.buf.len());
    }

    /// Advances the read cursor by `n` bytes without triggering compaction yet (safe inside atomic parses).
    pub fn take_unchecked_slice(&mut self, n: usize) -> Result<&[u8], RecvWaitError> {
        if self.len() < n {
            return Err(RecvWaitError::NeedMoreData { needed: n });
        }
        let start = self.head;
        self.head += n;
        Ok(&self.buf[start..start + n])
    }

    /// Reads exact `u32` little-endian integer inside an atomic parse block.
    pub fn read_u32_le(&mut self) -> Result<u32, RecvWaitError> {
        let s = self.take_unchecked_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Runs `parser` atomically: rolls back to the pre-parse cursor on `NeedMoreData`,
    /// or commits consumption and performs 1/8-utilization compaction on success!
    pub fn try_parse_atomic<T>(
        &mut self,
        parser: impl FnOnce(&mut Self) -> Result<T, RecvWaitError>,
    ) -> Result<Option<T>, ProtoError> {
        let cp = self.checkpoint();
        match parser(self) {
            Ok(val) => {
                self.maybe_compact();
                Ok(Some(val))
            }
            Err(RecvWaitError::NeedMoreData { .. }) => {
                self.rollback(cp);
                Ok(None)
            }
            Err(RecvWaitError::Fatal(e)) => {
                self.rollback(cp);
                Err(e)
            }
        }
    }

    /// Consumes `n` bytes immediately and runs 1/8-utilization compaction check.
    pub fn consume(&mut self, n: usize) -> Result<(), ProtoError> {
        if n > self.len() {
            return Err(ProtoError::BufferTooSmall {
                expected: n,
                actual: self.len(),
            });
        }
        self.head += n;
        self.maybe_compact();
        Ok(())
    }

    fn maybe_compact(&mut self) {
        let unread = self.len();
        if unread == 0 {
            self.buf.clear();
            self.head = 0;
            if self.buf.capacity() >= self.compaction_threshold {
                self.buf.shrink_to(self.compaction_threshold / 4);
                self.compactions = self.compactions.saturating_add(1);
            }
            return;
        }
        let cap = self.buf.capacity();
        if self.head > 0 && cap >= self.compaction_threshold && unread.saturating_mul(8) <= cap {
            self.compact_now();
        }
    }

    fn compact_now(&mut self) {
        let unread = self.len();
        if self.head > 0 && unread > 0 {
            self.buf.copy_within(self.head.., 0);
        }
        self.buf.truncate(unread);
        self.head = 0;
        let target_cap = (unread.saturating_mul(2)).max(self.compaction_threshold / 4);
        if self.buf.capacity() > target_cap {
            self.buf.shrink_to(target_cap);
        }
        self.compactions = self.compactions.saturating_add(1);
    }
}

// ============================================================================
// AnnexBStreamGate & Real-Frame H.264 NAL Probe
// ============================================================================

/// H.264 Annex-B NAL unit classification (`nal_unit_type = header & 0x1F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H264NalKind {
    NonIdrSlice,
    IdrSlice,
    Sei,
    Sps,
    Pps,
    Aud,
    Other(u8),
}

impl H264NalKind {
    pub const fn from_header(header: u8) -> Self {
        match header & 0x1F {
            1 => Self::NonIdrSlice,
            5 => Self::IdrSlice,
            6 => Self::Sei,
            7 => Self::Sps,
            8 => Self::Pps,
            9 => Self::Aud,
            other => Self::Other(other),
        }
    }
}

/// Borrowed slice of a single Annex-B NAL unit (without its 3- or 4-byte start code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnnexBNal<'a> {
    pub kind: H264NalKind,
    pub start_code_len: usize,
    pub payload: &'a [u8],
}

/// Structural probe summary for an H.264 Annex-B access unit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H264ProbeReport {
    pub nal_count: usize,
    pub has_sps: bool,
    pub has_pps: bool,
    pub has_idr: bool,
    pub has_non_idr: bool,
    pub total_rbsp_bytes: usize,
    pub valid_real_frame: bool,
}

/// Splits an Annex-B H.264 byte stream into individual NAL units (`0x000001` or `0x00000001`).
pub fn split_annex_b_nals(stream: &[u8]) -> Vec<AnnexBNal<'_>> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 {
            if stream[i + 2] == 1 {
                starts.push((i, 3));
                i += 3;
                continue;
            }
            if i + 4 <= stream.len() && stream[i + 2] == 0 && stream[i + 3] == 1 {
                starts.push((i, 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }

    let mut out = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let (sc_off, sc_len) = starts[idx];
        let body_start = sc_off + sc_len;
        let body_end = if idx + 1 < starts.len() {
            starts[idx + 1].0
        } else {
            stream.len()
        };
        if body_start < body_end {
            let payload = &stream[body_start..body_end];
            // Reject forbidden_zero_bit == 1 per ITU-T H.264 §7.3.1.
            if (payload[0] & 0x80) == 0 {
                out.push(AnnexBNal {
                    kind: H264NalKind::from_header(payload[0]),
                    start_code_len: sc_len,
                    payload,
                });
            }
        }
    }
    out
}

/// Inspects an Annex-B access unit to verify whether it contains real decodable H.264 NAL units.
pub fn probe_h264_access_unit(stream: &[u8]) -> H264ProbeReport {
    let nals = split_annex_b_nals(stream);
    let mut has_sps = false;
    let mut has_pps = false;
    let mut has_idr = false;
    let mut has_non_idr = false;
    let mut total_rbsp_bytes = 0usize;

    for nal in &nals {
        match nal.kind {
            H264NalKind::Sps => has_sps = true,
            H264NalKind::Pps => has_pps = true,
            H264NalKind::IdrSlice => has_idr = true,
            H264NalKind::NonIdrSlice => has_non_idr = true,
            _ => {}
        }
        total_rbsp_bytes = total_rbsp_bytes.saturating_add(nal.payload.len().saturating_sub(1));
    }

    let valid_real_frame = (has_idr || has_non_idr) && total_rbsp_bytes > 0;
    H264ProbeReport {
        nal_count: nals.len(),
        has_sps,
        has_pps,
        has_idr,
        has_non_idr,
        total_rbsp_bytes,
        valid_real_frame,
    }
}

/// Decision returned by [`AnnexBStreamGate::admit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    /// Stream not synchronized yet; orphaned inter-frame was dropped safely.
    DroppedWaitingForKeyframe,
    /// Parameter sets cached; waiting for first IDR slice.
    CachedParameterSets,
    /// Synchronized decodable Annex-B access unit ready for the video decoder.
    Emit(Vec<u8>),
}

/// Decoder-readiness gate for Annex-B H.264 streams:
/// - Caches latest `SPS` and `PPS` parameter sets,
/// - Drops orphaned P/B slices until a complete `(SPS + PPS + IDR)` sync point arrives,
/// - Automatically injects cached `SPS + PPS` ahead of IDR slices that omit them.
#[derive(Debug, Default, Clone)]
pub struct AnnexBStreamGate {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    synchronized: bool,
    dropped_frames: u64,
}

impl AnnexBStreamGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn is_synchronized(&self) -> bool {
        self.synchronized
    }

    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Resets synchronization after packet loss or seek while retaining cached SPS/PPS.
    pub fn mark_discontinuity(&mut self) {
        self.synchronized = false;
    }

    /// Full reset clearing both sync state and cached parameter sets.
    pub fn reset(&mut self) {
        self.sps = None;
        self.pps = None;
        self.synchronized = false;
    }

    /// Feeds one Annex-B access unit through the synchronization gate.
    pub fn admit(&mut self, access_unit: &[u8]) -> GateDecision {
        let nals = split_annex_b_nals(access_unit);
        if nals.is_empty() {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return GateDecision::DroppedWaitingForKeyframe;
        }

        let mut in_au_sps = false;
        let mut in_au_pps = false;
        let mut has_idr = false;
        let mut has_slice = false;

        for nal in &nals {
            match nal.kind {
                H264NalKind::Sps => {
                    self.sps = Some(nal.payload.to_vec());
                    in_au_sps = true;
                }
                H264NalKind::Pps => {
                    self.pps = Some(nal.payload.to_vec());
                    in_au_pps = true;
                }
                H264NalKind::IdrSlice => {
                    has_idr = true;
                    has_slice = true;
                }
                H264NalKind::NonIdrSlice => {
                    has_slice = true;
                }
                _ => {}
            }
        }

        if !has_slice {
            return if in_au_sps || in_au_pps {
                GateDecision::CachedParameterSets
            } else {
                self.dropped_frames = self.dropped_frames.saturating_add(1);
                GateDecision::DroppedWaitingForKeyframe
            };
        }

        if has_idr {
            let (Some(sps), Some(pps)) = (&self.sps, &self.pps) else {
                self.dropped_frames = self.dropped_frames.saturating_add(1);
                return GateDecision::DroppedWaitingForKeyframe;
            };
            self.synchronized = true;
            if in_au_sps && in_au_pps {
                return GateDecision::Emit(access_unit.to_vec());
            }
            let mut out = Vec::with_capacity(8 + sps.len() + pps.len() + access_unit.len());
            if !in_au_sps {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(sps);
            }
            if !in_au_pps {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(pps);
            }
            out.extend_from_slice(access_unit);
            return GateDecision::Emit(out);
        }

        if self.synchronized {
            GateDecision::Emit(access_unit.to_vec())
        } else {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            GateDecision::DroppedWaitingForKeyframe
        }
    }
}

// ============================================================================
// Out-of-Band CursorShape Hotspot Sprites
// ============================================================================

/// Pixel layout of an out-of-band [`CursorShape`] sprite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CursorPixelFormat {
    Rgba8 = 0,
    Bgra8 = 1,
    /// Packed 1-bit-per-pixel monochrome AND+XOR mask.
    MonoMask = 2,
}

/// Out-of-band cursor sprite with hotspot coordinates and deterministic content hashing
/// for client-side cursor caching (zero redundant cursor sprite uploads).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorShape {
    pub shape_id: u64,
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
    pub format: CursorPixelFormat,
    pub pixels: Vec<u8>,
    pub visible: bool,
}

impl CursorShape {
    /// Constructs and validates an out-of-band cursor sprite, assigning a deterministic `shape_id`.
    pub fn new(
        width: u16,
        height: u16,
        hotspot_x: u16,
        hotspot_y: u16,
        format: CursorPixelFormat,
        pixels: Vec<u8>,
        visible: bool,
    ) -> Result<Self, ProtoError> {
        let mut sprite = Self {
            shape_id: 0,
            width,
            height,
            hotspot_x,
            hotspot_y,
            format,
            pixels,
            visible,
        };
        sprite.validate()?;
        sprite.shape_id = sprite.content_hash();
        Ok(sprite)
    }

    /// Validates dimensions (`1..=256`), hotspot bounds, and exact pixel buffer size.
    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.width == 0
            || self.height == 0
            || self.width > MAX_CURSOR_DIM
            || self.height > MAX_CURSOR_DIM
        {
            return Err(ProtoError::InvalidDimensions(format!(
                "cursor dimensions {}x{} outside 1..={MAX_CURSOR_DIM}",
                self.width, self.height
            )));
        }
        if self.hotspot_x >= self.width || self.hotspot_y >= self.height {
            return Err(ProtoError::InvalidDimensions(format!(
                "cursor hotspot ({},{}) outside {}x{}",
                self.hotspot_x, self.hotspot_y, self.width, self.height
            )));
        }
        let expected = match self.format {
            CursorPixelFormat::Rgba8 | CursorPixelFormat::Bgra8 => {
                (self.width as usize) * (self.height as usize) * 4
            }
            CursorPixelFormat::MonoMask => {
                let row_bytes = (self.width as usize).div_ceil(8);
                row_bytes * (self.height as usize) * 2 // AND + XOR planes
            }
        };
        if self.pixels.len() != expected {
            return Err(ProtoError::PayloadLengthMismatch {
                declared: expected,
                available: self.pixels.len(),
            });
        }
        Ok(())
    }

    /// Stable 64-bit FNV-1a content fingerprint across geometry, hotspot, format, and pixel bytes.
    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &self.width.to_le_bytes());
        mix(&mut h, &self.height.to_le_bytes());
        mix(&mut h, &self.hotspot_x.to_le_bytes());
        mix(&mut h, &self.hotspot_y.to_le_bytes());
        mix(&mut h, &[self.format as u8, u8::from(self.visible)]);
        mix(&mut h, &self.pixels);
        h
    }

    /// Converts sprite pixels into normalized `Rgba8` (`width * height * 4` bytes).
    pub fn to_rgba8(&self) -> Result<Vec<u8>, ProtoError> {
        self.validate()?;
        match self.format {
            CursorPixelFormat::Rgba8 => Ok(self.pixels.clone()),
            CursorPixelFormat::Bgra8 => {
                let mut out = Vec::with_capacity(self.pixels.len());
                for px in self.pixels.as_chunks::<4>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
                Ok(out)
            }
            CursorPixelFormat::MonoMask => {
                let w = self.width as usize;
                let h = self.height as usize;
                let row_bytes = w.div_ceil(8);
                let plane_len = row_bytes * h;
                let and_plane = &self.pixels[..plane_len];
                let xor_plane = &self.pixels[plane_len..];
                let mut out = Vec::with_capacity(w * h * 4);
                for y in 0..h {
                    for x in 0..w {
                        let byte_i = y * row_bytes + (x / 8);
                        let bit = 7 - (x % 8);
                        let and_bit = (and_plane[byte_i] >> bit) & 1;
                        let xor_bit = (xor_plane[byte_i] >> bit) & 1;
                        let rgba = match (and_bit, xor_bit) {
                            (0, 0) => [0, 0, 0, 255],       // opaque black
                            (0, 1) => [255, 255, 255, 255], // opaque white
                            (1, 0) => [0, 0, 0, 0],         // transparent
                            _ => [255, 255, 255, 200],      // inverted highlight
                        };
                        out.extend_from_slice(&rgba);
                    }
                }
                Ok(out)
            }
        }
    }

    /// Serializes this cursor sprite via compact binary `postcard`.
    pub fn encode(&self) -> Result<Vec<u8>, ProtoError> {
        self.validate()?;
        postcard::to_allocvec(self).map_err(|e| ProtoError::Codec(e.to_string()))
    }

    /// Deserializes and validates a [`CursorShape`] from `postcard` bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let shape: Self =
            postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))?;
        shape.validate()?;
        Ok(shape)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_rects_snap_and_deduplicate_64x64_tiles() {
        // 256x128 frame -> 4x2 = 8 total tiles.
        let mut bgra = vec![0x11u8; 256 * 128 * 4];
        // Paint pixel in tile (1, 0) at x=70, y=10.
        bgra[(10 * 256 + 70) * 4] = 0xFE;

        let packet = packetize_dirty_tiles(
            &bgra,
            256,
            128,
            &[
                DirtyRect {
                    x: 68,
                    y: 8,
                    w: 12,
                    h: 12,
                },
                DirtyRect {
                    x: 72,
                    y: 12,
                    w: 8,
                    h: 8,
                },
            ],
            DEFAULT_ROI_AREA_THRESHOLD,
        )
        .unwrap();

        assert_eq!(packet.total_tiles, 8);
        assert_eq!(packet.dirty_tiles.len(), 1);
        assert!(!packet.full_frame_fallback);
        assert_eq!(packet.dirty_tiles[0].tile_x, 1);
        assert_eq!(packet.dirty_tiles[0].tile_y, 0);
        assert_eq!(packet.dirty_tiles[0].payload.len(), 64 * 64 * 4);
        assert_eq!(packet.dirty_tiles[0].payload[(10 * 64 + 6) * 4], 0xFE);

        let wire = encode_tile_packet(&packet).unwrap();
        let round = decode_tile_packet(&wire).unwrap();
        assert_eq!(round, packet);
    }

    #[test]
    fn triggers_full_frame_fallback_above_threshold() {
        let bgra = vec![0u8; 128 * 128 * 4];
        let packet = packetize_dirty_tiles(
            &bgra,
            128,
            128,
            &[DirtyRect {
                x: 0,
                y: 0,
                w: 120,
                h: 120,
            }],
            DEFAULT_ROI_AREA_THRESHOLD,
        )
        .unwrap();
        assert!(packet.full_frame_fallback);
        assert_eq!(packet.dirty_tiles.len(), 4);
    }

    fn render_synthetic_ide_frame(w: u32, h: u32, scroll_offset: u32) -> Vec<u8> {
        let mut frame = vec![0u8; (w * h * 4) as usize];
        // Dark IDE palette: background, gutter, line highlight, 4 syntax colors, status bar.
        let bg = [0x1E, 0x1A, 0x18, 0xFF];
        let gutter = [0x26, 0x22, 0x20, 0xFF];
        let status = [0xCC, 0x7A, 0x00, 0xFF];
        let syntax = [
            [0xE8, 0xE2, 0xDC, 0xFF], // plain identifier
            [0x50, 0xA8, 0xF5, 0xFF], // keyword
            [0x78, 0xD4, 0x98, 0xFF], // string literal
            [0x9A, 0x8E, 0x88, 0xFF], // comment
        ];
        for y in 0..h {
            let virtual_y = y + scroll_offset;
            for x in 0..w {
                let px = if y >= h - 24 {
                    status
                } else if x < 48 {
                    gutter
                } else {
                    // Simulate 16 px tall code lines with syntax-colored character blocks.
                    let line = virtual_y / 16;
                    let sub_y = virtual_y % 16;
                    let indent = 56 + ((line % 4) * 16);
                    let line_len = 240 + ((line * 37) % 420);
                    if (3..12).contains(&sub_y)
                        && x >= indent
                        && x < indent + line_len
                        && (x % 8) < 5
                    {
                        syntax[((line + x / 64) as usize) % syntax.len()]
                    } else {
                        bg
                    }
                };
                let off = ((y * w + x) * 4) as usize;
                frame[off..off + 4].copy_from_slice(&px);
            }
        }
        frame
    }

    #[test]
    fn copy_rect_and_zpalette_rle_crush_ide_scroll_bandwidth_by_over_5x_losslessly() {
        let (w, h) = (512u32, 384u32);
        let scroll_px = 32u32;
        let frame0 = render_synthetic_ide_frame(w, h, 0);
        let frame1 = render_synthetic_ide_frame(w, h, scroll_px);

        // Baseline: RawBgra over the entire scrolled editor viewport (512 x 360).
        let raw_pkt = packetize_dirty_tiles(
            &frame1,
            w,
            h,
            &[DirtyRect {
                x: 0,
                y: 0,
                w: w as i32,
                h: (h - 24) as i32,
            }],
            1.0,
        )
        .unwrap();
        let raw_wire = encode_tile_packet(&raw_pkt).unwrap();

        // Upgraded SkyProto: 1 CopyRect moving lines [32..360) -> [0..328) + ZPaletteRle for newly exposed bottom 32 px!
        let move_op = CopyRectOp {
            src_x: 0,
            src_y: scroll_px as i32,
            dst_x: 0,
            dst_y: 0,
            width: w,
            height: (h - 24) - scroll_px,
        };
        let exposed_dirty = DirtyRect {
            x: 0,
            y: ((h - 24) - scroll_px) as i32,
            w: w as i32,
            h: scroll_px as i32,
        };
        let compressed_pkt =
            packetize_compressed_tiles(&frame1, w, h, &[exposed_dirty], &[move_op], 1.0).unwrap();
        let compressed_wire = encode_tile_packet(&compressed_pkt).unwrap();

        // Verify >= 5x bandwidth reduction (typically > 50x on scrolling IDE frames!).
        let ratio = (raw_wire.len() as f64) / (compressed_wire.len() as f64);
        assert!(
            ratio >= 5.0,
            "expected >= 5.0x compression ratio vs RawBgra, got {ratio:.2}x (raw={}, compressed={})",
            raw_wire.len(),
            compressed_wire.len()
        );

        // Also check full-frame ZPaletteRle alone (without CopyRect) beats >= 5x vs RawBgra!
        let full_zpr = packetize_compressed_tiles(
            &frame1,
            w,
            h,
            &[DirtyRect {
                x: 0,
                y: 0,
                w: w as i32,
                h: h as i32,
            }],
            &[],
            1.0,
        )
        .unwrap();
        let full_zpr_wire = encode_tile_packet(&full_zpr).unwrap();
        let zpr_only_ratio = (raw_wire.len() as f64) / (full_zpr_wire.len() as f64);
        assert!(
            zpr_only_ratio >= 5.0,
            "expected >= 5.0x ZPaletteRle-only ratio on IDE frame, got {zpr_only_ratio:.2}x"
        );

        // Verify bit-for-bit lossless framebuffer reconstruction from frame0 + CopyRect + ZPaletteRle!
        let mut reconstructed = frame0;
        let decoded_pkt = decode_tile_packet(&compressed_wire).unwrap();
        apply_tile_packet(&mut reconstructed, w, h, &decoded_pkt).unwrap();
        assert_eq!(reconstructed, frame1);
    }

    #[test]
    fn zpalette_rle_roundtrips_solid_indexed_and_truecolor_tiles() {
        // 1. Solid tile -> 5 bytes.
        let mut solid = Vec::with_capacity(64 * 64 * 4);
        for _ in 0..(64 * 64) {
            solid.extend_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
        }
        let enc_solid = encode_zpalette_rle(&solid, 64, 64).unwrap();
        assert_eq!(enc_solid.len(), 5);
        assert_eq!(decode_zpalette_rle(&enc_solid, 64, 64).unwrap(), solid);

        // 2. TrueColor (>256 unique colors) gradient tile -> bit-exact roundtrip.
        let mut grad = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u8 {
            for x in 0..64u8 {
                grad.extend_from_slice(&[x * 4, y * 4, x.wrapping_add(y), 0xFF]);
            }
        }
        let enc_grad = encode_zpalette_rle(&grad, 64, 64).unwrap();
        assert_eq!(decode_zpalette_rle(&enc_grad, 64, 64).unwrap(), grad);
    }

    #[test]
    fn frame_flags_fence_and_fence_message_roundtrip() {
        let flags = FrameFlags::KEYFRAME.union(FrameFlags::FENCE);
        assert!(flags.contains(FrameFlags::FENCE));
        assert!(flags.contains(FrameFlags::KEYFRAME));

        let req = FenceMessage::request(
            FenceFlags::BLOCK_BEFORE
                .union(FenceFlags::BLOCK_AFTER)
                .union(FenceFlags::SYNC_NEXT),
            b"sync-42".to_vec(),
        )
        .unwrap();
        assert!(req.is_request());
        let wire = req.encode().unwrap();
        let decoded = FenceMessage::decode(&wire).unwrap();
        assert_eq!(decoded, req);

        let reply = decoded.make_reply();
        assert!(!reply.is_request());
        assert!(reply.flags.contains(FenceFlags::BLOCK_BEFORE));
        assert_eq!(reply.payload, b"sync-42");
    }

    #[test]
    fn compact_recv_buf_supports_rqwait_rollback_and_one_eighth_compaction() {
        let mut q = CompactRecvBuf::with_limits(1024 * 1024, 4096);
        // Push partial framed message: length header (10) + only 4 payload bytes.
        let mut partial = Vec::new();
        partial.extend_from_slice(&10u32.to_le_bytes());
        partial.extend_from_slice(b"abcd");
        q.push_slice(&partial).unwrap();

        let first = q
            .try_parse_atomic(|buf| {
                let len = buf.read_u32_le()? as usize;
                let payload = buf.take_unchecked_slice(len)?;
                Ok(payload.to_vec())
            })
            .unwrap();
        assert!(first.is_none());
        // Cursor rolled back cleanly: all 8 bytes remain unread!
        assert_eq!(q.len(), 8);

        // Push remaining 6 bytes -> atomic parse succeeds!
        q.push_slice(b"efghij").unwrap();
        let second = q
            .try_parse_atomic(|buf| {
                let len = buf.read_u32_le()? as usize;
                let payload = buf.take_unchecked_slice(len)?;
                Ok(payload.to_vec())
            })
            .unwrap();
        assert_eq!(second.as_deref(), Some(b"abcdefghij".as_slice()));
        assert!(q.is_empty());

        // Trigger 1/8-utilization compaction on a 64 KiB burst.
        q.push_slice(&vec![0x5Au8; 65_536]).unwrap();
        let peak_cap = q.backing_capacity();
        assert!(peak_cap >= 65_536);
        q.consume(64_000).unwrap();
        assert_eq!(q.len(), 1_536);
        assert!(q.compactions() >= 1);
        assert!(q.backing_capacity() < peak_cap);
    }

    #[test]
    fn annex_b_stream_gate_drops_orphaned_p_frames_and_injects_sps_pps() {
        let sps = [0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1F];
        let pps = [0x00, 0x00, 0x00, 0x01, 0x68, 0xCE, 0x3C, 0x80];
        let p_frame = [0x00, 0x00, 0x01, 0x41, 0x9A, 0x22, 0x33];
        let idr_only = [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x21];

        let probe = probe_h264_access_unit(&idr_only);
        assert!(probe.valid_real_frame);
        assert!(probe.has_idr);
        assert!(!probe_h264_access_unit(&[0, 0, 0, 1, 0x65]).valid_real_frame);

        let mut gate = AnnexBStreamGate::new();
        // Orphan P-frame before SPS/PPS/IDR must be dropped.
        assert_eq!(
            gate.admit(&p_frame),
            GateDecision::DroppedWaitingForKeyframe
        );
        assert!(!gate.is_synchronized());
        assert_eq!(gate.dropped_frames(), 1);

        // Cache SPS + PPS.
        let mut sps_pps = Vec::new();
        sps_pps.extend_from_slice(&sps);
        sps_pps.extend_from_slice(&pps);
        assert_eq!(gate.admit(&sps_pps), GateDecision::CachedParameterSets);

        // IDR without inline SPS/PPS gets cached SPS + PPS prepended automatically!
        match gate.admit(&idr_only) {
            GateDecision::Emit(emitted) => {
                let rep = probe_h264_access_unit(&emitted);
                assert!(rep.has_sps && rep.has_pps && rep.has_idr);
            }
            other => panic!("expected Emit, got {other:?}"),
        }
        assert!(gate.is_synchronized());

        // Subsequent P-frame passes cleanly until discontinuity.
        assert!(matches!(gate.admit(&p_frame), GateDecision::Emit(_)));
        gate.mark_discontinuity();
        assert_eq!(
            gate.admit(&p_frame),
            GateDecision::DroppedWaitingForKeyframe
        );
    }

    #[test]
    fn cursor_shape_validates_hotspot_converts_bgra_and_roundtrips() {
        let bgra = vec![
            0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0x80, 0x70, 0x80, 0x90, 0xFF, 0x00, 0x00,
            0x00, 0x00,
        ];
        let cursor = CursorShape::new(2, 2, 1, 0, CursorPixelFormat::Bgra8, bgra, true).unwrap();
        let rgba = cursor.to_rgba8().unwrap();
        assert_eq!(&rgba[0..4], &[0x30, 0x20, 0x10, 0xFF]);

        let wire = cursor.encode().unwrap();
        let decoded = CursorShape::decode(&wire).unwrap();
        assert_eq!(decoded, cursor);
        assert_ne!(decoded.shape_id, 0);

        // Out-of-bounds hotspot rejected.
        assert!(CursorShape::new(2, 2, 2, 0, CursorPixelFormat::Rgba8, vec![0; 16], true).is_err());
    }

    #[test]
    fn zpalette_rle_and_apply_tile_packet_reject_oom_bombs_and_oob_framebuffers() {
        // 5-byte ZPR_MODE_SOLID claiming 65535x65535 (17.18 GiB) MUST fail cleanly before allocating.
        let solid_bomb = [ZPR_MODE_SOLID, 0xAA, 0xBB, 0xCC, 0xFF];
        assert!(decode_zpalette_rle(&solid_bomb, u16::MAX, u16::MAX).is_err());

        // ZPR_MODE_PALETTE_LZ claiming 65535x65535 (21.5 GiB) MUST fail cleanly before allocating.
        let lz_bomb = [ZPR_MODE_PALETTE_LZ, 0x00, 0, 0, 0, 255, 0xBF, 0xFF, 0xFF, 0];
        assert!(decode_zpalette_rle(&lz_bomb, u16::MAX, u16::MAX).is_err());

        // OOB tile inside a valid 128x128 framebuffer rejected BEFORE decode_zpalette_rle runs.
        let packet_oob = TilePacket {
            frame_width: 128,
            frame_height: 128,
            total_tiles: 4,
            dirty_tiles: vec![DirtyTile {
                tile_x: 2,
                tile_y: 0,
                width: 64,
                height: 64,
                encoding: TileEncoding::ZPaletteRle,
                payload: solid_bomb.to_vec(),
            }],
            diff_box: None,
            full_frame_fallback: false,
        };
        let mut fb = vec![0u8; 128 * 128 * 4];
        assert!(apply_tile_packet(&mut fb, 128, 128, &packet_oob).is_err());

        // Undersized framebuffer rejected cleanly without panicking.
        let packet_valid_tile = TilePacket {
            frame_width: 128,
            frame_height: 128,
            total_tiles: 4,
            dirty_tiles: vec![DirtyTile {
                tile_x: 0,
                tile_y: 0,
                width: 64,
                height: 64,
                encoding: TileEncoding::ZPaletteRle,
                payload: solid_bomb.to_vec(),
            }],
            diff_box: None,
            full_frame_fallback: false,
        };
        let mut too_small = vec![0u8; 16];
        assert!(apply_tile_packet(&mut too_small, 128, 128, &packet_valid_tile).is_err());
    }
}
