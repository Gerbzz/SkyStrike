use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::ProtoError;

/// Default tile dimension (64x64 pixels) for Stream 1 dirty-rect visual transport.
pub const TILE_SIZE: u32 = 64;

/// Default ROI area fraction (`<= 30%`) below which incremental tiles/diff_box are preferred.
pub const DEFAULT_ROI_AREA_THRESHOLD: f32 = 0.30;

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

/// Wire encoding of an individual 64x64 tile payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TileEncoding {
    RawBgra = 0,
    WebP = 1,
    Jpeg = 2,
    H264 = 3,
}

/// Single 64x64-aligned (edge-clamped) dirty tile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyTile {
    pub tile_x: u16,
    pub tile_y: u16,
    pub width: u16,
    pub height: u16,
    pub encoding: TileEncoding,
    pub payload: Vec<u8>,
}

/// Stream 1 packet carrying either sparse 64x64 dirty tiles or a full-frame fallback indicator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePacket {
    pub frame_width: u32,
    pub frame_height: u32,
    pub total_tiles: u32,
    pub dirty_tiles: Vec<DirtyTile>,
    pub diff_box: Option<DirtyRect>,
    pub full_frame_fallback: bool,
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
    let mut dirty_tiles = Vec::with_capacity(coords.len());
    for (tx, ty) in coords {
        let px = (tx as u32) * TILE_SIZE;
        let py = (ty as u32) * TILE_SIZE;
        let tw = (width - px).min(TILE_SIZE);
        let th = (height - py).min(TILE_SIZE);
        let row_bytes = (tw as usize) * 4;
        let mut payload = Vec::with_capacity(row_bytes * (th as usize));
        for row in 0..th {
            let offset = ((py + row) as usize) * stride + (px as usize) * 4;
            payload.extend_from_slice(&bgra[offset..offset + row_bytes]);
        }
        dirty_tiles.push(DirtyTile {
            tile_x: tx,
            tile_y: ty,
            width: tw as u16,
            height: th as u16,
            encoding: TileEncoding::RawBgra,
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

/// Serializes a [`TilePacket`] using compact binary `postcard`.
pub fn encode_tile_packet(packet: &TilePacket) -> Result<Vec<u8>, ProtoError> {
    postcard::to_allocvec(packet).map_err(|e| ProtoError::Codec(e.to_string()))
}

/// Deserializes a [`TilePacket`] from `postcard` bytes.
pub fn decode_tile_packet(bytes: &[u8]) -> Result<TilePacket, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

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
}
