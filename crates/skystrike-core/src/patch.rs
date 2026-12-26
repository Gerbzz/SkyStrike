/// Default patch dimensions (`240×108`) matching OpenSky `clickPatch` verification.
pub const PATCH_WIDTH: u32 = 240;
pub const PATCH_HEIGHT: u32 = 108;

/// Maximum permitted fraction (`<= 0.3%`) of changed pixels before aborting a pixel click.
pub const MAX_CHANGED_FRACTION: f64 = 0.003;
/// Minimum allowed changed-pixel floor for small carets / anti-aliasing jitter.
const MIN_CHANGED_FLOOR: usize = 78;
/// Hard ceiling on changed pixels in a verified patch.
const MAX_CHANGED_CEIL: usize = 320;
/// L1 RGB threshold (`|dR| + |dG| + |dB| > 84`) distinguishing real UI drift from JPEG noise.
const L1_RGB_THRESHOLD: i32 = 84;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Computes the `240×108` patch clamped to `(frame_w, frame_h)` centered on `(cx, cy)`.
pub fn patch_rect_around(cx: i32, cy: i32, frame_w: u32, frame_h: u32) -> Option<PatchRect> {
    if frame_w == 0 || frame_h == 0 {
        return None;
    }
    let w = PATCH_WIDTH.min(frame_w);
    let h = PATCH_HEIGHT.min(frame_h);
    let x = (cx - (w as i32) / 2).clamp(0, (frame_w - w) as i32) as u32;
    let y = (cy - (h as i32) / 2).clamp(0, (frame_h - h) as i32) as u32;
    Some(PatchRect { x, y, w, h })
}

/// Verifies that the `240×108` BGRA region around `(cx, cy)` drifted by `<= 0.3%` L1 RGB pixels
/// (`|dR| + |dG| + |dB| > 84`) between `prev_bgra` and `curr_bgra` (`patchMatches`).
pub fn patch_matches(
    prev_bgra: &[u8],
    curr_bgra: &[u8],
    frame_w: u32,
    frame_h: u32,
    cx: i32,
    cy: i32,
) -> bool {
    let expected_len = (frame_w as usize)
        .saturating_mul(frame_h as usize)
        .saturating_mul(4);
    if prev_bgra.len() < expected_len || curr_bgra.len() < expected_len {
        return false;
    }
    let Some(rect) = patch_rect_around(cx, cy, frame_w, frame_h) else {
        return false;
    };

    let patch_pixels = (rect.w as usize) * (rect.h as usize);
    let limit = ((patch_pixels as f64 * MAX_CHANGED_FRACTION).ceil() as usize)
        .max(MIN_CHANGED_FLOOR)
        .min(MAX_CHANGED_CEIL);
    let stride = (frame_w as usize) * 4;
    let mut changed = 0usize;

    for row in 0..rect.h as usize {
        let base = (rect.y as usize + row) * stride + (rect.x as usize) * 4;
        for col in 0..rect.w as usize {
            let idx = base + col * 4;
            let db = (prev_bgra[idx] as i32 - curr_bgra[idx] as i32).abs();
            let dg = (prev_bgra[idx + 1] as i32 - curr_bgra[idx + 1] as i32).abs();
            let dr = (prev_bgra[idx + 2] as i32 - curr_bgra[idx + 2] as i32).abs();
            if db + dg + dr > L1_RGB_THRESHOLD {
                changed += 1;
                if changed > limit {
                    return false;
                }
            }
        }
    }
    true
}

/// Computes a coarse-to-fine `zoom` ROI box centered on `(cx, cy)` clamped to `(frame_w, frame_h)`.
pub fn zoom_roi_rect(
    cx: i32,
    cy: i32,
    roi_w: u32,
    roi_h: u32,
    frame_w: u32,
    frame_h: u32,
) -> Option<PatchRect> {
    if frame_w == 0 || frame_h == 0 {
        return None;
    }
    let w = roi_w.max(32).min(frame_w);
    let h = roi_h.max(32).min(frame_h);
    let x = (cx - (w as i32) / 2).clamp(0, (frame_w - w) as i32) as u32;
    let y = (cy - (h as i32) / 2).clamp(0, (frame_h - h) as i32) as u32;
    Some(PatchRect { x, y, w, h })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_matches_allows_tiny_jitter_and_rejects_ui_shift() {
        let w = 640u32;
        let h = 480u32;
        let prev = vec![40u8; (w * h * 4) as usize];
        let mut curr = prev.clone();

        // 10 changed pixels (within tolerance) -> passes.
        for x in 300..310 {
            let idx = (240 * w as usize + x) * 4;
            curr[idx] = 250;
            curr[idx + 1] = 250;
            curr[idx + 2] = 250;
        }
        assert!(patch_matches(&prev, &curr, w, h, 320, 240));

        // 200 changed pixels inside 240x108 -> exceeds 0.3% (~78) limit -> rejects.
        for y in 230..250 {
            for x in 310..325 {
                let idx = (y * w as usize + x) * 4;
                curr[idx] = 250;
                curr[idx + 1] = 250;
                curr[idx + 2] = 250;
            }
        }
        assert!(!patch_matches(&prev, &curr, w, h, 320, 240));
    }
}
