//! Local vertical scroll-motion verification near the wheel target.
//!
//! Compares two RGBA/BGRA frames in narrow vertical columns radiating outward
//! from the wheel target rather than across the entire desktop, so an unrelated
//! clock, caret, hover effect, or background redraw does not register as a
//! scroll of the target pane.
//!
//! Each changed row slice votes for the vertical offsets where it reappears in
//! the other frame, weighted by how distinctive it is (blank or flat divider
//! slices contribute little or nothing). Pane boundaries are inferred above and
//! below the pointer where content remained stationary, and static mouse cursors
//! (both the synthetic wheel point and the user's resting pointer) are masked.

use std::time::Instant;

use serde::{Deserialize, Serialize};

/// A row slice that matches in more than this many vertical positions is ignored.
pub const COMMON_LIMIT: usize = 40;

/// Cumulative vote weight sufficient to begin evaluating scroll convergence.
pub const ENOUGH_WEIGHT: f64 = 100.0;

/// Cumulative stationary weight required to mark a pane boundary above or below the pointer.
pub const STILL_THRESHOLD: f64 = 2.0;

/// Default time budget in milliseconds before returning [`ScrollOutcome::Inconclusive`].
pub const DEFAULT_PATIENCE_MS: f64 = 250.0;

/// Pixel exclusion box around a static mouse pointer (arrow or I-beam).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorMargin {
    pub left: isize,
    pub right: isize,
    pub above: isize,
    pub below: isize,
}

/// Default exclusion margin around the wheel point and resting mouse cursor.
pub const CURSOR_MARGIN: CursorMargin = CursorMargin {
    left: 12,
    right: 24,
    above: 16,
    below: 28,
};

/// Normalized point in `[0, 1000]` display coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPoint {
    pub x: f64,
    pub y: f64,
}

impl NormalizedPoint {
    /// Creates a new normalized point.
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Target metadata for a vertical wheel scroll comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScrollTarget {
    /// Horizontal wheel position in `[0, 1000]`.
    pub x: f64,
    /// Vertical wheel position in `[0, 1000]`.
    pub y: f64,
    /// Requested vertical scroll delta (sign determines expected scroll direction).
    pub dy: f64,
    /// Resting position of the user's own mouse pointer in `[0, 1000]`, if elsewhere.
    pub mouse: Option<NormalizedPoint>,
}

impl ScrollTarget {
    /// Creates a new scroll target without a separate resting mouse position.
    pub const fn new(x: f64, y: f64, dy: f64) -> Self {
        Self {
            x,
            y,
            dy,
            mouse: None,
        }
    }

    /// Attaches the user's resting mouse position.
    pub const fn with_mouse(mut self, mouse: NormalizedPoint) -> Self {
        self.mouse = Some(mouse);
        self
    }
}

/// Borrowed 4-channel (RGBA or BGRA) bitmap frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitmapFrame<'a> {
    pub width: usize,
    pub height: usize,
    pub bytes: &'a [u8],
}

impl<'a> BitmapFrame<'a> {
    /// Creates a borrowed bitmap frame view.
    pub const fn new(width: usize, height: usize, bytes: &'a [u8]) -> Self {
        Self {
            width,
            height,
            bytes,
        }
    }
}

/// Owned 4-channel (RGBA or BGRA) bitmap frame produced by a frame decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedBitmapFrame {
    pub width: usize,
    pub height: usize,
    pub bytes: Vec<u8>,
}

impl OwnedBitmapFrame {
    /// Creates an owned bitmap frame.
    pub fn new(width: usize, height: usize, bytes: Vec<u8>) -> Self {
        Self {
            width,
            height,
            bytes,
        }
    }

    /// Borrows this frame as a [`BitmapFrame`].
    pub fn as_frame(&self) -> BitmapFrame<'_> {
        BitmapFrame {
            width: self.width,
            height: self.height,
            bytes: &self.bytes,
        }
    }
}

/// Result of comparing two frames across a vertical scroll action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScrollOutcome {
    /// Confirmed vertical scroll in the requested direction.
    Moved,
    /// No scroll detected (pane stayed still, moved the wrong way, or input invalid).
    NotMoved,
    /// Much changed near the pointer or time budget elapsed, so scroll distance is uncertain.
    Inconclusive,
}

impl ScrollOutcome {
    /// Returns `true` only when vertical movement in the requested direction was confirmed.
    pub const fn is_moved(self) -> bool {
        matches!(self, Self::Moved)
    }

    /// Converts to `Option<bool>` matching OpenSky's `true | false | null` contract.
    pub const fn to_option_bool(self) -> Option<bool> {
        match self {
            Self::Moved => Some(true),
            Self::NotMoved => Some(false),
            Self::Inconclusive => None,
        }
    }
}

impl From<ScrollOutcome> for Option<bool> {
    fn from(outcome: ScrollOutcome) -> Self {
        outcome.to_option_bool()
    }
}

impl From<Option<bool>> for ScrollOutcome {
    fn from(value: Option<bool>) -> Self {
        match value {
            Some(true) => Self::Moved,
            Some(false) => Self::NotMoved,
            None => Self::Inconclusive,
        }
    }
}

/// Compares `before` and `after` frames around `target` to verify vertical scrolling.
///
/// Returns:
/// - [`ScrollOutcome::Moved`] if the pane under the pointer scrolled in the direction of `target.dy`.
/// - [`ScrollOutcome::NotMoved`] if it did not scroll, scrolled the opposite way, or inputs are invalid.
/// - [`ScrollOutcome::Inconclusive`] if substantial content changed near the pointer without a
///   measurable shift (e.g. a full page jump or timeout).
pub fn compare(
    before: Option<&BitmapFrame<'_>>,
    after: Option<&BitmapFrame<'_>>,
    target: &ScrollTarget,
) -> ScrollOutcome {
    let started = Instant::now();
    compare_with_clock(before, after, target, DEFAULT_PATIENCE_MS, || {
        started.elapsed().as_secs_f64() * 1000.0
    })
}

/// Same as [`compare`], but accepts a custom patience budget (in milliseconds) and
/// monotonic clock closure returning milliseconds, enabling deterministic testing.
pub fn compare_with_clock<F>(
    before: Option<&BitmapFrame<'_>>,
    after: Option<&BitmapFrame<'_>>,
    target: &ScrollTarget,
    patience_ms: f64,
    mut now_ms: F,
) -> ScrollOutcome
where
    F: FnMut() -> f64,
{
    let (Some(a), Some(b)) = (before, after) else {
        return ScrollOutcome::NotMoved;
    };
    if !(target.x >= 0.0 && target.y >= 0.0 && target.x <= 1000.0 && target.y <= 1000.0)
        || target.dy.is_nan()
        || target.dy == 0.0
    {
        return ScrollOutcome::NotMoved;
    }

    let width = a.width;
    let height = a.height;
    let expected_len = match width.checked_mul(height).and_then(|n| n.checked_mul(4)) {
        Some(len) => len,
        None => return ScrollOutcome::NotMoved,
    };
    if width != b.width
        || height != b.height
        || width < 32
        || height < 32
        || a.bytes.len() != expected_len
        || b.bytes.len() != expected_len
    {
        return ScrollOutcome::NotMoved;
    }

    let pixel = |x: f64, y: f64| -> (isize, isize) {
        (
            js_round((x * (width - 1) as f64) / 1000.0),
            js_round((y * (height - 1) as f64) / 1000.0),
        )
    };

    let (cx, cy) = pixel(target.x, target.y);
    let mut arrows = [(0isize, 0isize); 2];
    arrows[0] = (cx, cy);
    let mut arrow_count = 1usize;
    if let Some(mouse) = target.mouse
        && mouse.x.is_finite()
        && mouse.y.is_finite()
    {
        arrows[1] = pixel(mouse.x, mouse.y);
        arrow_count = 2;
    }

    let wide = (width / 34).max(8);
    let gap = (wide / 16).max(1);
    let points = wide / gap;
    let farthest = ((height as f64) * 0.88).floor() as usize;
    let radius = ((height as f64) * 0.38).ceil() as isize;
    let pace = js_round(height as f64 / 270.0).max(1) as usize;
    let band = pace * 4;
    let table_len = 2 * farthest + 1;

    let mut state = CompareState {
        a: *a,
        b: *b,
        width,
        height,
        cy,
        arrows,
        arrow_count,
        wide,
        gap,
        points,
        farthest,
        radius,
        pace,
        band,
        votes: vec![0.0; table_len],
        columns: vec![0u32; table_len],
        parts: vec![0u32; table_len],
        now: vec![0.0; height],
        then: vec![0.0; height],
        top: 0,
        bottom: height,
        low: height,
        high: 0,
        total: 0.0,
        near: None,
    };

    let way: isize = if target.dy > 0.0 { 1 } else { -1 };
    let began = now_ms();

    // Start at the pointer and expand outward, also across blank space. Whatever
    // stayed belongs to another pane or to one that didn't scroll; stop there.
    let start = (cx - (wide >> 1) as isize).clamp(0, (width - wide) as isize) as usize;
    if state.look(start, 1) {
        return ScrollOutcome::NotMoved;
    }

    let mut open = [true, true];
    // Another pane beside this one can have text where this one is blank.
    let mut rooms = [[state.top, state.bottom], [state.top, state.bottom]];

    let mut i = 1usize;
    while open[0] || open[1] {
        // The first columns can be full of what came into view with a long scroll.
        if i > 2 && state.total >= ENOUGH_WEIGHT {
            if state.moved(way) {
                return ScrollOutcome::Moved;
            }
            if state.near.is_none() {
                state.near = Some(NearSnapshot {
                    votes: state.votes.clone(),
                    total: state.total,
                });
            }
            if now_ms() - began > patience_ms {
                return ScrollOutcome::Inconclusive;
            }
        }

        for side in 0..2usize {
            let offset = if side == 1 { i as isize } else { -(i as isize) } * wide as isize;
            let left = start as isize + offset;
            if state.total == 0.0 {
                state.top = rooms[side][0];
                state.bottom = rooms[side][1];
            }
            if open[side] {
                let in_bounds = left >= 0 && (left as usize) + wide <= width;
                let bit = 1u32 << (1 + ((2 * i + side) % 30));
                open[side] = in_bounds && !state.look(left as usize, bit);
            }
            if state.total == 0.0 {
                rooms[side] = [state.top, state.bottom];
            }
        }
        i += 1;
    }

    if state.moved(way) {
        ScrollOutcome::Moved
    } else if state.near.is_some() && !state.moved(-way) {
        ScrollOutcome::Inconclusive
    } else {
        ScrollOutcome::NotMoved
    }
}

/// Convenience predicate returning `true` iff [`compare`] confirms vertical scroll movement.
pub fn scroll_moved(
    before: Option<&BitmapFrame<'_>>,
    after: Option<&BitmapFrame<'_>>,
    target: &ScrollTarget,
) -> bool {
    compare(before, after, target).is_moved()
}

/// Builds a reusable scroll checker around a frame decoder (e.g. PNG/data-URL to RGBA bitmap).
pub fn scroll_check<T: ?Sized, D>(
    mut decode: D,
) -> impl FnMut(&T, &T, &ScrollTarget) -> ScrollOutcome
where
    D: FnMut(&T) -> Option<OwnedBitmapFrame>,
{
    move |before: &T, after: &T, target: &ScrollTarget| {
        let a = decode(before);
        let b = decode(after);
        compare(
            a.as_ref().map(OwnedBitmapFrame::as_frame).as_ref(),
            b.as_ref().map(OwnedBitmapFrame::as_frame).as_ref(),
            target,
        )
    }
}

struct ColumnData {
    rows: Vec<u8>,
    sums: Vec<i32>,
}

struct NearSnapshot {
    votes: Vec<f64>,
    total: f64,
}

struct BestShift {
    score: f64,
    distance: isize,
    spread: bool,
    share: f64,
}

struct CompareState<'a> {
    a: BitmapFrame<'a>,
    b: BitmapFrame<'a>,
    width: usize,
    height: usize,
    cy: isize,
    arrows: [(isize, isize); 2],
    arrow_count: usize,
    wide: usize,
    gap: usize,
    points: usize,
    farthest: usize,
    radius: isize,
    pace: usize,
    band: usize,
    votes: Vec<f64>,
    columns: Vec<u32>,
    parts: Vec<u32>,
    now: Vec<f64>,
    then: Vec<f64>,
    top: usize,
    bottom: usize,
    low: usize,
    high: usize,
    total: f64,
    near: Option<NearSnapshot>,
}

impl CompareState<'_> {
    /// Extracts a vertically smoothed column sample with rotating RGB channels.
    fn extract_column(&self, frame: BitmapFrame<'_>, left: usize) -> ColumnData {
        let mut rows = vec![0u8; self.height * self.points];
        let mut sums = vec![0i32; self.height * 4];
        let stride = self.width * 4;
        let bytes = frame.bytes;
        let last_row = self.height - 1;

        for p in 0..self.points {
            let offset = (left + p * self.gap) * 4 + (p % 3);
            let quarter = (p * 4) / self.points;
            for row in 0..self.height {
                let prev = row.saturating_sub(1);
                let next = (row + 1).min(last_row);
                let value = ((bytes[prev * stride + offset] as u32
                    + 2 * bytes[row * stride + offset] as u32
                    + bytes[next * stride + offset] as u32)
                    >> 2) as u8;
                rows[row * self.points + p] = value;
                sums[row * 4 + quarter] += value as i32;
            }
        }

        ColumnData { rows, sums }
    }

    fn difference(
        &self,
        from: &ColumnData,
        row: usize,
        to: &ColumnData,
        other: usize,
        limit: f64,
    ) -> i32 {
        let mut sum = 0i32;
        let from_base = row * self.points;
        let to_base = other * self.points;
        for p in 0..self.points {
            if (sum as f64) > limit {
                break;
            }
            sum += from.rows[from_base + p].abs_diff(to.rows[to_base + p]) as i32;
        }
        sum
    }

    /// Quarter-sum lower bound that rejects most non-matching rows in O(4).
    fn unlike(
        &self,
        from: &ColumnData,
        row: usize,
        to: &ColumnData,
        other: usize,
        limit: f64,
    ) -> bool {
        let mut sum = 0i32;
        let from_base = row * 4;
        let to_base = other * 4;
        for quarter in 0..4 {
            sum += (from.sums[from_base + quarter] - to.sums[to_base + quarter]).abs();
        }
        (sum as f64) > limit
    }

    /// Returns `true` if a row slice is nearly a single uniform color (e.g. a divider line).
    fn flat(&self, from: &ColumnData, row: usize) -> bool {
        let start = row * self.points + 3;
        let end = (row + 1) * self.points;
        for p in start..end {
            if from.rows[p].abs_diff(from.rows[p - 3]) > 6 {
                return false;
            }
        }
        true
    }

    /// Finds vertical offsets where a row slice reappears in `to`.
    /// Returns `None` if it matches in more than [`COMMON_LIMIT`] places.
    fn places(
        &self,
        from: &ColumnData,
        to: &ColumnData,
        row: usize,
        change: i32,
    ) -> Option<Vec<isize>> {
        let moved = (change as f64) >= (self.points as f64) * 2.2;
        let limit =
            ((self.points as f64) * 1.3).max(if moved { (change as f64) * 0.4 } else { 0.0 });
        let min_dist = if moved { 2usize } else { 4usize };
        let start = self.top.max(row.saturating_sub(self.farthest));
        let end = self.bottom.min(row + self.farthest + 1);
        let mut fits = Vec::new();

        for other in start..end {
            if fits.len() > COMMON_LIMIT {
                break;
            }
            if other.abs_diff(row) >= min_dist
                && !self.unlike(from, row, to, other, limit)
                && (self.difference(from, row, to, other, limit) as f64) <= limit
            {
                fits.push(other as isize - row as isize);
            }
        }

        if fits.len() > COMMON_LIMIT {
            None
        } else {
            Some(fits)
        }
    }

    /// Weight of a row slice: flat divider lines count 10x less than textured text.
    fn worth(&self, from: &ColumnData, row: usize, fits: &[isize]) -> f64 {
        let base = if self.flat(from, row) { 0.1 } else { 1.0 };
        base / (fits.len().max(1) as f64)
    }

    /// Scans one column up and down from `cy`. Returns `true` if the column stayed stationary.
    fn look(&mut self, left: usize, bit: u32) -> bool {
        let before = self.extract_column(self.a, left);
        let after = self.extract_column(self.b, left);
        let mut changed: Vec<(usize, i32)> = Vec::new();
        let mut ends = [self.top, self.bottom];

        let left_i = left as isize;
        let wide_i = self.wide as isize;
        let mut covers = [(0isize, 0isize); 2];
        let mut cover_count = 0usize;
        for &arrow in &self.arrows[..self.arrow_count] {
            if left_i <= arrow.0 + CURSOR_MARGIN.right
                && left_i + wide_i > arrow.0 - CURSOR_MARGIN.left
            {
                covers[cover_count] = arrow;
                cover_count += 1;
            }
        }

        let mut stayed = 0.0f64;
        let mut around = 0.0f64;
        let mut went = 0.0f64;
        let pace_i = self.pace as isize;
        let top_i = self.top as isize;
        let bottom_i = self.bottom as isize;
        let change_threshold = (self.points as f64) * 2.2;

        for (side, way) in [(0usize, -1isize), (1usize, 1isize)] {
            let mut quiet = 0.0f64;
            let mut edge: Option<usize> = None;
            let mut row = if side == 1 { self.cy } else { self.cy - pace_i };
            let mut step = 0usize;

            while (row - self.cy).abs() <= self.radius && row >= top_i && row < bottom_i {
                let current_row = row;
                let current_step = step;
                row += way * pace_i;
                step += 1;

                let under_cursor = (0..cover_count).any(|k| {
                    let ay = covers[k].1;
                    current_row >= ay - CURSOR_MARGIN.above
                        && current_row <= ay + CURSOR_MARGIN.below
                });
                if under_cursor {
                    continue;
                }

                let row_u = current_row as usize;
                let change = self.difference(&after, row_u, &before, row_u, f64::INFINITY);
                if (change as f64) >= change_threshold {
                    stayed += quiet;
                    quiet = 0.0;
                    edge = None;
                    changed.push((row_u, change));
                    self.low = self.low.min(row_u);
                    self.high = self.high.max(row_u + self.pace);
                    continue;
                }

                // A few rows are enough to tell that something stayed.
                let fits = if current_step % 2 == 1 {
                    None
                } else {
                    self.places(&after, &before, row_u, change)
                };
                let Some(fits) = fits else {
                    continue;
                };
                edge.get_or_insert(row_u);
                quiet += self.worth(&after, row_u, &fits);
                if quiet < STILL_THRESHOLD {
                    continue;
                }
                let e = edge.unwrap_or(row_u);
                ends[side] = if side == 1 { e } else { e + 1 };
                break;
            }
            around += quiet;
        }

        // Beside the short words of a small list, what's around it shows the most.
        if self.total == 0.0
            && (ends[1] as isize - ends[0] as isize) as f64 >= (self.height as f64) * 0.1
        {
            self.top = ends[0];
            self.bottom = ends[1];
        } else {
            stayed += around;
        }

        let farthest_i = self.farthest as isize;
        for &(row_u, change) in &changed {
            // Direction 1: after -> before (weights into `now`)
            if let Some(fits) = self.places(&after, &before, row_u, change) {
                let weight = self.worth(&after, row_u, &fits);
                went += weight;
                self.total += weight;
                self.now[row_u] += weight;
                for shift in fits {
                    let idx = (shift + farthest_i) as usize;
                    self.votes[idx] += weight;
                    self.columns[idx] |= bit;
                    let was = (row_u as isize + shift) as usize;
                    self.parts[idx] |= 1u32 << ((was / self.band) % 31);
                }
            }
            // Direction -1: before -> after (weights into `then`)
            if let Some(fits) = self.places(&before, &after, row_u, change) {
                let weight = self.worth(&before, row_u, &fits);
                went += weight;
                self.total += weight;
                self.then[row_u] += weight;
                for shift in fits {
                    let idx = (-shift + farthest_i) as usize;
                    self.votes[idx] += weight;
                    self.columns[idx] |= bit;
                    let was = row_u;
                    self.parts[idx] |= 1u32 << ((was / self.band) % 31);
                }
            }
        }

        stayed >= 1.0 && stayed > went
    }

    fn sum_range(&self, weights: &[f64], first: isize, last: isize) -> f64 {
        let start = first.max(0) as usize;
        let end = last.clamp(0, self.height as isize) as usize;
        if start >= end {
            return 0.0;
        }
        weights[start..end].iter().sum()
    }

    fn best(&self, direction: isize) -> BestShift {
        let radius_thresh = (self.radius as f64) * 0.7;
        let first = if (self.low as f64) < (self.cy as f64) - radius_thresh {
            self.top
        } else {
            self.low
        };
        let last = if (self.high as f64) > (self.cy as f64) + radius_thresh {
            self.bottom
        } else {
            self.high
        };

        let mut score = 0.0f64;
        let mut distance = 0isize;
        let mut spread = false;
        let span = last as isize - first as isize;
        let most = (self.farthest as isize).min(((span as f64) * 0.88).floor() as isize);
        let farthest_i = self.farthest as isize;
        let table_len = self.votes.len() as isize;

        let mut shift = 2isize;
        while shift <= most {
            let idx_i = farthest_i + shift * direction;
            let adj_i = idx_i + direction;
            let idx = idx_i as usize;
            let (adj_vote, adj_col, adj_part) = if adj_i >= 0 && adj_i < table_len {
                let a = adj_i as usize;
                (self.votes[a], self.columns[a], self.parts[a])
            } else {
                (0.0, 0, 0)
            };

            let both = self.votes[idx] + adj_vote;
            let col_mask = self.columns[idx] | adj_col;
            let part_mask = self.parts[idx] | adj_part;
            if both > score && col_mask.count_ones() >= 2 && part_mask.count_ones() >= 3 {
                score = both;
                distance = shift * direction;
                spread = part_mask.count_ones() >= 5;
            }
            shift += 1;
        }

        let first_i = first as isize;
        let last_i = last as isize;
        let possible = self.sum_range(&self.now, first_i - distance, last_i - distance)
            + self.sum_range(&self.then, first_i + distance, last_i + distance);

        BestShift {
            score,
            distance,
            spread,
            share: score / possible,
        }
    }

    fn second(&self, distance: isize, votes: &[f64]) -> f64 {
        let mut most = 0.0f64;
        let farthest_i = self.farthest as isize;
        let mut shift = 2 - farthest_i;
        while shift < farthest_i {
            let idx = (farthest_i + shift) as usize;
            if (shift - distance).abs() > 3 && shift.abs() > 1 {
                most = most
                    .max(votes[idx] + votes[idx - 1])
                    .max(votes[idx] + votes[idx + 1]);
            }
            shift += 1;
        }
        most
    }

    fn moved(&self, way: isize) -> bool {
        let forward = self.best(way);
        let back = self.best(-way);

        if let Some(near) = &self.near {
            let idx_i = self.farthest as isize + forward.distance;
            let adj_i = idx_i + way;
            let adj_vote = if adj_i >= 0 && (adj_i as usize) < near.votes.len() {
                near.votes[adj_i as usize]
            } else {
                0.0
            };
            let both = near.votes[idx_i as usize] + adj_vote;
            if both < near.total * 0.01 || both < self.second(forward.distance, &near.votes) {
                return false;
            }
        }

        if forward.score >= 5.0
            && forward.share >= 0.4
            && forward.score * forward.share > back.score * back.share * 3.0
        {
            return true;
        }

        forward.score >= 20.0
            && forward.share >= 0.2
            && forward.spread
            && forward.score > self.second(forward.distance, &self.votes) * 3.0
    }
}

/// JavaScript-compatible `Math.round` (ties toward `+∞`).
#[inline]
fn js_round(v: f64) -> isize {
    (v + 0.5).floor() as isize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise_frame(shift: isize, side: &str, noise: i32) -> OwnedBitmapFrame {
        let width = 240usize;
        let height = 170usize;
        let mut bytes = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let row = y as isize + if side == "all" || x > 165 { shift } else { 0 };
                let s = ((row as f64 * 45.0 + x as f64 * 113.0).sin() * 100_000.0).floor() as i64;
                let c = (30 + (s.unsigned_abs() % 180) as i32 + noise).clamp(0, 255) as u8;
                let offset = (y * width + x) * 4;
                bytes[offset] = c;
                bytes[offset + 1] = c;
                bytes[offset + 2] = c;
                bytes[offset + 3] = 255;
            }
        }
        OwnedBitmapFrame::new(width, height, bytes)
    }

    #[derive(Clone, Copy)]
    struct ListSpec {
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        words: usize,
        shift: isize,
    }

    #[derive(Clone, Copy)]
    struct BoxSpec {
        x: usize,
        w: usize,
        h: usize,
        every: usize,
        fixed: bool,
    }

    #[derive(Clone, Copy)]
    struct SheetSpec {
        shift: isize,
        ink: f64,
        paper: f64,
        left: usize,
        right: usize,
        period: Option<i64>,
        still: usize,
        light: f64,
        list: Option<ListSpec>,
        box_spec: Option<BoxSpec>,
        loaded: i64,
    }

    impl Default for SheetSpec {
        fn default() -> Self {
            Self {
                shift: 0,
                ink: 40.0,
                paper: 255.0,
                left: 60,
                right: 540,
                period: None,
                still: 0,
                light: 1.0,
                list: None,
                box_spec: None,
                loaded: 0,
            }
        }
    }

    fn sheet(spec: SheetSpec) -> OwnedBitmapFrame {
        let width = 600usize;
        let height = 400usize;
        let mut bytes = vec![255u8; width * height * 4];
        let chance = |n: f64| -> f64 {
            let value = n.sin() * 43758.5453;
            value - value.floor()
        };

        for y in 0..height {
            for x in 0..width {
                let inside = spec
                    .list
                    .is_some_and(|l| x >= l.x && x < l.x + l.w && y >= l.y && y < l.y + l.h);
                if let Some(l) = spec.list
                    && inside
                    && x >= l.x + l.words
                {
                    continue;
                }
                let row = y as isize
                    + if inside {
                        7000 + spec.list.unwrap().shift
                    } else if x >= spec.still && spec.list.is_none() {
                        spec.shift
                    } else {
                        0
                    };

                let other = spec.box_spec.is_some_and(|b| {
                    let there = if b.fixed { y as isize } else { row };
                    let rem = there.rem_euclid(b.every as isize) as usize;
                    x >= b.x && x < b.x + b.w && rem < b.h
                });

                let base_line = (row as f64 / 20.0).floor() as i64;
                let line = match spec.period {
                    Some(p) => base_line % p,
                    None => base_line,
                } + if other { spec.loaded } else { 0 };

                let row_mod_20 = row % 20;
                let letter = (0..10).contains(&row_mod_20)
                    && x >= spec.left
                    && x < spec.right
                    && chance(line as f64 * 71.0 + (x / 25) as f64 * 13.0) > 0.2
                    && chance(
                        line as f64 * 311.0 + row_mod_20 as f64 * 37.0 + (x >> 1) as f64 * 7.0,
                    ) > 0.5;

                let at = (y * width + x) * 4;
                let color = js_round((if letter { spec.ink } else { spec.paper }) * spec.light)
                    .clamp(0, 255) as u8;
                bytes[at] = color;
                bytes[at + 1] = color;
                bytes[at + 2] = color;
            }
        }

        OwnedBitmapFrame::new(width, height, bytes)
    }

    fn pointed(mut picture: OwnedBitmapFrame, at: NormalizedPoint) -> OwnedBitmapFrame {
        let left = js_round((at.x * 599.0) / 1000.0) as usize;
        let top = js_round((at.y * 399.0) / 1000.0) as usize;
        for row in 0..16usize {
            for i in 0..=row.min(10) {
                let offset = ((top + row) * 600 + left + i) * 4;
                let c = (i * 20) as u8;
                picture.bytes[offset] = c;
                picture.bytes[offset + 1] = c;
                picture.bytes[offset + 2] = c;
            }
        }
        picture
    }

    #[test]
    fn verify_vertical_movement_around_wheel_target() {
        let a = noise_frame(0, "all", 0);
        let at = ScrollTarget::new(200.0, 550.0, 600.0);

        assert!(scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(37, "all", 4).as_frame()),
            &at
        ));
        assert!(scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(-13, "all", 0).as_frame()),
            &ScrollTarget::new(200.0, 550.0, -130.0)
        ));
        assert!(!scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(-13, "all", 0).as_frame()),
            &at
        ));
        assert!(!scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(31, "right", 0).as_frame()),
            &at
        ));
        assert!(scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(31, "right", 0).as_frame()),
            &ScrollTarget::new(875.0, 550.0, 600.0)
        ));
        assert!(!scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(0, "all", 5).as_frame()),
            &at
        ));

        let mismatched = BitmapFrame::new(180, a.height, &a.bytes);
        assert!(!scroll_moved(Some(&a.as_frame()), Some(&mismatched), &at));
        assert!(!scroll_moved(
            Some(&a.as_frame()),
            Some(&noise_frame(18, "all", 0).as_frame()),
            &ScrollTarget::new(-100.0, 550.0, 600.0)
        ));
    }

    #[test]
    fn scroll_noticed_on_pale_text_dark_pages_and_empty_space() {
        let at = ScrollTarget::new(500.0, 500.0, 300.0);
        let cases = [
            ("black on white", SheetSpec::default(), at),
            (
                "pale gray on white",
                SheetSpec {
                    ink: 225.0,
                    ..SheetSpec::default()
                },
                at,
            ),
            (
                "dark gray on black",
                SheetSpec {
                    ink: 58.0,
                    paper: 30.0,
                    ..SheetSpec::default()
                },
                at,
            ),
            (
                "empty space beside the text",
                SheetSpec {
                    left: 330,
                    ..SheetSpec::default()
                },
                ScrollTarget::new(200.0, 500.0, 300.0),
            ),
        ];

        for (name, look, where_at) in cases {
            let before = sheet(look);
            let rev = ScrollTarget::new(where_at.x, where_at.y, -300.0);
            for shift in [33, 90, 230] {
                let after = sheet(SheetSpec { shift, ..look });
                assert!(
                    scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &where_at
                    ),
                    "{name} {shift}"
                );
                assert!(
                    !scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &rev
                    ),
                    "{name} {shift}, the other way"
                );
                assert!(
                    scroll_moved_deterministic(
                        Some(&after.as_frame()),
                        Some(&before.as_frame()),
                        &rev
                    ),
                    "{name} {shift}, back up"
                );
            }
        }
    }

    fn compare_deterministic(
        before: Option<&BitmapFrame<'_>>,
        after: Option<&BitmapFrame<'_>>,
        target: &ScrollTarget,
    ) -> ScrollOutcome {
        compare_with_clock(before, after, target, DEFAULT_PATIENCE_MS, || 0.0)
    }

    fn scroll_moved_deterministic(
        before: Option<&BitmapFrame<'_>>,
        after: Option<&BitmapFrame<'_>>,
        target: &ScrollTarget,
    ) -> bool {
        compare_deterministic(before, after, target).is_moved()
    }

    #[test]
    fn long_scroll_noticed_with_changing_pictures_and_ads() {
        let cases = [
            (
                "most of the page",
                BoxSpec {
                    x: 0,
                    w: 600,
                    h: 200,
                    every: 300,
                    fixed: false,
                },
            ),
            (
                "around the pointer",
                BoxSpec {
                    x: 200,
                    w: 200,
                    h: 340,
                    every: 400,
                    fixed: false,
                },
            ),
        ];

        let at = ScrollTarget::new(500.0, 500.0, 300.0);
        let up = ScrollTarget::new(500.0, 500.0, -300.0);
        for (name, box_spec) in cases {
            for shift in [150, 230] {
                let before = sheet(SheetSpec {
                    left: 0,
                    right: 600,
                    shift: 0,
                    loaded: 0,
                    box_spec: Some(box_spec),
                    ..SheetSpec::default()
                });
                let after = sheet(SheetSpec {
                    left: 0,
                    right: 600,
                    shift,
                    loaded: 9000,
                    box_spec: Some(box_spec),
                    ..SheetSpec::default()
                });
                let other = sheet(SheetSpec {
                    left: 0,
                    right: 600,
                    shift: shift + 5000,
                    loaded: 9000,
                    box_spec: Some(box_spec),
                    ..SheetSpec::default()
                });

                assert!(
                    scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &at
                    ),
                    "{name} {shift}"
                );
                assert!(
                    !scroll_moved_deterministic(
                        Some(&after.as_frame()),
                        Some(&before.as_frame()),
                        &at
                    ),
                    "{name} {shift}"
                );
                assert!(
                    !scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &up
                    ),
                    "{name} {shift}"
                );
                assert!(
                    scroll_moved_deterministic(
                        Some(&after.as_frame()),
                        Some(&before.as_frame()),
                        &up
                    ),
                    "{name} {shift}"
                );
                assert!(
                    !scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&other.as_frame()),
                        &at
                    ),
                    "{name} {shift} other"
                );
            }
        }
    }

    #[test]
    fn scroll_check_gives_up_in_time_for_patience_budget() {
        let box_spec = BoxSpec {
            x: 200,
            w: 200,
            h: 340,
            every: 400,
            fixed: false,
        };
        let page = |shift: isize, loaded: i64| {
            sheet(SheetSpec {
                left: 0,
                right: 600,
                shift,
                loaded,
                box_spec: Some(box_spec),
                ..SheetSpec::default()
            })
        };
        let a = page(0, 0);
        let b = page(150, 9000);
        let at = ScrollTarget::new(500.0, 500.0, 300.0);

        assert_eq!(
            compare_with_clock(
                Some(&a.as_frame()),
                Some(&b.as_frame()),
                &at,
                DEFAULT_PATIENCE_MS,
                || 0.0
            ),
            ScrollOutcome::Moved
        );

        let mut clock = 0.0;
        assert_eq!(
            compare_with_clock(
                Some(&a.as_frame()),
                Some(&b.as_frame()),
                &at,
                DEFAULT_PATIENCE_MS,
                || {
                    clock += 300.0;
                    clock
                }
            ),
            ScrollOutcome::Inconclusive
        );

        let rows = |shift: isize, loaded: i64| {
            sheet(SheetSpec {
                left: 0,
                right: 600,
                shift,
                loaded,
                box_spec: Some(box_spec),
                period: Some(7),
                ..SheetSpec::default()
            })
        };
        let ra = rows(0, 0);
        let rb = rows(20, 9000);
        clock = 0.0;
        assert_eq!(
            compare_with_clock(
                Some(&ra.as_frame()),
                Some(&rb.as_frame()),
                &at,
                DEFAULT_PATIENCE_MS,
                || {
                    clock += 300.0;
                    clock
                }
            ),
            ScrollOutcome::Inconclusive
        );
        assert_eq!(
            compare_with_clock(
                Some(&ra.as_frame()),
                Some(&rb.as_frame()),
                &at,
                DEFAULT_PATIENCE_MS,
                || 0.0
            ),
            ScrollOutcome::Inconclusive
        );
    }

    #[test]
    fn page_scrolling_beside_video_is_not_scroll_of_video() {
        let box_spec = BoxSpec {
            x: 200,
            w: 200,
            h: 400,
            every: 400,
            fixed: true,
        };
        let page = |shift: isize, loaded: i64| {
            sheet(SheetSpec {
                left: 0,
                right: 600,
                shift,
                loaded,
                box_spec: Some(box_spec),
                ..SheetSpec::default()
            })
        };
        let a = page(0, 0);
        for shift in [33, 90, 150] {
            let b = page(shift, 9000);
            for dy in [300.0, -300.0] {
                assert!(!scroll_moved_deterministic(
                    Some(&a.as_frame()),
                    Some(&b.as_frame()),
                    &ScrollTarget::new(500.0, 500.0, dy)
                ));
            }
        }
        assert!(scroll_moved_deterministic(
            Some(&a.as_frame()),
            Some(&page(90, 9000).as_frame()),
            &ScrollTarget::new(850.0, 500.0, 300.0)
        ));
    }

    #[test]
    fn scroll_noticed_in_small_list_with_surrounding_text() {
        let page = |list: Option<ListSpec>| {
            sheet(SheetSpec {
                left: 0,
                right: 600,
                list,
                ..SheetSpec::default()
            })
        };
        for words in [240usize, 90usize] {
            let base = ListSpec {
                x: 200,
                y: 140,
                w: 240,
                h: 120,
                words,
                shift: 0,
            };
            let before = page(Some(base));
            for shift in [24, 50, 70] {
                let after = page(Some(ListSpec { shift, ..base }));
                for x in [400.0, 600.0] {
                    let down = ScrollTarget::new(x, 500.0, 60.0);
                    let up = ScrollTarget::new(x, 500.0, -60.0);
                    assert!(scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &down
                    ));
                    assert!(!scroll_moved_deterministic(
                        Some(&after.as_frame()),
                        Some(&before.as_frame()),
                        &down
                    ));
                    assert!(!scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &up
                    ));
                    assert!(scroll_moved_deterministic(
                        Some(&after.as_frame()),
                        Some(&before.as_frame()),
                        &up
                    ));
                }
                for (x, y) in [
                    (500.0, 200.0),
                    (500.0, 800.0),
                    (150.0, 500.0),
                    (900.0, 500.0),
                ] {
                    assert!(!scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &ScrollTarget::new(x, y, 60.0)
                    ));
                }
            }
            for after in [
                page(Some(ListSpec {
                    shift: 5000,
                    ..base
                })),
                page(None),
            ] {
                for dy in [60.0, -60.0] {
                    assert!(!scroll_moved_deterministic(
                        Some(&before.as_frame()),
                        Some(&after.as_frame()),
                        &ScrollTarget::new(400.0, 500.0, dy)
                    ));
                }
            }
        }
    }

    #[test]
    fn mouse_pointer_in_picture_does_not_hide_scroll() {
        let at = ScrollTarget::new(200.0, 500.0, 90.0);
        let pt = NormalizedPoint::new(200.0, 500.0);
        let page = |shift: isize| {
            sheet(SheetSpec {
                left: 330,
                shift,
                ..SheetSpec::default()
            })
        };

        for draw_pointer in [false, true] {
            let before = if draw_pointer {
                pointed(page(0), pt)
            } else {
                page(0)
            };
            let after = if draw_pointer {
                pointed(page(60), pt)
            } else {
                page(60)
            };
            assert!(scroll_moved_deterministic(
                Some(&before.as_frame()),
                Some(&after.as_frame()),
                &at
            ));
            assert!(!scroll_moved_deterministic(
                Some(&after.as_frame()),
                Some(&before.as_frame()),
                &at
            ));
            assert!(!scroll_moved_deterministic(
                Some(&before.as_frame()),
                Some(&before.as_frame()),
                &at
            ));
        }
    }

    #[test]
    fn scroll_noticed_with_person_mouse_resting_nearby() {
        let base = ListSpec {
            x: 200,
            y: 140,
            w: 240,
            h: 120,
            words: 90,
            shift: 0,
        };
        let mice = [
            NormalizedPoint::new(520.0, 500.0),
            NormalizedPoint::new(540.0, 460.0),
            NormalizedPoint::new(480.0, 540.0),
        ];

        for mouse in mice {
            let at = ScrollTarget::new(620.0, 500.0, 60.0).with_mouse(mouse);
            let page = |shift: isize| {
                pointed(
                    sheet(SheetSpec {
                        left: 0,
                        right: 600,
                        list: Some(ListSpec { shift, ..base }),
                        ..SheetSpec::default()
                    }),
                    mouse,
                )
            };
            for shift in [24, 50] {
                let before = page(0);
                let after = page(shift);
                assert!(scroll_moved_deterministic(
                    Some(&before.as_frame()),
                    Some(&after.as_frame()),
                    &at
                ));
                assert!(!scroll_moved_deterministic(
                    Some(&after.as_frame()),
                    Some(&before.as_frame()),
                    &at
                ));
                assert!(!scroll_moved_deterministic(
                    Some(&before.as_frame()),
                    Some(&before.as_frame()),
                    &at
                ));
            }
        }
    }

    #[test]
    fn non_scroll_changes_under_pointer_never_confirmed() {
        let both = |a: &OwnedBitmapFrame, b: &OwnedBitmapFrame, x: f64, y: f64, why: &str| {
            for dy in [300.0, -300.0] {
                assert!(
                    !scroll_moved_deterministic(
                        Some(&a.as_frame()),
                        Some(&b.as_frame()),
                        &ScrollTarget::new(x, y, dy)
                    ),
                    "{why}"
                );
            }
        };

        let page = sheet(SheetSpec::default());
        both(
            &page,
            &sheet(SheetSpec::default()),
            500.0,
            500.0,
            "nothing changed",
        );
        both(
            &page,
            &sheet(SheetSpec {
                light: 0.88,
                ..SheetSpec::default()
            }),
            500.0,
            500.0,
            "the screen got darker",
        );
        both(
            &page,
            &sheet(SheetSpec {
                ink: 225.0,
                ..SheetSpec::default()
            }),
            500.0,
            500.0,
            "the text got paler",
        );
        both(
            &page,
            &sheet(SheetSpec {
                shift: 5000,
                ..SheetSpec::default()
            }),
            500.0,
            500.0,
            "another page opened",
        );

        for ink in [40.0, 225.0] {
            let parts = SheetSpec {
                left: 0,
                right: 600,
                still: 300,
                ink,
                ..SheetSpec::default()
            };
            let before = sheet(parts);
            for shift in [40, 90, 230] {
                let after = sheet(SheetSpec { shift, ..parts });
                for x in [100.0, 250.0, 420.0] {
                    for y in [480.0, 500.0, 512.0] {
                        both(&before, &after, x, y, "another pane moved");
                    }
                }
            }
            assert!(scroll_moved_deterministic(
                Some(&before.as_frame()),
                Some(&sheet(SheetSpec { shift: 90, ..parts }).as_frame()),
                &ScrollTarget::new(800.0, 500.0, 300.0)
            ));
        }

        let periodic_a = sheet(SheetSpec {
            period: Some(1),
            ..SheetSpec::default()
        });
        let periodic_b = sheet(SheetSpec {
            period: Some(1),
            shift: 10,
            ..SheetSpec::default()
        });
        both(&periodic_a, &periodic_b, 500.0, 500.0, "a periodic pattern");
    }

    #[test]
    fn scroll_check_knows_when_it_cannot_tell() {
        let page = SheetSpec {
            left: 0,
            right: 600,
            ..SheetSpec::default()
        };
        let list = ListSpec {
            x: 200,
            y: 140,
            w: 240,
            h: 120,
            words: 240,
            shift: 0,
        };
        let at = ScrollTarget::new(500.0, 500.0, 300.0);
        let before = sheet(page);

        assert_eq!(
            compare_deterministic(
                Some(&before.as_frame()),
                Some(
                    &sheet(SheetSpec {
                        shift: 5000,
                        ..page
                    })
                    .as_frame()
                ),
                &at
            ),
            ScrollOutcome::Inconclusive
        );
        assert_eq!(
            compare_deterministic(
                Some(&before.as_frame()),
                Some(&sheet(SheetSpec { shift: 90, ..page }).as_frame()),
                &at
            ),
            ScrollOutcome::Moved
        );
        assert_eq!(
            compare_deterministic(Some(&before.as_frame()), Some(&sheet(page).as_frame()), &at),
            ScrollOutcome::NotMoved
        );
        assert_eq!(
            compare_deterministic(
                Some(&before.as_frame()),
                Some(&sheet(SheetSpec { shift: 90, ..page }).as_frame()),
                &ScrollTarget::new(500.0, 500.0, -300.0)
            ),
            ScrollOutcome::NotMoved
        );
        assert_eq!(
            compare_deterministic(
                Some(
                    &sheet(SheetSpec {
                        list: Some(list),
                        ..page
                    })
                    .as_frame()
                ),
                Some(
                    &sheet(SheetSpec {
                        list: Some(ListSpec {
                            shift: 5000,
                            ..list
                        }),
                        ..page
                    })
                    .as_frame()
                ),
                &ScrollTarget::new(500.0, 850.0, 300.0)
            ),
            ScrollOutcome::NotMoved
        );
    }

    #[test]
    fn scroll_check_wrapper_and_invalid_inputs() {
        let mut checker = scroll_check(|tag: &str| match tag {
            "empty" => None,
            "a" => Some(noise_frame(0, "all", 0)),
            "b" => Some(noise_frame(37, "all", 0)),
            _ => None,
        });
        let at = ScrollTarget::new(200.0, 550.0, 600.0);
        assert_eq!(checker("a", "b", &at), ScrollOutcome::Moved);
        assert_eq!(checker("empty", "b", &at), ScrollOutcome::NotMoved);
        assert_eq!(checker("a", "empty", &at), ScrollOutcome::NotMoved);

        let tiny = OwnedBitmapFrame::new(16, 16, vec![0u8; 16 * 16 * 4]);
        assert_eq!(
            compare(Some(&tiny.as_frame()), Some(&tiny.as_frame()), &at),
            ScrollOutcome::NotMoved
        );
        assert_eq!(compare(None, None, &at), ScrollOutcome::NotMoved);
        let a = noise_frame(0, "all", 0);
        assert_eq!(
            compare(
                Some(&a.as_frame()),
                Some(&a.as_frame()),
                &ScrollTarget::new(200.0, 550.0, 0.0)
            ),
            ScrollOutcome::NotMoved
        );
        assert_eq!(
            compare(
                Some(&a.as_frame()),
                Some(&a.as_frame()),
                &ScrollTarget::new(f64::NAN, 550.0, 600.0)
            ),
            ScrollOutcome::NotMoved
        );
        assert_eq!(ScrollOutcome::Moved.to_option_bool(), Some(true));
        assert_eq!(ScrollOutcome::NotMoved.to_option_bool(), Some(false));
        assert_eq!(ScrollOutcome::Inconclusive.to_option_bool(), None);
        assert_eq!(ScrollOutcome::from(None), ScrollOutcome::Inconclusive);
    }
}
