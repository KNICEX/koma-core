//! Original-pixel evidence in cut coordinates. Only visible samples vote for
//! a line, but moving a separator requires clearance across its entire span.
use crate::evidence::bands::{Support, MAX_GUTTER_INK, MIN_RULE_INK};
use ndarray::{Array2, ArrayView2, ShapeBuilder};

pub struct Sampling {
    pub origin: (usize, usize),
    pub scale: (f64, f64),
    pub start: usize,
    pub offset: f64,
    pub slope: f64,
    pub radius: f64,
    pub min_width: usize,
    pub margin: Option<u8>,
    pub tolerance: u8,
}

struct Column {
    baseline: f64,
    row: usize,
    visible: bool,
}

pub struct Strip {
    config: Sampling,
    cols: Vec<Column>,
    pixels: Array2<u8>,
    pad: usize,
}

pub struct Gaps {
    pub distances: Vec<f64>,
    choices: Vec<Option<(usize, [f32; 2])>>,
    count: usize,
}

impl Gaps {
    pub fn points(
        &self,
        order: impl DoubleEndedIterator<Item = usize>,
    ) -> Result<Vec<[f32; 2]>, &'static str> {
        // Farthest first so each column retains its nearest visible midpoint.
        let mut points = vec![[f32::NAN; 2]; self.count];
        for i in order.rev() {
            if let Some(&(slot, point)) = self.choices.get(i).ok_or("invalid gap index")?.as_ref() {
                points[slot] = point;
            }
        }
        if points.iter().any(|p| p[0].is_nan()) {
            return Err("missing gap index");
        }
        Ok(points)
    }
}

pub struct Fit {
    pub offset: f64,
    pub slope: f64,
    pub ink: Array2<bool>,
    pub samples: Vec<usize>,
    pub origin: usize,
    pub blocked: bool,
}

fn foreground(v: u8, tone: u8, tolerance: u8) -> bool {
    v.abs_diff(tone) > tolerance
}

pub(crate) fn median(values: &mut [i32]) -> f64 {
    let mid = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (before, pivot, _) = values.select_nth_unstable(mid);
    let high = f64::from(*pivot);
    if even {
        (high + f64::from(*before.iter().max().unwrap())) * 0.5
    } else {
        high
    }
}

impl Sampling {
    pub fn sample(
        self,
        src: ArrayView2<u8>,
        visible: ArrayView2<bool>,
    ) -> Result<Option<Strip>, &'static str> {
        let (sx, sy) = self.scale;
        let (x, y) = self.origin;
        if ![sx, sy, self.radius]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
            || visible.is_empty()
            || !self.slope.is_finite()
            || !self.offset.is_finite()
        {
            return Err("invalid sampling geometry");
        }
        let pad = (2. * self.radius).round_ties_even() as usize;
        if pad == 0 || pad >= src.nrows().div_ceil(2) || src.is_empty() {
            return Ok(None);
        }
        let mut cols = Vec::with_capacity(src.ncols());
        for i in 0..src.ncols() {
            let local = (self.start as f64 + i as f64) / sx - x as f64;
            let baseline = (y as f64 + self.offset + self.slope * local) * sy;
            if !(pad as f64..(src.nrows() - pad) as f64).contains(&baseline) {
                return Ok(None);
            }
            let u = local
                .round_ties_even()
                .clamp(0., (visible.ncols() - 1) as f64) as usize;
            let v = (self.offset + self.slope * u as f64).round_ties_even();
            if !(0.0..visible.nrows() as f64).contains(&v) {
                return Ok(None);
            }
            cols.push(Column {
                baseline,
                row: baseline.floor() as usize,
                visible: visible[[v as usize, u]],
            });
        }
        let pixels = Array2::from_shape_fn((2 * pad + 1, cols.len()).f(), |(r, c)| {
            src[[cols[c].row - pad + r, c]]
        });
        Ok(Some(Strip {
            config: self,
            cols,
            pixels,
            pad,
        }))
    }
}

impl Strip {
    fn ink(&self, row: usize, col: usize, tone: u8) -> bool {
        foreground(self.pixels[[row, col]], tone, self.config.tolerance)
    }

    pub fn has_frame(&self, step: usize, tolerance: u8) -> bool {
        let indices: Vec<_> = (0..self.cols.len())
            .filter(|&i| self.cols[i].visible)
            .collect();
        let n = indices.len();
        if n == 0 {
            return false;
        }
        let mut center: Vec<_> = indices
            .iter()
            .map(|&i| i32::from(self.pixels[[self.pad, i]]))
            .collect();
        let level = median(&mut center);
        let required = n as f64 * MIN_RULE_INK;
        if center
            .iter()
            .filter(|&&v| (f64::from(v) - level).abs() <= f64::from(tolerance))
            .count() as f64
            >= required
        {
            return true;
        }
        let radius = self.pad / 2;
        if step > self.pad - radius {
            return false;
        }
        // Both sides of the contrast must be sampled at one fixed offset.
        for row in self.pad - radius..=self.pad + radius {
            let mut count = [0; 2];
            let mut first = [n; 2];
            let mut last = [0; 2];
            for (j, &i) in indices.iter().enumerate() {
                let a = self.pixels[[row + step, i]];
                let b = self.pixels[[row - step, i]];
                if a.abs_diff(b) > tolerance {
                    let k = usize::from(a > b);
                    count[k] += 1;
                    first[k] = first[k].min(j);
                    last[k] = j;
                }
            }
            if (0..2).any(|k| 2 * count[k] > n && (last[k] + 1 - first[k]) as f64 >= required) {
                return true;
            }
        }
        false
    }

    pub fn alignment(&self, thin: bool, tolerance: f64) -> f64 {
        let n = self.cols.iter().filter(|c| c.visible).count();
        if n == 0 {
            return 0.;
        }
        let mut best = 0.0_f64;
        for tone in [255, 0] {
            let wide = !thin && self.config.margin != Some(tone);
            let mut offsets = Vec::new();
            let mut support = Support::default();
            for (i, _) in self.cols.iter().enumerate().filter(|(_, c)| c.visible) {
                let above = (0..=self.pad)
                    .find(|&d| self.ink(self.pad - d, i, tone))
                    .unwrap_or(0);
                let below = (0..=self.pad)
                    .find(|&d| self.ink(self.pad + d, i, tone))
                    .unwrap_or(0);
                let inside =
                    above > 0 && below > 0 && (!wide || above + below > self.config.min_width);
                if inside {
                    offsets.push(below as i32 - above as i32);
                }
                support.add(if inside { 1. } else { 0. });
            }
            if (offsets.len() as f64) < MIN_RULE_INK * n as f64 || !support.continuous() {
                continue;
            }
            let middle = median(&mut offsets);
            let hits = offsets
                .iter()
                .filter(|&&d| (f64::from(d) - middle).abs() <= 2. * tolerance)
                .count();
            best = best.max(hits as f64 / n as f64);
        }
        if best >= MIN_RULE_INK {
            best
        } else {
            0.
        }
    }

    /// Keep the full column-major order, including hidden candidates. Visibility
    /// affects voting, not the order of equally distant gaps in a column.
    pub fn gaps(&self, tone: u8, recover: bool) -> Option<Gaps> {
        let cfg = &self.config;
        let width = if !recover && cfg.margin == Some(tone) {
            1
        } else {
            cfg.min_width
        };
        let mut visible = 0;
        let mut hits = 0;
        let mut count = 0;
        let mut choices = Vec::new();
        let mut distances = Vec::new();
        for (i, col) in self.cols.iter().enumerate() {
            if col.visible {
                visible += 1;
                hits += usize::from(self.ink(self.pad, i, tone));
            }
            let start = choices.len();
            let mut last = None;
            for (j, &v) in self.pixels.column(i).iter().enumerate() {
                if !foreground(v, tone, cfg.tolerance) {
                    continue;
                }
                if let Some(k) = last {
                    let mid = (j + k) as f64 * 0.5 - self.pad as f64;
                    if j - k > width && mid.abs() <= cfg.radius {
                        distances.push(mid.abs());
                        let point = [(cfg.start + i) as f32, (col.row as f64 + mid) as f32];
                        choices.push(col.visible.then_some((count, point)));
                    }
                }
                last = Some(j);
            }
            count += usize::from(choices.len() > start && col.visible);
        }
        let fraction = if recover { 0.5 } else { MIN_RULE_INK };
        if count < 2
            || (count as f64) < fraction * self.cols.len() as f64
            || (recover && hits as f64 <= MAX_GUTTER_INK * visible as f64)
        {
            return None;
        }
        Some(Gaps {
            count,
            choices,
            distances,
        })
    }

    pub fn calibrate(
        &self,
        tone: u8,
        points: ArrayView2<f32>,
        solution: [f32; 4],
        recover: bool,
        tolerance: f64,
    ) -> Option<Fit> {
        let [dx, dy, x0, y0] = solution;
        if dx == 0. || points.ncols() != 2 {
            return None;
        }
        let slope = f64::from(dy / dx);
        let fitted = |x: f64| f64::from(y0) + (x - f64::from(x0)) * slope;
        let cfg = &self.config;
        let limit = if recover { self.pad as f64 } else { cfg.radius };
        let mut samples = Vec::with_capacity(self.cols.len());
        let mut blocked = false;
        let mut drift = (f64::INFINITY, f64::NEG_INFINITY);
        let mut max_shift = 0.0_f64;
        for (i, c) in self.cols.iter().enumerate() {
            let y = fitted((cfg.start + i) as f64);
            let shift = y - c.baseline;
            let r = y.round_ties_even() - c.row as f64 + self.pad as f64;
            if shift.abs() > limit || !(0.0..self.pixels.nrows() as f64).contains(&r) {
                return None;
            }
            drift = (drift.0.min(shift), drift.1.max(shift));
            max_shift = max_shift.max(shift.abs());
            samples.push(r as usize);
            blocked |= self.ink(r as usize, i, tone);
        }
        if recover {
            let n = self.cols.len();
            if (fitted((cfg.start + n - 1) as f64) - fitted(cfg.start as f64)).abs() <= cfg.radius
                || drift.1 - drift.0 <= cfg.radius
            {
                return None;
            }
            let aligned = points
                .rows()
                .into_iter()
                .filter(|p| (fitted(f64::from(p[0])) - f64::from(p[1])).abs() <= tolerance)
                .count();
            if 2 * aligned <= n
                || (!blocked
                    && ((aligned as f64) < MIN_RULE_INK * n as f64 || max_shift > cfg.radius))
            {
                return None;
            }
        }
        let (sx, sy) = cfg.scale;
        Some(Fit {
            offset: fitted(cfg.origin.0 as f64 * sx) / sy - cfg.origin.1 as f64,
            slope: slope * sx / sy,
            ink: self.pixels.mapv(|v| foreground(v, tone, cfg.tolerance)),
            samples,
            origin: self.cols[0].row - self.pad,
            blocked,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn sample(pixels: &Array2<u8>) -> Strip {
        let mut visible = Array2::from_elem(pixels.dim(), true);
        visible[[8, 3]] = false;
        Sampling {
            origin: (0, 0),
            scale: (1., 1.),
            start: 0,
            offset: 8.,
            slope: 0.,
            radius: 4.,
            min_width: 1,
            margin: Some(255),
            tolerance: 45,
        }
        .sample(pixels.view(), visible.view())
        .unwrap()
        .unwrap()
    }

    #[test]
    fn equal_distance_gaps_follow_supplied_order_without_hidden_votes() {
        let mut pixels = Array2::zeros((17, 8));
        pixels.row_mut(6).fill(255);
        pixels.row_mut(10).fill(255);
        let gaps = sample(&pixels).gaps(255, false).unwrap();
        assert_eq!(gaps.distances, vec![2.; 16]);
        let upper = gaps.points(0..16).unwrap();
        let lower = gaps.points((0..16).rev()).unwrap();
        assert_eq!(upper.len(), 7);
        assert_eq!(upper[3], [4., 6.]);
        assert_eq!(lower[3], [4., 10.]);
        assert!(gaps.points(0..1).is_err());
    }

    #[test]
    fn hidden_ink_still_blocks_moving_the_separator() {
        let mut pixels = Array2::zeros((17, 8));
        pixels.row_mut(8).fill(255);
        for blocked in [false, true] {
            pixels[[8, 3]] = if blocked { 0 } else { 255 };
            let fit = sample(&pixels)
                .calibrate(
                    255,
                    array![[0., 8.], [7., 8.]].view(),
                    [1., 0., 0., 8.],
                    false,
                    1.,
                )
                .unwrap();
            assert_eq!(fit.blocked, blocked);
        }
    }
}
