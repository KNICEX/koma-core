//! Gutter and frame proposals in oriented coordinates. All intervals are half-open.
use ndarray::{ArrayView2, Zip};

pub const MIN_FRAME_SUPPORT: f64 = 0.75;
pub const MIN_RULE_INK: f64 = 0.75;
pub const MIN_BACKGROUND_FRACTION: f64 = 0.75;
pub const MAX_GUTTER_INK: f64 = 0.03;
pub const MIN_GUTTER_SUPPORT: f64 = 0.5;
pub const WEAK_EDGE: f32 = 0.25;
const MAX_FRAME_GAP_FRACTION: f64 = 0.14;

pub type Span = (usize, usize);
pub type Passage = (usize, u8);
pub type Tilt = (f64, f64, f64);
pub type Reservation = (isize, isize);

pub(crate) fn spans(n: usize, mut test: impl FnMut(usize) -> bool) -> impl Iterator<Item = Span> {
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < n && !test(i) {
            i += 1;
        }
        let start = i;
        while i < n && test(i) {
            i += 1;
        }
        (start < i).then_some((start, i))
    })
}

pub struct Band {
    pub density: Vec<f64>,
    pub sparse: Vec<bool>,
    pub tone: u8,
}

impl Band {
    pub fn new(density: Vec<f64>, tone: u8, margin: Option<u8>, width: usize) -> Self {
        let mut sparse: Vec<_> = density.iter().map(|&d| d < MAX_GUTTER_INK).collect();
        if margin != Some(tone) {
            // A single stroke can look like a gutter of the opposite color.
            for (lo, hi) in spans(density.len(), |i| {
                density[i] <= 1. - MIN_BACKGROUND_FRACTION
            }) {
                if hi - lo < width {
                    sparse[lo..hi].fill(false);
                }
            }
        }
        Self {
            density,
            sparse,
            tone,
        }
    }

    /// A usable passage must be bounded by two dense rules.
    pub fn passage(&self, lo: usize, hi: usize) -> impl Iterator<Item = usize> + Clone + '_ {
        let mut rules = (lo..hi).filter(|&i| self.density[i] >= MIN_RULE_INK);
        let first = rules.next().map_or(hi, |i| i + 1);
        let last = rules.next_back().unwrap_or(first);
        (first..last).filter(|&i| self.sparse[i])
    }

    pub fn clear_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.passage(0, self.density.len())
            .filter(|&i| self.clear(i))
    }

    fn clear(&self, row: usize) -> bool {
        self.sparse[row] && self.density[row] == 0.
    }
}

pub struct Bands(pub [Band; 2]);

impl Bands {
    pub fn new(dark: Vec<f64>, light: Vec<f64>, margin: Option<u8>, width: usize) -> Self {
        Self([
            Band::new(dark, 255, margin, width),
            Band::new(light, 0, margin, width),
        ])
    }

    pub fn blanks(&self, profile: &[f64], depth: usize, rim: usize) -> Vec<(usize, u8, f64)> {
        let mut result = Vec::new();
        let n = profile.len();
        for b in &self.0 {
            for (lo, hi) in spans(n, |i| b.clear(i)) {
                if lo.min(n - hi) < depth {
                    continue;
                }
                let support = profile[lo.saturating_sub(rim)..hi.saturating_add(rim).min(n)]
                    .iter()
                    .copied()
                    .fold(0., f64::max);
                if support >= MIN_GUTTER_SUPPORT {
                    result.push(((lo + hi) / 2, b.tone, support));
                }
            }
        }
        result
    }

    /// Reserve potential text channels even when the frame later fails a depth or gap test.
    pub fn axial(&self, grid: &Grid, profile: &[f64], depth: usize, pad: usize) -> Frames {
        let n = profile.len();
        let mut frames = Frames::default();
        let mut runs = spans(n, |i| profile[i] >= MIN_FRAME_SUPPORT).peekable();
        while let Some(first) = runs.next() {
            let mut group = vec![first];
            let mut end = first.1;
            while let Some(&(lo, hi)) = runs.peek() {
                if lo - end > pad.saturating_mul(2)
                    || !self.0.iter().any(|b| {
                        b.density[end..lo]
                            .iter()
                            .all(|&d| d <= 1. - MIN_BACKGROUND_FRACTION)
                    })
                {
                    break;
                }
                group.push((lo, hi));
                end = hi;
                runs.next();
            }
            let start = first.0.saturating_sub(pad);
            let stop = end.saturating_add(pad).min(n);
            let mut gutter = false;
            for b in &self.0 {
                let mut rows = b.passage(start, stop).peekable();
                if rows.peek().is_none() {
                    continue;
                }
                gutter = true;
                if rows.clone().any(|i| b.clear(i)) {
                    continue;
                }
                for i in rows {
                    if profile[i] >= MIN_FRAME_SUPPORT
                        && i.min(n - i) >= depth
                        && grid.row(i).continuous()
                    {
                        frames.lines.push((i, Some(b.tone), false));
                    }
                }
            }
            if gutter {
                frames.gutters.push((start, stop));
                continue;
            }
            for (lo, hi) in group {
                if lo == 0 || hi == n {
                    continue;
                }
                let i = (lo + hi) / 2;
                if pad > 0 {
                    let window =
                        i.saturating_sub(pad)..i.saturating_add(pad).saturating_add(1).min(n);
                    for b in &self.0 {
                        if b.sparse[window.clone()].contains(&true)
                            && !b.density[window.clone()].contains(&0.)
                        {
                            frames.probes.push((i, b.tone));
                        }
                    }
                }
                if i.min(n - i) >= depth {
                    frames.lines.push((i, None, !grid.row(i).continuous()));
                }
            }
        }
        if pad > 0 {
            // A pair of arms can support routing without a complete raw frame.
            for (lo, hi) in spans(n, |i| profile[i] >= MIN_GUTTER_SUPPORT) {
                let peak = (lo..hi)
                    .reduce(|a, b| if profile[b] > profile[a] { b } else { a })
                    .unwrap();
                if peak.min(n - peak) >= depth
                    && profile[peak] < MIN_FRAME_SUPPORT
                    && !frames.gutters.iter().any(|&(a, b)| a <= peak && peak < b)
                {
                    frames.lines.push((peak, None, true));
                }
            }
        }
        frames
    }

    pub fn centers(
        &self,
        grid: &Grid,
        gap: &[bool],
        depth: usize,
        protected: &[Reservation],
    ) -> Vec<Passage> {
        let mut result = Vec::new();
        for b in &self.0 {
            for i in depth..gap.len().saturating_sub(depth) {
                if gap[i]
                    && b.sparse[i]
                    && !blocked(protected, i, i)
                    && b.passage(i - depth, i + depth).any(|r| r == i)
                    && grid.row(i).continuous()
                {
                    result.push((i, b.tone));
                }
            }
        }
        result
    }
}

#[derive(Default)]
pub struct Frames {
    pub lines: Vec<(usize, Option<u8>, bool)>,
    pub gutters: Vec<Span>,
    pub probes: Vec<Passage>,
}

fn blocked(bands: &[Reservation], lo: usize, hi: usize) -> bool {
    bands
        .iter()
        .any(|&(a, b)| a <= lo as isize && (hi as isize) < b)
}

/// Invisible samples are removed before measuring a gap. Weak ends do not interrupt a line.
#[derive(Default)]
pub struct Support {
    count: usize,
    sum: f64,
    last: Option<usize>,
    gap: usize,
}

impl Support {
    pub fn add(&mut self, v: f32) {
        if v >= WEAK_EDGE {
            if let Some(last) = self.last {
                self.gap = self.gap.max(self.count - last - 1);
            }
            self.last = Some(self.count);
        }
        self.count += 1;
        self.sum += f64::from(v);
    }
    pub fn continuous(&self) -> bool {
        self.gap == 0 || (self.gap as f64) < self.count as f64 * MAX_FRAME_GAP_FRACTION
    }
    pub fn strength(&self) -> Option<f64> {
        if self.count == 0 || !self.continuous() {
            return None;
        }
        let mean = self.sum / self.count as f64;
        (mean >= MIN_FRAME_SUPPORT).then_some(mean)
    }
}

pub struct Grid<'a> {
    edge: ArrayView2<'a, f32>,
    visible: ArrayView2<'a, bool>,
}

impl<'a> Grid<'a> {
    pub fn new(
        edge: ArrayView2<'a, f32>,
        visible: ArrayView2<'a, bool>,
    ) -> Result<Self, &'static str> {
        if edge.dim() != visible.dim() || edge.is_empty() {
            return Err("expected matching nonempty response and visibility");
        }
        Ok(Self { edge, visible })
    }
    pub fn height(&self) -> usize {
        self.edge.nrows()
    }

    fn row(&self, i: usize) -> Support {
        let mut support = Support::default();
        Zip::from(self.edge.row(i))
            .and(self.visible.row(i))
            .for_each(|&v, &show| {
                if show {
                    support.add(v)
                }
            });
        support
    }

    fn sample(&self, offset: f64, slope: f64, shift: isize) -> Option<f64> {
        let mut support = Support::default();
        for x in 0..self.edge.ncols() {
            let y = (offset + slope * x as f64).round_ties_even() + shift as f64;
            if !(0.0..self.height() as f64).contains(&y) {
                return None;
            }
            let point = (y as usize, x);
            if self.visible[point] {
                support.add(self.edge[point]);
            }
        }
        support.strength()
    }

    pub fn aligned(&self, offset: f64, slope: f64, radius: usize) -> bool {
        let r = radius.min(self.height()) as isize;
        (-r..=r).any(|shift| self.sample(offset, slope, shift).is_some())
    }

    pub fn tilted(
        &self,
        directions: &[(f64, f64)],
        origin: (usize, usize),
        protected: &[Reservation],
        depth: usize,
    ) -> Vec<Tilt> {
        let (x, y) = origin;
        let n = self.height() as f64;
        let span = (self.edge.ncols() - 1) as f64;
        directions
            .iter()
            .filter_map(|&(slope, base)| {
                let offset = base + x as f64 * slope - y as f64;
                let end = offset + slope * span;
                let mid = offset + slope * span / 2.;
                if offset.min(end) < 0.
                    || offset.max(end) > n - 1.
                    || mid.min(n - mid) < depth as f64
                    || blocked(
                        protected,
                        offset.min(end).round_ties_even() as usize,
                        offset.max(end).round_ties_even() as usize,
                    )
                {
                    return None;
                }
                self.sample(offset, slope, 0)
                    .map(|support| (support, slope, offset))
            })
            .collect()
    }
}

pub struct Source<'a> {
    pub pixels: ArrayView2<'a, u8>,
    pub y: usize,
    pub sy: f64,
    pub margin: Option<u8>,
    pub min_width: usize,
    pub tolerance: u8,
}

impl Source<'_> {
    /// Recover clear rows in original pixels. Never count the gutter itself toward child depth.
    pub fn gutters(&self, grid: &Grid, profile: &[f64], depth: usize) -> Vec<(usize, f64, u8)> {
        let n = profile.len();
        let w = self.pixels.ncols();
        let mut result = Vec::new();
        if w == 0 {
            return result;
        }
        let project = |r: usize| ((self.y as f64 + r as f64) * self.sy).ceil() as usize;
        let local = |r: usize| r as f64 / self.sy - self.y as f64;
        for (lo, hi) in spans(n, |i| profile[i] >= MIN_FRAME_SUPPORT) {
            if lo == 0 || hi == n || hi <= depth || lo >= n.saturating_sub(depth) {
                continue;
            }
            let top = project(lo);
            let bottom = project(hi).min(self.pixels.nrows());
            if top >= bottom {
                continue;
            }
            let mut dark = Vec::with_capacity(bottom - top);
            let mut bright = Vec::with_capacity(bottom - top);
            for y in top..bottom {
                let mut counts = [0usize; 2];
                for &v in self.pixels.row(y) {
                    counts[0] += usize::from(v < 255 - self.tolerance);
                    counts[1] += usize::from(v > self.tolerance);
                }
                dark.push(counts[0] as f64 / w as f64);
                bright.push(counts[1] as f64 / w as f64);
            }
            for b in Bands::new(dark, bright, self.margin, self.min_width).0 {
                let mut clear = vec![false; bottom - top];
                for r in b.clear_rows() {
                    clear[r] = true;
                }
                for (start, stop) in spans(clear.len(), |i| clear[i]) {
                    if local(top + start) < depth as f64
                        || self.y as f64 + n as f64 - (top + stop) as f64 / self.sy < depth as f64
                    {
                        continue;
                    }
                    for i in start..stop {
                        let offset = local(top + i);
                        let row = offset.round_ties_even() as usize;
                        if (lo..hi).contains(&row) && grid.row(row).continuous() {
                            result.push((row, offset, b.tone));
                        }
                    }
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn thin_inverted_stroke_needs_margin_corroboration() {
        let bands = Bands::new(vec![1., 0., 1.], vec![1., 0., 1.], Some(0), 2);
        assert_eq!(bands.blanks(&[0.6, 0., 0.], 1, 1), [(1, 0, 0.6)]);
        assert!(bands.blanks(&[0.6, 0., 0.], 2, 1).is_empty());
    }

    #[test]
    fn raw_groups_do_not_bypass_a_clear_or_interrupted_passage() {
        let edge = Array2::<f32>::ones((9, 10));
        let visible = Array2::from_elem(edge.dim(), true);
        let grid = Grid::new(edge.view(), visible.view()).unwrap();
        let profile = [0., 0., 0., 1., 0.8, 1., 0., 0., 0.];
        for d in [0., 0.02] {
            let mut ink = vec![1.; 9];
            ink[4] = d;
            let bands = Bands::new(ink, vec![1.; 9], Some(255), 2);
            let frames = bands.axial(&grid, &profile, 2, 1);
            assert_eq!(frames.gutters, [(2, 7)]);
            if d == 0. {
                assert!(frames.lines.is_empty());
            } else {
                assert_eq!(frames.lines, [(4, Some(255), false)]);
            }
        }
    }

    #[test]
    fn first_peak_wins_and_only_internal_visible_gaps_count() {
        let mut edge = Array2::<f32>::ones((100, 12));
        let mut visible = Array2::from_elem(edge.dim(), true);
        edge.slice_mut(ndarray::s![0..20, 4..=6]).fill(0.);
        edge.slice_mut(ndarray::s![40..55, 4..=6]).fill(0.);
        visible.slice_mut(ndarray::s![40..50, 5]).fill(false);
        let grid = Grid::new(edge.t(), visible.t()).unwrap();
        let mut profile = [0.; 12];
        profile[2..4].fill(0.6);
        profile[5] = 1.;
        profile[8] = 1.;
        let frames = Bands::new(vec![1.; 12], vec![1.; 12], None, 1).axial(&grid, &profile, 1, 1);
        assert_eq!(
            frames.lines,
            [(5, None, false), (8, None, false), (2, None, true)]
        );
        assert!(!grid.row(4).continuous());
        assert!(grid.row(5).continuous());
    }
}
