//! Calibrate separators in original pixels. Only visible columns may vote.
use super::{
    bands::*,
    strips::{Fit, Sampling, Strip},
};
use crate::decoder::{Axis, Kind::*, Line, Page, Region};
use crate::*;
pub struct SourceView<'a> {
    pub pixels: ArrayView2<'a, u8>,
    pub sx: f64,
    pub sy: f64,
    pub width: usize,
    margin: Option<u8>,
}
pub struct Passage {
    pub tone: u8,
    pub rows: Vec<f64>,
    pub channel_rows: Vec<usize>,
    pub top: usize,
    pub free: Array2<bool>,
}
impl<'a> SourceView<'a> {
    pub fn new(p: &'a Page, v: bool) -> Self {
        let [sx, sy] = orient(p.scale, v);
        Self {
            pixels: oriented(p.image, v),
            sx,
            sy,
            width: round(4. * sy).max(1),
            margin: p.margin,
        }
    }
    pub fn span(&self, p: &Page, v: bool) -> Span {
        *p.spans[v as usize].get_or_init(|| self.measure_span(p, v))
    }
    fn measure_span(&self, p: &Page, v: bool) -> Span {
        let tone = self.margin.unwrap_or(255);
        let inset = |rev: bool| {
            let image = if rev {
                self.pixels.slice(s![..,..;-1])
            } else {
                self.pixels
            };
            let used: Vec<_> = image
                .columns()
                .into_iter()
                .map(|c| c.iter().any(|&x| x.abs_diff(tone) > 45))
                .collect();
            let first = used.iter().position(|&x| x).unwrap_or(0);
            for (lo, hi) in runs(used.len(), |x| !used[x]) {
                if lo == 0 {
                    continue;
                }
                if hi == used.len() || (lo - first) as f64 >= DEPTH as f64 * self.sx {
                    break;
                }
                if hi - lo < 2
                    || image
                        .slice(s![.., ..lo])
                        .rows()
                        .into_iter()
                        .filter(|c| c.iter().any(|&x| x.abs_diff(tone) > 45))
                        .count()
                        * 2
                        <= image.nrows()
                {
                    continue;
                }
                let end = round((lo + hi) as f64 / (2. * self.sx)).min(N);
                let range = if rev { N - end..N } else { 0..end };
                if oriented(&p.centers, v)
                    .slice(s![.., range])
                    .iter()
                    .filter(|&&x| x)
                    .count()
                    >= 240
                {
                    break;
                }
                return end;
            }
            0
        };
        (inset(false), N - inset(true))
    }
    pub fn clear(&self, pts: &[Pt]) -> bool {
        if pts.len() < 2 {
            return false;
        }
        [false, true].into_iter().all(|rounded| {
            let mut tones = [true, true];
            for seg in pts.windows(2) {
                let [[x, y], [u, v]] = [seg[0], seg[1]];
                let (a, b) = (round(x * self.sx), round(u * self.sx));
                if a >= b || a >= self.pixels.ncols() {
                    return false;
                }
                for col in a..=b.min(self.pixels.ncols() - 1) {
                    let row = if rounded {
                        let l = (y as f32 as f64 * self.sy).round_ties_even();
                        let r = (v as f32 as f64 * self.sy).round_ties_even();
                        l + (r - l) * (col - a) as f64 / (b - a) as f64
                    } else {
                        (y + (v - y) * ((col as f64 / self.sx - x) / (u - x)).clamp(0., 1.))
                            * self.sy
                    };
                    let Some(&val) = self.pixels.get([round(row), col]) else {
                        return false;
                    };
                    tones[0] &= val >= 210;
                    tones[1] &= val <= 45;
                }
            }
            tones[0] || tones[1]
        })
    }
}
impl Axis<'_> {
    pub fn columns(&self, full: bool) -> Span {
        let start = self.x as f64 * self.src.sx;
        let end = (self.x + self.w) as f64 * self.src.sx;
        (
            if full {
                start.floor() as usize
            } else {
                round(start)
            },
            (if full {
                end.ceil() as usize
            } else {
                round(end)
            })
            .min(self.src.pixels.ncols()),
        )
    }
    fn strip(
        &self,
        l: Line,
        radius: f64,
        full: bool,
        visible: Option<&Array2<bool>>,
    ) -> Option<Strip> {
        let (start, end) = self.columns(full);
        if start >= end || radius <= 0. {
            return None;
        }
        Sampling {
            origin: (self.x, self.y),
            scale: (self.src.sx, self.src.sy),
            start,
            offset: l.offset,
            slope: l.slope,
            radius,
            min_width: self.src.width,
            margin: self.src.margin,
            tolerance: 45,
        }
        .sample(
            self.src.pixels.slice(s![.., start..end]),
            visible.unwrap_or(&self.visible).view(),
        )
        .expect("axis sampling geometry")
    }
    pub fn source_frame(&self, l: Line, visible: Option<&Array2<bool>>) -> bool {
        self.strip(
            l,
            (R as f64 * self.src.sy).round_ties_even(),
            false,
            visible,
        )
        .is_some_and(|s| s.has_frame(round(2. * self.src.sy).max(1), 35))
    }
    pub fn alignment(&self, l: Line, thin: bool) -> f64 {
        self.strip(l, R as f64 * self.src.sy, false, None)
            .map_or(0., |s| s.alignment(thin, 2. * self.src.sy))
    }
    pub fn fits(&self, l: Line, full: bool, recover: bool) -> Result<Vec<(u8, Fit)>> {
        let mut fits = vec![];
        let Some(strip) = self.strip(
            l,
            R as f64 * self.src.sy * if recover { 2. } else { 1. },
            full,
            None,
        ) else {
            return Ok(fits);
        };
        for tone in [255, 0] {
            let Some(gaps) = strip.gaps(tone, recover) else {
                continue;
            };
            let mut order: Vec<_> = (0..gaps.distances.len()).collect();
            order.sort_by(|&i, &j| gaps.distances[i].total_cmp(&gaps.distances[j]));
            let points = gaps.points(order.into_iter()).map_err(anyhow::Error::msg)?;
            let input =
                Mat::new_rows_cols_with_data(points.len() as i32, 2, points.as_flattened())?;
            let mut values = Mat::default();
            imgproc::fit_line(&input, &mut values, imgproc::DIST_L1, 0., 0., 0.)?;
            let solution = values.data_typed::<f32>()?.try_into()?;
            let pts = ArrayView2::from_shape((points.len(), 2), points.as_flattened())?;
            if let Some(f) = strip.calibrate(tone, pts, solution, recover, 2. * self.src.sy) {
                fits.push((tone, f))
            }
        }
        Ok(fits)
    }
    fn profile(&self, tone: u8, ink: &Array2<bool>) -> Band {
        let density = ink
            .rows()
            .into_iter()
            .map(|row| row.iter().filter(|&&x| x).count() as f64 / row.len() as f64)
            .collect();
        Band::new(density, tone, self.src.margin, self.src.width)
    }
    pub fn calibrations(&self, l: Line) -> Result<Vec<Line>> {
        let mut out = vec![];
        for (tone, f) in self.fits(l, false, false)? {
            if !f.blocked {
                out.push(Line {
                    kind: Fitted,
                    slope: f.slope,
                    offset: f.offset,
                    ..l
                })
            } else if l.slope == 0. {
                let pad = f.ink.nrows() / 2;
                let mut rows: Vec<_> = self
                    .profile(tone, &f.ink)
                    .clear_rows()
                    .filter(|&i| i.abs_diff(pad) as f64 <= R as f64 * self.src.sy)
                    .collect();
                rows.sort_by_key(|&i| i.abs_diff(pad));
                for i in rows {
                    out.push(Line {
                        kind: SourceGap,
                        tone: Some(tone),
                        offset: (f.origin + i) as f64 / self.src.sy - self.y as f64,
                        ..l
                    })
                }
            }
        }
        if l.slope == 0. {
            if let Some(off) = self.gray_gap(l) {
                out.push(Line {
                    kind: Fitted,
                    offset: off,
                    ..l
                })
            }
        }
        Ok(out)
    }
    fn gray_gap(&self, l: Line) -> Option<f64> {
        let (a, b) = self.columns(true);
        let mid = round((self.y as f64 + l.offset) * self.src.sy);
        let pad = round(R as f64 * self.src.sy);
        if a >= b || mid < pad || mid + pad >= self.src.pixels.nrows() {
            return None;
        }
        let strip = self.src.pixels.slice(s![mid - pad..=mid + pad, a..b]);
        let limits: Vec<_> = strip
            .rows()
            .into_iter()
            .map(|r| range(r.iter().map(|&v| v as f64)))
            .collect();
        let mut gaps = vec![];
        let mut i = 0;
        while i < limits.len() {
            let start = i;
            i += 1;
            if limits[start].1 - limits[start].0 > 35. {
                continue;
            }
            while i < limits.len()
                && limits[i].1.max(limits[i - 1].1) - limits[i].0.min(limits[i - 1].0) <= 35.
            {
                i += 1
            }
            if start > 0 && i < limits.len() && i - start >= 2 {
                gaps.push((start, i))
            }
        }
        gaps.sort_by_key(|&(a, b)| (a + b - 1).abs_diff(2 * pad));
        for (lo, hi) in gaps {
            let mut gap: Vec<_> = strip.slice(s![lo..hi, ..]).iter().copied().collect();
            gap.sort_unstable();
            if gap[gap.len() - 1] - gap[0] > 35 {
                continue;
            }
            let level = (gap[(gap.len() - 1) / 2] as f64 + gap[gap.len() / 2] as f64) / 2.;
            if level <= 35. || level >= 220. {
                continue;
            }
            for sign in [-1., 1.] {
                let rows = [
                    (lo.saturating_sub(2)..lo).rev().collect::<Vec<_>>(),
                    (hi..(hi + 2).min(strip.nrows())).collect(),
                ];
                let dark = |r: usize, c: usize| (level - strip[[r, c]] as f64) * sign > 35.;
                if !rows.iter().all(|rs| {
                    rs.iter().any(|&r| {
                        (0..strip.ncols()).filter(|&c| dark(r, c)).count() * 4 >= strip.ncols() * 3
                    })
                }) {
                    continue;
                }
                let offsets: Vec<_> = (0..strip.ncols())
                    .filter_map(|c| {
                        Some(
                            rows[1].iter().position(|&r| dark(r, c))? as i32
                                - rows[0].iter().position(|&r| dark(r, c))? as i32,
                        )
                    })
                    .collect();
                let third = offsets.len() / 3;
                if third == 0 {
                    continue;
                }
                let median = |s: &[i32]| {
                    let mut v = s.to_vec();
                    v.sort_unstable();
                    v[third / 2] + v[(third - 1) / 2]
                };
                if (median(&offsets[..third]) - median(&offsets[offsets.len() - third..])).abs()
                    <= 2
                {
                    return Some(
                        ((mid - pad) as f64 + (lo + hi - 1) as f64 / 2.) / self.src.sy
                            - self.y as f64,
                    );
                }
            }
        }
        None
    }
    pub fn passage(&self, l: Line, level: bool) -> Result<Option<Passage>> {
        for (tone, f) in self.fits(l, true, false)? {
            let low = *f.samples.iter().min().unwrap();
            let high = *f.samples.iter().max().unwrap();
            if !f.blocked || (!level && low == high) {
                continue;
            }
            let aligned =
                Array2::from_shape_fn((f.ink.nrows() + low - high, f.samples.len()), |(y, x)| {
                    f.ink[[f.samples[x] + y - low, x]]
                });
            let band = self.profile(tone, &aligned);
            let Some(top) = (0..low).rfind(|&i| band.density[i] >= MIN_RULE_INK) else {
                continue;
            };
            let Some(bottom) =
                (low + 1..aligned.nrows()).find(|&i| band.density[i] >= MIN_RULE_INK)
            else {
                continue;
            };
            if !band.sparse[top + 1..bottom].contains(&true)
                || (f.origin + top) as f64 / self.src.sy - (self.y as f64) < DEPTH as f64
                || (self.y + self.h) as f64 - (f.origin + bottom + high - low) as f64 / self.src.sy
                    < DEPTH as f64
            {
                continue;
            }
            let rows: Vec<_> = (high + top + 1 - low..bottom)
                .filter(|&i| !f.ink.row(i).iter().any(|&k| k))
                .map(|i| (f.origin + i) as f64 / self.src.sy - self.y as f64)
                .collect();
            if rows.is_empty() && band.density[top + 1..bottom].contains(&0.) {
                continue;
            }
            let free = Array2::from_shape_fn(f.ink.dim(), |(y, x)| {
                y > f.samples[x] + top - low && y < f.samples[x] + bottom - low && !f.ink[[y, x]]
            });
            // Eligibility measures ink on the source strip, independent of
            // which free pixels belong to the spanning component.
            let channel_rows = if level && rows.is_empty() {
                f.ink
                    .rows()
                    .into_iter()
                    .enumerate()
                    .filter(|(_, row)| {
                        (row.iter().filter(|&&ink| ink).count() as f64)
                            < MAX_GUTTER_INK * row.len() as f64
                    })
                    .map(|(i, _)| i)
                    .collect()
            } else {
                vec![]
            };
            return Ok(Some(Passage {
                channel_rows,
                tone,
                rows,
                top: f.origin,
                free,
            }));
        }
        Ok(None)
    }
    pub fn reserve(&mut self, r: &Region) -> Result<()> {
        let grid = Grid::new(self.edge, self.visible.view()).unwrap();
        let probes = self.bands.axial(&grid, &self.raw, DEPTH, R).probes;
        for (i, &(row, _)) in probes.iter().enumerate() {
            if probes[..i].iter().any(|p| p.0 == row) {
                continue;
            }
            let l = Line::row(Frame, row, self.raw[row], None);
            if !r.boxes.iter().any(|t| self.crosses(t, l, true)) {
                continue;
            }
            let Some(p) = self.passage(l, false)? else {
                continue;
            };
            if !probes.contains(&(row, p.tone)) {
                continue;
            }
            let count = self.passages.len();
            for offset in p.rows {
                let j = round(offset);
                if j >= self.h
                    || (offset - row as f64).abs() > R as f64
                    || self.raw[j] < MIN_FRAME_SUPPORT
                {
                    continue;
                }
                let mut support = Support::default();
                for x in 0..self.w {
                    if self.visible[[j, x]] {
                        support.add(self.edge[[j, x]])
                    }
                }
                if support.continuous() {
                    self.passages.push(Line {
                        kind: SourceGap,
                        offset,
                        tone: Some(p.tone),
                        support: self.raw[j],
                        ..l
                    })
                }
            }
            if self.passages.len() > count
                || !r
                    .boxes
                    .iter()
                    .any(|t| t.enclosed && self.crosses(t, l, true))
            {
                self.reserved.push((row as isize - 16, row as isize + 17))
            }
        }
        Ok(())
    }
}
