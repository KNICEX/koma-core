//! One route planner for interrupted paper gaps, model ridges and text contours.
mod corridor;
mod crossings;
mod detours;
mod path;
mod window;

use crate::*;
use crate::{
    decoder::{Axis, Kind::*, Line, Region},
    evidence::bands::{Support, WEAK_EDGE},
    geometry::point,
};
use ndarray::Axis as Dim;
use window::Band;

const STRONG_INTERRUPTED_SUPPORT: f64 = 0.90;

pub struct Route {
    pub line: Line,
    pub points: Ring,
    pub exposure: f64,
    pub exposed: Option<Array2<bool>>,
}
impl Axis<'_> {
    fn obstacle(&self, r: &Region, l: Line) -> Result<Option<Array2<u8>>> {
        let mut out = None;
        if let Some(c) = r.curve {
            let (lo, hi) = range(
                c.mask
                    .indexed_iter()
                    .filter(|(_, k)| **k != 0)
                    .map(|((y, x), _)| self.distance([x as f64, y as f64], l)),
            );
            if lo < 0. && hi > 0. {
                out = Some(c.mask.clone());
                self.tether(out.as_mut().unwrap(), c.anchor, l)?
            }
        }
        for t in &r.boxes {
            if !t.enclosed {
                continue;
            }
            let (lo, hi) = range(t.ring.iter().map(|&p| self.distance(p, l)));
            if lo < 0. && hi > 0. && 2. * (-lo).min(hi) < (-lo).max(hi) {
                let m = out.get_or_insert_with(|| Array2::zeros((N, N)));
                if !r.shape.contains(&point(t.center)?)? {
                    return Ok(Some(Array2::ones((N, N))));
                }
                convex(m, &t.ring)?;
                self.tether(m, t.center, l)?;
            }
        }
        out.map(|m| dilate(oriented(&m, self.v), 3, 3)).transpose()
    }
    fn tether(&self, m: &mut Array2<u8>, anchor: Pt, l: Line) -> Result<()> {
        let d = self.distance(anchor, l);
        if d == 0. {
            m.fill(1);
            return Ok(());
        }
        let a = anchor.map(f64::trunc);
        let mut end = a;
        end[(!self.v) as usize] += d.signum() * N as f64;
        paint(m, &[a, end], false, false, 1., 1)
    }
    fn contact(&self, r: &Region, l: Line) -> Result<Option<Band<'static>>> {
        let src = &self.src;
        let row = self.base(l) as usize;
        let mask = oriented(&r.mask, self.v);
        if row >= N {
            return Ok(None);
        }
        let mut cols = mask
            .row(row)
            .into_iter()
            .enumerate()
            .filter(|(_, v)| **v > 0)
            .map(|(i, _)| i);
        let Some(lo) = cols.next() else {
            return Ok(None);
        };
        let hi = cols.next_back().unwrap_or(lo);
        let mid = round(row as f64 * src.sy);
        let center = l.kind == Center;
        let pad = round(if center { 28. } else { 14. } * src.sy).max(1);
        let a = round(self.x.max(if lo == 0 { 0 } else { lo + 1 }) as f64 * src.sx);
        let b = round((self.x + self.w).min(if hi == N - 1 { N } else { hi }) as f64 * src.sx)
            .min(src.pixels.ncols());
        let tone = l.tone.unwrap();
        if mid >= pad && mid + pad < src.pixels.nrows() && a < b {
            let ink = src
                .pixels
                .slice(s![mid - pad..=mid + pad, a..b])
                .mapv(|x| x.abs_diff(tone) > 45);
            let (labels, stats) = components(&ink, 8)?;
            let contacts = crossings::Contacts::measure(labels.view(), stats.view())
                .map_err(anyhow::Error::msg)?;
            if center {
                if crossings::compact(ink.view())
                    && contacts
                        .bounds
                        .iter()
                        .all(|&(_, top, bottom)| top == 0 || bottom + 1 == ink.nrows())
                {
                    return Ok(Some(Band::Ridge));
                }
            } else {
                return match contacts.ownership(
                    r.page.nearby[self.v as usize].row(row),
                    a,
                    src.sx,
                    src.sy,
                    (self.x, self.x + self.w),
                ) {
                    Ok(true) => Ok(Some(self.paper(l, a, b, false)?)),
                    Ok(false) => Ok(Some(Band::Ridge)),
                    Err(_) if l.kind == Interrupted && l.support >= STRONG_INTERRUPTED_SUPPORT => {
                        // OCR/contact ownership can fail when a real divider
                        // touches a foreground stroke. Let the ridge corridor
                        // route around it instead of discarding the line.
                        Ok(Some(Band::Ridge))
                    }
                    Err(_) => Ok(None),
                };
            }
        }
        if center
            && crossings::margin_print(
                src.pixels,
                mid,
                (round(lo as f64 * src.sx), round(hi as f64 * src.sx) + 1),
                round(DEPTH as f64 * src.sx),
                R as f64 * src.sy,
                tone,
                45,
            )
        {
            return Ok(Some(Band::Ridge));
        }
        Ok(None)
    }
    fn path(&self, l: Line, bends: &[Pt]) -> Ring {
        let base = self.base(l);
        std::iter::once([-1., base - l.slope])
            .chain(bends.iter().copied())
            .chain([[N as f64, base + l.slope * N as f64]])
            .map(|p| orient(p, self.v))
            .collect()
    }
    fn make(
        &self,
        l: Line,
        bends: &[Pt],
        tips: Option<&Array2<u8>>,
        exposed: Option<Array2<bool>>,
    ) -> Result<Route> {
        let points = self.path(l, bends);
        let mut exposure = 0.;
        if let Some(tips) = tips {
            let stroke = mask(
                (N, N),
                &points.iter().map(|&p| orient(p, self.v)).collect::<Ring>(),
                false,
            )?;
            let row = round(self.base(l));
            let rows = row.saturating_sub(2 * R)..(row + 2 * R + 1).min(N);
            let hits = (0..N)
                .filter(|&x| rows.clone().any(|y| stroke[[y, x]] & tips[[y, x]] != 0))
                .count();
            exposure = hits as f64
                / tips
                    .columns()
                    .into_iter()
                    .filter(|c| c.iter().any(|&v| v != 0))
                    .count()
                    .max(8 * R) as f64;
        }
        Ok(Route {
            line: l,
            points,
            exposure,
            exposed,
        })
    }
    fn ridge_support(&self, l: Line, bends: &[Pt]) -> Result<f64> {
        let mut values = self.edge.row(l.offset as usize).to_owned();
        let mut extra = 0.;
        let Some(first) = values.iter().position(|&p| p >= WEAK_EDGE) else {
            return Ok(0.);
        };
        let last = values.iter().rposition(|&p| p >= WEAK_EDGE).unwrap();
        let mut start = 0;
        for end in 1..=bends.len() {
            let on = |i: usize| bends[i][1] == self.base(l);
            if end < bends.len() && !(on(end - 1) && on(end)) {
                continue;
            }
            let pts = bends[start..end]
                .iter()
                .map(|p| {
                    [
                        (p[0] - self.x as f64).trunc(),
                        (p[1] - self.y as f64).trunc(),
                    ]
                })
                .collect::<Ring>();
            start = end;
            if pts.len() < 2 {
                continue;
            }
            let (x, u) = bounds(&pts, 0);
            let (y, v) = bounds(&pts, 1);
            if x < 0. || y < 0. || u >= self.w as f64 || v >= self.h as f64 {
                return Ok(0.);
            }
            if x < first as f64 || u > last as f64 {
                continue;
            }
            let local: Ring = pts.iter().map(|p| [p[0] - x, p[1] - y]).collect();
            let roi = s![y as usize..=v as usize, x as usize..=u as usize];
            let raw = self.edge.slice(roi);
            let line = mask(raw.dim(), &local, false)?;
            let clear = line
                .iter()
                .zip(self.ink.slice(roi))
                .all(|(&k, &ink)| k == 0 || !ink);
            let response = if clear {
                dilate(raw, 5, 5)?
            } else {
                raw.to_owned()
            };
            let mut columns = vec![0f32; raw.ncols()];
            let mut sum = 0f32;
            let mut count = 0;
            for ((i, j), &k) in line.indexed_iter() {
                if k != 0 {
                    let p = response[[i, j]];
                    sum += p;
                    count += 1;
                    columns[j] = columns[j].max(p)
                }
            }
            if count == 0 {
                return Ok(0.);
            }
            let mean = sum / count as f32;
            let d = imgproc::arc_length(&contour(&local), false)? - (u - x);
            extra += d * (1. + (1. - mean as f64) * (d / 12.).powi(2));
            for (a, b) in runs(columns.len(), |j| columns[j] < WEAK_EDGE) {
                extra += ((b - a) * (b - a)) as f64 / DEPTH as f64
            }
            values.slice_mut(s![x as usize..=u as usize]).fill(mean);
        }
        Ok(values.sum() as f64 / (self.w as f64 + extra))
    }
    fn channel(&self, r: &Region, l: Line) -> Result<Vec<Route>> {
        let Some(p) = self.passage(l, true)? else {
            return Ok(vec![]);
        };
        if !p.rows.is_empty() {
            return Ok(vec![]);
        }
        let (labels, stats) = components(&p.free, 4)?;
        let ids: Vec<_> = (1..stats.nrows())
            .filter(|&i| stats[[i, 2]] as usize == labels.ncols())
            .collect();
        if ids.len() != 1 {
            return Ok(vec![]);
        }
        let free = labels.mapv(|k| k == ids[0] as i32);
        if free
            .columns()
            .into_iter()
            .any(|c| runs(c.len(), |i| c[i]).len() != 1)
        {
            return Ok(vec![]);
        }
        let mut rows = p.channel_rows;
        rows.sort_by_key(|&i| {
            (
                std::cmp::Reverse(free.row(i).iter().filter(|&&v| v).count()),
                i.abs_diff(free.nrows() / 2),
            )
        });
        let band = Band::Paper {
            start: self.columns(true).0,
            top: p.top,
            free,
        };
        let gaps = self.gaps()?;
        for row in rows {
            let offset = (p.top + row) as f64 / self.src.sy - self.y as f64;
            if (offset - l.offset).abs() > R as f64 || round(offset) >= self.h {
                continue;
            }
            let line = Line {
                kind: SourceGap,
                offset,
                tone: Some(p.tone),
                support: self.raw[round(offset)],
                ..l
            };
            let Some(bends) = self.solve(r, line, &band)? else {
                continue;
            };
            let (a, b) = bounds(&bends, 1);
            let mut support = Support::default();
            for &x in self.edge.row(round(offset)) {
                support.add(x)
            }
            if b - a <= R as f64
                && round(a) >= self.y
                && round(b) < self.y + self.h
                && gaps[round(a) - self.y..=round(b) - self.y]
                    .iter()
                    .all(|&p| p)
                && support.continuous()
            {
                return Ok(vec![self.make(line, &bends, None, None)?]);
            }
        }
        Ok(vec![])
    }
    pub fn routes(&self, r: &Region, l: Line) -> Result<Vec<Route>> {
        if l.kind == Channel {
            return self.channel(r, l);
        }
        if l.kind == Margin {
            let (a, b) = self.columns(true);
            let row = round(self.base(l) * self.src.sy);
            if row >= self.src.pixels.nrows()
                || a >= b
                || self
                    .src
                    .pixels
                    .slice(s![row, a..b])
                    .iter()
                    .any(|&v| v.abs_diff(l.tone.unwrap()) > 45)
            {
                return Ok(vec![]);
            }
            let band = self.paper(l, 0, self.src.pixels.ncols(), false)?;
            let bends = self.solve(r, l, &band)?.unwrap_or_default();
            return Ok(vec![self.make(l, &bends, None, None)?]);
        }
        let obstacle = self.obstacle(r, l)?;
        let row = l.offset as usize;
        let axial = matches!(l.kind, Frame | Broken) && l.slope == 0.;
        let tips = if axial
            && row >= 4 * R
            && row + 4 * R < self.h
            && self.ink.row(row).iter().filter(|&&x| x).count() * 4 > self.w
        {
            crossings::Protrusion {
                gray: oriented(r.page.gray, self.v),
                visible: self.visible.slice(s![row - 4 * R..=row + 4 * R, ..]),
                edge: self.edge.row(row),
                known: obstacle.as_ref().map(|m| m.view()),
                x: self.x,
                y: self.y + row,
                radius: R,
                rim: 2,
            }
            .mask()
            .map_err(anyhow::Error::msg)?
        } else {
            None
        };
        let combined = match (&tips, &obstacle) {
            (Some(t), Some(m)) => Some(t | m),
            _ => None,
        };
        let mut paths = vec![];
        for m in combined
            .as_ref()
            .or(tips.as_ref())
            .into_iter()
            .chain(obstacle.as_ref())
        {
            paths.push((l, Band::Silhouette(m)));
        }
        let mut straight = l.kind != Broken && obstacle.is_none();
        if obstacle.is_none() {
            if matches!(l.kind, Interrupted | Center) {
                match self.contact(r, l)? {
                    None => return Ok(vec![]),
                    Some(Band::Ridge) => {}
                    Some(b) => {
                        paths.push((l, b));
                        straight = false
                    }
                }
            }
            if axial {
                let start = row.saturating_sub(R);
                let roi = s![start..(row + R + 1).min(self.h), ..];
                let edge = self.edge.slice(roi);
                let means = edge.mean_axis(Dim(1)).unwrap();
                if let Some(mark) = detours::interruption(
                    edge,
                    self.visible.slice(roi),
                    self.ink.slice(roi),
                    means.view(),
                    R,
                    2,
                    DEPTH,
                )
                .map_err(anyhow::Error::msg)?
                {
                    paths.push((
                        Line {
                            offset: (start + mark.row) as f64,
                            ..l
                        },
                        Band::Ridge,
                    ));
                    if let Some((i, (a, b))) = mark.bridge {
                        let base = Line {
                            offset: (start + i) as f64,
                            support: means[i] as f64,
                            ..l
                        };
                        let src = |x| {
                            round((self.x + x) as f64 * self.src.sx).min(self.src.pixels.ncols())
                        };
                        paths.push((base, self.paper(base, src(a), src(b), true)?));
                        straight = false
                    }
                }
            }
        }
        let mut results = vec![];
        for (mut line, band) in paths {
            let Some(bends) = self.solve(r, line, &band)? else {
                continue;
            };
            let mut measured = None;
            if line.kind == Broken || line.kind == Frame && !matches!(band, Band::Silhouette(_)) {
                if bends
                    .iter()
                    .all(|p| (p[1] - self.base(line)).abs() <= R as f64)
                {
                    continue;
                }
                if let Some(m) = &obstacle {
                    let free = m
                        .slice(s![self.y + row, self.x..self.x + self.w])
                        .mapv(|v| v == 0);
                    if let Some(support) = detours::visible_support(
                        self.edge.row(row),
                        self.visible.row(row),
                        free.view(),
                        R,
                    )
                    .map_err(anyhow::Error::msg)?
                    {
                        measured = Some(Array2::from_shape_fn(self.visible.dim(), |(i, j)| {
                            self.visible[[i, j]] && free[j]
                        }));
                        line.support = support;
                    }
                }
                if measured.is_none() && !matches!(band, Band::Paper { .. }) {
                    line.support = self.ridge_support(line, &bends)?
                } else {
                    let extra = bends
                        .windows(2)
                        .map(|w| {
                            let dx = w[1][0] - w[0][0];
                            dx.hypot(w[1][1] - w[0][1]) - dx
                        })
                        .sum::<f64>();
                    line.support *= self.w as f64 / (self.w as f64 + extra)
                }
                line.kind = Ridge;
            }
            results.push(self.make(line, &bends, tips.as_ref(), measured)?)
        }
        if straight {
            results.push(self.make(l, &[], tips.as_ref(), None)?)
        }
        Ok(results)
    }
}
