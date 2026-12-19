//! Local search in a paper channel, model ridge or foreground silhouette.
use super::{corridor::Corridor, detours};
use crate::evidence::bands::WEAK_EDGE;
use crate::*;
use decoder::{Axis, Line, Region};
use ndarray::Array1;

fn connects(free: &Array2<bool>, row: usize) -> Result<bool> {
    let last = free.ncols() - 1;
    if !free[[row, 0]]
        || !free[[row, last]]
        || free.columns().into_iter().any(|c| !c.iter().any(|&p| p))
    {
        return Ok(false);
    }
    let mut labels = Mat::default();
    imgproc::connected_components_def(&mat(free.mapv(u8::from).view())?, &mut labels)?;
    let ids = labels.data_typed::<i32>()?;
    Ok(ids[row * free.ncols()] == ids[row * free.ncols() + last])
}
fn approx(path: &[[i32; 2]], eps: f64) -> Result<Vec<[i32; 2]>> {
    let input = path
        .iter()
        .map(|&[x, y]| opencv::core::Point::new(x, y))
        .collect::<Contour>();
    let mut out = Contour::new();
    imgproc::approx_poly_dp(&input, &mut out, eps, false)?;
    Ok(out.iter().map(|p| [p.x, p.y]).collect())
}
fn simplify(path: &[[i32; 2]], allowed: &Array2<bool>, eps: f64) -> Result<Option<Vec<[i32; 2]>>> {
    let mut pending = vec![path];
    let mut result = vec![];
    while let Some(part) = pending.pop() {
        let points = approx(part, eps)?;
        let local: Ring = points.iter().map(|p| p.map(f64::from)).collect();
        let line = mask(allowed.dim(), &local, false)?;
        if line.iter().zip(allowed).any(|(&x, &ok)| x != 0 && !ok) {
            if part.len() <= 2 {
                return Ok(None);
            }
            let mid = part.len() / 2;
            pending.extend([&part[mid..], &part[..=mid]]);
        } else {
            result.extend_from_slice(&points[..points.len() - 1])
        }
    }
    result.push(*path.last().unwrap());
    let mut points = approx(&result, 0.)?;
    let baseline = points[0][1];
    if let Some(start) = points.iter().position(|p| p[1] != baseline) {
        let end = points.iter().rposition(|p| p[1] != baseline).unwrap();
        points = points[start - 1..=end + 1].to_vec();
    }
    Ok(Some(points))
}
pub enum Band<'a> {
    Paper {
        start: usize,
        top: usize,
        free: Array2<bool>,
    },
    Ridge,
    Silhouette(&'a Array2<u8>),
}
impl Axis<'_> {
    pub fn paper(&self, l: Line, start: usize, end: usize, open: bool) -> Result<Band<'static>> {
        let src = &self.src;
        let mid = round(self.base(l) * src.sy);
        let reach = round(DEPTH as f64 * src.sy);
        let top = mid.saturating_sub(reach).min(src.pixels.nrows());
        let bottom = (mid + reach + 1).min(src.pixels.nrows());
        let tone = l.tone.unwrap_or(255);
        let mut free = src
            .pixels
            .slice(s![top..bottom, start..end])
            .mapv(|v| v.abs_diff(tone) <= 45);
        if start == 0 && end == src.pixels.ncols() {
            let (left, right) = self.columns(false);
            for (a, b) in [(0, left.min(end)), (right, end)] {
                if a >= b {
                    continue;
                }
                let mut band = free.slice_mut(s![.., a..b]);
                let rows = Array2::from_shape_fn((band.nrows(), 1), |(y, _)| {
                    u8::from(band.row(y).iter().any(|&p| !p))
                });
                let closed = filter(rows.view(), 1, src.width as i32, imgproc::MORPH_CLOSE)?;
                for mut col in band.columns_mut() {
                    if col.iter().any(|&p| !p) {
                        for (y, p) in col.iter_mut().enumerate() {
                            *p &= closed[[y, 0]] == 0
                        }
                    }
                }
            }
        }
        if open && !free.is_empty() {
            let k = 2 * round(src.sy) as i32 + 1;
            free = filter(free.mapv(u8::from).view(), k, k, imgproc::MORPH_OPEN)?.mapv(|v| v != 0)
        }
        Ok(Band::Paper { start, top, free })
    }
    pub fn base(&self, l: Line) -> f64 {
        self.y as f64 + l.at(-(self.x as f64))
    }
    pub fn solve(&self, region: &Region, l: Line, band: &Band) -> Result<Option<Ring>> {
        let (start, sx, blocked, ridge) = match band {
            Band::Paper { start, top, free } => {
                let Some(y) = round(self.base(l) * self.src.sy)
                    .checked_sub(*top)
                    .filter(|&y| y < free.nrows())
                else {
                    return Ok(None);
                };
                (*start, self.src.sx, free.row(y).mapv(|p| !p), None)
            }
            Band::Silhouette(obs) => (
                0,
                1.,
                Array1::from_iter(obs.columns().into_iter().map(|c| c.iter().any(|&p| p != 0))),
                None,
            ),
            Band::Ridge => {
                let i = l.offset as usize;
                (
                    self.x,
                    1.,
                    self.edge.row(i).mapv(|p| p < WEAK_EDGE),
                    Some(detours::Ridge {
                        edge: self.edge.row(i),
                        ink: self.ink.row(i),
                    }),
                )
            }
        };
        let k = self.v as usize;
        let first = region.bounds[k] as f64;
        let bounds = (
            ((first - 1.) * sx).round_ties_even() as isize - start as isize,
            round((first + region.bounds[k + 2] as f64) * sx) as isize - start as isize,
        );
        let windows = detours::windows(blocked.view(), round(16. * sx).max(1), bounds, ridge)
            .map_err(anyhow::Error::msg)?;
        let mut pieces = vec![];
        for win in windows.unwrap_or_default() {
            if let Some(p) = self.window(region, l, band, &win)? {
                pieces.extend(p)
            } else if !win.terminal {
                return Ok(None);
            }
        }
        Ok((!pieces.is_empty()).then_some(pieces))
    }
    fn window(
        &self,
        region: &Region,
        l: Line,
        band: &Band,
        win: &detours::Window,
    ) -> Result<Option<Ring>> {
        let p = region.page;
        let baseline = self.base(l);
        let depth = DEPTH.max(win.width).min(N / 6);
        let (start, sx, sy, row, height) = match band {
            Band::Paper { start, top, free } => (
                *start,
                self.src.sx,
                self.src.sy,
                round(baseline * self.src.sy) - top,
                free.nrows(),
            ),
            Band::Silhouette(_) => (0, 1., 1., depth, 2 * depth + 1),
            Band::Ridge => (self.x, 1., 1., depth, 2 * depth + 1),
        };
        let parent = oriented(&region.mask, self.v);
        let mut cols: Ring = (win.left..=win.right)
            .map(|c| {
                let x = (start + c) as f64 / sx;
                [x, baseline + x * l.slope]
            })
            .collect();
        if matches!(band, Band::Silhouette(_)) {
            let inside = |&[x, y]: &Pt| {
                y.round_ties_even() >= 0. && parent.get([round(y), x as usize]) == Some(&1)
            };
            let Some(first) = cols.iter().position(inside) else {
                return Ok(None);
            };
            let last = cols.iter().rposition(inside).unwrap();
            cols = cols[first..=last].to_vec();
        }
        let w = cols.len();
        if w < 2 {
            return Ok(None);
        }
        let dims = (height, w);
        let mut allowed = Array2::from_elem(dims, true);
        let mut ink = Array2::from_elem(dims, false);
        let mut edge = Array2::zeros(dims);
        let mut core = ink.clone();
        let mut text = ink.clone();
        let mut outside = allowed.clone();
        let v = self.v;
        let offset = |i: usize| (i as f64 - row as f64) / sy;
        for i in 0..height {
            for (j, &[x, y]) in cols.iter().enumerate() {
                let yy = (y + offset(i)).round_ties_even();
                let x = round(x).min(N - 1);
                let y = (yy as usize).min(N - 1);
                let k = if v { [x, y] } else { [y, x] };
                let pos = [i, j];
                let mut ok = (0.0..N as f64).contains(&yy)
                    && parent[[y, x]] != 0
                    && region.curve.is_none_or(|c| c.mask[k] == 0);
                edge[pos] = p.edge[k];
                ink[pos] = p.ink[k];
                core[pos] = p.centers[k];
                text[pos] = p.text[k];
                match band {
                    Band::Paper { free, .. } => {
                        ink[pos] = !free[[i, j + win.left]];
                        ok &= !ink[pos]
                    }
                    Band::Silhouette(m) => {
                        outside[pos] = m[[y, x]] == 0;
                        ok &= outside[pos]
                    }
                    Band::Ridge => {
                        ok &= (edge[pos] >= WEAK_EDGE
                            || !ink[pos] && (win.terminal || edge[pos] > 0.))
                            && y > R
                            && y < N - R
                            && y >= self.y
                            && y < self.y + self.h
                    }
                }
                allowed[pos] = ok;
            }
        }
        if !allowed[[row, 0]] || !allowed[[row, w - 1]] {
            return Ok(None);
        }
        if text.iter().any(|&p| p) {
            let free = &allowed & &text.mapv(|p| !p);
            if connects(&free, row)? {
                allowed = free
            }
        }
        let paper = ink.mapv(|p| !p);
        let clear = &allowed & &paper;
        let clearance = if connects(&clear, row)? {
            allowed = clear;
            Some(distance(&paper, 3)?)
        } else if !connects(&allowed, row)? {
            return Ok(None);
        } else {
            None
        };
        let foreground = if matches!(band, Band::Silhouette(_)) {
            Some(distance(&outside, 5)? / 2.)
        } else {
            None
        };
        let corridor = Corridor {
            allowed: allowed.view(),
            edge: edge.view(),
            ink: ink.view(),
            core: Some(core.view()),
            clearance: clearance.as_ref().map(|m| m.view()),
            foreground_distance: foreground.as_ref().map(|m| m.view()),
        };
        let Some(path) = corridor
            .route(row, sy.max(1.))
            .map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        Ok(simplify(&path, &allowed, sy.max(1.))?.map(|pts| {
            pts.into_iter()
                .map(|[x, y]| {
                    let [u, b] = cols[x as usize];
                    [u, b + offset(y as usize)]
                })
                .collect()
        }))
    }
}
