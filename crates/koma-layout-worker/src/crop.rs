//! Confirm at most one protrusion with the same U-Net at a closer scale.
use super::*;
use ndarray::Axis;
pub struct Curve {
    pub mask: Array2<u8>,
    pub anchor: Pt,
}
struct Candidate {
    v: bool,
    y: usize,
    step: isize,
    start: usize,
    rim: Vec<usize>,
    gain: f32,
}
fn gain(band: &Array2<f32>, start: usize, y: usize, rim: &[usize]) -> f32 {
    let mut sums = [0.; 3];
    for (i, &j) in rim.iter().enumerate() {
        let chord = round(
            rim[0] as f64
                + (rim[rim.len() - 1] as f64 - rim[0] as f64) * i as f64 / (rim.len() - 1) as f64,
        );
        for (k, r) in [j, chord, y].into_iter().enumerate() {
            sums[k] += band[[r, start + i]]
        }
    }
    (sums[0] - sums[1].max(sums[2])) / rim.len() as f32
}
fn candidate(edge: &Array2<f32>, gray: &Array2<u8>, pale: bool) -> Result<Option<Candidate>> {
    let mut best = None;
    for v in [false, true] {
        let e = oriented(edge, v);
        let pixels = oriented(gray, v);
        let avg = e.mean_axis(Axis(1)).unwrap();
        let lines = dilate(avg.insert_axis(Axis(1)).view(), 1, 13)?;
        let spans = runs(N, |i| lines[[i, 0]] > 0.5);
        if spans.is_empty() {
            continue;
        }
        let band = dilate(e, 1, 13)?;
        for (lo, hi) in spans {
            let y = (lo + hi) / 2;
            if !(128..N - 128).contains(&y) {
                continue;
            }
            let threshold = if pale {
                let mut row = pixels.row(y).to_vec();
                row.sort_unstable();
                let t = 0.7 * row[690] as f64 + 0.3 * row[691] as f64 - 15.;
                if t <= 210. {
                    continue;
                }
                t
            } else {
                210.
            };
            for step in [-1isize, 1] {
                let at = |d| (y as isize + step * d as isize) as usize;
                let ink = Array2::from_shape_fn((129, N), |(d, x)| {
                    (pixels[[at(d), x]] as f64) < threshold
                });
                let (labels, stats) = components(&ink, 8)?;
                for id in 1..stats.nrows() {
                    let s = stats.row(id);
                    if s[1] != 0 || s[3] == 129 || s[4] < 400 || s[2] < 32 {
                        continue;
                    }
                    let x = s[0] as usize;
                    let w = s[2] as usize;
                    let mut contact: Vec<_> = (x..x + w)
                        .filter(|&i| labels[[0, i]] == id as i32)
                        .map(|i| pixels[[y, i]])
                        .collect();
                    if contact.len() * 2 < w {
                        continue;
                    }
                    if pale {
                        contact.sort_unstable();
                        if contact[contact.len() / 2] < 210 {
                            continue;
                        }
                    }
                    let rim: Vec<_> = (x..x + w)
                        .map(|i| at((0..129).rfind(|&j| labels[[j, i]] == id as i32).unwrap()))
                        .collect();
                    let gain = gain(&band, x, y, &rim);
                    if gain > 0.2 && best.as_ref().is_none_or(|c: &Candidate| gain > c.gain) {
                        best = Some(Candidate {
                            v,
                            y,
                            step,
                            start: x,
                            rim,
                            gain,
                        })
                    }
                }
            }
        }
    }
    Ok(best)
}
pub fn confirm(
    edge: &Array2<f32>,
    gray: &Array2<u8>,
    image: &Array2<u8>,
    boxes: &[text::Text],
    predict: impl FnOnce([usize; 4], ArrayView2<'_, u8>) -> Result<Array2<f32>>,
) -> Result<Option<Curve>> {
    let c = match candidate(edge, gray, false)? {
        Some(c) => c,
        None => {
            let Some(c) = candidate(edge, gray, true)? else {
                return Ok(None);
            };
            c
        }
    };
    let Candidate {
        v,
        y,
        step,
        start,
        ref rim,
        ..
    } = c;
    let mut body = Array2::zeros((N, N));
    for (i, &j) in rim.iter().enumerate() {
        body.slice_mut(s![j.min(y)..=j.max(y), start + i]).fill(1)
    }
    let mut patch = dilate(body.view(), 5, 5)?;
    let back = (y as isize - 32 * step) as usize;
    patch
        .slice_mut(s![y.min(back)..=y.max(back), start..start + rim.len()])
        .fill(1);
    let mut protected = Array2::zeros((N, N));
    for t in boxes {
        convex(&mut protected, &t.ring)?
    }
    if oriented(&patch, v)
        .iter()
        .zip(&protected)
        .any(|(&a, &b)| a & b != 0)
    {
        return Ok(None);
    }
    let mid = start + (rim.len() - 1) / 2;
    let x0 = mid.saturating_sub(288).min(N - 576);
    let y0 = y.saturating_sub(230).min(N - 461);
    if start < x0 || start + rim.len() > x0 + 576 {
        return Ok(None);
    }
    let [a, b] = orient([x0 as f64, y0 as f64], v);
    let [u, w] = orient([(x0 + 576) as f64, (y0 + 461) as f64], v);
    let col = |x: f64| round(x * image.ncols() as f64 / N as f64);
    let row = |x: f64| round(x * image.nrows() as f64 / N as f64);
    let crop = image.slice(s![row(b)..row(w), col(a)..col(u)]);
    if crop.is_empty() {
        return Ok(None);
    }
    let local = grid(&predict([col(a), row(b), col(u), row(w)], crop)?)?;
    let band = dilate(
        array::<f32>(&resize(
            &mat(oriented(&local, v))?,
            576,
            461,
            imgproc::INTER_AREA,
        )?)?
        .view(),
        1,
        13,
    )?;
    if gain(
        &band,
        start - x0,
        y - y0,
        &rim.iter().map(|&r| r - y0).collect::<Vec<_>>(),
    ) <= 0.2
    {
        return Ok(None);
    }
    if let Some(extra) = c.outer(gray, edge, image, &patch)? {
        if extra
            .rim
            .iter()
            .all(|&(x, y)| (x0..x0 + 576).contains(&x) && (y0..y0 + 461).contains(&y))
            && !oriented(&extra.patch, v)
                .iter()
                .zip(&protected)
                .any(|(&a, &b)| a & b != 0)
            && c.extended_gain(&band, &extra.rim, x0, y0) > 0.2
        {
            patch = extra.patch
        }
    }
    Ok(Some(Curve {
        mask: oriented(&patch, v).as_standard_layout().into_owned(),
        anchor: orient([mid as f64, back as f64], v),
    }))
}

// Confirm detached outlines on both the page and local crop. Retain a thin
// guard outside the ink without attaching unrelated strokes across the gutter.
struct Outline {
    rim: Vec<(usize, usize)>,
    patch: Array2<u8>,
}
impl Candidate {
    fn extended_gain(
        &self,
        band: &Array2<f32>,
        rim: &[(usize, usize)],
        x0: usize,
        y0: usize,
    ) -> f32 {
        let original: Vec<_> = self.rim.iter().map(|y| y - y0).collect();
        let delta = gain(band, self.start - x0, self.y - y0, &original);
        let mut sum = 0.;
        for (i, &y) in self.rim.iter().enumerate() {
            let x = self.start + i;
            let k = rim.partition_point(|&(u, _)| u < x);
            if k == rim.len() || rim[k].0 != x {
                return 0.;
            }
            sum += band[[rim[k].1 - y0, x - x0]] - band[[y - y0, x - x0]];
        }
        delta + sum / self.rim.len() as f32
    }
    fn outer(
        &self,
        gray: &Array2<u8>,
        edge: &Array2<f32>,
        image: &Array2<u8>,
        patch: &Array2<u8>,
    ) -> Result<Option<Outline>> {
        let src = oriented(gray, self.v);
        let at = |d: usize| (self.y as isize + self.step * d as isize) as usize;
        let ink = Array2::from_shape_fn((129, N), |(d, x)| src[[at(d), x]] < 210);
        let (labels, stats) = components(&ink, 8)?;
        let left = self.start;
        let right = left + self.rim.len();
        let mut body = Array2::from_shape_fn(ink.dim(), |(d, x)| {
            (left..right).contains(&x) && d <= self.rim[x - left].abs_diff(self.y)
        });
        let dist = distance(&body.mapv(|b| !b), 5)?;
        let mut added = false;
        for id in 1..stats.nrows() {
            let s = stats.row(id);
            if s[1] != 0 || s[3] == 129 {
                continue;
            }
            let x = s[0] as usize;
            let end = x + s[2] as usize;
            if right.min(end).saturating_sub(left.max(x)) * 4 < self.rim.len() {
                continue;
            }
            let first = (x..end).find(|&j| labels[[0, j]] == id as i32).unwrap();
            let last = (x..end).rfind(|&j| labels[[0, j]] == id as i32).unwrap();
            if first < right && last >= left {
                continue;
            }
            let mut gaps = vec![];
            for d in 0..129 {
                for j in x.max(left)..end.min(right) {
                    if labels[[d, j]] == id as i32 {
                        gaps.push(dist[[d, j]])
                    }
                }
            }
            gaps.sort_by(f32::total_cmp);
            if gaps.is_empty()
                || gaps[gaps.len() - 1] * 3. > self.rim.len() as f32
                || gaps[gaps.len() / 2] + gaps[(gaps.len() - 1) / 2] > 16.
            {
                continue;
            }
            added = true;
            for (pos, &k) in labels.indexed_iter() {
                if k == id as i32 {
                    body[pos] = true
                }
            }
        }
        if !added {
            return Ok(None);
        }
        let band = dilate(oriented(edge, self.v), 1, 13)?;
        let first = body.row(0).iter().position(|&x| x).unwrap();
        let last = body.row(0).iter().rposition(|&x| x).unwrap();
        let mut rim = vec![];
        let mut silhouette = Array2::zeros((N, N));
        for x in 0..N {
            let Some(high) = (0..129).rfind(|&d| body[[d, x]]) else {
                continue;
            };
            let low = if (first..=last).contains(&x) {
                0
            } else {
                (0..=high).find(|&d| body[[d, x]]).unwrap()
            };
            rim.push((x, at(high)));
            for d in low..=high {
                silhouette[[at(d), x]] = 1
            }
        }
        if self.extended_gain(&band, &rim, 0, 0) <= 0.2 {
            return Ok(None);
        }
        let mut expanded = dilate(silhouette.view(), 7, 5)?;
        for ((d, x), &mark) in ink.indexed_iter() {
            if mark && !(left..right).contains(&x) {
                expanded[[at(d), x]] = 0
            }
        }
        expanded |= &dilate(silhouette.view(), 3, 3)?;
        expanded |= patch;
        let mut attached = vec![false; stats.nrows()];
        let mut base = attached.clone();
        for &k in labels.row(0) {
            base[k as usize] = true
        }
        for ((d, x), &k) in labels.indexed_iter() {
            let pos = [at(d), x];
            if k != 0 && expanded[pos] != 0 && patch[pos] == 0 {
                attached[k as usize] = true
            }
        }
        for ((d, x), &k) in labels.indexed_iter() {
            let pos = [at(d), x];
            if attached[k as usize]
                && (expanded[pos] == 0 || (!base[k as usize] && silhouette[pos] == 0))
            {
                return Ok(None);
            }
        }
        let source = oriented(image, self.v);
        let sx = source.ncols() as f64 / LAST;
        let sy = source.nrows() as f64 / LAST;
        let (a, b) = (rim[0].0, rim.last().unwrap().0);
        let l = (0..a).rfind(|&x| band[[self.y, x]] >= 0.75);
        let r = (b + 1..N).find(|&x| band[[self.y, x]] >= 0.75);
        if let (Some(l), Some(r)) = (l, r) {
            let y = round(self.y as f64 * sy);
            let depth = rim.iter().map(|(_, v)| v.abs_diff(self.y)).max().unwrap();
            let h = round(at(depth) as f64 * sy).abs_diff(y);
            if h > 0 && y < source.nrows() {
                let strip = Array2::from_shape_fn((h, source.ncols()), |(d, x)| {
                    source[[(y as isize + self.step * d as isize) as usize, x]] < 210
                });
                let (ids, stat) = components(&strip, 8)?;
                let mut side = vec![0; N];
                for &k in ids.slice(s![0, round(l as f64 * sx)..round(r as f64 * sx)]) {
                    if k == 0 {
                        continue;
                    }
                    let s = stat.row(k as usize);
                    let x = s[0] as usize;
                    let end = x + s[2] as usize;
                    if s[3] as usize == h
                        || s[3] as f64 <= sy
                        || s[2] as f64 > rim.len() as f64 * sx
                        || (x as f64 <= b as f64 * sx && end as f64 > a as f64 * sx)
                    {
                        continue;
                    }
                    for j in x..end {
                        let u = round(j as f64 / sx);
                        if let Some(d) = (0..h).rfind(|&d| ids[[d, j]] == k) {
                            side[u] = side[u].max(round(d as f64 / sy))
                        }
                    }
                }
                let mut mark = Array2::zeros((N, N));
                let mut any = false;
                for (x, &d) in side.iter().enumerate() {
                    if d > 0 {
                        any = true;
                        for i in 0..=d {
                            mark[[at(i), x]] = 1
                        }
                    }
                }
                if any {
                    let mut outer = vec![];
                    for (x, &depth) in side.iter().enumerate() {
                        if let Ok(i) = rim.binary_search_by_key(&x, |p| p.0) {
                            outer.push(rim[i])
                        } else if depth > 0 {
                            outer.push((x, at(depth)))
                        }
                    }
                    let mut sums = [0f32; 3];
                    for (i, &(x, y)) in outer.iter().enumerate() {
                        let line = round(
                            outer[0].1 as f64
                                + (outer.last().unwrap().1 as f64 - outer[0].1 as f64) * i as f64
                                    / (outer.len() - 1) as f64,
                        );
                        for (k, row) in [y, line, self.y].into_iter().enumerate() {
                            sums[k] += band[[row, x]]
                        }
                    }
                    if sums[0] - sums[1].max(sums[2]) > 0.2 * outer.len() as f32 {
                        rim = outer;
                        expanded |= &dilate(mark.view(), 7, 5)?
                    }
                }
            }
        }
        Ok(Some(Outline {
            rim,
            patch: expanded,
        }))
    }
}
