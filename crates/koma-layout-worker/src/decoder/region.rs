//! Restrict page evidence to a polygon and expose both orientations.
use super::*;
impl<'a> Region<'a> {
    pub(super) fn new(page: &'a Page, shape: &'a Geometry) -> Result<Self> {
        let ring = vertices(shape)?
            .iter()
            .map(|p| p.map(|x| x as f32 as f64))
            .collect::<Ring>();
        let mask = mask((N, N), &ring, true)?;
        let mut lo = [N, N];
        let mut hi = [0, 0];
        for ((y, x), &k) in mask.indexed_iter() {
            if k != 0 && page.ink[[y, x]] {
                lo[0] = lo[0].min(x);
                lo[1] = lo[1].min(y);
                hi[0] = hi[0].max(x + 1);
                hi[1] = hi[1].max(y + 1)
            }
        }
        let bounds = if hi[0] == 0 {
            [0; 4]
        } else {
            [lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]]
        };
        let mut boxes = vec![];
        for b in page.boxes {
            if shape.covers(&point(b.center)?)? {
                boxes.push(b)
            }
        }
        let curve = page
            .curve
            .filter(|c| c.mask.iter().zip(&mask).all(|(&p, &m)| p == 0 || m != 0));
        Ok(Self {
            page,
            shape,
            mask,
            boxes,
            curve,
            bounds,
        })
    }
    pub(super) fn axes(&self) -> Result<Vec<Axis<'_>>> {
        let [x, y, w, h] = self.bounds;
        let mut axes = vec![];
        for v in [false, true] {
            let (x, y, w, h) = if v { (y, x, h, w) } else { (x, y, w, h) };
            if h < 2 * DEPTH || w == 0 {
                continue;
            }
            let axis = Axis::new(self, v, x, y, w, h)?;
            if axis.core.iter().filter(|&&p| p).count() < 480
                || axis.ink.iter().filter(|&&p| p).count() < 600
            {
                break;
            }
            axes.push(axis)
        }
        Ok(axes)
    }
}
impl<'a> Axis<'a> {
    pub(super) fn new(
        r: &'a Region,
        v: bool,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) -> Result<Self> {
        let p = r.page;
        let roi = s![y..y + h, x..x + w];
        let valid = oriented(&r.mask, v).slice(roi).mapv(|m| m != 0);
        let visible = if let Some(c) = p.curve {
            &valid & &oriented(&c.mask, v).slice(roi).mapv(|k| k == 0)
        } else {
            valid.clone()
        };
        let edge = oriented(&p.edge, v).slice_move(roi);
        let ink = &valid & &oriented(&p.ink, v).slice(roi);
        let light = &valid & &oriented(p.gray, v).slice(roi).mapv(|x| x > 35);
        let core = &valid & &oriented(&p.centers, v).slice(roi);
        let (dark, bright) = profiles::densities(valid.view(), ink.view(), light.view())
            .map_err(anyhow::Error::msg)?;
        let bands = Bands::new(dark, bright, p.margin, 4);
        let raw = profiles::edge_profile(edge, visible.view()).map_err(anyhow::Error::msg)?;
        let mut a = Self {
            v,
            x,
            y,
            w,
            h,
            ink,
            light,
            edge,
            core,
            visible,
            raw,
            bands,
            src: SourceView::new(p, v),
            reserved: vec![],
            passages: vec![],
        };
        if !r.boxes.is_empty() {
            a.reserve(r)?
        }
        Ok(a)
    }
    pub fn distance(&self, p: Pt, l: Line) -> f64 {
        let [x, y] = orient(p, self.v);
        y - self.y as f64 - l.at(x - self.x as f64)
    }
    pub fn crosses(&self, t: &text::Text, l: Line, exact: bool) -> bool {
        let (a, b) = range(t.ring.iter().map(|&p| self.distance(p, l)));
        (exact && a < 0. && b > 0.) || (a <= -1. && b >= 1.)
    }
    pub fn foreground(&self, tone: Option<u8>) -> &Array2<bool> {
        if tone == Some(0) {
            &self.light
        } else {
            &self.ink
        }
    }
    pub(super) fn blocks(&self, i: usize) -> bool {
        self.reserved
            .iter()
            .any(|&(a, b)| (a..b).contains(&(i as isize)))
    }
    pub fn aligned(&self, l: Line) -> bool {
        Grid::new(self.edge, self.visible.view())
            .unwrap()
            .aligned(l.offset, l.slope, R)
    }
    pub fn gaps(&self) -> Result<Vec<bool>> {
        let mut gaps: Vec<_> = (0..self.h)
            .map(|i| self.raw[i] >= MIN_FRAME_SUPPORT && !self.core.row(i).iter().any(|&p| p))
            .collect();
        if gaps.contains(&true) {
            let (_, stats) = components(&self.core, 8)?;
            let cores: Vec<_> = stats
                .rows()
                .into_iter()
                .skip(1)
                .filter(|row| row[4] >= 240)
                .collect();
            if cores.len() < 2 {
                gaps.fill(false)
            } else {
                gaps[..cores.iter().map(|r| (r[1] + r[3]) as usize).min().unwrap()].fill(false);
                gaps[cores.iter().map(|r| r[1] as usize).max().unwrap()..].fill(false);
            }
        }
        Ok(gaps)
    }
}
