//! Evaluate a proposed split in the coordinate system of its separator.
use ndarray::{ArrayView2, Zip};

pub enum Support {
    Gutter, // Measured on the rims, even if the path crosses blank paper.
    Ridge,  // The measured support already accounts for the extra length.
    Frame,
}

pub struct Baseline {
    pub offset: f64,
    pub slope: f64,
    pub support: f64,
    pub kind: Support,
}

pub struct Region<'a> {
    pub page_edge: ArrayView2<'a, f32>,
    pub origin: (usize, usize),
    pub visible: ArrayView2<'a, bool>,
    pub ink: ArrayView2<'a, bool>,
    pub core: ArrayView2<'a, bool>,
    pub weak_edge: f32,
    pub radius: usize,
}

#[derive(Default, Debug)]
pub struct Metrics {
    pub edge_support: f64,
    pub ink_fraction: f64,
    pub center_fraction: f64,
    pub extra_length: f64,
    pub max_deviation: f64,
    pub smaller_ink: usize,
    pub smaller_core: usize,
    pub unsupported_core: f64,
    pub exposure: f64,
    pub quality: f64,
}

impl Metrics {
    fn quality(&self, line: &Baseline, width: usize) -> f64 {
        let detour = self.extra_length / width as f64;
        let blended = 0.75 * self.edge_support + 0.25 * line.support;
        let support = match line.kind {
            Support::Gutter => line.support - detour,
            Support::Ridge => blended,
            Support::Frame => blended - detour,
        };
        let damage = 0.12 * self.ink_fraction
            + 0.25 * self.center_fraction * (1.0 - self.edge_support)
            + 0.38 * self.exposure
            + 4.0 * self.unsupported_core;
        support - damage
    }
}

// Keep the eight-lane pairwise reduction used for contiguous NumPy samples.
// Small differences here can reorder equally supported cuts.
fn pairwise_sum<T>(values: &[T]) -> T
where
    T: Copy + Default + std::ops::Add<Output = T>,
{
    if values.len() > 128 {
        let mid = values.len() / 16 * 8;
        return pairwise_sum(&values[..mid]) + pairwise_sum(&values[mid..]);
    }
    let mut lanes = [T::default(); 8];
    let (chunks, remainder) = values.as_chunks::<8>();
    for chunk in chunks {
        for (sum, &value) in lanes.iter_mut().zip(chunk) {
            *sum = *sum + value;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let total = ((a + b) + (c + d)) + ((e + f) + (g + h));
    remainder.iter().fold(total, |sum, &v| sum + v)
}

impl Region<'_> {
    pub fn measure(
        &self,
        line: &Baseline,
        points: ArrayView2<f64>,
        above: ArrayView2<u8>,
        stroke: ArrayView2<u8>,
        exposure: f64,
    ) -> Result<Metrics, &'static str> {
        let (left, top) = self.origin;
        let (h, w) = self.visible.dim();
        if h == 0
            || w == 0
            || [above.dim(), stroke.dim(), self.ink.dim(), self.core.dim()]
                .iter()
                .any(|&s| s != (h, w))
            || left.saturating_add(w) > self.page_edge.ncols()
            || top.saturating_add(h) > self.page_edge.nrows()
            || points.ncols() != 2
            || points.nrows() < 2
        {
            return Err("invalid path geometry or region layers");
        }
        let mut m = Metrics {
            exposure,
            ..Metrics::default()
        };
        let distance = |a: usize, b: usize| {
            let dx = points[[a, 0]] - points[[b, 0]];
            let dy = points[[a, 1]] - points[[b, 1]];
            (dx * dx + dy * dy).sqrt()
        };
        let lengths: Vec<_> = (1..points.nrows()).map(|i| distance(i - 1, i)).collect();
        m.extra_length = pairwise_sum(&lengths) - distance(0, points.nrows() - 1);
        for p in points.rows() {
            m.max_deviation = m
                .max_deviation
                .max((p[1] - line.offset - line.slope * p[0]).abs());
        }

        let mut ink_side = [0usize; 2];
        let mut core_side = [0usize; 2];
        Zip::from(above)
            .and(self.ink)
            .and(self.core)
            .for_each(|&v, &ink, &core| {
                let side = usize::from(v != 0);
                ink_side[side] += usize::from(ink);
                core_side[side] += usize::from(core);
            });
        m.smaller_ink = ink_side[0].min(ink_side[1]);
        m.smaller_core = core_side[0].min(core_side[1]);

        let mut edges = Vec::with_capacity(w);
        for ((y, x), &on) in stroke.indexed_iter() {
            if on == 0 || !self.visible[[y, x]] {
                continue;
            }
            let ink = self.ink[[y, x]];
            let core = self.core[[y, x]];
            let (u, v) = (left + x, top + y);
            let edge = self.page_edge[[v, u]];
            edges.push(edge);
            m.ink_fraction += f64::from(ink);
            m.center_fraction += f64::from(core);
            if ink && core && edge < self.weak_edge {
                // Check only vulnerable pixels, along the normal and across
                // the region boundary as in the page-wide dilation.
                let lo = v.saturating_sub(self.radius);
                let hi = v
                    .saturating_add(self.radius)
                    .min(self.page_edge.nrows() - 1);
                if (lo..=hi).all(|r| self.page_edge[[r, u]] < self.weak_edge) {
                    m.unsupported_core += 1.;
                }
            }
        }
        let count = edges.len().max(1) as f64;
        m.edge_support = f64::from(pairwise_sum(&edges)) / count;
        m.ink_fraction /= count;
        m.center_fraction /= count;
        m.unsupported_core /= count;
        m.quality = m.quality(line, w);
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn weak_crossings_use_page_context_beyond_the_region() {
        let edge = array![[0., 1., 0., 0.], [0., 0., 0., 0.5], [0., 0., 0., 0.]];
        let visible = array![[true, true, true], [false, false, false]];
        let ink = array![[true, true, false], [true, false, true]];
        let core = array![[true, true, true], [false, false, true]];
        let above = array![[1, 1, 1], [0, 0, 0]];
        let stroke = array![[1, 1, 1], [0, 0, 1]];
        let points = array![[0., 0.], [2., 0.]];
        let region = Region {
            page_edge: edge.view(),
            origin: (1, 1),
            visible: visible.view(),
            ink: ink.view(),
            core: core.view(),
            radius: 1,
            weak_edge: 0.25,
        };
        let line = Baseline {
            offset: 0.,
            slope: 0.,
            support: 1.,
            kind: Support::Gutter,
        };
        let m = region
            .measure(&line, points.view(), above.view(), stroke.view(), 0.)
            .unwrap();
        assert_eq!(m.smaller_ink, 2);
        assert_eq!(m.smaller_core, 1);
        assert_eq!(m.edge_support, 0.5 / 3.);
        assert_eq!(m.unsupported_core, 1. / 3.);
        assert_eq!(m.ink_fraction, 2. / 3.);
        assert_eq!(m.center_fraction, 1.);
    }

    #[test]
    fn ridge_does_not_pay_twice_for_a_detour() {
        let m = Metrics {
            extra_length: 10.,
            edge_support: 0.5,
            ..Metrics::default()
        };
        let mut line = Baseline {
            support: 1.,
            offset: 0.,
            slope: 0.,
            kind: Support::Gutter,
        };
        assert_eq!(m.quality(&line, 100), 0.9);
        line.kind = Support::Ridge;
        assert_eq!(m.quality(&line, 100), 0.625);
        line.kind = Support::Frame;
        assert_eq!(m.quality(&line, 100), 0.525);
    }
}
