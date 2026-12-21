//! Build page evidence once and recursively commit complete subtrees.
use super::*;
use crate::reading_order::Tree;
impl<'a> Page<'a> {
    pub fn new(
        image: &'a Array2<u8>,
        gray: &'a Array2<u8>,
        raw: &Array2<f32>,
        center: &Array2<f32>,
        boxes: &'a [text::Text],
        curve: Option<&'a crop::Curve>,
        threshold: f64,
    ) -> Result<Self> {
        let edge = raw.mapv(|x| if x >= threshold as f32 { x } else { 0. });
        let mut text = Array2::zeros((N, N));
        for t in boxes {
            convex(&mut text, &t.ring)?
        }
        let margin = [255u8, 0].into_iter().find(|tone| {
            gray.indexed_iter()
                .filter(|&((y, x), &p)| {
                    (x == 0 || x == N - 1 || y == 0 || y == N - 1) && p.abs_diff(*tone) <= 35
                })
                .count()
                > 2 * N - 2
        });
        let nearby = [dilate(edge.view(), 1, 17)?, dilate(edge.t(), 1, 17)?];
        let directions = directions::hough(&edge)?;
        Ok(Self {
            image,
            gray,
            edge,
            ink: gray.mapv(|p| p < 220),
            centers: center.mapv(|p| p > 0.32),
            text: text.mapv(|p| p != 0),
            boxes,
            curve,
            scale: [image.ncols() as f64 / LAST, image.nrows() as f64 / LAST],
            margin,
            spans: Default::default(),
            nearby,
            directions,
        })
    }
    pub fn decode(&self, events: &Trace) -> Result<(Vec<Ring>, Tree)> {
        if !self.ink.iter().any(|&x| x) {
            return Ok((vec![], Tree::Empty));
        }
        self.visit(&rect([0., 0.], [LAST, LAST])?, &[], "R", events, 50)
    }
    fn visit(
        &self,
        shape: &Geometry,
        knots: &[Pt],
        path: &str,
        events: &Trace,
        depth: usize,
    ) -> Result<(Vec<Ring>, Tree)> {
        let r = Region::new(self, shape)?;
        let axes = r.axes()?;
        events.begin(path, &r)?;
        if !axes.is_empty() {
            let result = search::subdivide(
                self.curve.is_none(),
                |phase| {
                    let cut = r.select(&axes, phase, path, events)?;
                    Ok::<_, anyhow::Error>(cut.map(|c| (c.quality, c)))
                },
                |cut| {
                    ensure!(depth > 0, "invalid partition depth");
                    let axis = &axes[cut.axis];
                    let mark = events.selected(path, &cut, axis.v);
                    let mut next = knots.to_vec();
                    next.extend_from_slice(&cut.points[1..cut.points.len() - 1]);
                    let child = |i: usize| {
                        self.visit(
                            &cut.parts[i],
                            &next,
                            &format!("{path}.{i}"),
                            events,
                            depth - 1,
                        )
                    };
                    let (mut rings, first) = child(0)?;
                    let (other, second) = child(1)?;
                    rings.extend(other);
                    let Some(joined) = join(rings, self.scale)? else {
                        events.rollback(path, mark);
                        return Ok(None);
                    };
                    // split() puts the left or upper face first. Commit the
                    // hierarchy only after both projected faces have passed.
                    let children = Box::new([first, second]);
                    let tree = if axis.v {
                        Tree::Columns(children)
                    } else {
                        let y = |x| axis.y as f64 + cut.line.at(x);
                        Tree::Rows([y(0.), y((axis.w - 1) as f64)], children)
                    };
                    Ok(Some((joined, tree)))
                },
            )?;
            if let Some(out) = result {
                return Ok(out);
            }
        }
        Ok((vec![trim(shape, r.bounds, knots)?], Tree::Leaf))
    }
}
