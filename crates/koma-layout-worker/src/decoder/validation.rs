//! Check paths against artwork, text and geometry before accepting a cut.
use super::*;
use geos::{CoordSeq, GeometryTypes};
#[derive(Serialize, Copy, Clone)]
#[serde(rename_all = "snake_case")]
pub(super) enum Rejection {
    BlockedSpan,
    CaptionEdge,
    CenterArea,
    ContentRisk,
    InkArea,
    InvalidPath,
    NoAlignedFrame,
    NoSourceFrame,
    RequiresFit,
    Text,
    WeakRidge,
}
impl Region<'_> {
    pub(super) fn validate(
        &self,
        a: &Axis,
        index: usize,
        l: Line,
        path: &str,
        events: &Trace,
    ) -> Result<(Option<Cut>, bool)> {
        let mid = l.at((a.w - 1) as f64 / 2.);
        let mut best: Option<Cut> = None;
        let mut fit = false;
        if mid.min(a.h as f64 - mid) < DEPTH as f64 {
            return Ok((None, false));
        }
        let routes = a.routes(self, l)?;
        if routes.is_empty() {
            events.blocked(path, a.v, l.offset);
        }
        for route in routes {
            let result = self.evaluate(a, index, &route)?;
            events.candidate(path, result.as_ref().err().copied(), a.v, &route);
            match result {
                Ok(c) if best.as_ref().is_none_or(|b| c.quality > b.quality) => best = Some(c),
                Err(Rejection::RequiresFit) => fit = true,
                _ => {}
            }
        }
        Ok((best, fit))
    }
    fn evaluate(
        &self,
        a: &Axis,
        index: usize,
        route: &Route,
    ) -> Result<std::result::Result<Cut, Rejection>> {
        let l = route.line;
        let points = &route.points;
        let straight = points.len() == 2;
        if l.kind == Ridge && l.support < MIN_FRAME_SUPPORT {
            return Ok(Err(Rejection::WeakRidge));
        }
        let arc = if !straight || l.slope != 0. {
            Some(
                Geometry::create_line_string(CoordSeq::new_from_vec(points)?)?
                    .intersection(self.shape)?,
            )
        } else {
            None
        };
        for t in &self.boxes {
            if !straight {
                if arc.as_ref().unwrap().intersects(&t.shape)? {
                    return Ok(Err(Rejection::Text));
                }
                continue;
            }
            if l.kind == Margin {
                let (lo, hi) = bounds(&t.ring, a.v as usize);
                let (start, end) = a.src.span(self.page, a.v);
                if hi < start as f64 || lo >= end as f64 {
                    continue;
                }
            }
            if a.crosses(t, l, !matches!(l.kind, Blank | Frame | Interrupted)) {
                return Ok(Err(Rejection::Text));
            }
            if t.enclosed && l.kind == Frame {
                let (lo, hi) = range(
                    t.ring
                        .iter()
                        .filter(|&&p| a.distance(p, l).abs() <= R as f64)
                        .map(|p| p[a.v as usize]),
                );
                if hi - lo >= MIN_FRAME_SUPPORT * a.w as f64 {
                    return Ok(Err(Rejection::CaptionEdge));
                }
            }
        }
        let Some(parts) = split(self.shape, points, a.v)? else {
            return Ok(Err(Rejection::InvalidPath));
        };
        let local = |p: &Pt| {
            let [x, y] = orient(*p, a.v);
            [x - a.x as f64, y - a.y as f64]
        };
        let above = mask(
            (a.h, a.w),
            &vertices(&parts[0])?.iter().map(local).collect::<Ring>(),
            true,
        )?;
        let path: Ring = points.iter().map(local).collect();
        let stroke = mask((a.h, a.w), &path, false)?;
        let region = scoring::Region {
            page_edge: oriented(&self.page.edge, a.v),
            origin: (a.x, a.y),
            visible: a.visible.view(),
            ink: a.foreground(l.tone).view(),
            core: a.core.view(),
            weak_edge: WEAK_EDGE,
            radius: R,
        };
        let kind = match l.kind {
            Blank | Interrupted | Margin | SourceGap => scoring::Support::Gutter,
            Ridge => scoring::Support::Ridge,
            _ => scoring::Support::Frame,
        };
        let baseline = scoring::Baseline {
            kind,
            offset: l.offset,
            slope: l.slope,
            support: l.support,
        };
        let pts = ArrayView2::from_shape((path.len(), 2), path.as_flattened())?;
        let metrics = region
            .measure(&baseline, pts, above.view(), stroke.view(), route.exposure)
            .map_err(anyhow::Error::msg)?;
        if metrics.smaller_ink < 300 {
            return Ok(Err(Rejection::InkArea));
        }
        if metrics.smaller_core < 240 {
            return Ok(Err(Rejection::CenterArea));
        }
        if matches!(l.kind, Frame | Fitted | SourceGap | Center) && !a.aligned(l) {
            return Ok(Err(Rejection::NoAlignedFrame));
        }
        if l.kind == Frame && !a.source_frame(l, None) {
            return Ok(Err(Rejection::RequiresFit));
        }
        if l.kind == Ridge
            && ![0., -1., 1.].into_iter().any(|d| {
                (d == 0. || route.exposed.is_some())
                    && a.source_frame(
                        Line {
                            offset: l.offset + d,
                            ..l
                        },
                        route.exposed.as_ref(),
                    )
            })
        {
            return Ok(Err(Rejection::NoSourceFrame));
        }
        if straight && l.slope != 0. && matches!(l.kind, Fitted | Frame) {
            let arc = arc.unwrap();
            let clear = arc.geometry_type()? == GeometryTypes::LineString
                && a.src.clear(
                    &coords(&arc)?
                        .into_iter()
                        .map(|p| orient(p, a.v))
                        .collect::<Ring>(),
                );
            if !clear {
                if l.kind == Fitted {
                    return Ok(Err(Rejection::BlockedSpan));
                }
                for (tone, f) in a.fits(l, false, false)? {
                    if f.blocked
                        && (0..a.w).all(|x| {
                            let y = round(l.at(x as f64));
                            y < a.h && (!a.visible[[y, x]] || !a.foreground(Some(tone))[[y, x]])
                        })
                    {
                        return Ok(Err(Rejection::RequiresFit));
                    }
                }
            }
        }
        if straight && l.kind == Frame && metrics.quality < 0.30 && metrics.unsupported_core > 0. {
            return Ok(Err(Rejection::ContentRisk));
        }
        Ok(Ok(Cut {
            parts,
            points: points.clone(),
            quality: metrics.quality,
            line: l,
            axis: index,
        }))
    }
}
