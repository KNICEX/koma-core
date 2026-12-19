//! Text-line cores and enclosed dialogue on the unscaled source.
use super::*;
use opencv::core::{Point, Point2f, Vec4i, Vector};
pub struct Text {
    pub ring: Ring,
    pub center: Pt,
    pub enclosed: bool,
    pub shape: Geometry,
}
impl Text {
    fn new(c: &Contour, scale: Pt, enclosed: bool) -> Result<Self> {
        let mut hull = Contour::new();
        imgproc::convex_hull_def(c, &mut hull)?;
        let ring: Ring = hull
            .iter()
            .map(|p| [p.x as f64 * scale[0], p.y as f64 * scale[1]])
            .collect();
        Ok(Self {
            center: center(&ring),
            shape: geometry::polygon(&ring)?,
            ring,
            enclosed,
        })
    }
}
fn lines(prob: &Array2<f32>) -> Result<Vec<Text>> {
    let mut contours = Vector::<Contour>::new();
    imgproc::find_contours_def(
        &mat(prob.mapv(|x| u8::from(x > 0.30)).view())?,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
    )?;
    let scale = scale_for(prob);
    let mut lines = vec![];
    for c in contours {
        let rect = imgproc::min_area_rect(&c)?;
        let (w, h) = (rect.size.width, rect.size.height);
        if w.min(h) < 3. || w.max(h) < 1.5 * w.min(h) {
            continue;
        }
        let mut corners = [Point2f::default(); 4];
        rect.points(&mut corners)?;
        let projected = corners.map(|p| {
            [
                (p.x as f64 * scale[0]).clamp(0., LAST),
                (p.y as f64 * scale[1]).clamp(0., LAST),
            ]
        });
        let (l, r) = bounds(&projected, 0);
        let (t, b) = bounds(&projected, 1);
        let near = if r - l <= b - t {
            l.min(LAST - r)
        } else {
            t.min(LAST - b)
        };
        if near < DEPTH as f64 {
            continue;
        }
        let shape = projected
            .iter()
            .map(|p| Point2f::new(p[0] as _, p[1] as _))
            .collect::<Vector<Point2f>>();
        let size = imgproc::min_area_rect(&shape)?.size;
        if size.width.min(size.height) >= DEPTH as f32 {
            continue;
        }
        let origin = |k: usize| {
            corners
                .iter()
                .map(|p| if k == 0 { p.x } else { p.y })
                .fold(f32::INFINITY, f32::min)
                .floor()
                .max(0.) as i32
        };
        let (x, y) = (origin(0), origin(1));
        let local = corners
            .iter()
            .map(|p| Point::new((p.x - x as f32) as i32, (p.y - y as f32) as i32))
            .collect::<Contour>();
        let size = imgproc::bounding_rect(&local)?;
        let crop = prob.slice(s![
            y as usize..(y as usize + size.height as usize + 1).min(prob.nrows()),
            x as usize..(x as usize + size.width as usize + 1).min(prob.ncols())
        ]);
        let mut mask =
            Mat::zeros(crop.nrows() as _, crop.ncols() as _, opencv::core::CV_8U)?.to_mat()?;
        imgproc::fill_poly_def(&mut mask, &local, opencv::core::Scalar::all(1.))?;
        if opencv::core::mean(&mat(crop)?, &mask)?[0] >= 0.60 {
            lines.push(Text::new(&c, scale, false)?)
        }
    }
    Ok(lines)
}
fn aligned(glyphs: &[[f64; 3]]) -> bool {
    glyphs.iter().any(|p| {
        (0..2).any(|k| {
            let s = p[2];
            let mut sides = [false; 2];
            for q in glyphs {
                let d = q[k] - p[k];
                if (0.65 * s..=1.5 * s).contains(&q[2])
                    && (q[1 - k] - p[1 - k]).abs() < 0.32 * s
                    && d.abs() > 0.5 * s
                    && d.abs() < 2. * s
                {
                    sides[usize::from(d > 0.)] = true
                }
            }
            sides == [true, true]
        })
    })
}
pub fn detect(prob: &Array2<f32>, image: &Array2<u8>) -> Result<Vec<Text>> {
    let lines = lines(prob)?;
    let scale = scale_for(image);
    let centers: Vec<_> = lines
        .iter()
        .map(|t| Point2f::new((t.center[0] / scale[0]) as _, (t.center[1] / scale[1]) as _))
        .collect();
    let mut contours = Vector::<Contour>::new();
    let mut links = Vector::<Vec4i>::new();
    imgproc::find_contours_with_hierarchy_def(
        &mat(image.mapv(|x| u8::from(x >= 210)).view())?,
        &mut contours,
        &mut links,
        imgproc::RETR_CCOMP,
        imgproc::CHAIN_APPROX_SIMPLE,
    )?;
    let unit = image.nrows().min(image.ncols()) as f64;
    let mut boxes = vec![];
    for (i, link) in links.iter().enumerate() {
        let mut child = link[2];
        if child < 0 {
            continue;
        }
        let c = contours.get(i)?;
        let b = imgproc::bounding_rect(&c)?;
        let size = b.width as f64 * b.height as f64;
        if (b.width.min(b.height) as f64) < 0.026 * unit || size > 0.15 * image.len() as f64 {
            continue;
        }
        let mut white = imgproc::contour_area_def(&c)?;
        if white < 0.45 * size {
            continue;
        }
        let mut glyphs = vec![];
        while child >= 0 {
            let part = contours.get(child as usize)?;
            white -= imgproc::contour_area_def(&part)?;
            let r = imgproc::bounding_rect(&part)?;
            let (a, b) = (r.width as f64, r.height as f64);
            if 0.007 * unit <= a.min(b)
                && a.max(b) <= 0.065 * unit
                && (0.4..=2.5).contains(&(a / b))
            {
                glyphs.push([r.x as f64 + a / 2., r.y as f64 + b / 2., a.max(b)])
            }
            child = links.get(child as usize)?[0];
        }
        if !(2..=200).contains(&glyphs.len()) {
            continue;
        }
        let mut hull = Contour::new();
        imgproc::convex_hull_def(&c, &mut hull)?;
        if white < 0.5 * imgproc::contour_area_def(&hull)? {
            continue;
        }
        let mut confirmed = aligned(&glyphs);
        if !confirmed {
            for &p in &centers {
                if imgproc::point_polygon_test(&c, p, false)? > 0. {
                    confirmed = true;
                    break;
                }
            }
        }
        if confirmed {
            boxes.push(Text::new(&c, scale, true)?)
        }
    }
    boxes.extend(lines);
    Ok(boxes)
}
