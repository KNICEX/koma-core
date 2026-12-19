//! Keep the same divider on both faces. Node touching rings before rounding.
use super::*;
use geos::{CoordSeq, GeometryTypes};

pub fn polygon(points: &[Pt]) -> Result<Geometry> {
    let mut ring = points.to_vec();
    ring.push(points[0]);
    Ok(Geometry::create_polygon(
        Geometry::create_linear_ring(CoordSeq::new_from_vec(&ring)?)?,
        vec![],
    )?)
}
pub fn rect([x, y]: Pt, [u, v]: Pt) -> Result<Geometry> {
    polygon(&[[u, y], [u, v], [x, v], [x, y]])
}
pub fn point(p: Pt) -> Result<Geometry> {
    Ok(Geometry::create_point(CoordSeq::new_from_vec(&[p])?)?)
}
pub fn coords(g: &impl Geom) -> Result<Ring> {
    let seq = g.get_coord_seq()?;
    (0..seq.size()?)
        .map(|i| Ok([seq.get_x(i)?, seq.get_y(i)?]))
        .collect()
}
pub fn vertices(g: &Geometry) -> Result<Ring> {
    let mut r = coords(&g.get_exterior_ring()?)?;
    r.pop();
    Ok(r)
}
fn face(g: &Geometry) -> Result<bool> {
    Ok(g.geometry_type()? == GeometryTypes::Polygon
        && !g.is_empty()?
        && g.get_num_interior_rings()? == 0
        && g.area()? > 0.)
}
pub fn split(parent: &Geometry, path: &[Pt], v: bool) -> Result<Option<[Geometry; 2]>> {
    let arc = Geometry::create_line_string(CoordSeq::new_from_vec(path)?)?;
    if !arc.is_simple()? {
        return Ok(None);
    }
    for &p in &path[1..path.len() - 1] {
        if !parent.covers(&point(p)?)? {
            return Ok(None);
        }
    }
    let mut cap = path.to_vec();
    let k = usize::from(!v);
    let far = bounds(path, k).0.min(0.) - 1.;
    for mut p in [*path.last().unwrap(), path[0]] {
        p[k] = far;
        cap.push(p)
    }
    let side = polygon(&cap)?;
    if !side.is_valid()? {
        return Ok(None);
    }
    let pieces = [parent.intersection(&side)?, parent.difference(&side)?];
    for p in &pieces {
        if !face(p)? || p.area()? < 0.02 * (N * N) as f64 {
            return Ok(None);
        }
    }
    Ok(Some(pieces))
}
pub fn trim(parent: &Geometry, b: [usize; 4], knots: &[Pt]) -> Result<Ring> {
    let mut lo = [b[0] as f64 - 6., b[1] as f64 - 6.];
    let mut hi = [(b[0] + b[2] + 5) as f64, (b[1] + b[3] + 5) as f64];
    for &p in knots {
        if parent.intersects(&point(p)?)? {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k] - 1.);
                hi[k] = hi[k].max(p[k] + 1.)
            }
        }
    }
    let clipped = parent.intersection(&rect(lo, hi)?)?;
    vertices(if face(&clipped)? { &clipped } else { parent })
}
pub fn project(points: &[Pt], scale: Pt) -> Ring {
    let mut out: Ring = points
        .iter()
        .map(|p| std::array::from_fn(|i| ((p[i] as f32 as f64) * scale[i]).round_ties_even()))
        .collect();
    out.dedup();
    if out.len() > 1 && out.first() == out.last() {
        out.remove(0);
    }
    out
}
pub fn join(faces: Vec<Ring>, scale: Pt) -> Result<Option<Vec<Ring>>> {
    let nodes = Geometry::create_multipoint(
        faces
            .iter()
            .flatten()
            .map(|&p| point(p))
            .collect::<Result<Vec<_>>>()?,
    )?;
    let mut rings = vec![];
    for face in faces {
        rings.push(vertices(&polygon(&face)?.snap(&nodes, 1e-6)?)?)
    }
    for rounded in [false, true] {
        let mut checked: Vec<Geometry> = vec![];
        for ring in &rings {
            let r = if rounded {
                project(ring, scale)
            } else {
                ring.iter().map(|p| p.map(|x| x as f32 as f64)).collect()
            };
            if r.len() < 3 {
                return Ok(None);
            }
            let shape = polygon(&r)?;
            if !shape.is_valid()? || shape.area()? <= 0. {
                return Ok(None);
            }
            for other in &checked {
                if other.intersection(&shape)?.area()? > 0. {
                    return Ok(None);
                }
            }
            checked.push(shape);
        }
    }
    Ok(Some(rings))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_split_nodes_both_sides_of_a_shared_edge() -> Result<()> {
        let page = rect([0., 0.], [LAST, LAST])?;
        let [top, bottom] = split(&page, &[[0., 333.], [LAST, 333.]], false)?.unwrap();
        let [left, right] = split(&bottom, &[[385., 333.], [385., LAST]], true)?.unwrap();
        let rings = join(
            vec![vertices(&top)?, vertices(&left)?, vertices(&right)?],
            [1.5, 2.],
        )?
        .unwrap();
        for ring in rings {
            assert!(project(&ring, [1.5, 2.]).contains(&[578., 666.]));
        }
        Ok(())
    }

    #[test]
    fn reject_overlap_and_collapsed_projection() -> Result<()> {
        let a = vertices(&rect([0., 0.], [10., 10.])?)?;
        let b = vertices(&rect([9., 0.], [20., 10.])?)?;
        assert!(join(vec![a.clone(), b], [1., 1.])?.is_none());
        assert!(join(vec![a], [0.01, 1.])?.is_none());
        Ok(())
    }

    #[test]
    fn reject_detour_that_leaves_parent() -> Result<()> {
        let page = rect([0., 0.], [LAST, LAST])?;
        assert!(split(&page, &[[0., 330.], [400., -1.], [LAST, 330.]], false)?.is_none());
        Ok(())
    }
}
