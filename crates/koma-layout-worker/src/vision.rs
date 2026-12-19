//! Raster operations in page or oriented local coordinates.
use super::*;
use opencv::core::{self, DataType, Point, Scalar, Size, Vector};
pub type Contour = Vector<Point>;
pub fn mat<T: DataType + Copy>(a: ArrayView2<T>) -> Result<Mat> {
    let buf = a.as_standard_layout();
    Ok(
        Mat::new_rows_cols_with_data(a.nrows() as i32, a.ncols() as i32, buf.as_slice().unwrap())?
            .try_clone()?,
    )
}
pub fn array<T: DataType + Copy>(m: &Mat) -> Result<Array2<T>> {
    Ok(Array2::from_shape_vec(
        (m.rows() as usize, m.cols() as usize),
        m.data_typed::<T>()?.to_vec(),
    )?)
}
pub fn resize(m: &Mat, w: usize, h: usize, interp: i32) -> Result<Mat> {
    let mut dst = Mat::default();
    imgproc::resize(m, &mut dst, Size::new(w as _, h as _), 0., 0., interp)?;
    Ok(dst)
}
pub fn filter<T: DataType + Copy>(a: ArrayView2<T>, w: i32, h: i32, op: i32) -> Result<Array2<T>> {
    let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(w, h))?;
    let mut out = Mat::default();
    imgproc::morphology_ex_def(&mat(a)?, &mut out, op, &kernel)?;
    array(&out)
}
pub fn dilate<T: DataType + Copy>(a: ArrayView2<T>, w: i32, h: i32) -> Result<Array2<T>> {
    filter(a, w, h, imgproc::MORPH_DILATE)
}
pub fn distance(a: &Array2<bool>, size: i32) -> Result<Array2<f32>> {
    let mut out = Mat::default();
    imgproc::distance_transform_def(
        &mat(a.mapv(u8::from).view())?,
        &mut out,
        imgproc::DIST_L2,
        size,
    )?;
    array(&out)
}
pub fn components(mask: &Array2<bool>, connect: i32) -> Result<(Array2<i32>, Array2<i32>)> {
    let (mut labels, mut stats) = (Mat::default(), Mat::default());
    imgproc::connected_components_with_stats(
        &mat(mask.mapv(u8::from).view())?,
        &mut labels,
        &mut stats,
        &mut Mat::default(),
        connect,
        core::CV_32S,
    )?;
    Ok((array(&labels)?, array(&stats)?))
}
pub fn contour(points: &[Pt]) -> Contour {
    points
        .iter()
        .map(|&[x, y]| Point::new(x.round_ties_even() as _, y.round_ties_even() as _))
        .collect()
}
pub fn paint(
    pixels: &mut Array2<u8>,
    points: &[Pt],
    solid: bool,
    closed: bool,
    color: f64,
    width: i32,
) -> Result<()> {
    let mut out = Mat::new_rows_cols_with_data_mut(
        pixels.nrows() as _,
        pixels.ncols() as _,
        pixels.as_slice_mut().unwrap(),
    )?;
    let path = contour(points);
    if solid {
        imgproc::fill_poly_def(&mut out, &path, Scalar::all(color))?;
    } else {
        imgproc::polylines(
            &mut out,
            &path,
            closed,
            Scalar::all(color),
            width,
            imgproc::LINE_8,
            0,
        )?;
    }
    Ok(())
}
pub fn mask(dim: (usize, usize), points: &[Pt], fill: bool) -> Result<Array2<u8>> {
    let mut output = Array2::zeros(dim);
    paint(&mut output, points, fill, fill, 1., 1)?;
    Ok(output)
}
pub fn convex(target: &mut Array2<u8>, points: &[Pt]) -> Result<()> {
    let mut out = Mat::new_rows_cols_with_data_mut(
        target.nrows() as _,
        target.ncols() as _,
        target.as_slice_mut().unwrap(),
    )?;
    imgproc::fill_convex_poly_def(&mut out, &contour(points), Scalar::all(1.))?;
    Ok(())
}
pub fn oriented<T>(a: &Array2<T>, vertical: bool) -> ArrayView2<'_, T> {
    if vertical {
        a.t()
    } else {
        a.view()
    }
}
pub fn orient([x, y]: Pt, v: bool) -> Pt {
    if v {
        [y, x]
    } else {
        [x, y]
    }
}
pub fn bounds(points: &[Pt], dim: usize) -> (f64, f64) {
    range(points.iter().map(|p| p[dim]))
}
pub fn range(seq: impl Iterator<Item = f64>) -> (f64, f64) {
    seq.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    })
}
pub fn center(p: &[Pt]) -> Pt {
    std::array::from_fn(|i| p.iter().map(|q| q[i]).sum::<f64>() / p.len() as f64)
}
pub fn runs(n: usize, f: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        if !f(i) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && f(i) {
            i += 1
        }
        out.push((start, i));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_preserves_non_contiguous_crops_in_both_orientations() -> Result<()> {
        let page = Array2::from_shape_fn((8, 13), |(y, x)| (y * 13 + x) as u8);
        let crop = page.slice(s![2..7, 3..11]);
        for view in [crop, crop.t()] {
            assert_eq!(array::<u8>(&mat(view)?)?, view);
        }
        Ok(())
    }
}
