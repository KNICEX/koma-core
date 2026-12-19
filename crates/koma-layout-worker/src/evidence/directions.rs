//! Frame directions come from long page segments and local probability ridges.
use super::bands::{MIN_FRAME_SUPPORT, WEAK_EDGE};
use crate::{N, R};
use anyhow::Result;
use ndarray::{Array2, ArrayView1, ArrayView2};

type Direction = (f64, f64);

/// Ignore nearly flat Hough chords: endpoints on opposite sides of one
/// broad ridge can imply a spurious tilt. The local fit below is independent
/// of the binary mask and the order in which segments consumed its pixels.
pub fn hough(edge: &Array2<f32>) -> Result<[Vec<Direction>; 2]> {
    let mut directions = [vec![], vec![]];
    let pixels = edge.iter().map(|&x| u8::from(x >= 0.4)).collect();
    for [x, y, u, v] in
        super::hough::segments(pixels, N, 80, 100, 16).map_err(anyhow::Error::msg)?
    {
        let vert = (v - y).abs() > (u - x).abs();
        let (x, y, u, v) = if vert { (y, x, v, u) } else { (x, y, u, v) };
        if (u - x).abs() >= 100 && (v - y).abs() >= 10 {
            let slope = (v - y) as f64 / (u - x) as f64;
            if slope.abs() <= 0.55 {
                directions[vert as usize].push((slope, y as f64 - x as f64 * slope))
            }
        }
    }
    Ok(directions)
}

/// Find the nearest band and take its probability-weighted centre. A wide
/// junction, clipped rim or neighbouring region must not vote for the slope.
fn centre(col: ArrayView1<f32>, visible: ArrayView1<bool>, row: usize) -> Option<f64> {
    let lo = row.saturating_sub(3 * R);
    let hi = (row + 3 * R + 1).min(col.len());
    let seed = (row.saturating_sub(R)..(row + R + 1).min(hi))
        .filter(|&i| col[i] >= WEAK_EDGE)
        .min_by_key(|&i| i.abs_diff(row))?;
    let start = (lo..seed).rev().find(|&i| col[i] < WEAK_EDGE)? + 1;
    let end = (seed + 1..hi).find(|&i| col[i] < WEAK_EDGE)?;
    if end - start > 3 * R {
        return None;
    }
    let mut sum = 0.;
    let mut mass = 0.;
    for i in start..end {
        if !visible[i] {
            return None;
        }
        let w = col[i] as f64;
        mass += w;
        sum += w * i as f64;
    }
    Some(sum / mass)
}

/// Fit in region coordinates on the original response, including interrupted
/// axial proposals. The caller still verifies the complete proposed path.
pub fn ridge(edge: ArrayView2<f32>, visible: ArrayView2<bool>, row: usize) -> Option<Direction> {
    let mut samples = Vec::new();
    let mut visible_cols = 0;
    for x in 0..edge.ncols() {
        if visible[[row, x]] {
            visible_cols += 1;
            if let Some(y) = centre(edge.column(x), visible.column(x), row) {
                samples.push((x as f64, y));
            }
        }
    }
    let n = samples.len() as f64;
    if samples.len() < 2 || n < MIN_FRAME_SUPPORT * visible_cols as f64 {
        return None;
    }
    let mx = samples.iter().map(|p| p.0).sum::<f64>() / n;
    let my = samples.iter().map(|p| p.1).sum::<f64>() / n;
    let xx = samples.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let xy = samples.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
    let slope = xy / xx;
    let base = my - slope * mx;
    let noise = samples
        .iter()
        .map(|&(x, y)| (y - base - slope * x).powi(2))
        .sum::<f64>()
        / n;
    // Require the trend's RMS displacement to exceed twice the residual
    // scatter, allowing half a pixel of quantization error on the grid.
    (slope * slope * xx / n > 4. * noise.max(0.25)).then_some((slope, base))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band(rise: f64) -> Array2<f32> {
        Array2::from_shape_fn((129, 301), |(y, x)| {
            let centre = 64. + rise * (x as f64 / 300. - 0.5);
            (6. - (y as f64 - centre).abs()).clamp(0., 1.) as f32
        })
    }

    #[test]
    fn shallow_frame_survives_threshold_flips_and_transposition() {
        for rise in [-9., 9.] {
            let mut edge = band(rise);
            let visible = Array2::from_elem(edge.dim(), true);
            for v in [0.3999, 0.4001] {
                edge[[59, 150]] = v;
                let (slope, base) = ridge(edge.view(), visible.view(), 64).unwrap();
                assert!((slope * 300. - rise).abs() < 0.1);
                assert!((base + rise / 2. - 64.).abs() < 0.1);
                let vertical = edge.t().as_standard_layout().into_owned();
                assert_eq!(ridge(vertical.t(), visible.view(), 64), Some((slope, base)));
            }
        }
    }

    #[test]
    fn occlusion_and_junction_do_not_pull_the_angle() {
        let mut edge = band(8.);
        let mut visible = Array2::from_elem(edge.dim(), true);
        for x in 0..70 {
            visible.column_mut(x).fill(false);
            edge.column_mut(x).fill(0.);
            edge[[70, x]] = 1.;
        }
        for x in 250..280 {
            edge.column_mut(x).fill(1.);
        }
        let (slope, base) = ridge(edge.view(), visible.view(), 64).unwrap();
        assert!((slope * 300. - 8.).abs() < 0.1 && (base - 60.).abs() < 0.1);
    }

    #[test]
    fn reject_flat_wavy_and_partial_evidence() {
        let flat = band(0.);
        let visible = Array2::from_elem(flat.dim(), true);
        assert_eq!(ridge(flat.view(), visible.view(), 64), None);
        let wavy = Array2::from_shape_fn(flat.dim(), |(y, x)| {
            let centre = 64. + 4. * (x as f64 / 18.).sin();
            f32::from((y as f64 - centre).abs() < 5.)
        });
        assert_eq!(ridge(wavy.view(), visible.view(), 64), None);
        let mut short = band(9.);
        for x in 170..301 {
            short.column_mut(x).fill(0.);
        }
        assert_eq!(ridge(short.view(), visible.view(), 64), None);
    }
}
