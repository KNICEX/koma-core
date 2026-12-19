//! Row projections in separator coordinates. A vertical cut uses transposed views.
use ndarray::{ArrayView2, Zip};

/// A hidden silhouette still occupies the parent region. Exclude it from
/// model support, but keep its pixels in the background density denominator.
pub fn edge_profile(
    edge: ArrayView2<f32>,
    visible: ArrayView2<bool>,
) -> Result<Vec<f64>, &'static str> {
    if edge.dim() != visible.dim() {
        return Err("edge and visibility shapes differ");
    }
    let mut sums = vec![0.; edge.nrows()];
    let mut counts = vec![0usize; edge.nrows()];
    Zip::indexed(edge)
        .and(visible)
        .for_each(|(y, _), &value, &show| {
            if show {
                sums[y] += f64::from(value);
                counts[y] += 1;
            }
        });
    for (sum, n) in sums.iter_mut().zip(counts) {
        *sum /= n.max(1) as f64;
    }
    Ok(sums)
}

/// Ink and light already carry the region mask. Accumulate both polarities
/// together, without allocating intermediate full-size integer arrays.
pub fn densities(
    valid: ArrayView2<bool>,
    ink: ArrayView2<bool>,
    light: ArrayView2<bool>,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if valid.dim() != ink.dim() || ink.dim() != light.dim() {
        return Err("region mask shapes differ");
    }
    let mut rows = vec![[0usize; 3]; valid.nrows()];
    Zip::indexed(valid)
        .and(ink)
        .and(light)
        .for_each(|(y, _), &inside, &dark, &bright| {
            let row = &mut rows[y];
            row[0] += usize::from(inside);
            row[1] += usize::from(dark);
            row[2] += usize::from(bright);
        });
    Ok(rows
        .into_iter()
        .map(|[count, dark, bright]| {
            let width = count.max(1) as f64;
            (dark as f64 / width, bright as f64 / width)
        })
        .unzip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn transposed_region_keeps_hidden_content_and_empty_columns_distinct() {
        let valid = array![[true, false, true], [true, false, false]];
        let visible = array![[true, false, false], [false, false, false]];
        let edge = array![[0.5, 1., 0.25], [1., 1., 0.5]];
        let ink = array![[false, false, true], [true, false, false]];
        assert_eq!(edge_profile(edge.t(), visible.t()).unwrap(), [0.5, 0., 0.]);
        let (dark, bright) = densities(valid.t(), ink.t(), visible.t()).unwrap();
        assert_eq!(dark, [0.5, 0., 1.]);
        assert_eq!(bright, [0.5, 0., 0.]);
        assert!(edge_profile(edge.view(), valid.t()).is_err());
    }
}
